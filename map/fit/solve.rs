//! The leading eigenpairs of the covariance, on the side of the people or of the variants.

use super::budget::krylov_basis_budget_bytes;
use super::covariance::StandardizedCovarianceOp;
use crate::map::blocklanczos::{
    BlockKrylovParams, BlockOperator, Eigenpairs, block_krylov_eigen, orthonormalize, square_sum,
};
use crate::map::genotypes::{DEFAULT_BLOCK_WIDTH, VariantBlockSource};
use crate::map::model::HwePcaError;
use crate::map::partitioned::mul_rows;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par, unzip, zip};

/// Variance up to which a component is none. A cohort can have fewer than were asked for,
/// and what rounding leaves in place of the rest has no singular value to divide loadings by.
pub(super) const EIGENVALUE_EPSILON: f64 = 1.0e-9;

/// The covariance itself, for a cohort small enough that forming it was less work.
impl BlockOperator for Mat<f64> {
    fn dim(&self) -> usize {
        self.nrows()
    }

    fn begin_pass(&mut self, _: usize, _: usize) {}

    fn apply_block(
        &mut self,
        out: MatMut<'_, f64>,
        _: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        mul_rows(out, Accum::Replace, self.as_ref(), q, 1.0);
        Ok(())
    }
}

/// `XᵀX/(n−1)`, whose blocks have a row for each variant; see [`variant_side_components`].
struct VariantSide<'op, 'a, S> {
    operator: &'op mut StandardizedCovarianceOp<'a, S>,
    /// The `n × b` image `X·q` of a pass, kept for the next one to write over.
    image: Mat<f64>,
}

impl<S: VariantBlockSource> BlockOperator for VariantSide<'_, '_, S> {
    fn dim(&self) -> usize {
        self.operator.n_variants()
    }

    fn begin_pass(&mut self, pass: usize, most: usize) {
        self.operator.begin_pass(pass, most);
    }

    fn apply_block(
        &mut self,
        out: MatMut<'_, f64>,
        _: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        if self.image.ncols() != q.ncols() {
            self.image = Mat::zeros(self.operator.dim(), q.ncols());
        }
        self.operator.apply_gram(self.image.as_mut(), out, q)
    }
}

fn solver_params(components: usize, dim: usize, max_passes: Option<usize>) -> BlockKrylovParams {
    let auto = BlockKrylovParams::auto(components, dim, krylov_basis_budget_bytes());
    BlockKrylovParams {
        max_passes: max_passes.unwrap_or(auto.max_passes),
        ..auto
    }
}

/// Drops what lies behind the last pair with a variance.
fn with_variance(mut pairs: Eigenpairs) -> Eigenpairs {
    let kept = pairs
        .values
        .iter()
        .take_while(|value| **value > EIGENVALUE_EPSILON)
        .count();
    pairs.values.truncate(kept);
    // In place: a copy would hold the vectors twice where a fit needs the most memory.
    let rows = pairs.vectors.nrows();
    pairs.vectors.truncate(rows, kept);
    if let Some(products) = &mut pairs.factor_products {
        let rows = products.nrows();
        products.truncate(rows, kept);
    }
    pairs.diagnostics.determined = pairs.diagnostics.determined.map(|count| count.min(kept));
    pairs
}

/// The leading components of a covariance that was formed.
///
/// A product with it costs next to nothing, so the solver goes on to where a fit and the
/// projection of its own samples agree to 1e-8.
pub(super) fn formed_components(
    mut covariance: Mat<f64>,
    components: usize,
    max_passes: Option<usize>,
) -> Result<Eigenpairs, HwePcaError> {
    let params = BlockKrylovParams {
        residual_tol: 1.0e-9,
        ..solver_params(components, covariance.nrows(), max_passes)
    };
    let all_squares = square_sum(covariance.as_ref());
    let mut pairs = block_krylov_eigen(&mut covariance, components, params).map(with_variance)?;
    // Every entry is there, so this one needs no estimate.
    let squares: f64 = pairs.values.iter().map(|value| value * value).sum();
    pairs.squares_behind = (all_squares - squares).max(0.0);
    Ok(pairs)
}

/// The leading components of the covariance behind `operator`, which is not formed.
pub(super) fn streamed_components<S: VariantBlockSource>(
    operator: &mut StandardizedCovarianceOp<'_, S>,
    components: usize,
    max_passes: Option<usize>,
) -> Result<Eigenpairs, HwePcaError> {
    let (n_samples, n_variants) = (operator.dim(), operator.n_variants());
    // With more samples than variants the basis is `p × b` a pass on the variant side and
    // `n × b` on this one: 23 MiB for 1.1 GiB at 500,000 samples and 10,000 variants.
    if n_variants < n_samples && operator.multiplies_in_either_order() {
        return variant_side_components(operator, components.min(n_variants), max_passes);
    }
    let params = solver_params(components, n_samples, max_passes);
    block_krylov_eigen(operator, components, params).map(with_variance)
}

/// `‖values‖₂`, its squares summed in order with each rounding error carried
/// apart (Neumaier), so the same bits come out at any thread count and
/// wherever the values are allocated.
fn compensated_norm(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &value in values {
        let term = value * value;
        let next = sum + term;
        compensation += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    (sum + compensation).sqrt()
}

/// The leading components, solved on the variant side.
///
/// `XXᵀ` and `XᵀX` share their nonzero eigenvalues, so the solver runs where the
/// dimension is the variant count. Its passes, residuals and stopping rules are those of
/// `XᵀX`; the spectrum is the same.
///
/// What it returns are variant-side vectors `v`. As loadings those sit half a
/// power step behind the sample side's `Xᵀ·u` from as many passes, and `X·v`
/// half a step ahead of its `u`; on the map edge workloads `v` alone moved
/// loadings by 1e-5 relative. So two multiplications through the genotypes
/// carry them one step further before anything is stored: `B₁ = Xᵀ·X·v`, then
/// `u = X·B₁` orthonormalized, and the cross-products `B = Xᵀ·u` for exactly
/// that `u`, which the fit's Rayleigh–Ritz rotation then works from as it does
/// for the sample side.
fn variant_side_components<S: VariantBlockSource>(
    operator: &mut StandardizedCovarianceOp<'_, S>,
    components: usize,
    max_passes: Option<usize>,
) -> Result<Eigenpairs, HwePcaError> {
    let (n_samples, n_variants) = (operator.dim(), operator.n_variants());
    let params = solver_params(components, n_variants, max_passes);
    // The sample image that this operator holds goes before the lift.
    let mut pairs = {
        let mut variant_side = VariantSide {
            operator: &mut *operator,
            image: Mat::new(),
        };
        block_krylov_eigen(&mut variant_side, components, params).map(with_variance)?
    };
    let kept = pairs.values.len();
    if kept == 0 {
        return Ok(pairs);
    }

    // Each product writes `X·v` over `vectors` and `Xᵀ·X·v/(n−1)` beside it, which
    // becomes the next `v`: after two, `vectors` holds `X·B₁` and `cross_products`
    // holds `Xᵀ·(X·B₁)/(n−1)`.
    let mut cross_products = pairs.vectors;
    let mut vectors = Mat::<f64>::zeros(n_samples, kept);
    let mut next = Mat::<f64>::zeros(n_variants, kept);
    for _ in 0..2 {
        operator.apply_gram(vectors.as_mut(), next.as_mut(), cross_products.as_ref())?;
        std::mem::swap(&mut cross_products, &mut next);
    }

    // Unit columns first, so the orthonormalization sees a well-conditioned
    // block whatever the spread of the eigenvalues; the cross-products follow
    // every scaling, and so stay `Xᵀ·vectors`.
    for (mut column, cross) in vectors.col_iter_mut().zip(cross_products.col_iter_mut()) {
        let norm = compensated_norm(
            column
                .as_ref()
                .try_as_col_major()
                .expect("a freshly allocated column is contiguous")
                .as_slice(),
        );
        let inverse = if norm > 0.0 { norm.recip() } else { 0.0 };
        zip!(&mut column).for_each(|unzip!(value)| *value *= inverse);
        let factor = (n_samples - 1) as f64 * inverse;
        zip!(cross).for_each(|unzip!(value)| *value *= factor);
    }
    let (r, rank) = orthonormalize(vectors.as_mut());
    if rank < kept {
        return Err(HwePcaError::Eigen(
            "the variant-side lift collapsed a component".into(),
        ));
    }
    // `vectors` was `Q·R` and is now `Q`, so `Xᵀ·Q = (Xᵀ·Q·R)·R⁻¹`: `Rᵀ·Bᵀ` is
    // the transpose of what the cross-products held.
    solve_lower_triangular_in_place(
        r.transpose(),
        cross_products.as_mut().transpose_mut(),
        Par::Seq,
    );
    pairs.vectors = vectors;
    pairs.factor_products = Some(cross_products);
    Ok(pairs)
}

/// `matrix ← matrix·rotation`, some rows at a time.
///
/// A fit rotates the two largest things it holds, the `n × k` sample basis and the `p × k`
/// cross-products. A product into a new matrix would double the larger of them; a block of
/// rows reads only those it writes over, so a copy of the block is all it takes. The
/// block's height decides how the product's sums are grouped, so it is a constant.
pub(super) fn rotate_columns(mut matrix: Mat<f64>, rotation: MatRef<'_, f64>) -> Mat<f64> {
    let (rows, width, kept) = (matrix.nrows(), matrix.ncols(), rotation.ncols());
    let mut scratch = Mat::<f64>::zeros(DEFAULT_BLOCK_WIDTH.min(rows), width);
    for start in (0..rows).step_by(DEFAULT_BLOCK_WIDTH) {
        let take = DEFAULT_BLOCK_WIDTH.min(rows - start);
        let mut before = scratch.as_mut().subrows_mut(0, take);
        before.copy_from(matrix.as_ref().subrows(start, take));
        mul_rows(
            matrix.as_mut().submatrix_mut(start, 0, take, kept),
            Accum::Replace,
            before.as_ref(),
            rotation,
            1.0,
        );
    }
    matrix.truncate(rows, kept);
    matrix
}

#[cfg(test)]
mod tests;
