//! The leading eigenpairs of the covariance, on the side of the people or of the variants.

use super::budget::krylov_basis_budget_bytes;
use super::covariance::StandardizedCovarianceOp;
use crate::map::blocklanczos::{
    BlockKrylovError, BlockKrylovOutcome, BlockKrylovParams, BlockOperator, block_krylov_eigen,
    orthonormalize,
};
use crate::map::genotypes::{DEFAULT_BLOCK_WIDTH, VariantBlockSource};
use crate::map::model::{FitDiagnostics, HwePcaError};
use crate::map::partitioned::{mul_rows, self_adjoint_eigen_seq};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side, unzip, zip};
use std::error::Error;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

pub const EIGENVALUE_EPSILON: f64 = 1.0e-9;

pub(super) struct Eigenpairs {
    pub(super) values: Vec<f64>,
    pub(super) vectors: Mat<f64>,
    /// How these pairs were obtained. `None` only on the degenerate returns
    /// where no solve was attempted at all — every one of which leaves the
    /// values empty and so ends the fit in an error before a model exists.
    pub(super) diagnostics: Option<FitDiagnostics>,
    /// `Xᵀ·vectors`, when the block solver assembled it from its own passes.
    /// `None` sends the fit through the loadings pass instead.
    pub(super) factor_products: Option<Mat<f64>>,
}

impl Eigenpairs {
    fn none(n_samples: usize, diagnostics: Option<FitDiagnostics>) -> Self {
        Self {
            values: Vec::new(),
            vectors: Mat::zeros(n_samples, 0),
            diagnostics,
            factor_products: None,
        }
    }
}

/// Adapts the streaming covariance operator to the block-Krylov solver.
struct StreamingBlockOperator<'a, 'b, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    inner: &'a StandardizedCovarianceOp<'b, S>,
    par: Par,
    pass: AtomicUsize,
    max_passes: usize,
}

impl<S> BlockOperator for StreamingBlockOperator<'_, '_, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    type Error = HwePcaError;

    fn dim(&self) -> usize {
        self.inner.n_samples()
    }

    fn factor_rows(&self) -> Option<usize> {
        Some(self.inner.observed_variants)
    }

    fn apply_block(
        &self,
        out: MatMut<'_, f64>,
        factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), Self::Error> {
        self.inner.begin_pass(&self.pass, self.max_passes);
        self.inner.apply_with_factor(out, factor, q, self.par)
    }
}

/// The covariance itself, for a cohort small enough that forming it was less work.
pub(super) struct FormedCovariance(pub(super) Mat<f64>);

impl BlockOperator for FormedCovariance {
    type Error = HwePcaError;

    fn dim(&self) -> usize {
        self.0.nrows()
    }

    /// `factor_rows` is `None`, so the solver never hands this a factor.
    fn apply_block(
        &self,
        out: MatMut<'_, f64>,
        _factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), Self::Error> {
        mul_rows(out, Accum::Replace, self.0.as_ref(), q, 1.0);
        Ok(())
    }
}

/// The block solver's operator on the variant side, `XᵀX/(n−1)`, whose blocks
/// have a row per observed variant; see [`compute_variant_side_eigenpairs`].
struct VariantSideBlockOperator<'a, 'b, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    inner: &'a StandardizedCovarianceOp<'b, S>,
    /// The `n × b` sample image every pass multiplies through, kept from one
    /// pass to the next.
    image: Mutex<Mat<f64>>,
    pass: AtomicUsize,
    max_passes: usize,
}

impl<S> BlockOperator for VariantSideBlockOperator<'_, '_, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    type Error = HwePcaError;

    fn dim(&self) -> usize {
        self.inner.observed_variants
    }

    /// `factor_rows` is `None`, so the solver never hands this a factor.
    fn apply_block(
        &self,
        out: MatMut<'_, f64>,
        _factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), Self::Error> {
        self.inner.begin_pass(&self.pass, self.max_passes);
        let mut image = self
            .image
            .lock()
            .expect("variant-side image mutex poisoned");
        if image.nrows() != self.inner.n_samples || image.ncols() != q.ncols() {
            *image = Mat::zeros(self.inner.n_samples, q.ncols());
        }
        if self
            .inner
            .try_apply_gram_packed(image.as_mut(), Some(out), q)
        {
            Ok(())
        } else {
            Err(packed_view_lost())
        }
    }
}

/// The error of a source that served 2-bit products and then stopped.
fn packed_view_lost() -> HwePcaError {
    HwePcaError::Eigen("the packed genotype view stopped serving covariance products".into())
}

/// What the solver is run with for `components` axes of an operator of dimension `dim`.
pub(super) fn solver_params(components: usize, dim: usize, max_passes: Option<usize>) -> BlockKrylovParams {
    let mut params = BlockKrylovParams::auto(components, dim, krylov_basis_budget_bytes());
    if let Some(max_passes) = max_passes {
        params.max_passes = max_passes.max(params.min_passes);
    }
    params
}

pub(super) fn compute_covariance_eigenpairs<S>(
    operator: &StandardizedCovarianceOp<'_, S>,
    par: Par,
    top_k: usize,
    max_passes: Option<usize>,
) -> Result<Eigenpairs, HwePcaError>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    let n = operator.n_samples();
    let requested = top_k.min(n.saturating_sub(1));
    if requested == 0 {
        return Ok(Eigenpairs::none(n, None));
    }

    // Block Krylov: one genome pass advances every requested component at once.
    //
    // The operator already applies `C` to an entire block of sample-space
    // vectors in a single streamed pass over the variants, so growing the
    // Krylov space by one column per pass — which is what a vector-at-a-time
    // Arnoldi does — spends the expensive resource (a genome traversal) to buy
    // the cheap one (a matrix-vector product). See `super::blocklanczos`.

    // More samples than variants: solve on the variant side, whose Krylov basis
    // is `p × b` a pass where the sample side's is `n × b`. At 500,000 samples
    // and 10,000 variants that is 23 MiB of basis in place of 1.1 GiB.
    let variants = operator.observed_variants;
    if variants < n && operator.packed_gram_available() {
        return compute_variant_side_eigenpairs(operator, requested.min(variants), max_passes);
    }

    let params = solver_params(requested, n, max_passes);
    let block_operator = StreamingBlockOperator {
        inner: operator,
        par,
        pass: AtomicUsize::new(0),
        max_passes: params.max_passes,
    };
    compute_sample_side_eigenpairs(&block_operator, requested, params)
}

fn solve_blocks<Op: BlockOperator<Error = HwePcaError>>(
    operator: &Op,
    components: usize,
    params: BlockKrylovParams,
) -> Result<BlockKrylovOutcome, HwePcaError> {
    block_krylov_eigen(operator, components, params).map_err(|err| match err {
        BlockKrylovError::Operator(inner) => inner,
        other => HwePcaError::Eigen(other.to_string()),
    })
}

/// Top eigenpairs of a covariance whose blocks have a row for each sample.
pub(super) fn compute_sample_side_eigenpairs<Op: BlockOperator<Error = HwePcaError>>(
    operator: &Op,
    requested: usize,
    params: BlockKrylovParams,
) -> Result<Eigenpairs, HwePcaError> {
    let n = operator.dim();
    let outcome = solve_blocks(operator, requested, params)?;
    let diagnostics = Some(krylov_diagnostics(&outcome));

    // Ritz values arrive in descending order, so the positive prefix is the
    // usable spectrum.
    let positive = outcome
        .values
        .iter()
        .take_while(|value| **value > EIGENVALUE_EPSILON)
        .count();
    let keep = positive.min(requested);
    if keep == 0 {
        return Ok(Eigenpairs::none(n, diagnostics));
    }

    let values = outcome.values[..keep].to_vec();
    // Narrowed in place: a copy would hold a second `n × keep` beside the
    // solver's vectors at the fit's high-water mark.
    let mut vectors = outcome.vectors;
    vectors.truncate(n, keep);
    let factor_products = outcome.factor_products.map(|mut products| {
        let rows = products.nrows();
        products.truncate(rows, keep);
        products
    });

    Ok(Eigenpairs {
        values,
        vectors,
        diagnostics,
        factor_products,
    })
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

/// The whole termination record of a block-Krylov solve, carried out with the
/// eigenpairs so that the serialized model can answer "did this converge?" for
/// whoever reads it.
fn krylov_diagnostics(outcome: &BlockKrylovOutcome) -> FitDiagnostics {
    let determined = outcome.values[..outcome.determined]
        .iter()
        .take_while(|value| **value > EIGENVALUE_EPSILON)
        .count();
    FitDiagnostics {
        converged: outcome.converged,
        determined: Some(determined),
        passes: outcome.passes,
        max_relative_residual: Some(outcome.max_relative_residual),
        boundary_gap: outcome.boundary_gap,
        restarts: outcome.restarts,
    }
}

/// Top eigenpairs of the sample covariance, solved on the variant side.
///
/// `XXᵀ` and `XᵀX` share their nonzero eigenvalues, so the solver runs where
/// the dimension is the variant count and keeps a `p × b` basis where the
/// sample side keeps `n × b`. Its passes, residuals and stopping rules are the
/// variant-side operator's; the spectrum is the same.
///
/// What it returns are variant-side vectors `v`. As loadings those sit half a
/// power step behind the sample side's `Xᵀ·u` from as many passes, and `X·v`
/// half a step ahead of its `u`; on the map edge workloads `v` alone moved
/// loadings by 1e-5 relative. So two multiplications through the genotypes
/// carry them one step further before anything is stored: `B₁ = Xᵀ·X·v`, then
/// `u = X·B₁` orthonormalized, and the cross-products `B = Xᵀ·u` for exactly
/// that `u`, which the fit's Rayleigh–Ritz rotation then works from as it does
/// for the sample side.
fn compute_variant_side_eigenpairs<S>(
    operator: &StandardizedCovarianceOp<'_, S>,
    requested: usize,
    max_passes: Option<usize>,
) -> Result<Eigenpairs, HwePcaError>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    let n = operator.n_samples();
    let variants = operator.observed_variants;
    let params = solver_params(requested, variants, max_passes);
    // The operator, and the sample image it holds, go before the lift.
    let outcome = {
        let block_operator = VariantSideBlockOperator {
            inner: operator,
            image: Mutex::new(Mat::new()),
            pass: AtomicUsize::new(0),
            max_passes: params.max_passes,
        };
        solve_blocks(&block_operator, requested, params)?
    };
    let diagnostics = Some(krylov_diagnostics(&outcome));

    let positive = outcome
        .values
        .iter()
        .take_while(|value| **value > EIGENVALUE_EPSILON)
        .count();
    let keep = positive.min(requested);
    if keep == 0 {
        return Ok(Eigenpairs::none(n, diagnostics));
    }

    let values = outcome.values[..keep].to_vec();
    let mut rhs = outcome.vectors;
    rhs.truncate(variants, keep);
    // Each product writes `X·rhs` over `vectors` and `Xᵀ·X·rhs/(n−1)` beside
    // it, which becomes the next `rhs`: after two, `vectors` holds `X·B₁` and
    // `rhs` holds `Xᵀ·(X·B₁)/(n−1)`.
    let mut vectors = Mat::<f64>::zeros(n, keep);
    let mut images = Mat::<f64>::zeros(variants, keep);
    for _ in 0..2 {
        if !operator.try_apply_gram_packed(vectors.as_mut(), Some(images.as_mut()), rhs.as_ref()) {
            return Err(packed_view_lost());
        }
        std::mem::swap(&mut rhs, &mut images);
    }
    let mut cross_products = rhs;

    // Unit columns first, so the orthonormalization sees a well-conditioned
    // block whatever the spread of the eigenvalues; the cross-products follow
    // every scaling, and so stay `Xᵀ·vectors`.
    let lifted_scale = (n - 1) as f64;
    for (mut column, mut cross) in vectors.col_iter_mut().zip(cross_products.col_iter_mut()) {
        let norm = compensated_norm(
            column
                .as_ref()
                .try_as_col_major()
                .expect("a freshly allocated column is contiguous")
                .as_slice(),
        );
        let inverse = if norm > 0.0 { norm.recip() } else { 0.0 };
        zip!(&mut column).for_each(|unzip!(value)| {
            *value *= inverse;
        });
        let factor = lifted_scale * inverse;
        zip!(&mut cross).for_each(|unzip!(value)| {
            *value *= factor;
        });
    }
    let (r, rank) = orthonormalize(vectors.as_mut());
    if rank < keep {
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

    Ok(Eigenpairs {
        values,
        vectors,
        diagnostics,
        factor_products: Some(cross_products),
    })
}

/// The eigenpairs of `matrix`, given by its lower triangle, whose eigenvalues
/// times `scale` are largest: at most `limit` of them, in descending order.
///
/// Only values above `EIGENVALUE_EPSILON` count. A cohort can have fewer
/// components than were asked for, and what rounding leaves in place of the rest
/// has no variance behind it and no singular value to divide loadings by.
pub(super) fn leading_eigenpairs(
    matrix: MatRef<'_, f64>,
    scale: f64,
    limit: usize,
) -> Result<(Vec<f64>, Mat<f64>), HwePcaError> {
    let (values, vectors) = self_adjoint_eigen_seq(matrix, Side::Lower)
        .map_err(|err| HwePcaError::Eigen(format!("eigendecomposition failed: {err:?}")))?;
    let values = values.as_ref();
    let mut leading: Vec<(usize, f64)> = (0..matrix.ncols())
        .map(|column| (column, values[column] * scale))
        .filter(|&(_, value)| value > EIGENVALUE_EPSILON)
        .collect();
    leading.sort_by(|a, b| b.1.total_cmp(&a.1));
    leading.truncate(limit);
    let vectors = Mat::from_fn(matrix.nrows(), leading.len(), |row, rank| {
        vectors[(row, leading[rank].0)]
    });
    Ok((leading.iter().map(|&(_, value)| value).collect(), vectors))
}

/// Applies `matrix ← matrix·rotation` in place, one row block at a time.
///
/// The two matrices a fit rotates are the two largest things it holds: the `n×k`
/// sample basis and the `p×k` variant cross-products. Multiplying either into a
/// freshly allocated result would double the larger of them at the one moment
/// both are resident, which at biobank `p` is gigabytes. A row block, though,
/// reads only the rows it is about to overwrite, so a `row_chunk×k` scratch copy
/// is the entire extra cost.
///
/// `rotation` never has more columns than `matrix` does, so the product is
/// written back over a prefix of the columns it was read from; anything past
/// `rotation.ncols()` is stale afterwards and the narrowing copy at the end
/// discards it. The rows go through [`DEFAULT_BLOCK_WIDTH`] at a time. Any
/// positive chunk gives the same answer up to summation order inside the GEMM,
/// so the chunk is a constant rather than the memory budget's tile width.
pub(super) fn rotate_columns(mut matrix: Mat<f64>, rotation: MatRef<'_, f64>) -> Mat<f64> {
    let rows = matrix.nrows();
    let width = matrix.ncols();
    let kept = rotation.ncols();
    debug_assert_eq!(rotation.nrows(), width);
    debug_assert!(kept <= width);

    if rows > 0 && width > 0 && kept > 0 {
        let chunk = DEFAULT_BLOCK_WIDTH.min(rows);
        let mut scratch = Mat::zeros(chunk, width);
        let mut start = 0usize;
        while start < rows {
            let take = chunk.min(rows - start);
            scratch
                .as_mut()
                .submatrix_mut(0, 0, take, width)
                .copy_from(matrix.as_ref().submatrix(start, 0, take, width));
            mul_rows(
                matrix.as_mut().submatrix_mut(start, 0, take, kept),
                Accum::Replace,
                scratch.as_ref().submatrix(0, 0, take, width),
                rotation,
                1.0,
            );
            start += take;
        }
    }

    if kept == width {
        return matrix;
    }

    let rotated = matrix.as_ref();
    Mat::from_fn(rows, kept, |row, col| rotated[(row, col)])
}

#[cfg(test)]
mod tests;
