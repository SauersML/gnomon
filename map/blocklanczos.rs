//! The leading eigenpairs of a covariance that can only be multiplied by, in as few
//! products as possible.
//!
//! # One pass, every component
//!
//! What a fit pays for is **a traversal of the genotypes**, not arithmetic. The
//! covariance `C = XXᵀ/(n−1)` of a large cohort is never formed; its product with a
//! block of `b` vectors takes one pass over the variants whatever `b` is. A solver that
//! grows its search space by a vector at a time spends 64 passes on a 64-dimensional
//! Krylov space. This one grows it by a whole block a pass, and twenty components
//! typically take a handful.
//!
//! # The method
//!
//! Block Lanczos with full reorthogonalization from a random start (Rokhlin, Szlam and
//! Tygert; Musco and Musco). Every image is orthogonalized against everything kept so
//! far, and **the coefficients are kept**:
//!
//! ```text
//!   Z          = C·Q_j                       (one pass)
//!   for i ≤ j:   H_ij ← Q_iᵀ Z ; Z ← Z − Q_i H_ij
//!   Q_{j+1} B_j = qr(Z)                      (both lines twice, adding up H and B)
//! ```
//!
//! so that for the basis `K = [Q_0 … Q_j]` and the arithmetic that *ran*
//!
//! ```text
//!   C K = K H + Q_{j+1} B_j E_jᵀ
//! ```
//!
//! holds as well as `[K | Q_{j+1}]` is orthonormal, and that is to rounding
//! ([`extend_basis`]). In exact arithmetic `H_ij = 0` for `i < j−1`, which is what lets
//! the textbook recurrence forget the old blocks. Here they are needed anyway, because
//! the eigenvectors are combinations of them, and the floating-point `H_ij` are not
//! zero, so they are stored: a few hundred numbers square.
//!
//! # Knowing when to stop
//!
//! `T`, the symmetric part of `H`, has real eigenvalues `θ` and orthonormal
//! eigenvectors `s`. For `u = K s`
//!
//! ```text
//!   C u − θ u = K (H s − θ s) + Q_{j+1} B_j s_tail
//!   ‖C u − θ u‖² = ‖H s − θ s‖² + ‖B_j s_tail‖²
//! ```
//!
//! as the two terms are orthogonal. `H s − θ s = (H − T) s` is the rounding error that
//! making `T` symmetric removed; it is counted here. So the residual of every pair is
//! known exactly after each pass, without another one, and the number of passes follows
//! from the data. An eigenvector is at most about its residual over the gap to the
//! neighbouring eigenvalues away: a pair at the tolerance whose eigenvalue stands clear
//! of the next one is determined.
//!
//! # The cross-products come free
//!
//! Loadings are `Xᵀu`, one more traversal if formed directly. But each pass computes
//! `Xᵀ·Q_j` on the way to `C·Q_j`, and `Xᵀu = Σ_j (Xᵀ·Q_j)·s_j`. An operator that can
//! hand these images back says so with [`BlockOperator::factor_rows`], and they are kept
//! beside the basis while both fit the byte budget.
//!
//! # What is left behind the last pair
//!
//! How far the axes of a cohort follow the noise of its own people depends on the
//! eigenvalues that nobody asked for, through the sum of their squares. The first pass
//! shows it. The start `Q_0` spans random directions, `r` of the `n − 1` that are not
//! constant, so `‖M·Q_0‖²` is on average `r/(n−1)` of `‖M‖²` for a symmetric `M`. For
//! `M = C − U·Θ·Uᵀ`, which has the eigenvalues behind the pairs,
//!
//! ```text
//!   ‖M·Q_0‖² = ‖C·Q_0‖² − ‖Θ·Uᵀ·Q_0‖²
//! ```
//!
//! and `C·Q_0` is what the first pass computes. Taking the pairs out of the start itself
//! matters: their share of it is as random as the rest, and their squares are by far the
//! largest. What remains is an estimate with a relative error of about `√(2/(r·m))` for
//! `m` eigenvalues of similar size. It is a little low where pairs are returned that many
//! others resemble, since their vectors are mixed from the start and hold more of it than
//! chance. The start is drawn again for this, as it is gone after a restart.
//!
//! # Axes past the structure
//!
//! Ask for twenty components of a cohort with four ancestry axes, and sixteen of
//! them are noise, whose eigenvalues almost touch. The data hardly tells such axes
//! from one another, and in a large cohort they would take many times the passes that
//! bring the four to roundoff. They are still an answer. Each carries the variance
//! reported for it, and one basis of the space they share is as good as another.
//!
//! So a run ends when every pair is at the tolerance, or when every pair is within
//! [`BASIS_RESIDUAL`] and the passes left cannot bring the first one short of the
//! tolerance there. [`FitDiagnostics::determined`] says how many leading pairs
//! are determined one by one; those behind them are a basis.
//!
//! A Ritz value only grows towards its eigenvalue, so a gap read too early looks
//! wider than it is. The residual of the pair behind it bounds how far that one can
//! still move, and a gap counts only where it stays open even so.
//!
//! # The same bits everywhere
//!
//! Products over the samples run on fixed row leaves ([`super::partitioned`]), those of
//! projected size sequentially, and the start comes from a fixed stream, so the answer
//! depends neither on the thread count nor on the run.

use super::model::{FitDiagnostics, HwePcaError};
use super::partitioned::{eigen_descending, gram_rows, mul_rows};
use faer::linalg::matmul::matmul;
use faer::prelude::{IntoConst, Reborrow, ReborrowMut};
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Most dimensions of the projected problem. Past it the basis is restarted, which
/// bounds both the dense solve and the memory.
const MAX_PROJECTED_DIM: usize = 1024;

/// Passes before a run may end: two give a Krylov space of two blocks.
const MIN_PASSES: usize = 2;

/// Seed of the start block. A fixed one: the same input has to give the same bits.
const SEED: u64 = 0x243F_6A88_85A3_08D3;

/// Floor for the denominators of relative residuals, so that an eigenvalue of 0 does not
/// make one infinite.
const RITZ_SCALE_FLOOR: f64 = 1.0e-12;

/// Two neighbouring eigenvalues closer than this part of the larger one belong to
/// axes the data does not tell apart.
const CLUSTER_GAP: f64 = 1e-3;

/// Relative residual up to which a pair counts as determined, given that its
/// eigenvalue stands clear of the next one.
const DETERMINED_RESIDUAL: f64 = 1e-6;

/// Relative residual up to which a pair is a direction that carries the variance
/// reported for it: some eigenvalue lies within that part of the value. A run with a
/// pair above it has not computed what was asked for.
const BASIS_RESIDUAL: f64 = 1e-2;

/// Columns orthogonalized as one panel. Between panels everything is a matrix product;
/// inside one it is scalar loops. A wider panel moves work into those, a narrower one
/// makes more products over the finished columns. Eight is near the best for blocks of
/// 16 to 64 columns and hundreds of thousands of samples.
const ORTHO_PANEL: usize = 8;

/// Passes over which a residual's rate is measured before the solver may conclude
/// that the passes left cannot bring it to its target.
const RATE_WINDOW: usize = 4;

/// Factor by which a residual may still beat its measured rate. Krylov convergence
/// accelerates as neighbouring Ritz values settle: on a 10k-sample, k = 20 fit the
/// mean rate from pass sixteen until the residual reached the tolerance was 1.9 times
/// the rate measured over passes twelve to sixteen. At the measured rate alone, fits
/// about to converge would stop.
const RATE_ALLOWANCE: f64 = 4.0;

/// A symmetric, positive semi-definite operator `C` whose product with a block costs a pass.
pub(super) trait BlockOperator {
    fn dim(&self) -> usize;

    /// Rows of `X`, if `C = s·X·Xᵀ` and a pass can hand back the `Xᵀ·q` it computes.
    fn factor_rows(&self) -> Option<usize> {
        None
    }

    /// Announces pass `pass` of at most `most` to whoever watches.
    fn begin_pass(&mut self, pass: usize, most: usize);

    /// `out ← C·q`, and `factor ← Xᵀ·q` where [`Self::factor_rows`] offers it.
    fn apply_block(
        &mut self,
        out: MatMut<'_, f64>,
        factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError>;
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BlockKrylovParams {
    /// Columns of a block. Those beyond the components asked for buy convergence inside
    /// a pass instead of more passes.
    pub(super) block_width: usize,
    pub(super) max_passes: usize,
    /// Relative residual `‖Cu − θu‖ / θ` to reach.
    pub(super) residual_tol: f64,
    /// Bytes the basis may take, and its images beside it. Past them it is restarted.
    pub(super) basis_budget_bytes: usize,
}

impl BlockKrylovParams {
    /// Settings for `k` pairs of an operator of dimension `dim`.
    ///
    /// The block is `k + min(32, max(8, k/2))` wide: a flat `k + 10` is thin for large
    /// `k`, and `1.5k` wastes arithmetic for very large ones.
    ///
    /// Eight passes are enough for continental structure, whose leading eigenvalues
    /// stand clear of the bulk. Sixteen components within one population sit on a
    /// spectrum that flattens into noise at once, and their residual halves a pass: on
    /// 222,000 European samples it was 1.6e-2 after eight, and thirty-two reach 1e-6
    /// with some to spare. A pair still short of it there is one of many alike.
    pub(super) fn auto(k: usize, dim: usize, basis_budget_bytes: usize) -> Self {
        Self {
            block_width: (k + k.div_ceil(2).clamp(8, 32)).clamp(1, dim.max(1)),
            max_passes: 32,
            residual_tol: DETERMINED_RESIDUAL,
            basis_budget_bytes,
        }
    }
}

/// What the solver found, largest eigenvalue first.
pub(super) struct Eigenpairs {
    pub(super) values: Vec<f64>,
    /// One column for each of `values`.
    pub(super) vectors: Mat<f64>,
    /// `Xᵀ·vectors`, put together from the passes the solver made. `None` where the
    /// operator does not offer it or the images did not fit beside the basis.
    pub(super) factor_products: Option<Mat<f64>>,
    /// The sum of the squares of all other eigenvalues, estimated from the first pass.
    pub(super) squares_behind: f64,
    pub(super) diagnostics: FitDiagnostics,
}

/// The `k` leading eigenpairs of `op`, or as many as it has.
pub(super) fn block_krylov_eigen<Op: BlockOperator>(
    op: &mut Op,
    k: usize,
    params: BlockKrylovParams,
) -> Result<Eigenpairs, HwePcaError> {
    let n = op.dim();
    assert!((1..=n).contains(&k), "{k} eigenpairs of dimension {n}");
    let max_passes = params.max_passes.max(MIN_PASSES);
    // Two blocks have to fit under the dense ceiling, since a single one is subspace
    // iteration and no Krylov space. The columns beyond `k` give way for that.
    let width = params.block_width.clamp(1, n.min(MAX_PROJECTED_DIM / 2));
    let affordable = |rows: usize| params.basis_budget_bytes / (rows * width * size_of::<f64>());
    // The budget may not force fewer than two blocks either. It is a soft limit: the
    // block being added and the operator's own buffers come on top of it.
    let max_depth = affordable(n).max(2).min(MAX_PROJECTED_DIM / width);
    let max_dim = max_depth * width;
    let factor_rows = op.factor_rows();
    let image_depth = factor_rows.map_or(0, |rows| affordable(n + rows));

    let (mut passes, mut restarts) = (0, 0);
    // `‖C·Q_0‖²` for the first start.
    let mut first_image = 0.0;
    let mut start = random_start_block(n, width, SEED);
    loop {
        orthonormalize(start.as_mut());
        let mut blocks = vec![start];
        // `Xᵀ·Q_i` for every block, or for none once they do not fit.
        let mut images: Vec<Mat<f64>> = Vec::new();
        // `H`. A block column is written once, in its pass, and never revised, so it
        // describes the arithmetic that ran.
        let mut h = Mat::<f64>::zeros(max_dim, max_dim);
        // The residuals after every pass over this basis. A restart changes the
        // recurrence, so a rate measured across one describes neither basis.
        let mut history: Vec<Vec<f64>> = Vec::new();

        start = loop {
            let depth = blocks.len() - 1;
            let mut image = factor_rows
                .filter(|_| depth < image_depth)
                .map(|rows| Mat::<f64>::zeros(rows, width));
            if image.is_none() {
                images.clear();
            }
            let mut z = Mat::<f64>::zeros(n, width);
            passes += 1;
            op.begin_pass(passes, max_passes);
            op.apply_block(
                z.as_mut(),
                image.as_mut().map(|image| image.as_mut()),
                blocks[depth].as_ref(),
            )?;
            images.extend(image);

            let basis: Vec<_> = blocks.iter().map(|block| block.as_ref()).collect();
            let (along, beta, rank) = extend_basis(&basis, z.as_mut(), 0.0, orthonormalize_panels);
            if passes == 1 {
                first_image = square_sum(along.as_ref()) + square_sum(beta.as_ref());
            }
            blocks.push(z);
            let dim = (depth + 1) * width;
            h.as_mut()
                .submatrix_mut(0, dim - width, dim, width)
                .copy_from(along.as_ref());
            // `B_j` lies outside the projection of this pass, which is why it carries the
            // residual, and inside that of the next one.
            if dim < max_dim {
                h.as_mut()
                    .submatrix_mut(dim, dim - width, width, width)
                    .copy_from(beta.as_ref());
            }

            let h_now = h.as_ref().submatrix(0, 0, dim, dim);
            let t = Mat::from_fn(dim, dim, |row, col| {
                0.5 * (h_now[(row, col)] + h_now[(col, row)])
            });
            let (mut theta, s) = eigen_descending(t.as_ref())?;

            // An eigenvalue within rounding of 0 has no direction of its own, so an
            // operator of lower rank than `k` has only that many pairs to return.
            let rounding = f64::EPSILON * dim as f64 * theta[0].abs();
            let positive = theta.iter().take_while(|value| **value > rounding).count();
            let output = k.min(positive.max(1));

            // The pair behind the last one has a residual too, for the gap between them.
            let measured = dim.min(output + 1);
            let residuals = ritz_residuals(h_now, &theta[..measured], beta.as_ref(), s.as_ref());
            let relative: Vec<f64> = residuals[..output]
                .iter()
                .zip(&theta)
                .map(|(residual, value)| residual / value.abs().max(RITZ_SCALE_FLOOR))
                .collect();
            let targets = residual_targets(&theta[..measured], output, params.residual_tol);
            let determined = determined_pairs(&theta[..measured], &residuals, output);
            let converged = relative.iter().all(|residual| *residual <= BASIS_RESIDUAL);
            let on_target = residuals
                .iter()
                .zip(&targets)
                .all(|(residual, target)| residual <= target);
            history.push(residuals);

            // With nothing of the new block outside the basis, that spans all the operator
            // reaches, and the pairs are as exact as they get. Out of reach of the
            // tolerance, the passes left would end with the same axes determined and the
            // same space behind them, only later.
            let done = rank == 0
                || passes == max_passes
                || (passes >= MIN_PASSES
                    && (on_target
                        || (converged && out_of_reach(&history, &targets, max_passes - passes))));
            if !done && depth + 1 < max_depth {
                continue;
            }

            // The block just added belongs to no vector yet.
            blocks.truncate(depth + 1);
            // A restart carries a whole block, so what had converged behind the last pair
            // asked for is not lost.
            let guard = width.max(output);
            let mut vectors = lift(&blocks, s.as_ref().subcols(0, guard));
            if !done {
                vectors.truncate(n, width);
                break vectors;
            }
            vectors.truncate(n, output);
            let last = theta[output - 1].abs();
            let boundary_gap = theta
                .get(output)
                .filter(|_| last > RITZ_SCALE_FLOOR)
                .map(|behind| (theta[output - 1] - behind) / last);
            theta.truncate(output);
            let factor_products =
                (images.len() > depth).then(|| lift(&images, s.as_ref().subcols(0, output)));
            // The start that is drawn again takes the place of a block.
            drop((blocks, images));
            let squares_behind = squares_behind(first_image, width, &theta, vectors.as_ref());
            return Ok(Eigenpairs {
                values: theta,
                vectors,
                factor_products,
                squares_behind,
                diagnostics: FitDiagnostics {
                    converged,
                    determined: Some(determined),
                    passes,
                    max_relative_residual: Some(relative.into_iter().fold(0.0, f64::max)),
                    boundary_gap,
                    restarts,
                },
            });
        };
        restarts += 1;
    }
}

/// The sum of the squared eigenvalues behind the pairs of `values` and `vectors`, from
/// `first_image`, the squares of the image of the first start of `width` columns; see the
/// module's documentation.
fn squares_behind(first_image: f64, width: usize, values: &[f64], vectors: MatRef<'_, f64>) -> f64 {
    let n = vectors.nrows();
    let mut start = random_start_block(n, width, SEED);
    let (_, rank) = orthonormalize(start.as_mut());
    let mut shares = Mat::<f64>::zeros(width, values.len());
    gram_rows(shares.as_mut(), start.as_ref(), vectors);
    let taken: f64 = values
        .iter()
        .enumerate()
        .map(|(axis, value)| value * value * square_sum(shares.as_ref().subcols(axis, 1)))
        .sum();
    // A start of rank 0 has no image either.
    (first_image - taken).max(0.0) * (n - 1) as f64 / rank.max(1) as f64
}

/// The sum of the squared entries, in order.
pub(super) fn square_sum(matrix: MatRef<'_, f64>) -> f64 {
    let column = |col: usize| -> f64 {
        (0..matrix.nrows())
            .map(|row| matrix[(row, col)].powi(2))
            .sum()
    };
    (0..matrix.ncols()).map(column).sum()
}

/// What each residual has to come down to: the tolerance for the `output` pairs that
/// are returned, and for the one behind them whatever leaves no doubt about the gap.
/// Where that is below [`CLUSTER_GAP`] already it can only close further.
fn residual_targets(theta: &[f64], output: usize, tolerance: f64) -> Vec<f64> {
    let mut targets: Vec<f64> = theta[..output]
        .iter()
        .map(|value| tolerance * value.abs().max(RITZ_SCALE_FLOOR))
        .collect();
    if let Some(behind) = theta.get(output) {
        let margin = theta[output - 1] * (1.0 - CLUSTER_GAP) - behind;
        targets.push(if margin > 0.0 { margin } else { f64::INFINITY });
    }
    targets
}

/// How many leading pairs are determined, the next one clear of them wherever
/// between its value and its residual above it that one ends up.
fn determined_pairs(theta: &[f64], residuals: &[f64], output: usize) -> usize {
    (0..output)
        .take_while(|&at| {
            let next = theta.get(at + 1).zip(residuals.get(at + 1));
            let highest = next.map_or(0.0, |(value, residual)| value + residual);
            let accurate = DETERMINED_RESIDUAL * theta[at].abs().max(RITZ_SCALE_FLOOR);
            residuals[at] <= accurate && theta[at] * (1.0 - CLUSTER_GAP) > highest
        })
        .count()
}

/// Whether the first pair short of its target stays short of it in the passes left.
///
/// Pairs converge from the top down, so where the first one does not get there, those
/// behind it do not either. The rate is measured over the last [`RATE_WINDOW`] passes
/// of this basis and multiplied by [`RATE_ALLOWANCE`]: a cluster that is resolving
/// shows it in its rate, and is waited for.
fn out_of_reach(history: &[Vec<f64>], targets: &[f64], remaining: usize) -> bool {
    let Some(before) = history.len().checked_sub(RATE_WINDOW + 1) else {
        return false;
    };
    let now = &history[history.len() - 1];
    let Some(open) = (0..targets.len()).find(|&at| now[at] > targets[at]) else {
        return false;
    };
    let Some(earlier) = history[before].get(open) else {
        return false;
    };
    let rate = (earlier / now[open]).ln() / RATE_WINDOW as f64;
    let missing = (now[open] / targets[open]).ln();
    rate.is_finite() && missing > RATE_ALLOWANCE * rate.max(0.0) * remaining as f64
}

/// A pseudo-random block (SplitMix64) without the constant direction.
///
/// Standardized genotypes are centred, so `C·1 = 0`: a component along the all-ones
/// vector is wasted, and a start made of it alone would end the run at zero.
fn random_start_block(n: usize, width: usize, seed: u64) -> Mat<f64> {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64).mul_add(2.0, -1.0)
    };
    let mut block = Mat::<f64>::zeros(n, width);
    for col in 0..width {
        let mut sum = 0.0;
        for row in 0..n {
            block[(row, col)] = next();
            sum += block[(row, col)];
        }
        let mean = sum / n as f64;
        for row in 0..n {
            block[(row, col)] -= mean;
        }
    }
    block
}

/// Orthonormalizes the columns of a block, given the length up to which a column is
/// rounding error. Returns `R` with `block = Q·R`, and the rank.
type Normalize = fn(MatMut<'_, f64>, f64) -> (Mat<f64>, usize);

/// Extends the orthonormal `basis` by what `z` adds to it.
///
/// Returns `(along, beta, rank)`. `z` becomes `Q`, orthonormal and orthogonal to the
/// basis, and what it was is `basis · along + Q · beta`. `rank` counts the columns of
/// `Q` that are not 0: a direction that has nothing outside the basis is one.
///
/// Everything is done twice, projection and normalization both (Barlow and
/// Smoktunowicz, "Reorthogonalized block classical Gram–Schmidt", 2013). What a
/// projection leaves carries rounding error of the size of what arrived, and where little
/// is left, normalizing makes that error large. That is the rule and not the exception
/// once leading pairs have converged, or once the basis fills the space, as it does
/// within a few passes over a cohort of a few hundred. The second round starts from unit
/// columns, and leaves them orthogonal to rounding.
///
/// It holds for a `basis` that is orthonormal to rounding itself, so a block is finished
/// panel by panel ([`orthonormalize_panels`]) through this same function. A panel projected
/// on columns that have been through one round only would pick up their error times its own
/// length: with an operator of rank 3, enough for a fourth axis.
///
/// A column is rounding error where no more is left than that of the largest that arrived,
/// or than `noise`, if a caller has seen a larger one.
fn extend_basis(
    basis: &[MatRef<'_, f64>],
    mut z: MatMut<'_, f64>,
    mut noise: f64,
    normalize: Normalize,
) -> (Mat<f64>, Mat<f64>, usize) {
    let width = z.ncols();
    let size = basis.iter().map(|part| part.ncols()).sum();
    let mut along = Mat::<f64>::zeros(size, width);
    let mut beta = Mat::<f64>::identity(width, width);
    let mut rank = 0;
    for _ in 0..2 {
        noise = noise.max(rounding_error(z.rb()));
        let mut taken = Mat::<f64>::zeros(size, width);
        let mut at = 0;
        for part in basis {
            let mut coeff = Mat::<f64>::zeros(part.ncols(), width);
            gram_rows(coeff.as_mut(), *part, z.rb());
            mul_rows(z.rb_mut(), Accum::Add, *part, coeff.as_ref(), -1.0);
            taken
                .as_mut()
                .subrows_mut(at, part.ncols())
                .copy_from(coeff.as_ref());
            at += part.ncols();
        }
        let (r, kept) = normalize(z.rb_mut(), noise);
        rank = kept;
        // The columns of this round are `z = Q·r`, those of the one before `z·beta`.
        matmul(
            along.as_mut(),
            Accum::Add,
            taken.as_ref(),
            beta.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut product = Mat::<f64>::zeros(width, width);
        matmul(
            product.as_mut(),
            Accum::Replace,
            r.as_ref(),
            beta.as_ref(),
            1.0,
            Par::Seq,
        );
        beta = product;
        // The columns have been scaled to length 1, and so has their error.
        noise = 0.0;
    }
    (along, beta, rank)
}

/// Length up to which what is left of a column is rounding error, from the largest column
/// it was computed with. An operator's image carries its units, so no fixed length would do.
fn rounding_error(block: MatRef<'_, f64>) -> f64 {
    let longest = (0..block.ncols())
        .map(|col| {
            (0..block.nrows())
                .map(|row| block[(row, col)].powi(2))
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
        .sqrt();
    f64::EPSILON * 64.0 * (block.nrows() as f64).sqrt() * longest
}

/// Makes the columns of `block` orthonormal. Returns the upper-triangular `R` with
/// `block = Q·R`, and the rank: a column that depends on those before it becomes 0.
pub(super) fn orthonormalize(block: MatMut<'_, f64>) -> (Mat<f64>, usize) {
    let noise = rounding_error(block.rb());
    orthonormalize_panels(block, noise)
}

/// [`orthonormalize`], given the length up to which a column is rounding error.
///
/// In panels, because the textbook loop sweeps an `n × b` block once for every pair of
/// columns, in scalar loads and on one thread: at 500,000 samples and 60 columns tens of
/// gigabytes of memory traffic, about as much as the pass it follows.
fn orthonormalize_panels(mut block: MatMut<'_, f64>, noise: f64) -> (Mat<f64>, usize) {
    let width = block.ncols();
    let mut r = Mat::<f64>::zeros(width, width);
    let mut rank = 0;
    for start in (0..width).step_by(ORTHO_PANEL) {
        let panel = ORTHO_PANEL.min(width - start);
        let (done, rest) = block.rb_mut().split_at_col_mut(start);
        let (along, beta, kept) = extend_basis(
            &[done.into_const()],
            rest.subcols_mut(0, panel),
            noise,
            gram_schmidt,
        );
        r.as_mut()
            .submatrix_mut(0, start, start, panel)
            .copy_from(along.as_ref());
        r.as_mut()
            .submatrix_mut(start, start, panel, panel)
            .copy_from(beta.as_ref());
        rank += kept;
    }
    (r, rank)
}

/// One sweep of modified Gram–Schmidt over the columns of a panel.
///
/// A column of which `noise` or less is left becomes 0 and its length stays in `R`:
/// normalizing it would hand the basis a direction that means nothing.
fn gram_schmidt(mut panel: MatMut<'_, f64>, noise: f64) -> (Mat<f64>, usize) {
    let (n, width) = (panel.nrows(), panel.ncols());
    let mut r = Mat::<f64>::zeros(width, width);
    let mut rank = 0;
    for col in 0..width {
        for prev in 0..col {
            let mut dot = 0.0;
            for row in 0..n {
                dot += panel[(row, prev)] * panel[(row, col)];
            }
            for row in 0..n {
                let shift = dot * panel[(row, prev)];
                panel[(row, col)] -= shift;
            }
            r[(prev, col)] = dot;
        }

        let mut square = 0.0;
        for row in 0..n {
            square += panel[(row, col)] * panel[(row, col)];
        }
        let length = square.sqrt();
        r[(col, col)] = length;

        // A NaN column collapses rather than being normalized into one.
        let collapsed = length.is_nan() || length <= noise;
        for row in 0..n {
            panel[(row, col)] = if collapsed {
                0.0
            } else {
                panel[(row, col)] / length
            };
        }
        rank += usize::from(!collapsed);
    }
    (r, rank)
}

/// `‖C u − θ u‖` for the pairs of `theta`, the first columns of `s`, by the identity in
/// the module's documentation.
fn ritz_residuals(
    h: MatRef<'_, f64>,
    theta: &[f64],
    beta: MatRef<'_, f64>,
    s: MatRef<'_, f64>,
) -> Vec<f64> {
    let (dim, width, pairs) = (h.nrows(), beta.nrows(), theta.len());
    let s = s.subcols(0, pairs);
    let mut interior = Mat::<f64>::zeros(dim, pairs);
    matmul(interior.as_mut(), Accum::Replace, h, s, 1.0, Par::Seq);
    let mut trailing = Mat::<f64>::zeros(width, pairs);
    let s_tail = s.subrows(dim - width, width);
    matmul(
        trailing.as_mut(),
        Accum::Replace,
        beta,
        s_tail,
        1.0,
        Par::Seq,
    );
    (0..pairs)
        .map(|col| {
            let mut square = 0.0;
            for row in 0..dim {
                square += (interior[(row, col)] - theta[col] * s[(row, col)]).powi(2);
            }
            for row in 0..width {
                square += trailing[(row, col)].powi(2);
            }
            square.sqrt()
        })
        .collect()
}

/// `[blocks]·s`, a block at a time, so that the basis is never copied into one matrix.
fn lift(blocks: &[Mat<f64>], s: MatRef<'_, f64>) -> Mat<f64> {
    let width = blocks[0].ncols();
    let mut out = Mat::<f64>::zeros(blocks[0].nrows(), s.ncols());
    for (index, block) in blocks.iter().enumerate() {
        let share = s.subrows(index * width, width);
        mul_rows(out.as_mut(), Accum::Add, block.as_ref(), share, 1.0);
    }
    out
}

#[cfg(test)]
mod tests;
