//! Adaptive randomized block-Lanczos eigensolver for the implicit sample
//! covariance operator.
//!
//! # Why this exists
//!
//! The fit's expensive resource is **one traversal of the genotype data**, not
//! arithmetic. `C = XXᵀ/(n−1)` is never formed; the covariance operator instead
//! evaluates `C·Q` for a whole block of `b` sample-space vectors in a single
//! streamed pass over the variants (`Xᵀ Q` per variant tile, then `X · proj`).
//!
//! A vector-at-a-time Krylov solver throws that away: faer's Arnoldi expands its
//! subspace one column per operator application (`iterate_arnoldi`), so a
//! 64-dimensional Krylov space costs 64 whole-genome passes before restarts. The
//! arithmetic is trivial; the passes are not.
//!
//! This solver advances every requested component per pass. Each iteration is
//! exactly one `C·Q` — one genome pass — and grows the Krylov space by `b`
//! dimensions rather than by 1. Getting 20 PCs typically costs a handful of
//! passes rather than dozens.
//!
//! # The method
//!
//! Block Arnoldi restricted to a self-adjoint operator — i.e. block Lanczos with
//! full reorthogonalization — with Rayleigh–Ritz extraction and residual-driven
//! stopping: the randomized block-Krylov family (Rokhlin–Szlam–Tygert; Musco &
//! Musco), specialized to a genotype operator whose block application is one
//! sequential pass.
//!
//! Starting from an orthonormal random block `Q₀`, it builds
//! `K = [Q₀, Q₁, …, Q_j]` by orthogonalizing each operator image against
//! *everything already retained* and **keeping the coefficients**:
//!
//! ```text
//!   Z          = C·Q_j                       (one genome pass)
//!   for i ≤ j:   H_ij ← Q_iᵀ Z ; Z ← Z − Q_i H_ij
//!   Q_{j+1} B_j = qr(Z)                      (both lines twice, accumulating H and B)
//! ```
//!
//! so that, for the arithmetic that *actually ran*,
//!
//! ```text
//!   C K = K H + Q_{j+1} B_j E_jᵀ
//! ```
//!
//! holds to the orthonormality of `[K | Q_{j+1}]` and nothing else.
//!
//! The textbook form of this recurrence is three-term: in exact arithmetic
//! `H_ij = 0` for `i < j−1`, so `H` is block tridiagonal and can be assembled
//! from `A_j = H_jj` and `B_j` alone. That structure is what buys a *short*
//! recurrence — the ability to forget the old blocks. This solver cannot forget
//! them: it reorthogonalizes against the whole basis every step precisely
//! because the floating-point `H_ij` are *not* zero, and it keeps the whole
//! basis anyway because the Ritz vectors are expressed in it. Storing the
//! coefficients it already computes therefore costs `O((jb)²)` numbers — a few
//! hundred square, free against a genome pass — and buys a projected operator
//! `T` that is the real `KᵀCK` rather than an idealization of it.
//!
//! `T` is the symmetric part of `H`; `C` is self-adjoint, so the asymmetry is
//! pure floating-point error, and forcing the symmetry is what lets the dense
//! solve be a symmetric eigendecomposition. The discarded skew part is not
//! thrown away — it reappears below, in the residual.
//!
//! # Stopping without extra passes
//!
//! With `u = K s` and `T s = θ s`, the recurrence above gives
//!
//! ```text
//!   C u − θ u = K (H s − θ s) + Q_{j+1} B_j s_tail
//! ```
//!
//! and the two terms are orthogonal, so
//!
//! ```text
//!   ‖C u − θ u‖² = ‖H s − θ s‖² + ‖B_j s_tail‖².
//! ```
//!
//! Both terms live in the projected space. So the residual of every Ritz pair
//! is available exactly, for the algorithm that ran, at no genotype I/O — and
//! `H s − θ s = (H − T)s` is precisely the term a block-tridiagonal assembly
//! drops. Convergence is *measured*, never assumed, which is what makes an
//! adaptive pass count possible: depth grows only while the residual says it
//! must, instead of running a fixed iteration count chosen for someone else's
//! dataset.
//!
//! Each pair is judged by its own residual. An eigenvector is at most about that
//! residual over the gap to the neighbouring eigenvalues away, so a pair at the
//! tolerance whose eigenvalue stands clear of the next one is determined.
//!
//! The `n`-sized lift is deferred to the moments that genuinely need vectors:
//! returning, and restarting.
//!
//! # The caller's cross-products, without another pass
//!
//! A PCA wants more than `u`: its loadings are `Xᵀu` for the factorization
//! `C = s·X·Xᵀ`, and forming them directly is one more traversal of the data.
//! But every pass already computes `Xᵀ·Q_j` on the way to `C·Q_j`, and
//! `u = K s` is a combination of blocks that have all been applied, so
//! `Xᵀu = Σ_j (Xᵀ·Q_j)·s_j` needs only the images those passes produced. An
//! operator that can hand them back says so through
//! [`BlockOperator::factor_rows`]; the solver keeps them beside the basis,
//! under the same byte budget, and lifts them with the same coefficients.
//! None of this touches the iteration itself, which runs the same arithmetic
//! either way.
//!
//! # Axes past the structure
//!
//! Ask for twenty components of a cohort with four ancestry axes, and sixteen of
//! them are noise, whose eigenvalues stand a few parts in ten thousand apart. The
//! data hardly tells such axes from one another, and in a large cohort their
//! residuals fall by some fourteen percent a pass: eighty passes to the tolerance,
//! where the four are at roundoff after eight. They are still an answer. Each
//! carries the variance reported for it, and one basis of the space they share is
//! as good as another.
//!
//! So a run ends when every pair is at the tolerance, or when every pair is within
//! [`BASIS_RESIDUAL`] and the passes left cannot bring the first one short of the
//! tolerance there. [`BlockKrylovOutcome::determined`] says how many leading pairs
//! are determined one by one; those behind them are a basis.
//!
//! A Ritz value only grows towards its eigenvalue, so a gap read too early looks
//! wider than it is. The residual of the pair behind it bounds how far that one can
//! still move, and a gap counts only where it stays open even so.

use super::partitioned::{gram_rows, mul_rows, self_adjoint_eigen_seq};
use faer::linalg::matmul::matmul;
use faer::prelude::{IntoConst, Reborrow, ReborrowMut};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use std::fmt;

/// Largest dense Rayleigh–Ritz problem to assemble, in dimensions. The
/// projected problem is `b(j+1)` square; past this the basis is restarted
/// instead of grown, which bounds both the dense solve and the basis memory.
const MAX_PROJECTED_DIM: usize = 1024;

/// Floor for relative-residual denominators, so a zero Ritz value cannot turn a
/// finite residual into an infinite relative one. Mirrors the variance epsilon
/// the HWE scaler uses; kept local so this module stays self-contained and
/// testable against a dense operator with no genotype machinery in scope.
const RITZ_SCALE_FLOOR: f64 = 1.0e-12;

/// Two neighbouring eigenvalues closer than this part of the larger one belong to
/// axes the data does not tell apart.
pub const CLUSTER_GAP: f64 = 1e-3;

/// Relative residual up to which a Ritz pair counts as determined, given that its
/// eigenvalue stands clear of the next one.
const DETERMINED_RESIDUAL: f64 = 1e-6;

/// Relative residual up to which a Ritz pair is a direction that carries the variance
/// reported for it: some eigenvalue lies within that part of the value. A run with a
/// pair above it has not computed what was asked for.
pub const BASIS_RESIDUAL: f64 = 1e-2;

/// Columns orthogonalized as one panel in [`orthonormalize_panels`].
///
/// Everything *across* panels is `matmul`; only the `p × p` interior of a panel
/// runs scalar. Widening the panel moves work out of GEMM and back into scalar
/// loops, narrowing it multiplies the number of GEMM calls over the finished
/// columns. Eight is near the minimum of that trade for the block widths this
/// solver uses (16–64) and sample counts in the hundreds of thousands.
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

/// A covariance operator whose block application costs one data pass.
pub trait BlockOperator {
    type Error;

    /// Dimension of the (square, self-adjoint, positive semi-definite) operator.
    fn dim(&self) -> usize;

    /// `out ← C · q`, for all columns of `q` in a single pass over the data.
    ///
    /// The column count is free in *passes*, not in arithmetic: an
    /// implementation must serve any `b` in one traversal, but the traversal
    /// itself is `O(n·p·b)` for `p` variants. Which of the two dominates decides
    /// how much oversampling is worth buying. When the pass is I/O- or
    /// decode-bound — a compressed genotype file read from disk — widening the
    /// block is very nearly free, and oversampling aggressively is the right
    /// trade against another pass. When it is GEMM-bound — genotypes already
    /// resident and cheap to decode — doubling `b` roughly doubles the dominant
    /// arithmetic, and a wider block has to earn its keep against the pass it
    /// saves.
    ///
    /// When `factor` is given, the same traversal also writes `factor ← Xᵀ · q`
    /// for the operator's factorization `C = s·X·Xᵀ`; see [`Self::factor_rows`].
    fn apply_block(
        &self,
        out: MatMut<'_, f64>,
        factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), Self::Error>;

    /// Rows of `X`, for an operator `C = s·X·Xᵀ` whose pass computes `Xᵀ·q` on
    /// the way to `C·q` and can hand it back; `None` for one that cannot.
    ///
    /// A caller that wants `Xᵀ·u` for the returned vectors — a PCA wants the
    /// variant cross-products, from which the loadings follow — would otherwise
    /// pay a whole extra pass to form them. They do not need one: `u = K·s` is
    /// a combination of blocks the solver has already applied, so
    /// `Xᵀ·u = Σ (Xᵀ·Q_i)·s_i` is assembled from images every pass computed
    /// anyway. See [`BlockKrylovOutcome::factor_products`].
    fn factor_rows(&self) -> Option<usize> {
        None
    }
}

#[derive(Debug)]
pub enum BlockKrylovError<E> {
    Operator(E),
    Eigen(String),
    Invalid(&'static str),
}

impl<E: fmt::Display> fmt::Display for BlockKrylovError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operator(err) => write!(f, "covariance operator failed: {err}"),
            Self::Eigen(msg) => write!(f, "projected eigendecomposition failed: {msg}"),
            Self::Invalid(msg) => write!(f, "{msg}"),
        }
    }
}

/// Tuning for [`block_krylov_eigen`].
#[derive(Clone, Copy, Debug)]
pub struct BlockKrylovParams {
    /// Columns per block. Oversampling beyond `k` buys convergence within a
    /// pass rather than across passes.
    pub block_width: usize,
    /// Minimum operator applications before convergence is tested. Two gives
    /// the Rayleigh–Ritz problem a Krylov space of `2b` to work with.
    pub min_passes: usize,
    /// Hard ceiling on operator applications (genome passes).
    pub max_passes: usize,
    /// Relative Ritz-residual tolerance, `‖Cu − θu‖ / θ`.
    pub residual_tol: f64,
    /// Byte budget for the retained Krylov basis; hitting it forces a restart.
    pub basis_budget_bytes: usize,
    /// Fixed PRNG seed. Fits must be reproducible run to run.
    pub seed: u64,
}

impl BlockKrylovParams {
    /// Default ceiling on genome passes; see [`Self::auto`].
    pub const DEFAULT_MAX_PASSES: usize = 32;

    /// Defaults derived from the request and the machine, not from constants
    /// baked in for someone else's cohort.
    ///
    /// Oversampling is `k + min(32, max(8, k/2))`: a flat `k + 10` is thin for
    /// large `k`, and unbounded `1.5k` wastes arithmetic for very large `k`.
    ///
    /// `max_passes` is a **pass economy**. Each pass is a whole traversal of a
    /// logical matrix that can run to terabytes, so a ceiling generous enough to
    /// "eventually get there" buys a multi-hour run instead of an answer. But it
    /// has to cover the requests that *are* well posed. Eight passes cover
    /// continental structure, whose leading eigenvalues stand clear of the bulk; a
    /// within-population fit asking for sixteen components sits on a spectrum that
    /// flattens into noise almost immediately, and its residual shrinks by roughly
    /// a factor of two a pass. Observed on a 222k-sample European panel: `1.6e-2`
    /// after eight passes, still falling. Thirty-two reaches `1e-6` on that shape
    /// with margin. A pair still short of it there is one of many alike (see
    /// [`BlockKrylovOutcome::determined`]), or the block is too narrow for the
    /// spectrum's decay, so each pass buys too little (widen `block_width`), or
    /// `residual_tol` is tighter than the operator's own accuracy can support.
    pub fn auto(k: usize, dim: usize, basis_budget_bytes: usize) -> Self {
        let oversample = 32.min(8.max(k.div_ceil(2)));
        let block_width = (k + oversample).clamp(1, dim.max(1));
        Self {
            block_width,
            min_passes: 2,
            max_passes: Self::DEFAULT_MAX_PASSES,
            residual_tol: DETERMINED_RESIDUAL,
            basis_budget_bytes,
            seed: 0x243F_6A88_85A3_08D3,
        }
    }
}

/// Converged eigenpairs plus everything needed to explain the run.
#[derive(Debug)]
pub struct BlockKrylovOutcome {
    /// Ritz values, descending.
    pub values: Vec<f64>,
    /// Ritz vectors, one column each, matching `values`.
    pub vectors: Mat<f64>,
    /// Operator applications performed, i.e. genome passes.
    pub passes: usize,
    /// Whether every returned pair is within [`BASIS_RESIDUAL`].
    pub converged: bool,
    /// Leading pairs that are determined one by one: within [`DETERMINED_RESIDUAL`], and
    /// at least [`CLUSTER_GAP`] clear of the next. The pairs behind them are a basis of a space
    /// they share, any rotation of which would do as well.
    pub determined: usize,
    /// Worst relative Ritz residual over the returned pairs.
    pub max_relative_residual: f64,
    /// `(θ_k − θ_{k+1}) / θ_k` at the requested boundary, if it was observed.
    pub boundary_gap: Option<f64>,
    /// Times the basis was restarted under its memory budget.
    pub restarts: usize,
    /// `Xᵀ · vectors`, one column per returned vector, for an operator that
    /// reports [`BlockOperator::factor_rows`].
    ///
    /// Assembled from the factor images of the blocks the returned vectors are
    /// expressed in, so it costs no pass. `None` when the operator has no
    /// factor, or when the images would not fit beside the basis under
    /// `basis_budget_bytes`: the caller then forms `Xᵀ · vectors` itself.
    pub factor_products: Option<Mat<f64>>,
}

/// One Rayleigh–Ritz step's answer, still in coefficient space.
///
/// The `n`-sized lift is the expensive part of an iteration once `n` is half a
/// million, and nothing inside the loop needs it: residuals come from the
/// projection. So the loop carries this, and [`finish`] pays for vectors at the exits.
struct Stage {
    /// Ritz values for the returned pairs, descending.
    values: Vec<f64>,
    /// Ritz coefficients for the retained guard band, `dim × k_retained`.
    coefficients: Mat<f64>,
    /// Columns returned to the caller (`k`, or fewer if the projected problem
    /// is smaller).
    output: usize,
    passes: usize,
    converged: bool,
    determined: usize,
    max_relative_residual: f64,
    boundary_gap: Option<f64>,
}

/// Top-`k` eigenpairs of `op` by adaptive randomized block Lanczos.
///
/// Every product over the sample dimension runs on fixed row leaves (see
/// [`super::partitioned`]) and every projected-size product sequentially, so
/// the answer is the same bits at any thread count.
pub fn block_krylov_eigen<Op: BlockOperator>(
    op: &Op,
    k: usize,
    params: BlockKrylovParams,
) -> Result<BlockKrylovOutcome, BlockKrylovError<Op::Error>> {
    let n = op.dim();
    if n == 0 || k == 0 {
        return Ok(BlockKrylovOutcome {
            values: Vec::new(),
            vectors: Mat::zeros(n, 0),
            passes: 0,
            converged: true,
            max_relative_residual: 0.0,
            determined: 0,
            boundary_gap: None,
            restarts: 0,
            factor_products: op.factor_rows().map(|rows| Mat::zeros(rows, 0)),
        });
    }
    if k > n {
        return Err(BlockKrylovError::Invalid(
            "requested more components than the operator's dimension",
        ));
    }

    // A block wider than half the dense ceiling leaves room for a single block,
    // which is subspace iteration rather than a Krylov space. Cap the width so
    // two blocks always fit under `MAX_PROJECTED_DIM`; oversampling is the part
    // that gives way, since it is the part that was discretionary.
    let width_cap = n.min((MAX_PROJECTED_DIM / 2).max(1));
    let width = params.block_width.clamp(1, width_cap);

    let mut passes = 0usize;
    let mut restarts = 0usize;
    let mut best: Option<BlockKrylovOutcome> = None;

    let mut start = random_start_block(n, width, params.seed);
    orthonormalize(start.as_mut());
    let factor_rows = op.factor_rows();

    'restart: loop {
        // Depth limits, in bytes.
        //
        // This bounds the *retained basis* only. The true peak also carries the
        // trailing block `Q_{j+1}`, the operator image `Z` and whatever scratch
        // `apply_block` needs — several more `n × width` objects. Treat this as
        // the term that grows with depth, not as the process's high-water mark.
        let block_bytes = n
            .saturating_mul(width)
            .saturating_mul(std::mem::size_of::<f64>());
        let budget_depth = if block_bytes == 0 {
            usize::MAX
        } else {
            // Two blocks is the smallest thing that is a Krylov space at all,
            // so the byte budget may not force fewer. The dense ceiling below
            // still may: it is a hard limit on a cubic-time solve, where this
            // is a soft limit on memory that is already an underestimate.
            (params.basis_budget_bytes / block_bytes).max(2)
        };
        let projected_depth = (MAX_PROJECTED_DIM / width).max(1);
        let max_depth = budget_depth.min(projected_depth);
        let max_dim = max_depth * width;

        // The start block moves into the basis: a restart replaces it before
        // this line runs again, so a copy would only hold a second `n × width`.
        let mut blocks: Vec<Mat<f64>> = vec![std::mem::replace(&mut start, Mat::new())];
        // The projection, in full storage: `h[(i·b + r, l·b + c)]` is entry
        // `(r, c)` of `H_il`. Column block `l` is written once, at step `l`, and
        // never revised — which is what makes the residual identity below a
        // statement about the arithmetic that ran.
        let mut h = Mat::<f64>::zeros(max_dim, max_dim);
        let mut stage: Option<Stage> = None;
        // `Xᵀ·Q_i` for every block applied so far, kept while they fit beside
        // the basis under the same byte budget. Once they do not — or when the
        // operator has no factor — this is `None` until the next restart, and
        // the caller forms `Xᵀ·u` with a pass of its own.
        let mut images: Option<Vec<Mat<f64>>> = factor_rows.map(|_| Vec::new());
        // The residuals after every pass over this basis. A restart changes the
        // recurrence, so a rate measured across one describes neither basis.
        let mut history: Vec<Vec<f64>> = Vec::new();

        for depth in 0..max_depth {
            if passes >= params.max_passes {
                break;
            }

            let images_fit = images
                .as_ref()
                .zip(factor_rows)
                .is_some_and(|(retained, rows)| {
                    (retained.len() + 1)
                        .saturating_mul(n.saturating_add(rows))
                        .saturating_mul(width)
                        .saturating_mul(std::mem::size_of::<f64>())
                        <= params.basis_budget_bytes
                });
            if !images_fit {
                images = None;
            }
            let mut image = images
                .as_ref()
                .and(factor_rows)
                .map(|rows| Mat::<f64>::zeros(rows, width));

            // --- the one expensive step: a single pass over the genotypes ---
            let mut z = Mat::<f64>::zeros(n, width);
            op.apply_block(
                z.as_mut(),
                image.as_mut().map(|image| image.as_mut()),
                blocks[depth].as_ref(),
            )
            .map_err(BlockKrylovError::Operator)?;
            passes += 1;
            if let (Some(retained), Some(image)) = (images.as_mut(), image) {
                retained.push(image);
            }

            // The new block extends the basis that the Ritz vectors are expressed in,
            // so what it takes to write `C·Q_j` in that basis is all kept: this
            // subsumes the three-term recurrence, computing `A_j` and `B_{j−1}ᵀ` from
            // the vectors instead of assuming them, which is what makes `H` describe
            // the executed arithmetic.
            let basis: Vec<_> = blocks.iter().map(|block| block.as_ref()).collect();
            let (along, beta, rank) =
                extend_basis(&basis, z.as_mut(), 0.0, orthonormalize_panels);
            let col_base = depth * width;
            let beta_row = col_base + width;
            h.as_mut()
                .submatrix_mut(0, col_base, beta_row, width)
                .copy_from(along.as_ref());
            // `B_j` couples block `j` to block `j+1`. It is outside the window
            // the *current* Rayleigh–Ritz sees — that is exactly why it carries
            // the residual — and becomes an interior entry at the next step, so
            // it is written now and only while there is a block row to hold it.
            if beta_row < max_dim {
                h.as_mut()
                    .submatrix_mut(beta_row, col_base, width, width)
                    .copy_from(beta.as_ref());
            }
            blocks.push(z);

            // --- Rayleigh–Ritz on the true projected operator ---
            let dim = (depth + 1) * width;
            let window = h.as_ref().submatrix(0, 0, dim, dim);
            let t = symmetric_part(window);
            let (theta, s) = dense_eigen_desc(t.as_ref())?;

            let available = theta.len();
            // An eigenvalue within rounding of 0 has no direction of its own, so an
            // operator of lower rank than `k` has only that many pairs to return.
            let rounding = f64::EPSILON * dim as f64 * theta[0].abs();
            let positive = theta.iter().take_while(|value| **value > rounding).count();
            let output = k.min(positive.max(1));
            // Guard band: what is carried across a restart. The block width is
            // the natural size — it is exactly what a restart block holds, so
            // carrying this much means a restart needs no random padding at all
            // and loses nothing it had converged.
            let guard = width.max(output).min(available);

            let boundary_gap = if available > output
                && output > 0
                && theta[output - 1].abs() > RITZ_SCALE_FLOOR
            {
                Some((theta[output - 1] - theta[output]) / theta[output - 1].abs())
            } else {
                None
            };

            // Residuals from the projection alone — no extra genome pass. The pair
            // behind the last one has one too, for the gap between them.
            let measured = available.min(output + 1);
            let residuals =
                ritz_residuals(window, &theta, beta.as_ref(), s.as_ref(), measured, width);
            let relative: Vec<f64> = residuals[..output]
                .iter()
                .zip(&theta)
                .map(|(residual, value)| residual / value.abs().max(RITZ_SCALE_FLOOR))
                .collect();
            let max_relative = relative.iter().copied().fold(0.0f64, f64::max);
            let targets = residual_targets(&theta[..measured], output, params.residual_tol);
            let determined = determined_pairs(&theta[..measured], &residuals, output);
            let settled = relative.iter().all(|residual| *residual <= BASIS_RESIDUAL);
            let finished = residuals
                .iter()
                .zip(&targets)
                .all(|(residual, target)| residual <= target);
            history.push(residuals);

            let mut coefficients = Mat::<f64>::zeros(dim, guard);
            copy_into(&mut coefficients, s.as_ref(), dim, guard);

            let enough_passes = passes >= params.min_passes;

            // Nothing of the new block lies outside the basis, which then spans all that
            // the operator reaches: the pairs are as exact as they get.
            let spent = rank == 0;
            // The passes left would end with the same axes determined and the same
            // space behind them, only later.
            let remaining = params.max_passes.saturating_sub(passes);
            let at_rest = settled
                && enough_passes
                && remaining > 0
                && out_of_reach(&history, &targets, remaining);

            let current = Stage {
                values: theta[..output].to_vec(),
                coefficients,
                output,
                passes,
                converged: settled,
                determined,
                max_relative_residual: max_relative,
                boundary_gap,
            };

            if spent || at_rest || (finished && enough_passes) {
                // The trailing block would seed the next pass; the vectors are
                // combinations of the blocks before it.
                blocks.truncate(depth + 1);
                return Ok(finish_returning(
                    &blocks,
                    images.as_deref(),
                    &current,
                    width,
                    n,
                    restarts,
                ));
            }

            stage = Some(current);

            if depth + 1 >= max_depth && passes < params.max_passes {
                // Memory or dense-solve ceiling reached with work left to do:
                // restart from the current Ritz block. The guard band goes with
                // it, so what the basis had converged is kept rather than
                // regenerated from the same deterministic padding.
                let current = stage.take().expect("stage was set immediately above");
                let (outcome, retained) = finish(&blocks, images.as_deref(), &current, width, n, restarts);
                best = Some(outcome);
                start = restart_block(&retained, n, width, params.seed, restarts);
                restarts += 1;
                continue 'restart;
            }
        }

        // The pass ceiling stopped the depth loop. The basis is still alive
        // here and about to be dropped, so this is the last chance to lift.
        if let Some(current) = stage.as_ref() {
            best = Some(finish_returning(
                &blocks,
                images.as_deref(),
                current,
                width,
                n,
                restarts,
            ));
        }
        break;
    }

    best.map(|outcome| BlockKrylovOutcome { restarts, ..outcome })
        .ok_or(BlockKrylovError::Invalid(
            "block Krylov solver produced no Ritz pairs",
        ))
}

/// Lift the projected answer into sample space.
///
/// This is the `n × k` work the iteration defers: it happens when the solver
/// returns or restarts, not once per pass. Returns the outcome and the full
/// retained guard band, of which the outcome's vectors are the leading columns.
///
/// `images`, when present, holds `Xᵀ·Q_i` for exactly the blocks the vectors
/// are combinations of, so the same coefficients lift them to `Xᵀ·vectors`.
fn finish(
    blocks: &[Mat<f64>],
    images: Option<&[Mat<f64>]>,
    stage: &Stage,
    width: usize,
    n: usize,
    restarts: usize,
) -> (BlockKrylovOutcome, Mat<f64>) {
    let guard = stage.coefficients.ncols();
    let retained = lift_ritz_vectors(blocks, stage.coefficients.as_ref(), guard, width, n);
    let vectors = leading_columns(&retained, stage.output);
    (outcome(images, stage, vectors, width, restarts), retained)
}

/// [`finish`] where the solver returns and no restart wants the guard band: its
/// lift is narrowed to the returned columns in place rather than copied from.
/// With the trailing block already let go by the caller, that is two
/// `n × width` matrices fewer at the fit's high-water mark.
fn finish_returning(
    blocks: &[Mat<f64>],
    images: Option<&[Mat<f64>]>,
    stage: &Stage,
    width: usize,
    n: usize,
    restarts: usize,
) -> BlockKrylovOutcome {
    let guard = stage.coefficients.ncols();
    let mut vectors = lift_ritz_vectors(blocks, stage.coefficients.as_ref(), guard, width, n);
    vectors.truncate(n, stage.output.min(guard));
    outcome(images, stage, vectors, width, restarts)
}

/// The outcome for the Ritz `vectors` of `stage`, with `Xᵀ·vectors` lifted from
/// the factor images beside them.
fn outcome(
    images: Option<&[Mat<f64>]>,
    stage: &Stage,
    vectors: Mat<f64>,
    width: usize,
    restarts: usize,
) -> BlockKrylovOutcome {
    let factor_products = images.and_then(|images| {
        debug_assert_eq!(images.len() * width, stage.coefficients.nrows());
        images.first().map(|first| {
            lift_ritz_vectors(
                images,
                stage.coefficients.as_ref(),
                stage.output,
                width,
                first.nrows(),
            )
        })
    });
    BlockKrylovOutcome {
        values: stage.values.clone(),
        vectors,
        passes: stage.passes,
        converged: stage.converged,
        determined: stage.determined,
        max_relative_residual: stage.max_relative_residual,
        boundary_gap: stage.boundary_gap,
        restarts,
        factor_products,
    }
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

/// Deterministic pseudo-random start block with the constant direction removed.
///
/// The standardized genotype columns are centered, so `Xᵀ1 = 0` and `C·1 = 0`:
/// the all-ones vector spans the operator's null direction. Any component along
/// it is wasted — worse, seeding *with* it makes the whole Krylov sequence zero
/// in exact arithmetic. Projecting it out costs one pass over the block.
///
/// SplitMix64 rather than `rand`, so a fit reproduces bit-for-bit across runs,
/// machines and dependency bumps.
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
        for row in 0..n {
            block[(row, col)] = next();
        }
    }
    remove_constant_direction(block.as_mut());
    block
}

/// Rebuild a start block from the retained Ritz directions, padding with fresh
/// pseudo-random ones only where the block is wider than what was retained.
///
/// The guard band is the point: a restart carries whatever the basis had converged
/// behind the last requested pair too, instead of regenerating the same deterministic
/// padding every time.
///
/// Only the padding has its constant direction removed. The retained columns
/// are approximate eigenvectors of the operator being solved; projecting them
/// perturbs the answer rather than cleaning it up.
fn restart_block(
    retained: &Mat<f64>,
    n: usize,
    width: usize,
    seed: u64,
    restart_index: usize,
) -> Mat<f64> {
    let carried = retained.ncols().min(width);
    let mut block = Mat::<f64>::zeros(n, width);
    for col in 0..carried {
        for row in 0..n {
            block[(row, col)] = retained[(row, col)];
        }
    }
    if carried < width {
        // The padding is stirred by the restart index so that two restarts do
        // not explore the same fresh directions, while a rerun of the same fit
        // still reproduces bit for bit.
        let padding_seed = seed
            .wrapping_add(0x51_7C_C1_B7_27_22_0A_95)
            .wrapping_add((restart_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let padding = random_start_block(n, width - carried, padding_seed);
        for col in carried..width {
            for row in 0..n {
                block[(row, col)] = padding[(row, col - carried)];
            }
        }
    }
    orthonormalize(block.as_mut());
    block
}

fn remove_constant_direction(mut block: MatMut<'_, f64>) {
    let n = block.nrows();
    if n == 0 {
        return;
    }
    for col in 0..block.ncols() {
        let mut sum = 0.0;
        for row in 0..n {
            sum += block[(row, col)];
        }
        let mean = sum / n as f64;
        for row in 0..n {
            block[(row, col)] -= mean;
        }
    }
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
        matmul(along.as_mut(), Accum::Add, taken.as_ref(), beta.as_ref(), 1.0, Par::Seq);
        let mut product = Mat::<f64>::zeros(width, width);
        matmul(product.as_mut(), Accum::Replace, r.as_ref(), beta.as_ref(), 1.0, Par::Seq);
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
        .map(|col| (0..block.nrows()).map(|row| block[(row, col)].powi(2)).sum::<f64>())
        .fold(0.0, f64::max)
        .sqrt();
    f64::EPSILON * 64.0 * (block.nrows() as f64).sqrt() * longest
}

/// Makes the columns of `block` orthonormal. Returns the upper-triangular `R` with
/// `block = Q·R`, and the rank: a column that depends on those before it becomes 0.
pub(crate) fn orthonormalize(block: MatMut<'_, f64>) -> (Mat<f64>, usize) {
    let noise = rounding_error(block.rb());
    orthonormalize_panels(block, noise)
}

/// [`orthonormalize`], given the length up to which a column is rounding error.
///
/// Why in panels rather than the textbook column loop: `n` is the sample count,
/// 100k–500k in a real fit, and a scalar modified Gram–Schmidt sweeps the whole
/// `n × b` block once per (column, earlier-column) pair. That is `O(n b²)` in
/// serial scalar loads with no parallelism — at `n = 500k` and `b = 60`, tens of
/// gigabytes of memory traffic, which can rival the genome pass this function
/// exists to protect. So everything *across* panels is `matmul`, and only the `p × p`
/// interior of a panel stays scalar.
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
            panel[(row, col)] = if collapsed { 0.0 } else { panel[(row, col)] / length };
        }
        rank += usize::from(!collapsed);
    }
    (r, rank)
}

fn copy_into(dst: &mut Mat<f64>, src: MatRef<'_, f64>, rows: usize, cols: usize) {
    for col in 0..cols {
        for row in 0..rows {
            dst[(row, col)] = src[(row, col)];
        }
    }
}

fn leading_columns(mat: &Mat<f64>, cols: usize) -> Mat<f64> {
    let cols = cols.min(mat.ncols());
    let mut out = Mat::<f64>::zeros(mat.nrows(), cols);
    copy_into(&mut out, mat.as_ref(), mat.nrows(), cols);
    out
}

/// `T = (H + Hᵀ)/2`.
///
/// `C` is self-adjoint, so `H = KᵀCK` is symmetric in exact arithmetic and the
/// asymmetry is pure floating-point error. Forcing the symmetry is what lets
/// Rayleigh–Ritz be a *symmetric* eigendecomposition — real eigenvalues,
/// orthonormal `S`, both of which the rest of this module assumes. The part
/// removed here is not discarded: `H s − θ s = (H − T)s` is one of the two
/// terms of the residual, so it is measured rather than assumed away.
fn symmetric_part(h: MatRef<'_, f64>) -> Mat<f64> {
    let dim = h.nrows();
    let mut t = Mat::<f64>::zeros(dim, dim);
    for col in 0..dim {
        for row in 0..dim {
            t[(row, col)] = 0.5 * (h[(row, col)] + h[(col, row)]);
        }
    }
    t
}

fn dense_eigen_desc<E>(mat: MatRef<'_, f64>) -> Result<(Vec<f64>, Mat<f64>), BlockKrylovError<E>> {
    let (values, vectors) = self_adjoint_eigen_seq(mat, Side::Lower)
        .map_err(|err| BlockKrylovError::Eigen(format!("{err:?}")))?;
    let values = values.as_ref();
    let vectors = vectors.as_ref();
    let dim = mat.nrows();

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| {
        values[b]
            .partial_cmp(&values[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut sorted_values = Vec::with_capacity(dim);
    let mut sorted_vectors = Mat::<f64>::zeros(dim, dim);
    for (out_col, &src_col) in order.iter().enumerate() {
        sorted_values.push(values[src_col]);
        for row in 0..dim {
            sorted_vectors[(row, out_col)] = vectors[(row, src_col)];
        }
    }

    Ok((sorted_values, sorted_vectors))
}

/// Exact residual of every certified Ritz pair, from the projection alone.
///
/// Each step recorded `C Q_l = Σ_{i≤l} Q_i H_il + Q_{l+1} B_l` *as executed*,
/// coefficients and all, so over the retained basis `K`
///
/// ```text
///   C K = K H + Q_{j+1} B_j E_jᵀ
/// ```
///
/// describes the arithmetic that ran rather than its exact-arithmetic
/// idealization. With `u = K s` and `T s = θ s`,
///
/// ```text
///   C u − θ u = K (H s − θ s) + Q_{j+1} B_j s_tail
/// ```
///
/// and `[K | Q_{j+1}]` is orthonormal, so the two terms are orthogonal and
///
/// ```text
///   ‖C u − θ u‖² = ‖H s − θ s‖² + ‖B_j s_tail‖².
/// ```
///
/// The first term is exactly what a block-tridiagonal assembly drops: it is
/// `(H − T)s`, the asymmetry of the executed projection, zero only in exact
/// arithmetic. Keeping it is the difference between a certificate about this
/// run and a certificate about an idealized one.
///
/// One assumption survives — the orthonormality of `[K | Q_{j+1}]` — and that is
/// what the two rounds of [`extend_basis`] exist to hold at `O(ε)`. A column they
/// drop was rounding error of its block.
///
/// Everything here is projected-size, a few hundred square, so the certificate
/// costs no genotype I/O.
fn ritz_residuals(
    h: MatRef<'_, f64>,
    theta: &[f64],
    beta: MatRef<'_, f64>,
    s: MatRef<'_, f64>,
    keep: usize,
    width: usize,
) -> Vec<f64> {
    let dim = s.nrows();
    if keep == 0 {
        return Vec::new();
    }
    if dim < width {
        return vec![f64::INFINITY; keep];
    }
    let s_keep = s.subcols(0, keep);

    // Interior: ‖H s − θ s‖, i.e. ‖(H − T) s‖.
    let mut interior = Mat::<f64>::zeros(dim, keep);
    matmul(interior.as_mut(), Accum::Replace, h, s_keep, 1.0, Par::Seq);
    for col in 0..keep {
        let value = theta[col];
        for row in 0..dim {
            interior[(row, col)] -= value * s_keep[(row, col)];
        }
    }

    // Trailing: ‖B_j s_tail‖, the part that leaves the retained basis.
    let mut trailing = Mat::<f64>::zeros(width, keep);
    matmul(
        trailing.as_mut(),
        Accum::Replace,
        beta,
        s_keep.subrows(dim - width, width),
        1.0,
        Par::Seq,
    );

    (0..keep)
        .map(|col| {
            let mut square = 0.0;
            for row in 0..dim {
                square += interior[(row, col)] * interior[(row, col)];
            }
            for row in 0..width {
                square += trailing[(row, col)] * trailing[(row, col)];
            }
            square.sqrt()
        })
        .collect()
}

/// `U = K · S[:, ..keep]`, accumulated block by block so the full basis is never
/// copied into one matrix.
fn lift_ritz_vectors(
    blocks: &[Mat<f64>],
    s: MatRef<'_, f64>,
    keep: usize,
    width: usize,
    n: usize,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(n, keep);
    for (j, block) in blocks.iter().enumerate() {
        let base = j * width;
        if base >= s.nrows() {
            break;
        }
        let rows = width.min(s.nrows() - base);
        let mut coeff = Mat::<f64>::zeros(rows, keep);
        for col in 0..keep {
            for row in 0..rows {
                coeff[(row, col)] = s[(base + row, col)];
            }
        }
        let block_view = block.as_ref().subcols(0, rows);
        mul_rows(out.as_mut(), Accum::Add, block_view, coeff.as_ref(), 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operator with an exactly known spectrum whose application costs `O(n·b)`.
    ///
    /// The suite has to run at a sample count where the block is genuinely much
    /// narrower than the space: that is the regime this solver is written for,
    /// and the only one in which "Krylov convergence" is being tested at all. A
    /// `V diag(λ) Vᵀ` built from a dense random `V` cannot go there — the setup
    /// alone is `O(n³)`.
    ///
    /// So `V = I − 2vvᵀ`, a Householder reflector: orthonormal and self-inverse,
    /// which makes the eigenvalues exactly `λ` and the eigenvectors exactly the
    /// columns of `V`, while an application is two rank-1 updates. A Krylov
    /// method is orthogonally equivariant and the start block is random, so a
    /// reflector is as general a basis as a Haar-random one for this purpose.
    ///
    /// `spectrum` must be non-increasing, so that eigenvalue `i` and
    /// `eigenvector(i)` are the `i`-th largest pair.
    struct ReflectedSpectrum {
        spectrum: Vec<f64>,
        reflector: Vec<f64>,
    }

    fn reflected(spectrum: Vec<f64>, seed: u64) -> ReflectedSpectrum {
        let n = spectrum.len();
        let raw = random_start_block(n, 1, seed);
        let mut square = 0.0;
        for row in 0..n {
            square += raw[(row, 0)] * raw[(row, 0)];
        }
        let inv = square.sqrt().recip();
        let reflector: Vec<f64> = (0..n).map(|row| raw[(row, 0)] * inv).collect();
        ReflectedSpectrum {
            spectrum,
            reflector,
        }
    }

    impl ReflectedSpectrum {
        /// The exact `i`-th eigenvector, `V e_i = e_i − 2 v_i v`.
        fn eigenvector(&self, i: usize) -> Vec<f64> {
            let n = self.spectrum.len();
            let scale = 2.0 * self.reflector[i];
            let mut out: Vec<f64> = (0..n).map(|row| -scale * self.reflector[row]).collect();
            out[i] += 1.0;
            out
        }

        fn exact_basis(&self, k: usize) -> Mat<f64> {
            let n = self.spectrum.len();
            let mut out = Mat::<f64>::zeros(n, k);
            for col in 0..k {
                let vector = self.eigenvector(col);
                for row in 0..n {
                    out[(row, col)] = vector[row];
                }
            }
            out
        }
    }

    /// `C = V·diag(λ)·Vᵀ = X·Xᵀ` with `X = V·diag(√λ)`, and `V` is symmetric, so
    /// the factor image `Xᵀq = diag(√λ)·(Vq)` is the reflected vector the
    /// application computes anyway. Every spectrum in this suite is
    /// non-negative, which is what makes the square root real.
    impl BlockOperator for ReflectedSpectrum {
        type Error = std::convert::Infallible;

        fn dim(&self) -> usize {
            self.spectrum.len()
        }

        fn factor_rows(&self) -> Option<usize> {
            Some(self.spectrum.len())
        }

        fn apply_block(
            &self,
            mut out: MatMut<'_, f64>,
            mut factor: Option<MatMut<'_, f64>>,
            q: MatRef<'_, f64>,
        ) -> Result<(), Self::Error> {
            let n = self.spectrum.len();
            for col in 0..q.ncols() {
                let mut projection = 0.0;
                for row in 0..n {
                    projection += self.reflector[row] * q[(row, col)];
                }
                let mut reprojection = 0.0;
                for row in 0..n {
                    let reflected = q[(row, col)] - 2.0 * projection * self.reflector[row];
                    if let Some(factor) = factor.as_mut() {
                        factor[(row, col)] = reflected * self.spectrum[row].sqrt();
                    }
                    let scaled = reflected * self.spectrum[row];
                    out[(row, col)] = scaled;
                    reprojection += self.reflector[row] * scaled;
                }
                for row in 0..n {
                    out[(row, col)] -= 2.0 * reprojection * self.reflector[row];
                }
            }
            Ok(())
        }
    }

    /// `100·ratio^i + floor`, padded to `n` — a clean geometric head over a flat
    /// tail, non-increasing by construction.
    fn geometric(n: usize, ratio: f64, floor: f64) -> Vec<f64> {
        (0..n)
            .map(|i| 100.0 * ratio.powi(i as i32) + floor)
            .collect()
    }

    fn assert_values_match(values: &[f64], expected: &[f64], tolerance: f64) {
        for (idx, value) in values.iter().enumerate() {
            let target = expected[idx];
            assert!(
                (value - target).abs() <= tolerance * target.abs().max(1.0),
                "eigenvalue {idx}: got {value}, expected {target}"
            );
        }
    }

    /// True `max_i ‖C u_i − θ_i u_i‖ / |θ_i|`, measured with the operator.
    fn measured_relative_residual(op: &ReflectedSpectrum, outcome: &BlockKrylovOutcome) -> f64 {
        let u = &outcome.vectors;
        let mut image = Mat::<f64>::zeros(u.nrows(), u.ncols());
        op.apply_block(image.as_mut(), None, u.as_ref())
            .expect("apply");
        let mut worst = 0.0f64;
        for col in 0..u.ncols() {
            let value = outcome.values[col];
            let residual: f64 = (0..u.nrows())
                .map(|row| {
                    let r = image[(row, col)] - value * u[(row, col)];
                    r * r
                })
                .sum::<f64>()
                .sqrt();
            worst = worst.max(residual / value.abs().max(RITZ_SCALE_FLOOR));
        }
        worst
    }

    #[test]
    fn the_reported_residual_is_the_residual() {
        // The load-bearing test for the projected operator. `max_relative_residual`
        // is not advertised as a bound but as *the* residual of the pairs being
        // returned, so it is checked against `‖C u − θ u‖` measured directly —
        // and checked at several points along the trajectory, while the residual
        // is still large enough that the comparison discriminates. A projection
        // that describes an idealized recurrence rather than the executed one
        // shows up here, and nowhere else in the suite.
        let n = 1500;
        let k = 5;
        // Slow decay on purpose: the residual has to stay well above roundoff
        // for several passes or the comparison is vacuous.
        let op = reflected(geometric(n, 0.95, 1.0), 41);

        for budget in [2usize, 3, 4, 6] {
            let mut params = BlockKrylovParams::auto(k, n, 1 << 30);
            params.max_passes = budget;
            params.min_passes = budget;
            // Unsatisfiable, so the run always spends its whole budget and is
            // sampled mid-flight rather than at its own stopping point.
            params.residual_tol = 0.0;
            let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");

            assert_eq!(outcome.passes, budget);

            let measured = measured_relative_residual(&op, &outcome);
            assert!(
                measured > 1e-9,
                "budget {budget}: residual {measured} is already at roundoff, so this \
                 comparison would prove nothing"
            );
            assert!(
                (outcome.max_relative_residual - measured).abs() <= 1e-6 * measured,
                "budget {budget}: reported {} but the true residual is {measured}",
                outcome.max_relative_residual
            );
        }
    }

    #[test]
    fn solver_output_does_not_depend_on_the_thread_count() {
        // Wide enough that the Gram-Schmidt products split into several row
        // leaves, so the comparison exercises the partitioned kernels.
        let n = 20_000;
        let k = 6;
        let params = BlockKrylovParams::auto(k, n, 1 << 30);
        let width = params.block_width;
        assert!(
            n.div_ceil(crate::map::partitioned::leaf_rows(n, width * width)) > 1,
            "the fixture must split its products into several leaves"
        );
        let op = reflected(geometric(n, 0.8, 1.0), 21);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool")
                .install(|| block_krylov_eigen(&op, k, params).expect("solver runs"))
        };
        let same_bits = |lhs: &Mat<f64>, rhs: &Mat<f64>| {
            lhs.nrows() == rhs.nrows()
                && lhs.ncols() == rhs.ncols()
                && (0..lhs.ncols()).all(|col| {
                    (0..lhs.nrows())
                        .all(|row| lhs[(row, col)].to_bits() == rhs[(row, col)].to_bits())
                })
        };

        let serial = run(1);
        for threads in [2, 3, 8] {
            let parallel = run(threads);
            assert_eq!(
                serial.passes, parallel.passes,
                "passes at {threads} threads"
            );
            assert_eq!(
                serial.restarts, parallel.restarts,
                "restarts at {threads} threads"
            );
            assert_eq!(
                serial.max_relative_residual.to_bits(),
                parallel.max_relative_residual.to_bits(),
                "residual at {threads} threads"
            );
            assert_eq!(
                serial.determined, parallel.determined,
                "determined pairs at {threads} threads"
            );
            assert!(
                serial
                    .values
                    .iter()
                    .zip(&parallel.values)
                    .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits()),
                "values at {threads} threads"
            );
            assert!(
                same_bits(&serial.vectors, &parallel.vectors),
                "vectors at {threads} threads"
            );
            match (&serial.factor_products, &parallel.factor_products) {
                (Some(lhs), Some(rhs)) => {
                    assert!(same_bits(lhs, rhs), "factor products at {threads} threads")
                }
                (None, None) => {}
                _ => panic!("factor products present at one thread count only"),
            }
        }
    }

    #[test]
    fn recovers_a_well_separated_spectrum() {
        let n = 1500;
        let spectrum = geometric(n, 0.75, 1.0);
        let op = reflected(spectrum.clone(), 11);

        let params = BlockKrylovParams::auto(8, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 8, params).expect("solver runs");

        assert!(outcome.converged, "solver should converge on a clean gap");
        assert_eq!(outcome.vectors.ncols(), 8);
        assert_eq!(outcome.determined, 8);
        assert_values_match(&outcome.values, &spectrum, 1e-6);
    }

    #[test]
    fn costs_far_fewer_passes_than_the_krylov_dimension() {
        let n = 2000;
        let spectrum: Vec<f64> = (0..n)
            .map(|i| 50.0 * 0.5f64.powi(i.min(60) as i32))
            .collect();
        let op = reflected(spectrum.clone(), 12);

        let params = BlockKrylovParams::auto(10, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 10, params).expect("solver runs");

        assert!(outcome.converged);
        // The whole point: the block is 18 wide, so six passes stand in for a
        // 108-dimensional Krylov space that a scalar Arnoldi would pay 108
        // operator applications to build.
        assert!(
            outcome.passes <= 6,
            "expected a handful of passes, took {}",
            outcome.passes
        );
        assert_values_match(&outcome.values, &spectrum, 1e-6);
    }

    #[test]
    fn a_last_axis_like_the_next_one_is_given_and_not_counted() {
        // The last axis asked for shares its eigenvalue with the one behind it, to the
        // bit or to a part in 1e5: it is whatever mixture of the two the arithmetic
        // landed on. It is still at the tolerance, and the four before it are what
        // they are.
        let n = 1500;
        for behind in [25.0, 25.0 * (1.0 - 1e-5)] {
            let mut spectrum = vec![100.0, 80.0, 60.0, 40.0, 25.0, behind, 12.0, 9.0, 7.0, 5.0];
            while spectrum.len() < n {
                let last = *spectrum.last().expect("non-empty");
                spectrum.push(last * 0.9);
            }
            let op = reflected(spectrum.clone(), 13);
            let params = BlockKrylovParams::auto(5, n, 1 << 30);
            let outcome = block_krylov_eigen(&op, 5, params).expect("solver runs");

            assert_eq!(outcome.vectors.ncols(), 5);
            assert!(outcome.max_relative_residual <= params.residual_tol);
            assert_eq!(outcome.determined, 4, "gap {:?}", outcome.boundary_gap);
            assert_values_match(&outcome.values, &spectrum, 1e-6);
        }
    }

    #[test]
    fn a_flat_spectrum_is_a_basis_and_no_axis_of_it_is_determined() {
        // A slowly decaying tail with no gap anywhere: eight directions with the most
        // variance, none of which stands apart from the next.
        let n = 1000;
        let spectrum: Vec<f64> = (0..n).map(|i| 10.0 - 0.002 * i as f64).collect();
        let op = reflected(spectrum.clone(), 16);

        let params = BlockKrylovParams::auto(8, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 8, params).expect("solver runs");

        assert!(outcome.converged, "residual {:.3e}", outcome.max_relative_residual);
        assert_eq!(outcome.determined, 0);
        assert_values_match(&outcome.values, &spectrum, BASIS_RESIDUAL);
        assert!(outcome.passes <= params.max_passes);
    }

    #[test]
    fn a_basis_budget_that_forces_restarts_still_converges() {
        // A budget too small to hold more than the two blocks that make a Krylov
        // space at all, so the solver restarts every other pass. What each
        // restart carries is the whole guard band, not just the k columns being
        // returned; a restart that kept only k and re-padded with the same
        // deterministic random directions would be throwing away most of a pass
        // every time.
        let n = 1200;
        let spectrum = geometric(n, 0.8, 1.0);
        let op = reflected(spectrum.clone(), 23);

        let mut params = BlockKrylovParams::auto(6, n, 1);
        // Convergence cannot be declared before the depth ceiling forces the
        // first restart, so this run exercises the restart path deterministically.
        params.min_passes = 4;
        params.max_passes = 16;
        let outcome = block_krylov_eigen(&op, 6, params).expect("solver runs");

        assert!(outcome.restarts >= 1, "the budget should have forced a restart");
        assert!(
            outcome.max_relative_residual <= params.residual_tol,
            "restarting is a memory strategy, not a reason to give up: residual {}",
            outcome.max_relative_residual
        );
        assert_values_match(&outcome.values, &spectrum, 1e-6);
        // A budget that cannot hold two blocks cannot hold their factor images
        // either. The caller is told so rather than handed products that were
        // never retained.
        assert!(outcome.factor_products.is_none());
    }

    /// `Xᵀ·U`, multiplied out directly with the operator's own factor.
    fn direct_factor_products(op: &ReflectedSpectrum, outcome: &BlockKrylovOutcome) -> Mat<f64> {
        let u = &outcome.vectors;
        let mut image = Mat::<f64>::zeros(u.nrows(), u.ncols());
        let mut products = Mat::<f64>::zeros(u.nrows(), u.ncols());
        op.apply_block(image.as_mut(), Some(products.as_mut()), u.as_ref())
            .expect("apply");
        products
    }

    fn assert_factor_products_match(op: &ReflectedSpectrum, outcome: &BlockKrylovOutcome) {
        let assembled = outcome
            .factor_products
            .as_ref()
            .expect("the images fit the budget, so the products were assembled");
        let direct = direct_factor_products(op, outcome);
        assert_eq!(assembled.nrows(), direct.nrows());
        assert_eq!(assembled.ncols(), outcome.vectors.ncols());
        for col in 0..direct.ncols() {
            for row in 0..direct.nrows() {
                let target = direct[(row, col)];
                assert!(
                    (assembled[(row, col)] - target).abs() <= 1e-10 * target.abs().max(1.0),
                    "Xᵀu at ({row},{col}): assembled {} but direct {target}",
                    assembled[(row, col)]
                );
            }
        }
    }

    #[test]
    fn the_factor_products_are_the_cross_products_of_the_returned_vectors() {
        // The pass this exists to save computes `Xᵀ·u` for the returned vectors
        // by streaming the data once more. The solver hands back the same
        // numbers assembled from images its own passes produced, and they have
        // to be the same numbers — checked here against a direct product.
        let n = 1500;
        let k = 6;
        let op = reflected(geometric(n, 0.85, 1.0), 14);

        let params = BlockKrylovParams::auto(k, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");
        assert!(outcome.converged);
        assert_eq!(outcome.restarts, 0);
        assert_factor_products_match(&op, &outcome);
    }

    #[test]
    fn a_restart_rebuilds_the_factor_products_from_the_new_basis() {
        // A block of 400 leaves the dense ceiling room for two blocks, so the
        // basis restarts every second pass however large the byte budget is.
        // What a restart carries is a sample-space block, which no pass has
        // applied yet; the products the solver returns must come from the
        // images of the basis the vectors are actually expressed in.
        let n = 1500;
        let k = 6;
        let op = reflected(geometric(n, 0.85, 1.0), 17);

        let mut params = BlockKrylovParams::auto(k, n, 1 << 30);
        params.block_width = 400;
        params.min_passes = 4;
        let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");
        assert!(outcome.restarts >= 1, "the dense ceiling should have forced a restart");
        assert!(outcome.converged);
        assert_factor_products_match(&op, &outcome);
    }

    /// The same operator with its factor hidden.
    struct Unfactored<'a>(&'a ReflectedSpectrum);

    impl BlockOperator for Unfactored<'_> {
        type Error = std::convert::Infallible;

        fn dim(&self) -> usize {
            self.0.dim()
        }

        fn apply_block(
            &self,
            out: MatMut<'_, f64>,
            factor: Option<MatMut<'_, f64>>,
            q: MatRef<'_, f64>,
        ) -> Result<(), Self::Error> {
            assert!(factor.is_none(), "an operator with no factor is never asked for one");
            self.0.apply_block(out, None, q)
        }
    }

    #[test]
    fn handing_back_the_factor_does_not_change_the_answer() {
        // Keeping the images is bookkeeping beside the iteration, not part of
        // it: with and without them the solve has to be the same arithmetic.
        let n = 1000;
        let op = reflected(geometric(n, 0.9, 1.0), 15);
        let params = BlockKrylovParams::auto(4, n, 1 << 30);

        let factored = block_krylov_eigen(&op, 4, params).expect("factored run");
        let plain = block_krylov_eigen(&Unfactored(&op), 4, params).expect("plain run");

        assert!(factored.factor_products.is_some());
        assert!(plain.factor_products.is_none());
        assert_eq!(factored.passes, plain.passes);
        assert_eq!(factored.restarts, plain.restarts);
        assert_eq!(factored.max_relative_residual, plain.max_relative_residual);
        assert_eq!(factored.determined, plain.determined);
        assert_eq!(factored.values, plain.values);
        for col in 0..factored.vectors.ncols() {
            for row in 0..factored.vectors.nrows() {
                assert_eq!(factored.vectors[(row, col)], plain.vectors[(row, col)]);
            }
        }
    }

    /// Four axes standing clear of a flat bulk whose neighbouring eigenvalues
    /// are about a part in ten thousand apart: a cohort with four ancestry axes,
    /// seen by a fit that asks for more components than there is structure.
    fn axes_over_a_flat_bulk(n: usize) -> Vec<f64> {
        let mut spectrum = vec![164.0, 162.0, 160.0, 155.0];
        let bulk = n - spectrum.len();
        spectrum.extend((0..bulk).map(|i| 2.62 - 0.5 * i as f64 / bulk as f64));
        spectrum
    }

    #[test]
    fn axes_past_the_structure_are_given_and_marked() {
        // Ten axes of a cohort with four: the four come back exact, the six behind
        // them as directions that carry the variance reported for them, and the count
        // says which is which. More passes would not change that count.
        let n = 1500;
        let k = 10;
        let spectrum = axes_over_a_flat_bulk(n);
        let op = reflected(spectrum.clone(), 23);
        let exact = op.exact_basis(4);
        for max_passes in [32, 64] {
            let mut params = BlockKrylovParams::auto(k, n, 1 << 30);
            params.max_passes = max_passes;
            let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");
            let residual = measured_relative_residual(&op, &outcome);

            assert_eq!(outcome.values.len(), k);
            assert!(
                outcome.converged && residual <= BASIS_RESIDUAL,
                "{} passes, residual {residual:.3e}",
                outcome.passes
            );
            assert_eq!(outcome.determined, 4, "gap {:?}", outcome.boundary_gap);
            assert!(outcome.passes < max_passes, "ran to the ceiling of {max_passes}");
            assert_values_match(&outcome.values[..4], &spectrum, 1e-12);
            assert_values_match(&outcome.values, &spectrum, BASIS_RESIDUAL);
            for col in 0..4 {
                let vector = |row: usize| outcome.vectors[(row, col)];
                let overlap: f64 = (0..n).map(|row| exact[(row, col)] * vector(row)).sum();
                let distance = (0..n)
                    .map(|row| (vector(row) - overlap.signum() * exact[(row, col)]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(distance <= 1e-10, "axis {col} is {distance:e} from the eigenvector");
            }
        }
    }

    #[test]
    fn a_tight_cluster_that_resolves_is_not_stopped() {
        // The boundary cuts a cluster far tighter than `CLUSTER_GAP`, but the
        // cluster stands clear of everything below it, so a few passes resolve
        // it. A small gap alone must never stop a fit.
        let n = 1500;
        let mut spectrum = vec![10.0, 9.0, 8.0, 7.0];
        spectrum.extend((0..12).map(|i| 5.0 - 1e-3 * i as f64));
        let rest = n - spectrum.len();
        spectrum.extend((0..rest).map(|i| 0.5 * 0.99f64.powi(i as i32)));
        let op = reflected(spectrum, 29);
        let params = BlockKrylovParams::auto(6, n, 1 << 30);

        let outcome = block_krylov_eigen(&op, 6, params).expect("solver runs");
        assert!(
            outcome.max_relative_residual <= params.residual_tol,
            "stopped after {} passes, residual {:.3e}",
            outcome.passes, outcome.max_relative_residual
        );
        assert_eq!(outcome.determined, 4);
        assert!(outcome.passes < params.max_passes);
    }

    /// The gap behind the last axis is measured on the right side of `CLUSTER_GAP`,
    /// here with a flat bulk behind it.
    #[test]
    fn a_run_knows_which_side_its_last_gap_is_on() {
        let n = 200;
        for (planted, apart) in [(4e-4, false), (9e-4, false), (1.1e-3, true), (3e-3, true)] {
            let mut spectrum = vec![9.0, 8.0, 7.0, 5.0];
            let behind = 5.0 * (1.0 - planted);
            let rest = n - spectrum.len();
            spectrum.extend((0..rest).map(|i| behind - 1.5 * i as f64 / rest as f64));
            let op = reflected(spectrum, 37);
            let params = BlockKrylovParams::auto(4, n, 1 << 30);
            let outcome = block_krylov_eigen(&op, 4, params).expect("solver runs");
            assert_eq!(
                outcome.determined,
                if apart { 4 } else { 3 },
                "gap {planted} measured as {:?} in {} passes",
                outcome.boundary_gap,
                outcome.passes
            );
        }
    }

    /// Three axes, and ten asked for: three come back, in place of seven directions of
    /// rounding error that no pass would settle.
    #[test]
    fn an_operator_of_low_rank_returns_as_many_pairs_as_it_has() {
        for n in [12, 300] {
            let mut spectrum = vec![0.0; n];
            spectrum[..3].copy_from_slice(&[5e4, 4e2, 3.0]);
            let op = reflected(spectrum.clone(), 5);
            let params = BlockKrylovParams::auto(10, n, 1 << 30);
            let outcome = block_krylov_eigen(&op, 10, params).expect("solver runs");
            assert!(outcome.converged, "{} passes", outcome.passes);
            assert_eq!(outcome.determined, 3);
            assert_eq!(outcome.values.len(), 3, "{:?}", outcome.values);
            assert_eq!(outcome.vectors.ncols(), 3);
            assert_values_match(&outcome.values, &spectrum, 1e-9);
        }
    }

    /// The basis fills the whole space within a few passes, and little of the last block
    /// is new: the answer has to be as exact there as anywhere.
    #[test]
    fn a_cohort_smaller_than_the_search_space_is_solved_to_rounding() {
        for (n, k) in [(12, 3), (50, 10), (60, 40), (200, 20), (200, 40), (300, 20)] {
            let mut spectrum = vec![30.0, 12.0, 8.0, 5.0];
            spectrum.extend((4..n).map(|i| 1.6 - 1.2 * (i - 4) as f64 / (n - 4) as f64));
            let op = reflected(spectrum.clone(), 43);
            let mut params = BlockKrylovParams::auto(k, n, 1 << 30);
            params.residual_tol = 1e-9;
            let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");
            let residual = measured_relative_residual(&op, &outcome);
            let passes = outcome.passes;

            assert!(residual <= 2e-9, "{n}, {k}: residual {residual:.1e} in {passes} passes");
            assert_eq!(outcome.determined, k, "{n}, {k}: {passes} passes");
            assert_values_match(&outcome.values, &spectrum, 1e-9);
            let mut overlap = Mat::<f64>::zeros(k, k);
            gram_rows(overlap.as_mut(), outcome.vectors.as_ref(), outcome.vectors.as_ref());
            let apart = (overlap - Mat::<f64>::identity(k, k)).as_ref().norm_l2();
            assert!(apart <= 1e-12, "{n}, {k}: off orthonormal by {apart:.1e}");
        }
    }

    /// A block that is almost inside the basis: what it adds is orthogonal to rounding,
    /// and the block is written out in full.
    #[test]
    fn a_block_almost_inside_the_basis_extends_it_exactly() {
        let (n, width) = (40, 10);
        let mut inside = random_start_block(n, width, 3);
        orthonormalize(inside.as_mut());
        let fresh = random_start_block(n, width, 4);
        let mixed = random_start_block(width, width, 5);
        let mut z = Mat::<f64>::zeros(n, width);
        mul_rows(z.as_mut(), Accum::Replace, inside.as_ref(), mixed.as_ref(), 1.0);
        // Three columns have a part in 1e12 of something new, the others nothing.
        for col in 0..3 {
            for row in 0..n {
                z[(row, col)] += 1e-12 * fresh[(row, col)];
            }
        }
        let image = z.clone();
        let (along, beta, rank) =
            extend_basis(&[inside.as_ref()], z.as_mut(), 0.0, orthonormalize_panels);
        assert_eq!(rank, 3);

        let mut shared = Mat::<f64>::zeros(width, width);
        gram_rows(shared.as_mut(), inside.as_ref(), z.as_ref());
        let along_basis = shared.as_ref().norm_l2();
        assert!(along_basis <= 1e-13, "{along_basis:.1e} along the basis");
        let mut rebuilt = Mat::<f64>::zeros(n, width);
        mul_rows(rebuilt.as_mut(), Accum::Replace, inside.as_ref(), along.as_ref(), 1.0);
        mul_rows(rebuilt.as_mut(), Accum::Add, z.as_ref(), beta.as_ref(), 1.0);
        assert!((rebuilt - image).as_ref().norm_l2() <= 1e-13);
    }

    /// Eighteen columns in three panels, all of them mixtures of three directions whose
    /// sizes lie four orders apart: three are found, and what is left of the other columns
    /// stays out of the later panels.
    #[test]
    fn columns_of_low_rank_leave_nothing_for_the_panels_behind_them() {
        let (n, width) = (300, 18);
        let directions = random_start_block(n, 3, 6);
        let shares = random_start_block(width, 3, 7);
        let mixture = Mat::from_fn(3, width, |row, col| [5e4, 4e2, 3.0][row] * shares[(col, row)]);
        let mut block = Mat::<f64>::zeros(n, width);
        mul_rows(block.as_mut(), Accum::Replace, directions.as_ref(), mixture.as_ref(), 1.0);
        let image = block.clone();
        let (r, rank) = orthonormalize(block.as_mut());
        assert_eq!(rank, 3);
        let mut rebuilt = Mat::<f64>::zeros(n, width);
        mul_rows(rebuilt.as_mut(), Accum::Replace, block.as_ref(), r.as_ref(), 1.0);
        let off = (rebuilt - &image).as_ref().norm_l2() / image.as_ref().norm_l2();
        assert!(off <= 1e-14, "{off:.1e} of the block is lost");
    }

    #[test]
    fn an_exhausted_krylov_space_is_a_complete_answer() {
        // Numerical rank loss: the operator's range is four-dimensional, so the
        // block runs out of directions long before the pass ceiling. That is a
        // finished eigenproblem, not a failure — but only if exhaustion is
        // measured against the size of the operator image rather than against a
        // fixed absolute threshold, which carries no meaning once `C` is scaled.
        let n = 800;
        let mut spectrum = vec![0.0; n];
        spectrum[0] = 50.0;
        spectrum[1] = 30.0;
        spectrum[2] = 18.0;
        spectrum[3] = 9.0;
        let op = reflected(spectrum.clone(), 27);

        let params = BlockKrylovParams::auto(3, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 3, params).expect("solver runs");

        assert!(outcome.converged, "an invariant subspace is a complete answer");
        assert!(
            outcome.passes <= 3,
            "exhaustion should be seen almost immediately, took {}",
            outcome.passes
        );
        assert_values_match(&outcome.values, &spectrum, 1e-8);
    }

    #[test]
    fn ritz_vectors_are_orthonormal_and_span_the_exact_subspace() {
        let n = 1500;
        let k = 6;
        let op = reflected(geometric(n, 0.85, 1.0), 14);

        let params = BlockKrylovParams::auto(k, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");
        assert!(outcome.converged);
        let u = &outcome.vectors;

        for a in 0..u.ncols() {
            for b in 0..u.ncols() {
                let dot: f64 = (0..u.nrows()).map(|row| u[(row, a)] * u[(row, b)]).sum();
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-8,
                    "U column {a}·{b} = {dot}, expected {expected}"
                );
            }
        }

        // Eigenvalues can be right while the subspace is wrong, so check the
        // subspace directly against the operator's exact eigenvectors.
        let mut overlap = Mat::<f64>::zeros(k, k);
        gram_rows(overlap.as_mut(), op.exact_basis(k).as_ref(), u.as_ref());
        let shared = overlap.as_ref().norm_l2().powi(2) / k as f64;
        assert!(
            1.0 - shared < 1e-8,
            "recovered subspace differs from the exact one by {}",
            1.0 - shared
        );
    }

    #[test]
    fn orthonormalize_returns_the_factor_it_promises() {
        // The residual certificate is stated in terms of the `R` this returns,
        // and the exhaustion signal in terms of its rank, so both are pinned
        // here rather than inferred from the solver converging.
        let n = 400;
        let width = 20;
        let mut block = random_start_block(n, width, 99);
        // Two exact duplicates: one inside a panel, one across a panel boundary,
        // since those take different paths through the blocking.
        for row in 0..n {
            let inside = block[(row, 2)];
            let across = block[(row, 3)];
            block[(row, 5)] = inside;
            block[(row, 13)] = across;
        }
        let original = block.clone();

        let (r, rank) = orthonormalize(block.as_mut());
        assert_eq!(rank, width - 2, "both duplicates must be reported as collapsed");

        for col in [5usize, 13] {
            for row in 0..n {
                assert_eq!(block[(row, col)], 0.0, "collapsed column {col} must be zeroed");
            }
        }

        for a in 0..width {
            if a == 5 || a == 13 {
                continue;
            }
            for b in 0..width {
                if b == 5 || b == 13 {
                    continue;
                }
                let dot: f64 = (0..n).map(|row| block[(row, a)] * block[(row, b)]).sum();
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "Q column {a}·{b} = {dot}, expected {expected}"
                );
            }
        }

        let mut product = Mat::<f64>::zeros(n, width);
        matmul(
            product.as_mut(),
            Accum::Replace,
            block.as_ref(),
            r.as_ref(),
            1.0,
            Par::Seq,
        );
        for col in 0..width {
            for row in 0..n {
                assert!(
                    (product[(row, col)] - original[(row, col)]).abs() < 1e-9,
                    "QR != Z at ({row},{col}): {} vs {}",
                    product[(row, col)],
                    original[(row, col)]
                );
            }
        }

        // R is upper triangular.
        for col in 0..width {
            for row in (col + 1)..width {
                assert_eq!(r[(row, col)], 0.0, "R is not upper triangular at ({row},{col})");
            }
        }
    }

    #[test]
    fn a_gap_counts_only_where_it_stays_open() {
        let theta = [100.0, 80.0, 40.0, 39.9];
        let count = |residuals: [f64; 4]| determined_pairs(&theta, &residuals, 3);
        assert_eq!(count([0.0; 4]), 3);
        // 40 stands 0.25% clear of 39.9, unless that one can still rise by 0.07.
        assert_eq!(count([0.0, 0.0, 0.0, 0.05]), 3);
        assert_eq!(count([0.0, 0.0, 0.0, 0.07]), 2);
        // A pair short of the tolerance ends the count, whatever comes behind it.
        assert_eq!(count([0.0, 1e-3, 0.0, 0.0]), 1);

        // Nothing behind the last pair: it is compared with 0.
        assert_eq!(residual_targets(&theta[..3], 3, 1e-6).len(), 3);
        assert_eq!(determined_pairs(&theta[..3], &[0.0; 3], 3), 3);
        // A gap that is closed already cannot open again, so nobody waits for it.
        assert_eq!(residual_targets(&[5.0, 4.999], 1, 1e-6)[1], f64::INFINITY);
    }

    #[test]
    fn a_residual_that_gets_there_in_time_is_waited_for() {
        let targets = [1e-6, 1e-6];
        let falling_by = |factor: f64| -> Vec<Vec<f64>> {
            (0..6).map(|pass| vec![1e-9, 1e-2 * factor.powi(pass)]).collect()
        };
        // Falling to a fifth each pass it needs one more; by 14 percent, some fifty.
        assert!(!out_of_reach(&falling_by(0.2), &targets, 1));
        assert!(out_of_reach(&falling_by(0.86), &targets, 10));
        assert!(!out_of_reach(&falling_by(0.86), &targets, 20));
        // Standing still, too few passes to tell, and nothing left to reach.
        assert!(out_of_reach(&falling_by(1.0), &targets, 1_000));
        assert!(!out_of_reach(&falling_by(1.0)[..RATE_WINDOW], &targets, 1));
        assert!(!out_of_reach(&falling_by(1.0), &[1e-6, 1.0], 1));
    }

    #[test]
    fn the_all_ones_direction_is_never_the_starting_vector() {
        // The regression this whole module exists downstream of: a centered
        // covariance annihilates 1, so a start block with any constant
        // component wastes it.
        let block = random_start_block(500, 8, 7);
        for col in 0..block.ncols() {
            let sum: f64 = (0..block.nrows()).map(|row| block[(row, col)]).sum();
            assert!(
                sum.abs() < 1e-9,
                "start column {col} carries a constant component: sum={sum}"
            );
        }
    }

    #[test]
    fn a_fit_is_reproducible_run_to_run() {
        // Scientific output: the same input must give bit-identical components,
        // which is why the start block comes from a fixed stream rather than
        // from entropy — restart padding included.
        let n = 1000;
        let op = reflected(geometric(n, 0.9, 1.0), 15);
        let mut params = BlockKrylovParams::auto(4, n, 1);
        params.min_passes = 4;
        params.max_passes = 10;

        let first = block_krylov_eigen(&op, 4, params).expect("first run");
        let second = block_krylov_eigen(&op, 4, params).expect("second run");

        assert!(first.restarts >= 1, "this run should exercise the restart path");
        assert_eq!(first.passes, second.passes);
        assert_eq!(first.restarts, second.restarts);
        assert_eq!(first.values, second.values, "eigenvalues must be identical");
        for col in 0..first.vectors.ncols() {
            for row in 0..first.vectors.nrows() {
                assert_eq!(
                    first.vectors[(row, col)],
                    second.vectors[(row, col)],
                    "vector entry ({row},{col}) differs between runs"
                );
            }
        }
    }

    #[test]
    fn a_null_operator_reports_no_positive_structure() {
        // Every direction is annihilated; the solver must terminate rather than
        // spin, and must not invent eigenvalues or read a cluster into a
        // spectrum that has no scale at all.
        let n = 600;
        let op = reflected(vec![0.0; n], 31);
        let params = BlockKrylovParams::auto(4, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 4, params).expect("solver runs");

        assert!(outcome.converged);
        assert_eq!(outcome.determined, 0);
        assert!(outcome.passes <= params.max_passes);
        for value in &outcome.values {
            assert!(value.abs() < 1e-10, "expected zero spectrum, got {value}");
        }
    }
}
