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
//!   for i ≤ j:   H_ij ← Q_iᵀ Z ; Z ← Z − Q_i H_ij     (twice, accumulating H)
//!   Q_{j+1} B_j = qr(Z)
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
//! A second, complementary criterion tracks the *subspace* rather than
//! individual vectors: the mean explained variance
//! `MEV = ‖U_prevᵀ U‖_F² / k` between successive Ritz bases. Nearly degenerate
//! PCs rotate freely within their eigenspace, so a per-vector test can report
//! non-convergence forever on a subspace that is in fact settled; MEV is
//! invariant to that rotation. Both must pass.
//!
//! While the basis is growing, `K_new`'s leading columns *are* `K_old`, so the
//! overlap `U_prevᵀ U` equals `S_prevᵀ S` with `S_prev` zero-padded — a few
//! hundred square rather than `n × k`. The `n`-sized lift is deferred to the
//! moments that genuinely need vectors: returning, and restarting.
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
//! # Passes that need not be exact
//!
//! If the pass over block `j` returns `C·Q_j + E_j`, the recurrence describes
//! the operator up to those errors, and a Ritz pair's true residual differs from
//! the projected one by `Σ_j E_j s_j`. The weight `s_j` of a Ritz vector in block
//! `j` falls as the solve converges: late blocks only correct what early ones
//! found. So early passes have to be accurate and late ones do not (inexact
//! Krylov methods: Bouras & Frayssé; Simoncini & Szyld). Once the residual is
//! small enough, and falling fast enough, that all passes still to come are
//! predicted to cost a tenth of the tolerance between them, the solver uses
//! [`BlockOperator::apply_block_coarse`].
//!
//! The prediction only chooses the pass. What counts is measured afterwards from
//! the weights themselves: `‖E‖·Σ‖s_j‖` over the coarse blocks is added to the
//! residual that is tested and reported, which then bounds the true one. Should
//! that term alone keep a pair above the tolerance, the solve restarts from its
//! Ritz block and stays exact.
//!
//! `T` must not average a coarse column with its mirror image, since that would
//! put half of `E_j` into the rows of converged vectors, undamped. The entry
//! from the earlier column is taken for both.
//!
//! # Clustered spectra
//!
//! Oversampling means `θ_{k+1}` is always computed, so the solver can see the
//! `k/k+1` gap it is being asked to split. When that gap is tight the requested
//! top-k is not a well-conditioned object on its own, and more depth does not
//! fix it: there is no unique k-dimensional invariant subspace to converge to.
//! Two things follow. The solver widens its guard band once — extra columns cost
//! arithmetic *inside* a pass, while extra depth costs another pass — and it
//! certifies the span of the whole straddling cluster rather than of exactly `k`
//! columns, reporting through [`BlockKrylovOutcome::truncation_splits_cluster`]
//! that the requested truncation cuts an eigenspace in half.
//!
//! # Boundaries no pass can resolve
//!
//! Some clusters are not worth splitting. Ask for ten components of a cohort
//! with four ancestry axes and the boundary lands in the noise bulk: the
//! cluster runs far past the guard band, so no widening certifies it, and the
//! residual at component ten falls too slowly to reach the tolerance before the
//! pass ceiling. Once the axes above the cluster are at roundoff and the
//! boundary's own rate, with a generous allowance for acceleration, cannot
//! reach the tolerance in the passes that remain, the solver stops and reports
//! exactly what the ceiling would have: `converged = false`, the residual, the
//! subspace change and the gap.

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

/// Columns orthogonalized as one panel in [`orthonormalize`].
///
/// Everything *across* panels is `matmul`; only the `p × p` interior of a panel
/// runs scalar. Widening the panel moves work out of GEMM and back into scalar
/// loops, narrowing it multiplies the number of GEMM calls over the finished
/// columns. Eight is near the minimum of that trade for the block widths this
/// solver uses (16–64) and sample counts in the hundreds of thousands.
const ORTHO_PANEL: usize = 8;

/// Passes over which the `k`-th residual's rate is measured before the solver
/// may conclude that the passes left cannot bring it to the tolerance.
const UNRESOLVABLE_WINDOW: usize = 4;

/// Factor by which the projection lets the `k`-th residual beat its measured
/// rate. Krylov convergence accelerates as neighbouring Ritz values settle: on
/// a 10k-sample, k = 20 fit the mean rate from pass sixteen until the residual
/// would reach the tolerance was 1.9 times the rate measured over passes
/// twelve to sixteen. A projection at the measured rate alone would stop fits
/// that are about to converge.
const UNRESOLVABLE_ALLOWANCE: f64 = 4.0;

/// Relative residual at or below which a leading Ritz pair counts as resolved.
/// The certificate bottoms out between `2e-15` and `8e-15` on real and
/// synthetic cohorts; this leaves two orders of magnitude of headroom and is
/// far below any `residual_tol` a fit uses.
const RESOLVED_RESIDUAL: f64 = 1e-12;

/// Share of `residual_tol` that the error of a coarse pass may be predicted to
/// cost before the solver asks for one.
const COARSE_SHARE: f64 = 0.1;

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

    /// Bound on `‖E‖₂/‖C‖₂` for the error `E` of [`Self::apply_block_coarse`],
    /// for an operator that has a cheaper, less accurate application.
    fn coarse_error(&self) -> Option<f64> {
        None
    }

    /// [`Self::apply_block`] to within [`Self::coarse_error`]. The solver calls
    /// it only when that is `Some`.
    fn apply_block_coarse(
        &self,
        out: MatMut<'_, f64>,
        factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), Self::Error> {
        self.apply_block(out, factor, q)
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
    /// Tolerance on `1 − MEV` between successive certified Ritz subspaces.
    pub mev_tol: f64,
    /// Byte budget for the retained Krylov basis; hitting it forces a restart.
    pub basis_budget_bytes: usize,
    /// Gap ratio `(θ_k − θ_{k+1}) / θ_k` below which the requested boundary is
    /// treated as spectrally clustered, triggering one guard-band widening
    /// rather than further depth, and certification of the cluster's span
    /// rather than of exactly `k` columns.
    pub cluster_gap: f64,
    /// Whether to stop as soon as the requested boundary cannot resolve before
    /// `max_passes`; see `boundary_unresolvable`. On in [`Self::auto`]. What is
    /// reported is what the ceiling reports at that pass, so switching it off
    /// changes only how many passes are spent before the same report.
    pub stop_when_unresolvable: bool,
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
    /// `max_passes` is a **pass economy, not a fallback**. Each pass is a whole
    /// traversal of a logical matrix that can run to terabytes, so a ceiling
    /// generous enough to "eventually get there" buys a multi-hour run instead
    /// of an answer — which is why the ceiling is reported pass by pass, and
    /// why a fit that reaches it is refused rather than shipped. But the
    /// ceiling has to cover the requests that *are* well posed. Eight passes
    /// covers continental structure, whose leading eigenvalues stand clear of
    /// the bulk; a within-population fit asking for sixteen components sits on
    /// a spectrum that flattens into noise almost immediately, and its
    /// residual shrinks by roughly a factor of two a pass. Observed on a
    /// 222k-sample European panel: `1.6e-2` after eight passes, still falling.
    /// Thirty-two reaches `1e-6` on that shape with margin; a request still
    /// short at thirty-two is a diagnosis, not a case for more scanning. The
    /// three causes, in order of likelihood: the requested `k` lands inside a
    /// near-degenerate cluster (see
    /// [`BlockKrylovOutcome::truncation_splits_cluster`] and `boundary_gap` —
    /// ask for a different `k`, not for more passes); the block is too narrow
    /// for the spectrum's decay, so each pass buys too little (widen
    /// `block_width`); or `residual_tol` is tighter than the operator's own
    /// accuracy can support. The first cause is recognised before the ceiling
    /// once measured progress shows the passes left cannot help; see
    /// `boundary_unresolvable`.
    pub fn auto(k: usize, dim: usize, basis_budget_bytes: usize) -> Self {
        let oversample = 32.min(8.max(k.div_ceil(2)));
        let block_width = (k + oversample).clamp(1, dim.max(1));
        Self {
            block_width,
            min_passes: 2,
            max_passes: Self::DEFAULT_MAX_PASSES,
            residual_tol: 1e-6,
            mev_tol: 1e-6,
            basis_budget_bytes,
            cluster_gap: 1e-3,
            stop_when_unresolvable: true,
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
    /// Whether both stopping criteria were met.
    pub converged: bool,
    /// Worst relative Ritz residual over the *certified* pairs — the returned
    /// ones, plus any straddling cluster they were certified with.
    pub max_relative_residual: f64,
    /// `1 − MEV` between the final two certified subspaces, once measurable.
    pub subspace_delta: f64,
    /// `(θ_k − θ_{k+1}) / θ_k` at the requested boundary, if it was observed.
    pub boundary_gap: Option<f64>,
    /// Times the basis was restarted, under the memory budget or to widen.
    pub restarts: usize,
    /// Leading Ritz pairs the stopping criteria were applied to. Equal to
    /// `values.len()` unless a cluster straddles the requested boundary, in
    /// which case the whole cluster was certified and only `k` returned.
    pub certified_components: usize,
    /// Set when `θ_k` and `θ_{k+1}` are closer than `cluster_gap`: the
    /// requested truncation cuts through a near-degenerate eigenspace, so which
    /// directions land inside the returned `k` is arbitrary within that
    /// eigenspace. The span is converged; the `k`-th column individually is not
    /// a meaningful object, and no amount of further work makes it one.
    pub truncation_splits_cluster: bool,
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
/// projection, and successive subspaces can be compared through their
/// coefficients while the basis is only growing. So the loop carries this, and
/// [`finish`] pays for vectors at the exits.
struct Stage {
    /// Ritz values for the returned pairs, descending.
    values: Vec<f64>,
    /// Ritz coefficients for the retained guard band, `dim × k_retained`.
    coefficients: Mat<f64>,
    /// Columns returned to the caller (`k`, or fewer if the projected problem
    /// is smaller).
    output: usize,
    /// Columns the stopping criteria were applied to; `>= output`.
    certified: usize,
    passes: usize,
    converged: bool,
    max_relative_residual: f64,
    subspace_delta: f64,
    boundary_gap: Option<f64>,
    splits_cluster: bool,
}

/// The previous iteration's certified subspace, in whichever representation is
/// still valid.
enum PreviousTop {
    None,
    /// Coefficients in the *current* Krylov basis. While that basis only grows,
    /// `K_new`'s leading `dim` columns are exactly `K_old`, so zero-padding
    /// these expresses the same vectors in the new basis and the overlap is a
    /// projected-size GEMM.
    Coefficients {
        s: Mat<f64>,
        dim: usize,
    },
    /// Sample-space copy. A restart rebuilds the basis from scratch, so the
    /// prefix relation is gone and the comparison has to happen in `n`. That
    /// costs one lift per restart, not one per pass.
    Lifted(Mat<f64>),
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
            subspace_delta: 0.0,
            boundary_gap: None,
            restarts: 0,
            certified_components: 0,
            truncation_splits_cluster: false,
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
    let mut width = params.block_width.clamp(1, width_cap);
    let mut widened = false;

    let mut passes = 0usize;
    let mut restarts = 0usize;
    let mut previous = PreviousTop::None;
    let mut best: Option<BlockKrylovOutcome> = None;

    let mut start = random_start_block(n, width, params.seed);
    orthonormalize(start.as_mut(), None);
    let factor_rows = op.factor_rows();
    let mut coarse_error = op.coarse_error();

    'restart: loop {
        // Depth limits, in bytes, recomputed here rather than once up front:
        // `width` grows when the guard band widens, and a budget derived from
        // the original width stops describing the allocation being made.
        //
        // This bounds the *retained basis* only. The true peak also carries the
        // trailing block `Q_{j+1}`, the start block's clone, the operator image
        // `Z`, the previous certified Ritz matrix and whatever scratch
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
        // `(boundary gap, relative residual of the k-th pair)` for every pass
        // over this basis. A restart changes the recurrence, so a rate measured
        // across one describes neither basis.
        let mut boundary_history: Vec<(Option<f64>, f64)> = Vec::new();
        // What a unit of coarse error in every pass from here on would cost the
        // worst residual: its latest value times `θ₁/θ` of the last certified
        // pair, summed as the geometric series its last decrease foretells.
        let mut exposure = f64::INFINITY;
        let mut last_relative = f64::INFINITY;
        // The first block a coarse pass was applied to; later ones are coarse too.
        let mut coarse_from: Option<usize> = None;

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
            if coarse_from.is_none()
                && coarse_error
                    .is_some_and(|error| error * exposure <= COARSE_SHARE * params.residual_tol)
            {
                coarse_from = Some(depth);
            }
            let factor = image.as_mut().map(|image| image.as_mut());
            if coarse_from.is_some() {
                op.apply_block_coarse(z.as_mut(), factor, blocks[depth].as_ref())
            } else {
                op.apply_block(z.as_mut(), factor, blocks[depth].as_ref())
            }
            .map_err(BlockKrylovError::Operator)?;
            passes += 1;
            if let (Some(retained), Some(image)) = (images.as_mut(), image) {
                retained.push(image);
            }

            // Scale reference for the exhaustion test, taken before anything is
            // subtracted: a Krylov space is exhausted when `C Q_j` lands
            // entirely inside the space already retained, which is a statement
            // about how much of `Z` *survives* the projection relative to how
            // much arrived — not about `Z`'s absolute size, which carries the
            // operator's units.
            let image_norm = frobenius_norm(z.as_ref());

            // Two rounds of block Gram–Schmidt against the whole retained
            // basis, keeping every coefficient. One round loses orthogonality
            // on a clustered spectrum, and the basis is what the Ritz vectors
            // are expressed in. This subsumes the three-term recurrence: the
            // rounds against `Q_j` and `Q_{j−1}` compute `A_j` and `B_{j−1}ᵀ`
            // from the vectors instead of assuming them, which is both cheaper
            // (two fewer products) and what makes `H` describe the executed
            // arithmetic.
            let col_base = depth * width;
            for _ in 0..2 {
                for (i, retained) in blocks.iter().enumerate() {
                    let mut coeff = Mat::<f64>::zeros(width, width);
                    gram_rows(coeff.as_mut(), retained.as_ref(), z.as_ref());
                    mul_rows(
                        z.as_mut(),
                        Accum::Add,
                        retained.as_ref(),
                        coeff.as_ref(),
                        -1.0,
                    );
                    let row_base = i * width;
                    for c in 0..width {
                        for r in 0..width {
                            h[(row_base + r, col_base + c)] += coeff[(r, c)];
                        }
                    }
                }
            }
            let residual_norm = frobenius_norm(z.as_ref());

            // Q_{j+1} B_j = qr(Z). The new block extends the Krylov basis that
            // the Ritz vectors are expressed in, so it must be retained.
            let mut beta = Mat::<f64>::zeros(width, width);
            let rank = orthonormalize(z.as_mut(), Some(beta.as_mut()));
            // `B_j` couples block `j` to block `j+1`. It is outside the window
            // the *current* Rayleigh–Ritz sees — that is exactly why it carries
            // the residual — and becomes an interior entry at the next step, so
            // it is written now and only while there is a block row to hold it.
            let beta_row = (depth + 1) * width;
            if beta_row + width <= max_dim {
                for c in 0..width {
                    for r in 0..width {
                        h[(beta_row + r, col_base + c)] = beta[(r, c)];
                    }
                }
            }
            blocks.push(z);

            // --- Rayleigh–Ritz on the true projected operator ---
            let dim = (depth + 1) * width;
            let window = h.as_ref().submatrix(0, 0, dim, dim);
            let exact_dim = coarse_from.map_or(dim, |from| from * width);
            let t = symmetric_part(window, exact_dim, width);
            let (theta, s) = dense_eigen_desc(t.as_ref())?;

            let available = theta.len();
            let output = k.min(available);
            // Guard band: what is carried across a restart. The block width is
            // the natural size — it is exactly what a restart block holds, so
            // carrying this much means a restart needs no random padding at all
            // and loses nothing it had converged.
            let guard = width.max(output).min(available);
            let (certified, splits_cluster) =
                certification_span(&theta, output, guard, params.cluster_gap);

            let boundary_gap =
                if available > output && output > 0 && theta[output - 1].abs() > RITZ_SCALE_FLOOR {
                    Some((theta[output - 1] - theta[output]) / theta[output - 1].abs())
                } else {
                    None
                };

            // Residuals from the projection alone — no extra genome pass.
            let residuals =
                ritz_residuals(window, &theta, beta.as_ref(), s.as_ref(), certified, width);
            let blurs = match (coarse_from, coarse_error) {
                (Some(from), Some(error)) => coarse_residuals(
                    s.as_ref(),
                    certified,
                    from..depth + 1,
                    width,
                    error * theta[0].abs(),
                ),
                _ => vec![0.0; certified],
            };
            let scale = |idx: usize| theta[idx].abs().max(RITZ_SCALE_FLOOR);
            let relative: Vec<f64> = residuals
                .iter()
                .zip(&blurs)
                .enumerate()
                .map(|(idx, (residual, blur))| (residual + blur) / scale(idx))
                .collect();
            let blurred = blurs
                .iter()
                .enumerate()
                .any(|(idx, blur)| blur / scale(idx) > params.residual_tol);
            let max_relative = relative
                .iter()
                .fold(0.0f64, |worst, value| worst.max(*value));
            boundary_history.push((boundary_gap, relative[output - 1]));
            let decay = max_relative / last_relative;
            exposure = if decay < 1.0 {
                max_relative * theta[0].abs() / scale(certified - 1) / (1.0 - decay)
            } else {
                f64::INFINITY
            };
            last_relative = max_relative;

            let mut coefficients = Mat::<f64>::zeros(dim, guard);
            copy_into(&mut coefficients, s.as_ref(), dim, guard);

            // Compared on the leading columns the two iterations have in
            // common, not on an exact column-count match. `certified` is
            // cluster-aware, so it moves as Ritz values settle around the
            // requested boundary — and requiring the counts to be equal made
            // any movement fall through to infinity, which left `subspace_ok`
            // permanently false and meant convergence could never be declared
            // at all. Measured on a 250k-sample fit: `subspace_delta` came out
            // infinite after eight passes, so the run reported non-convergence
            // no matter how small its residuals were.
            //
            // The leading Ritz vectors are the stable part of both subspaces,
            // so comparing `min(prior, current)` of them is the meaningful
            // question — is the subspace we keep re-finding the same one — and
            // it stays well defined while the guard band breathes.
            let subspace_delta = match &previous {
                PreviousTop::Coefficients {
                    s: prior,
                    dim: prior_dim,
                } if *prior_dim <= dim && prior.ncols() > 0 => {
                    let shared_cols = prior.ncols().min(certified);
                    // `K_new`'s leading `prior_dim` columns are `K_old`, so
                    // truncating the new coefficients to those rows expresses
                    // both subspaces in the same basis.
                    let shared = coefficients
                        .as_ref()
                        .subcols(0, shared_cols)
                        .subrows(0, *prior_dim);
                    1.0 - mev(prior.as_ref().subcols(0, shared_cols), shared)
                }
                PreviousTop::Lifted(prior) if prior.ncols() > 0 => {
                    let shared_cols = prior.ncols().min(certified);
                    let lifted = lift_ritz_vectors(
                        &blocks,
                        coefficients.as_ref().subcols(0, shared_cols),
                        shared_cols,
                        width,
                        n,
                    );
                    1.0 - mev(prior.as_ref().subcols(0, shared_cols), lifted.as_ref())
                }
                // Only the first iteration has nothing to compare against.
                _ => f64::INFINITY,
            };
            let mut carried = Mat::<f64>::zeros(dim, certified);
            copy_into(&mut carried, coefficients.as_ref(), dim, certified);
            previous = PreviousTop::Coefficients { s: carried, dim };

            let residual_ok = max_relative <= params.residual_tol;
            let subspace_ok = subspace_delta <= params.mev_tol;
            let enough_passes = passes >= params.min_passes;
            let converged = residual_ok && subspace_ok && enough_passes;

            // A fully exhausted Krylov space is a *complete* answer, not a
            // failure: the basis already spans an invariant subspace, so no
            // further pass can add information. Partial rank deficiency is not
            // exhaustion — the surviving columns still carry the recurrence,
            // and the collapsed ones only make the residual estimate
            // conservative (‖Q v‖ ≤ ‖v‖ when Q has zero columns), so the
            // residual test remains the authority on convergence.
            let roundoff = f64::EPSILON * 64.0 * (dim as f64).sqrt();
            let floor = match (coarse_from, coarse_error) {
                (Some(_), Some(error)) => error.max(roundoff),
                _ => roundoff,
            };
            let exhausted = rank == 0 || residual_norm <= floor * image_norm;
            // ...and it stays the authority when the space is spent. Exhaustion
            // is complete only in exact arithmetic; on a rank-deficient operator
            // (fewer variants than samples) the basis covers the range with
            // rounding error still in it, and the Ritz pairs it certified were
            // 1e-8 off in the eigenvalues with a residual of 7e-5. A residual
            // above tolerance is not converged, exhausted or not.
            let complete = exhausted && residual_ok;

            let current = Stage {
                values: theta[..output].to_vec(),
                coefficients,
                output,
                certified,
                passes,
                converged: converged || complete,
                max_relative_residual: max_relative,
                subspace_delta,
                boundary_gap,
                splits_cluster,
            };

            if converged || complete {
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

            if exhausted || blurred {
                if blurred {
                    coarse_error = None;
                }
                // No further pass can add a direction to this basis, so the
                // only way forward is a fresh one: restart from the lifted Ritz
                // block, which starts inside the range and refines the pairs
                // the way subspace iteration does. The pass ceiling still
                // bounds the work; at the ceiling the outcome is reported as
                // it is, unconverged.
                let (outcome, retained) =
                    finish(&blocks, images.as_deref(), &current, width, n, restarts);
                if passes >= params.max_passes {
                    return Ok(outcome);
                }
                previous = PreviousTop::Lifted(leading_columns(&retained, current.certified));
                best = Some(outcome);
                start = restart_block(&retained, n, width, params.seed, restarts);
                restarts += 1;
                continue 'restart;
            }

            // A clustered k/k+1 boundary is not fixed by more depth: PC k and
            // PC k+1 are rotating inside one near-degenerate eigenspace. Widen
            // the guard band once instead — extra columns are paid for inside a
            // pass, extra depth costs a whole new one.
            if !widened
                && enough_passes
                && residual_ok
                && boundary_gap.is_some_and(|gap| gap < params.cluster_gap)
                && width < width_cap
            {
                let (outcome, retained) =
                    finish(&blocks, images.as_deref(), &current, width, n, restarts);
                previous = PreviousTop::Lifted(leading_columns(&retained, current.certified));
                best = Some(outcome);
                widened = true;
                width = (width + width.div_ceil(2)).min(width_cap);
                start = restart_block(&retained, n, width, params.seed, restarts);
                restarts += 1;
                continue 'restart;
            }

            // A boundary inside a cluster the remaining passes cannot split:
            // the ceiling would report this same unconverged subspace, only
            // later. See `boundary_unresolvable`.
            if enough_passes
                && params.stop_when_unresolvable
                && boundary_unresolvable(
                    &boundary_history,
                    &relative,
                    &theta,
                    output,
                    passes,
                    &params,
                )
            {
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
                let (outcome, retained) =
                    finish(&blocks, images.as_deref(), &current, width, n, restarts);
                previous = PreviousTop::Lifted(leading_columns(&retained, current.certified));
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

    best.map(|outcome| BlockKrylovOutcome {
        restarts,
        ..outcome
    })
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
        max_relative_residual: stage.max_relative_residual,
        subspace_delta: stage.subspace_delta,
        boundary_gap: stage.boundary_gap,
        restarts,
        certified_components: stage.certified,
        truncation_splits_cluster: stage.splits_cluster,
        factor_products,
    }
}

/// How many leading Ritz pairs have to converge *together* for the requested
/// top-`k` to mean anything.
///
/// If `λ_k ≈ λ_{k+1}` there is no unique k-dimensional invariant subspace: the
/// two directions rotate freely inside one eigenspace, so a subspace test on
/// exactly `k` columns can oscillate forever while the eigenproblem is in fact
/// solved. What *is* well defined is the span of the whole cluster, so that is
/// what gets certified — and the caller is told separately that the truncation
/// it asked for cuts an eigenspace, because that is a property of the question
/// rather than a failure of the answer.
///
/// Returns `(columns to certify, whether the boundary splits a cluster)`.
fn certification_span(theta: &[f64], k: usize, cap: usize, gap_tol: f64) -> (usize, bool) {
    let available = theta.len();
    if k == 0 || k >= available {
        return (k.min(available), false);
    }
    if theta[0].abs() <= RITZ_SCALE_FLOOR {
        // No usable spectral scale: every gap is "tiny" and the statement is
        // empty. A null operator is not a cluster.
        return (k, false);
    }

    let relative_gap = |i: usize| {
        let scale = theta[i].abs().max(RITZ_SCALE_FLOOR);
        (theta[i] - theta[i + 1]) / scale
    };
    if relative_gap(k - 1) >= gap_tol {
        return (k, false);
    }

    let mut end = k;
    while end < available {
        if relative_gap(end - 1) >= gap_tol {
            break;
        }
        end += 1;
        if end > cap {
            // The cluster runs past the guard band this run is carrying, so
            // there is no cluster-level certificate on offer. Certify what was
            // asked for, and let the flag say why it may never settle.
            return (k, true);
        }
    }
    (end, true)
}

/// Whether the requested boundary sits in a cluster that the passes left before
/// the ceiling cannot resolve, so that iterating on would deliver the ceiling's
/// unconverged report later and change nothing in it that matters.
///
/// Ask for ten components of a cohort with four ancestry axes and the boundary
/// lands in the noise bulk, whose top eigenvalues sit a few parts in ten
/// thousand apart. The four axes reach roundoff within eight passes. The
/// residual at component ten falls by about fourteen percent a pass — the
/// Chebyshev rate for a gap that narrow — and would need some eighty passes to
/// reach the tolerance, so a 32-pass ceiling spends twenty-four more passes to
/// report `converged = false` over the same axes.
///
/// All three must hold on the latest pass:
///
/// * the `k/k+1` gap is below `cluster_gap`, so the truncation cuts a cluster;
/// * the leading pairs up to the first unresolved one are at the residual
///   floor, [`RESOLVED_RESIDUAL`], and end at a gap of at least `cluster_gap`,
///   so the axes above the cluster are already what more passes would return;
/// * over the last [`UNRESOLVABLE_WINDOW`] passes of this basis the `k`-th
///   residual fell at a rate that, even multiplied by
///   [`UNRESOLVABLE_ALLOWANCE`], cannot reach `residual_tol` in the passes
///   that remain.
///
/// The last keeps fits that converge today from stopping early: a cluster that
/// is resolving shows it in its rate. Nothing about the report changes — the
/// outcome is the one the ceiling would have produced at this pass, and a
/// caller that refuses unconverged fits refuses it with the same message.
fn boundary_unresolvable(
    history: &[(Option<f64>, f64)],
    relative: &[f64],
    theta: &[f64],
    output: usize,
    passes: usize,
    params: &BlockKrylovParams,
) -> bool {
    let remaining = params.max_passes.saturating_sub(passes);
    if remaining == 0 || history.len() <= UNRESOLVABLE_WINDOW {
        return false;
    }
    let (gap, boundary) = history[history.len() - 1];
    if !gap.is_some_and(|gap| gap < params.cluster_gap) {
        return false;
    }

    let resolved = relative
        .iter()
        .take(output)
        .take_while(|residual| **residual <= RESOLVED_RESIDUAL)
        .count();
    if resolved == 0 || resolved >= output {
        return false;
    }
    let scale = theta[resolved - 1].abs().max(RITZ_SCALE_FLOOR);
    if (theta[resolved - 1] - theta[resolved]) / scale < params.cluster_gap {
        return false;
    }

    let (_, earlier) = history[history.len() - 1 - UNRESOLVABLE_WINDOW];
    // Written so that NaN fails: an undefined residual never stops a fit.
    if !(boundary > params.residual_tol
        && boundary.is_finite()
        && earlier > 0.0
        && earlier.is_finite())
    {
        return false;
    }
    let rate = (earlier / boundary).ln() / UNRESOLVABLE_WINDOW as f64;
    (boundary / params.residual_tol).ln()
        > UNRESOLVABLE_ALLOWANCE * rate.max(0.0) * remaining as f64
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
/// The guard band is the point. The widening path fires exactly when
/// `θ_k ≈ θ_{k+1}` — it has just concluded that PC k and PC k+1 are one cluster
/// — so carrying only the first `k` would discard the approximation to the very
/// direction that triggered it. The memory-driven restart gains the same way:
/// it now carries whatever the basis had converged, instead of regenerating the
/// same deterministic padding on every restart.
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
    orthonormalize(block.as_mut(), None);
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

/// Block Gram–Schmidt QR: writes the upper-triangular factor into `r` when
/// requested and returns the numerical rank.
///
/// Why blocked rather than the textbook column loop: `n` is the sample count,
/// 100k–500k in a real fit, and a scalar modified Gram–Schmidt sweeps the whole
/// `n × b` block once per (column, earlier-column) pair. That is `O(n b²)` in
/// serial scalar loads with no parallelism — at `n = 500k` and `b = 60`, tens of
/// gigabytes of memory traffic, which can rival the genome pass this function
/// exists to protect. So columns are processed in narrow panels: everything
/// *across* panels is two `matmul` calls per round, and only the `p × p`
/// interior of a panel stays scalar.
///
/// Across panels the scheme is BCGS2 — block classical Gram–Schmidt applied
/// twice — which is the form with an `O(ε)` orthogonality bound; a single sweep
/// does not have one, and the regime a converging Krylov space enters is
/// exactly the near-rank-deficient one where that matters.
///
/// Three properties callers depend on, none of which the blocking may lose:
///
/// * `Z = Q R` for the returned `R`. `R` *is* the `B_j` of the recurrence, and
///   the residual certificate is stated in terms of it.
/// * Reorthogonalization, above.
/// * Rank deficiency reported rather than normalized away: a collapsed column
///   is how an exhausted Krylov space announces itself, and normalizing noise
///   would hand the basis a direction that means nothing.
///
/// The collapse threshold is relative to the block's own largest column. `Z` is
/// `C·Q` and carries the operator's units, so a fixed absolute threshold
/// quietly changes meaning when the covariance is rescaled.
pub(crate) fn orthonormalize(mut block: MatMut<'_, f64>, mut r: Option<MatMut<'_, f64>>) -> usize {
    let n = block.nrows();
    let width = block.ncols();
    if let Some(r) = r.as_mut() {
        r.fill(0.0);
    }
    if n == 0 || width == 0 {
        return 0;
    }

    let mut scale = 0.0f64;
    for col in 0..width {
        let mut square = 0.0;
        for row in 0..n {
            let value = block[(row, col)];
            square += value * value;
        }
        scale = scale.max(square.sqrt());
    }
    let drop_tol = f64::EPSILON * 64.0 * (n as f64).sqrt() * scale;

    let mut rank = 0usize;
    let mut start = 0usize;
    while start < width {
        let panel = ORTHO_PANEL.min(width - start);

        if start > 0 {
            let mut coeff = Mat::<f64>::zeros(start, panel);
            for _ in 0..2 {
                let (done, current) = block.rb_mut().split_at_col_mut(start);
                let done = done.into_const();
                let mut current = current.subcols_mut(0, panel);
                gram_rows(coeff.as_mut(), done, current.rb());
                mul_rows(current.rb_mut(), Accum::Add, done, coeff.as_ref(), -1.0);
                if let Some(r) = r.as_mut() {
                    for c in 0..panel {
                        for p in 0..start {
                            r[(p, start + c)] += coeff[(p, c)];
                        }
                    }
                }
            }
        }

        // Interior of the panel: the finished columns to its left are already
        // orthonormal and are not revisited, so this is plain MGS over at most
        // `ORTHO_PANEL` columns, twice for the same reason as above.
        for col in start..(start + panel) {
            for _ in 0..2 {
                for prev in start..col {
                    let mut dot = 0.0;
                    for row in 0..n {
                        dot += block[(row, prev)] * block[(row, col)];
                    }
                    if dot != 0.0 {
                        for row in 0..n {
                            let shift = dot * block[(row, prev)];
                            block[(row, col)] -= shift;
                        }
                        if let Some(r) = r.as_mut() {
                            r[(prev, col)] += dot;
                        }
                    }
                }
            }

            let mut norm_square = 0.0;
            for row in 0..n {
                norm_square += block[(row, col)] * block[(row, col)];
            }
            let norm = norm_square.sqrt();
            if let Some(r) = r.as_mut() {
                r[(col, col)] = norm;
            }

            // A NaN column collapses rather than being normalized into one.
            if norm.is_nan() || norm <= drop_tol {
                for row in 0..n {
                    block[(row, col)] = 0.0;
                }
                continue;
            }

            let inv = norm.recip();
            for row in 0..n {
                block[(row, col)] *= inv;
            }
            rank += 1;
        }

        start += panel;
    }

    rank
}

fn frobenius_norm(mat: MatRef<'_, f64>) -> f64 {
    let mut total = 0.0;
    for col in 0..mat.ncols() {
        for row in 0..mat.nrows() {
            total += mat[(row, col)] * mat[(row, col)];
        }
    }
    total.sqrt()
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
///
/// Only the leading `exact` columns come from exact passes. An entry between two
/// blocks of `width` that touches a later column is taken from the earlier one.
fn symmetric_part(h: MatRef<'_, f64>, exact: usize, width: usize) -> Mat<f64> {
    let dim = h.nrows();
    let mut t = Mat::<f64>::zeros(dim, dim);
    for col in 0..dim {
        for row in 0..dim {
            let (early, late) = (row.min(col), row.max(col));
            t[(row, col)] = if late >= exact && early / width != late / width {
                h[(late, early)]
            } else {
                0.5 * (h[(row, col)] + h[(col, row)])
            };
        }
    }
    t
}

/// `error·Σ_j ‖s_j‖` over the `coarse` blocks, for the leading `keep` columns of
/// `s`: the most that the errors of those passes can add to each residual.
fn coarse_residuals(
    s: MatRef<'_, f64>,
    keep: usize,
    coarse: std::ops::Range<usize>,
    width: usize,
    error: f64,
) -> Vec<f64> {
    (0..keep)
        .map(|col| {
            let weight: f64 = coarse
                .clone()
                .map(|block| frobenius_norm(s.submatrix(block * width, col, width, 1)))
                .sum();
            error * weight
        })
        .collect()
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
/// what the two rounds of reorthogonalization exist to hold at `O(ε)`. Columns
/// dropped by a rank-deficient QR only make the result conservative: `‖Q v‖ ≤
/// ‖v‖` when `Q` has zero columns.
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

/// Mean explained variance between two orthonormal bases: `‖AᵀB‖_F² / k`.
///
/// Invariant to rotations *within* a nearly degenerate eigenspace, which is
/// what makes it the right convergence test for PCA — individual eigenvectors
/// of a clustered spectrum never settle, but the subspace they span does.
///
/// Both arguments may be coefficient matrices rather than sample-space ones:
/// for `U = K S` with `K` orthonormal and shared, `U_prevᵀ U = S_prevᵀ S`, so
/// the same number comes out of a projected-size product.
fn mev(previous: MatRef<'_, f64>, current: MatRef<'_, f64>) -> f64 {
    let k = current.ncols();
    if k == 0 {
        return 1.0;
    }
    let mut overlap = Mat::<f64>::zeros(previous.ncols(), k);
    gram_rows(overlap.as_mut(), previous, current);
    let mut total = 0.0;
    for col in 0..overlap.ncols() {
        for row in 0..overlap.nrows() {
            total += overlap[(row, col)] * overlap[(row, col)];
        }
    }
    total / k as f64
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
            // Pin the certified set to exactly the returned columns, so the two
            // numbers being compared are maxima over the same pairs. Ritz values
            // this early in a run are not accurate enough to make the default
            // cluster test reproducible, and that is not what is under test here.
            params.cluster_gap = 0.0;
            let outcome = block_krylov_eigen(&op, k, params).expect("solver runs");

            assert_eq!(outcome.passes, budget);
            assert_eq!(
                outcome.certified_components, k,
                "no cluster at this boundary"
            );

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
                serial.subspace_delta.to_bits(),
                parallel.subspace_delta.to_bits(),
                "subspace delta at {threads} threads"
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
        assert!(!outcome.truncation_splits_cluster);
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
    fn an_exact_degeneracy_across_the_k_boundary_is_certified_as_a_cluster() {
        // λ_5 = λ_6 exactly, with the truncation asked for at k = 5. There is no
        // five-dimensional invariant subspace here at all: the fifth direction
        // is whatever rotation of the degenerate plane the arithmetic happened
        // to land on. The span of the cluster is the object that converges, and
        // the caller has to be told that its k cuts an eigenspace.
        let n = 1500;
        let mut spectrum = vec![100.0, 80.0, 60.0, 40.0, 25.0, 25.0, 12.0, 9.0, 7.0, 5.0];
        while spectrum.len() < n {
            let last = *spectrum.last().expect("non-empty");
            spectrum.push(last * 0.9);
        }
        let op = reflected(spectrum.clone(), 13);

        let mut params = BlockKrylovParams::auto(5, n, 1 << 30);
        // Loosened from the 1e-3 default only to decouple this test from *how
        // tightly* the two copies of 25 have merged at the iteration the solver
        // happens to stop on. What is under test is that a boundary inside one
        // eigenspace is certified across the eigenspace, not the calibration of
        // the threshold that recognizes one.
        params.cluster_gap = 1e-2;
        let outcome = block_krylov_eigen(&op, 5, params).expect("solver runs");

        assert!(
            outcome.truncation_splits_cluster,
            "a k that lands inside an exact degeneracy must be reported as such"
        );
        assert!(
            outcome.certified_components >= 6,
            "the cluster, not the first five columns, is what was certified: got {}",
            outcome.certified_components
        );
        assert_eq!(outcome.vectors.ncols(), 5, "only k is returned");
        let gap = outcome
            .boundary_gap
            .expect("the boundary gap was observable");
        assert!(gap.abs() < params.cluster_gap, "boundary gap {gap}");
        assert!(outcome.converged, "the cluster's span still converges");
        assert_values_match(&outcome.values, &spectrum, 1e-6);
    }

    #[test]
    fn a_tiny_boundary_gap_extends_the_certificate_past_k() {
        // Not degenerate, just closer than `cluster_gap`: the same reasoning
        // applies, and the certificate has to reach the far side of the pair.
        let n = 1200;
        let mut spectrum = vec![
            120.0,
            90.0,
            70.0,
            55.0,
            42.0,
            30.0,
            30.0 * (1.0 - 1e-5),
            12.0,
            9.0,
            6.0,
        ];
        while spectrum.len() < n {
            let last = *spectrum.last().expect("non-empty");
            spectrum.push(last * 0.9);
        }
        let op = reflected(spectrum.clone(), 19);

        let mut params = BlockKrylovParams::auto(6, n, 1 << 30);
        // Comfortably above the 1e-5 gap being planted and comfortably below the
        // 0.6 gap on the far side of the pair, so which columns land in the
        // cluster is decided by the spectrum rather than by how far the Ritz
        // values have converged.
        params.cluster_gap = 1e-2;
        let outcome = block_krylov_eigen(&op, 6, params).expect("solver runs");

        assert!(outcome.truncation_splits_cluster);
        assert!(
            outcome.certified_components >= 7,
            "the seventh pair is inside the boundary cluster: certified {}",
            outcome.certified_components
        );
        assert!(outcome.converged);
        assert_values_match(&outcome.values, &spectrum, 1e-6);
    }

    #[test]
    fn a_flat_spectrum_is_reported_honestly() {
        // The hard case: a slowly decaying tail with no usable gap anywhere,
        // i.e. fine within-population structure. Every boundary is clustered and
        // the cluster runs past anything the run is carrying, so there is no
        // cluster-level certificate to fall back on either. Either it converges,
        // or it says it did not — what it must never do is quietly return a
        // wrong subspace while claiming convergence.
        let n = 1000;
        let spectrum: Vec<f64> = (0..n).map(|i| 10.0 - 0.002 * i as f64).collect();
        let op = reflected(spectrum.clone(), 16);

        let params = BlockKrylovParams::auto(8, n, 1 << 30);
        let outcome = block_krylov_eigen(&op, 8, params).expect("solver runs");

        if outcome.converged {
            assert_values_match(&outcome.values, &spectrum, 1e-4);
        } else {
            assert!(
                outcome.max_relative_residual > params.residual_tol
                    || outcome.subspace_delta > params.mev_tol,
                "non-convergence must be backed by a measurement that failed"
            );
        }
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

        assert!(
            outcome.restarts >= 1,
            "the budget should have forced a restart"
        );
        assert!(
            outcome.converged,
            "restarting is a memory strategy, not a reason to give up: residual {}, delta {}",
            outcome.max_relative_residual, outcome.subspace_delta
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
        assert!(
            outcome.restarts >= 1,
            "the dense ceiling should have forced a restart"
        );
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
            assert!(
                factor.is_none(),
                "an operator with no factor is never asked for one"
            );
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
        assert_eq!(factored.subspace_delta, plain.subspace_delta);
        assert_eq!(factored.values, plain.values);
        for col in 0..factored.vectors.ncols() {
            for row in 0..factored.vectors.nrows() {
                assert_eq!(factored.vectors[(row, col)], plain.vectors[(row, col)]);
            }
        }
    }

    /// The same operator with a coarse application: every entry of the image is
    /// moved by pseudo-random noise of `error` relative to the operator's norm.
    struct Coarse<'a> {
        exact: &'a ReflectedSpectrum,
        error: f64,
        /// How much of `error` the noise really is.
        noise: f64,
        coarse_passes: std::cell::Cell<usize>,
    }

    impl BlockOperator for Coarse<'_> {
        type Error = std::convert::Infallible;

        fn dim(&self) -> usize {
            self.exact.dim()
        }

        fn apply_block(
            &self,
            out: MatMut<'_, f64>,
            factor: Option<MatMut<'_, f64>>,
            q: MatRef<'_, f64>,
        ) -> Result<(), Self::Error> {
            self.exact.apply_block(out, factor, q)
        }

        fn coarse_error(&self) -> Option<f64> {
            Some(self.error)
        }

        fn apply_block_coarse(
            &self,
            mut out: MatMut<'_, f64>,
            factor: Option<MatMut<'_, f64>>,
            q: MatRef<'_, f64>,
        ) -> Result<(), Self::Error> {
            let pass = self.coarse_passes.get() + 1;
            self.coarse_passes.set(pass);
            self.exact.apply_block(out.rb_mut(), factor, q)?;
            let noise = random_start_block(q.nrows(), q.ncols(), pass as u64);
            // `‖noise‖_F` bounds its spectral norm.
            let scale = self.noise * self.exact.spectrum[0] / frobenius_norm(noise.as_ref());
            for col in 0..q.ncols() {
                for row in 0..q.nrows() {
                    out[(row, col)] += scale * noise[(row, col)];
                }
            }
            Ok(())
        }
    }

    #[test]
    fn coarse_passes_cost_neither_passes_nor_accuracy() {
        let n = 1500;
        let spectrum = geometric(n, 0.9, 1.0);
        let op = reflected(spectrum.clone(), 15);
        let params = BlockKrylovParams::auto(6, n, 1 << 30);
        let exact = block_krylov_eigen(&op, 6, params).expect("exact run");
        let coarse = Coarse {
            exact: &op,
            error: 1e-6,
            noise: 1e-6,
            coarse_passes: std::cell::Cell::new(0),
        };
        let mixed = block_krylov_eigen(&coarse, 6, params).expect("mixed run");

        assert!(coarse.coarse_passes.get() >= 2, "no pass was coarse");
        assert!(exact.converged && mixed.converged);
        assert_eq!(mixed.restarts, 0);
        assert!(
            mixed.passes <= exact.passes + 1,
            "{} passes against {}",
            mixed.passes,
            exact.passes
        );
        let measured = measured_relative_residual(&op, &mixed);
        assert!(
            measured <= mixed.max_relative_residual && mixed.max_relative_residual <= 1e-6,
            "the true residual is {measured}, the reported one {}",
            mixed.max_relative_residual
        );
        assert_values_match(&mixed.values, &spectrum, 1e-11);
    }

    #[test]
    fn a_coarse_pass_worse_than_its_prediction_ends_in_an_exact_solve() {
        // The bound claims far more error than the tolerance, so whatever the
        // coarse passes contribute has to be thrown away again.
        let n = 1500;
        let spectrum = geometric(n, 0.9, 1.0);
        let op = reflected(spectrum.clone(), 16);
        let mut params = BlockKrylovParams::auto(6, n, 1 << 30);
        params.residual_tol = 1e-9;
        params.mev_tol = 1e-9;
        for error in [1e-3, 1e-6, 1e-8] {
            let coarse = Coarse {
                exact: &op,
                error,
                noise: error,
                coarse_passes: std::cell::Cell::new(0),
            };
            let outcome = block_krylov_eigen(&coarse, 6, params).expect("solver runs");
            assert!(outcome.converged, "error {error}");
            let measured = measured_relative_residual(&op, &outcome);
            assert!(
                measured <= 1e-9,
                "error {error}: the true residual is {measured}"
            );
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
    fn a_boundary_in_the_bulk_stops_with_the_ceilings_report() {
        // The ceiling would stop this fit unconverged; the solver sees that
        // coming and stops sooner. It has to return what the ceiling returns at
        // the same pass, with the axes above the bulk already exact.
        let n = 1500;
        let k = 10;
        let op = reflected(axes_over_a_flat_bulk(n), 23);
        let params = BlockKrylovParams::auto(k, n, 1 << 30);

        let early = block_krylov_eigen(&op, k, params).expect("solver runs");
        assert!(!early.converged);
        assert!(
            early.passes < params.max_passes,
            "ran to the ceiling: {} passes, residual {:.3e}, gap {:?}",
            early.passes,
            early.max_relative_residual,
            early.boundary_gap
        );
        assert!(
            early
                .boundary_gap
                .is_some_and(|gap| gap < params.cluster_gap)
        );
        assert!(early.max_relative_residual > params.residual_tol);
        assert_values_match(&early.values[..4], &[164.0, 162.0, 160.0, 155.0], 1e-12);
        let exact = op.exact_basis(4);
        for col in 0..4 {
            let overlap: f64 = (0..n)
                .map(|row| exact[(row, col)] * early.vectors[(row, col)])
                .sum();
            let sign = overlap.signum();
            let distance = (0..n)
                .map(|row| (early.vectors[(row, col)] - sign * exact[(row, col)]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                distance <= 1e-10,
                "axis {col} is {distance:e} from the exact eigenvector"
            );
        }

        // The rule projects against the passes left, so a lower ceiling stops
        // sooner still: the ceiling's own report at this pass is the one with
        // the rule switched off, and without it this fit runs to the ceiling.
        let mut unstopped = params;
        unstopped.stop_when_unresolvable = false;
        let full = block_krylov_eigen(&op, k, unstopped).expect("unstopped run");
        assert!(!full.converged);
        assert_eq!(full.passes, params.max_passes);

        let mut capped = unstopped;
        capped.max_passes = early.passes;
        let ceiling = block_krylov_eigen(&op, k, capped).expect("capped run");
        assert!(!ceiling.converged);
        assert_eq!(ceiling.passes, early.passes);
        assert_eq!(ceiling.restarts, early.restarts);
        assert_eq!(ceiling.max_relative_residual, early.max_relative_residual);
        assert_eq!(ceiling.subspace_delta, early.subspace_delta);
        assert_eq!(ceiling.boundary_gap, early.boundary_gap);
        assert_eq!(ceiling.certified_components, early.certified_components);
        assert_eq!(
            ceiling.truncation_splits_cluster,
            early.truncation_splits_cluster
        );
        assert_eq!(ceiling.values, early.values);
        for col in 0..early.vectors.ncols() {
            for row in 0..n {
                assert_eq!(ceiling.vectors[(row, col)], early.vectors[(row, col)]);
            }
        }
    }

    #[test]
    fn a_tight_cluster_that_resolves_is_not_stopped() {
        // The boundary cuts a cluster far tighter than `cluster_gap`, but the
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
            outcome.converged,
            "stopped unconverged after {} passes, residual {:.3e}",
            outcome.passes, outcome.max_relative_residual
        );
        assert!(outcome.passes < params.max_passes);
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

        assert!(
            outcome.converged,
            "an invariant subspace is a complete answer"
        );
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
        let overlap = mev(op.exact_basis(k).as_ref(), u.as_ref());
        assert!(
            1.0 - overlap < 1e-8,
            "recovered subspace differs from the exact one: 1-MEV = {}",
            1.0 - overlap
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

        let mut r = Mat::<f64>::zeros(width, width);
        let rank = orthonormalize(block.as_mut(), Some(r.as_mut()));
        assert_eq!(
            rank,
            width - 2,
            "both duplicates must be reported as collapsed"
        );

        for col in [5usize, 13] {
            for row in 0..n {
                assert_eq!(
                    block[(row, col)],
                    0.0,
                    "collapsed column {col} must be zeroed"
                );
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
                assert_eq!(
                    r[(row, col)],
                    0.0,
                    "R is not upper triangular at ({row},{col})"
                );
            }
        }
    }

    #[test]
    fn certification_reaches_the_far_side_of_a_boundary_cluster() {
        // The end-to-end degeneracy tests depend on Ritz values being accurate
        // enough to expose a cluster; this pins the rule itself, with the
        // spectrum handed in directly.
        let tol = 1e-3;

        let clean = [100.0, 80.0, 60.0, 40.0, 20.0, 10.0, 5.0];
        assert_eq!(certification_span(&clean, 4, 7, tol), (4, false));

        let straddling = [100.0, 80.0, 60.0, 40.0, 40.0, 10.0, 5.0];
        assert_eq!(certification_span(&straddling, 4, 7, tol), (5, true));

        // A run of three: the whole cluster, not merely the next column.
        let run = [100.0, 80.0, 60.0, 40.0, 40.0, 40.0, 5.0];
        assert_eq!(certification_span(&run, 4, 7, tol), (6, true));

        // The cluster runs past what this run is carrying, so there is no
        // cluster-level certificate on offer — but the caller still learns that
        // its k lands inside one.
        assert_eq!(certification_span(&run, 4, 5, tol), (4, true));

        // Nothing beyond k was computed, so there is no boundary to judge.
        assert_eq!(certification_span(&clean, 7, 7, tol), (7, false));

        // A spectrum with no scale is not a cluster.
        assert_eq!(
            certification_span(&[0.0, 0.0, 0.0, 0.0], 2, 4, tol),
            (2, false)
        );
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
    fn the_subspace_criterion_can_actually_be_satisfied() {
        // Regression: the subspace test used to require the certified column
        // count to be identical between iterations. That count is
        // cluster-aware, so it moves while the Ritz values settle, and any
        // movement left the delta at infinity — which made `subspace_ok`
        // permanently false and convergence unreachable regardless of how
        // small the residuals were. A 250k-sample fit reported
        // `subspace_delta = inf` after eight passes because of this.
        //
        // A clean, well-separated spectrum must therefore both converge and
        // report a finite subspace delta.
        let op = reflected(geometric(600, 0.86, 1.0), 41);

        let params = BlockKrylovParams::auto(8, op.dim(), 1 << 30);
        let outcome = block_krylov_eigen(&op, 8, params).expect("solver runs");

        assert!(
            outcome.subspace_delta.is_finite(),
            "subspace delta must be measurable after more than one iteration, got {}",
            outcome.subspace_delta
        );
        assert!(
            outcome.converged,
            "a well-separated spectrum must be able to converge: \
             residual {}, subspace delta {}",
            outcome.max_relative_residual, outcome.subspace_delta
        );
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

        assert!(
            first.restarts >= 1,
            "this run should exercise the restart path"
        );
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
        assert!(!outcome.truncation_splits_cluster);
        assert!(outcome.passes <= params.max_passes);
        for value in &outcome.values {
            assert!(value.abs() < 1e-10, "expected zero spectrum, got {value}");
        }
    }
}
