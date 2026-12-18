//! How much memory a fit may use, for what, and the sizes that follow from it.

use crate::map::blocklanczos::BlockKrylovParams;
use crate::map::genotypes::DEFAULT_BLOCK_WIDTH;
use std::sync::OnceLock;

/// One pool of memory for the whole fit, cut into shares, so that no two parts of it count
/// on the same bytes.
///
/// The genotypes in memory and the tiles buy speed and nothing else, so their shares are cut
/// from the memory that is *available*. The covariance and the basis steer the computation:
/// whether the covariance is formed, how deep a basis grows before a restart, whether the
/// images that stand in for a pass over the loadings are kept. Cut from what is available,
/// these would give one machine different roundoff from run to run, as other processes come
/// and go. They are cut from the machine's limit instead (that of the cgroup, or physical
/// memory). Where that does not fit in what is available, it is halved until it does, and
/// the fit says so.
struct FitMemoryPlan {
    /// The n×n covariance, where forming it is less work; see [`forms_covariance`].
    gram_bytes: usize,
    /// The genotypes of a VCF or BCF, which is read again on every pass where
    /// they do not fit.
    genotype_store_bytes: usize,
    /// The solver's basis, and its images where both fit.
    krylov_basis_bytes: usize,
    /// Two tiles of decoded genotypes and one of products with them.
    streaming_tile_bytes: usize,
}

/// The part of the memory that is shared out. The rest is for what no share names: scores,
/// loadings, LD weights, mapped files, the allocator.
const FIT_POOL_PERCENT: u64 = 70;

// Shares of that pool, in percent, summing to 100.
const GRAM_SHARE_PERCENT: u64 = 15;
const GENOTYPE_STORE_SHARE_PERCENT: u64 = 45;
const KRYLOV_BASIS_SHARE_PERCENT: u64 = 25;
const STREAMING_TILE_SHARE_PERCENT: u64 = 15;

/// Made once per process: what is available drifts while a fit runs, and its parts have to
/// go by one plan.
fn fit_memory_plan() -> &'static FitMemoryPlan {
    static PLAN: OnceLock<FitMemoryPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let (total, available) = crate::memory::memory_bytes();
        let (plan, halvings) = plan_fit_memory(total, available);
        if halvings > 0 {
            const MIB: u64 = 1 << 20;
            eprintln!(
                "> Memory plan: {} MiB free is less than this machine's {} MiB limit plans for, so the solver-basis and dense-Gram budgets are halved {halvings} time(s), to {} MiB and {} MiB. A fit with more memory free can take a different solver path and differ at roundoff.",
                available / MIB,
                total / MIB,
                plan.krylov_basis_bytes as u64 / MIB,
                plan.gram_bytes as u64 / MIB,
            );
        }
        plan
    })
}

/// The plan for a machine with the limit `total` and `available` bytes free now, and how
/// often the shares that steer were halved.
fn plan_fit_memory(total: u64, available: u64) -> (FitMemoryPlan, u32) {
    let share = |pool: u64, percent: u64| -> usize {
        let bytes = pool.saturating_mul(percent) / 100;
        bytes.min(usize::MAX as u64) as usize
    };
    let spendable = available.min(total).saturating_mul(FIT_POOL_PERCENT) / 100;
    let mut steering = total.saturating_mul(FIT_POOL_PERCENT) / 100;
    let mut halvings = 0u32;
    while steering > available {
        steering /= 2;
        halvings += 1;
    }
    let plan = FitMemoryPlan {
        gram_bytes: share(steering, GRAM_SHARE_PERCENT),
        genotype_store_bytes: share(spendable, GENOTYPE_STORE_SHARE_PERCENT),
        krylov_basis_bytes: share(steering, KRYLOV_BASIS_SHARE_PERCENT),
        streaming_tile_bytes: share(spendable, STREAMING_TILE_SHARE_PERCENT),
    };
    (plan, halvings)
}

pub(super) fn gram_matrix_budget_bytes() -> usize {
    fit_memory_plan().gram_bytes
}

pub(crate) fn genotype_store_budget_bytes() -> usize {
    fit_memory_plan().genotype_store_bytes
}

/// For a basis of `n × (block width × depth)` numbers. Past it the solver restarts from its
/// best block instead of growing.
pub(super) fn krylov_basis_budget_bytes() -> usize {
    fit_memory_plan().krylov_basis_bytes
}

pub(super) fn streaming_tile_budget_bytes() -> usize {
    fit_memory_plan().streaming_tile_bytes
}

/// Passes a solve is taken to need: a middle, since the number grows with the components and
/// the people and follows from the data.
const ESTIMATED_KRYLOV_PASSES: f64 = 16.0;

/// Whether a fit forms the covariance in one pass over the genotypes and multiplies by
/// that, or multiplies by the genotypes in every pass.
///
/// The solver is the same, and so are its answers. What differs is the work for each
/// variant: `n²/2` to add it to the covariance, or `2·n·b` for the two products with a
/// block of `b` columns in each of the passes. The first is less up to 64 people for
/// every column, 1,920 at k = 20.
pub(super) fn forms_covariance(n_samples: usize, components: usize, budget_bytes: usize) -> bool {
    let fits = n_samples
        .checked_mul(n_samples)
        .and_then(|entries| entries.checked_mul(size_of::<f64>()))
        .is_some_and(|bytes| bytes <= budget_bytes);
    // The width the solver will use, asked rather than derived again.
    let width =
        BlockKrylovParams::auto(components, n_samples, krylov_basis_budget_bytes()).block_width;
    fits && 0.5 * n_samples as f64 <= ESTIMATED_KRYLOV_PASSES * 2.0 * width as f64
}

/// The most that one chunk of variants takes in the two buffers of decoded genotypes and the
/// one of products, if it holds more than one variant.
const PRODUCT_CHUNK_BYTES: usize = 64 << 20;

/// Variants a product with decoded genotypes takes at a time, from the cohort size alone.
///
/// How sums are grouped follows from the shape of what is multiplied. A tile follows the
/// memory budget and must not decide that, so products run over chunks of this width at fixed
/// multiples, and a tile is a whole number of chunks.
///
/// The width is the largest power of two, at most [`DEFAULT_BLOCK_WIDTH`], that fits in
/// [`PRODUCT_CHUNK_BYTES`]: 16 variants at 100k samples, 4 at 500k, 1 from 1.4M.
pub(super) fn product_chunk_width(n_samples: usize) -> usize {
    let bytes_per_variant = n_samples.saturating_mul(3 * size_of::<f64>()).max(1);
    let affordable = (PRODUCT_CHUNK_BYTES / bytes_per_variant).clamp(1, DEFAULT_BLOCK_WIDTH);
    1usize << affordable.ilog2()
}

/// Variants per tile of decoded genotypes: as many whole chunks as the budget holds, one at
/// least, and no more variants than the source says it has, or 0 if it does not know.
pub(super) fn adaptive_block_capacity(n_samples: usize, n_variants_hint: usize) -> usize {
    let chunk = product_chunk_width(n_samples);
    let bytes_per_variant = n_samples.saturating_mul(size_of::<f64>()).max(1);
    let affordable = streaming_tile_budget_bytes() / 3 / bytes_per_variant;
    let capacity = (affordable.min(DEFAULT_BLOCK_WIDTH) / chunk).max(1) * chunk;
    match n_variants_hint {
        0 => capacity,
        hint => capacity.min(hint),
    }
}

#[cfg(test)]
mod tests;
