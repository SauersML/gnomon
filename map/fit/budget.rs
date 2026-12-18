//! How much memory a fit may use, for what, and the sizes that follow from it.

use crate::map::blocklanczos::BlockKrylovParams;
use crate::map::genotypes::DEFAULT_BLOCK_WIDTH;
use core::cmp::min;
use std::sync::OnceLock;

/// Genome passes a converged block-Krylov solve typically needs, measured on a
/// 32,768-variant structured panel at k = 20 (block width 30): 13 passes at
/// 389 samples, 18 at 600, 23 at 1,000 (#2358). The count grows with k and with the
/// sample count, so this is a middle, not a law; the fit diagnostics record the
/// passes each fit took.
const ESTIMATED_KRYLOV_PASSES: f64 = 16.0;

/// One memory pool for the whole fit, cut into named shares.
///
/// Every consumer used to size itself against its own fraction of *total* RAM:
/// the Gram matrix took 75%, stored genotypes another 75%, the Krylov basis an
/// eighth, the streaming tiles another eighth. Each obeyed its own budget and
/// all four together could still exceed the machine — and none of them knew
/// that the sample basis, the scores, the loadings, the LD ring buffer, the
/// source mmaps, their page cache and allocator slack are resident at the same
/// time. Independent budgets that do not know about each other are not budgets.
///
/// So: one pool, apportioned once, with a deliberate slice left unapportioned
/// for everything this plan does not name.
///
/// The shares differ in what they can change. The stored genotypes and the
/// streaming tiles buy speed and nothing else (products run over fixed chunks
/// however many a tile holds; see [`product_chunk_width`]), so they are cut
/// from *available* memory: what is free now is what a fit can actually spend.
/// The Gram and Krylov-basis shares steer the computation itself: whether the
/// covariance is formed, how deep a basis grows before a restart, whether the
/// solver keeps the factor images that stand in for a loadings pass. Cut from
/// availability, they would give one machine different answers run to run as
/// page cache and other processes come and go. They are cut from the machine's
/// memory limit instead (the cgroup limit, or physical memory), and
/// availability only guards them: when that plan does not fit in what is free,
/// it is halved until it does, and the fit says so on stderr.
///
/// Measured once per process, deliberately. Availability drifts while a fit
/// runs, and a plan that re-measured would hand one fit different budgets at
/// different moments.
struct FitMemoryPlan {
    /// The n×n covariance, where forming it is less work; see [`forms_covariance`].
    gram_bytes: usize,
    /// The genotypes of a VCF or BCF, which is read again on every pass where
    /// they do not fit. They buy speed and nothing else.
    genotype_store_bytes: usize,
    /// Retained block-Krylov basis before a restart is forced.
    krylov_basis_bytes: usize,
    /// The streaming operator's two decode tiles plus its projection temp.
    streaming_tile_bytes: usize,
}

/// Fraction of a memory figure the plan is allowed to apportion at all. The
/// remainder is headroom for the allocations no budget here can size.
const FIT_POOL_PERCENT: u64 = 70;

// Shares of that pool, in percent, summing to 100.
const GRAM_SHARE_PERCENT: u64 = 15;

const GENOTYPE_STORE_SHARE_PERCENT: u64 = 45;
const KRYLOV_BASIS_SHARE_PERCENT: u64 = 25;
const STREAMING_TILE_SHARE_PERCENT: u64 = 15;

fn fit_memory_plan() -> &'static FitMemoryPlan {
    static PLAN: OnceLock<FitMemoryPlan> = OnceLock::new();
    PLAN.get_or_init(compute_fit_memory_plan)
}

fn compute_fit_memory_plan() -> FitMemoryPlan {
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
}

/// Cuts the fit's shares from the machine's memory limit `total` and the memory
/// `available` now, and returns the plan with the number of times the steering
/// shares were halved to fit in what is free.
fn plan_fit_memory(total: u64, available: u64) -> (FitMemoryPlan, u32) {
    let share = |pool: u64, percent: u64| -> usize {
        let bytes = pool.saturating_mul(percent) / 100;
        bytes.min(usize::MAX as u64) as usize
    };
    // Buys speed alone, so it follows what is free.
    let spendable = available.min(total).saturating_mul(FIT_POOL_PERCENT) / 100;
    // Steers the solver, so it follows the limit and halves only under pressure.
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

/// Byte budget for the retained block-Krylov basis.
///
/// The basis is `n × (block_width × depth)` f64s — for 500k samples, a 60-wide
/// block and depth 4 that is ~0.9 GiB, which is a good trade against re-reading
/// millions of variants. It is still bounded, because "a good trade" stops
/// being true if the basis becomes the largest object in the process; past the
/// budget the solver restarts from its current Ritz block instead of growing.
pub(super) fn krylov_basis_budget_bytes() -> usize {
    fit_memory_plan().krylov_basis_bytes
}

pub(super) fn streaming_tile_budget_bytes() -> usize {
    fit_memory_plan().streaming_tile_bytes
}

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
        .and_then(|entries| entries.checked_mul(core::mem::size_of::<f64>()))
        .is_some_and(|bytes| bytes <= budget_bytes);
    // The width the solver will use, asked rather than derived again.
    let width =
        BlockKrylovParams::auto(components, n_samples, krylov_basis_budget_bytes()).block_width;
    fits && 0.5 * n_samples as f64 <= ESTIMATED_KRYLOV_PASSES * 2.0 * width as f64
}

/// Bytes one chunk of variants may occupy across the streaming operator's two
/// decode buffers and its projection temp: the floor of every tile.
const PRODUCT_CHUNK_BYTES: usize = 64 << 20;

/// Variants a covariance product takes at a time, from the cohort size alone.
///
/// A product over a tile sums each sample's contributions across the tile's
/// variants and each variant's across the samples, and faer groups those sums
/// by the shape it is handed. While tiles followed the memory budget, so did
/// the grouping, and the same fit gave different bits with more memory free.
/// Products now run over chunks of this width at fixed variant multiples; a
/// tile is a whole number of chunks, and how many it holds decides memory,
/// never the answer.
///
/// The width is the largest power of two, at most [`DEFAULT_BLOCK_WIDTH`],
/// whose decode buffers and projection temp fit in [`PRODUCT_CHUNK_BYTES`].
/// Every such width divides every wider one, and the floor it sets stays small
/// at any cohort size: 512 variants up to a few thousand samples, 16 at 100k,
/// 4 at 500k, 1 from 1.4M.
pub(super) fn product_chunk_width(n_samples: usize) -> usize {
    let bytes_per_variant = n_samples
        .saturating_mul(3 * std::mem::size_of::<f64>())
        .max(1);
    let affordable = (PRODUCT_CHUNK_BYTES / bytes_per_variant).clamp(1, DEFAULT_BLOCK_WIDTH);
    1usize << affordable.ilog2()
}

/// Variants per streamed tile, sized from the sample count rather than fixed.
///
/// A tile is `n_samples × block_capacity` f64s, and the covariance operator
/// holds **two** of them (the prefetch double-buffer) plus a projection temp.
/// At the historical fixed 2048 that is ~3.3 GiB per buffer at 200k samples and
/// ~8 GiB at 500k — scratch alone, before the Krylov basis.
///
/// The tile exists only to amortize per-block overhead: products run over
/// [`product_chunk_width`] chunks whatever the tile holds, so the budget decides
/// the width in whole chunks, down to a single chunk. A former floor of 256
/// variants meant 2M samples still demanded ~7.6 GiB of scratch on a machine
/// whose plan said it could afford a tenth of that; the chunk floor is at most
/// [`PRODUCT_CHUNK_BYTES`].
///
/// A variant hint below that width shrinks the tile to the hint: a source that
/// holds no more variants than it reports then fits in one tile, whose chunks
/// start where a wider tile's would.
pub(super) fn adaptive_block_capacity(n_samples: usize, n_variants_hint: usize) -> usize {
    let chunk = product_chunk_width(n_samples);
    let cap = if n_samples == 0 {
        DEFAULT_BLOCK_WIDTH
    } else {
        // Two decode buffers plus a projection temp, inside the streaming-tile
        // share of the one fit-level pool.
        let budget = streaming_tile_budget_bytes();
        let bytes_per_variant = n_samples.saturating_mul(std::mem::size_of::<f64>());
        let affordable = if bytes_per_variant == 0 {
            DEFAULT_BLOCK_WIDTH
        } else {
            (budget / 3) / bytes_per_variant
        };
        (affordable.min(DEFAULT_BLOCK_WIDTH) / chunk).max(1) * chunk
    };

    if n_variants_hint > 0 {
        min(cap, n_variants_hint)
    } else {
        cap
    }
}

#[cfg(test)]
mod tests;
