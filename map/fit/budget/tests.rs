use super::*;

#[test]
fn tile_width_shrinks_as_the_cohort_grows() {
    // Small cohorts keep the wide tile: the buffers are trivial and wider
    // tiles amortize per-block overhead.
    assert_eq!(adaptive_block_capacity(1_000, 0), DEFAULT_BLOCK_WIDTH);

    // A biobank-scale cohort must not silently reserve gigabytes per
    // decode buffer just because the width was a compile-time constant.
    let wide = adaptive_block_capacity(1_000, 0);
    let narrow = adaptive_block_capacity(2_000_000, 0);
    assert!(
        narrow <= wide,
        "tile width must not grow with the sample count: {narrow} vs {wide}"
    );

    // The variant hint still bounds it.
    assert_eq!(adaptive_block_capacity(1_000, 7), 7);

    // And when the budget affords nothing at all the answer is one variant,
    // not a hard floor of 256 that would demand gigabytes of scratch the
    // plan just said the machine does not have. One is the only real floor:
    // a zero-width tile makes no progress.
    assert_eq!(adaptive_block_capacity(usize::MAX / 16, 0), 1);
}

#[test]
fn product_chunks_follow_the_cohort_alone() {
    assert_eq!(product_chunk_width(0), DEFAULT_BLOCK_WIDTH);
    assert_eq!(product_chunk_width(1_000), DEFAULT_BLOCK_WIDTH);
    assert_eq!(product_chunk_width(100_000), 16);
    assert_eq!(product_chunk_width(500_000), 4);
    assert_eq!(product_chunk_width(2_000_000), 1);
    assert_eq!(product_chunk_width(usize::MAX / 16), 1);
    for n_samples in [1usize, 5_461, 5_462, 100_000, 250_000, 1_398_101, 1_398_102] {
        let chunk = product_chunk_width(n_samples);
        let chunk_bytes = 3 * std::mem::size_of::<f64>() * n_samples * chunk;
        assert!(chunk.is_power_of_two() && DEFAULT_BLOCK_WIDTH % chunk == 0);
        assert!(chunk == 1 || chunk_bytes <= PRODUCT_CHUNK_BYTES);
        assert!(chunk == DEFAULT_BLOCK_WIDTH || 2 * chunk_bytes > PRODUCT_CHUNK_BYTES);
        let tile = adaptive_block_capacity(n_samples, 0);
        assert!(
            tile >= chunk && tile % chunk == 0,
            "{n_samples} samples: tile {tile} is not a whole number of {chunk}-variant chunks"
        );
    }
}

#[test]
fn steering_budgets_follow_the_memory_limit_not_what_is_free() {
    const GIB: u64 = 1 << 30;

    // While the limit's plan fits in what is free, what is free moves the
    // speed shares and nothing else.
    let (roomy, roomy_halvings) = plan_fit_memory(16 * GIB, 15 * GIB);
    let (busier, busier_halvings) = plan_fit_memory(16 * GIB, 12 * GIB);
    assert_eq!((roomy_halvings, busier_halvings), (0, 0));
    assert_eq!(roomy.krylov_basis_bytes, busier.krylov_basis_bytes);
    assert_eq!(roomy.gram_bytes, busier.gram_bytes);
    assert!(busier.streaming_tile_bytes < roomy.streaming_tile_bytes);
    assert!(busier.genotype_store_bytes < roomy.genotype_store_bytes);

    // Under real pressure the steering shares halve in whole steps until
    // they fit: 11.2 GiB, then 5.6, then 2.8, which fits in 5 GiB free, and
    // the plan is the same at any availability that takes the same steps.
    let (pressed, halvings) = plan_fit_memory(16 * GIB, 5 * GIB);
    assert_eq!(halvings, 2);
    let steering = 16 * GIB * FIT_POOL_PERCENT / 100 / 2 / 2;
    assert_eq!(
        pressed.krylov_basis_bytes as u64,
        steering * KRYLOV_BASIS_SHARE_PERCENT / 100
    );
    assert_eq!(
        pressed.gram_bytes as u64,
        steering * GRAM_SHARE_PERCENT / 100
    );
    let (also_pressed, also_halvings) = plan_fit_memory(16 * GIB, 3 * GIB);
    assert_eq!(also_halvings, 2);
    assert_eq!(also_pressed.krylov_basis_bytes, pressed.krylov_basis_bytes);

    // Nothing free means no budget, not an overflow or an endless loop.
    let (starved, _) = plan_fit_memory(16 * GIB, 0);
    assert_eq!(
        (starved.krylov_basis_bytes, starved.genotype_store_bytes),
        (0, 0)
    );
}

#[test]
fn the_covariance_is_formed_where_that_is_less_work() {
    let budget = gram_matrix_budget_bytes();
    assert!(forms_covariance(12, 3, budget));
    assert!(!forms_covariance(12, 3, 12 * 12 * 8 - 1));
    assert!(forms_covariance(1_920, 20, usize::MAX));
    assert!(!forms_covariance(1_921, 20, usize::MAX));
    // It would fit into the memory of a large machine, and take hours to form.
    assert!(!forms_covariance(100_000, 20, usize::MAX));
}
