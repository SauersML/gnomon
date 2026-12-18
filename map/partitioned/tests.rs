use super::*;
use crate::map::testing::{bits, random_matrix, transposed_product, with_threads};

/// Products by faer itself, which these have to agree with.
fn whole(
    mut out: Mat<f64>,
    accum: Accum,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    alpha: f64,
) -> Mat<f64> {
    matmul(out.as_mut(), accum, a, b, alpha, Par::Seq);
    out
}

fn assert_near(actual: &Mat<f64>, expected: &Mat<f64>) {
    let off = (actual - expected).as_ref().norm_l2() / expected.as_ref().norm_l2();
    assert!(off < 1e-12, "{off:e} off");
}

#[test]
fn leaves_depend_on_the_shape_and_stay_bounded() {
    assert_eq!(leaf_rows(0, 10), 1);
    assert_eq!(leaf_rows(5, usize::MAX), 1);
    assert_eq!(leaf_rows(5, 1), 5);
    for rows in [1usize, 7, 1_000, 100_000, 2_000_000] {
        for flops in [1usize, 30, 15_360, 1 << 24] {
            let leaf = leaf_rows(rows, flops);
            assert!((1..=rows).contains(&leaf), "{rows}, {flops}: {leaf}");
            assert!(rows.div_ceil(leaf) <= MAX_LEAVES);
            let tall = gram_leaf_rows(rows, flops);
            assert!(tall == rows || tall >= GRAM_MIN_LEAF_ROWS);
        }
    }
    // Where a row product takes 52 rows at a time, a Gram product keeps 300 whole.
    assert!(leaf_rows(300, 40_000) < 300);
    assert_eq!(gram_leaf_rows(100_000, 40_000), GRAM_MIN_LEAF_ROWS);
}

/// Several threads split a result this wide into parts, by the size of the third-level cache. In
/// private-gemm-x86 0.1.20, the kernel under faer, one part could overwrite the packed end of
/// the one before it; by calculation this size meets that with a cache of 20 to 33 MB. The
/// products of this module give each call one thread, so this is for whoever gives a call more.
#[test]
fn a_product_wider_than_one_part_is_the_sum_of_its_products() {
    const PEOPLE: usize = 5_000;
    const VARIANTS: usize = 392;
    let a = random_matrix(PEOPLE, VARIANTS, 14);
    let mut covariance = Mat::<f64>::zeros(PEOPLE, PEOPLE);
    with_threads(4, || {
        matmul(
            covariance.as_mut(),
            Accum::Replace,
            a.as_ref(),
            a.transpose(),
            1.0,
            Par::rayon(4),
        );
    });
    let totals: Vec<f64> = (0..VARIANTS)
        .map(|variant| (0..PEOPLE).map(|person| a[(person, variant)]).sum())
        .collect();
    let mut sums = vec![0.0; PEOPLE];
    for other in 0..PEOPLE {
        for (person, sum) in sums.iter_mut().enumerate() {
            *sum += covariance[(person, other)];
        }
    }
    let wrong: Vec<usize> = (0..PEOPLE)
        .filter(|&person| {
            let expected: f64 = (0..VARIANTS)
                .map(|variant| a[(person, variant)] * totals[variant])
                .sum();
            (sums[person] - expected).abs() > 1e-6
        })
        .collect();
    assert!(wrong.is_empty(), "the rows {wrong:?} are wrong");
}

#[test]
fn products_do_not_depend_on_the_thread_count() {
    let (a, b) = (random_matrix(1_003, 37, 11), random_matrix(37, 9, 12));
    let start = random_matrix(1_003, 9, 13);
    for accum in [Accum::Add, Accum::Replace] {
        let product = |threads: usize| {
            with_threads(threads, || {
                let mut out = start.clone();
                mul_rows_in_leaves(out.as_mut(), accum, a.as_ref(), b.as_ref(), -0.75, 16, 17);
                out
            })
        };
        let serial = product(1);
        let expected = whole(start.clone(), accum, a.as_ref(), b.as_ref(), -0.75);
        assert_near(&serial, &expected);
        assert!(
            [2, 3, 8]
                .map(product)
                .iter()
                .all(|other| bits(other) == bits(&serial))
        );
    }

    let (a, b) = (random_matrix(2_049, 23, 21), random_matrix(2_049, 6, 22));
    let zeros = Mat::zeros(23, 6);
    let expected = whole(zeros, Accum::Replace, a.transpose(), b.as_ref(), 1.0);
    for leaf in [1, 31, 2_048, 4_096] {
        let product = |threads: usize| {
            with_threads(threads, || {
                let mut out = Mat::from_fn(23, 6, |_, _| f64::NAN);
                gram_rows_in_leaves(out.as_mut(), a.as_ref(), b.as_ref(), leaf);
                out
            })
        };
        let serial = product(1);
        assert_near(&serial, &expected);
        assert!(
            [2, 3, 8]
                .map(product)
                .iter()
                .all(|other| bits(other) == bits(&serial))
        );
    }
}

/// 203 columns are twelve chunks of 16 and a remainder of 11. The tiles hold one chunk,
/// three, four and all of them, and 8,209 rows give every chunk's Gram product two row
/// leaves, 8,192 rows and 17.
#[test]
fn chunked_products_do_not_depend_on_the_tile_width() {
    const CHUNK: usize = 16;
    const ROWS: usize = 8_209;
    const COLS: usize = 203;
    const RHS: usize = 40;
    assert_eq!(gram_leaf_rows(ROWS, CHUNK * RHS), GRAM_MIN_LEAF_ROWS);
    let (a, b) = (random_matrix(ROWS, COLS, 41), random_matrix(ROWS, RHS, 42));
    let (weights, start) = (random_matrix(COLS, RHS, 43), random_matrix(ROWS, RHS, 44));
    let tiled = |tile: usize, threads: usize| {
        with_threads(threads, || {
            let mut gram = Mat::from_fn(COLS, RHS, |_, _| f64::NAN);
            let mut sum = start.clone();
            for first in (0..COLS).step_by(tile) {
                let width = tile.min(COLS - first);
                let columns = a.as_ref().subcols(first, width);
                let rows = gram.as_mut().subrows_mut(first, width);
                gram_rows_in_chunks(rows, columns, b.as_ref(), CHUNK);
                let share = weights.as_ref().subrows(first, width);
                add_mul_rows_in_chunks(sum.as_mut(), columns, share, -0.75, CHUNK, 512);
            }
            (gram, sum)
        })
    };

    let (gram, sum) = tiled(COLS, 1);
    let zeros = Mat::zeros(COLS, RHS);
    let expected = whole(zeros, Accum::Replace, a.transpose(), b.as_ref(), 1.0);
    assert_near(&gram, &expected);
    let expected = whole(
        start.clone(),
        Accum::Add,
        a.as_ref(),
        weights.as_ref(),
        -0.75,
    );
    assert_near(&sum, &expected);
    for tile in [CHUNK, 3 * CHUNK, 4 * CHUNK] {
        for threads in [1, 3] {
            let (tile_gram, tile_sum) = tiled(tile, threads);
            assert!(
                bits(&gram) == bits(&tile_gram),
                "{tile}, {threads}: Gram product"
            );
            assert!(
                bits(&sum) == bits(&tile_sum),
                "{tile}, {threads}: row product"
            );
        }
    }
}

#[test]
fn the_eigendecomposition_reads_the_lower_triangle_and_starts_with_the_largest() {
    let dim = 37;
    let base = random_matrix(dim, dim, 31);
    let symmetric = transposed_product(&base, &base);
    let lower = Mat::from_fn(dim, dim, |row, col| {
        symmetric[(row, col)] + if row < col { 7.0 } else { 0.0 }
    });
    let (values, vectors) = eigen_descending(lower.as_ref()).expect("a decomposition");
    assert!(values.is_sorted_by(|left, right| left >= right));
    let scaled = Mat::from_fn(dim, dim, |row, col| vectors[(row, col)] * values[col]);
    let image = transposed_product(&symmetric, &vectors);
    assert_near(&image, &scaled);
}
