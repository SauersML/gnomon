use super::*;
use crate::map::fit::tests::covariance_operator;
use crate::map::genotypes::DenseBlockSource;
use crate::map::packed::LEAF_ROWS;
use crate::map::store::GenotypeStore;
use crate::map::testing::{DirectPackedSource, scaler_of, synthetic_genotypes};

/// `C·q` and `Xᵀ·q`.
fn products<S: VariantBlockSource>(
    operator: &mut StandardizedCovarianceOp<'_, S>,
    q: &Mat<f64>,
) -> [Mat<f64>; 2] {
    let mut image = Mat::<f64>::zeros(q.nrows(), q.ncols());
    let mut factor = Mat::<f64>::zeros(operator.n_variants(), q.ncols());
    operator
        .apply_block(image.as_mut(), Some(factor.as_mut()), q.as_ref())
        .expect("a product");
    [image, factor]
}

/// `X·q` and `XᵀX·q/(n−1)`, for a `q` with a row per variant.
fn gram_products<S: VariantBlockSource>(
    operator: &mut StandardizedCovarianceOp<'_, S>,
    q: &Mat<f64>,
) -> [Mat<f64>; 2] {
    let mut image = Mat::<f64>::zeros(operator.dim(), q.ncols());
    let mut out = Mat::<f64>::zeros(q.nrows(), q.ncols());
    operator
        .apply_gram(image.as_mut(), out.as_mut(), q.as_ref())
        .expect("a product from the variants' side");
    [image, out]
}

fn same_bits(left: &[Mat<f64>; 2], right: &[Mat<f64>; 2]) -> bool {
    left.iter().zip(right).all(|(left, right)| {
        (left.nrows(), left.ncols()) == (right.nrows(), right.ncols())
            && (0..left.ncols()).all(|col| {
                (0..left.nrows())
                    .all(|row| left[(row, col)].to_bits() == right[(row, col)].to_bits())
            })
    })
}

fn assert_close(actual: &Mat<f64>, expected: &Mat<f64>, scale: f64, what: &str) {
    let difference = Mat::from_fn(expected.nrows(), expected.ncols(), |row, col| {
        scale * actual[(row, col)] - expected[(row, col)]
    });
    let off = difference.as_ref().norm_l2();
    let size = expected.as_ref().norm_l2();
    assert!(off <= 1.0e-12 * size, "{what}: {:.1e} off", off / size);
}

/// The products from 2-bit calls are those of the decoded genotypes to roundoff, and the
/// same bits on any number of threads, with calls missing, alleles swapped and people left
/// out. The sizes leave a short last byte, a short last table of eight variants, several
/// leaves of people and several tiles of variants; the widths fill the vectors and do not.
#[test]
fn packed_products_are_those_of_the_decoded_genotypes() {
    // People, variants, every how many-th person is left out, widths.
    let cases: [(usize, usize, Option<usize>, &[usize]); 5] = [
        (37, 23, None, &[1, 3, 8, 9, 53]),
        (37, 23, Some(3), &[5]),
        (2 * LEAF_ROWS + 1_003, 19, None, &[53]),
        (2 * LEAF_ROWS + 1_003, 19, Some(5), &[13]),
        (2_107, 2_125, None, &[35]),
    ];
    for (people, n_variants, left_out, widths) in cases {
        let mut physical = synthetic_genotypes(people, n_variants);
        for value in physical.iter_mut().skip(7).step_by(23) {
            *value = f64::NAN;
        }
        let kinds: Vec<_> = (0..n_variants)
            .map(|variant| {
                if variant % 5 == 2 {
                    MatchKind::Swap
                } else {
                    MatchKind::Exact
                }
            })
            .collect();
        let kept: Vec<usize> = (0..people)
            .filter(|row| left_out.is_none_or(|every| row % every != 1))
            .collect();
        let logical: Vec<f64> = physical
            .chunks(people)
            .zip(&kinds)
            .flat_map(|(calls, kind)| {
                kept.iter().map(move |&row| match kind {
                    MatchKind::Swap => 2.0 - calls[row],
                    _ => calls[row],
                })
            })
            .collect();
        let n_samples = kept.len();
        let scaler = scaler_of(&logical, n_samples);
        let mut dense = DenseBlockSource::new(&logical, n_samples, n_variants).expect("source");
        let mut decoded = covariance_operator(&mut dense, n_variants, &scaler);
        let mut direct =
            DirectPackedSource::new(&physical, people, n_variants).with_match_kinds(kinds);
        if left_out.is_some() {
            direct = direct.with_sample_selection(kept);
        }
        let mut packed = covariance_operator(&mut direct, n_variants, &scaler);
        assert!(packed.multiplies_in_either_order() && !decoded.multiplies_in_either_order());

        for &width in widths {
            let what = format!("{n_samples} people, {n_variants} variants, {width} columns");
            let q = Mat::from_fn(n_samples, width, |row, col| {
                (((row * 31 + col * 17 + row * col) % 29) as f64 - 14.0) / 7.0
            });
            let expected = products(&mut decoded, &q);
            // An image of the first block leans on the leading axes, where running sums are
            // largest, and gives the other order of the products its answer: `Xᵀ·(C·q)` is
            // `XᵀX·(Xᵀ·q)/(n−1)`.
            let next = products(&mut decoded, &expected[0]);
            let results = [1, 3, 8].map(|threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool")
                    .install(|| {
                        [
                            products(&mut packed, &q),
                            products(&mut packed, &expected[0]),
                            gram_products(&mut packed, &expected[1]),
                        ]
                    })
            });
            let [first, second, turned] = &results[0];
            for (actual, expected) in first.iter().zip(&expected).chain(second.iter().zip(&next)) {
                assert_close(actual, expected, 1.0, &what);
            }
            assert_close(&turned[0], &expected[0], packed.scale(), &what);
            assert_close(&turned[1], &next[1], 1.0, &what);
            for threaded in &results[1..] {
                for (left, right) in results[0].iter().zip(threaded) {
                    assert!(same_bits(left, right), "{what}: the thread count shows");
                }
            }
        }
    }
}

/// The store keeps the calls of a source without them, and its products are the same.
#[test]
fn stored_calls_give_the_products_of_the_source() {
    let (n_samples, n_variants) = (37, 23);
    let data = synthetic_genotypes(n_samples, n_variants);
    let scaler = scaler_of(&data, n_samples);
    let mut dense = DenseBlockSource::new(&data, n_samples, n_variants).expect("source");
    let mut store = GenotypeStore::new(n_samples, n_variants, usize::MAX).expect("no limit");
    assert!(store.push(&data));
    let mut decoded = covariance_operator(&mut dense, 8, &scaler);
    let mut stored = covariance_operator(&mut store, 8, &scaler);
    assert!(stored.multiplies_in_either_order());
    let q = Mat::from_fn(n_samples, 5, |row, col| {
        ((row * 7 + col * 13) % 11) as f64 - 5.0
    });
    let [image, factor] = products(&mut decoded, &q);
    let [stored_image, stored_factor] = products(&mut stored, &q);
    assert_close(&stored_image, &image, 1.0, "C·q");
    assert_close(&stored_factor, &factor, 1.0, "Xᵀ·q");
}

/// The width of a tile follows the memory budget, so it must not show in the products.
/// 10,000 people take them sixteen variants at a time: 203 are twelve chunks and a
/// remainder, in tiles of one chunk, three, four, and one tile for everything.
#[test]
fn covariance_products_do_not_depend_on_the_tile_width() {
    const N_SAMPLES: usize = 10_000;
    const N_VARIANTS: usize = 203;
    const CHUNK: usize = 16;
    let data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    let scaler = scaler_of(&data, N_SAMPLES);
    let q = Mat::from_fn(N_SAMPLES, 12, |row, col| {
        ((row * 31 + col * 17) % 29) as f64 - 14.0
    });
    let [whole, tiled @ ..] = [DEFAULT_BLOCK_WIDTH, CHUNK, 3 * CHUNK, 4 * CHUNK].map(|capacity| {
        let mut source = DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("source");
        let par = Par::rayon(3);
        let mut operator =
            StandardizedCovarianceOp::new(&mut source, capacity, CHUNK, par, &scaler, None);
        products(&mut operator, &q)
    });
    for tiled in &tiled {
        assert!(same_bits(&whole, tiled));
    }
}
