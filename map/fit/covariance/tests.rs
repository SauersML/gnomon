use super::*;
use crate::map::fit::tests::covariance_operator;
use crate::map::genotypes::DenseBlockSource;
use crate::map::partitioned::mul_rows;
use crate::map::store::GenotypeStore;
use crate::map::testing::{DirectPackedSource, scaler_of, silent, synthetic_genotypes};
use faer::Accum;

#[test]
fn direct_packed_operator_applies_selected_allele_swaps() {
    const N_SAMPLES: usize = 17;
    const N_VARIANTS: usize = 5;
    const SWAPPED: usize = 2;
    let physical = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    let mut oriented = physical.clone();
    for value in &mut oriented[SWAPPED * N_SAMPLES..(SWAPPED + 1) * N_SAMPLES] {
        *value = 2.0 - *value;
    }

    let scaler = scaler_of(&oriented, N_SAMPLES);

    let mut general_source =
        DenseBlockSource::new(&oriented, N_SAMPLES, N_VARIANTS).expect("general source");
    let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());

    let mut kinds = vec![MatchKind::Exact; N_VARIANTS];
    kinds[SWAPPED] = MatchKind::Swap;
    let mut direct =
        DirectPackedSource::new(&physical, N_SAMPLES, N_VARIANTS).with_match_kinds(kinds);
    let packed = covariance_operator(&mut direct, N_VARIANTS, scaler);

    let rhs = Mat::<f64>::from_fn(N_SAMPLES, 5, |row, col| {
        ((row * 11 + col * 7) % 13) as f64 - 6.0
    });
    let mut expected = Mat::<f64>::zeros(N_SAMPLES, 5);
    general
        .apply_with_factor(expected.as_mut(), None, rhs.as_ref(), Par::Seq)
        .expect("tile product");

    let mut actual = Mat::<f64>::zeros(N_SAMPLES, 5);
    assert!(packed.try_apply_hardcall_packed(actual.as_mut(), None, rhs.as_ref()));
    let mut max_diff = 0.0f64;
    for col in 0..rhs.ncols() {
        for row in 0..N_SAMPLES {
            max_diff = max_diff.max((expected[(row, col)] - actual[(row, col)]).abs());
        }
    }
    assert!(max_diff < 1.0e-9, "max difference was {max_diff}");
}

#[test]
fn direct_packed_operator_applies_selected_sample_rows() {
    const PHYSICAL_SAMPLES: usize = 37;
    const N_VARIANTS: usize = 13;
    let sample_selection: Vec<usize> = (0..PHYSICAL_SAMPLES)
        .filter(|sample| sample % 3 != 1)
        .collect();
    let n_samples = sample_selection.len();
    let mut physical = synthetic_genotypes(PHYSICAL_SAMPLES, N_VARIANTS);
    for (index, value) in physical.iter_mut().enumerate() {
        if index % 29 == 7 {
            *value = f64::NAN;
        }
    }
    let mut selected = Vec::with_capacity(n_samples * N_VARIANTS);
    for variant in 0..N_VARIANTS {
        for &sample in &sample_selection {
            selected.push(physical[variant * PHYSICAL_SAMPLES + sample]);
        }
    }

    let scaler = scaler_of(&selected, n_samples);

    let mut general_source =
        DenseBlockSource::new(&selected, n_samples, N_VARIANTS).expect("general source");
    let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());

    let mut direct = DirectPackedSource::new(&physical, PHYSICAL_SAMPLES, N_VARIANTS)
        .with_sample_selection(sample_selection);
    let packed = covariance_operator(&mut direct, N_VARIANTS, scaler);

    let rhs = Mat::<f64>::from_fn(n_samples, 5, |row, col| {
        ((row * 11 + col * 7) % 13) as f64 - 6.0
    });
    let mut expected = Mat::<f64>::zeros(n_samples, 5);
    general
        .apply_with_factor(expected.as_mut(), None, rhs.as_ref(), Par::Seq)
        .expect("tile product");

    let mut actual = Mat::<f64>::zeros(n_samples, 5);
    assert!(packed.try_apply_hardcall_packed(actual.as_mut(), None, rhs.as_ref()));
    let mut scale = 0.0f64;
    let mut max_diff = 0.0f64;
    for col in 0..rhs.ncols() {
        for row in 0..n_samples {
            scale = scale.max(expected[(row, col)].abs());
            max_diff = max_diff.max((expected[(row, col)] - actual[(row, col)]).abs());
        }
    }
    assert!(
        max_diff <= 1.0e-10 * scale.max(1.0),
        "selected packed rows differ by {max_diff} (magnitude {scale})"
    );
}

/// The packed 2-bit kernel must compute the same operator application as
/// the general f64 tile path it is an optimization of.
///
/// The kernel carries the right-hand side in lanes of four columns, twelve
/// lanes to a group, so the widths that matter straddle those boundaries:
/// 1 is the single-column case, 3 and 5 leave a partial lane, 48 fills a
/// group exactly, and 49 and 53 spill into a second group. Its scatter
/// tables take variants eight at a time, and 23 variants leave a short
/// last group.
#[test]
fn packed_hard_call_kernel_matches_the_general_path() {
    const N_SAMPLES: usize = 37;
    const N_VARIANTS: usize = 23;
    const BLOCK_CAPACITY: usize = 8;

    // 37 samples is deliberately not a multiple of four, so the last packed
    // byte carries padding the kernel has to stop short of; the scattered
    // missing calls exercise the 2-bit "missing" code on both paths.
    let mut data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    for (index, value) in data.iter_mut().enumerate() {
        if index % 17 == 5 {
            *value = f64::NAN;
        }
    }

    let scaler = scaler_of(&data, N_SAMPLES);

    // General path: a source with no packed view at all, so the operator
    // decodes f64 tiles and multiplies them with faer.
    let mut general_source =
        DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("dense source");
    let general = covariance_operator(&mut general_source, BLOCK_CAPACITY, scaler.clone());

    // Packed path: the same genotypes at 2 bits a call.
    let mut store = GenotypeStore::new(N_SAMPLES, N_VARIANTS, usize::MAX).expect("no limit");
    assert!(store.push(&data) && store.hard_call_packed().is_some());
    let packed = covariance_operator(&mut store, BLOCK_CAPACITY, scaler);

    for &ncols in &[1usize, 3, 4, 5, 8, 31, 32, 33, 40, 48, 49, 53] {
        let rhs = Mat::<f64>::from_fn(N_SAMPLES, ncols, |row, col| {
            ((row * 7 + col * 13) % 11) as f64 - 5.0
        });

        let mut general_out = Mat::<f64>::zeros(N_SAMPLES, ncols);
        general
            .apply_with_factor(general_out.as_mut(), None, rhs.as_ref(), Par::Seq)
            .expect("tile product");

        // `apply` zeroes `out` before dispatching and the kernel only ever
        // accumulates, so the caller owns the zeroing either way.
        let mut packed_out = Mat::<f64>::zeros(N_SAMPLES, ncols);
        assert!(
            packed.try_apply_hardcall_packed(packed_out.as_mut(), None, rhs.as_ref()),
            "packed kernel refused a {ncols}-column right-hand side"
        );

        let mut scale = 0.0f64;
        let mut max_diff = 0.0f64;
        for row in 0..N_SAMPLES {
            for col in 0..ncols {
                let expected = general_out[(row, col)];
                scale = scale.max(expected.abs());
                max_diff = max_diff.max((expected - packed_out[(row, col)]).abs());
            }
        }

        // Not bit-for-bit: faer's blocked GEMM and the kernel's sequential
        // accumulation sum the same terms in different orders.
        assert!(
            max_diff <= 1.0e-10 * scale.max(1.0),
            "width {ncols}: packed and general paths differ by {max_diff} (magnitude {scale})"
        );
    }
}

/// Across several leaves, with and without a sample subset, the packed
/// product must match the tile path's operator and factor images to
/// roundoff, and give the same bits on any number of threads: its leaves,
/// lane groups and merge order are fixed shapes.
#[test]
fn packed_covariance_product_spans_leaves_and_ignores_the_thread_count() {
    use crate::map::packed::LEAF_ROWS;
    const PHYSICAL_SAMPLES: usize = 2 * LEAF_ROWS + 1_003;
    const N_VARIANTS: usize = 11;
    const WIDTH: usize = 53;

    let mut physical = synthetic_genotypes(PHYSICAL_SAMPLES, N_VARIANTS);
    for (index, value) in physical.iter_mut().enumerate() {
        if index % 23 == 9 {
            *value = f64::NAN;
        }
    }
    let subset: Vec<usize> = (0..PHYSICAL_SAMPLES)
        .filter(|sample| sample % 5 != 3)
        .collect();

    for selection in [None, Some(subset)] {
        let n_samples = selection.as_ref().map_or(PHYSICAL_SAMPLES, Vec::len);
        let mut logical = Vec::with_capacity(n_samples * N_VARIANTS);
        for variant in 0..N_VARIANTS {
            let column = &physical[variant * PHYSICAL_SAMPLES..(variant + 1) * PHYSICAL_SAMPLES];
            match &selection {
                Some(rows) => logical.extend(rows.iter().map(|&row| column[row])),
                None => logical.extend_from_slice(column),
            }
        }

        let scaler = scaler_of(&logical, n_samples);

        let rhs = Mat::<f64>::from_fn(n_samples, WIDTH, |row, col| {
            (((row * 31 + col * 17) % 29) as f64 - 14.0) / 7.0
        });

        let mut general_source =
            DenseBlockSource::new(&logical, n_samples, N_VARIANTS).expect("general source");
        let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());
        let mut expected_out = Mat::<f64>::zeros(n_samples, WIDTH);
        let mut expected_factor = Mat::<f64>::zeros(N_VARIANTS, WIDTH);
        general
            .apply_with_factor(
                expected_out.as_mut(),
                Some(expected_factor.as_mut()),
                rhs.as_ref(),
                Par::Seq,
            )
            .expect("tile product");

        let mut direct = DirectPackedSource::new(&physical, PHYSICAL_SAMPLES, N_VARIANTS);
        if let Some(rows) = &selection {
            direct = direct.with_sample_selection(rows.clone());
        }
        let packed = covariance_operator(&mut direct, N_VARIANTS, scaler);
        let packed_products = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool")
                .install(|| {
                    let mut out = Mat::<f64>::zeros(n_samples, WIDTH);
                    let mut factor = Mat::<f64>::zeros(N_VARIANTS, WIDTH);
                    assert!(
                        packed.try_apply_hardcall_packed(
                            out.as_mut(),
                            Some(factor.as_mut()),
                            rhs.as_ref()
                        ),
                        "packed product refused {n_samples} rows"
                    );
                    (out, factor)
                })
        };

        let (serial_out, serial_factor) = packed_products(1);
        for (name, expected, actual) in [
            ("operator image", &expected_out, &serial_out),
            ("factor image", &expected_factor, &serial_factor),
        ] {
            let mut magnitude = 0.0f64;
            let mut max_diff = 0.0f64;
            for col in 0..WIDTH {
                for row in 0..expected.nrows() {
                    magnitude = magnitude.max(expected[(row, col)].abs());
                    max_diff = max_diff.max((expected[(row, col)] - actual[(row, col)]).abs());
                }
            }
            assert!(
                max_diff <= 1.0e-10 * magnitude.max(1.0),
                "{name} over {n_samples} rows: packed and tile paths differ by {max_diff} (magnitude {magnitude})"
            );
        }
        for threads in [3usize, 8] {
            let (out, factor) = packed_products(threads);
            for (name, serial, threaded) in [
                ("operator image", &serial_out, &out),
                ("factor image", &serial_factor, &factor),
            ] {
                for col in 0..WIDTH {
                    for row in 0..serial.nrows() {
                        assert_eq!(
                            serial[(row, col)].to_bits(),
                            threaded[(row, col)].to_bits(),
                            "{name} entry ({row}, {col}) differs at {threads} threads"
                        );
                    }
                }
            }
        }
    }
}

/// Over several tiles of variants the packed product must match the decoded
/// one to roundoff.
#[test]
fn packed_products_span_tiles() {
    const N_SAMPLES: usize = 2_107;
    const N_VARIANTS: usize = 2_125;
    const WIDTH: usize = 35;

    let mut genotypes = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    for (index, value) in genotypes.iter_mut().enumerate() {
        if index % 101 == 7 {
            *value = f64::NAN;
        }
    }
    let scaler = scaler_of(&genotypes, N_SAMPLES);

    let mut general_source =
        DenseBlockSource::new(&genotypes, N_SAMPLES, N_VARIANTS).expect("general source");
    let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());
    let mut direct = DirectPackedSource::new(&genotypes, N_SAMPLES, N_VARIANTS);
    let packed = covariance_operator(&mut direct, N_VARIANTS, scaler);

    let column_norm = |matrix: &Mat<f64>, col: usize| {
        (0..matrix.nrows())
            .map(|row| matrix[(row, col)].powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let worst = |lhs: &Mat<f64>, rhs: &Mat<f64>| {
        let difference = Mat::from_fn(lhs.nrows(), lhs.ncols(), |row, col| {
            lhs[(row, col)] - rhs[(row, col)]
        });
        (0..WIDTH)
            .map(|col| column_norm(&difference, col))
            .fold(0.0f64, f64::max)
    };

    // The second block is an image of the first, so it leans on the leading
    // axes, where running sums are largest.
    let mut rhs = Mat::<f64>::from_fn(N_SAMPLES, WIDTH, |row, col| {
        (((row * 31 + col * 17 + row * col) % 29) as f64 - 14.0) / 7.0
    });
    for _ in 0..2 {
        for col in 0..WIDTH {
            let norm = column_norm(&rhs, col);
            for row in 0..N_SAMPLES {
                rhs[(row, col)] /= norm;
            }
        }
        let mut decoded = Mat::<f64>::zeros(N_SAMPLES, WIDTH);
        let mut decoded_factor = Mat::<f64>::zeros(N_VARIANTS, WIDTH);
        general
            .apply_with_factor(
                decoded.as_mut(),
                Some(decoded_factor.as_mut()),
                rhs.as_ref(),
                Par::Seq,
            )
            .expect("tile product");
        // Unit columns, so each is a lower bound on the operator's norm.
        let norm = (0..WIDTH)
            .map(|col| column_norm(&decoded, col))
            .fold(0.0f64, f64::max);
        let factor_norm = (norm * (N_SAMPLES - 1) as f64).sqrt();
        let mut image = Mat::<f64>::zeros(N_SAMPLES, WIDTH);
        let mut factor = Mat::<f64>::zeros(N_VARIANTS, WIDTH);
        assert!(packed.try_apply_hardcall_packed(
            image.as_mut(),
            Some(factor.as_mut()),
            rhs.as_ref()
        ));
        let error = worst(&image, &decoded) / norm;
        let factor_error = worst(&factor, &decoded_factor) / factor_norm;
        assert!(
            error <= 1.0e-13 && factor_error <= 1.0e-13,
            "image off by {error:e}, factor by {factor_error:e}, relative to the operator"
        );
        rhs = decoded;
    }
}

/// The variant-side product, `X·q` and then `XᵀX·q/(n−1)` for a block with
/// a row per variant, must match the same products of the standardized
/// matrix the tile path decodes, across leaves, with and without a sample
/// subset, and give the same bits on any number of threads.
#[test]
fn packed_gram_product_matches_the_decoded_matrix_and_ignores_the_thread_count() {
    use crate::map::packed::LEAF_ROWS;
    const PHYSICAL_SAMPLES: usize = 2 * LEAF_ROWS + 1_003;
    const N_VARIANTS: usize = 19;

    let mut physical = synthetic_genotypes(PHYSICAL_SAMPLES, N_VARIANTS);
    for (index, value) in physical.iter_mut().enumerate() {
        if index % 29 == 4 {
            *value = f64::NAN;
        }
    }
    let subset: Vec<usize> = (0..PHYSICAL_SAMPLES)
        .filter(|sample| sample % 7 != 2)
        .collect();

    for selection in [None, Some(subset)] {
        let n_samples = selection.as_ref().map_or(PHYSICAL_SAMPLES, Vec::len);
        let mut logical = Vec::with_capacity(n_samples * N_VARIANTS);
        for variant in 0..N_VARIANTS {
            let column = &physical[variant * PHYSICAL_SAMPLES..(variant + 1) * PHYSICAL_SAMPLES];
            match &selection {
                Some(rows) => logical.extend(rows.iter().map(|&row| column[row])),
                None => logical.extend_from_slice(column),
            }
        }

        let scaler = scaler_of(&logical, n_samples);

        // Xᵀ, from the tile path's factor image of the identity.
        let mut general_source =
            DenseBlockSource::new(&logical, n_samples, N_VARIANTS).expect("general source");
        let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());
        let identity = Mat::<f64>::identity(n_samples, n_samples);
        let mut discarded = Mat::<f64>::zeros(n_samples, n_samples);
        let mut transpose = Mat::<f64>::zeros(N_VARIANTS, n_samples);
        general
            .apply_with_factor(
                discarded.as_mut(),
                Some(transpose.as_mut()),
                identity.as_ref(),
                Par::Seq,
            )
            .expect("tile product");
        let scale = 1.0 / (n_samples as f64 - 1.0);

        for width in [1usize, 5, 13] {
            let rhs = Mat::<f64>::from_fn(N_VARIANTS, width, |row, col| {
                (((row * 13 + col * 7) % 17) as f64 - 8.0) / 5.0
            });
            let mut expected_image = Mat::<f64>::zeros(n_samples, width);
            mul_rows(
                expected_image.as_mut(),
                Accum::Replace,
                transpose.transpose(),
                rhs.as_ref(),
                1.0,
            );
            let mut expected_out = Mat::<f64>::zeros(N_VARIANTS, width);
            mul_rows(
                expected_out.as_mut(),
                Accum::Replace,
                transpose.as_ref(),
                expected_image.as_ref(),
                scale,
            );

            let mut direct = DirectPackedSource::new(&physical, PHYSICAL_SAMPLES, N_VARIANTS);
            if let Some(rows) = &selection {
                direct = direct.with_sample_selection(rows.clone());
            }
            let packed = covariance_operator(&mut direct, N_VARIANTS, scaler.clone());
            assert!(
                packed.packed_gram_available(),
                "the packed view must serve the variant side"
            );
            let products = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool")
                    .install(|| {
                        let mut image = Mat::<f64>::zeros(n_samples, width);
                        let mut out = Mat::<f64>::zeros(N_VARIANTS, width);
                        assert!(
                            packed.try_apply_gram_packed(
                                image.as_mut(),
                                Some(out.as_mut()),
                                rhs.as_ref()
                            ),
                            "packed gram product refused {n_samples} rows"
                        );
                        (image, out)
                    })
            };

            let (serial_image, serial_out) = products(1);
            for (name, expected, actual) in [
                ("sample image", &expected_image, &serial_image),
                ("operator image", &expected_out, &serial_out),
            ] {
                let mut magnitude = 0.0f64;
                let mut max_diff = 0.0f64;
                for col in 0..width {
                    for row in 0..expected.nrows() {
                        magnitude = magnitude.max(expected[(row, col)].abs());
                        max_diff = max_diff.max((expected[(row, col)] - actual[(row, col)]).abs());
                    }
                }
                assert!(
                    max_diff <= 1.0e-10 * magnitude.max(1.0),
                    "{name} over {n_samples} rows at width {width}: packed and decoded products differ by {max_diff} (magnitude {magnitude})"
                );
            }
            for threads in [3usize, 8] {
                let (image, out) = products(threads);
                for (name, serial, threaded) in [
                    ("sample image", &serial_image, &image),
                    ("operator image", &serial_out, &out),
                ] {
                    for col in 0..width {
                        for row in 0..serial.nrows() {
                            assert_eq!(
                                serial[(row, col)].to_bits(),
                                threaded[(row, col)].to_bits(),
                                "{name} entry ({row}, {col}) differs at {threads} threads"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The operator and its factor image give the same bits whatever tile width the memory budget picks, for one product chunk.
#[test]
fn covariance_products_do_not_depend_on_the_tile_width() {
    // 10,000 samples take their products sixteen variants at a time. 203
    // variants are twelve chunks and a remainder, in tiles of one chunk,
    // three, four, and one tile holding everything.
    const N_SAMPLES: usize = 10_000;
    const N_VARIANTS: usize = 203;
    const CHUNK: usize = 16;

    let data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    let scaler = scaler_of(&data, N_SAMPLES);

    let rhs = Mat::<f64>::from_fn(N_SAMPLES, 12, |row, col| {
        ((row * 31 + col * 17) % 29) as f64 - 14.0
    });
    let par = Par::rayon(3);
    let products = |capacity: usize| {
        let mut source = DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("dense source");
        let mut image = Mat::<f64>::zeros(N_SAMPLES, rhs.ncols());
        let mut factor = Mat::<f64>::zeros(N_VARIANTS, rhs.ncols());
        {
            let operator = StandardizedCovarianceOp::new(
                &mut source,
                capacity,
                CHUNK,
                scaler.clone(),
                None,
                silent(),
            );
            operator
                .apply_with_factor(image.as_mut(), Some(factor.as_mut()), rhs.as_ref(), par)
                .expect("tile product");
        }
        [image, factor]
    };
    let same_bits = |expected: &Mat<f64>, actual: &Mat<f64>| {
        expected.nrows() == actual.nrows()
            && expected.ncols() == actual.ncols()
            && (0..expected.ncols()).all(|col| {
                (0..expected.nrows())
                    .all(|row| expected[(row, col)].to_bits() == actual[(row, col)].to_bits())
            })
    };

    let whole = products(DEFAULT_BLOCK_WIDTH);
    for capacity in [CHUNK, 3 * CHUNK, 4 * CHUNK] {
        let tiled = products(capacity);
        let names = ["operator image", "factor image"];
        for (name, (expected, actual)) in names.into_iter().zip(whole.iter().zip(&tiled)) {
            assert!(
                same_bits(expected, actual),
                "{name} differs between {capacity}-variant tiles and one tile"
            );
        }
    }
}
