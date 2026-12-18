use super::*;
use crate::map::genotypes::DenseBlockSource;
use crate::map::testing::{DirectPackedSource, single_chromosome_keys, synthetic_genotypes};
use faer::Side;
use faer::linalg::solvers::Llt as FaerLlt;

/// The weights of all markers of one window by themselves. `system` holds its r².
fn window_weights(system: &Mat<f64>, ridge: f64) -> Vec<f64> {
    let size = system.nrows();
    let rows: Vec<Vec<f64>> = (0..size)
        .map(|i| (0..i).map(|j| system[(i, j)]).collect())
        .collect();
    let mut weights = vec![0.0; size];
    solve_ld_windows(&mut [(0, &(0..size), weights.as_mut_slice())], ridge, |i| {
        (0, &rows[i])
    });
    weights
}

/// The weight of the marker at row `center`, once the whole window's are checked
/// against the definition: shares from 0 to that of an unlinked marker, `R·x = 1` at
/// every one between, at least 1 at those of 0 and at most 1 at the largest. A
/// positive definite `R` allows no other. `system` holds the window's r² on both
/// sides of its diagonal.
fn reference_weight(mut system: Mat<f64>, center: usize, ridge: f64) -> f64 {
    let size = system.nrows();
    let weights = window_weights(&system, ridge);
    for i in 0..size {
        system[(i, i)] = 1.0 + ridge;
    }
    assert!(FaerLlt::new(system.as_ref(), Side::Lower).is_ok());
    let whole = 1.0 / (1.0 + ridge);
    let share = |&weight: &f64| {
        if weight > MIN_LD_WEIGHT {
            weight * weight
        } else {
            0.0
        }
    };
    let shares: Vec<f64> = weights.iter().map(share).collect();
    for (i, &share) in shares.iter().enumerate() {
        let covered: f64 = (0..size).map(|j| system[(i, j)] * shares[j]).sum();
        assert!(share <= whole + 1.0e-15, "marker {i} has the share {share}");
        assert!(
            covered > 1.0 - 1.0e-8 || share > whole - 1.0e-15,
            "marker {i} is covered {covered} times and could have more than {share}"
        );
        assert!(
            covered < 1.0 + 1.0e-8 || share == 0.0,
            "marker {i} is covered {covered} times and has the share {share}"
        );
    }
    weights[center]
}

/// The r² of the markers in `window` from the definition: each column less the mean
/// of its calls, 0 where one is missing, and Pearson's r of those over all samples,
/// freed of its bias. Shares no code with the pass.
fn reference_system(data: &[f64], n_samples: usize, window: &Range<usize>) -> Mat<f64> {
    let columns: Vec<Vec<f64>> = data[window.start * n_samples..window.end * n_samples]
        .chunks(n_samples)
        .map(|column| {
            let calls: Vec<f64> = column.iter().copied().filter(|v| !v.is_nan()).collect();
            let mean = calls.iter().sum::<f64>() / calls.len() as f64;
            let distance = |v: &f64| if v.is_nan() { 0.0 } else { v - mean };
            column.iter().map(distance).collect()
        })
        .collect();
    let product = |i: usize, j: usize| -> f64 {
        columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).sum()
    };
    let n = n_samples as f64;
    Mat::from_fn(window.len(), window.len(), |i, j| {
        let r2 = product(i, j).powi(2) / (product(i, i) * product(j, j));
        ((n - 1.0) * r2 - 1.0) / (n - 2.0)
    })
}

/// The weight of every marker of a raw genotype matrix, straight from the definition.
fn reference_ld_weights(data: &[f64], n_samples: usize, windows: &LdWindows) -> Vec<f64> {
    assert_eq!(windows.len() * n_samples, data.len());
    let weight = |(centre, range): (usize, &Range<usize>)| {
        let system = reference_system(data, n_samples, range);
        reference_weight(system, centre - range.start, windows.ridge)
    };
    windows.ranges.iter().enumerate().map(weight).collect()
}

/// What the fit's own LD pass computes from `data`.
fn ld_weights(
    data: &[f64],
    n_samples: usize,
    windows: &LdWindows,
    block_capacity: usize,
    par: Par,
) -> Vec<f64> {
    let n_variants = data.len() / n_samples;
    let mut source = DenseBlockSource::new(data, n_samples, n_variants).expect("dense source");
    let (statistics, weights) = compute_stats_and_ld_weights(
        &mut source,
        block_capacity,
        windows.clone(),
        n_variants,
        Progress::Silent,
        par,
    )
    .expect("ld weights");
    assert_eq!(statistics.len(), n_variants);
    weights.weights
}

fn assert_ld_weights_match_reference(data: &[f64], n_samples: usize, windows: &LdWindows) {
    let weights = ld_weights(data, n_samples, windows, data.len() / n_samples, Par::Seq);
    let reference = reference_ld_weights(data, n_samples, windows);
    assert_eq!(weights.len(), reference.len());
    let max_diff = weights
        .iter()
        .zip(&reference)
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max);
    assert!(max_diff < 1.0e-9, "max difference was {max_diff}");
}

fn ld_windows(keys: &[VariantKey], window: LdWindow) -> LdWindows {
    LdWindows::new(keys, &window, DEFAULT_LD_RIDGE).expect("windows")
}

#[test]
fn ld_weights_sites_match_reference() {
    let n_samples = 4;
    let observed_variants = 6;
    let data: Vec<f64> = vec![
        0.0, 1.0, 2.0, 1.0, // variant 0
        1.0, 2.0, 0.0, 2.0, // variant 1
        2.0, 1.0, 1.0, 0.0, // variant 2
        0.0, 2.0, 2.0, 1.0, // variant 3
        1.0, 0.0, 2.0, 2.0, // variant 4
        2.0, 2.0, 1.0, 0.0, // variant 5
    ];
    assert_eq!(data.len(), n_samples * observed_variants);

    let config = ld_windows(
        &single_chromosome_keys(observed_variants),
        LdWindow::Sites(3),
    );

    assert_ld_weights_match_reference(&data, n_samples, &config);
}

#[test]
fn site_ld_refuses_a_stream_without_chromosome_keys() {
    let options = FitOptions {
        ld: Some(LdConfig {
            window: Some(LdWindow::Sites(3)),
            ridge: None,
            variant_keys: None,
        }),
        ..FitOptions::default()
    };

    let err = options
        .ld_windows(4)
        .expect_err("chromosome-blind site windows must not be constructed");
    assert!(err.to_string().contains("chromosome keys"));
    assert!(
        options.ld_windows(0).is_err(),
        "an unknown variant count must not turn the weighting off"
    );
}

#[test]
fn ld_weights_bp_window_matches_reference() {
    let n_samples = 4;
    let observed_variants = 5;
    let data: Vec<f64> = vec![
        0.0, 1.0, 2.0, 1.0, // variant 0
        1.0, 2.0, 0.0, 2.0, // variant 1
        2.0, 1.0, 1.0, 0.0, // variant 2
        0.0, 2.0, 2.0, 1.0, // variant 3
        1.0, 0.0, 2.0, 2.0, // variant 4
    ];
    assert_eq!(data.len(), n_samples * observed_variants);

    let keys = vec![
        VariantKey::new("1", 100),
        VariantKey::new("1", 140),
        VariantKey::new("1", 200),
        VariantKey::new("1", 260),
        VariantKey::new("1", 320),
    ];
    let config = ld_windows(&keys, LdWindow::BasePairs(120));

    assert_ld_weights_match_reference(&data, n_samples, &config);
}

#[test]
fn ld_weights_sites_large_window_matches_reference() {
    let n_samples = 8;
    let observed_variants = 32;
    let mut data = Vec::with_capacity(n_samples * observed_variants);
    for variant in 0..observed_variants {
        for sample in 0..n_samples {
            let value = ((variant * 3 + sample * 5) % 4) as f64;
            data.push(value);
        }
    }

    let config = ld_windows(
        &single_chromosome_keys(observed_variants),
        LdWindow::Sites(17),
    );

    assert_ld_weights_match_reference(&data, n_samples, &config);
}

#[test]
fn ld_weights_bp_large_window_matches_reference() {
    let n_samples = 6;
    let observed_variants = 28;
    let mut data = Vec::with_capacity(n_samples * observed_variants);
    for variant in 0..observed_variants {
        for sample in 0..n_samples {
            let value = ((variant * 5 + sample * 7) % 6) as f64;
            data.push(value);
        }
    }

    let keys = (0..observed_variants)
        .map(|idx| VariantKey::new("1", 10 + (idx as u64) * 37))
        .collect::<Vec<_>>();
    let span_bp = 240;
    let config = ld_windows(&keys, LdWindow::BasePairs(span_bp));

    assert_ld_weights_match_reference(&data, n_samples, &config);
}

#[test]
fn ld_weights_do_not_depend_on_the_thread_count() {
    // Windows wide enough for a blocked Cholesky to split its trailing
    // updates, over genotypes that share one latent factor, so that every
    // system is far from the identity.
    let n_samples = 48;
    let observed_variants = 320;
    let window = 257;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let factors: Vec<u64> = (0..n_samples).map(|_| next() % 3).collect();
    let mut data = Vec::with_capacity(n_samples * observed_variants);
    for _ in 0..observed_variants {
        let flipped = next() % 2 == 1;
        for &factor in &factors {
            let call = if next() % 4 == 0 { next() % 3 } else { factor };
            let call = if flipped { 2 - call } else { call };
            data.push(call as f64);
        }
    }

    let config = ld_windows(
        &single_chromosome_keys(observed_variants),
        LdWindow::Sites(window),
    );
    let weights_with = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
            .install(|| ld_weights(&data, n_samples, &config, 64, Par::rayon(threads)))
    };

    let serial = weights_with(1);
    assert!(
        serial.iter().any(|weight| (weight - 1.0).abs() > 1.0e-3),
        "the fixture must carry real LD, or every system is the identity"
    );
    for threads in [2, 3, 8] {
        let parallel = weights_with(threads);
        assert_eq!(serial.len(), parallel.len());
        for (variant, (lhs, rhs)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(
                lhs.to_bits(),
                rhs.to_bits(),
                "variant {variant}: {lhs:e} at 1 thread, {rhs:e} at {threads} threads"
            );
        }
    }
}

#[test]
fn a_marker_its_neighbours_cover_takes_the_floor_and_leaves_them_their_weight() {
    // Marker 0 has the same r² with each of some markers that are independent.
    // Without a share of its own, these are as if it were not there.
    let unlinked = (1.0f64 / (1.0 + DEFAULT_LD_RIDGE)).sqrt();
    for (r2, neighbours) in [(0.7, 2), (0.3, 5)] {
        let system = Mat::<f64>::from_fn(neighbours + 1, neighbours + 1, |i, j| {
            if i.min(j) == 0 { r2 } else { 0.0 }
        });
        let weights = window_weights(&system, DEFAULT_LD_RIDGE);
        assert_eq!(weights[0], MIN_LD_WEIGHT);
        for &weight in &weights[1..] {
            assert!((weight - unlinked).abs() < 1.0e-12, "{weights:?}");
        }
    }
}

/// Strongly linked markers, of which most windows leave several without a share,
/// against the definition in `reference_weight`.
#[test]
fn no_weight_exceeds_that_of_an_unlinked_marker() {
    let unlinked = (1.0f64 / (1.0 + DEFAULT_LD_RIDGE)).sqrt();
    for size in [2, 3, 10, 60] {
        // r² of a Gaussian field over uneven positions, some of them the same.
        let place = |i: usize| ((i * i * 7) % (3 * size)) as f64 / 4.0;
        let system = Mat::<f64>::from_fn(size, size, |i, j| {
            (-(place(i) - place(j)).powi(2) / 8.0).exp()
        });
        let mut without = 0;
        for center in 0..size {
            let weight = reference_weight(system.clone(), center, DEFAULT_LD_RIDGE);
            assert!(weight <= unlinked + 1.0e-12, "{size}, {center}: {weight}");
            without += usize::from(weight == MIN_LD_WEIGHT);
        }
        assert!(size < 60 || without > 10, "only {without} without a share");
    }
}

/// To the bit, both for a smooth field and for the noise of unlinked markers in a few
/// people, where shares lie at both limits.
#[test]
fn windows_solved_together_get_the_weights_each_gets_alone() {
    const MARKERS: usize = 150;
    const REACH: usize = 9;
    const PEOPLE: usize = 12;
    // No window crosses this marker, so some of those solved together share none.
    const GAP: usize = 75;
    let place = |i: usize| i as f64 * 0.9 + ((i * i * 7) % 11) as f64 * 0.3;
    let field = |i: usize, j: usize| (-(place(i) - place(j)).powi(2) / 8.0).exp();
    let calls = synthetic_genotypes(PEOPLE, MARKERS);
    let estimates = reference_system(&calls, PEOPLE, &(0..MARKERS));
    let noise = |i: usize, j: usize| estimates[(i, j)];
    let r2s: [&dyn Fn(usize, usize) -> f64; 2] = [&field, &noise];
    let unlinked = (1.0f64 / (1.0 + DEFAULT_LD_RIDGE)).sqrt();
    for (r2, least_whole) in r2s.into_iter().zip([0, 20]) {
        let run = |i: usize| if i < GAP { 0..GAP } else { GAP..MARKERS };
        let ranges: Vec<Range<usize>> = (0..MARKERS)
            .map(|i| i.saturating_sub(REACH).max(run(i).start)..(i + REACH + 1).min(run(i).end))
            .collect();
        let rows: Vec<(usize, Vec<f64>)> = (0..MARKERS)
            .map(|i| {
                let first = i.saturating_sub(2 * REACH).max(run(i).start);
                (first, (first..i).map(|j| r2(i, j)).collect())
            })
            .collect();
        let mut together = vec![0.0; MARKERS];
        let mut windows: Vec<(usize, &Range<usize>, &mut [f64])> = ranges
            .iter()
            .zip(together.chunks_mut(1))
            .enumerate()
            .map(|(centre, (range, weight))| (centre, range, weight))
            .collect();
        for windows in windows.chunks_mut(LD_WINDOWS_TOGETHER) {
            solve_ld_windows(windows, DEFAULT_LD_RIDGE, |i| (rows[i].0, &rows[i].1));
        }
        for (centre, range) in ranges.iter().enumerate() {
            let system = Mat::<f64>::from_fn(range.len(), range.len(), |i, j| {
                r2(range.start + i, range.start + j)
            });
            let alone = reference_weight(system, centre - range.start, DEFAULT_LD_RIDGE);
            assert_eq!(together[centre].to_bits(), alone.to_bits(), "{centre}");
        }
        let count = |wanted: f64| together.iter().filter(|&&weight| weight == wanted).count();
        assert!(count(MIN_LD_WEIGHT) > 0, "no marker is without a share");
        assert!(
            count(unlinked) >= least_whole,
            "only {} at the upper limit",
            count(unlinked)
        );
    }
}

/// Four hundred people and three hundred unlinked markers in one window. Each pair's
/// r² is off by 1/n or so, and cut off at 0 those would add up to a fourth of a
/// marker's share.
#[test]
fn chance_links_do_not_add_up() {
    const PEOPLE: usize = 400;
    const MARKERS: usize = 300;
    let data = synthetic_genotypes(PEOPLE, MARKERS);
    let mean_weight = |system: &Mat<f64>| {
        window_weights(system, DEFAULT_LD_RIDGE).iter().sum::<f64>() / MARKERS as f64
    };
    let estimates = reference_system(&data, PEOPLE, &(0..MARKERS));
    let kept = mean_weight(&estimates);
    let cut = mean_weight(&Mat::from_fn(MARKERS, MARKERS, |i, j| {
        estimates[(i, j)].max(0.0)
    }));
    assert!(kept > 0.97, "{kept}");
    assert!(cut < 0.9, "{cut}");
}

/// Every marker lacks calls of other people, and each window still has a positive
/// definite system at the ridge asked for, which `reference_weight` checks.
#[test]
fn ld_weights_take_missing_calls_at_the_mean() {
    const NAN: f64 = f64::NAN;
    const PEOPLE: usize = 12;
    // Marker 1 equals marker 0 over the first four people and marker 2 over the next
    // four, and markers 0 and 2 are uncorrelated over the last four. From the people
    // two markers share, their r² are 1, 1 and 0, which no three markers can have: that
    // system has the eigenvalue 1 − √2.
    let contradictory = [
        [0.0, 1.0, 2.0, 1.0, NAN, NAN, NAN, NAN, 0.0, 1.0, 2.0, 1.0],
        [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, NAN, NAN, NAN, NAN],
        [NAN, NAN, NAN, NAN, 0.0, 1.0, 2.0, 1.0, 1.0, 0.0, 1.0, 2.0],
        [1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
    ];
    // Markers 0 and 1 agree on the four people who have both, and marker 3 is a dosage.
    let barely_overlapping = [
        [0.0, 1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0, NAN, NAN, NAN, NAN],
        [NAN, NAN, NAN, NAN, 2.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0],
        [1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0],
        [0.5, 1.0, NAN, 1.5, 2.0, 0.0, 0.9, 2.0, NAN, NAN, 1.2, 0.1],
    ];
    for data in [&contradictory, &barely_overlapping] {
        for sites in [3, 7] {
            let windows = ld_windows(&single_chromosome_keys(4), LdWindow::Sites(sites));
            assert_ld_weights_match_reference(data.as_flattened(), PEOPLE, &windows);
        }
    }
}

/// A marker with one genotype, or with a dosage whose mean is rounded, is linked to
/// none, and neither is anything in two people.
#[test]
fn a_marker_without_variation_is_linked_to_none() {
    let varied = [0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0];
    let r2 = |a: &[f64], b: &[f64]| {
        let [a, b] = [a, b].map(|column| {
            let mut codes = LdVariantCodes::Empty;
            codes.fill(column);
            codes
        });
        ld_pair_r2(&a, &b, 7)
    };
    for constant in [0.0, 1.0, 2.0, 0.1, 1.7] {
        assert_eq!(r2(&[constant; 7], &varied), 0.0, "{constant}");
    }
    assert!((r2(&varied, &varied) - 1.0).abs() < 1.0e-12);
    let mut codes = LdVariantCodes::Empty;
    codes.fill(&[0.0, 1.0]);
    assert_eq!(ld_pair_r2(&codes, &codes, 2), 0.0);
}

#[test]
fn ld_weights_of_shared_windows_match_single_centre_solves() {
    // Clustered positions make runs of centres share one base-pair window,
    // which the stream factors once for the whole run. Every centre must
    // still get exactly the bits a solve of its own window gives. Markers 1
    // and 5 have missing calls and marker 6 carries a dosage, so every pair
    // kernel feeds the systems.
    const N_SAMPLES: usize = 40;
    let keys: Vec<VariantKey> = [100u64, 100, 100, 400, 400, 700, 700, 700, 1_000]
        .into_iter()
        .map(|position| VariantKey::new("1", position))
        .collect();
    let n_variants = keys.len();
    let mut data = Vec::with_capacity(N_SAMPLES * n_variants);
    for variant in 0..n_variants {
        for sample in 0..N_SAMPLES {
            let shared = (sample * 5 + sample / 3) % 3;
            let value = if variant % 4 == 1 && sample % 9 == 4 {
                f64::NAN
            } else if variant == 6 && sample == 11 {
                0.5
            } else if (sample * (variant + 2) + variant) % 7 == 0 {
                ((shared + 1) % 3) as f64
            } else {
                shared as f64
            };
            data.push(value);
        }
    }

    let config = ld_windows(&keys, LdWindow::BasePairs(700));
    assert!(
        config.ranges.windows(2).any(|pair| pair[0] == pair[1]),
        "no two centres share a window, so nothing here is solved jointly"
    );

    for par in [Par::Seq, Par::rayon(4)] {
        let mut source = DenseBlockSource::new(&data, N_SAMPLES, n_variants).expect("dense source");
        let (_, weights) = compute_stats_and_ld_weights(
            &mut source,
            4,
            config.clone(),
            n_variants,
            Progress::Silent,
            par,
        )
        .expect("ld weights");

        let codes: Vec<LdVariantCodes> = (0..n_variants)
            .map(|variant| {
                let mut codes = LdVariantCodes::Empty;
                codes.fill(&data[variant * N_SAMPLES..(variant + 1) * N_SAMPLES]);
                codes
            })
            .collect();

        for (centre, range) in config.ranges.iter().enumerate() {
            let size = range.len();
            let mut system = Mat::<f64>::zeros(size, size);
            for i in 0..size {
                for j in 0..i {
                    let [a, b] = [i, j].map(|at| &codes[range.start + at]);
                    let value = ld_pair_r2(a, b, N_SAMPLES);
                    system[(i, j)] = value;
                    system[(j, i)] = value;
                }
            }
            let expected = reference_weight(system, centre - range.start, DEFAULT_LD_RIDGE);
            assert_eq!(
                weights.weights[centre].to_bits(),
                expected.to_bits(),
                "centre {centre}: weight {} but its own solve gives {expected}",
                weights.weights[centre]
            );
        }

        let isolated = (1.0f64 / (1.0 + DEFAULT_LD_RIDGE)).sqrt();
        assert!(
            weights
                .weights
                .iter()
                .any(|weight| (weight - isolated).abs() > 1.0e-6),
            "no pair in this dataset correlated, so the comparison proves nothing"
        );
    }
}

#[test]
fn packed_ld_pass_matches_the_decoded_pass_bit_for_bit() {
    // 131 samples leave a partial last byte and a partial last plane word.
    // Scattered missing calls and swapped allele matches exercise every
    // code the packed planes translate, and neighbouring markers share most
    // genotypes so the windows carry real LD. Reading packed calls must hand
    // back the decoding pass's weights and statistics to the bit. A packed
    // pass that quietly fell back to decoding would fail here: this source
    // decodes physical dosages, without the swap.
    const N_SAMPLES: usize = 131;
    const N_VARIANTS: usize = 40;
    let mut physical = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    for variant in (1..N_VARIANTS).filter(|variant| variant % 3 != 0) {
        for sample in (0..N_SAMPLES).filter(|sample| sample % 5 != 0) {
            physical[variant * N_SAMPLES + sample] = physical[(variant - 1) * N_SAMPLES + sample];
        }
    }
    for (index, value) in physical.iter_mut().enumerate() {
        if index % 23 == 7 || ((index / N_SAMPLES) % 7 == 2 && index % 3 == 0) {
            *value = f64::NAN;
        }
    }
    let kinds: Vec<MatchKind> = (0..N_VARIANTS)
        .map(|variant| {
            if variant % 4 == 1 {
                MatchKind::Swap
            } else {
                MatchKind::Exact
            }
        })
        .collect();
    // What a decoding source yields for the same calls: a swapped match
    // counts the other allele.
    let logical: Vec<f64> = physical
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if kinds[index / N_SAMPLES] == MatchKind::Swap && !value.is_nan() {
                2.0 - value
            } else {
                value
            }
        })
        .collect();

    let keys: Vec<VariantKey> = (0..N_VARIANTS)
        .map(|variant| {
            let chromosome = if variant < 25 { "1" } else { "2" };
            VariantKey::new(chromosome, 1_000 + (variant / 2) as u64 * 150)
        })
        .collect();
    let configs = [
        ld_windows(&keys, LdWindow::Sites(5)),
        ld_windows(&keys, LdWindow::BasePairs(600)),
    ];

    let bits = |values: &[f64]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let isolated = (1.0f64 / (1.0 + DEFAULT_LD_RIDGE)).sqrt();
    for config in &configs {
        for par in [Par::Seq, Par::rayon(4)] {
            let mut decoded =
                DenseBlockSource::new(&logical, N_SAMPLES, N_VARIANTS).expect("dense source");
            let (decoded_statistics, decoded_weights) = compute_stats_and_ld_weights(
                &mut decoded,
                8,
                config.clone(),
                N_VARIANTS,
                Progress::Silent,
                par,
            )
            .expect("decoded pass");
            let mut packed = DirectPackedSource::new(&physical, N_SAMPLES, N_VARIANTS)
                .with_match_kinds(kinds.clone());
            let (packed_statistics, packed_weights) = compute_stats_and_ld_weights(
                &mut packed,
                8,
                config.clone(),
                N_VARIANTS,
                Progress::Silent,
                par,
            )
            .expect("packed pass");

            assert_eq!(
                bits(&decoded_weights.weights),
                bits(&packed_weights.weights)
            );
            let [decoded, packed] = [&decoded_statistics, &packed_statistics].map(|statistics| {
                [
                    bits(&statistics.scaler.frequencies),
                    bits(&statistics.scaler.scales),
                    bits(&statistics.standardized_sums_sq),
                ]
            });
            assert_eq!(decoded, packed);
            assert!(
                decoded_weights
                    .weights
                    .iter()
                    .any(|weight| (weight - isolated).abs() > 1.0e-6),
                "no pair in this dataset correlated, so the comparison proves nothing"
            );
        }
    }
}

#[test]
fn bp_window_treated_as_total_span() {
    let keys = vec![
        VariantKey::new("1", 100),
        VariantKey::new("1", 140),
        VariantKey::new("1", 180),
        VariantKey::new("1", 220),
    ];

    let LdWindows { ranges, size, .. } = ld_windows(&keys, LdWindow::BasePairs(100));

    assert_eq!(size, 3);
    assert_eq!(ranges.len(), keys.len());

    assert_eq!((ranges[1].start, ranges[1].end), (0, 3));
    assert_eq!((ranges[2].start, ranges[2].end), (1, 4));
}

#[test]
fn bp_window_uses_total_span_for_odds() {
    let keys = vec![VariantKey::new("1", 1), VariantKey::new("1", 52)];

    let LdWindows { ranges, size, .. } = ld_windows(&keys, LdWindow::BasePairs(101));

    assert_eq!(size, 1);
    assert_eq!(ranges.len(), keys.len());

    assert_eq!((ranges[0].start, ranges[0].end), (0, 1));
    assert_eq!((ranges[1].start, ranges[1].end), (1, 2));
}

/// The window each variant is solved from, taken in the order the streaming
/// pass solves them, with what the pass keeps checked against what every
/// window needs.
fn replay_ld_windows(windows: &LdWindows, n_variants: usize) -> Vec<Vec<usize>> {
    assert_eq!(windows.len(), n_variants);
    let mut solved = Vec::new();
    for arrived in 1..=n_variants {
        let next = solved.len();
        for centre in next..windows.ready_end(next, arrived) {
            let window = windows.ranges[centre].clone();
            assert!(window.contains(&centre) && window.end <= arrived);
            assert!(window.start >= windows.first_member(next));
            for marker in window.clone() {
                assert!(windows.first_partner(marker) <= window.start);
            }
            solved.push(window.collect());
        }
    }
    assert_eq!(solved.len(), n_variants, "some variants were not weighted");
    for marker in 0..n_variants {
        let holders = windows
            .ranges
            .iter()
            .filter(|range| range.contains(&marker));
        assert_eq!(
            Some(windows.first_partner(marker)),
            holders.map(|range| range.start).min(),
        );
    }
    solved
}

#[test]
fn sites_window_reaches_its_full_width_mid_genome() {
    // The scheduler used to solve each centre the moment it was pushed and
    // size the window against whatever the ring held, which left a request
    // for many markers permanently satisfied by three — `[i-2, i-1, i]`,
    // centre at the right edge. Away from the ends of the stream every
    // window must now be exactly as wide as it was asked to be, with the
    // centre in the middle.
    const N_VARIANTS: usize = 40;
    const WINDOW: usize = 11;
    let half = WINDOW / 2;

    let config = ld_windows(&single_chromosome_keys(N_VARIANTS), LdWindow::Sites(WINDOW));
    let windows = replay_ld_windows(&config, N_VARIANTS);

    for centre in 0..N_VARIANTS {
        let expected: Vec<usize> =
            (centre.saturating_sub(half)..(centre + half + 1).min(N_VARIANTS)).collect();
        assert_eq!(windows[centre], expected, "window for variant {centre}");
    }

    for centre in half..N_VARIANTS - half {
        assert_eq!(
            windows[centre].len(),
            WINDOW,
            "interior variant {centre} was solved from a truncated window"
        );
        assert_eq!(windows[centre][half], centre);
    }
}

#[test]
fn windows_too_large_for_memory_are_refused() {
    let windows = ld_windows(&single_chromosome_keys(3_000), LdWindow::Sites(2_001));
    windows
        .check_memory(16, 4 << 30)
        .expect("they take 1.1 GiB");
    let refusal = windows
        .check_memory(16, 1 << 30)
        .expect_err("they do not fit in 1 GiB")
        .to_string();
    assert!(refusal.contains("2001 variants"), "{refusal}");
    windows.check_memory(8, 1 << 30).expect("half the threads");
}

#[test]
fn a_site_window_wider_than_the_file_holds_every_marker() {
    let config = ld_windows(&single_chromosome_keys(4), LdWindow::Sites(51));
    assert_eq!(config.ranges[..], [0..4, 0..4, 0..4, 0..4]);
}

#[test]
fn sites_window_never_spans_two_chromosomes() {
    // Twelve markers on chr1 followed by twelve on chr2, adjacent in the
    // stream and nowhere near each other in the genome. Cut from stream
    // order alone, the windows around index 11 and 12 would mix them and
    // report "LD" between chromosomes.
    const PER_CHROMOSOME: usize = 12;
    const WINDOW: usize = 9;
    let keys: Vec<VariantKey> = (0..PER_CHROMOSOME)
        .map(|idx| VariantKey::new("1", 1_000 + idx as u64 * 100))
        .chain((0..PER_CHROMOSOME).map(|idx| VariantKey::new("2", 1_000 + idx as u64 * 100)))
        .collect();

    let config = ld_windows(&keys, LdWindow::Sites(WINDOW));
    let windows = replay_ld_windows(&config, keys.len());

    for (centre, window) in windows.iter().enumerate() {
        assert!(window.contains(&centre), "variant {centre} left its window");
        for &member in window {
            assert_eq!(
                keys[member].chromosome, keys[centre].chromosome,
                "variant {centre} was weighted against variant {member} on another chromosome"
            );
        }
    }

    // Clipping is to the chromosome, not to the boundary's aftermath: a
    // centre with room on both sides of it still gets the full window.
    let interior = PER_CHROMOSOME + WINDOW / 2;
    assert_eq!(windows[interior].len(), WINDOW);
    assert_eq!(windows[interior][0], PER_CHROMOSOME);

    // The boundary itself: the last marker of chr1 keeps its left flank and
    // loses its right, and the first of chr2 the other way round.
    assert_eq!(
        windows[PER_CHROMOSOME - 1].last(),
        Some(&(PER_CHROMOSOME - 1))
    );
    assert_eq!(windows[PER_CHROMOSOME][0], PER_CHROMOSOME);
}

#[test]
fn bp_window_never_spans_two_chromosomes() {
    // Positions deliberately collide across chromosomes: a range builder
    // comparing positions without chromosomes would merge all four markers
    // into one window.
    let keys = vec![
        VariantKey::new("1", 100),
        VariantKey::new("1", 140),
        VariantKey::new("2", 100),
        VariantKey::new("2", 140),
    ];

    let LdWindows { ranges, size, .. } = ld_windows(&keys, LdWindow::BasePairs(200));

    assert_eq!(size, 2);
    assert_eq!((ranges[0].start, ranges[0].end), (0, 2));
    assert_eq!((ranges[1].start, ranges[1].end), (0, 2));
    assert_eq!((ranges[2].start, ranges[2].end), (2, 4));
    assert_eq!((ranges[3].start, ranges[3].end), (2, 4));
}

#[test]
fn a_window_ends_where_positions_start_over() {
    // PLINK writes the pseudoautosomal rows of X as 25, after all of 23.
    for (body, pseudoautosomal) in [("23", "25"), ("X", "X")] {
        let keys: Vec<VariantKey> = [100, 200, 300]
            .map(|position| VariantKey::new(body, position))
            .into_iter()
            .chain([50, 150].map(|position| VariantKey::new(pseudoautosomal, position)))
            .collect();
        let ranges = |window| ld_windows(&keys, window).ranges.to_vec();
        assert_eq!(
            ranges(LdWindow::BasePairs(1_000)),
            [0..3, 0..3, 0..3, 3..5, 3..5]
        );
        assert_eq!(ranges(LdWindow::Sites(3)), [0..2, 0..3, 1..3, 3..5, 3..5]);
    }
}

#[test]
fn ld_ranges_must_describe_the_streamed_variant_list() {
    // Stands in for `--maf` on a PLINK fileset: the windows are cut from a
    // key list the filter has not been applied to, the stream delivers the
    // retained variants renumbered from zero, and every index in the
    // schedule then names a different marker than the one it was cut for —
    // with no index out of bounds and no weight out of range to show for
    // it. Both directions of the disagreement have to stop the fit.
    const N_SAMPLES: usize = 5;
    const WINDOW: usize = 3;

    let run = |streamed: usize, keyed: usize| -> Result<(), HwePcaError> {
        let data: Vec<f64> = (0..N_SAMPLES * streamed)
            .map(|idx| (idx % 3) as f64)
            .collect();
        let keys: Vec<VariantKey> = (0..keyed)
            .map(|idx| VariantKey::new("1", 1_000 + idx as u64 * 50))
            .collect();
        let config = ld_windows(&keys, LdWindow::Sites(WINDOW));

        let mut source = DenseBlockSource::new(&data, N_SAMPLES, streamed).expect("dense source");
        compute_stats_and_ld_weights(
            &mut source,
            streamed,
            config,
            streamed,
            Progress::Silent,
            Par::Seq,
        )
        .map(|_| ())
    };

    for (streamed, keyed) in [(7usize, 9usize), (9, 7)] {
        let err = run(streamed, keyed)
            .expect_err("a schedule cut from a different variant list must not produce weights");
        assert!(
            err.to_string().contains("different variant list"),
            "streamed {streamed} against {keyed} keys reported: {err}"
        );
    }

    // The agreeing case is the control: the same machinery must weight a
    // stream whose length matches the list it was cut from.
    run(8, 8).expect("matched lists are the case this is meant to allow");
}
