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

/// The r² of every two markers from the definition: each column less the mean of its
/// calls, 0 where one is missing, and Pearson's r of those over all samples, freed of its
/// bias. Shares no code with the pass.
pub(super) fn reference_r2(data: &[f64], n_samples: usize) -> Mat<f64> {
    let columns: Vec<Vec<f64>> = data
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
    Mat::from_fn(columns.len(), columns.len(), |i, j| {
        let r2 = product(i, j).powi(2) / (product(i, i) * product(j, j));
        ((n - 1.0) * r2 - 1.0) / (n - 2.0)
    })
}

fn ld_windows(keys: &[VariantKey], window: LdWindow) -> LdWindows {
    LdWindows::new(keys, &window, DEFAULT_LD_RIDGE).expect("windows")
}

/// The weights of the pass, and the statistics it takes on the way.
fn pass<S: VariantBlockSource>(
    source: &mut S,
    windows: &LdWindows,
    threads: usize,
) -> [Vec<f64>; 4] {
    let (statistics, ld) = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(|| statistics_and_ld_weights(source, 64, windows, Progress::Silent))
        .expect("ld weights");
    let scaler = statistics.scaler;
    [
        ld.weights,
        scaler.frequencies,
        scaler.scales,
        statistics.standardized_sums_sq,
    ]
}

fn assert_weights_are_those_of(r2: &Mat<f64>, windows: &LdWindows, weights: &[f64]) {
    assert_eq!(weights.len(), windows.len());
    for (centre, range) in windows.ranges.iter().enumerate() {
        let system = Mat::from_fn(range.len(), range.len(), |i, j| {
            r2[(range.start + i, range.start + j)]
        });
        let expected = reference_weight(system, centre - range.start, windows.ridge);
        let off = (weights[centre] - expected).abs();
        assert!(off < 1.0e-9, "marker {centre} of {range:?}: {off:e} off");
    }
}

/// Neighbouring markers share most of their calls, some calls are missing, some alleles
/// swapped, two markers stand at each position and people are left out. From 2-bit calls
/// and from dosages, on one thread and on several, the weights are those of the definition
/// and the same to the bit. 131 people leave a partial last byte and a partial last word.
#[test]
fn weights_are_those_of_the_definition_by_every_route() {
    const PEOPLE: usize = 131;
    const MARKERS: usize = 200;
    let mut physical = synthetic_genotypes(PEOPLE, MARKERS);
    for marker in (1..MARKERS).filter(|marker| marker % 3 != 0) {
        for person in (0..PEOPLE).filter(|person| person % 5 != 0) {
            physical[marker * PEOPLE + person] = physical[(marker - 1) * PEOPLE + person];
        }
    }
    for (index, value) in physical.iter_mut().enumerate() {
        if index % 23 == 7 || ((index / PEOPLE) % 7 == 2 && index % 3 == 0) {
            *value = f64::NAN;
        }
    }
    let swapped = |marker: usize| marker % 4 == 1;
    let kinds: Vec<MatchKind> = (0..MARKERS)
        .map(|marker| {
            if swapped(marker) {
                MatchKind::Swap
            } else {
                MatchKind::Exact
            }
        })
        .collect();
    let keys: Vec<VariantKey> = (0..MARKERS)
        .map(|marker| {
            let chromosome = if marker < 125 { "1" } else { "2" };
            VariantKey::new(chromosome, 1_000 + (marker / 2) as u64 * 150)
        })
        .collect();

    for left_out in [None, Some(5)] {
        let kept: Vec<usize> = (0..PEOPLE)
            .filter(|person| left_out.is_none_or(|every| person % every != 1))
            .collect();
        let logical: Vec<f64> = physical
            .chunks(PEOPLE)
            .enumerate()
            .flat_map(|(marker, calls)| {
                kept.iter().map(move |&person| {
                    if swapped(marker) {
                        2.0 - calls[person]
                    } else {
                        calls[person]
                    }
                })
            })
            .collect();
        let r2 = reference_r2(&logical, kept.len());
        for window in [
            LdWindow::Sites(5),
            LdWindow::Sites(151),
            LdWindow::BasePairs(600),
        ] {
            let windows = ld_windows(&keys, window);
            let mut dosages =
                DenseBlockSource::new(&logical, kept.len(), MARKERS).expect("dense source");
            let expected = pass(&mut dosages, &windows, 1);
            assert_weights_are_those_of(&r2, &windows, &expected[0]);
            assert!(pass(&mut dosages, &windows, 8) == expected);
            // Decoded, this source would give the alleles as they are in the file, so a pass
            // that did not use its calls would end up elsewhere.
            let mut calls =
                DirectPackedSource::new(&physical, PEOPLE, MARKERS).with_match_kinds(kinds.clone());
            if left_out.is_some() {
                calls = calls.with_sample_selection(kept.clone());
            }
            for threads in [1, 3, 8] {
                assert!(pass(&mut calls, &windows, threads) == expected);
            }
        }
    }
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
        let data = data.as_flattened();
        for sites in [3, 7] {
            let windows = ld_windows(&single_chromosome_keys(4), LdWindow::Sites(sites));
            let mut source = DenseBlockSource::new(data, PEOPLE, 4).expect("dense source");
            let [weights, ..] = pass(&mut source, &windows, 1);
            assert_weights_are_those_of(&reference_r2(data, PEOPLE), &windows, &weights);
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
    let estimates = reference_r2(&calls, PEOPLE);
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
    let estimates = reference_r2(&data, PEOPLE);
    let kept = mean_weight(&estimates);
    let cut = mean_weight(&Mat::from_fn(MARKERS, MARKERS, |i, j| {
        estimates[(i, j)].max(0.0)
    }));
    assert!(kept > 0.97, "{kept}");
    assert!(cut < 0.9, "{cut}");
}

/// A window is the markers within half its width on either side, on its own chromosome,
/// and where positions start over in a file, another stretch begins. PLINK writes the
/// pseudoautosomal rows of X as 25, after all of 23, and both are X.
#[test]
fn windows_hold_the_markers_around_their_centre() {
    use LdWindow::{BasePairs, Sites};
    let near = [("1", 100), ("1", 140), ("1", 180), ("1", 220)];
    let two_chromosomes = [("1", 100), ("1", 140), ("2", 100), ("2", 140)];
    let pseudoautosomal = [
        ("23", 100),
        ("23", 200),
        ("23", 300),
        ("25", 50),
        ("25", 150),
    ];
    let starts_over = pseudoautosomal.map(|(_, position)| ("X", position));
    let cases: [(&[(&str, u64)], LdWindow, &[Range<usize>], usize); 12] = [
        (&near, BasePairs(100), &[0..2, 0..3, 1..4, 2..4], 3),
        (&near, BasePairs(79), &[0..1, 1..2, 2..3, 3..4], 1),
        (&near, Sites(1), &[0..1, 1..2, 2..3, 3..4], 1),
        (&near, Sites(3), &[0..2, 0..3, 1..4, 2..4], 3),
        (&near, Sites(4), &[0..2, 0..3, 1..4, 2..4], 3),
        (&near, Sites(51), &[0..4, 0..4, 0..4, 0..4], 51),
        (&two_chromosomes, Sites(5), &[0..2, 0..2, 2..4, 2..4], 5),
        (
            &two_chromosomes,
            BasePairs(200),
            &[0..2, 0..2, 2..4, 2..4],
            2,
        ),
        (
            &pseudoautosomal,
            Sites(3),
            &[0..2, 0..3, 1..3, 3..5, 3..5],
            3,
        ),
        (
            &pseudoautosomal,
            BasePairs(1_000),
            &[0..3, 0..3, 0..3, 3..5, 3..5],
            3,
        ),
        (&starts_over, Sites(3), &[0..2, 0..3, 1..3, 3..5, 3..5], 3),
        (
            &starts_over,
            BasePairs(1_000),
            &[0..3, 0..3, 0..3, 3..5, 3..5],
            3,
        ),
    ];
    for (places, window, ranges, size) in cases {
        let key = |&(chromosome, position): &(&str, u64)| VariantKey::new(chromosome, position);
        let keys: Vec<VariantKey> = places.iter().map(key).collect();
        let what = format!("{window:?} over {places:?}");
        let windows = ld_windows(&keys, window);
        assert_eq!(
            (&windows.ranges[..], windows.size),
            (ranges, size),
            "{what}"
        );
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
fn ld_weights_without_a_place_for_every_variant_are_refused() {
    let options = FitOptions {
        ld: Some(LdConfig::default()),
        ..FitOptions::default()
    };
    // An unknown variant count, 0, must not turn the weighting off.
    for n_variants in [4, 0] {
        let refusal = options.ld_windows(n_variants).expect_err("no keys");
        assert!(refusal.to_string().contains("chromosome keys"));
    }
}

/// Windows cut before a filter dropped variants name other markers than those that are
/// streamed, with no index out of bounds and no weight out of range to show for it.
#[test]
fn ld_windows_of_another_variant_list_are_refused() {
    const PEOPLE: usize = 5;
    for (streamed, keyed) in [(7, 9), (9, 7), (8, 8)] {
        let data = synthetic_genotypes(PEOPLE, streamed);
        let mut source = DenseBlockSource::new(&data, PEOPLE, streamed).expect("dense source");
        let windows = ld_windows(&single_chromosome_keys(keyed), LdWindow::Sites(3));
        let result = statistics_and_ld_weights(&mut source, 4, &windows, Progress::Silent);
        match result {
            Ok(_) => assert_eq!(streamed, keyed),
            Err(error) => {
                assert_ne!(streamed, keyed);
                assert!(error.to_string().contains("different variant list"));
            }
        }
    }
}
