use super::*;
use crate::map::fit::ld::tests::reference_r2;

/// Markers with every call, with a few and with most of them missing, and dosages, each
/// paired with each. 131 samples leave a partial last word.
#[test]
fn r2_is_that_of_the_definition_however_a_pair_is_counted() {
    const N_SAMPLES: usize = 131;
    let column = |seed: usize, missing_every: Option<usize>, step: f64| {
        (0..N_SAMPLES).map(move |sample| {
            if missing_every.is_some_and(|every| (sample * 7 + seed) % every == 0) {
                f64::NAN
            } else {
                ((sample * (seed + 3) + seed * seed + sample / 5) % 3) as f64 * step
            }
        })
    };
    let data: Vec<f64> = [
        (1, None, 1.0),
        (2, None, 1.0),
        (3, Some(11), 1.0),
        (4, Some(5), 1.0),
        (5, Some(2), 1.0),
        (6, None, 0.7),
        (7, Some(3), 0.9),
    ]
    .into_iter()
    .flat_map(|(seed, missing_every, step)| column(seed, missing_every, step))
    .collect();
    let markers: Vec<Marker> = data.chunks(N_SAMPLES).map(Marker::from_dosages).collect();
    let expected = reference_r2(&data, N_SAMPLES);
    for (a, i) in markers.iter().enumerate() {
        for (b, j) in markers.iter().enumerate() {
            let off = (i.r2(j, N_SAMPLES) - expected[(a, b)]).abs();
            assert!(off < 1.0e-12, "markers {a} and {b}: {off:e} off");
        }
    }
}

/// A marker with one genotype, or with a dosage whose mean is rounded, is linked to
/// none, and neither is anything in two people.
#[test]
fn a_marker_without_variation_is_linked_to_none() {
    let varied = Marker::from_dosages(&[0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0]);
    for constant in [0.0, 1.0, 2.0, 0.1, 1.7] {
        let constant = Marker::from_dosages(&[constant; 7]);
        assert_eq!(constant.r2(&varied, 7), 0.0);
    }
    let pair = Marker::from_dosages(&[0.0, 1.0]);
    assert_eq!(pair.r2(&pair, 2), 0.0);
}
