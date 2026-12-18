use super::*;
use crate::map::store::pack_calls;
use crate::map::testing::{drain_source, silent};

#[test]
fn packed_hard_call_counts_match_decoded_values_for_every_tail() {
    let pattern = [0.0, 1.0, 2.0, f64::NAN, 2.0, 0.0, f64::NAN, 1.0, 2.0];
    let values: Vec<f64> = pattern.into_iter().cycle().take(70).collect();

    // Calls come 4 to a byte and 32 to a word.
    for n_samples in (0..=9usize).chain([31, 32, 33, 63, 64, 65, 70]) {
        let mut packed = vec![0u8; n_samples.div_ceil(4)];
        assert!(pack_calls(&mut packed, &values[..n_samples]));
        let everyone = HardCallPacked::new(&packed, packed.len(), 1);
        assert_eq!(
            everyone.sample_missing_counts(n_samples, &silent()),
            Some(
                values[..n_samples]
                    .iter()
                    .map(|value| usize::from(value.is_nan()))
                    .collect()
            )
        );

        for swap in [false, true] {
            let kinds = [if swap { MatchKind::Swap } else { MatchKind::Exact }];
            let view = || HardCallPacked::new(&packed, packed.len(), 1).of_variants(None, Some(&kinds));
            let expected: Vec<f64> = values[..n_samples]
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .map(|value| if swap { 2.0 - value } else { value })
                .collect();
            let expected_sum = expected.iter().sum::<f64>();
            let expected_sum_sq = expected.iter().map(|value| value * value).sum::<f64>();
            assert_eq!(
                view().moments(0, n_samples),
                Some((expected_sum, expected_sum_sq, expected.len()))
            );

            let selection: Vec<usize> = (0..n_samples).filter(|sample| sample % 3 != 1).collect();
            let selected: Vec<f64> = selection
                .iter()
                .map(|&sample| values[sample])
                .filter(|value| value.is_finite())
                .map(|value| if swap { 2.0 - value } else { value })
                .collect();
            let selected_sum = selected.iter().sum::<f64>();
            let selected_sum_sq = selected.iter().map(|value| value * value).sum::<f64>();
            let people = ChosenPeople::new(selection, packed.len());
            assert_eq!(
                view().of_people(Some(&people)).moments(0, n_samples),
                Some((selected_sum, selected_sum_sq, selected.len()))
            );
        }
    }
}

#[test]
fn packed_sample_missing_counts_match_selected_logical_rows() {
    const SAMPLES: usize = 7;
    const VARIANTS: usize = 4;
    let data = vec![
        f64::NAN,
        0.0,
        1.0,
        2.0,
        f64::NAN,
        0.0,
        2.0,
        0.0,
        f64::NAN,
        1.0,
        f64::NAN,
        2.0,
        0.0,
        2.0,
        0.0,
        1.0,
        2.0,
        0.0,
        1.0,
        2.0,
        0.0,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ];
    let bytes_per_variant = SAMPLES.div_ceil(4);
    let mut bytes = vec![0u8; bytes_per_variant * VARIANTS];
    for variant in 0..VARIANTS {
        let source = &data[variant * SAMPLES..(variant + 1) * SAMPLES];
        let packed = &mut bytes[variant * bytes_per_variant..(variant + 1) * bytes_per_variant];
        assert!(pack_calls(packed, source));
    }

    let packed = HardCallPacked::new(&bytes, bytes_per_variant, VARIANTS);
    assert_eq!(
        packed.sample_missing_counts(SAMPLES, &silent()),
        Some(vec![2, 2, 1, 2, 2, 1, 1]),
        "the padded tail lane must not become a sample"
    );

    let people = ChosenPeople::new(vec![0, 3, 5], bytes_per_variant);
    let selected = packed.of_people(Some(&people));
    assert_eq!(
        selected.sample_missing_counts(3, &silent()),
        Some(vec![2, 2, 1])
    );
}

#[test]
fn streaming_variant_filter_retains_its_post_filter_hint_across_resets() {
    let data = vec![
        0.0,
        0.0,
        0.0,
        0.0, // MAF 0.0: drop
        0.0,
        1.0,
        1.0,
        2.0, // MAF 0.5: retain
        0.0,
        1.0,
        f64::NAN,
        f64::NAN, // MAF 0.25 but 50% missing: drop
        0.0,
        0.0,
        0.0,
        1.0, // MAF 0.125: drop
    ];
    let inner = DenseBlockSource::new(&data, 4, 4).expect("dense source");
    let mut source =
        StreamingVariantFilterSource::new(inner, Some(0.2), Some(0.25)).expect("variant filter");

    let retained = drain_source(&mut source, 2);
    assert_eq!(retained, vec![0.0, 1.0, 1.0, 2.0]);
    assert_eq!(source.n_variants(), 1);

    source.reset().expect("reset");
    assert_eq!(
        source.n_variants(),
        1,
        "the solver must size LD to post-QC markers"
    );
    assert_eq!(drain_source(&mut source, 2), retained);
    assert_eq!(source.retained_indices(), &[1]);
}

#[test]
fn call_rate_threshold_is_inclusive() {
    let values = [0.0, 1.0, f64::NAN, f64::NAN];
    assert!(variant_passes_qc(&values, Some(0.2), Some(0.5)));
    assert!(!variant_passes_qc(&values, Some(0.2), Some(0.499)));
}
