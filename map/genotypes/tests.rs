use super::*;
use crate::map::store::pack_calls;
use crate::map::testing::{drain_source, silent, synthetic_genotypes};

#[test]
fn packed_hard_call_counts_match_decoded_values_for_every_tail() {
    let pattern = [0.0, 1.0, 2.0, f64::NAN, 2.0, 0.0, f64::NAN, 1.0, 2.0];
    let values: Vec<f64> = pattern.into_iter().cycle().take(70).collect();

    // Calls come 4 to a byte and 32 to a word.
    for n_samples in (0..=9usize).chain([31, 32, 33, 63, 64, 65, 70]) {
        let mut packed = vec![0u8; n_samples.div_ceil(4)];
        assert!(pack_calls(&mut packed, &values[..n_samples]));
        let view = HardCallPacked::new(&packed, packed.len(), 1);
        assert_eq!(
            view.sample_missing_counts(n_samples, &silent()),
            Some(
                values[..n_samples]
                    .iter()
                    .map(|value| usize::from(value.is_nan()))
                    .collect()
            )
        );

        for swap in [false, true] {
            let expected: Vec<f64> = values[..n_samples]
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .map(|value| if swap { 2.0 - value } else { value })
                .collect();
            let expected_sum = expected.iter().sum::<f64>();
            let expected_sum_sq = expected.iter().map(|value| value * value).sum::<f64>();
            assert_eq!(
                packed_variant_moments(&packed, None, n_samples, swap),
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
            let masks = build_sample_byte_masks(packed.len(), &selection).unwrap();
            assert_eq!(
                packed_variant_moments(&packed, Some(&masks), selection.len(), swap),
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

    let selected = packed.with_sample_selection(&[0, 3, 5]);
    assert_eq!(
        selected.sample_missing_counts(3, &silent()),
        Some(vec![2, 2, 1])
    );
}

#[test]
fn sample_subset_source_gathers_requested_rows() {
    // 4 samples × 3 variants, column-major per variant.
    let data: Vec<f64> = vec![
        10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0,
    ];
    let inner = DenseBlockSource::new(&data, 4, 3).expect("dense source");
    let mut source = SampleSubsetSource::new(inner, vec![1, 3]).expect("subset source");

    assert_eq!(source.n_samples(), 2);
    assert_eq!(
        source.block_storage_samples(),
        4,
        "block planning must budget for physical decode rows before the gather"
    );
    assert_eq!(source.n_variants(), 3);

    // Block width 2 so the gather runs across more than one block.
    let gathered = drain_source(&mut source, 2);
    assert_eq!(
        gathered,
        vec![11.0, 13.0, 21.0, 23.0, 31.0, 33.0],
        "subset must keep the requested rows, in dataset order, per variant"
    );

    source.reset().expect("reset");
    assert_eq!(drain_source(&mut source, 3), gathered, "reset must rewind");
}

#[test]
fn sample_subset_passthrough_is_the_identity() {
    let data = synthetic_genotypes(5, 7);
    let inner = DenseBlockSource::new(&data, 5, 7).expect("dense source");
    let mut source = SampleSubsetSource::passthrough(inner);

    assert_eq!(source.n_samples(), 5);
    assert_eq!(drain_source(&mut source, 4), data);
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

#[test]
fn sample_subset_rejects_malformed_index_sets() {
    let data = synthetic_genotypes(4, 2);
    let make = || DenseBlockSource::new(&data, 4, 2).expect("dense source");

    assert!(
        SampleSubsetSource::new(make(), Vec::new()).is_err(),
        "an empty subset leaves nothing to fit"
    );
    assert!(
        SampleSubsetSource::new(make(), vec![2, 1]).is_err(),
        "out-of-order indices would scramble the sample order"
    );
    assert!(
        SampleSubsetSource::new(make(), vec![1, 1]).is_err(),
        "a duplicated row would be counted twice in every statistic"
    );
    assert!(
        SampleSubsetSource::new(make(), vec![0, 4]).is_err(),
        "an index past the last sample must not read out of bounds"
    );
}
