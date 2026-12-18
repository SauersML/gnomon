use super::*;
use crate::map::testing::invariant_fit;
use faer::prelude::ReborrowMut;
use std::sync::Arc;

/// Statistics do not depend on how the stream was cut into blocks or on
/// whether a block's columns were taken by several threads.
#[test]
fn variant_statistics_do_not_depend_on_the_blocks() {
    const N_SAMPLES: usize = 5;
    const N_VARIANTS: usize = 70;
    let data: Vec<f64> = (0..N_SAMPLES * N_VARIANTS)
        .map(|index| match index * 7 % 13 {
            12 => f64::NAN,
            value => value as f64 / 6.0,
        })
        .collect();
    let parts = |block: usize, par: Par| {
        let mut statistics = VariantStatistics::default();
        for columns in data.chunks(block * N_SAMPLES) {
            let width = columns.len() / N_SAMPLES;
            statistics.push_block(
                MatRef::from_column_major_slice(columns, N_SAMPLES, width),
                par,
            );
        }
        let HweScaler {
            frequencies,
            scales,
        } = statistics.scaler;
        (frequencies, scales, statistics.standardized_sums_sq)
    };
    let whole = parts(N_VARIANTS, Par::Seq);
    assert_eq!(whole.0.len(), N_VARIANTS);
    for block in [1, 3, 40] {
        assert_eq!(parts(block, Par::rayon(4)), whole);
    }
}

#[test]
fn variant_statistics_reuse_standardized_column_norms() {
    let n_samples = 7;
    let n_variants = 4;
    let mut data = vec![
        0.0,
        1.0,
        2.0,
        f64::NAN,
        1.0,
        0.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        0.125,
        0.5,
        1.25,
        1.875,
        f64::NAN,
        0.75,
        1.5,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ];
    let mut statistics = VariantStatistics::default();
    let block = MatRef::from_column_major_slice(&data, n_samples, n_variants);
    statistics.push_block(block, Par::Seq);
    let VariantStatistics {
        scaler,
        standardized_sums_sq,
    } = statistics;

    let mut standardized = MatMut::from_column_major_slice_mut(&mut data, n_samples, n_variants);
    scaler.standardize_block(standardized.rb_mut(), 0..n_variants, Par::Seq);
    let direct: Vec<f64> = standardized
        .as_ref()
        .col_iter()
        .map(|column| column.iter().map(|value| value * value).sum())
        .collect();

    for (variant, (&reused, &expected)) in
        standardized_sums_sq.iter().zip(direct.iter()).enumerate()
    {
        let tolerance = 1.0e-12 * expected.abs().max(1.0);
        assert!(
            (reused - expected).abs() <= tolerance,
            "variant {variant}: reused {reused}, direct {expected}"
        );
    }

    let weights = [0.5, 2.0, 1.25, 3.0];
    let reused = weighted_standardized_frobenius_sq(&standardized_sums_sq, Some(&weights));
    let expected: f64 = direct
        .iter()
        .zip(weights.iter())
        .map(|(&sum_sq, &weight)| sum_sq * weight * weight)
        .sum();
    assert!((reused - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn ld_weights_are_applied_during_standardization() {
    use std::sync::Arc;

    let scaler = HweScaler {
        frequencies: vec![0.0, 0.0],
        scales: vec![1.0, 1.0],
    };
    let weights = Arc::from(vec![0.5, 2.0].into_boxed_slice());

    let mut block_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    {
        let mut block = MatMut::from_column_major_slice_mut(&mut block_data, 4, 2);
        scaler.standardize_block(
            block.as_mut(),
            0..2,
            Par::rayon(rayon::current_num_threads()),
        );
        apply_ld_weights(block.as_mut(), 0..2, &weights);
    }

    let expected = vec![0.5, 1.0, 1.5, 2.0, 10.0, 12.0, 14.0, 16.0];
    assert_eq!(block_data, expected);
}

#[test]
fn ld_weights_are_ignored_when_absent() {
    let scaler = HweScaler {
        frequencies: vec![0.0, 0.0],
        scales: vec![1.0, 1.0],
    };

    let mut block_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    {
        let mut block = MatMut::from_column_major_slice_mut(&mut block_data, 4, 2);
        scaler.standardize_block(
            block.as_mut(),
            0..2,
            Par::rayon(rayon::current_num_threads()),
        );
        // No LD weights applied
    }

    let expected = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(block_data, expected);
}

#[test]
fn portable_model_json_does_not_duplicate_training_coordinates() {
    let model = invariant_fit();
    let value = serde_json::to_value(&model).expect("serialize fitted model");
    assert!(value.get("sample_basis").is_none());
    assert!(value.get("sample_scores").is_none());

    let loaded: HwePcaModel = serde_json::from_value(value.clone()).expect("load portable model");
    assert_eq!(loaded.sample_basis().nrows(), 0);
    assert_eq!(loaded.sample_scores().nrows(), 0);
    assert_eq!(loaded.sample_basis().ncols(), model.components());
    assert_eq!(loaded.sample_scores().ncols(), model.components());
    assert_eq!(loaded.explained_variance(), model.explained_variance());
    assert_eq!(
        loaded.variant_loadings().nrows(),
        model.variant_loadings().nrows()
    );
    assert_eq!(
        loaded.variant_loadings().ncols(),
        model.variant_loadings().ncols()
    );

    let mut stale = value;
    stale.as_object_mut().expect("model object").insert(
        "sample_scores".into(),
        serde_json::json!({"nrows": 1, "ncols": 1, "data": [0.0]}),
    );
    assert!(
        serde_json::from_value::<HwePcaModel>(stale).is_err(),
        "the obsolete cohort-matrix schema must fail rather than silently load"
    );
}

#[test]
fn model_json_rejects_inconsistent_dimensions_and_invalid_scalers() {
    let model = serde_json::to_value(invariant_fit()).unwrap();
    for (pointer, replacement) in [
        ("/n_variants", serde_json::json!(1)),
        ("/scaler/frequencies", serde_json::json!([])),
        ("/scaler/scales", serde_json::json!([])),
        ("/scaler/frequencies/0", serde_json::json!(1.1)),
        ("/scaler/scales/0", serde_json::json!(-1.0)),
        ("/eigenvalues", serde_json::json!([])),
        ("/singular_values", serde_json::json!([])),
        ("/component_weighted_norms_sq", serde_json::json!([])),
        ("/component_weighted_norms_sq/0", serde_json::json!(-1.0)),
        ("/variant_keys", serde_json::json!([])),
        ("/loadings/nrows", serde_json::json!(usize::MAX)),
        ("/loadings/ncols", serde_json::json!(usize::MAX)),
        ("/loadings/data", serde_json::json!([])),
        ("/total_variance", serde_json::json!(-1.0)),
        (
            "/ld",
            serde_json::json!({"weights": [], "window": 1, "bp_window": null, "ridge": 0.01}),
        ),
    ] {
        let mut malformed = model.clone();
        *malformed.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            serde_json::from_value::<HwePcaModel>(malformed).is_err(),
            "invalid model field {pointer} must return a deserialization error"
        );
    }
    assert!(
        MatrixData {
            nrows: usize::MAX,
            ncols: 2,
            data: Vec::new(),
        }
        .into_mat()
        .is_err()
    );
}
