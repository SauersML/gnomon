use super::*;
use crate::map::testing::invariant_fit;

/// Statistics do not depend on how the stream was cut into blocks.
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
    let parts = |block: usize| {
        let mut statistics = VariantStatistics::default();
        for calls in data.chunks(block * N_SAMPLES) {
            statistics.push_calls(calls, N_SAMPLES);
        }
        let HweScaler {
            frequencies,
            scales,
        } = statistics.scaler;
        (frequencies, scales, statistics.standardized_sums_sq)
    };
    let whole = parts(N_VARIANTS);
    assert_eq!(whole.0.len(), N_VARIANTS);
    for block in [1, 3, 40] {
        assert_eq!(parts(block), whole);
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
    statistics.push_calls(&data, n_samples);
    let VariantStatistics {
        scaler,
        standardized_sums_sq,
    } = statistics;

    scaler.standardize(&mut data, n_samples, 0, None);
    let direct: Vec<f64> = data
        .chunks(n_samples)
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

/// `(g − 2p)/scale` times the weight, for a block that starts at the second variant.
#[test]
fn calls_are_centred_scaled_and_weighted_by_their_own_variant() {
    let scaler = HweScaler {
        frequencies: vec![0.9, 0.5, 0.25],
        scales: vec![9.0, 0.5, 2.0],
    };
    let weights = [7.0, 0.5, 4.0];
    for (weights, expected) in [
        (None, [-2.0, 0.0, 0.0, 0.75, -0.25, 0.5]),
        (Some(&weights[..]), [-1.0, 0.0, 0.0, 3.0, -1.0, 2.0]),
    ] {
        let mut calls = [0.0, 1.0, f64::NAN, 2.0, 0.0, 1.5];
        scaler.standardize(&mut calls, 3, 1, weights);
        assert_eq!(calls, expected);
    }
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
