//! Thin training adapter over gam.
//!
//! `train_model` fits the Bernoulli marginal-slope model (probit base link,
//! score warp and link deviation on) for a binary phenotype through gam's
//! formula route, and the Gaussian location-scale model for a continuous one
//! through a direct request. For a survival table it fits the survival
//! marginal-slope model of the target event, and of the competing event where
//! the training rows hold one, through the formula route. In both
//! marginal-slope fits the marginal index is anchored on the law declared by
//! `ModelConfig::latent_law`, by default the weighted empirical law of the
//! training rows' scores, pooled for a binary phenotype and given the context
//! for a survival table. gam assembles every saved payload, so prediction
//! replays what the fit consumed.

use crate::calibrate::construction::{
    AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN, COMPETING_EVENT_COLUMN, EVENT_COLUMN, PHENOTYPE_COLUMN,
    SCORE_COLUMN, WEIGHT_COLUMN, context_formula, covariate_terms, gaussian_rhs, gaussian_termspec,
    slope_formula,
};
use crate::calibrate::model::{
    CompetingFit, LatentLaw, MODEL_BUNDLE_VERSION, ModelConfig, ModelFamily, TrainedModel,
    check_fit,
};
use crate::calibrate::runtime::on_gam_pool;
use crate::calibrate::table::{TrainingTable, column};

use gam::data::{DataSchema, EncodedDataset};
use gam::families::custom_family::BlockwiseFitOptions;
use gam::families::gamlss::{GaussianLocationScaleFitResult, GaussianLocationScaleTermSpec};
use gam::inference::model::{FittedModelPayload, MODEL_PAYLOAD_VERSION};
use gam::inference::model_payload_builders::{
    LocationScaleInputs, LocationScaleResponse, SavedModelSourceMetadata,
    assemble_location_scale_payload, fit_formula_to_payload,
};
use gam::model_types::EstimationError as GamEstimationError;
use gam::solver::fit_orchestration::{
    FitConfig, FitFailure, FitRequest, FitResult, GaussianLocationScaleFitRequest, WorkflowError,
    fit_model,
};
use gam::terms::smooth::{SpatialLengthScaleOptimizationOptions, freeze_term_collection_from_design};
use gam::types::LinkFunction;

use ndarray::{Array1, s};

/// Errors surfaced by the training adapter.
#[derive(Debug)]
pub enum EstimationError {
    /// gam refused or failed the fit; the message starts with gam's category and name for it.
    Fit(WorkflowError),
    /// A gam call outside a fit whose interface reports only text.
    Gam(String),
    Domain(String),
}

impl From<WorkflowError> for EstimationError {
    fn from(error: WorkflowError) -> Self {
        Self::Fit(error)
    }
}

impl From<GamEstimationError> for EstimationError {
    fn from(error: GamEstimationError) -> Self {
        Self::from(WorkflowError::from(FitFailure::from(error)))
    }
}

impl std::fmt::Display for EstimationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fit(error) => write!(
                f,
                "gam error [{}, {}]: {error}",
                error.failure_category(),
                error.variant_name()
            ),
            Self::Gam(s) => write!(f, "gam error: {s}"),
            Self::Domain(s) => write!(f, "domain error: {s}"),
        }
    }
}

impl std::error::Error for EstimationError {}

impl From<String> for EstimationError {
    fn from(s: String) -> Self {
        Self::Gam(s)
    }
}

fn validate_smooth_configs(config: &ModelConfig) -> Result<(), EstimationError> {
    if config.pgs_basis_config.num_centers < 4 {
        return Err(EstimationError::Domain(
            "the score's Duchon smooth requires at least 4 centers".into(),
        ));
    }
    config.pcs.validate().map_err(EstimationError::Domain)
}

/// How many of a training table's leading columns are predictors: the score, sex, the PCs and the
/// covariates.
fn predictor_count(config: &ModelConfig) -> usize {
    2 + config.pcs.num_pcs + config.covariates.len()
}

/// gam records every table column as a training feature. The saved schema
/// keeps only the leading predictor columns, so prediction needs no outcome,
/// weight or time columns beyond the ones the survival predictor names.
fn record_training_metadata(
    payload: &mut FittedModelPayload,
    dataset: &EncodedDataset,
    num_predictors: usize,
) {
    let ranges = dataset
        .values
        .slice(s![.., ..num_predictors])
        .columns()
        .into_iter()
        .map(|column| {
            column
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &value| {
                    (low.min(value), high.max(value))
                })
        })
        .collect();
    payload.data_schema = Some(DataSchema {
        columns: dataset.schema.columns[..num_predictors].to_vec(),
    });
    payload.set_training_feature_metadata(dataset.headers[..num_predictors].to_vec(), ranges);
}

/// The marginal-slope routes' formula configuration: gam's defaults with the
/// weight column named. gam derives every solver stop from its own certificates.
fn base_fit_config() -> FitConfig {
    FitConfig {
        weight_column: Some(WEIGHT_COLUMN.to_string()),
        ..FitConfig::default()
    }
}

fn fit_payload(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: FitConfig,
    num_predictors: usize,
) -> Result<FittedModelPayload, EstimationError> {
    let fit_config = fit_config.resolve().map_err(EstimationError::Domain)?;
    let mut payload =
        fit_formula_to_payload(formula, dataset, &fit_config).map_err(EstimationError::from)?;
    record_training_metadata(&mut payload, dataset, num_predictors);
    check_fit(&payload).map_err(EstimationError::Gam)?;
    Ok(payload)
}

/// Fits the model `config` describes to `table`, which must have been read for it.
pub fn train_model(
    table: &TrainingTable,
    config: &ModelConfig,
) -> Result<TrainedModel, EstimationError> {
    validate_smooth_configs(config)?;
    if (config.pcs.num_pcs, &config.covariates) != (table.num_pcs, &table.covariates) {
        return Err(EstimationError::Domain(
            "the configuration names other PCs or covariates than the training table".into(),
        ));
    }
    on_gam_pool(|| {
        let (saved, competing) = match (&config.model_family, &table.family) {
            (ModelFamily::Gam(LinkFunction::Probit), ModelFamily::Gam(LinkFunction::Probit)) => {
                (fit_binary(&table.data, config)?, CompetingFit::None)
            }
            (ModelFamily::Gam(LinkFunction::Identity), ModelFamily::Gam(_)) => {
                let result = fit_gaussian_location_scale(&table.data, config)?;
                let saved = assemble_gaussian_location_scale(result, config, &table.data)?;
                (saved, CompetingFit::None)
            }
            (ModelFamily::Survival, ModelFamily::Survival) => fit_survival(&table.data, config)?,
            (asked, given) => {
                return Err(EstimationError::Domain(format!(
                    "calibrate does not fit {asked:?} to a table of {given:?} outcomes"
                )));
            }
        };
        Ok(TrainedModel {
            format_version: MODEL_BUNDLE_VERSION,
            gam_payload_version: MODEL_PAYLOAD_VERSION,
            config: config.clone(),
            saved,
            competing,
            followed_ages: matches!(table.family, ModelFamily::Survival)
                .then(|| followed_ages(&table.data)),
        })
    })
}

/// The covariates' terms, by the kinds the training table found.
fn terms_of(data: &EncodedDataset, config: &ModelConfig) -> Vec<String> {
    covariate_terms(&data.schema.columns[2 + config.pcs.num_pcs..predictor_count(config)])
}

/// The probit marginal-slope fit, with the score warp and the link deviation (`linkwiggle()` in the
/// slope and marginal formulas; calibrate/README.md, Binary path): without them the score enters only
/// through `b(x)·z`. The base link is gam's marginal-slope default, probit.
fn fit_binary(
    data: &EncodedDataset,
    config: &ModelConfig,
) -> Result<FittedModelPayload, EstimationError> {
    let terms = terms_of(data, config);
    let fit_config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some(SCORE_COLUMN.to_string()),
        latent_measure: Some(config.latent_measure().to_string()),
        slope_formula: Some(format!("{} + linkwiggle()", slope_formula(&config.pcs, &terms))),
        ..base_fit_config()
    };
    let context = context_formula(&config.pcs, &terms);
    let formula = format!("{PHENOTYPE_COLUMN} ~ {context} + linkwiggle()");
    fit_payload(formula, data, fit_config, predictor_count(config))
}

/// Identity link: the Gaussian location-scale fit. The mean and the log scale
/// share the score / sex / PC terms. There is no link wiggle: with one, gam refuses
/// even tables that need none. The saved payload is gam's own location-scale
/// assembly, and it records the response scale the fit standardized by.
fn fit_gaussian_location_scale(
    data: &EncodedDataset,
    config: &ModelConfig,
) -> Result<GaussianLocationScaleFitResult, EstimationError> {
    let rhs = gaussian_rhs(&config.pgs_basis_config, &config.pcs, &terms_of(data, config));
    let terms = gaussian_termspec(&rhs, data).map_err(EstimationError::from)?;
    let n = data.values.nrows();
    let request = GaussianLocationScaleFitRequest {
        data: data.values.view(),
        spec: GaussianLocationScaleTermSpec {
            y: column(data, PHENOTYPE_COLUMN).to_owned(),
            weights: column(data, WEIGHT_COLUMN).to_owned(),
            meanspec: terms.clone(),
            log_sigmaspec: terms,
            mean_offset: Array1::zeros(n),
            log_sigma_offset: Array1::zeros(n),
        },
        wiggle: None,
        options: BlockwiseFitOptions::default(),
        // No term has a length scale, so gam's kappa search has nothing to search.
        kappa_options: SpatialLengthScaleOptimizationOptions::default(),
    };
    match fit_model(FitRequest::GaussianLocationScale(request)).map_err(EstimationError::from)? {
        FitResult::GaussianLocationScale(result) => Ok(result),
        _ => Err(EstimationError::Gam(
            "a Gaussian location-scale request returned a different fit".into(),
        )),
    }
}

fn assemble_gaussian_location_scale(
    result: GaussianLocationScaleFitResult,
    config: &ModelConfig,
    data: &EncodedDataset,
) -> Result<FittedModelPayload, EstimationError> {
    let block = result.fit;
    let resolved_termspec =
        freeze_term_collection_from_design(&block.meanspec_resolved, &block.mean_design)?;
    let resolved_termspec_noise =
        freeze_term_collection_from_design(&block.noisespec_resolved, &block.noise_design)?;
    let rhs = gaussian_rhs(&config.pgs_basis_config, &config.pcs, &terms_of(data, config));
    let mut saved = assemble_location_scale_payload(
        LocationScaleInputs {
            formula: format!("{PHENOTYPE_COLUMN} ~ {rhs}"),
            data_schema: data.schema.clone(),
            noise_formula: rhs,
            resolved_termspec,
            resolved_termspec_noise,
            fit_result: block.fit,
            wiggle: None,
        },
        LocationScaleResponse::Gaussian {
            response_scale: result.response_scale,
            sigma_floor: result.sigma_floor,
            base_link: None,
        },
        SavedModelSourceMetadata {
            training_headers: data.headers.clone(),
            training_feature_ranges: Some(data.feature_ranges()),
            offset_column: None,
            noise_offset_column: None,
        },
    )
    .map_err(EstimationError::Gam)?;
    record_training_metadata(&mut saved, data, predictor_count(config));
    Ok(saved)
}

/// The lowest entry and the highest exit age of the rows with positive weight.
fn followed_ages(data: &EncodedDataset) -> [f64; 2] {
    let [entry, exit, weights] =
        [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN, WEIGHT_COLUMN].map(|name| column(data, name));
    (0..weights.len())
        .filter(|&row| weights[row] > 0.0)
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[first, last], row| {
            [first.min(entry[row]), last.max(exit[row])]
        })
}

/// The survival marginal-slope fits of the target event and, where a weighted row has one, of the
/// competing event. The likelihood of two causes factors by cause, so each is its own fit on the same
/// rows with the other's events as censoring.
fn fit_survival(
    data: &EncodedDataset,
    config: &ModelConfig,
) -> Result<(FittedModelPayload, CompetingFit), EstimationError> {
    let survival_cfg = &config.survival;
    if survival_cfg.time_wiggle.is_some() && config.latent_law == LatentLaw::Empirical {
        return Err(EstimationError::Domain(
            "a baseline time wiggle cannot be combined with the empirical latent law: gam anchors a declared law only on a rigid time baseline; drop the time wiggle or declare a standard-normal score".into(),
        ));
    }

    let time_wiggle = survival_cfg.time_wiggle.as_ref().map_or_else(String::new, |settings| {
        let options: Vec<String> = [
            settings.num_knots.map(|knots| format!("internal_knots={knots}")),
            settings.degree.map(|degree| format!("degree={degree}")),
            settings.penalty_order.map(|order| format!("penalty_order={order}")),
            settings.double_penalty.map(|double| format!("double_penalty={double}")),
        ]
        .into_iter()
        .flatten()
        .collect();
        format!(" + timewiggle({})", options.join(", "))
    });
    let terms = terms_of(data, config);
    let context = context_formula(&config.pcs, &terms);
    let mut fit_config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        slope_formula: Some(slope_formula(&config.pcs, &terms)),
        z_column: Some(SCORE_COLUMN.to_string()),
        latent_measure: Some(config.latent_measure().to_string()),
        ..base_fit_config()
    };
    // gam's I-spline time basis at its own degree and knot count unless the user
    // names them.
    if let Some(degree) = survival_cfg.baseline_degree {
        fit_config.time_degree = degree;
    }
    if let Some(knots) = survival_cfg.baseline_knots {
        fit_config.time_num_internal_knots = knots;
    }

    let fit_cause = |event: &str| {
        let formula =
            format!("Surv({AGE_ENTRY_COLUMN}, {AGE_EXIT_COLUMN}, {event}) ~ {context}{time_wiggle}");
        fit_payload(formula, data, fit_config.clone(), predictor_count(config))
    };
    let has_competing_event = column(data, COMPETING_EVENT_COLUMN)
        .iter()
        .zip(column(data, WEIGHT_COLUMN))
        .any(|(&event, &weight)| event == 1.0 && weight > 0.0);
    // One fit leaves most of a machine's cores idle, so the two events are fitted side by side on
    // gam's pool, each fanning out as it would alone. Neither sees the other's results.
    let top_level = gam::parallel::at_top_level();
    let (saved, competing) = gam::parallel::fan_out(|| {
        rayon::join(
            || gam::parallel::with_top_level(top_level, || fit_cause(EVENT_COLUMN)),
            || {
                has_competing_event.then(|| {
                    gam::parallel::with_top_level(top_level, || fit_cause(COMPETING_EVENT_COLUMN))
                })
            },
        )
    });
    // The target event's model stands on its own: without the competing one it still gives net risk,
    // and it keeps the reason why there is no absolute risk.
    let saved = saved?;
    let competing = match competing {
        None => CompetingFit::None,
        Some(Ok(payload)) => CompetingFit::Fitted(payload),
        Some(Err(error)) => CompetingFit::Refused(error.to_string()),
    };
    Ok((saved, competing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::model::{PcSmoothConfig, Prediction, SmoothConfig, SurvivalModelConfig};
    use crate::calibrate::table::tests::{Columns, cells, train_on, write_tsv};
    use crate::calibrate::table::{PredictionTable, TableError, load_prediction_table};
    use gam::families::bms::{LatentLawConsumed, LatentMeasureKind};
    use ndarray::ArrayView1;

    struct EngineTestLogger;

    impl log::Log for EngineTestLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.target().starts_with("gam") && metadata.level() <= log::Level::Warn
        }

        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                eprintln!("{} {}: {}", record.level(), record.target(), record.args());
            }
        }

        fn flush(&self) {}
    }

    fn init_engine_test_logging() {
        static LOGGER: EngineTestLogger = EngineTestLogger;
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            log::set_logger(&LOGGER).expect("initialize engine test logger");
            log::set_max_level(log::LevelFilter::Warn);
        });
    }

    /// The saved latent law must be the law of the training scores as given, which it is where their
    /// mean and spread do not move with the context.
    /// gam stores the equal-mass compression of the weighted scores, standardized
    /// to weighted mean 0 and sd 1; with unit weights and no more rows than its
    /// 65-node grid, every row is its own node, so the nodes are exactly the
    /// sorted standardized training scores, each with weight 1/n.
    fn assert_empirical_training_law(saved: &FittedModelPayload, scores: ArrayView1<'_, f64>) {
        let grid = match saved.latent_measure.as_ref().expect("saved latent measure") {
            LatentMeasureKind::GlobalEmpirical { grid } => grid,
            other => panic!("expected the declared empirical law, got {other:?}"),
        };
        let nodes: Vec<f64> = grid.nodes.iter().copied().collect();
        let weights: Vec<f64> = grid.weights.iter().copied().collect();
        let n = scores.len();
        assert!(n <= 65, "the exact-node contract needs at most 65 rows");
        let mean = scores.sum() / n as f64;
        let sd = (scores.iter().map(|score| (score - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        let mut standardized: Vec<f64> = scores.iter().map(|score| (score - mean) / sd).collect();
        standardized.sort_by(f64::total_cmp);
        assert_eq!(nodes.len(), n);
        assert_eq!(weights.len(), n);
        for (node, expected) in nodes.iter().zip(standardized.iter()) {
            assert!((node - expected).abs() < 1e-12 * (1.0 + expected.abs()), "{node} vs {expected}");
        }
        for weight in &weights {
            assert!((weight - 1.0 / n as f64).abs() < 1e-15);
        }
    }

    /// The table's rows as `model` reads them for prediction, with row numbers for identifiers.
    fn to_predict(model: &TrainedModel, columns: &Columns) -> Result<PredictionTable, TableError> {
        let mut columns = columns.clone();
        columns.push(("sample_id", cells(columns[0].1.len(), |row| format!("{row:04}"))));
        load_prediction_table(write_tsv(&columns).path().to_str().expect("a path"), model)
    }

    /// Row `row` alone.
    fn only(columns: &Columns, row: usize) -> Columns {
        columns.iter().map(|(name, cells)| (*name, vec![cells[row].clone()])).collect()
    }

    fn config_for(table: &TrainingTable) -> ModelConfig {
        ModelConfig {
            model_family: table.family.clone(),
            pgs_basis_config: SmoothConfig { num_centers: 4 },
            pcs: PcSmoothConfig::for_model(&table.family, table.num_pcs, table.rows()),
            covariates: table.covariates.clone(),
            ..Default::default()
        }
    }

    /// The model written to `path` and read back.
    fn saved_and_loaded(model: &TrainedModel, path: &std::path::Path) -> TrainedModel {
        let path = path.to_str().expect("a path");
        model.save(path).expect("save the model");
        TrainedModel::load(path).expect("load the model")
    }

    #[test]
    fn binary_train_anchors_on_the_training_score_law_and_replays_single_rows() {
        init_engine_test_logging();
        let n = 24;
        // A right-skewed score, on which the standard-normal closed form is biased.
        let score = |row: usize| ((row as f64 + 0.5) / n as f64 * 2.5).exp() - 4.0;
        let signal = |row: usize| 0.6 * score(row) + 4.5 * (row as f64 * 2.3).sin();
        let mut sorted: Vec<f64> = (0..n).map(signal).collect();
        sorted.sort_by(f64::total_cmp);
        let columns: Columns = vec![
            ("phenotype", cells(n, |row| u8::from(signal(row) > sorted[n / 2]))),
            ("score", cells(n, score)),
            ("sex", cells(n, |row| row % 2)),
        ];
        let table = train_on(&columns, false, 0, &[]).expect("a training table");
        let model = train_model(&table, &config_for(&table)).expect("train Bernoulli marginal-slope model");
        assert_eq!(model.saved.training_headers.as_ref().expect("headers"), &["score", "sex"]);
        assert_empirical_training_law(&model.saved, column(&table.data, "score"));
        let rows = to_predict(&model, &columns).expect("a prediction table");
        assert_eq!(rows.sample_ids[7], "0007");
        let predicted = model.predict(&rows).expect("predict the training rows");
        assert!(predicted.mean.iter().all(|risk| risk.is_finite() && *risk > 0.0 && *risk < 1.0));
        // The point is gam's posterior mean, so it is not Φ of the probit index η at the fitted
        // coefficients; the index comes with its posterior SD.
        assert!(predicted.se_eta.iter().all(|se| se.is_finite() && *se > 0.0));
        let directory = tempfile::tempdir().expect("model directory");
        let loaded = saved_and_loaded(&model, &directory.path().join("model.json"));
        let restored = loaded.predict(&rows).expect("predict with the loaded model").mean;
        for (before, after) in predicted.mean.iter().zip(restored.iter()) {
            assert!((before - after).abs() < 1e-10);
        }
        let one = to_predict(&loaded, &only(&columns, 17)).expect("one row");
        assert!((loaded.predict(&one).expect("predict one row").mean[0] - restored[17]).abs() < 1e-10);
    }

    /// Whether the fit standardized the score by its law given the context.
    fn anchored_on_the_law_given_the_context(model: &TrainedModel) -> bool {
        let law = model.saved.latent_law_consumed.as_ref();
        matches!(law, Some(LatentLawConsumed::ConditionalLocationScale { calibrated: true, .. }))
    }

    /// Where the score's mean differs between the sexes, a survival model is anchored on its law given
    /// sex and a binary one on the pooled law, and the saved model replays that for a single row (#2370).
    #[test]
    fn a_score_that_moves_with_the_context_is_anchored_by_the_kind_of_model() {
        init_engine_test_logging();
        let n = 64;
        let score = |row: usize| 2.0 * (row % 2) as f64 + (row as f64 * 1.9).sin();
        let signal = |row: usize| 0.5 * score(row) + 1.5 * (row as f64 * 2.3).sin();
        let mut sorted: Vec<f64> = (0..n).map(signal).collect();
        sorted.sort_by(f64::total_cmp);
        let columns: Columns = vec![
            ("phenotype", cells(n, |row| u8::from(signal(row) > sorted[n / 2]))),
            ("score", cells(n, score)),
            ("sex", cells(n, |row| row % 2)),
        ];
        let table = train_on(&columns, false, 0, &[]).expect("a training table");
        let model = train_model(&table, &config_for(&table)).expect("train Bernoulli marginal-slope model");
        assert!(!anchored_on_the_law_given_the_context(&model));
        let directory = tempfile::tempdir().expect("model directory");
        let loaded = saved_and_loaded(&model, &directory.path().join("model.json"));
        let rows = to_predict(&loaded, &columns).expect("a prediction table");
        let predicted = loaded.predict(&rows).expect("predict the training rows").mean;
        assert!(predicted.iter().all(|risk| *risk > 0.0 && *risk < 1.0), "{predicted}");
        let one = to_predict(&loaded, &only(&columns, 17)).expect("one row");
        assert!((loaded.predict(&one).expect("predict one row").mean[0] - predicted[17]).abs() < 1e-10);

        let mut columns = survival_columns(n);
        columns[4].1 = cells(n, |row| ((row * 7) % n) as f64 / 8.0 - 2.0 + 5.0 * (row % 2) as f64);
        let table = train_on(&columns, true, 0, &[]).expect("a training table");
        let model = train_model(&table, &survival_config(&table)).expect("train survival model");
        assert!(anchored_on_the_law_given_the_context(&model));
        let loaded = saved_and_loaded(&model, &directory.path().join("survival.json"));
        let rows = to_predict(&loaded, &columns).expect("a prediction table");
        let predicted = loaded.predict_survival(&rows).expect("predict the training rows").net_risk;
        let one = to_predict(&loaded, &only(&columns, 17)).expect("one row");
        let one = loaded.predict_survival(&one).expect("predict one row").net_risk[0];
        assert!((one - predicted[17]).abs() < 1e-10);
    }

    /// 48 rows with two PCs, so the joint PC smooth is fitted, saved and replayed.
    fn gaussian_columns() -> Columns {
        let n = 48;
        let score = |row: usize| (row as f64 - 24.0) / 12.0;
        let pc = |row: usize, pc: usize| ((row * (3 + 2 * pc)) as f64 * 0.37).sin();
        let phenotype = |row: usize| {
            2.0 + 0.7 * score(row) + 0.3 * (row % 2) as f64 + 0.4 * pc(row, 0) * pc(row, 1)
                + 0.2 * (row as f64 * 1.7).sin()
        };
        vec![
            ("phenotype", cells(n, phenotype)),
            ("score", cells(n, score)),
            ("sex", cells(n, |row| row % 2)),
            ("PC1", cells(n, |row| pc(row, 0))),
            ("PC2", cells(n, |row| pc(row, 1))),
        ]
    }

    #[test]
    fn gaussian_public_train_save_load_predict_preserves_schema_and_single_rows() {
        init_engine_test_logging();
        let columns = gaussian_columns();
        let table = train_on(&columns, false, 2, &[]).expect("a training table");
        let model = train_model(&table, &config_for(&table)).expect("train Gaussian model");
        assert_eq!(
            model.saved.training_headers.as_ref().expect("headers"),
            &["score", "sex", "PC1", "PC2"]
        );
        let rows = to_predict(&model, &columns).expect("a prediction table");
        let Prediction { mean: predicted, standard_deviation, .. } =
            model.predict(&rows).expect("predict the training rows");
        assert!(predicted.iter().all(|value| value.is_finite()));
        // What the terms leave over is a wave of amplitude 0.2, so of standard deviation 0.14.
        let spread = standard_deviation.expect("a continuous trait has one");
        assert!(spread.iter().all(|sd| *sd > 0.01 && *sd < 0.5), "{spread}");
        let directory = tempfile::tempdir().expect("model directory");
        let path = directory.path().join("model.json");
        let loaded = saved_and_loaded(&model, &path);
        assert_eq!(std::fs::read_dir(directory.path()).expect("artifacts").count(), 1);
        let restored = loaded.predict(&rows).expect("predict with the loaded model").mean;
        for (before, after) in predicted.iter().zip(restored.iter()) {
            assert!((before - after).abs() < 1e-10);
        }
        let one = to_predict(&loaded, &only(&columns, 17)).expect("one row");
        assert!((loaded.predict(&one).expect("predict one row").mean[0] - restored[17]).abs() < 1e-10);
        let mut invalid = loaded;
        invalid.saved.fit_result.as_mut().expect("fit coefficients").blocks[0].beta[0] = f64::NAN;
        assert!(invalid.save(path.to_str().expect("path")).is_err());
        // A rejected save must leave the previous complete artifact usable.
        TrainedModel::load(path.to_str().expect("path")).expect("preserved valid model");
    }

    /// #2394: a covariate enters by the kind it had in training, prediction asks for it by name in
    /// any column order, and a label training never saw is refused. The names are ones a formula could
    /// misread: a dot, and `te`, which is also a kind of smooth.
    #[test]
    fn covariates_are_fitted_saved_and_required_at_prediction() {
        init_engine_test_logging();
        let n = 96;
        let age = |row: usize| 40.0 + ((row * 37) % n) as f64 / 3.0;
        let site = |row: usize| ["north", "south", "east"][(row / 2) % 3];
        let score = |row: usize| ((row * 7) % n) as f64 / 24.0 - 2.0;
        let phenotype = |row: usize| {
            0.5 * score(row) + (age(row) / 6.0).sin() + f64::from(u8::from(site(row) == "south"))
                + 0.1 * (row as f64 * 1.7).sin()
        };
        let mut columns: Columns = vec![
            ("phenotype", cells(n, phenotype)),
            ("score", cells(n, score)),
            ("sex", cells(n, |row| row % 2)),
            ("te", cells(n, site)),
            ("age.start", cells(n, age)),
        ];
        let table = train_on(&columns, false, 0, &["age.start", "te"]).expect("a training table");
        let model = train_model(&table, &config_for(&table)).expect("train with covariates");
        assert_eq!(
            model.saved.training_headers.as_ref().expect("headers"),
            &["score", "sex", "age.start", "te"]
        );
        let directory = tempfile::tempdir().expect("model directory");
        let model = saved_and_loaded(&model, &directory.path().join("model.json"));
        columns.reverse();
        // Prediction reads no weights, so a body weight is no misspelt one.
        columns.push(("weight", cells(n, |row| 60 + row)));
        let rows = to_predict(&model, &columns).expect("a prediction table");
        let predicted = model.predict(&rows).expect("predict the training rows").mean;
        let truth = column(&table.data, "phenotype");
        let mean = truth.sum() / n as f64;
        let squares = |fitted: &dyn Fn(usize) -> f64| -> f64 {
            (0..n).map(|row| (truth[row] - fitted(row)).powi(2)).sum()
        };
        let unexplained = squares(&|row| predicted[row]) / squares(&|_| mean);
        assert!(unexplained < 0.1, "the covariates leave {unexplained} of the variance");

        let without: Columns = columns.iter().filter(|column| column.0 != "age.start").cloned().collect();
        let error = to_predict(&model, &without).expect_err("no age").to_string();
        assert!(error.contains("age.start"), "{error}");
        let mut twice = columns.clone();
        twice.push(("sample_id", cells(n, |row| n - row)));
        let error = to_predict(&model, &twice).expect_err("two identifiers").to_string();
        assert!(error.contains("one column 'sample_id'"), "{error}");
        let mut moved = columns;
        moved[1].1[5] = "west".to_string();
        assert_eq!(moved[1].0, "te");
        let error = to_predict(&model, &moved).expect_err("a new site").to_string();
        assert!(error.contains("west") && error.contains("'te'"), "{error}");
    }

    fn survival_columns(n: usize) -> Columns {
        vec![
            ("age_entry", cells(n, |row| 20 + row % 5)),
            ("age_exit", cells(n, |row| 40 + row % 13)),
            ("event_target", cells(n, |row| u8::from(row % 3 != 0))),
            // Every row the target event spares has the competing one.
            ("event_competing", cells(n, |row| u8::from(row % 3 == 0))),
            ("score", cells(n, |row| ((row * 7) % n) as f64 / 8.0 - 2.0)),
            ("sex", cells(n, |row| row % 2)),
        ]
    }

    fn survival_config(table: &TrainingTable) -> ModelConfig {
        let survival = SurvivalModelConfig {
            baseline_knots: Some(4),
            baseline_degree: Some(3),
            time_wiggle: None,
        };
        ModelConfig { survival, ..config_for(table) }
    }

    #[test]
    fn the_training_ages_are_those_of_weighted_rows() {
        let mut columns = survival_columns(32);
        let table = train_on(&columns, true, 0, &[]).expect("a training table");
        assert_eq!(followed_ages(&table.data), [20.0, 52.0]);
        columns.push(("weights", cells(32, |row| u8::from(row % 5 != 0 && row % 13 != 12))));
        let table = train_on(&columns, true, 0, &[]).expect("a weighted training table");
        assert_eq!(followed_ages(&table.data), [21.0, 51.0]);
    }

    #[test]
    fn a_configuration_the_table_or_gam_cannot_serve_is_refused_before_fitting() {
        use crate::calibrate::model::SurvivalTimeWiggleConfig;
        let table = train_on(&survival_columns(32), true, 0, &[]).expect("a training table");
        let refusal = |config: &ModelConfig| match train_model(&table, config) {
            Err(EstimationError::Domain(reason)) => reason,
            Err(error) => panic!("{error}"),
            Ok(_) => panic!("the configuration was fitted"),
        };
        let mut config = survival_config(&table);
        config.survival.time_wiggle = Some(SurvivalTimeWiggleConfig {
            num_knots: Some(4),
            degree: Some(3),
            penalty_order: Some(2),
            double_penalty: Some(true),
        });
        assert!(refusal(&config).contains("time wiggle"));
        let binary = ModelFamily::Gam(LinkFunction::Probit);
        let other_family = ModelConfig { model_family: binary, ..survival_config(&table) };
        assert!(refusal(&other_family).contains("does not fit"));
        let other_covariates =
            ModelConfig { covariates: vec!["age".to_string()], ..survival_config(&table) };
        assert!(refusal(&other_covariates).contains("other PCs or covariates"));
    }

    #[test]
    fn a_failed_fit_starts_with_gams_category_and_name_for_it() {
        let plateau = GamEstimationError::DominatedCertifiedPlateau {
            context: "marginal-slope".to_string(),
            kind: gam_problem::DominanceRefusalKind::IncumbentUnescapableSaddle,
            plateau_rho: vec![0.5],
            plateau_value: 73.02427,
            incumbent_rho: vec![-1.25],
            incumbent_value: 72.50521,
            incumbent_projected_grad_norm: Some(2.632e-1),
            gap: 9.541e-3,
            band: 1.088e-6,
            continuation: "declined another certified optimum".to_string(),
            terminal_refusal: Box::new(GamEstimationError::RemlOptimizationFailed(
                "not stationary".to_string(),
            )),
        };
        let error = EstimationError::from(WorkflowError::from(
            FitFailure::from(plateau).context("marginal-slope fit failed"),
        ))
        .to_string();
        let start = "gam error [convergence, EstimationError::DominatedCertifiedPlateau]: ";
        assert!(error.starts_with(start), "{error}");
    }

    #[test]
    fn survival_public_train_save_load_predict_preserves_time_and_latent_score() {
        init_engine_test_logging();
        // Enough people for gam to fit both events. At 32 it may refuse one: see cli/tests/calibrate.rs.
        let n = 64;
        let mut columns = survival_columns(n);
        let table = train_on(&columns, true, 0, &[]).expect("a training table");
        let config = survival_config(&table);
        let model = train_model(&table, &config).expect("train survival model");
        assert_eq!(model.absolute_risk_obstacle(), None);
        assert_eq!(model.saved.survival_entry.as_deref(), Some(AGE_ENTRY_COLUMN));
        assert_eq!(model.saved.survival_exit.as_deref(), Some(AGE_EXIT_COLUMN));
        assert_empirical_training_law(&model.saved, column(&table.data, "score"));
        let rows = to_predict(&model, &columns).expect("a prediction table");
        let before = model.predict_survival(&rows).expect("predict fitted survival model");
        assert!(before.net_risk.iter().all(|risk| *risk > 0.0 && *risk <= 1.0), "{}", before.net_risk);
        let directory = tempfile::tempdir().expect("model directory");
        let path = directory.path().join("survival.json");
        let loaded = saved_and_loaded(&model, &path);
        let after = loaded.predict_survival(&rows).expect("predict restored survival model");
        for (expected, actual) in before.net_risk.iter().zip(after.net_risk.iter()) {
            assert!((expected - actual).abs() < 1e-10);
        }
        // A single-row batch must retain the fitted time anchor and latent law.
        let one = to_predict(&loaded, &only(&columns, 17)).expect("one row");
        let one = loaded.predict_survival(&one).expect("predict one survival row");
        assert!((one.net_risk[0] - after.net_risk[17]).abs() < 1e-10);

        // The competing event's fit is saved with the target's, and lowers every risk.
        let absolute = before.absolute_risk.expect("the competing event was fitted");
        for (absolute, net) in absolute.iter().zip(before.net_risk.iter()) {
            assert!(*absolute > 0.0 && absolute < net, "absolute {absolute}, net {net}");
        }
        let restored = after.absolute_risk.expect("the competing event's fit was restored");
        for (expected, actual) in absolute.iter().zip(restored.iter()) {
            assert!((expected - actual).abs() < 1e-10);
        }
        assert!((one.absolute_risk.expect("absolute risk")[0] - restored[17]).abs() < 1e-10);

        // A window that leaves the training ages, 20 to 52, has no risk and changes no other row's.
        let mut leaving = columns.clone();
        leaving[0].1[5] = "19".to_string();
        leaving[1].1[3] = "53".to_string();
        leaving[0].1[9] = "60".to_string();
        leaving[1].1[9] = "70".to_string();
        let leaving = to_predict(&loaded, &leaving).expect("ages outside training");
        let leaving = loaded.predict_survival(&leaving).expect("predict outside the training ages");
        let absolute = leaving.absolute_risk.expect("the competing event's fit");
        for row in 0..n {
            let risks = [leaving.net_risk[row], absolute[row]];
            if [3, 5, 9].contains(&row) {
                assert!(risks.iter().all(|risk| risk.is_nan()), "row {row}: {risks:?}");
            } else {
                let expected = [after.net_risk[row], restored[row]];
                for (risk, expected) in risks.iter().zip(expected) {
                    assert!((risk - expected).abs() < 1e-10, "row {row}: {risk} vs {expected}");
                }
            }
        }

        // A bundle of another version, or holding gam models of another version, is refused by name.
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read bundle")).expect("parse bundle");
        for (field, message) in [
            ("format_version", "calibration bundle version 3"),
            ("gam_payload_version", "gam models of version 3"),
        ] {
            let mut other = json.clone();
            other[field] = 3.into();
            std::fs::write(&path, other.to_string()).expect("write the other bundle");
            let error = match TrainedModel::load(path.to_str().expect("path")) {
                Ok(_) => panic!("a bundle with {field} 3 loaded"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains(message) && error.contains("Retrain it"), "{error}");
        }

        // With no competing event to fit, there is no absolute risk to report.
        columns[3].1.fill("0".to_string());
        let alone = train_on(&columns, true, 0, &[]).expect("a table without competing events");
        let model = train_model(&alone, &config).expect("train without competing events");
        let obstacle = model.absolute_risk_obstacle().expect("no absolute risk");
        assert!(obstacle.contains("without a competing event"), "{obstacle}");
        let net = model.predict_survival(&rows).expect("predict net risk");
        for (expected, actual) in before.net_risk.iter().zip(net.net_risk.iter()) {
            assert!((expected - actual).abs() < 1e-6, "{expected} vs {actual}");
        }
        assert!(net.absolute_risk.is_none());

        // A refused fit keeps its reason in the bundle, for whoever predicts with it.
        let refused = TrainedModel { competing: CompetingFit::Refused("no optimum".into()), ..model };
        refused.save(path.to_str().expect("path")).expect("save a model with a refused fit");
        let refused = TrainedModel::load(path.to_str().expect("path")).expect("load it");
        let obstacle = refused.absolute_risk_obstacle().expect("no absolute risk");
        assert!(obstacle.ends_with("could not be fitted in training: no optimum"), "{obstacle}");
    }
}
