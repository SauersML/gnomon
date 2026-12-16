pub use gam::types::LinkFunction;
use gam::families::survival::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam::inference::model::{FittedModel, FittedModelPayload};
use gam::families::survival::predict::fit_result_from_saved_model_for_prediction;
use gam::predict::{FittedModelPredictExt, PosteriorMeanOptions};

use crate::calibrate::runtime::on_gam_pool;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothConfig {
    pub num_centers: usize,
}

/// The ancestry dependence of the context and of the score's slope: one joint
/// Duchon smooth over `PC1..PCk` in each, never a smooth per component.
///
/// The kernel is gam's scale-free structural default (no length scale, affine
/// null space, spectral power `s = (k − 1)/2`, the kernel `r³` in every
/// dimension), which meets both of gam's conditions on a pure Duchon kernel,
/// `2s < k` and `2(p + s) > k + 2` (`p = 2` for the affine null space), at
/// every `k`. `power` overrides `s` and is held to the same conditions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcSmoothConfig {
    /// `k`, the number of leading principal components; 0 means none.
    pub num_pcs: usize,
    /// Centers of the joint smooth in the context (marginal) formula.
    pub context_centers: usize,
    /// Centers of the joint smooth in the slope formula.
    pub slope_centers: usize,
    /// An explicit Duchon spectral power, or `None` for gam's default.
    pub power: Option<f64>,
}

impl PcSmoothConfig {
    /// The joint smooth over `k` components with center counts derived from
    /// `k`: `⌈3k/2⌉` in the context and `⌈5k/4⌉` in the slope, the 24 and 20
    /// that the AoU study uses at `k = 16`, scaled linearly in `k`, and never
    /// fewer than `k + 2`, one more than the `k + 1` columns of the affine null
    /// space, which gam requires the centers to exceed.
    pub fn for_pcs(num_pcs: usize) -> Self {
        let floor = num_pcs + 2;
        Self {
            num_pcs,
            context_centers: (3 * num_pcs).div_ceil(2).max(floor),
            slope_centers: (5 * num_pcs).div_ceil(4).max(floor),
            power: None,
        }
    }

    /// Refuses, before any fit, a center count gam would refuse for `k`
    /// components and an explicit power gam would refuse or override: the pure
    /// Duchon kernel needs `2s < k` (conditional positive definiteness on the
    /// null-space complement) and `2(p + s) > k + 2` with `p = 2` (existence at
    /// the second-derivative operator of gam's default penalty; below it gam
    /// raises the null space instead). gam's default `s = (k - 1)/2` meets both.
    /// The center counts are explicit because gam's default count grows like
    /// `n^0.4` in high dimension (about 1,970 at `n = 50,000`, `k = 16`;
    /// gam#2993); `for_pcs` is an interim rule until the AoU study's center
    /// sweep at `k = 16` replaces it, and until gam#2993 fixes the default.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_pcs == 0 {
            return Ok(());
        }
        let null_space = self.num_pcs + 1;
        for (formula, centers) in [
            ("context", self.context_centers),
            ("slope", self.slope_centers),
        ] {
            if centers <= null_space {
                return Err(format!(
                    "the joint PC smooth of the {formula} has {centers} centers for {} PCs; it needs \
                     more than the {null_space} columns of its affine null space",
                    self.num_pcs
                ));
            }
        }
        let Some(power) = self.power else {
            return Ok(());
        };
        if !(power.is_finite() && power >= 0.0) {
            return Err(format!(
                "the joint PC smooth's power must be a finite non-negative number, not {power}"
            ));
        }
        let dimension = self.num_pcs as f64;
        if 2.0 * power >= dimension {
            return Err(format!(
                "the joint PC smooth's power {power} is not below half its dimension {}; the pure \
                 Duchon kernel needs 2s < k. Omit the power to use gam's default s = (k - 1)/2",
                self.num_pcs
            ));
        }
        if 2.0 * (2.0 + power) <= dimension + 2.0 {
            return Err(format!(
                "the joint PC smooth's power {power} leaves 2(p + s) = {} at or below its dimension \
                 plus the penalty's derivative order, {} (p = 2 for the affine null space); gam \
                 would raise the null space. Omit the power to use gam's default s = (k - 1)/2",
                2.0 * (2.0 + power),
                self.num_pcs + 2
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// gam's `timewiggle()` on the survival baseline; every `None` keeps gam's default.
pub struct SurvivalTimeWiggleConfig {
    pub num_knots: Option<usize>,
    pub degree: Option<usize>,
    pub penalty_order: Option<usize>,
    pub double_penalty: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurvivalModelConfig {
    /// Internal knots and degree of the baseline's I-spline time basis; `None`
    /// keeps gam's default.
    pub baseline_knots: Option<usize>,
    pub baseline_degree: Option<usize>,
    pub time_wiggle: Option<SurvivalTimeWiggleConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ModelFamily {
    Gam(LinkFunction),
    Survival,
}

/// The law of the score that a marginal-slope fit anchors its marginal index
/// on. The score is never transformed to reach either law.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatentLaw {
    /// The weighted empirical law of the training rows' scores: the same rows,
    /// weights and eligibility the outcome model is fitted on. It is pooled
    /// over the context; its adequacy within a context stratum is a
    /// diagnostic, not an assumption.
    #[default]
    Empirical,
    /// An explicit declaration that the score is standard normal given the
    /// context, for a score already on that scale (for example a reference
    /// transform's output).
    StandardNormal,
}

impl LatentLaw {
    /// gam's `latent_measure` name for this law.
    pub fn latent_measure(self) -> &'static str {
        match self {
            Self::Empirical => "global-empirical",
            Self::StandardNormal => "standard-normal",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub model_family: ModelFamily,
    pub pgs_basis_config: SmoothConfig,
    pub pcs: PcSmoothConfig,
    pub pgs_range: (f64, f64),
    pub latent_law: LatentLaw,
    #[serde(default)]
    pub survival: Option<SurvivalModelConfig>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_family: ModelFamily::Gam(LinkFunction::Probit),
            pgs_basis_config: SmoothConfig { num_centers: 8 },
            pcs: PcSmoothConfig::for_pcs(0),
            pgs_range: (0.0, 0.0),
            latent_law: LatentLaw::default(),
            survival: None,
        }
    }
}

// `FittedModelPayload` does not implement Debug, so neither can TrainedModel.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainedModel {
    pub(super) format_version: u32,
    pub config: ModelConfig,
    pub saved: FittedModelPayload,
    /// The competing event's fit, which absolute risk needs beside `saved`, the target event's.
    #[serde(default)]
    pub competing: CompetingFit,
}

/// What a survival model knows of the competing event.
#[derive(Clone, Default, Serialize, Deserialize)]
pub enum CompetingFit {
    /// Training had no such event to fit. So in every other model family, and in a bundle of
    /// version 3, whose training did not look for one.
    #[default]
    None,
    Fitted(FittedModelPayload),
    /// The fit failed, for this reason.
    Refused(String),
}

/// gam's own test that a fit can be saved and predicted from; a fit it returns can still fail it.
pub(super) fn check_fit(payload: &FittedModelPayload) -> Result<(), String> {
    let model = FittedModel::from_payload(payload.clone());
    model.validate_for_persistence().map_err(|error| error.to_string())?;
    model.validate_numeric_finiteness().map_err(|error| error.to_string())
}

/// Version 4 may carry the competing event's fit; version 3, the first with one joint smooth of the
/// PCs, is read as a version 4 bundle without it. Version 2 fitted one smooth per PC; such a
/// bundle is refused by name at load, never read.
pub(super) const MODEL_BUNDLE_VERSION: u32 = 4;
const JOINT_PC_BUNDLE_VERSION: u32 = 3;
const PER_PC_BUNDLE_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictDetailed {
    pub eta: Array1<f64>,
    pub mean: Array1<f64>,
    pub signed_dist: Option<Array1<f64>>,
    pub se_eta: Option<Array1<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurvivalPrediction {
    pub cumulative_hazard_entry: Array1<f64>,
    pub cumulative_hazard_exit: Array1<f64>,
    /// `1 − exp(−H)` of the target event's cause-specific hazard at entry and
    /// exit: net risk, the risk were the competing event unable to occur.
    pub net_risk_entry: Array1<f64>,
    pub net_risk_exit: Array1<f64>,
    /// Net risk over the window, for a person event-free at entry.
    pub conditional_risk: Array1<f64>,
    pub logit_risk: Array1<f64>,
    pub logit_risk_se: Option<Array1<f64>>,
    /// The probability that a person event-free at entry has the target event by
    /// exit, given that the competing event may come first; `None` from a model
    /// without the competing event's fit, NaN in a row whose integral did not settle.
    pub absolute_risk: Option<Array1<f64>>,
}

#[derive(Debug)]
pub enum ModelError {
    Io(std::io::Error),
    Serde(String),
    Predict(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "io error: {e}"),
            ModelError::Serde(s) => write!(f, "serde error: {s}"),
            ModelError::Predict(s) => write!(f, "predict error: {s}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        ModelError::Io(e)
    }
}

// Default header names used when assembling a predict-time data matrix from
// gnomon's (pgs, sex, pcs) inputs. These match the column names produced by
// `calibrate::data::load_training_data`, which is what the trainer hands to
// gam, so saved `training_headers` are normally a permutation of these.
const PGS_HEADER: &str = "score";
const SEX_HEADER: &str = "sex";
pub(super) fn predictor_headers(num_pcs: usize) -> Vec<String> {
    let mut headers = vec![PGS_HEADER.to_string(), SEX_HEADER.to_string()];
    headers.extend((1..=num_pcs).map(|index| format!("PC{index}")));
    headers
}

// Build a (data, col_map) pair matching the SavedModel's `training_headers`.
//
// The model was trained with a known feature ordering recorded in
// `training_headers`. `build_predict_input_for_model` needs both a 2D
// data matrix and a HashMap<header, col_idx> describing it. We assemble a
// row-major matrix in the same order as `training_headers` (when present),
// pulling from `p`, `sex`, and `pcs` based on header name. Columns the model
// references but we do not own (none in v1) would error out.
fn build_predict_data(
    saved: &FittedModelPayload,
    p: ArrayView1<f64>,
    sex: ArrayView1<f64>,
    pcs: ArrayView2<f64>,
) -> Result<(Array2<f64>, HashMap<String, usize>), ModelError> {
    let n = p.len();
    if sex.len() != n || pcs.nrows() != n {
        return Err(ModelError::Predict(format!(
            "predict input length mismatch: p={}, sex={}, pcs_rows={}",
            n,
            sex.len(),
            pcs.nrows()
        )));
    }

    if p.iter()
        .chain(sex.iter())
        .chain(pcs.iter())
        .any(|value| !value.is_finite())
    {
        return Err(ModelError::Predict(
            "prediction covariates must be finite".into(),
        ));
    }
    let headers = saved.training_headers.as_ref().ok_or_else(|| {
        ModelError::Predict(
            "saved model is missing training feature metadata; refit the model".into(),
        )
    })?;

    let mut data = Array2::<f64>::zeros((n, headers.len()));
    let mut col_map = HashMap::with_capacity(headers.len());
    for (col_idx, name) in headers.iter().enumerate() {
        if col_map.insert(name.clone(), col_idx).is_some() {
            return Err(ModelError::Predict(format!(
                "duplicate training header '{name}'"
            )));
        }
        if name == PGS_HEADER {
            data.column_mut(col_idx).assign(&p);
        } else if name == SEX_HEADER {
            data.column_mut(col_idx).assign(&sex);
        } else if let Some(stripped) = name.strip_prefix("PC") {
            let pc_idx: usize = stripped
                .parse()
                .map_err(|_| ModelError::Predict(format!("unrecognized PC header '{name}'")))?;
            if pc_idx == 0 || pc_idx > pcs.ncols() {
                return Err(ModelError::Predict(format!(
                    "training header '{name}' references PC{pc_idx} but predict data has {} PCs",
                    pcs.ncols()
                )));
            }
            data.column_mut(col_idx).assign(&pcs.column(pc_idx - 1));
        } else {
            return Err(ModelError::Predict(format!(
                "unrecognized training header '{name}'; expected 'score', 'sex', or 'PCk'"
            )));
        }
    }
    Ok((data, col_map))
}

fn predict_from_data(
    payload: &FittedModelPayload,
    data: &Array2<f64>,
    col_map: &HashMap<String, usize>,
) -> Result<PointPrediction, ModelError> {
    on_gam_pool(|| predict_from_data_on_pool(payload, data, col_map)).map_err(ModelError::Predict)?
}

/// gam's point prediction: the linear predictor at the fitted coefficients, the
/// response-scale point, and the linear predictor's posterior SD where the
/// point integrates the coefficient posterior.
struct PointPrediction {
    eta: Array1<f64>,
    mean: Array1<f64>,
    se_eta: Option<Array1<f64>>,
}

fn predict_from_data_on_pool(
    payload: &FittedModelPayload,
    data: &Array2<f64>,
    col_map: &HashMap<String, usize>,
) -> Result<PointPrediction, ModelError> {
    with_predictor(payload, data, col_map, |model, predictor, pred_input| {
        // gam's own default point, as `gam predict` and gamfit report it: the
        // posterior mean wherever the inverse link is curved, where it differs
        // from the response at the fitted coefficients.
        if !model.prediction_uses_posterior_mean() {
            let plugin = predictor
                .predict_plugin_response(pred_input)
                .map_err(|e| ModelError::Predict(format!("predict_plugin_response failed: {e}")))?;
            return Ok(PointPrediction {
                eta: plugin.eta,
                mean: plugin.mean,
                se_eta: None,
            });
        }
        let fit = fit_result_from_saved_model_for_prediction(model).map_err(ModelError::Predict)?;
        let posterior = predictor
            .predict_posterior_mean(pred_input, &fit, &PosteriorMeanOptions::point_only())
            .map_err(|e| ModelError::Predict(format!("predict_posterior_mean failed: {e}")))?;
        Ok(PointPrediction {
            eta: posterior.eta,
            mean: posterior.mean,
            se_eta: Some(posterior.eta_standard_error),
        })
    })
}

fn noise_scale_from_data(
    payload: &FittedModelPayload,
    data: &Array2<f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Option<Array1<f64>>, ModelError> {
    on_gam_pool(|| {
        with_predictor(payload, data, col_map, |_, predictor, pred_input| {
            predictor
                .predict_noise_scale(pred_input)
                .map_err(|e| ModelError::Predict(format!("predict_noise_scale failed: {e}")))
        })
    })
    .map_err(ModelError::Predict)?
}

/// Runs `work` on the saved model, its predictor and its prediction input for `data`.
fn with_predictor<R>(
    payload: &FittedModelPayload,
    data: &Array2<f64>,
    col_map: &HashMap<String, usize>,
    work: impl FnOnce(
        &FittedModel,
        &dyn gam::predict::PredictableModel,
        &gam::predict::PredictInput,
    ) -> Result<R, ModelError>,
) -> Result<R, ModelError> {
    let model = FittedModel::from_payload(payload.clone());
    let n = data.nrows();
    let offset = Array1::<f64>::zeros(n);
    let offset_noise = Array1::<f64>::zeros(n);
    let pred_input = gam::families::inference::predict_input::build_predict_input_for_model(
        &model,
        data.view(),
        col_map,
        model.payload().training_headers.as_ref(),
        &offset,
        &offset_noise,
        false,
    )
    .map_err(ModelError::Predict)?;
    let predictor = model
        .predictor()
        .ok_or_else(|| ModelError::Predict("saved model could not construct a predictor".into()))?;
    work(&model, predictor.as_ref(), &pred_input)
}

impl TrainedModel {
    fn validate(&self) -> Result<(), ModelError> {
        if !(JOINT_PC_BUNDLE_VERSION..=MODEL_BUNDLE_VERSION).contains(&self.format_version) {
            return Err(ModelError::Serde(format!(
                "unsupported calibration model version {}; expected {MODEL_BUNDLE_VERSION}",
                self.format_version
            )));
        }
        let competing = match &self.competing {
            CompetingFit::Fitted(payload) => Some(payload),
            CompetingFit::None | CompetingFit::Refused(_) => None,
        };
        for payload in std::iter::once(&self.saved).chain(competing) {
            check_fit(payload).map_err(ModelError::Serde)?;
        }
        Ok(())
    }

    fn predict_result(
        &self,
        p: ArrayView1<f64>,
        sex: ArrayView1<f64>,
        pcs: ArrayView2<f64>,
    ) -> Result<PointPrediction, ModelError> {
        let (data, col_map) = build_predict_data(&self.saved, p, sex, pcs)?;
        predict_from_data(&self.saved, &data, &col_map)
    }

    /// Save the complete inference contract atomically in a single JSON bundle.
    pub fn save(&self, path: &str) -> Result<(), ModelError> {
        use std::io::Write;
        self.validate()?;
        let encoded =
            serde_json::to_vec(self).map_err(|error| ModelError::Serde(error.to_string()))?;
        let pending = format!("{path}.{:016x}.pending", rand::random::<u64>());
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&pending)?;
        let result = (|| {
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&pending, Path::new(path))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&pending);
        }
        result
    }

    /// Why this survival model gives no absolute risk; `None` if it gives one.
    pub fn absolute_risk_obstacle(&self) -> Option<String> {
        match &self.competing {
            CompetingFit::Fitted(_) => None,
            CompetingFit::None => Some("the model was trained without a competing event".into()),
            CompetingFit::Refused(reason) => {
                Some(format!("the competing event could not be fitted in training: {reason}"))
            }
        }
    }

    pub fn load(path: &str) -> Result<Self, ModelError> {
        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let bundle: serde_json::Value = serde_json::from_reader(reader)
            .map_err(|error| ModelError::Serde(error.to_string()))?;
        // The version is read before the rest, so a bundle of another version is
        // refused by name rather than by whichever of its fields fails to parse.
        let version = bundle.get("format_version").and_then(serde_json::Value::as_u64);
        if version == Some(u64::from(PER_PC_BUNDLE_VERSION)) {
            return Err(ModelError::Serde(format!(
                "{path} is a version {PER_PC_BUNDLE_VERSION} calibration bundle, which fits one smooth per \
                 principal component; gnomon no longer fits or predicts that model. Retrain it: \
                 this gnomon smooths the PCs jointly."
            )));
        }
        let readable = u64::from(JOINT_PC_BUNDLE_VERSION)..=u64::from(MODEL_BUNDLE_VERSION);
        if !version.is_some_and(|version| readable.contains(&version)) {
            return Err(ModelError::Serde(format!(
                "{path} is calibration bundle version {}; this gnomon reads versions \
                 {JOINT_PC_BUNDLE_VERSION} to {MODEL_BUNDLE_VERSION}",
                version.map_or_else(|| "(none)".to_string(), |version| version.to_string())
            )));
        }
        let model: Self =
            serde_json::from_value(bundle).map_err(|error| ModelError::Serde(error.to_string()))?;
        model.validate()?;
        Ok(model)
    }

    pub fn predict_detailed(
        &self,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<PredictDetailed, ModelError> {
        let res = self.predict_result(p_new, sex_new, pcs_new)?;
        Ok(PredictDetailed {
            eta: res.eta,
            mean: res.mean,
            signed_dist: None,
            se_eta: res.se_eta,
        })
    }

    /// The Gaussian location-scale model's predicted standard deviation σ(x) of
    /// each row, in the response's units; `None` for a model with no per-row
    /// distribution scale.
    pub fn predict_standard_deviation(
        &self,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<Option<Array1<f64>>, ModelError> {
        let (data, col_map) = build_predict_data(&self.saved, p_new, sex_new, pcs_new)?;
        noise_scale_from_data(&self.saved, &data, &col_map)
    }

    pub fn predict_mean(
        &self,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<Array1<f64>, ModelError> {
        Ok(self.predict_result(p_new, sex_new, pcs_new)?.mean)
    }

    pub fn predict_linear(
        &self,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<Array1<f64>, ModelError> {
        Ok(self.predict_result(p_new, sex_new, pcs_new)?.eta)
    }

    pub fn predict(
        &self,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<Array1<f64>, ModelError> {
        self.predict_mean(p_new, sex_new, pcs_new)
    }

    /// Each row's risk of the target event over its own `(age_entry, age_exit]`.
    pub fn predict_survival(
        &self,
        age_entry: ArrayView1<f64>,
        age_exit: ArrayView1<f64>,
        p_new: ArrayView1<f64>,
        sex_new: ArrayView1<f64>,
        pcs_new: ArrayView2<f64>,
    ) -> Result<SurvivalPrediction, ModelError> {
        let n = p_new.len();
        if age_entry.len() != n || age_exit.len() != n || sex_new.len() != n || pcs_new.nrows() != n
        {
            return Err(ModelError::Predict(format!(
                "predict_survival input length mismatch: n={n}",
            )));
        }
        if age_entry
            .iter()
            .zip(age_exit.iter())
            .any(|(&entry, &exit)| !entry.is_finite() || !exit.is_finite() || entry > exit)
        {
            return Err(ModelError::Predict(
                "survival intervals require finite age_entry <= age_exit".into(),
            ));
        }

        let target = CauseHazard::new(&self.saved, age_entry, p_new, sex_new, pcs_new)?;
        let rows: Vec<usize> = (0..n).collect();
        let mut prediction = survival_risks_from_hazards(
            target.cumulative(&rows, age_entry)?,
            target.cumulative(&rows, age_exit)?,
        )?;
        if let CompetingFit::Fitted(saved) = &self.competing {
            let competing = CauseHazard::new(saved, age_entry, p_new, sex_new, pcs_new)?;
            let mut absolute = absolute_risks(age_entry, age_exit, |rows, ages| {
                Ok([target.cumulative(rows, ages)?, competing.cumulative(rows, ages)?])
            })?;
            // Extrapolation can leave [0, net risk] by as much as its tolerance.
            absolute.zip_mut_with(&prediction.conditional_risk, |risk, &net| *risk = risk.clamp(0.0, net));
            prediction.absolute_risk = Some(absolute);
        }
        Ok(prediction)
    }
}

/// One cause's saved hazard model beside its prediction table: the covariates in training order, then
/// each row's entry and exit age.
struct CauseHazard {
    model: FittedModel,
    table: Array2<f64>,
    columns: HashMap<String, usize>,
}

impl CauseHazard {
    fn new(
        saved: &FittedModelPayload,
        age_entry: ArrayView1<f64>,
        p: ArrayView1<f64>,
        sex: ArrayView1<f64>,
        pcs: ArrayView2<f64>,
    ) -> Result<Self, ModelError> {
        let (covariates, mut columns) = build_predict_data(saved, p, sex, pcs)?;
        let entry = covariates.ncols();
        for (name, role, index) in [
            (&saved.survival_entry, "entry", entry),
            (&saved.survival_exit, "exit", entry + 1),
        ] {
            let name = name.clone().ok_or_else(|| {
                ModelError::Predict(format!("survival model is missing {role} column metadata"))
            })?;
            columns.insert(name, index);
        }
        let mut table = Array2::<f64>::zeros((p.len(), entry + 2));
        table.slice_mut(s![.., ..entry]).assign(&covariates);
        table.column_mut(entry).assign(&age_entry);
        Ok(Self { model: FittedModel::from_payload(saved.clone()), table, columns })
    }

    /// gam's plug-in cumulative hazard of each listed row at its own age. The plug-in estimand reads
    /// every age off one coefficient vector, so hazards at two ages difference to a conditional risk.
    fn cumulative(&self, rows: &[usize], ages: ArrayView1<f64>) -> Result<Array1<f64>, ModelError> {
        let mut table = self.table.select(Axis(0), rows);
        let exit = table.ncols() - 1;
        table.column_mut(exit).assign(&ages);
        let offset = Array1::<f64>::zeros(rows.len());
        let request = SurvivalPredictRequest {
            model: &self.model,
            data: table.view(),
            col_map: &self.columns,
            training_headers: self.model.payload().training_headers.as_ref(),
            primary_offset: &offset,
            noise_offset: &offset,
            // Without a grid gam evaluates every row at its exit column.
            time_grid: None,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        };
        let prediction =
            on_gam_pool(|| predict_survival(request, SurvivalPredictionCovarianceMode::Conditional))
                .map_err(ModelError::Predict)?
                .map_err(|error| ModelError::Predict(error.to_string()))?;
        Ok(prediction.cumulative_hazard.column(0).to_owned())
    }
}

/// The most that halving every cell of a row's age window may still move its absolute risk when the
/// integration stops.
const ABSOLUTE_RISK_TOLERANCE: f64 = 1e-6;
/// The fewest and the most cells of an age window.
const WINDOW_CELLS: std::ops::RangeInclusive<usize> = 16..=4096;
/// The people integrated together. On the finest mesh their hazards take 67 MB.
const PEOPLE_TOGETHER: usize = 1024;
/// The most ages whose hazards are asked for in one call.
const AGES_PER_CALL: usize = 1 << 16;

/// Each row's probability of the target event in `(age_entry, age_exit]` given no event of either
/// kind by `age_entry`:
///
/// `∫ exp(−ΔH_target(u) − ΔH_competing(u)) dH_target(u)`, with `ΔH` the hazard accumulated since entry.
///
/// `cumulative_hazards` returns both causes' cumulative hazards, target first, of the listed rows at
/// the given ages; a row may be listed at many ages. Only cumulative hazards enter: over a cell of the
/// window the fall in event-free survival is exact, and `share_rule` splits it between the causes. Its
/// error is quadratic in the cell width, so a mesh and its halves extrapolate to a quartic one. Every
/// row halves its own cells until it settles, so its risk does not depend on the rows predicted beside
/// it. A row whose hazards fall, or that the finest mesh does not settle, gets NaN and a warning.
fn absolute_risks(
    age_entry: ArrayView1<f64>,
    age_exit: ArrayView1<f64>,
    cumulative_hazards: impl Fn(&[usize], ArrayView1<f64>) -> Result<[Array1<f64>; 2], ModelError>,
) -> Result<Array1<f64>, ModelError> {
    // Each row's two hazards at the listed boundaries of its window cut into `cells`.
    let hazards_at = |rows: &[usize],
                      boundaries: &[usize],
                      cells: usize|
     -> Result<Vec<Vec<[f64; 2]>>, ModelError> {
        let mut curves = vec![Vec::with_capacity(boundaries.len()); rows.len()];
        for batch in boundaries.chunks(AGES_PER_CALL / rows.len()) {
            let mut ages = Vec::with_capacity(batch.len() * rows.len());
            for &boundary in batch {
                let fraction = boundary as f64 / cells as f64;
                ages.extend(
                    rows.iter().map(|&row| age_entry[row] + fraction * (age_exit[row] - age_entry[row])),
                );
            }
            let [target, competing] =
                cumulative_hazards(&rows.repeat(batch.len()), Array1::from(ages).view())?;
            for (index, (&target, &competing)) in target.iter().zip(&competing).enumerate() {
                curves[index % rows.len()].push([target, competing]);
            }
        }
        Ok(curves)
    };
    let mut risks = Array1::from_elem(age_entry.len(), f64::NAN);
    let everyone: Vec<usize> = (0..age_entry.len()).collect();
    for people in everyone.chunks(PEOPLE_TOGETHER) {
        let mut cells = *WINDOW_CELLS.start();
        let boundaries: Vec<usize> = (0..=cells).collect();
        let mut open: Vec<(usize, Vec<[f64; 2]>)> =
            people.iter().copied().zip(hazards_at(people, &boundaries, cells)?).collect();
        loop {
            open.retain(|(row, curve)| match settled_risk(curve) {
                Some(risk) => {
                    risks[*row] = risk;
                    false
                }
                None => true,
            });
            if open.is_empty() || cells == *WINDOW_CELLS.end() {
                break;
            }
            // Halving keeps every boundary and adds the odd ones of the finer mesh.
            cells *= 2;
            let rows: Vec<usize> = open.iter().map(|person| person.0).collect();
            let boundaries: Vec<usize> = (1..cells).step_by(2).collect();
            for (person, middles) in open.iter_mut().zip(hazards_at(&rows, &boundaries, cells)?) {
                let mut refined: Vec<[f64; 2]> = Vec::with_capacity(cells + 1);
                for (&boundary, middle) in person.1.iter().zip(middles) {
                    refined.extend([boundary, middle]);
                }
                refined.extend(person.1.last());
                person.1 = refined;
            }
        }
    }
    let missing: Vec<usize> = everyone.into_iter().filter(|&row| risks[row].is_nan()).collect();
    if let Some(first) = missing.first() {
        log::warn!(
            "absolute risk is NA for {} of {} rows, first for row {}: over the age window a \
             cumulative hazard falls or is not finite, or {} cells do not settle the risk",
            missing.len(),
            risks.len(),
            first + 1,
            WINDOW_CELLS.end()
        );
    }
    Ok(risks)
}

/// One person's absolute risk from both hazards at the boundaries of their window's cells: `None`
/// while halving the cells still moves it, NaN when a hazard falls or is not finite.
fn settled_risk(curve: &[[f64; 2]]) -> Option<f64> {
    if !curve.windows(2).all(|ends| hazards_accumulate(&ends[0], &ends[1])) {
        return Some(f64::NAN);
    }
    let [quarter, half, full] = [4, 2, 1].map(|stride| share_rule(curve, stride));
    let extrapolated = full + (full - half) / 3.0;
    let settled =
        (extrapolated - (half + (half - quarter) / 3.0)).abs() <= ABSOLUTE_RISK_TOLERANCE;
    settled.then_some(extrapolated)
}

/// Whether both cumulative hazards are finite at the later age and no lower there than at the earlier
/// one, up to rounding.
fn hazards_accumulate(earlier: &[f64; 2], later: &[f64; 2]) -> bool {
    earlier.iter().zip(later).all(|(&earlier, &later)| {
        later.is_finite() && later - earlier >= -1e-12 * (1.0 + earlier.abs())
    })
}

/// The target events per person event-free at the first boundary, over cells of `stride` steps of
/// `curve`, with each cell's events split between the causes in proportion to the hazard each
/// accumulates over it.
fn share_rule(curve: &[[f64; 2]], stride: usize) -> f64 {
    let mut event_free = 1.0f64;
    let mut events = 0.0;
    for cell in curve.windows(stride + 1).step_by(stride) {
        let [target, competing] = [0, 1].map(|cause| cell[stride][cause] - cell[0][cause]);
        let hazard = target + competing;
        if hazard > 0.0 {
            events += event_free * -(-hazard).exp_m1() * (target / hazard);
            event_free *= (-hazard).exp();
        }
    }
    events
}

fn survival_risks_from_hazards(
    cumulative_hazard_entry: Array1<f64>,
    cumulative_hazard_exit: Array1<f64>,
) -> Result<SurvivalPrediction, ModelError> {
    if cumulative_hazard_entry.len() != cumulative_hazard_exit.len() {
        return Err(ModelError::Predict("survival hazard lengths differ".into()));
    }
    let mut conditional_risk = Array1::zeros(cumulative_hazard_entry.len());
    let mut logit_risk = Array1::zeros(cumulative_hazard_entry.len());
    for (index, (&entry, &exit)) in cumulative_hazard_entry
        .iter()
        .zip(cumulative_hazard_exit.iter())
        .enumerate()
    {
        if !entry.is_finite() || !exit.is_finite() || entry < 0.0 || exit < entry {
            return Err(ModelError::Predict(format!(
                "invalid cumulative hazards at row {}: entry={entry}, exit={exit}",
                index + 1
            )));
        }
        let delta = exit - entry;
        // S(exit)/S(entry) = exp(-(H(exit)-H(entry))). Subtracting two
        // rounded CIFs loses small risks and yields 0/0 for large hazards.
        conditional_risk[index] = -(-delta).exp_m1();
        logit_risk[index] = delta + conditional_risk[index].ln();
    }
    let net_risk_entry = cumulative_hazard_entry.mapv(|hazard| -(-hazard).exp_m1());
    let net_risk_exit = cumulative_hazard_exit.mapv(|hazard| -(-hazard).exp_m1());
    Ok(SurvivalPrediction {
        cumulative_hazard_entry,
        cumulative_hazard_exit,
        net_risk_entry,
        net_risk_exit,
        conditional_risk,
        logit_risk,
        logit_risk_se: None,
        absolute_risk: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn survival_risks_remain_accurate_for_tiny_intervals_and_large_hazards() {
        let result =
            survival_risks_from_hazards(array![0.0, 1000.0, 0.0], array![1e-18, 1001.0, 1000.0])
                .expect("risks");
        assert_eq!(result.conditional_risk[0], 1e-18);
        assert!((result.conditional_risk[1] - 0.6321205588285577).abs() < 1e-15);
        assert!((result.logit_risk[1] - 0.541324854612918).abs() < 1e-14);
        assert_eq!(result.logit_risk[2], 1000.0);
    }

    #[test]
    fn net_risk_is_one_minus_the_survival_of_the_cause_specific_hazard() {
        let result = survival_risks_from_hazards(array![0.0, 0.5, 2.0], array![1e-18, 1.5, 700.0])
            .expect("risks");
        for (hazard, risk) in [(0.0f64, result.net_risk_entry[0]), (0.5, result.net_risk_entry[1])] {
            assert_eq!(risk, -(-hazard).exp_m1());
        }
        assert_eq!(result.net_risk_exit[0], 1e-18);
        assert_eq!(result.net_risk_exit[1], -(-1.5f64).exp_m1());
        assert_eq!(result.net_risk_exit[2], 1.0);
    }

    #[test]
    fn survival_risks_reject_invalid_hazards() {
        for (entry, exit) in [
            (2.0, 1.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(survival_risks_from_hazards(array![entry], array![exit]).is_err());
        }
    }

    /// A cause-specific hazard with `exp(−H(t)) = Φ(−η(t))`,
    /// `η(t) = √(1 + b²)·(c·(ln t − ln m) + γ·sex) + b·z`: the law calibrate's survival model fits,
    /// for a score `z ~ N(0, 1)`.
    struct ProbitCause {
        slope: f64,
        steepness: f64,
        median_age: f64,
        sex_effect: f64,
    }

    impl ProbitCause {
        fn cumulative_hazard(&self, age: f64, z: f64, sex: f64) -> f64 {
            let index = self.steepness * (age / self.median_age).ln() + self.sex_effect * sex;
            let eta = (1.0 + self.slope * self.slope).sqrt() * index + self.slope * z;
            -gam::probability::normal_cdf(-eta).ln()
        }

        /// The age at which the cumulative hazard reaches `hazard`, by bisection.
        fn age_at(&self, hazard: f64, z: f64, sex: f64) -> f64 {
            let (mut low, mut high) = (1.0, 1e4);
            for _ in 0..80 {
                let middle = 0.5 * (low + high);
                if self.cumulative_hazard(middle, z, sex) < hazard {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            0.5 * (low + high)
        }
    }

    const TARGET: ProbitCause =
        ProbitCause { slope: 0.6, steepness: 2.2, median_age: 95.0, sex_effect: 0.2 };
    const DEATH: ProbitCause =
        ProbitCause { slope: 0.1, steepness: 4.0, median_age: 88.0, sex_effect: 0.3 };

    /// #2384's simulation: 20,000 people event-free at 60 and followed to 80, whose target event and
    /// death come from two known hazards. The absolute risk of those hazards must match the share who
    /// have the target event first, overall and in every fifth of the score; the net risk must not.
    #[test]
    fn absolute_risk_matches_simulated_incidence_under_a_competing_event() {
        use rand::{RngExt, SeedableRng};

        let n = 20_000;
        let (entry, exit) = (60.0, 80.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(2384);
        let sexes: Vec<f64> = (0..n).map(|person| (person % 2) as f64).collect();
        // Scores ascend through the normal quantiles, so each fifth of them is a slice.
        let scores: Vec<f64> = (0..n)
            .map(|person| {
                gam::probability::standard_normal_quantile((person as f64 + 0.5) / n as f64)
                    .expect("a quantile in (0, 1)")
            })
            .collect();
        let had_target: Vec<f64> = (0..n)
            .map(|person| {
                let (z, sex) = (scores[person], sexes[person]);
                let [target, death] = [&TARGET, &DEATH].map(|cause| {
                    // An event-free person's further hazard until an event is a unit exponential.
                    let further = -(1.0 - rng.random::<f64>()).ln();
                    cause.age_at(cause.cumulative_hazard(entry, z, sex) + further, z, sex)
                });
                f64::from(u8::from(target <= exit && target < death))
            })
            .collect();

        let (entries, exits) = (Array1::from_elem(n, entry), Array1::from_elem(n, exit));
        let absolute = absolute_risks(entries.view(), exits.view(), |rows, ages| {
            Ok([&TARGET, &DEATH].map(|cause| {
                rows.iter()
                    .zip(ages.iter())
                    .map(|(&row, &age)| cause.cumulative_hazard(age, scores[row], sexes[row]))
                    .collect::<Array1<f64>>()
            }))
        })
        .expect("absolute risks");
        let net: Vec<f64> = (0..n)
            .map(|person| {
                let hazard = |age| TARGET.cumulative_hazard(age, scores[person], sexes[person]);
                -(hazard(entry) - hazard(exit)).exp_m1()
            })
            .collect();
        assert!(absolute.iter().zip(&net).all(|(absolute, net)| absolute < net));

        // (observed − expected) over its standard deviation if the risks are the truth.
        let z_score = |risks: &[f64], people: std::ops::Range<usize>| {
            let (mut excess, mut variance) = (0.0, 0.0);
            for person in people {
                excess += had_target[person] - risks[person];
                variance += risks[person] * (1.0 - risks[person]);
            }
            excess / f64::sqrt(variance)
        };
        let absolute = absolute.to_vec();
        for fifth in 0..5 {
            let z = z_score(&absolute, fifth * n / 5..(fifth + 1) * n / 5);
            assert!(z.abs() < 4.0, "score fifth {fifth}: z = {z}");
        }
        let (absolute_z, net_z) = (z_score(&absolute, 0..n), z_score(&net, 0..n));
        assert!(absolute_z.abs() < 4.0, "absolute risk: z = {absolute_z}");
        assert!(net_z < -10.0, "net risk: z = {net_z}");
    }

    #[test]
    fn absolute_risk_integrates_to_its_tolerance_and_equals_net_risk_without_a_competing_hazard() {
        // Proportional hazards share every cell in one ratio, so the integral is closed form.
        let (entries, exits) = (array![0.0, 40.0, 60.0, 0.0], array![80.0, 41.0, 60.0, 110.0]);
        let gompertz = |age: f64| 1e-4 * (0.09 * age).exp_m1();
        let risk = |competing: f64| {
            absolute_risks(entries.view(), exits.view(), |rows, ages| {
                assert_eq!(rows.len(), ages.len());
                Ok([ages.mapv(gompertz), ages.mapv(|age| competing * gompertz(age))])
            })
            .expect("absolute risks")
        };
        for (row, (&entry, &exit)) in entries.iter().zip(exits.iter()).enumerate() {
            let accumulated = gompertz(exit) - gompertz(entry);
            assert!((risk(0.0)[row] - -(-accumulated).exp_m1()).abs() < 1e-12);
            assert!((risk(3.0)[row] - -(-4.0 * accumulated).exp_m1() / 4.0).abs() < 1e-12);
        }

        // Two causes of different shapes, against Simpson's rule on the density in closed form.
        let hazards = |age: f64| [(age / 90.0).powi(3), (age / 80.0).powi(7)];
        let crude = absolute_risks(array![0.0].view(), array![80.0].view(), |rows, ages| {
            assert!(rows.iter().all(|&row| row == 0));
            Ok([0, 1].map(|cause| ages.mapv(|age| hazards(age)[cause])))
        })
        .expect("absolute risk");
        let density = |age: f64| {
            let [target, competing] = hazards(age);
            (-target - competing).exp() * 3.0 * age.powi(2) / 90.0f64.powi(3)
        };
        let step = 80.0 / 20_000.0;
        let simpson: f64 = (0..10_000)
            .map(|panel| {
                let left = 2.0 * step * f64::from(panel);
                step / 3.0
                    * (density(left) + 4.0 * density(left + step) + density(left + 2.0 * step))
            })
            .sum();
        assert!((crude[0] - simpson).abs() < ABSOLUTE_RISK_TOLERANCE, "{} vs {simpson}", crude[0]);
    }

    #[test]
    fn a_falling_cumulative_hazard_costs_only_its_own_row_the_absolute_risk() {
        let (entries, exits) = (array![50.0, 60.0, 50.0], array![58.0, 68.0, 58.0]);
        let risks = absolute_risks(entries.view(), exits.view(), |rows, ages| {
            let falling = |(&row, &age): (&usize, &f64)| if row == 1 { -age } else { age };
            Ok([ages.to_owned(), rows.iter().zip(ages.iter()).map(falling).collect()])
        })
        .expect("absolute risks");
        // Eight years at one event of each kind a year.
        let shared = -(-16.0f64).exp_m1() / 2.0;
        assert!((risks[0] - shared).abs() < 1e-12 && risks[2] == risks[0], "{risks}");
        assert!(risks[1].is_nan(), "{risks}");
    }

    #[test]
    fn a_per_pc_bundle_is_refused_by_name() {
        let directory = tempfile::tempdir().expect("model directory");
        let path = directory.path().join("model.json");
        std::fs::write(
            &path,
            r#"{"format_version": 2, "config": {"pc_configs": [{"name": "PC1"}], "reml_max_iterations": 10}, "saved": {}}"#,
        )
        .expect("write a version 2 bundle");
        let error = match TrainedModel::load(path.to_str().expect("path")) {
            Ok(_) => panic!("a version 2 bundle loaded"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("version 2 calibration bundle"), "{error}");
        assert!(error.contains("one smooth per principal component"), "{error}");
    }
}
