pub use gam::types::LinkFunction;
use gam::families::survival::{SurvivalPredictEstimand, SurvivalPredictRequest, predict_survival};
use gam::families::inference::predict_input::build_predict_input_for_model;
use gam::inference::model::{FittedModel, FittedModelPayload, MODEL_PAYLOAD_VERSION};
use gam::families::survival::predict::fit_result_from_saved_model_for_prediction;
use gam::predict::{
    BandRequest, FittedModelPredictExt, InferenceCovarianceMode, RowTerms, with_posterior,
};

use crate::calibrate::runtime::on_gam_pool;
use crate::calibrate::construction::{AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN};
use crate::calibrate::score_law::ScoreLaw;
use crate::calibrate::table::{PredictionTable, column};
use gam::data::EncodedDataset;
use ndarray::{Array1, ArrayView1, Axis};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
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
/// every `k`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcSmoothConfig {
    /// `k`, the number of leading principal components; 0 means none.
    pub num_pcs: usize,
    /// Centers of the joint smooth in the context (marginal) formula.
    pub context_centers: usize,
    /// Centers of the joint smooth in the slope formula.
    pub slope_centers: usize,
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
        }
    }

    /// [`Self::for_pcs`], with more centers for a continuous phenotype's mean and spread:
    /// `5k + 10`, at most 45 and at most one per six people. On simulated tables of 2,000 and 8,000 people with a curved
    /// PC effect that takes the error of the mean from 0.109 to 0.030 at 2 PCs and from
    /// 0.106 to 0.052 at 6, and twice as many centers gain nothing. At 16 PCs no count tried
    /// met both aims: 45 is the largest tried that keeps the error on straight effects within
    /// 5 % of `for_pcs`, and 90 would lower it on curved ones by another fifth. Without the
    /// limit by people, 10 of 32 simulated tables of 60 people were refused that `for_pcs` trains.
    pub fn for_model(family: &ModelFamily, num_pcs: usize, people: usize) -> Self {
        let mut pcs = Self::for_pcs(num_pcs);
        if matches!(family, ModelFamily::Gam(LinkFunction::Identity)) {
            pcs.context_centers = pcs.context_centers.max((5 * num_pcs + 10).min(45).min(people / 6));
        }
        pcs
    }

    /// Refuses, before any fit, a center count gam would refuse for `k` components.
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
/// on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatentLaw {
    /// The weighted empirical law of the training rows' scores: the same rows,
    /// weights and eligibility the outcome model is fitted on. A binary model
    /// pools it over the context and takes the score as given. A survival model
    /// takes it given the context: where gam's test finds that the score's mean or
    /// spread moves with sex, the PCs or the covariates, the score enters
    /// standardized by both, fitted on them, and only its remaining shape is pooled.
    #[default]
    Empirical,
    /// An explicit declaration that the score is standard normal given the
    /// context, for a score already on that scale (for example a reference
    /// transform's output).
    StandardNormal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub model_family: ModelFamily,
    pub pgs_basis_config: SmoothConfig,
    pub pcs: PcSmoothConfig,
    /// The training table's columns that enter the context and the slope beside
    /// sex and the PCs, each by the kind it had there.
    pub covariates: Vec<String>,
    pub latent_law: LatentLaw,
    pub survival: SurvivalModelConfig,
}

impl ModelConfig {
    /// Whether the model reads the score in the units of its law given the context. A score declared standard
    /// normal is in them already, and a continuous phenotype's model smooths the score as given.
    pub(super) fn has_score_law(&self) -> bool {
        self.latent_law == LatentLaw::Empirical
            && !matches!(self.model_family, ModelFamily::Gam(LinkFunction::Identity))
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_family: ModelFamily::Gam(LinkFunction::Probit),
            pgs_basis_config: SmoothConfig { num_centers: 8 },
            pcs: PcSmoothConfig::for_pcs(0),
            covariates: Vec::new(),
            latent_law: LatentLaw::default(),
            survival: SurvivalModelConfig::default(),
        }
    }
}

// `FittedModelPayload` does not implement Debug, so neither can TrainedModel.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainedModel {
    pub(super) format_version: u32,
    /// gam's schema version for `saved` and `competing`, which do not carry it themselves.
    pub(super) gam_payload_version: u32,
    pub config: ModelConfig,
    /// The score's law given the context, of a model that reads the score in its units.
    pub score_law: Option<ScoreLaw>,
    pub saved: FittedModelPayload,
    /// The competing event's fit, which absolute risk needs beside `saved`, the target event's.
    pub competing: CompetingFit,
    /// A survival model's training ages: the lowest entry and the highest exit of its weighted rows.
    pub(super) followed_ages: Option<[f64; 2]>,
}

/// What a survival model knows of the competing event.
#[derive(Clone, Serialize, Deserialize)]
pub enum CompetingFit {
    /// Training had no such event to fit. So in every other model family.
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

/// Version 8 holds the score's law given the context beside a survival model's training ages, the names of
/// the user's covariates and the schema version of its gam models.
/// A bundle of another version, or holding gam models of another schema version, is refused at load:
/// gam's fields have defaults, so it could otherwise be read with some of them silently absent.
pub(super) const MODEL_BUNDLE_VERSION: u32 = 8;

/// gam's prediction: the linear predictor at the fitted coefficients with its posterior SD, and the
/// posterior mean on the response's scale.
#[derive(Debug, Clone)]
pub struct Prediction {
    pub eta: Array1<f64>,
    pub mean: Array1<f64>,
    pub se_eta: Array1<f64>,
    /// A continuous trait's standard deviation around `mean`, in its own units; `None` for a binary one.
    pub standard_deviation: Option<Array1<f64>>,
}

/// Each row's risk of the target event over its own `(age_entry, age_exit]`, for a person event-free at
/// `age_entry`. NaN in a row whose age window leaves the training ages.
///
/// There is no risk from age 0. A person followed from age `a` tells the fit only `S(age_exit) / S(a)`,
/// so the hazard before the first entry could be any without changing the training data. Where people
/// were followed from birth, `age_entry = 0` asks for that risk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurvivalPrediction {
    /// The probability of the target event in the window, where the competing event may come first;
    /// `None` from a model without the competing event's fit, NaN in a row whose integral did not settle.
    pub absolute_risk: Option<Array1<f64>>,
    /// `1 − exp(−ΔH)` of the target event's cause-specific hazard over the window: the risk were the
    /// competing event unable to occur.
    pub net_risk: Array1<f64>,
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

impl TrainedModel {
    fn validate(&self) -> Result<(), ModelError> {
        if self.format_version != MODEL_BUNDLE_VERSION {
            return Err(ModelError::Serde(format!(
                "unsupported calibration model version {}; expected {MODEL_BUNDLE_VERSION}",
                self.format_version
            )));
        }
        let competing = match &self.competing {
            CompetingFit::Fitted(payload) => Some(payload),
            CompetingFit::None | CompetingFit::Refused(_) => None,
        };
        let law = self.score_law.as_ref().map(|law| &law.saved);
        for payload in std::iter::once(&self.saved).chain(competing).chain(law) {
            check_fit(payload).map_err(ModelError::Serde)?;
        }
        Ok(())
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
        // The two versions are checked first, so another gnomon's bundle is refused
        // by name rather than by whichever of its fields fails to parse.
        let version = bundle.get("format_version").and_then(serde_json::Value::as_u64);
        let named = |version: Option<u64>| {
            version.map_or_else(|| "(none)".to_string(), |version| version.to_string())
        };
        if version != Some(u64::from(MODEL_BUNDLE_VERSION)) {
            return Err(ModelError::Serde(format!(
                "{path} is calibration bundle version {}; this gnomon reads version \
                 {MODEL_BUNDLE_VERSION}. Retrain it.",
                named(version)
            )));
        }
        let gam_version = bundle.get("gam_payload_version").and_then(serde_json::Value::as_u64);
        if gam_version != Some(u64::from(MODEL_PAYLOAD_VERSION)) {
            return Err(ModelError::Serde(format!(
                "{path} holds gam models of version {}; this gnomon reads version \
                 {MODEL_PAYLOAD_VERSION}. Retrain it.",
                named(gam_version)
            )));
        }
        let model: Self =
            serde_json::from_value(bundle).map_err(|error| ModelError::Serde(error.to_string()))?;
        model.validate()?;
        Ok(model)
    }

    /// The gam model that was fitted to the training table as it was read: it names the predictors.
    pub(super) fn read_first(&self) -> &FittedModelPayload {
        self.score_law.as_ref().map_or(&self.saved, |law| &law.saved)
    }

    /// The table as the outcome's model reads it.
    fn in_score_units<'t>(&self, table: &'t PredictionTable) -> Result<Cow<'t, EncodedDataset>, ModelError> {
        match &self.score_law {
            Some(law) => on_gam_pool(|| law.apply(&table.data)).map(Cow::Owned).map_err(ModelError::Predict),
            None => Ok(Cow::Borrowed(&table.data)),
        }
    }

    /// Whether `table` was read for a model with these predictors and this kind of outcome.
    fn check(&self, table: &PredictionTable, survival: bool) -> Result<(), ModelError> {
        let columns = &table.data.headers;
        let predictors = self.read_first().training_headers.as_deref().unwrap_or_default();
        let ages = columns.len().checked_sub(predictors.len());
        if matches!(self.config.model_family, ModelFamily::Survival) != survival
            || !columns.starts_with(predictors)
            || ages != Some(if survival { 2 } else { 0 })
        {
            return Err(ModelError::Predict("the table was read for another model".into()));
        }
        Ok(())
    }

    /// gam's own default point, as `gam predict` and gamfit report it: the posterior mean, which
    /// differs from the response at the fitted coefficients where the inverse link is curved.
    pub fn predict(&self, table: &PredictionTable) -> Result<Prediction, ModelError> {
        self.check(table, false)?;
        let data = self.in_score_units(table)?;
        on_gam_pool(|| {
            let model = FittedModel::from_payload(self.saved.clone());
            let offset = Array1::<f64>::zeros(data.values.nrows());
            let input = build_predict_input_for_model(
                &model,
                data.values.view(),
                &data.column_map(),
                model.payload().training_headers.as_ref(),
                &offset,
                &offset,
                false,
            )
            .map_err(|error| ModelError::Predict(error.to_string()))?;
            let predictor = model.predictor().map_err(|error| {
                ModelError::Predict(format!("could not build a predictor: {error}"))
            })?;
            let fit = fit_result_from_saved_model_for_prediction(&model)
                .map_err(|error| ModelError::Predict(error.to_string()))?;
            // gam gives the linear predictor's posterior SD only beside a credible band. The band's
            // level does not enter it.
            let bands = BandRequest {
                level: 0.95,
                covariance: InferenceCovarianceMode::Conditional,
                observation: false,
            };
            let posterior = with_posterior(&*predictor, &fit, Some(&bands), |posterior| {
                posterior.predict(&input, RowTerms::default())
            })
            .and_then(|prediction| prediction)
            .map_err(|e| ModelError::Predict(format!("the posterior mean failed: {e}")))?;
            let band = posterior.credible.ok_or_else(|| {
                ModelError::Predict("gam gave no posterior SD of the linear predictor".into())
            })?;
            let standard_deviation = predictor
                .fitted_scale()
                .map(|scale| scale.standard_deviation(&input))
                .transpose()
                .map_err(|e| ModelError::Predict(format!("the standard deviation failed: {e}")))?;
            Ok(Prediction {
                eta: posterior.eta,
                mean: posterior.mean,
                se_eta: band.eta_standard_error,
                standard_deviation,
            })
        })
    }

    /// Each row's risk of the target event over its own `(age_entry, age_exit]`. A window that leaves
    /// the training ages gets none: nobody was followed there, so gam only continues its trend.
    pub fn predict_survival(&self, table: &PredictionTable) -> Result<SurvivalPrediction, ModelError> {
        self.check(table, true)?;
        let Some([first, last]) = self.followed_ages else {
            return Err(ModelError::Predict("the model does not hold its training ages".into()));
        };
        let ages = [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN].map(|name| column(&table.data, name));
        let rows: Vec<usize> = (0..ages[0].len()).collect();
        let outside: Vec<usize> =
            rows.iter().copied().filter(|&row| ages[0][row] < first || ages[1][row] > last).collect();
        // Those rows are computed at the nearest training ages, so that they stop no other row.
        let [age_entry, age_exit] = ages.map(|ages| ages.mapv(|age| age.clamp(first, last)));
        let data = self.in_score_units(table)?;
        let target = CauseHazard::new(&self.saved, &data);
        let mut net_risk = net_risks(
            &target.cumulative(&rows, age_entry.view())?,
            &target.cumulative(&rows, age_exit.view())?,
        )?;
        let mut absolute_risk = match &self.competing {
            CompetingFit::None | CompetingFit::Refused(_) => None,
            CompetingFit::Fitted(saved) => {
                let competing = CauseHazard::new(saved, &data);
                let mut absolute = absolute_risks(age_entry.view(), age_exit.view(), |rows, ages| {
                    Ok([target.cumulative(rows, ages)?, competing.cumulative(rows, ages)?])
                })?;
                // Extrapolation can leave [0, net risk] by as much as its tolerance.
                absolute.zip_mut_with(&net_risk, |risk, &net| *risk = risk.clamp(0.0, net));
                Some(absolute)
            }
        };
        if let Some(row) = outside.first() {
            log::warn!(
                "every risk is NA for {} of {} rows, first for row {}: the age window leaves the ages \
                 of training, {first} to {last}",
                outside.len(),
                rows.len(),
                row + 1
            );
        }
        for risks in std::iter::once(&mut net_risk).chain(&mut absolute_risk) {
            for &row in &outside {
                risks[row] = f64::NAN;
            }
        }
        Ok(SurvivalPrediction { absolute_risk, net_risk })
    }
}

/// One cause's saved hazard model beside the table it predicts.
struct CauseHazard<'a> {
    model: FittedModel,
    table: &'a EncodedDataset,
    columns: HashMap<String, usize>,
}

impl<'a> CauseHazard<'a> {
    fn new(saved: &FittedModelPayload, table: &'a EncodedDataset) -> Self {
        Self { model: FittedModel::from_payload(saved.clone()), table, columns: table.column_map() }
    }

    /// gam's plug-in cumulative hazard of each listed row at its own age. The plug-in estimand reads
    /// every age off one coefficient vector, so hazards at two ages difference to a conditional risk.
    fn cumulative(&self, rows: &[usize], ages: ArrayView1<f64>) -> Result<Array1<f64>, ModelError> {
        let mut table = self.table.values.select(Axis(0), rows);
        table.column_mut(self.columns[AGE_EXIT_COLUMN]).assign(&ages);
        // gam refuses an entry above the exit.
        table
            .column_mut(self.columns[AGE_ENTRY_COLUMN])
            .zip_mut_with(&ages, |entry, &age| *entry = entry.min(age));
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
            on_gam_pool(|| predict_survival(request, InferenceCovarianceMode::Conditional))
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

/// Each row's net risk over its window, from the target event's cumulative hazards at both ends.
fn net_risks(entry: &Array1<f64>, exit: &Array1<f64>) -> Result<Array1<f64>, ModelError> {
    let risk = |(row, (&entry, &exit)): (usize, (&f64, &f64))| {
        if !entry.is_finite() || !exit.is_finite() || entry < 0.0 || exit < entry {
            return Err(ModelError::Predict(format!(
                "invalid cumulative hazards at row {}: entry={entry}, exit={exit}",
                row + 1
            )));
        }
        // From the difference of the hazards: that of two rounded risks loses small ones.
        Ok(-(-(exit - entry)).exp_m1())
    };
    entry.iter().zip(exit).enumerate().map(risk).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn net_risk_is_that_of_the_window_also_when_tiny_or_after_a_large_hazard() {
        let risks = net_risks(&array![0.0, 1000.0, 0.5, 2.0], &array![1e-18, 1001.0, 1.5, 700.0])
            .expect("risks");
        assert_eq!(risks[0], 1e-18);
        let one_unit = 0.6321205588285577;
        assert!((risks[1] - one_unit).abs() < 1e-15 && (risks[2] - one_unit).abs() < 1e-15, "{risks}");
        assert_eq!(risks[3], 1.0);
    }

    #[test]
    fn net_risk_rejects_invalid_hazards() {
        for (entry, exit) in [
            (2.0, 1.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(net_risks(&array![entry], &array![exit]).is_err());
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
}
