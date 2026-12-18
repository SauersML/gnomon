//! The score's law given the context, and the score in the units of that law.
//!
//! The mean and the spread of a polygenic score move with ancestry. [`ScoreLaw`] is gam's Gaussian
//! location-scale model of the score over a marginal-slope model's own context terms, and that model reads
//!
//! ```text
//! z = (score − m(x)) / s(x),   spread(x) = s(x) / s̄ − 1
//! ```
//!
//! The spread is a term of the slope. Where it has no effect, a standard deviation within one's context means
//! the same everywhere; a slope in proportion to `1 + spread(x)` is an effect that is the same for every unit
//! of the given score. The fit learns from the data where between the two the score's effect is.

use crate::calibrate::construction::{SCORE_COLUMN, SPREAD_COLUMN, WEIGHT_COLUMN};
use crate::calibrate::table::{column, number};
use gam::data::{DataSchema, EncodedDataset};
use gam::families::inference::predict_input::build_predict_input_for_model;
use gam::inference::model::{FittedModel, FittedModelPayload};
use gam::predict::FittedModelPredictExt;
use ndarray::{Array1, Array2, s};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreLaw {
    /// The location-scale model of the score. It names the predictors as a table gives them.
    pub(super) saved: FittedModelPayload,
    /// `s̄`, the training rows' weighted mean spread.
    typical_spread: f64,
}

impl ScoreLaw {
    /// The law that `saved` was fitted to on the training table `data`.
    pub(super) fn new(saved: FittedModelPayload, data: &EncodedDataset) -> Result<Self, String> {
        let mut law = Self { saved, typical_spread: 1.0 };
        let [_, spread] = law.mean_and_spread(data)?;
        let weights = column(data, WEIGHT_COLUMN);
        law.typical_spread = spread.dot(&weights) / weights.sum();
        Ok(law)
    }

    /// `m(x)` and `s(x)` of each row.
    fn mean_and_spread(&self, data: &EncodedDataset) -> Result<[Array1<f64>; 2], String> {
        let model = FittedModel::from_payload(self.saved.clone());
        let offset = Array1::<f64>::zeros(data.values.nrows());
        let failed = |error: &dyn std::fmt::Display| format!("the score's law given the context failed: {error}");
        let input = build_predict_input_for_model(
            &model,
            data.values.view(),
            &data.column_map(),
            self.saved.training_headers.as_ref(),
            &offset,
            &offset,
            false,
        )
        .map_err(|error| failed(&error))?;
        let predictor = model.predictor().map_err(|error| failed(&error))?;
        let mean = predictor.predict_plugin_response(&input).map_err(|error| failed(&error))?.mean;
        let scale = predictor.fitted_scale().ok_or_else(|| failed(&"it has no spread"))?;
        let spread = scale.standard_deviation(&input).map_err(|error| failed(&error))?;
        Ok([mean, spread])
    }

    /// `data` with the score in the units of its law, and the spread behind the predictors.
    pub(super) fn apply(&self, data: &EncodedDataset) -> Result<EncodedDataset, String> {
        let [mean, spread] = self.mean_and_spread(data)?;
        let predictors = self.saved.training_headers.as_ref().map_or(0, Vec::len);
        let mut values = Array2::zeros((data.values.nrows(), data.values.ncols() + 1));
        values.slice_mut(s![.., ..predictors]).assign(&data.values.slice(s![.., ..predictors]));
        values.slice_mut(s![.., predictors + 1..]).assign(&data.values.slice(s![.., predictors..]));
        let score = data.headers.iter().position(|name| name == SCORE_COLUMN).ok_or("the table has no score")?;
        let mut standardized = values.column_mut(score);
        standardized -= &mean;
        standardized /= &spread;
        values.column_mut(predictors).assign(&(spread / self.typical_spread - 1.0));
        let mut columns = data.schema.columns.clone();
        columns.insert(predictors, number(SPREAD_COLUMN));
        Ok(EncodedDataset {
            headers: columns.iter().map(|column| column.name.clone()).collect(),
            values,
            column_kinds: columns.iter().map(|column| column.kind).collect(),
            schema: DataSchema { columns },
        })
    }
}
