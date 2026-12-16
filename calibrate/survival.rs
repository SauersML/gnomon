//! Survival domain glue.
//!
//! This module is intentionally thin: it owns the gnomon-side data types for
//! a survival fit and the validation primitives that `survival_data.rs`
//! depends on. gam's formula route builds the time basis, the baseline
//! offsets and every prediction-time reconstruction of them.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use thiserror::Error;

/// Errors surfaced while validating survival inputs in gnomon (i.e. before
/// we hand data to gam). gam emits its own error type for fitting itself.
#[derive(Debug, Error)]
pub enum SurvivalError {
    #[error("age vectors must have at least one element")]
    EmptyAgeVector,
    #[error("age values must be finite")]
    NonFiniteAge,
    #[error("age_entry must be strictly less than age_exit for every subject")]
    InvalidAgeOrder,
    #[error("event indicators must be 0 or 1")]
    InvalidEventFlag,
    #[error("event_target and event_competing indicators must be mutually exclusive")]
    ConflictingEvents,
    #[error("sample weights must be finite and non-negative")]
    InvalidSampleWeight,
    #[error("covariate arrays have inconsistent dimensions")]
    CovariateDimensionMismatch,
    #[error("covariate values must be finite")]
    NonFiniteCovariate,
    #[error(
        "The 'sex' column must be coded 0/1; row {row} holds {value}. Recode 1/2 (PLINK) as 0/1, and drop rows of unknown sex."
    )]
    InvalidSexCoding { row: usize, value: f64 },
}

/// Frequency-weighted survival training data bundle.
///
/// Owned arrays produced by `survival_data::load_survival_training_data`.
#[derive(Debug, Clone)]
pub struct SurvivalTrainingData {
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub event_target: Array1<u8>,
    pub event_competing: Array1<u8>,
    pub sample_weight: Array1<f64>,
    pub pgs: Array1<f64>,
    pub sex: Array1<f64>,
    pub pcs: Array2<f64>,
}

/// Re-export the bundle defined in `survival_data` so callers can grab it
/// from the `survival` module too — matches the spec.
pub use crate::calibrate::survival_data::SurvivalTrainingBundle;

/// The rows a survival model predicts: an age window and the predictors.
pub fn validate_survival_predictors(
    age_entry: ArrayView1<f64>,
    age_exit: ArrayView1<f64>,
    pgs: ArrayView1<f64>,
    sex: ArrayView1<f64>,
    pcs: ArrayView2<f64>,
) -> Result<(), SurvivalError> {
    let n = age_entry.len();
    if n == 0 {
        return Err(SurvivalError::EmptyAgeVector);
    }
    if age_exit.len() != n || pgs.len() != n || sex.len() != n || pcs.nrows() != n {
        return Err(SurvivalError::CovariateDimensionMismatch);
    }
    if age_entry.iter().chain(age_exit.iter()).any(|age| !age.is_finite()) {
        return Err(SurvivalError::NonFiniteAge);
    }
    if age_entry.iter().zip(age_exit.iter()).any(|(entry, exit)| entry >= exit) {
        return Err(SurvivalError::InvalidAgeOrder);
    }
    if pgs.iter().chain(sex.iter()).chain(pcs.iter()).any(|value| !value.is_finite()) {
        return Err(SurvivalError::NonFiniteCovariate);
    }
    // gam clips a predictor to its training range, so a 1/2 coding would be predicted as all one
    // sex by a model trained on 0/1.
    if let Some((row, &value)) = sex.iter().enumerate().find(|(_, value)| **value != 0.0 && **value != 1.0) {
        return Err(SurvivalError::InvalidSexCoding { row: row + 1, value });
    }
    Ok(())
}

pub fn validate_survival_training(data: &SurvivalTrainingData) -> Result<(), SurvivalError> {
    validate_survival_predictors(
        data.age_entry.view(),
        data.age_exit.view(),
        data.pgs.view(),
        data.sex.view(),
        data.pcs.view(),
    )?;
    let n = data.age_entry.len();
    if data.event_target.len() != n || data.event_competing.len() != n || data.sample_weight.len() != n {
        return Err(SurvivalError::CovariateDimensionMismatch);
    }
    for (&target, &competing) in data.event_target.iter().zip(data.event_competing.iter()) {
        if target > 1 || competing > 1 {
            return Err(SurvivalError::InvalidEventFlag);
        }
        if target == 1 && competing == 1 {
            return Err(SurvivalError::ConflictingEvents);
        }
    }
    if data.sample_weight.iter().any(|weight| !weight.is_finite() || *weight < 0.0) {
        return Err(SurvivalError::InvalidSampleWeight);
    }
    Ok(())
}
