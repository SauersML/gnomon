//! The two commands of the principal components, and the errors they end with.

use super::fit_command::{FitRequest, run_fit};
use super::model::HwePcaError;
use super::output::DatasetOutputError;
use super::prefit::BuiltinModelError;
use super::project_command::{ProjectRequest, run_project};
use crate::pipeline_error::PipelineError;
use std::fmt;
use std::path::PathBuf;

#[derive(Debug)]
pub enum MapCommand {
    Fit(FitRequest),
    Project(ProjectRequest),
}

/// Errors that can occur when executing `map` commands.
#[derive(Debug)]
pub enum MapDriverError {
    Hwe(HwePcaError),
    Io(std::io::Error),
    Dataset(PipelineError),
    Serialization(serde_json::Error),
    InvalidState(String),
    BuiltinModel(BuiltinModelError),
}

impl fmt::Display for MapDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hwe(err) => write!(f, "HWE PCA error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Dataset(err) => write!(f, "genotype dataset error: {err}"),
            Self::Serialization(err) => write!(f, "serialization error: {err}"),
            Self::InvalidState(msg) => write!(f, "{msg}"),
            Self::BuiltinModel(err) => write!(f, "built-in model error: {err}"),
        }
    }
}

impl std::error::Error for MapDriverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Hwe(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::Dataset(err) => Some(err),
            Self::Serialization(err) => Some(err),
            Self::InvalidState(_) => None,
            Self::BuiltinModel(err) => Some(err),
        }
    }
}

impl From<HwePcaError> for MapDriverError {
    fn from(value: HwePcaError) -> Self {
        Self::Hwe(value)
    }
}

impl From<std::io::Error> for MapDriverError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<PipelineError> for MapDriverError {
    fn from(value: PipelineError) -> Self {
        Self::Dataset(value)
    }
}

impl From<serde_json::Error> for MapDriverError {
    fn from(value: serde_json::Error) -> Self {
        Self::Serialization(value)
    }
}

impl From<DatasetOutputError> for MapDriverError {
    fn from(value: DatasetOutputError) -> Self {
        match value {
            DatasetOutputError::Io(err) => Self::Io(err),
            DatasetOutputError::Serialization(err) => Self::Serialization(err),
            DatasetOutputError::InvalidState(msg) => Self::InvalidState(msg),
        }
    }
}

impl From<BuiltinModelError> for MapDriverError {
    fn from(value: BuiltinModelError) -> Self {
        Self::BuiltinModel(value)
    }
}

/// Why a command cannot do what it was asked to.
pub(super) fn refused(message: impl ToString) -> MapDriverError {
    MapDriverError::InvalidState(message.to_string())
}

/// Runs `command`, and returns the path of the model it fitted or of the scores it projected.
pub fn run(command: MapCommand) -> Result<PathBuf, MapDriverError> {
    match command {
        MapCommand::Fit(request) => run_fit(&request),
        MapCommand::Project(request) => run_project(&request).map(|outputs| outputs.scores),
    }
}
