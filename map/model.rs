//! What a fit finds and a projection needs: how a genotype is standardized, the components, and the
//! file that keeps them.

use super::variant_filter::VariantKey;
use core::fmt;
use faer::{Mat, MatRef};
use rayon::prelude::*;
use serde::de::Error as DeError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::error::Error;

/// The least scale of a variant. One that everybody carries alike has no variance, and its
/// calls, which are all at their mean, have to stay 0 when they are divided by its scale.
const HWE_SCALE_FLOOR: f64 = 1.0e-6;

#[derive(Debug)]
pub enum HwePcaError {
    InvalidInput(&'static str),
    Source(Box<dyn Error + Send + Sync + 'static>),
    Eigen(String),
    TooLarge(String),
}

impl fmt::Display for HwePcaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HwePcaError::InvalidInput(msg) => f.write_str(msg),
            HwePcaError::Source(err) => write!(f, "source error: {err}"),
            HwePcaError::Eigen(msg) | HwePcaError::TooLarge(msg) => f.write_str(msg),
        }
    }
}

impl Error for HwePcaError {}

impl HwePcaError {
    pub(super) fn from_source(error: impl Error + Send + Sync + 'static) -> Self {
        Self::Source(Box::new(error))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HweScaler {
    pub(super) frequencies: Vec<f64>,
    pub(super) scales: Vec<f64>,
}

impl HweScaler {
    pub fn allele_frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    pub fn variant_scales(&self) -> &[f64] {
        &self.scales
    }

    /// Standardizes the calls of consecutive variants from `first_variant` on, a missing one
    /// to 0, and multiplies them by the weights of their variants.
    pub(super) fn standardize(
        &self,
        calls: &mut [f64],
        n_samples: usize,
        first_variant: usize,
        weights: Option<&[f64]>,
    ) {
        let columns = calls.par_chunks_mut(n_samples).enumerate();
        columns.for_each(|(at, column)| {
            let variant = first_variant + at;
            let mean = 2.0 * self.frequencies[variant];
            let inv = self.scales[variant].recip();
            let weight = weights.map_or(1.0, |weights| weights[variant]);
            for value in column {
                *value = if value.is_finite() {
                    (*value - mean) * inv * weight
                } else {
                    0.0
                };
            }
        });
    }
}

/// What the fit keeps of every variant's own distribution, in stream order.
#[derive(Clone, Debug, Default)]
pub(crate) struct VariantStatistics {
    pub(super) scaler: HweScaler,
    pub(super) standardized_sums_sq: Vec<f64>,
}

impl VariantStatistics {
    pub(crate) fn from_moments(moments: &[(f64, f64, usize)]) -> Self {
        let mut statistics = Self::default();
        statistics.push_moments(moments);
        statistics
    }

    pub(super) fn len(&self) -> usize {
        self.standardized_sums_sq.len()
    }

    pub(super) fn push_moments(&mut self, moments: &[(f64, f64, usize)]) {
        for &(sum, sum_sq, calls) in moments {
            let (frequency, scale, standardized_sum_sq) =
                finalize_variant_moments(sum, sum_sq, calls);
            self.scaler.frequencies.push(frequency);
            self.scaler.scales.push(scale);
            self.standardized_sums_sq.push(standardized_sum_sq);
        }
    }

    /// Takes the calls of the next variants, `n_samples` of each.
    pub(super) fn push_calls(&mut self, calls: &[f64], n_samples: usize) {
        let columns = calls.par_chunks(n_samples);
        self.push_moments(&columns.map(finite_moments).collect::<Vec<_>>());
    }
}

fn finalize_variant_moments(sum: f64, sum_sq: f64, calls: usize) -> (f64, f64, f64) {
    if calls == 0 {
        return (0.0, HWE_SCALE_FLOOR, 0.0);
    }

    let mean_genotype = sum / (calls as f64);
    let allele_freq = (mean_genotype / 2.0).clamp(0.0, 1.0);
    let variance = 2.0 * allele_freq * (1.0 - allele_freq);
    let scale = variance.sqrt().max(HWE_SCALE_FLOOR);
    let centered_sum_sq = (sum_sq - sum * mean_genotype).max(0.0);
    let standardized_sum_sq = centered_sum_sq / (scale * scale);
    (allele_freq, scale, standardized_sum_sq)
}

/// `(sum, sum of squares, calls)` over the non-missing values of a variant.
pub(super) fn finite_moments(values: &[f64]) -> (f64, f64, usize) {
    let (mut sum, mut sum_sq, mut calls) = (0.0, 0.0, 0);
    for value in values {
        if value.is_finite() {
            sum += value;
            sum_sq += value * value;
            calls += 1;
        }
    }
    (sum, sum_sq, calls)
}

/// The sum of `terms` in order, each rounding error carried into the next (Kahan).
pub(super) fn compensated_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for term in terms {
        let adjusted = term - compensation;
        let next = sum + adjusted;
        compensation = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

pub(super) fn weighted_standardized_frobenius_sq(
    standardized_sums_sq: &[f64],
    ld_weights: Option<&[f64]>,
) -> f64 {
    let squares = standardized_sums_sq.iter().enumerate();
    compensated_sum(squares.map(|(variant, &sum_sq)| {
        let weight = ld_weights.map_or(1.0, |weights| weights[variant]);
        sum_sq * weight * weight
    }))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LdWeights {
    pub weights: Vec<f64>,
    pub window: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bp_window: Option<u64>,
    pub ridge: f64,
}

/// How the eigensolver ended, kept in the model: scores of a fit that ran out of passes
/// are wrong by an unknown amount, and whoever reads the file a year later has no other way
/// to find out.
///
/// The measured quantities are `Option` because the published models were fitted before
/// they were measured.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FitDiagnostics {
    /// Whether every component was computed: the direction solves the eigenvalue
    /// equation to 1% of its variance or better. In models from before `determined`
    /// was recorded, to 1e-6 of it.
    pub converged: bool,
    /// Leading components that are determined one by one: each solves the eigenvalue
    /// equation to 1e-6 of its variance and explains at least 0.1% more than the next.
    /// Those behind them are a basis of a space they share, which a small change of the
    /// data may mix differently.
    #[serde(default)]
    pub determined: Option<usize>,
    /// Applications of the covariance: passes over the genome each, except where it
    /// was formed in one.
    pub passes: usize,
    /// Worst relative Ritz residual `‖Cu − θu‖ / θ` over the returned pairs.
    #[serde(default)]
    pub max_relative_residual: Option<f64>,
    /// `(θ_k − θ_{k+1}) / θ_k` behind the last component, when it was observed.
    #[serde(default)]
    pub boundary_gap: Option<f64>,
    /// Times the Krylov basis was restarted under its memory budget.
    pub restarts: usize,
}

/// A fitted model. Its fields are those of the JSON file, in their order.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct HwePcaModel {
    pub(super) n_samples: usize,
    pub(super) n_variants: usize,
    pub(super) scaler: HweScaler,
    pub(super) eigenvalues: Vec<f64>,
    /// The trace of the covariance: the sum of all its eigenvalues, not only of those kept.
    #[serde(default)]
    pub(super) total_variance: f64,
    pub(super) singular_values: Vec<f64>,
    /// The people's coordinates are in `hwe_scores.bin` alone, which has their IDs too. As
    /// decimal text they would be most of what a fit of a biobank writes.
    #[serde(skip, default = "nobody")]
    pub(super) sample_basis: Mat<f64>,
    #[serde(skip, default = "nobody")]
    pub(super) sample_scores: Mat<f64>,
    #[serde(serialize_with = "write_columns", deserialize_with = "read_columns")]
    pub(super) loadings: Mat<f64>,
    pub(super) component_weighted_norms_sq: Vec<f64>,
    #[serde(default)]
    pub(super) variant_keys: Option<Vec<VariantKey>>,
    #[serde(default)]
    pub(super) ld: Option<LdWeights>,
    #[serde(default)]
    pub(super) genome_build: Option<String>,
    /// `None` in the published models, which were fitted before this was recorded.
    #[serde(default, rename = "fit_diagnostics")]
    pub(super) diagnostics: Option<FitDiagnostics>,
    #[serde(skip)]
    pub(super) squares_behind: Option<f64>,
    #[serde(skip)]
    pub(super) sample_variances: Option<Vec<f64>>,
}

impl HwePcaModel {
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    pub fn n_variants(&self) -> usize {
        self.n_variants
    }

    pub fn scaler(&self) -> &HweScaler {
        &self.scaler
    }

    pub fn components(&self) -> usize {
        self.eigenvalues.len()
    }

    pub fn explained_variance(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Singular values of the standardized genotype matrix: `σ_i = √((n−1)·λ_i)`.
    ///
    /// One notion of singular value, consistent with everything else the model
    /// carries. [`HwePcaModel::sample_scores`] is `sample_basis()·Σ`,
    /// [`HwePcaModel::variant_loadings`] scaled back up by `Σ` is the
    /// cross-product `Xᵀ·sample_basis()`, and `explained_variance()[i]` is
    /// exactly `σ_i²/(n−1)`.
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Total variance of the data: the trace of the covariance, or 0 where the file does
    /// not say it.
    pub fn total_variance(&self) -> f64 {
        self.total_variance
    }

    /// The share of the total variance that each component explains, or 0 where the total
    /// is not known. The shares of a truncated fit add up to less than 1.
    pub fn explained_variance_ratio(&self) -> Vec<f64> {
        if self.total_variance > 0.0 {
            self.eigenvalues
                .iter()
                .map(|&lambda| lambda / self.total_variance)
                .collect()
        } else {
            vec![0.0; self.eigenvalues.len()]
        }
    }

    pub fn sample_basis(&self) -> MatRef<'_, f64> {
        self.sample_basis.as_ref()
    }

    pub fn sample_scores(&self) -> MatRef<'_, f64> {
        self.sample_scores.as_ref()
    }

    pub fn variant_loadings(&self) -> MatRef<'_, f64> {
        self.loadings.as_ref()
    }

    pub fn component_weighted_norms_sq(&self) -> &[f64] {
        &self.component_weighted_norms_sq
    }

    pub fn variant_keys(&self) -> Option<&[VariantKey]> {
        self.variant_keys.as_deref()
    }

    pub fn ld(&self) -> Option<&LdWeights> {
        self.ld.as_ref()
    }

    pub fn genome_build(&self) -> Option<&str> {
        self.genome_build.as_deref()
    }

    /// The sum of the squares of the eigenvalues that are not kept: exact where the fit formed
    /// the covariance, and otherwise an estimate from its first pass. How far the axes follow
    /// the noise of the fitted people depends on it. `None` for a model read from a file.
    pub fn squares_behind(&self) -> Option<f64> {
        self.squares_behind
    }

    /// The diagonal of the covariance, in the order of the fitted people: the squares of a
    /// person's standardized, LD-weighted genotypes, summed and divided by `n − 1`. They add up
    /// to the total variance. `None` for a model read from a file.
    pub fn sample_variances(&self) -> Option<&[f64]> {
        self.sample_variances.as_deref()
    }

    /// How the eigensolver ended. `None` says that nobody recorded it, not that it
    /// converged.
    pub fn fit_diagnostics(&self) -> Option<&FitDiagnostics> {
        self.diagnostics.as_ref()
    }

    pub fn set_genome_build(&mut self, build: Option<String>) {
        self.genome_build = build;
    }
}

impl Serialize for HwePcaModel {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for HwePcaModel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let model = Self::deserialize(deserializer)?;
        match model.damage() {
            Some(damage) => Err(DeError::custom(damage)),
            None => Ok(model),
        }
    }
}

impl HwePcaModel {
    /// What makes a file no model, although each of its fields can be read.
    fn damage(&self) -> Option<&'static str> {
        let (variants, components) = (self.n_variants, self.components());
        let ld_weights = self.ld.as_ref().map(|ld| &ld.weights);
        let shapes = [
            (self.scaler.frequencies.len(), variants),
            (self.scaler.scales.len(), variants),
            (self.loadings.nrows(), variants),
            (self.loadings.ncols(), components),
            (self.singular_values.len(), components),
            (self.component_weighted_norms_sq.len(), components),
            (
                self.variant_keys.as_ref().map_or(variants, Vec::len),
                variants,
            ),
            (ld_weights.map_or(variants, Vec::len), variants),
        ];
        if variants == 0 || components == 0 || shapes.iter().any(|(found, due)| found != due) {
            return Some("the model's arrays do not match its numbers of variants and components");
        }
        // Not NaN and not infinite either.
        let within =
            |values: &[f64], most: f64| values.iter().all(|value| (0.0..=most).contains(value));
        let valid = within(&self.scaler.frequencies, 1.0)
            && within(&self.scaler.scales, f64::MAX)
            && within(&self.singular_values, f64::MAX)
            && within(&self.component_weighted_norms_sq, f64::MAX)
            && within(&[self.total_variance], f64::MAX)
            && ld_weights.is_none_or(|weights| within(weights, f64::MAX))
            && self.eigenvalues.iter().all(|value| value.is_finite())
            && self
                .loadings
                .col_iter()
                .all(|column| column.iter().all(|value| value.is_finite()));
        (!valid).then_some("the model has a value that is not finite or outside its range")
    }
}

fn nobody() -> Mat<f64> {
    Mat::zeros(0, 0)
}

/// A matrix in the file, one column after the other.
#[derive(Serialize, Deserialize)]
struct Columns {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

fn write_columns<S: Serializer>(matrix: &Mat<f64>, serializer: S) -> Result<S::Ok, S::Error> {
    let (nrows, ncols) = (matrix.nrows(), matrix.ncols());
    let mut data = Vec::with_capacity(nrows * ncols);
    for column in matrix.col_iter() {
        data.extend(column.iter());
    }
    Columns { nrows, ncols, data }.serialize(serializer)
}

fn read_columns<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Mat<f64>, D::Error> {
    let Columns { nrows, ncols, data } = Columns::deserialize(deserializer)?;
    if nrows.checked_mul(ncols) != Some(data.len()) {
        return Err(DeError::custom(
            "a matrix has another number of values than its rows and columns",
        ));
    }
    Ok(Mat::from_fn(nrows, ncols, |row, col| {
        data[col * nrows + row]
    }))
}

#[cfg(test)]
mod tests;
