//! What a fit finds and a projection needs: how a genotype is standardized, the components, and the
//! file that keeps them.

use super::variant_filter::VariantKey;
use core::fmt;
use faer::{ColMut, ColRef, Mat, MatMut, MatRef, Par, unzip, zip};
use rayon::prelude::*;
use serde::de::Error as DeError;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::error::Error;
use std::ops::Range;

pub const HWE_VARIANCE_EPSILON: f64 = 1.0e-12;
pub const HWE_SCALE_FLOOR: f64 = 1.0e-6;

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

    pub(crate) fn standardize_block(
        &self,
        block: MatMut<'_, f64>,
        variant_range: Range<usize>,
        par: Par,
    ) {
        let freqs = &self.frequencies[variant_range.clone()];
        let scales = &self.scales[variant_range];
        let standardize = |variant: usize, column: ColMut<'_, f64>| {
            let mean = 2.0 * freqs[variant];
            let inv = scales[variant].max(HWE_SCALE_FLOOR).recip();
            let column = column
                .try_as_col_major_mut()
                .expect("a genotype block's columns are contiguous");
            for value in column.as_slice_mut() {
                *value = if value.is_finite() {
                    (*value - mean) * inv
                } else {
                    0.0
                };
            }
        };
        let block = block.subcols_mut(0, freqs.len());
        if freqs.len() >= 32 && par.degree() > 1 {
            block
                .par_col_iter_mut()
                .enumerate()
                .for_each(|(variant, column)| standardize(variant, column));
        } else {
            for (variant, column) in block.col_iter_mut().enumerate() {
                standardize(variant, column);
            }
        }
    }
}

pub(crate) fn apply_ld_weights(
    block: MatMut<'_, f64>,
    variant_range: Range<usize>,
    weights: &[f64],
) {
    let start = variant_range.start.min(weights.len());
    let end = variant_range.end.min(weights.len());
    if end <= start {
        return;
    }
    let slice = &weights[start..end];
    let columns = block.subcols_mut(0, slice.len());
    for (column, &weight) in columns.col_iter_mut().zip(slice.iter()) {
        if (weight - 1.0).abs() < f64::EPSILON {
            continue;
        }
        zip!(column).for_each(|unzip!(value)| {
            *value *= weight;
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

    pub(super) fn push_block(&mut self, block: MatRef<'_, f64>, par: Par) {
        let moments: Vec<_> = if block.ncols() >= 32 && par.degree() > 1 {
            block.par_col_iter().map(finite_moments).collect()
        } else {
            block.col_iter().map(finite_moments).collect()
        };
        self.push_moments(&moments);
    }
}

fn finalize_variant_moments(sum: f64, sum_sq: f64, calls: usize) -> (f64, f64, f64) {
    if calls == 0 {
        return (0.0, HWE_SCALE_FLOOR, 0.0);
    }

    let mean_genotype = sum / (calls as f64);
    let allele_freq = (mean_genotype / 2.0).clamp(0.0, 1.0);
    let variance = (2.0 * allele_freq * (1.0 - allele_freq)).max(HWE_VARIANCE_EPSILON);
    let scale = variance.sqrt().max(HWE_SCALE_FLOOR);
    let centered_sum_sq = (sum_sq - sum * mean_genotype).max(0.0);
    let standardized_sum_sq = centered_sum_sq / (scale * scale);
    (allele_freq, scale, standardized_sum_sq)
}

/// `(sum, sum of squares, calls)` over the non-missing values of a column.
fn finite_moments(column: ColRef<'_, f64>) -> (f64, f64, usize) {
    let column = column
        .try_as_col_major()
        .expect("a genotype block's columns are contiguous");
    let (mut sum, mut sum_sq, mut calls) = (0.0, 0.0, 0);
    for value in column.as_slice() {
        if value.is_finite() {
            sum += value;
            sum_sq += value * value;
            calls += 1;
        }
    }
    (sum, sum_sq, calls)
}

pub(super) fn weighted_standardized_frobenius_sq(
    standardized_sums_sq: &[f64],
    ld_weights: Option<&[f64]>,
) -> f64 {
    let mut total = 0.0f64;
    let mut compensation = 0.0f64;
    for (variant, &sum_sq) in standardized_sums_sq.iter().enumerate() {
        let weight = ld_weights
            .and_then(|weights| weights.get(variant))
            .copied()
            .unwrap_or(1.0);
        let term = sum_sq * weight * weight;
        let adjusted = term - compensation;
        let next = total + adjusted;
        compensation = (next - total) - adjusted;
        total = next;
    }
    total
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LdWeights {
    pub weights: Vec<f64>,
    pub window: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bp_window: Option<u64>,
    pub ridge: f64,
}

/// How the eigensolver terminated, recorded on the model and serialized with it.
///
/// A fit that ran out of passes short of its tolerance used to leave a line on
/// stderr and an artifact byte-indistinguishable from a converged one. In a
/// scientific pipeline that is the dangerous failure: the scores are wrong by an
/// unknown amount, the file says nothing, and whoever reads it a year later has
/// no way to find out. Everything needed to judge the solve therefore travels
/// with the solve.
///
/// The measured quantities are `Option` because models from before a quantity was
/// measured do not have it.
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

#[derive(Clone, Debug)]
pub struct HwePcaModel {
    pub(super) n_samples: usize,
    pub(super) n_variants: usize,
    pub(super) scaler: HweScaler,
    pub(super) eigenvalues: Vec<f64>,
    /// Total variance of the standardized genotype matrix, i.e. the trace of the
    /// covariance (the sum of the *entire* eigenvalue spectrum, not just the
    /// retained components). Stored so `explained_variance_ratio` can normalize
    /// against the full variance rather than only the kept PCs.
    pub(super) total_variance: f64,
    pub(super) singular_values: Vec<f64>,
    pub(super) sample_basis: Mat<f64>,
    pub(super) sample_scores: Mat<f64>,
    pub(super) loadings: Mat<f64>,
    pub(super) component_weighted_norms_sq: Vec<f64>,
    pub(super) variant_keys: Option<Vec<VariantKey>>,
    pub(super) ld: Option<LdWeights>,
    pub(super) genome_build: Option<String>,
    /// How the eigensolve terminated. `None` on projection-only stubs and on
    /// models deserialized from files written before this was recorded, which
    /// is exactly the population whose convergence is genuinely unknown.
    pub(super) diagnostics: Option<FitDiagnostics>,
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
    ///
    /// There was a second accessor here for the "canonical" values, because a
    /// post-fit rescaling of the loadings multiplied these and left the
    /// eigenvalues alone, breaking that last identity and forcing two
    /// incompatible answers to the same question to coexist. The final
    /// Rayleigh-Ritz rotation removed the need for the rescaling, and with it
    /// the need for the second answer.
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Total variance of the data, i.e. the trace of the covariance (sum of the
    /// full eigenvalue spectrum). Returns `0.0` for projection-only model stubs
    /// loaded from the binary cache, which do not carry fit statistics.
    pub fn total_variance(&self) -> f64 {
        self.total_variance
    }

    /// Fraction of the **total** data variance captured by each retained PC.
    ///
    /// Normalizes against [`HwePcaModel::total_variance`] (the full spectrum), so
    /// the ratios of a truncated fit sum to less than 1. Projection-only models
    /// carry no fit variance and therefore report zero ratios.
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

    pub fn set_variant_keys(&mut self, keys: Option<Vec<VariantKey>>) {
        self.variant_keys = keys;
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

    /// How the eigensolve that produced this model terminated.
    ///
    /// `None` means the record is genuinely unavailable — a projection-only
    /// stub, or a model serialized before fits carried one — and specifically
    /// *not* that the fit converged.
    pub fn fit_diagnostics(&self) -> Option<&FitDiagnostics> {
        self.diagnostics.as_ref()
    }

    pub fn set_genome_build(&mut self, build: Option<String>) {
        self.genome_build = build;
    }
}

impl Serialize for HwePcaModel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("HwePcaModel", 12)?;
        state.serialize_field("n_samples", &self.n_samples)?;
        state.serialize_field("n_variants", &self.n_variants)?;
        state.serialize_field("scaler", &self.scaler)?;
        state.serialize_field("eigenvalues", &self.eigenvalues)?;
        state.serialize_field("total_variance", &self.total_variance)?;
        state.serialize_field("singular_values", &self.singular_values)?;
        state.serialize_field("loadings", &MatrixData::from_mat(self.loadings.as_ref()))?;
        state.serialize_field(
            "component_weighted_norms_sq",
            &self.component_weighted_norms_sq,
        )?;
        state.serialize_field("variant_keys", &self.variant_keys)?;
        state.serialize_field("ld", &self.ld)?;
        state.serialize_field("genome_build", &self.genome_build)?;
        state.serialize_field("fit_diagnostics", &self.diagnostics)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for HwePcaModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ModelData {
            n_samples: usize,
            n_variants: usize,
            scaler: HweScaler,
            eigenvalues: Vec<f64>,
            #[serde(default)]
            total_variance: f64,
            singular_values: Vec<f64>,
            loadings: MatrixData,
            component_weighted_norms_sq: Vec<f64>,
            #[serde(default)]
            variant_keys: Option<Vec<VariantKey>>,
            #[serde(default)]
            ld: Option<LdWeights>,
            #[serde(default)]
            genome_build: Option<String>,
            /// Absent from every `hwe.json` written before fits recorded their
            /// convergence; `default` is what keeps those files loading.
            #[serde(default)]
            fit_diagnostics: Option<FitDiagnostics>,
        }

        let raw = ModelData::deserialize(deserializer)?;
        let singular_values_len = raw.singular_values.len();
        if raw.eigenvalues.len() != singular_values_len
            || !raw.eigenvalues.iter().all(|value| value.is_finite())
            || !raw
                .singular_values
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
            || !raw.total_variance.is_finite()
            || raw.total_variance < 0.0
        {
            return Err(DeError::custom(
                "model spectral arrays have invalid dimensions or values",
            ));
        }
        validate_projection_model_parts(
            raw.n_variants,
            singular_values_len,
            &raw.scaler,
            &raw.loadings,
            &raw.component_weighted_norms_sq,
            raw.variant_keys.as_deref(),
            raw.ld.as_ref(),
        )
        .map_err(DeError::custom)?;
        let loadings = raw.loadings.into_mat().map_err(DeError::custom)?;
        let ld = raw.ld;
        let component_weighted_norms_sq = raw.component_weighted_norms_sq;

        Ok(HwePcaModel {
            n_samples: raw.n_samples,
            n_variants: raw.n_variants,
            scaler: raw.scaler,
            eigenvalues: raw.eigenvalues,
            total_variance: raw.total_variance,
            singular_values: raw.singular_values,
            // Training coordinates live only in `hwe_scores.bin`; duplicating
            // n_samples × components matrices in decimal JSON dominates fit
            // output at biobank scale and loses the row IDs the binary carries.
            sample_basis: Mat::zeros(0, singular_values_len),
            sample_scores: Mat::zeros(0, singular_values_len),
            loadings,
            component_weighted_norms_sq,
            variant_keys: raw.variant_keys,
            ld,
            genome_build: raw.genome_build,
            diagnostics: raw.fit_diagnostics,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct MatrixData {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl MatrixData {
    fn from_mat(mat: MatRef<'_, f64>) -> Self {
        let mut data = Vec::with_capacity(mat.nrows() * mat.ncols());
        for col in 0..mat.ncols() {
            for row in 0..mat.nrows() {
                data.push(mat[(row, col)]);
            }
        }
        Self {
            nrows: mat.nrows(),
            ncols: mat.ncols(),
            data,
        }
    }

    fn into_mat(self) -> Result<Mat<f64>, String> {
        let MatrixData { nrows, ncols, data } = self;
        if nrows.checked_mul(ncols) != Some(data.len()) {
            return Err("matrix data length does not match dimensions".into());
        }
        let mut mat = Mat::zeros(nrows, ncols);
        for col in 0..ncols {
            for row in 0..nrows {
                mat[(row, col)] = data[col * nrows + row];
            }
        }
        Ok(mat)
    }
}

fn validate_projection_model_parts(
    n_variants: usize,
    components: usize,
    scaler: &HweScaler,
    loadings: &MatrixData,
    component_weighted_norms_sq: &[f64],
    variant_keys: Option<&[VariantKey]>,
    ld: Option<&LdWeights>,
) -> Result<(), String> {
    if n_variants == 0
        || components == 0
        || loadings.nrows != n_variants
        || loadings.ncols != components
        || scaler.frequencies.len() != n_variants
        || scaler.scales.len() != n_variants
        || component_weighted_norms_sq.len() != components
        || variant_keys.is_some_and(|keys| keys.len() != n_variants)
        || ld.is_some_and(|weights| weights.weights.len() != n_variants)
    {
        return Err("projection model arrays do not match variant/component dimensions".into());
    }
    let matrix_len = n_variants
        .checked_mul(components)
        .filter(|&len| len == loadings.data.len())
        .ok_or_else(|| "matrix data length does not match dimensions".to_owned())?;
    matrix_len
        .checked_mul(3)
        .and_then(|_| components.checked_add(1))
        .and_then(|next| components.checked_mul(next))
        .ok_or_else(|| "projection model dimensions overflow".to_owned())?;
    if !scaler
        .frequencies
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        || !scaler
            .scales
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        || !loadings.data.iter().all(|value| value.is_finite())
        || !component_weighted_norms_sq
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        || ld.is_some_and(|weights| {
            !weights
                .weights
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        })
    {
        return Err("projection model contains invalid scaler, loading, or weight values".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
