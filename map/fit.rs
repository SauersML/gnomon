//! Fits a panel: from genotypes to components, loadings and scores.

pub(super) mod budget;
mod covariance;
pub mod ld;
mod solve;

use super::blocklanczos::{BlockOperator, Eigenpairs};
use super::genotypes::{NO_VARIANTS, NOT_IN_PACKED_CALLS, VariantBlockSource};
use super::model::{
    FitDiagnostics, HwePcaError, HwePcaModel, VariantStatistics, compensated_sum,
    weighted_standardized_frobenius_sq,
};
use super::partitioned::{eigen_descending, gram_rows};
use super::progress::{Progress, Stage, StageProgress};
use super::variant_filter::VariantKey;
use budget::{
    adaptive_block_capacity, forms_covariance, gram_matrix_budget_bytes, product_chunk_width,
    streaming_tile_budget_bytes,
};
use covariance::{StandardizedCovarianceOp, statistics_and_covariance};
use faer::{Mat, unzip, zip};
use ld::{LdWindow, statistics_and_ld_weights};
use solve::{EIGENVALUE_EPSILON, formed_components, rotate_columns, streamed_components};

#[derive(Clone, Debug, Default)]
pub struct FitOptions {
    /// Weight the variants by their linkage disequilibrium. That needs `variant_keys`: without
    /// chromosomes the last markers of one would be neighbours of the first of the next.
    pub ld: Option<LdWindow>,
    /// What the variants are, in the order of the genotypes. The model keeps them, and can
    /// place new people only if it has them.
    pub variant_keys: Option<Vec<VariantKey>>,
    /// Taken while deciding which variants the fit sees, from the same samples.
    pub(crate) variant_statistics: Option<VariantStatistics>,
    /// Accept a fit with an axis that the eigensolver could not compute in its passes.
    ///
    /// The default refuses: such an axis is a direction short of the variance it could
    /// explain by an amount nobody measured, and every score and loading along it
    /// inherits that. A caller who wants the best available estimate opts in here,
    /// which changes only whether the fit is refused: the model records
    /// `converged: false` either way.
    pub allow_unconverged: bool,
    /// Most passes the eigensolver makes over the genotypes, at least two. `None` allows 32.
    pub max_passes: Option<usize>,
    pub progress: Progress,
}

impl HwePcaModel {
    pub fn fit(
        source: &mut dyn VariantBlockSource,
        components: usize,
        mut options: FitOptions,
    ) -> Result<Self, HwePcaError> {
        let n_samples = source.n_samples();
        let n_variants_hint = source.n_variants();
        if n_samples < 2 {
            return Err(HwePcaError::InvalidInput(
                "HWE PCA requires at least two samples",
            ));
        }
        if components == 0 {
            return Err(HwePcaError::InvalidInput(
                "Requested component count must be at least one",
            ));
        }
        let components = components.min(n_samples - 1);

        // Even streaming must hold one variant in its two decode buffers and
        // projection scratch. Refuse an impossible floor before allocating;
        // choosing a one-variant tile cannot make an exhausted budget safe.
        if n_samples
            .checked_mul(3 * size_of::<f64>())
            .is_none_or(|bytes| bytes > streaming_tile_budget_bytes())
        {
            return Err(HwePcaError::InvalidInput(
                "PCA memory budget cannot hold one streamed variant; reduce the cohort or increase the memory limit",
            ));
        }

        let block_capacity = adaptive_block_capacity(n_samples, n_variants_hint);
        let progress = options.progress;

        // The LD pass takes every variant's statistics on the way, the ones the fit needs
        // next, so they cost no traversal of their own.
        let (ld_statistics, ld) = match options.ld_windows(n_variants_hint)? {
            Some(windows) => {
                let (statistics, weights) =
                    statistics_and_ld_weights(source, block_capacity, &windows, progress)?;
                (Some(statistics), Some(weights))
            }
            None => (None, None),
        };
        let ld_weights = ld.as_ref().map(|ld| ld.weights.as_slice());

        let (statistics, covariance) =
            if forms_covariance(n_samples, components, gram_matrix_budget_bytes()) {
                // This traversal takes the statistics too, whether or not they are known.
                let (statistics, covariance) = statistics_and_covariance(
                    source,
                    block_capacity,
                    progress,
                    n_variants_hint,
                    ld_weights,
                )?;
                (statistics, Some(covariance))
            } else {
                let statistics = match (ld_statistics, options.variant_statistics.take()) {
                    (Some(statistics), _) => statistics,
                    (None, Some(statistics)) if statistics.len() == n_variants_hint => statistics,
                    (None, Some(_)) => {
                        return Err(HwePcaError::InvalidInput(
                            "precomputed variant statistics do not match the fit source",
                        ));
                    }
                    (None, None) => {
                        let stage = progress.start(Stage::AlleleStatistics, n_variants_hint);
                        compute_variant_statistics(source, block_capacity, &stage)?
                    }
                };
                (statistics, None)
            };
        let n_variants = statistics.len();
        log::info!("Observed {n_variants} variants during PCA fitting");
        // Keys that do not line up with the loadings would not fail later: the model would
        // project wrong answers onto every cohort it is applied to.
        if options
            .variant_keys
            .as_ref()
            .is_some_and(|keys| keys.len() != n_variants)
        {
            return Err(HwePcaError::InvalidInput(
                "the genotypes hold another number of variants than there are variant keys",
            ));
        }

        let mut operator = StandardizedCovarianceOp::new(
            source,
            block_capacity,
            product_chunk_width(n_samples),
            &statistics.scaler,
            ld_weights,
        );
        let (pairs, cross_products) =
            solve_and_project(&mut operator, covariance, components, &options)?;
        let sample_variances = operator.sample_variances;
        let degrees = (n_samples - 1) as f64;

        // The solver stops at a basis of the leading subspace, not at the eigenvectors
        // inside it, so `Uᵀ·C·U = BᵀB/(n−1)` is diagonal only up to its error. Rotating by
        // the eigenvectors of that small matrix takes the error out against the genotypes
        // `B` was formed from, and the eigenvalues, singular values, scores and loadings
        // below describe one and the same matrix instead of three nearby ones.
        let width = cross_products.ncols();
        let mut restricted = Mat::zeros(width, width);
        gram_rows(
            restricted.as_mut(),
            cross_products.as_ref(),
            cross_products.as_ref(),
        );
        let (squares, rotation) = eigen_descending(restricted.as_ref())?;
        let eigenvalues: Vec<f64> = squares
            .iter()
            .map(|square| square * degrees.recip())
            .take_while(|value| *value > EIGENVALUE_EPSILON)
            .collect();
        if eigenvalues.is_empty() {
            return Err(HwePcaError::Eigen(
                "No component survived the final refinement against the streamed genotypes; \
                 increase cohort size or review input data"
                    .into(),
            ));
        }
        let rotation = rotation.as_ref().subcols(0, eigenvalues.len());
        let mut sample_basis = rotate_columns(pairs.vectors, rotation);
        let mut loadings = rotate_columns(cross_products, rotation);

        // `σ_i = √((n−1)·λ_i)`, the scores are `U·Σ`, and the loadings `B·Σ⁻¹`: the columns
        // of the rotated `B` are orthogonal and `σ_i` long, so nothing is left to rescale.
        let singular_values: Vec<f64> = eigenvalues
            .iter()
            .map(|value| (degrees * value).sqrt())
            .collect();
        let mut sample_scores = sample_basis.clone();
        for (component, &sigma) in singular_values.iter().enumerate() {
            zip!(sample_scores.col_mut(component)).for_each(|unzip!(value)| *value *= sigma);
            let inverse = sigma.recip();
            zip!(loadings.col_mut(component)).for_each(|unzip!(value)| *value *= inverse);
        }
        settle_component_signs(&mut loadings, &mut sample_basis, &mut sample_scores);

        // 1 to rounding.
        let component_weighted_norms_sq = (0..loadings.ncols())
            .map(|component| compensated_sum(loadings.col(component).iter().map(|v| v * v)))
            .collect();
        // The trace of the covariance, from sums of the statistics' traversal.
        let total_variance =
            weighted_standardized_frobenius_sq(&statistics.standardized_sums_sq, ld_weights)
                / degrees;

        Ok(Self {
            n_samples,
            n_variants,
            scaler: statistics.scaler,
            eigenvalues,
            total_variance,
            singular_values,
            sample_basis,
            sample_scores,
            loadings,
            component_weighted_norms_sq,
            variant_keys: options.variant_keys,
            ld,
            genome_build: None,
            diagnostics: Some(pairs.diagnostics),
            squares_behind: Some(pairs.squares_behind),
            sample_variances: Some(sample_variances),
        })
    }
}

/// The leading eigenpairs of the covariance, which is `covariance` where it was formed,
/// and `B = Xᵀ·U` for their vectors `U`.
fn solve_and_project(
    operator: &mut StandardizedCovarianceOp<'_>,
    covariance: Option<Mat<f64>>,
    components: usize,
    options: &FitOptions,
) -> Result<(Eigenpairs, Mat<f64>), HwePcaError> {
    let n_variants = operator.n_variants();
    let mut pairs = match covariance {
        Some(covariance) => formed_components(covariance, components, options.max_passes)?,
        None => {
            operator.progress = options.progress.start(Stage::Components, n_variants);
            let pairs = streamed_components(operator, components, options.max_passes)?;
            operator.progress.finish(n_variants);
            pairs
        }
    };
    if pairs.values.is_empty() {
        return Err(HwePcaError::Eigen(
            "All eigenvalues are numerically zero; increase cohort size or review input data"
                .into(),
        ));
    }
    require_converged(&pairs.diagnostics, options.allow_unconverged)?;

    // The solver has `B` from its own passes, unless the covariance was formed or the
    // images did not fit beside its basis. Then it takes one more.
    let cross_products = match pairs.factor_products.take() {
        Some(cross_products) => cross_products,
        None => {
            operator.progress = options.progress.start(Stage::Loadings, n_variants);
            let vectors = pairs.vectors.as_ref();
            let mut image = Mat::zeros(vectors.nrows(), vectors.ncols());
            let mut cross_products = Mat::zeros(n_variants, vectors.ncols());
            operator.apply_block(image.as_mut(), Some(cross_products.as_mut()), vectors)?;
            operator.progress.finish(n_variants);
            cross_products
        }
    };
    Ok((pairs, cross_products))
}

pub(super) fn compute_variant_statistics(
    source: &mut dyn VariantBlockSource,
    block_capacity: usize,
    progress: &StageProgress,
) -> Result<VariantStatistics, HwePcaError> {
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();
    if let Some(packed) = source.hard_call_packed() {
        let moments = packed
            .all_moments(n_samples, progress)
            .ok_or(HwePcaError::InvalidInput(NOT_IN_PACKED_CALLS))?;
        statistics.push_moments(&moments);
        progress.finish(moments.len());
    } else {
        source.for_each_block(block_capacity, progress, &mut |_, values| {
            statistics.push_calls(values, n_samples);
            Ok(())
        })?;
    }
    if statistics.len() == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS));
    }
    Ok(statistics)
}

/// Negates every component on which the person farthest from zero has a negative coordinate, in the
/// loadings, the sample basis and the scores.
///
/// An eigenvector's sign is arbitrary, so roundoff would pick it: two builds that agree on
/// every eigenvalue to the last digit could hand back a component negated. The people decide and not the
/// loadings, since those have the other sign where a file names a variant's alleles the other way round.
/// Of the people within a millionth of the farthest the first decides, as two that lie equally far on
/// either side differ in their last bits alone.
fn settle_component_signs(loadings: &mut Mat<f64>, basis: &mut Mat<f64>, scores: &mut Mat<f64>) {
    for component in 0..loadings.ncols() {
        let farthest = scores
            .col(component)
            .iter()
            .fold(0.0f64, |farthest, value| farthest.max(value.abs()));
        let decides = |value: &&f64| value.abs() >= farthest * (1.0 - 1e-6);
        if scores
            .col(component)
            .iter()
            .find(decides)
            .is_some_and(|value| *value < 0.0)
        {
            for matrix in [&mut *loadings, &mut *basis, &mut *scores] {
                zip!(matrix.col_mut(component)).for_each(|unzip!(value)| *value = -*value);
            }
        }
    }
}

/// Refuses a model with a component that is only the best estimate available, as nothing
/// in it would tell by how much it is wrong. `allow_unconverged` is for a caller who wants
/// that estimate; the model records `converged: false` all the same.
fn require_converged(found: &FitDiagnostics, allow_unconverged: bool) -> Result<(), HwePcaError> {
    if found.converged || allow_unconverged {
        return Ok(());
    }
    let residual = found.max_relative_residual.map_or_else(
        || "unmeasured".into(),
        |value| format!("{:.1}%", 100.0 * value),
    );
    Err(HwePcaError::Eigen(format!(
        "the eigensolver used its {} passes and the last components are not computed yet: the \
         residual of the worst is {residual} of its variance, and 1% is the most accepted. Allow \
         more with --max-passes, ask for fewer components, or pass --allow-unconverged \
         (FitOptions::allow_unconverged) for the best available estimate, which the model \
         records as converged=false.",
        found.passes
    )))
}

#[cfg(test)]
mod tests;
