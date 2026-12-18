pub(super) mod budget;
mod covariance;
pub mod ld;
mod solve;

use super::blocklanczos::BlockKrylovParams;
use super::genotypes::{NO_VARIANTS, VariantBlockSource, as_columns, for_each_block};
use super::model::{
    FitDiagnostics, HwePcaError, HwePcaModel, VariantStatistics, weighted_standardized_frobenius_sq,
};
use super::partitioned::gram_rows;
use super::progress::{Progress, Stage, StageProgress};
use budget::{
    adaptive_block_capacity, forms_covariance, gram_matrix_budget_bytes, product_chunk_width,
    streaming_tile_budget_bytes,
};
use covariance::{StandardizedCovarianceOp, compute_stats_and_covariance_blockwise};
use faer::{Mat, MatRef, Par, unzip, zip};
use ld::{LdConfig, compute_stats_and_ld_weights};
use solve::{
    Eigenpairs, FormedCovariance, compute_covariance_eigenpairs, compute_sample_side_eigenpairs,
    leading_eigenpairs, rotate_columns, solver_params,
};
use std::error::Error;
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct FitOptions {
    pub ld: Option<LdConfig>,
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
    /// Ceiling on eigensolver genome passes; `None` takes
    /// [`BlockKrylovParams::DEFAULT_MAX_PASSES`].
    pub max_passes: Option<usize>,
    pub progress: Progress,
}

impl HwePcaModel {
    pub fn fit_k<S>(source: &mut S, components: usize) -> Result<Self, HwePcaError>
    where
        S: VariantBlockSource + Send,
        S::Error: Error + Send + Sync + 'static,
    {
        Self::fit(source, components, &FitOptions::default())
    }

    pub fn fit<S>(
        source: &mut S,
        components: usize,
        options: &FitOptions,
    ) -> Result<Self, HwePcaError>
    where
        S: VariantBlockSource + Send,
        S::Error: Error + Send + Sync + 'static,
    {
        let n_samples = source.n_samples();
        let n_variants_hint = source.n_variants();
        let progress = options.progress;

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

        let max_rank = n_samples.saturating_sub(1);
        let target_components = components.min(max_rank);

        // Even streaming must hold one variant in its two decode buffers and
        // projection scratch. Refuse an impossible floor before allocating;
        // choosing a one-variant tile cannot make an exhausted budget safe.
        if source
            .block_storage_samples()
            .checked_mul(3 * std::mem::size_of::<f64>())
            .is_none_or(|bytes| bytes > streaming_tile_budget_bytes())
        {
            return Err(HwePcaError::InvalidInput(
                "PCA memory budget cannot hold one streamed variant; reduce the cohort or increase the memory limit",
            ));
        }

        // Chooses between serial and rayon loops, and nothing else: every faer
        // kernel below runs sequentially or on fixed row leaves, so no answer
        // depends on how many threads there are.
        let par = Par::rayon(rayon::current_num_threads());
        let block_capacity =
            adaptive_block_capacity(source.block_storage_samples(), n_variants_hint);
        let product_chunk = product_chunk_width(source.block_storage_samples());
        let ld_windows = options.ld_windows(n_variants_hint)?;

        // The LD pass comes first and takes every variant's statistics on the
        // way: the scaler and the variant count the fit needs next, which would
        // cost another traversal to compute again to the same bits.
        let (ld_statistics, ld_weights) = match ld_windows {
            Some(windows) => {
                let (statistics, weights) = compute_stats_and_ld_weights(
                    source,
                    block_capacity,
                    windows,
                    n_variants_hint,
                    progress,
                    par,
                )?;
                (Some(statistics), Some(weights))
            }
            None => (None, None),
        };
        let ld_weights_arc = ld_weights
            .as_ref()
            .map(|ld| Arc::<[f64]>::from(ld.weights.as_slice()));

        let (mut decomposition, statistics) =
            if forms_covariance(n_samples, target_components, gram_matrix_budget_bytes()) {
                // The traversal that adds up the covariance takes the statistics on its
                // way, so there is no pass to save by reusing the LD pass's.
                let (statistics, covariance) = compute_stats_and_covariance_blockwise(
                    source,
                    block_capacity,
                    par,
                    progress,
                    n_variants_hint,
                    ld_weights_arc.clone(),
                )?;
                // A pass over a covariance in memory costs next to nothing, so it goes on
                // to where a fit and the projection of its own samples agree to 1e-8.
                let params = BlockKrylovParams {
                    residual_tol: 1.0e-9,
                    ..solver_params(target_components, n_samples, options.max_passes)
                };
                let decomposition = compute_sample_side_eigenpairs(
                    &FormedCovariance(covariance),
                    target_components,
                    params,
                )?;
                (decomposition, statistics)
            } else {
                // Statistics: reused from the LD pass or from the variant
                // filters, computed in a pass of their own when there was neither.
                let statistics = match (ld_statistics, &options.variant_statistics) {
                    (Some(statistics), _) => statistics,
                    (None, Some(statistics)) => {
                        if statistics.len() != n_variants_hint {
                            return Err(HwePcaError::InvalidInput(
                                "precomputed variant statistics do not match the fit source",
                            ));
                        }
                        statistics.clone()
                    }
                    (None, None) => {
                        let stage = progress.start(Stage::AlleleStatistics, n_variants_hint);
                        compute_variant_statistics(source, block_capacity, par, &stage)?
                    }
                };

                let operator = StandardizedCovarianceOp::new(
                    source,
                    block_capacity,
                    product_chunk,
                    statistics.scaler.clone(),
                    ld_weights_arc.clone(),
                    progress.start(Stage::Components, statistics.len()),
                );

                // Run matrix-free eigensolver
                let decomposition = compute_covariance_eigenpairs(
                    &operator,
                    par,
                    target_components,
                    options.max_passes,
                )?;
                operator.progress.finish(statistics.len());

                (decomposition, statistics)
            };

        let VariantStatistics {
            scaler,
            standardized_sums_sq,
        } = statistics;
        let variant_count = standardized_sums_sq.len();
        log::info!("Observed {} variants during PCA fitting", variant_count);

        if decomposition.values.is_empty() {
            return Err(HwePcaError::Eigen(
                "All eigenvalues are numerically zero; increase cohort size or review input data"
                    .into(),
            ));
        }

        // Refuse here, before the loadings pass: everything below is defined
        // relative to a subspace the solver itself declined to certify, and
        // refining it against the genotypes cannot recover what the solve did
        // not find — it only spreads an unmeasured error into more numbers that
        // look finished. Stopping now also saves the work those numbers would
        // have cost.
        require_converged(
            decomposition.diagnostics.as_ref(),
            options.allow_unconverged,
        )?;

        // `B = Xᵀ·U`, the cross-product of each variant with the sample basis the
        // eigensolver returned, and the small `k×k` Gram `BᵀB`, which is
        // `(n−1)·Uᵀ·C·U`: the covariance restricted to the returned subspace,
        // written in that subspace's own coordinates. Every number the model
        // stores is derived from these.
        //
        // The block solver hands `B` back already assembled. Each Ritz vector is
        // a combination of blocks it applied, and each application formed that
        // block's `Xᵀ·Q_i` on the way to `C·Q_i`, so the same coefficients give
        // `Xᵀ·U` without reading a genotype: a pass here would stream the same
        // standardized matrix to recompute it to roundoff. Only a covariance that was
        // formed, or a basis whose images did not fit the Krylov budget, still costs a
        // traversal, which forms `B` and — out of the same blocks — `BᵀB`.
        let mut loadings = match decomposition.factor_products.take() {
            Some(cross_products) => {
                debug_assert_eq!(cross_products.nrows(), variant_count);
                cross_products
            }
            None => {
                let width = decomposition.vectors.ncols();
                let operator = StandardizedCovarianceOp::new(
                    source,
                    block_capacity,
                    product_chunk,
                    scaler.clone(),
                    ld_weights_arc.clone(),
                    progress.start(Stage::Loadings, variant_count),
                );
                let mut image = Mat::zeros(n_samples, width);
                let mut cross_products = Mat::zeros(variant_count, width);
                operator.apply_with_factor(
                    image.as_mut(),
                    Some(cross_products.as_mut()),
                    decomposition.vectors.as_ref(),
                    par,
                )?;
                operator.progress.finish(variant_count);
                cross_products
            }
        };
        let mut restricted_gram = Mat::zeros(loadings.ncols(), loadings.ncols());
        gram_rows(
            restricted_gram.as_mut(),
            loadings.as_ref(),
            loadings.as_ref(),
        );

        // Total variance = trace(covariance) = ‖X‖²_F / (n−1), where X is the
        // standardized (optionally LD-weighted) genotype matrix. Its per-variant
        // squared norms were accumulated during the mandatory allele-statistics
        // traversal, avoiding another scalar scan over every standardized call
        // in the loadings pass.
        let standardized_frobenius_sq =
            weighted_standardized_frobenius_sq(&standardized_sums_sq, ld_weights_arc.as_deref());
        let total_variance = standardized_frobenius_sq / (n_samples - 1) as f64;

        // Rayleigh-Ritz: diagonalize that restricted covariance and rotate the
        // basis onto its eigenvectors.
        //
        // The solve stops at *a* basis for the top subspace, not at the
        // eigenvectors inside it, so `Uᵀ·C·U` is only approximately diagonal on
        // arrival, and its off-diagonal mass is precisely the error. Rotating by its
        // eigenvectors annihilates that mass against the genotypes `B` was formed
        // from, so the eigenvalues, singular values, scores and loadings assembled
        // below all describe one and the same matrix instead of three nearby ones.
        let (eigenvalues, rotation) = leading_eigenpairs(
            restricted_gram.as_ref(),
            ((n_samples - 1) as f64).recip(),
            restricted_gram.ncols(),
        )?;
        if eigenvalues.is_empty() {
            return Err(HwePcaError::Eigen(
                "No component survived the final refinement against the streamed genotypes; \
                 increase cohort size or review input data"
                    .into(),
            ));
        }

        // The rotation refines the pairs the solver produced; it says nothing
        // about how that solve terminated, so its record travels unaltered.
        let diagnostics = decomposition.diagnostics;
        let mut refined = Eigenpairs {
            values: eigenvalues,
            vectors: rotate_columns(decomposition.vectors, rotation.as_ref()),
            diagnostics,
            factor_products: None,
        };
        loadings = rotate_columns(loadings, rotation.as_ref());

        // σ_i = √((n−1)·λ_i) and scores = U·Σ, both read off the refined
        // eigenvalues, so `λ_i = σ_i²/(n−1)` holds for the quantities stored
        // rather than for a canonical set computed on demand beside them.
        let (singular_values, mut sample_scores) = build_sample_scores(n_samples, &refined);

        // V_i = B_i/σ_i. `‖B_i‖² = (n−1)·λ_i = σ_i²` and `B_iᵀ·B_j = 0` off the
        // diagonal, both by construction, because `B` was just rotated into the
        // eigenbasis of `BᵀB`: the columns come out orthonormal, not merely unit
        // length, and there is nothing left for a rescaling pass to fix.
        //
        // The `EIGENVALUE_EPSILON` filter above guarantees `σ_i > 0`; the zero
        // branch is what stops a component that somehow slipped past it from
        // becoming a column of infinities.
        for (column, &sigma) in loadings.col_iter_mut().zip(singular_values.iter()) {
            let inverse = if sigma > 0.0 { sigma.recip() } else { 0.0 };
            zip!(column).for_each(|unzip!(value)| {
                *value *= inverse;
            });
        }

        // An eigenvector's sign is arbitrary, so roundoff picks it: two builds
        // that agree on every eigenvalue and span to the last digit can still
        // hand back a component negated. Let the data pick instead.
        canonicalize_component_signs(&mut loadings, &mut refined.vectors, &mut sample_scores);

        // Euclidean, with no LD weight: 1 to rounding for orthonormal columns, and
        // zero for a component the σ guard zeroed out.
        let component_weighted_norms_sq = compute_component_norms_sq(loadings.as_ref());

        Ok(Self {
            n_samples,
            n_variants: variant_count,
            scaler,
            eigenvalues: refined.values,
            total_variance,
            singular_values,
            sample_basis: refined.vectors,
            sample_scores,
            loadings,
            component_weighted_norms_sq,
            variant_keys: None,
            ld: ld_weights,
            genome_build: None,
            diagnostics: refined.diagnostics,
        })
    }
}

pub(super) fn compute_variant_statistics<S>(
    source: &mut S,
    block_capacity: usize,
    par: Par,
    progress: &StageProgress,
) -> Result<VariantStatistics, HwePcaError>
where
    S: VariantBlockSource,
    S::Error: Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();
    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;
    if let Some(packed) = source.hard_call_packed() {
        let moments = packed
            .all_moments(n_samples, progress)
            .ok_or(HwePcaError::InvalidInput(
                "packed hard-call source contains an invalid variant selection",
            ))?;
        statistics.push_moments(&moments);
        progress.finish(moments.len());
    } else {
        for_each_block(source, block_capacity, progress, |_, values| {
            statistics.push_block(as_columns(values, n_samples).as_ref(), par);
            Ok(())
        })?;
    }
    if statistics.len() == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS));
    }
    Ok(statistics)
}

fn build_sample_scores(n_samples: usize, decomposition: &Eigenpairs) -> (Vec<f64>, Mat<f64>) {
    let mut singular_values = Vec::with_capacity(decomposition.values.len());
    let mut sample_scores = decomposition.vectors.clone();

    for (&lambda, mut column) in decomposition
        .values
        .iter()
        .zip(sample_scores.col_iter_mut())
    {
        let scaled = (n_samples - 1) as f64 * lambda;
        let sigma = if scaled > 0.0 { scaled.sqrt() } else { 0.0 };
        singular_values.push(sigma);
        zip!(&mut column).for_each(|unzip!(value)| {
            *value *= sigma;
        });
    }

    (singular_values, sample_scores)
}

/// Negates every component whose largest-magnitude loading is negative (the
/// first such entry on a tie), in the loadings, the sample basis and the scores
/// together, so each model states its components in one sign.
fn canonicalize_component_signs(
    loadings: &mut Mat<f64>,
    basis: &mut Mat<f64>,
    scores: &mut Mat<f64>,
) {
    for component in 0..loadings.ncols() {
        let mut pivot = 0.0f64;
        zip!(loadings.col(component)).for_each(|unzip!(value)| {
            if value.abs() > pivot.abs() {
                pivot = *value;
            }
        });
        if pivot >= 0.0 {
            continue;
        }
        for matrix in [&mut *loadings, &mut *basis, &mut *scores] {
            if component < matrix.ncols() {
                zip!(matrix.col_mut(component)).for_each(|unzip!(value)| *value = -*value);
            }
        }
    }
}

fn compute_component_norms_sq(loadings: MatRef<'_, f64>) -> Vec<f64> {
    let n_components = loadings.ncols();
    let mut norms_sq = vec![0.0f64; n_components];

    for component in 0..n_components {
        let column_ref = loadings.col(component);
        let mut sum = 0.0f64;
        let mut compensation = 0.0f64;

        zip!(column_ref).for_each(|unzip!(value)| {
            let square = *value * *value;
            let y = square - compensation;
            let t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
        });

        let sum = if sum.is_finite() && sum >= 0.0 {
            sum
        } else {
            0.0
        };
        norms_sq[component] = sum;
    }

    norms_sq
}

/// Gate between a solve's termination record and a model built on it.
///
/// `converged: false` means that some component is the best estimate available and not
/// a computed answer, and there is no way to tell from the artifact by how much it is
/// wrong — so by default it does not become an artifact. `allow_unconverged` is the
/// deliberate exception for a caller who wants the estimate anyway; it suppresses only
/// the refusal, never the record.
///
/// `None` diagnostics are not a refusal: they come from the degenerate exits
/// that return no eigenpairs at all, which the caller rejects on its own terms.
fn require_converged(
    diagnostics: Option<&FitDiagnostics>,
    allow_unconverged: bool,
) -> Result<(), HwePcaError> {
    let Some(short) = diagnostics.filter(|found| !found.converged && !allow_unconverged) else {
        return Ok(());
    };
    let residual = short.max_relative_residual.map_or_else(
        || "unmeasured".into(),
        |value| format!("{:.1}%", 100.0 * value),
    );
    Err(HwePcaError::Eigen(format!(
        "the eigensolver used its {} passes and the last components are not computed yet: the \
         residual of the worst is {residual} of its variance, and 1% is the most accepted. Allow \
         more with --max-passes, ask for fewer components, or pass --allow-unconverged \
         (FitOptions::allow_unconverged) for the best available estimate, which the model \
         records as converged=false.",
        short.passes
    )))
}

#[cfg(test)]
mod tests;
