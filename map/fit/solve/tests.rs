use super::*;
use crate::map::fit::budget::forms_covariance;
use crate::map::fit::compute_variant_statistics;
use crate::map::fit::covariance::compute_stats_and_covariance_blockwise;
use crate::map::fit::tests::covariance_operator;
use crate::map::genotypes::DenseBlockSource;
use crate::map::model::HwePcaModel;
use crate::map::partitioned::gram_rows;
use crate::map::progress::Progress;
use crate::map::testing::{DirectPackedSource, scaler_of, silent, synthetic_genotypes};

/// With more samples than variants a packed source is solved on the variant
/// side and lifted. Its eigenvalues, the span of its sample vectors, and its
/// cross-products `Xᵀ·u` must match the sample-side solve of the tile path.
/// Both Krylov spaces exhaust the rank here, so both answers are exact to
/// roundoff.
#[test]
fn variant_side_eigenpairs_match_the_sample_side_solve() {
    const N_SAMPLES: usize = 1_537;
    const N_VARIANTS: usize = 23;
    const COMPONENTS: usize = 4;

    let mut data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    for (index, value) in data.iter_mut().enumerate() {
        if index % 31 == 7 {
            *value = f64::NAN;
        }
    }
    let scaler = scaler_of(&data, N_SAMPLES);

    let mut general_source =
        DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("general source");
    let general = covariance_operator(&mut general_source, N_VARIANTS, scaler.clone());
    let mut direct = DirectPackedSource::new(&data, N_SAMPLES, N_VARIANTS);
    let packed = covariance_operator(&mut direct, N_VARIANTS, scaler);
    assert!(!general.packed_gram_available());
    assert!(packed.packed_gram_available());

    let sample_side = compute_covariance_eigenpairs(&general, Par::Seq, COMPONENTS, None)
        .expect("sample-side solve");
    let variant_side = compute_covariance_eigenpairs(&packed, Par::Seq, COMPONENTS, None)
        .expect("variant-side solve");

    assert_eq!(sample_side.values.len(), COMPONENTS);
    assert_eq!(variant_side.values.len(), COMPONENTS);
    for (component, (&expected, &actual)) in sample_side
        .values
        .iter()
        .zip(&variant_side.values)
        .enumerate()
    {
        assert!(
            (expected - actual).abs() <= 1.0e-9 * expected.abs(),
            "eigenvalue {component}: sample side {expected}, variant side {actual}"
        );
    }

    let mut overlap = Mat::<f64>::zeros(COMPONENTS, COMPONENTS);
    gram_rows(
        overlap.as_mut(),
        variant_side.vectors.as_ref(),
        sample_side.vectors.as_ref(),
    );
    let mut residual = sample_side.vectors.clone();
    mul_rows(
        residual.as_mut(),
        Accum::Add,
        variant_side.vectors.as_ref(),
        overlap.as_ref(),
        -1.0,
    );
    let sine = residual.as_ref().norm_l2();
    assert!(
        sine <= 1.0e-8,
        "the sample and variant sides span different subspaces: residual {sine}"
    );

    let cross_products = variant_side
        .factor_products
        .as_ref()
        .expect("the variant side lifts its cross-products");
    let mut discarded = Mat::<f64>::zeros(N_SAMPLES, COMPONENTS);
    let mut expected = Mat::<f64>::zeros(N_VARIANTS, COMPONENTS);
    general
        .apply_with_factor(
            discarded.as_mut(),
            Some(expected.as_mut()),
            variant_side.vectors.as_ref(),
            Par::Seq,
        )
        .expect("tile product");
    let mut magnitude = 0.0f64;
    let mut max_diff = 0.0f64;
    for col in 0..COMPONENTS {
        for row in 0..N_VARIANTS {
            magnitude = magnitude.max(expected[(row, col)].abs());
            max_diff = max_diff.max((expected[(row, col)] - cross_products[(row, col)]).abs());
        }
    }
    assert!(
        max_diff <= 1.0e-9 * magnitude,
        "cross-products differ from Xᵀ·u by {max_diff} (magnitude {magnitude})"
    );
}

/// Three populations of equal size, each with the same number of variants of its own:
/// two axes with the same eigenvalue, and nothing behind them.
fn three_populations(n_samples: usize) -> Vec<f64> {
    (0..30)
        .flat_map(|variant| (0..n_samples).map(move |sample| (variant, sample)))
        .map(|(variant, sample)| f64::from(u8::from(sample % 3 == variant % 3)) * 2.0)
        .collect()
}

/// The first of two axes that are alike is given, and so are both, and the model says
/// that neither is determined, whether the covariance is formed or not.
#[test]
fn axes_that_are_alike_are_given_and_marked_at_every_size() {
    for (n_samples, formed) in [(6, true), (300, true), (900, false)] {
        assert_eq!(forms_covariance(n_samples, 1, usize::MAX), formed);
        let data = three_populations(n_samples);
        // Five are asked for, and there are two.
        for (requested, given) in [(1, 1), (2, 2), (5, 2)] {
            let mut source = DenseBlockSource::new(&data, n_samples, 30).expect("source");
            let model = HwePcaModel::fit_k(&mut source, requested).expect("a fit");
            assert_eq!(model.components(), given, "{n_samples}");
            let found = model.fit_diagnostics().expect("diagnostics");
            assert_eq!(found.determined, Some(0), "{n_samples}: {found:?}");
            assert!(
                found
                    .max_relative_residual
                    .is_some_and(|worst| worst <= 1.0e-6)
            );
            let variances = model.explained_variance();
            for variance in variances {
                assert!(
                    (variance / variances[0] - 1.0).abs() < 1.0e-9,
                    "{variances:?}"
                );
            }
        }
    }
}

/// The same solve either way: as many passes, the same verdict, the same axes. These
/// people have three axes, and eight end in noise.
#[test]
fn forming_the_covariance_changes_no_answer() {
    const N_SAMPLES: usize = 500;
    const N_VARIANTS: usize = 700;
    let noise = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    let data: Vec<f64> = noise
        .iter()
        .enumerate()
        .map(|(index, &call)| {
            let (variant, sample) = (index / N_SAMPLES, index % N_SAMPLES);
            let own = sample % 4 == variant % 7;
            if own && index % 5 < 4 { 2.0 } else { call }
        })
        .collect();
    let mut source = DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("source");
    let (statistics, covariance) = compute_stats_and_covariance_blockwise(
        &mut source,
        64,
        Par::Seq,
        Progress::Silent,
        N_VARIANTS,
        None,
    )
    .expect("covariance");
    let formed = FormedCovariance(covariance);
    let operator = covariance_operator(&mut source, 64, statistics.scaler);
    for components in [3, 8] {
        let params = solver_params(components, N_SAMPLES, None);
        let [a, b] = [
            compute_sample_side_eigenpairs(&formed, components, params).expect("formed"),
            compute_covariance_eigenpairs(&operator, Par::Seq, components, None)
                .expect("from the genotypes"),
        ];
        let [of_a, of_b] = [&a, &b].map(|pairs| pairs.diagnostics.expect("diagnostics"));
        assert_eq!(of_a.passes, of_b.passes);
        assert_eq!(of_a.determined, of_b.determined);
        assert!(of_a.converged && of_b.converged, "{of_a:?}");
        for axis in 0..3 {
            assert!((a.values[axis] / b.values[axis] - 1.0).abs() < 1.0e-12);
            let product: f64 = (0..N_SAMPLES)
                .map(|row| a.vectors[(row, axis)] * b.vectors[(row, axis)])
                .sum();
            assert!(
                (product.abs() - 1.0).abs() < 1.0e-10,
                "axis {axis}: {product}"
            );
        }
    }
}

/// Serves a matrix once, then fails in the middle of the next traversal.
struct FailingSource<'a> {
    inner: DenseBlockSource<'a>,
    traversals: usize,
}

impl VariantBlockSource for FailingSource<'_> {
    type Error = std::io::Error;

    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }

    fn n_variants(&self) -> usize {
        self.inner.n_variants()
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.traversals += 1;
        let Ok(()) = self.inner.reset();
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        let Ok(filled) = self.inner.next_block_into(max_variants.min(3), storage);
        if self.traversals > 1 && filled == 0 {
            return Err(std::io::Error::other("the disk went away"));
        }
        Ok(filled)
    }
}

/// Release builds abort on panic, so a read that fails inside a covariance
/// pass has to come back as an error or it takes the process down.
#[test]
fn a_read_error_inside_a_pass_is_an_error_and_not_a_panic() {
    const N_SAMPLES: usize = 80;
    const N_VARIANTS: usize = 30;
    let data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    let mut source = FailingSource {
        inner: DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("dense source"),
        traversals: 0,
    };
    let statistics = compute_variant_statistics(&mut source, 8, Par::Seq, &silent())
        .expect("the first traversal succeeds");
    let operator = covariance_operator(&mut source, 8, statistics.scaler);
    let error = compute_covariance_eigenpairs(&operator, Par::Seq, 3, None)
        .err()
        .expect("the second traversal fails");
    assert!(
        matches!(&error, HwePcaError::Source(_))
            && error.to_string().contains("the disk went away"),
        "{error}"
    );
}
