use super::*;
use crate::map::fit::FitOptions;
use crate::map::fit::budget::forms_covariance;
use crate::map::fit::compute_variant_statistics;
use crate::map::fit::covariance::statistics_and_covariance;
use crate::map::fit::tests::covariance_operator;
use crate::map::genotypes::DenseBlockSource;
use crate::map::model::HwePcaModel;
use crate::map::partitioned::gram_rows;
use crate::map::progress::Progress;
use crate::map::testing::{
    DirectPackedSource, scaler_of, silent, structured_genotypes, synthetic_genotypes,
};

/// With more samples than variants a packed source is solved on the variant side and
/// lifted. The Krylov spaces of both sides exhaust the rank here, so both answers are exact
/// to roundoff: the same eigenvalues, the same span, and `Xᵀ·u` for the vectors returned.
#[test]
fn the_variant_side_gives_the_components_of_the_sample_side() {
    const N_SAMPLES: usize = 1_537;
    const N_VARIANTS: usize = 23;
    const COMPONENTS: usize = 4;
    let mut data = synthetic_genotypes(N_SAMPLES, N_VARIANTS);
    for value in data.iter_mut().skip(7).step_by(31) {
        *value = f64::NAN;
    }
    let scaler = scaler_of(&data, N_SAMPLES);
    let mut dense = DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("source");
    let mut direct = DirectPackedSource::new(&data, N_SAMPLES, N_VARIANTS);
    let mut decoded = covariance_operator(&mut dense, N_VARIANTS, &scaler);
    let mut packed = covariance_operator(&mut direct, N_VARIANTS, &scaler);
    assert!(!decoded.multiplies_in_either_order() && packed.multiplies_in_either_order());

    let samples = streamed_components(&mut decoded, COMPONENTS, None).expect("sample side");
    let variants = streamed_components(&mut packed, COMPONENTS, None).expect("variant side");
    assert_eq!((samples.values.len(), variants.values.len()), (4, 4));
    for (left, right) in samples.values.iter().zip(&variants.values) {
        assert!((left / right - 1.0).abs() <= 1.0e-9, "{left} and {right}");
    }

    let mut overlap = Mat::<f64>::zeros(COMPONENTS, COMPONENTS);
    gram_rows(
        overlap.as_mut(),
        variants.vectors.as_ref(),
        samples.vectors.as_ref(),
    );
    let mut outside = samples.vectors.clone();
    mul_rows(
        outside.as_mut(),
        Accum::Add,
        variants.vectors.as_ref(),
        overlap.as_ref(),
        -1.0,
    );
    let sine = outside.as_ref().norm_l2();
    assert!(sine <= 1.0e-8, "the spans differ by {sine:.1e}");

    let mut image = Mat::<f64>::zeros(N_SAMPLES, COMPONENTS);
    let mut expected = Mat::<f64>::zeros(N_VARIANTS, COMPONENTS);
    decoded
        .apply_block(
            image.as_mut(),
            Some(expected.as_mut()),
            variants.vectors.as_ref(),
        )
        .expect("tile product");
    let lifted = variants.factor_products.expect("the lift forms them");
    let off = (&lifted - &expected).as_ref().norm_l2() / expected.as_ref().norm_l2();
    assert!(off <= 1.0e-9, "the cross-products are {off:.1e} off");
}

/// What the first pass shows of the squares behind the last axis, on the side of the people
/// and on that of the variants, against every entry of the covariance. The three axes of
/// these people have over a hundred times as much, and twelve random directions leave an error of
/// about 3%.
#[test]
fn the_squares_behind_the_last_axis_are_seen_from_both_sides() {
    const N_SAMPLES: usize = 900;
    const N_VARIANTS: usize = 400;
    const COMPONENTS: usize = 4;
    let data = structured_genotypes(N_SAMPLES, N_VARIANTS, 3);
    let mut dense = DenseBlockSource::new(&data, N_SAMPLES, N_VARIANTS).expect("source");
    let (statistics, covariance) =
        statistics_and_covariance(&mut dense, 64, Progress::Silent, N_VARIANTS, None)
            .expect("covariance");
    let formed = formed_components(covariance, COMPONENTS, None).expect("formed");
    let mut direct = DirectPackedSource::new(&data, N_SAMPLES, N_VARIANTS);
    let mut decoded = covariance_operator(&mut dense, 64, &statistics.scaler);
    let mut packed = covariance_operator(&mut direct, 64, &statistics.scaler);
    assert!(!decoded.multiplies_in_either_order() && packed.multiplies_in_either_order());
    let people = streamed_components(&mut decoded, COMPONENTS, None).expect("sample side");
    let variants = streamed_components(&mut packed, COMPONENTS, None).expect("variant side");
    for (side, found) in [("people", people), ("variants", variants)] {
        let share = found.squares_behind / formed.squares_behind;
        assert!((share - 1.0).abs() < 0.12, "from the {side}: {share}");
    }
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
            let model =
                HwePcaModel::fit(&mut source, requested, FitOptions::default()).expect("a fit");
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
    let (statistics, mut covariance) =
        statistics_and_covariance(&mut source, 64, Progress::Silent, N_VARIANTS, None)
            .expect("covariance");
    let mut operator = covariance_operator(&mut source, 64, &statistics.scaler);
    for components in [3, 8] {
        let params = solver_params(components, N_SAMPLES, None);
        let a = block_krylov_eigen(&mut covariance, components, params).expect("formed");
        let b = block_krylov_eigen(&mut operator, components, params).expect("streamed");
        let [of_a, of_b] = [a.diagnostics, b.diagnostics];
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
    let statistics = compute_variant_statistics(&mut source, 8, &silent())
        .expect("the first traversal succeeds");
    let mut operator = covariance_operator(&mut source, 8, &statistics.scaler);
    let error = streamed_components(&mut operator, 3, None)
        .err()
        .expect("the second traversal fails");
    assert!(
        matches!(&error, HwePcaError::Source(_))
            && error.to_string().contains("the disk went away"),
        "{error}"
    );
}
