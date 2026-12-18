use super::*;
use crate::map::genotypes::DenseBlockSource;
use crate::map::io::GenotypeDataset;
use crate::map::model::HweScaler;
use crate::map::partitioned::mul_rows;
use crate::map::testing::{
    structured_genotypes, synthetic_genotypes, transposed_product, with_threads,
};
use faer::Accum;
use std::path::Path;

/// With every allele counted the other way round `X` becomes `−X`. The people keep their coordinates, and
/// the loadings are negated.
#[test]
fn people_keep_their_coordinates_whichever_allele_is_counted() {
    const PEOPLE: usize = 400;
    const VARIANTS: usize = 120;
    // Two groups of the same calls each, whose people lie equally far on either side of zero.
    let mirrored = (0..PEOPLE * VARIANTS).map(|at| {
        let (variant, group) = (at / PEOPLE, at % PEOPLE % 2);
        if group == variant % 2 { 0.0 } else { (1 + variant % 3 % 2) as f64 }
    });
    for (data, components) in [(structured_genotypes(PEOPLE, VARIANTS, 3), 3), (mirrored.collect(), 1)] {
        let recoded: Vec<f64> = data.iter().map(|&call| 2.0 - call).collect();
        let [model, other] = [&data, &recoded].map(|calls| {
            let mut source = DenseBlockSource::new(calls, PEOPLE, VARIANTS).expect("dense source");
            HwePcaModel::fit(&mut source, components, FitOptions::default()).expect("model fit")
        });
        for (ours, others, sign) in [(&model.sample_scores, &other.sample_scores, 1.0), (&model.loadings, &other.loadings, -1.0)] {
            for (ours, others) in ours.col_iter().zip(others.col_iter()) {
                for (one, other) in ours.iter().zip(others.iter()) {
                    assert!((one - sign * other).abs() <= 1e-9 * (1.0 + one.abs()), "{one} and {other}");
                }
            }
        }
    }

    // A tie goes to the first, whatever the last bits say, and the loadings and the basis turn with the scores.
    let mut loadings = Mat::from_fn(2, 1, |row, _| [0.5, 2.0][row]);
    let mut basis = Mat::from_fn(3, 1, |row, _| [0.5, -1.0, 1.0][row]);
    let mut scores = Mat::from_fn(3, 1, |row, _| [1.5, -3.0, 3.0f64.next_up()][row]);
    settle_component_signs(&mut loadings, &mut basis, &mut scores);
    assert_eq!(
        [loadings[(1, 0)], basis[(1, 0)], scores[(1, 0)]],
        [-2.0, 1.0, 3.0]
    );
}

/// Too many people for a covariance, and enough that products split into several leaves.
#[test]
fn fit_does_not_depend_on_the_thread_count() {
    const PEOPLE: usize = 10_000;
    const VARIANTS: usize = 160;
    let data = structured_genotypes(PEOPLE, VARIANTS, 3);
    let options = FitOptions {
        allow_unconverged: true,
        ..FitOptions::default()
    };
    let [serial, others @ ..] = [1, 2, 3, 8].map(|threads| {
        with_threads(threads, || {
            let mut source = DenseBlockSource::new(&data, PEOPLE, VARIANTS).expect("dense source");
            let model = HwePcaModel::fit(&mut source, 3, options.clone()).expect("model fit");
            serde_json::to_string(&model).expect("serialize model")
        })
    });
    assert!(others.iter().all(|model| *model == serial));
}

#[test]
fn unconverged_solve_is_refused_unless_explicitly_allowed() {
    let unconverged = FitDiagnostics {
        converged: false,
        determined: Some(2),
        passes: 24,
        max_relative_residual: Some(3.5e-2),
        boundary_gap: None,
        restarts: 1,
    };
    let refusal = require_converged(&unconverged, false)
        .expect_err("a component that is not computed must not become a model by default")
        .to_string();
    for part in ["--allow-unconverged", "24 passes", "3.5%"] {
        assert!(refusal.contains(part), "no {part:?} in: {refusal}");
    }
    require_converged(&unconverged, true)
        .expect("the opt-in exists so that a best-effort fit can be accepted deliberately");

    // Components that are not determined one by one are no reason to refuse.
    let converged = FitDiagnostics {
        converged: true,
        ..unconverged
    };
    require_converged(&converged, false).expect("every component is computed");

    assert!(
        !FitOptions::default().allow_unconverged,
        "refusing is the default the whole gate depends on"
    );
}

pub(super) fn covariance_operator<'a>(
    source: &'a mut dyn VariantBlockSource,
    block_capacity: usize,
    scaler: &'a HweScaler,
) -> StandardizedCovarianceOp<'a> {
    StandardizedCovarianceOp::new(source, block_capacity, block_capacity, scaler, None)
}

/// With `X` the standardized genotypes and `U`, `Σ`, `V` the basis, the singular values and the
/// loadings of the model: `UᵀU = I`, `VᵀV = I`, `XᵀU = V·Σ`, `λ = σ²/(n−1)`, and the scores are
/// `U·Σ`. With all of its components, `U·Σ·Vᵀ = X`.
///
/// Once for a covariance formed in memory and a pass for the loadings, and once for images
/// that the solver put together on its way.
#[test]
fn a_model_is_one_decomposition_of_the_standardized_genotypes() {
    for (people, variants, components, formed) in [(9, 40, 8, true), (800, 120, 3, false)] {
        assert_eq!(forms_covariance(people, components, usize::MAX), formed);
        let mut data = synthetic_genotypes(people, variants);
        let mut source = DenseBlockSource::new(&data, people, variants).expect("dense source");
        // Genotypes without structure need not converge, and the identities hold anyway.
        let options = FitOptions {
            allow_unconverged: true,
            ..FitOptions::default()
        };
        let model = HwePcaModel::fit(&mut source, components, options).expect("fit succeeds");
        assert_eq!(model.components(), components);
        model.scaler.standardize(&mut data, people, 0, None);
        let x = Mat::from_fn(people, variants, |row, col| data[col * people + row]);
        let sigma = &model.singular_values;
        let near = |actual: &Mat<f64>, expected: &dyn Fn(usize, usize) -> f64| {
            for col in 0..actual.ncols() {
                for row in 0..actual.nrows() {
                    let off = (actual[(row, col)] - expected(row, col)).abs();
                    assert!(off <= 1.0e-9, "({row}, {col}) is {off:e} off");
                }
            }
        };
        let unit = |row: usize, col: usize| f64::from(u8::from(row == col));
        let (basis, loadings) = (&model.sample_basis, &model.loadings);
        near(&transposed_product(basis, basis), &unit);
        near(&transposed_product(loadings, loadings), &unit);
        let scaled = |row: usize, col: usize| loadings[(row, col)] * sigma[col];
        near(&transposed_product(&x, basis), &scaled);
        near(&model.sample_scores, &|row, col| {
            basis[(row, col)] * sigma[col]
        });
        for (lambda, sigma) in model.eigenvalues.iter().zip(sigma) {
            let implied = sigma * sigma / (people - 1) as f64;
            assert!((implied - lambda).abs() <= 1.0e-12 * lambda.max(1.0));
        }
        if components == people - 1 {
            let mut whole = Mat::zeros(people, variants);
            let scores = model.sample_scores.as_ref();
            mul_rows(
                whole.as_mut(),
                Accum::Replace,
                scores,
                loadings.transpose(),
                1.0,
            );
            near(&whole, &|row, col| x[(row, col)]);
        }
    }
}

/// PLINK 2's exact components of the same fileset are the answer, however many are
/// asked for. PLINK divides its matrix by the variants, a fit by the people less one,
/// and PLINK prints six digits. A residual of 1e-6 of the eigenvalue, where a fit may
/// stop, allows these axes a cosine of 1 - 4e-10.
#[test]
fn components_are_those_of_plink2() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata/pca.bed");
    let numbers = |extension: &str, skipped: usize| -> Vec<Vec<f64>> {
        std::fs::read_to_string(fixture.with_extension(extension))
            .expect("PLINK's output")
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let fields = line.split_whitespace().skip(skipped);
                fields
                    .map(|field| field.parse().expect("a number"))
                    .collect()
            })
            .collect()
    };
    let vectors = numbers("eigenvec", 2);
    let values = numbers("eigenval", 0);
    assert_eq!((vectors.len(), values.len()), (240, 3));

    let dataset = GenotypeDataset::open(&fixture).expect("the fileset");
    for components in [3, 6] {
        let model = HwePcaModel::fit(dataset.source().as_mut(), components, FitOptions::default())
            .expect("a fit");
        let rescale = model.n_variants() as f64 / (model.n_samples() - 1) as f64;
        for axis in 0..3 {
            let (mut product, mut plinks, mut ours) = (0.0, 0.0, 0.0);
            for (person, plink) in vectors.iter().enumerate() {
                let score = model.sample_basis()[(person, axis)];
                product += plink[axis] * score;
                plinks += plink[axis] * plink[axis];
                ours += score * score;
            }
            let cosine = product.abs() / (plinks * ours).sqrt();
            assert!(
                cosine > 1.0 - 1.0e-9,
                "{components} components, axis {axis}: cosine {cosine} with PLINK's"
            );
            let (ours, plink) = (model.explained_variance()[axis], values[axis][0] * rescale);
            assert!(
                (ours / plink - 1.0).abs() < 1.0e-5,
                "{components} components, axis {axis}: eigenvalue {ours}, PLINK's {plink}"
            );
        }
    }
}
