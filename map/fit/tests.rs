use super::*;
use crate::map::genotypes::{DenseBlockSource, SampleSubsetSource};
use crate::map::io::GenotypeDataset;
use crate::map::model::HweScaler;
use crate::map::testing::{
    INVARIANT_SAMPLES, INVARIANT_VARIANTS, invariant_fit, silent, synthetic_genotypes,
};
use faer::MatMut;
use std::path::Path;

#[test]
fn components_are_stated_in_a_canonical_sign() {
    let n_samples = 400;
    let n_variants = 120;
    let mut state = 0xBB67_AE85_84CA_A73Bu64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let factors: Vec<[u64; 2]> = (0..n_samples).map(|_| [next() % 3, next() % 3]).collect();
    let mut data = Vec::with_capacity(n_samples * n_variants);
    for variant in 0..n_variants {
        for sample in &factors {
            let call = if next() % 5 == 0 {
                next() % 3
            } else {
                sample[variant % 2]
            };
            data.push(call as f64);
        }
    }
    // The same cohort with every allele coded the other way round: X becomes
    // -X, so every eigenvector comes back negated unless the fit fixes signs.
    let recoded: Vec<f64> = data.iter().map(|&call| 2.0 - call).collect();
    let fit = |values: &[f64]| {
        let mut source =
            DenseBlockSource::new(values, n_samples, n_variants).expect("dense source");
        HwePcaModel::fit_k(&mut source, 3).expect("model fit")
    };
    let model = fit(&data);
    let flipped = fit(&recoded);

    let loadings = model.variant_loadings();
    for component in 0..model.components() {
        let mut pivot = 0.0f64;
        for row in 0..loadings.nrows() {
            if loadings[(row, component)].abs() > pivot.abs() {
                pivot = loadings[(row, component)];
            }
        }
        assert!(pivot > 0.0, "component {component} leads with {pivot}");
        let sigma = model.singular_values()[component];
        for row in 0..model.sample_basis().nrows() {
            assert_eq!(
                model.sample_scores()[(row, component)],
                model.sample_basis()[(row, component)] * sigma,
                "scores and basis must flip together"
            );
        }
    }
    let other = flipped.variant_loadings();
    for component in 0..model.components() {
        for row in 0..loadings.nrows() {
            let expected = loadings[(row, component)];
            assert!(
                (other[(row, component)] - expected).abs() <= 1e-9 * expected.abs().max(1e-6),
                "recoded alleles changed component {component} at variant {row}"
            );
        }
    }
}

#[test]
fn a_negated_component_canonicalizes_to_the_same_bits() {
    // Whatever sign the arithmetic hands back, the stored component is one.
    let loadings = Mat::from_fn(7, 3, |row, col| {
        ((row * 5 + col * 3) % 11) as f64 - 5.0 + 0.25 * col as f64
    });
    let basis = Mat::from_fn(9, 3, |row, col| ((row * 7 + col) % 13) as f64 / 13.0 - 0.5);
    let scores = Mat::from_fn(9, 3, |row, col| basis[(row, col)] * (col + 2) as f64);
    let canonical = |mut loadings: Mat<f64>, mut basis: Mat<f64>, mut scores: Mat<f64>| {
        canonicalize_component_signs(&mut loadings, &mut basis, &mut scores);
        [loadings, basis, scores]
    };
    let reference = canonical(loadings.clone(), basis.clone(), scores.clone());
    for flipped in 0..3 {
        let negate = |mut matrix: Mat<f64>| {
            for row in 0..matrix.nrows() {
                matrix[(row, flipped)] = -matrix[(row, flipped)];
            }
            matrix
        };
        let negated = canonical(
            negate(loadings.clone()),
            negate(basis.clone()),
            negate(scores.clone()),
        );
        for (lhs, rhs) in reference.iter().zip(&negated) {
            for col in 0..lhs.ncols() {
                for row in 0..lhs.nrows() {
                    assert_eq!(
                        lhs[(row, col)].to_bits(),
                        rhs[(row, col)].to_bits(),
                        "component {flipped} negated: entry ({row}, {col})"
                    );
                }
            }
        }
    }

    // A tie in magnitude goes to the lowest variant index.
    let mut tied = Mat::from_fn(4, 1, |row, _| [0.5, -2.0, 2.0, 1.0][row]);
    let mut tied_basis = Mat::from_fn(2, 1, |row, _| [1.0, -1.0][row]);
    let mut tied_scores = tied_basis.clone();
    canonicalize_component_signs(&mut tied, &mut tied_basis, &mut tied_scores);
    assert_eq!(
        tied[(1, 0)],
        2.0,
        "the first largest entry is made positive"
    );
    assert_eq!(tied[(2, 0)], -2.0);
    assert_eq!(
        tied_basis[(0, 0)],
        -1.0,
        "the basis flips with its loadings"
    );
    assert_eq!(tied_scores[(1, 0)], 1.0, "the scores flip with their basis");
}

#[test]
fn fit_does_not_depend_on_the_thread_count() {
    // Past the dense reference size, so the solve streams tiles through the
    // covariance operator, and wide enough that its products split into
    // several row leaves.
    let n_samples = 10_000;
    let n_variants = 160;
    let mut state = 0x6A09_E667_F3BC_C909u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let factors: Vec<[u64; 3]> = (0..n_samples)
        .map(|_| [next() % 3, next() % 3, next() % 3])
        .collect();
    let mut data = Vec::with_capacity(n_samples * n_variants);
    for variant in 0..n_variants {
        let axis = variant % 3;
        for sample in &factors {
            let call = if next() % 4 == 0 {
                next() % 3
            } else {
                sample[axis]
            };
            data.push(call as f64);
        }
    }
    let options = FitOptions {
        allow_unconverged: true,
        ..FitOptions::default()
    };
    let fit_with = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
            .install(|| {
                let mut source =
                    DenseBlockSource::new(&data, n_samples, n_variants).expect("dense source");
                let model = HwePcaModel::fit(&mut source, 3, &options).expect("model fit");
                serde_json::to_string(&model).expect("serialize model")
            })
    };

    let serial = fit_with(1);
    for threads in [2, 3, 8] {
        assert!(
            fit_with(threads) == serial,
            "the model fitted at {threads} threads differs from the 1-thread model"
        );
    }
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
    let refusal = require_converged(Some(&unconverged), false)
        .expect_err("a component that is not computed must not become a model by default")
        .to_string();
    for part in ["--allow-unconverged", "24 passes", "3.5%"] {
        assert!(refusal.contains(part), "no {part:?} in: {refusal}");
    }
    require_converged(Some(&unconverged), true)
        .expect("the opt-in exists so that a best-effort fit can be accepted deliberately");

    // Components that are not determined one by one are no reason to refuse.
    let converged = FitDiagnostics {
        converged: true,
        ..unconverged
    };
    require_converged(Some(&converged), false).expect("every component is computed");
    require_converged(None, false).expect("no record is not a refusal");

    assert!(
        !FitOptions::default().allow_unconverged,
        "refusing is the default the whole gate depends on"
    );
}

#[test]
fn negative_eigenvalues_do_not_produce_nan_scores() {
    let n_samples = 3;
    let eigenpairs = Eigenpairs {
        values: vec![-1.0e-12, 0.5],
        vectors: Mat::from_fn(n_samples, 2, |row, col| if row == col { 1.0 } else { 0.0 }),
        diagnostics: None,
        factor_products: None,
    };

    let (singular_values, scores) = build_sample_scores(n_samples, &eigenpairs);

    assert_eq!(singular_values.len(), 2);
    assert!(singular_values.iter().all(|value| value.is_finite()));
    for row in 0..scores.nrows() {
        for col in 0..scores.ncols() {
            assert!(scores[(row, col)].is_finite());
        }
    }

    assert_eq!(singular_values[0], 0.0);
    for row in 0..scores.nrows() {
        assert_eq!(scores[(row, 0)], 0.0);
    }
}

pub(super) fn covariance_operator<S>(
    source: &mut S,
    block_capacity: usize,
    scaler: HweScaler,
) -> StandardizedCovarianceOp<'_, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    StandardizedCovarianceOp::new(
        source,
        block_capacity,
        block_capacity,
        scaler,
        None,
        silent(),
    )
}

#[test]
fn subset_fit_matches_a_fit_on_the_pre_subset_matrix() {
    const N_SAMPLES: usize = 12;
    const N_VARIANTS: usize = 40;
    const COMPONENTS: usize = 3;
    let keep: [usize; 7] = [0, 2, 3, 5, 8, 9, 11];

    let full = synthetic_genotypes(N_SAMPLES, N_VARIANTS);

    // What a caller would otherwise have to materialize with plink2 first.
    let mut pre_subset = Vec::with_capacity(keep.len() * N_VARIANTS);
    for variant in 0..N_VARIANTS {
        for &row in keep.iter() {
            pre_subset.push(full[variant * N_SAMPLES + row]);
        }
    }

    let mut subset_source = SampleSubsetSource::new(
        DenseBlockSource::new(&full, N_SAMPLES, N_VARIANTS).expect("dense source"),
        keep.to_vec(),
    )
    .expect("subset source");
    let subset_model =
        HwePcaModel::fit_k(&mut subset_source, COMPONENTS).expect("subset fit succeeds");

    let mut reference_source =
        DenseBlockSource::new(&pre_subset, keep.len(), N_VARIANTS).expect("dense source");
    let reference_model =
        HwePcaModel::fit_k(&mut reference_source, COMPONENTS).expect("reference fit succeeds");

    assert_eq!(subset_model.n_samples(), keep.len());
    assert_eq!(subset_model.components(), reference_model.components());

    for (subset, reference) in subset_model
        .explained_variance()
        .iter()
        .zip(reference_model.explained_variance())
    {
        assert!(
            (subset - reference).abs() <= 1e-10 * reference.abs().max(1.0),
            "eigenvalues diverged: {subset} vs {reference}"
        );
    }

    // Scores are compared per component up to an overall sign, which is the
    // only freedom an eigenvector has.
    let subset_scores = subset_model.sample_scores();
    let reference_scores = reference_model.sample_scores();
    assert_eq!(subset_scores.nrows(), reference_scores.nrows());
    for component in 0..subset_model.components() {
        let mut max_delta = f64::INFINITY;
        for sign in [1.0f64, -1.0] {
            let delta = (0..subset_scores.nrows())
                .map(|row| {
                    (subset_scores[(row, component)] - sign * reference_scores[(row, component)])
                        .abs()
                })
                .fold(0.0f64, f64::max);
            max_delta = max_delta.min(delta);
        }
        assert!(
            max_delta <= 1e-8,
            "component {component} scores diverged by {max_delta}"
        );
    }
}

/// Rebuilds the standardized matrix the fit decomposed, from the same
/// deterministic genotypes and through the model's own scaler, so both sides
/// of every comparison below mean the same X.
fn standardized_matrix(model: &HwePcaModel) -> Vec<f64> {
    let mut standardized = synthetic_genotypes(INVARIANT_SAMPLES, INVARIANT_VARIANTS);
    {
        let mut block = MatMut::from_column_major_slice_mut(
            &mut standardized,
            INVARIANT_SAMPLES,
            INVARIANT_VARIANTS,
        );
        model
            .scaler()
            .standardize_block(block.as_mut(), 0..INVARIANT_VARIANTS, Par::Seq);
    }
    standardized
}

/// `VᵀV = I` — off-diagonals included.
///
/// This is the assertion the old fit could not have passed. Normalizing each
/// loading column to unit length, which is what it did, constrains only the
/// diagonal and says nothing whatever about the rest of the matrix; a doc
/// comment there called the result "Euclidean orthonormality", which column
/// normalization does not give you. It holds now because `V = B·Σ⁻¹` for a
/// `B` already rotated into the eigenbasis of `BᵀB`, so the off-diagonals are
/// zero by construction rather than by hope.
#[test]
fn variant_loadings_are_orthonormal_not_merely_unit_length() {
    let model = invariant_fit();
    let loadings = model.variant_loadings();
    let components = model.components();
    assert!(components > 0);

    for left in 0..components {
        for right in 0..components {
            let dot: f64 = (0..loadings.nrows())
                .map(|row| loadings[(row, left)] * loadings[(row, right)])
                .sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1.0e-9,
                "VᵀV[{left},{right}] = {dot}, expected {expected}"
            );
        }
    }
}

/// `UᵀU = I`. The rotation is orthogonal, so it cannot have cost the sample
/// basis the orthonormality the eigensolver handed it.
#[test]
fn sample_basis_stays_orthonormal_through_the_rotation() {
    let model = invariant_fit();
    let basis = model.sample_basis();
    let components = model.components();
    assert_eq!(basis.nrows(), INVARIANT_SAMPLES);

    for left in 0..components {
        for right in 0..components {
            let dot: f64 = (0..basis.nrows())
                .map(|row| basis[(row, left)] * basis[(row, right)])
                .sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1.0e-9,
                "UᵀU[{left},{right}] = {dot}, expected {expected}"
            );
        }
    }
}

/// `λ_i = σ_i²/(n−1)` for every retained component.
///
/// The rescaling this replaced multiplied the singular values by a per-column
/// norm and left the eigenvalues untouched, which is exactly how the model
/// ended up needing two different accessors for "the singular values". One
/// set now, and it satisfies the identity the other set existed to satisfy.
#[test]
fn eigenvalues_and_singular_values_describe_one_decomposition() {
    let model = invariant_fit();
    let scale = (model.n_samples() - 1) as f64;
    assert_eq!(model.singular_values().len(), model.components());
    assert_eq!(model.explained_variance().len(), model.components());

    for (idx, (&lambda, &sigma)) in model
        .explained_variance()
        .iter()
        .zip(model.singular_values().iter())
        .enumerate()
    {
        let implied = sigma * sigma / scale;
        assert!(
            (implied - lambda).abs() <= 1.0e-12 * lambda.abs().max(1.0),
            "component {idx}: λ = {lambda} but σ²/(n−1) = {implied}"
        );
    }
}

/// `Xᵀ·U = V·Σ`: the loadings really are the variant cross-products divided
/// by the singular values.
///
/// The right-hand side comes from the model; the left is multiplied out here
/// from the genotypes, so this ties the stored pieces to the data rather than
/// only to each other. It holds at any rank, unlike the reconstruction below.
#[test]
fn loadings_scale_back_to_the_variant_cross_products() {
    let model = invariant_fit();
    let standardized = standardized_matrix(&model);
    let basis = model.sample_basis();
    let loadings = model.variant_loadings();

    for variant in 0..INVARIANT_VARIANTS {
        for component in 0..model.components() {
            let cross: f64 = (0..INVARIANT_SAMPLES)
                .map(|sample| {
                    let entry = standardized[variant * INVARIANT_SAMPLES + sample];
                    entry * basis[(sample, component)]
                })
                .sum();
            let stored = loadings[(variant, component)] * model.singular_values()[component];
            assert!(
                (cross - stored).abs() <= 1.0e-9 * cross.abs().max(1.0),
                "variant {variant}, component {component}: XᵀU = {cross} but V·Σ = {stored}"
            );
        }
    }
}

/// `U·Σ·Vᵀ = X`. With every component retained there is no residual left for
/// the truncation to hide in, so scores, loadings and singular values have to
/// reproduce the standardized matrix they were derived from, entry by entry.
#[test]
fn scores_and_loadings_reconstruct_the_standardized_matrix() {
    let model = invariant_fit();
    assert_eq!(
        model.components(),
        INVARIANT_SAMPLES - 1,
        "reconstruction is only an equality when the fit spans the whole row space"
    );

    let standardized = standardized_matrix(&model);
    let scores = model.sample_scores();
    let loadings = model.variant_loadings();

    for variant in 0..INVARIANT_VARIANTS {
        for sample in 0..INVARIANT_SAMPLES {
            let reconstructed: f64 = (0..model.components())
                .map(|component| scores[(sample, component)] * loadings[(variant, component)])
                .sum();
            let expected = standardized[variant * INVARIANT_SAMPLES + sample];
            assert!(
                (reconstructed - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
                "X[{sample},{variant}] reconstructed as {reconstructed}, expected {expected}"
            );
        }
    }
}

/// `Xᵀ·U = V·Σ` and `VᵀV = I` on the matrix-free route.
///
/// The fits above are small enough for their covariance to be formed, and
/// `B = Xᵀ·U` comes from a loadings pass there. Here the solver hands `B` back
/// assembled from the images its own passes formed, so the same identities
/// are checked against a product multiplied out from the genotypes.
#[test]
fn matrix_free_loadings_are_the_variant_cross_products() {
    const SAMPLES: usize = 800;
    const VARIANTS: usize = 120;
    const COMPONENTS: usize = 3;
    assert!(!forms_covariance(SAMPLES, COMPONENTS, usize::MAX));

    let data = synthetic_genotypes(SAMPLES, VARIANTS);
    let mut source = DenseBlockSource::new(&data, SAMPLES, VARIANTS).expect("dense source");
    // Unstructured genotypes need not converge; the identities hold at any
    // iterate, which is what makes them the right check.
    let options = FitOptions {
        allow_unconverged: true,
        ..FitOptions::default()
    };
    let model = HwePcaModel::fit(&mut source, COMPONENTS, &options).expect("fit succeeds");
    let components = model.components();
    assert!(components > 0);

    let mut standardized = data.clone();
    {
        let mut block = MatMut::from_column_major_slice_mut(&mut standardized, SAMPLES, VARIANTS);
        model
            .scaler()
            .standardize_block(block.as_mut(), 0..VARIANTS, Par::Seq);
    }
    let basis = model.sample_basis();
    let loadings = model.variant_loadings();

    for variant in 0..VARIANTS {
        for component in 0..components {
            let cross: f64 = (0..SAMPLES)
                .map(|sample| standardized[variant * SAMPLES + sample] * basis[(sample, component)])
                .sum();
            let stored = loadings[(variant, component)] * model.singular_values()[component];
            assert!(
                (cross - stored).abs() <= 1.0e-9 * cross.abs().max(1.0),
                "variant {variant}, component {component}: XᵀU = {cross} but V·Σ = {stored}"
            );
        }
    }

    for left in 0..components {
        for right in 0..components {
            let dot: f64 = (0..VARIANTS)
                .map(|row| loadings[(row, left)] * loadings[(row, right)])
                .sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1.0e-9,
                "VᵀV[{left},{right}] = {dot}, expected {expected}"
            );
        }
    }
}

const MAX_TEST_VARIANTS: usize = 32;
const MAX_TEST_SAMPLES: usize = 8;
const TEST_COMPONENTS: usize = 4;

struct LimitedBlockSource<T> {
    inner: T,
    sample_limit: usize,
    variant_limit: usize,
    remaining_variants: usize,
    inner_samples: usize,
    scratch: Vec<f64>,
}

impl<T> LimitedBlockSource<T>
where
    T: VariantBlockSource,
{
    fn new(inner: T, max_samples: usize, max_variants: usize) -> Self {
        let inner_samples = inner.n_samples();
        let inner_variants = inner.n_variants();
        let sample_limit = max_samples.max(2).min(inner_samples);
        let variant_limit = if inner_variants == 0 {
            max_variants.max(1)
        } else {
            max_variants.max(1).min(inner_variants)
        };
        let scratch = vec![0.0; inner_samples * variant_limit];
        Self {
            inner,
            sample_limit,
            variant_limit,
            remaining_variants: variant_limit,
            inner_samples,
            scratch,
        }
    }
}

impl<T> VariantBlockSource for LimitedBlockSource<T>
where
    T: VariantBlockSource,
{
    type Error = T::Error;

    fn n_samples(&self) -> usize {
        self.sample_limit
    }

    fn n_variants(&self) -> usize {
        self.variant_limit
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.inner.reset()?;
        self.remaining_variants = self.variant_limit;
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if self.remaining_variants == 0 {
            return Ok(0);
        }

        let request = max_variants.min(self.remaining_variants);
        if request == 0 {
            return Ok(0);
        }

        let inner_len = self.inner_samples * request;
        let read = self
            .inner
            .next_block_into(request, &mut self.scratch[..inner_len])?;
        let consumed = read.min(self.remaining_variants);
        self.remaining_variants -= consumed;

        let samples = self.sample_limit;
        for variant_idx in 0..read {
            let inner_offset = variant_idx * self.inner_samples;
            let outer_offset = variant_idx * samples;
            let src = &self.scratch[inner_offset..inner_offset + samples];
            let dst = &mut storage[outer_offset..outer_offset + samples];
            dst.copy_from_slice(src);
        }

        Ok(read)
    }
}

/// Serves `object` at `/name`: HEAD, a whole-object GET, and a `Range: bytes=`
/// GET, over any number of keep-alive connections.
fn serve_http_object(object: Vec<u8>, name: &str) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/{name}", listener.local_addr().unwrap());
    let object = Arc::new(object);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let object = Arc::clone(&object);
            std::thread::spawn(move || serve_connection(stream, &object));
        }
    });
    url
}

fn serve_connection(stream: std::net::TcpStream, object: &[u8]) {
    use std::io::{BufRead, Write};

    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = std::io::BufReader::new(stream);
    let last = object.len().saturating_sub(1);
    loop {
        let mut request = String::new();
        if reader.read_line(&mut request).unwrap_or(0) == 0 {
            return;
        }
        let mut range = None;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                return;
            }
            if line == "\r\n" {
                break;
            }
            if let Some(bounds) = line.to_ascii_lowercase().strip_prefix("range: bytes=")
                && let Some((start, end)) = bounds.trim().split_once('-')
            {
                let end = end.parse().unwrap_or(last).min(last);
                range = Some((start.parse().unwrap_or(0).min(end), end));
            }
        }
        let len = object.len();
        let (head, body) = if request.starts_with("HEAD") {
            (
                format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n"),
                &object[..0],
            )
        } else if let Some((start, end)) = range {
            (
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{len}\r\nContent-Length: {}\r\n\r\n",
                    end - start + 1
                ),
                &object[start..=end],
            )
        } else {
            (
                format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n"),
                object,
            )
        };
        if writer
            .write_all(head.as_bytes())
            .and_then(|()| writer.write_all(body))
            .is_err()
        {
            return;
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

    let dataset = GenotypeDataset::open(&fixture, None).expect("the fileset");
    for components in [3, 6] {
        let mut source = dataset.block_source().expect("its genotypes");
        let model = HwePcaModel::fit_k(&mut source, components).expect("a fit");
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

/// Streams a bgzipped VCF over HTTP from a local server. It used to fetch
/// raw.githubusercontent.com, and failed whenever a runner could not resolve it.
#[test]
fn fit_hwe_pca_from_http_vcf_stream() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata/xy_sex.vcf.gz");
    let object = std::fs::read(&fixture)
        .unwrap_or_else(|err| panic!("Failed to read {}: {err}", fixture.display()));
    let url = serve_http_object(object, "xy_sex.vcf.gz");
    let dataset = GenotypeDataset::open(Path::new(&url), None)
        .unwrap_or_else(|err| panic!("Failed to open dataset: {err}"));

    let block_source = dataset
        .block_source()
        .unwrap_or_else(|err| panic!("Failed to create block source: {err}"));

    let mut limited_source =
        LimitedBlockSource::new(block_source, MAX_TEST_SAMPLES, MAX_TEST_VARIANTS);
    let expected_variants = limited_source.n_variants();
    let expected_samples = limited_source.n_samples();

    let model = HwePcaModel::fit_k(&mut limited_source, TEST_COMPONENTS)
        .unwrap_or_else(|err| panic!("Failed to fit PCA model: {err}"));

    assert_eq!(expected_samples, model.n_samples());
    assert_eq!(expected_variants, model.n_variants());
    assert!(model.components() > 0);
}
