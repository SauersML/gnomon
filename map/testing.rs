use super::fit::compute_variant_statistics;
use super::genotypes::{ChosenPeople, DenseBlockSource, HardCallPacked, VariantBlockSource};
use super::model::{HwePcaModel, HweScaler};
use super::partitioned::gram_rows;
use super::progress::{Progress, Stage, StageProgress};
use super::store::pack_calls;
use super::variant_filter::{MatchKind, VariantKey};
use core::fmt;
use faer::Mat;
use std::convert::Infallible;
use std::error::Error;

/// Column-major genotype matrix with a fixed pseudo-random pattern, so both
/// sides of an equivalence test see byte-identical inputs.
pub(super) fn synthetic_genotypes(n_samples: usize, n_variants: usize) -> Vec<f64> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut data = Vec::with_capacity(n_samples * n_variants);
    for _ in 0..n_samples * n_variants {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        data.push(((state >> 33) % 3) as f64);
    }
    data
}

pub(super) struct DirectPackedSource<'a> {
    inner: DenseBlockSource<'a>,
    packed: Vec<u8>,
    bytes_per_variant: usize,
    n_variants: usize,
    match_kinds: Option<Vec<MatchKind>>,
    people: Option<ChosenPeople>,
}

impl<'a> DirectPackedSource<'a> {
    pub(super) fn new(data: &'a [f64], n_samples: usize, n_variants: usize) -> Self {
        let inner = DenseBlockSource::new(data, n_samples, n_variants).expect("dense source");
        let bytes_per_variant = n_samples.div_ceil(4);
        let mut packed = vec![0u8; bytes_per_variant * n_variants];
        for variant in 0..n_variants {
            let src = &data[variant * n_samples..(variant + 1) * n_samples];
            let dst = &mut packed[variant * bytes_per_variant..(variant + 1) * bytes_per_variant];
            assert!(pack_calls(dst, src));
        }
        Self {
            inner,
            packed,
            bytes_per_variant,
            n_variants,
            match_kinds: None,
            people: None,
        }
    }

    pub(super) fn with_match_kinds(mut self, match_kinds: Vec<MatchKind>) -> Self {
        assert_eq!(match_kinds.len(), self.n_variants);
        self.match_kinds = Some(match_kinds);
        self
    }

    pub(super) fn with_sample_selection(mut self, sample_selection: Vec<usize>) -> Self {
        assert!(!sample_selection.is_empty());
        assert!(sample_selection.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(sample_selection.last().copied().unwrap() < self.inner.n_samples());
        self.people = Some(ChosenPeople::new(sample_selection, self.bytes_per_variant));
        self
    }
}

impl VariantBlockSource for DirectPackedSource<'_> {
    type Error = Infallible;

    fn n_samples(&self) -> usize {
        self.people
            .as_ref()
            .map_or_else(|| self.inner.n_samples(), |people| people.numbers().len())
    }

    fn n_variants(&self) -> usize {
        self.n_variants
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.inner.reset()
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        let Some(selection) = self.people.as_ref().map(ChosenPeople::numbers) else {
            return self.inner.next_block_into(max_variants, storage);
        };
        let physical_n_samples = self.inner.n_samples();
        let mut physical = vec![0.0; physical_n_samples * max_variants];
        let filled = self.inner.next_block_into(max_variants, &mut physical)?;
        for variant in 0..filled {
            for (logical, &sample) in selection.iter().enumerate() {
                storage[variant * selection.len() + logical] =
                    physical[variant * physical_n_samples + sample];
            }
        }
        Ok(filled)
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        let view = HardCallPacked::new(&self.packed, self.bytes_per_variant, self.n_variants);
        Some(
            view.of_variants(None, self.match_kinds.as_deref())
                .of_people(self.people.as_ref()),
        )
    }
}

pub(super) fn drain_source<S>(source: &mut S, block_width: usize) -> Vec<f64>
where
    S: VariantBlockSource,
    S::Error: fmt::Debug,
{
    let n_samples = source.n_samples();
    let mut block = vec![0.0f64; n_samples * block_width];
    let mut collected = Vec::new();
    loop {
        let filled = source
            .next_block_into(block_width, &mut block)
            .expect("block read");
        if filled == 0 {
            break;
        }
        collected.extend_from_slice(&block[..filled * n_samples]);
    }
    collected
}

pub(super) fn silent() -> StageProgress {
    Progress::Silent.start(Stage::AlleleStatistics, 0)
}

/// What a fit standardizes the variants of `data` with.
pub(super) fn scaler_of(data: &[f64], n_samples: usize) -> HweScaler {
    let n_variants = data.len() / n_samples;
    let mut source = DenseBlockSource::new(data, n_samples, n_variants).expect("source");
    compute_variant_statistics(&mut source, n_variants, &silent())
        .expect("variant statistics")
        .scaler
}

pub(super) fn single_chromosome_keys(n_variants: usize) -> Vec<VariantKey> {
    (0..n_variants)
        .map(|idx| VariantKey::new("1", 1_000 + idx as u64 * 100))
        .collect()
}

/// A fit of 9 people at 40 variants with all of its 8 components.
pub(super) fn small_model() -> HwePcaModel {
    let data = synthetic_genotypes(9, 40);
    let mut source = DenseBlockSource::new(&data, 9, 40).expect("dense source");
    HwePcaModel::fit_k(&mut source, 8).expect("fit succeeds")
}

/// Calls that repeat one of `axes` hidden ones for three people in four and are drawn for the
/// rest, so that the cohort has as many components that stand apart.
pub(super) fn structured_genotypes(n_samples: usize, n_variants: usize, axes: usize) -> Vec<f64> {
    let mut state = 0x6A09_E667_F3BC_C909u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let hidden: Vec<u64> = (0..n_samples * axes).map(|_| next() % 3).collect();
    let mut data = Vec::with_capacity(n_samples * n_variants);
    for variant in 0..n_variants {
        for calls in hidden.chunks(axes) {
            let call = if next() % 4 == 0 {
                next() % 3
            } else {
                calls[variant % axes]
            };
            data.push(call as f64);
        }
    }
    data
}

/// Entries between −1 and 1.
pub(super) fn random_matrix(rows: usize, cols: usize, seed: u64) -> Mat<f64> {
    let mut state = seed;
    Mat::from_fn(rows, cols, |_, _| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    })
}

/// `aᵀ·b`.
pub(super) fn transposed_product(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let mut product = Mat::zeros(a.ncols(), b.ncols());
    gram_rows(product.as_mut(), a.as_ref(), b.as_ref());
    product
}

/// Every entry to the last bit, column by column.
pub(super) fn bits(matrix: &Mat<f64>) -> Vec<u64> {
    (0..matrix.ncols())
        .flat_map(|col| (0..matrix.nrows()).map(move |row| matrix[(row, col)].to_bits()))
        .collect()
}

pub(super) fn with_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(work)
}
