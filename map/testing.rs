use super::fit::compute_variant_statistics;
use super::genotypes::{DenseBlockSource, HardCallPacked, VariantBlockSource};
use super::model::{HwePcaModel, HweScaler};
use super::progress::{Progress, Stage, StageProgress};
use super::store::pack_calls;
use super::variant_filter::{MatchKind, VariantKey};
use core::fmt;
use faer::Par;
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
    sample_selection: Option<Vec<usize>>,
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
            sample_selection: None,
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
        self.sample_selection = Some(sample_selection);
        self
    }
}

impl VariantBlockSource for DirectPackedSource<'_> {
    type Error = Infallible;

    fn n_samples(&self) -> usize {
        self.sample_selection
            .as_deref()
            .map_or_else(|| self.inner.n_samples(), <[usize]>::len)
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
        let Some(selection) = self.sample_selection.as_deref() else {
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
        let mut view = HardCallPacked::new(&self.packed, self.bytes_per_variant, self.n_variants);
        view.match_kinds = self.match_kinds.clone();
        Some(match self.sample_selection.as_deref() {
            Some(rows) => view.with_sample_selection(rows),
            None => view,
        })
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
    compute_variant_statistics(&mut source, n_variants, Par::Seq, &silent())
        .expect("variant statistics")
        .scaler
}

pub(super) fn single_chromosome_keys(n_variants: usize) -> Vec<VariantKey> {
    (0..n_variants)
        .map(|idx| VariantKey::new("1", 1_000 + idx as u64 * 100))
        .collect()
}

/// A cohort small enough to check by hand and wide enough to be full rank.
///
/// Standardization centres every variant column, so the row space of X lives
/// in the `n−1` dimensions orthogonal to the all-ones vector; 40 columns
/// drawn over 9 samples span all of it. Fitting `n−1` components therefore
/// gives a decomposition that is exact rather than truncated, which is what
/// lets the reconstruction below be an equality instead of a projection.
pub(super) const INVARIANT_SAMPLES: usize = 9;

pub(super) const INVARIANT_VARIANTS: usize = 40;

pub(super) fn invariant_fit() -> HwePcaModel {
    let data = synthetic_genotypes(INVARIANT_SAMPLES, INVARIANT_VARIANTS);
    let mut source =
        DenseBlockSource::new(&data, INVARIANT_SAMPLES, INVARIANT_VARIANTS).expect("dense source");
    HwePcaModel::fit_k(&mut source, INVARIANT_SAMPLES - 1).expect("fit succeeds")
}
