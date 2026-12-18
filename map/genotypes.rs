//! Genotypes as a fit and a projection read them: blocks of variants as numbers, or calls packed at
//! 2 bits, whole or for some of the people and variants.

use super::model::HwePcaError;
use super::progress::StageProgress;
use super::variant_filter::{MatchKind, VariantKey};
use core::cmp::min;
use faer::MatMut;
use rayon::prelude::*;
use std::convert::Infallible;
use std::error::Error;

/// Largest streamed variant tile. On 250k-sample PLINK microarray data, 512
/// matched 1,024's throughput while cutting the decode-buffer working set.
pub const DEFAULT_BLOCK_WIDTH: usize = 512;

pub trait VariantBlockSource {
    type Error;

    fn n_samples(&self) -> usize;
    fn n_variants(&self) -> usize;

    /// Sample rows that one requested variant may occupy across this source's
    /// decode buffers. A row-subsetting wrapper still has to decode the
    /// physical cohort before gathering retained rows, so block planning must
    /// use this footprint rather than only the rows it ultimately yields.
    fn block_storage_samples(&self) -> usize {
        self.n_samples()
    }

    fn reset(&mut self) -> Result<(), Self::Error>;
    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error>;

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        None
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        None
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        None
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        None
    }

    /// Provides a packed 2-bit hard-call view of the data when available.
    /// The default implementation returns None.
    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        None
    }
}

pub(super) const NO_VARIANTS: &str = "the selection and the filters left no variant to fit";
pub(super) const MORE_THAN_HINTED: &str =
    "VariantBlockSource returned more variants than reported hint";

/// Reads `source`, which the caller has just reset, to its end and hands every
/// decoded block to `consume` with the position of its first variant. Returns the
/// number of variants. Progress is told in bytes where the source can, else in
/// variants.
pub(crate) fn for_each_block<S>(
    source: &mut S,
    block_capacity: usize,
    progress: &StageProgress,
    mut consume: impl FnMut(usize, &mut [f64]) -> Result<(), HwePcaError>,
) -> Result<usize, HwePcaError>
where
    S: VariantBlockSource,
    S::Error: Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    if n_samples == 0 {
        return Err(HwePcaError::InvalidInput("the genotypes have no samples"));
    }
    let mut storage = vec![0.0f64; n_samples * block_capacity];
    let mut processed = 0usize;
    loop {
        let filled = source
            .next_block_into(block_capacity, &mut storage)
            .map_err(|err| HwePcaError::Source(Box::new(err)))?;
        if filled == 0 {
            break;
        }
        consume(processed, &mut storage[..n_samples * filled])?;
        processed += filled;
        if let Some((read, total)) = source.progress_bytes() {
            progress.advance_bytes(read, total);
        } else if let Some((done, total)) = source.progress_variants() {
            if let Some(total) = total {
                progress.set_total(total);
            }
            progress.advance(done);
        } else {
            progress.advance(processed);
        }
    }
    progress.finish(processed);
    Ok(processed)
}

/// The variants `values` holds one after the other, as columns of a matrix.
pub(super) fn as_columns(values: &mut [f64], n_samples: usize) -> MatMut<'_, f64> {
    let variants = values.len() / n_samples;
    MatMut::from_column_major_slice_mut(values, n_samples, variants)
}

pub struct HardCallPacked<'a> {
    data: &'a [u8],
    bytes_per_variant: usize,
    physical_n_variants: usize,
    selection: Option<Vec<usize>>,
    pub(super) match_kinds: Option<Vec<MatchKind>>,
    sample_selection: Option<Vec<usize>>,
    sample_byte_masks: Option<Vec<u8>>,
}

impl<'a> HardCallPacked<'a> {
    pub(crate) fn new(data: &'a [u8], bytes_per_variant: usize, n_variants: usize) -> Self {
        Self {
            data,
            bytes_per_variant,
            physical_n_variants: n_variants,
            selection: None,
            match_kinds: None,
            sample_selection: None,
            sample_byte_masks: None,
        }
    }

    pub(crate) fn new_selected(
        data: &'a [u8],
        bytes_per_variant: usize,
        physical_n_variants: usize,
        selection: &'a [usize],
        match_kinds: Option<&'a [MatchKind]>,
    ) -> Self {
        Self {
            data,
            bytes_per_variant,
            physical_n_variants,
            selection: Some(selection.to_vec()),
            match_kinds: match_kinds.map(<[MatchKind]>::to_vec),
            sample_selection: None,
            sample_byte_masks: None,
        }
    }

    pub(crate) fn with_sample_selection(mut self, selection: &[usize]) -> Self {
        self.sample_selection = Some(selection.to_vec());
        self.sample_byte_masks = build_sample_byte_masks(self.bytes_per_variant, selection);
        self
    }

    pub(crate) fn with_sample_selection_and_masks(
        mut self,
        selection: &[usize],
        masks: &[u8],
    ) -> Self {
        self.sample_selection = Some(selection.to_vec());
        self.sample_byte_masks = Some(masks.to_vec());
        self
    }

    pub(crate) fn slice(&self, start: usize, count: usize) -> Option<&[u8]> {
        if count == 0 {
            return Some(&self.data[..0]);
        }
        let physical_start = if let Some(selection) = self.selection.as_deref() {
            let end = start.checked_add(count)?;
            if end > selection.len() {
                return None;
            }
            let base = *selection.get(start)?;
            for offset in 1..count {
                let physical = selection[start + offset];
                if physical != base + offset {
                    return None;
                }
            }
            base
        } else {
            let end = start.checked_add(count)?;
            if end > self.physical_n_variants {
                return None;
            }
            start
        };
        let byte_start = physical_start.checked_mul(self.bytes_per_variant)?;
        let byte_len = count.checked_mul(self.bytes_per_variant)?;
        let byte_end = byte_start.checked_add(byte_len)?;
        if byte_end > self.data.len() {
            return None;
        }
        Some(&self.data[byte_start..byte_end])
    }

    pub(crate) fn n_variants(&self) -> usize {
        self.selection
            .as_deref()
            .map_or(self.physical_n_variants, <[usize]>::len)
    }

    pub(crate) fn match_kind(&self, logical_variant: usize) -> MatchKind {
        self.match_kinds
            .as_deref()
            .and_then(|kinds| kinds.get(logical_variant))
            .copied()
            .unwrap_or(MatchKind::Exact)
    }

    pub(crate) fn sample_selection(&self) -> Option<&[usize]> {
        self.sample_selection.as_deref()
    }

    pub(crate) fn sample_byte_masks(&self) -> Option<&[u8]> {
        self.sample_byte_masks.as_deref()
    }

    pub(crate) fn moments(
        &self,
        logical_variant: usize,
        n_samples: usize,
    ) -> Option<(f64, f64, usize)> {
        let bytes = self.slice(logical_variant, 1)?;
        let swapped = self.match_kind(logical_variant) == MatchKind::Swap;
        let (kept, masks) = match (self.sample_selection(), self.sample_byte_masks()) {
            (Some(selection), Some(masks)) => (selection.len(), Some(masks)),
            (None, None) => (n_samples, None),
            _ => return None,
        };
        packed_variant_moments(bytes, masks, kept, swapped)
    }

    /// `(sum, sum of squares, calls)` of every variant's dosages.
    pub(crate) fn all_moments(
        &self,
        n_samples: usize,
        progress: &StageProgress,
    ) -> Option<Vec<(f64, f64, usize)>> {
        const BATCH: usize = 1_024;
        let n_variants = self.n_variants();
        let batches: Option<Vec<Vec<_>>> = (0..n_variants.div_ceil(BATCH))
            .into_par_iter()
            .map(|batch| {
                let variants = batch * BATCH..((batch + 1) * BATCH).min(n_variants);
                progress.increment(variants.len());
                variants
                    .map(|variant| self.moments(variant, n_samples))
                    .collect()
            })
            .collect();
        Some(batches?.concat())
    }

    /// Count missing hard calls for every logical sample across this view.
    ///
    /// Counts are taken for the physical rows, one array a worker, and read off
    /// for the selected ones at the end.
    pub(crate) fn sample_missing_counts(
        &self,
        n_samples: usize,
        progress: &StageProgress,
    ) -> Option<Vec<usize>> {
        const BATCH: usize = 1_024;
        let physical = self.bytes_per_variant.checked_mul(4)?;
        let n_variants = self.n_variants();
        let workers = rayon::current_num_threads().min(n_variants.max(1));
        let mut counts = (0..workers)
            .into_par_iter()
            .map(|worker| -> Option<Vec<usize>> {
                let mut counts = vec![0usize; physical];
                let end = (worker + 1) * n_variants / workers;
                for first in (worker * n_variants / workers..end).step_by(BATCH) {
                    let batch = first..(first + BATCH).min(end);
                    for variant in batch.clone() {
                        for (index, bytes) in self.slice(variant, 1)?.chunks(8).enumerate() {
                            let word = packed_word(bytes);
                            let mut missing = word & !(word >> 1) & EVEN_BITS;
                            while missing != 0 {
                                counts[index * 32 + missing.trailing_zeros() as usize / 2] += 1;
                                missing &= missing - 1;
                            }
                        }
                    }
                    progress.increment(batch.len());
                }
                Some(counts)
            })
            .try_reduce(
                || vec![0usize; physical],
                |mut left, right| {
                    for (total, value) in left.iter_mut().zip(right) {
                        *total += value;
                    }
                    Some(left)
                },
            )?;
        match self.sample_selection() {
            Some(selection) if selection.len() == n_samples => selection
                .iter()
                .map(|&row| counts.get(row).copied())
                .collect(),
            None if n_samples <= physical => {
                counts.truncate(n_samples);
                Some(counts)
            }
            _ => None,
        }
    }
}

/// The low bit of each of a word's 32 calls.
pub(crate) const EVEN_BITS: u64 = 0x5555_5555_5555_5555;

/// Gathers bits 0, 2, 4, … 62 of `word` into bits 0 … 31.
#[inline(always)]
pub(crate) fn even_bits(word: u64) -> u64 {
    let mut bits = word & EVEN_BITS;
    bits = (bits | (bits >> 1)) & 0x3333_3333_3333_3333;
    bits = (bits | (bits >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    bits = (bits | (bits >> 4)) & 0x00ff_00ff_00ff_00ff;
    bits = (bits | (bits >> 8)) & 0x0000_ffff_0000_ffff;
    (bits | (bits >> 16)) & 0x0000_0000_ffff_ffff
}

/// Up to eight packed bytes as a word, call 0 lowest and zeros past the end.
fn packed_word(bytes: &[u8]) -> u64 {
    let mut word = [0u8; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

/// `(sum, sum of squares, calls)` of one variant's dosages over its first
/// `n_samples` rows, or over the `n_samples` rows whose lanes are set in `masks`,
/// four to a byte. `swap` counts the other allele.
fn packed_variant_moments(
    bytes: &[u8],
    masks: Option<&[u8]>,
    n_samples: usize,
    swap: bool,
) -> Option<(f64, f64, usize)> {
    if masks.map_or(bytes.len() < n_samples.div_ceil(4), |masks| {
        masks.len() < bytes.len()
    }) {
        return None;
    }
    let (mut rows, mut ones, mut twos, mut missing) = (0u32, 0u32, 0u32, 0u32);
    for (index, chunk) in bytes.chunks(8).enumerate() {
        let kept = match masks {
            // Lanes 0 to 3 of a byte move to its bits 0, 2, 4 and 6.
            Some(masks) => {
                let lanes = packed_word(&masks[8 * index..][..chunk.len()]);
                let pairs = (lanes | (lanes << 2)) & 0x3333_3333_3333_3333;
                (pairs | (pairs << 1)) & EVEN_BITS
            }
            None => match n_samples.saturating_sub(32 * index) {
                calls if calls >= 32 => EVEN_BITS,
                calls => EVEN_BITS & ((1u64 << (2 * calls)) - 1),
            },
        };
        let low = packed_word(chunk);
        let high = low >> 1;
        rows += kept.count_ones();
        ones += (high & !low & kept).count_ones();
        twos += (high & low & kept).count_ones();
        missing += (low & !high & kept).count_ones();
    }
    if rows as usize != n_samples {
        return None;
    }
    let calls = rows - missing;
    if swap {
        twos = calls - ones - twos;
    }
    let (ones, twos) = (f64::from(ones), f64::from(twos));
    Some((ones + 2.0 * twos, ones + 4.0 * twos, calls as usize))
}

/// Which of the four calls in each byte of a packed row are those of the people numbered `selection`.
pub(super) fn build_sample_byte_masks(bytes_per_variant: usize, selection: &[usize]) -> Option<Vec<u8>> {
    let mut masks = vec![0u8; bytes_per_variant];
    for &physical in selection {
        let mask = masks.get_mut(physical / 4)?;
        *mask |= 1 << (physical % 4);
    }
    Some(masks)
}

/// Visit a packed selected-sample view in physical byte order. A fully retained
/// byte—the dominant case after ordinary call-rate QC—takes one mask branch and
/// emits four consecutive logical rows without division, lookup, or gathering.
#[inline(always)]
pub(crate) fn for_each_packed_masked_code(
    bytes: &[u8],
    masks: &[u8],
    n_samples: usize,
    mut visit: impl FnMut(usize, u8),
) -> Option<()> {
    let mut logical = 0usize;
    for (&byte, &mask) in bytes.iter().zip(masks) {
        if mask == 0b1111 {
            visit(logical, byte & 0b11);
            visit(logical + 1, (byte >> 2) & 0b11);
            visit(logical + 2, (byte >> 4) & 0b11);
            visit(logical + 3, (byte >> 6) & 0b11);
            logical += 4;
        } else {
            let mut retained = mask;
            while retained != 0 {
                let lane = retained.trailing_zeros() as usize;
                retained &= retained - 1;
                visit(logical, (byte >> (lane * 2)) & 0b11);
                logical += 1;
            }
        }
    }
    (logical == n_samples).then_some(())
}

pub struct DenseBlockSource<'a> {
    data: &'a [f64],
    dims: (usize, usize),
    cursor: usize,
}

impl<'a> DenseBlockSource<'a> {
    pub fn new(data: &'a [f64], n_samples: usize, n_variants: usize) -> Result<Self, HwePcaError> {
        if n_samples == 0 {
            return Err(HwePcaError::InvalidInput(
                "DenseBlockSource: n_samples must be positive",
            ));
        }
        if n_variants == 0 {
            return Err(HwePcaError::InvalidInput(
                "DenseBlockSource: n_variants must be positive",
            ));
        }
        let expected = n_samples
            .checked_mul(n_variants)
            .ok_or_else(|| HwePcaError::InvalidInput("DenseBlockSource: dimension overflow"))?;
        if data.len() != expected {
            return Err(HwePcaError::InvalidInput(
                "DenseBlockSource: data length does not match dimensions",
            ));
        }
        Ok(Self {
            data,
            dims: (n_samples, n_variants),
            cursor: 0,
        })
    }
}

impl<'a> VariantBlockSource for DenseBlockSource<'a> {
    type Error = Infallible;

    fn n_samples(&self) -> usize {
        self.dims.0
    }

    fn n_variants(&self) -> usize {
        self.dims.1
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.cursor = 0;
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if max_variants == 0 {
            return Ok(0);
        }
        let remaining = self.n_variants().saturating_sub(self.cursor);
        if remaining == 0 {
            return Ok(0);
        }
        let ncols = min(max_variants, remaining);
        let nrows = self.n_samples();
        let len = nrows * ncols;
        let start = self.cursor * nrows;
        let end = start + len;
        storage[..len].copy_from_slice(&self.data[start..end]);
        self.cursor += ncols;
        Ok(ncols)
    }
}

/// Restricts a [`VariantBlockSource`] to a subset of the dataset's sample rows.
///
/// Blocks are laid out column-major per variant
/// (`storage[variant * n_samples + sample]`), so a row subset is a per-variant
/// gather of the retained positions. Wrapping happens above the raw dataset
/// source and below the variant filter, which is what makes `--keep` mean
/// "fit the PCA on these samples only": allele frequencies, the MAF/call-rate
/// screen, LD weights and the covariance are all computed from the retained
/// rows alone.
///
/// [`SampleSubsetSource::passthrough`] is the identity case used when no subset
/// was requested; it forwards every call — including the packed hard-call fast
/// path — to the inner source untouched, so the unsubset fit is byte-identical
/// to one that never saw this wrapper.
pub struct SampleSubsetSource<S>
where
    S: VariantBlockSource,
{
    inner: S,
    /// `None` means "keep every sample", i.e. identity passthrough.
    indices: Option<Vec<usize>>,
    inner_n_samples: usize,
    n_samples: usize,
    inner_storage: Vec<f64>,
}

impl<S> SampleSubsetSource<S>
where
    S: VariantBlockSource,
{
    /// Wraps `inner` without dropping any sample.
    pub fn passthrough(inner: S) -> Self {
        let n_samples = inner.n_samples();
        Self {
            inner,
            indices: None,
            inner_n_samples: n_samples,
            n_samples,
            inner_storage: Vec::new(),
        }
    }

    /// Wraps `inner`, retaining only the rows at `indices`.
    ///
    /// `indices` are positions in the dataset's own sample order and must be
    /// strictly increasing, which both rules out duplicates and keeps the
    /// retained rows in dataset order.
    pub fn new(inner: S, indices: Vec<usize>) -> Result<Self, HwePcaError> {
        if indices.is_empty() {
            return Err(HwePcaError::InvalidInput(
                "sample subset must retain at least one sample",
            ));
        }
        if indices.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(HwePcaError::InvalidInput(
                "sample subset indices must be strictly increasing",
            ));
        }
        let inner_n_samples = inner.n_samples();
        if indices.last().copied().unwrap_or(0) >= inner_n_samples {
            return Err(HwePcaError::InvalidInput(
                "sample subset index exceeds the dataset sample count",
            ));
        }
        let n_samples = indices.len();
        Ok(Self {
            inner,
            indices: Some(indices),
            inner_n_samples,
            n_samples,
            inner_storage: Vec::new(),
        })
    }

    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }
}

impl<S> VariantBlockSource for SampleSubsetSource<S>
where
    S: VariantBlockSource,
{
    type Error = S::Error;

    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.inner.n_variants()
    }

    fn block_storage_samples(&self) -> usize {
        self.inner.block_storage_samples().max(self.inner_n_samples)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.inner.reset()
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if self.indices.is_none() {
            return self.inner.next_block_into(max_variants, storage);
        }
        if max_variants == 0 {
            return Ok(0);
        }

        let capacity = self.inner_n_samples.saturating_mul(max_variants);
        if self.inner_storage.len() < capacity {
            self.inner_storage.resize(capacity, 0.0);
        }

        let filled = self
            .inner
            .next_block_into(max_variants, &mut self.inner_storage[..])?;

        let indices = match self.indices.as_deref() {
            Some(indices) => indices,
            None => return Ok(filled),
        };
        for local_idx in 0..filled {
            let src_start = local_idx * self.inner_n_samples;
            let src = &self.inner_storage[src_start..src_start + self.inner_n_samples];
            let dst_start = local_idx * self.n_samples;
            let dst = &mut storage[dst_start..dst_start + self.n_samples];
            for (out, &row) in dst.iter_mut().zip(indices.iter()) {
                *out = src[row];
            }
        }

        Ok(filled)
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        self.inner.progress_bytes()
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        self.inner.progress_variants()
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        self.inner.block_variant_keys()
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        self.inner.take_variant_keys()
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        match self.indices.as_deref() {
            Some(indices) => self
                .inner
                .hard_call_packed()
                .map(|packed| packed.with_sample_selection(indices)),
            None => self.inner.hard_call_packed(),
        }
    }
}

/// Filters streamed variants by observed allele frequency and call rate.
///
/// Indexed hard-call sources perform the same screen directly on their packed
/// bytes before constructing this wrapper. This source is the bounded-memory
/// path for VCF/BCF and for any indexed source without a packed view.
pub struct StreamingVariantFilterSource<S>
where
    S: VariantBlockSource,
{
    inner: S,
    min_maf: Option<f64>,
    max_missing_rate: Option<f64>,
    n_samples: usize,
    observed_variants: usize,
    retained_variants_hint: Option<usize>,
    retained_indices: Vec<usize>,
    inner_storage: Vec<f64>,
    retained_keys: Option<Vec<VariantKey>>,
}

impl<S> StreamingVariantFilterSource<S>
where
    S: VariantBlockSource,
{
    pub fn new(
        inner: S,
        min_maf: Option<f64>,
        max_missing_rate: Option<f64>,
    ) -> Result<Self, HwePcaError> {
        if min_maf.is_none() && max_missing_rate.is_none() {
            return Err(HwePcaError::InvalidInput(
                "variant filter requires a MAF or missing-call threshold",
            ));
        }
        if min_maf
            .is_some_and(|threshold| !(threshold.is_finite() && (0.0..=0.5).contains(&threshold)))
        {
            return Err(HwePcaError::InvalidInput(
                "MAF threshold must be finite and between 0 and 0.5",
            ));
        }
        if max_missing_rate
            .is_some_and(|threshold| !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)))
        {
            return Err(HwePcaError::InvalidInput(
                "missing-call threshold must be finite and between 0 and 1",
            ));
        }
        let n_samples = inner.n_samples();
        let hint = inner.n_variants();
        Ok(Self {
            inner,
            min_maf,
            max_missing_rate,
            n_samples,
            observed_variants: 0,
            retained_variants_hint: None,
            retained_indices: Vec::with_capacity(hint),
            inner_storage: Vec::new(),
            retained_keys: Some(Vec::with_capacity(hint)),
        })
    }

    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    pub fn retained_indices(&self) -> &[usize] {
        &self.retained_indices
    }

    fn ensure_workspaces(&mut self, max_variants: usize) {
        let capacity = self.n_samples.saturating_mul(max_variants.max(1));
        if self.inner_storage.len() < capacity {
            self.inner_storage.resize(capacity, 0.0);
        }
    }
}

impl<S> VariantBlockSource for StreamingVariantFilterSource<S>
where
    S: VariantBlockSource,
{
    type Error = S::Error;

    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.retained_variants_hint
            .unwrap_or_else(|| self.inner.n_variants())
    }

    fn block_storage_samples(&self) -> usize {
        self.inner.block_storage_samples().max(self.n_samples)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.inner.reset()?;
        self.observed_variants = 0;
        self.retained_indices.clear();
        if let Some(keys) = self.retained_keys.as_mut() {
            keys.clear();
        }
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if max_variants == 0 {
            return Ok(0);
        }

        self.ensure_workspaces(max_variants);
        let mut filled = 0usize;

        while filled < max_variants {
            let request = max_variants - filled;
            let inner_filled = self
                .inner
                .next_block_into(request, &mut self.inner_storage[..])?;
            if inner_filled == 0 {
                self.retained_variants_hint = Some(self.retained_indices.len());
                break;
            }

            let inner_keys = self.inner.block_variant_keys();

            for local_idx in 0..inner_filled {
                let src_start = local_idx * self.n_samples;
                let src_end = src_start + self.n_samples;
                let values = &self.inner_storage[src_start..src_end];
                if !variant_passes_qc(values, self.min_maf, self.max_missing_rate) {
                    self.observed_variants += 1;
                    continue;
                }

                let dst_start = filled * self.n_samples;
                let dst_end = dst_start + self.n_samples;
                storage[dst_start..dst_end].copy_from_slice(values);
                self.retained_indices.push(self.observed_variants);
                if let (Some(keys), Some(inner_keys)) =
                    (self.retained_keys.as_mut(), inner_keys.as_ref())
                {
                    if let Some(key) = inner_keys.get(local_idx) {
                        keys.push(key.clone());
                    }
                }
                self.observed_variants += 1;
                filled += 1;
            }
        }

        Ok(filled)
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        self.inner.progress_bytes()
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        self.inner.progress_variants()
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        self.retained_keys.take().filter(|keys| !keys.is_empty())
    }
}

fn variant_passes_qc(values: &[f64], min_maf: Option<f64>, max_missing_rate: Option<f64>) -> bool {
    let mut sum = 0.0;
    let mut calls = 0usize;
    for &value in values {
        if value.is_finite() {
            sum += value;
            calls += 1;
        }
    }

    variant_moments_pass_qc(sum, calls, values.len(), min_maf, max_missing_rate)
}

pub(crate) fn variant_moments_pass_qc(
    sum: f64,
    calls: usize,
    n_samples: usize,
    min_maf: Option<f64>,
    max_missing_rate: Option<f64>,
) -> bool {
    if max_missing_rate.is_some_and(|threshold| {
        let missing = n_samples.saturating_sub(calls);
        missing as f64 > threshold * n_samples as f64
    }) {
        return false;
    }

    if let Some(threshold) = min_maf {
        if calls == 0 {
            return false;
        }
        let allele_frequency = (sum / (2.0 * calls as f64)).clamp(0.0, 1.0);
        if allele_frequency.min(1.0 - allele_frequency) < threshold {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests;
