//! Genotypes as a fit and a projection read them: blocks of variants as numbers, or calls packed at
//! 2 bits, whole or for some of the people and variants.

use super::model::HwePcaError;
use super::progress::StageProgress;
use crate::calls::Progress as FileProgress;
use faer::MatMut;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Largest streamed variant tile. On 250k-sample PLINK microarray data, 512
/// matched 1,024's throughput while cutting the decode-buffer working set.
pub const DEFAULT_BLOCK_WIDTH: usize = 512;

/// What takes the blocks of a pass: the number of a block's first variant, and everyone's copies at each
/// of its variants, one variant after the other. It may write over these, or leave another buffer of the
/// same length in their place.
pub type TakeBlock<'t> = &'t mut dyn FnMut(usize, &mut Vec<f64>) -> Result<(), HwePcaError>;

/// Genotypes that a fit reads from the first variant to the last, as often as it has to.
pub trait VariantBlockSource: Send {
    fn n_samples(&self) -> usize;

    /// How many variants a pass gives, or 0 where none has counted them.
    fn n_variants(&self) -> usize;

    /// Hands `take` everyone's copies at every variant, NaN for a missing call, in blocks of `width`
    /// variants, of which the last may have fewer. Returns the number of variants. An error of `take`
    /// ends the pass and comes back as it is.
    fn for_each_block(
        &mut self,
        width: usize,
        progress: &StageProgress,
        take: TakeBlock<'_>,
    ) -> Result<usize, HwePcaError>;

    /// The same genotypes as packed 2-bit calls, where the source has them so.
    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        None
    }
}

pub(super) const NO_VARIANTS: &str = "the selection and the filters left no variant to fit";
pub(super) const NOT_IN_PACKED_CALLS: &str =
    "packed hard-call source contains an invalid variant selection";
pub(super) const MORE_THAN_HINTED: &str =
    "VariantBlockSource returned more variants than reported hint";

/// Gathers the variants of a pass into its blocks, and tells how far it has come: in bytes where they are
/// read from a file of known length, and else in variants.
pub(super) struct Blocks<'t> {
    people: usize,
    width: usize,
    /// Room for a block, and how many of its variants are there.
    values: Vec<f64>,
    filled: usize,
    /// How many variants have been handed on.
    given: usize,
    progress: &'t StageProgress,
    file: Option<Arc<FileProgress>>,
    take: TakeBlock<'t>,
}

impl<'t> Blocks<'t> {
    pub fn new(
        people: usize,
        width: usize,
        progress: &'t StageProgress,
        file: Option<Arc<FileProgress>>,
        take: TakeBlock<'t>,
    ) -> Result<Self, HwePcaError> {
        if people == 0 {
            return Err(HwePcaError::InvalidInput("the genotypes have no samples"));
        }
        let values = vec![0.0; people * width];
        Ok(Self { people, width, values, filled: 0, given: 0, progress, file, take })
    }

    /// Adds `count` variants, everyone's copies at each of which `write` puts into their place.
    pub fn add(
        &mut self,
        count: usize,
        write: impl Fn(usize, &mut [f64]) + Sync,
    ) -> Result<(), HwePcaError> {
        let people = self.people;
        self.add_some(count, |variants, values| {
            values
                .par_chunks_mut(people)
                .enumerate()
                .for_each(|(at, copies)| write(variants.start + at, copies));
            Ok(())
        })
    }

    /// Adds `count` variants, of which `write` puts as many at a time into their place as a block takes.
    pub fn add_some(
        &mut self,
        count: usize,
        mut write: impl FnMut(Range<usize>, &mut [f64]) -> Result<(), HwePcaError>,
    ) -> Result<(), HwePcaError> {
        let mut done = 0;
        while done < count {
            let more = (count - done).min(self.width - self.filled);
            let place = &mut self.values[self.filled * self.people..][..more * self.people];
            write(done..done + more, place)?;
            done += more;
            self.filled += more;
            if self.filled == self.width {
                self.hand_on()?;
            }
        }
        Ok(())
    }

    fn hand_on(&mut self) -> Result<(), HwePcaError> {
        (self.take)(self.given, &mut self.values)?;
        self.given += std::mem::take(&mut self.filled);
        match self.file.as_ref().map(|file| file.bytes()) {
            Some((read, Some(total))) => self.progress.advance_bytes(read, total),
            _ => self.progress.advance(self.given),
        }
        Ok(())
    }

    /// Hands on what is left, and returns the number of variants.
    pub fn finish(mut self) -> Result<usize, HwePcaError> {
        if self.filled > 0 {
            self.values.truncate(self.filled * self.people);
            self.hand_on()?;
        }
        self.progress.finish(self.given);
        Ok(self.given)
    }
}

/// The variants `values` holds one after the other, as columns of a matrix.
pub(super) fn as_columns(values: &mut [f64], n_samples: usize) -> MatMut<'_, f64> {
    let variants = values.len() / n_samples;
    MatMut::from_column_major_slice_mut(values, n_samples, variants)
}

/// Some of the people in packed rows.
pub(crate) struct ChosenPeople {
    /// Their numbers, which ascend.
    numbers: Vec<usize>,
    /// For each byte of a row, which of its four calls are theirs, from the lowest bit on.
    masks: Vec<u8>,
}

impl ChosenPeople {
    /// The people numbered `numbers`, each of whom a row of `bytes_per_variant` holds.
    pub fn new(numbers: Vec<usize>, bytes_per_variant: usize) -> Self {
        let mut masks = vec![0u8; bytes_per_variant];
        for &person in &numbers {
            masks[person / 4] |= 1 << (person % 4);
        }
        Self { numbers, masks }
    }

    pub fn numbers(&self) -> &[usize] {
        &self.numbers
    }

    pub fn masks(&self) -> &[u8] {
        &self.masks
    }

    /// Visits the calls of these people in a packed row, each with their place among them. A byte
    /// of which all four calls are theirs, as most are after ordinary call-rate QC, takes one branch.
    #[inline(always)]
    pub fn for_each_code(&self, row: &[u8], mut visit: impl FnMut(usize, u8)) {
        let mut place = 0;
        for (&byte, &mask) in row.iter().zip(&self.masks) {
            if mask == 0b1111 {
                visit(place, byte & 0b11);
                visit(place + 1, (byte >> 2) & 0b11);
                visit(place + 2, (byte >> 4) & 0b11);
                visit(place + 3, (byte >> 6) & 0b11);
                place += 4;
            } else {
                let mut theirs = mask;
                while theirs != 0 {
                    visit(place, (byte >> (theirs.trailing_zeros() * 2)) & 0b11);
                    theirs &= theirs - 1;
                    place += 1;
                }
            }
        }
    }
}

/// Hard calls at 2 bits, all of them or those of some variants and people.
pub struct HardCallPacked<'a> {
    data: &'a [u8],
    bytes_per_variant: usize,
    physical_n_variants: usize,
    /// The row of each variant, or `None` where they are the rows one after the other.
    selection: Option<&'a [usize]>,
    people: Option<&'a ChosenPeople>,
}

impl<'a> HardCallPacked<'a> {
    pub(crate) fn new(data: &'a [u8], bytes_per_variant: usize, n_variants: usize) -> Self {
        Self {
            data,
            bytes_per_variant,
            physical_n_variants: n_variants,
            selection: None,
            people: None,
        }
    }

    pub(crate) fn of_variants(self, selection: Option<&'a [usize]>) -> Self {
        Self { selection, ..self }
    }

    pub(crate) fn of_people(self, people: Option<&'a ChosenPeople>) -> Self {
        Self { people, ..self }
    }

    pub(crate) fn slice(&self, start: usize, count: usize) -> Option<&[u8]> {
        if count == 0 {
            return Some(&self.data[..0]);
        }
        let physical_start = if let Some(selection) = self.selection {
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
        self.selection.map_or(self.physical_n_variants, <[usize]>::len)
    }

    /// The people whose calls these are, or `None` for everyone in the rows.
    pub(crate) fn people(&self) -> Option<&'a ChosenPeople> {
        self.people
    }

    /// `(sum, sum of squares, calls)` of a variant's dosages. `n_samples` is how many people the
    /// rows hold, where they are everyone.
    pub(crate) fn moments(
        &self,
        logical_variant: usize,
        n_samples: usize,
    ) -> Option<(f64, f64, usize)> {
        let [none, one, two] = packed_counts(self.slice(logical_variant, 1)?, self.people, n_samples)?;
        let (ones, twos) = (one as f64, two as f64);
        Some((ones + 2.0 * twos, ones + 4.0 * twos, none + one + two))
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
                        for_each_missing(self.slice(variant, 1)?, |person| counts[person] += 1);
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
        match self.people {
            Some(people) if people.numbers.len() == n_samples => {
                people.numbers.iter().map(|&person| counts.get(person).copied()).collect()
            }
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

/// Visits the place of every missing call in a packed row.
#[inline(always)]
pub(super) fn for_each_missing(row: &[u8], mut visit: impl FnMut(usize)) {
    for (index, bytes) in row.chunks(8).enumerate() {
        let word = packed_word(bytes);
        let mut missing = word & !(word >> 1) & EVEN_BITS;
        while missing != 0 {
            visit(index * 32 + missing.trailing_zeros() as usize / 2);
            missing &= missing - 1;
        }
    }
}

/// How many people have no, one and two copies in a packed row: `people`, or else the first
/// `everyone`. `None` where the row does not hold them.
pub(super) fn packed_counts(
    row: &[u8],
    people: Option<&ChosenPeople>,
    everyone: usize,
) -> Option<[usize; 3]> {
    let n_samples = people.map_or(everyone, |people| people.numbers.len());
    if people.map_or(row.len() < everyone.div_ceil(4), |people| people.masks.len() < row.len()) {
        return None;
    }
    let (mut rows, mut ones, mut twos, mut missing) = (0u32, 0u32, 0u32, 0u32);
    for (index, chunk) in row.chunks(8).enumerate() {
        let kept = match people {
            // Lanes 0 to 3 of a byte move to its bits 0, 2, 4 and 6.
            Some(people) => {
                let lanes = packed_word(&people.masks[8 * index..][..chunk.len()]);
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
    Some([rows - missing - ones - twos, ones, twos].map(|people| people as usize))
}

/// Dosages in memory, everyone's at the first variant and then at the next, NaN for a missing one.
pub struct DenseBlockSource<'a> {
    data: &'a [f64],
    n_samples: usize,
}

impl<'a> DenseBlockSource<'a> {
    pub fn new(data: &'a [f64], n_samples: usize, n_variants: usize) -> Result<Self, HwePcaError> {
        if data.is_empty() || n_samples.checked_mul(n_variants) != Some(data.len()) {
            return Err(HwePcaError::InvalidInput(
                "DenseBlockSource: the data must hold n_samples values for each of n_variants variants, and at least one",
            ));
        }
        Ok(Self { data, n_samples })
    }
}

impl VariantBlockSource for DenseBlockSource<'_> {
    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.data.len() / self.n_samples
    }

    fn for_each_block(
        &mut self,
        width: usize,
        progress: &StageProgress,
        take: TakeBlock<'_>,
    ) -> Result<usize, HwePcaError> {
        let people = self.n_samples;
        let mut blocks = Blocks::new(people, width, progress, None, take)?;
        blocks.add(self.n_variants(), |variant, copies| {
            copies.copy_from_slice(&self.data[variant * people..][..people]);
        })?;
        blocks.finish()
    }
}

#[cfg(test)]
mod tests;
