//! The genotypes of a VCF or BCF that a fit keeps in memory, so that its passes do
//! not read the file again.

use super::genotypes::{Blocks, ChosenPeople, HardCallPacked, TakeBlock, VariantBlockSource};
use super::model::HwePcaError;
use super::progress::StageProgress;
use rayon::prelude::*;

/// The copies that a packed code says: code 1 is a missing call.
const COPIES: [f64; 4] = [0.0, f64::NAN, 1.0, 2.0];

/// The four calls of every packed byte.
static CALLS: [[f64; 4]; 256] = {
    let mut table = [[0.0; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut lane = 0;
        while lane < 4 {
            table[byte][lane] = COPIES[(byte >> (2 * lane)) & 0b11];
            lane += 1;
        }
        byte += 1;
    }
    table
};

/// Packs `dosages` four to a byte. `false` as soon as one is not a hard call.
pub(crate) fn pack_calls(bytes: &mut [u8], dosages: &[f64]) -> bool {
    for (byte, dosages) in bytes.iter_mut().zip(dosages.chunks(4)) {
        *byte = 0;
        for (lane, &dosage) in dosages.iter().enumerate() {
            let code = if dosage == 0.0 {
                0
            } else if dosage == 1.0 {
                2
            } else if dosage == 2.0 {
                3
            } else if dosage.is_nan() {
                1
            } else {
                return false;
            };
            *byte |= code << (2 * lane);
        }
    }
    true
}

/// Writes the calls of the first `dosages.len()` people of a packed row.
pub(crate) fn unpack_calls(bytes: &[u8], dosages: &mut [f64]) {
    let (fours, rest) = dosages.as_chunks_mut::<4>();
    let (whole, last) = bytes.split_at(fours.len());
    for (four, &byte) in fours.iter_mut().zip(whole) {
        *four = CALLS[usize::from(byte)];
    }
    if !rest.is_empty() {
        rest.copy_from_slice(&CALLS[usize::from(last[0])][..rest.len()]);
    }
}

/// Writes the calls of `people`, or of the first `copies.len()`, from a packed row.
pub(super) fn unpack_people(codes: &[u8], people: Option<&ChosenPeople>, copies: &mut [f64]) {
    match people {
        None => unpack_calls(codes, copies),
        Some(people) => people.for_each_code(codes, |person, code| copies[person] = COPIES[usize::from(code)]),
    }
}

/// Writes the copies of `people`, or of everyone, from `digits`, of which `unit` make one copy and
/// `i32::MIN` is a missing call.
pub(super) fn scale_people(digits: &[i32], unit: f64, people: Option<&ChosenPeople>, copies: &mut [f64]) {
    let of = |digits: i32| if digits == i32::MIN { f64::NAN } else { f64::from(digits) / unit };
    match people {
        None => copies.iter_mut().zip(digits).for_each(|(copies, &digits)| *copies = of(digits)),
        Some(people) => {
            let theirs = people.numbers().iter().map(|&person| digits[person]);
            copies.iter_mut().zip(theirs).for_each(|(copies, digits)| *copies = of(digits));
        }
    }
}

#[derive(Debug)]
enum Values {
    /// 2-bit calls, every variant starting on a byte.
    Calls(Vec<u8>),
    Dosages(Vec<f64>),
}

/// Whole variants, at 2 bits a genotype while all of them are hard calls and as
/// f64 from the first dosage on, in at most the bytes it was given.
#[derive(Debug)]
pub(crate) struct GenotypeStore {
    n_samples: usize,
    n_variants: usize,
    values: Values,
    budget_bytes: usize,
}

impl GenotypeStore {
    /// An empty store. It takes the room for `expected_variants` hard calls at once if the
    /// budget has it. The number is 0 if unknown, and may be too high, as the length of a
    /// variant list is, so it does not rule out that the genotypes fit.
    pub(crate) fn new(n_samples: usize, expected_variants: usize, budget_bytes: usize) -> Self {
        let expected_bytes = n_samples.div_ceil(4).saturating_mul(expected_variants);
        let room = if expected_bytes <= budget_bytes {
            expected_bytes
        } else {
            0
        };
        Self {
            n_samples,
            n_variants: 0,
            values: Values::Calls(Vec::with_capacity(room)),
            budget_bytes,
        }
    }

    /// Appends the variants of a column-major `block`. `false` when they do not
    /// fit the budget, after which the store is of no use to anyone.
    #[must_use]
    pub(crate) fn push(&mut self, block: &[f64]) -> bool {
        let n_samples = self.n_samples;
        let stride = n_samples.div_ceil(4);
        let n_variants = self.n_variants + block.len() / n_samples;
        if let Values::Calls(bytes) = &mut self.values {
            if n_variants.saturating_mul(stride) > self.budget_bytes {
                return false;
            }
            let held = bytes.len();
            bytes.resize(n_variants * stride, 0);
            let all_calls = bytes[held..]
                .par_chunks_mut(stride)
                .zip(block.par_chunks(n_samples))
                .all(|(bytes, dosages)| pack_calls(bytes, dosages));
            if all_calls {
                self.n_variants = n_variants;
                return true;
            }
        }
        let needed = n_variants
            .saturating_mul(n_samples)
            .saturating_mul(size_of::<f64>());
        if needed > self.budget_bytes {
            return false;
        }
        if let Values::Calls(bytes) = &self.values {
            let mut dosages = vec![0.0; self.n_variants * n_samples];
            dosages
                .par_chunks_mut(n_samples)
                .zip(bytes.par_chunks(stride))
                .for_each(|(dosages, bytes)| unpack_calls(bytes, dosages));
            self.values = Values::Dosages(dosages);
        }
        if let Values::Dosages(dosages) = &mut self.values {
            dosages.extend_from_slice(block);
        }
        self.n_variants = n_variants;
        true
    }
}

impl VariantBlockSource for GenotypeStore {
    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.n_variants
    }

    fn for_each_block(
        &mut self,
        width: usize,
        progress: &StageProgress,
        take: TakeBlock<'_>,
    ) -> Result<usize, HwePcaError> {
        let people = self.n_samples;
        let mut blocks = Blocks::new(people, width, progress, None, take)?;
        blocks.add(self.n_variants, |variant, copies| match &self.values {
            Values::Calls(bytes) => {
                let stride = people.div_ceil(4);
                unpack_calls(&bytes[variant * stride..][..stride], copies);
            }
            Values::Dosages(dosages) => copies.copy_from_slice(&dosages[variant * people..][..people]),
        })?;
        blocks.finish()
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        match &self.values {
            Values::Calls(bytes) => Some(HardCallPacked::new(
                bytes,
                self.n_samples.div_ceil(4),
                self.n_variants,
            )),
            Values::Dosages(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::testing::silent;

    const SAMPLES: usize = 7;
    const VARIANTS: usize = 9;

    fn genotypes(dosage_at: Option<usize>) -> Vec<f64> {
        (0..SAMPLES * VARIANTS)
            .map(|index| match index * 5 % 11 {
                _ if Some(index) == dosage_at => 0.25,
                4 => f64::NAN,
                value => (value % 3) as f64,
            })
            .collect()
    }

    fn drain(store: &mut GenotypeStore, block: usize) -> Vec<f64> {
        let mut all = Vec::new();
        let given = store.for_each_block(block, &silent(), &mut |first, values| {
            assert_eq!(first * SAMPLES, all.len());
            all.extend_from_slice(values);
            Ok(())
        });
        assert_eq!(given.expect("a pass"), VARIANTS);
        all
    }

    fn assert_same(lhs: &[f64], rhs: &[f64]) {
        assert_eq!(lhs.len(), rhs.len());
        for (lhs, rhs) in lhs.iter().zip(rhs) {
            assert!(lhs == rhs || lhs.is_nan() && rhs.is_nan(), "{lhs} {rhs}");
        }
    }

    /// A row is unpacked for as many people as are asked for, whatever its last byte holds past them.
    #[test]
    fn a_packed_row_gives_the_calls_of_its_people() {
        let bytes = [0b00_01_10_11, 0b11_10_01_00, 0b01_11_00_10];
        let copies = [
            2.0,
            1.0,
            f64::NAN,
            0.0,
            0.0,
            f64::NAN,
            1.0,
            2.0,
            1.0,
            0.0,
            2.0,
            f64::NAN,
        ];
        for people in 1..=copies.len() {
            let mut unpacked = vec![-1.0; people];
            unpack_calls(&bytes[..people.div_ceil(4)], &mut unpacked);
            assert_same(&unpacked, &copies[..people]);
        }
    }

    /// Hard calls come back from 2 bits, and a dosage in any block turns the
    /// whole store to f64 without losing what came earlier.
    #[test]
    fn a_store_returns_what_was_pushed() {
        for dosage_at in [None, Some(3), Some(4 * SAMPLES), Some(9 * SAMPLES - 1)] {
            let data = genotypes(dosage_at);
            let mut store = GenotypeStore::new(SAMPLES, 0, 1 << 20);
            assert!(data.chunks(4 * SAMPLES).all(|block| store.push(block)));
            assert_eq!(store.n_variants(), VARIANTS);
            assert_eq!(store.hard_call_packed().is_some(), dosage_at.is_none());
            for block in [1, 4, 20] {
                assert_same(&drain(&mut store, block), &data);
            }
        }
    }

    /// The budget holds whether or not the number of variants is known, at both
    /// widths.
    #[test]
    fn a_store_never_outgrows_its_budget() {
        let packed_bytes = VARIANTS * SAMPLES.div_ceil(4);
        for expected in [0, VARIANTS, 100 * VARIANTS] {
            for (dosage_at, needed) in [(None, packed_bytes), (Some(5), SAMPLES * VARIANTS * 8)] {
                let data = genotypes(dosage_at);
                for (budget, fits) in [(needed, true), (needed - 1, false)] {
                    let mut store = GenotypeStore::new(SAMPLES, expected, budget);
                    let kept = data.chunks(2 * SAMPLES).all(|block| store.push(block));
                    assert_eq!(kept, fits, "{expected} variants expected, {budget} bytes");
                }
            }
        }
    }
}
