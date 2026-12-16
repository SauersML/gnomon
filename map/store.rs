//! Genotypes a fit keeps in memory, so that its later passes do not read the
//! input again.

use super::fit::{HardCallPacked, VariantBlockSource};
use super::variant_filter::VariantKey;
use rayon::prelude::*;
use std::convert::Infallible;

/// The four calls of every packed byte: codes 0, 2 and 3 are dosages 0, 1 and
/// 2, and code 1 is a missing call.
static CALLS: [[f64; 4]; 256] = {
    let dosages = [0.0, f64::NAN, 1.0, 2.0];
    let mut table = [[0.0; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut lane = 0;
        while lane < 4 {
            table[byte][lane] = dosages[(byte >> (2 * lane)) & 0b11];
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

fn unpack_calls(bytes: &[u8], dosages: &mut [f64]) {
    for (byte, dosages) in bytes.iter().zip(dosages.chunks_mut(4)) {
        dosages.copy_from_slice(&CALLS[usize::from(*byte)][..dosages.len()]);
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
    cursor: usize,
}

impl GenotypeStore {
    /// An empty store. `None` when `expected_variants`, which is 0 if unknown,
    /// cannot fit even at 2 bits a call.
    pub(crate) fn new(
        n_samples: usize,
        expected_variants: usize,
        budget_bytes: usize,
    ) -> Option<Self> {
        let expected_bytes = n_samples.div_ceil(4).checked_mul(expected_variants)?;
        (n_samples > 0 && expected_bytes <= budget_bytes).then(|| Self {
            n_samples,
            n_variants: 0,
            values: Values::Calls(Vec::with_capacity(expected_bytes)),
            budget_bytes,
            cursor: 0,
        })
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

    fn clear(&mut self) {
        self.values = match std::mem::replace(&mut self.values, Values::Calls(Vec::new())) {
            Values::Calls(mut bytes) => {
                bytes.clear();
                Values::Calls(bytes)
            }
            Values::Dosages(_) => Values::Calls(Vec::new()),
        };
        self.n_variants = 0;
        self.cursor = 0;
    }
}

impl VariantBlockSource for GenotypeStore {
    type Error = Infallible;

    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.n_variants
    }

    fn reset(&mut self) -> Result<(), Infallible> {
        self.cursor = 0;
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Infallible> {
        let n_samples = self.n_samples;
        let variants = self.cursor..(self.cursor + max_variants).min(self.n_variants);
        self.cursor = variants.end;
        let storage = &mut storage[..variants.len() * n_samples];
        match &self.values {
            Values::Calls(bytes) => {
                let stride = n_samples.div_ceil(4);
                storage
                    .par_chunks_mut(n_samples)
                    .zip(bytes[variants.start * stride..].par_chunks(stride))
                    .for_each(|(dosages, bytes)| unpack_calls(bytes, dosages));
            }
            Values::Dosages(dosages) => storage
                .copy_from_slice(&dosages[variants.start * n_samples..variants.end * n_samples]),
        }
        Ok(variants.len())
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        Some((self.cursor, Some(self.n_variants)))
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

enum Cache {
    Off,
    /// Collects the first pass that reads the source to its end.
    Filling(GenotypeStore),
    Ready(GenotypeStore),
}

/// A source that is read once, if its genotypes fit the budget, and served from
/// memory after that.
pub(crate) struct CachedVariantBlockSource<'a, S> {
    source: &'a mut S,
    cache: Cache,
}

impl<'a, S: VariantBlockSource> CachedVariantBlockSource<'a, S> {
    /// `budget_bytes` of 0 caches nothing, and neither does a source with a
    /// packed view: that view already is what this would build.
    pub(crate) fn new(source: &'a mut S, budget_bytes: usize) -> Self {
        let cache = if budget_bytes == 0 || source.hard_call_packed().is_some() {
            Cache::Off
        } else {
            GenotypeStore::new(source.n_samples(), source.n_variants(), budget_bytes)
                .map_or(Cache::Off, Cache::Filling)
        };
        Self { source, cache }
    }
}

impl<S: VariantBlockSource> VariantBlockSource for CachedVariantBlockSource<'_, S> {
    type Error = S::Error;

    fn n_samples(&self) -> usize {
        self.source.n_samples()
    }

    fn n_variants(&self) -> usize {
        match &self.cache {
            Cache::Ready(store) => store.n_variants(),
            Cache::Off | Cache::Filling(_) => self.source.n_variants(),
        }
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        match &mut self.cache {
            Cache::Ready(store) => {
                let Ok(()) = store.reset();
                return Ok(());
            }
            Cache::Filling(store) => store.clear(),
            Cache::Off => {}
        }
        self.source.reset()
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if max_variants == 0 {
            return Ok(0);
        }
        if let Cache::Ready(store) = &mut self.cache {
            let Ok(filled) = store.next_block_into(max_variants, storage);
            return Ok(filled);
        }
        let filled = self.source.next_block_into(max_variants, storage)?;
        self.cache = match std::mem::replace(&mut self.cache, Cache::Off) {
            Cache::Filling(mut store) if filled > 0 => {
                if store.push(&storage[..filled * store.n_samples]) {
                    Cache::Filling(store)
                } else {
                    Cache::Off
                }
            }
            Cache::Filling(mut store) if store.n_variants > 0 => {
                store.cursor = store.n_variants;
                Cache::Ready(store)
            }
            _ => Cache::Off,
        };
        Ok(filled)
    }

    fn next_standardized_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
        allele_frequencies: &[f64],
        variant_scales: &[f64],
        ld_weights: Option<&[f64]>,
    ) -> Result<Option<usize>, Self::Error> {
        if !matches!(self.cache, Cache::Off) {
            return Ok(None);
        }
        self.source.next_standardized_block_into(
            max_variants,
            storage,
            allele_frequencies,
            variant_scales,
            ld_weights,
        )
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        match self.cache {
            Cache::Ready(_) => None,
            Cache::Off | Cache::Filling(_) => self.source.progress_bytes(),
        }
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        match &self.cache {
            Cache::Ready(store) => store.progress_variants(),
            Cache::Off | Cache::Filling(_) => self.source.progress_variants(),
        }
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        self.source.block_variant_keys()
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        self.source.take_variant_keys()
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        match &mut self.cache {
            Cache::Ready(store) => store.hard_call_packed(),
            Cache::Filling(_) => None,
            Cache::Off => self.source.hard_call_packed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::fit::DenseBlockSource;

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

    fn drain<S: VariantBlockSource>(source: &mut S, block: usize) -> Vec<f64>
    where
        S::Error: std::fmt::Debug,
    {
        source.reset().expect("reset");
        let mut storage = vec![-1.0; SAMPLES * block];
        let mut all = Vec::new();
        loop {
            let filled = source.next_block_into(block, &mut storage).expect("block");
            if filled == 0 {
                return all;
            }
            all.extend_from_slice(&storage[..SAMPLES * filled]);
        }
    }

    fn assert_same(lhs: &[f64], rhs: &[f64]) {
        assert_eq!(lhs.len(), rhs.len());
        for (lhs, rhs) in lhs.iter().zip(rhs) {
            assert!(lhs == rhs || lhs.is_nan() && rhs.is_nan(), "{lhs} {rhs}");
        }
    }

    /// Hard calls come back from 2 bits, and a dosage in any block turns the
    /// whole store to f64 without losing what came earlier.
    #[test]
    fn a_store_returns_what_was_pushed() {
        for dosage_at in [None, Some(3), Some(4 * SAMPLES), Some(9 * SAMPLES - 1)] {
            let data = genotypes(dosage_at);
            let mut source = DenseBlockSource::new(&data, SAMPLES, VARIANTS).expect("source");
            let mut cached = CachedVariantBlockSource::new(&mut source, 1 << 20);
            assert_same(&drain(&mut cached, 4), &data);
            assert!(matches!(cached.cache, Cache::Ready(_)));
            assert_eq!(cached.hard_call_packed().is_some(), dosage_at.is_none());
            for block in [1, 4, 20] {
                assert_same(&drain(&mut cached, block), &data);
            }
        }
    }

    /// The budget holds whether or not the source knows its length, at both
    /// widths, and a source that does not fit is still served whole.
    #[test]
    fn a_store_never_outgrows_its_budget() {
        let packed_bytes = VARIANTS * SAMPLES.div_ceil(4);
        for expected in [0, VARIANTS] {
            for (dosage_at, needed) in [(None, packed_bytes), (Some(5), SAMPLES * VARIANTS * 8)] {
                let data = genotypes(dosage_at);
                for (budget, fits) in [(needed, true), (needed - 1, false)] {
                    let kept =
                        GenotypeStore::new(SAMPLES, expected, budget).is_some_and(|mut store| {
                            data.chunks(2 * SAMPLES).all(|block| store.push(block))
                        });
                    assert_eq!(kept, fits, "{expected} variants expected, {budget} bytes");
                }
            }
        }
        let data = genotypes(None);
        let mut source = DenseBlockSource::new(&data, SAMPLES, VARIANTS).expect("source");
        let mut cached = CachedVariantBlockSource::new(&mut source, packed_bytes - 1);
        for _ in 0..2 {
            assert_same(&drain(&mut cached, 4), &data);
        }
        assert!(matches!(cached.cache, Cache::Off));
    }
}
