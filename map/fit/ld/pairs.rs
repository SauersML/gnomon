//! The r² of two markers, from their packed calls or their dosages.

use crate::map::genotypes::even_bits;
use std::simd::Simd;
use std::simd::num::SimdFloat;

/// One variant's genotypes in the form the pair kernels consume.
pub(super) enum LdVariantCodes {
    /// A slot between uses; never paired.
    Empty,
    /// Hard calls as three bitplanes over samples.
    HardCall(LdBitplanes),
    /// Anything that is not exactly `0`, `1`, `2` or missing, imputed dosages
    /// typically: distances from the mean of the calls, 0 where one is missing, and
    /// the sum of their squares.
    Dosage { values: Vec<f64>, spread: f64 },
}

impl LdVariantCodes {
    /// Re-encodes one variant's PLINK 2-bit codes in place and returns its
    /// moments; see [`LdBitplanes::fill_packed`].
    pub(super) fn fill_packed(
        &mut self,
        bytes: &[u8],
        n_samples: usize,
        swapped: bool,
    ) -> (f64, f64, usize) {
        let mut planes = match std::mem::replace(self, LdVariantCodes::Empty) {
            LdVariantCodes::HardCall(planes) => planes,
            LdVariantCodes::Dosage { .. } | LdVariantCodes::Empty => LdBitplanes::default(),
        };
        planes.fill_packed(bytes, n_samples, swapped);
        let moments = planes.moments();
        *self = LdVariantCodes::HardCall(planes);
        moments
    }

    /// Re-encodes `column` in place, reusing whichever buffers the slot held.
    pub(super) fn fill(&mut self, column: &[f64]) {
        let mut planes = match std::mem::replace(self, LdVariantCodes::Empty) {
            LdVariantCodes::HardCall(planes) => planes,
            LdVariantCodes::Dosage { .. } | LdVariantCodes::Empty => LdBitplanes::default(),
        };
        if planes.fill(column) {
            *self = LdVariantCodes::HardCall(planes);
            return;
        }

        let calls = || column.iter().copied().filter(|value| value.is_finite());
        let mean = calls().sum::<f64>() / calls().count() as f64;
        let distance = |&value: &f64| if value.is_finite() { value - mean } else { 0.0 };
        let values: Vec<f64> = column.iter().map(distance).collect();
        // Rounding of the mean must not make a marker without variation look like one with.
        let first = calls().next();
        let varies = calls().any(|value| Some(value) != first);
        let spread = if varies { dot(&values, &values) } else { 0.0 };
        *self = LdVariantCodes::Dosage { values, spread };
    }

    fn spread(&self) -> f64 {
        match self {
            LdVariantCodes::HardCall(planes) => planes.spread(),
            LdVariantCodes::Dosage { spread, .. } => *spread,
            LdVariantCodes::Empty => unreachable!("a slot is filled before it is paired"),
        }
    }
}

/// Bit `s` of each plane describes sample `s`: observed at all, observed as a
/// heterozygote, observed as an alternate homozygote. `het` and `alt` are
/// disjoint and both lie inside `present`, so the genotype is `het + 2·alt`.
#[derive(Default)]
pub(super) struct LdBitplanes {
    present: Vec<u64>,
    het: Vec<u64>,
    alt: Vec<u64>,
    /// Population counts of the three planes over the whole cohort.
    observed: u64,
    het_count: u64,
    alt_count: u64,
}

impl LdBitplanes {
    /// Packs a raw genotype column. Returns `false`, with the planes
    /// unspecified, the moment a finite value other than `0`, `1` or `2` is
    /// seen; non-finite values are missing, as they are everywhere in the fit.
    fn fill(&mut self, column: &[f64]) -> bool {
        if !self.fill_planes(column) {
            return false;
        }
        self.count_planes();
        true
    }

    /// Packs one variant straight from its PLINK 2-bit codes, planes exactly
    /// as [`Self::fill`] packs the decoded column.
    ///
    /// A code's low bit is set for a missing call and for the dosage-2
    /// homozygote, its high bit for the heterozygote and the dosage-2
    /// homozygote, so each plane is bit arithmetic on the even and odd bits of
    /// the bytes. `swapped` exchanges the two homozygotes, as a swapped allele
    /// match does; heterozygotes and missing calls stay where they are.
    fn fill_packed(&mut self, bytes: &[u8], n_samples: usize, swapped: bool) {
        let words = n_samples.div_ceil(64);
        self.present.clear();
        self.het.clear();
        self.alt.clear();
        for word in 0..words {
            // Sixteen codes to a byte pair of words: bytes `16w..16w + 16`
            // hold samples `64w..64w + 64`, the last pair zero-padded.
            let start = word * 16;
            let chunk = &bytes[start..(start + 16).min(bytes.len())];
            let mut buffer = [0u8; 16];
            buffer[..chunk.len()].copy_from_slice(chunk);
            let first = u64::from_le_bytes(buffer[..8].try_into().expect("eight bytes"));
            let second = u64::from_le_bytes(buffer[8..].try_into().expect("eight bytes"));
            let low = even_bits(first) | (even_bits(second) << 32);
            let high = even_bits(first >> 1) | (even_bits(second >> 1) << 32);
            let samples = (n_samples - word * 64).min(64);
            let valid = if samples == 64 {
                u64::MAX
            } else {
                (1u64 << samples) - 1
            };
            let dosage_two = if swapped { !(low | high) } else { low & high };
            self.present.push((high | !low) & valid);
            self.het.push(high & !low & valid);
            self.alt.push(dosage_two & valid);
        }
        self.count_planes();
    }

    fn count_planes(&mut self) {
        let count =
            |plane: &[u64]| -> u64 { plane.iter().map(|word| word.count_ones() as u64).sum() };
        self.observed = count(&self.present);
        self.het_count = count(&self.het);
        self.alt_count = count(&self.alt);
    }

    /// `(sum, sum of squares, calls)` of the dosages: the integer moments the
    /// allele statistics are finalized from, in the form every decoding pass
    /// accumulates them.
    fn moments(&self) -> (f64, f64, usize) {
        (
            (self.het_count + 2 * self.alt_count) as f64,
            (self.het_count + 4 * self.alt_count) as f64,
            self.observed as usize,
        )
    }

    /// Every sample observed, so restricting a partner to this marker's
    /// observed samples leaves the partner untouched.
    fn is_complete(&self, n_samples: usize) -> bool {
        self.observed == n_samples as u64
    }

    fn fill_planes(&mut self, column: &[f64]) -> bool {
        let words = column.len().div_ceil(64);
        self.present.clear();
        self.present.resize(words, 0);
        self.het.clear();
        self.het.resize(words, 0);
        self.alt.clear();
        self.alt.resize(words, 0);

        for (word, chunk) in column.chunks(64).enumerate() {
            let mut present = 0u64;
            let mut het = 0u64;
            let mut alt = 0u64;
            let mut other = false;
            for (bit, &value) in chunk.iter().enumerate() {
                let zero = value == 0.0;
                let one = value == 1.0;
                let two = value == 2.0;
                other |= value.is_finite() & !(zero | one | two);
                present |= ((zero | one | two) as u64) << bit;
                het |= (one as u64) << bit;
                alt |= (two as u64) << bit;
            }
            if other {
                return false;
            }
            self.present[word] = present;
            self.het[word] = het;
            self.alt[word] = alt;
        }
        true
    }

    /// The sum of the calls' squared distances from their mean, exactly 0 where they
    /// are all the same.
    fn spread(&self) -> f64 {
        let (sum, squares, calls) = self.moments();
        squares - sum * sum / calls.max(1) as f64
    }

    /// Every sample's distance from the mean of the calls, 0 where one is missing.
    fn centred(&self, n_samples: usize) -> Vec<f64> {
        let (sum, _, calls) = self.moments();
        let mean = sum / calls as f64;
        let bit = |plane: &[u64], sample: usize| ((plane[sample / 64] >> (sample % 64)) & 1) as f64;
        (0..n_samples)
            .map(|sample| {
                let call = bit(&self.het, sample) + 2.0 * bit(&self.alt, sample);
                bit(&self.present, sample) * (call - mean)
            })
            .collect()
    }
}

/// Sums over the samples that two hard-call markers `i` and `j` both have a call for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LdPairSums {
    count: f64,
    sum_i: f64,
    sum_j: f64,
    cross: f64,
}

/// The pairs of one marker `i` with every earlier marker it is paired with:
/// `r2[t]` is [`ld_pair_r2`] of the pair `(i, first_partner + t)`.
///
/// The estimate is a pure function of the pair, so every window that holds
/// both markers reads the same number.
pub(super) struct LdPairRow {
    pub(super) first_partner: usize,
    pub(super) r2: Vec<f64>,
}

/// [`LdPairSums`] of two hard-call markers, from bit counts.
///
/// Restricting to the shared samples is one `AND` with the joint presence
/// mask, after which every sum is a population count: the genotype is
/// `het + 2·alt`, so its sum is `|het| + 2|alt|`, and the cross-product breaks
/// into the four het/alt intersections. All of it is exact integer arithmetic.
///
/// A marker observed in every sample restricts nothing, so its partner's
/// marginal counts are the partner's cohort totals and the kernel need not
/// count them again. Every path produces the same integers.
fn hard_call_pair_sums(i: &LdBitplanes, j: &LdBitplanes, n_samples: usize) -> LdPairSums {
    let whole = |planes: &LdBitplanes| planes.het_count + 2 * planes.alt_count;
    let (count, sum_i, sum_j) = match (i.is_complete(n_samples), j.is_complete(n_samples)) {
        (true, true) => (i.observed, whole(i), whole(j)),
        (true, false) => (j.observed, hard_call_sum_within(i, &j.present), whole(j)),
        (false, true) => (i.observed, whole(i), hard_call_sum_within(j, &i.present)),
        (false, false) => {
            let shared = i.present.iter().zip(&j.present);
            (
                shared.map(|(pi, pj)| (pi & pj).count_ones() as u64).sum(),
                hard_call_sum_within(i, &j.present),
                hard_call_sum_within(j, &i.present),
            )
        }
    };
    LdPairSums {
        count: count as f64,
        sum_i: sum_i as f64,
        sum_j: sum_j as f64,
        cross: hard_call_cross(i, j) as f64,
    }
}

/// `Σ g_i·g_j` of two hard-call markers.
///
/// Each plane already lies inside its own marker's `present`, so every
/// intersection lies inside the shared samples without masking.
fn hard_call_cross(i: &LdBitplanes, j: &LdBitplanes) -> u64 {
    let mut het_het = 0u64;
    let mut het_alt = 0u64;
    let mut alt_alt = 0u64;
    for (((&hi, &ai), &hj), &aj) in i.het.iter().zip(&i.alt).zip(&j.het).zip(&j.alt) {
        het_het += (hi & hj).count_ones() as u64;
        // `hi & aj` lives on i's het bits and `ai & hj` on i's alt bits, which
        // are disjoint, so one count covers both mixed terms.
        het_alt += ((hi & aj) | (ai & hj)).count_ones() as u64;
        alt_alt += (ai & aj).count_ones() as u64;
    }
    het_het + 2 * het_alt + 4 * alt_alt
}

/// `Σ g` of `planes` over the samples in `mask`.
fn hard_call_sum_within(planes: &LdBitplanes, mask: &[u64]) -> u64 {
    let mut het = 0u64;
    let mut alt = 0u64;
    for ((&h, &a), &m) in planes.het.iter().zip(&planes.alt).zip(mask) {
        het += (h & m).count_ones() as u64;
        alt += (a & m).count_ones() as u64;
    }
    het + 2 * alt
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let mut sum = Simd::<f64, 4>::splat(0.0);
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        sum += Simd::from_array(*x) * Simd::from_array(*y);
    }
    sum.reduce_sum() + a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum::<f64>()
}

/// The unbiased estimate of the r² of two markers in the matrix the fit decomposes,
/// where a missing call is at its marker's mean.
///
/// Each marker is a vector over the same people there, whatever calls it lacks. With
/// `u` that vector at length 1, `r²` is the scalar product of `uuᵀ` and `vvᵀ`, and
/// both have the same component `1/√(n−1)` along the identity on the vectors of mean
/// 0. The estimate takes that component out, which leaves scalar products, so the
/// table of any set of markers is positive semidefinite, with 1 on its diagonal.
///
/// Two unlinked markers have an estimate below 0 as often as above, and it stays
/// there. Cut off at 0, the chance links of a marker with the thousand others in its
/// window would add up to a real one.
///
/// A marker that does not vary is linked to none.
pub(super) fn ld_pair_r2(i: &LdVariantCodes, j: &LdVariantCodes, n_samples: usize) -> f64 {
    let spread = i.spread() * j.spread();
    if n_samples < 3 || spread == 0.0 {
        return 0.0;
    }
    let cross = match (i, j) {
        (LdVariantCodes::HardCall(i), LdVariantCodes::HardCall(j)) => {
            let sums = hard_call_pair_sums(i, j, n_samples);
            let [mean_i, mean_j] = [i, j].map(|planes| {
                let (sum, _, calls) = planes.moments();
                sum / calls as f64
            });
            sums.cross - mean_i * sums.sum_j - mean_j * sums.sum_i + sums.count * mean_i * mean_j
        }
        (LdVariantCodes::Dosage { values: i, .. }, LdVariantCodes::Dosage { values: j, .. }) => {
            dot(i, j)
        }
        (LdVariantCodes::HardCall(calls), LdVariantCodes::Dosage { values, .. })
        | (LdVariantCodes::Dosage { values, .. }, LdVariantCodes::HardCall(calls)) => {
            dot(&calls.centred(n_samples), values)
        }
        (LdVariantCodes::Empty, _) | (_, LdVariantCodes::Empty) => {
            unreachable!("a slot is filled before it is paired")
        }
    };
    let n = n_samples as f64;
    ((n - 1.0) * (cross * cross / spread) - 1.0) / (n - 2.0)
}

#[cfg(test)]
mod tests;
