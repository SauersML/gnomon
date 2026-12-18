//! The r² of two markers, from their packed calls or their dosages.

use crate::map::genotypes::even_bits;
use crate::map::model::finite_moments;
use crate::map::store::pack_calls;
use std::simd::Simd;
use std::simd::num::SimdFloat;

/// One marker in the form its pairs are counted in.
pub(super) struct Marker {
    /// The sum of its calls, the sum of their squares, and how many there are.
    pub(super) moments: (f64, f64, usize),
    mean: f64,
    /// The sum of the calls' squared distances from their mean, exactly 0 where they
    /// are all the same.
    spread: f64,
    values: Values,
}

enum Values {
    Calls(Planes),
    /// Distances from the mean of the calls, 0 where one is missing. For anything that is
    /// not exactly `0`, `1`, `2` or missing, imputed dosages typically.
    Dosages(Vec<f64>),
}

/// Bit `s` of each plane describes sample `s`: observed at all, observed as a
/// heterozygote, observed as an alternate homozygote. `het` and `alt` are
/// disjoint and both lie inside `present`, so the genotype is `het + 2·alt`.
struct Planes {
    present: Vec<u64>,
    het: Vec<u64>,
    alt: Vec<u64>,
    /// Every sample is observed.
    complete: bool,
}

impl Marker {
    /// From PLINK 2-bit codes, four to a byte.
    ///
    /// A code's low bit is set for a missing call and for the dosage-2
    /// homozygote, its high bit for the heterozygote and the dosage-2
    /// homozygote, so each plane is bit arithmetic on the even and odd bits of
    /// the bytes. `swapped` exchanges the two homozygotes, as a swapped allele
    /// match does; heterozygotes and missing calls stay where they are.
    pub(super) fn from_codes(bytes: &[u8], n_samples: usize, swapped: bool) -> Self {
        let words = n_samples.div_ceil(64);
        let [mut present, mut het, mut alt] = [(); 3].map(|()| Vec::with_capacity(words));
        for (word, chunk) in bytes.chunks(16).take(words).enumerate() {
            let mut codes = [0u8; 16];
            codes[..chunk.len()].copy_from_slice(chunk);
            let codes = u128::from_le_bytes(codes);
            let halves = [codes as u64, (codes >> 64) as u64];
            let [low, high] = [0, 1].map(|bit| {
                let [first, second] = halves.map(|half| even_bits(half >> bit));
                first | (second << 32)
            });
            let valid = u64::MAX >> (64 - (n_samples - word * 64).min(64));
            let two = if swapped { !(low | high) } else { low & high };
            present.push((high | !low) & valid);
            het.push(high & !low & valid);
            alt.push(two & valid);
        }
        let [calls, ones, twos] = [&present, &het, &alt].map(|plane| {
            plane
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum::<u64>()
        });
        let (sum, squares) = ((ones + 2 * twos) as f64, (ones + 4 * twos) as f64);
        Self {
            moments: (sum, squares, calls as usize),
            mean: sum / calls as f64,
            spread: squares - sum * sum / calls.max(1) as f64,
            values: Values::Calls(Planes {
                present,
                het,
                alt,
                complete: calls == n_samples as u64,
            }),
        }
    }

    /// From dosages, those that are not finite missing.
    pub(super) fn from_dosages(dosages: &[f64]) -> Self {
        let mut codes = vec![0; dosages.len().div_ceil(4)];
        if pack_calls(&mut codes, dosages) {
            return Self::from_codes(&codes, dosages.len(), false);
        }
        let moments = finite_moments(dosages);
        let mean = moments.0 / moments.2 as f64;
        let distance = |&value: &f64| if value.is_finite() { value - mean } else { 0.0 };
        let distances: Vec<f64> = dosages.iter().map(distance).collect();
        // Rounding of the mean must not make a marker without variation look like one with.
        let mut calls = dosages.iter().filter(|value| value.is_finite());
        let first = calls.next();
        let varies = calls.any(|value| Some(value) != first);
        Self {
            moments,
            mean,
            spread: if varies {
                dot(&distances, &distances)
            } else {
                0.0
            },
            values: Values::Dosages(distances),
        }
    }

    /// The unbiased estimate of the r² with `other` in the matrix the fit decomposes,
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
    pub(super) fn r2(&self, other: &Self, n_samples: usize) -> f64 {
        let spread = self.spread * other.spread;
        if n_samples < 3 || spread == 0.0 {
            return 0.0;
        }
        let cross = match (&self.values, &other.values) {
            (Values::Calls(i), Values::Calls(j)) => {
                let (sum_i, sum_j) = (self.sum_within(i, j), other.sum_within(j, i));
                let shared = match (i.complete, j.complete) {
                    (true, _) => other.moments.2 as u64,
                    (_, true) => self.moments.2 as u64,
                    _ => {
                        let shared = i.present.iter().zip(&j.present);
                        shared.map(|(i, j)| u64::from((i & j).count_ones())).sum()
                    }
                };
                product(i, j) as f64 - self.mean * sum_j - other.mean * sum_i
                    + shared as f64 * self.mean * other.mean
            }
            (Values::Dosages(i), Values::Dosages(j)) => dot(i, j),
            (Values::Calls(i), Values::Dosages(j)) => dot(&i.distances(self.mean, n_samples), j),
            (Values::Dosages(i), Values::Calls(j)) => dot(&j.distances(other.mean, n_samples), i),
        };
        let n = n_samples as f64;
        ((n - 1.0) * (cross * cross / spread) - 1.0) / (n - 2.0)
    }

    /// The sum of the calls, which are in `planes`, over the samples that `other` has too.
    /// Where that has all of them, nothing needs to be counted again.
    fn sum_within(&self, planes: &Planes, other: &Planes) -> f64 {
        if other.complete {
            return self.moments.0;
        }
        let [mut one, mut two] = [0u64; 2];
        for ((&het, &alt), &shared) in planes.het.iter().zip(&planes.alt).zip(&other.present) {
            one += u64::from((het & shared).count_ones());
            two += u64::from((alt & shared).count_ones());
        }
        (one + 2 * two) as f64
    }
}

impl Planes {
    /// Every sample's distance from `mean`, 0 where a call is missing.
    fn distances(&self, mean: f64, n_samples: usize) -> Vec<f64> {
        let bit = |plane: &[u64], sample: usize| ((plane[sample / 64] >> (sample % 64)) & 1) as f64;
        (0..n_samples)
            .map(|sample| {
                let call = bit(&self.het, sample) + 2.0 * bit(&self.alt, sample);
                bit(&self.present, sample) * (call - mean)
            })
            .collect()
    }
}

/// The sum of the products of two markers' calls. The planes lie inside their own marker's
/// `present`, so a sample without one of the calls adds nothing.
fn product(i: &Planes, j: &Planes) -> u64 {
    let [mut one, mut two, mut four] = [0u64; 3];
    for (((&hi, &ai), &hj), &aj) in i.het.iter().zip(&i.alt).zip(&j.het).zip(&j.alt) {
        one += u64::from((hi & hj).count_ones());
        // `hi & aj` lives on i's het bits and `ai & hj` on i's alt bits, which
        // are disjoint, so one count covers both mixed terms.
        two += u64::from(((hi & aj) | (ai & hj)).count_ones());
        four += u64::from((ai & aj).count_ones());
    }
    one + 2 * two + 4 * four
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

#[cfg(test)]
mod tests;
