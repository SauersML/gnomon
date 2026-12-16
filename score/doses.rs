//! The loop that adds dosages times weights to people's sums.
//!
//! A dosage is an integer below 2^31, and a weight at its score's scale may take far more than the 32
//! bits left beside it in a lane, so a weight is cut into limbs of 24 bits. The products of one limb
//! with a block of rows add up in an i64, eight people at a time, and a person's limbs are put
//! together once a block. Every sum is exact, so no choice of tiles or blocks can alter a bit.

/// Bits of a weight's limb: with a dosage's 31 and the rows of a block, below the sign of an i64.
const LIMB_BITS: u32 = 24;
const BLOCK_ROWS: usize = 128;
/// The most limbs a weight takes: its magnitude times two copies is below 2^126.
const MOST_LIMBS: usize = 6;
/// People whose sums a block of rows keeps in cache.
const TILE: usize = 1024;
/// The mark of a dosage that is not known.
pub(crate) const MISSING: i32 = i32::MIN;

/// What a copy of one allele of a row of dosages adds to a score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DoseTerm {
    pub(crate) row: u32,
    /// Whether it counts the row's first allele: two copies less the dosage. Everyone has the two
    /// from elsewhere, so here the dosage is taken off, and off a person without one both.
    pub(crate) first: bool,
    pub(crate) weight: i128,
}

/// The limbs of [`add_doses`], a tile of people each.
pub(crate) struct Limbs(Vec<[i64; TILE]>);

impl Limbs {
    pub(crate) const BYTES: usize = MOST_LIMBS * TILE * size_of::<i64>();

    pub(crate) fn new() -> Self {
        Self(vec![[0; TILE]; MOST_LIMBS])
    }
}

/// Adds `terms` to the sums of the people from `first`. `digits` holds a dosage for each of `people`,
/// row after row, and `two` is that of two copies.
pub(crate) fn add_doses(
    digits: &[i32],
    people: usize,
    terms: &[DoseTerm],
    two: i32,
    first: usize,
    sums: &mut [i128],
    limbs: &mut Limbs,
) {
    for (tile, sums) in sums.chunks_mut(TILE).enumerate() {
        let start = first + tile * TILE;
        for block in terms.chunks(BLOCK_ROWS) {
            let most = block.iter().map(|term| term.weight.unsigned_abs()).max().unwrap_or(0);
            let used = (u128::BITS - most.leading_zeros()).div_ceil(LIMB_BITS) as usize;
            let limbs = &mut limbs.0[..used];
            for limb in &mut *limbs {
                limb[..sums.len()].fill(0);
            }
            for term in block {
                let row = &digits[term.row as usize * people + start..][..sums.len()];
                let (sign, unknown) = if term.first { (-1, two) } else { (1, 0) };
                let mut left = term.weight.unsigned_abs();
                let sign = if term.weight < 0 { -sign } else { sign };
                for limb in &mut *limbs {
                    let part = sign * (left & ((1 << LIMB_BITS) - 1)) as i32;
                    left >>= LIMB_BITS;
                    if part != 0 {
                        add_row(row, unknown, part, &mut limb[..sums.len()]);
                    }
                }
            }
            for (at, sum) in sums.iter_mut().enumerate() {
                for (limb, shift) in limbs.iter().zip((0..).step_by(LIMB_BITS as usize)) {
                    *sum += i128::from(limb[at]) << shift;
                }
            }
        }
    }
}

/// Adds `part` times each dosage, `unknown` standing for a missing one.
#[inline(never)]
fn add_row(row: &[i32], unknown: i32, part: i32, sums: &mut [i64]) {
    for (sum, &dosage) in sums.iter_mut().zip(row) {
        let dosage = if dosage == MISSING { unknown } else { dosage };
        *sum += i64::from(dosage) * i64::from(part);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_person_gains_every_dosage_times_its_weight() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (two, bits, people, rows) in [(2_000_000_000, 80, 2500, 300), (32_768, 40, 70, 129), (2, 120, 9, 5), (2_000_000_000, 1, 1, 1)] {
            let digits: Vec<i32> = (0..people * rows)
                .map(|_| match next() % 8 {
                    0 => MISSING,
                    1 => two,
                    _ => (next() % (two as u64 + 1)) as i32,
                })
                .collect();
            let terms: Vec<DoseTerm> = (0..rows as u32)
                .rev()
                .map(|row| {
                    let magnitude = (u128::from(next()) << 64 | u128::from(next())) >> (128 - bits);
                    let weight = if next() % 2 == 0 { magnitude as i128 } else { -(magnitude as i128) };
                    DoseTerm { row, first: next() % 3 == 0, weight: weight >> (next() % 60) }
                })
                .collect();
            let from = people / 3;
            let mut sums = vec![5i128; people - from];
            add_doses(&digits, people, &terms, two, from, &mut sums, &mut Limbs::new());
            for (at, &sum) in sums.iter().enumerate() {
                let want = terms.iter().fold(5i128, |sum, term| {
                    let dosage = digits[term.row as usize * people + from + at];
                    let dosage = match (dosage, term.first) {
                        (MISSING, true) => -two,
                        (MISSING, false) => 0,
                        (dosage, true) => -dosage,
                        (dosage, false) => dosage,
                    };
                    sum + i128::from(dosage) * term.weight
                });
                assert_eq!(sum, want, "{bits} bits, person {}", from + at);
            }
        }
    }
}
