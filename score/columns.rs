//! Each score's sums as exact integers, and the one rounding of a finished sum.
//!
//! A weight is `digits × 10^exponent` and a dose a whole number of its source's unit, so at the scale
//! of a score's finest weight every term is an integer. Most scores take one i64 lane: their finished sum
//! is known to stay below 2^63 in magnitude, so it is exact although lanes add with wrapping
//! arithmetic. Larger sums take several carry-free limbs, a lane each. A score whose weights span more
//! decimal orders than an i128 holds at one scale is split into bands of decimal places, each with its
//! own scale and lanes, which are put together exactly when the sum is rounded.

use crate::calls::Unit;
use crate::score::cells::round_long;
use crate::score::exact::{ExponentGroup, FixedPoint, WeightSpan};
use crate::score::join::Term;
use std::cmp::Reverse;
use std::ops::Range;

/// One scale of a score: its terms count `10^-places` of a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Band {
    places: i32,
    /// The first of its lanes, how many they are, and the bits of each but the last.
    lane: u32,
    limbs: u32,
    bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Column {
    /// In ascending `places`. A weight belongs to the first that has all of its decimal places.
    bands: Vec<Band>,
    /// How one band rounds by one division; `None` where long division has to.
    fixed: Option<FixedPoint>,
}

/// The arithmetic of every score of a run.
#[derive(Debug)]
pub(crate) struct Columns {
    columns: Vec<Column>,
    /// The score each lane belongs to.
    lane_scores: Vec<u32>,
    /// One copy in the unit of the doses.
    one: i32,
}

/// What a row adds to one lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaneTerm {
    pub(crate) lane: u32,
    pub(crate) score: u32,
    /// For each PLINK code of the row: no copy of its second allele, a missing call, one and two.
    pub(crate) adds: [i64; 4],
    /// Whether a missing call counts one missing for the score.
    pub(crate) counts: bool,
}

/// `10^power`, for the powers i128 holds.
const TENS: [i128; 39] = {
    let mut tens = [1i128; 39];
    let mut power = 1;
    while power < tens.len() {
        tens[power] = 10 * tens[power - 1];
        power += 1;
    }
    tens
};

impl Band {
    /// The band for the weights of `groups`, whose exponents descend, times doses of at most `two`;
    /// `None` where their sum may pass 2^126 at one scale. Weights of one exponent never do.
    fn of(groups: &[ExponentGroup], two: u128) -> Option<Self> {
        let finest = groups.last().map_or(0, |finest| -i32::from(finest.exponent));
        // Without decimal places below zero a sum rounds by one division.
        Self::at(finest.max(0), groups, two).or_else(|| Self::at(finest, groups, two))
    }

    fn at(places: i32, groups: &[ExponentGroup], two: u128) -> Option<Self> {
        let (mut bound, mut largest, mut weights) = (0u128, 0u128, 1u64);
        for group in groups {
            let power = usize::try_from(places + i32::from(group.exponent)).ok()?;
            let scale = two.checked_mul(TENS.get(power)?.unsigned_abs())?;
            bound = bound.checked_add(group.sum.checked_mul(scale)?)?;
            largest = largest.max(u128::from(group.largest).checked_mul(scale)?);
            weights = weights.checked_add(group.weights)?;
        }
        if bound >= 1 << 126 {
            return None;
        }
        // The bits of a term with its sign, and those a limb may have for its sum to stay below 2^62.
        let term = u128::BITS - largest.leading_zeros() + 1;
        let room = 62u32.checked_sub(u64::BITS - weights.leading_zeros())?;
        let limbs = if bound < 1 << 63 { 1 } else { (2..=term).find(|&limbs| term.div_ceil(limbs) <= room)? };
        Some(Self { places, lane: 0, limbs, bits: term.div_ceil(limbs) })
    }

    /// The part of `value` that its lane `limb` holds.
    #[inline(always)]
    fn limb(&self, value: i128, limb: u32) -> i64 {
        let value = value >> (limb * self.bits);
        (if limb + 1 < self.limbs { value & ((1 << self.bits) - 1) } else { value }) as i64
    }

    fn lanes(&self) -> Range<usize> {
        self.lane as usize..(self.lane + self.limbs) as usize
    }

    /// The sum that `lanes`, a person's of all scores, hold.
    #[inline(always)]
    fn sum(&self, lanes: &[i64]) -> i128 {
        lanes[self.lanes()].iter().rev().fold(0, |sum, &lane| (sum << self.bits) + i128::from(lane))
    }
}

impl Columns {
    /// The arithmetic of the scores whose weights `spans` count, for doses that count `unit`.
    pub(crate) fn new(spans: &[WeightSpan], unit: Unit) -> Self {
        let (one, decimals, halvings) = match unit {
            Unit::Decimal(places) => (10i32.pow(places.into()), i32::from(places), 0),
            Unit::Binary(places) => (1 << places, 0, i32::from(places)),
        };
        let two = 2 * u128::from(one.unsigned_abs());
        let mut lane_scores = Vec::with_capacity(spans.len());
        let mut columns = Vec::with_capacity(spans.len());
        for (score, span) in (0u32..).zip(spans) {
            let mut groups = span.groups.clone();
            groups.sort_unstable_by_key(|group| Reverse(group.exponent));
            let mut bands = Vec::new();
            let mut rest = &groups[..];
            loop {
                // The most of the weights left, coarsest first, that one band holds.
                let (held, band) = (rest.len().min(1)..=rest.len())
                    .map_while(|held| Some((held, Band::of(&rest[..held], two)?)))
                    .last()
                    .expect("fewer than 2^35 weights of one exponent");
                bands.push(Band { lane: lane_scores.len() as u32, ..band });
                lane_scores.extend(std::iter::repeat_n(score, band.limbs as usize));
                rest = &rest[held..];
                if rest.is_empty() {
                    break;
                }
            }
            let fixed = match bands[..] {
                [Band { places, .. }] => u32::try_from(places + decimals)
                    .ok()
                    .and_then(|power| 5u128.checked_pow(power))
                    .filter(|scale| scale.checked_mul(u128::from(u32::MAX)).is_some())
                    .map(|scale| FixedPoint { exp: -(places + decimals + halvings), scale }),
                _ => None,
            };
            columns.push(Column { bands, fixed });
        }
        Self { columns, lane_scores, one }
    }

    /// The lanes one person's sums take.
    pub(crate) fn lanes(&self) -> usize {
        self.lane_scores.len()
    }

    pub(crate) fn scores(&self) -> usize {
        self.columns.len()
    }

    /// The score each lane belongs to.
    pub(crate) fn lane_scores(&self) -> &[u32] {
        &self.lane_scores
    }

    /// Whether every score has one lane, so that a score is its lane.
    pub(crate) fn one_lane_per_score(&self) -> bool {
        self.lanes() == self.scores()
    }

    /// The most lanes that one weight adds to.
    pub(crate) fn most_limbs(&self) -> usize {
        self.columns.iter().flat_map(|column| &column.bands).map(|band| band.limbs as usize).max().unwrap_or(1)
    }

    /// Two copies in the unit of the doses: the largest dose.
    pub(crate) fn two(&self) -> i32 {
        2 * self.one
    }

    /// The band of its score that `term` belongs to, and its weight there.
    #[inline]
    pub(crate) fn scaled(&self, term: &Term) -> (usize, i128) {
        let exponent = i32::from(term.exponent);
        let bands = &self.columns[term.column as usize].bands;
        let band = bands.iter().position(|band| band.places >= -exponent).expect("the bands hold every weight");
        (band, i128::from(term.digits) * TENS[(bands[band].places + exponent) as usize])
    }

    /// The lanes of a band of `score`.
    pub(crate) fn band_lanes(&self, score: usize, band: usize) -> Range<usize> {
        self.columns[score].bands[band].lanes()
    }

    /// Adds `sum` to a person's `lanes`, those of a band of `score`.
    #[inline]
    pub(crate) fn add(&self, score: usize, band: usize, sum: i128, lanes: &mut [i64]) {
        let band = &self.columns[score].bands[band];
        for (lane, limb) in lanes.iter_mut().zip(0..band.limbs) {
            *lane = lane.wrapping_add(band.limb(sum, limb));
        }
    }

    /// Appends what the hard calls of `term`'s row add to the lanes of its score. Of several lanes,
    /// the first counts the missing calls.
    #[inline]
    pub(crate) fn push(&self, term: &Term, terms: &mut Vec<LaneTerm>) {
        let score = term.column;
        let (band, weight) = self.scaled(term);
        let band = &self.columns[score as usize].bands[band];
        let weight = weight * i128::from(self.one);
        let copies = if term.first { [2, 0, 1, 0] } else { [0, 0, 1, 2] };
        let adds = copies.map(|copies| copies * weight);
        terms.extend((0..band.limbs).map(|limb| LaneTerm {
            lane: band.lane + limb,
            score,
            adds: adds.map(|add| band.limb(add, limb)),
            counts: term.counts && limb == 0,
        }));
    }

    /// The sum of `score` in one person's finished `lanes`, divided by `divisor` and rounded once; 0
    /// where that is 0.
    #[inline]
    pub(crate) fn quotient(&self, score: usize, lanes: &[i64], divisor: u32) -> f64 {
        let column = &self.columns[score];
        match (column.fixed, &column.bands[..]) {
            (Some(fixed), [band]) => fixed.quotient(band.sum(lanes), divisor),
            _ if divisor == 0 => 0.0,
            (_, bands) => {
                // The sums count units, of which `one` make a copy.
                let sums: Vec<(i128, i32)> = bands.iter().map(|band| (band.sum(lanes), band.places)).collect();
                round_long(&sums, u128::from(divisor) * u128::from(self.one.unsigned_abs()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::exact::shortest_decimal;

    /// One weight a row, all of one score: its text, whether it counts the row's first allele, and
    /// the call of the only person.
    type Row = (&'static str, bool, usize);

    fn columns_of(rows: &[Row]) -> (Columns, Vec<Term>) {
        let mut span = WeightSpan::default();
        let terms: Vec<Term> = rows
            .iter()
            .zip(0..)
            .map(|(&(text, first, _), row)| {
                let (digits, exponent) = shortest_decimal(text.parse().expect("a number"));
                span.add(digits, exponent as i16);
                Term { row, column: 0, digits, exponent: exponent as i16, first, counts: true }
            })
            .collect();
        (Columns::new(&[span], Unit::Decimal(0)), terms)
    }

    /// The person's sum as `divisor` parts of it, and the lanes it took.
    fn scored(rows: &[Row], divisor: u32) -> (f64, usize) {
        let (columns, terms) = columns_of(rows);
        let mut lanes = vec![0i64; columns.lanes()];
        let mut adds = Vec::new();
        for (term, &(_, _, code)) in terms.iter().zip(rows) {
            adds.clear();
            columns.push(term, &mut adds);
            for add in &adds {
                lanes[add.lane as usize] = lanes[add.lane as usize].wrapping_add(add.adds[code]);
            }
        }
        (columns.quotient(0, &lanes, divisor), columns.lanes())
    }

    #[test]
    fn sums_are_of_the_written_decimals() {
        // Codes: 0 no copy, 1 missing, 2 one, 3 two.
        assert_eq!(scored(&[("0.1", false, 2), ("0.2", false, 2)], 1), (0.3, 1));
        assert_eq!(scored(&[("0.1", false, 3), ("0.7", false, 1), ("-0.3", false, 2)], 1), (-0.1, 1));
        // Of the first allele: two copies, one and none.
        assert_eq!(scored(&[("0.1", true, 0), ("0.05", true, 2), ("9", true, 3), ("9", true, 1)], 1), (0.25, 1));
        assert_eq!(scored(&[("1", false, 2), ("1", false, 1), ("1", false, 1)], 3), (1.0 / 3.0, 1));
        assert_eq!(scored(&[("300", false, 3), ("0", false, 3)], 1), (600.0, 1));
        assert_eq!(scored(&[("5", false, 3)], 0), (0.0, 1));
        assert_eq!(scored(&[], 7), (0.0, 1));
    }

    #[test]
    fn a_sum_past_one_lane_takes_two_limbs_and_stays_exact() {
        // At three places these weights bound the sum just below 2^63 and just above it.
        assert_eq!(scored(&[("4611686018427387", false, 3), ("0.001", false, 0)], 1), (9223372036854774.0, 1));
        assert_eq!(scored(&[("4611686018427388", false, 3), ("0.001", false, 0)], 1), (9223372036854776.0, 2));
        let wide = [("1e6", false, 3), ("-1e6", false, 3), ("1.2345678901234567e-7", true, 2)];
        assert_eq!(scored(&wide, 1), (1.2345678901234567e-7, 2));
        assert_eq!(scored(&[("-1e6", true, 0), ("1.5e-17", false, 2)], 2), (-1e6, 2));
    }

    #[test]
    fn weights_far_apart_take_bands_and_round_once() {
        let far = [("1e20", false, 2), ("1e-30", false, 2), ("-1e20", true, 2), ("3e-31", false, 3)];
        let (sum, lanes) = scored(&far, 1);
        assert_eq!(sum, 1.6e-30);
        assert!(lanes > 1);
        // 2^53 + 1 lies midway between two f64s: the even one, unless something far smaller is added.
        let tie = [("9007199254740992", false, 2), ("1", false, 2), ("1e-60", false, 2)];
        assert_eq!(scored(&tie[..2], 1), (9007199254740992.0, 1));
        assert_eq!(scored(&tie, 1), (9007199254740994.0, 2));
    }

    #[test]
    fn weights_past_an_i128_at_no_decimal_place_are_scored() {
        assert_eq!(scored(&[("1e40", false, 2), ("-3e41", false, 3)], 1), (-5.9e41, 1));
        assert_eq!(scored(&[("1e300", false, 3)], 4), (5e299, 1));
    }

    /// A million weights of 17 digits, times dosages of nine decimals, pass what two limbs hold.
    #[test]
    fn long_weights_on_dosages_take_three_limbs() {
        let (digits, exponent, weights) = (99_999_999_999_999_999i64, -21i16, 1_000_000u64);
        let largest = digits.unsigned_abs();
        let group = ExponentGroup { exponent, weights, sum: u128::from(largest) * u128::from(weights), largest };
        let columns = Columns::new(&[WeightSpan { groups: vec![group] }], Unit::Decimal(9));
        assert_eq!((columns.lanes(), columns.most_limbs()), (3, 3));
        let term = Term { row: 0, column: 0, digits, exponent, first: false, counts: true };
        let (band, weight) = columns.scaled(&term);
        let mut lanes = [0i64; 3];
        // Everything any weight can add, in as many parts as there are weights, and one part off again.
        let most = weight * i128::from(columns.two());
        for _ in 0..weights {
            columns.add(0, band, most, &mut lanes);
        }
        columns.add(0, band, -most, &mut lanes);
        assert_eq!(columns.columns[0].bands[band].sum(&lanes), most * i128::from(weights - 1));
        assert_eq!(columns.quotient(0, &lanes, 999_999), 2.0 * 99_999_999_999_999_999e-21);
    }

    #[test]
    fn a_missing_call_counts_once_in_the_first_lane() {
        let (columns, terms) = columns_of(&[("1e6", false, 1), ("1e-17", false, 1)]);
        let mut adds = Vec::new();
        columns.push(&terms[0], &mut adds);
        assert_eq!(adds.iter().map(|add| (add.lane, add.counts, add.adds[1])).collect::<Vec<_>>(), [(0, true, 0), (1, false, 0)]);
        assert_eq!(columns.lane_scores(), [0, 0]);
        assert!(!columns.one_lane_per_score());
    }
}
