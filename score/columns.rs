//! Each score's sums as exact integers, and the one rounding of a finished sum.
//!
//! A weight is `digits × 10^exponent` and a call a whole number of copies, so at the scale of a
//! score's finest weight every term is an integer. Most scores take one i64 lane: their finished sum
//! is known to stay below 2^63 in magnitude, so it is exact although lanes add with wrapping
//! arithmetic. Larger sums take two carry-free limbs. A score whose weights span more decimal orders
//! than two limbs hold at one scale is split into bands of decimal places, each with its own scale
//! and lanes, which are put together exactly when the sum is rounded.

use crate::score::cells::round_long;
use crate::score::exact::{ExponentGroup, FixedPoint, Split, WeightSpan};
use crate::score::join::Term;
use std::cmp::Reverse;

/// The most copies of an allele a person has.
const MOST_COPIES: u128 = 2;

/// One scale of a score: its terms count `10^-places`, in one lane or in two limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Band {
    places: i32,
    lane: u32,
    split: Option<Split>,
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

/// The places and the limbs of a band for the weights of `groups`, whose exponents descend; `None`
/// where two limbs cannot hold their sum.
fn band_for(groups: &[ExponentGroup]) -> Option<(i32, Option<Split>)> {
    let places = groups.last().map_or(0, |finest| -i32::from(finest.exponent)).max(0);
    let (mut bound, mut largest, mut weights) = (0u128, 0u128, 0u64);
    for group in groups {
        let power = usize::try_from(places + i32::from(group.exponent)).ok()?;
        let scale = MOST_COPIES.checked_mul(TENS.get(power)?.unsigned_abs())?;
        bound = bound.checked_add(group.sum.checked_mul(scale)?)?;
        largest = largest.max(u128::from(group.largest).checked_mul(scale)?);
        weights = weights.checked_add(group.weights)?;
    }
    if bound < 1 << 63 {
        Some((places, None))
    } else if bound < 1 << 126 {
        Split::plan(u128::BITS - largest.leading_zeros() + 1, weights).map(|split| (places, Some(split)))
    } else {
        None
    }
}

impl Columns {
    /// The arithmetic of the scores called `names`, whose weights `spans` count.
    pub(crate) fn new(spans: &[WeightSpan], names: &[String]) -> Result<Self, String> {
        let mut lane_scores = Vec::with_capacity(spans.len());
        let mut columns = Vec::with_capacity(spans.len());
        for ((score, span), name) in (0u32..).zip(spans).zip(names) {
            let mut groups = span.groups.clone();
            groups.sort_unstable_by_key(|group| Reverse(group.exponent));
            let mut bands = Vec::new();
            let mut rest = &groups[..];
            loop {
                // The most of the weights left, coarsest first, that one band holds.
                let (held, (places, split)) = (rest.len().min(1)..=rest.len())
                    .map_while(|held| Some((held, band_for(&rest[..held])?)))
                    .last()
                    .ok_or_else(|| {
                        format!("Score '{name}': its weights span more decimal orders than exact integer arithmetic holds.")
                    })?;
                bands.push(Band { places, lane: lane_scores.len() as u32, split });
                lane_scores.extend(std::iter::repeat_n(score, if split.is_some() { 2 } else { 1 }));
                rest = &rest[held..];
                if rest.is_empty() {
                    break;
                }
            }
            let fixed = match bands[..] {
                [Band { places, .. }] => 5u128
                    .checked_pow(places as u32)
                    .filter(|scale| scale.checked_mul(u128::from(u32::MAX)).is_some())
                    .map(|scale| FixedPoint { exp: -places, scale }),
                _ => None,
            };
            columns.push(Column { bands, fixed });
        }
        Ok(Self { columns, lane_scores })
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

    /// Appends what the calls of `term`'s row add to the lanes of its score. Of two lanes, the first
    /// counts the missing calls.
    #[inline]
    pub(crate) fn push(&self, term: &Term, terms: &mut Vec<LaneTerm>) {
        let (score, exponent) = (term.column, i32::from(term.exponent));
        let bands = &self.columns[score as usize].bands;
        let band = bands.iter().find(|band| band.places >= -exponent).expect("the bands hold every weight");
        let weight = i128::from(term.digits) * TENS[(band.places + exponent) as usize];
        let copies = if term.first { [2, 0, 1, 0] } else { [0, 0, 1, 2] };
        let adds = copies.map(|copies| copies * weight);
        match band.split {
            None => terms.push(LaneTerm { lane: band.lane, score, adds: adds.map(|add| add as i64), counts: term.counts }),
            Some(split) => {
                let limbs = adds.map(|add| split.parts(add));
                terms.push(LaneTerm { lane: band.lane, score, adds: limbs.map(|(low, _)| low), counts: term.counts });
                terms.push(LaneTerm { lane: band.lane + 1, score, adds: limbs.map(|(_, high)| high), counts: false });
            }
        }
    }

    /// The sum of `score` in one person's finished `lanes`, divided by `divisor` and rounded once; 0
    /// where that is 0.
    #[inline]
    pub(crate) fn quotient(&self, score: usize, lanes: &[i64], divisor: u32) -> f64 {
        let sum = |band: &Band| {
            let lane = band.lane as usize;
            match band.split {
                None => i128::from(lanes[lane]),
                Some(split) => split.join(lanes[lane], lanes[lane + 1]),
            }
        };
        let column = &self.columns[score];
        match (column.fixed, &column.bands[..]) {
            (Some(fixed), [band]) => fixed.quotient(sum(band), divisor),
            _ if divisor == 0 => 0.0,
            (_, bands) => {
                let sums: Vec<(i128, i32)> = bands.iter().map(|band| (sum(band), band.places)).collect();
                round_long(&sums, u128::from(divisor))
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

    fn columns_of(rows: &[Row]) -> Result<(Columns, Vec<Term>), String> {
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
        Ok((Columns::new(&[span], &["S".to_string()])?, terms))
    }

    /// The person's sum as `divisor` parts of it, and the lanes it took.
    fn scored(rows: &[Row], divisor: u32) -> (f64, usize) {
        let (columns, terms) = columns_of(rows).expect("columns");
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
    fn a_missing_call_counts_once_in_the_first_lane() {
        let (columns, terms) = columns_of(&[("1e6", false, 1), ("1e-17", false, 1)]).expect("columns");
        let mut adds = Vec::new();
        columns.push(&terms[0], &mut adds);
        assert_eq!(adds.iter().map(|add| (add.lane, add.counts, add.adds[1])).collect::<Vec<_>>(), [(0, true, 0), (1, false, 0)]);
        assert_eq!(columns.lane_scores(), [0, 0]);
        assert!(!columns.one_lane_per_score());
    }
}
