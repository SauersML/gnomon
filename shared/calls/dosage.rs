//! What the DS or the GP of a person says of their copies of an ALT, in exact decimals.
//!
//! A value of a VCF is its written digits when it is a plain decimal of at most fifteen digits, and
//! otherwise the shortest decimal that reads back as the same double, the rule weights follow too; a
//! BCF float is the shortest decimal that reads back as the same f32. Each is read to [`PLACES`]
//! decimal places, so the rules here are sums of whole numbers.

use crate::score::exact::{shortest_decimal, shortest_decimal_f32};

/// The decimal places a dosage is read to: it is the nearest such number, and of two the even one.
const PLACES: u8 = 9;

/// The most copies of its alleles a person is scored for.
const MOST_COPIES: u8 = 2;

/// 10^0 through 10^[`PLACES`].
const POW10: [i64; PLACES as usize + 1] = {
    let mut powers = [1; PLACES as usize + 1];
    let mut index = 1;
    while index < powers.len() {
        powers[index] = powers[index - 1] * 10;
        index += 1;
    }
    powers
};

/// One copy, in units of 10^-[`PLACES`].
const COPY: i128 = POW10[PLACES as usize] as i128;

/// `digits × 10^-places`, with at most [`PLACES`] places, and never negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dose {
    pub(crate) digits: i64,
    pub(crate) places: u8,
}

impl Dose {
    /// The dose nearest `digits × 10^exponent`. One that i64 cannot hold is the largest it can,
    /// which passes every ploidy as well.
    #[inline(always)]
    fn read((digits, exponent): (i64, i32)) -> Self {
        let places = exponent.min(0).unsigned_abs();
        let extra = places.saturating_sub(u32::from(PLACES));
        if extra == 0 {
            let power = 10i64.saturating_pow(exponent.max(0).unsigned_abs());
            return Self { digits: digits.saturating_mul(power), places: places as u8 };
        }
        let unit = 10i64.saturating_pow(extra);
        let (whole, rest) = (digits / unit, (digits % unit).abs());
        let away = rest > unit / 2 || (rest == unit / 2 && whole % 2 != 0);
        Self { digits: whole + i64::from(away) * digits.signum(), places: PLACES }
    }

    /// A value of a DS or GP field in a VCF: `None` for one that is empty or `.`, and an error for
    /// text that is not a finite number of at least 0.
    pub(crate) fn parse(text: &str) -> Result<Option<Self>, String> {
        let text = text.trim();
        if let Some(dose) = plain_decimal(text.as_bytes()) {
            return Ok(Some(dose));
        }
        if matches!(text, "" | ".") {
            return Ok(None);
        }
        let value = text.parse().ok().filter(|value: &f64| value.is_finite());
        let dose = value.map(|value| Self::read(shortest_decimal(value))).filter(|dose| dose.digits >= 0);
        dose.map(Some).ok_or_else(|| format!("'{text}' is not a dosage"))
    }

    /// A float of a BCF.
    pub(crate) fn from_f32(value: f32) -> Result<Self, String> {
        let dose = value.is_finite().then(|| Self::read(shortest_decimal_f32(value)));
        dose.filter(|dose| dose.digits >= 0).ok_or_else(|| format!("{value} is not a dosage"))
    }

    /// The dose in units of 10^-[`PLACES`] copies.
    fn units(self) -> i128 {
        i128::from(self.digits) * i128::from(POW10[usize::from(PLACES - self.places)])
    }

    /// The dose in billionths of a copy, if it is one of at most two copies.
    pub(crate) fn billionths(self) -> Option<i32> {
        let billionths = self.digits.saturating_mul(POW10[usize::from(PLACES - self.places)]);
        (billionths <= 2_000_000_000).then_some(billionths as i32)
    }
}

/// A plain decimal of at most fifteen digits, without sign, exponent or space.
#[inline]
pub(crate) fn plain_decimal(bytes: &[u8]) -> Option<Dose> {
    let mut mantissa = 0i64;
    let mut digits = 0usize;
    let mut fraction_digits = None;
    for &byte in bytes {
        if byte.is_ascii_digit() {
            digits += 1;
            if digits > 15 {
                return None;
            }
            mantissa = mantissa * 10 + i64::from(byte - b'0');
            if let Some(count) = &mut fraction_digits {
                *count += 1;
            }
        } else if byte == b'.' && fraction_digits.is_none() {
            fraction_digits = Some(0i32);
        } else {
            return None;
        }
    }
    (digits > 0).then(|| Dose::read((mantissa, -fraction_digits.unwrap_or(0))))
}

/// Whether the dosages `values` pass `ploidy` copies in all by more than their rounding: half a unit
/// of the last written place of each, and nothing for a value of zero, which was not rounded up. The
/// last place is the last nonzero one, and at least the second, because writers drop trailing zeros:
/// `2` and `1` are not a rounding of two copies. A total of 1e-6 is always allowed, for values that
/// were single-precision floats. When they pass by more, something is wrong with the values, so none
/// of them is a dose.
pub(crate) fn pass(values: impl Iterator<Item = Dose> + Clone, ploidy: u8) -> bool {
    let over = values.clone().map(Dose::units).sum::<i128>() - i128::from(ploidy) * COPY;
    if over <= 0 {
        return false;
    }
    let written_units = values.filter(|value| value.digits != 0).map(|Dose { mut digits, mut places }| {
        while places > 2 && digits % 10 == 0 {
            (digits, places) = (digits / 10, places - 1);
        }
        i128::from(POW10[usize::from(PLACES - places.max(2))])
    });
    let least = i128::from(2 * POW10[usize::from(PLACES - 6)]);
    2 * over > written_units.sum::<i128>().max(least)
}

/// Whether the probabilities `values` of a GP add up to less than 0.9, or to more than one by more than
/// their rounding.
pub(crate) fn far_from_one(values: &[Option<Dose>]) -> bool {
    let known = values.iter().copied().flatten();
    10 * known.clone().map(Dose::units).sum::<i128>() < 9 * COPY || pass(known, 1)
}

/// What a field says of a person's copies of an ALT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Given {
    /// Nothing, so another field counts.
    Nothing,
    /// Billionths of a copy, of two: the one copy of a man's X counts as two.
    Copies(i32),
    /// More copies than the person has, or copies on an unknown scale, or the person has more than
    /// two. No other field stands in for them.
    Beyond,
}

impl Given {
    /// `units` of 10^-[`PLACES`] copies, of a person of `ploidy`, less what rounding put above that.
    fn copies(units: i128, ploidy: u8) -> Self {
        let billionths = units.min(i128::from(ploidy) * COPY) as i32;
        Self::Copies(if ploidy == 1 { 2 * billionths } else { billionths })
    }
}

/// How the dosages of a record count.
#[derive(Clone, Copy)]
pub(crate) struct Rule {
    /// How many ALTs the record lists.
    pub(crate) alts: usize,
    /// The copies of a person whose genotype beside a DS is one missing allele: files write a
    /// missing call of two copies like that too, but on X, Y and MT it is a man's, as plink2
    /// writes it.
    missing_copies: u8,
}

impl Rule {
    /// That of a record of `alts` ALTs at `position` of the chromosome with this number, or 0.
    pub(crate) fn new(alts: usize, chromosome: u8, position: u32) -> Self {
        // The pseudoautosomal region at the start of X, as far as GRCh37 and GRCh38 share it. The one
        // at its end lies elsewhere in each.
        let everybody_has_two = chromosome <= 22 || (chromosome == 23 && position <= 2_699_520);
        Self { alts, missing_copies: if everybody_has_two { 2 } else { 1 } }
    }

    /// The ploidy that a genotype of `alleles` alleles, one of them `missing` or none, states for a DS
    /// and for a GP. One missing allele states none for a GP, whose number of values tells it.
    pub(crate) fn ploidies(self, alleles: usize, missing: bool) -> [Option<u8>; 2] {
        match alleles {
            0 => [None; 2],
            1 if missing => [Some(self.missing_copies), None],
            _ => [Some(alleles.min(usize::from(u8::MAX)) as u8); 2],
        }
    }

    /// What a DS of these `values` says of ALT number `alt`. Without a stated ploidy they may add up to
    /// two copies. One value above one copy for a person of one says that the whole file counts such
    /// people twice, so it is an error.
    pub(crate) fn by_ds(self, alt: usize, values: &[Option<Dose>], ploidy: Option<u8>) -> Result<Given, String> {
        if matches!(values, [] | [None]) {
            return Ok(Given::Nothing);
        }
        // A record without an ALT may still write one dosage, of the allele nobody carries.
        if values.len() != self.alts.max(1) {
            return Err(self.wrong_count("DS", values));
        }
        let known = values.iter().copied().flatten();
        if ploidy == Some(1) && known.clone().any(|value| pass([value].into_iter(), 1)) {
            return Err("a genotype of one allele has a DS of more than one copy, so the file seems to write men's dosages on X from 0 to 2; halve them, or write those genotypes with two alleles".to_string());
        }
        let copies = ploidy.unwrap_or(MOST_COPIES);
        if (copies > MOST_COPIES && known.clone().next().is_some()) || pass(known, copies) {
            return Ok(Given::Beyond);
        }
        Ok(match values[alt - 1] {
            None => Given::Nothing,
            // A man's copies may run to one or to two.
            Some(_) if ploidy.is_none() && self.missing_copies == 1 => Given::Beyond,
            Some(dose) => Given::copies(dose.units(), copies),
        })
    }

    /// What a GP of these `values` says of ALT number `alt`: its expected copies, given that one of the
    /// genotypes is right. So each probability counts as its share of them all, as in PLINK 2, whatever
    /// they add up to, and zeros alone say nothing. A single value above one is no probability, so it is
    /// an error.
    pub(crate) fn by_gp(self, alt: usize, values: &[Option<Dose>], ploidy: Option<u8>) -> Result<Given, String> {
        // Without an ALT there is one genotype, and its probability says no more than GT does.
        if self.alts == 0 || matches!(values, [] | [None]) {
            return Ok(Given::Nothing);
        }
        let haploid = self.alts + 1;
        let diploid = haploid * (haploid + 1) / 2;
        let ploidy = match ploidy {
            Some(ploidy) => ploidy,
            None if values.len() == haploid => 1,
            None => 2,
        };
        let known = values.iter().copied().flatten();
        if ploidy > MOST_COPIES {
            return Ok(if known.clone().next().is_some() { Given::Beyond } else { Given::Nothing });
        }
        if values.len() != if ploidy == 1 { haploid } else { diploid } {
            return Err(self.wrong_count("GP", values));
        }
        if known.clone().any(|value| pass([value].into_iter(), 1)) {
            return Err("a GP value is more than 1, so GP does not hold probabilities: VCF 4.2 and older define it as phred-scaled; remove GP from the file to use its GT".to_string());
        }
        if values.contains(&None) {
            return Ok(Given::Nothing);
        }
        let total: i128 = known.clone().map(Dose::units).sum();
        if total == 0 {
            return Ok(Given::Nothing);
        }
        // Genotypes come by their second allele, and then by their first. One allele counts twice.
        let copies = (0..=self.alts).flat_map(|second| {
            let first = if ploidy == 1 { second } else { 0 };
            (first..=second).map(move |first| i128::from(first == alt) + i128::from(second == alt))
        });
        let copies = COPY * known.zip(copies).map(|(value, copies)| value.units() * copies).sum::<i128>();
        let (whole, rest) = (copies / total, copies % total);
        let up = 2 * rest > total || (2 * rest == total && whole % 2 != 0);
        Ok(Given::Copies((whole + i128::from(up)) as i32))
    }

    fn wrong_count(self, field: &str, values: &[Option<Dose>]) -> String {
        format!("a {field} has {} values, which do not fit {} ALT(s)", values.len(), self.alts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AUTOSOME: (u8, u32) = (1, 100);

    fn d(digits: i64, places: u8) -> Option<Dose> {
        Some(Dose { digits, places })
    }

    fn parsed(texts: &[&str]) -> Vec<Option<Dose>> {
        texts.iter().map(|text| Dose::parse(text).expect("a dosage")).collect()
    }

    /// What a DS of `texts` says of the first ALT on an autosome.
    fn ds(texts: &[&str], ploidy: Option<u8>) -> Result<Given, String> {
        Rule::new(texts.len(), AUTOSOME.0, AUTOSOME.1).by_ds(1, &parsed(texts), ploidy)
    }

    #[test]
    fn doses_are_read_as_written_or_by_their_shortest_form() {
        for (text, want) in [
            ("0.123", d(123, 3)),
            ("1", d(1, 0)),
            ("2.000", d(2000, 3)),
            ("+0.5", d(5, 1)),
            ("1e-3", d(1, 3)),
            (" 0.25 ", d(25, 2)),
            (".", None),
            ("", None),
            // Nine places, the nearest, and of two the even one.
            ("0.0000000005", d(0, 9)),
            ("0.0000000015", d(2, 9)),
            ("0.0000000025", d(2, 9)),
            ("0.00000000251", d(3, 9)),
            ("0.33333333333333331", d(333333333, 9)),
            ("1e-40", d(0, 9)),
            ("-1e-12", d(0, 9)),
            ("1e300", d(i64::MAX, 0)),
        ] {
            assert_eq!(Dose::parse(text), Ok(want), "{text}");
        }
        for text in ["nan", "inf", "x1", "-0.1", "1 2"] {
            assert_eq!(Dose::parse(text), Err(format!("'{text}' is not a dosage")));
        }
        assert_eq!(Dose::from_f32(0.123).ok(), d(123, 3));
        assert_eq!(Dose::from_f32(2.0).ok(), d(2, 0));
        assert_eq!(Dose::from_f32(0.001_234_567_8).ok(), d(1_234_568, 9));
        for value in [f32::NAN, f32::INFINITY, -0.5] {
            assert!(Dose::from_f32(value).is_err(), "{value}");
        }
        for (text, billionths) in [("0.5", Some(500_000_000)), ("2.000000000", Some(2_000_000_000)), ("2.1", None), ("99999999999", None)] {
            assert_eq!(plain_decimal(text.as_bytes()).expect("a decimal").billionths(), billionths, "{text}");
        }
    }

    /// Writers round the dosages of several ALTs each by itself.
    #[test]
    fn dosages_pass_the_ploidy_by_no_more_than_their_rounding() {
        let passes = |texts: &[&str], ploidy| pass(parsed(texts).into_iter().flatten(), ploidy);
        let within: [(&[&str], u8); 12] = [
            // 1.505 and 0.495 add up to 2; written with two places they add up to 2.01.
            (&["1.51", "0.50"], 2),
            // A BCF float has no trailing zeros, and the same record in a VCF may have more of them.
            (&["1.51", "0.5"], 2),
            (&["1.510", "0.500"], 2),
            // Three significant digits: half of 0.01 and half of 0.001.
            (&["1.51", "0.495"], 2),
            (&["0.67", "0.67", "0.67"], 2),
            (&["0.505", "0.496"], 1),
            (&["1.51", "0.48"], 2),
            (&["1.51", "0.50", "0.00"], 2),
            // The boundary is the decimal 1e-6, though as doubles 1 - 1.000001 is -1.00000000000008e-6.
            (&["2.000001"], 2),
            (&["1.000001"], 1),
            (&["0.7", "0.7", "0.600001"], 2),
            (&[], 1),
        ];
        for (texts, ploidy) in within {
            assert!(!passes(texts, ploidy), "{texts:?}");
        }
        let beyond: [(&[&str], u8); 11] = [
            // An ALT of zero copies explains no excess.
            (&["2.01", "0", "0"], 2),
            (&["1.52", "0.50", "0", "0"], 2),
            (&["1.51", "0.496"], 2),
            (&["1.52", "0.50"], 2),
            (&["1.505", "0.497"], 2),
            (&["1.5", "0.6"], 2),
            (&["2", "1"], 2),
            (&["2.01"], 2),
            (&["0.68", "0.34"], 1),
            (&["2.0000011"], 2),
            (&["1e300", "1e300"], 2),
        ];
        for (texts, ploidy) in beyond {
            assert!(passes(texts, ploidy), "{texts:?}");
        }
    }

    #[test]
    fn a_ds_gives_the_copies_of_its_person() {
        use Given::{Beyond, Copies, Nothing};
        for (texts, ploidy, want) in [
            (&["0.3"][..], Some(2), Copies(300_000_000)),
            (&["0.3"], None, Copies(300_000_000)),
            // What passes two copies by rounding is two.
            (&["2.000001"], Some(2), Copies(2_000_000_000)),
            (&["2.000001"], None, Copies(2_000_000_000)),
            (&["1.51", "0.50"], None, Copies(1_510_000_000)),
            // One copy counts as two.
            (&["0.7"], Some(1), Copies(1_400_000_000)),
            (&["1.000001"], Some(1), Copies(2_000_000_000)),
            (&["."], Some(2), Nothing),
            (&[".", "."], Some(2), Nothing),
            (&["."], Some(3), Nothing),
            // The others still have a limit where one ALT is missing.
            (&["1.5", "."], Some(2), Copies(1_500_000_000)),
            (&[".", "0.5"], Some(2), Nothing),
            (&["2.5", "."], Some(2), Beyond),
            (&[".", "2.5"], Some(2), Beyond),
            (&["50"], None, Beyond),
            (&["1.5", "0.6"], None, Beyond),
            (&["1e300"], None, Beyond),
            (&["0.8", "0.6"], Some(1), Beyond),
            // Scores are defined for one or two copies.
            (&["0.5"], Some(3), Beyond),
        ] {
            assert_eq!(ds(texts, ploidy), Ok(want), "{texts:?}, {ploidy:?}");
        }
        // One value above one copy tells the scale of a file; two that add up to more tell nothing.
        assert!(ds(&["1.4"], Some(1)).is_err_and(|error| error.contains("more than one copy")));
        assert!(ds(&["0.2", "1.4"], Some(1)).is_err());
        let rule = Rule::new(2, AUTOSOME.0, AUTOSOME.1);
        assert_eq!(rule.by_ds(2, &parsed(&["0.25", "0.5"]), Some(2)), Ok(Copies(500_000_000)));
        assert!(rule.by_ds(1, &parsed(&["1"]), Some(2)).is_err_and(|error| error.contains("1 values")));
        assert!(rule.by_ds(1, &parsed(&["0.5", "0.5", "0"]), Some(2)).is_err());
        // A record without an ALT.
        assert_eq!(Rule::new(0, AUTOSOME.0, AUTOSOME.1).by_ds(1, &parsed(&["0"]), Some(2)), Ok(Copies(0)));
        // Without a GT nothing tells the scale of a man's copies.
        let x = Rule::new(1, 23, 5_000_100);
        assert_eq!(x.by_ds(1, &parsed(&["0.5"]), None), Ok(Beyond));
        assert_eq!(x.by_ds(1, &parsed(&["."]), None), Ok(Nothing));
        assert_eq!(Rule::new(1, 23, 1_000_100).by_ds(1, &parsed(&["0.5"]), None), Ok(Copies(500_000_000)));
    }

    #[test]
    fn a_gp_gives_the_expected_copies_of_its_person() {
        use Given::{Beyond, Copies, Nothing};
        let one = Rule::new(1, AUTOSOME.0, AUTOSOME.1);
        for (texts, ploidy, want) in [
            // 0.2 + 2 x 0.7.
            (&["0.1", "0.2", "0.7"][..], Some(2), Copies(1_600_000_000)),
            (&["0.1", "0.2", "0.7"], None, Copies(1_600_000_000)),
            (&["0.2", "0.8"], None, Copies(1_600_000_000)),
            (&["0.2", "0.8"], Some(1), Copies(1_600_000_000)),
            // Whatever they add up to, the shares count. PLINK 2 gives 0.6667 and 1.36365 for the first two.
            (&["0.3", "0.2", "0.1"], Some(2), Copies(666_666_667)),
            (&["0.1", "0.5", "0.5"], Some(2), Copies(1_363_636_364)),
            (&["0.335", "0.335", "0.331"], Some(2), Copies(996_003_996)),
            (&["0", "0.001", "1"], Some(2), Copies(1_999_000_999)),
            (&["0.1", "0.2"], Some(1), Copies(1_333_333_333)),
            (&["0", "0", "0"], Some(2), Nothing),
            (&["0", "0.0"], None, Nothing),
            (&["1", "1e-40", "0"], Some(2), Copies(0)),
            (&["0", "1.0000001", "0"], Some(2), Copies(1_000_000_000)),
            (&["0", "0.1", "1"], Some(2), Copies(1_909_090_909)),
            (&["0", "1", "0", "0"], Some(3), Beyond),
            (&[".", ".", ".", "."], Some(3), Nothing),
            (&["0.1", ".", "0.9"], Some(2), Nothing),
            (&["."], Some(2), Nothing),
        ] {
            assert_eq!(one.by_gp(1, &parsed(texts), ploidy), Ok(want), "{texts:?}, {ploidy:?}");
        }
        for (texts, ploidy) in [
            (&["0.1", "1.2", "0.0"][..], Some(2)),
            (&["30", "0", "40"], Some(2)),
            (&["0", "1"], Some(2)),
            (&["0", "1", "0"], Some(1)),
            (&["0", "1", "0", "0"], None),
        ] {
            assert!(one.by_gp(1, &parsed(texts), ploidy).is_err(), "{texts:?}, {ploidy:?}");
        }
        let two = Rule::new(2, AUTOSOME.0, AUTOSOME.1);
        // The genotypes 0/0, 0/1, 1/1, 0/2, 1/2 and 2/2.
        let values = parsed(&["0.1", "0.2", "0.3", "0.05", "0.15", "0.2"]);
        assert_eq!(two.by_gp(1, &values, None), Ok(Copies(950_000_000)));
        assert_eq!(two.by_gp(2, &values, None), Ok(Copies(600_000_000)));
        assert_eq!(two.by_gp(2, &parsed(&["0.2", "0.3", "0.5"]), None), Ok(Copies(1_000_000_000)));
        assert_eq!(Rule::new(0, AUTOSOME.0, AUTOSOME.1).by_gp(1, &parsed(&["1"]), None), Ok(Nothing));
    }

    /// One missing allele is a man's on X, and stands for two elsewhere. A GP tells by its length.
    #[test]
    fn a_genotype_states_the_ploidy() {
        for (alleles, missing, x, autosome) in [
            (2, false, [Some(2); 2], [Some(2); 2]),
            (2, true, [Some(2); 2], [Some(2); 2]),
            (1, false, [Some(1); 2], [Some(1); 2]),
            (0, true, [None; 2], [None; 2]),
            (1, true, [Some(1), None], [Some(2), None]),
        ] {
            assert_eq!(Rule::new(1, 23, 5_000_100).ploidies(alleles, missing), x);
            assert_eq!(Rule::new(1, 22, 100).ploidies(alleles, missing), autosome);
        }
    }
}
