//! Dosages as exact decimals. A VCF DS or GP value is its written digits when it is a plain
//! decimal of at most fifteen digits, and otherwise the shortest decimal that reads back as the
//! same double, the rule weights follow too; a BCF float is the shortest decimal that reads back
//! as the same f32. Each is read to [`PLACES`] decimal places, so the DS and GP rules are sums of
//! whole numbers.

use super::DecodedAltDosage;
use crate::score::exact::{shortest_decimal, shortest_decimal_f32};
use std::error::Error;

type DecodeError = Box<dyn Error + Send + Sync>;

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

/// `digits × 10^-places`, with at most [`PLACES`] places, or the missing dosage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dose {
    pub(crate) digits: i64,
    pub(crate) places: u8,
}

impl Dose {
    pub(super) const MISSING: Self = Self {
        digits: 0,
        places: u8::MAX,
    };

    /// Whole allele copies.
    pub(crate) const fn copies(count: u8) -> Self {
        Self {
            digits: count as i64,
            places: 0,
        }
    }

    /// The dose nearest `digits × 10^exponent`. One that i64 cannot hold is the largest it can,
    /// which passes every ploidy as well.
    #[inline(always)]
    fn read(digits: i64, exponent: i32) -> Self {
        let places = exponent.min(0).unsigned_abs();
        let extra = places.saturating_sub(u32::from(PLACES));
        if extra == 0 {
            let power = 10i64.saturating_pow(exponent.max(0).unsigned_abs());
            return Self {
                digits: digits.saturating_mul(power),
                places: places as u8,
            };
        }
        let unit = 10i64.saturating_pow(extra);
        let (whole, rest) = (digits / unit, (digits % unit).abs());
        let away = rest > unit / 2 || (rest == unit / 2 && whole % 2 != 0);
        Self {
            digits: whole + i64::from(away) * digits.signum(),
            places: PLACES,
        }
    }

    /// A finite double by its shortest round-trip decimal.
    fn from_f64(value: f64) -> Result<Self, DecodeError> {
        if !value.is_finite() {
            return Err("Dosage must be finite".into());
        }
        let (digits, exponent) = shortest_decimal(value);
        Ok(Self::read(digits, exponent))
    }

    /// A BCF float by the shortest decimal that reads back as the same f32. `value` is that f32
    /// widened to f64, which is exact.
    pub(crate) fn from_f32(value: f64) -> Result<Self, DecodeError> {
        if !value.is_finite() {
            return Err("Dosage must be finite".into());
        }
        let (digits, exponent) = shortest_decimal_f32(value as f32);
        Ok(Self::read(digits, exponent))
    }

    /// The dose in units of 10^-[`PLACES`] copies.
    fn units(self) -> i128 {
        i128::from(self.digits) * i128::from(POW10[usize::from(PLACES - self.places)])
    }

    /// The dose of `units` that `places` places hold exactly, or `copies` whole copies when it is
    /// more.
    fn at_most(copies: u8, units: i128, places: u8) -> Self {
        let whole = Self::copies(copies);
        if units > whole.units() {
            return whole;
        }
        Self {
            digits: units as i64 / POW10[usize::from(PLACES - places)],
            places,
        }
    }

    /// The dose in billionths of a copy, if it is one of at most two copies.
    pub(crate) fn billionths(self) -> Option<i32> {
        let power = POW10[usize::from(PLACES.checked_sub(self.places)?)];
        let billionths = i32::try_from(self.digits.saturating_mul(power)).ok()?;
        (0..=2_000_000_000).contains(&billionths).then_some(billionths)
    }

    fn is_negative(self) -> bool {
        self.digits < 0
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
            fraction_digits = Some(0u8);
        } else {
            return None;
        }
    }
    (digits > 0).then(|| Dose::read(mantissa, -i32::from(fraction_digits.unwrap_or(0))))
}

/// A DS or GP field value: `None` for an empty or `.` field, an error for text that is not a
/// finite number.
pub(crate) fn parse_dose(text: &str) -> Result<Option<Dose>, DecodeError> {
    if let Some(dose) = plain_decimal(text.as_bytes()) {
        return Ok(Some(dose));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(None);
    }
    if let Some(dose) = plain_decimal(trimmed.as_bytes()) {
        return Ok(Some(dose));
    }
    Dose::from_f64(trimmed.parse::<f64>()?).map(Some)
}

/// The REF dosage that a diploid call with ALT dosage `alt` leaves, when `alt` is at most two copies:
/// [`reference_dosage`] of one value.
#[inline(always)]
pub(super) fn diploid_reference(alt: Dose) -> Option<Dose> {
    let digits = (2 * POW10[usize::from(alt.places)]).checked_sub(alt.digits)?;
    (digits >= 0).then_some(Dose {
        digits,
        places: alt.places,
    })
}

/// The REF dosage that the ALT dosages `values` leave of `ploidy` copies. It is zero when they pass
/// the ploidy by no more than their rounding: half a unit of the last written place of each, and
/// nothing for a value of zero, which was not rounded up. The last place is the last nonzero one,
/// and at least the second, because writers drop trailing zeros: `2` and `1` are not a rounding of
/// two copies. A total of 1e-6 is always allowed, for values that were single-precision floats.
/// `None` when they pass the ploidy by more: something is wrong with the values, so none of them is
/// a dose.
pub(crate) fn reference_dosage(values: &[Dose], ploidy: Dose) -> Option<Dose> {
    let places = values.iter().fold(ploidy.places, |most, value| most.max(value.places));
    let left = ploidy.units() - values.iter().map(|value| value.units()).sum::<i128>();
    if left < 0 {
        let written_units = values.iter().filter(|value| value.digits != 0).map(|value| {
            let Dose { mut digits, mut places } = *value;
            while places > 2 && digits % 10 == 0 {
                (digits, places) = (digits / 10, places - 1);
            }
            i128::from(POW10[usize::from(PLACES - places.max(2))])
        });
        let least = i128::from(2 * POW10[usize::from(PLACES - 6)]);
        if -2 * left > written_units.sum::<i128>().max(least) {
            return None;
        }
    }
    Some(Dose {
        digits: left.max(0) as i64 / POW10[usize::from(PLACES - places)],
        places,
    })
}

/// Whether `value` is more than one, by more than its rounding.
fn passes_one(value: Dose) -> bool {
    reference_dosage(&[value], Dose::copies(1)).is_none()
}

/// The DS rules for one sample's values, in field order, each already read as a dose or `None` for a
/// missing value. Without a stated ploidy the values may add up to two copies, and leave no REF
/// dosage. A person of more than two copies has no dose. One value above one copy for a person of one
/// says that the whole file counts such people twice, so it is an error.
pub(crate) fn dosage_from_values<I>(
    values: I,
    alt_index: usize,
    alt_count: usize,
    ploidy: Option<u8>,
) -> Result<Option<DecodedAltDosage>, DecodeError>
where
    I: Iterator<Item = Result<Option<Dose>, DecodeError>>,
{
    // A record without an ALT may still write one dosage, of the allele nobody carries.
    let alt_count = alt_count.max(1);
    if alt_index == 0 || alt_index > alt_count {
        return Err("ALT allele index is out of range".into());
    }
    let mut alt_dosage = None;
    let mut present = Vec::with_capacity(alt_count);
    let mut count = 0;
    for (offset, value) in values.enumerate() {
        let dosage = value?;
        if dosage.is_some_and(Dose::is_negative) {
            return Err("DS dosage must be nonnegative".into());
        }
        if ploidy == Some(1) && dosage.is_some_and(passes_one) {
            return Err("A genotype of one allele has a DS of more than one copy, so the file seems to write men's dosages on X from 0 to 2. Halve them, or write those genotypes with two alleles.".into());
        }
        if offset + 1 == alt_index {
            alt_dosage = dosage;
        }
        present.extend(dosage);
        count += 1;
    }
    if count != alt_count {
        return Err(format!(
            "DS field has {count} values, expected {alt_count} alternate allele dosages"
        )
        .into());
    }
    if present.is_empty() {
        return Ok(None);
    }
    let copies = ploidy.unwrap_or(MOST_COPIES);
    let reference = (copies <= MOST_COPIES)
        .then(|| reference_dosage(&present, Dose::copies(copies)))
        .flatten();
    let Some(reference) = reference else {
        return Ok(Some(DecodedAltDosage::BEYOND_PLOIDY));
    };
    Ok(alt_dosage.map(|alt| {
        DecodedAltDosage {
            alt_dosage: Dose::at_most(copies, alt.units(), alt.places),
            ref_dosage: (ploidy.is_some() && present.len() == alt_count).then_some(reference),
        }
        .as_two_copies(copies)
    }))
}

/// The GP rules for one sample's `actual_len` probabilities, in field order, each already read as a
/// dose or `None` for a missing value. They may pass one in all as ALT dosages may pass the ploidy
/// ([`reference_dosage`]); a single one that does is no probability, so it is an error. A person of
/// more than two copies has no dose.
pub(crate) fn gp_from_values<I>(
    actual_len: usize,
    parts: I,
    alt_index: usize,
    alt_count: usize,
    ploidy: Option<u8>,
) -> Result<Option<DecodedAltDosage>, DecodeError>
where
    I: Iterator<Item = Result<Option<Dose>, DecodeError>>,
{
    if alt_count == 0 {
        // Without an ALT there is one genotype, and its probability says no more than GT does.
        return Ok(None);
    }
    if alt_index == 0 || alt_index > alt_count {
        return Err(format!(
            "ALT allele index {alt_index} is out of range for {alt_count} alternate alleles"
        )
        .into());
    }
    let allele_count = alt_count.checked_add(1).ok_or("GP allele count overflow")?;
    let diploid_len = allele_count
        .checked_add(1)
        .and_then(|next| allele_count.checked_mul(next))
        .map(|n| n / 2)
        .ok_or("GP allele count overflow")?;
    let ploidy = match ploidy {
        Some(ploidy) => ploidy,
        None if actual_len == allele_count => 1,
        None if actual_len == diploid_len => 2,
        None => return Err(format!("GP field has {actual_len} values; cannot determine haploid or diploid ploidy for {alt_count} alternate alleles").into()),
    };
    if ploidy > MOST_COPIES {
        for part in parts {
            if part?.is_some() {
                return Ok(Some(DecodedAltDosage::BEYOND_PLOIDY));
            }
        }
        return Ok(None);
    }
    let expected_len = if ploidy == 1 { allele_count } else { diploid_len };
    if actual_len != expected_len {
        return Err(format!("GP field has {actual_len} values, expected {expected_len} for ploidy {ploidy} and {alt_count} alternate alleles").into());
    }
    let mut probabilities = Vec::with_capacity(expected_len);
    for part in parts {
        let Some(probability) = part? else {
            return Ok(None);
        };
        if probability.is_negative() {
            return Err("GP probabilities must be nonnegative".into());
        }
        if passes_one(probability) {
            return Err("A GP value is more than 1, so GP does not hold probabilities. VCF 4.2 and older define it as phred-scaled. Remove GP from the file to score its GT.".into());
        }
        probabilities.push(probability);
    }
    if reference_dosage(&probabilities, Dose::copies(1)).is_none() {
        return Ok(Some(DecodedAltDosage::BEYOND_PLOIDY));
    }
    let (mut alternate, mut reference, mut places) = (0, 0, 0);
    let genotypes = (0..allele_count).flat_map(|second| {
        let first = if ploidy == 1 { second } else { 0 };
        (first..=second).map(move |first| (first, second))
    });
    for (probability, (first, second)) in probabilities.iter().zip(genotypes) {
        let copies = |allele: usize| i128::from(ploidy == 2 && first == allele) + i128::from(second == allele);
        alternate += probability.units() * copies(alt_index);
        reference += probability.units() * copies(0);
        places = probability.places.max(places);
    }
    let dosage = DecodedAltDosage {
        alt_dosage: Dose::at_most(ploidy, alternate, places),
        ref_dosage: Some(Dose::at_most(ploidy, reference, places)),
    };
    Ok(Some(dosage.as_two_copies(ploidy)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(digits: i64, places: u8) -> Dose {
        Dose { digits, places }
    }

    #[test]
    fn doses_are_read_as_written_or_by_their_shortest_form() {
        for (text, want) in [
            ("0.123", Some(d(123, 3))),
            ("1", Some(d(1, 0))),
            ("2.000", Some(d(2000, 3))),
            ("+0.5", Some(d(5, 1))),
            ("1e-3", Some(d(1, 3))),
            (" 0.25 ", Some(d(25, 2))),
            (".", None),
            ("", None),
            // Nine places, the nearest, and of two the even one.
            ("0.0000000005", Some(d(0, 9))),
            ("0.0000000015", Some(d(2, 9))),
            ("0.0000000025", Some(d(2, 9))),
            ("0.00000000251", Some(d(3, 9))),
            ("0.33333333333333331", Some(d(333333333, 9))),
            ("1e-40", Some(d(0, 9))),
            ("-1e-12", Some(d(0, 9))),
            ("1e300", Some(d(i64::MAX, 0))),
        ] {
            assert_eq!(parse_dose(text).unwrap(), want, "{text}");
        }
        assert!(parse_dose("nan").is_err());
        assert!(parse_dose("inf").is_err());
        assert!(parse_dose("x1").is_err());
        assert_eq!(Dose::from_f32(f64::from(0.123f32)).unwrap(), d(123, 3));
        assert_eq!(Dose::from_f32(2.0).unwrap(), d(2, 0));
        assert_eq!(Dose::from_f32(f64::from(0.0012345678f32)).unwrap(), d(1234568, 9));
    }

    #[test]
    fn ds_keeps_the_tolerance_and_clamp_on_exact_values() {
        let values = |texts: &[&str]| -> Vec<Result<Option<Dose>, DecodeError>> {
            texts.iter().map(|t| parse_dose(t)).collect()
        };
        let got = dosage_from_values(values(&["0.3"]).into_iter(), 1, 1, Some(2)).unwrap().unwrap();
        assert_eq!((got.alt_dosage, got.ref_dosage), (d(3, 1), Some(d(17, 1))));
        // 2 - 2.000001 = -1e-6 is accepted and gives two copies and zero; at -1.1e-6 there is no dose.
        let got = dosage_from_values(values(&["2.000001"]).into_iter(), 1, 1, Some(2)).unwrap().unwrap();
        assert_eq!((got.alt_dosage, got.ref_dosage), (d(2, 0), Some(d(0, 6))));
        let got = dosage_from_values(values(&["2.0000011"]).into_iter(), 1, 1, Some(2)).unwrap().unwrap();
        assert_eq!((got.alt_dosage, got.ref_dosage), (Dose::MISSING, None));
        // The boundary is the decimal 1e-6: 1 - 1.000001 is on it, though as doubles it is
        // -1.00000000000008e-6.
        let got = dosage_from_values(values(&["1.000001"]).into_iter(), 1, 1, Some(1)).unwrap().unwrap();
        assert_eq!(got.ref_dosage, Some(d(0, 6)));
        let got = dosage_from_values(values(&["0.7", "0.7", "0.600001"]).into_iter(), 1, 3, Some(2)).unwrap().unwrap();
        assert_eq!(got.ref_dosage, Some(d(0, 6)));
        assert!(dosage_from_values(values(&["-0.1"]).into_iter(), 1, 1, Some(2)).is_err());
        let got = dosage_from_values(values(&["0.25", "0.5"]).into_iter(), 2, 2, Some(2)).unwrap().unwrap();
        assert_eq!((got.alt_dosage, got.ref_dosage), (d(5, 1), Some(d(125, 2))));
        assert!(dosage_from_values(values(&["."]).into_iter(), 1, 1, Some(2)).unwrap().is_none());
        let got = dosage_from_values(values(&["0.3"]).into_iter(), 1, 1, None).unwrap().unwrap();
        assert_eq!(got.ref_dosage, None);
        assert_eq!(diploid_reference(d(2000001, 6)), None);
        assert_eq!(diploid_reference(d(5, 1)), Some(d(15, 1)));
    }

    #[test]
    fn rounded_alt_dosages_may_pass_the_ploidy_by_their_rounding() {
        let reference = |texts: &[&str], ploidy| {
            let values = texts.iter().map(|text| parse_dose(text));
            dosage_from_values(values, 1, texts.len(), Some(ploidy)).unwrap().unwrap().ref_dosage
        };
        // 1.505 and 0.495 add up to 2; written with two places they add up to 2.01.
        assert_eq!(reference(&["1.51", "0.50"], 2), Some(d(0, 2)));
        // A BCF float has no trailing zeros, and the same record in a VCF may have more of them.
        assert_eq!(reference(&["1.51", "0.5"], 2), Some(d(0, 2)));
        assert_eq!(reference(&["1.510", "0.500"], 2), Some(d(0, 3)));
        // Three significant digits: half of 0.01 and half of 0.001.
        assert_eq!(reference(&["1.51", "0.495"], 2), Some(d(0, 3)));
        assert_eq!(reference(&["0.67", "0.67", "0.67"], 2), Some(d(0, 2)));
        assert_eq!(reference(&["0.505", "0.496"], 1), Some(d(0, 3)));
        assert_eq!(reference(&["1.51", "0.48"], 2), Some(d(1, 2)));
        assert_eq!(reference(&["1.51", "0.50", "0.00"], 2), Some(d(0, 2)));
        let beyond: [(&[&str], u8); 9] = [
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
        ];
        for (texts, ploidy) in beyond {
            assert_eq!(reference(texts, ploidy), None, "{texts:?}");
        }
    }

    #[test]
    fn more_copies_than_a_person_has_are_no_dose() {
        let read = |texts: &[&str], ploidy| {
            dosage_from_values(texts.iter().map(|text| parse_dose(text)), 1, texts.len(), ploidy).unwrap()
        };
        let beyond = Some(DecodedAltDosage::BEYOND_PLOIDY);
        let dosage = |alt_dosage, ref_dosage| Some(DecodedAltDosage { alt_dosage, ref_dosage });
        // Without a stated ploidy the limit is two copies, and the REF's are unknown.
        for texts in [&["50"][..], &["2.01"], &["1.5", "0.6"], &["1e300"]] {
            assert_eq!(read(texts, None), beyond, "{texts:?}");
        }
        assert_eq!(read(&["2.000001"], None), dosage(d(2, 0), None));
        assert_eq!(read(&["1.51", "0.50"], None), dosage(d(151, 2), None));
        // A missing ALT leaves the REF unknown, and the others still have a limit.
        assert_eq!(read(&["1.5", "."], Some(2)), dosage(d(15, 1), None));
        assert_eq!(read(&["2.5", "."], Some(2)), beyond);
        assert_eq!(read(&[".", "2.5"], Some(2)), beyond);
        // Scores are defined for one or two copies.
        assert_eq!(read(&["0.5"], Some(3)), beyond);
        assert_eq!(read(&["."], Some(3)), None);
        // One value above one copy tells the scale of a file; two that add up to more tell nothing.
        let haploid = |texts: &[&str]| dosage_from_values(texts.iter().map(|text| parse_dose(text)), 1, texts.len(), Some(1));
        assert!(haploid(&["1.4"]).is_err());
        assert!(haploid(&["0.2", "1.4"]).is_err());
        assert_eq!(haploid(&["1.000001"]).unwrap(), dosage(d(2, 0), Some(d(0, 6))));
        assert_eq!(haploid(&["0.8", "0.6"]).unwrap(), beyond);
        let triploid = |texts: [&str; 4]| gp_from_values(4, texts.map(parse_dose).into_iter(), 1, 1, Some(3)).unwrap();
        assert_eq!(triploid(["0", "1", "0", "0"]), beyond);
        assert_eq!(triploid(["."; 4]), None);
    }

    #[test]
    fn gp_expected_dosages_are_exact() {
        let parts = ["0.1", "0.2", "0.7"].map(parse_dose);
        let got = gp_from_values(3, parts.into_iter(), 1, 1, Some(2)).unwrap().unwrap();
        // ALT: 0.2 + 2 x 0.7 = 1.6; REF: 2 x 0.1 + 0.2 = 0.4.
        assert_eq!((got.alt_dosage, got.ref_dosage), (d(16, 1), Some(d(4, 1))));
        for (texts, alternate, reference) in [
            // Probabilities may pass one in all by their rounding; no dose passes two copies.
            (["0.335", "0.335", "0.331"], d(997, 3), Some(d(1005, 3))),
            (["0", "0.001", "1"], d(2, 0), Some(d(1, 3))),
            (["1", "1e-40", "0"], d(0, 9), Some(d(2_000_000_000, 9))),
            (["0", "0.1", "1"], Dose::MISSING, None),
            (["0", "1.0000001", "0"], d(10_000_001, 7), Some(d(10_000_001, 7))),
        ] {
            let got = gp_from_values(3, texts.map(parse_dose).into_iter(), 1, 1, Some(2)).unwrap().unwrap();
            assert_eq!((got.alt_dosage, got.ref_dosage), (alternate, reference), "{texts:?}");
        }
        for texts in [["-0.1", "0.2", "0.9"], ["0.1", "1.2", "0.0"], ["30", "0", "40"]] {
            assert!(gp_from_values(3, texts.map(parse_dose).into_iter(), 1, 1, Some(2)).is_err(), "{texts:?}");
        }
        let parts = ["0.1", ".", "0.9"].map(parse_dose);
        assert!(gp_from_values(3, parts.into_iter(), 1, 1, Some(2)).unwrap().is_none());
    }
}
