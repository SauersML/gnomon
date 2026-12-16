//! The GT series of a BCF record, read straight from the record's bytes.
//!
//! BCF stores a genotype as a vector of integer allele codes, one series entry
//! per sample, and the writer picks the narrowest integer width that holds
//! every code in the record: 8-bit for the usual few alleles, 16- or 32-bit
//! once an allele index passes 62, or whenever a writer uses one width for
//! every record. All three are valid BCF 2.2. noodles-bcf (through 0.91)
//! decodes only the 8-bit form and panics on the others with
//! `unhandled type`, so the readers here parse the series themselves.
//!
//! Each code is `(allele + 1) << 1 | phased`, so a missing allele (`.`) is `0`,
//! or `1` when phased, as htslib writes the `.` of `1|.`. A sample with fewer
//! alleles than the record's widest is padded with the width's end-of-vector
//! sentinel, and the width's missing sentinel may stand in for a missing allele
//! as well.

use std::fmt;

/// A typed-value width the BCF encoding allows for a genotype vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Width {
    Int8,
    Int16,
    Int32,
}

impl Width {
    fn bytes(self) -> usize {
        match self {
            Width::Int8 => 1,
            Width::Int16 => 2,
            Width::Int32 => 4,
        }
    }

    /// Reads one code, mapping the width's sentinels to their meaning.
    fn code(self, bytes: &[u8]) -> Code {
        let (value, missing, end) = match self {
            Width::Int8 => (i64::from(bytes[0] as i8), i64::from(i8::MIN), i64::from(i8::MIN + 1)),
            Width::Int16 => (
                i64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
                i64::from(i16::MIN),
                i64::from(i16::MIN + 1),
            ),
            Width::Int32 => (
                i64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                i64::from(i32::MIN),
                i64::from(i32::MIN + 1),
            ),
        };
        if value == end {
            Code::EndOfVector
        } else if value == missing || value >> 1 == 0 {
            // A code whose upper bits are zero names no allele: `.` is `0`, and
            // `1` when phased, as htslib writes the second allele of `1|.`.
            Code::MissingAllele
        } else if value < 0 {
            Code::Invalid(value)
        } else {
            // `(allele + 1) << 1 | phased`, so the allele index is one below
            // the value's upper bits.
            Code::Allele((value >> 1) as usize - 1)
        }
    }
}

enum Code {
    Allele(usize),
    MissingAllele,
    EndOfVector,
    Invalid(i64),
}

/// The GT series of one BCF record.
#[derive(Clone, Copy, Debug)]
pub struct GenotypeSeries<'a> {
    width: Width,
    /// Codes per sample, the record's widest ploidy.
    len: usize,
    sample_count: usize,
    values: &'a [u8],
}

/// Why a record's typed values could not be read.
#[derive(Debug, PartialEq, Eq)]
pub struct MalformedSamples(String);

impl fmt::Display for MalformedSamples {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "malformed BCF record: {}", self.0)
    }
}

impl std::error::Error for MalformedSamples {}

/// One allele of a sample's genotype: its index (REF is 0), or `None` for `.`.
pub type Allele = Option<usize>;

impl<'a> GenotypeSeries<'a> {
    /// Finds the GT series in a record's sample block.
    ///
    /// `block` is the record's whole individual (sample) block, `format_count`
    /// its series count and `sample_count` the record's sample count, all as
    /// the record states them. `gt_key` is the header string-map index of `GT`.
    /// Returns `None` when the record carries no GT series.
    pub fn find(
        block: &'a [u8],
        format_count: usize,
        sample_count: usize,
        gt_key: usize,
    ) -> Result<Option<Self>, MalformedSamples> {
        let [series] = Series::find(block, format_count, sample_count, [Some(gt_key)])?;
        series.map(|series| Self::of(series, sample_count)).transpose()
    }

    /// The genotypes that a record's GT series holds.
    pub(crate) fn of(series: Series<'a>, sample_count: usize) -> Result<Self, MalformedSamples> {
        let Series { kind, len, values } = series;
        let width = match kind {
            1 => Width::Int8,
            2 => Width::Int16,
            3 => Width::Int32,
            other => {
                return Err(MalformedSamples(format!(
                    "GT series has value type {other}; a genotype is an integer vector"
                )));
            }
        };
        Ok(GenotypeSeries {
            width,
            len,
            sample_count,
            values,
        })
    }

    /// The record's sample count, as it states it.
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// The codes of an 8-bit series of two codes per sample, the sample's two
    /// codes one after the other, or `None` for any other width or length.
    pub fn diploid_int8_codes(&self) -> Option<&'a [u8]> {
        (self.width == Width::Int8 && self.len == 2).then_some(self.values)
    }

    /// The alleles of sample `i`, in order, ending at the sample's own ploidy.
    ///
    /// Returns `None` when `i` is past the record's samples. A negative code
    /// other than the width's sentinels is not a genotype and is an error.
    pub fn alleles(&self, i: usize) -> Option<impl Iterator<Item = Result<Allele, MalformedSamples>> + '_> {
        if i >= self.sample_count {
            return None;
        }
        let unit = self.width.bytes();
        let start = i * self.len * unit;
        let end = start + self.len * unit;
        let sample = self.values.get(start..end)?;
        let width = self.width;
        let mut ended = false;
        Some(sample.chunks_exact(unit).filter_map(move |bytes| {
            if ended {
                return None;
            }
            match width.code(bytes) {
                Code::Allele(index) => Some(Ok(Some(index))),
                Code::MissingAllele => Some(Ok(None)),
                Code::EndOfVector => {
                    ended = true;
                    None
                }
                Code::Invalid(value) => Some(Err(MalformedSamples(format!(
                    "GT code {value} is not an allele"
                )))),
            }
        }))
    }
}

/// One FORMAT series of a record: the values of every sample, one sample after the other.
#[derive(Clone, Copy)]
pub(crate) struct Series<'a> {
    /// The type of its values, by the number BCF gives it.
    pub(crate) kind: u8,
    /// Values per sample.
    pub(crate) len: usize,
    pub(crate) values: &'a [u8],
}

impl<'a> Series<'a> {
    /// Finds the series that each of `keys` names in a record's sample block, which is given as
    /// [`GenotypeSeries::find`] takes it and must end with its last series.
    pub(crate) fn find<const KEYS: usize>(
        block: &'a [u8],
        format_count: usize,
        sample_count: usize,
        keys: [Option<usize>; KEYS],
    ) -> Result<[Option<Self>; KEYS], MalformedSamples> {
        let mut found = [const { None }; KEYS];
        let mut cursor = Cursor::new(block);
        for _ in 0..format_count {
            let named = cursor.typed_int()?;
            let (kind, len) = cursor.descriptor()?;
            let unit = match kind {
                1 | 7 => 1,
                2 => 2,
                3 | 5 => 4,
                0 if len == 0 => 0,
                other => {
                    return Err(MalformedSamples(format!(
                        "FORMAT series has unknown value type {other}"
                    )));
                }
            };
            let size = sample_count
                .checked_mul(len)
                .and_then(|n| n.checked_mul(unit))
                .ok_or_else(|| MalformedSamples("FORMAT series size overflows".to_string()))?;
            let values = cursor.take(size)?;
            if let Some(place) = keys.iter().position(|key| *key == Some(named)) {
                found[place] = Some(Self { kind, len, values });
            }
        }
        if cursor.pos != block.len() {
            let message = format!("{} bytes follow its last FORMAT series", block.len() - cursor.pos);
            return Err(MalformedSamples(message));
        }
        Ok(found)
    }

    /// The numbers of sample `i`, each `None` where it is missing, as far as the sample has some.
    pub(crate) fn numbers(self, i: usize) -> Result<impl Iterator<Item = Option<f64>> + use<'a>, MalformedSamples> {
        let Self { kind, len, values } = self;
        let unit = match kind {
            0 | 1 => 1,
            2 => 2,
            3 | 5 => 4,
            other => return Err(MalformedSamples(format!("a number has value type {other}"))),
        };
        let values = &values[i * len * unit..][..len * unit];
        Ok(values.chunks_exact(unit).map_while(move |bytes| {
            let (value, missing) = match *bytes {
                [a] => (i64::from(a as i8), i64::from(i8::MIN)),
                [a, b] => (i64::from(i16::from_le_bytes([a, b])), i64::from(i16::MIN)),
                [a, b, c, d] if kind == 3 => (i64::from(i32::from_le_bytes([a, b, c, d])), i64::from(i32::MIN)),
                [a, b, c, d] => {
                    return match u32::from_le_bytes([a, b, c, d]) {
                        0x7f80_0001 => Some(None),
                        0x7f80_0002 => None,
                        bits => Some(Some(f32::from_bits(bits).into())),
                    };
                }
                _ => unreachable!("a number takes one, two or four bytes"),
            };
            // The number after that of a missing one ends the values of a sample.
            match value - missing {
                0 => Some(None),
                1 => None,
                _ => Some(Some(value as f64)),
            }
        }))
    }
}

/// Typed values read off the front of a part of a record.
pub(crate) struct Cursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    /// A string, such as an ID or an allele. A missing one is empty.
    pub(crate) fn string(&mut self) -> Result<&'a str, MalformedSamples> {
        let (kind, len) = self.descriptor()?;
        if kind != 7 && (kind, len) != (0, 0) {
            return Err(MalformedSamples(format!("a string has value type {kind}")));
        }
        let text = self.take(len)?;
        std::str::from_utf8(text).map_err(|err| MalformedSamples(format!("a string is not UTF-8: {err}")))
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], MalformedSamples> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.src.len())
            .ok_or_else(|| {
                MalformedSamples(format!(
                    "series needs {n} bytes at offset {} of a {}-byte block",
                    self.pos,
                    self.src.len()
                ))
            })?;
        let out = &self.src[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    /// A typed-value descriptor: the low nibble is the type, the high nibble
    /// the count, and a count of 15 means the true count follows as an int.
    fn descriptor(&mut self) -> Result<(u8, usize), MalformedSamples> {
        let byte = self.take(1)?[0];
        let ty = byte & 0x0f;
        let count = usize::from(byte >> 4);
        if count == 15 {
            let count = self.typed_int()?;
            Ok((ty, count))
        } else {
            Ok((ty, count))
        }
    }

    /// A single typed integer, as the series key and long counts are stored.
    fn typed_int(&mut self) -> Result<usize, MalformedSamples> {
        let (ty, count) = self.descriptor()?;
        if count != 1 {
            return Err(MalformedSamples(format!(
                "typed integer has count {count}"
            )));
        }
        self.int(ty)
    }

    /// Any number of typed integers, such as the filters of a record.
    pub(crate) fn ints(&mut self) -> Result<Vec<usize>, MalformedSamples> {
        let (ty, count) = self.descriptor()?;
        (0..count).map(|_| self.int(ty)).collect()
    }

    /// An integer of value type `ty`.
    fn int(&mut self, ty: u8) -> Result<usize, MalformedSamples> {
        let value = match ty {
            1 => i64::from(self.take(1)?[0] as i8),
            2 => {
                let b = self.take(2)?;
                i64::from(i16::from_le_bytes([b[0], b[1]]))
            }
            3 => {
                let b = self.take(4)?;
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            other => {
                return Err(MalformedSamples(format!(
                    "typed integer has value type {other}"
                )));
            }
        };
        usize::try_from(value)
            .map_err(|_| MalformedSamples(format!("typed integer {value} is negative")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample block with one GT series (key 1) at the given width, plus a
    /// trailing int8 series (key 2) so the scan has something to skip past.
    fn block(width: u8, calls: &[&[i64]], ploidy: usize) -> Vec<u8> {
        let codes: Vec<Vec<i64>> = calls
            .iter()
            .map(|call| {
                call.iter()
                    .map(|&a| if a < 0 { 0 } else { (a + 1) << 1 })
                    .collect()
            })
            .collect();
        let codes: Vec<&[i64]> = codes.iter().map(Vec::as_slice).collect();
        raw_block(width, &codes, ploidy)
    }

    /// [`block`] from raw codes rather than alleles. `i64::MIN` stands for the
    /// width's missing sentinel, and each sample is padded to `ploidy` with the
    /// width's end-of-vector sentinel.
    fn raw_block(width: u8, calls: &[&[i64]], ploidy: usize) -> Vec<u8> {
        let (ty, missing, eov): (u8, i64, i64) = match width {
            8 => (1, i64::from(i8::MIN), i64::from(i8::MIN + 1)),
            16 => (2, i64::from(i16::MIN), i64::from(i16::MIN + 1)),
            32 => (3, i64::from(i32::MIN), i64::from(i32::MIN + 1)),
            _ => unreachable!(),
        };
        let mut out = vec![0x11, 1, (ploidy as u8) << 4 | ty];
        for call in calls {
            let mut codes: Vec<i64> = call
                .iter()
                .map(|&code| if code == i64::MIN { missing } else { code })
                .collect();
            codes.resize(ploidy, eov);
            for code in codes {
                match width {
                    8 => out.push(code as i8 as u8),
                    16 => out.extend((code as i16).to_le_bytes()),
                    _ => out.extend((code as i32).to_le_bytes()),
                }
            }
        }
        out.extend([0x11, 2, 0x11]);
        out.extend(std::iter::repeat_n(7u8, calls.len()));
        out
    }

    fn decoded(series: GenotypeSeries<'_>, n: usize) -> Vec<Vec<Allele>> {
        (0..n)
            .map(|i| series.alleles(i).unwrap().map(Result::unwrap).collect())
            .collect()
    }

    /// Integers of any width and floats give their numbers, up to where a sample has no more, and
    /// text gives none.
    #[test]
    fn a_series_gives_the_numbers_of_each_sample() {
        let expected = [vec![Some(3.0), None], vec![Some(-2.0)], vec![Some(0.0), Some(7.0)]];
        let numbers = |series: Series<'_>| -> Vec<Vec<Option<f64>>> {
            (0..3).map(|sample| series.numbers(sample).expect("numbers").collect()).collect()
        };
        for width in [8, 16, 32] {
            let block = raw_block(width, &[&[3, i64::MIN], &[-2], &[0, 7]], 2);
            let [found] = Series::find(&block, 2, 3, [Some(1)]).unwrap();
            assert_eq!(numbers(found.unwrap()), expected, "{width}");
        }
        let bits = [3f32.to_bits(), 0x7f80_0001, (-2f32).to_bits(), 0x7f80_0002, 0, 7f32.to_bits()];
        let values: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        assert_eq!(numbers(Series { kind: 5, len: 2, values: &values }), expected);
        assert!(Series { kind: 7, len: 2, values: b"0.10.2" }.numbers(0).is_err());
    }

    #[test]
    fn every_width_decodes_to_the_same_alleles() {
        // Allele 60 is the widest code int8 holds ((60 + 1) << 1 = 122).
        let calls: &[&[i64]] = &[&[0, 1], &[1, 1], &[-1, -1], &[1], &[0, 60]];
        let expect = vec![
            vec![Some(0), Some(1)],
            vec![Some(1), Some(1)],
            vec![None, None],
            vec![Some(1)],
            vec![Some(0), Some(60)],
        ];
        for width in [8, 16, 32] {
            let bytes = block(width, calls, 2);
            let series = GenotypeSeries::find(&bytes, 2, calls.len(), 1)
                .unwrap()
                .expect("GT present");
            assert_eq!(decoded(series, calls.len()), expect, "width {width}");
            assert!(series.alleles(calls.len()).is_none());
        }
    }

    #[test]
    fn alleles_past_the_int8_range_need_the_wider_codes() {
        // Allele 70's code is 142: what makes a writer pick int16 in the first place.
        let calls: &[&[i64]] = &[&[0, 70], &[70, 70]];
        let expect = vec![vec![Some(0), Some(70)], vec![Some(70), Some(70)]];
        for width in [16, 32] {
            let bytes = block(width, calls, 2);
            let series = GenotypeSeries::find(&bytes, 2, calls.len(), 1)
                .unwrap()
                .expect("GT present");
            assert_eq!(decoded(series, calls.len()), expect, "width {width}");
        }
    }

    #[test]
    fn absent_gt_and_wrong_key_are_none() {
        let bytes = block(8, &[&[0, 0]], 2);
        assert!(GenotypeSeries::find(&bytes, 2, 1, 9).unwrap().is_none());
        assert!(GenotypeSeries::find(&[], 0, 1, 1).unwrap().is_none());
        // A block ends with its last series.
        assert!(GenotypeSeries::find(&bytes, 1, 1, 1).is_err());
    }

    #[test]
    fn a_truncated_block_is_an_error() {
        let bytes = block(16, &[&[0, 1], &[1, 1]], 2);
        assert!(GenotypeSeries::find(&bytes[..bytes.len() - 6], 2, 2, 1).is_err());
        assert!(GenotypeSeries::find(&bytes[..5], 2, 2, 1).is_err());
    }

    #[test]
    fn long_counts_and_wide_keys_are_read() {
        // Key stored as int16 (0x12), then a ploidy of 15 stored through the
        // long-count form: descriptor 0xF1, count as int8 15.
        let mut out = vec![0x12, 1, 0, 0xF1, 0x11, 15];
        let mut codes = vec![2i8, 4];
        codes.resize(15, i8::MIN + 1);
        out.extend(codes.iter().map(|&c| c as u8));
        let series = GenotypeSeries::find(&out, 1, 1, 1).unwrap().unwrap();
        assert_eq!(decoded(series, 1), vec![vec![Some(0), Some(1)]]);
    }

    /// Every width decodes the raw codes `calls`, padded to `ploidy`, to `expect`.
    fn assert_every_width_decodes(calls: &[&[i64]], ploidy: usize, expect: &[Vec<Allele>]) {
        for width in [8, 16, 32] {
            let bytes = raw_block(width, calls, ploidy);
            let series = GenotypeSeries::find(&bytes, 2, calls.len(), 1)
                .unwrap()
                .expect("GT present");
            assert_eq!(decoded(series, calls.len()), expect, "width {width}");
        }
    }

    /// `./.`, `0/.`, `./1`, a haploid `.` and `0/1/.` as htslib writes them
    /// unphased: a missing allele is code 0.
    #[test]
    fn an_unphased_missing_allele_is_missing_at_every_width() {
        let calls: &[&[i64]] = &[&[0, 0], &[2, 0], &[0, 4], &[0], &[2, 4, 0]];
        let expect = [
            vec![None, None],
            vec![Some(0), None],
            vec![None, Some(1)],
            vec![None],
            vec![Some(0), Some(1), None],
        ];
        assert_every_width_decodes(calls, 3, &expect);
    }

    /// `1|.`, `.|1`, `.|.` and `0|1|.` as htslib writes them: a missing allele
    /// after a `|` is code 1, which names no allele, while `0|0` (codes 2 and 3)
    /// still names REF twice.
    #[test]
    fn a_phased_missing_allele_is_missing_at_every_width() {
        let calls: &[&[i64]] = &[&[4, 1], &[0, 5], &[0, 1], &[2, 5, 1], &[1], &[2, 3]];
        let expect = [
            vec![Some(1), None],
            vec![None, Some(1)],
            vec![None, None],
            vec![Some(0), Some(1), None],
            vec![None],
            vec![Some(0), Some(0)],
        ];
        assert_every_width_decodes(calls, 3, &expect);
    }

    /// The width's missing sentinel in place of an allele is missing as well.
    #[test]
    fn the_width_missing_sentinel_is_missing_at_every_width() {
        let calls: &[&[i64]] = &[&[i64::MIN, 4], &[4, i64::MIN], &[i64::MIN]];
        let expect = [vec![None, Some(1)], vec![Some(1), None], vec![None]];
        assert_every_width_decodes(calls, 2, &expect);
    }
}
