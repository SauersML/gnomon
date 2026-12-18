//! The records of a `.pgen`, each decoded by itself in any order and by several threads at once.
//! `calls/pgen.rs` puts them together with the people of the `.psam` and the variants of the `.pvar`.
//!
//! - A record with several ALTs is read once for each of them.
//! - Read as dosages, a stored dosage stands before the hard call beside it, as in PLINK 2. Read as hard
//!   calls, it is the other way round: see [`rounding`].
//! - No call depends on the SEX column of the `.psam`. A heterozygous call of a haploid person is given as
//!   it is stored, as `plink2 --make-bed` writes it, and a dosage counts two copies for everybody. So
//!   nothing that infers a sex from the calls sees one that its label has changed.

mod alts;
mod header;
mod rounding;
mod tracks;

pub(crate) use header::PgenHeader;

use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use crossbeam_queue::SegQueue;
use rounding::{Losses, Meter, whole_copies};
use std::sync::Arc;
use tracks::{LOW_BITS, MISSING, Rest};

// The tracks that a record's kind says follow its categories. Its lowest three bits say how those are
// written.
/// Which ALT each call holds.
const SEVERAL_ALTS: u8 = 1 << 3;
/// On which chromosome each het has its ALT.
const PHASED: u8 = 1 << 4;
/// Dosages: by a list of people, for everybody, or, with both bits, by a bit for each person.
const DOSED: u8 = DOSED_BY_LIST | DOSED_ALL;
const DOSED_BY_LIST: u8 = 1 << 5;
const DOSED_ALL: u8 = 1 << 6;
/// On which chromosome each dosage lies.
const DOSAGE_PHASED: u8 = 1 << 7;

fn refused(message: impl Into<String>) -> PipelineError {
    PipelineError::Io(message.into())
}

/// The alleles whose copies the 2-bit codes of a `.bed` count.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Counted {
    /// The ALT that is asked for.
    Alt,
    /// Every other one: at a variant with one ALT, its REF.
    Others,
}

/// The records of one `.pgen`.
pub(crate) struct PgenRecords {
    source: Arc<dyn ByteRangeSource>,
    header: Arc<PgenHeader>,
    /// How many ALTs the `.pvar` names for each record.
    alts: Vec<u16>,
    /// What reading hard calls loses, in a file that stores dosages.
    meter: Option<Meter>,
    /// Those that no decoding holds. There are never more than decodings ever ran at once.
    idle: SegQueue<Scratch>,
}

/// The memory of a decoding, which the next one goes on with.
#[derive(Default)]
struct Scratch {
    /// The record as it is stored.
    record: Vec<u8>,
    /// Its categories: see [`tracks`].
    categories: Vec<u64>,
    /// Those of the record that later ones may be written against, and its number.
    anchor: Vec<u64>,
    anchored: Option<usize>,
}

/// One thread's reading of [`PgenRecords`]. Records that follow one another in the file are decoded
/// fastest in that order, and every order gives the same calls.
pub(crate) struct Decoding<'p> {
    records: &'p PgenRecords,
    scratch: Scratch,
}

impl PgenRecords {
    /// The records of `source`, whose `.psam` lists `people` and whose `.pvar` names `alts` ALTs for each.
    pub(crate) fn new(
        source: Arc<dyn ByteRangeSource>,
        header: Arc<PgenHeader>,
        people: usize,
        alts: Vec<u16>,
    ) -> Result<Self, PipelineError> {
        if header.variants() != alts.len() {
            return Err(refused(format!("it holds {} variants, but its .pvar lists {}", header.variants(), alts.len())));
        }
        if header.people() != people {
            return Err(refused(format!("it holds the calls of {} people, but its .psam lists {people}", header.people())));
        }
        Ok(Self {
            meter: header.holds_any_dosages().then(|| Meter::new(people, alts.len())),
            source,
            header,
            alts,
            idle: SegQueue::new(),
        })
    }

    pub(crate) fn decoding(&self) -> Decoding<'_> {
        Decoding {
            records: self,
            scratch: self.idle.pop().unwrap_or_default(),
        }
    }

    /// Reads `record` into `bytes` as it is stored.
    fn load(&self, record: usize, bytes: &mut Vec<u8>) -> Result<(), PipelineError> {
        let place = self.header.place(record);
        bytes.resize((place.end - place.start) as usize, 0);
        self.source.read_at(place.start, bytes)
    }
}

impl Drop for Decoding<'_> {
    fn drop(&mut self) {
        self.records.idle.push(std::mem::take(&mut self.scratch));
    }
}

impl Decoding<'_> {
    /// Writes the hard calls of `record` into `codes` as a `.bed` holds them, counting the copies of its
    /// ALT number `alt`, from 1, or of all others. What `codes` has past the last person says nothing.
    pub(crate) fn codes(&mut self, record: u32, alt: u16, counted: Counted, codes: &mut [u8]) -> Result<(), PipelineError> {
        let raw = self.read(record as usize, alt, None)?;
        let categories = &self.scratch.categories;
        // 0, 1 and 2 copies are 00, 10 and 11 in a `.bed`, and a missing call is 01.
        match counted {
            Counted::Alt => write(categories, codes, |low, high| (high, low ^ high)),
            Counted::Others => write(categories, codes, |low, high| (!(low ^ high), !high)),
        }
        if raw {
            self.keep_as_anchor(record as usize);
        }
        Ok(())
    }

    /// Writes everybody's copies of `record`'s ALT number `alt`, from 1, into `dosages`, in 16,384ths of a
    /// copy, and `i32::MIN` for a missing call.
    pub(crate) fn dosages(&mut self, record: u32, alt: u16, dosages: &mut [i32]) -> Result<(), PipelineError> {
        if self.read(record as usize, alt, Some(dosages))? {
            self.keep_as_anchor(record as usize);
        }
        Ok(())
    }

    /// Records after `record` may be written against its categories, which [`Self::read`] left as they are.
    fn keep_as_anchor(&mut self, record: usize) {
        let scratch = &mut self.scratch;
        std::mem::swap(&mut scratch.categories, &mut scratch.anchor);
        scratch.anchored = Some(record);
    }

    /// Reads everybody's copies of `alt` at `record` into the categories, and into `dosages` with those
    /// that are stored as dosages. Without `dosages`, these fill in missing calls. Gives whether the
    /// categories are those of the record's first track, and that is not written against another's.
    fn read(&mut self, record: usize, alt: u16, mut dosages: Option<&mut [i32]>) -> Result<bool, PipelineError> {
        let records = self.records;
        let header = &*records.header;
        let people = header.people();
        let kind = header.kind(record);
        let alts = records.alts[record];
        let Scratch {
            record: bytes,
            categories,
            anchor,
            anchored,
        } = &mut self.scratch;

        if let Some(before) = header.anchor(record)?
            && *anchored != Some(before)
        {
            *anchored = None;
            records.load(before, bytes)?;
            Rest(bytes).categories(people, header.kind(before), &[], anchor)?;
            *anchored = Some(before);
        }
        records.load(record, bytes)?;
        let mut rest = Rest(bytes);
        rest.categories(people, kind, anchor, categories)?;

        let mut hets = if kind & PHASED != 0 { tracks::count(categories, 1) } else { 0 };
        if kind & SEVERAL_ALTS != 0 {
            hets += alts::count_one(&mut rest, people, categories, alts, alt)?;
        } else if alt > 1 {
            alts::nobody_carries(categories);
        }
        if kind & PHASED != 0 {
            rest.pass_phase(hets)?;
        }

        if let Some(dosages) = &mut dosages {
            if kind & DOSED != 0 && alts > 1 {
                return Err(refused(
                    "it stores dosages of several ALT alleles, which plink2 does not read either; split it by allele",
                ));
            }
            for (dosages, &word) in dosages.chunks_mut(32).zip(&*categories) {
                for (person, dosage) in dosages.iter_mut().enumerate() {
                    *dosage = [0, 1 << 14, 2 << 14, i32::MIN][(word >> (2 * person) & 3) as usize];
                }
            }
        }
        // A track of dosages says nothing of a later ALT than the first.
        let read = alts <= 1 || alt == 1;
        let counted = match &records.meter {
            Some(meter) if dosages.is_none() && (kind & DOSED == 0 || read) && meter.claim(record) => Some(meter),
            _ => None,
        };
        let mut losses = Losses::of_variant(kind & DOSED != 0);
        if kind & DOSED != 0 {
            pass_dosages(&mut rest, people, kind, |person, dosage| {
                if !read {
                    return Ok(());
                }
                if let Some(dosages) = &mut dosages {
                    match dosage {
                        rounding::NONE => {}
                        0..=0x8000 => dosages[person] = i32::from(dosage),
                        _ => return Err(refused("it holds a dosage above two copies")),
                    }
                    return Ok(());
                }
                let called = tracks::get(categories, person) != MISSING;
                losses.count(dosage, called);
                if let Some(copies) = whole_copies(dosage).filter(|_| !called) {
                    tracks::set(categories, person, copies);
                }
                Ok(())
            })?;
        } else if kind & DOSAGE_PHASED != 0 {
            return Err(refused("its record says how dosages are phased, and holds none"));
        }
        if !rest.0.is_empty() {
            return Err(refused(format!("its record goes on for {} bytes after its calls", rest.0.len())));
        }
        if let Some(meter) = counted {
            meter.add(losses);
        }
        Ok(alt == 1 && !tracks::is_linked(kind) && kind & (SEVERAL_ALTS | DOSED) == 0)
    }
}

/// Reads the dosages of a record of `kind`, gives each to `visit` with its person, and passes over the
/// track that says how they are phased.
fn pass_dosages(
    rest: &mut Rest<'_>,
    people: usize,
    kind: u8,
    mut visit: impl FnMut(usize, u16) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    let listed = match kind & DOSED {
        DOSED_ALL => None,
        DOSED_BY_LIST => Some(rest.listed(people)?),
        _ => Some(rest.set_bits(people)?),
    };
    let count = listed.as_ref().map_or(people, Vec::len);
    let stored = rest.take(2 * count)?.as_chunks::<2>().0;
    for (index, dosage) in stored.iter().enumerate() {
        let person = listed.as_ref().map_or(index, |listed| listed[index] as usize);
        visit(person, u16::from_le_bytes(*dosage))?;
    }
    if kind & DOSAGE_PHASED != 0 {
        let phased = if listed.is_none() { people } else { rest.count_bits(count)? };
        rest.take(2 * phased)?;
    }
    Ok(())
}

/// Writes a code for each of `categories` into `codes`, four to a byte. `code` makes the low and the high
/// bits of a word's codes from those of its categories.
fn write(categories: &[u64], codes: &mut [u8], code: impl Fn(u64, u64) -> (u64, u64)) {
    let codes_of = |word: u64| {
        let (low, high) = code(word & LOW_BITS, word >> 1 & LOW_BITS);
        (low & LOW_BITS | (high & LOW_BITS) << 1).to_le_bytes()
    };
    // The last, short word alone is copied byte by byte: whole ones are stored as they are.
    let (whole, rest) = codes.as_chunks_mut::<8>();
    for (codes, &word) in whole.iter_mut().zip(categories) {
        *codes = codes_of(word);
    }
    if let Some(&word) = categories.get(whole.len()) {
        rest.copy_from_slice(&codes_of(word)[..rest.len()]);
    }
}

/// Makes codes that count one of two alleles count the other: 00 and 11 trade places.
pub(crate) fn count_other_allele(codes: &mut [u8]) {
    for codes in codes {
        let homozygous = !(*codes ^ (*codes >> 1)) & 0x55;
        *codes ^= homozygous | (homozygous << 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file in memory.
    pub(super) struct Bytes(pub(super) Vec<u8>);

    impl ByteRangeSource for Bytes {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
            let held = self.0.get(offset as usize..offset as usize + dst.len());
            dst.copy_from_slice(held.ok_or_else(|| refused("a read past the end"))?);
            Ok(())
        }
    }

    /// The `.pgen` of `people` that holds `records`, each with its kind.
    pub(super) fn pgen(people: u32, records: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut file = vec![0x6c, 0x1b, 0x10];
        file.extend((records.len() as u32).to_le_bytes());
        file.extend(people.to_le_bytes());
        // A kind takes a byte and a length four.
        file.push(0b0111);
        file.extend((file.len() as u64 + 8 + 5 * records.len() as u64).to_le_bytes());
        file.extend(records.iter().map(|(kind, _)| *kind));
        file.extend(records.iter().flat_map(|(_, record)| (record.len() as u32).to_le_bytes()));
        file.extend(records.iter().flat_map(|(_, record)| record.clone()));
        file
    }

    /// `number` in 7 bits a byte.
    pub(super) fn number(mut number: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while number > 0x7f {
            bytes.push(number as u8 | 0x80);
            number >>= 7;
        }
        bytes.push(number as u8);
        bytes
    }

    /// `categories`, four to a byte.
    pub(super) fn pack(categories: &[u8]) -> Vec<u8> {
        let byte = |four: &[u8]| four.iter().rev().fold(0u8, |byte, &category| byte << 2 | category);
        categories.chunks(4).map(byte).collect()
    }

    fn opened(people: usize, alts: u16, records: &[(u8, Vec<u8>)]) -> PgenRecords {
        let source = Arc::new(Bytes(pgen(people as u32, records)));
        let header = PgenHeader::parse(&*source).expect("header").expect("not a .bed");
        PgenRecords::new(source, Arc::new(header), people, vec![alts; records.len()]).expect("records")
    }

    /// The copies of `alt` that everybody carries at `record`, 3 for a missing call, once for each allele
    /// that codes can count.
    fn copies(decoding: &mut Decoding<'_>, record: u32, alt: u16) -> Result<Vec<u8>, String> {
        let people = decoding.records.header.people();
        let mut read = |counted, meaning: [u8; 4]| {
            let mut codes = vec![0u8; people.div_ceil(4)];
            decoding.codes(record, alt, counted, &mut codes).map_err(|err| err.to_string())?;
            let code = |person: usize| codes[person / 4] >> (2 * (person % 4)) & 3;
            Ok::<_, String>((0..people).map(|person| meaning[usize::from(code(person))]).collect::<Vec<u8>>())
        };
        let of_alt = read(Counted::Alt, [0, 3, 1, 2])?;
        assert_eq!(of_alt, read(Counted::Others, [2, 3, 1, 0])?, "record {record}");
        Ok(of_alt)
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, end: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as usize % end
        }

        fn categories(&mut self, people: usize) -> Vec<u8> {
            (0..people).map(|_| self.below(4) as u8).collect()
        }

        /// A list that changes up to ten of `categories`.
        fn list(&mut self, categories: &mut [u8]) -> Vec<u8> {
            let mut people = Vec::new();
            let mut person = self.below(3);
            while person < categories.len() && people.len() < 10 {
                people.push(person);
                person += 1 + self.below(7);
            }
            let mut list = number(people.len() as u64);
            if let Some(&first) = people.first() {
                let changed = self.categories(people.len());
                list.push(first as u8);
                list.extend(pack(&changed));
                list.extend(people.windows(2).flat_map(|pair| number((pair[1] - pair[0]) as u64)));
                for (&person, changed) in people.iter().zip(changed) {
                    categories[person] = changed;
                }
            }
            list
        }

        /// How the hets among `categories` are phased, all of them or, by a bit for each, `some`.
        fn phase(&mut self, categories: &[u8], some: bool) -> Vec<u8> {
            let hets = categories.iter().filter(|&&category| category == 1).count();
            let mut bits = vec![some];
            let mut phased = hets;
            if some {
                bits.extend((0..hets).map(|_| self.below(2) == 1));
                phased = bits[1..].iter().filter(|&&bit| bit).count();
                bits.resize(bits.len().next_multiple_of(8), false);
            }
            bits.extend((0..phased).map(|_| self.below(2) == 1));
            let byte = |eight: &[bool]| eight.iter().rev().fold(0u8, |byte, &bit| byte << 1 | u8::from(bit));
            bits.chunks(8).map(byte).collect()
        }
    }

    /// Records of every kind without dosages, for as many people as fill bytes and words or do not, read
    /// forwards and backwards.
    #[test]
    fn every_kind_of_record_gives_its_calls_in_any_order() {
        for people in [1usize, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 200, 255] {
            let mut random = Random(0x9e37_79b9_7f4a_7c15 ^ people as u64);
            let mut records = Vec::new();
            let mut expected = Vec::new();
            let first = random.categories(people);
            records.push((0u8, pack(&first)));
            expected.push(first.clone());

            let mut linked = first.clone();
            records.push((2, random.list(&mut linked)));
            expected.push(linked);

            let mut turned = first;
            records.push((3, random.list(&mut turned)));
            expected.push(turned.iter().map(|&category| [2, 1, 0, 3][usize::from(category)]).collect());

            for (pair, clear, set) in [(1u8, 0u8, 1u8), (2, 0, 2), (3, 0, 3), (5, 1, 2), (6, 1, 3), (9, 2, 3)] {
                let bits: Vec<bool> = (0..people).map(|_| random.below(2) == 1).collect();
                let mut categories: Vec<u8> = bits.iter().map(|&bit| if bit { set } else { clear }).collect();
                let byte = |eight: &[bool]| eight.iter().rev().fold(0u8, |byte, &bit| byte << 1 | u8::from(bit));
                let mut record = vec![pair];
                record.extend(bits.chunks(8).map(byte));
                record.extend(random.list(&mut categories));
                records.push((1, record));
                expected.push(categories.clone());
                records.push((2, random.list(&mut categories)));
                expected.push(categories);
            }
            for (kind, all) in [(4u8, 0u8), (6, 2), (7, 3)] {
                let mut categories = vec![all; people];
                records.push((kind, random.list(&mut categories)));
                expected.push(categories);
            }
            records.push((5, Vec::new()));
            expected.push(vec![0; people]);

            for some in [false, true] {
                let mut categories = random.categories(people);
                let mut record = pack(&categories);
                record.extend(random.phase(&categories, some));
                records.push((PHASED, record));
                expected.push(categories.clone());
                let mut record = random.list(&mut categories);
                record.extend(random.phase(&categories, some));
                records.push((PHASED | 2, record));
                expected.push(categories);
            }

            let file = opened(people, 1, &records);
            let (mut forwards, mut backwards) = (file.decoding(), file.decoding());
            for record in 0..records.len() {
                let read = copies(&mut forwards, record as u32, 1).expect("read");
                assert_eq!(read, expected[record], "{people} people, record {record}, kind {}", records[record].0);
                let record = records.len() - 1 - record;
                assert_eq!(copies(&mut backwards, record as u32, 1).expect("read"), expected[record], "backwards");
                let mut dosages = vec![7i32; people];
                backwards.dosages(record as u32, 1, &mut dosages).expect("read");
                let whole = expected[record].iter().map(|&copies| if copies == 3 { i32::MIN } else { i32::from(copies) << 14 });
                assert!(dosages.into_iter().eq(whole), "{people} people, record {record}, as dosages");
            }
        }
    }

    /// The codes of a `.bed`: 11, 10 and 00 for 0, 1 and 2 copies of what is not counted.
    #[test]
    fn codes_are_those_of_a_bed() {
        let file = opened(8, 1, &[(0, pack(&[0, 1, 2, 3, 0, 0, 1, 2]))]);
        let mut codes = [0u8; 2];
        file.decoding().codes(0, 1, Counted::Others, &mut codes).expect("read");
        assert_eq!(codes, [0b01_00_10_11, 0b00_10_11_11]);
        count_other_allele(&mut codes);
        let mut of_alt = [0u8; 2];
        file.decoding().codes(0, 1, Counted::Alt, &mut of_alt).expect("read");
        assert_eq!(codes, of_alt);
    }

    /// Two people have a hard call, which stands, and two have none: 1.09997 copies become one, and 1.10004
    /// none. The dosages themselves are given to who asks for them, by each way to say whose they are.
    #[test]
    fn a_dosage_fills_in_a_missing_hard_call_or_stands_for_itself() {
        let calls = pack(&[0, 1, 3, 3, 3]);
        let stored = [0u16, 18_022, 18_022, 18_023, rounding::NONE];
        let values: Vec<u8> = stored.iter().flat_map(|dosage| dosage.to_le_bytes()).collect();
        let phases = [0b0_0010u8, 1, 0];
        let list = [5u8, 0, 1, 1, 1, 1];
        let records = [
            (DOSED_ALL, [&calls[..], &values].concat()),
            (DOSED, [&calls[..], &[0b1_1111], &values].concat()),
            (DOSED_BY_LIST, [&calls[..], &list, &values].concat()),
            (DOSED | DOSAGE_PHASED, [&calls[..], &[0b1_1111], &values, &phases].concat()),
            (DOSED_ALL | DOSAGE_PHASED, [&calls[..], &values, &values].concat()),
            // Written against the hard calls of the first.
            (2, vec![0]),
        ];
        let file = opened(5, 1, &records);
        let mut decoding = file.decoding();
        for record in 0..5 {
            assert_eq!(copies(&mut decoding, record, 1).expect("read"), [0, 1, 1, 3, 3], "record {record}");
            let mut dosages = [0i32; 5];
            decoding.dosages(record, 1, &mut dosages).expect("read");
            assert_eq!(dosages, [0, 18_022, 18_022, 18_023, i32::MIN], "record {record}");
        }
        let anchored = opened(5, 1, &[records[0].clone(), records[5].clone()]);
        let mut decoding = anchored.decoding();
        copies(&mut decoding, 0, 1).expect("read");
        assert_eq!(copies(&mut decoding, 1, 1).expect("read"), [0, 1, 3, 3, 3]);

        let of_two = opened(5, 2, &records[..1]);
        let error = of_two.decoding().dosages(0, 1, &mut [0; 5]).expect_err("dosages of two ALTs");
        assert!(error.to_string().contains("several ALT alleles"), "{error}");
    }

    /// Seven people carry the REF and the first ALT, the eighth both ALTs: eight phase bits and the one
    /// before them take two bytes, not the one that seven would.
    #[test]
    fn a_phase_track_covers_calls_of_two_alts() {
        let mut record = pack(&[1, 1, 1, 1, 1, 1, 1, 2, 0]);
        // No call of the REF and the second ALT, and the one of two ALTs is not the second twice.
        record.extend([0x0f, 0b1, 0b0]);
        record.extend([0b1010_1010, 0b1]);
        let file = opened(9, 2, &[(SEVERAL_ALTS | PHASED, record), (0, pack(&[0, 1, 2, 3, 0, 0, 0, 0, 0]))]);
        for (record, alt, expected) in [
            (0, 1, [1, 1, 1, 1, 1, 1, 1, 1, 0]),
            (0, 2, [0, 0, 0, 0, 0, 0, 0, 1, 0]),
            // Nobody carries an ALT that a record without the track does not name.
            (1, 2, [0, 0, 0, 3, 0, 0, 0, 0, 0]),
        ] {
            assert_eq!(copies(&mut file.decoding(), record, alt).expect("read"), expected, "record {record}, ALT {alt}");
        }
    }

    #[test]
    fn records_of_one_length_follow_the_header() {
        let records = [0xaau8, 0x00, 0x00, 0x00, 0x00, 0x01];
        for (control, flags) in [(0x40u8, vec![]), (0xc0, vec![0b101u8])] {
            let header = [0x6c, 0x1b, 0x02, 3, 0, 0, 0, 8, 0, 0, 0, control];
            let source = Arc::new(Bytes([&header[..], &flags, &records].concat()));
            let header = PgenHeader::parse(&*source).expect("header").expect("not a .bed");
            let file = PgenRecords::new(source, Arc::new(header), 8, vec![1; 3]).expect("records");
            for (record, expected) in [(0, [2, 2, 2, 2, 0, 0, 0, 0]), (1, [0; 8]), (2, [0, 0, 0, 0, 1, 0, 0, 0])] {
                assert_eq!(copies(&mut file.decoding(), record, 1).expect("read"), expected, "{control:#x}, record {record}");
            }
        }
    }

    #[test]
    fn a_damaged_record_is_refused() {
        let calls = pack(&[0, 1, 2, 3, 0]);
        for (kind, record, expected) in [
            (0u8, [&calls[..], &[0]].concat(), "goes on for 1 bytes"),
            (0, calls[..1].to_vec(), "ends too early"),
            (PHASED, calls.clone(), "ends too early"),
            (DOSED_ALL, [&calls[..], &[0; 9]].concat(), "ends too early"),
            (DOSAGE_PHASED, calls.clone(), "holds none"),
            (1, vec![4, 0], "a pair of calls 4"),
            (2, vec![0], "written against a record before it"),
            (SEVERAL_ALTS, [&calls[..], &[0xff]].concat(), "names one at most"),
        ] {
            let error = copies(&mut opened(5, 1, &[(kind, record)]).decoding(), 0, 1).expect_err(expected);
            assert!(error.contains(expected), "{expected}: {error}");
        }
        let high = [&calls[..], &0x8001u16.to_le_bytes().repeat(5)].concat();
        let error = opened(5, 1, &[(DOSED_ALL, high)]).decoding().dosages(0, 1, &mut [0; 5]).expect_err("above two copies");
        assert!(error.to_string().contains("above two copies"), "{error}");
    }

    #[test]
    fn a_file_of_other_people_or_variants_is_refused() {
        let source = Arc::new(Bytes(pgen(5, &[(5, Vec::new())])));
        let header = Arc::new(PgenHeader::parse(&*source).expect("header").expect("not a .bed"));
        for (people, variants, expected) in [(5, 2, "1 variants, but its .pvar lists 2"), (4, 1, "5 people, but its .psam lists 4")] {
            let source: Arc<dyn ByteRangeSource> = Arc::<Bytes>::clone(&source);
            let refused = PgenRecords::new(source, Arc::clone(&header), people, vec![1; variants]).err().expect("refused");
            assert!(refused.to_string().contains(expected), "{expected}: {refused}");
        }
    }
}
