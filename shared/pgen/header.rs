//! The header of a `.pgen`: how many people and variants it holds, and where each record lies.

use super::refused;
use super::tracks::is_linked;
use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use std::ops::Range;

const HEADER_LEN: usize = 12;
/// The file states where every record of this many starts, and none is written against one of an
/// earlier such block.
const BLOCK: usize = 1 << 16;
/// Of the records between, the place of every one of this many is kept: to find another adds up fewer
/// than this many lengths. A place takes 8 bytes, so for 8 million records they are a megabyte.
const STRIDE: usize = 64;

const REENCODE: &str = "re-encode it with `plink2 --pgen ... --make-pgen`";

#[derive(Debug)]
pub(crate) struct PgenHeader {
    people: usize,
    variants: usize,
    records: Records,
}

#[derive(Debug)]
enum Records {
    /// Hard calls alone, each record as long as the others, from this byte on.
    Fixed(u64),
    Indexed {
        /// What tracks each record has: see [`super::tracks`].
        kinds: Vec<u8>,
        lens: Vec<u32>,
        /// Where every [`STRIDE`]-th record starts.
        starts: Vec<u64>,
    },
}

impl PgenHeader {
    /// Reads the header of the `.pgen` that `source` holds, or gives `None` when it is a `.bed` under
    /// that name.
    pub(crate) fn parse(source: &dyn ByteRangeSource) -> Result<Option<Self>, PipelineError> {
        let mut start = [0u8; HEADER_LEN];
        let known = source.len().min(HEADER_LEN as u64) as usize;
        source.read_at(0, &mut start[..known])?;
        let [0x6c, 0x1b, mode, counts @ .., control] = start else {
            return Err(refused("it does not start as a .pgen does"));
        };
        if mode == 0x01 {
            return Ok(None);
        }
        if known < HEADER_LEN {
            return Err(refused("it is truncated within its header"));
        }
        let [a, b, c, d, e, f, g, h] = counts;
        let variants = u32::from_le_bytes([a, b, c, d]) as usize;
        let people = u32::from_le_bytes([e, f, g, h]) as usize;
        let records = match mode {
            0x02 => Records::fixed(source, variants, people, control)?,
            0x10 | 0x11 => Records::index(source, variants, control)?,
            0x03 | 0x04 => {
                return Err(refused(format!("it stores dosages in records of one length, which gnomon does not read; {REENCODE}")));
            }
            0x20 | 0x21 => return Err(refused(format!("its index is in another file, which gnomon does not read; {REENCODE}"))),
            other => return Err(refused(format!("it is of kind {other:#04x}, which gnomon does not know"))),
        };
        Ok(Some(Self {
            people,
            variants,
            records,
        }))
    }

    pub(crate) fn people(&self) -> usize {
        self.people
    }

    pub(crate) fn variants(&self) -> usize {
        self.variants
    }

    /// What tracks `record` has.
    pub(super) fn kind(&self, record: usize) -> u8 {
        match &self.records {
            Records::Fixed(_) => 0,
            Records::Indexed { kinds, .. } => kinds[record],
        }
    }

    /// Whether `record` stores dosages beside its hard calls.
    pub(crate) fn holds_dosages(&self, record: u32) -> bool {
        self.kind(record as usize) & super::DOSED != 0
    }

    /// Whether any record does.
    pub(crate) fn holds_any_dosages(&self) -> bool {
        match &self.records {
            Records::Fixed(_) => false,
            Records::Indexed { kinds, .. } => kinds.iter().any(|kind| kind & super::DOSED != 0),
        }
    }

    /// Where `record` lies in the file.
    pub(super) fn place(&self, record: usize) -> Range<u64> {
        match &self.records {
            Records::Fixed(first) => {
                let len = self.people.div_ceil(4) as u64;
                let start = first + record as u64 * len;
                start..start + len
            }
            Records::Indexed { lens, starts, .. } => {
                let known = record / STRIDE;
                let between = &lens[known * STRIDE..record];
                let start = starts[known] + between.iter().map(|&len| u64::from(len)).sum::<u64>();
                start..start + u64::from(lens[record])
            }
        }
    }

    /// The record that `record` is written against, if it is: the last one before it, in its block, that
    /// is not written against another itself.
    pub(super) fn anchor(&self, record: usize) -> Result<Option<usize>, PipelineError> {
        if !is_linked(self.kind(record)) {
            return Ok(None);
        }
        let block = record / BLOCK * BLOCK;
        let anchor = (block..record).rev().find(|&before| !is_linked(self.kind(before)));
        anchor.map(Some).ok_or_else(|| refused("it is written against a record before it, and there is none"))
    }

    /// Where `record` lies, and where the record does that it is written against, or an empty range.
    pub(crate) fn places(&self, record: u32) -> Result<[Range<u64>; 2], PipelineError> {
        let anchor = self.anchor(record as usize)?;
        Ok([self.place(record as usize), anchor.map_or(0..0, |anchor| self.place(anchor))])
    }

    /// The bytes that `record` takes.
    pub(crate) fn len_of(&self, record: u32) -> usize {
        match &self.records {
            Records::Fixed(_) => self.people.div_ceil(4),
            Records::Indexed { lens, .. } => lens[record as usize] as usize,
        }
    }
}

/// The bytes ahead of the records in which a `control` byte asks for a bit for each of `variants`, which
/// says whether its REF is one.
fn flag_bytes(control: u8, variants: usize) -> usize {
    if control >> 6 == 3 { variants.div_ceil(8) } else { 0 }
}

impl Records {
    fn fixed(source: &dyn ByteRangeSource, variants: usize, people: usize, control: u8) -> Result<Self, PipelineError> {
        let first = (HEADER_LEN + flag_bytes(control, variants)) as u64;
        let expected = first + variants as u64 * people.div_ceil(4) as u64;
        if source.len() != expected {
            return Err(refused(format!(
                "it holds {} bytes, not the {expected} of {variants} variants and {people} people: it is truncated or damaged",
                source.len()
            )));
        }
        Ok(Self::Fixed(first))
    }

    /// Reads where each block of records starts and then, block by block, the kinds and the lengths of its
    /// records. The counts of their alleles, which the `.pvar` gives too, and the flags follow them.
    fn index(source: &dyn ByteRangeSource, variants: usize, control: u8) -> Result<Self, PipelineError> {
        if control & 0b1000 != 0 {
            return Err(refused(format!(
                "it joins the kind and the length of a record in one field, which gnomon does not read; {REENCODE}"
            )));
        }
        let two_a_byte = control & 0b0100 == 0;
        let kind_bytes = |records: usize| if two_a_byte { records.div_ceil(2) } else { records };
        let len_bytes = usize::from(control & 0b0011) + 1;
        let passed_over = |records: usize| records * usize::from(control >> 4 & 0b0011) + flag_bytes(control, records);
        let blocks = variants.div_ceil(BLOCK);
        let table_len = 8 * blocks + kind_bytes(variants) + variants * len_bytes + passed_over(variants);
        if source.len() < (HEADER_LEN + table_len) as u64 {
            return Err(refused("it is truncated within its header"));
        }

        let mut block_starts = vec![0u8; 8 * blocks];
        let mut at = HEADER_LEN as u64;
        source.read_at(at, &mut block_starts)?;
        at += block_starts.len() as u64;
        let mut kinds = Vec::with_capacity(variants);
        let mut lens = Vec::with_capacity(variants);
        let mut starts = Vec::with_capacity(variants.div_ceil(STRIDE));
        let mut table = Vec::new();
        for start in block_starts.as_chunks::<8>().0 {
            let records = BLOCK.min(variants - lens.len());
            table.resize(kind_bytes(records) + records * len_bytes, 0);
            source.read_at(at, &mut table)?;
            at += (table.len() + passed_over(records)) as u64;
            let (stored_kinds, stored_lens) = table.split_at(kind_bytes(records));
            if two_a_byte {
                kinds.extend(stored_kinds.iter().flat_map(|pair| [pair & 0x0f, pair >> 4]).take(records));
            } else {
                kinds.extend_from_slice(stored_kinds);
            }
            let mut start = u64::from_le_bytes(*start);
            for (record, stored) in stored_lens.chunks_exact(len_bytes).enumerate() {
                if record % STRIDE == 0 {
                    starts.push(start);
                }
                let mut len = [0u8; 4];
                len[..len_bytes].copy_from_slice(stored);
                let len = u32::from_le_bytes(len);
                lens.push(len);
                start = start.saturating_add(u64::from(len));
            }
            if start > source.len() {
                return Err(refused(format!(
                    "it is truncated: its first {} variants end at byte {start} of {}",
                    lens.len(),
                    source.len()
                )));
            }
        }
        Ok(Self::Indexed { kinds, lens, starts })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Bytes, pgen};
    use super::*;

    fn parse(file: Vec<u8>) -> Result<PgenHeader, String> {
        let parsed = PgenHeader::parse(&Bytes(file)).map_err(|err| err.to_string())?;
        Ok(parsed.expect("not a .bed"))
    }

    #[test]
    fn a_record_starts_where_the_ones_before_it_end() {
        let records: Vec<(u8, Vec<u8>)> = (0..STRIDE * 3 + 7).map(|record| (0, vec![0; 5 + record * 7 % 23])).collect();
        let file = pgen(4, &records);
        let mut start = (file.len() - records.iter().map(|(_, bytes)| bytes.len()).sum::<usize>()) as u64;
        let header = parse(file).expect("header");
        for (record, (_, bytes)) in records.iter().enumerate() {
            let end = start + bytes.len() as u64;
            assert_eq!(header.place(record), start..end, "record {record}");
            assert_eq!(header.len_of(record as u32), bytes.len());
            start = end;
        }
    }

    #[test]
    fn a_record_is_written_against_the_last_one_that_is_not() {
        let kinds = [0u8, 2, 3, 2, 1, 2, 2, 4, 2];
        let header = parse(pgen(4, &kinds.map(|kind| (kind, vec![0])))).expect("header");
        let anchors: Vec<Option<usize>> = (0..kinds.len()).map(|record| header.anchor(record).expect("anchor")).collect();
        assert_eq!(anchors, [None, Some(0), Some(0), Some(0), None, Some(4), Some(4), None, Some(7)]);
        let alone = parse(pgen(4, &[(2, vec![0])])).expect("header");
        assert!(alone.anchor(0).is_err());
    }

    /// The same three records by every width of kind, length and allele count, with and without flags.
    #[test]
    fn every_layout_of_the_table_gives_the_same_records() {
        let records = [(1u8, 3u8), (4, 1), (0, 2)];
        for control in (0..=0xffu8).filter(|control| control & 0b1000 == 0) {
            let mut table = Vec::new();
            if control & 0b0100 == 0 {
                table.extend([records[0].0 | records[1].0 << 4, records[2].0]);
            } else {
                table.extend(records.map(|(kind, _)| kind));
            }
            for (_, len) in records {
                table.push(len);
                table.extend(vec![0; usize::from(control & 0b0011)]);
            }
            table.extend(vec![1; 3 * usize::from(control >> 4 & 0b0011) + usize::from(control >> 6 == 3)]);
            let first = 20 + table.len() as u64;
            let mut file = vec![0x6c, 0x1b, 0x10, 3, 0, 0, 0, 4, 0, 0, 0, control];
            file.extend(first.to_le_bytes());
            file.extend(table);
            for cut in [12, 19, file.len() - 1] {
                let error = parse(file[..cut].to_vec()).expect_err("a header cut short");
                assert!(error.contains("truncated within its header"), "{control:#b}, {cut}: {error}");
            }
            file.extend([0; 6]);
            let header = parse(file.clone()).expect("header");
            assert_eq!([0, 1, 2].map(|record| header.kind(record)), [1, 4, 0], "{control:#b}");
            assert_eq!([0, 1, 2].map(|record| header.place(record)), [first..first + 3, first + 3..first + 4, first + 4..first + 6]);
            file.pop();
            let error = parse(file).expect_err("a record cut short");
            assert!(error.contains("its first 3 variants end at byte"), "{control:#b}: {error}");
        }
    }

    #[test]
    fn files_that_gnomon_does_not_read_are_refused_by_what_they_are() {
        let head = |mode: u8, control: u8| vec![0x6c, 0x1b, mode, 1, 0, 0, 0, 1, 0, 0, 0, control];
        for (file, expected) in [
            (b"##fileformat=VCFv4.2".to_vec(), "does not start as a .pgen"),
            (vec![0x6c, 0x1b], "truncated within its header"),
            (head(0x10, 0)[..11].to_vec(), "truncated within its header"),
            (head(0x03, 0), "dosages in records of one length"),
            (head(0x20, 0), "in another file"),
            (head(0x10, 8), "in one field"),
            (head(0x55, 0), "0x55"),
            (head(0x02, 0x40), "it holds 12 bytes, not the 13"),
        ] {
            let error = parse(file).expect_err(expected);
            assert!(error.contains(expected), "{expected}: {error}");
        }
        assert!(PgenHeader::parse(&Bytes(vec![0x6c, 0x1b, 0x01])).expect("a .bed").is_none());
    }
}
