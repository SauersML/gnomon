//! PLINK 2 filesets (`.pgen`, `.pvar`, `.psam`) as one [`CallSource`].
//!
//! Sites whose records store dosages come as dosages, to the last bit of the file, and the others
//! as hard calls. Each batch first reads its records together, with those they are written
//! against, so a remote file costs a request for each stretch of wanted records.

use super::bed::{MAGIC, clear_padding};
use super::fetched::Fetched;
use super::numbered::RowCalls;
use super::rows::{Keep, Row, Rows, Table, agree, failed, next_batch, of_file};
use super::{Build, CallSource, Calls, Chrom, Locus, Positions, Sample, SiteBatch, Unit};
use crate::files::ByteRangeSource;
use crate::filters::FailedFilters;
use crate::pgen::{Counted, Decoding, PgenHeader, PgenRecords, count_other_allele};
use crate::pipeline_error::PipelineError;
use crate::psam;
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One cohort in one or more PLINK 2 filesets.
pub struct PgenCalls {
    samples: Vec<Sample>,
    filesets: Vec<Fileset>,
    /// Bytes a row of hard calls takes.
    stride: usize,
    /// Whether the hard calls are read where a record stores dosages beside them.
    hard: bool,
    /// Whether the calls of records that failed a filter are missing.
    failed_missing: bool,
    /// As in [`CallSource::highest`] and [`CallSource::failed_filters`].
    highest: Vec<(Chrom, u32)>,
    failed_filters: FailedFilters,
}

struct Fileset {
    pvar: PathBuf,
    pgen: Arc<Fetched>,
    /// `None` when the file is a `.bed`, whose rows count the REF.
    header: Option<Arc<PgenHeader>>,
}

/// The records of one fileset in one pass, or `None` when its file is a `.bed`.
pub(super) type Records = Option<PgenRecords>;

impl Fetched {
    /// Reads the header and the table of the records' lengths, which lies between it and the
    /// first record, all at once.
    fn header(&self) -> Result<Option<PgenHeader>, PipelineError> {
        let mut start = [0u8; 20];
        if self.len >= start.len() as u64 {
            self.read_at(0, &mut start)
                .map_err(|err| of_file(self.object.path(), err))?;
            if let [_, _, 0x10 | 0x11, .., a, b, c, d, e, f, g, h] = start {
                let first_record = u64::from_le_bytes([a, b, c, d, e, f, g, h]);
                self.hold(std::iter::once(0..first_record.min(self.len)).collect())?;
            }
        }
        PgenHeader::parse(self).map_err(|err| of_file(self.object.path(), err))
    }
}

/// `err`, of decoding `record`, with the record's number in the file.
fn of_variant(record: u32, err: PipelineError) -> PipelineError {
    match err {
        PipelineError::Io(message) => PipelineError::Io(format!("variant {}: {message}", record + 1)),
        other => other,
    }
}

impl PgenCalls {
    /// Opens the filesets at `prefixes`, local or remote, each given without an extension or by
    /// its `.pgen`. Every `.psam` must list the same people in the same order.
    pub fn open(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let mut samples = None;
        let mut filesets = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            let member = |extension: &str| {
                let text = prefix.to_string_lossy();
                PathBuf::from(format!("{}.{extension}", text.strip_suffix(".pgen").unwrap_or(&text)))
            };
            let psam = member("psam");
            let people = psam::read(&psam)?.into_iter().map(|person| Sample {
                fid: person.fid,
                iid: person.iid,
                sex: match person.sex.as_str() {
                    "1" | "M" | "m" => 1,
                    "2" | "F" | "f" => 2,
                    _ => 0,
                },
            });
            agree(&mut samples, psam, people.collect())?;
            let pgen = Fetched::open(&member("pgen"))?;
            filesets.push(Fileset {
                pvar: member("pvar"),
                header: pgen.header()?.map(Arc::new),
                pgen: Arc::new(pgen),
            });
        }
        let (_, samples) = samples.ok_or_else(|| PipelineError::Io("No PLINK 2 fileset was given".to_string()))?;
        Ok(Self {
            stride: samples.len().div_ceil(4),
            samples,
            filesets,
            hard: false,
            failed_missing: false,
            highest: Vec::new(),
            failed_filters: FailedFilters::default(),
        })
    }

    /// The same filesets by their hard calls alone.
    pub fn hard_calls(self) -> Self {
        Self { hard: true, ..self }
    }

    /// The same filesets with the calls of every record `missing` whose FILTER in the `.pvar` is neither
    /// PASS nor `.`.
    pub fn failed_calls_missing(self, missing: bool) -> Self {
        Self { failed_missing: missing, ..self }
    }

    /// The file that lists the rows of `fileset`.
    pub(super) fn table(&self, fileset: u32) -> &Path {
        &self.filesets[fileset as usize].pvar
    }

    /// The rows to `keep` of every fileset, in the order of the files, and each fileset's records.
    pub(super) fn rows(&self, keep: Keep<'_>) -> Result<(Rows, Vec<Records>), PipelineError> {
        let people = self.samples.len();
        let mut found = Rows::default();
        let mut records = Vec::with_capacity(self.filesets.len());
        for (number, fileset) in self.filesets.iter().enumerate() {
            let path = fileset.pgen.object.path();
            let (variants, alts) = found.read(&fileset.pvar, Table::pvar(), number as u32, keep)?;
            let Some(header) = &fileset.header else {
                let expected = MAGIC.len() as u64 + u64::from(variants) * self.stride as u64;
                if fileset.pgen.len != expected {
                    let message = format!("it holds {} bytes, not the {expected} its .pvar and .psam ask for", fileset.pgen.len);
                    return Err(failed(path, message));
                }
                if alts.iter().any(|&alts| alts > 1) {
                    return Err(failed(path, "it is a .bed, which holds one ALT a variant, but its .pvar lists others"));
                }
                records.push(None);
                continue;
            };
            let source: Arc<dyn ByteRangeSource> = Arc::<Fetched>::clone(&fileset.pgen);
            let of_pgen = PgenRecords::new(source, Arc::clone(header), people, alts).map_err(|err| of_file(path, err))?;
            records.push(Some(of_pgen));
        }
        Ok((found, records))
    }

    /// Bytes that `row`'s record takes in its file.
    pub(super) fn stored_len(&self, row: &Row) -> usize {
        let header = &self.filesets[row.fileset as usize].header;
        header.as_ref().map_or(self.stride, |header| header.len_of(row.record))
    }

    /// Whether `row`'s record stores dosages.
    pub(super) fn holds_dosages(&self, row: &Row) -> bool {
        let header = &self.filesets[row.fileset as usize].header;
        header.as_ref().is_some_and(|header| header.holds_dosages(row.record))
    }

    /// Where `row`'s calls lie when its file is a `.bed`.
    fn bed_range(&self, row: &Row) -> Range<u64> {
        let start = MAGIC.len() as u64 + u64::from(row.record) * self.stride as u64;
        start..start + self.stride as u64
    }

    /// Reads the records of `rows`, and those they are written against, into memory.
    fn fetch(&self, rows: &[Row]) -> Result<(), PipelineError> {
        for (number, fileset) in self.filesets.iter().enumerate() {
            let path = fileset.pgen.object.path();
            let mut ranges = Vec::new();
            let mut last = None;
            for row in rows.iter().filter(|row| row.fileset as usize == number) {
                if last.replace(row.record) == Some(row.record) {
                    continue;
                }
                match &fileset.header {
                    Some(header) => {
                        let places = header.places(row.record);
                        ranges.extend(places.map_err(|err| of_file(path, of_variant(row.record, err)))?);
                    }
                    None => ranges.push(self.bed_range(row)),
                }
            }
            fileset.pgen.hold(ranges)?;
        }
        Ok(())
    }

    /// Fills `out` with the calls of `rows`, `width` of them a row, on every thread: `write` gets each
    /// row with what decodes its fileset, or `None` for a `.bed`.
    fn decode<T: Send>(
        &self,
        rows: &[Row],
        records: &[Records],
        out: &mut [T],
        width: usize,
        write: impl Fn(Option<&mut Decoding<'_>>, &Row, &mut [T]) -> Result<(), PipelineError> + Sync,
    ) -> Result<(), PipelineError> {
        let per_task = rows.len().div_ceil(rayon::current_num_threads().max(1) * 4);
        rows.par_chunks(per_task)
            .zip(out.par_chunks_mut(per_task * width))
            .try_for_each(|(rows, mut out)| {
                for run in rows.chunk_by(|a, b| a.fileset == b.fileset) {
                    let (mine, tail) = std::mem::take(&mut out).split_at_mut(run.len() * width);
                    out = tail;
                    let number = run[0].fileset as usize;
                    let mut decoding = records[number].as_ref().map(PgenRecords::decoding);
                    for (row, calls) in run.iter().zip(mine.chunks_exact_mut(width)) {
                        write(decoding.as_mut(), row, calls).map_err(|err| {
                            let path = self.filesets[number].pgen.object.path();
                            of_file(path, of_variant(row.record, err))
                        })?;
                    }
                }
                Ok(())
            })
    }

    /// Reads the hard calls of `rows` into `codes`, row after row, as a `.bed` holds them: they count
    /// the REF.
    pub(super) fn read_as_bed(&self, rows: &[Row], records: &[Records], codes: &mut [u8]) -> Result<(), PipelineError> {
        self.fetch(rows)?;
        self.decode(rows, records, codes, self.stride, |decoding, row, codes| {
            self.codes(decoding, row, Counted::Others, codes)
        })
    }

    /// Reads `rows`, and has `write` put the copies of the REF of each into its `width` values of `out`.
    pub(super) fn read_each(
        &self,
        rows: &[Row],
        records: &[Records],
        out: &mut [f64],
        width: usize,
        write: &(impl Fn(RowCalls<'_>, &mut [f64]) + Sync),
    ) -> Result<(), PipelineError> {
        self.fetch(rows)?;
        self.decode(rows, records, out, width, |decoding, row, out| {
            if self.holds_dosages(row) {
                let mut digits = vec![0; self.samples.len()];
                self.dosages(decoding, row, &mut digits)?;
                for digits in digits.iter_mut().filter(|digits| **digits != i32::MIN) {
                    *digits = (2 << 14) - *digits;
                }
                write(RowCalls::Dosages(&digits), out);
            } else {
                let mut codes = vec![0; self.stride];
                self.codes(decoding, row, Counted::Others, &mut codes)?;
                write(RowCalls::Codes(&codes), out);
            }
            Ok(())
        })
    }

    /// Writes `row`'s calls as codes of the copies of what is `counted`.
    fn codes(
        &self,
        decoding: Option<&mut Decoding<'_>>,
        row: &Row,
        counted: Counted,
        codes: &mut [u8],
    ) -> Result<(), PipelineError> {
        match decoding {
            _ if row.failed && self.failed_missing => codes.fill(0b01_01_01_01),
            Some(decoding) => decoding.codes(row.record, row.alt, counted, codes)?,
            None => {
                let pgen = &self.filesets[row.fileset as usize].pgen;
                pgen.read_at(self.bed_range(row).start, codes)?;
                if counted == Counted::Alt {
                    count_other_allele(codes);
                }
            }
        }
        clear_padding(codes, self.samples.len());
        Ok(())
    }

    /// Writes `row`'s copies of its ALT, in 16,384ths.
    fn dosages(&self, decoding: Option<&mut Decoding<'_>>, row: &Row, digits: &mut [i32]) -> Result<(), PipelineError> {
        if row.failed && self.failed_missing {
            digits.fill(i32::MIN);
            return Ok(());
        }
        if let Some(decoding) = decoding {
            return decoding.dosages(row.record, row.alt, digits);
        }
        let mut codes = vec![0u8; self.stride];
        self.codes(None, row, Counted::Alt, &mut codes)?;
        for (person, digits) in digits.iter_mut().enumerate() {
            let code = codes[person / 4] >> (2 * (person % 4)) & 3;
            *digits = [0, i32::MIN, 1 << 14, 2 << 14][usize::from(code)];
        }
        Ok(())
    }
}

impl CallSource for PgenCalls {
    fn samples(&self) -> &[Sample] {
        &self.samples
    }

    fn build(&self) -> Option<Build> {
        None
    }

    fn unit(&self) -> Unit {
        if !self.hard && self.filesets.iter().flat_map(|fileset| &fileset.header).any(|header| header.holds_any_dosages()) {
            Unit::Binary(14)
        } else {
            Unit::Decimal(0)
        }
    }

    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
        Ok(self.rows(Keep::Loci)?.0.loci)
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let people = self.samples.len();
        let (mut found, records) = self.rows(wanted.into())?;
        found.sort();
        self.highest.clone_from(&found.chroms);
        self.failed_filters = std::mem::take(&mut found.failed_filters);
        let dosed = |row: &Row| !self.hard && self.holds_dosages(row);
        // The records of a batch are in memory with its calls, and one with dosages may be far longer
        // than the hard calls read from it.
        let len = |row: &Row, dosages| {
            let calls = if dosages { people * size_of::<i32>() } else { self.stride };
            calls + self.stored_len(row)
        };
        let (mut codes, mut digits) = (Vec::new(), Vec::new());
        let mut rest = &found.rows[..];
        while !rest.is_empty() {
            let (taken, dosages) = next_batch(rest, budget, dosed, len);
            let (rows, tail) = rest.split_at(taken);
            rest = tail;
            self.fetch(rows)?;
            let calls = if dosages {
                digits.resize(taken * people, 0);
                self.decode(rows, &records, &mut digits, people, |decoding, row, digits| {
                    self.dosages(decoding, row, digits)
                })?;
                Calls::Dosed {
                    digits: Cow::Borrowed(&digits[..]),
                }
            } else {
                codes.resize(taken * self.stride, 0);
                self.decode(rows, &records, &mut codes, self.stride, |decoding, row, codes| {
                    self.codes(decoding, row, Counted::Alt, codes)
                })?;
                Calls::Hard {
                    bytes: Cow::Borrowed(&codes[..]),
                    stride: self.stride,
                }
            };
            visit(found.batch(rows, true, calls))?;
        }
        Ok(())
    }

    fn highest(&self) -> &[(Chrom, u32)] {
        &self.highest
    }

    fn failed_filters(&self) -> Option<&FailedFilters> {
        Some(&self.failed_filters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tests::serve;

    /// Six people at five records, as plink2 stores them: codes, dosages for some, codes written
    /// against the record before, two ALTs with phase, and a rare variant.
    fn write_fileset(prefix: &Path) {
        let member = |extension: &str| format!("{}.{extension}", prefix.display());
        let psam: String = (0..6).map(|person| format!("p{person}\t{}\n", person % 3)).collect();
        std::fs::write(member("psam"), format!("#IID\tSEX\n{psam}")).expect("write psam");
        let pvar = "##source=test\n#CHROM\tPOS\tID\tREF\tALT\n\
                    chr2\t100\ta\tA\tG\nchr2\t200\tb\tC\tT\nchr2\t300\tc\tG\tGA\nchr2\t300\td\tG\tC,T\n1\t50\te\tT\tA\n";
        std::fs::write(member("pvar"), pvar).expect("write pvar");
        let records: [(u8, Vec<u8>); 5] = [
            // 0, 1, 2, missing, 1, 0 copies.
            (0x00, vec![0b11_10_01_00, 0b00_01]),
            // Hard calls 0, 1, missing, 2, 0, 0; people 1 and 2 store dosages of 0.75 and 0.3.
            (0x60, [vec![0b10_11_01_00, 0b00_00, 0b0000_0110], vec![0x00, 0x30, 0x33, 0x13]].concat()),
            // The record before, but person 4 carries one copy.
            (0x02, vec![1, 4, 0b01]),
            // REF/ALT1, ALT1/ALT2, REF/REF, ALT2/ALT2, REF/ALT2 and missing, every het phased.
            (0x18, vec![0b10_00_10_01, 0b11_01, 0x00, 0b10, 0b11, 0b10, 0b0000_0010]),
            // Person 5 alone carries a copy.
            (0x04, vec![1, 5, 0b01]),
        ];
        let mut pgen = vec![0x6c, 0x1b, 0x10, 5, 0, 0, 0, 6, 0, 0, 0, 0x04];
        let header = pgen.len() + 8 + 2 * records.len();
        pgen.extend((header as u64).to_le_bytes());
        pgen.extend(records.iter().map(|(kind, _)| *kind));
        pgen.extend(records.iter().map(|(_, record)| record.len() as u8));
        pgen.extend(records.iter().flat_map(|(_, record)| record.clone()));
        std::fs::write(member("pgen"), pgen).expect("write pgen");
    }

    /// One row: chromosome, position, record in its batch, alleles, and each person's copies in
    /// 16,384ths.
    type Told = (String, u32, u32, String, String, Vec<Option<i32>>);

    fn read_rows(source: &mut PgenCalls, wanted: Option<&Positions>, budget: usize) -> (Vec<Told>, Vec<bool>) {
        let people = source.samples().len();
        let (mut told, mut dosed) = (Vec::new(), Vec::new());
        source
            .for_each_batch(wanted, budget, &mut |batch| {
                assert_eq!(batch.declared, vec![true; batch.len()]);
                for row in 0..batch.len() {
                    let copies = match &batch.calls {
                        Calls::Hard { bytes, stride } => {
                            let codes = &bytes[row * stride..][..*stride];
                            let code = |person: usize| usize::from(codes[person / 4] >> (2 * (person % 4)) & 3);
                            assert!((people..4 * stride).all(|padding| code(padding) == 0));
                            (0..people).map(|person| [Some(0), None, Some(1 << 14), Some(2 << 14)][code(person)]).collect()
                        }
                        Calls::Dosed { digits } => {
                            let digits = &digits[row * people..][..people];
                            digits.iter().map(|&digits| (digits != i32::MIN).then_some(digits)).collect()
                        }
                    };
                    let (first, second) = batch.alleles.get(row);
                    told.push((batch.chrom.to_string(), batch.pos[row], batch.record[row], first.into(), second.into(), copies));
                    dosed.push(matches!(batch.calls, Calls::Dosed { .. }));
                }
                Ok(())
            })
            .expect("read");
        (told, dosed)
    }

    #[test]
    fn records_give_their_calls_and_stored_dosages() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let mut source = PgenCalls::open(&[prefix]).expect("open");
        assert_eq!(source.samples()[2], Sample { fid: "p2".into(), iid: "p2".into(), sex: 2 });
        assert_eq!(source.unit(), Unit::Binary(14));
        let whole = |copies: [i32; 6]| copies.map(|copies| (copies >= 0).then_some(copies << 14)).to_vec();
        let row = |chrom: &str, pos, first: &str, second: &str, copies| (chrom.to_string(), pos, first.to_string(), second.to_string(), copies);
        let mut dosages = whole([0, 1, -1, 2, 0, 0]);
        (dosages[1], dosages[2]) = (Some(12_288), Some(4_915));
        let expected = [
            row("1", 50, "T", "A", whole([0, 0, 0, 0, 0, 1])),
            row("2", 100, "A", "G", whole([0, 1, 2, -1, 1, 0])),
            row("2", 200, "C", "T", dosages),
            // Written against the hard calls of position 200, not its dosages.
            row("2", 300, "G", "GA", whole([0, 1, -1, 2, 1, 0])),
            row("2", 300, "G", "C", whole([1, 1, 0, 0, 0, -1])),
            row("2", 300, "G", "T", whole([0, 1, 0, 2, 1, -1])),
        ];
        for budget in [1, 30, 1 << 20] {
            let (told, dosed) = read_rows(&mut source, None, budget);
            assert_eq!(dosed, [false, false, true, false, false, false], "{budget}");
            let records: Vec<u32> = told[3..].iter().map(|row| row.2).collect();
            assert_eq!(records, [0, 1, 1], "{budget}");
            let told: Vec<_> = told.into_iter().map(|(chrom, pos, _, first, second, copies)| (chrom, pos, first, second, copies)).collect();
            assert_eq!(told, expected, "{budget}");
        }
        let loci = [(Chrom::parse("2"), vec![100, 200, 300, 300, 300]), (Chrom::parse("1"), vec![50])];
        assert_eq!(source.loci().expect("loci"), loci);
        let wanted: Positions = [(Chrom::parse("chr2"), 300), (Chrom::parse("3"), 50)].into_iter().collect();
        assert_eq!(read_rows(&mut source, Some(&wanted), 1 << 20).0.len(), 3);
        assert_eq!(source.highest(), [(Chrom::parse("1"), 50), (Chrom::parse("2"), 300)]);
    }

    /// A `.pvar` may say which of its records failed a filter. Their calls are given, or are missing.
    #[test]
    fn records_that_failed_a_filter_are_counted_and_can_be_missing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let (unfiltered, _) = read_rows(&mut PgenCalls::open(std::slice::from_ref(&prefix)).expect("open"), None, 1 << 20);
        let pvar = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
                    chr2\t100\ta\tA\tG\t.\tPASS\t.\nchr2\t200\tb\tC\tT\t.\tq10\t.\nchr2\t300\tc\tG\tGA\t.\t.\t.\n\
                    chr2\t300\td\tG\tC,T\t.\ts50;q10\t.\n1\t50\te\tT\tA\t.\tq10\t.\n";
        std::fs::write(prefix.with_extension("pvar"), pvar).expect("write pvar");
        let wanted: Positions = [100, 200, 300].map(|position| (Chrom::parse("2"), position)).into_iter().collect();
        let failed: FailedFilters =
            serde_json::from_str(r#"{"failed_filter_records": 2, "failed_filters": {"q10": 2, "s50": 1}}"#).expect("filters");
        for missing in [false, true] {
            let mut source = PgenCalls::open(std::slice::from_ref(&prefix)).expect("open");
            let mut expected = unfiltered[1..].to_vec();
            if missing {
                source = source.failed_calls_missing(true);
                [1, 3, 4].into_iter().for_each(|row| expected[row].5.fill(None));
            }
            assert_eq!(read_rows(&mut source, Some(&wanted), 1 << 20).0, expected, "{missing}");
            assert_eq!(source.failed_filters(), Some(&failed));
        }
    }

    /// The records take 2, 7, 3 and 7 bytes on chromosome 2, the last of them for two rows, and a
    /// row of hard calls takes 2.
    #[test]
    fn a_batch_counts_the_records_it_reads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let mut source = PgenCalls::open(&[prefix]).expect("open").hard_calls();
        for (budget, expected) in [(12, &[1, 1, 1, 3][..]), (13, &[1, 2, 3]), (35, &[1, 2, 3]), (36, &[1, 5])] {
            let mut lens = Vec::new();
            let mut note = |batch: SiteBatch<'_>| {
                lens.push(batch.len());
                Ok(())
            };
            source.for_each_batch(None, budget, &mut note).expect("read");
            assert_eq!(lens, expected, "{budget}");
        }
    }

    /// Nobody carries the ALT that a record does not have, and a score of its REF needs the site.
    /// `loci` leaves the row out, since sex inference counts variants.
    #[test]
    fn a_record_without_an_alt_is_a_row() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        std::fs::write(prefix.with_extension("psam"), "#IID\tSEX\np0\t1\np1\t1\np2\t2\np3\t2\n").expect("write psam");
        std::fs::write(prefix.with_extension("pvar"), "#CHROM\tPOS\tID\tREF\tALT\n1\t50\ta\tA\t.\n").expect("write pvar");
        let bed = vec![0x6c, 0x1b, 0x01, 0b01_11_11_11];
        let fixed = vec![0x6c, 0x1b, 0x02, 1, 0, 0, 0, 4, 0, 0, 0, 0x40, 0b11_00_00_00];
        for pgen in [bed, fixed] {
            std::fs::write(prefix.with_extension("pgen"), &pgen).expect("write pgen");
            let mut source = PgenCalls::open(std::slice::from_ref(&prefix)).expect("open");
            let expected = ("1".to_string(), 50, 0, "A".to_string(), ".".to_string(), vec![Some(0), Some(0), Some(0), None]);
            assert_eq!(read_rows(&mut source, None, 1 << 20).0, [expected], "mode {}", pgen[2]);
            assert!(source.loci().expect("loci").iter().all(|(_, positions)| positions.is_empty()));
        }
    }

    /// The header may say how many alleles each record has, in up to three bytes, before the
    /// first record.
    #[test]
    fn a_header_with_allele_counts_is_read_past_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let expected = read_rows(&mut PgenCalls::open(std::slice::from_ref(&prefix)).expect("open"), None, 1 << 20);
        let plain = std::fs::read(prefix.with_extension("pgen")).expect("read");
        for bytes in 1..=3u8 {
            let mut pgen = plain.clone();
            pgen[11] |= bytes << 4;
            pgen[12] += 5 * bytes;
            let first_record = usize::from(plain[12]);
            pgen.splice(first_record..first_record, vec![0; 5 * usize::from(bytes)]);
            std::fs::write(prefix.with_extension("pgen"), pgen).expect("write");
            let mut source = PgenCalls::open(std::slice::from_ref(&prefix)).expect("open");
            assert_eq!(read_rows(&mut source, None, 1 << 20), expected, "{bytes} bytes");
        }
    }

    /// A remote fileset gives the rows a local one does. A pass asks for its `.pvar` again, and for
    /// nothing of a `.pgen` that the request which opened it gave whole.
    #[test]
    fn a_remote_fileset_gives_the_rows_of_a_local_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let served = [("/cohort.psam", "psam"), ("/cohort.pvar", "pvar"), ("/cohort.pgen", "pgen")]
            .map(|(name, extension)| (name, std::fs::read(prefix.with_extension(extension)).expect("read")));
        let (address, requests) = serve(served.to_vec(), true);
        let mut remote = PgenCalls::open(&[PathBuf::from(format!("{address}/cohort"))]).expect("open");
        let mut local = PgenCalls::open(&[prefix]).expect("open");
        assert_eq!(remote.samples(), local.samples());
        requests.lock().expect("log").clear();
        assert_eq!(read_rows(&mut remote, None, 30), read_rows(&mut local, None, 30));
        let log = requests.lock().expect("log").clone();
        assert!(log.len() == 1 && log[0].0 == "/cohort.pvar", "{log:?}");
    }

    #[test]
    fn damaged_files_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix);
        let read = |name: &str| std::fs::read(prefix.with_extension(name)).expect("read");
        let (pgen, pvar, psam) = (read("pgen"), read("pvar"), read("psam"));
        let last_line = |text: &[u8]| text[..text.len() - 1].iter().rposition(|&byte| byte == b'\n').expect("two lines") + 1;
        let second = pgen.windows(4).position(|bytes| bytes == [0x00, 0x30, 0x33, 0x13]).expect("the dosages");
        let mut above = pgen.clone();
        above[second + 1] = 0x81;
        for (name, bytes, expected) in [
            ("pgen", pgen[..pgen.len() - 1].to_vec(), "truncated"),
            ("pgen", above, "variant 2: "),
            ("pvar", pvar[..last_line(&pvar)].to_vec(), "but its .pvar lists 4"),
            ("psam", psam[..last_line(&psam)].to_vec(), "but its .psam lists 5"),
        ] {
            write_fileset(&prefix);
            std::fs::write(prefix.with_extension(name), bytes).expect("write");
            let refused = PgenCalls::open(std::slice::from_ref(&prefix))
                .and_then(|mut source| source.for_each_batch(None, 1 << 20, &mut |_| Ok(())))
                .expect_err("refused")
                .to_string();
            assert!(refused.contains(expected) && refused.contains("cohort."), "{expected}: {refused}");
        }
    }
}
