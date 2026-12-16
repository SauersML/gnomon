//! PLINK 1 filesets (`.bed`, `.bim`, `.fam`) as one [`CallSource`].
//!
//! The `.bim` files are read once a pass, and the rows at wanted positions sorted when the files
//! do not keep them in genome order, so one cohort may be split over filesets in any way and its
//! rows lie anywhere in them. Then each batch reads its own rows: from a local `.bed` with
//! positional reads on the pool, from a remote one ahead of the caller.

use super::{Alleles, Build, CallSource, Calls, Chrom, Positions, Sample, SiteBatch};
use crate::pipeline_error::PipelineError;
use crate::range_fetch::PlannedReader;
use crate::reader::BLOCKS_PER_WORKER;
use crate::reader::object::{Object, join_near};
use crate::reader::records::{Layout, complete_records, parts};
use crate::reader::stream::{Bytes, InflatedStream};
use rayon::prelude::*;
use std::borrow::Cow;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The first bytes of a `.bed` that keeps a variant's calls together.
const MAGIC: [u8; 3] = [0x6c, 0x1b, 0x01];
/// Bytes of rows one task of a local read fills.
const TASK_LEN: usize = 1 << 20;
/// Unwanted bytes a local read takes in to reach its next row, instead of ending there.
const LOCAL_GAP: u64 = 16 << 10;

fn failed(path: &Path, message: impl Display) -> PipelineError {
    PipelineError::Io(format!("'{}': {message}", path.display()))
}

/// One cohort in one or more PLINK 1 filesets.
pub struct BedCalls {
    samples: Vec<Sample>,
    filesets: Vec<Fileset>,
    /// Bytes a row takes.
    stride: usize,
}

struct Fileset {
    bim: PathBuf,
    bed: Object,
}

/// A wanted row, by where it lies in the genome and in the files.
struct Row {
    /// Its chromosome's place among those the files name, in genome order.
    chrom: u32,
    pos: u32,
    fileset: u32,
    row: u64,
    /// Where its alleles start in the text that holds all rows', and the length of each.
    alleles: usize,
    lengths: (u32, u32),
}

/// The wanted rows of a pass, in genome order.
struct Rows {
    chroms: Vec<Chrom>,
    rows: Vec<Row>,
    alleles: String,
}

impl BedCalls {
    /// Opens the filesets at `prefixes`, local or remote, each given without an extension or by
    /// its `.bed`. Every `.fam` must list the same people in the same order.
    pub fn open(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let mut samples: Option<(PathBuf, Vec<Sample>)> = None;
        let mut filesets = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            let member = |extension: &str| {
                let text = prefix.to_string_lossy();
                PathBuf::from(format!("{}.{extension}", text.strip_suffix(".bed").unwrap_or(&text)))
            };
            let fam = member("fam");
            let people = read_fam(&fam)?;
            match &samples {
                Some((first, listed)) if *listed != people => {
                    let message = format!("it does not list the people of '{}', in its order", first.display());
                    return Err(failed(&fam, message));
                }
                Some(_) => {}
                None => samples = Some((fam, people)),
            }
            let bed = Object::open(&member("bed"))?;
            let mut magic = [0u8; MAGIC.len()];
            bed.read_at(0, &mut magic).map_err(|err| failed(bed.path(), err))?;
            if magic != MAGIC {
                return Err(failed(
                    bed.path(),
                    if magic[..2] == MAGIC[..2] {
                        "it keeps each person's calls together, as no current PLINK writes; convert it with plink --make-bed"
                    } else {
                        "it is not a PLINK 1 .bed file"
                    },
                ));
            }
            filesets.push(Fileset {
                bim: member("bim"),
                bed,
            });
        }
        let (_, samples) = samples.ok_or_else(|| PipelineError::Io("No PLINK fileset was given".to_string()))?;
        Ok(Self {
            stride: samples.len().div_ceil(4),
            samples,
            filesets,
        })
    }

    /// The rows at `wanted` positions of every fileset, whose `.bed` must hold a row for every
    /// line of its `.bim` and nothing more.
    fn rows(&self, wanted: Option<&Positions>) -> Result<Rows, PipelineError> {
        let mut found = Rows {
            chroms: Vec::new(),
            rows: Vec::new(),
            alleles: String::new(),
        };
        for (number, fileset) in self.filesets.iter().enumerate() {
            let lines = found.read_bim(&fileset.bim, number as u32, wanted)?;
            let expected = MAGIC.len() as u64 + lines * self.stride as u64;
            if let Some(len) = fileset.bed.len().filter(|&len| len != expected) {
                let message = format!(
                    "it holds {len} bytes, not the {expected} of {lines} variants and {} people: it is truncated, or of another .bim or .fam",
                    self.samples.len()
                );
                return Err(failed(fileset.bed.path(), message));
            }
        }
        found.sort();
        Ok(found)
    }

    /// Where `row` starts in its `.bed`.
    fn offset(&self, row: &Row) -> u64 {
        MAGIC.len() as u64 + row.row * self.stride as u64
    }

    /// The remote filesets' readers, each of which fetches the `rows` of its `.bed` ahead. There
    /// is none for a local file, or where the rows are not in the order of the file.
    fn read_ahead(&self, rows: &[Row]) -> Vec<Option<PlannedReader>> {
        let stride = self.stride as u64;
        let plan = |number: usize| {
            let bed = &self.filesets[number].bed;
            if !bed.is_remote() {
                return None;
            }
            let ranges = || {
                let of_file = rows.iter().filter(move |row| row.fileset as usize == number);
                of_file.map(move |row| self.offset(row)..self.offset(row) + stride)
            };
            ranges().is_sorted_by_key(|range| range.start).then(|| bed.read_ahead(join_near(ranges())))?
        };
        (0..self.filesets.len()).map(plan).collect()
    }

    /// Reads the calls of `rows` into `calls`, row after row.
    fn read(&self, rows: &[Row], ahead: &[Option<PlannedReader>], calls: &mut [u8]) -> Result<(), PipelineError> {
        let stride = self.stride;
        if ahead.iter().any(Option::is_some) {
            for (row, calls) in rows.iter().zip(calls.chunks_exact_mut(stride)) {
                let number = row.fileset as usize;
                let bed = &self.filesets[number].bed;
                match &ahead[number] {
                    Some(reader) if !bed.holds(self.offset(row), stride) => reader.read_at(self.offset(row), calls)?,
                    _ => bed.read_at(self.offset(row), calls).map_err(|err| failed(bed.path(), err))?,
                }
            }
        } else {
            let per_task = (TASK_LEN / stride).max(1);
            rows.par_chunks(per_task)
                .zip(calls.par_chunks_mut(per_task * stride))
                .try_for_each_init(Vec::new, |span, (rows, calls)| self.read_task(rows, calls, span))?;
        }
        // Bits past the last person are padding, which a file may fill with anything.
        let used = self.samples.len() % 4;
        if used > 0 {
            let mask = (1u8 << (2 * used)) - 1;
            for calls in calls.chunks_exact_mut(stride) {
                calls[stride - 1] &= mask;
            }
        }
        Ok(())
    }

    /// Reads rows of a local `.bed`, with one read for those that lie near one another.
    fn read_task(&self, rows: &[Row], calls: &mut [u8], span: &mut Vec<u8>) -> Result<(), PipelineError> {
        let stride = self.stride;
        let near = |a: &Row, b: &Row| {
            a.fileset == b.fileset && b.row > a.row && (b.row - a.row - 1) * stride as u64 <= LOCAL_GAP
        };
        let mut rest = calls;
        for run in rows.chunk_by(near) {
            let (calls, tail) = std::mem::take(&mut rest).split_at_mut(run.len() * stride);
            rest = tail;
            let bed = &self.filesets[run[0].fileset as usize].bed;
            let first = run[0].row;
            let rows_spanned = (run[run.len() - 1].row - first + 1) as usize;
            if rows_spanned == run.len() {
                bed.read_at(self.offset(&run[0]), calls)
                    .map_err(|err| failed(bed.path(), err))?;
                continue;
            }
            span.resize(rows_spanned * stride, 0);
            bed.read_at(self.offset(&run[0]), span)
                .map_err(|err| failed(bed.path(), err))?;
            for (row, calls) in run.iter().zip(calls.chunks_exact_mut(stride)) {
                let start = (row.row - first) as usize * stride;
                calls.copy_from_slice(&span[start..start + stride]);
            }
        }
        Ok(())
    }
}

impl CallSource for BedCalls {
    fn samples(&self) -> &[Sample] {
        &self.samples
    }

    fn build(&self) -> Option<Build> {
        None
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let Rows { chroms, rows, alleles } = self.rows(wanted)?;
        let ahead = self.read_ahead(&rows);
        let most = (budget / self.stride.max(1)).max(1);
        let mut calls = Vec::new();
        let mut rest = &rows[..];
        while let Some(first) = rest.first() {
            // As many whole positions of one chromosome as fit, or one that does not.
            let mut len = 0;
            for site in rest.chunk_by(|a, b| (a.chrom, a.pos) == (b.chrom, b.pos)) {
                if site[0].chrom != first.chrom || (len > 0 && len + site.len() > most) {
                    break;
                }
                len += site.len();
            }
            let (batch, tail) = rest.split_at(len);
            rest = tail;
            calls.resize(len * self.stride, 0);
            self.read(batch, &ahead, &mut calls)?;
            let mut named = Alleles::default();
            for row in batch {
                let (first, second) = (row.lengths.0 as usize, row.lengths.1 as usize);
                let text = &alleles[row.alleles..row.alleles + first + second];
                named.push(&text[..first], &text[first..]);
            }
            visit(SiteBatch {
                chrom: chroms[first.chrom as usize].clone(),
                pos: batch.iter().map(|row| row.pos).collect(),
                alleles: named,
                record: (0..len as u32).collect(),
                declared: vec![false; len],
                calls: Calls::Hard {
                    bytes: Cow::Borrowed(&calls[..]),
                    stride: self.stride,
                },
            })?;
        }
        Ok(())
    }
}

/// What one part of a `.bim` holds.
struct BimPart {
    /// The chromosomes of its rows, by the number its rows give.
    chroms: Vec<Chrom>,
    /// Its wanted rows, numbered from its first line, with their alleles in `alleles`.
    rows: Vec<Row>,
    alleles: String,
    lines: u64,
    /// The first line that is not a `.bim` row, with what is wrong with it.
    bad: Option<(u64, String)>,
}

impl BimPart {
    fn parse(text: &[u8], wanted: Option<&Positions>) -> Self {
        let mut part = Self {
            chroms: Vec::new(),
            rows: Vec::new(),
            alleles: String::new(),
            lines: 0,
            bad: None,
        };
        // Neighbouring rows are mostly of one chromosome, spelled one way.
        let mut label = String::new();
        let mut number = 0u32;
        let mut positions: &[u32] = &[];
        for line in text.split_inclusive(|&byte| byte == b'\n') {
            let row = part.lines;
            part.lines += 1;
            let (chrom, pos, first, second) = match bim_fields(line) {
                Ok(fields) => fields,
                Err(problem) => {
                    part.bad = Some((row, problem));
                    break;
                }
            };
            let Some(pos) = pos else {
                continue;
            };
            if part.chroms.is_empty() || chrom != label {
                let named = Chrom::parse(chrom);
                positions = wanted.map_or(&[][..], |wanted| wanted.on(&named));
                number = part.chroms.iter().position(|held| *held == named).unwrap_or_else(|| {
                    part.chroms.push(named);
                    part.chroms.len() - 1
                }) as u32;
                label.clear();
                label.push_str(chrom);
            }
            if wanted.is_some() && positions.binary_search(&pos).is_err() {
                continue;
            }
            part.rows.push(Row {
                chrom: number,
                pos,
                fileset: 0,
                row,
                alleles: part.alleles.len(),
                lengths: (first.len() as u32, second.len() as u32),
            });
            part.alleles.push_str(first);
            part.alleles.push_str(second);
        }
        part
    }
}

/// The chromosome, position and two alleles of a `.bim` line. PLINK passes over a row whose
/// position is negative, which has none here.
fn bim_fields(line: &[u8]) -> Result<(&str, Option<u32>, &str, &str), String> {
    let text = std::str::from_utf8(line).map_err(|err| err.to_string())?;
    let mut fields = text.split_ascii_whitespace();
    let mut next = || {
        fields
            .next()
            .ok_or_else(|| "it has fewer than the six columns of a .bim row".to_string())
    };
    let chrom = next()?;
    next()?;
    next()?;
    let pos = next()?;
    let ignored = pos.parse::<i64>().is_ok_and(|pos| pos < 0);
    let pos = match pos.parse::<u32>() {
        Ok(pos) => Some(pos),
        Err(_) if ignored => None,
        Err(_) => return Err(format!("'{pos}' is not a position")),
    };
    Ok((chrom, pos, next()?, next()?))
}

impl Rows {
    /// Adds the wanted rows of the `.bim` at `path`, and gives how many lines it holds.
    fn read_bim(&mut self, path: &Path, fileset: u32, wanted: Option<&Positions>) -> Result<u64, PipelineError> {
        let mut lines = 0u64;
        for_each_text(path, |text| {
            let ranges = parts(Layout::Vcf, text, rayon::current_num_threads().max(1) * 4);
            let found: Vec<BimPart> = ranges
                .into_par_iter()
                .map(|range| BimPart::parse(&text[range], wanted))
                .collect();
            for part in found {
                if let Some((line, problem)) = part.bad {
                    return Err(failed(path, format!("line {}: {problem}", lines + line + 1)));
                }
                let numbers: Vec<u32> = part.chroms.into_iter().map(|chrom| self.number(chrom)).collect();
                let start = self.alleles.len();
                self.alleles.push_str(&part.alleles);
                self.rows.extend(part.rows.into_iter().map(|row| Row {
                    chrom: numbers[row.chrom as usize],
                    fileset,
                    row: lines + row.row,
                    alleles: start + row.alleles,
                    ..row
                }));
                lines += part.lines;
            }
            Ok(())
        })?;
        Ok(lines)
    }

    fn number(&mut self, chrom: Chrom) -> u32 {
        let held = self.chroms.iter().position(|held| *held == chrom);
        held.unwrap_or_else(|| {
            self.chroms.push(chrom);
            self.chroms.len() - 1
        }) as u32
    }

    /// Puts the chromosomes and the rows in genome order.
    fn sort(&mut self) {
        let mut order: Vec<usize> = (0..self.chroms.len()).collect();
        order.sort_by(|&a, &b| self.chroms[a].cmp(&self.chroms[b]));
        let mut place = vec![0u32; order.len()];
        for (index, &chrom) in order.iter().enumerate() {
            place[chrom] = index as u32;
        }
        self.chroms = order.iter().map(|&chrom| self.chroms[chrom].clone()).collect();
        self.rows.par_iter_mut().for_each(|row| row.chrom = place[row.chrom as usize]);
        let key = |row: &Row| (row.chrom, row.pos, row.fileset, row.row);
        if !self.rows.is_sorted_by_key(key) {
            self.rows.par_sort_unstable_by_key(key);
        }
    }
}

/// Gives `visit` the text of the file at `path`, compressed or not, in pieces of whole lines.
fn for_each_text(
    path: &Path,
    mut visit: impl FnMut(&[u8]) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    let unread = |err: std::io::Error| failed(path, err);
    let mut stream = InflatedStream::whole(Arc::new(Object::open(path)?)).map_err(unread)?;
    stream.read_ahead();
    let blocks = rayon::current_num_threads().max(1) * BLOCKS_PER_WORKER;
    let mut text = Bytes::default();
    let mut more = true;
    while more {
        more = stream.fill(&mut text, blocks).map_err(unread)?;
        let (whole, _) = complete_records(Layout::Vcf, text.filled(), !more);
        visit(&text.filled()[..whole])?;
        text.consume(whole);
    }
    Ok(())
}

/// The people a `.fam` lists.
fn read_fam(path: &Path) -> Result<Vec<Sample>, PipelineError> {
    let mut samples = Vec::new();
    let mut number = 0usize;
    for_each_text(path, |text| {
        for line in text.split_inclusive(|&byte| byte == b'\n') {
            number += 1;
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let line = std::str::from_utf8(line).map_err(|err| failed(path, format!("line {number}: {err}")))?;
            let fields: Vec<&str> = line.split_ascii_whitespace().collect();
            let [fid, iid, _, _, sex, ..] = fields[..] else {
                return Err(failed(path, format!("line {number}: it has fewer than the five columns of a person")));
            };
            samples.push(Sample {
                fid: fid.to_string(),
                iid: iid.to_string(),
                sex: match sex {
                    "1" => 1,
                    "2" => 2,
                    _ => 0,
                },
            });
        }
        Ok(())
    })?;
    if samples.is_empty() {
        return Err(failed(path, "it lists no people"));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tests::serve;

    /// One row as a test writes and reads it: chromosome, position, alleles and codes.
    type Told = (String, u32, String, String, Vec<u8>);

    /// `rows` as a fileset of `people` people at `prefix`, with the padding bits of each row set.
    fn write_fileset(prefix: &Path, people: usize, rows: &[Told]) {
        let member = |extension: &str| format!("{}.{extension}", prefix.display());
        let fam: String = (0..people)
            .map(|person| format!("f{person} p{person} 0 0 {} -9\n", person % 3))
            .collect();
        std::fs::write(member("fam"), fam).expect("write fam");
        let bim: String = rows
            .iter()
            .map(|(chrom, pos, first, second, _)| format!("{chrom}\tid\t0\t{pos}\t{first}\t{second}\n"))
            .collect();
        std::fs::write(member("bim"), bim).expect("write bim");
        let mut bed = MAGIC.to_vec();
        for (.., codes) in rows {
            assert_eq!(codes.len(), people);
            for four in codes.chunks(4) {
                let packed = four.iter().enumerate().map(|(place, code)| code << (2 * place)).sum::<u8>();
                bed.push(packed | (0xffu32 << (2 * four.len())) as u8);
            }
        }
        std::fs::write(member("bed"), bed).expect("write bed");
    }

    /// Every row a pass gives, after checks on each batch.
    fn read_rows(source: &mut BedCalls, wanted: Option<&Positions>, budget: usize) -> Vec<Told> {
        let people = source.samples().len();
        let mut told = Vec::new();
        let mut last: Option<(Chrom, u32)> = None;
        source
            .for_each_batch(wanted, budget, &mut |batch| {
                let Calls::Hard { bytes, stride } = &batch.calls else {
                    panic!("a .bed holds hard calls");
                };
                assert!(!batch.is_empty() && batch.len() == batch.alleles.len() && batch.len() == batch.record.len());
                assert_eq!(batch.declared, vec![false; batch.len()]);
                assert_eq!(bytes.len(), batch.len() * stride);
                let one_site = batch.pos.iter().all(|&pos| pos == batch.pos[0]);
                assert!(bytes.len() <= budget.max(*stride) || one_site, "{} bytes", bytes.len());
                let start = Some((batch.chrom.clone(), batch.pos[0]));
                assert!(last < start, "{last:?} and {start:?} share a position or are out of order");
                for (row, calls) in bytes.chunks(*stride).enumerate() {
                    let code = |person: usize| calls[person / 4] >> (2 * (person % 4)) & 3;
                    assert!((people..4 * stride).all(|padding| code(padding) == 0));
                    let (first, second) = batch.alleles.get(row);
                    told.push((
                        batch.chrom.to_string(),
                        batch.pos[row],
                        first.to_string(),
                        second.to_string(),
                        (0..people).map(code).collect(),
                    ));
                }
                last = Some((batch.chrom.clone(), batch.pos[batch.len() - 1]));
                Ok(())
            })
            .expect("read");
        told
    }

    /// 900 rows of `people` people over three chromosomes, some at one position, in genome order.
    fn cohort(people: usize) -> Vec<Told> {
        let mut rows = Vec::new();
        for chrom in ["2", "10", "X"] {
            let mut pos = 5;
            for row in 0..300usize {
                pos += [0, 3, 40, 1][row % 4];
                let codes = (0..people).map(|person| ((row * 7 + person * 5 + row * person) % 4) as u8).collect();
                let first = ["A", "ACGT"][row % 2];
                rows.push((chrom.to_string(), pos, first.to_string(), format!("G{}", "T".repeat(row % 3)), codes));
            }
        }
        rows
    }

    /// However a cohort's rows are ordered and split over filesets, a pass gives them in genome
    /// order, in batches of whole positions within the budget, and gives only the wanted ones.
    #[test]
    fn rows_come_in_genome_order_however_the_files_keep_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        for people in [1, 4, 7, 130] {
            let rows = cohort(people);
            let sorted = dir.path().join(format!("sorted{people}"));
            write_fileset(&sorted, people, &rows);
            // Every seventh row in another file, both files from the last position to the first,
            // with the rows of one position in their own order.
            let mut split = [Vec::new(), Vec::new()];
            for site in rows.chunk_by(|a, b| (&a.0, a.1) == (&b.0, b.1)).rev() {
                let file = usize::from(site[0].1 % 7 == 0);
                split[file].extend(site.iter().map(|row| (format!("chr{}", row.0), row.1, row.2.clone(), row.3.clone(), row.4.clone())));
            }
            let halves = [0, 1].map(|half| dir.path().join(format!("half{half}.{people}")));
            for (prefix, rows) in halves.iter().zip(&split) {
                write_fileset(prefix, people, rows);
            }
            let wanted: Positions = rows.iter().step_by(11).map(|row| (Chrom::parse(&row.0), row.1)).collect();
            let kept: Vec<Told> = rows
                .iter()
                .filter(|row| wanted.on(&Chrom::parse(&row.0)).contains(&row.1))
                .cloned()
                .collect();
            assert!(kept.len() > 80 && kept.len() < rows.len());
            for prefixes in [vec![sorted.clone()], vec![sorted.with_extension("bed")], halves.to_vec()] {
                let mut source = BedCalls::open(&prefixes).expect("open");
                assert_eq!(source.samples()[0], Sample { fid: "f0".into(), iid: "p0".into(), sex: 0 });
                for budget in [1, 100, 1 << 20] {
                    assert!(read_rows(&mut source, None, budget) == rows, "{people} people, {prefixes:?}, {budget}");
                    assert!(read_rows(&mut source, Some(&wanted), budget) == kept, "{people} people, {prefixes:?}, {budget}");
                }
                assert!(read_rows(&mut source, Some(&Positions::default()), 100).is_empty());
            }
        }
    }

    /// A row with a negative position keeps its place in the `.bed` and is not given.
    #[test]
    fn a_row_with_a_negative_position_is_passed_over() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        let mut rows = cohort(5);
        write_fileset(&prefix, 5, &rows);
        let bim = std::fs::read_to_string(prefix.with_extension("bim")).expect("read bim");
        std::fs::write(prefix.with_extension("bim"), bim.replacen("\t8\t", "\t-8\t", 1)).expect("write bim");
        assert_eq!(rows.remove(1).1, 8);
        let mut source = BedCalls::open(&[prefix]).expect("open");
        assert!(read_rows(&mut source, None, 64) == rows);
    }

    /// A remote fileset gives the rows a local one does, and is asked for its `.fam` and `.bim`,
    /// the start of its `.bed`, and one range for each stretch of wanted rows.
    #[test]
    fn a_remote_fileset_is_asked_only_for_wanted_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_fileset(&prefix, 4_000, &cohort(4_000));
        let served = [("/cohort.fam", "fam"), ("/cohort.bim", "bim"), ("/cohort.bed", "bed")]
            .map(|(name, extension)| (name, std::fs::read(prefix.with_extension(extension)).expect("read")));
        let (address, requests) = serve(served.to_vec(), true);
        let mut remote = BedCalls::open(&[PathBuf::from(format!("{address}/cohort"))]).expect("open");
        let mut local = BedCalls::open(&[prefix]).expect("open");
        assert_eq!(remote.samples(), local.samples());
        let all = read_rows(&mut local, None, 1 << 20);
        let wanted: Positions = [10, 310, 311, 610, 890].map(|row: usize| (Chrom::parse(&all[row].0), all[row].1)).into_iter().collect();
        let kept = read_rows(&mut local, Some(&wanted), 1 << 20);
        assert!(kept.len() >= 5);
        requests.lock().expect("log").clear();
        assert!(read_rows(&mut remote, Some(&wanted), 1 << 20) == kept);
        let log = requests.lock().expect("log").clone();
        let bed: Vec<_> = log.iter().filter(|(path, _)| path.ends_with(".bed")).collect();
        assert!(bed.len() <= 3 && log.len() == bed.len() + 1, "{log:?}");
        assert!(read_rows(&mut remote, None, 100_000) == all);
    }

    /// Files that do not belong together, or are cut or damaged, are refused by name.
    #[test]
    fn files_that_disagree_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rows = cohort(6);
        let prefix = dir.path().join("cohort");
        let member = |extension: &str| dir.path().join(format!("cohort.{extension}"));
        let refusal = |prefixes: &[PathBuf]| {
            let read = BedCalls::open(prefixes)
                .and_then(|mut source| source.for_each_batch(None, 1 << 20, &mut |_| Ok(())));
            read.expect_err("refused").to_string()
        };
        write_fileset(&prefix, 6, &rows);
        let bed = std::fs::read(member("bed")).expect("read bed");
        let bim = std::fs::read_to_string(member("bim")).expect("read bim");
        for (extension, bytes, expected) in [
            ("bed", bed[..bed.len() - 1].to_vec(), "truncated"),
            ("bed", [&bed[..], &[0]].concat(), "truncated, or of another"),
            ("bed", [&[0x6c, 0x1b, 0x00][..], &bed[3..]].concat(), "each person's calls together"),
            ("bed", b"GENO".to_vec(), "not a PLINK 1 .bed"),
            ("bed", Vec::new(), "cohort.bed"),
            ("bim", bim.replacen("\t5\t", "\tfive\t", 1).into_bytes(), "line 1: 'five' is not a position"),
            ("bim", format!("{bim}X\tid\t0\n").into_bytes(), "line 901: it has fewer than the six columns"),
            ("fam", b"f0 p0 0 0 1 -9\nf1\n".to_vec(), "line 2"),
            ("fam", Vec::new(), "lists no people"),
        ] {
            write_fileset(&prefix, 6, &rows);
            std::fs::write(member(extension), bytes).expect("write");
            let refused = refusal(std::slice::from_ref(&prefix));
            assert!(refused.contains(expected), "{expected}: {refused}");
        }
        write_fileset(&prefix, 6, &rows);
        let other = dir.path().join("other");
        write_fileset(&other, 7, &cohort(7));
        assert!(refusal(&[prefix, other]).contains("does not list the people"));
        assert!(refusal(&[]).contains("No PLINK fileset"));
    }
}
