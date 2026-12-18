//! PLINK 1 filesets (`.bed`, `.bim`, `.fam`) as one [`CallSource`].
//!
//! The `.bim` files are read once a pass, and the rows at wanted positions sorted when the files
//! do not keep them in genome order, so one cohort may be split over filesets in any way and its
//! rows lie anywhere in them. Then each batch reads its own rows: from a local `.bed` with
//! positional reads on the pool, from a remote one with a request for each stretch of them.

use super::fetched::Fetched;
use super::rows::{Keep, Row, Rows, Table, agree, failed, for_each_text, next_batch};
use super::{Build, CallSource, Calls, Chrom, Locus, Positions, Sample, SiteBatch, Unit};
use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use crate::reader::object::one_read;
use rayon::prelude::*;
use memmap2::Mmap;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The first bytes of a `.bed` that keeps a variant's calls together.
pub(super) const MAGIC: [u8; 3] = [0x6c, 0x1b, 0x01];
/// Bytes of rows one task fills.
const TASK_LEN: usize = 1 << 20;

/// One cohort in one or more PLINK 1 filesets.
pub struct BedCalls {
    samples: Vec<Sample>,
    filesets: Vec<Fileset>,
    /// Bytes a row takes.
    stride: usize,
    /// As in [`CallSource::highest`].
    highest: Vec<(Chrom, u32)>,
}

struct Fileset {
    bim: PathBuf,
    bed: Fetched,
}

impl BedCalls {
    /// Opens the filesets at `prefixes`, local or remote, each given without an extension or by
    /// its `.bed`. Every `.fam` must list the same people in the same order.
    pub fn open(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let mut samples = None;
        let mut filesets = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            let member = |extension: &str| {
                let text = prefix.to_string_lossy();
                PathBuf::from(format!("{}.{extension}", text.strip_suffix(".bed").unwrap_or(&text)))
            };
            let fam = member("fam");
            let people = read_fam(&fam)?;
            agree(&mut samples, fam, people)?;
            let bed = Fetched::open(&member("bed"))?;
            let mut magic = [0u8; MAGIC.len()];
            bed.read_at(0, &mut magic).map_err(|err| failed(bed.object.path(), err))?;
            if magic != MAGIC {
                return Err(failed(
                    bed.object.path(),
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
            highest: Vec::new(),
        })
    }

    /// Bytes a row takes.
    pub(super) fn stride(&self) -> usize {
        self.stride
    }

    /// The file that lists the rows of `fileset`.
    pub(super) fn table(&self, fileset: u32) -> &Path {
        &self.filesets[fileset as usize].bim
    }

    /// The `.bed` of one local fileset, mapped.
    pub(super) fn map(&self) -> Result<Option<Mmap>, PipelineError> {
        let [Fileset { bed, .. }] = &self.filesets[..] else {
            return Ok(None);
        };
        bed.object.map().map_err(|err| failed(bed.object.path(), err))
    }

    /// The rows to `keep` of every fileset, in the order of the files, whose `.bed` must hold a row for
    /// every line of its `.bim` and nothing more.
    pub(super) fn rows(&self, keep: Keep<'_>) -> Result<Rows, PipelineError> {
        let mut found = Rows::default();
        for (number, fileset) in self.filesets.iter().enumerate() {
            let (variants, _) = found.read(&fileset.bim, Table::Bim, number as u32, keep)?;
            let expected = MAGIC.len() as u64 + u64::from(variants) * self.stride as u64;
            if fileset.bed.len != expected {
                let message = format!(
                    "it holds {} bytes, not the {expected} of {variants} variants and {} people: it is truncated, or of another .bim or .fam",
                    fileset.bed.len,
                    self.samples.len()
                );
                return Err(failed(fileset.bed.object.path(), message));
            }
        }
        Ok(found)
    }

    /// Where `row` starts in its `.bed`.
    fn offset(&self, row: &Row) -> u64 {
        MAGIC.len() as u64 + u64::from(row.record) * self.stride as u64
    }

    /// Reads the calls of `rows` into `calls`, row after row. Those in remote files are fetched
    /// first, all at once.
    pub(super) fn read(&self, rows: &[Row], calls: &mut [u8]) -> Result<(), PipelineError> {
        let stride = self.stride;
        for (number, fileset) in self.filesets.iter().enumerate() {
            if fileset.bed.object.is_remote() {
                let of_file = rows.iter().filter(|row| row.fileset as usize == number);
                fileset
                    .bed
                    .hold(of_file.map(|row| self.offset(row)..self.offset(row) + stride as u64).collect())?;
            }
        }
        let per_task = (TASK_LEN / stride).max(1);
        rows.par_chunks(per_task)
            .zip(calls.par_chunks_mut(per_task * stride))
            .try_for_each_init(Vec::new, |span, (rows, calls)| self.read_task(rows, calls, span))?;
        for calls in calls.chunks_exact_mut(stride) {
            clear_padding(calls, self.samples.len());
        }
        Ok(())
    }

    /// Reads `rows`, those of a local file that lie near one another with one read.
    fn read_task(&self, mut rows: &[Row], mut calls: &mut [u8], span: &mut Vec<u8>) -> Result<(), PipelineError> {
        let stride = self.stride;
        while let Some(first) = rows.first() {
            let bed = &self.filesets[first.fileset as usize].bed;
            let taken = if bed.object.is_remote() {
                1
            } else {
                let of_bed = rows.iter().take_while(|row| row.fileset == first.fileset);
                one_read(of_bed.map(|row| self.offset(row)..self.offset(row) + stride as u64))
            };
            let (run, after) = rows.split_at(taken);
            let (mine, tail) = std::mem::take(&mut calls).split_at_mut(taken * stride);
            (rows, calls) = (after, tail);
            let start = self.offset(first);
            let place = |row: &Row| (self.offset(row) - start) as usize;
            let len = place(&run[taken - 1]) + stride;
            let unread = |err: PipelineError| failed(bed.object.path(), err);
            if len == mine.len() {
                bed.read_at(start, mine).map_err(unread)?;
                continue;
            }
            span.resize(len, 0);
            bed.read_at(start, span).map_err(unread)?;
            for (row, calls) in run.iter().zip(mine.chunks_exact_mut(stride)) {
                calls.copy_from_slice(&span[place(row)..][..stride]);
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

    fn unit(&self) -> Unit {
        Unit::Decimal(0)
    }

    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
        Ok(self.rows(Keep::Loci)?.loci)
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut found = self.rows(wanted.into())?;
        found.sort();
        self.highest.clone_from(&found.chroms);
        let mut calls = Vec::new();
        let mut rest = &found.rows[..];
        while !rest.is_empty() {
            let (len, _) = next_batch(rest, budget, |_| false, |_, _| self.stride);
            let (rows, tail) = rest.split_at(len);
            rest = tail;
            calls.resize(len * self.stride, 0);
            self.read(rows, &mut calls)?;
            let calls = Calls::Hard {
                bytes: Cow::Borrowed(&calls[..]),
                stride: self.stride,
            };
            visit(found.batch(rows, false, calls))?;
        }
        Ok(())
    }

    fn highest(&self) -> &[(Chrom, u32)] {
        &self.highest
    }
}

/// Zeroes what follows the last of `people` in a row of 2-bit codes: a file may write any bits
/// there.
pub(super) fn clear_padding(row: &mut [u8], people: usize) {
    if let (Some(last), used @ 1..) = (row.last_mut(), people % 4) {
        *last &= (1u8 << (2 * used)) - 1;
    }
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
                let last = rows.chunk_by(|a, b| a.0 == b.0).map(|rows| &rows[rows.len() - 1]);
                assert!(source.highest().iter().cloned().eq(last.map(|row| (Chrom::parse(&row.0), row.1))));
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

    /// The filesets of one cohort may differ in whose sex they state, but not in the sex, and a
    /// `.bim` may end with a blank line.
    #[test]
    fn filesets_fill_in_each_others_sexes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rows = cohort(3);
        let prefixes = ["first", "second"].map(|name| dir.path().join(name));
        write_fileset(&prefixes[0], 3, &rows[..600]);
        write_fileset(&prefixes[1], 3, &rows[600..]);
        let bim = prefixes[1].with_extension("bim");
        let text = std::fs::read_to_string(&bim).expect("read bim");
        std::fs::write(&bim, text + "\n").expect("write bim");
        // The first .fam gives the sexes 0, 1 and 2.
        for (sexes, expected) in [([2, 0, 0], Some([2, 1, 2])), ([0, 2, 2], None)] {
            let fam: String = (0..3).map(|person| format!("f{person} p{person} 0 0 {} -9\n", sexes[person])).collect();
            std::fs::write(prefixes[1].with_extension("fam"), fam).expect("write fam");
            match (BedCalls::open(&prefixes), expected) {
                (Ok(mut source), Some(expected)) => {
                    assert!(source.samples().iter().map(|person| person.sex).eq(expected));
                    assert!(read_rows(&mut source, None, 1 << 20) == rows);
                }
                (Err(refused), None) => assert!(refused.to_string().contains("another sex"), "{refused}"),
                (read, _) => panic!("{sexes:?}: {:?}", read.map(|source| source.samples)),
            }
        }
    }

    /// A remote fileset gives the rows a local one does, in whatever order its files keep them,
    /// and is asked for its `.bim` again and one range for each stretch of wanted rows.
    #[test]
    fn a_remote_fileset_is_asked_only_for_wanted_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let all = cohort(4_000);
        let mut backwards: Vec<Vec<Told>> = all.chunk_by(|a, b| (&a.0, a.1) == (&b.0, b.1)).map(<[Told]>::to_vec).collect();
        backwards.reverse();
        let wanted: Positions = [10, 310, 311, 610, 890].map(|row: usize| (Chrom::parse(&all[row].0), all[row].1)).into_iter().collect();
        for (name, rows) in [("forwards", all.clone()), ("backwards", backwards.concat())] {
            let prefix = dir.path().join(name);
            write_fileset(&prefix, 4_000, &rows);
            let served = [("/cohort.fam", "fam"), ("/cohort.bim", "bim"), ("/cohort.bed", "bed")]
                .map(|(path, extension)| (path, std::fs::read(prefix.with_extension(extension)).expect("read")));
            let (address, requests) = serve(served.to_vec(), true);
            let mut remote = BedCalls::open(&[PathBuf::from(format!("{address}/cohort"))]).expect("open");
            let mut local = BedCalls::open(&[prefix]).expect("open");
            assert_eq!(remote.samples(), local.samples());
            let kept = read_rows(&mut local, Some(&wanted), 1 << 20);
            assert!(kept.len() >= 5);
            requests.lock().expect("log").clear();
            // A batch for each of the three chromosomes.
            assert!(read_rows(&mut remote, Some(&wanted), 1 << 20) == kept, "{name}");
            let log = requests.lock().expect("log").clone();
            let bed = log.iter().filter(|(path, _)| path.ends_with(".bed")).count();
            assert!(bed <= 4 && log.len() == bed + 1, "{name}: {log:?}");
            assert!(read_rows(&mut remote, None, 100_000) == all, "{name}");
        }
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
