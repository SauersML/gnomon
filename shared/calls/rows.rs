//! The variants of filesets, from their `.bim` or `.pvar` files.

use super::{Alleles, Calls, Chrom, Locus, Positions, Sample, SiteBatch};
use crate::adapt_plink2::{PvarFields, PvarLayout, PvarLine, alt_alleles, row_alleles};
use crate::filters::{self, FailedFilters};
use crate::pipeline_error::PipelineError;
use crate::reader::BLOCKS_PER_WORKER;
use crate::reader::object::Object;
use crate::reader::records::{Layout, complete_records, parts};
use crate::reader::stream::{Bytes, InflatedStream};
use rayon::prelude::*;
use std::borrow::Cow;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn failed(path: &Path, message: impl Display) -> PipelineError {
    PipelineError::Io(format!("'{}': {message}", path.display()))
}

/// `err`, of a reader that does not know the file's name, with it.
pub(super) fn of_file(path: &Path, err: PipelineError) -> PipelineError {
    failed(path, message(err))
}

fn message(err: PipelineError) -> String {
    match err {
        PipelineError::Compute(message)
        | PipelineError::Io(message)
        | PipelineError::NotFound(message)
        | PipelineError::Producer(message) => message,
    }
}

/// Keeps the `people` the file at `path` lists, or checks that they are those `kept` from the
/// filesets before it, in their order. A file may leave out a sex that another states.
pub(super) fn agree(
    kept: &mut Option<(PathBuf, Vec<Sample>)>,
    path: PathBuf,
    people: Vec<Sample>,
) -> Result<(), PipelineError> {
    if people.is_empty() {
        return Err(failed(&path, "it lists no people"));
    }
    let Some((first, listed)) = kept else {
        *kept = Some((path, people));
        return Ok(());
    };
    if !listed.iter().map(|person| (&person.fid, &person.iid)).eq(people.iter().map(|person| (&person.fid, &person.iid))) {
        let message = format!("it does not list the people of '{}', in its order", first.display());
        return Err(failed(&path, message));
    }
    for (listed, person) in listed.iter_mut().zip(people) {
        if listed.sex == 0 {
            listed.sex = person.sex;
        } else if person.sex != 0 && person.sex != listed.sex {
            let message = format!("it gives '{}' another sex than a fileset before it does", person.iid);
            return Err(failed(&path, message));
        }
    }
    Ok(())
}

/// A wanted row, by where it lies in the genome and in the files.
#[derive(Clone, Copy)]
pub(super) struct Row {
    /// Its chromosome's place among those the files name.
    pub(super) chrom: u32,
    pub(super) pos: u32,
    pub(super) fileset: u32,
    /// Its record in the fileset, from 0, and which of the record's ALTs it is, from 1.
    pub(super) record: u32,
    pub(super) alt: u16,
    /// Whether its record failed a filter.
    pub(super) failed: bool,
    /// Whether its chromosome's name is one of the pseudoautosomal part of X alone.
    pub(super) pseudoautosomal: bool,
    /// Where its alleles start in the text that holds all rows', and the length of each.
    alleles: usize,
    lengths: (u32, u32),
}

/// The wanted rows of a pass, all held at once: some 40 bytes each and their alleles, which for
/// 100 million rows is over 4 GB.
#[derive(Default)]
pub(super) struct Rows {
    /// Each chromosome the files name, with the highest position there.
    pub(super) chroms: Vec<(Chrom, u32)>,
    pub(super) rows: Vec<Row>,
    alleles: String,
    /// The filters that their records failed.
    pub(super) failed_filters: FailedFilters,
    /// The loci of a pass that keeps [`Keep::Loci`].
    pub(super) loci: Vec<Locus>,
}

/// What a pass over a table keeps of its rows.
#[derive(Clone, Copy)]
pub(super) enum Keep<'w> {
    All,
    /// Those at these positions.
    At(&'w Positions),
    /// Where each one that has a second allele lies, and nothing else.
    Loci,
}

impl<'w> From<Option<&'w Positions>> for Keep<'w> {
    fn from(wanted: Option<&'w Positions>) -> Self {
        wanted.map_or(Self::All, Self::At)
    }
}

/// Adds `positions` on `chrom` to the runs of `loci`.
pub(super) fn extend(loci: &mut Vec<Locus>, chrom: &Chrom, positions: &[u32]) {
    match loci.last_mut() {
        Some((last, held)) if last == chrom => held.extend_from_slice(positions),
        _ => loci.push((chrom.clone(), positions.to_vec())),
    }
}

/// The two files that list a fileset's variants.
#[derive(Clone, Copy)]
pub(super) enum Table {
    Bim,
    /// With its columns, and whether a data line has been seen, which settles them.
    Pvar(PvarLayout, bool),
}

/// A line that is a variant record.
struct Listed<'l> {
    chrom: &'l str,
    /// `None` for a negative position in a `.bim`: PLINK passes over such a row.
    pos: Option<u32>,
    first: &'l str,
    /// The second allele, or every ALT of a `.pvar` record, separated by commas.
    second: &'l str,
    /// The filters that the record failed.
    failed: &'l str,
}

impl Table {
    pub(super) fn pvar() -> Self {
        Self::Pvar(PvarLayout::default(), false)
    }

    /// Reads the header of a `.pvar` in `text`, the next whole lines of the file.
    fn prepare(&mut self, text: &[u8]) -> Result<(), PipelineError> {
        let Self::Pvar(layout, settled) = self else {
            return Ok(());
        };
        let mut lines = text.split_inclusive(|&byte| byte == b'\n');
        while !*settled && let Some(line) = lines.next() {
            *settled = matches!(layout.read(line)?, PvarLine::Data(..));
        }
        Ok(())
    }

    /// The record on `line`, or `None` for a blank line or a header or comment of a `.pvar`.
    fn read<'l>(&self, line: &'l [u8]) -> Result<Option<Listed<'l>>, String> {
        if line.trim_ascii().is_empty() {
            return Ok(None);
        }
        let (chrom, pos, first, second, failed) = match self {
            Self::Bim => {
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
                let mut allele = || next().map(|allele| if allele == "0" { "." } else { allele });
                (chrom, pos, allele()?, allele()?, "")
            }
            Self::Pvar(layout, _) => {
                let mut layout = *layout;
                let PvarLine::Data(text, columns, ascii) = layout.read(line).map_err(message)? else {
                    return Ok(None);
                };
                let fields = PvarFields::split(text, columns, ascii);
                let (Some(chrom), Some(pos), Some(first), Some(second)) =
                    (fields.chrom, fields.pos, fields.refa, fields.alt)
                else {
                    return Err("it lacks a column that the .pvar header names".to_string());
                };
                (chrom, pos, first, second, fields.filter.map_or("", filters::failed))
            }
        };
        let pos = match pos.parse::<u32>() {
            Ok(pos) => Some(pos),
            Err(_) if matches!(self, Self::Bim) && pos.parse::<i64>().is_ok_and(|pos| pos < 0) => None,
            Err(_) => return Err(format!("'{pos}' is not a position")),
        };
        Ok(Some(Listed {
            chrom,
            pos,
            first,
            second,
            failed,
        }))
    }
}

/// The chromosome and the position on a `.bim` line, or `None` for one that [`Table::read`] has to
/// judge: any that is not six columns of ASCII with one space or tab between them.
fn place(line: &[u8]) -> Option<(&[u8], u32)> {
    let mut fields = line.split(u8::is_ascii_whitespace);
    let mut next = || fields.next().filter(|field| !field.is_empty());
    let [chrom, _, _, pos, _, _] = [next()?, next()?, next()?, next()?, next()?, next()?];
    let pos = std::str::from_utf8(pos).ok()?.parse().ok()?;
    line.is_ascii().then_some((chrom, pos))
}

/// Whether `pos` is among the ascending `wanted`. `near` is where the search before it ended: rows
/// mostly ascend, so the next one's place is close by.
fn holds(wanted: &[u32], near: &mut usize, pos: u32) -> bool {
    if *near > 0 && wanted[*near - 1] >= pos {
        *near = 0;
    }
    let ahead = &wanted[*near..];
    let close = ahead.iter().take(8).position(|&held| held >= pos);
    *near += close.unwrap_or_else(|| ahead.partition_point(|&held| held < pos));
    wanted.get(*near) == Some(&pos)
}

/// What one part of a table holds.
#[derive(Default)]
struct Part {
    /// The chromosomes of its rows, by the number its rows give, with the highest position on each.
    chroms: Vec<(Chrom, u32)>,
    /// Its wanted rows, numbered from its first record, with their alleles in `alleles`.
    rows: Vec<Row>,
    alleles: String,
    failed_filters: FailedFilters,
    loci: Vec<Locus>,
    lines: usize,
    records: u32,
    /// The ALTs of each record of a `.pvar`.
    alts: Vec<u16>,
    /// The first line that cannot be read, with what is wrong with it.
    bad: Option<(usize, String)>,
}

impl Part {
    fn read(text: &[u8], table: Table, keep: Keep<'_>) -> Self {
        let mut part = Self::default();
        // Neighbouring rows are mostly of one chromosome, spelled one way.
        let mut label = String::new();
        let mut number = 0u32;
        let mut pseudoautosomal = false;
        let mut positions: &[u32] = &[];
        let mut near = 0;
        for line in text.split_inclusive(|&byte| byte == b'\n') {
            part.lines += 1;
            // Most rows of a whole genome have no weight, and end here.
            if let (Table::Bim, Keep::At(_), Some((_, highest))) = (table, keep, part.chroms.get_mut(number as usize))
                && let Some((chrom, pos)) = place(line)
                && chrom == label.as_bytes()
                && !holds(positions, &mut near, pos)
            {
                *highest = pos.max(*highest);
                part.records += 1;
                continue;
            }
            let listed = match table.read(line) {
                Ok(Some(listed)) => listed,
                Ok(None) => continue,
                Err(problem) => {
                    part.bad = Some((part.lines, problem));
                    break;
                }
            };
            let record = part.records;
            part.records += 1;
            let of_pvar = matches!(table, Table::Pvar(..));
            if of_pvar {
                match u16::try_from(alt_alleles(listed.second).count()) {
                    Ok(alts) => part.alts.push(alts),
                    Err(_) => {
                        part.bad = Some((part.lines, "it has more ALT alleles than a .pgen holds".to_string()));
                        break;
                    }
                }
            }
            let Some(pos) = listed.pos else {
                continue;
            };
            if part.chroms.is_empty() || listed.chrom != label {
                let named = Chrom::parse(listed.chrom);
                match keep {
                    Keep::At(wanted) => (positions, near) = (wanted.on(&named), 0),
                    Keep::Loci => extend(&mut part.loci, &Chrom::of_locus(listed.chrom), &[]),
                    Keep::All => {}
                }
                let held = part.chroms.iter().position(|(held, _)| *held == named);
                number = held.unwrap_or_else(|| {
                    part.chroms.push((named, pos));
                    part.chroms.len() - 1
                }) as u32;
                label.clear();
                label.push_str(listed.chrom);
                pseudoautosomal = Chrom::of_locus(&label) == Chrom::Number(25);
            }
            let highest = &mut part.chroms[number as usize].1;
            *highest = pos.max(*highest);
            match keep {
                Keep::At(_) if !holds(positions, &mut near, pos) => continue,
                Keep::Loci => {
                    let rows = part.alts.last().map_or(1, |&alts| usize::from(alts));
                    let (_, held) = part.loci.last_mut().expect("the row's chromosome has a run");
                    held.extend(std::iter::repeat_n(pos, rows));
                    continue;
                }
                Keep::All | Keep::At(_) => {}
            }
            part.failed_filters.add(listed.failed);
            let start = part.rows.len();
            if of_pvar {
                for (index, alt) in row_alleles(listed.second).enumerate() {
                    part.push(number, pos, record, index as u16 + 1, listed.first, alt);
                }
            } else {
                part.push(number, pos, record, 1, listed.first, listed.second);
            }
            for row in &mut part.rows[start..] {
                (row.failed, row.pseudoautosomal) = (!listed.failed.is_empty(), pseudoautosomal);
            }
        }
        part
    }

    fn push(&mut self, chrom: u32, pos: u32, record: u32, alt: u16, first: &str, second: &str) {
        self.rows.push(Row {
            chrom,
            pos,
            fileset: 0,
            record,
            alt,
            failed: false,
            pseudoautosomal: false,
            alleles: self.alleles.len(),
            lengths: (first.len() as u32, second.len() as u32),
        });
        self.alleles.push_str(first);
        self.alleles.push_str(second);
    }
}

impl Rows {
    /// Adds the wanted rows that the file at `path` lists for fileset number `fileset`. Gives how
    /// many records the file holds and, for a `.pvar`, how many ALTs each has.
    pub(super) fn read(
        &mut self,
        path: &Path,
        mut table: Table,
        fileset: u32,
        keep: Keep<'_>,
    ) -> Result<(u32, Vec<u16>), PipelineError> {
        let mut lines = 0usize;
        let mut records = 0u32;
        let mut alts = Vec::new();
        for_each_text(path, |text| {
            table.prepare(text).map_err(|err| of_file(path, err))?;
            let ranges = parts(Layout::Vcf, text, rayon::current_num_threads().max(1) * 4);
            let found: Vec<Part> = ranges
                .into_par_iter()
                .map(|range| Part::read(&text[range], table, keep))
                .collect();
            for part in found {
                if let Some((line, problem)) = part.bad {
                    return Err(failed(path, format!("line {}: {problem}", lines + line)));
                }
                for (chrom, positions) in &part.loci {
                    extend(&mut self.loci, chrom, positions);
                }
                let numbers: Vec<u32> = part.chroms.into_iter().map(|(chrom, highest)| self.number(chrom, highest)).collect();
                let start = self.alleles.len();
                self.alleles.push_str(&part.alleles);
                self.failed_filters.merge(&part.failed_filters);
                self.rows.extend(part.rows.into_iter().map(|row| Row {
                    chrom: numbers[row.chrom as usize],
                    fileset,
                    record: records + row.record,
                    alleles: start + row.alleles,
                    ..row
                }));
                alts.extend_from_slice(&part.alts);
                lines += part.lines;
                records = records
                    .checked_add(part.records)
                    .ok_or_else(|| failed(path, "it holds more variants than can be numbered"))?;
            }
            Ok(())
        })?;
        Ok((records, alts))
    }

    /// The number of `chrom`, which has a row at `highest` and none past it in what is added now.
    fn number(&mut self, chrom: Chrom, highest: u32) -> u32 {
        let held = self.chroms.iter().position(|(held, _)| *held == chrom);
        let number = held.unwrap_or_else(|| {
            self.chroms.push((chrom, highest));
            self.chroms.len() - 1
        });
        let held = &mut self.chroms[number].1;
        *held = highest.max(*held);
        number as u32
    }

    pub(super) fn chrom_of(&self, row: &Row) -> &Chrom {
        &self.chroms[row.chrom as usize].0
    }

    /// The first and the second allele of `row`.
    pub(super) fn alleles_of(&self, row: &Row) -> (&str, &str) {
        let (first, second) = (row.lengths.0 as usize, row.lengths.1 as usize);
        self.alleles[row.alleles..][..first + second].split_at(first)
    }

    /// Puts the chromosomes and the rows in genome order.
    pub(super) fn sort(&mut self) {
        let mut order: Vec<usize> = (0..self.chroms.len()).collect();
        order.sort_by(|&a, &b| self.chroms[a].cmp(&self.chroms[b]));
        let mut place = vec![0u32; order.len()];
        for (index, &chrom) in order.iter().enumerate() {
            place[chrom] = index as u32;
        }
        self.chroms = order.iter().map(|&chrom| self.chroms[chrom].clone()).collect();
        self.rows
            .par_iter_mut()
            .for_each(|row| row.chrom = place[row.chrom as usize]);
        let key = |row: &Row| (row.chrom, row.pos, row.fileset, row.record, row.alt);
        if !self.rows.is_sorted_by_key(key) {
            self.rows.par_sort_unstable_by_key(key);
        }
    }

    /// `rows`, a batch of these rows, with their `calls`.
    pub(super) fn batch<'c>(&self, rows: &[Row], declared: bool, calls: Calls<'c>) -> SiteBatch<'c> {
        let mut alleles = Alleles::default();
        let mut record = Vec::with_capacity(rows.len());
        let mut number = 0u32;
        for (index, row) in rows.iter().enumerate() {
            let (first, second) = self.alleles_of(row);
            alleles.push(first, second);
            if index > 0 && (rows[index - 1].fileset, rows[index - 1].record) != (row.fileset, row.record) {
                number += 1;
            }
            record.push(number);
        }
        SiteBatch {
            chrom: self.chrom_of(&rows[0]).clone(),
            pos: rows.iter().map(|row| row.pos).collect(),
            alleles,
            record,
            declared: vec![declared; rows.len()],
            calls,
        }
    }
}

/// The variants that the `.bim`, `.pvar` or VCF at `path` lists: a batch without calls for each chromosome.
pub(crate) fn listed_variants(path: &Path) -> Result<Vec<SiteBatch<'static>>, PipelineError> {
    let is_bim = path.extension().is_some_and(|end| end.eq_ignore_ascii_case("bim"));
    let mut rows = Rows::default();
    rows.read(path, if is_bim { Table::Bim } else { Table::pvar() }, 0, Keep::All)?;
    rows.sort();
    let of_chromosomes = rows.rows.chunk_by(|a, b| a.chrom == b.chrom);
    Ok(of_chromosomes.map(|listed| rows.batch(listed, !is_bim, Calls::Dosed { digits: Cow::Borrowed(&[]) })).collect())
}

/// How many of `rows`, which are not empty, make the next batch, and whether its calls are
/// dosages: as many whole positions of one chromosome as `budget` bytes hold, all with dosages or
/// all without, or one position that takes more. A row takes `len(row, dosages)` bytes.
pub(super) fn next_batch(
    rows: &[Row],
    budget: usize,
    dosed: impl Fn(&Row) -> bool,
    len: impl Fn(&Row, bool) -> usize,
) -> (usize, bool) {
    let (mut taken, mut held) = (0, 0usize);
    let mut dosages = false;
    for site in rows.chunk_by(|a, b| (a.chrom, a.pos) == (b.chrom, b.pos)) {
        let of_site = site.iter().any(&dosed);
        held = site.iter().fold(held, |held, row| held.saturating_add(len(row, of_site)));
        if taken > 0 && (held > budget || of_site != dosages || site[0].chrom != rows[0].chrom) {
            break;
        }
        dosages = of_site;
        taken += site.len();
    }
    (taken, dosages)
}

/// Gives `visit` the text of the file at `path`, compressed or not, in pieces of whole lines.
pub(super) fn for_each_text(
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass for some positions keeps the rows that a pass for all has there, in whatever order they
    /// come and however their lines are written, and refuses the lines that one refuses.
    #[test]
    fn a_pass_for_some_positions_keeps_what_a_pass_for_all_has_there() {
        let wanted: Positions = (0..40u8).map(|at| (Chrom::Number(1 + at % 2), 7 * u32::from(at) % 50)).collect();
        let mut text = String::new();
        for index in 0..600u32 {
            // Ascending, then anywhere, then descending.
            let pos = [index / 4, index * 37 % 50, (600 - index) / 4][index as usize / 200];
            let label = ["1", "chr1", "2", "3"][index as usize / 23 % 4];
            text += &match index % 9 {
                0 => format!("{label}  v{index}\t0 {pos} A\tG\n"),
                1 => format!("\t{label}\t\u{e9}{index}\t0\t{pos}\tA\tG\r\n"),
                2 => format!("{label}\tv{index}\t0\t-{}\tA\tG\n", pos + 1),
                3 => "\n".to_string(),
                _ => format!("{label}\tv{index}\t0\t{pos}\tA\t{}\n", ["0", "CT"][index as usize % 2]),
            };
        }
        let told = |part: &Part| -> Vec<(Chrom, u32, u32, String)> {
            let alleles = |row: &Row| part.alleles[row.alleles..][..(row.lengths.0 + row.lengths.1) as usize].to_string();
            part.rows.iter().map(|row| (part.chroms[row.chrom as usize].0.clone(), row.pos, row.record, alleles(row))).collect()
        };
        let all = Part::read(text.as_bytes(), Table::Bim, Keep::All);
        let some = Part::read(text.as_bytes(), Table::Bim, Keep::At(&wanted));
        assert_eq!((all.lines, all.records, &all.chroms), (some.lines, some.records, &some.chroms));
        let mut expected = told(&all);
        expected.retain(|(chrom, pos, ..)| wanted.on(chrom).contains(pos));
        assert!(expected.len() > 100 && expected.len() < all.rows.len());
        assert_eq!(told(&some), expected);

        for bad in [&b"1\tv\t0\t3\tA\n"[..], b"1\tv\t0\tx\tA\tG\n", b"1\t\xff\t0\t3\tA\tG\n"] {
            let text = [&b"1\tv\t0\t3\tA\tG\n"[..], bad].concat();
            let part = Part::read(&text, Table::Bim, Keep::At(&wanted));
            assert_eq!(part.bad.map(|(line, _)| line), Some(2), "{}", String::from_utf8_lossy(bad));
        }
    }

    /// A row's chromosome, position, record, ALT number and alleles.
    type PvarRow = (String, u32, u32, u16, String, String);

    /// The rows of the `.pvar` that holds `text`, and how many ALTs each of its records has.
    fn pvar_rows(text: &[u8]) -> Result<(Vec<PvarRow>, Vec<u16>), String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cohort.pvar");
        std::fs::write(&path, text).expect("write");
        let mut rows = Rows::default();
        let (records, alts) = rows.read(&path, Table::pvar(), 0, Keep::All).map_err(message)?;
        assert_eq!(records as usize, alts.len());
        let told = |row: &Row| {
            let (first, second) = rows.alleles_of(row);
            (rows.chrom_of(row).to_string(), row.pos, row.record, row.alt, first.to_string(), second.to_string())
        };
        Ok((rows.rows.iter().map(told).collect(), alts))
    }

    /// A `.pvar` record gives a row for each of its ALTs in their order, symbolic ones, spanning
    /// deletions and breakends as they are written, or one row named `.` when it has none.
    #[test]
    fn a_pvar_gives_a_row_for_each_alt() {
        let text = "##fileformat=PVARv1.0\n#CHROM\tPOS\tID\tREF\tALT\n\
                    chr22\t100\tsv\tT\t<INS:ME:ALU>\n22  200 . A G,*\r\n\n22\t300\tb\tG\tG]22:108]\n\
                    chrM\u{0b}400\tm\tA\t.\n\u{1f9ec}1\t5\te\tA\tG,.,T\nX\t7\tx\tA\tC";
        let row = |chrom: &str, pos, record, alt, first: &str, second: &str| {
            (chrom.to_string(), pos, record, alt, first.to_string(), second.to_string())
        };
        let (rows, alts) = pvar_rows(text.as_bytes()).expect("rows");
        let expected = [
            row("22", 100, 0, 1, "T", "<INS:ME:ALU>"),
            row("22", 200, 1, 1, "A", "G"),
            row("22", 200, 1, 2, "A", "*"),
            row("22", 300, 2, 1, "G", "G]22:108]"),
            row("MT", 400, 3, 1, "A", "."),
            row("\u{1f9ec}1", 5, 4, 1, "A", "G"),
            row("\u{1f9ec}1", 5, 4, 2, "A", "T"),
            row("X", 7, 5, 1, "A", "C"),
        ];
        assert_eq!(rows, expected);
        assert_eq!(alts, [1, 2, 1, 0, 2, 1]);
    }

    /// Without a header line the ALT stands before the REF, as in a `.bim`, so a file and its copy with
    /// a header that names those columns give the same rows.
    #[test]
    fn a_pvar_without_a_header_names_the_alt_first() {
        for (columns, lines) in [
            ("ID CM POS ALT REF", "1 rs1 0 100 A G\n1 rs2 0 200 . T\n"),
            ("ID POS ALT REF", "1 rs1 100 A G\n1 rs2 200 . T\n"),
        ] {
            let (rows, _) = pvar_rows(lines.as_bytes()).expect("rows");
            let alleles: Vec<(&str, &str)> = rows.iter().map(|row| (&row.4[..], &row.5[..])).collect();
            assert_eq!(alleles, [("G", "A"), ("T", ".")], "{columns}");
            let named = pvar_rows(format!("#CHROM {columns}\n{lines}").as_bytes()).expect("rows");
            assert_eq!(rows, named.0, "{columns}");
        }
    }

    /// A `.pvar` that cannot be read is refused with its name and, past the header, with the line.
    #[test]
    fn a_damaged_pvar_is_refused() {
        const HEADER: &str = "#CHROM\tPOS\tID\tREF\tALT\n1\t10\ta\tA\tG\n";
        for (text, expected) in [
            ([HEADER.as_bytes(), b"1\t20\tb\tA\n"].concat(), "line 3: it lacks a column"),
            ([HEADER.as_bytes(), b"1\tx\tb\tA\tG\n"].concat(), "line 3: 'x' is not a position"),
            ([HEADER.as_bytes(), b"1\t20\tb\t\xff\tG\n"].concat(), "line 3: Invalid UTF-8"),
            (b"#CHROM\tPOS\tID\tREF\n1\t10\ta\tA\n".to_vec(), "header missing ALT"),
            (b"1 10 rs1 A\n".to_vec(), "requires"),
            (b"1 rs1 0 10 G A\n1 rs2 0 20 C,T A\n".to_vec(), "line 2: .pvar lists several ALTs but has no header"),
        ] {
            let refused = pvar_rows(&text).expect_err("refused");
            assert!(refused.contains("cohort.pvar'") && refused.contains(expected), "{expected}: {refused}");
        }
    }
}
