//! The variants of filesets, from their `.bim` or `.pvar` files, in genome order.

use super::{Alleles, Calls, Chrom, Locus, Positions, Sample, SiteBatch};
use crate::adapt_plink2::{PvarFields, PvarLayout, PvarLine, alt_alleles, row_alleles};
use crate::filters::{self, FailedFilters};
use crate::pipeline_error::PipelineError;
use crate::reader::BLOCKS_PER_WORKER;
use crate::reader::object::Object;
use crate::reader::records::{Layout, complete_records, parts};
use crate::reader::stream::{Bytes, InflatedStream};
use rayon::prelude::*;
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
        PipelineError::Compute(message) | PipelineError::Io(message) | PipelineError::Producer(message) => message,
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
pub(super) struct Row {
    /// Its chromosome's place among those the files name, in genome order.
    chrom: u32,
    pub(super) pos: u32,
    pub(super) fileset: u32,
    /// Its record in the fileset, from 0, and which of the record's ALTs it is, from 1.
    pub(super) record: u32,
    pub(super) alt: u16,
    /// Whether its record failed a filter.
    pub(super) failed: bool,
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
        let ignored = matches!(self, Self::Bim) && pos.parse::<i64>().is_ok_and(|pos| pos < 0);
        let pos = match pos.parse::<u32>() {
            Ok(pos) => Some(pos),
            Err(_) if ignored => None,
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
        let mut positions: &[u32] = &[];
        for line in text.split_inclusive(|&byte| byte == b'\n') {
            part.lines += 1;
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
                if let Keep::At(wanted) = keep {
                    positions = wanted.on(&named);
                }
                let held = part.chroms.iter().position(|(held, _)| *held == named);
                number = held.unwrap_or_else(|| {
                    part.chroms.push((named, pos));
                    part.chroms.len() - 1
                }) as u32;
                label.clear();
                label.push_str(listed.chrom);
            }
            let highest = &mut part.chroms[number as usize].1;
            *highest = pos.max(*highest);
            match keep {
                Keep::At(_) if positions.binary_search(&pos).is_err() => continue,
                Keep::Loci => {
                    let rows = part.alts.last().map_or(1, |&alts| usize::from(alts));
                    let chrom = &part.chroms[number as usize].0;
                    match part.loci.last_mut() {
                        Some((last, held)) if last == chrom => held.extend(std::iter::repeat_n(pos, rows)),
                        _ => part.loci.push((chrom.clone(), vec![pos; rows])),
                    }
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
            if !listed.failed.is_empty() {
                part.rows[start..].iter_mut().for_each(|row| row.failed = true);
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
            let (first, second) = (row.lengths.0 as usize, row.lengths.1 as usize);
            let text = &self.alleles[row.alleles..row.alleles + first + second];
            alleles.push(&text[..first], &text[first..]);
            if index > 0 && (rows[index - 1].fileset, rows[index - 1].record) != (row.fileset, row.record) {
                number += 1;
            }
            record.push(number);
        }
        SiteBatch {
            chrom: self.chroms[rows[0].chrom as usize].0.clone(),
            pos: rows.iter().map(|row| row.pos).collect(),
            alleles,
            record,
            declared: vec![declared; rows.len()],
            calls,
        }
    }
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
