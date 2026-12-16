//! VCF and BCF files as one [`CallSource`] of hard calls.
//!
//! The first pass over a file that asks where its rows are also keeps where one record in each
//! 64 KiB of it lies. A later pass for some positions then reads only the stretches between the
//! kept records on either side of them, with or without an index beside the file.

use super::rows::{extend, failed};
use super::{Alleles, Build, CallSource, Calls, Chrom, Locus, Positions, Sample, SiteBatch, Unit};
use crate::bcf_genotypes::{Cursor, GenotypeSeries, Series};
use crate::pipeline_error::PipelineError;
use crate::reader::index::{Place, join};
use crate::reader::records::{Layout, bcf_record_len, for_each_line, parts, read_u32};
use crate::reader::{VariantFile, check_same_samples};
use memchr::memchr;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Display;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::simd::prelude::*;

/// Bytes of records from one kept place to the next.
const MARK_GAP: usize = 1 << 16;
/// The code of a missing call.
const MISSING: u8 = 1;
/// The code of a call by how many copies it counts.
const COPIES: [u8; 3] = [0, 2, 3];

/// One cohort in a VCF or BCF file, or in a directory of them, such as one for each chromosome.
pub struct VariantCalls {
    samples: Vec<Sample>,
    /// Each file, with where its records lie once a pass has kept that.
    files: Vec<(PathBuf, Option<Marks>)>,
}

/// Places of a file's records, ascending: that of its first record, and then of one after every
/// [`MARK_GAP`] bytes or so.
#[derive(Default)]
struct Marks {
    /// The chromosomes in the order of the file, one for each run of records.
    runs: Vec<Chrom>,
    /// Each record's run and position, and its place.
    marks: Vec<(usize, u32, Place)>,
}

impl Marks {
    /// The stretches of the file, which ends at `end`, that hold every record at `wanted`.
    fn stretches(&self, wanted: &Positions, end: Place) -> Vec<Range<Place>> {
        if self.marks.is_empty() {
            return Vec::new();
        }
        let mut stretches: Vec<Range<usize>> = Vec::new();
        for (run, chrom) in self.runs.iter().enumerate() {
            let mut next = self.marks.partition_point(|mark| mark.0 < run);
            for &position in wanted.on(chrom) {
                let key = |mark: usize| self.marks.get(mark).map(|mark| (mark.0, mark.1));
                while key(next).is_some_and(|mark| mark < (run, position)) {
                    next += 1;
                }
                // The records at the position may begin ahead of a mark at it.
                let start = next.saturating_sub(1);
                let mut stop = next;
                while key(stop).is_some_and(|mark| mark == (run, position)) {
                    stop += 1;
                }
                match stretches.last_mut() {
                    Some(last) if start <= last.end => last.end = last.end.max(stop),
                    _ => stretches.push(start..stop),
                }
            }
        }
        let place = |mark: usize| self.marks.get(mark).map_or(end, |mark| mark.2);
        join(stretches.into_iter().map(|stretch| place(stretch.start)..place(stretch.end)))
    }
}

/// What a pass reads of the records.
struct Pass<'p> {
    wanted: Option<&'p Positions>,
    /// Whether it reads the calls of the wanted rows, or only where all rows with an ALT lie.
    calls: bool,
    people: usize,
}

/// What one part of a batch of records holds.
#[derive(Default)]
struct Part {
    runs: Vec<Run>,
    /// Where the rows lie, in a pass without calls. What follows is empty there, but for the marks.
    loci: Vec<Locus>,
    /// Each row's position.
    pos: Vec<u32>,
    alleles: Alleles,
    /// Whether each row is the first of its record.
    leads: Vec<bool>,
    codes: Vec<u8>,
    /// Records to keep the places of: where in the part each starts, and its run and position.
    marks: Vec<(usize, usize, u32)>,
}

/// Records of one chromosome that follow one another.
struct Run {
    chrom: Chrom,
    first: u32,
    last: u32,
    /// The rows kept of them.
    rows: usize,
}

/// What reads the records of one part, one after the other.
struct PartReader<'p> {
    pass: &'p Pass<'p>,
    part: Part,
    /// The chromosome of the last record as the file spells it, and the positions wanted on it.
    label: String,
    positions: &'p [u32],
    /// Whether some people have one copy of that chromosome.
    haploid: bool,
    next_mark: usize,
}

/// What the rows of one record are of.
#[derive(Clone, Copy)]
struct Shape {
    /// The record's ALTs. A record without any has a row all the same.
    alts: usize,
    people: usize,
    /// Whether it is on X, Y or MT.
    haploid: bool,
}

impl Shape {
    /// Bytes a row takes.
    fn stride(self) -> usize {
        self.people.div_ceil(4)
    }

    /// The largest allele number a GT may name. Where no ALT is listed, 1 stands for one that is not
    /// named.
    fn most(self) -> usize {
        self.alts.max(1)
    }

    /// Checks that a record without a GT may give calls by its dosages.
    fn check_dosages(self) -> Result<(), String> {
        if self.haploid {
            return Err("it has dosages without GT, and they do not say whether a person has one copy or two; add GT to the file".to_string());
        }
        Ok(())
    }
}

impl<'p> PartReader<'p> {
    fn read(layout: Layout<'_>, text: &[u8], pass: &'p Pass<'p>) -> Result<Part, String> {
        let mut reader = Self {
            pass,
            part: Part::default(),
            label: String::new(),
            positions: &[],
            haploid: false,
            next_mark: 0,
        };
        let mut start = 0usize;
        match layout {
            Layout::Vcf => {
                let mut result = Ok(());
                for_each_line(text, |line, _| {
                    result = reader.line(line, start);
                    start += line.len();
                    result.is_ok()
                });
                result?;
            }
            Layout::Bcf(header) => {
                let contigs = header.string_maps().contigs();
                let key = |name| header.string_maps().strings().get_index_of(name);
                let keys = [key("GT"), key("DS"), key("GP")];
                while start < text.len() {
                    let end = start + bcf_record_len(text, start);
                    reader.record(&text[start..end], start, |number| contigs.get_index(number), keys)?;
                    start = end;
                }
            }
        }
        Ok(reader.part)
    }

    /// Notes a record at `pos` of `chrom`, `offset` bytes into the part. Gives whether it is wanted.
    fn meets(&mut self, chrom: &str, pos: u32, offset: usize) -> Result<bool, String> {
        if self.part.runs.is_empty() || chrom != self.label {
            let named = Chrom::parse(chrom);
            self.positions = self.pass.wanted.map_or(&[][..], |wanted| wanted.on(&named));
            self.haploid = matches!(named, Chrom::Number(23 | 24 | 26));
            if !self.pass.calls {
                extend(&mut self.part.loci, &Chrom::of_locus(chrom), &[]);
            }
            self.label.clear();
            self.label.push_str(chrom);
            if self.part.runs.last().is_none_or(|run| run.chrom != named) {
                self.part.runs.push(Run {
                    chrom: named,
                    first: pos,
                    last: pos,
                    rows: 0,
                });
            }
        }
        let run = self.part.runs.last_mut().expect("the record's chromosome has a run");
        if pos < run.last {
            return Err(out_of_order(&run.chrom, run.last, pos));
        }
        run.last = pos;
        if !self.pass.calls && offset >= self.next_mark {
            self.part.marks.push((offset, self.part.runs.len() - 1, pos));
            self.next_mark = offset + MARK_GAP;
        }
        Ok(self.pass.wanted.is_none() || self.positions.binary_search(&pos).is_ok())
    }

    /// Adds the rows of a record, one for each of `alts` or, for a record without any, one whose
    /// second allele is `.`. Gives their codes, all 0, to be filled in.
    fn add<'a>(&mut self, pos: u32, first: &str, alts: impl Iterator<Item = &'a str> + Clone) -> &mut [u8] {
        let part = &mut self.part;
        let none = alts.clone().next().is_none().then_some(".");
        let start = part.pos.len();
        for alt in alts.chain(none) {
            part.leads.push(part.pos.len() == start);
            part.pos.push(pos);
            part.alleles.push(first, alt);
        }
        let rows = part.pos.len() - start;
        part.runs.last_mut().expect("the record's chromosome has a run").rows += rows;
        let filled = part.codes.len();
        part.codes.resize(filled + rows * self.pass.people.div_ceil(4), 0);
        &mut part.codes[filled..]
    }

    /// Adds the positions of a record's `alts` rows.
    fn add_loci(&mut self, pos: u32, alts: usize) {
        let (_, held) = self.part.loci.last_mut().expect("the record's chromosome has a run");
        held.extend(std::iter::repeat_n(pos, alts));
    }

    /// Reads the VCF record on `line`, `offset` bytes into the part.
    fn line(&mut self, line: &[u8], offset: usize) -> Result<(), String> {
        let line = line.strip_suffix(b"\n").unwrap_or(line);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            return Ok(());
        }
        let mut rest = Some(line);
        let mut field = || {
            let text = rest?;
            let end = memchr(b'\t', text);
            rest = end.map(|end| &text[end + 1..]);
            Some(&text[..end.unwrap_or(text.len())])
        };
        let (Some(chrom), Some(pos), Some(_), Some(first), Some(alts)) = (field(), field(), field(), field(), field())
        else {
            let start = String::from_utf8_lossy(&line[..line.len().min(40)]);
            return Err(format!("a line is not a record: it starts with '{start}'"));
        };
        let (chrom, pos) = (text(chrom)?, text(pos)?);
        let position: u32 = pos.parse().map_err(|_| format!("'{pos}' on {chrom} is not a position"))?;
        if !self.meets(chrom, position, offset)? {
            return Ok(());
        }
        let alts = text(alts)?;
        // Every ALT keeps its number, which the calls name it by.
        let alts = alts.split(',').filter(|_| !matches!(alts, "" | "."));
        let shape = self.shape(alts.clone().count());
        if !self.pass.calls {
            self.add_loci(position, alts.filter(|alt| *alt != ".").count());
            return Ok(());
        }
        let (Some(_), Some(_), Some(_), Some(format)) = (field(), field(), field(), field()) else {
            return Err(format!("{chrom}:{pos} has no FORMAT column"));
        };
        let codes = self.add(position, text(first)?, alts);
        vcf_calls(format, rest.unwrap_or_default(), shape, codes).map_err(|problem| format!("{chrom}:{pos}: {problem}"))
    }

    /// Reads the BCF `record`, `offset` bytes into the part. `contig` names the chromosomes by
    /// number, and `keys` are the numbers of the FORMAT keys GT, DS and GP.
    fn record<'h>(
        &mut self,
        record: &[u8],
        offset: usize,
        contig: impl Fn(usize) -> Option<&'h str>,
        keys: [Option<usize>; 3],
    ) -> Result<(), String> {
        let site_len = read_u32(record, 0).expect("a complete record has a site length");
        let (site, calls) = record[8..].split_at(site_len);
        let mut site = Cursor::new(site);
        // CHROM and POS, the length on the reference and QUAL, then the counts of what follows.
        let fixed = site.take(24).map_err(|err| err.to_string())?;
        let int = |at: usize| i32::from_le_bytes([fixed[at], fixed[at + 1], fixed[at + 2], fixed[at + 3]]);
        let chrom = usize::try_from(int(0))
            .ok()
            .and_then(contig)
            .ok_or_else(|| format!("a record is on contig number {}, which the header does not list", int(0)))?;
        let pos = u32::try_from(i64::from(int(4)) + 1)
            .map_err(|_| format!("a record on {chrom} is at position {}", i64::from(int(4)) + 1))?;
        if !self.meets(chrom, pos, offset)? {
            return Ok(());
        }
        let alleles = usize::from(u16::from_le_bytes([fixed[18], fixed[19]]));
        if !self.pass.calls {
            self.add_loci(pos, alleles.saturating_sub(1));
            return Ok(());
        }
        let at_site = |problem: &dyn Display| format!("{chrom}:{pos}: {problem}");
        let mut names = Vec::with_capacity(alleles + 1);
        // The ID, then the REF and the ALTs.
        for _ in 0..=alleles {
            names.push(site.string().map_err(|err| at_site(&err))?);
        }
        let [_, first, alts @ ..] = &names[..] else {
            return Err(at_site(&"it has no REF"));
        };
        let people = self.pass.people;
        let listed = u32::from_le_bytes([fixed[20], fixed[21], fixed[22], 0]) as usize;
        if listed != people {
            return Err(at_site(&format!("it has the calls of {listed} people, not of {people}")));
        }
        let shape = self.shape(alts.len());
        let codes = self.add(pos, first, alts.iter().copied());
        bcf_calls(calls, usize::from(fixed[23]), keys, shape, codes).map_err(|err| at_site(&err))
    }

    /// The shape of the last record met, which has `alts` ALTs.
    fn shape(&self, alts: usize) -> Shape {
        Shape {
            alts,
            people: self.pass.people,
            haploid: self.haploid,
        }
    }
}

fn text(field: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(field).map_err(|_| format!("'{}' is not text", String::from_utf8_lossy(field)))
}

fn out_of_order(chrom: &Chrom, last: u32, pos: u32) -> String {
    format!("{chrom}:{pos} comes after {chrom}:{last}; sort the file by position first, as bcftools sort does")
}

/// Checks that the records of each chromosome ascend from part to part and from file to file.
#[derive(Default)]
struct Order {
    now: Option<Chrom>,
    last: HashMap<Chrom, u32>,
}

impl Order {
    fn follow(&mut self, run: &Run) -> Result<(), String> {
        // One position's records come together, so a chromosome taken up again starts past them.
        let again = self.now.as_ref() != Some(&run.chrom);
        if let Some(&last) = self.last.get(&run.chrom)
            && (run.first < last || (again && run.first == last))
        {
            return Err(out_of_order(&run.chrom, last, run.first));
        }
        self.last.insert(run.chrom.clone(), run.last);
        self.now = Some(run.chrom.clone());
        Ok(())
    }
}

/// Fills in the codes of a VCF record's rows from its FORMAT and the `columns` of its samples. A
/// call is read from the GT where the record has one. Elsewhere it is the one that PLINK 2 makes
/// of the DS or, without that, of the GP.
fn vcf_calls(format: &[u8], columns: &[u8], shape: Shape, codes: &mut [u8]) -> Result<(), String> {
    let (people, stride) = (shape.people, shape.stride());
    let key = |name: &[u8]| format.split(|&byte| byte == b':').position(|key| key == name);
    let mut values = Vec::new();
    let read = if format == b"." {
        no_calls(shape, codes);
        return Ok(());
    } else if let Some(gt) = key(b"GT") {
        let mut read = 0;
        for (row, alt) in codes.chunks_exact_mut(stride).zip(1..) {
            read = gt_calls(columns, gt, alt, shape, row)?;
        }
        read
    } else if let Some((place, dosage)) = key(b"DS")
        .map(|place| (place, Dosage::Copies))
        .or_else(|| key(b"GP").map(|place| (place, Dosage::Probabilities)))
    {
        shape.check_dosages()?;
        for_each_column(columns, people, |person, column| {
            values.clear();
            let field = column.split(|&byte| byte == b':').nth(place).unwrap_or(b".");
            for value in text(field)?.split(',') {
                values.push(match value {
                    "" | "." => None,
                    value => Some(value.parse().map_err(|_| format!("'{value}' is not a dosage"))?),
                });
            }
            dosage.write(&values, shape, person, codes)
        })?
    } else {
        return Err("it has none of the FORMAT fields GT, DS and GP".to_string());
    };
    if read != people {
        return Err(format!("it has the calls of {read} people, not of {people}"));
    }
    Ok(())
}

/// Gives `visit` the column of each person. Gives how many there are, or one more than `people`
/// where more follow theirs.
fn for_each_column(
    columns: &[u8],
    people: usize,
    mut visit: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<usize, String> {
    let mut rest = columns;
    for person in 0..people {
        if rest.is_empty() {
            return Ok(person);
        }
        let end = memchr(b'\t', rest).unwrap_or(rest.len());
        visit(person, &rest[..end])?;
        rest = rest.get(end + 1..).unwrap_or_default();
    }
    Ok(people + usize::from(!rest.is_empty()))
}

/// Writes each person's call of ALT number `alt`, from the GT that is field number `gt` of their
/// column. Gives how many columns there are, as [`for_each_column`] does.
fn gt_calls(columns: &[u8], gt: usize, alt: usize, shape: Shape, row: &mut [u8]) -> Result<usize, String> {
    let (people, most) = (shape.people, shape.most());
    let code = |column: &[u8]| {
        let field = column.split(|&byte| byte == b':').nth(gt).unwrap_or(b".");
        call(field, alt, most).map_err(|problem| format!("'{}' {problem}", String::from_utf8_lossy(field)))
    };
    if gt > 0 {
        return for_each_column(columns, people, |person, column| {
            set_code(row, person, code(column)?);
            Ok(())
        });
    }
    let mut rest = columns;
    let mut person = 0;
    while person < people && !rest.is_empty() {
        if person % 4 == 0
            && person + 16 <= people
            && let Some((columns, after)) = rest.split_first_chunk()
            && let Some(codes) = sixteen_calls(columns, alt, most)
        {
            row[person / 4..][..4].copy_from_slice(&codes);
            rest = after;
            person += 16;
            continue;
        }
        // Nearly every GT is two alleles of one digit, and nothing else is read of its column.
        let ends = matches!(rest.get(3), None | Some(b'\t' | b':'));
        let end = if let [a @ b'0'..=b'9', b'/' | b'|', b @ b'0'..=b'9', ..] = rest
            && ends
            && usize::from(a.max(b) - b'0') <= most
        {
            let copies = usize::from(usize::from(a - b'0') == alt) + usize::from(usize::from(b - b'0') == alt);
            set_code(row, person, COPIES[copies]);
            if rest.get(3) == Some(&b':') { memchr(b'\t', rest) } else { Some(3) }
        } else {
            let end = memchr(b'\t', rest);
            set_code(row, person, code(&rest[..end.unwrap_or(rest.len())])?);
            end
        };
        rest = end.and_then(|end| rest.get(end + 1..)).unwrap_or_default();
        person += 1;
    }
    Ok(person + usize::from(!rest.is_empty()))
}

/// The codes for ALT number `alt` of sixteen people whose `columns` are each two alleles of one
/// character, none past number `most`, and a tab, or `None` when one of them is anything else.
fn sixteen_calls(columns: &[u8; 64], alt: usize, most: usize) -> Option<[u8; 4]> {
    const FIRST: [usize; 16] = every_fourth(0);
    const PHASE: [usize; 16] = every_fourth(1);
    const SECOND: [usize; 16] = every_fourth(2);
    const TAB: [usize; 16] = every_fourth(3);
    let columns = u8x64::from_array(*columns);
    let first = simd_swizzle!(columns, FIRST);
    let phase = simd_swizzle!(columns, PHASE);
    let second = simd_swizzle!(columns, SECOND);
    let tab = simd_swizzle!(columns, TAB);
    let is = |bytes: u8x16, byte: u8| bytes.simd_eq(u8x16::splat(byte));
    let last = u8x16::splat(b'0' + most.min(9) as u8);
    let digit = |bytes: u8x16| bytes.simd_ge(u8x16::splat(b'0')) & bytes.simd_le(last);
    let missing = is(first, b'.') | is(second, b'.');
    let alleles = (digit(first) | is(first, b'.')) & (digit(second) | is(second, b'.'));
    if !(alleles & (is(phase, b'/') | is(phase, b'|')) & is(tab, b'\t')).all() {
        return None;
    }
    // No digit names an ALT past the ninth.
    let alt = if alt < 10 { b'0' + alt as u8 } else { 0 };
    let (first, second) = (is(first, alt), is(second, alt));
    // One copy is code 2, two are code 3 and a missing call is code 1.
    let high = (first | second) & !missing;
    let low = (first & second) | missing;
    Some((spread(high.to_bitmask()) << 1 | spread(low.to_bitmask())).to_le_bytes())
}

const fn every_fourth(start: usize) -> [usize; 16] {
    let mut places = [start; 16];
    let mut place = 0;
    while place < 16 {
        places[place] += 4 * place;
        place += 1;
    }
    places
}

/// Sixteen `bits`, each moved from its place to twice that.
fn spread(bits: u64) -> u32 {
    let bits = bits as u32;
    let bits = (bits | bits << 8) & 0x00ff_00ff;
    let bits = (bits | bits << 4) & 0x0f0f_0f0f;
    let bits = (bits | bits << 2) & 0x3333_3333;
    (bits | bits << 1) & 0x5555_5555
}

/// Sets the code of `person` in a row where it is 0.
fn set_code(row: &mut [u8], person: usize, code: u8) {
    row[person / 4] |= code << (2 * (person % 4));
}

/// Why a GT that names an allele past the record's last is refused, as PLINK 2 refuses it.
const UNLISTED: &str = "names an allele that the record does not list";

/// The code of the GT `field` for ALT number `alt` in a record whose last allele is number `most`,
/// or what is wrong with it.
fn call(field: &[u8], alt: usize, most: usize) -> Result<u8, &'static str> {
    // A phase may stand ahead of the first allele as well.
    let alleles = field.strip_prefix(b"/").or(field.strip_prefix(b"|")).unwrap_or(field);
    if alleles.is_empty() {
        return Ok(MISSING);
    }
    let (mut count, mut copies, mut missing) = (0, 0, false);
    for allele in alleles.split(|byte| matches!(byte, b'/' | b'|')) {
        count += 1;
        if allele == b"." {
            missing = true;
        } else {
            let number = std::str::from_utf8(allele).ok().and_then(|digits| digits.parse::<usize>().ok());
            let number = number.ok_or("is not a genotype")?;
            if number > most {
                return Err(UNLISTED);
            }
            copies += usize::from(number == alt);
        }
    }
    Ok(code_of(count, copies, missing))
}

/// The code of a call of `count` alleles, `copies` of which are the row's ALT. A haploid call
/// counts two copies. One of more than two alleles is missing: a row cannot hold it.
fn code_of(count: usize, copies: usize, missing: bool) -> u8 {
    match count {
        _ if missing => MISSING,
        1 => COPIES[2 * copies],
        2 => COPIES[copies],
        _ => MISSING,
    }
}

/// Fills in the codes of a record that gives no calls.
fn no_calls(shape: Shape, codes: &mut [u8]) {
    for row in codes.chunks_exact_mut(shape.stride()) {
        (0..shape.people).for_each(|person| set_code(row, person, MISSING));
    }
}

/// Fills in the codes of a BCF record's rows from its block of `series` FORMAT series, as
/// [`vcf_calls`] fills in those of a VCF record.
fn bcf_calls(
    block: &[u8],
    series: usize,
    keys: [Option<usize>; 3],
    shape: Shape,
    codes: &mut [u8],
) -> Result<(), String> {
    let people = shape.people;
    if series == 0 {
        no_calls(shape, codes);
        return Ok(());
    }
    let [gt, ds, gp] = Series::find(block, series, people, keys).map_err(|err| err.to_string())?;
    if let Some(gt) = gt {
        let calls = GenotypeSeries::of(gt, people).map_err(|err| err.to_string())?;
        for (row, alt) in codes.chunks_exact_mut(shape.stride()).zip(1..) {
            series_calls(&calls, alt, shape, row)?;
        }
        return Ok(());
    }
    for (series, dosage) in [(ds, Dosage::Copies), (gp, Dosage::Probabilities)] {
        let Some(Series { kind, len, values }) = series else {
            continue;
        };
        shape.check_dosages()?;
        if kind != 5 {
            return Err(format!("its dosages have value type {kind}, not that of numbers"));
        }
        let mut read = Vec::with_capacity(len);
        for person in 0..people {
            read.clear();
            for value in values[4 * len * person..][..4 * len].as_chunks::<4>().0 {
                match u32::from_le_bytes(*value) {
                    0x7f80_0001 => read.push(None),
                    // The person has fewer values than the widest.
                    0x7f80_0002 => break,
                    bits => read.push(Some(f64::from(f32::from_bits(bits)))),
                }
            }
            dosage.write(&read, shape, person, codes)?;
        }
        return Ok(());
    }
    Err("it has none of the FORMAT fields GT, DS and GP".to_string())
}

/// Writes each person's call of ALT number `alt` from a GT series.
fn series_calls(series: &GenotypeSeries<'_>, alt: usize, shape: Shape, row: &mut [u8]) -> Result<(), String> {
    let most = shape.most();
    let mut next = 0;
    if let Some(codes) = series.diploid_int8_codes() {
        for (group, bytes) in codes.as_chunks::<8>().0.iter().enumerate() {
            match four_calls(u64::from_le_bytes(*bytes), alt, most) {
                Some(byte) => row[group] = byte,
                None => {
                    for person in 4 * group..4 * group + 4 {
                        set_code(row, person, series_call(series, person, alt, most)?);
                    }
                }
            }
            next = 4 * group + 4;
        }
    }
    for person in next..shape.people {
        set_code(row, person, series_call(series, person, alt, most)?);
    }
    Ok(())
}

fn series_call(series: &GenotypeSeries<'_>, person: usize, alt: usize, most: usize) -> Result<u8, String> {
    let (mut count, mut copies, mut missing) = (0, 0, false);
    for allele in series.alleles(person).into_iter().flatten() {
        count += 1;
        match allele.map_err(|err| err.to_string())? {
            Some(allele) if allele > most => {
                return Err(format!("the GT of person {number} {UNLISTED}", number = person + 1));
            }
            Some(allele) => copies += usize::from(allele == alt),
            None => missing = true,
        }
    }
    Ok(code_of(count, copies, missing || count == 0))
}

/// The codes of four people whose two alleles each are the bytes of `word`, when every one of the
/// eight names an allele, none past number `most`.
fn four_calls(word: u64, alt: usize, most: usize) -> Option<u8> {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    const LOW: u64 = !HIGH;
    // A byte is twice the allele's number and two, and one more when phased. Below two it names
    // none, and with its high bit set it is missing or not there.
    let named = word & !0x0101_0101_0101_0101;
    if word & HIGH != 0 || (named + LOW) & HIGH != HIGH {
        return None;
    }
    // What added to a byte sets its high bit when it is past that of the last allele.
    let past = u64::from_ne_bytes([0x7f - (2 * most.min(62) + 2) as u8; 8]);
    if (named + past) & HIGH != 0 {
        return None;
    }
    // No byte names an allele past 62.
    let Some(target) = u8::try_from(2 * alt + 2).ok().filter(|&target| target < 0x80) else {
        return Some(0);
    };
    let differ = named ^ u64::from_ne_bytes([target; 8]);
    let same = !(differ + LOW) & HIGH;
    let gather = |bits: u64| ((bits >> 7) & 1 | (bits >> 21) & 4 | (bits >> 35) & 16 | (bits >> 49) & 64) as u8;
    let people = 0x0080_0080_0080_0080;
    // One copy is code 2, and two are code 3.
    let (either, both) = ((same | same >> 8) & people, same & same >> 8 & people);
    Some(gather(either) << 1 | gather(both))
}

/// How a FORMAT field states dosages.
#[derive(Clone, Copy)]
enum Dosage {
    /// DS: the copies of each ALT.
    Copies,
    /// GP: the probability of each genotype.
    Probabilities,
}

impl Dosage {
    /// Writes a person's calls of every ALT from the values of their field.
    fn write(self, values: &[Option<f64>], shape: Shape, person: usize, codes: &mut [u8]) -> Result<(), String> {
        for (row, alt) in codes.chunks_exact_mut(shape.stride()).zip(1..) {
            let copies = if shape.alts == 0 { None } else { self.copies(values, shape.alts, alt)? };
            set_code(row, person, copies.map_or(MISSING, nearest_call));
        }
        Ok(())
    }

    /// The copies of ALT number `alt`, or `None` when the field is missing or a GP of zeros alone, which
    /// files made from Oxford's have for a person without data.
    fn copies(self, values: &[Option<f64>], alts: usize, alt: usize) -> Result<Option<f64>, String> {
        if matches!(values, [] | [None]) {
            return Ok(None);
        }
        let most = match self {
            Self::Copies => f64::MAX,
            Self::Probabilities => 1.0,
        };
        if let Some(value) = values.iter().flatten().find(|value| !(0.0..=most).contains(*value)) {
            return Err(format!("{value} is not a dosage"));
        }
        let wrong = || format!("a dosage field has {} values for {alts} ALTs", values.len());
        match self {
            Self::Copies if values.len() == alts => Ok(values[alt - 1]),
            Self::Copies => Err(wrong()),
            Self::Probabilities => {
                // Genotypes come by their second allele, and then by their first.
                let haploid = values.len() == alts + 1;
                if !haploid && values.len() != (alts + 1) * (alts + 2) / 2 {
                    return Err(wrong());
                }
                let genotypes = (0..=alts).flat_map(|b| (if haploid { b } else { 0 }..=b).map(move |a| (a, b)));
                let copies = |(a, b)| f64::from(u8::from(a == alt) + u8::from(b == alt));
                let total: Option<f64> = values.iter().copied().sum();
                let counted: Option<f64> = genotypes.zip(values).map(|(genotype, value)| value.map(|value| value * copies(genotype))).sum();
                Ok(counted.zip(total).filter(|(_, total)| *total > 0.0).map(|(counted, total)| counted / total))
            }
        }
    }
}

/// The code PLINK 2 gives a dosage by default: that of the whole number of copies within a tenth
/// of it, both in the 16,384ths it keeps, and otherwise a missing call.
fn nearest_call(copies: f64) -> u8 {
    const COPY: f64 = 16_384.0;
    let dosage = (copies * COPY).round();
    let whole = (dosage / COPY).round();
    if dosage > 2.0 * COPY || (dosage - whole * COPY).abs() > (COPY / 10.0).floor() {
        return MISSING;
    }
    COPIES[whole as usize]
}

impl VariantCalls {
    /// Opens the VCF or BCF file at `path`, local or remote, or those that the directory or the
    /// prefix `path` holds, which must list the same people in the same order.
    pub fn open(path: &Path) -> Result<Self, PipelineError> {
        let (first, others) = VariantFile::open_parts(path).map_err(|err| PipelineError::Io(err.to_string()))?;
        let samples: Vec<Sample> = first
            .sample_names()
            .map(|name| Sample {
                fid: name.clone(),
                iid: name.clone(),
                sex: 0,
            })
            .collect();
        if samples.is_empty() {
            return Err(failed(first.path(), "it lists no people"));
        }
        let files = std::iter::once(first.path().to_path_buf()).chain(others);
        Ok(Self {
            samples,
            files: files.map(|path| (path, None)).collect(),
        })
    }

    /// Reads the files one after the other, giving `take` what each part of their records holds.
    fn read(
        &mut self,
        pass: &Pass<'_>,
        mut take: impl FnMut(Part) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let names: Vec<String> = self.samples.iter().map(|sample| sample.iid.clone()).collect();
        let tasks = rayon::current_num_threads().max(1) * 4;
        let mut order = Order::default();
        for (path, kept) in &mut self.files {
            let mut file = VariantFile::open(path).map_err(|err| PipelineError::Io(err.to_string()))?;
            check_same_samples(&names, &file).map_err(|err| PipelineError::Io(err.to_string()))?;
            match (pass.wanted, &*kept) {
                (Some(wanted), Some(marks)) => file.read_only(marks.stretches(wanted, file.end())),
                (Some(wanted), None) => file.seek(|name| wanted.on(&Chrom::parse(name))),
                (None, _) => file.scan(),
            }
            let mut marks = (!pass.calls).then(Marks::default);
            file.for_each_batch(|layout, text, place| {
                let ranges = parts(layout, text, tasks);
                let read: Vec<Result<Part, String>> = ranges
                    .par_iter()
                    .map(|range| PartReader::read(layout, &text[range.clone()], pass))
                    .collect();
                for (range, part) in ranges.iter().zip(read) {
                    let part = part.map_err(|problem| failed(path, problem))?;
                    for run in &part.runs {
                        order.follow(run).map_err(|problem| failed(path, problem))?;
                    }
                    marks = marks.take().and_then(|marks| marks.with(&part, |offset| place(range.start + offset)));
                    take(part)?;
                }
                Ok(())
            })?;
            if !pass.calls {
                *kept = marks;
            }
        }
        Ok(())
    }
}

impl Marks {
    /// These with those of `part`, the records after them, unless a record has no `place`.
    fn with(mut self, part: &Part, place: impl Fn(usize) -> Option<Place>) -> Option<Self> {
        let Some(first) = part.runs.first() else {
            return Some(self);
        };
        let joins = self.runs.last() == Some(&first.chrom);
        let before = self.runs.len() - usize::from(joins);
        self.runs.extend(part.runs.iter().skip(usize::from(joins)).map(|run| run.chrom.clone()));
        for &(offset, run, pos) in &part.marks {
            self.marks.push((before + run, pos, place(offset)?));
        }
        Some(self)
    }
}

/// Rows of one chromosome, gathered until they make a batch.
#[derive(Default)]
struct Held {
    chrom: Option<Chrom>,
    pos: Vec<u32>,
    alleles: Alleles,
    record: Vec<u32>,
    codes: Vec<u8>,
}

impl Held {
    /// Gives `visit` the rows held, if any, and lets go of them.
    fn give(
        &mut self,
        stride: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let Some(chrom) = self.chrom.take() else {
            return Ok(());
        };
        visit(SiteBatch {
            chrom,
            declared: vec![true; self.pos.len()],
            pos: std::mem::take(&mut self.pos),
            alleles: std::mem::take(&mut self.alleles),
            record: std::mem::take(&mut self.record),
            calls: Calls::Hard {
                bytes: Cow::Borrowed(&self.codes),
                stride,
            },
        })?;
        self.codes.clear();
        Ok(())
    }
}

impl CallSource for VariantCalls {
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
        let mut loci = Vec::new();
        let pass = Pass {
            wanted: None,
            calls: false,
            people: self.samples.len(),
        };
        self.read(&pass, |part| {
            part.loci.iter().for_each(|(chrom, positions)| extend(&mut loci, chrom, positions));
            Ok(())
        })?;
        Ok(loci)
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let people = self.samples.len();
        let stride = people.div_ceil(4);
        let pass = Pass {
            wanted,
            calls: true,
            people,
        };
        let mut held = Held::default();
        self.read(&pass, |part| {
            let mut row = 0;
            for run in &part.runs {
                for _ in 0..run.rows {
                    let pos = part.pos[row];
                    let full = held.pos.last() != Some(&pos) && (held.pos.len() + 1) * stride > budget;
                    if full || held.chrom.as_ref() != Some(&run.chrom) {
                        held.give(stride, visit)?;
                        held.chrom = Some(run.chrom.clone());
                    }
                    let record = held.record.last().map_or(0, |&last| last + u32::from(part.leads[row]));
                    held.record.push(record);
                    held.pos.push(pos);
                    let (first, second) = part.alleles.get(row);
                    held.alleles.push(first, second);
                    held.codes.extend_from_slice(&part.codes[row * stride..][..stride]);
                    row += 1;
                }
            }
            Ok(())
        })?;
        held.give(stride, visit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::bgzf::compress;
    use std::io::Write as _;

    /// A row as a test reads it: its chromosome, position, alleles and record, and each person's
    /// copies of its second allele.
    type Told = (String, u32, String, String, u32, Vec<Option<u8>>);

    fn told(source: &mut VariantCalls, wanted: Option<&Positions>, budget: usize) -> Result<Vec<Told>, PipelineError> {
        let people = source.samples().len();
        let mut rows = Vec::new();
        let mut records = 0;
        source.for_each_batch(wanted, budget, &mut |batch| {
            let Calls::Hard { bytes, stride } = &batch.calls else {
                panic!("a source of hard calls gives nothing else");
            };
            assert!(batch.pos.is_sorted() && batch.len() * stride == bytes.len());
            for (row, codes) in bytes.chunks_exact(*stride).enumerate() {
                let (first, second) = batch.alleles.get(row);
                let calls = (0..4 * stride).map(|person| codes[person / 4] >> (2 * (person % 4)) & 3);
                let mut calls: Vec<Option<u8>> = calls.map(|code| [Some(0), None, Some(1), Some(2)][usize::from(code)]).collect();
                assert!(calls.split_off(people).iter().all(|padding| *padding == Some(0)));
                let record = records + batch.record[row];
                rows.push((batch.chrom.to_string(), batch.pos[row], first.to_string(), second.to_string(), record, calls));
            }
            records = rows.last().map_or(0, |row: &Told| row.4 + 1);
            Ok(())
        })?;
        Ok(rows)
    }

    /// Two groups of sixteen, and some left over.
    const PEOPLE: usize = 39;

    fn header(contigs: &[&str], people: usize) -> String {
        let mut text = String::from("##fileformat=VCFv4.3\n");
        contigs.iter().for_each(|contig| text.push_str(&format!("##contig=<ID={contig}>\n")));
        for (key, number, kind) in [("GT", "1", "String"), ("DS", "A", "Float"), ("GP", "G", "Float")] {
            text.push_str(&format!("##FORMAT=<ID={key},Number={number},Type={kind},Description=\"{key}\">\n"));
        }
        text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        (0..people).for_each(|person| text.push_str(&format!("\tP{person}")));
        text.push('\n');
        text
    }

    /// Records whose sites repeat, split over several ALTs or have none, with every kind of GT.
    fn cohort(records: usize) -> String {
        let mut text = header(&["chr1", "chr2", "chrX"], PEOPLE);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 33) as usize % below
        };
        for contig in ["chr1", "chr2", "chrX"] {
            let mut pos = 100;
            for _ in 0..records {
                pos += [0, 1, 50, 900][draw(4)];
                let alts = [".", "G", "T", "G,T", "C,GA,T", "C,G,T,CA,CC,CG,CT,GA,GC,GG,GT"][draw(6)];
                // A record without an ALT may give copies of one that it does not name.
                let most = if alts == "." { 1 } else { alts.split(',').count() };
                let format = ["GT", "GT:AD", "AD:GT"][draw(3)];
                text.push_str(&format!("{contig}\t{pos}\t.\tA\t{alts}\t.\t.\t.\t{format}"));
                // In half of the records, every GT is two alleles of one character.
                let mut kinds = ["0/0", "0|1", "1/1", "1|2", "2/3", "./.", "0/.", "3|1", ".", "1", "0", "0/1/1", "0/10"].to_vec();
                kinds.truncate([8, 13][draw(2)]);
                kinds.retain(|gt| gt.split(['/', '|']).all(|allele| allele == "." || allele.parse::<usize>().unwrap() <= most));
                for _ in 0..PEOPLE {
                    let gt = kinds[draw(kinds.len())];
                    text.push('\t');
                    text.push_str(&format.replace("GT", gt).replace("AD", "3,4"));
                }
                text.push('\n');
            }
        }
        text
    }

    /// The rows of a VCF's `text`, read a field at a time.
    fn read_slowly(text: &str) -> Vec<Told> {
        let mut rows = Vec::new();
        for (record, line) in text.lines().filter(|line| !line.starts_with('#')).enumerate() {
            let fields: Vec<&str> = line.split('\t').collect();
            let place = fields[8].split(':').position(|key| key == "GT").expect("GT");
            for (alt, second) in fields[4].split(',').enumerate() {
                let calls = fields[9..].iter().map(|column| {
                    let gt = column.split(':').nth(place).expect("GT");
                    let alleles: Vec<&str> = gt.split(['/', '|']).collect();
                    let copies = alleles.iter().filter(|allele| **allele == (alt + 1).to_string()).count() as u8;
                    match alleles.len() {
                        _ if alleles.contains(&".") => None,
                        1 => Some(2 * copies),
                        2 => Some(copies),
                        _ => None,
                    }
                });
                rows.push((
                    fields[0].trim_start_matches("chr").to_string(),
                    fields[1].parse().expect("position"),
                    fields[3].to_string(),
                    second.to_string(),
                    record as u32,
                    calls.collect(),
                ));
            }
        }
        rows
    }

    /// `rows` at `wanted` positions, with their records numbered again.
    fn at(rows: &[Told], wanted: &Positions) -> Vec<Told> {
        let kept = rows.iter().filter(|row| wanted.on(&Chrom::parse(&row.0)).binary_search(&row.1).is_ok());
        let mut kept: Vec<Told> = kept.cloned().collect();
        let (mut last, mut number) = (None, 0);
        for row in &mut kept {
            number += u32::from(last.replace(row.4).is_some_and(|last| last != row.4));
            row.4 = number;
        }
        kept
    }

    fn gzip(text: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(text).expect("compress");
        encoder.finish().expect("finish")
    }

    /// Every row of a file comes back in batches of any size, and so do those at some positions,
    /// before and after a pass has kept where the records lie.
    #[test]
    fn a_vcf_gives_its_rows_however_it_is_compressed_and_sought() {
        let text = cohort(4_000);
        let rows = read_slowly(&text);
        let lines: Vec<&str> = text.lines().filter(|line| !line.starts_with('#')).collect();
        let sites = |step: usize| -> Positions {
            let sites = rows.iter().step_by(step).map(|row| (Chrom::parse(&row.0), row.1));
            sites.chain([(Chrom::parse("2"), 7), (Chrom::parse("3"), 100), (Chrom::parse("X"), u32::MAX)]).collect()
        };
        let mut loci: Vec<Locus> = Vec::new();
        for row in rows.iter().filter(|row| row.3 != ".") {
            extend(&mut loci, &Chrom::parse(&row.0), &[row.1]);
        }
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, bytes) in [
            ("plain.vcf", text.clone().into_bytes()),
            ("small_blocks.vcf.gz", compress(text.as_bytes(), 700)),
            ("blocks.vcf.gz", compress(text.as_bytes(), 60_000)),
            ("gzip.vcf.gz", gzip(text.as_bytes())),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("write");
            let mut source = VariantCalls::open(&path).expect("open");
            assert_eq!(source.samples().len(), PEOPLE);
            for budget in [1, 100, 1 << 20] {
                assert!(told(&mut source, None, budget).expect("read") == rows, "{name}, {budget}");
            }
            let wanted = sites(503);
            assert!(told(&mut source, Some(&wanted), 64).expect("read") == at(&rows, &wanted), "{name}");
            assert!(source.loci().expect("loci") == loci, "{name}");
            assert_eq!(source.files[0].1.is_some(), name != "gzip.vcf.gz", "{name}");
            for step in [1, 40, 503, 5_000] {
                let wanted = sites(step);
                assert!(told(&mut source, Some(&wanted), 64).expect("read") == at(&rows, &wanted), "{name}, {step}");
            }
            assert!(told(&mut source, Some(&Positions::default()), 64).expect("read").is_empty(), "{name}");
        }
        assert_eq!(lines.len(), 12_000);
    }

    /// Two positions of a large file take a small part of it once a pass has kept its places.
    #[test]
    fn kept_places_bound_what_a_later_pass_reads() {
        let text = cohort(20_000);
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, bytes) in [("c.vcf", text.clone().into_bytes()), ("c.vcf.gz", compress(text.as_bytes(), 60_000))] {
            let path = dir.path().join(name);
            let len = bytes.len() as u64;
            std::fs::write(&path, bytes).expect("write");
            let mut source = VariantCalls::open(&path).expect("open");
            let loci = source.loci().expect("loci");
            let wanted: Positions = [1, 2].map(|run: usize| (loci[run].0.clone(), loci[run].1[9_000])).into_iter().collect();
            let marks = source.files[0].1.as_ref().expect("places");
            let stretches = marks.stretches(&wanted, Place { block: len, within: 0 });
            let read: u64 = stretches.iter().map(|stretch| stretch.end.block - stretch.start.block).sum();
            assert!(stretches.len() == 2 && read * 5 < len, "{name}: {read} of {len} bytes");
        }
    }

    /// The calls of a DS or a GP are those PLINK 2 makes: DS 1.89 and 0.11 are too far from any
    /// count, and 1.9, 1.1 and 0.1 are not, though as doubles they lie more than a tenth from it.
    #[test]
    fn dosages_without_a_gt_give_the_nearest_call() {
        let dosages = ["0", "0.1", "0.11", "0.9", "1.1", "1.89", "1.9", "2", ".", "2.1"];
        let calls = [Some(0), Some(0), None, Some(1), Some(1), None, Some(2), Some(2), None, None];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("dosages.vcf");
        let read = |contig: &str, format: &str, alts: &str, columns: &[&str]| {
            let line = format!("{contig}\t5\t.\tA\t{alts}\t.\t.\t.\t{format}\t{}\n", columns.join("\t"));
            std::fs::write(&path, header(&[contig], columns.len()) + &line).expect("write");
            told(&mut VariantCalls::open(&path).expect("open"), None, 1 << 20)
                .map(|rows| rows.into_iter().map(|row| row.5).collect::<Vec<_>>())
                .map_err(|err| err.to_string())
        };
        assert_eq!(read("1", "DS", "G", &dosages), Ok(vec![calls.to_vec()]));
        assert_eq!(read("1", "DS", "G,T", &["0.05,1.95", "1,.", "."]), Ok(vec![
            vec![Some(0), Some(1), None],
            vec![Some(2), None, None],
        ]));
        // Three genotypes of one ALT, or two of a haploid person, and six of two ALTs.
        assert_eq!(read("1", "GP", "G", &["0,1,0", "0.5,0.5,0", "0,0.04,0.96", "0,1", "1,0"]), Ok(vec![
            vec![Some(1), None, Some(2), Some(2), Some(0)],
        ]));
        // Zeros alone are no genotype, and what is missing from a sum of one is not the REF's.
        assert_eq!(read("1", "GP", "G", &["0,0,0", "0,0", "0,0.5,0", "0,0.02,0.2", "0.5,0,0"]), Ok(vec![
            vec![None, None, Some(1), Some(2), Some(0)],
        ]));
        assert_eq!(read("1", "GP", "G,T", &["0,0,0,0,1,0", "0,0,0,0,0,1"]), Ok(vec![
            vec![Some(1), Some(0)],
            vec![Some(1), Some(2)],
        ]));
        for (contig, format, columns, problem) in [
            ("chrX", "DS", &["1"], "without GT"),
            ("1", "DS", &["1,1"], "2 values for 1 ALTs"),
            ("1", "DS", &["-1"], "not a dosage"),
            ("1", "DS", &["one"], "not a dosage"),
            ("1", "AD", &["1,2"], "none of the FORMAT fields"),
        ] {
            let err = read(contig, format, "G", columns).expect_err(problem);
            assert!(err.contains(problem) && err.contains(":5"), "{err}");
        }
    }

    /// Four people's 8-bit alleles at once give the codes that one at a time gives.
    #[test]
    fn four_calls_are_those_of_each_person() {
        let mut named = 0;
        for word in 0..200_000u64 {
            let mut bytes = word.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
            if word % 4 > 0 {
                bytes.iter_mut().for_each(|byte| *byte = *byte % 9 + 2);
            }
            for (alt, most) in [(1, 1), (1, 3), (2, 3), (3, 8), (62, 63), (63, 70), (300, 300)] {
                let slowly = bytes.chunks_exact(2).enumerate().map(|(person, alleles)| {
                    let copies = alleles.iter().filter(|&&allele| usize::from(allele >> 1) == alt + 1).count();
                    COPIES[copies] << (2 * person)
                });
                let all_named = bytes.iter().all(|byte| (2..0x80).contains(byte) && usize::from(byte >> 1) <= most + 1);
                let expected = all_named.then(|| slowly.sum::<u8>());
                assert_eq!(four_calls(u64::from_le_bytes(bytes), alt, most), expected, "{bytes:?}, {alt} of {most}");
                named += usize::from(all_named);
            }
        }
        assert!(named > 100_000);
    }

    /// An allele number past the record's last is refused for whichever person has it, among sixteen
    /// or four read at once and after them, and is an ALT's where the record lists it.
    #[test]
    fn an_allele_that_the_record_does_not_list_is_refused() {
        let shape = |alts| Shape { alts, people: PEOPLE, haploid: false };
        let mut row = [0; PEOPLE.div_ceil(4)];
        for person in 0..PEOPLE {
            let mut alleles = [0u8, 1].repeat(PEOPLE);
            alleles[2 * person + 1] = 2;
            let text: Vec<String> = alleles.chunks(2).map(|pair| format!("{}/{}", pair[0], pair[1])).collect();
            let text = text.join("\t");
            let values: Vec<u8> = alleles.iter().map(|allele| 2 * (allele + 1)).collect();
            let series = Series { kind: 1, len: 2, values: &values };
            let series = GenotypeSeries::of(series, PEOPLE).expect("a GT series");
            for alts in [0, 1] {
                let err = gt_calls(text.as_bytes(), 0, 1, shape(alts), &mut row).expect_err("VCF");
                assert_eq!(err, format!("'0/2' {UNLISTED}"));
                let err = series_calls(&series, 1, shape(alts), &mut row).expect_err("BCF");
                assert_eq!(err, format!("the GT of person {} {UNLISTED}", person + 1));
            }
            let mut rows = [[0; PEOPLE.div_ceil(4)]; 2];
            assert_eq!(gt_calls(text.as_bytes(), 0, 2, shape(2), &mut rows[0]), Ok(PEOPLE));
            series_calls(&series, 2, shape(2), &mut rows[1]).expect("BCF");
            let mut expected = [0; PEOPLE.div_ceil(4)];
            set_code(&mut expected, person, COPIES[1]);
            assert_eq!(rows, [expected; 2], "{person}");
        }
    }

    /// A damaged or disordered file is refused, with the site where it is.
    #[test]
    fn a_damaged_file_is_refused() {
        let line = |chrom: &str, pos: &str, calls: &str| format!("{chrom}\t{pos}\t.\tA\tG\t.\t.\t.\tGT\t{calls}\n");
        let good = line("1", "5", "0/1\t1/1");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad.vcf");
        for (records, problem) in [
            (line("1", "5", "0/1") + &good, "1:5: it has the calls of 1 people, not of 2"),
            (line("1", "5", "0/1\t0/0\t0/0"), "1:5: it has the calls of 3 people, not of 2"),
            (line("1", "9", "0/1\t0/0") + &good, "1:5 comes after 1:9"),
            (good.clone() + &line("2", "5", "0/1\t0/0") + &good, "1:5 comes after 1:5"),
            (line("1", "5", "0/x\t0/0"), "1:5: '0/x' is not a genotype"),
            (line("1", "5", "0/1\t2/2"), "1:5: '2/2' names an allele that the record does not list"),
            (line("1", "five", "0/1\t0/0"), "'five' on 1 is not a position"),
            (good.clone() + "1\t6\n" + &good, "a line is not a record"),
            (good.clone() + "1\t6\t.\tA\tG\t.\t.\t.\tGT\t0/1", "it stops after 10 of 11 columns"),
        ] {
            std::fs::write(&path, header(&["1", "2"], 2) + &records).expect("write");
            let err = told(&mut VariantCalls::open(&path).expect("open"), None, 1 << 20).expect_err(problem);
            let err = err.to_string();
            let expected = problem.trim_start_matches("it ");
            assert!(err.contains(expected) && err.contains("bad.vcf"), "{err}");
        }
        std::fs::write(&path, header(&["1"], 0)).expect("write");
        assert!(VariantCalls::open(&path).is_err_and(|err| err.to_string().contains("no people")));
    }
}
