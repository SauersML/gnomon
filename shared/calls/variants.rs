//! VCF and BCF files as one [`CallSource`], of what a score counts or of hard calls.
//!
//! A score counts a person's DS, or without one the GP, or without that the GT, by the rules of
//! `dosage.rs`. Rows stay codes, four people a byte, as long as no record has dosages.
//!
//! A pass over all of a file also keeps where one record in each 64 KiB of it lies. A later pass
//! for some positions then reads only the stretches between the kept records on either side of
//! them, with or without an index beside the file.
//!
//! A gVCF writes a stretch without variants as one record, a block, whose calls hold at every
//! position up to its END. A pass for some positions gives them there too, each as a row of one
//! allele, the base that the genome holds. A position with a record of its own has only that.

mod lanes;
mod share;

pub use self::share::Share;
use self::lanes::{DOSED, codes_of_columns, codes_of_pairs, column_starts, doses_of_columns, doses_of_floats};
use self::share::{Role, follow, read_for_all};
use super::dosage::{Dose, Given, Rule, far_from_one, plain_decimal};
use super::rows::{extend, failed};
use super::{Alleles, Build, CallSource, Calls, Chrom, Locus, Positions, Sample, SiteBatch, Unit};
use crate::bcf_genotypes::{Cursor, GenotypeSeries, Series};
use crate::filters::{self, FailedFilters};
use crate::pipeline_error::PipelineError;
use crate::reader::index::{Place, join};
use crate::reader::records::{Layout, bcf_record_len, line_ends, read_u32};
use crate::reader::{VariantFile, check_same_samples};
use crate::score::reference::Reference;
use crate::score::site::{DATA_FIELDS, UNSEEN, names_no_alternate};
use crate::variant_header::has_phred_gp;
use memchr::{memchr, memchr_iter, memmem, memrchr};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Display;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Bytes that a row takes beside its calls, for its position, its record and its alleles.
const SITE_BYTES: usize = 32;
/// Bytes of rows that are a batch by themselves. Fewer are gathered with those of other runs.
const WHOLE_BYTES: usize = 64 << 10;

/// The FORMAT keys that give a call, and then the [`DATA_FIELDS`].
const KEYS: [&str; 3 + DATA_FIELDS.len()] = {
    let [reads, fewest, quality, of_reference] = DATA_FIELDS;
    ["GT", "DS", "GP", reads, fewest, quality, of_reference]
};
/// Bytes of records from one kept place to the next.
const MARK_GAP: usize = 1 << 16;
/// The code of a missing call.
const MISSING: u8 = 1;
/// What a call of more than two alleles is read as. A row holds it as a missing one, by the low bits.
const BEYOND: u8 = 4 | MISSING;
/// The code of a call by how many copies it counts.
const COPIES: [u8; 3] = [0, 2, 3];
/// The dosage of a call by its code, in billionths of a copy.
const DOSES: [i32; 4] = [0, i32::MIN, 1_000_000_000, 2_000_000_000];

/// How far a pass has come.
#[derive(Debug, Default)]
pub struct Progress {
    read: AtomicU64,
    total: Option<u64>,
}

impl Progress {
    /// The bytes of the files that the pass has read, and how many there are, if that is known.
    pub fn bytes(&self) -> (u64, Option<u64>) {
        (self.read.load(Ordering::Relaxed), self.total)
    }
}

/// One cohort in a VCF or BCF file, or in a directory of them, such as one for each chromosome.
#[derive(Clone)]
pub struct VariantCalls {
    samples: Vec<Sample>,
    /// Each file, with where its records lie once a pass has kept that.
    files: Vec<(PathBuf, Option<Marks>)>,
    /// Whether every row is hard calls, by the GT where a record has one.
    hard: bool,
    /// Whether a file's header lists DS, or a GP that is not phred-scaled.
    dosages: bool,
    /// The build that the headers tell.
    build: Option<Build>,
    /// Whether the calls of a record that failed a filter are missing.
    failed_missing: bool,
    /// The genome the files were called on.
    reference: Option<Arc<Reference>>,
    /// Whether a position inside a block is given without a base from the genome too.
    unknown_bases: bool,
    /// What the first pass shares with those of other sources.
    share: Option<Share>,
    progress: Arc<Progress>,
    /// The warnings that a pass over these files has printed, which a later pass does not repeat.
    said: Arc<Mutex<Vec<String>>>,
    /// As in [`CallSource::in_blocks`], [`CallSource::highest`] and [`CallSource::failed_filters`].
    in_blocks: Positions,
    highest: Vec<(Chrom, u32)>,
    failed_filters: FailedFilters,
}

/// Places of a file's records, ascending: that of its first record, and then of one after every
/// [`MARK_GAP`] bytes or so.
#[derive(Clone, Default)]
struct Marks {
    /// The chromosomes in the order of the file, one for each run of records.
    runs: Vec<Chrom>,
    marks: Vec<Mark>,
}

/// A record whose place is kept, which each run starts with.
#[derive(Clone, Copy)]
struct Mark {
    run: usize,
    pos: u32,
    /// The last position that this record or one ahead of the next mark gives calls for.
    reach: u32,
    place: Place,
}

impl Marks {
    /// The stretches of the file, which ends at `end`, that hold every record at `wanted`.
    fn stretches(&self, wanted: &Positions, end: Place) -> Vec<Range<Place>> {
        if self.marks.is_empty() {
            return Vec::new();
        }
        let mut stretches: Vec<Range<usize>> = Vec::new();
        for (run, chrom) in self.runs.iter().enumerate() {
            let first = self.marks.partition_point(|mark| mark.run < run);
            // How far the records from the run's first to each mark's reach.
            let reached: Vec<u32> = self.marks[first..]
                .iter()
                .take_while(|mark| mark.run == run)
                .scan(0, |reached, mark| {
                    *reached = mark.reach.max(*reached);
                    Some(*reached)
                })
                .collect();
            let mut next = first;
            for &position in wanted.on(chrom) {
                let key = |mark: usize| self.marks.get(mark).map(|mark| (mark.run, mark.pos));
                while key(next).is_some_and(|mark| mark < (run, position)) {
                    next += 1;
                }
                // The records at the position may begin ahead of a mark at it, and a block over it long
                // before.
                let over = first + reached.partition_point(|&reached| reached < position);
                let start = next.saturating_sub(1).min(over);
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
        let place = |mark: usize| self.marks.get(mark).map_or(end, |mark| mark.place);
        join(stretches.into_iter().map(|stretch| place(stretch.start)..place(stretch.end)))
    }
}

/// What a pass reads of the wanted rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reads {
    /// Where those with an ALT lie.
    Loci,
    /// Their positions, alleles and calls.
    Calls,
}

/// What a pass reads of the records.
struct Pass<'p> {
    wanted: Option<Cow<'p, Positions>>,
    reads: Reads,
    people: usize,
    /// As in [`VariantCalls`].
    hard: bool,
    dosages: bool,
    failed_missing: bool,
    reference: Option<Arc<Reference>>,
}

impl Pass<'_> {
    /// The same pass, which borrows nothing.
    fn kept(&self) -> Pass<'static> {
        let Self { reads, people, hard, dosages, failed_missing, .. } = *self;
        let wanted = self.wanted.as_deref().map(|wanted| Cow::Owned(wanted.clone()));
        Pass { wanted, reads, people, hard, dosages, failed_missing, reference: self.reference.clone() }
    }
}

/// Bytes a row of codes takes: whole words, as whoever counts them all wants them.
fn row_len(people: usize) -> usize {
    people.div_ceil(32) * 8
}

/// The calls of some rows: codes, until one of the rows has dosages.
#[derive(Default)]
struct Rows {
    codes: Vec<u8>,
    digits: Vec<i32>,
    /// Whether every row is in `digits`, in billionths of a copy.
    dosed: bool,
}

impl Rows {
    fn bytes(&self) -> usize {
        self.codes.len() + size_of_val(&self.digits[..])
    }

    /// Moves the codes, of `people` a row, to the end of the dosages.
    fn dose(&mut self, people: usize) {
        for row in self.codes.chunks_exact(row_len(people)) {
            let codes = row.iter().flat_map(|byte| [0, 2, 4, 6].map(|shift| byte >> shift & 3));
            self.digits.extend(codes.take(people).map(|code| DOSES[usize::from(code)]));
        }
        self.codes.clear();
        self.dosed = true;
    }

    /// Adds row number `row` of `others`, which holds `people`.
    fn push(&mut self, others: &Self, row: usize, people: usize) {
        if others.dosed {
            if !self.dosed {
                self.dose(people);
            }
            self.digits.extend_from_slice(&others.digits[row * people..][..people]);
        } else {
            let stride = row_len(people);
            self.codes.extend_from_slice(&others.codes[row * stride..][..stride]);
            if self.dosed {
                self.dose(people);
            }
        }
    }
}

/// Calls that are left missing or count otherwise than written, for one reason, and the first sites
/// that have some.
#[derive(Default)]
struct LeftOut {
    calls: u64,
    sites: u64,
    /// Whose calls they are, a bit each, where that is told.
    people: Vec<u64>,
    /// Each with the number of the row that it is at or comes ahead of.
    examples: Vec<(usize, String)>,
}

impl LeftOut {
    const EXAMPLES: usize = 5;

    /// Adds a site at row number `row`, or ahead of it.
    fn add(&mut self, calls: u64, row: usize, site: impl FnOnce() -> String) {
        if calls == 0 {
            return;
        }
        self.calls += calls;
        self.sites += 1;
        if self.examples.len() < Self::EXAMPLES {
            self.examples.push((row, site()));
        }
    }

    /// Adds a site where the calls of `people` are left out.
    fn add_of(&mut self, people: &[u32], row: usize, site: impl FnOnce() -> String) {
        for &person in people {
            let (word, bit) = (person as usize / 64, person % 64);
            if self.people.len() <= word {
                self.people.resize(word + 1, 0);
            }
            self.people[word] |= 1 << bit;
        }
        self.add(people.len() as u64, row, site);
    }

    /// How many people have such a call.
    fn of_people(&self) -> u32 {
        self.people.iter().map(|bits| bits.count_ones()).sum()
    }

    /// Adds those of a part that has `before` rows ahead of it. Sites ahead of its rows may be here already.
    fn merge(&mut self, part: Self, before: usize) {
        self.calls += part.calls;
        self.sites += part.sites;
        if self.people.len() < part.people.len() {
            self.people.resize(part.people.len(), 0);
        }
        self.people.iter_mut().zip(&part.people).for_each(|(bits, part)| *bits |= part);
        self.examples.extend(part.examples.into_iter().map(|(row, site)| (before + row, site)));
        // A site ahead of a row stays ahead of the row's own.
        self.examples.sort_by_key(|&(row, _)| row);
        self.examples.truncate(Self::EXAMPLES);
    }

    /// Prints how many calls there are and `what` holds for them, unless `said` tells that a pass has.
    fn warn(&self, what: &str, said: &Mutex<Vec<String>>) {
        if self.calls == 0 {
            return;
        }
        let examples = self.examples.iter().map(|(_, site)| &site[..]).collect::<Vec<_>>().join(", ");
        let people = match self.of_people() {
            0 => String::new(),
            people => format!(" of {people} person(s)"),
        };
        say_once(format!("{} call(s){people} at {} site(s) {what}. Examples: {examples}", self.calls, self.sites), said);
    }
}

/// Prints `warning`, unless `said` tells that a pass has.
fn say_once(warning: String, said: &Mutex<Vec<String>>) {
    let mut said = said.lock().unwrap_or_else(PoisonError::into_inner);
    if !said.contains(&warning) {
        eprintln!("> Warning: {warning}");
        said.push(warning);
    }
}

/// What a row's calls lack.
#[derive(Default)]
struct Missing {
    /// How many are left out as having more copies than their person.
    beyond: u64,
    /// How many count by their shares of a GP that is far from adding up to one.
    shares: u64,
    /// Whose are left out since the file has no data for them.
    without_data: Vec<u32>,
    /// The filters that the record failed.
    filters: String,
}

/// A gVCF's block over wanted positions after its REF.
struct Block {
    /// Its row in the part, and whether its own position is wanted.
    row: usize,
    wanted: bool,
    /// The positions, by their places among those wanted on the chromosome.
    covers: Range<usize>,
    missing: Missing,
}

/// What one run of a file's records holds.
#[derive(Default)]
struct Part {
    /// How many bytes of the file come ahead of it, if that is known.
    from: u64,
    runs: Vec<Run>,
    /// Where the rows lie, in a pass for the loci alone. What follows is empty there.
    loci: Vec<Locus>,
    /// Each row's position.
    pos: Vec<u32>,
    alleles: Alleles,
    /// Whether each row is the first of its record.
    leads: Vec<bool>,
    calls: Rows,
    /// As in [`Missing`], for the rows at wanted positions.
    beyond: LeftOut,
    shares: LeftOut,
    without_data: LeftOut,
    failed_filters: FailedFilters,
    blocks: Vec<Block>,
    /// Records to keep the places of, and whether one of them has none.
    marks: Vec<Mark>,
    unplaced: bool,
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
    /// Whether GP is not read, since the header calls it phred-scaled.
    without_gp: bool,
    /// Gives the place in the file of a byte of the part.
    place: &'p dyn Fn(usize) -> Option<Place>,
    part: Part,
    /// How many records it has if they are all as long as the one at hand.
    records: usize,
    /// The chromosome of the last record as the file spells it, and the positions wanted on it.
    label: String,
    positions: &'p [u32],
    /// The number of that chromosome, or 0 for one without.
    number: u8,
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
        row_len(self.people)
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
    fn read(
        layout: Layout<'_>,
        text: &[u8],
        pass: &'p Pass<'p>,
        without_gp: bool,
        place: &'p dyn Fn(usize) -> Option<Place>,
    ) -> Result<Part, String> {
        let mut reader = Self {
            pass,
            without_gp,
            place,
            part: Part { from: place(0).map_or(0, |place| place.block), ..Part::default() },
            records: 0,
            label: String::new(),
            positions: &[],
            number: 0,
            next_mark: 0,
        };
        // One with calls has a byte or more of each person.
        let like_this = |len: usize| 1 + text.len() / len.max(pass.people).max(1);
        let mut start = 0usize;
        match layout {
            Layout::Vcf => {
                for end in line_ends(text) {
                    reader.records = like_this(end - start);
                    reader.line(&text[start..end], start)?;
                    start = end;
                }
            }
            Layout::Bcf(header) => {
                let number = |name: &str| header.string_maps().strings().get_index_of(name);
                let keys = KEYS.map(|name| number(name).filter(|_| !(without_gp && name == "GP")));
                while start < text.len() {
                    let end = start + bcf_record_len(text, start);
                    reader.records = like_this(end - start);
                    reader.record(&text[start..end], start, header, keys)?;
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
            self.positions = self.pass.wanted.as_deref().map_or(&[][..], |wanted| wanted.on(&named));
            self.number = named.number().unwrap_or(0);
            if self.pass.reads == Reads::Loci {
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
                self.next_mark = offset;
            }
        }
        let run = self.part.runs.last_mut().expect("the record's chromosome has a run");
        if pos < run.last {
            return Err(out_of_order(&run.chrom, run.last, pos));
        }
        run.last = pos;
        if self.pass.wanted.is_none() && offset >= self.next_mark {
            let run = self.part.runs.len() - 1;
            match (self.place)(offset) {
                Some(place) => self.part.marks.push(Mark { run, pos, reach: pos, place }),
                None => self.part.unplaced = true,
            }
            self.next_mark = offset + MARK_GAP;
        }
        Ok(self.pass.wanted.is_none() || self.positions.binary_search(&pos).is_ok())
    }

    /// Finds the wanted positions that a record at `pos`, which names no ALT, gives its calls for as
    /// well: those after its REF, `first`, up to `last`.
    fn covers(&mut self, pos: u32, first: &str, last: u32) -> Result<Range<usize>, String> {
        // A run starts with a mark, unless there are none.
        if let Some(mark) = self.part.marks.last_mut() {
            mark.reach = mark.reach.max(last);
        }
        let after = pos.saturating_add(first.len() as u32);
        let start = self.positions.partition_point(|&position| position < after);
        let count = self.positions[start..].partition_point(|&position| position <= last);
        if let (Some(genome), Some(&base), 1..) = (self.pass.reference.as_deref(), first.as_bytes().first(), count) {
            genome.check(self.number, pos, base)?;
        }
        Ok(start..start + count)
    }

    /// Notes what the row added last, which is at `pos`, lacks, and the positions it covers.
    fn note(&mut self, pos: u32, wanted: bool, covers: Range<usize>, missing: Missing) {
        let Part { runs, pos: rows, beyond, shares, without_data, failed_filters, blocks, .. } = &mut self.part;
        let row = rows.len() - 1;
        if wanted {
            let chrom = &runs.last().expect("the record's chromosome has a run").chrom;
            beyond.add(missing.beyond, row, || format!("{chrom}:{pos}"));
            shares.add(missing.shares, row, || format!("{chrom}:{pos}"));
            without_data.add_of(&missing.without_data, row, || format!("{chrom}:{pos}"));
            failed_filters.add(&missing.filters);
        }
        if !covers.is_empty() {
            blocks.push(Block { row, wanted, covers, missing });
        }
    }

    /// Adds the rows of a record, one for each of `alts` or, for a record without any, one whose
    /// second allele is [`UNSEEN`]. That is also the name of an ALT that stands for every allele the
    /// record does not name, unless the pass is for calls alone. Gives how many there are.
    fn add<'a>(&mut self, pos: u32, first: &str, alts: impl Iterator<Item = &'a str> + Clone) -> usize {
        let hard = self.pass.hard;
        let part = &mut self.part;
        let none = alts.clone().next().is_none().then_some(UNSEEN);
        let start = part.pos.len();
        for alt in alts.chain(none) {
            part.leads.push(part.pos.len() == start);
            part.pos.push(pos);
            part.alleles.push(first, if !hard && names_no_alternate(alt) { UNSEEN } else { alt });
        }
        let rows = part.pos.len() - start;
        part.runs.last_mut().expect("the record's chromosome has a run").rows += rows;
        rows
    }

    /// Reads the calls of a record at `pos`, which failed `filters`, for its `rows`, which were added
    /// last, and gives what they lack. With `names_none` the record names no ALT. A copy of an
    /// [`UNSEEN`] ALT may be one of any allele, so the call is missing in that row, unless the pass is
    /// for calls alone.
    fn fill(
        &mut self,
        pos: u32,
        filters: &str,
        rows: usize,
        shape: Shape,
        names_none: bool,
        columns: &impl Columns,
    ) -> Result<Missing, String> {
        let Pass { people, hard, dosages, failed_missing, .. } = *self.pass;
        let dropped = failed_missing && !filters.is_empty();
        let dosed = !dropped && !hard && columns.dosed();
        if dosed && !dosages {
            return Err("it has a DS or a GP, which no header lists; add its ##FORMAT line".to_string());
        }
        let part = &mut self.part;
        let (alleles, calls) = (&part.alleles, &mut part.calls);
        let before = alleles.len() - rows;
        let unseen = (0..rows).filter(|row| !hard && alleles.get(before + row).1 == UNSEEN);
        let mut missing = Missing { filters: filters.to_string(), ..Missing::default() };
        let asked = if names_none { DATA_FIELDS.len() } else { 1 };
        // Without an ALT the one value of a GP is 0 for certain where a file writes phred scores.
        let several = shape.alts > 0;
        if dosed {
            if !calls.dosed {
                calls.dose(people);
            }
            let start = calls.digits.len();
            if start == 0 {
                calls.digits.reserve(self.records * people);
            }
            calls.digits.resize(start + rows * people, 0);
            let row = &mut calls.digits[start..];
            let odd = columns.doses(Rule::new(shape.alts, self.number, pos), people, row)?;
            (missing.beyond, missing.shares) = (odd.beyond, odd.shares);
            missing.without_data = columns.without_data(people, asked, odd.zeros && several)?;
            for one in unseen {
                let row = &mut row[one * people..][..people];
                row.iter_mut().filter(|digits| **digits > 0).for_each(|digits| *digits = i32::MIN);
            }
            for &person in &missing.without_data {
                row.iter_mut().skip(person as usize).step_by(people).for_each(|digits| *digits = i32::MIN);
            }
        } else {
            let start = calls.codes.len();
            if start == 0 {
                calls.codes.reserve(self.records * shape.stride());
            }
            calls.codes.resize(start + rows * shape.stride(), 0);
            let row = &mut calls.codes[start..];
            if dropped {
                no_calls(shape, row);
            } else {
                missing.beyond = columns.codes(shape, row)?;
                missing.without_data = columns.without_data(people, asked, several)?;
            }
            for one in unseen {
                for codes in &mut row[one * shape.stride()..][..shape.stride()] {
                    let copies = *codes & 0b1010_1010;
                    *codes = *codes & !(copies | copies >> 1) | copies >> 1;
                }
            }
            for &person in &missing.without_data {
                row.chunks_exact_mut(shape.stride()).for_each(|row| lose_call(row, person as usize));
            }
            if calls.dosed {
                calls.dose(people);
            }
        }
        Ok(missing)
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
        let wanted = self.meets(chrom, position, offset)?;
        let alts = text(alts)?;
        let names_none = names_no_alternate(alts);
        let one_allele = names_none && !self.pass.hard;
        if !wanted && !one_allele {
            return Ok(());
        }
        let [_, filter, info] = [field(), field(), field()];
        let first = text(first)?;
        let covers = match info.filter(|_| one_allele).and_then(info_end) {
            Some(last) => self.covers(position, first, last)?,
            None => 0..0,
        };
        if !wanted && covers.is_empty() {
            return Ok(());
        }
        // Every ALT keeps its number, which the calls name it by.
        let alts = alts.split(',').filter(|_| !matches!(alts, "" | "."));
        let shape = self.shape(alts.clone().count());
        if self.pass.reads == Reads::Loci {
            self.add_loci(position, alts.filter(|alt| *alt != ".").count());
            return Ok(());
        }
        let (Some(_), Some(format)) = (info, field()) else {
            return Err(format!("{chrom}:{pos} has no FORMAT column"));
        };
        let columns = VcfColumns { format, columns: rest.unwrap_or_default(), without_gp: self.without_gp };
        let failed_filters = filters::failed(text(filter.unwrap_or(b"."))?);
        let rows = self.add(position, first, alts);
        let missing = self
            .fill(position, failed_filters, rows, shape, names_none, &columns)
            .map_err(|problem| format!("{chrom}:{pos}: {problem}"))?;
        self.note(position, wanted, covers, missing);
        Ok(())
    }

    /// Reads the BCF `record`, `offset` bytes into the part. `keys` are the numbers that `header`
    /// gives the [`KEYS`].
    fn record(
        &mut self,
        record: &[u8],
        offset: usize,
        header: &noodles_vcf::Header,
        keys: [Option<usize>; KEYS.len()],
    ) -> Result<(), String> {
        let site_len = read_u32(record, 0).expect("a complete record has a site length");
        let (site, calls) = record[8..].split_at(site_len);
        let mut site = Cursor::new(site);
        // CHROM and POS, the length on the reference and QUAL, then the counts of what follows.
        let fixed = site.take(24).map_err(|err| err.to_string())?;
        let int = |at: usize| i32::from_le_bytes([fixed[at], fixed[at + 1], fixed[at + 2], fixed[at + 3]]);
        let chrom = usize::try_from(int(0))
            .ok()
            .and_then(|number| header.string_maps().contigs().get_index(number))
            .ok_or_else(|| format!("a record is on contig number {}, which the header does not list", int(0)))?;
        let pos = u32::try_from(i64::from(int(4)) + 1)
            .map_err(|_| format!("a record on {chrom} is at position {}", i64::from(int(4)) + 1))?;
        let wanted = self.meets(chrom, pos, offset)?;
        let alleles = usize::from(u16::from_le_bytes([fixed[18], fixed[19]]));
        if wanted && self.pass.reads == Reads::Loci {
            self.add_loci(pos, alleles.saturating_sub(1));
        }
        // The record's length on the reference counts a block's positions.
        let last = pos.saturating_add(u32::try_from(int(8)).unwrap_or(0)).saturating_sub(1);
        let may_cover = !self.pass.hard && alleles < 3 && last > pos;
        if !may_cover && !(wanted && self.pass.reads == Reads::Calls) {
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
        let names_none = matches!(alts, [] | [_]) && names_no_alternate(alts.first().unwrap_or(&""));
        let one_allele = names_none && !self.pass.hard;
        let covers = if one_allele { self.covers(pos, first, last)? } else { 0..0 };
        if self.pass.reads == Reads::Loci || (!wanted && covers.is_empty()) {
            return Ok(());
        }
        let people = self.pass.people;
        let listed = u32::from_le_bytes([fixed[20], fixed[21], fixed[22], 0]) as usize;
        if listed != people {
            return Err(at_site(&format!("it has the calls of {listed} people, not of {people}")));
        }
        let mut failed_filters = Vec::new();
        for number in site.ints().map_err(|err| at_site(&err))? {
            let name = header.string_maps().strings().get_index(number);
            let name = name.ok_or_else(|| at_site(&format!("its filter number {number} is not in the header")))?;
            failed_filters.extend(Some(filters::failed(name)).filter(|name| !name.is_empty()));
        }
        let series = usize::from(fixed[23]);
        let columns =
            BcfColumns { series, found: Series::find(calls, series, people, keys).map_err(|err| at_site(&err))? };
        let shape = self.shape(alts.len());
        let rows = self.add(pos, first, alts.iter().copied());
        let missing = self
            .fill(pos, &failed_filters.join(";"), rows, shape, names_none, &columns)
            .map_err(|err| at_site(&err))?;
        self.note(pos, wanted, covers, missing);
        Ok(())
    }

    /// The shape of the last record met, which has `alts` ALTs.
    fn shape(&self, alts: usize) -> Shape {
        Shape {
            alts,
            people: self.pass.people,
            haploid: matches!(self.number, 23 | 24 | 26),
        }
    }
}

/// The END that an INFO gives its record.
fn info_end(info: &[u8]) -> Option<u32> {
    let end = info.split(|&byte| byte == b';').find_map(|field| field.strip_prefix(b"END="))?;
    std::str::from_utf8(end).ok()?.parse().ok()
}

fn text(field: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(field).map_err(|_| format!("'{}' is not text", String::from_utf8_lossy(field)))
}

fn out_of_order(chrom: &Chrom, last: u32, pos: u32) -> String {
    // Sorting alone leaves the contigs 23 and 25 of a VCF from PLINK apart.
    let par = if *chrom == Chrom::parse("X") { ", with a PAR on a contig of its own renamed to X" } else { "" };
    format!("{chrom}:{pos} comes after {chrom}:{last}; sort the file by position first, as bcftools sort does{par}")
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

/// The calls of one record, as its file writes them.
trait Columns {
    /// Whether the record has dosages.
    fn dosed(&self) -> bool;

    /// Fills in the codes of its rows. Gives how many calls have more alleles than a row can hold.
    fn codes(&self, shape: Shape, codes: &mut [u8]) -> Result<u64, String>;

    /// Fills in the dosages of its rows, of `people` each, by `rule`.
    fn doses(&self, rule: Rule, people: usize, digits: &mut [i32]) -> Result<Odd, String>;

    /// Finds everyone whose GT has alleles though the record has no data for them. A GP of zeros alone, which
    /// is looked for if there may be `zeros`, says so of any GT, as in PLINK 2. A 0 in one of the first `asked`
    /// of the [`DATA_FIELDS`] says so of a GT of the REF alone, unless the person has another GP: such a call
    /// comes from more than their own reads. Someone with a DS is none of them.
    fn without_data(&self, people: usize, asked: usize, zeros: bool) -> Result<Vec<u32>, String>;
}

/// What is odd about the dosages of a record.
#[derive(Default)]
struct Odd {
    /// How many are missing for having more copies than their person.
    beyond: u64,
    /// How many people count by their shares of a GP that is far from adding up to one.
    shares: u64,
    /// Whether a GP that was looked at holds zeros alone.
    zeros: bool,
}

struct VcfColumns<'r> {
    format: &'r [u8],
    /// The column of each person.
    columns: &'r [u8],
    /// As in [`PartReader`].
    without_gp: bool,
}

impl VcfColumns<'_> {
    /// The number of the field that `key` names, if that is read.
    fn field(&self, key: &str) -> Option<usize> {
        let place = self.format.split(|&byte| byte == b':').position(|name| name == key.as_bytes());
        place.filter(|_| !(self.without_gp && key == "GP"))
    }
}

impl Columns for VcfColumns<'_> {
    fn dosed(&self) -> bool {
        self.field("DS").or(self.field("GP")).is_some()
    }

    fn codes(&self, shape: Shape, codes: &mut [u8]) -> Result<u64, String> {
        vcf_calls(self, shape, codes)
    }

    fn doses(&self, rule: Rule, people: usize, digits: &mut [i32]) -> Result<Odd, String> {
        let starts = column_starts(self.columns, people)?;
        let fields = ["GT", "DS", "GP"].map(|key| self.field(key));
        let mut doses = Doses::new(rule, people, digits);
        // Nearly every record has two alleles and a DS of its one ALT ahead of all else.
        let usual = rule.alts == 1 && fields[..2] == [Some(0), Some(1)];
        for first in (0..people).step_by(DOSED) {
            let columns = starts[first..].first_chunk::<DOSED>().filter(|_| usual);
            let read = columns.map_or(0, |starts| doses.set(first, doses_of_columns(self.columns, starts)));
            for person in unread(read, first, people) {
                let column = &self.columns[starts[person] as usize..starts[person + 1] as usize - 1];
                match Some(column).filter(|_| usual).and_then(short_ds) {
                    Some(dose) => doses.digits[person] = dose,
                    None => doses.read(person, column, fields)?,
                }
            }
        }
        Ok(doses.odd)
    }

    fn without_data(&self, people: usize, asked: usize, zeros: bool) -> Result<Vec<u32>, String> {
        let fields: Vec<usize> = DATA_FIELDS[..asked].iter().filter_map(|key| self.field(key)).collect();
        let [ds, gp] = ["DS", "GP"].map(|key| self.field(key));
        let zeros = gp.filter(|_| zeros);
        let Some(gt) = self.field("GT").filter(|_| zeros.is_some() || !fields.is_empty()) else {
            return Ok(Vec::new());
        };
        let zero = |value: &[u8]| value.starts_with(b"0") && text(value).is_ok_and(|value| value.parse::<f64>() == Ok(0.0));
        let lacks = |column: &[u8]| {
            let value = |field: usize| column.split(|&byte| byte == b':').nth(field).unwrap_or(b".");
            let given = |field: usize| value(field).iter().any(|byte| !matches!(byte, b'.' | b','));
            let genotype = || alleles(value(gt)).split(|byte| matches!(byte, b'/' | b'|'));
            let called = || genotype().any(|allele| allele.first().is_some_and(u8::is_ascii_digit));
            let reference = || genotype().all(|allele| allele == b"0");
            let no_genotype = || zeros.is_some_and(|gp| value(gp).split(|&byte| byte == b',').all(zero));
            let no_reads = || fields.iter().any(|&field| zero(value(field))) && !gp.is_some_and(given);
            !ds.is_some_and(given) && ((no_genotype() && called()) || (reference() && no_reads()))
        };
        let mut found = Vec::new();
        if zeros == Some(0) || fields.contains(&0) {
            for_each_column(self.columns, people, |person, column| {
                found.extend(lacks(column).then_some(person as u32));
                Ok(())
            })?;
            return Ok(found);
        }
        // Few people have a 0 in such a field, so a search for one passes over the columns of the others.
        let (mut person, mut end) = (0, 0);
        for zero in memmem::find_iter(self.columns, b":0") {
            // The PL of a reference call starts with a 0 as well, but holds several numbers, as a GP does.
            if zero < end || (zeros.is_none() && self.columns.get(zero + 2) == Some(&b',')) {
                continue;
            }
            person += memchr_iter(b'\t', &self.columns[end..zero]).count();
            let start = memrchr(b'\t', &self.columns[..zero]).map_or(0, |tab| tab + 1);
            end = memchr(b'\t', &self.columns[zero..]).map_or(self.columns.len(), |tab| zero + tab);
            found.extend(lacks(&self.columns[start..end]).then_some(person as u32));
        }
        Ok(found)
    }
}

struct BcfColumns<'r> {
    /// How many FORMAT series the record has, and those that [`KEYS`] name.
    series: usize,
    found: [Option<Series<'r>>; KEYS.len()],
}

impl Columns for BcfColumns<'_> {
    fn dosed(&self) -> bool {
        self.found[1].is_some() || self.found[2].is_some()
    }

    fn codes(&self, shape: Shape, codes: &mut [u8]) -> Result<u64, String> {
        if self.series == 0 {
            no_calls(shape, codes);
            return Ok(0);
        }
        bcf_calls(&self.found, shape, codes)
    }

    fn doses(&self, rule: Rule, people: usize, digits: &mut [i32]) -> Result<Odd, String> {
        let [gt, ds, gp, ..] = self.found;
        // Nearly every record has 8-bit alleles, two a person, and one dosage.
        let usual = match (gt, ds) {
            (Some(gt), Some(ds)) if rule.alts == 1 && (gt.kind, gt.len, ds.kind, ds.len) == (1, 2, 5, 1) => {
                Some((gt.values.as_chunks::<2>().0, ds.values.as_chunks::<4>().0))
            }
            _ => None,
        };
        let gt = gt.map(|gt| GenotypeSeries::of(gt, people)).transpose().map_err(|err| err.to_string())?;
        let mut doses = Doses::new(rule, people, digits);
        for first in (0..people).step_by(DOSED) {
            let read = usual.map_or(0, |(alleles, dosages)| {
                let alleles = eight_from(alleles, first, [0; 2]);
                let dosages = eight_from(dosages, first, [0; 4]).map(f32::from_le_bytes);
                doses.set(first, doses_of_floats(alleles, dosages))
            });
            for person in unread(read, first, people) {
                doses.count(
                    person,
                    |alt, most| gt.as_ref().map(|gt| series_call(gt, person, alt, most)).transpose(),
                    |field, values| {
                        let Some(series) = [ds, gp][field] else {
                            return Ok(());
                        };
                        for value in series.numbers(person).map_err(|err| err.to_string())? {
                            values.push(value.map(|value| Dose::from_f32(value as f32)).transpose()?);
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(doses.odd)
    }

    fn without_data(&self, people: usize, asked: usize, zeros: bool) -> Result<Vec<u32>, String> {
        let [gt, ds, gp, ..] = &self.found;
        let fields = &self.found[KEYS.len() - DATA_FIELDS.len()..][..asked];
        let (Some(gt), true) = (*gt, (zeros && gp.is_some()) || fields.iter().any(Option::is_some)) else {
            return Ok(Vec::new());
        };
        let gt = GenotypeSeries::of(gt, people).map_err(|err| err.to_string())?;
        let mut found = Vec::new();
        for person in 0..people {
            let any = |series: &Option<Series<'_>>, is: fn(Option<f64>) -> bool| {
                series.as_ref().is_some_and(|series| series.numbers(person).is_ok_and(|mut numbers| numbers.any(is)))
            };
            let zero = |number: Option<f64>| number == Some(0.0);
            let no_genotype = zeros && any(gp, zero) && !any(gp, |number| number != Some(0.0));
            let no_reads = || fields.iter().any(|field| any(field, zero)) && !any(gp, |number| number.is_some());
            if !(no_genotype || no_reads()) || any(ds, |number| number.is_some()) {
                continue;
            }
            let alleles = || gt.alleles(person).into_iter().flatten();
            let called = alleles().any(|allele| matches!(allele, Ok(Some(_))));
            if called && (no_genotype || alleles().all(|allele| matches!(allele, Ok(Some(0))))) {
                found.push(person as u32);
            }
        }
        Ok(found)
    }
}

/// The dosages of a record's rows, one person after the other.
struct Doses<'d> {
    rule: Rule,
    people: usize,
    /// The rows, of `people` each: billionths of a copy, or `i32::MIN` for a missing dosage.
    digits: &'d mut [i32],
    odd: Odd,
    /// The values of one person's DS and GP.
    ds: Vec<Option<Dose>>,
    gp: Vec<Option<Dose>>,
}

impl<'d> Doses<'d> {
    fn new(rule: Rule, people: usize, digits: &'d mut [i32]) -> Self {
        Self { rule, people, digits, odd: Odd::default(), ds: Vec::new(), gp: Vec::new() }
    }

    /// Writes those of the people from `first` on, as far as there are people, and gives what says
    /// which of them hold.
    fn set(&mut self, first: usize, (doses, read): ([i32; DOSED], u8)) -> u8 {
        match self.digits[first..].first_chunk_mut() {
            Some(digits) => *digits = doses,
            None => self.digits[first..].iter_mut().zip(doses).for_each(|(digits, dose)| *digits = dose),
        }
        read
    }

    /// Reads the VCF `column` of `person`, whose GT, DS and GP are its fields of these numbers.
    fn read(&mut self, person: usize, column: &[u8], [gt, ds, gp]: [Option<usize>; 3]) -> Result<(), String> {
        self.count(
            person,
            |alt, most| gt.map(|gt| column_call(column, gt, alt, most)).transpose(),
            |field, values| {
                let Some(field) = [ds, gp][field] else {
                    return Ok(());
                };
                let field = column.split(|&byte| byte == b':').nth(field).unwrap_or(b".");
                for value in text(field)?.split(',') {
                    values.push(Dose::parse(value)?);
                }
                Ok(())
            },
        )
    }

    /// Counts the copies of `person` by their DS, or else by their GP, or else by their GT: `read` adds
    /// the values of the DS, which is field 0, or of the GP, and `genotype` gives the GT for an ALT by
    /// its number, given that of the record's last allele. The GP is not looked at where the DS counts,
    /// as it is not for the people whose DS is read ahead of all else.
    fn count(
        &mut self,
        person: usize,
        genotype: impl Fn(usize, usize) -> Result<Option<Genotype>, String>,
        read: impl Fn(usize, &mut Vec<Option<Dose>>) -> Result<(), String>,
    ) -> Result<(), String> {
        let Self { rule, people, digits, odd, ds, gp } = self;
        ds.clear();
        read(0, ds)?;
        let mut gp_is_read = false;
        for (row, alt) in digits.chunks_exact_mut(*people).zip(1..) {
            let genotype = genotype(alt, rule.alts.max(1))?;
            let [of_ds, of_gp] = genotype.map_or([None; 2], |call| rule.ploidies(call.alleles, call.missing));
            let given = match rule.by_ds(alt, ds, of_ds)? {
                Given::Nothing => {
                    let first = !gp_is_read;
                    if first {
                        gp.clear();
                        read(1, gp)?;
                        gp_is_read = true;
                        odd.zeros |= !gp.is_empty() && gp.iter().all(|value| value.is_some_and(|value| value.digits == 0));
                    }
                    let given = rule.by_gp(alt, gp, of_gp)?;
                    odd.shares += u64::from(first && matches!(given, Given::Copies(_)) && far_from_one(gp));
                    given
                }
                given => given,
            };
            row[person] = match (given, genotype.map_or(MISSING, Genotype::code)) {
                (Given::Copies(billionths), _) => billionths,
                (Given::Beyond, _) | (Given::Nothing, BEYOND) => {
                    odd.beyond += 1;
                    i32::MIN
                }
                (Given::Nothing, code) => DOSES[usize::from(code)],
            };
        }
        Ok(())
    }
}

/// Those of the [`DOSED`] people from `first` on, as far as there are `people`, for whom `read` has no bit.
#[inline]
fn unread(read: u8, first: usize, people: usize) -> impl Iterator<Item = usize> {
    let mut left = !u32::from(read) & ((1 << (people - first).min(DOSED)) - 1);
    // Mostly there is nobody, which takes one look and not one for each person.
    std::iter::from_fn(move || {
        let place = left.trailing_zeros();
        left &= left.wrapping_sub(1);
        (place < u32::BITS).then(|| first + place as usize)
    })
}

/// The values of the people from `first` on, with `none` for each that is past the last.
#[inline]
fn eight_from<T: Copy>(values: &[T], first: usize, none: T) -> [T; DOSED] {
    let values = &values[first..];
    values.first_chunk().copied().unwrap_or_else(|| std::array::from_fn(|place| values.get(place).copied().unwrap_or(none)))
}

/// The dosage of a person whose column starts with two alleles, each the REF, the one ALT or missing,
/// and a DS of up to two copies in plain digits, which counts as it is written.
fn short_ds(column: &[u8]) -> Option<i32> {
    let [b'0' | b'1' | b'.', b'/' | b'|', b'0' | b'1' | b'.', b':', ds @ ..] = column else {
        return None;
    };
    plain_decimal(&ds[..memchr(b':', ds).unwrap_or(ds.len())])?.billionths()
}

/// Leaves `person` without a call in a row of codes.
fn lose_call(row: &mut [u8], person: usize) {
    let (codes, place) = (&mut row[person / 4], 2 * (person % 4));
    *codes = *codes & !(3 << place) | MISSING << place;
}

/// Why a record without a call is refused.
const NO_FIELDS: &str =
    "it has none of the FORMAT fields GT, DS and GP, or a GP alone that the header calls phred-scaled; add GT to the file";

/// Fills in the codes of a VCF record's rows from the `record`'s columns. A call is read from the GT
/// where the record has one. Elsewhere it is the one that PLINK 2 makes of the DS or, without that,
/// of the GP. Gives what [`Columns::codes`] does.
fn vcf_calls(record: &VcfColumns<'_>, shape: Shape, codes: &mut [u8]) -> Result<u64, String> {
    let (people, stride, columns) = (shape.people, shape.stride(), record.columns);
    let mut values = Vec::new();
    let mut beyond = 0;
    let read = if record.format == b"." {
        no_calls(shape, codes);
        return Ok(0);
    } else if let Some(gt) = record.field("GT") {
        let mut read = 0;
        for (row, alt) in codes.chunks_exact_mut(stride).zip(1..) {
            read = gt_calls(columns, gt, alt, shape, row, &mut beyond)?;
        }
        read
    } else if let Some((place, dosage)) = record
        .field("DS")
        .map(|place| (place, Dosage::Copies))
        .or_else(|| record.field("GP").map(|place| (place, Dosage::Probabilities)))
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
        return Err(NO_FIELDS.to_string());
    };
    if read != people {
        return Err(format!("it has the calls of {read} people, not of {people}"));
    }
    Ok(beyond)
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
/// column, adding to `beyond` those of too many alleles. Gives how many columns there are, as
/// [`for_each_column`] does.
fn gt_calls(columns: &[u8], gt: usize, alt: usize, shape: Shape, row: &mut [u8], beyond: &mut u64) -> Result<usize, String> {
    let (people, most) = (shape.people, shape.most());
    if gt > 0 {
        return for_each_column(columns, people, |person, column| {
            set_call(row, person, column_call(column, gt, alt, most)?, beyond);
            Ok(())
        });
    }
    // Nearly every line has one phase throughout, that of its first call.
    let phase = if columns.get(1) == Some(&b'|') { b'|' } else { b'/' };
    let mut rest = columns;
    let mut person = 0;
    while person < people && !rest.is_empty() {
        if person % 4 == 0 {
            let groups = rest.as_chunks::<64>().0.iter().zip(row[person / 4..].as_chunks_mut::<4>().0);
            let mut read = 0;
            for (columns, codes) in groups.take((people - person) / 16) {
                let Some(sixteen) = codes_of_columns(columns, phase, alt, most) else {
                    break;
                };
                *codes = sixteen.to_le_bytes();
                read += 1;
            }
            (person, rest) = (person + 16 * read, &rest[64 * read..]);
            // The last people's columns end with the line, and are read with some of nobody after them.
            let left = people - person;
            if (1..=16).contains(&left) && rest.len() + 1 == 4 * left {
                let mut columns = *b"0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t0/0\t";
                columns[..rest.len()].copy_from_slice(rest);
                columns[rest.len()] = b'\t';
                if let Some(codes) = codes_of_columns(&columns, phase, alt, most) {
                    row[person / 4..].iter_mut().zip(codes.to_le_bytes()).for_each(|(row, codes)| *row = codes);
                    return Ok(people);
                }
            }
            if left == 0 {
                break;
            }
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
            set_call(row, person, column_call(&rest[..end.unwrap_or(rest.len())], 0, alt, most)?, beyond);
            end
        };
        rest = end.and_then(|end| rest.get(end + 1..)).unwrap_or_default();
        person += 1;
    }
    Ok(person + usize::from(!rest.is_empty()))
}

/// Sets the code of `person` in a row where it is 0.
fn set_code(row: &mut [u8], person: usize, code: u8) {
    row[person / 4] |= code << (2 * (person % 4));
}

/// [`set_code`] for `call`, counting it when it has too many alleles.
fn set_call(row: &mut [u8], person: usize, call: Genotype, beyond: &mut u64) {
    let code = call.code();
    *beyond += u64::from(code == BEYOND);
    set_code(row, person, code & 3);
}

/// The GT of the person whose `column` has it as field number `gt`, as far as ALT number `alt` goes.
fn column_call(column: &[u8], gt: usize, alt: usize, most: usize) -> Result<Genotype, String> {
    let field = column.split(|&byte| byte == b':').nth(gt).unwrap_or(b".");
    call(field, alt, most).map_err(|problem| format!("'{}' {problem}", String::from_utf8_lossy(field)))
}

/// The alleles of a call, how many of them are the row's ALT, and whether one is missing.
#[derive(Clone, Copy, Default)]
struct Genotype {
    alleles: usize,
    copies: usize,
    missing: bool,
}

impl Genotype {
    /// Its code. A haploid call counts two copies, and one of more than two alleles is [`BEYOND`] a row.
    fn code(self) -> u8 {
        match self.alleles {
            _ if self.missing => MISSING,
            0 => MISSING,
            1 => COPIES[2 * self.copies],
            2 => COPIES[self.copies],
            _ => BEYOND,
        }
    }
}

/// Why a GT that names an allele past the record's last is refused, as PLINK 2 refuses it.
const UNLISTED: &str = "names an allele that the record does not list";

/// The alleles of the GT `field`: a phase may stand ahead of the first as well.
fn alleles(field: &[u8]) -> &[u8] {
    field.strip_prefix(b"/").or(field.strip_prefix(b"|")).unwrap_or(field)
}

/// The GT `field` as far as ALT number `alt` goes, in a record whose last allele is number `most`, or
/// what is wrong with it.
fn call(field: &[u8], alt: usize, most: usize) -> Result<Genotype, &'static str> {
    let mut call = Genotype::default();
    let alleles = alleles(field);
    if alleles.is_empty() {
        return Ok(call);
    }
    for allele in alleles.split(|byte| matches!(byte, b'/' | b'|')) {
        call.alleles += 1;
        if allele == b"." {
            call.missing = true;
            continue;
        }
        let number = std::str::from_utf8(allele).ok().and_then(|digits| digits.parse::<usize>().ok());
        let number = number.ok_or("is not a genotype")?;
        if number > most {
            return Err(UNLISTED);
        }
        call.copies += usize::from(number == alt);
    }
    Ok(call)
}

/// Fills in the codes of a record that gives no calls.
fn no_calls(shape: Shape, codes: &mut [u8]) {
    for row in codes.chunks_exact_mut(shape.stride()) {
        (0..shape.people).for_each(|person| set_code(row, person, MISSING));
    }
}

/// Fills in the codes of a BCF record's rows from its GT, DS and GP series, as [`vcf_calls`] fills
/// in those of a VCF record.
fn bcf_calls(found: &[Option<Series<'_>>; KEYS.len()], shape: Shape, codes: &mut [u8]) -> Result<u64, String> {
    let people = shape.people;
    let &[gt, ds, gp, ..] = found;
    if let Some(gt) = gt {
        let calls = GenotypeSeries::of(gt, people).map_err(|err| err.to_string())?;
        let mut beyond = 0;
        for (row, alt) in codes.chunks_exact_mut(shape.stride()).zip(1..) {
            series_calls(&calls, alt, shape, row, &mut beyond)?;
        }
        return Ok(beyond);
    }
    for (series, dosage) in [(ds, Dosage::Copies), (gp, Dosage::Probabilities)] {
        let Some(series) = series else {
            continue;
        };
        shape.check_dosages()?;
        for person in 0..people {
            let read: Vec<Option<f64>> = series.numbers(person).map_err(|err| err.to_string())?.collect();
            dosage.write(&read, shape, person, codes)?;
        }
        return Ok(0);
    }
    Err(NO_FIELDS.to_string())
}

/// Writes each person's call of ALT number `alt` from a GT series, as [`gt_calls`] does from columns.
fn series_calls(series: &GenotypeSeries<'_>, alt: usize, shape: Shape, row: &mut [u8], beyond: &mut u64) -> Result<(), String> {
    let most = shape.most();
    let Some(values) = series.diploid_int8_codes() else {
        for person in 0..shape.people {
            set_call(row, person, series_call(series, person, alt, most)?, beyond);
        }
        return Ok(());
    };
    for (first, row) in (0..shape.people).step_by(16).zip(row.chunks_mut(4)) {
        let values = &values[2 * first..];
        let codes = match values.first_chunk::<32>() {
            Some(sixteen) => codes_of_pairs(sixteen, alt, most),
            None => {
                // The last people are read with some of nobody after them, who carry the REF.
                let mut sixteen = [2; 32];
                sixteen[..values.len()].copy_from_slice(values);
                codes_of_pairs(&sixteen, alt, most)
            }
        };
        let last = shape.people.min(first + 16);
        match (codes, &mut *row) {
            (Some(codes), [a, b, c, d]) => [*a, *b, *c, *d] = codes.to_le_bytes(),
            (Some(codes), row) => row.iter_mut().zip(codes.to_le_bytes()).for_each(|(row, codes)| *row = codes),
            (None, row) => {
                for person in first..last {
                    set_call(row, person - first, series_call(series, person, alt, most)?, beyond);
                }
            }
        }
    }
    Ok(())
}

fn series_call(series: &GenotypeSeries<'_>, person: usize, alt: usize, most: usize) -> Result<Genotype, String> {
    let mut call = Genotype::default();
    for allele in series.alleles(person).into_iter().flatten() {
        call.alleles += 1;
        match allele.map_err(|err| err.to_string())? {
            Some(allele) if allele > most => {
                return Err(format!("the GT of person {number} {UNLISTED}", number = person + 1));
            }
            Some(allele) => call.copies += usize::from(allele == alt),
            None => call.missing = true,
        }
    }
    Ok(call)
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
    /// prefix `path` holds, which must list the same people in the same order. The rows count what
    /// scores do. Every header is read now, so files of other people are refused before the first
    /// is read through, as are files of two genome builds, and the unit is one for all of them.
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
        let names: Vec<String> = samples.iter().map(|sample| sample.iid.clone()).collect();
        let dosed = |file: &VariantFile| file.lists_format("DS") || (file.lists_format("GP") && !has_phred_gp(file.header()));
        let len = |file: &VariantFile| Some(file.end().block).filter(|len| *len < u64::MAX);
        let (mut dosages, mut total) = (dosed(&first), len(&first));
        // The build, and the first file that tells it.
        let mut told = first.build().map(|build| (build, first.path().to_path_buf()));
        let listed: Vec<Result<_, PipelineError>> = others
            .par_iter()
            .map(|path| {
                let file = VariantFile::open(path).map_err(|err| failed(path, err))?;
                check_same_samples(&names, &file).map_err(|err| PipelineError::Io(err.to_string()))?;
                Ok((dosed(&file), file.build(), len(&file)))
            })
            .collect();
        for (path, listed) in others.iter().zip(listed) {
            let (dosed, of_file, len) = listed?;
            dosages |= dosed;
            total = total.zip(len).map(|(total, len)| total + len);
            match (&told, of_file) {
                (Some((build, by)), Some(other)) if *build != other => {
                    return Err(failed(path, format!("its contig lengths are those of {other}, and '{}' has those of {build}", by.display())));
                }
                (None, Some(build)) => told = Some((build, path.clone())),
                _ => {}
            }
        }
        let files = std::iter::once(first.path().to_path_buf()).chain(others);
        Ok(Self {
            samples,
            files: files.map(|path| (path, None)).collect(),
            hard: false,
            dosages,
            build: told.map(|(build, _)| build),
            failed_missing: false,
            reference: None,
            unknown_bases: false,
            share: None,
            said: Arc::default(),
            progress: Arc::new(Progress { read: AtomicU64::new(0), total }),
            in_blocks: Positions::default(),
            highest: Vec::new(),
            failed_filters: FailedFilters::default(),
        })
    }

    /// The same rows, with every call missing in those of records that failed a filter.
    pub fn failed_calls_missing(self, missing: bool) -> Self {
        Self { failed_missing: missing, ..self }
    }

    /// The same rows, and those inside a gVCF's blocks with the bases of the genome in the FASTA file
    /// at `path`. The files must have been called on it: a block whose REF it does not have is refused.
    pub fn with_reference(self, path: &Path) -> Result<Self, PipelineError> {
        let reference = Some(Arc::new(Reference::open(path).map_err(PipelineError::Io)?));
        Ok(Self { reference, ..self })
    }

    /// The same rows, and those inside a gVCF's blocks also where no genome gives the base, which
    /// is `N` then.
    pub fn with_unknown_bases(self) -> Self {
        Self { unknown_bases: true, ..self }
    }

    /// The same rows as hard calls: by the GT, and where a record has none, those that PLINK 2 makes
    /// of the dosages.
    pub fn hard_calls(self) -> Self {
        Self { hard: true, ..self }
    }

    /// Reads the files one after the other, giving `take` what each run of their records holds.
    fn read(
        &mut self,
        pass: &Pass<'_>,
        mut take: impl FnMut(Part) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let names: Vec<String> = self.samples.iter().map(|sample| sample.iid.clone()).collect();
        // Later passes go by what the first has shown, and mostly read less.
        let share = self.share.take();
        let mut order = Order::default();
        let mut before = 0u64;
        // The chromosomes of files that the pass reads only parts of.
        let mut held: Vec<Chrom> = Vec::new();
        let mut phred: Vec<String> = Vec::new();
        for (number, (path, kept)) in self.files.iter_mut().enumerate() {
            let open = || VariantFile::open(path).map_err(|err| PipelineError::Io(err.to_string()));
            let mut file = open()?;
            check_same_samples(&names, &file).map_err(|err| PipelineError::Io(err.to_string()))?;
            let whole = match (pass.wanted.as_deref(), &*kept) {
                (Some(wanted), Some(marks)) => {
                    held.extend_from_slice(&marks.runs);
                    file.read_only(marks.stretches(wanted, file.end()));
                    false
                }
                (Some(wanted), None) => {
                    let sequences = file.seek(|name| wanted.on(&Chrom::parse(name)));
                    held.extend(sequences.iter().flatten().map(|name| Chrom::parse(name)));
                    sequences.is_none()
                }
                (None, _) => true,
            };
            let mut marks = pass.wanted.is_none().then(Marks::default);
            let (without_gp, len) = (has_phred_gp(file.header()), file.end().block);
            phred.extend(without_gp.then(|| path.display().to_string()));
            let each = |part: Result<Part, String>| {
                let part = part.map_err(|problem| failed(path, problem))?;
                self.progress.read.store(before.saturating_add(part.from), Ordering::Relaxed);
                for run in &part.runs {
                    order.follow(run).map_err(|problem| failed(path, problem))?;
                }
                match &mut marks {
                    Some(marks) if !part.unplaced => marks.add(&part),
                    marks => *marks = None,
                }
                take(part)
            };
            let role = share.as_ref().map(|share| share.come_to(number, whole.then_some(pass)));
            match role.unwrap_or(Role::Reads(Vec::new())) {
                Role::Follows(told) => {
                    drop(file);
                    follow(told, each)?;
                }
                Role::Reads(followers) => {
                    // A server may have closed the connection while this pass waited for the others.
                    let file = if followers.is_empty() { Ok(file) } else { open() };
                    let file = file.map(|mut file| {
                        if whole {
                            file.scan();
                        }
                        file
                    });
                    read_for_all(file, pass, followers, without_gp, each)?;
                }
            }
            if pass.wanted.is_none() {
                *kept = marks;
            }
            before = before.saturating_add(len);
        }
        self.progress.read.store(self.progress.total.unwrap_or(0), Ordering::Relaxed);
        for chrom in held {
            order.last.entry(chrom).or_insert(0);
        }
        self.highest = order.last.into_iter().collect();
        self.highest.sort_unstable();
        // Calls alone come from the GT in any case.
        if let ([first, others @ ..], Reads::Calls, false) = (&phred[..], pass.reads, pass.hard) {
            let others = if others.is_empty() { String::new() } else { format!(", as do those of {} more file(s)", others.len()) };
            say_once(format!("the header of '{first}' calls GP phred-scaled{others}: GP is not read there, and a person without a DS counts by their GT, or as missing where that is ./."), &self.said);
        }
        Ok(())
    }
}

impl Marks {
    /// Adds those of `part`, the records after them.
    fn add(&mut self, part: &Part) {
        let Some(first) = part.runs.first() else {
            return;
        };
        let joins = self.runs.last() == Some(&first.chrom);
        let before = self.runs.len() - usize::from(joins);
        self.runs.extend(part.runs.iter().skip(usize::from(joins)).map(|run| run.chrom.clone()));
        self.marks.extend(part.marks.iter().map(|mark| Mark { run: before + mark.run, ..*mark }));
    }
}

/// Rows of one chromosome, gathered until they make a batch.
#[derive(Default)]
struct Held {
    chrom: Option<Chrom>,
    pos: Vec<u32>,
    alleles: Alleles,
    record: Vec<u32>,
    calls: Rows,
}

impl Held {
    /// Gives `visit` the rows held of `people`, if any, and lets go of them.
    fn give(
        &mut self,
        people: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let Self { chrom: Some(chrom), pos, alleles, record, calls } = std::mem::take(self) else {
            return Ok(());
        };
        visit(SiteBatch {
            chrom,
            declared: vec![true; pos.len()],
            pos,
            alleles,
            record,
            calls: if calls.dosed {
                Calls::Dosed { digits: Cow::Owned(calls.digits) }
            } else {
                Calls::Hard { bytes: Cow::Owned(calls.codes), stride: row_len(people) }
            },
        })
    }
}

/// A block's calls, at the wanted positions inside it that no record given so far has reached.
struct Covering {
    covers: Range<usize>,
    calls: Rows,
    missing: Missing,
}

/// What a pass gives of the parts it reads, in batches.
struct Giving<'v> {
    held: Held,
    /// How many rows of the parts are behind.
    rows: usize,
    people: usize,
    budget: usize,
    visit: &'v mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    beyond: LeftOut,
    shares: LeftOut,
    without_data: LeftOut,
    failed_filters: FailedFilters,
    /// The chromosome of the last record, and the blocks on it that cover more.
    chrom: Option<Chrom>,
    blocks: Vec<Covering>,
    wanted: Option<&'v Positions>,
    reference: Option<&'v Reference>,
    /// As in [`VariantCalls`].
    unknown_bases: bool,
    /// The positions inside blocks where the genome gives no base.
    in_blocks: Vec<(Chrom, u32)>,
}

impl Giving<'_> {
    fn take(&mut self, mut part: Part) -> Result<(), PipelineError> {
        let before = self.rows;
        if self.passes_whole(&part) {
            self.held.give(self.people, self.visit)?;
            self.rows += part.pos.len();
            self.chrom = part.runs.pop().map(|run| run.chrom);
            let numbers = part.leads.iter().scan(0u32, |leads, &lead| {
                *leads += u32::from(lead);
                Some(*leads - 1)
            });
            self.held = Held {
                chrom: self.chrom.clone(),
                record: numbers.collect(),
                pos: part.pos,
                alleles: part.alleles,
                calls: part.calls,
            };
        } else {
            self.gather(&mut part)?;
        }
        self.beyond.merge(part.beyond, before);
        self.shares.merge(part.shares, before);
        self.without_data.merge(part.without_data, before);
        self.failed_filters.merge(&part.failed_filters);
        Ok(())
    }

    /// Whether the rows of `part` can follow those held as they are: they are many, but no more than a
    /// batch may have, they begin at another position, and no block gives calls among them.
    fn passes_whole(&self, part: &Part) -> bool {
        let [run] = &part.runs[..] else {
            return false;
        };
        let bytes = part.calls.bytes() + part.pos.len() * SITE_BYTES;
        let joins = self.held.chrom.as_ref() == Some(&run.chrom) && self.held.pos.last() == part.pos.first();
        (WHOLE_BYTES..=self.budget).contains(&bytes) && !joins && self.blocks.is_empty() && part.blocks.is_empty()
    }

    /// Adds the rows of `part` to those held, and the calls that blocks give among them.
    fn gather(&mut self, part: &mut Part) -> Result<(), PipelineError> {
        let mut blocks = std::mem::take(&mut part.blocks).into_iter().peekable();
        let mut rows = 0..0;
        for run in &part.runs {
            if self.chrom.as_ref() != Some(&run.chrom) {
                self.inside_blocks(None)?;
                self.chrom = Some(run.chrom.clone());
            }
            rows = rows.end..rows.end + run.rows;
            for row in rows.clone() {
                let block = blocks.next_if(|block| block.row == row);
                if block.as_ref().is_none_or(|block| block.wanted) {
                    self.inside_blocks(Some(part.pos[row]))?;
                    self.push(part.pos[row], part.alleles.get(row), part.leads[row], &part.calls, row)?;
                }
                if let Some(Block { covers, missing, .. }) = block {
                    let mut calls = Rows::default();
                    calls.push(&part.calls, row, self.people);
                    self.blocks.push(Covering { covers, calls, missing });
                }
                self.rows += 1;
            }
        }
        Ok(())
    }

    /// Gives the calls inside blocks at the positions ahead of `pos`, or at all that are left. Those
    /// at `pos` go, since it has a record of its own.
    fn inside_blocks(&mut self, pos: Option<u32>) -> Result<(), PipelineError> {
        let (Some(wanted), Some(chrom), [_, ..]) = (self.wanted, &self.chrom, &self.blocks[..]) else {
            return Ok(());
        };
        let chrom = chrom.clone();
        let positions = wanted.on(&chrom);
        let mut blocks = std::mem::take(&mut self.blocks);
        while let Some(next) = blocks.iter().map(|block| block.covers.start).min() {
            let position = positions[next];
            if pos.is_some_and(|pos| pos < position) {
                break;
            }
            let genome = self.reference.zip(chrom.number());
            let base = genome.and_then(|(genome, number)| genome.base(number, position));
            let base = base.or(self.unknown_bases.then_some("N"));
            for block in blocks.iter_mut().filter(|block| block.covers.start == next) {
                block.covers.start += 1;
                if pos == Some(position) {
                    continue;
                }
                let Some(base) = base else {
                    self.in_blocks.push((chrom.clone(), position));
                    continue;
                };
                let site = || format!("{chrom}:{position}");
                self.beyond.add(block.missing.beyond, self.rows, site);
                self.shares.add(block.missing.shares, self.rows, site);
                self.without_data.add_of(&block.missing.without_data, self.rows, site);
                self.failed_filters.add(&block.missing.filters);
                self.push(position, (base, "."), true, &block.calls, 0)?;
            }
            blocks.retain(|block| !block.covers.is_empty());
        }
        self.blocks = blocks;
        Ok(())
    }

    /// Adds row number `row` of `calls`, which is at `pos` and has the alleles `first` and `second`.
    /// It `leads` when it is the first of its record.
    fn push(&mut self, pos: u32, (first, second): (&str, &str), leads: bool, calls: &Rows, row: usize) -> Result<(), PipelineError> {
        let held = &mut self.held;
        let bytes = if calls.dosed || held.calls.dosed { self.people * size_of::<i32>() } else { row_len(self.people) };
        let full = held.pos.last() != Some(&pos) && (held.pos.len() + 1) * (bytes + SITE_BYTES) > self.budget;
        if full || held.chrom != self.chrom {
            held.give(self.people, self.visit)?;
            held.chrom.clone_from(&self.chrom);
        }
        let record = held.record.last().map_or(0, |&last| last + u32::from(leads));
        held.record.push(record);
        held.pos.push(pos);
        held.alleles.push(first, second);
        held.calls.push(calls, row, self.people);
        Ok(())
    }
}

impl CallSource for VariantCalls {
    fn samples(&self) -> &[Sample] {
        &self.samples
    }

    fn build(&self) -> Option<Build> {
        self.build
    }

    fn unit(&self) -> Unit {
        Unit::Decimal(if self.dosages && !self.hard { 9 } else { 0 })
    }

    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
        let mut loci = Vec::new();
        let pass = Pass {
            wanted: None,
            reads: Reads::Loci,
            people: self.samples.len(),
            hard: self.hard,
            dosages: self.dosages,
            failed_missing: self.failed_missing,
            reference: None,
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
        let reference = self.reference.clone();
        let pass = Pass {
            wanted: wanted.map(Cow::Borrowed),
            reads: Reads::Calls,
            people,
            hard: self.hard,
            dosages: self.dosages,
            failed_missing: self.failed_missing,
            reference: reference.clone(),
        };
        let mut giving = Giving {
            held: Held::default(),
            rows: 0,
            people,
            budget,
            visit,
            beyond: LeftOut::default(),
            shares: LeftOut::default(),
            without_data: LeftOut::default(),
            failed_filters: FailedFilters::default(),
            chrom: None,
            blocks: Vec::new(),
            wanted,
            reference: reference.as_deref(),
            unknown_bases: self.unknown_bases,
            in_blocks: Vec::new(),
        };
        self.read(&pass, |part| giving.take(part))?;
        giving.inside_blocks(None)?;
        giving.beyond.warn("are missing because the dosages add up to more copies than the person has, the call has more than two alleles, or a DS on X, Y or MT has no GT beside it that tells whether it counts a man's copies to 1 or to 2 (add GT to the file)", &self.said);
        giving.shares.warn("have a GP that adds up to less than 0.9 or to more than 1, and count by their shares of that sum", &self.said);
        giving.without_data.warn("are missing because the file has no data for them: a DP of 0 or, where the record names no other allele, a MIN_DP, GQ or RGQ of 0", &self.said);
        giving.held.give(people, giving.visit)?;
        self.in_blocks = giving.in_blocks.into_iter().collect();
        self.failed_filters = giving.failed_filters;
        Ok(())
    }

    fn in_blocks(&self) -> Option<&Positions> {
        Some(&self.in_blocks)
    }

    fn highest(&self) -> &[(Chrom, u32)] {
        &self.highest
    }

    fn failed_filters(&self) -> Option<&FailedFilters> {
        Some(&self.failed_filters)
    }

    fn share_reading(&mut self, share: Share) {
        self.share = Some(share);
    }

    fn progress(&self) -> Option<Arc<Progress>> {
        Some(Arc::clone(&self.progress))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::written::write_vcf_and_bcf;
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
            let goes_on = |last: &Told| last.0 == batch.chrom.to_string() && last.1 == batch.pos[0];
            assert!(!rows.last().is_some_and(goes_on), "a site is in two batches");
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
            let mut source = VariantCalls::open(&path).expect("open").hard_calls();
            assert_eq!(source.samples().len(), PEOPLE);
            let progress = source.progress().expect("a VCF's");
            let len = std::fs::metadata(&path).expect("file").len();
            assert_eq!(progress.bytes(), (0, Some(len)), "{name}");
            for budget in [1, 100, 1 << 20] {
                assert!(told(&mut source, None, budget).expect("read") == rows, "{name}, {budget}");
                assert_eq!(progress.bytes(), (len, Some(len)), "{name}");
                assert_eq!(source.files[0].1.is_some(), name != "gzip.vcf.gz", "{name}");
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
            told(&mut source, None, 1 << 20).expect("read");
            let last = rows.chunk_by(|a, b| a.0 == b.0).filter_map(|run| run.last());
            assert!(source.highest().iter().cloned().eq(last.map(|row| (Chrom::parse(&row.0), row.1))), "{name}");
        }
        assert_eq!(lines.len(), 12_000);
    }

    /// Passes that share a reading get what each gets alone, of a file and of a directory, though one of them
    /// stops early and another never starts, and the same error from a damaged file.
    #[test]
    fn passes_that_share_a_reading_get_what_each_gets_alone() {
        let text = cohort(4_000);
        let rows = read_slowly(&text);
        let wanted: Positions = rows.iter().step_by(7).map(|row| (Chrom::parse(&row.0), row.1)).collect();
        let few: Positions = rows.iter().step_by(9_001).map(|row| (Chrom::parse(&row.0), row.1)).collect();
        let whole = compress(text.as_bytes(), 60_000);
        let mut damaged = whole.clone();
        let at = damaged.len() - 100_000;
        damaged[at] ^= 1;
        let dir = tempfile::tempdir().expect("tempdir");
        let parts = dir.path().join("parts");
        std::fs::create_dir(&parts).expect("a directory");
        let head = header(&["chr1", "chr2", "chrX"], PEOPLE);
        for contig in ["chr1", "chr2", "chrX"] {
            let lines = text.split_inclusive('\n').filter(|line| line.starts_with(&format!("{contig}\t")));
            let part = head.clone() + &lines.collect::<String>();
            std::fs::write(parts.join(format!("{contig}.vcf.gz")), compress(part.as_bytes(), 60_000)).expect("write");
        }
        for (name, bytes) in [("plain.vcf", text.as_bytes()), ("blocks.vcf.gz", &whole[..]), ("damaged.vcf.gz", &damaged[..])] {
            std::fs::write(dir.path().join(name), bytes).expect("write");
        }
        type Passes<'a> = &'a (dyn Fn(&mut VariantCalls) -> String + Sync);
        let places: Passes<'_> = &|source| format!("{:?} {:?}", source.loci(), told(source, Some(&few), 64));
        let some: Passes<'_> = &|source| format!("{:?} {:?}", told(source, Some(&wanted), 1 << 20), source.highest());
        let all: Passes<'_> = &|source| format!("{:?} {:?}", told(source, None, 1 << 16), told(source, Some(&wanted), 1 << 20));
        let stops: Passes<'_> = &|source| {
            let mut batches = 0;
            let stopped = source.for_each_batch(None, 1, &mut |_| {
                batches += 1;
                if batches == 3 { Err(PipelineError::Compute("enough".to_string())) } else { Ok(()) }
            });
            format!("{batches} {stopped:?}")
        };
        let never: Passes<'_> = &|_| String::new();
        for name in ["plain.vcf", "blocks.vcf.gz", "damaged.vcf.gz", "parts"] {
            let path = dir.path().join(name);
            let run = |passes: Passes<'_>, share: Option<Share>| {
                let mut source = VariantCalls::open(&path).expect("open").hard_calls();
                share.into_iter().for_each(|share| source.share_reading(share));
                passes(&mut source)
            };
            let kinds = [places, some, all, stops, never];
            let alone = kinds.map(|passes| run(passes, None));
            assert_eq!(alone[1].contains("Err("), name == "damaged.vcf.gz", "{name}");
            // Whichever comes first reads for the others.
            for _ in 0..4 {
                let together = std::thread::scope(|scope| {
                    let threads = Share::among::<5>().into_iter().zip(kinds).map(|(share, passes)| scope.spawn(move || run(passes, Some(share))));
                    threads.collect::<Vec<_>>().into_iter().map(|thread| thread.join().expect("a pass")).collect::<Vec<_>>()
                });
                assert!(together == alone, "{name}");
            }
        }
    }

    /// Of passes that share a reading, one alone asks a server for the end of the file.
    #[test]
    fn a_shared_reading_fetches_a_file_once() {
        let text = cohort(12_000);
        let bytes = compress(text.as_bytes(), 60_000);
        let len = bytes.len();
        let (address, requests) = crate::reader::tests::serve(vec![("/calls.vcf.gz", bytes)], true);
        let path = PathBuf::from(format!("{address}/calls.vcf.gz"));
        let rows = read_slowly(&text);
        let wanted: Positions = rows.iter().map(|row| (Chrom::parse(&row.0), row.1)).collect();
        std::thread::scope(|scope| {
            for (number, share) in Share::among::<3>().into_iter().enumerate() {
                let (path, rows, wanted) = (&path, &rows, &wanted);
                scope.spawn(move || {
                    let mut source = VariantCalls::open(path).expect("open").hard_calls();
                    source.share_reading(share);
                    if number == 0 {
                        assert!(!source.loci().expect("loci").is_empty());
                    } else {
                        assert!(told(&mut source, Some(wanted), 1 << 20).expect("read") == *rows);
                    }
                });
            }
        });
        let log = requests.lock().expect("log").clone();
        let ends = log.iter().filter(|(path, range)| path == "/calls.vcf.gz" && range.is_some_and(|(_, end)| end + 1 >= len)).count();
        assert_eq!(ends, 1, "{log:?}");
    }

    #[test]
    fn whoever_is_not_read_among_eight_is_told() {
        for (read, first, people, told) in [
            (0xff, 0, 8, &[][..]),
            (0xff, 16, 19, &[]),
            (0b1111_1000, 16, 19, &[16, 17, 18]),
            (0b0111_1010, 8, 100, &[8, 10, 15]),
            (0, 0, 8, &[0, 1, 2, 3, 4, 5, 6, 7]),
            (0, 40, 41, &[40]),
        ] {
            assert_eq!(unread(read, first, people).collect::<Vec<_>>(), told, "{read:b} from {first} of {people}");
        }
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
            let mut source = VariantCalls::open(&path).expect("open").hard_calls();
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
            told(&mut VariantCalls::open(&path).expect("open").hard_calls(), None, 1 << 20)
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

    /// Each row's chromosome, position and second allele, and each person's billionths of a copy.
    type Counted = (String, u32, String, Vec<Option<i32>>);

    fn counted(source: &mut VariantCalls, wanted: Option<&Positions>, budget: usize) -> Result<Vec<Counted>, PipelineError> {
        let people = source.samples().len();
        let mut rows = Vec::new();
        source.for_each_batch(wanted, budget, &mut |batch| {
            for row in 0..batch.len() {
                let doses = match &batch.calls {
                    Calls::Hard { bytes, stride } => {
                        let codes = &bytes[row * stride..][..*stride];
                        (0..people).map(|person| DOSES[usize::from(codes[person / 4] >> (2 * (person % 4)) & 3)]).collect()
                    }
                    Calls::Dosed { digits } => digits[row * people..][..people].to_vec(),
                };
                let doses = doses.into_iter().map(|dose: i32| (dose != i32::MIN).then_some(dose)).collect();
                rows.push((batch.chrom.to_string(), batch.pos[row], batch.alleles.get(row).1.to_string(), doses));
            }
            Ok(())
        })?;
        Ok(rows)
    }

    /// A score counts the DS, else the GP, else the GT, alike from VCF and BCF and in batches of any
    /// size: on two copies for a man's X, and as missing where the file has no data, where a record
    /// names no ALT that somebody has a copy of, and where the copies pass those of the person.
    #[test]
    fn a_record_gives_what_scores_count() {
        let fields = "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n\
                      ##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Quality\">\n#CHROM";
        let header = header(&["1", "X"], 5).replace("#CHROM", fields);
        let (none, copy) = (None, 1_000_000_000);
        let of = |hundredths: [Option<i32>; 5]| hundredths.map(|dose| dose.map(|dose| dose * (copy / 100))).to_vec();
        let calls_alone = [
            ("1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1|1\t./.\t1", vec![("G", of([Some(0), Some(100), Some(200), none, Some(200)]))]),
            // The last person has a copy of an ALT that the record does not name.
            ("1\t210\t.\tA\t.\t.\t.\t.\tGT:DP\t0/0:10\t0/0:0\t./.:0\t0|0:3\t0/1:9", vec![(".", of([Some(0), none, none, Some(0), none]))]),
            ("1\t220\t.\tA\t<NON_REF>\t.\t.\t.\tGT:GQ\t0/0:0\t0/0:20\t0/1:20\t0/0:5\t0/0:1", vec![(".", of([none, Some(0), none, Some(0), Some(0)]))]),
        ];
        let dosed = [
            ("1\t300\t.\tA\tG\t.\t.\t.\tGT:DS\t0/0:0.1\t0|1:1.25\t1/1:2\t./.:.\t0/1:.", vec![("G", of([Some(10), Some(125), Some(200), none, Some(100)]))]),
            ("1\t300\t.\tA\tT\t.\t.\t.\tGT:GP\t0/1:0.1,0.8,0.1\t0/0:1,0,0\t1/1:0,0.25,0.75\t0/1:.\t./.:0,0,1", vec![("T", of([Some(100), Some(0), Some(175), Some(100), Some(200)]))]),
            // Rounding explains 1.51 and 0.50, and not 1.52 and 0.50.
            ("1\t310\t.\tA\tG,T\t.\t.\t.\tGT:DS\t1/2:1.51,0.50\t0/0:1.52,0.50\t0/1:0.25,0.5\t0|0:0,0\t2/2:0,2", vec![
                ("G", of([Some(151), none, Some(25), Some(0), Some(0)])),
                ("T", of([Some(50), none, Some(50), Some(0), Some(200)])),
            ]),
            // The second person's DS stands though they have no reads.
            ("1\t320\t.\tA\t.\t.\t.\t.\tGT:DS:DP\t0/0:0:7\t0/0:0:0\t0/0:.:0\t0/0:0.5:7\t./.:.:7", vec![(".", of([Some(0), Some(0), none, none, none]))]),
            // The DS counts, whatever the GP beside it says, also where somebody has three alleles.
            ("1\t330\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/1:0.5:-1,1,0\t0/0/1:.:.\t1/1:2:30,0,0\t0/0:0:.\t./.:.:0,1,0", vec![("G", of([Some(50), none, Some(200), Some(0), Some(100)]))]),
            ("X\t3000000\t.\tA\tG\t.\t.\t.\tGT:DS\t0:0.4\t1:1\t0/1:1.1\t.:0.5\t0/0:.", vec![("G", of([Some(80), Some(200), Some(110), Some(100), Some(0)]))]),
            // Nothing tells whether these count a man's copies to 1 or to 2.
            ("X\t3000100\t.\tA\tG\t.\t.\t.\tDS\t0\t1\t0.5\t2\t.", vec![("G", of([none; 5]))]),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        for records in [&calls_alone[..], &dosed[..], &[&calls_alone[..], &dosed[..]].concat()[..]] {
            let text: String = records.iter().map(|(line, _)| format!("{line}\n")).collect();
            let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "records", &(header.clone() + &text));
            let expected: Vec<Counted> = records
                .iter()
                .flat_map(|(line, rows)| {
                    let mut place = line.split('\t');
                    let (chrom, pos) = (place.next().expect("CHROM"), place.next().expect("POS").parse::<u32>().expect("a position"));
                    rows.iter().map(move |(second, doses)| (chrom.to_string(), pos, second.to_string(), doses.clone()))
                })
                .collect();
            for path in [vcf, bcf] {
                let mut source = VariantCalls::open(&path).expect("open");
                assert_eq!(source.unit(), Unit::Decimal(9));
                for budget in [1, 100, 1 << 20] {
                    assert_eq!(counted(&mut source, None, budget).expect("read"), expected, "{}, {budget}", path.display());
                }
                assert_eq!(source.hard_calls().unit(), Unit::Decimal(0));
            }
        }
        // A GT names a listed allele, whatever stands beside it.
        for (alts, format, damaged) in [
            ("G", "GT:DS", "0/2:0.5"),
            ("G", "GT:DS", "2/2:."),
            ("G", "GT:GP", "2/2:1,0,0"),
            ("G", "DS:GT", ".:0/2"),
            ("G,T", "GT:DS", "0/3:0,0"),
            (".", "GT:DS", "2/2:."),
        ] {
            let sound = format.replace("GT", "0/1").replace("DS", ".").replace("GP", ".");
            let line = format!("1\t300\t.\tA\t{alts}\t.\t.\t.\t{format}\t{sound}\t{damaged}\t{sound}\t{sound}\t{sound}\n");
            let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "damaged", &(header.clone() + &line));
            for path in [vcf, bcf] {
                let err = counted(&mut VariantCalls::open(&path).expect("open"), None, 100).expect_err(damaged).to_string();
                assert!(err.contains("1:300") && err.contains(UNLISTED), "{err}");
            }
        }
        // A chromosome of calls alone goes before one of dosages.
        let unlisted: String = header.lines().filter(|line| !line.contains("ID=DS") && !line.contains("ID=GP")).map(|line| format!("{line}\n")).collect();
        let mixed = dir.path().join("mixed");
        std::fs::create_dir(&mixed).expect("create a directory");
        std::fs::write(mixed.join("chr1.vcf"), format!("{unlisted}{}\n", calls_alone[0].0)).expect("write");
        std::fs::write(mixed.join("chr2.vcf"), format!("{header}{}\n", dosed[0].0)).expect("write");
        let mut source = VariantCalls::open(&mixed).expect("open");
        assert_eq!(source.unit(), Unit::Decimal(9));
        let rows = counted(&mut source, None, 1 << 20).expect("read");
        assert_eq!(rows.iter().map(|row| &row.3).collect::<Vec<_>>(), [&calls_alone[0].1[0].1, &dosed[0].1[0].1]);
        // The unit is told from the headers, so a DS that none lists is refused.
        let path = dir.path().join("unlisted.vcf");
        std::fs::write(&path, unlisted + dosed[0].0 + "\n").expect("write");
        let mut source = VariantCalls::open(&path).expect("open");
        assert_eq!(source.unit(), Unit::Decimal(0));
        let err = counted(&mut source, None, 100).expect_err("an unlisted DS").to_string();
        assert!(err.contains("1:300") && err.contains("##FORMAT"), "{err}");
    }

    /// Joint calling may write 0/0 for someone without a read. Such a call is missing in every record,
    /// for every ALT, unless the person has a dosage. Where the record names an ALT the DP alone tells,
    /// and a missing DP tells nothing.
    #[test]
    fn a_call_without_data_is_missing() {
        let fields = "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n\
                      ##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Quality\">\n\
                      ##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description=\"Fewest reads\">\n\
                      ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Likelihoods\">\n#CHROM";
        let header = header(&["1", "X"], 5).replace("#CHROM", fields);
        let (none, one, two) = (None, Some(1_000_000_000), Some(2_000_000_000));
        let zero = Some(0);
        // Each record with what each of its ALTs counts, from the dosages and from the calls alone.
        let records = [
            ("1\t100\t.\tA\tG\t.\t.\t.\tGT:DP\t0/0:0\t0|0:0\t0/0:7\t0/1:0\t./.:0", vec![[none, none, zero, one, none]], None),
            (
                "1\t200\t.\tA\tG,T\t.\t.\t.\tGT:GQ:DP\t0/0:0:0\t0/2:0:0\t0/0:0:.\t0/0:0:3\t0/0:9:0",
                vec![[none, zero, zero, zero, none], [none, one, zero, zero, none]],
                None,
            ),
            (
                "1\t300\t.\tA\tG\t.\t.\t.\tGT:DS:GP:DP\t0/0:0.5:.:0\t0/0:.:0.5,0.5,0:0\t0/0:.:.:0\t0/0:.:.:5\t1/1:.:.:0",
                vec![[Some(500_000_000), Some(500_000_000), none, zero, two]],
                Some(vec![[zero, zero, none, zero, two]]),
            ),
            ("1\t400\t.\tA\tG\t.\t.\t.\tGT:DP\t/0/0:0\t|0|0:0\t/0/0:4\t|0|1:0\t|1|1:0", vec![[none, none, zero, one, two]], None),
            // A GQ of 0 beside an ALT says nothing, and fields may end early.
            (
                "1\t500\t.\tA\tG\t.\t.\t.\tGT:GQ:DP:PL\t0/0:0:4:0,0,0\t0/0:0:0:0,0,0\t0/1:0:0:0,0,0\t0/0:9:12:0,9,90\t0/0:.:0",
                vec![[zero, none, one, zero, none]],
                None,
            ),
            // A gVCF's block has several depths. A copy of an ALT it does not name counts as a call alone.
            (
                "1\t600\t.\tA\t<NON_REF>\t.\t.\t.\tGT:DP:GQ:MIN_DP\t0/0:2:0:0\t0/0:9:30:7\t0/0:3:20:0\t0/0:5:0:4\t0/1:5:12:4",
                vec![[none, zero, none, none, none]],
                Some(vec![[none, zero, none, none, one]]),
            ),
            // Zeros alone are the GP of someone without data, in files made from Oxford's. PLINK 2 has every
            // call beside them missing.
            ("1\t700\t.\tA\tG\t.\t.\t.\tGT:GP\t0/0:0,0,0\t./.:0,0,0\t0/1:0,0,0\t0/0:0.5,0,0\t0/0:.", vec![[none, none, none, zero, zero]], None),
            (
                "1\t710\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/0:.:0,0,0\t0/0:0:0,0,0\t0/0:.:1,0,0\t0/0:.:0.000,0.000,0.000\t1/1:.:0,0,0",
                vec![[none, zero, zero, none, none]],
                None,
            ),
            ("1\t715\t.\tA\t.\t.\t.\t.\tGT:GP\t0/0:0\t0/0:1\t./.:0\t0/0:.\t0|0:0", vec![[zero, zero, none, zero, zero]], None),
            ("1\t716\t.\tA\t.\t.\t.\t.\tGT:GP:DP\t0/0:0:7\t0/0:.:0\t0/0:.:7\t./.:0:7\t0/0:1:7", vec![[zero, none, zero, none, zero]], None),
            ("1\t720\t.\tA\tG\t.\t.\t.\tGP:GT:DP\t0,0,0:0/0:7\t1,0,0:0/0:0\t.:0/0:0\t.:0/0:3\t0,1,0:0/1:0", vec![[none, zero, none, zero, one]], None),
            ("X\t3000000\t.\tA\tG\t.\t.\t.\tDP:GT\t0:0\t4:0\t0:1\t0:0/0\t3:0/1", vec![[none, zero, two, none, one]], None),
        ];
        let text: String = records.iter().map(|(line, ..)| format!("{line}\n")).collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "without_reads", &(header + &text));
        for path in [vcf, bcf] {
            for hard in [false, true] {
                let source = VariantCalls::open(&path).expect("open");
                let mut source = if hard { source.hard_calls() } else { source };
                // A second pass finds the same and does not say it again.
                counted(&mut source.clone(), None, 1 << 20).expect("read");
                let given: Vec<_> = counted(&mut source, None, 1 << 20).expect("read").into_iter().map(|row| row.3).collect();
                let expected = records.iter().flat_map(|(_, dosages, calls)| calls.as_ref().filter(|_| hard).unwrap_or(dosages));
                assert_eq!(given, expected.map(|row| row.to_vec()).collect::<Vec<_>>(), "{}, calls alone: {hard}", path.display());
                let said = source.said.lock().expect("no pass failed").clone();
                // Only dosages come from the GP at 1:700, which adds up to a half.
                let short = (!hard).then_some("1 call(s) at 1 site(s) have a GP that adds up to less than 0.9");
                let notes: Vec<&str> = short.into_iter().chain(["22 call(s) of 5 person(s) at 11 site(s) are missing"]).collect();
                assert!(said.len() == notes.len() && said.iter().zip(notes).all(|(said, note)| said.starts_with(note)), "{said:?}");
            }
        }
    }

    /// Whose calls are left out is told once each, whichever part of the file has them. The examples are
    /// the first sites, those that a block gives ahead of a part's rows among them.
    #[test]
    fn the_sites_left_out_are_told_in_their_order() {
        let (mut left_out, mut part) = (LeftOut::default(), LeftOut::default());
        left_out.add_of(&[3], 4, || "1:100".to_string());
        left_out.add_of(&[3], 12, || "1:250".to_string());
        part.add_of(&[3, 64, 200], 1, || "1:200".to_string());
        part.add_of(&[], 1, || unreachable!("a site where nobody is left out"));
        for (row, site) in [(2, "1:260"), (3, "1:270"), (4, "1:280")] {
            part.add_of(&[64], row, || site.to_string());
        }
        left_out.merge(part, 10);
        assert_eq!((left_out.calls, left_out.sites, left_out.of_people()), (8, 6, 3));
        let examples: Vec<&str> = left_out.examples.iter().map(|(_, site)| &site[..]).collect();
        assert_eq!(examples, ["1:100", "1:200", "1:250", "1:260", "1:270"]);
    }

    /// Where the header calls GP phred-scaled, as callers of single genomes write it, a person counts by
    /// their DS or GT as if there were no GP, which leaves a 0/0 without reads missing.
    #[test]
    fn a_gp_that_the_header_calls_phred_scaled_is_not_read() {
        let fields = "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n#CHROM";
        let header = header(&["1"], 4)
            .replace("#CHROM", fields)
            .replace("Description=\"GP\"", "Description=\"Phred-scaled posterior probabilities for genotypes\"");
        let (none, one, two) = (None, Some(1_000_000_000), Some(2_000_000_000));
        let records = "1\t100\t.\tA\tG\t.\t.\t.\tGT:GP:DP\t0/1:35,0.0014,40:9\t0/0:0,0,0:9\t0/0:0,3,30:0\t1/1:60,3,0:2\n\
                       1\t200\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0.5,0.9,1\t0/0:0,0,0\t./.:0,3,30\t1/1:.\n";
        let with_ds = "1\t300\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/1:0.5:35,0,40\t0/1:.:35,0,40\t./.:.:0,3,30\t0/0:0:0,30,40\n";
        let dir = tempfile::tempdir().expect("tempdir");
        let without_ds: String = header.lines().filter(|line| !line.contains("ID=DS")).map(|line| format!("{line}\n")).collect();
        for (header, text, unit, expected) in [
            (&without_ds, records, 0, vec![vec![one, Some(0), none, two], vec![one, Some(0), none, two]]),
            (&header, with_ds, 9, vec![vec![Some(500_000_000), one, none, Some(0)]]),
        ] {
            let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "phred", &(header.clone() + text));
            for path in [vcf, bcf] {
                let mut source = VariantCalls::open(&path).expect("open");
                assert_eq!(source.unit(), Unit::Decimal(unit), "{}", path.display());
                let given: Vec<_> = counted(&mut source, None, 1 << 20).expect("read").into_iter().map(|row| row.3).collect();
                assert_eq!(given, expected, "{}", path.display());
            }
        }
        // Without a GT nothing tells the calls.
        let alone = "1\t400\t.\tA\tG\t.\t.\t.\tGP\t0,1,1\t1,0,1\t0,1,1\t1,1,0\n";
        let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "alone", &(header + alone));
        for path in [vcf, bcf] {
            for hard in [false, true] {
                let source = VariantCalls::open(&path).expect("open");
                let mut source = if hard { source.hard_calls() } else { source };
                let err = counted(&mut source, None, 100).expect_err("a GP alone").to_string();
                assert!(err.contains("1:400") && err.contains(NO_FIELDS), "{err}");
            }
        }
    }

    /// A VCF and a BCF of the same records give the same dosages, or both refuse them, whatever GT, DS
    /// and GP they have, on X as on an autosome.
    #[test]
    fn a_bcf_gives_the_dosages_of_the_same_vcf() {
        let mut state = 0x5eed_0bcf_u64;
        let mut draw = |below: usize| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 33) as usize % below
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut read, mut refused, mut dosed) = (0, 0, 0);
        for _ in 0..1_500 {
            let (chrom, pos) = [("1", 100), ("X", 1_000_100), ("X", 5_000_100), ("MT", 100)][draw(4)];
            let alts = 1 + draw(3);
            let format = ["GT:DS", "GT:GP", "GT:DS:GP", "DS", "GP", "DS:GP", "DS:GT", "GP:GT:DS"][draw(8)];
            // Now and then a value that no such field has.
            let odd = draw(8) == 0;
            let columns: Vec<String> = (0..5)
                .map(|_| {
                    let ploidy = [2, 2, 2, 2, 1][draw(5)];
                    let values = format.split(':').map(|key| match (key, draw(8)) {
                        (_, 0) => ".".to_string(),
                        ("GT", 1) => ["./.", "0/.", "0/1/1", "0|0"][draw(4)].to_string(),
                        ("GT", _) => (0..ploidy).map(|_| draw(alts + 1).to_string()).collect::<Vec<_>>().join("/"),
                        ("DS", _) => {
                            let mut part = || match draw(if odd { 12 } else { 11 }) {
                                0 => ".".to_string(),
                                11 => ["-0.5", "1.7", "2.5"][draw(3)].to_string(),
                                _ => format!("{:.3}", draw(1_000) as f64 / 1e3 * f64::from(ploidy) / alts as f64),
                            };
                            (0..alts).map(|_| part()).collect::<Vec<_>>().join(",")
                        }
                        _ => {
                            let genotypes = if ploidy == 1 { alts + 1 } else { (alts + 1) * (alts + 2) / 2 };
                            let sure = draw(genotypes);
                            let part = |place: usize| if place == sure { "0.75" } else if place == (sure + 1) % genotypes { "0.25" } else { "0" };
                            let mut parts: Vec<&str> = (0..genotypes).map(part).collect();
                            if odd && draw(4) == 0 {
                                parts[0] = ["30", "-1", "."][draw(3)];
                            }
                            parts.join(",")
                        }
                    });
                    values.collect::<Vec<_>>().join(":")
                })
                .collect();
            let line = format!("{chrom}\t{pos}\t.\tA\t{}\t.\t.\t.\t{format}\t{}\n", ["G", "G,T", "G,T,C"][alts - 1], columns.join("\t"));
            let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "one", &(header(&["1", "X", "MT"], 5) + &line));
            let [of_vcf, of_bcf] = [vcf, bcf].map(|path| counted(&mut VariantCalls::open(&path).expect("open"), None, 1 << 20));
            match (of_vcf, of_bcf) {
                (Ok(of_vcf), Ok(of_bcf)) => {
                    assert_eq!(of_vcf, of_bcf, "{line}");
                    read += 1;
                    dosed += usize::from(of_vcf.iter().flat_map(|row| &row.3).flatten().any(|dose| dose % 1_000_000_000 != 0));
                }
                (Err(_), Err(_)) => refused += 1,
                (of_vcf, of_bcf) => panic!("{line}: {of_vcf:?}, but {of_bcf:?}"),
            }
        }
        assert!(read > 300 && refused > 30 && dosed > 300, "{read} read, {refused} refused, {dosed} with dosages");
    }

    /// A gVCF of three people on `chrom`, and the bases of its genome. P1 has reads everywhere, P2 none
    /// in the first block, and P3 has a copy of an ALT that the second does not name.
    fn blocks_on(chrom: &str) -> (String, String) {
        let fields = "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n\
                      ##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n#CHROM";
        let text = header(&[chrom, "22"], 3).replace("#CHROM", fields)
            + &format!(
                "{chrom}\t100\t.\tAC\t<NON_REF>\t.\t.\tEND=199\tGT:DP\t0/0:9\t0/0:0\t0/0:9\n\
                 {chrom}\t150\t.\tC\tT,<NON_REF>\t.\t.\t.\tGT:DP\t0/1:9\t0/0:9\t1/1:9\n\
                 {chrom}\t160\t.\tT\t.\t.\t.\tEND=170\tGT:DP\t0/0:9\t0/0:9\t0/1:9\n\
                 {chrom}\t200\t.\tG\tA\t.\t.\t.\tGT:DP\t0/0:9\t0/1:9\t./.:0\n\
                 {chrom}\t201\t.\tT\t<*>\t.\t.\tEND=300\tGT:DP\t0/0:9\t0/0:9\t0/0:9\n\
                 22\t250\t.\tT\t<DEL>\t.\t.\tEND=300\tGT:DP\t0/0:9\t0/0:9\t0/0:9\n"
            );
        let mut bases = vec![b'T'; 400];
        for (position, base) in [(100, b'A'), (101, b'C'), (120, b'C'), (150, b'C'), (165, b'N'), (199, b'G'), (200, b'G'), (300, b'A')] {
            bases[position - 1] = base;
        }
        (text, String::from_utf8(bases).expect("bases"))
    }

    /// A block's calls hold at the wanted positions inside it, but not at one with a record of its
    /// own, inside the REF or past the END. Without a base from the genome the position is told.
    #[test]
    fn a_block_gives_its_calls_at_the_positions_inside_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (text, bases) = blocks_on("21");
        let genome = dir.path().join("genome.fa");
        std::fs::write(&genome, format!(">chr21\n{bases}\n>chr22\n{bases}\n")).expect("write");
        let on = |positions: &[u32]| -> Vec<(Chrom, u32)> { positions.iter().map(|&position| (Chrom::parse("21"), position)).collect() };
        let wanted: Positions = on(&[50, 101, 120, 150, 165, 166, 199, 200, 300, 301]).into_iter().chain([(Chrom::parse("22"), 260)]).collect();
        let (own, some) = (|row: &Told| (row.1, row.2.clone(), row.3.clone(), row.5.clone()), Some);
        let row = |position: u32, first: &str, second: &str, calls: [Option<u8>; 3]| (position, first.to_string(), second.to_string(), calls.to_vec());
        let first = [some(0), None, some(0)];
        let expected = [
            row(120, "C", ".", first),
            row(150, "C", "T", [some(1), some(0), some(2)]),
            row(150, "C", "<NON_REF>", [some(0); 3]),
            // Two blocks cover it.
            row(166, "T", ".", first),
            row(166, "T", ".", [some(0), some(0), None]),
            row(199, "G", ".", first),
            row(200, "G", "A", [some(0), some(1), None]),
            row(300, "A", ".", [some(0); 3]),
        ];
        let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "blocks", &text);
        for path in [vcf, bcf] {
            for budget in [1, 1 << 20] {
                let mut source = VariantCalls::open(&path).expect("open").with_reference(&genome).expect("genome");
                for pass in ["whole", "by kept places"] {
                    let rows = told(&mut source, Some(&wanted), budget).expect("read");
                    assert_eq!(rows.iter().map(own).collect::<Vec<_>>(), expected, "{pass}, {}", path.display());
                    // The ALTs of one record share its number, and no other rows do.
                    assert!(rows.windows(2).all(|pair| (pair[0].4 == pair[1].4) == (pair[0].1 == 150 && pair[1].1 == 150)));
                    assert_eq!(source.in_blocks(), Some(&on(&[165]).into_iter().collect()), "{pass}");
                    source.loci().expect("loci");
                }
            }
            let mut source = VariantCalls::open(&path).expect("open");
            let rows = told(&mut source, Some(&wanted), 100).expect("read");
            assert_eq!(rows.iter().map(|row| row.1).collect::<Vec<_>>(), [150, 150, 200]);
            assert_eq!(source.in_blocks(), Some(&on(&[120, 165, 166, 199, 300]).into_iter().collect()));
            let mut source = source.with_unknown_bases();
            let rows = told(&mut source, Some(&wanted), 100).expect("read");
            let unknown = [
                row(120, "N", ".", first),
                row(150, "C", "T", [some(1), some(0), some(2)]),
                row(150, "C", "<NON_REF>", [some(0); 3]),
                row(165, "N", ".", first),
                row(165, "N", ".", [some(0), some(0), None]),
                row(166, "N", ".", first),
                row(166, "N", ".", [some(0), some(0), None]),
                row(199, "N", ".", first),
                row(200, "G", "A", [some(0), some(1), None]),
                row(300, "N", ".", [some(0); 3]),
            ];
            assert_eq!(rows.iter().map(own).collect::<Vec<_>>(), unknown);
            assert_eq!(source.in_blocks(), Some(&Positions::default()));
            // Hard calls name each ALT as the file does, and tell of no block.
            let mut source = source.hard_calls();
            let rows = told(&mut source, Some(&wanted), 100).expect("read");
            assert_eq!(rows.iter().map(|row| row.1).collect::<Vec<_>>(), [150, 150, 200]);
            assert_eq!(source.in_blocks(), Some(&Positions::default()));

            let other = dir.path().join("other.fa");
            std::fs::write(&other, format!(">21\n{}\n", bases.to_lowercase().replacen('a', "g", 1))).expect("write");
            let mut source = VariantCalls::open(&path).expect("open").with_reference(&other).expect("genome");
            let refused = told(&mut source, Some(&wanted), 100).expect_err("another genome").to_string();
            assert!(refused.contains("has G at 21:100, where the input has A"), "{refused}");
        }
    }

    /// The calls of a record that failed a filter count like any others or, when asked for, are
    /// missing, in all of a block too. Either way the filters are counted at each position given.
    #[test]
    fn calls_that_failed_a_filter_are_counted_or_missing() {
        let fields = "##FILTER=<ID=q10,Description=\"Quality below 10\">\n\
                      ##FILTER=<ID=s50,Description=\"Less than half of the samples have data\">\n\
                      ##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n#CHROM";
        let text = header(&["1"], 2).replace("#CHROM", fields)
            + "1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\t1/1\n\
               1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n\
               1\t300\t.\tA\tG\t.\tq10\t.\tGT:DS:GP\t0/1:0.5:0.5,0.5,0\t1/1:2:0,0,1\n\
               1\t400\t.\tA\tG,T\t.\tq10;s50\t.\tGT\t0/1\t1/2\n\
               1\t500\t.\tA\t<NON_REF>\t.\ts50\tEND=520\tGT\t0/0\t0/0\n\
               1\t600\t.\tA\tG\t.\tq10\t.\tGT\t0/0\t0/0\n";
        let dir = tempfile::tempdir().expect("tempdir");
        let genome = dir.path().join("genome.fa");
        std::fs::write(&genome, format!(">1\n{}A{}\n", "C".repeat(499), "C".repeat(200))).expect("write");
        let wanted: Positions = [100, 200, 300, 400, 500, 510].map(|position| (Chrom::parse("1"), position)).into_iter().collect();
        let failed: FailedFilters =
            serde_json::from_str(r#"{"failed_filter_records": 4, "failed_filters": {"q10": 2, "s50": 3}}"#).expect("filters");
        let (none, copy) = ([None; 2], 1_000_000_000);
        let (vcf, bcf) = write_vcf_and_bcf(dir.path(), "people", &text);
        for path in [vcf, bcf] {
            for budget in [1, 1 << 20] {
                let open = || VariantCalls::open(&path).expect("open").with_reference(&genome).expect("genome");
                let calls = |source: &mut VariantCalls| -> Vec<(u32, Vec<Option<i32>>)> {
                    let rows = counted(source, Some(&wanted), budget).expect("read");
                    rows.into_iter().map(|row| (row.1, row.3)).collect()
                };
                let passed = [(100, vec![Some(copy), Some(2 * copy)]), (200, vec![Some(copy), Some(2 * copy)])];
                let others = [
                    (300, vec![Some(copy / 2), Some(2 * copy)]),
                    (400, vec![Some(copy), Some(copy)]),
                    (400, vec![Some(0), Some(copy)]),
                    (500, vec![Some(0); 2]),
                    (510, vec![Some(0); 2]),
                ];
                let mut source = open();
                assert_eq!(calls(&mut source), [&passed[..], &others].concat(), "{}", path.display());
                assert_eq!(source.failed_filters(), Some(&failed));
                let missing = others.map(|(position, _)| (position, none.to_vec()));
                let mut source = open().failed_calls_missing(true);
                assert_eq!(calls(&mut source), [&passed[..], &missing].concat(), "{}", path.display());
                assert_eq!(source.failed_filters(), Some(&failed));
            }
        }
    }

    /// The contig lengths of the headers tell the build, and files of two builds are refused.
    #[test]
    fn headers_tell_the_build() {
        let dir = tempfile::tempdir().expect("tempdir");
        let write = |name: &str, chrom: &str, length: u32| {
            let line = format!("##contig=<ID={chrom}>");
            let text = header(&[chrom], 1).replace(&line, &format!("##contig=<ID={chrom},length={length}>"));
            std::fs::write(dir.path().join(name), text + &format!("{chrom}\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n")).expect("write");
        };
        let build = || VariantCalls::open(dir.path()).map(|source| source.build());
        for (length, expected) in [(249_250_621, Some(Build::Grch37)), (248_956_422, Some(Build::Grch38)), (1_000, None)] {
            write("a.vcf", "chr1", length);
            assert_eq!(build().expect("open"), expected);
        }
        // The first file does not tell, and the second does.
        write("b.vcf", "chr2", 243_199_373);
        assert_eq!(build().expect("open"), Some(Build::Grch37));
        write("a.vcf", "chr1", 248_956_422);
        let refused = build().expect_err("two builds").to_string();
        for said in ["b.vcf': its contig lengths are those of GRCh37", "a.vcf' has those of GRCh38"] {
            assert!(refused.contains(said), "{refused}");
        }
    }

    /// A block far ahead of a wanted position is found by the kept places, among shorter ones that lie
    /// inside it, in a small part of the file.
    #[test]
    fn kept_places_lead_to_a_block_from_far_ahead() {
        let fields = "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n#CHROM";
        let mut text = header(&["1", "2"], 1).replace("#CHROM", fields);
        let mut long = Vec::new();
        for chrom in ["1", "2"] {
            for block in 0..40_000 {
                let start = 1 + 10 * block;
                // The long ones hold ten thousand short ones each.
                let end = if block % 20_000 == 5_000 { start + 100_000 } else { start + 5 };
                text.push_str(&format!("{chrom}\t{start}\t.\tT\t<NON_REF>\t.\t.\tEND={end}\tGT\t0/0\n"));
                if end - start > 5 {
                    long.push((Chrom::parse(chrom), end - 2));
                }
            }
        }
        assert_eq!(long.len(), 4);
        let dir = tempfile::tempdir().expect("tempdir");
        let genome = dir.path().join("genome.fa");
        std::fs::write(&genome, format!(">1\n{0}\n>2\n{0}\n", "T".repeat(500_000))).expect("write");
        for (name, bytes) in [("c.vcf", text.clone().into_bytes()), ("c.vcf.gz", compress(text.as_bytes(), 60_000))] {
            let path = dir.path().join(name);
            let len = bytes.len() as u64;
            std::fs::write(&path, bytes).expect("write");
            let mut source = VariantCalls::open(&path).expect("open").with_reference(&genome).expect("genome");
            let wanted: Positions = long.iter().cloned().collect();
            let whole = told(&mut source, Some(&wanted), 100).expect("read");
            assert_eq!(whole.iter().map(|row| (Chrom::parse(&row.0), row.1)).collect::<Vec<_>>(), long, "{name}");
            assert!(source.loci().expect("loci").iter().all(|run| run.1.len() == 40_000), "{name}");
            assert_eq!(told(&mut source, Some(&wanted), 100).expect("read"), whole, "{name}");
            let marks = source.files[0].1.as_ref().expect("places");
            let one: Positions = [(Chrom::parse("1"), 7)].into_iter().collect();
            let read = |wanted: &Positions| -> u64 {
                let stretches = marks.stretches(wanted, Place { block: len, within: 0 });
                stretches.iter().map(|stretch| stretch.end.block - stretch.start.block).sum()
            };
            assert!(read(&one) * 5 < len && read(&wanted) < len * 3 / 4, "{name}: {} and {} of {len} bytes", read(&one), read(&wanted));
        }
    }

    /// Codes and dosages held together all come out as dosages, in their order.
    #[test]
    fn rows_of_codes_become_dosages_beside_a_row_that_has_them() {
        // Six people: 0, missing, 1, 2, 1 and 0 copies.
        let codes = Rows { codes: vec![0b11_10_01_00, 0b00_10, 0, 0, 0, 0, 0, 0], ..Rows::default() };
        let digits: Vec<i32> = [0, 1, 1, 2, 1, 0].iter().map(|&code| DOSES[[0, 2, 3][code]] / 2).collect();
        let dosed = Rows { digits: digits.clone(), dosed: true, ..Rows::default() };
        let of_codes = [0, 1, 2, 3, 2, 0].map(|code| DOSES[code]);
        let mut held = Rows::default();
        held.push(&codes, 0, 6);
        assert!(!held.dosed && held.codes == codes.codes);
        held.push(&dosed, 0, 6);
        held.push(&codes, 0, 6);
        assert!(held.dosed && held.codes.is_empty());
        assert_eq!(held.digits, [&of_codes[..], &digits, &of_codes].concat());
    }

    /// An allele number past the record's last is refused for whichever person has it, and is an ALT's
    /// where the record lists it.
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
                let err = gt_calls(text.as_bytes(), 0, 1, shape(alts), &mut row, &mut 0).expect_err("VCF");
                assert_eq!(err, format!("'0/2' {UNLISTED}"));
                let err = series_calls(&series, 1, shape(alts), &mut row, &mut 0).expect_err("BCF");
                assert_eq!(err, format!("the GT of person {} {UNLISTED}", person + 1));
            }
            let mut rows = [[0; PEOPLE.div_ceil(4)]; 2];
            assert_eq!(gt_calls(text.as_bytes(), 0, 2, shape(2), &mut rows[0], &mut 0), Ok(PEOPLE));
            series_calls(&series, 2, shape(2), &mut rows[1], &mut 0).expect("BCF");
            let mut expected = [0; PEOPLE.div_ceil(4)];
            set_code(&mut expected, person, COPIES[1]);
            assert_eq!(rows, [expected; 2], "{person}");
        }
    }

    /// A call of three alleles is left missing and counted, unless one of them is missing anyway.
    #[test]
    fn a_call_of_too_many_alleles_is_counted() {
        let shape = Shape { alts: 1, people: 5, haploid: false };
        let expected = [BEYOND & 3 | COPIES[1] << 2 | MISSING << 4 | COPIES[2] << 6, MISSING];
        for (gt, columns) in [(0, "0/1/1\t0/1\t./1/1\t1\t0|0|0"), (1, "7:0/1/1\t7:0/1\t7:./1/1\t7:1\t7:0|0|0")] {
            let (mut row, mut beyond) = ([0; 2], 0);
            assert_eq!(gt_calls(columns.as_bytes(), gt, 1, shape, &mut row, &mut beyond), Ok(5));
            assert_eq!((row, beyond), (expected, 2), "{columns}");
        }
        // Twice the allele's number and two, and 0x81 where the person has no more alleles.
        let values = [2, 4, 4, 2, 4, 0x81, 0, 4, 4, 4, 0x81, 0x81, 2, 3, 3];
        let series = GenotypeSeries::of(Series { kind: 1, len: 3, values: &values }, 5).expect("a GT series");
        let (mut row, mut beyond) = ([0; 2], 0);
        series_calls(&series, 1, shape, &mut row, &mut beyond).expect("BCF");
        assert_eq!((row, beyond), (expected, 2));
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
            (line("23", "9", "0/1\t0/0") + &line("25", "5", "0/1\t0/0"), "bcftools sort does, with a PAR on a contig of its own"),
            (line("1", "5", "0/x\t0/0"), "1:5: '0/x' is not a genotype"),
            (line("1", "5", "0/1\t2/2"), "1:5: '2/2' names an allele that the record does not list"),
            (line("1", "five", "0/1\t0/0"), "'five' on 1 is not a position"),
            (good.clone() + "1\t6\n" + &good, "a line is not a record"),
            (good.clone() + "1\t6\t.\tA\tG\t.\t.\t.\tGT\t0/1", "it stops after 10 of 11 columns"),
        ] {
            std::fs::write(&path, header(&["1", "2", "23", "25"], 2) + &records).expect("write");
            let err = told(&mut VariantCalls::open(&path).expect("open").hard_calls(), None, 1 << 20).expect_err(problem);
            let err = err.to_string();
            let expected = problem.trim_start_matches("it ");
            assert!(err.contains(expected) && err.contains("bad.vcf"), "{err}");
        }
        std::fs::write(&path, header(&["1"], 0)).expect("write");
        assert!(VariantCalls::open(&path).is_err_and(|err| err.to_string().contains("no people")));
    }
}
