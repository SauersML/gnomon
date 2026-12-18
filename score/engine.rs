//! Scores the genotypes of a [`CallSource`]: every score's variants, added to every scored person.
//!
//! The source gives the rows at the weights' positions in batches of whole sites, small or large. They
//! go into pieces that bound what planning them takes. That packs the scored people's calls, unless
//! everyone is scored and a batch is a piece as it is. Other threads match the piece to its weights
//! ([`Join`]) and plan its rows: a row whose calls are mostly alike is walked ([`Walk`]), any other goes
//! to the blocks of lanes it has weights in ([`Tables`]), so a row costs nothing in the scores that lack
//! it. Meanwhile the source reads on.
//!
//! The scoring is split one of two ways ([`Split`]). With few cells, each worker scores whole pieces
//! into cells of its own, and the copies are added at the end. With many, there is one set of cells,
//! and the workers share each piece by people and by block. Cells are integers that add with wrapping
//! arithmetic, so every way gives the same bits.
//!
//! Dosages take the same way, but for the kernel: a score's rows are multiplied by their weights.

use crate::calls::{Alleles, CallSource, Calls, Chrom, SiteBatch, Unit};
use crate::pipeline_error::PipelineError;
use crate::score::columns::{Columns, LaneTerm};
use crate::score::doses::{DoseTerm, Limbs, MISSING, add_doses};
use crate::score::join::{Counts, Found, Join, Joined, Term};
use crate::score::kernel::{
    GROUP_ROWS, RowTerms, Scratch, WORD_CALLS, add_rows, for_each_other, sample_codes, unpack,
};
use crate::score::budget::{MemoryBudget, format_bytes, thread_stack_bytes};
use crate::score::unmatched::Rows;
use crate::score::weights::{Factor, Weight};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// People one table job scores: enough that building the tables is a small part of it.
const JOB_PEOPLE: usize = 8192;
/// The most cell bytes the workers' own copies may take together before they share one.
const OWN_CELL_BYTES: usize = 256 << 20;
/// Bytes of a piece that one worker scores, which should stay in its cache until then.
const OWN_PIECE_BYTES: usize = 4 << 20;
/// Bytes of a piece the workers share.
const SHARED_PIECE_BYTES: usize = 32 << 20;
/// Bytes of calls the source gives at once.
const SOURCE_BYTES: usize = 64 << 20;
const MAX_PIECE_ROWS: usize = 4096;
/// Bytes of calls that are worth a thread to pack.
const PACK_BYTES: usize = 256 << 10;
/// A batch with this share of a piece's bytes starts one, and then need not be copied.
const PIECE_SHARE: usize = 8;
/// Cell bytes a walk job covers, so that they stay in a core's cache while rows pass over them.
const WALK_CELL_BYTES: usize = 512 << 10;

/// Which kernel scores each row. A run decides row by row; tests and benchmarks force one, which
/// can alter how fast a score is reached but never its value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dispatch {
    #[default]
    Decide,
    /// Four-row tables over everyone.
    Dense,
    /// A walk over the people whose call differs from the row's usual one.
    Sparse,
}

/// How the workers divide a run. A run decides from its size; tests and benchmarks force one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Split {
    #[default]
    Decide,
    /// Whole pieces each, into cells of their own.
    Rows,
    /// Every piece together, by people and block, into one set of cells.
    People,
}

// ------------ the scored people's calls

/// Where the scored people sit in a stored row.
struct Cohort {
    count: usize,
    /// The first stored byte that holds a scored person.
    start: usize,
    pick: Pick,
}

enum Pick {
    /// Everyone, in stored order.
    Everyone,
    /// The bytes that hold a kept person.
    Kept(Vec<KeptByte>),
}

/// A stored byte, and which of its four people are kept.
struct KeptByte {
    at: u32,
    keep: u8,
}

/// `COMPRESS[keep][byte]` = the calls of the people in `keep`, moved together.
static COMPRESS: [[u8; 256]; 16] = compress_table();

const fn compress_table() -> [[u8; 256]; 16] {
    let mut table = [[0u8; 256]; 16];
    let mut keep = 0;
    while keep < 16 {
        let mut calls = 0;
        while calls < 256 {
            let (mut out, mut filled, mut slot) = (0usize, 0usize, 0usize);
            while slot < 4 {
                if (keep >> slot) & 1 == 1 {
                    out |= ((calls >> (2 * slot)) & 3) << filled;
                    filled += 2;
                }
                slot += 1;
            }
            table[keep][calls] = out as u8;
            calls += 1;
        }
        keep += 1;
    }
    table
}

impl Cohort {
    /// Copies the dosages of the scored people from `all` to `kept`.
    fn gather(&self, all: &[i32], kept: &mut [i32]) {
        match &self.pick {
            Pick::Everyone => kept.copy_from_slice(all),
            Pick::Kept(bytes) => {
                let people = bytes.iter().flat_map(|byte| {
                    let first = 4 * (self.start + byte.at as usize);
                    (0..4).filter(move |person| byte.keep >> person & 1 == 1).map(move |person| first + person)
                });
                for (kept, person) in kept.iter_mut().zip(people) {
                    *kept = all[person];
                }
            }
        }
    }

    fn everyone(people: usize) -> Self {
        Self { count: people, start: 0, pick: Pick::Everyone }
    }

    /// The people kept, by their places in a stored row, ascending.
    fn of(people: &[u32]) -> Self {
        let start = people.first().map_or(0, |first| first / 4);
        let mut bytes: Vec<KeptByte> = Vec::new();
        for person in people {
            let at = person / 4 - start;
            if bytes.last().is_none_or(|last| last.at != at) {
                bytes.push(KeptByte { at, keep: 0 });
            }
            if let Some(last) = bytes.last_mut() {
                last.keep |= 1 << (person % 4);
            }
        }
        Self { count: people.len(), start: start as usize, pick: Pick::Kept(bytes) }
    }

    /// Bytes of a packed row: whole words.
    fn row_bytes(&self) -> usize {
        self.count.div_ceil(WORD_CALLS) * 8
    }

    /// Packs the scored people's calls from `stored`, the row's bytes from `start`. What is past the
    /// last person is zero.
    fn pack(&self, stored: &[u8], out: &mut [u8]) {
        match &self.pick {
            Pick::Everyone => {
                let used = self.count.div_ceil(4);
                out[..used].copy_from_slice(&stored[..used]);
                out[used..].fill(0);
                if self.count % 4 != 0 {
                    out[used - 1] &= (1 << (2 * (self.count % 4))) - 1;
                }
            }
            Pick::Kept(bytes) => {
                let mut words = out.as_chunks_mut::<8>().0.iter_mut();
                let (mut word, mut filled) = (0u64, 0u32);
                for kept in bytes {
                    let calls = u64::from(COMPRESS[usize::from(kept.keep & 15)][usize::from(stored[kept.at as usize])]);
                    let taken = 2 * kept.keep.count_ones();
                    word |= calls << filled;
                    filled += taken;
                    if filled >= 64 {
                        if let Some(out) = words.next() {
                            *out = word.to_le_bytes();
                        }
                        filled -= 64;
                        word = calls >> (taken - filled);
                    }
                }
                if let Some(out) = words.next() {
                    *out = word.to_le_bytes();
                }
            }
        }
    }
}

// ------------ pieces

/// Some sites of a batch: their packed calls and how each row is scored. Reused from piece to piece.
struct Piece<const W: usize> {
    /// Its place among all pieces.
    index: usize,
    /// The weights at its positions and at those before it that the last piece did not have.
    weights: u64,
    /// What its rows and their weights take when planned, at most.
    takes: usize,
    sites: SiteBatch<'static>,
    /// Packed calls, a slot each: the piece's rows, then those the join makes of them.
    calls: Vec<u8>,
    tables: Tables<W>,
    walks: Vec<Walk>,
    walk_terms: Vec<WalkTerm>,
    /// Instead of all those, the dosages of the piece's rows and of those made of them, and what
    /// they add.
    digits: Vec<i32>,
    dose_terms: Vec<DoseTerm>,
    dosed: Vec<Dosed>,
    /// Over every piece since it was taken.
    tally: Tally,
}

/// The rows of dosages that add to one band of a score.
struct Dosed {
    score: usize,
    band: usize,
    terms: Range<usize>,
    /// The rows whose missing dosages count for the score and that have some.
    lacking: Vec<u32>,
}

/// The rows of a piece that tables score. A block is `W` neighboring lanes; each row takes a place
/// in every block it has weights in, and the places of one block lie together.
struct Tables<const W: usize> {
    /// Each place's slot of the piece, ascending within a block.
    rows: Vec<u32>,
    terms: Vec<RowTerms<W>>,
    /// How many variants of the lane's score a missing call lacks: a row made of a site's REF stands
    /// for each of its variants.
    counted: Vec<[i64; W]>,
    passes: Vec<Pass>,
    /// The blocks that hold rows, and the passes over each.
    blocks: Vec<(usize, Range<usize>)>,
    /// For each block of the run: the last slot seen with weights in it, and the place its next
    /// row takes.
    last: Vec<u32>,
    next: Vec<usize>,
}

/// Rows whose sums and missing counts fit one lane together, the count in the low bits.
struct Pass {
    places: Range<usize>,
    count_bits: u32,
}

/// A row scored by giving each person whose call is not the usual one the difference it makes.
struct Walk {
    slot: u32,
    usual: u8,
    terms: Range<usize>,
}

/// What each call adds to one lane, and to its score's missing count, beyond the usual call, which
/// the tally gives everyone.
struct WalkTerm {
    lane: u32,
    score: u32,
    adds: [i64; 4],
    counts: [u32; 4],
}

/// What every person gains beside the cells: the usual calls of the rows, or their code 00 where
/// tables score them.
struct Tally {
    lanes: Vec<i64>,
    counts: Vec<u32>,
}

impl Tally {
    fn new(columns: &Columns) -> Self {
        Self { lanes: vec![0; columns.lanes()], counts: vec![0; columns.scores()] }
    }

    fn absorb(&mut self, other: &mut Self) {
        for (into, from) in self.lanes.iter_mut().zip(&mut other.lanes) {
            *into = into.wrapping_add(std::mem::take(from));
        }
        for (into, from) in self.counts.iter_mut().zip(&mut other.counts) {
            *into = into.wrapping_add(std::mem::take(from));
        }
    }

    /// Gives everyone the `usual` call of a row in one lane, and returns what the others differ by.
    fn center(&mut self, term: &LaneTerm, usual: usize) -> WalkTerm {
        let counts = [0, u32::from(term.counts), 0, 0];
        let lane = &mut self.lanes[term.lane as usize];
        *lane = lane.wrapping_add(term.adds[usual]);
        self.counts[term.score as usize] += counts[usual];
        WalkTerm {
            lane: term.lane,
            score: term.score,
            adds: term.adds.map(|add| add.wrapping_sub(term.adds[usual])),
            counts: counts.map(|count| count.wrapping_sub(counts[usual])),
        }
    }
}

/// The bits the largest of `counts` takes.
fn count_bits(counts: &[u64]) -> u32 {
    counts.iter().map(|count| u64::BITS - count.leading_zeros()).max().unwrap_or(0)
}

/// Makes `values` hold `len` times `value`, in no more room than that takes or was there.
fn renew<T: Clone>(values: &mut Vec<T>, len: usize, value: T) {
    values.clear();
    values.reserve_exact(len);
    values.resize(len, value);
}

/// Makes room for `more` values: for as many again as there are, though for no more than `most` in all
/// unless they need it.
fn widen<T>(values: &mut Vec<T>, more: usize, most: usize) {
    let (len, needed) = (values.len(), values.len() + more);
    if needed > values.capacity() {
        values.reserve_exact((2 * len).min(most).max(needed) - len);
    }
}

impl<const W: usize> Piece<W> {
    fn new(columns: &Columns) -> Self {
        Self {
            index: 0,
            weights: 0,
            takes: 0,
            sites: SiteBatch {
                chrom: Chrom::Number(0),
                pos: Vec::new(),
                alleles: Alleles::default(),
                record: Vec::new(),
                declared: Vec::new(),
                calls: Calls::Hard { bytes: Default::default(), stride: 0 },
            },
            calls: Vec::new(),
            tables: Tables::new(columns.lanes()),
            walks: Vec::new(),
            walk_terms: Vec::new(),
            digits: Vec::new(),
            dose_terms: Vec::new(),
            dosed: Vec::new(),
            tally: Tally::new(columns),
        }
    }

    /// The bytes its buffers have room for.
    fn room(&self) -> usize {
        self.calls.capacity()
            + self.tables.room()
            + self.walks.capacity() * size_of::<Walk>()
            + self.walk_terms.capacity() * size_of::<WalkTerm>()
            + self.digits.capacity() * size_of::<i32>()
            + self.dose_terms.capacity() * size_of::<DoseTerm>()
    }

    /// Lets go of its rows, to hold others at `index`.
    fn clear(&mut self, index: usize) {
        (self.index, self.weights, self.takes) = (index, 0, 0);
        self.sites.pos.clear();
        self.sites.record.clear();
        self.sites.declared.clear();
        self.sites.alleles = Alleles::default();
        self.calls.clear();
        self.digits.clear();
    }

    /// Whether the rows of `batch` are to follow its own, in a piece of at most `bytes`.
    fn goes_on(&self, batch: &SiteBatch<'_>, bytes: usize) -> bool {
        let (dosed, takes) = match &batch.calls {
            Calls::Hard { bytes, .. } => (false, bytes.len()),
            Calls::Dosed { digits } => (true, size_of_val(&digits[..])),
        };
        takes < bytes / PIECE_SHARE && self.sites.chrom == batch.chrom && self.digits.is_empty() != dosed
    }

    /// Finds the sites of `batch` from row `start` on that it has room for, so that it takes no more than
    /// `bytes`, unless its one site does, and counts the weights at their positions and before them.
    /// `weights` are those from there on, and `cost` what one of them takes when planned.
    fn fit(
        &mut self,
        batch: &SiteBatch<'_>,
        start: usize,
        weights: &[Weight],
        [row_bytes, cost, bytes]: [usize; 3],
    ) -> (Range<usize>, usize) {
        let chromosome = batch.chrom.number();
        let (mut end, mut passed) = (start, 0usize);
        for site in batch.pos[start..].chunk_by(|a, b| a == b) {
            let here = chromosome.map_or(0, |chromosome| {
                let key = (chromosome, site[0]);
                weights[passed..].iter().take_while(|weight| weight.key() <= key).count()
            });
            // The join may make a row of each of the site's, and one more, and as many again for the
            // unlike copies.
            let unlike = weights[passed..passed + here].iter().any(|weight| weight.factor == Factor::Unlike);
            let rows = (1 + usize::from(unlike)) * if site.len() > 1 { 2 * site.len() + 1 } else { 1 };
            let takes = rows * row_bytes + here * cost;
            let held = self.sites.len() + end - start;
            if held > 0 && (self.takes + takes > bytes || held + site.len() > MAX_PIECE_ROWS) {
                break;
            }
            (end, passed) = (end + site.len(), passed + here);
            self.takes += takes;
        }
        self.weights += passed as u64;
        (start..end, passed)
    }

    /// Adds the `rows` of `batch`, with the calls of `cohort` alone, out of `people`. A batch that is all
    /// its own and everyone's is not copied. The calls take `bytes` at most.
    fn take(&mut self, batch: &mut SiteBatch<'_>, rows: Range<usize>, cohort: &Cohort, people: usize, bytes: usize) {
        let whole = self.sites.is_empty() && rows.len() == batch.len() && matches!(cohort.pick, Pick::Everyone);
        match &mut batch.calls {
            Calls::Hard { bytes: Cow::Owned(codes), stride } if whole && *stride == cohort.row_bytes() => {
                self.calls = std::mem::take(codes);
            }
            Calls::Dosed { digits: Cow::Owned(digits) } if whole => self.digits = std::mem::take(digits),
            Calls::Hard { bytes: codes, stride } => {
                let (held, row_bytes) = (self.calls.len(), cohort.row_bytes());
                widen(&mut self.calls, rows.len() * row_bytes, bytes);
                self.calls.resize(held + rows.len() * row_bytes, 0);
                self.calls[held..]
                    .par_chunks_exact_mut(row_bytes)
                    .zip(codes[rows.start * *stride..rows.end * *stride].par_chunks_exact(*stride))
                    .with_min_len(PACK_BYTES / *stride + 1)
                    .for_each(|(packed, stored)| cohort.pack(&stored[cohort.start..], packed));
            }
            Calls::Dosed { digits } => {
                let held = self.digits.len();
                widen(&mut self.digits, rows.len() * cohort.count, bytes / size_of::<i32>());
                self.digits.resize(held + rows.len() * cohort.count, 0);
                self.digits[held..]
                    .par_chunks_exact_mut(cohort.count)
                    .zip(digits[rows.start * people..rows.end * people].par_chunks_exact(people))
                    .with_min_len(PACK_BYTES / (people * size_of::<i32>()) + 1)
                    .for_each(|(kept, all)| cohort.gather(all, kept));
            }
        }
        let sites = &mut self.sites;
        sites.chrom.clone_from(&batch.chrom);
        sites.pos.extend_from_slice(&batch.pos[rows.clone()]);
        sites.record.extend_from_slice(&batch.record[rows.clone()]);
        sites.declared.extend_from_slice(&batch.declared[rows.clone()]);
        for row in rows {
            let (first, second) = batch.alleles.get(row);
            sites.alleles.push(first, second);
        }
    }

    /// Matches the piece's rows to their weights and plans each: the rows the join makes, too.
    fn plan(&mut self, matches: &Matches<'_>, counts: &mut Counts, scorer: &Scorer<'_, W>) {
        self.sites.calls = if self.digits.is_empty() {
            Calls::Hard { bytes: std::mem::take(&mut self.calls).into(), stride: scorer.row_bytes }
        } else {
            Calls::Dosed { digits: std::mem::take(&mut self.digits).into() }
        };
        let joined = matches.rows(self.index, &self.sites, counts);
        let nothing = Calls::Hard { bytes: Default::default(), stride: 0 };
        match std::mem::replace(&mut self.sites.calls, nothing) {
            Calls::Hard { bytes, .. } => self.calls = bytes.into_owned(),
            Calls::Dosed { digits } => self.digits = digits.into_owned(),
        }
        match &joined.made {
            Calls::Hard { bytes, .. } => {
                self.calls.reserve_exact(bytes.len());
                self.calls.extend_from_slice(bytes);
            }
            Calls::Dosed { digits } => {
                self.digits.reserve_exact(digits.len());
                self.digits.extend_from_slice(digits);
            }
        }
        self.walks.clear();
        self.walk_terms.clear();
        self.tables.clear();
        self.dose_terms.clear();
        self.dosed.clear();
        if !self.digits.is_empty() {
            return self.plan_doses(&joined.terms, scorer);
        }
        let mut terms = Vec::new();
        let mut tabled: Vec<&[Term]> = Vec::new();
        for row in joined.terms.chunk_by(|a, b| a.row == b.row) {
            scorer.lane_terms(row, &mut terms);
            if !self.walk(row[0].row, &terms, scorer) {
                self.tables.count(row[0].row, &terms);
                tabled.push(row);
            }
        }
        self.tables.make_places();
        for row in tabled {
            scorer.lane_terms(row, &mut terms);
            for term in &terms {
                self.tables.add(row[0].row, &self.tally.center(term, 0));
            }
        }
        self.tables.pack(|block, slot, terms, counted| {
            let first = self.walk_terms.len();
            for lane in 0..W {
                if counted[lane] != 0 || terms.iter().any(|code| code[lane] != 0) {
                    let at = block * W + lane;
                    self.walk_terms.push(WalkTerm {
                        lane: at as u32,
                        score: scorer.columns.lane_scores()[at],
                        adds: [0, terms[1][lane], terms[2][lane], terms[3][lane]],
                        counts: [0, counted[lane] as u32, 0, 0],
                    });
                }
            }
            self.walks.push(Walk { slot, usual: 0, terms: first..self.walk_terms.len() });
        });
    }

    /// Puts together the rows of dosages that add to each band of a score.
    fn plan_doses(&mut self, terms: &[Term], scorer: &Scorer<'_, W>) {
        // Whole stretches at a time, which vector registers compare.
        let lacks = |stretch: &[i32]| stretch.iter().fold(false, |lacks, &dosage| lacks | (dosage == MISSING));
        let lacks: Vec<bool> =
            self.digits.chunks_exact(scorer.people).map(|row| row.chunks(1024).any(lacks)).collect();
        let columns = scorer.columns;
        let mut placed: Vec<(usize, usize, &Term, i128)> = terms
            .iter()
            .map(|term| {
                let (band, weight) = columns.scaled(term);
                (term.column as usize, band, term, weight)
            })
            .collect();
        placed.sort_by_key(|&(score, band, ..)| (score, band));
        self.dose_terms.reserve_exact(placed.len());
        for of_band in placed.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let (score, band, ..) = of_band[0];
            let start = self.dose_terms.len();
            self.dose_terms.extend(of_band.iter().map(|&(_, _, term, weight)| DoseTerm {
                row: term.row,
                first: term.first,
                weight,
            }));
            let twice: i128 = of_band.iter().filter(|(_, _, term, _)| term.first).map(|&(.., weight)| weight).sum();
            let lanes = &mut self.tally.lanes[columns.band_lanes(score, band)];
            columns.add(score, band, twice * i128::from(columns.two()), lanes);
            let lacking =
                of_band.iter().map(|(_, _, term, _)| term).filter(|term| term.counts && lacks[term.row as usize]);
            self.dosed.push(Dosed {
                score,
                band,
                terms: start..self.dose_terms.len(),
                lacking: lacking.map(|term| term.row).collect(),
            });
        }
    }

    /// Plans a walk of the row at `slot` and returns true, unless tables score it faster.
    fn walk(&mut self, slot: u32, terms: &[LaneTerm], scorer: &Scorer<'_, W>) -> bool {
        let codes = sample_codes(&self.calls[slot as usize * scorer.row_bytes..][..scorer.row_bytes], scorer.people);
        let usual = (0..4).max_by_key(|&code| codes[code]).unwrap_or(0);
        let sampled: u64 = codes.iter().sum();
        let others = sampled - codes[usual];
        let block_of = |term: &LaneTerm| term.lane as usize / W;
        let blocks = 1 + terms.windows(2).filter(|pair| block_of(&pair[0]) != block_of(&pair[1])).count();
        if !scorer.walks(others as f64 / sampled as f64, terms.len(), blocks) {
            return false;
        }
        let first = self.walk_terms.len();
        self.walk_terms.extend(terms.iter().map(|term| self.tally.center(term, usual)));
        if others == 0 && sampled == scorer.people as u64 {
            self.walk_terms.truncate(first);
        } else {
            self.walks.push(Walk { slot, usual: usual as u8, terms: first..self.walk_terms.len() });
        }
        true
    }
}

/// The join, for threads that match pieces at once and finish them in any order.
struct Matches<'j> {
    join: &'j Join<'j>,
    unit: Unit,
    finds: Mutex<Finds>,
}

/// What the pieces before `next` found, and some after it: put together in order, they give every run
/// the same examples in its warnings.
struct Finds {
    found: Found,
    next: usize,
    later: BTreeMap<usize, Found>,
}

impl<'j> Matches<'j> {
    fn new(join: &'j Join<'j>, unit: Unit) -> Self {
        Self { join, unit, finds: Mutex::new(Finds { found: join.found(), next: 0, later: BTreeMap::new() }) }
    }

    /// The terms and the made rows of the piece at `index`.
    fn rows(&self, index: usize, sites: &SiteBatch<'_>, counts: &mut Counts) -> Joined {
        let (joined, found) = self.join.rows(sites, 0..sites.len(), self.unit, counts);
        let mut finds = self.finds.lock().unwrap_or_else(PoisonError::into_inner);
        let Finds { found: all, next, later } = &mut *finds;
        later.insert(index, found);
        while let Some(found) = later.remove(next) {
            all.merge(found);
            *next += 1;
        }
        joined
    }
}

impl<const W: usize> Tables<W> {
    /// The bytes its places have room for.
    fn room(&self) -> usize {
        self.rows.capacity() * size_of::<u32>()
            + self.terms.capacity() * size_of::<RowTerms<W>>()
            + self.counted.capacity() * size_of::<[i64; W]>()
    }

    fn new(lanes: usize) -> Self {
        let blocks = lanes.div_ceil(W);
        Self {
            rows: Vec::new(),
            terms: Vec::new(),
            counted: Vec::new(),
            passes: Vec::new(),
            blocks: Vec::new(),
            last: vec![u32::MAX; blocks],
            next: vec![0; blocks + 1],
        }
    }

    fn clear(&mut self) {
        self.passes.clear();
        self.blocks.clear();
        self.last.fill(u32::MAX);
        self.next.fill(0);
    }

    /// Counts the row at `slot` in every block that `terms` reach.
    fn count(&mut self, slot: u32, terms: &[LaneTerm]) {
        for term in terms {
            let block = term.lane as usize / W;
            if self.last[block] != slot {
                self.last[block] = slot;
                self.next[block + 1] += 1;
            }
        }
    }

    /// Makes places for the rows counted, which are then added in the same order.
    fn make_places(&mut self) {
        let mut places = 0;
        for next in &mut self.next {
            places += *next;
            *next = places;
        }
        self.last.fill(u32::MAX);
        renew(&mut self.rows, places, 0);
        renew(&mut self.terms, places, [[0; W]; 4]);
        renew(&mut self.counted, places, [0; W]);
    }

    /// Adds a term of the row at `slot`, whose code 00 adds nothing.
    fn add(&mut self, slot: u32, term: &WalkTerm) {
        let (block, lane) = (term.lane as usize / W, term.lane as usize % W);
        if self.last[block] != slot {
            self.last[block] = slot;
            self.rows[self.next[block]] = slot;
            self.next[block] += 1;
        }
        let place = self.next[block] - 1;
        for (sum, add) in self.terms[place].iter_mut().zip(term.adds) {
            sum[lane] = sum[lane].wrapping_add(add);
        }
        self.counted[place][lane] += i64::from(term.counts[1]);
    }

    /// Divides every block's rows into passes. Gives each group of rows too large for any pass to
    /// `spill`: the block, the slot and what it adds.
    fn pack(&mut self, mut spill: impl FnMut(usize, u32, &RowTerms<W>, &[i64; W])) {
        let mut start = 0;
        for block in 0..self.last.len() {
            // Every place is taken, so the place a block's next row would take is where it ends.
            let end = self.next[block];
            if start < end {
                let first = self.passes.len();
                self.pack_block(start..end, |slot, terms, counted| spill(block, slot, terms, counted));
                self.blocks.push((block, first..self.passes.len()));
            }
            start = end;
        }
    }

    /// Divides a block's places into the fewest passes in order whose sums stay clear of their
    /// counts, and packs the terms for them.
    fn pack_block(&mut self, places: Range<usize>, mut spill: impl FnMut(u32, &RowTerms<W>, &[i64; W])) {
        let fits = |bounds: &[u64; W], counts: &[u64; W]| {
            let taken = count_bits(counts) + 2;
            bounds.iter().all(|bound| bound.leading_zeros() >= taken)
        };
        let mut start = places.start;
        let (mut bounds, mut counts) = ([0u64; W], [0u64; W]);
        let mut at = start;
        while at < places.end {
            let end = places.end.min(at + GROUP_ROWS);
            let (mut with, mut with_counts) = (bounds, counts);
            for (terms, counted) in self.terms[at..end].iter().zip(&self.counted[at..end]) {
                for (lane, (bound, count)) in with.iter_mut().zip(&mut with_counts).enumerate() {
                    let most = (1..4).map(|code| terms[code][lane].unsigned_abs()).max().unwrap_or(0);
                    *bound = bound.saturating_add(most);
                    *count += counted[lane].unsigned_abs();
                }
            }
            if fits(&with, &with_counts) {
                (bounds, counts) = (with, with_counts);
                at = end;
                continue;
            }
            if start < at {
                self.close(start..at, count_bits(&counts));
            } else {
                for place in at..end {
                    spill(self.rows[place], &self.terms[place], &self.counted[place]);
                }
                at = end;
            }
            start = at;
            (bounds, counts) = ([0; W], [0; W]);
        }
        if start < at {
            self.close(start..at, count_bits(&counts));
        }
    }

    fn close(&mut self, places: Range<usize>, count_bits: u32) {
        for (terms, counted) in self.terms[places.clone()].iter_mut().zip(&self.counted[places.clone()]) {
            for (lane, &counted) in counted.iter().enumerate() {
                for code in &mut *terms {
                    code[lane] <<= count_bits;
                }
                terms[1][lane] += counted;
            }
        }
        self.passes.push(Pass { places, count_bits });
    }
}

// ------------ scoring a piece

/// The cells and missing counts that several threads add to at once, each to its own places.
struct Cells<'a> {
    lanes: *mut i64,
    counts: *mut u32,
    people: usize,
    stride: usize,
    scores: usize,
    owner: PhantomData<&'a mut [i64]>,
}

// SAFETY: the pointers cover the two slices borrowed for 'a, and every access goes through
// `person_lanes` and `person_counts`, whose callers keep to people or lanes no other thread has.
unsafe impl Sync for Cells<'_> {}

impl<'a> Cells<'a> {
    fn new(columns: &Columns, people: usize, lanes: &'a mut [i64], counts: &'a mut [u32]) -> Self {
        let (stride, scores) = (columns.lanes(), columns.scores());
        assert!(lanes.len() == people * stride && counts.len() == people * scores);
        Self { lanes: lanes.as_mut_ptr(), counts: counts.as_mut_ptr(), people, stride, scores, owner: PhantomData }
    }

    /// Lanes `lanes` of `person`.
    ///
    /// SAFETY: no other reference to any of them may be alive.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn person_lanes(&self, person: usize, lanes: Range<usize>) -> &mut [i64] {
        assert!(person < self.people && lanes.start <= lanes.end && lanes.end <= self.stride);
        // SAFETY: in bounds by the assertion, and unshared by this function's contract.
        unsafe {
            std::slice::from_raw_parts_mut(self.lanes.add(person * self.stride + lanes.start), lanes.len())
        }
    }

    /// The missing counts `scores` of `person`.
    ///
    /// SAFETY: no other reference to any of them may be alive.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn person_counts(&self, person: usize, scores: Range<usize>) -> &mut [u32] {
        assert!(person < self.people && scores.start <= scores.end && scores.end <= self.scores);
        // SAFETY: in bounds by the assertion, and unshared by this function's contract.
        unsafe {
            std::slice::from_raw_parts_mut(self.counts.add(person * self.scores + scores.start), scores.len())
        }
    }

    /// Adds to one missing count that other threads may be adding to in the same way.
    ///
    /// SAFETY: no reference to the count may be alive.
    #[inline(always)]
    unsafe fn count_together(&self, person: usize, score: usize, missing: u32) {
        assert!(person < self.people && score < self.scores);
        // SAFETY: in bounds by the assertion, aligned as a u32, and only touched atomically while
        // this function's contract holds.
        unsafe { AtomicU32::from_ptr(self.counts.add(person * self.scores + score)) }
            .fetch_add(missing, Ordering::Relaxed);
    }
}

/// A worker's buffers for table jobs.
struct JobScratch<const W: usize> {
    kernel: Scratch<W>,
    sums: Vec<[i64; W]>,
    limbs: Limbs,
    dose_sums: Vec<i128>,
}

impl<const W: usize> JobScratch<W> {
    fn new() -> Self {
        Self { kernel: Scratch::default(), sums: Vec::new(), limbs: Limbs::new(), dose_sums: Vec::new() }
    }
}

/// What every piece of a run is scored with.
struct Scorer<'a, const W: usize> {
    columns: &'a Columns,
    people: usize,
    row_bytes: usize,
    dispatch: Dispatch,
}

impl<const W: usize> Scorer<'_, W> {
    /// Replaces `terms` with what `row`, the terms of one row, adds to each lane.
    fn lane_terms(&self, row: &[Term], terms: &mut Vec<LaneTerm>) {
        terms.clear();
        row.iter().for_each(|term| self.columns.push(term, terms));
    }

    /// Whether a row is walked: whether visiting the `others` share of the people, whose calls are
    /// not the usual one, costs less than a table step for everyone in each block. The weights are
    /// a table step's and a visit's costs in steps of the narrowest kernel.
    fn walks(&self, others: f64, lanes: usize, blocks: usize) -> bool {
        match self.dispatch {
            Dispatch::Dense => false,
            Dispatch::Sparse => true,
            Dispatch::Decide => {
                let people = self.people as f64;
                let step = if W == 8 { 1.5 } else { 1.0 };
                let tables = (people / GROUP_ROWS as f64 + 64.0 * (people / JOB_PEOPLE as f64).ceil()) * step;
                let visits = people / WORD_CALLS as f64 * 0.3 + people * others * (3.0 + 1.2 * lanes as f64);
                visits < tables * blocks as f64
            }
        }
    }

    /// People a walk job covers.
    fn walk_people(&self) -> usize {
        let people = WALK_CELL_BYTES / (self.columns.lanes() * size_of::<i64>());
        people.clamp(64, JOB_PEOPLE) / WORD_CALLS * WORD_CALLS
    }

    /// Adds a planned piece to everyone, one job after another.
    fn score_alone(&self, piece: &Piece<W>, cells: &Cells<'_>, scratch: &mut JobScratch<W>) {
        for job in 0..self.walk_jobs(piece) {
            self.walk_job(piece, job, cells);
        }
        for job in 0..self.table_jobs(piece) {
            self.table_job(piece, job, cells, scratch);
        }
        for job in 0..self.dose_jobs(piece) {
            self.dose_job(piece, job, cells, scratch);
        }
    }

    /// Adds a planned piece to everyone, its jobs spread over the rayon pool.
    fn score_together(&self, piece: &Piece<W>, cells: &Cells<'_>, scratch: &[Mutex<JobScratch<W>>]) {
        (0..self.walk_jobs(piece)).into_par_iter().with_max_len(1).for_each(|job| self.walk_job(piece, job, cells));
        // A piece has the one kind of jobs or the other.
        let tables = self.table_jobs(piece);
        (0..tables + self.dose_jobs(piece)).into_par_iter().with_max_len(1).for_each(|job| {
            let worker = rayon::current_thread_index().unwrap_or(0) % scratch.len();
            let mut scratch = scratch[worker].lock().unwrap_or_else(PoisonError::into_inner);
            if job < tables {
                self.table_job(piece, job, cells, &mut scratch);
            } else {
                self.dose_job(piece, job - tables, cells, &mut scratch);
            }
        });
    }

    fn dose_jobs(&self, piece: &Piece<W>) -> usize {
        piece.dosed.len() * self.people.div_ceil(JOB_PEOPLE)
    }

    /// One band's dosages for one range of people, a pair no other dose job has.
    fn dose_job(&self, piece: &Piece<W>, job: usize, cells: &Cells<'_>, scratch: &mut JobScratch<W>) {
        let ranges = self.people.div_ceil(JOB_PEOPLE);
        let Dosed { score, band, terms, lacking } = &piece.dosed[job / ranges];
        let first = job % ranges * JOB_PEOPLE;
        let people = JOB_PEOPLE.min(self.people - first);
        renew(&mut scratch.dose_sums, people, 0);
        let terms = &piece.dose_terms[terms.clone()];
        add_doses(&piece.digits, self.people, terms, self.columns.two(), first, &mut scratch.dose_sums, &mut scratch.limbs);
        let lanes = self.columns.band_lanes(*score, *band);
        for (at, &sum) in scratch.dose_sums.iter().enumerate() {
            // SAFETY: this job alone has these lanes of these people while the dose jobs run.
            let lanes = unsafe { cells.person_lanes(first + at, lanes.clone()) };
            self.columns.add(*score, *band, sum, lanes);
        }
        for &row in lacking {
            let row = &piece.digits[row as usize * self.people + first..][..people];
            for (at, _) in row.iter().enumerate().filter(|&(_, &dosage)| dosage == MISSING) {
                // SAFETY: the bands of a score share its count, which is only added to atomically
                // while the dose jobs run.
                unsafe { cells.count_together(first + at, *score, 1) };
            }
        }
    }

    fn walk_jobs(&self, piece: &Piece<W>) -> usize {
        if piece.walks.is_empty() { 0 } else { self.people.div_ceil(self.walk_people()) }
    }

    fn table_jobs(&self, piece: &Piece<W>) -> usize {
        piece.tables.blocks.len() * self.people.div_ceil(JOB_PEOPLE)
    }

    /// Every walked row for one range of people, which no other walk job has.
    fn walk_job(&self, piece: &Piece<W>, job: usize, cells: &Cells<'_>) {
        let first = job * self.walk_people();
        let people = self.walk_people().min(self.people - first);
        let bytes = people.div_ceil(WORD_CALLS) * 8;
        for walk in &piece.walks {
            let row = &piece.calls[walk.slot as usize * self.row_bytes + first / 4..][..bytes];
            let terms = &piece.walk_terms[walk.terms.clone()];
            let usual_counts = walk.usual == 1;
            for_each_other(row, walk.usual, people, |at, code| {
                let person = first + at;
                let code = usize::from(code & 3);
                // SAFETY: this job alone has these people while the walks of a piece run.
                let lanes = unsafe { cells.person_lanes(person, 0..cells.stride) };
                for term in terms {
                    let lane = &mut lanes[term.lane as usize];
                    *lane = lane.wrapping_add(term.adds[code]);
                }
                if code == 1 || usual_counts {
                    // SAFETY: as above.
                    let counts = unsafe { cells.person_counts(person, 0..cells.scores) };
                    for term in terms {
                        let count = &mut counts[term.score as usize];
                        *count = count.wrapping_add(term.counts[code]);
                    }
                }
            });
        }
    }

    /// One block's rows for one range of people, a pair no other table job has.
    fn table_job(&self, piece: &Piece<W>, job: usize, cells: &Cells<'_>, scratch: &mut JobScratch<W>) {
        let ranges = self.people.div_ceil(JOB_PEOPLE);
        let tables = &piece.tables;
        let (block, passes) = &tables.blocks[job / ranges];
        let first = job % ranges * JOB_PEOPLE;
        let people = JOB_PEOPLE.min(self.people - first);
        let lanes = block * W..self.columns.lanes().min((block + 1) * W);
        // One lane a score, so a block's lanes and counts are the same places.
        let paired = self.columns.one_lane_per_score();
        scratch.sums.resize(people.max(scratch.sums.len()), [0; W]);
        let sums = &mut scratch.sums[..people];
        for pass in &tables.passes[passes.clone()] {
            sums.fill([0; W]);
            let (rows, terms) = (&tables.rows[pass.places.clone()], &tables.terms[pass.places.clone()]);
            add_rows(&piece.calls, self.row_bytes, rows, terms, first, sums, &mut scratch.kernel);
            for (at, sum) in sums.iter().enumerate() {
                let person = first + at;
                // SAFETY: this job alone has these lanes of these people while tables run.
                let cell = unsafe { cells.person_lanes(person, lanes.clone()) };
                if paired {
                    // SAFETY: as above, a score being its lane.
                    let counts = unsafe { cells.person_counts(person, lanes.clone()) };
                    for ((cell, count), &sum) in cell.iter_mut().zip(counts).zip(sum) {
                        let (sum, missing) = unpack(sum, pass.count_bits);
                        *cell = cell.wrapping_add(sum);
                        // A walk leaves a count below zero until everyone gains the usual call's.
                        *count = count.wrapping_add(missing);
                    }
                } else {
                    for ((lane, cell), &sum) in lanes.clone().zip(cell).zip(sum) {
                        let (sum, missing) = unpack(sum, pass.count_bits);
                        *cell = cell.wrapping_add(sum);
                        if missing != 0 {
                            // SAFETY: a score's lanes may lie in two blocks, so its count is
                            // only added to atomically while tables run.
                            unsafe { cells.count_together(person, self.columns.lane_scores()[lane] as usize, missing) };
                        }
                    }
                }
            }
        }
    }
}

// ------------ a run's shape

/// How a run divides its work, and what it holds in memory at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    /// Workers with cells of their own; 0 when they share one set.
    own: usize,
    /// Threads that plan pieces ahead of the shared cells' workers; 0 when each worker plans its own.
    planners: usize,
    pieces: usize,
    /// The most a piece takes, unless one site takes more.
    piece_bytes: usize,
}

/// The sizes a run's shape follows from.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    /// One set of cells and counts.
    cells: usize,
    /// What the calls of the wanted rows and their planned weights take in all.
    rows: usize,
    /// What a piece holds beside those: the tally, and each block's place in the tables.
    beside: usize,
    /// A thread's table buffers, and its counts of what the weights match.
    scratch: usize,
    /// The stack of a thread the run starts. The pool's are there already.
    stack: usize,
    /// The weights, and what else the process holds, with the calls the source gives at once.
    fixed: usize,
    threads: usize,
}

impl Sizes {
    fn bytes(&self, shape: Shape) -> usize {
        // The monitor that shows progress, the planners and the workers, or the one thread that
        // hands the shared cells' pieces to the pool.
        let started = 1 + shape.planners + shape.own.max(1);
        // A piece may fill all it may keep of the last ones, and then need as much of another kind.
        let piece = shape.piece_bytes.saturating_mul(2).saturating_add(self.beside);
        // The workers' own cells are added into one more set at the end.
        self.cells
            .saturating_mul(shape.own + 1)
            .saturating_add(piece.saturating_mul(shape.pieces))
            .saturating_add(self.scratch.saturating_mul(self.threads))
            .saturating_add(self.stack.saturating_mul(started))
            .saturating_add(self.fixed)
    }

    /// The fastest shape within `budget` bytes, or the least any shape needs.
    fn shape(&self, split: Split, budget: usize) -> Result<Shape, usize> {
        let own = |workers: usize| Shape {
            own: workers,
            planners: 0,
            pieces: 2 * workers,
            // Enough pieces that the workers end together.
            piece_bytes: OWN_PIECE_BYTES.min(self.rows / (4 * workers)),
        };
        let shared = |planners: usize, bytes: usize| Shape {
            own: 0,
            planners,
            pieces: planners + 2,
            piece_bytes: bytes.min(self.rows),
        };
        let mut shapes = Vec::new();
        // Copies are for workers that would wait for each other, which one alone does not.
        if split == Split::Rows
            || split == Split::Decide
                && self.threads > 1
                && self.cells.saturating_mul(self.threads) <= OWN_CELL_BYTES
        {
            shapes.push(own(self.threads));
        }
        if split != Split::Rows {
            let planners = (self.threads / 2).clamp(1, 8);
            shapes.extend([
                shared(planners, SHARED_PIECE_BYTES),
                shared(planners.min(2), SHARED_PIECE_BYTES / 8),
                shared(1, 0),
            ]);
        }
        let least = shapes.iter().map(|&shape| self.bytes(shape)).min().unwrap_or(usize::MAX);
        shapes.into_iter().find(|&shape| self.bytes(shape) <= budget).ok_or(least)
    }
}

/// The lanes a block takes in a run of `lanes`.
fn block_width(lanes: usize) -> usize {
    match lanes {
        0 | 1 => 1,
        2..=4 => 4,
        _ => 8,
    }
}

/// What one weight takes in a piece when planned, at most: its terms in a walk, whose vector may hold
/// twice what it needs, or a place in the tables of `width` lanes.
fn weight_cost(columns: &Columns, width: usize) -> usize {
    let lanes = columns.most_limbs();
    let walked = 2 * lanes * size_of::<WalkTerm>() + 2 * size_of::<Walk>();
    let tabled = lanes * (size_of::<u32>() + 5 * width * size_of::<i64>());
    walked.max(tabled) + 2 * size_of::<Term>()
}

// ------------ runs

/// How a run scores, beyond what its scores say.
pub(crate) struct Settings<'a> {
    pub(crate) budget: MemoryBudget,
    pub(crate) dispatch: Dispatch,
    pub(crate) split: Split,
    /// Counts the weights whose positions were passed, for whoever shows progress.
    pub(crate) passed: &'a AtomicU64,
}

/// Every scored person's sums so far, over any number of passes.
pub(crate) struct Sums<'c> {
    columns: &'c Columns,
    cohort: Cohort,
    /// People × lanes, and people × scores.
    pub(crate) cells: Vec<i64>,
    pub(crate) missing: Vec<u32>,
}

/// Cells of a worker's own.
struct Part {
    cells: Vec<i64>,
    missing: Vec<u32>,
}

impl Part {
    fn new(columns: &Columns, people: usize) -> Self {
        // Zeroed pages come from the system untouched, so the worker that adds to one places it.
        Self { cells: vec![0; people * columns.lanes()], missing: vec![0; people * columns.scores()] }
    }
}

impl<'c> Sums<'c> {
    /// No sums yet of the people at `kept`, ascending places among all `people`; of everyone if
    /// `None`.
    pub(crate) fn new(columns: &'c Columns, people: usize, kept: Option<&[u32]>) -> Self {
        let cohort = kept.map_or_else(|| Cohort::everyone(people), Cohort::of);
        let Part { cells, missing } = Part::new(columns, cohort.count);
        Self { columns, cohort, cells, missing }
    }

    /// Takes back all that the marked `columns` have summed.
    pub(crate) fn clear(&mut self, columns: &[bool]) {
        let lanes: Vec<usize> =
            (0..).zip(self.columns.lane_scores()).filter(|&(_, &score)| columns[score as usize]).map(|(lane, _)| lane).collect();
        let cells = self.cells.par_chunks_mut(self.columns.lanes().max(1));
        cells.zip(self.missing.par_chunks_mut(self.columns.scores().max(1))).for_each(|(cells, missing)| {
            lanes.iter().for_each(|&lane| cells[lane] = 0);
            missing.iter_mut().zip(columns).filter(|(_, clear)| **clear).for_each(|(missing, _)| *missing = 0);
        });
    }

    /// Adds what the weights of `join` count of the calls of `source`, and gives what these say of the
    /// weights.
    pub(crate) fn add(
        &mut self,
        source: &mut dyn CallSource,
        join: &Join<'_>,
        settings: &Settings<'_>,
    ) -> Result<(Counts, Found), PipelineError> {
        let (counts, mut found) = match block_width(self.columns.lanes()) {
            _ if self.cohort.count == 0 => (join.counts(), join.found()),
            1 => self.add_blocks::<1>(source, join, settings)?,
            4 => self.add_blocks::<4>(source, join, settings)?,
            _ => self.add_blocks::<8>(source, join, settings)?,
        };
        join.finish(&mut found);
        Ok((counts, found))
    }

    fn add_blocks<const W: usize>(
        &mut self,
        source: &mut dyn CallSource,
        join: &Join<'_>,
        settings: &Settings<'_>,
    ) -> Result<(Counts, Found), PipelineError> {
        let (columns, cohort, weights) = (self.columns, &self.cohort, join.weights());
        let (people, row_bytes) = (cohort.count, cohort.row_bytes());
        let (everyone, unit) = (source.samples().len(), source.unit());
        // What a row takes in a piece: a source with a unit may give dosages.
        let dosage_bytes = people * size_of::<i32>();
        let most_bytes = if unit == Unit::Decimal(0) { row_bytes } else { dosage_bytes };
        let wanted = join.positions();
        let threads = rayon::current_num_threads().max(1);
        let cost = weight_cost(columns, W);
        let positions = weights.chunk_by(|a, b| a.key() == b.key()).count();
        let sizes = Sizes {
            cells: size_of_val(&self.cells[..]) + size_of_val(&self.missing[..]),
            rows: positions.saturating_mul(most_bytes).saturating_add(weights.len().saturating_mul(cost)),
            beside: columns.lanes() * (size_of::<i64>() + 12) + columns.scores() * size_of::<u32>(),
            scratch: Scratch::<W>::BYTES
                + Limbs::BYTES
                + JOB_PEOPLE.min(people) * (W * size_of::<i64>() + size_of::<i128>())
                + columns.scores() * (size_of::<u32>() + size_of::<Rows>()),
            stack: thread_stack_bytes(),
            // The budget was read before the first sums were made, and with the weights in memory.
            fixed: settings.budget.resident_bytes().saturating_add(SOURCE_BYTES),
            threads,
        };
        let budget = settings.budget.max_ram_bytes();
        let shape = sizes.shape(settings.split, budget).map_err(|least| {
            PipelineError::Compute(format!(
                "Scoring requires at least {} for {people} people and {} scores ({} of cells, {} for the weights and what this process already holds), exceeding the {} memory budget. Reduce the kept cohort or score panel.",
                format_bytes(least),
                columns.scores(),
                format_bytes(sizes.cells),
                format_bytes(sizes.fixed),
                format_bytes(budget),
            ))
        })?;
        let scorer = Scorer::<W> { columns, people, row_bytes, dispatch: settings.dispatch };
        let matches = Matches::new(join, unit);
        let mut counts = join.counts();
        let mut tally = Tally::new(columns);
        let shared = Cells::new(columns, people, &mut self.cells, &mut self.missing);
        let parts = std::thread::scope(|scope| -> Result<Vec<Part>, PipelineError> {
            let (free_tx, free_rx) = bounded::<Piece<W>>(shape.pieces);
            let (packed_tx, packed_rx) = bounded::<Piece<W>>(shape.pieces);
            let (planned_tx, planned_rx) = bounded::<Piece<W>>(shape.pieces);
            for _ in 0..shape.pieces {
                // There is room for each, and the other end is open.
                let _ = free_tx.send(Piece::new(columns));
            }
            let (matches, scorer, tally, shared) = (&matches, &scorer, &mut tally, &shared);
            // A channel holds every piece there is, so no send below waits. One fails once nobody is
            // left to take the piece, and then the piece is done with.
            let planners: Vec<_> = (0..shape.planners)
                .map(|_| {
                    let (packed, planned) = (packed_rx.clone(), planned_tx.clone());
                    scope.spawn(move || {
                        let mut counts = matches.join.counts();
                        for mut piece in packed {
                            piece.plan(matches, &mut counts, scorer);
                            let _ = planned.send(piece);
                        }
                        (None, counts)
                    })
                })
                .collect();
            drop(planned_tx);
            let workers: Vec<_> = (0..shape.own)
                .map(|_| {
                    let (packed, free) = (packed_rx.clone(), free_tx.clone());
                    scope.spawn(move || {
                        let mut part = Part::new(columns, people);
                        let cells = Cells::new(columns, people, &mut part.cells, &mut part.missing);
                        let (mut scratch, mut counts) = (JobScratch::new(), matches.join.counts());
                        for mut piece in packed {
                            piece.plan(matches, &mut counts, scorer);
                            scorer.score_alone(&piece, &cells, &mut scratch);
                            settings.passed.fetch_add(piece.weights, Ordering::Relaxed);
                            let _ = free.send(piece);
                        }
                        (Some(part), counts)
                    })
                })
                .collect();
            drop(packed_rx);
            if shape.own == 0 {
                let free = free_tx.clone();
                scope.spawn(move || {
                    let scratch: Vec<_> = (0..threads).map(|_| Mutex::new(JobScratch::new())).collect();
                    for piece in planned_rx {
                        scorer.score_together(&piece, shared, &scratch);
                        settings.passed.fetch_add(piece.weights, Ordering::Relaxed);
                        let _ = free.send(piece);
                    }
                });
            }
            drop(free_tx);
            let mut pieces = 0;
            // The piece that has room yet.
            let mut open: Option<Piece<W>> = None;
            source.for_each_batch(Some(&wanted), SOURCE_BYTES, &mut |mut batch| {
                let row_bytes = match &batch.calls {
                    Calls::Hard { .. } => row_bytes,
                    Calls::Dosed { .. } => dosage_bytes,
                };
                let Some(first) = batch.pos.first() else {
                    return Ok(());
                };
                let from = batch.chrom.number().map_or(weights.len(), |chromosome| {
                    weights.partition_point(|weight| weight.key() < (chromosome, *first))
                });
                let mut weights = &weights[from..];
                let mut start = 0;
                while start < batch.len() {
                    let mut piece = match open.take() {
                        Some(piece) if piece.goes_on(&batch, shape.piece_bytes) => piece,
                        full => {
                            let _ = full.map(|piece| packed_tx.send(piece));
                            let mut piece = free_rx.recv().map_err(|_| {
                                PipelineError::Compute("A scoring thread ended before the genotypes did.".to_string())
                            })?;
                            if piece.room() > 2 * shape.piece_bytes {
                                let mut large = std::mem::replace(&mut piece, Piece::new(columns));
                                piece.tally.absorb(&mut large.tally);
                            }
                            piece.clear(pieces);
                            pieces += 1;
                            piece
                        }
                    };
                    let (rows, passed) = piece.fit(&batch, start, weights, [row_bytes, cost, shape.piece_bytes]);
                    (start, weights) = (rows.end, &weights[passed..]);
                    piece.take(&mut batch, rows, cohort, everyone, shape.piece_bytes);
                    if start < batch.len() {
                        let _ = packed_tx.send(piece);
                    } else {
                        open = Some(piece);
                    }
                }
                Ok(())
            })?;
            let _ = open.map(|piece| packed_tx.send(piece));
            drop(packed_tx);
            for mut piece in free_rx {
                tally.absorb(&mut piece.tally);
            }
            let mut parts = Vec::new();
            for thread in planners.into_iter().chain(workers) {
                let (part, matched) =
                    thread.join().map_err(|_| PipelineError::Compute("A scoring thread panicked.".to_string()))?;
                counts.merge(&matched);
                parts.extend(part);
            }
            Ok(parts)
        })?;
        self.gather(&parts, &tally);
        Ok((counts, matches.finds.into_inner().unwrap_or_else(PoisonError::into_inner).found))
    }

    /// Adds the workers' own cells, and the tally to every person.
    fn gather(&mut self, parts: &[Part], tally: &Tally) {
        const TOGETHER: usize = 1 << 14;
        if !parts.is_empty() {
            self.cells.par_chunks_mut(TOGETHER).enumerate().for_each(|(chunk, cells)| {
                for part in parts {
                    for (cell, add) in cells.iter_mut().zip(&part.cells[chunk * TOGETHER..]) {
                        *cell = cell.wrapping_add(*add);
                    }
                }
            });
            self.missing.par_chunks_mut(TOGETHER).enumerate().for_each(|(chunk, counts)| {
                for part in parts {
                    for (count, add) in counts.iter_mut().zip(&part.missing[chunk * TOGETHER..]) {
                        *count = count.wrapping_add(*add);
                    }
                }
            });
        }
        if tally.lanes.iter().any(|&lane| lane != 0) {
            self.cells.par_chunks_mut(tally.lanes.len()).with_min_len(64).for_each(|person| {
                for (cell, add) in person.iter_mut().zip(&tally.lanes) {
                    *cell = cell.wrapping_add(*add);
                }
            });
        }
        if tally.counts.iter().any(|&count| count != 0) {
            self.missing.par_chunks_mut(tally.counts.len()).with_min_len(64).for_each(|person| {
                for (count, add) in person.iter_mut().zip(&tally.counts) {
                    *count = count.wrapping_add(*add);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::{Build, Locus, Positions, Sample};
    use crate::score::exact::WeightSpan;
    use crate::score::weights::Pairs;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn packed_rows_hold_the_scored_peoples_calls_in_output_order() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for people in [1usize, 5, 64, 131, 700] {
            let stored: Vec<u8> = (0..people.div_ceil(4)).map(|_| rng.next() as u8).collect();
            let call = |person: usize| (stored[person / 4] >> (2 * (person % 4))) & 3;
            let some: Vec<u32> = (0..people as u32).filter(|_| rng.next() % 3 != 0).collect();
            let few: Vec<u32> = (0..people as u32).filter(|person| person % 90 == 4).collect();
            for kept in [some, few] {
                let cohort = Cohort::of(&kept);
                let mut out = vec![0xffu8; cohort.row_bytes()];
                cohort.pack(&stored[cohort.start..], &mut out);
                for (at, &person) in kept.iter().enumerate() {
                    assert_eq!((out[at / 4] >> (2 * (at % 4))) & 3, call(person as usize), "people {people} at {at}");
                }
                for at in kept.len()..out.len() * 4 {
                    assert_eq!((out[at / 4] >> (2 * (at % 4))) & 3, 0, "past the last of {}", kept.len());
                }
            }
        }
    }

    #[test]
    fn passes_keep_sums_clear_of_counts_and_spill_what_none_can_hold() {
        let term = |size: i64| [[0; 4], [2 * size, 0, 0, 0], [size, 1, 0, 0], [2 * size, 2, 0, 0]];
        for (size, rows, most_passes, spilled) in
            [(1i64 << 20, 4000usize, 1usize, 0usize), (1 << 50, 4000, 400, 0), (-(1 << 50), 40, 5, 0), (1 << 61, 10, 0, 10)]
        {
            let mut block = Tables::<4> {
                rows: (0..rows as u32).collect(),
                terms: vec![term(size); rows],
                counted: vec![[3, 1, 0, 0]; rows],
                ..Tables::new(4)
            };
            let mut spills = 0;
            block.pack_block(0..rows, |_, terms, counted| {
                assert_eq!((terms, counted), (&term(size), &[3, 1, 0, 0]));
                spills += 1;
            });
            assert_eq!(spills, spilled);
            assert!(block.passes.len() <= most_passes, "{} passes at {size}", block.passes.len());
            let mut covered = 0;
            for pass in &block.passes {
                assert_eq!(pass.places.start, covered);
                covered = pass.places.end;
                // Everyone missing everywhere, then everyone with two doses.
                for (code, want_count) in [(1usize, 3 * pass.places.len() as u32), (3, 0)] {
                    let lane = block.terms[pass.places.clone()].iter().fold(0i64, |sum, terms| sum + terms[code][0]);
                    assert_eq!(unpack(lane, pass.count_bits), (2 * size * pass.places.len() as i64, want_count));
                }
            }
            assert_eq!(covered + spilled, rows);
        }
    }

    #[test]
    fn a_shape_shares_cells_once_copies_are_large_and_shrinks_to_the_budget() {
        let sizes = Sizes {
            cells: 1 << 20,
            rows: 1_000_000_000,
            beside: 1 << 20,
            scratch: 1 << 18,
            stack: 2 << 20,
            fixed: 0,
            threads: 16,
        };
        let few = sizes.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((few.own, few.planners), (16, 0));
        let alone = Sizes { threads: 1, ..sizes }.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((alone.own, alone.planners), (0, 1));
        let many = Sizes { cells: 1 << 30, ..sizes };
        let shared = many.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((shared.own, shared.planners), (0, 8));
        let twice = Sizes { cells: 2 * sizes.cells, ..sizes };
        for (shape, sets) in [(few, 17), (shared, 1)] {
            assert_eq!(twice.bytes(shape) - sizes.bytes(shape), sets * sizes.cells);
        }
        let tight = many.shape(Split::Decide, many.bytes(shared) - 1).unwrap();
        assert!(many.bytes(tight) < many.bytes(shared) && tight.own == 0);
        let least = many.shape(Split::Decide, 1 << 30).unwrap_err();
        assert!(least > 1 << 30 && many.shape(Split::Decide, least).is_ok());
    }

    /// Rows as a source gives them, some to a batch.
    struct Given {
        samples: Vec<Sample>,
        /// Position on chromosome 1, the second allele beside an A, and everyone's codes.
        rows: Vec<(u32, &'static str, Vec<u8>)>,
        batch: usize,
        /// The unit of the dosages the codes are given as; hard calls count whole copies.
        unit: Unit,
    }

    impl Given {
        fn random(rng: &mut Rng, people: usize, rows: usize) -> Self {
            let sample = |at| Sample { fid: String::new(), iid: format!("p{at}"), sex: 0 };
            let mut position = 1;
            let rows = (0..rows)
                .map(|_| {
                    // One row in four is at the last one's position.
                    position += u32::from(rng.next() % 4 != 0) * (1 + rng.next() as u32 % 9);
                    let (usual, other_in) = ((rng.next() % 4) as u8, [2, 7, 90][rng.next() as usize % 3]);
                    let code = |rng: &mut Rng| if rng.next() % other_in == 0 { (rng.next() % 4) as u8 } else { usual };
                    (position, ["C", "G", "T"][rng.next() as usize % 3], (0..people).map(|_| code(rng)).collect())
                })
                .collect();
            Self { samples: (0..people).map(sample).collect(), rows, batch: 50, unit: Unit::Decimal(0) }
        }

        fn batch(&self, rows: &[&(u32, &'static str, Vec<u8>)]) -> SiteBatch<'static> {
            // Some have rows of whole words, as the engine wants them.
            let bytes = self.samples.len().div_ceil(4);
            let stride = if rows[0].0 % 2 == 0 { bytes } else { bytes.next_multiple_of(8) };
            let mut alleles = Alleles::default();
            let (mut bytes, mut digits) = (Vec::new(), Vec::new());
            for (_, second, codes) in rows {
                alleles.push("A", second);
                bytes.extend(codes.chunks(4).map(|four| four.iter().rev().fold(0u8, |byte, code| byte << 2 | code)));
                bytes.resize(alleles.len() * stride, 0);
                digits.extend(codes.iter().map(|&code| match code {
                    1 => MISSING,
                    code => i32::from(code).saturating_sub(1).max(0) * one(self.unit),
                }));
            }
            SiteBatch {
                chrom: Chrom::Number(1),
                pos: rows.iter().map(|row| row.0).collect(),
                alleles,
                record: (0..rows.len() as u32).collect(),
                declared: vec![true; rows.len()],
                calls: match self.unit {
                    Unit::Decimal(0) => Calls::Hard { bytes: bytes.into(), stride },
                    _ => Calls::Dosed { digits: digits.into() },
                },
            }
        }
    }

    impl CallSource for Given {
        fn samples(&self) -> &[Sample] {
            &self.samples
        }

        fn build(&self) -> Option<Build> {
            None
        }

        fn unit(&self) -> Unit {
            self.unit
        }

        fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
            Ok(Vec::new())
        }

        fn for_each_batch(
            &mut self,
            wanted: Option<&Positions>,
            _budget: usize,
            visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError> {
            let wanted = wanted.map(|wanted| wanted.on(&Chrom::Number(1)));
            let rows: Vec<_> =
                self.rows.iter().filter(|row| wanted.is_none_or(|wanted| wanted.binary_search(&row.0).is_ok())).collect();
            let mut held = Vec::new();
            for site in rows.chunk_by(|a, b| a.0 == b.0) {
                held.extend_from_slice(site);
                if held.len() >= self.batch {
                    visit(self.batch(&held))?;
                    held.clear();
                }
            }
            if held.is_empty() { Ok(()) } else { visit(self.batch(&held)) }
        }
    }

    fn one(unit: Unit) -> i32 {
        match unit {
            Unit::Decimal(places) => 10i32.pow(places.into()),
            Unit::Binary(places) => 1 << places,
        }
    }

    /// Hundredths for alleles at some of the positions of `given`, in up to `scores` scores.
    fn random_weights(rng: &mut Rng, given: &Given, scores: u32) -> (Vec<Weight>, Pairs) {
        let mut pairs = Pairs::default();
        for other in ["C", "G", "T"] {
            pairs.id("A", other, false);
            pairs.id(other, "A", false);
        }
        let mut weights = Vec::new();
        for site in given.rows.chunk_by(|a, b| a.0 == b.0) {
            for _ in 0..rng.next() % 9 {
                weights.push(Weight {
                    factor: if rng.next() % 4 == 0 { Factor::Unlike } else { Factor::Copies },
                    chromosome: 1,
                    position: site[0].0 + (rng.next() % 8 == 0) as u32,
                    exponent: -2,
                    pair: rng.next() as u32 % pairs.pairs.len() as u32,
                    column: rng.next() as u32 % scores,
                    digits: rng.next() as i64 % 1000,
                });
            }
        }
        weights.sort_by_key(Weight::key);
        (weights, pairs)
    }

    fn columns_of(weights: &[Weight], scores: u32, unit: Unit) -> Columns {
        let mut spans = vec![WeightSpan::default(); scores as usize];
        for weight in weights {
            let (digits, exponent) = weight.per_copy();
            spans[weight.column as usize].add(digits, exponent);
        }
        Columns::new(&spans, unit)
    }

    /// Every division of the work, every kernel and every kept subset give each person what the
    /// join's terms say, one person and one term at a time.
    #[test]
    fn everyone_gets_what_the_terms_of_their_rows_say() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (people, rows, scores) in [(1, 200, 1), (70, 300, 3), (131, 400, 21), (9000, 120, 2)] {
            let mut given = Given::random(&mut rng, people, rows);
            let (weights, pairs) = random_weights(&mut rng, &given, scores);
            let all: Vec<_> = given.rows.iter().collect();
            let whole = given.batch(&all);
            let join = Join::new(&weights, &pairs, scores as usize, people, None, false);
            let mut matched = join.counts();
            let (joined, _) = join.rows(&whole, 0..whole.len(), Unit::Decimal(0), &mut matched);
            let (Calls::Hard { bytes, stride }, Calls::Hard { bytes: made, .. }) = (&whole.calls, &joined.made) else {
                panic!("hard calls stay hard");
            };
            let some: Vec<u32> = (0..people as u32).filter(|person| person % 5 != 1).collect();
            for kept in [None, Some(&some[..])] {
                let of: Vec<usize> = kept.map_or((0..people).collect(), |kept| kept.iter().map(|&at| at as usize).collect());
                let mut want = vec![(0i64, 0u32); of.len() * scores as usize];
                for term in &joined.terms {
                    let row = term.row as usize;
                    let calls = if row < whole.len() { &bytes[row * stride..] } else { &made[(row - whole.len()) * stride..] };
                    for (at, &person) in of.iter().enumerate() {
                        let copies = match calls[person / 4] >> (2 * (person % 4)) & 3 {
                            0 => 0,
                            2 => 1,
                            3 => 2,
                            _ => {
                                want[at * scores as usize + term.column as usize].1 += u32::from(term.counts);
                                continue;
                            }
                        };
                        // Half of a weight in hundredths may have thousandths.
                        want[at * scores as usize + term.column as usize].0 +=
                            term.digits * 10i64.pow((term.exponent + 3) as u32) * if term.first { 2 - copies } else { copies };
                    }
                }
                let dosed = [Unit::Decimal(9), Unit::Binary(14)].map(|unit| (unit, Split::Decide, Dispatch::Decide));
                let ways = [Split::Rows, Split::People, Split::Decide].into_iter().flat_map(|split| {
                    [Dispatch::Decide, Dispatch::Dense, Dispatch::Sparse].map(|dispatch| (Unit::Decimal(0), split, dispatch))
                });
                for (unit, split, dispatch) in ways.chain(dosed).chain([(Unit::Decimal(9), Split::People, Dispatch::Decide)]) {
                    given.unit = unit;
                    let columns = columns_of(&weights, scores, unit);
                    let mut sums = Sums::new(&columns, people, kept);
                    let join = Join::new(&weights, &pairs, scores as usize, of.len(), None, false);
                    let passed = AtomicU64::new(0);
                    let settings = Settings { budget: MemoryBudget::of(usize::MAX, 0), dispatch, split, passed: &passed };
                    let (counts, _) = sums.add(&mut given, &join, &settings).expect("scored");
                    assert_eq!(counts.variants, matched.variants, "{split:?}");
                    for (cell, &(thousandths, missing)) in want.iter().enumerate() {
                        let (person, score) = (cell / scores as usize, cell % scores as usize);
                        let lanes = &sums.cells[person * columns.lanes()..][..columns.lanes()];
                        assert_eq!(
                            (columns.quotient(score, lanes, 1), sums.missing[cell]),
                            (thousandths as f64 / 1000.0, missing),
                            "{people} people, {scores} scores, person {person}, {unit:?}, {split:?}, {dispatch:?}"
                        );
                    }
                }
            }
        }
    }

    /// Where every score has a weight in every row, a piece must end long before it does where few
    /// have: its buffers hold no more than the shape charges, whatever came before.
    #[test]
    fn a_piece_holds_no_more_than_its_rows_are_charged() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (people, scores) = (300usize, 200u32);
        let given = Given::random(&mut rng, people, 3000);
        let (mut weights, pairs) = random_weights(&mut rng, &given, scores);
        // At the last positions, every score.
        let last: Vec<Weight> = weights[weights.len() - 40..].to_vec();
        weights.extend(last.iter().flat_map(|weight| (0..scores).map(|column| Weight { column, ..*weight })));
        weights.sort_by_key(Weight::key);
        let columns = columns_of(&weights, scores, given.unit);
        let all: Vec<_> = given.rows.iter().collect();
        let mut whole = given.batch(&all);
        let cohort = Cohort::everyone(people);
        let most = 256 << 10;
        for dispatch in [Dispatch::Decide, Dispatch::Dense, Dispatch::Sparse] {
            let join = Join::new(&weights, &pairs, scores as usize, people, None, false);
            let (matches, mut counts) = (Matches::new(&join, given.unit), join.counts());
            let scorer = Scorer::<8> { columns: &columns, people, row_bytes: cohort.row_bytes(), dispatch };
            let mut piece = Piece::<8>::new(&columns);
            let (mut row, mut passed) = (0, 0);
            while row < whole.len() {
                let (rows, held) =
                    piece.fit(&whole, row, &weights[passed..], [cohort.row_bytes(), weight_cost(&columns, 8), most]);
                assert!(rows.start == row && !rows.is_empty());
                (row, passed) = (rows.end, passed + held);
                piece.take(&mut whole, rows, &cohort, people, most);
                piece.plan(&matches, &mut counts, &scorer);
                piece.clear(piece.index + 1);
                assert!(piece.room() <= 2 * most, "{} bytes at row {row}, {dispatch:?}", piece.room());
            }
            assert!(passed <= weights.len());
        }
    }
}
