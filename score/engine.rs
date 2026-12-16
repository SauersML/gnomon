//! One pass over the genotypes that adds every simple variant to every scored person's cells.
//!
//! The rows some score uses are read in batches, straight to where they are stored; the rest of
//! the file is never touched. Reading a batch packs the scored people's calls together and plans
//! its rows: a row whose calls are mostly alike is walked ([`Walk`]), any other goes to the blocks
//! of lanes it has weights in ([`Block`]), so a row costs nothing in the scores that lack it.
//!
//! The work is split one of two ways ([`Split`]). With few cells, each worker scores whole batches
//! into cells of its own, and the copies are added at the end. With many, there is one set of
//! cells, the workers share each batch by people and by block, and other threads read ahead.
//! Cells are integers that add with wrapping arithmetic, so every way gives the same bits.

use crate::pipeline_error::PipelineError;
use crate::score::cells::ExactPlan;
use crate::score::io::BedSource;
use crate::score::kernel::{
    GROUP_ROWS, RowTerms, Scratch, WORD_CALLS, add_rows, for_each_other, sample_codes, unpack,
};
use crate::score::pipeline::{MemoryBudget, Spool, format_bytes, thread_stack_bytes};
use crate::score::types::{
    OriginalPersonIndex, PersonSubset, PipelineKind, PreparationResult, ReconciledVariantIndex,
};
use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// People one table job scores: enough that building the tables is a small part of it.
const JOB_PEOPLE: usize = 8192;
/// The most cell bytes the workers' own copies may take together before they share one.
const OWN_CELL_BYTES: usize = 256 << 20;
/// Bytes of a batch a worker reads for itself, which should stay in its cache until scored.
const OWN_BATCH_BYTES: usize = 2 << 20;
/// Bytes of a batch the workers share.
const SHARED_BATCH_BYTES: usize = 32 << 20;
const MAX_BATCH_ROWS: usize = 4096;
/// Bytes one read takes at most, when it covers more than one row.
const READ_BYTES: usize = 1 << 20;
/// Unneeded bytes a read runs through rather than stop: less than a page, they cost no more I/O.
const READ_GAP: u64 = 4096;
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
    /// Whole batches each, into cells of their own.
    Rows,
    /// Every batch together, by people and block, into one set of cells.
    People,
}

// ------------------------------------------------------------------ the scored people's calls

/// Where the scored people sit in a stored row.
struct Cohort {
    count: usize,
    /// The first stored byte that holds a scored person, and the bytes from it to the last.
    start: usize,
    span: usize,
    pick: Pick,
}

enum Pick {
    /// Everyone, in stored order.
    Everyone,
    /// Kept people in stored order: the bytes that hold any.
    Ascending(Vec<KeptByte>),
    /// Kept people in another order: each one's byte and shift.
    Listed(Vec<(u32, u8)>),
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
    fn new(prep: &PreparationResult) -> Self {
        let count = prep.num_people_to_score;
        if matches!(prep.person_subset, PersonSubset::All) {
            let span = prep.bytes_per_variant as usize;
            return Self { count, start: 0, span, pick: Pick::Everyone };
        }
        let people = || prep.output_idx_to_fam_idx.iter().map(|&OriginalPersonIndex(person)| person);
        let start = people().min().unwrap_or(0) / 4;
        let end = people().max().map_or(start, |last| last / 4 + 1);
        let pick = if people().is_sorted_by(|a, b| a < b) {
            let mut bytes: Vec<KeptByte> = Vec::new();
            for person in people() {
                let at = person / 4 - start;
                if bytes.last().is_none_or(|last| last.at != at) {
                    bytes.push(KeptByte { at, keep: 0 });
                }
                if let Some(last) = bytes.last_mut() {
                    last.keep |= 1 << (person % 4);
                }
            }
            Pick::Ascending(bytes)
        } else {
            Pick::Listed(people().map(|person| (person / 4 - start, (2 * (person % 4)) as u8)).collect())
        };
        Self { count, start: start as usize, span: (end - start) as usize, pick }
    }

    /// Bytes of a packed row: whole words.
    fn row_bytes(&self) -> usize {
        self.count.div_ceil(WORD_CALLS) * 8
    }

    /// Packs the scored people's calls, in output order, from `stored`, the row's bytes from
    /// `start`. What is past the last person is zero.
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
            Pick::Ascending(bytes) => {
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
            Pick::Listed(people) => {
                out.fill(0);
                for (person, &(byte, shift)) in people.iter().enumerate() {
                    out[person / 4] |= ((stored[byte as usize] >> shift) & 3) << (2 * (person % 4));
                }
            }
        }
    }
}

// --------------------------------------------------------------------------- reading batches

/// The rows a run reads, handed out a batch at a time.
struct Genotypes<'s, 'p> {
    prep: &'p PreparationResult,
    sources: &'s [BedSource],
    /// Where each source's rows start among all of them.
    starts: Vec<u64>,
    cohort: Cohort,
    /// The required rows that some simple weight or the spool needs.
    wanted: Vec<u32>,
    batch_rows: usize,
    next: AtomicUsize,
    /// Takes the rows the complex pass reads, when the genotypes serve each row only once.
    spool: Mutex<Option<Spool<'p>>>,
}

impl Genotypes<'_, '_> {
    /// Fills `batch` with the next rows; false when there are none. After an error there are none.
    fn next<const W: usize>(&self, batch: &mut Batch<W>) -> Result<bool, PipelineError> {
        let start = self.next.fetch_add(self.batch_rows, Ordering::Relaxed).min(self.wanted.len());
        let end = self.wanted.len().min(start + self.batch_rows);
        batch.rows.clear();
        batch.rows.extend_from_slice(&self.wanted[start..end]);
        if start == end {
            return Ok(false);
        }
        self.load(batch).inspect_err(|_| self.next.store(self.wanted.len(), Ordering::Relaxed))?;
        Ok(true)
    }

    fn load<const W: usize>(&self, batch: &mut Batch<W>) -> Result<(), PipelineError> {
        let row_bytes = self.cohort.row_bytes();
        let stored_bytes = self.prep.bytes_per_variant;
        let needed = batch.rows.len() * row_bytes;
        if batch.calls.len() < needed {
            batch.calls.resize(needed, 0);
        }
        let mut at = 0;
        while at < batch.rows.len() {
            let row_at = |slot: usize| self.prep.required_bim_indices[batch.rows[slot] as usize].0;
            let source = self.starts.partition_point(|&start| start <= row_at(at)) - 1;
            let until = self.starts.get(source + 1).copied().unwrap_or(u64::MAX);
            let end = at + (at..batch.rows.len()).take_while(|&slot| row_at(slot) < until).count();
            let bed = &self.sources[source];
            batch.offsets.clear();
            for slot in at..end {
                let offset = 3 + (row_at(slot) - self.starts[source]) * stored_bytes;
                if offset + stored_bytes > bed.len() {
                    return Err(PipelineError::Io(format!(
                        "Fatal: Attempted to read past the end of the .bed source for variant at BIM row {}. The file may be truncated or inconsistent with the .bim file.",
                        row_at(slot)
                    )));
                }
                batch.offsets.push(offset + self.cohort.start as u64);
            }
            let calls = &mut batch.calls[at * row_bytes..end * row_bytes];
            let rows = &batch.rows[at..end];
            let mut keep = |first: usize, offsets: &[u64], stored: &[u8]| -> Result<(), PipelineError> {
                for (slot, &offset) in offsets.iter().enumerate() {
                    let stored = &stored[(offset - offsets[0]) as usize..][..self.cohort.span];
                    self.cohort.pack(stored, &mut calls[(first + slot) * row_bytes..][..row_bytes]);
                    if self.prep.required_is_complex().get(rows[first + slot] as usize).is_some_and(|&flag| flag != 0) {
                        let mut spool = self.spool.lock().unwrap_or_else(PoisonError::into_inner);
                        if let Some(spool) = spool.as_mut() {
                            spool.write(rows[first + slot], stored, self.cohort.start)?;
                        }
                    }
                }
                Ok(())
            };
            if serves_any_row(bed) {
                read_runs(bed, &batch.offsets, self.cohort.span, &mut batch.stored, &mut keep)?;
            } else {
                // A source that decodes or fetches its rows takes them whole, and all at once.
                let whole = stored_bytes as usize;
                for offset in &mut batch.offsets {
                    *offset -= self.cohort.start as u64;
                }
                batch.stored.resize((end - at) * whole, 0);
                bed.read_rows_positional(&batch.offsets, whole, &mut batch.stored)?;
                for (slot, stored) in batch.stored.chunks_exact(whole).enumerate() {
                    keep(slot, &[0], &stored[self.cohort.start..])?;
                }
            }
            at = end;
        }
        Ok(())
    }
}

/// Whether `bed` is a local `.bed`, which any thread may read at any place in any order.
fn serves_any_row(bed: &BedSource) -> bool {
    bed.mmap().is_some()
}

/// What the genotype files are like to read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Input {
    /// Whether every file serves any thread any row. Otherwise one thread reads, in order.
    pub(crate) any_order: bool,
    /// The bytes the files' own readers hold at once.
    held: usize,
}

impl Input {
    /// Before the files are open: what local ones are like.
    pub(crate) const UNOPENED: Self = Self { any_order: true, held: 0 };

    pub(crate) fn of(sources: &[BedSource]) -> Self {
        Self {
            any_order: sources.iter().all(serves_any_row),
            held: sources.iter().map(|bed| bed.read_buffer_bytes().saturating_add(bed.read_stack_bytes())).sum(),
        }
    }
}

/// Reads `span` bytes at each of `offsets`, joining rows that lie together into one read, and
/// gives each read to `keep`: the slot of its first row, its rows' offsets and its bytes.
fn read_runs(
    bed: &BedSource,
    offsets: &[u64],
    span: usize,
    stored: &mut Vec<u8>,
    keep: &mut impl FnMut(usize, &[u64], &[u8]) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    let mut start = 0;
    while start < offsets.len() {
        let mut reach = offsets[start] + span as u64;
        let mut end = start + 1;
        while let Some(&next) = offsets.get(end) {
            let joined = next >= reach
                && next - reach < READ_GAP
                && next + span as u64 - offsets[start] <= READ_BYTES as u64;
            if !joined {
                break;
            }
            reach = next + span as u64;
            end += 1;
        }
        let bytes = (reach - offsets[start]) as usize;
        if stored.len() < bytes {
            stored.resize(bytes, 0);
        }
        bed.read_at_positional(offsets[start], &mut stored[..bytes])?;
        keep(start, &offsets[start..end], &stored[..bytes])?;
        start = end;
    }
    Ok(())
}

// -------------------------------------------------------------------------- planning a batch

/// A batch of rows: their packed calls and how each is scored. Reused from batch to batch.
struct Batch<const W: usize> {
    /// Required row indices, and their packed calls a slot each.
    rows: Vec<u32>,
    calls: Vec<u8>,
    offsets: Vec<u64>,
    stored: Vec<u8>,
    blocks: Vec<Block<W>>,
    /// The blocks that hold rows of this batch.
    used: Vec<u32>,
    walks: Vec<Walk>,
    walk_terms: Vec<WalkTerm>,
    /// What the walked rows' usual calls add to everyone, over every batch since it was taken.
    everyone: Everyone,
}

/// `W` neighboring lanes, and the batch's rows with weights in them.
struct Block<const W: usize> {
    /// Slots of the batch.
    rows: Vec<u32>,
    terms: Vec<RowTerms<W>>,
    /// Whether a missing call counts, 0 or 1 a lane.
    counted: Vec<[i64; W]>,
    passes: Vec<Pass>,
}

/// Rows whose sums and missing counts fit one lane together, the count in the low bits.
struct Pass {
    rows: Range<usize>,
    count_bits: u32,
}

/// A row scored by adding its usual call's terms to everyone at once, and to each person with
/// another call the difference.
struct Walk {
    slot: u32,
    usual: u8,
    terms: Range<usize>,
}

/// What each call adds to one lane, and to its score's missing count, beyond the usual call.
struct WalkTerm {
    lane: u32,
    score: u32,
    adds: [i64; 4],
    counts: [u32; 4],
}

/// Lanes and counts every person's cells gain.
struct Everyone {
    lanes: Vec<i64>,
    counts: Vec<u32>,
}

impl Everyone {
    fn absorb(&mut self, other: &mut Self) {
        for (into, from) in self.lanes.iter_mut().zip(&mut other.lanes) {
            *into = into.wrapping_add(std::mem::take(from));
        }
        for (into, from) in self.counts.iter_mut().zip(&mut other.counts) {
            *into = into.wrapping_add(std::mem::take(from));
        }
    }
}

/// The bits a count up to `rows` takes.
fn count_bits(rows: usize) -> u32 {
    usize::BITS - rows.leading_zeros()
}

impl<const W: usize> Block<W> {
    fn clear(&mut self) {
        self.rows.clear();
        self.terms.clear();
        self.counted.clear();
        self.passes.clear();
    }

    /// The terms of the row at `slot`, which is the last one added or comes after it.
    fn row(&mut self, slot: u32) -> (&mut RowTerms<W>, &mut [i64; W]) {
        if self.rows.last() != Some(&slot) {
            self.rows.push(slot);
            self.terms.push([[0; W]; 4]);
            self.counted.push([0; W]);
        }
        let last = self.rows.len() - 1;
        (&mut self.terms[last], &mut self.counted[last])
    }

    /// Divides the rows into the fewest passes in order whose sums stay clear of their counts, and
    /// packs the terms for them. Gives each group of rows too large for any pass to `spill`.
    fn pack(&mut self, mut spill: impl FnMut(u32, &RowTerms<W>, &[i64; W])) {
        let fits = |bounds: &[u64; W], rows: usize| {
            bounds.iter().all(|bound| bound.leading_zeros() >= count_bits(rows) + 2)
        };
        let mut start = 0;
        let mut bounds = [0u64; W];
        let mut at = 0;
        while at < self.rows.len() {
            let end = self.rows.len().min(at + GROUP_ROWS);
            let mut with = bounds;
            for terms in &self.terms[at..end] {
                for (lane, bound) in with.iter_mut().enumerate() {
                    let most = (1..4).map(|code| terms[code][lane].unsigned_abs()).max().unwrap_or(0);
                    *bound = bound.saturating_add(most);
                }
            }
            if fits(&with, end - start) {
                bounds = with;
                at = end;
                continue;
            }
            if start < at {
                self.close(start..at);
            } else {
                for row in at..end {
                    spill(self.rows[row], &self.terms[row], &self.counted[row]);
                }
                at = end;
            }
            start = at;
            bounds = [0; W];
        }
        if start < at {
            self.close(start..at);
        }
    }

    fn close(&mut self, rows: Range<usize>) {
        let count_bits = count_bits(rows.len());
        for (terms, counted) in self.terms[rows.clone()].iter_mut().zip(&self.counted[rows.clone()]) {
            for (lane, &counted) in counted.iter().enumerate() {
                for code in &mut *terms {
                    code[lane] <<= count_bits;
                }
                terms[1][lane] += counted;
            }
        }
        self.passes.push(Pass { rows, count_bits });
    }
}

impl<const W: usize> Batch<W> {
    fn new(prep: &PreparationResult) -> Self {
        let blocks = prep.exact().stride().div_ceil(W);
        Self {
            rows: Vec::new(),
            calls: Vec::new(),
            offsets: Vec::new(),
            stored: Vec::new(),
            blocks: (0..blocks)
                .map(|_| Block { rows: Vec::new(), terms: Vec::new(), counted: Vec::new(), passes: Vec::new() })
                .collect(),
            used: Vec::new(),
            walks: Vec::new(),
            walk_terms: Vec::new(),
            everyone: Everyone::new(prep),
        }
    }

    /// Decides how each loaded row is scored and lays its weights out for that.
    fn plan(&mut self, scorer: &Scorer<'_, W>) {
        let (prep, exact, people) = (scorer.prep, scorer.exact, scorer.people);
        for block in self.used.drain(..) {
            self.blocks[block as usize].clear();
        }
        self.walks.clear();
        self.walk_terms.clear();
        let row_bytes = scorer.row_bytes;
        for (slot, &row) in self.rows.iter().enumerate() {
            let entries = prep.sparse_row_range(ReconciledVariantIndex(row));
            if entries.is_empty() {
                continue;
            }
            let scores = &prep.sparse_score_columns()[entries.clone()];
            let entries = || entries.clone().zip(scores.iter().map(|&score| score as usize));
            let codes = sample_codes(&self.calls[slot * row_bytes..][..row_bytes], people);
            let usual = (0..4).max_by_key(|&code| codes[code]).unwrap_or(0);
            let sampled: u64 = codes.iter().sum();
            let others = sampled - codes[usual];
            let (mut lanes, mut blocks, mut last) = (0usize, 0usize, usize::MAX);
            for (entry, score) in entries() {
                exact.for_each_lane_term(entry, score, |lane, _| {
                    lanes += 1;
                    blocks += usize::from(lane / W != last);
                    last = lane / W;
                });
            }
            let slot = slot as u32;
            if scorer.walks(others as f64 / sampled as f64, lanes, blocks) {
                let first = self.walk_terms.len();
                for (entry, score) in entries() {
                    let mut counted = exact.counts_missing(entry);
                    exact.for_each_lane_term(entry, score, |lane, [missing, one, two]| {
                        // An entry with two lanes counts its missing call in the first.
                        let counts = u32::from(std::mem::take(&mut counted));
                        self.walk_terms.push(WalkTerm {
                            lane: lane as u32,
                            score: score as u32,
                            adds: [0, missing, one, two],
                            counts: [0, counts, 0, 0],
                        });
                    });
                }
                self.everyone.center(&mut self.walk_terms[first..], usual);
                if others == 0 && sampled == people as u64 {
                    self.walk_terms.truncate(first);
                } else {
                    self.walks.push(Walk { slot, usual: usual as u8, terms: first..self.walk_terms.len() });
                }
                continue;
            }
            for (entry, score) in entries() {
                let mut counted = exact.counts_missing(entry);
                exact.for_each_lane_term(entry, score, |lane, [missing, one, two]| {
                    let block = &mut self.blocks[lane / W];
                    if block.rows.is_empty() {
                        self.used.push((lane / W) as u32);
                    }
                    let (terms, counts) = block.row(slot);
                    let lane = lane % W;
                    terms[1][lane] = terms[1][lane].wrapping_add(missing);
                    terms[2][lane] = terms[2][lane].wrapping_add(one);
                    terms[3][lane] = terms[3][lane].wrapping_add(two);
                    counts[lane] += i64::from(std::mem::take(&mut counted));
                });
            }
        }
        for &block in &self.used {
            self.blocks[block as usize].pack(|slot, terms, counted| {
                let first = self.walk_terms.len();
                for lane in 0..W {
                    if counted[lane] != 0 || terms.iter().any(|code| code[lane] != 0) {
                        let at = block as usize * W + lane;
                        self.walk_terms.push(WalkTerm {
                            lane: at as u32,
                            score: scorer.lane_scores[at],
                            adds: [0, terms[1][lane], terms[2][lane], terms[3][lane]],
                            counts: [0, counted[lane] as u32, 0, 0],
                        });
                    }
                }
                self.walks.push(Walk { slot, usual: 0, terms: first..self.walk_terms.len() });
            });
        }
    }
}

impl Everyone {
    fn new(prep: &PreparationResult) -> Self {
        Self { lanes: vec![0; prep.exact().stride()], counts: vec![0; prep.score_names.len()] }
    }

    /// Gives everyone the `usual` call of a row, and leaves in its terms what the others differ by.
    fn center(&mut self, terms: &mut [WalkTerm], usual: usize) {
        for term in terms {
            let (add, count) = (term.adds[usual], term.counts[usual]);
            let lane = &mut self.lanes[term.lane as usize];
            *lane = lane.wrapping_add(add);
            let missing = &mut self.counts[term.score as usize];
            *missing = missing.wrapping_add(count);
            term.adds = term.adds.map(|other| other.wrapping_sub(add));
            term.counts = term.counts.map(|other| other.wrapping_sub(count));
        }
    }
}

// --------------------------------------------------------------------------- scoring a batch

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
    fn new(prep: &PreparationResult, lanes: &'a mut [i64], counts: &'a mut [u32]) -> Self {
        let (people, stride, scores) = (prep.num_people_to_score, prep.exact().stride(), prep.score_names.len());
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
}

impl<const W: usize> JobScratch<W> {
    fn new() -> Self {
        Self { kernel: Scratch::default(), sums: Vec::new() }
    }
}

/// What every batch of a run is scored with.
struct Scorer<'a, const W: usize> {
    prep: &'a PreparationResult,
    exact: &'a ExactPlan,
    people: usize,
    row_bytes: usize,
    dispatch: Dispatch,
    /// Each lane's score.
    lane_scores: Vec<u32>,
}

impl<const W: usize> Scorer<'_, W> {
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
        let people = WALK_CELL_BYTES / (self.exact.stride() * size_of::<i64>());
        people.clamp(64, JOB_PEOPLE) / WORD_CALLS * WORD_CALLS
    }

    /// Adds a planned batch to everyone, one job after another.
    fn score_alone(&self, batch: &Batch<W>, cells: &Cells<'_>, scratch: &mut JobScratch<W>) {
        for job in 0..self.walk_jobs(batch) {
            self.walk_job(batch, job, cells);
        }
        for job in 0..self.table_jobs(batch) {
            self.table_job(batch, job, cells, scratch);
        }
    }

    /// Adds a planned batch to everyone, its jobs spread over the rayon pool.
    fn score_together(&self, batch: &Batch<W>, cells: &Cells<'_>, scratch: &[Mutex<JobScratch<W>>]) {
        (0..self.walk_jobs(batch)).into_par_iter().with_max_len(1).for_each(|job| self.walk_job(batch, job, cells));
        (0..self.table_jobs(batch)).into_par_iter().with_max_len(1).for_each(|job| {
            let worker = rayon::current_thread_index().unwrap_or(0) % scratch.len();
            let mut scratch = scratch[worker].lock().unwrap_or_else(PoisonError::into_inner);
            self.table_job(batch, job, cells, &mut scratch);
        });
    }

    fn walk_jobs(&self, batch: &Batch<W>) -> usize {
        if batch.walks.is_empty() { 0 } else { self.people.div_ceil(self.walk_people()) }
    }

    fn table_jobs(&self, batch: &Batch<W>) -> usize {
        batch.used.len() * self.people.div_ceil(JOB_PEOPLE)
    }

    /// Every walked row for one range of people, which no other walk job has.
    fn walk_job(&self, batch: &Batch<W>, job: usize, cells: &Cells<'_>) {
        let first = job * self.walk_people();
        let people = self.walk_people().min(self.people - first);
        let bytes = people.div_ceil(WORD_CALLS) * 8;
        for walk in &batch.walks {
            let row = &batch.calls[walk.slot as usize * self.row_bytes + first / 4..][..bytes];
            let terms = &batch.walk_terms[walk.terms.clone()];
            let usual_counts = walk.usual == 1;
            for_each_other(row, walk.usual, people, |at, code| {
                let person = first + at;
                let code = usize::from(code & 3);
                // SAFETY: this job alone has these people while the walks of a batch run.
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
    fn table_job(&self, batch: &Batch<W>, job: usize, cells: &Cells<'_>, scratch: &mut JobScratch<W>) {
        let ranges = self.people.div_ceil(JOB_PEOPLE);
        let index = batch.used[job / ranges] as usize;
        let block = &batch.blocks[index];
        let first = job % ranges * JOB_PEOPLE;
        let people = JOB_PEOPLE.min(self.people - first);
        let lanes = index * W..self.lane_scores.len().min((index + 1) * W);
        // One lane a score, so a block's lanes and counts are the same places.
        let paired = self.exact.one_lane_per_score();
        scratch.sums.resize(people.max(scratch.sums.len()), [0; W]);
        let sums = &mut scratch.sums[..people];
        for pass in &block.passes {
            sums.fill([0; W]);
            let (rows, terms) = (&block.rows[pass.rows.clone()], &block.terms[pass.rows.clone()]);
            add_rows(&batch.calls, self.row_bytes, rows, terms, first, sums, &mut scratch.kernel);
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
                        *count += missing;
                    }
                } else {
                    for ((lane, cell), &sum) in lanes.clone().zip(cell).zip(sum) {
                        let (sum, missing) = unpack(sum, pass.count_bits);
                        *cell = cell.wrapping_add(sum);
                        if missing != 0 {
                            // SAFETY: a score's lanes may lie in two blocks, so its count is
                            // only added to atomically while tables run.
                            unsafe { cells.count_together(person, self.lane_scores[lane] as usize, missing) };
                        }
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------- a run's shape

/// How a run divides its work, and what it holds in memory at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    /// Workers with cells of their own; 0 when they share one set.
    own: usize,
    /// Threads that read ahead; 0 when each worker reads its own batches.
    readers: usize,
    batches: usize,
    batch_rows: usize,
}

/// The sizes a run's shape follows from.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    /// One set of cells and counts.
    cells: usize,
    /// What each row of a batch holds.
    row: usize,
    /// What a batch reads at once, beside its rows.
    read: usize,
    /// A worker's table buffers.
    scratch: usize,
    /// The stack of a thread the run starts. The pool's are there already.
    stack: usize,
    /// The score plan, and what else the process and the files' readers hold.
    fixed: usize,
    rows: usize,
    threads: usize,
    any_order: bool,
}

impl Sizes {
    fn of(prep: &PreparationResult, budget: MemoryBudget, input: Input) -> Self {
        let exact = prep.exact();
        let people = prep.num_people_to_score;
        let width = block_width(exact.stride());
        let rows = prep.required_bim_indices.len();
        let entries = prep.sparse_score_columns().len();
        let blocks = entries.div_ceil(rows.max(1)).min(exact.stride().div_ceil(width));
        let stored = usize::try_from(prep.bytes_per_variant).unwrap_or(usize::MAX);
        let lane_bytes = people.saturating_mul(exact.stride()).saturating_mul(size_of::<i64>());
        let count_bytes = people.saturating_mul(prep.score_names.len()).saturating_mul(size_of::<u32>());
        let tables = match width {
            1 => Scratch::<1>::BYTES,
            4 => Scratch::<4>::BYTES,
            _ => Scratch::<8>::BYTES,
        };
        Self {
            cells: lane_bytes.saturating_add(count_bytes),
            // A block's terms and counted flags sit in vectors that may hold twice what they need.
            row: (people.div_ceil(WORD_CALLS) * 8)
                .saturating_add(if input.any_order { 0 } else { stored })
                .saturating_add(blocks * 2 * 5 * width * size_of::<i64>() + 64),
            read: if input.any_order { READ_BYTES.max(stored).min(rows.saturating_mul(stored)) } else { 0 },
            scratch: tables + JOB_PEOPLE.min(people) * width * size_of::<i64>(),
            stack: thread_stack_bytes(),
            // The budget is read after preparation, so what that left resident is not free, but
            // counts toward the peak; the plan is part of it.
            fixed: prep.csr_heap_bytes().max(budget.resident_bytes()).saturating_add(input.held),
            rows: rows.max(1),
            threads: rayon::current_num_threads().max(1),
            any_order: input.any_order,
        }
    }

    fn bytes(&self, shape: Shape) -> usize {
        // The monitor that shows progress, the readers, and the workers beside them that are not
        // the pool's.
        let started = 1 + shape.readers + if shape.readers > 0 { shape.own } else { 0 };
        let batch = shape.batch_rows.saturating_mul(self.row).saturating_add(self.read);
        self.cells
            .saturating_mul(shape.own.max(1))
            .saturating_add(batch.saturating_mul(shape.batches))
            .saturating_add(self.scratch.saturating_mul(self.threads))
            .saturating_add(self.stack.saturating_mul(started))
            .saturating_add(self.fixed)
    }

    /// Rows of a batch of about `bytes`: whole table steps, and enough batches for every thread.
    fn batch_rows(&self, bytes: usize, batches: usize) -> usize {
        let rows = (bytes / self.row).min(self.rows.div_ceil(batches)).clamp(GROUP_ROWS, MAX_BATCH_ROWS);
        if rows >= 64 { rows / 64 * 64 } else { rows / GROUP_ROWS * GROUP_ROWS }
    }

    /// The fastest shape within `budget` bytes, or the least any shape needs.
    fn shape(&self, split: Split, budget: usize) -> Result<Shape, usize> {
        let readers = if self.any_order { (self.threads / 2).clamp(1, 8) } else { 1 };
        let own = |workers: usize| {
            let readers = if self.any_order { 0 } else { readers };
            Shape {
                own: workers,
                readers,
                batches: workers + 2 * readers,
                batch_rows: self.batch_rows(OWN_BATCH_BYTES, 4 * workers),
            }
        };
        let shared = |readers: usize, bytes: usize| Shape {
            own: 0,
            readers,
            batches: readers + 2,
            batch_rows: self.batch_rows(bytes, 1),
        };
        let mut shapes = Vec::new();
        if split == Split::Rows
            || split == Split::Decide
                && (self.threads == 1 || self.cells.saturating_mul(self.threads) <= OWN_CELL_BYTES)
        {
            shapes.push(own(self.threads));
        }
        if split != Split::Rows {
            shapes.extend([shared(readers, SHARED_BATCH_BYTES), shared(readers.min(2), SHARED_BATCH_BYTES / 8), shared(1, 0)]);
        }
        let least = shapes.iter().map(|&shape| self.bytes(shape)).min().unwrap_or(usize::MAX);
        shapes.into_iter().find(|&shape| self.bytes(shape) <= budget).ok_or(least)
    }
}

/// The shape a run takes within `budget`, with what it is expected to hold at its peak; an error
/// when no shape fits.
pub(crate) fn plan_shape(
    prep: &PreparationResult,
    budget: MemoryBudget,
    split: Split,
    input: Input,
) -> Result<(Shape, usize), PipelineError> {
    let sizes = Sizes::of(prep, budget, input);
    match sizes.shape(split, budget.max_ram_bytes()) {
        Ok(shape) => Ok((shape, sizes.bytes(shape))),
        Err(least) => Err(PipelineError::Compute(format!(
            "Scoring requires at least {} for {} people and {} scores ({} of cells, {} for the score plan and what this process already holds), exceeding the {} memory budget. Reduce the kept cohort or score panel.",
            format_bytes(least),
            prep.num_people_to_score,
            prep.score_names.len(),
            format_bytes(sizes.cells),
            format_bytes(sizes.fixed),
            format_bytes(budget.max_ram_bytes()),
        ))),
    }
}

// -------------------------------------------------------------------------------------- runs

/// The lanes a block takes in a plan of `lanes`.
fn block_width(lanes: usize) -> usize {
    match lanes {
        0 | 1 => 1,
        2..=4 => 4,
        _ => 8,
    }
}

/// How a run scores, beyond what its plan says.
pub(crate) struct Settings<'a> {
    pub(crate) budget: MemoryBudget,
    pub(crate) dispatch: Dispatch,
    pub(crate) split: Split,
    /// Counts the rows scored, for whoever shows progress.
    pub(crate) scored: &'a AtomicU64,
}

/// What a run gives: every scored person's cells and missing counts from the plan's simple
/// weights, and the spool it was given, holding the rows the complex pass needs.
type Outcome<'p> = (Vec<i64>, Vec<u32>, Option<Spool<'p>>);

/// Scores the plan's rows `wanted`, which [`wanted_rows`] gives.
pub(crate) fn run<'p>(
    prep: &'p PreparationResult,
    sources: &[BedSource],
    wanted: Vec<u32>,
    spool: Option<Spool<'p>>,
    settings: &Settings<'_>,
) -> Result<Outcome<'p>, PipelineError> {
    match block_width(prep.exact().stride()) {
        1 => run_blocks::<1>(prep, sources, wanted, spool, settings),
        4 => run_blocks::<4>(prep, sources, wanted, spool, settings),
        _ => run_blocks::<8>(prep, sources, wanted, spool, settings),
    }
}

/// The required rows a run reads: those with a simple weight and, when it `spools`, those the
/// complex pass needs.
pub(crate) fn wanted_rows(prep: &PreparationResult, spools: bool) -> Vec<u32> {
    let offsets = prep.sparse_row_offsets();
    let complex = prep.required_is_complex();
    (0..prep.required_bim_indices.len())
        .filter(|&row| offsets[row] < offsets[row + 1] || (spools && complex.get(row).is_some_and(|&flag| flag != 0)))
        .map(|row| row as u32)
        .collect()
}

/// A worker's cells, or the run's.
struct Part {
    cells: Vec<i64>,
    counts: Vec<u32>,
    everyone: Everyone,
}

impl Part {
    fn new(prep: &PreparationResult) -> Self {
        let people = prep.num_people_to_score;
        // Zeroed pages come from the system untouched, so the worker that adds to one places it.
        Self {
            cells: vec![0; people * prep.exact().stride()],
            counts: vec![0; people * prep.score_names.len()],
            everyone: Everyone::new(prep),
        }
    }
}

/// A batch read and planned, or why there is none.
type Read<const W: usize> = Result<Batch<W>, PipelineError>;

/// Scores every batch that comes from `full` into `part`, and hands each back to `free`. Ends when
/// the readers have stopped, or at an error of theirs.
fn consume<const W: usize>(
    prep: &PreparationResult,
    (full, free): (&Receiver<Read<W>>, &Sender<Batch<W>>),
    scored: &AtomicU64,
    part: &mut Part,
    mut score: impl FnMut(&Batch<W>, &Cells<'_>),
) -> Result<(), PipelineError> {
    let cells = Cells::new(prep, &mut part.cells, &mut part.counts);
    for batch in full {
        let mut batch = batch?;
        score(&batch, &cells);
        scored.fetch_add(batch.rows.len() as u64, Ordering::Relaxed);
        part.everyone.absorb(&mut batch.everyone);
        // The channel holds every batch there is, so this never waits; with no reader left to
        // take one, it fails, and the batch is done with.
        let _ = free.send(batch);
    }
    Ok(())
}

fn run_blocks<'p, const W: usize>(
    prep: &'p PreparationResult,
    sources: &[BedSource],
    wanted: Vec<u32>,
    spool: Option<Spool<'p>>,
    settings: &Settings<'_>,
) -> Result<Outcome<'p>, PipelineError> {
    let (shape, _) = plan_shape(prep, settings.budget, settings.split, Input::of(sources))?;
    let cohort = Cohort::new(prep);
    if cohort.count == 0 {
        return Ok((Vec::new(), Vec::new(), spool));
    }
    let scorer = Scorer::<W> {
        prep,
        exact: prep.exact(),
        people: cohort.count,
        row_bytes: cohort.row_bytes(),
        dispatch: settings.dispatch,
        lane_scores: prep.exact().lane_scores(),
    };
    let genotypes = Genotypes {
        prep,
        sources,
        starts: match &prep.pipeline_kind {
            PipelineKind::SingleFile(_) => vec![0],
            PipelineKind::MultiFile(boundaries) => boundaries.iter().map(|file| file.starting_global_index).collect(),
        },
        cohort,
        wanted,
        batch_rows: shape.batch_rows,
        next: AtomicUsize::new(0),
        spool: Mutex::new(spool),
    };
    let parts = if shape.readers == 0 {
        read_and_score(&genotypes, &scorer, shape, settings.scored)?
    } else {
        read_ahead(&genotypes, &scorer, shape, settings.scored)?
    };
    let spool = genotypes.spool.into_inner().unwrap_or_else(PoisonError::into_inner);
    let (cells, counts) = gather(parts, prep);
    Ok((cells, counts, spool))
}

/// Each worker reads, plans and scores batches of its own, into cells of its own.
fn read_and_score<const W: usize>(
    genotypes: &Genotypes<'_, '_>,
    scorer: &Scorer<'_, W>,
    shape: Shape,
    scored: &AtomicU64,
) -> Result<Vec<Part>, PipelineError> {
    let prep = scorer.prep;
    (0..shape.own.max(1))
        .into_par_iter()
        .with_max_len(1)
        .map(|_| -> Result<Part, PipelineError> {
            let mut part = Part::new(prep);
            let mut batch = Batch::<W>::new(prep);
            let mut scratch = JobScratch::new();
            let cells = Cells::new(prep, &mut part.cells, &mut part.counts);
            while genotypes.next(&mut batch)? {
                batch.plan(scorer);
                scorer.score_alone(&batch, &cells, &mut scratch);
                scored.fetch_add(batch.rows.len() as u64, Ordering::Relaxed);
            }
            part.everyone.absorb(&mut batch.everyone);
            Ok(part)
        })
        .collect()
}

/// Readers read and plan batches ahead of the workers, which score each into cells of their own
/// or, sharing one set, all together.
fn read_ahead<const W: usize>(
    genotypes: &Genotypes<'_, '_>,
    scorer: &Scorer<'_, W>,
    shape: Shape,
    scored: &AtomicU64,
) -> Result<Vec<Part>, PipelineError> {
    let prep = scorer.prep;
    std::thread::scope(|threads| -> Result<Vec<Part>, PipelineError> {
        let (full_tx, full_rx) = bounded::<Read<W>>(shape.batches);
        let (free_tx, free_rx) = bounded::<Batch<W>>(shape.batches);
        for _ in 0..shape.batches {
            // Room for each, and the other end is open.
            let _ = free_tx.send(Batch::new(prep));
        }
        for _ in 0..shape.readers {
            let (full, free) = (full_tx.clone(), free_rx.clone());
            threads.spawn(move || {
                for mut batch in free {
                    match genotypes.next(&mut batch) {
                        Ok(true) => batch.plan(scorer),
                        Ok(false) => break,
                        Err(error) => {
                            let _ = full.send(Err(error));
                            break;
                        }
                    }
                    if full.send(Ok(batch)).is_err() {
                        break;
                    }
                }
            });
        }
        // Only the readers hold these ends now: the batches end when the readers do. In the same
        // way the readers end when nothing is left that could hand them a batch, which after an
        // error is when this function returns.
        std::mem::drop((full_tx, free_rx));
        if shape.own == 0 {
            let scratch: Vec<_> = (0..rayon::current_num_threads().max(1)).map(|_| Mutex::new(JobScratch::new())).collect();
            let mut part = Part::new(prep);
            consume(prep, (&full_rx, &free_tx), scored, &mut part, |batch, cells| {
                scorer.score_together(batch, cells, &scratch);
            })?;
            return Ok(vec![part]);
        }
        let workers: Vec<_> = (0..shape.own)
            .map(|_| {
                let (full, free) = (full_rx.clone(), free_tx.clone());
                threads.spawn(move || -> Result<Part, PipelineError> {
                    let mut part = Part::new(prep);
                    let mut scratch = JobScratch::new();
                    consume(prep, (&full, &free), scored, &mut part, |batch, cells| {
                        scorer.score_alone(batch, cells, &mut scratch);
                    })?;
                    Ok(part)
                })
            })
            .collect();
        std::mem::drop((full_rx, free_tx));
        workers
            .into_iter()
            .map(|worker| {
                worker.join().unwrap_or_else(|_| Err(PipelineError::Compute("A scoring worker panicked.".to_string())))
            })
            .collect()
    })
}

/// Adds the parts into the first, and to every person what all of them gain.
fn gather(mut parts: Vec<Part>, prep: &PreparationResult) -> (Vec<i64>, Vec<u32>) {
    const TOGETHER: usize = 1 << 14;
    let mut total = parts.swap_remove(0);
    for part in &mut parts {
        total.everyone.absorb(&mut part.everyone);
    }
    if !parts.is_empty() {
        total.cells.par_chunks_mut(TOGETHER).enumerate().for_each(|(chunk, cells)| {
            for part in &parts {
                for (cell, add) in cells.iter_mut().zip(&part.cells[chunk * TOGETHER..]) {
                    *cell = cell.wrapping_add(*add);
                }
            }
        });
        total.counts.par_chunks_mut(TOGETHER).enumerate().for_each(|(chunk, counts)| {
            for part in &parts {
                for (count, add) in counts.iter_mut().zip(&part.counts[chunk * TOGETHER..]) {
                    *count = count.wrapping_add(*add);
                }
            }
        });
    }
    let Part { mut cells, mut counts, everyone } = total;
    if everyone.lanes.iter().any(|&lane| lane != 0) {
        cells.par_chunks_mut(prep.exact().stride()).with_min_len(64).for_each(|person| {
            for (cell, add) in person.iter_mut().zip(&everyone.lanes) {
                *cell = cell.wrapping_add(*add);
            }
        });
    }
    if everyone.counts.iter().any(|&count| count != 0) {
        counts.par_chunks_mut(prep.score_names.len()).with_min_len(64).for_each(|person| {
            for (count, add) in person.iter_mut().zip(&everyone.counts) {
                *count = count.wrapping_add(*add);
            }
        });
    }
    (cells, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let some: Vec<usize> = (0..people).filter(|_| rng.next() % 3 != 0).collect();
            let few: Vec<usize> = (0..people).filter(|person| person % 90 == 4).collect();
            let turned: Vec<usize> = some.iter().rev().copied().collect();
            for kept in [some, few, turned] {
                let first = kept.iter().min().map_or(0, |person| person / 4);
                let ascending = kept.is_sorted();
                let pick = if ascending {
                    let mut bytes: Vec<KeptByte> = Vec::new();
                    for &person in &kept {
                        let at = (person / 4 - first) as u32;
                        if bytes.last().is_none_or(|last| last.at != at) {
                            bytes.push(KeptByte { at, keep: 0 });
                        }
                        bytes.last_mut().unwrap().keep |= 1 << (person % 4);
                    }
                    Pick::Ascending(bytes)
                } else {
                    Pick::Listed(kept.iter().map(|&p| ((p / 4 - first) as u32, (2 * (p % 4)) as u8)).collect())
                };
                let cohort = Cohort { count: kept.len(), start: first, span: stored.len() - first, pick };
                let mut out = vec![0xffu8; cohort.row_bytes()];
                cohort.pack(&stored[first..], &mut out);
                for (at, &person) in kept.iter().enumerate() {
                    assert_eq!((out[at / 4] >> (2 * (at % 4))) & 3, call(person), "people {people} at {at}");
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
            let mut block = Block::<4> {
                rows: (0..rows as u32).collect(),
                terms: vec![term(size); rows],
                counted: vec![[1, 1, 0, 0]; rows],
                passes: Vec::new(),
            };
            let mut spills = 0;
            block.pack(|_, terms, counted| {
                assert_eq!((terms, counted), (&term(size), &[1, 1, 0, 0]));
                spills += 1;
            });
            assert_eq!(spills, spilled);
            assert!(block.passes.len() <= most_passes, "{} passes at {size}", block.passes.len());
            let mut covered = 0;
            for pass in &block.passes {
                assert_eq!(pass.rows.start, covered);
                covered = pass.rows.end;
                // Everyone missing everywhere, then everyone with two doses.
                for (code, want_count) in [(1usize, pass.rows.len() as u32), (3, 0)] {
                    let lane = block.terms[pass.rows.clone()].iter().fold(0i64, |sum, terms| sum + terms[code][0]);
                    assert_eq!(unpack(lane, pass.count_bits), (2 * size * pass.rows.len() as i64, want_count));
                }
            }
            assert_eq!(covered + spilled, rows);
        }
    }

    #[test]
    fn a_shape_shares_cells_once_copies_are_large_and_shrinks_to_the_budget() {
        let sizes = Sizes {
            cells: 1 << 20,
            row: 1000,
            read: 1 << 20,
            scratch: 1 << 18,
            stack: 2 << 20,
            fixed: 0,
            rows: 1_000_000,
            threads: 16,
            any_order: true,
        };
        let few = sizes.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((few.own, few.readers), (16, 0));
        let many = Sizes { cells: 1 << 30, ..sizes };
        let shared = many.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((shared.own, shared.readers), (0, 8));
        let tight = many.shape(Split::Decide, many.bytes(shared) - 1).unwrap();
        assert!(many.bytes(tight) < many.bytes(shared) && tight.own == 0);
        let least = many.shape(Split::Decide, 1 << 30).unwrap_err();
        assert!(least > 1 << 30 && many.shape(Split::Decide, least).is_ok());
        let one_reader = Sizes { any_order: false, ..sizes }.shape(Split::Decide, usize::MAX).unwrap();
        assert_eq!((one_reader.own, one_reader.readers), (16, 1));
    }
}
