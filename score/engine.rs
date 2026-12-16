//! One pass over the genotypes that adds every score's variants to every scored person's cells.
//!
//! The rows some score uses are read in batches, straight to where they are stored; the rest of
//! the file is never touched. Reading a batch packs the scored people's calls together, makes the
//! rows of the sites it completes ([`SitePlan`]) and plans them all: a row whose calls are mostly
//! alike is walked ([`Walk`]), any other goes to the blocks of lanes it has weights in ([`Block`]),
//! so a row costs nothing in the scores that lack it.
//!
//! The work is split one of two ways ([`Split`]). With few cells, each worker scores whole batches
//! into cells of its own, and the copies are added at the end. With many, there is one set of
//! cells, the workers share each batch by people and by block, and other threads read ahead.
//! Cells are integers that add with wrapping arithmetic, so every way gives the same bits.

use crate::pipeline_error::PipelineError;
use crate::score::cells::{ExactPlan, LaneTerm};
use crate::score::complex::{Conflict, DerivedRow, SitePlan, plan_sites};
use crate::score::io::BedSource;
use crate::score::kernel::{
    GROUP_ROWS, RowTerms, Scratch, WORD_CALLS, add_rows, for_each_other, sample_codes, unpack,
};
use crate::score::pipeline::{MemoryBudget, format_bytes, thread_stack_bytes};
use crate::score::types::{PersonSubset, PipelineKind, PreparationResult};
use ahash::AHashMap;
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
/// Bytes of rows in a batch a worker reads for itself, which should stay in its cache until scored.
const OWN_BATCH_BYTES: usize = 4 << 20;
/// Bytes of rows in a batch the workers share.
const SHARED_BATCH_BYTES: usize = 32 << 20;
const MAX_BATCH_ROWS: usize = 4096;
/// Bytes one read takes at most, when it covers more than one row.
const READ_BYTES: usize = 1 << 20;
/// Unneeded bytes a read runs through rather than stop: they take less time than another read does
/// from a disk, and about as little as one from memory.
const READ_GAP: u64 = 64 << 10;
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

// ------------ the scored people's calls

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
    fn new(prep: &PreparationResult) -> Self {
        match &prep.person_subset {
            PersonSubset::All => {
                Self { count: prep.num_people_to_score, start: 0, span: prep.bytes_per_variant as usize, pick: Pick::Everyone }
            }
            PersonSubset::Indices(people) => Self::of(people),
        }
    }

    /// The people kept, by their places in a stored row, ascending.
    fn of(people: &[u32]) -> Self {
        let start = people.first().map_or(0, |first| first / 4);
        let end = people.last().map_or(start, |last| last / 4 + 1);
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
        Self { count: people.len(), start: start as usize, span: (end - start) as usize, pick: Pick::Kept(bytes) }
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

// ------------ reading batches

/// The rows a run reads, handed out a batch at a time.
struct Genotypes<'a> {
    prep: &'a PreparationResult,
    sources: &'a [BedSource],
    /// Where each source's rows start among all of them.
    starts: Vec<u64>,
    cohort: Cohort,
    /// In the order of their last rows. A site belongs to the batch that reads that row.
    sites: Vec<SitePlan>,
    /// The row each batch ends before.
    ends: Vec<u32>,
    /// The most room a batch keeps from one use to the next.
    keep: usize,
    next: AtomicUsize,
    /// With files that give each row once, what later batches need of earlier ones.
    ahead: Option<Mutex<Ahead>>,
}

/// Rows of sites that later batches complete. Holds only while batches are read strictly in order, by
/// one reader, and while the sites come in the order of their last rows, so that `until` keeps the
/// last site that reads a row.
struct Ahead {
    /// The last row of the last site that reads each row which is not its site's last.
    until: AHashMap<u32, u32>,
    /// The packed calls of those read so far and still needed.
    held: AHashMap<u32, Vec<u8>>,
}

impl Ahead {
    fn new(sites: &[SitePlan]) -> Self {
        let rows = sites.iter().flat_map(|site| site.rows.iter().map(move |&row| (row, site.last)));
        Self { until: rows.filter(|(row, last)| row < last).collect(), held: AHashMap::new() }
    }

    /// The most rows held at once: those far ahead of their site's last, and a few near it.
    fn most(&self) -> usize {
        const NEAR: u32 = 16;
        let far = self.until.iter().filter(|&(row, last)| last - row > NEAR).count();
        far + self.until.len().min(NEAR as usize)
    }

    /// Keeps what the rows from `end` on need of `rows`, and drops what they do not.
    fn keep(&mut self, rows: &[u32], calls: &[u8], row_bytes: usize, end: u32) {
        if self.until.is_empty() {
            return;
        }
        for (row, calls) in rows.iter().zip(calls.chunks_exact(row_bytes)) {
            if self.until.get(row).is_some_and(|&last| last >= end) {
                self.held.insert(*row, calls.to_vec());
            }
        }
        self.held.retain(|row, _| self.until[row] >= end);
    }
}

impl Genotypes<'_> {
    /// Fills `batch` with the next rows; false when there are none. After an error there are none.
    fn next<const W: usize>(&self, batch: &mut Batch<W>) -> Result<bool, PipelineError> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(&end) = self.ends.get(index) else {
            return Ok(false);
        };
        let start = if index == 0 { 0 } else { self.ends[index - 1] };
        if batch.room() > self.keep {
            let mut large = std::mem::replace(batch, Batch::new(self.prep));
            batch.tally.absorb(&mut large.tally);
        }
        self.load(batch, start..end).inspect_err(|_| self.next.store(self.ends.len(), Ordering::Relaxed))?;
        Ok(true)
    }

    /// Reads the required rows `own` and makes the rows of the sites they complete.
    fn load<const W: usize>(&self, batch: &mut Batch<W>, own: Range<u32>) -> Result<(), PipelineError> {
        let row_bytes = self.cohort.row_bytes();
        batch.sites = self.sites.partition_point(|site| site.last < own.start)
            ..self.sites.partition_point(|site| site.last < own.end);
        let sites = &self.sites[batch.sites.clone()];
        batch.rows.clear();
        batch.rows.extend(sites.iter().flat_map(|site| &site.rows).filter(|&&row| row < own.start));
        batch.rows.sort_unstable();
        batch.rows.dedup();
        batch.earlier = batch.rows.len();
        batch.rows.extend(own.clone());
        let read = batch.rows.len() * row_bytes;
        let made = sites.iter().map(|site| site.derived.len()).sum::<usize>() * row_bytes;
        lengthen(&mut batch.calls, read + made);
        let mut ahead = self.ahead.as_ref().map(|ahead| ahead.lock().unwrap_or_else(PoisonError::into_inner));
        let earlier = batch.earlier;
        if let Some(ahead) = &ahead {
            for (row, calls) in batch.rows[..earlier].iter().zip(batch.calls.chunks_exact_mut(row_bytes)) {
                calls.copy_from_slice(&ahead.held[row]);
            }
        }
        self.read(batch, if ahead.is_some() { earlier } else { 0 })?;
        let (calls, mut made) = batch.calls.split_at_mut(read);
        if let Some(ahead) = &mut ahead {
            ahead.keep(&batch.rows[earlier..], &calls[earlier * row_bytes..], row_bytes, own.end);
        }
        for site in sites {
            let rows: Vec<&[u8]> = site
                .rows
                .iter()
                .map(|&row| &calls[batch.rows.partition_point(|&other| other < row) * row_bytes..][..row_bytes])
                .collect();
            let (out, rest) = std::mem::take(&mut made).split_at_mut(site.derived.len() * row_bytes);
            site.derive(&rows, self.cohort.count, out, &mut batch.tally.conflicts);
            made = rest;
        }
        Ok(())
    }

    /// Reads and packs the batch's rows from slot `at` on.
    fn read<const W: usize>(&self, batch: &mut Batch<W>, mut at: usize) -> Result<(), PipelineError> {
        let row_bytes = self.cohort.row_bytes();
        let stored_bytes = self.prep.bytes_per_variant;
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
            let mut pack = |first: usize, offsets: &[u64], stored: &[u8]| {
                for (slot, &offset) in offsets.iter().enumerate() {
                    let stored = &stored[(offset - offsets[0]) as usize..][..self.cohort.span];
                    self.cohort.pack(stored, &mut calls[(first + slot) * row_bytes..][..row_bytes]);
                }
            };
            if serves_any_row(bed) {
                read_runs(bed, &batch.offsets, self.cohort.span, &mut batch.stored, &mut pack)?;
            } else {
                // A source that decodes or fetches its rows takes them whole, and all at once.
                let whole = stored_bytes as usize;
                for offset in &mut batch.offsets {
                    *offset -= self.cohort.start as u64;
                }
                lengthen(&mut batch.stored, (end - at) * whole);
                let stored = &mut batch.stored[..(end - at) * whole];
                bed.read_rows_positional(&batch.offsets, whole, stored)?;
                for (slot, stored) in stored.chunks_exact(whole).enumerate() {
                    pack(slot, &[0], &stored[self.cohort.start..]);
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

/// Makes `bytes` hold at least `len`, in no more room than that takes or was there.
fn lengthen(bytes: &mut Vec<u8>, len: usize) {
    if bytes.len() < len {
        bytes.reserve_exact(len - bytes.len());
        bytes.resize(len, 0);
    }
}

/// Reads `span` bytes at each of `offsets`, joining rows that lie together into one read, and
/// gives each read to `pack`: the slot of its first row, its rows' offsets and its bytes.
fn read_runs(
    bed: &BedSource,
    offsets: &[u64],
    span: usize,
    stored: &mut Vec<u8>,
    pack: &mut impl FnMut(usize, &[u64], &[u8]),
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
        lengthen(stored, bytes);
        bed.read_at_positional(offsets[start], &mut stored[..bytes])?;
        pack(start, &offsets[start..end], &stored[..bytes]);
        start = end;
    }
    Ok(())
}

// ------------ planning a batch

/// A batch of rows: their packed calls and how each is scored. Reused from batch to batch.
struct Batch<const W: usize> {
    /// The required rows read, ascending, and how many of them are earlier batches' rows, here for
    /// a site and scored already.
    rows: Vec<u32>,
    earlier: usize,
    /// The sites the batch completes.
    sites: Range<usize>,
    /// Packed calls, a slot each: those of `rows`, then the rows made of the sites.
    calls: Vec<u8>,
    offsets: Vec<u64>,
    stored: Vec<u8>,
    tables: Tables<W>,
    walks: Vec<Walk>,
    walk_terms: Vec<WalkTerm>,
    /// Over every batch since it was taken.
    tally: Tally,
}

/// The rows of a batch that tables score. A block is `W` neighboring lanes; each row takes a place
/// in every block it has weights in, and the places of one block lie together.
struct Tables<const W: usize> {
    /// Each place's slot of the batch, ascending within a block.
    rows: Vec<u32>,
    terms: Vec<RowTerms<W>>,
    /// Whether a missing call counts, 0 or 1 a lane: of a score's entries in a row only the first
    /// counts it.
    counted: Vec<[i64; W]>,
    passes: Vec<Pass>,
    /// The blocks that hold rows, and the passes over each.
    blocks: Vec<(usize, Range<usize>)>,
    /// For each block of the plan: the last slot seen with weights in it, and the place its next
    /// row takes.
    last: Vec<u32>,
    next: Vec<usize>,
}

/// Rows whose sums and missing counts fit one lane together, the count in the low bits.
struct Pass {
    places: Range<usize>,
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

/// What a run gathers beside the cells.
struct Tally {
    /// What the walked rows' usual calls add to every person's lanes and counts.
    lanes: Vec<i64>,
    counts: Vec<u32>,
    conflicts: Vec<Conflict>,
}

impl Tally {
    fn absorb(&mut self, other: &mut Self) {
        for (into, from) in self.lanes.iter_mut().zip(&mut other.lanes) {
            *into = into.wrapping_add(std::mem::take(from));
        }
        for (into, from) in self.counts.iter_mut().zip(&mut other.counts) {
            *into = into.wrapping_add(std::mem::take(from));
        }
        self.conflicts.append(&mut other.conflicts);
    }
}

/// The bits a count up to `rows` takes.
fn count_bits(rows: usize) -> u32 {
    usize::BITS - rows.leading_zeros()
}

/// Makes `values` hold `len` times `value`, in no more room than that takes or was there.
fn renew<T: Clone>(values: &mut Vec<T>, len: usize, value: T) {
    values.clear();
    values.reserve_exact(len);
    values.resize(len, value);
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

    fn add(&mut self, slot: u32, terms: &[LaneTerm]) {
        for term in terms {
            let (block, lane) = (term.lane as usize / W, term.lane as usize % W);
            if self.last[block] != slot {
                self.last[block] = slot;
                self.rows[self.next[block]] = slot;
                self.next[block] += 1;
            }
            let place = self.next[block] - 1;
            for (sum, add) in self.terms[place][1..].iter_mut().zip(term.adds) {
                sum[lane] = sum[lane].wrapping_add(add);
            }
            self.counted[place][lane] += i64::from(term.counts);
        }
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
        let fits = |bounds: &[u64; W], rows: usize| {
            bounds.iter().all(|bound| bound.leading_zeros() >= count_bits(rows) + 2)
        };
        let mut start = places.start;
        let mut bounds = [0u64; W];
        let mut at = start;
        while at < places.end {
            let end = places.end.min(at + GROUP_ROWS);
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
                for place in at..end {
                    spill(self.rows[place], &self.terms[place], &self.counted[place]);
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

    fn close(&mut self, places: Range<usize>) {
        let count_bits = count_bits(places.len());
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

impl<const W: usize> Batch<W> {
    fn new(prep: &PreparationResult) -> Self {
        Self {
            rows: Vec::new(),
            earlier: 0,
            sites: 0..0,
            calls: Vec::new(),
            offsets: Vec::new(),
            stored: Vec::new(),
            tables: Tables::new(prep.exact().stride()),
            walks: Vec::new(),
            walk_terms: Vec::new(),
            tally: Tally::new(prep),
        }
    }

    /// Rows this batch is the one to score, beside those made of its sites.
    fn scored(&self) -> u64 {
        (self.rows.len() - self.earlier) as u64
    }

    /// The bytes its buffers have room for.
    fn room(&self) -> usize {
        self.calls.capacity()
            + self.stored.capacity()
            + self.tables.room()
            + self.walks.capacity() * size_of::<Walk>()
            + self.walk_terms.capacity() * size_of::<WalkTerm>()
    }

    /// Decides how each row is scored and lays its weights out for that.
    fn plan(&mut self, scorer: &Scorer<'_, W>, sites: &[SitePlan]) {
        self.walks.clear();
        self.walk_terms.clear();
        self.tables.clear();
        let made: Vec<&DerivedRow> = sites[self.sites.clone()].iter().flat_map(|site| &site.derived).collect();
        let mut terms = Vec::new();
        let mut tabled = Vec::new();
        for slot in self.earlier..self.rows.len() + made.len() {
            self.row_terms(slot, &made, scorer, &mut terms);
            if !terms.is_empty() && !self.walk(slot, &terms, scorer) {
                self.tables.count(slot as u32, &terms);
                tabled.push(slot);
            }
        }
        self.tables.make_places();
        for slot in tabled {
            self.row_terms(slot, &made, scorer, &mut terms);
            self.tables.add(slot as u32, &terms);
        }
        self.tables.pack(|block, slot, terms, counted| {
            let first = self.walk_terms.len();
            for lane in 0..W {
                if counted[lane] != 0 || terms.iter().any(|code| code[lane] != 0) {
                    let at = block * W + lane;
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

    /// What the row at `slot` adds: a required row, or one of those `made` of the sites.
    fn row_terms(&self, slot: usize, made: &[&DerivedRow], scorer: &Scorer<'_, W>, terms: &mut Vec<LaneTerm>) {
        terms.clear();
        if let Some(&row) = self.rows.get(slot) {
            let ends = &scorer.prep.sparse_row_offsets()[row as usize..][..2];
            let entries = ends[0] as usize..ends[1] as usize;
            scorer.exact.push_entries(entries.clone(), &scorer.prep.sparse_score_columns()[entries], terms);
        } else {
            terms.extend_from_slice(&made[slot - self.rows.len()].terms);
        }
    }

    /// Plans a walk of the row at `slot` and returns true, unless tables score it faster.
    fn walk(&mut self, slot: usize, terms: &[LaneTerm], scorer: &Scorer<'_, W>) -> bool {
        let codes = sample_codes(&self.calls[slot * scorer.row_bytes..][..scorer.row_bytes], scorer.people);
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
            self.walks.push(Walk { slot: slot as u32, usual: usual as u8, terms: first..self.walk_terms.len() });
        }
        true
    }
}

impl Tally {
    fn new(prep: &PreparationResult) -> Self {
        Self { lanes: vec![0; prep.exact().stride()], counts: vec![0; prep.score_names.len()], conflicts: Vec::new() }
    }

    /// Gives everyone the `usual` call of a row in one lane, and returns what the others differ by.
    fn center(&mut self, term: &LaneTerm, usual: usize) -> WalkTerm {
        let [missing, one, two] = term.adds;
        let adds = [0, missing, one, two];
        let counts = [0, u32::from(term.counts), 0, 0];
        let lane = &mut self.lanes[term.lane as usize];
        *lane = lane.wrapping_add(adds[usual]);
        self.counts[term.score as usize] += counts[usual];
        WalkTerm {
            lane: term.lane,
            score: term.score,
            adds: adds.map(|other| other.wrapping_sub(adds[usual])),
            counts: counts.map(|other| other.wrapping_sub(counts[usual])),
        }
    }
}

// ------------ scoring a batch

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
        batch.tables.blocks.len() * self.people.div_ceil(JOB_PEOPLE)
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
        let tables = &batch.tables;
        let (block, passes) = &tables.blocks[job / ranges];
        let first = job % ranges * JOB_PEOPLE;
        let people = JOB_PEOPLE.min(self.people - first);
        let lanes = block * W..self.lane_scores.len().min((block + 1) * W);
        // One lane a score, so a block's lanes and counts are the same places.
        let paired = self.exact.one_lane_per_score();
        scratch.sums.resize(people.max(scratch.sums.len()), [0; W]);
        let sums = &mut scratch.sums[..people];
        for pass in &tables.passes[passes.clone()] {
            sums.fill([0; W]);
            let (rows, terms) = (&tables.rows[pass.places.clone()], &tables.terms[pass.places.clone()]);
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
                            unsafe { cells.count_together(person, self.lane_scores[lane] as usize, missing) };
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
pub(crate) struct Shape {
    /// Workers with cells of their own; 0 when they share one set.
    own: usize,
    /// Threads that read ahead; 0 when each worker reads its own batches.
    readers: usize,
    batches: usize,
    /// The most the rows of a batch take.
    batch_bytes: usize,
}

/// The sizes a run's shape follows from.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    /// One set of cells and counts.
    cells: usize,
    /// What the rows take in a batch, all of them and the largest.
    rows: usize,
    largest: usize,
    /// What a batch holds beside its rows.
    beside: usize,
    /// A worker's table buffers.
    scratch: usize,
    /// The stack of a thread the run starts. The pool's are there already.
    stack: usize,
    /// The score plan, and what else the process and the files' readers hold.
    fixed: usize,
    threads: usize,
    any_order: bool,
}

impl Sizes {
    fn of(prep: &PreparationResult, sites: &[SitePlan], budget: MemoryBudget, input: Input) -> Self {
        let exact = prep.exact();
        let people = prep.num_people_to_score;
        let width = block_width(exact.stride());
        let (rows, largest) = row_costs(prep, sites, input.any_order)
            .fold((0usize, 0), |(rows, largest), row| (rows.saturating_add(row), row.max(largest)));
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
            rows,
            largest,
            // The bytes of a read, the tally, and each block's place in the tables.
            beside: (if input.any_order { READ_BYTES.max(stored) } else { 0 })
                + exact.stride() * (size_of::<i64>() + 12)
                + prep.score_names.len() * size_of::<u32>(),
            scratch: tables + JOB_PEOPLE.min(people) * width * size_of::<i64>(),
            stack: thread_stack_bytes(),
            // The budget is read after preparation, so what that left resident is not free, but
            // counts toward the peak; the plan is part of it.
            fixed: prep.csr_heap_bytes().max(budget.resident_bytes()).saturating_add(input.held),
            threads: rayon::current_num_threads().max(1),
            any_order: input.any_order,
        }
    }

    fn bytes(&self, shape: Shape) -> usize {
        // The monitor that shows progress, the readers, and the workers beside them that are not
        // the pool's.
        let started = 1 + shape.readers + if shape.readers > 0 { shape.own } else { 0 };
        // A batch may fill all it may keep of the last ones, and then need as much of another kind.
        let batch = shape.batch_bytes.saturating_mul(2).saturating_add(self.beside);
        self.cells
            .saturating_mul(shape.own.max(1))
            .saturating_add(batch.saturating_mul(shape.batches))
            .saturating_add(self.scratch.saturating_mul(self.threads))
            .saturating_add(self.stack.saturating_mul(started))
            .saturating_add(self.fixed)
    }

    /// The bytes nearest to `bytes` that a batch can keep to: room for a table's rows, however
    /// large, and no more than all rows take.
    fn batch_bytes(&self, bytes: usize) -> usize {
        bytes.max(self.largest.saturating_mul(GROUP_ROWS)).min(self.rows)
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
                // Enough batches that the workers end together.
                batch_bytes: self.batch_bytes(OWN_BATCH_BYTES.min(self.rows / (4 * workers))),
            }
        };
        let shared = |readers: usize, bytes: usize| Shape {
            own: 0,
            readers,
            batches: readers + 2,
            batch_bytes: self.batch_bytes(bytes),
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
            shapes.extend([shared(readers, SHARED_BATCH_BYTES), shared(readers.min(2), SHARED_BATCH_BYTES / 8), shared(1, 0)]);
        }
        let least = shapes.iter().map(|&shape| self.bytes(shape)).min().unwrap_or(usize::MAX);
        shapes.into_iter().find(|&shape| self.bytes(shape) <= budget).ok_or(least)
    }
}

/// What each required row takes in the batch that scores it: its calls, its planned weights, and the
/// rows its sites read again and make.
fn row_costs(prep: &PreparationResult, sites: &[SitePlan], any_order: bool) -> impl Iterator<Item = usize> {
    let exact = prep.exact();
    let width = block_width(exact.stride());
    let blocks = exact.stride().div_ceil(width);
    let entry_lanes = if exact.one_lane_per_score() { 1 } else { 2 };
    let calls = prep.num_people_to_score.div_ceil(WORD_CALLS) * 8;
    // A file that gives its rows once gives a batch's all together.
    let stored = if any_order { 0 } else { usize::try_from(prep.bytes_per_variant).unwrap_or(usize::MAX) };
    let planned = move |terms: usize| {
        // A walk's terms sit in a vector that may hold twice what it needs.
        let walked = 2 * terms * size_of::<WalkTerm>();
        let tabled = terms.min(blocks) * (size_of::<u32>() + 5 * width * size_of::<i64>());
        2 * size_of::<Walk>() + walked.max(tabled)
    };
    let mut sites = sites.iter().peekable();
    prep.sparse_row_offsets().windows(2).enumerate().map(move |(row, ends)| {
        let entries = (ends[1] - ends[0]) as usize;
        let mut cost = calls.saturating_add(stored).saturating_add(planned(entries * entry_lanes));
        while let Some(site) = sites.next_if(|site| site.last as usize == row) {
            cost = cost.saturating_add(site.rows.len().saturating_mul(calls));
            for made in &site.derived {
                cost = cost.saturating_add(calls).saturating_add(planned(made.terms.len()));
            }
        }
        cost
    })
}

/// The row each batch ends before, when the rows of one may take `bytes`.
fn batch_ends(costs: impl Iterator<Item = usize>, bytes: usize) -> Vec<u32> {
    let mut ends = Vec::new();
    let (mut start, mut end, mut held) = (0u32, 0u32, 0usize);
    for cost in costs {
        let full = held.saturating_add(cost) > bytes || (end - start) as usize == MAX_BATCH_ROWS;
        if full && start < end {
            ends.push(end);
            (start, held) = (end, 0);
        }
        held = held.saturating_add(cost);
        end += 1;
    }
    if start < end {
        ends.push(end);
    }
    ends
}

/// The shape a run takes within `budget`, with what it is expected to hold at its peak; an error
/// when no shape fits.
pub(crate) fn plan_shape(
    prep: &PreparationResult,
    sites: &[SitePlan],
    budget: MemoryBudget,
    split: Split,
    input: Input,
) -> Result<(Shape, usize), PipelineError> {
    let sizes = Sizes::of(prep, sites, budget, input);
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

// ------------ runs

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

/// What a run gives.
#[derive(Default)]
pub(crate) struct Outcome {
    /// Every scored person's lanes and missing counts.
    pub(crate) cells: Vec<i64>,
    pub(crate) counts: Vec<u32>,
    /// Ascending.
    pub(crate) conflicts: Vec<Conflict>,
}

/// Scores the plan.
pub(crate) fn run(
    prep: &PreparationResult,
    sources: &[BedSource],
    settings: &Settings<'_>,
) -> Result<Outcome, PipelineError> {
    match block_width(prep.exact().stride()) {
        1 => run_blocks::<1>(prep, sources, settings),
        4 => run_blocks::<4>(prep, sources, settings),
        _ => run_blocks::<8>(prep, sources, settings),
    }
}

/// A worker's cells, or the run's.
struct Part {
    cells: Vec<i64>,
    counts: Vec<u32>,
    tally: Tally,
}

impl Part {
    fn new(prep: &PreparationResult) -> Self {
        let people = prep.num_people_to_score;
        // Zeroed pages come from the system untouched, so the worker that adds to one places it.
        Self {
            cells: vec![0; people * prep.exact().stride()],
            counts: vec![0; people * prep.score_names.len()],
            tally: Tally::new(prep),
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
        scored.fetch_add(batch.scored(), Ordering::Relaxed);
        part.tally.absorb(&mut batch.tally);
        // The channel holds every batch there is, so this never waits; with no reader left to
        // take one, it fails, and the batch is done with.
        let _ = free.send(batch);
    }
    Ok(())
}

fn run_blocks<const W: usize>(
    prep: &PreparationResult,
    sources: &[BedSource],
    settings: &Settings<'_>,
) -> Result<Outcome, PipelineError> {
    let cohort = Cohort::new(prep);
    if cohort.count == 0 {
        return Ok(Outcome::default());
    }
    let sites = plan_sites(prep)?;
    let mut input = Input::of(sources);
    let ahead = (!input.any_order).then(|| Ahead::new(&sites));
    if let Some(ahead) = &ahead {
        input.held = input.held.saturating_add(ahead.most().saturating_mul(cohort.row_bytes()));
    }
    let (shape, _) = plan_shape(prep, &sites, settings.budget, settings.split, input)?;
    let scorer = Scorer::<W> {
        prep,
        exact: prep.exact(),
        people: cohort.count,
        row_bytes: cohort.row_bytes(),
        dispatch: settings.dispatch,
        lane_scores: prep.exact().lane_scores(),
    };
    let ends = batch_ends(row_costs(prep, &sites, input.any_order), shape.batch_bytes);
    let genotypes = Genotypes {
        prep,
        sources,
        starts: match &prep.pipeline_kind {
            PipelineKind::SingleFile(_) => vec![0],
            PipelineKind::MultiFile(boundaries) => boundaries.iter().map(|file| file.starting_global_index).collect(),
        },
        cohort,
        sites,
        ends,
        keep: shape.batch_bytes + if input.any_order { READ_BYTES.max(prep.bytes_per_variant as usize) } else { 0 },
        next: AtomicUsize::new(0),
        ahead: ahead.map(Mutex::new),
    };
    let parts = if shape.readers == 0 {
        read_and_score(&genotypes, &scorer, shape, settings.scored)?
    } else {
        read_ahead(&genotypes, &scorer, shape, settings.scored)?
    };
    Ok(gather(parts, prep))
}

/// Each worker reads, plans and scores batches of its own, into cells of its own.
fn read_and_score<const W: usize>(
    genotypes: &Genotypes<'_>,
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
                batch.plan(scorer, &genotypes.sites);
                scorer.score_alone(&batch, &cells, &mut scratch);
                scored.fetch_add(batch.scored(), Ordering::Relaxed);
            }
            part.tally.absorb(&mut batch.tally);
            Ok(part)
        })
        .collect()
}

/// Readers read and plan batches ahead of the workers, which score each into cells of their own
/// or, sharing one set, all together.
fn read_ahead<const W: usize>(
    genotypes: &Genotypes<'_>,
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
        // The closure takes the readers' ends with it: the batches end when the readers do, and the
        // readers when nothing is left that could hand them a batch, which after an error is when
        // this function returns.
        (0..shape.readers).for_each(move |_| {
            let (full, free) = (full_tx.clone(), free_rx.clone());
            threads.spawn(move || {
                for mut batch in free {
                    match genotypes.next(&mut batch) {
                        Ok(true) => batch.plan(scorer, &genotypes.sites),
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
        });
        if shape.own == 0 {
            let scratch: Vec<_> = (0..rayon::current_num_threads().max(1)).map(|_| Mutex::new(JobScratch::new())).collect();
            let mut part = Part::new(prep);
            consume(prep, (&full_rx, &free_tx), scored, &mut part, |batch, cells| {
                scorer.score_together(batch, cells, &scratch);
            })?;
            return Ok(vec![part]);
        }
        let workers: Vec<_> = (0..shape.own)
            .map(move |_| {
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
        workers
            .into_iter()
            .map(|worker| {
                worker.join().unwrap_or_else(|_| Err(PipelineError::Compute("A scoring worker panicked.".to_string())))
            })
            .collect()
    })
}

/// Adds the parts into the first, and their tallies to every person.
fn gather(mut parts: Vec<Part>, prep: &PreparationResult) -> Outcome {
    const TOGETHER: usize = 1 << 14;
    let mut total = parts.swap_remove(0);
    for part in &mut parts {
        total.tally.absorb(&mut part.tally);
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
    let Part { mut cells, mut counts, mut tally } = total;
    if tally.lanes.iter().any(|&lane| lane != 0) {
        cells.par_chunks_mut(prep.exact().stride()).with_min_len(64).for_each(|person| {
            for (cell, add) in person.iter_mut().zip(&tally.lanes) {
                *cell = cell.wrapping_add(*add);
            }
        });
    }
    if tally.counts.iter().any(|&count| count != 0) {
        counts.par_chunks_mut(prep.score_names.len()).with_min_len(64).for_each(|person| {
            for (count, add) in person.iter_mut().zip(&tally.counts) {
                *count = count.wrapping_add(*add);
            }
        });
    }
    tally.conflicts.sort_unstable();
    Outcome { cells, counts, conflicts: tally.conflicts }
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
                counted: vec![[1, 1, 0, 0]; rows],
                ..Tables::new(4)
            };
            let mut spills = 0;
            block.pack_block(0..rows, |_, terms, counted| {
                assert_eq!((terms, counted), (&term(size), &[1, 1, 0, 0]));
                spills += 1;
            });
            assert_eq!(spills, spilled);
            assert!(block.passes.len() <= most_passes, "{} passes at {size}", block.passes.len());
            let mut covered = 0;
            for pass in &block.passes {
                assert_eq!(pass.places.start, covered);
                covered = pass.places.end;
                // Everyone missing everywhere, then everyone with two doses.
                for (code, want_count) in [(1usize, pass.places.len() as u32), (3, 0)] {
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
            largest: 1000,
            beside: 1 << 20,
            scratch: 1 << 18,
            stack: 2 << 20,
            fixed: 0,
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

    /// A plan in which every entry weighs 0.5.
    fn plan_of(people: usize, scores: u32, columns: Vec<u32>, offsets: Vec<u64>) -> PreparationResult {
        let names: Vec<String> = (0..scores).map(|score| format!("S{score}")).collect();
        let (zeros, rows) = (vec![0.0; columns.len()], offsets.len() as u64 - 1);
        PreparationResult {
            exact: ExactPlan::new(vec![0.5; columns.len()], &zeros, &columns, &offsets, &[], &names).unwrap(),
            sparse_score_columns: columns,
            sparse_row_offsets: offsets,
            required_bim_indices: (0..rows).map(crate::score::types::BimRowIndex).collect(),
            complex_rules: Vec::new(),
            score_variant_counts: vec![0; names.len()],
            coverage: Default::default(),
            score_names: names,
            person_subset: PersonSubset::All,
            final_person_iids: Vec::new(),
            num_people_to_score: people,
            total_variants_in_bim: rows,
            bytes_per_variant: people.div_ceil(4) as u64,
            pipeline_kind: PipelineKind::SingleFile("test".into()),
        }
    }

    /// The walk of a row most people miss takes one off the count of those it has a call for, until
    /// everyone gains the row's miss. A table row they miss comes in between.
    #[test]
    fn someone_called_where_most_are_missing_still_counts_a_miss_elsewhere() {
        let people = 1000usize;
        let calls = [
            (0..people).map(|person| if person % 50 == 0 { 3 } else { 1 }).collect::<Vec<u8>>(),
            (0..people).map(|person| [1, 0, 2, 3][person % 4]).collect(),
        ];
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in &calls {
            bed.extend(row.chunks(4).map(|four| four.iter().rev().fold(0u8, |byte, call| (byte << 2) | call)));
        }
        let want: Vec<u32> = (0..people).map(|person| calls.iter().map(|row| u32::from(row[person] == 1)).sum()).collect();
        let prep = plan_of(people, 1, vec![0, 0], vec![0, 1, 2]);
        for split in [Split::Rows, Split::People] {
            let settings = Settings {
                budget: MemoryBudget::of(usize::MAX, 0),
                dispatch: Dispatch::Decide,
                split,
                scored: &AtomicU64::new(0),
            };
            let got = run(&prep, &crate::score::io::once(bed.clone()), &settings).unwrap();
            assert_eq!(got.counts, want, "{split:?}");
        }
    }

    /// Where every score has a weight in every row, a batch must end long before it does where few
    /// have: its buffers hold no more than the plan charges, whatever came before.
    #[test]
    fn a_batch_holds_no_more_than_its_rows_are_charged() {
        let (people, scores, sparse, dense) = (300usize, 200u32, 3000u32, 60u32);
        let columns: Vec<u32> = (0..sparse).map(|row| row % scores).chain((0..dense).flat_map(|_| 0..scores)).collect();
        let ends = (0..=sparse).chain((1..=dense).map(|row| sparse + row * scores));
        let offsets: Vec<u64> = ends.map(u64::from).collect();
        let rows = (sparse + dense) as usize;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend((0..rows * people.div_ceil(4)).map(|_| rng.next() as u8));
        let prep = plan_of(people, scores, columns, offsets);
        let bytes = 256 << 10;
        for dispatch in [Dispatch::Decide, Dispatch::Dense, Dispatch::Sparse] {
            let sources = crate::score::io::once(bed.clone());
            let genotypes = Genotypes {
                prep: &prep,
                sources: &sources,
                starts: vec![0],
                cohort: Cohort::new(&prep),
                sites: Vec::new(),
                ends: batch_ends(row_costs(&prep, &[], false), bytes),
                keep: bytes,
                next: AtomicUsize::new(0),
                ahead: Some(Mutex::new(Ahead::new(&[]))),
            };
            let scorer = Scorer::<8> {
                prep: &prep,
                exact: prep.exact(),
                people,
                row_bytes: genotypes.cohort.row_bytes(),
                dispatch,
                lane_scores: prep.exact().lane_scores(),
            };
            let (mut batch, mut scored) = (Batch::<8>::new(&prep), 0);
            while genotypes.next(&mut batch).unwrap() {
                batch.plan(&scorer, &[]);
                scored += batch.scored();
                assert!(batch.room() <= 2 * bytes, "{} bytes at row {scored}, {dispatch:?}", batch.room());
            }
            assert_eq!(scored, rows as u64);
        }
    }
}
