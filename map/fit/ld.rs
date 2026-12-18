//! Weights that keep a stretch of markers in linkage disequilibrium from counting once for each.

mod pairs;

use super::FitOptions;
use super::budget::krylov_basis_budget_bytes;
use crate::map::genotypes::{
    MORE_THAN_HINTED, NO_VARIANTS, VariantBlockSource, as_columns, for_each_block,
};
use crate::map::model::{HwePcaError, LdWeights, VariantStatistics};
use crate::map::progress::{Progress, Stage, StageProgress};
use crate::map::variant_filter::{MatchKind, VariantKey};
use dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as llt_factor, solve as llt_solve};
use faer::{Conj, Mat, MatRef, Par};
use pairs::{LdPairRow, LdVariantCodes, dot, ld_pair_r2};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::error::Error;
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum LdWindow {
    Sites(usize),
    BasePairs(u64),
}

#[derive(Clone, Debug, Default)]
pub struct LdConfig {
    pub window: Option<LdWindow>,
    pub ridge: Option<f64>,
    pub variant_keys: Option<Arc<Vec<VariantKey>>>,
}

pub const DEFAULT_LD_WINDOW: usize = 51;
const DEFAULT_LD_RIDGE: f64 = 1.0e-3;
const MIN_LD_WEIGHT: f64 = 1.0e-6;

/// How far, for rounding, a share may lie outside its limits, and the coverage of a
/// marker on the wrong side of 1.
const LD_SHARE_TOLERANCE: f64 = 1.0e-9;

/// Raised when the LD windows and the stream disagree about what variant an index
/// names; see [`LdWindows`] for how a filter between them pulls them apart.
const LD_RANGE_LIST_MISMATCH: &str = "LD windows were computed from a different variant list than the fit streamed: the window \
     ranges must be built from the retained, post-filter variants, in stream order";

/// The LD window of every variant the fit streams.
///
/// `ranges[i]` holds the **stream positions** whose markers variant `i` is
/// weighted against: those within half the window on either side of it, inside
/// its own run of records on one chromosome, so that no window pairs the tail of
/// one chromosome with the head of the next. A run also ends where the positions
/// start over, as they do from code 23 to 25 in a PLINK file, both of which are X.
/// Disorder within one code never gets here: the readers refuse it.
///
/// A range list cut from any other variant list weights the wrong markers while
/// every index stays in bounds and every weight stays plausible. A MAF screen,
/// for one, renumbers what it keeps. The lengths differ as soon as one variant
/// is dropped, so the pass compares them.
///
/// Two facts about the ranges replace any bookkeeping in the streaming pass.
/// Their starts and ends never decrease. And they are symmetric: `j` is in the
/// window of `k` exactly when `k` is in the window of `j`.
#[derive(Clone, Debug)]
pub(super) struct LdWindows {
    ranges: Arc<[Range<usize>]>,
    /// The markers a site window holds, or the most that a base-pair span holds.
    size: usize,
    bp_window: Option<u64>,
    ridge: f64,
}

impl LdWindows {
    fn new(keys: &[VariantKey], window: &LdWindow, ridge: f64) -> Result<Self, HwePcaError> {
        if !(ridge.is_finite() && ridge > 0.0) {
            return Err(HwePcaError::InvalidInput(
                "LD weighting ridge must be positive and finite",
            ));
        }
        // A site window has its variant in the middle, so its size is odd.
        let window = match *window {
            LdWindow::Sites(0) => {
                return Err(HwePcaError::InvalidInput(
                    "LD weighting window must be at least one variant",
                ));
            }
            LdWindow::Sites(sites) => LdWindow::Sites((sites - 1) | 1),
            LdWindow::BasePairs(span) => LdWindow::BasePairs(span),
        };

        let mut ranges = Vec::with_capacity(keys.len());
        for run in keys.chunk_by(|a, b| a.chromosome == b.chromosome && a.position <= b.position) {
            let first = ranges.len();
            let (mut start, mut end) = (0, 0);
            for (centre, key) in run.iter().enumerate() {
                let near = |other: usize| match window {
                    LdWindow::Sites(sites) => other.abs_diff(centre) <= sites / 2,
                    LdWindow::BasePairs(span) => {
                        run[other].position.abs_diff(key.position) <= span / 2
                    }
                };
                while !near(start) {
                    start += 1;
                }
                while end < run.len() && near(end) {
                    end += 1;
                }
                ranges.push(first + start..first + end);
            }
        }

        let (size, bp_window) = match window {
            LdWindow::Sites(sites) => (sites, None),
            LdWindow::BasePairs(span) => {
                (ranges.iter().map(Range::len).max().unwrap_or(1), Some(span))
            }
        };
        Ok(Self {
            ranges: ranges.into(),
            size,
            bp_window,
            ridge,
        })
    }

    fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Refuses windows that cannot be weighted within `budget` bytes on `threads` threads,
    /// as those of a whole genome with every variant cannot.
    fn check_memory(&self, threads: usize, budget: usize) -> Result<(), HwePcaError> {
        let widest = self.ranges.iter().map(Range::len).max().unwrap_or(0);
        // Each thread holds a table and its factorization, beside the r² that wait for
        // their windows to be complete.
        let size = (widest + LD_WINDOWS_TOGETHER) as f64;
        let bytes = 8.0 * size * (2.0 * size * threads as f64 + size + LD_SOLVE_CHUNK as f64);
        if bytes <= budget as f64 {
            return Ok(());
        }
        const GIB: f64 = (1u64 << 30) as f64;
        Err(HwePcaError::TooLarge(format!(
            "an LD window holds up to {widest} variants, and weighting those takes {:.1} GiB on \
             {threads} threads, more than the {:.1} GiB this fit may use for it. A higher --maf, \
             fewer --markers, a shorter --bp-window or fewer --threads need less.",
            bytes / GIB,
            budget as f64 / GIB
        )))
    }

    /// The earliest marker that some window pairs `marker` with. By symmetry the
    /// windows that hold `marker` are those of the markers in its own window, and
    /// the first of them starts earliest. Neither `marker` nor any later one is
    /// paired with anything before this.
    fn first_partner(&self, marker: usize) -> usize {
        self.ranges
            .get(marker)
            .map_or(self.len(), |range| self.ranges[range.start].start)
    }

    /// The first marker that the window of `centre` or of any later one holds.
    fn first_member(&self, centre: usize) -> usize {
        self.ranges
            .get(centre)
            .map_or(self.len(), |range| range.start)
    }

    /// One past the last centre, from `next` on, whose window lies within the
    /// first `arrived` markers. A centre waits until its right flank is there:
    /// sizing windows by what had arrived once let a request for 51 sites
    /// collapse to three.
    fn ready_end(&self, next: usize, arrived: usize) -> usize {
        next + self.ranges[next..].partition_point(|range| range.end <= arrived)
    }
}

impl FitOptions {
    /// The LD windows of a fit over `n_variants` variants, or over as many as
    /// there are keys when that number is not known in advance and given as 0.
    pub(super) fn ld_windows(&self, n_variants: usize) -> Result<Option<LdWindows>, HwePcaError> {
        let Some(config) = &self.ld else {
            return Ok(None);
        };
        let keys = config
            .variant_keys
            .as_ref()
            .filter(|keys| n_variants == 0 || keys.len() == n_variants)
            .ok_or(HwePcaError::InvalidInput(
                "LD windows require chromosome keys and positions for all variants",
            ))?;
        let default = LdWindow::Sites(DEFAULT_LD_WINDOW);
        let window = config.window.as_ref().unwrap_or(&default);
        let windows = LdWindows::new(keys, window, config.ridge.unwrap_or(DEFAULT_LD_RIDGE))?;
        // The solver's basis comes after the weights are done, so its share is free.
        windows.check_memory(rayon::current_num_threads(), krylov_basis_budget_bytes())?;
        Ok(Some(windows))
    }
}

pub(super) fn compute_stats_and_ld_weights<S>(
    source: &mut S,
    block_capacity: usize,
    windows: LdWindows,
    n_variants_hint: usize,
    progress: Progress,
    par: Par,
) -> Result<(VariantStatistics, LdWeights), HwePcaError>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();

    let stats_progress = progress.start(Stage::AlleleStatistics, n_variants_hint);

    let ld_progress = progress.start(Stage::LdWeights, n_variants_hint);

    let mut stream = LdWeightStream::new(n_samples, windows.clone());

    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;

    // A packed hard-call view already holds what this pass needs: the planes
    // the pair kernels count, and integer moments the allele statistics are
    // finalized from. Decoding it to f64 dosages, summing them and packing them
    // again was most of the pass at biobank cohort sizes. The integers are the
    // same either way, so both routes finalize to the same bits. Row-subset
    // views keep the decoding path.
    let processed = if let Some(packed) = source
        .hard_call_packed()
        .filter(|packed| packed.sample_selection().is_none())
    {
        let processed = packed.n_variants();
        if n_variants_hint > 0 && processed > n_variants_hint {
            return Err(HwePcaError::InvalidInput(MORE_THAN_HINTED));
        }
        if processed != windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        let parallel = par.degree() > 1;
        let mut chunk_start = 0usize;
        while chunk_start < processed {
            let chunk_end = (chunk_start + LD_PUSH_CHUNK).min(processed);
            let mut entries = stream.take_slots(chunk_end - chunk_start)?;
            let encode = |(entry, variant): (&mut LdVariantCodes, usize)| {
                let bytes = packed.slice(variant, 1).ok_or(HwePcaError::InvalidInput(
                    "packed hard-call source contains an invalid variant selection",
                ))?;
                let swapped = packed.match_kind(variant) == MatchKind::Swap;
                Ok::<_, HwePcaError>(entry.fill_packed(bytes, n_samples, swapped))
            };
            let chunk_moments: Vec<(f64, f64, usize)> = if parallel {
                entries
                    .par_iter_mut()
                    .zip(chunk_start..chunk_end)
                    .map(encode)
                    .collect::<Result<_, _>>()?
            } else {
                entries
                    .iter_mut()
                    .zip(chunk_start..chunk_end)
                    .map(encode)
                    .collect::<Result<_, _>>()?
            };
            statistics.push_moments(&chunk_moments);
            stream.push_encoded(entries, &ld_progress, parallel)?;
            stats_progress.advance(chunk_end);
            chunk_start = chunk_end;
        }

        stats_progress.finish(processed);
        processed
    } else {
        for_each_block(source, block_capacity, &stats_progress, |start, values| {
            let block = as_columns(values, n_samples);
            let variants = start..start + block.ncols();
            if n_variants_hint > 0 && variants.end > n_variants_hint {
                return Err(HwePcaError::InvalidInput(MORE_THAN_HINTED));
            }
            if variants.end > windows.len() {
                return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
            }
            statistics.push_block(block.as_ref(), par);
            stream.push_block(block.as_ref(), &ld_progress, par)
        })?
    };
    if processed != windows.len() {
        return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
    }
    if processed == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS));
    }

    let weights = LdWeights {
        weights: stream.finish()?,
        window: windows.size,
        bp_window: windows.bp_window,
        ridge: windows.ridge,
    };
    ld_progress.finish(processed);
    Ok((statistics, weights))
}

/// Variants are pushed into the LD stream this many at a time, so that the
/// conversion, pairing and solving of a chunk each fan out across threads
/// while the raw-code ring stays bounded by the pair span plus one chunk.
const LD_PUSH_CHUNK: usize = 128;

/// Centres are solved once this many are ready, or the last marker is there, so that
/// every thread has many groups of windows to solve and none waits long for the last.
const LD_SOLVE_CHUNK: usize = 4096;

/// Neighbouring windows solved from one matrix.
const LD_WINDOWS_TOGETHER: usize = 16;

/// Where a marker's share of its window's independent signal lies: at 0, at that of a
/// marker linked to no other, or between.
#[derive(Clone, Copy, PartialEq)]
enum Share {
    Zero,
    Part,
    Whole,
}

/// Weights the markers of each window by their shares of its independent signal, and
/// writes the weights of its centres. `windows` holds neighbouring ones in order, each
/// with the first of the centres that have it, whose weights follow each other.
///
/// With r² off the diagonal of `R` and the ridged 1 on it, a marker linked to no other
/// has the share `1/(1 + ridge)`. The shares are the `x` from 0 to that which makes
/// `x·R·x/2 − Σx` least: a marker with a share between the limits is covered once,
/// `(R·x)_i = 1`, one without a share is covered by the others already, and gets the
/// smallest weight, and one with a whole share is covered at most once. `R` is positive
/// definite, see [`ld_pair_r2`], so there is exactly one such `x`.
///
/// The solution of `R·x = 1` alone would give a marker that the others cover a negative
/// share, and its neighbours too much: with r² = 0.7 between it and two that are
/// independent, −18, 13.7 and 13.7. The upper limit follows from an r² never being
/// negative. It only binds because the estimate of one can be, and without it a few
/// people's worth of chance could lift a share a hundredfold.
///
/// Neighbours hold nearly the same markers, so each window starts from where the shares
/// of the last one lie. That decides how soon it is solved, not its shares.
///
/// `pair_row(i)` is the first marker that `i` is paired with, and the r² of `i` with
/// that one and all others before `i`.
fn solve_ld_windows<'a>(
    windows: &mut [(usize, &Range<usize>, &mut [f64])],
    ridge: f64,
    pair_row: impl Fn(usize) -> (usize, &'a [f64]),
) {
    let (Some((_, first, _)), Some((_, last, _))) = (windows.first(), windows.last()) else {
        return;
    };
    let (start, size) = (first.start, last.end - first.start);
    let mut table = vec![0.0; size * size];
    for i in 0..size {
        let (partner, r2) = pair_row(start + i);
        let near = partner.max(start);
        for (j, &r2) in (near - start..i).zip(&r2[near - partner..]) {
            table[i * size + j] = r2;
            table[j * size + i] = r2;
        }
        table[i * size + i] = 1.0 + ridge;
    }

    let mut places = vec![Share::Part; size];
    for (centre, window, weights) in windows {
        let first_centre = *centre - window.start;
        let window = window.start - start..window.end - start;
        let shares = solve_shares(&table, window, ridge, &mut places);
        for (weight, share) in weights.iter_mut().zip(&shares[first_centre..]) {
            *weight = share.sqrt().max(MIN_LD_WEIGHT);
        }
    }
}

/// The shares of the markers in `window`. `places` says where the search starts from,
/// and afterwards where the shares lie. `table` holds `R` by rows as long as `places`.
///
/// Kim and Park's block pivoting, with an upper limit too: every marker on the wrong
/// side changes its place at once, and only the last of them where that has stopped
/// helping, so that it ends.
fn solve_shares(table: &[f64], window: Range<usize>, ridge: f64, places: &mut [Share]) -> Vec<f64> {
    let stride = places.len();
    let whole = 1.0 / (1.0 + ridge);
    let row = |marker: usize| &table[marker * stride..][window.clone()];
    let (mut fewest, mut patience) = (usize::MAX, 3);
    loop {
        let mut shares: Vec<f64> = places[window.clone()]
            .iter()
            .map(|&place| if place == Share::Whole { whole } else { 0.0 })
            .collect();
        let part: Vec<usize> = window
            .clone()
            .filter(|&marker| places[marker] == Share::Part)
            .collect();
        let uncovered = |marker: &usize| 1.0 - dot(row(*marker), &shares);
        let uncovered: Vec<f64> = part.iter().map(uncovered).collect();
        for (&marker, share) in part
            .iter()
            .zip(solve_part(table, stride, &part, &uncovered))
        {
            shares[marker - window.start] = share;
        }

        let right_place = |marker: usize| {
            let share = shares[marker - window.start];
            let covered = || dot(row(marker), &shares);
            match places[marker] {
                Share::Part if share < -LD_SHARE_TOLERANCE => Share::Zero,
                Share::Part if share > whole + LD_SHARE_TOLERANCE => Share::Whole,
                Share::Zero if covered() < 1.0 - LD_SHARE_TOLERANCE => Share::Part,
                Share::Whole if covered() > 1.0 + LD_SHARE_TOLERANCE => Share::Part,
                place => place,
            }
        };
        let mut moves: Vec<(usize, Share)> = window
            .clone()
            .map(|marker| (marker, right_place(marker)))
            .filter(|&(marker, place)| place != places[marker])
            .collect();
        if moves.is_empty() {
            for share in &mut shares {
                *share = share.clamp(0.0, whole);
            }
            return shares;
        }
        if moves.len() < fewest {
            (fewest, patience) = (moves.len(), 3);
        } else if patience > 0 {
            patience -= 1;
        } else {
            moves.drain(..moves.len() - 1);
        }
        for (marker, place) in moves {
            places[marker] = place;
        }
    }
}

/// The shares of the markers `part` that cover what is `uncovered` of each.
///
/// The factorization and both triangular solves run sequentially, whatever the fit's
/// parallelism. Windows are already solved concurrently, and a parallel factorization
/// nested faer's scheduler inside that one: on a 562k-marker array a third of the
/// stage's cycles went to threads coordinating with nothing to do. It also tied the
/// weights to the thread count, because a blocked Cholesky splits its trailing updates
/// by `Par`. Solved sequentially, every window runs the same arithmetic however many
/// threads the fit has.
fn solve_part(table: &[f64], stride: usize, part: &[usize], uncovered: &[f64]) -> Vec<f64> {
    if part.is_empty() {
        return Vec::new();
    }
    let (size, par) = (part.len(), Par::Seq);
    let mut factor = Mat::<f64>::from_fn(size, size, |i, j| {
        if i < j {
            0.0
        } else {
            table[part[j] * stride + part[i]]
        }
    });
    let mut memory = MemBuffer::new(llt_factor::cholesky_in_place_scratch::<f64>(
        size,
        par,
        Default::default(),
    ));
    llt_factor::cholesky_in_place(
        factor.as_mut(),
        Default::default(),
        par,
        MemStack::new(&mut memory),
        Default::default(),
    )
    .expect("a table of r² estimates and a ridge is positive definite");

    let mut shares = Mat::<f64>::from_fn(size, 1, |i, _| uncovered[i]);
    let mut memory = MemBuffer::new(llt_solve::solve_in_place_scratch::<f64>(size, 1, par));
    llt_solve::solve_in_place_with_conj(
        factor.as_ref(),
        Conj::No,
        shares.as_mut(),
        par,
        MemStack::new(&mut memory),
    );
    (0..size).map(|i| shares[(i, 0)]).collect()
}

/// The streaming LD-weight pass.
///
/// Every pair of markers that any window brings together has its r² estimated exactly
/// once, when the later of the two arrives. A window's table is then assembled from
/// those estimates instead of from a fresh traversal of the cohort, and solved once for
/// every centre it is the window of.
struct LdWeightStream {
    n_samples: usize,
    windows: LdWindows,
    /// Raw codes of the markers some later marker still pairs with;
    /// `ring[0]` is marker `ring_base`, and the ring covers `ring_base..pushed`.
    ring: VecDeque<LdVariantCodes>,
    ring_base: usize,
    /// Slots evicted from the ring, kept so their buffers are reused.
    pool: Vec<LdVariantCodes>,
    /// Pair rows of the markers some unsolved window still covers; `rows[0]`
    /// is marker `rows_base`, and the rows cover `rows_base..pushed`.
    rows: VecDeque<LdPairRow>,
    rows_base: usize,
    weights: Vec<f64>,
    next_weight: usize,
    pushed: usize,
}

impl LdWeightStream {
    fn new(n_samples: usize, windows: LdWindows) -> Self {
        Self {
            n_samples,
            ring: VecDeque::new(),
            ring_base: 0,
            pool: Vec::new(),
            rows: VecDeque::new(),
            rows_base: 0,
            weights: vec![1.0; windows.len()],
            next_weight: 0,
            pushed: 0,
            windows,
        }
    }

    /// Streams the next `block.ncols()` raw genotype columns and solves every centre
    /// they complete.
    fn push_block(
        &mut self,
        block: MatRef<'_, f64>,
        progress: &StageProgress,
        par: Par,
    ) -> Result<(), HwePcaError> {
        let filled = block.ncols();
        debug_assert_eq!(block.nrows(), self.n_samples);
        if self.pushed + filled > self.windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        let parallel = par.degree() > 1;

        let mut chunk_start = 0usize;
        while chunk_start < filled {
            let chunk_end = (chunk_start + LD_PUSH_CHUNK).min(filled);
            let mut entries = self.take_slots(chunk_end - chunk_start)?;
            let columns: Vec<&[f64]> = (chunk_start..chunk_end)
                .map(|col| {
                    block
                        .col(col)
                        .try_as_col_major()
                        .expect("LD block column must be contiguous")
                        .as_slice()
                })
                .collect();
            let encode = |(entry, column): (&mut LdVariantCodes, &&[f64])| entry.fill(column);
            if parallel {
                entries.par_iter_mut().zip(&columns).for_each(encode);
            } else {
                entries.iter_mut().zip(&columns).for_each(encode);
            }
            self.push_encoded(entries, progress, parallel)?;
            chunk_start = chunk_end;
        }

        Ok(())
    }

    /// Code slots for the next `count` markers, recycled from ring entries that
    /// no later marker pairs with.
    fn take_slots(&mut self, count: usize) -> Result<Vec<LdVariantCodes>, HwePcaError> {
        if self.pushed + count > self.windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        self.evict_ring(self.windows.first_partner(self.pushed));
        Ok((0..count)
            .map(|_| self.pool.pop().unwrap_or(LdVariantCodes::Empty))
            .collect())
    }

    /// Streams the next `entries.len()` encoded markers and solves every centre
    /// they complete.
    fn push_encoded(
        &mut self,
        entries: Vec<LdVariantCodes>,
        progress: &StageProgress,
        parallel: bool,
    ) -> Result<(), HwePcaError> {
        let first = self.pushed;
        let last = first + entries.len();
        if last > self.windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        self.ring.extend(entries);

        let ring = &self.ring;
        let ring_base = self.ring_base;
        let windows = &self.windows;
        let n_samples = self.n_samples;
        let pair_row = |k: usize| {
            let first_partner = windows.first_partner(k);
            let codes = &ring[k - ring_base];
            let r2 = (first_partner..k)
                .map(|j| ld_pair_r2(codes, &ring[j - ring_base], n_samples))
                .collect();
            LdPairRow { first_partner, r2 }
        };
        let rows: Vec<LdPairRow> = if parallel {
            (first..last).into_par_iter().map(pair_row).collect()
        } else {
            (first..last).map(pair_row).collect()
        };
        self.rows.extend(rows);
        self.pushed = last;
        self.solve_ready(progress, parallel);
        Ok(())
    }

    fn evict_ring(&mut self, keep_from: usize) {
        debug_assert!(keep_from >= self.ring_base);
        debug_assert!(keep_from <= self.pushed);
        while self.ring_base < keep_from {
            match self.ring.pop_front() {
                Some(entry) => self.pool.push(entry),
                None => break,
            }
            self.ring_base += 1;
        }
    }

    fn evict_rows(&mut self, keep_from: usize) {
        debug_assert!(keep_from >= self.rows_base);
        while self.rows_base < keep_from && self.rows.pop_front().is_some() {
            self.rows_base += 1;
        }
    }

    /// Solves every centre whose window is now complete, once there are enough of them.
    fn solve_ready(&mut self, progress: &StageProgress, parallel: bool) {
        let next = self.next_weight;
        let ready_end = self.windows.ready_end(next, self.pushed);
        if ready_end - next < LD_SOLVE_CHUNK && self.pushed < self.windows.len() {
            return;
        }
        let ridge = self.windows.ridge;
        let rows = &self.rows;
        let rows_base = self.rows_base;

        // Base-pair windows move only when a marker enters or leaves the span,
        // so runs of consecutive centres share one range; on a 562k-marker
        // microarray at 500 kbp that is two centres in five.
        let mut groups: Vec<(usize, &Range<usize>, &mut [f64])> = Vec::new();
        let mut unsolved = &mut self.weights[next..ready_end];
        let mut centre = next;
        for run in self.windows.ranges[next..ready_end].chunk_by(|a, b| a == b) {
            let (weights, rest) = std::mem::take(&mut unsolved).split_at_mut(run.len());
            groups.push((centre, &run[0], weights));
            unsolved = rest;
            centre += run.len();
        }

        let solve = |windows: &mut [(usize, &Range<usize>, &mut [f64])]| {
            solve_ld_windows(windows, ridge, |marker| {
                let row = &rows[marker - rows_base];
                (row.first_partner, &row.r2)
            });
        };
        if parallel {
            groups.par_chunks_mut(LD_WINDOWS_TOGETHER).for_each(solve);
        } else {
            groups.chunks_mut(LD_WINDOWS_TOGETHER).for_each(solve);
        }
        progress.increment(ready_end - next);
        self.next_weight = ready_end;
        self.evict_rows(self.windows.first_member(ready_end));
    }

    /// Hands back the weights once the stream has delivered every marker the
    /// windows were cut for.
    fn finish(self) -> Result<Vec<f64>, HwePcaError> {
        if self.pushed != self.windows.len() || self.next_weight != self.windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        Ok(self.weights)
    }
}

#[cfg(test)]
mod tests;
