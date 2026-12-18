//! Weights that keep a stretch of markers in linkage disequilibrium from counting once for each.

mod pairs;

use super::FitOptions;
use super::budget::krylov_basis_budget_bytes;
use crate::map::genotypes::{
    NO_VARIANTS, NOT_IN_PACKED_CALLS, VariantBlockSource, for_each_block,
    for_each_packed_masked_code,
};
use crate::map::model::{HwePcaError, LdWeights, VariantStatistics};
use crate::map::progress::{Progress, Stage, StageProgress};
use crate::map::variant_filter::{MatchKind, VariantKey};
use dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as llt_factor, solve as llt_solve};
use faer::{Conj, Mat, Par};
use pairs::{Marker, dot};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::ops::{Index, Range};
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
#[derive(Debug)]
pub(super) struct LdWindows {
    ranges: Vec<Range<usize>>,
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
            ranges,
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

/// The weights of all markers, and their statistics, which the pass takes on the way.
pub(super) fn statistics_and_ld_weights<S: VariantBlockSource>(
    source: &mut S,
    block_capacity: usize,
    windows: &LdWindows,
    progress: Progress,
) -> Result<(VariantStatistics, LdWeights), HwePcaError> {
    let n_samples = source.n_samples();
    let stage = progress.start(Stage::AlleleStatistics, windows.len());
    let mut stream = LdWeightStream {
        n_samples,
        windows,
        progress: progress.start(Stage::LdWeights, windows.len()),
        statistics: VariantStatistics::default(),
        markers: Tail::new(),
        rows: Tail::new(),
        weights: Vec::with_capacity(windows.len()),
    };

    source.reset().map_err(HwePcaError::from_source)?;
    // 2-bit calls are what the pairs are counted from, so nothing is decoded where the
    // source has them.
    if let Some(packed) = source.hard_call_packed() {
        let marker = |variant| {
            let bytes = packed.slice(variant, 1)?;
            let swapped = packed.match_kind(variant) == MatchKind::Swap;
            if packed.sample_selection().is_none() {
                return Some(Marker::from_codes(bytes, n_samples, swapped));
            }
            let mut kept = vec![0u8; n_samples.div_ceil(4)];
            let masks = packed.sample_byte_masks()?;
            for_each_packed_masked_code(bytes, masks, n_samples, |sample, code| {
                kept[sample / 4] |= code << (2 * (sample % 4));
            })?;
            Some(Marker::from_codes(&kept, n_samples, swapped))
        };
        let n_variants = packed.n_variants();
        for start in (0..n_variants).step_by(LD_PUSH_CHUNK) {
            let end = (start + LD_PUSH_CHUNK).min(n_variants);
            let markers: Option<Vec<_>> = (start..end).into_par_iter().map(marker).collect();
            stream.push(markers.ok_or(HwePcaError::InvalidInput(NOT_IN_PACKED_CALLS))?)?;
            stage.advance(end);
        }
        stage.finish(n_variants);
    } else {
        for_each_block(source, block_capacity, &stage, |_, dosages| {
            for chunk in dosages.chunks(LD_PUSH_CHUNK * n_samples) {
                let markers = chunk.par_chunks(n_samples).map(Marker::from_dosages);
                stream.push(markers.collect())?;
            }
            Ok(())
        })?;
    }
    if stream.weights.len() != windows.len() {
        return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
    }
    if windows.len() == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS));
    }
    stream.progress.finish(windows.len());
    let weights = LdWeights {
        weights: stream.weights,
        window: windows.size,
        bp_window: windows.bp_window,
        ridge: windows.ridge,
    };
    Ok((stream.statistics, weights))
}

/// Markers are taken this many at a time, so that converting and pairing them fans out
/// across threads while no more are kept than the windows span and one chunk.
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
/// definite, see [`Marker::r2`], so there is exactly one such `x`.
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

/// The latest items of a sequence, under the numbers they have in it.
struct Tail<T> {
    first: usize,
    items: VecDeque<T>,
}

impl<T> Tail<T> {
    fn new() -> Self {
        Self {
            first: 0,
            items: VecDeque::new(),
        }
    }

    fn end(&self) -> usize {
        self.first + self.items.len()
    }

    fn drop_before(&mut self, keep_from: usize) {
        while self.first < keep_from && self.items.pop_front().is_some() {
            self.first += 1;
        }
    }
}

impl<T> Index<usize> for Tail<T> {
    type Output = T;

    fn index(&self, number: usize) -> &T {
        &self.items[number - self.first]
    }
}

/// The LD pass over the markers in stream order.
///
/// Every pair of markers that any window brings together has its r² estimated exactly
/// once, when the later of the two arrives. A window's table is then assembled from
/// those estimates instead of from a fresh traversal of the cohort, and solved once for
/// every centre it is the window of.
struct LdWeightStream<'a> {
    n_samples: usize,
    windows: &'a LdWindows,
    progress: StageProgress,
    statistics: VariantStatistics,
    /// The markers that some later one is paired with.
    markers: Tail<Marker>,
    /// For the markers that some unsolved window holds, the r² with every earlier one from
    /// [`LdWindows::first_partner`] on.
    rows: Tail<Vec<f64>>,
    /// Those of the centres solved so far.
    weights: Vec<f64>,
}

impl LdWeightStream<'_> {
    /// Takes the next markers and solves every centre they complete.
    fn push(&mut self, markers: Vec<Marker>) -> Result<(), HwePcaError> {
        let first = self.markers.end();
        let last = first + markers.len();
        if last > self.windows.len() {
            return Err(HwePcaError::InvalidInput(LD_RANGE_LIST_MISMATCH));
        }
        let moments: Vec<_> = markers.iter().map(|marker| marker.moments).collect();
        self.statistics.push_moments(&moments);

        let (windows, n_samples) = (self.windows, self.n_samples);
        self.markers.drop_before(windows.first_partner(first));
        self.markers.items.extend(markers);
        let markers = &self.markers;
        let row = |marker: usize| -> Vec<f64> {
            (windows.first_partner(marker)..marker)
                .map(|partner| markers[marker].r2(&markers[partner], n_samples))
                .collect()
        };
        let rows: Vec<_> = (first..last).into_par_iter().map(row).collect();
        self.rows.items.extend(rows);
        self.solve_ready();
        Ok(())
    }

    /// Solves every centre whose window is now complete, once there are enough of them.
    fn solve_ready(&mut self) {
        let (windows, arrived) = (self.windows, self.markers.end());
        let next = self.weights.len();
        let ready_end = windows.ready_end(next, arrived);
        if ready_end - next < LD_SOLVE_CHUNK && arrived < windows.len() {
            return;
        }
        self.weights.resize(ready_end, 0.0);

        // Base-pair windows move only when a marker enters or leaves the span,
        // so runs of consecutive centres share one range; on a 562k-marker
        // microarray at 500 kbp that is two centres in five.
        let mut groups: Vec<(usize, &Range<usize>, &mut [f64])> = Vec::new();
        let mut unsolved = &mut self.weights[next..];
        let mut centre = next;
        for run in windows.ranges[next..ready_end].chunk_by(|a, b| a == b) {
            let (weights, rest) = std::mem::take(&mut unsolved).split_at_mut(run.len());
            groups.push((centre, &run[0], weights));
            unsolved = rest;
            centre += run.len();
        }
        let rows = &self.rows;
        groups
            .par_chunks_mut(LD_WINDOWS_TOGETHER)
            .for_each(|together| {
                solve_ld_windows(together, windows.ridge, |marker| {
                    (windows.first_partner(marker), &rows[marker])
                });
            });
        self.progress.increment(ready_end - next);
        self.rows.drop_before(windows.first_member(ready_end));
    }
}

#[cfg(test)]
mod tests;
