//! Ranges of a remote object, fetched ahead of their reader.
//!
//! Whoever reads a remote file knows the ranges it needs before the first read, and a large cohort
//! makes them many megabytes. They are therefore planned first, and a pool of workers keeps a bounded
//! window of them in flight ahead of the reader. The wait for one answer then overlaps the transfer of
//! others and the work on what has arrived.

use crate::pipeline_error::PipelineError;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Fetches exactly `length` bytes starting at an absolute object offset.
pub(crate) type SegmentFetch =
    Arc<dyn Fn(u64, usize) -> Result<Vec<u8>, PipelineError> + Send + Sync>;

/// One byte range of the object: `(start, length)`.
type Range = (u64, usize);

/// The requests that read ranges of an object, which ascend.
pub(crate) struct RangePlan {
    ranges: Vec<Range>,
}

impl RangePlan {
    /// Longest single request, but for a long scan.
    const MAX_RANGE: usize = 2 * 1024 * 1024;

    /// Widest run of unread bytes that one request covers to reach the next range. A
    /// request waits tens of milliseconds for its first byte, while this many
    /// bytes arrive in about a millisecond at cloud transfer rates, so narrow
    /// rows share requests instead of paying one each. A biobank cohort's rows
    /// are wider than the gap, so their plans stay exact.
    pub(crate) const MAX_GAP: u64 = 64 * 1024;

    /// A plan over byte `ranges`, which ascend and are disjoint, each read whole. A long scan
    /// asks for more bytes a request, so that it makes fewer of them.
    pub(crate) fn over(ranges: impl IntoIterator<Item = std::ops::Range<u64>>) -> Self {
        let ranges: Vec<std::ops::Range<u64>> = ranges.into_iter().collect();
        let total: u64 = ranges.iter().map(|range| range.end - range.start).sum();
        let longest = (total / 256).clamp(Self::MAX_RANGE as u64, 4 * Self::MAX_RANGE as u64);
        let mut planned = Vec::with_capacity(ranges.len());
        for range in ranges {
            let mut start = range.start;
            while start < range.end {
                let length = (range.end - start).min(longest);
                planned.push((start, length as usize));
                start += length;
            }
        }
        Self { ranges: planned }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Index of the range containing `offset`; reads outside the plan are errors.
    fn index_of(&self, offset: u64) -> Result<usize, PipelineError> {
        let index = self.ranges.partition_point(|&(start, _)| start <= offset).checked_sub(1);
        index
            .filter(|&index| offset - self.ranges[index].0 < self.ranges[index].1 as u64)
            .ok_or_else(|| PipelineError::Io("Read outside the planned ranges".into()))
    }
}

/// Memory and concurrency bounds of a [`PlannedReader`].
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// Bytes dispatched and not yet discarded: in flight plus received but unread.
    pub window_bytes: usize,
    /// Bytes to keep in flight; divided by the mean range size to choose workers.
    pub in_flight_bytes: usize,
    pub min_workers: usize,
    pub max_workers: usize,
}

/// A remote worker's stack: std's default. A Cloud Storage fetch polls its request's future on
/// the worker, TLS handshake and token refresh included, which cannot be measured on a cluster
/// without a bucket to read, and a thread that outgrows its stack crashes the run; so the remote
/// stack stays as it was and is charged in full.
const REMOTE_WORKER_STACK_BYTES: usize = 2 << 20;

/// Sized for a cohort whose rows are ~100 KB: a full window of such rows
/// keeps a 10-30 Gbps VM busy while request latency stays the bottleneck.
pub(crate) const LIMITS: Limits = Limits {
    window_bytes: 256 * 1024 * 1024,
    in_flight_bytes: 128 * 1024 * 1024,
    min_workers: 8,
    max_workers: 256,
};

/// [`LIMITS`] within this machine's memory, as available when first asked.
pub(crate) fn remote_limits() -> Limits {
    static REMOTE: std::sync::OnceLock<Limits> = std::sync::OnceLock::new();
    *REMOTE.get_or_init(|| limits_within(crate::memory::memory_bytes().1))
}

/// [`LIMITS`] with the window at most an eighth of `available` bytes and the
/// in-flight target at most half the window. With no memory to spare (a limit
/// that cannot be established reads as zero) one range is fetched at a time.
fn limits_within(available: u64) -> Limits {
    let window_bytes = usize::try_from(available / 8)
        .unwrap_or(usize::MAX)
        .min(LIMITS.window_bytes);
    Limits {
        window_bytes,
        in_flight_bytes: LIMITS.in_flight_bytes.min(window_bytes / 2),
        ..LIMITS
    }
}

struct State {
    /// Lowest range index the consumer may still ask for.
    consumer: usize,
    /// Next range index a worker will take.
    dispatch: usize,
    /// Received ranges at or beyond `consumer`, by index.
    ready: BTreeMap<usize, Result<Arc<Vec<u8>>, PipelineError>>,
    /// Bytes in flight or in `ready`.
    window_bytes: usize,
    /// The most `window_bytes` has held.
    peak_bytes: usize,
    started: bool,
    /// No further ranges may be dispatched: the reader is being dropped or a
    /// fetch failed. The failure itself is delivered through `ready`.
    halted: bool,
}

struct Shared {
    limits: Limits,
    state: Mutex<State>,
    changed: Condvar,
}

/// Serves reads from a [`RangePlan`] while workers prefetch ahead of them.
///
/// Reads are expected in plan order; a read behind the consumer position is
/// served by one synchronous request and never disturbs the prefetch window.
/// Workers start on the first read, at that read's position.
pub(crate) struct PlannedReader {
    plan: Arc<RangePlan>,
    fetch: SegmentFetch,
    shared: Arc<Shared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl PlannedReader {
    /// A reader within the fixed [`LIMITS`], so that tests do not depend on
    /// this machine's memory. Remote callers use [`remote_limits`].
    #[cfg(test)]
    pub(crate) fn new(plan: RangePlan, fetch: SegmentFetch) -> Self {
        Self::with_limits(plan, fetch, LIMITS)
    }

    pub(crate) fn with_limits(plan: RangePlan, fetch: SegmentFetch, limits: Limits) -> Self {
        Self {
            plan: Arc::new(plan),
            fetch,
            shared: Arc::new(Shared {
                limits,
                state: Mutex::new(State {
                    consumer: 0,
                    dispatch: 0,
                    ready: BTreeMap::new(),
                    window_bytes: 0,
                    peak_bytes: 0,
                    started: false,
                    halted: false,
                }),
                changed: Condvar::new(),
            }),
            workers: Mutex::new(Vec::new()),
        }
    }

    /// Concurrent requests: enough to keep the in-flight target full of
    /// ranges of this plan's mean size, within fixed bounds.
    fn worker_count(plan: &RangePlan, limits: &Limits) -> usize {
        if plan.is_empty() {
            return 0;
        }
        let mean = plan.ranges.iter().map(|&(_, n)| n).sum::<usize>() / plan.ranges.len();
        (limits.in_flight_bytes / mean.max(1))
            .clamp(limits.min_workers, limits.max_workers)
            .min(plan.ranges.len())
    }

    /// The most bytes this reader holds at once: ranges in flight plus received and unread stay
    /// within the window, except that a range is always dispatched into an empty one, and they
    /// never exceed the plan's ranges together.
    fn held_bytes_bound(&self) -> usize {
        let lengths = || self.plan.ranges.iter().map(|&(_, length)| length);
        let largest = lengths().max().unwrap_or(0);
        let total = lengths().fold(0usize, usize::saturating_add);
        self.shared.limits.window_bytes.max(largest).min(total)
    }

    /// The range containing `offset`, as `(range start, bytes)`.
    pub(crate) fn range_at(&self, offset: u64) -> Result<(u64, Arc<Vec<u8>>), PipelineError> {
        let index = self.plan.index_of(offset)?;
        let (start, length) = self.plan.ranges[index];
        let mut state = self.shared.state.lock().unwrap();
        if index < state.consumer {
            drop(state);
            return self.fetch_now(start, length);
        }
        state.consumer = index;
        let behind = {
            let ahead = state.ready.split_off(&index);
            std::mem::replace(&mut state.ready, ahead)
        };
        for &stale in behind.keys() {
            state.window_bytes -= self.plan.ranges[stale].1;
        }
        if index > state.dispatch {
            state.dispatch = index;
        }
        let spawn = !state.started;
        state.started = true;
        self.shared.changed.notify_all();
        if spawn {
            drop(state);
            self.spawn_workers();
            state = self.shared.state.lock().unwrap();
        }
        loop {
            if let Some(entry) = state.ready.get(&index) {
                return entry.clone().map(|data| (start, data));
            }
            if state.halted && index >= state.dispatch {
                drop(state);
                return self.fetch_now(start, length);
            }
            state = self.shared.changed.wait(state).unwrap();
        }
    }

    /// Copies the planned bytes at `offset` into `dst`, crossing ranges as needed.
    pub(crate) fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        let mut copied = 0;
        while copied < dst.len() {
            let position = offset + copied as u64;
            let (start, range) = self.range_at(position)?;
            let within = (position - start) as usize;
            let n = (range.len() - within).min(dst.len() - copied);
            dst[copied..copied + n].copy_from_slice(&range[within..within + n]);
            copied += n;
        }
        Ok(())
    }

    fn fetch_now(&self, start: u64, length: usize) -> Result<(u64, Arc<Vec<u8>>), PipelineError> {
        fetch_exact(&self.fetch, start, length).map(|data| (start, Arc::new(data)))
    }

    fn spawn_workers(&self) {
        let mut workers = self.workers.lock().unwrap();
        for _ in 0..Self::worker_count(&self.plan, &self.shared.limits) {
            let plan = Arc::clone(&self.plan);
            let fetch = Arc::clone(&self.fetch);
            let shared = Arc::clone(&self.shared);
            workers.push(
                std::thread::Builder::new()
                    .stack_size(REMOTE_WORKER_STACK_BYTES)
                    .spawn(move || worker(&plan, &fetch, &shared))
                    .expect("failed to spawn a read-plan worker"),
            );
        }
    }
}

impl Drop for PlannedReader {
    fn drop(&mut self) {
        let peak = {
            let mut state = self.shared.state.lock().unwrap();
            state.halted = true;
            state.peak_bytes
        };
        if peak > 0 {
            eprintln!(
                "> Read plan held at most {:.2} MiB in flight and unread, of a {:.2} MiB bound.",
                peak as f64 / (1 << 20) as f64,
                self.held_bytes_bound() as f64 / (1 << 20) as f64
            );
        }
        self.shared.changed.notify_all();
        for worker in self.workers.lock().unwrap().drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker(plan: &RangePlan, fetch: &SegmentFetch, shared: &Shared) {
    loop {
        let index = {
            let mut state = shared.state.lock().unwrap();
            loop {
                if state.halted || state.dispatch >= plan.ranges.len() {
                    return;
                }
                let length = plan.ranges[state.dispatch].1;
                if state.window_bytes == 0 || state.window_bytes + length <= shared.limits.window_bytes {
                    state.window_bytes += length;
                    state.peak_bytes = state.peak_bytes.max(state.window_bytes);
                    state.dispatch += 1;
                    break state.dispatch - 1;
                }
                state = shared.changed.wait(state).unwrap();
            }
        };
        let (start, length) = plan.ranges[index];
        let result = fetch_exact(fetch, start, length).map(Arc::new);
        let mut state = shared.state.lock().unwrap();
        if index < state.consumer {
            state.window_bytes -= length;
        } else {
            if result.is_err() {
                state.halted = true;
            }
            state.ready.insert(index, result);
        }
        shared.changed.notify_all();
    }
}

fn fetch_exact(fetch: &SegmentFetch, start: u64, length: usize) -> Result<Vec<u8>, PipelineError> {
    let data = fetch(start, length)?;
    if data.len() != length {
        return Err(PipelineError::Io(
            "A planned range returned an incorrect length".into(),
        ));
    }
    Ok(data)
}

/// Longest part of a whole-object download; all parts are requested at once.
const WHOLE_OBJECT_PART: usize = 8 * 1024 * 1024;

/// All `len` bytes of an object that starts with `first`: the others are downloaded in concurrent
/// parts.
pub(crate) fn fetch_rest(first: Vec<u8>, len: u64, fetch: &SegmentFetch) -> Result<Vec<u8>, PipelineError> {
    let length = usize::try_from(len)
        .map_err(|_| PipelineError::Io("Remote object is too large to hold in memory".into()))?;
    let held = first.len();
    let mut data = first;
    data.resize(length, 0);
    std::thread::scope(|scope| {
        let parts: Vec<_> = data[held..]
            .chunks_mut(WHOLE_OBJECT_PART)
            .enumerate()
            .map(|(index, part)| {
                let start = (held + index * WHOLE_OBJECT_PART) as u64;
                scope.spawn(move || {
                    part.copy_from_slice(&fetch_exact(fetch, start, part.len())?);
                    Ok::<_, PipelineError>(())
                })
            })
            .collect();
        for part in parts {
            part.join()
                .map_err(|_| PipelineError::Io("Remote range worker panicked".into()))??;
        }
        Ok::<_, PipelineError>(())
    })?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Byte value that identifies its own offset, so reassembly errors show.
    fn pattern(offset: u64, length: usize) -> Vec<u8> {
        (offset..offset + length as u64)
            .map(|o| (o % 251) as u8)
            .collect()
    }

    fn fetcher<F>(f: F) -> SegmentFetch
    where
        F: Fn(u64, usize) -> Result<Vec<u8>, PipelineError> + Send + Sync + 'static,
    {
        Arc::new(f)
    }

    /// A plan of the rows numbered `rows`, of `stride` bytes each, after a header of three bytes.
    fn rows_plan(rows: &[u64], stride: u64) -> RangePlan {
        RangePlan::over(rows.iter().map(|row| 3 + row * stride..3 + (row + 1) * stride))
    }

    /// A plan serves every byte of its ranges, the object's first included, and no other.
    #[test]
    fn a_plan_over_ranges_covers_them_and_nothing_else() {
        let long = 3 * RangePlan::MAX_RANGE as u64;
        let plan = RangePlan::over([0..10, 50..50 + long]);
        assert_eq!(plan.ranges[0], (0, 10));
        assert_eq!(plan.ranges.len(), 4);
        assert_eq!(plan.index_of(0).unwrap(), 0);
        assert!(plan.index_of(10).is_err());
        assert_eq!(plan.index_of(50 + long - 1).unwrap(), 3);
        assert!(plan.index_of(50 + long).is_err());
        assert!(RangePlan::over([]).is_empty());
        let reader = PlannedReader::new(plan, fetcher(|start, n| Ok(pattern(start, n))));
        let mut read = vec![0; 10];
        reader.read_at(0, &mut read).unwrap();
        assert_eq!(read, pattern(0, 10));
        let mut read = vec![0; long as usize];
        reader.read_at(50, &mut read).unwrap();
        assert!(read == pattern(50, long as usize));
        // Eight MiB is the most one request of a long scan asks for.
        let scan = RangePlan::over([0..1 << 34]);
        assert_eq!(scan.ranges[0], (0, 4 * RangePlan::MAX_RANGE));
    }

    #[test]
    fn worker_count_tracks_range_size_within_bounds() {
        let dense = rows_plan(&(0..64).collect::<Vec<_>>(), RangePlan::MAX_RANGE as u64);
        assert_eq!(
            PlannedReader::worker_count(&dense, &LIMITS),
            LIMITS.in_flight_bytes / RangePlan::MAX_RANGE
        );
        let scattered = rows_plan(&(0..2000).map(|r| r * 2).collect::<Vec<_>>(), 8);
        assert_eq!(
            PlannedReader::worker_count(&scattered, &LIMITS),
            LIMITS.max_workers
        );
        let tiny = rows_plan(&[0, 2], 8);
        assert_eq!(PlannedReader::worker_count(&tiny, &LIMITS), 2);
        assert_eq!(PlannedReader::worker_count(&rows_plan(&[], 8), &LIMITS), 0);
    }

    #[test]
    fn sequential_reads_are_prefetched_concurrently_and_correct() {
        // Every other row is required, so each range is one row, and there
        // are more ranges than the worker ceiling so the ceiling is reached.
        let rows: Vec<u64> = (0..300).map(|r| r * 2).collect();
        let plan = rows_plan(&rows, 64);
        let workers = PlannedReader::worker_count(&plan, &LIMITS);
        assert_eq!(workers, LIMITS.max_workers);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let bytes = Arc::new(AtomicUsize::new(0));
        let reader = PlannedReader::new(
            plan,
            fetcher({
                let (in_flight, peak, bytes) = (in_flight.clone(), peak.clone(), bytes.clone());
                move |offset, length| {
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(100));
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    bytes.fetch_add(length, Ordering::SeqCst);
                    Ok(pattern(offset, length))
                }
            }),
        );
        for &row in &rows {
            let offset = 3 + row * 64;
            let (start, data) = reader.range_at(offset + 5).unwrap();
            assert_eq!(start, offset);
            assert_eq!(*data, pattern(offset, 64));
        }
        assert!(peak.load(Ordering::SeqCst) >= workers / 4, "prefetch ran {} wide", peak.load(Ordering::SeqCst));
        drop(reader);
        assert_eq!(bytes.load(Ordering::SeqCst), 300 * 64);
    }

    #[test]
    fn resumed_reads_never_fetch_earlier_rows() {
        // Alternate rows keep every range distinct, so no range spans the
        // resume point and every fetched offset must lie at or beyond it.
        let rows: Vec<u64> = (0..4000).map(|r| r * 2).collect();
        let plan = rows_plan(&rows, 64);
        let resume_offset = 3 + rows[2500] * 64;
        let fetched = Arc::new(AtomicUsize::new(0));
        let reader = PlannedReader::new(
            plan,
            fetcher({
                let fetched = fetched.clone();
                move |offset, length| {
                    assert!(
                        offset >= resume_offset,
                        "fetched {offset} before the resume point"
                    );
                    fetched.fetch_add(1, Ordering::SeqCst);
                    Ok(pattern(offset, length))
                }
            }),
        );
        for &row in &rows[2500..] {
            let offset = 3 + row * 64;
            let (start, data) = reader.range_at(offset + 7).unwrap();
            assert_eq!(start, offset);
            assert_eq!(data[7], ((offset + 7) % 251) as u8);
        }
        drop(reader);
        assert_eq!(fetched.load(Ordering::SeqCst), 1500);
    }

    #[test]
    fn window_bounds_outstanding_bytes_and_is_fully_used() {
        let rows: Vec<u64> = (0..64).map(|r| r * 2).collect();
        let plan = rows_plan(&rows, 1024);
        let limits = Limits {
            window_bytes: 4096,
            in_flight_bytes: 1 << 20,
            min_workers: 8,
            max_workers: 8,
        };
        let outstanding = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let reader = PlannedReader::with_limits(
            plan,
            fetcher({
                let (outstanding, peak) = (outstanding.clone(), peak.clone());
                move |offset, length| {
                    let now = outstanding.fetch_add(length, Ordering::SeqCst) + length;
                    peak.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(3));
                    Ok(pattern(offset, length))
                }
            }),
            limits,
        );
        for &row in &rows {
            let offset = 3 + row * 1024;
            let (_, data) = reader.range_at(offset).unwrap();
            assert_eq!(*data, pattern(offset, 1024));
            // Bytes leave the window only once the consumer has moved past them.
            outstanding.fetch_sub(1024, Ordering::SeqCst);
        }
        assert!(peak.load(Ordering::SeqCst) <= limits.window_bytes, "peak {}", peak.load(Ordering::SeqCst));
        assert_eq!(peak.load(Ordering::SeqCst), limits.window_bytes);
    }

    #[test]
    fn all_workers_run_at_once_when_the_window_allows() {
        let rows: Vec<u64> = (0..16).map(|r| r * 3).collect();
        let plan = rows_plan(&rows, 8);
        let workers = PlannedReader::worker_count(&plan, &LIMITS);
        assert_eq!(workers, rows.len());
        let barrier = Arc::new(Barrier::new(workers));
        let reader = PlannedReader::new(
            plan,
            fetcher({
                let barrier = barrier.clone();
                move |offset, length| {
                    // Deadlocks unless every worker has a request in flight.
                    barrier.wait();
                    Ok(pattern(offset, length))
                }
            }),
        );
        for &row in &rows {
            let offset = 3 + row * 8;
            assert_eq!(*reader.range_at(offset).unwrap().1, pattern(offset, 8));
        }
    }

    #[test]
    fn reads_behind_the_consumer_are_served_without_disturbing_prefetch() {
        // Alternate rows keep every range distinct.
        let rows: Vec<u64> = (0..40).map(|r| r * 2).collect();
        let plan = rows_plan(&rows, 8);
        let reader = PlannedReader::new(plan, fetcher(|offset, length| Ok(pattern(offset, length))));
        reader.range_at(3 + rows[30] * 8).unwrap();
        let (start, data) = reader.range_at(3 + rows[2] * 8).unwrap();
        assert_eq!(start, 3 + rows[2] * 8);
        assert_eq!(*data, pattern(start, 8));
        let (start, data) = reader.range_at(3 + rows[31] * 8).unwrap();
        assert_eq!(start, 3 + rows[31] * 8);
        assert_eq!(*data, pattern(start, 8));
    }

    #[test]
    fn failures_and_short_responses_reach_the_consumer() {
        let rows: Vec<u64> = (0..30).map(|r| r * 2).collect();
        let plan = rows_plan(&rows, 8);
        let failing = 3 + rows[20] * 8;
        let reader = PlannedReader::new(
            plan,
            fetcher(move |offset, length| {
                if offset == failing {
                    Err(PipelineError::Io("segment failed".into()))
                } else {
                    Ok(pattern(offset, length))
                }
            }),
        );
        for &row in &rows[..20] {
            reader.range_at(3 + row * 8).unwrap();
        }
        let error = reader.range_at(failing).unwrap_err();
        assert!(error.to_string().contains("segment failed"));

        let plan = rows_plan(&rows, 8);
        let reader = PlannedReader::new(plan, fetcher(|_, length| Ok(vec![0; length - 1])));
        assert!(reader.range_at(3).unwrap_err().to_string().contains("incorrect length"));
        assert!(reader.range_at(4).is_err());
    }

    #[test]
    fn whole_object_parts_are_requested_together_and_reassembled() {
        let len = 2 * WHOLE_OBJECT_PART as u64 + 5;
        let barrier = Arc::new(Barrier::new(3));
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let fetch = fetcher({
            let (barrier, ranges) = (barrier.clone(), ranges.clone());
            move |offset, length| {
                ranges.lock().unwrap().push((offset, length));
                // All three parts must be in flight before any returns.
                barrier.wait();
                Ok(pattern(offset, length))
            }
        });
        let part = WHOLE_OBJECT_PART as u64;
        for held in [0, 7] {
            let first = pattern(0, held);
            assert_eq!(fetch_rest(first, held as u64 + len, &fetch).unwrap(), pattern(0, held + len as usize));
            let mut actual = std::mem::take(&mut *ranges.lock().unwrap());
            actual.sort_unstable();
            let start = held as u64;
            assert_eq!(actual, [(start, WHOLE_OBJECT_PART), (start + part, WHOLE_OBJECT_PART), (start + 2 * part, 5)]);
        }

        let unused = fetcher(|_, _| Err(PipelineError::Io("no request expected".into())));
        assert!(fetch_rest(Vec::new(), 0, &unused).unwrap().is_empty());
        let failing = fetcher(|offset, length| {
            if offset > 0 { Err(PipelineError::Io("failed part".into())) } else { Ok(pattern(offset, length)) }
        });
        assert!(fetch_rest(Vec::new(), len, &failing).unwrap_err().to_string().contains("failed part"));
        let short = fetcher(|_, length| Ok(vec![0; length - 1]));
        assert!(fetch_rest(Vec::new(), 5, &short).unwrap_err().to_string().contains("incorrect length"));
    }

    #[test]
    fn remote_limits_shrink_the_window_to_available_memory() {
        let roomy = limits_within(64 << 30);
        assert_eq!(
            (roomy.window_bytes, roomy.in_flight_bytes, roomy.max_workers),
            (LIMITS.window_bytes, LIMITS.in_flight_bytes, LIMITS.max_workers)
        );
        let small = limits_within(1 << 30);
        assert_eq!((small.window_bytes, small.in_flight_bytes), (128 << 20, 64 << 20));
        let unknown = limits_within(0);
        assert_eq!((unknown.window_bytes, unknown.in_flight_bytes), (0, 0));

        // With no window a reader still makes progress, one range at a time.
        let plan = rows_plan(&[0, 2, 4], 4);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let reader = PlannedReader::with_limits(
            plan,
            fetcher({
                let in_flight = in_flight.clone();
                move |offset, length| {
                    assert_eq!(in_flight.fetch_add(1, Ordering::SeqCst), 0, "one range at a time");
                    std::thread::sleep(Duration::from_millis(2));
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    Ok(pattern(offset, length))
                }
            }),
            unknown,
        );
        for row in [0u64, 2, 4] {
            let mut bytes = [0u8; 4];
            reader.read_at(3 + 4 * row, &mut bytes).unwrap();
            assert_eq!(bytes.to_vec(), pattern(3 + 4 * row, 4));
        }
    }
}
