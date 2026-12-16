//! Scores a prepared plan: what memory it may take, its genotype files and the engine's pass over
//! them.

use crate::adapt_plink2::GenomeBuild;
use crate::pipeline_error::PipelineError;
use crate::score::complex::{conflict_report, plan_sites};
use crate::score::engine::{self, Input, Settings};
pub use crate::score::engine::{Dispatch, Split};
use crate::score::io::{self, BedSource};
use crate::score::types::PreparationResult;
use crossbeam_channel::{Receiver, RecvTimeoutError, bounded};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::io::IsTerminal;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_RAM_FRACTION_NUMERATOR: u64 = 7;
const DEFAULT_RAM_FRACTION_DENOMINATOR: u64 = 10;

// ------------ memory budget

#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    max_ram_bytes: usize,
    resident_bytes: usize,
}

impl MemoryBudget {
    fn auto() -> Self {
        let max_ram_bytes = default_max_ram_bytes().max(1);
        // Free pages the allocator kept from preparation are not held: return them first, so the
        // reading counts what this process holds, not what its allocator happened to keep.
        crate::memory::release_free_heap();
        let resident_bytes = usize::try_from(crate::memory::resident_bytes()).unwrap_or(usize::MAX);
        Self {
            max_ram_bytes,
            resident_bytes,
        }
    }

    /// A budget of `max_ram_bytes` read while this process held `resident_bytes`, as a test
    /// states the memory a run plans against.
    #[cfg(test)]
    pub(crate) fn of(max_ram_bytes: usize, resident_bytes: usize) -> Self {
        Self {
            max_ram_bytes,
            resident_bytes,
        }
    }

    #[inline]
    pub fn max_ram_bytes(self) -> usize {
        self.max_ram_bytes
    }

    /// What this process held when the budget was read, which the budget itself does not charge.
    #[inline]
    pub fn resident_bytes(self) -> usize {
        self.resident_bytes
    }
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::auto()
    }
}

/// The budget: a fraction of this process's memory, and of its fair share.
///
/// Sizing a budget from free memory alone is a claim about the future -- that nothing
/// else will allocate -- and that claim is false whenever a caller scores several
/// chromosomes at once. Each sibling observes the same free memory, each takes its
/// fraction of the whole, and together they commit a multiple of what exists. The
/// contention is observable, so it is observed rather than described by the caller: the
/// siblings are the gnomon processes that plan against the same memory limit
/// ([`crate::memory::memory_share`]).
fn default_max_ram_bytes() -> usize {
    let (total, available, siblings) = crate::memory::memory_share("gnomon");
    memory_budget_from_system(available, total, siblings)
}

fn memory_budget_from_system(available: u64, total: u64, siblings: u64) -> usize {
    // TWO BOUNDS, AND THE SMALLER WINS.
    //
    // The first is the historical one: a fraction of what is free right now. Alone on a
    // machine that is the whole story.
    //
    // The second is this process's fair share of the machine as a whole. It exists
    // because the first is unstable exactly when it matters: siblings starting together
    // each see memory the others have not yet touched, so a free-memory reading taken at
    // startup licenses far more than the machine can honour once everyone is resident.
    // A share of TOTAL memory does not move as siblings warm up, so it holds the
    // aggregate at one machine's worth however the starts are staggered.
    //
    // A smaller budget selects a plan with less read ahead and one set of cells. Zero
    // free memory must never turn into permission to allocate another eight GiB.
    let by_free =
        available.saturating_mul(DEFAULT_RAM_FRACTION_NUMERATOR) / DEFAULT_RAM_FRACTION_DENOMINATOR;
    let by_fair_share = total.saturating_mul(DEFAULT_RAM_FRACTION_NUMERATOR)
        / DEFAULT_RAM_FRACTION_DENOMINATOR
        / siblings.max(1);
    let candidate = by_free.min(by_fair_share);
    usize::try_from(candidate).unwrap_or(usize::MAX).max(1)
}

/// Refuses a plan that no way of scoring fits into the budget, before anything is opened.
pub fn preflight_memory(
    prep_result: &PreparationResult,
    memory_budget: MemoryBudget,
) -> Result<(), PipelineError> {
    let sites = plan_sites(prep_result)?;
    let (_, bytes) = engine::plan_shape(prep_result, &sites, memory_budget, Split::Decide, Input::UNOPENED)?;
    eprintln!(
        "> Memory budget: {}; scoring is expected to hold {}.",
        format_bytes(memory_budget.max_ram_bytes()),
        format_bytes(bytes)
    );
    Ok(())
}

pub fn format_bytes(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// The stack a thread scoring starts may touch: std's default for a spawned thread, 2 MiB, or
/// `RUST_MIN_STACK` when it is set. Its pages count toward the peak like any other.
pub(crate) fn thread_stack_bytes() -> usize {
    std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or(2 << 20)
}

// ------------ runs

/// A prepared plan and how to run it.
pub struct PipelineContext {
    pub prep_result: Arc<PreparationResult>,
    pub memory_budget: MemoryBudget,
    pub genome_build: Option<GenomeBuild>,
    /// The kernel of every row; [`Dispatch::Decide`] outside tests and benchmarks.
    pub dispatch: Dispatch,
    /// How the workers share the run; [`Split::Decide`] outside tests and benchmarks.
    pub split: Split,
}

impl PipelineContext {
    pub fn new(prep_result: Arc<PreparationResult>) -> Self {
        Self::with_budget(prep_result, MemoryBudget::default(), None)
    }

    pub fn with_budget(
        prep_result: Arc<PreparationResult>,
        memory_budget: MemoryBudget,
        genome_build: Option<GenomeBuild>,
    ) -> Self {
        Self { prep_result, memory_budget, genome_build, dispatch: Dispatch::Decide, split: Split::Decide }
    }
}

/// Every scored person's exact cells (people × stride lanes) and missing counts (people × scores).
pub fn run(context: &PipelineContext) -> Result<(Vec<i64>, Vec<u32>), PipelineError> {
    run_on(context, io::open_genotypes(&context.prep_result, context.genome_build)?)
}

/// [`run`] on the plan's genotype files, opened.
fn run_on(
    context: &PipelineContext,
    sources: Vec<BedSource>,
) -> Result<(Vec<i64>, Vec<u32>), PipelineError> {
    let prep = &context.prep_result;
    let total = prep.required_bim_indices.len() as u64;
    let scored = Arc::new(AtomicU64::new(0));
    let bar = create_progress_bar(total, "Computing scores...");
    let outcome = thread::scope(|scope| {
        let (progress_lifetime, completion) = bounded(0);
        let (count, shown) = (Arc::clone(&scored), bar.clone());
        scope.spawn(move || update_pipeline_progress(count, shown, total, completion));
        let settings = Settings {
            budget: context.memory_budget,
            dispatch: context.dispatch,
            split: context.split,
            scored: &scored,
        };
        let outcome = engine::run(prep, &sources, &settings);
        drop(progress_lifetime);
        outcome
    })?;
    bar.finish_with_message("Computation complete.");
    if let Some(warning) = conflict_report(&outcome.conflicts, prep) {
        eprintln!("{warning}");
    }
    Ok((outcome.cells, outcome.counts))
}

// ------------ progress

fn create_progress_bar(len: u64, message: &str) -> ProgressBar {
    let draw_target = if std::io::stderr().is_terminal() {
        ProgressDrawTarget::stderr_with_hz(20)
    } else {
        ProgressDrawTarget::hidden()
    };

    let pb = ProgressBar::with_draw_target(Some(len), draw_target);
    pb.set_style(
        ProgressStyle::with_template(
            "\n> [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta}) {msg}",
        )
        .unwrap()
        .progress_chars("█▉▊▋▌▍▎▏  "),
    );
    pb.set_message(message.to_string());

    pb
}

/// Emit periodic plain-text progress lines to stderr when stderr isn't
/// a TTY (the subprocess case: callers pipe gnomon's output and don't
/// see the indicatif bar). Returns whether a line was actually printed,
/// so the caller can update its bookkeeping.
fn maybe_emit_text_progress(
    processed: u64,
    total: u64,
    last_print: &mut Instant,
    last_pct: &mut u64,
    interval: Duration,
    pct_step: u64,
) -> bool {
    let pct = if total == 0 {
        100
    } else {
        processed.saturating_mul(100) / total
    };
    let now = Instant::now();
    let due_by_time = now.duration_since(*last_print) >= interval;
    let due_by_pct = pct >= last_pct.saturating_add(pct_step);
    if !(due_by_time || due_by_pct) {
        return false;
    }
    eprintln!("> Progress: {processed}/{total} variants ({pct}%)");
    *last_print = now;
    *last_pct = pct;
    true
}

/// The completion sender belongs to the pipeline scope, so dropping it wakes
/// this monitor on success, early error, or unwinding. Progress is not a lifetime
/// signal: a failed producer cannot reach its advertised variant count.
fn update_pipeline_progress(
    count: Arc<AtomicU64>,
    bar: ProgressBar,
    total: u64,
    completion: Receiver<()>,
) {
    let stderr_is_tty = std::io::stderr().is_terminal();
    let mut last_print = Instant::now();
    let initial = count.load(Ordering::Relaxed);
    let mut last_pct = if total == 0 {
        100
    } else {
        initial.saturating_mul(100) / total
    };
    if !stderr_is_tty {
        eprintln!("> Progress: {initial}/{total} variants ({last_pct}%)");
    }
    while count.load(Ordering::Relaxed) < total {
        let processed = count.load(Ordering::Relaxed);
        bar.set_position(processed);
        if !stderr_is_tty {
            maybe_emit_text_progress(
                processed,
                total,
                &mut last_print,
                &mut last_pct,
                Duration::from_secs(5),
                5,
            );
        }
        if !matches!(
            completion.recv_timeout(Duration::from_millis(200)),
            Err(RecvTimeoutError::Timeout)
        ) {
            break;
        }
    }
    let processed = count.load(Ordering::Relaxed);
    bar.set_position(processed);
    if !stderr_is_tty && processed >= total {
        eprintln!("> Progress: {total}/{total} variants (100%)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::cells::ExactPlan;
    use crate::score::types::{PersonSubset, PipelineKind};
    use std::fs;

    fn memory_test_prep(people: usize, scores: usize) -> PreparationResult {
        let names: Vec<String> = (0..scores).map(|i| format!("S{i}")).collect();
        PreparationResult {
            exact: ExactPlan::new(Vec::new(), &[], &[], &[0], &[], &names).expect("empty plan"),
            sparse_score_columns: vec![],
            sparse_row_offsets: vec![0],
            required_bim_indices: vec![],
            complex_rules: vec![],
            score_names: names,
            score_variant_counts: vec![0; scores],
            coverage: Default::default(),
            person_subset: PersonSubset::All,
            final_person_iids: vec![],
            num_people_to_score: people,
            total_variants_in_bim: 0,
            bytes_per_variant: people.div_ceil(4) as u64,
            pipeline_kind: PipelineKind::SingleFile("memory-test".into()),
        }
    }

    #[test]
    fn zero_free_memory_never_grants_an_emergency_allocation() {
        assert_eq!(memory_budget_from_system(0, 512 << 30, 1), 1);
        assert_eq!(memory_budget_from_system(512 << 30, 0, 1), 1);
        assert_eq!(memory_budget_from_system(1000, 10000, 2), 700);
        assert_eq!(memory_budget_from_system(9000, 10000, 10), 700);
    }

    #[test]
    fn preflight_refuses_huge_outputs_without_allocating_them() {
        let budget = MemoryBudget::of(64 << 20, 0);
        assert!(preflight_memory(&memory_test_prep(500_000, 1000), budget).is_err());
        assert!(preflight_memory(&memory_test_prep(usize::MAX, 2), budget).is_err());
        assert!(preflight_memory(&memory_test_prep(64, 4), budget).is_ok());
        let refusal = preflight_memory(&memory_test_prep(500_000, 1000), budget).unwrap_err().to_string();
        assert!(refusal.contains("500000 people and 1000 scores") && refusal.contains("64.00 MiB"), "{refusal}");
    }

    #[test]
    fn small_cohort_complex_scoring_matches_manual_dosages_across_filesets() {
        let dir = tempfile::tempdir().unwrap();
        let fam = (0..7)
            .map(|i| format!("F I{i} 0 0 0 -9\n"))
            .collect::<String>();
        let rows = [
            "1 a 0 100 A G\n",
            "1 b 0 150 C T\n",
            "1 c 0 200 A C\n",
            "1 d 0 200 G C\n",
        ];
        let calls: [[u8; 7]; 4] = [
            [0, 1, 2, 3, 3, 2, 0],
            [3, 2, 1, 0, 1, 0, 2],
            [2, 3, 0, 1, 2, 1, 3],
            // The split site's second ALT: no one carries more ALT copies at 1:200 than two.
            [3, 2, 3, 0, 2, 1, 3],
        ];
        let weights = dir.path().join("weights.tsv");
        fs::write(&weights, "variant_id\teffect_allele\tother_allele\tS\n1:100\tG\tA\t0.25\n1:150\tC\tT\t0.5\n1:200\tC\tA\t0.125\n").unwrap();
        let keep = dir.path().join("keep.txt");
        fs::write(&keep, "I1\nI4\nI6\n").unwrap();
        for split in [false, true] {
            let mut prefixes = Vec::new();
            let ranges = if split { vec![0..2, 2..4] } else { vec![0..4] };
            for (part, range) in ranges.into_iter().enumerate() {
                let prefix = dir.path().join(format!("panel-{split}-{part}"));
                fs::write(prefix.with_extension("fam"), &fam).unwrap();
                fs::write(prefix.with_extension("bim"), rows[range.clone()].concat()).unwrap();
                let mut bed = vec![0x6c, 0x1b, 0x01];
                for row in &calls[range] {
                    for chunk in row.chunks(4) {
                        bed.push(
                            chunk
                                .iter()
                                .enumerate()
                                .fold(0, |byte, (i, call)| byte | (call << (2 * i))),
                        );
                    }
                }
                fs::write(prefix.with_extension("bed"), bed).unwrap();
                prefixes.push(prefix);
            }
            for subset in [None, Some(keep.as_path())] {
                let prep = Arc::new(
                    crate::score::prepare::prepare_for_computation(
                        &prefixes,
                        std::slice::from_ref(&weights),
                        subset,
                        None,
                    )
                    .unwrap(),
                );
                assert_eq!(prep.complex_rules.len(), 1);
                let context = PipelineContext::new(Arc::clone(&prep));
                let (scores, missing) = run(&context).unwrap();
                for (out, iid) in prep.final_person_iids.iter().enumerate() {
                    let fam: usize = iid[1..].parse().unwrap();
                    let mut expected = 0.0;
                    let mut expected_missing = 0;
                    for (row, weight) in [0.25, 0.5].into_iter().enumerate() {
                        let packed = calls[row][fam];
                        if packed == 1 {
                            expected_missing += 1;
                        } else {
                            let dosage = match packed {
                                0 => 0.0,
                                2 => 1.0,
                                3 => 2.0,
                                _ => unreachable!(),
                            };
                            expected += weight * if row == 1 { 2.0 - dosage } else { dosage };
                        }
                    }
                    // 1:200 C is the REF both rows there carry: two less both ALTs' copies, the
                    // allele 1 of each row, and missing when either row is.
                    let alternate = |packed: u8| match packed {
                        0 => 2.0,
                        2 => 1.0,
                        3 => 0.0,
                        _ => unreachable!(),
                    };
                    match (calls[2][fam], calls[3][fam]) {
                        (1, _) | (_, 1) => expected_missing += 1,
                        (a, g) => expected += 0.125 * (2.0 - alternate(a) - alternate(g)),
                    }
                    let stride = prep.exact().stride();
                    assert_eq!(
                        prep.exact()
                            .sum(0, &scores[out * stride..(out + 1) * stride]),
                        expected,
                        "split={split}, person={fam:?}"
                    );
                    assert_eq!(missing[out], expected_missing);
                }
            }
        }
    }

    /// Sources that give each row once score as local files do, sites that read several rows
    /// included, and say so when the genotypes turn out too short.
    #[test]
    fn sources_that_give_each_row_once_score_like_local_files() {
        let dir = tempfile::tempdir().unwrap();
        let (people, rows) = (301usize, 90usize);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut bim = String::new();
        let mut weights = String::from("variant_id\teffect_allele\tother_allele\tS\tT\n");
        for row in 0..rows {
            // Every ninth position has a second ALT on the row after it.
            let second = row % 9 == 1;
            let position = 100 + row - usize::from(second);
            bim.push_str(&format!("1 r{row} 0 {position} {} A\n", if second { "G" } else { "C" }));
            if !second {
                let effect = if row % 9 == 0 || row % 2 == 0 { ("A", "C") } else { ("C", "A") };
                weights.push_str(&format!("1:{position}\t{}\t{}\t0.{row}1\t-1.{row}\n", effect.0, effect.1));
            }
        }
        let row_bytes = people.div_ceil(4);
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend((0..rows * row_bytes).map(|_| next() as u8));
        let prefix = dir.path().join("cohort");
        fs::write(prefix.with_extension("bim"), &bim).unwrap();
        fs::write(prefix.with_extension("bed"), &bed).unwrap();
        fs::write(
            prefix.with_extension("fam"),
            (0..people).map(|i| format!("F I{i} 0 0 0 -9\n")).collect::<String>(),
        )
        .unwrap();
        let table = dir.path().join("weights.tsv");
        fs::write(&table, &weights).unwrap();
        let keep = dir.path().join("keep.txt");
        fs::write(&keep, (40..people).step_by(3).map(|i| format!("I{i}\n")).collect::<String>()).unwrap();
        for subset in [None, Some(keep.as_path())] {
            let prep = Arc::new(
                crate::score::prepare::prepare_for_computation(
                    std::slice::from_ref(&prefix),
                    std::slice::from_ref(&table),
                    subset,
                    None,
                )
                .unwrap(),
            );
            assert_eq!(prep.complex_rules.len(), rows / 9);
            let want = run(&PipelineContext::new(Arc::clone(&prep))).unwrap();
            for split in [Split::Decide, Split::Rows, Split::People] {
                let mut context = PipelineContext::new(Arc::clone(&prep));
                context.split = split;
                assert!(run_on(&context, io::once(bed.clone())).unwrap() == want, "{split:?}");
                let short = run_on(&context, io::once(bed[..bed.len() - 1].to_vec())).unwrap_err().to_string();
                assert!(short.contains("read past the end"), "{short}");
            }
        }
    }

    /// With the least memory that will do, a run has three batches of a few rows, so its reader waits
    /// again and again for the workers to hand one back. It must end on one thread and on two, from a
    /// file read in place and from one the pool helps to decode.
    #[test]
    fn a_tight_run_ends_on_one_and_on_two_threads() {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
        let dir = tempfile::tempdir().unwrap();
        let mut rows = String::from("variant_id\teffect_allele\tother_allele\tS\tT\n");
        for (row, line) in fs::read_to_string(data.join("ld.bim")).unwrap().lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let (position, one, two) = (fields[3], fields[4], fields[5]);
            rows.push_str(&format!("{}:{position}\t{one}\t{two}\t0.{row}\t-1.{row}\n", fields[0]));
        }
        let table = dir.path().join("weights.tsv");
        fs::write(&table, rows).unwrap();
        let mut want = None;
        for name in ["ld", "ld_p"] {
            let prep = Arc::new(
                crate::score::prepare::prepare_for_computation(
                    &[data.join(name)],
                    std::slice::from_ref(&table),
                    None,
                    None,
                )
                .unwrap(),
            );
            for threads in [1, 2] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let mut bytes = 1 << 20;
                let got = loop {
                    let budget = MemoryBudget::of(bytes, 0);
                    let mut context = PipelineContext::with_budget(Arc::clone(&prep), budget, Some(GenomeBuild::Grch38));
                    context.split = Split::People;
                    match pool.install(|| run(&context)) {
                        Ok(got) => break got,
                        Err(error) => assert!(error.to_string().contains("memory budget"), "{error}"),
                    }
                    bytes += 64 << 10;
                };
                assert!(want.get_or_insert_with(|| got.clone()) == &got, "{name} on {threads} threads");
            }
        }
    }

    #[test]
    fn progress_monitor_stops_when_pipeline_fails_before_total() {
        let (finished_tx, finished_rx) = bounded(1);
        let count = Arc::new(AtomicU64::new(1));
        let observed_count = Arc::clone(&count);
        let worker = thread::spawn(move || {
            let result = thread::scope(|scope| {
                let (progress_lifetime, completion) = bounded(0);
                scope.spawn(move || {
                    update_pipeline_progress(count, ProgressBar::hidden(), 2, completion)
                });
                let failure = Err::<(), _>("producer failed");
                failure?;
                drop(progress_lifetime);
                Ok(())
            });
            finished_tx.send(result).expect("report completion");
        });
        assert_eq!(
            finished_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("progress thread must not hold the failed pipeline open"),
            Err("producer failed")
        );
        worker.join().expect("worker");
        assert_eq!(observed_count.load(Ordering::Relaxed), 1);
    }
}
