//! Scores a prepared plan: what memory it may take, its genotype files, the engine's pass over
//! them, and then the sites whose doses read several rows.

use crate::adapt_plink2::GenomeBuild;
use crate::pipeline_error::PipelineError;
use crate::score::complex::{ComplexVariantResolver, resolve_complex_variants};
use crate::score::engine::{self, Input, Settings};
pub use crate::score::engine::{Dispatch, Split};
use crate::score::io::{self, BedSource};
use crate::score::types::{BimRowIndex, PipelineKind, PreparationResult};
use ahash::AHashMap;
use crossbeam_channel::{Receiver, RecvTimeoutError, bounded};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use memmap2::{Mmap, MmapOptions};
use std::fs::{self, File};
use std::io::{BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SPOOL_BUFFER_SIZE: usize = 8 * 1024 * 1024;
const DEFAULT_RAM_FRACTION_NUMERATOR: u64 = 7;
const DEFAULT_RAM_FRACTION_DENOMINATOR: u64 = 10;

// ------------------------------------------------------------------------------ memory budget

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
    let (_, bytes) = engine::plan_shape(prep_result, memory_budget, Split::Decide, Input::UNOPENED)?;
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

// -------------------------------------------------------------------------------------- runs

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
    mut sources: Vec<BedSource>,
) -> Result<(Vec<i64>, Vec<u32>), PipelineError> {
    let prep = &context.prep_result;
    // The complex pass reads local files where they are. Any other source gives its rows once, in
    // order, so the rows that pass needs are set aside as the engine reads them.
    let complex = !prep.complex_rules.is_empty();
    let spools = complex && !Input::of(&sources).any_order;
    let spool = if spools { Some(Spool::create(prep)?) } else { None };
    let spool_path = spool.as_ref().map(|spool| spool.path.clone());

    let wanted = engine::wanted_rows(prep, spools);
    let total = wanted.len() as u64;
    let scored = Arc::new(AtomicU64::new(0));
    let bar = create_progress_bar(total, "Computing scores...");
    let passed = thread::scope(|scope| {
        let (progress_lifetime, completion) = bounded(0);
        let (count, shown) = (Arc::clone(&scored), bar.clone());
        scope.spawn(move || update_pipeline_progress(count, shown, total, completion));
        let settings = Settings {
            budget: context.memory_budget,
            dispatch: context.dispatch,
            split: context.split,
            scored: &scored,
        };
        let passed = engine::run(prep, &sources, wanted, spool, &settings);
        drop(progress_lifetime);
        passed
    });
    let (mut cells, mut counts, spool) = match passed {
        Ok(passed) => passed,
        Err(error) => {
            if let Some(path) = spool_path
                && let Err(e) = fs::remove_file(&path)
            {
                eprintln!("> Warning: Failed to delete complex spool {}: {e}", path.display());
            }
            return Err(error);
        }
    };
    bar.finish_with_message("Computation complete.");

    if let Some(spool) = spool {
        spool.resolve(prep, &mut cells, &mut counts)?;
    } else if complex {
        let resolver = match &prep.pipeline_kind {
            PipelineKind::SingleFile(_) => ComplexVariantResolver::from_single_source(sources.swap_remove(0)),
            PipelineKind::MultiFile(boundaries) => {
                ComplexVariantResolver::from_multi_sources(sources, boundaries.clone())?
            }
        };
        resolve_complex_variants(&resolver, prep, &mut cells, &mut counts)?;
    }
    Ok((cells, counts))
}

// ---------------------------------------------------------------------------------- progress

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

// ------------------------------------------------------------------------------------- spool

/// The rows the complex pass reads, set aside on local disk while the engine reads them from a
/// source that gives each row once. A row keeps only the bytes that hold scored people.
pub(crate) struct Spool<'a> {
    prep: &'a PreparationResult,
    path: PathBuf,
    writer: BufWriter<File>,
    offsets: AHashMap<BimRowIndex, u64>,
    row: Vec<u8>,
}

impl<'a> Spool<'a> {
    fn create(prep: &'a PreparationResult) -> Result<Self, PipelineError> {
        let genotypes = match &prep.pipeline_kind {
            PipelineKind::SingleFile(path) => path,
            PipelineKind::MultiFile(boundaries) => &boundaries[0].bed_path,
        };
        let (directory, stem) = derive_spool_destination(genotypes);
        fs::create_dir_all(&directory).map_err(|e| {
            PipelineError::Io(format!("Failed to create spool directory {}: {e}", directory.display()))
        })?;
        let path = directory.join(unique_spool_filename(&stem));
        let file = File::create(&path)
            .map_err(|e| PipelineError::Io(format!("Failed to create spool file {}: {e}", path.display())))?;
        let rows = prep.required_is_complex().iter().filter(|&&flag| flag != 0).count();
        eprintln!(
            "> Spooling complex genotypes locally: {rows} variants, {} to {}",
            format_bytes(rows.saturating_mul(prep.spool_bytes_per_variant() as usize)),
            path.display()
        );
        Ok(Self {
            prep,
            path,
            writer: BufWriter::with_capacity(SPOOL_BUFFER_SIZE, file),
            offsets: AHashMap::with_capacity(rows),
            row: Vec::new(),
        })
    }

    /// Sets aside required row `row`, given its stored bytes from byte `start` on.
    pub(crate) fn write(&mut self, row: u32, stored: &[u8], start: usize) -> Result<(), PipelineError> {
        self.row.clear();
        self.row.extend(self.prep.spool_compact_byte_index().iter().map(|&byte| stored[byte as usize - start]));
        let offset = self.offsets.len() as u64 * self.row.len() as u64;
        self.offsets.insert(self.prep.required_bim_indices[row as usize], offset);
        self.writer
            .write_all(&self.row)
            .map_err(|e| PipelineError::Io(format!("Failed to write complex spool: {e}")))
    }

    /// Runs the complex pass over the rows set aside, and removes them.
    fn resolve(
        self,
        prep: &Arc<PreparationResult>,
        cells: &mut [i64],
        counts: &mut [u32],
    ) -> Result<(), PipelineError> {
        let Self { path, mut writer, offsets, .. } = self;
        let flushed =
            writer.flush().map_err(|e| PipelineError::Io(format!("Failed to flush complex variant spool: {e}")));
        // Closed as well as unmapped before it is unlinked, for the reason `with_spool` gives.
        drop(writer);
        let width = prep.spool_bytes_per_variant();
        with_spool(
            &path,
            width,
            |mmap| {
                flushed?;
                let resolver = ComplexVariantResolver::from_spool(
                    Arc::new(mmap),
                    offsets,
                    width,
                    Arc::new(prep.spool_dense_map().to_vec()),
                );
                resolve_complex_variants(&resolver, prep, cells, counts)
            },
            |path| fs::remove_file(path),
        )
    }
}

/// Maps the complex-variant spool at `path` read-only (one zero byte when no spooled row has
/// bytes), hands the mapping to `resolve`, and removes the spool with `remove` once `resolve` has
/// returned, whether or not it succeeded. `resolve` owns the mapping, so the mapping has ended when
/// the spool is unlinked: on NFS a file unlinked while it is still mapped is silly-renamed to a
/// `.nfsXXXX` file, which stayed in the output directory until the mapping ended, or for good if
/// the process died first (#2395).
fn with_spool<T>(
    path: &Path,
    spool_bytes_per_variant: u64,
    resolve: impl FnOnce(Mmap) -> Result<T, PipelineError>,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<T, PipelineError> {
    let resolved = map_spool(path, spool_bytes_per_variant).and_then(resolve);
    let removed = remove(path);
    let value = resolved?;
    if let Err(e) = removed {
        eprintln!(
            "> Warning: Failed to delete complex spool {}: {}",
            path.display(),
            e
        );
    }
    Ok(value)
}

fn map_spool(path: &Path, spool_bytes_per_variant: u64) -> Result<Mmap, PipelineError> {
    if spool_bytes_per_variant == 0 {
        let mut anon = MmapOptions::new().len(1).map_anon().map_err(|e| {
            PipelineError::Io(format!(
                "Failed to allocate anonymous mapping for empty complex spool: {e}"
            ))
        })?;
        anon.copy_from_slice(&[0u8]);
        return anon.make_read_only().map_err(|e| {
            PipelineError::Io(format!(
                "Failed to convert anonymous mapping to read-only: {e}"
            ))
        });
    }
    let spool_file = File::open(path).map_err(|e| {
        PipelineError::Io(format!(
            "Failed to open complex variant spool {}: {e}",
            path.display()
        ))
    })?;
    unsafe { Mmap::map(&spool_file) }.map_err(|e| {
        PipelineError::Io(format!(
            "Failed to memory-map complex variant spool {}: {e}",
            path.display()
        ))
    })
}

fn derive_spool_destination(base_path: &Path) -> (PathBuf, String) {
    let stem = base_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "gnomon_results".to_string());
    if io::is_remote(base_path) {
        (Path::new(".").to_path_buf(), stem)
    } else {
        let dir = match base_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => Path::new(".").to_path_buf(),
        };
        (dir, stem)
    }
}

fn unique_spool_filename(stem: &str) -> String {
    let pid = process::id();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_secs(0));
    let timestamp = now.as_nanos();
    let random_component: u32 = rand::random();
    format!(
        "{}.{}.{}.{}.complex_spool.bin",
        stem, pid, timestamp, random_component
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spool is unlinked once no mapping of it is left, whether its rows resolved or not, and
    /// it is unlinked either way (#2395).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_spool_is_unmapped_before_it_is_unlinked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cohort.1.2.3.complex_spool.bin");
        for fails in [false, true] {
            std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();
            let shown = std::fs::canonicalize(&path).unwrap();
            let mapped = || std::fs::read_to_string("/proc/self/maps").unwrap().contains(shown.to_str().unwrap());
            let result = with_spool(
                &path,
                4,
                |mmap| {
                    assert_eq!(&mmap[..], [1, 2, 3, 4]);
                    assert!(mapped(), "the resolver reads the spool through its mapping");
                    if fails { Err(PipelineError::Compute("resolution failed".into())) } else { Ok(()) }
                },
                |spool| {
                    assert!(!mapped(), "the spool is still mapped when it is unlinked");
                    std::fs::remove_file(spool)
                },
            );
            assert_eq!(result.is_ok(), !fails);
            assert!(!path.exists());
        }
    }

    fn memory_test_prep(people: usize, scores: usize) -> PreparationResult {
        let names: Vec<String> = (0..scores).map(|i| format!("S{i}")).collect();
        PreparationResult::new(
            crate::score::cells::ExactPlan::new(Vec::new(), &[], &[], &[0], &[], &names)
                .expect("empty plan"),
            vec![],
            vec![0],
            vec![],
            vec![],
            names,
            vec![0; scores],
            crate::score::types::PersonSubset::All,
            vec![],
            people,
            people,
            0,
            0,
            people.div_ceil(4) as u64,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            0,
            PipelineKind::SingleFile(PathBuf::from("memory-test")),
        )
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
                for (out, fam) in prep.output_idx_to_fam_idx.iter().enumerate() {
                    let mut expected = 0.0;
                    let mut expected_missing = 0;
                    for (row, weight) in [0.25, 0.5].into_iter().enumerate() {
                        let packed = calls[row][fam.0 as usize];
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
                    match (calls[2][fam.0 as usize], calls[3][fam.0 as usize]) {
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

    /// A `.bed` whose rows may each be read once and in order, as a remote or decoded one gives them.
    struct Once {
        bytes: Vec<u8>,
        reached: std::sync::Mutex<u64>,
    }

    impl io::ByteRangeSource for Once {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
            let mut reached = self.reached.lock().unwrap();
            if offset < *reached {
                return Err(PipelineError::Io(format!("byte {offset} was read already")));
            }
            *reached = offset + dst.len() as u64;
            dst.copy_from_slice(&self.bytes[offset as usize..][..dst.len()]);
            Ok(())
        }
    }

    /// Sources that give each row once score as local files do, complex sites included, through a
    /// spool that is gone afterwards, also when the genotypes turn out too short.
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
        let spools = || {
            fs::read_dir(dir.path())
                .unwrap()
                .filter(|entry| entry.as_ref().unwrap().file_name().to_string_lossy().contains("complex_spool"))
                .count()
        };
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
            let once = |bytes: &[u8]| {
                let source = Once { bytes: bytes.to_vec(), reached: std::sync::Mutex::new(0) };
                vec![BedSource::from_byte_source(Arc::new(source))]
            };
            let want = run(&PipelineContext::new(Arc::clone(&prep))).unwrap();
            for split in [Split::Decide, Split::Rows, Split::People] {
                let mut context = PipelineContext::new(Arc::clone(&prep));
                context.split = split;
                assert!(run_on(&context, once(&bed)).unwrap() == want, "{split:?}");
                let short = run_on(&context, once(&bed[..bed.len() - 1])).unwrap_err().to_string();
                assert!(short.contains("read past the end"), "{short}");
                assert_eq!(spools(), 0, "{split:?}");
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

    #[test]
    fn derive_spool_destination_remote_paths_default_to_current_dir() {
        let (dir, stem) = derive_spool_destination(Path::new("gs://bucket/data/sample.bed"));
        assert_eq!(dir, Path::new("."));
        assert_eq!(stem, "sample");

        let (dir_http, stem_http) =
            derive_spool_destination(Path::new("https://example.com/study/run"));
        assert_eq!(dir_http, Path::new("."));
        assert_eq!(stem_http, "run");
    }

    #[test]
    fn derive_spool_destination_local_paths_use_parent_directory() {
        let path = Path::new("/tmp/project/cohort1.bed");
        let (dir, stem) = derive_spool_destination(path);
        assert_eq!(dir, Path::new("/tmp/project"));
        assert_eq!(stem, "cohort1");
    }
}
