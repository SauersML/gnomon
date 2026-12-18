//! `gnomon all`: score, project and sex on one genotype input.
//!
//! Every phase is its own command, run on the original input, so each output is the
//! file that command writes, at the path it uses by default or under `--out PREFIX`.
//! Only a consumer DNA text file is converted first, once for all three. The phases that read
//! all of a VCF or BCF share one reading of it. An input a phase cannot read fails that phase,
//! as it fails the command, while the other phases still run and write their outputs. An option
//! that does nothing for the input stops the run before any phase.

use std::path::Path;
use std::thread::{self, ScopedJoinHandle};
use std::time::Instant;

use gnomon::calls::{Named, Share, named};
use gnomon::map::prefit;
use gnomon::map::projection_model::projection_file_path;
use gnomon::output::prefixed_path;
use gnomon::score::genotype_convert::is_consumer_text;
use gnomon::score_main::ScoreArgs;

use super::{AllArgs, CliResult, GenotypeArgs, ProjectArgs};

/// How one phase ended, and how many seconds it ran.
struct PhaseOutcome {
    name: &'static str,
    seconds: f64,
    result: Result<(), String>,
}

/// Runs a phase to completion and records how it ended. The error becomes text
/// here because a phase on its own thread must hand back something `Send`.
fn run_phase(name: &'static str, phase: impl FnOnce() -> CliResult) -> PhaseOutcome {
    let start = Instant::now();
    let result = phase().map_err(|err| err.to_string());
    PhaseOutcome {
        name,
        seconds: start.elapsed().as_secs_f64(),
        result,
    }
}

/// Runs the three phases, concurrently on a VCF or BCF and when [`phase_overlap`] allows it,
/// and in order otherwise. Each runs to completion even when another fails, and the run fails
/// naming every phase that failed.
pub(super) fn run(args: AllArgs) -> CliResult {
    let start = Instant::now();
    let consumer = is_consumer_text(&args.genotypes);
    let named = (!consumer).then(|| named(&args.genotypes)).transpose()?;
    args.inputs.refuse_unused(&args.genotypes, named.as_ref())?;
    // One pool, brought up before any phase, so that no phase configures it while
    // another is already using it.
    gnomon::parallel::init_global_thread_pool();

    // A consumer file is converted here, once, and the score phase finds the result
    // stored under the same key.
    let mut project_args = ProjectArgs {
        input: GenotypeArgs {
            genotypes: args.genotypes.clone(),
            out: args.out.clone(),
            build: args.build,
            // Of a VCF or BCF, only the score phase reads it.
            reference: args.inputs.reference.clone().filter(|_| consumer),
            set_failed_calls_missing: args.inputs.set_failed_calls_missing,
        },
        model: args.model.clone(),
        absent_is_reference: args.absent_is_reference,
        output_manifest: args.output_manifest.clone(),
    };
    project_args.convert_consumer_file(args.inputs.panel.as_deref(), args.inputs.inferred_sex)?;

    // A phase waits for the others where they can read the file together, so all of them run at once.
    let together = matches!(named, Some(Named::Variants(_)));
    let shares: [Option<Share>; 3] = if together { Share::among().map(Some) } else { Default::default() };
    let [for_score, for_project, for_sex] = shares;
    let score = || {
        run_phase("score", || {
            let score_args = ScoreArgs {
                score: args.score.clone(),
                genotypes: args.genotypes.clone(),
                out: args.out.clone(),
                build: args.build,
                inputs: args.inputs.clone(),
                emit_components: false,
                blocks: None,
                blocks_max: None,
                unmatched_report: None,
            };
            super::run_score(score_args, for_score)
        })
    };
    let project = || run_phase("project", || super::run_project(project_args.clone(), for_project));
    let sex = || run_phase("sex", || super::run_sex(project_args.input.clone(), for_sex));

    let overlap = if together { Ok(rayon::current_num_threads()) } else { phase_overlap(&args.genotypes, args.model.as_deref()) };
    let outcomes = match overlap {
        Ok(threads) => {
            eprintln!("[all] running score, project and sex concurrently on {threads} threads");
            thread::scope(|scope| {
                let project = scope.spawn(project);
                let sex = scope.spawn(sex);
                let score = score();
                [score, join_phase(project), join_phase(sex)]
            })
        }
        Err(reason) => {
            eprintln!("[all] running score, project and sex in order: {reason}");
            [score(), project(), sex()]
        }
    };

    let mut failures = Vec::new();
    for PhaseOutcome {
        name,
        seconds,
        result,
    } in &outcomes
    {
        match result {
            Ok(()) => eprintln!("[all] {name}: done in {seconds:.2}s"),
            Err(error) => {
                eprintln!("[all] {name}: FAILED after {seconds:.2}s: {error}");
                failures.push(format!("{name}: {error}"));
            }
        }
    }
    eprintln!("[all] total: {:.2}s", start.elapsed().as_secs_f64());

    if failures.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{} of 3 phases failed ({})",
        failures.len(),
        failures.join("; ")
    )
    .into())
}

/// Whether score, project and sex may run at the same time on a fileset: the number of
/// threads they would share, or why they run in order.
///
/// None of the three fills the pool by itself on small inputs (score file
/// preparation and model loading are mostly serial, sex inference accumulates
/// on one thread), so overlapping them saves their fixed costs. On a large
/// fileset projection uses every core and overlapping gains nothing, so the
/// question is memory. Measured on local PLINK filesets from 1 to 51,200
/// samples, a run in order peaked within 3% of the fileset plus the projection
/// model on disk, and overlapping peaked at 1.44 times that sum at most, so the
/// phases overlap only when available memory covers twice the sum. An input
/// without that measured bound (PGEN, DTC text, a remote fileset) or a model that is
/// not on disk yet runs in order.
fn phase_overlap(genotypes: &Path, model: Option<&str>) -> Result<usize, String> {
    let threads = rayon::current_num_threads();
    if threads < 2 {
        return Err("one thread".to_string());
    }
    let prefix = match genotypes.extension().and_then(|ext| ext.to_str()) {
        Some("bed" | "bim" | "fam") => genotypes.with_extension(""),
        _ => genotypes.to_path_buf(),
    };
    let genotype_bytes = std::fs::metadata(prefixed_path(&prefix, "bed"))
        .map_err(|_| format!("{} is not a local PLINK fileset", genotypes.display()))?
        .len();
    let model_path = match model {
        Some(path) if path.ends_with(".json") => projection_file_path(Path::new(path)),
        Some(name) => prefit::cached_model_path(name).map_err(|err| err.to_string())?,
        None => projection_file_path(&prefixed_path(&prefix, "hwe.json")),
    };
    let model_bytes = std::fs::metadata(&model_path)
        .map_err(|_| format!("{} is not on disk yet", model_path.display()))?
        .len();
    let needed = genotype_bytes.saturating_add(model_bytes).saturating_mul(2);
    let (_, available) = gnomon::memory::memory_bytes();
    if available < needed {
        return Err(format!(
            "{} available, {} needed to overlap them",
            gib(available),
            gib(needed)
        ));
    }
    Ok(threads)
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

/// Wait for a phase thread, re-raising its panic here so that a phase which
/// crashes fails `gnomon all` the same way it fails its own subcommand.
fn join_phase(handle: ScopedJoinHandle<'_, PhaseOutcome>) -> PhaseOutcome {
    handle
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
}
