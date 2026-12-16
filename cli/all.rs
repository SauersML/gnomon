//! `gnomon all`: score, project and sex on one genotype input.
//!
//! Every phase is its own command, run on the original input, so each output is the
//! file that command writes, at the path it uses by default or under `--out PREFIX`.
//! Only a consumer DNA text file is converted first, once for all three, because
//! `project` and `sex` read none. An input a phase cannot read fails that phase, as it
//! fails the command, while the other phases still run and write their outputs.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::thread::{self, ScopedJoinHandle};
use std::time::Instant;

use gnomon::adapt_plink2::GenomeBuild;
use gnomon::map::prefit;
use gnomon::output::prefixed_path;
use gnomon::score::genotype_convert::{InputFormat, detect_input_format, ensure_plink_format};
use gnomon::score_main::{ScoreArgs, score_cache_dir};

use super::{AllArgs, CliResult, ProjectArgs, SexArgs};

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

/// Runs the three phases, concurrently when [`phase_overlap`] allows it and in order
/// otherwise. Each runs to completion even when another fails, and the run fails
/// naming every phase that failed.
pub(super) fn run(args: AllArgs) -> CliResult {
    let start = Instant::now();
    // One pool, brought up before any phase, so that no phase configures it while
    // another is already using it.
    gnomon::parallel::init_global_thread_pool();

    // What project and sex are given. For a consumer file that is its conversion,
    // which the score phase then finds stored under the same key.
    let (mut genotypes, mut out) = (args.genotypes.clone(), args.out.clone());
    let (mut build, mut model) = (args.build, args.model.clone());
    if genotypes.is_file() && detect_input_format(&genotypes) == Some(InputFormat::Dtc) {
        let cache_root = args
            .out
            .as_deref()
            .and_then(|out| score_cache_dir(Some(out), &args.score));
        // Their results and the model keep the names they have for any other input.
        let beside = genotypes.with_extension("");
        genotypes = ensure_plink_format(
            &genotypes,
            args.inputs.reference.as_deref(),
            build,
            args.inputs.panel.as_deref(),
            args.inputs.inferred_sex,
            cache_root.as_deref(),
        )
        .map_err(|err| err as Box<dyn Error>)?;
        // A file whose build is not stated is converted to GRCh38.
        build.get_or_insert(GenomeBuild::Grch38);
        let beside_model = prefixed_path(&beside, "hwe.json");
        model.get_or_insert_with(|| beside_model.to_string_lossy().into_owned());
        out.get_or_insert(beside);
    }

    let score = || {
        run_phase("score", || {
            super::run_score(ScoreArgs {
                score: args.score.clone(),
                genotypes: args.genotypes.clone(),
                out: args.out.clone(),
                build: args.build,
                inputs: args.inputs.clone(),
                emit_components: false,
                blocks: None,
                blocks_max: None,
                unmatched_report: None,
            })
        })
    };
    let project = || {
        run_phase("project", || {
            super::run_project(ProjectArgs {
                genotypes: genotypes.clone(),
                out: out.clone(),
                build,
                model: model.clone(),
                output_manifest: args.output_manifest.clone(),
            })
        })
    };
    let sex = || {
        run_phase("sex", || {
            super::run_sex(SexArgs {
                genotypes: genotypes.clone(),
                out: out.clone(),
                build,
            })
        })
    };

    let outcomes = match phase_overlap(&args.genotypes, args.model.as_deref()) {
        Ok(threads) => {
            eprintln!("[all] running score, project and sex concurrently on {threads} threads");
            thread::scope(|scope| {
                let project = scope.spawn(&project);
                let sex = scope.spawn(&sex);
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

/// Whether score, project and sex may run at the same time: the number of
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
/// without that measured bound (VCF, BCF, PGEN, DTC text, a remote fileset) or a
/// model that is not on disk yet runs in order.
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
    let model_json = match model {
        Some(path) if path.ends_with(".json") => PathBuf::from(path),
        Some(name) => {
            let info =
                prefit::lookup_model(name).ok_or_else(|| format!("unknown model '{name}'"))?;
            prefit::cached_model_path(info).map_err(|err| err.to_string())?
        }
        None => prefixed_path(&prefix, "hwe.json"),
    };
    let model_bytes = std::fs::metadata(&model_json)
        .map_err(|_| format!("{} is not on disk yet", model_json.display()))?
        .len()
        + std::fs::metadata(model_json.with_extension("project.bin")).map_or(0, |meta| meta.len());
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
