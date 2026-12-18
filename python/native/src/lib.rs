//! In-process Python bindings for the gnomon core.
//!
//! This module exposes the same entry points the `gnomon` CLI dispatches to
//! (`score`, `project`, `sex`, `model`) as a native `#[pymodule]`, plus one
//! standalone helper (`infer_sex`) that returns a call without writing and
//! re-parsing a TSV. PyO3
//! loads the compiled `cdylib` directly into the host Python process, so
//! `import gnomon` runs the Rust engine in-process: there is no subprocess to
//! the `gnomon` binary and no `install.sh` step.
//!
//! Every function here is a thin adapter over an existing `pub` function in the
//! gnomon library (`gnomon::score_main`, `gnomon::map`, `gnomon::terms`); no
//! pipeline logic is reimplemented, and the Python arguments map onto exactly
//! the parameters the matching CLI subcommand passes. Heavy work runs with the
//! GIL released (`py.detach`) so other Python threads keep running, and Rust
//! errors surface as Python exceptions.


use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use gnomon::assembly::GenomeBuild;
use gnomon::map::ProjectRequest;
use gnomon::map::main as map_cli;
use gnomon::output::{parse_out_prefix, prefixed_path};
use gnomon::score_main::{self, ScoreArgs, ScoreInputs};
use gnomon::terms::{Sex, infer_first_sample_sex, infer_sex_to_tsv};

/// The genome build a caller names, as the CLI's `--build` reads it.
fn parse_build(value: Option<&str>) -> PyResult<Option<GenomeBuild>> {
    value
        .map(GenomeBuild::parse)
        .transpose()
        .map_err(PyValueError::new_err)
}

/// The output prefix a caller names, as the CLI's `--out` reads it.
fn parse_out(value: Option<&str>) -> PyResult<Option<PathBuf>> {
    value
        .map(parse_out_prefix)
        .transpose()
        .map_err(PyValueError::new_err)
}

/// The sex a caller names, as the CLI's `--inferred-sex` reads it.
fn parse_sex(value: &str) -> PyResult<Sex> {
    [Sex::Male, Sex::Female, Sex::Unknown]
        .into_iter()
        .find(|sex| sex.label() == value)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "inferred_sex must be 'male', 'female' or 'unknown', not '{value}'"
            ))
        })
}

/// Compute raw polygenic scores in-process.
///
/// Mirrors `gnomon score <SCORES> <GENOTYPES> [flags]`. The scores go to
/// `<out>.sscore`, or beside the genotypes when `out` is not given. Returns the
/// path of that file.
#[pyfunction]
#[pyo3(signature = (
    score,
    input_path,
    keep = None,
    reference = None,
    build = None,
    panel = None,
    inferred_sex = None,
    emit_components = false,
    out = None,
    set_failed_calls_missing = false,
    leave_out_joint_rows = false,
))]
fn score(
    py: Python<'_>,
    score: String,
    input_path: String,
    keep: Option<String>,
    reference: Option<String>,
    build: Option<String>,
    panel: Option<String>,
    inferred_sex: Option<String>,
    emit_components: bool,
    out: Option<String>,
    set_failed_calls_missing: bool,
    leave_out_joint_rows: bool,
) -> PyResult<String> {
    let args = ScoreArgs {
        score: PathBuf::from(score),
        genotypes: PathBuf::from(input_path),
        out: parse_out(out.as_deref())?,
        build: parse_build(build.as_deref())?,
        inputs: ScoreInputs {
            keep: keep.map(PathBuf::from),
            reference: reference.map(PathBuf::from),
            panel: panel.map(PathBuf::from),
            inferred_sex: inferred_sex.as_deref().map(parse_sex).transpose()?,
            set_failed_calls_missing,
            leave_out_joint_rows,
        },
        emit_components,
        blocks: None,
        blocks_max: None,
        unmatched_report: None,
    };

    // Heavy work: release the GIL so other Python threads can run.
    let scores = py
        .detach(|| score_main::run(args, None))
        .map_err(|err| PyRuntimeError::new_err(format!("gnomon score failed: {err}")))?;

    Ok(scores.display().to_string())
}

/// Project samples onto a built-in (or default) HWE-PCA model in-process.
///
/// Mirrors `gnomon project <GENOTYPES> [flags]`. The coordinates go to
/// `<out>.projection_scores.bin`, or beside the genotypes when `out` is not given.
/// Returns the path of that file.
#[pyfunction]
#[pyo3(signature = (genotype_path, build = None, model = None, output_manifest = None, out = None, absent_is_reference = false, set_failed_calls_missing = false))]
fn project(
    py: Python<'_>,
    genotype_path: String,
    build: Option<String>,
    model: Option<String>,
    output_manifest: Option<String>,
    out: Option<String>,
    absent_is_reference: bool,
    set_failed_calls_missing: bool,
) -> PyResult<String> {
    let prefix = parse_out(out.as_deref())?;
    let command = map_cli::MapCommand::Project(ProjectRequest {
        genotype_path: PathBuf::from(genotype_path),
        genome_build: parse_build(build.as_deref())?,
        model,
        scores_path: prefix.map(|prefix| prefixed_path(&prefix, "projection_scores.bin")),
        output_manifest: output_manifest.map(PathBuf::from),
        absent_is_reference,
        set_failed_calls_missing,
        share: None,
    });
    let scores = py
        .detach(|| map_cli::run(command))
        .map_err(|err| PyRuntimeError::new_err(format!("gnomon project failed: {err}")))?;

    Ok(scores.display().to_string())
}

/// Infer every sample's sex in-process, writing the sex table.
///
/// Mirrors `gnomon sex <GENOTYPE_PATH> [flags]`. Returns the path of the table:
/// `<out>.sex.tsv`, or a file beside the genotypes when `out` is not given.
#[pyfunction]
#[pyo3(signature = (genotype_path, build = None, out = None, set_failed_calls_missing = false))]
fn sex(
    py: Python<'_>,
    genotype_path: String,
    build: Option<String>,
    out: Option<String>,
    set_failed_calls_missing: bool,
) -> PyResult<String> {
    let genome_build = parse_build(build.as_deref())?;
    let output = parse_out(out.as_deref())?.map(|prefix| prefixed_path(&prefix, "sex.tsv"));
    let genotype_buf = PathBuf::from(genotype_path);
    let table = py
        .detach(|| infer_sex_to_tsv(&genotype_buf, genome_build, set_failed_calls_missing, output.as_deref(), None))
        .map_err(|err| PyRuntimeError::new_err(format!("gnomon sex failed: {err}")))?;

    Ok(table.display().to_string())
}

/// Infer the first sample's sex in-process, writing nothing.
///
/// Returns `"male"`, `"female"`, `"unknown"` when the genotypes cannot tell, or
/// `None` when the dataset has no samples.
#[pyfunction]
#[pyo3(signature = (genotype_path, build = None))]
fn infer_sex(
    py: Python<'_>,
    genotype_path: String,
    build: Option<String>,
) -> PyResult<Option<&'static str>> {
    let genome_build = parse_build(build.as_deref())?;
    let genotype_buf = PathBuf::from(genotype_path);
    let call = py
        .detach(|| infer_first_sample_sex(&genotype_buf, genome_build, false))
        .map_err(|err| PyRuntimeError::new_err(format!("gnomon infer_sex failed: {err}")))?;

    Ok(call.map(Sex::label))
}

/// Return a built-in projection model's variant keys as a JSON string.
///
/// Mirrors `gnomon model-keys <MODEL_NAME>` (the CLI's `ModelKeys` subcommand),
/// downloading the model on demand. Returns the JSON document as a `str`.
#[pyfunction]
#[pyo3(signature = (model))]
fn model(py: Python<'_>, model: String) -> PyResult<String> {
    py.detach(|| gnomon::map::project_command::model_variant_keys_json(&model))
        .map_err(|err| PyRuntimeError::new_err(format!("gnomon model-keys failed: {err}")))
}

/// The `_gnomon` extension module.
///
/// Every adapter above is a thin call into the gnomon library; this crate
/// owns only the `cdylib` entry point.
#[pymodule]
#[pyo3(name = "_gnomon")]
fn gnomon_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__doc__", "Native in-process gnomon core (PyO3).")?;
    module.add_function(wrap_pyfunction!(score, module)?)?;
    module.add_function(wrap_pyfunction!(project, module)?)?;
    module.add_function(wrap_pyfunction!(sex, module)?)?;
    module.add_function(wrap_pyfunction!(infer_sex, module)?)?;
    module.add_function(wrap_pyfunction!(model, module)?)?;
    Ok(())
}
