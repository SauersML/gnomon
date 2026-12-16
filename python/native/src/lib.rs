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

use gnomon::adapt_plink2::GenomeBuild;
use gnomon::map::main as map_cli;
use gnomon::score_main;
use gnomon::terms::{Sex, infer_first_sample_sex, infer_sex_to_tsv, infer_sex_to_tsv_at};

/// The genome build a caller names, as the CLI's `--build` reads it.
fn parse_build(value: Option<&str>) -> PyResult<Option<GenomeBuild>> {
    value
        .map(GenomeBuild::parse)
        .transpose()
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Translate a caller-supplied sex string into the same `InferredSexArg` the
/// CLI's `--inferred-sex` flag accepts. `None` preserves the full-VCF scan.
fn parse_inferred_sex(value: Option<&str>) -> PyResult<Option<score_main::InferredSexArg>> {
    match value {
        None => Ok(None),
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "male" => Ok(Some(score_main::InferredSexArg::Male)),
            "female" => Ok(Some(score_main::InferredSexArg::Female)),
            "unknown" => Ok(Some(score_main::InferredSexArg::Unknown)),
            other => Err(PyValueError::new_err(format!(
                "inferred_sex must be one of 'male', 'female', 'unknown' (got '{other}')"
            ))),
        },
    }
}

/// Compute raw polygenic scores in-process.
///
/// Mirrors `gnomon score <SCORE_PATH> <GENOTYPE_PATH> [flags]`. Returns the
/// resolved `input_path` the scoring engine wrote its outputs alongside, as a
/// string, so callers can locate the produced `.sscore` files.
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
) -> PyResult<String> {
    let input_path_buf = PathBuf::from(&input_path);
    let inferred = parse_inferred_sex(inferred_sex.as_deref())?;
    let score_buf = PathBuf::from(score);
    let keep_buf = keep.map(PathBuf::from);
    let reference_buf = reference.map(PathBuf::from);
    let panel_buf = panel.map(PathBuf::from);

    // Heavy work: release the GIL so other Python threads can run.
    py.detach(|| {
        score_main::run_gnomon_with_args(
            input_path_buf,
            score_buf,
            keep_buf,
            reference_buf,
            build,
            panel_buf,
            inferred,
            emit_components,
            None,
            None,
            None,
            None,
        )
    })
    .map_err(|err| PyRuntimeError::new_err(format!("gnomon score failed: {err}")))?;

    Ok(input_path)
}

/// Project samples onto a built-in (or default) HWE-PCA model in-process.
///
/// Mirrors `gnomon project <GENOTYPE_PATH> [--model NAME] [--output-manifest
/// PATH]`. Returns the `output_manifest` path when one was requested, otherwise
/// the `genotype_path` the projection outputs were written next to.
#[pyfunction]
#[pyo3(signature = (genotype_path, build = None, model = None, output_manifest = None))]
fn project(
    py: Python<'_>,
    genotype_path: String,
    build: Option<String>,
    model: Option<String>,
    output_manifest: Option<String>,
) -> PyResult<String> {
    let genotype_buf = PathBuf::from(&genotype_path);
    let genome_build = parse_build(build.as_deref())?;
    let manifest_buf = output_manifest.clone().map(PathBuf::from);

    py.detach(|| {
        map_cli::run(map_cli::MapCommand::Project {
            genotype_path: genotype_buf,
            genome_build,
            model,
            output_manifest: manifest_buf,
        })
    })
    .map_err(|err| PyRuntimeError::new_err(format!("gnomon project failed: {err}")))?;

    Ok(output_manifest.unwrap_or(genotype_path))
}

/// Infer every sample's sex in-process, writing the sex table.
///
/// Mirrors `gnomon sex <GENOTYPE_PATH> [--build 37|38] [--out PREFIX]`. Returns
/// the path of the table: `<out>.sex.tsv`, or a file beside the genotypes when
/// `out` is not given.
#[pyfunction]
#[pyo3(signature = (genotype_path, build = None, out = None))]
fn sex(
    py: Python<'_>,
    genotype_path: String,
    build: Option<String>,
    out: Option<String>,
) -> PyResult<String> {
    let genome_build = parse_build(build.as_deref())?;
    let genotype_buf = PathBuf::from(genotype_path);
    let table = py
        .detach(|| match out {
            Some(prefix) => infer_sex_to_tsv_at(
                &genotype_buf,
                genome_build,
                &PathBuf::from(format!("{prefix}.sex.tsv")),
            ),
            None => infer_sex_to_tsv(&genotype_buf, genome_build),
        })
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
        .detach(|| infer_first_sample_sex(&genotype_buf, genome_build))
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
    py.detach(|| map_cli::model_variant_keys_json(&model))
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
