//! `gnomon project`: reads a dataset's calls at a model's variants, places everyone
//! on the model's axes, and writes the coordinates with their precision.

use super::main::{MapDriverError, refused};
use super::model_calls::ModelCalls;
use super::output::{ProjectionOutputPaths, default_output_path, save_json, write_matrix};
use super::prefit;
use super::project::{PEOPLE, Projector};
use super::projection_model::{ProjectionModel, triangle};
use crate::assembly::GenomeBuild;
use crate::calls::{Share, open_to_project};
use crate::memory::memory_bytes;
use crate::output::{ensure_output_writable, write_atomically};
use faer::Mat;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What `gnomon project` is asked to do.
#[derive(Clone, Debug, Default)]
pub struct ProjectRequest {
    pub genotype_path: PathBuf,
    pub genome_build: Option<GenomeBuild>,
    /// The name of a built-in model or the path of a `.json` one, instead of the
    /// `hwe.json` beside the genotypes.
    pub model: Option<String>,
    /// Where the scores go, instead of beside the genotypes.
    pub scores_path: Option<PathBuf>,
    pub output_manifest: Option<PathBuf>,
    /// Take everyone to have two copies of the reference allele at model variants
    /// that the dataset does not list.
    pub absent_is_reference: bool,
    /// Take the calls of records that failed a filter for missing.
    pub set_failed_calls_missing: bool,
    /// A share in one reading of a VCF or BCF, for a run beside others that read it.
    pub share: Option<Share>,
}

fn load_model(genotypes: &Path, name: Option<&str>) -> Result<ProjectionModel, MapDriverError> {
    let model = match name {
        Some(path) if path.ends_with(".json") => ProjectionModel::load(Path::new(path))?,
        Some(name) => prefit::load_model(name)?,
        None => ProjectionModel::load(&default_output_path(genotypes, "hwe.json"))?,
    };
    if !model.has_variant_keys() {
        return Err(refused(
            "the model does not record which variants it was fitted on, so they cannot be found in the genotypes; fit it again",
        ));
    }
    Ok(model)
}

/// Projects everyone in a dataset, and returns the files written.
pub fn run_project(request: &ProjectRequest) -> Result<ProjectionOutputPaths, MapDriverError> {
    crate::text::forget_remote_text();
    eprintln!("=== Sample projection into PCA space ===");
    crate::parallel::init_global_thread_pool();
    let genotypes = &request.genotype_path;
    let mut source = open_to_project(genotypes, request.set_failed_calls_missing).map_err(refused)?;
    if let Some(share) = &request.share {
        source.share_reading(share.clone());
    }
    let people = source.samples().len();
    if people == 0 {
        return Err(refused("the genotypes hold no samples"));
    }
    // Refuse before projecting when the results could not be saved, typically at a
    // default location beside read-only inputs.
    let scores_path = request
        .scores_path
        .clone()
        .unwrap_or_else(|| default_output_path(genotypes, "projection_scores.bin"));
    ensure_output_writable(&scores_path)?;
    if let Some(manifest) = &request.output_manifest {
        ensure_output_writable(manifest)?;
    }
    eprintln!("Genotypes: {people} samples in {}", genotypes.display());

    let start = Instant::now();
    let model = load_model(genotypes, request.model.as_deref())?;
    eprintln!(
        "Model: {} components, {} variants, {}",
        model.components(),
        model.n_variants(),
        model.genome_build().unwrap_or("genome build not recorded")
    );
    eprintln!("Model load time: {:.3}s", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let k = model.components();
    let mut calls = ModelCalls::new(&model, source, request.genome_build);
    let mut scores = Mat::<f64>::zeros(people, k);
    let (mut used, mut noise) = (Vec::with_capacity(people), Vec::with_capacity(people));
    let mut absent = None;
    for group in groups(people, k) {
        let mut projector = Projector::new(&model, group.clone());
        let overlap = calls.feed(&mut projector).map_err(refused)?;
        // Every group finds the same variants.
        if absent.is_none() {
            absent = Some(overlap.settle(request.absent_is_reference).map_err(refused)?);
        }
        let projection = projector
            .finish(absent.as_deref().unwrap_or_default())
            .map_err(refused)?;
        for (row, person) in group.zip(projection.scores.chunks_exact(k)) {
            for (axis, &score) in person.iter().enumerate() {
                scores[(row, axis)] = score;
            }
        }
        used.extend(projection.used);
        noise.extend(projection.noise);
    }
    eprintln!(
        "Projection compute time: {:.3}s",
        start.elapsed().as_secs_f64()
    );
    if let Some(filters) = calls.source.failed_filters() {
        filters.report("projected", request.set_failed_calls_missing);
    }

    let ids: Vec<&str> = calls.source.samples().iter().map(|person| &*person.iid).collect();
    let scores_metadata = write_matrix(&scores_path, "scores", scores.as_ref(), &ids)?;
    let quality = scores_path.with_extension("quality.tsv");
    write_atomically(&quality, |out| {
        writeln!(out, "IID\tvariants_used\tmodel_variants\tnoise_factor")?;
        for ((id, used), noise) in ids.iter().zip(&used).zip(&noise) {
            writeln!(out, "{id}\t{used}\t{}\t{noise:.4}", model.n_variants())?;
        }
        Ok(())
    })?;
    report_noise(noise);
    let outputs = ProjectionOutputPaths {
        scores: scores_path,
        scores_metadata,
        quality,
    };
    eprintln!("Scores: {}", outputs.scores.display());
    eprintln!("Scores metadata: {}", outputs.scores_metadata.display());
    eprintln!(
        "Calls and noise of each person: {}",
        outputs.quality.display()
    );
    if let Some(manifest) = &request.output_manifest {
        save_json(manifest, &outputs)?;
        eprintln!("Output manifest: {}", manifest.display());
    }
    Ok(outputs)
}

fn report_noise(mut noise: Vec<f64>) {
    let people = noise.len();
    noise.sort_unstable_by(f64::total_cmp);
    eprintln!(
        "Noise in the coordinate where it grows most, against a person with every model variant: {:.2} times at the median, {:.2} at most",
        noise[people / 2],
        noise[people - 1]
    );
    let undetermined = noise.iter().filter(|noise| noise.is_infinite()).count();
    if undetermined > 0 {
        eprintln!(
            "> WARNING: {undetermined} of {people} people have too few calls at the model's variants to place them; their coordinates are NaN."
        );
    }
}

/// People to project at a time: everyone, unless what their missing calls may need
/// exceeds a quarter of the free memory.
fn groups(people: usize, k: usize) -> impl Iterator<Item = Range<usize>> {
    let (_, available) = memory_bytes();
    let most = available as usize / 4 / (8 * triangle(k));
    let size = (most / PEOPLE).max(1) * PEOPLE;
    (0..people)
        .step_by(size)
        .map(move |start| start..(start + size).min(people))
}

/// The variants of a built-in model as a JSON document: its name, genome build and
/// variant count, and each variant's chromosome, position and alleles.
pub fn model_variant_keys_json(name: &str) -> Result<String, MapDriverError> {
    let model = prefit::load_model(name)?;
    let keys = model.variant_keys();
    Ok(serde_json::to_string(&serde_json::json!({
        "model": name,
        "genome_build": model.genome_build(),
        "n_variants": keys.len(),
        "variant_keys": keys,
    }))?)
}

#[cfg(test)]
mod tests;
