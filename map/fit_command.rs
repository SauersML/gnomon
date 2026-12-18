//! `gnomon fit`: chooses the people and the variants of a dataset, fits principal
//! components to their genotypes, and writes the model with everyone's coordinates.

use super::fileset::FilesetDataset;
use super::fit::FitOptions;
use super::fit::budget::genotype_store_budget_bytes;
use super::fit::ld::LdWindow;
use super::genotypes::{DEFAULT_BLOCK_WIDTH, NO_VARIANTS, NOT_IN_PACKED_CALLS, VariantBlockSource};
use super::io::GenotypeDataset;
use super::main::{MapDriverError, refused};
use super::model::{HwePcaError, HwePcaModel, VariantStatistics};
use super::output::{
    save_fit_scores_at, save_fit_summary_at, save_hwe_model_at, save_sample_manifest_at,
};
use super::progress::{Progress, Stage};
use super::store::GenotypeStore;
use super::variant_filter::{Filters, VariantFilter, VariantListError, sum_and_count};
use super::vcf::{VariantStream, VcfLikeDataset};
use crate::assembly::{GenomeBuild, Known, Reach, find_build};
use crate::calls::Chrom;
use crate::keep::kept_people;
use crate::output::{ensure_output_writable, prefixed_path};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// What `gnomon fit` is asked to do.
#[derive(Clone, Debug, Default)]
pub struct FitRequest {
    pub genotype_path: PathBuf,
    pub genome_build: Option<GenomeBuild>,
    /// What the names of the written files start with, instead of a place beside the
    /// genotypes.
    pub output_prefix: Option<PathBuf>,
    /// A file of the variants to fit on, instead of all.
    pub variant_list: Option<PathBuf>,
    /// Fit on the variants outside chromosomes 1 to 22 as well.
    pub all_chromosomes: bool,
    /// A file of the people to fit on, by individual ID, instead of everyone: for a PCA
    /// within one ancestry, for instance.
    pub keep: Option<PathBuf>,
    /// Fit on this many of the chosen variants at most, evenly spaced.
    pub markers: Option<usize>,
    pub components: usize,
    /// Accept the solver's best available estimate when some component is not computed
    /// at the pass limit. The model still records that.
    pub allow_unconverged: bool,
    /// The most passes of the eigensolver over the genotypes, instead of its own limit.
    pub max_passes: Option<usize>,
    /// The least minor allele frequency of a variant.
    pub maf: Option<f64>,
    /// The largest share of a variant's calls that may be missing, as PLINK's `--geno`.
    pub geno: Option<f64>,
    /// The largest share of a person's calls that may be missing, as PLINK's `--mind`.
    pub mind: Option<f64>,
    /// Weight the variants by their linkage disequilibrium in such windows.
    pub ld: Option<LdWindow>,
}

/// Fits a model to a dataset, and returns the path it is written to.
pub fn run_fit(request: &FitRequest) -> Result<PathBuf, MapDriverError> {
    crate::text::forget_remote_text();
    for (flag, value, most) in [
        ("--maf", request.maf, 0.5),
        ("--geno", request.geno, 1.0),
        ("--mind", request.mind, 1.0),
    ] {
        if value.is_some_and(|value| !(0.0..=most).contains(&value)) {
            return Err(refused(format!(
                "{flag} must be a finite value between 0 and {most}"
            )));
        }
    }
    if request.markers == Some(0) {
        return Err(refused("--markers must retain at least one variant"));
    }
    eprintln!("=== HWE PCA model fitting ===");
    let dataset = GenotypeDataset::open(&request.genotype_path)?;
    // Refuse before any pass over the genotypes when the model could not be saved,
    // typically a default location beside read-only inputs.
    let artifact = |name: &str| match &request.output_prefix {
        Some(prefix) => prefixed_path(prefix, name),
        None => dataset.output_path(name),
    };
    let model_path = artifact("hwe.json");
    ensure_output_writable(&model_path)?;
    report_request(request, &dataset);

    // The people and the variants are settled before the fit starts: allele frequencies, LD weights and
    // the covariance are of the chosen people alone, which makes this a fit on a subset and not a fit on
    // everyone that is cut down later.
    let mut chosen = chosen_people(&dataset, request.keep.as_deref())?;
    let list = match &request.variant_list {
        Some(path) => Some(read_variant_list(path, request.all_chromosomes)?),
        None => None,
    };
    let options = FitOptions {
        allow_unconverged: request.allow_unconverged,
        max_passes: request.max_passes,
        progress: Progress::detect(),
        ld: request.ld,
        ..FitOptions::default()
    };
    let mut model = match &dataset {
        GenotypeDataset::Fileset(fileset) => fit_fileset(fileset, request, list, &mut chosen, options)?,
        GenotypeDataset::Variants(vcf) => fit_vcf(vcf, request, list, &mut chosen, options)?,
    };
    record_build(&mut model, request.genome_build, dataset.header_build());
    report_model(&model, request.components);

    let kept = chosen.map(|people| pick(dataset.samples(), &people));
    let people = kept.as_deref().unwrap_or(dataset.samples());
    let model_path = save_hwe_model_at(&model_path, &model)?;
    let manifest = save_sample_manifest_at(&artifact("samples.tsv"), people)?;
    let summary = save_fit_summary_at(&artifact("hwe_summary.tsv"), &model)?;
    let (scores, scores_metadata) =
        save_fit_scores_at(&artifact("hwe_scores.bin"), &model, people)?;
    for (what, path) in [
        ("Model", &model_path),
        ("People", &manifest),
        ("Summary", &summary),
        ("Scores", &scores),
        ("Scores metadata", &scores_metadata),
    ] {
        eprintln!("{what}: {}", path.display());
    }
    Ok(model_path)
}

/// Records the genome build that the variants of `model` are on, if it is known, so that a projection can
/// refuse genotypes on another one.
fn record_build(model: &mut HwePcaModel, stated: Option<GenomeBuild>, header: Option<GenomeBuild>) {
    let mut reach = Reach::default();
    for key in model.variant_keys().unwrap_or_default() {
        if let Some(chromosome) = Chrom::parse(&key.chromosome).number() {
            reach.add(chromosome, key.position);
        }
    }
    let unknown = |why: &str| {
        eprintln!("> Note: the model records no genome build, so a projection cannot tell when genotypes are on another one: {why}.");
    };
    let (build, source) = match find_build(stated.map(|build| (build, "by --build")), header, &reach) {
        Known::Named(build, source) => (build, source),
        Known::Only(build, _) => (build, "by how far the chromosomes reach"),
        Known::Either => return unknown("GRCh37 and GRCh38 both have every position; --build states it"),
        Known::Neither(why) | Known::AtOdds(why) => return unknown(&why),
    };
    eprintln!("Genome build: {build}, {source}");
    model.set_genome_build(Some(build.to_string()));
}

/// The numbers of the people that a `--keep` file names, or `None` for everyone.
fn chosen_people(
    dataset: &GenotypeDataset,
    keep: Option<&Path>,
) -> Result<Option<Vec<usize>>, MapDriverError> {
    let Some(path) = keep else {
        return Ok(None);
    };
    let ids = dataset.samples().iter().map(|sample| &*sample.iid);
    let people = kept_people(Some(path), ids).map_err(refused)?;
    eprintln!(
        "Keep list {}: {} of {} samples",
        path.display(),
        people.len(),
        dataset.n_samples()
    );
    Ok(Some(people))
}

/// Fits a model to a fileset, whose variants are known before their calls are read.
///
/// The filters go in PLINK's order: `--mind` goes by the variants that `--list` and `--markers` leave,
/// and `--geno` and `--maf` by the people that `--keep` and `--mind` leave. The solver then sees a plain
/// selection: LD windows are cut from the variants that remain, and packed calls stay packed in every
/// pass.
fn fit_fileset(
    fileset: &FilesetDataset,
    request: &FitRequest,
    list: Option<VariantFilter>,
    people: &mut Option<Vec<usize>>,
    options: FitOptions,
) -> Result<HwePcaModel, MapDriverError> {
    let mut variants: Vec<usize> = match (&list, &request.variant_list) {
        (Some(list), Some(path)) => {
            let listed = fileset.listed(list);
            if listed.is_empty() {
                return Err(refused(format!(
                    "Variant list {} did not match any variants in the dataset",
                    path.display()
                )));
            }
            report_matches(listed.len(), list.requested_unique());
            listed
        }
        _ => (0..fileset.n_variants()).collect(),
    };
    let mut keys = fileset.keys(&variants);
    if !request.all_chromosomes && list.is_none() {
        report_left_out(keys.iter().map(|key| (key.chrom(), 1)))?;
        variants.retain(|&variant| keys[variant].chrom().is_autosome());
        keys.retain(|key| key.chrom().is_autosome());
    }
    if let Some(budget) = request.markers {
        let spaced = evenly_spaced(keys.len(), budget);
        (variants, keys) = (pick(&variants, &spaced), pick(&keys, &spaced));
    }
    if let Some(most) = request.mind {
        let mut source = fileset.source(variants.clone(), people.as_deref());
        let (missing, count) = missing_calls(&mut source, options.progress)?;
        screen_people(people, &missing, count, most)?;
    }
    let mut statistics = None;
    let filters = Filters { maf: request.maf, geno: request.geno };
    if !filters.keep_everything() {
        let mut source = fileset.source(variants.clone(), people.as_deref());
        let (passing, moments) = screen_variants(&mut source, filters, options.progress)?;
        (variants, keys) = (pick(&variants, &passing), pick(&keys, &passing));
        statistics = moments;
    }
    let options = FitOptions {
        variant_keys: Some(keys),
        variant_statistics: statistics,
        ..options
    };
    let mut source = fileset.source(variants, people.as_deref());
    Ok(HwePcaModel::fit(&mut source, request.components, options)?)
}

/// The places of an evenly spaced `budget` of the variants, or of all where there are no more.
///
/// The leading axes are a property of the cohort. A few hundred thousand variants
/// estimate them as well as several million do, in proportionally less time: reading,
/// covariance and loadings all scale with the variants. What thinning does not do is
/// help a projection, which can use only the variants the model was fitted on.
///
/// The variants are evenly spaced because the first ones would be one end of the
/// genome, and a random draw would make the model depend on a seed for no benefit.
/// With `--ld` they are no longer neighbours, so a window counted in sites spans far
/// more of the genome than it seems to; a window in base pairs keeps its meaning.
fn evenly_spaced(available: usize, budget: usize) -> Vec<usize> {
    let budget = budget.min(available);
    eprintln!("Marker budget: {budget} of {available} variants");
    (0..budget).map(|slot| slot * available / budget).collect()
}

/// Leaves out the people who miss more than the share `most` of `variants` calls.
fn screen_people(
    people: &mut Option<Vec<usize>>,
    missing: &[usize],
    variants: usize,
    most: f64,
) -> Result<(), MapDriverError> {
    let allowed = most * variants as f64;
    let passing: Vec<usize> = (0..missing.len())
        .filter(|&person| missing[person] as f64 <= allowed)
        .collect();
    eprintln!(
        "Sample missingness QC: {} of {} samples kept, by {variants} variants",
        passing.len(),
        missing.len()
    );
    if passing.is_empty() {
        return Err(refused("sample missingness QC removed every retained sample"));
    }
    *people = match people.take() {
        Some(people) => Some(pick(&people, &passing)),
        None => (passing.len() < missing.len()).then_some(passing),
    };
    Ok(())
}

/// The places of the variants that pass the filters, and their statistics where the pass over them gave
/// these.
fn screen_variants(
    source: &mut dyn VariantBlockSource,
    filters: Filters,
    progress: Progress,
) -> Result<(Vec<usize>, Option<VariantStatistics>), MapDriverError> {
    let (people, variants) = (source.n_samples(), source.n_variants());
    let stage = progress.start(Stage::VariantQc, variants);
    let mut statistics = None;
    let mut passing = Vec::new();
    if let Some(packed) = source.hard_call_packed() {
        let moments = packed
            .all_moments(people, &stage)
            .ok_or(HwePcaError::InvalidInput(NOT_IN_PACKED_CALLS))?;
        stage.finish(moments.len());
        passing.extend((0..moments.len()).filter(|&variant| {
            let (copies, _, calls) = moments[variant];
            filters.keep(copies, calls, people)
        }));
        statistics = Some(VariantStatistics::from_moments(&pick(&moments, &passing)));
    } else {
        source.for_each_block(scan_width(people), &stage, &mut |first, values| {
            let kept: Vec<bool> = values
                .par_chunks(people)
                .map(|calls| {
                    let (copies, calls) = sum_and_count(calls);
                    filters.keep(copies, calls, people)
                })
                .collect();
            passing.extend((0..kept.len()).filter(|&at| kept[at]).map(|at| first + at));
            Ok(())
        })?;
    }
    eprintln!("Variant QC: {} of {variants} variants kept", passing.len());
    if passing.is_empty() {
        return Err(refused("variant QC removed every selected variant"));
    }
    Ok((passing, statistics))
}

/// Fits a model to a VCF or BCF, whose variants are known once it has been read: its filters go by the
/// calls of each pass.
fn fit_vcf(
    vcf: &VcfLikeDataset,
    request: &FitRequest,
    list: Option<VariantFilter>,
    people: &mut Option<Vec<usize>>,
    options: FitOptions,
) -> Result<HwePcaModel, MapDriverError> {
    // To know the variants takes the very pass that the budget is there to avoid.
    if request.markers.is_some() {
        return Err(refused(
            "--markers needs an indexed genotype source (PLINK/PGEN); for a streamed VCF/BCF, thin the variant list passed to --list instead",
        ));
    }
    let autosomes_only = !request.all_chromosomes && list.is_none();
    let mut stream = vcf.stream(list.as_ref(), autosomes_only);
    people.iter().for_each(|people| stream.choose_people(people));
    // Where the variants lie is said first, as it may be why there are none.
    let report = || match autosomes_only {
        true => report_left_out(vcf.chromosomes().iter().cloned()),
        false => Ok(()),
    };
    if let Some(most) = request.mind {
        let counted = missing_calls(&mut stream, options.progress);
        report()?;
        let (missing, count) = counted?;
        screen_people(people, &missing, count, most)?;
        people.iter().for_each(|people| stream.choose_people(people));
    }
    stream.filters = Filters { maf: request.maf, geno: request.geno };
    let fitted = fit_stream(&mut stream, request.components, options, genotype_store_budget_bytes());
    if request.mind.is_none() {
        report()?;
    }
    let model = fitted?;
    if let Some(list) = &list {
        report_matches(stream.matched, list.requested_unique());
    }
    Ok(model)
}

/// How many calls each person misses, and among how many variants.
fn missing_calls(
    source: &mut dyn VariantBlockSource,
    progress: Progress,
) -> Result<(Vec<usize>, usize), HwePcaError> {
    let people = source.n_samples();
    let stage = progress.start(Stage::SampleQc, source.n_variants());
    if let Some(packed) = source.hard_call_packed() {
        let missing = packed
            .sample_missing_counts(people, &stage)
            .ok_or(HwePcaError::InvalidInput(NOT_IN_PACKED_CALLS))?;
        stage.finish(packed.n_variants());
        return Ok((missing, packed.n_variants()));
    }
    let mut missing = vec![0; people];
    let variants = source.for_each_block(scan_width(people), &stage, &mut |_, values| {
        for calls in values.chunks_exact(people) {
            for (missing, call) in missing.iter_mut().zip(calls) {
                *missing += usize::from(call.is_nan());
            }
        }
        Ok(())
    })?;
    Ok((missing, variants))
}

/// How many variants a pass decodes at a time that only looks at them: 64 MiB of them.
fn scan_width(people: usize) -> usize {
    ((64 << 20) / (people.max(1) * size_of::<f64>())).clamp(1, DEFAULT_BLOCK_WIDTH)
}

/// Fits a VCF or BCF from one read of it, at 2 bits a hard call. Only genotypes that do not
/// fit in `budget_bytes` are read again on every pass.
///
/// The file has been read to its end either way, which settles what a list matched in it.
fn fit_stream(
    stream: &mut VariantStream<'_>,
    components: usize,
    options: FitOptions,
    budget_bytes: usize,
) -> Result<HwePcaModel, MapDriverError> {
    let people = stream.n_samples();
    let expected = stream.n_variants();
    let mut store = Some(GenotypeStore::new(people, expected, budget_bytes));
    stream.keys = Some(Vec::new());
    let stage = options.progress.start(Stage::Genotypes, expected);
    let variants = stream.for_each_block(scan_width(people), &stage, &mut |_, values| {
        store = store
            .take()
            .and_then(|mut store| store.push(values).then_some(store));
        Ok(())
    })?;
    if variants == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS).into());
    }
    let options = FitOptions {
        variant_keys: stream.keys.take(),
        ..options
    };
    if let Some(mut store) = store {
        return Ok(HwePcaModel::fit(&mut store, components, options)?);
    }
    eprintln!(
        "The genotypes of {people} samples at {variants} variants do not fit in the {:.1} GiB of memory a fit gives them. It reads the file again for every solver pass, which is slower.",
        budget_bytes as f64 / (1u64 << 30) as f64
    );
    Ok(HwePcaModel::fit(stream, components, options)?)
}

/// The items at `positions`, in that order.
fn pick<T: Clone>(items: &[T], positions: &[usize]) -> Vec<T> {
    positions.iter().map(|&at| items[at].clone()).collect()
}

/// The places that a list names, on chromosomes 1 to 22 unless it is `all_chromosomes`.
fn read_variant_list(path: &Path, all_chromosomes: bool) -> Result<VariantFilter, MapDriverError> {
    let mut list = VariantFilter::from_file(path).map_err(|error| {
        let path = path.display();
        refused(match error {
            VariantListError::Io(error) => format!("Failed to read variant list {path}: {error}"),
            VariantListError::Parse { line, message } => {
                format!("Failed to parse variant list {path} (line {line}): {message}")
            }
        })
    })?;
    if !all_chromosomes {
        report_left_out(list.chromosomes().map(|chrom| (chrom, 1)))?;
        list.retain_autosomes();
    }
    Ok(list)
}

fn report_matches(matched: usize, requested: usize) {
    eprintln!(
        "Variant list matched {matched} of {requested} requested variants ({} missing)",
        requested.saturating_sub(matched)
    );
}

/// Says how many variants a fit leaves out because they lie outside chromosomes 1 to 22,
/// and refuses when those are all. On X and Y people differ by sex and on MT by maternal
/// line, which would take up components. `variants` counts them by chromosome.
fn report_left_out(
    variants: impl IntoIterator<Item = (Chrom, usize)>,
) -> Result<(), MapDriverError> {
    let (mut kept, mut left_out, mut example) = (0, 0, None);
    for (chrom, count) in variants {
        if chrom.is_autosome() {
            kept += count;
        } else {
            left_out += count;
            if example.as_ref().is_none_or(|other| chrom < *other) {
                example = Some(chrom);
            }
        }
    }
    match example {
        Some(chrom) if kept == 0 => Err(refused(format!(
            "a fit uses chromosomes 1 to 22, and none of the variants lies there: they are on {chrom}, for example. --all-chromosomes keeps them."
        ))),
        Some(_) => {
            eprintln!(
                "Left out {left_out} variants outside chromosomes 1 to 22; --all-chromosomes keeps them."
            );
            Ok(())
        }
        None => Ok(()),
    }
}

/// Says what is fitted, on how many threads, and which switches change it.
fn report_request(request: &FitRequest, dataset: &GenotypeDataset) {
    let variants = match dataset.n_variants() {
        0 => "a yet unknown number of".to_string(),
        count => count.to_string(),
    };
    eprintln!(
        "Genotypes: {} samples at {variants} variants in {}",
        dataset.n_samples(),
        dataset.data_path().display()
    );
    eprintln!("Threads: {}", rayon::current_num_threads());
    eprintln!("Requested principal components: {}", request.components);
    for (what, limit) in [
        ("Samples with a share of missing calls up to", request.mind),
        ("Variants with a share of missing calls up to", request.geno),
        ("Variants with a minor allele frequency from", request.maf),
    ] {
        if let Some(limit) = limit {
            eprintln!("{what} {limit}");
        }
    }
    match &request.ld {
        Some(LdWindow::Sites(sites)) => eprintln!("LD weights in windows of {sites} sites"),
        Some(LdWindow::BasePairs(span)) => eprintln!("LD weights in windows of {span} base pairs"),
        None => {}
    }
}

fn report_model(model: &HwePcaModel, requested: usize) {
    let retained = model.components();
    eprintln!(
        "Fitted {retained} principal components to {} samples at {} variants",
        model.n_samples(),
        model.n_variants()
    );
    if retained < requested {
        eprintln!("The data have only {retained} of the {requested} requested components.");
    }
    if let Some(determined) = model.fit_diagnostics().and_then(|found| found.determined) {
        eprintln!("{}", describe_axes(determined, retained));
    }
}

/// Which of a model's `components` the data determine one by one, for the console.
fn describe_axes(determined: usize, components: usize) -> String {
    let shared = "a basis of a space they share, and a small change of the data may mix them \
                  differently";
    match determined {
        0 => format!(
            "None of the {components} components is determined by itself: they are {shared}."
        ),
        _ if determined == components => {
            format!("Each of the {components} components is determined by itself.")
        }
        _ => format!(
            "The first {determined} of the {components} components are each determined by themselves. From component {} on they are {shared}.",
            determined + 1
        ),
    }
}

#[cfg(test)]
mod tests;
