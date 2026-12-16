use super::fit::{
    DEFAULT_BLOCK_WIDTH, FitOptions, HardCallPacked, HwePcaError, HwePcaModel, LdConfig, LdWindow,
    SampleSubsetSource, StreamingVariantFilterSource, VariantBlockSource, VariantStatistics,
    for_each_block, genotype_store_budget_bytes, variant_moments_pass_qc,
};
use super::io::{
    DatasetBlockSource, DatasetOutputError, GenotypeDataset, GenotypeIoError, OrderedSelectionPlan,
    SelectionPlan, save_fit_scores_at, save_fit_summary_at, save_hwe_model_at,
    save_sample_manifest_at,
};
use super::prefit::BuiltinModelError;
use super::progress::{
    AdaptiveFitProgress, FitProgressObserver, FitProgressStage, StageProgressHandle, fit_progress,
};
use super::project_command::{ProjectRequest, run_project};
use super::store::GenotypeStore;
use super::variant_filter::{VariantFilter, VariantKey, VariantListError};
use crate::adapt_plink2::GenomeBuild;
use crate::calls::Chrom;
use crate::keep::kept_people;
use crate::output::prefixed_path;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// High-level commands that can be executed within the `map` module.
#[derive(Debug)]
pub enum MapCommand {
    Fit {
        genotype_path: PathBuf,
        genome_build: Option<GenomeBuild>,
        /// Optional artifact prefix, independent of the read-only/shared input.
        output_prefix: Option<PathBuf>,
        variant_list: Option<PathBuf>,
        /// Fit on the variants outside chromosomes 1 to 22 as well.
        all_chromosomes: bool,
        /// Optional file of individual IDs (one IID per line) restricting the
        /// fit to a sample subset — a within-ancestry PCA, for instance.
        keep: Option<PathBuf>,
        /// Optional cap on how many variants the fit reads, taken as an evenly
        /// spaced subsample of whatever the variant selection left.
        markers: Option<usize>,
        components: usize,
        /// Optional worker count for a fit-local Rayon pool. Keeping this on
        /// the command makes thread control explicit instead of relying on a
        /// process environment variable that schedulers may not propagate.
        threads: Option<usize>,
        /// Accept the solver's best available estimate when it stops without
        /// converging: at its bounded pass limit, or sooner once the requested
        /// boundary cannot resolve before it. Diagnostics still mark the
        /// resulting model unconverged.
        allow_unconverged: bool,
        /// Ceiling on eigensolver genome passes; `None` takes the solver default.
        max_passes: Option<usize>,
        maf: Option<f64>,
        /// Maximum observed missing-call fraction retained for fitting, using
        /// PLINK's `--geno` convention.
        geno: Option<f64>,
        /// Maximum observed missing-call fraction retained for fitting, using
        /// PLINK's `--mind` convention.
        mind: Option<f64>,
        ld: Option<LdWindow>,
    },
    Project(ProjectRequest),
}

/// Errors that can occur when executing `map` commands.
#[derive(Debug)]
pub enum MapDriverError {
    Hwe(HwePcaError),
    Io(std::io::Error),
    Dataset(GenotypeIoError),
    Serialization(serde_json::Error),
    InvalidState(String),
    BuiltinModel(BuiltinModelError),
}

impl fmt::Display for MapDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hwe(err) => write!(f, "HWE PCA error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Dataset(err) => write!(f, "genotype dataset error: {err}"),
            Self::Serialization(err) => write!(f, "serialization error: {err}"),
            Self::InvalidState(msg) => write!(f, "{msg}"),
            Self::BuiltinModel(err) => write!(f, "built-in model error: {err}"),
        }
    }
}

impl std::error::Error for MapDriverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Hwe(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::Dataset(err) => Some(err),
            Self::Serialization(err) => Some(err),
            Self::InvalidState(_) => None,
            Self::BuiltinModel(err) => Some(err),
        }
    }
}

impl From<HwePcaError> for MapDriverError {
    fn from(value: HwePcaError) -> Self {
        Self::Hwe(value)
    }
}

impl From<std::io::Error> for MapDriverError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<GenotypeIoError> for MapDriverError {
    fn from(value: GenotypeIoError) -> Self {
        Self::Dataset(value)
    }
}

impl From<serde_json::Error> for MapDriverError {
    fn from(value: serde_json::Error) -> Self {
        Self::Serialization(value)
    }
}

impl From<DatasetOutputError> for MapDriverError {
    fn from(value: DatasetOutputError) -> Self {
        match value {
            DatasetOutputError::Io(err) => Self::Io(err),
            DatasetOutputError::Serialization(err) => Self::Serialization(err),
            DatasetOutputError::InvalidState(msg) => Self::InvalidState(msg),
        }
    }
}

impl From<BuiltinModelError> for MapDriverError {
    fn from(value: BuiltinModelError) -> Self {
        Self::BuiltinModel(value)
    }
}

/// Execute the provided [`MapCommand`], and return the path of the model it fitted
/// or of the scores it projected.
pub fn run(command: MapCommand) -> Result<PathBuf, MapDriverError> {
    crate::files::forget_remote_text();
    match command {
        MapCommand::Fit {
            genotype_path,
            genome_build,
            output_prefix,
            variant_list,
            all_chromosomes,
            keep,
            markers,
            components,
            threads,
            allow_unconverged,
            max_passes,
            maf,
            geno,
            mind,
            ld,
        } => {
            let fit = || {
                run_fit(FitRequest {
                    genotype_path: &genotype_path,
                    genome_build,
                    output_prefix: output_prefix.as_deref(),
                    variant_list: variant_list.as_deref(),
                    all_chromosomes,
                    keep: keep.as_deref(),
                    markers,
                    components,
                    allow_unconverged,
                    max_passes,
                    maf,
                    geno,
                    mind,
                    ld,
                })
            };
            match threads {
                Some(0) => Err(MapDriverError::InvalidState(
                    "--threads must be at least 1".into(),
                )),
                Some(threads) => rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|err| {
                        MapDriverError::InvalidState(format!(
                            "failed to create {threads}-thread fit pool: {err}"
                        ))
                    })?
                    .install(fit),
                // Without --threads the fit runs on the global pool, brought up
                // through the one helper that sizes it, as `project` does.
                None => {
                    crate::parallel::init_global_thread_pool();
                    fit()
                }
            }
        }
        MapCommand::Project(request) => run_project(&request).map(|outputs| outputs.scores),
    }
}

struct FitRequest<'a> {
    genotype_path: &'a Path,
    genome_build: Option<GenomeBuild>,
    output_prefix: Option<&'a Path>,
    variant_list: Option<&'a Path>,
    all_chromosomes: bool,
    keep: Option<&'a Path>,
    markers: Option<usize>,
    components: usize,
    allow_unconverged: bool,
    max_passes: Option<usize>,
    maf: Option<f64>,
    geno: Option<f64>,
    mind: Option<f64>,
    ld: Option<LdWindow>,
}

fn run_fit(request: FitRequest<'_>) -> Result<PathBuf, MapDriverError> {
    let FitRequest {
        genotype_path,
        genome_build,
        output_prefix,
        variant_list,
        all_chromosomes,
        keep,
        markers,
        components,
        allow_unconverged,
        max_passes,
        maf,
        geno,
        mind,
        ld,
    } = request;
    for (flag, value, most) in [
        ("--maf", maf, 0.5),
        ("--geno", geno, 1.0),
        ("--mind", mind, 1.0),
    ] {
        if value.is_some_and(|value| !(0.0..=most).contains(&value)) {
            return Err(MapDriverError::InvalidState(format!(
                "{flag} must be a finite value between 0 and {most}"
            )));
        }
    }
    eprintln!("=== HWE PCA model fitting ===");
    eprintln!("Input genotype location: {}", genotype_path.display());

    let dataset = open_dataset(genotype_path, genome_build)?;
    // Refuse before any pass over the genotypes when the model could not be saved,
    // typically a default location beside read-only inputs.
    let artifact = |name: &str| {
        output_prefix.map_or_else(
            || dataset.output_path(name),
            |prefix| prefixed_path(prefix, name),
        )
    };
    let model_destination = artifact("hwe.json");
    crate::output::ensure_output_writable(&model_destination).map_err(MapDriverError::Io)?;
    eprintln!(
        "Resolved genotype data file: {}",
        dataset.data_path().display()
    );
    let variant_hint = dataset.variant_count_hint();
    let variant_display = match variant_hint {
        Some(count) if count > 0 => count.to_string(),
        _ => String::from("unknown"),
    };
    eprintln!(
        "Dataset dimensions: {} samples × {} variants",
        dataset.n_samples(),
        variant_display
    );
    let limits = crate::cpu::cpu_limits();
    let affinity = limits.affinity.map_or_else(
        || "affinity not visible".to_string(),
        |cpus| format!("affinity {cpus} CPUs"),
    );
    let quota = limits.quota.map_or_else(
        || "no CPU quota".to_string(),
        |cpus| format!("quota {cpus} CPUs"),
    );
    eprintln!(
        "Fit worker threads: {} ({affinity}, {quota}, NUMA nodes {:?})",
        rayon::current_num_threads(),
        limits.numa_nodes
    );

    // Resolved before anything reads genotypes: every downstream statistic —
    // allele frequencies, the MAF screen, LD weights, the covariance — is
    // computed from the retained rows alone, which is what makes this a fit on
    // the subset rather than a whole-cohort fit that is later filtered.
    let mut keep_indices = match keep {
        Some(keep_path) => {
            let iids = dataset.samples().iter().map(|sample| sample.individual_id.as_str());
            let indices = kept_people(Some(keep_path), iids).map_err(MapDriverError::InvalidState)?;
            eprintln!(
                "Sample keep list {}: retaining {} of {} samples for the fit.",
                keep_path.display(),
                indices.len(),
                dataset.n_samples()
            );
            Some(indices)
        }
        None => None,
    };
    eprintln!("Requested principal components: {components}");
    match &ld {
        Some(LdWindow::Sites(window)) => {
            eprintln!("LD flattening enabled via --ld flag (sites window={window}).");
        }
        Some(LdWindow::BasePairs(bp)) => {
            eprintln!("LD flattening enabled via --ld flag (bp window={bp}).");
        }
        None => eprintln!("LD flattening disabled (default)."),
    }
    match maf {
        Some(min_maf) => {
            eprintln!(
                "MAF filtering enabled: retaining variants with MAF >= {min_maf:.6} during the PCA stream."
            )
        }
        None => eprintln!("MAF filtering disabled (default)."),
    }
    match geno {
        Some(max_missing_rate) => eprintln!(
            "Call-rate filtering enabled: retaining variants with missing-call rate <= {max_missing_rate:.6} during the PCA stream."
        ),
        None => eprintln!("Call-rate filtering disabled (default)."),
    }
    match mind {
        Some(max_missing_rate) => eprintln!(
            "Sample call-rate filtering enabled: retaining samples with missing-call rate <= {max_missing_rate:.6}."
        ),
        None => eprintln!("Sample call-rate filtering disabled (default)."),
    }

    let indexed = !matches!(dataset, GenotypeDataset::Variants(_));
    let filters_variants = maf.is_some() || geno.is_some();
    let mut selection_plan = SelectionPlan::All;
    // The keys of the selected variants, once something needed them. A list's are
    // in its own allele orientation, which the dataset's are not.
    let mut variant_keys: Option<Vec<VariantKey>> = None;
    let report_matches = |matched: usize, requested: usize| {
        eprintln!(
            "Variant list matched {matched} of {requested} requested variants ({} missing)",
            requested.saturating_sub(matched)
        );
    };

    if let Some(list_path) = variant_list {
        let mut filter = VariantFilter::from_file(list_path)
            .map_err(|err| map_variant_list_error(list_path, err))?;
        if !all_chromosomes {
            report_left_out(filter.chromosomes().map(|chrom| (chrom, 1)))?;
            filter.retain_autosomes();
        }
        if indexed {
            let selection = dataset.select_variants(&filter)?;
            if selection.indices.is_empty() {
                return Err(MapDriverError::InvalidState(format!(
                    "Variant list {} did not match any variants in the dataset",
                    list_path.display()
                )));
            }
            report_matches(selection.matched_unique(), selection.requested_unique);
            variant_keys = Some(selection.keys);
            selection_plan = SelectionPlan::Ordered(OrderedSelectionPlan::new(
                selection.indices,
                selection.match_kinds,
            ));
        } else {
            eprintln!(
                "Variant list contains {} unique variants; streaming match will be reported during fit",
                filter.requested_unique()
            );
            selection_plan = SelectionPlan::ByKeys(Arc::new(filter));
        }
    } else if indexed && !all_chromosomes {
        let keys = dataset.variant_keys_for_plan(&selection_plan)?;
        report_left_out(keys.iter().map(|key| (key.chrom(), 1)))?;
        let autosomal: Vec<usize> = (0..keys.len())
            .filter(|&at| keys[at].chrom().is_autosome())
            .collect();
        if autosomal.len() < keys.len() {
            variant_keys = Some(pick(&keys, &autosomal));
            selection_plan = SelectionPlan::ByIndices(autosomal);
        } else {
            variant_keys = Some(keys);
        }
    }
    // Where a VCF's variants lie is known once it has been read to its end.
    let mut unreported = !all_chromosomes && variant_list.is_none();
    let mut report_stream = || match &dataset {
        GenotypeDataset::Variants(vcf) if std::mem::take(&mut unreported) => {
            report_left_out(vcf.chromosomes())
        }
        _ => Ok(()),
    };

    if let Some(budget) = effective_marker_budget(markers, ld.is_some(), indexed, &selection_plan) {
        let available = match &selection_plan {
            SelectionPlan::Ordered(selection) => selection.indices.len(),
            SelectionPlan::ByIndices(indices) => indices.len(),
            _ => dataset.n_variants(),
        };
        if let Some(slots) = marker_slots(available, budget, indexed)? {
            selection_plan = retain_selection_plan_by_logical_indices(selection_plan, &slots)?;
            variant_keys = variant_keys.map(|keys| pick(&keys, &slots));
        }
    }

    let progress = fit_progress();
    let open_source = |plan: &SelectionPlan, keep: Option<&[usize]>| {
        let mut source = dataset.block_source_with_plan(plan.clone())?;
        if let (false, SelectionPlan::All, DatasetBlockSource::Variants(stream)) =
            (all_chromosomes, plan, &mut source)
        {
            stream.keep_autosomes();
        }
        subset_samples(source, keep)
    };

    // Match PLINK's operation order: --keep is already resolved, and --mind
    // sees the marker list after --list/--markers but before --geno and --maf.
    if let Some(max_missing_rate) = mind {
        let mut source = open_source(&selection_plan, keep_indices.as_deref())?;
        progress.on_stage_start(FitProgressStage::SampleQc, source.n_variants());
        let stage_progress =
            StageProgressHandle::new(Arc::clone(&progress), FitProgressStage::SampleQc);
        let scan = scan_sample_missing_filter(&mut source, max_missing_rate, &stage_progress);
        report_stream()?;
        let scan = scan?;
        if scan.retained.is_empty() {
            return Err(MapDriverError::InvalidState(
                "sample missingness QC removed every retained sample".into(),
            ));
        }
        eprintln!(
            "Sample missingness QC retained {} of {} samples across {} selected variants.",
            scan.retained.len(),
            source.n_samples(),
            scan.variants
        );
        keep_indices =
            compose_sample_selection(keep_indices.take(), &scan.retained, dataset.n_samples());
    }

    let retained_records = keep_indices
        .as_deref()
        .map(|indices| pick(dataset.samples(), indices));
    let retained_samples = retained_records.as_deref().unwrap_or(dataset.samples());

    // Indexed sources can turn the joint MAF/call-rate result into a new
    // physical selection plan. Paying this one screening pass up front has two
    // important consequences for biobank fits: positional LD windows are built
    // from the exact post-QC marker list, and later solver passes recover the
    // packed hard-call path instead of repeating row-wise filtering.
    let mut variant_statistics = None;
    if indexed && filters_variants {
        let mut source = open_source(&selection_plan, keep_indices.as_deref())?;
        progress.on_stage_start(FitProgressStage::VariantQc, source.n_variants());
        let stage_progress =
            StageProgressHandle::new(Arc::clone(&progress), FitProgressStage::VariantQc);
        source
            .reset()
            .map_err(|err| HwePcaError::Source(Box::new(err)))?;
        let retained = if let Some(packed) = source.hard_call_packed() {
            let n_samples = retained_samples.len();
            let (retained, statistics) =
                packed_variant_filter(&packed, n_samples, maf, geno, Some(&stage_progress))
                    .ok_or_else(|| {
                        MapDriverError::InvalidState(
                            "packed hard-call source contains an invalid variant selection".into(),
                        )
                    })?;
            stage_progress.finish();
            variant_statistics = Some(statistics);
            retained
        } else {
            let mut source = StreamingVariantFilterSource::new(source, maf, geno)?;
            let capacity =
                fit_scan_block_capacity(source.block_storage_samples(), source.n_variants());
            for_each_block(&mut source, capacity, &stage_progress, |_, _| Ok(()))?;
            source.retained_indices().to_vec()
        };
        if retained.is_empty() {
            return Err(MapDriverError::InvalidState(
                "variant QC removed every selected variant".into(),
            ));
        }
        eprintln!(
            "Variant QC retained {} variants in the indexed PCA stream.",
            retained.len()
        );
        let keys = match variant_keys {
            Some(keys) => keys,
            None => dataset.variant_keys_for_plan(&selection_plan)?,
        };
        variant_keys = Some(pick(&keys, &retained));
        selection_plan = retain_selection_plan_by_logical_indices(selection_plan, &retained)?;
    }

    if allow_unconverged {
        eprintln!(
            "Best-effort eigensolver output enabled; convergence diagnostics remain attached to the model."
        );
    }
    if ld.is_some() {
        eprintln!("Computing LD normalization weights (local best-diagonal).");
    }
    let fit_options = FitOptions {
        allow_unconverged,
        max_passes,
        variant_statistics,
        ld: ld.map(|window| LdConfig {
            window: Some(window),
            ..LdConfig::default()
        }),
    };

    let mut source = open_source(&selection_plan, keep_indices.as_deref())?;
    let (fitted, outcome) = if indexed {
        let keys = match variant_keys {
            Some(keys) => keys,
            None => dataset.variant_keys_for_plan(&selection_plan)?,
        };
        let fitted = fit_with_keys(&mut source, components, fit_options, keys, &progress);
        (fitted, None)
    } else if filters_variants {
        // The rows of a VCF cannot be selected beforehand, so it is filtered as
        // it is read.
        let mut source = StreamingVariantFilterSource::new(source, maf, geno)?;
        let fitted = fit_vcf_source(&mut source, components, fit_options, &progress);
        let outcome = source.inner_mut().inner_mut().take_selection_outcome();
        (fitted, outcome)
    } else {
        let fitted = fit_vcf_source(&mut source, components, fit_options, &progress);
        (fitted, source.inner_mut().take_selection_outcome())
    };
    report_stream()?;
    let model = fitted?;
    if let Some(outcome) = outcome {
        report_matches(outcome.matched_keys.len(), outcome.requested_unique);
    }

    if let Some(ld) = model.ld() {
        if let Some(bp) = ld.bp_window {
            eprintln!(
                "LD weighting summary: {} variants, sites_window={} bp_window_total_bp={} ridge={:.3e}",
                ld.weights.len(),
                ld.window,
                bp,
                ld.ridge
            );
        } else {
            eprintln!(
                "LD weighting summary: {} variants, window={} ridge={:.3e}",
                ld.weights.len(),
                ld.window,
                ld.ridge
            );
        }
    }

    let retained = model.components();
    if retained == components {
        eprintln!(
            "Retained {retained} principal components across {} samples ({} variants)",
            model.n_samples(),
            model.n_variants()
        );
    } else {
        eprintln!(
            "Retained {retained} principal components (requested {components}) across {} samples ({} variants)",
            model.n_samples(),
            model.n_variants()
        );
        eprintln!("Note: dataset provides only {retained} positive principal components.");
    }

    if model.n_samples() != retained_samples.len() {
        return Err(MapDriverError::InvalidState(format!(
            "fit produced {} sample rows but {} samples were retained",
            model.n_samples(),
            retained_samples.len()
        )));
    }

    let model_path = save_hwe_model_at(&model_destination, &model)?;
    let manifest_path = save_sample_manifest_at(&artifact("samples.tsv"), retained_samples)?;
    let summary_path = save_fit_summary_at(&artifact("hwe_summary.tsv"), &model)?;
    let (scores_path, scores_metadata_path) =
        save_fit_scores_at(&artifact("hwe_scores.bin"), &model, retained_samples)?;

    eprintln!("Generated output artifacts:");
    eprintln!("  • Model JSON      : {}", model_path.display());
    eprintln!("  • Sample manifest : {}", manifest_path.display());
    eprintln!("  • Fit summary     : {}", summary_path.display());
    eprintln!("  • Sample scores   : {}", scores_path.display());
    eprintln!("  • Score metadata  : {}", scores_metadata_path.display());

    Ok(model_path)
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
        Some(chrom) if kept == 0 => Err(MapDriverError::InvalidState(format!(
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

/// The `--markers` budget `--ld` falls back to when none is given. LD weighting
/// adds a windowed regression per marker to every stage that already scales in
/// the marker count, so an unbudgeted 1.2M-marker array fit with a 500 kbp
/// window can take days.
const LD_DEFAULT_MARKER_BUDGET: usize = 100_000;

/// The marker budget a fit applies.
///
/// An explicit `--markers` always stands, and [`marker_slots`] refuses it
/// where it cannot be honoured. `--ld` without `--markers` falls back to
/// [`LD_DEFAULT_MARKER_BUDGET`], but only on an indexed source (PLINK/PGEN). A
/// streamed VCF/BCF learns which variants it holds only by being read, which is
/// the cost a budget exists to avoid, so it keeps every variant it streams, or
/// every `--list` variant it matches.
fn effective_marker_budget(
    markers: Option<usize>,
    ld: bool,
    indexed: bool,
    plan: &SelectionPlan,
) -> Option<usize> {
    if markers.is_some() || !ld {
        return markers;
    }
    if indexed {
        eprintln!(
            "LD safety budget: using {LD_DEFAULT_MARKER_BUDGET} evenly spaced markers; pass --markers explicitly to override."
        );
        return Some(LD_DEFAULT_MARKER_BUDGET);
    }
    let bound = match plan {
        SelectionPlan::ByKeys(filter) => format!(
            "the {} variants of --list bound the fit",
            filter.requested_unique()
        ),
        _ => "the fit keeps every variant it streams".to_string(),
    };
    eprintln!(
        "LD safety budget not applied: a streamed VCF/BCF cannot be thinned before it is read, so {bound}. Pass a shorter --list to fit on fewer markers."
    );
    None
}

/// The items at `positions`, in that order.
fn pick<T: Clone>(items: &[T], positions: &[usize]) -> Vec<T> {
    positions.iter().map(|&at| items[at].clone()).collect()
}

/// The positions of an evenly spaced subsample of `budget` out of `available`
/// variants, or `None` when there are no more than that.
///
/// Fitting a PCA basis does not need every marker: the leading axes are a
/// property of the cohort, and a few hundred thousand markers estimate them as
/// well as several million while costing proportionally less in every stage —
/// I/O, decode, covariance and loadings all scale linearly in the variant count.
/// What thinning does *not* do is shrink the model's usefulness for projection
/// beyond the markers it kept, so a thinned model can only project onto the
/// variants it was fitted on.
///
/// An evenly spaced stride is deliberate: a contiguous prefix would fit the PCA
/// to one end of the genome, and a random draw would make the model depend on a
/// seed for no benefit, since variant order is already arbitrary with respect to
/// ancestry.
///
/// Two interactions are worth stating. With `--list`, thinning applies to the
/// already-selected set, so the budget is honoured rather than fought over. With
/// `--ld --sites-window`, thinned variants are no longer genomic neighbours, so
/// a window counted in *sites* spans a far larger stretch of sequence than it
/// appears to; `--bp-window` keeps its meaning and is the right pairing.
fn marker_slots(
    available: usize,
    budget: usize,
    indexed: bool,
) -> Result<Option<Vec<usize>>, MapDriverError> {
    if budget == 0 {
        return Err(MapDriverError::InvalidState(
            "--markers must retain at least one variant".into(),
        ));
    }
    // A streamed VCF/BCF has no index to stride over: which variants exist is
    // only known once the file has been read, which is the very cost the budget
    // exists to avoid. Refusing is better than silently ignoring the flag, and
    // the refusal must not depend on whether `--list` was also given.
    if !indexed {
        return Err(MapDriverError::InvalidState(
            "--markers needs an indexed genotype source (PLINK/PGEN); for a streamed \
             VCF/BCF, thin the variant list passed to --list instead"
                .into(),
        ));
    }
    if available <= budget {
        eprintln!(
            "Marker budget {budget} is at or above the {available} available variants; using all of them."
        );
        return Ok(None);
    }
    eprintln!("Marker budget: fitting on {budget} of {available} variants.");
    Ok(Some(
        (0..budget).map(|slot| slot * available / budget).collect(),
    ))
}

/// Applies logical positions from a filtered stream back to an indexed source
/// selection without changing allele-orientation metadata.
fn retain_selection_plan_by_logical_indices(
    plan: SelectionPlan,
    retained: &[usize],
) -> Result<SelectionPlan, MapDriverError> {
    match plan {
        SelectionPlan::All => Ok(SelectionPlan::ByIndices(retained.to_vec())),
        SelectionPlan::ByIndices(indices) => Ok(SelectionPlan::ByIndices(pick(&indices, retained))),
        SelectionPlan::Ordered(selection) => Ok(SelectionPlan::Ordered(OrderedSelectionPlan::new(
            pick(&selection.indices, retained),
            pick(&selection.match_kinds, retained),
        ))),
        SelectionPlan::ByKeys(_) => Err(MapDriverError::InvalidState(
            "cannot apply indexed MAF positions to a key-streamed source".into(),
        )),
    }
}

struct SampleMissingnessScan {
    retained: Vec<usize>,
    variants: usize,
}

fn samples_passing_missingness(
    missing_counts: &[usize],
    n_variants: usize,
    max_missing_rate: f64,
) -> Vec<usize> {
    let allowed_missing = max_missing_rate * n_variants as f64;
    missing_counts
        .iter()
        .enumerate()
        .filter_map(|(sample, &missing)| ((missing as f64) <= allowed_missing).then_some(sample))
        .collect()
}

/// Screens samples after marker selection and before variant-level QC.
///
/// BED-backed sources expose packed hard calls, so the common biobank path
/// never expands the matrix. Other formats use a bounded column-major block
/// and produce the same exact per-sample missing-call counts.
fn scan_sample_missing_filter<S>(
    source: &mut S,
    max_missing_rate: f64,
    progress: &StageProgressHandle<AdaptiveFitProgress>,
) -> Result<SampleMissingnessScan, MapDriverError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;

    let (counts, variants) = if let Some(packed) = source.hard_call_packed() {
        let counts = packed
            .sample_missing_counts(n_samples, Some(progress))
            .ok_or_else(|| {
                MapDriverError::InvalidState(
                    "packed hard-call source contains an invalid sample selection".into(),
                )
            })?;
        progress.finish();
        (counts, packed.n_variants())
    } else {
        let capacity = fit_scan_block_capacity(source.block_storage_samples(), source.n_variants());
        let mut counts = vec![0usize; n_samples];
        let variants = for_each_block(source, capacity, progress, |_, values| {
            for column in values.chunks_exact(n_samples) {
                for (missing, value) in counts.iter_mut().zip(column) {
                    *missing += usize::from(!value.is_finite());
                }
            }
            Ok(())
        })?;
        (counts, variants)
    };
    if variants == 0 {
        return Err(MapDriverError::InvalidState(
            "sample missingness QC cannot run with zero selected variants".into(),
        ));
    }
    Ok(SampleMissingnessScan {
        retained: samples_passing_missingness(&counts, variants, max_missing_rate),
        variants,
    })
}

/// Maps logical rows retained by `--mind` back through an optional `--keep`.
/// Preserve the identity fast path when no filtering was requested or needed.
fn compose_sample_selection(
    existing: Option<Vec<usize>>,
    retained: &[usize],
    n_samples: usize,
) -> Option<Vec<usize>> {
    match existing {
        Some(kept) => Some(pick(&kept, retained)),
        None => (retained.len() < n_samples).then(|| retained.to_vec()),
    }
}

/// The variants that pass the MAF and call-rate thresholds, and their statistics.
fn packed_variant_filter(
    packed: &HardCallPacked<'_>,
    n_samples: usize,
    min_maf: Option<f64>,
    max_missing_rate: Option<f64>,
    progress: Option<&StageProgressHandle<AdaptiveFitProgress>>,
) -> Option<(Vec<usize>, VariantStatistics)> {
    let moments = packed.all_moments(n_samples, progress)?;
    let retained: Vec<usize> = (0..moments.len())
        .filter(|&variant| {
            let (sum, _, calls) = moments[variant];
            variant_moments_pass_qc(sum, calls, n_samples, min_maf, max_missing_rate)
        })
        .collect();
    let statistics = VariantStatistics::from_moments(&pick(&moments, &retained));
    Some((retained, statistics))
}

const FIT_SCAN_BLOCK_BYTES: usize = 64 * 1024 * 1024;

fn fit_scan_block_capacity(n_samples: usize, n_variants_hint: usize) -> usize {
    let bytes_per_variant = n_samples.saturating_mul(std::mem::size_of::<f64>());
    let affordable = if bytes_per_variant == 0 {
        1
    } else {
        (FIT_SCAN_BLOCK_BYTES / bytes_per_variant).max(1)
    };
    let capacity = affordable.min(DEFAULT_BLOCK_WIDTH).max(1);
    if n_variants_hint > 0 {
        capacity.min(n_variants_hint)
    } else {
        capacity
    }
}

/// Wraps a dataset block source so the fit sees only the retained sample rows.
///
/// With no `--keep` the wrapper is the identity: it forwards every call. PLINK and
/// PGEN take the physical row selection themselves and still hand out their rows
/// at 2 bits a call; a streamed VCF is decoded whole and the rows are picked out.
fn subset_samples(
    source: DatasetBlockSource,
    keep_indices: Option<&[usize]>,
) -> Result<SampleSubsetSource<DatasetBlockSource>, MapDriverError> {
    match (source, keep_indices) {
        (DatasetBlockSource::Plink(mut source), Some(indices)) => {
            source
                .select_samples(indices.to_vec())
                .map_err(GenotypeIoError::from)?;
            Ok(SampleSubsetSource::passthrough(DatasetBlockSource::Plink(
                source,
            )))
        }
        (source, Some(indices)) => Ok(SampleSubsetSource::new(source, indices.to_vec())?),
        (source, None) => Ok(SampleSubsetSource::passthrough(source)),
    }
}

/// Reads the retained genotypes of a VCF to the end of the stream, keeping them
/// for as long as they fit `budget_bytes`, and returns them and the variants'
/// keys. The keys are complete either way.
fn scan_vcf<S>(
    source: &mut S,
    budget_bytes: usize,
    progress: &Arc<AdaptiveFitProgress>,
) -> Result<(Option<GenotypeStore>, Vec<VariantKey>), HwePcaError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    let hint = source.n_variants();
    let capacity = fit_scan_block_capacity(source.block_storage_samples(), hint);
    // A variant list's length is only a ceiling, so one that is too long does
    // not rule the store out; it starts empty and grows instead.
    let mut store = GenotypeStore::new(n_samples, hint, budget_bytes)
        .or_else(|| GenotypeStore::new(n_samples, 0, budget_bytes));
    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;
    progress.on_stage_start(FitProgressStage::Genotypes, hint);
    let stage_progress =
        StageProgressHandle::new(Arc::clone(progress), FitProgressStage::Genotypes);
    let n_variants = for_each_block(source, capacity, &stage_progress, |_, values| {
        store = store
            .take()
            .and_then(|mut store| store.push(values).then_some(store));
        Ok(())
    })?;
    if n_variants == 0 {
        return Err(HwePcaError::InvalidInput(
            "no variant of the VCF is left to fit: the variant list matched none, or the filters removed all",
        ));
    }
    let keys = source
        .take_variant_keys()
        .filter(|keys| keys.len() == n_variants)
        .ok_or(HwePcaError::InvalidInput(
            "variant key count does not match retained variants",
        ))?;
    Ok((store, keys))
}

/// Fits a VCF-like source from one read of it, at 2 bits a hard call. Only
/// genotypes that do not fit the memory budget are read again on every pass.
///
/// The stream has been read to its end either way, which is what finalizes the
/// caller's selection outcome.
fn fit_vcf_source<S>(
    source: &mut S,
    components: usize,
    options: FitOptions,
    progress: &Arc<AdaptiveFitProgress>,
) -> Result<HwePcaModel, MapDriverError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let budget_bytes = genotype_store_budget_bytes();
    let (store, keys) = scan_vcf(source, budget_bytes, progress)?;
    if let Some(mut store) = store {
        return fit_with_keys(&mut store, components, options, keys, progress);
    }
    eprintln!(
        "The genotypes of {} samples at {} variants do not fit in the {:.1} GiB of memory a fit gives them. It reads the VCF again for every solver pass, which is slower.",
        source.n_samples(),
        keys.len(),
        budget_bytes as f64 / (1u64 << 30) as f64
    );
    fit_with_keys(source, components, options, keys, progress)
}

/// Fits `source`, whose variants `keys` names in stream order, and gives the
/// model the keys. LD windows are cut from them: without chromosomes the last
/// markers of one would be neighbours of the first markers of the next.
fn fit_with_keys<S>(
    source: &mut S,
    components: usize,
    mut options: FitOptions,
    keys: Vec<VariantKey>,
    progress: &Arc<AdaptiveFitProgress>,
) -> Result<HwePcaModel, MapDriverError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let keys = Arc::new(keys);
    if let Some(ld) = options.ld.as_mut() {
        ld.variant_keys = Some(Arc::clone(&keys));
    }
    let mut model =
        HwePcaModel::fit_k_with_options_and_progress(source, components, &options, progress)?;
    // Keys that do not line up with the loadings would not fail later: the model
    // would project wrong answers onto every cohort it is applied to.
    if model.n_variants() != keys.len() {
        return Err(MapDriverError::InvalidState(format!(
            "the fit saw {} variants where {} were selected",
            model.n_variants(),
            keys.len()
        )));
    }
    options.ld = None;
    model.set_variant_keys(Some(Arc::unwrap_or_clone(keys)));
    Ok(model)
}

fn open_dataset(
    path: &Path,
    genome_build: Option<GenomeBuild>,
) -> Result<GenotypeDataset, MapDriverError> {
    Ok(GenotypeDataset::open(path, genome_build)?)
}

fn map_variant_list_error(path: &Path, err: VariantListError) -> MapDriverError {
    match err {
        VariantListError::Io(io_err) => MapDriverError::Io(io_err),
        VariantListError::Parse { line, message } => MapDriverError::InvalidState(format!(
            "Failed to parse variant list {} (line {}): {}",
            path.display(),
            line,
            message
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MapCommand, MapDriverError, compose_sample_selection, packed_variant_filter,
        retain_selection_plan_by_logical_indices, run, run_project,
        samples_passing_missingness, scan_sample_missing_filter,
    };
    use crate::map::fit::{DenseBlockSource, HardCallPacked, HwePcaModel, VariantBlockSource};
    use crate::map::io::{
        GenotypeDataset, OrderedSelectionPlan, SelectionPlan, save_hwe_model, save_hwe_model_at,
    };
    use crate::map::progress::{
        AdaptiveFitProgress, CiFitProgress, FitProgressStage, StageProgressHandle,
    };
    use crate::map::project_command::ProjectRequest;
    use crate::map::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
    use crate::shared::files::ensure_rustls_provider;
    use std::error::Error;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;
    use tempfile::{NamedTempFile, tempdir};
    use zip::read::ZipArchive;

    use reqwest::blocking::Client;
    use std::io::{self, Cursor};

    const TEST_COMPONENTS: usize = 8;
    const TEST_PROJECTION_MATRIX_HEADER_LEN: usize = 32;

    pub(super) fn project_request(genotypes: &Path) -> ProjectRequest {
        ProjectRequest {
            genotype_path: genotypes.to_path_buf(),
            ..ProjectRequest::default()
        }
    }

    #[test]
    fn fit_rejects_zero_worker_threads_before_opening_input() {
        let error = run(MapCommand::Fit {
            genotype_path: PathBuf::from("input-must-not-be-opened.bed"),
            genome_build: None,
            output_prefix: None,
            variant_list: None,
            all_chromosomes: false,
            keep: None,
            markers: None,
            components: 4,
            threads: Some(0),
            allow_unconverged: false,
            max_passes: None,
            maf: None,
            geno: None,
            mind: None,
            ld: None,
        })
        .expect_err("zero worker threads must be rejected");

        assert!(matches!(
            error,
            MapDriverError::InvalidState(message) if message == "--threads must be at least 1"
        ));
    }

    #[test]
    fn fit_rejects_invalid_call_rate_before_opening_input() {
        let error = run(MapCommand::Fit {
            genotype_path: PathBuf::from("input-must-not-be-opened.bed"),
            genome_build: None,
            output_prefix: None,
            variant_list: None,
            all_chromosomes: false,
            keep: None,
            markers: None,
            components: 4,
            threads: None,
            allow_unconverged: false,
            max_passes: None,
            maf: None,
            geno: Some(f64::NAN),
            mind: None,
            ld: None,
        })
        .expect_err("a non-finite call-rate threshold must be rejected");

        assert!(matches!(
            error,
            MapDriverError::InvalidState(message)
                if message == "--geno must be a finite value between 0 and 1"
        ));
    }

    #[test]
    fn fit_rejects_invalid_sample_missingness_before_opening_input() {
        let error = run(MapCommand::Fit {
            genotype_path: PathBuf::from("input-must-not-be-opened.bed"),
            genome_build: None,
            output_prefix: None,
            variant_list: None,
            all_chromosomes: false,
            keep: None,
            markers: None,
            components: 4,
            threads: None,
            allow_unconverged: false,
            max_passes: None,
            maf: None,
            geno: None,
            mind: Some(f64::INFINITY),
            ld: None,
        })
        .expect_err("a non-finite sample missingness threshold must be rejected");

        assert!(matches!(
            error,
            MapDriverError::InvalidState(message)
                if message == "--mind must be a finite value between 0 and 1"
        ));
    }

    #[test]
    fn sample_missingness_is_inclusive_and_composes_with_keep() {
        assert_eq!(
            samples_passing_missingness(&[0, 1, 2, 3], 10, 0.20),
            vec![0, 1, 2]
        );
        assert_eq!(
            compose_sample_selection(Some(vec![1, 3, 5]), &[0, 2], 8),
            Some(vec![1, 5])
        );
        assert_eq!(compose_sample_selection(None, &[0, 1, 2], 3), None);
    }

    #[test]
    fn decoded_sample_missingness_scan_matches_column_major_values() {
        let data = vec![
            f64::NAN,
            0.0,
            1.0,
            2.0,
            0.0,
            f64::NAN,
            f64::NAN,
            2.0,
            0.0,
            1.0,
            f64::NAN,
            2.0,
        ];
        let mut source = DenseBlockSource::new(&data, 4, 3).unwrap();
        let progress = StageProgressHandle::new(
            Arc::new(AdaptiveFitProgress::Ci(CiFitProgress::new())),
            FitProgressStage::SampleQc,
        );
        let scan = scan_sample_missing_filter(&mut source, 1.0 / 3.0, &progress).unwrap();
        assert_eq!(scan.variants, 3);
        assert_eq!(scan.retained, vec![0, 1, 3]);

        let mut source = DenseBlockSource::new(&data, 4, 3).unwrap();
        let scan = scan_sample_missing_filter(&mut source, 0.25, &progress).unwrap();
        assert_eq!(scan.retained, vec![3]);
    }

    #[test]
    fn packed_variant_filter_handles_missing_calls_selection_and_swaps() {
        let passing = |packed: &HardCallPacked<'_>, n_samples, maf, geno| {
            packed_variant_filter(packed, n_samples, maf, geno, None).map(|(retained, _)| retained)
        };
        let bytes = [0x00, 0x78, 0xff, 0x55];
        let selection = [2, 1, 3, 0];
        let kinds = [
            MatchKind::Exact,
            MatchKind::Swap,
            MatchKind::Exact,
            MatchKind::Swap,
        ];
        let packed = HardCallPacked::new_selected(&bytes, 1, bytes.len(), &selection, Some(&kinds));

        assert_eq!(passing(&packed, 4, Some(0.05), None), Some(vec![1]));
        assert_eq!(passing(&packed, 4, None, Some(0.20)), Some(vec![0, 3]));
        assert_eq!(passing(&packed, 4, None, Some(0.25)), Some(vec![0, 1, 3]));
        assert_eq!(passing(&packed, 4, Some(0.05), Some(0.25)), Some(vec![1]));

        let one_sample =
            HardCallPacked::new_selected(&bytes, 1, bytes.len(), &selection, Some(&kinds))
                .with_sample_selection(&[0]);
        assert_eq!(passing(&one_sample, 1, Some(0.05), None), Some(vec![]));

        let two_samples =
            HardCallPacked::new_selected(&bytes, 1, bytes.len(), &selection, Some(&kinds))
                .with_sample_selection(&[0, 1]);
        assert_eq!(passing(&two_samples, 2, Some(0.05), None), Some(vec![1]));

        let missing_sample =
            HardCallPacked::new_selected(&bytes, 1, bytes.len(), &selection, Some(&kinds))
                .with_sample_selection(&[3]);
        assert_eq!(
            passing(&missing_sample, 1, None, Some(0.0)),
            Some(vec![0, 3]),
            "call rate must be computed from the rows selected by --keep"
        );
    }

    #[test]
    fn maf_positions_rewrite_ordered_selection_without_losing_allele_swaps() {
        let plan = SelectionPlan::Ordered(OrderedSelectionPlan::new(
            vec![10, 20, 30, 40],
            vec![
                MatchKind::Exact,
                MatchKind::Swap,
                MatchKind::Exact,
                MatchKind::Swap,
            ],
        ));

        let retained = retain_selection_plan_by_logical_indices(plan, &[1, 3])
            .expect("valid logical positions");
        let SelectionPlan::Ordered(retained) = retained else {
            panic!("ordered input must remain ordered");
        };
        assert_eq!(retained.indices, vec![20, 40]);
        assert_eq!(retained.match_kinds, vec![MatchKind::Swap, MatchKind::Swap]);
    }

    const HGDP_REMOTE_VARIANT_LIST: &str =
        "https://github.com/SauersML/genomic_pca/raw/refs/heads/main/data/GSAv2_hg38.tsv";
    const MANUAL_VARIANT_TARGET: usize = 128;

    fn write_test_vcf(path: &Path, records: &[&str]) -> Result<(), Box<dyn Error>> {
        let mut file = File::create(path)?;
        writeln!(file, "##fileformat=VCFv4.2")?;
        writeln!(
            file,
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
        )?;
        writeln!(
            file,
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3"
        )?;
        for record in records {
            writeln!(file, "{record}")?;
        }
        Ok(())
    }

    pub(super) fn read_projection_scores_column_major(
        path: &Path,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, Box<dyn Error>> {
        let bytes = fs::read(path)?;
        let payload_len = rows
            .checked_mul(cols)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .ok_or("projection score payload size overflow")?;
        let payload = bytes
            .get(TEST_PROJECTION_MATRIX_HEADER_LEN..TEST_PROJECTION_MATRIX_HEADER_LEN + payload_len)
            .ok_or("projection score payload shorter than expected")?;
        Ok(payload
            .chunks_exact(std::mem::size_of::<f64>())
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("f64 chunk")))
            .collect())
    }

    fn should_skip_remote_variant_test() -> bool {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let opened = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None);
            let _ = tx.send(opened.map(|_| ()).map_err(|err| err.to_string()));
        });
        match rx.recv_timeout(Duration::from_secs(20)) {
            Ok(Ok(())) => false,
            Ok(Err(err)) => {
                eprintln!("Skipping remote HGDP test due remote source error: {err}");
                true
            }
            Err(_) => {
                eprintln!("Skipping remote HGDP test: timed out while opening remote source");
                true
            }
        }
    }

    fn download_and_extract(
        client: &Client,
        url: &str,
        expected_filename: &str,
        output_dir: &Path,
    ) -> Result<PathBuf, Box<dyn Error>> {
        let response = client.get(url).send()?;
        if !response.status().is_success() {
            return Err(format!("failed to download {url}: status {}", response.status()).into());
        }

        let bytes = response.bytes()?;
        let cursor = Cursor::new(bytes.to_vec());
        let mut archive = ZipArchive::new(cursor)?;
        let mut extracted_path = None;

        for idx in 0..archive.len() {
            let mut entry = archive.by_index(idx)?;
            if !entry.is_file() {
                continue;
            }

            let enclosed = entry
                .enclosed_name()
                .ok_or_else(|| format!("archive entry has invalid name: {}", entry.name()))?
                .to_path_buf();
            let file_name = enclosed
                .file_name()
                .ok_or_else(|| format!("archive entry missing file name: {}", enclosed.display()))?
                .to_owned();
            let out_path = output_dir.join(&file_name);
            let mut out_file = File::create(&out_path)?;
            io::copy(&mut entry, &mut out_file)?;

            let matches_expected = file_name
                .to_str()
                .map(|name| name == expected_filename)
                .unwrap_or(false);
            if matches_expected {
                extracted_path = Some(out_path);
                break;
            }
        }

        extracted_path
            .ok_or_else(|| format!("{expected_filename} not found in archive {url}").into())
    }

    #[test]
    fn fit_and_project_downloaded_plink_dataset() -> Result<(), Box<dyn Error>> {
        let work_dir = tempdir()?;
        let data_dir = work_dir.path().join("data");
        fs::create_dir(&data_dir)?;

        ensure_rustls_provider();
        let client = Client::builder()
            .timeout(Duration::from_secs(120))
            .user_agent("gnomon-test/fit-and-project")
            .build()?;

        let archives = [
            (
                "https://github.com/SauersML/genomic_pca/raw/refs/heads/main/data/chr22_subset50.fam.zip",
                "chr22_subset50.fam",
            ),
            (
                "https://github.com/SauersML/genomic_pca/raw/refs/heads/main/data/chr22_subset50.bim.zip",
                "chr22_subset50.bim",
            ),
            (
                "https://github.com/SauersML/genomic_pca/raw/refs/heads/main/data/chr22_subset50.bed.zip",
                "chr22_subset50.bed",
            ),
        ];

        for (url, expected) in archives {
            download_and_extract(&client, url, expected, &data_dir)?;
        }

        let bed_path = data_dir.join("chr22_subset50.bed");
        let dataset = GenotypeDataset::open(&bed_path, None)?;

        let mut fit_source = dataset.block_source()?;
        let mut model = HwePcaModel::fit_k(&mut fit_source, TEST_COMPONENTS)?;
        model.set_variant_keys(Some(dataset.variant_keys_for_plan(&SelectionPlan::All)?));
        save_hwe_model(&dataset, &model)?;

        let outputs = run_project(&project_request(&bed_path))?;
        let (people, components) = (dataset.n_samples(), model.components());
        let scores = read_projection_scores_column_major(&outputs.scores, people, components)?;

        // The fit takes a missing call for the mean, so its scores are `Vᵀy`. The
        // projection `s` solves `(I - Σ vvᵀ) s = Vᵀy`, the sum over missing calls.
        let mut imputed = scores.clone();
        let loadings = model.variant_loadings();
        let mut source = dataset.block_source()?;
        let mut block = vec![0.0; 4096 * people];
        let mut variant = 0;
        loop {
            let filled = source.next_block_into(4096, &mut block)?;
            if filled == 0 {
                break;
            }
            for calls in block.chunks_exact(people).take(filled) {
                for person in (0..people).filter(|&person| calls[person].is_nan()) {
                    let value: f64 = (0..components)
                        .map(|axis| loadings[(variant, axis)] * scores[axis * people + person])
                        .sum();
                    for axis in 0..components {
                        imputed[axis * people + person] -= loadings[(variant, axis)] * value;
                    }
                }
                variant += 1;
            }
        }
        let fitted = model.sample_scores();
        for (at, &imputed) in imputed.iter().enumerate() {
            let (person, axis) = (at % people, at / people);
            let expected = fitted[(person, axis)];
            assert!(
                (imputed - expected).abs() <= 1e-8 * fitted.col(axis).norm_l2(),
                "person {person} PC{}: {imputed} from the projection, {expected} fitted",
                axis + 1
            );
        }
        assert!(outputs.scores_metadata.exists());
        assert_eq!(fs::read_to_string(&outputs.quality)?.lines().count(), people + 1);

        Ok(())
    }

    #[test]
    fn run_project_projects_with_structurally_missing_variants() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let train_path = dir.path().join("train.vcf");
        let project_path = dir.path().join("project.vcf");

        write_test_vcf(
            &train_path,
            &[
                "1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\t1/1",
                "1\t200\tv2\tC\tT\t.\tPASS\t.\tGT\t0/1\t1/1\t0/0",
                "1\t300\tv3\tG\tA\t.\tPASS\t.\tGT\t1/1\t0/1\t0/0",
                "1\t400\tv4\tT\tC\t.\tPASS\t.\tGT\t0/1\t0/0\t1/1",
            ],
        )?;
        write_test_vcf(
            &project_path,
            &[
                "1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0/0\t1/1\t0/1",
                "1\t200\tv2\tC\tT\t.\tPASS\t.\tGT\t0/1\t1/1\t0/0",
                "1\t250\textra\tG\tT\t.\tPASS\t.\tGT\t0/1\t0/1\t0/1",
            ],
        )?;

        let train_dataset = GenotypeDataset::open(&train_path, None)?;
        let mut fit_source = train_dataset.block_source()?;
        let mut model = HwePcaModel::fit_k(&mut fit_source, 2)?;
        let variant_keys = train_dataset.variant_keys_for_plan(&SelectionPlan::All)?;
        model.set_variant_keys(Some(variant_keys));
        let model_path = save_hwe_model(&train_dataset, &model)?;

        let projection_dataset = GenotypeDataset::open(&project_path, None)?;
        fs::copy(&model_path, projection_dataset.output_path("hwe.json"))?;

        let manifest_path = project_path
            .parent()
            .expect("project path parent")
            .join("project_outputs.json");
        run_project(&ProjectRequest {
            output_manifest: Some(manifest_path.clone()),
            ..project_request(&project_path)
        })?;

        let scores_path = projection_dataset.output_path("projection_scores.bin");
        let metadata_path = projection_dataset.output_path("projection_scores.metadata.json");
        assert!(scores_path.exists(), "projection scores should be written");
        assert!(
            metadata_path.exists(),
            "projection metadata should be written"
        );
        let manifest: serde_json::Value = serde_json::from_slice(&fs::read(&manifest_path)?)?;
        assert_eq!(
            manifest["scores"].as_str(),
            Some(scores_path.to_string_lossy().as_ref())
        );
        assert_eq!(
            manifest["scores_metadata"].as_str(),
            Some(metadata_path.to_string_lossy().as_ref())
        );
        let stored_scores = read_projection_scores_column_major(
            &scores_path,
            projection_dataset.n_samples(),
            model.components(),
        )?;
        assert_eq!(
            stored_scores.len(),
            projection_dataset.n_samples() * model.components()
        );
        assert!(
            stored_scores.iter().all(|value| value.is_finite()),
            "projected scores should be finite"
        );
        assert!(
            stored_scores.iter().any(|value| value.abs() > 0.0),
            "projected scores should carry non-zero signal"
        );

        let metadata: serde_json::Value = serde_json::from_slice(&fs::read(&metadata_path)?)?;
        assert_eq!(
            metadata["rows"].as_u64(),
            Some(projection_dataset.n_samples() as u64)
        );
        assert_eq!(metadata["cols"].as_u64(), Some(model.components() as u64));

        run_project(&project_request(&project_path))?;
        let rerun_scores = read_projection_scores_column_major(
            &scores_path,
            projection_dataset.n_samples(),
            model.components(),
        )?;
        assert_eq!(
            stored_scores, rerun_scores,
            "projection rerun should be deterministic"
        );

        Ok(())
    }

    /// One person's projection may not depend on who else was imputed with them
    /// (#2381). Imputation INFO is a statistic of the batch: minimac's R2, written
    /// here as DR2, is `Var(DS) / (2p̂(1−p̂))` over the batch's dosages, so the same
    /// dosages carry a different INFO in every batch. For a fixed set of observed
    /// markers the projection is linear in the genotypes, so the dosage
    /// `E[g | data]` projects to `E[projection | data]` with no weight: a person's
    /// scores are `Vᵀy` of their own standardized dosages in whatever batch they
    /// arrive, and a training person's are the scores the fit gave them.
    #[test]
    fn run_project_scores_a_person_the_same_in_every_imputation_batch() -> Result<(), Box<dyn Error>>
    {
        const TRAIN: [[usize; 6]; 8] = [
            [0, 0, 1, 2, 2, 1],
            [1, 0, 0, 1, 2, 2],
            [2, 1, 0, 0, 1, 2],
            [0, 1, 2, 1, 0, 2],
            [2, 2, 1, 0, 0, 1],
            [1, 2, 2, 1, 0, 0],
            [0, 1, 1, 2, 1, 0],
            [2, 1, 0, 1, 2, 1],
        ];
        // Every dosage is a multiple of 1/16, exact in f32 and f64 alike, so the
        // reference below sees the values the reader decodes.
        const TARGET: [f64; 8] = [0.125, 1.875, 0.9375, 0.375, 1.625, 1.0625, 0.1875, 1.3125];
        const CALLS: [&str; 3] = ["0/0", "0/1", "1/1"];
        let dir = tempdir()?;

        let mut train = String::from(
            "##fileformat=VCFv4.2\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for sample in 0..TRAIN[0].len() {
            train.push_str(&format!("\tR{sample}"));
        }
        train.push('\n');
        for (variant, calls) in TRAIN.iter().enumerate() {
            train.push_str(&format!(
                "1\t{}\tv{variant}\tA\tG\t.\tPASS\t.\tGT",
                100 * (variant + 1)
            ));
            for &call in calls {
                train.push_str(&format!("\t{}", CALLS[call]));
            }
            train.push('\n');
        }
        let train_path = dir.path().join("train.vcf");
        fs::write(&train_path, train)?;
        let train_dataset = GenotypeDataset::open(&train_path, None)?;
        let mut fit_source = train_dataset.block_source()?;
        let mut model = HwePcaModel::fit_k(&mut fit_source, 2)?;
        model.set_variant_keys(Some(
            train_dataset.variant_keys_for_plan(&SelectionPlan::All)?,
        ));
        let model_path = save_hwe_model(&train_dataset, &model)?;
        let components = model.components();

        // `Vᵀy` for one person's dosages, and how far two evaluations of it may
        // lie apart. Each score is an m-term sum of y_j·V_jk, y_j = (d_j − 2p_j)/σ_j:
        // two operations standardize, one multiplies and m − 1 add, so an
        // evaluation in any order is within γ_{m+2}·Σ_j|y_j·V_jk| of the exact sum
        // (Higham, Accuracy and Stability of Numerical Algorithms, §3.1) and two
        // evaluations are within twice that. A fully observed person's system is
        // VᵀV = I, so no solve follows the sum.
        assert!(
            model.ld().is_none(),
            "the reference below carries no LD weights"
        );
        let frequencies = model.scaler().allele_frequencies();
        let scales = model.scaler().variant_scales();
        let loadings = model.variant_loadings();
        let unit_roundoff = f64::EPSILON / 2.0;
        let terms = (TARGET.len() + 2) as f64;
        let gamma = terms * unit_roundoff / (1.0 - terms * unit_roundoff);
        let reference = |dosages: &[f64; 8]| -> (Vec<f64>, Vec<f64>) {
            (0..components)
                .map(|k| {
                    let (sum, magnitude) =
                        (0..dosages.len()).fold((0.0f64, 0.0f64), |(sum, magnitude), j| {
                            let term =
                                (dosages[j] - 2.0 * frequencies[j]) / scales[j] * loadings[(j, k)];
                            (sum + term, magnitude + term.abs())
                        });
                    (sum, 2.0 * gamma * magnitude)
                })
                .unzip()
        };

        // One batch's VCF: every person's DS beside its best-guess GT and, with
        // `with_info`, each variant's DR2 computed over this batch.
        let write_batch =
            |name: &str, people: &[[f64; 8]], with_info: bool| -> Result<PathBuf, Box<dyn Error>> {
                let mut text = String::from(
                    "##fileformat=VCFv4.2\n\
                 ##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Imputation quality\">\n\
                 ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                 ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n\
                 #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
                );
                for person in 0..people.len() {
                    text.push_str(&format!("\tP{person}"));
                }
                text.push('\n');
                for variant in 0..TARGET.len() {
                    let dosages: Vec<f64> = people.iter().map(|person| person[variant]).collect();
                    let n = dosages.len() as f64;
                    let mean = dosages.iter().sum::<f64>() / n;
                    let variance = dosages.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n;
                    let p = mean / 2.0;
                    let r2 = (variance / (2.0 * p * (1.0 - p))).min(1.0);
                    let info = if with_info {
                        format!("DR2={r2:.4}")
                    } else {
                        ".".to_string()
                    };
                    text.push_str(&format!(
                        "1\t{}\tv{variant}\tA\tG\t.\tPASS\t{info}\tGT:DS",
                        100 * (variant + 1)
                    ));
                    for dosage in dosages {
                        text.push_str(&format!("\t{}:{dosage}", CALLS[dosage.round() as usize]));
                    }
                    text.push('\n');
                }
                let path = dir.path().join(name);
                fs::write(&path, text)?;
                Ok(path)
            };

        // Projects one batch holding TARGET at `row` among `mates` through the
        // `project` command, and returns TARGET's scores.
        let project_batch = |name: &str,
                             mates: &[[f64; 8]],
                             row: usize,
                             with_info: bool|
         -> Result<Vec<f64>, Box<dyn Error>> {
            let mut people = mates.to_vec();
            people.insert(row, TARGET);
            let path = write_batch(name, &people, with_info)?;
            let dataset = GenotypeDataset::open(&path, None)?;
            fs::copy(&model_path, dataset.output_path("hwe.json"))?;
            run_project(&project_request(&path))?;
            let scores = read_projection_scores_column_major(
                &dataset.output_path("projection_scores.bin"),
                people.len(),
                components,
            )?;
            Ok((0..components)
                .map(|k| scores[k * people.len() + row])
                .collect())
        };

        // Every comparison is printed before any is judged, so a failure shows
        // the whole pattern rather than its first entry.
        let mut violations = Vec::new();
        let (target_reference, target_bound) = reference(&TARGET);
        assert!(
            target_reference.iter().any(|score| score.abs() > 0.0),
            "the person must carry a real projection: {target_reference:?}"
        );
        for (label, scores) in [
            (
                "batch A",
                project_batch(
                    "batch_a.vcf",
                    &[
                        [1.875, 0.125, 1.25, 1.6875, 0.3125, 0.1875, 1.8125, 0.625],
                        [0.8125, 1.125, 0.0625, 1.875, 0.875, 1.625, 0.375, 1.9375],
                    ],
                    0,
                    true,
                )?,
            ),
            (
                "batch B",
                project_batch(
                    "batch_b.vcf",
                    &[
                        [1.0, 0.3125, 1.875, 0.125, 1.1875, 0.6875, 1.125, 0.25],
                        [0.1875, 1.6875, 0.625, 1.3125, 1.875, 0.125, 0.875, 1.375],
                        [1.625, 0.875, 1.375, 0.8125, 0.0625, 1.875, 0.3125, 1.0],
                    ],
                    2,
                    true,
                )?,
            ),
            (
                "alone without INFO",
                project_batch("alone.vcf", &[], 0, false)?,
            ),
        ] {
            for k in 0..components {
                let moved = (scores[k] - target_reference[k]).abs();
                let line = format!(
                    "{label} PC{}: |score - Vᵀy| = {moved:e}, bound {:e}",
                    k + 1,
                    target_bound[k]
                );
                eprintln!("{line}");
                if !(moved <= target_bound[k]) {
                    violations.push(line);
                }
            }
        }

        // The training cohort itself as one imputed batch, its dosages its calls:
        // every person must get Vᵀy, the score the fit gave them.
        let train_people: Vec<[f64; 8]> = (0..TRAIN[0].len())
            .map(|person| std::array::from_fn(|variant| TRAIN[variant][person] as f64))
            .collect();
        let path = write_batch("train_imputed.vcf", &train_people, true)?;
        let outputs = run_project(&ProjectRequest {
            model: Some(model_path.to_string_lossy().into_owned()),
            ..project_request(&path)
        })?;
        let scores = read_projection_scores_column_major(
            &outputs.scores,
            train_people.len(),
            components,
        )?;
        let mut fit_disagreement = 0.0f64;
        for (person, dosages) in train_people.iter().enumerate() {
            let (expected, bound) = reference(dosages);
            for k in 0..components {
                let moved = (scores[k * train_people.len() + person] - expected[k]).abs();
                let line = format!(
                    "training person {person} PC{}: |score - Vᵀy| = {moved:e}, bound {:e}",
                    k + 1,
                    bound[k]
                );
                eprintln!("{line}");
                if !(moved <= bound[k]) {
                    violations.push(line);
                }
                fit_disagreement =
                    fit_disagreement.max((expected[k] - model.sample_scores()[(person, k)]).abs());
            }
        }
        eprintln!("training cohort: max |Vᵀy - fitted score| = {fit_disagreement:e}");
        assert!(violations.is_empty(), "{}", violations.join("\n"));

        Ok(())
    }

    const HGDP_CHR20_BCF: &str = "gs://gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2/\
         hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5.bcf";
    const HGDP_FULL_DATASET: &str =
        "gs://gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2/";

    /// Finds an executable named `name` beneath a cargo profile directory.
    ///
    /// Cargo has placed built binaries directly in `<profile>/` and, on newer
    /// toolchains, under `<profile>/build/<pkg>/<hash>/out/`. Checking both
    /// keeps this working across layouts; the file must actually be executable,
    /// since the profile root can also hold same-named metadata stubs.
    fn find_executable(profile_dir: &Path, name: &str) -> Option<PathBuf> {
        fn is_executable(path: &Path) -> bool {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::metadata(path)
                    .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                    .unwrap_or(false)
            }
            #[cfg(not(unix))]
            {
                path.is_file()
            }
        }

        let direct = profile_dir.join(name);
        if is_executable(&direct) {
            return Some(direct);
        }

        let build_dir = profile_dir.join("build");
        let packages = std::fs::read_dir(&build_dir).ok()?;
        let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
        for package in packages.flatten() {
            let Ok(hashes) = std::fs::read_dir(package.path()) else {
                continue;
            };
            for hash in hashes.flatten() {
                let candidate = hash.path().join("out").join(name);
                if !is_executable(&candidate) {
                    continue;
                }
                let mtime = std::fs::metadata(&candidate)
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                if newest.as_ref().is_none_or(|(best, _)| mtime >= *best) {
                    newest = Some((mtime, candidate));
                }
            }
        }
        newest.map(|(_, path)| path)
    }

    fn gnomon_binary_path() -> Result<PathBuf, Box<dyn Error>> {
        use std::env;

        let current_exe = env::current_exe()?;

        // Find `<target>/<profile>` by walking up until the parent directory is
        // the cargo target directory. A fixed number of hops does not identify
        // it: the test binary has lived at `<profile>/deps/<bin>` and, on newer
        // toolchains, at `<profile>/build/<pkg>/<hash>/out/<bin>`. Counting hops
        // picked the hash directory up as the profile name and produced
        // `error: profile <hash> is not defined`.
        let binary_dir = current_exe
            .ancestors()
            .find(|dir| {
                dir.parent()
                    .and_then(|parent| parent.file_name())
                    .is_some_and(|name| name == "target")
            })
            .ok_or_else(|| "unable to determine cargo target directory")?;

        let binary_name = format!("gnomon{}", env::consts::EXE_SUFFIX);
        if let Some(existing) = find_executable(binary_dir, &binary_name) {
            return Ok(existing);
        }

        let target_dir = binary_dir
            .parent()
            .ok_or_else(|| "unable to determine cargo target directory")?;
        let workspace_root = target_dir
            .parent()
            .ok_or_else(|| "unable to determine workspace root for cargo build")?;

        let profile = binary_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| "unable to determine cargo profile")?;

        let mut build_cmd = Command::new("cargo");
        build_cmd
            .arg("build")
            .arg("--bin")
            .arg("gnomon")
            .current_dir(workspace_root);

        match profile {
            "debug" => {}
            "release" => {
                build_cmd.arg("--release");
            }
            other => {
                build_cmd.arg("--profile").arg(other);
            }
        }

        let output = build_cmd
            .output()
            .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;

        if !output.status.success() {
            return Err(format!(
                "failed to build gnomon binary: status={:?} stdout={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }

        if let Some(built) = find_executable(binary_dir, &binary_name) {
            Ok(built)
        } else {
            Err(format!(
                "gnomon binary '{binary_name}' not found under {}",
                binary_dir.display()
            )
            .into())
        }
    }

    /// The first `count` variants of the remote cohort, and everyone's copies of each, for which no
    /// more than a tenth of the file is read.
    fn first_variants(count: usize) -> Result<(Vec<VariantKey>, Vec<f64>), Box<dyn Error>> {
        let dataset = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None)?;
        let people = dataset.n_samples();
        let mut source = dataset.block_source()?;
        let (mut keys, mut copies) = (Vec::new(), vec![0.0; people * count]);
        while keys.len() < count {
            let filled = source.next_block_into(count - keys.len(), &mut copies[people * keys.len()..])?;
            if filled == 0 {
                break;
            }
            keys.extend_from_slice(source.block_variant_keys().ok_or("a block without keys")?);
        }
        copies.truncate(people * keys.len());
        let (read, whole) = source.progress_bytes().ok_or("a file without progress")?;
        let whole = whole.ok_or("a remote file of unknown length")?;
        assert!(0 < read && read < whole / 10, "{read} of {whole} bytes read for {} variants", keys.len());
        Ok((keys, copies))
    }

    #[test]
    fn the_first_variants_of_a_remote_bcf_are_read() -> Result<(), Box<dyn Error>> {
        if should_skip_remote_variant_test() {
            return Ok(());
        }
        let (keys, copies) = first_variants(MANUAL_VARIANT_TARGET)?;
        assert_eq!(keys.len(), MANUAL_VARIANT_TARGET);
        assert!(keys.iter().all(|key| key.chromosome == "20"), "{keys:?}");
        assert!(keys.windows(2).all(|pair| pair[0].position <= pair[1].position), "{keys:?}");
        assert!(copies.iter().all(|copies| copies.is_nan() || [0.0, 1.0, 2.0].contains(copies)));
        assert!(copies.iter().any(|copies| *copies > 0.0), "nobody has an ALT");
        Ok(())
    }

    #[test]
    fn cli_fit_and_project_full_hgdp_dataset() -> Result<(), Box<dyn Error>> {
        if should_skip_remote_variant_test() {
            return Ok(());
        }
        let binary = gnomon_binary_path()?;

        let fit_output = Command::new(&binary)
            .arg("fit")
            .arg(HGDP_FULL_DATASET)
            .arg("--list")
            .arg(HGDP_REMOTE_VARIANT_LIST)
            .arg("--components")
            .arg(TEST_COMPONENTS.to_string())
            .output()
            .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;

        assert!(
            fit_output.status.success(),
            "`gnomon fit` failed: status={:?}\nstdout={}\nstderr={}",
            fit_output.status,
            String::from_utf8_lossy(&fit_output.stdout),
            String::from_utf8_lossy(&fit_output.stderr)
        );

        let project_output = Command::new(&binary)
            .arg("project")
            .arg(HGDP_FULL_DATASET)
            .output()
            .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;

        assert!(
            project_output.status.success(),
            "`gnomon project` failed: status={:?}\nstdout={}\nstderr={}",
            project_output.status,
            String::from_utf8_lossy(&project_output.stdout),
            String::from_utf8_lossy(&project_output.stderr)
        );

        Ok(())
    }

    fn run_fit_and_project_hgdp_chr20(variant_list: Option<&Path>) -> Result<(), Box<dyn Error>> {
        if should_skip_remote_variant_test() {
            return Ok(());
        }
        let dataset = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None)
            .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;
        let n_samples = dataset.n_samples();
        assert!(n_samples >= 3, "expected at least three samples for PCA");
        assert_eq!(dataset.samples().len(), n_samples);

        let mut selection: Option<VariantSelection> = None;
        let expected_variants: Option<usize> = if let Some(list_path) = variant_list {
            let filter = VariantFilter::from_file(list_path).map_err(|err| {
                let message = format!(
                    "failed to load variant list {}: {err:?}",
                    list_path.display()
                );
                Box::<dyn Error>::from(message)
            })?;
            let chosen = dataset
                .select_variants(&filter)
                .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;
            assert!(
                !chosen.indices.is_empty(),
                "variant list {} did not match any variants in the dataset",
                list_path.display()
            );
            selection = Some(chosen);
            selection.as_ref().map(|sel| sel.indices.len())
        } else {
            dataset.variant_count_hint().or_else(|| {
                let count = dataset.n_variants();
                if count > 0 { Some(count) } else { None }
            })
        };

        if let Some(expected) = expected_variants {
            assert!(expected > 0, "expected at least one variant in dataset");
        }

        let mut model = {
            let mut train_source = dataset
                .block_source_with_selection(selection.as_ref().map(|sel| sel.indices.as_slice()))
                .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;
            let mut model = HwePcaModel::fit_k(&mut train_source, TEST_COMPONENTS)
                .map_err(|err| -> Box<dyn Error> { Box::new(err) })?;
            if let Some(sel) = &selection {
                model.set_variant_keys(Some(sel.keys.clone()));
            }
            model
        };

        assert_eq!(model.n_samples(), n_samples);
        let observed_variants = model.n_variants();
        assert!(
            observed_variants > 0,
            "expected at least one variant in dataset"
        );
        if let Some(expected) = expected_variants {
            assert_eq!(observed_variants, expected);
        } else if variant_list.is_none() {
            if let Some(inferred) = dataset.variant_count_hint() {
                assert_eq!(observed_variants, inferred);
            }
        }
        assert!(model.components() > 0);
        assert_eq!(model.explained_variance().len(), model.components());
        assert!(
            model
                .explained_variance()
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
        assert!(
            model
                .singular_values()
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );

        let variance_ratios = model.explained_variance_ratio();
        assert_eq!(variance_ratios.len(), model.components());
        let variance_ratio_sum: f64 = variance_ratios.iter().copied().sum();
        assert!(
            variance_ratio_sum <= 1.0 + 1e-9,
            "explained variance ratios must sum to at most 1 (observed {variance_ratio_sum})"
        );

        if selection.is_none() {
            model.set_variant_keys(Some(dataset.variant_keys_for_plan(&SelectionPlan::All)?));
        }
        let work_dir = tempdir()?;
        let model_path = work_dir.path().join("model.json");
        save_hwe_model_at(&model_path, &model)?;
        let outputs = run_project(&ProjectRequest {
            model: Some(model_path.to_string_lossy().into_owned()),
            scores_path: Some(work_dir.path().join("projection_scores.bin")),
            ..project_request(dataset.data_path())
        })?;
        let scores =
            read_projection_scores_column_major(&outputs.scores, n_samples, model.components())?;
        assert!(
            scores.iter().all(|score| score.is_finite()),
            "every projected score should be finite"
        );

        if let Some(sel) = &selection {
            if let Some(keys) = model.variant_keys() {
                assert_eq!(keys.len(), sel.indices.len());
            }
        }

        Ok(())
    }

    #[test]
    fn fit_and_project_hgdp_chr20() -> Result<(), Box<dyn Error>> {
        run_fit_and_project_hgdp_chr20(None)
    }

    #[test]
    fn fit_and_project_full_hgdp_chr20_with_manual_variant_list() -> Result<(), Box<dyn Error>> {
        if should_skip_remote_variant_test() {
            return Ok(());
        }
        let (keys, _) = first_variants(MANUAL_VARIANT_TARGET)?;
        assert_eq!(
            keys.len(),
            MANUAL_VARIANT_TARGET,
            "expected to collect the configured number of variants from HGDP chr20 dataset"
        );

        let mut temp_file = NamedTempFile::new()?;
        writeln!(temp_file, "chrom\tpos")?;
        for key in keys.into_iter().take(MANUAL_VARIANT_TARGET) {
            writeln!(temp_file, "{}\t{}", key.chromosome, key.position)?;
        }
        temp_file.flush()?;

        run_fit_and_project_hgdp_chr20(Some(temp_file.path()))
    }

    #[test]
    fn fit_and_project_hgdp_chr20_with_remote_variant_list() -> Result<(), Box<dyn Error>> {
        run_fit_and_project_hgdp_chr20(Some(Path::new(HGDP_REMOTE_VARIANT_LIST)))
    }
}

/// `--ld` without `--markers` on every genotype source form. The default marker
/// budget must never make a fit fail where the source cannot honour it.
#[cfg(test)]
mod ld_marker_budget_tests {
    use super::tests::project_request;
    use super::{
        LD_DEFAULT_MARKER_BUDGET, MapCommand, MapDriverError, ProjectRequest,
        effective_marker_budget, prefixed_path, run, run_project,
    };
    use crate::adapt_plink2::GenomeBuild;
    use crate::map::fit::{HwePcaModel, LdWindow, VariantBlockSource};
    use crate::map::io::{GenotypeDataset, SelectionPlan};
    use crate::map::variant_filter::{VariantFilter, VariantKey};
    use std::fmt::Write as _;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    const SAMPLES: usize = 40;
    const VARIANTS: usize = 200;
    const SPACING_BP: u64 = 10_000;

    /// A deterministic draw in 0..100 for one allele of one sample at one variant.
    fn draw(sample: usize, variant: usize, allele: usize) -> u64 {
        let mut x = ((sample as u64) << 32) ^ ((variant as u64) << 4) ^ allele as u64;
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) % 100
    }

    /// Alternate-allele count in a two-population cohort. The allele frequency is
    /// 0.8 in one population and 0.2 in the other, and which is which varies by
    /// variant, so the fit has real structure to find.
    fn dosage(sample: usize, variant: usize) -> u8 {
        let frequency = if (sample % 2 == 0) == (variant % 3 == 0) {
            80
        } else {
            20
        };
        (0..2)
            .filter(|&allele| draw(sample, variant, allele) < frequency)
            .count() as u8
    }

    fn position(variant: usize) -> u64 {
        SPACING_BP * (variant as u64 + 1)
    }

    /// A variant's chromosome, and everyone's count of its G allele.
    type Variant = (&'static str, Vec<u8>);

    fn two_populations() -> Vec<Variant> {
        let counts = |variant: usize| -> Vec<u8> {
            (0..SAMPLES).map(|sample| dosage(sample, variant)).collect()
        };
        (0..VARIANTS)
            .map(|variant| ("1", counts(variant)))
            .collect()
    }

    /// One population, in which every second person is a man. He has one X, so
    /// half a woman's count there, and as many variants are on X as on chromosome 1.
    fn men_and_women() -> Vec<Variant> {
        let counts = |variant: usize, copies_of_men: usize| -> Vec<u8> {
            (0..SAMPLES)
                .map(|sample| {
                    let copies = if sample % 2 == 1 { copies_of_men } else { 2 };
                    (0..copies)
                        .filter(|&copy| draw(sample, variant, copy) < 50)
                        .count() as u8
                })
                .collect()
        };
        let autosomal = (0..VARIANTS).map(|variant| ("1", counts(variant, 2)));
        let on_x = (VARIANTS..2 * VARIANTS).map(|variant| ("X", counts(variant, 1)));
        autosomal.chain(on_x).collect()
    }

    fn vcf_text(variants: &[Variant]) -> String {
        let mut text = String::from("##fileformat=VCFv4.2\n##contig=<ID=1>\n##contig=<ID=X>\n");
        text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for sample in 0..SAMPLES {
            write!(text, "\tS{sample}").unwrap();
        }
        text.push('\n');
        for (variant, (chromosome, counts)) in variants.iter().enumerate() {
            write!(
                text,
                "{chromosome}\t{}\trs{variant}\tA\tG\t.\tPASS\t.\tGT",
                position(variant)
            )
            .unwrap();
            for count in counts {
                let genotype = match count {
                    0 => "0/0",
                    1 => "0/1",
                    _ => "1/1",
                };
                write!(text, "\t{genotype}").unwrap();
            }
            text.push('\n');
        }
        text
    }

    /// Every other variant, as `chrom pos` lines.
    fn write_variant_list(dir: &Path) -> PathBuf {
        let path = dir.join("every_other.list");
        let mut text = String::from("chrom\tpos\n");
        for variant in (0..VARIANTS).step_by(2) {
            writeln!(text, "1\t{}", position(variant)).unwrap();
        }
        fs::write(&path, text).unwrap();
        path
    }

    fn write_plink_fileset(dir: &Path, variants: &[Variant]) -> PathBuf {
        let prefix = dir.join("cohort");
        let mut bed = vec![0x6c, 0x1b, 0x01];
        let mut bim = String::new();
        for (variant, (chromosome, counts)) in variants.iter().enumerate() {
            let position = position(variant);
            writeln!(bim, "{chromosome}\trs{variant}\t0\t{position}\tG\tA").unwrap();
            let mut packed = vec![0u8; SAMPLES.div_ceil(4)];
            for (sample, count) in counts.iter().enumerate() {
                // Two-bit codes counting the first allele: 00 two copies, 10 one, 11 none.
                let code: u8 = match count {
                    2 => 0b00,
                    1 => 0b10,
                    _ => 0b11,
                };
                packed[sample / 4] |= code << (2 * (sample % 4));
            }
            bed.extend_from_slice(&packed);
        }
        let fam: String = (0..SAMPLES)
            .map(|sample| format!("F{sample}\tS{sample}\t0\t0\t0\t-9\n"))
            .collect();
        fs::write(prefix.with_extension("bed"), bed).unwrap();
        fs::write(prefix.with_extension("bim"), bim).unwrap();
        fs::write(prefix.with_extension("fam"), fam).unwrap();
        prefix.with_extension("bed")
    }

    /// Runs `gnomon fit --ld --bp-window <window_bp> --components 2` and returns the
    /// model path.
    fn ld_fit(
        genotype_path: PathBuf,
        genome_build: Option<GenomeBuild>,
        variant_list: Option<PathBuf>,
        markers: Option<usize>,
        window_bp: u64,
        out_dir: &Path,
    ) -> Result<PathBuf, MapDriverError> {
        let prefix = out_dir.join("fit");
        run(MapCommand::Fit {
            genotype_path,
            genome_build,
            output_prefix: Some(prefix.clone()),
            variant_list,
            all_chromosomes: false,
            keep: None,
            markers,
            components: 2,
            threads: None,
            allow_unconverged: true,
            max_passes: None,
            maf: None,
            geno: None,
            mind: None,
            ld: Some(LdWindow::BasePairs(window_bp)),
        })?;
        Ok(prefixed_path(&prefix, "hwe.json"))
    }

    /// Serves `object` at `/name`: HEAD, a whole-object GET, and a `Range: bytes=`
    /// GET, over any number of keep-alive connections.
    fn serve_http_object(object: Vec<u8>, name: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/{name}", listener.local_addr().unwrap());
        let object = Arc::new(object);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let object = Arc::clone(&object);
                std::thread::spawn(move || serve_connection(stream, &object));
            }
        });
        url
    }

    fn serve_connection(stream: TcpStream, object: &[u8]) {
        let Ok(mut writer) = stream.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(stream);
        let last = object.len().saturating_sub(1);
        loop {
            let mut request = String::new();
            if reader.read_line(&mut request).unwrap_or(0) == 0 {
                return;
            }
            let mut range = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                if line == "\r\n" {
                    break;
                }
                if let Some(bounds) = line.to_ascii_lowercase().strip_prefix("range: bytes=")
                    && let Some((start, end)) = bounds.trim().split_once('-')
                {
                    let end = end.parse().unwrap_or(last).min(last);
                    range = Some((start.parse().unwrap_or(0).min(end), end));
                }
            }
            let len = object.len();
            let (head, body) = if request.starts_with("HEAD") {
                (
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n"),
                    &object[..0],
                )
            } else if let Some((start, end)) = range {
                (
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{len}\r\nContent-Length: {}\r\n\r\n",
                        end - start + 1
                    ),
                    &object[start..=end],
                )
            } else {
                (
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n"),
                    object,
                )
            };
            if writer
                .write_all(head.as_bytes())
                .and_then(|()| writer.write_all(body))
                .is_err()
            {
                return;
            }
        }
    }

    #[test]
    fn ld_without_markers_budgets_only_indexed_sources() {
        let by_keys = SelectionPlan::ByKeys(Arc::new(VariantFilter::from_keys([VariantKey::new(
            "1", 100,
        )])));
        let all = SelectionPlan::All;
        assert_eq!(
            effective_marker_budget(None, true, true, &all),
            Some(LD_DEFAULT_MARKER_BUDGET)
        );
        assert_eq!(effective_marker_budget(None, true, false, &all), None);
        assert_eq!(effective_marker_budget(None, true, false, &by_keys), None);
        assert_eq!(effective_marker_budget(None, false, true, &all), None);
        // An explicit budget always stands; thinning refuses it where it cannot apply.
        assert_eq!(
            effective_marker_budget(Some(500), true, false, &by_keys),
            Some(500)
        );
        assert_eq!(
            effective_marker_budget(Some(500), false, true, &all),
            Some(500)
        );
    }

    #[test]
    fn ld_fit_without_markers_succeeds_on_a_streamed_vcf_with_a_variant_list() {
        let dir = tempfile::tempdir().unwrap();
        let vcf = dir.path().join("cohort.vcf");
        fs::write(&vcf, vcf_text(&two_populations())).unwrap();
        let list = write_variant_list(dir.path());
        let model = ld_fit(vcf, None, Some(list), None, 50_000, dir.path())
            .expect("a streamed VCF with --list and --ld must fit");
        assert!(model.is_file(), "no model at {}", model.display());
    }

    #[test]
    fn ld_fit_without_markers_succeeds_on_a_remote_vcf_with_a_variant_list() {
        let dir = tempfile::tempdir().unwrap();
        let url = serve_http_object(vcf_text(&two_populations()).into_bytes(), "cohort.vcf");
        let list = write_variant_list(dir.path());
        let model = ld_fit(
            PathBuf::from(url),
            None,
            Some(list),
            None,
            50_000,
            dir.path(),
        )
        .expect("a remote VCF with --list and --ld must fit");
        assert!(model.is_file(), "no model at {}", model.display());
    }

    #[test]
    fn ld_fit_without_markers_succeeds_on_a_plink_fileset() {
        let dir = tempfile::tempdir().unwrap();
        let bed = write_plink_fileset(dir.path(), &two_populations());
        let model = ld_fit(bed, None, None, None, 50_000, dir.path())
            .expect("a PLINK fileset with --ld must fit");
        assert!(model.is_file(), "no model at {}", model.display());
    }

    #[test]
    fn ld_fit_without_markers_succeeds_on_a_pgen_fileset() {
        let dir = tempfile::tempdir().unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
        for extension in ["pgen", "pvar", "psam"] {
            let name = format!("ld_p.{extension}");
            fs::copy(fixtures.join(&name), dir.path().join(&name)).unwrap();
        }
        let build = GenomeBuild::parse("38").expect("build");
        let model = ld_fit(
            dir.path().join("ld_p.pgen"),
            Some(build),
            None,
            None,
            1_000,
            dir.path(),
        )
        .expect("a PGEN fileset with --ld must fit");
        assert!(model.is_file(), "no model at {}", model.display());
    }

    /// A PGEN projects bit for bit like the BED it was converted from: its decoded rows
    /// are compacted for the packed hard-call kernels a BED's mapping reaches, instead of
    /// being decoded to f64 for the dense path (gnomon#2375).
    #[test]
    fn a_pgen_projects_bit_for_bit_like_the_bed_it_was_converted_from() {
        let dir = tempfile::tempdir().unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
        for name in [
            "ld.bed",
            "ld.bim",
            "ld.fam",
            "ld_p.pgen",
            "ld_p.pvar",
            "ld_p.psam",
        ] {
            fs::copy(fixtures.join(name), dir.path().join(name)).unwrap();
        }
        let build = GenomeBuild::parse("38").expect("build");
        let bed = dir.path().join("ld.bed");
        let pgen = dir.path().join("ld_p.pgen");

        let dataset = GenotypeDataset::open(&pgen, Some(build)).expect("open the PGEN");
        let mut source = dataset.block_source().expect("PGEN block source");
        assert!(
            source.hard_call_packed().is_some(),
            "a PGEN's rows reach the packed hard-call kernels"
        );

        plain_fit(bed.clone(), None).expect("fit on the BED");
        fs::copy(
            dir.path().join("ld.hwe.json"),
            dir.path().join("ld_p.hwe.json"),
        )
        .unwrap();
        let project = |genotypes: &Path, name: &str| {
            let scores = dir.path().join(name);
            run_project(&ProjectRequest {
                genome_build: Some(build),
                scores_path: Some(scores.clone()),
                ..project_request(genotypes)
            })
            .expect("project");
            fs::read(scores).unwrap()
        };
        let from_bed = project(&bed, "from_bed");
        let from_pgen = project(&pgen, "from_pgen");
        assert_eq!(from_pgen, from_bed);
    }

    #[test]
    fn explicit_markers_on_a_streamed_vcf_with_a_variant_list_are_still_refused() {
        let dir = tempfile::tempdir().unwrap();
        let vcf = dir.path().join("cohort.vcf");
        fs::write(&vcf, vcf_text(&two_populations())).unwrap();
        let list = write_variant_list(dir.path());
        let error = ld_fit(vcf, None, Some(list), Some(50), 50_000, dir.path())
            .expect_err("an explicit budget cannot apply to a stream");
        assert!(matches!(
            &error,
            MapDriverError::InvalidState(message)
                if message.contains("--markers needs an indexed genotype source")
        ));
    }

    fn plain_fit(
        genotype_path: PathBuf,
        output_prefix: Option<PathBuf>,
    ) -> Result<PathBuf, MapDriverError> {
        fit_on(genotype_path, output_prefix, None, false, None)
    }

    fn fit_on(
        genotype_path: PathBuf,
        output_prefix: Option<PathBuf>,
        variant_list: Option<PathBuf>,
        all_chromosomes: bool,
        mind: Option<f64>,
    ) -> Result<PathBuf, MapDriverError> {
        run(MapCommand::Fit {
            genotype_path,
            genome_build: None,
            output_prefix,
            variant_list,
            all_chromosomes,
            keep: None,
            markers: None,
            components: 2,
            threads: None,
            allow_unconverged: true,
            max_passes: None,
            maf: None,
            geno: None,
            mind,
            ld: None,
        })
    }

    /// The X variants of a cohort without populations give it a component that is
    /// its members' sex. A fit has them only when it is asked for all chromosomes,
    /// also where a list names them, and whatever the format.
    #[test]
    fn x_makes_a_sex_component_only_with_all_chromosomes() {
        let dir = tempfile::tempdir().unwrap();
        let cohort = men_and_women();
        let bed = write_plink_fileset(dir.path(), &cohort);
        let vcf = dir.path().join("cohort.vcf");
        fs::write(&vcf, vcf_text(&cohort)).unwrap();
        let list_of = |name: &str, first: usize| {
            let path = dir.path().join(name);
            let sites: String = (first..cohort.len())
                .map(|variant| format!("{}\t{}\n", cohort[variant].0, position(variant)))
                .collect();
            fs::write(&path, sites).unwrap();
            path
        };
        let everything = list_of("everything.list", 0);
        let only_x = list_of("only_x.list", VARIANTS);

        for (format, genotypes) in [("bed", bed), ("vcf", vcf)] {
            for list in [None, Some(everything.clone())] {
                for (all_chromosomes, variants) in [(false, VARIANTS), (true, 2 * VARIANTS)] {
                    let case = format!("{format}_{}_{all_chromosomes}", list.is_some());
                    let prefix = dir.path().join(&case);
                    let model = fit_on(
                        genotypes.clone(),
                        Some(prefix.clone()),
                        list.clone(),
                        all_chromosomes,
                        None,
                    )
                    .expect("fit");
                    let model: HwePcaModel =
                        serde_json::from_slice(&fs::read(model).unwrap()).unwrap();
                    let keys = model.variant_keys().expect("variant keys");
                    let on_x = keys.iter().filter(|key| key.chromosome == "X").count();
                    assert_eq!(
                        (keys.len(), on_x),
                        (variants, variants - VARIANTS),
                        "{case}"
                    );

                    let first = super::tests::read_projection_scores_column_major(
                        &prefixed_path(&prefix, "hwe_scores.bin"),
                        SAMPLES,
                        1,
                    )
                    .unwrap();
                    // Scores add up to zero, so this is the correlation with sex.
                    let between: f64 = first
                        .iter()
                        .enumerate()
                        .map(|(sample, score)| if sample % 2 == 1 { *score } else { -score })
                        .sum();
                    let norm = first.iter().map(|score| score * score).sum::<f64>().sqrt();
                    let correlation = (between / (norm * (SAMPLES as f64).sqrt())).abs();
                    if all_chromosomes {
                        assert!(correlation > 0.9, "{case}: {correlation}");
                    } else {
                        assert!(correlation < 0.5, "{case}: {correlation}");
                    }
                }
            }
            let error = fit_on(genotypes, None, Some(only_x.clone()), false, None)
                .expect_err("a list without autosomal variants")
                .to_string();
            assert!(error.contains("on X, for example"), "{error}");
        }
    }

    /// A file whose chromosome names are not known is refused by what it calls them,
    /// whichever pass over it comes first.
    #[test]
    fn a_fit_without_autosomes_names_a_chromosome_it_found() {
        let dir = tempfile::tempdir().unwrap();
        let named = |(_, counts): Variant| ("NC_000001.11", counts);
        let cohort: Vec<Variant> = two_populations().into_iter().map(named).collect();
        let bed = write_plink_fileset(dir.path(), &cohort);
        let vcf = dir.path().join("cohort.vcf");
        fs::write(&vcf, vcf_text(&cohort)).unwrap();
        for genotypes in [bed, vcf] {
            for mind in [None, Some(0.5)] {
                let error = fit_on(genotypes.clone(), None, None, false, mind)
                    .expect_err("no autosomes")
                    .to_string();
                assert!(error.contains("on NC_000001.11, for example"), "{error}");
                assert!(error.contains("--all-chromosomes"), "{error}");
            }
            fit_on(genotypes, None, None, true, None).expect("all chromosomes");
        }
    }

    #[cfg(unix)]
    fn set_read_only(dir: &Path, read_only: bool) {
        use std::os::unix::fs::PermissionsExt;
        let mode = if read_only { 0o555 } else { 0o755 };
        fs::set_permissions(dir, fs::Permissions::from_mode(mode)).unwrap();
    }

    /// `gnomon fit` and `gnomon project` on a read-only input directory refuse before
    /// any pass over the genotypes when their results would go beside the inputs, and
    /// succeed when given a location of their own.
    #[cfg(unix)]
    #[test]
    fn fit_and_project_refuse_a_read_only_default_location_and_accept_their_own() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = dir.path().join("inputs");
        fs::create_dir(&inputs).unwrap();
        let bed = write_plink_fileset(&inputs, &two_populations());
        // A model beside the inputs, where `gnomon project` looks by default.
        plain_fit(bed.clone(), None).expect("fit into the writable input directory");

        set_read_only(&inputs, true);
        let fit_refused = plain_fit(bed.clone(), None);
        let project_refused = run(MapCommand::Project(project_request(&bed)));
        let results = dir.path().join("results");
        let fit_elsewhere = plain_fit(bed.clone(), Some(results.join("fit")));
        let project_elsewhere = run_project(&ProjectRequest {
            scores_path: Some(results.join("projection_scores.bin")),
            ..project_request(&bed)
        });
        set_read_only(&inputs, false);

        // Permission bits do not bind root, so there is nothing to observe.
        if fit_refused.is_ok() {
            return;
        }
        for (label, result) in [("fit", fit_refused), ("project", project_refused)] {
            match result {
                Err(MapDriverError::Io(err)) => {
                    let message = err.to_string();
                    assert!(message.contains("cannot write"), "{label}: {message}");
                    assert!(message.contains("--out PREFIX"), "{label}: {message}");
                }
                other => panic!("{label}: expected a refusal, got {other:?}"),
            }
        }
        fit_elsewhere.expect("fit with --out on read-only inputs");
        project_elsewhere.expect("project to an explicit path on read-only inputs");
    }
}
