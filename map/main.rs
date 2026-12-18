use super::fit::FitOptions;
use super::fit::budget::genotype_store_budget_bytes;
use super::fit::ld::{LdConfig, LdWindow};
use super::genotypes::{
    DEFAULT_BLOCK_WIDTH, HardCallPacked, SampleSubsetSource, StreamingVariantFilterSource,
    VariantBlockSource, for_each_block, variant_moments_pass_qc,
};
use super::io::{
    DatasetBlockSource, GenotypeDataset, GenotypeIoError, OrderedSelectionPlan, SelectionPlan,
};
use super::output::{
    DatasetOutputError, save_fit_scores_at, save_fit_summary_at, save_hwe_model_at,
    save_sample_manifest_at,
};
use super::model::{HwePcaError, HwePcaModel, VariantStatistics};
use super::prefit::BuiltinModelError;
use super::progress::{Progress, Stage, StageProgress};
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
        /// Accept the solver's best available estimate when some component is not
        /// computed at the pass limit. The model still records that.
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
    crate::text::forget_remote_text();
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

    if let Some(budget) = markers {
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

    let progress = Progress::detect();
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
        let stage = progress.start(Stage::SampleQc, source.n_variants());
        let scan = scan_sample_missing_filter(&mut source, max_missing_rate, &stage);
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
        let stage = progress.start(Stage::VariantQc, source.n_variants());
        source
            .reset()
            .map_err(|err| HwePcaError::Source(Box::new(err)))?;
        let retained = if let Some(packed) = source.hard_call_packed() {
            let n_samples = retained_samples.len();
            let (retained, statistics) =
                packed_variant_filter(&packed, n_samples, maf, geno, &stage)
                    .ok_or_else(|| {
                        MapDriverError::InvalidState(
                            "packed hard-call source contains an invalid variant selection".into(),
                        )
                    })?;
            stage.finish(packed.n_variants());
            variant_statistics = Some(statistics);
            retained
        } else {
            let mut source = StreamingVariantFilterSource::new(source, maf, geno)?;
            let capacity =
                fit_scan_block_capacity(source.block_storage_samples(), source.n_variants());
            for_each_block(&mut source, capacity, &stage, |_, _| Ok(()))?;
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
        progress,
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
        let fitted = fit_with_keys(&mut source, components, fit_options, keys);
        (fitted, None)
    } else if filters_variants {
        // The rows of a VCF cannot be selected beforehand, so it is filtered as
        // it is read.
        let mut source = StreamingVariantFilterSource::new(source, maf, geno)?;
        let fitted = fit_vcf_source(&mut source, components, fit_options);
        let outcome = source.inner_mut().inner_mut().take_selection_outcome();
        (fitted, outcome)
    } else {
        let fitted = fit_vcf_source(&mut source, components, fit_options);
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
    if let Some(determined) = model.fit_diagnostics().and_then(|found| found.determined) {
        eprintln!("{}", describe_axes(determined, retained));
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

/// Which of a model's `components` the data determine one by one, for the console.
fn describe_axes(determined: usize, components: usize) -> String {
    let shared = "a basis of a space they share, and a small change of the data may mix them \
                  differently";
    match determined {
        0 => format!("None of the {components} components is determined by itself: they are {shared}."),
        _ if determined == components => {
            format!("Each of the {components} components is determined by itself.")
        }
        _ => format!(
            "The first {determined} of the {components} components are each determined by themselves. From component {} on they are {shared}.",
            determined + 1
        ),
    }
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
    progress: &StageProgress,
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
            .sample_missing_counts(n_samples, progress)
            .ok_or_else(|| {
                MapDriverError::InvalidState(
                    "packed hard-call source contains an invalid sample selection".into(),
                )
            })?;
        progress.finish(packed.n_variants());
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
    progress: &StageProgress,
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
    progress: Progress,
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
    let stage = progress.start(Stage::Genotypes, hint);
    let n_variants = for_each_block(source, capacity, &stage, |_, values| {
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
) -> Result<HwePcaModel, MapDriverError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let budget_bytes = genotype_store_budget_bytes();
    let (store, keys) = scan_vcf(source, budget_bytes, options.progress)?;
    if let Some(mut store) = store {
        return fit_with_keys(&mut store, components, options, keys);
    }
    eprintln!(
        "The genotypes of {} samples at {} variants do not fit in the {:.1} GiB of memory a fit gives them. It reads the VCF again for every solver pass, which is slower.",
        source.n_samples(),
        keys.len(),
        budget_bytes as f64 / (1u64 << 30) as f64
    );
    fit_with_keys(source, components, options, keys)
}

/// Fits `source`, whose variants `keys` names in stream order, and gives the
/// model the keys. LD windows are cut from them: without chromosomes the last
/// markers of one would be neighbours of the first markers of the next.
fn fit_with_keys<S>(
    source: &mut S,
    components: usize,
    mut options: FitOptions,
    keys: Vec<VariantKey>,
) -> Result<HwePcaModel, MapDriverError>
where
    S: VariantBlockSource + Send,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let keys = Arc::new(keys);
    if let Some(ld) = options.ld.as_mut() {
        ld.variant_keys = Some(Arc::clone(&keys));
    }
    let mut model = HwePcaModel::fit(source, components, &options)?;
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
        retain_selection_plan_by_logical_indices, run, samples_passing_missingness,
        scan_sample_missing_filter,
    };
    use crate::map::genotypes::{DenseBlockSource, HardCallPacked, VariantBlockSource};
    use crate::map::io::{GenotypeDataset, OrderedSelectionPlan, SelectionPlan};
    use crate::map::progress::{Progress, Stage};
    use crate::map::project_command::ProjectRequest;
    use crate::map::variant_filter::MatchKind;
    use std::error::Error;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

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
        let progress = Progress::Silent.start(Stage::SampleQc, 0);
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
            let stage = Progress::Silent.start(Stage::VariantQc, 0);
            packed_variant_filter(packed, n_samples, maf, geno, &stage).map(|(retained, _)| retained)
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

    const HGDP_CHR20_BCF: &str = "gs://gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2/\
         hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5.bcf";

    /// For the first variants of a remote file no more than a tenth of it is read.
    #[test]
    fn the_first_variants_of_a_remote_bcf_are_read() -> Result<(), Box<dyn Error>> {
        const COUNT: usize = 128;
        if should_skip_remote_variant_test() {
            return Ok(());
        }
        let dataset = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None)?;
        let people = dataset.n_samples();
        let mut source = dataset.block_source()?;
        let (mut keys, mut copies) = (Vec::new(), vec![0.0; people * COUNT]);
        while keys.len() < COUNT {
            let filled = source.next_block_into(COUNT - keys.len(), &mut copies[people * keys.len()..])?;
            if filled == 0 {
                break;
            }
            keys.extend_from_slice(source.block_variant_keys().ok_or("a block without keys")?);
        }
        let (read, whole) = source.progress_bytes().ok_or("a file without progress")?;
        let whole = whole.ok_or("a remote file of unknown length")?;
        assert!(0 < read && read < whole / 10, "{read} of {whole} bytes read");
        assert_eq!(keys.len(), COUNT);
        assert!(keys.iter().all(|key| key.chromosome == "20"), "{keys:?}");
        assert!(keys.windows(2).all(|pair| pair[0].position <= pair[1].position), "{keys:?}");
        assert!(copies.iter().all(|copies| copies.is_nan() || [0.0, 1.0, 2.0].contains(copies)));
        assert!(copies.iter().any(|copies| *copies > 0.0), "nobody has an ALT");
        Ok(())
    }
}

/// Fits with `--ld`, and which chromosomes a fit uses, on every genotype source form.
#[cfg(test)]
mod fit_source_tests {
    use super::tests::project_request;
    use super::{MapCommand, MapDriverError, ProjectRequest, prefixed_path, run, run_project};
    use crate::adapt_plink2::GenomeBuild;
    use crate::map::fit::ld::LdWindow;
    use crate::map::genotypes::VariantBlockSource;
    use crate::map::io::GenotypeDataset;
    use crate::map::model::HwePcaModel;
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

    /// `--ld` keeps the same variants and gives them the same weights, whatever the format.
    #[test]
    fn one_data_set_gives_one_ld_model_in_every_format() {
        let dir = tempfile::tempdir().unwrap();
        let bed = write_plink_fileset(dir.path(), &two_populations());
        let vcf = dir.path().join("cohort.vcf");
        fs::write(&vcf, vcf_text(&two_populations())).unwrap();
        let every_other = write_variant_list(dir.path());
        for (list, variants) in [(None, VARIANTS), (Some(every_other), VARIANTS / 2)] {
            let [from_bed, from_vcf] = [&bed, &vcf].map(|genotypes| {
                let list = list.clone();
                let model = ld_fit(genotypes.clone(), None, list, None, 50_000, dir.path())
                    .expect("a fit with --ld");
                let model: HwePcaModel = serde_json::from_slice(&fs::read(model).unwrap()).unwrap();
                model.ld().expect("LD weights").weights.clone()
            });
            assert_eq!((from_bed.len(), from_vcf.len()), (variants, variants));
            for (a, b) in from_bed.iter().zip(&from_vcf) {
                assert!((a - b).abs() < 1.0e-12, "{a} and {b}");
            }
        }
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
    fn ld_fit_without_markers_succeeds_on_a_pgen_fileset() {
        let dir = tempfile::tempdir().unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
        for extension in ["pgen", "pvar", "psam"] {
            let name = format!("ld_p.{extension}");
            fs::copy(fixtures.join(&name), dir.path().join(&name)).unwrap();
        }
        let build = GenomeBuild::parse("38").expect("build");
        let pgen = dir.path().join("ld_p.pgen");
        let mut source = GenotypeDataset::open(&pgen, Some(build)).unwrap().block_source().unwrap();
        assert!(source.hard_call_packed().is_some(), "its rows reach the packed kernels");
        let model = ld_fit(
            pgen,
            Some(build),
            None,
            None,
            1_000,
            dir.path(),
        )
        .expect("a PGEN fileset with --ld must fit");
        assert!(model.is_file(), "no model at {}", model.display());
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

                    // The first component, behind a header of 32 bytes.
                    let scores = fs::read(prefixed_path(&prefix, "hwe_scores.bin")).unwrap();
                    let first: Vec<f64> = scores[32..][..8 * SAMPLES]
                        .chunks_exact(8)
                        .map(|score| f64::from_le_bytes(score.try_into().unwrap()))
                        .collect();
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
