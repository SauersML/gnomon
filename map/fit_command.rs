//! `gnomon fit`: chooses the people and the variants of a dataset, fits principal
//! components to their genotypes, and writes the model with everyone's coordinates.

use super::fit::FitOptions;
use super::fit::budget::genotype_store_budget_bytes;
use super::fit::ld::{LdConfig, LdWindow};
use super::genotypes::{
    DEFAULT_BLOCK_WIDTH, NO_VARIANTS, NOT_IN_PACKED_CALLS, VariantBlockSource, for_each_block,
};
use super::io::{DatasetBlockSource, GenotypeDataset, GenotypeIoError, SelectionPlan};
use super::main::MapDriverError;
use super::model::{HwePcaError, HwePcaModel, VariantStatistics};
use super::output::{
    save_fit_scores_at, save_fit_summary_at, save_hwe_model_at, save_sample_manifest_at,
};
use super::progress::{Progress, Stage};
use super::store::GenotypeStore;
use super::variant_filter::{VariantFilter, VariantKey, VariantListError};
use crate::assembly::GenomeBuild;
use crate::calls::Chrom;
use crate::keep::kept_people;
use crate::output::{ensure_output_writable, prefixed_path};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

fn refused(message: impl Into<String>) -> MapDriverError {
    MapDriverError::InvalidState(message.into())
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
    eprintln!("=== HWE PCA model fitting ===");
    let dataset = GenotypeDataset::open(&request.genotype_path, request.genome_build)?;
    // Refuse before any pass over the genotypes when the model could not be saved,
    // typically a default location beside read-only inputs.
    let artifact = |name: &str| match &request.output_prefix {
        Some(prefix) => prefixed_path(prefix, name),
        None => dataset.output_path(name),
    };
    let model_path = artifact("hwe.json");
    ensure_output_writable(&model_path)?;
    report_request(request, &dataset);

    let progress = Progress::detect();
    let filters = Filters {
        maf: request.maf,
        geno: request.geno,
    };
    // PLINK's order: --mind goes by the variants that --list and --markers leave, and
    // --geno and --maf by the people that --keep and --mind leave.
    let mut chosen = Chosen::new(&dataset, request)?;
    if let Some(budget) = request.markers {
        chosen.thin(budget)?;
    }
    if let Some(most) = request.mind {
        chosen.screen_people(most, progress)?;
    }
    let variant_statistics = chosen.screen_variants(filters, progress)?;
    let options = FitOptions {
        allow_unconverged: request.allow_unconverged,
        max_passes: request.max_passes,
        progress,
        variant_statistics,
        ld: request.ld.clone().map(|window| LdConfig {
            window: Some(window),
            ..LdConfig::default()
        }),
    };
    let model = chosen.fit(filters, request.components, options)?;
    report_model(&model, request.components);

    let kept = chosen
        .people
        .as_deref()
        .map(|people| pick(dataset.samples(), people));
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

/// The people and the variants of a dataset that a fit is to read.
///
/// They are settled before the fit starts: allele frequencies, LD weights and the
/// covariance are of the chosen people alone, which makes this a fit on a subset and not
/// a fit on everyone that is cut down later.
struct Chosen<'a> {
    dataset: &'a GenotypeDataset,
    all_chromosomes: bool,
    plan: SelectionPlan,
    /// The keys of the chosen variants. `None` for a VCF or BCF, whose variants are known
    /// once it has been read.
    keys: Option<Vec<VariantKey>>,
    /// The numbers of the chosen people, or `None` for everyone.
    people: Option<Vec<usize>>,
    /// Whether to say, once a VCF has been read, how many of its variants lie outside
    /// chromosomes 1 to 22.
    stream_unreported: bool,
}

impl<'a> Chosen<'a> {
    fn new(dataset: &'a GenotypeDataset, request: &FitRequest) -> Result<Self, MapDriverError> {
        let all_chromosomes = request.all_chromosomes;
        let people = match &request.keep {
            Some(path) => {
                let ids = dataset
                    .samples()
                    .iter()
                    .map(|sample| &*sample.individual_id);
                let people = kept_people(Some(path), ids).map_err(refused)?;
                eprintln!(
                    "Keep list {}: {} of {} samples",
                    path.display(),
                    people.len(),
                    dataset.n_samples()
                );
                Some(people)
            }
            None => None,
        };
        let mut chosen = Self {
            dataset,
            all_chromosomes,
            plan: SelectionPlan::All,
            keys: None,
            people,
            stream_unreported: !all_chromosomes && request.variant_list.is_none(),
        };
        let streamed = matches!(dataset, GenotypeDataset::Variants(_));
        if let Some(path) = &request.variant_list {
            let mut filter = read_variant_list(path)?;
            if !all_chromosomes {
                report_left_out(filter.chromosomes().map(|chrom| (chrom, 1)))?;
                filter.retain_autosomes();
            }
            if streamed {
                chosen.plan = SelectionPlan::ByKeys(Arc::new(filter));
                return Ok(chosen);
            }
            let selection = dataset.select_variants(&filter)?;
            if selection.indices.is_empty() {
                return Err(refused(format!(
                    "Variant list {} did not match any variants in the dataset",
                    path.display()
                )));
            }
            report_matches(selection.matched_unique(), selection.requested_unique);
            chosen.plan = SelectionPlan::ByIndices(selection.indices);
            chosen.keys = Some(selection.keys);
        } else if !streamed {
            let keys = dataset.variant_keys_for_plan(&SelectionPlan::All)?;
            let autosomal: Vec<usize> = (0..keys.len())
                .filter(|&at| all_chromosomes || keys[at].chrom().is_autosome())
                .collect();
            if !all_chromosomes {
                report_left_out(keys.iter().map(|key| (key.chrom(), 1)))?;
            }
            let everything = autosomal.len() == keys.len();
            chosen.keys = Some(keys);
            if !everything {
                chosen.keep_variants(&autosomal);
            }
        }
        Ok(chosen)
    }

    fn open(&self) -> Result<DatasetBlockSource, MapDriverError> {
        let mut source = self.dataset.block_source_with_plan(self.plan.clone())?;
        if let (false, SelectionPlan::All, DatasetBlockSource::Variants(stream)) =
            (self.all_chromosomes, &self.plan, &mut source)
        {
            stream.keep_autosomes();
        }
        if let Some(people) = &self.people {
            source.select_samples(people.clone())?;
        }
        Ok(source)
    }

    /// Leaves out all chosen variants but those at `positions` among them.
    fn keep_variants(&mut self, positions: &[usize]) {
        self.plan = SelectionPlan::ByIndices(match &self.plan {
            SelectionPlan::ByIndices(chosen) => pick(chosen, positions),
            _ => positions.to_vec(),
        });
        self.keys = self.keys.take().map(|keys| pick(&keys, positions));
    }

    /// Leaves an evenly spaced `budget` of the chosen variants, where there are more.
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
    fn thin(&mut self, budget: usize) -> Result<(), MapDriverError> {
        if budget == 0 {
            return Err(refused("--markers must retain at least one variant"));
        }
        // Which variants a VCF has is known once it has been read, which is the very cost
        // that the budget is there to avoid.
        let Some(available) = self.keys.as_ref().map(Vec::len) else {
            return Err(refused(
                "--markers needs an indexed genotype source (PLINK/PGEN); for a streamed VCF/BCF, thin the variant list passed to --list instead",
            ));
        };
        if available > budget {
            let slots: Vec<usize> = (0..budget).map(|slot| slot * available / budget).collect();
            self.keep_variants(&slots);
        }
        eprintln!(
            "Marker budget: {} of {available} variants",
            budget.min(available)
        );
        Ok(())
    }

    /// Leaves out the people who miss more than the share `most` of their calls.
    fn screen_people(&mut self, most: f64, progress: Progress) -> Result<(), MapDriverError> {
        let mut source = self.open()?;
        let counted = missing_calls(&mut source, progress);
        self.report_stream()?;
        let (missing, variants) = counted?;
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
            return Err(refused(
                "sample missingness QC removed every retained sample",
            ));
        }
        self.people = match self.people.take() {
            Some(people) => Some(pick(&people, &passing)),
            None => (passing.len() < missing.len()).then_some(passing),
        };
        Ok(())
    }

    /// Leaves out the variants that do not pass the filters, and returns the statistics of
    /// the others where the pass gave them. A VCF is filtered as the fit reads it.
    ///
    /// The fit then sees a plain selection: LD windows are cut from the variants that
    /// remain, and packed calls stay packed in every later pass.
    fn screen_variants(
        &mut self,
        filters: Filters,
        progress: Progress,
    ) -> Result<Option<VariantStatistics>, MapDriverError> {
        let Some(chosen) = self.keys.as_ref().map(Vec::len) else {
            return Ok(None);
        };
        if filters.keep_everything() {
            return Ok(None);
        }
        let mut source = self.open()?;
        source.reset().map_err(HwePcaError::from_source)?;
        let people = source.n_samples();
        let stage = progress.start(Stage::VariantQc, chosen);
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
            for_each_block(&mut source, scan_width(people), &stage, |first, values| {
                let kept = filters.keep_each(values, people);
                passing.extend((0..kept.len()).filter(|&at| kept[at]).map(|at| first + at));
                Ok(())
            })?;
        }
        eprintln!("Variant QC: {} of {chosen} variants kept", passing.len());
        if passing.is_empty() {
            return Err(refused("variant QC removed every selected variant"));
        }
        self.keep_variants(&passing);
        Ok(statistics)
    }

    fn fit(
        &mut self,
        filters: Filters,
        components: usize,
        options: FitOptions,
    ) -> Result<HwePcaModel, MapDriverError> {
        let mut source = self.open()?;
        if let Some(keys) = self.keys.take() {
            return fit_with_keys(&mut source, components, options, keys);
        }
        let mut stream = Screened::new(source, filters);
        let fitted = fit_stream(
            &mut stream,
            components,
            options,
            genotype_store_budget_bytes(),
        );
        self.report_stream()?;
        let model = fitted?;
        if let Some(outcome) = stream.source.take_selection_outcome() {
            report_matches(outcome.matched_keys.len(), outcome.requested_unique);
        }
        Ok(model)
    }

    /// Says where the variants of a VCF lie, once it has been read to its end.
    fn report_stream(&mut self) -> Result<(), MapDriverError> {
        match self.dataset {
            GenotypeDataset::Variants(vcf) if std::mem::take(&mut self.stream_unreported) => {
                report_left_out(vcf.chromosomes())
            }
            _ => Ok(()),
        }
    }
}

/// What a variant's calls have to be like for the fit to use it.
#[derive(Clone, Copy)]
struct Filters {
    maf: Option<f64>,
    geno: Option<f64>,
}

impl Filters {
    fn keep_everything(self) -> bool {
        self.maf.is_none() && self.geno.is_none()
    }

    /// Whether a variant stays that has `calls` calls among `people`, of `copies` copies
    /// together.
    fn keep(self, copies: f64, calls: usize, people: usize) -> bool {
        let missing = (people - calls) as f64;
        let frequency = (copies / (2.0 * calls as f64)).clamp(0.0, 1.0);
        self.geno.is_none_or(|most| missing <= most * people as f64)
            && self
                .maf
                .is_none_or(|least| calls > 0 && frequency.min(1.0 - frequency) >= least)
    }

    /// Which of the variants stay whose calls `values` holds one after the other.
    fn keep_each(self, values: &[f64], people: usize) -> Vec<bool> {
        values
            .par_chunks(people)
            .map(|calls| {
                let present = calls.iter().filter(|call| call.is_finite());
                self.keep_everything() || self.keep(present.clone().sum(), present.count(), people)
            })
            .collect()
    }
}

/// The variants of a VCF or BCF that pass the filters. Nothing can choose them before the
/// file has been read, so every pass goes by their calls again.
struct Screened {
    source: DatasetBlockSource,
    filters: Filters,
    /// Of the variants that passed, collected in the first pass.
    keys: Vec<VariantKey>,
    /// How many passed, known after the first pass. LD windows are sized by it.
    passed: Option<usize>,
}

impl Screened {
    fn new(source: DatasetBlockSource, filters: Filters) -> Self {
        Self {
            source,
            filters,
            keys: Vec::new(),
            passed: None,
        }
    }
}

impl VariantBlockSource for Screened {
    type Error = GenotypeIoError;

    fn n_samples(&self) -> usize {
        self.source.n_samples()
    }

    fn n_variants(&self) -> usize {
        self.passed.unwrap_or_else(|| self.source.n_variants())
    }

    fn reset(&mut self) -> Result<(), GenotypeIoError> {
        if self.passed.is_none() {
            self.keys.clear();
        }
        self.source.reset()
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, GenotypeIoError> {
        let people = self.n_samples();
        let mut filled = 0;
        while filled < max_variants {
            let unfilled = &mut storage[filled * people..];
            let read = self
                .source
                .next_block_into(max_variants - filled, unfilled)?;
            if read == 0 {
                self.passed = self.passed.or(Some(self.keys.len()));
                break;
            }
            let block_keys = self.source.block_variant_keys().unwrap_or_default();
            let kept = self.filters.keep_each(&unfilled[..read * people], people);
            let mut to = 0;
            for from in (0..read).filter(|&at| kept[at]) {
                if to < from {
                    unfilled.copy_within(from * people..(from + 1) * people, to * people);
                }
                if self.passed.is_none() {
                    self.keys.extend(block_keys.get(from).cloned());
                }
                to += 1;
            }
            filled += to;
        }
        Ok(filled)
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        self.source.progress_bytes()
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        self.source.progress_variants()
    }
}

/// How many calls each person misses, and among how many variants.
fn missing_calls(
    source: &mut DatasetBlockSource,
    progress: Progress,
) -> Result<(Vec<usize>, usize), HwePcaError> {
    source.reset().map_err(HwePcaError::from_source)?;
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
    let variants = for_each_block(source, scan_width(people), &stage, |_, values| {
        for calls in values.chunks_exact(people) {
            for (missing, call) in missing.iter_mut().zip(calls) {
                *missing += usize::from(!call.is_finite());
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
    stream: &mut Screened,
    components: usize,
    options: FitOptions,
    budget_bytes: usize,
) -> Result<HwePcaModel, MapDriverError> {
    let people = stream.n_samples();
    let expected = stream.n_variants();
    let mut store = Some(GenotypeStore::new(people, expected, budget_bytes));
    stream.reset().map_err(HwePcaError::from_source)?;
    let stage = options.progress.start(Stage::Genotypes, expected);
    let variants = for_each_block(stream, scan_width(people), &stage, |_, values| {
        store = store
            .take()
            .and_then(|mut store| store.push(values).then_some(store));
        Ok(())
    })?;
    if variants == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS).into());
    }
    let keys = std::mem::take(&mut stream.keys);
    if let Some(mut store) = store {
        return fit_with_keys(&mut store, components, options, keys);
    }
    eprintln!(
        "The genotypes of {people} samples at {variants} variants do not fit in the {:.1} GiB of memory a fit gives them. It reads the file again for every solver pass, which is slower.",
        budget_bytes as f64 / (1u64 << 30) as f64
    );
    fit_with_keys(stream, components, options, keys)
}

/// Fits `source`, whose variants `keys` names in stream order, and gives the model the
/// keys. LD windows are cut from them: without chromosomes the last markers of one would
/// be neighbours of the first markers of the next.
fn fit_with_keys<S: VariantBlockSource>(
    source: &mut S,
    components: usize,
    mut options: FitOptions,
    keys: Vec<VariantKey>,
) -> Result<HwePcaModel, MapDriverError> {
    let keys = Arc::new(keys);
    if let Some(ld) = options.ld.as_mut() {
        ld.variant_keys = Some(Arc::clone(&keys));
    }
    let mut model = HwePcaModel::fit(source, components, &options)?;
    // Keys that do not line up with the loadings would not fail later: the model would
    // project wrong answers onto every cohort it is applied to.
    if model.n_variants() != keys.len() {
        return Err(refused(format!(
            "the fit saw {} variants where {} were selected",
            model.n_variants(),
            keys.len()
        )));
    }
    options.ld = None;
    model.set_variant_keys(Some(Arc::unwrap_or_clone(keys)));
    Ok(model)
}

/// The items at `positions`, in that order.
fn pick<T: Clone>(items: &[T], positions: &[usize]) -> Vec<T> {
    positions.iter().map(|&at| items[at].clone()).collect()
}

fn read_variant_list(path: &Path) -> Result<VariantFilter, MapDriverError> {
    VariantFilter::from_file(path).map_err(|error| {
        let path = path.display();
        refused(match error {
            VariantListError::Io(error) => format!("Failed to read variant list {path}: {error}"),
            VariantListError::Parse { line, message } => {
                format!("Failed to parse variant list {path} (line {line}): {message}")
            }
        })
    })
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
    let variants = dataset
        .variant_count_hint()
        .filter(|&count| count > 0)
        .map_or_else(
            || "a yet unknown number of".to_string(),
            |count| count.to_string(),
        );
    eprintln!(
        "Genotypes: {} samples at {variants} variants in {}",
        dataset.n_samples(),
        dataset.data_path().display()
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
