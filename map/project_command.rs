//! `gnomon project`: reads a dataset's calls at a model's variants, places everyone
//! on the model's axes, and writes the coordinates with their precision.

use super::io::{
    GenotypeDataset, PlinkIoError, ProjectionOutputPaths, VariantIoError, VariantLines,
    create_projection_matrix_sink, save_projection_output_manifest,
};
use super::main::MapDriverError;
use super::matching::{
    Alleles, Candidate, Conventions, Evidence, Listing, Match, Matcher, Strand, match_bim_lines,
    match_bim_text, resolve,
};
use super::prefit;
use super::project::{BLOCK, PEOPLE, Projection, Projector, Rows};
use super::projection_model::{ProjectionModel, triangle};
use super::vcf::{VcfLikeDataset, digits_per_copy, write_copies};
use crate::adapt_plink2::GenomeBuild;
use crate::calls::{CallSource, SiteBatch, failed_rows};
use crate::filters::{FailedFilters, no_filter};
use crate::memory::memory_bytes;
use crate::output::{ensure_output_writable, write_atomically};
use crate::pipeline_error::PipelineError;
use crate::shared::files::BedSource;
use rayon::prelude::*;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Genotype bytes read before they are projected.
const ROUND_BYTES: usize = 64 << 20;
/// Bytes of block sums that a round may leave to be added up.
const SUM_BYTES: usize = 128 << 20;
/// Bytes of genotypes held back while a VCF has not shown how it writes alleles.
const HELD_BYTES: usize = 1 << 30;
/// SNPs that show how a dataset writes alleles.
const TELLING_SNPS: usize = 1000;
/// Time between two reports on a long read.
const REPORT: Duration = Duration::from_secs(30);
/// Bytes from the start of a `.bed` to its first row.
const BED_HEADER: usize = 3;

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
}

fn refused(message: impl Into<String>) -> MapDriverError {
    MapDriverError::InvalidState(message.into())
}

fn build_number(build: GenomeBuild) -> u32 {
    match build {
        GenomeBuild::Grch37 => 37,
        GenomeBuild::Grch38 => 38,
    }
}

fn load_model(
    dataset: &GenotypeDataset,
    name: Option<&str>,
) -> Result<ProjectionModel, MapDriverError> {
    let model = match name {
        Some(path) if path.ends_with(".json") => ProjectionModel::load(Path::new(path))?,
        Some(name) => prefit::load_model(name)?,
        None => ProjectionModel::load(&dataset.output_path("hwe.json"))?,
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
    crate::files::forget_remote_text();
    eprintln!("=== Sample projection into PCA space ===");
    crate::parallel::init_global_thread_pool();
    let dataset = GenotypeDataset::open_to_project(&request.genotype_path, request.genome_build)?;
    if dataset.n_samples() == 0 {
        return Err(refused("the genotypes hold no samples"));
    }
    if request.set_failed_calls_missing && matches!(dataset, GenotypeDataset::Plink(_)) {
        return Err(refused(no_filter(&request.genotype_path)));
    }
    // Refuse before projecting when the results could not be saved, typically at a
    // default location beside read-only inputs.
    let scores_path = request
        .scores_path
        .clone()
        .unwrap_or_else(|| dataset.output_path("projection_scores.bin"));
    ensure_output_writable(&scores_path)?;
    if let Some(manifest) = &request.output_manifest {
        ensure_output_writable(manifest)?;
    }
    eprintln!(
        "Genotypes: {} samples in {}",
        dataset.n_samples(),
        dataset.data_path().display()
    );

    let start = Instant::now();
    let model = load_model(&dataset, request.model.as_deref())?;
    eprintln!(
        "Model: {} components, {} variants, {}",
        model.components(),
        model.n_variants(),
        model.genome_build().unwrap_or("genome build not recorded")
    );
    eprintln!("Model load time: {:.3}s", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let mut genotypes = Genotypes::open(&dataset, &model, request.genome_build, request.set_failed_calls_missing)?;
    eprintln!(
        "Variant selection time: {:.3}s",
        start.elapsed().as_secs_f64()
    );

    let start = Instant::now();
    let (people, k) = (dataset.n_samples(), model.components());
    let mut sink = create_projection_matrix_sink(&dataset, &scores_path, people, k, "scores")?;
    let mut quality = String::from("IID\tvariants_used\tmodel_variants\tnoise_factor\n");
    let mut constant = Vec::new();
    let mut undetermined = 0;
    let mut noise = Vec::with_capacity(people);
    for group in groups(people, k) {
        let mut projector = Projector::new(&model, group.clone());
        let mut census = (group.start == 0).then(|| Census::new(&dataset));
        genotypes.feed(&mut projector, census.as_mut())?;
        if let Some(census) = census {
            constant = genotypes.settle(&census, request.absent_is_reference)?;
        }
        let projection = projector.finish(&constant).map_err(refused)?;
        let mut scores = sink.as_mat_mut()?;
        for (row, person) in group.clone().zip(projection.scores.chunks_exact(k)) {
            for (axis, &score) in person.iter().enumerate() {
                scores[(row, axis)] = score;
            }
        }
        let Projection {
            used,
            noise: factors,
            ..
        } = projection;
        for ((sample, used), factor) in dataset.samples()[group].iter().zip(used).zip(factors) {
            undetermined += usize::from(factor.is_infinite());
            quality.push_str(&format!(
                "{}\t{used}\t{}\t{factor:.4}\n",
                sample.individual_id,
                model.n_variants()
            ));
            noise.push(factor);
        }
    }
    eprintln!(
        "Projection compute time: {:.3}s",
        start.elapsed().as_secs_f64()
    );
    genotypes.failed_filters.report("projected", request.set_failed_calls_missing);
    noise.sort_unstable_by(f64::total_cmp);
    eprintln!(
        "Noise in the coordinate where it grows most, against a person with every model variant: {:.2} times at the median, {:.2} at most",
        noise[people / 2],
        noise[people - 1]
    );
    if undetermined > 0 {
        eprintln!(
            "> WARNING: {undetermined} of {people} people have too few calls at the model's variants to place them; their coordinates are NaN."
        );
    }

    let scores_metadata = sink.finalize()?;
    let quality_path = scores_path.with_extension("quality.tsv");
    write_atomically(&quality_path, |out| out.write_all(quality.as_bytes()))?;
    let outputs = ProjectionOutputPaths {
        scores: scores_path,
        scores_metadata,
        quality: quality_path,
    };
    eprintln!("Scores: {}", outputs.scores.display());
    eprintln!("Scores metadata: {}", outputs.scores_metadata.display());
    eprintln!(
        "Calls and noise of each person: {}",
        outputs.quality.display()
    );
    if let Some(manifest) = &request.output_manifest {
        save_projection_output_manifest(manifest, &outputs)?;
        eprintln!("Output manifest: {}", manifest.display());
    }
    Ok(outputs)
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

/// Variants a round may bring, a multiple of [`BLOCK`].
fn round_variants(row_bytes: usize, people: usize, k: usize) -> usize {
    let blocks = (ROUND_BYTES / (BLOCK * row_bytes)).min(SUM_BYTES / (8 * people * k));
    blocks.max(1) * BLOCK
}

/// A dataset's calls at the variants of a model.
struct Genotypes<'a> {
    model: &'a ProjectionModel,
    source: Source<'a>,
    /// Variants to read before projecting them.
    round: usize,
    stated_build: Option<u32>,
    evidence: Evidence,
    /// `None` until a VCF has shown them.
    conventions: Option<Conventions>,
    /// Model rows at whose position the dataset has a record.
    visited: Vec<u32>,
    /// Whether the calls of records that failed a filter are missing, and the filters that those at the
    /// model's positions failed.
    failed_missing: bool,
    failed_filters: FailedFilters,
}

enum Source<'a> {
    Fileset {
        bed: BedSource,
        row_bytes: usize,
        matches: Vec<Match>,
        /// The rows whose calls a filter makes missing, ascending.
        failed: Vec<u64>,
    },
    Records(&'a VcfLikeDataset),
}

impl<'a> Genotypes<'a> {
    fn open(
        dataset: &'a GenotypeDataset,
        model: &'a ProjectionModel,
        build: Option<GenomeBuild>,
        failed_missing: bool,
    ) -> Result<Self, MapDriverError> {
        let stated_build = build.map(build_number);
        let (people, k) = (dataset.n_samples(), model.components());
        let row_bytes = match dataset {
            GenotypeDataset::Variants(_) => 8 * people,
            _ => people.div_ceil(4),
        };
        let mut genotypes = Self {
            model,
            round: round_variants(row_bytes, people, k),
            source: match dataset {
                GenotypeDataset::Variants(records) => Source::Records(records),
                GenotypeDataset::Plink(fileset) => Source::Fileset {
                    bed: fileset.bed_source().clone(),
                    row_bytes: fileset.bytes_per_variant(),
                    matches: Vec::new(),
                    failed: Vec::new(),
                },
                GenotypeDataset::Pgen(fileset) => Source::Fileset {
                    bed: fileset.bed_source(),
                    row_bytes: fileset.bytes_per_variant(),
                    matches: Vec::new(),
                    failed: Vec::new(),
                },
            },
            stated_build,
            evidence: Evidence::default(),
            conventions: None,
            visited: Vec::new(),
            failed_missing,
            failed_filters: FailedFilters::default(),
        };
        if let Source::Fileset { matches, failed, .. } = &mut genotypes.source {
            let listing = match dataset.variant_lines()? {
                VariantLines::Mapped(text) => match_bim_text(&text, model),
                VariantLines::Stream(mut lines) => match_bim_lines(model, |visit| {
                    while let Some(line) = lines.next_line().map_err(|error| error.to_string())? {
                        visit(line)?;
                    }
                    Ok(())
                }),
            };
            let Listing {
                mut candidates,
                evidence,
                visited,
                records,
            } = listing.map_err(|error| {
                refused(format!(
                    "the variants of {}: {error}",
                    dataset.data_path().display()
                ))
            })?;
            if records != dataset.n_variants() as u64 {
                return Err(refused(format!(
                    "the fileset lists {records} variants and holds the calls of {}",
                    dataset.n_variants()
                )));
            }
            evidence
                .check_build(model.genome_build(), stated_build)
                .map_err(refused)?;
            let conventions = evidence.conventions();
            if let GenotypeDataset::Pgen(fileset) = dataset {
                let (rows, filters) = failed_rows(fileset.pvar_path(), &model.sites())
                    .map_err(|error| MapDriverError::Dataset(VariantIoError::from(error).into()))?;
                genotypes.failed_filters = filters;
                if failed_missing {
                    *failed = rows;
                    for found in &mut candidates {
                        found.uncalled = failed.binary_search(&found.source).is_ok();
                    }
                }
            }
            *matches = resolve(candidates, conventions, model);
            genotypes.visited = visited;
            genotypes.evidence = evidence;
            genotypes.conventions = Some(conventions);
        }
        Ok(genotypes)
    }

    /// Gives `projector` every matched variant, and `census` a look at each.
    fn feed(
        &mut self,
        projector: &mut Projector<'_>,
        mut census: Option<&mut Census>,
    ) -> Result<(), MapDriverError> {
        let model = self.model;
        let mut add = |matches: &[Match], rows: &Rows<'_>| {
            projector.add(matches, rows);
            if let Some(census) = census.as_deref_mut() {
                census.add(model, matches, rows);
            }
        };
        match &self.source {
            Source::Fileset {
                bed,
                row_bytes,
                matches,
                failed,
            } => feed_fileset(bed, *row_bytes, self.round, matches, failed, &mut add),
            Source::Records(dataset) => {
                let start = |conventions| {
                    RecordRounds::new(dataset, model, self.round, self.stated_build, self.failed_missing, conventions)
                };
                let mut reading = start(self.conventions);
                reading.run(&mut add)?;
                let shown = reading.matcher.evidence.conventions();
                // How the blocks of a gVCF are read matters only to a file that has some.
                let blocks = reading.matcher.evidence.covered > 0;
                let read_by = |used: Conventions| {
                    let blocks = used.always_swapped.filter(|_| blocks);
                    (used.strand, used.swapped, blocks)
                };
                if self.conventions.is_none()
                    && reading.conventions.map(read_by) != Some(read_by(shown))
                {
                    // The first SNPs did not speak for the file. Start over, knowing.
                    projector.restart();
                    if let Some(census) = &mut census {
                        census.restart();
                    }
                    reading = start(Some(shown));
                    let mut add = |matches: &[Match], rows: &Rows<'_>| {
                        projector.add(matches, rows);
                        if let Some(census) = census.as_deref_mut() {
                            census.add(model, matches, rows);
                        }
                    };
                    reading.run(&mut add)?;
                }
                self.conventions = Some(shown);
                self.failed_filters = reading.failed_filters;
                self.visited = reading.matcher.visited;
                self.evidence = reading.matcher.evidence;
                Ok(())
            }
        }
    }

    /// Reports the match, and decides what the model variants missing from the
    /// dataset say. Returns the dosage everyone has at those that say something.
    fn settle(
        &mut self,
        census: &Census,
        absent_is_reference: bool,
    ) -> Result<Vec<(usize, f64)>, MapDriverError> {
        let total = self.model.n_variants();
        if census.variants == 0 {
            return Err(refused(format!(
                "none of the model's {total} variants is in the genotypes; check that both are on the same genome build"
            )));
        }
        eprintln!(
            "Model-key overlap: {} of {total} variants, {} with the alleles listed the other way round",
            census.variants, census.swapped
        );
        let conventions = self.conventions.unwrap_or(self.evidence.conventions());
        match conventions.strand {
            Strand::Same => {}
            Strand::Other => eprintln!(
                "The genotypes read the other strand than the model, and are read accordingly"
            ),
            Strand::Mixed => eprintln!(
                "The genotypes read some SNPs on the other strand than the model, so A/T and C/G SNPs, which do not show their strand, are left out"
            ),
        }
        if self.evidence.covered > 0 && conventions.always_swapped.is_none() {
            return Err(refused(
                "the genotypes give reference calls in blocks, and the model lists the reference allele first at some variants and second at others, so those calls cannot be read; call genotypes at the model's positions, which `gnomon model-keys` lists",
            ));
        }
        self.visited.sort_unstable();
        self.visited.dedup();
        if self.visited.len() == total {
            return Ok(Vec::new());
        }
        let unlisted = census.unlisted_allele(total - self.visited.len());
        if !absent_is_reference {
            return match unlisted {
                None => Ok(Vec::new()),
                Some(_) => Err(refused(
                    "the genotypes leave out the variants at which nobody differs from the reference genome, as files that list only variant sites do. Those are the variants at which these people carry the common allele, so projecting the rest would misplace everyone. If every other model variant was genotyped and found to be reference, run `gnomon project --absent-is-reference`; otherwise call genotypes at the model's positions, which `gnomon model-keys` lists",
                )),
            };
        }
        // The dosage of the model's second allele in someone with two references. One
        // listed variant that contradicts it speaks for others among the absent ones.
        let dosage = if census.first_is_reference {
            conventions.always_swapped.map(|swapped| if swapped { 2.0 } else { 0.0 })
        } else {
            unlisted
                .filter(|&allele| census.alleles[allele].observed == 0)
                .map(|allele| 2.0 * allele as f64)
        }
        .ok_or_else(|| {
            refused("--absent-is-reference: the genotypes do not show that the model lists the reference allele on the same side at every variant, so the absent ones cannot be read; call genotypes at the model's positions, which `gnomon model-keys` lists")
        })?;
        let mut visited = self.visited.iter().map(|&row| row as usize).peekable();
        let absent: Vec<_> = (0..total)
            .filter(|row| visited.next_if_eq(row).is_none())
            .map(|row| (row, dosage))
            .collect();
        eprintln!(
            "Taken as reference in everyone: {} variants the genotypes do not list",
            absent.len()
        );
        Ok(absent)
    }
}

fn feed_fileset(
    bed: &BedSource,
    row_bytes: usize,
    round: usize,
    matches: &[Match],
    failed_rows: &[u64],
    add: &mut (dyn FnMut(&[Match], &Rows<'_>) + Send),
) -> Result<(), MapDriverError> {
    let offset = |found: &Match| BED_HEADER as u64 + found.source * row_bytes as u64;
    let mut reports = Reports::new();
    if let Some(bytes) = bed.mapped_rows() {
        for matches in matches.chunks(round) {
            let rows = matches
                .iter()
                .map(|found| &bytes[offset(found) as usize..][..row_bytes])
                .collect();
            add(matches, &Rows::Calls(rows));
            reports.note(|| {
                format!(
                    "variant {} of the dataset",
                    matches[matches.len() - 1].source
                )
            });
        }
        return Ok(());
    }
    let order: Vec<u64> = matches.iter().map(|found| found.source).collect();
    let failed = |error| MapDriverError::Dataset(PlinkIoError::from(error).into());
    let bed = bed
        .with_read_plan(&order, row_bytes as u64)
        .map_err(failed)?;
    let read = |matches: &[Match], buffer: &mut Vec<u8>| {
        let offsets: Vec<u64> = matches.iter().map(offset).collect();
        buffer.resize(matches.len() * row_bytes, 0);
        let read = bed.read_rows_positional(&offsets, row_bytes, buffer);
        for (found, row) in matches.iter().zip(buffer.chunks_exact_mut(row_bytes)) {
            if failed_rows.binary_search(&found.source).is_ok() {
                row.fill(0b01_01_01_01);
            }
        }
        read
    };
    let mut rounds = matches.chunks(round);
    let (mut ready, mut next) = (Vec::new(), Vec::new());
    let mut current = rounds.next();
    if let Some(matches) = current {
        read(matches, &mut ready).map_err(failed)?;
    }
    while let Some(matches) = current {
        current = rounds.next();
        let joined = rayon::join(
            || {
                add(
                    matches,
                    &Rows::Calls(ready.chunks_exact(row_bytes).collect()),
                )
            },
            || current.map_or(Ok(()), |matches| read(matches, &mut next)),
        );
        joined.1.map_err(failed)?;
        reports.note(|| {
            format!(
                "variant {} of the dataset",
                matches[matches.len() - 1].source
            )
        });
        std::mem::swap(&mut ready, &mut next);
    }
    Ok(())
}

/// Tells the user of a long read how far it is.
struct Reports(Instant);

impl Reports {
    fn new() -> Self {
        Self(Instant::now())
    }

    fn note(&mut self, place: impl FnOnce() -> String) {
        if self.0.elapsed() >= REPORT {
            self.0 = Instant::now();
            eprintln!("> Projected up to {}", place());
        }
    }
}

/// One pass over VCF or BCF records, projecting matched variants as they fill rounds.
struct RecordRounds<'a> {
    dataset: &'a VcfLikeDataset,
    matcher: Matcher<'a>,
    model: &'a ProjectionModel,
    round: usize,
    stated_build: Option<u32>,
    failed_missing: bool,
    conventions: Option<Conventions>,
    people: usize,
    failed_filters: FailedFilters,
    /// Records at model positions, whose `source` is a row of `held`.
    candidates: Vec<Candidate>,
    held: Vec<f64>,
    /// Matched variants that do not fill a block yet, and their dosages.
    ready: Vec<Match>,
    dosages: Vec<f64>,
}

impl<'a> RecordRounds<'a> {
    fn new(
        dataset: &'a VcfLikeDataset,
        model: &'a ProjectionModel,
        round: usize,
        stated_build: Option<u32>,
        failed_missing: bool,
        conventions: Option<Conventions>,
    ) -> Self {
        Self {
            dataset,
            matcher: Matcher::new(model),
            model,
            round,
            stated_build,
            failed_missing,
            conventions,
            people: dataset.n_samples(),
            failed_filters: FailedFilters::default(),
            candidates: Vec::new(),
            held: Vec::new(),
            ready: Vec::new(),
            dosages: Vec::new(),
        }
    }

    fn run(&mut self, add: &mut dyn FnMut(&[Match], &Rows<'_>)) -> Result<(), MapDriverError> {
        let mut reports = Reports::new();
        let mut calls = self.dataset.calls().with_unknown_bases().failed_calls_missing(self.failed_missing);
        self.stated_build = self.stated_build.or(calls.build().map(build_number));
        let digit = digits_per_copy(calls.unit());
        let mut stopped = None;
        let read = calls.for_each_batch(Some(&self.model.sites()), ROUND_BYTES, &mut |batch| {
            reports.note(|| format!("{}:{}", batch.chrom, batch.pos[0]));
            self.take(&batch, digit, add).map_err(|error| {
                stopped = Some(error);
                PipelineError::Io("the projection stopped".to_string())
            })
        });
        if let Some(error) = stopped {
            return Err(error);
        }
        read.map_err(|error| MapDriverError::Dataset(VariantIoError::from(error).into()))?;
        self.failed_filters = calls.failed_filters().cloned().unwrap_or_default();
        // How far each chromosome reaches tells the build of a file whose header does not.
        for (chrom, last) in calls.highest() {
            self.matcher.rows_at(chrom.to_string().as_bytes(), u64::from(*last));
        }
        self.release(true, add)
    }

    /// Holds the rows of `batch` that may be variants of the model. The rows of one position settle
    /// together.
    fn take(
        &mut self,
        batch: &SiteBatch<'_>,
        digit: f64,
        add: &mut dyn FnMut(&[Match], &Rows<'_>),
    ) -> Result<(), MapDriverError> {
        let label = batch.chrom.to_string();
        let mut start = 0;
        for at_position in batch.pos.chunk_by(|a, b| a == b) {
            if self.candidates.len() >= self.round {
                self.release(false, add)?;
            }
            let (label, position) = (label.as_bytes(), u64::from(at_position[0]));
            for row in start..start + at_position.len() {
                let source = (self.held.len() / self.people) as u64;
                let before = self.candidates.len();
                let candidates = &mut self.candidates;
                let found = |row: usize, fit| {
                    candidates.push(Candidate {
                        row: row as u32,
                        source,
                        fit,
                        uncalled: false,
                    });
                };
                match batch.alleles.get(row) {
                    // Inside a block, whose record does not say which base the reference has here.
                    ("N", ".") => {
                        let rows = self.matcher.rows_at(label, position);
                        self.matcher.cover(rows, found);
                    }
                    (first, second) => {
                        let rows = self.matcher.locate(label, position);
                        let alleles = Alleles {
                            first: Some(first.as_bytes()),
                            second: (second != ".").then_some(second.as_bytes()),
                        };
                        self.matcher.compare(rows, alleles, found);
                    }
                }
                if self.candidates.len() > before {
                    let start = self.held.len();
                    self.held.resize(start + self.people, f64::NAN);
                    write_copies(batch, row, false, digit, &mut self.held[start..]);
                    let uncalled = self.held[start..].iter().all(|copies| copies.is_nan());
                    for found in &mut self.candidates[before..] {
                        found.uncalled = uncalled;
                    }
                }
            }
            start += at_position.len();
        }
        Ok(())
    }

    /// Projects what is held, as far as it fills blocks, or all of it at the end.
    fn release(
        &mut self,
        end: bool,
        add: &mut dyn FnMut(&[Match], &Rows<'_>),
    ) -> Result<(), MapDriverError> {
        let evidence = &self.matcher.evidence;
        if self.conventions.is_none()
            && !end
            && evidence.telling_snps() < TELLING_SNPS
            && 8 * self.held.len() < HELD_BYTES
        {
            return Ok(());
        }
        evidence
            .check_build(self.model.genome_build(), self.stated_build)
            .map_err(refused)?;
        let conventions = *self.conventions.get_or_insert(evidence.conventions());
        for found in resolve(
            std::mem::take(&mut self.candidates),
            conventions,
            self.model,
        ) {
            let start = found.source as usize * self.people;
            self.dosages
                .extend_from_slice(&self.held[start..start + self.people]);
            self.ready.push(found);
        }
        self.held.clear();
        let count = if end {
            self.ready.len()
        } else {
            self.ready.len() / BLOCK * BLOCK
        };
        let rows = self.dosages.chunks_exact(self.people).take(count).collect();
        add(&self.ready[..count], &Rows::Dosages(rows));
        self.ready.drain(..count);
        self.dosages.drain(..count * self.people);
        Ok(())
    }
}

/// Counts variants at which everyone is homozygous for the same allele. A dataset
/// that leaves out sites where nobody differs from the reference has next to none
/// for the reference allele, whatever the model's frequencies lead one to expect.
struct Census {
    /// Whether the first allele of every record is the reference, as in a VCF. In a
    /// `.bim` the order may follow the calls, so the model's order is used instead.
    first_is_reference: bool,
    people: usize,
    variants: usize,
    swapped: usize,
    /// For the first and the second allele.
    alleles: [Homozygous; 2],
}

#[derive(Clone, Copy, Default)]
struct Homozygous {
    observed: usize,
    expected: f64,
    /// Variance of the standardized calls expected at those variants.
    signal: f64,
}

impl Census {
    fn new(dataset: &GenotypeDataset) -> Self {
        Self {
            first_is_reference: matches!(dataset, GenotypeDataset::Variants(_)),
            people: dataset.n_samples(),
            variants: 0,
            swapped: 0,
            alleles: Default::default(),
        }
    }

    fn restart(&mut self) {
        self.variants = 0;
        self.swapped = 0;
        self.alleles = Default::default();
    }

    fn add(&mut self, model: &ProjectionModel, matches: &[Match], rows: &Rows<'_>) {
        self.variants += matches.len();
        self.swapped += matches.iter().filter(|found| found.swapped).count();
        let counts: Vec<[usize; 3]> = match rows {
            Rows::Calls(rows) => rows
                .par_iter()
                .map(|codes| count_codes(codes, self.people))
                .collect(),
            Rows::Dosages(rows) => rows
                .par_iter()
                .map(|dosages| count_dosages(dosages))
                .collect(),
        };
        for (found, [none, one, two]) in matches.iter().zip(counts) {
            let called = none + one + two;
            // Frequency of the allele that the rows count.
            let second = model.variant(found.row).mean / 2.0;
            let second = if found.swapped { 1.0 - second } else { second };
            let sides = [(none, 1.0 - second), (two, second)];
            for (side, (homozygous, frequency)) in sides.into_iter().enumerate() {
                let turned = !self.first_is_reference && found.swapped;
                let allele = &mut self.alleles[if turned { 1 - side } else { side }];
                let chance = frequency.powi(2 * called as i32);
                if called == 0 || frequency <= 0.0 {
                    continue;
                }
                allele.observed += usize::from(homozygous == called);
                allele.expected += chance;
                allele.signal += chance * 2.0 * (1.0 - frequency) / frequency;
            }
        }
    }

    /// The allele, 0 or 1, for which the dataset leaves out the variants at which
    /// everyone is homozygous, if that costs a hundredth of the signal or more. All of
    /// those are then among the `absent` model variants, so there must be enough.
    fn unlisted_allele(&self, absent: usize) -> Option<usize> {
        let candidates = if self.first_is_reference { 1 } else { 2 };
        self.alleles[..candidates].iter().position(|allele| {
            allele.expected >= 50.0
                && allele.observed as f64 * 100.0 <= allele.expected
                && absent as f64 * 2.0 >= allele.expected
                && allele.signal * 100.0 >= self.variants as f64
        })
    }
}

/// How many of the people in a `.bed` row have no, one and two copies.
fn count_codes(codes: &[u8], people: usize) -> [usize; 3] {
    let mut counts = [0; 3];
    for (at, &codes) in codes.iter().enumerate() {
        let used = match people - 4 * at {
            rest @ 1..4 => 0x55 >> (8 - 2 * rest),
            _ => 0x55,
        };
        let (low, high) = (codes & used, codes >> 1 & used);
        counts[0] += (used & !(high | low)).count_ones() as usize;
        counts[1] += (high & !low).count_ones() as usize;
        counts[2] += (high & low).count_ones() as usize;
    }
    counts
}

fn count_dosages(dosages: &[f64]) -> [usize; 3] {
    let mut counts = [0; 3];
    for dosage in dosages.iter().filter(|dosage| !dosage.is_nan()) {
        counts[dosage.round().clamp(0.0, 2.0) as usize] += 1;
    }
    counts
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
mod tests {
    use super::*;
    use crate::map::io::save_hwe_model_at;
    use crate::map::projection_model::testing::{cohort, fitted, key, snps, uniform};
    use crate::map::variant_filter::VariantKey;
    use std::fs;
    use std::path::Path;
    use tempfile::{TempDir, tempdir};

    const VARIANTS: usize = 700;
    const K: usize = 3;

    struct Fixture {
        dir: TempDir,
        keys: Vec<VariantKey>,
        model: PathBuf,
    }

    /// What `gnomon project` wrote.
    struct Written {
        scores: Vec<f64>,
        quality: Vec<Vec<String>>,
    }

    impl Fixture {
        fn new(keys: Vec<VariantKey>) -> Self {
            let dir = tempdir().unwrap();
            let model = dir.path().join("model.json");
            let fit = fitted(&cohort(40, keys.len(), 1), keys.clone(), K);
            save_hwe_model_at(&model, &fit).unwrap();
            Self { dir, keys, model }
        }

        fn request(&self, genotypes: &Path) -> ProjectRequest {
            ProjectRequest {
                genotype_path: genotypes.to_path_buf(),
                model: Some(self.model.to_string_lossy().into_owned()),
                ..ProjectRequest::default()
            }
        }

        fn project(&self, genotypes: &Path) -> Result<Written, MapDriverError> {
            read(run_project(&self.request(genotypes))?)
        }

        /// Writes a VCF of the records that `text` gives for a variant, its REF and ALT,
        /// and its calls.
        fn vcf(
            &self,
            name: &str,
            calls: &[f64],
            text: impl Fn(usize, &str, &str, &[f64]) -> Option<String>,
        ) -> PathBuf {
            let people = calls.len() / self.keys.len();
            let mut vcf = String::from(
                "##fileformat=VCFv4.2\n##contig=<ID=1>\n##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
            );
            for person in 0..people {
                vcf.push_str(&format!("\tP{person}"));
            }
            vcf.push('\n');
            for (at, (key, calls)) in self.keys.iter().zip(calls.chunks_exact(people)).enumerate() {
                let (reference, alternate) = key.alleles.as_ref().unwrap();
                if let Some(fields) = text(at, reference, alternate, calls) {
                    vcf.push_str(&format!(
                        "{}\t{}\t.\t{fields}\n",
                        key.chromosome, key.position
                    ));
                }
            }
            let path = self.dir.path().join(name);
            fs::write(&path, vcf).unwrap();
            path
        }

        /// `NAME.pgen` beside the `NAME.bed` that it is a copy of, with a FILTER for each row.
        fn pgen(&self, name: &str, calls: &[f64], rows: &[VariantKey], filter: impl Fn(usize) -> &'static str) -> PathBuf {
            // The first allele of a .bed that is read as a .pgen is the ALT.
            let turned: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
            let bed = self.bed(&format!("{name}.bed"), &turned, rows);
            let pgen = bed.with_extension("pgen");
            fs::copy(&bed, &pgen).unwrap();
            let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\tFILTER\n");
            for (at, key) in rows.iter().enumerate() {
                let (reference, alternate) = key.alleles.as_ref().unwrap();
                pvar.push_str(&format!("{}\t{}\t.\t{reference}\t{alternate}\t{}\n", key.chromosome, key.position, filter(at)));
            }
            fs::write(pgen.with_extension("pvar"), pvar).unwrap();
            let people = calls.len() / rows.len();
            let psam: String = (0..people).map(|person| format!("P{person}\t0\n")).collect();
            fs::write(pgen.with_extension("psam"), format!("#IID\tSEX\n{psam}")).unwrap();
            pgen
        }

        fn bed(&self, name: &str, calls: &[f64], rows: &[VariantKey]) -> PathBuf {
            let people = calls.len() / rows.len();
            let path = self.dir.path().join(name);
            let mut bed = vec![0x6c, 0x1b, 0x01];
            let mut bim = String::new();
            for (row, calls) in rows.iter().zip(calls.chunks_exact(people)) {
                let (first, second) = row.alleles.as_ref().unwrap();
                bim.push_str(&format!(
                    "{}\tv\t0\t{}\t{first}\t{second}\n",
                    row.chromosome, row.position
                ));
                for calls in calls.chunks(4) {
                    let codes = calls.iter().map(|&call| {
                        if call.is_nan() {
                            1
                        } else {
                            [0u8, 2, 3][call as usize]
                        }
                    });
                    bed.push(codes.rev().fold(0, |byte, code| byte << 2 | code));
                }
            }
            let fam: String = (0..people)
                .map(|person| format!("F P{person} 0 0 0 -9\n"))
                .collect();
            fs::write(path.with_extension("bim"), bim).unwrap();
            fs::write(path.with_extension("fam"), fam).unwrap();
            fs::write(&path, bed).unwrap();
            path
        }
    }

    fn read(outputs: ProjectionOutputPaths) -> Result<Written, MapDriverError> {
        let bytes = fs::read(&outputs.scores)?;
        let quality: Vec<Vec<String>> = fs::read_to_string(&outputs.quality)?
            .lines()
            .skip(1)
            .map(|line| line.split('\t').map(str::to_string).collect())
            .collect();
        let scores = bytes[32..32 + 8 * K * quality.len()]
            .chunks_exact(8)
            .map(|value| f64::from_le_bytes(value.try_into().unwrap()))
            .collect();
        Ok(Written { scores, quality })
    }

    fn genotype(call: f64) -> &'static str {
        if call.is_nan() {
            "./."
        } else {
            ["0/0", "0/1", "1/1"][call as usize]
        }
    }

    fn diploid(_: usize, reference: &str, alternate: &str, calls: &[f64]) -> Option<String> {
        let calls: String = calls
            .iter()
            .map(|&call| format!("\t{}", genotype(call)))
            .collect();
        Some(format!("{reference}\t{alternate}\t.\t.\t.\tGT{calls}"))
    }

    fn assert_close(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (found, expected) in found.iter().zip(expected) {
            assert!(
                (found - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
                "{found} for {expected}"
            );
        }
    }

    fn with_gaps(mut calls: Vec<f64>, share: f64) -> Vec<f64> {
        let mut draw = uniform(3);
        for call in &mut calls {
            if draw() < share {
                *call = f64::NAN;
            }
        }
        calls
    }

    /// A VCF, the .bed with its alleles in either order, and the .bed of the other
    /// strand hold the same calls and give the same coordinates.
    #[test]
    fn formats_orders_and_strands_agree() {
        let mut keys = snps(VARIANTS);
        keys.extend([
            key("2", 100, "A", "T"),
            key("2", 200, "C", "G"),
            key("X", 5, "T", "TA"),
        ]);
        let fixture = Fixture::new(keys.clone());
        let calls = with_gaps(cohort(7, keys.len(), 2), 0.1);
        let vcf = fixture
            .project(&fixture.vcf("a.vcf", &calls, diploid))
            .unwrap();
        let bed = fixture
            .project(&fixture.bed("a.bed", &calls, &keys))
            .unwrap();
        assert_eq!(vcf.scores, bed.scores);
        assert_eq!(vcf.quality, bed.quality);
        assert_eq!(bed.quality[3][0], "P3");

        let turned: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
        let swapped: Vec<VariantKey> = keys
            .iter()
            .map(|row| {
                let (first, second) = row.alleles.clone().unwrap();
                key(&row.chromosome, row.position, &second, &first)
            })
            .collect();
        let bed = fixture
            .project(&fixture.bed("b.bed", &turned, &swapped))
            .unwrap();
        assert_eq!(vcf.scores, bed.scores);

        let flip = |allele: &str| -> String {
            allele
                .chars()
                .map(|base| match base {
                    'A' => 'T',
                    'C' => 'G',
                    'G' => 'C',
                    _ => 'A',
                })
                .collect()
        };
        let flipped: Vec<VariantKey> = keys
            .iter()
            .map(|row| {
                let (first, second) = row.alleles.clone().unwrap();
                if first.len() + second.len() > 2 {
                    return row.clone();
                }
                key(&row.chromosome, row.position, &flip(&first), &flip(&second))
            })
            .collect();
        let bed = fixture
            .project(&fixture.bed("c.bed", &calls, &flipped))
            .unwrap();
        assert_eq!(vcf.scores, bed.scores);
    }

    /// A male's X calls have one allele in a VCF. They count twice, as in a .bed and
    /// in the data that the published models were fitted on.
    #[test]
    fn a_haploid_call_counts_like_the_homozygous_one() {
        let keys: Vec<VariantKey> = snps(VARIANTS)
            .iter()
            .map(|snp| key("X", snp.position, "A", "G"))
            .collect();
        let fixture = Fixture::new(keys);
        let calls: Vec<f64> = cohort(2, VARIANTS, 2)
            .iter()
            .map(|&call| if call == 1.0 { 2.0 } else { call })
            .collect();
        let diploid = fixture
            .project(&fixture.vcf("diploid.vcf", &calls, diploid))
            .unwrap();
        let haploid = fixture.vcf("haploid.vcf", &calls, |_, reference, alternate, calls| {
            let calls: String = calls
                .iter()
                .map(|&call| if call == 0.0 { "\t0" } else { "\t1" })
                .collect();
            Some(format!("{reference}\t{alternate}\t.\t.\t.\tGT{calls}"))
        });
        assert_eq!(fixture.project(&haploid).unwrap().scores, diploid.scores);
    }

    /// A record without an ALT, or with one that stands for any other allele, says
    /// that everyone called there has the reference.
    #[test]
    fn records_of_the_reference_alone_are_calls() {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = with_gaps(cohort(1, VARIANTS, 2), 0.1);
        let plain = fixture
            .project(&fixture.vcf("plain.vcf", &calls, diploid))
            .unwrap();
        for unnamed in [".", "<NON_REF>"] {
            let path = fixture.vcf(
                "all_sites.vcf",
                &calls,
                |at, reference, alternate, calls| {
                    let alternate = if calls[0] == 0.0 { unnamed } else { alternate };
                    diploid(at, reference, alternate, calls)
                },
            );
            let found = fixture.project(&path).unwrap();
            assert_eq!(found.scores, plain.scores, "{unnamed}");
            assert_eq!(found.quality, plain.quality, "{unnamed}");
        }
    }

    /// A gVCF gives the reference calls between its variants as blocks, whichever allele
    /// of the model the reference is. A block without reads says nothing, whatever it calls.
    #[test]
    fn the_blocks_of_a_gvcf_are_calls_at_every_position_they_cover() {
        use noodles_vcf::variant::io::Write as _;

        let fixture = Fixture::new(snps(VARIANTS));
        let mut calls = cohort(1, VARIANTS, 2);
        let missing = (100..VARIANTS - 1)
            .find(|&at| calls[at - 1] != 0.0 && calls[at] == 0.0 && calls[at + 1] == 0.0)
            .unwrap();
        for call in calls[missing..].iter_mut().take_while(|call| **call == 0.0) {
            *call = f64::NAN;
        }
        let known = |at: usize| !calls[at].is_nan() && calls[at] != 0.0;
        fn turn<'a>(turned: bool, first: &'a str, second: &'a str) -> (&'a str, &'a str) {
            if turned {
                (second, first)
            } else {
                (first, second)
            }
        }
        for turned in [false, true] {
            let full = fixture.vcf("full.vcf", &calls, |at, first, second, own| {
                let (reference, alternate) = turn(turned, first, second);
                diploid(at, reference, alternate, own)
            });
            let full = fixture.project(&full).unwrap();
            let blocks = fixture.vcf("blocks.vcf", &calls, |at, first, second, own| {
                let (reference, alternate) = turn(turned, first, second);
                let next = (at + 1..VARIANTS).find(|&next| known(next));
                let last = next.unwrap_or(VARIANTS) - 1;
                // Each block reaches into the next variant's record, which goes first.
                let end = fixture.keys[last].position + 10;
                let block = |base: &str, call: f64| {
                    let reads = if call.is_nan() { 0 } else { 9 };
                    format!("{base}\t<NON_REF>\t.\t.\tEND={end}\tGT:DP\t0/0:{reads}")
                };
                if !known(at) {
                    return (at == 0).then(|| block(reference, calls[0]));
                }
                let own = diploid(at, reference, &format!("{alternate},<NON_REF>"), own)?;
                if last == at {
                    return Some(own);
                }
                let (start, block) = (fixture.keys[at].position + 1, block("N", calls[at + 1]));
                Some(format!("{own}\n1\t{start}\t.\t{block}"))
            });
            let binary = blocks.with_extension("bcf");
            let mut reader =
                noodles_vcf::io::Reader::new(fs::read(&blocks).map(std::io::Cursor::new).unwrap());
            let header = reader.read_header().unwrap();
            let mut writer = noodles_bcf::io::Writer::new(fs::File::create(&binary).unwrap());
            writer.write_header(&header).unwrap();
            for record in reader.records() {
                writer
                    .write_variant_record(&header, &record.unwrap())
                    .unwrap();
            }
            writer.try_finish().unwrap();
            for path in [&blocks, &binary] {
                let found = fixture.project(path).unwrap();
                assert_close(&found.scores, &full.scores);
                assert_eq!(
                    found.quality,
                    full.quality,
                    "{} turned {turned}",
                    path.display()
                );
            }
        }
    }

    /// Someone with a third allele has it instead of the one a record is not about. So
    /// they stand at one place whether a VCF gives a site's ALTs in one record or in one
    /// each, or a `.bed` holds what was made of either.
    #[test]
    fn a_third_allele_reads_alike_in_one_record_in_two_and_in_a_bed() {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = cohort(1, VARIANTS, 2);
        let third = |at: usize, calls: &[f64]| at % 20 == 0 && calls[0] == 1.0;
        assert!((0..VARIANTS).any(|at| third(at, &calls[at..])));
        let bed = fixture.bed("third.bed", &calls, &fixture.keys);
        let one = fixture.vcf("one.vcf", &calls, |at, reference, alternate, own| {
            if !third(at, own) {
                return diploid(at, reference, alternate, own);
            }
            Some(format!("{reference}\t{alternate},T\t.\t.\t.\tGT\t1/2"))
        });
        let two = fixture.vcf("two.vcf", &calls, |at, reference, alternate, own| {
            let first = diploid(at, reference, alternate, own)?;
            if !third(at, own) {
                return Some(first);
            }
            let second = diploid(at, reference, "T", own)?;
            let position = fixture.keys[at].position;
            Some(format!("{first}\n1\t{position}\t.\t{second}"))
        });
        let expected = fixture.project(&bed).unwrap();
        for path in [&one, &two] {
            let found = fixture.project(path).unwrap();
            assert_close(&found.scores, &expected.scores);
            assert_eq!(found.quality, expected.quality, "{}", path.display());
        }
    }

    /// A file of variant sites leaves out exactly the calls that are homozygous for
    /// the reference. Treating those as missing moves everyone, so it is refused, and
    /// with the flag it gives what the full file gives.
    #[test]
    fn a_file_of_variant_sites_is_refused_unless_absent_means_reference() {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = cohort(1, VARIANTS, 2);
        let full = fixture
            .project(&fixture.vcf("full.vcf", &calls, diploid))
            .unwrap();
        let sites = fixture.vcf("sites.vcf", &calls, |at, reference, alternate, calls| {
            (calls[0] != 0.0)
                .then(|| diploid(at, reference, alternate, calls))
                .flatten()
        });
        // The same sites as a fileset, its first allele the rarer in the file, as
        // plink 1.9 writes them, so that nobody is homozygous for the first.
        let listed: Vec<usize> = (0..VARIANTS).filter(|&at| calls[at] != 0.0).collect();
        let rows: Vec<VariantKey> = listed.iter().map(|&at| fixture.keys[at].clone()).collect();
        let listed: Vec<f64> = listed.iter().map(|&at| calls[at]).collect();
        let fileset = fixture.bed("sites.bed", &listed, &rows);
        for path in [&sites, &fileset] {
            let refusal = fixture.project(path).err().expect("a refusal").to_string();
            assert!(refusal.contains("--absent-is-reference"), "{refusal}");
            let request = ProjectRequest {
                absent_is_reference: true,
                ..fixture.request(path)
            };
            let filled = read(run_project(&request).unwrap()).unwrap();
            assert_close(&filled.scores, &full.scores);
            assert_eq!(filled.quality[0][1], VARIANTS.to_string());
        }
    }

    /// A model fitted on a fileset may list the reference second at a few variants. Where
    /// a file names both alleles that is seen, and where it names none, as inside a gVCF's
    /// blocks and at variants it leaves out, it is not. So one such variant is enough to
    /// refuse the file, which would have been read backwards there.
    #[test]
    fn one_variant_listed_the_other_way_round_stops_reading_unnamed_references() {
        let calls = cohort(1, VARIANTS, 2);
        let turned = (50..VARIANTS).find(|&at| calls[at] == 2.0).unwrap();
        let mut keys = snps(VARIANTS);
        keys[turned] = key("1", keys[turned].position, "G", "A");
        let fixture = Fixture::new(keys);
        let full = |at: usize, own: &[f64]| diploid(at, "A", "G", own);
        let every = fixture.vcf("full.vcf", &calls, |at, _, _, own| full(at, own));
        let straight = fixture.bed("full.bed", &calls, &snps(VARIANTS));
        assert_close(
            &fixture.project(&every).unwrap().scores,
            &fixture.project(&straight).unwrap().scores,
        );
        // One block for each run of variants at which they have two references.
        let blocks = fixture.vcf("blocks.vcf", &calls, |at, _, _, own| {
            if calls[at] != 0.0 {
                return full(at, own);
            }
            let run = calls[at..].iter().take_while(|&&call| call == 0.0).count();
            let end = fixture.keys[at + run - 1].position;
            (at == 0 || calls[at - 1] != 0.0)
                .then(|| format!("A\t<NON_REF>\t.\t.\tEND={end}\tGT\t0/0"))
        });
        let refusal = fixture
            .project(&blocks)
            .err()
            .expect("a refusal")
            .to_string();
        assert!(refusal.contains("in blocks"), "{refusal}");
        let sites = fixture.vcf("sites.vcf", &calls, |at, _, _, own| {
            (calls[at] != 0.0).then(|| full(at, own)).flatten()
        });
        let listed: Vec<usize> = (0..VARIANTS).filter(|&at| calls[at] != 0.0).collect();
        let rows: Vec<VariantKey> = listed
            .iter()
            .map(|&at| snps(VARIANTS)[at].clone())
            .collect();
        let written: Vec<f64> = listed.iter().map(|&at| calls[at]).collect();
        for path in [&sites, &fixture.bed("sites.bed", &written, &rows)] {
            let request = ProjectRequest {
                absent_is_reference: true,
                ..fixture.request(path)
            };
            let refusal = run_project(&request).err().expect("a refusal").to_string();
            assert!(refusal.contains("on the same side"), "{refusal}");
        }
    }

    /// The calls of failed records count, and are as if nobody had been called there when they are asked to
    /// be missing, in a VCF as in a `.pgen`.
    #[test]
    fn calls_of_failed_records_are_missing_on_request() {
        const PEOPLE: usize = 6;
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = cohort(PEOPLE, VARIANTS, 2);
        let filter = |at: usize| if at % 3 == 1 { "q10" } else { "PASS" };
        let mut gaps = calls.clone();
        for (at, calls) in gaps.chunks_exact_mut(PEOPLE).enumerate() {
            if filter(at) == "q10" {
                calls.fill(f64::NAN);
            }
        }
        let vcf = fixture.vcf("failed.vcf", &calls, |at, reference, alternate, own| {
            let fields = diploid(at, reference, alternate, own)?;
            Some(fields.replacen("\t.\t.\t.\t", &format!("\t.\t{}\t.\t", filter(at)), 1))
        });
        let pgen = fixture.pgen("failed", &calls, &fixture.keys, filter);

        let expected = [&calls, &gaps].map(|calls| fixture.project(&fixture.vcf("plain.vcf", calls, diploid)).unwrap());
        assert_ne!(expected[0].quality, expected[1].quality);
        for genotypes in [&vcf, &pgen] {
            for (set_failed_calls_missing, expected) in [false, true].into_iter().zip(&expected) {
                let request = ProjectRequest {
                    set_failed_calls_missing,
                    genome_build: Some(GenomeBuild::Grch38),
                    ..fixture.request(genotypes)
                };
                let projected = read(run_project(&request).unwrap()).unwrap();
                assert_close(&projected.scores, &expected.scores);
                assert_eq!(projected.quality, expected.quality);
            }
        }
        let request = ProjectRequest {
            set_failed_calls_missing: true,
            ..fixture.request(&pgen.with_extension("bed"))
        };
        let refusal = run_project(&request).err().expect("a refusal").to_string();
        assert!(refusal.contains("has no FILTER"), "{refusal}");
    }

    /// Of two records of one variant, the one in which nobody has a call, or whose calls a filter leaves
    /// out, gives way to the other.
    #[test]
    fn a_record_without_calls_gives_way_to_another_of_its_variant() {
        const PEOPLE: usize = 6;
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = cohort(PEOPLE, VARIANTS, 2);
        let expected = fixture.project(&fixture.vcf("once.vcf", &calls, diploid)).unwrap();
        let twice = |name: &str, filter: &str, first: [f64; PEOPLE]| {
            fixture.vcf(name, &calls, |at, reference, alternate, own| {
                let key = &fixture.keys[at];
                let before = diploid(at, reference, alternate, &first)?;
                let before = before.replacen("\t.\t.\t.\t", &format!("\t.\t{filter}\t.\t"), 1);
                let after = diploid(at, reference, alternate, own)?;
                Some(format!("{before}\n{}\t{}\t.\t{after}", key.chromosome, key.position))
            })
        };
        let keys: Vec<VariantKey> = fixture.keys.iter().flat_map(|key| [key.clone(), key.clone()]).collect();
        let doubled: Vec<f64> = calls.chunks_exact(PEOPLE).flat_map(|own| [&[0.0; PEOPLE][..], own].concat()).collect();
        for genotypes in [
            twice("gaps.vcf", "PASS", [f64::NAN; PEOPLE]),
            twice("failed.vcf", "q10", [0.0; PEOPLE]),
            fixture.pgen("twice", &doubled, &keys, |row| if row % 2 == 0 { "q10" } else { "PASS" }),
        ] {
            let request = ProjectRequest {
                set_failed_calls_missing: true,
                genome_build: Some(GenomeBuild::Grch38),
                ..fixture.request(&genotypes)
            };
            let projected = read(run_project(&request).unwrap()).unwrap();
            assert_close(&projected.scores, &expected.scores);
            assert_eq!(projected.quality, expected.quality, "{}", genotypes.display());
        }
    }

    /// Someone may have no variant with two copies of one of its alleles. A file that has
    /// every variant of the model leaves none out, so it is not taken for one that does.
    #[test]
    fn a_file_with_every_variant_leaves_none_out() {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls: Vec<f64> = cohort(1, VARIANTS, 2)
            .iter()
            .map(|call| call.min(1.0))
            .collect();
        let others: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
        for (name, calls) in [("no_second", &calls), ("no_first", &others)] {
            let bed = fixture.bed(&format!("{name}.bed"), calls, &fixture.keys);
            let vcf = fixture.vcf(&format!("{name}.vcf"), calls, diploid);
            let expected = fixture.project(&bed).unwrap();
            assert_close(&fixture.project(&vcf).unwrap().scores, &expected.scores);
            let request = ProjectRequest {
                absent_is_reference: true,
                ..fixture.request(&bed)
            };
            let told = read(run_project(&request).unwrap()).unwrap();
            assert_eq!(told.scores, expected.scores);
        }
    }

    /// One person's .bed as plink 1.9 writes it: the first allele is the rarer, or 0
    /// where there is no other. Nobody is homozygous for a first allele, and yet
    /// nothing is left out.
    #[test]
    fn a_person_alone_in_a_plink_fileset_is_complete() {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = cohort(1, VARIANTS, 2);
        let full = fixture
            .project(&fixture.vcf("full.vcf", &calls, diploid))
            .unwrap();
        let (rows, written): (Vec<VariantKey>, Vec<f64>) = fixture
            .keys
            .iter()
            .zip(&calls)
            .map(|(row, &call)| match call as usize {
                0 => (key("1", row.position, "0", "A"), 2.0),
                1 => (row.clone(), 1.0),
                _ => (key("1", row.position, "0", "G"), 2.0),
            })
            .unzip();
        let found = fixture
            .project(&fixture.bed("alone.bed", &written, &rows))
            .unwrap();
        assert_eq!(found.scores, full.scores);
    }

    /// The strand of a VCF is taken from its first SNPs, and the pass is repeated when
    /// the rest of the file contradicts them.
    #[test]
    fn a_vcf_that_changes_strand_late_is_read_again() {
        let mut keys = snps(TELLING_SNPS + 600);
        for at in (0..keys.len()).step_by(50) {
            keys[at] = key("1", keys[at].position, "A", "T");
        }
        let fixture = Fixture::new(keys.clone());
        let calls = cohort(2, keys.len(), 2);
        let late = |at: usize| at >= TELLING_SNPS + 100;
        let path = fixture.vcf(
            "late.vcf",
            &calls,
            |at, reference, alternate, calls| match alternate {
                "G" if late(at) => diploid(at, "T", "C", calls),
                _ => diploid(at, reference, alternate, calls),
            },
        );
        let model = ProjectionModel::load(&fixture.model).unwrap();
        let dataset = GenotypeDataset::open_to_project(&path, None).unwrap();
        let place = |round: usize| {
            let mut genotypes = Genotypes::open(&dataset, &model, None, false).unwrap();
            genotypes.round = round;
            let mut projector = Projector::new(&model, 0..2);
            let mut census = Census::new(&dataset);
            genotypes.feed(&mut projector, Some(&mut census)).unwrap();
            assert_eq!(
                genotypes.conventions.map(|found| found.strand),
                Some(Strand::Mixed)
            );
            (census.variants, projector.finish(&[]).unwrap().scores)
        };
        let whole = place(usize::MAX);
        assert_eq!(whole.0, keys.len() - keys.len().div_ceil(50));
        assert_eq!(place(BLOCK), whole);
    }

    /// Projecting people in groups, as little memory forces, changes nothing.
    #[test]
    fn groups_of_people_get_the_scores_of_the_whole() {
        let fixture = Fixture::new(snps(VARIANTS));
        let people = PEOPLE + 9;
        let calls = with_gaps(cohort(people, VARIANTS, 2), 0.02);
        let path = fixture.bed("many.bed", &calls, &fixture.keys);
        let model = ProjectionModel::load(&fixture.model).unwrap();
        let dataset = GenotypeDataset::open_to_project(&path, None).unwrap();
        let mut genotypes = Genotypes::open(&dataset, &model, None, false).unwrap();
        let mut place = |people: Range<usize>| {
            let mut projector = Projector::new(&model, people);
            genotypes.feed(&mut projector, None).unwrap();
            projector.finish(&[]).unwrap().scores
        };
        let whole = place(0..people);
        let mut parts = place(0..PEOPLE);
        parts.extend(place(PEOPLE..people));
        assert_eq!(parts, whole);
    }

    #[test]
    fn a_dataset_without_the_model_is_refused() {
        let fixture = Fixture::new(snps(VARIANTS));
        let elsewhere: Vec<VariantKey> = (1..100).map(|at| key("9", at, "A", "G")).collect();
        let path = fixture.bed("elsewhere.bed", &cohort(2, 99, 2), &elsewhere);
        let refusal = fixture.project(&path).err().expect("a refusal").to_string();
        assert!(
            refusal.contains("none of the model's 700 variants"),
            "{refusal}"
        );
    }
}
