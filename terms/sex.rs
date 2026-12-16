use std::collections::HashSet;
use std::fs::File;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use memmap2::Mmap;
use rayon::prelude::*;
use thiserror::Error;

use crate::adapt_plink2::{GenomeBuild, PvarRowRun};
use crate::map::fit::VariantBlockSource;
use crate::map::io::{
    DatasetBlockSource, GenotypeDataset, GenotypeIoError, PgenDataset, PlinkDataset, PlinkIoError,
    SampleRecord, SelectionPlan,
};
use crate::map::variant_filter::VariantKey;
use crate::shared::files::BedSource;
use crate::terms::sex_call::{
    EvidenceCounts, LocusClass, Panel, Sex, SexCall, X_WINDOW, call_panel,
};
use crate::terms::sex_counts::{BedRows, count_evidence};
use crate::terms::sex_reader::VariantScan;

#[derive(Debug, Error)]
pub enum SexInferenceError {
    #[error("genotype I/O error: {0}")]
    Dataset(#[from] GenotypeIoError),
    #[error(
        "the PLINK filesets in {directory} list different samples: {first} and {other} do not match"
    )]
    MismatchedFilesetSamples {
        directory: String,
        first: String,
        other: String,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "variant stream yielded more variants than expected (expected {expected}, observed {observed})"
    )]
    VariantOverflow { expected: usize, observed: usize },
    #[error(
        "variant stream terminated early (processed {observed} of {expected} expected variants)"
    )]
    VariantUnderflow { expected: usize, observed: usize },
    #[error(
        "no variants on chromosomes 1 to 22: sex is read from the X and Y calls relative to the autosomes, so give a file, or a directory of per-chromosome files, that has some"
    )]
    NoAutosomes,
    #[error(
        "the X and Y coordinates disagree on the genome build: X reaches {max_x}, past the end of GRCh37's chrX, while Y reaches {max_y}, past the end of GRCh38's chrY; pass --build 37 or --build 38"
    )]
    ConflictingBuildEvidence { max_x: u64, max_y: u64 },
    #[error(
        "position {position} on {chromosome} is past the end of that chromosome in both GRCh37 and GRCh38, so the genome build is neither; lift the file over, or pass --build 37 or --build 38 to use that build's pseudoautosomal boundaries"
    )]
    UnsupportedBuild { chromosome: char, position: u64 },
}

/// One sample's sex call and the calls it was read from.
#[derive(Debug, Clone, PartialEq)]
pub struct SexInferenceRecord {
    pub individual_id: String,
    pub call: SexCall,
    pub(super) counts: EvidenceCounts,
}

/// The rows sex inference reads: every X and Y row in the PAR or the non-PAR body,
/// and an even sample of the autosomes.
#[derive(Debug, Clone)]
struct SexVariantSelection {
    /// Each selected row, ascending, with the counter it feeds.
    rows: Vec<(usize, LocusClass)>,
    panel: Panel,
}

/// How sex inference reads a variant's chromosome label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LocusChromosome {
    Autosome,
    X,
    Y,
    /// The X pseudoautosomal regions under a code of their own: PLINK's `25` or
    /// `XY`, or plink2's `PAR1` and `PAR2` contigs. Positions are X coordinates.
    XPar,
}

/// Chromosome class and position of every variant, in file order.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct VariantLoci {
    pub(super) chroms: Vec<Option<LocusChromosome>>,
    pub(super) positions: Vec<u64>,
}

impl VariantLoci {
    fn from_keys(keys: &[VariantKey]) -> Self {
        Self {
            chroms: keys
                .iter()
                .map(|key| classify_chromosome(&key.chromosome))
                .collect(),
            positions: keys.iter().map(|key| key.position).collect(),
        }
    }

    /// The loci of a PLINK 1 fileset, read from its `.bim` without building a key
    /// per variant. A label is classified exactly as its normalized key would be,
    /// once per run of rows that share it.
    fn from_bim(dataset: &PlinkDataset) -> Result<Self, PlinkIoError> {
        if let Some(loci) = Self::scan_local_bim(dataset, BIM_SCAN_CHUNK_BYTES) {
            return Ok(loci);
        }
        let mut loci = Self {
            chroms: Vec::with_capacity(dataset.n_variants()),
            positions: Vec::with_capacity(dataset.n_variants()),
        };
        let mut label = String::new();
        let mut class = None;
        dataset.for_each_variant_position(|chromosome, position| {
            if chromosome != label {
                label.clear();
                label.push_str(chromosome);
                class = classify_chromosome(&VariantKey::new(chromosome, position).chromosome);
            }
            loci.chroms.push(class);
            loci.positions.push(position);
        })?;
        Ok(loci)
    }

    /// [`VariantLoci::from_bim`] for a local `.bim`: the file is mapped and
    /// scanned in parallel chunks, each extended to the end of its last line.
    ///
    /// `PlinkDataset::open` has already validated every line, so this pass only
    /// looks for the label and position columns. It finds them as
    /// `split_whitespace` does, and skips the lines `PlinkVariantRecordIter`
    /// skips. It returns `None` when the path is not a local file or the scan
    /// does not reproduce the validated shape, and the caller then reads through
    /// the record reader, which reports whatever changed.
    fn scan_local_bim(dataset: &PlinkDataset, chunk_bytes: usize) -> Option<Self> {
        let file = File::open(dataset.bim_path()).ok()?;
        // SAFETY: the map is read-only and dropped before this returns. As with
        // the `.bed` map, the file must not be truncated while it is mapped.
        let map = unsafe { Mmap::map(&file) }.ok()?;
        let text: &[u8] = &map;

        let mut bounds = vec![0];
        let mut search_from = chunk_bytes.max(1);
        while search_from < text.len() {
            let Some(offset) = memchr::memchr(b'\n', &text[search_from..]) else {
                break;
            };
            let end = search_from + offset + 1;
            bounds.push(end);
            search_from = end + chunk_bytes.max(1);
        }
        if bounds.last() != Some(&text.len()) {
            bounds.push(text.len());
        }

        let chunks: Vec<Option<Self>> = bounds
            .par_windows(2)
            .map(|chunk| scan_bim_chunk(&text[chunk[0]..chunk[1]]))
            .collect();
        let mut loci = Self {
            chroms: Vec::with_capacity(dataset.n_variants()),
            positions: Vec::with_capacity(dataset.n_variants()),
        };
        for chunk in chunks {
            let chunk = chunk?;
            loci.chroms.extend_from_slice(&chunk.chroms);
            loci.positions.extend_from_slice(&chunk.positions);
        }
        (loci.positions.len() == dataset.n_variants()).then_some(loci)
    }

    /// The loci of a `.pgen`'s rows, from the rows its variant plan read, without
    /// building a key per row. A label is classified as its normalized key would be,
    /// once per run of rows that share it.
    fn from_pvar_rows(rows: &[PvarRowRun]) -> Self {
        let n_rows = rows.iter().map(|run| run.positions.len()).sum();
        let mut loci = Self {
            chroms: Vec::with_capacity(n_rows),
            positions: Vec::with_capacity(n_rows),
        };
        for run in rows {
            let class = run.positions.first().and_then(|&position| {
                classify_chromosome(&VariantKey::new(&run.chrom, position).chromosome)
            });
            loci.chroms
                .extend(std::iter::repeat_n(class, run.positions.len()));
            loci.positions.extend_from_slice(&run.positions);
        }
        loci
    }
}

/// Bytes of `.bim` text per parallel scan chunk, before a chunk is extended to
/// the end of its last line.
const BIM_SCAN_CHUNK_BYTES: usize = 1 << 20;

/// The loci of every line in one chunk of `.bim` text, or `None` if a line has
/// no label or no `u64` position.
fn scan_bim_chunk(text: &[u8]) -> Option<VariantLoci> {
    let mut loci = VariantLoci::default();
    let mut label: &[u8] = &[];
    let mut class = None;
    let mut rest = text;
    while !rest.is_empty() {
        let line = match memchr::memchr(b'\n', rest) {
            Some(end) => {
                let line = &rest[..end];
                rest = &rest[end + 1..];
                line
            }
            None => std::mem::take(&mut rest),
        };
        // `LocalTextSource` drops the newline and one carriage return, and the
        // record reader skips lines that are only ASCII whitespace.
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let (line_label, position) = bim_label_and_position(line)?;
        if loci.positions.is_empty() || line_label != label {
            label = line_label;
            class = classify_chromosome(
                &VariantKey::new(str::from_utf8(line_label).ok()?, position).chromosome,
            );
        }
        loci.chroms.push(class);
        loci.positions.push(position);
    }
    Some(loci)
}

/// A `.bim` line's label and position columns, found as `split_whitespace`
/// finds them.
fn bim_label_and_position(line: &[u8]) -> Option<(&[u8], u64)> {
    let (label, position) = if line.is_ascii() {
        // On ASCII text `split_whitespace` splits on exactly these bytes.
        let mut fields = line
            .split(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r'))
            .filter(|field| !field.is_empty());
        let label = fields.next()?;
        (label, fields.nth(2)?)
    } else {
        let mut fields = str::from_utf8(line).ok()?.split_whitespace();
        let label = fields.next()?;
        (label.as_bytes(), fields.nth(2)?.as_bytes())
    };
    Some((label, str::from_utf8(position).ok()?.parse().ok()?))
}

/// Autosomal rows sampled as the baseline: as many as the X has, between these two.
/// Panels with more X rows have rarer variants, and need more rows to hold enough
/// heterozygous calls.
const AUTOSOME_SAMPLE: (usize, usize) = (2_000, 20_000);

impl SexVariantSelection {
    fn from_loci(loci: &VariantLoci, build: GenomeBuild) -> Result<Self, SexInferenceError> {
        let mut rows = Vec::new();
        let mut autosomes = Vec::new();
        let mut x_windows = HashSet::new();
        for (row, (&chrom, &position)) in loci.chroms.iter().zip(&loci.positions).enumerate() {
            let class = match chrom {
                Some(LocusChromosome::Autosome) => {
                    autosomes.push(row);
                    continue;
                }
                Some(LocusChromosome::X) => LocusClass::of_x(build, position),
                Some(LocusChromosome::Y) => LocusClass::of_y(build, position),
                // A row coded pseudoautosomal counts only inside the build's PAR
                // intervals. Elsewhere its label and position disagree, and filing it
                // under non-PAR X would read a male's diploid calls as heterozygous
                // X evidence.
                Some(LocusChromosome::XPar) => {
                    LocusClass::of_x(build, position).filter(|&class| class == LocusClass::XPar)
                }
                None => None,
            };
            if class == Some(LocusClass::XNonPar) {
                x_windows.insert(position / X_WINDOW);
            }
            rows.extend(class.map(|class| (row, class)));
        }
        if autosomes.is_empty() {
            return Err(SexInferenceError::NoAutosomes);
        }
        let of_class =
            |rows: &[(usize, LocusClass)], wanted| rows.iter().filter(|row| row.1 == wanted).count();
        let x_non_par = of_class(&rows, LocusClass::XNonPar);
        let sampled = x_non_par
            .clamp(AUTOSOME_SAMPLE.0, AUTOSOME_SAMPLE.1)
            .min(autosomes.len());
        rows.extend((0..sampled).map(|i| {
            (
                autosomes[i * autosomes.len() / sampled],
                LocusClass::Autosome,
            )
        }));
        rows.sort_unstable_by_key(|&(row, _)| row);

        let panel = Panel {
            autosomes: sampled as u64,
            y_non_par: of_class(&rows, LocusClass::YNonPar) as u64,
            x_windows: x_windows.len() as u64,
        };
        Ok(Self { rows, panel })
    }
}

const SEX_TSV_HEADER: &str = concat!(
    "IID\tSex\tX_Copies\tY_Chromosome\tX_AutoHet_Ratio\tY_Density\tAuto_Valid\tAuto_Het\t",
    "X_NonPAR_Valid\tX_NonPAR_Het\tY_NonPAR_Valid\tY_PAR_Valid\tBuild",
);

/// Seconds between progress lines where standard error is not a terminal.
const PLAIN_PROGRESS_INTERVAL: Duration = Duration::from_secs(30);

enum TermsProgress {
    Terminal(ProgressBar),
    /// A line at most every [`PLAIN_PROGRESS_INTERVAL`], so a log stays short.
    Plain {
        last_line: Instant,
    },
    Silent,
}

impl TermsProgress {
    fn new(total_variants: usize, enabled: bool) -> Self {
        if !enabled {
            return Self::Silent;
        }
        let total = total_variants as u64;
        if std::io::stderr().is_terminal() {
            let pb =
                ProgressBar::with_draw_target(Some(total), ProgressDrawTarget::stderr_with_hz(20));
            let style = ProgressStyle::with_template(
                "{msg} [{bar:40.cyan/blue}] {pos:>7}/{len:7} ({percent:>3}%)",
            )
            .expect("progress template should be valid")
            .progress_chars("█▉▊▋▌▍▎▏  ");
            pb.set_style(style);
            pb.set_message("Inferring sex");
            Self::Terminal(pb)
        } else {
            Self::Plain {
                last_line: Instant::now(),
            }
        }
    }

    fn update(&mut self, processed: usize, total_variants: usize) {
        match self {
            Self::Terminal(pb) => pb.set_position(processed.min(total_variants) as u64),
            Self::Plain { last_line } if last_line.elapsed() >= PLAIN_PROGRESS_INTERVAL => {
                *last_line = Instant::now();
                eprintln!("Inferring sex: {processed} of {total_variants} variants read");
            }
            Self::Plain { .. } | Self::Silent => {}
        }
    }

    fn finish(self) {
        if let Self::Terminal(pb) = self {
            pb.finish_with_message("Inferred sex");
        }
    }
}

/// Infers every sample's sex and writes the table beside the genotypes. Returns the
/// table's path.
pub fn infer_sex_to_tsv(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
) -> Result<PathBuf, SexInferenceError> {
    crate::files::forget_remote_text();
    let input = open_inference_input(genotype_path, force_build)?;
    // Refuse before inference when the table could not be saved, typically a
    // default location beside read-only inputs.
    let default_output = input.output_path();
    crate::output::ensure_output_writable(&default_output)?;
    let (build, records) = input.infer(force_build, true)?;

    write_results(&default_output, &records, build)?;
    report_calls(&records);

    Ok(default_output)
}

/// Identical to [`infer_sex_to_tsv`] but writes the sex TSV at an explicit
/// caller-provided path instead of `dataset.output_path("sex.tsv")`. Used by
/// `gnomon sex --out PREFIX`, and so by `gnomon all --out PREFIX`.
pub fn infer_sex_to_tsv_at(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    output_path: &Path,
) -> Result<PathBuf, SexInferenceError> {
    // Refuse before inference when the table could not be saved.
    crate::output::ensure_output_writable(output_path)?;
    let (_, build, records) = infer_records(genotype_path, force_build, true)?;

    write_results(output_path, &records, build)?;
    report_calls(&records);

    Ok(output_path.to_path_buf())
}

/// The first sample's sex, or `None` when the dataset has no samples.
pub fn infer_first_sample_sex(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
) -> Result<Option<Sex>, SexInferenceError> {
    crate::files::forget_remote_text();
    let (_, _, records) = infer_records(genotype_path, force_build, false)?;
    Ok(records.first().map(|record| record.call.sex))
}

/// Infers sex for every sample of `genotype_path`, returning the table's default
/// output path, the build used and one record per sample.
fn infer_records(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    show_progress: bool,
) -> Result<(PathBuf, GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
    let input = open_inference_input(genotype_path, force_build)?;
    let (build, records) = input.infer(force_build, show_progress)?;
    Ok((input.output_path(), build, records))
}

/// What sex inference reads: one dataset, or a directory of PLINK 1 filesets,
/// such as one per chromosome, read as one. A PGEN comes with the loci of its rows,
/// read from its `.pvar` with the variant plan.
enum InferenceInput {
    Dataset {
        dataset: GenotypeDataset,
        pvar_rows: Vec<PvarRowRun>,
    },
    PlinkDirectory {
        directory: PathBuf,
        filesets: Vec<PlinkDataset>,
    },
}

impl InferenceInput {
    /// The table's default location. As for a directory of VCF files, a
    /// directory's table goes inside it.
    fn output_path(&self) -> PathBuf {
        match self {
            Self::Dataset { dataset, .. } => dataset.output_path("sex.tsv"),
            Self::PlinkDirectory { directory, .. } => directory.join("sex.tsv"),
        }
    }

    fn infer(
        &self,
        force_build: Option<GenomeBuild>,
        show_progress: bool,
    ) -> Result<(GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
        match self {
            Self::Dataset { dataset, pvar_rows } => {
                infer_dataset_records(dataset, pvar_rows, force_build, show_progress)
            }
            Self::PlinkDirectory { filesets, .. } => {
                infer_directory_records(filesets, force_build, show_progress)
            }
        }
    }
}

fn open_inference_input(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
) -> Result<InferenceInput, SexInferenceError> {
    if let Some(beds) = plink_fileset_directory(genotype_path)? {
        let filesets = beds
            .iter()
            .map(PlinkDataset::open)
            .collect::<Result<Vec<_>, _>>()
            .map_err(GenotypeIoError::from)?;
        ensure_same_samples(genotype_path, &filesets)?;
        return Ok(InferenceInput::PlinkDirectory {
            directory: genotype_path.to_path_buf(),
            filesets,
        });
    }
    let (dataset, pvar_rows) = GenotypeDataset::open_with_pvar_rows(genotype_path, force_build)?;
    Ok(InferenceInput::Dataset { dataset, pvar_rows })
}

fn infer_dataset_records(
    dataset: &GenotypeDataset,
    pvar_rows: &[PvarRowRun],
    force_build: Option<GenomeBuild>,
    show_progress: bool,
) -> Result<(GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
    // A local VCF or BCF is read from its own bytes where they allow it, and
    // through the record reader where they do not.
    let scan = match dataset {
        GenotypeDataset::Variants(variants) => VariantScan::read(variants),
        _ => None,
    };
    let (loci, scan) = match (dataset, scan) {
        (_, Some((loci, scan))) => (loci, Some(scan)),
        (GenotypeDataset::Plink(plink), None) => (
            VariantLoci::from_bim(plink).map_err(GenotypeIoError::from)?,
            None,
        ),
        (GenotypeDataset::Pgen(pgen), None) => {
            let loci = VariantLoci::from_pvar_rows(pvar_rows);
            let (expected, observed) = (pgen.n_variants(), loci.positions.len());
            if observed < expected {
                return Err(SexInferenceError::VariantUnderflow { expected, observed });
            }
            if observed > expected {
                return Err(SexInferenceError::VariantOverflow { expected, observed });
            }
            (loci, None)
        }
        (_, None) => (
            VariantLoci::from_keys(&dataset.variant_keys_for_plan(&SelectionPlan::All)?),
            None,
        ),
    };
    let build = resolve_build(force_build, &loci)?;
    let selection = SexVariantSelection::from_loci(&loci, build)?;
    let records = match dataset {
        GenotypeDataset::Plink(plink) => collect_packed_inference(
            plink.samples(),
            &[PackedPart::bed(plink, 0)],
            &selection,
            show_progress,
        )?,
        GenotypeDataset::Pgen(pgen) => collect_packed_inference(
            pgen.samples(),
            &[PackedPart::pgen(pgen)],
            &selection,
            show_progress,
        )?,
        GenotypeDataset::Variants(_) => {
            let scanned = match &scan {
                Some(scan) => {
                    collect_scanned_inference(dataset.samples(), scan, &selection, show_progress)
                }
                None => None,
            };
            match scanned {
                Some(records) => records,
                None => collect_inference(dataset, &selection, show_progress)?,
            }
        }
    };
    Ok((build, records))
}

/// Infers sex across PLINK 1 filesets that list the same samples.
fn infer_directory_records(
    filesets: &[PlinkDataset],
    force_build: Option<GenomeBuild>,
    show_progress: bool,
) -> Result<(GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
    // The filesets read as one: rows numbered across them in natural file
    // order, so build inference and autosome sampling see every row at once.
    let mut loci = VariantLoci::default();
    let mut parts = Vec::with_capacity(filesets.len());
    for fileset in filesets {
        parts.push(PackedPart::bed(fileset, loci.positions.len()));
        let fileset_loci = VariantLoci::from_bim(fileset).map_err(GenotypeIoError::from)?;
        loci.chroms.extend(fileset_loci.chroms);
        loci.positions.extend(fileset_loci.positions);
    }
    let build = resolve_build(force_build, &loci)?;
    let selection = SexVariantSelection::from_loci(&loci, build)?;
    let samples = filesets.first().map_or(&[][..], PlinkDataset::samples);
    let records = collect_packed_inference(samples, &parts, &selection, show_progress)?;
    Ok((build, records))
}

/// The build `force_build` names, or the one the X and Y positions imply. A
/// guess that some locus contests is warned about; coordinates that prove both
/// builds are refused, since either choice would miscount someone's PAR calls.
fn resolve_build(
    force_build: Option<GenomeBuild>,
    loci: &VariantLoci,
) -> Result<GenomeBuild, SexInferenceError> {
    let evidence = infer_build(loci);
    if let Some(build) = force_build {
        if matches!(evidence, BuildEvidence::Proven(proven) if proven != build) {
            eprintln!(
                "Warning: some X or Y positions do not exist in {build}, the build given with --build; the file looks like the other build."
            );
        }
        return Ok(build);
    }
    match evidence {
        BuildEvidence::Proven(build) => {
            eprintln!("Genome build: {build}, from the X and Y positions");
            Ok(build)
        }
        BuildEvidence::Guessed { build, contested } => {
            eprintln!("Genome build: {build}, assumed");
            if contested {
                eprintln!(
                    "Warning: no X or Y position proves the genome build, and some lie where the pseudoautosomal boundaries of GRCh37 and GRCh38 differ; pass --build 37 or --build 38 if {build} is wrong."
                );
            }
            Ok(build)
        }
        BuildEvidence::Neither {
            chromosome,
            position,
        } => Err(SexInferenceError::UnsupportedBuild {
            chromosome,
            position,
        }),
        BuildEvidence::Conflict { max_x, max_y } => {
            Err(SexInferenceError::ConflictingBuildEvidence { max_x, max_y })
        }
    }
}

/// The `.bed` files of a local directory of PLINK 1 filesets, such as one per
/// chromosome, in natural order; `None` when `path` is not a directory holding
/// any. A directory holding VCF or BCF files stays with the variant reader, as
/// before, whatever else it holds.
fn plink_fileset_directory(path: &Path) -> Result<Option<Vec<PathBuf>>, SexInferenceError> {
    if !path.is_dir() || crate::files::list_variant_paths(path).is_ok_and(|files| !files.is_empty())
    {
        return Ok(None);
    }
    let mut beds = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let bed = entry?.path();
        // `gnomon score` leaves `<stem>.sorted.*` caches beside its inputs.
        if bed.is_file()
            && bed.extension().is_some_and(|ext| ext == "bed")
            && !bed
                .file_stem()
                .and_then(|stem| stem.to_str())
                .is_some_and(|stem| stem.ends_with(".sorted"))
        {
            beds.push(bed);
        }
    }
    if beds.is_empty() {
        return Ok(None);
    }
    beds.sort_by(|a, b| natord::compare(&a.to_string_lossy(), &b.to_string_lossy()));
    Ok(Some(beds))
}

/// Filesets counted together must list the same samples, in the same order.
fn ensure_same_samples(
    directory: &Path,
    filesets: &[PlinkDataset],
) -> Result<(), SexInferenceError> {
    let Some((first, rest)) = filesets.split_first() else {
        return Ok(());
    };
    for other in rest {
        let same = first.samples().len() == other.samples().len()
            && first
                .samples()
                .iter()
                .zip(other.samples())
                .all(|(a, b)| a.family_id == b.family_id && a.individual_id == b.individual_id);
        if !same {
            return Err(SexInferenceError::MismatchedFilesetSamples {
                directory: directory.display().to_string(),
                first: first.fam_path().display().to_string(),
                other: other.fam_path().display().to_string(),
            });
        }
    }
    Ok(())
}

fn collect_inference(
    dataset: &GenotypeDataset,
    selection: &SexVariantSelection,
    show_progress: bool,
) -> Result<Vec<SexInferenceRecord>, SexInferenceError> {
    let n_samples = dataset.samples().len();
    let indices = selection.rows.iter().map(|&(row, _)| row).collect();
    let mut evidence = vec![EvidenceCounts::default(); n_samples];
    let mut block_source = dataset.block_source_with_plan(SelectionPlan::ByIndices(indices))?;
    // A haploid call is hemizygous, never heterozygous, and reads as homozygous, so a
    // call of 1 below means two alleles. Where a record has calls, read them, not the
    // dosage beside them, as plink2's VCF import does.
    if let DatasetBlockSource::Variants(source) = &mut block_source {
        source.read_calls_over_dosages();
    }
    let total_variants = selection.rows.len();
    let block_capacity = 256usize;
    let mut storage = vec![f64::NAN; block_capacity * n_samples];
    let mut processed = 0usize;
    let mut progress = TermsProgress::new(total_variants, show_progress);

    while processed < total_variants {
        progress.update(processed, total_variants);
        let capacity = block_capacity.min(total_variants - processed);
        let slice_len = capacity * n_samples;
        let filled = block_source.next_block_into(capacity, &mut storage[..slice_len])?;
        if filled == 0 {
            return Err(SexInferenceError::VariantUnderflow {
                expected: total_variants,
                observed: processed,
            });
        }
        if processed + filled > total_variants {
            return Err(SexInferenceError::VariantOverflow {
                expected: total_variants,
                observed: processed + filled,
            });
        }

        for (calls, &(_, class)) in storage[..filled * n_samples]
            .chunks_exact(n_samples.max(1))
            .zip(&selection.rows[processed..])
        {
            for (counts, &dosage) in evidence.iter_mut().zip(calls) {
                if let Some(call) = hard_call(dosage) {
                    counts.add(class, 1, u64::from(call == 1.0));
                }
            }
        }

        processed += filled;
    }
    progress.finish();

    if processed < total_variants {
        return Err(SexInferenceError::VariantUnderflow {
            expected: total_variants,
            observed: processed,
        });
    }

    Ok(call_records(dataset.samples(), selection, evidence))
}

/// plink2's default `--hard-call-threshold`: a dosage farther than this from
/// every allele count imports as a missing call.
const HARD_CALL_THRESHOLD: f64 = 0.1;

/// The call a dosage imports as in plink2: the allele count nearest to it, if
/// within [`HARD_CALL_THRESHOLD`], and otherwise none. A call decoded from GT is
/// an allele count already, and imports as itself.
fn hard_call(dosage: f64) -> Option<f64> {
    let call = dosage.round();
    ((dosage - call).abs() <= HARD_CALL_THRESHOLD).then_some(call)
}

/// The packed PLINK 1 rows [`collect_packed_inference`] counts, and the number of
/// rows numbered before them.
struct PackedPart {
    bed: BedSource,
    bytes_per_variant: usize,
    n_variants: usize,
    first_row: usize,
}

impl PackedPart {
    fn bed(dataset: &PlinkDataset, first_row: usize) -> Self {
        Self {
            bed: dataset.bed_source().clone(),
            bytes_per_variant: dataset.bytes_per_variant(),
            n_variants: dataset.n_variants(),
            first_row,
        }
    }

    /// A `.pgen`'s rows, as the PLINK 1 bytes they decode to, which
    /// [`collect_inference`] decodes to the same calls.
    fn pgen(dataset: &PgenDataset) -> Self {
        Self {
            bed: dataset.bed_source(),
            bytes_per_variant: dataset.bytes_per_variant(),
            n_variants: dataset.n_variants(),
            first_row: 0,
        }
    }
}

/// [`collect_inference`] for PLINK 1 filesets, one or several read as one, and
/// for a `.pgen`. The calls are counted directly on the packed rows, and only
/// the rows that feed a counter are read; see `sex_counts`.
fn collect_packed_inference(
    samples: &[SampleRecord],
    parts: &[PackedPart],
    selection: &SexVariantSelection,
    show_progress: bool,
) -> Result<Vec<SexInferenceRecord>, SexInferenceError> {
    let total_variants = selection.rows.len();
    let mut progress = TermsProgress::new(total_variants, show_progress);
    let mut evidence = vec![EvidenceCounts::default(); samples.len()];
    let mut counted_before = 0;
    for part in parts {
        let end_row = part.first_row + part.n_variants;
        let part_loci: Vec<(usize, LocusClass)> = selection
            .rows
            .iter()
            .filter(|&&(index, _)| (part.first_row..end_row).contains(&index))
            .map(|&(index, class)| (index - part.first_row, class))
            .collect();
        if part_loci.is_empty() {
            continue;
        }
        let rows = BedRows::new(
            &part.bed,
            part.bytes_per_variant,
            part.n_variants,
            samples.len(),
        );
        let part_evidence = count_evidence(&rows, &part_loci, |counted| {
            progress.update(counted_before + counted, total_variants)
        })
        .map_err(|err| GenotypeIoError::from(PlinkIoError::from(err)))?;
        counted_before += part_loci.len();
        // Every counter is a count of calls, so the filesets' counts add.
        for (total, counts) in evidence.iter_mut().zip(&part_evidence) {
            total.add_counts(counts);
        }
    }
    progress.finish();

    Ok(call_records(samples, selection, evidence))
}

/// [`collect_packed_inference`] for a VCF or BCF that [`VariantScan`] has read:
/// the selected rows are packed from the files' own bytes. `None` where the
/// record reader must decode them.
fn collect_scanned_inference(
    samples: &[SampleRecord],
    scan: &VariantScan,
    selection: &SexVariantSelection,
    show_progress: bool,
) -> Option<Vec<SexInferenceRecord>> {
    let total_variants = selection.rows.len();
    let mut progress = TermsProgress::new(total_variants, show_progress);
    let evidence = scan.count_evidence(&selection.rows, |counted| {
        progress.update(counted, total_variants)
    })?;
    progress.finish();
    Some(call_records(samples, selection, evidence))
}

/// Every sample's call from its evidence counts.
fn call_records(
    samples: &[SampleRecord],
    selection: &SexVariantSelection,
    evidence: Vec<EvidenceCounts>,
) -> Vec<SexInferenceRecord> {
    let calls = call_panel(&selection.panel, &evidence);
    samples
        .iter()
        .zip(calls)
        .zip(evidence)
        .map(|((sample, call), counts)| SexInferenceRecord {
            individual_id: sample.individual_id.clone(),
            call,
            counts,
        })
        .collect()
}

/// How many samples were called each sex, and why when none was.
fn report_calls(records: &[SexInferenceRecord]) {
    let count = |sex| {
        records
            .iter()
            .filter(|record| record.call.sex == sex)
            .count()
    };
    let unknown = count(Sex::Unknown);
    eprintln!(
        "Sex: {} male, {} female, {unknown} unknown",
        count(Sex::Male),
        count(Sex::Female)
    );
    if unknown == records.len() && !records.is_empty() {
        eprintln!(
            "Warning: no sample's sex could be read. That takes about a hundred X variants spread along the chromosome, outside the pseudoautosomal regions. For a man about ten Y variants do, unless no sample misses a call on them, because then missing calls may have been filled in."
        );
    }
}

fn write_results(
    path: &Path,
    records: &[SexInferenceRecord],
    build: GenomeBuild,
) -> Result<(), SexInferenceError> {
    crate::output::write_atomically(path, |writer| {
        writeln!(writer, "{}", SEX_TSV_HEADER)?;
        let metric = |value: Option<f64>| value.map_or("NA".to_string(), |v| format!("{v:.6}"));
        for SexInferenceRecord {
            individual_id,
            call,
            counts,
        } in records
        {
            let y_chromosome = match call.has_y {
                Some(true) => "present",
                Some(false) => "absent",
                None => "NA",
            };
            writeln!(
                writer,
                "{individual_id}\t{}\t{}\t{y_chromosome}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{build}",
                call.sex.label(),
                call.x_copies
                    .map_or("NA".to_string(), |copies| copies.to_string()),
                metric(call.x_autosome_het_ratio),
                metric(call.y_density),
                counts.auto_valid,
                counts.auto_het,
                counts.x_non_par_valid,
                counts.x_non_par_het,
                counts.y_non_par_valid,
                counts.y_par_valid,
            )?;
        }
        Ok(())
    })?;
    Ok(())
}

/// What the sex-chromosome coordinates say about the genome build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildEvidence {
    /// A coordinate that exists in only one build settles it.
    Proven(GenomeBuild),
    /// No coordinate proves either build, so the last X position picks one.
    /// `contested` is true when some X or Y locus would count as PAR under one
    /// build and non-PAR under the other, so the guess can change a call.
    Guessed { build: GenomeBuild, contested: bool },
    /// The X coordinates prove GRCh38 and the Y coordinates prove GRCh37.
    Conflict { max_x: u64, max_y: u64 },
    /// A position that exists in neither build, as in T2T-CHM13.
    Neither { chromosome: char, position: u64 },
}

impl BuildEvidence {
    #[cfg(test)]
    fn chosen(self) -> Option<GenomeBuild> {
        match self {
            Self::Proven(build) | Self::Guessed { build, .. } => Some(build),
            Self::Conflict { .. } | Self::Neither { .. } => None,
        }
    }
}

/// GRCh37 chrX is 155,270,560 bp long, so an X position past it is GRCh38.
const GRCH37_CHRX_LENGTH: u64 = 155_270_560;
/// GRCh38 chrY is 57,227,415 bp long, so a Y position past it is GRCh37.
const GRCH38_CHRY_LENGTH: u64 = 57_227_415;
/// The longer chrX, GRCh38's, and the longer chrY, GRCh37's.
const LONGEST_CHRX: u64 = 156_040_895;
const LONGEST_CHRY: u64 = 59_373_566;
/// True when `position` on X counts as PAR in one build and non-PAR in the
/// other: PAR1 ends at 2,699,520 (GRCh37) or 2,781,479 (GRCh38), and PAR2
/// starts at 154,931,044 (GRCh37) or 155,701,383 (GRCh38).
fn x_par_assignment_differs(position: u64) -> bool {
    (2_699_521..=2_781_479).contains(&position) || (154_931_044..=155_260_560).contains(&position)
}

/// The Y counterpart: PAR1 ends at 2,649,520 (GRCh37) or 2,781,479 (GRCh38),
/// and PAR2 starts at 59,034,050 (GRCh37) or 56,887,903 (GRCh38).
fn y_par_assignment_differs(position: u64) -> bool {
    (2_649_521..=2_781_479).contains(&position) || (56_887_903..=57_217_415).contains(&position)
}

fn infer_build(loci: &VariantLoci) -> BuildEvidence {
    // Without a proof, an array whose last X probe sits near the end of the
    // chromosome tells the builds apart by where that end is.
    const GRCH38_THRESHOLD: u64 = 155_700_000;
    const GRCH37_THRESHOLD: u64 = 154_900_000;

    let mut max_x = None;
    let mut max_y = None;
    let mut contested = false;
    for (&chrom, &position) in loci.chroms.iter().zip(&loci.positions) {
        match chrom {
            Some(LocusChromosome::X | LocusChromosome::XPar) => {
                max_x = max_x.max(Some(position));
                contested |= x_par_assignment_differs(position);
            }
            Some(LocusChromosome::Y) => {
                max_y = max_y.max(Some(position));
                contested |= y_par_assignment_differs(position);
            }
            Some(LocusChromosome::Autosome) | None => {}
        }
    }

    for (chromosome, max, longest) in [('X', max_x, LONGEST_CHRX), ('Y', max_y, LONGEST_CHRY)] {
        if let Some(position) = max.filter(|&position| position > longest) {
            return BuildEvidence::Neither {
                chromosome,
                position,
            };
        }
    }
    let proves_38 = max_x.is_some_and(|pos| pos > GRCH37_CHRX_LENGTH);
    let proves_37 = max_y.is_some_and(|pos| pos > GRCH38_CHRY_LENGTH);
    match (proves_38, proves_37) {
        (true, true) => BuildEvidence::Conflict {
            max_x: max_x.unwrap_or(0),
            max_y: max_y.unwrap_or(0),
        },
        (true, false) => BuildEvidence::Proven(GenomeBuild::Grch38),
        (false, true) => BuildEvidence::Proven(GenomeBuild::Grch37),
        (false, false) => {
            let build = match max_x {
                Some(pos) if pos >= GRCH38_THRESHOLD => GenomeBuild::Grch38,
                Some(pos) if pos >= GRCH37_THRESHOLD => GenomeBuild::Grch37,
                _ => GenomeBuild::Grch38,
            };
            BuildEvidence::Guessed { build, contested }
        }
    }
}

pub(super) fn classify_chromosome(label: &str) -> Option<LocusChromosome> {
    let trimmed = label.trim();
    let bytes = trimmed.as_bytes();
    let stripped = if bytes.len() >= 3
        && matches!(bytes[0] | 32, b'c')
        && matches!(bytes[1] | 32, b'h')
        && matches!(bytes[2] | 32, b'r')
    {
        &trimmed[3..]
    } else {
        trimmed
    };

    for (name, chrom) in [
        ("X", LocusChromosome::X),
        ("Y", LocusChromosome::Y),
        ("XY", LocusChromosome::XPar),
        ("PAR1", LocusChromosome::XPar),
        ("PAR2", LocusChromosome::XPar),
    ] {
        if stripped.eq_ignore_ascii_case(name) {
            return Some(chrom);
        }
    }

    match stripped.parse::<u8>().ok()? {
        23 => Some(LocusChromosome::X),
        24 => Some(LocusChromosome::Y),
        25 => Some(LocusChromosome::XPar),
        chrom if (1..=22).contains(&chrom) => Some(LocusChromosome::Autosome),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::BufWriter;
    use tempfile::tempdir;

    #[test]
    fn classify_chromosome_recognizes_common_labels() {
        assert_eq!(classify_chromosome("X"), Some(LocusChromosome::X));
        assert_eq!(classify_chromosome("chrX"), Some(LocusChromosome::X));
        assert_eq!(classify_chromosome("Y"), Some(LocusChromosome::Y));
        assert_eq!(classify_chromosome("chrY"), Some(LocusChromosome::Y));
        assert_eq!(classify_chromosome("1"), Some(LocusChromosome::Autosome));
        assert_eq!(
            classify_chromosome("chr22"),
            Some(LocusChromosome::Autosome)
        );
        for label in ["25", "XY", "xy", "chrXY", "PAR1", "PAR2", "chrPAR2", "par1"] {
            assert_eq!(
                classify_chromosome(label),
                Some(LocusChromosome::XPar),
                "{label}"
            );
        }
        assert_eq!(classify_chromosome("MT"), None);
        assert_eq!(classify_chromosome("26"), None);
        assert_eq!(classify_chromosome("PAR3"), None);
    }

    #[test]
    fn infer_build_detects_build_thresholds() {
        let loci = VariantLoci::from_keys(&[VariantKey::new("chrX", 155_800_000)]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Proven(GenomeBuild::Grch38)
        );

        let loci = VariantLoci::from_keys(&[VariantKey::new("X", 155_000_000)]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
                contested: true
            }
        );

        let loci = VariantLoci::from_keys(&[VariantKey::new("X", 154_910_000)]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
                contested: false
            }
        );

        assert_eq!(
            infer_build(&VariantLoci::default()),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch38,
                contested: false
            }
        );
    }

    /// Real GRCh38 arrays (a GSA subset and array3200) end their X probes between
    /// GRCh37's chrX length and the old 155.7 M threshold, and were read as
    /// GRCh37: their PAR1 tail counted as non-PAR X, and every X row past
    /// 155.26 M was dropped as PAR2. A position past GRCh37's chrX proves GRCh38.
    #[test]
    fn x_positions_past_grch37_chrx_prove_build38() {
        for max_x in [155_270_561, 155_500_000, 155_683_512, 155_699_751] {
            let loci = VariantLoci::from_keys(&[
                VariantKey::new("X", 2_750_000),
                VariantKey::new("X", max_x),
            ]);
            assert_eq!(
                infer_build(&loci),
                BuildEvidence::Proven(GenomeBuild::Grch38),
                "max X {max_x}"
            );
            for position in [2_750_000, max_x] {
                assert_ne!(
                    LocusClass::of_x(GenomeBuild::Grch37, position),
                    LocusClass::of_x(GenomeBuild::Grch38, position),
                    "{position} is PAR in one build only"
                );
            }
        }
        let loci = VariantLoci::from_keys(&[VariantKey::new("X", 155_270_560)]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
                contested: false
            },
            "the last GRCh37 base proves nothing, and is non-PAR in both builds"
        );
    }

    #[test]
    fn a_long_y_proves_build37_and_conflicts_with_a_long_x() {
        let loci = VariantLoci::from_keys(&[VariantKey::new("Y", 58_000_000)]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Proven(GenomeBuild::Grch37)
        );

        let loci = VariantLoci::from_keys(&[
            VariantKey::new("X", 155_500_000),
            VariantKey::new("Y", 58_000_000),
        ]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Conflict {
                max_x: 155_500_000,
                max_y: 58_000_000
            }
        );
        assert!(matches!(
            resolve_build(None, &loci),
            Err(SexInferenceError::ConflictingBuildEvidence {
                max_x: 155_500_000,
                max_y: 58_000_000
            })
        ));
        assert_eq!(
            resolve_build(Some(GenomeBuild::Grch37), &loci).unwrap(),
            GenomeBuild::Grch37,
            "--build overrides the evidence"
        );
    }

    /// chrY of T2T-CHM13 is 62,460,029 bp long and its chrX 154,259,566.
    #[test]
    fn a_position_in_neither_build_is_refused_until_a_build_is_given() {
        for (chromosome, position) in [("Y", 62_000_000), ("X", 156_040_896)] {
            let loci = VariantLoci::from_keys(&[VariantKey::new(chromosome, position)]);
            let err = resolve_build(None, &loci).expect_err("the build is neither");
            assert!(err.to_string().contains("--build"), "{err}");
            assert_eq!(
                resolve_build(Some(GenomeBuild::Grch37), &loci).unwrap(),
                GenomeBuild::Grch37
            );
        }
    }

    #[test]
    fn a_guess_is_contested_only_where_the_par_boundaries_differ() {
        let loci = VariantLoci::from_keys(&[
            VariantKey::new("X", 1_000_000),
            VariantKey::new("Y", 10_000_000),
        ]);
        assert_eq!(
            infer_build(&loci),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch38,
                contested: false
            }
        );
        for key in [
            VariantKey::new("X", 2_700_000),
            VariantKey::new("Y", 57_000_000),
        ] {
            let loci = VariantLoci::from_keys(&[VariantKey::new("X", 1_000_000), key]);
            assert_eq!(
                infer_build(&loci),
                BuildEvidence::Guessed {
                    build: GenomeBuild::Grch38,
                    contested: true
                }
            );
        }
    }

    /// hg38 non-PAR X ends below the Build38 threshold, so with PAR2 coded apart
    /// from X the build is only visible in the PAR-coded rows. Those rows count as
    /// X PAR inside the PAR intervals and nowhere else.
    #[test]
    fn par_coded_rows_set_the_build_and_count_only_inside_the_par() {
        let keys = [
            VariantKey::new("1", 1_000),
            VariantKey::new("X", 3_000_000),
            VariantKey::new("X", 155_000_000),
            VariantKey::new("XY", 1_000_000),
            VariantKey::new("25", 3_000_000),
            VariantKey::new("PAR2", 155_800_000),
        ];
        let loci = VariantLoci::from_keys(&keys);
        assert_eq!(infer_build(&loci).chosen(), Some(GenomeBuild::Grch38));

        let selection = SexVariantSelection::from_loci(&loci, GenomeBuild::Grch38).unwrap();
        assert_eq!(
            selection.rows,
            [
                (0, LocusClass::Autosome),
                (1, LocusClass::XNonPar),
                (2, LocusClass::XNonPar),
                (3, LocusClass::XPar),
                (5, LocusClass::XPar),
            ]
        );
    }

    #[test]
    fn a_panel_without_autosomes_is_refused() {
        let loci = VariantLoci::from_keys(&[VariantKey::new("X", 3_000_000)]);
        assert!(matches!(
            SexVariantSelection::from_loci(&loci, GenomeBuild::Grch38),
            Err(SexInferenceError::NoAutosomes)
        ));
    }

    #[test]
    fn selection_limits_autosomes_but_keeps_sex_chromosomes() {
        let build = GenomeBuild::Grch38;
        let mut keys = Vec::new();
        for i in 0..3000u64 {
            keys.push(VariantKey::new("1", 10_000 + i));
        }
        keys.push(VariantKey::new("X", 3_000_000));
        keys.push(VariantKey::new("Y", 3_000_000));
        keys.push(VariantKey::new("Y", 56_887_903));

        let selection =
            SexVariantSelection::from_loci(&VariantLoci::from_keys(&keys), build).unwrap();
        let rows = &selection.rows;
        assert_eq!(rows.len(), 2003);
        assert!(rows.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(
            rows[2000..],
            [
                (3000, LocusClass::XNonPar),
                (3001, LocusClass::YNonPar),
                (3002, LocusClass::YPar),
            ]
        );
        assert_eq!(
            selection.panel,
            Panel {
                autosomes: 2000,
                y_non_par: 1,
                x_windows: 1
            }
        );
        let autosome_indices: Vec<usize> = rows[..2000].iter().map(|&(row, _)| row).collect();
        assert_eq!(autosome_indices.len(), 2000);
        assert!(autosome_indices.contains(&0));
        assert!(autosome_indices.contains(&1500));
        assert!(autosome_indices.contains(&2998));
    }

    #[test]
    fn the_table_holds_the_calls_and_the_evidence() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("sex.tsv");
        let counts = EvidenceCounts {
            auto_valid: 9,
            auto_het: 3,
            ..Default::default()
        };
        let record = |id: &str, sex, x_copies, has_y, ratio| SexInferenceRecord {
            individual_id: id.to_string(),
            call: SexCall {
                sex,
                x_copies,
                has_y,
                y_density: None,
                x_autosome_het_ratio: ratio,
            },
            counts,
        };
        let records = [
            record("F", Sex::Female, Some(2), Some(false), Some(0.75)),
            record("U", Sex::Unknown, None, None, None),
        ];
        write_results(&path, &records, GenomeBuild::Grch38).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!(
                "{SEX_TSV_HEADER}\n\
                 F\tfemale\t2\tabsent\t0.750000\tNA\t9\t3\t0\t0\t0\t0\tGRCh38\n\
                 U\tunknown\tNA\tNA\tNA\tNA\t9\t3\t0\t0\t0\t0\tGRCh38\n"
            )
        );
        assert_eq!(SEX_TSV_HEADER.split('\t').count(), 13);
    }

    /// Writes a PLINK 1 fileset whose rows cover every locus class, every Build38
    /// PAR boundary, loci outside every class, missing calls and dirty padding
    /// codes, and returns its `.bed` path. Odd samples look male, even samples
    /// female; with no missing calls the panel is saturated.
    fn write_sex_fixture(
        dir: &Path,
        n_samples: usize,
        missing_percent: u64,
    ) -> std::io::Result<PathBuf> {
        let mut state = 0x853c_49e6_748f_ea9b_u64 ^ n_samples as u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut rows: Vec<(String, u64)> = (0..2_600u64)
            .map(|i| ((1 + i * 22 / 2_600).to_string(), 1_000 + i * 10))
            .collect();
        let mut x_positions: Vec<u64> = (0..700u64).map(|i| 5_000 + i * 223_000).collect();
        x_positions.extend([
            10_000,
            10_001,
            2_781_479,
            2_781_480,
            155_701_382,
            155_701_383,
            156_030_895,
            156_030_896,
        ]);
        x_positions.sort_unstable();
        rows.extend(x_positions.into_iter().map(|pos| ("X".to_string(), pos)));
        // The fixture is GRCh38, so its Y rows stay within GRCh38's chrY
        // (57,227,415 bp); a Y position past that would prove GRCh37 instead.
        let mut y_positions: Vec<u64> = (0..300u64).map(|i| 5_000 + i * 190_000).collect();
        y_positions.extend([
            10_000, 10_001, 2_781_479, 2_781_480, 56_887_902, 56_887_903, 57_217_415, 57_217_416,
        ]);
        y_positions.sort_unstable();
        rows.extend(y_positions.into_iter().map(|pos| ("Y".to_string(), pos)));
        rows.push(("MT".to_string(), 100));

        let prefix = dir.join(format!("fixture_{n_samples}_{missing_percent}"));
        let mut bim = BufWriter::new(File::create(prefix.with_extension("bim"))?);
        for (index, (chrom, pos)) in rows.iter().enumerate() {
            writeln!(bim, "{chrom}\tv{index}\t0\t{pos}\tA\tG")?;
        }
        bim.flush()?;
        let mut fam = BufWriter::new(File::create(prefix.with_extension("fam"))?);
        for sample in 0..n_samples {
            writeln!(fam, "F{sample}\tI{sample}\t0\t0\t0\t-9")?;
        }
        fam.flush()?;

        let row_len = n_samples.div_ceil(4);
        let mut bed = BufWriter::new(File::create(prefix.with_extension("bed"))?);
        bed.write_all(&[0x6c, 0x1b, 0x01])?;
        for (chrom, _) in &rows {
            let mut row = vec![0u8; row_len];
            for slot in 0..4 * row_len {
                let roll = next();
                let male = slot % 2 == 1;
                let code = if slot >= n_samples {
                    // Padding codes, which the reader must ignore.
                    (roll & 0b11) as u8
                } else if roll % 100 < missing_percent {
                    0b01
                } else {
                    match chrom.as_str() {
                        "X" if male => [0b00, 0b11][((roll >> 8) & 1) as usize],
                        "Y" if !male && missing_percent > 0 && (roll >> 16) % 10 != 0 => 0b01,
                        _ => [0b00, 0b10, 0b11][((roll >> 24) % 3) as usize],
                    }
                };
                row[slot / 4] |= code << (2 * (slot % 4));
            }
            bed.write_all(&row)?;
        }
        bed.flush()?;
        Ok(prefix.with_extension("bed"))
    }

    /// The packed path must reproduce the record reader's path, record for record.
    #[test]
    fn packed_counts_reproduce_the_record_reader() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        for (n_samples, missing_percent) in [(1, 3), (7, 3), (64, 0), (203, 20)] {
            let bed = write_sex_fixture(dir.path(), n_samples, missing_percent)?;
            let dataset = GenotypeDataset::open(&bed, None)?;
            let GenotypeDataset::Plink(plink) = &dataset else {
                panic!("the fixture is a PLINK 1 fileset");
            };
            let keys = dataset.variant_keys_for_plan(&SelectionPlan::All)?;
            let loci = VariantLoci::from_keys(&keys);
            assert_eq!(VariantLoci::from_bim(plink)?, loci);
            let build = infer_build(&loci)
                .chosen()
                .expect("the fixture proves one build");
            assert_eq!(build, GenomeBuild::Grch38);
            let selection = SexVariantSelection::from_loci(&loci, build)?;
            let expected = collect_inference(&dataset, &selection, false)?;
            let packed = collect_packed_inference(
                plink.samples(),
                &[PackedPart::bed(plink, 0)],
                &selection,
                false,
            )?;

            assert_eq!(packed.len(), n_samples);
            assert_eq!(
                packed, expected,
                "{n_samples} samples, {missing_percent}% missing"
            );
            let calls: HashSet<&str> = packed
                .iter()
                .map(|record| record.call.sex.label())
                .collect();
            // A saturated panel is called on X, which separates the fixture's sexes too.
            if n_samples > 1 {
                assert_eq!(calls, HashSet::from(["male", "female"]));
            }
        }
        Ok(())
    }

    /// A `.pgen`'s loci read with its variant plan are the loci of its virtual `.bim`
    /// keys, row for row.
    #[test]
    fn pgen_loci_read_with_the_plan_are_the_loci_of_its_keys()
    -> Result<(), Box<dyn std::error::Error>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata/xy_sex.pgen");
        let (dataset, rows) =
            GenotypeDataset::open_with_pvar_rows(&path, Some(GenomeBuild::Grch38))?;
        let keys = dataset.variant_keys_for_plan(&SelectionPlan::All)?;
        assert!(!keys.is_empty());
        assert_eq!(
            VariantLoci::from_pvar_rows(&rows),
            VariantLoci::from_keys(&keys)
        );
        Ok(())
    }

    /// A `.pgen` counted on the PLINK 1 rows it decodes to must reproduce the
    /// record reader's path over the same decoded calls.
    #[test]
    fn packed_pgen_counts_reproduce_the_record_reader() -> Result<(), Box<dyn std::error::Error>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata/xy_sex.pgen");
        let dataset = GenotypeDataset::open(&path, Some(GenomeBuild::Grch38))?;
        let GenotypeDataset::Pgen(pgen) = &dataset else {
            panic!("the fixture is a .pgen");
        };
        let loci = VariantLoci::from_keys(&dataset.variant_keys_for_plan(&SelectionPlan::All)?);
        let selection = SexVariantSelection::from_loci(&loci, GenomeBuild::Grch38)?;
        let expected = collect_inference(&dataset, &selection, false)?;
        let packed =
            collect_packed_inference(pgen.samples(), &[PackedPart::pgen(pgen)], &selection, false)?;
        assert_eq!(packed.len(), 8);
        assert_eq!(packed, expected);
        Ok(())
    }

    /// The `.bim` scan must classify every label as the normalized keys do,
    /// including spellings that only resolve after normalization.
    #[test]
    fn bim_loci_classify_labels_like_normalized_keys() -> Result<(), Box<dyn std::error::Error>> {
        let labels = [
            "1",
            "01",
            "+1",
            "chr1",
            "CHR01",
            "chrchr1",
            "22",
            "23",
            "+23",
            "chr+23",
            "024",
            "x",
            "chrX",
            "ChRx",
            "chrchrX",
            "X",
            "Y",
            "chry",
            "25",
            "XY",
            "PAR1",
            "MT",
            "chrM",
            "0",
            "-1",
            "256",
            "chrUn_gl000220",
            "1",
            "X",
        ];
        let dir = tempdir()?;
        let prefix = dir.path().join("labels");
        let mut bim = BufWriter::new(File::create(prefix.with_extension("bim"))?);
        for (index, label) in labels.iter().enumerate() {
            writeln!(bim, "{label}\tv{index}\t0\t{}\tA\tG", 1_000 + index)?;
        }
        bim.flush()?;
        let mut fam = BufWriter::new(File::create(prefix.with_extension("fam"))?);
        writeln!(fam, "F0\tI0\t0\t0\t0\t-9")?;
        fam.flush()?;
        let mut bed = BufWriter::new(File::create(prefix.with_extension("bed"))?);
        bed.write_all(&[0x6c, 0x1b, 0x01])?;
        bed.write_all(&vec![0u8; labels.len()])?;
        bed.flush()?;

        let dataset = GenotypeDataset::open(prefix.with_extension("bed"), None)?;
        let GenotypeDataset::Plink(plink) = &dataset else {
            panic!("the fixture is a PLINK 1 fileset");
        };
        let keys = dataset.variant_keys_for_plan(&SelectionPlan::All)?;
        let from_bim = VariantLoci::from_bim(plink)?;
        assert_eq!(from_bim, VariantLoci::from_keys(&keys));
        assert_eq!(from_bim.chroms[2], Some(LocusChromosome::Autosome));
        assert_eq!(from_bim.chroms[5], Some(LocusChromosome::Autosome));
        assert_eq!(from_bim.chroms[14], Some(LocusChromosome::X));
        assert_eq!(from_bim.chroms[18], Some(LocusChromosome::XPar));
        assert_eq!(from_bim.chroms[19], Some(LocusChromosome::XPar));
        assert_eq!(from_bim.chroms[20], Some(LocusChromosome::XPar));
        assert_eq!(from_bim.chroms[21], None);
        Ok(())
    }

    /// The mapped scan must find the rows the record reader finds, on any
    /// chunking and whatever the line endings, separators and blank lines.
    #[test]
    fn mapped_bim_scan_reads_what_the_record_reader_reads() -> Result<(), Box<dyn std::error::Error>>
    {
        let lines = [
            "1\tv0\t0\t1000\tA\tG\n",
            "1 v1 0  1001 A G\r\n",
            "\n",
            "   \t\r\n",
            "chr1\x0bv2\x0b0\x0b+1002\x0bA\x0bG\n",
            "1\u{a0}v3\u{a0}0\u{a0}1003\u{a0}A\u{a0}G\n",
            "X\tv4\t0\t155800000\tA\tG\n",
            "25\tv5\t0\t155900000\tA\tG\r\n",
            "Y\tv6\t0\t3000000\tA\tG",
        ];
        let dir = tempdir()?;
        let prefix = dir.path().join("scan");
        std::fs::write(prefix.with_extension("bim"), lines.concat())?;
        std::fs::write(prefix.with_extension("fam"), "F0\tI0\t0\t0\t0\t-9\n")?;
        std::fs::write(
            prefix.with_extension("bed"),
            [0x6c, 0x1b, 0x01, 0, 0, 0, 0, 0, 0, 0],
        )?;

        let dataset = GenotypeDataset::open(prefix.with_extension("bed"), None)?;
        let GenotypeDataset::Plink(plink) = &dataset else {
            panic!("the fixture is a PLINK 1 fileset");
        };
        let mut expected = VariantLoci::default();
        plink.for_each_variant_position(|label, position| {
            expected.chroms.push(classify_chromosome(
                &VariantKey::new(label, position).chromosome,
            ));
            expected.positions.push(position);
        })?;
        assert_eq!(
            expected.positions,
            [1000, 1001, 1002, 1003, 155_800_000, 155_900_000, 3_000_000]
        );
        for chunk_bytes in [1, 2, 7, 64, BIM_SCAN_CHUNK_BYTES] {
            assert_eq!(
                VariantLoci::scan_local_bim(plink, chunk_bytes).as_ref(),
                Some(&expected),
                "{chunk_bytes}-byte chunks"
            );
        }
        assert_eq!(VariantLoci::from_bim(plink)?, expected);
        Ok(())
    }

    /// A directory of per-chromosome PLINK filesets must infer exactly what the
    /// same rows in one fileset infer, filesets whose samples differ are refused,
    /// and a directory that also holds VCF files stays with the variant reader.
    #[test]
    fn per_chromosome_filesets_infer_what_one_fileset_infers()
    -> Result<(), Box<dyn std::error::Error>> {
        let merged_dir = tempdir()?;
        let bed = write_sex_fixture(merged_dir.path(), 64, 3)?;
        let (_, expected_build, expected) = infer_records(&bed, None, false)?;

        // Split the fixture at every change of chromosome label, as per-chromosome
        // exports are, naming the parts `<stem>.chr<label>`.
        let bim = std::fs::read_to_string(bed.with_extension("bim"))?;
        let fam = std::fs::read_to_string(bed.with_extension("fam"))?;
        let payload = std::fs::read(&bed)?;
        let row_len = 64usize.div_ceil(4);
        let mut parts: Vec<(String, String, Vec<u8>)> = Vec::new();
        for (index, line) in bim.lines().enumerate() {
            let label = line.split('\t').next().unwrap_or_default();
            if parts.last().is_none_or(|(last, _, _)| last != label) {
                parts.push((label.to_string(), String::new(), vec![0x6c, 0x1b, 0x01]));
            }
            let (_, part_bim, part_bed) = parts.last_mut().expect("a part was just pushed");
            part_bim.push_str(line);
            part_bim.push('\n');
            let start = 3 + index * row_len;
            part_bed.extend_from_slice(&payload[start..start + row_len]);
        }
        let split_dir = tempdir()?;
        for (label, part_bim, part_bed) in &parts {
            let member = |ext: &str| split_dir.path().join(format!("fixture.chr{label}.{ext}"));
            std::fs::write(member("bim"), part_bim)?;
            std::fs::write(member("fam"), &fam)?;
            std::fs::write(member("bed"), part_bed)?;
        }
        assert!(parts.len() > 20, "the fixture spans many chromosomes");

        let (output, build, records) = infer_records(split_dir.path(), None, false)?;
        assert_eq!(output, split_dir.path().join("sex.tsv"));
        assert_eq!(build, expected_build);
        assert_eq!(records, expected);

        // A directory the variant reader can read stays with it.
        let vcf = split_dir.path().join("calls.vcf.gz");
        std::fs::write(&vcf, b"")?;
        assert!(plink_fileset_directory(split_dir.path())?.is_none());
        std::fs::remove_file(&vcf)?;

        std::fs::write(
            split_dir.path().join("fixture.chrY.fam"),
            fam.replacen("I0", "J0", 1),
        )?;
        match infer_records(split_dir.path(), None, false) {
            Err(SexInferenceError::MismatchedFilesetSamples { .. }) => {}
            other => panic!("filesets with different samples must be refused, got {other:?}"),
        }
        Ok(())
    }

    /// PAR rows under a code of their own -- PLINK's `25` and `XY`, plink2's
    /// `PAR1` and `PAR2` -- must infer exactly what the same rows coded `X` do.
    #[test]
    fn par_coded_rows_infer_what_the_rows_coded_x_infer() -> Result<(), Box<dyn std::error::Error>>
    {
        let reference_dir = tempdir()?;
        let (_, expected_build, expected) = infer_records(
            &write_sex_fixture(reference_dir.path(), 64, 3)?,
            None,
            false,
        )?;
        for par_label in ["25", "XY", "chrXY", "PAR1/PAR2"] {
            let dir = tempdir()?;
            let bed = write_sex_fixture(dir.path(), 64, 3)?;
            let bim_path = bed.with_extension("bim");
            let mut relabelled = String::new();
            for line in std::fs::read_to_string(&bim_path)?.lines() {
                let mut fields: Vec<&str> = line.split('\t').collect();
                let position: u64 = fields[3].parse()?;
                // plink --split-x: everything outside the non-PAR interval moves to the PAR code.
                let class = LocusClass::of_x(expected_build, position);
                if fields[0] == "X" && class != Some(LocusClass::XNonPar) {
                    fields[0] = match par_label {
                        "PAR1/PAR2" if position < 100_000_000 => "PAR1",
                        "PAR1/PAR2" => "PAR2",
                        label => label,
                    };
                }
                relabelled.push_str(&fields.join("\t"));
                relabelled.push('\n');
            }
            std::fs::write(&bim_path, relabelled)?;

            let (_, build, records) = infer_records(&bed, None, false)?;
            assert_eq!(build, expected_build, "{par_label}");
            assert_eq!(records, expected, "{par_label}");
        }
        Ok(())
    }

    /// A VCF whose records cover the shapes the byte-level reader must read as the
    /// record reader reads them: multiallelic sites and sites without an ALT;
    /// phased, haploid, partly missing and, with `with_triploids`, triploid calls;
    /// GT beside DS; X and Y rows outside both PAR intervals, in PAR1 and in the
    /// non-PAR body; and a contig sex inference ignores. Odd samples look male.
    /// The positions prove GRCh38.
    fn messy_vcf(n_samples: usize, with_dosages: bool, with_triploids: bool) -> String {
        let mut state = 0x2545_f491_4f6c_dd1d_u64 ^ n_samples as u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut text = String::from("##fileformat=VCFv4.3\n");
        for contig in ["1", "chr2", "22", "X", "Y", "MT"] {
            text.push_str(&format!("##contig=<ID={contig}>\n"));
        }
        text.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        text.push_str("##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n");
        text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for sample in 0..n_samples {
            text.push_str(&format!("\tS{sample}"));
        }
        text.push('\n');
        let mut rows: Vec<(&str, u64)> = Vec::new();
        for (contig, count) in [("1", 900u64), ("chr2", 700), ("22", 500)] {
            rows.extend((0..count).map(|i| (contig, 10_000 + i * 97)));
        }
        rows.extend((0..400u64).map(|i| ("X", 5_000 + i * 390_000)));
        rows.extend((0..120u64).map(|i| ("Y", 5_000 + i * 470_000)));
        rows.push(("MT", 100));
        for (index, &(contig, position)) in rows.iter().enumerate() {
            let (alt, alleles) = match index % 37 {
                5 => ("C,T", 3u64),
                11 => (".", 1),
                _ => ("G", 2),
            };
            let with_ds = with_dosages && index % 29 == 3;
            let format = if with_ds { "GT:DS" } else { "GT" };
            text.push_str(&format!(
                "{contig}\t{position}\t.\tA\t{alt}\t.\tPASS\t.\t{format}"
            ));
            for sample in 0..n_samples {
                let roll = next();
                let male = sample % 2 == 1;
                let allele = |shift: u32| (roll >> shift) % alleles;
                let gt = if roll % 50 == 0 {
                    match (roll >> 8) % 4 {
                        0 => "./.".to_string(),
                        1 => ".".to_string(),
                        2 => format!("./{}", allele(16)),
                        _ => format!("{}|.", allele(16)),
                    }
                } else if (male && (contig == "X" || contig == "Y")) || (roll >> 40) % 23 == 0 {
                    allele(16).to_string()
                } else if contig == "Y" {
                    "./.".to_string()
                } else if with_triploids && (roll >> 44) % 31 == 0 {
                    format!("{}/{}/{}", allele(16), allele(24), allele(32))
                } else {
                    let separator = if (roll >> 50) % 2 == 0 { '/' } else { '|' };
                    format!("{}{separator}{}", allele(16), allele(24))
                };
                text.push('\t');
                text.push_str(&gt);
                if with_ds {
                    text.push_str(&format!(":{:.2}", (roll >> 56) as f64 / 128.0));
                }
            }
            text.push('\n');
        }
        text
    }

    /// `text` as BGZF blocks of at most `block_len` bytes, then the empty EOF block.
    fn bgzf(text: &[u8], block_len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in text.chunks(block_len).chain(std::iter::once(&[][..])) {
            let mut encoder =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(chunk).expect("deflate");
            let data = encoder.finish().expect("finish deflate");
            let mut crc = flate2::Crc::new();
            crc.update(chunk);
            out.extend_from_slice(&[
                0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, b'B', b'C',
                0x02, 0x00,
            ]);
            out.extend_from_slice(&u16::try_from(data.len() + 25).expect("BSIZE").to_le_bytes());
            out.extend_from_slice(&data);
            out.extend_from_slice(&crc.sum().to_le_bytes());
            out.extend_from_slice(&u32::try_from(chunk.len()).expect("ISIZE").to_le_bytes());
        }
        out
    }

    /// Writes the BCF noodles writes from the GT-only VCF at `vcf`, with a missing
    /// call written as the string ".", as bcftools writes one.
    fn write_bcf(vcf: &Path, bcf: &Path) -> Result<(), Box<dyn std::error::Error>> {
        use noodles_vcf::variant::RecordBuf;
        use noodles_vcf::variant::io::Write as _;
        use noodles_vcf::variant::record_buf::samples::{Keys, Samples, sample::Value};

        let mut reader = noodles_vcf::io::Reader::new(std::io::BufReader::new(File::open(vcf)?));
        let header = reader.read_header()?;
        let mut writer = noodles_bcf::io::Writer::new(File::create(bcf)?);
        writer.write_header(&header)?;
        let mut record = RecordBuf::default();
        while reader.read_record_buf(&header, &mut record)? != 0 {
            let keys: Keys = record.samples().keys().as_ref().iter().cloned().collect();
            let n_keys = keys.as_ref().len();
            let values: Vec<Vec<Option<Value>>> = record
                .samples()
                .values()
                .map(|sample| {
                    let mut values = sample.values().to_vec();
                    values.resize(n_keys, None);
                    values
                        .into_iter()
                        .map(|value| value.or_else(|| Some(Value::String(".".to_string()))))
                        .collect()
                })
                .collect();
            *record.samples_mut() = Samples::new(keys, values);
            writer.write_variant_record(&header, &record)?;
        }
        writer.try_finish()?;
        Ok(())
    }

    /// The byte-level reader must read the loci the key scan reads, and infer
    /// exactly what the record reader infers, record for record, reading a plain
    /// file in each window size of `windows`.
    fn assert_scan_reproduces_the_reader(
        path: &Path,
        windows: &[usize],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dataset = GenotypeDataset::open(path, None)?;
        let GenotypeDataset::Variants(variants) = &dataset else {
            panic!("{} is a variant file", path.display());
        };
        let loci = VariantLoci::from_keys(&dataset.variant_keys_for_plan(&SelectionPlan::All)?);
        let build = infer_build(&loci)
            .chosen()
            .expect("the fixture settles one build");
        let selection = SexVariantSelection::from_loci(&loci, build)?;
        let expected = collect_inference(&dataset, &selection, false)?;
        for &window in windows {
            let context = format!("{} in {window}-byte windows", path.display());
            let (scanned_loci, scan) = VariantScan::read_in_windows(variants, window)
                .unwrap_or_else(|| panic!("{context}: the first pass reads the file"));
            assert_eq!(scanned_loci, loci, "{context}");
            let records = collect_scanned_inference(dataset.samples(), &scan, &selection, false)
                .unwrap_or_else(|| panic!("{context}: the second pass decodes the rows"));
            assert_eq!(records, expected, "{context}");
        }
        Ok(())
    }

    #[test]
    fn scanned_variants_infer_what_the_record_reader_infers()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let text = messy_vcf(13, true, true);
        let plain = dir.path().join("messy.vcf");
        std::fs::write(&plain, &text)?;
        assert_scan_reproduces_the_reader(&plain, &[1, 7, 64, 4096, 1 << 20])?;
        // Without the unselected MT record and the newline ahead of it, the file
        // ends on a selected Y record that the second pass reads to the end of the
        // file.
        let (without_mt, mt) = text.trim_end_matches('\n').rsplit_once('\n').unwrap();
        assert!(mt.starts_with("MT\t"), "{mt}");
        let unterminated = dir.path().join("unterminated.vcf");
        std::fs::write(&unterminated, without_mt)?;
        assert_scan_reproduces_the_reader(&unterminated, &[1, 7, 4096, 1 << 20])?;
        for block_len in [7, 257, 65_536] {
            let compressed = dir.path().join(format!("messy_{block_len}.vcf.gz"));
            std::fs::write(&compressed, bgzf(text.as_bytes(), block_len))?;
            assert_scan_reproduces_the_reader(&compressed, &[1 << 20])?;
        }
        let calls = dir.path().join("calls.vcf");
        // noodles' BCF writer pads a short call after each of its alleles, so a
        // record that mixes triploid and diploid calls is written corrupt.
        std::fs::write(&calls, messy_vcf(13, false, false))?;
        let bcf = dir.path().join("calls.bcf");
        write_bcf(&calls, &bcf)?;
        assert_scan_reproduces_the_reader(&bcf, &[1 << 20])?;
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata/xy_sex.vcf.gz");
        assert_scan_reproduces_the_reader(&fixture, &[1 << 20])
    }

    /// What the byte-level reader cannot read as the record reader does goes to
    /// the record reader, which gives the table, or the refusal, it gives anyway.
    #[test]
    fn scanned_variants_leave_what_they_cannot_read_to_the_record_reader()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let text = messy_vcf(13, true, true);
        let plain = dir.path().join("plain.vcf");
        std::fs::write(&plain, &text)?;
        let (_, build, expected) = infer_records(&plain, None, false)?;
        let lines: Vec<String> = text.lines().map(str::to_string).collect();
        let first_record = lines
            .iter()
            .position(|line| !line.starts_with('#'))
            .expect("the fixture has records");
        let edited = |edit: &dyn Fn(&mut Vec<String>)| {
            let mut lines = lines.clone();
            edit(&mut lines);
            lines.join("\n") + "\n"
        };

        // A non-ASCII ID: the first pass refuses the file, and the record reader
        // reads it to the same table.
        let non_ascii = dir.path().join("non_ascii.vcf");
        std::fs::write(
            &non_ascii,
            edited(&|lines| {
                lines[first_record] = lines[first_record].replacen("\t.\t", "\trs\u{e9}\t", 1)
            }),
        )?;
        let dataset = GenotypeDataset::open(&non_ascii, None)?;
        let GenotypeDataset::Variants(variants) = &dataset else {
            panic!("a variant file");
        };
        assert!(VariantScan::read(variants).is_none());
        let (_, non_ascii_build, records) = infer_records(&non_ascii, None, false)?;
        assert_eq!(non_ascii_build, build);
        assert_eq!(records, expected);

        // A selected autosome with dosages and no GT: the second pass refuses it,
        // and the record reader decodes the dosages.
        let dosages = dir.path().join("dosages.vcf");
        std::fs::write(
            &dosages,
            edited(&|lines| {
                let fields: Vec<&str> = lines[first_record].split('\t').collect();
                lines[first_record] = fields[..8].join("\t") + "\tDS" + &"\t0.3".repeat(13);
            }),
        )?;
        let dataset = GenotypeDataset::open(&dosages, None)?;
        let GenotypeDataset::Variants(variants) = &dataset else {
            panic!("a variant file");
        };
        let (loci, scan) = VariantScan::read(variants).expect("the first pass reads the file");
        let selection = SexVariantSelection::from_loci(&loci, build)?;
        assert_eq!(selection.rows[0].0, 0, "the edited row is selected");
        assert!(collect_scanned_inference(dataset.samples(), &scan, &selection, false).is_none());
        let expected_dosages = collect_inference(&dataset, &selection, false)?;
        let (_, _, records) = infer_records(&dosages, Some(build), false)?;
        assert_eq!(records, expected_dosages);

        // A GT the genotype parser refuses: the same refusal.
        let malformed = dir.path().join("malformed.vcf");
        std::fs::write(
            &malformed,
            edited(&|lines| {
                let mut fields: Vec<String> = lines[first_record]
                    .split('\t')
                    .map(str::to_string)
                    .collect();
                fields[9] = "0/x".to_string();
                lines[first_record] = fields.join("\t");
            }),
        )?;
        assert!(infer_records(&malformed, None, false).is_err());

        // A cut BGZF file: the first pass refuses it, and the record reader
        // reports the cut.
        let compressed = bgzf(text.as_bytes(), 4096);
        let cut = dir.path().join("cut.vcf.gz");
        std::fs::write(&cut, &compressed[..compressed.len() - 40])?;
        let dataset = GenotypeDataset::open(&cut, None)?;
        let GenotypeDataset::Variants(variants) = &dataset else {
            panic!("a variant file");
        };
        assert!(VariantScan::read(variants).is_none());
        assert!(infer_records(&cut, None, false).is_err());

        // Cut between two blocks, every record left reads well: refused when it is opened.
        std::fs::write(&cut, &compressed[..compressed.len() - crate::files::BGZF_EOF_BLOCK.len()])?;
        let refused = infer_records(&cut, None, false).err().expect("a cut file").to_string();
        assert!(refused.contains("cut.vcf.gz' is truncated"), "{refused}");

        // A BCF whose sample blocks hold bytes past their series, as noodles'
        // writer leaves after a triploid call: the second pass refuses it, and
        // the record reader reports the bytes it cannot read.
        let triploid = dir.path().join("triploid.vcf");
        std::fs::write(&triploid, messy_vcf(13, false, true))?;
        let overrun = dir.path().join("overrun.bcf");
        write_bcf(&triploid, &overrun)?;
        let dataset = GenotypeDataset::open(&overrun, None)?;
        let GenotypeDataset::Variants(variants) = &dataset else {
            panic!("a variant file");
        };
        let (loci, scan) = VariantScan::read(variants).expect("the site blocks read");
        let selection = SexVariantSelection::from_loci(&loci, build)?;
        assert!(collect_scanned_inference(dataset.samples(), &scan, &selection, false).is_none());
        assert!(infer_records(&overrun, None, false).is_err());
        Ok(())
    }
}
