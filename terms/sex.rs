use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use infer_sex::{
    EvidenceReport, GenomeBuild, InferenceConfig, InferenceError, InferenceResult, InferredSex,
    PlatformDefinition,
};
use thiserror::Error;

use crate::calls::{CallSource, Locus, open_hard_calls};
use crate::map::io::derive_local_output_path;
use crate::pipeline_error::PipelineError;
use crate::terms::sex_counts::finish_counts;
use crate::terms::sex_rows::{Region, Selection};

#[derive(Debug, Error)]
pub enum SexInferenceError {
    #[error("genotype I/O error: {0}")]
    Genotypes(#[from] PipelineError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("sex inference error: {0:?}")]
    Inference(InferenceError),
    #[error(
        "the genotypes changed while they were read: {observed} of the {expected} selected variants were found again"
    )]
    Changed { expected: usize, observed: usize },
    #[error(
        "insufficient sex-informative variants: {autosomes} autosomal and {y_non_par} Y non-PAR loci available"
    )]
    InsufficientInformativeVariants { autosomes: u64, y_non_par: u64 },
    #[error(
        "the X and Y coordinates disagree on the genome build: X reaches {max_x}, past the end of GRCh37's chrX, while Y reaches {max_y}, past the end of GRCh38's chrY; pass --build 37 or --build 38"
    )]
    ConflictingBuildEvidence { max_x: u64, max_y: u64 },
}

impl From<InferenceError> for SexInferenceError {
    fn from(value: InferenceError) -> Self {
        SexInferenceError::Inference(value)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SexInferenceRecord {
    pub individual_id: String,
    pub inference: InferenceResult,
}

const SEX_TSV_HEADER: &str = concat!(
    "IID\tBuild\tSex\tY_Density\tX_AutoHet_Ratio\tComposite_Index\tAuto_Valid\tAuto_Het\t",
    "X_NonPAR_Valid\tX_NonPAR_Het\tY_NonPAR_Valid\tY_PAR_Valid",
);

enum TermsProgress {
    Terminal(ProgressBar),
    Plain { last_percent: u64 },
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
            pb.set_message("Inferring sex terms");
            Self::Terminal(pb)
        } else {
            eprintln!("Inferring sex terms: 0% complete...");
            Self::Plain { last_percent: 0 }
        }
    }

    fn update(&mut self, processed: usize, total_variants: usize) {
        let total = total_variants.max(1) as u64;
        let processed_u64 = processed as u64;
        let percent = ((processed_u64.saturating_mul(100)) / total).min(100);
        match self {
            Self::Terminal(pb) => pb.set_position(processed_u64.min(total)),
            Self::Plain { last_percent } => {
                if percent > *last_percent {
                    *last_percent = percent;
                    eprintln!("Inferring sex terms: {percent}% complete...");
                }
            }
            Self::Silent => {}
        }
    }

    fn finish(self, total_variants: usize) {
        let total = total_variants as u64;
        match self {
            Self::Terminal(pb) => {
                pb.set_position(total);
                pb.finish_with_message("Inferring sex terms: complete");
            }
            Self::Plain { last_percent } => {
                if last_percent < 100 {
                    eprintln!("Inferring sex terms: 100% complete.");
                }
            }
            Self::Silent => {}
        }
    }
}

pub fn infer_sex_to_tsv(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
) -> Result<PathBuf, SexInferenceError> {
    crate::files::forget_remote_text();
    let mut source = open_hard_calls(genotype_path)?;
    // Refuse before inference when the table could not be saved, typically a
    // default location beside read-only inputs.
    let output = default_output(genotype_path);
    crate::output::ensure_output_writable(&output)?;
    let (build, records) = infer(&mut *source, force_build, true)?;

    write_results(&output, &records, build)?;

    Ok(output)
}

/// Identical to [`infer_sex_to_tsv`] but writes the sex TSV at an explicit
/// caller-provided path instead of beside the genotypes. Used by
/// `gnomon terms --out PREFIX`, and so by `gnomon all --out PREFIX`.
pub fn infer_sex_to_tsv_at(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    output_path: &Path,
) -> Result<PathBuf, SexInferenceError> {
    // Refuse before inference when the table could not be saved.
    crate::output::ensure_output_writable(output_path)?;
    let (build, records) = infer(&mut *open_hard_calls(genotype_path)?, force_build, true)?;

    write_results(output_path, &records, build)?;

    Ok(output_path.to_path_buf())
}

pub fn infer_first_sample_sex(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
) -> Result<Option<InferredSex>, SexInferenceError> {
    crate::files::forget_remote_text();
    let (_, records) = infer(&mut *open_hard_calls(genotype_path)?, force_build, false)?;
    Ok(records.first().map(|record| record.inference.final_call))
}

/// Where the table of the genotypes at `path` goes unless the caller says: beside a local file,
/// inside a local directory, and for remote genotypes in the working directory.
fn default_output(path: &Path) -> PathBuf {
    const TABLE: &str = "sex.tsv";
    if path.is_dir() {
        return path.join(TABLE);
    }
    let text = path.to_string_lossy();
    let remote = text.contains("://");
    let name = if remote {
        text.trim_end_matches('*').trim_end_matches('/').rsplit('/').next().unwrap_or_default()
    } else {
        &*text
    };
    // A name that no file has is a fileset's prefix, whose last part is no extension.
    let lower = name.to_ascii_lowercase();
    let listed = ["bed", "bim", "fam", "pgen", "pvar", "psam", "vcf", "bcf", "gz", "bgz"];
    let known = text.ends_with(['/', '*']) || lower.rsplit_once('.').is_some_and(|(_, end)| listed.contains(&end));
    if known || (!remote && path.exists()) {
        derive_local_output_path(Path::new(name), TABLE)
    } else {
        derive_local_output_path(Path::new(&format!("{name}.bed")), TABLE)
    }
}

/// The build used, and one record per sample of `source`.
fn infer(
    source: &mut dyn CallSource,
    force_build: Option<GenomeBuild>,
    show_progress: bool,
) -> Result<(GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
    let (build, selection) = {
        let loci = source.loci()?;
        let build = resolve_build(force_build, &loci)?;
        (build, Selection::from_loci(&loci, build))
    };
    let platform = selection.platform();
    ensure_informative_platform(&platform)?;
    let config = InferenceConfig {
        build,
        platform,
        thresholds: None,
    };
    let mut progress = TermsProgress::new(selection.rows(), show_progress);
    let evidence = selection.count(source, |counted| progress.update(counted, selection.rows()))?;
    progress.finish(selection.rows());
    let records = source.samples().iter().zip(&evidence).map(|(sample, counts)| {
        Ok(SexInferenceRecord {
            individual_id: sample.iid.clone(),
            inference: finish_counts(&config, counts)?,
        })
    });
    Ok((build, finalize_records(records, &platform)?))
}

/// The build `force_build` names, or the one the X and Y positions imply. A
/// guess that some locus contests is warned about; coordinates that prove both
/// builds are refused, since either choice would miscount someone's PAR calls.
fn resolve_build(
    force_build: Option<GenomeBuild>,
    loci: &[Locus],
) -> Result<GenomeBuild, SexInferenceError> {
    if let Some(build) = force_build {
        return Ok(build);
    }
    match infer_build(loci) {
        BuildEvidence::Proven(build) => {
            eprintln!("Inferred Genome Build: {build:?}");
            Ok(build)
        }
        BuildEvidence::Guessed { build, contested } => {
            eprintln!("Inferred Genome Build: {build:?}");
            if contested {
                eprintln!(
                    "Warning: no X or Y coordinate proves the genome build, and some X or Y loci lie where the pseudoautosomal boundaries of GRCh37 and GRCh38 differ; pass --build 37 or --build 38 if {build:?} is wrong."
                );
            }
            Ok(build)
        }
        BuildEvidence::Conflict { max_x, max_y } => {
            Err(SexInferenceError::ConflictingBuildEvidence { max_x, max_y })
        }
    }
}

/// True when the Y density cannot separate the sexes in this panel: the panel
/// carries no Y non-PAR locus, or no sample missed any Y non-PAR locus it carries.
///
/// [`Selection::platform`] defines "attempted" as "present in this file",
/// so when every sample called every attempted Y locus the Y call rate is
/// `observed / observed = 1.0` by construction -- for every sample, of either
/// sex. It is not a measurement of Y coverage, it is a restatement of the
/// filtering. chrY dropout is what distinguishes the sexes, and a panel without
/// any has been filtered to called sites, or carries female chrY calls that no
/// genotyper should have made.
///
/// This belongs to the panel, not to a sample. A panel with real dropout can
/// still hold samples that called every locus -- males on WGS calls whose
/// autosomes carry no no-calls, or on a thin Y panel -- and their densities
/// measure something, because the females beside them did miss chrY.
fn y_density_is_uninformative(
    records: &[SexInferenceRecord],
    platform: &PlatformDefinition,
) -> bool {
    platform.n_attempted_y_nonpar == 0
        || records.iter().all(|record| {
            record.inference.report.y_non_par_valid_count == platform.n_attempted_y_nonpar
        })
}

/// The X/autosome heterozygosity ratio under which a sample is called male on
/// X alone. A male's non-PAR X is hemizygous, so every heterozygous call he
/// shows there is an error, while a female's X is diploid and heterozygous on
/// the order of her autosomes. PLINK's `--check-sex` calls a male when his X
/// heterozygosity is under a fifth of its expectation (F above 0.8); the ratio
/// takes the sample's own autosomal heterozygosity as that expectation.
const MALE_X_AUTOSOME_HET_RATIO: f64 = 0.2;

/// The call on X evidence alone.
fn call_on_x(report: &EvidenceReport) -> InferredSex {
    match report.x_autosome_het_ratio {
        Some(ratio) if ratio < MALE_X_AUTOSOME_HET_RATIO => InferredSex::Male,
        Some(_) => InferredSex::Female,
        None => InferredSex::Indeterminate,
    }
}

/// Collects every sample's result. Where the panel's Y density is
/// uninformative, the calls come from X alone.
fn finalize_records(
    records: impl IntoIterator<Item = Result<SexInferenceRecord, InferenceError>>,
    platform: &PlatformDefinition,
) -> Result<Vec<SexInferenceRecord>, SexInferenceError> {
    let mut records = records.into_iter().collect::<Result<Vec<_>, _>>()?;
    // infer_sex reads a missing density as zero, which calls every sample
    // female, and a saturated density is one, which calls nearly every sample
    // male -- most confidently the females, whose no-calls were the signal that
    // got removed. Neither is evidence; the X heterozygosity is.
    if y_density_is_uninformative(&records, platform) {
        for record in &mut records {
            record.inference.final_call = call_on_x(&record.inference.report);
        }
    }
    Ok(records)
}

fn write_results(
    path: &Path,
    records: &[SexInferenceRecord],
    build: GenomeBuild,
) -> Result<(), SexInferenceError> {
    crate::output::write_atomically(path, |writer| {
        writeln!(writer, "{}", SEX_TSV_HEADER)?;
        for record in records {
            let label = sex_label(record.inference.final_call);
            let report = &record.inference.report;
            let y_density = report
                .y_genome_density
                .map_or("NA".to_string(), |v| format!("{v:.6}"));
            let x_ratio = report
                .x_autosome_het_ratio
                .map_or("NA".to_string(), |v| format!("{v:.6}"));
            let composite = report
                .composite_sex_index
                .map_or("NA".to_string(), |v| format!("{v:.6}"));

            writeln!(
                writer,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                record.individual_id,
                format!("{:?}", build),
                label,
                y_density,
                x_ratio,
                composite,
                report.auto_valid_count,
                report.auto_het_count,
                report.x_non_par_valid_count,
                report.x_non_par_het_count,
                report.y_non_par_valid_count,
                report.y_par_valid_count,
            )?;
        }
        Ok(())
    })?;
    Ok(())
}

fn sex_label(sex: InferredSex) -> &'static str {
    match sex {
        InferredSex::Male => "male",
        InferredSex::Female => "female",
        InferredSex::Indeterminate => "indeterminate",
    }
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
}

impl BuildEvidence {
    #[cfg(test)]
    fn chosen(self) -> Option<GenomeBuild> {
        match self {
            Self::Proven(build) | Self::Guessed { build, .. } => Some(build),
            Self::Conflict { .. } => None,
        }
    }
}

/// GRCh37 chrX is 155,270,560 bp long, so an X position past it is GRCh38.
const GRCH37_CHRX_LENGTH: u64 = 155_270_560;
/// GRCh38 chrY is 57,227,415 bp long, so a Y position past it is GRCh37.
const GRCH38_CHRY_LENGTH: u64 = 57_227_415;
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

fn infer_build(loci: &[Locus]) -> BuildEvidence {
    // Without a proof, an array whose last X probe sits near the end of the
    // chromosome tells the builds apart by where that end is.
    const GRCH38_THRESHOLD: u64 = 155_700_000;
    const GRCH37_THRESHOLD: u64 = 154_900_000;

    let mut max_x = None;
    let mut max_y = None;
    let mut contested = false;
    for (chrom, positions) in loci {
        let last = positions.iter().max().map(|&position| u64::from(position));
        let mut differs = |differs: fn(u64) -> bool| {
            contested |= positions.iter().any(|&position| differs(u64::from(position)));
        };
        match Region::of(chrom) {
            Some(Region::X | Region::XPar) => {
                max_x = max_x.max(last);
                differs(x_par_assignment_differs);
            }
            Some(Region::Y) => {
                max_y = max_y.max(last);
                differs(y_par_assignment_differs);
            }
            Some(Region::Autosome) | None => {}
        }
    }

    let proves_38 = max_x.is_some_and(|pos| pos > GRCH37_CHRX_LENGTH);
    let proves_37 = max_y.is_some_and(|pos| pos > GRCH38_CHRY_LENGTH);
    match (proves_38, proves_37) {
        (true, true) => BuildEvidence::Conflict {
            max_x: max_x.unwrap_or(0),
            max_y: max_y.unwrap_or(0),
        },
        (true, false) => BuildEvidence::Proven(GenomeBuild::Build38),
        (false, true) => BuildEvidence::Proven(GenomeBuild::Build37),
        (false, false) => {
            let build = match max_x {
                Some(pos) if pos >= GRCH38_THRESHOLD => GenomeBuild::Build38,
                Some(pos) if pos >= GRCH37_THRESHOLD => GenomeBuild::Build37,
                _ => GenomeBuild::Build38,
            };
            BuildEvidence::Guessed { build, contested }
        }
    }
}

fn ensure_informative_platform(platform: &PlatformDefinition) -> Result<(), SexInferenceError> {
    if platform.n_attempted_autosomes == 0 {
        return Err(SexInferenceError::InsufficientInformativeVariants {
            autosomes: platform.n_attempted_autosomes,
            y_non_par: platform.n_attempted_y_nonpar,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::Chrom;
    use crate::reader::bgzf::compress;
    use infer_sex::{Chromosome, SexInferenceAccumulator, VariantInfo};
    use std::collections::HashSet;
    use std::fs::File;
    use std::io::BufWriter;
    use tempfile::tempdir;

    /// A run for each row, on the chromosome of that label.
    fn loci(rows: &[(&str, u32)]) -> Vec<Locus> {
        rows.iter().map(|&(label, position)| (Chrom::of_locus(label), vec![position])).collect()
    }

    #[test]
    fn a_region_is_known_by_every_label_it_has() {
        for (region, labels) in [
            (Some(Region::X), &["X", "chrX", "x", "23"][..]),
            (Some(Region::Y), &["Y", "chrY", "24"]),
            (Some(Region::Autosome), &["1", "chr22", "01"]),
            (Some(Region::XPar), &["25", "XY", "xy", "chrXY", "PAR1", "PAR2", "chrPAR2", "par1"]),
            (None, &["MT", "26", "PAR3", "0", "chrUn_gl000220"]),
        ] {
            for label in labels {
                assert_eq!(Region::of(&Chrom::of_locus(label)), region, "{label}");
            }
        }
    }

    #[test]
    fn infer_build_detects_build_thresholds() {
        let runs = loci(&[("chrX", 155_800_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Proven(GenomeBuild::Build38)
        );

        let runs = loci(&[("X", 155_000_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Build37,
                contested: true
            }
        );

        let runs = loci(&[("X", 154_910_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Build37,
                contested: false
            }
        );

        assert_eq!(
            infer_build(&[]),
            BuildEvidence::Guessed {
                build: GenomeBuild::Build38,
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
            let runs = loci(&[
                ("X", 2_750_000),
                ("X", max_x),
            ]);
            assert_eq!(
                infer_build(&runs),
                BuildEvidence::Proven(GenomeBuild::Build38),
                "max X {max_x}"
            );
            let selection = Selection::from_loci(&runs, GenomeBuild::Build38);
            assert_eq!(selection.rows(), 2, "both rows are non-PAR X in GRCh38");
        }
        let runs = loci(&[("X", 155_270_560)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Build37,
                contested: false
            },
            "the last GRCh37 base proves nothing, and is non-PAR in both builds"
        );
    }

    #[test]
    fn a_long_y_proves_build37_and_conflicts_with_a_long_x() {
        let runs = loci(&[("Y", 58_000_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Proven(GenomeBuild::Build37)
        );

        let runs = loci(&[
            ("X", 155_500_000),
            ("Y", 58_000_000),
        ]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Conflict {
                max_x: 155_500_000,
                max_y: 58_000_000
            }
        );
        assert!(matches!(
            resolve_build(None, &runs),
            Err(SexInferenceError::ConflictingBuildEvidence {
                max_x: 155_500_000,
                max_y: 58_000_000
            })
        ));
        assert_eq!(
            resolve_build(Some(GenomeBuild::Build37), &runs).unwrap(),
            GenomeBuild::Build37,
            "--build overrides the evidence"
        );
    }

    #[test]
    fn a_guess_is_contested_only_where_the_par_boundaries_differ() {
        let runs = loci(&[
            ("X", 1_000_000),
            ("Y", 10_000_000),
        ]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Build38,
                contested: false
            }
        );
        for key in [
            ("X", 2_700_000),
            ("Y", 57_000_000),
        ] {
            let runs = loci(&[("X", 1_000_000), key]);
            assert_eq!(
                infer_build(&runs),
                BuildEvidence::Guessed {
                    build: GenomeBuild::Build38,
                    contested: true
                }
            );
        }
    }

    /// hg38 non-PAR X ends below the Build38 threshold, so with PAR2 coded apart
    /// from X the build is only visible in the PAR-coded rows. Those rows count as
    /// X PAR inside the PAR intervals and nowhere else, and neither does an X row beside one.
    #[test]
    fn par_coded_rows_set_the_build_and_count_only_inside_the_par() {
        let keys = [
            ("1", 1_000),
            ("X", 3_000_000),
            ("X", 88_500_000),
            ("X", 155_000_000),
            ("XY", 1_000_000),
            ("25", 88_500_000),
            ("PAR2", 155_800_000),
        ];
        let runs = loci(&keys);
        assert_eq!(infer_build(&runs).chosen(), Some(GenomeBuild::Build38));
        // All but the two rows at the position of the `25` outside the PAR.
        assert_eq!(Selection::from_loci(&runs, GenomeBuild::Build38).rows(), 5);
    }

    #[test]
    fn a_platform_counts_the_sampled_autosomes_and_y_outside_the_par() {
        let y = [3_000_000, 56_887_902, 56_887_903];
        let runs = vec![(Chrom::parse("1"), (10_000..13_000).collect()), (Chrom::parse("Y"), y.to_vec())];
        let selection = Selection::from_loci(&runs, GenomeBuild::Build38);
        let platform = selection.platform();
        assert_eq!((platform.n_attempted_autosomes, platform.n_attempted_y_nonpar), (2_000, 2));
        assert_eq!(selection.rows(), 2_003);
    }

    #[test]
    fn ensure_informative_platform_rejects_missing_loci() {
        let ok_platform = PlatformDefinition {
            n_attempted_autosomes: 1,
            n_attempted_y_nonpar: 1,
        };
        ensure_informative_platform(&ok_platform).expect("platform should be accepted");

        let missing_autosomes = PlatformDefinition {
            n_attempted_autosomes: 0,
            n_attempted_y_nonpar: 5,
        };
        let err = ensure_informative_platform(&missing_autosomes)
            .expect_err("should reject missing autosomes");
        match err {
            SexInferenceError::InsufficientInformativeVariants {
                autosomes,
                y_non_par,
            } => {
                assert_eq!(autosomes, 0);
                assert_eq!(y_non_par, 5);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn manual_accumulators_produce_expected_calls() {
        let build = GenomeBuild::Build38;
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 80,
        };
        let config = InferenceConfig {
            build,
            platform,
            thresholds: None,
        };

        let mut female_acc = SexInferenceAccumulator::new(config);
        let mut male_acc = SexInferenceAccumulator::new(config);

        for i in 0..400u64 {
            let pos = 1_000_000 + i;
            female_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos,
                is_heterozygous: i % 2 == 0,
            });
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos,
                is_heterozygous: i % 3 == 0,
            });
        }

        for i in 0..200u64 {
            let pos = 3_000_000 + i;
            female_acc.process_variant(&VariantInfo {
                chrom: Chromosome::X,
                pos,
                is_heterozygous: true,
            });
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::X,
                pos,
                is_heterozygous: false,
            });
        }

        for i in 0..80u64 {
            let pos = 3_000_000 + i;
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Y,
                pos,
                is_heterozygous: false,
            });
        }

        let female_result = female_acc.finish().unwrap();
        let male_result = male_acc.finish().unwrap();

        assert_eq!(female_result.final_call, InferredSex::Female);
        assert_eq!(male_result.final_call, InferredSex::Male);

        assert!(
            female_result
                .report
                .y_genome_density
                .expect("female density")
                < 0.2
        );
        assert!(
            female_result
                .report
                .x_autosome_het_ratio
                .expect("female ratio")
                > 0.5
        );
        assert!(male_result.report.y_genome_density.expect("male density") > 0.5);
        assert!(male_result.report.x_autosome_het_ratio.expect("male ratio") < 0.2);
    }

    /// A female genotyped on a panel filtered to called sites.
    ///
    /// Her chrY loci are absent from the input, so they are never "attempted"
    /// either, and the density she produces is 1.0 -- the same value a male
    /// produces, for the opposite reason. The evidence that separates them was
    /// removed before the file was written, and the density can no longer see
    /// the difference.
    #[test]
    fn saturated_panel_is_detected_when_no_locus_is_missing() {
        let build = GenomeBuild::Build38;
        // "Attempted" counted off a file that retains only called sites.
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 12,
        };
        let config = InferenceConfig {
            build,
            platform,
            thresholds: None,
        };
        let mut acc = SexInferenceAccumulator::new(config);

        for i in 0..400u64 {
            acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos: 1_000_000 + i,
                is_heterozygous: i % 2 == 0,
            });
        }
        // Every attempted Y locus calls, because the ones that failed are gone.
        for i in 0..12u64 {
            acc.process_variant(&VariantInfo {
                chrom: Chromosome::Y,
                pos: 3_000_000 + i,
                is_heterozygous: false,
            });
        }

        let result = acc.finish().unwrap();
        let density = result.report.y_genome_density.expect("density");
        // infer_sex adds its epsilon (1e-9) to the autosome numerator, so the
        // saturated density is 400 / (400 + 1e-9), a hair below 1.0.
        assert!(
            (density - 1.0).abs() < 1e-9,
            "a filtered panel yields a saturated density by construction, got {density}"
        );
        assert!(
            y_density_is_uninformative(&[record("F1", result)], &platform),
            "zero missingness across the panel must be recognized"
        );
    }

    fn record(individual_id: &str, inference: InferenceResult) -> SexInferenceRecord {
        SexInferenceRecord {
            individual_id: individual_id.to_string(),
            inference,
        }
    }

    /// A male genotyped at every locus of a thin chrY panel, or on WGS calls
    /// whose autosomes carry no no-calls, beside females who miss chrY. The
    /// panel has real dropout, so his density measures something and his call
    /// stands. Alone, the same male is a panel without dropout, and his call
    /// comes from his X.
    #[test]
    fn a_male_who_calls_every_locus_keeps_his_call_in_a_panel_with_dropout() {
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 12,
        };
        let config = InferenceConfig {
            build: GenomeBuild::Build38,
            platform,
            thresholds: None,
        };
        let finish = |male: bool| {
            let mut acc = SexInferenceAccumulator::new(config);
            for i in 0..400u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::Autosome,
                    pos: 1_000_000 + i,
                    is_heterozygous: i % 3 == 0,
                });
            }
            for i in 0..200u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::X,
                    pos: 3_000_000 + i,
                    is_heterozygous: !male && i % 2 == 0,
                });
            }
            if male {
                for i in 0..12u64 {
                    acc.process_variant(&VariantInfo {
                        chrom: Chromosome::Y,
                        pos: 3_000_000 + i,
                        is_heterozygous: false,
                    });
                }
            }
            acc.finish()
        };

        let panel = finalize_records(
            [(true, "M1"), (false, "F1"), (true, "M2")]
                .map(|(male, id)| Ok(record(id, finish(male)?))),
            &platform,
        )
        .unwrap();
        let calls: Vec<InferredSex> = panel
            .iter()
            .map(|record| record.inference.final_call)
            .collect();
        assert_eq!(
            calls,
            [InferredSex::Male, InferredSex::Female, InferredSex::Male]
        );

        let alone = finalize_records([Ok(record("M1", finish(true).unwrap()))], &platform).unwrap();
        assert_eq!(alone[0].inference.final_call, InferredSex::Male);
    }

    /// The ordinary case, which must keep working: some loci fail to call, so
    /// the density measures something real and the call stands.
    #[test]
    fn a_panel_with_dropout_is_not_saturated() {
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 80,
        };
        let config = InferenceConfig {
            build: GenomeBuild::Build38,
            platform,
            thresholds: None,
        };
        let mut acc = SexInferenceAccumulator::new(config);

        for i in 0..400u64 {
            acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos: 1_000_000 + i,
                is_heterozygous: i % 3 == 0,
            });
        }
        // 6 of 80 attempted Y loci call: real chrY dropout.
        for i in 0..6u64 {
            acc.process_variant(&VariantInfo {
                chrom: Chromosome::Y,
                pos: 3_000_000 + i,
                is_heterozygous: false,
            });
        }

        let result = acc.finish().unwrap();
        assert!(
            !y_density_is_uninformative(&[record("M1", result)], &platform),
            "a panel with genuine dropout must keep its call"
        );
    }

    /// With no chrY locus at all, infer_sex reads the missing density as zero
    /// and calls every sample female. The calls must come from X instead: a
    /// male's hemizygous X shows no heterozygosity, a female's about as much as
    /// her autosomes, and a sample without an X call has nothing to be called on.
    #[test]
    fn a_panel_without_any_y_locus_is_called_on_x() {
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 0,
        };
        let config = InferenceConfig {
            build: GenomeBuild::Build38,
            platform,
            thresholds: None,
        };
        // Heterozygous calls among 200 non-PAR X calls, or no X call at all.
        let finish = |x_het: Option<u64>| {
            let mut acc = SexInferenceAccumulator::new(config);
            for i in 0..400u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::Autosome,
                    pos: 1_000_000 + i,
                    is_heterozygous: i % 2 == 0,
                });
            }
            for i in 0..x_het.map_or(0, |_| 200u64) {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::X,
                    pos: 3_000_000 + i,
                    is_heterozygous: x_het.is_some_and(|x_het| i < x_het),
                });
            }
            record("S", acc.finish().unwrap())
        };
        // Autosomal heterozygosity is 1/2, so 19 of 200 X calls heterozygous is a
        // ratio of 0.19, and 21 is 0.21.
        let panel = [Some(0), Some(19), Some(21), Some(100), None].map(finish);
        assert!(y_density_is_uninformative(&panel, &platform));
        let calls: Vec<InferredSex> = finalize_records(panel.map(Ok), &platform)
            .unwrap()
            .iter()
            .map(|record| record.inference.final_call)
            .collect();
        assert_eq!(
            calls,
            [
                InferredSex::Male,
                InferredSex::Male,
                InferredSex::Female,
                InferredSex::Female,
                InferredSex::Indeterminate
            ]
        );
    }

    /// Female chrY calls that no genotyper should have made -- no-calls filled
    /// as reference, or reads mismapped to chrY -- leave the panel without Y
    /// dropout. Her density is then the male one, and infer_sex calls her male
    /// most confidently of all; the call must come from her X.
    #[test]
    fn a_panel_without_y_dropout_is_called_on_x() {
        let platform = PlatformDefinition {
            n_attempted_autosomes: 400,
            n_attempted_y_nonpar: 12,
        };
        let config = InferenceConfig {
            build: GenomeBuild::Build38,
            platform,
            thresholds: None,
        };
        let finish = |male: bool| {
            let mut acc = SexInferenceAccumulator::new(config);
            // One autosomal no-call, so the panel is not saturated as a whole.
            for i in 1..400u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::Autosome,
                    pos: 1_000_000 + i,
                    is_heterozygous: i % 3 == 0,
                });
            }
            for i in 0..200u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::X,
                    pos: 3_000_000 + i,
                    is_heterozygous: !male && i % 2 == 0,
                });
            }
            for i in 0..12u64 {
                acc.process_variant(&VariantInfo {
                    chrom: Chromosome::Y,
                    pos: 3_000_000 + i,
                    is_heterozygous: false,
                });
            }
            acc.finish()
        };
        let female = finish(false).unwrap();
        assert_eq!(female.final_call, InferredSex::Male, "infer_sex alone");

        let panel = finalize_records(
            [(false, "F1"), (true, "M1")].map(|(male, id)| Ok(record(id, finish(male)?))),
            &platform,
        )
        .unwrap();
        assert_eq!(panel[0].inference.final_call, InferredSex::Female);
        assert_eq!(panel[1].inference.final_call, InferredSex::Male);
    }

    #[test]
    fn sex_tsv_includes_metric_columns() -> Result<(), Box<dyn std::error::Error>> {
        let build = GenomeBuild::Build38;
        let platform = PlatformDefinition {
            n_attempted_autosomes: 10,
            n_attempted_y_nonpar: 2,
        };
        let config = InferenceConfig {
            build,
            platform,
            thresholds: None,
        };

        let mut female_acc = SexInferenceAccumulator::new(config);
        let mut male_acc = SexInferenceAccumulator::new(config);

        for i in 0..10u64 {
            female_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos: 1_000 + i,
                is_heterozygous: i % 2 == 0,
            });
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Autosome,
                pos: 1_000 + i,
                is_heterozygous: i % 3 == 0,
            });
        }
        for i in 0..2u64 {
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::Y,
                pos: 3_000_000 + i,
                is_heterozygous: false,
            });
        }
        for i in 0..4u64 {
            female_acc.process_variant(&VariantInfo {
                chrom: Chromosome::X,
                pos: 3_000_000 + i,
                is_heterozygous: true,
            });
            male_acc.process_variant(&VariantInfo {
                chrom: Chromosome::X,
                pos: 3_000_000 + i,
                is_heterozygous: false,
            });
        }

        let female = SexInferenceRecord {
            individual_id: "F1".to_string(),
            inference: female_acc.finish().unwrap(),
        };
        let male = SexInferenceRecord {
            individual_id: "M1".to_string(),
            inference: male_acc.finish().unwrap(),
        };

        let dir = tempdir()?;
        let output_path = dir.path().join("sex.tsv");
        write_results(&output_path, &[female, male], build)?;
        let tsv_contents = std::fs::read_to_string(&output_path)?;
        let mut lines = tsv_contents.lines();
        let header = lines.next().unwrap();
        assert_eq!(header, SEX_TSV_HEADER);

        for line in lines {
            let mut parts = line.split('\t');
            let _ = parts.next().unwrap();
            let build = parts.next().unwrap();
            let sex = parts.next().unwrap();
            let y_density = parts.next().unwrap();
            let x_ratio = parts.next().unwrap();
            let composite = parts.next().unwrap();
            let auto_valid = parts.next().unwrap();
            let auto_het = parts.next().unwrap();
            assert_ne!(y_density, "NA");
            assert_ne!(x_ratio, "NA");
            assert_ne!(composite, "NA");
            assert!(auto_valid.parse::<u64>().unwrap() > 0);
            assert!(auto_het.parse::<u64>().unwrap() > 0);
            let x_valid = parts.next().unwrap().parse::<u64>().unwrap();
            let _ = parts.next().unwrap();
            let y_non_par = parts.next().unwrap().parse::<u64>().unwrap();
            let y_par = parts.next().unwrap().parse::<u64>().unwrap();
            if sex == "female" {
                assert_eq!(y_non_par, 0);
                assert_eq!(y_par, 0);
            } else {
                assert!(y_non_par > 0);
                assert_eq!(y_par, 0);
            }
            assert!(x_valid > 0);
            assert_eq!(build, "Build38");
        }

        Ok(())
    }

    /// Writes a PLINK 1 fileset whose rows cover every locus class, every Build38
    /// PAR boundary, loci the accumulator ignores, missing calls and dirty padding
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
        let mut x_positions: Vec<u64> = (0..700u64).map(|i| 5_000 + i * 224_000).collect();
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

    /// A row as a test reads it: its chromosome, its position and each sample's copies of its
    /// second allele.
    type Row = (String, u32, Vec<Option<u8>>);

    /// The rows of the fileset at `bed`, read a call at a time.
    fn bed_rows(bed: &Path, n_samples: usize) -> Vec<Row> {
        let bim = std::fs::read_to_string(bed.with_extension("bim")).expect("bim");
        let calls = std::fs::read(bed).expect("bed");
        let rows = bim.lines().zip(calls[3..].chunks_exact(n_samples.div_ceil(4)));
        rows.map(|(line, row)| {
            let fields: Vec<&str> = line.split('\t').collect();
            let code = |sample: usize| usize::from(row[sample / 4] >> (2 * (sample % 4)) & 3);
            let copies = (0..n_samples).map(|sample| [Some(0), None, Some(1), Some(2)][code(sample)]);
            (fields[0].to_string(), fields[3].parse().expect("position"), copies.collect())
        })
        .collect()
    }

    /// A row for each ALT of the VCF `text`, read a GT at a time.
    fn vcf_rows(text: &str) -> Vec<Row> {
        let mut rows = Vec::new();
        for line in text.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<&str> = line.split('\t').collect();
            for (alt, _) in (1..).zip(fields[4].split(',').filter(|alt| *alt != ".")) {
                let copies = fields[9..].iter().map(|column| {
                    let gt = column.split(':').next().filter(|_| fields[8].starts_with("GT"))?;
                    let alleles = gt.split(['/', '|']).map(|allele| allele.parse::<usize>().ok());
                    let alleles = alleles.collect::<Option<Vec<usize>>>()?;
                    let copies = alleles.iter().filter(|&&allele| allele == alt).count() as u8;
                    [None, Some(2 * copies), Some(copies)].get(alleles.len()).copied().flatten()
                });
                rows.push((fields[0].to_string(), fields[1].parse().expect("position"), copies.collect()));
            }
        }
        rows
    }

    /// What infer_sex's own accumulator makes of `rows`, fed one call after another: those of X
    /// and Y, and of 2,000 autosomal rows evenly spaced in the file. Each sample is named by
    /// `initial` and its number.
    fn expected(rows: &[Row], initial: &str, build: GenomeBuild) -> Vec<SexInferenceRecord> {
        let region = |row: &Row| Region::of(&Chrom::parse(&row.0));
        let autosomes: Vec<&Row> = rows.iter().filter(|row| region(row) == Some(Region::Autosome)).collect();
        let sampled = autosomes.len().min(2_000);
        let sample = (0..sampled).map(|pick| (Chromosome::Autosome, autosomes[pick * autosomes.len() / sampled]));
        let constants = build.algorithm_constants();
        let others = rows.iter().filter_map(|row| match region(row)? {
            Region::X => Some((Chromosome::X, row)),
            Region::Y => Some((Chromosome::Y, row)),
            Region::XPar => constants.is_in_x_par(row.1.into()).then_some((Chromosome::X, row)),
            Region::Autosome => None,
        });
        let fed: Vec<(Chromosome, &Row)> = sample.chain(others).collect();
        let y_non_par = |&&(chrom, row): &&(Chromosome, &Row)| {
            chrom == Chromosome::Y && constants.is_in_y_non_par(row.1.into())
        };
        let platform = PlatformDefinition {
            n_attempted_autosomes: sampled as u64,
            n_attempted_y_nonpar: fed.iter().filter(y_non_par).count() as u64,
        };
        let config = InferenceConfig {
            build,
            platform,
            thresholds: None,
        };
        let records = (0..rows[0].2.len()).map(|sample| {
            let mut accumulator = SexInferenceAccumulator::new(config);
            for &(chrom, (_, pos, calls)) in &fed {
                if let Some(copies) = calls[sample] {
                    accumulator.process_variant(&VariantInfo {
                        chrom,
                        pos: u64::from(*pos),
                        is_heterozygous: copies == 1,
                    });
                }
            }
            Ok(SexInferenceRecord {
                individual_id: format!("{initial}{sample}"),
                inference: accumulator.finish()?,
            })
        });
        finalize_records(records, &platform).expect("records")
    }

    fn infer_path(path: &Path) -> Result<(GenomeBuild, Vec<SexInferenceRecord>), SexInferenceError> {
        infer(&mut *open_hard_calls(path)?, None, false)
    }

    #[test]
    fn a_fileset_infers_what_its_calls_one_by_one_do() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        for (n_samples, missing_percent) in [(1, 3), (7, 3), (64, 0), (203, 20)] {
            let bed = write_sex_fixture(dir.path(), n_samples, missing_percent)?;
            let (build, records) = infer_path(&bed)?;
            assert_eq!(build, GenomeBuild::Build38);
            let expected = expected(&bed_rows(&bed, n_samples), "I", build);
            assert_eq!(records, expected, "{n_samples} samples, {missing_percent}% missing");
            let calls: HashSet<&str> =
                records.iter().map(|record| sex_label(record.inference.final_call)).collect();
            // A saturated panel is called on X, which separates the fixture's sexes too.
            assert!(n_samples == 1 || calls == HashSet::from(["male", "female"]));
        }
        Ok(())
    }

    /// Rows that share positions, in runs out of order and taken up again, are sampled and
    /// counted by their places in the file.
    #[test]
    fn a_shuffled_fileset_infers_what_its_calls_one_by_one_do() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let bed = write_sex_fixture(dir.path(), 7, 3)?;
        let bim_path = bed.with_extension("bim");
        let bim = std::fs::read_to_string(&bim_path)?;
        let lines = bim.lines().enumerate().map(|(row, line)| {
            let mut fields: Vec<String> = line.split('\t').map(str::to_string).collect();
            if row < 2_600 {
                fields[0] = (1 + row * 7 / 2_600 % 3).to_string();
                fields[3] = (1_000 + row * 37 % 400).to_string();
            }
            fields.join("\t") + "\n"
        });
        std::fs::write(&bim_path, lines.collect::<String>())?;
        let (build, records) = infer_path(&bed)?;
        assert_eq!(records, expected(&bed_rows(&bed, 7), "I", build));
        Ok(())
    }

    /// A directory of per-chromosome PLINK filesets must infer exactly what the
    /// same rows in one fileset infer, and filesets whose samples differ are refused.
    #[test]
    fn per_chromosome_filesets_infer_what_one_fileset_infers()
    -> Result<(), Box<dyn std::error::Error>> {
        let merged_dir = tempdir()?;
        let bed = write_sex_fixture(merged_dir.path(), 64, 3)?;
        let expected = infer_path(&bed)?;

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

        assert_eq!(default_output(split_dir.path()), split_dir.path().join("sex.tsv"));
        assert_eq!(infer_path(split_dir.path())?, expected);

        std::fs::write(
            split_dir.path().join("fixture.chrY.fam"),
            fam.replacen("I0", "J0", 1),
        )?;
        let refusal = infer_path(split_dir.path()).expect_err("filesets of different samples");
        assert!(refusal.to_string().contains("does not list the people"), "{refusal}");
        Ok(())
    }

    #[test]
    fn a_table_goes_beside_its_genotypes() {
        let dir = tempdir().expect("tempdir");
        for (input, table) in [("a.chr1.bim", "a.chr1"), ("a.chr1", "a.chr1"), ("a.chr1.vcf.gz", "a.chr1")] {
            assert_eq!(default_output(&dir.path().join(input)), dir.path().join(format!("{table}.sex.tsv")));
        }
        for (input, table) in [
            ("gs://bucket/a.chr1.bed", "a.chr1.sex.tsv"),
            ("gs://bucket/a.chr1", "a.chr1.sex.tsv"),
            ("gs://bucket/a.chr1.pgen", "a.chr1.sex.tsv"),
            ("gs://bucket/cohort/*", "cohort.sex.tsv"),
            ("https://host/a.chr1.vcf.gz", "a.chr1.sex.tsv"),
        ] {
            assert_eq!(default_output(Path::new(input)), Path::new(table), "{input}");
        }
    }

    /// PAR rows under a code of their own -- PLINK's `25` and `XY`, plink2's
    /// `PAR1` and `PAR2` -- must infer exactly what the same rows coded `X` do.
    #[test]
    fn par_coded_rows_infer_what_the_rows_coded_x_infer() -> Result<(), Box<dyn std::error::Error>>
    {
        let reference_dir = tempdir()?;
        let expected = infer_path(&write_sex_fixture(reference_dir.path(), 64, 3)?)?;
        let constants = expected.0.algorithm_constants();
        for par_label in ["25", "XY", "chrXY", "PAR1/PAR2"] {
            let dir = tempdir()?;
            let bed = write_sex_fixture(dir.path(), 64, 3)?;
            let bim_path = bed.with_extension("bim");
            let mut relabelled = String::new();
            for line in std::fs::read_to_string(&bim_path)?.lines() {
                let mut fields: Vec<&str> = line.split('\t').collect();
                let position: u64 = fields[3].parse()?;
                // plink --split-x: everything outside the non-PAR interval moves to the PAR code.
                if fields[0] == "X" && !constants.is_in_x_non_par(position) {
                    fields[0] = match par_label {
                        "PAR1/PAR2" if position < constants.non_par_x.0 => "PAR1",
                        "PAR1/PAR2" => "PAR2",
                        label => label,
                    };
                }
                relabelled.push_str(&fields.join("\t"));
                relabelled.push('\n');
            }
            std::fs::write(&bim_path, relabelled)?;

            assert_eq!(infer_path(&bed)?, expected, "{par_label}");
        }
        Ok(())
    }

    /// A VCF whose records cover many shapes: multiallelic sites and sites without an ALT;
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

    #[test]
    fn a_vcf_and_a_bcf_infer_what_their_calls_one_by_one_do() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let text = messy_vcf(13, true, true);
        let calls = dir.path().join("calls.vcf");
        // noodles' BCF writer pads a short call after each of its alleles, so a
        // record that mixes triploid and diploid calls is written corrupt.
        let diploid = messy_vcf(13, false, false);
        std::fs::write(&calls, &diploid)?;
        write_bcf(&calls, &dir.path().join("calls.bcf"))?;
        for (name, bytes) in [
            ("messy.vcf", text.clone().into_bytes()),
            ("unterminated.vcf", text.trim_end().as_bytes().to_vec()),
            ("carriage_returns.vcf", text.replace('\n', "\r\n").into_bytes()),
            // An ID that is not ASCII.
            ("named.vcf", text.replacen("\t.\tA", "\trs\u{e9}\tA", 1).into_bytes()),
            ("small_blocks.vcf.gz", compress(text.as_bytes(), 257)),
            ("blocks.vcf.gz", compress(text.as_bytes(), 65_000)),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes)?;
            let (build, records) = infer_path(&path)?;
            assert_eq!(build, GenomeBuild::Build38, "{name}");
            assert_eq!(records, expected(&vcf_rows(&text), "S", build), "{name}");
        }
        let (build, records) = infer_path(&dir.path().join("calls.bcf"))?;
        assert_eq!(records, expected(&vcf_rows(&diploid), "S", build));
        Ok(())
    }

    /// The VCF `text`, its first record holding `columns` from its FORMAT on.
    fn with_first_columns(text: &str, columns: &str) -> String {
        let start = text.find("\n1\t").expect("a record") + 1;
        let end = start + text[start..].find('\n').expect("its end");
        let site: Vec<&str> = text[start..end].split('\t').take(8).collect();
        format!("{}{}\t{columns}{}", &text[..start], site.join("\t"), &text[end..])
    }

    /// One reader decides what a record says, so no shape of record is read by laxer rules: a
    /// record of too few samples is refused, and a dosage without a GT is called as PLINK 2 does.
    #[test]
    fn every_record_is_read_by_the_same_rules() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path().join("edited.vcf");
        let text = messy_vcf(13, true, true);
        for (columns, problem) in [
            ("GT".to_string() + &"\t0/1".repeat(12), "the calls of 12 people, not of 13"),
            ("GT".to_string() + &"\t0/1".repeat(14), "the calls of 14 people, not of 13"),
            ("GT\t0/x".to_string() + &"\t0/1".repeat(12), "'0/x' is not a genotype"),
        ] {
            std::fs::write(&path, with_first_columns(&text, &columns))?;
            let refusal = infer_path(&path).expect_err(problem);
            assert!(refusal.to_string().contains(problem), "{refusal}");
        }

        let infer_columns = |columns: String| -> Result<Vec<SexInferenceRecord>, Box<dyn std::error::Error>> {
            std::fs::write(&path, with_first_columns(&text, &columns))?;
            Ok(infer_path(&path)?.1)
        };
        let dosages = infer_columns("DS".to_string() + &"\t1.1\t0.3".repeat(6) + "\t1.9")?;
        assert_eq!(dosages, infer_columns("GT".to_string() + &"\t0/1\t./.".repeat(6) + "\t1/1")?);

        let compressed = compress(text.as_bytes(), 4_096);
        let cut = dir.path().join("cut.vcf.gz");
        std::fs::write(&cut, &compressed[..compressed.len() - 40])?;
        assert!(infer_path(&cut).is_err());

        // Cut between two blocks, every record left reads well: refused when it is opened.
        std::fs::write(&cut, &compressed[..compressed.len() - crate::reader::bgzf::EOF_BLOCK.len()])?;
        let refused = infer_path(&cut).expect_err("a cut file").to_string();
        assert!(refused.contains("cut.vcf.gz") && refused.contains("truncated"), "{refused}");

        // noodles' writer leaves bytes past the series of a triploid call.
        let triploid = dir.path().join("triploid.vcf");
        std::fs::write(&triploid, messy_vcf(13, false, true))?;
        let overrun = dir.path().join("overrun.bcf");
        write_bcf(&triploid, &overrun)?;
        assert!(infer_path(&overrun).is_err());
        Ok(())
    }
}
