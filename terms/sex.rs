use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use thiserror::Error;

use crate::adapt_plink2::GenomeBuild;
use crate::calls::{CallSource, Locus, open_hard_calls};
use crate::map::io::derive_local_output_path;
use crate::pipeline_error::PipelineError;
use crate::terms::sex_call::{EvidenceCounts, Sex, SexCall, call_panel};
use crate::terms::sex_rows::{Region, Selection};

#[derive(Debug, Error)]
pub enum SexInferenceError {
    #[error("genotype I/O error: {0}")]
    Genotypes(#[from] PipelineError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "the genotypes changed while they were read: {observed} of the {expected} selected variants were found again"
    )]
    Changed { expected: usize, observed: usize },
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
    let mut source = open_hard_calls(genotype_path)?;
    // Refuse before inference when the table could not be saved, typically a
    // default location beside read-only inputs.
    let output = default_output(genotype_path);
    crate::output::ensure_output_writable(&output)?;
    let (build, records) = infer(&mut *source, force_build, true)?;

    write_results(&output, &records, build)?;
    report_calls(&records);

    Ok(output)
}

/// Identical to [`infer_sex_to_tsv`] but writes the sex TSV at an explicit
/// caller-provided path instead of beside the genotypes. Used by
/// `gnomon sex --out PREFIX`, and so by `gnomon all --out PREFIX`.
pub fn infer_sex_to_tsv_at(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    output_path: &Path,
) -> Result<PathBuf, SexInferenceError> {
    // Refuse before inference when the table could not be saved.
    crate::output::ensure_output_writable(output_path)?;
    let (build, records) = infer(&mut *open_hard_calls(genotype_path)?, force_build, true)?;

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
    let (_, records) = infer(&mut *open_hard_calls(genotype_path)?, force_build, false)?;
    Ok(records.first().map(|record| record.call.sex))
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
        (build, Selection::from_loci(&loci, build)?)
    };
    let mut progress = TermsProgress::new(selection.rows(), show_progress);
    let evidence = selection.count(source, |counted| progress.update(counted, selection.rows()))?;
    progress.finish();
    let calls = call_panel(selection.panel(), &evidence);
    let records = source
        .samples()
        .iter()
        .zip(calls)
        .zip(evidence)
        .map(|((sample, call), counts)| SexInferenceRecord {
            individual_id: sample.iid.clone(),
            call,
            counts,
        })
        .collect();
    Ok((build, records))
}

/// The build `force_build` names, or the one the X and Y positions imply. A
/// guess that some locus contests is warned about; coordinates that prove both
/// builds are refused, since either choice would miscount someone's PAR calls.
fn resolve_build(
    force_build: Option<GenomeBuild>,
    loci: &[Locus],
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::Chrom;
    use crate::reader::bgzf::compress;
    use crate::terms::sex_call::{LocusClass, Panel, X_WINDOW};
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
            BuildEvidence::Proven(GenomeBuild::Grch38)
        );

        let runs = loci(&[("X", 155_000_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
                contested: true
            }
        );

        let runs = loci(&[("X", 154_910_000)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
                contested: false
            }
        );

        assert_eq!(
            infer_build(&[]),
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
            let runs = loci(&[
                ("X", 2_750_000),
                ("X", max_x),
            ]);
            assert_eq!(
                infer_build(&runs),
                BuildEvidence::Proven(GenomeBuild::Grch38),
                "max X {max_x}"
            );
            for position in [2_750_000, max_x] {
                assert_ne!(
                    LocusClass::of_x(GenomeBuild::Grch37, u64::from(position)),
                    LocusClass::of_x(GenomeBuild::Grch38, u64::from(position)),
                    "{position} is PAR in one build only"
                );
            }
        }
        let runs = loci(&[("X", 155_270_560)]);
        assert_eq!(
            infer_build(&runs),
            BuildEvidence::Guessed {
                build: GenomeBuild::Grch37,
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
            BuildEvidence::Proven(GenomeBuild::Grch37)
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
            resolve_build(Some(GenomeBuild::Grch37), &runs).unwrap(),
            GenomeBuild::Grch37,
            "--build overrides the evidence"
        );
    }

    /// chrY of T2T-CHM13 is 62,460,029 bp long and its chrX 154,259,566.
    #[test]
    fn a_position_in_neither_build_is_refused_until_a_build_is_given() {
        for (chromosome, position) in [("Y", 62_000_000), ("X", 156_040_896)] {
            let runs = loci(&[(chromosome, position)]);
            let err = resolve_build(None, &runs).expect_err("the build is neither");
            assert!(err.to_string().contains("--build"), "{err}");
            assert_eq!(
                resolve_build(Some(GenomeBuild::Grch37), &runs).unwrap(),
                GenomeBuild::Grch37
            );
        }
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
                build: GenomeBuild::Grch38,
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
                    build: GenomeBuild::Grch38,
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
        assert_eq!(infer_build(&runs).chosen(), Some(GenomeBuild::Grch38));
        // All but the two rows at the position of the `25` outside the PAR.
        assert_eq!(Selection::from_loci(&runs, GenomeBuild::Grch38).expect("rows").rows(), 5);
    }

    #[test]
    fn a_panel_without_autosomes_is_refused() {
        let refusal = Selection::from_loci(&loci(&[("X", 3_000_000)]), GenomeBuild::Grch38).err();
        assert!(matches!(refusal, Some(SexInferenceError::NoAutosomes)));
    }

    /// The autosomes are sampled as often as the X outside the PAR has rows, within bounds, and the
    /// panel counts the sample, the Y outside the PAR, and the stretches of X that hold rows.
    #[test]
    fn a_panel_counts_the_rows_that_decide() {
        let y = (Chrom::parse("Y"), vec![3_000_000, 56_887_902, 56_887_903]);
        for (autosomal, x, autosomes, x_windows) in [
            (3_000, 1, 2_000, 1),
            (1_500, 1, 1_500, 1),
            (9_000, 4_000, 4_000, 16),
            (30_000, 25_000, 20_000, 100),
        ] {
            let runs = vec![
                (Chrom::parse("1"), (10_000..10_000 + autosomal).collect()),
                (Chrom::parse("X"), (0..x).map(|row| 3_000_000 + 1_000 * row).collect()),
                y.clone(),
            ];
            let selection = Selection::from_loci(&runs, GenomeBuild::Grch38).expect("rows");
            let expected = Panel {
                autosomes,
                y_non_par: 2,
                x_windows,
            };
            assert_eq!(*selection.panel(), expected, "{autosomal} autosomal rows and {x} of X");
            assert_eq!(selection.rows(), autosomes as usize + x as usize + 3);
        }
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

    /// The calls of `rows` counted one after another: those of X and Y, and of autosomal rows evenly
    /// spaced in the file, as many as X has outside the PAR but 2,000 to 20,000. Each sample is named
    /// by `initial` and its number.
    fn expected(rows: &[Row], initial: &str, build: GenomeBuild) -> Vec<SexInferenceRecord> {
        let region = |row: &Row| Region::of(&Chrom::parse(&row.0));
        let class = |row: &Row| match region(row)? {
            Region::X => LocusClass::of_x(build, row.1.into()),
            Region::Y => LocusClass::of_y(build, row.1.into()),
            Region::XPar => LocusClass::of_x(build, row.1.into()).filter(|&class| class == LocusClass::XPar),
            Region::Autosome => None,
        };
        let others: Vec<(LocusClass, &Row)> = rows.iter().filter_map(|row| Some((class(row)?, row))).collect();
        let positions = |wanted: LocusClass| -> Vec<u64> {
            others.iter().filter(|other| other.0 == wanted).map(|other| other.1.1.into()).collect()
        };
        let x = positions(LocusClass::XNonPar);
        let autosomes: Vec<&Row> = rows.iter().filter(|row| region(row) == Some(Region::Autosome)).collect();
        let sampled = x.len().clamp(2_000, 20_000).min(autosomes.len());
        let panel = Panel {
            autosomes: sampled as u64,
            y_non_par: positions(LocusClass::YNonPar).len() as u64,
            x_windows: x.iter().map(|position| position / X_WINDOW).collect::<HashSet<u64>>().len() as u64,
        };
        let sample = (0..sampled).map(|pick| (LocusClass::Autosome, autosomes[pick * autosomes.len() / sampled]));
        let counted: Vec<(LocusClass, &Row)> = sample.chain(others.iter().copied()).collect();
        let evidence: Vec<EvidenceCounts> = (0..rows[0].2.len())
            .map(|person| {
                let mut counts = EvidenceCounts::default();
                for (class, row) in &counted {
                    if let Some(copies) = row.2[person] {
                        counts.add(*class, 1, u64::from(copies == 1));
                    }
                }
                counts
            })
            .collect();
        let calls = call_panel(&panel, &evidence);
        let people = evidence.into_iter().zip(calls).enumerate();
        people
            .map(|(person, (counts, call))| SexInferenceRecord {
                individual_id: format!("{initial}{person}"),
                call,
                counts,
            })
            .collect()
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
            assert_eq!(build, GenomeBuild::Grch38);
            let expected = expected(&bed_rows(&bed, n_samples), "I", build);
            assert_eq!(records, expected, "{n_samples} samples, {missing_percent}% missing");
            let calls: HashSet<&str> =
                records.iter().map(|record| record.call.sex.label()).collect();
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

    /// PAR rows under a code of their own -- PLINK's `25` and `XY`, plink2's
    /// `PAR1` and `PAR2` -- must infer exactly what the same rows coded `X` do.
    #[test]
    fn par_coded_rows_infer_what_the_rows_coded_x_infer() -> Result<(), Box<dyn std::error::Error>>
    {
        let reference_dir = tempdir()?;
        let expected = infer_path(&write_sex_fixture(reference_dir.path(), 64, 3)?)?;
        for par_label in ["25", "XY", "chrXY", "PAR1/PAR2"] {
            let dir = tempdir()?;
            let bed = write_sex_fixture(dir.path(), 64, 3)?;
            let bim_path = bed.with_extension("bim");
            let mut relabelled = String::new();
            for line in std::fs::read_to_string(&bim_path)?.lines() {
                let mut fields: Vec<&str> = line.split('\t').collect();
                let position: u64 = fields[3].parse()?;
                // plink --split-x: everything outside the non-PAR interval moves to the PAR code.
                let class = LocusClass::of_x(expected.0, position);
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

            assert_eq!(infer_path(&bed)?, expected, "{par_label}");
        }

        // Outside the PAR the code and the position disagree, and such a row counts nowhere.
        let dir = tempdir()?;
        let bed = write_sex_fixture(dir.path(), 64, 3)?;
        let bim_path = bed.with_extension("bim");
        std::fs::write(&bim_path, std::fs::read_to_string(&bim_path)?.replace("\nX\t", "\n25\t"))?;
        let (_, records) = infer_path(&bed)?;
        for (record, before) in records.iter().zip(&expected.1) {
            assert_eq!((record.counts.x_par_valid, record.counts.x_non_par_valid), (before.counts.x_par_valid, 0));
            assert!(before.counts.x_non_par_valid > 0);
        }
        Ok(())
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
            assert_eq!(build, GenomeBuild::Grch38, "{name}");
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
        std::fs::write(&cut, &compressed[..compressed.len() - crate::files::BGZF_EOF_BLOCK.len()])?;
        let refused = infer_path(&cut).err().expect("a cut file").to_string();
        assert!(refused.contains("cut.vcf.gz' is truncated"), "{refused}");

        // noodles' writer leaves bytes past the series of a triploid call.
        let triploid = dir.path().join("triploid.vcf");
        std::fs::write(&triploid, messy_vcf(13, false, true))?;
        let overrun = dir.path().join("overrun.bcf");
        write_bcf(&triploid, &overrun)?;
        assert!(infer_path(&overrun).is_err());
        Ok(())
    }
}
