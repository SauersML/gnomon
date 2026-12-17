use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use thiserror::Error;

use crate::adapt_plink2::GenomeBuild;
use crate::assembly::{Known, Reach, find_build};
use crate::calls::{CallSource, Locus, open_hard_calls};
use crate::map::io::derive_local_output_path;
use crate::pipeline_error::PipelineError;
use crate::terms::sex_call::{EvidenceCounts, Sex, SexCall, call_panel};
use crate::terms::sex_rows::Selection;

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
    #[error("the genome build is not clear: {0}")]
    NoBuild(String),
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

/// Infers every sample's sex and writes the table to `output`, or else beside the genotypes. The calls
/// of records that failed a filter are missing when `failed_missing`. Returns the table's path.
pub fn infer_sex_to_tsv(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    failed_missing: bool,
    output: Option<&Path>,
) -> Result<PathBuf, SexInferenceError> {
    crate::files::forget_remote_text();
    let mut source = open_hard_calls(genotype_path, failed_missing)?;
    // Refuse before inference when the table could not be saved, typically a
    // default location beside read-only inputs.
    let output = output.map_or_else(|| default_output(genotype_path), Path::to_path_buf);
    crate::output::ensure_output_writable(&output)?;
    let (build, records) = infer(&mut *source, force_build, true)?;
    if let Some(filters) = source.failed_filters() {
        filters.report("sex-check", failed_missing);
    }

    write_results(&output, &records, build)?;
    report_calls(&records);

    Ok(output)
}

/// The first sample's sex, or `None` when the dataset has no samples. The calls of records that failed
/// a filter are missing when `failed_missing`.
pub fn infer_first_sample_sex(
    genotype_path: &Path,
    force_build: Option<GenomeBuild>,
    failed_missing: bool,
) -> Result<Option<Sex>, SexInferenceError> {
    crate::files::forget_remote_text();
    let (_, records) = infer(&mut *open_hard_calls(genotype_path, failed_missing)?, force_build, false)?;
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

/// The build, if it is known, and one record per sample of `source`.
fn infer(
    source: &mut dyn CallSource,
    force_build: Option<GenomeBuild>,
    show_progress: bool,
) -> Result<(Option<GenomeBuild>, Vec<SexInferenceRecord>), SexInferenceError> {
    let (build, selection) = {
        let loci = source.loci()?;
        let build = settle_build(force_build, source.build(), &loci)?;
        (build, Selection::from_loci(&loci, build)?)
    };
    if build.is_none() {
        eprintln!(
            "Genome build: not known, since GRCh37 and GRCh38 both have every position. {} variants on X and Y are left out, because only one of them has them in a pseudoautosomal region; --build 37 or --build 38 counts them.",
            selection.left_out()
        );
    }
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

/// The build `stated` with --build, or else the one that the `header` and the positions tell. `None`
/// where both builds have every position. Positions that this build, or both, do not have are refused.
fn settle_build(
    stated: Option<GenomeBuild>,
    header: Option<GenomeBuild>,
    loci: &[Locus],
) -> Result<Option<GenomeBuild>, SexInferenceError> {
    let mut reach = Reach::default();
    for (chrom, positions) in loci {
        if let (Some(chromosome), Some(&last)) = (chrom.number(), positions.iter().max()) {
            reach.add(chromosome, last.into());
        }
    }
    match find_build(stated.map(|build| (build, "by --build")), header, &reach) {
        Known::Named(build, source) => {
            eprintln!("Genome build: {build}, {source}");
            Ok(Some(build))
        }
        // Which position tells it is not said: one on Y would tell a person's sex.
        Known::Only(build, _) => {
            eprintln!("Genome build: {build}, by how far the chromosomes reach");
            Ok(Some(build))
        }
        Known::Either => Ok(None),
        Known::Neither(why) | Known::AtOdds(why) => {
            Err(SexInferenceError::NoBuild(format!("{why}. {}", reach.way_out("GRCh37 or GRCh38"))))
        }
    }
}

/// How many samples were called, and why when none was. Not how many of each sex: in a file with
/// one person that is their call, which belongs in the table alone.
fn report_calls(records: &[SexInferenceRecord]) {
    let called = records
        .iter()
        .filter(|record| record.call.sex != Sex::Unknown)
        .count();
    eprintln!("Sex called for {called} of {} samples", records.len());
    if called == 0 && !records.is_empty() {
        eprintln!(
            "Warning: no sample's sex could be read. That takes about a hundred X variants spread along the chromosome, outside the pseudoautosomal regions. For a man about ten Y variants do, unless no sample misses a call on them, because then missing calls may have been filled in."
        );
    }
}

fn write_results(
    path: &Path,
    records: &[SexInferenceRecord],
    build: Option<GenomeBuild>,
) -> Result<(), SexInferenceError> {
    let build = build.map_or("NA", GenomeBuild::name);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::Chrom;
    use crate::reader::bgzf::compress;
    use crate::terms::sex_call::{LocusClass, Panel, X_WINDOW};
    use crate::terms::sex_rows::Region;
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

    /// Real GRCh38 arrays (a GSA subset and array3200) end their X probes little past the end of
    /// GRCh37's chrX, and were once read as GRCh37 by a threshold: their PAR1 tail counted as
    /// non-PAR X, and every X row past 155.26 M was dropped as PAR2.
    #[test]
    fn the_build_is_the_one_that_has_every_position() {
        let build = |rows: &[(&str, u32)]| settle_build(None, None, &loci(rows));
        for max_x in [155_270_561, 155_500_000, 155_683_512, 155_699_751] {
            assert_eq!(build(&[("X", 2_750_000), ("X", max_x)]).unwrap(), Some(GenomeBuild::Grch38), "max X {max_x}");
            for position in [2_750_000, max_x] {
                let classes = [GenomeBuild::Grch37, GenomeBuild::Grch38].map(|build| LocusClass::of_x(build, position.into()));
                assert_ne!(classes[0], classes[1], "{position} is PAR in one build only");
            }
        }
        assert_eq!(build(&[("Y", 58_000_000)]).unwrap(), Some(GenomeBuild::Grch37));
        // An autosome tells it as well, whatever X holds.
        assert_eq!(build(&[("X", 155_000_000), ("17", 83_000_000)]).unwrap(), Some(GenomeBuild::Grch38));
        assert_eq!(build(&[("X", 155_700_000), ("1", 1_000)]).unwrap(), Some(GenomeBuild::Grch38));
        assert_eq!(build(&[("X", 155_270_560), ("1", 1_000)]).unwrap(), None);
        // The header tells it where the positions cannot.
        let on_x = loci(&[("X", 1_000_000)]);
        assert_eq!(settle_build(None, Some(GenomeBuild::Grch37), &on_x).unwrap(), Some(GenomeBuild::Grch37));
    }

    /// chrY of T2T-CHM13 is 62,460,029 bp long and its chrX 154,259,566.
    #[test]
    fn positions_that_no_build_has_are_refused_whatever_is_stated() {
        let (grch37, grch38) = (Some(GenomeBuild::Grch37), Some(GenomeBuild::Grch38));
        for rows in [&[("Y", 62_000_000)][..], &[("X", 156_040_896)], &[("X", 155_500_000), ("Y", 58_000_000)]] {
            for stated in [None, grch37, grch38] {
                let refused = settle_build(stated, None, &loci(rows)).expect_err("no build").to_string();
                assert!(refused.contains("convert the genotypes to GRCh37 or GRCh38"), "{stated:?}: {refused}");
                assert!(!refused.contains("pass --build"), "{stated:?}: {refused}");
            }
        }
        // A wrong header is put right by --build, and a wrong --build is not taken.
        let on_38 = loci(&[("X", 155_500_000)]);
        assert_eq!(settle_build(grch38, grch37, &on_38).unwrap(), grch38);
        for (stated, header) in [(None, grch37), (grch37, None), (grch37, grch38)] {
            let refused = settle_build(stated, header, &on_38).expect_err("another build").to_string();
            assert!(refused.contains("pass --build GRCh38"), "{refused}");
        }
    }

    /// Where the build is not known, a row counts only if both builds have it in the same region.
    #[test]
    fn rows_that_the_builds_place_apart_are_left_out_of_an_unknown_build() {
        let runs = loci(&[
            ("1", 1_000),
            ("X", 1_000_000),
            ("X", 2_699_520),
            ("X", 2_699_521),
            ("X", 2_781_479),
            ("X", 2_781_480),
            ("X", 154_931_043),
            ("X", 154_931_044),
            ("25", 2_000_000),
            ("Y", 2_649_521),
            ("Y", 10_000_000),
            ("Y", 57_000_000),
        ]);
        let unknown = Selection::from_loci(&runs, None).expect("rows");
        assert_eq!((unknown.rows(), unknown.left_out()), (7, 5));
        assert_eq!(*unknown.panel(), Panel { autosomes: 1, y_non_par: 1, x_windows: 2 });
        for build in [GenomeBuild::Grch37, GenomeBuild::Grch38] {
            let known = Selection::from_loci(&runs, Some(build)).expect("rows");
            assert_eq!((known.rows(), known.left_out()), (12, 0), "{build}");
        }
    }

    /// A fileset cut off where both builds still have every position gets the calls that it gets
    /// with either build stated, from the rows that count in both, and says that its build is not known.
    #[test]
    fn a_file_of_an_unknown_build_is_called_without_a_guess() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let bed = write_sex_fixture(dir.path(), 64, 3)?;
        let bim_path = bed.with_extension("bim");
        let bim = std::fs::read_to_string(&bim_path)?;
        let moved = bim.lines().map(|line| {
            let mut fields: Vec<String> = line.split('\t').map(str::to_string).collect();
            if fields[0] == "X" && fields[3].parse::<u32>().expect("position") > 155_270_560 {
                fields[3] = "155270560".to_string();
            }
            fields.join("\t") + "\n"
        });
        std::fs::write(&bim_path, moved.collect::<String>())?;
        let (build, records) = infer_path(&bed)?;
        assert_eq!(build, None);
        for stated in [GenomeBuild::Grch37, GenomeBuild::Grch38] {
            let (_, with_build) = infer(&mut *open_hard_calls(&bed, false)?, Some(stated), false)?;
            for (record, stated) in records.iter().zip(&with_build) {
                assert_eq!(record.call.sex, stated.call.sex, "{}", record.individual_id);
                assert!(record.counts.x_non_par_valid <= stated.counts.x_non_par_valid);
            }
        }
        let table = dir.path().join("sex.tsv");
        write_results(&table, &records, build)?;
        assert!(std::fs::read_to_string(&table)?.lines().skip(1).all(|line| line.ends_with("\tNA")));
        Ok(())
    }

    /// With PAR2 coded apart from X, the build may be visible in the PAR-coded rows alone. Those rows
    /// count as X PAR inside the PAR intervals and nowhere else, and neither does an X row beside one.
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
        assert_eq!(settle_build(None, None, &runs).unwrap(), Some(GenomeBuild::Grch38));
        // All but the two rows at the position of the `25` outside the PAR.
        assert_eq!(Selection::from_loci(&runs, Some(GenomeBuild::Grch38)).expect("rows").rows(), 5);
    }

    #[test]
    fn a_panel_without_autosomes_is_refused() {
        let refusal = Selection::from_loci(&loci(&[("X", 3_000_000)]), Some(GenomeBuild::Grch38)).err();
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
            let selection = Selection::from_loci(&runs, Some(GenomeBuild::Grch38)).expect("rows");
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
        write_results(&path, &records, Some(GenomeBuild::Grch38)).unwrap();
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
    fn expected(rows: &[Row], initial: &str, build: Option<GenomeBuild>) -> Vec<SexInferenceRecord> {
        let build = build.expect("positions that prove the build");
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

    fn infer_path(path: &Path) -> Result<(Option<GenomeBuild>, Vec<SexInferenceRecord>), SexInferenceError> {
        infer(&mut *open_hard_calls(path, false)?, None, false)
    }

    #[test]
    fn a_fileset_infers_what_its_calls_one_by_one_do() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        for (n_samples, missing_percent) in [(1, 3), (7, 3), (64, 0), (203, 20)] {
            let bed = write_sex_fixture(dir.path(), n_samples, missing_percent)?;
            let (build, records) = infer_path(&bed)?;
            assert_eq!(build, Some(GenomeBuild::Grch38));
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
                let class = LocusClass::of_x(GenomeBuild::Grch38, position);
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
            assert_eq!(build, Some(GenomeBuild::Grch38), "{name}");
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
