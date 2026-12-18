//! `gnomon score` and `gnomon adapt`: from their arguments to their files.

use clap::Args;
use gnomon::assembly::GenomeBuild;
use gnomon::calls::{BedCalls, CallSource, Named, PgenCalls, Share, VariantCalls, named};
use gnomon::output::{parse_out_prefix, prefixed_path};
use gnomon::pipeline_error::PipelineError;
use gnomon::score::adapt::{Source, adapt};
use gnomon::score::blocks::BlockPartition;
use gnomon::score::genotype_convert::{
    ConvertOptions, ensure_plink_format, is_consumer_text, without_format_extension,
};
use gnomon::score::run::{Options, score};
use gnomon::score::types::{GenomicRegion, ScoreFiles};
use gnomon::terms::Sex;
use std::collections::HashMap;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ========================================================================================
//                              Command-line interface definition
// ========================================================================================

/// What `gnomon score` reads besides the scores and the genotypes. `gnomon all` takes the same.
#[derive(Args, Clone, Debug)]
pub struct ScoreInputs {
    /// Score only the individual IDs (IIDs) listed in this file, one per line
    #[arg(long, value_name = "FILE")]
    pub keep: Option<PathBuf>,

    /// Reference genome FASTA. Consumer (DTC) text and --panel inputs need one [default:
    /// downloaded]. Positions inside a gVCF's reference blocks are scored only when it is given
    #[arg(long, value_name = "FASTA")]
    pub reference: Option<PathBuf>,

    /// Reference panel VCF whose alleles the converted SNV calls are placed on; a call that fits
    /// none of its site's panel alleles is left missing
    #[arg(long, value_name = "VCF")]
    pub panel: Option<PathBuf>,

    /// The sample's sex, when it is known, for consumer (DTC) text and --panel inputs. Without this
    /// it is inferred from the whole file
    #[arg(long, value_enum, value_name = "SEX")]
    pub inferred_sex: Option<Sex>,

    /// Leave the calls of VCF, BCF and .pvar records missing whose FILTER is neither PASS nor
    /// missing. Without this they count, and the run says how many there were
    #[arg(long)]
    pub set_failed_calls_missing: bool,

    /// Score a PGS Catalog file without its rows for an interaction, a haplotype or a diplotype
    /// instead of refusing it. The output then says how many rows and how much weight are missing
    #[arg(long)]
    pub leave_out_joint_rows: bool,
}

impl ScoreInputs {
    /// Refuses an option that does nothing for these genotypes, which are `named` so, or a consumer (DTC)
    /// text file. The scores would be the same without it, and the user would believe otherwise.
    pub fn refuse_unused(&self, genotypes: &Path, named: Option<&Named>) -> Result<(), String> {
        let variant_file = matches!(named, Some(Named::Variants(_)));
        let plink = named.is_some() && !variant_file;
        let (path, genotypes) = (genotypes, genotypes.display());
        if self.panel.is_some() && plink {
            return Err(format!(
                "--panel places the calls of a consumer (DTC) text file, or of a VCF or BCF of one person, on the panel's alleles. '{genotypes}' is a PLINK fileset, which is scored with the alleles it has: leave --panel out."
            ));
        }
        if self.reference.is_some() && plink {
            return Err(format!(
                "--reference is for a consumer (DTC) text file, a VCF or a BCF. No reference genome is read for the PLINK fileset '{genotypes}': leave --reference out."
            ));
        }
        if self.inferred_sex.is_some() && (plink || variant_file && self.panel.is_none()) {
            return Err(format!(
                "--inferred-sex is for a consumer (DTC) text file, or a VCF or BCF with --panel. It is not used for '{genotypes}': leave --inferred-sex out."
            ));
        }
        if self.set_failed_calls_missing {
            refuse_without_filter(path, named)?;
        }
        Ok(())
    }
}

/// Refuses `--set-failed-calls-missing` for genotypes without a FILTER: PLINK 1 filesets, and a consumer
/// (DTC) text file, for which there is nothing `named`.
pub fn refuse_without_filter(genotypes: &Path, named: Option<&Named>) -> Result<(), String> {
    if named.is_some_and(Named::has_filter) { Ok(()) } else { Err(gnomon::filters::no_filter(genotypes)) }
}

#[derive(Args, Debug)]
pub struct ScoreArgs {
    /// A score file, a directory of score files, or PGS Catalog IDs separated by commas
    #[arg(value_name = "SCORES")]
    pub score: PathBuf,

    /// PLINK 1 or PLINK 2 fileset, VCF, BCF, or consumer (DTC) text file
    #[arg(value_name = "GENOTYPES")]
    pub genotypes: PathBuf,

    /// Write PREFIX.sscore and keep caches beside it [default: <GENOTYPES>_<SCORES> beside the genotypes]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    pub out: Option<PathBuf>,

    /// Genome build of the genotypes: 37 or 38 [default: found in the input]
    #[arg(long, value_parser = GenomeBuild::parse)]
    pub build: Option<GenomeBuild>,

    #[command(flatten)]
    pub inputs: ScoreInputs,

    /// Add raw sums and exact counts, for adding up scores computed on separate regions
    #[arg(long)]
    pub emit_components: bool,

    /// Add partial scores per block: `chrom`, or a BED file of non-overlapping intervals.
    /// PREFIX.blocks.tsv maps the block columns to intervals
    #[arg(long, value_name = "chrom|BED")]
    pub blocks: Option<String>,

    /// The most blocks --blocks may name; required above 500
    #[arg(long, value_name = "N", requires = "blocks")]
    pub blocks_max: Option<usize>,

    /// Write every weight that matched no variant, with the reason, to this file
    #[arg(long, value_name = "FILE")]
    pub unmatched_report: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct AdaptArgs {
    /// A score file, a directory of score files, or PGS Catalog IDs separated by commas
    #[arg(value_name = "SCORES")]
    pub score: PathBuf,

    /// The variants the genotypes have: a .bim, a .pvar or a VCF. Its calls, if any, are not read
    #[arg(long, value_name = "FILE")]
    pub sites: PathBuf,

    /// Whole genomes of people from several populations: a PLINK 1 or PLINK 2 fileset, VCF or BCF
    #[arg(long, value_name = "GENOTYPES", required_unless_present = "moves")]
    pub panel: Option<PathBuf>,

    /// Take the table that an earlier run made from a panel, PREFIX.moves.tsv, instead of a panel
    #[arg(long, value_name = "TABLE", conflicts_with_all = ["panel", "populations"])]
    pub moves: Option<PathBuf>,

    /// Table of the panel's people with the columns IID, Population and SuperPop, and PAT and MAT
    /// where it has families [default: the panel's .psam]
    #[arg(long, value_name = "TABLE")]
    pub populations: Option<PathBuf>,

    /// Write PREFIX.scores/<SCORE>.txt, and with --panel PREFIX.moves.tsv, PREFIX.missing.tsv and
    /// PREFIX.adapted.tsv
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    pub out: PathBuf,

    /// Genome build of the panel and the list: 37 or 38 [default: the one the scores state]
    #[arg(long, value_parser = GenomeBuild::parse)]
    pub build: Option<GenomeBuild>,

    /// Adapt a PGS Catalog file without its rows for an interaction, a haplotype or a diplotype
    /// instead of refusing it
    #[arg(long)]
    pub leave_out_joint_rows: bool,
}

/// Runs `gnomon adapt`, and returns the path of the directory with the scores.
pub fn run_adapt(args: &AdaptArgs) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    gnomon::text::forget_remote_text();
    gnomon::parallel::init_global_thread_pool();
    let of_panel = ["moves.tsv", "missing.tsv", "adapted.tsv"].into_iter().filter(|_| args.panel.is_some());
    for output in of_panel.chain(["scores"]) {
        ensure_output_absent(&prefixed_path(&args.out, output))?;
    }
    let mut panel = args.panel.as_deref().map(|panel| open_panel(panel, args)).transpose()?;
    let source = match (&mut panel, &args.moves) {
        (Some((panel, populations)), _) => Source::Panel(&mut **panel, populations),
        (None, Some(table)) => Source::Table(table),
        (None, None) => return Err("Name a panel with --panel, or a table made from one with --moves.".into()),
    };
    let (paths, regions) = resolve_score_files(&args.score, &args.score.to_string_lossy(), &args.out)?;
    let files = ScoreFiles {
        paths: &paths,
        regions: (!regions.is_empty()).then_some(&regions),
        genome_build: args.build.map(|build| (build, "--build")),
        leave_out_joint_rows: args.leave_out_joint_rows,
    };
    adapt(&files, &args.sites, source, &args.out)
}

/// Opens the panel at `path` for its calls, and says where its people's populations are.
fn open_panel(path: &Path, args: &AdaptArgs) -> Result<(Box<dyn CallSource>, PathBuf), Box<dyn Error + Send + Sync>> {
    if is_consumer_text(path) {
        return Err("--panel needs the genomes of many people, not a consumer (DTC) text file.".into());
    }
    let named = named(path)?;
    let beside = match &named {
        Named::Pgen(prefixes) => Some(prefixed_path(&prefixes[0], "psam")),
        Named::Bed(_) | Named::Variants(_) => None,
    };
    let panel = named.open_hard_calls()?;
    let populations = args.populations.clone().or(beside).ok_or(
        "Only a .psam says which population each person of a panel is from. For this one, name a table with the columns IID, Population and SuperPop: --populations TABLE",
    )?;
    Ok((panel, populations))
}

fn inline_pgs_output_suffix(score_arg: &str) -> String {
    let ids: Vec<&str> = score_arg
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| item.split('|').next().unwrap_or("").trim())
        .filter(|id| id.starts_with("PGS"))
        .collect();
    let count = ids.len();
    let hash = fnv1a64_hex8(score_arg.as_bytes());
    format!("pgs{count}_{hash}")
}

fn fnv1a64_hex8(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:08x}", (hash & 0xffff_ffff) as u32)
}

/// Runs `gnomon score`, and returns the path of the `.sscore` it wrote. A run beside others that read the
/// same VCF or BCF has a `share` in one reading of it.
pub fn run(args: ScoreArgs, share: Option<Share>) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    gnomon::text::forget_remote_text();
    // Initialize the Rayon global thread pool to use all available cores.
    // Routed through the shared, idempotent helper so that the multi-phase
    // `gnomon all` driver (where the VCF→PLINK conversion may have already
    // brought up the global pool lazily) cannot abort on a racing
    // `build_global()`.
    gnomon::parallel::init_global_thread_pool();

    let overall_start_time = Instant::now();
    let score_arg_str = args.score.to_string_lossy().to_string();

    // --- Output Naming & Safety Check ---
    // For inline PGS lists, use a compact deterministic suffix to keep output names short.
    let out_suffix = if !args.score.exists() && score_arg_str.contains("PGS") {
        inline_pgs_output_suffix(&score_arg_str)
    } else {
        args.score
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "scores".to_string())
    };
    if let Some(report) = args.unmatched_report.as_deref() {
        ensure_output_absent(report)?;
    }
    let blocks = match args.blocks.as_deref() {
        Some(arg) => Some(BlockPartition::parse_arg(arg).map_err(|e| format!("--blocks: {e}"))?),
        None => None,
    };
    if let Some(partition) = &blocks {
        eprintln!(
            "> Per-block partial scores over {}; block b0000 holds variants outside every block.",
            partition.describe()
        );
    }
    // Asked once, as it may take a server to say, and before anything else runs.
    let named = match is_consumer_text(&args.genotypes) {
        true => None,
        false => Some(named(&args.genotypes)?),
    };
    args.inputs.refuse_unused(&args.genotypes, named.as_ref())?;
    if args.inputs.panel.is_some() && named.is_some() {
        eprintln!(
            "> --panel supplied; using PLINK conversion path so panel harmonization is applied."
        );
    }

    let failed_missing = args.inputs.set_failed_calls_missing;
    // A PLINK input names the results after its first fileset, and any other after its file.
    let named_after = match &named {
        Some(Named::Bed(prefixes) | Named::Pgen(prefixes)) => prefixes[0].clone(),
        Some(Named::Variants(_)) | None => without_format_extension(&args.genotypes),
    };
    let output_path = match args.out.as_deref() {
        Some(prefix) => prefixed_path(prefix, "sscore"),
        None => default_output_path(&named_after, &out_suffix),
    };
    ensure_output_absent(&output_path)?;
    let sidecar_path = blocks
        .as_ref()
        .map(|_| blocks_sidecar_path(&output_path));
    if let Some(sidecar) = sidecar_path.as_deref() {
        ensure_output_absent(sidecar)?;
    }

    let mut genome_build = args.build.map(|build| (build, "--build"));
    let mut source: Box<dyn CallSource> = match &named {
        Some(Named::Bed(prefixes)) => Box::new(BedCalls::open(prefixes)?),
        Some(Named::Pgen(prefixes)) => Box::new(PgenCalls::open(prefixes)?.failed_calls_missing(failed_missing)),
        Some(Named::Variants(_)) if args.inputs.panel.is_none() => open_variants(&args)?,
        Some(Named::Variants(_)) | None => {
            // To GRCh38 where the user names no build.
            let source = "the input was converted to it; --build GRCh37 keeps the positions of a GRCh37 input";
            genome_build = genome_build.or(Some((GenomeBuild::Grch38, source)));
            Box::new(BedCalls::open(&[convert(&args)?])?)
        }
    };
    if let Some(share) = share {
        source.share_reading(share);
    }
    let (resolved_score_files, score_regions_map) = resolve_score_files(
        &args.score,
        &score_arg_str,
        args.out.as_deref().unwrap_or(&named_after),
    )?;

    if resolved_score_files.is_empty() {
        return Err("No score files were found or resolved.".into());
    }

    let score_regions_ref = (!score_regions_map.is_empty()).then_some(&score_regions_map);

    eprintln!("> Scoring {} with {} score file(s)...", args.genotypes.display(), resolved_score_files.len());
    let started = Instant::now();
    let scored = score(
        &mut *source,
        &ScoreFiles {
            paths: &resolved_score_files,
            regions: score_regions_ref,
            genome_build,
            leave_out_joint_rows: args.inputs.leave_out_joint_rows,
        },
        &Options {
            keep: args.inputs.keep.as_deref(),
            blocks: blocks.as_ref(),
            blocks_max: args.blocks_max,
            unmatched_report: args.unmatched_report.as_deref(),
            ..Options::default()
        },
    )?;
    eprintln!("> Scored {} people in {:.2?}.", scored.people.len(), started.elapsed());
    scored.failed_filters.report("scored", failed_missing);
    scored.write(&output_path, score_regions_ref, args.emit_components)?;
    eprintln!("> {} columns written to {}", scored.columns.len(), output_path.display());
    let listed = args.unmatched_report.is_some();
    scored.coverage.report(&output_path.with_extension("matched.tsv"), &scored.scores, listed)?;
    if let (Some(partition), Some(sidecar)) = (&blocks, sidecar_path.as_deref()) {
        gnomon::output::write_atomically(sidecar, |writer| partition.write_sidecar(writer))?;
        eprintln!("> Block intervals written to {}", sidecar.display());
    }

    eprintln!(
        "\nSuccess! Total execution time: {:.2?}",
        overall_start_time.elapsed()
    );
    Ok(output_path)
}

/// Opens the VCF or BCF, or the directory of them, that `args` name.
fn open_variants(args: &ScoreArgs) -> Result<Box<dyn CallSource>, PipelineError> {
    let mut source = VariantCalls::open(&args.genotypes)?;
    if let Some(genome) = args.inputs.reference.as_deref() {
        source = source.with_reference(genome)?;
    }
    Ok(Box::new(source.failed_calls_missing(args.inputs.set_failed_calls_missing)))
}

/// The prefix of the PLINK fileset that the consumer file, or for --panel the VCF or BCF, of `args` is
/// converted to. Under --out that goes under PREFIX's directory, beside downloaded score files, so
/// nothing is written beside the genotypes.
fn convert(args: &ScoreArgs) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let cache_root = args.out.as_deref().map(cache_dir_beside);
    let options = ConvertOptions {
        reference: args.inputs.reference.as_deref(),
        build: args.build,
        panel: args.inputs.panel.as_deref(),
        sex: args.inputs.inferred_sex,
        set_failed_calls_missing: args.inputs.set_failed_calls_missing,
        cache_root: cache_root.as_deref(),
    };
    ensure_plink_format(&args.genotypes, &options)
}

/// The `--blocks` sidecar beside an `.sscore`: `<stem>.blocks.tsv`.
fn blocks_sidecar_path(output_path: &Path) -> PathBuf {
    output_path.with_extension("blocks.tsv")
}

fn ensure_output_absent(output_path: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    if output_path.exists() {
        return Err(format!(
            "Output file '{}' already exists. Gnomon will not overwrite it. Please remove it or rename it before running.",
            output_path.display()
        )
        .into());
    }
    // Refuse now, before preparation, when the results could not be saved: typically
    // a default location beside read-only inputs.
    gnomon::output::ensure_output_writable(output_path)?;
    Ok(())
}

fn is_remote_prefix(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    raw.starts_with("gs://") || raw.starts_with("http://") || raw.starts_with("https://")
}

/// The directory of `path`, or the working directory when `path` is remote.
fn local_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty() && !is_remote_prefix(path))
        .unwrap_or_else(|| Path::new("."))
}

/// `<genotypes>_<scores>.sscore`, where a run without `--out` writes. The name is used
/// whole, because a fileset prefix may have dots of its own.
fn default_output_path(genotypes: &Path, scores: &str) -> PathBuf {
    let mut name = genotypes
        .file_name()
        .map_or_else(|| OsString::from("gnomon_results"), OsString::from);
    name.push(format!("_{scores}.sscore"));
    local_dir(genotypes).join(name)
}

/// Where a run whose files are named after `prefix` keeps its caches.
pub fn cache_dir_beside(prefix: &Path) -> PathBuf {
    local_dir(prefix).join("gnomon_score_cache")
}

fn resolve_score_files(
    score_arg: &Path,
    score_arg_str: &str,
    cache_anchor: &Path,
) -> Result<(Vec<PathBuf>, HashMap<String, GenomicRegion>), Box<dyn Error + Send + Sync>> {
    if !score_arg.exists() && score_arg_str.contains("PGS") {
        let scores_cache_dir = cache_dir_beside(cache_anchor);
        let resolved = gnomon::score::download::resolve_and_download_scores(score_arg_str, &scores_cache_dir)?;
        return Ok((resolved.paths, resolved.regions));
    }

    let files = if score_arg.is_dir() {
        score_files_in(score_arg)?
    } else {
        vec![score_arg.to_path_buf()]
    };
    Ok((files, HashMap::new()))
}

/// The files of a directory, apart from hidden ones.
fn score_files_in(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_name().to_string_lossy().starts_with('.') && entry.path().is_file() {
            files.push(entry.path());
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_names_its_files_that_are_not_hidden() {
        let dir = tempfile::tempdir().unwrap();
        let header = "variant_id\teffect_allele\tother_allele\tSCORE\n";
        for name in ["a.tsv", "b.txt", ".hidden"] {
            fs::write(dir.path().join(name), header).unwrap();
        }
        fs::create_dir(dir.path().join("inner")).unwrap();
        let (files, regions) =
            resolve_score_files(dir.path(), &dir.path().to_string_lossy(), dir.path())
                .unwrap();
        let mut names: Vec<String> = files
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["a.tsv", "b.txt"]);
        assert!(regions.is_empty());
    }

    #[test]
    fn default_results_are_named_after_the_input_beside_it() {
        for (genotypes, expected) in [
            ("/data/person.vcf.gz", "/data/person_w.sscore"),
            ("/data/person.chr1.BCF", "/data/person.chr1_w.sscore"),
            ("genome.txt", "./genome_w.sscore"),
            ("/data/genome.txt.gz", "/data/genome_w.sscore"),
            ("/data/genome.zip", "/data/genome_w.sscore"),
            ("gs://bucket/person.vcf.bgz", "./person_w.sscore"),
            ("gs://bucket/cohort/", "./cohort_w.sscore"),
            ("gs://bucket/cohort/*", "./cohort_w.sscore"),
            ("/data/.vcf", "/data/.vcf_w.sscore"),
            ("/data/arrays.chr22", "/data/arrays.chr22_w.sscore"),
        ] {
            let named_after = super::without_format_extension(genotypes.as_ref());
            let path = super::default_output_path(&named_after, "w");
            assert_eq!(path.to_str(), Some(expected));
        }
    }
}
