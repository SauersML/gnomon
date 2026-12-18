//! `gnomon score` and `gnomon adapt`: from their arguments to their files.

use clap::Args;
use gnomon::adapt_plink2::GenomeBuild;
use gnomon::calls::{BedCalls, CallSource, PgenCalls, VariantCalls};
use gnomon::files::{gcs_billing_project_from_env, get_shared_runtime, load_adc_credentials};
use gnomon::output::{parse_out_prefix, prefixed_path};
use gnomon::pipeline_error::PipelineError;
use gnomon::score::adapt::{Source, adapt};
use gnomon::score::blocks::BlockPartition;
use gnomon::score::filesets::{genotype_table, strip_fileset_extension};
use gnomon::score::genotype_convert::{
    ConvertOptions, InputFormat, ensure_plink_format, require_input_format, without_format_extension,
};
use gnomon::score::run::{Options, score};
use gnomon::score::types::{GenomicRegion, ScoreFiles};
use gnomon::terms::Sex;
use natord::compare;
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
    /// Refuses an option that does nothing for these genotypes. The scores would be the same
    /// without it, and the user would believe otherwise.
    pub fn refuse_unused(&self, genotypes: &Path, format: InputFormat) -> Result<(), String> {
        let variant_file = matches!(format, InputFormat::Vcf | InputFormat::Bcf);
        let plink = format == InputFormat::Plink;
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
            refuse_without_filter(path, format)?;
        }
        Ok(())
    }
}

/// Refuses `--set-failed-calls-missing` for genotypes without a FILTER.
pub fn refuse_without_filter(genotypes: &Path, format: InputFormat) -> Result<(), String> {
    let has_filter = match format {
        InputFormat::Vcf | InputFormat::Bcf => true,
        // A fileset that cannot be found gets its own error later.
        InputFormat::Plink => resolve_filesets(genotypes).map_or(true, |tables| gnomon::files::is_pgen_path(&tables[0])),
        InputFormat::Dtc => false,
    };
    if has_filter { Ok(()) } else { Err(gnomon::filters::no_filter(genotypes)) }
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

    /// Genome build of the genotypes: 37 or 38. Required for PLINK 2 (.pgen) input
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

    /// Genome build of the panel and the list: 37 or 38. Required for a PLINK 2 (.pgen) panel
    #[arg(long, value_parser = GenomeBuild::parse)]
    pub build: Option<GenomeBuild>,

    /// Adapt a PGS Catalog file without its rows for an interaction, a haplotype or a diplotype
    /// instead of refusing it
    #[arg(long)]
    pub leave_out_joint_rows: bool,
}

/// Runs `gnomon adapt`, and returns the path of the directory with the scores.
pub fn run_adapt(args: &AdaptArgs) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    gnomon::files::forget_remote_text();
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
    let mut beside = None;
    let panel: Box<dyn CallSource> = match require_input_format(path)? {
        InputFormat::Plink => {
            let tables = resolve_filesets(path)?;
            if gnomon::files::is_pgen_path(&tables[0]) {
                if args.build.is_none() {
                    return Err(gnomon::files::PGEN_NEEDS_BUILD.into());
                }
                beside = Some(prefixed_path(&fileset_prefix(&tables[0]), "psam"));
                Box::new(PgenCalls::open(&tables)?.hard_calls())
            } else {
                Box::new(BedCalls::open(&tables)?)
            }
        }
        InputFormat::Vcf | InputFormat::Bcf => Box::new(VariantCalls::open(path)?.hard_calls()),
        InputFormat::Dtc => return Err("--panel needs the genomes of many people, not a consumer (DTC) text file.".into()),
    };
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

/// Runs `gnomon score`, and returns the path of the `.sscore` it wrote.
pub fn run(args: ScoreArgs) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    gnomon::files::forget_remote_text();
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
    // Nothing behind the genotype path is not a format problem, so say that
    // before anything else runs.
    if !genotype_input_exists(&args.genotypes) {
        return Err(format!(
            "no such file or PLINK/PGEN fileset: {}",
            args.genotypes.display()
        )
        .into());
    }
    let input_format = require_input_format(&args.genotypes)?;

    args.inputs.refuse_unused(&args.genotypes, input_format)?;
    let variant_file = matches!(input_format, InputFormat::Vcf | InputFormat::Bcf);
    if variant_file && args.inputs.panel.is_some() {
        eprintln!(
            "> --panel supplied; using PLINK conversion path so panel harmonization is applied."
        );
    }

    // A PLINK input names the results after its first fileset, and any other after its file.
    let filesets = match input_format {
        InputFormat::Plink => Some(resolve_filesets(&args.genotypes)?),
        InputFormat::Vcf | InputFormat::Bcf | InputFormat::Dtc => None,
    };
    // Said before a score is downloaded.
    let pgen = filesets.as_ref().is_some_and(|tables| gnomon::files::is_pgen_path(&tables[0]));
    if args.build.is_none() && pgen {
        return Err(gnomon::files::PGEN_NEEDS_BUILD.into());
    }
    let failed_missing = args.inputs.set_failed_calls_missing;
    let named_after = match &filesets {
        Some(filesets) => fileset_prefix(&filesets[0]),
        None => without_format_extension(&args.genotypes),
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
    let mut source = match &filesets {
        Some(filesets) => open_filesets(filesets, failed_missing)?,
        None if variant_file && args.inputs.panel.is_none() => open_variants(&args)?,
        None => {
            // To GRCh38 where the user names no build.
            let source = "the input was converted to it; --build GRCh37 keeps the positions of a GRCh37 input";
            genome_build = genome_build.or(Some((GenomeBuild::Grch38, source)));
            open_filesets(&resolve_filesets(&convert(&args)?)?, false)?
        }
    };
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
    scored.coverage.report(&output_path.with_extension("matched.tsv"), scored.scores.iter())?;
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

/// Whether anything exists at a genotype path: a file or directory, a PLINK or
/// PGEN fileset with this prefix, or a remote location, which only its reader
/// can check.
fn genotype_input_exists(path: &Path) -> bool {
    if is_remote_prefix(path) || path.exists() {
        return true;
    }
    ["bed", "pgen"].iter().any(|extension| prefixed_path(path, extension).exists())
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

/// Opens the genotype tables of one cohort, all `.bed` or all `.pgen`, these with the calls of records
/// that failed a filter `failed_missing`.
fn open_filesets(tables: &[PathBuf], failed_missing: bool) -> Result<Box<dyn CallSource>, PipelineError> {
    if !gnomon::files::is_pgen_path(&tables[0]) {
        return Ok(Box::new(BedCalls::open(tables)?));
    }
    Ok(Box::new(PgenCalls::open(tables)?.failed_calls_missing(failed_missing)))
}

/// The genotype tables, `.bed` or `.pgen`, of the PLINK filesets that `path` means, each checked
/// to have its other two files.
///
///   1) a member of a fileset      -> that fileset
///   2) a prefix                   -> its .bed fileset, or its .pgen one when it has no .bed
///   3) a directory                -> every .bed in it, or every .pgen when it has no .bed
///   4) gs://bucket/dir/ or .../*  -> every fileset under it
fn resolve_filesets(path: &Path) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
    // --- GCS handling first ---
    if let Some(s) = path.to_str()
        && s.starts_with("gs://")
        && (s.ends_with('/') || s.ends_with("/*"))
    {
        return list_gcs_filesets(s);
    }

    if !path.is_dir() {
        let table = genotype_table(path)?;
        // The members of a remote fileset are checked when they are opened, with the server's
        // own error.
        if !is_remote_prefix(path) {
            let prefix = fileset_prefix(&table);
            let members = if gnomon::files::is_pgen_path(&table) { ["pgen", "pvar", "psam"] } else { ["bed", "bim", "fam"] };
            if let Some(missing) = members.iter().map(|ext| prefixed_path(&prefix, ext)).find(|member| !member.is_file()) {
                return Err(format!(
                    "'{}' does not name a complete PLINK fileset (.bed/.bim/.fam or .pgen/.pvar/.psam): there is no '{}'.",
                    path.display(),
                    missing.display()
                )
                .into());
            }
        }
        return Ok(vec![table]);
    }

    // A directory may hold either flavour of fileset (e.g. one .pgen per
    // chromosome, which is how All of Us ships its callsets). `.bed` wins when
    // both are present so existing layouts keep their current behaviour.
    let mut bed_files: Vec<PathBuf> = collect_fileset_members(path, "bed")?;
    let genotype_ext = if bed_files.is_empty() {
        bed_files = collect_fileset_members(path, "pgen")?;
        "pgen"
    } else {
        "bed"
    };

    if bed_files.is_empty() {
        return Err(format!(
            "No .bed or .pgen files found in directory '{}'.",
            path.display()
        )
        .into());
    }

    bed_files.sort_by(|a, b| compare(&a.to_string_lossy(), &b.to_string_lossy()));

    let (meta_a, meta_b) = if genotype_ext == "pgen" {
        ("pvar", "psam")
    } else {
        ("bim", "fam")
    };
    for bed_path in &bed_files {
        let prefix = fileset_prefix(bed_path);
        if !prefixed_path(&prefix, meta_a).is_file() || !prefixed_path(&prefix, meta_b).is_file()
        {
            return Err(format!(
                "Incomplete fileset for prefix '{}'. Every .{genotype_ext} file in a directory must have corresponding .{meta_a} and .{meta_b} files.",
                prefix.display()
            )
            .into());
        }
    }
    Ok(bed_files)
}

/// The prefix that the members of a fileset share, from the path of one.
fn fileset_prefix(path: &Path) -> PathBuf {
    match path.to_str() {
        Some(s) => PathBuf::from(strip_fileset_extension(s)),
        None => path.to_path_buf(),
    }
}

/// Lists the genotype-table files of one flavour in a directory.
fn collect_fileset_members(
    dir: &Path,
    extension: &str,
) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
    Ok(fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path.extension().is_some_and(|end| end == extension))
        .collect())
}

fn split_gcs_uri_dir_and_leaf(raw: &str) -> Result<(String, String), Box<dyn Error + Send + Sync>> {
    let without = raw.trim_start_matches("gs://");
    let mut it = without.splitn(2, '/');
    let bucket = it.next().unwrap_or_default();
    let object = it.next().unwrap_or_default();
    if bucket.is_empty() {
        return Err(format!("Malformed GCS URI '{raw}': missing bucket").into());
    }
    Ok((bucket.to_string(), object.to_string()))
}

/// Every fileset under `uri`, which ends with a slash, or with a star after it.
fn list_gcs_filesets(uri: &str) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
    use google_cloud_auth::credentials::{Credentials, anonymous::Builder as AnonymousCredentials};
    use google_cloud_storage::client::StorageControl;

    let (bucket, scan_prefix) = split_gcs_uri_dir_and_leaf(uri.trim_end_matches('*'))?;

    let runtime = get_shared_runtime().map_err(|e| format!("{e}"))?;
    let user_project = gcs_billing_project_from_env();

    let make_control =
        |creds: Option<Credentials>| -> Result<StorageControl, Box<dyn Error + Send + Sync>> {
            let credentials = match creds {
                Some(existing) => existing,
                None => load_adc_credentials()
                    .map_err(|e| -> Box<dyn Error + Send + Sync> { format!("{e}").into() })?,
            };

            runtime.block_on(async move {
                StorageControl::builder()
                    .with_credentials(credentials)
                    .build()
                    .await
                    .map_err(|e| -> Box<dyn Error + Send + Sync> {
                        format!("Failed to create Cloud Storage control client: {e}").into()
                    })
            })
        };
    let try_list_objects = |control: &StorageControl,
                            prefix: &str,
                            mut page_token: Option<String>|
     -> Result<
        (Vec<google_cloud_storage::model::Object>, Option<String>),
        Box<dyn Error + Send + Sync>,
    > {
        let mut req = control
            .list_objects()
            .set_parent(format!("projects/_/buckets/{bucket}"))
            .set_prefix(prefix.to_string());
        if let Some(tok) = page_token.take() {
            req = req.set_page_token(tok);
        }
        let resp = runtime
            .block_on(req.send())
            .map_err(|e| {
                let msg = e.to_string();
                if user_project.is_none() && msg.to_lowercase().contains("requester pays") {
                    format!("This is a Requester Pays bucket. Set GOOGLE_PROJECT (or `gcloud config set project ...`) and re-run. Original error while listing gs://{bucket}/{prefix}: {msg}")
                } else {
                    format!("Error listing gs://{bucket}/{prefix}: {msg}")
                }
            })?;
        let next = (!resp.next_page_token.is_empty()).then(|| resp.next_page_token.clone());
        Ok((resp.objects, next))
    };

    let control = match make_control(None) {
        Ok(control) => control,
        Err(e) => {
            let e_msg = e.to_string();
            // Do NOT downgrade to anonymous credentials when a billing project is
            // configured. Anonymous credentials carry no quota project, so they cannot
            // satisfy a Requester Pays bucket under any circumstances -- the retry can
            // only fail, and it fails LATER, during a list or a metadata fetch, where the
            // error names the object and says nothing about credentials having been
            // silently swapped. That turns a clear authentication failure into an
            // apparent genotype problem. The fallback is still the right behaviour for a
            // public bucket, which is exactly the case where no project is set.
            if user_project.is_some() {
                return Err(Box::<dyn Error + Send + Sync>::from(format!(
                    "Unable to initialize Cloud Storage clients with ADC credentials, and \
                     a billing project is set (GOOGLE_PROJECT), so retrying anonymously \
                     cannot succeed against a Requester Pays bucket: {e_msg}"
                )));
            }
            let anonymous_creds = AnonymousCredentials::new().build();
            match make_control(Some(anonymous_creds)) {
                Ok(control) => control,
                Err(e2) => {
                    return Err(Box::<dyn Error + Send + Sync>::from(format!(
                        "Unable to initialize Cloud Storage clients: {e_msg} / {e2}"
                    )));
                }
            }
        }
    };

    let mut page_token: Option<String> = None;
    let mut objects: Vec<google_cloud_storage::model::Object> = Vec::new();
    loop {
        let (mut items, next) = try_list_objects(&control, &scan_prefix, page_token)?;
        objects.append(&mut items);
        if next.is_none() {
            break;
        }
        page_token = next;
    }

    if objects.is_empty() {
        return Err(format!("No objects found under gs://{bucket}/{scan_prefix}").into());
    }

    use std::collections::{HashMap, HashSet};
    let mut by_prefix: HashMap<String, HashSet<String>> = HashMap::new();
    for obj in objects.into_iter().filter(|o| !o.name.ends_with('/')) {
        let name = obj.name;
        if !name.starts_with(&scan_prefix) {
            continue;
        }
        if let Some((base, ext)) = name.rsplit_once('.') {
            if ["bed", "bim", "fam", "pgen", "pvar", "psam"].contains(&ext) {
                by_prefix
                    .entry(base.to_string())
                    .or_default()
                    .insert(ext.to_string());
            }
        }
    }

    let mut complete: Vec<(String, &str)> = by_prefix
        .into_iter()
        .filter_map(|(base, exts)| {
            let has = |t: [&str; 3]| t.iter().all(|e| exts.contains(*e));
            let table = if has(["bed", "bim", "fam"]) { "bed" } else { "pgen" };
            (table == "bed" || has(["pgen", "pvar", "psam"])).then_some((base, table))
        })
        .collect();

    if complete.is_empty() {
        return Err(format!(
            "No complete PLINK filesets (.bed/.bim/.fam or .pgen/.pvar/.psam) under gs://{bucket}/{scan_prefix}"
        )
        .into());
    }

    complete.sort_by(|(a, _), (b, _)| compare(a, b));

    Ok(complete
        .into_iter()
        .map(|(base, table)| PathBuf::from(format!("gs://{bucket}/{base}.{table}")))
        .collect())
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
            ("/data/.vcf", "/data/.vcf_w.sscore"),
            ("/data/arrays.chr22", "/data/arrays.chr22_w.sscore"),
        ] {
            let named_after = super::without_format_extension(genotypes.as_ref());
            let path = super::default_output_path(&named_after, "w");
            assert_eq!(path.to_str(), Some(expected));
        }
    }
}
