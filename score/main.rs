//! `gnomon score`: from its arguments to its files.

use clap::{Args, ValueEnum};
use gnomon::adapt_plink2::GenomeBuild;
use gnomon::calls::{BedCalls, CallSource, PgenCalls, VariantCalls};
use gnomon::output::prefixed_path;
use gnomon::pipeline_error::PipelineError;
use gnomon::score::download;
use gnomon::score::genotype_convert;
use gnomon::score::genotype_convert::{ConvertOptions, InputFormat, detect_input_format};
use gnomon::files::{gcs_billing_project_from_env, get_shared_runtime, load_adc_credentials};
use gnomon::score::blocks::BlockPartition;
use gnomon::score::filesets::{genotype_table, named_table, strip_fileset_extension};
use gnomon::score::run::{self, Options};
use gnomon::score::types::{GenomicRegion, ScoreFiles};
use natord::compare;
use std::collections::HashMap;
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ========================================================================================
//                              Command-line interface definition
// ========================================================================================

/// Pre-computed sex from an upstream pipeline step. When supplied on the
/// command line via `--inferred-sex`, `gnomon score` skips its own full-VCF
/// sex-inference scan during the VCF→PLINK conversion (a ~4min pass on a
/// whole-genome imputed VCF) and writes the supplied value into the FAM file
/// directly. Intended for callers that
/// already ran sex inference on a smaller upstream VCF and would otherwise
/// pay the cost twice.
#[derive(Copy, Clone, Debug, ValueEnum)]
#[clap(rename_all = "lower")]
pub enum InferredSexArg {
    Male,
    Female,
    Unknown,
}

#[derive(Args, Debug, Default)]
pub struct ScoreArgs {
    /// Path to a single score file or a directory containing multiple score files.
    #[arg(value_name = "SCORE_PATH")]
    pub score: PathBuf,

    /// Path to a file containing a list of individual IDs (IIDs) to include.
    #[arg(long)]
    pub keep: Option<PathBuf>,

    /// Path to genotype data (PLINK .bed/.bim/.fam prefix, VCF, BCF, or DTC text file)
    #[arg(value_name = "GENOTYPE_PATH")]
    pub input_path: PathBuf,

    /// Output prefix (for example, results/eur writes results/eur.sscore).
    /// Downloaded score files and converted genotypes stay under the prefix's directory.
    /// Defaults to <GENOTYPE>_<SCORE>.sscore beside the genotype data.
    #[arg(long, value_name = "PREFIX")]
    pub out: Option<PathBuf>,

    /// Reference genome FASTA, for DTC and --panel inputs (auto-downloaded if not provided) and for
    /// the positions inside a gVCF's reference blocks (not scored without it)
    #[arg(long)]
    pub reference: Option<PathBuf>,

    /// Genome build (37 or 38); required for PLINK 2 PGEN input
    #[arg(long)]
    pub build: Option<String>,

    /// Reference panel VCF whose alleles the converted SNV calls are placed on; a
    /// call that fits none of its site's panel alleles is left missing
    #[arg(long)]
    pub panel: Option<PathBuf>,

    /// Pre-computed sample sex (`male`, `female`, or `unknown`). When set,
    /// skips the VCF→PLINK step's internal full-VCF sex-inference scan and
    /// writes the supplied value into the FAM file directly. Use this to
    /// avoid a redundant ~4min whole-VCF sex scan when sex has already
    /// been inferred upstream (e.g. on a smaller pre-imputed VCF).
    #[arg(long, value_enum, value_name = "SEX")]
    pub inferred_sex: Option<InferredSexArg>,

    /// Leave the calls of VCF, BCF and .pvar records missing whose FILTER is neither PASS nor missing.
    /// Without this they count, and the run says how many there were
    #[arg(long)]
    pub set_failed_calls_missing: bool,

    /// Emit raw sums and exact counts for aggregation across scored regions.
    #[arg(long)]
    pub emit_components: bool,

    /// Also emit per-block partial scores: `chrom` splits every score by
    /// chromosome; a BED file (0-based, half-open, non-overlapping rows) names
    /// the blocks. Columns `<SCORE>_b<ID>_AVG` and `_MISSING_PCT` join the
    /// unsplit ones, and `<OUTPUT>.blocks.tsv` maps block ids to intervals.
    #[arg(long, value_name = "chrom|BED")]
    pub blocks: Option<String>,

    /// The most blocks --blocks may name; required above 500.
    #[arg(long, value_name = "N", requires = "blocks")]
    pub blocks_max: Option<usize>,

    /// Write each weight of a score row that adds no variant to its score to PATH, one line a
    /// weight, with why (no variant at the position, no allele pair there, several alleles, outside
    /// the score's region, an N other allele, or a variant another row of the score names) and the
    /// alleles the genotypes hold there. A score's rows are its variant count and its lines, and
    /// every genotype format gives the same file where it declares, or its alleles read as, the same
    /// REF.
    #[arg(long, value_name = "PATH")]
    pub unmatched_report: Option<PathBuf>,

    /// Score a PGS Catalog file without its rows for an interaction, a haplotype or a diplotype
    /// instead of refusing it. The output then says how many rows and how much weight are missing.
    #[arg(long)]
    pub leave_out_joint_rows: bool,
}

// ========================================================================================
//                              The main orchestration logic
// ========================================================================================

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

/// Runs `gnomon score`.
pub fn run_gnomon(args: ScoreArgs) -> Result<(), Box<dyn Error + Send + Sync>> {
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
    if let Some(prefix) = args.out.as_deref() {
        gnomon::output::validate_out_prefix(prefix)?;
    }
    if let Some(report) = args.unmatched_report.as_deref() {
        ensure_output_absent(report)?;
    }
    let stated_build = args.build.as_deref().map(GenomeBuild::parse).transpose()?;
    let mut genome_build = stated_build.map(|build| (build, "--build"));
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
    if !genotype_input_exists(&args.input_path) {
        return Err(format!(
            "no such file or PLINK/PGEN fileset: {}",
            args.input_path.display()
        )
        .into());
    }
    let input_format = detect_input_format(&args.input_path).ok_or_else(|| {
        format!(
            "Could not determine input format for '{}'. Expected PLINK (.bed/.bim/.fam), VCF (.vcf, .vcf.gz), BCF (.bcf), or DTC text (.txt).",
            args.input_path.display()
        )
    })?;

    let variant_file = matches!(input_format, InputFormat::Vcf | InputFormat::Bcf);
    let no_filter = || format!("--set-failed-calls-missing needs a VCF, BCF or .pgen: '{}' has no FILTER.", args.input_path.display());
    if args.set_failed_calls_missing && input_format == InputFormat::Dtc {
        return Err(no_filter().into());
    }
    if variant_file && args.panel.is_some() {
        eprintln!(
            "> --panel supplied; using PLINK conversion path so panel harmonization is applied."
        );
    }

    let filesets = if variant_file && args.panel.is_none() {
        None
    } else {
        let filesets = resolve_filesets(&convert_if_needed(&args, &out_suffix)?)?;
        if genotype_convert::default_output_prefix(&args.input_path).is_some() {
            // To GRCh38 where the user names no build.
            let source = "the input was converted to it; --build GRCh37 keeps the positions of a GRCh37 input";
            genome_build = genome_build.or(Some((GenomeBuild::Grch38, source)));
        }
        // Said before a score is downloaded.
        let pgen = gnomon::files::is_pgen_path(&filesets[0]);
        if genome_build.is_none() && pgen {
            return Err(gnomon::files::PGEN_NEEDS_BUILD.into());
        }
        if args.set_failed_calls_missing && !variant_file && !pgen {
            return Err(no_filter().into());
        }
        Some(filesets)
    };
    let naming_prefix = match &filesets {
        None => without_variant_extension(&args.input_path),
        // A converted input's default results and downloads keep their place in its cache
        // directory, outside the generation directories that later conversions replace.
        Some(filesets) => genotype_convert::default_output_prefix(&args.input_path)
            .unwrap_or_else(|| fileset_prefix(&filesets[0])),
    };
    let output_path = match args.out.as_deref() {
        Some(prefix) => prefixed_path(prefix, "sscore"),
        None => default_output_path(&naming_prefix, &out_suffix),
    };
    ensure_output_absent(&output_path)?;
    let sidecar_path = blocks
        .as_ref()
        .map(|_| blocks_sidecar_path(&output_path));
    if let Some(sidecar) = sidecar_path.as_deref() {
        ensure_output_absent(sidecar)?;
    }

    let mut source = match &filesets {
        None => open_variants(&args)?,
        Some(filesets) => open_filesets(filesets, args.set_failed_calls_missing)?,
    };
    let (resolved_score_files, score_regions_map) = resolve_score_files(
        &args.score,
        &score_arg_str,
        args.out.as_deref().unwrap_or(&naming_prefix),
    )?;

    if resolved_score_files.is_empty() {
        return Err("No score files were found or resolved.".into());
    }

    let score_regions_ref = if score_regions_map.is_empty() {
        None
    } else {
        Some(&score_regions_map)
    };

    eprintln!("> Scoring {} with {} score file(s)...", args.input_path.display(), resolved_score_files.len());
    let started = Instant::now();
    let scored = run::score(
        &mut *source,
        &ScoreFiles {
            paths: &resolved_score_files,
            regions: score_regions_ref,
            genome_build,
            leave_out_joint_rows: args.leave_out_joint_rows,
        },
        &Options {
            keep: args.keep.as_deref(),
            blocks: blocks.as_ref(),
            blocks_max: args.blocks_max,
            unmatched_report: args.unmatched_report.as_deref(),
            ..Options::default()
        },
    )?;
    eprintln!("> Scored {} people in {:.2?}.", scored.people.len(), started.elapsed());
    scored.failed_filters.report("scored", args.set_failed_calls_missing);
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
    Ok(())
}

/// Opens the VCF or BCF, or the directory of them, that `args` name.
fn open_variants(args: &ScoreArgs) -> Result<Box<dyn CallSource>, PipelineError> {
    let mut source = VariantCalls::open(&args.input_path)?;
    if let Some(genome) = args.reference.as_deref() {
        source = source.with_reference(genome)?;
    }
    Ok(Box::new(if args.set_failed_calls_missing { source.failed_calls_missing() } else { source }))
}

/// The PLINK filesets that `args` name, or those that their DTC file, or their VCF or BCF for
/// `--panel`, is converted to.
fn convert_if_needed(args: &ScoreArgs, out_suffix: &str) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let sex = args.inferred_sex.map(|sex| match sex {
        InferredSexArg::Male => genotype_convert::ConvertSex::Male,
        InferredSexArg::Female => genotype_convert::ConvertSex::Female,
        InferredSexArg::Unknown => genotype_convert::ConvertSex::Unknown,
    });
    // A converted input without --out keeps its conversion and its results in a
    // cache directory beside the input, so refuse before converting when that
    // location is not writable.
    if args.out.is_none()
        && let Some(naming_prefix) = genotype_convert::default_output_prefix(&args.input_path)
    {
        gnomon::output::ensure_output_writable(&default_output_path(&naming_prefix, out_suffix))?;
    }
    // Under --out the conversion goes under PREFIX's directory, beside downloaded score files, so
    // nothing is written beside the genotypes.
    let conversion_dir =
        args.out.as_deref().map(|prefix| prefix.with_file_name("gnomon_score_cache"));
    genotype_convert::ensure_plink_format(
        &args.input_path,
        &ConvertOptions {
            reference: args.reference.as_deref(),
            build: args.build.as_deref(),
            panel: args.panel.as_deref(),
            sex,
            set_failed_calls_missing: args.set_failed_calls_missing,
            cache_root: conversion_dir.as_deref(),
        },
    )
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

/// The directory for what is written beside `path`: the working directory when `path` is remote.
fn directory_beside(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() && !is_remote_prefix(path) => parent,
        _ => Path::new("."),
    }
}

/// Where the results land without `--out`: `<prefix>_<suffix>.sscore`.
fn default_output_path(prefix: &Path, suffix: &str) -> PathBuf {
    let mut name = prefix.file_name().unwrap_or(OsStr::new("gnomon_results")).to_os_string();
    name.push("_");
    name.push(suffix);
    prefixed_path(&directory_beside(prefix).join(name), "sscore")
}

/// The path of a VCF or BCF without its extension.
fn without_variant_extension(path: &Path) -> PathBuf {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return path.to_path_buf();
    };
    let lower = name.to_ascii_lowercase();
    let stem = [".vcf.bgz", ".vcf.gz", ".bcf.bgz", ".bcf.gz", ".vcf", ".bcf"]
        .iter()
        .find_map(|extension| lower.strip_suffix(extension))
        .filter(|stem| !stem.is_empty());
    path.with_file_name(&name[..stem.map_or(name.len(), str::len)])
}

fn resolve_score_files(
    score_arg: &Path,
    score_arg_str: &str,
    cache_anchor: &Path,
) -> Result<(Vec<PathBuf>, HashMap<String, GenomicRegion>), Box<dyn Error + Send + Sync>> {
    if !score_arg.exists() && score_arg_str.contains("PGS") {
        let scores_cache_dir = directory_beside(cache_anchor).join("gnomon_score_cache");
        let resolved = download::resolve_and_download_scores(score_arg_str, &scores_cache_dir)?;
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
    let source = PgenCalls::open(tables)?;
    Ok(Box::new(if failed_missing { source.failed_calls_missing() } else { source }))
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
    if let Some(s) = path.to_str() {
        if is_gcs_uri_str(s) {
            return resolve_gcs_filesets(s);
        }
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

fn is_gcs_uri_str(s: &str) -> bool {
    s.starts_with("gs://")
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

/// Robust GCS resolver that supports: exact triad prefix, *.bed in a "directory",
/// trailing slash, and star suffix.
fn resolve_gcs_filesets(uri: &str) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
    use google_cloud_auth::credentials::{Credentials, anonymous::Builder as AnonymousCredentials};
    use google_cloud_storage::client::StorageControl;

    let wants_dir_scan = uri.ends_with("/*") || uri.ends_with('/');
    let normalized = if uri.ends_with("/*") {
        &uri[..uri.len() - 1]
    } else {
        uri
    };

    let (bucket, object) = split_gcs_uri_dir_and_leaf(normalized)?;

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

    let try_head = |control: &StorageControl,
                    object_name: &str|
     -> Result<
        google_cloud_storage::model::Object,
        Box<dyn Error + Send + Sync>,
    > {
        let req = control
            .get_object()
            .set_bucket(format!("projects/_/buckets/{bucket}"))
            .set_object(object_name.to_string());
        runtime
            .block_on(req.send())
            .map_err(|e| {
                let msg = e.to_string();
                if user_project.is_none() && msg.to_lowercase().contains("requester pays") {
                    format!("This is a Requester Pays bucket. Set GOOGLE_PROJECT (or `gcloud config set project ...`) and re-run. Original error while fetching metadata for gs://{bucket}/{object_name}: {msg}").into()
                } else {
                    format!("Failed to fetch metadata for gs://{bucket}/{object_name}: {msg}").into()
                }
            })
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

    if !wants_dir_scan && !object.ends_with('/') {
        let triad_prefix = strip_fileset_extension(&object);
        let named = named_table(&object);

        // Probe PLINK 1.9 first, then PLINK 2, or only the one a member names. A HEAD per
        // member is cheap and avoids a bucket listing, which requester-pays buckets charge for.
        let mut last_err = None;
        for triple in [["bed", "bim", "fam"], ["pgen", "pvar", "psam"]] {
            if named.is_some_and(|table| table != triple[0]) {
                continue;
            }
            let mut ok = true;
            for ext in triple {
                let name = format!("{triad_prefix}.{ext}");
                if let Err(e) = try_head(&control, &name) {
                    last_err = Some(e);
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok(vec![PathBuf::from(format!("gs://{bucket}/{triad_prefix}.{}", triple[0]))]);
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            format!(
                "gs://{bucket}/{triad_prefix} is not a complete PLINK fileset \
                 (.bed/.bim/.fam or .pgen/.pvar/.psam)"
            )
            .into()
        }));
    }

    let scan_prefix = if object.is_empty() || object.ends_with('/') {
        object.clone()
    } else {
        format!("{object}/")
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
    fn default_results_land_beside_the_genotypes_or_in_the_working_directory() {
        for (genotypes, results) in [
            ("data/cohort.VCF.gz", "data/cohort_S.sscore"),
            ("cohort.chr22.bcf", "./cohort.chr22_S.sscore"),
            ("gs://bucket/data/cohort.vcf.bgz", "./cohort_S.sscore"),
            ("data/.vcf", "data/.vcf_S.sscore"),
            ("data/cohort.chr22", "data/cohort.chr22_S.sscore"),
        ] {
            let path = default_output_path(&without_variant_extension(Path::new(genotypes)), "S");
            assert_eq!(path, Path::new(results));
        }
    }
}
