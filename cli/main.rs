#![deny(unused_variables)]
#![deny(dead_code)]
#![deny(unused_imports)]
#![deny(clippy::no_effect_underscore_binding)]

use clap::ValueEnum;
use clap::{Args, Parser};
use clap::{CommandFactory, Subcommand};
use gnomon::adapt_plink2::GenomeBuild;
use gnomon::calibrate::data::{detect_link_function, load_prediction_data, load_training_data};
use gnomon::calibrate::estimate::{train_model, train_survival_model};
use gnomon::calibrate::model::{PcSmoothConfig, SmoothConfig};
use gnomon::calibrate::model::SurvivalModelConfig;
use gnomon::calibrate::model::SurvivalTimeWiggleConfig;
use gnomon::calibrate::model::{LatentLaw, ModelConfig, ModelFamily, TrainedModel};
use gnomon::calibrate::output::{write_predictions, write_survival_predictions};
use gnomon::calibrate::survival_data::{
    has_survival_columns, load_survival_prediction_data, load_survival_training_data,
};
use gnomon::map::{LdWindow, ProjectRequest};
use gnomon::map::main as map_cli;
use gnomon::terms::{infer_sex_to_tsv, infer_sex_to_tsv_at};
use infer_sex::GenomeBuild as SexGenomeBuild;
use ndarray::ArrayView1;
use std::env;
use std::num::NonZeroUsize;
use std::path::PathBuf;
#[cfg(not(unix))]
use std::process;

use gnomon::score_main;

#[path = "all.rs"]
mod all_cmd;

#[derive(Args)]
struct ScoreArgs {
    /// Path to a single score file or a directory containing multiple score files.
    #[arg(value_name = "SCORE_PATH")]
    score: PathBuf,

    /// Path to a file containing a list of individual IDs (IIDs) to include.
    #[arg(long)]
    keep: Option<PathBuf>,

    /// Path to genotype data (PLINK .bed/.bim/.fam prefix, VCF, BCF, or DTC text file)
    #[arg(value_name = "GENOTYPE_PATH")]
    input_path: PathBuf,

    /// Output prefix (for example, results/eur writes results/eur.sscore).
    /// Score-file caches stay under the prefix's directory.
    /// Defaults to <GENOTYPE>_<SCORE>.sscore beside the genotype data.
    #[arg(long, value_name = "PREFIX")]
    out: Option<PathBuf>,

    /// Reference genome FASTA, for DTC and --panel inputs (auto-downloaded if not provided) and for
    /// the positions inside a gVCF's reference blocks (not scored without it)
    #[arg(long)]
    reference: Option<PathBuf>,

    /// Genome build (37 or 38); required for PLINK 2 PGEN input
    #[arg(long)]
    build: Option<String>,

    /// Reference panel VCF whose alleles the converted SNV calls are placed on; a
    /// call that fits none of its site's panel alleles is left missing
    #[arg(long)]
    panel: Option<PathBuf>,

    /// Pre-computed sample sex (`male`, `female`, or `unknown`). When set,
    /// skips the VCF→PLINK step's internal full-VCF sex-inference scan and
    /// writes the supplied value into the FAM file directly. Use this to
    /// avoid a redundant ~4min whole-VCF sex scan when sex has already
    /// been inferred upstream (e.g. on a smaller pre-imputed VCF).
    #[arg(long, value_enum, value_name = "SEX")]
    inferred_sex: Option<score_main::InferredSexArg>,

    /// Emit raw sums and exact counts for aggregation across scored regions.
    #[arg(long)]
    emit_components: bool,

    /// Also emit per-block partial scores: `chrom` splits every score by
    /// chromosome; a BED file (0-based, half-open, non-overlapping rows) names
    /// the blocks. Columns `<SCORE>_b<ID>_AVG` and `_MISSING_PCT` join the
    /// unsplit ones, and `<OUTPUT>.blocks.tsv` maps block ids to intervals.
    #[arg(long, value_name = "chrom|BED")]
    blocks: Option<String>,

    /// The most blocks --blocks may name; required above 500.
    #[arg(long, value_name = "N", requires = "blocks")]
    blocks_max: Option<usize>,

    /// Write each weight of a score row that adds no variant to its score to PATH, one line a
    /// weight, with why (no variant at the position, no allele pair there, several alleles, outside
    /// the score's region, an N other allele, or a variant another row of the score names) and the
    /// alleles the genotypes hold there. A score's rows are its variant count and its lines, and
    /// every genotype format gives the same file where it declares, or its alleles read as, the same
    /// REF.
    #[arg(long, value_name = "PATH")]
    unmatched_report: Option<PathBuf>,
}

#[derive(Args)]
struct FitArgs {
    /// Path to a PLINK 1 .bed fileset, a PLINK 2 .pgen fileset, a VCF/BCF file, or a
    /// directory of VCF/BCF parts (.vcf, .vcf.gz, .vcf.bgz, .bcf)
    #[arg(value_name = "GENOTYPE_PATH")]
    genotype_path: PathBuf,

    /// Genome build for PLINK 2 PGEN input (37 or 38)
    #[arg(long)]
    build: Option<String>,

    /// Output prefix for every fit artifact (for example, results/eur).
    /// Defaults to the genotype path's stem for interactive convenience.
    #[arg(long, value_name = "PREFIX")]
    out: Option<PathBuf>,

    /// Optional variant list limiting SNVs used for PCA fitting
    #[arg(long, value_name = "PATH")]
    list: Option<PathBuf>,

    /// Path to a file containing a list of individual IDs (IIDs) to include.
    /// The PCA is then fitted on that subset alone — allele frequencies, the
    /// MAF screen and LD weights all come from the retained samples.
    #[arg(long, value_name = "PATH")]
    keep: Option<PathBuf>,

    /// Cap the number of variants the fit reads, as an evenly spaced subsample.
    /// Every fit stage scales linearly in the variant count, and the leading
    /// axes are estimated well before the last marker is read. Applies after
    /// --list, and needs an indexed source (PLINK/PGEN). With --ld on such a
    /// source it defaults to 100000.
    #[arg(long, value_name = "N")]
    markers: Option<usize>,

    /// Number of principal components to retain when fitting the HWE PCA model
    #[arg(long, value_name = "N")]
    components: usize,

    /// Number of worker threads used by the fit
    #[arg(long, value_name = "N")]
    threads: Option<NonZeroUsize>,

    /// Emit the best available model when the eigensolver reaches its pass
    /// limit. The model and summary remain explicitly marked unconverged.
    #[arg(long)]
    allow_unconverged: bool,

    /// Ceiling on eigensolver genome passes before the fit stops and reports
    /// its convergence. Defaults to 32; a fit still short at that point is
    /// better diagnosed (cluster at the requested boundary, too few markers)
    /// than scanned further.
    #[arg(long, alias = "max_passes", value_name = "N")]
    max_passes: Option<NonZeroUsize>,

    /// Minimum observed minor allele frequency retained for PCA fitting
    #[arg(long = "maf", value_name = "MAF")]
    maf: Option<f64>,

    /// Maximum observed missing-call fraction retained for PCA fitting, using
    /// the same threshold convention as PLINK --geno
    #[arg(long = "geno", value_name = "RATE")]
    geno: Option<f64>,

    /// Maximum observed missing-call fraction retained for PCA fitting, using
    /// the same threshold convention and ordering as PLINK --mind
    #[arg(long = "mind", value_name = "RATE")]
    mind: Option<f64>,

    /// Enable LD normalization when fitting the PCA model. Uses a 500 kbp window
    /// unless --sites_window or --bp_window is given, and on a PLINK/PGEN source
    /// without --markers keeps at most 100000 evenly spaced markers. A streamed
    /// VCF/BCF keeps every variant it streams, or every --list variant it matches.
    #[arg(long)]
    ld: bool,

    /// LD window expressed as the number of sites (must be odd)
    #[arg(
        long = "sites_window",
        value_name = "SITES",
        requires = "ld",
        conflicts_with = "bp_window"
    )]
    sites_window: Option<usize>,

    /// LD window expressed as the total span in base pairs
    #[arg(
        long = "bp_window",
        value_name = "BP",
        requires = "ld",
        conflicts_with = "sites_window"
    )]
    bp_window: Option<u64>,
}

#[derive(Args)]
struct ProjectArgs {
    /// Path to a PLINK 1 .bed fileset, a PLINK 2 .pgen fileset, a VCF/BCF file, or a
    /// directory of VCF/BCF parts (.vcf, .vcf.gz, .vcf.bgz, .bcf)
    #[arg(value_name = "GENOTYPE_PATH")]
    genotype_path: PathBuf,

    /// Genome build for PLINK 2 PGEN input (37 or 38)
    #[arg(long)]
    build: Option<String>,

    /// Use a built-in pre-trained model (downloads from GitHub if needed), or the fitted
    /// model at a path ending in .json, instead of the hwe.json beside the genotypes
    #[arg(long, value_name = "MODEL_NAME|PATH")]
    model: Option<String>,

    /// Take everyone to have two copies of the reference allele at the model variants
    /// that the genotypes do not list, as for a VCF of variant sites only
    #[arg(long)]
    absent_is_reference: bool,

    /// Write a JSON manifest describing the exact projection outputs that were created
    #[arg(long, value_name = "PATH")]
    output_manifest: Option<PathBuf>,
}

#[derive(Args)]
struct ModelKeysArgs {
    /// Name of the built-in projection model to introspect (downloads if needed)
    #[arg(value_name = "MODEL_NAME")]
    model: String,
}

#[derive(Args)]
struct CorrectabilityArgs {
    /// JSON design containing cohort size, subgroup size, marker classes, and optional PGS risk inputs
    #[arg(value_name = "DESIGN_JSON")]
    design: PathBuf,
}

#[derive(Args)]
struct TermsArgs {
    /// Path to genotype dataset (PLINK .bed/.bim/.fam prefix or VCF/BCF file)
    #[arg(value_name = "GENOTYPE_PATH")]
    genotype_path: PathBuf,

    /// Genome build for PLINK 2 PGEN input (37 or 38)
    #[arg(long)]
    build: Option<String>,

    /// Run sex inference on the provided genotype dataset
    #[arg(long)]
    sex: bool,

    /// Output prefix (for example, results/eur writes results/eur.sex.tsv).
    /// Defaults to <GENOTYPE>.sex.tsv beside the genotype data.
    #[arg(long, value_name = "PREFIX")]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct AllArgs {
    /// Path to a single score file or a directory containing multiple score files.
    #[arg(value_name = "SCORE_PATH")]
    score: PathBuf,

    /// Path to genotype data (PLINK .bed/.bim/.fam prefix, VCF, BCF, or DTC text file)
    /// for score, project and terms.
    #[arg(value_name = "GENOTYPE_PATH")]
    input_path: PathBuf,

    /// HWE-PCA model used for projection: a built-in name (e.g. hwe_1kg_hgdp_gsa_v3) or
    /// the path of a .json model.
    /// Defaults to the <GENOTYPE>.hwe.json beside the genotype data, as in gnomon project.
    #[arg(long, value_name = "MODEL_NAME")]
    model: Option<String>,

    /// Path to a file containing a list of individual IDs (IIDs) to include.
    #[arg(long)]
    keep: Option<PathBuf>,

    /// Reference genome FASTA for DTC and --panel inputs (auto-downloaded if not provided).
    #[arg(long)]
    reference: Option<PathBuf>,

    /// Force genome build (37 or 38); auto-detected if not provided.
    #[arg(long)]
    build: Option<String>,

    /// Reference panel VCF whose alleles the converted SNV calls are placed on; a
    /// call that fits none of its site's panel alleles is left missing.
    #[arg(long)]
    panel: Option<PathBuf>,

    /// Take everyone to have two copies of the reference allele at the projection model's
    /// variants that the genotypes do not list, as for a VCF of variant sites only.
    #[arg(long)]
    absent_is_reference: bool,

    /// Write a JSON manifest describing the exact projection outputs that were created.
    #[arg(long, value_name = "PATH")]
    output_manifest: Option<PathBuf>,

    /// Output prefix shared by every phase (for example, results/eur writes
    /// results/eur.sscore, results/eur.projection_scores.bin and results/eur.sex.tsv).
    /// Defaults to each subcommand's own names beside the genotype data.
    #[arg(long, value_name = "PREFIX")]
    out: Option<PathBuf>,
}

#[derive(Clone, ValueEnum)]
enum ModelFamilyCli {
    Gam,
    Survival,
}

#[derive(Clone, ValueEnum)]
enum LatentLawCli {
    Empirical,
    StandardNormal,
}

impl From<LatentLawCli> for LatentLaw {
    fn from(law: LatentLawCli) -> Self {
        match law {
            LatentLawCli::Empirical => LatentLaw::Empirical,
            LatentLawCli::StandardNormal => LatentLaw::StandardNormal,
        }
    }
}

/// A removed iteration or tolerance flag refuses any value instead of being ignored.
fn removed_solver_bound_flag(_value: &str) -> Result<String, String> {
    Err("this flag was removed: gam derives every stop of the inner and outer solvers from its \
         own convergence certificates, and calibrate sets no iteration cap or tolerance"
        .to_string())
}

#[derive(Args)]
struct TrainArgs {
    #[arg(long, value_enum, default_value_t = ModelFamilyCli::Gam)]
    model_family: ModelFamilyCli,

    /// Path to training TSV file with phenotype,score,PC1,PC2,... columns
    training_data: String,

    /// Number of principal components to use from the data
    #[arg(long, value_name = "N")]
    num_pcs: usize,

    /// Number of centers of the Gaussian model's score smooth (at least 4)
    #[arg(long, default_value = "10")]
    pgs_centers: usize,

    /// Law of the score the marginal-slope index is anchored on: the empirical
    /// law of the training scores, or a declaration that the score is already
    /// standard normal given the context
    #[arg(long, value_enum, default_value_t = LatentLawCli::Empirical)]
    latent_law: LatentLawCli,

    /// Removed; any value is refused
    #[arg(long, hide = true, value_parser = removed_solver_bound_flag)]
    max_iterations: Option<String>,

    /// Removed; any value is refused
    #[arg(long, hide = true, value_parser = removed_solver_bound_flag)]
    convergence_tolerance: Option<String>,

    /// Removed; any value is refused
    #[arg(long, hide = true, value_parser = removed_solver_bound_flag)]
    reml_max_iterations: Option<String>,

    /// Removed; any value is refused
    #[arg(long, hide = true, value_parser = removed_solver_bound_flag)]
    reml_convergence_tolerance: Option<String>,

    /// Number of internal knots for the survival baseline spline (gam's default when omitted)
    #[arg(long)]
    survival_baseline_knots: Option<usize>,

    /// Degree for the survival baseline spline (gam's default when omitted)
    #[arg(long)]
    survival_baseline_degree: Option<usize>,

    /// Add a smooth transformation of the survival baseline time coordinate
    #[arg(long)]
    survival_time_wiggle: bool,

    /// Number of internal knots for the baseline time-wiggle spline (gam's default when omitted)
    #[arg(long)]
    survival_time_wiggle_knots: Option<usize>,

    /// Degree for the baseline time-wiggle spline (gam's default when omitted)
    #[arg(long)]
    survival_time_wiggle_degree: Option<usize>,

    /// Difference-penalty order for the baseline time-wiggle spline (gam's default when omitted)
    #[arg(long)]
    survival_time_wiggle_penalty_order: Option<usize>,

    /// Penalize the nullspace of the baseline time-wiggle spline too (gam's default when omitted)
    #[arg(long)]
    survival_time_wiggle_double_penalty: bool,
}

#[derive(Args)]
struct InferArgs {
    /// Path to test TSV file with sample_id,score,PC1,PC2,... columns (no phenotype needed). For a
    /// survival model the columns are sample_id, age_entry, age_exit, pgs, sex, PC1, PC2, ..., and
    /// absolute_risk is the risk over (age_entry, age_exit] when the competing event may come first;
    /// conditional_risk, net_risk_entry and net_risk_exit are risks were it unable to occur
    test_data: String,

    /// Path to the complete trained calibration model (.json)
    #[arg(long)]
    model: String,
}

#[derive(Parser)]
#[command(
    name = "gnomon",
    about = "High-performance polygenic score calculation and calibration toolkit",
    long_about = "A comprehensive toolkit for calculating polygenic scores from genotype data \
                 and training GAM models for score calibration."
)]
struct FullCli {
    #[command(subcommand)]
    command: Option<FullCommands>,
}

#[derive(Subcommand)]
enum FullCommands {
    /// Calculate raw polygenic scores
    Score(ScoreArgs),
    /// Fit an HWE PCA model
    Fit(FitArgs),
    /// Project samples using an existing HWE PCA model
    Project(ProjectArgs),
    /// Print a built-in projection model's variant keys as JSON (to stdout)
    ModelKeys(ModelKeysArgs),
    /// Quantify frequency-resolved population-structure correctability
    Correctability(CorrectabilityArgs),
    /// Infer sample metadata terms
    Terms(TermsArgs),
    /// Train GAM calibration model
    Train(TrainArgs),
    /// Apply calibration model to new data
    Infer(InferArgs),
    /// Run score, project and terms on one genotype input, concurrently when memory allows.
    All(AllArgs),
    /// Display version and build information
    Version,
}

#[derive(Parser)]
#[command(
    name = "gnomon-score",
    about = "Calculate raw polygenic scores from genotype data"
)]
struct ScoreCli {
    #[command(flatten)]
    args: ScoreArgs,
}

#[derive(Parser)]
#[command(name = "gnomon-map", about = "Fit or project HWE PCA models")]
struct MapCli {
    #[command(subcommand)]
    command: Option<MapCommands>,
}

#[derive(Subcommand)]
enum MapCommands {
    Fit(FitArgs),
    Project(ProjectArgs),
    /// Print a built-in projection model's variant keys as JSON (to stdout)
    ModelKeys(ModelKeysArgs),
    /// Quantify frequency-resolved population-structure correctability
    Correctability(CorrectabilityArgs),
}

#[derive(Parser)]
#[command(
    name = "gnomon-terms",
    about = "Infer sample metadata terms from genotype data"
)]
struct TermsCli {
    #[command(flatten)]
    args: TermsArgs,
}

#[derive(Parser)]
#[command(name = "gnomon-calibrate", about = "Train or apply calibration models")]
struct CalibrateCli {
    #[command(subcommand)]
    command: Option<CalibrateCommands>,
}

#[derive(Subcommand)]
enum CalibrateCommands {
    Train(TrainArgs),
    Infer(InferArgs),
}

/// Terminate the process without running C++ static destructors or atexit
/// handlers.
///
/// Background: every meaningful artifact has already been flushed to disk
/// by the time `main` returns. What a GPU-using dependency (gam's CUDA
/// routes) leaves behind is the libcudart / cuBLAS / cudarc dlopen-based
/// at-exit teardown,
/// which on Linux occasionally interleaves with glibc and aborts the
/// process with "double free or corruption (!prev)" *after* the run
/// succeeded. Any wrapper using `subprocess.run(..., check=True)` or
/// `set -e` sees that abort and reports a failure even though no work was
/// lost.
///
/// `std::process::exit` does NOT solve this: it calls libc `exit()`,
/// which runs every `__attribute__((destructor))` and C++ static
/// destructor registered by the loaded shared libraries — including the
/// CUDA stack's. `_exit()` (POSIX) skips all of those: it closes file
/// descriptors and terminates. We flush stdio explicitly first, since
/// `_exit` doesn't.
///
/// On Windows we fall back to `process::exit` because the CUDA crash
/// hasn't been reported there and Windows uses a different shutdown
/// path entirely.
fn terminate_skipping_atexit(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();

    #[cfg(unix)]
    {
        // POSIX `_exit`: skip atexit handlers, C++ static destructors,
        // and stdio cleanup. Kernel reclaims GPU memory, pinned host
        // buffers, memmaps, and rayon thread-pool state.
        unsafe extern "C" {
            fn _exit(status: i32) -> !;
        }
        unsafe { _exit(code) }
    }
    #[cfg(not(unix))]
    {
        process::exit(code)
    }
}

fn main() {
    // Before anything else, so no library warning is ever dropped.
    gnomon::logging::install_stderr_logger();
    let result = dispatch_current_binary();
    match result {
        Ok(()) => terminate_skipping_atexit(0),
        Err(err) => {
            eprintln!("Error: {err}");
            terminate_skipping_atexit(1);
        }
    }
}

fn dispatch_current_binary() -> Result<(), Box<dyn std::error::Error>> {
    let binary_name = env::args_os()
        .next()
        .and_then(|path| {
            std::path::PathBuf::from(path)
                .file_name()
                .map(|name| name.to_owned())
        })
        .and_then(|name| name.into_string().ok())
        .ok_or("unable to determine binary name")?;

    let binary_name = binary_name.strip_suffix(".exe").unwrap_or(&binary_name);
    let entrypoint_name = release_entrypoint_name(binary_name)
        .ok_or_else(|| format!("unsupported binary '{binary_name}' : not a gnomon binary name"))?;

    match entrypoint_name {
        "gnomon" => run_full_entrypoint(),
        "gnomon-score" => run_score_entrypoint(),
        "gnomon-map" => run_map_entrypoint(),
        "gnomon-terms" => run_terms_entrypoint(),
        "gnomon-calibrate" => run_calibrate_entrypoint(),
        other => Err(format!("unsupported binary '{other}' for this feature set").into()),
    }
}

fn release_entrypoint_name(binary_name: &str) -> Option<&'static str> {
    match release_asset_base_name(binary_name) {
        "gnomon" => Some("gnomon"),
        "gnomon-map" => Some("gnomon-map"),
        "gnomon-score" => Some("gnomon-score"),
        "gnomon-terms" => Some("gnomon-terms"),
        "gnomon-calibrate" => Some("gnomon-calibrate"),
        _ => None,
    }
}

fn release_asset_base_name(binary_name: &str) -> &str {
    const RELEASE_SUFFIXES: [&str; 7] = [
        "-linux-x64-v3",
        "-linux-x64",
        "-linux-arm64",
        "-macos-arm64",
        "-macos-intel",
        "-windows-x64",
        "-windows-arm64",
    ];

    RELEASE_SUFFIXES
        .iter()
        .find_map(|suffix| binary_name.strip_suffix(suffix))
        .unwrap_or(binary_name)
}

fn run_full_entrypoint() -> Result<(), Box<dyn std::error::Error>> {
    let cli = FullCli::parse();
    match cli.command {
        Some(FullCommands::Score(args)) => run_score(args),
        Some(FullCommands::Fit(args)) => run_map_fit(args),
        Some(FullCommands::Project(args)) => run_map_project(args),
        Some(FullCommands::ModelKeys(args)) => run_model_keys(args),
        Some(FullCommands::Correctability(args)) => run_correctability(args),
        Some(FullCommands::Terms(args)) => run_terms(args),
        Some(FullCommands::Train(args)) => train(args),
        Some(FullCommands::Infer(args)) => infer(args),
        Some(FullCommands::All(args)) => run_all(args),
        Some(FullCommands::Version) => {
            print_version_info();
            Ok(())
        }
        None => {
            FullCli::command().print_help()?;
            println!();
            Ok(())
        }
    }
}

fn run_score_entrypoint() -> Result<(), Box<dyn std::error::Error>> {
    let cli = ScoreCli::parse();
    run_score(cli.args)
}

fn run_map_entrypoint() -> Result<(), Box<dyn std::error::Error>> {
    let cli = MapCli::parse();
    match cli.command {
        Some(MapCommands::Fit(args)) => run_map_fit(args),
        Some(MapCommands::Project(args)) => run_map_project(args),
        Some(MapCommands::ModelKeys(args)) => run_model_keys(args),
        Some(MapCommands::Correctability(args)) => run_correctability(args),
        None => {
            MapCli::command().print_help()?;
            println!();
            Ok(())
        }
    }
}

fn run_terms_entrypoint() -> Result<(), Box<dyn std::error::Error>> {
    let cli = TermsCli::parse();
    run_terms(cli.args)
}

fn run_calibrate_entrypoint() -> Result<(), Box<dyn std::error::Error>> {
    let cli = CalibrateCli::parse();
    match cli.command {
        Some(CalibrateCommands::Train(args)) => train(args),
        Some(CalibrateCommands::Infer(args)) => infer(args),
        None => {
            CalibrateCli::command().print_help()?;
            println!();
            Ok(())
        }
    }
}

fn run_score(args: ScoreArgs) -> Result<(), Box<dyn std::error::Error>> {
    score_main::run_gnomon_with_args(
        args.input_path,
        args.score,
        args.keep,
        args.reference,
        args.build,
        args.panel,
        args.inferred_sex,
        args.emit_components,
        args.out,
        args.blocks,
        args.blocks_max,
        args.unmatched_report,
    )
    .map_err(|err| err as Box<dyn std::error::Error>)
}

fn run_map_fit(args: FitArgs) -> Result<(), Box<dyn std::error::Error>> {
    let genome_build = args.build.as_deref().map(GenomeBuild::parse).transpose()?;
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .build_global()
            .map_err(|err| {
                std::io::Error::other(format!(
                    "could not enforce the --threads={} process-wide worker ceiling: {err}",
                    threads.get()
                ))
            })?;
    }

    let maf = match args.maf {
        Some(value) if value.is_finite() && (0.0..=0.5).contains(&value) => {
            if value > 0.0 {
                Some(value)
            } else {
                None
            }
        }
        Some(_) => {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--maf must be a finite value between 0 and 0.5",
            )));
        }
        None => None,
    };

    let geno = match args.geno {
        Some(value) if value.is_finite() && (0.0..=1.0).contains(&value) => {
            if value < 1.0 {
                Some(value)
            } else {
                None
            }
        }
        Some(_) => {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--geno must be a finite value between 0 and 1",
            )));
        }
        None => None,
    };

    let mind = match args.mind {
        Some(value) if value.is_finite() && (0.0..=1.0).contains(&value) => {
            if value < 1.0 {
                Some(value)
            } else {
                None
            }
        }
        Some(_) => {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--mind must be a finite value between 0 and 1",
            )));
        }
        None => None,
    };

    let ld_window = if args.ld {
        if let Some(bp) = args.bp_window {
            Some(LdWindow::BasePairs(bp))
        } else if let Some(window) = args.sites_window {
            if window == 0 {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "--sites_window must be at least 1",
                )));
            }
            if window % 2 == 0 {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "--sites_window must be an odd number",
                )));
            }
            Some(LdWindow::Sites(window))
        } else {
            Some(LdWindow::BasePairs(500_000))
        }
    } else {
        None
    };

    // `--ld` without `--markers` gets its default marker budget inside the fit,
    // where the genotype source is known: only an indexed source can honour it.
    map_cli::run(map_cli::MapCommand::Fit {
        genotype_path: args.genotype_path,
        genome_build,
        output_prefix: args.out,
        variant_list: args.list,
        keep: args.keep,
        markers: args.markers,
        components: args.components,
        threads: args.threads.map(NonZeroUsize::get),
        allow_unconverged: args.allow_unconverged,
        max_passes: args.max_passes.map(NonZeroUsize::get),
        maf,
        geno,
        mind,
        ld: ld_window,
    })
    .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)
}

fn run_map_project(args: ProjectArgs) -> Result<(), Box<dyn std::error::Error>> {
    let genome_build = args.build.as_deref().map(GenomeBuild::parse).transpose()?;
    map_cli::run(map_cli::MapCommand::Project(ProjectRequest {
        genotype_path: args.genotype_path,
        genome_build,
        model: args.model,
        scores_path: None,
        output_manifest: args.output_manifest,
        absent_is_reference: args.absent_is_reference,
    }))
    .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)
}

fn run_model_keys(args: ModelKeysArgs) -> Result<(), Box<dyn std::error::Error>> {
    // Emit only the JSON document on stdout (model loading / download chatter
    // goes to stderr inside the loader), so callers can parse stdout directly.
    let json = gnomon::map::project_command::model_variant_keys_json(&args.model)
        .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
    println!("{json}");
    Ok(())
}

fn run_correctability(args: CorrectabilityArgs) -> Result<(), Box<dyn std::error::Error>> {
    let json = gnomon::map::correctability::calculate_json_file(&args.design)
        .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)?;
    println!("{json}");
    Ok(())
}

fn run_terms(args: TermsArgs) -> Result<(), Box<dyn std::error::Error>> {
    if !args.sex {
        return Err(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "No term inference selected. Use --sex to run sex inference.",
        )));
    }

    let genome_build = match args.build.as_deref().map(str::trim) {
        None => None,
        Some("37" | "GRCh37" | "grch37" | "hg19") => Some(SexGenomeBuild::Build37),
        Some("38" | "GRCh38" | "grch38" | "hg38") => Some(SexGenomeBuild::Build38),
        Some(value) => {
            return Err(format!("Unsupported genome build '{value}'; expected 37 or 38").into());
        }
    };
    let output_path = match args.out.as_deref() {
        Some(prefix) => {
            gnomon::output::validate_out_prefix(prefix)?;
            let path = gnomon::output::prefixed_path(prefix, "sex.tsv");
            infer_sex_to_tsv_at(&args.genotype_path, genome_build, &path)
        }
        None => infer_sex_to_tsv(&args.genotype_path, genome_build),
    }
    .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
    println!("Sex inference results written to {}", output_path.display());
    Ok(())
}

fn run_all(args: AllArgs) -> Result<(), Box<dyn std::error::Error>> {
    all_cmd::run(all_cmd::AllOptions {
        score: args.score,
        input_path: args.input_path,
        model: args.model,
        keep: args.keep,
        reference: args.reference,
        build: args.build,
        panel: args.panel,
        absent_is_reference: args.absent_is_reference,
        output_manifest: args.output_manifest,
        out: args.out,
    })
}

fn train(args: TrainArgs) -> Result<(), Box<dyn std::error::Error>> {
    match args.model_family {
        ModelFamilyCli::Gam => {
            if has_survival_columns(&args.training_data)? {
                println!(
                    "[AUTO] Detected survival columns in {}; training survival model.",
                    args.training_data
                );
                return train_survival_from_args(&args);
            }

            println!("Loading training data from: {}", args.training_data);
            let data = load_training_data(&args.training_data, args.num_pcs)?;
            println!(
                "Loaded {} samples with {} PCs",
                data.y.len(),
                data.pcs.ncols()
            );

            let link_function = detect_link_function(data.y.view())?;
            println!("Auto-detected link function: {link_function:?}");

            let pgs_range = calculate_range(data.p.view());
            let pc_ranges: Vec<(f64, f64)> = (0..data.pcs.ncols())
                .map(|i| calculate_range(data.pcs.column(i)))
                .collect();

            println!("PGS range: ({:.3}, {:.3})", pgs_range.0, pgs_range.1);
            println!(
                "PC ranges: {}",
                pc_ranges
                    .iter()
                    .enumerate()
                    .map(|(i, &(min, max))| format!("PC{}: ({:.3}, {:.3})", i + 1, min, max))
                    .collect::<Vec<_>>()
                    .join(", ")
            );

            let pgs_basis_config = SmoothConfig { num_centers: args.pgs_centers };

            println!("Training model with REML estimation of smoothing parameters");
            let config = ModelConfig {
                model_family: ModelFamily::Gam(link_function),
                latent_law: args.latent_law.clone().into(),
                pgs_basis_config,
                pcs: PcSmoothConfig::for_pcs(args.num_pcs),
                pgs_range,
                ..Default::default()
            };

            println!("Training final model...");
            let trained_model = train_model(&data, &config)?;
            trained_model.save("model.json")?;
            println!("Model saved to: model.json");
        }
        ModelFamilyCli::Survival => {
            return train_survival_from_args(&args);
        }
    }

    Ok(())
}

fn train_survival_from_args(args: &TrainArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "Loading survival training data from: {}",
        args.training_data
    );
    let bundle =
        load_survival_training_data(&args.training_data, args.num_pcs)?;
    println!(
        "Loaded {} samples with {} PCs",
        bundle.data.age_entry.len(),
        bundle.data.pcs.ncols()
    );

    let time_wiggle = if args.survival_time_wiggle {
        Some(SurvivalTimeWiggleConfig {
            num_knots: args.survival_time_wiggle_knots,
            degree: args.survival_time_wiggle_degree,
            penalty_order: args.survival_time_wiggle_penalty_order,
            double_penalty: args.survival_time_wiggle_double_penalty.then_some(true),
        })
    } else {
        None
    };

    if let Some(settings) = &time_wiggle {
        println!(
            "Enabling baseline time wiggle (knots={:?}, degree={:?}, penalty order={:?}; None is gam's default)",
            settings.num_knots, settings.degree, settings.penalty_order
        );
    }

    let survival_config = SurvivalModelConfig {
        baseline_knots: args.survival_baseline_knots,
        baseline_degree: args.survival_baseline_degree,
        time_wiggle,
    };

    let config = ModelConfig {
        model_family: ModelFamily::Survival,
        pgs_basis_config: SmoothConfig { num_centers: args.pgs_centers },
        pgs_range: calculate_range(bundle.data.pgs.view()),
        pcs: PcSmoothConfig::for_pcs(bundle.data.pcs.ncols()),
        latent_law: args.latent_law.clone().into(),
        survival: Some(survival_config),
    };

    println!("Training survival model...");
    let trained_model = train_survival_model(&bundle, &config)?;
    if let Some(obstacle) = trained_model.absolute_risk_obstacle() {
        eprintln!("Warning: this model predicts net risk only, not absolute risk: {obstacle}");
    }
    trained_model.save("model.json")?;
    println!("Model saved to: model.json");
    Ok(())
}

fn infer(args: InferArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!("Loading model from: {}", args.model);

    let model = TrainedModel::load(&args.model)?;
    let num_pcs = model.config.pcs.num_pcs;
    println!("Model expects {num_pcs} PCs");

    match &model.config.model_family {
        ModelFamily::Gam(link_function) => {
            println!("Loading test data from: {}", args.test_data);
            let data = load_prediction_data(&args.test_data, num_pcs)?;
            println!("Loaded {} samples for prediction", data.p.len());

            println!("Generating predictions with diagnostics...");
            let p = model.predict_detailed(data.p.view(), data.sex.view(), data.pcs.view())?;

            let output_path = "predictions.tsv";
            write_predictions(
                &mut std::fs::File::create(output_path)?,
                &data.sample_ids,
                p.signed_dist.as_ref(),
                &p.eta,
                &p.mean,
                p.se_eta.as_ref(),
                *link_function,
            )?;
            println!("Predictions saved to: {output_path}");
        }
        ModelFamily::Survival => {
            println!("Loading survival prediction data from: {}", args.test_data);
            let data = load_survival_prediction_data(&args.test_data, num_pcs)?;
            println!(
                "Loaded {} samples for survival prediction",
                data.age_entry.len()
            );

            println!("Generating survival predictions with diagnostics...");
            let prediction = model.predict_survival(
                data.age_entry.view(),
                data.age_exit.view(),
                data.pgs.view(),
                data.sex.view(),
                data.pcs.view(),
            )?;
            if let Some(obstacle) = model.absolute_risk_obstacle() {
                eprintln!(
                    "Warning: absolute_risk is NA, and the other risks are net of the competing event: \
                     {obstacle}"
                );
            }

            let output_path = "predictions.tsv";
            write_survival_predictions(
                &mut std::fs::File::create(output_path)?,
                &data,
                &prediction,
            )?;
            println!("Predictions saved to: {output_path}");
        }
    }

    Ok(())
}

fn calculate_range(data: ArrayView1<f64>) -> (f64, f64) {
    let min_val = data
        .iter()
        .fold(f64::INFINITY, |acc, &value| acc.min(value));
    let max_val = data
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &value| acc.max(value));
    (min_val, max_val)
}

fn format_duration_ago(seconds: u64) -> String {
    const UNITS: &[(u64, &str)] = &[
        (365 * 24 * 3600, "years"),
        (30 * 24 * 3600, "months"),
        (7 * 24 * 3600, "weeks"),
        (24 * 3600, "days"),
        (3600, "hours"),
        (60, "minutes"),
    ];

    for &(threshold, label) in UNITS {
        if seconds >= threshold {
            return format!("{:.1} {label} ago", seconds as f64 / threshold as f64);
        }
    }
    format!("{seconds} seconds ago")
}

fn print_version_info() {
    let version = env!("CARGO_PKG_VERSION");
    let release_tag = option_env!("GNOMON_RELEASE_TAG");
    let build_timestamp: u64 = env!("GNOMON_BUILD_TIMESTAMP").parse().unwrap_or(0);

    println!("gnomon {version}");

    match release_tag {
        Some(tag) => println!("Release: {tag}"),
        None => println!("Release: development build"),
    }

    if build_timestamp > 0 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);

        if now > build_timestamp {
            println!("Built: {}", format_duration_ago(now - build_timestamp));
        } else {
            println!("Built: just now");
        }
    }
}
