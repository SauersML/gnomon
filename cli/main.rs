//! The `gnomon` command line.
//!
//! Standard output carries results only: a JSON document, or the path of a file
//! that was written. Progress, notes and errors go to standard error. The exit
//! status is 0 on success, 1 when the run failed, and 2 for a command line that
//! cannot be run as written. See `cli/README.md` for every command and
//! `cli/OUTPUTS.md` for every file.

#![deny(unused_variables)]
#![deny(dead_code)]
#![deny(unused_imports)]
#![deny(clippy::no_effect_underscore_binding)]

use clap::{Args, Parser, Subcommand, ValueEnum};
use gnomon::assembly::GenomeBuild;
use gnomon::calibrate::estimate::train_model;
use gnomon::calibrate::model::{
    LatentLaw, ModelConfig, ModelFamily, PcSmoothConfig, SmoothConfig, SurvivalModelConfig,
    SurvivalTimeWiggleConfig, TrainedModel,
};
use gnomon::calibrate::output::{write_predictions, write_survival_predictions};
use gnomon::calibrate::table::{has_survival_columns, load_prediction_table, load_training_table};
use gnomon::calls::Share;
use gnomon::map::{FitRequest, LdWindow, ProjectRequest};
use gnomon::map::main as map_cli;
use gnomon::output::{ensure_output_writable, parse_out_prefix, prefixed_path, write_atomically};
use gnomon::score::genotype_convert::{
    ConvertOptions, ensure_plink_format, is_consumer_text, without_format_extension,
};
use gnomon::score_main::{self, AdaptArgs, ScoreArgs, ScoreInputs};
use gnomon::terms::{Sex, infer_sex_to_tsv};
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

mod all;

type CliResult = Result<(), Box<dyn Error>>;

/// The version and the release this binary was published in.
static VERSION: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{} ({})",
        env!("CARGO_PKG_VERSION"),
        option_env!("GNOMON_RELEASE_TAG").unwrap_or("development build")
    )
});

#[derive(Parser)]
#[command(
    name = "gnomon",
    version = VERSION.as_str(),
    about = "Polygenic scores, genetic ancestry, sex inference and score calibration",
    after_help = "Results go to files or standard output; progress and errors go to standard error.\n\
                  Exit status: 0 success, 1 the run failed, 2 bad usage.",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Calculate polygenic scores: writes PREFIX.sscore
    Score(ScoreArgs),
    /// Move the weights of variants that the genotypes lack to their neighbours: writes PREFIX.scores/
    Adapt(AdaptArgs),
    /// Project samples onto the axes of a PCA model: writes PREFIX.projection_scores.bin
    Project(ProjectArgs),
    /// Infer each sample's sex from its X and Y genotypes: writes PREFIX.sex.tsv
    Sex(GenotypeArgs),
    /// Run score, project and sex on one genotype input
    All(AllArgs),
    /// Fit a PCA model: writes PREFIX.hwe.json and its companions
    Fit(FitArgs),
    /// Train a calibration model on a table of phenotypes, scores and PCs: writes PREFIX.model.json
    Train(TrainArgs),
    /// Apply a calibration model to a table of scores and PCs: writes PREFIX.predictions.tsv
    Infer(InferArgs),
    /// Print the variant keys of a built-in PCA model as JSON
    ModelKeys(ModelKeysArgs),
    /// Print how far PCs can correct a given study design for population structure, as JSON
    Correctability(CorrectabilityArgs),
}

/// What `project` and `sex` read, and where their results go.
#[derive(Args, Clone)]
struct GenotypeArgs {
    /// PLINK 1 or PLINK 2 fileset, VCF or BCF, a directory of VCF/BCF parts, or a consumer (DTC)
    /// text file
    #[arg(value_name = "GENOTYPES")]
    genotypes: PathBuf,

    /// Prefix of the outputs [default: beside the genotypes]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    out: Option<PathBuf>,

    /// Genome build: 37 or 38 [default: found in the input]
    #[arg(long, value_parser = GenomeBuild::parse)]
    build: Option<GenomeBuild>,

    /// Reference genome FASTA for consumer (DTC) text input [default: downloaded]
    #[arg(long, value_name = "FASTA")]
    reference: Option<PathBuf>,

    /// Leave the calls of VCF, BCF and .pvar records missing whose FILTER is neither PASS nor
    /// missing. Without this they count, and the run says how many there were
    #[arg(long)]
    set_failed_calls_missing: bool,
}

impl GenotypeArgs {
    /// Replaces a consumer text file by the fileset that `gnomon score` makes of it and keeps,
    /// and says whether it did. The results keep the names they have for any other input, which
    /// makes no use of a reference genome.
    fn convert_consumer_file(
        &mut self,
        panel: Option<&Path>,
        inferred_sex: Option<Sex>,
    ) -> Result<bool, Box<dyn Error>> {
        let consumer = is_consumer_text(&self.genotypes);
        // Other genotypes without a FILTER are refused when they are opened.
        if self.set_failed_calls_missing && consumer {
            score_main::refuse_without_filter(&self.genotypes, None)?;
        }
        let reference = self.reference.take();
        if !consumer {
            if reference.is_some() {
                let genotypes = self.genotypes.display();
                return Err(format!("--reference is for a consumer (DTC) text file, which '{genotypes}' is not: leave it out.").into());
            }
            return Ok(false);
        }
        if !self.genotypes.is_file() {
            return Ok(false);
        }
        let cache_root = self.out.as_deref().map(score_main::cache_dir_beside);
        let options = ConvertOptions {
            reference: reference.as_deref(),
            build: self.build,
            panel,
            sex: inferred_sex,
            cache_root: cache_root.as_deref(),
            ..ConvertOptions::default()
        };
        let fileset = ensure_plink_format(&self.genotypes, &options).map_err(|err| err as Box<dyn Error>)?;
        let file = std::mem::replace(&mut self.genotypes, fileset);
        self.out.get_or_insert(without_format_extension(&file));
        // Without a stated build the positions were lifted to GRCh38.
        self.build.get_or_insert(GenomeBuild::Grch38);
        Ok(true)
    }
}

#[derive(Args, Clone)]
struct ProjectArgs {
    #[command(flatten)]
    input: GenotypeArgs,

    /// Built-in model, downloaded once, or the path of a .json model [default: <GENOTYPES>.hwe.json]
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,

    /// Count everyone as homozygous for the reference allele at the model's variants that the
    /// genotypes do not list, as for a VCF of variant sites only
    #[arg(long)]
    absent_is_reference: bool,

    /// Also write a JSON list of the files created
    #[arg(long, value_name = "FILE")]
    output_manifest: Option<PathBuf>,
}

impl ProjectArgs {
    /// [`GenotypeArgs::convert_consumer_file`], with the model still sought beside the file.
    fn convert_consumer_file(
        &mut self,
        panel: Option<&Path>,
        inferred_sex: Option<Sex>,
    ) -> CliResult {
        let model = prefixed_path(&without_format_extension(&self.input.genotypes), "hwe.json");
        if self.input.convert_consumer_file(panel, inferred_sex)? {
            self.model
                .get_or_insert_with(|| model.to_string_lossy().into_owned());
        }
        Ok(())
    }
}

#[derive(Args)]
struct AllArgs {
    /// A score file, a directory of score files, or PGS Catalog IDs separated by commas
    #[arg(value_name = "SCORES")]
    score: PathBuf,

    /// Genotypes in any format that score reads. A consumer DNA file is converted once for all three
    #[arg(value_name = "GENOTYPES")]
    genotypes: PathBuf,

    /// Prefix of every output [default: each command's own name beside the genotypes]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    out: Option<PathBuf>,

    /// Genome build: 37 or 38 [default: found in the input]
    #[arg(long, value_parser = GenomeBuild::parse)]
    build: Option<GenomeBuild>,

    #[command(flatten)]
    inputs: ScoreInputs,

    /// Built-in model to project onto, downloaded once, or the path of a .json model
    /// [default: <GENOTYPES>.hwe.json]
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,

    /// Count everyone as homozygous for the reference allele at the projection model's variants that the
    /// genotypes do not list, as for a VCF of variant sites only
    #[arg(long)]
    absent_is_reference: bool,

    /// Also write a JSON list of the projection files created
    #[arg(long, value_name = "FILE")]
    output_manifest: Option<PathBuf>,
}

#[derive(Args)]
struct FitArgs {
    /// PLINK 1 or PLINK 2 fileset, VCF or BCF, or a directory of VCF/BCF parts
    #[arg(value_name = "GENOTYPES")]
    genotypes: PathBuf,

    /// Prefix of every output [default: beside the genotypes]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    out: Option<PathBuf>,

    /// Genome build: 37 or 38 [default: found in the input]
    #[arg(long, value_parser = GenomeBuild::parse)]
    build: Option<GenomeBuild>,

    /// Number of principal components to fit
    #[arg(long, value_name = "N")]
    components: NonZeroUsize,

    /// Fit on the variants listed in this file
    #[arg(long, value_name = "FILE")]
    list: Option<PathBuf>,

    /// Fit on the variants on X, Y, MT and other contigs as well. Without this only
    /// chromosomes 1 to 22 are used, whatever --list names
    #[arg(long)]
    all_chromosomes: bool,

    /// Fit on the individual IDs (IIDs) listed in this file
    #[arg(long, value_name = "FILE")]
    keep: Option<PathBuf>,

    /// Fit on at most this many evenly spaced variants [default: all]. Needs a PLINK 1 or
    /// PLINK 2 fileset
    #[arg(long, value_name = "N")]
    markers: Option<usize>,

    /// Drop variants whose minor allele frequency is lower than this
    #[arg(long, value_name = "FREQ", value_parser = |text: &str| fraction(text, 0.5))]
    maf: Option<f64>,

    /// Drop variants with a larger fraction of missing calls than this
    #[arg(long, value_name = "RATE", value_parser = |text: &str| fraction(text, 1.0))]
    geno: Option<f64>,

    /// Drop samples with a larger fraction of missing calls than this
    #[arg(long, value_name = "RATE", value_parser = |text: &str| fraction(text, 1.0))]
    mind: Option<f64>,

    /// Weight variants by their linkage disequilibrium, in windows of 500000 base pairs
    #[arg(long)]
    ld: bool,

    /// LD window as an odd number of variants
    #[arg(long, value_name = "N", requires = "ld", conflicts_with = "bp_window", value_parser = odd_count)]
    sites_window: Option<usize>,

    /// LD window in base pairs
    #[arg(long, value_name = "BP", requires = "ld")]
    bp_window: Option<u64>,

    /// Worker threads [default: every CPU]
    #[arg(long, value_name = "N")]
    threads: Option<NonZeroUsize>,

    /// Passes over the genotypes before the fit gives up [default: 32]
    #[arg(long, value_name = "N")]
    max_passes: Option<NonZeroUsize>,

    /// Write the model even when a component could not be computed; its summary says so
    #[arg(long)]
    allow_unconverged: bool,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum TrainFamily {
    /// Survival when the table has survival columns, otherwise a model of the phenotype
    Auto,
    /// A model of a binary or continuous phenotype
    Gam,
    /// A model of the age at an event
    Survival,
}

#[derive(Clone, Copy, ValueEnum)]
enum LatentLawArg {
    /// The weighted law of the training scores; in a survival model its mean and spread follow sex, the
    /// PCs and the covariates where they move with them
    Empirical,
    /// The scores are already standard normal given the PCs
    StandardNormal,
}

#[derive(Args)]
struct TrainArgs {
    /// TSV, CSV or Parquet table with phenotype, score, sex and PC1, PC2, ... columns. A survival table
    /// has age_entry, age_exit, event_target and event_competing in place of phenotype. A weights
    /// column weights the rows
    #[arg(value_name = "TABLE")]
    table: String,

    /// Number of leading principal components to use
    #[arg(long, value_name = "N")]
    num_pcs: usize,

    /// Further columns that the risk and the score's effect may depend on, such as age. Numbers get
    /// a smooth, a 0/1 column a linear effect, and text one effect per label. `infer` needs the same
    /// columns
    #[arg(long, value_name = "COLUMN,...", value_delimiter = ',')]
    covariates: Vec<String>,

    /// Write PREFIX.model.json [default: model.json in the working directory]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    out: Option<PathBuf>,

    /// Kind of model
    #[arg(long, value_enum, default_value_t = TrainFamily::Auto)]
    model_family: TrainFamily,

    /// Centers of the Gaussian model's score smooth, at least 4
    #[arg(long, value_name = "N", default_value = "10")]
    pgs_centers: usize,

    /// Law of the score that a marginal-slope model is anchored on
    #[arg(long, value_enum, default_value_t = LatentLawArg::Empirical)]
    latent_law: LatentLawArg,

    #[command(flatten)]
    survival: SurvivalArgs,
}

#[derive(Args, PartialEq, Default)]
#[command(next_help_heading = "Survival models only")]
struct SurvivalArgs {
    /// Internal knots of the baseline spline [default: gam's]
    #[arg(long, value_name = "N")]
    survival_baseline_knots: Option<usize>,

    /// Degree of the baseline spline [default: gam's]
    #[arg(long, value_name = "N")]
    survival_baseline_degree: Option<usize>,

    /// Add a smooth transformation of the baseline's time axis. Needs --latent-law standard-normal
    #[arg(long)]
    survival_time_wiggle: bool,

    /// Internal knots of the time transformation [default: gam's]
    #[arg(long, value_name = "N", requires = "survival_time_wiggle")]
    survival_time_wiggle_knots: Option<usize>,

    /// Degree of the time transformation [default: gam's]
    #[arg(long, value_name = "N", requires = "survival_time_wiggle")]
    survival_time_wiggle_degree: Option<usize>,

    /// Difference-penalty order of the time transformation [default: gam's]
    #[arg(long, value_name = "N", requires = "survival_time_wiggle")]
    survival_time_wiggle_penalty_order: Option<usize>,

    /// Also penalize the null space of the time transformation
    #[arg(long, requires = "survival_time_wiggle")]
    survival_time_wiggle_double_penalty: bool,
}

#[derive(Args)]
struct InferArgs {
    /// TSV, CSV or Parquet table with sample_id, score, sex, PC1, PC2, ... and the model's covariates,
    /// and age_entry and age_exit for a survival model
    #[arg(value_name = "TABLE")]
    table: String,

    /// Model written by `gnomon train`
    #[arg(long, value_name = "JSON")]
    model: String,

    /// Write PREFIX.predictions.tsv [default: predictions.tsv in the working directory]
    #[arg(long, value_name = "PREFIX", value_parser = parse_out_prefix)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct ModelKeysArgs {
    /// Built-in model, downloaded once
    #[arg(value_name = "MODEL")]
    model: String,
}

#[derive(Args)]
struct CorrectabilityArgs {
    /// Study design as JSON: cohort and subgroup sizes, marker classes, and optional score inputs
    #[arg(value_name = "DESIGN_JSON")]
    design: PathBuf,
}

fn fraction(text: &str, max: f64) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|value| (0.0..=max).contains(value))
        .ok_or_else(|| format!("expected a number from 0 to {max}"))
}

fn odd_count(text: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .ok()
        .filter(|count| count % 2 == 1)
        .ok_or_else(|| "expected an odd number".to_string())
}

/// Ends the process without running atexit handlers or static destructors.
///
/// Every result is on disk by now. The CUDA libraries gam can load sometimes abort
/// in their exit handlers on Linux ("double free or corruption"), which would report
/// a finished run as failed. `std::process::exit` runs those handlers; `_exit` does
/// not, so both output streams are flushed first.
fn exit(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn _exit(status: i32) -> !;
        }
        unsafe { _exit(code) }
    }
    #[cfg(not(unix))]
    {
        std::process::exit(code)
    }
}

fn main() {
    // First, so no library warning is ever dropped.
    gnomon::logging::install_stderr_logger();
    let cli = Cli::parse();
    match run(cli.command) {
        Ok(()) => exit(0),
        Err(err) => {
            eprintln!("Error: {err}");
            exit(1);
        }
    }
}

fn run(command: Command) -> CliResult {
    match command {
        Command::Score(args) => run_score(args, None),
        Command::Adapt(args) => run_adapt(&args),
        Command::Project(args) => run_project(args, None),
        Command::Sex(args) => run_sex(args, None),
        Command::All(args) => all::run(args),
        Command::Fit(args) => run_fit(args),
        Command::Train(args) => run_train(args),
        Command::Infer(args) => run_infer(args),
        Command::ModelKeys(args) => {
            println!("{}", gnomon::map::project_command::model_variant_keys_json(&args.model)?);
            Ok(())
        }
        Command::Correctability(args) => {
            let json = gnomon::map::correctability::calculate_json_file(&args.design)?;
            println!("{json}");
            Ok(())
        }
    }
}

fn run_score(args: ScoreArgs, share: Option<Share>) -> CliResult {
    let scores = score_main::run(args, share).map_err(|err| err as Box<dyn Error>)?;
    println!("{}", scores.display());
    Ok(())
}

fn run_adapt(args: &AdaptArgs) -> CliResult {
    let table = score_main::run_adapt(args).map_err(|err| err as Box<dyn Error>)?;
    println!("{}", table.display());
    Ok(())
}

fn run_project(mut args: ProjectArgs, share: Option<Share>) -> CliResult {
    args.convert_consumer_file(None, None)?;
    let scores = map_cli::run(map_cli::MapCommand::Project(ProjectRequest {
        genotype_path: args.input.genotypes,
        genome_build: args.input.build,
        model: args.model,
        scores_path: args.input.out.map(|prefix| prefixed_path(&prefix, "projection_scores.bin")),
        output_manifest: args.output_manifest,
        absent_is_reference: args.absent_is_reference,
        set_failed_calls_missing: args.input.set_failed_calls_missing,
        share,
    }))?;
    println!("{}", scores.display());
    Ok(())
}

fn run_sex(mut args: GenotypeArgs, share: Option<Share>) -> CliResult {
    args.convert_consumer_file(None, None)?;
    let output = args.out.map(|prefix| prefixed_path(&prefix, "sex.tsv"));
    let table = infer_sex_to_tsv(&args.genotypes, args.build, args.set_failed_calls_missing, output.as_deref(), share)?;
    println!("{}", table.display());
    Ok(())
}

fn run_fit(args: FitArgs) -> CliResult {
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .build_global()
            .map_err(|err| format!("could not limit the process to {threads} threads: {err}"))?;
    }
    let ld = args.ld.then(|| match (args.bp_window, args.sites_window) {
        (Some(span), _) => LdWindow::BasePairs(span),
        (None, Some(sites)) => LdWindow::Sites(sites),
        (None, None) => LdWindow::BasePairs(500_000),
    });
    let model = map_cli::run(map_cli::MapCommand::Fit(FitRequest {
        genotype_path: args.genotypes,
        genome_build: args.build,
        output_prefix: args.out,
        variant_list: args.list,
        all_chromosomes: args.all_chromosomes,
        keep: args.keep,
        markers: args.markers,
        components: args.components.get(),
        allow_unconverged: args.allow_unconverged,
        max_passes: args.max_passes.map(NonZeroUsize::get),
        // The widest value of each threshold drops nothing, which is no filter.
        maf: args.maf.filter(|&maf| maf > 0.0),
        geno: args.geno.filter(|&rate| rate < 1.0),
        mind: args.mind.filter(|&rate| rate < 1.0),
        ld,
    }))?;
    println!("{}", model.display());
    Ok(())
}

/// Where a calibration command writes: `PREFIX.<name>`, or `<name>` in the working
/// directory. Refuses now, before the fit, a place that cannot be written.
fn calibration_output(out: Option<&Path>, name: &str) -> std::io::Result<PathBuf> {
    let path = out.map_or_else(|| PathBuf::from(name), |prefix| prefixed_path(prefix, name));
    ensure_output_writable(&path)?;
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    Ok(path)
}

fn run_train(args: TrainArgs) -> CliResult {
    let survival = match args.model_family {
        TrainFamily::Survival => true,
        TrainFamily::Gam => false,
        TrainFamily::Auto => has_survival_columns(&args.table)?,
    };
    if !survival && args.survival != SurvivalArgs::default() {
        return Err(format!(
            "the --survival-* options need a survival model, but {} has no survival columns or --model-family gam was given",
            args.table
        )
        .into());
    }
    let output = calibration_output(args.out.as_deref(), "model.json")?;
    let latent_law = match args.latent_law {
        LatentLawArg::Empirical => LatentLaw::Empirical,
        LatentLawArg::StandardNormal => LatentLaw::StandardNormal,
    };
    let table = load_training_table(&args.table, survival, args.num_pcs, &args.covariates)?;
    if !table.ignored.is_empty() {
        eprintln!(
            "Not used: {}. Name a column with --covariates to use it.",
            table.ignored.join(", ")
        );
    }
    for role in table.covariate_roles() {
        eprintln!("Covariate {role}");
    }
    eprintln!("Training on {} samples with {} PCs: {:?}", table.rows(), table.num_pcs, table.family);
    let options = args.survival;
    let time_wiggle = options
        .survival_time_wiggle
        .then_some(SurvivalTimeWiggleConfig {
            num_knots: options.survival_time_wiggle_knots,
            degree: options.survival_time_wiggle_degree,
            penalty_order: options.survival_time_wiggle_penalty_order,
            double_penalty: options.survival_time_wiggle_double_penalty.then_some(true),
        });
    let config = ModelConfig {
        model_family: table.family.clone(),
        pgs_basis_config: SmoothConfig {
            num_centers: args.pgs_centers,
        },
        pcs: PcSmoothConfig::for_model(&table.family, table.num_pcs, table.rows()),
        covariates: table.covariates.clone(),
        latent_law,
        survival: SurvivalModelConfig {
            baseline_knots: options.survival_baseline_knots,
            baseline_degree: options.survival_baseline_degree,
            time_wiggle,
        },
    };
    let model = train_model(&table, &config)?;
    if survival && let Some(obstacle) = model.absolute_risk_obstacle() {
        eprintln!("Warning: this model predicts net risk only, not absolute risk: {obstacle}");
    }
    let path = output.to_str().ok_or("--out is not valid Unicode")?;
    model.save(path)?;
    println!("{path}");
    Ok(())
}

fn run_infer(args: InferArgs) -> CliResult {
    let output = calibration_output(args.out.as_deref(), "predictions.tsv")?;
    let model = TrainedModel::load(&args.model)?;
    let table = load_prediction_table(&args.table, &model)?;
    eprintln!("Predicting {} samples", table.sample_ids.len());
    match &model.config.model_family {
        ModelFamily::Gam(_) => {
            let prediction = model.predict(&table)?;
            write_atomically(&output, |writer| {
                write_predictions(writer, &table.sample_ids, &prediction)
            })?;
        }
        ModelFamily::Survival => {
            let prediction = model.predict_survival(&table)?;
            if let Some(obstacle) = model.absolute_risk_obstacle() {
                eprintln!(
                    "Warning: absolute_risk is NA; net_risk assumes that the competing event cannot occur: \
                     {obstacle}"
                );
            }
            write_atomically(&output, |writer| {
                write_survival_predictions(writer, &table, &prediction)
            })?;
        }
    }
    println!("{}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use clap::error::ErrorKind;

    fn refusal(args: &[&str]) -> ErrorKind {
        match Cli::try_parse_from(args) {
            Ok(_) => panic!("{args:?} was accepted"),
            Err(err) => {
                assert_eq!(err.exit_code(), 2, "{args:?}");
                err.kind()
            }
        }
    }

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn values_out_of_range_are_usage_errors() {
        let fit = ["gnomon", "fit", "cohort", "--components", "4"];
        for extra in [
            &["--maf", "0.6"][..],
            &["--geno", "1.1"],
            &["--mind", "NaN"],
            &["--ld", "--sites-window", "4"],
            &["--build", "36"],
            &["--out", "results/"],
        ] {
            assert_eq!(
                refusal(&[&fit[..], extra].concat()),
                ErrorKind::ValueValidation
            );
        }
        assert_eq!(
            refusal(&[&fit[..], &["--sites-window", "5"]].concat()),
            ErrorKind::MissingRequiredArgument
        );
    }

    /// Without the option that enables it, a setting would be ignored in silence.
    #[test]
    fn a_time_wiggle_setting_needs_the_time_wiggle() {
        assert_eq!(
            refusal(&[
                "gnomon",
                "train",
                "t.tsv",
                "--num-pcs",
                "2",
                "--survival-time-wiggle-knots",
                "5",
            ]),
            ErrorKind::MissingRequiredArgument
        );
    }
}
