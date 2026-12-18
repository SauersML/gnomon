//! The formats of genotype files, and the conversion of consumer (DTC) text files, and of a VCF or BCF whose
//! calls are placed on a reference panel, to PLINK filesets. A reference genome is downloaded on first use.

use convert_genome::conversion::{
    DEFAULT_MAX_PARSE_ERROR_RATIO, DEFAULT_MIN_BUILD_CONFIDENCE, DEFAULT_MIN_EMITTED_VARIANTS,
};
use convert_genome::dtc::{self, Allele, ReadError, parse_genotype};
use convert_genome::input::InputFormat as ConvertInputFormat;
use convert_genome::inference::UnclearBuild;
use convert_genome::reference::ParBoundaries;
use convert_genome::smart_reader::open_input;
use convert_genome::{ConversionConfig, OutputFormat, convert_dtc_file};

use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zip::ZipArchive;
use zip::result::ZipError;

use super::conversions::{Conversion, stem_of, version_of};
use crate::assembly::GenomeBuild;
use crate::calls::Chrom;
use crate::files::is_remote_path;
use crate::filters::FailedFilters;
use crate::reader::object::Object;
use crate::reader::stream::{Bytes, InflatedStream};
use crate::reader::{BLOCKS_PER_WORKER, VariantFile};
use crate::terms::{Sex, SexInferenceError, infer_first_sample_sex};

/// Where each reference genome can be downloaded, as plain FASTA or as BGZF or gzip, the most reliable first.
const GRCH37_SOURCES: &[&str] = &[
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/human_g1k_v37.fasta.gz",
    "https://storage.googleapis.com/hail-common/references/human_g1k_v37.fasta.gz",
    "https://ilmn-dragen-giab-samples.s3.amazonaws.com/FASTA/GRCh37.fa",
];

const GRCH38_SOURCES: &[&str] = &[
    "https://ftp.ensembl.org/pub/current_fasta/homo_sapiens/dna_index/Homo_sapiens.GRCh38.dna.toplevel.fa.gz",
    "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/latest/hg38.fa.gz",
    "https://ilmn-dragen-giab-samples.s3.amazonaws.com/FASTA/hg38.fa",
];

/// Supported input formats for genotype data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    /// PLINK binary format (.bed/.bim/.fam)
    Plink,
    /// Variant Call Format text (.vcf, .vcf.gz)
    Vcf,
    /// Binary Call Format (.bcf)
    Bcf,
    /// Direct-to-consumer text format (23andMe, AncestryDNA, etc.)
    Dtc,
}

fn to_convert_sex(sex: Sex) -> convert_genome::cli::Sex {
    match sex {
        Sex::Male => convert_genome::cli::Sex::Male,
        Sex::Female => convert_genome::cli::Sex::Female,
        Sex::Unknown => convert_genome::cli::Sex::Unknown,
    }
}

/// How the name of a consumer (DTC) text file ends. A ZIP archive of one such file is read too.
const CONSUMER_TEXT: [&str; 4] = [".txt", ".csv", ".txt.gz", ".csv.gz"];

/// The path of a VCF, BCF or consumer file without the extension of its format.
pub fn without_format_extension(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let lower = name.to_ascii_lowercase();
    [".vcf.bgz", ".vcf.gz", ".bcf.bgz", ".bcf.gz", ".vcf", ".bcf", ".zip"]
        .iter()
        .chain(&CONSUMER_TEXT)
        .find(|extension| lower.ends_with(**extension) && lower.len() > extension.len())
        .map_or_else(
            || path.to_path_buf(),
            |extension| path.with_file_name(&name[..name.len() - extension.len()]),
        )
}

/// The format of the genotypes at `path`, or an error that names the formats there are.
pub fn require_input_format(path: &Path) -> Result<InputFormat, String> {
    detect_input_format(path).ok_or_else(|| {
        format!(
            "Could not determine input format for '{}'. Expected PLINK (.bed/.bim/.fam or .pgen/.pvar/.psam), VCF (.vcf, .vcf.gz), BCF (.bcf), or consumer (DTC) text (.txt or .csv, also as .gz or .zip).",
            path.display()
        )
    })
}

/// Detects the input format based on file extension.
///
/// Returns `None` if the format cannot be determined.
pub fn detect_input_format(path: &Path) -> Option<InputFormat> {
    let path_str = path.to_string_lossy().to_lowercase();

    // Check for PLINK format (by extension or existence of the fileset).
    // `.pgen` is PLINK 2's genotype table and is read through the same path.
    if path_str.ends_with(".bed") || path_str.ends_with(".pgen") {
        return Some(InputFormat::Plink);
    }

    // Remote PLINK directories cannot be inspected with `Path::exists`. The score
    // resolver validates every discovered bed/bim/fam or pgen/pvar/psam triad after
    // format dispatch, so a GCS directory is unambiguously the multi-fileset PLINK
    // form accepted by `gnomon score`.
    if path_str.starts_with("gs://") && (path_str.ends_with('/') || path_str.ends_with("/*")) {
        return Some(InputFormat::Plink);
    }

    // Check for DTC text format (must check before PLINK prefix detection)
    if path_str.ends_with(".zip") || CONSUMER_TEXT.iter().any(|extension| path_str.ends_with(extension)) {
        return Some(InputFormat::Dtc);
    }

    // Check if it's a prefix pointing to a PLINK fileset, of either version.
    let is_vcf = [".vcf", ".vcf.gz", ".vcf.bgz"].iter().any(|extension| path_str.ends_with(extension));
    if !is_vcf && !path_str.ends_with(".bcf") {
        // Not `with_extension`: a prefix may carry dots of its own
        // (`acaf_threshold.chr22`), which that would truncate.
        let stem =
            crate::score::filesets::strip_fileset_extension(&path.to_string_lossy()).to_string();
        let exists = |ext: &str| Path::new(&format!("{stem}.{ext}")).exists();
        if (exists("bed") && exists("bim") && exists("fam"))
            || (exists("pgen") && exists("pvar") && exists("psam"))
        {
            return Some(InputFormat::Plink);
        }
    }

    // Check for VCF format
    if is_vcf {
        return Some(InputFormat::Vcf);
    }

    // Check for BCF format
    if path_str.ends_with(".bcf") {
        return Some(InputFormat::Bcf);
    }

    // A directory holds PLINK filesets, or the VCF and BCF parts of one cohort.
    if path.is_dir() {
        let holds_filesets = fs::read_dir(path).ok()?.flatten().any(|entry| {
            let entry = entry.path();
            entry.extension().is_some_and(|extension| extension == "bed" || extension == "pgen")
        });
        return Some(if !holds_filesets && crate::files::list_variant_paths(path).is_ok() {
            InputFormat::Vcf
        } else {
            InputFormat::Plink
        });
    }

    None
}

/// Returns the gnomon cache directory (~/.gnomon or fallback to current dir)
fn get_gnomon_cache_dir() -> PathBuf {
    dirs::home_dir()
        .map(|h| h.join(".gnomon"))
        .unwrap_or_else(|| PathBuf::from(".gnomon"))
}

/// The reference genome of `build` as a FASTA file, downloaded on first use.
fn ensure_reference_genome(build: GenomeBuild) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let sources = match build {
        GenomeBuild::Grch37 => GRCH37_SOURCES,
        GenomeBuild::Grch38 => GRCH38_SOURCES,
    };
    let name = build.name();
    let reference = get_gnomon_cache_dir().join("refs").join(format!("{name}.fa"));
    if reference.exists() {
        eprintln!("> Using cached reference genome: {}", reference.display());
        return Ok(reference);
    }
    for url in sources {
        eprintln!("> Downloading the {name} reference genome, about 900 MB, from {url}");
        match write_genome(Object::streamed(url), &reference) {
            Ok(()) => {
                eprintln!("\r> Reference genome cached at: {}", reference.display());
                return Ok(reference);
            }
            Err(error) => eprintln!("\r> Warning: this source failed: {error}"),
        }
    }
    let count = sources.len();
    Err(format!("The {name} reference genome could not be downloaded from any of {count} servers. Run again with a network connection, or name a FASTA file of it with --reference.").into())
}

/// Writes the text of `genome` to `reference`, which appears only once it is whole. A BGZF file cut between two
/// blocks, which still decompresses cleanly, is refused by its missing end-of-file block.
fn write_genome(genome: Object, reference: &Path) -> io::Result<()> {
    /// How much text there is about, which no server says of a compressed file.
    const GENOME_BYTES: u64 = 3_200_000_000;
    let mut stream = InflatedStream::whole(Arc::new(genome))?;
    let blocks = rayon::current_num_threads().max(1) * BLOCKS_PER_WORKER;
    crate::output::write_atomically(reference, |writer| {
        let (mut text, mut written, mut told) = (Bytes::default(), 0, 0);
        while stream.fill(&mut text, blocks)? {
            if written == 0 && text.filled().first().is_some_and(|&first| first != b'>') {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "what the server sent is not a FASTA file"));
            }
            writer.write_all(text.filled())?;
            written += text.filled().len() as u64;
            text.clear();
            let percent = (100 * written / GENOME_BYTES).min(99);
            if percent >= told + 5 {
                eprint!("\r> Downloading... {percent}%");
                told = percent;
            }
        }
        match written {
            0 => Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the server sent an empty file")),
            _ => Ok(()),
        }
    })
}

/// Says what a conversion of the same input depends on: the converter, the build, the sex, and the panel and
/// the reference, where one replaced under its old name is another one. Without a stated build the input's
/// own is found and lifted to GRCh38; `GRCh38` takes the positions as they are. The calls of records that
/// failed a filter count or are missing. The sex goes into the .fam, and when the converter lifts, it also
/// leaves out a woman's Y records. The version is raised whenever the converter's output changes.
fn said_of(options: &ConvertOptions<'_>) -> io::Result<String> {
    let ConvertOptions { reference, build, panel, sex, set_failed_calls_missing, cache_root: _ } = *options;
    let file = |path: Option<&Path>| path.map(|path| Ok::<_, io::Error>((path.display().to_string(), version_of(path)?))).transpose();
    Ok(format!("v10 {build:?} {sex:?} {set_failed_calls_missing} {:?} {:?}", file(panel)?, file(reference)?))
}

/// Runs the converter. An input whose build it cannot tell, or that it cannot lift, stops, naming the
/// options that help.
fn run_converter(config: ConversionConfig) -> Result<(), Box<dyn Error + Send + Sync>> {
    match convert_dtc_file(config) {
        Ok(_) => Ok(()),
        Err(error) if error.is::<UnclearBuild>() => Err(format!(
            "{error} Use --build GRCh37 or --build GRCh38. The positions then stay as they are, so score files and models have to be on that build too."
        )
        .into()),
        Err(error) if error.to_string().starts_with("cannot lift the input from") => {
            // Past the semicolon it names an option of its own.
            let message = error.to_string();
            let problem = message.split(';').next().unwrap_or_default();
            Err(format!(
                "The converter {problem}: {}. Run again with a network connection, or add --build with the build that the file is on. The positions then stay as they are, so score files and models have to be on that build too.",
                error.root_cause()
            )
            .into())
        }
        Err(error) if error.to_string().contains("does not name its homozygous reference sites") => Err(format!(
            "{error} For a file on GRCh37, add --build GRCh37, with a --panel and score files on GRCh37 too."
        )
        .into()),
        Err(error) => Err(error.into()),
    }
}

/// The report the converter writes beside its files.
#[derive(serde::Deserialize)]
struct ConversionReport {
    statistics: ConvertedRecords,
    sample: ConvertedSample,
}

/// What it says of the person.
#[derive(serde::Deserialize)]
struct ConvertedSample {
    /// `male`, `female` or `indeterminate`.
    sex: String,
}

/// What it counts of a file's records.
#[derive(serde::Deserialize)]
struct ConvertedRecords {
    /// Those that could be read.
    total_records: u64,
    parse_errors: u64,
    calls_without_reads: u64,
    #[serde(flatten)]
    failed: FailedFilters,
}

/// Says what a conversion left out, from its report: the records that it could not read, the calls
/// that the file has no data for and, of a VCF or BCF, how many records failed a filter. Unless the sex
/// was `stated`, it also says whether the calls tell it, and not what they tell.
fn report_conversion(conversion: &Path, missing: bool, stated: bool) -> Result<(), Box<dyn Error + Send + Sync>> {
    let path = conversion.join("genotypes_report.json");
    let ConversionReport { statistics: records, sample } = fs::read(&path)
        .map_err(|err| err.to_string())
        .and_then(|report| serde_json::from_slice(&report).map_err(|err| err.to_string()))
        .map_err(|reason| format!("The conversion report '{}' cannot be read: {reason}", path.display()))?;
    if records.parse_errors > 0 {
        let all = records.total_records + records.parse_errors;
        eprintln!("> Warning: {} of {all} record(s) of the input could not be read and are left out.", records.parse_errors);
    }
    if records.calls_without_reads > 0 {
        eprintln!(
            "> Warning: {} record(s) of the input have no call, because the file has no data for them: a DP of 0, or a GP of zeros alone.",
            records.calls_without_reads
        );
    }
    records.failed.report("converted", missing);
    if stated {
        return Ok(());
    }
    if sample.sex == "indeterminate" {
        eprintln!(
            "> Warning: the input does not tell the sample's sex, and the converted .fam says unknown. Only weights on X and Y can feel it: calls there count as they are written, even a heterozygous one on a man's X, or one on a woman's Y. `gnomon score --inferred-sex` states the sex."
        );
    } else {
        eprintln!("> Inferred the sample's sex from the input; the converted .fam has it.");
    }
    Ok(())
}

/// Writes the text file in the ZIP `archive` to `unpacked`. The converter reads archives too, but only
/// the first file of each, so one with a file for every chromosome would lose the others.
fn unpack_consumer_file(archive: &Path, unpacked: &Path) -> Result<(), String> {
    let refused = |why: String| {
        format!("'{}' {why}. Unpack it and give gnomon the text file with the genotypes.", archive.display())
    };
    let damaged = |err: ZipError| match err {
        // A password, or a compression that is not known here.
        ZipError::UnsupportedArchive(why) => refused(format!("cannot be read ({why})")),
        _ => format!("'{}' could not be unpacked ({err}). Copy it again from its source.", archive.display()),
    };
    let mut files = File::open(archive).map_err(ZipError::from).and_then(ZipArchive::new).map_err(damaged)?;
    // macOS adds a folder of its own.
    let names: Vec<String> = files
        .file_names()
        .filter(|name| !name.ends_with('/') && !name.starts_with("__MACOSX/"))
        .map(str::to_string)
        .collect();
    let [name] = &names[..] else {
        return Err(refused(format!("holds {} files, and only an archive of one is read", names.len())));
    };
    let lower = name.to_ascii_lowercase();
    if !CONSUMER_TEXT.iter().any(|extension| lower.ends_with(extension)) {
        return Err(refused(format!("holds '{name}', which is not a .txt or .csv file")));
    }
    let mut text = files.by_name(name).map_err(damaged)?;
    let copied = File::create(unpacked).and_then(|mut file| io::copy(&mut text, &mut file));
    copied.map(|_| ()).map_err(|err| damaged(err.into()))
}

/// The sex that the calls of the first sample at `path` tell. Without autosomes they do not tell it.
fn called_sex(path: &Path, build: Option<GenomeBuild>, failed_missing: bool) -> Result<Sex, SexInferenceError> {
    match infer_first_sample_sex(path, build, failed_missing) {
        Err(SexInferenceError::NoAutosomes) => Ok(Sex::Unknown),
        sex => Ok(sex?.unwrap_or(Sex::Unknown)),
    }
}

/// The sex that the calls of a consumer file tell, by the rules for every other input. They need no
/// reference allele, only whether a person's two are alike, so the calls are read as a PLINK fileset
/// of made-up alleles, which is written into the new directory `scratch` and removed again.
fn consumer_sex(
    input: &Path,
    build: Option<GenomeBuild>,
    scratch: &Path,
) -> Result<Sex, Box<dyn Error + Send + Sync>> {
    fs::create_dir(scratch)?;
    let sex = (|| -> Result<Sex, Box<dyn Error + Send + Sync>> {
        let calls = scratch.join("calls.bed");
        let mut bim = BufWriter::new(File::create(calls.with_extension("bim"))?);
        let mut bed = BufWriter::new(File::create(&calls)?);
        fs::write(calls.with_extension("fam"), "0 sample 0 0 0 -9\n")?;
        bed.write_all(&[0x6c, 0x1b, 0x01])?;
        for record in dtc::Reader::new(open_input(input)?) {
            let record = match record {
                Ok(record) => record,
                Err(error) if error.is_read_failure() => return Err(error.into()),
                // The conversion counts the lines that it cannot read.
                Err(_) => continue,
            };
            let label = record.chromosome.trim();
            if Chrom::parse(label).number().is_none() {
                continue;
            }
            let code = match &parse_genotype(&record.genotype)[..] {
                [Allele::Missing] | [Allele::Missing, _] | [_, Allele::Missing] => 0b01,
                [_] => 0b00,
                [one, other] => if one == other { 0b00 } else { 0b10 },
                _ => 0b01,
            };
            writeln!(bim, "{label}\t.\t0\t{}\tA\tG", record.position)?;
            bed.write_all(&[code])?;
        }
        bim.flush()?;
        bed.flush()?;
        Ok(called_sex(&calls, build, false)?)
    })();
    fs::remove_dir_all(scratch)?;
    sex
}

/// How to convert a genotype file.
#[derive(Debug, Default, Clone, Copy)]
pub struct ConvertOptions<'a> {
    /// The genome FASTA for a DTC file or a panel. Without one the converter downloads it.
    pub reference: Option<&'a Path>,
    /// The genome build to write, GRCh38 when none is given.
    pub build: Option<GenomeBuild>,
    /// The VCF of a reference panel to place SNV calls on. One that fits none of its site's alleles
    /// is left missing.
    pub panel: Option<&'a Path>,
    /// The sample's sex, when it is known. Without it, it is inferred from the whole file.
    pub sex: Option<Sex>,
    /// Leave the calls of VCF and BCF records missing that failed a filter.
    pub set_failed_calls_missing: bool,
    /// Where the conversions go. Without one they stay beside the input.
    pub cache_root: Option<&'a Path>,
}

impl ConvertOptions<'_> {
    /// The build that the converted positions are on.
    fn target(&self) -> GenomeBuild {
        self.build.unwrap_or(GenomeBuild::Grch38)
    }
}

/// The prefix of the PLINK fileset at `input`, or of the one that its VCF, BCF or DTC file is converted to.
pub fn ensure_plink_format(input: &Path, options: &ConvertOptions<'_>) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let format = match require_input_format(input)? {
        InputFormat::Plink => return Ok(input.to_path_buf()),
        InputFormat::Vcf => ConvertInputFormat::Vcf,
        InputFormat::Bcf => ConvertInputFormat::Bcf,
        InputFormat::Dtc => ConvertInputFormat::Dtc,
    };
    if is_remote_path(input) {
        return Err(format!("'{}' has to be converted first, which takes a local file. Download it and name the copy.", input.display()).into());
    }
    let of_consumer = format == ConvertInputFormat::Dtc;
    // A conversion writes one genome, so a cohort would be merged into one sample.
    let samples = if of_consumer { 1 } else { VariantFile::open(input)?.sample_names().len() };
    if samples > 1 {
        return Err(format!(
            "'{}' has {samples} samples, but converting a VCF or BCF writes a single-sample genome and would merge them. Score it without --panel, which reads the file as it is.",
            input.display()
        )
        .into());
    }
    // A consumer file has no filters.
    let options = ConvertOptions { set_failed_calls_missing: options.set_failed_calls_missing && !of_consumer, ..*options };
    let conversion = Conversion::of(input, &said_of(&options)?, options.cache_root)?;
    let folder = conversion.folder();
    if conversion.exists() {
        eprintln!("> Using cached PLINK conversion from '{}'", folder.display());
    } else {
        eprintln!("> Converting {} to PLINK format on {}...", input.display(), options.target());
        conversion.make(|folder| convert(input, format, &options, folder))?;
        eprintln!("> Conversion complete. Cache stored at '{}'", folder.display());
    }
    report_conversion(&folder, options.set_failed_calls_missing, options.sex.is_some())?;
    Ok(folder.join("genotypes"))
}

/// Converts the one genome of `input` to the PLINK fileset `genotypes` in `folder`.
fn convert(
    input: &Path,
    format: ConvertInputFormat,
    options: &ConvertOptions<'_>,
    folder: &Path,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let ConvertOptions { reference, build, panel, sex, set_failed_calls_missing, cache_root: _ } = *options;
    let of_consumer = format == ConvertInputFormat::Dtc;
    let zipped = of_consumer && input.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("zip"));
    let unpacked = zipped.then(|| folder.join("unpacked"));
    if let Some(unpacked) = &unpacked {
        unpack_consumer_file(input, unpacked)?;
    }
    let file = unpacked.as_deref().unwrap_or(input);
    // Read before a genome is downloaded, which a file that is refused does not need.
    let sex = match sex {
        Some(sex) => Ok(sex),
        None if of_consumer => consumer_sex(file, build, &folder.join("sex")),
        None => called_sex(file, build, set_failed_calls_missing).map_err(Into::into),
    };
    let sex = sex.map_err(|err| format!("The sex of the sample in '{}' could not be read: {err}", input.display()))?;
    let genome = match (reference, build) {
        (Some(path), _) => Some(path.to_path_buf()),
        // The converter would take UCSC's hg19 by itself, whose mitochondrion is an older sequence, and leave
        // out every call on MT.
        (None, Some(GenomeBuild::Grch37)) => Some(ensure_reference_genome(GenomeBuild::Grch37)?),
        (None, _) if of_consumer => Some(ensure_reference_genome(GenomeBuild::Grch38)?),
        // It needs one for a panel, and downloads GRCh38's then.
        (None, _) => None,
    };
    let origin = |path: &Path| path.display().to_string();
    let assembly = options.target().name();
    run_converter(ConversionConfig {
        input: file.to_path_buf(),
        input_format: format,
        input_origin: origin(input),
        reference_origin: genome.as_deref().map(origin),
        reference_fasta: genome,
        reference_fai: None,
        reference_fai_origin: None,
        output: folder.join("genotypes"),
        output_dir: None,
        output_format: OutputFormat::Plink,
        sample_id: if of_consumer { stem_of(input) } else { "sample".to_string() },
        assembly: assembly.to_string(),
        input_build: build.map(|build| build.name().to_string()),
        include_reference_sites: true,
        set_failed_calls_missing,
        sex: Some(to_convert_sex(sex)),
        // A man has two copies of the pseudoautosomal regions of X.
        par_boundaries: if of_consumer { ParBoundaries::new(assembly) } else { None },
        standardize: false,
        panel: panel.map(Path::to_path_buf),
        // They reject a conversion that produces almost nothing, cannot tell the source's build, or fails to
        // read much of its input. The converter owns these limits, so its defaults hold here.
        min_emitted_variants: DEFAULT_MIN_EMITTED_VARIANTS,
        min_build_confidence: DEFAULT_MIN_BUILD_CONFIDENCE,
        max_parse_error_ratio: DEFAULT_MAX_PARSE_ERROR_RATIO,
    })?;
    if let Some(unpacked) = &unpacked {
        fs::remove_file(unpacked)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::bgzf::{EOF_BLOCK, compress};
    use std::path::Path;

    /// Without its last, empty block every record left in the file still reads well, so the
    /// converter would write a genome that ends early.
    #[test]
    fn a_vcf_cut_between_two_blocks_is_not_converted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cut.vcf.gz");
        let text = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tperson\n\
                    1\t1000\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n";
        let compressed = compress(text.as_bytes(), 1000);
        fs::write(&path, &compressed[..compressed.len() - EOF_BLOCK.len()]).unwrap();
        let refused = ensure_plink_format(&path, &ConvertOptions::default()).unwrap_err().to_string();
        assert!(refused.contains("cut.vcf.gz' is truncated"), "{refused}");
    }

    /// X reaches past its end in GRCh37 and Y past its end in GRCh38, so the calls are on neither build.
    /// The sex cannot be read then, and the conversion ends instead of going on with an unknown one.
    #[test]
    fn a_sex_that_cannot_be_read_ends_a_conversion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.vcf");
        let text = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tperson\n\
                    1\t1000\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n\
                    X\t155900000\t.\tA\tG\t.\tPASS\t.\tGT\t1/1\n\
                    Y\t59000000\t.\tA\tG\t.\tPASS\t.\tGT\t1/1\n";
        fs::write(&path, text).unwrap();
        let refused = ensure_plink_format(&path, &ConvertOptions::default()).unwrap_err().to_string();
        assert!(refused.contains("sample.vcf") && refused.contains("the genome build is not clear"), "{refused}");
    }

    /// Converting writes one genome, so a two-sample VCF or BCF must fail loudly
    /// with its sample count instead of being merged into one sample.
    #[test]
    fn multi_sample_conversion_is_refused() {
        use noodles_vcf::variant::io::Write as _;

        let dir = tempfile::tempdir().unwrap();
        let vcf_path = dir.path().join("cohort.vcf");
        std::fs::write(
            &vcf_path,
            "##fileformat=VCFv4.2\n\
             ##contig=<ID=1>\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n\
             1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\t1/1\n",
        )
        .unwrap();
        let bcf_path = dir.path().join("cohort.bcf");
        let mut reader = noodles_vcf::io::Reader::new(std::io::BufReader::new(
            std::fs::File::open(&vcf_path).unwrap(),
        ));
        let header = reader.read_header().unwrap();
        let mut writer = noodles_bcf::io::Writer::new(std::fs::File::create(&bcf_path).unwrap());
        writer.write_header(&header).unwrap();
        let mut record = noodles_vcf::variant::RecordBuf::default();
        while reader.read_record_buf(&header, &mut record).unwrap() != 0 {
            writer.write_variant_record(&header, &record).unwrap();
        }
        writer.try_finish().unwrap();

        // Imputation servers declare GP with a count other than the one VCF 4.3 reserves.
        let imputed_path = dir.path().join("imputed.vcf.gz");
        let imputed = std::fs::read_to_string(&vcf_path).unwrap().replace(
            "##fileformat=VCFv4.2\n",
            "##fileformat=VCFv4.3\n##FORMAT=<ID=GP,Number=.,Type=Float,Description=\"Probabilities\">\n",
        );
        std::fs::write(&imputed_path, compress(imputed.as_bytes(), 100)).unwrap();

        for path in [&vcf_path, &bcf_path, &imputed_path] {
            let error = ensure_plink_format(path, &ConvertOptions::default())
                .expect_err("a two-sample input must be refused")
                .to_string();
            assert!(
                error.contains("has 2 samples"),
                "{}: {error}",
                path.display()
            );
        }
    }

    /// A call at a panel site is placed on the panel's alleles as it stands or left
    /// missing. A C is not the panel's G because its complement is, whether G is the
    /// panel's only ALT there or C has a record of its own beside it.
    #[test]
    fn a_panel_never_moves_a_call_onto_another_allele() {
        let dir = tempfile::tempdir().unwrap();
        let header = "##fileformat=VCFv4.2\n\
             ##contig=<ID=1,length=248956422>\n\
             ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"ALT count\">\n\
             ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n";
        let panel = dir.path().join("panel.vcf");
        let sites = [(100, "G"), (200, "C"), (200, "G"), (300, "G")];
        let rows: String = sites
            .iter()
            .map(|(pos, alt)| format!("1\t{pos}\t.\tA\t{alt}\t.\tPASS\tAC=20;AN=100\tGT\t0/0\n"))
            .collect();
        fs::write(&panel, format!("{header}{rows}")).unwrap();
        let sample = dir.path().join("sample.vcf");
        let calls = [(100, "C", "0/1"), (200, "C", "0/1"), (300, "G", "1/1")];
        // A conversion of fewer than a thousand variants is refused.
        let filler = (0..1500).map(|index| (1_000 + 10 * index, "G", "0/1"));
        let rows: String = calls
            .into_iter()
            .chain(filler)
            .map(|(pos, alt, gt)| format!("1\t{pos}\t.\tA\t{alt}\t.\tPASS\t.\tGT\t{gt}\n"))
            .collect();
        fs::write(&sample, format!("{header}{rows}")).unwrap();
        // Given a reference, the conversion downloads none.
        let reference = dir.path().join("reference.fa");
        fs::write(&reference, format!(">1\n{}\n", "A".repeat(20_000))).unwrap();

        let options = ConvertOptions {
            reference: Some(&reference),
            build: Some(GenomeBuild::Grch38),
            panel: Some(&panel),
            sex: Some(Sex::Unknown),
            ..ConvertOptions::default()
        };
        let prefix = ensure_plink_format(&sample, &options).expect("conversion");

        // Each `.bim` row ends in REF and ALT; one person's call is the low two bits
        // of its `.bed` byte: 1 is missing, 2 one copy of ALT and 3 two.
        let bim = fs::read_to_string(prefix.with_extension("bim")).unwrap();
        let bed = fs::read(prefix.with_extension("bed")).unwrap();
        let converted: Vec<(&str, &str, &str, u8)> = bim
            .lines()
            .zip(&bed[3..])
            .take(4)
            .map(|(row, byte)| {
                let fields: Vec<&str> = row.split('\t').collect();
                (fields[3], fields[4], fields[5], byte & 3)
            })
            .collect();
        assert_eq!(
            converted,
            [
                ("100", "A", "G", 1),
                ("200", "A", "C", 2),
                ("300", "A", "G", 3),
                ("1000", "A", "G", 2),
            ]
        );
    }

    #[test]
    fn a_genome_is_written_whole_or_not_at_all() {
        let dir = tempfile::tempdir().unwrap();
        // Several 64 KiB BGZF blocks, as in Ensembl's indexed references.
        let text: String = (0..3000)
            .map(|i| format!(">seq{i}\n{}\n", "ACGT".repeat(15)))
            .collect();
        let mut bgzf = noodles_bgzf::io::Writer::new(Vec::new());
        bgzf.write_all(text.as_bytes()).unwrap();
        let bgzf = bgzf.finish().unwrap();
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gzip.write_all(text.as_bytes()).unwrap();
        let gzip = gzip.finish().unwrap();
        // Without its end-of-file block, every remaining block still decompresses cleanly.
        let cut = &bgzf[..bgzf.len() - EOF_BLOCK.len()];
        let genomes: [(&str, &[u8], bool); 6] = [
            ("bgzf", &bgzf, true),
            ("gzip", &gzip, true),
            ("plain", text.as_bytes(), true),
            ("cut", cut, false),
            ("page", b"<html>", false),
            ("empty", b"", false),
        ];
        for (name, genome, whole) in genomes {
            let source = dir.path().join(name);
            fs::write(&source, genome).unwrap();
            let reference = dir.path().join(format!("{name}.fa"));
            let written = write_genome(Object::open(&source).unwrap(), &reference);
            assert_eq!(written.is_ok(), whole, "{name}: {written:?}");
            assert_eq!(fs::read_to_string(&reference).ok(), whole.then(|| text.clone()), "{name}");
        }
    }

    #[test]
    fn test_detect_plink_bed() {
        assert_eq!(
            detect_input_format(Path::new("/path/to/data.bed")),
            Some(InputFormat::Plink)
        );
    }

    #[test]
    fn test_detect_remote_plink_directory() {
        assert_eq!(
            detect_input_format(Path::new("gs://bucket/callset/pgen/")),
            Some(InputFormat::Plink)
        );
        assert_eq!(
            detect_input_format(Path::new("gs://bucket/callset/pgen/*")),
            Some(InputFormat::Plink)
        );
    }

    #[test]
    fn test_detect_vcf() {
        assert_eq!(
            detect_input_format(Path::new("/path/to/data.vcf")),
            Some(InputFormat::Vcf)
        );
        assert_eq!(
            detect_input_format(Path::new("/path/to/data.vcf.gz")),
            Some(InputFormat::Vcf)
        );
    }

    #[test]
    fn test_detect_bcf() {
        assert_eq!(
            detect_input_format(Path::new("/path/to/data.bcf")),
            Some(InputFormat::Bcf)
        );
    }

    #[test]
    fn test_detect_dtc_txt() {
        assert_eq!(
            detect_input_format(Path::new("/path/to/23andme_data.txt")),
            Some(InputFormat::Dtc)
        );
        assert_eq!(
            detect_input_format(Path::new("/path/to/ancestry_data.csv")),
            Some(InputFormat::Dtc)
        );
        for packed in ["person.txt.gz", "person.CSV.gz", "person.zip"] {
            assert_eq!(detect_input_format(Path::new(packed)), Some(InputFormat::Dtc), "{packed}");
            assert_eq!(stem_of(Path::new(packed)), "person");
        }
    }

    #[test]
    fn a_zip_is_read_when_it_holds_one_consumer_text_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (archive, unpacked) = (dir.path().join("person.zip"), dir.path().join("unpacked"));
        let unpack = |names: &[&str], kept: usize| {
            let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
            for name in names {
                writer.start_file(*name, Default::default()).expect("entry");
                writer.write_all(name.as_bytes()).expect("text");
            }
            let bytes = writer.finish().expect("archive").into_inner();
            fs::write(&archive, &bytes[..bytes.len() / kept]).expect("write");
            unpack_consumer_file(&archive, &unpacked)
        };
        unpack(&["__MACOSX/raw/._genome.txt", "raw/", "raw/genome.txt"], 1).expect("one file");
        assert_eq!(fs::read_to_string(&unpacked).expect("text"), "raw/genome.txt");

        for (names, kept, expected) in [
            (&["chr1.txt", "chr2.txt"][..], 1, "holds 2 files"),
            (&["person.vcf"], 1, "holds 'person.vcf', which is not a .txt or .csv file"),
            (&["raw/"], 1, "holds 0 files"),
            (&["genome.txt"], 2, "could not be unpacked"),
        ] {
            let message = unpack(names, kept).expect_err(expected);
            assert!(message.contains(expected), "{message}");
        }

        // Another copy of an archive with a password would not help.
        unpack(&["genome.txt"], 1).expect("one file");
        let mut bytes = fs::read(&archive).expect("read");
        let entry = bytes.windows(4).position(|at| at == b"PK\x01\x02").expect("entry");
        bytes[entry + 8] |= 1;
        fs::write(&archive, bytes).expect("write");
        let message = unpack_consumer_file(&archive, &unpacked).expect_err("password");
        assert!(message.contains("Password") && message.contains("Unpack it"), "{message}");
    }

    #[test]
    fn a_panel_or_reference_replaced_under_its_name_is_another_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("panel.vcf");
        fs::write(&file, b"one").expect("write");
        let fingerprints = || [(Some(&*file), None), (None, Some(&*file))]
            .map(|(panel, reference)| said_of(&ConvertOptions { panel, reference, ..ConvertOptions::default() }).expect("read"));
        let before = fingerprints();
        assert_eq!(before, fingerprints());
        assert_ne!(before[0], before[1]);
        fs::write(&file, b"another").expect("write");
        let after = fingerprints();
        assert!(before[0] != after[0] && before[1] != after[1]);
    }

    #[test]
    fn a_stated_build_or_sex_is_another_conversion_than_the_one_found_in_the_input() {
        let said = |options: ConvertOptions<'_>| said_of(&options).expect("no file is read");
        let stated = |build, sex| said(ConvertOptions { build, sex, ..ConvertOptions::default() });
        let conversions = [
            said(ConvertOptions { set_failed_calls_missing: true, ..ConvertOptions::default() }),
            stated(None, None),
            stated(Some(GenomeBuild::Grch37), None),
            stated(Some(GenomeBuild::Grch38), None),
            stated(None, Some(Sex::Male)),
            stated(None, Some(Sex::Female)),
            stated(None, Some(Sex::Unknown)),
        ];
        let distinct: std::collections::HashSet<&String> = conversions.iter().collect();
        assert_eq!(distinct.len(), conversions.len());
    }

    /// Every call of a consumer file is converted: homozygous reference, heterozygous and
    /// homozygous for the other allele in turn, and one no-call.
    #[test]
    fn a_consumer_files_homozygous_reference_calls_are_converted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (reference, input) = (dir.path().join("ref.fa"), dir.path().join("genome.txt"));
        fs::write(&reference, format!(">chr1\n{}\n", "ACGT".repeat(600))).expect("write");
        let mut text = String::from("rsid\tchromosome\tposition\tallele1\tallele2\n");
        let mut expected = Vec::new();
        for (index, (base, other)) in
            [("A", "G"), ("C", "T"), ("G", "A"), ("T", "C")].into_iter().cycle().take(1801).enumerate()
        {
            let position = index + 1;
            // The .bim alleles, REF first, and the .bed code: 0 is two REF, 2 one, 3 none.
            let (calls, alleles, code) = match index % 3 {
                _ if index == 1800 => (["0", "0"], [base, "0"], 1),
                0 => ([base, base], [base, "0"], 0),
                1 => ([base, other], [base, other], 2),
                _ => ([other, other], [base, other], 3),
            };
            text.push_str(&format!("rs{position}\t1\t{position}\t{}\t{}\n", calls[0], calls[1]));
            expected.push((position.to_string(), alleles.map(String::from), code));
        }
        fs::write(&input, text).expect("write");

        let options = ConvertOptions { reference: Some(&reference), build: Some(GenomeBuild::Grch38), ..ConvertOptions::default() };
        let prefix = ensure_plink_format(&input, &options).expect("convert");
        let bim = fs::read_to_string(prefix.with_extension("bim")).expect("read .bim");
        let bed = fs::read(prefix.with_extension("bed")).expect("read .bed");
        let converted: Vec<_> = bim
            .lines()
            .zip(&bed[3..])
            .map(|(row, &code)| {
                let fields: Vec<&str> = row.split_whitespace().collect();
                (fields[3].to_string(), [fields[4], fields[5]].map(String::from), code & 3)
            })
            .collect();
        assert_eq!(converted, expected);
        // Without a call on X or Y the sex is unknown.
        let fam = fs::read_to_string(prefix.with_extension("fam")).expect("read .fam");
        assert_eq!(fam.split_whitespace().nth(4), Some("0"));
    }

    /// A consumer file's sex follows the rules for every other input: calls of a woman, of a man, whose
    /// X is written with one letter or two, and of a file with too few on X and Y to tell.
    #[test]
    fn a_consumer_file_tells_the_sex_that_its_calls_show() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("genome.txt");
        let sex = |on_x: &[&str], on_y: &str, sites: usize| {
            let mut text = String::from("# rsid\tchromosome\tposition\tgenotype\n");
            for index in 0..3_000 {
                text += &format!("rs{index}\t1\t{}\t{}\n", 10_000 + 80_000 * index, ["AG", "CC", "TT"][index % 3]);
            }
            for index in 0..sites {
                text += &format!("x{index}\tX\t{}\t{}\n", 3_000_000 + 500_000 * index, on_x[index % on_x.len()]);
                // A tenth of the probes on Y fails in everybody.
                let call = if index % 10 == 0 { "--" } else { on_y };
                text += &format!("y{index}\tY\t{}\t{call}\n", 3_000_000 + 50_000 * index);
            }
            text += "m1\tMT\t73\tA\nnot a line\n";
            fs::write(&input, text).expect("write");
            let scratch = dir.path().join("sex");
            let sex = consumer_sex(&input, Some(GenomeBuild::Grch37), &scratch).expect("calls");
            assert!(!scratch.exists());
            sex
        };
        assert_eq!(sex(&["AG", "CC", "II"], "--", 300), Sex::Female);
        assert_eq!(sex(&["A", "C"], "G", 300), Sex::Male);
        assert_eq!(sex(&["AA", "DD"], "GG", 300), Sex::Male);
        assert_eq!(sex(&["AA", "CC"], "--", 2), Sex::Unknown);
    }
}
