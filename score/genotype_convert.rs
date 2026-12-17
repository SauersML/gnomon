// ========================================================================================
//
//               VCF/BCF/DTC to PLINK Conversion Module
//
// ========================================================================================
//
// This module provides transparent conversion of VCF/BCF/DTC text files to PLINK format
// for use with the gnomon scoring pipeline. It includes caching to avoid re-conversion
// on repeated runs, and automatic reference genome downloading for DTC files.

use convert_genome::conversion::{
    DEFAULT_MAX_PARSE_ERROR_RATIO, DEFAULT_MIN_BUILD_CONFIDENCE, DEFAULT_MIN_EMITTED_VARIANTS,
};
use convert_genome::dtc::{self, Allele, ReadError, parse_genotype};
use convert_genome::input::InputFormat as ConvertInputFormat;
use convert_genome::inference::UnclearBuild;
use convert_genome::reference::ParBoundaries;
use convert_genome::smart_reader::open_input;
use convert_genome::{ConversionConfig, OutputFormat, convert_dtc_file};

use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use zip::ZipArchive;
use zip::result::ZipError;

use crate::adapt_plink2::GenomeBuild;
use crate::calls::Chrom;
use crate::filters::FailedFilters;
use crate::reader::object::Object;
use crate::reader::stream::{Bytes, InflatedStream};
use crate::reader::{BLOCKS_PER_WORKER, VariantFile};
use crate::terms::{Sex, SexInferenceError, infer_first_sample_sex};

/// Where each reference genome can be downloaded, the most reliable first.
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

/// Ensures a reference genome is available, downloading if necessary.
///
/// Tries multiple mirror URLs with fallback if one fails.
/// Returns the path to the uncompressed reference FASTA file.
fn ensure_reference_genome(build: &str) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let cache_dir = get_gnomon_cache_dir().join("refs");
    fs::create_dir_all(&cache_dir)?;

    let (sources, canonical_filename) =
        if build.contains("37") || build.to_lowercase().contains("hg19") {
            (GRCH37_SOURCES, "human_g1k_v37.fasta")
        } else {
            (GRCH38_SOURCES, "GRCh38_reference.fa")
        };

    let ref_path = cache_dir.join(canonical_filename);
    let fai_path = cache_dir.join(format!("{}.fai", canonical_filename));

    // A cached reference is used only if it was published whole.
    if ref_path.exists() {
        if reference_is_complete(&ref_path)? {
            eprintln!("> Using cached reference genome: {}", ref_path.display());
            return Ok(ref_path);
        }
        eprintln!(
            "> Cached reference genome '{}' is incomplete; downloading it again.",
            ref_path.display()
        );
    }
    // Nothing from an earlier attempt is trusted: an index or completion marker
    // beside an incomplete reference describes different bytes.
    for stale in [
        ref_path.clone(),
        fai_path.clone(),
        completion_marker_path(&ref_path),
    ] {
        match fs::remove_file(&stale) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }

    eprintln!("> Reference genome not found locally.");
    eprintln!("> Downloading {} reference (~900MB)...", build);

    // Runs that start together each download into a directory of their own.
    sweep_abandoned_staging(&cache_dir, &host_key(), process_alive, STAGING_ABANDONED_AFTER);
    let staging = create_staging_dir(&cache_dir, Path::new("g-reference"))?;
    let published = download_reference(sources, &staging.join(canonical_filename), &ref_path);
    let _ = fs::remove_dir_all(&staging);
    published?;
    eprintln!("> Reference genome cached at: {}", ref_path.display());
    Ok(ref_path)
}

/// Downloads the first of `sources` that works to `temp_path` and publishes it as `ref_path`. The
/// converter writes the index.
fn download_reference(
    sources: &[&str],
    temp_path: &Path,
    ref_path: &Path,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut last_error = String::new();
    for (i, fasta_url) in sources.iter().enumerate() {
        eprintln!("> Trying source {}/{}: {}", i + 1, sources.len(), fasta_url);
        let published = download_with_progress(fasta_url, temp_path).and_then(|()| {
            if fasta_url.ends_with(".gz") {
                eprintln!("> Decompressing reference genome...");
                decompress_gz(temp_path, ref_path)
            } else {
                Ok(fs::rename(temp_path, ref_path)?)
            }
        });
        match published {
            Ok(()) => return Ok(mark_reference_complete(ref_path)?),
            Err(e) => {
                last_error = e.to_string();
                eprintln!("> Source failed: {}. Trying next...", last_error);
            }
        }
    }

    Err(format!(
        "Failed to download reference genome from all {} sources. Last error: {}",
        sources.len(),
        last_error
    )
    .into())
}


/// Decompresses a gzipped file into `dest`, which appears only once complete.
///
/// Every gzip member is read. Ensembl's indexed references are BGZF, a series of
/// members, which are inflated in parallel, and a single-member decoder kept only the
/// first 64 KiB of chr1. A BGZF file cut at a member boundary, which still decodes
/// cleanly, is refused by its missing end-of-file block instead of published as a
/// shorter genome.
fn decompress_gz(src: &Path, dest: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    let failed = |err: io::Error| format!("Decompressing '{}': {err}", src.display());
    let mut stream = InflatedStream::whole(Arc::new(Object::open(src)?)).map_err(failed)?;
    if !stream.is_bgzf() {
        return Err(format!("'{}' is not a gzip file", src.display()).into());
    }
    let blocks = rayon::current_num_threads().max(1) * BLOCKS_PER_WORKER;
    crate::output::write_atomically(dest, |writer| {
        let mut text = Bytes::default();
        while stream.fill(&mut text, blocks)? {
            writer.write_all(text.filled())?;
            text.clear();
        }
        Ok(())
    })
    .map_err(failed)?;
    Ok(())
}

/// Downloads a file with progress indication
fn download_with_progress(url: &str, dest: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    let response = ureq::get(url)
        .call()
        .map_err(|e| format!("Download failed: {}", e))?;

    let content_length = response
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok());

    let mut reader = response.into_reader();

    let mut writer = BufWriter::new(File::create(dest)?);

    let mut buffer = [0u8; 65536]; // 64KB buffer
    let mut downloaded: u64 = 0;
    let mut last_percent = 0;

    loop {
        let bytes_read = reader.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        writer.write_all(&buffer[..bytes_read])?;
        downloaded += bytes_read as u64;

        // Update progress every 5%
        if let Some(total) = content_length {
            let percent = ((downloaded as f64 / total as f64) * 100.0) as u64;
            if percent >= last_percent + 5 {
                eprint!("\r> Downloading... {}%", percent);
                last_percent = percent;
            }
        }
    }

    writer.flush()?;
    if let Some(total) = content_length
        && downloaded != total
    {
        return Err(format!("Download of {url} ended after {downloaded} of {total} bytes").into());
    }
    eprintln!("\r> Download complete.          ");
    Ok(())
}

/// Human reference downloads name at least chromosomes 1-22, X and Y.
const MIN_REFERENCE_SEQUENCES: usize = 24;

/// Where the length of a fully published reference is recorded.
fn completion_marker_path(reference: &Path) -> PathBuf {
    let mut name = reference.as_os_str().to_os_string();
    name.push(".complete");
    PathBuf::from(name)
}

/// Records that `reference` was published whole, as its current length.
fn mark_reference_complete(reference: &Path) -> io::Result<()> {
    let len = fs::metadata(reference)?.len();
    crate::output::write_atomically(&completion_marker_path(reference), |writer| {
        writeln!(writer, "{len}")
    })
}

/// Whether a cached reference was published whole.
///
/// A reference this version downloads carries a marker holding its published
/// length. One cached by an older version has no marker. It is kept, and marked
/// so the scan runs once, if it names every human chromosome. The GRCh38
/// references that first-member-only decompression cut down to part of chr1 never do.
fn reference_is_complete(reference: &Path) -> io::Result<bool> {
    let len = fs::metadata(reference)?.len();
    match fs::read_to_string(completion_marker_path(reference)) {
        Ok(recorded) => return Ok(recorded.trim().parse::<u64>().ok() == Some(len)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    if count_fasta_sequences(reference)? < MIN_REFERENCE_SEQUENCES {
        return Ok(false);
    }
    // A cache directory that cannot take the marker only costs another scan next time.
    let _ = mark_reference_complete(reference);
    Ok(true)
}

/// Counts FASTA sequence headers, the lines that begin with '>'.
fn count_fasta_sequences(path: &Path) -> io::Result<usize> {
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut count = 0;
    let mut at_line_start = true;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(count);
        }
        count += usize::from(at_line_start && chunk[0] == b'>');
        count += memchr::memmem::find_iter(chunk, b"\n>").count();
        at_line_start = chunk[chunk.len() - 1] == b'\n';
        let consumed = chunk.len();
        reader.consume(consumed);
    }
}

/// Computes the default cache directory path for a VCF/BCF/DTC file.
///
/// The cache directory is created alongside the input file as:
/// `{parent}/{stem}.gnomon_cache/`
fn get_cache_dir(input_path: &Path) -> PathBuf {
    let parent = input_path.parent().unwrap_or(Path::new("."));
    parent.join(format!("{}.gnomon_cache", stem_of(input_path)))
}

/// The input's file name without the extension of its format.
fn stem_of(input_path: &Path) -> String {
    without_format_extension(input_path).file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// Where the conversion cache for `input_path` lives: beside the input, or under
/// `cache_root` (the directory of `--out PREFIX`) when one is given. A shared root holds
/// caches for inputs from many directories, so there the directory name also carries a
/// key over the input's canonical path.
fn conversion_cache_dir(input_path: &Path, cache_root: Option<&Path>) -> PathBuf {
    let Some(root) = cache_root else {
        return get_cache_dir(input_path);
    };
    let canonical = fs::canonicalize(input_path).unwrap_or_else(|_| input_path.to_path_buf());
    let key = hex::encode(&Sha256::digest(canonical.as_os_str().as_encoded_bytes())[..8]);
    root.join(format!("{}.{key}.gnomon_cache", stem_of(input_path)))
}

/// File recording the conversion parameters a cache was produced under.
const CACHE_PARAMS_FILE: &str = "conversion_params.txt";

/// Fingerprint of what changes a conversion of the same input: the converter, the build, the sex,
/// and the panel and reference, where one replaced under its old name is another one. Without a
/// stated build the input's own is found and lifted to GRCh38; `GRCh38` takes the positions as they
/// are. The calls of records that failed a filter count or are missing. The sex goes into the .fam,
/// and when the converter lifts, it also leaves out a woman's Y records. The version is raised
/// whenever the converter's output changes.
fn cache_params_fingerprint(
    build: Option<&str>,
    panel: Option<&Path>,
    reference: Option<&Path>,
    sex: Option<Sex>,
    set_failed_calls_missing: bool,
) -> String {
    let found = "found in the input";
    let build = build.unwrap_or(found);
    let sex = sex.map_or(found.to_string(), |sex| format!("{sex:?}"));
    let named = |path: Option<&Path>| match path {
        Some(path) => match file_identity(path) {
            Some((len, modified)) => format!("{} {len} {modified}", path.display()),
            None => path.display().to_string(),
        },
        None => String::new(),
    };
    format!(
        "v10\nbuild={build}\nsex={sex}\nfailed_calls_missing={set_failed_calls_missing}\npanel={}\nreference={}\n",
        named(panel),
        named(reference)
    )
}

/// A file's size and modification time in nanoseconds, which tell it from an edited one.
fn file_identity(path: &Path) -> Option<(u64, u128)> {
    let metadata = fs::metadata(path).ok()?;
    let modified = metadata.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some((metadata.len(), modified.as_nanos()))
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

/// Staging directory names tried before giving up. A collision needs another
/// conversion of the same generation with the same pid and clock reading.
const STAGING_NAME_ATTEMPTS: u32 = 32;

/// Name prefix of a generation converted from a source whose metadata could not be read.
const UNIDENTIFIED_GENERATION_PREFIX: &str = "g-u";

/// The directory holding one conversion inside a cache directory. Its name is a key
/// over the conversion parameters and the source's size and modification time, so an
/// edited source, or another `--build`, `--panel` or `--reference`, gets a generation
/// of its own and no run reads a fileset converted from something else. A source whose
/// metadata cannot be read, such as a remote one, cannot be identified, so its
/// generation (`g-u…`, keyed by the parameters alone) is never served from the cache.
/// Every run converts it again and replaces it, as before generations existed.
fn generation_dir(cache_dir: &Path, source_path: &Path, fingerprint: &str) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update((fingerprint.len() as u64).to_le_bytes());
    hasher.update(fingerprint.as_bytes());
    let prefix = match file_identity(source_path) {
        Some((len, modified_nanos)) => {
            hasher.update(len.to_le_bytes());
            hasher.update(modified_nanos.to_le_bytes());
            "g-"
        }
        None => UNIDENTIFIED_GENERATION_PREFIX,
    };
    cache_dir.join(format!("{prefix}{}", hex::encode(&hasher.finalize()[..8])))
}

/// Whether `generation` holds a complete conversion made under `fingerprint` that may be
/// served. A generation is published whole, by renaming its directory into place, so
/// its files are complete whenever it exists; the parameters are still compared as a
/// guard, and an unidentified source's generation is never served.
fn is_generation_valid(generation: &Path, fingerprint: &str) -> bool {
    let unidentified = generation.file_name().is_some_and(|name| {
        name.to_string_lossy()
            .starts_with(UNIDENTIFIED_GENERATION_PREFIX)
    });
    !unidentified
        && ["genotypes.bed", "genotypes.bim", "genotypes.fam"]
            .iter()
            .all(|name| generation.join(name).is_file())
        && fs::read_to_string(generation.join(CACHE_PARAMS_FILE))
            .is_ok_and(|found| found == fingerprint)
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

/// Converts into a private staging directory inside the cache directory, fsyncs every
/// file the converter wrote, and renames the directory into place as `generation`.
/// Readers therefore see no generation or a complete one, never files still being
/// written. A failed conversion removes its staging directory. When runs convert the
/// same source at once, the first rename wins and the others use that generation.
fn publish_generation<F>(
    generation: &Path,
    fingerprint: &str,
    convert: F,
) -> Result<(), Box<dyn Error + Send + Sync>>
where
    F: FnOnce(&Path) -> Result<(), Box<dyn Error + Send + Sync>>,
{
    let cache_dir = generation.parent().ok_or_else(|| {
        format!(
            "Conversion cache path '{}' has no parent directory.",
            generation.display()
        )
    })?;
    fs::create_dir_all(cache_dir)?;
    sweep_abandoned_staging(
        cache_dir,
        &host_key(),
        process_alive,
        STAGING_ABANDONED_AFTER,
    );
    let staging = create_staging_dir(cache_dir, generation)?;
    let staged = (|| -> Result<(), Box<dyn Error + Send + Sync>> {
        convert(&staging)?;
        fs::write(staging.join(CACHE_PARAMS_FILE), fingerprint)?;
        // The converter does not fsync. Make every file durable before the rename can
        // publish it, so a crash cannot leave a generation of truncated files.
        for entry in fs::read_dir(&staging)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                // Opened for writing: Windows cannot flush a read-only handle.
                OpenOptions::new()
                    .write(true)
                    .open(entry.path())?
                    .sync_all()?;
            }
        }
        Ok(())
    })();
    if let Err(err) = staged {
        let _ = fs::remove_dir_all(&staging);
        return Err(err);
    }
    if let Err(first_err) = crate::output::rename_replacing(&staging, generation) {
        if is_generation_valid(generation, fingerprint) {
            // Another run published this generation first.
            let _ = fs::remove_dir_all(&staging);
            return Ok(());
        }
        let replaced = if generation.is_dir() {
            // A published generation that may not be served, such as an unidentified
            // source's, is replaced: moved aside under a fresh private name, then
            // removed once the new one is in place. A run still reading it keeps its
            // open files on Unix.
            create_staging_dir(cache_dir, generation).and_then(|aside| {
                fs::remove_dir(&aside)?;
                crate::output::rename_replacing(generation, &aside)?;
                let published = crate::output::rename_replacing(&staging, generation);
                let _ = fs::remove_dir_all(&aside);
                published
            })
        } else {
            Err(first_err)
        };
        if let Err(err) = replaced {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "Could not publish the PLINK conversion cache '{}': {err}",
                generation.display()
            )
            .into());
        }
    }
    Ok(())
}

/// Creates `.{generation}.{host}.{pid}.{nanos}.tmp` in `cache_dir` exclusively, so
/// concurrent conversions never share a staging directory. The host key and pid let a
/// later conversion tell an abandoned staging directory from a live one.
fn create_staging_dir(cache_dir: &Path, generation: &Path) -> io::Result<PathBuf> {
    let name = generation
        .file_name()
        .map_or_else(|| "generation".into(), |name| name.to_string_lossy());
    let host = host_key();
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    for attempt in 0..STAGING_NAME_ATTEMPTS {
        let candidate = cache_dir.join(format!(
            ".{name}.{host}.{pid}.{}.tmp",
            nanos + u128::from(attempt)
        ));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "Failed to allocate a staging directory in '{}'.",
            cache_dir.display()
        ),
    ))
}

/// How long a staging directory whose owner cannot be checked may go without a change
/// before it counts as abandoned. A conversion keeps writing its files, so a day of
/// silence means its process is gone.
const STAGING_ABANDONED_AFTER: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

/// A short key for this host in staging directory names: a pid means something only on
/// the host that issued it.
fn host_key() -> String {
    let name = sysinfo::System::host_name().unwrap_or_default();
    hex::encode(&Sha256::digest(name.as_bytes())[..4])
}

/// Whether a process with this pid is running on this host, or `None` when that cannot
/// be checked here. The check first has to find this process itself.
fn process_alive(pid: u32) -> Option<bool> {
    let mut system = sysinfo::System::new();
    if !system.refresh_process(sysinfo::Pid::from_u32(std::process::id())) {
        return None;
    }
    Some(system.refresh_process(sysinfo::Pid::from_u32(pid)))
}

/// The host key and pid in a staging directory name, `.{generation}.{host}.{pid}.{nanos}.tmp`
/// or the earlier `.{generation}.{pid}.{nanos}.tmp`, which carries no host. `None` for
/// anything else.
fn parse_staging_name(name: &str) -> Option<(Option<&str>, u32)> {
    let body = name.strip_prefix(".g-")?.strip_suffix(".tmp")?;
    let fields: Vec<&str> = body.split('.').collect();
    let (host, pid, nanos) = match fields.as_slice() {
        [_generation, host, pid, nanos] => (Some(*host), *pid, *nanos),
        [_generation, pid, nanos] => (None, *pid, *nanos),
        _ => return None,
    };
    nanos.parse::<u128>().ok()?;
    Some((host, pid.parse().ok()?))
}

/// The latest modification time of a directory and of the entries directly in it.
fn last_change(dir: &Path) -> Option<SystemTime> {
    let mut latest = fs::metadata(dir)
        .and_then(|metadata| metadata.modified())
        .ok()?;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Ok(modified) = entry.metadata().and_then(|metadata| metadata.modified()) {
                latest = latest.max(modified);
            }
        }
    }
    Some(latest)
}

/// Removes staging directories left in `cache_dir` by conversions that died before
/// publishing. A directory made on this host is abandoned exactly when its pid is not
/// running. One made on another host, or named before staging names carried a host, is
/// abandoned only after `abandoned_after` without a change, since its owner cannot be
/// checked from here. A directory whose owner may still be running is never touched.
/// Best effort.
fn sweep_abandoned_staging(
    cache_dir: &Path,
    this_host: &str,
    process_alive: impl Fn(u32) -> Option<bool>,
    abandoned_after: std::time::Duration,
) {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((host, pid)) = parse_staging_name(&name) else {
            continue;
        };
        let path = entry.path();
        let alive = match host {
            Some(host) if host == this_host => process_alive(pid),
            _ => None,
        };
        let abandoned = match alive {
            Some(alive) => !alive,
            None => last_change(&path)
                .is_some_and(|changed| changed.elapsed().is_ok_and(|idle| idle >= abandoned_after)),
        };
        if abandoned {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

/// Removes the generations in `cache_dir` made under `fingerprint`, other than
/// `current`. They were converted from an earlier version of the source, so they can
/// never be served again. Generations made under other parameters stay for the runs
/// that use them, and files from the previous cache layout are left alone. Best effort.
fn prune_superseded_generations(cache_dir: &Path, current: &Path, fingerprint: &str) {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == current || !entry.file_name().to_string_lossy().starts_with("g-") {
            continue;
        }
        if fs::read_to_string(path.join(CACHE_PARAMS_FILE)).is_ok_and(|found| found == fingerprint)
        {
            let _ = fs::remove_dir_all(&path);
        }
    }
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

/// The sex to convert the sample of `input` with: the one `stated`, or else the one that `infer` reads
/// from its calls. [`report_conversion`] says whether they tell it.
fn sample_sex(
    input: &Path,
    stated: Option<Sex>,
    infer: impl FnOnce() -> Result<Sex, Box<dyn Error + Send + Sync>>,
) -> Result<convert_genome::cli::Sex, String> {
    let sex = stated.map_or_else(infer, Ok);
    sex.map(to_convert_sex).map_err(|err| format!("The sex of the sample in '{}' could not be read: {err}", input.display()))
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

/// The number of samples a VCF or BCF header lists.
fn variant_file_sample_count(path: &Path) -> Result<usize, Box<dyn Error + Send + Sync>> {
    Ok(VariantFile::open(path)?.sample_names().len())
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

/// The prefix of the PLINK fileset at `input_path`, or of the one that its VCF, BCF or DTC file is
/// converted to.
///
/// Converted filesets are published whole. Each lives in a generation directory
/// keyed by the conversion parameters and the source's size and modification time,
/// and is written under a private staging name, then renamed into place once
/// complete. A reader, a concurrent run, or a run after a killed conversion
/// therefore never reads a partial or mixed fileset.
pub fn ensure_plink_format(
    input_path: &Path,
    options: &ConvertOptions<'_>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let ConvertOptions { reference, build, panel, sex, set_failed_calls_missing, cache_root } = *options;
    let build_name = build.map(GenomeBuild::name);
    let format = require_input_format(input_path)?;

    match format {
        InputFormat::Plink => Ok(input_path.to_path_buf()),
        InputFormat::Vcf | InputFormat::Bcf => {
            // Conversion writes one genome, so a cohort would be merged into a single
            // sample. Refuse before anything else, a cached conversion included.
            let sample_count = variant_file_sample_count(input_path)?;
            if sample_count > 1 {
                return Err(format!(
                    "'{}' has {sample_count} samples, but converting a VCF or BCF writes a single-sample genome and would merge them. Score it without --panel, which reads the file as it is.",
                    input_path.display()
                )
                .into());
            }

            // For GRCh37 the converter would take UCSC's hg19 by itself, whose mitochondrion is an
            // older sequence, and leave out every call on MT.
            let downloaded = match (build, reference) {
                (Some(GenomeBuild::Grch37), None) => Some(ensure_reference_genome("GRCh37")?),
                _ => None,
            };
            let reference = reference.or(downloaded.as_deref());

            // Check cache validity
            let cache_fingerprint =
                cache_params_fingerprint(build_name, panel, reference, sex, set_failed_calls_missing);
            let cache_dir = conversion_cache_dir(input_path, cache_root);
            let generation = generation_dir(&cache_dir, input_path, &cache_fingerprint);
            let cache_prefix = generation.join("genotypes");

            if is_generation_valid(&generation, &cache_fingerprint) {
                eprintln!(
                    "> Using cached PLINK conversion from '{}'",
                    generation.display()
                );
                report_conversion(&generation, set_failed_calls_missing, sex.is_some())?;
                return Ok(cache_prefix);
            }

            eprintln!("> Converting {} to PLINK format...", input_path.display());

            // Set up conversion config
            let input_format = match format {
                InputFormat::Vcf => ConvertInputFormat::Vcf,
                InputFormat::Bcf => ConvertInputFormat::Bcf,
                _ => unreachable!(),
            };

            let assembly = build_name.unwrap_or("GRCh38").to_string();
            let sample_sex = sample_sex(input_path, sex, || Ok(called_sex(input_path, build, set_failed_calls_missing)?))?;

            publish_generation(&generation, &cache_fingerprint, |staging| {
                // With a panel the converter needs a reference, and downloads
                // GRCh38's when none is given.
                let config = ConversionConfig {
                    input: input_path.to_path_buf(),
                    input_format,
                    input_origin: input_path.display().to_string(),
                    reference_fasta: reference.map(Path::to_path_buf),
                    reference_origin: reference.map(|path| path.display().to_string()),
                    reference_fai: None,
                    reference_fai_origin: None,
                    output: staging.join("genotypes"),
                    output_dir: None,
                    output_format: OutputFormat::Plink,
                    sample_id: "sample".to_string(),
                    assembly,
                    input_build: build_name.map(str::to_string),
                    include_reference_sites: true,
                    set_failed_calls_missing,
                    sex: Some(sample_sex),
                    par_boundaries: None,
                    standardize: false,
                    panel: panel.map(|p| p.to_path_buf()),
                    // Clinical-safety gates: reject a conversion that silently
                    // produces almost nothing, cannot confidently identify the
                    // source build, or fails to parse much of its input. Upstream
                    // owns these thresholds, so track its defaults rather than
                    // pinning our own copies.
                    min_emitted_variants: DEFAULT_MIN_EMITTED_VARIANTS,
                    min_build_confidence: DEFAULT_MIN_BUILD_CONFIDENCE,
                    max_parse_error_ratio: DEFAULT_MAX_PARSE_ERROR_RATIO,
                };

                // Run conversion
                run_converter(config)?;
                Ok(())
            })?;
            prune_superseded_generations(&cache_dir, &generation, &cache_fingerprint);

            eprintln!(
                "> Conversion complete. Cache stored at '{}'",
                generation.display()
            );
            report_conversion(&generation, set_failed_calls_missing, sex.is_some())?;

            Ok(cache_prefix)
        }
        InputFormat::Dtc => {
            // Check cache validity
            let cache_fingerprint = cache_params_fingerprint(build_name, panel, reference, sex, false);
            let cache_dir = conversion_cache_dir(input_path, cache_root);
            let generation = generation_dir(&cache_dir, input_path, &cache_fingerprint);
            let cache_prefix = generation.join("genotypes");

            if is_generation_valid(&generation, &cache_fingerprint) {
                eprintln!(
                    "> Using cached PLINK conversion from '{}'",
                    generation.display()
                );
                report_conversion(&generation, false, sex.is_some())?;
                return Ok(cache_prefix);
            }

            // Determine build (default to GRCh38 for modern DTC tests)
            let assembly = build_name.unwrap_or("GRCh38").to_string();

            eprintln!("> Detected format: DTC text file");
            eprintln!("> Using genome build: {}", assembly);

            publish_generation(&generation, &cache_fingerprint, |staging| {
                // Before a reference is downloaded for an archive that is refused.
                let zipped = input_path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("zip"));
                let unpacked = zipped.then(|| staging.join("unpacked"));
                if let Some(unpacked) = &unpacked {
                    unpack_consumer_file(input_path, unpacked)?;
                }
                let reference_path = match reference {
                    Some(path) => {
                        eprintln!("> Using provided reference: {}", path.display());
                        path.to_path_buf()
                    }
                    None => ensure_reference_genome(&assembly)?,
                };

                eprintln!("> Converting {} to PLINK format...", input_path.display());
                let text = unpacked.as_deref().unwrap_or(input_path);
                let sample_sex = sample_sex(input_path, sex, || consumer_sex(text, build, &staging.join("sex")))?;

                // A man has two copies of the pseudoautosomal regions of X.
                let par_boundaries = ParBoundaries::new(&assembly);
                let config = ConversionConfig {
                    input: text.to_path_buf(),
                    input_format: ConvertInputFormat::Dtc,
                    input_origin: input_path.display().to_string(),
                    reference_fasta: Some(reference_path.clone()),
                    reference_origin: Some(reference_path.display().to_string()),
                    reference_fai: None,
                    reference_fai_origin: None,
                    output: staging.join("genotypes"),
                    output_dir: None,
                    output_format: OutputFormat::Plink,
                    sample_id: stem_of(input_path),
                    assembly,
                    input_build: build_name.map(str::to_string),
                    include_reference_sites: true,
                    set_failed_calls_missing: false,
                    sex: Some(sample_sex),
                    par_boundaries,
                    standardize: false,
                    panel: panel.map(|p| p.to_path_buf()),
                    // Clinical-safety gates: reject a conversion that silently
                    // produces almost nothing, cannot confidently identify the
                    // source build, or fails to parse much of its input. Upstream
                    // owns these thresholds, so track its defaults rather than
                    // pinning our own copies.
                    min_emitted_variants: DEFAULT_MIN_EMITTED_VARIANTS,
                    min_build_confidence: DEFAULT_MIN_BUILD_CONFIDENCE,
                    max_parse_error_ratio: DEFAULT_MAX_PARSE_ERROR_RATIO,
                };

                // Run conversion
                run_converter(config)?;
                if let Some(unpacked) = &unpacked {
                    fs::remove_file(unpacked)?;
                }
                Ok(())
            })?;
            prune_superseded_generations(&cache_dir, &generation, &cache_fingerprint);

            eprintln!(
                "> Conversion complete. Cache stored at '{}'",
                generation.display()
            );
            report_conversion(&generation, false, sex.is_some())?;
            Ok(cache_prefix)
        }
    }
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
    fn decompress_gz_reads_every_bgzf_member_and_refuses_a_cut_file() {
        let dir = tempfile::tempdir().unwrap();
        // Several 64 KiB BGZF blocks, as in Ensembl's indexed references.
        let text: String = (0..3000)
            .map(|i| format!(">seq{i}\n{}\n", "ACGT".repeat(15)))
            .collect();
        let mut compressed = Vec::new();
        {
            let mut writer = noodles_bgzf::io::Writer::new(&mut compressed);
            writer.write_all(text.as_bytes()).unwrap();
            // Dropping the writer flushes the last block and the end-of-file block.
        }
        assert_eq!(
            &compressed[compressed.len() - EOF_BLOCK.len()..],
            &EOF_BLOCK[..]
        );
        let src = dir.path().join("reference.fa.gz");
        fs::write(&src, &compressed).unwrap();
        let whole = dir.path().join("whole.fa");
        decompress_gz(&src, &whole).unwrap();
        assert_eq!(fs::read_to_string(&whole).unwrap(), text);

        // Without its end-of-file block, every remaining member still decodes cleanly.
        fs::write(&src, &compressed[..compressed.len() - EOF_BLOCK.len()]).unwrap();
        let cut = dir.path().join("cut.fa");
        assert!(decompress_gz(&src, &cut).is_err());
        assert!(!cut.exists(), "an incomplete reference is never published");
    }

    #[test]
    fn cached_reference_is_trusted_only_when_whole() {
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("GRCh38_reference.fa");

        // What first-member-only decompression left: part of one chromosome.
        fs::write(
            &reference,
            format!(">1 dna:chromosome\n{}\n", "N".repeat(600)),
        )
        .unwrap();
        assert!(!reference_is_complete(&reference).unwrap());

        let genome: String = (1..=22)
            .map(|c| c.to_string())
            .chain(["X", "Y", "MT"].map(String::from))
            .map(|name| format!(">{name}\nACGTACGT\n"))
            .collect();
        fs::write(&reference, &genome).unwrap();
        assert!(reference_is_complete(&reference).unwrap());
        assert!(
            completion_marker_path(&reference).exists(),
            "an older cache is scanned once, then marked"
        );

        // A marker describes the bytes it was written for.
        fs::write(&reference, format!("{genome}>extra\nAC\n")).unwrap();
        assert!(!reference_is_complete(&reference).unwrap());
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
    fn test_cache_dir_vcf() {
        let cache = get_cache_dir(Path::new("/data/sample.vcf"));
        assert_eq!(cache, Path::new("/data/sample.gnomon_cache"));
    }

    #[test]
    fn test_cache_dir_vcf_gz() {
        let cache = get_cache_dir(Path::new("/data/sample.vcf.gz"));
        assert_eq!(cache, Path::new("/data/sample.gnomon_cache"));
    }

    #[test]
    fn test_cache_dir_dtc() {
        let cache = get_cache_dir(Path::new("/data/23andme_raw.txt"));
        assert_eq!(cache, Path::new("/data/23andme_raw.gnomon_cache"));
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

    fn fake_conversion(staging: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
        for name in ["genotypes.bed", "genotypes.bim", "genotypes.fam"] {
            fs::write(staging.join(name), name)?;
        }
        Ok(())
    }

    fn entry_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read_dir")
            .map(|entry| {
                entry
                    .expect("directory entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_published_generation_is_complete_and_leaves_no_staging_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("sample.bcf");
        fs::write(&source, b"version one").expect("source");
        let cache_dir = conversion_cache_dir(&source, None);
        assert_eq!(cache_dir, dir.path().join("sample.gnomon_cache"));
        let generation = generation_dir(&cache_dir, &source, "v1\n");

        publish_generation(&generation, "v1\n", fake_conversion).expect("publish");

        assert!(is_generation_valid(&generation, "v1\n"));
        assert!(!is_generation_valid(&generation, "v2\n"));
        let name = generation
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        assert_eq!(entry_names(&cache_dir), [name]);
    }

    #[test]
    fn a_failed_conversion_publishes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        let generation = cache_dir.join("g-0");
        let err = publish_generation(&generation, "v1\n", |staging| {
            fs::write(staging.join("genotypes.bed"), b"partial")?;
            Err("converter failed".into())
        })
        .expect_err("the conversion error must propagate");
        assert_eq!(err.to_string(), "converter failed");
        assert!(!generation.exists());
        assert!(entry_names(&cache_dir).is_empty());
    }

    #[test]
    fn concurrent_conversions_of_one_source_all_succeed_with_one_generation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        let generation = cache_dir.join("g-0");
        std::thread::scope(|scope| {
            let runs: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        publish_generation(&generation, "v1\n", fake_conversion)
                            .map_err(|err| err.to_string())
                    })
                })
                .collect();
            for run in runs {
                run.join().expect("thread").expect("every run must succeed");
            }
        });
        assert!(is_generation_valid(&generation, "v1\n"));
        assert_eq!(entry_names(&cache_dir), ["g-0"]);
    }

    #[test]
    fn generation_keys_follow_the_parameters_and_the_source() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("sample.bcf");
        fs::write(&source, b"version one").expect("source");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        let first = generation_dir(&cache_dir, &source, "v1\nbuild=GRCh38\n");
        assert_eq!(
            first,
            generation_dir(&cache_dir, &source, "v1\nbuild=GRCh38\n")
        );
        assert_ne!(
            first,
            generation_dir(&cache_dir, &source, "v1\nbuild=GRCh37\n")
        );
        fs::write(&source, b"version two, longer").expect("edit the source");
        assert_ne!(
            first,
            generation_dir(&cache_dir, &source, "v1\nbuild=GRCh38\n")
        );
    }

    #[test]
    fn a_panel_or_reference_replaced_under_its_name_is_another_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("panel.vcf");
        fs::write(&file, b"one").expect("write");
        let fingerprints = || [(Some(&*file), None), (None, Some(&*file))]
            .map(|(panel, reference)| cache_params_fingerprint(None, panel, reference, None, false));
        let before = fingerprints();
        assert_eq!(before, fingerprints());
        assert_ne!(before[0], before[1]);
        fs::write(&file, b"another").expect("write");
        let after = fingerprints();
        assert!(before[0] != after[0] && before[1] != after[1]);
    }

    #[test]
    fn a_stated_build_or_sex_is_another_conversion_than_the_one_found_in_the_input() {
        let stated = |build, sex| cache_params_fingerprint(build, None, None, sex, false);
        let conversions = [
            cache_params_fingerprint(None, None, None, None, true),
            stated(None, None),
            stated(Some("GRCh37"), None),
            stated(Some("GRCh38"), None),
            stated(None, Some(Sex::Male)),
            stated(None, Some(Sex::Female)),
            stated(None, Some(Sex::Unknown)),
        ];
        let distinct: std::collections::HashSet<&String> = conversions.iter().collect();
        assert_eq!(distinct.len(), conversions.len());
    }

    #[test]
    fn an_unidentified_source_is_never_served_and_is_replaced() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("remote.gnomon_cache");
        let missing = dir.path().join("absent.bcf");
        let generation = generation_dir(&cache_dir, &missing, "v1\n");
        assert_eq!(generation, generation_dir(&cache_dir, &missing, "v1\n"));
        for version in ["first", "second"] {
            publish_generation(&generation, "v1\n", |staging| {
                fake_conversion(staging)?;
                Ok(fs::write(staging.join("genotypes.bed"), version)?)
            })
            .expect("publish");
            assert!(!is_generation_valid(&generation, "v1\n"));
            assert_eq!(
                fs::read_to_string(generation.join("genotypes.bed")).expect("read"),
                version
            );
        }
        assert_eq!(
            entry_names(&cache_dir).len(),
            1,
            "{:?}",
            entry_names(&cache_dir)
        );
    }

    #[test]
    fn pruning_removes_only_superseded_generations_of_the_same_parameters() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        for (name, fingerprint) in [("g-old", "v1\n"), ("g-new", "v1\n"), ("g-other", "v2\n")] {
            publish_generation(&cache_dir.join(name), fingerprint, fake_conversion)
                .expect("publish");
        }
        // The previous layout kept its files directly in the cache directory.
        fs::write(cache_dir.join("genotypes.bed"), b"legacy").expect("legacy");

        prune_superseded_generations(&cache_dir, &cache_dir.join("g-new"), "v1\n");

        assert_eq!(
            entry_names(&cache_dir),
            ["g-new", "g-other", "genotypes.bed"]
        );
    }

    #[test]
    fn a_shared_cache_root_keys_conversion_caches_by_input_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("results").join("gnomon_score_cache");
        let a = dir.path().join("a").join("sample.vcf.gz");
        let b = dir.path().join("b").join("sample.vcf.gz");
        for input in [&a, &b] {
            fs::create_dir_all(input.parent().expect("parent")).expect("mkdir");
            fs::write(input, b"source").expect("source");
        }
        let cache_a = conversion_cache_dir(&a, Some(&root));
        let cache_b = conversion_cache_dir(&b, Some(&root));
        assert_ne!(cache_a, cache_b);
        for cache in [&cache_a, &cache_b] {
            assert_eq!(cache.parent(), Some(root.as_path()));
            let name = cache
                .file_name()
                .expect("name")
                .to_string_lossy()
                .into_owned();
            assert!(
                name.starts_with("sample.") && name.ends_with(".gnomon_cache"),
                "{name}"
            );
        }
        assert_eq!(
            conversion_cache_dir(&a, None),
            dir.path().join("a").join("sample.gnomon_cache")
        );
    }

    fn staging_dir(cache_dir: &Path, name: &str) -> PathBuf {
        let dir = cache_dir.join(name);
        fs::create_dir_all(&dir).expect("mkdir staging");
        fs::write(dir.join("genotypes.bed"), b"partial").expect("partial file");
        dir
    }

    #[test]
    fn staging_names_carry_this_host_and_process() {
        let dir = tempfile::tempdir().expect("tempdir");
        let staging = create_staging_dir(dir.path(), &dir.path().join("g-0123456789abcdef"))
            .expect("staging directory");
        let name = staging
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        let host = host_key();
        assert_eq!(
            parse_staging_name(&name),
            Some((Some(host.as_str()), std::process::id()))
        );
    }

    #[test]
    fn legacy_staging_names_parse_without_a_host_and_others_not_at_all() {
        assert_eq!(
            parse_staging_name(".g-0123456789abcdef.4242.1789355857001456691.tmp"),
            Some((None, 4242))
        );
        assert_eq!(parse_staging_name("g-0123456789abcdef"), None);
        assert_eq!(parse_staging_name(".other.0a1b2c3d.4242.1.tmp"), None);
        assert_eq!(parse_staging_name(".g-0123.0a1b2c3d.notapid.1.tmp"), None);
    }

    #[test]
    fn sweeping_removes_only_abandoned_staging_directories() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        let this_host = "0a1b2c3d";
        let dead_here = staging_dir(&cache_dir, &format!(".g-aaaa.{this_host}.101.1.tmp"));
        let live_here = staging_dir(&cache_dir, &format!(".g-bbbb.{this_host}.202.2.tmp"));
        let elsewhere = staging_dir(&cache_dir, ".g-cccc.ffffffff.303.3.tmp");
        let legacy = staging_dir(&cache_dir, ".g-dddd.404.4.tmp");
        let generation = staging_dir(&cache_dir, "g-eeee");
        fs::write(cache_dir.join("genotypes.bed"), b"legacy layout").expect("legacy file");
        let alive = |pid: u32| Some(pid == 202);

        // Under a long idle limit only the same-host directory with a dead owner goes.
        sweep_abandoned_staging(
            &cache_dir,
            this_host,
            alive,
            std::time::Duration::from_secs(u64::MAX / 4),
        );
        assert!(!dead_here.exists());
        assert!(live_here.exists() && elsewhere.exists() && legacy.exists());

        // Once idle long enough, directories whose owner cannot be checked go too, while
        // a running owner keeps its directory.
        sweep_abandoned_staging(&cache_dir, this_host, alive, std::time::Duration::ZERO);
        assert!(live_here.exists());
        assert!(!elsewhere.exists() && !legacy.exists());
        assert!(generation.is_dir(), "a published generation was removed");
        assert!(
            cache_dir.join("genotypes.bed").is_file(),
            "a legacy file was removed"
        );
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

    #[test]
    fn unknown_liveness_falls_back_to_idle_time() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("sample.gnomon_cache");
        let this_host = "0a1b2c3d";
        let staging = staging_dir(&cache_dir, &format!(".g-aaaa.{this_host}.101.1.tmp"));
        let unknown = |_: u32| None;
        sweep_abandoned_staging(
            &cache_dir,
            this_host,
            unknown,
            std::time::Duration::from_secs(u64::MAX / 4),
        );
        assert!(
            staging.exists(),
            "an owner that cannot be checked counted as dead"
        );
        sweep_abandoned_staging(&cache_dir, this_host, unknown, std::time::Duration::ZERO);
        assert!(!staging.exists());
    }
}
