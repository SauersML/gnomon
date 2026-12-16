// ========================================================================================
//
//                               Score file downloader
//
// ========================================================================================

use crate::score::types::{GenomicRegion, parse_chromosome_label};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use rayon::prelude::*;
use reqwest::StatusCode;
use reqwest::blocking::Client;
use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

// ========================================================================================
//                              Public API
// ========================================================================================

/// The score files of `score_arg`, a comma-separated list of PGS IDs that may each name a region,
/// downloading from the PGS Catalog those `scores_dir` does not hold yet.
pub fn resolve_and_download_scores(
    score_arg: &str,
    scores_dir: &Path,
) -> Result<ResolvedScoreFiles, Box<dyn Error + Send + Sync>> {
    fs::create_dir_all(scores_dir)?;
    eprintln!(
        "> Checking for score files in permanent directory: {}",
        scores_dir.display()
    );

    let parsed_specs = parse_requested_scores(score_arg)?;
    if parsed_specs.is_empty() {
        return Err("No valid PGS IDs provided in --score argument.".into());
    }

    let mut requested_pgs_ids = BTreeSet::new();
    let mut region_overrides: HashMap<String, GenomicRegion> = HashMap::new();

    for (id, region) in parsed_specs {
        if !id.starts_with("PGS") {
            return Err(Box::new(DownloadError::InvalidId(id)));
        }

        if !requested_pgs_ids.insert(id.clone()) {
            if let Some(region) = region {
                match region_overrides.get(&id) {
                    Some(existing) if *existing != region => {
                        return Err(Box::new(DownloadError::InvalidRegion(format!(
                            "Score '{id}' specified multiple conflicting regions ({} vs {}).",
                            existing, region
                        ))));
                    }
                    Some(_) => {}
                    None => {
                        region_overrides.insert(id.clone(), region);
                    }
                }
            }
        } else if let Some(region) = region {
            region_overrides.insert(id.clone(), region);
        }
    }

    if requested_pgs_ids.is_empty() {
        return Err("No valid PGS IDs provided in --score argument.".into());
    }

    let (mut paths, mut missing) = (Vec::new(), Vec::new());
    for id in &requested_pgs_ids {
        let path = scores_dir.join(format!("{id}.txt.gz"));
        if path.exists() {
            paths.push(path);
        } else {
            missing.push(id.clone());
        }
    }
    if !missing.is_empty() {
        paths.extend(download_missing_files(&missing, scores_dir)?);
    }
    Ok(ResolvedScoreFiles {
        paths,
        regions: region_overrides,
    })
}

// ========================================================================================
//                             Private implementation
// ========================================================================================

#[derive(Debug)]
pub enum DownloadError {
    Io(io::Error, PathBuf),
    Network(String),
    InvalidId(String),
    InvalidRegion(String),
    RuntimeCreation(io::Error),
}

impl Display for DownloadError {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            DownloadError::Io(e, path) => {
                write!(f, "I/O error for '{}': {}", path.display(), e)
            }
            DownloadError::Network(s) => write!(f, "Network download failed: {s}"),
            DownloadError::InvalidId(s) => write!(
                f,
                "Invalid ID format for '{s}'. All IDs must start with 'PGS'."
            ),
            DownloadError::InvalidRegion(s) => write!(f, "Invalid region specification: {s}"),
            DownloadError::RuntimeCreation(e) => write!(f, "Failed to create async runtime: {e}"),
        }
    }
}

impl Error for DownloadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            DownloadError::Io(e, _) => Some(e),
            DownloadError::RuntimeCreation(e) => Some(e),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parse_requested_scores_handles_regions() {
        let specs = parse_requested_scores(
            "PGS000001 | chr1:100-200, PGS000002, PGS000003 | chrX:1,000-2,000",
        )
        .unwrap();

        assert_eq!(specs.len(), 3);
        let first_region = specs[0].1.expect("expected region");
        assert!(first_region.contains((1, 150)));
        assert!(specs[1].1.is_none());
        let third_region = specs[2].1.expect("expected region");
        assert_eq!(third_region.chromosome, 23);
        assert_eq!(third_region.start, 1000);
        assert_eq!(third_region.end, 2000);
    }

    /// Answers one connection with each of `answers` in turn.
    fn serve(answers: &'static [&'static str]) -> (String, std::thread::JoinHandle<()>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/PGS000001.txt.gz", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for answer in answers {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = BufReader::new(&mut stream).lines();
                while request.next().is_some_and(|line| !line.unwrap().is_empty()) {}
                stream.write_all(answer.as_bytes()).unwrap();
            }
        });
        (url, server)
    }

    #[test]
    fn a_download_is_tried_again_when_its_failure_may_pass() {
        const WHOLE: &str = "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nscores";
        const CUT_SHORT: &str = "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nsco";
        const BUSY: &str = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        const MISSING: &str = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let dir = tempdir().unwrap();
        let destination = dir.path().join("PGS000001.txt.gz");
        let client = Client::new();
        let attempt = |answers: &'static [&'static str], waits: &[Duration]| {
            let (url, server) = serve(answers);
            let result = download(&client, &url, &destination, waits);
            server.join().unwrap();
            result.map_err(|error| error.to_string())
        };

        attempt(&["", BUSY, CUT_SHORT, WHOLE], &[Duration::ZERO; 3]).unwrap();
        assert_eq!(fs::read_to_string(&destination).unwrap(), "scores");
        fs::remove_file(&destination).unwrap();

        let error = attempt(&[BUSY, CUT_SHORT], &[Duration::ZERO]).unwrap_err();
        assert!(error.contains("PGS000001"), "{error}");
        // The server is gone after one answer, so a second attempt would fail to connect.
        let error = attempt(&[MISSING], &[Duration::ZERO]).unwrap_err();
        assert!(error.contains("404"), "{error}");
        assert!(!destination.exists());
    }

    #[test]
    fn resolve_and_download_scores_errors_on_conflicting_regions() {
        let dir = tempdir().unwrap();
        let err = resolve_and_download_scores(
            "PGS000010 | chr1:10-20, PGS000010 | chr1:30-40",
            dir.path(),
        )
        .unwrap_err();

        let message = err.to_string();
        assert!(message.contains("conflicting regions"));
    }
}

/// Pauses between attempts at a download: the PGS Catalog's server can refuse connections for a
/// minute or two.
const RETRY_WAITS: [Duration; 4] =
    [Duration::from_secs(5), Duration::from_secs(15), Duration::from_secs(30), Duration::from_secs(60)];

/// Downloads `url` to `destination`, trying again after each of `waits` as long as the failure is
/// one that may pass.
fn download(
    client: &Client,
    url: &str,
    destination: &Path,
    waits: &[Duration],
) -> Result<(), DownloadError> {
    for &wait in waits {
        match download_once(client, url, destination) {
            Err((error, true)) => {
                eprintln!("> {error}. Trying again in {} s.", wait.as_secs());
                std::thread::sleep(wait);
            }
            finished => return finished.map_err(|(error, _)| error),
        }
    }
    download_once(client, url, destination).map_err(|(error, _)| error)
}

/// The innermost reason of an error, such as a refused connection.
fn root_cause(mut error: &dyn Error) -> String {
    while let Some(source) = error.source() {
        error = source;
    }
    error.to_string()
}

/// One attempt, and whether its failure may pass: one of the connection or of the server, but not
/// a missing file or a full disk.
fn download_once(
    client: &Client,
    url: &str,
    destination: &Path,
) -> Result<(), (DownloadError, bool)> {
    let network = |reason: String| DownloadError::Network(format!("{url}: {reason}"));
    let mut response = client.get(url).send().map_err(|error| (network(root_cause(&error)), true))?;
    let status = response.status();
    if !status.is_success() {
        let may_pass = status.is_server_error()
            || matches!(status, StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS);
        return Err((network(format!("status {status}")), may_pass));
    }
    // The file takes its name only once it is complete, so a later run cannot take part of a
    // download for the whole.
    crate::output::write_atomically(destination, |file| io::copy(&mut response, file).map(|_| ()))
        .map_err(|error| {
            // Reading the response fails with an error of the HTTP client, and writing does not.
            if error.get_ref().is_some_and(|source| source.is::<reqwest::Error>()) {
                (network(root_cause(&error)), true)
            } else {
                (DownloadError::Io(error, destination.to_path_buf()), false)
            }
        })
}

/// Orchestrates the parallel download of all specified missing PGS IDs.
fn download_missing_files(
    pgs_ids: &[String],
    target_dir: &Path,
) -> Result<Vec<PathBuf>, DownloadError> {
    eprintln!(
        "> Downloading {} missing score files from PGS Catalog...",
        pgs_ids.len()
    );

    let client = Client::builder()
        .user_agent("gnomon-http-client/1.0")
        .build()
        .map_err(|e| DownloadError::Network(format!("Failed to create HTTP client: {e}")))?;

    let multi = Arc::new(MultiProgress::new());
    // Use a progress bar style that does not require the total file size.
    let style = ProgressStyle::with_template("{spinner:.green} [{elapsed_precise}] {msg}")
        .unwrap()
        .progress_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏");

    let results: Result<Vec<_>, DownloadError> = pgs_ids
        .par_iter()
        .map(|id| {
            let path = target_dir.join(format!("{id}.txt.gz"));
            let url = format!(
                "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/{id}/ScoringFiles/Harmonized/{id}_hmPOS_GRCh38.txt.gz"
            );

            let pb = multi.add(ProgressBar::new_spinner());
            pb.set_style(style.clone());
            pb.set_message(format!("Downloading {id}..."));
            pb.enable_steady_tick(Duration::from_millis(100));

            if let Err(error) = download(&client, &url, &path, &RETRY_WAITS) {
                pb.finish_with_message(format!("Failed: {id}"));
                return Err(error);
            }
            pb.finish_with_message(format!("Downloaded {id}"));
            Ok(path)
        })
        .collect();

    results
}
#[derive(Debug)]
pub struct ResolvedScoreFiles {
    pub paths: Vec<PathBuf>,
    pub regions: HashMap<String, GenomicRegion>,
}

fn parse_position_component(component: &str) -> Result<u32, String> {
    let cleaned: String = component
        .chars()
        .filter(|c| !matches!(c, ',' | '_' | ' '))
        .collect();
    if cleaned.is_empty() {
        return Err(format!("Coordinate '{component}' is empty."));
    }
    let value: u64 = cleaned
        .parse()
        .map_err(|_| format!("Coordinate '{component}' is not a valid integer."))?;
    if value == 0 {
        return Err(format!(
            "Coordinate '{component}' must be greater than zero."
        ));
    }
    if value > u32::MAX as u64 {
        return Err(format!(
            "Coordinate '{component}' exceeds the supported range (>{}).",
            u32::MAX
        ));
    }
    Ok(value as u32)
}

fn parse_region_spec(region_str: &str) -> Result<GenomicRegion, DownloadError> {
    let trimmed = region_str.trim();
    let mut parts = trimmed.splitn(2, ':');
    let chr_part = parts.next().unwrap_or("").trim();
    let range_part = parts
        .next()
        .ok_or_else(|| {
            DownloadError::InvalidRegion(format!("Region '{trimmed}' is missing a ':' separator."))
        })?
        .trim();

    if chr_part.is_empty() {
        return Err(DownloadError::InvalidRegion(format!(
            "Region '{trimmed}' is missing a chromosome label."
        )));
    }
    if range_part.is_empty() {
        return Err(DownloadError::InvalidRegion(format!(
            "Region '{trimmed}' is missing position bounds."
        )));
    }

    let mut bounds = range_part.splitn(2, '-');
    let start_str = bounds.next().unwrap_or("").trim();
    let end_str = bounds
        .next()
        .ok_or_else(|| {
            DownloadError::InvalidRegion(format!(
                "Region '{trimmed}' is missing an end coordinate."
            ))
        })?
        .trim();

    if start_str.is_empty() || end_str.is_empty() {
        return Err(DownloadError::InvalidRegion(format!(
            "Region '{trimmed}' must include both start and end coordinates."
        )));
    }

    let chromosome = parse_chromosome_label(chr_part).map_err(|msg| {
        DownloadError::InvalidRegion(format!("Invalid chromosome in region '{trimmed}': {msg}"))
    })?;
    let start = parse_position_component(start_str).map_err(|msg| {
        DownloadError::InvalidRegion(format!(
            "Invalid start coordinate in region '{trimmed}': {msg}"
        ))
    })?;
    let end = parse_position_component(end_str).map_err(|msg| {
        DownloadError::InvalidRegion(format!(
            "Invalid end coordinate in region '{trimmed}': {msg}"
        ))
    })?;

    if start > end {
        return Err(DownloadError::InvalidRegion(format!(
            "Region '{trimmed}' has start coordinate greater than end coordinate."
        )));
    }

    Ok(GenomicRegion {
        chromosome,
        start,
        end,
    })
}

fn split_score_argument(score_arg: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = score_arg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b',' {
            let mut lookahead = i + 1;
            while lookahead < len && bytes[lookahead].is_ascii_whitespace() {
                lookahead += 1;
            }
            if lookahead < len && score_arg[lookahead..].starts_with("PGS") {
                let item = score_arg[start..i].trim();
                if !item.is_empty() {
                    parts.push(item.to_string());
                }
                start = i + 1;
            }
        }
        i += 1;
    }

    let tail = score_arg[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }

    parts
}

fn parse_requested_scores(
    score_arg: &str,
) -> Result<Vec<(String, Option<GenomicRegion>)>, DownloadError> {
    let mut results = Vec::new();

    for raw in split_score_argument(score_arg) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut parts = trimmed.split('|');
        let id_part = parts.next().unwrap_or("").trim();
        let region_part = parts.next().map(|s| s.trim());

        if parts.next().is_some() {
            return Err(DownloadError::InvalidRegion(format!(
                "Score specification '{trimmed}' contains multiple '|' separators."
            )));
        }

        if id_part.is_empty() {
            return Err(DownloadError::InvalidId(trimmed.to_string()));
        }

        let region = if let Some(region_str) = region_part {
            if region_str.is_empty() {
                return Err(DownloadError::InvalidRegion(format!(
                    "Region specification for '{id_part}' is empty."
                )));
            }
            Some(parse_region_spec(region_str)?)
        } else {
            None
        };

        results.push((id_part.to_string(), region));
    }

    Ok(results)
}
