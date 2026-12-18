//! Scores of the PGS Catalog, by their IDs.

use crate::files;
use crate::output::write_atomically;
use crate::score::types::{GenomicRegion, parse_chromosome_label};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};

/// The files of the scores that an argument names, and the regions that some of them are restricted to.
#[derive(Debug)]
pub struct ResolvedScoreFiles {
    pub paths: Vec<PathBuf>,
    pub regions: HashMap<String, GenomicRegion>,
}

/// The score files of `score_arg`, PGS Catalog IDs separated by commas that may each name a region, as
/// `PGS000001 | chr1:1,000-2,000` does. Those that `scores_dir` does not hold yet are downloaded to it.
pub fn resolve_and_download_scores(
    score_arg: &str,
    scores_dir: &Path,
) -> Result<ResolvedScoreFiles, Box<dyn Error + Send + Sync>> {
    let scores = requested_scores(score_arg)?;
    let paths: Vec<PathBuf> = scores.keys().map(|id| scores_dir.join(format!("{id}.txt.gz"))).collect();
    let missing: Vec<(&String, &PathBuf)> = scores.keys().zip(&paths).filter(|(_, path)| !path.exists()).collect();
    if !missing.is_empty() {
        eprintln!("> Downloading {} score(s) of the PGS Catalog to {}", missing.len(), scores_dir.display());
    }
    missing.into_par_iter().try_for_each(|(id, path)| {
        let url = format!(
            "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/{id}/ScoringFiles/Harmonized/{id}_hmPOS_GRCh38.txt.gz"
        );
        download(&url, path).map_err(|error| format!("The score {id} could not be downloaded: {error}"))?;
        eprintln!("> Downloaded {id}");
        Ok::<_, String>(())
    })?;
    let regions = scores.into_iter().filter_map(|(id, region)| Some((id, region?))).collect();
    Ok(ResolvedScoreFiles { paths, regions })
}

/// Copies the object at `url` to `path`, which appears only once it is whole, so that a later run cannot
/// take part of a download for a score.
fn download(url: &str, path: &Path) -> io::Result<()> {
    let mut object = files::stream(url);
    write_atomically(path, |file| io::copy(&mut object, file).map(drop))
}

/// The scores that `argument` names, each with the region it is restricted to.
fn requested_scores(argument: &str) -> Result<BTreeMap<String, Option<GenomicRegion>>, String> {
    let mut scores: BTreeMap<String, Option<GenomicRegion>> = BTreeMap::new();
    for item in items(argument) {
        let (id, region) = match item.split_once('|') {
            Some((id, region)) => (id.trim(), Some(parse_region(region.trim())?)),
            None => (item.trim(), None),
        };
        let digits = id.strip_prefix("PGS").unwrap_or_default();
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(format!("'{id}' is neither a file nor the ID of a score in the PGS Catalog, such as PGS000001."));
        }
        let known = scores.entry(id.to_string()).or_default();
        if let (Some(known), Some(region)) = (*known, region)
            && known != region
        {
            return Err(format!("The score {id} is asked for in two regions, {known} and {region}. Name it with one."));
        }
        *known = known.or(region);
    }
    Ok(scores)
}

/// The parts of `argument` between the commas ahead of a further ID. The others lie within a number, as in
/// `chrX:1,000-2,000`.
fn items(argument: &str) -> Vec<String> {
    let mut items: Vec<String> = Vec::new();
    for part in argument.split(',') {
        match items.last_mut() {
            Some(item) if !part.trim_start().starts_with("PGS") => {
                item.push(',');
                item.push_str(part);
            }
            _ => items.push(part.to_string()),
        }
    }
    items
}

/// The region that `text` names, such as `chrX:1,000-2,000`. It holds both its ends.
fn parse_region(text: &str) -> Result<GenomicRegion, String> {
    let wrong = |why: &str| format!("The region '{text}' has to be like chr1:1,000-2,000, and {why}.");
    let (chromosome, bounds) = text.split_once(':').ok_or_else(|| wrong("it has no colon"))?;
    let (start, end) = bounds.split_once('-').ok_or_else(|| wrong("it has no hyphen"))?;
    let chromosome = parse_chromosome_label(chromosome)
        .map_err(|_| wrong(&format!("'{}' is no chromosome", chromosome.trim())))?;
    let position = |text: &str| {
        let digits: String = text.chars().filter(|c| !matches!(c, ',' | '_' | ' ')).collect();
        let position = digits.parse::<u32>().ok().filter(|&position| position > 0);
        position.ok_or_else(|| wrong(&format!("'{}' is no position", text.trim())))
    };
    let (start, end) = (position(start)?, position(end)?);
    if start > end {
        return Err(wrong("it ends ahead of its start"));
    }
    Ok(GenomicRegion { chromosome, start, end })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::tests::serve_http_responses;

    #[test]
    fn scores_are_named_by_their_ids_and_regions() {
        let region = |chromosome, start, end| Some(GenomicRegion { chromosome, start, end });
        let scores = requested_scores("PGS000003 | chrX:1,000-2,000, PGS000001|1:100-200,PGS000002 , PGS000001").unwrap();
        let expected = [("PGS000001", region(1, 100, 200)), ("PGS000002", None), ("PGS000003", region(23, 1000, 2000))];
        assert_eq!(scores, BTreeMap::from(expected.map(|(id, region)| (id.to_string(), region))));

        for (argument, why) in [
            ("PGS000001 | chr1:10-20, PGS000001 | chr1:30-40", "two regions, chr1:10-20 and chr1:30-40"),
            ("my_PGS_weights.tsv", "neither a file nor the ID"),
            ("PGS000001,", "'PGS000001,'"),
            ("", "''"),
            ("PGS000001 | chr1", "no colon"),
            ("PGS000001 | chr1:10", "no hyphen"),
            ("PGS000001 | :10-20", "'' is no chromosome"),
            ("PGS000001 | chrW:10-20", "'chrW' is no chromosome"),
            ("PGS000001 | chr1:-20", "'' is no position"),
            ("PGS000001 | chr1:0-20", "'0' is no position"),
            ("PGS000001 | chr1:10-5,000,000,000", "'5,000,000,000' is no position"),
            ("PGS000001 | chr1:10-20 | chr2:1-2", "'20 | chr2:1-2' is no position"),
            ("PGS000001 | chr1:20-10", "ends ahead of its start"),
        ] {
            let refused = requested_scores(argument).expect_err(argument);
            assert!(refused.contains(why), "{argument}: {refused}");
        }
    }

    #[test]
    fn a_score_file_appears_only_once_it_is_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scores/PGS000001.txt.gz");
        let answered = |answer: &str| {
            let (url, server) = serve_http_responses(vec![format!("HTTP/1.1 {answer}")]);
            let downloaded = download(&url, &path);
            server.join().unwrap();
            downloaded.map_err(|error| (url, error.to_string()))
        };
        let (url, error) = answered("404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap_err();
        assert!(error.contains("404") && error.contains(&url), "{error}");
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 0);
        answered("200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nscores").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "scores");
    }
}
