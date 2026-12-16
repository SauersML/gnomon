//! What a path says of the PLINK 1.9 or PLINK 2 fileset it names.

use crate::files::open_text_source;
use std::path::{Path, PathBuf};

/// The file extensions that make up a PLINK 1.9 or PLINK 2 fileset.
pub const FILESET_EXTENSIONS: [&str; 6] = ["bed", "bim", "fam", "pgen", "pvar", "psam"];

/// The extension of the genotype table of the fileset whose member `path_str` names, or `None` for
/// a bare prefix.
pub fn named_table(path_str: &str) -> Option<&'static str> {
    match &path_str[strip_fileset_extension(path_str).len()..] {
        "" => None,
        ".bed" | ".bim" | ".fam" => Some("bed"),
        _ => Some("pgen"),
    }
}

/// Strips a trailing fileset extension, if present, leaving the shared prefix.
///
/// Only the extensions above are stripped. Fileset prefixes routinely contain
/// dots of their own — All of Us ships `acaf_threshold.chr22.pgen`, whose
/// prefix is `acaf_threshold.chr22` — so truncating at the last dot would turn
/// a sibling lookup into `acaf_threshold.pvar` and silently miss the file.
pub fn strip_fileset_extension(path_str: &str) -> &str {
    if let Some((base, ext)) = path_str.rsplit_once('.')
        && FILESET_EXTENSIONS.contains(&ext)
        && !base.ends_with('/')
    {
        return base;
    }
    path_str
}

/// The genotype table, `.bed` or `.pgen`, of the fileset that `path` means.
///
/// A named member decides, since PLINK 1.9 and PLINK 2 may each have a fileset of one
/// prefix, with other genotypes. A bare prefix means the `.bed` when there is one.
/// Remote prefixes are probed by opening the `.bim`, which is metadata-only for
/// the object stores we support — one request per fileset, not a download.
pub fn genotype_table(path: &Path) -> Result<PathBuf, String> {
    let bed = apply_extension(path, "bed")?;
    let pgen = apply_extension(path, "pgen")?;
    let is_pgen = match path.to_str().and_then(named_table) {
        Some(extension) => extension == "pgen",
        None if is_remote_path(path) => {
            let bim = apply_extension(path, "bim")?;
            match open_text_source(&bim) {
                Ok(_) => false,
                Err(_) if open_text_source(&apply_extension(path, "pvar")?).is_ok() => true,
                Err(error) => return Err(format!("{}: {error}", bim.display())),
            }
        }
        None => !bed.is_file() && pgen.is_file(),
    };
    Ok(if is_pgen { pgen } else { bed })
}

fn is_remote_path(path: &Path) -> bool {
    path.to_str().is_some_and(|s| {
        s.starts_with("gs://") || s.starts_with("http://") || s.starts_with("https://")
    })
}

fn apply_extension(path: &Path, extension: &str) -> Result<PathBuf, String> {
    let text = path.to_str().ok_or_else(|| format!("The path '{}' is not UTF-8.", path.display()))?;
    Ok(PathBuf::from(format!("{}.{extension}", strip_fileset_extension(text))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The member alone decides: these remote files are not there to be asked for.
    #[test]
    fn a_named_member_decides_the_table_of_a_remote_fileset() {
        for (member, table) in [("bed", "bed"), ("bim", "bed"), ("fam", "bed"), ("pgen", "pgen"), ("pvar", "pgen"), ("psam", "pgen")] {
            let prefix = "http://127.0.0.1:1/cohort.chr22";
            let named = genotype_table(Path::new(&format!("{prefix}.{member}"))).expect("a table");
            assert_eq!(named, Path::new(&format!("{prefix}.{table}")));
            assert_eq!(named_table(&format!("bucket/cohort.chr22.{member}")), Some(table));
        }
        for prefix in ["bucket/cohort", "bucket/cohort.chr22", "bucket/.bed"] {
            assert_eq!(named_table(prefix), None, "{prefix}");
        }
    }
}
