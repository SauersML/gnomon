//! What a path says of the PLINK 1.9 or PLINK 2 fileset it names.

use crate::files::open_text_source;
use crate::pipeline_error::PipelineError;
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
/// A remote one is asked for its `.bim`, which costs a request and no download, and has a `.pgen`
/// only where the server says that there is no `.bim`: any other failure leaves open which
/// genotypes the prefix means.
pub fn genotype_table(path: &Path) -> Result<PathBuf, String> {
    let bed = apply_extension(path, "bed")?;
    let pgen = apply_extension(path, "pgen")?;
    let is_pgen = match path.to_str().and_then(named_table) {
        Some(extension) => extension == "pgen",
        None if is_remote_path(path) => {
            let there = |member: &Path| match open_text_source(member) {
                Ok(_) => Ok(true),
                Err(PipelineError::NotFound(_)) => Ok(false),
                Err(error) => Err(format!(
                    "Which fileset '{}' names is not known, since '{}' could not be asked for. Its .bed or .pgen file, given by its whole name, is taken without asking. {error}",
                    path.display(),
                    member.display()
                )),
            };
            let (bim, pvar) = (apply_extension(path, "bim")?, apply_extension(path, "pvar")?);
            if there(&bim)? {
                false
            } else if there(&pvar)? {
                true
            } else {
                return Err(format!("There is neither '{}' nor '{}'.", bim.display(), pvar.display()));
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
    use crate::reader::tests::serve;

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

    /// A prefix with 404 in it, so that no message can pass for the server's answer.
    #[test]
    fn a_remote_prefix_means_a_pgen_only_where_there_is_no_bim() {
        let served = |files: &[&'static str]| {
            let files = files.iter().map(|&name| (name, b"1 v 0 1 A G\n".to_vec())).collect();
            format!("{}/cohort404", serve(files, true).0)
        };
        let table = |prefix: &str| genotype_table(Path::new(prefix)).map(|table| table.display().to_string());
        let both = served(&["/cohort404.bim", "/cohort404.pvar"]);
        assert_eq!(table(&both), Ok(format!("{both}.bed")));
        let pgen = served(&["/cohort404.pvar"]);
        assert_eq!(table(&pgen), Ok(format!("{pgen}.pgen")));
        let neither = table(&served(&[])).unwrap_err();
        assert!(neither.starts_with("There is neither") && neither.contains("cohort404.pvar"), "{neither}");
        // Nobody listens there, so whether it has a .bim is not known.
        let unknown = table("http://127.0.0.1:1/cohort404").unwrap_err();
        assert!(unknown.contains("could not be asked for") && unknown.contains("cohort404.bim"), "{unknown}");
    }
}
