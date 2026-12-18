//! Opens genotypes by the path that names them.

use super::{BedCalls, CallSource, PgenCalls, VariantCalls};
use crate::files::{has_variant_extension, list_variant_paths};
use crate::filters::no_filter;
use crate::pipeline_error::PipelineError;
use std::path::{Path, PathBuf};

/// What a path names.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Named {
    /// PLINK 1 filesets, by their prefixes.
    Bed(Vec<PathBuf>),
    /// PLINK 2 filesets, by their prefixes.
    Pgen(Vec<PathBuf>),
    /// A VCF or BCF file, or a directory or a Cloud Storage prefix that holds some.
    Variants(PathBuf),
}

/// Opens the hard calls of the genotypes at `path`, local or remote: a PLINK 1 or PLINK 2 fileset
/// by any of its files or by its prefix, or a VCF or BCF file. A directory is one cohort, split
/// over its VCF and BCF files or, when it holds none, over its PLINK 1 filesets, or else over its PLINK 2
/// ones. The calls of records that failed a filter are missing when `failed_missing`, which PLINK 1 filesets
/// cannot say.
pub fn open_hard_calls(path: &Path, failed_missing: bool) -> Result<Box<dyn CallSource>, PipelineError> {
    open(path, failed_missing, PgenCalls::hard_calls, VariantCalls::hard_calls)
}

/// Opens the genotypes at `path` as [`open_hard_calls`] does, but with the dosages they hold, and with the
/// rows inside a gVCF's blocks also where no genome gives the base.
pub(crate) fn open_to_project(path: &Path, failed_missing: bool) -> Result<Box<dyn CallSource>, PipelineError> {
    open(path, failed_missing, |calls| calls, VariantCalls::with_unknown_bases)
}

fn open(
    path: &Path,
    failed_missing: bool,
    pgen: fn(PgenCalls) -> PgenCalls,
    variants: fn(VariantCalls) -> VariantCalls,
) -> Result<Box<dyn CallSource>, PipelineError> {
    Ok(match named(path)? {
        Named::Bed(_) if failed_missing => return Err(PipelineError::Compute(no_filter(path))),
        Named::Bed(prefixes) => Box::new(BedCalls::open(&prefixes)?),
        Named::Pgen(prefixes) => Box::new(pgen(PgenCalls::open(&prefixes)?).failed_calls_missing(failed_missing)),
        Named::Variants(path) => Box::new(variants(VariantCalls::open(&path)?).failed_calls_missing(failed_missing)),
    })
}

/// What `path`, local or remote, names, by what lies there.
pub(crate) fn named(path: &Path) -> Result<Named, PipelineError> {
    if path.is_dir() {
        let [beds, pgens] = [filesets_in(path, "bed")?, filesets_in(path, "pgen")?];
        return Ok(if list_variant_paths(path).is_ok() || beds.is_empty() && pgens.is_empty() {
            Named::Variants(path.to_path_buf())
        } else if beds.is_empty() {
            Named::Pgen(pgens)
        } else {
            Named::Bed(beds)
        });
    }
    let text = path.to_string_lossy().to_ascii_lowercase();
    let remote = text.contains("://");
    if has_variant_extension(path) || (remote && [".bgz", "/", "/*"].iter().any(|end| text.ends_with(end))) {
        return Ok(Named::Variants(path.to_path_buf()));
    }
    let member = |extension: &str| PathBuf::from(format!("{}.{extension}", path.display()));
    Ok(match text.rsplit('.').next() {
        Some("pgen" | "pvar" | "psam") => Named::Pgen(vec![path.with_extension("")]),
        Some("bed" | "bim" | "fam") => Named::Bed(vec![path.with_extension("")]),
        // A prefix that both kinds of fileset share names the PLINK 1 one, as it does for a score.
        _ if !remote && !member("bed").is_file() && member("pgen").is_file() => Named::Pgen(vec![path.to_path_buf()]),
        _ => Named::Bed(vec![path.to_path_buf()]),
    })
}

/// The prefixes of the filesets in `directory` whose genotypes are in a `.table`, chromosome 2 ahead of
/// chromosome 10.
fn filesets_in(directory: &Path, table: &str) -> Result<Vec<PathBuf>, PipelineError> {
    let failed = |err| PipelineError::Io(format!("Unable to list {}: {err}", directory.display()));
    let mut prefixes = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        if path.extension().is_some_and(|end| end == table) && path.is_file() {
            prefixes.push(path.with_extension(""));
        }
    }
    prefixes.sort_by(|a, b| natord::compare(&a.to_string_lossy(), &b.to_string_lossy()));
    Ok(prefixes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_names_what_lies_there() {
        let dir = tempfile::tempdir().expect("tempdir");
        let at = |name: &str| dir.path().join(name);
        let touch = |name: &str| std::fs::write(at(name), "").expect("write");
        let of = |path: PathBuf| named(&path).expect("named");
        for name in ["a.chr10.bed", "a.chr2.bed", "b.v1.pgen", "both.bed", "both.pgen"] {
            touch(name);
        }
        let beds = |names: &[&str]| Named::Bed(names.iter().map(|name| at(name)).collect());

        assert_eq!(of(at("a.chr2.bim")), beds(&["a.chr2"]));
        let refusal = open_hard_calls(&at("a.chr2.bim"), true).err().expect("a refusal").to_string();
        assert!(refusal.starts_with("--set-failed-calls-missing needs") && refusal.contains("a.chr2.bim"), "{refusal}");
        assert_eq!(of(at("a.chr2")), beds(&["a.chr2"]));
        assert_eq!(of(at("both")), beds(&["both"]));
        assert_eq!(of(at("b.v1")), Named::Pgen(vec![at("b.v1")]));
        assert_eq!(of(at("b.v1.psam")), Named::Pgen(vec![at("b.v1")]));
        assert_eq!(of(dir.path().to_path_buf()), beds(&["a.chr2", "a.chr10", "both"]));
        touch("calls.vcf.gz");
        assert_eq!(of(at("calls.vcf.gz")), Named::Variants(at("calls.vcf.gz")));
        assert_eq!(of(dir.path().to_path_buf()), Named::Variants(dir.path().to_path_buf()));
        for remote in ["gs://bucket/cohort/", "gs://bucket/cohort/*", "https://host/calls.BCF"] {
            assert_eq!(of(PathBuf::from(remote)), Named::Variants(PathBuf::from(remote)));
        }
        let prefix = PathBuf::from("gs://bucket/cohort.chr2");
        assert_eq!(of(PathBuf::from("gs://bucket/cohort.chr2.bed")), Named::Bed(vec![prefix.clone()]));
        assert_eq!(of(prefix.clone()), Named::Bed(vec![prefix]));
    }
}
