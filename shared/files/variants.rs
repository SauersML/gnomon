//! The VCF and BCF files that a path means: one, or those of a folder, which are the parts of one cohort.

use super::{cloud, is_gcs_path, is_http_path, open_object};
use crate::pipeline_error::PipelineError;
use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn has_variant_extension(path: &Path) -> bool {
    let name = path.to_string_lossy().to_ascii_lowercase();
    [".bcf", ".vcf", ".vcf.gz", ".vcf.bgz"].iter().any(|extension| name.ends_with(extension))
}

/// The files in the folder at `path`. One of Cloud Storage may be written with a star after it, and holds
/// what the folders in it hold.
pub(crate) fn list_folder(path: &Path) -> Result<Vec<PathBuf>, PipelineError> {
    if let Some(uri) = path.to_str().filter(|_| is_gcs_path(path)) {
        let folder = uri.strip_suffix('*').unwrap_or(uri).trim_end_matches('/');
        return Ok(cloud::list_cloud_objects(&format!("{folder}/"))?.into_iter().map(PathBuf::from).collect());
    }
    let failed = |error| PipelineError::Io(format!("Unable to list {}: {error}", path.display()));
    let entries = fs::read_dir(path).map_err(failed)?.map(|entry| entry.map(|entry| entry.path()));
    let mut files = entries.collect::<Result<Vec<PathBuf>, _>>().map_err(failed)?;
    files.retain(|file| file.is_file());
    Ok(files)
}

/// The VCF or BCF at `path`, or those in the folder there, a chromosome's parts in its order.
pub(crate) fn list_variant_paths(path: &Path) -> Result<Vec<PathBuf>, PipelineError> {
    let named = has_variant_extension(path);
    let is_folder = if is_gcs_path(path) {
        // A folder's name may end as a file's does.
        match named.then(|| open_object(path, 0)) {
            None | Some(Err(PipelineError::NotFound(_))) => true,
            Some(opened) => opened.map(|_| false)?,
        }
    } else {
        path.is_dir()
    };
    if !is_folder {
        if named || is_http_path(path) {
            return Ok(vec![path.to_path_buf()]);
        }
        return Err(PipelineError::Io(format!("Path {} is not a recognized variant file or directory", path.display())));
    }
    let mut files = list_folder(path)?;
    files.retain(|file| has_variant_extension(file));
    if files.is_empty() {
        return Err(PipelineError::Io(format!(
            "No variant files found in directory {}: a directory is read as VCF/BCF parts \
             (.vcf, .vcf.gz, .vcf.bgz, .bcf); pass a PLINK or PGEN fileset by its file path",
            path.display()
        )));
    }
    files.sort_by(|a, b| compare_names(&file_name(a), &file_name(b)));
    Ok(files)
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

/// Natural order of variant file names, except that the members of one
/// chromosome split at its pseudoautosomal boundaries follow the chromosome:
/// PAR1, then the non-PAR body, then PAR2. Alphabetically `chrX_non_par` sorts
/// before `chrX_par1`, and streaming the files in that order fails the
/// position-sorted check 21 minutes into a whole-genome fit. Names are
/// compared by their chromosome (the name up to its chromosome token), then
/// by that placement, then in full, so files of one chromosome that carry no
/// PAR token keep their natural order.
fn compare_names(a: &str, b: &str) -> Ordering {
    let (a_key, a_rank) = par_rank(a);
    let (b_key, b_rank) = par_rank(b);
    natord::compare(&a_key, &b_key)
        .then(a_rank.cmp(&b_rank))
        .then_with(|| natord::compare(a, b))
}

/// The name up to and including its chromosome token (`chr1`, `22`, `chrX`,
/// `Y`, `MT`; the whole name when it has none), and where a PAR token places
/// the file on the chromosome: 0 for `par1`, 2 for `par2`, 1 for `non_par`,
/// `nonpar` and files without a token. Tokens sit between `_`, `-` or `.`
/// separators and match in any case, so `chrX_PAR1.bcf`, `chrx-non-par.vcf.gz`
/// and `hgdp1kgp_chrX_par2.shapeit5_common.bcf` all count.
fn par_rank(name: &str) -> (String, u8) {
    let lower = name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| c == '_' || c == '-' || c == '.')
        .filter(|token| !token.is_empty())
        .collect();
    let is_chromosome = |token: &str| {
        let body = token.strip_prefix("chr").unwrap_or(token);
        matches!(body, "x" | "y" | "xy" | "m" | "mt")
            || (!body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut rank = 1;
    let mut key: Option<String> = None;
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "par1" => rank = 0,
            "par2" => rank = 2,
            "nonpar" => rank = 1,
            "non" if tokens.get(i + 1) == Some(&"par") => i += 1,
            token => {
                if key.is_none() && is_chromosome(token) {
                    key = Some(tokens[..=i].join("_"));
                }
            }
        }
        i += 1;
    }
    (key.unwrap_or_else(|| tokens.join("_")), rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A whole-genome callset splits chrX into `chrX_par1`, `chrX_non_par` and `chrX_par2` objects. Named
    /// order streams the body before PAR1, which the position-sorted check rejects.
    #[test]
    fn the_parts_of_a_chromosome_come_in_its_order() {
        let expected = [
            "chrY.par1.vcf.gz",
            "chrY-NON-PAR.vcf.gz",
            "chrY.vcf.gz",
            "hgdp1kgp_chr1.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "hgdp1kgp_chr2.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "hgdp1kgp_chr10.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "hgdp1kgp_chrX_par1.shapeit5_common.bcf",
            "hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf",
            "hgdp1kgp_chrX_par2.shapeit5_common.bcf",
        ];
        let mut names = expected;
        names.reverse();
        names.sort_by(|a, b| compare_names(a, b));
        assert_eq!(names, expected);
        assert_eq!(par_rank("acaf_threshold.chr22.bcf"), ("acaf_threshold_chr22".into(), 1));
        assert_eq!(par_rank("chrX_nonpar.bcf"), ("chrx".into(), 1));
        assert_eq!(par_rank("cohort_part3.vcf.gz"), ("cohort_part3_vcf_gz".into(), 1));
        // The folder of a remote part is no part of its name.
        assert_eq!(file_name(Path::new("gs://bucket/wgs/chrX_par1.bcf")), "chrX_par1.bcf");
    }

    #[test]
    fn a_folder_gives_its_variant_files_in_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        list_variant_paths(dir.path()).expect_err("nothing in it");
        for name in ["chrX_non_par.bcf", "chrX_par1.bcf", "chr22.BCF", "notes.txt"] {
            fs::write(dir.path().join(name), "").expect("write");
        }
        fs::create_dir(dir.path().join("older.vcf")).expect("a folder");
        let listed = list_variant_paths(dir.path()).expect("a listing");
        assert_eq!(listed.iter().map(|path| file_name(path)).collect::<Vec<_>>(), ["chr22.BCF", "chrX_par1.bcf", "chrX_non_par.bcf"]);
        for itself in [listed[0].as_path(), Path::new("https://host/cohort?key=1")] {
            assert_eq!(list_variant_paths(itself).expect("one file"), [itself]);
        }
        list_variant_paths(&dir.path().join("notes.txt")).expect_err("no variant file");
    }
}
