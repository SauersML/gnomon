//! Opens genotypes by the path that names them.

use super::cohort::{Cohort, Filesets, Opened};
use super::{BedCalls, CallSource, PgenCalls, VariantCalls};
use crate::files::{has_variant_extension, is_gcs_path, is_remote_path, list_folder, open_object};
use crate::filters::no_filter;
use crate::pipeline_error::PipelineError;
use crate::reader::VariantFile;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The extensions of a fileset's files with the calls, with the variants and with the people.
const BED: [&str; 3] = ["bed", "bim", "fam"];
const PGEN: [&str; 3] = ["pgen", "pvar", "psam"];

/// What a path names.
#[derive(Debug, PartialEq, Eq)]
pub enum Named {
    /// PLINK 1 filesets, by their prefixes.
    Bed(Vec<PathBuf>),
    /// PLINK 2 filesets, by their prefixes.
    Pgen(Vec<PathBuf>),
    /// A VCF or BCF file, or a folder with some.
    Variants(PathBuf),
    /// Those of a folder with more than one of the kinds above, each of which it asks in this order for the
    /// chromosomes that none before it holds.
    Several { folder: PathBuf, kinds: Vec<Named> },
}

impl Named {
    /// Each kind of genotypes that it names.
    pub fn kinds(&self) -> &[Self] {
        match self {
            Self::Several { kinds, .. } => kinds,
            one => std::slice::from_ref(one),
        }
    }

    /// What the files of its kind are called.
    fn files(&self) -> &'static str {
        match self {
            Self::Bed(_) => ".bed",
            Self::Pgen(_) => ".pgen",
            Self::Variants(_) | Self::Several { .. } => "VCF or BCF",
        }
    }

    /// Whether VCF or BCF files are among its genotypes.
    pub fn has_variant_files(&self) -> bool {
        self.kinds().iter().any(|kind| matches!(kind, Self::Variants(_)))
    }

    /// Whether PLINK filesets are among its genotypes.
    pub fn has_filesets(&self) -> bool {
        self.kinds().iter().any(|kind| !matches!(kind, Self::Variants(_)))
    }

    /// Whether the records of its first kind say which filters they failed. PLINK 1 filesets after that refuse to
    /// be opened without the calls that failed one, once a chromosome is needed from them.
    pub fn has_filter(&self) -> bool {
        !matches!(self.kinds()[0], Self::Bed(_))
    }

    /// Opens its hard calls.
    pub fn open_hard_calls(&self) -> Result<Box<dyn CallSource>, PipelineError> {
        self.open(false, PgenCalls::hard_calls, &|calls| Ok(calls.hard_calls()))
    }

    /// Opens its calls with the dosages they hold. Those inside the blocks of a gVCF take their bases from
    /// the genome at `reference`. The calls of records that failed a filter are missing when `failed_missing`.
    pub fn open_dosages(&self, failed_missing: bool, reference: Option<&Path>) -> Result<Box<dyn CallSource>, PipelineError> {
        self.open(failed_missing, |calls| calls, &|calls| match reference {
            Some(genome) => calls.with_reference(genome),
            None => Ok(calls),
        })
    }

    fn open(
        &self,
        failed_missing: bool,
        pgen: fn(PgenCalls) -> PgenCalls,
        variants: &dyn Fn(VariantCalls) -> Result<VariantCalls, PipelineError>,
    ) -> Result<Box<dyn CallSource>, PipelineError> {
        Ok(match self {
            Self::Bed(prefixes) if failed_missing => return Err(PipelineError::Compute(no_filter(&prefixes[0]))),
            Self::Bed(prefixes) => Box::new(BedCalls::open(prefixes)?),
            Self::Pgen(prefixes) => Box::new(pgen(PgenCalls::open(prefixes)?).failed_calls_missing(failed_missing)),
            Self::Variants(path) => Box::new(variants(VariantCalls::open(path)?)?.failed_calls_missing(failed_missing)),
            Self::Several { folder, kinds } => Box::new(Self::cohort(folder, kinds, failed_missing, pgen, variants)?),
        })
    }

    /// The cohort of a `folder` with files of several `kinds`.
    fn cohort(
        folder: &Path,
        kinds: &[Self],
        failed_missing: bool,
        pgen: fn(PgenCalls) -> PgenCalls,
        variants: &dyn Fn(VariantCalls) -> Result<VariantCalls, PipelineError>,
    ) -> Result<Cohort, PipelineError> {
        let filesets = |prefixes: &[PathBuf], members: [&'static str; 3], kind: fn(Vec<PathBuf>) -> Self| Filesets {
            members,
            prefixes: prefixes.to_vec(),
            open: Box::new(move |some: &[PathBuf]| -> Opened { kind(some.to_vec()).open(failed_missing, pgen, &|calls| Ok(calls)) }),
        };
        let others = kinds[1..].iter().filter_map(|kind| match kind {
            Self::Bed(prefixes) => Some(filesets(prefixes, BED, Self::Bed)),
            Self::Pgen(prefixes) => Some(filesets(prefixes, PGEN, Self::Pgen)),
            // Those come first.
            Self::Variants(_) | Self::Several { .. } => None,
        });
        let first = (kinds[0].files(), kinds[0].open(failed_missing, pgen, variants)?);
        Ok(Cohort::new(folder, first, others.collect()))
    }

    /// The one kind that gives every chromosome, which of several is the first if its filesets list all of them.
    /// What a VCF beside filesets holds only a pass tells.
    pub(crate) fn sole(&self) -> Result<Option<&Self>, PipelineError> {
        match self {
            Self::Several { folder, kinds } if !self.has_variant_files() => {
                let mut cohort = Self::cohort(folder, kinds, false, PgenCalls::hard_calls, &|calls| Ok(calls))?;
                Ok(cohort.first_suffices()?.then_some(&kinds[0]))
            }
            Self::Several { .. } => Ok(None),
            one => Ok(Some(one)),
        }
    }
}

/// Opens the hard calls of the genotypes that `path` names. The calls of records that failed a filter are
/// missing when `failed_missing`, which PLINK 1 filesets cannot say.
pub fn open_hard_calls(path: &Path, failed_missing: bool) -> Result<Box<dyn CallSource>, PipelineError> {
    open(path, failed_missing, PgenCalls::hard_calls, &|calls| Ok(calls.hard_calls()))
}

/// Opens the genotypes at `path` as [`open_hard_calls`] does, but with the dosages they hold, and with the
/// rows inside a gVCF's blocks also where no genome gives the base.
pub(crate) fn open_to_project(path: &Path, failed_missing: bool) -> Result<Box<dyn CallSource>, PipelineError> {
    open(path, failed_missing, |calls| calls, &|calls| Ok(calls.with_unknown_bases()))
}

fn open(
    path: &Path,
    failed_missing: bool,
    pgen: fn(PgenCalls) -> PgenCalls,
    variants: &dyn Fn(VariantCalls) -> Result<VariantCalls, PipelineError>,
) -> Result<Box<dyn CallSource>, PipelineError> {
    named(path)?.open(failed_missing, pgen, variants)
}

/// What `path`, local or remote, names: a VCF or BCF file by its name, a PLINK 1 or PLINK 2 fileset by any
/// of its files or by its prefix, or what [`in_folder`] finds in a folder. A prefix that both kinds of
/// fileset share names the PLINK 1 one.
pub fn named(path: &Path) -> Result<Named, PipelineError> {
    let text = path.to_string_lossy().to_ascii_lowercase();
    if path.is_dir() || is_gcs_path(path) && (text.ends_with('/') || text.ends_with("/*")) {
        return in_folder(path, &list_folder(path)?, lists_people);
    }
    let remote = is_remote_path(path);
    if has_variant_extension(path) || remote && text.ends_with(".bgz") {
        return Ok(Named::Variants(path.to_path_buf()));
    }
    // A server is asked for a small file, in case it can only send whole ones.
    let member = |extension: &str| PathBuf::from(format!("{}.{extension}", path.display()));
    let asked = if remote { ["bim", "pvar"] } else { ["bed", "pgen"] };
    let [first, second] = asked.map(member);
    let named = match text.rsplit('.').next() {
        Some("bed" | "bim" | "fam") => Named::Bed(vec![path.with_extension("")]),
        Some("pgen" | "pvar" | "psam") => Named::Pgen(vec![path.with_extension("")]),
        _ if is_there(&first)? => Named::Bed(vec![path.to_path_buf()]),
        _ if is_there(&second)? => Named::Pgen(vec![path.to_path_buf()]),
        _ if remote => {
            return Err(PipelineError::Io(format!("There is neither '{}' nor '{}'.", first.display(), second.display())));
        }
        _ => {
            let problem = if path.exists() { "this file is not named as one with genotypes" } else { "no such file or PLINK/PGEN fileset" };
            return Err(PipelineError::Io(format!(
                "{problem}: {}. Genotypes are a PLINK fileset (.bed/.bim/.fam or .pgen/.pvar/.psam), a VCF (.vcf, .vcf.gz), a BCF (.bcf), a folder of these, or a consumer (DTC) text file (.txt or .csv, also as .gz or .zip).",
                path.display()
            )));
        }
    };
    // What a remote fileset lacks its server says when it is opened.
    if remote { Ok(named) } else { complete(path, named, Path::is_file) }
}

/// `named`, which `path` names, unless a file of its filesets is not there.
fn complete(path: &Path, named: Named, is_there: impl Fn(&Path) -> bool) -> Result<Named, PipelineError> {
    let (prefixes, members) = match &named {
        Named::Bed(prefixes) => (prefixes, BED),
        Named::Pgen(prefixes) => (prefixes, PGEN),
        Named::Variants(_) | Named::Several { .. } => return Ok(named),
    };
    let files_of = |prefix: &PathBuf| members.map(|member| PathBuf::from(format!("{}.{member}", prefix.display())));
    let missing = prefixes.iter().flat_map(files_of).find(|file| !is_there(file));
    match missing {
        None => Ok(named),
        Some(missing) => Err(PipelineError::Io(format!(
            "'{}' does not name a complete PLINK fileset (.bed/.bim/.fam or .pgen/.pvar/.psam): there is no '{}'.",
            path.display(),
            missing.display()
        ))),
    }
}

/// Whether there is a file at `member`. A server that does not answer leaves open which genotypes a prefix
/// means.
fn is_there(member: &Path) -> Result<bool, PipelineError> {
    if !is_remote_path(member) {
        return Ok(member.is_file());
    }
    match open_object(member, 0) {
        Ok(_) => Ok(true),
        Err(PipelineError::NotFound(_)) => Ok(false),
        Err(error) => Err(PipelineError::Io(format!(
            "Which fileset is meant is not known, since '{}' could not be asked for. A .bed or .pgen file given by its whole name is taken without asking. {error}",
            member.display()
        ))),
    }
}

/// Whether the VCF or BCF at `path` has people, and is not a list of sites.
fn lists_people(path: &Path) -> Result<bool, PipelineError> {
    let file = VariantFile::open(path).map_err(|error| PipelineError::Io(error.to_string()))?;
    Ok(file.sample_names().next().is_some())
}

/// The genotypes among the `files` of `folder`, which are one cohort: its VCF and BCF files, its PLINK 1
/// filesets and its PLINK 2 ones, chromosome 2 ahead of chromosome 10. Beside filesets, VCFs without people are
/// no genotypes, and nor is a .bed that has neither a .bim nor a .fam, which lists intervals.
fn in_folder(
    folder: &Path,
    files: &[PathBuf],
    lists_people: impl Fn(&Path) -> Result<bool, PipelineError>,
) -> Result<Named, PipelineError> {
    let there: HashSet<&Path> = files.iter().map(PathBuf::as_path).collect();
    let filesets = |table: &str, others: [&str; 2]| {
        let tables = files.iter().filter(|file| file.extension().is_some_and(|end| end == table));
        let of_filesets = tables.filter(|file| others.iter().any(|other| there.contains(&*file.with_extension(other))));
        let mut prefixes: Vec<PathBuf> = of_filesets.map(|file| file.with_extension("")).collect();
        prefixes.sort_by(|a, b| natord::compare(&a.to_string_lossy(), &b.to_string_lossy()));
        prefixes
    };
    let (beds, pgens) = (filesets("bed", ["bim", "fam"]), filesets("pgen", ["pvar", "psam"]));
    let mut variants: Vec<&PathBuf> = files.iter().filter(|file| has_variant_extension(file)).collect();
    if !(beds.is_empty() && pgens.is_empty()) {
        // The headers are read up to the first with people.
        let mut listed = variants.iter().map(|file| lists_people(file));
        if listed.find(|listed| !matches!(listed, Ok(false))).transpose()?.is_none() {
            variants.clear();
        }
    }
    let of_variants = (!variants.is_empty()).then(|| Named::Variants(folder.to_path_buf()));
    let of_filesets = [(!beds.is_empty()).then_some(Named::Bed(beds)), (!pgens.is_empty()).then_some(Named::Pgen(pgens))];
    let mut kinds = std::iter::once(of_variants).chain(of_filesets).flatten();
    let first = kinds.next().ok_or_else(|| {
        PipelineError::Io(format!(
            "There is no VCF or BCF file and no PLINK fileset (.bed/.bim/.fam or .pgen/.pvar/.psam) in {}.",
            folder.display()
        ))
    })?;
    // What a fileset of the other kinds lacks is said when it is needed.
    let mut kinds: Vec<Named> = std::iter::once(complete(folder, first, |file| there.contains(file))?).chain(kinds).collect();
    Ok(if kinds.len() == 1 { kinds.remove(0) } else { Named::Several { folder: folder.to_path_buf(), kinds } })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tests::serve;

    #[test]
    fn a_path_names_what_lies_there() {
        let dir = tempfile::tempdir().expect("tempdir");
        let at = |name: &str| dir.path().join(name);
        let write = |name: &str, text: &str| std::fs::write(at(name), text).expect("write");
        let of = |path: PathBuf| named(&path).expect("named");
        let refused = |path: PathBuf, reason: &str| {
            let refusal = named(&path).expect_err(reason).to_string();
            assert!(refusal.contains(reason), "{refusal}");
        };
        for (prefix, members) in
            [("a.chr10", "bed bim fam"), ("a.chr2", "bed bim fam"), ("b.v1", "pgen pvar psam"), ("both", "bed bim fam pgen pvar psam")]
        {
            members.split(' ').for_each(|member| write(&format!("{prefix}.{member}"), ""));
        }
        let beds = |names: &[&str]| Named::Bed(names.iter().map(|name| at(name)).collect());

        assert_eq!(of(at("a.chr2.bim")), beds(&["a.chr2"]));
        let refusal = open_hard_calls(&at("a.chr2.bim"), true).err().expect("a refusal").to_string();
        assert!(refusal.starts_with("--set-failed-calls-missing needs") && refusal.contains("a.chr2"), "{refusal}");
        assert_eq!(of(at("a.chr2")), beds(&["a.chr2"]));
        assert_eq!(of(at("both")), beds(&["both"]));
        assert_eq!(of(at("b.v1")), Named::Pgen(vec![at("b.v1")]));
        assert_eq!(of(at("b.v1.psam")), Named::Pgen(vec![at("b.v1")]));
        // Neither intervals nor sites without people are genotypes.
        write("targets.bed", "");
        write("notes.md", "");
        let sites = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";
        write("sites.vcf", &format!("{sites}\n"));
        let pgens = Named::Pgen(vec![at("b.v1"), at("both")]);
        let folder = dir.path().to_path_buf();
        let several = |kinds: Vec<Named>| Named::Several { folder: folder.clone(), kinds };
        assert_eq!(of(folder.clone()), several(vec![beds(&["a.chr2", "a.chr10", "both"]), pgens]));
        refused(at("nothing"), "no such file");
        refused(at("notes.md"), "not named as one with genotypes");
        refused(at("targets"), "there is no");
        write("a.chr3.bed", "");
        write("a.chr3.bim", "");
        refused(folder.clone(), "a.chr3.fam");
        write("a.chr3.fam", "");
        write("calls.vcf", &format!("{sites}\tFORMAT\tP0\n"));
        assert_eq!(of(at("calls.vcf")), Named::Variants(at("calls.vcf")));
        assert_eq!(of(folder.clone()).kinds()[0], Named::Variants(folder.clone()));
        // These are not there to be asked for.
        let remote = |name: &str| PathBuf::from(format!("http://127.0.0.1:1/{name}"));
        assert_eq!(of(remote("calls.BCF")), Named::Variants(remote("calls.BCF")));
        assert_eq!(of(remote("cohort.chr2.fam")), Named::Bed(vec![remote("cohort.chr2")]));
        assert_eq!(of(remote("cohort.chr2.pvar")), Named::Pgen(vec![remote("cohort.chr2")]));
    }

    #[test]
    fn a_folder_of_a_bucket_holds_what_the_folders_in_it_do() {
        let folder = Path::new("gs://bucket/cohort/*");
        let files = |names: &[&str]| -> Vec<PathBuf> { names.iter().map(|name| Path::new("gs://bucket/cohort").join(name)).collect() };
        let of = |names: &[&str], people: bool| in_folder(folder, &files(names), |_| Ok(people));
        let pgens = ["sites/all.vcf.gz", "targets.bed", "c10.pgen", "c10.pvar", "c10.psam", "parts/c2.pgen", "parts/c2.pvar", "parts/c2.psam"];
        assert_eq!(of(&pgens, false).expect("filesets"), Named::Pgen(files(&["c10", "parts/c2"])));
        let kinds = vec![Named::Variants(folder.to_path_buf()), Named::Pgen(files(&["c10", "parts/c2"]))];
        assert_eq!(of(&pgens, true).expect("a VCF"), Named::Several { folder: folder.to_path_buf(), kinds });
        assert_eq!(of(&pgens[..2], true).expect("a VCF"), Named::Variants(folder.to_path_buf()));
        let refusal = of(&pgens[..4], false).expect_err("no .psam").to_string();
        assert!(refusal.contains("there is no 'gs://bucket/cohort/c10.psam'"), "{refusal}");
        of(&["README", "targets.bed"], true).expect_err("no genotypes");
    }

    /// A prefix with 404 in it, so that no message can pass for the server's answer.
    #[test]
    fn a_remote_prefix_means_a_pgen_only_where_there_is_no_bim() {
        let served = |files: &[&'static str]| {
            let files = files.iter().map(|&name| (name, b"1 v 0 1 A G\n".to_vec())).collect();
            PathBuf::from(format!("{}/cohort404", serve(files, true).0))
        };
        let both = served(&["/cohort404.bim", "/cohort404.pvar"]);
        assert_eq!(named(&both).expect("both"), Named::Bed(vec![both]));
        let pgen = served(&["/cohort404.pvar"]);
        assert_eq!(named(&pgen).expect("a .pgen"), Named::Pgen(vec![pgen]));
        let neither = named(&served(&[])).expect_err("neither").to_string();
        assert!(neither.starts_with("There is neither") && neither.contains("cohort404.pvar"), "{neither}");
        // Nobody listens there, so whether it has a .bim is not known.
        let unknown = named(Path::new("http://127.0.0.1:1/cohort404")).expect_err("no answer").to_string();
        assert!(unknown.contains("could not be asked for") && unknown.contains("cohort404.bim"), "{unknown}");
    }
}
