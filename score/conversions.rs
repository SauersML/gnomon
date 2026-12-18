//! The conversions of a genotype file, kept so that each is made once.
//!
//! They lie in one folder, and each is a folder in it, named by a key of its options and a key of the
//! file's size and time of change: an edited file, or another option, is another conversion. It is written
//! under a private name and renamed into place once it is complete. So a reader, a second run at the same
//! time, or a run after one that was killed never finds a part of one.

use super::genotype_convert::without_format_extension;
use crate::output::{create_temporary, rename_replacing};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// How long a folder under a private name goes without a change before it counts as left behind by a run
/// that was killed. A run that lives keeps writing its files.
const LEFT_BEHIND: Duration = Duration::from_secs(24 * 60 * 60);

/// One conversion of a file.
pub(super) struct Conversion {
    /// The folder of the file's conversions.
    kept: PathBuf,
    /// The keys of its options and of the file.
    options: String,
    file: String,
}

fn key(of: &[u8]) -> String {
    hex::encode(&Sha256::digest(of)[..8])
}

/// The size and the time of change of the file at `path`, which tell it from an edited one.
pub(super) fn version_of(path: &Path) -> io::Result<String> {
    let version = fs::metadata(path).and_then(|file| Ok(format!("{} {:?}", file.len(), file.modified()?)));
    version.map_err(|err| io::Error::new(err.kind(), format!("'{}' cannot be read: {err}", path.display())))
}

/// The input's file name without the extension of its format.
pub(super) fn stem_of(input: &Path) -> String {
    without_format_extension(input).file_name().unwrap_or_default().to_string_lossy().into_owned()
}

impl Conversion {
    /// The conversion of `input` with `options`. It is kept beside the input or, for a run whose outputs go
    /// elsewhere, in `root`. That has the conversions of inputs from anywhere, so the name of the folder
    /// holds a key of the input's path there.
    pub(super) fn of(input: &Path, options: &str, root: Option<&Path>) -> io::Result<Self> {
        let (stem, file) = (stem_of(input), key(version_of(input)?.as_bytes()));
        let kept = match root {
            None => input.with_file_name(format!("{stem}.gnomon_cache")),
            Some(root) => {
                let place = key(fs::canonicalize(input)?.as_os_str().as_encoded_bytes());
                root.join(format!("{stem}.{place}.gnomon_cache"))
            }
        };
        Ok(Self { kept, options: key(options.as_bytes()), file })
    }

    /// Where its files are.
    pub(super) fn folder(&self) -> PathBuf {
        self.kept.join(format!("{}-{}", self.options, self.file))
    }

    pub(super) fn exists(&self) -> bool {
        self.folder().is_dir()
    }

    /// Has `convert` write it into an empty folder, and puts that into place.
    pub(super) fn make(
        &self,
        convert: impl FnOnce(&Path) -> Result<(), Box<dyn Error + Send + Sync>>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        fs::create_dir_all(&self.kept).map_err(|err| {
            format!("The conversion cannot be kept in '{}': {err}. Name another place with --out PREFIX.", self.kept.display())
        })?;
        self.remove_left_behind(LEFT_BEHIND);
        let folder = self.folder();
        let (written, ()) = create_temporary(&self.kept, folder.file_name().unwrap_or_default(), |path| fs::create_dir(path))?;
        let made = convert(&written).and_then(|()| Ok(self.publish(&written)?));
        // Neither is there after a success: it has been renamed, and the other folder is not empty.
        let _ = fs::remove_dir_all(&written);
        let _ = fs::remove_dir(&self.kept);
        made
    }

    fn publish(&self, written: &Path) -> io::Result<()> {
        // The converter leaves its files to the system's cache. A crash after the rename could cut them short.
        for entry in fs::read_dir(written)? {
            let path = entry?.path();
            if path.is_file() {
                // Opened for writing: Windows cannot flush a read-only handle.
                OpenOptions::new().write(true).open(path)?.sync_all()?;
            }
        }
        let folder = self.folder();
        match rename_replacing(written, &folder) {
            // Another run has made it in the meantime.
            Err(_) if folder.is_dir() => {}
            Err(err) => return Err(io::Error::new(err.kind(), format!("'{}' could not be put into place: {err}", folder.display()))),
            Ok(()) => {}
        }
        // Those of earlier versions of the file are not asked for again.
        for entry in fs::read_dir(&self.kept)?.flatten() {
            let same_options = entry.file_name().to_string_lossy().starts_with(&format!("{}-", self.options));
            if same_options && entry.path() != folder {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        Ok(())
    }

    /// Removes the folders under a private name in which nothing has changed for `long`.
    fn remove_left_behind(&self, long: Duration) {
        for entry in fs::read_dir(&self.kept).into_iter().flatten().flatten() {
            let (path, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
            let idle = || last_change(&path).is_some_and(|last| last.elapsed().is_ok_and(|idle| idle >= long));
            if name.starts_with('.') && name.ends_with(".tmp") && idle() {
                let _ = fs::remove_dir_all(&path);
            }
        }
    }
}

/// When the folder at `path` or a file in it last changed.
fn last_change(path: &Path) -> Option<SystemTime> {
    let files = fs::read_dir(path).ok()?.flatten().map(|entry| entry.path());
    files.chain([path.to_path_buf()]).filter_map(|path| fs::metadata(path).ok()?.modified().ok()).max()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(folder: &Path) -> Vec<String> {
        let entries = fs::read_dir(folder).expect("read_dir");
        let mut names: Vec<String> = entries.map(|entry| entry.expect("entry").file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    fn write_a_file(folder: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
        Ok(fs::write(folder.join("genotypes.bed"), b"calls")?)
    }

    #[test]
    fn a_conversion_is_found_until_its_file_or_an_option_changes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("sample.vcf.gz");
        fs::write(&input, b"one").expect("write");
        let of = |options: &str| Conversion::of(&input, options, None).expect("a conversion");
        let (first, other) = (of("GRCh38"), of("GRCh37"));
        assert!(!first.exists());
        for conversion in [&first, &other] {
            conversion.make(write_a_file).expect("made");
        }
        assert!(of("GRCh38").exists() && first.folder() != other.folder());
        let kept = dir.path().join("sample.gnomon_cache");
        assert_eq!(names(&kept).len(), 2);
        assert_eq!(names(&first.folder()), ["genotypes.bed"]);

        // An edited file is another one, whose conversion takes the place of the one with the same options.
        fs::write(&input, b"another").expect("write");
        assert!(!of("GRCh38").exists());
        of("GRCh38").make(write_a_file).expect("made");
        assert!(of("GRCh38").exists() && !first.exists() && other.exists());
        assert_eq!(names(&kept).len(), 2);
    }

    #[test]
    fn a_failed_conversion_leaves_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("sample.bcf");
        fs::write(&input, b"calls").expect("write");
        let failed = Conversion::of(&input, "", None).expect("a conversion").make(|folder| {
            write_a_file(folder)?;
            Err("the converter failed".into())
        });
        assert_eq!(failed.expect_err("an error").to_string(), "the converter failed");
        assert_eq!(names(dir.path()), ["sample.bcf"]);
        let missing = Conversion::of(&dir.path().join("absent.txt"), "", None).err().expect("an error").to_string();
        assert!(missing.contains("absent.txt' cannot be read"), "{missing}");
    }

    #[test]
    fn runs_at_the_same_time_share_one_conversion() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("sample.txt");
        fs::write(&input, b"calls").expect("write");
        let conversion = Conversion::of(&input, "", None).expect("a conversion");
        std::thread::scope(|scope| {
            let runs: Vec<_> = (0..8).map(|_| scope.spawn(|| conversion.make(write_a_file).map_err(|err| err.to_string()))).collect();
            for run in runs {
                run.join().expect("a thread").expect("made");
            }
        });
        assert_eq!(names(&conversion.folder()), ["genotypes.bed"]);
        assert_eq!(names(&conversion.kept).len(), 1);
    }

    #[test]
    fn only_folders_left_behind_long_ago_are_removed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("sample.txt");
        fs::write(&input, b"calls").expect("write");
        let conversion = Conversion::of(&input, "", None).expect("a conversion");
        conversion.make(write_a_file).expect("made");
        let killed = conversion.kept.join(".0123-4567.42.1.tmp");
        fs::create_dir(&killed).expect("create");
        write_a_file(&killed).expect("write");
        conversion.remove_left_behind(LEFT_BEHIND);
        assert!(killed.exists());
        conversion.remove_left_behind(Duration::ZERO);
        assert!(!killed.exists() && conversion.exists());
    }

    #[test]
    fn a_shared_folder_keeps_inputs_of_one_name_apart() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("results").join("gnomon_score_cache");
        let folders = ["a", "b"].map(|place| {
            let input = dir.path().join(place).join("sample.vcf");
            fs::create_dir(dir.path().join(place)).expect("create");
            fs::write(&input, b"calls").expect("write");
            let conversion = Conversion::of(&input, "", Some(&root)).expect("a conversion");
            conversion.make(write_a_file).expect("made");
            conversion.kept
        });
        assert_ne!(folders[0], folders[1]);
        assert!(names(&root).iter().all(|name| name.starts_with("sample.") && name.ends_with(".gnomon_cache")));
        assert_eq!(names(&dir.path().join("a")), ["sample.vcf"]);
    }
}
