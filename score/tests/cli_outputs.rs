//! `--out PREFIX` and atomic publication, exercised through the real binary on
//! the `data/testdata/ld` fixture (200 samples x 1500 variants).
//!
//! Each test stages its own copy of the inputs, and proves what a run wrote by
//! comparing directory snapshots taken before and after it.

use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

/// `gnomon <name>`, for a test to add arguments to.
pub(super) fn command(name: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gnomon"));
    command.arg(name);
    command
}

/// Copies the fixture fileset into `dir` as `cohort.{bed,bim,fam}` and writes a
/// native score file `w.tsv` over every seventh variant. Returns the genotype
/// prefix and the score file.
pub(super) fn stage_inputs(dir: &Path) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
    fs::create_dir_all(dir)?;
    for ext in ["bed", "bim", "fam"] {
        fs::copy(
            fixture.join(format!("ld.{ext}")),
            dir.join(format!("cohort.{ext}")),
        )?;
    }
    let bim = fs::read_to_string(fixture.join("ld.bim"))?;
    let mut score = String::from("variant_id\teffect_allele\tother_allele\tw\n");
    for (index, line) in bim.lines().enumerate().step_by(7) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let weight = (index % 13) as f64 * 0.25 - 1.5;
        score.push_str(&format!(
            "{}:{}\t{}\t{}\t{weight}\n",
            fields[0], fields[3], fields[4], fields[5]
        ));
    }
    let score_path = dir.join("w.tsv");
    fs::write(&score_path, score)?;
    Ok((dir.join("cohort"), score_path))
}

/// Every file under `root`, keyed by its path relative to `root`.
fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = fs::read(&path).expect("read");
                files.insert(path.strip_prefix(root).expect("under root").to_path_buf(), bytes);
            }
        }
    }
    files
}

pub(super) fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = OsString::from(prefix.as_os_str());
    path.push(".");
    path.push(suffix);
    PathBuf::from(path)
}

pub(super) fn run(name: &str, cwd: &Path, args: &[&OsStr]) -> Output {
    command(name)
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn gnomon")
}

pub(super) fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "gnomon failed with {:?}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Makes a directory read-only for the life of the guard.
#[cfg(unix)]
struct ReadOnly(PathBuf);

#[cfg(unix)]
impl ReadOnly {
    fn new(dir: &Path) -> Self {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o555)).expect("chmod 555");
        Self(dir.to_path_buf())
    }
}

#[cfg(unix)]
impl Drop for ReadOnly {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
    }
}

#[test]
fn terms_out_writes_only_the_prefixed_sex_table() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, _) = stage_inputs(&inputs)?;
    let work = tmp.path().join("work");
    fs::create_dir(&work)?;
    let inputs_before = snapshot(&inputs);

    let prefix = tmp.path().join("results").join("eur");
    assert_success(&run(
        "sex",
        &work,
        &[
            OsStr::new("--out"),
            prefix.as_os_str(),
            genotypes.as_os_str(),
        ],
    ));

    assert_eq!(snapshot(&inputs), inputs_before, "the input directory changed");
    assert!(snapshot(&work).is_empty(), "the working directory changed");
    let results = snapshot(&tmp.path().join("results"));
    assert_eq!(
        results.keys().collect::<Vec<_>>(),
        [Path::new("eur.sex.tsv")]
    );

    // --out moves the table; it must not change it.
    let default_inputs = tmp.path().join("default");
    let (default_genotypes, _) = stage_inputs(&default_inputs)?;
    assert_success(&run(
        "sex",
        &work,
        &[default_genotypes.as_os_str()],
    ));
    assert_eq!(
        results[Path::new("eur.sex.tsv")],
        fs::read(default_inputs.join("cohort.sex.tsv"))?
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn terms_out_succeeds_on_a_read_only_input_directory() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, _) = stage_inputs(&inputs)?;
    let _read_only = ReadOnly::new(&inputs);
    let inputs_before = snapshot(&inputs);

    let prefix = tmp.path().join("results").join("eur");
    assert_success(&run(
        "sex",
        tmp.path(),
        &[
            OsStr::new("--out"),
            prefix.as_os_str(),
            genotypes.as_os_str(),
        ],
    ));

    assert!(fs::metadata(with_suffix(&prefix, "sex.tsv"))?.len() > 0);
    assert_eq!(snapshot(&inputs), inputs_before);
    Ok(())
}

/// Runs with different prefixes agree, and runs without `--out` that publish
/// over one another beside the inputs still leave one complete table.
#[test]
fn concurrent_terms_runs_agree_and_leave_no_partial_table() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, _) = stage_inputs(&inputs)?;
    let prefixes = ["results/a/eur", "results/b/eur", "results/b/afr"]
        .map(|prefix| tmp.path().join(prefix));

    let mut commands: Vec<Command> = prefixes
        .iter()
        .map(|prefix| {
            let mut command = command("sex");
            command.arg("--out").arg(prefix).arg(&genotypes);
            command
        })
        .collect();
    for _ in 0..2 {
        let mut command = command("sex");
        command.arg(&genotypes);
        commands.push(command);
    }
    let children = commands
        .iter_mut()
        .map(|command| {
            command
                .current_dir(tmp.path())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for child in children {
        assert_success(&child.wait_with_output()?);
    }

    let default_table = fs::read(inputs.join("cohort.sex.tsv"))?;
    assert!(!default_table.is_empty());
    for prefix in &prefixes {
        assert_eq!(
            fs::read(with_suffix(prefix, "sex.tsv"))?,
            default_table,
            "{} differs",
            prefix.display()
        );
    }
    let leftovers: Vec<PathBuf> = snapshot(tmp.path())
        .into_keys()
        .filter(|path| path.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    Ok(())
}

#[test]
fn terms_out_rejects_a_directory_or_remote_prefix() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, _) = stage_inputs(&tmp.path().join("inputs"))?;
    for prefix in ["results/", "gs://bucket/eur"] {
        let output = run(
            "sex",
            tmp.path(),
            &[
                OsStr::new("--out"),
                OsStr::new(prefix),
                genotypes.as_os_str(),
            ],
        );
        assert!(!output.status.success(), "--out {prefix} was accepted");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--out"), "--out {prefix}: {stderr}");
    }
    assert!(!tmp.path().join("results").exists());
    Ok(())
}

#[test]
fn score_out_writes_only_under_the_prefix_directory() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, score) = stage_inputs(&inputs)?;
    let work = tmp.path().join("work");
    fs::create_dir(&work)?;
    let inputs_before = snapshot(&inputs);

    let prefix = tmp.path().join("results").join("eur");
    assert_success(&run(
        "score",
        &work,
        &[
            score.as_os_str(),
            genotypes.as_os_str(),
            OsStr::new("--out"),
            prefix.as_os_str(),
        ],
    ));

    assert_eq!(snapshot(&inputs), inputs_before, "the input directory changed");
    assert!(snapshot(&work).is_empty(), "the working directory changed");
    let results = snapshot(&tmp.path().join("results"));
    for path in results.keys() {
        assert!(
            [Path::new("eur.sscore"), Path::new("eur.matched.tsv")].contains(&path.as_path())
                || path.starts_with("gnomon_score_cache"),
            "unexpected output {}",
            path.display()
        );
    }

    // --out moves the results; it must not change them.
    let default_inputs = tmp.path().join("default");
    let (default_genotypes, default_score) = stage_inputs(&default_inputs)?;
    assert_success(&run(
        "score",
        &work,
        &[default_score.as_os_str(), default_genotypes.as_os_str()],
    ));
    assert_eq!(
        results.get(Path::new("eur.sscore")).expect("eur.sscore"),
        &fs::read(default_inputs.join("cohort_w.sscore"))?
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn score_out_succeeds_on_a_read_only_input_directory() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, score) = stage_inputs(&inputs)?;
    let _read_only = ReadOnly::new(&inputs);
    let inputs_before = snapshot(&inputs);

    let prefix = tmp.path().join("results").join("eur");
    assert_success(&run(
        "score",
        tmp.path(),
        &[
            score.as_os_str(),
            genotypes.as_os_str(),
            OsStr::new("--out"),
            prefix.as_os_str(),
        ],
    ));

    assert!(fs::metadata(with_suffix(&prefix, "sscore"))?.len() > 0);
    assert_eq!(snapshot(&inputs), inputs_before);
    Ok(())
}

/// A score file needs nothing written beside it.
#[cfg(target_os = "linux")]
#[test]
fn a_read_only_score_directory_is_scored() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, _) = stage_inputs(&tmp.path().join("genotypes"))?;
    let scores = tmp.path().join("scores");
    let (_, score) = stage_inputs(&scores)?;
    let _read_only = ReadOnly::new(&scores);
    let scores_before = snapshot(&scores);
    let cache_home = tmp.path().join("xdg-cache");

    let output = command("score")
        .current_dir(tmp.path())
        .env("XDG_CACHE_HOME", &cache_home)
        .arg(&score)
        .arg(&genotypes)
        .output()?;
    assert_success(&output);

    assert!(tmp.path().join("genotypes").join("cohort_w.sscore").is_file());
    assert_eq!(snapshot(&scores), scores_before);
    Ok(())
}

#[test]
fn concurrent_score_runs_with_different_out_prefixes_agree() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, score) = stage_inputs(&tmp.path().join("inputs"))?;
    // The last two prefixes share a directory.
    let prefixes = [
        "results/a/eur",
        "results/b/eur",
        "results/shared/one",
        "results/shared/two",
    ]
    .map(|prefix| tmp.path().join(prefix));

    let children = prefixes
        .iter()
        .map(|prefix| {
            command("score")
                .current_dir(tmp.path())
                .arg(&score)
                .arg(&genotypes)
                .arg("--out")
                .arg(prefix)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for child in children {
        assert_success(&child.wait_with_output()?);
    }

    let first = fs::read(with_suffix(&prefixes[0], "sscore"))?;
    for prefix in &prefixes[1..] {
        assert_eq!(
            fs::read(with_suffix(prefix, "sscore"))?,
            first,
            "{} differs",
            prefix.display()
        );
    }
    let leftovers: Vec<PathBuf> = snapshot(&tmp.path().join("results"))
        .into_keys()
        .filter(|path| path.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    Ok(())
}

/// The fixture's native score text as a PGS Catalog scoring file without a pgs_id.
fn catalog_text(native: &str) -> String {
    let mut text =
        String::from("chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\n");
    for row in native.lines().skip(1) {
        text.push_str(&row.replacen(':', "\t", 1));
        text.push('\n');
    }
    text
}

/// Rows that are not weights of one variant stop a run before it scores, with every file that has
/// some in one message. A dominant row is a weight of one variant.
#[test]
fn all_score_files_with_joint_rows_are_named_at_once() -> TestResult {
    let dir = tempdir()?;
    let (genotypes, native) = stage_inputs(dir.path())?;
    let additive = catalog_text(&fs::read_to_string(native)?);
    let scores = dir.path().join("scores");
    fs::create_dir(&scores)?;
    fs::write(scores.join("additive.txt"), &additive)?;
    for (name, column) in [("one.txt", "is_haplotype"), ("two.txt", "is_interaction"), ("three.txt", "is_dominant")] {
        let marked: String = additive
            .lines()
            .enumerate()
            .map(|(row, line)| match row {
                0 => format!("{line}\t{column}\n"),
                _ => format!("{line}\t{}\n", if row <= 2 { "True" } else { "False" }),
            })
            .collect();
        fs::write(scores.join(name), marked)?;
    }
    let output = run("score", dir.path(), &[scores.as_os_str(), genotypes.as_os_str()]);
    let messages = String::from_utf8(output.stderr)?;
    assert!(!output.status.success(), "{messages}");
    for said in ["one.txt: 2 for a haplotype", "two.txt: 2 for an interaction", "2 score file(s)"] {
        assert!(messages.contains(said), "{said}: {messages}");
    }
    assert!(!messages.contains("additive.txt: ") && !messages.contains("three.txt: "), "{messages}");
    assert!(!dir.path().join("cohort_scores.sscore").exists(), "nothing is scored");
    Ok(())
}

/// Swaps each row's effect and other allele: the same size, other scores.
fn swap_alleles(text: &str, first_allele_column: usize) -> String {
    let mut swapped = String::with_capacity(text.len());
    for (index, row) in text.lines().enumerate() {
        let mut fields: Vec<&str> = row.split('\t').collect();
        if index > 0 {
            fields.swap(first_allele_column, first_allele_column + 1);
        }
        swapped.push_str(&fields.join("\t"));
        swapped.push('\n');
    }
    swapped
}

/// A score file replaced by a newer version under an older timestamp, as `rsync -t`
/// and `cp -p` leave it, is scored as the newer version: a repeat run gives what a
/// run on fresh copies with no cache gives.
#[test]
fn a_score_file_updated_under_an_older_timestamp_is_scored_as_updated() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, native) = stage_inputs(&inputs)?;
    let catalog = inputs.join("catalog.txt");
    fs::write(&catalog, catalog_text(&fs::read_to_string(&native)?))?;

    for (score, first_allele_column) in [(native, 1), (catalog, 2)] {
        let stem = score.file_stem().expect("score stem").to_os_string();
        let sscore_name = format!("cohort_{}.sscore", stem.to_string_lossy());
        let sscore = inputs.join(&sscore_name);
        let cache_home = tmp.path().join("xdg").join(&stem);
        let score_run = |score: &Path, genotypes: &Path, cache_home: &Path| {
            command("score")
                .current_dir(tmp.path())
                .env("XDG_CACHE_HOME", cache_home)
                .arg(score)
                .arg(genotypes)
                .output()
        };

        assert_success(&score_run(&score, &genotypes, &cache_home)?);
        let before = fs::read(&sscore)?;

        let modified = fs::metadata(&score)?.modified()?;
        let original = fs::read_to_string(&score)?;
        let updated = swap_alleles(&original, first_allele_column);
        assert_eq!(updated.len(), original.len());
        fs::write(&score, &updated)?;
        fs::File::options()
            .write(true)
            .open(&score)?
            .set_times(fs::FileTimes::new().set_modified(modified))?;
        assert_eq!(fs::metadata(&score)?.modified()?, modified);

        fs::remove_file(&sscore)?;
        assert_success(&score_run(&score, &genotypes, &cache_home)?);
        let repeat = fs::read(&sscore)?;
        assert!(
            repeat != before,
            "{}: the old version was scored",
            score.display()
        );

        // A catalog file without a pgs_id is labelled by its directory's name, so the
        // fresh copy sits in a directory of the same name.
        let fresh = tmp.path().join("fresh").join(&stem).join("inputs");
        let (fresh_genotypes, _) = stage_inputs(&fresh)?;
        let fresh_score = fresh.join(score.file_name().expect("score name"));
        fs::write(&fresh_score, &updated)?;
        assert_success(&score_run(
            &fresh_score,
            &fresh_genotypes,
            &tmp.path().join("xdg-fresh").join(&stem),
        )?);
        assert!(
            repeat == fs::read(fresh.join(&sscore_name))?,
            "{}: a repeat run differs from a cold run",
            score.display()
        );
    }
    Ok(())
}

#[test]
fn score_out_rejects_a_directory_or_remote_prefix() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, score) = stage_inputs(&tmp.path().join("inputs"))?;
    for prefix in ["results/", "gs://bucket/eur"] {
        let output = run(
            "score",
            tmp.path(),
            &[
                score.as_os_str(),
                genotypes.as_os_str(),
                OsStr::new("--out"),
                OsStr::new(prefix),
            ],
        );
        assert!(!output.status.success(), "--out {prefix} was accepted");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--out"), "--out {prefix}: {stderr}");
    }
    assert!(!tmp.path().join("results").exists());
    Ok(())
}

#[cfg(unix)]
#[test]
fn score_without_out_refuses_a_read_only_input_directory_before_scoring() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, score) = stage_inputs(&inputs)?;
    let _read_only = ReadOnly::new(&inputs);
    let before = snapshot(&inputs);

    let output = command("score")
        .current_dir(tmp.path())
        .env("XDG_CACHE_HOME", tmp.path().join("xdg-cache"))
        .arg(&score)
        .arg(&genotypes)
        .output()?;

    // Permission bits do not bind root, so there is nothing to observe.
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("cannot write"), "{stderr}");
    assert!(stderr.contains("cohort_w.sscore"), "{stderr}");
    assert!(stderr.contains("--out PREFIX"), "{stderr}");
    assert!(!stderr.contains("> Writing"), "the run scored before refusing: {stderr}");
    assert_eq!(snapshot(&inputs), before);
    Ok(())
}

#[cfg(unix)]
#[test]
fn terms_without_out_refuses_a_read_only_input_directory_before_inference() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    let (genotypes, _) = stage_inputs(&inputs)?;
    let _read_only = ReadOnly::new(&inputs);
    let before = snapshot(&inputs);

    let output = run("sex", tmp.path(), &[genotypes.as_os_str()]);

    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("cannot write"), "{stderr}");
    assert!(stderr.contains("sex.tsv"), "{stderr}");
    assert!(stderr.contains("--out PREFIX"), "{stderr}");
    assert!(
        !stderr.contains("Genome build:"),
        "inference ran before refusing: {stderr}"
    );
    assert_eq!(snapshot(&inputs), before);
    Ok(())
}

/// `cohort.bed` is scored as named, although a directory `cohort` holds a fileset of other calls.
/// Each part is shorter than what a reader takes from the disk at once.
#[test]
fn a_directory_named_like_a_file_is_scored_to_the_end_of_every_part() -> TestResult {
    let tmp = tempdir()?;
    let parts = tmp.path().join("cohort.vcf.gz");
    fs::create_dir(&parts)?;
    let mut table = String::from("variant_id\teffect_allele\tother_allele\tS\n");
    for chromosome in [1, 2] {
        let mut text = format!(
            "##fileformat=VCFv4.2\n##contig=<ID={chromosome}>\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1\n"
        );
        for site in 1..=20 {
            text += &format!("{chromosome}\t{site}000\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n");
            table += &format!("{chromosome}:{site}000\tG\tA\t1\n");
        }
        let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
        writer.write_all(text.as_bytes())?;
        fs::write(parts.join(format!("chr{chromosome}.vcf.gz")), writer.finish()?)?;
    }
    let weights = tmp.path().join("w.tsv");
    fs::write(&weights, table)?;
    let out = tmp.path().join("scored");
    let options = ["--build", "38", "--emit-components", "--out"].map(OsStr::new);
    let mut args = vec![weights.as_os_str(), parts.as_os_str()];
    args.extend(options);
    args.push(out.as_os_str());
    assert_success(&run("score", tmp.path(), &args));
    let scores = fs::read_to_string(with_suffix(&out, "sscore"))?;
    assert_eq!(scores.lines().last(), Some("P1\t40.0\t0"), "{scores}");
    Ok(())
}

#[test]
fn a_named_bed_is_scored_beside_a_directory_of_its_name() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, score) = stage_inputs(tmp.path())?;
    let score_of = |genotypes: &Path, out: &str| {
        let out = tmp.path().join("results").join(out);
        let args = [score.as_os_str(), genotypes.as_os_str(), OsStr::new("--out"), out.as_os_str()];
        assert_success(&run("score", tmp.path(), &args));
        fs::read_to_string(with_suffix(&out, "sscore"))
    };
    let bed = with_suffix(&genotypes, "bed");
    let expected = score_of(&bed, "alone")?;

    stage_inputs(&genotypes)?;
    let mut others = fs::read(&bed)?;
    others[3..].iter_mut().for_each(|calls| *calls = !*calls);
    fs::write(genotypes.join("cohort.bed"), others)?;
    assert_eq!(score_of(&bed, "beside")?, expected);
    assert_ne!(score_of(&genotypes, "directory")?, expected);
    Ok(())
}

/// A member names its own fileset, although the other PLINK has one of the same prefix with other
/// calls. The prefix alone means the `.bed`, and the `.pgen` once there is no `.bed`.
#[test]
fn a_named_member_says_which_fileset_is_scored() -> TestResult {
    let tmp = tempdir()?;
    let (genotypes, score) = stage_inputs(tmp.path())?;
    let score_of = |genotypes: &Path| {
        let results = tempdir()?;
        let out = results.path().join("scores");
        let [out_flag, build_flag, build] = ["--out", "--build", "38"].map(OsStr::new);
        let args = [score.as_os_str(), genotypes.as_os_str(), out_flag, out.as_os_str(), build_flag, build];
        assert_success(&run("score", tmp.path(), &args));
        fs::read_to_string(with_suffix(&out, "sscore"))
    };
    let bed = with_suffix(&genotypes, "bed");
    let mut others = fs::read(&bed)?;
    others[3..].iter_mut().for_each(|calls| *calls = !*calls);
    fs::write(&bed, others)?;
    let of_bed = score_of(&bed)?;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
    for ext in ["pgen", "pvar", "psam"] {
        fs::copy(fixture.join(format!("ld_p.{ext}")), with_suffix(&genotypes, ext))?;
    }
    let of_pgen = score_of(&with_suffix(&genotypes, "pgen"))?;
    assert_ne!(of_pgen, of_bed);
    for (ext, expected) in [("pvar", &of_pgen), ("psam", &of_pgen), ("bed", &of_bed), ("bim", &of_bed), ("fam", &of_bed)] {
        assert_eq!(&score_of(&with_suffix(&genotypes, ext))?, expected, ".{ext}");
    }
    assert_eq!(score_of(&genotypes)?, of_bed);
    for ext in ["bed", "bim", "fam"] {
        fs::remove_file(with_suffix(&genotypes, ext))?;
    }
    assert_eq!(score_of(&genotypes)?, of_pgen);
    Ok(())
}

#[test]
fn score_names_a_missing_genotype_path_as_missing() -> TestResult {
    let tmp = tempdir()?;
    let (_, score) = stage_inputs(&tmp.path().join("inputs"))?;
    let missing = tmp.path().join("no_such_panel");

    let output = run("score", tmp.path(), &[score.as_os_str(), missing.as_os_str()]);

    assert!(!output.status.success(), "a missing genotype path was accepted");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no such file or PLINK/PGEN fileset"), "{stderr}");
    assert!(!stderr.contains("Could not determine input format"), "{stderr}");
    Ok(())
}

/// A run says how many of the sites it scored failed a filter and which, and what it did with their
/// calls. It says nothing where all passed.
#[test]
fn score_says_which_filters_its_sites_failed() -> TestResult {
    let dir = tempdir()?;
    let score = dir.path().join("S.tsv");
    fs::write(&score, "variant_id\teffect_allele\tother_allele\tS\n1:100\tG\tA\t1\n1:200\tG\tA\t10\n1:300\tG\tA\t100\n")?;
    let option = "--set-failed-calls-missing";
    let failed = "> 2 scored site(s) failed a filter (q10 2, s50 1).";
    let used = format!("{failed} Their calls count all the same; to leave them missing, add {option}.");
    let missing = format!("{failed} Their calls are missing.");
    for (name, filters, set_missing, said, row) in [
        ("passed", ["PASS", ".", "PASS"], true, None, "P1\t111.0\t0\n"),
        ("used", ["PASS", "q10", "s50;q10"], false, Some(used.as_str()), "P1\t111.0\t0\n"),
        ("missing", ["PASS", "q10", "s50;q10"], true, Some(missing.as_str()), "P1\t1.0\t2\n"),
    ] {
        let vcf = dir.path().join(format!("{name}.vcf"));
        let mut text = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1\n".to_string();
        let mut pvar = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\n".to_string();
        for (index, filter) in filters.iter().enumerate() {
            let record = format!("1\t{}00\t.\tA\tG\t.\t{filter}", index + 1);
            text.push_str(&format!("{record}\t.\tGT\t0/1\n"));
            pvar.push_str(&format!("{record}\n"));
        }
        fs::write(&vcf, text)?;
        // One heterozygote a record, laid out as in a .bed.
        let pgen = dir.path().join(format!("{name}.pgen"));
        fs::write(&pgen, [0x6c, 0x1b, 0x01, 0b10, 0b10, 0b10])?;
        fs::write(pgen.with_extension("pvar"), pvar)?;
        fs::write(pgen.with_extension("psam"), "#IID\tSEX\nP1\t1\n")?;
        for (format, input) in [("vcf", vcf), ("pgen", pgen)] {
            let out = dir.path().join(format!("{name}_{format}"));
            let mut arguments = vec![score.as_os_str(), input.as_os_str(), OsStr::new("--out"), out.as_os_str()];
            arguments.extend(["--build", "38", "--emit-components"].map(OsStr::new));
            if set_missing {
                arguments.push(OsStr::new(option));
            }
            let output = run("score", dir.path(), &arguments);
            assert_success(&output);
            let messages = String::from_utf8(output.stderr)?;
            let line = messages.lines().find(|line| line.contains("failed a filter"));
            assert_eq!(line, said, "{name} {format}");
            assert!(fs::read_to_string(with_suffix(&out, "sscore"))?.ends_with(row), "{name} {format}");
        }
    }
    Ok(())
}

/// A GP counts by its shares of what it adds up to. A run says once how many calls have one far from 1, a
/// record of two ALTs as one, and nothing of rounded ones, of zeros alone or of a GP beside a DS.
#[test]
fn score_says_how_many_gps_are_far_from_adding_up_to_one() -> TestResult {
    let dir = tempdir()?;
    let score = dir.path().join("S.tsv");
    let weights = "1:100\tG\tA\t1\n1:200\tG\tA\t10\n1:300\tG\tA\t100\n1:300\tT\tA\t1000\n1:400\tG\tA\t10000\n1:500\tG\tA\t100000\n";
    fs::write(&score, format!("variant_id\teffect_allele\tother_allele\tS\n{weights}"))?;
    let header = "##fileformat=VCFv4.3\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
        ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n\
        ##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Probabilities\">\n\
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1\tP2\n";
    let sound = "1\t200\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,0.9,0\t0/0:1,0,0\n\
        1\t400\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/0:0:0.4,0.2,0.2\t0/1:1:0,0.5,0\n";
    let far = "1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0.4,0.2,0.2\t0/1:0,0,0\n\
        1\t300\t.\tA\tG,T\t.\t.\t.\tGT:GP\t0/1:0.2,0.2,0,0,0,0\t1/2:.\n\
        1\t500\t.\tA\tG\t.\t.\t.\tGT:GP\t0/0:0.25,0.5,0.5\t0/1:.\n";
    let warning = "> Warning: 3 call(s) at 3 site(s) have a GP that adds up to less than 0.9 or to more than 1, and count by their shares of that sum. Examples: 1:100, 1:300, 1:500";
    let mut records: Vec<&str> = sound.lines().chain(far.lines()).collect();
    records.sort_unstable();
    let all = records.join("\n") + "\n";
    for (name, records, said, rows) in [
        ("sound", sound, None, "P1\t10.0\t0\nP2\t10000.0\t0\n"),
        ("far", all.as_str(), Some(warning), "P1\t120060.75\t0\nP2\t111100.0\t1\n"),
    ] {
        let vcf = dir.path().join(format!("{name}.vcf"));
        fs::write(&vcf, format!("{header}{records}"))?;
        let out = dir.path().join(name);
        let mut arguments = vec![score.as_os_str(), vcf.as_os_str(), OsStr::new("--out"), out.as_os_str()];
        arguments.extend(["--build", "38", "--emit-components"].map(OsStr::new));
        let output = run("score", dir.path(), &arguments);
        assert_success(&output);
        let messages = String::from_utf8(output.stderr)?;
        let lines: Vec<&str> = messages.lines().filter(|line| line.contains("have a GP")).collect();
        assert_eq!(lines, Vec::from_iter(said), "{name}");
        let scores = fs::read_to_string(with_suffix(&out, "sscore"))?;
        assert!(scores.ends_with(rows), "{name}: {scores}");
    }
    Ok(())
}

/// A genome scores alike read directly, converted for a panel, and from the stored conversion, with
/// the calls of its failed records and without, and each run says how many those are, and that a
/// call without a read is missing. None says what the person's sex is, or where they lack an allele.
#[test]
fn failed_filters_are_treated_alike_with_and_without_a_panel() -> TestResult {
    let dir = tempdir()?;
    let header = "##fileformat=VCFv4.2\n##contig=<ID=1,length=248956422>\n##contig=<ID=X,length=156040895>\n\
        ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"ALT count\">\n\
        ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
        ##FILTER=<ID=q10,Description=\"Quality below 10\">\n\
        ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
        ##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n\
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n";
    let (mut sample, mut panel) = (header.to_string(), header.to_string());
    // The first row names an allele that no variant there has.
    let mut score = "variant_id\teffect_allele\tother_allele\tS\n1:100\tCT\t.\t1\n".to_string();
    // A conversion of fewer than a thousand variants is refused.
    for index in 0..1500 {
        let position = 100 + 10 * index;
        let (filter, genotype) = (["PASS", "q10", "."][index % 3], ["0/1", "1/1"][index % 2]);
        sample.push_str(&format!("1\t{position}\t.\tA\tG\t50\t{filter}\t.\tGT\t{genotype}\n"));
        panel.push_str(&format!("1\t{position}\t.\tA\tG\t.\tPASS\tAC=20;AN=100\tGT\t0/0\n"));
        score.push_str(&format!("1:{position}\tG\tA\t1\n"));
    }
    sample.push_str("1\t15100\t.\tA\tG\t50\tPASS\t.\tGT:DP\t0/0:0\n");
    panel.push_str("1\t15100\t.\tA\tG\t.\tPASS\tAC=20;AN=100\tGT\t0/0\n");
    score.push_str("1:15100\tG\tA\t1\n");
    // No heterozygous call on X tells a man. Calls close to one another count as one.
    for index in 0..200 {
        sample.push_str(&format!("X\t{}\t.\tA\tG\t50\tPASS\t.\tGT\t1/1\n", 3_000_000 + 50_000 * index));
    }
    let reference = format!(">1\n{}\n>X\n{}\n", "A".repeat(20_000), "A".repeat(13_000_000));
    for (name, text) in [("sample.vcf", sample), ("panel.vcf", panel), ("S.tsv", score), ("genome.fa", reference)] {
        fs::write(dir.path().join(name), text)?;
    }
    let option = "--set-failed-calls-missing";
    for (missing, said, row) in [
        (false, "Their calls count all the same", "sample\t2250.0\t1\n"),
        (true, "Their calls are missing", "sample\t1500.0\t501\n"),
    ] {
        for (name, panel) in [("direct", false), ("converted", true), ("stored", true)] {
            let out = format!("{name}_{missing}");
            let mut arguments = vec!["S.tsv", "sample.vcf", "--build", "GRCh38", "--emit-components", "--out", &out];
            if panel {
                arguments.extend(["--panel", "panel.vcf", "--reference", "genome.fa"]);
            }
            if missing {
                arguments.push(option);
            }
            let output = run("score", dir.path(), &arguments.iter().map(OsStr::new).collect::<Vec<_>>());
            assert_success(&output);
            let messages = String::from_utf8([output.stdout, output.stderr].concat())?;
            assert_eq!(messages.contains("Using cached PLINK conversion"), name == "stored", "{messages}");
            assert_eq!(messages.contains("Inferred the sample's sex"), panel, "{messages}");
            if name == "converted" {
                let after = messages.split("Cache stored at '").nth(1).ok_or("no conversion")?;
                let conversion = after.split('\'').next().unwrap_or_default();
                let fam = fs::read_to_string(dir.path().join(conversion).join("genotypes.fam"))?;
                assert_eq!(fam.split_whitespace().nth(4), Some("1"), "a man's {fam}");
            }
            let lost = "1501 of its 1502 rows count. Lost: 1 row with 0.1% of its absolute weight.";
            assert!(messages.contains(lost) && messages.contains("--unmatched-report"), "{messages}");
            assert!(!messages.to_lowercase().contains("male") && !messages.contains("1:100"), "{messages}");
            let line = messages.lines().find(|line| line.contains("failed a filter")).ok_or(messages.clone())?;
            assert!(line.contains("> 500 ") && line.contains("(q10 500)") && line.contains(said), "{out}: {line}");
            // A conversion counts the records of its input, also where the sex check, which reads
            // the file before it, has counted the calls.
            let one = if panel { "> Warning: 1 record(s) " } else { "> Warning: 1 call(s) " };
            let told = messages.lines().any(|line| line.starts_with(one) && line.contains("has no data for them"));
            assert!(told, "{out}: {messages}");
            let scores = fs::read_to_string(dir.path().join(format!("{out}.sscore")))?;
            assert!(scores.ends_with(row), "{out}: {scores}");
        }
    }

    // One call on X tells nothing, and the run says so.
    let sample = fs::read_to_string(dir.path().join("sample.vcf"))?;
    let kept = |line: &&str| !line.starts_with("X\t") || line.starts_with("X\t3000000\t");
    fs::write(dir.path().join("few.vcf"), sample.split_inclusive('\n').filter(kept).collect::<String>())?;
    let arguments = ["S.tsv", "few.vcf", "--build", "GRCh38", "--panel", "panel.vcf", "--reference", "genome.fa"];
    let output = run("score", dir.path(), &arguments.map(OsStr::new));
    assert_success(&output);
    let messages = String::from_utf8(output.stderr)?;
    assert!(messages.contains("does not tell the sample's sex") && !messages.contains("Inferred"), "{messages}");

    // Heterozygous calls on X that failed a filter make him a woman, unless they are missing.
    let mut noisy = String::new();
    for line in sample.split_inclusive('\n') {
        noisy.push_str(line);
        if let Some(position) = line.strip_prefix("X\t").and_then(|rest| rest.split('\t').next()) {
            let position = position.parse::<u32>()? + 25_000;
            noisy.push_str(&format!("X\t{position}\t.\tA\tG\t50\tq10\t.\tGT\t0/1\n"));
        }
    }
    fs::write(dir.path().join("noisy.vcf"), noisy)?;
    for (out, options, sex) in [("without", &[option][..], "1"), ("with", &[], "2")] {
        let arguments = ["S.tsv", "noisy.vcf", "--build", "GRCh38", "--panel", "panel.vcf", "--reference", "genome.fa", "--out", out];
        let arguments: Vec<_> = arguments.iter().chain(options).map(OsStr::new).collect();
        let output = run("score", dir.path(), &arguments);
        assert_success(&output);
        let messages = String::from_utf8(output.stderr)?;
        let conversion = messages.split("Cache stored at '").nth(1).and_then(|after| after.split('\'').next()).ok_or("no conversion")?;
        let fam = fs::read_to_string(dir.path().join(conversion).join("genotypes.fam"))?;
        assert_eq!(fam.split_whitespace().nth(4), Some(sex), "{out} the failed calls: {fam}");
    }
    Ok(())
}

/// An option that would leave the scores as they are without it is refused, with what it is for.
#[test]
fn an_option_that_does_nothing_for_the_genotypes_is_refused() -> TestResult {
    let dir = tempdir()?;
    stage_inputs(dir.path())?;
    for name in ["person.vcf", "genome.txt"] {
        fs::write(dir.path().join(name), "")?;
    }
    let before = snapshot(dir.path());
    for (genotypes, options, reason) in [
        ("cohort", &["--panel", "panel.vcf"][..], "--panel places the calls of a consumer (DTC) text file"),
        ("cohort.bed", &["--reference", "genome.fa"], "--reference is for a consumer (DTC) text file, a VCF or a BCF"),
        ("cohort", &["--inferred-sex", "male"], "--inferred-sex is for a consumer (DTC) text file, or a VCF or BCF with --panel"),
        ("person.vcf", &["--inferred-sex", "male"], "--inferred-sex is for a consumer (DTC) text file, or a VCF or BCF with --panel"),
        // A file without a FILTER cannot say which of its calls failed one.
        ("cohort", &["--set-failed-calls-missing"], "needs a VCF, BCF or .pgen"),
        ("genome.txt", &["--set-failed-calls-missing"], "needs a VCF, BCF or .pgen"),
    ] {
        let arguments = [&["w.tsv", genotypes][..], options].concat();
        let output = run("score", dir.path(), &arguments.iter().map(OsStr::new).collect::<Vec<_>>());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && error.contains(reason), "{genotypes} {options:?}: {error}");
    }
    assert!(snapshot(dir.path()) == before, "a refused run wrote or changed a file");
    Ok(())
}

/// The genome that a conversion on GRCh37 takes by itself has the mitochondrion that `MT` stands for.
/// UCSC's hg19 has an older one, and against it every call on MT is left out.
#[cfg(unix)]
#[test]
fn a_panel_on_grch37_keeps_the_calls_on_mt() -> TestResult {
    let dir = tempdir()?;
    let header = "##fileformat=VCFv4.2\n##contig=<ID=1,length=249250621>\n##contig=<ID=MT,length=16569>\n\
        ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"ALT count\">\n\
        ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
        ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n";
    let (mut sample, mut panel) = (header.to_string(), header.to_string());
    // A conversion of fewer than a thousand variants is refused.
    let filler = (0..1500).map(|index| ("1", 100 + 10 * index, "0/1"));
    for (chromosome, position, genotype) in filler.chain([("MT", 100, "1"), ("MT", 200, "0")]) {
        sample.push_str(&format!("{chromosome}\t{position}\t.\tA\tG\t50\tPASS\t.\tGT\t{genotype}\n"));
        panel.push_str(&format!("{chromosome}\t{position}\t.\tA\tG\t.\tPASS\tAC=20;AN=100\tGT\t0/0\n"));
    }
    let score = "variant_id\teffect_allele\tother_allele\tS\nMT:100\tG\tA\t1\nMT:200\tG\tA\t10\n";
    for (name, text) in [("sample.vcf", &*sample), ("panel.vcf", &*panel), ("S.tsv", score)] {
        fs::write(dir.path().join(name), text)?;
    }
    // Stands for the genome that gnomon has downloaded, whose length the marker holds.
    let genomes = dir.path().join(".gnomon/refs");
    fs::create_dir_all(&genomes)?;
    let genome = format!(">1\n{}\n>MT\n{}\n", "A".repeat(20_000), "A".repeat(16_569));
    fs::write(genomes.join("human_g1k_v37.fasta.complete"), genome.len().to_string())?;
    fs::write(genomes.join("human_g1k_v37.fasta"), genome)?;

    let output = command("score")
        .current_dir(dir.path())
        .env("HOME", dir.path())
        .args(["S.tsv", "sample.vcf", "--build", "GRCh37", "--panel", "panel.vcf"])
        .args(["--inferred-sex", "male", "--emit-components", "--out", "result"])
        .output()?;
    assert_success(&output);
    let scores = fs::read_to_string(dir.path().join("result.sscore"))?;
    assert!(scores.ends_with("sample\t1.0\t0\n"), "{scores}");
    Ok(())
}

/// Before it looks for, or downloads, any score.
#[test]
fn a_pgen_without_a_build_is_refused_before_the_scores_are_read() -> TestResult {
    let tmp = tempdir()?;
    for name in ["cohort.chr22.pgen", "cohort.chr22.pvar", "cohort.chr22.psam"] {
        fs::write(tmp.path().join(name), "")?;
    }
    let no_scores = tmp.path().join("no_scores");
    fs::create_dir(&no_scores)?;
    for input in ["cohort.chr22.pgen", "cohort.chr22"] {
        let input = tmp.path().join(input);
        let output = run("score", tmp.path(), &[no_scores.as_os_str(), input.as_os_str()]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && stderr.contains("--build 37 or --build 38"), "{stderr}");
    }
    Ok(())
}

/// Library warnings reach the user: the CLI installs a logger that writes records to
/// stderr before it does anything else. An unrecognized GNOMON_LOG_LEVEL is itself
/// reported as a warning through that logger, even for --help.
#[test]
fn warnings_are_logged_to_stderr_and_never_to_stdout() -> TestResult {
    let tmp = tempdir()?;
    let loud = command("sex")
        .current_dir(tmp.path())
        .env("GNOMON_LOG_LEVEL", "loud")
        .arg("--help")
        .output()?;
    let stderr = String::from_utf8_lossy(&loud.stderr);
    assert!(
        stderr.contains("[WARN]"),
        "no warning record on stderr: {stderr}"
    );
    assert!(stderr.contains("GNOMON_LOG_LEVEL"), "{stderr}");
    assert!(
        !String::from_utf8_lossy(&loud.stdout).contains("[WARN]"),
        "a log record reached stdout"
    );

    let valid = command("sex")
        .current_dir(tmp.path())
        .env("GNOMON_LOG_LEVEL", "debug")
        .arg("--help")
        .output()?;
    assert!(
        !String::from_utf8_lossy(&valid.stderr).contains("is not a log level"),
        "a valid level was reported as unrecognized"
    );
    Ok(())
}
