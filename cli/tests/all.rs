//! `gnomon all` against the three subcommands it runs, through the real binary.
//!
//! Each test stages its inputs and a projection model fitted on them, runs
//! `gnomon score`, `gnomon project` and `gnomon sex` over one copy and
//! `gnomon all` over another, and compares what the two wrote byte for byte.

mod calibrate;

use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, SystemTime};

use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

const GNOMON: &str = env!("CARGO_BIN_EXE_gnomon");

/// Runs `gnomon <args>` in `cwd`, with a fixed Rayon pool size when given one.
fn gnomon(cwd: &Path, args: &[&str], threads: Option<usize>) -> Output {
    let mut command = Command::new(GNOMON);
    command.current_dir(cwd).args(args);
    if let Some(threads) = threads {
        command.env("RAYON_NUM_THREADS", threads.to_string());
    }
    command.output().expect("spawn gnomon")
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "gnomon failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Every file under `root`, keyed by its path relative to `root`. The
/// `.hwe.projection-model` file is left out: it records the modification
/// time of the model it was derived from, so two copies of one model never
/// share it byte for byte.
fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read_dir") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if !path.to_string_lossy().ends_with(".hwe.projection-model") {
                let bytes = fs::read(&path).expect("read");
                files.insert(
                    path.strip_prefix(root).expect("under root").to_path_buf(),
                    bytes,
                );
            }
        }
    }
    files
}

/// Asserts that `actual` holds exactly the files `expected` holds, with the same
/// bytes, and names the first file that differs.
fn assert_same_files(actual: &Path, expected: &Path) {
    let (actual, expected) = (snapshot(actual), snapshot(expected));
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "the two runs wrote different files"
    );
    for (path, bytes) in &expected {
        assert!(actual[path] == *bytes, "{} differs", path.display());
    }
}

/// The one file under `root` whose name ends with `suffix`.
fn only_file_ending_with(root: &Path, suffix: &str) -> PathBuf {
    let matches: Vec<PathBuf> = snapshot(root)
        .into_keys()
        .filter(|path| path.to_string_lossy().ends_with(suffix))
        .collect();
    assert_eq!(matches.len(), 1, "files ending with {suffix}: {matches:?}");
    root.join(&matches[0])
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = prefix.as_os_str().to_owned();
    path.push(".");
    path.push(suffix);
    PathBuf::from(path)
}

/// Copies every file of `from` into the new directory `to`.
fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        fs::copy(entry.path(), to.join(entry.file_name()))?;
    }
    Ok(())
}

/// Fits a two-component projection model on `genotypes` in `dir`, written as
/// `dir/cohort.hwe.json`, where `gnomon project` looks for it.
fn fit(dir: &Path, genotypes: &str) {
    assert_success(&gnomon(
        dir,
        &[
            "fit",
            genotypes,
            "--components",
            "2",
            "--allow-unconverged",
            "--out",
            "cohort",
        ],
        None,
    ));
}

/// Stages the `data/testdata/ld` fileset (200 samples x 1,500 chromosome 1
/// variants) as `cohort.{bed,bim,fam}`, a score file `w.tsv` over every seventh
/// variant, and a model fitted on the cohort.
fn stage_plink(dir: &Path) -> TestResult {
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
    fs::write(dir.join("w.tsv"), score)?;
    fit(dir, "cohort.bed");
    Ok(())
}

/// Stages `cohort.vcf` with `n_samples` samples named S0, S1, ...: 2,600
/// autosomal, 708 chrX and 308 chrY SNVs placed as in the terms sex fixture.
/// Even samples are female (random chrX calls, so some heterozygous, and no chrY
/// calls); odd samples are male (homozygous chrX and chrY calls). Also stages a
/// score file `w.tsv` over every seventh autosomal variant and a model fitted on
/// the VCF.
fn stage_vcf(dir: &Path, n_samples: usize) -> TestResult {
    fs::create_dir_all(dir)?;
    let mut state = 0x853c_49e6_748f_ea9b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut rows: Vec<(String, u64)> = (0..2_600u64)
        .map(|i| ((1 + i * 22 / 2_600).to_string(), 1_000 + i * 10))
        .collect();
    let mut x_positions: Vec<u64> = (0..700u64).map(|i| 5_000 + i * 223_000).collect();
    x_positions.extend([
        10_000,
        10_001,
        2_781_479,
        2_781_480,
        155_701_382,
        155_701_383,
        156_030_895,
        156_030_896,
    ]);
    x_positions.sort_unstable();
    rows.extend(x_positions.into_iter().map(|pos| ("X".to_string(), pos)));
    // The fixture is GRCh38, so its Y rows stay within GRCh38's chrY
    // (57,227,415 bp); a Y position past that would prove GRCh37 instead.
    let mut y_positions: Vec<u64> = (0..300u64).map(|i| 5_000 + i * 190_000).collect();
    y_positions.extend([
        10_000, 10_001, 2_781_479, 2_781_480, 56_887_902, 56_887_903, 57_217_415, 57_217_416,
    ]);
    y_positions.sort_unstable();
    rows.extend(y_positions.into_iter().map(|pos| ("Y".to_string(), pos)));

    let mut vcf = String::from(
        "##fileformat=VCFv4.2\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    for sample in 0..n_samples {
        vcf.push_str(&format!("\tS{sample}"));
    }
    vcf.push('\n');
    let mut score = String::from("variant_id\teffect_allele\tother_allele\tw\n");
    for (index, (chrom, pos)) in rows.iter().enumerate() {
        vcf.push_str(&format!("{chrom}\t{pos}\tv{index}\tA\tG\t.\tPASS\t.\tGT"));
        for sample in 0..n_samples {
            let male = sample % 2 == 1;
            let roll = next();
            let call = match chrom.as_str() {
                "X" | "Y" if male => ["0/0", "1/1"][(roll & 1) as usize],
                "Y" => "./.",
                _ => ["0/0", "0/1", "1/1"][(roll % 3) as usize],
            };
            vcf.push('\t');
            vcf.push_str(call);
        }
        vcf.push('\n');
        if chrom != "X" && chrom != "Y" && index % 7 == 0 {
            let weight = (index % 13) as f64 * 0.25 - 1.5;
            score.push_str(&format!("{chrom}:{pos}\tG\tA\t{weight}\n"));
        }
    }
    fs::write(dir.join("cohort.vcf"), vcf)?;
    fs::write(dir.join("w.tsv"), score)?;
    fit(dir, "cohort.vcf");
    Ok(())
}

/// Runs `gnomon score`, `gnomon project` and `gnomon sex` over
/// `genotypes` in `dir`, one after another, as a user would.
fn run_separately(dir: &Path, genotypes: &str) {
    assert_success(&gnomon(dir, &["score", "w.tsv", genotypes], None));
    assert_success(&gnomon(dir, &["project", genotypes], None));
    assert_success(&gnomon(dir, &["sex", genotypes], None));
}

#[test]
fn all_writes_what_the_three_subcommands_write_on_plink() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    stage_plink(&inputs)?;
    let separate = tmp.path().join("separate");
    copy_dir(&inputs, &separate)?;
    run_separately(&separate, "cohort");

    for (threads, shape) in [
        (1, "in order: one thread"),
        (4, "concurrently on 4 threads"),
    ] {
        let all = tmp.path().join(format!("all-t{threads}"));
        copy_dir(&inputs, &all)?;
        let output = gnomon(&all, &["all", "w.tsv", "cohort"], Some(threads));
        assert_success(&output);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(shape), "expected {shape:?}:\n{stderr}");
        assert_same_files(&all, &separate);
    }
    Ok(())
}

#[test]
fn all_writes_what_the_three_subcommands_write_on_a_multi_sample_vcf() -> TestResult {
    const SAMPLES: usize = 40;
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    stage_vcf(&inputs, SAMPLES)?;
    let separate = tmp.path().join("separate");
    copy_dir(&inputs, &separate)?;
    run_separately(&separate, "cohort.vcf");

    // The phases wait for each other to read the file, also when they share one thread.
    let all = tmp.path().join("all");
    for threads in [1, 4] {
        let all = if threads == 4 { all.clone() } else { tmp.path().join("one_thread") };
        copy_dir(&inputs, &all)?;
        let output = gnomon(&all, &["all", "w.tsv", "cohort.vcf"], Some(threads));
        assert_success(&output);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(&format!("concurrently on {threads} threads")), "{stderr}");
        assert_same_files(&all, &separate);
    }

    // What converting the VCF to PLINK used to lose: each sample's own ID, every
    // sample past the first, and heterozygous chrX calls.
    let sex = fs::read_to_string(only_file_ending_with(&all, ".sex.tsv"))?;
    let mut lines = sex.lines();
    let header: Vec<&str> = lines.next().expect("sex.tsv header").split('\t').collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|field| *field == name)
            .unwrap_or_else(|| panic!("no {name} column in {header:?}"))
    };
    let (iid, x_het) = (column("IID"), column("X_NonPAR_Het"));
    let rows: Vec<Vec<&str>> = lines.map(|line| line.split('\t').collect()).collect();
    assert_eq!(rows.len(), SAMPLES, "sex.tsv rows");
    for (sample, row) in rows.iter().enumerate() {
        assert_eq!(row[iid], format!("S{sample}"));
        if sample % 2 == 0 {
            let hets: u64 = row[x_het].parse()?;
            assert!(hets > 0, "female S{sample} has no chrX heterozygous calls");
        }
    }
    let sscore = fs::read_to_string(only_file_ending_with(&all, ".sscore"))?;
    assert_eq!(
        sscore.lines().filter(|line| !line.starts_with('#')).count(),
        SAMPLES,
        ".sscore rows"
    );
    let metadata = fs::read_to_string(only_file_ending_with(
        &all,
        ".projection_scores.metadata.json",
    ))?;
    assert!(
        metadata.contains(&format!("\"rows\": {SAMPLES}")),
        "projection rows:\n{metadata}"
    );
    Ok(())
}

/// Each phase says how many of its sites failed a filter. On request it leaves their calls missing, and
/// writes what it writes for a file without those calls.
#[test]
fn all_leaves_failed_calls_missing_in_every_phase() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_vcf(&dir, 12)?;
    let (mut failed, mut gaps) = (String::new(), String::new());
    for (index, line) in fs::read_to_string(dir.join("cohort.vcf"))?.lines().enumerate() {
        let mut fields: Vec<&str> = line.split('\t').collect();
        let fails = !line.starts_with('#') && index % 5 == 0;
        if fails {
            fields[6] = "q10";
        }
        failed.push_str(&(fields.join("\t") + "\n"));
        if fails {
            fields[6] = "PASS";
            fields[9..].fill("./.");
        }
        gaps.push_str(&(fields.join("\t") + "\n"));
    }
    fs::write(dir.join("failed.vcf"), failed)?;
    fs::write(dir.join("gaps.vcf"), gaps)?;
    for (genotypes, out, options, told) in [
        ("failed.vcf", "missing", &["--set-failed-calls-missing"][..], 3),
        ("failed.vcf", "used", &[], 3),
        ("gaps.vcf", "gaps", &[], 0),
    ] {
        let arguments = ["all", "w.tsv", genotypes, "--model", "cohort.hwe.json", "--out", out];
        let output = gnomon(&dir, &[&arguments[..], options].concat(), None);
        assert_success(&output);
        let said = String::from_utf8_lossy(&output.stderr);
        assert_eq!(said.matches(" failed a filter (q10 ").count(), told, "{out}: {said}");
    }
    for suffix in ["sscore", "projection_scores.bin", "projection_scores.quality.tsv", "sex.tsv"] {
        let [missing, used, gaps] = ["missing", "used", "gaps"].map(|out| fs::read(dir.join(format!("{out}.{suffix}"))).expect(out));
        assert!(missing == gaps, "{suffix} differs from that of a file without the failed calls");
        assert!(missing != used, "{suffix} is the same with the failed calls and without");
    }
    Ok(())
}

/// A VCF of the sites where a person differs from the reference is refused by the
/// projection phase, until `--absent-is-reference` says what the rest are.
#[test]
fn all_takes_absent_variants_as_reference_only_when_told_to() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_vcf(&dir, 40)?;
    let (mut whole, mut sites) = (String::new(), String::new());
    for line in fs::read_to_string(dir.join("cohort.vcf"))?.lines() {
        let fields: Vec<&str> = line.split('\t').take(10).collect();
        let line = fields.join("\t") + "\n";
        whole.push_str(&line);
        if fields.last() != Some(&"0/0") {
            sites.push_str(&line);
        }
    }
    fs::write(dir.join("whole.vcf"), whole)?;
    fs::write(dir.join("sites.vcf"), sites)?;

    let all = |genotypes: &str, out: &str, option: Option<&str>| {
        let mut args = vec!["all", "w.tsv", genotypes, "--model", "cohort.hwe.json", "--out", out];
        args.extend(option);
        gnomon(&dir, &args, None)
    };
    let refused = all("sites.vcf", "out/refused", None);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("--absent-is-reference"), "{stderr}");
    assert!(!dir.join("out/refused.projection_scores.bin").exists());

    assert_success(&all("whole.vcf", "out/whole", None));
    assert_success(&all("sites.vcf", "out/sites", Some("--absent-is-reference")));
    let place = |name: &str| -> Result<Vec<f64>, Box<dyn Error>> {
        let matrix = fs::read(dir.join("out").join(name).with_extension("projection_scores.bin"))?;
        let values = matrix[32..48].chunks_exact(8);
        Ok(values.map(|value| f64::from_le_bytes(value.try_into().expect("8 bytes"))).collect())
    };
    for (absent, listed) in place("sites")?.into_iter().zip(place("whole")?) {
        assert!((absent - listed).abs() < 1e-9, "{absent} instead of {listed}");
    }
    Ok(())
}

/// Stages the calls of one man as a consumer DNA file, `genome.txt`, and as
/// `person.vcf`, on a made-up `reference.fa` that holds the first 3,000,000 bases of
/// chromosomes 1, X and Y. Also stages a score file `w.tsv` over every seventh
/// autosomal site and `cohort.hwe.json`, a model fitted on 40 people with the same
/// sites. A third of his autosomal calls are homozygous for the reference base.
fn stage_consumer(dir: &Path) -> TestResult {
    const PEOPLE: usize = 40;
    fs::create_dir_all(dir)?;
    let bases = "ACGT".repeat(750_000);
    fs::write(
        dir.join("reference.fa"),
        format!(">chr1\n{bases}\n>chrX\n{bases}\n>chrY\n{bases}\n"),
    )?;

    let header = "##fileformat=VCFv4.2\n\
                  ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                  #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    let mut cohort = header.to_string();
    for person in 0..PEOPLE {
        cohort.push_str(&format!("\tS{person}"));
    }
    cohort.push('\n');
    let mut person = format!("{header}\tgenome\n");
    let mut consumer = String::from("rsid\tchromosome\tposition\tallele1\tallele2\n");
    let mut score = String::from("variant_id\teffect_allele\tother_allele\tw\n");

    let mut state = 0x853c_49e6_748f_ea9b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Both sex chromosomes are past their pseudoautosomal region from 2,781,480 on.
    let sites = (0..2_400).map(|i| ("1", 1_001 + i * 1_001));
    let sites = sites.chain((0..300).map(|i| ("X", 2_800_001 + i * 501)));
    let sites = sites.chain((0..100).map(|i| ("Y", 2_800_001 + i * 501)));
    for (index, (chrom, position)) in sites.enumerate() {
        let (base, other) = [("A", "G"), ("C", "T"), ("G", "A"), ("T", "C")][(position - 1) % 4];
        let site = format!("{chrom}\t{position}\trs{index}\t{base}\t{other}\t.\tPASS\t.\tGT");
        let mut call = |male: bool| match chrom {
            "X" if male => [0, 2][(next() >> 20) as usize % 2],
            "Y" => [0, 2][(next() >> 20) as usize % 2],
            _ => (next() >> 20) as usize % 3,
        };
        cohort.push_str(&site);
        for _ in 0..PEOPLE {
            cohort.push_str(["\t0/0", "\t0/1", "\t1/1"][call(false)]);
        }
        cohort.push('\n');
        // Every hundredth call is missing.
        let (gt, first, second) = match call(true) {
            _ if index % 100 == 99 => ("./.", "0", "0"),
            0 => ("0/0", base, base),
            1 => ("0/1", base, other),
            _ => ("1/1", other, other),
        };
        person.push_str(&format!("{site}\t{gt}\n"));
        consumer.push_str(&format!("rs{index}\t{chrom}\t{position}\t{first}\t{second}\n"));
        if chrom == "1" && index % 7 == 0 {
            let weight = (index % 13) as f64 * 0.25 - 1.5;
            score.push_str(&format!("1:{position}\t{other}\t{base}\t{weight}\n"));
        }
    }
    fs::write(dir.join("cohort.vcf"), cohort)?;
    fs::write(dir.join("person.vcf"), person)?;
    fs::write(dir.join("genome.txt"), consumer)?;
    fs::write(dir.join("w.tsv"), score)?;
    fit(dir, "cohort.vcf");
    Ok(())
}

/// The two coordinates of the only person in a projection matrix.
fn coordinates(scores: &Path) -> Result<[f64; 2], Box<dyn Error>> {
    const HEADER: usize = 32;
    let bytes = fs::read(scores)?;
    let number = |at: usize| -> Result<u64, Box<dyn Error>> {
        Ok(u64::from_le_bytes(bytes[at..at + 8].try_into()?))
    };
    assert_eq!((number(12)?, number(20)?), (1, 2), "rows and columns");
    Ok([f64::from_bits(number(HEADER)?), f64::from_bits(number(HEADER + 8)?)])
}

/// `gnomon all` converts a consumer DNA file once and writes what the three commands
/// write. The person's VCF, which names both alleles everywhere, gives the same place on
/// the model's axes and the same counts of calls.
#[test]
fn all_reads_a_consumer_file_as_the_three_commands_do() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_consumer(&dir)?;
    let convert = ["--reference", "reference.fa", "--build", "38"];
    let model = ["--model", "cohort.hwe.json"];
    let run = |command: &[&str], options: &[&str], out: &str| {
        // A VCF is not converted, and `project` and `sex` refuse a reference beside it.
        let convert = if command.contains(&"person.vcf") { &convert[2..] } else { &convert[..] };
        let args = [command, convert, options, &["--out", out]].concat();
        let output = gnomon(&dir, &args, None);
        assert_success(&output);
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let stated = [&model[..], &["--inferred-sex", "female"]].concat();
    for (options, out) in [(&model[..], "all/x"), (&stated[..], "stated/x")] {
        let progress = run(&["all", "w.tsv", "genome.txt"], options, out);
        assert_eq!(progress.matches("> Converting ").count(), 1, "{progress}");
        // A run says that his calls tell the sex, and not which.
        assert_eq!(progress.contains("Inferred the sample's sex"), out == "all/x", "{progress}");
        assert!(out == "stated/x" || !progress.contains("male"), "{progress}");
    }
    // A stated sex goes before what his calls show.
    let is_woman = |out: &str| -> Result<bool, Box<dyn Error>> {
        let fam = fs::read_to_string(only_file_ending_with(&dir.join(out), "genotypes.fam"))?;
        Ok(fam.split_whitespace().nth(4) == Some("2"))
    };
    assert!(is_woman("stated")? && !is_woman("all")?);
    run(&["score", "w.tsv", "genome.txt"], &[], "score/x");
    // Without X and Y nothing tells his sex. A run says so, also when it takes the stored conversion.
    let calls = fs::read_to_string(dir.join("genome.txt"))?;
    let autosomes = calls.split_inclusive('\n').filter(|line| !line.contains("\tX\t") && !line.contains("\tY\t"));
    fs::write(dir.join("autosomes.txt"), autosomes.collect::<String>())?;
    for (out, converted) in [("untold/first", 1), ("untold/second", 0)] {
        let progress = run(&["score", "w.tsv", "autosomes.txt"], &[], out);
        assert_eq!(progress.matches("> Converting ").count(), converted, "{progress}");
        assert!(progress.contains("does not tell the sample's sex") && !progress.contains("Inferred"), "{progress}");
    }
    let sums = |out: &str| -> Result<Vec<String>, std::io::Error> {
        let table = fs::read_to_string(dir.join(out))?;
        Ok(table.lines().last().unwrap_or_default().split('\t').skip(1).map(String::from).collect())
    };
    assert_eq!(sums("untold/first.sscore")?, sums("score/x.sscore")?);
    run(&["project", "genome.txt"], &model, "project/x");
    run(&["sex", "genome.txt"], &[], "sex/x");
    run(&["project", "person.vcf"], &model, "vcf/x");
    run(&["sex", "person.vcf"], &[], "vcf/x");

    for (ours, theirs) in [
        ("all/x.sscore", "score/x.sscore"),
        ("all/x.projection_scores.bin", "project/x.projection_scores.bin"),
        ("all/x.sex.tsv", "sex/x.sex.tsv"),
        ("all/x.sex.tsv", "vcf/x.sex.tsv"),
    ] {
        let same = fs::read(dir.join(ours))? == fs::read(dir.join(theirs))?;
        assert!(same, "{ours} and {theirs} differ");
    }
    let ours = coordinates(&dir.join("all/x.projection_scores.bin"))?;
    let theirs = coordinates(&dir.join("vcf/x.projection_scores.bin"))?;
    for (ours, theirs) in ours.iter().zip(theirs) {
        assert!((ours - theirs).abs() < 1e-9, "{ours} against {theirs}");
    }

    // Without --out and --model, the names follow the consumer file's, packed or not.
    let text = fs::read(dir.join("genome.txt"))?;
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), Default::default());
    gzip.write_all(&text)?;
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    zip.start_file("raw_data.txt", Default::default())?;
    zip.write_all(&text)?;
    for (name, bytes) in [
        ("text/genome.txt", text),
        ("gzip/genome.txt.gz", gzip.finish()?),
        ("zip/genome.zip", zip.finish()?.into_inner()),
    ] {
        let beside = dir.join(name).with_file_name("");
        fs::create_dir(&beside)?;
        fs::write(dir.join(name), bytes)?;
        fs::copy(dir.join("cohort.hwe.json"), beside.join("genome.hwe.json"))?;
        assert_success(&gnomon(&dir, &[&["all", "w.tsv", name][..], &convert].concat(), None));
        for (named, under_prefix) in [
            ("genome_w.sscore", "all/x.sscore"),
            ("genome.sex.tsv", "all/x.sex.tsv"),
            ("genome.projection_scores.bin", "all/x.projection_scores.bin"),
        ] {
            let same = fs::read(beside.join(named))? == fs::read(dir.join(under_prefix))?;
            assert!(same, "{named} of {name} and {under_prefix} differ");
        }
    }
    Ok(())
}

/// Where a person stands goes into the output file alone: a log of the run holds none of
/// their coordinates.
#[test]
fn a_projection_prints_no_coordinate_of_the_only_person() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_consumer(&dir)?;
    let args = ["project", "person.vcf", "--build", "38", "--model", "cohort.hwe.json"];
    let output = gnomon(&dir, &args, None);
    assert_success(&output);
    let printed = [output.stdout, output.stderr].concat();
    let printed = String::from_utf8_lossy(&printed);
    for coordinate in coordinates(&dir.join("person.projection_scores.bin"))? {
        // Times are printed to three decimals, so no time looks like one of these.
        for decimals in 4..=9 {
            let shown = format!("{:.decimals$}", coordinate.abs());
            assert!(!printed.contains(&shown), "{shown} is in\n{printed}");
        }
    }
    Ok(())
}

/// The table alone holds the call. A printed count of each sex would be the only person's.
#[test]
fn a_sex_call_is_written_and_not_printed() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_consumer(&dir)?;
    let output = gnomon(&dir, &["sex", "person.vcf", "--build", "38"], None);
    assert_success(&output);
    let printed = [output.stdout, output.stderr].concat();
    let printed = String::from_utf8_lossy(&printed);
    assert!(printed.contains(" of 1 samples"), "{printed}");
    assert!(!printed.contains("male"), "{printed}");
    Ok(())
}

/// Nothing is projected or called either: the command line is at fault, not a phase.
#[test]
fn an_option_that_does_nothing_for_the_input_stops_the_run() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("inputs");
    stage_plink(&dir)?;
    fs::write(dir.join("person.vcf"), "")?;
    let before = snapshot(&dir);
    for (command, option) in [
        (&["all", "w.tsv", "cohort"][..], &["--panel", "panel.vcf"][..]),
        (&["all", "w.tsv", "cohort"], &["--reference", "genome.fa"]),
        (&["all", "w.tsv", "cohort"], &["--set-failed-calls-missing"]),
        (&["project", "cohort"], &["--set-failed-calls-missing"]),
        (&["sex", "cohort"], &["--set-failed-calls-missing"]),
        (&["all", "w.tsv", "person.vcf"], &["--inferred-sex", "male"]),
        (&["project", "cohort"], &["--reference", "genome.fa"]),
        (&["sex", "person.vcf"], &["--reference", "genome.fa"]),
    ] {
        let output = gnomon(&dir, &[command, option].concat(), None);
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{command:?} {option:?}: {error}");
        assert!(error.contains(option[0]) && !error.contains("[all]"), "{command:?} {option:?}: {error}");
    }
    assert!(snapshot(&dir) == before, "a refused run wrote or changed a file");
    Ok(())
}

#[test]
fn joint_rows_are_refused_or_left_out_and_named_in_the_scores() -> TestResult {
    let tmp = tempdir()?;
    stage_plink(tmp.path())?;
    let bim = fs::read_to_string(tmp.path().join("cohort.bim"))?;
    let [chromosome, _, _, position, effect, other] =
        bim.split_whitespace().take(6).collect::<Vec<_>>()[..]
    else {
        panic!("cohort.bim has no first row");
    };
    let row = format!("{chromosome}\t{position}\t{effect}\t{other}");
    fs::write(
        tmp.path().join("joint.txt"),
        format!(
            "#pgs_id=PGS_T\nchr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\tis_interaction\n\
             {row}\t0.75\tFalse\n{row}\t-0.25\tTrue\n"
        ),
    )?;

    let refused = gnomon(tmp.path(), &["all", "joint.txt", "cohort", "--out", "refused"], None);
    assert!(!refused.status.success());
    let said = String::from_utf8_lossy(&refused.stderr);
    assert!(said.contains("1 for an interaction (is_interaction)") && said.contains("--leave-out-joint-rows"), "{said}");
    assert!(!tmp.path().join("refused.sscore").exists());

    let scored = ["all", "joint.txt", "cohort", "--leave-out-joint-rows", "--out", "scored"];
    assert_success(&gnomon(tmp.path(), &scored, None));
    let scores = fs::read_to_string(tmp.path().join("scored.sscore"))?;
    assert!(scores.contains("#LEFT_OUT\tPGS_T\t1\t0.250000\n"), "{scores}");
    Ok(())
}

#[test]
fn a_failing_phase_lets_the_others_finish_and_names_itself() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    stage_plink(&inputs)?;
    // With no model beside the cohort, projection fails while score and terms do not.
    for entry in fs::read_dir(&inputs)? {
        let path = entry?.path();
        if path.to_string_lossy().contains("cohort.hwe") {
            fs::remove_file(path)?;
        }
    }
    let separate = tmp.path().join("separate");
    copy_dir(&inputs, &separate)?;
    assert_success(&gnomon(&separate, &["score", "w.tsv", "cohort"], None));
    assert!(
        !gnomon(&separate, &["project", "cohort"], None)
            .status
            .success()
    );
    assert_success(&gnomon(&separate, &["sex", "cohort"], None));

    for threads in [1, 4] {
        let all = tmp.path().join(format!("all-t{threads}"));
        copy_dir(&inputs, &all)?;
        let output = gnomon(&all, &["all", "w.tsv", "cohort"], Some(threads));
        assert!(
            !output.status.success(),
            "gnomon all exited 0 with a failed phase"
        );
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("[all] project: FAILED"), "{stderr}");
        for phase in ["score", "sex"] {
            assert!(stderr.contains(&format!("[all] {phase}: done")), "{stderr}");
        }
        assert!(
            stderr.contains("1 of 3 phases failed (project: "),
            "{stderr}"
        );
        assert_same_files(&all, &separate);
    }
    Ok(())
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

#[cfg(unix)]
#[test]
fn all_out_writes_nothing_beside_a_read_only_input_directory() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    stage_plink(&inputs)?;
    // The reference runs in the input directory itself, as `gnomon all` will. A copy
    // restamps cohort.hwe.json, which invalidates the projection cache `fit` wrote
    // beside it, so projection in a copy would load the model through a different
    // path. The reference outputs then move aside before the directory is locked.
    run_separately(&inputs, "cohort");
    let separate = tmp.path().join("separate");
    fs::create_dir(&separate)?;
    for standalone in [
        "cohort_w.sscore",
        "cohort_w.matched.tsv",
        "cohort.projection_scores.bin",
        "cohort.projection_scores.metadata.json",
        "cohort.projection_scores.quality.tsv",
        "cohort.sex.tsv",
    ] {
        fs::rename(inputs.join(standalone), separate.join(standalone))?;
    }

    let _read_only = ReadOnly::new(&inputs);
    let inputs_before = snapshot(&inputs);
    let work = tmp.path().join("work");
    fs::create_dir(&work)?;
    let prefix = tmp.path().join("results").join("eur");
    let score = inputs.join("w.tsv");
    let genotypes = inputs.join("cohort");
    let output = Command::new(GNOMON)
        .current_dir(&work)
        .env("RAYON_NUM_THREADS", "4")
        .args([
            OsStr::new("all"),
            score.as_os_str(),
            genotypes.as_os_str(),
            OsStr::new("--out"),
            prefix.as_os_str(),
        ])
        .output()?;
    assert_success(&output);

    assert_eq!(
        snapshot(&inputs),
        inputs_before,
        "the input directory changed"
    );
    assert!(snapshot(&work).is_empty(), "the working directory changed");
    // --out moves every output; it must not change any of them.
    for (suffix, standalone) in [
        ("sscore", "cohort_w.sscore"),
        ("matched.tsv", "cohort_w.matched.tsv"),
        ("projection_scores.bin", "cohort.projection_scores.bin"),
        (
            "projection_scores.metadata.json",
            "cohort.projection_scores.metadata.json",
        ),
        (
            "projection_scores.quality.tsv",
            "cohort.projection_scores.quality.tsv",
        ),
        ("sex.tsv", "cohort.sex.tsv"),
    ] {
        assert!(
            fs::read(with_suffix(&prefix, suffix))? == fs::read(separate.join(standalone))?,
            "{} differs from the standalone {standalone}",
            with_suffix(&prefix, suffix).display()
        );
    }
    Ok(())
}

#[test]
fn concurrent_all_runs_with_different_out_prefixes_agree() -> TestResult {
    let tmp = tempdir()?;
    let inputs = tmp.path().join("inputs");
    stage_plink(&inputs)?;
    // The last two prefixes share a directory, and therefore one score-file cache.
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
            Command::new(GNOMON)
                .current_dir(tmp.path())
                .arg("all")
                .arg(inputs.join("w.tsv"))
                .arg(inputs.join("cohort"))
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

    for suffix in ["sscore", "projection_scores.bin", "sex.tsv"] {
        let first = fs::read(with_suffix(&prefixes[0], suffix))?;
        for prefix in &prefixes[1..] {
            assert!(
                fs::read(with_suffix(prefix, suffix))? == first,
                "{} differs",
                with_suffix(prefix, suffix).display()
            );
        }
    }
    let leftovers: Vec<PathBuf> = snapshot(&tmp.path().join("results"))
        .into_keys()
        .filter(|path| {
            let name = path.to_string_lossy();
            name.ends_with(".tmp") || name.contains("gnomon-checkpoint")
        })
        .collect();
    assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    Ok(())
}

/// A model parsed from its JSON must project exactly like the fitted model `fit` cached.
/// Restamping the JSON invalidates that cache, so projection has to parse the JSON, and a
/// parse that is a ULP off anywhere changes the scores.
#[test]
fn projection_from_a_reparsed_json_matches_the_fit_written_cache() -> TestResult {
    let tmp = tempdir()?;
    let dir = tmp.path().join("cohort");
    stage_plink(&dir)?;
    let json = dir.join("cohort.hwe.json");
    let cache = dir.join("cohort.hwe.projection-model");
    let cache_written_by_fit = fs::metadata(&cache)?.modified()?;

    assert_success(&gnomon(&dir, &["project", "cohort"], Some(4)));
    let from_cache = dir.join("from_cache.projection_scores.bin");
    fs::rename(dir.join("cohort.projection_scores.bin"), &from_cache)?;

    fs::File::options()
        .write(true)
        .open(&json)?
        .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000))?;
    assert_success(&gnomon(&dir, &["project", "cohort"], Some(4)));
    assert_ne!(
        fs::metadata(&cache)?.modified()?,
        cache_written_by_fit,
        "projection read the stale cache instead of parsing the JSON"
    );
    assert!(
        fs::read(dir.join("cohort.projection_scores.bin"))? == fs::read(&from_cache)?,
        "projection from the reparsed JSON differs from projection from the fit-written cache"
    );
    Ok(())
}
