//! Survival calibration through the real `gnomon-calibrate` binary.

use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::Command;

use tempfile::tempdir;

/// Runs `gnomon-calibrate <args>` in `dir`, which must succeed, and returns its standard error.
fn calibrate(dir: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_gnomon-calibrate"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn gnomon-calibrate");
    super::assert_success(&output);
    String::from_utf8(output.stderr).expect("UTF-8 on standard error")
}

/// On this table some versions of gam refuse the competing event's fit and others make it (gnomon#2384).
/// Both are allowed. A model without absolute risk that does not say why, in `train` and in `infer`, is not.
#[test]
fn a_survival_model_gives_absolute_risk_or_the_reason_gam_refused_it() {
    let dir = tempdir().expect("tempdir");
    let mut train = "age_entry\tage_exit\tevent_target\tevent_competing\tscore\tsex\n".to_string();
    let mut people = "sample_id\tage_entry\tage_exit\tscore\tsex\n".to_string();
    for i in 0..32 {
        let (entry, exit, competing) = (20 + i % 5, 40 + i % 13, u8::from(i % 3 == 0));
        let (score, sex) = (f64::from(i * 7 % 32) / 8.0 - 2.0, i % 2);
        writeln!(train, "{entry}\t{exit}\t{}\t{competing}\t{score}\t{sex}", 1 - competing).expect("a row");
        writeln!(people, "p{i}\t{entry}\t{exit}\t{score}\t{sex}").expect("a row");
    }
    fs::write(dir.path().join("train.tsv"), train).expect("write train.tsv");
    fs::write(dir.path().join("people.tsv"), people).expect("write people.tsv");
    let trained = calibrate(dir.path(), &[
        "train", "train.tsv", "--num-pcs", "0", "--pgs-centers", "4",
        "--survival-baseline-knots", "4", "--survival-baseline-degree", "3",
    ]);
    let inferred = calibrate(dir.path(), &["infer", "people.tsv", "--model", "model.json"]);

    let predictions = fs::read_to_string(dir.path().join("predictions.tsv")).expect("read predictions.tsv");
    let mut rows = predictions.lines().map(|line| line.split('\t').collect::<Vec<_>>());
    let header = rows.next().expect("a header");
    let [absolute, net] = ["absolute_risk", "conditional_risk"]
        .map(|name| header.iter().position(|column| *column == name).expect(name));
    let rows: Vec<_> = rows.collect();
    assert_eq!(rows.len(), 32);
    match inferred.split_once("the competing event could not be fitted in training: gam error") {
        Some((_, reason)) => {
            assert!(reason.trim().len() > 20 && trained.contains(reason.trim()), "{trained}\n{inferred}");
            assert!(rows.iter().all(|row| row[absolute] == "NA"), "{predictions}");
        }
        None => {
            assert!(!trained.contains("net risk only"), "{trained}");
            for row in rows {
                let [absolute, net] = [absolute, net].map(|column| row[column].parse::<f64>().expect("a risk"));
                assert!(0.0 < absolute && absolute < net && net < 1.0, "absolute {absolute}, net {net}");
            }
        }
    }
}
