//! Sites where a file holds one allele alone, because nobody in it carries another: `0` in a
//! `.bim`, an ALT of `.` in a VCF or `.pvar`. The same people must score the same, and stand at the
//! same place on a model's principal components, whether or not the file names the allele they lack.

use super::cli_outputs::{SCORE_BIN, assert_success, run, with_suffix};
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::process::Command;
use tempfile::tempdir;

/// Everyone's calls at one site, as copies of ALT (`None` is a missing call), with the alleles
/// score rows know there.
#[derive(Clone, Copy)]
struct Row {
    chromosome: &'static str,
    position: u32,
    reference: &'static str,
    alternates: &'static [&'static str],
    copies: &'static [Option<u8>],
}

const fn row(
    position: u32,
    reference: &'static str,
    alternates: &'static [&'static str],
    copies: &'static [Option<u8>],
) -> Row {
    Row { chromosome: "1", position, reference, alternates, copies }
}

impl Row {
    /// The one allele everyone with a call carries, if there is one.
    fn lone_allele(&self) -> Option<&'static str> {
        let called: Vec<u8> = self.copies.iter().flatten().copied().collect();
        if called.iter().all(|&copies| copies == 0) {
            Some(self.reference)
        } else if called.iter().all(|&copies| copies == 2) {
            Some(self.alternates[0])
        } else {
            None
        }
    }

    /// The ALTs a file that declares its REF lists.
    fn written_alternates(&self, unseen: Unseen) -> &'static [&'static str] {
        let lone = unseen == Unseen::Unnamed && self.lone_allele() == Some(self.reference);
        if lone { &["."] } else { self.alternates }
    }
}

/// How a file writes the allele nobody carries.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unseen {
    Named,
    Unnamed,
}

const HEADER: &str = "variant_id\teffect_allele\tother_allele\tS\n";

/// Writes `rows` as `<dir>/P.{bed,bim,fam}`, one `.bim` row an ALT.
fn write_plink(dir: &Path, rows: &[Row], sex: u8, unseen: Unseen) {
    let people = rows[0].copies.len();
    let (mut bim, mut bed) = (String::new(), vec![0x6c, 0x1b, 0x01]);
    for row in rows {
        let lone = row.lone_allele().filter(|_| unseen == Unseen::Unnamed);
        let listed = if lone.is_some() { 1 } else { row.alternates.len() };
        for alternate in &row.alternates[..listed] {
            let (allele1, allele2) = match lone {
                Some(allele) if allele == row.reference => ("0", allele),
                Some(allele) => (allele, "0"),
                None => (*alternate, row.reference),
            };
            bim.push_str(&format!("{}\t.\t0\t{}\t{allele1}\t{allele2}\n", row.chromosome, row.position));
            // Two copies of allele 1 are 0, one 2, none 3, and a missing call 1.
            let mut packed = vec![0u8; people.div_ceil(4)];
            for (person, copies) in row.copies.iter().enumerate() {
                let code: u8 = copies.map_or(1, |copies| [3, 2, 0][usize::from(copies)]);
                packed[person / 4] |= code << (2 * (person % 4));
            }
            bed.extend(packed);
        }
    }
    let fam: String = (1..=people).map(|person| format!("P{person} P{person} 0 0 {sex} -9\n")).collect();
    fs::write(dir.join("P.bim"), bim).unwrap();
    fs::write(dir.join("P.bed"), bed).unwrap();
    fs::write(dir.join("P.fam"), fam).unwrap();
}

/// Writes `rows` as `<dir>/Q.{pgen,pvar,psam}`, one record an ALT, as calls of fixed width.
fn write_pgen(dir: &Path, rows: &[Row], sex: u8, unseen: Unseen) {
    let people = rows[0].copies.len();
    let (mut pvar, mut calls, mut records) = (String::from("#CHROM\tPOS\tID\tREF\tALT\n"), Vec::new(), 0u32);
    for row in rows {
        let Row { chromosome, position, reference, .. } = row;
        for alternate in row.written_alternates(unseen) {
            pvar.push_str(&format!("{chromosome}\t{position}\t.\t{reference}\t{alternate}\n"));
            let mut packed = vec![0u8; people.div_ceil(4)];
            for (person, copies) in row.copies.iter().enumerate() {
                packed[person / 4] |= copies.unwrap_or(3) << (2 * (person % 4));
            }
            calls.extend(packed);
            records += 1;
        }
    }
    let mut pgen = vec![0x6c, 0x1b, 0x02];
    pgen.extend(records.to_le_bytes());
    pgen.extend((people as u32).to_le_bytes());
    pgen.push(0x40);
    pgen.extend(calls);
    let psam: String = (1..=people).map(|person| format!("P{person}\t{sex}\n")).collect();
    fs::write(dir.join("Q.pvar"), pvar).unwrap();
    fs::write(dir.join("Q.pgen"), pgen).unwrap();
    fs::write(dir.join("Q.psam"), format!("#IID\tSEX\n{psam}")).unwrap();
}

/// Writes `rows` as `<dir>/P.vcf`, each call as `genotypes` writes its copies of ALT.
fn write_vcf(dir: &Path, rows: &[Row], genotypes: [&str; 3], unseen: Unseen) {
    let people: Vec<String> = (1..=rows[0].copies.len()).map(|person| format!("\tP{person}")).collect();
    let mut vcf = format!(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT{}\n",
        people.concat()
    );
    for row in rows {
        let alternates = row.written_alternates(unseen).join(",");
        let calls: String = row
            .copies
            .iter()
            .map(|copies| format!("\t{}", copies.map_or("./.", |copies| genotypes[usize::from(copies)])))
            .collect();
        let Row { chromosome, position, reference, .. } = row;
        vcf.push_str(&format!("{chromosome}\t{position}\t.\t{reference}\t{alternates}\t.\tPASS\t.\tGT{calls}\n"));
    }
    fs::write(dir.join("P.vcf"), vcf).unwrap();
}

/// The `.sscore` text of scoring `<dir>/<genotypes>` with the score rows `weights`.
fn score(dir: &Path, genotypes: &str, weights: &str) -> String {
    fs::write(dir.join("w.tsv"), format!("{HEADER}{weights}")).unwrap();
    let out = dir.join("out").join(genotypes);
    let (weights, genotypes) = (dir.join("w.tsv"), dir.join(genotypes));
    let mut args = vec![
        weights.as_os_str(),
        genotypes.as_os_str(),
        OsStr::new("--emit-components"),
        OsStr::new("--out"),
        out.as_os_str(),
    ];
    if genotypes.extension() == Some(OsStr::new("pgen")) {
        args.extend(["--build", "38"].map(OsStr::new));
    }
    assert_success(&run(SCORE_BIN, dir, &args));
    fs::read_to_string(with_suffix(&out, "sscore")).unwrap()
}

/// The output for a score with `count` variants and each person's sum and missing count.
fn expected(count: u32, people: &[(&str, u32)]) -> String {
    let rows: String = people
        .iter()
        .enumerate()
        .map(|(index, (sum, missing))| format!("P{}\t{sum}\t{missing}\n", index + 1))
        .collect();
    format!("#SCORE_VARIANT_COUNT\tSCORE\tCOUNT\n#SCORE_VARIANT_COUNT\tS\t{count}\n#IID\tS_SUM\tS_MISSING_CT\n{rows}")
}

/// Every way to write `rows`, scored with `weights`, gives `want`.
fn assert_every_format_scores(rows: &[Row], sex: u8, weights: &str, want: &str) {
    for unseen in [Unseen::Named, Unseen::Unnamed] {
        assert_formats_score(rows, sex, unseen, weights, want);
    }
}

fn assert_formats_score(rows: &[Row], sex: u8, unseen: Unseen, weights: &str, want: &str) {
    let dir = tempdir().unwrap();
    write_plink(dir.path(), rows, sex, unseen);
    assert_eq!(score(dir.path(), "P.bed", weights), want, "PLINK, unseen alleles {unseen:?}");
    write_pgen(dir.path(), rows, sex, unseen);
    assert_eq!(score(dir.path(), "Q.pgen", weights), want, "PLINK 2, unseen alleles {unseen:?}");
    write_vcf(dir.path(), rows, ["0/0", "0/1", "1/1"], unseen);
    assert_eq!(score(dir.path(), "P.vcf", weights), want, "VCF, unseen alleles {unseen:?}");
}

/// A made-up model of two components over every ALT of `rows`, as `gnomon fit` writes one, and the
/// place of each person on them, worked out here: the least-squares solution over their calls.
fn model_and_places(rows: &[Row]) -> (String, Vec<[f64; 2]>) {
    let sites: Vec<(Row, &str)> =
        rows.iter().flat_map(|row| row.alternates.iter().map(move |alternate| (*row, *alternate))).collect();
    let size = (sites.len() as f64).sqrt();
    let loadings = |site: usize| [1.0 / size, if site % 2 == 0 { 1.0 / size } else { -1.0 / size }];
    let frequency = |site: usize| 0.1 + 0.1 * (site % 8) as f64;
    let scale = |site: usize| (2.0 * frequency(site) * (1.0 - frequency(site))).sqrt();
    let list = |value: &dyn Fn(usize) -> f64| {
        let values: Vec<String> = (0..sites.len()).map(|site| format!("{:e}", value(site))).collect();
        values.join(",")
    };
    let keys: Vec<String> = sites
        .iter()
        .map(|(row, alternate)| {
            let Row { chromosome, position, reference, .. } = row;
            format!(r#"{{"chromosome":"{chromosome}","position":{position},"alleles":["{reference}","{alternate}"]}}"#)
        })
        .collect();
    let model = format!(
        r#"{{"n_samples":100,"n_variants":{count},"scaler":{{"frequencies":[{}],"scales":[{}]}},"eigenvalues":[2.0,1.0],"singular_values":[14.0,10.0],"loadings":{{"nrows":{count},"ncols":2,"data":[{},{}]}},"component_weighted_norms_sq":[1.0,1.0],"variant_keys":[{}]}}"#,
        list(&frequency),
        list(&scale),
        list(&|site| loadings(site)[0]),
        list(&|site| loadings(site)[1]),
        keys.join(","),
        count = sites.len(),
    );
    let place = |person: usize| {
        let ([mut aa, mut ab, mut bb], [mut ya, mut yb]) = ([0.0; 3], [0.0; 2]);
        for (site, (row, _)) in sites.iter().enumerate() {
            if let Some(copies) = row.copies[person] {
                let [a, b] = loadings(site);
                let value = (f64::from(copies) - 2.0 * frequency(site)) / scale(site);
                (aa, ab, bb) = (aa + a * a, ab + a * b, bb + b * b);
                (ya, yb) = (ya + a * value, yb + b * value);
            }
        }
        let determinant = aa * bb - ab * ab;
        [(ya * bb - yb * ab) / determinant, (yb * aa - ya * ab) / determinant]
    };
    (model, (0..rows[0].copies.len()).map(place).collect())
}

/// Checks that `gnomon project` puts the people of `genotypes` at `places` on `model`.
fn assert_places(genotypes: &Path, model: &str, places: &[[f64; 2]], what: &str) {
    fs::write(genotypes.with_extension("hwe.json"), model).unwrap();
    let mut args = vec![OsStr::new("project"), genotypes.as_os_str()];
    if genotypes.extension() == Some(OsStr::new("pgen")) {
        args.extend(["--build", "38"].map(OsStr::new));
    }
    let output = run(env!("CARGO_BIN_EXE_gnomon"), genotypes.parent().unwrap(), &args);
    assert_success(&output);
    let matrix = fs::read(genotypes.with_extension("projection_scores.bin")).unwrap();
    let word = |at: usize| <[u8; 8]>::try_from(&matrix[at..at + 8]).unwrap();
    let shape = [12, 20].map(|at| u64::from_le_bytes(word(at)) as usize);
    assert_eq!(shape, [places.len(), 2], "{what}");
    for (person, place) in places.iter().enumerate() {
        for (component, expected) in place.iter().enumerate() {
            let score = f64::from_le_bytes(word(32 + 8 * (component * places.len() + person)));
            assert!(
                (score - expected).abs() < 1e-10,
                "{what}, person {person}, component {component}: {score} instead of {expected}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

/// Every way to write `rows` puts the people at the same place on a model's components.
fn assert_every_format_places(rows: &[Row], sex: u8) {
    let (model, places) = model_and_places(rows);
    for unseen in [Unseen::Named, Unseen::Unnamed] {
        let dir = tempdir().unwrap();
        write_plink(dir.path(), rows, sex, unseen);
        assert_places(&dir.path().join("P.bed"), &model, &places, &format!("PLINK, unseen alleles {unseen:?}"));
        write_pgen(dir.path(), rows, sex, unseen);
        assert_places(&dir.path().join("Q.pgen"), &model, &places, &format!("PLINK 2, unseen alleles {unseen:?}"));
        write_vcf(dir.path(), rows, ["0/0", "0/1", "1/1"], unseen);
        assert_places(&dir.path().join("P.vcf"), &model, &places, &format!("VCF, unseen alleles {unseen:?}"));
    }
}

/// People who all carry one allele at some of a model's sites, on either side of it, at a site with
/// two of the model's SNPs, and with calls missing.
#[test]
fn people_stand_at_one_place_whether_or_not_the_allele_they_lack_is_named() {
    let rows = [
        row(1010, "A", &["G"], &[Some(0), Some(0), None]),
        row(1040, "C", &["T"], &[Some(0), Some(1), Some(2)]),
        row(1070, "G", &["A"], &[Some(2), Some(2), Some(2)]),
        row(1100, "T", &["C", "G"], &[Some(0), Some(0), Some(0)]),
        row(1130, "A", &["T"], &[Some(0), Some(0), Some(0)]),
        row(1160, "C", &["A"], &[Some(1), Some(0), None]),
        row(1190, "G", &["C"], &[Some(2), Some(2), None]),
    ];
    assert_every_format_places(&rows, 0);
}

/// A man's X, called in a VCF as one allele or as two copies of it.
#[test]
fn a_mans_x_puts_him_at_one_place_however_a_vcf_calls_it() {
    let x = |position, reference, alternates, copies| Row {
        chromosome: "X",
        ..row(position, reference, alternates, copies)
    };
    let rows = [
        x(5_000_000, "A", &["G"], &[Some(0)]),
        x(5_000_100, "C", &["T"], &[Some(2)]),
        x(5_000_200, "G", &["A"], &[Some(2)]),
        x(5_000_300, "T", &["C"], &[Some(0)]),
    ];
    assert_every_format_places(&rows, 1);
    let (model, places) = model_and_places(&rows);
    for unseen in [Unseen::Named, Unseen::Unnamed] {
        let dir = tempdir().unwrap();
        write_vcf(dir.path(), &rows, ["0", "?", "1"], unseen);
        assert_places(&dir.path().join("P.vcf"), &model, &places, &format!("one allele, unseen {unseen:?}"));
    }
}

/// One person, with the effect allele on either side, a palindrome, two copies of the ALT, a
/// missing call, and two rows of one score that put different alleles beside the one the person
/// carries, which are two variants of the score.
#[test]
fn one_person_scores_alike_whether_or_not_the_allele_they_lack_is_named() {
    let rows = [
        row(1010, "A", &["G"], &[Some(0)]),
        row(1040, "C", &["T"], &[Some(0)]),
        row(1070, "G", &["A"], &[Some(1)]),
        row(1100, "T", &["C"], &[Some(2)]),
        row(1110, "T", &["C"], &[Some(2)]),
        row(1130, "A", &["T"], &[Some(0)]),
        row(1160, "A", &["G"], &[None]),
        row(1190, "A", &["G", "C"], &[Some(0)]),
        row(1220, "A", &["G", "C"], &[None]),
    ];
    let weights = "1:1010\tA\tG\t1\n1:1040\tT\tC\t10\n1:1070\tA\tG\t100\n1:1100\tT\tC\t1000\n\
                   1:1110\tC\tT\t0.5\n1:1130\tA\tT\t10000\n1:1160\tG\tA\t100000\n\
                   1:1190\tG\tA\t1000000\n1:1190\tA\tC\t10000000\n\
                   1:1220\tG\tA\t3\n1:1220\tA\tC\t5\n";
    // 2×1 + 0 + 1×100 + 0 + 2×0.5 + 2×10000 + missing + 0 + 2×10000000 + two missing.
    assert_every_format_scores(&rows, 0, weights, &expected(11, &[("20020103.0", 3)]));
}

/// Several people, where only some sites have one allele, with a missing call among them.
#[test]
fn people_score_alike_where_some_sites_hold_one_allele() {
    let rows = [
        row(1010, "A", &["G"], &[Some(0), Some(0), None, Some(0), Some(0)]),
        row(1040, "C", &["T"], &[Some(0), Some(1), Some(2), None, Some(0)]),
        row(1070, "G", &["A"], &[Some(2), Some(2), Some(2), Some(2), None]),
    ];
    let weights = "1:1010\tA\tG\t1\n1:1040\tT\tC\t10\n1:1070\tG\tA\t100\n1:1070\tA\tG\t0.25\n";
    let want = expected(3, &[("2.5", 0), ("12.5", 0), ("20.5", 1), ("2.5", 1), ("2.0", 1)]);
    assert_every_format_scores(&rows, 0, weights, &want);
}

/// Two records of one variant: calls that disagree leave the person missing, a call beside a missing
/// one counts, and calls that agree count once.
#[test]
fn records_repeating_a_variant_score_alike_whether_or_not_each_names_both_alleles() {
    let rows = [
        row(1010, "A", &["G"], &[Some(0), Some(1)]),
        row(1010, "A", &["G"], &[Some(1), Some(1)]),
        row(1040, "C", &["T"], &[None, Some(0)]),
        row(1040, "C", &["T"], &[Some(1), Some(0)]),
        row(1070, "G", &["A"], &[Some(0), Some(0)]),
        row(1070, "G", &["A"], &[Some(0), Some(0)]),
    ];
    let weights = "1:1010\tG\tA\t1\n1:1040\tT\tC\t10\n1:1070\tG\tA\t100\n";
    assert_every_format_scores(&rows, 0, weights, &expected(3, &[("210.0", 1), ("201.0", 0)]));
}

/// A row of one allele beside rows that name both, as of an array's probe for an ALT nobody carries:
/// it misses the ALT a person has, so its call counts only where the other rows have none.
#[test]
fn a_call_of_both_alleles_goes_before_one_of_a_row_that_holds_one() {
    let rows = [
        row(1010, "A", &["G"], &[Some(0), Some(0), None]),
        row(1010, "A", &["G"], &[Some(1), None, Some(2)]),
        row(1040, "C", &["T"], &[Some(1), None, None]),
        row(1040, "C", &["T"], &[Some(0), Some(0), None]),
        // The REF beside T waits on the calls of A too.
        row(1070, "G", &["A"], &[Some(0), Some(0), None]),
        row(1070, "G", &["A"], &[Some(1), Some(0), None]),
        row(1070, "G", &["T"], &[Some(0), Some(1), None]),
    ];
    let weights = "1:1010\tG\tA\t1\n1:1040\tC\tT\t10\n1:1070\tA\tG\t100\n1:1070\tG\tT\t1000\n";
    let want = expected(4, &[("1111.0", 0), ("1020.0", 0), ("2.0", 3)]);
    assert_formats_score(&rows, 0, Unseen::Unnamed, weights, &want);
}

/// A man's X, called as one allele or as two copies of it.
#[test]
fn a_mans_x_scores_alike_whether_or_not_the_allele_he_lacks_is_named() {
    let x = |position, reference, alternates, copies| Row {
        chromosome: "X",
        ..row(position, reference, alternates, copies)
    };
    let rows = [
        x(5_000_000, "A", &["G"], &[Some(0)]),
        x(5_000_100, "C", &["T"], &[Some(0)]),
        x(5_000_200, "G", &["A"], &[Some(2)]),
    ];
    let weights = "X:5000000\tA\tG\t1\nX:5000100\tT\tC\t10\nX:5000200\tA\tG\t100\n";
    assert_every_format_scores(&rows, 1, weights, &expected(3, &[("202.0", 0)]));
    // A VCF counts a haploid call as the one copy it writes, named ALT or not.
    for unseen in [Unseen::Named, Unseen::Unnamed] {
        let dir = tempdir().unwrap();
        write_vcf(dir.path(), &rows, ["0", "?", "1"], unseen);
        assert_eq!(score(dir.path(), "P.vcf", weights), expected(3, &[("101.0", 0)]));
    }
}

/// `len` made-up bases, the same on every run.
#[cfg(target_os = "linux")]
fn bases(mut state: u64, len: usize) -> String {
    let next = |_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ["A", "C", "G", "T"][(state >> 62) as usize]
    };
    (0..len).map(next).collect()
}

/// A man's consumer file, which writes what he carries and never an allele he lacks, scores and
/// stands on a model's components as his PLINK and VCF files do: on the score's build, lifted to it,
/// with calls placed on a panel, and written on the opposite strand. A file too short to show its
/// build is refused.
#[cfg(target_os = "linux")]
#[test]
fn a_consumer_file_scores_as_the_same_persons_plink_and_vcf_files() {
    /// How far GRCh38 positions lie past GRCh37 ones here.
    const SHIFT: usize = 500;
    let old: Vec<(&str, String)> = vec![("1", bases(1, 52_000)), ("X", bases(2, 9_000))];
    let new: Vec<(&str, String)> = old
        .iter()
        .zip(3..)
        .map(|((name, sequence), seed)| (*name, bases(seed, SHIFT) + sequence))
        .collect();
    let base = |chromosome: &str, position: u32| {
        let sequence = &new.iter().find(|(name, _)| *name == chromosome).unwrap().1;
        &sequence[position as usize - 1..position as usize]
    };
    let site = |chromosome: &'static str, position: u32, palindrome: bool, copies: &'static [Option<u8>]| {
        let (reference, alternates): (_, &[&str]) = match (base(chromosome, position), palindrome) {
            ("A", false) => ("A", &["G"]),
            ("C", false) => ("C", &["T"]),
            ("G", false) => ("G", &["A"]),
            ("T", false) => ("T", &["C"]),
            ("A", true) => ("A", &["T"]),
            ("C", true) => ("C", &["G"]),
            ("G", true) => ("G", &["C"]),
            _ => ("T", &["A"]),
        };
        Row { chromosome, position, reference, alternates, copies }
    };
    let rows = [
        site("1", 1000, false, &[Some(0)]),
        site("1", 1040, false, &[Some(1)]),
        site("1", 1080, false, &[Some(2)]),
        site("1", 1120, true, &[Some(0)]),
        site("1", 1160, false, &[None]),
        site("X", 1000, false, &[Some(0)]),
        site("X", 1040, false, &[Some(2)]),
    ];
    // The score counts REF where `true`, and ALT elsewhere.
    let effects = [(true, 1), (true, 10), (false, 100), (true, 1000), (false, 10000), (true, 100000), (false, 1000000)];
    let weights: String = rows
        .iter()
        .zip(effects)
        .map(|(row, (counts_reference, weight))| {
            let (reference, alternate) = (row.reference, row.alternates[0]);
            let (effect, other) = if counts_reference { (reference, alternate) } else { (alternate, reference) };
            format!("{}:{}\t{effect}\t{other}\t{weight}\n", row.chromosome, row.position)
        })
        .collect();
    let want = expected(7, &[("2202212.0", 1)]);
    assert_every_format_scores(&rows, 1, &weights, &want);

    // Unscored calls enough for the converter to tell the file's build and strand.
    let filler: Vec<Row> = (0..2400u32)
        .map(|index| site("1", 2000 + 20 * index, false, if index % 2 == 0 { &[Some(0)] } else { &[Some(1)] }))
        .collect();
    let everything = [&rows[..5], &filler[..], &rows[5..]].concat();
    assert_every_format_places(&everything, 1);
    let (model, places) = model_and_places(&everything);
    let dir = tempdir().unwrap();
    let cache = dir.path().join("cache");
    let references = cache.join("convert_genome/refs");
    let chains = cache.join("convert_genome/chains");
    fs::create_dir_all(&references).unwrap();
    fs::create_dir_all(&chains).unwrap();
    for (file, genome) in [("hg19.fa", &old), ("hg38.fa", &new)] {
        let text: String = genome.iter().map(|(name, sequence)| format!(">chr{name}\n{sequence}\n")).collect();
        fs::write(references.join(file), text).unwrap();
    }
    let chain: String = old
        .iter()
        .zip(1..)
        .map(|((name, sequence), id)| {
            let (from, to) = (sequence.len(), sequence.len() + SHIFT);
            format!("chain 1000 chr{name} {from} + 0 {from} chr{name} {to} + {SHIFT} {to} {id}\n{from}\n\n")
        })
        .collect();
    fs::write(chains.join("hg19ToHg38.over.chain"), chain).unwrap();
    let panel = dir.path().join("sites.vcf");
    let sites: String = rows[..2]
        .iter()
        .map(|row| format!("chr1\t{}\t.\t{}\t{}\t.\tPASS\t.\n", row.position, row.reference, row.alternates[0]))
        .collect();
    fs::write(
        &panel,
        format!("##fileformat=VCFv4.2\n##contig=<ID=chr1>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n{sites}"),
    )
    .unwrap();

    fs::write(dir.path().join("w.tsv"), format!("{HEADER}{weights}")).unwrap();
    for (name, filler, shift, opposite, panel) in [
        ("same_build", &filler[..], 0, false, None),
        ("lifted", &filler[..], SHIFT, false, None),
        ("on_a_panel", &filler[..], 0, false, Some(&panel)),
        ("opposite", &filler[..], 0, true, None),
        ("opposite_lifted", &filler[..], SHIFT, true, None),
        ("too_short", &filler[..0], 0, false, None),
    ] {
        let mut calls = String::from("# rsid\tchromosome\tposition\tgenotype\n");
        for (index, row) in filler.iter().chain(&rows).enumerate() {
            let (reference, alternate) = (row.reference, row.alternates[0]);
            let genotype = match row.copies[0] {
                None => "--".to_string(),
                Some(0) if row.chromosome == "X" => reference.to_string(),
                Some(_) if row.chromosome == "X" => alternate.to_string(),
                Some(0) => reference.repeat(2),
                Some(1) => format!("{reference}{alternate}"),
                Some(_) => alternate.repeat(2),
            };
            let genotype: String = genotype
                .chars()
                .map(|base| match base {
                    'A' if opposite => 'T',
                    'C' if opposite => 'G',
                    'G' if opposite => 'C',
                    'T' if opposite => 'A',
                    base => base,
                })
                .collect();
            let position = row.position as usize - shift;
            calls.push_str(&format!("rs{index}\t{}\t{position}\t{genotype}\n", row.chromosome));
        }
        let file = dir.path().join(format!("{name}.txt"));
        fs::write(&file, calls).unwrap();
        let out = dir.path().join("out").join(name);
        let mut command = Command::new(SCORE_BIN);
        command
            .current_dir(dir.path())
            .env("XDG_CACHE_HOME", &cache)
            .args([dir.path().join("w.tsv"), file])
            .arg("--reference")
            .arg(references.join("hg38.fa"))
            .arg("--emit-components")
            .arg("--out")
            .arg(&out);
        if let Some(panel) = panel {
            command.arg("--panel").arg(panel);
        }
        let output = command.output().unwrap();
        if filler.is_empty() {
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success() && error.contains("--build GRCh37 or --build GRCh38"), "{error}");
            assert!(!with_suffix(&out, "sscore").exists());
            continue;
        }
        assert_success(&output);
        // The converter names the person after the file.
        let want = want.replace("P1\t", &format!("{name}\t"));
        assert_eq!(fs::read_to_string(with_suffix(&out, "sscore")).unwrap(), want);
        let folders = |of: &Path| -> Vec<_> {
            fs::read_dir(of).unwrap().map(|entry| entry.unwrap().path()).filter(|path| path.is_dir()).collect()
        };
        // The conversion is in a folder of its own in the cache named after the file.
        let converted = folders(&dir.path().join("out/gnomon_score_cache"))
            .into_iter()
            .filter(|cache| cache.file_name().unwrap().to_string_lossy().starts_with(&format!("{name}.")))
            .flat_map(|cache| folders(&cache))
            .map(|conversion| conversion.join("genotypes.bed"))
            .find(|bed| bed.is_file())
            .unwrap();
        assert_places(&converted, &model, &places, name);
    }
}
