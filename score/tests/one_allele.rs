//! Sites where a file holds one allele alone, because nobody in it carries another: `0` in a
//! `.bim`, an ALT of `.` in a VCF or `.pvar`. The same people must score the same whether or not the file
//! names the allele they lack.

use super::cli_outputs::{SCORE_BIN, assert_success, run, with_suffix};
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

/// Everyone's calls at one site, as copies of ALT (`None` is a missing call), with the alleles
/// score rows know there.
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
#[derive(Clone, Copy, PartialEq)]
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
    assert_success(&run(
        SCORE_BIN,
        dir,
        &[
            weights.as_os_str(),
            genotypes.as_os_str(),
            OsStr::new("--emit-components"),
            OsStr::new("--out"),
            out.as_os_str(),
        ],
    ));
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
        let dir = tempdir().unwrap();
        write_plink(dir.path(), rows, sex, unseen);
        let name = if unseen == Unseen::Named { "named" } else { "unnamed" };
        assert_eq!(score(dir.path(), "P.bed", weights), want, "PLINK, unseen alleles {name}");
        write_pgen(dir.path(), rows, sex, unseen);
        assert_eq!(score(dir.path(), "Q.pgen", weights), want, "PLINK 2, unseen alleles {name}");
        write_vcf(dir.path(), rows, ["0/0", "0/1", "1/1"], unseen);
        assert_eq!(score(dir.path(), "P.vcf", weights), want, "VCF, unseen alleles {name}");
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
    let dir = tempdir().unwrap();
    for unseen in [Unseen::Named, Unseen::Unnamed] {
        write_vcf(dir.path(), &rows, ["0", "?", "1"], unseen);
        assert_eq!(score(dir.path(), "P.vcf", weights), expected(3, &[("101.0", 0)]));
    }
}
