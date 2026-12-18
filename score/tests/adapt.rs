//! `gnomon adapt` through the real binary, on made-up people whose chromosomes are copies of eight.

use std::error::Error;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use super::cli_outputs::{assert_success, command, with_suffix};

type TestResult = Result<(), Box<dyn Error>>;

/// The variants that follow from which of the eight a chromosome is a copy of: the last one is missing.
const LINKED: usize = 13;
const POPULATIONS: [(&str, &str); 4] = [("P1", "NORTH"), ("P2", "NORTH"), ("P3", "SOUTH"), ("P4", "SOUTH")];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Each variant's chromosome and position: the linked ones, one beside them that nothing goes with, and
/// one on a chromosome of its own.
fn variants() -> Vec<(u8, u32)> {
    let mut variants: Vec<(u8, u32)> = (0..12).map(|number| (1, 1_000_000 + 5_000 * number)).collect();
    variants.extend([(1, 1_030_500), (1, 1_031_000), (2, 500)]);
    variants
}

/// The copies of G that `count` people of each population have of each variant.
fn people(rng: &mut Rng, patterns: &[[u8; LINKED]; 8], count: usize) -> Vec<Vec<u8>> {
    let mut people = Vec::new();
    for population in 0..POPULATIONS.len() as u64 {
        for _ in 0..count {
            let mut copies = vec![0u8; variants().len()];
            for _ in 0..2 {
                let of = if rng.below(2) == 0 { rng.below(8) } else { (rng.below(4) + 2 * population) % 8 };
                for (copies, allele) in copies.iter_mut().zip(patterns[of as usize]) {
                    *copies += allele;
                }
                copies[LINKED] += u8::from(rng.below(10) < 3);
                copies[LINKED + 1] += u8::from(rng.below(10) < 4);
            }
            people.push(copies);
        }
    }
    people
}

/// Writes a fileset of `people` with the variants for which `has` says so.
fn write_fileset(prefix: &Path, people: &[Vec<u8>], has: impl Fn(usize) -> bool) -> TestResult {
    let (mut bim, mut bed) = (String::new(), vec![0x6c, 0x1b, 1]);
    for (number, (chromosome, position)) in variants().into_iter().enumerate().filter(|(number, _)| has(*number)) {
        bim += &format!("{chromosome}\tv{number}\t0\t{position}\tG\tA\n");
        bed.extend(people.chunks(4).map(|four| {
            four.iter().rev().fold(0u8, |byte, copies| byte << 2 | [3, 2, 0][usize::from(copies[number])])
        }));
    }
    let fam: String = (0..people.len()).map(|person| format!("I{person} I{person} 0 0 0 -9\n")).collect();
    fs::write(prefix.with_extension("bim"), bim)?;
    fs::write(prefix.with_extension("bed"), bed)?;
    fs::write(prefix.with_extension("fam"), fam)?;
    Ok(())
}

/// Writes `people` as a BGZF VCF at `path`, sorted by position as one has to be.
fn write_vcf(path: &Path, people: &[Vec<u8>]) -> TestResult {
    let mut text = String::from("##fileformat=VCFv4.2\n##contig=<ID=1>\n##contig=<ID=2>\n");
    text += "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
    text += "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    (0..people.len()).for_each(|person| text += &format!("\tI{person}"));
    let mut sites: Vec<(usize, (u8, u32))> = variants().into_iter().enumerate().collect();
    sites.sort_by_key(|&(_, site)| site);
    for (number, (chromosome, position)) in sites {
        text += &format!("\n{chromosome}\t{position}\t.\tA\tG\t.\tPASS\t.\tGT");
        people.iter().for_each(|copies| text += ["\t0/0", "\t0/1", "\t1/1"][usize::from(copies[number])]);
    }
    text.push('\n');
    let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
    writer.write_all(text.as_bytes())?;
    fs::write(path, writer.finish()?)?;
    Ok(())
}

/// The sums of the one score of `file` for the people of the fileset `prefix`.
fn sums(file: &Path, prefix: &Path, out: &Path) -> Result<Vec<f64>, Box<dyn Error>> {
    assert_success(&command("score").arg(file).arg(prefix).arg("--out").arg(out).args(["--emit-components", "--build", "38"]).output()?);
    let text = fs::read_to_string(with_suffix(out, "sscore"))?;
    let mut lines = text.lines().skip_while(|line| !line.starts_with("#IID"));
    let header: Vec<&str> = lines.next().ok_or("no header")?.split('\t').collect();
    let column = header.iter().position(|name| name.ends_with("_SUM")).ok_or("no sum")?;
    lines.map(|line| Ok(line.split('\t').nth(column).ok_or("a short line")?.parse()?)).collect()
}

/// A missing variant that its neighbours give exactly moves to them, so that the genotypes without it give
/// new people the score they have with it, but for one number that is the same for all. One that nothing
/// goes with, one without a neighbour and one that the panel lacks stay lost, and the report says so.
#[test]
fn a_missing_variant_moves_to_the_neighbours_that_predict_it_and_no_other_does() -> TestResult {
    let dir = tempfile::tempdir()?;
    let at = |name: &str| dir.path().join(name);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut patterns = [[0u8; LINKED]; 8];
    for number in 0..LINKED {
        while [0, 8].contains(&patterns.iter().map(|pattern| pattern[number]).sum::<u8>()) {
            patterns.iter_mut().for_each(|pattern| pattern[number] = rng.below(2) as u8);
        }
    }
    let panel = people(&mut rng, &patterns, 120);
    let cohort = people(&mut rng, &patterns, 50);
    write_fileset(&at("panel"), &panel, |_| true)?;
    write_vcf(&at("panel.vcf.gz"), &panel)?;
    write_fileset(&at("whole"), &cohort, |_| true)?;
    let listed = |number: usize| number < LINKED - 1;
    write_fileset(&at("chip"), &cohort, listed)?;
    let mut table = String::from("#IID\tSuperPop\tPopulation\n");
    for (number, _) in panel.iter().enumerate() {
        let (population, group) = POPULATIONS[number / 120];
        table += &format!("I{number}\t{group}\t{population}\n");
    }
    fs::write(at("people.tsv"), table)?;
    // The list writes every other variant's alleles the other way round than the panel.
    let sites: String = variants()
        .into_iter()
        .enumerate()
        .filter(|(number, _)| listed(*number))
        .map(|(number, (chromosome, position))| {
            let alleles = ["G\tA", "A\tG"][number % 2];
            format!("{chromosome}\tv{number}\t0\t{position}\t{alleles}\n")
        })
        .collect();
    fs::write(at("sites.bim"), sites)?;

    // One row counts only whether a person has the allele. Two of the listed variants have no weight.
    let header = "#pgs_id=MADE_UP\n#genome_build=GRCh38\nchr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\tis_dominant\n";
    let (mut kept, mut lost, mut all) = (String::from(header), String::new(), 0.0);
    let mut turned = String::from(header);
    for (number, (chromosome, position)) in variants().into_iter().enumerate().filter(|(number, _)| number % 5 != 3 || *number > 11) {
        let (effect, other) = if number % 3 == 0 { ("G", "A") } else { ("A", "G") };
        let weight = [0.5, -0.25, 1.0, -0.75][number % 4];
        all += f64::abs(weight);
        let row = |effect: &str, other: &str| {
            format!("{chromosome}\t{position}\t{effect}\t{other}\t{weight}\t{}\n", if number == 6 { "True" } else { "False" })
        };
        turned += &if effect == "G" { row("C", "T") } else { row("T", "C") };
        let part = if number < LINKED { &mut kept } else { &mut lost };
        part.push_str(&row(effect, other));
    }
    fs::write(at("kept.txt"), &kept)?;
    fs::write(at("score.txt"), format!("{kept}{lost}1\t1031500\tC\tT\t2\tFalse\n"))?;
    fs::write(at("turned.txt"), format!("{turned}1\t1031500\tC\tT\t2\tFalse\n"))?;
    all += 2.0;

    let by_panel = |score: &str, panel: &str, out: &str| {
        command("adapt")
            .arg(at(score))
            .args(["--build", "38", "--sites"])
            .arg(at("sites.bim"))
            .arg("--panel")
            .arg(at(panel))
            .arg("--populations")
            .arg(at("people.tsv"))
            .arg("--out")
            .arg(at(out))
            .output()
    };
    let run = by_panel("score.txt", "panel.bed", "new")?;
    assert_success(&run);
    assert_success(&by_panel("score.txt", "panel.vcf.gz", "of_vcf")?);
    // So does a score whose rows are on the other strand.
    assert_success(&by_panel("turned.txt", "panel.bed", "of_turned")?);
    for told in ["missing.tsv", "adapted.tsv", "moves.tsv", "scores/MADE_UP.txt"] {
        let of = |out: &str| fs::read_to_string(at(&format!("{out}.{told}")));
        assert_eq!(of("of_vcf")?, of("new")?, "{told}");
        assert_eq!(of("of_turned")?, of("new")?, "{told}");
    }
    assert_eq!(String::from_utf8(run.stdout)?.trim(), at("new.scores").display().to_string());

    let moves = fs::read_to_string(at("new.missing.tsv"))?;
    let status: Vec<(&str, &str)> = moves
        .lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .map(|fields| (fields[0], fields[3]))
        .collect();
    assert_eq!(
        status,
        [("1:1030500", "moved"), ("1:1031000", "not_predicted"), ("1:1031500", "not_in_panel"), ("2:500", "not_predicted")],
        "{moves}"
    );

    let compared = fs::read_to_string(at("new.adapted.tsv"))?;
    // Variants 12, 13 and 14 have the weights 0.5, -0.25 and 1.
    let (missing, still) = ((0.5 + 0.25 + 1.0 + 2.0) / all, (0.25 + 1.0 + 2.0) / all);
    let mut groups = Vec::new();
    for fields in compared.lines().skip(1).map(|line| line.split('\t').collect::<Vec<_>>()) {
        let number = |column: usize| fields[column].parse::<f64>().expect("a number");
        assert_eq!((fields[0], number(2)), ("MADE_UP", 240.0));
        assert!((number(3) - missing).abs() < 1e-4 && (number(4) - still).abs() < 1e-4, "{compared}");
        assert!(number(5) < number(6) && number(6) < 1.0, "{compared}");
        groups.push(fields[1].to_string());
    }
    assert_eq!(groups, ["NORTH", "SOUTH"]);

    // Every line of the table is on the one variant that moved, and gives a neighbour as the list has it.
    let table = fs::read_to_string(at("new.moves.tsv"))?;
    let rows: Vec<Vec<&str>> = table.lines().skip(2).map(|line| line.split('\t').collect()).collect();
    assert!(table.starts_with("#genome_build=GRCh38\nmissing_id\t") && !rows.is_empty(), "{table}");
    assert!(rows.iter().all(|row| row.len() == 7 && row[..3] == ["1:1030500", "G", "A"]), "{table}");

    // The table alone makes the same score, without the panel.
    let again = command("adapt")
        .arg(at("score.txt"))
        .arg("--sites")
        .arg(at("sites.bim"))
        .arg("--moves")
        .arg(at("new.moves.tsv"))
        .arg("--out")
        .arg(at("again"))
        .output()?;
    assert_success(&again);
    let score = |name: &str| fs::read_to_string(at(name).join("MADE_UP.txt"));
    assert_eq!(score("new.scores")?, score("again.scores")?);
    assert!(!at("again.adapted.tsv").exists());

    let whole = sums(&at("kept.txt"), &at("whole"), &at("whole_result"))?;
    let adapted = sums(&at("new.scores"), &at("chip"), &at("chip_result"))?;
    let apart: Vec<f64> = whole.iter().zip(&adapted).map(|(whole, adapted)| whole - adapted).collect();
    assert_eq!(apart.len(), 200);
    assert!(apart.iter().all(|difference| (difference - apart[0]).abs() < 1e-3), "{apart:?}");
    let version = score("new.scores")?.lines().find_map(|line| line.strip_prefix("#moves_sha256=").map(str::to_string));
    let version = version.ok_or("the score does not name its table")?;
    assert!(score("new.scores")?.contains(&format!("\n#weight_lost={still:.4}\n")), "{}", score("new.scores")?);
    let results = fs::read_to_string(with_suffix(&at("chip_result"), "sscore"))?;
    assert!(results.contains(&format!("\n#MOVES\tMADE_UP\t{version}\n")), "{results}");
    let account = fs::read_to_string(with_suffix(&at("chip_result"), "matched.tsv"))?;
    assert!(account.ends_with(&format!("\t{still:.4}\n")), "{account}");
    let without = sums(&at("kept.txt"), &at("chip"), &at("chip_without"))?;
    let apart: Vec<f64> = whole.iter().zip(&without).map(|(whole, without)| whole - without).collect();
    assert!(apart.iter().any(|difference| (difference - apart[0]).abs() > 0.4), "{apart:?}");
    Ok(())
}

/// A row on the other strand is written on the list's, or moves. An A/T row follows the others of its score, and is
/// left out where these are on both.
#[test]
fn an_a_t_row_follows_the_strand_of_its_score() -> TestResult {
    let dir = tempfile::tempdir()?;
    let at = |name: &str| dir.path().join(name);
    let listed = [(100, "A\tG"), (200, "A\tG"), (300, "A\tG"), (400, "A\tG"), (500, "A\tG"), (600, "T\tA")];
    fs::write(at("sites.bim"), listed.map(|(position, alleles)| format!("1\tv{position}\t0\t{position}\t{alleles}\n")).concat())?;
    fs::write(
        at("moves.tsv"),
        "missing_id\tmissing_allele\tmissing_other_allele\tneighbor_id\tneighbor_allele\tneighbor_other_allele\tweight\n1:700\tA\tG\t1:100\tA\tG\t0.5\n",
    )?;
    let of_other = ["100\tA\tG\t3", "200\tA\tG\t1", "300\tA\tG\t1", "400\tA\tG\t1", "500\tA\tG\t1"];
    let turned = "7 of 7 variants were written on the other strand and were turned.";
    let open = "3 of 7 variants were written on the other strand and were turned; 1 with 18.2% of its absolute weight could not be decided and were left out";
    for (as_written, expected_of_a_t, said) in [(0, Some("600\tT\tA\t2"), turned), (3, None, open)] {
        // The first rows are as the list has them; the others and the missing variant's are not.
        let mut score = String::from("#pgs_id=S\nchr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\n");
        for number in 1..=5 {
            score += &format!("1\t{}00\t{}\t1\n", number, if number <= as_written { "A\tG" } else { "T\tC" });
        }
        fs::write(at("score.txt"), score + "1\t600\tA\tT\t2\n1\t700\tT\tC\t4\n")?;
        let run = command("adapt")
            .arg(at("score.txt"))
            .arg("--sites")
            .arg(at("sites.bim"))
            .arg("--moves")
            .arg(at("moves.tsv"))
            .arg("--out")
            .arg(at(&format!("new{as_written}")))
            .output()?;
        assert_success(&run);
        let new = fs::read_to_string(at(&format!("new{as_written}.scores/S.txt")))?;
        let rows = new.lines().filter_map(|line| line.strip_prefix("1\t")).map(|line| line.rsplitn(3, '\t').last().unwrap_or(line));
        let expected: Vec<&str> = of_other.into_iter().chain(expected_of_a_t).collect();
        assert_eq!(rows.collect::<Vec<_>>(), expected, "{new}");
        let told = String::from_utf8(run.stderr)?;
        assert!(told.contains(said), "{told}");
    }
    Ok(())
}
