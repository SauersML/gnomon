//! Exact score arithmetic along every way to compute. Random panels with missing calls, flipped
//! alleles, duplicate score lines, present zero weights, split multiallelic loci, variants measured
//! by two rows and all four PLINK codes are scored with both kernels, both divisions of the work,
//! some of the people and split filesets. Every sum and average must be the correctly rounded exact
//! rational, which this file derives from the written weights with its own integer arithmetic. The
//! same holds for VCF and BCF input, from GT calls, DS dosages and GP probabilities, and a GT panel
//! gives the same numbers as a VCF, a BCF and a PLINK fileset.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use gnomon::calls::{BedCalls, VariantCalls};
use gnomon::score::run::{Dispatch, Options, Scored, Split, score};
use gnomon::types::ScoreFiles;

use super::cli_outputs::{assert_success, command};

type TestResult = Result<(), Box<dyn Error>>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const PAIRS: [(&str, &str); 4] = [("A", "G"), ("C", "T"), ("A", "C"), ("G", "T")];

/// One `.bim` row and every person's two-bit call on it.
struct Row {
    chrom: u8,
    pos: u32,
    a1: &'static str,
    a2: &'static str,
    calls: Vec<u8>,
}

/// One score-file line: weights in millionths, `None` where the line leaves a score empty.
struct Line {
    chrom: u8,
    pos: u32,
    effect: &'static str,
    other: &'static str,
    weights: Vec<Option<i64>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Locus {
    Simple,
    /// A split site: rows G/A and C/A, allele 2 the REF A that both carry.
    Multiallelic,
    /// One variant measured by two rows, as an array's duplicate probe.
    Repeated,
}

struct Panel {
    people: usize,
    scores: usize,
    rows: Vec<Row>,
    lines: Vec<Line>,
    loci: Vec<(u8, u32, Locus)>,
}

impl Panel {
    fn random(rng: &mut Rng, people: usize, scores: usize) -> Self {
        let (mut rows, mut lines, mut loci) = (Vec::new(), Vec::new(), Vec::new());
        for chrom in 1..=2u8 {
            for j in 0..24u32 {
                let pos = 1000 + 10 * j;
                let calls = |rng: &mut Rng| (0..people).map(|_| rng.below(4) as u8).collect();
                let locus = match rng.below(12) {
                    0 | 1 => Locus::Multiallelic,
                    2 => Locus::Repeated,
                    _ => Locus::Simple,
                };
                let contexts: Vec<(&str, &str)> = match locus {
                    Locus::Simple => vec![PAIRS[rng.below(PAIRS.len())]],
                    Locus::Multiallelic => vec![("G", "A"), ("C", "A")],
                    Locus::Repeated => vec![("G", "A"), ("G", "A")],
                };
                for &(a1, a2) in &contexts {
                    rows.push(Row {
                        chrom,
                        pos,
                        a1,
                        a2,
                        calls: calls(rng),
                    });
                }
                loci.push((chrom, pos, locus));
                let line_count = 1 + usize::from(rng.below(4) == 0);
                for _ in 0..line_count {
                    let (a1, a2) = contexts[rng.below(contexts.len())];
                    let (effect, other) = if rng.below(2) == 0 { (a1, a2) } else { (a2, a1) };
                    let weights = (0..scores)
                        .map(|_| {
                            (rng.below(3) != 0).then(|| match rng.below(10) {
                                0 => 0,
                                1 => (rng.below(9) as i64 + 1) * 1_000_000,
                                _ => rng.below(4_000_001) as i64 - 2_000_000,
                            })
                        })
                        .collect();
                    lines.push(Line {
                        chrom,
                        pos,
                        effect,
                        other,
                        weights,
                    });
                }
            }
        }
        Self {
            people,
            scores,
            rows,
            lines,
            loci,
        }
    }

    /// Writes the panel as one fileset, or one per chromosome, and returns the prefixes.
    fn write_filesets(&self, dir: &Path, split: bool) -> Result<Vec<PathBuf>, Box<dyn Error>> {
        let fam: String = (0..self.people).map(|i| format!("F I{i} 0 0 0 -9\n")).collect();
        let parts: Vec<Vec<&Row>> = if split {
            (1..=2u8)
                .map(|chrom| self.rows.iter().filter(|row| row.chrom == chrom).collect())
                .collect()
        } else {
            vec![self.rows.iter().collect()]
        };
        let mut prefixes = Vec::new();
        for (part, rows) in parts.into_iter().enumerate() {
            let prefix = dir.join(format!("panel-{split}-{part}"));
            fs::write(prefix.with_extension("fam"), &fam)?;
            let bim: String = rows
                .iter()
                .enumerate()
                .map(|(i, row)| format!("{} v{part}_{i} 0 {} {} {}\n", row.chrom, row.pos, row.a1, row.a2))
                .collect();
            fs::write(prefix.with_extension("bim"), bim)?;
            let mut bed = vec![0x6c, 0x1b, 0x01];
            for row in rows {
                for chunk in row.calls.chunks(4) {
                    bed.push(chunk.iter().enumerate().fold(0u8, |byte, (i, &call)| byte | (call << (2 * i))));
                }
            }
            fs::write(prefix.with_extension("bed"), bed)?;
            prefixes.push(prefix);
        }
        Ok(prefixes)
    }

    fn write_scores(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let mut text = String::from("variant_id\teffect_allele\tother_allele");
        for score in 0..self.scores {
            text.push_str(&format!("\tS{score:02}"));
        }
        text.push('\n');
        for line in &self.lines {
            text.push_str(&format!("{}:{}\t{}\t{}", line.chrom, line.pos, line.effect, line.other));
            for weight in &line.weights {
                text.push('\t');
                if let Some(micro) = weight {
                    let sign = if *micro < 0 { "-" } else { "" };
                    text.push_str(&format!("{sign}{}.{:06}", micro.abs() / 1_000_000, micro.abs() % 1_000_000));
                }
            }
            text.push('\n');
        }
        fs::write(path, text)?;
        Ok(())
    }

    /// Per kept person (in `kept` order) and score: the exact sum in millionths, the score's
    /// variant count and the person's missing count, by the site rule written out plainly. Allele 2
    /// of every row is its REF and allele 1 its ALT. A line scores its effect allele's copies: an
    /// ALT's are the one value the rows measuring that variant agree on, and the REF's are two less
    /// every ALT's at the locus. Each (variant, score) is one matched variant, missing when a copy
    /// its lines need is unknown, and a score naming the REF through a variant needs every one.
    fn oracle(&self, kept: &[usize]) -> (Vec<i128>, Vec<u32>, Vec<u32>) {
        let scores = self.scores;
        let (mut sums, mut missing) = (vec![0i128; kept.len() * scores], vec![0u32; kept.len() * scores]);
        let mut counts = vec![0u32; scores];
        // Copies of allele 1 per PLINK code; `None` for the missing call.
        let alt_copies = |call: u8| [Some(2i64), None, Some(1), Some(0)][call as usize];
        for &(chrom, pos, _) in &self.loci {
            let rows: Vec<&Row> = self.rows.iter().filter(|r| r.chrom == chrom && r.pos == pos).collect();
            let lines: Vec<&Line> = self.lines.iter().filter(|l| l.chrom == chrom && l.pos == pos).collect();
            // The locus's variants, each the ALT that its rows carry.
            let mut variants: Vec<&str> = rows.iter().map(|row| row.a1).collect();
            variants.dedup();
            // A line's variant: the one whose ALT and REF are its two alleles.
            let variant_of = |line: &Line| {
                variants
                    .iter()
                    .position(|&alt| rows.iter().any(|row| {
                        row.a1 == alt
                            && ((row.a1 == line.effect && row.a2 == line.other)
                                || (row.a2 == line.effect && row.a1 == line.other))
                    }))
                    .expect("every line names a variant")
            };
            for score in 0..scores {
                for (variant, alt) in variants.iter().enumerate() {
                    let scored: Vec<&Line> = lines
                        .iter()
                        .copied()
                        .filter(|l| l.weights[score].is_some() && variant_of(l) == variant)
                        .collect();
                    if scored.is_empty() {
                        continue;
                    }
                    counts[score] += 1;
                    let names_reference = scored.iter().any(|line| line.effect != *alt);
                    for (k, &person) in kept.iter().enumerate() {
                        // Each variant's copies of its ALT over its rows: `None` when no row has a
                        // call, `Some(None)` when the calls disagree.
                        let copies = |alt: &str| -> Option<Option<i64>> {
                            let calls: Vec<i64> = rows
                                .iter()
                                .filter(|row| row.a1 == alt)
                                .filter_map(|row| alt_copies(row.calls[person]))
                                .collect();
                            let first = *calls.first()?;
                            Some(calls.iter().all(|&c| c == first).then_some(first))
                        };
                        let needed: Vec<&str> = if names_reference { variants.clone() } else { vec![alt] };
                        let known: Option<Vec<i64>> = needed.iter().map(|&alt| copies(alt).flatten()).collect();
                        let dose = |line: &Line, known: &[i64]| -> Option<i64> {
                            if line.effect == *alt {
                                return Some(copies(alt).flatten().expect("a known variant"));
                            }
                            let reference = 2 - known.iter().sum::<i64>();
                            (reference >= 0).then_some(reference)
                        };
                        let doses = known.and_then(|known| {
                            scored.iter().map(|line| dose(line, &known)).collect::<Option<Vec<i64>>>()
                        });
                        match doses {
                            Some(doses) => {
                                for (line, dose) in scored.iter().zip(doses) {
                                    sums[k * scores + score] += i128::from(line.weights[score].unwrap() * dose);
                                }
                            }
                            None => missing[k * scores + score] += 1,
                        }
                    }
                }
            }
        }
        (sums, counts, missing)
    }
}

/// `numerator / denominator` correctly rounded: 800 decimals and a sticky digit, parsed.
fn rounded_quotient(numerator: i128, denominator: u128) -> f64 {
    if numerator == 0 {
        return 0.0;
    }
    let magnitude = numerator.unsigned_abs();
    let mut remainder = magnitude % denominator;
    let mut text = format!(
        "{}{}.",
        if numerator < 0 { "-" } else { "" },
        magnitude / denominator
    );
    for _ in 0..800 {
        remainder *= 10;
        text.push(char::from(b'0' + (remainder / denominator) as u8));
        remainder %= denominator;
    }
    if remainder != 0 {
        text.push('1');
    }
    text.parse().expect("decimal text")
}

/// Scores filesets, with what they and the score files are asked for.
fn score_filesets(prefixes: &[PathBuf], files: &ScoreFiles, options: &Options) -> Result<Scored, String> {
    let mut source = BedCalls::open(prefixes).map_err(|error| error.to_string())?;
    score(&mut source, files, options).map_err(|error| error.to_string())
}

#[test]
fn every_dispatch_path_gives_the_correctly_rounded_exact_scores() -> TestResult {
    let dir = tempfile::tempdir()?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let plans = [
        (Dispatch::Decide, Split::Decide),
        (Dispatch::Dense, Split::Rows),
        (Dispatch::Sparse, Split::Rows),
        (Dispatch::Dense, Split::People),
        (Dispatch::Sparse, Split::People),
    ];
    for (seed, (people, scores)) in [(5usize, 1usize), (37, 3), (64, 17), (257, 70)].into_iter().enumerate() {
        let panel = Panel::random(&mut rng, people, scores);
        let scenario = dir.path().join(format!("scenario{seed}"));
        fs::create_dir_all(&scenario)?;
        let score_path = scenario.join("weights.tsv");
        panel.write_scores(&score_path)?;
        let keeps: Vec<Vec<usize>> = vec![
            (0..people).collect(),
            (0..people).filter(|p| p % 3 != 1).rev().collect(),
            (0..people).rev().step_by(7).take(5).collect(),
        ];
        for (keep_index, keep) in keeps.iter().enumerate() {
            let keep_file = scenario.join(format!("keep{keep_index}.txt"));
            fs::write(&keep_file, keep.iter().map(|p| format!("I{p}\n")).collect::<String>())?;
            let mut kept = keep.clone();
            kept.sort_unstable();
            let people: Vec<String> = kept.iter().map(|person| format!("I{person}")).collect();
            let (sums, variants, missing) = panel.oracle(&kept);
            let rounded = |cell: usize, divisor: u32| match divisor {
                0 => 0,
                divisor => rounded_quotient(sums[cell], 1_000_000 * u128::from(divisor)).to_bits(),
            };
            // Each cell's sum, average and missing count.
            let expected: Vec<(u64, u64, u32)> = (0..sums.len())
                .map(|cell| (rounded(cell, 1), rounded(cell, variants[cell % scores] - missing[cell]), missing[cell]))
                .collect();
            for split in [false, true] {
                let prefixes = panel.write_filesets(&scenario, split)?;
                for (dispatch, work) in plans {
                    let label = format!("{scores} scores, keep {keep_index} split {split} {dispatch:?} {work:?}");
                    let options = Options {
                        keep: (keep_index > 0).then_some(keep_file.as_path()),
                        dispatch,
                        split: work,
                        ..Options::default()
                    };
                    let scored = score_filesets(&prefixes, &ScoreFiles::new(std::slice::from_ref(&score_path)), &options)?;
                    assert_eq!(scored.people, people, "{label}");
                    for score in 0..scores {
                        let name = format!("S{score:02}");
                        let column = scored.columns.iter().position(|column| *column == name).expect("score column");
                        assert_eq!(scored.variants[column], variants[score], "{label}");
                        for person in 0..kept.len() {
                            let found = (
                                scored.sum(person, column).to_bits(),
                                scored.average(person, column).to_bits(),
                                scored.missing[person * scores + column],
                            );
                            assert_eq!(found, expected[person * scores + score], "{label} person {person} {name}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// What a native scenario writes for each person on each site.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    /// GT calls, phased and unphased, with missing calls.
    Gt,
    /// GT and DS; where DS is missing the call scores.
    GtDs,
    /// GP alone.
    Gp,
}

/// `digits × 10^-places` with exactly `places` fraction digits, trailing zeros kept.
fn decimal_text(digits: i64, places: u32) -> String {
    let power = 10i64.pow(places);
    if places == 0 {
        format!("{digits}")
    } else {
        format!("{}.{:0width$}", digits / power, digits % power, width = places as usize)
    }
}

/// A random decimal in `[0, whole]` with up to five places: its text and its value in millionths.
fn random_decimal(rng: &mut Rng, whole: i64) -> (String, i128) {
    let places = rng.below(6) as u32;
    let digits = rng.below((whole * 10i64.pow(places) + 1) as usize) as i64;
    (decimal_text(digits, places), i128::from(digits) * 10i128.pow(6 - places))
}

/// Biallelic sites written as VCF samples, with every person's dosage of each allele.
struct NativePanel {
    /// The sites as `.bim` rows, A1 the ALT allele and A2 the REF allele, and the score lines.
    panel: Panel,
    field: Field,
    /// Per site, each person's sample column.
    samples: Vec<Vec<String>>,
    /// Per site, each person's ALT and REF dosages in millionths, `None` where missing.
    doses: Vec<Vec<Option<(i128, i128)>>>,
}

impl NativePanel {
    fn random(rng: &mut Rng, people: usize, scores: usize, field: Field) -> Self {
        let (mut rows, mut lines, mut loci) = (Vec::new(), Vec::new(), Vec::new());
        let (mut samples, mut doses) = (Vec::new(), Vec::new());
        for chrom in 1..=2u8 {
            for j in 0..24u32 {
                let pos = 1000 + 10 * j;
                let (reference, alternate) = PAIRS[rng.below(PAIRS.len())];
                let (mut texts, mut site_doses, mut calls) = (Vec::new(), Vec::new(), Vec::new());
                for _ in 0..people {
                    let (gt, copies): (&str, Option<i128>) = match rng.below(6) {
                        0 => ("0/0", Some(0)),
                        1 => ("0|1", Some(1)),
                        2 => ("1|0", Some(1)),
                        3 => ("0/1", Some(1)),
                        4 => ("1/1", Some(2)),
                        _ => ("./.", None),
                    };
                    let call = copies.map(|alt| (alt * 1_000_000, (2 - alt) * 1_000_000));
                    let (text, dose) = match field {
                        Field::Gt => (gt.to_string(), call),
                        Field::GtDs => match rng.below(16) {
                            0..=3 => (format!("{gt}:."), call),
                            // Past two copies by its rounding, so it is two.
                            4 => (format!("{gt}:2.000001"), Some((2_000_000, 0))),
                            _ => {
                                let (ds, alt) = random_decimal(rng, 2);
                                (format!("{gt}:{ds}"), Some((alt, 2_000_000 - alt)))
                            }
                        },
                        Field::Gp => match rng.below(6) {
                            0 => (".".to_string(), None),
                            _ => {
                                // Two cuts of one into three probabilities, some without their trailing zeros.
                                let [(_, a), (_, b)] = std::array::from_fn(|_| random_decimal(rng, 1));
                                let parts = [a.min(b), (a - b).abs(), 1_000_000 - a.max(b)];
                                let texts = parts.map(|part| {
                                    let (mut digits, mut places) = (part as i64, 6);
                                    while places > 0 && digits % 10 == 0 && rng.below(4) != 0 {
                                        (digits, places) = (digits / 10, places - 1);
                                    }
                                    decimal_text(digits, places)
                                });
                                (texts.join(","), Some((parts[1] + 2 * parts[2], 2 * parts[0] + parts[1])))
                            }
                        },
                    };
                    calls.push(match copies {
                        Some(2) => 0b00,
                        Some(1) => 0b10,
                        Some(_) => 0b11,
                        None => 0b01,
                    });
                    texts.push(text);
                    site_doses.push(dose);
                }
                rows.push(Row {
                    chrom,
                    pos,
                    a1: alternate,
                    a2: reference,
                    calls,
                });
                loci.push((chrom, pos, Locus::Simple));
                samples.push(texts);
                doses.push(site_doses);
                for _ in 0..1 + usize::from(rng.below(4) == 0) {
                    let (effect, other) = if rng.below(2) == 0 {
                        (alternate, reference)
                    } else {
                        (reference, alternate)
                    };
                    let weights = (0..scores)
                        .map(|_| {
                            (rng.below(3) != 0).then(|| match rng.below(10) {
                                0 => 0,
                                1 => (rng.below(9) as i64 + 1) * 1_000_000,
                                _ => rng.below(4_000_001) as i64 - 2_000_000,
                            })
                        })
                        .collect();
                    lines.push(Line {
                        chrom,
                        pos,
                        effect,
                        other,
                        weights,
                    });
                }
            }
        }
        Self {
            panel: Panel {
                people,
                scores,
                rows,
                lines,
                loci,
            },
            field,
            samples,
            doses,
        }
    }

    /// Writes the sites as VCF text, and the same records as BCF through noodles.
    fn write_vcf_and_bcf(&self, dir: &Path) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
        use noodles_vcf::variant::io::Write as _;

        let format = match self.field {
            Field::Gt => "GT",
            Field::GtDs => "GT:DS",
            Field::Gp => "GP",
        };
        let mut text = String::from(
            "##fileformat=VCFv4.2\n##contig=<ID=1>\n##contig=<ID=2>\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n\
             ##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype probabilities\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for person in 0..self.panel.people {
            text.push_str(&format!("\tI{person}"));
        }
        text.push('\n');
        for (row, site) in self.panel.rows.iter().zip(&self.samples) {
            text.push_str(&format!("{}\t{}\t.\t{}\t{}\t.\tPASS\t.\t{format}", row.chrom, row.pos, row.a2, row.a1));
            for sample in site {
                text.push('\t');
                text.push_str(sample);
            }
            text.push('\n');
        }
        let (vcf, bcf) = (dir.join("cohort.vcf"), dir.join("cohort.bcf"));
        fs::write(&vcf, text)?;
        let mut reader = noodles_vcf::io::Reader::new(std::io::BufReader::new(fs::File::open(&vcf)?));
        let header = reader.read_header()?;
        let mut writer = noodles_bcf::io::Writer::new(fs::File::create(&bcf)?);
        writer.write_header(&header)?;
        let mut record = noodles_vcf::variant::RecordBuf::default();
        while reader.read_record_buf(&header, &mut record)? != 0 {
            writer.write_variant_record(&header, &record)?;
        }
        writer.try_finish()?;
        Ok((vcf, bcf))
    }

    /// Per person and score: the exact sum in units of 10^-12, the score's variant count and the
    /// person's missing count.
    fn oracle(&self) -> (Vec<i128>, Vec<u32>, Vec<u32>) {
        let (people, scores) = (self.panel.people, self.panel.scores);
        let (mut sums, mut missing) = (vec![0i128; people * scores], vec![0u32; people * scores]);
        let mut counts = vec![0u32; scores];
        for (site, row) in self.panel.rows.iter().enumerate() {
            let lines: Vec<&Line> =
                self.panel.lines.iter().filter(|l| l.chrom == row.chrom && l.pos == row.pos).collect();
            for score in 0..scores {
                let scored: Vec<&Line> = lines.iter().copied().filter(|l| l.weights[score].is_some()).collect();
                if scored.is_empty() {
                    continue;
                }
                counts[score] += 1;
                for person in 0..people {
                    let cell = person * scores + score;
                    let Some((alt, reference)) = self.doses[site][person] else {
                        missing[cell] += 1;
                        continue;
                    };
                    for line in &scored {
                        let dose = if line.effect == row.a1 { alt } else { reference };
                        sums[cell] += i128::from(line.weights[score].unwrap()) * dose;
                    }
                }
            }
        }
        (sums, counts, missing)
    }
}

/// Scores the VCF or BCF at `input`.
fn score_variants(input: &Path, files: &ScoreFiles, options: &Options) -> Result<Scored, String> {
    let mut source = VariantCalls::open(input).map_err(|error| error.to_string())?;
    score(&mut source, files, options).map_err(|error| error.to_string())
}

#[test]
fn vcf_and_bcf_give_the_correctly_rounded_exact_scores() -> TestResult {
    const SCALE: u128 = 1_000_000_000_000;
    let dir = tempfile::tempdir()?;
    let mut rng = Rng(0x2354_c0de_5eed_0001);
    for (seed, (people, scores)) in [(5usize, 1usize), (37, 3), (64, 17), (257, 70)].into_iter().enumerate() {
        for field in [Field::Gt, Field::GtDs, Field::Gp] {
            let native = NativePanel::random(&mut rng, people, scores, field);
            let scenario = dir.path().join(format!("native{seed}-{field:?}"));
            fs::create_dir_all(&scenario)?;
            let score_path = scenario.join("weights.tsv");
            native.panel.write_scores(&score_path)?;
            let (vcf, bcf) = native.write_vcf_and_bcf(&scenario)?;
            let (sums, counts, missing) = native.oracle();
            let files = ScoreFiles::new(std::slice::from_ref(&score_path));
            let results = [
                ("vcf", score_variants(&vcf, &files, &Options::default())?),
                ("bcf", score_variants(&bcf, &files, &Options::default())?),
            ];
            for (format, result) in &results {
                let label = format!("people {people} scores {scores} {field:?} {format}");
                assert_eq!(result.people.len(), people, "{label}");
                for score in 0..scores {
                    let name = format!("S{score:02}");
                    let column = result.columns.iter().position(|column| *column == name).ok_or("no column")?;
                    let count = result.variants[column];
                    assert_eq!(count, counts[score], "{label}");
                    for person in 0..people {
                        let want = person * scores + score;
                        assert_eq!(result.missing[person * scores + column], missing[want], "{label} person {person}");
                        assert_eq!(
                            result.sum(person, column).to_bits(),
                            rounded_quotient(sums[want], SCALE).to_bits(),
                            "sum: {label} person {person} score {score}"
                        );
                        let used = count - missing[want];
                        let want_average = if used == 0 {
                            0.0
                        } else {
                            rounded_quotient(sums[want], SCALE * u128::from(used))
                        };
                        assert_eq!(
                            result.average(person, column).to_bits(),
                            want_average.to_bits(),
                            "average: {label} person {person} score {score}"
                        );
                    }
                }
            }
            if field != Field::Gt {
                continue;
            }
            // The same calls as a PLINK fileset give the same numbers.
            let prefixes = native.panel.write_filesets(&scenario, false)?;
            let scored = score_filesets(&prefixes, &files, &Options::default())?;
            let from_vcf = &results[0].1;
            let label = format!("people {people} scores {scores} plink");
            assert_eq!((&scored.columns, &scored.variants), (&from_vcf.columns, &from_vcf.variants), "{label}");
            assert_eq!(scored.missing, from_vcf.missing, "{label}");
            for person in 0..people {
                for column in 0..scores {
                    let cell = |scored: &Scored| (scored.sum(person, column).to_bits(), scored.average(person, column).to_bits());
                    assert_eq!(cell(&scored), cell(from_vcf), "{label} person {person} column {column}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn lanes_flush_exactly_at_their_bound() -> TestResult {
    // A weight of 2^52 on two copies bounds a term at 2^53, so a score's lanes take
    // k = floor((2^63 - 1) / 2^53) = 1023 alleles between flushes. The person with two copies
    // everywhere fills a lane to k × 2^53 = 2^63 - 2^53, where one more term would leave i64.
    const WEIGHT: i128 = 1 << 52;
    let dir = tempfile::tempdir()?;
    for ds in [false, true] {
        for names in [&["RISES"][..], &["RISES", "SINKS"][..]] {
            for sites in [1023usize, 1024, 2046, 2047] {
                let scenario = dir.path().join(format!("lanes-{ds}-{}-{sites}", names.len()));
                fs::create_dir_all(&scenario)?;
                let mut vcf = String::from(
                    "##fileformat=VCFv4.2\n##contig=<ID=1>\n\
                     ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                     ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n\
                     #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tI0\tI1\tI2\n",
                );
                let mut weights = format!("variant_id\teffect_allele\tother_allele\t{}\n", names.join("\t"));
                let (mut sums, mut missing) = ([0i128; 3], [0u32; 3]);
                for site in 0..sites {
                    let pos = 1000 + 10 * site;
                    let calls = [Some(2i128), (site % 3 != 2).then_some(1), Some(0)];
                    vcf.push_str(&format!("1\t{pos}\t.\tA\tG\t.\tPASS\t.\t{}", if ds { "GT:DS" } else { "GT" }));
                    for copies in calls {
                        vcf.push('\t');
                        vcf.push_str(match copies {
                            Some(2) => "1/1",
                            Some(1) => "0/1",
                            Some(_) => "0/0",
                            None => "./.",
                        });
                        if ds {
                            vcf.push_str(&copies.map_or(":.".to_string(), |copies| format!(":{copies}")));
                        }
                    }
                    vcf.push('\n');
                    weights.push_str(&format!("1:{pos}\tG\tA\t{WEIGHT}"));
                    if names.len() == 2 {
                        weights.push_str(&format!("\t-{WEIGHT}"));
                    }
                    weights.push('\n');
                    for (person, copies) in calls.into_iter().enumerate() {
                        match copies {
                            Some(copies) => sums[person] += WEIGHT * copies,
                            None => missing[person] += 1,
                        }
                    }
                }
                let (vcf_path, score_path) = (scenario.join("cohort.vcf"), scenario.join("weights.tsv"));
                fs::write(&vcf_path, vcf)?;
                fs::write(&score_path, weights)?;
                let files = ScoreFiles::new(std::slice::from_ref(&score_path));
                let result = score_variants(&vcf_path, &files, &Options::default())?;
                assert_eq!(result.columns, names);
                for person in 0..3 {
                    for (score, name) in names.iter().enumerate() {
                        let label = format!("ds {ds} scores {} sites {sites} person {person} {name}", names.len());
                        let sum = if score == 0 { sums[person] } else { -sums[person] };
                        let count = result.variants[score];
                        assert_eq!(count, sites as u32, "{label}");
                        assert_eq!(result.missing[person * names.len() + score], missing[person], "{label}");
                        assert_eq!(result.sum(person, score).to_bits(), rounded_quotient(sum, 1).to_bits(), "{label}");
                        let used = count - missing[person];
                        assert_eq!(
                            result.average(person, score).to_bits(),
                            rounded_quotient(sum, u128::from(used)).to_bits(),
                            "{label}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// The person rows of an `.sscore`, split on tabs.
fn sscore_rows(path: &Path) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split('\t').map(str::to_string).collect())
        .collect())
}

#[test]
fn a_banded_score_of_one_band_prints_its_exact_scores() -> TestResult {
    // Score B's weights, 3e37 and 5e37, have doubled magnitudes that sum past 2^126 at no decimal
    // places, so B is banded; one band at -37 places holds both. Score N is an ordinary score.
    let dir = tempfile::tempdir()?;
    // Per variant, each person's PLINK code: 00 two A1, 01 missing, 10 one of each, 11 two A2.
    let calls: [[u8; 4]; 2] = [[0, 2, 3, 1], [3, 2, 1, 0]];
    let fam: String = (0..4).map(|person| format!("F I{person} 0 0 0 -9\n")).collect();
    fs::write(dir.path().join("cohort.fam"), fam)?;
    fs::write(dir.path().join("cohort.bim"), "1 v0 0 100 A G\n1 v1 0 200 C T\n")?;
    let mut bed = vec![0x6c, 0x1b, 0x01];
    for row in &calls {
        bed.push(row.iter().enumerate().fold(0u8, |byte, (i, &call)| byte | (call << (2 * i))));
    }
    fs::write(dir.path().join("cohort.bed"), bed)?;
    let score = dir.path().join("weights.tsv");
    fs::write(
        &score,
        "variant_id\teffect_allele\tother_allele\tB\tN\n1:100\tG\tA\t3e37\t0.5\n1:200\tT\tC\t5e37\t-0.25\n",
    )?;
    // The effect allele is A2 on both variants. B's weights in units of 10^37, N's in hundredths.
    let weights = [(3i128, 50i128), (5, -25)];
    let dose = |call: u8| [Some(0i128), None, Some(1), Some(2)][usize::from(call)];
    for (components, out) in [(true, "sums"), (false, "averages")] {
        let mut command = command("score");
        command
            .current_dir(dir.path())
            .env("GNOMON_CACHE_DIR", dir.path().join("cache"))
            .arg("--out")
            .arg(dir.path().join(out));
        if components {
            command.arg("--emit-components");
        }
        let output = command.arg(&score).arg(dir.path().join("cohort")).output()?;
        assert_success(&output);
        let rows = sscore_rows(&dir.path().join(format!("{out}.sscore")))?;
        assert_eq!(rows.len(), 4, "{out}");
        for (person, row) in rows.iter().enumerate() {
            assert_eq!(row[0], format!("I{person}"));
            let (mut b, mut n, mut used) = (0i128, 0i128, 0u32);
            for (variant, &(b_weight, n_weight)) in weights.iter().enumerate() {
                if let Some(copies) = dose(calls[variant][person]) {
                    b += b_weight * copies;
                    n += n_weight * copies;
                    used += 1;
                }
            }
            let (b_value, n_value): (f64, f64) = (row[1].parse()?, row[3].parse()?);
            let (b_want, n_want) = if components {
                (format!("{b}e37").parse::<f64>()?, format!("{n}e-2").parse::<f64>()?)
            } else {
                (
                    rounded_quotient(b * 10i128.pow(37), u128::from(used)),
                    rounded_quotient(n, 100 * u128::from(used)),
                )
            };
            assert_eq!(b_value.to_bits(), b_want.to_bits(), "{out}: B, person {person}: {} for {b_want:e}", row[1]);
            assert_eq!(n_value.to_bits(), n_want.to_bits(), "{out}: N, person {person}: {} for {n_want:e}", row[3]);
        }
    }
    Ok(())
}

#[test]
fn a_repeated_variant_scores_the_dose_its_records_agree_on_from_vcf_and_plink() -> TestResult {
    // Two records of 1:100 A/G, then 1:200 C/T. Per record, each person's PLINK code: 00 two A1,
    // 01 missing, 10 one of each, 11 two A2. The records are two measurements of one variant: a
    // person's dose is the one their called copies agree on, and I3's disagree, so I3 has none.
    let dir = tempfile::tempdir()?;
    let calls: [[u8; 4]; 3] = [[2, 1, 0, 2], [2, 3, 0, 3], [3, 3, 2, 3]];
    let fam: String = (0..4)
        .map(|person| format!("F I{person} 0 0 0 -9\n"))
        .collect();
    fs::write(dir.path().join("cohort.fam"), fam)?;
    fs::write(
        dir.path().join("cohort.bim"),
        "1 a 0 100 A G\n1 b 0 100 A G\n1 c 0 200 C T\n",
    )?;
    let mut bed = vec![0x6c, 0x1b, 0x01];
    for row in &calls {
        bed.push(
            row.iter()
                .enumerate()
                .fold(0u8, |byte, (i, &call)| byte | (call << (2 * i))),
        );
    }
    fs::write(dir.path().join("cohort.bed"), bed)?;
    let gt = |call: u8| ["0/0", "./.", "0/1", "1/1"][usize::from(call)];
    let mut vcf = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=1>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tI0\tI1\tI2\tI3\n",
    );
    let sites = [
        ("a", 100, "A", "G"),
        ("b", 100, "A", "G"),
        ("c", 200, "C", "T"),
    ];
    for (row, (id, pos, reference, alternate)) in calls.iter().zip(sites) {
        let samples: Vec<&str> = row.iter().map(|&call| gt(call)).collect();
        let samples = samples.join("\t");
        vcf.push_str(&format!(
            "1\t{pos}\t{id}\t{reference}\t{alternate}\t.\tPASS\t.\tGT\t{samples}\n"
        ));
    }
    fs::write(dir.path().join("cohort.vcf"), vcf)?;
    let score = dir.path().join("weights.tsv");
    fs::write(
        &score,
        "variant_id\teffect_allele\tother_allele\tS\n1:100\tG\tA\t0.5\n1:200\tT\tC\t1\n",
    )?;
    let score_input = |input: &str| {
        command("score")
            .current_dir(dir.path())
            .env("GNOMON_CACHE_DIR", dir.path().join("cache"))
            .arg("--out")
            .arg(dir.path().join(input.replace('.', "_")))
            .arg("--emit-components")
            .arg(&score)
            .arg(dir.path().join(input))
            .output()
    };
    let mut answers = Vec::new();
    for input in ["cohort", "cohort.vcf"] {
        let output = score_input(input)?;
        assert_success(&output);
        let rows = sscore_rows(&dir.path().join(format!("{}.sscore", input.replace('.', "_"))))?;
        // 1:100 once per person: one of each, the one called copy's two G, no G, none; then
        // 1:200's T.
        for (row, (sum, missing)) in rows.iter().zip([(0.5 + 2.0, 0), (1.0 + 2.0, 0), (1.0, 0), (2.0, 1)]) {
            assert_eq!(row[1].parse::<f64>()?, sum, "{input}: {row:?}");
            assert_eq!(row[2].parse::<u32>()?, missing, "{input}: {row:?}");
        }
        assert_eq!(rows.len(), 4);
        answers.push(rows);
    }
    assert_eq!(answers[0], answers[1]);
    Ok(())
}

/// The unmatched report of one cohort and one score file is the same file from a `.bed` fileset
/// and a VCF, through the command line and through each path's library entry with a region (#2383).
#[test]
fn the_unmatched_report_is_the_same_file_from_plink_and_vcf() -> TestResult {
    // 1:100 holds A/G and A/T, split as a .bim writes them; 1:200 holds C/T; 1:300 nothing.
    let dir = tempfile::tempdir()?;
    let calls: [[u8; 4]; 3] = [[2, 0, 3, 2], [0, 2, 0, 0], [3, 2, 0, 2]];
    let fam: String = (0..4)
        .map(|person| format!("F I{person} 0 0 0 -9\n"))
        .collect();
    fs::write(dir.path().join("cohort.fam"), fam)?;
    fs::write(
        dir.path().join("cohort.bim"),
        "1 a 0 100 G A\n1 b 0 100 T A\n1 c 0 200 T C\n",
    )?;
    let mut bed = vec![0x6c, 0x1b, 0x01];
    for row in &calls {
        bed.push(
            row.iter()
                .enumerate()
                .fold(0u8, |byte, (i, &call)| byte | (call << (2 * i))),
        );
    }
    fs::write(dir.path().join("cohort.bed"), bed)?;
    // PLINK code 00 is two A1 (the ALT here), 10 one of each, 11 two A2.
    let gt = |call: u8| ["1/1", "./.", "0/1", "0/0"][usize::from(call)];
    let mut vcf = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=1>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tI0\tI1\tI2\tI3\n",
    );
    for (row, (id, pos, reference, alternate)) in calls
        .iter()
        .zip([("a", 100, "A", "G"), ("b", 100, "A", "T"), ("c", 200, "C", "T")])
    {
        let samples: Vec<&str> = row.iter().map(|&call| gt(call)).collect();
        let samples = samples.join("\t");
        vcf.push_str(&format!(
            "1\t{pos}\t{id}\t{reference}\t{alternate}\t.\tPASS\t.\tGT\t{samples}\n"
        ));
    }
    fs::write(dir.path().join("cohort.vcf"), vcf)?;
    // Scored: 1:100 G/A, the site's REF A and 1:200 T/C. Not: C at 1:100 and AC at 1:200, which
    // no variant carries, and 1:300, where none sits.
    let score = dir.path().join("weights.tsv");
    fs::write(
        &score,
        "variant_id\teffect_allele\tother_allele\tS1\tS2\n\
         1:100\tG\tA\t0.5\t1\n1:100\tC\tA\t1\t\n1:100\tA\t.\t2\t\n\
         1:200\tT\tC\t\t1\n1:200\tAC\t.\t1\t1\n1:200\tT\tN\t3\t\n1:200\tT\tC\t\t4\n1:300\tA\tG\t1\t2\n",
    )?;
    let header = "#score\tvariant_id\teffect_allele\tother_allele\treason\talleles_seen\n";
    // At 1:100, A beside no single other allele names the site's REF through its first variant,
    // G, as the G/A row names G: S1 counts that variant once, by the row first in allele text.
    // S2's two T/C rows at 1:200 are one variant too, and T/N pairs with nothing.
    let unscored = "S1\t1:100\tC\tA\tno_allele_pair\tA/G,A/T\n\
                    S1\t1:100\tG\tA\tsame_variant\tA/G,A/T\n\
                    S1\t1:200\tAC\t.\tno_allele_pair\tC/T\n\
                    S1\t1:200\tT\tN\tno_other_allele\t.\n\
                    S1\t1:300\tA\tG\tno_variant_at_position\t.\n\
                    S2\t1:200\tAC\t.\tno_allele_pair\tC/T\n\
                    S2\t1:200\tT\tC\tsame_variant\tC/T\n";
    for input in ["cohort", "cohort.vcf"] {
        let report = dir.path().join(format!("{}.unmatched.tsv", input.replace('.', "_")));
        let output = command("score")
            .current_dir(dir.path())
            .env("GNOMON_CACHE_DIR", dir.path().join("cache"))
            .arg("--out")
            .arg(dir.path().join(input.replace('.', "_")))
            .arg("--emit-components")
            .arg("--unmatched-report")
            .arg(&report)
            .arg(&score)
            .arg(dir.path().join(input))
            .output()?;
        assert_success(&output);
        let lines = fs::read_to_string(&report)?;
        assert_eq!(
            lines,
            format!("{header}{unscored}S2\t1:300\tA\tG\tno_variant_at_position\t.\n"),
            "{input}"
        );
        // Every weight a score's rows hold is one of its variants, which --emit-components counts, or
        // one line of the report.
        let sscore = fs::read_to_string(dir.path().join(format!("{}.sscore", input.replace('.', "_"))))?;
        for (column, name) in [(3, "S1"), (4, "S2")] {
            let rows = fs::read_to_string(&score)?
                .lines()
                .skip(1)
                .filter(|row| row.split('\t').nth(column).is_some_and(|weight| !weight.is_empty()))
                .count();
            let counted: usize = sscore
                .lines()
                .find_map(|row| row.strip_prefix(&format!("#SCORE_VARIANT_COUNT\t{name}\t")))
                .ok_or("no variant count")?
                .parse()?;
            let reported = lines.lines().filter(|line| line.starts_with(&format!("{name}\t"))).count();
            assert_eq!(rows, counted + reported, "{input} {name}: {rows} rows, {counted} variants, {reported} lines");
        }
        // Rows naming one variant all match it. S1's six rows weigh 8.5, and G/A and A/. match with
        // 2.5; S2's five weigh 9, and three match with 6. A run without the report counts alike.
        let output = command("score")
            .current_dir(dir.path())
            .env("GNOMON_CACHE_DIR", dir.path().join("cache"))
            .arg("--out")
            .arg(dir.path().join("plain").join(input.replace('.', "_")))
            .arg(&score)
            .arg(dir.path().join(input))
            .output()?;
        assert_success(&output);
        for out in [dir.path().to_path_buf(), dir.path().join("plain")] {
            assert_eq!(
                fs::read_to_string(out.join(format!("{}.matched.tsv", input.replace('.', "_"))))?,
                "#score\trows_matched\trows_unmatched\tunmatched_weight_share\trows_turned\trows_same_variant\t\
                 rows_no_variant_at_position\trows_in_reference_block\trows_no_allele_pair\trows_several_alleles\t\
                 rows_strand_unknown\trows_no_other_allele\trows_unplaced\trows_joint\tweight_lost_by_adapt\n\
                 S1\t2\t4\t0.705882\t0\t1\t1\t0\t2\t0\t0\t1\t0\t0\tNA\n\
                 S2\t3\t2\t0.333333\t0\t1\t1\t0\t1\t0\t0\t0\t0\t0\tNA\n",
                "{input}, {}",
                out.display()
            );
        }
    }

    // With S2 restricted to 1:100-250, its 1:300 row is outside the region instead.
    let regions = std::collections::HashMap::from([(
        "S2".to_string(),
        gnomon::types::GenomicRegion {
            chromosome: 1,
            start: 100,
            end: 250,
        },
    )]);
    let expected = format!("{header}{unscored}S2\t1:300\tA\tG\toutside_region\t.\n");
    let score_files = ScoreFiles { regions: Some(&regions), ..ScoreFiles::new(std::slice::from_ref(&score)) };
    let plink_report = dir.path().join("plink_region.tsv");
    let options = Options { unmatched_report: Some(&plink_report), ..Options::default() };
    score_filesets(&[dir.path().join("cohort")], &score_files, &options)?;
    assert_eq!(fs::read_to_string(&plink_report)?, expected, "PLINK");
    let vcf_report = dir.path().join("vcf_region.tsv");
    let options = Options { unmatched_report: Some(&vcf_report), ..Options::default() };
    score_variants(&dir.path().join("cohort.vcf"), &score_files, &options)?;
    assert_eq!(fs::read_to_string(&vcf_report)?, expected, "VCF");
    Ok(())
}

#[test]
fn a_score_file_on_another_build_than_the_genotypes_is_refused() -> TestResult {
    let dir = tempfile::tempdir()?;
    let score = dir.path().join("score.txt");
    fs::write(
        &score,
        "#pgs_id=S\n#HmPOS_build=GRCh38\nhm_chr\thm_pos\teffect_allele\tother_allele\teffect_weight\n1\t100\tG\tA\t0.5\n",
    )?;
    // Chromosome 1 of GRCh38 ends before 249,000,000.
    let cohort = dir.path().join("cohort");
    fs::write(cohort.with_extension("bim"), "1 a 0 100 G A\n1 b 0 249000000 G A\n")?;
    fs::write(cohort.with_extension("fam"), "P P 0 0 0 -9\n")?;
    fs::write(cohort.with_extension("bed"), [0x6c, 0x1b, 0x01, 0b10, 0b10])?;
    let vcf = dir.path().join("cohort.vcf");
    fs::write(
        &vcf,
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=249250621>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP\n\
         chr1\t100\ta\tA\tG\t.\t.\t.\tGT\t0/1\n",
    )?;
    let scores = |build: Option<_>| ScoreFiles {
        genome_build: build.map(|build| (build, "--build")),
        ..ScoreFiles::new(std::slice::from_ref(&score))
    };
    let plink = |build| -> Result<Vec<u32>, String> {
        let cohort = std::slice::from_ref(&cohort);
        score_filesets(cohort, &scores(build), &Options::default()).map(|scored| scored.variants)
    };
    let variants = |build| -> Result<Vec<u32>, String> {
        score_variants(&vcf, &scores(build), &Options::default()).map(|scored| scored.variants)
    };
    use gnomon::assembly::GenomeBuild::{Grch37, Grch38};
    for (build, why) in [(None, "1:249000000"), (Some(Grch37), "(--build)")] {
        let error = plink(build).unwrap_err();
        assert!(error.contains("is on GRCh38, but") && error.contains(why), "{error}");
    }
    for (build, why) in [(None, "contig lengths"), (Some(Grch37), "(--build)")] {
        let error = variants(build).unwrap_err();
        assert!(error.contains("is on GRCh38, but") && error.contains(why), "{error}");
    }
    // What the user states stands over the header, and has to agree with the positions.
    assert_eq!(variants(Some(Grch38))?, vec![1]);
    let error = plink(Some(Grch38)).unwrap_err();
    assert!(error.contains("on GRCh38 (--build), but 1:249000000 is past the end"), "{error}");
    assert!(error.contains("pass --build GRCh37"), "{error}");
    // No build has this position, so stating one is no way out.
    fs::write(cohort.with_extension("bim"), "1 a 0 100 G A\n1 b 0 250000000 G A\n")?;
    for build in [None, Some(Grch37), Some(Grch38)] {
        let Err(error) = plink(build) else { panic!("scored on {build:?}") };
        assert_eq!(error.contains("take that variant out"), build != Some(Grch37), "{error}");
        assert!(!error.contains("pass --build"), "{error}");
    }

    // Both builds have these positions, and one shared SNP is no evidence. So nothing tells the build of
    // either file, and it has to be stated.
    fs::write(cohort.with_extension("bim"), "1 a 0 100 G A\n1 b 0 200 G A\n")?;
    fs::write(&vcf, fs::read_to_string(&vcf)?.replace(",length=249250621", ""))?;
    for error in [plink(None).unwrap_err(), variants(None).unwrap_err()] {
        assert!(error.contains("Nothing shows which genome build") && error.contains("--build 38"), "{error}");
    }
    assert_eq!((plink(Some(Grch38))?, variants(Some(Grch38))?), (vec![1], vec![1]));
    Ok(())
}

/// Thirty SNPs at the same positions. With the alleles of the score they are on its build. When five
/// have them, as happens by chance, they are on another one, whatever the user states.
#[test]
fn the_alleles_at_shared_positions_tell_the_build() -> TestResult {
    use gnomon::assembly::GenomeBuild::Grch38;
    let dir = tempfile::tempdir()?;
    let score = dir.path().join("score.txt");
    let rows: String = (1..=30).map(|snp| format!("1\t{}\tG\tA\t0.5\n", 100 * snp)).collect();
    fs::write(
        &score,
        format!("#pgs_id=S\n#HmPOS_build=GRCh38\nhm_chr\thm_pos\teffect_allele\tother_allele\teffect_weight\n{rows}"),
    )?;
    let run = |same: usize, others: &str, build: Option<_>| -> Result<Vec<u32>, String> {
        let alleles = |snp: usize| if snp <= same { "G A" } else { others };
        let cohort = dir.path().join("cohort");
        let bim: String = (1..=30).map(|snp| format!("1 v{snp} 0 {} {}\n", 100 * snp, alleles(snp))).collect();
        fs::write(cohort.with_extension("bim"), bim).unwrap();
        fs::write(cohort.with_extension("fam"), "P P 0 0 0 -9\n").unwrap();
        fs::write(cohort.with_extension("bed"), [&[0x6c, 0x1b, 0x01][..], &[0b10; 30]].concat()).unwrap();
        let scores = ScoreFiles {
            genome_build: build.map(|build| (build, "--build")),
            ..ScoreFiles::new(std::slice::from_ref(&score))
        };
        score_filesets(&[cohort], &scores, &Options::default()).map(|scored| scored.variants)
    };
    assert_eq!((run(30, "", None)?, run(30, "", Some(Grch38))?), (vec![30], vec![30]));
    for build in [None, Some(Grch38)] {
        let error = run(5, "G T", build).unwrap_err();
        assert!(error.contains("on different genome builds: at 30 positions where both have a SNP, 5 have"), "{error}");
    }
    // The other strand says nothing of the build, and its rows match.
    assert!(run(0, "C T", None).unwrap_err().contains("Nothing shows which genome build"));
    assert_eq!(run(0, "C T", Some(Grch38))?, vec![30]);
    Ok(())
}
