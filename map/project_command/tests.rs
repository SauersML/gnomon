use super::*;
use crate::map::fit_command::{FitRequest, run_fit};
use crate::map::model_calls::TELLING_SNPS;
use crate::map::output::save_hwe_model_at;
use crate::map::project::BLOCK;
use crate::map::projection_model::testing::{cohort, fitted, key, snps, uniform};
use crate::map::variant_filter::VariantKey;
use std::fs;
use std::path::Path;
use tempfile::{TempDir, tempdir};

const VARIANTS: usize = 700;
const K: usize = 3;

struct Fixture {
    dir: TempDir,
    keys: Vec<VariantKey>,
    model: PathBuf,
}

/// What `gnomon project` wrote.
struct Written {
    scores: Vec<f64>,
    quality: Vec<Vec<String>>,
}

impl Fixture {
    fn new(keys: Vec<VariantKey>) -> Self {
        let dir = tempdir().unwrap();
        let model = dir.path().join("model.json");
        let fit = fitted(&cohort(40, keys.len(), 1), keys.clone(), K);
        save_hwe_model_at(&model, &fit).unwrap();
        Self { dir, keys, model }
    }

    fn request(&self, genotypes: &Path) -> ProjectRequest {
        ProjectRequest {
            genotype_path: genotypes.to_path_buf(),
            model: Some(self.model.to_string_lossy().into_owned()),
            ..ProjectRequest::default()
        }
    }

    fn project(&self, genotypes: &Path) -> Result<Written, MapDriverError> {
        read(run_project(&self.request(genotypes))?)
    }

    /// Writes a VCF of the records that `text` gives for a variant, its REF and ALT,
    /// and its calls.
    fn vcf(
        &self,
        name: &str,
        calls: &[f64],
        text: impl Fn(usize, &str, &str, &[f64]) -> Option<String>,
    ) -> PathBuf {
        let people = calls.len() / self.keys.len();
        let mut vcf = String::from(
            "##fileformat=VCFv4.2\n##contig=<ID=1>\n##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for person in 0..people {
            vcf.push_str(&format!("\tP{person}"));
        }
        vcf.push('\n');
        for (at, (key, calls)) in self.keys.iter().zip(calls.chunks_exact(people)).enumerate() {
            let (reference, alternate) = key.alleles.as_ref().unwrap();
            if let Some(fields) = text(at, reference, alternate, calls) {
                vcf.push_str(&format!(
                    "{}\t{}\t.\t{fields}\n",
                    key.chromosome, key.position
                ));
            }
        }
        let path = self.dir.path().join(name);
        fs::write(&path, vcf).unwrap();
        path
    }

    /// `NAME.pgen` beside the `NAME.bed` that it is a copy of, with a FILTER for each row.
    fn pgen(&self, name: &str, calls: &[f64], rows: &[VariantKey], filter: impl Fn(usize) -> &'static str) -> PathBuf {
        // The first allele of a .bed that is read as a .pgen is the ALT.
        let turned: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
        let bed = self.bed(&format!("{name}.bed"), &turned, rows);
        let pgen = bed.with_extension("pgen");
        fs::copy(&bed, &pgen).unwrap();
        let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\tFILTER\n");
        for (at, key) in rows.iter().enumerate() {
            let (reference, alternate) = key.alleles.as_ref().unwrap();
            pvar.push_str(&format!("{}\t{}\t.\t{reference}\t{alternate}\t{}\n", key.chromosome, key.position, filter(at)));
        }
        fs::write(pgen.with_extension("pvar"), pvar).unwrap();
        let people = calls.len() / rows.len();
        let psam: String = (0..people).map(|person| format!("P{person}\t0\n")).collect();
        fs::write(pgen.with_extension("psam"), format!("#IID\tSEX\n{psam}")).unwrap();
        pgen
    }

    fn bed(&self, name: &str, calls: &[f64], rows: &[VariantKey]) -> PathBuf {
        let people = calls.len() / rows.len();
        let path = self.dir.path().join(name);
        let mut bed = vec![0x6c, 0x1b, 0x01];
        let mut bim = String::new();
        for (row, calls) in rows.iter().zip(calls.chunks_exact(people)) {
            let (first, second) = row.alleles.as_ref().unwrap();
            bim.push_str(&format!(
                "{}\tv\t0\t{}\t{first}\t{second}\n",
                row.chromosome, row.position
            ));
            for calls in calls.chunks(4) {
                let codes = calls.iter().map(|&call| {
                    if call.is_nan() {
                        1
                    } else {
                        [0u8, 2, 3][call as usize]
                    }
                });
                bed.push(codes.rev().fold(0, |byte, code| byte << 2 | code));
            }
        }
        let fam: String = (0..people)
            .map(|person| format!("F P{person} 0 0 0 -9\n"))
            .collect();
        fs::write(path.with_extension("bim"), bim).unwrap();
        fs::write(path.with_extension("fam"), fam).unwrap();
        fs::write(&path, bed).unwrap();
        path
    }
}

fn read(outputs: ProjectionOutputPaths) -> Result<Written, MapDriverError> {
    let bytes = fs::read(&outputs.scores)?;
    let quality: Vec<Vec<String>> = fs::read_to_string(&outputs.quality)?
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_string).collect())
        .collect();
    let scores = bytes[32..32 + 8 * K * quality.len()]
        .chunks_exact(8)
        .map(|value| f64::from_le_bytes(value.try_into().unwrap()))
        .collect();
    Ok(Written { scores, quality })
}

fn genotype(call: f64) -> &'static str {
    if call.is_nan() {
        "./."
    } else {
        ["0/0", "0/1", "1/1"][call as usize]
    }
}

fn diploid(_: usize, reference: &str, alternate: &str, calls: &[f64]) -> Option<String> {
    let calls: String = calls
        .iter()
        .map(|&call| format!("\t{}", genotype(call)))
        .collect();
    Some(format!("{reference}\t{alternate}\t.\t.\t.\tGT{calls}"))
}

fn assert_close(found: &[f64], expected: &[f64]) {
    assert_eq!(found.len(), expected.len());
    for (found, expected) in found.iter().zip(expected) {
        assert!(
            (found - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
            "{found} for {expected}"
        );
    }
}

fn with_gaps(mut calls: Vec<f64>, share: f64) -> Vec<f64> {
    let mut draw = uniform(3);
    for call in &mut calls {
        if draw() < share {
            *call = f64::NAN;
        }
    }
    calls
}

/// The rows of a VCF come padded to whole words, and those of a .bed and a .pgen to whole bytes.
/// All give the same coordinates, whether or not the people fill them.
#[test]
fn the_formats_agree_for_any_number_of_people() {
    let fixture = Fixture::new(snps(VARIANTS));
    for people in [1, 5, 32, 130] {
        let calls = with_gaps(cohort(people, VARIANTS, 2), 0.1);
        let vcf = fixture.vcf("a.vcf", &calls, diploid);
        let vcf = fixture.project(&vcf).unwrap();
        let bed = fixture.bed("a.bed", &calls, &fixture.keys);
        let bed = fixture.project(&bed).unwrap();
        assert_eq!(vcf.scores, bed.scores, "{people} people");
        assert_eq!(vcf.quality, bed.quality, "{people} people");
        let pgen = fixture.pgen("b", &calls, &fixture.keys, |_| "PASS");
        let pgen = fixture.project(&pgen).unwrap();
        assert_eq!(vcf.scores, pgen.scores, "{people} people");
    }
}

/// A VCF, the .bed with its alleles in either order, the .bed of the other strand, the
/// .bed with its rows in any order, and the .pgen hold the same calls and give the same
/// coordinates.
#[test]
fn formats_orders_and_strands_agree() {
    let mut keys = snps(VARIANTS);
    keys.extend([
        key("2", 100, "A", "T"),
        key("2", 200, "C", "G"),
        key("X", 5, "T", "TA"),
    ]);
    let fixture = Fixture::new(keys.clone());
    let calls = with_gaps(cohort(7, keys.len(), 2), 0.1);
    let vcf = fixture
        .project(&fixture.vcf("a.vcf", &calls, diploid))
        .unwrap();
    let bed = fixture
        .project(&fixture.bed("a.bed", &calls, &keys))
        .unwrap();
    assert_eq!(vcf.scores, bed.scores);
    assert_eq!(vcf.quality, bed.quality);
    assert_eq!(bed.quality[3][0], "P3");

    let pgen = fixture.pgen("d", &calls, &keys, |_| "PASS");
    assert_eq!(vcf.scores, fixture.project(&pgen).unwrap().scores);

    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|at| at * 389 % 1009);
    let rows: Vec<VariantKey> = order.iter().map(|&at| keys[at].clone()).collect();
    let moved: Vec<f64> = order.iter().flat_map(|&at| &calls[7 * at..][..7]).copied().collect();
    let bed = fixture.project(&fixture.bed("e.bed", &moved, &rows)).unwrap();
    assert_eq!(vcf.scores, bed.scores);

    let turned: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
    let swapped: Vec<VariantKey> = keys
        .iter()
        .map(|row| {
            let (first, second) = row.alleles.clone().unwrap();
            key(&row.chromosome, row.position, &second, &first)
        })
        .collect();
    let bed = fixture
        .project(&fixture.bed("b.bed", &turned, &swapped))
        .unwrap();
    assert_eq!(vcf.scores, bed.scores);

    let flip = |allele: &str| -> String {
        allele
            .chars()
            .map(|base| match base {
                'A' => 'T',
                'C' => 'G',
                'G' => 'C',
                _ => 'A',
            })
            .collect()
    };
    let flipped: Vec<VariantKey> = keys
        .iter()
        .map(|row| {
            let (first, second) = row.alleles.clone().unwrap();
            if first.len() + second.len() > 2 {
                return row.clone();
            }
            key(&row.chromosome, row.position, &flip(&first), &flip(&second))
        })
        .collect();
    let bed = fixture
        .project(&fixture.bed("c.bed", &calls, &flipped))
        .unwrap();
    assert_eq!(vcf.scores, bed.scores);
}

/// A male's X calls have one allele in a VCF. They count twice, as in a .bed and
/// in the data that the published models were fitted on.
#[test]
fn a_haploid_call_counts_like_the_homozygous_one() {
    let keys: Vec<VariantKey> = snps(VARIANTS)
        .iter()
        .map(|snp| key("X", snp.position, "A", "G"))
        .collect();
    let fixture = Fixture::new(keys);
    let calls: Vec<f64> = cohort(2, VARIANTS, 2)
        .iter()
        .map(|&call| if call == 1.0 { 2.0 } else { call })
        .collect();
    let diploid = fixture
        .project(&fixture.vcf("diploid.vcf", &calls, diploid))
        .unwrap();
    let haploid = fixture.vcf("haploid.vcf", &calls, |_, reference, alternate, calls| {
        let calls: String = calls
            .iter()
            .map(|&call| if call == 0.0 { "\t0" } else { "\t1" })
            .collect();
        Some(format!("{reference}\t{alternate}\t.\t.\t.\tGT{calls}"))
    });
    assert_eq!(fixture.project(&haploid).unwrap().scores, diploid.scores);
}

/// A record without an ALT, or with one that stands for any other allele, says
/// that everyone called there has the reference.
#[test]
fn records_of_the_reference_alone_are_calls() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = with_gaps(cohort(1, VARIANTS, 2), 0.1);
    let plain = fixture
        .project(&fixture.vcf("plain.vcf", &calls, diploid))
        .unwrap();
    for unnamed in [".", "<NON_REF>"] {
        let path = fixture.vcf(
            "all_sites.vcf",
            &calls,
            |at, reference, alternate, calls| {
                let alternate = if calls[0] == 0.0 { unnamed } else { alternate };
                diploid(at, reference, alternate, calls)
            },
        );
        let found = fixture.project(&path).unwrap();
        assert_eq!(found.scores, plain.scores, "{unnamed}");
        assert_eq!(found.quality, plain.quality, "{unnamed}");
    }
}

/// Beside a named ALT, one that stands for any other allele says who has none of the model's
/// allele, and leaves open whether a copy of it is one. The named ALT's own calls stay.
#[test]
fn an_open_alt_beside_a_named_one_is_a_call_of_the_models_allele() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(4, VARIANTS, 2);
    let project = |name: &str, sites: [&str; 2]| {
        let path = fixture.vcf(name, &calls, |at, reference, alternate, own| match at % 10 {
            0 => Some(format!("{reference}\t{}", sites[0])),
            5 => Some(format!("{reference}\t{}", sites[1])),
            _ => diploid(at, reference, alternate, own),
        });
        fixture.project(&path).unwrap()
    };
    let expected = project(
        "expected.vcf",
        [
            "G\t.\t.\t.\tGT\t0/0\t0/0\t0/0\t./.",
            "G\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t0/0",
        ],
    );
    let found = project(
        "open.vcf",
        [
            "C,<NON_REF>\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t0/2",
            "G,<NON_REF>\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t0/2",
        ],
    );
    assert_eq!(found.scores, expected.scores);
    assert_eq!(found.quality, expected.quality);
}

/// A gVCF gives the reference calls between its variants as blocks, whichever allele
/// of the model the reference is. A block without reads says nothing, whatever it calls.
#[test]
fn the_blocks_of_a_gvcf_are_calls_at_every_position_they_cover() {
    use noodles_vcf::variant::io::Write as _;

    let fixture = Fixture::new(snps(VARIANTS));
    let mut calls = cohort(1, VARIANTS, 2);
    let missing = (100..VARIANTS - 1)
        .find(|&at| calls[at - 1] != 0.0 && calls[at] == 0.0 && calls[at + 1] == 0.0)
        .unwrap();
    for call in calls[missing..].iter_mut().take_while(|call| **call == 0.0) {
        *call = f64::NAN;
    }
    let known = |at: usize| !calls[at].is_nan() && calls[at] != 0.0;
    fn turn<'a>(turned: bool, first: &'a str, second: &'a str) -> (&'a str, &'a str) {
        if turned {
            (second, first)
        } else {
            (first, second)
        }
    }
    for turned in [false, true] {
        let full = fixture.vcf("full.vcf", &calls, |at, first, second, own| {
            let (reference, alternate) = turn(turned, first, second);
            diploid(at, reference, alternate, own)
        });
        let full = fixture.project(&full).unwrap();
        let blocks = fixture.vcf("blocks.vcf", &calls, |at, first, second, own| {
            let (reference, alternate) = turn(turned, first, second);
            let next = (at + 1..VARIANTS).find(|&next| known(next));
            let last = next.unwrap_or(VARIANTS) - 1;
            // Each block reaches into the next variant's record, which goes first.
            let end = fixture.keys[last].position + 10;
            let block = |base: &str, call: f64| {
                let reads = if call.is_nan() { 0 } else { 9 };
                format!("{base}\t<NON_REF>\t.\t.\tEND={end}\tGT:DP\t0/0:{reads}")
            };
            if !known(at) {
                return (at == 0).then(|| block(reference, calls[0]));
            }
            let own = diploid(at, reference, &format!("{alternate},<NON_REF>"), own)?;
            if last == at {
                return Some(own);
            }
            let (start, block) = (fixture.keys[at].position + 1, block("N", calls[at + 1]));
            Some(format!("{own}\n1\t{start}\t.\t{block}"))
        });
        let binary = blocks.with_extension("bcf");
        let mut reader =
            noodles_vcf::io::Reader::new(fs::read(&blocks).map(std::io::Cursor::new).unwrap());
        let header = reader.read_header().unwrap();
        let mut writer = noodles_bcf::io::Writer::new(fs::File::create(&binary).unwrap());
        writer.write_header(&header).unwrap();
        for record in reader.records() {
            writer
                .write_variant_record(&header, &record.unwrap())
                .unwrap();
        }
        writer.try_finish().unwrap();
        for path in [&blocks, &binary] {
            let found = fixture.project(path).unwrap();
            assert_close(&found.scores, &full.scores);
            assert_eq!(
                found.quality,
                full.quality,
                "{} turned {turned}",
                path.display()
            );
        }
    }
}

/// Someone with a third allele has it instead of the one a record is not about. So
/// they stand at one place whether a VCF gives a site's ALTs in one record or in one
/// each, or a `.bed` holds what was made of either.
#[test]
fn a_third_allele_reads_alike_in_one_record_in_two_and_in_a_bed() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(1, VARIANTS, 2);
    let third = |at: usize, calls: &[f64]| at % 20 == 0 && calls[0] == 1.0;
    assert!((0..VARIANTS).any(|at| third(at, &calls[at..])));
    let bed = fixture.bed("third.bed", &calls, &fixture.keys);
    let one = fixture.vcf("one.vcf", &calls, |at, reference, alternate, own| {
        if !third(at, own) {
            return diploid(at, reference, alternate, own);
        }
        Some(format!("{reference}\t{alternate},T\t.\t.\t.\tGT\t1/2"))
    });
    let two = fixture.vcf("two.vcf", &calls, |at, reference, alternate, own| {
        let first = diploid(at, reference, alternate, own)?;
        if !third(at, own) {
            return Some(first);
        }
        let second = diploid(at, reference, "T", own)?;
        let position = fixture.keys[at].position;
        Some(format!("{first}\n1\t{position}\t.\t{second}"))
    });
    let expected = fixture.project(&bed).unwrap();
    for path in [&one, &two] {
        let found = fixture.project(path).unwrap();
        assert_close(&found.scores, &expected.scores);
        assert_eq!(found.quality, expected.quality, "{}", path.display());
    }
}

/// A file of variant sites leaves out exactly the calls that are homozygous for
/// the reference. Treating those as missing moves everyone, so it is refused, and
/// with the flag it gives what the full file gives.
#[test]
fn a_file_of_variant_sites_is_refused_unless_absent_means_reference() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(1, VARIANTS, 2);
    let full = fixture
        .project(&fixture.vcf("full.vcf", &calls, diploid))
        .unwrap();
    let sites = fixture.vcf("sites.vcf", &calls, |at, reference, alternate, calls| {
        (calls[0] != 0.0)
            .then(|| diploid(at, reference, alternate, calls))
            .flatten()
    });
    // The same sites as a fileset, its first allele the rarer in the file, as
    // plink 1.9 writes them, so that nobody is homozygous for the first.
    let listed: Vec<usize> = (0..VARIANTS).filter(|&at| calls[at] != 0.0).collect();
    let rows: Vec<VariantKey> = listed.iter().map(|&at| fixture.keys[at].clone()).collect();
    let listed: Vec<f64> = listed.iter().map(|&at| calls[at]).collect();
    let fileset = fixture.bed("sites.bed", &listed, &rows);
    let pgen = fixture.pgen("listed", &listed, &rows, |_| "PASS");
    for path in [&sites, &fileset, &pgen] {
        let refusal = fixture.project(path).err().expect("a refusal").to_string();
        assert!(refusal.contains("--absent-is-reference"), "{refusal}");
        let request = ProjectRequest {
            absent_is_reference: true,
            ..fixture.request(path)
        };
        let filled = read(run_project(&request).unwrap()).unwrap();
        assert_close(&filled.scores, &full.scores);
        assert_eq!(filled.quality[0][1], VARIANTS.to_string());
    }
}

/// A model fitted on a fileset may list the reference second at a few variants. Where
/// a file names both alleles that is seen, and where it names none, as inside a gVCF's
/// blocks and at variants it leaves out, it is not. So one such variant is enough to
/// refuse the file, which would have been read backwards there.
#[test]
fn one_variant_listed_the_other_way_round_stops_reading_unnamed_references() {
    let calls = cohort(1, VARIANTS, 2);
    let turned = (50..VARIANTS).find(|&at| calls[at] == 2.0).unwrap();
    let mut keys = snps(VARIANTS);
    keys[turned] = key("1", keys[turned].position, "G", "A");
    let fixture = Fixture::new(keys);
    let full = |at: usize, own: &[f64]| diploid(at, "A", "G", own);
    let every = fixture.vcf("full.vcf", &calls, |at, _, _, own| full(at, own));
    let straight = fixture.bed("full.bed", &calls, &snps(VARIANTS));
    assert_close(
        &fixture.project(&every).unwrap().scores,
        &fixture.project(&straight).unwrap().scores,
    );
    // One block for each run of variants at which they have two references.
    let blocks = fixture.vcf("blocks.vcf", &calls, |at, _, _, own| {
        if calls[at] != 0.0 {
            return full(at, own);
        }
        let run = calls[at..].iter().take_while(|&&call| call == 0.0).count();
        let end = fixture.keys[at + run - 1].position;
        (at == 0 || calls[at - 1] != 0.0)
            .then(|| format!("A\t<NON_REF>\t.\t.\tEND={end}\tGT\t0/0"))
    });
    let refusal = fixture
        .project(&blocks)
        .err()
        .expect("a refusal")
        .to_string();
    assert!(refusal.contains("in blocks"), "{refusal}");
    let sites = fixture.vcf("sites.vcf", &calls, |at, _, _, own| {
        (calls[at] != 0.0).then(|| full(at, own)).flatten()
    });
    let listed: Vec<usize> = (0..VARIANTS).filter(|&at| calls[at] != 0.0).collect();
    let rows: Vec<VariantKey> = listed
        .iter()
        .map(|&at| snps(VARIANTS)[at].clone())
        .collect();
    let written: Vec<f64> = listed.iter().map(|&at| calls[at]).collect();
    for path in [&sites, &fixture.bed("sites.bed", &written, &rows)] {
        let request = ProjectRequest {
            absent_is_reference: true,
            ..fixture.request(path)
        };
        let refusal = run_project(&request).err().expect("a refusal").to_string();
        assert!(refusal.contains("on the same side"), "{refusal}");
    }
}

/// The calls of failed records count, and are as if nobody had been called there when they are asked to
/// be missing, in a VCF as in a `.pgen`.
#[test]
fn calls_of_failed_records_are_missing_on_request() {
    const PEOPLE: usize = 6;
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(PEOPLE, VARIANTS, 2);
    let filter = |at: usize| if at % 3 == 1 { "q10" } else { "PASS" };
    let mut gaps = calls.clone();
    for (at, calls) in gaps.chunks_exact_mut(PEOPLE).enumerate() {
        if filter(at) == "q10" {
            calls.fill(f64::NAN);
        }
    }
    let vcf = fixture.vcf("failed.vcf", &calls, |at, reference, alternate, own| {
        let fields = diploid(at, reference, alternate, own)?;
        Some(fields.replacen("\t.\t.\t.\t", &format!("\t.\t{}\t.\t", filter(at)), 1))
    });
    let pgen = fixture.pgen("failed", &calls, &fixture.keys, filter);

    let expected = [&calls, &gaps].map(|calls| fixture.project(&fixture.vcf("plain.vcf", calls, diploid)).unwrap());
    assert_ne!(expected[0].quality, expected[1].quality);
    for genotypes in [&vcf, &pgen] {
        for (set_failed_calls_missing, expected) in [false, true].into_iter().zip(&expected) {
            let request = ProjectRequest {
                set_failed_calls_missing,
                ..fixture.request(genotypes)
            };
            let projected = read(run_project(&request).unwrap()).unwrap();
            assert_close(&projected.scores, &expected.scores);
            assert_eq!(projected.quality, expected.quality);
        }
    }
    let request = ProjectRequest {
        set_failed_calls_missing: true,
        ..fixture.request(&pgen.with_extension("bed"))
    };
    let refusal = run_project(&request).err().expect("a refusal").to_string();
    assert!(refusal.contains("has no FILTER"), "{refusal}");
}

/// Of two records of one variant, the one in which nobody has a call, or whose calls a filter leaves
/// out, gives way to the other.
#[test]
fn a_record_without_calls_gives_way_to_another_of_its_variant() {
    const PEOPLE: usize = 6;
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(PEOPLE, VARIANTS, 2);
    let expected = fixture.project(&fixture.vcf("once.vcf", &calls, diploid)).unwrap();
    let twice = |name: &str, filter: &str, first: [f64; PEOPLE]| {
        fixture.vcf(name, &calls, |at, reference, alternate, own| {
            let key = &fixture.keys[at];
            let before = diploid(at, reference, alternate, &first)?;
            let before = before.replacen("\t.\t.\t.\t", &format!("\t.\t{filter}\t.\t"), 1);
            let after = diploid(at, reference, alternate, own)?;
            Some(format!("{before}\n{}\t{}\t.\t{after}", key.chromosome, key.position))
        })
    };
    let keys: Vec<VariantKey> = fixture.keys.iter().flat_map(|key| [key.clone(), key.clone()]).collect();
    let doubled: Vec<f64> = calls.chunks_exact(PEOPLE).flat_map(|own| [&[0.0; PEOPLE][..], own].concat()).collect();
    for genotypes in [
        twice("gaps.vcf", "PASS", [f64::NAN; PEOPLE]),
        twice("failed.vcf", "q10", [0.0; PEOPLE]),
        fixture.pgen("twice", &doubled, &keys, |row| if row % 2 == 0 { "q10" } else { "PASS" }),
    ] {
        let request = ProjectRequest {
            set_failed_calls_missing: true,
            ..fixture.request(&genotypes)
        };
        let projected = read(run_project(&request).unwrap()).unwrap();
        assert_close(&projected.scores, &expected.scores);
        assert_eq!(projected.quality, expected.quality, "{}", genotypes.display());
    }
}

/// Someone may have no variant with two copies of one of its alleles. A file that has
/// every variant of the model leaves none out, so it is not taken for one that does.
#[test]
fn a_file_with_every_variant_leaves_none_out() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls: Vec<f64> = cohort(1, VARIANTS, 2)
        .iter()
        .map(|call| call.min(1.0))
        .collect();
    let others: Vec<f64> = calls.iter().map(|call| 2.0 - call).collect();
    for (name, calls) in [("no_second", &calls), ("no_first", &others)] {
        let bed = fixture.bed(&format!("{name}.bed"), calls, &fixture.keys);
        let vcf = fixture.vcf(&format!("{name}.vcf"), calls, diploid);
        let expected = fixture.project(&bed).unwrap();
        assert_close(&fixture.project(&vcf).unwrap().scores, &expected.scores);
        let request = ProjectRequest {
            absent_is_reference: true,
            ..fixture.request(&bed)
        };
        let told = read(run_project(&request).unwrap()).unwrap();
        assert_eq!(told.scores, expected.scores);
    }
}

/// One person's .bed as plink 1.9 writes it: the first allele is the rarer, or 0
/// where there is no other. Nobody is homozygous for a first allele, and yet
/// nothing is left out.
#[test]
fn a_person_alone_in_a_plink_fileset_is_complete() {
    let fixture = Fixture::new(snps(VARIANTS));
    let calls = cohort(1, VARIANTS, 2);
    let full = fixture
        .project(&fixture.vcf("full.vcf", &calls, diploid))
        .unwrap();
    let (rows, written): (Vec<VariantKey>, Vec<f64>) = fixture
        .keys
        .iter()
        .zip(&calls)
        .map(|(row, &call)| match call as usize {
            0 => (key("1", row.position, "0", "A"), 2.0),
            1 => (row.clone(), 1.0),
            _ => (key("1", row.position, "0", "G"), 2.0),
        })
        .unzip();
    let found = fixture
        .project(&fixture.bed("alone.bed", &written, &rows))
        .unwrap();
    assert_eq!(found.scores, full.scores);
}

/// The strand of a VCF is taken from its first SNPs, and the pass is repeated when
/// the rest of the file contradicts them.
#[test]
fn a_vcf_that_changes_strand_late_is_read_again() {
    let mut keys = snps(TELLING_SNPS + 600);
    for at in (0..keys.len()).step_by(50) {
        keys[at] = key("1", keys[at].position, "A", "T");
    }
    let fixture = Fixture::new(keys.clone());
    let calls = cohort(2, keys.len(), 2);
    let late = |at: usize| at >= TELLING_SNPS + 100;
    let path = fixture.vcf(
        "late.vcf",
        &calls,
        |at, reference, alternate, calls| match alternate {
            "G" if late(at) => diploid(at, "T", "C", calls),
            _ => diploid(at, reference, alternate, calls),
        },
    );
    let model = ProjectionModel::load(&fixture.model).unwrap();
    let place = |round: usize| {
        let source = open_to_project(&path, false).unwrap();
        let mut calls = ModelCalls::new(&model, source, None);
        calls.round = round;
        let mut projector = Projector::new(&model, 0..2);
        let overlap = calls.feed(&mut projector).unwrap();
        assert_eq!(calls.conventions.map(|found| found.flipped), Some(None));
        (overlap.census.variants, projector.finish(&[]).unwrap().scores)
    };
    let whole = place(usize::MAX);
    assert_eq!(whole.0, keys.len() - keys.len().div_ceil(50));
    assert_eq!(place(BLOCK), whole);
}

/// Projecting people in groups, as little memory forces, changes nothing.
#[test]
fn groups_of_people_get_the_scores_of_the_whole() {
    let fixture = Fixture::new(snps(VARIANTS));
    let people = PEOPLE + 9;
    let calls = with_gaps(cohort(people, VARIANTS, 2), 0.02);
    let path = fixture.bed("many.bed", &calls, &fixture.keys);
    let model = ProjectionModel::load(&fixture.model).unwrap();
    let mut calls = ModelCalls::new(&model, open_to_project(&path, false).unwrap(), None);
    let mut place = |people: Range<usize>| {
        let mut projector = Projector::new(&model, people);
        calls.feed(&mut projector).unwrap();
        projector.finish(&[]).unwrap().scores
    };
    let whole = place(0..people);
    let mut parts = place(0..PEOPLE);
    parts.extend(place(PEOPLE..people));
    assert_eq!(parts, whole);
}

#[test]
fn a_dataset_without_the_model_is_refused() {
    let fixture = Fixture::new(snps(VARIANTS));
    let elsewhere: Vec<VariantKey> = (1..100).map(|at| key("9", at, "A", "G")).collect();
    let path = fixture.bed("elsewhere.bed", &cohort(2, 99, 2), &elsewhere);
    let refusal = fixture.project(&path).err().expect("a refusal").to_string();
    assert!(
        refusal.contains("none of the model's 700 variants"),
        "{refusal}"
    );
}

/// The fitted people land where the fit put them. It took a missing call for the mean, so its
/// coordinates are `Vᵀy`, and the projection `s` solves `(I - Σ vvᵀ) s = Vᵀy`, the sum over
/// a person's missing calls.
#[test]
fn the_fitted_people_land_where_the_fit_put_them() {
    const FITTED: usize = 40;
    for missing in [0.0, 0.1] {
        let fixture = Fixture::new(snps(VARIANTS));
        let calls = with_gaps(cohort(FITTED, VARIANTS, 1), missing);
        let fit = fitted(&calls, fixture.keys.clone(), K);
        save_hwe_model_at(&fixture.model, &fit).unwrap();
        let bed = fixture.bed("fitted.bed", &calls, &fixture.keys);
        let scores = fixture.project(&bed).unwrap().scores;
        for person in 0..FITTED {
            let own: Vec<f64> = (0..K).map(|axis| scores[axis * FITTED + person]).collect();
            let mut taken_for_mean = own.clone();
            for variant in (0..VARIANTS).filter(|row| calls[row * FITTED + person].is_nan()) {
                let loading = |axis: usize| fit.variant_loadings()[(variant, axis)];
                let call: f64 = own.iter().enumerate().map(|(axis, s)| s * loading(axis)).sum();
                for (axis, sum) in taken_for_mean.iter_mut().enumerate() {
                    *sum -= loading(axis) * call;
                }
            }
            for (axis, found) in taken_for_mean.into_iter().enumerate() {
                let expected = fit.sample_scores()[(person, axis)];
                let size = fit.sample_scores().col(axis).norm_l2();
                assert!((found - expected).abs() <= 1e-8 * size, "person {person}, PC{}: {found} for {expected}", axis + 1);
            }
        }
    }
}

/// Coordinates are linear in the calls, so an uncertain dosage needs no weight. A weight by
/// the imputation quality, which is a statistic of the batch, would move a person with
/// whoever was imputed beside them.
#[test]
fn a_person_lands_in_one_place_in_every_imputation_batch() {
    let fixture = Fixture::new(snps(VARIANTS));
    // Sixteenths of a copy, which a file holds exactly.
    let dosages = |seed: u64| {
        let mut draw = uniform(seed);
        (0..VARIANTS).map(|_| (draw() * 33.0).floor() / 16.0).collect::<Vec<f64>>()
    };
    let own = dosages(11);
    let mut places = Vec::new();
    for (quality, seeds) in [(".", vec![11]), ("DR2=0.9", vec![11, 2, 3]), ("DR2=0.1", vec![4, 5, 11])] {
        let people: Vec<Vec<f64>> = seeds.iter().map(|&seed| dosages(seed)).collect();
        let place = people.iter().position(|person| *person == own).unwrap();
        let calls: Vec<f64> = (0..VARIANTS).flat_map(|at| people.iter().map(move |person| person[at])).collect();
        let path = fixture.vcf("batch.vcf", &calls, |_, reference, alternate, calls| {
            let calls: String = calls.iter().map(|call| format!("\t{}:{call}", genotype(call.round()))).collect();
            Some(format!("{reference}\t{alternate}\t.\t.\t{quality}\tGT:DS{calls}"))
        });
        let header = "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n\
            ##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Imputation quality\">\n##FORMAT";
        fs::write(&path, fs::read_to_string(&path).unwrap().replacen("##FORMAT", header, 1)).unwrap();
        let scores = fixture.project(&path).unwrap().scores;
        places.push((0..K).map(|axis| scores[axis * people.len() + place]).collect::<Vec<f64>>());
    }
    assert_eq!(places[0], places[1]);
    assert_eq!(places[0], places[2]);
}

/// Records of every kind that plink2 writes, against the `.bed` they were made of.
#[test]
fn a_pgen_of_plink2_projects_like_its_bed() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
    let dir = tempdir().unwrap();
    let request = FitRequest {
        genotype_path: data.join("ld.bed"),
        output_prefix: Some(dir.path().join("fit")),
        components: 2,
        ..FitRequest::default()
    };
    let model = run_fit(&request).unwrap();
    let [bed, pgen] = ["ld.bed", "ld_p.pgen"].map(|name| {
        let scores = dir.path().join(name).with_extension("bin");
        let request = ProjectRequest {
            genotype_path: data.join(name),
            model: Some(model.to_string_lossy().into_owned()),
            scores_path: Some(scores.clone()),
            ..ProjectRequest::default()
        };
        run_project(&request).unwrap();
        fs::read(scores).unwrap()
    });
    assert_eq!(pgen, bed);
}

#[test]
fn results_go_beside_the_genotypes_and_a_manifest_names_them() {
    let fixture = Fixture::new(snps(VARIANTS));
    let at = |name: &str| fixture.dir.path().join(name);
    fixture.bed("cohort.v1.bed", &cohort(3, VARIANTS, 2), &fixture.keys);
    fs::copy(&fixture.model, at("cohort.v1.hwe.json")).unwrap();
    let request = ProjectRequest {
        genotype_path: at("cohort.v1"),
        output_manifest: Some(at("files.json")),
        ..ProjectRequest::default()
    };
    let outputs = run_project(&request).unwrap();
    assert_eq!(outputs.scores, at("cohort.v1.projection_scores.bin"));
    let listed: serde_json::Value = serde_json::from_slice(&fs::read(at("files.json")).unwrap()).unwrap();
    for (name, path) in [
        ("scores", outputs.scores),
        ("scores_metadata", outputs.scores_metadata),
        ("quality", outputs.quality),
    ] {
        assert!(path.is_file(), "{}", path.display());
        assert_eq!(listed[name], *path.to_string_lossy());
    }
}
