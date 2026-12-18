//! One made-up cohort in every format, and every command that reads genotypes on each of its files: the same
//! people get the same answer, and it is the one worked out here from the calls that the files are made from.

use crate::assembly::GenomeBuild;
use crate::calls::written::{cohort_files, write_bed, write_pgen};
use crate::map::fit_command::{FitRequest, run_fit};
use crate::map::model::HwePcaModel;
use crate::map::project_command::{ProjectRequest, run_project};
use crate::output::prefixed_path;
use crate::score_main::{AdaptArgs, ScoreArgs, ScoreInputs, run as run_score, run_adapt};
use crate::terms::infer_sex_to_tsv;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use tempfile::{TempDir, tempdir};

/// A row of a `.bed` takes 15 bytes, and 16 where rows are whole words.
const PEOPLE: usize = 59;
/// The end of the pseudoautosomal part at the start of GRCh38's X.
const PAR1_END: u32 = 2_781_479;

#[derive(Clone)]
struct Site {
    chrom: &'static str,
    pos: u32,
    alleles: Vec<&'static str>,
    /// Each person's alleles by number, `None` for one that is not known.
    calls: Vec<Vec<Option<usize>>>,
    /// Each person's copies of the one ALT as imputation gives them.
    dosages: Option<Vec<Option<f64>>>,
}

/// A number below `below`, always the same one for the same `of`.
fn draw(of: [usize; 3], below: usize) -> usize {
    let mut x = of.iter().fold(0x9E37_79B9_7F4A_7C15u64, |x, &part| (x ^ part as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(29));
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) % below as u64) as usize
}

fn is_man(person: usize) -> bool {
    person % 2 == 1
}

impl Site {
    fn is_par(&self) -> bool {
        self.chrom == "X" && self.pos <= PAR1_END
    }

    /// The copies of ALT number `alt` that `person` has: a call of one allele is two, and one of which half is
    /// not known is none at all.
    fn copies(&self, alt: usize, person: usize) -> Option<f64> {
        if let Some(dosages) = &self.dosages {
            return dosages[person];
        }
        let known: Vec<usize> = self.calls[person].iter().copied().collect::<Option<_>>()?;
        Some((known.iter().filter(|&&allele| allele == alt).count() * 2 / known.len()) as f64)
    }
}

/// SNPs, sites of three and four alleles, insertions, deletions and symbolic alleles on autosomes, X with its
/// pseudoautosomal part, Y and MT. Calls are missing, by half too, and a man's on X and Y are of one allele at
/// some sites and of two at others.
fn cohort() -> Vec<Site> {
    let mut sites = Vec::new();
    for (chrom, count, first, step) in
        [("1", 60, 100_000, 9_000), ("2", 40, 50_000, 30_000), ("X", 5, 300_000, 400_000), ("X", 110, 3_000_000, 260_000), ("Y", 20, 3_000_000, 90_000), ("MT", 4, 200, 3_000)]
    {
        for at in 0..count {
            let site = sites.len();
            let pos = first + step * at as u32;
            let simple = matches!(chrom, "Y" | "MT");
            let alleles = match draw([site, 0, 0], 16) {
                0 if !simple => vec!["A", "G", "C"],
                1 if !simple => vec!["C", "T", "CTTA", "G"],
                2 if !simple => vec!["G", "GACGTACGTACGTACGTACG"],
                3 if !simple => vec!["TCA", "T"],
                4 if !simple => vec!["A", "<DEL>"],
                5 | 6 => vec!["C", "G"],
                7..=10 => vec!["A", "C"],
                _ => vec!["G", "A"],
            };
            let one_copy = simple || chrom == "X" && pos > PAR1_END;
            let share = 10 + draw([site, 1, 0], 50);
            let call = |person: usize| -> Vec<Option<usize>> {
                // Two thirds of the cohort are populations of their own, which gives a fit two axes to find.
                let apart = [site % 2 == 0, site % 5 == 0, false][person % 3];
                let share = if apart { 95 - share } else { share };
                let allele = |copy: usize| {
                    let carried = draw([site, person, 2 + copy], 100) < share;
                    if carried { 1 + draw([site, person, 4 + copy], alleles.len() - 1) } else { 0 }
                };
                let mut call = vec![Some(allele(0)), Some(allele(1))];
                if chrom == "MT" || one_copy && is_man(person) {
                    call[1] = call[0];
                    call.truncate(1 + site % 2);
                }
                match draw([site, person, 6], 40) {
                    _ if chrom == "Y" && !is_man(person) => call.fill(None),
                    0 => call.fill(None),
                    1 => call[0] = None,
                    _ => {}
                }
                call
            };
            sites.push(Site { chrom, pos, calls: (0..PEOPLE).map(call).collect(), alleles, dosages: None });
        }
    }
    sites
}

fn imputed() -> Vec<Site> {
    uncertain(cohort())
}

/// Those of the sites that have one ALT and lie on 1, 2 and X, with uncertain calls: each person's copies in 64ths,
/// which every format holds to the last bit. The GT is the nearest call.
fn uncertain(mut sites: Vec<Site>) -> Vec<Site> {
    sites.retain(|site| site.alleles.len() == 2 && !matches!(site.chrom, "Y" | "MT"));
    for (number, site) in sites.iter_mut().enumerate() {
        let near = |person: usize| {
            let copies = site.copies(1, person)?;
            let off = f64::from(2 * draw([number, person, 7], 16) as u32) / 64.0;
            Some(if copies > 0.0 { copies - off } else { off })
        };
        site.dosages = Some((0..PEOPLE).map(near).collect());
    }
    sites
}

/// The sites with everyone's calls given to the next person, from which no answer may come.
fn of_neighbours(mut sites: Vec<Site>) -> Vec<Site> {
    for site in &mut sites {
        site.calls.rotate_right(1);
        site.dosages.iter_mut().for_each(|dosages| dosages.rotate_right(1));
    }
    sites
}

/// A folder in which X lies in a VCF and the other chromosomes in filesets, with calls of others where a kind of
/// files that goes ahead has the chromosome. A `.bed` cannot hold dosages.
fn write_mixed_folder(folder: &Path, all: fn() -> Vec<Site>, dosed: bool) {
    let on = |chroms: &[&str], mut sites: Vec<Site>| {
        sites.retain(|site| chroms.contains(&site.chrom));
        sites
    };
    let both = |mut right: Vec<Site>, wrong: Vec<Site>| {
        right.extend(wrong);
        vcf_text(&right)
    };
    std::fs::create_dir(folder).expect("a folder");
    std::fs::write(folder.join("x.vcf"), vcf_text(&on(&["X"], all()))).expect("write a VCF");
    let of_pgen: &[&str] = if dosed { &["1", "2"] } else { &["2", "Y"] };
    if !dosed {
        write_bed(folder, "some", &both(on(&["1", "MT"], all()), on(&["X"], of_neighbours(all()))));
    }
    let twice: &[&str] = if dosed { &["X"] } else { &["1", "X"] };
    write_pgen(folder, "others", &turned(&both(on(of_pgen, all()), on(twice, of_neighbours(all())))));
    // The chromosomes of this one lie elsewhere too, so nobody asks who its people are or what it holds.
    for (name, text) in [("strangers.bed", ""), ("strangers.bim", "X v 0 7 A G\n"), ("strangers.fam", "0 Q 0 0 0 0\n")] {
        std::fs::write(folder.join(name), text).expect("write a fileset");
    }
}

/// The text of a VCF with its people the other way round.
fn turned(text: &str) -> String {
    let mut turned = String::new();
    for line in text.lines() {
        let mut fields: Vec<&str> = line.split('\t').collect();
        if let Some(people) = fields.get_mut(9..) {
            people.reverse();
        }
        turned += &fields.join("\t");
        turned.push('\n');
    }
    turned
}

/// The sites as a VCF. A DS counts the copies of a person with one allele to one.
fn vcf_text(sites: &[Site]) -> String {
    let mut text = String::from("##fileformat=VCFv4.2\n");
    for (chrom, length) in [("1", 248_956_422), ("2", 242_193_529), ("X", 156_040_895), ("Y", 57_227_415), ("MT", 16_569)] {
        writeln!(text, "##contig=<ID={chrom},length={length}>").expect("text");
    }
    text += "##FILTER=<ID=q10,Description=\"Low quality\">\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    (0..PEOPLE).for_each(|person| write!(text, "\tP{person}").expect("text"));
    for (number, site) in sites.iter().enumerate() {
        let format = if site.dosages.is_some() { "GT:DS" } else { "GT" };
        let (reference, alternates) = (site.alleles[0], site.alleles[1..].join(","));
        write!(text, "\n{}\t{}\t.\t{reference}\t{alternates}\t.\tPASS\t.\t{format}", site.chrom, site.pos).expect("text");
        for (person, call) in site.calls.iter().enumerate() {
            let alleles: Vec<String> = call.iter().map(|allele| allele.map_or(".".to_string(), |allele| allele.to_string())).collect();
            let phase = if (number + person) % 3 == 0 { "|" } else { "/" };
            write!(text, "\t{}", alleles.join(phase)).expect("text");
            if site.dosages.is_some() {
                let share = call.len() as f64 / 2.0;
                write!(text, ":{}", site.copies(1, person).map_or(".".to_string(), |copies| (copies * share).to_string())).expect("text");
            }
        }
    }
    text + "\n"
}

/// The tab-separated rows of the table at `path` after its header line, the last that starts with `head`.
fn table(path: &Path, head: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path).expect("a table");
    let fields = |line: &str| line.split('\t').map(str::to_string).collect::<Vec<_>>();
    let mut lines = text.lines().skip_while(|line| !line.starts_with(head));
    (fields(lines.next().expect("a header")), lines.map(fields).collect())
}

/// The people's coordinates in the matrix at `path`: axis after axis, behind 32 bytes.
fn coordinates(path: &Path) -> Vec<f64> {
    let bytes = std::fs::read(path).expect("a matrix");
    let size = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes")) as usize;
    let values = size(12) * size(20);
    bytes[32..][..8 * values].chunks_exact(8).map(|value| f64::from_le_bytes(value.try_into().expect("eight bytes"))).collect()
}

/// The files of one cohort.
struct Files<'s> {
    dir: TempDir,
    sites: &'s [Site],
    genotypes: Vec<PathBuf>,
}

/// What a command says of everyone, one line a person.
type Answer = Vec<Vec<Option<f64>>>;

impl Files<'_> {
    fn out(&self, genotypes: &Path, command: &str) -> PathBuf {
        self.dir.path().join(format!("{command}_{}", genotypes.file_name().expect("a name").to_string_lossy()))
    }

    /// Every ALT of a site scores: with the REF as the effect allele at some sites of two alleles, and on the
    /// other strand at some of those that show it.
    fn score_rows(&self) -> impl Iterator<Item = (&Site, usize, bool, f64)> {
        let alts = self.sites.iter().flat_map(|site| (1..site.alleles.len()).map(move |alt| (site, alt)));
        alts.enumerate().map(|(row, (site, alt))| {
            let of_ref = site.alleles.len() == 2 && row % 4 == 1;
            (site, alt, of_ref, (row % 17) as f64 / 8.0 - 1.0)
        })
    }

    fn write_scores(&self) -> PathBuf {
        let mut text = String::from("variant_id\teffect_allele\tother_allele\tS\n");
        for (row, (site, alt, of_ref, weight)) in self.score_rows().enumerate() {
            let mut pair = [site.alleles[alt], site.alleles[0]].map(str::to_string);
            if of_ref {
                pair.reverse();
            }
            if row % 9 == 0 && matches!(site.alleles[..], ["G", "A"] | ["A", "C"]) {
                pair = pair.map(|allele| allele.replace('A', "t").replace('C', "g").replace('G', "c").to_uppercase());
            }
            writeln!(text, "{}:{}\t{}\t{}\t{weight}", site.chrom, site.pos, pair[0], pair[1]).expect("text");
        }
        let path = self.dir.path().join("score.tsv");
        std::fs::write(&path, text).expect("write a score");
        path
    }

    /// The average over the rows a person has a call at, where two copies on Y and MT count once, and the share
    /// of the others. The rows that are `lost`, by their site, their ALT and whether they count the REF, are none.
    fn right_scores(&self, lost: impl Fn(&Site, usize, bool) -> bool) -> Answer {
        let of = |person: usize| {
            let (mut sum, mut called, mut rows) = (0.0, 0.0, 0.0);
            for (site, alt, of_ref, weight) in self.score_rows() {
                if lost(site, alt, of_ref) {
                    continue;
                }
                rows += 1.0;
                if let Some(copies) = if of_ref { self.of_reference(site, person) } else { site.copies(alt, person) } {
                    sum += weight * if matches!(site.chrom, "Y" | "MT") { copies / 2.0 } else { copies };
                    called += 1.0;
                }
            }
            vec![Some(sum / called), Some(100.0 * (rows - called) / rows)]
        };
        (0..PEOPLE).map(of).collect()
    }

    /// The copies of the REF: what the ALTs of every record at the position leave of two.
    fn of_reference(&self, site: &Site, person: usize) -> Option<f64> {
        let here = self.sites.iter().filter(|other| (other.chrom, other.pos) == (site.chrom, site.pos));
        let alts = here.flat_map(|site| (1..site.alleles.len()).map(move |alt| site.copies(alt, person))).sum::<Option<f64>>()?;
        (alts <= 2.0).then_some(2.0 - alts)
    }

    fn score(&self, genotypes: &Path, reference: Option<PathBuf>, set_failed_calls_missing: bool) -> Answer {
        let out = self.out(genotypes, "score");
        let args = ScoreArgs {
            score: self.write_scores(),
            genotypes: genotypes.to_path_buf(),
            out: Some(out.clone()),
            build: Some(GenomeBuild::Grch38),
            inputs: ScoreInputs {
                keep: None,
                reference,
                panel: None,
                inferred_sex: None,
                set_failed_calls_missing,
                leave_out_joint_rows: false,
            },
            emit_components: false,
            blocks: None,
            blocks_max: None,
            unmatched_report: None,
        };
        run_score(args, None).expect("a score");
        let (_, rows) = table(&prefixed_path(&out, "sscore"), "#IID");
        rows.iter().map(|row| row[1..].iter().map(|value| value.parse().ok()).collect()).collect()
    }

    fn fit(&self, genotypes: &Path) -> (PathBuf, HwePcaModel, Vec<f64>) {
        let out = self.out(genotypes, "fit");
        let model = run_fit(&FitRequest {
            genotype_path: genotypes.to_path_buf(),
            genome_build: Some(GenomeBuild::Grch38),
            output_prefix: Some(out.clone()),
            all_chromosomes: true,
            components: 2,
            allow_unconverged: true,
            ..FitRequest::default()
        })
        .expect("a fit");
        let read = serde_json::from_slice(&std::fs::read(&model).expect("a model")).expect("a model");
        (model, read, coordinates(&prefixed_path(&out, "hwe_scores.bin")))
    }

    /// Everyone's copies of the second allele of each variant of `model`.
    fn at_variants(&self, model: &HwePcaModel) -> Vec<Vec<Option<f64>>> {
        let keys = model.variant_keys().expect("keys");
        let of = |key: &crate::map::variant_filter::VariantKey| {
            let (first, second) = key.alleles.as_ref().map(|(first, second)| (first.as_str(), second.as_str())).expect("alleles");
            let here = self.sites.iter().filter(|site| site.chrom == key.chromosome && u64::from(site.pos) == key.position);
            let mut fits = here.flat_map(|site| (1..site.alleles.len()).map(move |alt| (site, alt))).filter_map(|(site, alt)| {
                let pair = (site.alleles[0], site.alleles[alt]);
                (pair == (first, second)).then_some((site, alt, false)).or((pair == (second, first)).then_some((site, alt, true)))
            });
            let (site, alt, of_ref) = fits.next().unwrap_or_else(|| panic!("{key:?} is no site"));
            (0..PEOPLE).map(|person| site.copies(alt, person).map(|copies| if of_ref { 2.0 - copies } else { copies })).collect()
        };
        keys.iter().map(of).collect()
    }

    /// Where each person's own calls fit two axes best.
    fn right_places(&self, model: &HwePcaModel) -> Answer {
        let calls = self.at_variants(model);
        let (loadings, scaler) = (model.variant_loadings(), model.scaler());
        let of = |person: usize| {
            let (mut gram, mut sums, mut used) = ([0.0; 3], [0.0; 2], 0.0);
            for (at, calls) in calls.iter().enumerate() {
                let Some(copies) = calls[person] else { continue };
                let y = (copies - 2.0 * scaler.allele_frequencies()[at]) / scaler.variant_scales()[at];
                let v = [loadings[(at, 0)], loadings[(at, 1)]];
                gram = [gram[0] + v[0] * v[0], gram[1] + v[0] * v[1], gram[2] + v[1] * v[1]];
                sums = [sums[0] + v[0] * y, sums[1] + v[1] * y];
                used += 1.0;
            }
            let area = gram[0] * gram[2] - gram[1] * gram[1];
            vec![Some((gram[2] * sums[0] - gram[1] * sums[1]) / area), Some((gram[0] * sums[1] - gram[1] * sums[0]) / area), Some(used)]
        };
        (0..PEOPLE).map(of).collect()
    }

    fn project(&self, genotypes: &Path, model: &Path) -> Answer {
        let written = run_project(&ProjectRequest {
            genotype_path: genotypes.to_path_buf(),
            genome_build: Some(GenomeBuild::Grch38),
            model: Some(model.to_string_lossy().into_owned()),
            scores_path: Some(prefixed_path(&self.out(genotypes, "project"), "bin")),
            ..ProjectRequest::default()
        })
        .expect("a projection");
        let places = coordinates(&written.scores);
        let (_, quality) = table(&written.quality, "IID");
        let people = places.len() / 2;
        (0..people).map(|person| vec![Some(places[person]), Some(places[people + person]), quality[person][1].parse().ok()]).collect()
    }

    /// Calls and heterozygous calls on the autosomes and on X outside its pseudoautosomal part, calls on Y, and
    /// whether the person is a man. A site counts once for each ALT.
    fn right_sexes(&self) -> Answer {
        let of = |person: usize| {
            let mut counts = [0.0; 5];
            for site in self.sites.iter().filter(|site| !site.is_par() && site.chrom != "MT") {
                let class = ["1", "2", "X", "Y"].iter().position(|&chrom| chrom == site.chrom).expect("a chromosome").saturating_sub(1);
                let known = site.calls[person].iter().all(Option::is_some);
                for alt in (1..site.alleles.len()).filter(|_| known) {
                    let held = site.calls[person].iter().filter(|&&allele| allele == Some(alt)).count();
                    counts[2 * class] += 1.0;
                    if class < 2 && held == 1 && site.calls[person].len() == 2 {
                        counts[2 * class + 1] += 1.0;
                    }
                }
            }
            counts.map(Some).into_iter().chain([Some(f64::from(u8::from(is_man(person))))]).collect()
        };
        (0..PEOPLE).map(of).collect()
    }

    fn sex(&self, genotypes: &Path) -> Answer {
        let out = self.out(genotypes, "sex");
        infer_sex_to_tsv(genotypes, Some(GenomeBuild::Grch38), false, Some(&out), None).expect("a table of sexes");
        let (names, rows) = table(&out, "IID");
        let column = |name: &str| names.iter().position(|held| held == name).expect("a column");
        let counts = ["Auto_Valid", "Auto_Het", "X_NonPAR_Valid", "X_NonPAR_Het", "Y_NonPAR_Valid"].map(column);
        let of = |row: &Vec<String>| {
            let sex = ["female", "male"].iter().position(|sex| *sex == row[column("Sex")]).map(|sex| sex as f64);
            counts.iter().map(|&count| row[count].parse().ok()).chain([sex]).collect()
        };
        rows.iter().map(of).collect()
    }
}

/// How the first person whose answer is not `right` differs.
fn difference(found: &Answer, right: &Answer) -> Option<String> {
    let near = |(a, b): (&Option<f64>, &Option<f64>)| match (a, b) {
        // A share of missing calls is written in single precision.
        (Some(a), Some(b)) => (a - b).abs() <= 1.0e-6 * b.abs().max(1.0),
        _ => a.is_none() && b.is_none(),
    };
    let same = |(a, b): (&Vec<Option<f64>>, &Vec<Option<f64>>)| a.len() == b.len() && a.iter().zip(b).all(near);
    let person = if found.len() == right.len() { found.iter().zip(right).position(|pair| !same(pair))? } else { 0 };
    Some(format!("P{person} is {:?}, not {:?}", found.get(person), right.get(person)))
}

/// Adds to `wrong` how what `command` found in the file at `genotypes` differs from what is `right`.
fn note(wrong: &mut String, command: &str, genotypes: &Path, found: &Answer, right: &Answer) {
    if let Some(difference) = difference(found, right) {
        let name = genotypes.file_name().expect("a name").to_string_lossy();
        writeln!(wrong, "{command}, {name}: {difference}").expect("text");
    }
}

/// Everyone's coordinates one by one.
fn each(axes: &[f64]) -> Answer {
    axes.iter().map(|&place| vec![Some(place)]).collect()
}

#[test]
fn every_command_gives_the_same_people_the_same_answer_in_every_format() {
    let mut wrong = String::new();
    for (what, all) in [("called", cohort as fn() -> Vec<Site>), ("imputed", imputed)] {
        let sites = all();
        let dir = tempdir().expect("a directory");
        let text = vcf_text(&sites);
        let mut genotypes = Vec::from(cohort_files(dir.path(), &text));
        genotypes.insert(0, write_pgen(dir.path(), "cohort", &text));
        if what == "called" {
            genotypes.push(write_bed(dir.path(), "cohort", &text));
            // A folder is one cohort: every command reads its VCF, and none the calls of the .bed beside it.
            let folder = dir.path().join("folder");
            std::fs::create_dir(&folder).expect("a folder");
            std::fs::write(folder.join("cohort.vcf"), &text).expect("write a VCF");
            write_bed(&folder, "others", &vcf_text(&of_neighbours(cohort())));
            genotypes.push(folder);
        }
        let mixed = dir.path().join("mixed");
        write_mixed_folder(&mixed, all, what == "imputed");
        genotypes.push(mixed);
        let files = Files { dir, sites: &sites, genotypes };
        let fits: Vec<_> = files.genotypes.iter().map(|genotypes| files.fit(genotypes)).collect();
        let (model_path, model, first_axes) = &fits[0];
        let (sexes, places) = (files.right_sexes(), files.right_places(model));
        for (genotypes, (_, fitted, axes)) in files.genotypes.iter().zip(&fits) {
            let name = genotypes.file_name().expect("a name").to_string_lossy();
            let of_bed: &[&str] = match &*name {
                "cohort.bed" => &["1", "2", "X", "Y", "MT"],
                "mixed" if what == "called" => &["1", "MT"],
                _ => &[],
            };
            // A `.bim` leaves open whether the REF is this ALT or the allele it begins with.
            let open = |site: &Site, alt: usize, _| {
                of_bed.contains(&site.chrom) && site.alleles.len() > 2 && site.alleles[alt].starts_with(site.alleles[0])
            };
            // An allele's frequency is that of the calls, and a component has one sign, whichever allele a file
            // names first.
            let frequency = |calls: &Vec<Option<f64>>| {
                let known: Vec<f64> = calls.iter().flatten().copied().collect();
                vec![Some(known.iter().sum::<f64>() / (2 * known.len()) as f64)]
            };
            let frequencies: Answer = files.at_variants(fitted).iter().map(frequency).collect();
            let found: Answer = fitted.scaler().allele_frequencies().iter().map(|&frequency| vec![Some(frequency)]).collect();
            for (command, found, right) in [
                ("score", files.score(genotypes, None, false), &files.right_scores(open)),
                ("project", files.project(genotypes, model_path), &places),
                ("sex", files.sex(genotypes), &sexes),
                ("fit, frequencies", found, &frequencies),
                ("fit, coordinates", each(axes), &each(first_axes)),
            ] {
                note(&mut wrong, &format!("{command}, {what}"), genotypes, &found, right);
            }
        }
    }
    assert!(wrong.is_empty(), "\n{wrong}");
}

/// Positions at which nobody carries an ALT.
const UNCARRIED: [&str; 4] = ["91000", "92000", "93000", "94000"];

fn is_snp(site: &Site) -> bool {
    site.alleles.iter().all(|allele| allele.len() == 1)
}

/// An insertion or a deletion that is written out.
fn is_indel(site: &Site) -> bool {
    !is_snp(site) && !site.alleles[1].starts_with('<')
}

/// The first person's calls at `sites`, all of chromosome 1, as a gVCF, and the genome that they were called on. Where
/// they carry no ALT a block has the site, and where their call is not known one without reads.
fn gvcf(sites: &[Site]) -> (String, String) {
    let last = sites.last().expect("a site").pos + 100;
    let mut genome = b"ACGT".repeat(last as usize / 4 + 1);
    for site in sites {
        genome[site.pos as usize - 1..][..site.alleles[0].len()].copy_from_slice(site.alleles[0].as_bytes());
    }
    let mut text = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=1,length=248956422>\n\
         ##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         ##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP0\n",
    );
    let block = |text: &mut String, from: u32, to: u32, reads: u32| {
        if from <= to {
            let base = char::from(genome[from as usize - 1]);
            writeln!(text, "1\t{from}\t.\t{base}\t<NON_REF>\t.\tPASS\tEND={to}\tGT:DP\t0/0:{reads}").expect("text");
        }
    };
    let mut next = 1;
    for site in sites {
        let (pos, alleles) = (site.pos, &site.alleles);
        match site.calls[0][..] {
            [Some(0), Some(0)] => continue,
            [Some(a), Some(b)] => {
                block(&mut text, next, pos - 1, 30);
                writeln!(text, "1\t{pos}\t.\t{}\t{},<NON_REF>\t.\tPASS\t.\tGT:DP\t{a}/{b}:30", alleles[0], alleles[1]).expect("text");
                next = pos + alleles[0].len() as u32;
            }
            _ => {
                block(&mut text, next, pos - 1, 30);
                block(&mut text, pos, pos, 0);
                next = pos + 1;
            }
        }
    }
    block(&mut text, next, last, 30);
    let genome = format!(">1\n{}\n", String::from_utf8(genome).expect("bases"));
    (text, genome)
}

/// What the cohort above leaves out, in files as small as they can be, against the rule that gnomon states for each:
/// two records at one position, and ALTs that a file does not name, since nobody carries them.
#[test]
fn records_that_say_less_are_read_by_one_rule_in_every_format() {
    let site = |pos: &str, alleles: [&'static str; 2], share: usize| {
        let pos: u32 = pos.parse().expect("a position");
        let allele = |person: usize, copy: usize| Some(usize::from(draw([pos as usize + alleles[1].len(), person, copy], 100) < share));
        let calls = (0..PEOPLE).map(|person| vec![allele(person, 0), allele(person, 1)]).collect();
        Site { chrom: "1", pos, alleles: alleles.to_vec(), calls, dosages: None }
    };
    let mut sites = vec![site("90000", ["G", "A"], 30), site("90000", ["G", "GACGT"], 30)];
    let uncarried = UNCARRIED.into_iter().zip([["G", "A"], ["A", "C"], ["TCA", "T"], ["G", "GAC"]]);
    sites.extend(uncarried.map(|(pos, alleles)| site(pos, alleles, 0)));
    sites.extend(cohort().into_iter().filter(|site| site.alleles.len() == 2));
    let is_uncarried = |site: &Site| site.chrom == "1" && UNCARRIED.contains(&&*site.pos.to_string());
    let text = vcf_text(&sites);
    let mut wrong = String::new();

    // The REF of a position is what the ALTs of both of its records leave, by the calls and by the dosages, and is not
    // known where one record's calls are left out.
    let dosed = uncertain(sites.clone());
    let mut failed = sites.clone();
    failed[1].calls.iter_mut().for_each(|call| call.fill(None));
    let of_failed = text.replacen("\tG\tGACGT\t.\tPASS\t", "\tG\tGACGT\t.\tq10\t", 1);
    for (what, sites, text) in [("dosages", &dosed, &vcf_text(&dosed)), ("a failed one", &failed, &of_failed), ("calls", &sites, &text)] {
        let dir = tempdir().expect("a directory");
        let mut genotypes = Vec::from(cohort_files(dir.path(), text));
        genotypes.push(write_pgen(dir.path(), "cohort", text));
        let files = Files { dir, sites, genotypes };
        for genotypes in &files.genotypes {
            let found = files.score(genotypes, None, what == "a failed one");
            note(&mut wrong, &format!("score, two records, {what}"), genotypes, &found, &files.right_scores(|_, _, _| false));
        }
    }
    let dir = tempdir().expect("a directory");
    let genotypes = Vec::from(cohort_files(dir.path(), &text));
    let files = Files { dir, sites: &sites, genotypes };
    let (model_path, model, axes) = files.fit(&files.genotypes[0]);

    let unnamed: String = text
        .lines()
        .map(|line| {
            let mut fields: Vec<&str> = line.split('\t').collect();
            if fields[0] == "1" && UNCARRIED.contains(&fields[1]) {
                fields[4] = ".";
            }
            fields.join("\t") + "\n"
        })
        .collect();
    let dir = tempdir().expect("a directory");
    let mut genotypes = Vec::from(cohort_files(dir.path(), &unnamed));
    genotypes.push(write_pgen(dir.path(), "cohort", &unnamed));
    let bed = write_bed(dir.path(), "cohort", &text);
    let bim = std::fs::read_to_string(bed.with_extension("bim")).expect("a .bim");
    let of_nobody = |line: &str| {
        let mut fields: Vec<&str> = line.split('\t').collect();
        if fields[0] == "1" && UNCARRIED.contains(&fields[3]) {
            fields[4] = "0";
        }
        fields.join("\t") + "\n"
    };
    std::fs::write(bed.with_extension("bim"), bim.lines().map(of_nobody).collect::<String>()).expect("write a .bim");
    genotypes.push(bed);
    let silent = Files { dir, sites: &sites, genotypes };
    let varied: Vec<Site> = sites.iter().filter(|site| !is_uncarried(site)).cloned().collect();
    let varied = Files { dir: tempdir().expect("a directory"), sites: &varied, genotypes: Vec::new() };
    // The allele that everyone has says nothing of an indel here, so two variants less place everyone.
    let mut places = files.right_places(&model);
    places.iter_mut().for_each(|place| place[2] = place[2].map(|used| used - 2.0));
    for genotypes in &silent.genotypes {
        let is_bed = genotypes.extension().is_some_and(|end| end == "bed");
        let lost = |site: &Site, alt: usize, _: bool| {
            // Two copies of G say nothing of an insertion after it, and two of TCA that nothing is deleted.
            let inserted = site.alleles[alt].len() > 1 && site.alleles[alt].starts_with(site.alleles[0]);
            // A `.bim` leaves open which of G and GACGT is the REF.
            inserted && (is_uncarried(site) || is_bed && site.pos == 90_000)
        };
        note(&mut wrong, "score, unnamed", genotypes, &silent.score(genotypes, None, false), &silent.right_scores(lost));
        note(&mut wrong, "project, unnamed", genotypes, &silent.project(genotypes, &model_path), &places);
        // A record without an ALT is no variant. A `.bim` does not say that the allele it names is the REF.
        let sexes = if is_bed { silent.right_sexes() } else { varied.right_sexes() };
        note(&mut wrong, "sex, unnamed", genotypes, &silent.sex(genotypes), &sexes);
        note(&mut wrong, "fit, unnamed", genotypes, &each(&silent.fit(genotypes).2), &each(&axes));
    }
    assert!(wrong.is_empty(), "\n{wrong}");
}

/// A VCF of one person with a DS beside each call places and scores them as the cohort's file does.
#[test]
fn a_person_alone_gets_the_answer_of_their_dosages() {
    let sites = imputed();
    let text = vcf_text(&sites);
    let everyone = tempdir().expect("a directory");
    let [vcf, ..] = cohort_files(everyone.path(), &text);
    let files = Files { dir: everyone, sites: &sites, genotypes: Vec::new() };
    let (model_path, model, _) = files.fit(&vcf);
    let (scores, places) = (files.right_scores(|_, _, _| false), files.right_places(&model));
    let mut wrong = String::new();
    for person in 0..3 {
        let own = |line: &str| {
            let fields = line.split('\t').enumerate().filter(|&(at, _)| at < 9 || at == 9 + person);
            fields.map(|(_, field)| field).collect::<Vec<_>>().join("\t") + "\n"
        };
        let dir = tempdir().expect("a directory");
        let genotypes = Vec::from(cohort_files(dir.path(), &text.lines().map(own).collect::<String>()));
        let alone = Files { dir, sites: &sites, genotypes };
        for genotypes in &alone.genotypes {
            let (score, place) = (alone.score(genotypes, None, false), alone.project(genotypes, &model_path));
            note(&mut wrong, &format!("score, P{person} alone"), genotypes, &score, &scores[person..=person].to_vec());
            note(&mut wrong, &format!("project, P{person} alone"), genotypes, &place, &places[person..=person].to_vec());
        }
    }
    assert!(wrong.is_empty(), "\n{wrong}");
}

/// A block of a gVCF says that its person has two copies of the base there, which speaks for SNPs and symbolic alleles
/// and not for an indel. A projection takes it for SNPs alone.
#[test]
fn a_gvcf_gives_a_person_the_answer_of_their_calls() {
    let mut sites = cohort();
    sites.retain(|site| site.chrom == "1" && site.alleles.len() == 2);
    let carried = |site: &Site| site.calls[0].iter().all(Option::is_some) && site.calls[0].contains(&Some(1));
    let (text, genome) = gvcf(&sites);
    let everyone = tempdir().expect("a directory");
    let [vcf, ..] = cohort_files(everyone.path(), &vcf_text(&sites));
    let files = Files { dir: everyone, sites: &sites, genotypes: Vec::new() };
    let (model_path, model, _) = files.fit(&vcf);
    let dir = tempdir().expect("a directory");
    let reference = dir.path().join("genome.fa");
    std::fs::write(&reference, genome).expect("write a genome");
    let genotypes = Vec::from(cohort_files(dir.path(), &text));
    let one = Files { dir, sites: &sites, genotypes };
    let mut shown = sites.clone();
    shown.iter_mut().filter(|site| !is_snp(site) && !carried(site)).for_each(|site| site.calls[0].fill(None));
    let shown = Files { dir: tempdir().expect("a directory"), sites: &shown, genotypes: Vec::new() };
    let scores = one.right_scores(|site, _, _| is_indel(site) && !carried(site))[..1].to_vec();
    let places = shown.right_places(&model)[..1].to_vec();
    let mut wrong = String::new();
    for genotypes in &one.genotypes {
        note(&mut wrong, "score, gVCF", genotypes, &one.score(genotypes, Some(reference.clone()), false), &scores);
        note(&mut wrong, "project, gVCF", genotypes, &one.project(genotypes, &model_path), &places);
    }
    assert!(wrong.is_empty(), "\n{wrong}");
}

/// adapt writes the same from a panel in every format, and needs one of 100 people. Each SNP of the score has a neighbour
/// with the same calls, and the genotypes that are to be scored have the neighbours alone.
#[test]
fn adapt_gives_the_same_scores_from_a_panel_in_every_format() {
    let mut of_score = cohort();
    of_score.retain(|site| matches!(site.chrom, "1" | "2") && site.alleles == ["G", "A"]);
    let beside = |site: &Site| Site { pos: site.pos + 1_000, alleles: vec!["C", "T"], ..site.clone() };
    let neighbours: Vec<Site> = of_score.iter().map(beside).collect();
    let panel: Vec<Site> = of_score.iter().cloned().zip(neighbours.iter().cloned()).flat_map(|(site, beside)| [site, beside]).collect();
    let few = vcf_text(&panel);
    // Everyone a second time, by another name.
    let twice = |line: &str| {
        let more: String = line.split('\t').skip(9).map(|field| format!("\t{}", field.replace('P', "Q"))).collect();
        format!("{line}{more}\n")
    };
    let many: String = few.lines().map(twice).collect();
    let mut populations = String::from("IID\tPopulation\tSuperPop\n");
    for (name, person) in ["P", "Q"].into_iter().flat_map(|name| (0..PEOPLE).map(move |person| (name, person))) {
        writeln!(populations, "{name}{person}\t{}\t{}", ["a", "b", "c"][person % 3], ["A", "B", "C"][person % 3]).expect("text");
    }
    let dir = tempdir().expect("a directory");
    let at = |name: &str| dir.path().join(name);
    std::fs::write(at("populations.tsv"), populations).expect("write the populations");
    let sites = write_bed(dir.path(), "sites", &vcf_text(&neighbours)).with_extension("bim");
    std::fs::write(at("few.vcf"), few).expect("write a VCF");
    let mut genotypes = Vec::from(cohort_files(dir.path(), &many));
    genotypes.extend([write_pgen(dir.path(), "cohort", &many), write_bed(dir.path(), "cohort", &many)]);
    // A folder whose files, by their names, come in another order than the chromosomes.
    let folder = at("by_name");
    std::fs::create_dir(&folder).expect("a folder");
    for (name, other) in [("a.vcf", "1\t"), ("b.vcf", "2\t")] {
        let part: String = many.lines().filter(|line| !line.starts_with(other)).map(|line| format!("{line}\n")).collect();
        std::fs::write(folder.join(name), part).expect("write a VCF");
    }
    genotypes.push(folder);
    let files = Files { dir: tempdir().expect("a directory"), sites: &of_score, genotypes };
    let adapted = |genotypes: &Path| -> Result<Vec<String>, String> {
        let out = files.out(genotypes, "adapt");
        let args = AdaptArgs {
            score: files.write_scores(),
            sites: sites.clone(),
            panel: Some(genotypes.to_path_buf()),
            moves: None,
            populations: Some(at("populations.tsv")),
            out: out.clone(),
            build: Some(GenomeBuild::Grch38),
            leave_out_joint_rows: false,
        };
        let scores = run_adapt(&args).map_err(|error| error.to_string())?;
        let mut written: Vec<PathBuf> = std::fs::read_dir(scores).expect("the scores").map(|entry| entry.expect("a score").path()).collect();
        written.sort();
        let tables = ["moves.tsv", "missing.tsv", "adapted.tsv"].map(|end| prefixed_path(&out, end));
        Ok(tables.iter().chain(&written).map(|path| std::fs::read_to_string(path).expect("a table")).collect())
    };
    let refusal = adapted(&at("few.vcf")).expect_err("59 people");
    assert!(refusal.contains("100 are needed"), "{refusal}");
    let first = adapted(&files.genotypes[0]).expect("adapted scores");
    let moved = first[0].lines().filter(|line| !line.starts_with('#')).count() - 1;
    assert!(2 * moved > of_score.len(), "{moved} moves:\n{}", first[0]);
    for genotypes in &files.genotypes[1..] {
        let other = adapted(genotypes).expect("adapted scores");
        assert_eq!(first.len(), other.len());
        for (one, other) in first.iter().zip(&other) {
            let differs = one.lines().zip(other.lines()).find(|(one, other)| one != other);
            assert!(one == other, "{}: {differs:?}", genotypes.display());
        }
    }
}
