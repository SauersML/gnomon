use super::*;
use crate::map::project_command::{ProjectRequest, run_project};
use crate::reader::tests::serve;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use tempfile::{TempDir, tempdir};

const PEOPLE: usize = 40;
const VARIANTS: usize = 200;

/// A variant's chromosome, and everyone's copies of its G allele, or `None` for a missing
/// call.
type Variant = (&'static str, Vec<Option<u8>>);

/// A deterministic draw in 0..100 for one allele of one person at one variant.
fn draw(person: usize, variant: usize, allele: usize) -> u64 {
    let mut x = ((person as u64) << 32) ^ ((variant as u64) << 4) ^ allele as u64;
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) % 100
}

fn copies(person: usize, variant: usize, alleles: usize, percent: u64) -> u8 {
    (0..alleles)
        .filter(|&allele| draw(person, variant, allele) < percent)
        .count() as u8
}

/// The frequency of G is 0.8 in one population and 0.2 in the other, and which is which
/// varies by variant, so the fit has real structure to find.
fn in_two_populations(person: usize, variant: usize) -> u8 {
    let common = (person % 2 == 0) == (variant % 3 == 0);
    copies(person, variant, 2, if common { 80 } else { 20 })
}

fn two_populations() -> Vec<Variant> {
    let calls = |variant| (0..PEOPLE).map(move |person| Some(in_two_populations(person, variant)));
    (0..VARIANTS)
        .map(|variant| ("1", calls(variant).collect()))
        .collect()
}

/// Two populations with thresholds to meet: a person misses 0, 1, 2, 3 or 4 of any 25
/// variants in a row, and at every second variant one person in eight carries the rarer
/// allele, G and A by turns.
fn with_gaps_and_rare_alleles() -> Vec<Variant> {
    let call = |person: usize, variant: usize| {
        let carrier = u8::from((person + variant) % 8 == 0);
        let copies = match variant % 4 {
            1 => carrier,
            3 => 2 - carrier,
            _ => in_two_populations(person, variant),
        };
        ((person + variant) % 25 >= person % 5).then_some(copies)
    };
    (0..VARIANTS)
        .map(|variant| {
            (
                "1",
                (0..PEOPLE).map(|person| call(person, variant)).collect(),
            )
        })
        .collect()
}

/// One population, in which every second person is a man. He has one X, so half a woman's
/// count there, and as many variants are on X as on chromosome 1.
fn men_and_women() -> Vec<Variant> {
    let calls = |variant: usize, of_men: usize| {
        (0..PEOPLE)
            .map(|person| {
                Some(copies(
                    person,
                    variant,
                    if person % 2 == 1 { of_men } else { 2 },
                    50,
                ))
            })
            .collect()
    };
    let autosomal = (0..VARIANTS).map(|variant| ("1", calls(variant, 2)));
    let on_x = (VARIANTS..2 * VARIANTS).map(|variant| ("X", calls(variant, 1)));
    autosomal.chain(on_x).collect()
}

fn position(variant: usize) -> u64 {
    10_000 * (variant as u64 + 1)
}

fn write(dir: &TempDir, name: &str, text: impl AsRef<[u8]>) -> PathBuf {
    let path = dir.path().join(name);
    fs::write(&path, text).unwrap();
    path
}

fn vcf_text(variants: &[Variant]) -> String {
    let mut text = String::from("##fileformat=VCFv4.2\n##contig=<ID=1>\n##contig=<ID=X>\n");
    text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for person in 0..PEOPLE {
        write!(text, "\tS{person}").unwrap();
    }
    text.push('\n');
    for (variant, (chromosome, calls)) in variants.iter().enumerate() {
        let position = position(variant);
        write!(
            text,
            "{chromosome}\t{position}\trs{variant}\tA\tG\t.\tPASS\t.\tGT"
        )
        .unwrap();
        for call in calls {
            text.push_str(match call {
                None => "\t./.",
                Some(0) => "\t0/0",
                Some(1) => "\t0/1",
                Some(_) => "\t1/1",
            });
        }
        text.push('\n');
    }
    text
}

/// A PLINK fileset, and the path of its `.bed`. A fit counts the second allele, G.
fn write_plink(dir: &TempDir, variants: &[Variant]) -> PathBuf {
    let mut bed = vec![0x6c, 0x1b, 0x01];
    let mut bim = String::new();
    for (variant, (chromosome, calls)) in variants.iter().enumerate() {
        let position = position(variant);
        writeln!(bim, "{chromosome}\trs{variant}\t0\t{position}\tA\tG").unwrap();
        bed.extend(calls.chunks(4).map(|calls| {
            let codes = calls.iter().map(|call| match call {
                Some(0) => 0b00u8,
                None => 0b01,
                Some(1) => 0b10,
                Some(_) => 0b11,
            });
            codes.rev().fold(0, |byte, code| byte << 2 | code)
        }));
    }
    let fam: String = (0..PEOPLE)
        .map(|person| format!("F{person}\tS{person}\t0\t0\t0\t-9\n"))
        .collect();
    write(dir, "cohort.bim", bim);
    write(dir, "cohort.fam", fam);
    write(dir, "cohort.bed", bed)
}

fn write_list(dir: &TempDir, name: &str, variants: &[Variant], listed: &[usize]) -> PathBuf {
    let mut text = String::from("chrom\tpos\n");
    for &variant in listed {
        writeln!(text, "{}\t{}", variants[variant].0, position(variant)).unwrap();
    }
    write(dir, name, text)
}

#[derive(Debug)]
struct Fitted {
    model: HwePcaModel,
    /// The IDs of the people it was fitted on.
    people: Vec<String>,
    /// Their coordinates on the first axis.
    first_axis: Vec<f64>,
}

impl Fitted {
    /// The fitted variants, by their numbers in the cohort.
    fn variants(&self) -> Vec<usize> {
        let keys = self.model.variant_keys().expect("variant keys").iter();
        keys.map(|key| key.position as usize / 10_000 - 1).collect()
    }
}

/// Fits two components to `genotypes` with what else `request` asks for.
fn fit(genotypes: &Path, request: FitRequest) -> Result<Fitted, MapDriverError> {
    let out = tempdir().unwrap();
    let prefix = out.path().join("fit");
    let model = run_fit(&FitRequest {
        genotype_path: genotypes.to_path_buf(),
        output_prefix: Some(prefix.clone()),
        components: 2,
        allow_unconverged: true,
        ..request
    })?;
    let manifest = fs::read_to_string(prefixed_path(&prefix, "samples.tsv")).unwrap();
    let ids = manifest
        .lines()
        .skip(1)
        .map(|line| line.split('\t').nth(1).unwrap().to_string());
    let people: Vec<String> = ids.collect();
    // One axis after the other, behind a header of 32 bytes.
    let scores = fs::read(prefixed_path(&prefix, "hwe_scores.bin")).unwrap();
    let first_axis = scores[32..][..8 * people.len()].chunks_exact(8);
    Ok(Fitted {
        model: serde_json::from_slice(&fs::read(model).unwrap()).unwrap(),
        first_axis: first_axis
            .map(|score| f64::from_le_bytes(score.try_into().unwrap()))
            .collect(),
        people,
    })
}

#[test]
fn a_threshold_out_of_range_is_refused_before_the_input_is_opened() {
    let absent = Path::new("must-not-be-opened.bed");
    for (flag, maf, geno, mind) in [
        (
            "--maf must be a finite value between 0 and 0.5",
            Some(0.6),
            None,
            None,
        ),
        (
            "--geno must be a finite value between 0 and 1",
            None,
            Some(f64::NAN),
            None,
        ),
        (
            "--mind must be a finite value between 0 and 1",
            None,
            None,
            Some(f64::INFINITY),
        ),
    ] {
        let request = FitRequest {
            maf,
            geno,
            mind,
            ..FitRequest::default()
        };
        let error = fit(absent, request).expect_err("a refusal");
        assert_eq!(error.to_string(), flag);
    }
}

/// What `--keep`, `--list`, `--mind`, `--geno` and `--maf` leave, counted here call by call.
/// Without a list, people and variants exactly at each threshold stay.
#[test]
fn every_format_is_filtered_alike() {
    let cohort = with_gaps_and_rare_alleles();
    let dir = tempdir().unwrap();
    let bed = write_plink(&dir, &cohort);
    let vcf = write(&dir, "cohort.vcf", vcf_text(&cohort));
    let two_thirds: Vec<usize> = (0..VARIANTS).filter(|variant| variant % 3 != 1).collect();
    let list = write_list(&dir, "variants.list", &cohort, &two_thirds);
    let first_30: String = (0..30).map(|person| format!("S{person}\n")).collect();
    let keep = write(&dir, "people.keep", first_30);
    let share = |part: usize, whole: usize| part as f64 / whole as f64;

    for (kept, listed) in [(false, false), (true, false), (false, true), (true, true)] {
        for (mind, geno, maf) in [
            (Some(0.12), Some(0.125), Some(0.0625)),
            (Some(0.12), None, None),
            (None, Some(0.125), None),
            (None, None, Some(0.0625)),
        ] {
            let case = format!("{kept} {listed} {mind:?} {geno:?} {maf:?}");
            let mut people: Vec<usize> =
                (0..PEOPLE).filter(|&person| !kept || person < 30).collect();
            let mut variants = if listed {
                two_thirds.clone()
            } else {
                (0..VARIANTS).collect()
            };
            people.retain(|&person| {
                let gaps = variants
                    .iter()
                    .filter(|&&variant| cohort[variant].1[person].is_none());
                mind.is_none_or(|most| share(gaps.count(), variants.len()) <= most)
            });
            let mut frequencies = Vec::new();
            variants.retain(|&variant| {
                let calls: Vec<usize> = people
                    .iter()
                    .filter_map(|&person| cohort[variant].1[person].map(usize::from))
                    .collect();
                let (copies, alleles) = (calls.iter().sum::<usize>(), 2 * calls.len());
                let missing = share(people.len() - calls.len(), people.len());
                let stays = geno.is_none_or(|most| missing <= most)
                    && maf
                        .is_none_or(|least| share(copies.min(alleles - copies), alleles) >= least);
                if stays {
                    frequencies.push(share(copies, alleles));
                }
                stays
            });
            let ids: Vec<String> = people.iter().map(|person| format!("S{person}")).collect();
            for genotypes in [&bed, &vcf] {
                let request = FitRequest {
                    keep: kept.then(|| keep.clone()),
                    variant_list: listed.then(|| list.clone()),
                    mind,
                    geno,
                    maf,
                    ..FitRequest::default()
                };
                let fitted = fit(genotypes, request).expect("a fit");
                assert_eq!(fitted.people, ids, "{case}");
                assert_eq!(fitted.variants(), variants, "{case}");
                let found = fitted.model.scaler().allele_frequencies();
                assert_eq!(found.len(), frequencies.len(), "{case}");
                for (found, expected) in found.iter().zip(&frequencies) {
                    assert!(
                        (found - expected).abs() < 1.0e-12,
                        "{case}: {found}, {expected}"
                    );
                }
            }
        }
    }
}

/// Where the genotypes of a VCF do not fit in memory, every pass reads and filters the file
/// again.
#[test]
fn a_vcf_is_fitted_alike_from_memory_and_from_the_file() {
    let dir = tempdir().unwrap();
    let vcf = write(&dir, "cohort.vcf", vcf_text(&with_gaps_and_rare_alleles()));
    let dataset = GenotypeDataset::open(&vcf, None).unwrap();
    let filters = Filters {
        maf: Some(0.0625),
        geno: Some(0.125),
    };
    let [stored, streamed] = [usize::MAX, 0].map(|budget_bytes| {
        let mut stream = Screened::new(dataset.block_source().unwrap(), filters);
        let options = FitOptions {
            ld: Some(LdConfig {
                window: Some(LdWindow::Sites(5)),
                ..LdConfig::default()
            }),
            allow_unconverged: true,
            ..FitOptions::default()
        };
        fit_stream(&mut stream, 2, options, budget_bytes).expect("a fit")
    });
    assert!(stored.n_variants() < VARIANTS);
    assert_eq!(stored.variant_keys(), streamed.variant_keys());
    let weights = |model: &HwePcaModel| model.ld().expect("LD weights").weights.clone();
    for (a, b) in weights(&stored).iter().zip(&weights(&streamed)) {
        assert!((a - b).abs() < 1.0e-12, "weights {a} and {b}");
    }
    let (a, b) = (stored.singular_values(), streamed.singular_values());
    assert!((a[0] - b[0]).abs() < 1.0e-9 * a[0], "{a:?} and {b:?}");
}

/// `--ld` keeps the same variants and gives them the same weights, whatever the format and
/// wherever the file lies.
#[test]
fn one_data_set_gives_one_ld_model_in_every_format() {
    let cohort = two_populations();
    let dir = tempdir().unwrap();
    let bed = write_plink(&dir, &cohort);
    let vcf = write(&dir, "cohort.vcf", vcf_text(&cohort));
    let (address, _) = serve(vec![("/cohort.vcf", vcf_text(&cohort).into_bytes())], true);
    let remote = PathBuf::from(format!("{address}/cohort.vcf"));
    let every_other: Vec<usize> = (0..VARIANTS).step_by(2).collect();
    let list = write_list(&dir, "every_other.list", &cohort, &every_other);
    for (list, variants) in [(None, VARIANTS), (Some(list), VARIANTS / 2)] {
        let [from_bed, others @ ..] = [&bed, &vcf, &remote].map(|genotypes| {
            let request = FitRequest {
                variant_list: list.clone(),
                ld: Some(LdWindow::BasePairs(50_000)),
                ..FitRequest::default()
            };
            let fitted = fit(genotypes, request).expect("a fit with --ld");
            fitted.model.ld().expect("LD weights").weights.clone()
        });
        assert_eq!(from_bed.len(), variants);
        for other in others {
            assert_eq!(other.len(), variants);
            for (a, b) in from_bed.iter().zip(&other) {
                assert!((a - b).abs() < 1.0e-12, "{a} and {b}");
            }
        }
    }
}

#[test]
fn a_pgen_is_fitted_from_its_packed_rows() {
    let dir = tempdir().unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata");
    for name in ["ld_p.pgen", "ld_p.pvar", "ld_p.psam"] {
        fs::copy(fixtures.join(name), dir.path().join(name)).unwrap();
    }
    let genome_build = Some(GenomeBuild::Grch38);
    let pgen = dir.path().join("ld_p.pgen");
    let dataset = GenotypeDataset::open(&pgen, genome_build).unwrap();
    let mut source = dataset.block_source().unwrap();
    assert!(source.hard_call_packed().is_some());
    let request = FitRequest {
        genome_build,
        ld: Some(LdWindow::BasePairs(1_000)),
        ..FitRequest::default()
    };
    fit(&pgen, request).expect("a PGEN fileset with --ld must fit");
}

#[test]
fn markers_are_evenly_spaced_and_need_an_indexed_file() {
    let cohort = two_populations();
    let dir = tempdir().unwrap();
    let bed = write_plink(&dir, &cohort);
    let vcf = write(&dir, "cohort.vcf", vcf_text(&cohort));
    let every_other: Vec<usize> = (0..VARIANTS).step_by(2).collect();
    let list = write_list(&dir, "every_other.list", &cohort, &every_other);
    for (variant_list, markers, expected) in [
        (None, 80, (0..80).map(|slot| slot * 5 / 2).collect()),
        (None, VARIANTS + 1, (0..VARIANTS).collect()),
        (Some(list), 25, (0..VARIANTS).step_by(8).collect::<Vec<_>>()),
    ] {
        let request = FitRequest {
            variant_list,
            markers: Some(markers),
            ..FitRequest::default()
        };
        let fitted = fit(&bed, request.clone()).expect("a fit");
        assert_eq!(fitted.variants(), expected);
        let error = fit(&vcf, request).expect_err("nothing to space evenly");
        assert!(
            error
                .to_string()
                .contains("--markers needs an indexed genotype source")
        );
    }
}

/// The X variants of a cohort without populations give it a component that is its members'
/// sex. A fit has them only when it is asked for all chromosomes, also where a list names
/// them, and whatever the format.
#[test]
fn x_makes_a_sex_component_only_with_all_chromosomes() {
    let cohort = men_and_women();
    let dir = tempdir().unwrap();
    let bed = write_plink(&dir, &cohort);
    let vcf = write(&dir, "cohort.vcf", vcf_text(&cohort));
    let numbers: Vec<usize> = (0..cohort.len()).collect();
    let everything = write_list(&dir, "everything.list", &cohort, &numbers);
    let only_x = write_list(&dir, "only_x.list", &cohort, &numbers[VARIANTS..]);
    for genotypes in [&bed, &vcf] {
        for variant_list in [None, Some(everything.clone())] {
            for all_chromosomes in [false, true] {
                let request = FitRequest {
                    variant_list: variant_list.clone(),
                    all_chromosomes,
                    ..FitRequest::default()
                };
                let fitted = fit(genotypes, request).expect("a fit");
                let chosen = if all_chromosomes {
                    &numbers[..]
                } else {
                    &numbers[..VARIANTS]
                };
                assert_eq!(fitted.variants(), chosen);
                // Coordinates add up to zero, so this is their correlation with sex.
                let scores = &fitted.first_axis;
                let women: f64 = scores.iter().step_by(2).sum();
                let men: f64 = scores.iter().skip(1).step_by(2).sum();
                let norm = scores.iter().map(|score| score * score).sum::<f64>().sqrt();
                let correlation = (men - women).abs() / (norm * (PEOPLE as f64).sqrt());
                let of_sex = if all_chromosomes { 0.9..1.1 } else { 0.0..0.5 };
                assert!(
                    of_sex.contains(&correlation),
                    "{all_chromosomes}: {correlation}"
                );
            }
        }
        let request = FitRequest {
            variant_list: Some(only_x.clone()),
            ..FitRequest::default()
        };
        let error = fit(genotypes, request).expect_err("a list without autosomal variants");
        assert!(error.to_string().contains("on X, for example"), "{error}");
    }
}

/// A file whose chromosome names are not known is refused by what it calls them, whichever
/// pass over it comes first.
#[test]
fn a_fit_without_autosomes_names_a_chromosome_it_found() {
    let named = |(_, calls): Variant| ("NC_000001.11", calls);
    let cohort: Vec<Variant> = two_populations().into_iter().map(named).collect();
    let dir = tempdir().unwrap();
    let bed = write_plink(&dir, &cohort);
    let vcf = write(&dir, "cohort.vcf", vcf_text(&cohort));
    for genotypes in [bed, vcf] {
        for mind in [None, Some(0.5)] {
            let request = FitRequest {
                mind,
                ..FitRequest::default()
            };
            let error = fit(&genotypes, request)
                .expect_err("no autosomes")
                .to_string();
            assert!(error.contains("on NC_000001.11, for example"), "{error}");
            assert!(error.contains("--all-chromosomes"), "{error}");
        }
        let request = FitRequest {
            all_chromosomes: true,
            ..FitRequest::default()
        };
        fit(&genotypes, request).expect("all chromosomes");
    }
}

/// `gnomon fit` and `gnomon project` refuse a read-only input directory before any pass over
/// the genotypes when their results would go beside the inputs, and succeed when given a
/// location of their own.
#[cfg(unix)]
#[test]
fn a_read_only_default_location_is_refused_and_an_own_one_accepted() {
    use std::os::unix::fs::PermissionsExt;
    let (inputs, elsewhere) = (tempdir().unwrap(), tempdir().unwrap());
    let bed = write_plink(&inputs, &two_populations());
    let set_mode = |mode| {
        fs::set_permissions(inputs.path(), fs::Permissions::from_mode(mode)).unwrap();
    };
    let fit_into = |output_prefix: Option<PathBuf>| {
        run_fit(&FitRequest {
            genotype_path: bed.clone(),
            output_prefix,
            components: 2,
            allow_unconverged: true,
            ..FitRequest::default()
        })
    };
    let project_into = |scores_path: Option<PathBuf>| {
        run_project(&ProjectRequest {
            genotype_path: bed.clone(),
            scores_path,
            ..ProjectRequest::default()
        })
    };
    // A model beside the inputs, where `gnomon project` looks by default.
    fit_into(None).expect("a fit into the writable input directory");

    set_mode(0o555);
    let refusals = [fit_into(None).err(), project_into(None).err()];
    let own_fit = fit_into(Some(elsewhere.path().join("results/fit")));
    let own_scores = project_into(Some(elsewhere.path().join("results/scores.bin")));
    set_mode(0o755);

    own_fit.expect("a fit with --out on read-only inputs");
    own_scores.expect("a projection to an explicit path on read-only inputs");
    // Permission bits do not bind root, so there is nothing to observe.
    if refusals.iter().all(Option::is_none) {
        return;
    }
    for refusal in refusals {
        let message = match refusal {
            Some(MapDriverError::Io(error)) => error.to_string(),
            other => panic!("expected a refusal, got {other:?}"),
        };
        assert!(message.contains("cannot write"), "{message}");
        assert!(message.contains("--out PREFIX"), "{message}");
    }
}

fn should_skip_remote_variant_test() -> bool {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let opened = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None);
        let _ = tx.send(opened.map(|_| ()).map_err(|err| err.to_string()));
    });
    match rx.recv_timeout(Duration::from_secs(20)) {
        Ok(Ok(())) => false,
        Ok(Err(err)) => {
            eprintln!("Skipping remote HGDP test due remote source error: {err}");
            true
        }
        Err(_) => {
            eprintln!("Skipping remote HGDP test: timed out while opening remote source");
            true
        }
    }
}

const HGDP_CHR20_BCF: &str = "gs://gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2/\
     hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5.bcf";

/// For the first variants of a remote file no more than a tenth of it is read.
#[test]
fn the_first_variants_of_a_remote_bcf_are_read() -> Result<(), Box<dyn Error>> {
    const COUNT: usize = 128;
    if should_skip_remote_variant_test() {
        return Ok(());
    }
    let dataset = GenotypeDataset::open(Path::new(HGDP_CHR20_BCF), None)?;
    let people = dataset.n_samples();
    let mut source = dataset.block_source()?;
    let (mut keys, mut copies) = (Vec::new(), vec![0.0; people * COUNT]);
    while keys.len() < COUNT {
        let filled =
            source.next_block_into(COUNT - keys.len(), &mut copies[people * keys.len()..])?;
        if filled == 0 {
            break;
        }
        keys.extend_from_slice(source.block_variant_keys().ok_or("a block without keys")?);
    }
    let (read, whole) = source.progress_bytes().ok_or("a file without progress")?;
    let whole = whole.ok_or("a remote file of unknown length")?;
    assert!(
        0 < read && read < whole / 10,
        "{read} of {whole} bytes read"
    );
    assert_eq!(keys.len(), COUNT);
    assert!(keys.iter().all(|key| key.chromosome == "20"), "{keys:?}");
    assert!(
        keys.windows(2)
            .all(|pair| pair[0].position <= pair[1].position),
        "{keys:?}"
    );
    assert!(
        copies
            .iter()
            .all(|copies| copies.is_nan() || [0.0, 1.0, 2.0].contains(copies))
    );
    assert!(
        copies.iter().any(|copies| *copies > 0.0),
        "nobody has an ALT"
    );
    Ok(())
}
