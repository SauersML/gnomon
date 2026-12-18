//! VCF and BCF files as a fit reads them, through [`crate::calls`].
//!
//! A variant is one ALT of a record, and a record without an ALT holds none. Which variants a file has
//! is known once it has been read, so what a fit leaves out goes in every pass anew. Where a list names
//! the places, only the parts of the files that hold them are read, by an index or by the places that an
//! earlier pass kept.

use super::genotypes::{Blocks, ChosenPeople, TakeBlock, VariantBlockSource, packed_counts};
use super::io::SampleRecord;
use super::model::HwePcaError;
use super::progress::StageProgress;
use super::store::unpack_people;
use super::variant_filter::{Filters, VariantFilter, VariantKey, sum_and_count};
use crate::calls::{CallSource, Calls, Chrom, Positions, SiteBatch, Unit, VariantCalls};
use crate::pipeline_error::PipelineError;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Bytes a batch of calls holds.
const BATCH_BYTES: usize = 16 << 20;

/// A VCF or BCF file, or a directory of them that hold the same people.
pub struct VcfLikeDataset {
    input_path: PathBuf,
    samples: Vec<SampleRecord>,
    /// The files, with where their records lie once a pass over all of them has kept that.
    calls: Mutex<VariantCalls>,
    /// How many variants lie on each chromosome, once a pass has counted them.
    counted: OnceLock<Vec<(Chrom, usize)>>,
}

impl VcfLikeDataset {
    pub fn open(path: &Path) -> Result<Self, PipelineError> {
        let calls = VariantCalls::open(path)?;
        let sample = |name: &String| SampleRecord {
            family_id: name.clone(),
            individual_id: name.clone(),
            paternal_id: "0".to_string(),
            maternal_id: "0".to_string(),
            sex: "0".to_string(),
            phenotype: "-9".to_string(),
        };
        Ok(Self {
            input_path: path.to_path_buf(),
            samples: calls.samples().iter().map(|person| sample(&person.iid)).collect(),
            calls: Mutex::new(calls),
            counted: OnceLock::new(),
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    /// How many variants the files hold, or 0 where no pass has counted them.
    pub fn n_variants(&self) -> usize {
        self.chromosomes().iter().map(|(_, count)| count).sum()
    }

    /// How many variants lie on each chromosome, once a pass has counted them.
    pub(crate) fn chromosomes(&self) -> &[(Chrom, usize)] {
        self.counted.get().map_or(&[], Vec::as_slice)
    }

    pub fn input_path(&self) -> &Path {
        &self.input_path
    }

    /// The first variant at each place that `list` names, or without a list every variant, of
    /// chromosomes 1 to 22 alone if `autosomes_only`.
    pub(super) fn stream(
        &self,
        list: Option<&VariantFilter>,
        autosomes_only: bool,
    ) -> VariantStream<'_> {
        VariantStream {
            dataset: self,
            people: None,
            wanted: list.map(VariantFilter::positions),
            autosomes_only,
            filters: Filters::default(),
            keys: None,
            expected: list.map(VariantFilter::requested_unique),
            matched: 0,
        }
    }
}

/// The variants of a [`VcfLikeDataset`] that a fit uses, in blocks.
pub(crate) struct VariantStream<'d> {
    dataset: &'d VcfLikeDataset,
    people: Option<ChosenPeople>,
    /// The places whose first variants it gives, instead of every variant.
    wanted: Option<Positions>,
    autosomes_only: bool,
    /// What the calls of a variant have to be like.
    pub filters: Filters,
    /// The keys of the variants it gives, which a pass adds where somebody has put a list here.
    pub keys: Option<Vec<VariantKey>>,
    /// How many variants a pass gives: as many as the last whole one gave, or at first the places of a list.
    expected: Option<usize>,
    /// At how many of the wanted places the last whole pass found a variant.
    pub matched: usize,
}

impl VariantStream<'_> {
    /// Gives the calls of the people numbered `people`, which ascend, and nobody else's.
    pub fn choose_people(&mut self, people: &[usize]) {
        self.people = Some(ChosenPeople::new(people.to_vec(), self.dataset.samples.len().div_ceil(4)));
    }
}

impl VariantBlockSource for VariantStream<'_> {
    fn n_samples(&self) -> usize {
        self.people.as_ref().map_or(self.dataset.samples.len(), |people| people.numbers().len())
    }

    fn n_variants(&self) -> usize {
        self.expected.unwrap_or(0)
    }

    fn for_each_block(
        &mut self,
        width: usize,
        progress: &StageProgress,
        take: TakeBlock<'_>,
    ) -> Result<usize, HwePcaError> {
        let mut calls = self.dataset.calls.lock().expect("no pass panics with the files").clone();
        let unit = digits_per_copy(calls.unit());
        let samples = self.n_samples();
        let mut blocks = Blocks::new(samples, width, progress, Some(calls.progress()), take)?;
        let mut counted: Vec<(Chrom, usize)> = Vec::new();
        let mut matched = 0;
        let mut stopped = None;
        let read = calls.for_each_batch(self.wanted.as_ref(), BATCH_BYTES, &mut |batch| {
            let mut rows: Vec<usize> = (0..batch.len()).filter(|&row| batch.alleles.get(row).1 != ".").collect();
            if self.wanted.is_some() {
                // The rows of a position are all in one batch.
                rows.dedup_by_key(|row| batch.pos[*row]);
                matched += rows.len();
            } else {
                match counted.last_mut() {
                    Some((chrom, count)) if *chrom == batch.chrom => *count += rows.len(),
                    _ => counted.push((batch.chrom.clone(), rows.len())),
                }
                if self.autosomes_only && !batch.chrom.is_autosome() {
                    return Ok(());
                }
            }
            let people = self.people.as_ref();
            if !self.filters.keep_everything() {
                let stays = |&row: &usize| {
                    let (copies, calls) = counts_of(&batch, row, unit, people, samples);
                    self.filters.keep(copies, calls, samples)
                };
                rows = rows.into_par_iter().filter(stays).collect();
            }
            if let Some(keys) = &mut self.keys {
                keys.extend(rows.iter().map(|&row| {
                    let (first, second) = batch.alleles.get(row);
                    VariantKey::new_with_alleles(&batch.chrom.to_string(), batch.pos[row].into(), first, second)
                }));
            }
            let added = blocks.add(rows.len(), |at, copies| write_copies(&batch, rows[at], unit, people, copies));
            added.map_err(|error| {
                stopped = Some(error);
                PipelineError::Compute("the pass was given up".to_string())
            })
        });
        if let Some(error) = stopped {
            return Err(error);
        }
        read.map_err(HwePcaError::from_source)?;
        if self.wanted.is_none() {
            *self.dataset.calls.lock().expect("no pass panics with the files") = calls;
            self.dataset.counted.get_or_init(|| counted);
        }
        let given = blocks.finish()?;
        (self.expected, self.matched) = (Some(given), matched);
        Ok(given)
    }
}

/// How many copies people have together at a row of a batch, and how many of them have a call.
fn counts_of(
    batch: &SiteBatch<'_>,
    row: usize,
    unit: f64,
    people: Option<&ChosenPeople>,
    samples: usize,
) -> (f64, usize) {
    if let Calls::Hard { bytes, stride } = &batch.calls {
        // Behind the codes of the last person a row may be padded.
        let codes = &bytes[row * stride..][..people.map_or(samples.div_ceil(4), |people| people.masks().len())];
        let [none, one, two] = packed_counts(codes, people, samples).expect("a row holds everyone");
        return ((one + 2 * two) as f64, none + one + two);
    }
    let mut copies = vec![0.0; samples];
    write_copies(batch, row, unit, people, &mut copies);
    sum_and_count(&copies)
}

/// How many digits of a dosage in `unit` are one copy.
pub(super) fn digits_per_copy(unit: Unit) -> f64 {
    match unit {
        Unit::Decimal(places) => 10f64.powi(places.into()),
        Unit::Binary(places) => 2f64.powi(places.into()),
    }
}

/// Writes the copies that `people`, or everyone, have of the second allele of `row`. `unit` digits of a
/// dosage are one copy.
pub(super) fn write_copies(
    batch: &SiteBatch<'_>,
    row: usize,
    unit: f64,
    people: Option<&ChosenPeople>,
    copies: &mut [f64],
) {
    match &batch.calls {
        Calls::Hard { bytes, stride } => unpack_people(&bytes[row * stride..][..*stride], people, copies),
        Calls::Dosed { digits } => {
            let everyone = digits.len() / batch.len();
            let digits = &digits[row * everyone..][..everyone];
            let of = |digits: i32| if digits == i32::MIN { f64::NAN } else { f64::from(digits) / unit };
            match people {
                None => copies.iter_mut().zip(digits).for_each(|(copies, &digits)| *copies = of(digits)),
                Some(people) => {
                    let theirs = people.numbers().iter().map(|&person| digits[person]);
                    copies.iter_mut().zip(theirs).for_each(|(copies, digits)| *copies = of(digits));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::written::write_vcf_and_bcf;
    use crate::map::testing::silent;
    use crate::reader::bgzf::{EOF_BLOCK, compress};
    use std::fs;
    use std::io::Write;

    const FORMATS: &str = "##contig=<ID=1>\n##contig=<ID=2>\n##contig=<ID=X>\n\
        ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
        ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n\
        ##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype probabilities\">\n\
        ##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n\
        ##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Imputation quality\">\n\
        ##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed\">\n";

    /// A VCF of `people` with `records`, each from its chromosome to its last call.
    fn vcf(people: usize, records: &str) -> String {
        let names: String = (0..people).map(|person| format!("\tS{person}")).collect();
        format!("##fileformat=VCFv4.2\n{FORMATS}#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT{names}\n{records}")
    }

    fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, text).expect("write a VCF");
        path
    }

    /// The files of `text` as a VCF and as a BCF.
    fn both(dir: &Path, stem: &str, text: &str) -> [PathBuf; 2] {
        write_vcf_and_bcf(dir, stem, text).into()
    }

    fn key(position: u64, first: &str, second: &str) -> VariantKey {
        VariantKey::new_with_alleles("1", position, first, second)
    }

    /// A list that names these places.
    fn list(places: &[(&str, u64)]) -> VariantFilter {
        let mut file = tempfile::NamedTempFile::new().expect("a list");
        for (chrom, position) in places {
            writeln!(file, "chr{chrom} {position}").expect("write a list");
        }
        VariantFilter::from_file(file.path()).expect("a list")
    }

    /// The variants a pass gives in blocks of `width`, each with its key.
    fn drain(stream: &mut VariantStream<'_>, width: usize) -> Vec<(VariantKey, Vec<f64>)> {
        let people = stream.n_samples();
        stream.keys = Some(Vec::new());
        let mut copies: Vec<Vec<f64>> = Vec::new();
        let given = stream.for_each_block(width, &silent(), &mut |first, block| {
            assert_eq!((first, first % width), (copies.len(), 0));
            copies.extend(block.chunks_exact(people).map(<[f64]>::to_vec));
            Ok(())
        });
        let keys = stream.keys.take().expect("the keys");
        assert_eq!((given.expect("a pass"), stream.n_variants()), (keys.len(), keys.len()));
        assert_eq!(copies.len(), keys.len());
        keys.into_iter().zip(copies).collect()
    }

    /// Ends a pass at its first block.
    fn give_up(stream: &mut VariantStream<'_>) {
        let mut blocks = 0;
        let ended = stream.for_each_block(1, &silent(), &mut |_, _| {
            blocks += 1;
            Err(HwePcaError::InvalidInput("enough"))
        });
        assert_eq!((ended.expect_err("given up").to_string().as_str(), blocks), ("enough", 1));
    }

    fn open(path: &Path) -> VcfLikeDataset {
        VcfLikeDataset::open(path).expect("open")
    }

    fn read(path: &Path) -> Vec<(VariantKey, Vec<f64>)> {
        drain(&mut open(path).stream(None, false), 2)
    }

    /// What is wrong with a file, by a pass over it.
    fn refusal(path: &Path) -> String {
        let dataset = open(path);
        let ended = dataset.stream(None, false).for_each_block(8, &silent(), &mut |_, _| Ok(()));
        ended.expect_err("a refusal").to_string()
    }

    /// Whether these are the same copies, of which a missing one is `NaN`.
    fn alike(given: &[f64], expected: &[f64]) -> bool {
        let same = |(given, expected): (&f64, &f64)| given == expected || (given.is_nan() && expected.is_nan());
        given.len() == expected.len() && given.iter().zip(expected).all(same)
    }

    fn assert_copies(given: &[(VariantKey, Vec<f64>)], expected: &[&[f64]]) {
        assert_eq!(given.len(), expected.len());
        for ((key, given), expected) in given.iter().zip(expected) {
            assert!(alike(given, expected), "{key:?}: {given:?}, not {expected:?}");
        }
    }

    /// Some of the people have the copies that they have among everyone.
    #[test]
    fn chosen_people_keep_their_copies() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, records) in [
            ("calls", "1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t./.\t1/1\t0/0\n1\t200\t.\tC\tT\t.\t.\t.\tGT\t1/1\t0/1\t0/0\t./.\n"),
            ("dosages", "1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.5\t.\t1.25\t2\n1\t200\t.\tC\tT\t.\t.\t.\tDS\t0\t0.75\t1\t.\n"),
        ] {
            let path = write(dir.path(), &format!("{name}.vcf"), &vcf(4, records));
            let dataset = open(&path);
            let mut stream = dataset.stream(None, false);
            let everyone = drain(&mut stream, 2);
            stream.choose_people(&[0, 1, 3]);
            let chosen = drain(&mut stream, 2);
            assert_eq!(chosen.len(), 2);
            for ((key, copies), (whole, all)) in chosen.iter().zip(&everyone) {
                assert_eq!(key, whole);
                assert!(alike(copies, &[all[0], all[1], all[3]]), "{key:?}: {copies:?} of {all:?}");
            }
        }
    }

    /// Every ALT counts its own copies, by the GT, the DS or the GP, and a person of one allele
    /// counts twice, as in a `.bed`: so a man's X reads alike in both.
    #[test]
    fn each_alt_counts_its_own_copies() {
        let nan = f64::NAN;
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, records, expected) in [
            ("calls", "1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t0/1\t0/2\t1/2\n", vec![&[1.0, 0.0, 1.0][..], &[0.0, 1.0, 1.0]]),
            ("dosages", "1\t100\t.\tA\tG,T\t.\t.\t.\tGT:DS\t0/0:1.5,0.1\t0/0:0.2,1.6\t0/0:0.7,0.8\n", vec![&[1.5, 0.2, 0.7], &[0.1, 1.6, 0.8]]),
            ("dosages_alone", "1\t100\t.\tA\tG,T\t.\t.\t.\tDS\t1.25,0.25\t0.5,1.5\t.,.\n", vec![&[1.25, 0.5, nan], &[0.25, 1.5, nan]]),
            ("probabilities", "1\t100\t.\tA\tG,T\t.\t.\t.\tGP\t0,1,0,0,0,0\t0,0,0,1,0,0\t0,0,0,0,1,0\n", vec![&[1.0, 0.0, 1.0], &[0.0, 1.0, 1.0]]),
            (
                "haploid",
                "X\t3000000\t.\tA\tG\t.\t.\t.\tGT\t1\t0\t0/1\nX\t3000100\t.\tA\tG\t.\t.\t.\tGT:DS\t1:1\t0:0.25\t.:.\n",
                vec![&[2.0, 0.0, 1.0], &[2.0, 0.5, nan]],
            ),
            // Joint calling writes 0/0 for someone without reads, who would count as having the reference.
            (
                "without_reads",
                "1\t100\t.\tA\tG\t.\t.\t.\tGT:DP\t0/0:0\t0/0:3\t0/1:0\n1\t200\t.\tA\tG\t.\t.\t.\tGT:DS:DP\t0/0:0.25:0\t0/0:.:0\t1/1:.:4\n",
                vec![&[nan, 0.0, 1.0], &[0.25, nan, 2.0]],
            ),
            // A GP is not read beside a DS, so it may hold phred scores there. Zeros alone are
            // someone without data, as files made from Oxford's have it, whatever the GT beside them.
            (
                "probabilities_beside",
                "1\t100\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/1:0.75:35,0.0014,40\t0/0:0:0,30,60\t0/1:.:0.25,0.25,0.5\n\
                 1\t200\t.\tA\tG\t.\t.\t.\tGT:GP\t0/0:0,0,0\t0/1:0,0,0\t0/1:.\n",
                vec![&[0.75, 0.0, 1.25], &[nan, nan, 1.0]],
            ),
            // A record without an ALT holds no variant.
            ("one_allele", "1\t100\t.\tA\t.\t.\t.\t.\tGT\t0/0\t0/0\t0/0\n1\t200\t.\tA\tG\t.\t.\t.\tGT\t./.\t0/1\t1|1\n", vec![&[nan, 1.0, 2.0]]),
        ] {
            for path in both(dir.path(), name, &vcf(3, records)) {
                assert_copies(&read(&path), &expected);
            }
        }
    }

    /// VCF 4.2 and older define GP as phred-scaled, where 0 is the certain genotype and the others have
    /// scores such as 40. Counted as probabilities, these would be copies.
    #[test]
    fn a_gp_of_phred_scores_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, calls, problem) in [
            ("phred", "0/1:35,0.0014,40\t0/0:0,30,60", "a GP value is more than 1"),
            ("negative", "0/0:1,0,0\t0/1:-0.5,1,0.5", "not a dosage"),
        ] {
            for path in both(dir.path(), name, &vcf(2, &format!("1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t{calls}\n"))) {
                let refused = refusal(&path);
                assert!(refused.contains("1:100") && refused.contains(problem), "{refused}");
            }
        }
    }

    /// Where the header calls GP phred-scaled, a person counts by their DS or GT, as if there were no GP.
    #[test]
    fn a_gp_that_the_header_calls_phred_scaled_is_not_counted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let records = "1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:35,0.0014,40\t0/0:0,30,60\t1/1:60,3,0\n\
                       1\t200\t.\tA\tG\t.\t.\t.\tGT:DS:GP\t0/1:0.75:35,0,40\t0/1:.:35,0,40\t./.:.:0,3,30\n";
        let text = vcf(3, records).replace("Genotype probabilities", "Phred-scaled posterior probabilities for genotypes");
        for path in both(dir.path(), "phred", &text) {
            assert_copies(&read(&path), &[&[1.0, 0.0, 2.0], &[0.75, 1.0, f64::NAN]]);
        }
    }

    /// Imputation INFO (DR2, R2, INFO, the IMP flag) is a statistic of the batch a record was
    /// imputed in, so it must not change what a source gives.
    #[test]
    fn copies_do_not_depend_on_imputation_info() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = |infos: [&str; 3]| {
            let [first, second, third] = infos;
            vcf(1, &format!("1\t100\t.\tA\tG,T\t.\tPASS\t{first}\tGT\t1/2\n1\t200\t.\tA\tC\t.\tPASS\t{second}\tGT\t0/1\n1\t300\t.\tA\tG\t.\tPASS\t{third}\tGT\t1/1\n"))
        };
        let annotated = write(dir.path(), "a.vcf", &text(["DR2=0.25,0.75", "IMP", "DR2=0"]));
        let bare = write(dir.path(), "b.vcf", &text(["."; 3]));
        let expected = [(key(100, "A", "G"), 1.0), (key(100, "A", "T"), 1.0), (key(200, "A", "C"), 1.0), (key(300, "A", "G"), 2.0)]
            .map(|(key, copies)| (key, vec![copies]));
        for path in [annotated, bare] {
            assert_eq!(read(&path), expected);
        }
    }

    /// A list takes the first variant at each of its places, and the last whole pass tells how many it found.
    #[test]
    fn a_list_takes_the_first_variant_at_each_place() {
        let dir = tempfile::tempdir().expect("tempdir");
        let records = "1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t0/2\n1\t200\t.\tT\tC\t.\t.\t.\tGT\t1/1\n1\t200\t.\tT\tG\t.\t.\t.\tGT\t0/1\n1\t300\t.\tG\tC\t.\t.\t.\tGT\t0/1\n";
        let dataset = open(&write(dir.path(), "keys.vcf", &vcf(1, records)));
        let expected = [(key(100, "A", "G"), vec![0.0]), (key(200, "T", "C"), vec![2.0])];
        let mut stream = dataset.stream(Some(&list(&[("1", 100), ("1", 200), ("1", 400)])), false);
        assert_eq!(stream.n_variants(), 3);
        for _ in 0..2 {
            give_up(&mut stream);
            assert_eq!(drain(&mut stream, 10), expected);
            assert_eq!((stream.matched, dataset.n_variants()), (2, 0));
        }
    }

    /// A list, a filter and any width of the blocks give parts of the whole, also after a pass that was given
    /// up and once an earlier pass has kept where the records lie.
    #[test]
    fn a_part_is_the_same_part_of_the_whole() {
        const PEOPLE: usize = 9;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 33) as usize % below
        };
        let (mut records, mut keys) = (String::new(), Vec::new());
        for chrom in ["1", "2", "X"] {
            let mut position = 100;
            for _ in 0..3_000 {
                position += [0, 1, 400][draw(3)];
                let alts = ["G", "T", ".", "G,T", "C,G,T"][draw(5)];
                records.push_str(&format!("{chrom}\t{position}\t.\tA\t{alts}\t.\t.\t.\tDP:GT"));
                let most = if alts == "." { 1 } else { 1 + alts.split(',').count() };
                for _ in 0..PEOPLE {
                    records.push_str(&format!("\t{}:{}/{}", draw(9), draw(most), draw(most)));
                }
                records.push('\n');
                let alts = alts.split(',').filter(|alt| *alt != ".");
                keys.extend(alts.map(|alt| VariantKey::new_with_alleles(chrom, position, "A", alt)));
            }
        }
        let dir = tempfile::tempdir().expect("tempdir");
        for path in both(dir.path(), "cohort", &vcf(PEOPLE, &records)) {
            let dataset = open(&path);
            let same = |stream: &mut VariantStream<'_>, expected: &[(VariantKey, Vec<f64>)]| {
                for width in [1, 7, 5_000] {
                    let given = drain(stream, width);
                    assert!(given.iter().map(|(key, _)| key).eq(expected.iter().map(|(key, _)| key)));
                    let copies = given.iter().zip(expected).all(|((_, given), (_, expected))| alike(given, expected));
                    assert!(copies, "{width} at a time");
                    give_up(stream);
                }
            };
            // A list is read before a pass has kept any places, and once more after it.
            let whole = read(&path);
            assert!(whole.iter().map(|(key, _)| key).eq(&keys));
            for _ in 0..2 {
                for step in [2, 97] {
                    let mut part = whole.clone();
                    part.dedup_by(|(a, _), (b, _)| (&a.chromosome, a.position) == (&b.chromosome, b.position));
                    part = part.into_iter().skip(step / 2).step_by(step).collect();
                    let places: Vec<(&str, u64)> = part.iter().map(|(key, _)| (&*key.chromosome, key.position)).collect();
                    let mut stream = dataset.stream(Some(&list(&places)), false);
                    same(&mut stream, &part);
                    assert_eq!(stream.matched, places.len());
                }
                same(&mut dataset.stream(None, false), &whole);
                assert_eq!(dataset.n_variants(), keys.len());
            }
            let mut common = dataset.stream(None, true);
            common.filters.maf = Some(0.3);
            let stays = |(key, copies): &&(VariantKey, Vec<f64>)| {
                let (copies, calls) = sum_and_count(copies);
                let frequency = copies / (2 * calls) as f64;
                key.chromosome != "X" && frequency.min(1.0 - frequency) >= 0.3
            };
            let part: Vec<_> = whole.iter().filter(stays).cloned().collect();
            assert!(!part.is_empty());
            same(&mut common, &part);
        }
    }

    /// A folder with a part that is cut between two blocks, or inside the header of one, is refused
    /// by that part's name, wherever it stands.
    #[test]
    fn a_folder_with_a_part_cut_between_two_blocks_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let parts = ["1", "2", "X"].map(|chrom| {
            let text = vcf(1, &format!("{chrom}\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n"));
            (format!("chr{chrom}.vcf.gz"), compress(text.as_bytes(), 1 << 15))
        });
        for (name, whole) in &parts {
            fs::write(dir.path().join(name), whole).expect("write a part");
        }
        assert_eq!(read(dir.path()).len(), parts.len());
        for (name, whole) in &parts {
            let last = whole.len() - EOF_BLOCK.len();
            for cut in [last, last + 1, last + 17] {
                fs::write(dir.path().join(name), &whole[..cut]).expect("write a cut part");
                let refused = refusal(dir.path());
                assert!(refused.contains(name.as_str()), "{cut}: {refused}");
            }
            fs::write(dir.path().join(name), whole).expect("write a part");
        }
    }

    #[test]
    fn what_cannot_be_read_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, records, parts) in [
            ("unsorted.vcf", "1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/1\n1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n", ["200", "100"]),
            ("calls.vcf", "1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/x\n", ["1:200", "0/x"]),
        ] {
            let refused = refusal(&write(dir.path(), name, &vcf(1, records)));
            assert!(refused.contains(name) && parts.iter().all(|part| refused.contains(part)), "{refused}");
        }
    }
}
