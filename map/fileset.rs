//! PLINK 1 and PLINK 2 filesets as a fit reads them, through [`crate::calls`].
//!
//! A variant is a line of a `.bim`, or one ALT of a `.pvar` record. Its dosages count the second of its
//! key's alleles, which for a `.pvar` is the REF. The fit works on packed rows: those of one local `.bed`
//! where they lie, and others from memory, downloaded or decoded once. Only rows that do not fit there, or
//! that hold dosages, are read again in each pass, a block at a time.

use super::genotypes::{Blocks, ChosenPeople, HardCallPacked, TakeBlock, VariantBlockSource};
use super::io::SampleRecord;
use super::model::HwePcaError;
use super::progress::StageProgress;
use super::store::{scale_people, unpack_people};
use super::variant_filter::{VariantFilter, VariantKey};
use crate::calls::{NumberedRows, RowCalls};
use crate::pipeline_error::PipelineError;
use crate::psam;
use crate::text::open_text_source;
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// What a dosage of a `.pgen` is counted in.
const DIGITS_PER_COPY: f64 = 16_384.0;

/// One cohort in PLINK 1 filesets, or in PLINK 2 ones.
pub struct FilesetDataset {
    input_path: PathBuf,
    samples: Vec<SampleRecord>,
    rows: NumberedRows,
}

/// `prefix` with `.extension` after it, whatever dots it holds.
fn member(prefix: &Path, extension: &str) -> PathBuf {
    PathBuf::from(format!("{}.{extension}", prefix.display()))
}

impl FilesetDataset {
    /// Opens the PLINK 1 filesets at `prefixes`, which are those of a `directory` or a single one.
    pub(super) fn of_beds(prefixes: &[PathBuf], directory: Option<&Path>) -> Result<Self, PipelineError> {
        let rows = NumberedRows::of_beds(prefixes)?;
        Ok(Self {
            input_path: directory.map_or_else(|| member(&prefixes[0], "bed"), Path::to_path_buf),
            samples: read_fam(&member(&prefixes[0], "fam"))?,
            rows,
        })
    }

    /// Opens the PLINK 2 filesets at `prefixes`, which are those of a `directory` or a single one.
    pub(super) fn of_pgens(prefixes: &[PathBuf], directory: Option<&Path>) -> Result<Self, PipelineError> {
        let rows = NumberedRows::of_pgens(prefixes)?;
        Ok(Self {
            input_path: directory.map_or_else(|| member(&prefixes[0], "pgen"), Path::to_path_buf),
            samples: read_psam(&member(&prefixes[0], "psam"))?,
            rows,
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    pub fn n_variants(&self) -> usize {
        self.rows.len()
    }

    pub fn input_path(&self) -> &Path {
        &self.input_path
    }

    fn key(&self, row: usize) -> VariantKey {
        let site = self.rows.site(row);
        VariantKey::new_with_alleles(&site.chrom.to_string(), site.pos.into(), site.alleles.0, site.alleles.1)
    }

    /// The keys of the variants numbered `rows`.
    pub fn keys(&self, rows: &[usize]) -> Vec<VariantKey> {
        rows.par_iter().map(|&row| self.key(row)).collect()
    }

    /// The numbers of the variants that a list names: the first at each of its places.
    pub fn listed(&self, list: &VariantFilter) -> Vec<usize> {
        let mut found = HashSet::new();
        let mut first_there = |row: &usize| list.place_of(&self.key(*row)).is_some_and(|place| found.insert(place));
        (0..self.rows.len()).filter(|row| first_there(row)).collect()
    }

    /// The calls of the people numbered `people`, which ascend, or of everyone, at the variants numbered
    /// `variants`.
    pub(super) fn source(&self, variants: Vec<usize>, people: Option<&[usize]>) -> FilesetBlockSource<'_> {
        let (_, free) = crate::memory::memory_bytes();
        let stride = self.rows.stride();
        let fits = variants.len() as u64 * stride as u64 <= free / 4;
        FilesetBlockSource {
            rows: &self.rows,
            people: people.map(|people| ChosenPeople::new(people.to_vec(), stride)),
            packs: fits && !variants.iter().any(|&row| self.rows.holds_dosages(row)),
            selection: Some(variants).filter(|variants| !variants.iter().copied().eq(0..self.rows.len())),
            held: None,
        }
    }
}

/// The people that a `.fam` lists, by its six columns.
fn read_fam(path: &Path) -> Result<Vec<SampleRecord>, PipelineError> {
    let mut lines = open_text_source(path)?;
    let mut people = Vec::new();
    let mut number = 0usize;
    while let Some(line) = lines.next_line()? {
        number += 1;
        let refused = |problem: &str| PipelineError::Io(format!("'{}': line {number}: {problem}", path.display()));
        let line = std::str::from_utf8(line).map_err(|err| refused(&err.to_string()))?;
        let fields: Vec<&str> = line.split_whitespace().take(6).collect();
        match fields[..] {
            [] => {}
            [family, individual, paternal, maternal, sex, phenotype] => people.push(SampleRecord {
                family_id: family.to_string(),
                individual_id: individual.to_string(),
                paternal_id: paternal.to_string(),
                maternal_id: maternal.to_string(),
                sex: sex.to_string(),
                phenotype: phenotype.to_string(),
            }),
            _ => return Err(refused("it has fewer than the six columns of a .fam")),
        }
    }
    Ok(people)
}

/// The people that a `.psam` lists, as the columns of a `.fam`.
fn read_psam(path: &Path) -> Result<Vec<SampleRecord>, PipelineError> {
    let people = psam::read(path)?;
    Ok(people
        .into_iter()
        .map(|person| SampleRecord {
            family_id: person.fid,
            individual_id: person.iid,
            paternal_id: person.pat,
            maternal_id: person.mat,
            sex: person.sex,
            phenotype: person.phenotype,
        })
        .collect())
}

/// The variants of a [`FilesetDataset`] that a fit uses, in blocks.
pub(crate) struct FilesetBlockSource<'d> {
    rows: &'d NumberedRows,
    /// The numbers of the rows it gives, or `None` for every row.
    selection: Option<Vec<usize>>,
    /// The people it gives, or `None` for everyone.
    people: Option<ChosenPeople>,
    /// Whether the rows it gives are hard calls, and take at most a quarter of the memory that was free.
    packs: bool,
    held: Option<HeldRows>,
}

/// The rows that a source gives, in memory. Those that are neighbours in the files are neighbours here,
/// and others have an unused slot between them: a kernel finds the runs of rows that it would find in a
/// mapped `.bed`, and so adds in the same order.
struct HeldRows {
    codes: Vec<u8>,
    /// The slot of each row it gives.
    slots: Vec<usize>,
}

/// Packed rows: their codes, how many rows those are, and which of them each variant is, or `None` where
/// they are the variants one after the other.
type PackedRows<'s> = (&'s [u8], usize, Option<&'s [usize]>);

impl FilesetBlockSource<'_> {
    /// The number of the row that is variant `at`.
    fn row(&self, at: usize) -> usize {
        self.selection.as_ref().map_or(at, |selection| selection[at])
    }

    /// Reads the rows it gives into memory, unless a mapped file holds them or they are not to be packed.
    fn hold(&mut self) -> Result<(), PipelineError> {
        if self.held.is_some() || !self.packs || self.rows.mapped().is_some() {
            return Ok(());
        }
        let rows: Vec<usize> = (0..self.n_variants()).map(|at| self.row(at)).collect();
        let mut slots = Vec::with_capacity(rows.len());
        let mut slot = 0;
        for (at, &row) in rows.iter().enumerate() {
            if at > 0 {
                slot += if row == rows[at - 1] + 1 { 1 } else { 2 };
            }
            slots.push(slot);
        }
        let stride = self.rows.stride();
        let mut codes = vec![0u8; (slot + 1) * stride];
        self.rows.read(&rows, &mut codes[..rows.len() * stride])?;
        // No slot lies ahead of its row's place among the rows, so from the last on none is overwritten.
        for (at, &slot) in slots.iter().enumerate().rev().take_while(|&(at, &slot)| slot > at) {
            codes.copy_within(at * stride..(at + 1) * stride, slot * stride);
        }
        self.held = Some(HeldRows { codes, slots });
        Ok(())
    }

    fn packed(&self) -> Option<PackedRows<'_>> {
        if let Some(codes) = self.rows.mapped() {
            return Some((codes, self.rows.len(), self.selection.as_deref()));
        }
        let held = self.held.as_ref()?;
        let places = self.selection.as_ref().map(|_| &held.slots[..]);
        Some((&held.codes, held.codes.len() / self.rows.stride(), places))
    }
}

impl VariantBlockSource for FilesetBlockSource<'_> {
    fn n_samples(&self) -> usize {
        self.people.as_ref().map_or(self.rows.people(), |people| people.numbers().len())
    }

    fn n_variants(&self) -> usize {
        self.selection.as_ref().map_or(self.rows.len(), Vec::len)
    }

    fn for_each_block(
        &mut self,
        width: usize,
        progress: &StageProgress,
        take: TakeBlock<'_>,
    ) -> Result<usize, HwePcaError> {
        self.hold().map_err(HwePcaError::from_source)?;
        let mut blocks = Blocks::new(self.n_samples(), width, progress, None, take)?;
        let (count, samples, people) = (self.n_variants(), self.n_samples(), self.people.as_ref());
        match self.packed() {
            Some((codes, _, places)) => {
                let stride = self.rows.stride();
                blocks.add(count, |at, copies| {
                    let place = places.map_or(at, |places| places[at]);
                    unpack_people(&codes[place * stride..][..stride], people, copies);
                })?;
            }
            None => blocks.add_some(count, |variants, values| {
                let rows: Vec<usize> = variants.map(|at| self.row(at)).collect();
                let write = |calls: RowCalls<'_>, copies: &mut [f64]| match calls {
                    RowCalls::Codes(codes) => unpack_people(codes, people, copies),
                    RowCalls::Dosages(digits) => scale_people(digits, DIGITS_PER_COPY, people, copies),
                };
                self.rows.read_each(&rows, values, samples, write).map_err(HwePcaError::from_source)
            })?,
        }
        blocks.finish()
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        // The block that the caller asks for instead reads the rows again and says what is wrong with them.
        self.hold().ok()?;
        let stride = self.rows.stride();
        let (codes, rows, places) = self.packed()?;
        let packed = HardCallPacked::new(codes, stride, rows).of_variants(places);
        Some(packed.of_people(self.people.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::io::GenotypeDataset;
    use crate::map::testing::silent;
    use crate::reader::tests::serve;

    /// Each person's code at each variant: 0, 2 and 3 for no, one and two copies, 1 for a missing call.
    fn cohort(people: usize, variants: usize) -> Vec<Vec<u8>> {
        let code = |variant: usize, person: usize| ((variant * 5 + person * 7 + person / 11 + variant * person % 3) % 4) as u8;
        (0..variants).map(|variant| (0..people).map(|person| code(variant, person)).collect()).collect()
    }

    fn pack(codes: &[u8]) -> Vec<u8> {
        let byte = |four: &[u8]| -> u8 { four.iter().enumerate().map(|(lane, code)| code << (2 * lane)).sum() };
        codes.chunks(4).map(byte).collect()
    }

    /// Writes `rows` at `prefix` as a PLINK 1 fileset and as a PLINK 2 one that stores plain calls.
    fn write_filesets(prefix: &Path, rows: &[Vec<u8>]) {
        let people = rows[0].len();
        let write = |extension: &str, bytes: &[u8]| std::fs::write(member(prefix, extension), bytes).expect("write");
        let fam: String = (0..people).map(|person| format!("f{person} p{person} 0 0 {} -9\n", person % 3)).collect();
        write("fam", fam.as_bytes());
        write("psam", format!("#FID IID PAT MAT SEX PHENO1\n{fam}").as_bytes());
        let lines = |line: &dyn Fn(usize) -> String| (0..rows.len()).map(line).collect::<String>();
        write("bim", lines(&|row| format!("1\tv{row}\t0\t{}\tG\tA\n", row + 1)).as_bytes());
        write("pvar", format!("#CHROM\tPOS\tID\tREF\tALT\n{}", lines(&|row| format!("1\t{}\tv{row}\tA\tG\n", row + 1))).as_bytes());
        let mut bed = vec![0x6c, 0x1b, 0x01];
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend((rows.len() as u32).to_le_bytes());
        pgen.extend((people as u32).to_le_bytes());
        pgen.push(0x40);
        for row in rows {
            bed.extend(pack(row));
            // A .pgen counts the ALT, and 3 is its missing call.
            pgen.extend(pack(&row.iter().map(|&code| [2, 3, 1, 0][usize::from(code)]).collect::<Vec<_>>()));
        }
        write("bed", &bed);
        write("pgen", &pgen);
    }

    fn open(path: &Path) -> FilesetDataset {
        let dataset = GenotypeDataset::open(path, Some(crate::assembly::GenomeBuild::Grch38));
        let GenotypeDataset::Fileset(fileset) = dataset.expect("open") else {
            panic!("{} is no fileset", path.display());
        };
        fileset
    }

    fn all(dataset: &FilesetDataset) -> Vec<usize> {
        (0..dataset.n_variants()).collect()
    }

    /// The bits of two passes over `source`, three variants a block.
    fn two_passes(source: &mut FilesetBlockSource<'_>) -> Vec<u64> {
        let mut bits = Vec::new();
        for _ in 0..2 {
            let given = source.for_each_block(3, &silent(), &mut |_, block| {
                bits.extend(block.iter().map(|copies| if copies.is_nan() { u64::MAX } else { copies.to_bits() }));
                Ok(())
            });
            assert_eq!(given.expect("a pass"), source.n_variants());
        }
        bits
    }

    /// The filesets of one cohort give the same dosages and the same packed runs from a mapped `.bed`, a
    /// `.pgen` and a server, for all variants and for some in any order, whether they fit in memory or not.
    #[test]
    fn every_fileset_gives_the_rows_of_a_mapped_bed() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A partial last byte, and more bytes than the request that opens a remote file gives.
        let rows = cohort(8_001, 300);
        let prefix = dir.path().join("cohort.chr1");
        write_filesets(&prefix, &rows);
        let files = [("/c.bed", "bed"), ("/c.bim", "bim"), ("/c.fam", "fam"), ("/c.pgen", "pgen"), ("/c.pvar", "pvar"), ("/c.psam", "psam")]
            .map(|(name, extension)| (name, std::fs::read(member(&prefix, extension)).expect("read")));
        let (address, requests) = serve(files.to_vec(), true);
        let mapped = open(&member(&prefix, "bed"));
        let others = [
            open(&member(&prefix, "pgen")),
            open(Path::new(&format!("{address}/c.bed"))),
            open(Path::new(&format!("{address}/c.pgen"))),
        ];
        // Runs of neighbours, a gap of one row, one out of order and one twice.
        let some = vec![7, 8, 9, 11, 12, 40, 3, 4, 4, 5, 299];
        for variants in [all(&mapped), some] {
            for people in [None, Some(&[0, 2, 5, 6, 8_000][..])] {
                let count = variants.len();
                let mut mapped = mapped.source(variants.clone(), people);
                assert!(mapped.rows.mapped().is_some());
                let expected = two_passes(&mut mapped);
                assert_eq!(expected.len(), 2 * count * mapped.n_samples());
                for dataset in &others {
                    let mut held = dataset.source(variants.clone(), people);
                    {
                        let (held, mapped) = (held.hard_call_packed().expect("held"), mapped.hard_call_packed().expect("mapped"));
                        assert_eq!(held.n_variants(), mapped.n_variants());
                        for start in 0..count.min(40) {
                            for len in 1..=4 {
                                assert!(held.slice(start, len) == mapped.slice(start, len), "{start}, {len}");
                            }
                        }
                    }
                    assert!(two_passes(&mut held) == expected, "{} in memory", dataset.input_path.display());
                    let mut streamed = dataset.source(variants.clone(), people);
                    streamed.packs = false;
                    assert!(streamed.hard_call_packed().is_none());
                    assert!(two_passes(&mut streamed) == expected, "{} block by block", dataset.input_path.display());
                }
            }
        }

        // A few rows of a remote file are asked for by themselves, once for both passes.
        for (dataset, header) in [(&others[1], 3), (&others[2], 12)] {
            requests.lock().expect("log").clear();
            two_passes(&mut dataset.source(vec![200, 201, 299], None));
            let log = requests.lock().expect("log").clone();
            let asked: Vec<(usize, usize)> = log.into_iter().filter_map(|(_, range)| range).collect();
            assert!((1..=2).contains(&asked.len()), "{asked:?}");
            let wanted = header + 200 * 2_001..header + 300 * 2_001;
            assert!(asked.iter().all(|&(first, last)| first >= wanted.start && last < wanted.end), "{asked:?}");
        }
    }

    /// The codes of a mapped `.bed` as copies of the second allele, with the people and variants chosen.
    #[test]
    fn dosages_count_the_second_allele() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        let rows = [[0, 2, 3, 1, 3, 2, 0], [2; 7], [3, 0, 2, 3, 1, 0, 2]].map(Vec::from);
        write_filesets(&prefix, &rows);
        let dataset = open(&prefix);
        let copies = |people: Option<&[usize]>| {
            let mut copies = Vec::new();
            let given = dataset.source(vec![0, 2], people).for_each_block(5, &silent(), &mut |_, block| {
                copies.extend(block.iter().map(|copies| if copies.is_nan() { -1.0 } else { *copies }));
                Ok(())
            });
            assert_eq!(given.expect("a pass"), 2);
            copies
        };
        assert_eq!(copies(None), [0., 1., 2., -1., 2., 1., 0., 2., 0., 1., 2., -1., 0., 1.]);
        assert_eq!(copies(Some(&[1, 3, 6])), [1., -1., 0., 0., 2., 1.]);
    }

    /// The filesets of a directory are one cohort, their rows one after the other.
    #[test]
    fn a_directory_of_filesets_is_one_cohort() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rows = cohort(9, 12);
        let whole = dir.path().join("whole");
        write_filesets(&whole, &rows);
        let parts = dir.path().join("parts");
        std::fs::create_dir(&parts).expect("create");
        for (name, rows) in [("chr2", &rows[..5]), ("chr10", &rows[5..])] {
            let prefix = parts.join(name);
            write_filesets(&prefix, rows);
            let bim = std::fs::read_to_string(member(&prefix, "bim")).expect("read");
            std::fs::write(member(&prefix, "bim"), bim.replace("1\tv", &format!("{name}\tv"))).expect("write");
        }
        let (whole, parts) = (open(&whole), open(&parts));
        assert_eq!((parts.samples().len(), parts.n_variants()), (9, 12));
        assert!(two_passes(&mut parts.source(all(&parts), None)) == two_passes(&mut whole.source(all(&whole), None)));
        assert_eq!(parts.keys(&[4, 5]), [VariantKey::new_with_alleles("2", 5, "G", "A"), VariantKey::new_with_alleles("10", 1, "G", "A")]);
    }

    /// A file that a fit cannot take is refused with its name, the variant or line, and what is wrong.
    #[test]
    fn damaged_filesets_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        let rows = cohort(6, 3);
        let bim = |positions: [&str; 3]| {
            let line = |(chrom, pos): (&str, &str)| format!("{chrom}\tid\t0\t{pos}\tG\tA\n");
            positions.map(|place| line(place.split_once(':').expect("a place"))).concat()
        };
        for (extension, text, expected) in [
            ("bim", bim(["0:0", "1:0", "2:0"]), "cohort.bim': it gives no variant a position"),
            ("bim", bim(["1:200", "2:x", "2:3"]), "cohort.bim': line 2: 'x' is not a position"),
            ("bim", "1\tid\t0\t5\tG\tA\n".to_string(), "cohort.bed': it holds 9 bytes"),
            ("fam", "f p 0 0 1 -9\n".repeat(5) + "f p 0 0 1\n", "cohort.fam': line 6: it has fewer than the six columns"),
        ] {
            write_filesets(&prefix, &rows);
            std::fs::write(member(&prefix, extension), text).expect("write");
            let refused = GenotypeDataset::open(&prefix, None).err().expect("a refusal").to_string();
            assert!(refused.contains(expected), "{expected}: {refused}");
        }
    }

    /// A fileset in any order gives the variants, and each its calls, that it gives once it is sorted. Those
    /// at position 0 are left out, and the pseudoautosomal part of X stays apart where the file names it.
    #[test]
    fn a_fileset_is_read_in_the_order_of_the_genome() {
        let dir = tempfile::tempdir().expect("tempdir");
        let calls = cohort(7, 9);
        let sorted = [(0, "1:100"), (1, "1:200"), (2, "1:200"), (3, "2:5"), (4, "10:1"), (5, "23:900"), (6, "23:950"), (7, "25:100")];
        // Two at one position keep the order that they have in the file.
        let shuffled = [(3, "2:5"), (1, "chr1:200"), (8, "0:0"), (6, "23:950"), (2, "1:200"), (7, "25:100"), (0, "1:100"), (4, "10:1"), (5, "23:900")];
        let write = |name: &str, listed: &[(usize, &str)]| {
            let prefix = dir.path().join(name);
            write_filesets(&prefix, &listed.iter().map(|&(row, _)| calls[row].clone()).collect::<Vec<_>>());
            let places: Vec<(&str, &str)> = listed.iter().map(|(_, place)| place.split_once(':').expect("a place")).collect();
            let bim: String = places.iter().map(|(chrom, pos)| format!("{chrom}\tid\t0\t{pos}\tG\tA\n")).collect();
            let pvar: String = places.iter().map(|(chrom, pos)| format!("{chrom}\t{pos}\tid\tA\tG\n")).collect();
            std::fs::write(member(&prefix, "bim"), bim).expect("write");
            std::fs::write(member(&prefix, "pvar"), format!("#CHROM\tPOS\tID\tREF\tALT\n{pvar}")).expect("write");
            ["bed", "pgen"].map(|extension| open(&member(&prefix, extension)))
        };
        let expected = write("sorted", &sorted);
        for (dataset, expected) in write("shuffled", &shuffled).iter().zip(&expected) {
            let path = dataset.input_path.display();
            assert_eq!(dataset.n_variants(), 8);
            assert_eq!(dataset.keys(&all(dataset)), expected.keys(&all(expected)), "{path}");
            for variants in [all(dataset), vec![6, 0, 1, 2]] {
                let passes = [dataset, expected].map(|dataset| two_passes(&mut dataset.source(variants.clone(), None)));
                assert!(passes[0] == passes[1], "{path}, {variants:?}");
            }
        }
    }

    /// A record that cannot be decoded gives no packed rows, and ends the pass with the file and variant.
    #[test]
    fn a_damaged_record_is_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        write_filesets(&prefix, &cohort(6, 2));
        let mut pgen = vec![0x6c, 0x1b, 0x10, 2, 0, 0, 0, 6, 0, 0, 0, 0x04];
        pgen.extend(24u64.to_le_bytes());
        // Two lists of one person who carries a copy: number 5, and number 9 of six.
        pgen.extend([0x04, 0x04, 3, 3, 1, 5, 0b01, 1, 9, 0b01]);
        std::fs::write(member(&prefix, "pgen"), pgen).expect("write");
        let dataset = open(&member(&prefix, "pgen"));
        let mut source = dataset.source(all(&dataset), None);
        assert!(source.hard_call_packed().is_none());
        let refused = source.for_each_block(1, &silent(), &mut |_, _| Ok(())).expect_err("refused").to_string();
        assert!(refused.contains("cohort.pgen': variant 2: "), "{refused}");
    }
}
