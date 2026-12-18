//! PLINK 1 and PLINK 2 filesets as a fit reads them, through [`crate::calls`].
//!
//! A variant is a line of a `.bim`, or one ALT of a `.pvar` record. Its dosages count the second of its
//! key's alleles, which for a `.pvar` is the REF. The fit works on packed rows: those of one local `.bed`
//! where they lie, and others from memory, downloaded or decoded once. Only rows that do not fit there
//! are read again in each pass, a block at a time.

use super::genotypes::{ChosenPeople, HardCallPacked, VariantBlockSource};
use super::io::{SampleRecord, Selecting, SelectionPlan, chosen_people};
use super::store::{COPIES, unpack_calls};
use super::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use crate::calls::NumberedRows;
use crate::pipeline_error::PipelineError;
use crate::psam;
use crate::text::open_text_source;
use rayon::prelude::*;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One cohort in PLINK 1 filesets, or in a PLINK 2 one.
pub struct FilesetDataset {
    input_path: PathBuf,
    samples: Vec<SampleRecord>,
    rows: Arc<NumberedRows>,
}

impl fmt::Debug for FilesetDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("FilesetDataset").field(&self.input_path).finish()
    }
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
            rows: Arc::new(rows),
        })
    }

    /// Opens the PLINK 2 fileset at `prefix`.
    pub(super) fn of_pgen(prefix: &Path) -> Result<Self, PipelineError> {
        let rows = NumberedRows::of_pgen(prefix.to_path_buf())?;
        Ok(Self { input_path: member(prefix, "pgen"), samples: read_psam(&member(prefix, "psam"))?, rows: Arc::new(rows) })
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

    /// The key of every variant, in the order they are numbered.
    pub fn variant_keys_all(&self) -> Vec<VariantKey> {
        (0..self.rows.len()).into_par_iter().map(|row| self.key(row)).collect()
    }

    pub fn select_variants(&self, filter: &VariantFilter) -> VariantSelection {
        let mut selecting = Selecting::new(filter);
        for row in 0..self.rows.len() {
            selecting.see(self.key(row));
        }
        selecting.finish()
    }

    pub fn block_source_with_plan(&self, plan: SelectionPlan) -> Result<FilesetBlockSource, PipelineError> {
        let (selection, kinds) = match plan {
            SelectionPlan::All => (None, None),
            SelectionPlan::ByIndices(indices) => (Some(indices), None),
            SelectionPlan::Ordered(selection) => (Some(selection.indices), Some(selection.match_kinds)),
            SelectionPlan::ByKeys(filter) => {
                let selection = self.select_variants(&filter);
                (Some(selection.indices), Some(selection.match_kinds))
            }
        };
        let given = selection.as_ref().map_or(self.rows.len(), Vec::len);
        if let Some(beyond) = selection.iter().flatten().find(|&&row| row >= self.rows.len()) {
            let message = format!("variant {} was selected of {} variants", beyond + 1, self.rows.len());
            return Err(PipelineError::Compute(message));
        }
        let (_, free) = crate::memory::memory_bytes();
        Ok(FilesetBlockSource {
            fits: given as u64 * self.rows.stride() as u64 <= free / 4,
            rows: Arc::clone(&self.rows),
            selection,
            kinds,
            people: None,
            held: None,
            block: Vec::new(),
            cursor: 0,
        })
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

/// The variants of a [`FilesetDataset`] in blocks.
pub struct FilesetBlockSource {
    rows: Arc<NumberedRows>,
    /// The numbers of the rows it gives, or `None` for every row.
    selection: Option<Vec<usize>>,
    /// How each of them matched a list: a swapped one's dosages count its first allele.
    kinds: Option<Vec<MatchKind>>,
    /// The people it gives, or `None` for everyone.
    people: Option<ChosenPeople>,
    /// Whether the rows it gives take at most a quarter of the memory that was free.
    fits: bool,
    held: Option<HeldRows>,
    /// The rows of the last block that was read by itself.
    block: Vec<u8>,
    cursor: usize,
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

impl fmt::Debug for FilesetBlockSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilesetBlockSource")
            .field("variants", &self.n_variants())
            .field("cursor", &self.cursor)
            .finish_non_exhaustive()
    }
}

impl FilesetBlockSource {
    /// The number of the row that is variant `at`.
    fn row(&self, at: usize) -> usize {
        self.selection.as_ref().map_or(at, |selection| selection[at])
    }

    /// Reads the rows it gives into memory, unless a mapped file holds them or they do not fit.
    fn hold(&mut self) -> Result<(), PipelineError> {
        if self.held.is_some() || !self.fits || self.rows.mapped().is_some() {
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

    /// Leaves everyone out but the people numbered `people`, which ascend.
    pub(crate) fn select_samples(&mut self, people: Vec<usize>) -> Result<(), PipelineError> {
        let chosen = |numbers| ChosenPeople::new(numbers, self.rows.stride());
        self.people = chosen_people(people, self.rows.people())?.map(chosen);
        self.cursor = 0;
        Ok(())
    }
}

impl VariantBlockSource for FilesetBlockSource {
    type Error = PipelineError;

    fn n_samples(&self) -> usize {
        self.people.as_ref().map_or(self.rows.people(), |people| people.numbers().len())
    }

    fn n_variants(&self) -> usize {
        self.selection.as_ref().map_or(self.rows.len(), Vec::len)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.cursor = 0;
        Ok(())
    }

    fn next_block_into(&mut self, max_variants: usize, storage: &mut [f64]) -> Result<usize, Self::Error> {
        let start = self.cursor;
        let count = (self.n_variants() - start).min(max_variants);
        if count == 0 {
            return Ok(0);
        }
        self.hold()?;
        let stride = self.rows.stride();
        if self.packed().is_none() {
            let rows: Vec<usize> = (start..start + count).map(|at| self.row(at)).collect();
            self.block.resize(count * stride, 0);
            self.rows.read(&rows, &mut self.block)?;
        }
        let (codes, places, first) = match self.packed() {
            Some((codes, _, places)) => (codes, places, start),
            None => (&self.block[..], None, 0),
        };
        let people = self.n_samples();
        storage[..count * people].par_chunks_mut(people).enumerate().for_each(|(at, copies)| {
            let place = places.map_or(first + at, |places| places[first + at]);
            let codes = &codes[place * stride..][..stride];
            match &self.people {
                None => unpack_calls(codes, copies),
                Some(people) => people.for_each_code(codes, |person, code| copies[person] = COPIES[usize::from(code)]),
            }
            if self.kinds.as_ref().is_some_and(|kinds| kinds[start + at] == MatchKind::Swap) {
                copies.iter_mut().for_each(|copies| *copies = 2.0 - *copies);
            }
        });
        self.cursor += count;
        Ok(count)
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        Some((self.cursor, Some(self.n_variants())))
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        // The block that the caller asks for instead reads the rows again and says what is wrong with them.
        self.hold().ok()?;
        let stride = self.rows.stride();
        let (codes, rows, places) = self.packed()?;
        let packed = HardCallPacked::new(codes, stride, rows).of_variants(places, self.kinds.as_deref());
        Some(packed.of_people(self.people.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::io::{GenotypeDataset, OrderedSelectionPlan};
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

    fn open(path: &Path) -> GenotypeDataset {
        GenotypeDataset::open(path, Some(crate::assembly::GenomeBuild::Grch38)).expect("open")
    }

    fn source(dataset: &GenotypeDataset, plan: SelectionPlan) -> FilesetBlockSource {
        let GenotypeDataset::Fileset(fileset) = dataset else {
            panic!("{dataset:?} is no fileset");
        };
        fileset.block_source_with_plan(plan).expect("a source")
    }

    /// The bits of two passes over `source`, three variants a block.
    fn two_passes(source: &mut FilesetBlockSource) -> Vec<u64> {
        let mut storage = vec![99.0; 3 * source.n_samples()];
        let mut bits = Vec::new();
        for _ in 0..2 {
            source.reset().expect("reset");
            loop {
                let count = source.next_block_into(3, &mut storage).expect("a block");
                if count == 0 {
                    break;
                }
                let copies = &storage[..count * source.n_samples()];
                bits.extend(copies.iter().map(|copies| if copies.is_nan() { u64::MAX } else { copies.to_bits() }));
            }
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
        let kinds = |at: usize| if at % 4 == 2 { MatchKind::Swap } else { MatchKind::Exact };
        let ordered = OrderedSelectionPlan::new(some.clone(), (0..some.len()).map(kinds).collect());
        for (plan, count) in [(SelectionPlan::All, rows.len()), (SelectionPlan::Ordered(ordered), some.len())] {
            for people in [None, Some(vec![0, 2, 5, 6, 8_000])] {
                let select = |dataset: &GenotypeDataset| {
                    let mut source = source(dataset, plan.clone());
                    people.iter().for_each(|people| source.select_samples(people.clone()).expect("select"));
                    source
                };
                let mut mapped = select(&mapped);
                assert!(mapped.rows.mapped().is_some());
                let expected = two_passes(&mut mapped);
                assert_eq!(expected.len(), 2 * count * mapped.n_samples());
                for dataset in &others {
                    let mut held = select(dataset);
                    {
                        let (held, mapped) = (held.hard_call_packed().expect("held"), mapped.hard_call_packed().expect("mapped"));
                        assert_eq!(held.n_variants(), mapped.n_variants());
                        for start in 0..count.min(40) {
                            for len in 1..=4 {
                                assert!(held.slice(start, len) == mapped.slice(start, len), "{start}, {len}");
                            }
                            assert_eq!(held.match_kind(start), mapped.match_kind(start));
                        }
                    }
                    assert!(two_passes(&mut held) == expected, "{dataset:?} in memory");
                    let mut streamed = select(dataset);
                    streamed.fits = false;
                    assert!(streamed.hard_call_packed().is_none());
                    assert!(two_passes(&mut streamed) == expected, "{dataset:?} block by block");
                }
            }
        }

        // A few rows of a remote file are asked for by themselves, once for both passes.
        for (dataset, header) in [(&others[1], 3), (&others[2], 12)] {
            requests.lock().expect("log").clear();
            two_passes(&mut source(dataset, SelectionPlan::ByIndices(vec![200, 201, 299])));
            let log = requests.lock().expect("log").clone();
            let asked: Vec<(usize, usize)> = log.into_iter().filter_map(|(_, range)| range).collect();
            assert!((1..=2).contains(&asked.len()), "{asked:?}");
            let wanted = header + 200 * 2_001..header + 300 * 2_001;
            assert!(asked.iter().all(|&(first, last)| first >= wanted.start && last < wanted.end), "{asked:?}");
        }
    }

    /// The codes of a mapped `.bed` as copies of the second allele, with the people and variants chosen.
    #[test]
    fn dosages_count_the_second_allele_and_a_swapped_row_the_first() {
        let dir = tempfile::tempdir().expect("tempdir");
        let prefix = dir.path().join("cohort");
        let rows = [[0, 2, 3, 1, 3, 2, 0], [2; 7], [3, 0, 2, 3, 1, 0, 2]].map(Vec::from);
        write_filesets(&prefix, &rows);
        let dataset = open(&prefix);
        let plan = OrderedSelectionPlan::new(vec![0, 2], vec![MatchKind::Exact, MatchKind::Swap]);
        let mut source = source(&dataset, SelectionPlan::Ordered(plan));
        let mut copies = [99.0; 15];
        assert_eq!(source.next_block_into(5, &mut copies).expect("a block"), 2);
        let told = |copies: &[f64]| copies.iter().map(|copies| if copies.is_nan() { -1.0 } else { *copies }).collect::<Vec<_>>();
        assert_eq!(told(&copies), [0., 1., 2., -1., 2., 1., 0., 0., 2., 1., 0., -1., 2., 1., 99.]);
        source.select_samples(vec![1, 3, 6]).expect("select");
        assert_eq!(source.hard_call_packed().expect("mapped").people().expect("some").numbers(), [1, 3, 6]);
        assert_eq!(source.next_block_into(5, &mut copies).expect("a block"), 2);
        assert_eq!(told(&copies[..6]), [1., -1., 0., 2., 0., 1.]);
        for refused in [vec![], vec![3, 1], vec![1, 7]] {
            source.select_samples(refused).expect_err("refused");
        }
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
        assert_eq!((parts.n_samples(), parts.n_variants()), (9, 12));
        assert!(two_passes(&mut source(&parts, SelectionPlan::All)) == two_passes(&mut source(&whole, SelectionPlan::All)));
        let keys = parts.variant_keys_for_plan(&SelectionPlan::ByIndices(vec![4, 5])).expect("keys");
        assert_eq!(keys, [VariantKey::new_with_alleles("2", 5, "G", "A"), VariantKey::new_with_alleles("10", 1, "G", "A")]);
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
            let refused = GenotypeDataset::open(&prefix, None).expect_err("refused").to_string();
            assert!(refused.contains(expected), "{expected}: {refused}");
        }
        write_filesets(&prefix, &rows);
        let beyond = open(&prefix).block_source_with_plan(SelectionPlan::ByIndices(vec![1, 3])).expect_err("refused");
        assert!(beyond.to_string().contains("variant 4 was selected of 3 variants"), "{beyond}");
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
            let keys = |dataset: &GenotypeDataset| dataset.variant_keys_for_plan(&SelectionPlan::All).expect("keys");
            assert_eq!(keys(dataset).len(), 8);
            assert_eq!(keys(dataset), keys(expected), "{dataset:?}");
            for plan in [SelectionPlan::All, SelectionPlan::ByIndices(vec![6, 0, 1, 2])] {
                let passes = [dataset, expected].map(|dataset| two_passes(&mut source(dataset, plan.clone())));
                assert!(passes[0] == passes[1], "{dataset:?}, {plan:?}");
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
        let mut source = source(&dataset, SelectionPlan::All);
        assert!(source.hard_call_packed().is_none());
        let refused = source.next_block_into(1, &mut [0.0; 6]).expect_err("refused").to_string();
        assert!(refused.contains("cohort.pgen': variant 2: "), "{refused}");
    }
}
