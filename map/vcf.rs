//! VCF and BCF files as a fit reads them, through [`crate::calls`].
//!
//! A variant is one ALT of a record, and a record without an ALT holds none. A thread reads the
//! files a few batches ahead of the fit, which takes blocks of variants out of them. Where a plan
//! names the variants, only the parts of the files that hold them are read, by an index or by the
//! places that an earlier pass kept.

use super::genotypes::VariantBlockSource;
use super::io::{
    SampleRecord, Selecting, SelectionOutcome, SelectionPlan, VariantIoError, chosen_people, selected_model_key,
};
use super::store::unpack_calls;
use super::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use crate::calls::{CallSource, Calls, Chrom, Locus, Positions, Progress, SiteBatch, Unit, VariantCalls};
use crate::pipeline_error::PipelineError;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

/// Bytes a batch of calls holds. One is being filled, one waits and one is being taken apart.
const BATCH_BYTES: usize = 16 << 20;

/// The files of one cohort, with what the passes over them have found for those that follow.
struct Files {
    calls: Mutex<VariantCalls>,
    /// Where each variant lies.
    loci: OnceLock<Vec<Locus>>,
}

impl Files {
    fn calls(&self) -> VariantCalls {
        self.calls.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Keeps what a pass over every record found, whose reader was `calls`.
    fn keep(&self, calls: VariantCalls, loci: Vec<Locus>) {
        *self.calls.lock().unwrap_or_else(PoisonError::into_inner) = calls;
        self.loci.get_or_init(|| loci);
    }
}

/// A VCF or BCF file, or a directory of them that hold the same people.
pub struct VcfLikeDataset {
    input_path: PathBuf,
    samples: Vec<SampleRecord>,
    files: Arc<Files>,
}

impl fmt::Debug for VcfLikeDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VcfLikeDataset").field(&self.input_path).finish()
    }
}

/// The key of a batch's row.
fn key_of(batch: &SiteBatch<'_>, row: usize) -> VariantKey {
    let (first, second) = batch.alleles.get(row);
    VariantKey::new_with_alleles(&batch.chrom.to_string(), u64::from(batch.pos[row]), first, second)
}

/// The rows of `batch` that are variants.
fn variants_of(batch: &SiteBatch<'_>) -> impl Iterator<Item = usize> {
    (0..batch.len()).filter(move |&row| batch.alleles.get(row).1 != ".")
}

/// Adds a variant, which comes after those in `loci`.
fn note(loci: &mut Vec<Locus>, batch: &SiteBatch<'_>, row: usize) {
    match loci.last_mut() {
        Some((chrom, positions)) if *chrom == batch.chrom => positions.push(batch.pos[row]),
        _ => loci.push((batch.chrom.clone(), vec![batch.pos[row]])),
    }
}

impl VcfLikeDataset {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VariantIoError> {
        let path = path.as_ref();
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
            files: Arc::new(Files { calls: Mutex::new(calls), loci: OnceLock::new() }),
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    /// How many variants the files hold, once a pass has counted them.
    pub fn variant_count_hint(&self) -> Option<usize> {
        let loci = self.files.loci.get()?;
        Some(loci.iter().map(|(_, positions)| positions.len()).sum())
    }

    /// How many variants lie on each chromosome, once a pass has counted them.
    pub(crate) fn chromosomes(&self) -> impl Iterator<Item = (Chrom, usize)> + '_ {
        let loci = self.files.loci.get().into_iter().flatten();
        loci.map(|(chrom, positions)| (chrom.clone(), positions.len()))
    }

    pub fn input_path(&self) -> &Path {
        &self.input_path
    }

    /// The files, to read them other than in blocks.
    pub(crate) fn calls(&self) -> VariantCalls {
        self.files.calls()
    }

    /// Gives `visit` the key of every variant in the order of the files, without reading any calls.
    fn for_each_key(&self, mut visit: impl FnMut(VariantKey)) -> Result<(), VariantIoError> {
        let mut calls = self.calls();
        let mut loci = Vec::new();
        calls.for_each_site(BATCH_BYTES, &mut |batch| {
            for row in variants_of(&batch) {
                note(&mut loci, &batch, row);
                visit(key_of(&batch, row));
            }
            Ok(())
        })?;
        self.files.keep(calls, loci);
        Ok(())
    }

    pub fn variant_keys_all(&self) -> Result<Vec<VariantKey>, VariantIoError> {
        let mut keys = Vec::new();
        self.for_each_key(|key| keys.push(key))?;
        Ok(keys)
    }

    pub fn select_variants(&self, filter: &VariantFilter) -> Result<VariantSelection, VariantIoError> {
        let mut selecting = Selecting::new(filter);
        self.for_each_key(|key| selecting.see(key))?;
        Ok(selecting.finish())
    }

    pub fn block_source(&self) -> Result<VcfLikeVariantBlockSource, VariantIoError> {
        self.block_source_with_plan(SelectionPlan::All)
    }

    pub fn block_source_with_plan(&self, plan: SelectionPlan) -> Result<VcfLikeVariantBlockSource, VariantIoError> {
        let (plan, wanted) = match plan {
            SelectionPlan::All => (Plan::All, None),
            SelectionPlan::ByIndices(indices) => self.rows_plan(&indices, None)?,
            SelectionPlan::Ordered(selection) => self.rows_plan(&selection.indices, Some(&selection.match_kinds))?,
            SelectionPlan::ByKeys(filter) => {
                let wanted = filter.positions();
                (Plan::Keys(filter), Some(wanted))
            }
        };
        let calls = self.files.calls();
        Ok(VcfLikeVariantBlockSource {
            people: self.samples.len(),
            chosen: None,
            total: match &plan {
                Plan::All => self.variant_count_hint(),
                Plan::Rows(rows) => Some(rows.len()),
                Plan::Keys(filter) => Some(filter.requested_unique()),
            },
            files: Arc::clone(&self.files),
            plan,
            autosomes_only: false,
            wanted: wanted.map(Arc::new),
            unit: digits_per_copy(calls.unit()),
            progress: calls.progress(),
            pass: None,
            done: false,
            batch: None,
            picks: Vec::new().into_iter(),
            next_row: 0,
            seen: HashSet::new(),
            matched: Vec::new(),
            loci: Vec::new(),
            emitted: 0,
            block_keys: Vec::new(),
            keys: Vec::new(),
            outcome: None,
        })
    }

    /// The plan that reads the variants numbered `indices`, which ascend, each as its kind says.
    fn rows_plan(
        &self,
        indices: &[usize],
        kinds: Option<&[MatchKind]>,
    ) -> Result<(Plan, Option<Positions>), VariantIoError> {
        let refused = |message: &str| Err(VariantIoError::Decode(message.to_string()));
        if kinds.is_some_and(|kinds| kinds.len() != indices.len()) {
            return refused("ordered variant indices and allele match kinds must have equal lengths");
        }
        if indices.windows(2).any(|pair| pair[0] >= pair[1]) {
            return refused("the variants selected of a VCF or BCF must be in its order, each once");
        }
        if self.files.loci.get().is_none() {
            self.for_each_key(|_| {})?;
        }
        let loci = self.files.loci.get().expect("a pass over the sites keeps where they lie");
        let mut rows = Vec::with_capacity(indices.len());
        let (mut run, mut before) = (0, 0);
        for (at, &index) in indices.iter().enumerate() {
            while loci.get(run).is_some_and(|(_, positions)| index - before >= positions.len()) {
                before += loci[run].1.len();
                run += 1;
            }
            let Some((_, positions)) = loci.get(run) else {
                return Err(VariantIoError::UnexpectedEof { expected: indices.len(), actual: at });
            };
            let pos = positions[index - before];
            rows.push(Selected {
                run,
                pos,
                nth: index - before - positions.partition_point(|&other| other < pos),
                swapped: kinds.is_some_and(|kinds| kinds[at] == MatchKind::Swap),
            });
        }
        let wanted = rows.iter().map(|row| (loci[row.run].0.clone(), row.pos)).collect();
        Ok((Plan::Rows(rows), Some(wanted)))
    }
}

/// Which variants a source gives.
enum Plan {
    All,
    Rows(Vec<Selected>),
    /// The first that matches each key.
    Keys(Arc<VariantFilter>),
}

/// A variant by where it lies.
struct Selected {
    /// Its chromosome, by its place in the loci.
    run: usize,
    pos: u32,
    /// How many variants come ahead of it at its position.
    nth: usize,
    /// Whether its REF is counted.
    swapped: bool,
}

/// A variant of the batch at hand that the source gives.
struct Pick {
    row: usize,
    swapped: bool,
    key: VariantKey,
}

/// A thread that reads the files.
struct Pass {
    batches: Receiver<SiteBatch<'static>>,
    reader: JoinHandle<(VariantCalls, Result<(), PipelineError>)>,
}

impl Pass {
    fn start(mut calls: VariantCalls, wanted: Option<Arc<Positions>>) -> Self {
        let (send, batches) = sync_channel(1);
        let reader = thread::spawn(move || {
            let read = calls.for_each_batch(wanted.as_deref(), BATCH_BYTES, &mut |batch| {
                let given_up = |_| PipelineError::Io("nobody takes the calls any more".to_string());
                send.send(batch.into_owned()).map_err(given_up)
            });
            (calls, read)
        });
        Self { batches, reader }
    }
}

/// The variants of a [`VcfLikeDataset`] in blocks.
pub struct VcfLikeVariantBlockSource {
    files: Arc<Files>,
    /// How many people the files hold, and the numbers of those it gives, or `None` for everyone.
    people: usize,
    chosen: Option<Vec<usize>>,
    plan: Plan,
    /// Whether a pass over all gives only what lies on chromosomes 1 to 22.
    autosomes_only: bool,
    wanted: Option<Arc<Positions>>,
    /// How many of a dosage's digits make one copy.
    unit: f64,
    /// How many variants a pass gives, as far as that is known.
    total: Option<usize>,
    progress: Arc<Progress>,
    /// The pass that runs, and whether it is through.
    pass: Option<Pass>,
    done: bool,
    /// What the source gives of the batch at hand.
    batch: Option<SiteBatch<'static>>,
    picks: std::vec::IntoIter<Pick>,
    /// What this pass has found: how many of the plan's rows, or which of the keys it asks for and
    /// the variants' own.
    next_row: usize,
    seen: HashSet<VariantKey>,
    matched: Vec<VariantKey>,
    /// Where every variant lies, in a pass over all.
    loci: Vec<Locus>,
    emitted: usize,
    block_keys: Vec<VariantKey>,
    /// The key of each variant given since the last reset.
    keys: Vec<VariantKey>,
    outcome: Option<SelectionOutcome>,
}

impl fmt::Debug for VcfLikeVariantBlockSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VcfLikeVariantBlockSource")
            .field("people", &self.people)
            .field("total", &self.total)
            .field("emitted", &self.emitted)
            .finish_non_exhaustive()
    }
}

impl VcfLikeVariantBlockSource {
    /// Leaves everyone out but the people numbered `people`, which ascend.
    pub(crate) fn select_samples(&mut self, people: Vec<usize>) -> Result<(), VariantIoError> {
        self.chosen = chosen_people(people, self.people)?;
        self.reset()
    }

    /// Leaves the variants outside chromosomes 1 to 22 out of a pass over all.
    pub(crate) fn keep_autosomes(&mut self) {
        self.autosomes_only = true;
        let count = |loci: &Vec<Locus>| -> usize {
            let autosomal = loci.iter().filter(|(chrom, _)| chrom.is_autosome());
            autosomal.map(|(_, positions)| positions.len()).sum()
        };
        self.total = self.files.loci.get().map(count);
    }

    /// Takes the next batch, with what the source gives of it. `false` at the end of the files.
    fn advance(&mut self) -> Result<bool, VariantIoError> {
        if self.done {
            return Ok(false);
        }
        let start = || Pass::start(self.files.calls(), self.wanted.clone());
        if let Ok(batch) = self.pass.get_or_insert_with(start).batches.recv() {
            self.picks = self.pick(&batch).into_iter();
            self.batch = Some(batch);
            return Ok(true);
        }
        let pass = self.pass.take().expect("a pass runs");
        let (calls, read) = pass.reader.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        read?;
        self.batch = None;
        self.done = true;
        match &self.plan {
            Plan::All => {
                self.total = Some(self.emitted);
                self.files.keep(calls, std::mem::take(&mut self.loci));
            }
            Plan::Rows(rows) if self.next_row < rows.len() => {
                return Err(VariantIoError::UnexpectedEof { expected: rows.len(), actual: self.next_row });
            }
            Plan::Rows(_) => {}
            Plan::Keys(_) => {
                self.total = Some(self.emitted);
                self.outcome = self.selection();
            }
        }
        Ok(false)
    }

    /// The variants of `batch` that the plan names, in their order.
    fn pick(&mut self, batch: &SiteBatch<'_>) -> Vec<Pick> {
        let mut picks = Vec::new();
        match &self.plan {
            Plan::All => {
                let given = !self.autosomes_only || batch.chrom.is_autosome();
                for row in variants_of(batch) {
                    note(&mut self.loci, batch, row);
                    if given {
                        picks.push(Pick { row, swapped: false, key: key_of(batch, row) });
                    }
                }
            }
            Plan::Rows(rows) => {
                let loci = self.files.loci.get().expect("the plan was made of them");
                let (mut at, mut nth) = (None, 0);
                for row in variants_of(batch) {
                    nth = if at == Some(batch.pos[row]) { nth + 1 } else { 0 };
                    at = Some(batch.pos[row]);
                    let Some(next) = rows.get(self.next_row) else {
                        break;
                    };
                    if next.nth == nth && at == Some(next.pos) && loci[next.run].0 == batch.chrom {
                        let mut key = key_of(batch, row);
                        if let (true, Some((first, second))) = (next.swapped, &mut key.alleles) {
                            std::mem::swap(first, second);
                        }
                        picks.push(Pick { row, swapped: next.swapped, key });
                        self.next_row += 1;
                    }
                }
            }
            Plan::Keys(filter) => {
                for row in variants_of(batch) {
                    let key = key_of(batch, row);
                    if let Some((kind, requested)) = filter.match_key(&key)
                        && self.seen.insert(requested.clone())
                    {
                        let key = selected_model_key(kind, &requested, key);
                        self.matched.push(key.clone());
                        picks.push(Pick { row, swapped: kind == MatchKind::Swap, key });
                    }
                }
            }
        }
        picks
    }

    /// What this pass has found of the keys that the plan asks for.
    fn selection(&self) -> Option<SelectionOutcome> {
        let Plan::Keys(filter) = &self.plan else {
            return None;
        };
        Some(SelectionOutcome {
            matched_keys: self.matched.clone(),
            missing_keys: filter.missing_keys(&self.seen),
            requested_unique: filter.requested_unique(),
        })
    }

    /// Which of the keys that the plan asks for the last whole pass found, or this one so far.
    pub fn take_selection_outcome(&mut self) -> Option<SelectionOutcome> {
        self.outcome.take().or_else(|| self.selection())
    }
}

impl VariantBlockSource for VcfLikeVariantBlockSource {
    type Error = VariantIoError;

    fn n_samples(&self) -> usize {
        self.chosen.as_ref().map_or(self.people, Vec::len)
    }

    fn n_variants(&self) -> usize {
        self.total.unwrap_or(0)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        // A pass that is not through ends once it finds nobody to take its next batch.
        self.pass = None;
        self.done = false;
        self.batch = None;
        self.picks = Vec::new().into_iter();
        self.next_row = 0;
        self.seen.clear();
        self.matched.clear();
        self.loci.clear();
        self.emitted = 0;
        self.block_keys.clear();
        self.keys.clear();
        Ok(())
    }

    fn next_block_into(&mut self, max_variants: usize, storage: &mut [f64]) -> Result<usize, Self::Error> {
        self.block_keys.clear();
        let mut filled = 0;
        while filled < max_variants {
            if self.picks.as_slice().is_empty() {
                if !self.advance()? {
                    break;
                }
                continue;
            }
            let batch = self.batch.as_ref().expect("picks are of a batch");
            let count = self.picks.len().min(max_variants - filled);
            let (unit, everyone, people) = (self.unit, self.people, self.n_samples());
            let chosen = self.chosen.as_deref();
            storage[filled * people..][..count * people]
                .par_chunks_mut(people)
                .zip(&self.picks.as_slice()[..count])
                .for_each_init(Vec::new, |all, (copies, pick)| {
                    let Some(chosen) = chosen else {
                        return write_copies(batch, pick.row, pick.swapped, unit, copies);
                    };
                    all.resize(everyone, 0.0);
                    write_copies(batch, pick.row, pick.swapped, unit, all);
                    for (copies, &person) in copies.iter_mut().zip(chosen) {
                        *copies = all[person];
                    }
                });
            for pick in self.picks.by_ref().take(count) {
                self.keys.push(pick.key.clone());
                self.block_keys.push(pick.key);
            }
            filled += count;
            self.emitted += count;
        }
        Ok(filled)
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        let (read, total) = self.progress.bytes();
        total.map(|total| (read, Some(total)))
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        Some((self.emitted, self.total))
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        (!self.block_keys.is_empty()).then_some(&self.block_keys)
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        (!self.keys.is_empty()).then(|| std::mem::take(&mut self.keys))
    }
}

/// How many digits of a dosage in `unit` are one copy.
pub(super) fn digits_per_copy(unit: Unit) -> f64 {
    match unit {
        Unit::Decimal(places) => 10f64.powi(places.into()),
        Unit::Binary(places) => 2f64.powi(places.into()),
    }
}

/// Writes everyone's copies of the second allele of `row`, or what they leave of two when `swapped`: a
/// third allele then counts as the first, as it does where each ALT has a record of its own. `unit`
/// digits of a dosage are one copy.
pub(super) fn write_copies(batch: &SiteBatch<'_>, row: usize, swapped: bool, unit: f64, copies: &mut [f64]) {
    let people = copies.len();
    match &batch.calls {
        Calls::Hard { bytes, stride } => {
            unpack_calls(&bytes[row * stride..][..*stride], copies);
        }
        Calls::Dosed { digits } => {
            for (copies, &digits) in copies.iter_mut().zip(&digits[row * people..]) {
                *copies = if digits == i32::MIN { f64::NAN } else { f64::from(digits) / unit };
            }
        }
    }
    if swapped {
        copies.iter_mut().for_each(|copies| *copies = 2.0 - *copies);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::written::write_vcf_and_bcf;
    use crate::map::io::{GenotypeDataset, GenotypeIoError, OrderedSelectionPlan};
    use crate::reader::bgzf::{EOF_BLOCK, compress};
    use std::fs;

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

    fn by_keys(keys: impl IntoIterator<Item = VariantKey>) -> SelectionPlan {
        SelectionPlan::ByKeys(Arc::new(VariantFilter::from_keys(keys)))
    }

    /// The variants a source gives in blocks of `width`, each with its key.
    fn drain(source: &mut VcfLikeVariantBlockSource, width: usize) -> Vec<(VariantKey, Vec<f64>)> {
        let people = source.n_samples();
        let mut storage = vec![-1.0; people * width];
        let mut given = Vec::new();
        loop {
            let filled = source.next_block_into(width, &mut storage).expect("read a block");
            if filled == 0 {
                assert!(source.block_variant_keys().is_none());
                return given;
            }
            let keys = source.block_variant_keys().expect("a block has keys").to_vec();
            assert_eq!(keys.len(), filled);
            given.extend(keys.into_iter().zip(storage.chunks_exact(people).map(<[f64]>::to_vec)));
        }
    }

    fn read(path: &Path, plan: SelectionPlan) -> Vec<(VariantKey, Vec<f64>)> {
        drain(&mut VcfLikeDataset::open(path).expect("open").block_source_with_plan(plan).expect("plan"), 2)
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
            let plan = by_keys([key(100, "G", "A"), key(200, "C", "T")]);
            let mut source = VcfLikeDataset::open(&path).expect("open").block_source_with_plan(plan).expect("plan");
            let everyone = drain(&mut source, 2);
            source.select_samples(vec![0, 1, 3]).expect("select");
            let chosen = drain(&mut source, 2);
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
                assert_copies(&read(&path, SelectionPlan::All), &expected);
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
                let mut source = VcfLikeDataset::open(&path).expect("open").block_source().expect("plan");
                let refused = source.next_block_into(1, &mut [0.0; 2]).expect_err(name).to_string();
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
            assert_copies(&read(&path, SelectionPlan::All), &[&[1.0, 0.0, 2.0], &[0.75, 1.0, f64::NAN]]);
        }
    }

    /// Imputation INFO (DR2, R2, INFO, the IMP flag) is a statistic of the batch a record was
    /// imputed in, so it must not change what a source gives for any plan, width or pass.
    #[test]
    fn copies_do_not_depend_on_imputation_info() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = |infos: [&str; 3]| {
            let [first, second, third] = infos;
            vcf(1, &format!("1\t100\t.\tA\tG,T\t.\tPASS\t{first}\tGT\t1/2\n1\t200\t.\tA\tC\t.\tPASS\t{second}\tGT\t0/1\n1\t300\t.\tA\tG\t.\tPASS\t{third}\tGT\t1/1\n"))
        };
        let annotated = VcfLikeDataset::open(write(dir.path(), "a.vcf", &text(["DR2=0.25,0.75", "IMP", "DR2=0"]))).expect("open");
        let bare = VcfLikeDataset::open(write(dir.path(), "b.vcf", &text(["."; 3]))).expect("open");
        let ordered = OrderedSelectionPlan::new(vec![0, 2], vec![MatchKind::Exact, MatchKind::Swap]);
        for (plan, expected) in [
            (SelectionPlan::All, vec![(key(100, "A", "G"), 1.0), (key(100, "A", "T"), 1.0), (key(200, "A", "C"), 1.0), (key(300, "A", "G"), 2.0)]),
            (SelectionPlan::ByIndices(vec![1, 2]), vec![(key(100, "A", "T"), 1.0), (key(200, "A", "C"), 1.0)]),
            (SelectionPlan::Ordered(ordered), vec![(key(100, "A", "G"), 1.0), (key(200, "C", "A"), 1.0)]),
            (by_keys([key(100, "T", "A"), VariantKey::new("1", 300)]), vec![(key(100, "T", "A"), 1.0), (key(300, "A", "G"), 2.0)]),
        ] {
            let expected: Vec<_> = expected.into_iter().map(|(key, copies)| (key, vec![copies])).collect();
            for dataset in [&annotated, &bare] {
                let mut source = dataset.block_source_with_plan(plan.clone()).expect("plan");
                for width in [1, 3] {
                    source.reset().expect("reset");
                    assert_eq!(drain(&mut source, width), expected, "{width} at a time");
                    let keys: Vec<_> = expected.iter().map(|(key, _)| key.clone()).collect();
                    assert_eq!(source.take_variant_keys(), Some(keys));
                    assert_eq!(source.n_variants(), expected.len());
                }
            }
        }
    }

    /// A variant matched with its alleles the other way round counts all but its own ALT, whether a
    /// record holds several, as at 100, or each has its own, as at 500.
    #[test]
    fn a_swapped_variant_counts_all_but_its_alt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = both(dir.path(), "reference", &vcf(2, "\
1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t1/2\t2/2
1\t200\t.\tA\tG,T\t.\t.\t.\tGT:DS\t1/2:0.8,1.1\t1:0.2,0.6
1\t300\t.\tA\tG,T\t.\t.\t.\tGP\t0,0,0,0,1,0\t0.25,0.25,0.5
1\t400\t.\tA\tG\t.\t.\t.\tGT\t0/0\t./.
1\t500\t.\tA\tG\t.\t.\t.\tGT\t1/0\t0/0
1\t500\t.\tA\tT\t.\t.\t.\tGT\t0/1\t1/1
"));
        // The GP of three values are of one allele, which counts twice.
        let expected: [&[f64]; 5] = [&[1.0, 2.0], &[1.2, 1.6], &[1.0, 1.5], &[2.0, f64::NAN], &[1.0, 2.0]];
        let keys = [100, 200, 300, 400, 500].map(|position| key(position, "G", "A"));
        for path in paths {
            let ordered = OrderedSelectionPlan::new(vec![0, 2, 4, 6, 7], vec![MatchKind::Swap; 5]);
            for plan in [SelectionPlan::Ordered(ordered), by_keys(keys.clone())] {
                let given = read(&path, plan);
                assert!(given.iter().map(|(key, _)| key).eq(&keys));
                assert_copies(&given, &expected);
            }
        }
    }

    /// Keys match in either order of their alleles or by their position alone, and those that no
    /// record holds are told, however far the pass has come when it is asked.
    #[test]
    fn keys_select_what_matches_and_tell_what_does_not() {
        let dir = tempfile::tempdir().expect("tempdir");
        let records = "1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\n1\t200\t.\tT\tC\t.\t.\t.\tGT\t0/0\n1\t300\t.\tG\tC\t.\t.\t.\tGT\t0/1\n";
        let dataset = VcfLikeDataset::open(write(dir.path(), "keys.vcf", &vcf(1, records))).expect("open");
        let filter = || VariantFilter::from_keys([key(100, "A", "G"), key(200, "C", "T"), key(300, "G", "T")]);
        let selection = dataset.select_variants(&filter()).expect("select");
        assert_eq!((selection.indices, selection.match_kinds), (vec![0, 1], vec![MatchKind::Exact, MatchKind::Swap]));
        assert_eq!((selection.keys, selection.missing), (vec![key(100, "A", "G"), key(200, "C", "T")], vec![key(300, "G", "T")]));
        let mut source = dataset.block_source_with_plan(SelectionPlan::ByKeys(Arc::new(filter()))).expect("plan");
        assert_eq!(source.n_variants(), 3);
        for take_keys_first in [false, true] {
            source.reset().expect("reset");
            assert_eq!(drain(&mut source, 10), [(key(100, "A", "G"), vec![0.0]), (key(200, "C", "T"), vec![2.0])]);
            assert_eq!(source.n_variants(), 2);
            if take_keys_first {
                source.take_variant_keys().expect("keys");
            }
            let outcome = source.take_selection_outcome().expect("a plan by keys has an outcome");
            assert_eq!(outcome.matched_keys, [key(100, "A", "G"), key(200, "C", "T")]);
            assert_eq!((outcome.missing_keys, outcome.requested_unique), (vec![key(300, "G", "T")], 3));
        }
    }

    /// Any part of a file, in blocks of any width, is the same part of all of it, also after a pass
    /// that was given up.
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
            let whole = read(&path, SelectionPlan::All);
            assert!(whole.iter().map(|(key, _)| key).eq(&keys));
            let dataset = VcfLikeDataset::open(&path).expect("open");
            assert_eq!(dataset.variant_count_hint(), None);
            for step in [2, 97] {
                let indices: Vec<usize> = (step / 2..keys.len()).step_by(step).collect();
                let part: Vec<_> = indices.iter().map(|&index| whole[index].clone()).collect();
                let mut source = dataset.block_source_with_plan(SelectionPlan::ByIndices(indices)).expect("plan");
                assert_eq!(source.n_variants(), part.len());
                for width in [1, 7, 5_000] {
                    source.reset().expect("reset");
                    let given = drain(&mut source, width);
                    assert!(given.iter().map(|(key, _)| key).eq(part.iter().map(|(key, _)| key)));
                    let same = given.iter().zip(&part).all(|((_, given), (_, expected))| alike(given, expected));
                    assert!(same, "every {step}th, {width} at a time");
                    source.reset().expect("reset");
                    source.next_block_into(1, &mut [0.0; PEOPLE]).expect("read a block");
                }
            }
            assert_eq!(dataset.variant_count_hint(), Some(keys.len()));
            assert_eq!(dataset.variant_keys_all().expect("keys"), keys);
        }
    }

    /// A folder with a part that is cut between two blocks, or inside the header of one, is refused
    /// by that part's name, wherever it stands, whether its variants or their calls are read.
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
        let count = |calls: bool| -> Result<usize, VariantIoError> {
            let dataset = VcfLikeDataset::open(dir.path())?;
            if !calls {
                return Ok(dataset.variant_keys_all()?.len());
            }
            let mut source = dataset.block_source()?;
            let mut read = 0;
            loop {
                match source.next_block_into(8, &mut [0.0; 8])? {
                    0 => return Ok(read),
                    filled => read += filled,
                }
            }
        };
        for calls in [false, true] {
            assert_eq!(count(calls).expect("whole parts"), parts.len());
            for (name, whole) in &parts {
                let last = whole.len() - EOF_BLOCK.len();
                for cut in [last, last + 1, last + 17] {
                    fs::write(dir.path().join(name), &whole[..cut]).expect("write a cut part");
                    let refused = count(calls).expect_err("a cut part").to_string();
                    assert!(refused.contains(name.as_str()), "{cut}: {refused}");
                }
                fs::write(dir.path().join(name), whole).expect("write a part");
            }
        }
    }

    /// Listing the variants reads no calls, so what is wrong with one stops only what decodes it.
    #[test]
    fn listing_the_variants_reads_no_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "calls.vcf", &vcf(1, "1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/x\n"));
        let dataset = VcfLikeDataset::open(&path).expect("open");
        assert_eq!(dataset.variant_keys_all().expect("keys"), [key(100, "A", "G"), key(200, "A", "G")]);
        let mut source = dataset.block_source().expect("plan");
        let refused = source.next_block_into(8, &mut [0.0; 8]).expect_err("a GT that is none").to_string();
        assert!(refused.contains("calls.vcf") && refused.contains("1:200"), "{refused}");
    }

    #[test]
    fn what_cannot_be_read_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let record = |position: usize| format!("1\t{position}\t.\tA\tG\t.\t.\t.\tGT\t0/1\n");
        let unsorted = write(dir.path(), "unsorted.vcf", &vcf(1, &(record(200) + &record(100))));
        let dataset = VcfLikeDataset::open(&unsorted).expect("open");
        for refused in [
            dataset.variant_keys_all().expect_err("unsorted"),
            dataset.block_source().expect("plan").next_block_into(8, &mut [0.0; 8]).expect_err("unsorted"),
        ] {
            let refused = refused.to_string();
            assert!(["unsorted.vcf", "200", "100"].iter().all(|part| refused.contains(part)), "{refused}");
        }
        let sorted = GenotypeDataset::open(write(dir.path(), "sorted.vcf", &vcf(1, &(record(100) + &record(200)))), None).expect("open");
        let ordered = |indices: &[usize], kinds: usize| SelectionPlan::Ordered(OrderedSelectionPlan::new(indices.to_vec(), vec![MatchKind::Exact; kinds]));
        for plan in [ordered(&[0, 1], 1), ordered(&[1, 0], 2), ordered(&[1, 1], 2)] {
            assert!(matches!(sorted.block_source_with_plan(plan), Err(GenotypeIoError::Variant(VariantIoError::Decode(_)))));
        }
        let beyond = sorted.block_source_with_plan(SelectionPlan::ByIndices(vec![0, 2]));
        assert!(matches!(beyond, Err(GenotypeIoError::Variant(VariantIoError::UnexpectedEof { expected: 2, actual: 1 }))));
    }
}
