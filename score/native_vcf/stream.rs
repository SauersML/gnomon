//! Native VCF and BCF scoring over batches of inflated bytes.
//!
//! A batch is read, inflated block by block on the rayon pool straight into one
//! buffer, and cut at record boundaries into parts. Each part's records are
//! filtered and decoded on the pool, and the decoded records are then taken in
//! input order, so every sum takes the same terms in the same sequence as a
//! one-record-at-a-time scan, and the first error raised is that scan's.

use super::{
    Builds, DecodeContext, DecodedRecord, Fit, Inside, NativeVcfScoreResult, RecordAccumulator, ReferenceBlock,
    ScoreRules, Share, decode_scored_bcf_record, decode_vcf_line, grown_bytes, names_no_alternate,
    native_result, scan_record,
};
use crate::files::VariantFormat;
use crate::keep::kept_people;
use crate::reader::bgzf::MAX_DATA_LEN;
use crate::reader::records::{Layout, bcf_record_len, check_end, complete_records, for_each_line, parts, read_u32};
use crate::reader::stream::{Bytes, InflatedStream, SOURCE_READ_LEN};
use crate::reader::{BLOCKS_PER_WORKER, VariantFile, check_same_samples};
use crate::score::pipeline::{MemoryBudget, format_bytes, thread_stack_bytes};
use crate::score::reference::Reference;
use crate::score::types::parse_chromosome_label;
use noodles_bcf::io::Reader as BcfReader;
use noodles_vcf::variant::record::AlternateBases as _;
use rayon::prelude::*;
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

type BoxError = Box<dyn Error + Send + Sync>;

/// Parts a batch is cut into per rayon worker, so one slow part leaves few workers idle.
const PARTS_PER_WORKER: usize = 4;

/// What the text and compressed buffers hold: the bytes each has touched, which it keeps, and
/// the bytes it may hold before it moves to a larger buffer.
#[derive(Clone, Copy)]
struct Buffers {
    text: usize,
    text_capacity: usize,
    compressed: usize,
    compressed_capacity: usize,
    /// The part of `compressed` that a gzip decoder holds, which it keeps.
    decoder: usize,
}

impl Buffers {
    /// What `text` and the compressed bytes of `stream` hold.
    fn of(stream: &InflatedStream, text: &Bytes) -> Self {
        let (compressed, compressed_capacity) = stream.compressed();
        Self {
            text: text.touched(),
            text_capacity: text.capacity(),
            compressed,
            compressed_capacity,
            // What a stream holds that is not in blocks is its gzip decoder's.
            decoder: if stream.is_bgzf() { 0 } else { compressed },
        }
    }
}

/// The bytes a buffer that has touched `held` bytes of `capacity` holds once it holds `needed`:
/// the most it has touched, and while it moves to a larger buffer, the one it moves from.
fn buffer_bytes(held: usize, capacity: usize, needed: usize) -> usize {
    held.max(needed).saturating_add(if needed > capacity { held } else { 0 })
}

/// A run that its memory budget cannot hold.
#[derive(Debug)]
struct Refusal {
    what: String,
    /// The least budget that holds it.
    least: usize,
    budget: usize,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} requires at least {}, exceeding the {} memory budget. Reduce the kept cohort or score panel.",
            self.what,
            format_bytes(self.least),
            format_bytes(self.budget),
        )
    }
}

impl Error for Refusal {}

/// What a native run holds against its memory budget, and so how large a batch it may take.
///
/// A run holds what the process held when the budget was read (the score rules, the header, the
/// kept people), the accumulator's sums and queues ([`RecordAccumulator::bytes`]), the stacks of
/// the pool's workers, what is fetched ahead of a remote file's reader, the text buffer, a BGZF
/// batch's compressed blocks with the source read ahead, what the accumulator holds between
/// batches, and the decoded records of a batch. Each scored record is counted before any of it is
/// allocated ([`super::scored_record_need`]), so a batch holds what its part of the budget holds,
/// and one that meets a record beyond it stops there. A batch is decoded while the one before it is taken, so what that batch's records took
/// of their shares counts as held while the next is sized and decoded. A batch is read at a size
/// whose records fit even were every one of them as short as a record carrying its samples can
/// be, and as needy as a record at the neediest position, or when that is not one block, at one
/// block, from buffers that gave back what larger batches grew them to. No batch reads while the
/// text still holds complete records. A larger batch may have read past the record it is refused
/// for, so its run is scanned again a block at a time ([`score_files`]), and what that is refused
/// for is what the records up to there need.
struct MemoryCharge {
    budget: MemoryBudget,
    sums: usize,
    stacks: usize,
    /// The most bytes fetched ahead of a remote file's reader, with their threads' stacks.
    fetched_ahead: usize,
    bgzf: bool,
    people: usize,
    scores: usize,
    threads: usize,
    /// The fewest bytes of text a record carrying its samples holds.
    shortest_record: usize,
    /// What a conforming record at the neediest and at the least needy position needs.
    most_need: usize,
    least_need: usize,
    parts: usize,
}

impl MemoryCharge {
    #[allow(clippy::too_many_arguments)]
    fn new(
        budget: MemoryBudget,
        layout: Layout<'_>,
        bgzf: bool,
        fetched_ahead: usize,
        samples: usize,
        people: usize,
        scores: usize,
        rules_by_key: &ScoreRules,
        threads: usize,
    ) -> Self {
        let (most_need, least_need) = super::position_needs(rules_by_key, people);
        Self {
            budget,
            sums: RecordAccumulator::bytes(people, scores, rules_by_key),
            stacks: threads.saturating_mul(thread_stack_bytes()),
            fetched_ahead,
            bgzf,
            people,
            scores,
            threads,
            shortest_record: shortest_record(layout, samples),
            most_need,
            least_need,
            parts: threads * PARTS_PER_WORKER,
        }
    }

    /// What a batch of `blocks` BGZF blocks holds to inflate them: its compressed blocks, the part
    /// of a block and the read ahead the last batch left, and one more read; each block's frame,
    /// output and flag, within 128 bytes; and each worker's libdeflate decompressor, within
    /// 32 KiB, with a block it inflates aside.
    fn compressed(&self, blocks: usize) -> usize {
        if self.bgzf {
            blocks
                .saturating_add(1)
                .saturating_mul(MAX_DATA_LEN + 128)
                .saturating_add(2 * SOURCE_READ_LEN)
                .saturating_add(self.threads.saturating_mul((32 << 10) + MAX_DATA_LEN))
        } else {
            0
        }
    }

    /// What the decoded records of a batch of `text` bytes may need: its parts' buffers, and for
    /// each record as short as a record carrying its samples can be, what a record at the
    /// neediest position needs, and four bytes a byte of text for the chromosome, REF and ALT
    /// copies a record takes with their allocations.
    fn planned(&self, text: usize) -> usize {
        (text / self.shortest_record.max(1))
            .saturating_mul(self.most_need)
            .saturating_add(text.saturating_mul(4))
            .saturating_add(self.parts.saturating_mul(super::part_need()))
    }

    /// What the run holds besides the decoded records, with `held` held between batches.
    fn fixed(&self, held: usize) -> usize {
        self.budget
            .resident_bytes()
            .saturating_add(self.sums)
            .saturating_add(self.stacks)
            .saturating_add(self.fetched_ahead)
            .saturating_add(held)
    }

    /// The bytes the run holds with `text` bytes of text over `blocks` new blocks, from
    /// `buffers`, with `held` held between batches.
    fn required(&self, text: usize, blocks: usize, buffers: Buffers, held: usize) -> usize {
        self.fixed(held)
            .saturating_add(buffer_bytes(buffers.text, buffers.text_capacity, text))
            .saturating_add(buffer_bytes(buffers.compressed, buffers.compressed_capacity, self.compressed(blocks)))
            .saturating_add(self.planned(text))
    }

    /// Refuses a run that cannot hold its sums and a batch of one record: the shortest record's
    /// text and a block read after it, and what a record at the least needy position needs.
    /// Nothing is allocated for either before this.
    fn check_floor(&self, buffers: Buffers) -> Result<(), BoxError> {
        let text = self.shortest_record.saturating_add(MAX_DATA_LEN);
        let batch = buffer_bytes(buffers.text, buffers.text_capacity, text)
            .saturating_add(buffer_bytes(buffers.compressed, buffers.compressed_capacity, self.compressed(1)))
            .saturating_add(super::part_need())
            .saturating_add(self.least_need);
        let required = self.fixed(0).saturating_add(batch);
        if required > self.budget.max_ram_bytes() {
            let what = format!(
                "Scoring {} people and {} scores ({} for their sums, {} for the stacks of {} threads, {} for a batch of one record, {} this process already holds)",
                self.people,
                self.scores,
                format_bytes(self.sums),
                format_bytes(self.stacks),
                self.threads,
                format_bytes(batch),
                format_bytes(self.budget.resident_bytes()),
            );
            return Err(self.refusal(what, required));
        }
        Ok(())
    }

    /// The most whole blocks, at most `limit`, the next batch may add to `leftover` bytes of text
    /// the last batch left, from `buffers`, with `held` held between batches: as many as fit the
    /// plan, or else one, when its text and one record at the least needy position fit, and its
    /// records are decoded while they fit.
    fn blocks(&self, leftover: usize, buffers: Buffers, held: usize, limit: usize) -> Result<usize, BoxError> {
        let fits = |blocks: usize| {
            self.required(leftover.saturating_add(blocks * MAX_DATA_LEN), blocks, buffers, held)
                <= self.budget.max_ram_bytes()
        };
        if fits(1) {
            // `required` grows with `blocks`, so the most that fit are found by bisection.
            let (mut low, mut high) = (1usize, limit.max(1));
            while low < high {
                let mid = low + (high - low).div_ceil(2);
                if fits(mid) { low = mid } else { high = mid - 1 }
            }
            return Ok(low);
        }
        // From released buffers: the leftover, once more should its buffer move, and the block.
        let one = self
            .fixed(held)
            .saturating_add(leftover.saturating_mul(2).saturating_add(MAX_DATA_LEN))
            .saturating_add(self.compressed(1).max(buffers.decoder))
            .saturating_add(self.parts.saturating_mul(super::part_need()).saturating_add(self.least_need));
        if one <= self.budget.max_ram_bytes() {
            return Ok(1);
        }
        Err(self.refusal(format!("A record longer than {leftover} bytes, with its decoded dosages,"), one))
    }

    /// What the run holds beside the decoded records of a batch, once it is read into `buffers`,
    /// with `held` held between batches.
    fn beside(&self, buffers: Buffers, held: usize) -> usize {
        self.fixed(held)
            .saturating_add(buffers.text)
            .saturating_add(buffers.compressed)
            .saturating_add(self.parts.saturating_mul(super::part_need()))
    }

    fn refusal(&self, what: String, least: usize) -> BoxError {
        Box::new(Refusal { what, least, budget: self.budget.max_ram_bytes() })
    }
}

/// The fewest bytes a record whose samples carry a value each holds: in VCF, nine one-byte
/// fields through FORMAT and a byte a sample, each but the last followed by a tab; in BCF, the
/// two lengths, 24 bytes of fixed site fields, an empty ID, one-byte REF and ALT, an empty
/// FILTER, and one FORMAT field's key, type and a byte a sample. A record carrying no value for
/// its samples (a missing FORMAT, or a field of no values) decodes every kept person missing,
/// and is counted as it is decoded.
fn shortest_record(layout: Layout<'_>, samples: usize) -> usize {
    match layout {
        Layout::Vcf => samples.saturating_mul(2).saturating_add(17),
        Layout::Bcf(_) => samples.saturating_add(41),
    }
}

/// The 1-based positions a score names on each chromosome, ascending.
struct ScoredPositions(BTreeMap<u8, Vec<u32>>);

impl ScoredPositions {
    fn of(rules_by_key: &ScoreRules) -> Self {
        let mut positions: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
        for &(chromosome, position) in &rules_by_key.positions {
            positions.entry(chromosome).or_default().push(position);
        }
        Self(positions)
    }

    /// Those on the sequence a file calls `name`.
    fn on(&self, name: &str) -> &[u32] {
        parse_chromosome_label(name)
            .ok()
            .and_then(|chromosome| self.0.get(&chromosome))
            .map_or(&[][..], Vec::as_slice)
    }
}

/// Scores the records of `file`, and of the files at `rest` after it, for the kept samples its
/// header lists, which every one of them must.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_files(
    mut file: VariantFile,
    rest: &[PathBuf],
    keep: Option<&Path>,
    score_names: Vec<String>,
    rules_by_key: &ScoreRules,
    reference: Option<&Reference>,
    builds: Option<&Builds>,
    set_failed_calls_missing: bool,
    budget: impl FnOnce() -> MemoryBudget,
) -> Result<NativeVcfScoreResult, BoxError> {
    if let Some(builds) = builds {
        builds.check(file.header(), file.path())?;
    }
    let all_samples: Vec<String> = file.sample_names().cloned().collect();
    if all_samples.is_empty() {
        let format_name = match file.format() {
            VariantFormat::Vcf => "VCF",
            VariantFormat::Bcf => "BCF",
        };
        return Err(format!("{format_name} contains no samples.").into());
    }
    let kept_indices = kept_people(keep, all_samples.iter().map(String::as_str))?;
    let person_iids: Vec<String> = kept_indices
        .iter()
        .map(|&idx| all_samples[idx].clone())
        .collect();
    let in_block: Vec<AtomicBool> = rules_by_key.positions.iter().map(|_| AtomicBool::new(false)).collect();
    let context = DecodeContext {
        rules_by_key,
        kept_indices: &kept_indices,
        score_names: &score_names,
        reference,
        set_failed_calls_missing,
        in_block: &in_block,
    };
    // They are gathered only for a file that has an index.
    let positions = OnceCell::new();
    let seek = |file: &mut VariantFile| {
        file.seek(|name| positions.get_or_init(|| ScoredPositions::of(rules_by_key)).on(name));
    };
    let first = file.path().to_path_buf();
    seek(&mut file);
    // What is held so far (rules, header, people) is read with the budget, before the sums and
    // the first batch are allocated; a run that cannot hold them refuses here.
    let budget = budget();
    // Takes every record of `file` and of the rest into `sums`, in batches of at most so many blocks.
    let scan = |mut file: VariantFile, batch_blocks: usize, sums: &mut Option<_>| -> Result<(), BoxError> {
        for next in rest {
            scan_file(file, all_samples.len(), &context, budget, batch_blocks, sums)?;
            file = VariantFile::open(next)?;
            check_same_samples(&all_samples, &file)?;
            seek(&mut file);
        }
        scan_file(file, all_samples.len(), &context, budget, batch_blocks, sums)
    };
    let mut sums = None;
    let mut scanned = scan(file, rayon::current_num_threads().max(1) * BLOCKS_PER_WORKER, &mut sums);
    if sums.is_some() && scanned.as_ref().is_err_and(|refused| refused.is::<Refusal>()) {
        // The input is read again a block at a time, holding the least any scan holds at a record.
        eprintln!("> The memory budget is tight: reading the input again in smaller steps.");
        sums = None;
        let mut file = VariantFile::open(&first)?;
        check_same_samples(&all_samples, &file)?;
        seek(&mut file);
        scanned = scan(file, 1, &mut sums);
    }
    scanned?;
    let (totals, report) = sums.expect("a scanned file leaves its sums").finish(&context)?;
    Ok(native_result(totals, report, person_iids, score_names))
}

/// Takes the records of `file`, whose header lists `samples` people, into `accumulator`, which
/// the first file's scan makes once its plan is known to fit the budget.
fn scan_file<'a>(
    mut file: VariantFile,
    samples: usize,
    context: &DecodeContext<'a>,
    budget: MemoryBudget,
    batch_blocks: usize,
    accumulator: &mut Option<RecordAccumulator<'a>>,
) -> Result<(), BoxError> {
    let path = file.path().to_path_buf();
    let (layout, stream, text, at_end) = file.split();
    let people = context.kept_indices.len();
    let charge = MemoryCharge::new(
        budget,
        layout,
        stream.is_bgzf(),
        stream.fetched_ahead(),
        samples,
        people,
        context.score_names.len(),
        context.rules_by_key,
        rayon::current_num_threads().max(1),
    );
    charge.check_floor(Buffers::of(stream, text))?;
    if accumulator.is_none() {
        let empty = Buffers {
            text: 0,
            text_capacity: 0,
            compressed: 0,
            compressed_capacity: 0,
            decoder: 0,
        };
        eprintln!(
            "> Native plan: {} budget, {} for the sums, {} already resident, up to {} to decode a record, {} for a full batch of {batch_blocks} blocks.",
            format_bytes(charge.budget.max_ram_bytes()),
            format_bytes(charge.sums),
            format_bytes(charge.budget.resident_bytes()),
            format_bytes(charge.most_need),
            format_bytes(charge.required(batch_blocks * MAX_DATA_LEN, batch_blocks, empty, 0) - charge.fixed(0)),
        );
    }
    let accumulator = accumulator
        .get_or_insert_with(|| RecordAccumulator::new(context.rules_by_key, context.score_names, people));
    let mut reading = Reading {
        // The records the header's last block holds past the header are taken before more is
        // read, so that besides its new blocks a batch holds at most the part of one record the
        // last left.
        read: text.filled().is_empty(),
        stream,
        bytes: text,
        at_end,
        source_error: None,
    };
    let plan = BatchPlan {
        charge: &charge,
        layout,
        batch_blocks,
        context,
    };
    // Batch i is taken and applied while batch i + 1 is read, sized and decoded. Batch i + 1
    // starts once batch i is decoded and cut, so nothing past a cut is decoded ahead; it is sized
    // with what batch i's records took of their shares counted as held, so the two in flight fit
    // the budget together; and it is acted on only after batch i is taken, so the terms and the
    // first error are a one-batch-at-a-time scan's. A batch i + 1 refused beside batch i is read
    // again once batch i is taken, with nothing else held, so a run is refused only where one
    // batch at a time is.
    let mut batch = next_batch(&mut reading, &plan, accumulator.held_bytes())?;
    loop {
        let Batch {
            records,
            complete,
            broken,
            ends,
            source_error,
            used,
        } = batch;
        let (taken, next) = if ends {
            (take_batch(accumulator, records), None)
        } else {
            let held = accumulator.held_bytes().saturating_add(used);
            let (taken, next) = rayon::join(
                || take_batch(accumulator, records),
                || next_batch(&mut reading, &plan, held),
            );
            (taken, Some(next))
        };
        taken?;
        if let Some(err) = source_error {
            return Err(format!("Reading '{}': {err}", path.display()).into());
        }
        let Some(next) = next else {
            return check_end(layout, reading.bytes.filled(), complete, broken, samples)
                .map_err(|err| format!("Reading '{}': {err}", path.display()).into());
        };
        batch = match next {
            Ok(next) => next,
            Err(_) => {
                accumulator.release();
                next_batch(&mut reading, &plan, accumulator.held_bytes())?
            }
        };
    }
}

/// The input as it is read: its stream and text, and what reading it has met.
struct Reading<'f> {
    stream: &'f mut InflatedStream,
    bytes: &'f mut Bytes,
    at_end: &'f mut bool,
    /// Whether the next batch reads before it decodes: not while the text holds complete records.
    read: bool,
    source_error: Option<io::Error>,
}

/// What sizing and decoding a batch needs besides the input.
struct BatchPlan<'a, 'h, 'r> {
    charge: &'a MemoryCharge,
    layout: Layout<'h>,
    batch_blocks: usize,
    context: &'a DecodeContext<'r>,
}

/// One batch's records, decoded and cut, with what reading them met.
struct Batch {
    /// The records to take, in input order, in the vectors their parts decoded them into.
    records: Vec<Vec<DecodedRecord>>,
    /// How many leading bytes of the text held the batch's complete records.
    complete: usize,
    /// Whether a record after them states that it is empty, which no record is.
    broken: bool,
    /// Whether the scan ends with this batch: the input is exhausted or a read failed, and
    /// nothing it holds waits for the next. Its text is then left unconsumed.
    ends: bool,
    /// The failed read the scan ends on, returned once the batch is taken.
    source_error: Option<io::Error>,
    /// What its kept parts hold: what their records took of their shares (what they hold decoded,
    /// and once taken), and each part's vector.
    used: usize,
}

/// Reads, sizes and decodes the next batch with `held` held besides it, cuts it before the first
/// record its share cannot hold, and drops the bytes of the records it takes from the text unless
/// the scan ends with it. A batch refused leaves the reading as a batch read with less held
/// continues it: from the text it was refused in, or when no block fit, from before its read.
/// It is refused from buffers that hold only what is still to be used.
fn next_batch(
    reading: &mut Reading<'_>,
    plan: &BatchPlan<'_, '_, '_>,
    held: usize,
) -> Result<Batch, BoxError> {
    let Reading {
        stream,
        bytes,
        at_end,
        read,
        source_error,
    } = reading;
    let charge = plan.charge;
    let layout = plan.layout;
    if *read && !**at_end && source_error.is_none() {
        let blocks = charge.blocks(bytes.filled().len(), Buffers::of(stream, bytes), held, plan.batch_blocks)?;
        if blocks == 1 {
            stream.release(bytes, MAX_DATA_LEN);
        }
        match stream.fill(bytes, blocks) {
            Ok(more) => **at_end = !more,
            Err(err) => *source_error = Some(err),
        }
    }
    // What the batch's records may allocate.
    let beside = charge.beside(Buffers::of(stream, bytes), held);
    let allowance = charge.budget.max_ram_bytes().saturating_sub(beside);
    let filled = bytes.filled();
    // A read that failed leaves its last record unread, as noodles leaves it.
    let (complete, broken) = complete_records(layout, filled, **at_end);
    let records = &filled[..complete];
    // Each part may allocate its share of the allowance, by its share of the text.
    let ranges = parts(layout, records, charge.parts);
    let share = |len: usize| Share {
        left: (allowance as u128 * len as u128 / complete.max(1) as u128) as usize,
    };
    let decoded: Vec<DecodedPart> = ranges
        .par_iter()
        .map(|range| decode_part(layout, &records[range.clone()], plan.context, share(range.len())))
        .collect();
    // The records before the first one a part could not hold are taken; the rest wait.
    let mut kept = Vec::new();
    let mut taken = complete;
    let mut used = 0usize;
    let mut cut = false;
    for (range, part) in ranges.iter().zip(decoded) {
        kept.push(part.records);
        used = used
            .saturating_add(part.used)
            .saturating_add(super::part_need());
        if let Some((offset, _, _)) = part.cut {
            taken = range.start + offset;
            cut = true;
            break;
        }
    }
    if cut && taken == 0 {
        // The first record needs more than its part's share: the records are decoded in turn, from
        // released buffers, with all that the batch may allocate.
        stream.release(bytes, 0);
        let beside = charge.beside(Buffers::of(stream, bytes), held);
        let share = Share { left: charge.budget.max_ram_bytes().saturating_sub(beside) };
        let part = decode_part(layout, &bytes.filled()[..complete], plan.context, share);
        taken = match part.cut {
            Some((0, need, locus)) => {
                // Read again once less is held, the batch decodes this text before it reads more.
                *read = false;
                // What the record took before the part of it that did not fit counts too.
                let need = part.used.saturating_add(need);
                let what = format!("Scoring {locus}, with {} for its decoded dosages,", format_bytes(need));
                return Err(charge.refusal(what, beside.saturating_add(need)));
            }
            Some((offset, _, _)) => offset,
            None => complete,
        };
        kept.push(part.records);
        used = used
            .saturating_add(part.used)
            .saturating_add(super::part_need());
    }
    *read = taken == complete;
    let ends = *read && (source_error.is_some() || **at_end || broken);
    if !ends {
        bytes.consume(taken);
    }
    Ok(Batch {
        records: kept,
        complete,
        broken,
        ends,
        source_error: if ends { source_error.take() } else { None },
        used,
    })
}

/// Takes a batch's records in input order and adds their terms to the sums.
fn take_batch(
    accumulator: &mut RecordAccumulator<'_>,
    records: Vec<Vec<DecodedRecord>>,
) -> Result<(), BoxError> {
    for mut record in records.into_iter().flatten() {
        accumulator.take(&mut record)?;
    }
    accumulator.apply();
    Ok(())
}

/// Decodes one part's records that the scorer acts on: every record at a scored
/// position or with one inside its block, up to and including the first record that raises an error, and
/// before the first record whose need does not fit `share`.
fn decode_part(layout: Layout<'_>, bytes: &[u8], context: &DecodeContext<'_>, mut share: Share) -> DecodedPart {
    let limit = share.left;
    let mut decoded = Vec::new();
    let mut cut = None;
    match layout {
        Layout::Vcf => {
            let mut start = 0usize;
            for_each_line(bytes, |line, ascii| {
                let offset = start;
                start += line.len();
                let text = line.strip_suffix(b"\n").unwrap_or(line);
                let scanned = scan_record(text, ascii, context.rules_by_key);
                let taken = decode_scanned(scanned, context, &mut decoded, |inside, record| {
                    decode_vcf_line(line, inside, context, record, &mut share)
                });
                if let ControlFlow::Break(beyond) = taken {
                    cut = beyond.map(|(need, locus)| (offset, need, locus));
                    return false;
                }
                true
            });
        }
        Layout::Bcf(header) => {
            let mut reader = BcfRecordReader::default();
            let mut start = 0usize;
            while start < bytes.len() {
                let end = start + bcf_record_len(bytes, start);
                let bytes = &bytes[start..end];
                if let Some(need) = reader.grow(bytes.len(), &mut share) {
                    cut = Some((start, need, format!("a record of {} bytes", bytes.len())));
                    break;
                }
                let taken = match reader.scan(bytes, header, context.rules_by_key) {
                    Ok(scanned) => decode_scanned(scanned, context, &mut decoded, |inside, record| {
                        reader.decode(bytes, header, inside, context, record, &mut share)
                    }),
                    Err(err) => {
                        decoded.push(DecodedRecord { error: Some(err), ..DecodedRecord::default() });
                        ControlFlow::Break(None)
                    }
                };
                match taken {
                    ControlFlow::Continue(()) => start = end,
                    ControlFlow::Break(beyond) => {
                        cut = beyond.map(|(need, locus)| (start, need, locus));
                        break;
                    }
                }
            }
        }
    }
    DecodedPart {
        records: decoded,
        cut,
        used: limit - share.left,
    }
}

/// A part's decoded records, and where it stopped when a record did not fit its share.
struct DecodedPart {
    records: Vec<DecodedRecord>,
    /// The offset in the part of the first record left undecoded, with what it needs and where
    /// it is.
    cut: Option<(usize, usize, String)>,
    /// The bytes its records' needs took from its share: what they hold decoded, and once taken.
    used: usize,
}

/// Decodes with `decode` what the scorer acts on of a record that was `scanned` as skippable or not
/// and as this block: the record itself, and its calls at the scored positions inside the block
/// whose base the reference gives. It ends its part when it fails, since nothing after it is
/// scored, and when it does not fit, giving what it needs and where it is, with nothing of it kept.
fn decode_scanned(
    (skippable, block): (bool, Option<ReferenceBlock>),
    context: &DecodeContext<'_>,
    decoded: &mut Vec<DecodedRecord>,
    mut decode: impl FnMut(Option<Inside>, &mut DecodedRecord) -> Result<Fit, BoxError>,
) -> ControlFlow<Option<(usize, String)>> {
    let kept = decoded.len();
    let (inside, refused) = match block.map(|block| context.inside(block)).transpose() {
        Ok(inside) => (inside.unwrap_or_default(), None),
        Err(err) => (Vec::new(), Some(err)),
    };
    for inside in (!skippable).then_some(None).into_iter().chain(inside.into_iter().map(Some)) {
        let mut record = DecodedRecord::default();
        match decode(inside, &mut record) {
            Ok(Fit::Beyond { need, locus }) => {
                decoded.truncate(kept);
                return ControlFlow::Break(Some((need, locus)));
            }
            Ok(Fit::Decoded) => {}
            Err(err) => record.error = Some(err),
        }
        record.block_start = inside.map(|inside| inside.start);
        let failed = record.error.is_some();
        if failed || record.key.is_some() {
            decoded.push(record);
        }
        if failed {
            return ControlFlow::Break(None);
        }
    }
    let Some(err) = refused else {
        return ControlFlow::Continue(());
    };
    decoded.push(DecodedRecord { error: Some(err.into()), ..DecodedRecord::default() });
    ControlFlow::Break(None)
}

/// Reads BCF records as noodles reads them, copying a record's samples only when
/// the record is scored.
#[derive(Default)]
struct BcfRecordReader {
    /// A record read with its samples left out, which noodles checks as it
    /// checks any record, so a skipped record raises the errors noodles raises.
    site: noodles_bcf::Record,
    site_bytes: Vec<u8>,
    record: noodles_bcf::Record,
    /// The longest record these buffers have held.
    longest: usize,
}

impl BcfRecordReader {
    /// Makes room for a record of `len` bytes from `share`, or gives what it needs beyond that. A
    /// record longer than any before it grows the reader's four buffers (the site's bytes, the
    /// site's fields, the record's fields and its samples), each at most as `grown_bytes` counts it.
    fn grow(&mut self, len: usize, share: &mut Share) -> Option<usize> {
        if len <= self.longest {
            return None;
        }
        let grown = 4 * (grown_bytes(len, 1) - grown_bytes(self.longest, 1));
        if !share.take(grown) {
            return Some(grown);
        }
        self.longest = len;
        None
    }

    /// What [`scan_record`] gives for a VCF line, of the complete record `bytes`.
    fn scan(
        &mut self,
        bytes: &[u8],
        header: &noodles_vcf::Header,
        rules_by_key: &ScoreRules,
    ) -> Result<(bool, Option<ReferenceBlock>), BoxError> {
        let site_len = read_u32(bytes, 0).expect("a complete record has a site length");
        self.site_bytes.clear();
        self.site_bytes.extend_from_slice(&bytes[..4]);
        self.site_bytes.extend_from_slice(&0u32.to_le_bytes());
        self.site_bytes.extend_from_slice(&bytes[8..8 + site_len]);
        BcfReader::from(&self.site_bytes[..]).read_record(&mut self.site)?;

        let chromosome = self.site.reference_sequence_name(header.string_maps())?;
        let Ok(chr) = parse_chromosome_label(chromosome) else {
            return Ok((true, None));
        };
        let Some(start) = self.site.variant_start() else {
            return Ok((true, None));
        };
        let start = start?.get() as u32;
        let alternates = self.site.alternate_bases();
        let mut block = None;
        if alternates.len() < 2 && alternates.iter().all(|alternate| alternate.is_ok_and(names_no_alternate)) {
            let reference_bases = self.site.reference_bases();
            let reference: &[u8] = reference_bases.as_ref();
            // How many bases the record spans, to its END.
            let span = read_u32(bytes, 16).and_then(|span| i32::try_from(span).ok()).unwrap_or(0);
            block = Some(ReferenceBlock {
                chromosome: chr,
                start,
                base: reference.first().copied().unwrap_or(b'N'),
                first: start.saturating_add(reference.len() as u32),
                last: start.saturating_add(span as u32).saturating_sub(1),
            });
        }
        Ok((!rules_by_key.contains_key(&(chr, start)), block))
    }

    /// Decodes the complete record `bytes` into `decoded`, as `decode_scored_bcf_record` decodes a
    /// record noodles read, when it fits `share`.
    fn decode(
        &mut self,
        bytes: &[u8],
        header: &noodles_vcf::Header,
        inside: Option<Inside>,
        context: &DecodeContext<'_>,
        decoded: &mut DecodedRecord,
        share: &mut Share,
    ) -> Result<Fit, BoxError> {
        BcfReader::from(bytes).read_record(&mut self.record)?;
        decode_scored_bcf_record(&self.record, header, inside, context, decoded, share)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::cohort_files;
    use super::super::*;
    use super::{BoxError, Bytes, InflatedStream, Layout, MAX_DATA_LEN, Refusal, VariantFile, for_each_line, score_files};
    use crate::keep::kept_people;
    use crate::reader::bgzf;
    use crate::reader::index::tests::index_vcf;
    use crate::reader::object::Object;
    use std::sync::Arc;
    use std::io::Write as _;

    /// SplitMix64 draws.
    struct Draws(u64);

    impl Draws {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n as u64) as usize
        }

        fn pick(&mut self, items: &[&'static str]) -> &'static str {
            items[self.below(items.len())]
        }
    }

    /// Buffers that hold nothing yet.
    const EMPTY: super::Buffers = super::Buffers {
        text: 0,
        text_capacity: 0,
        compressed: 0,
        compressed_capacity: 0,
        decoder: 0,
    };

    /// The charge is the stated sum of its terms (#2396). A batch takes the most blocks whose
    /// records fit the plan, else one when its text and one record at the least needy position
    /// fit, and refuses otherwise; the floor holds at its value and refuses one byte below it.
    #[test]
    fn the_charge_plans_batches_and_refuses_below_its_floor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let score_path = dir.path().join("score.gnomon.tsv");
        std::fs::write(
            &score_path,
            "variant_id\teffect_allele\tother_allele\tS\n1:100\tG\tA\t0.5\n1:100\tT\tA\t1\n1:200\tC\t.\t2\n",
        )
        .expect("write score");
        let (_, rules) = load_score_rules(std::slice::from_ref(&score_path), None, false).expect("rules");
        let (samples, held, fetched, threads) = (10, 4096, 700, 2);
        let charge = |max| {
            let budget = MemoryBudget::of(max, held);
            super::MemoryCharge::new(budget, Layout::Vcf, true, fetched, samples, samples, 1, &rules, threads)
        };
        // The terms, stated apart from the code.
        let shortest = 17 + 2 * samples;
        let (most, least) = position_needs(&rules, samples);
        assert!(least < most, "the effect-only position needs less than the two-rule one");
        let parts = threads * 4;
        let planned = |text: usize| text / shortest * most + 4 * text + parts * part_need();
        let compressed = |blocks: usize| (blocks + 1) * (65_536 + 128) + 2 * (1 << 20) + threads * ((32 << 10) + 65_536);
        let fixed = |between: usize| {
            held + fetched + RecordAccumulator::bytes(samples, 1, &rules) + threads * crate::score::pipeline::thread_stack_bytes() + between
        };
        let required = |text: usize, blocks: usize, between: usize| fixed(between) + text + compressed(blocks) + planned(text);
        assert_eq!(charge(usize::MAX).required(100_000, 2, EMPTY, 500), required(100_000, 2, 500));

        let leftover = 300;
        let three = required(leftover + 3 * 65_536, 3, 500);
        assert_eq!(charge(three).blocks(leftover, EMPTY, 500, 64).expect("three fit"), 3);
        assert_eq!(charge(three + 1).blocks(leftover, EMPTY, 500, 64).expect("three fit"), 3);
        assert_eq!(charge(three).blocks(leftover, EMPTY, 500, 2).expect("the limit"), 2);
        let one = fixed(500) + 2 * leftover + 65_536 + compressed(1) + parts * part_need() + least;
        assert!(one < required(leftover + 65_536, 1, 500), "one record needs less than the plan");
        assert_eq!(charge(one).blocks(leftover, EMPTY, 500, 64).expect("one block"), 1);
        let refused = charge(one - 1).blocks(leftover, EMPTY, 500, 64).expect_err("not one block fits");
        assert!(refused.to_string().starts_with("A record longer than 300 bytes"), "{refused}");
        assert_eq!(least_of(&refused), one);
        // A buffer that must move to a larger one holds the one it moves from as well.
        let grown = super::Buffers {
            text: 70_000,
            text_capacity: 70_000,
            ..EMPTY
        };
        assert_eq!(
            charge(usize::MAX).required(100_000, 2, grown, 500),
            required(100_000, 2, 500) + 70_000
        );
        // What one block needs is the same from buffers that larger batches grew.
        let refused = charge(one - 1).blocks(leftover, grown, 500, 64).expect_err("not one block fits");
        assert_eq!(least_of(&refused), one);
        assert_eq!(charge(one).blocks(leftover, grown, 500, 64).expect("one block"), 1);

        let floor = fixed(0) + shortest + 65_536 + compressed(1) + part_need() + least;
        assert!(charge(floor).check_floor(EMPTY).is_ok());
        let refused = charge(floor - 1).check_floor(EMPTY).expect_err("one byte below the floor");
        assert_eq!(least_of(&refused), floor);

        let read = super::Buffers {
            text: 200_000,
            text_capacity: 262_144,
            compressed: 3 << 20,
            compressed_capacity: 4 << 20,
            decoder: 0,
        };
        assert_eq!(charge(0).beside(read, 500), fixed(500) + 200_000 + (3 << 20) + parts * part_need());
    }

    /// A batch refused beside another leaves the reading as a batch read with less held continues
    /// it (#2362): the batch decoded while one is taken reads a block, and its first record needs
    /// a byte more than it may allocate beside what that one holds; read again with nothing held,
    /// it decodes that record from the text it was refused in, and reads nothing more.
    #[test]
    fn a_batch_refused_beside_another_decodes_its_text_once_less_is_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let names: Vec<String> = (0..20).map(|sample| format!("s{sample}")).collect();
        let calls = ["0|1"; 20].join("\t");
        let lines = "##fileformat=VCFv4.2\n##contig=<ID=1>\n\
                     ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
        let columns = format!(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{}\n",
            names.join("\t")
        );
        // A header of one block, so the batch after it starts a block.
        let pad = 65_536 - lines.len() - columns.len() - "##pad=\n".len();
        let header = format!("{lines}##pad={}\n{columns}", "x".repeat(pad));
        let bases = ["A", "C", "G", "T"];
        let alts = (0..60)
            .map(|index| {
                format!(
                    "C{}{}{}",
                    bases[index / 16],
                    bases[index / 4 % 4],
                    bases[index % 4]
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let light: String = (101..=1_100)
            .map(|position| format!("1\t{position}\t.\tA\tG\t.\t.\t.\tGT\t{calls}\n"))
            .collect();
        let body = format!("1\t100\t.\tA\t{alts}\t.\t.\t.\tGT\t{calls}\n{light}");
        let path = dir.path().join("cohort.vcf");
        std::fs::write(&path, format!("{header}{body}")).expect("write vcf");
        let rows: String = (101..=1_100)
            .map(|position| format!("1:{position}\tG\tA\t0.5\n"))
            .collect();
        let score = format!("variant_id\teffect_allele\tother_allele\tS\n1:100\tA\t.\t1\n{rows}");
        let score_path = dir.path().join("score.gnomon.tsv");
        std::fs::write(&score_path, score).expect("write score");
        let (score_names, rules) =
            load_score_rules(std::slice::from_ref(&score_path), None, false).expect("rules");
        let (start, end) = rules
            .ranges
            .values()
            .copied()
            .find(|&(start, end)| {
                rules.rules[start..end]
                    .iter()
                    .any(|rule| names_no_single_other_allele(rules.allele(rule.other_allele)))
            })
            .expect("the position whose rule names no other allele");
        let score_rules = &rules.rules[start..end];
        let alleles = || alt_alleles_of(&alts);
        let need = scored_record_need(&rules, start, score_rules, 20, "1", "A", alleles);

        let budget = 1 << 30;
        let limits = MemoryBudget::of(budget, 0);
        let charge = super::MemoryCharge::new(limits, Layout::Vcf, false, 0, 20, 20, 1, &rules, 1);
        let kept: Vec<usize> = (0..20).collect();
        let context = DecodeContext {
            rules_by_key: &rules,
            kept_indices: &kept,
            score_names: &score_names,
            reference: None,
            set_failed_calls_missing: false,
            in_block: &[],
        };
        let plan = super::BatchPlan {
            charge: &charge,
            layout: Layout::Vcf,
            batch_blocks: 1,
            context: &context,
        };
        let mut stream = whole(&path);
        let mut bytes = Bytes::default();
        assert!(stream.fill(&mut bytes, 1).expect("read the header"));
        assert_eq!(bytes.filled(), header.as_bytes());
        bytes.consume(header.len());
        let mut at_end = false;
        let mut reading = super::Reading {
            stream: &mut stream,
            bytes: &mut bytes,
            at_end: &mut at_end,
            read: true,
            source_error: None,
        };
        // Held beside the batch, what leaves its one block of text a byte short of the record.
        let stack = crate::score::pipeline::thread_stack_bytes();
        let fixed = RecordAccumulator::bytes(20, 1, &rules) + stack;
        let held = budget - fixed - 65_536 - 4 * part_need() - (need - 1);
        let refused = super::next_batch(&mut reading, &plan, held)
            .err()
            .expect("refused beside");
        assert!(refused.to_string().starts_with("Scoring 1:100, with"), "{refused}");
        assert_eq!(least_of(&refused), budget + 1);
        assert_eq!(
            reading.bytes.filled().len(),
            65_536,
            "the batch read its block"
        );

        let batch = super::next_batch(&mut reading, &plan, 0).expect("decoded with nothing held");
        let first = batch.records.iter().flatten().next().expect("a record");
        assert_eq!(first.position, 100);
        assert!(!batch.ends);
        assert_eq!(
            reading.bytes.filled().len() + batch.complete,
            65_536,
            "it read nothing more"
        );
    }

    /// A record carrying one one-byte ALT allele for each rule at its position, with a one-byte
    /// chromosome and REF, needs what the plan charges a record at that position.
    #[test]
    fn a_conforming_record_needs_what_its_position_is_planned_to() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (rows, (reference, alternates)) in [
            ("1:100\tG\tA\t0.5\n1:100\tT\tA\t1\n", ("A", "G,T")),
            ("1:200\tC\t.\t2\n", ("C", "T")),
        ] {
            let score_path = dir.path().join("score.gnomon.tsv");
            std::fs::write(&score_path, format!("variant_id\teffect_allele\tother_allele\tS\n{rows}"))
                .expect("write score");
            let (_, rules) = load_score_rules(std::slice::from_ref(&score_path), None, false).expect("rules");
            let &(start, end) = rules.ranges.values().next().expect("one position");
            let score_rules = &rules.rules[start..end];
            let need = scored_record_need(
                &rules,
                start,
                score_rules,
                12,
                "1",
                reference,
                || alt_alleles_of(alternates),
            );
            assert_eq!(position_needs(&rules, 12), (need, need), "{rows}");
        }
    }

    /// Live heap bytes, counted while `COUNTING` is set, and the most since `PEAK` was reset.
    /// The lib's tests share one allocator, so the counts are read only in a process that runs
    /// one test.
    struct CountingAllocator;

    static COUNTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static LIVE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
    static PEAK: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

    fn count(bytes: isize) {
        use std::sync::atomic::Ordering::Relaxed;
        if COUNTING.load(Relaxed) {
            let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
            PEAK.fetch_max(live, Relaxed);
        }
    }

    unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            count(layout.size() as isize);
            unsafe { std::alloc::System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
            count(layout.size() as isize);
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
            // A buffer that grows is counted until its move is done; one that shrinks stays in place.
            let (before, after) = (layout.size() as isize, size as isize);
            count(if after > before { after } else { after - before });
            let moved = unsafe { std::alloc::System.realloc(ptr, layout, size) };
            count(if after > before { -before } else { 0 });
            moved
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
            count(-(layout.size() as isize));
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    /// The least budget the refusal `err` names.
    fn least_of(err: &BoxError) -> usize {
        err.downcast_ref::<Refusal>().unwrap_or_else(|| panic!("not a refusal: {err}")).least
    }

    /// Scores the files at `paths` with the rules of the scores `names` within a budget of `budget`
    /// bytes, read while this process holds nothing it counts, and gives what the run added to the
    /// heap at most.
    fn counted_run(
        paths: &[PathBuf],
        names: &[String],
        rules: &ScoreRules,
        budget: usize,
    ) -> (Result<NativeVcfScoreResult, BoxError>, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let file = match VariantFile::open(&paths[0]) {
            Ok(file) => file,
            Err(err) => return (Err(err), 0),
        };
        let base = std::sync::atomic::AtomicIsize::new(0);
        let result = score_files(file, &paths[1..], None, names.to_vec(), rules, None, None, false, || {
            let live = LIVE.load(Relaxed);
            base.store(live, Relaxed);
            PEAK.store(live, Relaxed);
            COUNTING.store(true, Relaxed);
            MemoryBudget::of(budget, 0)
        });
        COUNTING.store(false, Relaxed);
        let added = PEAK.load(Relaxed) - base.load(Relaxed);
        (result, usize::try_from(added).unwrap_or(0))
    }

    /// The memory budget bounds the heap a native run allocates (#2396), over cohorts whose
    /// decoded records dwarf their text: one sample at a time, dosages of forty, multiallelic
    /// records at a position where a rule names no single other allele, records of a thousand ALTs
    /// that need more than the batches of several blocks before them, split multiallelic records,
    /// some repeated, whose sites build columns for a REF-effect row and a repeated ALT, the same
    /// reporting the rows it does not score (--unmatched-report), and 500 scores at every
    /// position; each as plain VCF, BGZF VCF and BCF; and the thousand ALTs again in three files
    /// read by their indexes. A budget too small for the sums refuses before
    /// allocating anything. Every refusal names a larger budget, up to the least one that runs: one
    /// byte below it, the refusal names it (#2409), and at it and above it the run scores what an
    /// unbounded run scores, adding no more to the heap than its budget.
    #[test]
    fn the_budget_bounds_the_heap_a_native_run_allocates() {
        const CHILD: &str = "GNOMON_NATIVE_HEAP_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args([
                    "--exact",
                    "score::native_vcf::stream::tests::the_budget_bounds_the_heap_a_native_run_allocates",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .expect("run the counted scoring alone");
            assert!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "counted scoring failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let stacks = rayon::current_num_threads() * crate::score::pipeline::thread_stack_bytes();
        let header = |samples: usize| {
            let names: Vec<String> = (0..samples).map(|sample| format!("s{sample}")).collect();
            format!(
                "##fileformat=VCFv4.2\n##contig=<ID=1>\n\
                 ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                 ##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n\
                 #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{}\n",
                names.join("\t")
            )
        };
        let calls = |samples: usize, position: usize, values: [&str; 3]| -> String {
            (0..samples).map(|sample| values[(sample + position) % 3]).collect::<Vec<_>>().join("\t")
        };
        // Four cohorts, each with its score rows.
        let one_sample: String = (1..=20_000)
            .map(|position| format!("1\t{position}\t.\tA\tG\t.\t.\t.\tDS\t{}\n", ["0", "1", "2"][position % 3]))
            .collect();
        let one_sample_rows: String = (1..=20_000).map(|position| format!("1:{position}\tG\tA\t0.5\n")).collect();
        let dosages: String = (1..=2_000)
            .map(|position| {
                format!("1\t{position}\t.\tA\tG\t.\t.\t.\tGT:DS\t{}\n", calls(40, position, ["0|0:0", "0|1:0.9", "1|1:1.8"]))
            })
            .collect();
        let dosage_rows: String = (1..=2_000).step_by(2).map(|position| format!("1:{position}\tG\tA\t0.5\n")).collect();
        let bases = ["A", "C", "G", "T"];
        let alternates: Vec<String> =
            (0..60).map(|index| format!("C{}{}{}", bases[index / 16], bases[index / 4 % 4], bases[index % 4])).collect();
        let multiallelic: String = (1..=600)
            .map(|position| {
                let alt = if position % 10 == 0 { alternates.join(",") } else { "G".to_string() };
                format!("1\t{position}\t.\tA\t{alt}\t.\t.\t.\tGT\t{}\n", calls(20, position, ["0|0", "0|1", "1|1"]))
            })
            .collect();
        let multiallelic_rows: String = (1..=600)
            .map(|position| {
                if position % 10 == 0 { format!("1:{position}\tA\t.\t1\n") } else { format!("1:{position}\tG\tA\t1\n") }
            })
            .collect();
        // Every 200th record needs more than several blocks of the others, so a budget near its need
        // reads past it.
        let thousand: Vec<String> = (0..1_000)
            .map(|index| format!("C{}", (0..5).map(|digit| bases[(index >> (2 * digit)) % 4]).collect::<String>()))
            .collect();
        let heavy: String = (1..=1_200)
            .map(|position| {
                let alt = if position % 200 == 0 { thousand.join(",") } else { "G".to_string() };
                format!("1\t{position}\t.\tA\t{alt}\t.\t.\t.\tGT\t{}\n", calls(200, position, ["0|0", "0|1", "1|1"]))
            })
            .collect();
        let heavy_rows: String = (1..=1_200)
            .map(|position| {
                if position % 200 == 0 { format!("1:{position}\tA\t.\t1\n") } else { format!("1:{position}\tG\tA\t1\n") }
            })
            .collect();
        // A wide panel: 25 rows at every position, in both orientations, each weighing its own 20
        // of 500 scores. The calls give the ploidy a REF-effect row's dosage needs.
        let wide_panel: String = (1..=200)
            .map(|position| {
                format!("1\t{position}\t.\tA\tG\t.\t.\t.\tGT:DS\t{}\n", calls(10, position, ["0|0:0", "0|1:0.9", "1|1:1.8"]))
            })
            .collect();
        let wide_panel_rows: String = (1..=200)
            .flat_map(|position| {
                (0..25).map(move |row| {
                    let pair = if row % 2 == 0 { "G\tA" } else { "A\tG" };
                    let weights: String = (0..500)
                        .map(|score| if score / 20 == row { format!("\t{}e-2", score + position) } else { "\t".to_string() })
                        .collect();
                    format!("1:{position}\t{pair}{weights}\n")
                })
            })
            .collect();
        let wide_panel_names: String = (0..500).map(|score| format!("\tS{score:03}")).collect();
        // Split sites, every fifth with its first record repeated: S1 names the REF, so it waits on
        // the whole site, and S2 names only the repeated ALT, whose measurements are combined.
        let split: String = (1..=300)
            .flat_map(|position| {
                let first = format!("1\t{position}\t.\tA\tG\t.\t.\t.\tGT\t{}\n", calls(20, position, ["0|0", "0|1", "1|0"]));
                let second = format!("1\t{position}\t.\tA\tT\t.\t.\t.\tGT\t{}\n", calls(20, position + 1, ["0|0", "1|0", "0|0"]));
                let repeat = if position % 5 == 0 { first.clone() } else { String::new() };
                [first, second, repeat]
            })
            .collect();
        let split_rows: String = (1..=300)
            .map(|position| format!("1:{position}\tA\tG\t1\t\n1:{position}\tG\tA\t0.5\t2\n1:{position}\tT\tA\t0.25\t\n"))
            .collect();
        // The split cohort again with --unmatched-report, and rows it does not score: an allele no
        // variant carries at each site, and positions where no record sits.
        let reported_rows = format!(
            "{split_rows}{}",
            (1..=300)
                .map(|position| format!("1:{position}\tC\tA\t1\t2\n1:{}\tA\tG\t\t1\n", position + 1000))
                .collect::<String>()
        );
        // Records with a thousand ALTs in every other stretch of 100 kb, and rows for those only.
        let spread: String = (1..=1_200)
            .map(|position| {
                let alt = if position % 200 == 0 { thousand.join(",") } else { "G".to_string() };
                let values = calls(200, position, ["0|0", "0|1", "1|1"]);
                format!("1\t{}\t.\tA\t{alt}\t.\t.\t.\tGT\t{values}\n", position * 1_000)
            })
            .collect();
        let spread_rows: String = (1..=1_200)
            .filter(|position| position / 100 % 2 == 0)
            .map(|position| {
                let pair = if position % 200 == 0 { "A\t." } else { "G\tA" };
                format!("1:{}\t{pair}\t1\n", position * 1_000)
            })
            .collect();
        // Each of three files with its index, and with a block damaged that no row needs, so that a
        // run which reads all of a file fails.
        let indexed_parts = |case: &Path, header: &str, body: &str| -> Vec<PathBuf> {
            let (block_len, lines) = (4_000, body.split_inclusive('\n').collect::<Vec<_>>());
            lines
                .chunks(400)
                .enumerate()
                .map(|(part, lines)| {
                    let text = format!("{header}{}", lines.concat());
                    let mut file = bgzf::compress(text.as_bytes(), block_len);
                    let path = case.join(format!("part{part}.vcf.gz"));
                    std::fs::write(case.join(format!("part{part}.vcf.gz.tbi")), index_vcf(&text, &file, block_len, None))
                        .expect("write index");
                    let unneeded = (header.len() + lines[..150].concat().len()) / block_len;
                    let mut end = 0;
                    for _ in 0..=unneeded {
                        end += bgzf::block_len(&file[end..]).expect("a block");
                    }
                    file[end - bgzf::TRAILER_LEN] ^= 1;
                    std::fs::write(&path, file).expect("write part");
                    path
                })
                .collect()
        };
        for (name, samples, body, names, rows, reported) in [
            ("indexed parts", 200, spread, "\tS".to_string(), spread_rows, false),
            ("one sample", 1, one_sample, "\tS".to_string(), one_sample_rows, false),
            ("dosages", 40, dosages, "\tS".to_string(), dosage_rows, false),
            ("multiallelic", 20, multiallelic, "\tS".to_string(), multiallelic_rows, false),
            ("heavy records", 200, heavy, "\tS".to_string(), heavy_rows, false),
            ("split", 20, split.clone(), "\tS1\tS2".to_string(), split_rows, false),
            ("split reported", 20, split, "\tS1\tS2".to_string(), reported_rows, true),
            ("wide panel", 10, wide_panel, wide_panel_names, wide_panel_rows, false),
        ] {
            let case = dir.path().join(name.replace(' ', "_"));
            std::fs::create_dir_all(&case).expect("case dir");
            let score_path = case.join("score.gnomon.tsv");
            std::fs::write(&score_path, format!("variant_id\teffect_allele\tother_allele{names}\n{rows}"))
                .expect("write score");
            let (names, rules) =
                load_score_rules(std::slice::from_ref(&score_path), None, reported).expect("rules");
            let inputs = if name == "indexed parts" {
                vec![indexed_parts(&case, &header(samples), &body)]
            } else {
                Vec::from(cohort_files(&case, &format!("{}{body}", header(samples))).map(|path| vec![path]))
            };
            for path in inputs {
                let run = |budget: usize| counted_run(&path, &names, &rules, budget);
                let (unbounded, unbounded_added) = run(usize::MAX / 2);
                let unbounded = unbounded.unwrap_or_else(|err| panic!("{name} {path:?}: {err}"));
                // Each C/A row's two weights, the one weight at each position without a record, and the
                // G/A row's S1 weight, whose variant the A/G row there names first.
                let expected_lines = reported.then_some(300 * 2 + 300 + 300);
                assert_eq!(unbounded.report.as_ref().map(|report| report.lines.len()), expected_lines, "{name} {path:?}");
                let (refused, added) = run(1 << 10);
                let refused = refused.expect_err("a budget below the sums");
                assert!(added < 1 << 10, "{name} {path:?}: {added} bytes allocated before refusing");
                let mut least = least_of(&refused);
                while let Err(err) = run(least).0 {
                    let named = least_of(&err);
                    assert!(named > least, "{name} {path:?} at {least}: {err}");
                    least = named;
                }
                let (below, _) = run(least - 1);
                assert_eq!(least_of(&below.expect_err("one byte below the least budget")), least, "{name} {path:?}");
                let mut report = Vec::new();
                for budget in [least, least + least / 2, 3 * least] {
                    let (bounded, added) = run(budget);
                    let bounded = bounded.unwrap_or_else(|err| panic!("{name} {path:?} at {budget}: {err}"));
                    // The budget charges the workers' stacks too, which are not on the heap.
                    let heap = budget - stacks;
                    assert!(added <= heap, "{name} {path:?}: {added} bytes added to the heap within {heap}");
                    assert_eq!(bounded.sums(), unbounded.sums(), "{name} {path:?} at {budget}");
                    assert_eq!(bounded.missing_counts, unbounded.missing_counts, "{name} {path:?}");
                    assert_eq!(bounded.score_variant_counts, unbounded.score_variant_counts, "{name} {path:?}");
                    let lines = |result: &NativeVcfScoreResult| result.report.as_ref().map(|report| report.lines.len());
                    assert_eq!(lines(&bounded), lines(&unbounded), "{name} {path:?}");
                    report.push(format!("{added} of {heap}"));
                }
                eprintln!(
                    "{name} {path:?}: runs within {least} bytes; unbounded adds {unbounded_added}; heap added {}",
                    report.join(", ")
                );
            }
        }
    }

    /// Lines `split_vcf_line` splits read as noodles reads them: the chromosome,
    /// position, REF, ALT and samples fields agree over random lines holding
    /// carriage returns, missing and empty fields, telomeric and malformed
    /// positions, missing FORMAT, trailing tabs, invalid UTF-8 and cut-short lines.
    #[test]
    fn vcf_lines_split_as_noodles_reads_them() {
        let mut draws = Draws(0x2362);
        let (mut split, mut left_to_noodles) = (0usize, 0usize);
        for _ in 0..4000 {
            let fields = [
                draws.pick(&["22", "chr1", "X", "HLA-A*01:01", "22\r", "", "1"]),
                draws.pick(&["100", "0", "00", "+100", "abc", "4294967396", "100\r", "", "7"]),
                draws.pick(&[".", "rs1", ""]),
                draws.pick(&["A", "AC", "", "N"]),
                draws.pick(&["G", "G,T", ".", "", "<DEL>", "G,", ",G"]),
                draws.pick(&[".", "50"]),
                draws.pick(&["PASS", ".", "q10\r"]),
                draws.pick(&[".", "DP=5", "", "AF=0.5\r"]),
            ];
            let mut line = fields.join("\t").into_bytes();
            if draws.below(6) > 0 {
                line.push(b'\t');
                line.extend_from_slice(
                    draws
                        .pick(&["GT", "GT:DS", ".", "DS", "GT:", ":GT", "", "GT\r"])
                        .as_bytes(),
                );
                for _ in 0..draws.below(4) {
                    line.push(b'\t');
                    line.extend_from_slice(
                        draws
                            .pick(&["0/1", "1|1", "./.", ".", "", "0", "0/1:0.5", "0/1\r"])
                            .as_bytes(),
                    );
                }
            }
            let ending = draws.below(8);
            if ending == 0 {
                line.push(b'\t');
            } else if ending == 1 {
                line.push(b'\r');
            } else if ending == 2 {
                line.push(0xff);
            } else if ending == 3 {
                let cut = draws.below(line.len() + 1);
                line.truncate(cut);
            }

            let mut with_newline = line.clone();
            with_newline.push(b'\n');
            let mut record = noodles_vcf::Record::default();
            let read = VcfReader::new(&with_newline[..]).read_record(&mut record);
            let Some(fields) = split_vcf_line(&line) else {
                left_to_noodles += 1;
                continue;
            };
            split += 1;
            let context = String::from_utf8_lossy(&line).into_owned();
            read.unwrap_or_else(|err| panic!("{context:?}: {err}"));
            assert_eq!(
                fields.chromosome,
                record.reference_sequence_name(),
                "{context:?}"
            );
            assert_eq!(
                fields.variant_start.map(|start| start.ok()),
                record
                    .variant_start()
                    .map(|start| start.ok().map(|position| position.get())),
                "{context:?}"
            );
            assert_eq!(fields.reference_bases, record.reference_bases(), "{context:?}");
            assert_eq!(
                fields.alternate_bases,
                record.alternate_bases().as_ref(),
                "{context:?}"
            );
            assert_eq!(fields.samples, record.samples().as_ref(), "{context:?}");
        }
        assert!(
            split >= 500 && left_to_noodles >= 500,
            "{split} lines split, {left_to_noodles} left to noodles"
        );
    }

    /// Every person a dosage route visits, as exact doses.
    type Visits = Vec<Option<(Dose, Option<Dose>)>>;

    /// The hard-call decoder visits every kept person as the dosage route does,
    /// or fails with its error: phased, unphased, haploid, polyploid, missing and
    /// multi-digit calls, GT with other FORMAT fields, empty and '.' columns,
    /// trailing tabs, records with fewer columns than people, and keep subsets.
    #[test]
    fn hard_calls_decode_as_the_dosage_route_visits() {
        let mut draws = Draws(0x6a7e);
        let kept_sets: [&[usize]; 4] = [&[0, 1, 2, 3, 4], &[0, 2, 4], &[3], &[]];
        let (mut calls, mut other_layouts, mut failures) = (0usize, 0usize, 0usize);
        for _ in 0..6000 {
            let mut samples = String::from(draws.pick(&[
                "GT", "GT", "GT", "GT:AD", "GT:DS", "AD:GT", "DS", "GT:GP", ".",
            ]));
            for _ in 0..draws.below(7) {
                samples.push('\t');
                samples.push_str(draws.pick(&[
                    "0/1",
                    "1|1",
                    "0|0",
                    "1/0",
                    "2|1",
                    "./.",
                    ".|1",
                    "1|.",
                    ".",
                    "",
                    "0",
                    "2",
                    "1/2/1",
                    "10/2",
                    "0/1:5,3",
                    "0/x",
                ]));
            }
            if draws.below(10) == 0 {
                samples.push('\t');
            }
            if draws.below(20) == 0 {
                samples.clear();
            }
            let kept = kept_sets[draws.below(kept_sets.len())];
            let alt = ScoredAlt::new(draws.below(3), 3, false, (1, 1));

            let mut codes = Vec::new();
            let fast = vcf_gt_calls(&samples, alt, kept, &mut codes);
            let mut visits: Visits = Vec::new();
            let text = for_each_vcf_dosage_best(&samples, alt, kept, |_, dosage| {
                visits.push(dosage.map(|d| (d.alt_dosage, d.ref_dosage)));
                Ok(())
            });
            match fast {
                Ok(true) => {
                    text.unwrap_or_else(|err| panic!("{samples:?}: {err}"));
                    let decoded: Visits = codes
                        .iter()
                        .map(|&code| {
                            (code != MISSING_CALL).then(|| {
                                (Dose::copies(code & 0x0f), Some(Dose::copies(code >> 4)))
                            })
                        })
                        .collect();
                    assert_eq!(decoded, visits, "{samples:?} kept {kept:?} ALT {}", alt.index);
                    calls += 1;
                }
                Ok(false) => other_layouts += 1,
                Err(err) => {
                    let expected = text.expect_err("the dosage route fails too");
                    assert_eq!(err.to_string(), expected.to_string(), "{samples:?}");
                    failures += 1;
                }
            }
        }
        assert!(
            calls >= 1000 && other_layouts >= 500 && failures >= 100,
            "{calls} decoded as hard calls, {other_layouts} other layouts, {failures} failures"
        );
    }

    /// Wide rows of hard calls decode as the dosage route visits them: rows of
    /// seventy columns, mostly diploid calls of single-digit alleles, some with
    /// other shapes scattered among them and some cut short, under keep subsets
    /// that hold runs of sixteen adjacent people and subsets that skip some.
    #[test]
    fn wide_rows_of_hard_calls_decode_as_the_dosage_route_visits() {
        let mut draws = Draws(0x16c0);
        let people = 70usize;
        let all: Vec<usize> = (0..people).collect();
        let gapped: Vec<usize> = (0..people).filter(|index| index % 23 != 7).collect();
        let later: Vec<usize> = (40..people).collect();
        let kept_sets: [&[usize]; 3] = [&all, &gapped, &later];
        for _ in 0..3000 {
            let mut samples = String::from("GT");
            let irregular_one_in = [0, 40, 8][draws.below(3)];
            for _ in 0..people - draws.below(3) {
                samples.push('\t');
                samples.push_str(if irregular_one_in > 0 && draws.below(irregular_one_in) == 0 {
                    draws.pick(&["./.", "1", "10/2", ".", "", "1|.", ".|."])
                } else {
                    draws.pick(&["0|0", "0|1", "1|0", "1|1", "0/2", "2/1", "3|0", "2|2"])
                });
            }
            let kept = kept_sets[draws.below(kept_sets.len())];
            let alt = ScoredAlt::new(draws.below(3), 3, false, (1, 1));

            let mut codes = Vec::new();
            let fast = vcf_gt_calls(&samples, alt, kept, &mut codes)
                .unwrap_or_else(|err| panic!("{samples:?}: {err}"));
            assert!(fast, "{samples:?} decodes as hard calls");
            let mut visits: Visits = Vec::new();
            for_each_vcf_dosage_best(&samples, alt, kept, |_, dosage| {
                visits.push(dosage.map(|d| (d.alt_dosage, d.ref_dosage)));
                Ok(())
            })
            .unwrap_or_else(|err| panic!("{samples:?}: {err}"));
            let decoded: Visits = codes
                .iter()
                .map(|&code| {
                    (code != MISSING_CALL).then(|| {
                        (Dose::copies(code & 0x0f), Some(Dose::copies(code >> 4)))
                    })
                })
                .collect();
            assert_eq!(decoded, visits, "{samples:?} kept {kept:?} ALT {}", alt.index);
        }
    }

    /// The GT:DS decoder visits every kept person as the dosage route does, or fails
    /// with its error: phased, unphased, haploid and missing calls, plain, exponent,
    /// negative, missing and too-large dosages, extra FORMAT values, empty and '.'
    /// columns, records with fewer columns than people, and keep subsets.
    #[test]
    fn gt_ds_dosages_decode_as_the_dosage_route_visits() {
        let mut draws = Draws(0x6d5);
        let kept_sets: [&[usize]; 4] = [&[0, 1, 2, 3, 4], &[0, 2, 4], &[3], &[]];
        let (mut decoded, mut other_layouts, mut failures) = (0usize, 0usize, 0usize);
        for _ in 0..6000 {
            let mut samples = String::from(draws.pick(&["GT:DS", "GT:DS", "GT:DS", "DS:GT", "GT:DS:GP"]));
            let alt_count = [1, 1, 1, 2][draws.below(4)];
            for _ in 0..draws.below(7) {
                samples.push('\t');
                samples.push_str(draws.pick(&["0/1", "1|1", "0|0", "./.", ".|1", "1", "0/1/1", "10/1", "", "."]));
                samples.push(':');
                samples.push_str(draws.pick(&[
                    "0.95", "0", "2", "2.000001", "2.1", "1e-3", "-0.5", ".", "", "0.5:7", "1,0.5", "0.123456789012",
                ]));
                if draws.below(10) == 0 {
                    samples.clear();
                    samples.push_str("GT:DS\t.");
                }
            }
            if draws.below(10) == 0 {
                samples.push('\t');
            }
            let kept = kept_sets[draws.below(kept_sets.len())];
            let alt = ScoredAlt::new(draws.below(alt_count), alt_count, false, ([1, 23][draws.below(2)], 5_000_100));
            let ref_effect_error = || asks_for_ref(alt.index).then(|| String::from("REF-effect rule"));

            let mut fast_dosages = Doses::default();
            let fast = vcf_gt_ds_dosages(&samples, alt, kept, &ref_effect_error, &mut fast_dosages);
            let mut visited = Doses::default();
            let text = for_each_vcf_dosage_best(&samples, alt, kept, |_, dosage| {
                visited.push_visited(dosage, &ref_effect_error)
            });
            match fast {
                Ok(true) => {
                    text.unwrap_or_else(|err| panic!("{samples:?}: {err}"));
                    assert_eq!(fast_dosages.pairs(), visited.pairs(), "{samples:?} kept {kept:?}");
                    decoded += 1;
                }
                Ok(false) => other_layouts += 1,
                Err(err) => {
                    let expected = text.expect_err("the dosage route fails too");
                    assert_eq!(err.to_string(), expected.to_string(), "{samples:?}");
                    failures += 1;
                }
            }
        }
        assert!(
            decoded >= 1000 && other_layouts >= 1000 && failures >= 100,
            "{decoded} decoded, {other_layouts} other layouts, {failures} failures"
        );
    }

    /// Whether the GT:DS fuzz asks for a REF dosage: for the first ALT allele only,
    /// so both routes meet dosages with and without a REF-effect rule.
    fn asks_for_ref(alt_index: usize) -> bool {
        alt_index == 1
    }

    /// The file at `path` as a stream of all its bytes.
    fn whole(path: &Path) -> InflatedStream {
        let object = Object::open(path).expect("open");
        InflatedStream::whole(Arc::new(object)).expect("read its first bytes")
    }

    /// A source that ends after a whole block of data, as a remote file cut there does, is an
    /// error after that block, wherever the batches end.
    #[test]
    fn a_stream_without_its_empty_last_block_is_truncated() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("text.vcf.gz");
        let text = [b'a'; 1000];
        for blocks in [1, 3, 10, 64] {
            let file = bgzf::compress(&text, 100);
            std::fs::write(&path, &file[..file.len() - bgzf::EOF_BLOCK.len()]).expect("write bgzf");
            let mut stream = whole(&path);
            let mut bytes = Bytes::default();
            let error = loop {
                match stream.fill(&mut bytes, blocks) {
                    Ok(more) => assert!(more, "read to its end without an error"),
                    Err(error) => break error,
                }
            };
            assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof, "{error}");
            assert_eq!(bytes.filled(), text);
        }
    }

    /// A fill appends at most its count of BGZF blocks, or as many blocks' worth of plain text: the
    /// unit a batch, and each of the header's reads, is sized in.
    #[test]
    fn a_fill_appends_at_most_its_blocks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text: Vec<u8> = (0..400_000u32).map(|i| b'a' + (i % 26) as u8).collect();
        let plain = dir.path().join("text.vcf");
        let bgzf = dir.path().join("text.vcf.gz");
        std::fs::write(&plain, &text).expect("write text");
        std::fs::write(&bgzf, bgzf::compress(&text, 1000)).expect("write bgzf");
        for (path, block) in [(plain, MAX_DATA_LEN), (bgzf, 1000)] {
            let mut stream = whole(&path);
            let mut bytes = Bytes::default();
            let mut read = 0;
            for blocks in [1, 2, 3] {
                assert!(stream.fill(&mut bytes, blocks).expect("fill"), "{path:?}");
                read += blocks;
                assert_eq!(bytes.filled(), &text[..read * block], "{path:?}");
            }
        }
    }

    /// A fill of plain text, or of gzip members read once the BGZF reader falls back, touches the
    /// text it reads and at most one source read more, however large the batch it may read
    /// (#2399): six workers' batch is 24 MiB, and this text 2.5 MB, over three source reads.
    #[test]
    fn a_fill_touches_the_text_it_reads_not_its_batch() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text: Vec<u8> = (0..2_500_000u32).map(|i| b'a' + (i % 26) as u8).collect();
        let plain = dir.path().join("text.vcf");
        let members = dir.path().join("members.vcf.gz");
        std::fs::write(&plain, &text).expect("write text");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&text).expect("gzip");
        std::fs::write(&members, encoder.finish().expect("finish gzip")).expect("write gzip");
        let blocks = 6 * super::BLOCKS_PER_WORKER;
        for path in [plain, members] {
            let mut stream = whole(&path);
            let mut bytes = Bytes::default();
            while stream.fill(&mut bytes, blocks).expect("fill") {
                assert!(
                    bytes.touched() <= bytes.filled().len() + super::SOURCE_READ_LEN,
                    "{path:?}: {} bytes touched for {} of text",
                    bytes.touched(),
                    bytes.filled().len()
                );
            }
            assert_eq!(bytes.filled(), &text[..], "{path:?}");
        }
    }

    /// A random cohort for the batched reader: hard calls of several ploidies,
    /// GT:DS and DS layouts, multiallelic records and records split at one
    /// position, an unsupported contig, CRLF lines, and ALT- and REF-effect rows.
    fn batch_cohort(draws: &mut Draws, samples: usize, records: usize) -> (String, String) {
        let mut vcf = String::from(
            "##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Dosage\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for sample in 0..samples {
            vcf.push_str(&format!("\ts{sample}"));
        }
        vcf.push('\n');
        let mut score = String::from("variant_id\teffect_allele\tother_allele\tScoreA\tScoreB\n");
        let mut position = 1000usize;
        let mut layout = 0usize;
        let mut alt = "G";
        for record in 0..records {
            // Every tenth record repeats the position ahead of it in the same layout, so a
            // REF-effect row there never meets a DS-only record, which has no REF dosage.
            if record % 10 != 3 {
                position += 1 + draws.below(3);
                layout = draws.below(6);
            }
            let chromosome = if draws.below(30) == 0 {
                "chrUn_KI270302v1"
            } else {
                "22"
            };
            // A repeated position is a split site: its record carries none of the ALTs of the
            // record before it, as two records of one scored allele pair are refused.
            alt = if record % 10 == 3 {
                match alt {
                    "G" => "T",
                    "T" => "G",
                    _ => "C",
                }
            } else {
                draws.pick(&["G", "G", "G,T", "T"])
            };
            let alt_count = alt.split(',').count();
            let format = match layout {
                0 => "GT:DS",
                1 => "DS",
                _ => "GT",
            };
            vcf.push_str(&format!("{chromosome}\t{position}\t.\tA\t{alt}\t.\tPASS\t.\t{format}"));
            let diploid: &[&'static str] = if alt_count == 2 {
                &["0|0", "0|1", "1|2", "2|2", "./.", "0/2"]
            } else {
                &["0|0", "0|1", "1|1", "./.", "1/0"]
            };
            let any_ploidy: &[&'static str] = &["0|0", "0|1", "1|1", "./.", "0", "1", "0/1/1", "."];
            for _ in 0..samples {
                vcf.push('\t');
                match layout {
                    0 => {
                        vcf.push_str(draws.pick(diploid));
                        vcf.push(':');
                        vcf.push_str(&dosage_text(draws, alt_count));
                    }
                    1 => vcf.push_str(&dosage_text(draws, alt_count)),
                    _ if alt_count == 1 => vcf.push_str(draws.pick(any_ploidy)),
                    _ => vcf.push_str(draws.pick(diploid)),
                }
            }
            vcf.push_str(if draws.below(12) == 0 { "\r\n" } else { "\n" });

            if chromosome == "22" && draws.below(3) > 0 {
                // A DS with a missing ALT value has no REF dosage, which a REF-effect rule needs.
                let (effect, other) = if layout >= 2 && draws.below(3) == 0 {
                    ("A", "G")
                } else {
                    ("G", "A")
                };
                let weights = ["0.5", "-0.25", "1e-3", "", "0.123456"];
                let (first, second) = (draws.pick(&weights), draws.pick(&weights));
                score.push_str(&format!("22:{position}\t{effect}\t{other}\t{first}\t{second}\n"));
            }
        }
        (vcf, score)
    }

    /// DS text for `alt_count` ALT alleles: dosages of at most one copy each, some missing.
    fn dosage_text(draws: &mut Draws, alt_count: usize) -> String {
        (0..alt_count)
            .map(|_| draws.pick(&["0", "0.25", "0.95", "."]))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The one-pass line visitor gives the lines, and their ASCII flags, that a
    /// split after each newline gives, at every length and chunk alignment, and
    /// stops at the line `visit` refuses.
    #[test]
    fn lines_are_visited_with_their_ascii_flags() {
        let mut draws = Draws(0x11e5);
        for _ in 0..4000 {
            let bytes: Vec<u8> = (0..draws.below(300))
                .map(|_| match draws.below(12) {
                    0 => b'\n',
                    1 => 0xc3,
                    _ => b'a',
                })
                .collect();
            let mut expected = Vec::new();
            let mut start = 0usize;
            for (index, &byte) in bytes.iter().enumerate() {
                if byte == b'\n' {
                    expected.push((bytes[start..=index].to_vec(), bytes[start..=index].is_ascii()));
                    start = index + 1;
                }
            }
            if start < bytes.len() {
                expected.push((bytes[start..].to_vec(), bytes[start..].is_ascii()));
            }
            let stop = if draws.below(4) == 0 {
                1 + draws.below(expected.len() + 1)
            } else {
                usize::MAX
            };
            let mut actual = Vec::new();
            for_each_line(&bytes, |line, ascii| {
                actual.push((line.to_vec(), ascii));
                actual.len() < stop
            });
            expected.truncate(stop);
            assert_eq!(actual, expected, "{bytes:?}");
        }
    }

    /// A plain decimal of at most nine places is read as the number `str::parse` reads.
    #[test]
    fn plain_decimals_read_as_str_parse_reads_them() {
        let mut draws = Draws(0xdec1);
        let mut read = 0usize;
        for _ in 0..200_000 {
            let mut text = String::new();
            for _ in 0..draws.below(18) {
                text.push(char::from(b"0123456789"[draws.below(10)]));
            }
            if draws.below(3) > 0 {
                text.insert(text.len() - draws.below(text.len().min(9) + 1), '.');
            }
            if let Some(dose) = plain_decimal(text.as_bytes()) {
                let value: f64 = format!("{}e-{}", dose.digits, dose.places).parse().unwrap();
                assert_eq!(
                    Some(value.to_bits()),
                    text.parse::<f64>().ok().map(f64::to_bits),
                    "{text:?}"
                );
                read += 1;
            }
        }
        assert!(read > 50_000, "{read} decimals read by the fast path");
    }

    /// Scores a plain VCF one record at a time as noodles reads it, which every
    /// batching must reproduce bit for bit.
    fn score_one_record_at_a_time(
        vcf_path: &Path,
        score_path: &Path,
        keep: Option<&Path>,
    ) -> Result<NativeVcfScoreResult, BoxError> {
        let (score_names, rules_by_key) =
            load_score_rules(std::slice::from_ref(&score_path.to_path_buf()), None, false)?;
        let mut reader = VcfReader::new(BufReader::new(File::open(vcf_path)?));
        let header = crate::variant_header::read_vcf_header(&mut reader)?.header;
        let all_samples: Vec<String> = header.sample_names().iter().cloned().collect();
        let kept_indices = kept_people(keep, all_samples.iter().map(String::as_str))?;
        let person_iids = kept_indices
            .iter()
            .map(|&idx| all_samples[idx].clone())
            .collect();
        let context = DecodeContext {
            rules_by_key: &rules_by_key,
            kept_indices: &kept_indices,
            score_names: &score_names,
            reference: None,
            set_failed_calls_missing: false,
            in_block: &[],
        };
        let mut accumulator =
            RecordAccumulator::new(&rules_by_key, &score_names, kept_indices.len());
        let mut record = noodles_vcf::Record::default();
        while reader.read_record(&mut record)? > 0 {
            let mut decoded = DecodedRecord::default();
            let mut share = Share { left: usize::MAX };
            if let Err(err) = decode_scored_record(&record, None, &context, &mut decoded, &mut share) {
                decoded.error = Some(err);
            }
            accumulator.take(&mut decoded)?;
            accumulator.apply();
        }
        let (totals, report) = accumulator.finish(&context)?;
        require_overlap(native_result(totals, report, person_iids, score_names), vcf_path)
    }

    /// Batched scoring of plain and BGZF input, at any block size, thread count
    /// and keep list, gives the bits of scoring one record at a time.
    #[test]
    fn batched_scores_match_scoring_one_record_at_a_time() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut draws = Draws(0xba7c);
        for (samples, records) in [(7, 400), (700, 150)] {
            let (vcf, score) = batch_cohort(&mut draws, samples, records);
            let vcf_path = dir.path().join("cohort.vcf");
            let bgzf_path = dir.path().join("cohort.vcf.gz");
            let score_path = dir.path().join("score.gnomon.tsv");
            let keep_path = dir.path().join("keep.txt");
            std::fs::write(&vcf_path, &vcf).expect("write vcf");
            std::fs::write(&score_path, &score).expect("write score");
            std::fs::write(&keep_path, "s0\ns3\ns5\n").expect("write keep");
            for keep in [None, Some(keep_path.as_path())] {
                let expected = score_one_record_at_a_time(&vcf_path, &score_path, keep)
                    .expect("score one record at a time");
                assert!(expected.matched_variants > records / 4);
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("thread pool");
                    for block_len in [97, 4096, 65536] {
                        std::fs::write(&bgzf_path, bgzf::compress(vcf.as_bytes(), block_len))
                            .expect("write bgzf");
                        for path in [&vcf_path, &bgzf_path] {
                            let context = format!(
                                "{samples} samples, keep {}, {threads} threads, {} at block {block_len}",
                                keep.is_some(),
                                path.display()
                            );
                            let actual = pool
                                .install(|| {
                                    score_vcf_streaming(
                                        path,
                                        std::slice::from_ref(&score_path),
                                        keep,
                                        None,
                                    )
                                })
                                .unwrap_or_else(|err| panic!("{context}: {err}"));
                            assert_eq!(expected.person_iids, actual.person_iids, "{context}");
                            assert_eq!(
                                expected.score_variant_counts, actual.score_variant_counts,
                                "{context}"
                            );
                            assert_eq!(expected.missing_counts, actual.missing_counts, "{context}");
                            let bits = |values: &[f64]| {
                                values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
                            };
                            assert_eq!(
                                bits(&expected.sums()),
                                bits(&actual.sums()),
                                "{context}"
                            );
                        }
                    }
                }
            }
        }
    }
}
