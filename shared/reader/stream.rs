//! A VCF or BCF file as inflated bytes: batches of them, whose blocks the pool inflates, or runs, each
//! for one of several workers to inflate.

use super::bgzf::{self, HEADER_LEN, MAX_DATA_LEN};
use super::index::Place;
use super::object::{Object, RangeReader, join_near};
use flate2::read::MultiGzDecoder;
use libdeflater::Decompressor;
use rayon::prelude::*;
use std::io::{self, Cursor, Read};
use std::ops::Range;
use std::sync::Arc;

/// Bytes requested from the source per read: compressed bytes of BGZF, or text.
pub(crate) const SOURCE_READ_LEN: usize = 1 << 20;

/// A byte buffer whose bytes past `len` stay allocated and initialised, so
/// refilling it never clears memory it already holds.
#[derive(Default)]
pub(crate) struct Bytes {
    buf: Vec<u8>,
    len: usize,
}

impl Bytes {
    pub(crate) fn filled(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// `extra` writable bytes after the filled ones.
    fn spare(&mut self, extra: usize) -> &mut [u8] {
        let needed = self.len + extra;
        if self.buf.len() < needed {
            self.buf.resize(needed, 0);
        }
        &mut self.buf[self.len..needed]
    }

    /// Room for `extra` bytes after the filled ones, allocated but not touched, so the reads that
    /// fill it touch only what they need and move the buffer at most once.
    fn reserve(&mut self, extra: usize) {
        self.buf.reserve((self.len + extra).saturating_sub(self.buf.len()));
    }

    /// Gives back what the buffer holds past the filled bytes and untouched room for `extra` more.
    fn release(&mut self, extra: usize) {
        let kept = self.len + extra;
        self.buf.truncate(self.len);
        self.buf.shrink_to(if self.buf.capacity() < kept { self.len } else { kept });
        self.buf.reserve_exact(extra);
    }

    fn commit(&mut self, amt: usize) {
        self.len += amt;
    }

    /// Drops the first `amt` filled bytes.
    pub(crate) fn consume(&mut self, amt: usize) {
        self.buf.copy_within(amt..self.len, 0);
        self.len -= amt;
    }

    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }
}

/// A file as batches of inflated bytes: all of it, or stretches of it one after the other.
///
/// BGZF blocks are inflated in parallel, each into its own place in the batch, and checked
/// against their recorded lengths and CRC-32s, and the file must end with its end-of-file block.
/// From the first bytes that do not form a well-formed BGZF block (plain gzip members, truncated
/// or corrupt blocks, trailing garbage), the rest of a file read whole is read through
/// `MultiGzDecoder`, which reports what is wrong with it. Plain text is read as it is.
pub(crate) struct InflatedStream {
    input: Input,
    /// How many bytes it has given.
    given: u64,
    /// Where the blocks lie that it gave with [`Self::fill`], as far back as the caller holds bytes.
    /// Text is one block.
    starts: Vec<Start>,
}

/// Where the data of a block, or other bytes, start among all that a stream gives, and the block's
/// offset in the file, unless the file cannot be read again from there.
#[derive(Clone, Copy)]
struct Start {
    data: u64,
    block: Option<u64>,
}

/// How many of `starts`, which ascend, are passed at the byte number `at` of a stream: all ahead of the
/// one that holds it.
fn passed(starts: &[Start], at: u64) -> usize {
    starts.partition_point(|start| start.data <= at).saturating_sub(1)
}

/// The start of a record that ends past the bytes that hold it.
pub(crate) struct Rest {
    bytes: Vec<u8>,
    /// Where its own blocks lie.
    starts: Vec<Start>,
}

/// Some blocks of a stream, or text, for one worker, which uses its buffers for one run after the other.
pub(crate) struct Run {
    /// The blocks, one after the other.
    compressed: Vec<u8>,
    frames: Vec<Frame>,
    decompressor: Decompressor,
    /// What a block inflates to that a stretch begins or ends in.
    aside: Vec<u8>,
    /// The text from `begin` on: what the run before left over, which ends at `room`, and the run's own.
    text: Bytes,
    begin: usize,
    room: usize,
    /// The number of the first byte of its own among those that the stream gives.
    given: u64,
    starts: Vec<Start>,
    /// The object, when its blocks lie where an index says.
    sought: Option<Arc<Object>>,
}

impl Run {
    pub(crate) fn new() -> Self {
        Self {
            compressed: Vec::new(),
            frames: Vec::new(),
            decompressor: Decompressor::new(),
            aside: Vec::new(),
            text: Bytes::default(),
            begin: 0,
            room: 0,
            given: 0,
            starts: Vec::new(),
            sought: None,
        }
    }

    /// Lets go of the last run, for one from byte number `given` of the stream on.
    fn restart(&mut self, given: u64) {
        self.compressed.clear();
        self.frames.clear();
        self.starts.clear();
        self.text.clear();
        self.text.spare(self.room);
        self.text.commit(self.room);
        self.begin = self.room;
        self.given = given;
    }

    /// Inflates its blocks, up to the first that is damaged, which is an error.
    pub(crate) fn inflate(&mut self) -> io::Result<()> {
        for frame in &self.frames {
            let block = &self.compressed[frame.range.clone()];
            let data = self.text.spare(frame.kept.len());
            if let Err(err) = frame.inflate(block, &mut self.decompressor, &mut self.aside, data) {
                return Err(self.sought.as_ref().map_or(err, |object| misplaced(object)));
            }
            self.text.commit(frame.kept.len());
        }
        Ok(())
    }

    /// Puts what the run before left over ahead of its text.
    pub(crate) fn follow(&mut self, rest: Rest) {
        let len = rest.bytes.len();
        if len > self.room {
            // The next runs are likely to need as much.
            let room = len + len / 4;
            let more = room - self.room;
            let held = self.text.len;
            self.text.spare(more);
            self.text.buf.copy_within(self.room..held, room);
            self.text.commit(more);
            self.room = room;
        }
        self.begin = self.room - len;
        self.text.buf[self.begin..self.room].copy_from_slice(&rest.bytes);
        self.starts.splice(0..0, rest.starts);
    }

    /// Its text, after what the run before left over once it follows that.
    pub(crate) fn text(&self) -> &[u8] {
        &self.text.filled()[self.begin..]
    }

    /// The number of the byte at `offset` of its text among those that the stream gives.
    fn number(&self, offset: usize) -> u64 {
        self.given + (self.begin + offset) as u64 - self.room as u64
    }

    /// Its text from `offset` on, for the next run.
    pub(crate) fn rest(&self, offset: usize) -> Rest {
        let bytes = self.text()[offset..].to_vec();
        let first = if bytes.is_empty() { self.starts.len() } else { passed(&self.starts, self.number(offset)) };
        Rest {
            bytes,
            starts: self.starts[first..].to_vec(),
        }
    }

    /// Where the byte at `offset` of its text lies: its block's offset in the file, and its own in what
    /// that inflates to. `None` when the file cannot be read again from there.
    pub(crate) fn place(&self, offset: usize) -> Option<(u64, u64)> {
        let at = self.number(offset);
        let start = self.starts.get(passed(&self.starts, at))?;
        Some((start.block?, at - start.data))
    }
}

/// The error of a stretch that does not lie at whole blocks.
fn misplaced(object: &Object) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "a BGZF block of {}, which its index places there, is not whole; the file is corrupt, or its index is of another file",
            object.path().display()
        ),
    )
}

enum Input {
    Blocks(Blocks),
    /// Text, after its first bytes, which were read to see that it is not compressed.
    Plain { first: Cursor<Vec<u8>>, source: RangeReader },
    Gzip(Box<dyn Read + Send>),
    Done,
}

/// BGZF blocks being read.
struct Blocks {
    source: RangeReader,
    /// Compressed bytes read; those ahead of `next` are inflated or passed over.
    compressed: Bytes,
    /// Where the next block, or the bytes ahead of it that no stretch holds, starts in
    /// `compressed`, the range of the source it lies in, and its offset in the object.
    next: usize,
    range: usize,
    at: u64,
    /// What is wanted of the object, ascending and disjoint, and how many of these are read.
    stretches: Vec<Range<Place>>,
    read: usize,
    /// Whether the object is read whole, so that its last block must be the end-of-file block.
    whole: bool,
    /// Whether the last block read held no data.
    empty: bool,
    source_done: bool,
    frames: Vec<Frame>,
    /// The bytes of the blocks read, and how many blocks they are.
    framed: (u64, u64),
}

/// One canonical block among compressed bytes.
struct Frame {
    range: Range<usize>,
    /// Its offset in the object.
    at: u64,
    data_len: usize,
    /// The part of its data that the stretches hold.
    kept: Range<usize>,
}

impl Frame {
    /// Inflates the part kept of its `block` into `kept`. One that a stretch begins or ends in is
    /// inflated `aside`.
    fn inflate(&self, block: &[u8], decompressor: &mut Decompressor, aside: &mut Vec<u8>, kept: &mut [u8]) -> io::Result<()> {
        if self.kept.len() == self.data_len {
            return bgzf::inflate(block, decompressor, kept);
        }
        aside.resize(MAX_DATA_LEN, 0);
        let data = &mut aside[..self.data_len];
        bgzf::inflate(block, decompressor, data)?;
        kept.copy_from_slice(&data[self.kept.clone()]);
        Ok(())
    }
}

impl InflatedStream {
    /// The whole of `object`, whose first bytes say whether it is compressed. Nothing past what
    /// is asked for is fetched until [`Self::read_ahead`].
    pub(crate) fn whole(object: Arc<Object>) -> io::Result<Self> {
        let mut source = RangeReader::whole(object);
        let mut compressed = Bytes::default();
        let mut source_done = false;
        while compressed.len < 2 && !source_done {
            // As much as the first block may take.
            let read = source.read(compressed.spare(MAX_DATA_LEN))?;
            compressed.commit(read);
            source_done = read == 0;
        }
        let mut starts = Vec::new();
        let input = if compressed.filled().starts_with(&[0x1f, 0x8b]) {
            let end = source.ranges().first().map_or(0, |range| range.end);
            Input::Blocks(Blocks {
                source,
                compressed,
                next: 0,
                range: 0,
                at: 0,
                stretches: vec![Place::default()..Place { block: end, within: 0 }],
                read: 0,
                whole: true,
                empty: false,
                source_done,
                frames: Vec::new(),
                framed: (0, 0),
            })
        } else {
            let Bytes { mut buf, len } = compressed;
            buf.truncate(len);
            starts.push(Start { data: 0, block: Some(0) });
            Input::Plain {
                first: Cursor::new(buf),
                source,
            }
        };
        Ok(Self {
            input,
            given: 0,
            starts,
        })
    }

    /// The `stretches` of `object`, which is in BGZF or plain text and in which they ascend with no
    /// two in one block, fetched ahead of the reader when the object is remote.
    pub(crate) fn stretches(object: Arc<Object>, stretches: Vec<Range<Place>>, bgzf: bool) -> Self {
        let len = object.len().unwrap_or(u64::MAX);
        let ranges = join_near(stretches.iter().map(|stretch| {
            // The length of the block a stretch ends in is known once it is read.
            let last = if stretch.end.within > 0 { MAX_DATA_LEN as u64 } else { 0 };
            stretch.start.block..(stretch.end.block + last).min(len)
        }));
        let source = RangeReader::planned(object, ranges);
        let input = if bgzf {
            Input::Blocks(Blocks {
                compressed: Bytes::default(),
                next: 0,
                range: 0,
                at: source.ranges().first().map_or(0, |range| range.start),
                source,
                stretches,
                read: 0,
                whole: false,
                empty: false,
                source_done: false,
                frames: Vec::new(),
                framed: (0, 0),
            })
        } else {
            Input::Plain {
                first: Cursor::default(),
                source,
            }
        };
        Self {
            input,
            given: 0,
            starts: Vec::new(),
        }
    }

    /// The bytes that `text` holds, the last of those given, for the first run.
    pub(crate) fn rest(&self, text: &Bytes) -> Rest {
        let from = self.given - text.len as u64;
        let mut starts = self.starts[passed(&self.starts, from)..].to_vec();
        if starts.is_empty() {
            starts.push(Start { data: from, block: None });
        }
        Rest {
            bytes: text.filled().to_vec(),
            starts,
        }
    }

    /// Makes `run` the next of at most `blocks` BGZF blocks, still to be inflated, or of as many
    /// blocks' worth of text. Gives `false` once nothing follows it. What a failing read leaves
    /// behind it is kept.
    pub(crate) fn take(&mut self, run: &mut Run, blocks: usize) -> io::Result<bool> {
        run.restart(self.given);
        let Input::Blocks(reading) = &mut self.input else {
            let text = matches!(self.input, Input::Plain { .. }).then(|| self.starts.first().copied()).flatten();
            run.starts.push(text.unwrap_or(Start { data: self.given, block: None }));
            let more = self.append(&mut run.text, blocks);
            self.given += (run.text.len - run.room) as u64;
            return more;
        };
        let framed = reading.frame(blocks)?;
        run.sought = (!reading.whole).then(|| Arc::clone(reading.source.object()));
        for frame in reading.frames.drain(..) {
            let start = run.compressed.len();
            run.compressed.extend_from_slice(&reading.compressed.filled()[frame.range.clone()]);
            run.starts.push(Start { data: self.given, block: Some(frame.at).filter(|_| reading.whole) });
            self.given += frame.kept.len() as u64;
            run.frames.push(Frame { range: start..run.compressed.len(), ..frame });
        }
        let last = matches!(framed, Framed::Last);
        self.after(framed)?;
        Ok(!last)
    }

    /// Fetches the rest of a remote object ahead of the reader.
    pub(crate) fn read_ahead(&mut self) {
        match &mut self.input {
            Input::Blocks(blocks) => blocks.source.read_ahead(),
            Input::Plain { source, .. } => source.read_ahead(),
            Input::Gzip(_) | Input::Done => {}
        }
    }

    /// Whether the file is compressed, and in BGZF blocks as far as it has been read.
    pub(crate) fn is_bgzf(&self) -> bool {
        matches!(self.input, Input::Blocks(_))
    }

    /// Gives back what `text` and this stream's buffers hold besides the bytes still to be used
    /// and room for `room` bytes of text.
    pub(crate) fn release(&mut self, text: &mut Bytes, room: usize) {
        if let Input::Blocks(blocks) = &mut self.input {
            blocks.compressed.consume(std::mem::take(&mut blocks.next));
            blocks.compressed.release(0);
            blocks.frames = Vec::new();
        }
        text.release(room);
    }

    /// Appends at most `blocks` BGZF blocks of inflated bytes to `out`, or as many blocks' worth
    /// of other bytes, returning `false` once the stream is exhausted. What a failing read leaves
    /// behind it is kept.
    pub(crate) fn fill(&mut self, out: &mut Bytes, blocks: usize) -> io::Result<bool> {
        let held = out.len;
        let oldest = self.given.saturating_sub(held as u64);
        self.starts.drain(..passed(&self.starts, oldest));
        let more = self.append(out, blocks);
        self.given += (out.len - held) as u64;
        more
    }

    fn append(&mut self, out: &mut Bytes, blocks: usize) -> io::Result<bool> {
        let reading = match &mut self.input {
            Input::Done => return Ok(false),
            Input::Plain { first, source } => {
                let held = first.get_ref().len() as u64 - first.position();
                let left = source.left().map(|left| left + held);
                let mut reader = first.chain(source);
                return read_text(&mut reader, out, blocks * MAX_DATA_LEN, left);
            }
            Input::Gzip(source) => return read_text(source.as_mut(), out, blocks * MAX_DATA_LEN, None),
            Input::Blocks(reading) => reading,
        };
        let mut framed = reading.frame(blocks)?;
        if let Some(damaged) = reading.inflate(out) {
            framed = Framed::Irregular { start: reading.frames[damaged].range.start };
        }
        if reading.whole {
            let mut data = self.given;
            for frame in &reading.frames {
                self.starts.push(Start { data, block: Some(frame.at) });
                data += frame.data_len as u64;
            }
        }
        let any = !reading.frames.is_empty() || !matches!(framed, Framed::Last);
        self.after(framed)?;
        Ok(any)
    }

    /// Goes on after blocks that ended so: to the bytes that are not in blocks as gzip, and past the
    /// last block to nothing.
    fn after(&mut self, framed: Framed) -> io::Result<()> {
        let Input::Blocks(blocks) = &self.input else {
            return Ok(());
        };
        match framed {
            Framed::More => {}
            Framed::Irregular { start } if blocks.whole => self.fall_back(start),
            Framed::Irregular { .. } => return Err(misplaced(blocks.source.object())),
            Framed::Last if blocks.whole && !blocks.empty => return Err(bgzf::missing_end_marker()),
            Framed::Last => self.input = Input::Done,
        }
        Ok(())
    }

    /// Reads the stream from compressed offset `start` on through `MultiGzDecoder`.
    fn fall_back(&mut self, start: usize) {
        self.starts.clear();
        let Input::Blocks(blocks) = std::mem::replace(&mut self.input, Input::Done) else {
            unreachable!("only a BGZF stream falls back to gzip decoding");
        };
        // The compressed bytes move to the decoder in the buffer that holds them.
        let Bytes { mut buf, len } = blocks.compressed;
        buf.truncate(len);
        buf.drain(..start);
        self.input = Input::Gzip(Box::new(MultiGzDecoder::new(Cursor::new(buf).chain(blocks.source))));
    }
}

/// How the blocks that [`Blocks::frame`] found end.
enum Framed {
    /// Others may follow.
    More,
    /// The stretches are read.
    Last,
    /// The bytes from `start` in the compressed buffer on do not form a canonical block.
    Irregular { start: usize },
}

impl Blocks {
    /// Finds the next `batch` blocks, or as many as there are.
    fn frame(&mut self, batch: usize) -> io::Result<Framed> {
        self.frames.clear();
        // What is left of a read moves to the front once it is little beside what was used of it.
        if 8 * self.compressed.len.saturating_sub(self.next) <= self.next {
            self.compressed.consume(std::mem::take(&mut self.next));
        }
        let begin = self.next;
        // The bytes between stretches count towards the batch, so that it holds no more
        // compressed bytes than its blocks may.
        while self.frames.len() < batch && (self.frames.is_empty() || self.next - begin < batch * MAX_DATA_LEN) {
            let Some(stretch) = self.stretches.get(self.read).cloned() else {
                return Ok(Framed::Last);
            };
            if self.at >= stretch.end.block && (self.at > stretch.end.block || stretch.end.within == 0) {
                self.read += 1;
                continue;
            }
            if self.at < stretch.start.block {
                self.pass_to(stretch.start.block);
            }
            let start = self.next;
            let available = self.available(start + HEADER_LEN, batch)?.saturating_sub(start);
            if available == 0 && self.whole {
                return Ok(Framed::Last);
            }
            let len = bgzf::block_len(&self.compressed.filled()[start.min(self.compressed.len)..]);
            let Some(len) = len else {
                return Ok(Framed::Irregular { start });
            };
            if self.available(start + len, batch)? < start + len {
                return Ok(Framed::Irregular { start });
            }
            let Some(data_len) = bgzf::data_len(&self.compressed.filled()[start..start + len]) else {
                return Ok(Framed::Irregular { start });
            };
            let from = if self.at == stretch.start.block { stretch.start.within } else { 0 };
            let to = if self.at == stretch.end.block { stretch.end.within } else { data_len };
            if from > to || to > data_len {
                return Ok(Framed::Irregular { start });
            }
            self.frames.push(Frame {
                range: start..start + len,
                at: self.at,
                data_len,
                kept: from..to,
            });
            self.empty = data_len == 0;
            self.framed.0 += len as u64;
            self.framed.1 += 1;
            self.next += len;
            self.at += len as u64;
        }
        Ok(Framed::More)
    }

    /// Inflates the blocks found on the pool, appending what is kept of them to `out`, up to the first
    /// that fails, whose number is returned.
    fn inflate(&self, out: &mut Bytes) -> Option<usize> {
        let compressed = self.compressed.filled();
        let mut outputs = Vec::with_capacity(self.frames.len());
        let mut rest = out.spare(self.frames.iter().map(|frame| frame.kept.len()).sum());
        for frame in &self.frames {
            let (output, tail) = std::mem::take(&mut rest).split_at_mut(frame.kept.len());
            outputs.push(output);
            rest = tail;
        }
        let inflated: Vec<bool> = self
            .frames
            .par_iter()
            .zip(outputs)
            .map_init(
                || (Decompressor::new(), Vec::new()),
                |(decompressor, aside), (frame, output)| {
                    frame.inflate(&compressed[frame.range.clone()], decompressor, aside, output).is_ok()
                },
            )
            .collect();
        let failed = inflated.iter().position(|&ok| !ok);
        let kept = &self.frames[..failed.unwrap_or(self.frames.len())];
        out.commit(kept.iter().map(|frame| frame.kept.len()).sum());
        failed
    }

    /// Moves on to the block at `offset` of the object, over bytes no stretch holds.
    fn pass_to(&mut self, offset: u64) {
        while let Some(range) = self.source.ranges().get(self.range)
            && offset >= range.end
        {
            self.next += (range.end - self.at) as usize;
            self.range += 1;
            self.at = self.source.ranges().get(self.range).map_or(offset, |next| next.start);
        }
        self.next += (offset - self.at) as usize;
        self.at = offset;
    }

    /// Reads from the source until `compressed` holds `len` bytes or the source is exhausted,
    /// returning how many bytes it holds. A read asks for what the rest of a batch of `batch`
    /// blocks is likely to take, as the blocks read so far go, so that one read, whose parts are
    /// read at once, gives a batch.
    fn available(&mut self, len: usize, batch: usize) -> io::Result<usize> {
        while self.compressed.len < len && !self.source_done {
            let mean = self.framed.0.checked_div(self.framed.1).unwrap_or(0) as usize;
            let likely = (batch - self.frames.len().min(batch)) * mean;
            // Besides one read, a batch's compressed bytes stay within what its blocks may take.
            let room = (batch * MAX_DATA_LEN).saturating_sub(self.compressed.len);
            let wanted = likely.min(room).max(SOURCE_READ_LEN).max(len - self.compressed.len);
            let wanted = match self.source.left() {
                Some(left) => usize::try_from(left).map_or(wanted, |left| left.min(wanted)),
                None => wanted,
            };
            if wanted == 0 {
                self.source_done = true;
                break;
            }
            match self.source.read(self.compressed.spare(wanted)) {
                Ok(0) => self.source_done = true,
                Ok(amt) => self.compressed.commit(amt),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(self.compressed.len)
    }
}

/// Reads up to `len` bytes from `reader` into `out`, returning `false` when the
/// reader was already exhausted. What a failing read leaves behind it is kept.
///
/// With `left`, the bytes the reader has left, no more than those are touched and one read, whose
/// parts are read at once, may give them all. Without it, the room for `len` bytes is touched a
/// source read at a time, so text shorter than a batch touches that text and at most one read
/// more, not the batch (#2399).
fn read_text(reader: &mut dyn Read, out: &mut Bytes, len: usize, left: Option<u64>) -> io::Result<bool> {
    let (len, step) = match left.map(usize::try_from) {
        Some(Ok(left)) => (len.min(left), len),
        Some(Err(_)) => (len, len),
        None => (len, SOURCE_READ_LEN),
    };
    out.reserve(len);
    let mut filled = 0usize;
    let result = loop {
        if filled == len {
            break Ok(());
        }
        match reader.read(out.spare(step.min(len - filled))) {
            Ok(0) => break Ok(()),
            Ok(amt) => {
                out.commit(amt);
                filled += amt;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => break Err(err),
        }
    };
    result.map(|()| filled > 0)
}
