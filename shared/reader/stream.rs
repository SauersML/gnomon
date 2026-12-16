//! A VCF or BCF file as batches of inflated bytes.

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

    /// The bytes this buffer has touched, which it keeps.
    pub(crate) fn touched(&self) -> usize {
        self.buf.len()
    }

    /// The bytes it may hold until it moves to a larger allocation.
    pub(crate) fn capacity(&self) -> usize {
        self.buf.capacity()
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
    /// What the gzip decoder a stream fell back to holds: the compressed bytes it was handed and
    /// its own buffers, within a source read.
    fallback: usize,
    /// How many bytes it has given.
    given: u64,
    /// Where the data of each block starts among those bytes, and the block in the file, as far
    /// back as the caller holds bytes. Text is one block. Empty when the file cannot be read again
    /// from a place in it.
    starts: Vec<(u64, u64)>,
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

/// One canonical block in [`Blocks::compressed`].
struct Frame {
    range: Range<usize>,
    data_len: usize,
    /// The part of its data that the stretches hold.
    kept: Range<usize>,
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
            starts.push((0, 0));
            Input::Plain {
                first: Cursor::new(buf),
                source,
            }
        };
        Ok(Self {
            input,
            fallback: 0,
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
            fallback: 0,
            given: 0,
            starts: Vec::new(),
        }
    }

    /// Where the byte `back` bytes ahead of the end of those given lies, which the caller must
    /// still hold: its block's offset in the file, and its own in what that inflates to. `None`
    /// when the file cannot be read again from there.
    pub(crate) fn place(&self, back: usize) -> Option<(u64, u64)> {
        let at = self.given.checked_sub(back as u64)?;
        let block = self.starts.partition_point(|&(start, _)| start <= at).checked_sub(1)?;
        let (start, offset) = self.starts[block];
        Some((offset, at - start))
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

    /// The compressed bytes held, and those the buffer that holds them may.
    pub(crate) fn compressed(&self) -> (usize, usize) {
        match &self.input {
            Input::Blocks(blocks) => (blocks.compressed.touched(), blocks.compressed.capacity()),
            Input::Plain { .. } | Input::Gzip(_) | Input::Done => (self.fallback, 0),
        }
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

    /// The most bytes held besides [`Self::compressed`]: those fetched ahead of the reader.
    pub(crate) fn fetched_ahead(&self) -> usize {
        match &self.input {
            Input::Blocks(blocks) => blocks.source.held_bytes(),
            Input::Plain { source, .. } => source.held_bytes(),
            Input::Gzip(_) | Input::Done => 0,
        }
    }

    /// Appends at most `blocks` BGZF blocks of inflated bytes to `out`, or as many blocks' worth
    /// of other bytes, returning `false` once the stream is exhausted. What a failing read leaves
    /// behind it is kept.
    pub(crate) fn fill(&mut self, out: &mut Bytes, blocks: usize) -> io::Result<bool> {
        let held = out.len;
        let oldest = self.given.saturating_sub(held as u64);
        let passed = self.starts.partition_point(|&(start, _)| start <= oldest).saturating_sub(1);
        self.starts.drain(..passed);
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
        let filled = reading.fill(out, blocks)?;
        if reading.whole {
            let mut data = self.given;
            for frame in &reading.frames {
                self.starts.push((data, reading.at - (reading.next - frame.range.start) as u64));
                data += frame.data_len as u64;
            }
        }
        match filled {
            Filled::More => Ok(true),
            Filled::Last { any } => {
                self.input = Input::Done;
                Ok(any)
            }
            Filled::Irregular { start } => {
                self.fall_back(start);
                Ok(true)
            }
        }
    }

    /// Reads the stream from compressed offset `start` on through `MultiGzDecoder`.
    fn fall_back(&mut self, start: usize) {
        self.starts.clear();
        let Input::Blocks(blocks) = std::mem::replace(&mut self.input, Input::Done) else {
            unreachable!("only a BGZF stream falls back to gzip decoding");
        };
        // The compressed bytes move to the decoder in the buffer that holds them.
        let Bytes { mut buf, len } = blocks.compressed;
        self.fallback = buf.len().saturating_add(SOURCE_READ_LEN);
        buf.truncate(len);
        buf.drain(..start);
        self.input = Input::Gzip(Box::new(MultiGzDecoder::new(Cursor::new(buf).chain(blocks.source))));
    }
}

/// What one fill of [`Blocks`] came to.
enum Filled {
    More,
    /// The stretches are read, with whether this fill held any block.
    Last { any: bool },
    /// The bytes from `start` in the compressed buffer on do not form a canonical block.
    Irregular { start: usize },
}

impl Blocks {
    fn fill(&mut self, out: &mut Bytes, batch: usize) -> io::Result<Filled> {
        self.compressed.consume(self.next);
        self.next = 0;
        self.frames.clear();
        let mut total = 0usize;
        let mut last = false;
        // Where the file stops being canonical BGZF, when it does in this batch.
        let mut irregular = None;
        // The bytes between stretches count towards the batch, so that it holds no more
        // compressed bytes than its blocks may.
        while self.frames.len() < batch && (self.frames.is_empty() || self.next < batch * MAX_DATA_LEN) {
            let Some(stretch) = self.stretches.get(self.read).cloned() else {
                last = true;
                break;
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
                last = true;
                break;
            }
            let len = bgzf::block_len(&self.compressed.filled()[start.min(self.compressed.len)..]);
            let Some(len) = len else {
                irregular = Some(start);
                break;
            };
            if self.available(start + len, batch)? < start + len {
                irregular = Some(start);
                break;
            }
            let Some(data_len) = bgzf::data_len(&self.compressed.filled()[start..start + len]) else {
                irregular = Some(start);
                break;
            };
            let from = if self.at == stretch.start.block { stretch.start.within } else { 0 };
            let to = if self.at == stretch.end.block { stretch.end.within } else { data_len };
            if from > to || to > data_len {
                irregular = Some(start);
                break;
            }
            self.frames.push(Frame {
                range: start..start + len,
                data_len,
                kept: from..to,
            });
            total += to - from;
            self.empty = data_len == 0;
            self.framed.0 += len as u64;
            self.framed.1 += 1;
            self.next += len;
            self.at += len as u64;
        }
        let failed = self.inflate(out, total);
        if let Some(index) = failed {
            irregular = Some(self.frames[index].range.start);
        }
        if let Some(start) = irregular {
            if self.whole {
                return Ok(Filled::Irregular { start });
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "a BGZF block of {}, which its index places there, is not whole; the file is corrupt, or its index is of another file",
                    self.source.object().path().display()
                ),
            ));
        }
        if last && self.whole && !self.empty {
            return Err(bgzf::missing_end_marker());
        }
        Ok(if last {
            Filled::Last {
                any: !self.frames.is_empty(),
            }
        } else {
            Filled::More
        })
    }

    /// Inflates the batch's frames on the pool, appending the `total` bytes kept of them to
    /// `out`, up to the first that fails, whose number is returned.
    fn inflate(&self, out: &mut Bytes, total: usize) -> Option<usize> {
        let compressed = self.compressed.filled();
        let mut outputs = Vec::with_capacity(self.frames.len());
        let mut rest = out.spare(total);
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
                |(decompressor, data), (frame, output)| {
                    let block = &compressed[frame.range.clone()];
                    if frame.kept.len() == frame.data_len {
                        return bgzf::inflate(block, decompressor, output).is_ok();
                    }
                    // A block that a stretch begins or ends in is inflated aside.
                    data.resize(MAX_DATA_LEN, 0);
                    let data = &mut data[..frame.data_len];
                    let whole = bgzf::inflate(block, decompressor, data).is_ok();
                    output.copy_from_slice(&data[frame.kept.clone()]);
                    whole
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
