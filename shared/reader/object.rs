//! The bytes of one file or remote object, read by range.
//!
//! A local file is read with positional reads, on the pool when a read is long. A remote object
//! is read with range requests: one at a time while its header is looked for, then, once the
//! ranges a run needs are known, ahead of the reader and many at once. A web server that does
//! not serve ranges sends the whole object as one stream.

use crate::files::{OpenedObject, RangeAccess, open_object, stream};
use crate::pipeline_error::PipelineError;
use crate::range_fetch::{PlannedReader, RangePlan, fetch_rest, remote_limits};
use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Bytes one positional read of a local file asks for.
const LOCAL_READ_LEN: usize = 1 << 20;
/// Bytes the request that opens a remote object asks for: most headers whole.
const FIRST_REQUEST_LEN: usize = 256 << 10;
/// The same for an object read to its end, such as an index or a text: most of them whole.
const FIRST_WHOLE_REQUEST_LEN: usize = 4 << 20;
/// Unread bytes one request covers to reach the next range, instead of paying a request's wait.
const LARGEST_GAP: u64 = RangePlan::MAX_GAP;

/// One open file or remote object.
pub(crate) struct Object {
    path: PathBuf,
    /// Its length, unless a server that streams it does not say.
    len: Option<u64>,
    access: RangeAccess,
    /// The bytes in memory: those the request that opened a remote object gave, or all.
    first: Vec<u8>,
}

impl Object {
    pub(crate) fn open(path: &Path) -> Result<Self, PipelineError> {
        Self::open_with(path, FIRST_REQUEST_LEN)
    }

    fn open_with(path: &Path, first_len: usize) -> Result<Self, PipelineError> {
        let OpenedObject { len, access, first } = open_object(path, first_len)?;
        Ok(Self {
            path: path.to_path_buf(),
            len,
            access,
            first,
        })
    }

    /// The object at `url`, which one request streams to a reader that goes through it once.
    pub(crate) fn streamed(url: &str) -> Self {
        let address = url.to_string();
        let access = RangeAccess::Streamed(Box::new(move || stream(&address)));
        Self { path: PathBuf::from(url), len: None, access, first: Vec::new() }
    }

    /// Opens an object that is read to its end.
    pub(crate) fn open_whole(path: &Path) -> Result<Self, PipelineError> {
        Self::open_with(path, FIRST_WHOLE_REQUEST_LEN)
    }

    /// The bytes of a local file, mapped, for reads that mostly go through it from its start to its end.
    pub(crate) fn map(&self) -> io::Result<Option<Mmap>> {
        let RangeAccess::Local(file) = &self.access else {
            return Ok(None);
        };
        // SAFETY: the file is an input, which nothing rewrites during a run.
        let map = unsafe { Mmap::map(file) }?;
        #[cfg(unix)]
        map.advise(memmap2::Advice::Sequential)?;
        Ok(Some(map))
    }

    /// Every byte of the object at `path`, such as an index.
    pub(crate) fn read_whole(path: &Path) -> Result<Vec<u8>, PipelineError> {
        Ok(Self::open_whole(path)?.held()?.first)
    }

    /// The object with all of its bytes in memory.
    pub(crate) fn held(mut self) -> Result<Self, PipelineError> {
        if self.is_held() {
            return Ok(self);
        }
        let failed = |err: io::Error| PipelineError::Io(format!("Reading {}: {err}", self.path.display()));
        let mut bytes = std::mem::take(&mut self.first);
        match (&self.access, self.len) {
            (RangeAccess::Ranged(fetch), Some(len)) => bytes = fetch_rest(bytes, len, fetch)?,
            (RangeAccess::Ranged(_), None) => unreachable!("ranges are served of a known length"),
            (RangeAccess::Local(file), _) => {
                let mut file = file;
                file.read_to_end(&mut bytes).map_err(failed)?;
            }
            (RangeAccess::Streamed(open), _) => {
                open().read_to_end(&mut bytes).map_err(failed)?;
            }
        }
        self.len = Some(bytes.len() as u64);
        self.first = bytes;
        Ok(self)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn len(&self) -> Option<u64> {
        self.len
    }

    /// Whether all of the object is in memory, as when the request that opened it gave that much.
    pub(crate) fn is_held(&self) -> bool {
        self.len.is_some_and(|len| self.first.len() as u64 >= len)
    }

    /// Whether the object's ranges can be read in any order.
    pub(crate) fn serves_ranges(&self) -> bool {
        !matches!(self.access, RangeAccess::Streamed(_))
    }

    pub(crate) fn is_local(&self) -> bool {
        matches!(self.access, RangeAccess::Local(_))
    }

    /// Whether the object is remote and its ranges can be read in any order.
    pub(crate) fn is_remote(&self) -> bool {
        matches!(self.access, RangeAccess::Ranged(_))
    }

    /// A reader that fetches `ranges`, which ascend and are disjoint, of a remote object ahead of
    /// its caller, near ones with one request. `None` for another object, and when the opening
    /// request gave them all.
    fn read_ahead(&self, mut ranges: Vec<Range<u64>>) -> Option<PlannedReader> {
        let RangeAccess::Ranged(fetch) = &self.access else {
            return None;
        };
        ranges.retain(|range| range.end > self.first.len() as u64);
        let plan = RangePlan::over(join_near(ranges));
        (!plan.is_empty()).then(|| PlannedReader::with_limits(plan, Arc::clone(fetch), remote_limits()))
    }

    /// Fills `dst` from `offset`.
    pub(crate) fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let held = usize::try_from(offset)
            .ok()
            .and_then(|start| self.first.get(start..start.checked_add(dst.len())?));
        match (held, &self.access) {
            (Some(bytes), _) => dst.copy_from_slice(bytes),
            (None, RangeAccess::Local(file)) => read_local(file, offset, dst)?,
            (None, RangeAccess::Ranged(fetch)) => {
                dst.copy_from_slice(&fetch(offset, dst.len()).map_err(io::Error::other)?);
            }
            (None, RangeAccess::Streamed(_)) => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("the server of {} does not serve byte ranges", self.path.display()),
                ));
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for Object {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Object")
            .field("path", &self.path)
            .field("len", &self.len)
            .finish()
    }
}

/// Fills `dst` from `offset` of `file`, on the pool when it is long.
fn read_local(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    if dst.len() <= LOCAL_READ_LEN {
        return read_exact_at(file, dst, offset);
    }
    dst.par_chunks_mut(LOCAL_READ_LEN)
        .enumerate()
        .try_for_each(|(index, piece)| read_exact_at(file, piece, offset + (index * LOCAL_READ_LEN) as u64))
}

#[cfg(unix)]
fn read_exact_at(file: &File, dst: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, dst, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !dst.is_empty() {
        let read = std::os::windows::fs::FileExt::seek_read(file, dst, offset)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        dst = &mut dst[read..];
        offset += read as u64;
    }
    Ok(())
}

/// Fills `pieces`, each with its place in `file`, on the pool: those near one another with one read.
fn read_pieces(file: &File, mut pieces: Vec<(u64, &mut [u8])>) -> io::Result<()> {
    let mut reads = Vec::new();
    let mut rest = &mut pieces[..];
    while !rest.is_empty() {
        let taken = one_read(rest.iter().map(|(offset, piece)| *offset..*offset + piece.len() as u64));
        let (read, after) = std::mem::take(&mut rest).split_at_mut(taken);
        reads.push(read);
        rest = after;
    }
    reads.into_par_iter().try_for_each_init(Vec::new, |span: &mut Vec<u8>, read| {
        if let [(offset, piece)] = read {
            return read_local(file, *offset, piece);
        }
        let start = read[0].0;
        let end = read.last().map_or(start, |(offset, piece)| *offset + piece.len() as u64);
        span.resize((end - start) as usize, 0);
        read_exact_at(file, span, start)?;
        for (offset, piece) in read {
            let at = (*offset - start) as usize;
            piece.copy_from_slice(&span[at..at + piece.len()]);
        }
        Ok(())
    })
}

/// How many of `pieces` of a local file one read takes in: the first, and those that follow it with
/// no more than a request's gap ahead of each, as long as the read stays short.
pub(crate) fn one_read(mut pieces: impl Iterator<Item = Range<u64>>) -> usize {
    let Some(first) = pieces.next() else {
        return 0;
    };
    let mut end = first.end;
    let near = |piece: &Range<u64>| {
        let joins = (end..=end + LARGEST_GAP).contains(&piece.start) && piece.end - first.start <= LOCAL_READ_LEN as u64;
        end = piece.end;
        joins
    };
    1 + pieces.take_while(near).count()
}

/// The fewest ranges that cover `needed`, which ascend, with no two of them nearer than one
/// request's gap.
pub(crate) fn join_near(needed: impl IntoIterator<Item = Range<u64>>) -> Vec<Range<u64>> {
    join_within(LARGEST_GAP, needed)
}

/// The fewest ranges that cover `needed`, which ascend, with more than `gap` bytes between them.
pub(crate) fn join_within(gap: u64, needed: impl IntoIterator<Item = Range<u64>>) -> Vec<Range<u64>> {
    let mut ranges: Vec<Range<u64>> = Vec::new();
    for range in needed {
        match ranges.last_mut() {
            Some(last) if range.start <= last.end.saturating_add(gap) => {
                last.end = last.end.max(range.end);
            }
            _ => ranges.push(range),
        }
    }
    ranges
}

/// The bytes of an object's `ranges`, one after the other, as one stream.
pub(crate) struct RangeReader {
    object: Arc<Object>,
    /// Disjoint, ascending and not empty.
    ranges: Vec<Range<u64>>,
    /// The range the next byte lies in, and that byte's offset in the object.
    range: usize,
    at: u64,
    source: Source,
}

/// Where a [`RangeReader`]'s bytes come from.
enum Source {
    /// The object's ranges, each read when it is asked for.
    Direct,
    /// A remote object's ranges, fetched ahead of the reader.
    Ahead(PlannedReader),
    /// An object its server only streams.
    Stream(Box<dyn Read + Send>),
}

impl RangeReader {
    /// The whole object, asked for piece by piece as it is read: a remote object's header is read
    /// this way, so that nothing past it is fetched. [`Self::read_ahead`] fetches the rest ahead.
    pub(crate) fn whole(object: Arc<Object>) -> Self {
        let len = object.len;
        Self::over(object, std::iter::once(0..len.unwrap_or(u64::MAX)).collect())
    }

    /// The object's `ranges`, which ascend and are disjoint, fetched ahead when it is remote.
    pub(crate) fn planned(object: Arc<Object>, ranges: Vec<Range<u64>>) -> Self {
        let mut reader = Self::over(object, ranges);
        reader.read_ahead();
        reader
    }

    fn over(object: Arc<Object>, mut ranges: Vec<Range<u64>>) -> Self {
        ranges.retain(|range| !range.is_empty());
        let source = match &object.access {
            RangeAccess::Streamed(open) if !object.is_held() => Source::Stream(open()),
            _ => Source::Direct,
        };
        Self {
            at: ranges.first().map_or(0, |range| range.start),
            object,
            ranges,
            range: 0,
            source,
        }
    }

    /// Fetches what is left of a remote object's ranges ahead of the reader from here on.
    pub(crate) fn read_ahead(&mut self) {
        let held = self.object.first.len() as u64;
        let left = self.ranges[self.range.min(self.ranges.len())..]
            .iter()
            .enumerate()
            .map(|(index, range)| if index == 0 { self.at..range.end } else { range.clone() })
            .map(|range| range.start.max(held)..range.end)
            .filter(|range| !range.is_empty())
            .collect();
        if matches!(self.source, Source::Direct)
            && let Some(reader) = self.object.read_ahead(left)
        {
            self.source = Source::Ahead(reader);
        }
    }

    pub(crate) fn object(&self) -> &Arc<Object> {
        &self.object
    }

    pub(crate) fn ranges(&self) -> &[Range<u64>] {
        &self.ranges
    }

    /// The bytes left to read, when the object's length is known.
    pub(crate) fn left(&self) -> Option<u64> {
        self.object.len?;
        let mut left = 0;
        for (index, range) in self.ranges.iter().enumerate().skip(self.range) {
            left += range.end - if index == self.range { self.at } else { range.start };
        }
        Some(left)
    }
}

impl Read for RangeReader {
    /// Fills `buf`, unless the ranges end first or the opening request gave the next bytes.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Source::Stream(stream) = &mut self.source {
            return stream.read(buf);
        }
        // The bytes the opening request gave are taken alone, not asked for again with more.
        let held = self.object.first.len() as u64;
        let most = match &self.source {
            Source::Direct if self.at < held => usize::try_from(held - self.at).unwrap_or(usize::MAX),
            _ => usize::MAX,
        };
        // Each piece of `buf` with its place in the object.
        let mut pieces: Vec<(u64, &mut [u8])> = Vec::new();
        let most = most.min(buf.len());
        let mut rest = &mut buf[..most];
        while let Some(range) = self.ranges.get(self.range)
            && !rest.is_empty()
        {
            let len = usize::try_from(range.end - self.at).map_or(rest.len(), |left| left.min(rest.len()));
            let (piece, tail) = std::mem::take(&mut rest).split_at_mut(len);
            pieces.push((self.at, piece));
            rest = tail;
            self.at += len as u64;
            if self.at == range.end {
                self.range += 1;
                self.at = self.ranges.get(self.range).map_or(self.at, |next| next.start);
            }
        }
        let read = pieces.iter().map(|(_, piece)| piece.len()).sum();
        match (&self.source, &self.object.access) {
            (Source::Ahead(planned), _) => {
                for (offset, piece) in pieces {
                    // The bytes the opening request gave are not in the plan.
                    let split = usize::try_from(held.saturating_sub(offset)).map_or(piece.len(), |n| n.min(piece.len()));
                    let (known, fetched) = piece.split_at_mut(split);
                    if !known.is_empty() {
                        self.object.read_at(offset, known)?;
                    }
                    planned
                        .read_at(offset + split as u64, fetched)
                        .map_err(io::Error::other)?;
                }
            }
            (_, RangeAccess::Local(file)) => read_pieces(file, pieces)?,
            _ => {
                for (offset, piece) in pieces {
                    self.object.read_at(offset, piece)?;
                }
            }
        }
        Ok(read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_ranges_share_a_request_and_far_ones_do_not() {
        let gap = LARGEST_GAP;
        let joined = join_near([0..10, 10..20, 15..18, 20 + gap..30 + gap, 31 + 2 * gap..40 + 2 * gap]);
        assert_eq!(joined, [0..30 + gap, 31 + 2 * gap..40 + 2 * gap]);
        assert_eq!(join_near([]), Vec::<Range<u64>>::new());
    }

    #[test]
    fn one_read_takes_in_near_pieces_and_stays_short() {
        let every = |step: u64| (0..1_000).map(move |piece| piece * step..piece * step + 10);
        assert_eq!(one_read(every(10)), 1_000);
        assert_eq!(one_read(every(50_000)), 1 + (LOCAL_READ_LEN - 10) / 50_000);
        assert_eq!(one_read(every(LARGEST_GAP + 10)), 1 + (LOCAL_READ_LEN - 10) / (LARGEST_GAP as usize + 10));
        assert_eq!(one_read(every(LARGEST_GAP + 11)), 1);
        // One behind the first, one that overlaps it, and a first that is long by itself.
        assert_eq!(one_read([100..200, 50..60].into_iter()), 1);
        assert_eq!(one_read([100..200, 150..250].into_iter()), 1);
        let long = 3 * LOCAL_READ_LEN as u64;
        assert_eq!(one_read([0..long, long..long + 1].into_iter()), 1);
    }

    #[test]
    fn a_reader_gives_its_ranges_one_after_the_other() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bytes");
        let bytes: Vec<u8> = (0..3_500_000u32).map(|i| (i % 253) as u8).collect();
        std::fs::write(&path, &bytes).expect("write");
        let object = Arc::new(Object::open(&path).expect("open"));
        assert_eq!(object.len(), Some(bytes.len() as u64));
        let ranges = vec![3..3, 5..9, 100..2_600_000, 2_600_001..3_500_000];
        let expected: Vec<u8> = ranges
            .iter()
            .flat_map(|range| &bytes[range.start as usize..range.end as usize])
            .copied()
            .collect();
        for len in [1usize << 22, 700_001, 1 << 20] {
            let mut reader = RangeReader::planned(Arc::clone(&object), ranges.clone());
            assert_eq!(reader.left(), Some(expected.len() as u64));
            let mut read = Vec::new();
            let mut buffer = vec![0u8; len];
            loop {
                match reader.read(&mut buffer).expect("read") {
                    0 => break,
                    n => read.extend_from_slice(&buffer[..n]),
                }
            }
            assert_eq!(reader.left(), Some(0));
            assert!(read == expected, "reads of {len} bytes");
        }
        assert_eq!(Object::read_whole(&path).expect("read whole"), bytes);
        // A file that ends ahead of a range is an error, not a short read.
        let mut past = [0u8; 4];
        assert!(object.read_at(bytes.len() as u64 - 2, &mut past).is_err());
    }
}
