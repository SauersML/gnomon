//! A file of calls of which a batch's records are fetched together.

use super::rows::failed;
use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use crate::reader::object::{Object, RangeReader, join_near};
use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, RwLock};

/// A `.pgen` or `.bed`, with the records of the current batch in memory once they are asked for.
pub(super) struct Fetched {
    pub(super) object: Arc<Object>,
    pub(super) len: u64,
    held: RwLock<Held>,
}

/// Ranges of a file, ascending, with the place of each one's bytes in `bytes`.
#[derive(Default)]
struct Held {
    ranges: Vec<(Range<u64>, usize)>,
    bytes: Vec<u8>,
}

impl Fetched {
    pub(super) fn open(path: &Path) -> Result<Self, PipelineError> {
        let object = Object::open(path)?;
        let len = object
            .len()
            .ok_or_else(|| failed(path, "its server does not say how long it is, or serve parts of it"))?;
        Ok(Self {
            object: Arc::new(object),
            len,
            held: RwLock::default(),
        })
    }

    /// Reads `ranges`, in any order, and lets go of those it held.
    pub(super) fn hold(&self, mut ranges: Vec<Range<u64>>) -> Result<(), PipelineError> {
        ranges.retain(|range| !range.is_empty());
        ranges.sort_unstable_by_key(|range| range.start);
        let ranges = join_near(ranges);
        if let Some(last) = ranges.last().filter(|last| last.end > self.len) {
            let message = format!("it is truncated: a variant ends at byte {} of {}", last.end, self.len);
            return Err(failed(self.object.path(), message));
        }
        let mut held = self.held.write().expect("no reader of the batch panicked");
        let mut len = 0usize;
        held.ranges.clear();
        for range in &ranges {
            held.ranges.push((range.clone(), len));
            len += (range.end - range.start) as usize;
        }
        held.bytes.resize(len, 0);
        RangeReader::planned(Arc::clone(&self.object), ranges)
            .read_exact(&mut held.bytes)
            .map_err(|err| failed(self.object.path(), err))
    }
}

/// Its errors do not name the file: whoever decodes a record says which one it is.
impl ByteRangeSource for Fetched {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        let end = offset.saturating_add(dst.len() as u64);
        if end > self.len {
            return Err(PipelineError::Io("it is truncated".to_string()));
        }
        let held = self.held.read().expect("no reader of the batch panicked");
        let after = held.ranges.partition_point(|(range, _)| range.end < end);
        if let Some((range, start)) = held.ranges.get(after).filter(|(range, _)| range.start <= offset) {
            let start = start + (offset - range.start) as usize;
            dst.copy_from_slice(&held.bytes[start..start + dst.len()]);
            return Ok(());
        }
        self.object
            .read_at(offset, dst)
            .map_err(|err| PipelineError::Io(err.to_string()))
    }
}
