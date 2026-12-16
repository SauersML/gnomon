//! A file of calls of which a batch's records are fetched together.

use super::rows::failed;
use crate::files::ByteRangeSource;
use crate::pipeline_error::PipelineError;
use crate::reader::object::{Object, RangeReader, join_within};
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

    /// Reads `ranges`, in any order, and lets go of those it held. What lies between them is not kept.
    pub(super) fn hold(&self, mut ranges: Vec<Range<u64>>) -> Result<(), PipelineError> {
        ranges.retain(|range| !range.is_empty());
        ranges.sort_unstable_by_key(|range| range.start);
        let ranges = join_within(0, ranges);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tests::serve;

    /// Records near one another are read together, and no more than the records is held.
    #[test]
    fn what_lies_between_records_is_not_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let local = dir.path().join("records");
        let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&local, &bytes).expect("write");
        let (address, requests) = serve(vec![("/records", bytes.clone())], true);
        // Past the 256 KiB that the opening request gives.
        let records: Vec<Range<u64>> = (15..149).map(|place| place * 20_000..place * 20_000 + 10).collect();
        for path in [local.as_path(), Path::new(&format!("{address}/records"))] {
            let file = Fetched::open(path).expect("open");
            requests.lock().expect("log").clear();
            file.hold(records.iter().rev().cloned().collect()).expect("hold");
            assert_eq!(file.held.read().expect("held").bytes.len(), 1_340);
            let asked = requests.lock().expect("log").len();
            assert!(asked <= 3, "{asked} requests");
            for record in &records {
                let mut read = [0u8; 10];
                file.read_at(record.start, &mut read).expect("read");
                assert_eq!(read, bytes[record.start as usize..record.end as usize]);
            }
            assert_eq!(requests.lock().expect("log").len(), asked, "{}", path.display());
        }
    }
}
