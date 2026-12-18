//! Text files and remote text objects, such as a `.bim`, a `.psam` or a variant list, line by line.

use crate::files::is_remote_path;
use crate::pipeline_error::PipelineError;
use crate::reader::object::{Object, RangeReader};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

/// Text that is read line by line.
pub trait TextSource: Send {
    /// The next line without its line break, or `None` after the last.
    fn next_line(&mut self) -> Result<Option<&[u8]>, PipelineError>;
}

/// Opens the text at `path`. A remote one is kept in memory until [`forget_remote_text`], since one
/// command reads the same `.bim` several times: to count its rows, to name them and to match them.
/// One that is too long for that, such as the `.pvar` of sequenced genomes, is streamed.
pub fn open_text_source(path: &Path) -> Result<Box<dyn TextSource>, PipelineError> {
    open_keeping(&KEPT, path)
}

fn open_keeping(kept: &Kept, path: &Path) -> Result<Box<dyn TextSource>, PipelineError> {
    let bytes: Box<dyn Read + Send> = if is_remote_path(path) {
        let mut reader = RangeReader::whole(kept.open(path)?);
        reader.read_ahead();
        Box::new(reader)
    } else {
        let file = File::open(path)
            .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
        Box::new(file)
    };
    Ok(Box::new(Lines::new(path, bytes, READ_BYTES)))
}

/// The most bytes of one remote text that are kept: an eighth of the memory available when first
/// asked, and never more than 256 MiB, which its parts would all be requested at once for. A
/// machine whose memory limit cannot be established keeps none.
fn most_kept() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| (crate::memory::memory_bytes().1 / 8).min(256 << 20))
}

/// Forgets the remote texts read so far. Every command starts with this: a process may run several,
/// and a `.fam` uploaded again in between can list its people in another order.
pub fn forget_remote_text() {
    KEPT.0.lock().unwrap().clear();
}

static KEPT: LazyLock<Kept> = LazyLock::new(Kept::default);

/// Remote texts by path, each an object with all of its bytes.
#[derive(Default)]
struct Kept(Mutex<HashMap<PathBuf, Arc<Object>>>);

impl Kept {
    /// The remote text at `path`, kept if it is short enough.
    fn open(&self, path: &Path) -> Result<Arc<Object>, PipelineError> {
        if let Some(object) = self.0.lock().unwrap().get(path) {
            return Ok(Arc::clone(object));
        }
        let object = Object::open_whole(path)?;
        if object.len().is_none_or(|len| len > most_kept()) {
            return Ok(Arc::new(object));
        }
        let object = Arc::new(object.held()?);
        let mut kept = self.0.lock().unwrap();
        // Together they stay within twice the limit of one, so that a process that reads many
        // filesets stays bounded.
        let bytes: u64 = kept.values().chain([&object]).filter_map(|object| object.len()).sum();
        if bytes <= 2 * most_kept() {
            kept.insert(path.to_path_buf(), Arc::clone(&object));
        }
        Ok(object)
    }
}

/// Bytes one read asks for. Lines are slices of the read buffer, so a `.bim` of millions of lines
/// costs one read per megabyte and no copy per line.
const READ_BYTES: usize = 1 << 20;

struct Lines {
    path: PathBuf,
    bytes: Box<dyn Read + Send>,
    /// Grows when one line is longer than it.
    buffer: Vec<u8>,
    /// Where the next line starts in `buffer`.
    start: usize,
    /// End of the bytes read so far.
    end: usize,
    at_end: bool,
}

impl Lines {
    /// The lines of `bytes`, which came from `path`. The first read asks for `capacity` bytes.
    fn new(path: &Path, bytes: Box<dyn Read + Send>, capacity: usize) -> Self {
        Self {
            path: path.to_path_buf(),
            bytes,
            buffer: vec![0; capacity],
            start: 0,
            end: 0,
            at_end: false,
        }
    }
}

/// A line without the one carriage return a CRLF file leaves before its newline.
fn without_carriage_return(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

impl TextSource for Lines {
    fn next_line(&mut self) -> Result<Option<&[u8]>, PipelineError> {
        let mut scanned = self.start;
        loop {
            if let Some(offset) = memchr::memchr(b'\n', &self.buffer[scanned..self.end]) {
                let newline = scanned + offset;
                let start = std::mem::replace(&mut self.start, newline + 1);
                return Ok(Some(without_carriage_return(&self.buffer[start..newline])));
            }
            if self.at_end {
                if self.start == self.end {
                    return Ok(None);
                }
                let start = std::mem::replace(&mut self.start, self.end);
                return Ok(Some(without_carriage_return(&self.buffer[start..self.end])));
            }
            // Keep the unfinished line, make room behind it, and read on.
            if self.start > 0 {
                self.buffer.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            }
            if self.end == self.buffer.len() {
                self.buffer.resize(2 * self.buffer.len(), 0);
            }
            scanned = self.end;
            match self.bytes.read(&mut self.buffer[self.end..]) {
                Ok(0) => self.at_end = true,
                Ok(read) => self.end += read,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(PipelineError::Io(format!("Reading {}: {e}", self.path.display()))),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::tests::serve_http_responses;
    use crate::reader::tests::serve;
    use std::io::BufRead;

    fn lines(mut source: Box<dyn TextSource>) -> Vec<String> {
        let mut lines = Vec::new();
        while let Some(line) = source.next_line().expect("line") {
            lines.push(String::from_utf8(line.to_vec()).expect("UTF-8"));
        }
        lines
    }

    #[test]
    fn a_remote_text_is_asked_for_once_in_a_run() {
        let body = "1\trs1\t0\t10\tA\tG\r\n1\trs2\t0\t20\tC\tT";
        let uploaded_again = "1\trs2\t0\t20\tC\tT\r\n1\trs1\t0\t10\tA\tG";
        let answer = |body: &str| {
            let len = body.len();
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/{len}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{body}",
                len - 1
            )
        };
        let (url, server) = serve_http_responses(vec![answer(body), answer(uploaded_again)]);
        let kept = Kept::default();
        let read = || lines(open_keeping(&kept, Path::new(&url)).expect("remote text"));
        let expected = ["1\trs1\t0\t10\tA\tG", "1\trs2\t0\t20\tC\tT"];
        assert_eq!(read(), expected);
        // A request here would be given the file uploaded again.
        assert_eq!(read(), expected);
        // The next run reads the file as it is by then.
        kept.0.lock().unwrap().clear();
        assert_eq!(read(), [expected[1], expected[0]]);
        server.join().expect("one request for each run");
    }

    #[test]
    fn a_server_without_ranges_sends_a_text_once_too() {
        let (address, requests) = serve(vec![("/cohort.fam", b"f1 p1 0 0 1 -9\nf2 p2 0 0 2 -9\n".to_vec())], false);
        let path = PathBuf::from(format!("{address}/cohort.fam"));
        let kept = Kept::default();
        for _ in 0..2 {
            let source = open_keeping(&kept, &path).expect("remote text");
            assert_eq!(lines(source), ["f1 p1 0 0 1 -9", "f2 p2 0 0 2 -9"]);
        }
        assert_eq!(requests.lock().expect("log").len(), 2, "one for a range, which it does not serve, and one for all");
        let missing = open_keeping(&kept, Path::new(&format!("{address}/cohort.bim"))).err();
        assert!(matches!(missing, Some(PipelineError::NotFound(_))), "{missing:?}");
    }

    #[test]
    fn lines_are_the_same_at_every_buffer_size() {
        let texts: [&'static [u8]; 11] = [
            b"",
            b"\n",
            b"\n\n",
            b"a",
            b"a\n",
            b"a\r\n",
            b"a\r",
            b"a\nb",
            b"a\n\nb\r\n\r\nlast line without a newline\r",
            b"\r\n\r",
            b"line one\nline two runs past sixty-four bytes, so it spans several reads\n",
        ];
        for text in texts {
            let expected: Vec<String> = io::Cursor::new(text)
                .split(b'\n')
                .map(|line| String::from_utf8(line.expect("line")).expect("UTF-8"))
                .map(|line| line.strip_suffix('\r').map_or(line.clone(), str::to_string))
                .collect();
            for capacity in 1..=64 {
                let source = Lines::new(Path::new("text"), Box::new(text), capacity);
                assert_eq!(lines(Box::new(source)), expected, "{text:?} at capacity {capacity}");
            }
            let file = tempfile::NamedTempFile::new().expect("create fixture");
            std::fs::write(file.path(), text).expect("write fixture");
            assert_eq!(lines(open_text_source(file.path()).expect("local text")), expected, "{text:?}");
        }
    }
}
