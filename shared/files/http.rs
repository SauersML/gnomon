//! Objects on web servers. Most servers send any range of one; the others only the whole object, as one stream.

use super::{OpenedObject, RangeAccess, ensure_rustls_provider};
use crate::pipeline_error::PipelineError;
use log::warn;
use reqwest::blocking::{Client, RequestBuilder, Response};
use reqwest::header::{CONTENT_LENGTH, CONTENT_RANGE, ETAG, HeaderName, LAST_MODIFIED, RANGE};
use reqwest::{IntoUrl, StatusCode};
use std::io::{self, Read};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};
use std::time::Duration;

/// How often a request is made that fails in a way which may pass.
const ATTEMPTS: usize = 4;
/// The wait after the first such failure. Each further one is twice as long.
const FIRST_WAIT: Duration = Duration::from_millis(250);
/// The most time that a request for a part may take, so that a stalled one does not hold its worker for good.
pub(super) const TIMEOUT: Duration = Duration::from_secs(120);
/// A client drives its connections from one thread. Several keep TLS and HTTP work off a single core
/// when many requests run at once.
const CLIENTS: usize = 4;
/// The most of a refusal that is read, since a server may send any page with it.
const LONGEST_REFUSAL: u64 = 64 << 10;

/// Why a request failed, and whether that may pass.
pub(super) type Failure = (PipelineError, bool);
/// Makes the request for one object, but for its range.
pub(super) type Request = Arc<dyn Fn() -> Result<RequestBuilder, Failure> + Send + Sync>;

/// A request for `url` by one of the clients that all objects share, and with them their connections.
pub(super) fn get(url: impl IntoUrl) -> Result<RequestBuilder, Failure> {
    static SHARED: LazyLock<Result<Vec<Client>, PipelineError>> = LazyLock::new(|| {
        ensure_rustls_provider();
        // The transfer of a whole object may take any time.
        let build = |_| Client::builder().user_agent("gnomon-http-client/1.0").timeout(None::<Duration>).build();
        let built: Result<Vec<Client>, reqwest::Error> = (0..CLIENTS).map(build).collect();
        built.map_err(|error| PipelineError::Io(format!("Failed to build HTTP client: {error}")))
    });
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let clients = SHARED.as_ref().map_err(|error| (error.clone(), false))?;
    Ok(clients[NEXT.fetch_add(1, Ordering::Relaxed) % CLIENTS].get(url))
}

/// Opens the object at `url`, with its first `first_len` bytes.
pub(super) fn open(url: &str, first_len: usize) -> Result<OpenedObject, PipelineError> {
    let address = url.to_string();
    open_with(url, Arc::new(move || get(&address)), first_len)
}

/// Opens the object that `request` asks for and that messages call `name`, with its first `first_len` bytes.
/// This takes one request, whose answer gives the object's length too.
pub(super) fn open_with(name: &str, request: Request, first_len: usize) -> Result<OpenedObject, PipelineError> {
    let opened = retried(|| ask(name, &request, 0, first_len.max(1)))?;
    let name = name.to_string();
    let (first, len, upload) = match opened {
        Answer::Range { bytes, len, upload } => (bytes, len, upload),
        Answer::Whole { len } => {
            let open = move || -> Box<dyn Read + Send> {
                Box::new(Stream { name: name.clone(), request: Arc::clone(&request), response: None })
            };
            return Ok(OpenedObject { len, access: RangeAccess::Streamed(Box::new(open)), first: Vec::new() });
        }
    };
    let upload = upload.map_or_else(OnceLock::new, OnceLock::from);
    let fetch = move |start: u64, length: usize| {
        let failed = |what: String| (PipelineError::Io(format!("{name} {what}")), false);
        let is_other = |mark: &String| upload.get_or_init(|| mark.clone()) != mark;
        retried(|| match ask(&name, &request, start, length)? {
            Answer::Range { len: now, upload, .. } if now != len || upload.as_ref().is_some_and(is_other) => {
                Err(failed("was uploaded again while it was read; run the command again".into()))
            }
            Answer::Range { bytes, .. } if bytes.len() == length => Ok(bytes),
            Answer::Range { .. } => Err(failed(format!("ends at byte {len}, and {length} bytes were asked for from {start}"))),
            Answer::Whole { .. } => Err(failed("came whole when a range of it was asked for".into())),
        })
    };
    Ok(OpenedObject { len: Some(len), access: RangeAccess::Ranged(Arc::new(fetch)), first })
}

/// Makes a request until it succeeds, fails for good, or has failed [`ATTEMPTS`] times.
pub(super) fn retried<T>(mut request: impl FnMut() -> Result<T, Failure>) -> Result<T, PipelineError> {
    let (mut attempt, mut wait) = (1, FIRST_WAIT);
    loop {
        match request() {
            Err((error, true)) if attempt < ATTEMPTS => {
                warn!("{error}; attempt {attempt} of {ATTEMPTS}, the next in {} ms", wait.as_millis());
                std::thread::sleep(wait);
                (attempt, wait) = (attempt + 1, 2 * wait);
            }
            answer => return answer.map_err(|(error, _)| error),
        }
    }
}

/// Sends a request for something that is not read by ranges, and refuses any answer but a success.
pub(super) fn answered(name: &str, request: RequestBuilder) -> Result<Response, Failure> {
    let response = send(name, request)?;
    if response.status().is_success() { Ok(response) } else { Err(refusal(name, response)) }
}

fn send(name: &str, request: RequestBuilder) -> Result<Response, Failure> {
    request.send().map_err(|error| (PipelineError::Io(format!("Asking for {name}: {error:?}")), true))
}

/// What a server sends that is asked for a range.
enum Answer {
    /// Those bytes of the range that the object has, the object's length, and what tells this upload of it
    /// from another, if the server says.
    Range { bytes: Vec<u8>, len: u64, upload: Option<String> },
    /// The whole object, of `len` bytes if the server says so. None of it is read.
    Whole { len: Option<u64> },
}

/// Asks once for `length` bytes, at least one, from `start`.
fn ask(name: &str, request: &Request, start: u64, length: usize) -> Result<Answer, Failure> {
    let last = start + length as u64 - 1;
    let response = send(name, request()?.header(RANGE, format!("bytes={start}-{last}")).timeout(TIMEOUT))?;
    let range = header(&response, CONTENT_RANGE).unwrap_or_default();
    match response.status() {
        StatusCode::PARTIAL_CONTENT => {}
        StatusCode::OK => {
            let len = header(&response, CONTENT_LENGTH).and_then(|len| len.parse().ok());
            return Ok(Answer::Whole { len });
        }
        // An empty object has no first byte to send.
        StatusCode::RANGE_NOT_SATISFIABLE if range == "bytes */0" => {
            return Ok(Answer::Range { bytes: Vec::new(), len: 0, upload: None });
        }
        _ => return Err(refusal(name, response)),
    }
    let sent = parse_range(&range).filter(|&(first, end, len)| first == start && end == last.min(len - 1));
    let Some((_, end, len)) = sent else {
        let message = format!("{name}: its server answered a request for bytes {start}-{last} with the range '{range}'");
        return Err((PipelineError::Io(message), false));
    };
    // Cloud Storage numbers its uploads. The time comes before the entity tag, since the servers behind one
    // address may each make their own tags.
    let marks = [HeaderName::from_static("x-goog-generation"), LAST_MODIFIED, ETAG];
    let upload = marks.into_iter().find_map(|mark| header(&response, mark));

    // One byte more than the range shows a body that runs on, and bounds what is read of it.
    let expected = end + 1 - start;
    let mut bytes = Vec::with_capacity(expected as usize);
    let read = response.take(expected + 1).read_to_end(&mut bytes);
    read.map_err(|error| (PipelineError::Io(format!("Reading {name}: {error}")), true))?;
    let received = bytes.len() as u64;
    if received != expected {
        // A body cut short is a dropped connection; one that runs long is not.
        let message = format!("{name}: its server sent {received} bytes or more of the {expected} from {start}");
        return Err((PipelineError::Io(message), received < expected));
    }
    Ok(Answer::Range { bytes, len, upload })
}

fn header(response: &Response, name: HeaderName) -> Option<String> {
    Some(response.headers().get(name)?.to_str().ok()?.to_string())
}

/// The first and the last byte that a `Content-Range` names, and the object's length.
fn parse_range(range: &str) -> Option<(u64, u64, u64)> {
    let (bounds, len) = range.strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = bounds.split_once('-')?;
    let number = |text: &str| text.parse::<u64>().ok();
    let (first, last, len) = (number(first)?, number(last)?, number(len)?);
    (first <= last && last < len).then_some((first, last, len))
}

/// The failure that an answer without the object is, in the server's words where it has some.
fn refusal(name: &str, response: Response) -> Failure {
    let status = response.status();
    let passes = status.is_server_error() || [StatusCode::REQUEST_TIMEOUT, StatusCode::TOO_MANY_REQUESTS].contains(&status);
    let mut body = Vec::new();
    // The status is the failure, whether or not its explanation arrives.
    let _ = response.take(LONGEST_REFUSAL).read_to_end(&mut body);
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let text = String::from_utf8_lossy(&body);
    let said = json["error"]["message"].as_str().unwrap_or(text.trim());
    // A page is for a browser.
    let said = match said.is_empty() || said.starts_with(['<', '{']) {
        true => String::new(),
        false => format!(": {}", said.chars().take(500).collect::<String>()),
    };
    if status == StatusCode::NOT_FOUND {
        return (PipelineError::NotFound(format!("There is no {name}: HTTP {status}{said}")), false);
    }
    (PipelineError::Io(format!("{name} was refused: HTTP {status}{said}")), passes)
}

/// A whole object, asked for at the first read.
struct Stream {
    name: String,
    request: Request,
    response: Option<Response>,
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let response = match self.response.take() {
            Some(response) => response,
            None => retried(|| answered(&self.name, (self.request)()?)).map_err(io::Error::other)?,
        };
        self.response.insert(response).read(buf)
    }
}

#[cfg(test)]
mod tests {
    use crate::files::tests::serve_http_responses;
    use crate::files::{RangeAccess, open_object};
    use crate::pipeline_error::PipelineError;
    use std::path::Path;

    /// The first four of an object's eight bytes, as the request that opens it gets them.
    const FIRST_HALF: &str = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/8\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd";

    /// The last four of the eight bytes of the object at `url`, after a request for the first four.
    fn read_second_half(url: &str) -> Result<Vec<u8>, PipelineError> {
        let opened = open_object(Path::new(url), 4).expect("the first half");
        assert_eq!((opened.len, &opened.first[..]), (Some(8), &b"abcd"[..]));
        let RangeAccess::Ranged(fetch) = opened.access else {
            panic!("the server serves ranges");
        };
        fetch(4, 4)
    }

    #[test]
    fn only_the_range_that_was_asked_for_is_taken() {
        for (headers, body, valid) in [
            ("206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4", "efgh", true),
            ("206 Partial Content\r\nContent-Range: bytes 0-3/8\r\nContent-Length: 4", "abcd", false),
            ("206 Partial Content\r\nContent-Range: bytes 4-7/9\r\nContent-Length: 4", "efgh", false),
            ("206 Partial Content\r\nContent-Length: 4", "efgh", false),
            ("200 OK\r\nContent-Length: 8", "abcdefgh", false),
            ("206 Partial Content\r\nContent-Range: bytes 4-7/8", "efghEXTRA", false),
            ("206 Partial Content\r\nContent-Range: bytes 4-7/8", "efg", false),
        ] {
            let answer = format!("HTTP/1.1 {headers}\r\nConnection: close\r\n\r\n{body}");
            let (url, server) = serve_http_responses(vec![FIRST_HALF.to_string(), answer]);
            let outcome = read_second_half(&url);
            server.join().expect("HTTP server");
            assert_eq!(outcome.is_ok(), valid, "{headers}: {outcome:?}");
            assert!(outcome.is_err() || outcome.is_ok_and(|bytes| bytes == b"efgh"));
        }
    }

    #[test]
    fn a_failure_that_may_pass_is_tried_again() {
        let range = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4\r\nConnection: close\r\n\r\nefgh";
        for (failure, retried) in [
            ("503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", true),
            ("429 Too Many Requests\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", true),
            ("206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4\r\nConnection: close\r\n\r\nef", true),
            ("404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", false),
        ] {
            // A valid range follows, so a request that should not be made again would succeed.
            let answers = vec![FIRST_HALF.to_string(), format!("HTTP/1.1 {failure}"), range.to_string()];
            let (url, server) = serve_http_responses(answers);
            let outcome = read_second_half(&url);
            assert_eq!(outcome.is_ok(), retried, "{failure}: {outcome:?}");
            if let Ok(bytes) = outcome {
                assert_eq!(bytes, b"efgh");
                server.join().expect("HTTP server");
            }
        }
    }

    /// Two uploads of one length differ in nothing but their marks, so a range of the second must not be
    /// joined to a range of the first.
    #[test]
    fn an_object_uploaded_again_while_it_is_read_is_refused() {
        for (first, second, replaced) in [
            ("Last-Modified: Tue, 01 Dec 2026 10:00:00 GMT", "Last-Modified: Tue, 01 Dec 2026 10:05:00 GMT", true),
            ("X-Goog-Generation: 1\r\nETag: \"a\"", "X-Goog-Generation: 2\r\nETag: \"a\"", true),
            ("ETag: \"a\"", "ETag: \"b\"", true),
            ("ETag: \"a\"", "ETag: \"a\"", false),
            ("Server: plain", "Server: plain", false),
        ] {
            let range = |mark: &str, bytes: &str, body: &str| {
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {bytes}/8\r\nContent-Length: 4\r\n{mark}\r\nConnection: close\r\n\r\n{body}"
                )
            };
            let (url, server) = serve_http_responses(vec![range(first, "0-3", "abcd"), range(second, "4-7", "EFGH")]);
            let read = read_second_half(&url);
            server.join().expect("HTTP server");
            match read {
                Ok(bytes) => assert!(!replaced && bytes == b"EFGH", "{first} then {second}"),
                Err(error) => assert!(replaced && error.to_string().contains("uploaded again"), "{error}"),
            }
        }
    }
}
