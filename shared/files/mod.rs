//! Files as paths name them: on this machine, on a web server or in Google Cloud Storage.

mod cloud;
mod http;
mod variants;

pub use cloud::list_cloud_objects;
pub(crate) use http::stream;
pub(crate) use variants::{has_variant_extension, list_variant_paths};

use crate::pipeline_error::PipelineError;
use crate::range_fetch::SegmentFetch;
use rustls::crypto::ring;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Once;

/// Why a `.pgen` without a genome build is refused.
pub const PGEN_NEEDS_BUILD: &str =
    "PLINK 2 PGEN input requires an explicit genome build (--build 37 or --build 38)";

/// True for a PLINK 2 genotype table (`.pgen`), local or remote.
pub fn is_pgen_path(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "pgen")
}

/// Bytes that can be read from any place, such as those of a `.pgen`.
pub(crate) trait ByteRangeSource: Send + Sync {
    fn len(&self) -> u64;

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError>;
}

/// How a file or a remote object gives its bytes.
pub(crate) enum RangeAccess {
    Local(File),
    /// One request a range.
    Ranged(SegmentFetch),
    /// A web server that does not serve ranges: each call streams the whole object.
    Streamed(Box<dyn Fn() -> Box<dyn Read + Send> + Send + Sync>),
}

/// An object as [`open_object`] opens it.
pub(crate) struct OpenedObject {
    /// Its length, unless a server that streams it does not say.
    pub(crate) len: Option<u64>,
    pub(crate) access: RangeAccess,
    /// A remote object's first bytes: as many as were asked for, or all it holds.
    pub(crate) first: Vec<u8>,
}

/// Opens the file or remote object at `path`, with the first `first_len` bytes of a remote one, whose
/// answer gives the length too.
pub(crate) fn open_object(path: &Path, first_len: usize) -> Result<OpenedObject, PipelineError> {
    match path.to_str() {
        Some(uri) if is_gcs_path(path) => return cloud::open(uri, first_len),
        Some(url) if is_http_path(path) => return http::open(url, first_len),
        _ => {}
    }
    let failed = |what: &str, error| PipelineError::Io(format!("{what} {}: {error}", path.display()));
    let file = File::open(path).map_err(|error| failed("Opening", error))?;
    let metadata = file.metadata().map_err(|error| failed("Metadata for", error))?;
    Ok(OpenedObject {
        len: Some(metadata.len()),
        access: RangeAccess::Local(file),
        first: Vec::new(),
    })
}

fn starts_with(path: &Path, schemes: &[&str]) -> bool {
    path.to_str().is_some_and(|path| schemes.iter().any(|scheme| path.starts_with(scheme)))
}

pub(crate) fn is_gcs_path(path: &Path) -> bool {
    starts_with(path, &["gs://"])
}

fn is_http_path(path: &Path) -> bool {
    starts_with(path, &["http://", "https://"])
}

/// Whether `path` names an object of Cloud Storage or of a web server.
pub(crate) fn is_remote_path(path: &Path) -> bool {
    is_gcs_path(path) || is_http_path(path)
}

/// Chooses this process' cryptography for TLS, before the first client is built.
fn ensure_rustls_provider() {
    static CHOSEN: Once = Once::new();
    CHOSEN.call_once(|| {
        let _ = ring::default_provider().install_default();
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    /// A web server that gives each request the next of `responses`, then stops and hands over the requests.
    pub(crate) fn serve_http_responses(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind HTTP fixture");
        let url = format!("http://{}/cohort.bed", listener.local_addr().expect("address"));
        let answer = move |response: String| {
            let (mut socket, _) = listener.accept().expect("accept request");
            socket.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
            let mut reader = BufReader::new(&mut socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert!(reader.read_line(&mut request).expect("read request") > 0);
            }
            // Rejection of oversized bodies may close the client early.
            let _ = socket.write_all(response.as_bytes());
            request
        };
        (url, thread::spawn(move || responses.into_iter().map(answer).collect()))
    }
}
