//! Google Cloud Storage, which is asked for its objects over the web as any other server is.

use super::http::{self, Failure};
use super::{OpenedObject, ensure_rustls_provider};
use crate::pipeline_error::PipelineError;
use google_cloud_auth::credentials::{Builder, CacheableResource, Credentials};
use log::debug;
use reqwest::Url;
use reqwest::blocking::RequestBuilder;
use reqwest::header::HeaderMap;
use serde::Deserialize;
use std::env;
use std::io;
use std::sync::{Arc, LazyLock};
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};

/// Cloud Storage at an address, and who asks it.
struct Storage {
    address: String,
    asker: Asker,
}

enum Asker {
    /// The user, by default credentials, and the project that pays, which a Requester Pays bucket asks for.
    User { credentials: Credentials, project: Option<String> },
    /// Nobody in particular, who may read public objects, and why there are no credentials.
    Anyone { because: String },
}

static STORAGE: LazyLock<Storage> = LazyLock::new(|| Storage {
    address: "https://storage.googleapis.com".to_string(),
    asker: Asker::find(),
});

/// Opens the object at `uri`, with its first `first_len` bytes.
pub(super) fn open(uri: &str, first_len: usize) -> Result<OpenedObject, PipelineError> {
    STORAGE.open(uri, first_len)
}

/// The objects whose addresses start with `uri`, each by its own.
pub fn list_cloud_objects(uri: &str) -> Result<Vec<String>, PipelineError> {
    STORAGE.list(uri)
}

impl Storage {
    fn open(&'static self, uri: &str, first_len: usize) -> Result<OpenedObject, PipelineError> {
        let (bucket, object) = parts(uri)?;
        if object.is_empty() {
            return Err(PipelineError::Io(format!("'{uri}' names a bucket and no object in it")));
        }
        let path = ["download", "storage", "v1", "b", bucket, "o", object].map(str::to_string);
        let request = move || self.request(&path, &[("alt", "media")]);
        http::open_with(uri, Arc::new(request), first_len).map_err(|error| self.explained(error))
    }

    fn list(&self, uri: &str) -> Result<Vec<String>, PipelineError> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Page {
            #[serde(default)]
            items: Vec<Item>,
            next_page_token: Option<String>,
        }
        #[derive(Deserialize)]
        struct Item {
            name: String,
        }

        let (bucket, prefix) = parts(uri)?;
        let path = ["storage", "v1", "b", bucket, "o"];
        let (mut objects, mut token) = (Vec::new(), None::<String>);
        loop {
            let mut query = vec![("prefix", prefix), ("fields", "nextPageToken,items(name)")];
            query.extend(token.as_deref().map(|token| ("pageToken", token)));
            let page = http::retried(|| {
                let read = |error: &dyn std::fmt::Display| (PipelineError::Io(format!("Listing {uri}: {error}")), true);
                let request = self.request(&path, &query)?.timeout(http::TIMEOUT);
                let body = http::answered(uri, request)?.bytes().map_err(|error| read(&error))?;
                serde_json::from_slice::<Page>(&body).map_err(|error| read(&error))
            });
            let page = page.map_err(|error| self.explained(error))?;
            // A name that ends with a slash is a folder that somebody made.
            let names = page.items.into_iter().map(|item| item.name).filter(|name| !name.ends_with('/'));
            objects.extend(names.map(|name| format!("gs://{bucket}/{name}")));
            token = page.next_page_token;
            if token.is_none() {
                return Ok(objects);
            }
        }
    }

    fn request(&self, path: &[impl AsRef<str>], query: &[(&str, &str)]) -> Result<RequestBuilder, Failure> {
        let mut url = Url::parse(&self.address).expect("Cloud Storage has a web address");
        // Each part is escaped, slashes within an object's name too.
        url.path_segments_mut().expect("a web address has a path").pop_if_empty().extend(path);
        url.query_pairs_mut().extend_pairs(query);
        let Asker::User { credentials, project } = &self.asker else {
            return http::get(url);
        };
        if let Some(project) = project {
            url.query_pairs_mut().append_pair("userProject", project);
        }
        let headers = headers(credentials).map_err(|why| (PipelineError::Io(format!("Cloud Storage credentials: {why}")), true))?;
        Ok(http::get(url)?.headers(headers))
    }

    /// `error`, with what the user can do about it. A request without credentials says so: a bucket that is
    /// not public refuses it, which would otherwise look like a fault of the file.
    fn explained(&self, error: PipelineError) -> PipelineError {
        let hint = match (&error, &self.asker) {
            (PipelineError::NotFound(_), _) => return error,
            (_, Asker::Anyone { because }) => format!(
                ". It was asked for without credentials, which `gcloud auth application-default login` gives, because of this: {because}"
            ),
            (_, Asker::User { project: None, .. }) if error.to_string().to_lowercase().contains("requester pays") => {
                ". Set GOOGLE_PROJECT to the project that pays for reading it".to_string()
            }
            _ => return error,
        };
        error.reworded(|said| said + &hint)
    }
}

impl Asker {
    /// The user when there are credentials that give a token, which is asked for once here: off Google Cloud
    /// and without a key file, credentials fail only then, after the retries of a server that is not there.
    fn find() -> Self {
        let keys = ["GOOGLE_PROJECT", "GOOGLE_CLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT"];
        let project = keys.iter().filter_map(|key| env::var(key).ok()).find(|project| !project.trim().is_empty());
        let found = default_credentials(project.as_deref()).and_then(|credentials| headers(&credentials).map(|_| credentials));
        match found {
            Ok(credentials) => Self::User { credentials, project },
            Err(because) => {
                debug!("Asking Cloud Storage without credentials: {because}");
                Self::Anyone { because }
            }
        }
    }
}

/// Where credentials ask for their tokens, and renew them.
static RUNTIME: LazyLock<io::Result<Runtime>> =
    LazyLock::new(|| RuntimeBuilder::new_multi_thread().worker_threads(1).enable_all().build());

fn runtime() -> Result<&'static Runtime, String> {
    RUNTIME.as_ref().map_err(|error| format!("Failed to start a runtime: {error}"))
}

fn default_credentials(project: Option<&str>) -> Result<Credentials, String> {
    ensure_rustls_provider();
    let builder = match project {
        Some(project) => Builder::default().with_quota_project_id(project),
        None => Builder::default(),
    };
    // Building them starts the task that renews their token.
    let _entered = runtime()?.enter();
    builder.build().map_err(|error| error.to_string())
}

fn headers(credentials: &Credentials) -> Result<HeaderMap, String> {
    match runtime()?.block_on(credentials.headers(Default::default())) {
        Ok(CacheableResource::New { data, .. }) => Ok(data),
        Ok(CacheableResource::NotModified) => Err("they gave no headers".to_string()),
        Err(error) => Err(error.to_string()),
    }
}

/// The bucket that `uri` names, and what follows it: an object's name, or how some start.
fn parts(uri: &str) -> Result<(&str, &str), PipelineError> {
    let path = uri.strip_prefix("gs://").unwrap_or(uri);
    let (bucket, object) = path.split_once('/').unwrap_or((path, ""));
    if bucket.is_empty() {
        return Err(PipelineError::Io(format!("'{uri}' names no bucket")));
    }
    Ok((bucket, object))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::RangeAccess;
    use crate::files::tests::serve_http_responses;
    use google_cloud_auth::credentials::anonymous;

    fn storage(url: &str, asker: Asker) -> &'static Storage {
        let address = url.rsplit_once('/').expect("an address").0.to_string();
        Box::leak(Box::new(Storage { address, asker }))
    }

    fn anyone() -> Asker {
        Asker::Anyone { because: "no key file".to_string() }
    }

    fn json(body: &str) -> String {
        format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
    }

    #[test]
    fn an_object_is_asked_for_by_its_escaped_name_and_for_the_project_that_pays() {
        let range = |bytes: &str, body: &str| {
            format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {bytes}/8\r\nContent-Length: 4\r\nX-Goog-Generation: 7\r\nConnection: close\r\n\r\n{body}")
        };
        for (project, paid) in [(None, ""), (Some("example-project-1"), "&userProject=example-project-1")] {
            let (url, server) = serve_http_responses(vec![range("0-3", "abcd"), range("4-7", "efgh")]);
            let user = Asker::User { credentials: anonymous::Builder::new().build(), project: project.map(str::to_string) };
            let opened = storage(&url, user).open("gs://example-bucket/wgs/chr22/a sample.pgen", 4).expect("open");
            assert_eq!((opened.len, &opened.first[..]), (Some(8), &b"abcd"[..]));
            let RangeAccess::Ranged(fetch) = opened.access else {
                panic!("Cloud Storage serves ranges");
            };
            assert_eq!(fetch(4, 4).expect("a range"), b"efgh");
            let asked = format!("GET /download/storage/v1/b/example-bucket/o/wgs%2Fchr22%2Fa%20sample.pgen?alt=media{paid} HTTP/1.1");
            for (request, range) in server.join().expect("HTTP server").iter().zip(["bytes=0-3", "bytes=4-7"]) {
                assert!(request.starts_with(&asked), "{request}");
                assert!(request.to_ascii_lowercase().contains(&format!("range: {range}\r\n")), "{request}");
            }
        }
    }

    #[test]
    fn a_listing_goes_on_to_its_last_page() {
        let first = r#"{"nextPageToken": "a/b=", "items": [{"name": "wgs/"}, {"name": "wgs/chr1.bed"}]}"#;
        let (url, server) = serve_http_responses(vec![json(first), json(r#"{"items": [{"name": "wgs/chr2.bed"}]}"#), json("{}")]);
        let storage = storage(&url, anyone());
        assert_eq!(storage.list("gs://bucket/wgs/").expect("a listing"), ["gs://bucket/wgs/chr1.bed", "gs://bucket/wgs/chr2.bed"]);
        assert!(storage.list("gs://bucket").expect("a listing").is_empty());
        let asked = server.join().expect("HTTP server");
        let fields = "fields=nextPageToken%2Citems%28name%29";
        assert!(asked[0].starts_with(&format!("GET /storage/v1/b/bucket/o?prefix=wgs%2F&{fields} ")), "{}", asked[0]);
        assert!(asked[1].starts_with(&format!("GET /storage/v1/b/bucket/o?prefix=wgs%2F&{fields}&pageToken=a%2Fb%3D ")), "{}", asked[1]);
        assert!(asked[2].starts_with(&format!("GET /storage/v1/b/bucket/o?prefix=&{fields} ")), "{}", asked[2]);
    }

    #[test]
    fn a_refusal_says_what_the_user_can_do() {
        let answer = |status: &str, body: &str| {
            format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
        };
        let user = || Asker::User { credentials: anonymous::Builder::new().build(), project: None };
        let pays = r#"{"error": {"code": 400, "message": "Bucket is a requester pays bucket but no user project provided."}}"#;
        for (asker, status, body, said) in [
            (anyone(), "401 Unauthorized", "Anonymous caller does not have access", &["Anonymous caller does not", "no key file", "gcloud auth"][..]),
            (user(), "400 Bad Request", pays, &["requester pays bucket but no user", "GOOGLE_PROJECT"][..]),
            (user(), "403 Forbidden", "<html>no</html>", &["gs://bucket/a.bed was refused: HTTP 403 Forbidden"][..]),
        ] {
            let (url, server) = serve_http_responses(vec![answer(status, body)]);
            let error = storage(&url, asker).open("gs://bucket/a.bed", 4).err().expect("refused").to_string();
            server.join().expect("one request");
            assert!(said.iter().all(|said| error.contains(said)) && !error.contains("html"), "{error}");
        }
        let (url, server) = serve_http_responses(vec![answer("404 Not Found", "No such object: bucket/a.bed")]);
        let missing = storage(&url, anyone()).open("gs://bucket/a.bed", 4).err();
        server.join().expect("one request");
        assert!(matches!(&missing, Some(PipelineError::NotFound(said)) if !said.contains("credentials")), "{missing:?}");
        for uri in ["gs://", "gs:///a.bed", "gs://bucket", "gs://bucket/"] {
            assert!(storage(&url, anyone()).open(uri, 4).is_err(), "{uri}");
        }
    }

    /// The real server gives a public object's ranges and its listing. Skipped where it cannot be reached.
    #[test]
    fn a_public_object_is_read_and_listed() {
        let storage = storage("https://storage.googleapis.com/", anyone());
        let uri = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai";
        let opened = match storage.open(uri, 20) {
            Err(PipelineError::Io(said)) if said.starts_with("Asking for") => return eprintln!("Skipped: {said}"),
            opened => opened.expect("a public object"),
        };
        assert_eq!((opened.len, &opened.first[..]), (Some(160_928), &b"chr1\t248956422\t112\t1"[..]));
        let RangeAccess::Ranged(fetch) = opened.access else {
            panic!("Cloud Storage serves ranges");
        };
        assert_eq!(fetch(5, 9).expect("a range"), b"248956422");
        assert_eq!(storage.list(uri).expect("a listing"), [uri]);
    }

    /// Credentials are looked for in the environment, so that this runs in a process of its own, where no
    /// other thread reads it.
    #[test]
    fn default_credentials_are_built_outside_a_runtime() {
        const CHILD: &str = "GNOMON_ADC_TEST_CHILD";
        if env::var_os(CHILD).is_some() {
            assert!(tokio::runtime::Handle::try_current().is_err());
            default_credentials(Some("example-project-1")).expect("credentials");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let key = dir.path().join("key.json");
        let user = r#"{"type": "authorized_user", "client_id": "id", "client_secret": "secret", "refresh_token": "token", "token_uri": "https://oauth2.googleapis.com/token"}"#;
        std::fs::write(&key, user).expect("write");
        let output = std::process::Command::new(env::current_exe().expect("test executable"))
            .args(["--exact", "files::cloud::tests::default_credentials_are_built_outside_a_runtime", "--nocapture"])
            .env(CHILD, "1")
            .env("GOOGLE_APPLICATION_CREDENTIALS", &key)
            .output()
            .expect("run");
        let said = String::from_utf8_lossy(&output.stdout).into_owned() + &String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && said.contains("1 passed"), "{said}");
    }
}
