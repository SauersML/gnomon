use crate::adapt_plink2::GenomeBuild;
use crate::pipeline_error::PipelineError;
pub(crate) use crate::reader::bgzf::EOF_BLOCK as BGZF_EOF_BLOCK;
use crate::range_fetch::{
    BedReadPlan, PlannedReader, SegmentFetch, fetch_cache_block, fetch_whole_object,
};
use google_cloud_auth::credentials::{
    CacheableResource, Credentials, anonymous::Builder as AnonymousCredentials,
};
use google_cloud_storage::client::{Storage, StorageControl};
use google_cloud_storage::model_ext::ReadRange;
use log::{debug, warn};
use memmap2::Mmap;
use natord::compare;
use noodles_bgzf::io::Reader as BgzfReader;
use noodles_vcf::io::Reader as VcfReader;
use reqwest::StatusCode;
use reqwest::Url;
use reqwest::blocking::Client;
use reqwest::header::{CONTENT_LENGTH, CONTENT_RANGE, ETAG, HeaderMap, LAST_MODIFIED, RANGE};
use rustls::crypto::ring;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::runtime::Runtime;

/// The number of variants to process locally before updating the global atomic counter.
/// A power of 2 is often efficient
pub const PROGRESS_UPDATE_BATCH_SIZE: u64 = 1024;

const REMOTE_BLOCK_SIZE: usize = 8 * 1024 * 1024;

/// Block size used when a remote object is read as a sparse set of small
/// records rather than swept end to end -- notably a `.pgen`, where scoring
/// touches only the variant records a score file matched.
///
/// Block size is the unit actually fetched, so it sets how many bytes are
/// wasted around each wanted record. At the 8 MB default a scattered read
/// pattern touches nearly every block and ends up transferring the whole
/// object, which would give back exactly the advantage PGEN exists to provide.
/// 256 KB is small enough to keep that waste bounded while still amortising
/// per-request latency over a run of neighbouring records.
const REMOTE_SPARSE_BLOCK_SIZE: usize = 256 * 1024;
const REMOTE_MEDIUM_BLOCK_SIZE: usize = 2 * 1024 * 1024;
const REMOTE_READ_ATTEMPTS: usize = 4;
const REMOTE_READ_INITIAL_BACKOFF_MS: u64 = 250;
/// One stalled request must not hold a prefetch worker indefinitely.
const REMOTE_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Each blocking client drives its connections from one thread; several keep
/// TLS and HTTP work off a single core when many requests run at once.
const REMOTE_CLIENT_SHARDS: usize = 4;

/// Keep the byte budget fixed when fetch granularity grows or shrinks.
fn cache_capacity_for(block_size: usize) -> usize {
    let budget = REMOTE_BLOCK_SIZE * REMOTE_CACHE_CAPACITY;
    (budget / block_size.max(1)).clamp(1, 512)
}
const REMOTE_CACHE_CAPACITY: usize = 8;
const HTTP_USER_AGENT: &str = "gnomon-http-client/1.0";

fn requester_pays_media_url(
    bucket: &str,
    object: &str,
    billing_project: &str,
) -> Result<Url, String> {
    let mut url = Url::parse("https://storage.googleapis.com/download/storage/v1/b/")
        .map_err(|error| error.to_string())?;
    url.path_segments_mut()
        .map_err(|()| "Cloud Storage media URL cannot be a base".to_string())?
        .pop_if_empty()
        .push(bucket)
        .push("o")
        .push(object);
    url.query_pairs_mut()
        .append_pair("alt", "media")
        .append_pair("userProject", billing_project);
    Ok(url)
}

const UNKNOWN_TOTAL_BYTES: u64 = u64::MAX;

#[derive(Debug)]
pub struct ReadMetrics {
    bytes_read: AtomicU64,
    total_bytes: AtomicU64,
}

impl ReadMetrics {
    pub fn new(total_bytes: Option<u64>) -> Self {
        Self {
            bytes_read: AtomicU64::new(0),
            total_bytes: AtomicU64::new(total_bytes.unwrap_or(UNKNOWN_TOTAL_BYTES)),
        }
    }

    pub fn record(&self, bytes: usize) {
        if bytes > 0 {
            self.bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> (u64, Option<u64>) {
        let read = self.bytes_read.load(Ordering::Relaxed);
        let total = self.total_bytes.load(Ordering::Relaxed);
        let total_opt = if total == UNKNOWN_TOTAL_BYTES {
            None
        } else {
            Some(total)
        };
        (read, total_opt)
    }

    pub fn set_total(&self, total: Option<u64>) {
        let value = total.unwrap_or(UNKNOWN_TOTAL_BYTES);
        self.total_bytes.store(value, Ordering::Relaxed);
    }

    pub fn reset(&self) {
        self.bytes_read.store(0, Ordering::Relaxed);
    }
}

static RUNTIME_MANAGER: OnceLock<Arc<Runtime>> = OnceLock::new();
static RUSTLS_PROVIDER_INITIALIZED: OnceLock<()> = OnceLock::new();

pub fn ensure_rustls_provider() {
    let _ = RUSTLS_PROVIDER_INITIALIZED.get_or_init(|| {
        let _ = ring::default_provider().install_default();
    });
}

pub fn get_shared_runtime() -> Result<Arc<Runtime>, PipelineError> {
    if let Some(runtime) = RUNTIME_MANAGER.get() {
        return Ok(Arc::clone(runtime));
    }

    let runtime = Arc::new(
        Runtime::new()
            .map_err(|e| PipelineError::Io(format!("Failed to initialize Tokio runtime: {e}")))?,
    );

    match RUNTIME_MANAGER.set(Arc::clone(&runtime)) {
        Ok(()) => Ok(runtime),
        Err(_) => Ok(RUNTIME_MANAGER
            .get()
            .cloned()
            .expect("Tokio runtime should be initialized")),
    }
}

pub fn gcs_billing_project_from_env() -> Option<String> {
    for key in [
        "GOOGLE_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
        "CLOUDSDK_CORE_PROJECT",
    ] {
        if let Ok(v) = env::var(key)
            && !v.trim().is_empty()
        {
            return Some(v);
        }
    }
    None
}

pub fn load_adc_credentials() -> Result<Credentials, PipelineError> {
    ensure_rustls_provider();
    let mut builder = google_cloud_auth::credentials::Builder::default();
    if let Some(project) = gcs_billing_project_from_env() {
        builder = builder.with_quota_project_id(project);
    }

    let runtime = if tokio::runtime::Handle::try_current().is_err() {
        Some(get_shared_runtime()?)
    } else {
        None
    };
    let runtime_guard = runtime.as_ref().map(|rt| rt.enter());
    let credentials = builder
        .build()
        .map_err(|e| PipelineError::Io(format!("Failed to load ADC credentials: {e}")));
    drop(runtime_guard);
    credentials
}

/// A trait that abstracts sequential, line-oriented access to text data such as
/// `.bim` and `.fam` files, regardless of the underlying storage medium.
pub trait TextSource: Send {
    fn len(&self) -> Option<u64> {
        None
    }

    fn is_empty(&self) -> bool {
        self.len().is_none_or(|l| l == 0)
    }

    fn next_line(&mut self) -> Result<Option<&[u8]>, PipelineError>;
}

fn augment_pipeline_error(err: PipelineError, context: &str) -> PipelineError {
    match err {
        PipelineError::Io(msg) => PipelineError::Io(format!("{context}: {msg}")),
        PipelineError::Producer(msg) => PipelineError::Producer(format!("{context}: {msg}")),
        PipelineError::Compute(msg) => PipelineError::Compute(format!("{context}: {msg}")),
    }
}

/// A trait that abstracts byte-range access for `.bed` data, regardless of the
/// underlying storage mechanism.
pub trait ByteRangeSource: Send + Sync {
    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError>;

    /// Fills each of `dsts` from the offset beside it in `offsets`, as a `read_at` of each
    /// range in order does: on failure every range before the first that fails is filled,
    /// and that range's position and error are returned. A source that decodes its bytes
    /// decodes the ranges together.
    fn read_ranges(
        &self,
        offsets: &[u64],
        dsts: &mut [&mut [u8]],
    ) -> Result<(), (usize, PipelineError)> {
        for (position, (&offset, dst)) in offsets.iter().zip(dsts.iter_mut()).enumerate() {
            self.read_at(offset, dst)
                .map_err(|error| (position, error))?;
        }
        Ok(())
    }
}

/// A convenience wrapper that bundles the generic byte source with an optional
/// local memory map when the data lives on disk.
#[derive(Clone)]
pub struct BedSource {
    byte_source: Arc<dyn ByteRangeSource>,
    mmap: Option<Arc<Mmap>>,
    /// The open local file, for positional reads that bypass the mapping.
    file: Option<Arc<File>>,
    /// Whether [`Self::read_at`] is served from `mmap`, so that rows may be borrowed from it.
    mapped_reads: bool,
    /// Exact range requests against a remote `.bed`, from which read plans are built.
    fetch: Option<SegmentFetch>,
    /// Every byte of a remote `.bed` that was read whole when opened.
    whole: Option<Arc<Vec<u8>>>,
    /// The most bytes this source holds in memory to serve its reads: a read plan's window, or
    /// a remote `.bed` read whole. A mapping or plain reads hold none.
    read_buffer: usize,
    /// The stacks of the threads a read plan fetches its ranges on.
    read_stack: usize,
}

impl BedSource {
    fn new(byte_source: Arc<dyn ByteRangeSource>, mmap: Option<Arc<Mmap>>) -> Self {
        Self {
            byte_source,
            mapped_reads: mmap.is_some(),
            mmap,
            file: None,
            fetch: None,
            whole: None,
            read_buffer: 0,
            read_stack: 0,
        }
    }

    pub fn from_byte_source(byte_source: Arc<dyn ByteRangeSource>) -> Self {
        Self {
            byte_source,
            mmap: None,
            file: None,
            mapped_reads: false,
            fetch: None,
            whole: None,
            read_buffer: 0,
            read_stack: 0,
        }
    }

    /// Whether [`Self::with_read_plan`] restricts and prefetches rows.
    pub fn supports_read_plan(&self) -> bool {
        self.fetch.is_some()
    }

    /// This BED serving only `rows`, planned in the order they will be read,
    /// with the ranges ahead of the reader fetched concurrently. Reads outside
    /// those rows fail. A source without a range fetcher, such as a local
    /// mapping, already serves any row and is returned unchanged.
    pub fn with_read_plan(&self, rows: &[u64], row_bytes: u64) -> Result<Self, PipelineError> {
        let Some(fetch) = &self.fetch else {
            return Ok(self.clone());
        };
        let plan = BedReadPlan::new(rows, row_bytes, self.len())?;
        Ok(self.with_reader(PlannedReader::with_limits(
            plan,
            Arc::clone(fetch),
            crate::range_fetch::remote_limits(),
        )))
    }

    fn with_reader(&self, reader: PlannedReader) -> Self {
        let (read_buffer, read_stack) = (reader.held_bytes_bound(), reader.worker_stack_bytes());
        Self {
            byte_source: Arc::new(PlannedByteRangeSource {
                reader,
                len: self.len(),
            }),
            mmap: None,
            file: None,
            mapped_reads: false,
            fetch: self.fetch.clone(),
            whole: None,
            read_buffer,
            read_stack,
        }
    }

    /// The most bytes this source holds in memory to serve its reads.
    pub fn read_buffer_bytes(&self) -> usize {
        self.read_buffer
    }

    /// The stacks of the threads this source's read plan fetches on, 0 without one.
    pub fn read_stack_bytes(&self) -> usize {
        self.read_stack
    }

    pub fn byte_source(&self) -> Arc<dyn ByteRangeSource> {
        Arc::clone(&self.byte_source)
    }

    pub fn mmap(&self) -> Option<Arc<Mmap>> {
        self.mmap.as_ref().map(Arc::clone)
    }

    /// The mapping [`Self::read_at`] is served from, when it is, so a caller may borrow
    /// rows instead of copying them. `None` when rows come through positional reads, a
    /// remote fetch or PGEN decoding, even where a mapping of the file exists for
    /// other callers.
    pub fn mapped_rows(&self) -> Option<Arc<Mmap>> {
        if self.mapped_reads { self.mmap() } else { None }
    }

    /// `len` bytes from `offset`, borrowed without a read: from the local
    /// mapping, or from a remote `.bed` read whole when opened, so that both
    /// decode on the same path. [`Self::mmap`] stays local-only.
    pub fn mmap_slice(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let bytes: &[u8] = match (&self.mmap, &self.whole) {
            (Some(mmap), _) => mmap,
            (None, Some(whole)) => whole,
            (None, None) => return None,
        };
        let end = offset.checked_add(len)?;
        if end > bytes.len() {
            return None;
        }
        Some(&bytes[offset..end])
    }

    pub fn len(&self) -> u64 {
        self.byte_source.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        self.byte_source.read_at(offset, dst)
    }

    /// Fills `dst` from `offset` with positional reads of the local file, bypassing the
    /// mapping, or through [`Self::read_at`] for any other source.
    ///
    /// [`Self::read_at`] on a local `.bed` copies out of the mapping, which faults the
    /// rows in and charges them to the process's memory cgroup, exactly as slicing it
    /// does. Callers whose rows do not fit the headroom ([`positional_reads_fit_better`])
    /// read this way instead, and nothing stays mapped once `dst` is filled.
    pub fn read_at_positional(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        #[cfg(unix)]
        if let Some(file) = &self.file {
            use std::os::unix::fs::FileExt;
            let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
                PipelineError::Io("Offset overflow while reading .bed".to_string())
            })?;
            if end > self.len() {
                return Err(PipelineError::Io(
                    "Attempted to read past end of local .bed".to_string(),
                ));
            }
            return file
                .read_exact_at(dst, offset)
                .map_err(|e| PipelineError::Io(e.to_string()));
        }
        self.read_at(offset, dst)
    }

    /// Fills consecutive `row_len`-byte rows of `dst` from `offsets`, one row per offset,
    /// as [`Self::read_at_positional`] does: a local file with one positional read per run
    /// of adjacent rows, and any other source with one [`ByteRangeSource::read_ranges`] of
    /// every row, so a source that decodes its rows decodes them together.
    pub fn read_rows_positional(
        &self,
        offsets: &[u64],
        row_len: usize,
        dst: &mut [u8],
    ) -> Result<(), PipelineError> {
        #[cfg(unix)]
        if self.file.is_some() {
            let mut start = 0;
            while start < offsets.len() {
                let mut end = start + 1;
                while end < offsets.len() && offsets[end] == offsets[end - 1] + row_len as u64 {
                    end += 1;
                }
                self.read_at_positional(offsets[start], &mut dst[start * row_len..end * row_len])?;
                start = end;
            }
            return Ok(());
        }
        let mut rows: Vec<&mut [u8]> = dst.chunks_exact_mut(row_len).collect();
        self.byte_source
            .read_ranges(offsets, &mut rows)
            .map_err(|(_, error)| error)
    }
}

impl std::fmt::Debug for BedSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedSource")
            .field("len", &self.len())
            .field("has_mmap", &self.mmap.is_some())
            .finish()
    }
}

/// Why a `.pgen` without a genome build is refused.
pub const PGEN_NEEDS_BUILD: &str =
    "PLINK 2 PGEN input requires an explicit genome build (--build 37 or --build 38)";

/// Creates a `BedSource` for the provided `.bed` path. Local paths are
/// memory-mapped, while remote locations stream data directly from their
/// backing storage.
pub fn open_bed_source(
    path: &Path,
    genome_build: Option<GenomeBuild>,
) -> Result<BedSource, PipelineError> {
    if is_pgen_path(path) {
        let genome_build =
            genome_build.ok_or_else(|| PipelineError::Io(PGEN_NEEDS_BUILD.to_string()))?;
        return open_pgen_as_bed_source(path, genome_build, REMOTE_SPARSE_BLOCK_SIZE);
    }
    if is_gcs_path(path) {
        let uri = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        let (bucket, object) = parse_gcs_uri(uri)?;
        let remote = RemoteByteRangeSource::new(&bucket, &object)?;
        let fetcher = Arc::clone(&remote.fetcher);
        remote_bed_source(
            path,
            Arc::new(remote),
            Arc::new(move |start, length| fetcher.fetch(start, length)),
        )
    } else if is_http_path(path) {
        let url = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        let remote = HttpByteRangeSource::new(url)?;
        let fetcher = Arc::clone(&remote.fetcher);
        remote_bed_source(
            path,
            Arc::new(remote),
            Arc::new(move |start, length| fetcher.fetch(start, length)),
        )
    } else {
        let file = File::open(path)
            .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| PipelineError::Io(e.to_string()))? };
        validate_plink_bed_header(&mmap[..mmap.len().min(3)], path).map_err(PipelineError::Io)?;
        #[cfg(unix)]
        mmap.advise(memmap2::Advice::Sequential)
            .map_err(|e| PipelineError::Io(e.to_string()))?;
        let mmap = Arc::new(mmap);
        let byte_source = Arc::new(MmapByteRangeSource::new(Arc::clone(&mmap)));
        let mut source = BedSource::new(byte_source, Some(mmap));
        source.file = Some(Arc::new(file));
        Ok(source)
    }
}

/// A remote `.bed` no larger than one block, and within the prefetch window
/// this machine's memory allows, is read whole when opened: one request serves
/// its header and every row, as the block reader's first block did, no plan
/// can need fewer, and its payload is then borrowed like a local mapping. A
/// larger one keeps its range fetcher so that callers can plan exact row reads,
/// and its header is checked with one three-byte request rather than a block
/// of genotypes.
fn remote_bed_source(
    path: &Path,
    byte_source: Arc<dyn ByteRangeSource>,
    fetch: SegmentFetch,
) -> Result<BedSource, PipelineError> {
    let len = byte_source.len();
    let window = crate::range_fetch::remote_limits().window_bytes as u64;
    let whole = len <= (REMOTE_BLOCK_SIZE as u64).min(window);
    let header = match len {
        0..3 => Vec::new(),
        _ if whole => fetch(0, len as usize)?,
        _ => fetch(0, 3)?,
    };
    validate_plink_bed_header(&header, path).map_err(PipelineError::Io)?;
    if whole {
        let bytes = Arc::new(header);
        return Ok(BedSource {
            byte_source: Arc::new(MemoryByteRangeSource {
                bytes: Arc::clone(&bytes),
            }),
            mmap: None,
            file: None,
            mapped_reads: false,
            fetch: None,
            read_buffer: bytes.len(),
            read_stack: 0,
            whole: Some(bytes),
        });
    }
    Ok(BedSource {
        byte_source,
        mmap: None,
        file: None,
        mapped_reads: false,
        fetch: Some(fetch),
        whole: None,
        read_buffer: 0,
        read_stack: 0,
    })
}

fn planned_reader(
    fetch: SegmentFetch,
    len: u64,
    rows: &[u64],
    row_bytes: u64,
) -> Result<PlannedReader, PipelineError> {
    let reader = PlannedReader::with_limits(
        BedReadPlan::new(rows, row_bytes, len)?,
        fetch,
        crate::range_fetch::remote_limits(),
    );
    eprintln!(
        "> Remote BED read plan: {} required rows of {row_bytes} B in {} ranges; up to {} concurrent requests.",
        rows.len(),
        reader.ranges(),
        reader.workers()
    );
    Ok(reader)
}

fn range_clients(count: usize) -> Result<Vec<Client>, PipelineError> {
    (0..count)
        .map(|_| {
            Client::builder()
                .user_agent(HTTP_USER_AGENT)
                .timeout(REMOTE_REQUEST_TIMEOUT)
                .build()
                .map_err(|e| PipelineError::Io(format!("Failed to build HTTP client: {e}")))
        })
        .collect()
}

/// Opens a scoring input using local row indices. A remote BED is read
/// through a prefetching plan that covers only the required rows. PGEN uses
/// its compressed index.
pub fn open_bed_source_for_scoring(
    path: &Path,
    genome_build: Option<GenomeBuild>,
    required_rows: &[u64],
    bytes_per_variant: u64,
    total_variants: u64,
    _local_prefetch_bytes: usize,
) -> Result<BedSource, PipelineError> {
    if !is_gcs_path(path) && !is_http_path(path) {
        let source = open_bed_source(path, genome_build)?;
        #[cfg(unix)]
        if !is_pgen_path(path) {
            // Many wide rows from a large `.bed` take planned reads at any headroom, as
            // before; any other rows do once they pass half of the headroom.
            if bytes_per_variant >= 4096
                && required_rows.len() >= 4096
                && source.len() >= 1024 * 1024 * 1024
                && _local_prefetch_bytes >= 2 * BedReadPlan::MAX_RANGE
            {
                return open_planned_local_bed(
                    path,
                    source,
                    required_rows,
                    bytes_per_variant,
                    _local_prefetch_bytes,
                );
            }
            let needed = (required_rows.len() as u64).saturating_mul(bytes_per_variant);
            let (_, available) = crate::memory::memory_bytes();
            if positional_reads_fit_better(needed, available) {
                return open_planned_local_bed(
                    path,
                    source,
                    required_rows,
                    bytes_per_variant,
                    local_read_window(available),
                );
            }
        }
        return Ok(source);
    }
    if !is_pgen_path(path) {
        let source = open_bed_source(path, genome_build)?;
        // A small object was read whole when opened and already serves every row.
        let Some(fetch) = source.fetch.clone() else {
            eprintln!("> Remote BED read whole: {} B in one request.", source.len());
            return Ok(source);
        };
        let reader = planned_reader(fetch, source.len(), required_rows, bytes_per_variant)?;
        return Ok(source.with_reader(reader));
    }
    let genome_build =
        genome_build.ok_or_else(|| PipelineError::Io(PGEN_NEEDS_BUILD.to_string()))?;
    let matched_variants = required_rows.len();
    let block_size = remote_pgen_block_size(matched_variants, total_variants);
    eprintln!(
        "> Remote PGEN fetch block: {} KiB for {matched_variants}/{total_variants} matched variants.",
        block_size / 1024
    );
    open_pgen_as_bed_source(path, genome_build, block_size)
}

/// Whether the rows a run needs from a local `.bed` are better served by planned
/// positional reads than by the memory map, given the memory this process may still
/// use (`available_bytes`, from [`crate::memory::memory_bytes`]).
///
/// A mapping is only fast while the page cache can hold the rows being read alongside
/// the run. Past that, the kernel evicts mapped rows and faults them back one page at a
/// time, and unmapping the touched pages at exit costs about 40 ms per GB. Scoring
/// 845,000 rows (2.7 GB) of a 5.76 GB `.bed` under a 4 GiB Slurm limit took 22.7-44.1 s
/// through the mapping, with 17,000-57,000 major faults, and 11.7-18.0 s through planned
/// positional reads. Where the rows fit (676 MB of a 1.44 GB `.bed` under the same
/// limit), the mapping was faster: 1.26 s against 1.53 s. Positional reads take over
/// once the needed bytes pass half of the headroom.
pub fn positional_reads_fit_better(needed_bytes: u64, available_bytes: u64) -> bool {
    needed_bytes > available_bytes / 2
}

/// Prefetch window for planned local reads: a sixty-fourth of the headroom, at least
/// four maximal ranges and at most 256 MiB.
#[cfg(any(unix, test))]
fn local_read_window(available_bytes: u64) -> usize {
    usize::try_from(available_bytes / 64)
        .unwrap_or(usize::MAX)
        .clamp(4 * BedReadPlan::MAX_RANGE, 256 * 1024 * 1024)
}

/// A local read plan's worker stack. Its fetch is a positional read into a heap buffer, and on a
/// 140,000-variant .bed the workers touched 8-16 KiB of their stacks, a sixteenth of this. A test
/// below runs their deepest path, a read past a truncated file, on a stack of this size. Planned
/// local reads are Unix-only (positional reads through `FileExt`), and so is this.
#[cfg(unix)]
const LOCAL_WORKER_STACK_BYTES: usize = 256 << 10;

#[cfg(unix)]
fn open_planned_local_bed(
    path: &Path,
    mut source: BedSource,
    rows: &[u64],
    row_bytes: u64,
    window_bytes: usize,
) -> Result<BedSource, PipelineError> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path).map_err(|error| PipelineError::Io(error.to_string()))?;
    let plan = BedReadPlan::local(rows, row_bytes, source.len())?;
    let reader = PlannedReader::with_limits(
        plan,
        Arc::new(move |start, length| {
            let mut bytes = vec![0; length];
            file.read_exact_at(&mut bytes, start)
                .map_err(|error| PipelineError::Io(error.to_string()))?;
            Ok(bytes)
        }),
        crate::range_fetch::Limits {
            window_bytes,
            in_flight_bytes: 4 * 1024 * 1024,
            min_workers: 1,
            max_workers: 2,
            stack_bytes: LOCAL_WORKER_STACK_BYTES,
        },
    );
    eprintln!(
        "> Local BED read plan: {} ranges, {} I/O workers, {} MiB prefetch window.",
        reader.ranges(),
        reader.workers(),
        window_bytes / (1024 * 1024)
    );
    source.read_buffer = reader.held_bytes_bound();
    source.read_stack = reader.worker_stack_bytes();
    source.byte_source = Arc::new(PlannedLocalSource {
        len: source.len(),
        reader,
    });
    source.mapped_reads = false;
    Ok(source)
}

#[cfg(unix)]
struct PlannedLocalSource {
    len: u64,
    reader: PlannedReader,
}

#[cfg(unix)]
impl ByteRangeSource for PlannedLocalSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, mut dst: &mut [u8]) -> Result<(), PipelineError> {
        if offset
            .checked_add(dst.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(PipelineError::Io(
                "Local BED read exceeds file length".into(),
            ));
        }
        let mut offset = offset;
        while !dst.is_empty() {
            let (start, bytes) = self.reader.range_at(offset)?;
            let within = (offset - start) as usize;
            let count = dst.len().min(bytes.len() - within);
            dst[..count].copy_from_slice(&bytes[within..within + count]);
            dst = &mut dst[count..];
            offset += count as u64;
        }
        Ok(())
    }
}

fn remote_pgen_block_size(matched_variants: usize, total_variants: u64) -> usize {
    if total_variants == 0 {
        return REMOTE_SPARSE_BLOCK_SIZE;
    }
    let density = matched_variants as f64 / total_variants as f64;
    if density >= 0.01 {
        REMOTE_BLOCK_SIZE
    } else if density >= 0.002 {
        REMOTE_MEDIUM_BLOCK_SIZE
    } else {
        REMOTE_SPARSE_BLOCK_SIZE
    }
}

/// True for a PLINK 2 genotype table (`.pgen`), local or remote.
pub fn is_pgen_path(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "pgen")
}

/// Sibling `.pvar` / `.psam` for a `.pgen`, i.e. the rest of its fileset.
///
/// `Path::with_extension` is not used because a `gs://` URI is carried in a
/// `Path` here and its bucket/object segments can contain dots.
pub fn pgen_sidecar_paths(pgen: &Path) -> (PathBuf, PathBuf) {
    let raw = pgen.to_string_lossy();
    let stem = raw.strip_suffix(".pgen").unwrap_or(&raw);
    (
        PathBuf::from(format!("{stem}.pvar")),
        PathBuf::from(format!("{stem}.psam")),
    )
}

/// Opens a raw byte-range source for any supported location.
///
/// `remote_block_size` selects the fetch granularity for remote inputs. Local inputs
/// ignore it because they are memory-mapped.
fn open_byte_range_source(
    path: &Path,
    remote_block_size: Option<usize>,
) -> Result<Arc<dyn ByteRangeSource>, PipelineError> {
    if is_gcs_path(path) {
        let uri = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        let (bucket, object) = parse_gcs_uri(uri)?;
        Ok(Arc::new(match remote_block_size {
            Some(block_size) => {
                RemoteByteRangeSource::with_block_size(&bucket, &object, block_size)?
            }
            None => RemoteByteRangeSource::new(&bucket, &object)?,
        }))
    } else if is_http_path(path) {
        let url = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        Ok(Arc::new(match remote_block_size {
            Some(block_size) => HttpByteRangeSource::with_block_size(url, block_size)?,
            None => HttpByteRangeSource::new(url)?,
        }))
    } else {
        let file = File::open(path)
            .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| PipelineError::Io(e.to_string()))? };
        Ok(Arc::new(MmapByteRangeSource::new(Arc::new(mmap))))
    }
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

/// Opens the file or remote object at `path`, with the first `first_len` bytes of a remote one:
/// one request over HTTP, where the first range's answer gives the length too, and two to Cloud
/// Storage.
pub(crate) fn open_object(path: &Path, first_len: usize) -> Result<OpenedObject, PipelineError> {
    if is_http_path(path) {
        let url = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        return open_http_object(url, first_len);
    }
    if !is_gcs_path(path) {
        let file = File::open(path)
            .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
        let metadata = file
            .metadata()
            .map_err(|e| PipelineError::Io(format!("Metadata for {}: {e}", path.display())))?;
        return Ok(OpenedObject {
            len: Some(metadata.len()),
            access: RangeAccess::Local(file),
            first: Vec::new(),
        });
    }
    let uri = path
        .to_str()
        .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
    let (bucket, object) = parse_gcs_uri(uri)?;
    let remote = match RemoteByteRangeSource::new(&bucket, &object) {
        Ok(remote) => remote,
        Err(err) if !is_not_found_error(&err) && should_attempt_http_fallback(&err) => {
            let opened = open_http_object(&gcs_http_fallback_url(&bucket, &object)?, first_len)
                .map_err(|http_err| {
                    PipelineError::Io(format!("{http_err} (after Cloud Storage error: {err})"))
                })?;
            warn!(
                "Falling back to HTTPS access for gs://{bucket}/{object} after Cloud Storage error: {err}"
            );
            return Ok(opened);
        }
        Err(err) => return Err(err),
    };
    let fetcher = remote.fetcher;
    let len = fetcher.len;
    let first = match len.min(first_len as u64) as usize {
        0 => Vec::new(),
        length => fetcher.fetch(0, length)?,
    };
    Ok(OpenedObject {
        len: Some(len),
        access: RangeAccess::Ranged(Arc::new(move |start, length| fetcher.fetch(start, length))),
        first,
    })
}

fn open_http_object(url: &str, first_len: usize) -> Result<OpenedObject, PipelineError> {
    ensure_rustls_provider();
    let client = range_clients(1)?.remove(0);
    let opened = retry_http(url, 0, || first_http_range(&client, url, first_len))?;
    let (first, len, upload) = match opened {
        FirstRange::Served { first, len, upload } => (first, len, upload),
        FirstRange::Streams { len } => {
            // The transfer of the whole object may take longer than one range is given.
            let client = Client::builder()
                .user_agent(HTTP_USER_AGENT)
                .timeout(None::<Duration>)
                .build()
                .map_err(|e| PipelineError::Io(format!("Failed to build HTTP client: {e}")))?;
            let url = url.to_string();
            return Ok(OpenedObject {
                len,
                access: RangeAccess::Streamed(Box::new(move || {
                    Box::new(HttpStreamingReader::new(client.clone(), url.clone()))
                })),
                first: Vec::new(),
            });
        }
    };
    let fetcher = HttpSegmentFetcher {
        client,
        url: url.to_string(),
        len,
        upload: upload.map_or_else(OnceLock::new, OnceLock::from),
    };
    Ok(OpenedObject {
        len: Some(len),
        access: RangeAccess::Ranged(Arc::new(move |start, length| fetcher.fetch(start, length))),
        first,
    })
}

/// How a web server answered the request for an object's first bytes.
enum FirstRange {
    /// The bytes, the object's length and its [`upload_mark`].
    Served { first: Vec<u8>, len: u64, upload: Option<String> },
    /// It would send the whole object, of `len` bytes when it says so.
    Streams { len: Option<u64> },
}

/// Asks for the first `length` bytes of `url`, with whether a failure is worth retrying.
fn first_http_range(
    client: &Client,
    url: &str,
    length: usize,
) -> Result<FirstRange, (PipelineError, bool)> {
    let failed = |message: String, transient: bool| (PipelineError::Io(message), transient);
    let response = client
        .get(url)
        .header(RANGE, format!("bytes=0-{}", length.max(1) - 1))
        .send()
        .map_err(|e| failed(format!("Failed to read HTTP range from {url}: {e:?}"), true))?;
    let status = response.status();
    if status == StatusCode::OK {
        return Ok(FirstRange::Streams {
            len: HttpByteRangeSource::parse_content_length(response.headers().get(CONTENT_LENGTH)),
        });
    }
    if status != StatusCode::PARTIAL_CONTENT {
        return Err(failed(
            format!("HTTP range request for {url} returned unexpected status {status}"),
            is_transient_status(status),
        ));
    }
    let range = HttpByteRangeSource::parse_byte_content_range(response.headers().get(CONTENT_RANGE));
    let Some((0, end, len)) = range.filter(|&(_, end, len)| end + 1 == len.min(length.max(1) as u64)) else {
        return Err(failed(
            format!(
                "HTTP range response for {url} has inconsistent Content-Range: {:?}",
                response.headers().get(CONTENT_RANGE)
            ),
            false,
        ));
    };
    let upload = upload_mark(response.headers());
    let mut first = Vec::new();
    response
        .take(end + 2)
        .read_to_end(&mut first)
        .map_err(|e| failed(format!("Failed to read HTTP body from {url}: {e}"), true))?;
    let expected = end + 1;
    if first.len() as u64 != expected {
        return Err(failed(
            format!(
                "HTTP range read from {url} has incorrect length: expected {expected} bytes, received {}",
                first.len()
            ),
            (first.len() as u64) < expected,
        ));
    }
    Ok(FirstRange::Served { first, len, upload })
}

/// Whether a server's refusal may pass: a 5xx, 408 or 429.
fn is_transient_status(status: StatusCode) -> bool {
    status.is_server_error()
        || status == StatusCode::REQUEST_TIMEOUT
        || status == StatusCode::TOO_MANY_REQUESTS
}

/// Makes a request until it succeeds, fails for good, or has failed
/// [`REMOTE_READ_ATTEMPTS`] times, waiting twice as long after each failure.
fn retry_http<T>(
    url: &str,
    start: u64,
    mut request: impl FnMut() -> Result<T, (PipelineError, bool)>,
) -> Result<T, PipelineError> {
    let mut attempt = 1;
    loop {
        match request() {
            Ok(answer) => return Ok(answer),
            Err((error, true)) if attempt < REMOTE_READ_ATTEMPTS => {
                let delay_ms = REMOTE_READ_INITIAL_BACKOFF_MS << (attempt - 1);
                warn!(
                    "HTTP range read attempt {attempt}/{REMOTE_READ_ATTEMPTS} failed at offset {start} for {url}: {error}; retrying in {delay_ms} ms"
                );
                std::thread::sleep(Duration::from_millis(delay_ms));
                attempt += 1;
            }
            Err((error, _)) => return Err(error),
        }
    }
}

/// Presents a PLINK 2 fileset as a `BedSource`.
///
/// The `.pgen` is never localized: only the byte ranges of the variant records
/// actually requested are fetched, which is the entire reason for reading PGEN
/// rather than the equivalent `.bed` (a PGEN variant record is roughly an order
/// of magnitude smaller than the fixed-stride `.bed` record it decodes to).
fn open_pgen_as_bed_source(
    pgen_path: &Path,
    genome_build: GenomeBuild,
    remote_block_size: usize,
) -> Result<BedSource, PipelineError> {
    let (pvar_path, psam_path) = pgen_sidecar_paths(pgen_path);
    // Sparse: scoring reads only the variant records a score file matched.
    let pgen = open_byte_range_source(pgen_path, Some(remote_block_size))?;
    let mut psam = open_text_source(&psam_path)?;
    let pvar_for_factory = pvar_path.clone();
    let pvar: crate::adapt_plink2::PvarFactory =
        Arc::new(move || open_text_source(&pvar_for_factory));

    // Only a local `.pvar` is read from its mapped file; a remote one streams.
    let virtual_plink = crate::adapt_plink2::open_virtual_plink19_with_local_pvar(
        pgen,
        pvar,
        local_path(&pvar_path),
        &mut *psam,
        genome_build,
    )?;
    Ok(BedSource::new(virtual_plink.bed_source(), None))
}

/// `path` when it names a file on this machine rather than a `gs://` or HTTP object.
fn local_path(path: &Path) -> Option<&Path> {
    (!is_gcs_path(path) && !is_http_path(path)).then_some(path)
}

pub fn validate_plink_bed_header(header: &[u8], path: &Path) -> Result<(), String> {
    if header.len() < 3 {
        return Err(format!(
            "BED file '{}' is smaller than the 3-byte PLINK header.",
            path.display()
        ));
    }
    if header[0] != 0x6c || header[1] != 0x1b {
        return Err(format!(
            "BED file '{}' has invalid PLINK magic bytes [{:#04x}, {:#04x}].",
            path.display(),
            header[0],
            header[1]
        ));
    }
    match header[2] {
        0x01 => Ok(()),
        0x00 => Err(format!(
            "BED file '{}' is individual-major; gnomon requires SNP-major PLINK .bed files.",
            path.display()
        )),
        mode => Err(format!(
            "BED file '{}' has invalid PLINK mode byte {mode:#04x}; expected SNP-major mode 0x01.",
            path.display()
        )),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VariantCompression {
    Plain,
    Bgzf,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VariantFormat {
    Bcf,
    Vcf,
}

struct PreparedVariantReader {
    reader: Box<dyn Read + Send>,
    len: u64,
    skip_header: bool,
    compression: VariantCompression,
    format: VariantFormat,
}

/// Provides sequential access to one or more variant streams. The data is
/// transparently decompressed when the underlying files are BGZF-compressed.
pub struct VariantSource {
    readers: VecDeque<PreparedVariantReader>,
    current: Option<Box<dyn Read + Send>>,
    total_len: Option<u64>,
    compression: VariantCompression,
    format: VariantFormat,
    metrics: Arc<ReadMetrics>,
}

impl VariantSource {
    fn from_readers(mut readers: Vec<PreparedVariantReader>) -> Result<Self, PipelineError> {
        if readers.is_empty() {
            return Err(PipelineError::Io(
                "No variant files were discovered for the requested input".to_string(),
            ));
        }

        let compression = readers
            .first()
            .map(|reader| reader.compression)
            .ok_or_else(|| PipelineError::Io("Missing variant reader compression".to_string()))?;

        let format = readers
            .first()
            .map(|reader| reader.format)
            .ok_or_else(|| PipelineError::Io("Missing variant format".to_string()))?;

        if readers
            .iter()
            .any(|reader| reader.compression != compression || reader.format != format)
        {
            return Err(PipelineError::Io(
                "Mixed variant compression modes detected; expected all BGZF or all plain"
                    .to_string(),
            ));
        }

        let total_len = readers.iter().try_fold(0u64, |acc, r| {
            acc.checked_add(r.len).ok_or_else(|| {
                PipelineError::Io("Combined variant length exceeds u64::MAX".to_string())
            })
        })?;

        let metrics = Arc::new(ReadMetrics::new(Some(total_len)));

        let mut queue = VecDeque::with_capacity(readers.len());
        for (idx, mut reader) in readers.drain(..).enumerate() {
            reader.skip_header = idx > 0;
            queue.push_back(reader);
        }

        Ok(Self {
            readers: queue,
            current: None,
            total_len: Some(total_len),
            compression,
            format,
            metrics,
        })
    }

    fn read_internal(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        loop {
            if !self.ensure_current_reader()? {
                return Ok(0);
            }

            if let Some(reader) = self.current.as_mut() {
                match reader.read(buf) {
                    Ok(0) => {
                        self.current = None;
                        continue;
                    }
                    Ok(bytes) => {
                        self.metrics.record(bytes);
                        return Ok(bytes);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
    }

    fn ensure_current_reader(&mut self) -> io::Result<bool> {
        while self.current.is_none() {
            let prepared = match self.readers.pop_front() {
                Some(reader) => reader,
                None => return Ok(false),
            };

            let mut reader = prepared.reader;
            if prepared.skip_header {
                skip_variant_header(reader.as_mut(), prepared.compression, prepared.format)?;
                self.total_len = None;
                self.metrics.set_total(None);
            }

            self.current = Some(reader);
        }

        Ok(true)
    }

    /// Returns the combined compressed length of the underlying variant objects
    /// when known.
    pub fn len(&self) -> Option<u64> {
        self.total_len
    }

    pub fn is_empty(&self) -> bool {
        self.total_len.is_none_or(|l| l == 0)
    }

    pub fn metrics(&self) -> Arc<ReadMetrics> {
        Arc::clone(&self.metrics)
    }

    pub fn compression(&self) -> VariantCompression {
        self.compression
    }

    pub fn format(&self) -> VariantFormat {
        self.format
    }
}

impl Read for VariantSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_internal(buf)
    }
}

fn skip_variant_header(
    reader: &mut dyn Read,
    compression: VariantCompression,
    format: VariantFormat,
) -> io::Result<u64> {
    match format {
        VariantFormat::Bcf => skip_bcf_header(reader, compression),
        VariantFormat::Vcf => skip_vcf_header(reader, compression),
    }
}

fn skip_bcf_header(reader: &mut dyn Read, compression: VariantCompression) -> io::Result<u64> {
    use noodles_bcf::io::Reader as BcfReader;
    use noodles_bgzf::io::Reader as BgzfReader;

    struct CountingReader<'a> {
        inner: &'a mut dyn Read,
        count: u64,
    }

    impl<'a> CountingReader<'a> {
        fn new(inner: &'a mut dyn Read) -> Self {
            Self { inner, count: 0 }
        }

        fn into_inner(self) -> (&'a mut dyn Read, u64) {
            (self.inner, self.count)
        }
    }

    impl Read for CountingReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.count += n as u64;
            Ok(n)
        }
    }

    let counting_reader = CountingReader::new(reader);

    let consumed = match compression {
        VariantCompression::Plain => {
            let mut bcf_reader = BcfReader::from(counting_reader);
            bcf_reader.read_header()?;
            let counting_reader = bcf_reader.into_inner();
            let (_, consumed) = counting_reader.into_inner();
            consumed
        }
        VariantCompression::Bgzf => {
            let bgzf_reader = BgzfReader::new(counting_reader);
            let mut bcf_reader = BcfReader::from(bgzf_reader);
            bcf_reader.read_header()?;
            let bgzf_reader = bcf_reader.into_inner();
            let counting_reader = bgzf_reader.into_inner();
            let (_, consumed) = counting_reader.into_inner();
            consumed
        }
    };

    Ok(consumed)
}

fn skip_vcf_header(reader: &mut dyn Read, compression: VariantCompression) -> io::Result<u64> {
    struct CountingReader<'a> {
        inner: &'a mut dyn Read,
        count: u64,
    }

    impl<'a> CountingReader<'a> {
        fn new(inner: &'a mut dyn Read) -> Self {
            Self { inner, count: 0 }
        }

        fn into_inner(self) -> (&'a mut dyn Read, u64) {
            (self.inner, self.count)
        }
    }

    impl Read for CountingReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.count += n as u64;
            Ok(n)
        }
    }

    let counting_reader = CountingReader::new(reader);

    let consumed = match compression {
        VariantCompression::Plain => {
            let buf_reader = BufReader::new(counting_reader);
            let mut vcf_reader = VcfReader::new(buf_reader);
            vcf_reader.read_header()?;
            let buf_reader = vcf_reader.into_inner();
            let counting_reader = buf_reader.into_inner();
            let (_, consumed) = counting_reader.into_inner();
            consumed
        }
        VariantCompression::Bgzf => {
            let buf_reader = BufReader::new(counting_reader);
            let bgzf_reader = BgzfReader::new(buf_reader);
            let mut vcf_reader = VcfReader::new(bgzf_reader);
            vcf_reader.read_header()?;
            let bgzf_reader = vcf_reader.into_inner();
            let buf_reader = bgzf_reader.into_inner();
            let counting_reader = buf_reader.into_inner();
            let (_, consumed) = counting_reader.into_inner();
            consumed
        }
    };

    Ok(consumed)
}

pub fn open_text_source(path: &Path) -> Result<Box<dyn TextSource>, PipelineError> {
    if is_gcs_path(path) {
        let uri = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        let (bucket, object) = parse_gcs_uri(uri)?;
        remote_text_source(format!("gs://{bucket}/{object}"), || {
            let remote = RemoteByteRangeSource::new(&bucket, &object)?;
            let fetcher = Arc::clone(&remote.fetcher);
            let fetch: SegmentFetch = Arc::new(move |start, length| fetcher.fetch(start, length));
            Ok((Arc::new(remote), fetch))
        })
    } else if is_http_path(path) {
        let url = path
            .to_str()
            .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
        remote_text_source(url.to_string(), || {
            let remote = HttpByteRangeSource::new(url)?;
            let fetcher = Arc::clone(&remote.fetcher);
            let fetch: SegmentFetch = Arc::new(move |start, length| fetcher.fetch(start, length));
            Ok((Arc::new(remote), fetch))
        })
    } else {
        let file = File::open(path)
            .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
        Ok(Box::new(LocalTextSource::new(path, file)?))
    }
}

/// Remote text objects within [`remote_text_budget`] are read whole, in
/// concurrent parts, and kept until [`forget_remote_text`]. One command reads
/// the same `.bim` several times (counting, keying, matching), and every reread
/// would otherwise repeat a length probe and a serial sweep of blocks. Larger
/// objects, such as a sequencing `.pvar`, stream block by block.
const REMOTE_TEXT_WHOLE_LIMIT: u64 = 256 * 1024 * 1024;

/// The largest remote text object read whole: an eighth of the memory available
/// when first asked, and never above [`REMOTE_TEXT_WHOLE_LIMIT`], which also
/// bounds the concurrent parts of one download. A machine whose memory limit
/// cannot be established streams every object.
fn remote_text_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let (_, available) = crate::memory::memory_bytes();
        (available / 8).min(REMOTE_TEXT_WHOLE_LIMIT)
    })
}

/// Remote text objects already read whole in this run, by location.
static REMOTE_TEXT_OBJECTS: OnceLock<Mutex<HashMap<String, Arc<Vec<u8>>>>> = OnceLock::new();

/// Forgets the remote text objects read so far. Every command starts with this: a process may
/// run several, and a `.fam` uploaded again in between can list its people in another order.
pub fn forget_remote_text() {
    if let Some(objects) = REMOTE_TEXT_OBJECTS.get() {
        objects.lock().unwrap().clear();
    }
}

fn remote_text_source<F>(location: String, open: F) -> Result<Box<dyn TextSource>, PipelineError>
where
    F: FnOnce() -> Result<(Arc<dyn ByteRangeSource>, SegmentFetch), PipelineError>,
{
    let objects = REMOTE_TEXT_OBJECTS.get_or_init(Default::default);
    let cached = objects.lock().unwrap().get(&location).cloned();
    let source: Arc<dyn ByteRangeSource> = match cached {
        Some(bytes) => Arc::new(WholeTextObject {
            location: location.clone(),
            len: bytes.len() as u64,
            fetch: None,
            bytes: OnceLock::from(bytes),
        }),
        None => {
            let (source, fetch) = open()?;
            if source.len() > remote_text_budget() {
                source
            } else {
                Arc::new(WholeTextObject {
                    location: location.clone(),
                    len: source.len(),
                    fetch: Some(fetch),
                    bytes: OnceLock::new(),
                })
            }
        }
    };
    Ok(Box::new(StreamingTextSource::new(location, source)))
}

/// A remote text object downloaded whole on its first read, which later opens
/// of the same location then share.
struct WholeTextObject {
    location: String,
    len: u64,
    fetch: Option<SegmentFetch>,
    bytes: OnceLock<Arc<Vec<u8>>>,
}

impl ByteRangeSource for WholeTextObject {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        let bytes = match (self.bytes.get(), &self.fetch) {
            (Some(bytes), _) => bytes,
            (None, Some(fetch)) => {
                let bytes = Arc::new(fetch_whole_object(self.len, fetch)?);
                let mut objects = REMOTE_TEXT_OBJECTS.get_or_init(Default::default).lock().unwrap();
                // Kept objects stay within twice the per-object budget in total,
                // so a long-lived process that reads many filesets stays bounded.
                let kept: u64 = objects.values().map(|kept| kept.len() as u64).sum();
                if kept + self.len <= 2 * remote_text_budget() {
                    objects.insert(self.location.clone(), Arc::clone(&bytes));
                }
                drop(objects);
                self.bytes.get_or_init(|| bytes)
            }
            (None, None) => {
                return Err(PipelineError::Io(format!(
                    "Remote text object {} has neither bytes nor a fetcher",
                    self.location
                )));
            }
        };
        let range = usize::try_from(offset)
            .ok()
            .and_then(|start| Some(start..start.checked_add(dst.len())?))
            .filter(|range| range.end <= bytes.len())
            .ok_or_else(|| {
                PipelineError::Io(format!(
                    "Attempted to read past end of {} (offset {offset}, len {})",
                    self.location,
                    dst.len()
                ))
            })?;
        dst.copy_from_slice(&bytes[range]);
        Ok(())
    }
}

/// Opens a variant- or sample-metadata stream that may be backed by either
/// PLINK 1.9 (`.bim` / `.fam`) or PLINK 2 (`.pvar` / `.psam`) files.
///
/// PLINK 2 inputs are transformed on the fly into their PLINK 1.9 equivalents,
/// so callers consume one row format regardless of which fileset flavour the
/// user supplied.
pub fn open_plink_text_source(path: &Path) -> Result<Box<dyn TextSource>, PipelineError> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("pvar") => crate::adapt_plink2::open_virtual_bim(path),
        Some("psam") => crate::adapt_plink2::open_virtual_fam(path),
        _ => open_text_source(path),
    }
}

pub fn list_variant_paths(path: &Path) -> Result<Vec<PathBuf>, PipelineError> {
    if is_gcs_path(path) {
        let (bucket, objects) = resolve_remote_variant_objects(path)?;
        let mut parts = Vec::with_capacity(objects.len());
        for object in objects {
            parts.push(PathBuf::from(format!("gs://{bucket}/{object}")));
        }
        return Ok(parts);
    }

    if is_http_path(path) {
        return Ok(vec![path.to_path_buf()]);
    }

    if path.is_dir() {
        let mut entries = gather_local_variant_files(path)?;
        entries.sort_by(|a, b| compare_paths(a, b));
        Ok(entries)
    } else if has_variant_extension(path) {
        Ok(vec![path.to_path_buf()])
    } else {
        Err(PipelineError::Io(format!(
            "Path {} is not a recognized variant file or directory",
            path.display()
        )))
    }
}

pub fn open_variant_source(path: &Path) -> Result<VariantSource, PipelineError> {
    if is_gcs_path(path) {
        return open_remote_variant_source(path);
    }

    if is_http_path(path) {
        return open_http_variant_source(path);
    }

    let entries = list_variant_paths(path)?;
    let readers = entries
        .into_iter()
        .map(|p| open_local_variant_reader(&p))
        .collect::<Result<Vec<_>, _>>()?;
    VariantSource::from_readers(readers)
}

pub(crate) fn is_gcs_path(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.starts_with("gs://"))
        .unwrap_or(false)
}

fn is_http_path(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.starts_with("http://") || s.starts_with("https://"))
        .unwrap_or(false)
}

pub(crate) fn has_variant_extension(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.ends_with(".bcf")
        || lower.ends_with(".vcf")
        || lower.ends_with(".vcf.gz")
        || lower.ends_with(".vcf.bgz")
}

fn infer_variant_format_from_path(path: &str) -> VariantFormat {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".bcf") {
        VariantFormat::Bcf
    } else {
        VariantFormat::Vcf
    }
}

fn compare_paths(a: &Path, b: &Path) -> std::cmp::Ordering {
    let a_str = a
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| a.to_string_lossy().into_owned());
    let b_str = b
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| b.to_string_lossy().into_owned());
    compare_variant_names(&a_str, &b_str)
}

/// Natural order of variant file names, except that the members of one
/// chromosome split at its pseudoautosomal boundaries follow the chromosome:
/// PAR1, then the non-PAR body, then PAR2. Alphabetically `chrX_non_par` sorts
/// before `chrX_par1`, and streaming the files in that order fails the
/// position-sorted check 21 minutes into a whole-genome fit. Names are
/// compared by their chromosome (the name up to its chromosome token), then
/// by that placement, then in full, so files of one chromosome that carry no
/// PAR token keep their natural order.
fn compare_variant_names(a: &str, b: &str) -> std::cmp::Ordering {
    let (a_key, a_rank) = par_rank(a);
    let (b_key, b_rank) = par_rank(b);
    compare(&a_key, &b_key)
        .then(a_rank.cmp(&b_rank))
        .then_with(|| compare(a, b))
}

/// The name up to and including its chromosome token (`chr1`, `22`, `chrX`,
/// `Y`, `MT`; the whole name when it has none), and where a PAR token places
/// the file on the chromosome: 0 for `par1`, 2 for `par2`, 1 for `non_par`,
/// `nonpar` and files without a token. Tokens sit between `_`, `-` or `.`
/// separators and match in any case, so `chrX_PAR1.bcf`, `chrx-non-par.vcf.gz`
/// and `hgdp1kgp_chrX_par2.shapeit5_common.bcf` all count.
fn par_rank(name: &str) -> (String, u8) {
    let lower = name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| c == '_' || c == '-' || c == '.')
        .filter(|token| !token.is_empty())
        .collect();
    let is_chromosome = |token: &str| {
        let body = token.strip_prefix("chr").unwrap_or(token);
        matches!(body, "x" | "y" | "xy" | "m" | "mt")
            || (!body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut rank = 1;
    let mut key: Option<String> = None;
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "par1" => rank = 0,
            "par2" => rank = 2,
            "nonpar" => rank = 1,
            "non" if tokens.get(i + 1) == Some(&"par") => i += 1,
            token => {
                if key.is_none() && is_chromosome(token) {
                    key = Some(tokens[..=i].join("_"));
                }
            }
        }
        i += 1;
    }
    (key.unwrap_or_else(|| tokens.join("_")), rank)
}

fn gather_local_variant_files(dir: &Path) -> Result<Vec<PathBuf>, PipelineError> {
    let read_dir = fs::read_dir(dir)
        .map_err(|e| PipelineError::Io(format!("Unable to list {}: {e}", dir.display())))?;

    let mut files = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| {
            PipelineError::Io(format!(
                "Unable to read directory entry in {}: {e}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        if path.is_file() && has_variant_extension(&path) {
            files.push(path);
        }
    }

    if files.is_empty() {
        return Err(PipelineError::Io(format!(
            "No variant files found in directory {}: a directory is read as VCF/BCF parts \
             (.vcf, .vcf.gz, .vcf.bgz, .bcf); pass a PLINK or PGEN fileset by its file path",
            dir.display()
        )));
    }

    Ok(files)
}

/// Refuses a BGZF file that was cut off between two blocks, or inside the header of one, which a
/// decoder may take for the end. What is left of it inflates without an error, so the records past
/// the cut would only seem absent. A cut further inside a block, and a file that goes on as plain
/// gzip, are left to the decoder. Leaves `file` at no particular place.
pub(crate) fn refuse_cut_bgzf(file: &mut File, path: &Path) -> io::Result<()> {
    let len = file.metadata()?.len();
    let mut tail = [0u8; BGZF_EOF_BLOCK.len()];
    if len >= tail.len() as u64 {
        file.seek(SeekFrom::Start(len - tail.len() as u64))?;
        file.read_exact(&mut tail)?;
    }
    if tail == BGZF_EOF_BLOCK {
        return Ok(());
    }
    let mut header = [0u8; 18];
    let mut offset = 0;
    while len - offset >= header.len() as u64 {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut header)?;
        if header[..4] != BGZF_EOF_BLOCK[..4] || header[10..16] != BGZF_EOF_BLOCK[10..16] {
            return Ok(());
        }
        offset += u64::from(u16::from_le_bytes([header[16], header[17]])) + 1;
        if offset > len {
            return Ok(());
        }
    }
    if offset == 0 {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::UnexpectedEof,
        format!("'{}' is truncated: the empty block that ends every BGZF file is missing", path.display()),
    ))
}

fn open_local_variant_reader(path: &Path) -> Result<PreparedVariantReader, PipelineError> {
    let mut file = File::open(path)
        .map_err(|e| PipelineError::Io(format!("Opening {}: {e}", path.display())))?;
    let metadata = file
        .metadata()
        .map_err(|e| PipelineError::Io(format!("Metadata for {}: {e}", path.display())))?;
    let len = metadata.len();

    let mut magic = [0u8; 2];
    let bytes_read = file
        .read(&mut magic)
        .map_err(|e| PipelineError::Io(format!("Reading {}: {e}", path.display())))?;

    let compression = if bytes_read == 2 && is_gzip_magic(&magic) {
        refuse_cut_bgzf(&mut file, path).map_err(|e| PipelineError::Io(e.to_string()))?;
        VariantCompression::Bgzf
    } else {
        VariantCompression::Plain
    };
    file.seek(SeekFrom::Start(0))
        .map_err(|e| PipelineError::Io(format!("Seeking {}: {e}", path.display())))?;

    let reader: Box<dyn Read + Send> = Box::new(BufReader::new(file));

    let format = infer_variant_format_from_path(&path.to_string_lossy());

    Ok(PreparedVariantReader {
        reader,
        len,
        skip_header: false,
        compression,
        format,
    })
}

fn is_gzip_magic(magic: &[u8; 2]) -> bool {
    magic[0] == 0x1F && magic[1] == 0x8B
}

fn parse_gcs_uri(uri: &str) -> Result<(String, String), PipelineError> {
    let without_scheme = uri.trim_start_matches("gs://");
    let mut parts = without_scheme.splitn(2, '/');
    let bucket = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| PipelineError::Io(format!("Malformed GCS URI '{uri}': missing bucket")))?;
    let object = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| PipelineError::Io(format!("Malformed GCS URI '{uri}': missing object")))?;
    Ok((bucket.to_string(), object.to_string()))
}

fn normalize_gcs_prefix(object: &str) -> String {
    if object.is_empty() {
        String::new()
    } else if object.ends_with('/') {
        object.to_string()
    } else {
        format!("{object}/")
    }
}

pub(crate) fn is_not_found_error(err: &PipelineError) -> bool {
    match err {
        PipelineError::Io(msg) => {
            let lower = msg.to_lowercase();
            lower.contains("not found") || lower.contains("no such object") || lower.contains("404")
        }
        _ => false,
    }
}

fn should_attempt_http_fallback(err: &PipelineError) -> bool {
    match err {
        PipelineError::Io(msg) => {
            let lower = msg.to_lowercase();
            lower.contains("the service is currently unavailable")
                || lower.contains("tcp connect error")
                || lower.contains("dns error")
                || lower.contains("cannot create the authentication headers")
                || lower.contains("failed to create cloud storage client")
                || lower.contains("failed to load adc credentials")
        }
        _ => false,
    }
}

fn gcs_http_fallback_url(bucket: &str, object: &str) -> Result<String, PipelineError> {
    let mut url = Url::parse("https://storage.googleapis.com/")
        .map_err(|e| PipelineError::Io(format!("Failed to construct GCS HTTP base URL: {e}")))?;
    url.set_path(&format!("{bucket}/{object}"));
    Ok(url.to_string())
}

fn create_remote_byte_source(
    bucket: &str,
    object: &str,
) -> Result<Arc<dyn ByteRangeSource>, PipelineError> {
    match RemoteByteRangeSource::new(bucket, object) {
        Ok(remote) => Ok(Arc::new(remote)),
        Err(err) => {
            if is_not_found_error(&err) {
                return Err(err);
            }
            if !should_attempt_http_fallback(&err) {
                return Err(err);
            }

            let url = gcs_http_fallback_url(bucket, object)?;
            match HttpByteRangeSource::new(&url) {
                Ok(http_source) => {
                    warn!(
                        "Falling back to HTTPS access for gs://{bucket}/{object} after Cloud Storage error: {err}"
                    );
                    Ok(Arc::new(http_source))
                }
                Err(http_err) => {
                    let combined = format!("{http_err} (after Cloud Storage error: {err})");
                    match http_err {
                        PipelineError::Io(_) => Err(PipelineError::Io(combined)),
                        PipelineError::Producer(_) => Err(PipelineError::Producer(combined)),
                        PipelineError::Compute(_) => Err(PipelineError::Compute(combined)),
                    }
                }
            }
        }
    }
}

fn convert_list_error(
    bucket: &str,
    prefix: &str,
    user_project: Option<String>,
    err: google_cloud_storage::Error,
) -> PipelineError {
    let location = if prefix.is_empty() {
        format!("gs://{bucket}")
    } else {
        format!("gs://{bucket}/{prefix}")
    };
    let msg = err.to_string();
    if user_project.is_none() && msg.to_lowercase().contains("requester pays") {
        PipelineError::Io(format!(
            "Requester Pays bucket requires a billing project. Set GOOGLE_PROJECT (or run `gcloud config set project ...`). Original error while listing {location}: {msg}"
        ))
    } else {
        PipelineError::Io(format!(
            "Failed to list variant objects under {location}: {msg}"
        ))
    }
}

fn has_remote_variant_extension(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".bcf")
        || lower.ends_with(".vcf")
        || lower.ends_with(".vcf.gz")
        || lower.ends_with(".vcf.bgz")
}

fn fetch_variant_object_names(
    runtime: &Arc<Runtime>,
    control: &StorageControl,
    bucket_path: &str,
    prefix: &str,
) -> Result<Vec<String>, google_cloud_storage::Error> {
    let mut page_token: Option<String> = None;
    let mut names = Vec::new();
    loop {
        let mut request = control
            .list_objects()
            .set_parent(bucket_path.to_string())
            .set_prefix(prefix.to_string());
        if let Some(token) = page_token.take() {
            request = request.set_page_token(token);
        }
        let response = runtime.block_on(request.send())?;
        names.extend(
            response
                .objects
                .into_iter()
                .filter(|o| !o.name.ends_with('/'))
                .filter(|o| has_remote_variant_extension(&o.name))
                .map(|o| o.name),
        );
        if response.next_page_token.is_empty() {
            break;
        }
        page_token = Some(response.next_page_token);
    }
    Ok(names)
}

fn list_remote_variant_objects(bucket: &str, prefix: &str) -> Result<Vec<String>, PipelineError> {
    let runtime = get_shared_runtime()?;
    let anonymous = default_gcs_credentials_unusable();
    let (_, control, _) = shared_gcs_clients(&runtime, anonymous)?;
    let bucket_path = format!("projects/_/buckets/{bucket}");
    let user_project = gcs_billing_project_from_env();

    let attempt = |control: &StorageControl| {
        fetch_variant_object_names(&runtime, control, &bucket_path, prefix)
    };

    match attempt(&control) {
        Ok(names) => Ok(names),
        Err(err) if !anonymous && RemoteByteRangeSource::is_authentication_error(&err) => {
            note_default_gcs_credentials_unusable();
            let (_, fallback_control, _) = shared_gcs_clients(&runtime, true)?;
            attempt(&fallback_control).map_err(|retry_err| {
                convert_list_error(bucket, prefix, user_project.clone(), retry_err)
            })
        }
        Err(err) => Err(convert_list_error(bucket, prefix, user_project, err)),
    }
}

fn resolve_remote_variant_objects(path: &Path) -> Result<(String, Vec<String>), PipelineError> {
    let uri = path
        .to_str()
        .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
    let normalized = if uri.ends_with("/*") {
        &uri[..uri.len() - 1]
    } else {
        uri
    };
    let (bucket, object) = parse_gcs_uri(normalized)?;
    let lower = object.to_lowercase();
    let treat_as_directory =
        normalized.ends_with('/') || object.is_empty() || !has_remote_variant_extension(&lower);

    let mut objects: Vec<String>;

    if !treat_as_directory {
        match create_remote_byte_source(&bucket, &object) {
            Ok(_) => {
                objects = vec![object.clone()];
            }
            Err(err) => {
                if is_not_found_error(&err) {
                    let prefix = normalize_gcs_prefix(&object);
                    objects = list_remote_variant_objects(&bucket, &prefix)?;
                    if objects.is_empty() {
                        return Err(no_remote_variant_objects_error(&bucket, &prefix));
                    }
                } else {
                    return Err(err);
                }
            }
        }
    } else {
        let prefix = normalize_gcs_prefix(&object);
        objects = list_remote_variant_objects(&bucket, &prefix)?;
        if objects.is_empty() {
            return Err(no_remote_variant_objects_error(&bucket, &prefix));
        }
    }

    objects.sort_by(|a, b| compare_variant_names(a, b));
    Ok((bucket, objects))
}

fn no_remote_variant_objects_error(bucket: &str, prefix: &str) -> PipelineError {
    let location = if prefix.is_empty() {
        format!("gs://{bucket}")
    } else {
        format!("gs://{bucket}/{prefix}")
    };
    PipelineError::Io(format!("No variant objects found under {location}"))
}

fn open_remote_variant_source(path: &Path) -> Result<VariantSource, PipelineError> {
    let (bucket, objects) = resolve_remote_variant_objects(path)?;
    let mut readers = Vec::with_capacity(objects.len());
    for object in objects {
        let path_display = format!("gs://{bucket}/{object}");
        let (runtime, storage, len, user_project) =
            create_remote_streaming_context(&bucket, &object)?;
        let reader = GcsStreamingReader::new(
            Arc::clone(&runtime),
            storage,
            format!("projects/_/buckets/{bucket}"),
            object.clone(),
            user_project,
        );
        readers.push(prepare_sequential_variant_reader(
            path_display,
            Box::new(reader),
            len,
        )?);
    }
    VariantSource::from_readers(readers)
}

fn open_http_variant_source(path: &Path) -> Result<VariantSource, PipelineError> {
    ensure_rustls_provider();
    let url = path
        .to_str()
        .ok_or_else(|| PipelineError::Io("Invalid UTF-8 in path".to_string()))?;
    let client = Client::builder()
        .user_agent(HTTP_USER_AGENT)
        .build()
        .map_err(|e| PipelineError::Io(format!("Failed to build HTTP client: {e}")))?;
    let len = fetch_http_length(&client, url)?;
    let reader = HttpStreamingReader::new(client, url.to_string());
    let reader = prepare_sequential_variant_reader(url.to_string(), Box::new(reader), len)?;
    VariantSource::from_readers(vec![reader])
}

fn create_remote_streaming_context(
    bucket: &str,
    object: &str,
) -> Result<(Arc<Runtime>, Storage, u64, Option<String>), PipelineError> {
    let runtime = get_shared_runtime()?;
    let anonymous = default_gcs_credentials_unusable();
    let (mut storage, control, _) = shared_gcs_clients(&runtime, anonymous)?;
    let bucket_path = format!("projects/_/buckets/{bucket}");
    let user_project = gcs_billing_project_from_env();
    let metadata = match RemoteByteRangeSource::fetch_object_metadata(
        &runtime,
        &control,
        &bucket_path,
        object,
    ) {
        Ok(metadata) => metadata,
        Err(err) if !anonymous && RemoteByteRangeSource::is_authentication_error(&err) => {
            let err_msg = err.to_string();
            debug!(
                "Retrying metadata fetch for gs://{bucket}/{object} with anonymous credentials after authentication failure: {err_msg}"
            );
            note_default_gcs_credentials_unusable();
            let (fallback_storage, fallback_control, _) = shared_gcs_clients(&runtime, true)
            .map_err(|client_err| {
                PipelineError::Io(format!(
                    "Failed to initialize Cloud Storage clients with anonymous credentials after authentication failure: {client_err} (initial error: {err_msg})"
                ))
            })?;
            storage = fallback_storage;
            RemoteByteRangeSource::fetch_object_metadata(
                &runtime,
                &fallback_control,
                &bucket_path,
                object,
            )
            .map_err(|retry_err| {
                PipelineError::Io(format!(
                    "Failed to fetch metadata for gs://{bucket}/{object} with anonymous credentials: {retry_err} (initial error: {err_msg})"
                ))
            })?
        }
        Err(err) => {
            return Err(PipelineError::Io(format!(
                "Failed to fetch metadata for gs://{bucket}/{object}: {err}"
            )));
        }
    };
    if metadata.size < 0 {
        return Err(PipelineError::Io(format!(
            "Remote object gs://{bucket}/{object} reported negative size"
        )));
    }
    Ok((runtime, storage, metadata.size as u64, user_project))
}

fn fetch_http_length(client: &Client, url: &str) -> Result<u64, PipelineError> {
    match client.head(url).send() {
        Ok(response) if response.status().is_success() => {
            if let Some(len) =
                HttpByteRangeSource::parse_content_length(response.headers().get(CONTENT_LENGTH))
            {
                return Ok(len);
            }
        }
        Ok(_) | Err(_) => {}
    }

    let response = client
        .get(url)
        .header(RANGE, "bytes=0-0")
        .send()
        .map_err(|e| PipelineError::Io(format!("Failed to request HTTP range for {url}: {e:?}")))?;

    if response.status() == StatusCode::PARTIAL_CONTENT
        && let Some(total) =
            HttpByteRangeSource::parse_content_range(response.headers().get(CONTENT_RANGE))
    {
        return Ok(total);
    }

    if response.status() == StatusCode::OK
        && let Some(len) =
            HttpByteRangeSource::parse_content_length(response.headers().get(CONTENT_LENGTH))
    {
        return Ok(len);
    }

    let status = response.status();
    Err(PipelineError::Io(format!(
        "Failed to determine content length for {url}: HTTP {status}"
    )))
}

struct MmapByteRangeSource {
    mmap: Arc<Mmap>,
}

impl MmapByteRangeSource {
    fn new(mmap: Arc<Mmap>) -> Self {
        Self { mmap }
    }
}

impl ByteRangeSource for MmapByteRangeSource {
    fn len(&self) -> u64 {
        self.mmap.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        let offset = offset as usize;
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| PipelineError::Io("Offset overflow while reading mmap".to_string()))?;
        if end > self.mmap.len() {
            return Err(PipelineError::Io(
                "Attempted to read past end of local .bed mapping".to_string(),
            ));
        }
        dst.copy_from_slice(&self.mmap[offset..end]);
        Ok(())
    }
}

/// A remote object small enough to have been read whole, served from memory.
struct MemoryByteRangeSource {
    bytes: Arc<Vec<u8>>,
}

impl ByteRangeSource for MemoryByteRangeSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        let range = usize::try_from(offset)
            .ok()
            .and_then(|start| Some(start..start.checked_add(dst.len())?))
            .filter(|range| range.end <= self.bytes.len())
            .ok_or_else(|| {
                PipelineError::Io(format!(
                    "Attempted to read past end of remote BED (offset {offset}, len {})",
                    dst.len()
                ))
            })?;
        dst.copy_from_slice(&self.bytes[range]);
        Ok(())
    }
}

/// Serves the rows of a read plan, and only those, from prefetched ranges.
struct PlannedByteRangeSource {
    reader: PlannedReader,
    len: u64,
}

impl ByteRangeSource for PlannedByteRangeSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        if offset
            .checked_add(dst.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(PipelineError::Io(format!(
                "Attempted to read past end of remote BED (offset {offset}, len {})",
                dst.len()
            )));
        }
        self.reader.read_at(offset, dst)
    }
}

/// Largest read a local text source issues at once. Lines are handed out as
/// slices of the read buffer, so a `.bim` of millions of lines costs one read
/// per megabyte and no copy per line.
const LOCAL_TEXT_READ_BYTES: usize = 1 << 20;

struct LocalTextSource {
    file: File,
    buffer: Vec<u8>,
    /// Where the next line starts in `buffer`.
    start: usize,
    /// End of the bytes read so far.
    end: usize,
    eof: bool,
    len: u64,
    path_display: String,
}

impl LocalTextSource {
    fn new(path: &Path, file: File) -> Result<Self, PipelineError> {
        let len = file
            .metadata()
            .map_err(|e| PipelineError::Io(format!("Metadata for {}: {e}", path.display())))?
            .len();
        let capacity = usize::try_from(len).map_or(LOCAL_TEXT_READ_BYTES, |len| {
            len.clamp(1, LOCAL_TEXT_READ_BYTES)
        });
        Ok(Self::with_capacity(path, file, len, capacity))
    }

    /// A source whose first read asks for `capacity` bytes. The buffer grows when
    /// one line is longer than that.
    fn with_capacity(path: &Path, file: File, len: u64, capacity: usize) -> Self {
        Self {
            file,
            buffer: vec![0; capacity.max(1)],
            start: 0,
            end: 0,
            eof: false,
            len,
            path_display: path.display().to_string(),
        }
    }
}

/// A line without the one carriage return a CRLF file leaves before its newline.
fn without_carriage_return(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

impl TextSource for LocalTextSource {
    fn len(&self) -> Option<u64> {
        Some(self.len)
    }

    fn next_line(&mut self) -> Result<Option<&[u8]>, PipelineError> {
        let mut scanned = self.start;
        loop {
            if let Some(offset) = memchr::memchr(b'\n', &self.buffer[scanned..self.end]) {
                let newline = scanned + offset;
                let start = std::mem::replace(&mut self.start, newline + 1);
                return Ok(Some(without_carriage_return(&self.buffer[start..newline])));
            }
            if self.eof {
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
            match self.file.read(&mut self.buffer[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(read) => self.end += read,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(PipelineError::Io(format!(
                        "Error reading {}: {e}",
                        self.path_display
                    )));
                }
            }
        }
    }
}

struct StreamingTextSource {
    path_display: String,
    source: Arc<dyn ByteRangeSource>,
    offset: u64,
    len: u64,
    buffer: Vec<u8>,
    cursor: usize,
    valid: usize,
    carry: Vec<u8>,
    carry_active: bool,
}

impl StreamingTextSource {
    fn new(path_display: String, source: Arc<dyn ByteRangeSource>) -> Self {
        let len = source.len();
        Self {
            path_display,
            source,
            offset: 0,
            len,
            buffer: Vec::with_capacity(REMOTE_BLOCK_SIZE),
            cursor: 0,
            valid: 0,
            carry: Vec::new(),
            carry_active: false,
        }
    }

    fn fill_buffer(&mut self) -> Result<bool, PipelineError> {
        if self.offset >= self.len {
            return Ok(false);
        }

        let remaining = self.len - self.offset;
        let to_read = remaining.min(REMOTE_BLOCK_SIZE as u64) as usize;
        if self.buffer.len() < to_read {
            self.buffer.resize(to_read, 0);
        }

        self.source
            .read_at(self.offset, &mut self.buffer[..to_read])
            .map_err(|e| augment_pipeline_error(e, &self.path_display))?;
        self.offset += to_read as u64;
        self.cursor = 0;
        self.valid = to_read;
        Ok(true)
    }
}

impl TextSource for StreamingTextSource {
    fn len(&self) -> Option<u64> {
        Some(self.len)
    }

    fn next_line(&mut self) -> Result<Option<&[u8]>, PipelineError> {
        if self.carry_active {
            self.carry.clear();
            self.carry_active = false;
        }

        loop {
            if self.cursor >= self.valid && !self.fill_buffer()? {
                if self.carry.is_empty() {
                    return Ok(None);
                }
                if self.carry.last() == Some(&b'\r') {
                    self.carry.pop();
                }
                self.carry_active = true;
                return Ok(Some(&self.carry));
            }

            if let Some(rel_pos) = self.buffer[self.cursor..self.valid]
                .iter()
                .position(|&b| b == b'\n')
            {
                let line_end = self.cursor + rel_pos;
                if self.carry.is_empty() {
                    let mut slice = &self.buffer[self.cursor..line_end];
                    if slice.last() == Some(&b'\r') {
                        slice = &slice[..slice.len() - 1];
                    }
                    self.cursor = line_end + 1;
                    return Ok(Some(slice));
                } else {
                    self.carry
                        .extend_from_slice(&self.buffer[self.cursor..line_end]);
                    if self.carry.last() == Some(&b'\r') {
                        self.carry.pop();
                    }
                    self.cursor = line_end + 1;
                    self.carry_active = true;
                    return Ok(Some(&self.carry));
                }
            } else {
                self.carry
                    .extend_from_slice(&self.buffer[self.cursor..self.valid]);
                self.cursor = self.valid;
            }
        }
    }
}

struct GcsStreamingReader {
    runtime: Arc<Runtime>,
    storage: Storage,
    bucket_path: String,
    object: String,
    user_project: Option<String>,
    response: Option<google_cloud_storage::read_object::ReadObjectResponse>,
    buffer: Vec<u8>,
    cursor: usize,
    done: bool,
}

impl GcsStreamingReader {
    fn new(
        runtime: Arc<Runtime>,
        storage: Storage,
        bucket_path: String,
        object: String,
        user_project: Option<String>,
    ) -> Self {
        Self {
            runtime,
            storage,
            bucket_path,
            object,
            user_project,
            response: None,
            buffer: Vec::new(),
            cursor: 0,
            done: false,
        }
    }

    fn start_response(&mut self) -> io::Result<()> {
        if self.response.is_some() {
            return Ok(());
        }
        let bucket_path = self.bucket_path.clone();
        let object = self.object.clone();
        let storage = self.storage.clone();
        let user_project = self.user_project.clone();
        let response = self.runtime.block_on(async move {
            storage
                .read_object(bucket_path.clone(), object.clone())
                .send()
                .await
                .map_err(|e| {
                    let msg = e.to_string();
                    if user_project.is_none() && msg.to_lowercase().contains("requester pays") {
                        io::Error::new(
                            io::ErrorKind::Other,
                            format!(
                                "Requester Pays bucket requires a billing project. Set GOOGLE_PROJECT (or run `gcloud config set project ...`) and re-run. Original error: {msg}"
                            ),
                        )
                    } else {
                        io::Error::new(
                            io::ErrorKind::Other,
                            format!(
                                "Failed to start read for gs://{}/{}: {msg}",
                                bucket_path, object
                            ),
                        )
                    }
                })
        })?;
        self.response = Some(response);
        Ok(())
    }

    fn fill_buffer(&mut self) -> io::Result<bool> {
        if self.done {
            return Ok(false);
        }
        self.start_response()?;
        let response = self.response.as_mut().unwrap();
        loop {
            let chunk = self
                .runtime
                .block_on(async { response.next().await })
                .transpose()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::Other,
                        format!(
                            "Error streaming data from gs://{}/{}: {e}",
                            self.bucket_path, self.object
                        ),
                    )
                })?;
            match chunk {
                Some(bytes) => {
                    if bytes.is_empty() {
                        continue;
                    }
                    self.buffer = bytes.to_vec();
                    self.cursor = 0;
                    return Ok(true);
                }
                None => {
                    self.done = true;
                    return Ok(false);
                }
            }
        }
    }
}

impl Read for GcsStreamingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut total = 0usize;
        while total < buf.len() {
            if self.cursor >= self.buffer.len() {
                if !self.fill_buffer()? {
                    break;
                }
            }
            let available = self.buffer.len() - self.cursor;
            let to_copy = available.min(buf.len() - total);
            buf[total..total + to_copy]
                .copy_from_slice(&self.buffer[self.cursor..self.cursor + to_copy]);
            self.cursor += to_copy;
            total += to_copy;
        }
        Ok(total)
    }
}

/// Everything one range request needs, shared with prefetch workers.
struct GcsSegmentFetcher {
    runtime: Arc<Runtime>,
    storage: Storage,
    credentials: Credentials,
    http_clients: Vec<Client>,
    bucket: String,
    bucket_path: String,
    object: String,
    user_project: Option<String>,
    len: u64,
    /// The upload that was opened, so that a later one is never read in its place.
    generation: i64,
}

struct RemoteByteRangeSource {
    fetcher: Arc<GcsSegmentFetcher>,
    cache: Mutex<RemoteCache>,
    /// Fetch granularity. See `REMOTE_SPARSE_BLOCK_SIZE`.
    block_size: usize,
}

/// Cloud Storage clients shared by every remote object this process opens: one set
/// built with default credentials, one with anonymous credentials, and whether
/// default credentials have already failed to authenticate.
///
/// Off Google Cloud, without a key file, default credentials fall back to the
/// metadata server and fail only after its retries. A directory of public objects
/// used to pay that for every object it opened, and build new clients each time;
/// now the failure is paid once, and later opens use the anonymous clients.
struct GcsClients {
    default: Option<(Storage, StorageControl, Credentials)>,
    anonymous: Option<(Storage, StorageControl, Credentials)>,
    default_unusable: bool,
}

static GCS_CLIENTS: OnceLock<Mutex<GcsClients>> = OnceLock::new();

fn gcs_clients() -> &'static Mutex<GcsClients> {
    GCS_CLIENTS.get_or_init(|| {
        Mutex::new(GcsClients {
            default: None,
            anonymous: None,
            default_unusable: false,
        })
    })
}

/// The shared clients for default or anonymous credentials, built on first use.
fn shared_gcs_clients(
    runtime: &Arc<Runtime>,
    anonymous: bool,
) -> Result<(Storage, StorageControl, Credentials), PipelineError> {
    let mut clients = gcs_clients().lock().unwrap();
    let slot = if anonymous {
        &mut clients.anonymous
    } else {
        &mut clients.default
    };
    if let Some(built) = slot {
        return Ok(built.clone());
    }
    let credentials = anonymous.then(|| AnonymousCredentials::new().build());
    let built = RemoteByteRangeSource::create_clients(runtime, credentials)?;
    *slot = Some(built.clone());
    Ok(built)
}

/// Whether default credentials have already failed to build authentication headers.
fn default_gcs_credentials_unusable() -> bool {
    gcs_clients().lock().unwrap().default_unusable
}

fn note_default_gcs_credentials_unusable() {
    gcs_clients().lock().unwrap().default_unusable = true;
}

impl RemoteByteRangeSource {
    fn new(bucket: &str, object: &str) -> Result<Self, PipelineError> {
        Self::with_block_size(bucket, object, REMOTE_BLOCK_SIZE)
    }

    fn with_block_size(
        bucket: &str,
        object: &str,
        block_size: usize,
    ) -> Result<Self, PipelineError> {
        let runtime = get_shared_runtime()?;
        let anonymous = default_gcs_credentials_unusable();
        let (mut storage, control, mut credentials) = shared_gcs_clients(&runtime, anonymous)?;
        let bucket_path = format!("projects/_/buckets/{bucket}");
        let user_project = gcs_billing_project_from_env();
        let metadata = match Self::fetch_object_metadata(&runtime, &control, &bucket_path, object) {
            Ok(metadata) => metadata,
            Err(err) if !anonymous && Self::is_authentication_error(&err) => {
                let err_msg = err.to_string();
                debug!(
                    "Retrying metadata fetch for gs://{bucket}/{object} with anonymous credentials after authentication failure: {err_msg}"
                );
                note_default_gcs_credentials_unusable();
                let (fallback_storage, fallback_control, fallback_credentials) =
                    shared_gcs_clients(&runtime, true)
                .map_err(|client_err| {
                    PipelineError::Io(format!(
                        "Failed to initialize Cloud Storage clients with anonymous credentials after authentication failure: {client_err} (initial error: {err_msg})"
                    ))
                })?;
                storage = fallback_storage;
                credentials = fallback_credentials;
                Self::fetch_object_metadata(&runtime, &fallback_control, &bucket_path, object)
                    .map_err(|retry_err| {
                        PipelineError::Io(format!(
                            "Failed to fetch metadata for gs://{bucket}/{object} with anonymous credentials: {retry_err} (initial error: {err_msg})"
                        ))
                    })?
            }
            Err(err) => {
                return Err(PipelineError::Io(format!(
                    "Failed to fetch metadata for gs://{bucket}/{object}: {err}"
                )));
            }
        };
        if metadata.size < 0 {
            return Err(PipelineError::Io(format!(
                "Remote object gs://{bucket}/{object} reported negative size"
            )));
        }
        let len = metadata.size as u64;
        debug!(
            "Initialized remote BED source gs://{bucket}/{object} ({} bytes)",
            len
        );
        Ok(Self {
            fetcher: Arc::new(GcsSegmentFetcher {
                runtime,
                storage,
                credentials,
                http_clients: range_clients(REMOTE_CLIENT_SHARDS)?,
                bucket: bucket.to_string(),
                bucket_path,
                object: object.to_string(),
                user_project,
                len,
                generation: metadata.generation,
            }),
            cache: Mutex::new(RemoteCache::new(cache_capacity_for(block_size))),
            block_size,
        })
    }

    fn create_clients(
        runtime: &Arc<Runtime>,
        credentials: Option<Credentials>,
    ) -> Result<(Storage, StorageControl, Credentials), PipelineError> {
        ensure_rustls_provider();
        let base_credentials = match credentials {
            Some(creds) => creds,
            None => load_adc_credentials()?,
        };

        let storage_credentials = base_credentials.clone();
        let storage = runtime.block_on(async move {
            Storage::builder()
                .with_credentials(storage_credentials)
                .build()
                .await
                .map_err(|e| {
                    PipelineError::Io(format!("Failed to create Cloud Storage client: {e}"))
                })
        })?;

        let control_credentials = base_credentials.clone();
        let control = runtime.block_on(async move {
            StorageControl::builder()
                .with_credentials(control_credentials)
                .build()
                .await
                .map_err(|e| {
                    PipelineError::Io(format!(
                        "Failed to create Cloud Storage control client: {e}"
                    ))
                })
        })?;

        Ok((storage, control, base_credentials))
    }

    fn fetch_object_metadata(
        runtime: &Arc<Runtime>,
        control: &StorageControl,
        bucket_path: &str,
        object: &str,
    ) -> Result<google_cloud_storage::model::Object, google_cloud_storage::Error> {
        runtime.block_on(
            control
                .get_object()
                .set_bucket(bucket_path.to_string())
                .set_object(object.to_string())
                .send(),
        )
    }

    fn is_authentication_error(error: &google_cloud_storage::Error) -> bool {
        let message = error.to_string();
        message.contains("cannot create the authentication headers")
    }

    fn block_length(&self, start: u64) -> usize {
        let remaining = self.fetcher.len.saturating_sub(start);
        remaining.min(self.block_size as u64) as usize
    }

    fn ensure_block(&self, start: u64) -> Result<Arc<Vec<u8>>, PipelineError> {
        let length = self.block_length(start);
        if length == 0 {
            return Err(PipelineError::Io(
                "Requested block beyond end of object".to_string(),
            ));
        }
        cached_block(&self.cache, start, || self.fetch_block(start, length))
    }

    fn fetch_block(&self, start: u64, length: usize) -> Result<Arc<Vec<u8>>, PipelineError> {
        fetch_cache_block(start, length, |offset, size| {
            self.fetch_segment(offset, size)
        })
    }

    fn fetch_segment(&self, start: u64, length: usize) -> Result<Vec<u8>, PipelineError> {
        self.fetcher.fetch(start, length)
    }
}

impl GcsSegmentFetcher {
    fn client_for(&self, start: u64) -> &Client {
        &self.http_clients[(start / 4096) as usize % self.http_clients.len()]
    }

    fn fetch(&self, start: u64, length: usize) -> Result<Vec<u8>, PipelineError> {
        let bucket_path = self.bucket_path.clone();
        let object = self.object.clone();
        let bucket_for_log = self.bucket.clone();
        let object_for_log = object.clone();
        let storage = self.storage.clone();
        let runtime = Arc::clone(&self.runtime);
        let user_project = self.user_project.clone();
        let credentials = self.credentials.clone();
        let http_client = self.client_for(start).clone();
        let bucket = self.bucket.clone();
        let mut last_error = String::new();
        let mut data = None;
        for attempt in 1..=REMOTE_READ_ATTEMPTS {
            let result = if let Some(project) = user_project.as_deref() {
                let headers = runtime
                    .block_on(credentials.headers(Default::default()))
                    .map_err(|error| error.to_string())
                    .and_then(|headers| match headers {
                        CacheableResource::New { data, .. } => Ok(data),
                        CacheableResource::NotModified => Err(
                            "Cloud credentials returned no headers without an entity tag"
                                .to_string(),
                        ),
                    });
                headers.and_then(|headers| {
                    let mut url = requester_pays_media_url(&bucket, &object, project)?;
                    if self.generation > 0 {
                        url.query_pairs_mut()
                            .append_pair("generation", &self.generation.to_string());
                    }
                    let end = start + length as u64 - 1;
                    let response = http_client
                        .get(url)
                        .headers(headers)
                        .header(RANGE, format!("bytes={start}-{end}"))
                        .send()
                        .map_err(|error| error.to_string())?;
                    if response.status() != StatusCode::PARTIAL_CONTENT {
                        return Err(format!(
                            "Cloud Storage media read returned HTTP {}",
                            response.status()
                        ));
                    }
                    if HttpByteRangeSource::parse_byte_content_range(
                        response.headers().get(CONTENT_RANGE),
                    ) != Some((start, end, self.len))
                    {
                        return Err("Cloud Storage returned inconsistent Content-Range".into());
                    }
                    let mut bytes = Vec::with_capacity(length);
                    response
                        .take(length as u64 + 1)
                        .read_to_end(&mut bytes)
                        .map_err(|error| error.to_string())?;
                    if bytes.len() != length {
                        return Err("Cloud Storage returned an incorrect range length".into());
                    }
                    Ok(bytes)
                })
            } else {
                runtime.block_on(async {
                    let mut request = storage
                        .read_object(bucket_path.clone(), object.clone())
                        .set_read_range(ReadRange::segment(start, length as u64));
                    if self.generation > 0 {
                        request = request.set_generation(self.generation);
                    }
                    let mut response = request
                        .send()
                        .await
                        .map_err(|error| error.to_string())?;
                    let mut buffer = Vec::with_capacity(length);
                    while let Some(chunk) = response.next().await {
                        buffer.extend_from_slice(&chunk.map_err(|error| error.to_string())?);
                    }
                    if buffer.len() < length {
                        return Err(format!(
                            "truncated response: expected {length} bytes, received {}",
                            buffer.len()
                        ));
                    }
                    Ok::<Vec<u8>, String>(buffer)
                })
            };

            match result {
                Ok(buffer) => {
                    data = Some(buffer);
                    break;
                }
                Err(error) => last_error = error,
            }
            if attempt < REMOTE_READ_ATTEMPTS {
                let delay_ms = REMOTE_READ_INITIAL_BACKOFF_MS << (attempt - 1);
                warn!(
                    "Remote range read attempt {attempt}/{REMOTE_READ_ATTEMPTS} failed at offset {start} for gs://{bucket_for_log}/{object_for_log}: {last_error}; retrying in {delay_ms} ms"
                );
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
        }
        let mut data = data.ok_or_else(|| {
            PipelineError::Io(format!(
                "Remote range read failed after {REMOTE_READ_ATTEMPTS} attempts at offset {start} for gs://{bucket_for_log}/{object_for_log}: {last_error}"
            ))
        })?;

        if data.len() != length {
            warn!(
                "Remote range read returned {} bytes, expected {} (gs://{}/{})",
                data.len(),
                length,
                bucket_for_log,
                object_for_log
            );
            if data.len() < length {
                return Err(PipelineError::Io(format!(
                    "Remote range read from gs://{}/{object_for_log} truncated: expected {length} bytes, received {}",
                    bucket_for_log,
                    data.len()
                )));
            }
            data.truncate(length);
        }
        Ok(data)
    }
}

impl ByteRangeSource for RemoteByteRangeSource {
    fn len(&self) -> u64 {
        self.fetcher.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        if dst.is_empty() {
            return Ok(());
        }
        if offset >= self.fetcher.len {
            return Err(PipelineError::Io(format!(
                "Attempted to read past end of remote object at offset {offset}"
            )));
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            PipelineError::Io("Offset overflow while reading remote object".to_string())
        })?;
        if end > self.fetcher.len {
            return Err(PipelineError::Io(format!(
                "Attempted to read past end of remote object (offset {offset}, len {})",
                dst.len()
            )));
        }

        let mut remaining = dst.len();
        let mut cursor = 0usize;
        let mut current_offset = offset;
        let block_size = self.block_size as u64;

        while remaining > 0 {
            let block_start = (current_offset / block_size) * block_size;
            let block = self.ensure_block(block_start)?;
            let within_block = (current_offset - block_start) as usize;
            if within_block >= block.len() {
                return Err(PipelineError::Io(format!(
                    "Computed block offset {within_block} exceeds block size {}",
                    block.len()
                )));
            }
            let available = block.len() - within_block;
            let to_copy = available.min(remaining);
            dst[cursor..cursor + to_copy]
                .copy_from_slice(&block[within_block..within_block + to_copy]);
            cursor += to_copy;
            remaining -= to_copy;
            current_offset += to_copy as u64;

            // Read-ahead only pays off when the caller is sweeping the object.
            // For sparse record reads it would double the bytes transferred.
            if self.block_size == REMOTE_BLOCK_SIZE && within_block + to_copy == block.len() {
                let next_start = block_start + block_size;
                if next_start < self.fetcher.len {
                    let _ = self.ensure_block(next_start);
                }
            }
        }

        Ok(())
    }
}

/// Everything one range request needs, shared with prefetch workers.
struct HttpSegmentFetcher {
    client: Client,
    url: String,
    len: u64,
    /// What the first answer said of when the object was uploaded.
    upload: OnceLock<String>,
}

/// What tells one upload of an object from another in an answer's headers, if its server says.
/// The time comes first: the servers behind one address may each make their own entity tags.
fn upload_mark(headers: &HeaderMap) -> Option<String> {
    let mark = headers.get(LAST_MODIFIED).or_else(|| headers.get(ETAG))?;
    mark.to_str().ok().map(str::to_string)
}

struct HttpByteRangeSource {
    fetcher: Arc<HttpSegmentFetcher>,
    cache: Mutex<RemoteCache>,
    /// Fetch granularity. See `REMOTE_SPARSE_BLOCK_SIZE`.
    block_size: usize,
}

struct HttpStreamingReader {
    client: Client,
    url: String,
    response: Option<reqwest::blocking::Response>,
    done: bool,
}

impl HttpStreamingReader {
    fn new(client: Client, url: String) -> Self {
        Self {
            client,
            url,
            response: None,
            done: false,
        }
    }

    fn start_response(&mut self) -> io::Result<()> {
        if self.response.is_some() {
            return Ok(());
        }
        let response = self.client.get(&self.url).send().map_err(|e| {
            io::Error::new(
                io::ErrorKind::Other,
                format!("Failed to start HTTP read for {}: {e}", self.url),
            )
        })?;
        if !response.status().is_success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!(
                    "HTTP read for {} returned unexpected status {}",
                    self.url,
                    response.status()
                ),
            ));
        }
        self.response = Some(response);
        Ok(())
    }
}

impl Read for HttpStreamingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.done {
            return Ok(0);
        }
        self.start_response()?;
        let response = self.response.as_mut().unwrap();
        let read = response.read(buf)?;
        if read == 0 {
            self.done = true;
        }
        Ok(read)
    }
}

impl HttpByteRangeSource {
    fn new(url: &str) -> Result<Self, PipelineError> {
        Self::with_block_size(url, REMOTE_BLOCK_SIZE)
    }

    fn with_block_size(url: &str, block_size: usize) -> Result<Self, PipelineError> {
        ensure_rustls_provider();
        let client = range_clients(1)?.remove(0);
        let len = fetch_http_length(&client, url)?;
        Ok(Self {
            fetcher: Arc::new(HttpSegmentFetcher {
                client,
                url: url.to_string(),
                len,
                upload: OnceLock::new(),
            }),
            cache: Mutex::new(RemoteCache::new(cache_capacity_for(block_size))),
            block_size,
        })
    }

    fn parse_content_length(header: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
        header
            .and_then(|value| value.to_str().ok())
            .and_then(|text| text.parse::<u64>().ok())
    }

    fn parse_content_range(header: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
        Self::parse_byte_content_range(header).map(|(_, _, total)| total)
    }

    fn parse_byte_content_range(
        header: Option<&reqwest::header::HeaderValue>,
    ) -> Option<(u64, u64, u64)> {
        let text = header?.to_str().ok()?;
        let bounds_and_total = text.strip_prefix("bytes ")?;
        let (bounds, total) = bounds_and_total.split_once('/')?;
        let (start, end) = bounds.split_once('-')?;
        let start = start.parse::<u64>().ok()?;
        let end = end.parse::<u64>().ok()?;
        let total = total.parse::<u64>().ok()?;
        (start <= end && end < total).then_some((start, end, total))
    }

    fn block_length(&self, start: u64) -> usize {
        let remaining = self.fetcher.len.saturating_sub(start);
        remaining.min(self.block_size as u64) as usize
    }

    fn ensure_block(&self, start: u64) -> Result<Arc<Vec<u8>>, PipelineError> {
        let length = self.block_length(start);
        if length == 0 {
            return Err(PipelineError::Io(format!(
                "Requested block beyond end of object {url}",
                url = self.fetcher.url
            )));
        }
        cached_block(&self.cache, start, || self.fetch_block(start, length))
    }

    fn fetch_block(&self, start: u64, length: usize) -> Result<Arc<Vec<u8>>, PipelineError> {
        fetch_cache_block(start, length, |offset, size| {
            self.fetch_segment(offset, size)
        })
    }

    fn fetch_segment(&self, start: u64, length: usize) -> Result<Vec<u8>, PipelineError> {
        self.fetcher.fetch(start, length)
    }
}

impl HttpSegmentFetcher {
    /// Reads one range, retrying transient failures (a dropped connection, a
    /// truncated body, 408, 429 or a 5xx) with the same backoff as Cloud
    /// Storage reads. A response that shows the server does not serve this
    /// range fails at once.
    fn fetch(&self, start: u64, length: usize) -> Result<Vec<u8>, PipelineError> {
        retry_http(&self.url, start, || self.fetch_once(start, length))
    }

    /// One range request, and whether its failure is worth retrying.
    fn fetch_once(&self, start: u64, length: usize) -> Result<Vec<u8>, (PipelineError, bool)> {
        let end = start
            .checked_add(length as u64)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| (PipelineError::Io("HTTP range end overflow".to_string()), false))?;
        let range = format!("bytes={start}-{end}");
        let response = self
            .client
            .get(&self.url)
            .header(RANGE, range)
            .send()
            .map_err(|e| {
                let error = PipelineError::Io(format!(
                    "Failed to read HTTP range from {}: {e:?}",
                    self.url
                ));
                (error, true)
            })?;
        let status = response.status();
        if status != StatusCode::PARTIAL_CONTENT {
            let error = PipelineError::Io(format!(
                "HTTP range request for {} returned unexpected status {status}",
                self.url
            ));
            return Err((error, is_transient_status(status)));
        }
        let actual_range =
            HttpByteRangeSource::parse_byte_content_range(response.headers().get(CONTENT_RANGE));
        if actual_range != Some((start, end, self.len)) {
            let error = PipelineError::Io(format!(
                "HTTP range response for {} has inconsistent Content-Range: expected bytes {start}-{end}/{}, got {:?}",
                self.url,
                self.len,
                response.headers().get(CONTENT_RANGE)
            ));
            return Err((error, false));
        }
        if let Some(mark) = upload_mark(response.headers())
            && *self.upload.get_or_init(|| mark.clone()) != mark
        {
            let error = PipelineError::Io(format!(
                "{} was uploaded again while it was read; run the command again",
                self.url
            ));
            return Err((error, false));
        }
        if let Some(content_length) =
            HttpByteRangeSource::parse_content_length(response.headers().get(CONTENT_LENGTH))
            && content_length != length as u64
        {
            let error = PipelineError::Io(format!(
                "HTTP range response for {} has length {content_length}, expected {length}",
                self.url
            ));
            return Err((error, false));
        }

        // Bound memory even when a server lies about its range or sends a
        // chunked body. Read one extra byte to detect oversized responses.
        let mut data = Vec::with_capacity(length);
        response
            .take(length as u64 + 1)
            .read_to_end(&mut data)
            .map_err(|e| {
                let error =
                    PipelineError::Io(format!("Failed to read HTTP body from {}: {e}", self.url));
                (error, true)
            })?;
        if data.len() != length {
            // A body cut short is a dropped connection; one that runs long is not.
            let error = PipelineError::Io(format!(
                "HTTP range read from {} has incorrect length: expected {length} bytes, received {}",
                self.url,
                data.len()
            ));
            return Err((error, data.len() < length));
        }
        Ok(data)
    }
}

impl ByteRangeSource for HttpByteRangeSource {
    fn len(&self) -> u64 {
        self.fetcher.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
        if dst.is_empty() {
            return Ok(());
        }
        if offset >= self.fetcher.len {
            return Err(PipelineError::Io(format!(
                "Attempted to read past end of HTTP resource {} at offset {offset}",
                self.fetcher.url
            )));
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            PipelineError::Io("Offset overflow while reading HTTP resource".to_string())
        })?;
        if end > self.fetcher.len {
            return Err(PipelineError::Io(format!(
                "Attempted to read past end of HTTP resource {} (offset {offset}, len {})",
                self.fetcher.url,
                dst.len()
            )));
        }

        let mut remaining = dst.len();
        let mut cursor = 0usize;
        let mut current_offset = offset;
        let block_size = self.block_size as u64;

        while remaining > 0 {
            let block_start = (current_offset / block_size) * block_size;
            let block = self.ensure_block(block_start)?;
            let within_block = (current_offset - block_start) as usize;
            if within_block >= block.len() {
                return Err(PipelineError::Io(format!(
                    "Computed block offset {within_block} exceeds block size {} for {}",
                    block.len(),
                    self.fetcher.url
                )));
            }
            let available = block.len() - within_block;
            let to_copy = available.min(remaining);
            dst[cursor..cursor + to_copy]
                .copy_from_slice(&block[within_block..within_block + to_copy]);
            cursor += to_copy;
            remaining -= to_copy;
            current_offset += to_copy as u64;

            if within_block + to_copy == block.len() {
                let next_start = block_start + block_size;
                if next_start < self.fetcher.len {
                    let _ = self.ensure_block(next_start);
                }
            }
        }

        Ok(())
    }
}

struct PrefixReader<R: Read + Send> {
    prefix: Vec<u8>,
    offset: usize,
    inner: R,
}

impl<R: Read + Send> PrefixReader<R> {
    fn new(prefix: Vec<u8>, inner: R) -> Self {
        Self {
            prefix,
            offset: 0,
            inner,
        }
    }
}

impl<R: Read + Send> Read for PrefixReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.offset < self.prefix.len() {
            let available = self.prefix.len() - self.offset;
            let to_copy = available.min(buf.len());
            buf[..to_copy].copy_from_slice(&self.prefix[self.offset..self.offset + to_copy]);
            self.offset += to_copy;
            return Ok(to_copy);
        }
        self.inner.read(buf)
    }
}

fn prepare_sequential_variant_reader(
    path_display: String,
    reader: Box<dyn Read + Send>,
    len: u64,
) -> Result<PreparedVariantReader, PipelineError> {
    let (reader, compression) = detect_compression_from_prefix(reader)
        .map_err(|e| PipelineError::Io(format!("Error reading {path_display}: {e}")))?;
    let format = infer_variant_format_from_path(&path_display);
    Ok(PreparedVariantReader {
        reader,
        len,
        skip_header: false,
        compression,
        format,
    })
}

fn detect_compression_from_prefix(
    mut reader: Box<dyn Read + Send>,
) -> io::Result<(Box<dyn Read + Send>, VariantCompression)> {
    let mut prefix = [0u8; 2];
    let mut read = 0usize;
    while read < 2 {
        let n = reader.read(&mut prefix[read..])?;
        if n == 0 {
            break;
        }
        read += n;
    }
    let is_gzip = read == 2 && prefix[0] == 0x1F && prefix[1] == 0x8B;
    let mut stored = Vec::with_capacity(read);
    stored.extend_from_slice(&prefix[..read]);
    let wrapped: Box<dyn Read + Send> = Box::new(PrefixReader::new(stored, reader));
    let compression = if is_gzip {
        VariantCompression::Bgzf
    } else {
        VariantCompression::Plain
    };
    Ok((wrapped, compression))
}

/// One block of a remote object, filled by the first reader that misses it. A reader
/// that misses it while that fetch is on its way waits for it and takes its result, so
/// readers of one block at the same time issue one request between them.
type BlockSlot = Arc<OnceLock<Result<Arc<Vec<u8>>, PipelineError>>>;

struct RemoteCache {
    capacity: usize,
    blocks: HashMap<u64, BlockSlot>,
    order: VecDeque<u64>,
}

impl RemoteCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            blocks: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// The slot of the block at `key`, empty until a reader has fetched it.
    fn slot(&mut self, key: u64) -> BlockSlot {
        if let Some(slot) = self.blocks.get(&key).cloned() {
            self.touch(key);
            return slot;
        }
        if self.order.len() == self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.blocks.remove(&oldest);
        }
        let slot = BlockSlot::default();
        self.order.push_back(key);
        self.blocks.insert(key, Arc::clone(&slot));
        slot
    }

    /// Drops the block at `key` if `slot` still holds it, so the next read of a block
    /// whose fetch failed fetches it again.
    fn forget(&mut self, key: u64, slot: &BlockSlot) {
        if self.blocks.get(&key).is_some_and(|held| Arc::ptr_eq(held, slot)) {
            self.blocks.remove(&key);
            self.order.retain(|&k| k != key);
        }
    }

    fn touch(&mut self, key: u64) {
        self.order.retain(|&k| k != key);
        self.order.push_back(key);
    }
}

/// The block at `start`, from `cache` or else from `fetch`, called by one reader however
/// many miss the block at once. A failed fetch is every waiting reader's error and is not
/// kept.
fn cached_block(
    cache: &Mutex<RemoteCache>,
    start: u64,
    fetch: impl FnOnce() -> Result<Arc<Vec<u8>>, PipelineError>,
) -> Result<Arc<Vec<u8>>, PipelineError> {
    let slot = cache.lock().unwrap().slot(start);
    let block = slot.get_or_init(fetch).clone();
    if block.is_err() {
        cache.lock().unwrap().forget(start, &slot);
    }
    block
}

#[cfg(test)]
mod tests {
    /// A remote PGEN's `.pvar` is streamed, never opened as a local file: its
    /// variant plan reads the mapped file only for a path on this machine.
    #[test]
    fn only_a_path_on_this_machine_is_local() {
        use super::*;
        for remote in [
            "gs://bucket/set.pvar",
            "http://127.0.0.1:8/set.pvar",
            "https://x/set.pvar",
        ] {
            assert_eq!(local_path(Path::new(remote)), None, "{remote}");
        }
        for local in ["set.pvar", "/data/set.pvar", "./gs/set.pvar"] {
            assert_eq!(
                local_path(Path::new(local)),
                Some(Path::new(local)),
                "{local}"
            );
        }
    }

    /// The AoU whole-genome layout splits chrX into `chrX_par1`, `chrX_non_par`
    /// and `chrX_par2` objects. Named order streams the body before PAR1, which
    /// the position-sorted check rejects; chromosome order is PAR1, body, PAR2.
    #[test]
    fn split_chromosome_members_list_in_chromosome_order() {
        use super::*;
        let mut names = vec![
            "hgdp1kgp_chrX_par2.shapeit5_common.bcf",
            "hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf",
            "hgdp1kgp_chrX_par1.shapeit5_common.bcf",
            "hgdp1kgp_chr10.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "hgdp1kgp_chr1.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "hgdp1kgp_chr2.filtered.SNV_INDEL.phased.shapeit5.bcf",
            "chrY-NON-PAR.vcf.gz",
            "chrY.par1.vcf.gz",
            "chrY.vcf.gz",
        ];
        names.sort_by(|a, b| compare_variant_names(a, b));
        assert_eq!(
            names,
            [
                "chrY.par1.vcf.gz",
                "chrY-NON-PAR.vcf.gz",
                "chrY.vcf.gz",
                "hgdp1kgp_chr1.filtered.SNV_INDEL.phased.shapeit5.bcf",
                "hgdp1kgp_chr2.filtered.SNV_INDEL.phased.shapeit5.bcf",
                "hgdp1kgp_chr10.filtered.SNV_INDEL.phased.shapeit5.bcf",
                "hgdp1kgp_chrX_par1.shapeit5_common.bcf",
                "hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf",
                "hgdp1kgp_chrX_par2.shapeit5_common.bcf",
            ]
        );
        assert_eq!(
            par_rank("acaf_threshold.chr22.bcf"),
            ("acaf_threshold_chr22".into(), 1)
        );
        assert_eq!(par_rank("chrX_nonpar.bcf"), ("chrx".into(), 1));
        assert_eq!(
            par_rank("cohort_part3.vcf.gz"),
            ("cohort_part3_vcf_gz".into(), 1)
        );

        let dir = tempfile::tempdir().unwrap();
        for name in [
            "chrX_non_par.bcf",
            "chrX_par1.bcf",
            "chr22.bcf",
            "notes.txt",
        ] {
            std::fs::File::create(dir.path().join(name)).unwrap();
        }
        let listed: Vec<String> = list_variant_paths(dir.path())
            .unwrap()
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(listed, ["chr22.bcf", "chrX_par1.bcf", "chrX_non_par.bcf"]);
    }

    #[cfg(unix)]
    #[test]
    fn planned_local_reads_reassemble_ranges_and_reject_truncation() {
        use super::*;
        let row_bytes = 1024 * 1024;
        let len = 3 + 5 * row_bytes;
        let reader = PlannedReader::with_limits(
            BedReadPlan::local(&[0, 1, 2, 4], row_bytes, len).unwrap(),
            Arc::new(|start, length| {
                Ok((start..start + length as u64)
                    .map(|i| (i % 251) as u8)
                    .collect())
            }),
            crate::range_fetch::Limits {
                window_bytes: 4 * 1024 * 1024,
                in_flight_bytes: 2 * 1024 * 1024,
                min_workers: 1,
                max_workers: 2,
                stack_bytes: LOCAL_WORKER_STACK_BYTES,
            },
        );
        let source = PlannedLocalSource { len, reader };
        for (offset, length) in [(0, 3), (3 + 2 * row_bytes - 7, 19), (len - 11, 11), (3, 17)] {
            let mut bytes = vec![0; length];
            source.read_at(offset, &mut bytes).unwrap();
            assert_eq!(
                bytes,
                (offset..offset + length as u64)
                    .map(|i| (i % 251) as u8)
                    .collect::<Vec<_>>()
            );
        }
        assert!(source.read_at(len, &mut [0]).is_err());
        assert!(source.read_at(u64::MAX, &mut [0]).is_err());
    }

    #[test]
    fn positional_reads_take_over_past_half_the_headroom() {
        use super::*;
        assert!(!positional_reads_fit_better(0, 0));
        assert!(positional_reads_fit_better(1, 0));
        assert!(!positional_reads_fit_better(676 << 20, 3500 << 20));
        assert!(positional_reads_fit_better(2700 << 20, 3500 << 20));
        assert!(!positional_reads_fit_better(2700 << 20, 12 << 30));
        assert!(!positional_reads_fit_better(500, 1000));
        assert!(positional_reads_fit_better(501, 1000));
        assert_eq!(local_read_window(0), 4 * BedReadPlan::MAX_RANGE);
        assert_eq!(local_read_window(3500 << 20), (3500 << 20) / 64);
        assert_eq!(local_read_window(u64::MAX), 256 * 1024 * 1024);
    }

    #[cfg(unix)]
    #[test]
    fn planned_local_bed_serves_the_same_bytes_as_the_mapping() {
        use super::*;
        let n_samples = 13usize;
        let row_bytes = n_samples.div_ceil(4);
        let n_rows = 40usize;
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend((0..n_rows * row_bytes).map(|i| (i * 37 % 256) as u8));
        let file = tempfile::Builder::new().suffix(".bed").tempfile().unwrap();
        std::fs::write(file.path(), &bed).unwrap();
        let rows: Vec<u64> = [0usize, 1, 2, 7, 8, 21, 39].map(|r| r as u64).to_vec();
        let mapped = open_bed_source(file.path(), None).unwrap();
        let planned = open_planned_local_bed(
            file.path(),
            open_bed_source(file.path(), None).unwrap(),
            &rows,
            row_bytes as u64,
            4 * BedReadPlan::MAX_RANGE,
        )
        .unwrap();
        assert!(mapped.mapped_rows().is_some());
        assert!(planned.mapped_rows().is_none());
        // The planned reader holds at most its window, here more than its planned ranges together, so
        // those bound it: at least the planned rows, at most the file's rows. The mapping holds no
        // read buffer and fetches on no thread.
        let held = planned.read_buffer_bytes();
        assert!(
            held >= rows.len() * row_bytes && held <= n_rows * row_bytes,
            "{held}"
        );
        assert!(planned.read_stack_bytes() >= LOCAL_WORKER_STACK_BYTES);
        assert_eq!(
            (mapped.read_buffer_bytes(), mapped.read_stack_bytes()),
            (0, 0)
        );
        for &row in &rows {
            let offset = 3 + row * row_bytes as u64;
            let (mut from_map, mut from_reads) = (vec![0; row_bytes], vec![0; row_bytes]);
            mapped.read_at(offset, &mut from_map).unwrap();
            planned
                .byte_source()
                .read_at(offset, &mut from_reads)
                .unwrap();
            assert_eq!(from_reads, from_map, "row {row}");
            let mut positional = vec![0; row_bytes];
            mapped.read_at_positional(offset, &mut positional).unwrap();
            assert_eq!(positional, from_map, "row {row}");
            assert_eq!(from_map, bed[offset as usize..offset as usize + row_bytes]);
        }
        assert!(
            mapped
                .read_at_positional(bed.len() as u64, &mut [0])
                .is_err()
        );
    }

    /// A local read plan's workers run on LOCAL_WORKER_STACK_BYTES. The deepest thing they do is
    /// fail: a row past a file truncated after the plan opened takes the positional read's error
    /// path on the worker, which must come back as an error, not a stack overflow.
    #[cfg(unix)]
    #[test]
    fn a_local_read_plan_fails_on_its_own_stack_without_overflowing() {
        use super::*;
        let row_bytes = 4096usize;
        let n_rows = 64usize;
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend((0..n_rows * row_bytes).map(|i| (i % 253) as u8));
        let file = tempfile::Builder::new().suffix(".bed").tempfile().unwrap();
        std::fs::write(file.path(), &bed).unwrap();
        let rows: Vec<u64> = (0..n_rows as u64).collect();
        let planned = open_planned_local_bed(
            file.path(),
            open_bed_source(file.path(), None).unwrap(),
            &rows,
            row_bytes as u64,
            4 * BedReadPlan::MAX_RANGE,
        )
        .unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(file.path())
            .unwrap()
            .set_len(3)
            .unwrap();
        let mut row = vec![0; row_bytes];
        let offset = 3 + (n_rows as u64 - 1) * row_bytes as u64;
        assert!(planned.byte_source().read_at(offset, &mut row).is_err());
    }
    use super::*;
    use std::io::{BufRead, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;
    use tempfile::NamedTempFile;

    const PUBLIC_BUCKET: &str = "genomics-public-data";
    const PUBLIC_REFERENCE_OBJECT: &str = "references/hg38/v0/Homo_sapiens_assembly38.fasta";

    fn serve_http_responses(responses: Vec<String>) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind HTTP fixture");
        let url = format!(
            "http://{}/cohort.bed",
            listener.local_addr().expect("address")
        );
        let worker = thread::spawn(move || {
            for response in responses {
                let (mut socket, _) = listener.accept().expect("accept request");
                socket
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .expect("timeout");
                let mut request = BufReader::new(&mut socket);
                let mut line = String::new();
                loop {
                    line.clear();
                    assert!(request.read_line(&mut line).expect("read request") > 0);
                    if line == "\r\n" {
                        break;
                    }
                }
                // Rejection of oversized bodies may close the client early.
                let _ = socket.write_all(response.as_bytes());
            }
        });
        (url, worker)
    }

    #[test]
    fn scoring_remote_bed_skips_unrequired_rows() {
        // 100 rows of 100 KB exceed the one block in which a small object is read.
        let length = 10_000_003;
        let (url, server) = serve_http_responses(vec![
            format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"),
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-2/{length}\r\nContent-Length: 3\r\nConnection: close\r\n\r\n\u{006c}\u{001b}\u{0001}"
            ),
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 9900003-10000002/{length}\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n{}",
                "a".repeat(100_000)
            ),
        ]);
        let source = open_bed_source_for_scoring(Path::new(&url), None, &[99], 100_000, 100, 0)
            .expect("planned remote BED source");
        // One planned row of 100 KB, fetched on one thread, is all the plan can hold.
        assert_eq!(
            (source.read_buffer_bytes(), source.read_stack_bytes()),
            (100_000, crate::range_fetch::REMOTE_WORKER_STACK_BYTES)
        );
        let mut bytes = [0; 4];
        source.read_at(9_999_999, &mut bytes).expect("required row tail");
        assert_eq!(&bytes, b"aaaa");
        source.read_at(9_900_003, &mut bytes).expect("cached row start");
        assert!(source.read_at(3, &mut bytes).is_err());
        server.join().expect("only required media ranges");
    }

    #[test]
    fn remote_bed_plans_rows_on_the_source_it_was_opened_with() {
        let length = 10_000_003;
        let (url, server) = serve_http_responses(vec![
            format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"),
            format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-2/{length}\r\nContent-Length: 3\r\nConnection: close\r\n\r\n\u{006c}\u{001b}\u{0001}"),
            format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 200003-300002/{length}\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n{}", "b".repeat(100_000)),
        ]);
        let source = open_bed_source(Path::new(&url), None).expect("remote BED");
        assert!(source.supports_read_plan());
        let planned = source.with_read_plan(&[2], 100_000).expect("read plan");
        let mut row = vec![0; 100_000];
        planned.read_at(200_003, &mut row).expect("planned row");
        assert!(row.iter().all(|&byte| byte == b'b'));
        assert!(planned.read_at(300_003, &mut row).is_err());
        assert!(planned.read_at(10_000_000, &mut [0; 4]).is_err());
        server.join().expect("one length probe, one header range, one row range");

        let mut file = NamedTempFile::new().expect("local BED");
        file.write_all(&[0x6c, 0x1b, 0x01, 1, 2, 3, 4, 5, 6, 7, 8])
            .expect("write BED");
        let local = open_bed_source(file.path(), None).expect("local BED");
        assert!(!local.supports_read_plan());
        let unplanned = local.with_read_plan(&[1], 4).expect("no plan");
        let mut other_row = [0; 4];
        unplanned
            .read_at(3, &mut other_row)
            .expect("a mapping serves every row");
        assert_eq!(other_row, [1, 2, 3, 4]);
        assert!(unplanned.mmap().is_some());
    }

    #[test]
    fn small_remote_bed_is_read_whole_with_one_request() {
        let body = "\u{006c}\u{001b}\u{0001}abcdefgh";
        let (url, server) = serve_http_responses(vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            ),
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len() - 1,
                body.len(),
                body.len()
            ),
        ]);
        let source = open_bed_source_for_scoring(Path::new(&url), None, &[1], 4, 2, 0)
            .expect("small remote BED");
        server.join().expect("one length probe and one whole-object range");
        assert!(!source.supports_read_plan());
        // The payload is borrowed like a mapping, so decoding takes the local
        // path, while the source still does not claim to be a local file.
        assert!(source.mmap().is_none());
        assert_eq!(source.mmap_slice(3, 8), Some(&b"abcdefgh"[..]));
        assert_eq!(source.mmap_slice(7, 5), None);
        let mut row = [0; 4];
        source.read_at(3, &mut row).expect("unrequired row from memory");
        assert_eq!(&row, b"abcd");
        source.read_at(7, &mut row).expect("required row from memory");
        assert_eq!(&row, b"efgh");
        assert!(source.read_at(9, &mut row).is_err());
    }

    #[test]
    fn opening_a_bed_checks_its_header_locally_and_remotely() {
        let local = tempfile::Builder::new().suffix(".bed").tempfile().unwrap();
        for (header, reason) in [
            ("\u{006c}\u{001c}\u{0001}", "invalid PLINK magic bytes"),
            ("\u{006c}\u{001b}\u{0000}", "individual-major"),
            ("\u{006c}\u{001b}\u{0002}", "invalid PLINK mode byte"),
        ] {
            let body = format!("{header}abcdefgh");
            std::fs::write(local.path(), &body).unwrap();
            let error = open_bed_source(local.path(), None).expect_err("local header");
            assert!(error.to_string().contains(reason), "local: {error}");

            // A small remote object is checked from the one request that reads it whole.
            let (url, server) = serve_http_responses(vec![
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                ),
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len() - 1,
                    body.len(),
                    body.len()
                ),
            ]);
            let error = open_bed_source(Path::new(&url), None).expect_err("small remote header");
            server.join().expect("HTTP server");
            assert!(error.to_string().contains(reason), "small remote: {error}");

            // A larger one is checked from a three-byte request.
            let length = 10_000_003;
            let (url, server) = serve_http_responses(vec![
                format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"),
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-2/{length}\r\nContent-Length: 3\r\nConnection: close\r\n\r\n{header}"
                ),
            ]);
            let error = open_bed_source(Path::new(&url), None).expect_err("large remote header");
            server.join().expect("HTTP server");
            assert!(error.to_string().contains(reason), "large remote: {error}");
        }
    }

    #[test]
    fn remote_text_objects_are_read_whole_once_per_run() {
        let body = "1\trs1\t0\t10\tA\tG\r\n1\trs2\t0\t20\tC\tT";
        let uploaded_again = "1\trs2\t0\t20\tC\tT\r\n1\trs1\t0\t10\tA\tG";
        let responses = [body, uploaded_again].into_iter().flat_map(|body| {
            [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                ),
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len() - 1,
                    body.len(),
                    body.len()
                ),
            ]
        });
        let (url, server) = serve_http_responses(responses.collect());
        let read_lines = |mut source: Box<dyn TextSource>| {
            let mut lines = Vec::new();
            while let Some(line) = source.next_line().expect("line") {
                lines.push(String::from_utf8(line.to_vec()).expect("UTF-8"));
            }
            lines
        };
        let expected = ["1\trs1\t0\t10\tA\tG", "1\trs2\t0\t20\tC\tT"];
        assert_eq!(
            read_lines(open_text_source(Path::new(&url)).expect("remote text")),
            expected
        );
        // A request here would be given the file uploaded again.
        assert_eq!(
            read_lines(open_text_source(Path::new(&url)).expect("cached text")),
            expected
        );
        // The next run reads the file as it is by then.
        forget_remote_text();
        assert_eq!(
            read_lines(open_text_source(Path::new(&url)).expect("text of the next run")),
            [expected[1], expected[0]]
        );
        server.join().expect("a length probe and a whole-object range for each run");
    }

    #[test]
    fn http_range_reads_validate_coordinates_and_exact_body_length() {
        for (headers, body, valid) in [
            (
                "206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4",
                "efgh",
                true,
            ),
            (
                "206 Partial Content\r\nContent-Range: bytes 0-3/8\r\nContent-Length: 4",
                "abcd",
                false,
            ),
            (
                "206 Partial Content\r\nContent-Range: bytes 4-7/9\r\nContent-Length: 4",
                "efgh",
                false,
            ),
            ("206 Partial Content\r\nContent-Length: 4", "efgh", false),
            ("200 OK\r\nContent-Length: 8", "abcdefgh", false),
            (
                "206 Partial Content\r\nContent-Range: bytes 4-7/8",
                "efghEXTRA",
                false,
            ),
            (
                "206 Partial Content\r\nContent-Range: bytes 4-7/8",
                "efg",
                false,
            ),
        ] {
            let (url, server) = serve_http_responses(vec![
                "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n".to_string(),
                format!("HTTP/1.1 {headers}\r\nConnection: close\r\n\r\n{body}"),
            ]);
            let source = HttpByteRangeSource::with_block_size(&url, 4).expect("source");
            let mut result = [0; 4];
            let outcome = source.read_at(4, &mut result);
            server.join().expect("HTTP server");
            assert_eq!(outcome.is_ok(), valid, "{headers}: {outcome:?}");
            if valid {
                assert_eq!(&result, b"efgh");
            }
        }
    }

    #[test]
    fn http_range_reads_retry_transient_failures_only() {
        let probe = "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n";
        let range = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4\r\nConnection: close\r\n\r\nefgh";
        for (failure, retried) in [
            ("503 Service Unavailable\r\nContent-Length: 0", true),
            ("429 Too Many Requests\r\nContent-Length: 0", true),
            ("206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4\r\n\r\nef", true),
            ("404 Not Found\r\nContent-Length: 0", false),
        ] {
            let failure = if failure.contains("\r\n\r\n") {
                format!("HTTP/1.1 {}", failure.replacen("\r\n\r\n", "\r\nConnection: close\r\n\r\n", 1))
            } else {
                format!("HTTP/1.1 {failure}\r\nConnection: close\r\n\r\n")
            };
            // A valid range follows the failure, so a retry that should not
            // happen would succeed and fail the test.
            let (url, server) =
                serve_http_responses(vec![probe.to_string(), failure.clone(), range.to_string()]);
            let source = HttpByteRangeSource::with_block_size(&url, 4).expect("source");
            let mut result = [0; 4];
            let outcome = source.read_at(4, &mut result);
            assert_eq!(outcome.is_ok(), retried, "{failure}: {outcome:?}");
            if retried {
                assert_eq!(&result, b"efgh");
                server.join().expect("HTTP server");
            }
        }
    }

    #[test]
    fn http_range_reads_reject_whole_resource_at_offset_zero() {
        let (url, server) = serve_http_responses(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n".to_string(),
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabcdefgh".to_string(),
        ]);
        let source = HttpByteRangeSource::with_block_size(&url, 4).expect("source");
        assert!(source.read_at(0, &mut [0; 4]).is_err());
        server.join().expect("HTTP server");
    }

    /// Readers that miss one block at the same time share one fetch of it. The fetch
    /// returns only once every reader holds the block's slot, so each of them missed it.
    /// A failed fetch is every waiting reader's error, and the next read fetches afresh.
    #[test]
    fn readers_missing_one_block_at_once_share_one_fetch() {
        use std::sync::atomic::AtomicUsize;
        const READERS: usize = 8;
        let cache = Mutex::new(RemoteCache::new(4));
        let fetches = AtomicUsize::new(0);
        let fetch = |key: u64, result: Result<Arc<Vec<u8>>, PipelineError>| {
            fetches.fetch_add(1, Ordering::SeqCst);
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while Arc::strong_count(&cache.lock().unwrap().blocks[&key]) < 1 + READERS {
                assert!(std::time::Instant::now() < deadline, "readers never met");
                thread::yield_now();
            }
            result
        };
        let read_all = |key: u64, result: Result<Arc<Vec<u8>>, PipelineError>| {
            thread::scope(|scope| {
                let readers: Vec<_> = (0..READERS)
                    .map(|_| {
                        let result = result.clone();
                        scope.spawn(|| cached_block(&cache, key, || fetch(key, result)))
                    })
                    .collect();
                readers
                    .into_iter()
                    .map(|reader| reader.join().expect("reader"))
                    .collect::<Vec<_>>()
            })
        };

        let block = Arc::new(b"block".to_vec());
        for read in read_all(0, Ok(Arc::clone(&block))) {
            assert_eq!(read.expect("fetched block").as_slice(), b"block");
        }
        assert_eq!(fetches.load(Ordering::SeqCst), 1);

        let refused = PipelineError::Io("range refused".to_string());
        for read in read_all(1, Err(refused)) {
            assert!(matches!(read, Err(PipelineError::Io(m)) if m == "range refused"));
        }
        assert_eq!(fetches.load(Ordering::SeqCst), 2);
        let again = cached_block(&cache, 1, || {
            fetches.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(&block))
        });
        assert_eq!(again.expect("fetched afresh").as_slice(), b"block");
        assert_eq!(fetches.load(Ordering::SeqCst), 3);
    }

    /// Concurrent reads of one block of an HTTP object issue one range request: the
    /// fixture serves the length probe and one range, then stops listening.
    #[test]
    fn concurrent_http_reads_of_one_block_request_it_once() {
        let (url, server) = serve_http_responses(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n".to_string(),
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-7/8\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabcdefgh".to_string(),
        ]);
        let source = HttpByteRangeSource::with_block_size(&url, 8).expect("source");
        let start = std::sync::Barrier::new(8);
        thread::scope(|scope| {
            for offset in 0..8u64 {
                let (source, start) = (&source, &start);
                scope.spawn(move || {
                    let mut byte = [0; 1];
                    start.wait();
                    source.read_at(offset, &mut byte).expect("byte of the block");
                    assert_eq!(byte[0], b"abcdefgh"[offset as usize]);
                });
            }
        });
        server.join().expect("the probe and one range request");
    }

    #[test]
    fn http_length_probe_does_not_wait_for_the_resource_body() {
        ensure_rustls_provider();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind HTTP fixture");
        let url = format!(
            "http://{}/cohort.bed",
            listener.local_addr().expect("address")
        );
        let (release_tx, release_rx) = mpsc::channel();
        let server = thread::spawn(move || {
            for head in [true, false] {
                let (mut socket, _) = listener.accept().expect("accept request");
                let mut request = BufReader::new(&mut socket);
                let mut line = String::new();
                loop {
                    line.clear();
                    assert!(request.read_line(&mut line).expect("read request") > 0);
                    if line == "\r\n" {
                        break;
                    }
                }
                let response = if head {
                    "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 8589934592\r\nConnection: close\r\n\r\n"
                };
                socket
                    .write_all(response.as_bytes())
                    .expect("write headers");
                if !head {
                    let _ = release_rx.recv_timeout(Duration::from_secs(5));
                }
            }
        });
        let (result_tx, result_rx) = mpsc::channel();
        let client = thread::spawn(move || {
            let client = Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .expect("client");
            let _ = result_tx.send(fetch_http_length(&client, &url));
        });
        let result = result_rx.recv_timeout(Duration::from_secs(2));
        let _ = release_tx.send(());
        server.join().expect("HTTP server");
        client.join().expect("HTTP client");
        assert_eq!(
            result
                .expect("metadata must return before the body arrives")
                .expect("length"),
            8_589_934_592
        );
    }

    fn should_skip_remote_test(err: &PipelineError) -> bool {
        matches!(err,
            PipelineError::Io(msg)
                if msg.contains("The service is currently unavailable")
                    || msg.contains("tcp connect error")
                    || msg.contains("cannot create the authentication headers")
                    || msg.contains("dns error")
        )
    }

    fn remote_source_or_skip(
        test_name: &str,
    ) -> Result<Option<RemoteByteRangeSource>, PipelineError> {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let result = RemoteByteRangeSource::new(PUBLIC_BUCKET, PUBLIC_REFERENCE_OBJECT);
            let _ = tx.send(result);
        });

        let result = match rx.recv_timeout(Duration::from_secs(20)) {
            Ok(result) => result,
            Err(_) => {
                eprintln!(
                    "Skipping {test_name}: timed out waiting for remote source initialization"
                );
                return Ok(None);
            }
        };

        match result {
            Ok(source) => Ok(Some(source)),
            Err(err) => {
                if should_skip_remote_test(&err) {
                    eprintln!("Skipping {test_name}: {err}");
                    Ok(None)
                } else {
                    Err(err)
                }
            }
        }
    }

    #[test]
    fn remote_pgen_fetch_size_tracks_matched_variant_density() {
        assert_eq!(remote_pgen_block_size(1, 1_000_000), 256 * 1024);
        assert_eq!(remote_pgen_block_size(2_000, 1_000_000), 2 * 1024 * 1024);
        assert_eq!(remote_pgen_block_size(10_000, 1_000_000), 8 * 1024 * 1024);
        assert_eq!(remote_pgen_block_size(10_000, 0), 256 * 1024);
    }

    /// Two uploads of one length differ in nothing but their marks, so a range of the second
    /// must not be joined to a range of the first.
    #[test]
    fn an_object_uploaded_again_while_it_is_read_is_refused() {
        for (first, second, replaced) in [
            ("Last-Modified: Tue, 01 Dec 2026 10:00:00 GMT", "Last-Modified: Tue, 01 Dec 2026 10:05:00 GMT", true),
            ("ETag: \"a\"", "ETag: \"b\"", true),
            ("ETag: \"a\"", "ETag: \"a\"", false),
            ("Server: plain", "Server: plain", false),
        ] {
            let range = |mark: &str, bytes: &str, body: &str| {
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {bytes}/8\r\nContent-Length: 4\r\n{mark}\r\nConnection: close\r\n\r\n{body}"
                )
            };
            let (url, server) = serve_http_responses(vec![
                "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n".to_string(),
                range(first, "0-3", "abcd"),
                range(second, "4-7", "EFGH"),
            ]);
            let source = HttpByteRangeSource::with_block_size(&url, 4).expect("source");
            let mut bytes = [0u8; 4];
            // One byte short of the block, whose end would fetch the next one ahead.
            source.read_at(0, &mut bytes[..3]).expect("the first range");
            let read = source.read_at(4, &mut bytes);
            server.join().expect("HTTP server");
            match read {
                Ok(()) => assert!(!replaced && &bytes == b"EFGH", "{first} then {second}"),
                Err(error) => assert!(replaced && error.to_string().contains("uploaded again"), "{error}"),
            }
        }
    }

    #[test]
    fn requester_pays_media_url_encodes_object_and_billing_project() {
        let url = requester_pays_media_url(
            "fc-aou-protected",
            "wgs/pgen/chr22/sample.pgen",
            "wb-amiable-carrot-1173",
        )
        .expect("requester-pays media URL should be valid");

        assert_eq!(url.scheme(), "https");
        assert_eq!(url.host_str(), Some("storage.googleapis.com"));
        assert_eq!(
            url.as_str(),
            "https://storage.googleapis.com/download/storage/v1/b/fc-aou-protected/o/\
wgs%2Fpgen%2Fchr22%2Fsample.pgen?alt=media&userProject=wb-amiable-carrot-1173"
        );
        assert!(
            url.query_pairs()
                .any(|(key, value)| { key == "userProject" && value == "wb-amiable-carrot-1173" })
        );
    }

    #[test]
    fn remote_reference_exposes_length_and_initial_bytes() -> Result<(), PipelineError> {
        let source =
            match remote_source_or_skip("remote_reference_exposes_length_and_initial_bytes")? {
                Some(source) => source,
                None => return Ok(()),
            };
        assert!(
            source.len() > 0,
            "Remote reference must report a non-zero length"
        );

        let mut buffer = vec![0u8; 4096];
        source.read_at(0, &mut buffer)?;
        assert!(
            buffer.iter().any(|&byte| byte != 0),
            "Expected streamed data to contain non-zero bytes"
        );

        Ok(())
    }

    #[test]
    fn remote_reference_streams_across_multiple_blocks() -> Result<(), PipelineError> {
        let source = match remote_source_or_skip("remote_reference_streams_across_multiple_blocks")?
        {
            Some(source) => source,
            None => return Ok(()),
        };
        let read_len = REMOTE_BLOCK_SIZE + 1024;
        let mut buffer = vec![0u8; read_len];
        source.read_at(0, &mut buffer)?;
        assert!(
            buffer.iter().any(|&byte| byte != 0),
            "Expected streamed range to contain remote data"
        );

        Ok(())
    }

    #[test]
    fn remote_reference_supports_boundary_reads() -> Result<(), PipelineError> {
        let source = match remote_source_or_skip("remote_reference_supports_boundary_reads")? {
            Some(source) => source,
            None => return Ok(()),
        };
        let len = source.len();
        assert!(len > REMOTE_BLOCK_SIZE as u64);

        let offset = REMOTE_BLOCK_SIZE as u64 - 256;
        let mut buffer = vec![0u8; 1024];
        source.read_at(offset, &mut buffer)?;
        assert!(
            buffer.iter().any(|&byte| byte != 0),
            "Expected boundary read to yield streamed data"
        );

        let tail_offset = len.saturating_sub(512);
        let mut tail_buffer = vec![0u8; (len - tail_offset) as usize];
        source.read_at(tail_offset, &mut tail_buffer)?;
        assert!(
            tail_buffer.iter().any(|&byte| byte != 0),
            "Expected trailing read to yield streamed data"
        );

        Ok(())
    }

    fn write_stub_adc_file(path: &Path) {
        const AUTHORIZED_USER: &str = r#"{
  "client_id": "test-client-id",
  "client_secret": "test-client-secret",
  "refresh_token": "test-refresh-token",
  "token_uri": "https://oauth2.googleapis.com/token",
  "type": "authorized_user"
}"#;
        std::fs::write(path, AUTHORIZED_USER).expect("failed to write stub ADC file");
    }

    #[test]
    fn load_adc_credentials_without_runtime_supports_storage_client() -> Result<(), PipelineError> {
        // ADC reads process-wide environment. Isolate the stub credentials
        // from parallel GCS tests and initialize them before any threads exist.
        const CHILD_MARKER: &str = "GNOMON_ADC_TEST_CHILD";
        if env::var_os(CHILD_MARKER).is_none() {
            let adc_file = NamedTempFile::new().expect("create ADC fixture");
            write_stub_adc_file(adc_file.path());
            let output = std::process::Command::new(
                std::env::current_exe().expect("test executable"),
            )
            .args([
                "--exact",
                "files::tests::load_adc_credentials_without_runtime_supports_storage_client",
                "--nocapture",
            ])
            .env(CHILD_MARKER, "1")
            .env("GOOGLE_APPLICATION_CREDENTIALS", adc_file.path())
            .output()
            .expect("run isolated ADC regression");
            assert!(
                output.status.success(),
                "ADC regression failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        assert!(tokio::runtime::Handle::try_current().is_err());
        let credentials = load_adc_credentials()?;
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|e| PipelineError::Io(format!("Failed to create test runtime: {e}")))?;
        let result = runtime.block_on(async move {
                StorageControl::builder()
                    .with_credentials(credentials)
                    .build()
                    .await
                    .map_err(|e| {
                        PipelineError::Io(format!(
                            "Failed to create Cloud Storage control client for test: {e}"
                        ))
                    })
            });
        runtime.shutdown_timeout(std::time::Duration::from_secs(1));

        result?;
        Ok(())
    }

    #[test]
    fn local_text_source_lines_match_read_until_at_every_buffer_size() {
        let texts: [&[u8]; 11] = [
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
            let mut file = NamedTempFile::new().expect("create fixture");
            file.write_all(text).expect("write fixture");
            let mut expected = Vec::new();
            let mut reader = BufReader::new(File::open(file.path()).expect("open fixture"));
            let mut line = Vec::new();
            while reader.read_until(b'\n', &mut line).expect("read fixture") > 0 {
                if line.last() == Some(&b'\n') {
                    line.pop();
                }
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                expected.push(std::mem::take(&mut line));
            }
            for capacity in 1..=64 {
                let mut source = LocalTextSource::with_capacity(
                    file.path(),
                    File::open(file.path()).expect("open fixture"),
                    text.len() as u64,
                    capacity,
                );
                let mut actual = Vec::new();
                while let Some(line) = source.next_line().expect("next line") {
                    actual.push(line.to_vec());
                }
                assert_eq!(
                    actual,
                    expected,
                    "{:?} at capacity {capacity}",
                    String::from_utf8_lossy(text)
                );
            }
            let mut source = open_text_source(file.path()).expect("open text source");
            let mut actual = Vec::new();
            while let Some(line) = source.next_line().expect("next line") {
                actual.push(line.to_vec());
            }
            assert_eq!(actual, expected, "{:?}", String::from_utf8_lossy(text));
        }
    }
}
