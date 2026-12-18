//! The one reader of VCF and BCF files, local or remote, for scoring, PCA and sex inference.
//!
//! [`VariantFile::open`] reads a file's header and stops at its first record. What follows is a
//! stream of inflated bytes ([`InflatedStream`]). [`VariantFile::for_each_run`] has several workers
//! take turns at it: each reads some BGZF blocks, inflates them, cuts whole records from them
//! ([`records`]) and works on those while they are in its caches. A caller that knows the
//! positions it needs calls [`VariantFile::seek`] first: with a `.tbi` or `.csi` index beside the
//! file, only the stretches that can hold records starting there are read, fetched and inflated,
//! and the caller sees a stream of whole records as before, with fewer of them.
//!
//! A damaged file is an error wherever it is met: a block whose checksum or length is wrong, a
//! file cut inside a block, and a BGZF file without the end-of-file block that every whole one
//! ends with, which is all that shows a cut between two blocks.

pub(crate) mod bgzf;
mod crc;
pub(crate) mod index;
pub(crate) mod object;
pub(crate) mod records;
pub(crate) mod stream;

use crate::assembly::GenomeBuild;
use crate::assembly::build_with_lengths;
use crate::files::{has_variant_extension, is_gcs_path, list_variant_paths};
use crate::pipeline_error::PipelineError;
use crate::score::types::parse_chromosome_label;
use crate::variant_header::{HeaderRead, read_bcf_header, read_vcf_header};
use crossbeam_channel::{Receiver, Sender, bounded};
use index::{Index, Place};
use object::Object;
use records::{Layout, bcf_header_len, check_end, complete_records, vcf_header_len};
use std::error::Error;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use stream::{Bytes, InflatedStream, Rest, Run};

type BoxError = Box<dyn Error + Send + Sync>;

/// Blocks inflated per rayon worker in one batch; a batch of plain text or gzip members reads as
/// many blocks' worth of bytes.
pub(crate) const BLOCKS_PER_WORKER: usize = 64;

/// Blocks in one run: few, so that what they inflate to stays in the worker's caches until it is
/// read, and enough that taking turns costs nothing beside them.
const BLOCKS_PER_RUN: usize = 32;
/// The least length of a run, in records of which the longest was left unfinished by a run. Each run
/// copies the one that it ends in.
const RECORDS_PER_RUN: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VariantFormat {
    Bcf,
    Vcf,
}

/// A VCF or BCF file open at its first record.
pub(crate) struct VariantFile {
    object: Arc<Object>,
    format: VariantFormat,
    header: noodles_vcf::Header,
    /// The file from where `text` ends.
    stream: InflatedStream,
    /// Inflated bytes read and not yet taken: at first, what the header's last block holds past
    /// the header.
    text: Bytes,
    /// Whether the file is compressed, in BGZF blocks unless `stream` finds that it is not.
    compressed: bool,
}

impl VariantFile {
    /// Opens the file or remote object at `path` and reads its header, whatever its name says of
    /// its format and compression. An error names the file.
    pub(crate) fn open(path: &Path) -> Result<Self, BoxError> {
        Self::read(Object::open(path)?)
    }

    /// Opens the file at `path`, or, when that is a directory or a prefix of Cloud Storage
    /// objects, the first of the VCF and BCF files it holds, with the paths of the others in the
    /// order they are read.
    pub(crate) fn open_parts(path: &Path) -> Result<(Self, Vec<PathBuf>), BoxError> {
        if !path.is_dir() && (!is_gcs_path(path) || has_variant_extension(path)) {
            let object = Object::open(path);
            // Cloud Storage holds no object of a name that is a prefix of others.
            if !(is_gcs_path(path) && matches!(object, Err(PipelineError::NotFound(_)))) {
                return Ok((Self::read(object?)?, Vec::new()));
            }
        }
        let mut parts = list_variant_paths(path)?.into_iter();
        let first = parts
            .next()
            .ok_or_else(|| format!("No VCF or BCF files found under '{}'", path.display()))?;
        Ok((Self::open(&first)?, parts.collect()))
    }

    fn read(object: Object) -> Result<Self, BoxError> {
        let object = Arc::new(object);
        let unread = |err: io::Error| format!("Reading '{}': {err}", object.path().display());
        let mut stream = InflatedStream::whole(Arc::clone(&object)).map_err(unread)?;
        let compressed = stream.is_bgzf();
        // Known at once here, and for a remote file once all of it is read.
        if compressed && object.is_local() {
            bgzf::refuse_cut_bgzf(&mut File::open(object.path())?, object.path())?;
        }
        let mut text = Bytes::default();
        let mut at_end = false;
        // The header is read a block at first and twice as many each time after, so past its end
        // it reads less than its own length and a block, and its scans total less than twice what
        // it reads.
        let mut blocks = 1usize;
        let most = rayon::current_num_threads().max(1) * BLOCKS_PER_WORKER;
        let (format, len) = loop {
            if let Some(found) = header_len(text.filled(), at_end) {
                break found;
            }
            at_end = !stream.fill(&mut text, blocks).map_err(unread)?;
            blocks = (2 * blocks).min(most);
        };
        let bytes = &text.filled()[..len];
        let header: io::Result<HeaderRead> = match format {
            VariantFormat::Vcf => read_vcf_header(&mut noodles_vcf::io::Reader::new(bytes)),
            VariantFormat::Bcf => read_bcf_header(&mut noodles_bcf::io::Reader::from(bytes)),
        };
        let header = header.map_err(unread)?.warned(object.path());
        text.consume(len);
        stream.release(&mut text, bgzf::MAX_DATA_LEN);
        Ok(Self {
            object,
            format,
            header,
            stream,
            text,
            compressed,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        self.object.path()
    }

    /// Whether the header lists the FORMAT field `key`.
    pub(crate) fn lists_format(&self, key: &str) -> bool {
        self.header.formats().contains_key(key)
    }

    pub(crate) fn header(&self) -> &noodles_vcf::Header {
        &self.header
    }

    pub(crate) fn sample_names(&self) -> impl ExactSizeIterator<Item = &String> {
        self.header.sample_names().iter()
    }

    /// The sequences the header lists, each with its length if that is given.
    pub(crate) fn contigs(&self) -> impl Iterator<Item = (&str, Option<usize>)> {
        self.header.contigs().iter().map(|(name, contig)| (name.as_str(), contig.length()))
    }

    /// The genome build that has the lengths the header gives its sequences.
    pub(crate) fn build(&self) -> Option<GenomeBuild> {
        build_with_lengths(self.contigs().filter_map(|(name, length)| {
            Some((parse_chromosome_label(name).ok()?, u32::try_from(length?).ok()?))
        }))
    }

    /// Reads on from here to the end of the file, a remote one ahead of the reader.
    pub(crate) fn scan(&mut self) {
        self.stream.read_ahead();
    }

    /// Reads on from here only what can hold a record starting at a wanted position, when an
    /// index beside the file says where that is. Gives the sequences that the index knows records of;
    /// without one, all of the file is still to be read. `positions` gives the 1-based positions wanted of
    /// the sequence it is given the name of, ascending.
    pub(crate) fn seek<'p>(&mut self, positions: impl Fn(&str) -> &'p [u32]) -> Option<Vec<String>> {
        let (index, stretches, sequences) = self.sought(positions)?;
        eprintln!(
            "> Reading {} stretches of '{}' by its index '{}': {:.1} of {:.1} MiB, besides the block each ends in.",
            stretches.len(),
            self.path().display(),
            index.display(),
            len_before_last_blocks(&stretches) as f64 / (1 << 20) as f64,
            self.object.len().unwrap_or(0) as f64 / (1 << 20) as f64,
        );
        self.read_only(stretches);
        Some(sequences)
    }

    /// Reads on from here only `stretches` of the file, which ascend with no two in one block, and
    /// lie between places that [`Self::for_each_run`] gave or an index gives.
    pub(crate) fn read_only(&mut self, stretches: Vec<Range<Place>>) {
        self.stream = InflatedStream::stretches(Arc::clone(&self.object), stretches, self.compressed);
        self.text.clear();
    }

    /// The place where the file ends.
    pub(crate) fn end(&self) -> Place {
        Place {
            block: self.object.len().unwrap_or(u64::MAX),
            within: 0,
        }
    }

    /// Gives `take` what `work` makes of what is left to read, a run of whole records at a time, in the
    /// order of the file. `work` runs on several threads at once. Beside the records it is given what
    /// gives the place of a byte of them, unless the file cannot be read again from there. What is
    /// wrong with the file is told after all that comes ahead of it was taken.
    pub(crate) fn for_each_run<T: Send>(
        &mut self,
        work: impl Fn(Layout<'_>, &[u8], &dyn Fn(usize) -> Option<Place>) -> T + Sync,
        mut take: impl FnMut(T) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let path = self.path().to_path_buf();
        let failed = |err: io::Error| PipelineError::Io(format!("'{}': {err}", path.display()));
        let samples = self.sample_names().len();
        let (compressed, seekable) = (self.compressed, self.object.serves_ranges());
        let place = |run: &Run, offset: usize| {
            let (block, within) = run.place(offset).filter(|_| seekable)?;
            // Text is one block from the start of the file on.
            Some(if compressed { Place { block, within: within as usize } } else { Place { block: block + within, within: 0 } })
        };
        let threads = rayon::current_num_threads().max(1);
        let layout = layout_of(self.format, &self.header);
        let (first, before) = bounded(1);
        // There is room for it, and the other end is open.
        let _ = first.send(self.stream.rest(&self.text));
        self.text.clear();
        let turns = Mutex::new(Turns { stream: &mut self.stream, before, over: false });
        let longest = AtomicUsize::new(0);
        // As many runs may be ahead of the one that is taken, whose own workers wait for nothing.
        let (promise, promised) = bounded::<Receiver<Worked<T>>>(2 * threads);
        let worker = |promise: Sender<Receiver<Worked<T>>>| {
            let mut run = Run::new();
            loop {
                let blocks = BLOCKS_PER_RUN.max(RECORDS_PER_RUN * longest.load(Ordering::Relaxed) / bgzf::MAX_DATA_LEN);
                let Some(turn) = turns.lock().unwrap_or_else(PoisonError::into_inner).next(&mut run, blocks, &promise) else {
                    return;
                };
                // Nobody waits for a run whose turn is held, so all of it is inflated first, and then
                // the next one learns where its records begin.
                let inflated = run.inflate();
                let Ok(rest) = turn.before.recv() else {
                    return;
                };
                run.follow(rest);
                let (ends, fault) = match turn.more.and_then(|more| inflated.map(|()| more)) {
                    Ok(more) => (!more, None),
                    Err(err) => (false, Some(err)),
                };
                let (mut whole, broken) = complete_records(layout, run.text(), ends);
                let fault = match fault {
                    None if ends || broken => check_end(layout, run.text(), whole, broken, samples).err(),
                    fault => fault,
                };
                if fault.is_some() {
                    // A last line that is cut is no record.
                    (whole, _) = complete_records(layout, run.text(), false);
                }
                let last = ends || broken || fault.is_some();
                if !last {
                    longest.fetch_max(run.text().len() - whole, Ordering::Relaxed);
                    let _ = turn.after.send(run.rest(whole));
                }
                let worked = (whole > 0).then(|| work(layout, &run.text()[..whole], &|offset| place(&run, offset)));
                let _ = turn.worked.send(Worked { worked, fault });
                if last {
                    return;
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let promise = promise.clone();
                scope.spawn(|| worker(promise));
            }
            drop(promise);
            for run in promised {
                // A worker breaks its promise by a panic, which the scope passes on.
                let Ok(Worked { worked, fault }) = run.recv() else {
                    break;
                };
                worked.map_or(Ok(()), &mut take)?;
                fault.map_or(Ok(()), |fault| Err(failed(fault)))?;
            }
            Ok(())
        })
    }

    /// The index to read the file through, with the stretches and the sequences it gives, unless reading the
    /// whole file is as good: it is not indexed, it is at hand already, or most of it is wanted. An
    /// index that cannot be used is reported, since the run is then slower than its user expects.
    fn sought<'p>(&self, positions: impl Fn(&str) -> &'p [u32]) -> Option<(PathBuf, Vec<Range<Place>>, Vec<String>)> {
        let len = self.object.len()?;
        if !self.stream.is_bgzf() || !self.object.serves_ranges() || self.object.is_held() {
            return None;
        }
        let (path, index) = Index::beside(self.path(), self.format)?;
        let index = match index.and_then(|index| Ok((index.covers(&self.object)?, index))) {
            Ok((true, index)) => index,
            Ok((false, _)) => {
                eprintln!(
                    "> WARNING: the index '{}' is not of '{}' as it is now, so the whole file is read. Index it again to read only what is needed.",
                    path.display(),
                    self.path().display()
                );
                return None;
            }
            Err(err) => {
                eprintln!(
                    "> WARNING: the index '{}' cannot be read ({err}), so the whole of '{}' is.",
                    path.display(),
                    self.path().display()
                );
                return None;
            }
        };
        let contigs = self.header.string_maps().contigs();
        let stretches = index.stretches(|number| contigs.get_index(number), positions);
        // Reading all of a file checks all of it, which is worth a twentieth of the work.
        (len_before_last_blocks(&stretches) < len / 20 * 19)
            .then(|| (path, stretches, index.sequences(|number| contigs.get_index(number))))
    }
}

/// What the workers of [`VariantFile::for_each_run`] take turns at.
struct Turns<'f> {
    stream: &'f mut InflatedStream,
    /// Gives what the last run taken leaves over.
    before: Receiver<Rest>,
    /// Whether the last run is taken.
    over: bool,
}

/// One run's place in the file.
struct Turn<T> {
    /// Whether another run follows it, unless reading it failed.
    more: io::Result<bool>,
    before: Receiver<Rest>,
    after: Sender<Rest>,
    worked: Sender<Worked<T>>,
}

/// What a worker makes of a run: of its whole records, if there are some, and what is wrong after them.
struct Worked<T> {
    worked: Option<T>,
    fault: Option<io::Error>,
}

impl Turns<'_> {
    /// Takes the next `run` of `blocks` and promises what comes of it, unless there is none or nobody
    /// waits for more.
    fn next<T>(&mut self, run: &mut Run, blocks: usize, promise: &Sender<Receiver<Worked<T>>>) -> Option<Turn<T>> {
        if self.over {
            return None;
        }
        let more = self.stream.take(run, blocks);
        self.over = !matches!(more, Ok(true));
        let (after, before) = bounded(1);
        let before = std::mem::replace(&mut self.before, before);
        let (worked, promised) = bounded(1);
        promise.send(promised).ok()?;
        Some(Turn { more, before, after, worked })
    }
}

/// The compressed bytes that `stretches` take ahead of the block each ends in, whose length is
/// known only once it is read.
fn len_before_last_blocks(stretches: &[Range<Place>]) -> u64 {
    stretches.iter().map(|stretch| stretch.end.block - stretch.start.block).sum()
}

fn layout_of(format: VariantFormat, header: &noodles_vcf::Header) -> Layout<'_> {
    match format {
        VariantFormat::Vcf => Layout::Vcf,
        VariantFormat::Bcf => Layout::Bcf(header),
    }
}

/// The format and length of the header that `bytes` start with, or `None` while more input could
/// still complete it.
fn header_len(bytes: &[u8], at_end: bool) -> Option<(VariantFormat, usize)> {
    if bytes.len() < 3 && !at_end {
        return None;
    }
    if bytes.starts_with(b"BCF") {
        return bcf_header_len(bytes, at_end).map(|len| (VariantFormat::Bcf, len));
    }
    vcf_header_len(bytes, at_end).map(|len| (VariantFormat::Vcf, len))
}

/// An error unless every file of a set lists the samples of its first, in the same order: the
/// values of one column are taken as one person's in all of them.
pub(crate) fn check_same_samples(first: &[String], file: &VariantFile) -> io::Result<()> {
    let names = file.sample_names();
    if names.len() == first.len() && names.zip(first).all(|(name, expected)| name == expected) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "'{}' does not list the samples of the first file, in its order",
            file.path().display()
        ),
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use index::tests::index_vcf;
    use std::io::{BufRead, BufReader, Write};
    use std::sync::Mutex;

    /// A request's path, and the first and last byte of the range it asks for.
    pub(crate) type Request = (String, Option<(usize, usize)>);

    /// A web server of `files` by path, which logs each request. Without `ranges` it sends every
    /// file whole.
    pub(crate) fn serve(files: Vec<(&'static str, Vec<u8>)>, ranges: bool) -> (String, Arc<Mutex<Vec<Request>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = format!("http://{}", listener.local_addr().expect("address"));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let files = Arc::new(files);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (files, log) = (Arc::clone(&files), Arc::clone(&log));
                std::thread::spawn(move || {
                    let mut writer = stream.try_clone().expect("clone");
                    let mut lines = BufReader::new(stream).lines();
                    while let Some(Ok(request)) = lines.next() {
                        let path = request.split(' ').nth(1).unwrap_or_default().to_string();
                        let asks_length = request.starts_with("HEAD ");
                        let mut range = None;
                        while let Some(Ok(line)) = lines.next()
                            && !line.is_empty()
                        {
                            if let Some(asked) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                                range = asked.split_once('-').map(|(start, end)| {
                                    (start.parse::<usize>().expect("start"), end.parse::<usize>().expect("end"))
                                });
                            }
                        }
                        log.lock().expect("log").push((path.clone(), range));
                        let file = files.iter().find(|(name, _)| *name == path).map(|(_, bytes)| bytes);
                        let (head, body) = match (file, range) {
                            (None, _) => ("404 Not Found".to_string(), &[][..]),
                            (Some(file), Some((start, end))) if ranges => {
                                let end = end.min(file.len() - 1);
                                (
                                    format!("206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}", file.len()),
                                    &file[start..=end],
                                )
                            }
                            (Some(file), _) => ("200 OK".to_string(), &file[..]),
                        };
                        let head = format!("HTTP/1.1 {head}\r\nContent-Length: {}\r\n\r\n", body.len());
                        let body = if asks_length { &[][..] } else { body };
                        if writer.write_all(head.as_bytes()).and_then(|()| writer.write_all(body)).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (address, requests)
    }

    /// A VCF of `records` records, one every 1,000 bases, whose lines do not compress to nothing.
    fn vcf(records: u32) -> String {
        let mut text = String::from(
            "##fileformat=VCFv4.2\n##contig=<ID=chr7>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        );
        let mut noise = 1u64;
        for record in 0..records {
            text.push_str(&format!("chr7\t{}\t.\tA\tG\t.\t.\t", 1_000 * (record + 1)));
            for _ in 0..8 {
                noise = noise.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                text.push_str(&format!("{noise:016x}"));
            }
            text.push('\n');
        }
        text
    }

    /// The rest of `file` as text.
    fn rest(file: &mut VariantFile) -> String {
        let VariantFile { stream, text, .. } = file;
        while stream.fill(text, 7).expect("fill") {}
        String::from_utf8(text.filled().to_vec()).expect("text")
    }

    fn records(text: &str) -> &str {
        &text[text.find("chr7\t").expect("a record")..]
    }

    /// Reading three of 40,000 records of a remote file takes a request for its header, one for
    /// its index, one to see that the index is of this file, and one for each stretch.
    #[test]
    fn a_remote_file_is_read_through_its_index_in_few_requests() {
        let text = vcf(40_000);
        let block_len = 60_000;
        let file = bgzf::compress(text.as_bytes(), block_len);
        let index = index_vcf(&text, &file, block_len, None);
        let len = file.len();
        let (address, requests) = serve(vec![("/calls.vcf.gz", file), ("/calls.vcf.gz.tbi", index)], true);
        let path = PathBuf::from(format!("{address}/calls.vcf.gz"));
        let mut remote = VariantFile::open(&path).expect("open");
        assert_eq!(requests.lock().expect("log").len(), 1, "the header takes one request");
        let wanted = [9_000_000, 21_000_000, 33_000_000];
        assert_eq!(remote.seek(|name| if name == "chr7" { &wanted } else { &[] }), Some(vec!["chr7".to_string()]));
        let read = rest(&mut remote);
        for position in wanted {
            assert_eq!(read.matches(&format!("chr7\t{position}\t")).count(), 1, "{position}");
        }
        let log = requests.lock().expect("log").clone();
        assert_eq!(log.len(), 6, "{log:?}");
        let asked: usize = log.iter().filter_map(|(_, range)| *range).skip(2).map(|(start, end)| end + 1 - start).sum();
        assert!(asked * 10 < len, "{asked} of {len} bytes: {log:?}");
        // Every line read is a whole line of the file.
        let lines: std::collections::HashSet<&str> = records(&text).lines().collect();
        assert!(read.ends_with('\n') && read.lines().all(|line| lines.contains(line)));
    }

    /// A file the opening request gives whole is not asked for again, nor its index; one without
    /// an index, or on a server that sends only whole files, is read whole.
    #[test]
    fn a_remote_file_without_a_usable_index_is_read_whole() {
        let small = vcf(100);
        let large = vcf(20_000);
        let files = || {
            vec![
                ("/small.vcf.gz", bgzf::compress(small.as_bytes(), 60_000)),
                ("/large.vcf.gz", bgzf::compress(large.as_bytes(), 60_000)),
                ("/large.vcf", large.clone().into_bytes()),
            ]
        };
        for ranges in [true, false] {
            let (address, requests) = serve(files(), ranges);
            for (name, text) in [("small.vcf.gz", &small), ("large.vcf.gz", &large), ("large.vcf", &large)] {
                requests.lock().expect("log").clear();
                let mut file = VariantFile::open(&PathBuf::from(format!("{address}/{name}"))).expect("open");
                assert_eq!(file.seek(|_| &[5_000]), None);
                file.scan();
                assert_eq!(rest(&mut file), records(text), "{name}, ranges: {ranges}");
                let log = requests.lock().expect("log").clone();
                match (name, ranges) {
                    ("small.vcf.gz", true) => assert_eq!(log.len(), 1, "{log:?}"),
                    // One asks for a range and is refused it, one streams.
                    (_, false) => assert_eq!(log.len(), 2, "{log:?}"),
                    _ => assert!(log.iter().all(|(_, range)| range.is_some()), "{log:?}"),
                }
            }
        }
        let (address, _) = serve(files(), true);
        assert!(VariantFile::open(&PathBuf::from(format!("{address}/absent.vcf.gz"))).is_err());
    }

    /// A file that ends between two blocks, or inside the header of one, is an error and not a
    /// shorter file: on this machine, on a server that gives ranges and on one that does not, whether
    /// the request that opens it gives all of it or not.
    #[test]
    fn a_file_cut_between_two_blocks_is_an_error() {
        let read = |path: &Path| -> Result<usize, String> {
            let open = || {
                let mut file = VariantFile::open(path).map_err(|err| err.to_string())?;
                file.scan();
                Ok::<_, String>(file)
            };
            let mut worked = 0;
            let through = open()?.for_each_run(|_, records, _| records.len(), |len| {
                worked += len;
                Ok(())
            });
            let VariantFile { mut stream, mut text, .. } = open()?;
            let filled = loop {
                match stream.fill(&mut text, 7) {
                    Ok(true) => {}
                    Ok(false) => break Ok(text.filled().len()),
                    Err(err) => break Err(err.to_string()),
                }
            };
            assert_eq!(filled.is_ok(), through.is_ok());
            through.map_err(|err| err.to_string())?;
            assert_eq!(filled, Ok(worked));
            filled
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("calls.vcf.gz");
        for text in [vcf(100), vcf(20_000)] {
            let whole = bgzf::compress(text.as_bytes(), 60_000);
            let last = whole.len() - bgzf::EOF_BLOCK.len();
            for end in [whole.len(), last, last + 1, last + 17] {
                let file = whole[..end].to_vec();
                std::fs::write(&path, &file).expect("write");
                let remote = [true, false].map(|ranges| {
                    let (address, _) = serve(vec![("/calls.vcf.gz", file.clone())], ranges);
                    PathBuf::from(format!("{address}/calls.vcf.gz"))
                });
                for path in std::iter::once(&path).chain(&remote) {
                    let given = read(path);
                    if end == whole.len() {
                        assert_eq!(given.expect("a whole file"), records(&text).len());
                    } else {
                        let refused = given.expect_err("a cut file");
                        assert!(end > last || refused.contains("truncated"), "{end} of {}: {refused}", whole.len());
                    }
                }
            }
        }
    }

    /// Every record comes once and in order in runs that several threads work on, and one alone, and
    /// each place leads back to its record. A damaged block far into the file is told after the records
    /// ahead of it, and what `take` refuses ends the pass.
    #[test]
    fn runs_come_in_the_order_of_the_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = vcf(60_000);
        let blocks = bgzf::compress(text.as_bytes(), 60_000);
        let mut damaged = blocks.clone();
        let at = damaged.len() - 200_000;
        damaged[at] ^= 1;
        for (name, bytes, whole) in [("calls.vcf", text.as_bytes(), true), ("calls.vcf.gz", &blocks[..], true), ("damaged.vcf.gz", &damaged[..], false)] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("write");
            for threads in [1, 3] {
                let (mut read, mut runs, mut starts) = (String::new(), 0, Vec::new());
                let mut file = VariantFile::open(&path).expect("open");
                file.scan();
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool");
                let work = |_: Layout<'_>, records: &[u8], place: &dyn Fn(usize) -> Option<Place>| {
                    let records = String::from_utf8(records.to_vec()).expect("text");
                    let last = records[..records.len() - 1].rfind('\n').map_or(0, |end| end + 1);
                    (place(0), last, place(last), records)
                };
                let (file, read_through) = pool.install(|| {
                    let done = file.for_each_run(work, |(first, last, place, records)| {
                        runs += 1;
                        for (offset, place) in [(0, first), (last, place)] {
                            let line = records[offset..].lines().next().expect("a record");
                            assert!(place.is_some(), "{name}, {threads} threads: no place for {line}");
                            starts.extend(place.map(|place| (place, line.to_string())));
                        }
                        read.push_str(&records);
                        Ok(())
                    });
                    (file, done)
                });
                assert!(runs > 2, "{name}: {runs} runs");
                if whole {
                    read_through.expect("a whole file");
                    assert!(read == records(&text), "{name}, {threads} threads");
                } else {
                    assert!(read_through.expect_err("a damaged file").to_string().contains(name));
                    assert!(read.len() + 1_000_000 > records(&text).len() && records(&text).starts_with(&read), "{name}, {threads} threads");
                    continue;
                }
                let mut again = VariantFile::open(&path).expect("open");
                let mut taken = 0;
                let refused = again.for_each_run(|_, _, _| (), |()| {
                    taken += 1;
                    if taken == 2 { Err(PipelineError::Compute("enough".to_string())) } else { Ok(()) }
                });
                assert!(refused.expect_err("refused").to_string().contains("enough") && taken == 2);
                for (place, line) in starts {
                    let end = file.end();
                    let mut again = VariantFile::open(&path).expect("open");
                    again.read_only(vec![place..end]);
                    again.stream.fill(&mut again.text, 2).expect("fill");
                    assert!(again.text.filled().starts_with(line.as_bytes()), "{name}: {line}");
                }
            }
        }
    }

    /// What a file holds says what it is, not its name.
    #[test]
    fn a_file_is_read_by_what_it_holds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = vcf(50);
        for (name, bytes) in [
            ("text.vcf.gz", text.clone().into_bytes()),
            ("blocks.vcf", bgzf::compress(text.as_bytes(), 500)),
            ("blocks.bcf", bgzf::compress(text.as_bytes(), 1)),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("write");
            let mut file = VariantFile::open(&path).expect("open");
            assert_eq!(file.format, VariantFormat::Vcf, "{name}");
            file.scan();
            assert_eq!(rest(&mut file), records(&text), "{name}");
        }
    }

    /// A file whose header cannot be read is refused by its name, which matters among the parts of
    /// a directory. Of a local one it is known at once that its end is missing, of a remote one
    /// here because the header is all it holds.
    #[test]
    fn a_file_without_a_whole_header_is_refused_by_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut damaged = bgzf::compress(vcf(50).as_bytes(), 60_000);
        damaged[40] ^= 1;
        let mut cut = bgzf::compress(vcf(0).as_bytes(), 60_000);
        cut.truncate(cut.len() - bgzf::EOF_BLOCK.len());
        let (address, _) = serve(vec![("/cut.vcf.gz", cut.clone())], true);
        let mut paths = vec![PathBuf::from(format!("{address}/cut.vcf.gz"))];
        for (name, bytes) in [("empty.vcf", Vec::new()), ("damaged.vcf.gz", damaged), ("cut.vcf.gz", cut)] {
            paths.push(dir.path().join(name));
            std::fs::write(paths.last().expect("a path"), bytes).expect("write");
        }
        for path in paths {
            let refused = VariantFile::open(&path).err().expect("no header").to_string();
            assert_eq!(refused.matches(&path.display().to_string()).count(), 1, "{refused}");
            assert!(!path.ends_with("cut.vcf.gz") || refused.contains("truncated"), "{refused}");
        }
    }
}
