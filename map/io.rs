use std::collections::{HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::str;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bcf_genotypes::{Allele, GenotypeSeries, MalformedSamples};
use crate::adapt_plink2::{
    GenomeBuild, PvarRowRun, VirtualPlink19, open_virtual_plink19_and_pvar_rows_from_paths,
    open_virtual_plink19_from_paths,
};
use crate::map::fit::{HwePcaModel, LdWeights, VariantBlockSource, for_each_packed_masked_code};
use crate::map::project::ProjectionResult;
use crate::map::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use crate::pipeline_error::PipelineError;
use crate::score::site::{DATA_FIELDS, UNSEEN, trimmed, unseen_allele};
use crate::shared::files::{
    BedSource, PGEN_NEEDS_BUILD, ReadMetrics, TextSource, VariantCompression, VariantFormat,
    VariantSource, list_variant_paths, open_bed_source, open_text_source, open_variant_source,
};
use memmap2::{MmapMut, MmapOptions};
use noodles_bcf::Record as BcfRecord;
use noodles_bcf::io::Reader as BcfReader;
use noodles_bgzf::io::Reader as BgzfReader;
use noodles_vcf::io::Reader as VcfReader;
use noodles_vcf::{
    self as vcf, Record as VcfRecord,
    variant::record::AlternateBases,
    variant::record::samples::{
        keys::key,
        series::{self, Value as SeriesValue, value::Array as SeriesArray},
    },
};
use rayon::prelude::*;
use serde::Serialize;
use thiserror::Error;

const PLINK_HEADER_LEN: u64 = 3;

type DynBcfReader = BcfReader<Box<dyn Read + Send>>;
type DynVcfReader = VcfReader<Box<dyn BufRead + Send>>;

enum VariantStreamReader {
    Bcf(DynBcfReader),
    Vcf(DynVcfReader),
}

impl VariantStreamReader {
    /// Reads the header, saying so on stderr when a reserved key's declaration
    /// had to be read past (see `crate::variant_header`).
    fn read_header(&mut self, path: &Path) -> io::Result<vcf::Header> {
        let read = match self {
            Self::Bcf(reader) => crate::variant_header::read_bcf_header(reader)?,
            Self::Vcf(reader) => crate::variant_header::read_vcf_header(reader)?,
        };
        Ok(read.warned(path))
    }

}

#[derive(Debug, Error)]
pub enum PlinkIoError {
    #[error("pipeline I/O error: {0}")]
    Pipeline(#[from] PipelineError),
    #[error("invalid PLINK .bed header: {0}")]
    InvalidHeader(String),
    #[error("unexpected end of .bed payload (expected {expected} bytes, found {actual})")]
    TruncatedBed { expected: u64, actual: u64 },
    #[error("malformed record in {path} at line {line}: {message}")]
    MalformedRecord {
        path: String,
        line: usize,
        message: String,
    },
    #[error("{path} is not valid UTF-8: {source}")]
    Utf8 {
        path: String,
        #[source]
        source: str::Utf8Error,
    },
}

#[derive(Debug, Error)]
pub enum VariantIoError {
    #[error("pipeline I/O error: {0}")]
    Pipeline(#[from] PipelineError),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Variant dataset is missing sample names")]
    MissingSamples,
    #[error("Variant dataset contains no variant records")]
    NoVariants,
    #[error("Variant decode error: {0}")]
    Decode(String),
    #[error(
        "variants are not position-sorted within chromosome {chromosome}: record {record} has position {position} after position {previous_position}"
    )]
    Unsorted {
        chromosome: String,
        previous_position: u64,
        position: u64,
        record: usize,
    },
    #[error("Variant stream header did not match initial header when reopening")]
    HeaderMismatch,
    #[error("unexpected end of variant stream (expected {expected} variants, read {actual})")]
    UnexpectedEof { expected: usize, actual: usize },
}

#[derive(Debug, Error)]
pub enum GenotypeIoError {
    #[error(transparent)]
    Plink(#[from] PlinkIoError),
    #[error(transparent)]
    Variant(#[from] VariantIoError),
}

#[derive(Debug, Error)]
pub enum DatasetOutputError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("{0}")]
    InvalidState(String),
}

#[derive(Clone, Debug)]
pub struct SampleRecord {
    pub family_id: String,
    pub individual_id: String,
    pub paternal_id: String,
    pub maternal_id: String,
    pub sex: String,
    pub phenotype: String,
}

#[derive(Debug)]
pub enum GenotypeDataset {
    Plink(PlinkDataset),
    Variants(VcfLikeDataset),
    Pgen(PgenDataset),
}

#[derive(Clone, Debug)]
pub struct OrderedSelectionPlan {
    pub indices: Vec<usize>,
    pub match_kinds: Vec<MatchKind>,
    /// Whether `indices` count the VCF and BCF records without an ALT, one each.
    counts_reference_records: bool,
}

impl OrderedSelectionPlan {
    pub fn new(indices: Vec<usize>, match_kinds: Vec<MatchKind>) -> Self {
        Self {
            indices,
            match_kinds,
            counts_reference_records: false,
        }
    }

    /// The plan of what [`GenotypeDataset::select_variants_by_keys`] selected, whose
    /// indices count records without an ALT.
    pub fn of_model_variants(selection: VariantSelection) -> Self {
        Self {
            indices: selection.indices,
            match_kinds: selection.match_kinds,
            counts_reference_records: true,
        }
    }
}

#[derive(Clone, Debug)]
pub enum SelectionPlan {
    All,
    ByIndices(Vec<usize>),
    Ordered(OrderedSelectionPlan),
    ByKeys(Arc<VariantFilter>),
}

#[derive(Clone, Debug, Default)]
pub struct SelectionOutcome {
    pub matched_keys: Vec<VariantKey>,
    pub missing_keys: Vec<VariantKey>,
    pub requested_unique: usize,
}

fn selected_model_key(
    match_kind: MatchKind,
    requested_key: &VariantKey,
    observed_key: VariantKey,
) -> VariantKey {
    match match_kind {
        MatchKind::Wildcard => observed_key,
        MatchKind::Exact | MatchKind::Swap => requested_key.clone(),
    }
}

impl GenotypeDataset {
    pub fn open<P: AsRef<Path>>(
        path: P,
        genome_build: Option<GenomeBuild>,
    ) -> Result<Self, GenotypeIoError> {
        Self::open_reading(path.as_ref(), genome_build, false).map(|(dataset, _)| dataset)
    }

    /// [`GenotypeDataset::open`], with the chromosome and position of every row of a
    /// PGEN's virtual `.bim`, read from its `.pvar` in the pass that reads the variant
    /// plan. Other formats give no rows.
    pub(crate) fn open_with_pvar_rows<P: AsRef<Path>>(
        path: P,
        genome_build: Option<GenomeBuild>,
    ) -> Result<(Self, Vec<PvarRowRun>), GenotypeIoError> {
        Self::open_reading(path.as_ref(), genome_build, true)
    }

    fn open_reading(
        path: &Path,
        genome_build: Option<GenomeBuild>,
        pvar_rows: bool,
    ) -> Result<(Self, Vec<PvarRowRun>), GenotypeIoError> {
        // A bare prefix names the fileset whose member exists, PLINK 1 or PLINK 2.
        let resolved = resolve_fileset_prefix(path);
        let path = resolved.as_deref().unwrap_or(path);
        if is_pgen_path(path) {
            let genome_build = genome_build.ok_or_else(|| {
                PlinkIoError::Pipeline(PipelineError::Io(PGEN_NEEDS_BUILD.to_string()))
            })?;
            let (dataset, rows) = PgenDataset::open_reading(path, genome_build, pvar_rows)?;
            return Ok((Self::Pgen(dataset), rows));
        }
        let dataset = if guess_is_variant_dataset(path) {
            Self::Variants(VcfLikeDataset::open(path)?)
        } else {
            Self::Plink(PlinkDataset::open(path)?)
        };
        Ok((dataset, Vec::new()))
    }

    pub fn samples(&self) -> &[SampleRecord] {
        match self {
            Self::Plink(dataset) => dataset.samples(),
            Self::Variants(dataset) => dataset.samples(),
            Self::Pgen(dataset) => dataset.samples(),
        }
    }

    pub fn n_samples(&self) -> usize {
        match self {
            Self::Plink(dataset) => dataset.n_samples(),
            Self::Variants(dataset) => dataset.n_samples(),
            Self::Pgen(dataset) => dataset.n_samples(),
        }
    }

    pub fn n_variants(&self) -> usize {
        match self {
            Self::Plink(dataset) => dataset.n_variants(),
            Self::Variants(dataset) => dataset.n_variants(),
            Self::Pgen(dataset) => dataset.n_variants(),
        }
    }

    pub fn variant_count_hint(&self) -> Option<usize> {
        match self {
            Self::Plink(dataset) => Some(dataset.n_variants()),
            Self::Variants(dataset) => dataset.variant_count_hint(),
            Self::Pgen(dataset) => Some(dataset.n_variants()),
        }
    }

    pub fn block_source(&self) -> Result<DatasetBlockSource, GenotypeIoError> {
        self.block_source_with_plan(SelectionPlan::All)
    }

    pub fn block_source_with_selection(
        &self,
        selection: Option<&[usize]>,
    ) -> Result<DatasetBlockSource, GenotypeIoError> {
        let plan = match selection {
            Some(indices) => SelectionPlan::ByIndices(indices.to_vec()),
            None => SelectionPlan::All,
        };
        self.block_source_with_plan(plan)
    }

    pub fn block_source_with_plan(
        &self,
        plan: SelectionPlan,
    ) -> Result<DatasetBlockSource, GenotypeIoError> {
        match (self, plan) {
            (Self::Plink(dataset), SelectionPlan::All) => {
                Ok(DatasetBlockSource::Plink(dataset.block_source()))
            }
            (Self::Plink(dataset), SelectionPlan::ByIndices(indices)) => Ok(
                DatasetBlockSource::Plink(dataset.block_source_with_selection(Some(indices), None)),
            ),
            (Self::Plink(dataset), SelectionPlan::Ordered(selection)) => Ok(
                DatasetBlockSource::Plink(dataset.block_source_with_selection(
                    Some(selection.indices),
                    Some(selection.match_kinds),
                )),
            ),
            (Self::Plink(dataset), SelectionPlan::ByKeys(filter)) => {
                let selection = dataset
                    .select_variants(filter.as_ref())
                    .map_err(GenotypeIoError::from)?;
                Ok(DatasetBlockSource::Plink(
                    dataset.block_source_with_selection(
                        Some(selection.indices),
                        Some(selection.match_kinds),
                    ),
                ))
            }
            (Self::Variants(dataset), plan) => Ok(DatasetBlockSource::Variants(
                dataset.block_source_with_plan(plan)?,
            )),
            (Self::Pgen(dataset), SelectionPlan::All) => {
                Ok(DatasetBlockSource::Plink(dataset.block_source()))
            }
            (Self::Pgen(dataset), SelectionPlan::ByIndices(indices)) => Ok(
                DatasetBlockSource::Plink(dataset.block_source_with_selection(Some(indices), None)),
            ),
            (Self::Pgen(dataset), SelectionPlan::Ordered(selection)) => Ok(
                DatasetBlockSource::Plink(dataset.block_source_with_selection(
                    Some(selection.indices),
                    Some(selection.match_kinds),
                )),
            ),
            (Self::Pgen(dataset), SelectionPlan::ByKeys(filter)) => {
                let selection = dataset
                    .select_variants(filter.as_ref())
                    .map_err(GenotypeIoError::from)?;
                Ok(DatasetBlockSource::Plink(
                    dataset.block_source_with_selection(
                        Some(selection.indices),
                        Some(selection.match_kinds),
                    ),
                ))
            }
        }
    }

    pub fn select_variants(
        &self,
        filter: &VariantFilter,
    ) -> Result<VariantSelection, GenotypeIoError> {
        match self {
            Self::Plink(dataset) => dataset
                .select_variants(filter)
                .map_err(GenotypeIoError::from),
            Self::Variants(dataset) => dataset
                .select_variants(filter)
                .map_err(GenotypeIoError::from),
            Self::Pgen(dataset) => dataset
                .select_variants(filter)
                .map_err(GenotypeIoError::from),
        }
    }

    pub fn select_variants_by_keys(
        &self,
        keys: &[VariantKey],
    ) -> Result<VariantSelection, GenotypeIoError> {
        match self {
            Self::Plink(dataset) => dataset
                .select_variants_by_keys(keys)
                .map_err(GenotypeIoError::from),
            Self::Pgen(dataset) => dataset
                .select_variants_by_keys(keys)
                .map_err(GenotypeIoError::from),
            Self::Variants(dataset) => dataset
                .select_variants_by_keys(keys)
                .map_err(GenotypeIoError::from),
        }
    }

    pub fn data_path(&self) -> &Path {
        match self {
            Self::Plink(dataset) => dataset.bed_path(),
            Self::Variants(dataset) => dataset.input_path(),
            Self::Pgen(dataset) => dataset.pgen_path(),
        }
    }

    pub fn output_path(&self, filename: &str) -> PathBuf {
        match self {
            Self::Plink(dataset) => dataset.output_path(filename),
            Self::Variants(dataset) => dataset.output_path(filename),
            Self::Pgen(dataset) => dataset.output_path(filename),
        }
    }

    pub fn variant_keys_for_plan(
        &self,
        plan: &SelectionPlan,
    ) -> Result<Vec<VariantKey>, GenotypeIoError> {
        match (self, plan) {
            (Self::Plink(dataset), SelectionPlan::All) => Ok(dataset.variant_keys_all()?),
            (Self::Plink(dataset), SelectionPlan::ByIndices(indices)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(indices.len());
                for &idx in indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Plink(PlinkIoError::InvalidHeader(
                            format!("variant index {idx} exceeds dataset bounds"),
                        )));
                    }
                }
                Ok(selected)
            }
            (Self::Plink(dataset), SelectionPlan::Ordered(selection)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(selection.indices.len());
                for &idx in &selection.indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Plink(PlinkIoError::InvalidHeader(
                            format!("variant index {idx} exceeds dataset bounds"),
                        )));
                    }
                }
                Ok(selected)
            }
            (Self::Plink(dataset), SelectionPlan::ByKeys(filter)) => {
                let selection = dataset.select_variants(filter)?;
                Ok(selection.keys)
            }
            (Self::Variants(dataset), SelectionPlan::All) => Ok(dataset.variant_keys_all()?),
            (Self::Variants(dataset), SelectionPlan::ByIndices(indices)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(indices.len());
                for &idx in indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Variant(VariantIoError::UnexpectedEof {
                            expected: indices.len(),
                            actual: selected.len(),
                        }));
                    }
                }
                Ok(selected)
            }
            (Self::Variants(dataset), SelectionPlan::Ordered(selection)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(selection.indices.len());
                for &idx in &selection.indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Variant(VariantIoError::UnexpectedEof {
                            expected: selection.indices.len(),
                            actual: selected.len(),
                        }));
                    }
                }
                Ok(selected)
            }
            (Self::Variants(dataset), SelectionPlan::ByKeys(filter)) => {
                let selection = dataset.select_variants(filter)?;
                Ok(selection.keys)
            }
            (Self::Pgen(dataset), SelectionPlan::All) => Ok(dataset.variant_keys_all()?),
            (Self::Pgen(dataset), SelectionPlan::ByIndices(indices)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(indices.len());
                for &idx in indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Plink(PlinkIoError::InvalidHeader(
                            format!("variant index {idx} exceeds dataset bounds"),
                        )));
                    }
                }
                Ok(selected)
            }
            (Self::Pgen(dataset), SelectionPlan::Ordered(selection)) => {
                let keys = dataset.variant_keys_all()?;
                let mut selected = Vec::with_capacity(selection.indices.len());
                for &idx in &selection.indices {
                    if let Some(key) = keys.get(idx) {
                        selected.push(key.clone());
                    } else {
                        return Err(GenotypeIoError::Plink(PlinkIoError::InvalidHeader(
                            format!("variant index {idx} exceeds dataset bounds"),
                        )));
                    }
                }
                Ok(selected)
            }
            (Self::Pgen(dataset), SelectionPlan::ByKeys(filter)) => {
                let selection = dataset.select_variants(filter)?;
                Ok(selection.keys)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectionOutputPaths {
    pub scores: PathBuf,
    pub scores_metadata: PathBuf,
    pub alignment: Option<PathBuf>,
    pub alignment_metadata: Option<PathBuf>,
}

#[derive(Serialize)]
struct ProjectionMatrixMetadata {
    version: u32,
    kind: &'static str,
    layout: &'static str,
    dtype: &'static str,
    // Numeric mirror of the binary header's element_kind tag (byte offset 28), so
    // the JSON sidecar and the authoritative binary header always agree.
    element_kind: u32,
    endianness: &'static str,
    rows: usize,
    cols: usize,
    row_order: &'static str,
    row_ids_embedded: bool,
    row_id_field: &'static str,
    binary_schema: ProjectionBinarySchema,
}

#[derive(Serialize)]
struct ProjectionBinarySchema {
    file_extension: &'static str,
    total_bytes: usize,
    matrix_header: ProjectionSectionMetadata,
    matrix_data: ProjectionSectionMetadata,
    row_ids: ProjectionRowIdsMetadata,
}

#[derive(Serialize)]
struct ProjectionSectionMetadata {
    byte_offset: usize,
    byte_length: usize,
    description: String,
    fields: Vec<ProjectionFieldMetadata>,
}

#[derive(Serialize)]
struct ProjectionFieldMetadata {
    name: &'static str,
    byte_offset: usize,
    byte_length: usize,
    encoding: &'static str,
    value: String,
    description: String,
}

#[derive(Serialize)]
struct ProjectionRowIdsMetadata {
    byte_offset: usize,
    byte_length: usize,
    description: String,
    magic_ascii: &'static str,
    version: u32,
    count: usize,
    offsets_count: usize,
    string_bytes: usize,
    header_bytes: usize,
    header: ProjectionSectionMetadata,
    offsets_table: ProjectionSectionMetadata,
    string_table: ProjectionSectionMetadata,
}

const PROJECTION_MATRIX_MAGIC: &[u8; 8] = b"GNPRJ001";
const PROJECTION_MATRIX_VERSION: u32 = 3;
const PROJECTION_MATRIX_HEADER_LEN: usize = 32;
// Element-type tag stored in the header's trailing u32 (byte offset 28). The
// authoritative binary header prevents a reader from decoding f64 bytes as f32
// when the sidecar is absent or stale. 1 = f64_le; 2 is reserved for f32_le.
const PROJECTION_ELEMENT_KIND_F64_LE: u32 = 1;
const PROJECTION_ROW_IDS_MAGIC: &[u8; 8] = b"GNPSID01";
const PROJECTION_ROW_IDS_VERSION: u32 = 1;
const PROJECTION_ROW_IDS_HEADER_LEN: usize = 32;
const PROJECTION_CACHE_MAGIC: &[u8; 8] = b"GNPCCH01";
// 4: models parsed from JSON are exact (serde_json float_roundtrip), so caches built from
// an inexact parse are rebuilt.
const PROJECTION_CACHE_VERSION: u32 = 4;
const PROJECTION_CACHE_NO_BP_WINDOW: u64 = u64::MAX;

pub struct ProjectionMatrixSink {
    path: PathBuf,
    tmp_path: PathBuf,
    metadata_path: PathBuf,
    kind: &'static str,
    rows: usize,
    cols: usize,
    score_bytes: usize,
    row_id_section: Vec<u8>,
    file: File,
    mmap: MmapMut,
}

impl ProjectionMatrixSink {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn as_mat_mut(&mut self) -> Result<faer::MatMut<'_, f64>, DatasetOutputError> {
        let data_end = PROJECTION_MATRIX_HEADER_LEN
            .checked_add(self.score_bytes)
            .ok_or_else(|| {
                DatasetOutputError::InvalidState("projection matrix data offset overflow".into())
            })?;
        let data = &mut self.mmap[PROJECTION_MATRIX_HEADER_LEN..data_end];
        let (prefix, aligned, suffix) = unsafe { data.align_to_mut::<f64>() };
        if !prefix.is_empty() || !suffix.is_empty() || aligned.len() != self.rows * self.cols {
            return Err(DatasetOutputError::InvalidState(
                "projection matrix sink data region is not f64-aligned".into(),
            ));
        }
        Ok(faer::MatMut::from_column_major_slice_mut(
            aligned, self.rows, self.cols,
        ))
    }

    pub fn finalize(mut self) -> Result<PathBuf, DatasetOutputError> {
        let row_id_offset = PROJECTION_MATRIX_HEADER_LEN
            .checked_add(self.score_bytes)
            .ok_or_else(|| {
                DatasetOutputError::InvalidState("projection row-id offset overflow".into())
            })?;
        let row_id_end = row_id_offset
            .checked_add(self.row_id_section.len())
            .ok_or_else(|| {
                DatasetOutputError::InvalidState("projection row-id section overflow".into())
            })?;
        self.mmap[row_id_offset..row_id_end].copy_from_slice(&self.row_id_section);
        // Flush mapped pages to disk, then release the mapping and fsync the
        // underlying file so the tmp contents — including the file length
        // set via set_len — are durable before we rename over the final path.
        self.mmap.flush()?;
        drop(self.mmap);
        self.file.sync_all()?;
        drop(self.file);
        fs::rename(&self.tmp_path, &self.path)?;
        write_projection_metadata(
            &self.metadata_path,
            self.rows,
            self.cols,
            self.kind,
            &self.row_id_section,
        )?;
        Ok(self.metadata_path)
    }
}

pub fn save_hwe_model(
    dataset: &GenotypeDataset,
    model: &HwePcaModel,
) -> Result<PathBuf, DatasetOutputError> {
    let model_path = dataset.output_path("hwe.json");
    save_hwe_model_at(&model_path, model)
}

pub fn save_hwe_model_at(
    model_path: &Path,
    model: &HwePcaModel,
) -> Result<PathBuf, DatasetOutputError> {
    prepare_output_path(model_path)?;

    let file = File::create(model_path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, model)?;
    writer.flush()?;
    write_projection_cache(model_path, model)?;

    Ok(model_path.to_path_buf())
}

/// Loads the portable fitted model from the JSON artifact.
///
/// The JSON carries spectral statistics and the projection basis, but not the
/// cohort-sized training basis/scores. Those are emitted once, with row IDs, in
/// `hwe_scores.bin`; embedding them again as decimal JSON made model output
/// scale with the number of fitted samples for no projection benefit.
///
/// Note: this deliberately ignores the `.project.bin` projection cache, which
/// stores only the artifacts needed for projection and would otherwise hand back
/// a stub with zeroed/empty fit metadata. For the projection hot path use
/// [`load_projection_model_from_path`] instead.
pub fn load_model_from_path(model_path: &Path) -> Result<HwePcaModel, DatasetOutputError> {
    let file = File::open(model_path)?;
    // serde_json pulls an `io::Read` one byte at a time; parsing the mapped file
    // as one slice is the same parser without that overhead, and the mapping keeps
    // the text in the page cache instead of a second resident copy. A file that
    // cannot be mapped (empty, or not a regular file) is still read as a stream.
    let model: HwePcaModel = match unsafe { MmapOptions::new().map(&file) } {
        Ok(bytes) => serde_json::from_slice(&bytes)?,
        Err(_) => serde_json::from_reader(BufReader::new(file))?,
    };
    Ok(model)
}

/// Loads a model for **projection**, preferring the compact `.project.bin`
/// cache when present and falling back to the JSON model otherwise.
///
/// The returned model is guaranteed to carry the scaler, loadings, and packed
/// projection artifacts, but — when served from the cache — its spectral fit
/// statistics (eigenvalues, singular values, total variance) are placeholders.
/// Callers that need those must use [`load_model_from_path`]. Training sample
/// coordinates are always read from `hwe_scores.bin`, not either model format.
pub fn load_projection_model_from_path(
    model_path: &Path,
) -> Result<HwePcaModel, DatasetOutputError> {
    let cache_path = projection_cache_path(model_path);
    if cache_path.exists() {
        match read_projection_cache(&cache_path, model_path) {
            Ok(model) => return Ok(model),
            Err(_) => {
                let _ = fs::remove_file(&cache_path);
            }
        }
    }

    let model = load_model_from_path(model_path)?;
    let _ = write_projection_cache(model_path, &model);
    Ok(model)
}

/// The model beside `dataset`.
pub fn load_hwe_model(dataset: &GenotypeDataset) -> Result<HwePcaModel, DatasetOutputError> {
    load_hwe_model_at(&dataset.output_path("hwe.json"), dataset)
}

/// The model at `model_path`, to project `dataset` with.
pub fn load_hwe_model_at(
    model_path: &Path,
    dataset: &GenotypeDataset,
) -> Result<HwePcaModel, DatasetOutputError> {
    let model = load_projection_model_from_path(model_path)?;

    if let Some(keys) = model.variant_keys() {
        if keys.len() != model.n_variants() {
            return Err(DatasetOutputError::InvalidState(format!(
                "Model stores {} variant keys but reports {} variants",
                keys.len(),
                model.n_variants()
            )));
        }
    } else if let Some(hint) = dataset.variant_count_hint()
        && hint > 0
        && model.n_variants() != hint
    {
        return Err(DatasetOutputError::InvalidState(format!(
            "Model expects {} variants but dataset provides {}",
            model.n_variants(),
            hint
        )));
    }

    Ok(model)
}

fn projection_cache_path(model_path: &Path) -> PathBuf {
    let mut cache_path = model_path.to_path_buf();
    cache_path.set_extension("project.bin");
    cache_path
}

/// Identity of the model file a projection cache was derived from: byte length and
/// modification time.
///
/// `.project.bin` is a derived cache of a `.json` model, but nothing tied the two
/// together: the reader checked magic, version and internal structure, all of which a
/// cache built from a DIFFERENT model still satisfies. Any path that replaces the JSON
/// in place -- `ensure_model` refreshing a built-in whose pinned release moved, or a
/// retrain overwriting `hwe.json` -- left a stale cache that was then preferred over the
/// model that had just been written, silently projecting with the superseded fit.
///
/// Length and mtime rather than a digest because this is read on every load and the
/// model is hundreds of megabytes; hashing it would cost more than the cache saves.
fn projection_source_identity(model_path: &Path) -> Option<(u64, u64)> {
    let metadata = fs::metadata(model_path).ok()?;
    let modified = metadata
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some((metadata.len(), modified.as_nanos() as u64))
}

fn write_projection_cache(
    model_path: &Path,
    model: &HwePcaModel,
) -> Result<(), DatasetOutputError> {
    let cache_path = projection_cache_path(model_path);
    prepare_output_path(&cache_path)?;
    let temp_path = cache_path.with_extension("project.bin.tmp");
    let file = File::create(&temp_path)?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    let variant_keys = model.variant_keys();
    let ld = model.ld();
    let genome_build = model.genome_build();

    writer.write_all(PROJECTION_CACHE_MAGIC)?;
    writer.write_all(&PROJECTION_CACHE_VERSION.to_le_bytes())?;
    // Stamp which model file this was built from, so a later load can tell.
    let (source_len, source_mtime) = projection_source_identity(model_path).unwrap_or((0, 0));
    write_u64(&mut writer, source_len)?;
    write_u64(&mut writer, source_mtime)?;
    write_u64(&mut writer, model.n_samples() as u64)?;
    write_u64(&mut writer, model.n_variants() as u64)?;
    write_u64(&mut writer, model.components() as u64)?;
    write_u64(
        &mut writer,
        variant_keys.map_or(0, |keys| keys.len() as u64),
    )?;
    write_u64(
        &mut writer,
        ld.map_or(0, |weights| weights.weights.len() as u64),
    )?;
    write_u64(
        &mut writer,
        genome_build.map_or(0, |value| value.len() as u64),
    )?;
    write_u64(&mut writer, ld.map_or(0, |weights| weights.window as u64))?;
    write_u64(
        &mut writer,
        ld.and_then(|weights| weights.bp_window)
            .unwrap_or(PROJECTION_CACHE_NO_BP_WINDOW),
    )?;
    writer.write_all(&ld.map_or(0.0, |weights| weights.ridge).to_le_bytes())?;
    write_f64_slice(&mut writer, model.scaler().allele_frequencies())?;
    write_f64_slice(&mut writer, model.scaler().variant_scales())?;
    for column in model.variant_loadings().col_iter() {
        let contiguous = column
            .try_as_col_major()
            .expect("projection loadings columns must be contiguous");
        write_f64_slice(&mut writer, contiguous.as_slice())?;
    }
    write_f64_slice(&mut writer, model.component_weighted_norms_sq())?;
    write_f64_slice(&mut writer, model.projection_packed_score_vectors())?;
    write_f64_slice(&mut writer, model.projection_global_info_packed())?;
    if let Some(keys) = variant_keys {
        for key in keys {
            write_variant_key(&mut writer, key)?;
        }
    }
    if let Some(weights) = ld {
        write_f64_slice(&mut writer, &weights.weights)?;
    }
    if let Some(build) = genome_build {
        writer.write_all(build.as_bytes())?;
    }
    writer.flush()?;
    fs::rename(&temp_path, &cache_path)?;
    Ok(())
}

fn read_projection_cache(
    cache_path: &Path,
    model_path: &Path,
) -> Result<HwePcaModel, DatasetOutputError> {
    let file = File::open(cache_path)?;
    let mut reader = BufReader::with_capacity(16 * 1024 * 1024, file);
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != PROJECTION_CACHE_MAGIC {
        return Err(DatasetOutputError::InvalidState(
            "projection cache magic did not match".into(),
        ));
    }

    let version = read_u32(&mut reader)?;
    if version != PROJECTION_CACHE_VERSION {
        return Err(DatasetOutputError::InvalidState(format!(
            "unsupported projection cache version {version}"
        )));
    }

    // Refuse a cache built from a different model file than the one present now.
    let cached_len = read_u64(&mut reader)?;
    let cached_mtime = read_u64(&mut reader)?;
    match projection_source_identity(model_path) {
        Some((source_len, source_mtime))
            if source_len == cached_len && source_mtime == cached_mtime => {}
        _ => {
            return Err(DatasetOutputError::InvalidState(
                "projection cache was built from a different model file".into(),
            ));
        }
    }

    let n_samples = read_u64_as_usize(&mut reader, "projection cache n_samples")?;
    let n_variants = read_u64_as_usize(&mut reader, "projection cache n_variants")?;
    let components = read_u64_as_usize(&mut reader, "projection cache components")?;
    let variant_key_count = read_u64_as_usize(&mut reader, "projection cache variant_key_count")?;
    let ld_weight_count = read_u64_as_usize(&mut reader, "projection cache ld_weight_count")?;
    let genome_build_len = read_u64_as_usize(&mut reader, "projection cache genome_build_len")?;
    let ld_window = read_u64_as_usize(&mut reader, "projection cache ld_window")?;
    let ld_bp_window = read_u64(&mut reader)?;
    let ridge = read_f64(&mut reader)?;

    let loadings_len = n_variants.checked_mul(components).ok_or_else(|| {
        DatasetOutputError::InvalidState("projection cache loadings length overflow".into())
    })?;
    let score_vectors_len = loadings_len.checked_mul(3).ok_or_else(|| {
        DatasetOutputError::InvalidState("projection cache score vector length overflow".into())
    })?;
    let packed_info_size = components
        .checked_mul(components.saturating_add(1))
        .map(|value| value / 2)
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection cache packed info length overflow".into())
        })?;
    if n_variants == 0
        || components == 0
        || (variant_key_count != 0 && variant_key_count != n_variants)
        || (ld_weight_count != 0 && ld_weight_count != n_variants)
    {
        return Err(DatasetOutputError::InvalidState(
            "projection cache arrays do not match variant/component dimensions".into(),
        ));
    }
    // Validate declared sizes against the actual file before allocating any
    // cohort-sized array. Every key needs at least its length, position and flag.
    let minimum_file_bytes = [
        n_variants,
        n_variants,
        loadings_len,
        components,
        score_vectors_len,
        packed_info_size,
        ld_weight_count,
    ]
    .into_iter()
    .try_fold(0usize, |total, len| total.checked_add(len))
    .and_then(|values| values.checked_mul(std::mem::size_of::<f64>()))
    .and_then(|bytes| {
        variant_key_count
            .checked_mul(17)
            .and_then(|keys| bytes.checked_add(keys))
    })
    .and_then(|bytes| bytes.checked_add(genome_build_len))
    // Magic (8), version (4), and eleven 64-bit header fields.
    .and_then(|bytes| bytes.checked_add(100))
    .ok_or_else(|| DatasetOutputError::InvalidState("projection cache length overflow".into()))?;
    if minimum_file_bytes as u128 > reader.get_ref().metadata()?.len() as u128 {
        return Err(DatasetOutputError::InvalidState(
            "projection cache dimensions exceed its file length".into(),
        ));
    }
    let frequencies = read_f64_vec(&mut reader, n_variants)?;
    let scales = read_f64_vec(&mut reader, n_variants)?;
    let loadings_col_major = read_f64_vec(&mut reader, loadings_len)?;
    let component_weighted_norms_sq = read_f64_vec(&mut reader, components)?;
    let projection_packed_score_vectors = read_f64_vec(&mut reader, score_vectors_len)?;
    let projection_global_info_packed = read_f64_vec(&mut reader, packed_info_size)?;
    let variant_keys = if variant_key_count == 0 {
        None
    } else {
        Some(read_variant_keys(&mut reader, variant_key_count)?)
    };
    let ld = if ld_weight_count == 0 {
        None
    } else {
        Some(LdWeights {
            weights: read_f64_vec(&mut reader, ld_weight_count)?,
            window: ld_window,
            bp_window: if ld_bp_window == PROJECTION_CACHE_NO_BP_WINDOW {
                None
            } else {
                Some(ld_bp_window)
            },
            ridge,
        })
    };
    let genome_build = if genome_build_len == 0 {
        None
    } else {
        Some(read_string_with_len(&mut reader, genome_build_len)?)
    };

    HwePcaModel::from_projection_binary_parts(
        n_samples,
        n_variants,
        frequencies,
        scales,
        loadings_col_major,
        components,
        component_weighted_norms_sq,
        projection_packed_score_vectors,
        projection_global_info_packed,
        variant_keys,
        ld,
        genome_build,
    )
    .map_err(DatasetOutputError::InvalidState)
}

pub fn save_projection_results(
    dataset: &GenotypeDataset,
    result: &ProjectionResult,
) -> Result<ProjectionOutputPaths, DatasetOutputError> {
    let scores = result.scores.as_ref();
    let row_id_section = build_projection_row_id_section(dataset, scores.nrows())?;

    let scores_path = dataset.output_path("projection_scores.bin");
    let scores_metadata = write_projection_matrix(&scores_path, scores, "scores", &row_id_section)?;

    let mut alignment_path = None;
    let mut alignment_metadata = None;
    if let Some(alignment) = result.alignment.as_ref() {
        let path = dataset.output_path("projection_alignment.bin");
        let metadata =
            write_projection_matrix(&path, alignment.as_ref(), "alignment", &row_id_section)?;
        alignment_path = Some(path);
        alignment_metadata = Some(metadata);
    }

    Ok(ProjectionOutputPaths {
        scores: scores_path,
        scores_metadata,
        alignment: alignment_path,
        alignment_metadata,
    })
}

pub fn save_projection_output_manifest(
    manifest_path: &Path,
    outputs: &ProjectionOutputPaths,
) -> Result<(), DatasetOutputError> {
    prepare_output_path(manifest_path)?;
    let mut writer = BufWriter::new(File::create(manifest_path)?);
    serde_json::to_writer_pretty(&mut writer, outputs)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

pub fn create_projection_matrix_sink(
    dataset: &GenotypeDataset,
    filename: &str,
    rows: usize,
    cols: usize,
    kind: &'static str,
) -> Result<ProjectionMatrixSink, DatasetOutputError> {
    create_projection_matrix_sink_at(dataset, &dataset.output_path(filename), rows, cols, kind)
}

/// Same as [`create_projection_matrix_sink`], but writes the matrix (and its
/// companion `.metadata.json`) at a caller-supplied absolute path instead of
/// deriving the output location from the dataset's own
/// [`GenotypeDataset::output_path`]. Used by `run_project_with_output`, which
/// `gnomon all --out PREFIX` calls to write the scores under its prefix.
pub fn create_projection_matrix_sink_at(
    dataset: &GenotypeDataset,
    output_path: &Path,
    rows: usize,
    cols: usize,
    kind: &'static str,
) -> Result<ProjectionMatrixSink, DatasetOutputError> {
    let path = output_path.to_path_buf();
    prepare_output_path(&path)?;
    let metadata_path = path.with_extension("metadata.json");
    let tmp_path = tmp_sibling_path(&path);
    let matrix_bytes = projection_matrix_score_bytes(rows, cols)?;
    let row_id_section = build_projection_row_id_section(dataset, rows)?;
    let total_len = PROJECTION_MATRIX_HEADER_LEN
        .checked_add(matrix_bytes)
        .and_then(|len| len.checked_add(row_id_section.len()))
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection matrix file length overflow".into())
        })?;

    // Invalidate the pair up front so any crash between here and the
    // final rename leaves an orphan .bin, never a stale metadata that
    // mismatches a freshly-written .bin.
    remove_if_exists(&metadata_path)?;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)?;
    file.set_len(total_len as u64)?;
    let mut mmap = unsafe { MmapOptions::new().len(total_len).map_mut(&file)? };
    write_projection_header_bytes(&mut mmap[..PROJECTION_MATRIX_HEADER_LEN], rows, cols)?;

    Ok(ProjectionMatrixSink {
        path,
        tmp_path,
        metadata_path,
        kind,
        rows,
        cols,
        score_bytes: matrix_bytes,
        row_id_section,
        file,
        mmap,
    })
}

fn write_projection_matrix(
    matrix_path: &Path,
    matrix: faer::MatRef<'_, f64>,
    kind: &'static str,
    row_id_section: &[u8],
) -> Result<PathBuf, DatasetOutputError> {
    prepare_output_path(matrix_path)?;
    let metadata_path = matrix_path.with_extension("metadata.json");

    // Invalidate the pair up front: a crash anywhere below must leave at
    // worst an orphan/partial .bin with no matching metadata, so the
    // reader rebuilds instead of trusting a stale-but-plausible cache.
    remove_if_exists(&metadata_path)?;

    // Write .bin to a tmp sibling, fsync, then atomically rename.
    let matrix_tmp = tmp_sibling_path(matrix_path);
    {
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, File::create(&matrix_tmp)?);
        write_projection_header(&mut writer, matrix.nrows(), matrix.ncols())?;
        for column in matrix.col_iter() {
            let contiguous = column.try_as_col_major().ok_or_else(|| {
                DatasetOutputError::InvalidState(
                    "projection matrix columns must be contiguous".into(),
                )
            })?;
            write_f64_slice(&mut writer, contiguous.as_slice())?;
        }
        writer.write_all(row_id_section)?;
        writer.flush()?;
        writer
            .into_inner()
            .map_err(|e| e.into_error())?
            .sync_all()?;
    }
    fs::rename(&matrix_tmp, matrix_path)?;

    // Metadata write is atomic (tmp + fsync + rename) inside
    // write_projection_metadata itself; its presence is the commit record.
    write_projection_metadata(
        &metadata_path,
        matrix.nrows(),
        matrix.ncols(),
        kind,
        row_id_section,
    )?;

    Ok(metadata_path)
}

fn tmp_sibling_path(path: &Path) -> PathBuf {
    let mut raw = path.as_os_str().to_os_string();
    raw.push(".tmp");
    PathBuf::from(raw)
}

fn remove_if_exists(path: &Path) -> Result<(), io::Error> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn write_projection_header<W: Write>(
    writer: &mut W,
    rows: usize,
    cols: usize,
) -> Result<(), io::Error> {
    writer.write_all(PROJECTION_MATRIX_MAGIC)?;
    writer.write_all(&PROJECTION_MATRIX_VERSION.to_le_bytes())?;
    writer.write_all(&(rows as u64).to_le_bytes())?;
    writer.write_all(&(cols as u64).to_le_bytes())?;
    // Self-describing element type (was a reserved zero in earlier writers).
    writer.write_all(&PROJECTION_ELEMENT_KIND_F64_LE.to_le_bytes())
}

fn write_projection_header_bytes(
    header: &mut [u8],
    rows: usize,
    cols: usize,
) -> Result<(), DatasetOutputError> {
    if header.len() != PROJECTION_MATRIX_HEADER_LEN {
        return Err(DatasetOutputError::InvalidState(
            "projection matrix header size mismatch".into(),
        ));
    }
    let mut cursor = io::Cursor::new(header);
    write_projection_header(&mut cursor, rows, cols)?;
    Ok(())
}

fn write_projection_metadata(
    metadata_path: &Path,
    rows: usize,
    cols: usize,
    kind: &'static str,
    row_id_section: &[u8],
) -> Result<(), DatasetOutputError> {
    prepare_output_path(metadata_path)?;
    let schema = build_projection_binary_schema(rows, cols, kind, row_id_section)?;
    let metadata = ProjectionMatrixMetadata {
        version: PROJECTION_MATRIX_VERSION,
        kind,
        layout: "column_major",
        dtype: "f64_le",
        element_kind: PROJECTION_ELEMENT_KIND_F64_LE,
        endianness: "little",
        rows,
        cols,
        row_order: "matches the input genotype dataset sample order",
        row_ids_embedded: true,
        row_id_field: "IID",
        binary_schema: schema,
    };
    // Write to a tmp sibling, fsync, then atomically rename over the final
    // path so callers (and crash recoverers) never observe a half-written
    // metadata file next to a completed .bin.
    let tmp_path = tmp_sibling_path(metadata_path);
    {
        let mut metadata_writer = BufWriter::new(File::create(&tmp_path)?);
        serde_json::to_writer_pretty(&mut metadata_writer, &metadata)?;
        metadata_writer.flush()?;
        metadata_writer
            .into_inner()
            .map_err(|e| e.into_error())?
            .sync_all()?;
    }
    fs::rename(&tmp_path, metadata_path)?;
    Ok(())
}

fn projection_matrix_score_bytes(rows: usize, cols: usize) -> Result<usize, DatasetOutputError> {
    rows.checked_mul(cols)
        .and_then(|len| len.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection matrix byte count overflow".into())
        })
}

fn build_projection_binary_schema(
    rows: usize,
    cols: usize,
    kind: &'static str,
    row_id_section: &[u8],
) -> Result<ProjectionBinarySchema, DatasetOutputError> {
    let matrix_bytes = projection_matrix_score_bytes(rows, cols)?;
    let matrix_data_offset = PROJECTION_MATRIX_HEADER_LEN;
    let row_id_offset = matrix_data_offset
        .checked_add(matrix_bytes)
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id offset overflow".into())
        })?;
    let row_ids = parse_projection_row_ids_metadata(row_id_offset, row_id_section)?;
    let total_bytes = row_id_offset
        .checked_add(row_id_section.len())
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection matrix total length overflow".into())
        })?;
    let last_value_byte = matrix_bytes
        .checked_sub(std::mem::size_of::<f64>())
        .map(|delta| matrix_data_offset + delta);
    let matrix_value_description = match last_value_byte {
        Some(last_offset) => format!(
            "Raw {kind} values as contiguous little-endian f64 numbers in column-major order. Element (row, col) is stored at byte offset {} + ((col * {} + row) * 8). The first element is column 0 row 0 and the last element begins at byte offset {}.",
            matrix_data_offset, rows, last_offset
        ),
        None => format!(
            "Raw {kind} values as contiguous little-endian f64 numbers in column-major order. The matrix has zero payload bytes because rows * cols == 0."
        ),
    };
    Ok(ProjectionBinarySchema {
        file_extension: "bin",
        total_bytes,
        matrix_header: ProjectionSectionMetadata {
            byte_offset: 0,
            byte_length: PROJECTION_MATRIX_HEADER_LEN,
            description: "Fixed-size projection matrix header. Read this first to validate the file format and matrix dimensions.".to_string(),
            fields: vec![
                ProjectionFieldMetadata {
                    name: "magic",
                    byte_offset: 0,
                    byte_length: 8,
                    encoding: "ascii",
                    value: String::from_utf8_lossy(PROJECTION_MATRIX_MAGIC).into_owned(),
                    description: "File signature for gnomon projection matrices.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "version",
                    byte_offset: 8,
                    byte_length: 4,
                    encoding: "u32_le",
                    value: PROJECTION_MATRIX_VERSION.to_string(),
                    description: "Projection matrix format version.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "rows",
                    byte_offset: 12,
                    byte_length: 8,
                    encoding: "u64_le",
                    value: rows.to_string(),
                    description: "Number of matrix rows; this equals the number of projected samples.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "cols",
                    byte_offset: 20,
                    byte_length: 8,
                    encoding: "u64_le",
                    value: cols.to_string(),
                    description: "Number of matrix columns; this equals the number of projected components.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "element_kind",
                    byte_offset: 28,
                    byte_length: 4,
                    encoding: "u32_le",
                    value: PROJECTION_ELEMENT_KIND_F64_LE.to_string(),
                    description: "Self-describing matrix element type: 1 = little-endian float64; 2 is reserved for little-endian float32. gnomon writes 1.".to_string(),
                },
            ],
        },
        matrix_data: ProjectionSectionMetadata {
            byte_offset: matrix_data_offset,
            byte_length: matrix_bytes,
            description: matrix_value_description,
            fields: vec![
                ProjectionFieldMetadata {
                    name: "values",
                    byte_offset: matrix_data_offset,
                    byte_length: matrix_bytes,
                    encoding: "f64_le[column_major]",
                    value: format!("{} values", rows * cols),
                    description: format!(
                        "Dense {kind} matrix payload. Reconstruct shape as (rows, cols) using column-major order."
                    ),
                },
            ],
        },
        row_ids,
    })
}

fn parse_projection_row_ids_metadata(
    row_id_offset: usize,
    row_id_section: &[u8],
) -> Result<ProjectionRowIdsMetadata, DatasetOutputError> {
    if row_id_section.len() < PROJECTION_ROW_IDS_HEADER_LEN {
        return Err(DatasetOutputError::InvalidState(
            "projection row-id section shorter than header".into(),
        ));
    }
    if &row_id_section[..8] != PROJECTION_ROW_IDS_MAGIC {
        return Err(DatasetOutputError::InvalidState(
            "projection row-id section magic mismatch".into(),
        ));
    }
    let version = u32::from_le_bytes(row_id_section[8..12].try_into().map_err(|_| {
        DatasetOutputError::InvalidState("projection row-id version bytes missing".into())
    })?);
    let count = usize::try_from(u64::from_le_bytes(
        row_id_section[16..24].try_into().map_err(|_| {
            DatasetOutputError::InvalidState("projection row-id count bytes missing".into())
        })?,
    ))
    .map_err(|_| {
        DatasetOutputError::InvalidState("projection row-id count exceeds usize".into())
    })?;
    let string_bytes = usize::try_from(u64::from_le_bytes(
        row_id_section[24..32].try_into().map_err(|_| {
            DatasetOutputError::InvalidState("projection row-id string byte count missing".into())
        })?,
    ))
    .map_err(|_| {
        DatasetOutputError::InvalidState("projection row-id string byte count exceeds usize".into())
    })?;
    let offsets_count = count.checked_add(1).ok_or_else(|| {
        DatasetOutputError::InvalidState("projection row-id offsets count overflow".into())
    })?;
    let offsets_bytes = offsets_count
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id offsets byte count overflow".into())
        })?;
    let expected_len = PROJECTION_ROW_IDS_HEADER_LEN
        .checked_add(offsets_bytes)
        .and_then(|len| len.checked_add(string_bytes))
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id section length overflow".into())
        })?;
    if row_id_section.len() != expected_len {
        return Err(DatasetOutputError::InvalidState(format!(
            "projection row-id section length mismatch: expected {expected_len}, found {}",
            row_id_section.len()
        )));
    }
    let offsets_offset = row_id_offset + PROJECTION_ROW_IDS_HEADER_LEN;
    let string_table_offset = offsets_offset + offsets_bytes;
    Ok(ProjectionRowIdsMetadata {
        byte_offset: row_id_offset,
        byte_length: row_id_section.len(),
        description: "Embedded row-ID section appended immediately after the numeric matrix payload. It stores one IID per matrix row.".to_string(),
        magic_ascii: "GNPSID01",
        version,
        count,
        offsets_count,
        string_bytes,
        header_bytes: PROJECTION_ROW_IDS_HEADER_LEN,
        header: ProjectionSectionMetadata {
            byte_offset: row_id_offset,
            byte_length: PROJECTION_ROW_IDS_HEADER_LEN,
            description: "Fixed-size row-ID header describing the appended IID string table.".to_string(),
            fields: vec![
                ProjectionFieldMetadata {
                    name: "magic",
                    byte_offset: row_id_offset,
                    byte_length: 8,
                    encoding: "ascii",
                    value: "GNPSID01".to_string(),
                    description: "File signature for the embedded row-ID section.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "version",
                    byte_offset: row_id_offset + 8,
                    byte_length: 4,
                    encoding: "u32_le",
                    value: version.to_string(),
                    description: "Row-ID section format version.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "reserved",
                    byte_offset: row_id_offset + 12,
                    byte_length: 4,
                    encoding: "u32_le",
                    value: "0".to_string(),
                    description: "Reserved for future use; current writers always store zero.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "count",
                    byte_offset: row_id_offset + 16,
                    byte_length: 8,
                    encoding: "u64_le",
                    value: count.to_string(),
                    description: "Number of embedded row IDs; this should equal `rows`.".to_string(),
                },
                ProjectionFieldMetadata {
                    name: "string_bytes",
                    byte_offset: row_id_offset + 24,
                    byte_length: 8,
                    encoding: "u64_le",
                    value: string_bytes.to_string(),
                    description: "Total byte length of the concatenated UTF-8 row-ID string table.".to_string(),
                },
            ],
        },
        offsets_table: ProjectionSectionMetadata {
            byte_offset: offsets_offset,
            byte_length: offsets_bytes,
            description: "Little-endian u64 offsets into the row-ID UTF-8 string table. Length is count + 1 so each row ID can be sliced as [offsets[i], offsets[i + 1]).".to_string(),
            fields: vec![ProjectionFieldMetadata {
                name: "offsets",
                byte_offset: offsets_offset,
                byte_length: offsets_bytes,
                encoding: "u64_le[count+1]",
                value: format!("{offsets_count} offsets"),
                description: "Offsets into the concatenated row-ID string table.".to_string(),
            }],
        },
        string_table: ProjectionSectionMetadata {
            byte_offset: string_table_offset,
            byte_length: string_bytes,
            description: "Concatenated UTF-8 bytes for every row ID with no separators or terminators.".to_string(),
            fields: vec![ProjectionFieldMetadata {
                name: "row_id_bytes",
                byte_offset: string_table_offset,
                byte_length: string_bytes,
                encoding: "utf8_bytes",
                value: format!("{string_bytes} bytes"),
                description: "Slice with the offsets table to recover each IID string.".to_string(),
            }],
        },
    })
}

fn build_projection_row_id_section(
    dataset: &GenotypeDataset,
    rows: usize,
) -> Result<Vec<u8>, DatasetOutputError> {
    let samples = dataset.samples();
    if samples.len() != rows {
        return Err(DatasetOutputError::InvalidState(format!(
            "Projection matrix contains {} rows but dataset has {} samples",
            rows,
            samples.len()
        )));
    }
    let row_ids: Vec<&str> = samples
        .iter()
        .map(|record| record.individual_id.as_str())
        .collect();
    build_projection_row_id_section_from_ids(&row_ids)
}

fn build_projection_row_id_section_from_ids(
    row_ids: &[&str],
) -> Result<Vec<u8>, DatasetOutputError> {
    let string_bytes = row_ids.iter().try_fold(0usize, |acc, value| {
        acc.checked_add(value.len()).ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id string table overflow".into())
        })
    })?;
    let offsets_bytes = row_ids
        .len()
        .checked_add(1)
        .and_then(|len| len.checked_mul(std::mem::size_of::<u64>()))
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id offset table overflow".into())
        })?;
    let total_len = PROJECTION_ROW_IDS_HEADER_LEN
        .checked_add(offsets_bytes)
        .and_then(|len| len.checked_add(string_bytes))
        .ok_or_else(|| {
            DatasetOutputError::InvalidState("projection row-id section length overflow".into())
        })?;

    let mut section = vec![0u8; total_len];
    let mut cursor = io::Cursor::new(section.as_mut_slice());
    cursor.write_all(PROJECTION_ROW_IDS_MAGIC)?;
    cursor.write_all(&PROJECTION_ROW_IDS_VERSION.to_le_bytes())?;
    cursor.write_all(&0u32.to_le_bytes())?;
    cursor.write_all(&(row_ids.len() as u64).to_le_bytes())?;
    cursor.write_all(&(string_bytes as u64).to_le_bytes())?;

    let mut string_offset = 0u64;
    cursor.write_all(&string_offset.to_le_bytes())?;
    for value in row_ids {
        string_offset = string_offset
            .checked_add(value.len() as u64)
            .ok_or_else(|| {
                DatasetOutputError::InvalidState("projection row-id offset overflow".into())
            })?;
        cursor.write_all(&string_offset.to_le_bytes())?;
    }
    for value in row_ids {
        cursor.write_all(value.as_bytes())?;
    }

    Ok(section)
}

#[cfg(target_endian = "little")]
fn write_f64_slice<W: Write>(writer: &mut W, values: &[f64]) -> Result<(), io::Error> {
    let len = values
        .len()
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| io::Error::other("projection matrix byte count overflow"))?;
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) };
    writer.write_all(bytes)
}

#[cfg(not(target_endian = "little"))]
fn write_f64_slice<W: Write>(writer: &mut W, values: &[f64]) -> Result<(), io::Error> {
    for &value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn write_u64<W: Write>(writer: &mut W, value: u64) -> Result<(), io::Error> {
    writer.write_all(&value.to_le_bytes())
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, DatasetOutputError> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, DatasetOutputError> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_u64_as_usize<R: Read>(
    reader: &mut R,
    field: &'static str,
) -> Result<usize, DatasetOutputError> {
    usize::try_from(read_u64(reader)?).map_err(|_| {
        DatasetOutputError::InvalidState(format!("{field} exceeded platform usize capacity"))
    })
}

fn read_f64<R: Read>(reader: &mut R) -> Result<f64, DatasetOutputError> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}

#[cfg(target_endian = "little")]
fn read_f64_vec<R: Read>(reader: &mut R, len: usize) -> Result<Vec<f64>, DatasetOutputError> {
    let byte_len = len.checked_mul(std::mem::size_of::<f64>()).ok_or_else(|| {
        DatasetOutputError::InvalidState("projection cache length overflow".into())
    })?;
    let mut values = vec![0.0f64; len];
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), byte_len) };
    reader.read_exact(bytes)?;
    Ok(values)
}

#[cfg(not(target_endian = "little"))]
fn read_f64_vec<R: Read>(reader: &mut R, len: usize) -> Result<Vec<f64>, DatasetOutputError> {
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(read_f64(reader)?);
    }
    Ok(values)
}

fn write_variant_key<W: Write>(writer: &mut W, key: &VariantKey) -> Result<(), io::Error> {
    write_string(writer, &key.chromosome)?;
    write_u64(writer, key.position)?;
    match &key.alleles {
        Some((reference, alternate)) => {
            writer.write_all(&[1])?;
            write_string(writer, reference)?;
            write_string(writer, alternate)?;
        }
        None => writer.write_all(&[0])?,
    }
    Ok(())
}

fn read_variant_keys<R: Read>(
    reader: &mut R,
    count: usize,
) -> Result<Vec<VariantKey>, DatasetOutputError> {
    let mut keys = Vec::with_capacity(count);
    for _ in 0..count {
        let chromosome = read_string(reader)?;
        let position = read_u64(reader)?;
        let mut allele_flag = [0u8; 1];
        reader.read_exact(&mut allele_flag)?;
        let alleles = if allele_flag[0] == 0 {
            None
        } else {
            Some((read_string(reader)?, read_string(reader)?))
        };
        keys.push(VariantKey {
            chromosome,
            position,
            alleles,
        });
    }
    Ok(keys)
}

fn write_string<W: Write>(writer: &mut W, value: &str) -> Result<(), io::Error> {
    write_u64(writer, value.len() as u64)?;
    writer.write_all(value.as_bytes())
}

fn read_string<R: Read>(reader: &mut R) -> Result<String, DatasetOutputError> {
    let len = read_u64_as_usize(reader, "projection cache string length")?;
    read_string_with_len(reader, len)
}

fn read_string_with_len<R: Read>(reader: &mut R, len: usize) -> Result<String, DatasetOutputError> {
    // A corrupt length must not allocate memory beyond the bytes available in
    // the input. `take` also keeps this bounded to the declared string length.
    let mut bytes = Vec::with_capacity(len.min(4096));
    reader.take(len as u64).read_to_end(&mut bytes)?;
    if bytes.len() != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated projection cache string",
        )
        .into());
    }
    String::from_utf8(bytes).map_err(|err| {
        DatasetOutputError::InvalidState(format!(
            "projection cache string was not valid UTF-8: {err}"
        ))
    })
}

/// Writes the manifest of the samples a fit actually used.
///
/// `samples` is the retained sample set in dataset order — every sample unless
/// `--keep` narrowed it — so the manifest's row order is exactly the row order
/// of the model's sample scores.
pub fn save_sample_manifest(
    dataset: &GenotypeDataset,
    samples: &[SampleRecord],
) -> Result<PathBuf, DatasetOutputError> {
    let manifest_path = dataset.output_path("samples.tsv");
    save_sample_manifest_at(&manifest_path, samples)
}

pub fn save_sample_manifest_at(
    manifest_path: &Path,
    samples: &[SampleRecord],
) -> Result<PathBuf, DatasetOutputError> {
    prepare_output_path(manifest_path)?;
    let mut writer = BufWriter::new(File::create(manifest_path)?);

    writeln!(writer, "FID\tIID\tPAT\tMAT\tSEX\tPHENOTYPE")?;

    for record in samples {
        writeln!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}",
            record.family_id,
            record.individual_id,
            record.paternal_id,
            record.maternal_id,
            record.sex,
            record.phenotype
        )?;
    }

    writer.flush()?;
    Ok(manifest_path.to_path_buf())
}

/// Writes the fitted model's per-sample PC scores as a binary matrix artifact.
///
/// The container is the same `GNPRJ001` format `projection_scores.bin` uses —
/// column-major f64, `kind = "scores"`, IID row-id section — so every existing
/// reader works on it unchanged. The scores are the fit's own sample scores
/// (`U·S` in the fit's metric), *not* a re-projection: they carry no spectral
/// shrinkage, which is exactly why re-running `project` over the training
/// samples to recover them is both wasteful and a slightly different quantity.
///
/// Rows follow `samples`, the fit's retained sample set in dataset order.
pub fn save_fit_scores(
    dataset: &GenotypeDataset,
    model: &HwePcaModel,
    samples: &[SampleRecord],
) -> Result<(PathBuf, PathBuf), DatasetOutputError> {
    let scores_path = dataset.output_path("hwe_scores.bin");
    save_fit_scores_at(&scores_path, model, samples)
}

pub fn save_fit_scores_at(
    scores_path: &Path,
    model: &HwePcaModel,
    samples: &[SampleRecord],
) -> Result<(PathBuf, PathBuf), DatasetOutputError> {
    let scores = model.sample_scores();
    if scores.nrows() != samples.len() {
        return Err(DatasetOutputError::InvalidState(format!(
            "fitted model carries {} score rows but {} samples were retained",
            scores.nrows(),
            samples.len()
        )));
    }

    let row_ids: Vec<&str> = samples
        .iter()
        .map(|record| record.individual_id.as_str())
        .collect();
    let row_id_section = build_projection_row_id_section_from_ids(&row_ids)?;

    let metadata_path = write_projection_matrix(scores_path, scores, "scores", &row_id_section)?;

    Ok((scores_path.to_path_buf(), metadata_path))
}

pub fn save_fit_summary(
    dataset: &GenotypeDataset,
    model: &HwePcaModel,
) -> Result<PathBuf, DatasetOutputError> {
    let summary_path = dataset.output_path("hwe_summary.tsv");
    save_fit_summary_at(&summary_path, model)
}

pub fn save_fit_summary_at(
    summary_path: &Path,
    model: &HwePcaModel,
) -> Result<PathBuf, DatasetOutputError> {
    prepare_output_path(summary_path)?;
    let mut writer = BufWriter::new(File::create(summary_path)?);

    writeln!(writer, "metric\tvalue")?;
    writeln!(writer, "n_samples\t{}", model.n_samples())?;
    writeln!(writer, "n_variants\t{}", model.n_variants())?;
    writeln!(writer, "total_variance\t{}", model.total_variance())?;

    for (idx, variance) in model.explained_variance().iter().copied().enumerate() {
        writeln!(writer, "explained_variance_PC{}\t{}", idx + 1, variance)?;
    }

    let ratios = model.explained_variance_ratio();
    for (idx, ratio) in ratios.into_iter().enumerate() {
        writeln!(writer, "explained_variance_ratio_PC{}\t{}", idx + 1, ratio)?;
    }

    // How the solve terminated, alongside what it produced. The model JSON
    // already carries this, but the summary is the file a person actually
    // opens, and "did this converge" should not require parsing a megabyte of
    // JSON to answer. A fit that stopped short of its tolerance is otherwise
    // indistinguishable here from one that did not.
    if let Some(diagnostics) = model.fit_diagnostics() {
        writeln!(writer, "solver\t{:?}", diagnostics.solver)?;
        writeln!(writer, "converged\t{}", diagnostics.converged)?;
        writeln!(writer, "genome_passes\t{}", diagnostics.passes)?;
        writeln!(writer, "restarts\t{}", diagnostics.restarts)?;
        // Absent rather than zero when a route does not measure a quantity:
        // printing 0.0 for an unmeasured residual reads as perfect convergence.
        if let Some(residual) = diagnostics.max_relative_residual {
            writeln!(writer, "max_relative_residual\t{residual}")?;
        }
        if let Some(delta) = diagnostics.subspace_delta {
            writeln!(writer, "subspace_delta\t{delta}")?;
        }
        if let Some(gap) = diagnostics.boundary_gap {
            // A small gap means PC k and PC k+1 are not individually
            // identified, so the truncation cuts a near-degenerate eigenspace.
            writeln!(writer, "boundary_gap_k_to_k_plus_1\t{gap}")?;
        }
    }

    writer.flush()?;
    Ok(summary_path.to_path_buf())
}

/// Appends a fit-artifact suffix to a user-selected output prefix without
/// interpreting dots in the prefix as a file extension.
pub fn fit_artifact_path(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = OsString::from(prefix.as_os_str());
    path.push(".");
    path.push(suffix);
    PathBuf::from(path)
}

fn prepare_output_path(path: &Path) -> Result<(), io::Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

#[derive(Debug)]
pub enum DatasetBlockSource {
    Plink(PlinkVariantBlockSource),
    Variants(VcfLikeVariantBlockSource),
}

impl VariantBlockSource for DatasetBlockSource {
    type Error = GenotypeIoError;

    fn n_samples(&self) -> usize {
        match self {
            Self::Plink(source) => source.n_samples(),
            Self::Variants(source) => source.n_samples(),
        }
    }

    fn n_variants(&self) -> usize {
        match self {
            Self::Plink(source) => source.n_variants(),
            Self::Variants(source) => source.n_variants(),
        }
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Plink(source) => source.reset().map_err(GenotypeIoError::from),
            Self::Variants(source) => source.reset().map_err(GenotypeIoError::from),
        }
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        match self {
            Self::Plink(source) => source
                .next_block_into(max_variants, storage)
                .map_err(GenotypeIoError::from),
            Self::Variants(source) => source
                .next_block_into(max_variants, storage)
                .map_err(GenotypeIoError::from),
        }
    }

    fn next_standardized_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
        allele_frequencies: &[f64],
        variant_scales: &[f64],
        ld_weights: Option<&[f64]>,
    ) -> Result<Option<usize>, Self::Error> {
        match self {
            Self::Plink(source) => source
                .next_standardized_block_into(
                    max_variants,
                    storage,
                    allele_frequencies,
                    variant_scales,
                    ld_weights,
                )
                .map_err(GenotypeIoError::from),
            Self::Variants(_) => Ok(None),
        }
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        match self {
            Self::Plink(_) => None,
            Self::Variants(source) => source.progress_bytes(),
        }
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        match self {
            Self::Plink(source) => source.progress_variants(),
            Self::Variants(source) => source.progress_variants(),
        }
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        match self {
            Self::Plink(_) => None,
            Self::Variants(source) => source.block_variant_keys(),
        }
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        match self {
            Self::Plink(_) => None,
            Self::Variants(source) => source.take_variant_keys(),
        }
    }

    fn hard_call_packed(&mut self) -> Option<crate::map::fit::HardCallPacked<'_>> {
        match self {
            Self::Plink(source) => source.hard_call_packed(),
            Self::Variants(_) => None,
        }
    }
}

impl DatasetBlockSource {
    pub fn take_selection_outcome(&mut self) -> Option<SelectionOutcome> {
        match self {
            Self::Variants(source) => source.take_selection_outcome(),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct PlinkDataset {
    bed: BedSource,
    bed_path: PathBuf,
    bim_path: PathBuf,
    fam_path: PathBuf,
    samples: Vec<SampleRecord>,
    n_variants: usize,
    bytes_per_variant: usize,
}

impl PlinkDataset {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, PlinkIoError> {
        let bed_path = normalize_path(path.as_ref(), "bed");
        let bim_path = bed_path.with_extension("bim");
        let fam_path = bed_path.with_extension("fam");

        // Opening validates the header, locally and remotely alike.
        let bed = open_bed_source(&bed_path, None)?;

        let samples = read_fam_records(&fam_path)?;
        if samples.is_empty() {
            return Err(PlinkIoError::MalformedRecord {
                path: fam_path.display().to_string(),
                line: 0,
                message: "no samples found in .fam".to_string(),
            });
        }
        let n_samples = samples.len();
        let bytes_per_variant = n_samples.div_ceil(4).max(1);

        let n_variants = count_bim_records(&bim_path)?;
        if n_variants == 0 {
            return Err(PlinkIoError::MalformedRecord {
                path: bim_path.display().to_string(),
                line: 0,
                message: "no variants found in .bim".to_string(),
            });
        }

        let expected_payload = (bytes_per_variant as u64)
            .checked_mul(n_variants as u64)
            .ok_or_else(|| PlinkIoError::TruncatedBed {
                expected: u64::MAX,
                actual: bed.len(),
            })?;
        let actual_payload = bed.len().saturating_sub(PLINK_HEADER_LEN);
        if actual_payload != expected_payload {
            return Err(PlinkIoError::TruncatedBed {
                expected: expected_payload,
                actual: actual_payload,
            });
        }

        Ok(Self {
            bed,
            bed_path,
            bim_path,
            fam_path,
            samples,
            n_variants,
            bytes_per_variant,
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn n_variants(&self) -> usize {
        self.n_variants
    }

    /// The `.bed` bytes: memory-mapped for a local file, ranged reads otherwise.
    pub fn bed_source(&self) -> &BedSource {
        &self.bed
    }

    /// Packed bytes per variant row, `ceil(n_samples / 4)`.
    pub fn bytes_per_variant(&self) -> usize {
        self.bytes_per_variant
    }

    pub fn bed_path(&self) -> &Path {
        &self.bed_path
    }

    pub fn bim_path(&self) -> &Path {
        &self.bim_path
    }

    pub fn fam_path(&self) -> &Path {
        &self.fam_path
    }

    pub fn variant_records(&self) -> Result<PlinkVariantRecordIter, PlinkIoError> {
        let source = open_text_source(&self.bim_path)?;
        Ok(PlinkVariantRecordIter::new(self.bim_path.clone(), source))
    }

    pub fn variant_keys_all(&self) -> Result<Vec<VariantKey>, PlinkIoError> {
        let mut iter = self.variant_records()?;
        let mut keys = Vec::with_capacity(self.n_variants);
        while let Some(result) = iter.next() {
            let record = result?;
            let position =
                record
                    .position
                    .parse::<u64>()
                    .map_err(|err| PlinkIoError::MalformedRecord {
                        path: iter.path().display().to_string(),
                        line: iter.line(),
                        message: format!(
                            "invalid position '{}' for variant {}: {err}",
                            record.position, record.identifier
                        ),
                    })?;
            let key = VariantKey::new_with_alleles(
                &record.chromosome,
                position,
                &record.allele1,
                &record.allele2,
            );
            keys.push(key);
        }
        Ok(keys)
    }

    /// Calls `visit` with the chromosome label and position of every variant, in
    /// `.bim` order, without building keys or owning the columns.
    pub fn for_each_variant_position(
        &self,
        mut visit: impl FnMut(&str, u64),
    ) -> Result<(), PlinkIoError> {
        let mut iter = self.variant_records()?;
        while let Some(result) = iter.next_with(|fields, path, line| {
            let position = fields[3]
                .parse::<u64>()
                .map_err(|err| PlinkIoError::MalformedRecord {
                    path: path.display().to_string(),
                    line,
                    message: format!(
                        "invalid position '{}' for variant {}: {err}",
                        fields[3], fields[1]
                    ),
                })?;
            visit(fields[0], position);
            Ok(())
        }) {
            result?;
        }
        Ok(())
    }

    pub fn into_block_source(self) -> PlinkVariantBlockSource {
        PlinkVariantBlockSource::new(
            self.bed,
            self.bytes_per_variant,
            self.samples.len(),
            self.n_variants,
            None,
            None,
        )
    }

    pub fn block_source(&self) -> PlinkVariantBlockSource {
        self.block_source_with_selection(None, None)
    }

    pub fn block_source_with_selection(
        &self,
        selection: Option<Vec<usize>>,
        match_kinds: Option<Vec<MatchKind>>,
    ) -> PlinkVariantBlockSource {
        PlinkVariantBlockSource::new(
            self.bed.clone(),
            self.bytes_per_variant,
            self.samples.len(),
            self.n_variants,
            selection,
            match_kinds,
        )
    }

    pub fn select_variants(
        &self,
        filter: &VariantFilter,
    ) -> Result<VariantSelection, PlinkIoError> {
        use std::collections::HashSet;

        let mut iter = self.variant_records()?;
        let mut indices = Vec::new();
        let mut keys = Vec::new();
        let mut match_kinds = Vec::new();
        let mut matched = HashSet::new();
        let mut index = 0usize;

        while let Some(result) = iter.next() {
            let record = result?;
            let position =
                record
                    .position
                    .parse::<u64>()
                    .map_err(|err| PlinkIoError::MalformedRecord {
                        path: iter.path().display().to_string(),
                        line: iter.line(),
                        message: format!(
                            "invalid position '{}' for variant {}: {err}",
                            record.position, record.identifier
                        ),
                    })?;

            let key = VariantKey::new_with_alleles(
                &record.chromosome,
                position,
                &record.allele1,
                &record.allele2,
            );
            if let Some((status, requested_key)) = filter.match_key(&key)
                && matched.insert(requested_key.clone())
            {
                indices.push(index);
                keys.push(selected_model_key(status, &requested_key, key));
                match_kinds.push(status);
            }
            index += 1;
        }

        let missing = filter.missing_keys(&matched);
        Ok(VariantSelection {
            indices,
            keys,
            match_kinds,
            missing,
            requested_unique: filter.requested_unique(),
        })
    }

    pub fn select_variants_by_keys(
        &self,
        keys: &[VariantKey],
    ) -> Result<VariantSelection, PlinkIoError> {
        select_plink_variant_records_by_keys(self.variant_records()?, keys)
    }

    pub fn output_path(&self, filename: &str) -> PathBuf {
        if is_remote_path(&self.bed_path) {
            output_path_from_remote_input(&self.bed_path, filename)
        } else {
            output_path_from_local_input(&self.bed_path, filename)
        }
    }
}

pub struct PgenDataset {
    pgen_path: PathBuf,
    pvar_path: PathBuf,
    virtual_plink: VirtualPlink19,
    samples: Vec<SampleRecord>,
    n_variants: usize,
    bytes_per_variant: usize,
}

impl PgenDataset {
    pub fn open(path: &Path, genome_build: GenomeBuild) -> Result<Self, PlinkIoError> {
        Self::open_reading(path, genome_build, false).map(|(dataset, _)| dataset)
    }

    /// The dataset, and when `pvar_rows` is set the loci of its virtual `.bim` rows,
    /// read with the variant plan; otherwise no rows.
    fn open_reading(
        path: &Path,
        genome_build: GenomeBuild,
        pvar_rows: bool,
    ) -> Result<(Self, Vec<PvarRowRun>), PlinkIoError> {
        let (pgen_path, pvar_path, psam_path) = normalize_pgen_paths(path);
        let (virtual_plink, rows) = if pvar_rows {
            open_virtual_plink19_and_pvar_rows_from_paths(
                &pgen_path,
                &pvar_path,
                &psam_path,
                genome_build,
            )?
        } else {
            let plink =
                open_virtual_plink19_from_paths(&pgen_path, &pvar_path, &psam_path, genome_build)?;
            (plink, Vec::new())
        };

        let mut fam_source = virtual_plink.fam_source();
        let samples = read_fam_records_from_source(&psam_path, &mut *fam_source)?;
        if samples.is_empty() {
            return Err(PlinkIoError::MalformedRecord {
                path: psam_path.display().to_string(),
                line: 0,
                message: "no samples found in .psam".to_string(),
            });
        }

        let n_samples = samples.len();
        let bytes_per_variant = n_samples.div_ceil(4).max(1);
        let n_variants = virtual_plink.n_variants();

        let dataset = Self {
            pgen_path,
            pvar_path,
            virtual_plink,
            samples,
            n_variants,
            bytes_per_variant,
        };
        Ok((dataset, rows))
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn n_variants(&self) -> usize {
        self.n_variants
    }

    /// The rows as the PLINK 1 `.bed` bytes they decode to.
    pub fn bed_source(&self) -> BedSource {
        BedSource::from_byte_source(Arc::clone(&self.virtual_plink.bed))
    }

    /// Packed bytes per decoded row, `ceil(n_samples / 4)`.
    pub fn bytes_per_variant(&self) -> usize {
        self.bytes_per_variant
    }

    pub fn pgen_path(&self) -> &Path {
        &self.pgen_path
    }

    pub fn pvar_path(&self) -> &Path {
        &self.pvar_path
    }

    pub fn variant_records(&self) -> Result<PlinkVariantRecordIter, PlinkIoError> {
        let reader = self
            .virtual_plink
            .bim_source()
            .map_err(PlinkIoError::from)?;
        Ok(PlinkVariantRecordIter::from_source(
            self.pvar_path.clone(),
            reader,
        ))
    }

    pub fn variant_keys_all(&self) -> Result<Vec<VariantKey>, PlinkIoError> {
        let mut iter = self.variant_records()?;
        let mut keys = Vec::with_capacity(self.n_variants);
        while let Some(result) = iter.next() {
            let record = result?;
            let position =
                record
                    .position
                    .parse::<u64>()
                    .map_err(|err| PlinkIoError::MalformedRecord {
                        path: iter.path.display().to_string(),
                        line: iter.line,
                        message: format!(
                            "invalid position '{}' for variant {}: {err}",
                            record.position, record.identifier
                        ),
                    })?;
            let key = VariantKey::new_with_alleles(
                &record.chromosome,
                position,
                &record.allele1,
                &record.allele2,
            );
            keys.push(key);
        }
        Ok(keys)
    }

    pub fn block_source(&self) -> PlinkVariantBlockSource {
        self.block_source_with_selection(None, None)
    }

    pub fn block_source_with_selection(
        &self,
        selection: Option<Vec<usize>>,
        match_kinds: Option<Vec<MatchKind>>,
    ) -> PlinkVariantBlockSource {
        let bed = BedSource::from_byte_source(Arc::clone(&self.virtual_plink.bed));
        let mut source = PlinkVariantBlockSource::new(
            bed,
            self.bytes_per_variant,
            self.samples.len(),
            self.n_variants,
            selection,
            match_kinds,
        );
        source.decoded_rows = true;
        source
    }

    pub fn select_variants(
        &self,
        filter: &VariantFilter,
    ) -> Result<VariantSelection, PlinkIoError> {
        use std::collections::HashSet;

        let mut iter = self.variant_records()?;
        let mut indices = Vec::new();
        let mut keys = Vec::new();
        let mut match_kinds = Vec::new();
        let mut matched = HashSet::new();
        let mut index = 0usize;

        while let Some(result) = iter.next() {
            let record = result?;
            let position =
                record
                    .position
                    .parse::<u64>()
                    .map_err(|err| PlinkIoError::MalformedRecord {
                        path: iter.path.display().to_string(),
                        line: iter.line,
                        message: format!(
                            "invalid position '{}' for variant {}: {err}",
                            record.position, record.identifier
                        ),
                    })?;

            let key = VariantKey::new_with_alleles(
                &record.chromosome,
                position,
                &record.allele1,
                &record.allele2,
            );
            if let Some((status, requested_key)) = filter.match_key(&key)
                && matched.insert(requested_key.clone())
            {
                indices.push(index);
                keys.push(selected_model_key(status, &requested_key, key));
                match_kinds.push(status);
            }
            index += 1;
        }

        let missing = filter.missing_keys(&matched);
        Ok(VariantSelection {
            indices,
            keys,
            match_kinds,
            missing,
            requested_unique: filter.requested_unique(),
        })
    }

    pub fn select_variants_by_keys(
        &self,
        keys: &[VariantKey],
    ) -> Result<VariantSelection, PlinkIoError> {
        select_plink_variant_records_by_keys(self.variant_records()?, keys)
    }

    pub fn output_path(&self, filename: &str) -> PathBuf {
        output_path_from_local_input(&self.pgen_path, filename)
    }
}

impl fmt::Debug for PgenDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PgenDataset")
            .field("pgen_path", &self.pgen_path)
            .field("n_samples", &self.n_samples())
            .field("n_variants", &self.n_variants)
            .finish()
    }
}

fn select_plink_variant_records_by_keys(
    mut iter: PlinkVariantRecordIter,
    requested_keys: &[VariantKey],
) -> Result<VariantSelection, PlinkIoError> {
    let mut selector = ModelKeySelector::new(requested_keys);
    while let Some(result) = iter.next_key() {
        selector.observe(result?);
    }
    Ok(selector.finish())
}

/// Matches a dataset's variant keys, offered in file order, to a model's keys,
/// and lists the matches in model order.
struct ModelKeySelector<'a> {
    positions: ahash::AHashMap<(&'a str, u64), usize>,
    unique_keys: Vec<&'a VariantKey>,
    next_at_position: Vec<usize>,
    matched_indices: Vec<Option<usize>>,
    matched_keys: Vec<Option<VariantKey>>,
    matched_kinds: Vec<MatchKind>,
    dataset_index: usize,
    /// Allele matches made without ambiguity, by kind: the evidence for how the
    /// dataset orders alleles against the model.
    exact_matches: usize,
    swap_matches: usize,
    /// Records at loci holding one allele pair in both orientations, settled by
    /// `resolve_ambiguous` once the whole dataset has been seen.
    ambiguous: Vec<AmbiguousRecord>,
    /// Records that matched a model variant another record of the opposite
    /// orientation already holds: two dataset rows at one locus with the same
    /// allele pair reversed. The convention settles which row is the variant.
    contested: Vec<ContestedRecord>,
    /// Records at a requested position that name one allele, with their indices.
    one_allele: Vec<(usize, VariantKey)>,
}

/// True when the two alleles are one insertion or deletion: different lengths,
/// the shorter a prefix of the longer, as normalized indels share their anchor
/// base. Reversing such a pair names a different variant (the deletion for the
/// insertion), unlike a SNP, whose reversed pair is the same site.
fn is_indel_pair(alleles: &(String, String)) -> bool {
    let (a, b) = alleles;
    a.len() != b.len() && (a.starts_with(b.as_str()) || b.starts_with(a.as_str()))
}

/// The allele a record names alone, and whether it stands first. `0` in a `.bim` and
/// [`UNSEEN`] elsewhere are written for an allele that nobody in the dataset carries.
fn lone_allele(key: &VariantKey) -> Option<(&str, bool)> {
    let (first, second) = key.alleles.as_ref()?;
    let unseen = |allele: &str| matches!(allele, "0" | UNSEEN);
    match (unseen(first), unseen(second)) {
        (false, true) => Some((first.as_str(), true)),
        (true, false) => Some((second.as_str(), false)),
        _ => None,
    }
}

/// A dataset record matching a model variant that an earlier record of the
/// other orientation holds.
struct ContestedRecord {
    dataset_index: usize,
    key: VariantKey,
    slot: usize,
    kind: MatchKind,
}

/// A dataset record matching one model variant exactly and another swapped.
struct AmbiguousRecord {
    dataset_index: usize,
    key: VariantKey,
    exact_slot: usize,
    swap_slot: usize,
}

/// Share of unambiguous allele matches, in percent, that must agree for their
/// allele order to count as the dataset's convention. A plink2 .bim against a
/// model fit on a VCF, or a dataset against a model fit on the same format,
/// agrees on essentially every site; a .bim ordering alleles by frequency does
/// not, and there the convention would decide ambiguous loci by chance.
const ALLELE_ORDER_CONVENTION_PERCENT: usize = 99;

impl<'a> ModelKeySelector<'a> {
    fn new(requested_keys: &'a [VariantKey]) -> Self {
        // Index coordinates once and borrow the model's strings. Allele candidates
        // at the same locus form short linked lists in contiguous storage, avoiding
        // three cloned string-key maps and three probes for every dataset marker.
        let mut positions = ahash::AHashMap::with_capacity(requested_keys.len());
        let mut unique_keys = Vec::with_capacity(requested_keys.len());
        let mut next_at_position = Vec::with_capacity(requested_keys.len());
        for key in requested_keys {
            let coordinate = (key.chromosome.as_str(), key.position);
            let head = positions.get(&coordinate).copied().unwrap_or(usize::MAX);
            let mut slot = head;
            while slot != usize::MAX && unique_keys[slot] != key {
                slot = next_at_position[slot];
            }
            if slot == usize::MAX {
                positions.insert(coordinate, unique_keys.len());
                next_at_position.push(head);
                unique_keys.push(key);
            }
        }

        let requested_unique = unique_keys.len();
        Self {
            positions,
            unique_keys,
            next_at_position,
            matched_indices: vec![None; requested_unique],
            matched_keys: vec![None; requested_unique],
            matched_kinds: vec![MatchKind::Exact; requested_unique],
            dataset_index: 0,
            exact_matches: 0,
            swap_matches: 0,
            ambiguous: Vec::new(),
            contested: Vec::new(),
            one_allele: Vec::new(),
        }
    }

    /// Offers the dataset's next variant key.
    fn observe(&mut self, key: VariantKey) {
        let mut slot = self
            .positions
            .get(&(key.chromosome.as_str(), key.position))
            .copied()
            .unwrap_or(usize::MAX);
        let at_model_position = slot != usize::MAX;
        let (mut exact, mut wildcard, mut swap) = (None, None, None);
        while slot != usize::MAX {
            let requested = self.unique_keys[slot];
            if requested.alleles == key.alleles {
                exact = Some(slot);
            } else if requested.alleles.is_none() {
                wildcard = Some(slot);
            } else if requested
                .alleles
                .as_ref()
                .zip(key.alleles.as_ref())
                .is_some_and(|((a, b), (r, s))| a == s && b == r)
            {
                swap = Some(slot);
            }
            slot = self.next_at_position[slot];
        }

        if at_model_position
            && exact.is_none()
            && swap.is_none()
            && lone_allele(&key).is_some()
        {
            self.one_allele.push((self.dataset_index, key));
            self.dataset_index += 1;
            return;
        }

        if let (Some(exact_slot), Some(swap_slot), None) = (exact, swap, wildcard) {
            // The locus holds one allele pair in both orientations, such as an
            // insertion and a deletion at one position, and this record matches
            // one of them exactly and the other swapped. Which one it is depends
            // on how the dataset orders alleles against the model, which only
            // the whole scan shows.
            self.ambiguous.push(AmbiguousRecord {
                dataset_index: self.dataset_index,
                key,
                exact_slot,
                swap_slot,
            });
            self.dataset_index += 1;
            return;
        }

        let matched = exact
            .map(|slot| (slot, MatchKind::Exact))
            .or(wildcard.map(|slot| (slot, MatchKind::Wildcard)))
            .or(swap.map(|slot| (slot, MatchKind::Swap)));
        if let Some((slot, kind)) = matched {
            if self.matched_indices[slot].is_none() {
                if key.alleles.is_some() {
                    match kind {
                        MatchKind::Exact => self.exact_matches += 1,
                        MatchKind::Swap => self.swap_matches += 1,
                        MatchKind::Wildcard => {}
                    }
                }
                self.assign(slot, kind, key, self.dataset_index);
            } else if kind != MatchKind::Wildcard && self.matched_kinds[slot] != kind {
                // The locus holds this allele pair in both orders as two dataset
                // rows, and the earlier row took the model variant. File order
                // says nothing about which row is that variant; the dataset's
                // allele-order convention does, once the whole scan shows it.
                self.contested.push(ContestedRecord {
                    dataset_index: self.dataset_index,
                    key,
                    slot,
                    kind,
                });
            }
        }
        self.dataset_index += 1;
    }

    /// The allele-order convention the unambiguous matches show, if any.
    fn prevailing_kind(&self) -> Option<MatchKind> {
        let allele_matches = self.exact_matches + self.swap_matches;
        let convention = |matches: usize| {
            allele_matches > 0 && matches * 100 >= allele_matches * ALLELE_ORDER_CONVENTION_PERCENT
        };
        if convention(self.swap_matches) {
            Some(MatchKind::Swap)
        } else if convention(self.exact_matches) {
            Some(MatchKind::Exact)
        } else {
            None
        }
    }

    /// Under a decisive convention, the row in the prevailing orientation is the
    /// model's variant at a locus two rows claim, whichever came first. Against
    /// a model fit on a VCF, a plink2 .bim lists the insertion T>TA as TA,T and
    /// the deletion as T,TA: the reversed row is the model's (T,TA), and the row
    /// in file order that happened to spell it the same way is the other variant.
    /// Without a convention the first claim stands, as before.
    fn resolve_contested(&mut self) {
        let Some(prevailing) = self.prevailing_kind() else {
            self.contested.clear();
            return;
        };
        let contested = std::mem::take(&mut self.contested);
        let count = contested.len();
        let mut replaced = 0usize;
        for record in contested {
            if record.kind == prevailing && self.matched_kinds[record.slot] != prevailing {
                self.assign(record.slot, record.kind, record.key, record.dataset_index);
                replaced += 1;
            }
        }
        if count > 0 {
            eprintln!(
                "> Model-key selection: {count} model variant(s) were claimed by two dataset rows of opposite allele order; the dataset's convention decided {replaced} against file order."
            );
        }
        // A lone row that matches an indel only in the minority orientation is
        // the other variant at its locus: against a model fit on a VCF, a
        // plink2 .bim's T,TA is the deletion, not the model's insertion (T,TA),
        // when 99% of the dataset lists alleles reversed. Its counted allele
        // frequency contradicts the model's, so it counts as absent. A SNP in
        // the minority orientation is still the same site and keeps its match.
        let mut absent = 0usize;
        for slot in 0..self.unique_keys.len() {
            let kind = self.matched_kinds[slot];
            if self.matched_indices[slot].is_some()
                && kind != prevailing
                && kind != MatchKind::Wildcard
                && self.unique_keys[slot]
                    .alleles
                    .as_ref()
                    .is_some_and(is_indel_pair)
            {
                self.matched_indices[slot] = None;
                self.matched_keys[slot] = None;
                absent += 1;
            }
        }
        if absent > 0 {
            eprintln!(
                "> Model-key selection: {absent} indel(s) matched only against the dataset's allele-order convention are absent."
            );
        }
    }

    fn assign(&mut self, slot: usize, kind: MatchKind, key: VariantKey, dataset_index: usize) {
        self.matched_indices[slot] = Some(dataset_index);
        self.matched_keys[slot] = Some(selected_model_key(kind, self.unique_keys[slot], key));
        self.matched_kinds[slot] = kind;
    }

    /// Settles the records at loci holding one allele pair in both orientations.
    ///
    /// A dataset and a model each order alleles by one convention: a VCF and a
    /// .pvar list REF then ALT, a plink2 .bim ALT then REF, and a model keeps
    /// the order of the data it was fit on. The unambiguous matches show whether
    /// the two conventions agree (almost every match exact) or are reversed
    /// (almost every match swapped), and that decides which record is which
    /// variant: against a model fit on a VCF, a plink2 .bim's T>TA (keyed TA,T)
    /// is the model's insertion (T,TA) by swap, never its deletion (TA,T). Model
    /// keys carry no variant IDs to consult, so a dataset whose allele order
    /// follows no convention, such as a .bim ordering alleles by frequency,
    /// leaves only the order within the locus: each record takes the earliest
    /// model variant not already held by a record of the other orientation.
    fn resolve_ambiguous(&mut self) {
        if self.ambiguous.is_empty() {
            return;
        }
        let allele_matches = self.exact_matches + self.swap_matches;
        let prevailing = self.prevailing_kind();

        let records = std::mem::take(&mut self.ambiguous);
        let count = records.len();
        let mut matched = 0usize;
        for record in records {
            let exact = (record.exact_slot, MatchKind::Exact);
            let swap = (record.swap_slot, MatchKind::Swap);
            let chosen = match prevailing {
                Some(kind) => {
                    let (slot, kind) = if kind == MatchKind::Swap { swap } else { exact };
                    self.matched_indices[slot].is_none().then_some((slot, kind))
                }
                None => {
                    let ordered = if record.swap_slot < record.exact_slot {
                        [swap, exact]
                    } else {
                        [exact, swap]
                    };
                    let mut chosen = None;
                    for (slot, kind) in ordered {
                        if self.matched_indices[slot].is_none() {
                            chosen = Some((slot, kind));
                            break;
                        }
                        if self.matched_kinds[slot] == kind {
                            // A record with this key already holds the slot:
                            // this one is a duplicate and matches nothing.
                            break;
                        }
                    }
                    chosen
                }
            };
            if let Some((slot, kind)) = chosen {
                self.assign(slot, kind, record.key, record.dataset_index);
                matched += 1;
            }
        }

        let rule = match prevailing {
            Some(MatchKind::Swap) => format!(
                "the dataset's reversed allele order ({} of {} unambiguous matches swapped)",
                self.swap_matches, allele_matches
            ),
            Some(_) => format!(
                "the dataset's shared allele order ({} of {} unambiguous matches exact)",
                self.exact_matches, allele_matches
            ),
            None => format!(
                "order within the locus, as {} exact and {} swapped unambiguous matches show no allele-order convention",
                self.exact_matches, self.swap_matches
            ),
        };
        eprintln!(
            "> Model-key selection: {count} dataset variant(s) sit at loci holding one allele pair in both orientations; matched {matched} by {rule}."
        );
    }

    /// Gives each record that names one allele to every model variant at its position
    /// with that allele, by the rule that scores such a record ([`unseen_allele`]),
    /// where no record that names both alleles holds the variant. Everyone called there
    /// has two copies of the allele. An insertion or a deletion stays absent: one of its
    /// alleles alone does not tell it from its reverse.
    fn place_one_allele_records(&mut self) {
        let records = std::mem::take(&mut self.one_allele);
        if records.is_empty() {
            return;
        }
        let count = records.len();
        let (mut placed, mut unused) = (0usize, 0usize);
        for (dataset_index, key) in records {
            let Some((known, known_is_first)) = lone_allele(&key) else {
                continue;
            };
            let placed_before = placed;
            let mut slot = self.positions[&(key.chromosome.as_str(), key.position)];
            while slot != usize::MAX {
                let kind = match &self.unique_keys[slot].alleles {
                    None => Some(MatchKind::Wildcard),
                    Some(pair) if is_indel_pair(pair) => None,
                    Some((a, b)) => unseen_allele(known, a, b).map(|_| {
                        if (trimmed(a, b).0 == known) == known_is_first {
                            MatchKind::Exact
                        } else {
                            MatchKind::Swap
                        }
                    }),
                };
                if let Some(kind) = kind
                    && self.matched_indices[slot].is_none()
                {
                    self.assign(slot, kind, key.clone(), dataset_index);
                    placed += 1;
                }
                slot = self.next_at_position[slot];
            }
            unused += usize::from(placed == placed_before);
        }
        eprintln!(
            "> Model-key selection: {count} dataset variant(s) at model positions name one allele; {placed} model variant(s) take their calls from them, and {unused} of them match none."
        );
    }

    fn finish(mut self) -> VariantSelection {
        self.resolve_contested();
        self.resolve_ambiguous();
        self.place_one_allele_records();
        let Self {
            unique_keys,
            matched_indices,
            mut matched_keys,
            matched_kinds,
            ..
        } = self;
        let requested_unique = unique_keys.len();
        let mut indices = Vec::with_capacity(requested_unique);
        let mut keys = Vec::with_capacity(requested_unique);
        let mut match_kinds = Vec::with_capacity(requested_unique);
        let mut missing = Vec::new();

        for (slot, requested_key) in unique_keys.into_iter().enumerate() {
            if let (Some(index), Some(stored_key)) =
                (matched_indices[slot], matched_keys[slot].take())
            {
                indices.push(index);
                keys.push(stored_key);
                match_kinds.push(matched_kinds[slot]);
            } else {
                missing.push(requested_key.clone());
            }
        }

        VariantSelection {
            indices,
            keys,
            match_kinds,
            missing,
            requested_unique,
        }
    }
}

pub struct PlinkVariantRecordIter {
    path: PathBuf,
    reader: Box<dyn TextSource>,
    line: usize,
}

impl PlinkVariantRecordIter {
    fn new(path: PathBuf, reader: Box<dyn TextSource>) -> Self {
        Self {
            path,
            reader,
            line: 0,
        }
    }

    fn from_source(path: PathBuf, reader: Box<dyn TextSource>) -> Self {
        Self::new(path, reader)
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn line(&self) -> usize {
        self.line
    }
}

impl fmt::Debug for PlinkVariantRecordIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlinkVariantRecordIter")
            .field("path", &self.path)
            .field("line", &self.line)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct PlinkVariantRecord {
    pub chromosome: String,
    pub identifier: String,
    pub genetic_distance: String,
    pub position: String,
    pub allele1: String,
    pub allele2: String,
}

impl PlinkVariantRecordIter {
    fn next_with<T>(
        &mut self,
        parse: impl FnOnce([&str; 6], &Path, usize) -> Result<T, PlinkIoError>,
    ) -> Option<Result<T, PlinkIoError>> {
        loop {
            match self.reader.next_line() {
                Ok(Some(line)) => {
                    self.line += 1;
                    if line.iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    let fields = match first_six_fields(line) {
                        Ok(Some(fields)) => fields,
                        Ok(None) => {
                            return Some(Err(PlinkIoError::MalformedRecord {
                                path: self.path.display().to_string(),
                                line: self.line,
                                message: "expected 6 whitespace-delimited fields".to_string(),
                            }));
                        }
                        Err(err) => {
                            return Some(Err(PlinkIoError::Utf8 {
                                path: self.path.display().to_string(),
                                source: err,
                            }));
                        }
                    };
                    return Some(parse(fields, &self.path, self.line));
                }
                Ok(None) => return None,
                Err(err) => return Some(Err(err.into())),
            }
        }
    }

    fn next_key(&mut self) -> Option<Result<VariantKey, PlinkIoError>> {
        self.next_with(|fields, path, line| {
            let position =
                fields[3]
                    .parse::<u64>()
                    .map_err(|err| PlinkIoError::MalformedRecord {
                        path: path.display().to_string(),
                        line,
                        message: format!(
                            "invalid position '{}' for variant {}: {err}",
                            fields[3], fields[1]
                        ),
                    })?;
            Ok(VariantKey::new_with_alleles(
                fields[0], position, fields[4], fields[5],
            ))
        })
    }
}

impl Iterator for PlinkVariantRecordIter {
    type Item = Result<PlinkVariantRecord, PlinkIoError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with(|fields, _, _| {
            Ok(PlinkVariantRecord {
                chromosome: fields[0].to_owned(),
                identifier: fields[1].to_owned(),
                genetic_distance: fields[2].to_owned(),
                position: fields[3].to_owned(),
                allele1: fields[4].to_owned(),
                allele2: fields[5].to_owned(),
            })
        })
    }
}

/// The selected rows of a remote `.bed`, downloaded once, or of a PGEN, decoded
/// once, into one buffer that stands in for a local mapping. Rows adjacent in
/// the file get adjacent slots and an unused slot separates rows that are not,
/// so a packed kernel finds the same runs of rows, and the same bytes, that it
/// finds on the mapping.
#[derive(Debug)]
struct CompactRows {
    payload: Vec<u8>,
    /// Slot of each selected row, in selection order; without a selection
    /// every row was read in file order and is its own slot.
    slots: Option<Vec<usize>>,
    n_slots: usize,
}

#[derive(Debug)]
pub struct PlinkVariantBlockSource {
    bed: BedSource,
    /// The rows this pass still reads, planned against a remote BED on first
    /// read and dropped when the cursor rewinds.
    planned: Option<BedSource>,
    /// A remote BED's selected rows, downloaded, or a PGEN's, decoded, for the
    /// packed and fused decoders when memory allows, and kept for every pass:
    /// `None` until tried, and `Some(None)` once declined or failed, which is
    /// not retried.
    compact: Option<Option<CompactRows>>,
    /// Whether the rows are decoded from a PGEN, which offers no mapping to
    /// borrow, so that without compact rows the packed decoders cannot run and
    /// a fit decodes every row to f64 only to pack it again.
    decoded_rows: bool,
    bytes_per_variant: usize,
    physical_n_samples: usize,
    sample_selection: Option<Vec<usize>>,
    sample_byte_masks: Option<Vec<u8>>,
    total_variants: usize,
    selection: Option<Vec<usize>>,
    match_kinds: Option<Vec<MatchKind>>,
    cursor: usize,
    buffer: Vec<u8>,
}

impl PlinkVariantBlockSource {
    fn new(
        bed: BedSource,
        bytes_per_variant: usize,
        n_samples: usize,
        n_variants: usize,
        selection: Option<Vec<usize>>,
        match_kinds: Option<Vec<MatchKind>>,
    ) -> Self {
        Self {
            bed,
            planned: None,
            compact: None,
            decoded_rows: false,
            bytes_per_variant,
            physical_n_samples: n_samples,
            sample_selection: None,
            sample_byte_masks: None,
            total_variants: n_variants,
            selection,
            match_kinds,
            cursor: 0,
            buffer: Vec::new(),
        }
    }

    /// Plans the rows from the cursor to the end of the pass against a remote
    /// BED, so that requests cover only those rows and run ahead of the
    /// decoder. A mapped BED is read directly and needs no plan.
    fn plan_remote_rows(&mut self) -> Result<(), PlinkIoError> {
        if self.planned.is_some()
            || matches!(self.compact, Some(Some(_)))
            || !self.bed.supports_read_plan()
        {
            return Ok(());
        }
        // Out-of-range indices stay out of the plan; the block that reaches
        // one reports it before reading.
        let rows: Vec<u64> = match &self.selection {
            Some(indices) => indices
                .iter()
                .skip(self.cursor)
                .filter(|&&index| index < self.total_variants)
                .map(|&index| index as u64)
                .collect(),
            None => (self.cursor as u64..self.total_variants as u64).collect(),
        };
        self.planned = Some(
            self.bed
                .with_read_plan(&rows, self.bytes_per_variant as u64)?,
        );
        Ok(())
    }

    /// Downloads a remote BED's selected rows, or decodes a PGEN's, into
    /// [`CompactRows`] when they fit in a quarter of available memory, so that
    /// the packed and fused decoders run on them exactly as on a mapping. A
    /// mapped or whole BED needs no copy, and a selection with an out-of-range
    /// row keeps streaming, so the decoder that reaches the row reports it as it
    /// would locally.
    fn ensure_compact_rows(&mut self) -> Result<(), PlinkIoError> {
        if self.compact.is_some() || !(self.bed.supports_read_plan() || self.decoded_rows) {
            return Ok(());
        }
        // One attempt: rows that do not fit, or fail to download, stay streamed.
        self.compact = Some(None);
        let bytes_per_variant = self.bytes_per_variant;
        let (rows, slots): (Vec<u64>, Option<Vec<usize>>) = match &self.selection {
            Some(indices) => {
                if indices.iter().any(|&index| index >= self.total_variants) {
                    return Ok(());
                }
                let mut slots = Vec::with_capacity(indices.len());
                let mut slot = 0usize;
                for (position, &index) in indices.iter().enumerate() {
                    if position > 0 && index != indices[position - 1] + 1 {
                        slot += 1;
                    }
                    slots.push(slot);
                    slot += 1;
                }
                (indices.iter().map(|&index| index as u64).collect(), Some(slots))
            }
            None => ((0..self.total_variants as u64).collect(), None),
        };
        let n_slots = match &slots {
            Some(slots) => slots.last().map_or(0, |&last| last + 1),
            None => rows.len(),
        };
        let Some(payload_len) = n_slots.checked_mul(bytes_per_variant) else {
            return Ok(());
        };
        let held = (rows.len() as u64).saturating_mul(bytes_per_variant as u64);
        let (_, available) = crate::memory::memory_bytes();
        if held > available / 4 {
            return Ok(());
        }
        // The slots between non-adjacent rows are never read, and a zeroed
        // allocation leaves their pages uncommitted.
        let mut payload = vec![0u8; payload_len];
        if self.decoded_rows {
            // Every row decodes with one read of them all, on the rayon pool. A read
            // that fails leaves every row to the streaming decoder, which reports the
            // failure at the row where it occurs.
            let offsets: Vec<u64> = rows
                .iter()
                .map(|&row| PLINK_HEADER_LEN + row * bytes_per_variant as u64)
                .collect();
            let slot_rows = payload.chunks_exact_mut(bytes_per_variant);
            let mut dsts: Vec<&mut [u8]> = match &slots {
                Some(slots) => {
                    let mut read = slots.iter().copied().peekable();
                    slot_rows
                        .enumerate()
                        .filter_map(|(slot, row)| read.next_if_eq(&slot).map(|_| row))
                        .collect()
                }
                None => slot_rows.collect(),
            };
            if self
                .bed
                .byte_source()
                .read_ranges(&offsets, &mut dsts)
                .is_err()
            {
                return Ok(());
            }
        } else {
            let planned = self.bed.with_read_plan(&rows, bytes_per_variant as u64)?;
            for (position, &row) in rows.iter().enumerate() {
                let slot = slots.as_ref().map_or(position, |slots| slots[position]);
                let start = slot * bytes_per_variant;
                planned.read_at(
                    PLINK_HEADER_LEN + row * bytes_per_variant as u64,
                    &mut payload[start..start + bytes_per_variant],
                )?;
            }
        }
        self.compact = Some(Some(CompactRows {
            payload,
            slots,
            n_slots,
        }));
        Ok(())
    }

    /// The packed rows the decoders read, how many rows they span, and where
    /// each selected row is among them: a mapping (or a remote BED held whole)
    /// is indexed by the selection itself, and downloaded rows by their slots.
    fn packed_rows(&self) -> Option<(&[u8], usize, Option<&[usize]>)> {
        let total_bytes = self.bytes_per_variant.checked_mul(self.total_variants)?;
        if let Some(data) = self.bed.mmap_slice(PLINK_HEADER_LEN as usize, total_bytes) {
            return Some((data, self.total_variants, self.selection.as_deref()));
        }
        let compact = self.compact.as_ref()?.as_ref()?;
        Some((&compact.payload, compact.n_slots, compact.slots.as_deref()))
    }

    pub(crate) fn select_samples(&mut self, indices: Vec<usize>) -> Result<(), PlinkIoError> {
        if indices.is_empty() {
            return Err(PlinkIoError::InvalidHeader(
                "sample selection must retain at least one row".into(),
            ));
        }
        if indices.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(PlinkIoError::InvalidHeader(
                "sample selection indices must be strictly increasing".into(),
            ));
        }
        if indices.last().copied().unwrap_or(0) >= self.physical_n_samples {
            return Err(PlinkIoError::InvalidHeader(format!(
                "sample selection exceeds dataset bounds ({})",
                self.physical_n_samples
            )));
        }

        let is_identity = indices.len() == self.physical_n_samples
            && indices.iter().copied().eq(0..self.physical_n_samples);
        if is_identity {
            self.sample_selection = None;
            self.sample_byte_masks = None;
        } else {
            let mut masks = vec![0u8; self.bytes_per_variant];
            for &physical in &indices {
                masks[physical / 4] |= 1 << (physical % 4);
            }
            self.sample_selection = Some(indices);
            self.sample_byte_masks = Some(masks);
        }
        self.cursor = 0;
        self.planned = None;
        Ok(())
    }
}

impl VariantBlockSource for PlinkVariantBlockSource {
    type Error = PlinkIoError;

    fn n_samples(&self) -> usize {
        self.sample_selection
            .as_deref()
            .map_or(self.physical_n_samples, <[usize]>::len)
    }

    fn n_variants(&self) -> usize {
        self.selection
            .as_ref()
            .map(|indices| indices.len())
            .unwrap_or(self.total_variants)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.cursor = 0;
        self.planned = None;
        Ok(())
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if max_variants == 0 {
            return Ok(0);
        }
        self.ensure_compact_rows()?;
        self.plan_remote_rows()?;
        if let Some(selection) = &self.selection {
            let remaining = selection.len().saturating_sub(self.cursor);
            if remaining == 0 {
                return Ok(0);
            }
            let ncols = remaining.min(max_variants);
            let slice = &selection[self.cursor..self.cursor + ncols];
            let table = decode_table();
            let nrows = self.n_samples();
            let output_len = nrows.checked_mul(ncols).ok_or_else(|| {
                PlinkIoError::InvalidHeader("PLINK decode output length overflow".into())
            })?;
            if storage.len() < output_len {
                return Err(PlinkIoError::InvalidHeader(format!(
                    "PLINK decode storage is too small: need {output_len} values, found {}",
                    storage.len()
                )));
            }
            if let Some(&invalid) = slice.iter().find(|&&index| index >= self.total_variants) {
                return Err(PlinkIoError::InvalidHeader(format!(
                    "variant index {invalid} exceeds dataset bounds ({})",
                    self.total_variants
                )));
            }

            // A local BED is already memory-mapped, and a remote BED's selected
            // rows may have been downloaded. Decode selected columns directly
            // from those bytes, in parallel, instead of issuing one `pread` and
            // one serial decode for every non-contiguous marker. Evenly spaced
            // marker budgets are intentionally non-contiguous; at biobank scale
            // the old path turned a single mmap traversal into tens of
            // thousands of tiny reads before arithmetic could begin.
            self.bytes_per_variant
                .checked_mul(self.total_variants)
                .ok_or_else(|| {
                    PlinkIoError::InvalidHeader("PLINK BED payload length overflow".into())
                })?;
            if let Some((data, _, Some(rows))) = self.packed_rows() {
                let rows = &rows[self.cursor..self.cursor + ncols];
                let bytes_per_variant = self.bytes_per_variant;
                let physical_n_samples = self.physical_n_samples;
                let sample_byte_masks = self.sample_byte_masks.as_deref();
                let kinds = self
                    .match_kinds
                    .as_ref()
                    .map(|values| &values[self.cursor..self.cursor + ncols]);
                if nrows > 0 {
                    storage[..output_len]
                        .par_chunks_mut(nrows)
                        .enumerate()
                        .for_each(|(logical, dest)| {
                            let physical = rows[logical];
                            let start = physical * bytes_per_variant;
                            let bytes = &data[start..start + bytes_per_variant];
                            decode_plink_variant_rows(
                                bytes,
                                dest,
                                physical_n_samples,
                                sample_byte_masks,
                                table,
                            );
                            if kinds.is_some_and(|values| values[logical] == MatchKind::Swap) {
                                swap_plink_dosages(dest);
                            }
                        });
                }
                self.cursor += ncols;
                return Ok(ncols);
            }

            let mut emitted = 0usize;

            while emitted < ncols {
                let current_index = slice[emitted];
                if current_index >= self.total_variants {
                    return Err(PlinkIoError::InvalidHeader(format!(
                        "variant index {current_index} exceeds dataset bounds ({})",
                        self.total_variants
                    )));
                }

                let mut run = 1usize;
                while emitted + run < ncols && slice[emitted + run] == current_index + run {
                    run += 1;
                }

                let block_bytes = (self.bytes_per_variant as u64)
                    .checked_mul(run as u64)
                    .ok_or_else(|| PlinkIoError::TruncatedBed {
                        expected: u64::MAX,
                        actual: self.bed.len(),
                    })?;

                let offset = PLINK_HEADER_LEN
                    .checked_add((current_index as u64) * (self.bytes_per_variant as u64))
                    .ok_or_else(|| PlinkIoError::TruncatedBed {
                        expected: u64::MAX,
                        actual: self.bed.len(),
                    })?;

                let end =
                    offset
                        .checked_add(block_bytes)
                        .ok_or_else(|| PlinkIoError::TruncatedBed {
                            expected: u64::MAX,
                            actual: self.bed.len(),
                        })?;
                if end > self.bed.len() {
                    return Err(PlinkIoError::TruncatedBed {
                        expected: block_bytes,
                        actual: self.bed.len().saturating_sub(offset),
                    });
                }

                let needed = block_bytes as usize;
                self.buffer.resize(needed, 0);
                let bed = self.planned.as_ref().unwrap_or(&self.bed);
                bed.read_at(offset, &mut self.buffer[..])?;

                let kinds_slice = self
                    .match_kinds
                    .as_ref()
                    .map(|k| &k[self.cursor..self.cursor + ncols]);

                for local in 0..run {
                    let bytes_start = local * self.bytes_per_variant;
                    let bytes_end = bytes_start + self.bytes_per_variant;
                    let bytes = &self.buffer[bytes_start..bytes_end];
                    let dest_offset = (emitted + local) * nrows;
                    let dest = &mut storage[dest_offset..dest_offset + nrows];
                    decode_plink_variant_rows(
                        bytes,
                        dest,
                        self.physical_n_samples,
                        self.sample_byte_masks.as_deref(),
                        table,
                    );

                    if let Some(kinds) = kinds_slice
                        && kinds[emitted + local] == MatchKind::Swap
                    {
                        swap_plink_dosages(dest);
                    }
                }

                emitted += run;
            }

            self.cursor += ncols;
            Ok(ncols)
        } else {
            let remaining = self.total_variants.saturating_sub(self.cursor);
            if remaining == 0 {
                return Ok(0);
            }

            let ncols = remaining.min(max_variants);
            let block_bytes = (self.bytes_per_variant as u64)
                .checked_mul(ncols as u64)
                .ok_or_else(|| PlinkIoError::TruncatedBed {
                    expected: u64::MAX,
                    actual: self.bed.len(),
                })?;

            let offset = PLINK_HEADER_LEN
                .checked_add((self.cursor as u64) * (self.bytes_per_variant as u64))
                .ok_or_else(|| PlinkIoError::TruncatedBed {
                    expected: u64::MAX,
                    actual: self.bed.len(),
                })?;

            let end =
                offset
                    .checked_add(block_bytes)
                    .ok_or_else(|| PlinkIoError::TruncatedBed {
                        expected: u64::MAX,
                        actual: self.bed.len(),
                    })?;
            if end > self.bed.len() {
                return Err(PlinkIoError::TruncatedBed {
                    expected: block_bytes,
                    actual: self.bed.len().saturating_sub(offset),
                });
            }

            let needed = block_bytes as usize;
            self.buffer.resize(needed, 0);

            let bed = self.planned.as_ref().unwrap_or(&self.bed);
            bed.read_at(offset, &mut self.buffer[..])?;

            let table = decode_table();
            let nrows = self.n_samples();
            let output_len = nrows.checked_mul(ncols).ok_or_else(|| {
                PlinkIoError::InvalidHeader("PLINK decode output length overflow".into())
            })?;
            if storage.len() < output_len {
                return Err(PlinkIoError::InvalidHeader(format!(
                    "PLINK decode storage is too small: need {output_len} values, found {}",
                    storage.len()
                )));
            }
            if nrows > 0 {
                let bytes_per_variant = self.bytes_per_variant;
                let physical_n_samples = self.physical_n_samples;
                let sample_byte_masks = self.sample_byte_masks.as_deref();
                self.buffer
                    .par_chunks(bytes_per_variant)
                    .zip(storage[..output_len].par_chunks_mut(nrows))
                    .for_each(|(bytes, dest)| {
                        decode_plink_variant_rows(
                            bytes,
                            dest,
                            physical_n_samples,
                            sample_byte_masks,
                            table,
                        );
                    });
            }

            self.cursor += ncols;
            Ok(ncols)
        }
    }

    fn next_standardized_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
        allele_frequencies: &[f64],
        variant_scales: &[f64],
        ld_weights: Option<&[f64]>,
    ) -> Result<Option<usize>, Self::Error> {
        if max_variants == 0 {
            return Ok(Some(0));
        }

        let logical_variants = self.n_variants();
        let remaining = logical_variants.saturating_sub(self.cursor);
        if remaining == 0 {
            return Ok(Some(0));
        }
        let ncols = remaining.min(max_variants);
        if allele_frequencies.len() < ncols || variant_scales.len() < ncols {
            return Err(PlinkIoError::InvalidHeader(format!(
                "PLINK fused decode needs {ncols} variant statistics, found {} frequencies and {} scales",
                allele_frequencies.len(),
                variant_scales.len()
            )));
        }
        if ld_weights.is_some_and(|weights| weights.len() < ncols) {
            return Err(PlinkIoError::InvalidHeader(format!(
                "PLINK fused decode needs {ncols} LD weights"
            )));
        }

        let nrows = self.n_samples();
        let output_len = nrows.checked_mul(ncols).ok_or_else(|| {
            PlinkIoError::InvalidHeader("PLINK fused decode output length overflow".into())
        })?;
        if storage.len() < output_len {
            return Err(PlinkIoError::InvalidHeader(format!(
                "PLINK fused decode storage is too small: need {output_len} values, found {}",
                storage.len()
            )));
        }

        self.bytes_per_variant
            .checked_mul(self.total_variants)
            .ok_or_else(|| {
                PlinkIoError::InvalidHeader("PLINK BED payload length overflow".into())
            })?;
        self.ensure_compact_rows()?;
        let Some((data, _, rows)) = self.packed_rows() else {
            return Ok(None);
        };

        let cursor = self.cursor;
        let selection = self.selection.as_deref();
        let kinds = match self.match_kinds.as_deref() {
            Some(values) => Some(values.get(cursor..cursor + ncols).ok_or_else(|| {
                PlinkIoError::InvalidHeader(
                    "PLINK allele-match list is shorter than selection".into(),
                )
            })?),
            None => None,
        };
        if let Some(indices) = selection
            && let Some(&invalid) = indices[cursor..cursor + ncols]
                .iter()
                .find(|&&index| index >= self.total_variants)
        {
            return Err(PlinkIoError::InvalidHeader(format!(
                "variant index {invalid} exceeds dataset bounds ({})",
                self.total_variants
            )));
        }

        let bytes_per_variant = self.bytes_per_variant;
        let physical_n_samples = self.physical_n_samples;
        let sample_byte_masks = self.sample_byte_masks.as_deref();
        if nrows > 0 {
            storage[..output_len]
                .par_chunks_mut(nrows)
                .enumerate()
                .for_each(|(logical, dest)| {
                    let physical = rows
                        .map(|rows| rows[cursor + logical])
                        .unwrap_or(cursor + logical);
                    let start = physical * bytes_per_variant;
                    let bytes = &data[start..start + bytes_per_variant];
                    let frequency = allele_frequencies[logical];
                    let scale = variant_scales[logical].max(crate::map::fit::HWE_SCALE_FLOOR);
                    let inv = if scale > 0.0 { scale.recip() } else { 0.0 };
                    let weight = ld_weights
                        .and_then(|weights| weights.get(logical))
                        .copied()
                        .unwrap_or(1.0);
                    let swap = kinds.is_some_and(|values| values[logical] == MatchKind::Swap);
                    let code_values =
                        plink_standardized_code_values(2.0 * frequency, inv, weight, swap);
                    decode_plink_variant_standardized_rows(
                        bytes,
                        dest,
                        physical_n_samples,
                        sample_byte_masks,
                        &code_values,
                    );
                });
        }

        self.cursor += ncols;
        Ok(Some(ncols))
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        let total = self
            .selection
            .as_ref()
            .map(|indices| indices.len())
            .unwrap_or(self.total_variants);
        Some((self.cursor.min(total), Some(total)))
    }

    fn hard_call_packed(&mut self) -> Option<crate::map::fit::HardCallPacked<'_>> {
        // Rows that could not be downloaded are left to the streaming decoder,
        // which reports the failure when it reaches them.
        self.ensure_compact_rows().ok()?;
        let (data, n_rows, rows) = self.packed_rows()?;
        let packed = match rows {
            Some(rows) => crate::map::fit::HardCallPacked::new_selected(
                data,
                self.bytes_per_variant,
                n_rows,
                rows,
                self.match_kinds.as_deref(),
            ),
            None => crate::map::fit::HardCallPacked::new(data, self.bytes_per_variant, n_rows),
        };
        Some(
            match (
                self.sample_selection.as_deref(),
                self.sample_byte_masks.as_deref(),
            ) {
                (Some(selection), Some(masks)) => {
                    packed.with_sample_selection_and_masks(selection, masks)
                }
                (None, None) => packed,
                _ => return None,
            },
        )
    }
}

#[derive(Debug)]
pub struct VcfLikeDataset {
    input_path: PathBuf,
    parts: Vec<PathBuf>,
    sample_names: Arc<Vec<String>>,
    samples: Vec<SampleRecord>,
    variant_count: Arc<VariantCountTracker>,
    output_hint: OutputHint,
}

#[derive(Debug)]
struct VariantCountTracker {
    known: AtomicBool,
    value: AtomicUsize,
}

impl VariantCountTracker {
    fn new(initial: Option<usize>) -> Self {
        Self {
            known: AtomicBool::new(initial.is_some()),
            value: AtomicUsize::new(initial.unwrap_or(0)),
        }
    }

    fn get(&self) -> Option<usize> {
        if self.known.load(Ordering::Acquire) {
            Some(self.value.load(Ordering::Relaxed))
        } else {
            None
        }
    }

    fn set(&self, value: usize) {
        self.value.store(value, Ordering::Relaxed);
        self.known.store(true, Ordering::Release);
    }
}

#[derive(Clone, Debug)]
enum OutputHint {
    LocalFile(PathBuf),
    LocalDirectory(PathBuf),
    RemoteStem(OsString),
}

impl VcfLikeDataset {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VariantIoError> {
        let path = path.as_ref();
        let input_path = path.to_path_buf();
        let output_hint = compute_output_hint(path);

        let parts = list_variant_paths(path).map_err(VariantIoError::from)?;

        let mut expected_sample_names: Option<Vec<String>> = None;
        let mut samples: Option<Vec<SampleRecord>> = None;

        for part in &parts {
            let (mut reader, compression, format, _) = create_variant_reader_for_file(part)
                .inspect_err(|err| {
                    print_variant_diagnostics(part, None, None, "initializing variant reader", err);
                })?;
            let header = reader.read_header(part).map_err(|err| {
                print_variant_diagnostics(
                    part,
                    Some(compression),
                    Some(format),
                    "reading variant header",
                    &err,
                );
                VariantIoError::Io(err)
            })?;

            if expected_sample_names.is_none() {
                let sample_names: Vec<String> = header.sample_names().iter().cloned().collect();
                if sample_names.is_empty() {
                    return Err(VariantIoError::MissingSamples);
                }
                let sample_records = sample_names
                    .iter()
                    .map(|name| SampleRecord {
                        family_id: name.clone(),
                        individual_id: name.clone(),
                        paternal_id: "0".to_string(),
                        maternal_id: "0".to_string(),
                        sex: "0".to_string(),
                        phenotype: "-9".to_string(),
                    })
                    .collect::<Vec<_>>();
                expected_sample_names = Some(sample_names);
                samples = Some(sample_records);
            } else {
                let expected = expected_sample_names
                    .as_ref()
                    .expect("sample names initialized");
                let observed = header.sample_names();
                if observed.len() != expected.len()
                    || !observed.iter().zip(expected.iter()).all(|(a, b)| a == b)
                {
                    return Err(VariantIoError::HeaderMismatch);
                }
            }
        }

        let expected_sample_names = expected_sample_names.expect("sample names captured");
        let samples = samples.expect("sample records captured");

        Ok(Self {
            input_path,
            parts,
            sample_names: Arc::new(expected_sample_names),
            samples,
            variant_count: Arc::new(VariantCountTracker::new(None)),
            output_hint,
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        &self.samples
    }

    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn n_variants(&self) -> usize {
        self.variant_count.get().unwrap_or(0)
    }

    pub fn variant_count_hint(&self) -> Option<usize> {
        self.variant_count.get()
    }

    pub fn input_path(&self) -> &Path {
        &self.input_path
    }

    /// The files the dataset reads, in stream order.
    pub fn parts(&self) -> &[PathBuf] {
        &self.parts
    }

    pub fn block_source(&self) -> Result<VcfLikeVariantBlockSource, VariantIoError> {
        self.block_source_with_plan(SelectionPlan::All)
    }

    pub fn block_source_with_plan(
        &self,
        plan: SelectionPlan,
    ) -> Result<VcfLikeVariantBlockSource, VariantIoError> {
        VcfLikeVariantBlockSource::new(
            self.parts.clone(),
            Arc::clone(&self.sample_names),
            Arc::clone(&self.variant_count),
            plan,
        )
    }

    pub fn variant_keys_all(&self) -> Result<Vec<VariantKey>, VariantIoError> {
        let mut keys = Vec::new();
        self.scan_variant_list_keys(false, |key| keys.push(key))?;
        Ok(keys)
    }

    pub fn output_path(&self, filename: &str) -> PathBuf {
        match &self.output_hint {
            OutputHint::LocalFile(path) => output_path_from_local_input(path, filename),
            OutputHint::LocalDirectory(dir) => dir.join(filename),
            OutputHint::RemoteStem(stem) => append_output_filename(Path::new(stem), filename),
        }
    }

    /// Selects a model's `keys` with the same matching as the PLINK readers,
    /// listing the matches in model order.
    pub fn select_variants_by_keys(
        &self,
        keys: &[VariantKey],
    ) -> Result<VariantSelection, VariantIoError> {
        let mut selector = ModelKeySelector::new(keys);
        self.scan_variant_list_keys(true, |key| selector.observe(key))?;
        Ok(selector.finish())
    }

    /// Offers the key of every ALT of every record to `visit`, in file order,
    /// checking position order along the way. With `reference_records`, a record
    /// without an ALT is offered too, with [`UNSEEN`] in its place.
    fn scan_variant_list_keys(
        &self,
        reference_records: bool,
        mut visit: impl FnMut(VariantKey),
    ) -> Result<(), VariantIoError> {
        let mut record_number = 0usize;
        let mut sorted_positions = ChromPositionSortState::default();

        for part in &self.parts {
            let (mut reader, compression, format, _) = create_variant_reader_for_file(part)
                .inspect_err(|err| {
                    print_variant_diagnostics(
                        part,
                        None,
                        None,
                        "initializing variant reader for variant list",
                        err,
                    );
                })?;
            let header = reader.read_header(part).map_err(|err| {
                print_variant_diagnostics(
                    part,
                    Some(compression),
                    Some(format),
                    "reading variant header",
                    &err,
                );
                VariantIoError::Io(err)
            })?;

            scan_record_keys(
                &mut reader,
                &header,
                |err| {
                    print_variant_diagnostics(
                        part,
                        Some(compression),
                        Some(format),
                        "scanning variant records for variant list",
                        err,
                    );
                },
                |record| {
                    record_number += 1;

                    let Some(position) = record.position else {
                        return Err(VariantIoError::Decode(
                            "variant position missing from record".to_string(),
                        ));
                    };
                    let pos = position as u64;
                    validate_chrom_position_sorted(
                        &mut sorted_positions,
                        &record.chromosome,
                        pos,
                        record_number,
                    )
                    .map_err(VariantIoError::from)?;
                    let alternate_bases = record.alternate_bases.map_err(|err| {
                        VariantIoError::Decode(format!("failed to read alternate allele: {err}"))
                    })?;
                    let unseen = (reference_records && alternate_bases.is_empty())
                        .then(|| UNSEEN.to_string());
                    for alt_allele in alternate_bases.iter().chain(&unseen) {
                        visit(VariantKey::new_with_alleles(
                            &record.chromosome,
                            pos,
                            &record.reference_bases,
                            alt_allele,
                        ));
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    pub fn select_variants(
        &self,
        filter: &VariantFilter,
    ) -> Result<VariantSelection, VariantIoError> {
        use std::collections::HashSet;

        let mut indices = Vec::new();
        let mut keys = Vec::new();
        let mut match_kinds = Vec::new();
        let mut matched = HashSet::new();
        let mut record_idx = 0usize;
        self.scan_variant_list_keys(false, |key| {
            if let Some((status, requested_key)) = filter.match_key(&key)
                && matched.insert(requested_key.clone())
            {
                indices.push(record_idx);
                keys.push(selected_model_key(status, &requested_key, key));
                match_kinds.push(status);
            }
            record_idx += 1;
        })?;

        let missing = filter.missing_keys(&matched);
        Ok(VariantSelection {
            indices,
            keys,
            match_kinds,
            missing,
            requested_unique: filter.requested_unique(),
        })
    }
}

/// Record lines a key-scan batch reads per rayon worker before parsing them.
const KEY_SCAN_LINES_PER_WORKER: usize = 256;
/// Bytes a key-scan batch may hold, so VCFs with many samples read fewer lines at a time.
const KEY_SCAN_BATCH_BYTES: usize = 64 << 20;

/// The fields a key scan takes from one record.
struct ScannedRecordKey {
    chromosome: String,
    position: Option<usize>,
    reference_bases: String,
    alternate_bases: io::Result<Vec<String>>,
}

impl ScannedRecordKey {
    /// Takes the key fields of a BCF record without parsing its samples.
    fn from_bcf_record(record: &BcfRecord, header: &vcf::Header) -> Result<Self, VariantIoError> {
        let decode = |what: &str, err: io::Error| {
            VariantIoError::Decode(format!("failed to read BCF {what}: {err}"))
        };
        Ok(Self {
            chromosome: record
                .reference_sequence_name(header.string_maps())
                .map_err(|err| decode("reference sequence", err))?
                .to_string(),
            position: record
                .variant_start()
                .transpose()
                .map_err(|err| decode("position", err))?
                .map(|position| position.get()),
            reference_bases: String::from_utf8_lossy(record.reference_bases().as_ref()).to_string(),
            alternate_bases: record
                .alternate_bases()
                .iter()
                .map(|allele| allele.map(str::to_string))
                .collect(),
        })
    }

    /// Takes the key fields of a VCF record without parsing its samples.
    fn from_record(record: &VcfRecord) -> io::Result<Self> {
        Ok(Self {
            chromosome: record.reference_sequence_name().to_string(),
            position: record
                .variant_start()
                .transpose()?
                .map(|position| position.get()),
            reference_bases: record.reference_bases().to_string(),
            alternate_bases: record
                .alternate_bases()
                .iter()
                .map(|allele| allele.map(str::to_string))
                .collect(),
        })
    }
}

/// Reads every record of one variant stream and hands each record's key fields
/// to `visit` in file order. `on_error` sees a read or parse error before it is
/// returned.
///
/// Records are read lazily: their key fields are parsed and their samples stay
/// undecoded, so a malformed FORMAT value surfaces where genotypes are decoded,
/// if anything decodes that field, and not here. VCF record lines are read in
/// order, parsed in parallel by per-worker readers over the same bytes, and
/// visited in order, so the records and the first error are those of a
/// sequential scan.
fn scan_record_keys<E, F>(
    reader: &mut VariantStreamReader,
    header: &vcf::Header,
    mut on_error: E,
    mut visit: F,
) -> Result<(), VariantIoError>
where
    E: FnMut(&io::Error),
    F: FnMut(ScannedRecordKey) -> Result<(), VariantIoError>,
{
    let bcf_reader = match reader {
        VariantStreamReader::Vcf(vcf_reader) => {
            return scan_vcf_record_keys(vcf_reader, &mut on_error, &mut visit);
        }
        VariantStreamReader::Bcf(bcf_reader) => bcf_reader,
    };

    // Lazily, as the block source reads them: the key fields decode from the
    // record's site block alone, and noodles' full parse of the sample block
    // is both the scan's whole cost and the one decoder that panics on 16- and
    // 32-bit genotype codes. The sample count is still checked per record, so
    // a malformed record is refused whether or not anything decodes it.
    let n_samples = header.sample_names().len();
    let mut record = BcfRecord::default();
    loop {
        let bytes = bcf_reader.read_record(&mut record).map_err(|err| {
            on_error(&err);
            VariantIoError::Io(err)
        })?;
        if bytes == 0 {
            return Ok(());
        }
        validate_bcf_record_sample_count(&record, n_samples)?;
        visit(ScannedRecordKey::from_bcf_record(&record, header)?)?;
    }
}

fn scan_vcf_record_keys<E, F>(
    reader: &mut DynVcfReader,
    on_error: &mut E,
    visit: &mut F,
) -> Result<(), VariantIoError>
where
    E: FnMut(&io::Error),
    F: FnMut(ScannedRecordKey) -> Result<(), VariantIoError>,
{
    let workers = rayon::current_num_threads().max(1);
    let lines_per_batch = workers * KEY_SCAN_LINES_PER_WORKER;
    let mut batch = Vec::new();
    let mut line_ends = Vec::new();
    loop {
        batch.clear();
        line_ends.clear();
        let mut read_error = None;
        let mut at_eof = false;
        while line_ends.len() < lines_per_batch && batch.len() < KEY_SCAN_BATCH_BYTES {
            match reader.get_mut().read_until(b'\n', &mut batch) {
                Ok(0) => {
                    at_eof = true;
                    break;
                }
                Ok(_) => line_ends.push(batch.len()),
                Err(err) => {
                    read_error = Some(err);
                    break;
                }
            }
        }

        let lines_per_chunk = line_ends.len().div_ceil(workers).max(1);
        let chunks: Vec<Vec<io::Result<ScannedRecordKey>>> = line_ends
            .par_chunks(lines_per_chunk)
            .enumerate()
            .map(|(chunk, ends)| {
                let start = if chunk == 0 {
                    0
                } else {
                    line_ends[chunk * lines_per_chunk - 1]
                };
                let end = ends[ends.len() - 1];
                let mut chunk_reader = VcfReader::new(&batch[start..end]);
                let mut record = VcfRecord::default();
                let mut records = Vec::with_capacity(ends.len());
                for _ in ends {
                    match chunk_reader
                        .read_record(&mut record)
                        .and_then(|_| ScannedRecordKey::from_record(&record))
                    {
                        Ok(key) => records.push(Ok(key)),
                        Err(err) => {
                            records.push(Err(err));
                            break;
                        }
                    }
                }
                records
            })
            .collect();

        for result in chunks.into_iter().flatten() {
            match result {
                Ok(record) => visit(record)?,
                Err(err) => {
                    on_error(&err);
                    return Err(VariantIoError::Io(err));
                }
            }
        }
        if let Some(err) = read_error {
            on_error(&err);
            return Err(VariantIoError::Io(err));
        }
        if at_eof {
            return Ok(());
        }
    }
}

pub struct VcfLikeVariantBlockSource {
    parts: Vec<PathBuf>,
    part_idx: usize,
    reader: Option<VariantStreamReader>,
    compression: Option<VariantCompression>,
    format: Option<VariantFormat>,
    header: Option<Arc<vcf::Header>>,
    vcf_record: VcfRecord,
    bcf_record: BcfRecord,
    pending_alt_index: usize,
    current_alt_count: usize,
    current_alt_alleles: Vec<String>,
    prefer_ds: bool,
    /// Whether a record carrying GT decodes its calls, leaving DS and GP to the
    /// records without GT. Off by default, so a dosage wins wherever it exists.
    calls_over_dosages: bool,
    /// Whether a record without an ALT is a variant, with [`UNSEEN`] as its ALT.
    reference_records: bool,
    sample_names: Arc<Vec<String>>,
    n_samples: usize,
    variant_count: Arc<VariantCountTracker>,
    total_variants_hint: Option<usize>,
    filtered_variants_hint: usize,
    selection_plan: SelectionPlan,
    matched_keys: Vec<VariantKey>,
    matched_seen: HashSet<VariantKey>,
    missing_keys: Option<Vec<VariantKey>>,
    requested_unique: usize,
    streamed_variants: usize,
    input_records: usize,
    stream_exhausted: bool,
    selection_finalized: bool,
    /// The stream has been read to its end once with every record checked for
    /// order, so later passes that stop early may skip the tail.
    tail_order_verified: bool,
    sorted_positions: ChromPositionSortState,
    metrics_per_part: Vec<Arc<ReadMetrics>>,
    emitted: usize,
    processed: usize,
    spool_entries: Vec<Option<Arc<SpoolEntry>>>,
    spool_root: Option<PathBuf>,
    block_keys: Vec<VariantKey>,
    collected_keys: Vec<VariantKey>,
    /// The selection's positions in the order the file holds their variants.
    reading_order: Vec<usize>,
    /// How many positions of `reading_order` the stream has read.
    positions_read: usize,
    /// Variants read ahead of their turn, by selection position.
    read_ahead: HashMap<usize, ReadAheadVariant>,
}

/// A selected variant decoded before the selection reached it.
struct ReadAheadVariant {
    dosages: Vec<f64>,
    key: Option<VariantKey>,
}

struct SpoolEntry {
    final_path: PathBuf,
    temp_path: PathBuf,
    compression: VariantCompression,
    format: VariantFormat,
    metrics: Arc<ReadMetrics>,
    completion: Arc<AtomicBool>,
    state: Arc<PrefetchState>,
    handle: Mutex<Option<thread::JoinHandle<io::Result<()>>>>,
}

impl SpoolEntry {
    fn spawn(
        idx: usize,
        remote_path: &Path,
        spool_root: &Path,
    ) -> Result<Arc<Self>, VariantIoError> {
        let source = open_variant_source(remote_path)?;
        let compression = source.compression();
        let format = source.format();
        let metrics = source.metrics();
        let (final_path, temp_path) = Self::paths_for(idx, remote_path, spool_root);
        let state = Arc::new(PrefetchState::new(PREFETCH_RING_CAPACITY));
        let completion = Arc::new(AtomicBool::new(false));
        let thread_state = Arc::clone(&state);
        let thread_completion = Arc::clone(&completion);
        let thread_final = final_path.clone();
        let thread_temp = temp_path.clone();
        let handle = thread::Builder::new()
            .name("variant-spool".to_string())
            .spawn(move || {
                run_spool_thread(
                    source,
                    thread_temp,
                    thread_final,
                    thread_state,
                    thread_completion,
                )
            })?;

        Ok(Arc::new(Self {
            final_path,
            temp_path,
            compression,
            format,
            metrics,
            completion,
            state,
            handle: Mutex::new(Some(handle)),
        }))
    }

    fn paths_for(idx: usize, remote_path: &Path, spool_root: &Path) -> (PathBuf, PathBuf) {
        let name = remote_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "variants".to_string());
        let final_name = format!("part{}_{}", idx, name);
        let final_path = spool_root.join(final_name);
        let temp_extension = final_path
            .extension()
            .map(|ext| {
                let mut ext = ext.to_os_string();
                ext.push(".spooling");
                ext
            })
            .unwrap_or_else(|| OsString::from("spooling"));
        let temp_path = final_path.with_extension(temp_extension);
        (final_path, temp_path)
    }

    fn is_complete(&self) -> bool {
        self.completion.load(Ordering::Acquire)
    }

    fn error(&self) -> Option<io::Error> {
        self.state.error()
    }

    fn attach_reader(
        &self,
    ) -> io::Result<(
        VariantStreamReader,
        VariantCompression,
        VariantFormat,
        Arc<ReadMetrics>,
    )> {
        if self.is_complete() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "spool already complete",
            ));
        }
        if let Some(err) = self.state.error() {
            return Err(err);
        }
        let tap = self.state.attach()?;
        let reader = match self.format {
            VariantFormat::Bcf => {
                let reader: Box<dyn Read + Send> = match self.compression {
                    VariantCompression::Plain => Box::new(tap),
                    VariantCompression::Bgzf => Box::new(BgzfReader::new(tap)),
                };
                VariantStreamReader::Bcf(BcfReader::from(reader))
            }
            VariantFormat::Vcf => {
                let reader: Box<dyn BufRead + Send> = match self.compression {
                    VariantCompression::Plain => Box::new(BufReader::new(tap)),
                    VariantCompression::Bgzf => Box::new(BgzfReader::new(BufReader::new(tap))),
                };
                VariantStreamReader::Vcf(VcfReader::new(reader))
            }
        };
        Ok((
            reader,
            self.compression,
            self.format,
            Arc::clone(&self.metrics),
        ))
    }

    fn open_local_reader(
        &self,
    ) -> Result<
        (
            VariantStreamReader,
            VariantCompression,
            VariantFormat,
            Arc<ReadMetrics>,
        ),
        VariantIoError,
    > {
        let file = File::open(&self.final_path)?;
        let reader = match self.format {
            VariantFormat::Bcf => {
                let reader: Box<dyn Read + Send> = match self.compression {
                    VariantCompression::Plain => Box::new(file),
                    VariantCompression::Bgzf => Box::new(BgzfReader::new(file)),
                };
                VariantStreamReader::Bcf(BcfReader::from(reader))
            }
            VariantFormat::Vcf => {
                let reader: Box<dyn BufRead + Send> = match self.compression {
                    VariantCompression::Plain => Box::new(BufReader::new(file)),
                    VariantCompression::Bgzf => Box::new(BgzfReader::new(BufReader::new(file))),
                };
                VariantStreamReader::Vcf(VcfReader::new(reader))
            }
        };
        Ok((
            reader,
            self.compression,
            self.format,
            Arc::clone(&self.metrics),
        ))
    }

    fn shutdown(&self) {
        self.state.cancel();
        if let Some(handle) = self.handle.lock().unwrap().take() {
            let _ = handle.join();
        }
        if self.is_complete() {
            return;
        }
        if self.error().is_some() {
            let _ = fs::remove_file(&self.final_path);
        }
        let _ = fs::remove_file(&self.temp_path);
    }
}

impl fmt::Debug for SpoolEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpoolEntry")
            .field("final_path", &self.final_path)
            .field("complete", &self.is_complete())
            .finish()
    }
}

const PREFETCH_RING_CAPACITY: usize = 16 * 1024 * 1024;
const PREFETCH_CHUNK_SIZE: usize = 4 * 1024 * 1024;
const REMOTE_PREFETCH_PARTS: usize = 2;

struct PrefetchState {
    inner: Mutex<PrefetchInner>,
    data_ready: Condvar,
    space_available: Condvar,
}

struct PrefetchInner {
    buffer: Vec<u8>,
    head: usize,
    len: usize,
    attached: usize,
    done: bool,
    shutting_down: bool,
    error: Option<(io::ErrorKind, String)>,
}

impl PrefetchState {
    fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(PrefetchInner {
                buffer: vec![0u8; capacity],
                head: 0,
                len: 0,
                attached: 0,
                done: false,
                shutting_down: false,
                error: None,
            }),
            data_ready: Condvar::new(),
            space_available: Condvar::new(),
        }
    }

    fn attach(self: &Arc<Self>) -> io::Result<PrefetchTap> {
        {
            let mut guard = self.inner.lock().unwrap();
            if let Some((kind, message)) = guard.error.clone() {
                return Err(io::Error::new(kind, message));
            }
            if guard.done {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "spool already complete",
                ));
            }
            if guard.attached > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "spool already has an attached reader",
                ));
            }
            guard.attached = 1;
            guard.head = 0;
            guard.len = 0;
        }
        self.space_available.notify_all();
        Ok(PrefetchTap {
            state: Arc::clone(self),
            active: true,
        })
    }

    fn wait_for_first_attachment(&self) -> io::Result<()> {
        let mut guard = self.inner.lock().unwrap();
        while guard.attached == 0 && !guard.shutting_down {
            guard = self.space_available.wait(guard).unwrap();
        }
        if guard.shutting_down {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "spool shutting down",
            ));
        }
        Ok(())
    }

    fn detach(&self) {
        let mut guard = self.inner.lock().unwrap();
        if guard.attached > 0 {
            guard.attached -= 1;
        }
        guard.head = 0;
        guard.len = 0;
        self.space_available.notify_all();
        self.data_ready.notify_all();
    }

    fn push_chunk(&self, data: &[u8]) -> io::Result<()> {
        let mut offset = 0;
        while offset < data.len() {
            {
                let mut guard = self.inner.lock().unwrap();
                while guard.attached > 0 && guard.len == guard.buffer.len() && !guard.shutting_down
                {
                    guard = self.space_available.wait(guard).unwrap();
                }
                if guard.shutting_down {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "spool shutting down",
                    ));
                }
                if guard.attached == 0 {
                    guard.head = 0;
                    guard.len = 0;
                    break;
                }
                let capacity = guard.buffer.len();
                let tail = (guard.head + guard.len) % capacity;
                let available = capacity - guard.len;
                let chunk = available.min(data.len() - offset);
                if chunk == 0 {
                    continue;
                }
                let first = (capacity - tail).min(chunk);
                guard.buffer[tail..tail + first].copy_from_slice(&data[offset..offset + first]);
                guard.len += first;
                offset += first;

                if first < chunk {
                    let second = chunk - first;
                    guard.buffer[..second].copy_from_slice(&data[offset..offset + second]);
                    guard.len += second;
                    offset += second;
                }
            }
            self.data_ready.notify_all();
        }
        Ok(())
    }

    fn mark_done(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.done = true;
        self.data_ready.notify_all();
        self.space_available.notify_all();
    }

    fn record_error(&self, kind: io::ErrorKind, message: String) {
        let mut guard = self.inner.lock().unwrap();
        guard.error = Some((kind, message));
        guard.done = true;
        self.data_ready.notify_all();
        self.space_available.notify_all();
    }

    fn cancel(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.shutting_down = true;
        self.data_ready.notify_all();
        self.space_available.notify_all();
    }

    fn error(&self) -> Option<io::Error> {
        let guard = self.inner.lock().unwrap();
        guard
            .error
            .as_ref()
            .map(|(kind, message)| io::Error::new(*kind, message.clone()))
    }
}

struct PrefetchTap {
    state: Arc<PrefetchState>,
    active: bool,
}

impl Read for PrefetchTap {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        loop {
            let to_read = {
                let mut guard = self.state.inner.lock().unwrap();
                while guard.len == 0 && guard.error.is_none() && !guard.done {
                    guard = self.state.data_ready.wait(guard).unwrap();
                }

                if let Some((kind, message)) = guard.error.clone() {
                    return Err(io::Error::new(kind, message));
                }

                if guard.len == 0 {
                    if guard.done {
                        return Ok(0);
                    }
                    continue;
                }

                let capacity = guard.buffer.len();
                let to_read = buf.len().min(guard.len);
                let first = (capacity - guard.head).min(to_read);
                buf[..first].copy_from_slice(&guard.buffer[guard.head..guard.head + first]);
                guard.head = (guard.head + first) % capacity;
                guard.len -= first;

                if first < to_read {
                    let second = to_read - first;
                    buf[first..first + second]
                        .copy_from_slice(&guard.buffer[guard.head..guard.head + second]);
                    guard.head = (guard.head + second) % capacity;
                    guard.len -= second;
                }
                to_read
            };
            self.state.space_available.notify_all();
            return Ok(to_read);
        }
    }
}

impl Drop for PrefetchTap {
    fn drop(&mut self) {
        if self.active {
            self.state.detach();
            self.active = false;
        }
    }
}

fn run_spool_thread(
    mut source: VariantSource,
    temp_path: PathBuf,
    final_path: PathBuf,
    state: Arc<PrefetchState>,
    completion: Arc<AtomicBool>,
) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(&temp_path)?);
    let mut buffer = vec![0u8; PREFETCH_CHUNK_SIZE];

    if let Err(err) = state.wait_for_first_attachment() {
        state.record_error(err.kind(), err.to_string());
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    let result: io::Result<()> = (|| {
        loop {
            let read = source.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            writer.write_all(&buffer[..read])?;
            state.push_chunk(&buffer[..read])?;
        }
        writer.flush()?;
        fs::rename(&temp_path, &final_path)?;
        Ok(())
    })();

    match result {
        Ok(()) => {
            state.mark_done();
            completion.store(true, Ordering::Release);
            Ok(())
        }
        Err(err) => {
            state.record_error(err.kind(), err.to_string());
            let _ = fs::remove_file(&temp_path);
            Err(err)
        }
    }
}

impl std::fmt::Debug for VcfLikeVariantBlockSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VcfLikeVariantBlockSource")
            .field("current_part", &self.parts.get(self.part_idx))
            .field("n_samples", &self.n_samples)
            .field("total_variants_hint", &self.total_variants_hint)
            .field("filtered_variants_hint", &self.filtered_variants_hint)
            .field("emitted", &self.emitted)
            .field("processed", &self.processed)
            .field("streamed_variants", &self.streamed_variants)
            .field("input_records", &self.input_records)
            .field("stream_exhausted", &self.stream_exhausted)
            .field("selection_finalized", &self.selection_finalized)
            .field("compression", &self.compression)
            .field("format", &self.format)
            .field("spool_root", &self.spool_root)
            .finish()
    }
}

impl VcfLikeVariantBlockSource {
    fn ensure_spool_root(&mut self) -> Result<PathBuf, io::Error> {
        if let Some(root) = &self.spool_root {
            return Ok(root.clone());
        }

        let mut root = env::temp_dir();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        root.push(format!("gnomon-spool-{}-{}", std::process::id(), unique));
        fs::create_dir_all(&root)?;
        self.spool_root = Some(root.clone());
        Ok(root)
    }

    fn spool_part(&mut self, idx: usize) -> Result<Arc<SpoolEntry>, VariantIoError> {
        let path = self.parts[idx].clone();
        let root = self.ensure_spool_root().map_err(VariantIoError::Io)?;
        SpoolEntry::spawn(idx, &path, &root)
    }

    fn prefetch_remote_parts(&mut self, current_idx: usize) {
        if REMOTE_PREFETCH_PARTS == 0 || self.parts.is_empty() {
            return;
        }
        let start = current_idx.saturating_add(1);
        if start >= self.parts.len() {
            return;
        }
        let mut end = current_idx.saturating_add(REMOTE_PREFETCH_PARTS);
        if end >= self.parts.len() {
            end = self.parts.len() - 1;
        }
        for idx in start..=end {
            if self.spool_entries.len() <= idx {
                self.spool_entries.resize(idx + 1, None);
            }
            if self.spool_entries[idx].is_some() {
                continue;
            }
            let path = self.parts[idx].clone();
            if !(is_remote_path(&path) || is_http_path(&path)) {
                continue;
            }
            if let Ok(entry) = self.spool_part(idx) {
                self.spool_entries[idx] = Some(entry);
            }
        }
    }

    fn reader_for_part(
        &mut self,
        idx: usize,
    ) -> Result<
        (
            VariantStreamReader,
            VariantCompression,
            VariantFormat,
            Arc<ReadMetrics>,
        ),
        VariantIoError,
    > {
        let path = self.parts[idx].clone();
        let is_remote = is_remote_path(&path) || is_http_path(&path);

        if self.spool_entries.len() <= idx {
            self.spool_entries.resize(idx + 1, None);
        }

        let result = if is_remote {
            if let Some(entry) = self.spool_entries[idx].as_ref() {
                if entry.is_complete() {
                    entry.open_local_reader()
                } else if let Ok(result) = entry.attach_reader() {
                    Ok(result)
                } else {
                    create_variant_reader_for_file(&path)
                }
            } else {
                match create_variant_reader_for_file(&path) {
                    Ok(result) => Ok(result),
                    Err(err) => {
                        if let Ok(entry) = self.spool_part(idx) {
                            let result = entry.attach_reader().map_err(VariantIoError::Io)?;
                            self.spool_entries[idx] = Some(entry);
                            Ok(result)
                        } else {
                            Err(err)
                        }
                    }
                }
            }
        } else {
            create_variant_reader_for_file(&path)
        };

        self.prefetch_remote_parts(idx);
        result
    }

    fn new(
        parts: Vec<PathBuf>,
        sample_names: Arc<Vec<String>>,
        variant_count: Arc<VariantCountTracker>,
        selection_plan: SelectionPlan,
    ) -> Result<Self, VariantIoError> {
        if let SelectionPlan::Ordered(selection) = &selection_plan
            && selection.indices.len() != selection.match_kinds.len()
        {
            return Err(VariantIoError::Decode(
                "ordered variant indices and allele match kinds must have equal lengths".into(),
            ));
        }
        let selected_indices = match &selection_plan {
            SelectionPlan::ByIndices(indices) => Some(indices.as_slice()),
            SelectionPlan::Ordered(selection) => Some(selection.indices.as_slice()),
            SelectionPlan::All | SelectionPlan::ByKeys(_) => None,
        };
        let mut reading_order: Vec<usize> =
            (0..selected_indices.map_or(0, <[usize]>::len)).collect();
        if let Some(indices) = selected_indices {
            reading_order.sort_by_key(|&position| indices[position]);
        }
        let reference_records = matches!(
            &selection_plan,
            SelectionPlan::Ordered(selection) if selection.counts_reference_records
        );
        let n_samples = sample_names.len();
        let n_variants_hint = variant_count.get();
        let filtered_variants_hint = match &selection_plan {
            SelectionPlan::All => n_variants_hint.unwrap_or(0),
            SelectionPlan::ByIndices(indices) => indices.len(),
            SelectionPlan::Ordered(selection) => selection.indices.len(),
            SelectionPlan::ByKeys(filter) => filter.requested_unique(),
        };
        let requested_unique = match &selection_plan {
            SelectionPlan::ByKeys(filter) => filter.requested_unique(),
            SelectionPlan::ByIndices(indices) => indices.len(),
            SelectionPlan::Ordered(selection) => selection.indices.len(),
            SelectionPlan::All => n_variants_hint.unwrap_or(0),
        };
        let mut source = Self {
            parts,
            part_idx: 0,
            reader: None,
            compression: None,
            format: None,
            header: None,
            vcf_record: VcfRecord::default(),
            bcf_record: BcfRecord::default(),
            pending_alt_index: 0,
            current_alt_count: 0,
            current_alt_alleles: Vec::new(),
            prefer_ds: false,
            calls_over_dosages: false,
            reference_records,
            sample_names,
            n_samples,
            variant_count,
            total_variants_hint: n_variants_hint,
            filtered_variants_hint,
            selection_plan,
            matched_keys: Vec::new(),
            matched_seen: HashSet::new(),
            missing_keys: None,
            requested_unique,
            streamed_variants: 0,
            input_records: 0,
            stream_exhausted: false,
            selection_finalized: false,
            tail_order_verified: false,
            sorted_positions: ChromPositionSortState::default(),
            metrics_per_part: Vec::new(),
            emitted: 0,
            processed: 0,
            spool_entries: Vec::new(),
            spool_root: None,
            block_keys: Vec::new(),
            collected_keys: Vec::new(),
            reading_order,
            positions_read: 0,
            read_ahead: HashMap::new(),
        };
        if !source.parts.is_empty() {
            source.open_part(0)?;
        }
        Ok(source)
    }

    fn open_part(&mut self, idx: usize) -> Result<(), VariantIoError> {
        self.part_idx = idx;
        self.reader = None;
        self.compression = None;
        self.format = None;
        self.header = None;
        self.pending_alt_index = 0;
        self.current_alt_count = 0;
        self.current_alt_alleles.clear();
        if idx >= self.parts.len() {
            return Ok(());
        }

        let (mut reader, compression, format, metrics) =
            self.reader_for_part(idx).inspect_err(|err| {
                let path = &self.parts[idx];
                print_variant_diagnostics(path, None, None, "initializing variant reader", err);
            })?;
        let header = reader.read_header(&self.parts[idx]).map_err(|err| {
            print_variant_diagnostics(
                &self.parts[idx],
                Some(compression),
                Some(format),
                "reading variant header",
                &err,
            );
            VariantIoError::Io(err)
        })?;

        let formats = header.formats();
        self.prefer_ds = formats.contains_key("DS") || formats.contains_key("GP");

        let observed = header.sample_names();
        if observed.len() != self.sample_names.len()
            || !observed
                .iter()
                .zip(self.sample_names.iter())
                .all(|(a, b)| a == b)
        {
            return Err(VariantIoError::HeaderMismatch);
        }

        if self.metrics_per_part.len() <= idx {
            self.metrics_per_part.push(metrics);
        } else {
            self.metrics_per_part[idx] = metrics;
        }

        self.reader = Some(reader);
        self.compression = Some(compression);
        self.format = Some(format);
        self.header = Some(Arc::new(header));
        Ok(())
    }

    fn read_next_variant(
        &mut self,
        cache_alt_alleles: bool,
    ) -> Result<Option<(usize, usize)>, VariantIoError> {
        loop {
            if self.pending_alt_index > 0 && self.pending_alt_index <= self.current_alt_count {
                let current_index = self.processed;
                let alt_index = self.pending_alt_index;
                self.pending_alt_index += 1;
                if self.pending_alt_index > self.current_alt_count {
                    self.pending_alt_index = 0;
                }
                self.processed = self.processed.saturating_add(1);
                self.streamed_variants = self.streamed_variants.saturating_add(1);
                return Ok(Some((current_index, alt_index)));
            }

            if self.header.is_none() {
                self.stream_exhausted = true;
                return Ok(None);
            }

            if !self.read_next_record()? {
                self.stream_exhausted = true;
                return Ok(None);
            }
            self.current_alt_count = if cache_alt_alleles {
                self.load_current_alt_alleles()?;
                self.current_alt_alleles.len()
            } else {
                self.current_alt_alleles.clear();
                self.count_current_alt_alleles()?
            };
            if self.current_alt_count == 0 {
                continue;
            }
            self.pending_alt_index = 1;
        }
    }

    /// Read the next record of the stream into the current record buffer,
    /// moving on to the next part at the end of each one. Returns `false` once
    /// every part is spent.
    ///
    /// Every record that passes through here is checked for position order and,
    /// for BCF, for carrying the header's sample count, whether or not its
    /// values are later decoded. A record's sample count comes from the record
    /// itself; one that disagrees with the header is malformed, and decoding it
    /// would assign values to samples by an undefined pairing.
    fn read_next_record(&mut self) -> Result<bool, VariantIoError> {
        loop {
            let Some(reader) = self.reader.as_mut() else {
                return Ok(false);
            };

            let compression = self.compression;
            let format = self.format;
            let path = self.parts.get(self.part_idx).cloned();
            let bytes = match reader {
                VariantStreamReader::Bcf(bcf_reader) => bcf_reader
                    .read_record(&mut self.bcf_record)
                    .map_err(|err| {
                        if let Some(part_path) = path.as_ref() {
                            print_variant_diagnostics(
                                part_path,
                                compression,
                                format,
                                "reading variant record block",
                                &err,
                            );
                        }
                        VariantIoError::Io(err)
                    })?,
                VariantStreamReader::Vcf(vcf_reader) => vcf_reader
                    .read_record(&mut self.vcf_record)
                    .map_err(|err| {
                        if let Some(part_path) = path.as_ref() {
                            print_variant_diagnostics(
                                part_path,
                                compression,
                                format,
                                "reading variant record block",
                                &err,
                            );
                        }
                        VariantIoError::Io(err)
                    })?,
            };

            if bytes == 0 {
                let next_idx = self.part_idx + 1;
                self.open_part(next_idx)?;
                continue;
            }

            self.input_records = self.input_records.saturating_add(1);
            self.validate_current_variant_sorted()?;
            if matches!(self.format, Some(VariantFormat::Bcf)) {
                validate_bcf_record_sample_count(&self.bcf_record, self.n_samples)?;
            }
            return Ok(true);
        }
    }

    /// Read the rest of the stream for its record order alone.
    ///
    /// Once every requested key has matched, the remaining records carry
    /// nothing the fit needs, but the file is still certified by the model
    /// written from it: `project` on that same file walks every record and
    /// refuses an unsorted one. Whether a file is accepted must not depend on
    /// which sites a list happens to name, so the scan runs to the end, parsing
    /// only what the order check reads and decoding nothing.
    fn finish_scan_for_order(&mut self) -> Result<(), VariantIoError> {
        if self.tail_order_verified {
            return Ok(());
        }
        while self.header.is_some() && self.read_next_record()? {}
        self.tail_order_verified = true;
        Ok(())
    }
}

/// A BCF record states its own sample count. The header's is the only valid
/// value: fewer would leave samples without values, and more would leave
/// values without samples, so which group belongs to which sample is undefined.
fn validate_bcf_record_sample_count(
    record: &BcfRecord,
    n_samples: usize,
) -> Result<(), VariantIoError> {
    use vcf::variant::record::Samples as _;
    let samples = record
        .samples()
        .map_err(|err| VariantIoError::Decode(format!("failed to access BCF samples: {err}")))?;
    let recorded = samples.len();
    if recorded != n_samples {
        return Err(VariantIoError::Decode(format!(
            "BCF record carries {recorded} samples; the header lists {n_samples}"
        )));
    }
    Ok(())
}

impl VariantBlockSource for VcfLikeVariantBlockSource {
    type Error = VariantIoError;

    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn n_variants(&self) -> usize {
        self.filtered_variants_hint
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.emitted = 0;
        self.processed = 0;
        self.streamed_variants = 0;
        self.input_records = 0;
        self.stream_exhausted = false;
        self.sorted_positions.clear();
        self.block_keys.clear();
        self.collected_keys.clear();
        self.positions_read = 0;
        self.read_ahead.clear();
        if matches!(self.selection_plan, SelectionPlan::ByKeys(_)) {
            if !self.selection_finalized {
                self.matched_keys.clear();
                self.missing_keys = None;
            }
            self.matched_seen.clear();
        }
        for metrics in &self.metrics_per_part {
            metrics.reset();
        }
        if self.parts.is_empty() {
            self.reader = None;
            self.compression = None;
            self.format = None;
            self.header = None;
            self.pending_alt_index = 0;
            self.current_alt_count = 0;
            self.current_alt_alleles.clear();
            self.sorted_positions.clear();
            return Ok(());
        }
        self.open_part(0)
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        if max_variants == 0 {
            return Ok(0);
        }
        if self.stream_exhausted {
            self.finalize_selection();
            return Ok(0);
        }

        let selection_plan = std::mem::replace(&mut self.selection_plan, SelectionPlan::All);
        let (restored_plan, filled_result) = match selection_plan {
            SelectionPlan::All => (
                SelectionPlan::All,
                self.next_block_all(max_variants, storage),
            ),
            SelectionPlan::ByIndices(indices) => {
                let result = self.next_block_indices(&indices, None, max_variants, storage);
                (SelectionPlan::ByIndices(indices), result)
            }
            SelectionPlan::Ordered(selection) => {
                let result = self.next_block_indices(
                    &selection.indices,
                    Some(&selection.match_kinds),
                    max_variants,
                    storage,
                );
                (SelectionPlan::Ordered(selection), result)
            }
            SelectionPlan::ByKeys(filter) => {
                let result = self.next_block_keys(filter.as_ref(), max_variants, storage);
                (SelectionPlan::ByKeys(filter), result)
            }
        };
        self.selection_plan = restored_plan;
        let filled = filled_result?;

        if filled == 0 && self.stream_exhausted {
            self.finalize_selection();
        }

        Ok(filled)
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        VcfLikeVariantBlockSource::progress_bytes(self)
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        Some((self.emitted, self.total_variants_hint))
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        if self.block_keys.is_empty() {
            None
        } else {
            Some(&self.block_keys)
        }
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        if self.collected_keys.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.collected_keys))
        }
    }
}

impl VcfLikeVariantBlockSource {
    /// Decodes GT wherever a record carries it, and DS or GP only in records
    /// without GT, refusing those on X, Y and MT. A sex check counts
    /// heterozygous calls, and an imputed heterozygote's dosage is rarely exactly
    /// 1.0; plink2's VCF import reads the calls, and refuses the same records.
    pub fn read_calls_over_dosages(&mut self) {
        self.calls_over_dosages = true;
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        if matches!(self.selection_plan, SelectionPlan::ByKeys(_)) {
            return None;
        }
        if self.metrics_per_part.is_empty() {
            return None;
        }
        let mut total_read = 0u64;
        let mut aggregated_total = Some(0u64);
        for metrics in &self.metrics_per_part {
            let (read, total) = metrics.snapshot();
            total_read = total_read.saturating_add(read);
            match (aggregated_total, total) {
                (Some(acc), Some(value)) => {
                    aggregated_total = Some(acc.saturating_add(value));
                }
                _ => {
                    aggregated_total = None;
                }
            }
        }
        Some((total_read, aggregated_total))
    }

    fn decode_current_variant(
        &self,
        alt_index: usize,
        dest: &mut [f64],
    ) -> Result<(), VariantIoError> {
        if dest.len() < self.n_samples {
            return Err(VariantIoError::Decode(
                "destination buffer shorter than number of samples".to_string(),
            ));
        }

        // GP has a value for each genotype of the alleles named, so without an ALT it
        // has one, and the calls say as much.
        let without_alt = self.current_alt_alleles.first().is_some_and(|alt| alt == UNSEEN);
        let calls_over_dosages = self.calls_over_dosages || without_alt;
        let decoded_calls = match self.format {
            Some(VariantFormat::Vcf) => decode_vcf_record(
                &self.vcf_record,
                alt_index,
                self.current_alt_count,
                self.n_samples,
                self.prefer_ds,
                calls_over_dosages,
                dest,
            )?,
            Some(VariantFormat::Bcf) => {
                let header = self
                    .header
                    .as_ref()
                    .ok_or_else(|| VariantIoError::Decode("BCF header missing".to_string()))?;
                decode_bcf_record(
                    &self.bcf_record,
                    header.as_ref(),
                    alt_index,
                    self.current_alt_count,
                    self.n_samples,
                    self.prefer_ds,
                    calls_over_dosages,
                    dest,
                )?
            }
            None => {
                return Err(VariantIoError::Decode(
                    "variant stream format unknown".to_string(),
                ));
            }
        };
        if self.calls_over_dosages && !decoded_calls {
            self.refuse_dosages_of_unknown_scale()?;
        }
        if without_alt {
            self.drop_calls_without_data(&mut dest[..self.n_samples])?;
        }
        Ok(())
    }

    /// Leaves missing the calls of the current record that have a 0 in one of
    /// [`DATA_FIELDS`].
    fn drop_calls_without_data(&self, dest: &mut [f64]) -> Result<(), VariantIoError> {
        if let (Some(VariantFormat::Bcf), Some(header)) = (self.format, &self.header) {
            for series in self.bcf_record.samples()?.series() {
                let series = series?;
                if !DATA_FIELDS.contains(&series.name(header)?) {
                    continue;
                }
                for (sample, dosage) in dest.iter_mut().enumerate() {
                    if let Some(Some(value)) = series.get(header, sample)
                        && matches!(value?, SeriesValue::Integer(0) | SeriesValue::Float(0.0))
                    {
                        *dosage = f64::NAN;
                    }
                }
            }
            return Ok(());
        }
        let samples = self.vcf_record.samples();
        let fields: Vec<bool> = samples
            .keys()
            .iter()
            .map(|name| DATA_FIELDS.contains(&name))
            .collect();
        if fields.contains(&true) {
            for (sample, dosage) in samples.iter().zip(dest) {
                let mut values = sample.as_ref().split(':').zip(&fields);
                if values.any(|(value, &tells)| tells && value.parse::<f64>() == Ok(0.0)) {
                    *dosage = f64::NAN;
                }
            }
        }
        Ok(())
    }

    /// Refuses a record decoded from its dosages alone on X, Y or MT, where a
    /// male's call has one allele: nothing in the record says whether a dosage
    /// is on the 0..1 or the 0..2 scale, so a caller counting calls cannot read
    /// it. plink2 refuses to import such a record too.
    fn refuse_dosages_of_unknown_scale(&self) -> Result<(), VariantIoError> {
        let chromosome = match self.format {
            Some(VariantFormat::Bcf) => {
                let header = self
                    .header
                    .as_ref()
                    .ok_or_else(|| VariantIoError::Decode("BCF header missing".to_string()))?;
                self.bcf_record
                    .reference_sequence_name(header.string_maps())
                    .map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read BCF reference sequence: {err}"
                        ))
                    })?
            }
            _ => self.vcf_record.reference_sequence_name(),
        };
        let label = match chromosome.get(..3) {
            Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &chromosome[3..],
            _ => chromosome,
        };
        if ["X", "Y", "M", "MT", "23", "24", "26"]
            .iter()
            .any(|name| label.eq_ignore_ascii_case(name))
        {
            return Err(VariantIoError::Decode(format!(
                "a record on {chromosome} carries dosages without GT, and they do not say whether a call is on the 0..1 or the 0..2 scale; add GT to the file"
            )));
        }
        Ok(())
    }

    fn load_current_alt_alleles(&mut self) -> Result<(), VariantIoError> {
        self.current_alt_alleles.clear();
        match self.format {
            Some(VariantFormat::Vcf) => {
                for alt in self.vcf_record.alternate_bases().iter() {
                    let allele = alt.map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read VCF alternate allele: {err}"
                        ))
                    })?;
                    self.current_alt_alleles.push(allele.to_string());
                }
            }
            Some(VariantFormat::Bcf) => {
                for alt in self.bcf_record.alternate_bases().iter() {
                    let allele = alt.map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read BCF alternate allele: {err}"
                        ))
                    })?;
                    self.current_alt_alleles.push(allele.to_string());
                }
            }
            None => return Ok(()),
        }
        if self.reference_records && self.current_alt_alleles.is_empty() {
            self.current_alt_alleles.push(UNSEEN.to_string());
        }
        Ok(())
    }

    fn count_current_alt_alleles(&self) -> Result<usize, VariantIoError> {
        let mut count = 0usize;
        match self.format {
            Some(VariantFormat::Vcf) => {
                for alt in self.vcf_record.alternate_bases().iter() {
                    alt.map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read VCF alternate allele: {err}"
                        ))
                    })?;
                    count += 1;
                }
                Ok(count)
            }
            Some(VariantFormat::Bcf) => {
                for alt in self.bcf_record.alternate_bases().iter() {
                    alt.map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read BCF alternate allele: {err}"
                        ))
                    })?;
                    count += 1;
                }
                Ok(count)
            }
            None => Ok(0),
        }
    }

    fn current_alt_allele(&self, alt_index: usize) -> Result<&str, VariantIoError> {
        let Some(allele_offset) = alt_index.checked_sub(1) else {
            return Err(VariantIoError::Decode(format!(
                "invalid ALT allele index {alt_index}"
            )));
        };
        self.current_alt_alleles
            .get(allele_offset)
            .map(String::as_str)
            .ok_or_else(|| {
                VariantIoError::Decode(format!(
                    "record does not contain ALT allele index {alt_index}"
                ))
            })
    }

    fn current_variant_key_for_alt(
        &self,
        alt_index: usize,
    ) -> Result<Option<VariantKey>, VariantIoError> {
        match self.format {
            Some(VariantFormat::Vcf) => {
                let chrom = self.vcf_record.reference_sequence_name().to_string();
                let Some(start) = self.vcf_record.variant_start() else {
                    return Ok(None);
                };
                let position = start.map_err(|err| {
                    VariantIoError::Decode(format!("failed to read VCF position: {err}"))
                })?;
                let ref_allele = self.vcf_record.reference_bases().to_string();
                let alt_allele = self.current_alt_allele(alt_index)?;
                Ok(Some(VariantKey::new_with_alleles(
                    &chrom,
                    position.get() as u64,
                    &ref_allele,
                    alt_allele,
                )))
            }
            Some(VariantFormat::Bcf) => {
                let header = self
                    .header
                    .as_ref()
                    .ok_or_else(|| VariantIoError::Decode("BCF header missing".to_string()))?;
                let chrom = self
                    .bcf_record
                    .reference_sequence_name(header.string_maps())
                    .map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read BCF reference sequence: {err}"
                        ))
                    })?;
                let Some(start) = self.bcf_record.variant_start() else {
                    return Ok(None);
                };
                let position = start.map_err(|err| {
                    VariantIoError::Decode(format!("failed to read BCF position: {err}"))
                })?;
                let ref_allele =
                    String::from_utf8_lossy(self.bcf_record.reference_bases().as_ref()).to_string();
                let alt_allele = self.current_alt_allele(alt_index)?;
                Ok(Some(VariantKey::new_with_alleles(
                    chrom,
                    position.get() as u64,
                    &ref_allele,
                    alt_allele,
                )))
            }
            None => Ok(None),
        }
    }

    fn validate_current_variant_sorted(&mut self) -> Result<(), VariantIoError> {
        match self.format {
            Some(VariantFormat::Vcf) => {
                let chrom = self.vcf_record.reference_sequence_name();
                let Some(start) = self.vcf_record.variant_start() else {
                    return Err(VariantIoError::Decode(
                        "variant position missing from VCF record".to_string(),
                    ));
                };
                let position = start.map_err(|err| {
                    VariantIoError::Decode(format!("failed to read VCF position: {err}"))
                })?;
                validate_chrom_position_sorted(
                    &mut self.sorted_positions,
                    chrom,
                    position.get() as u64,
                    self.input_records,
                )
                .map_err(VariantIoError::from)
            }
            Some(VariantFormat::Bcf) => {
                let header = self
                    .header
                    .as_ref()
                    .ok_or_else(|| VariantIoError::Decode("BCF header missing".to_string()))?;
                let chrom = self
                    .bcf_record
                    .reference_sequence_name(header.string_maps())
                    .map_err(|err| {
                        VariantIoError::Decode(format!(
                            "failed to read BCF reference sequence: {err}"
                        ))
                    })?;
                let Some(start) = self.bcf_record.variant_start() else {
                    return Err(VariantIoError::Decode(
                        "variant position missing from BCF record".to_string(),
                    ));
                };
                let position = start.map_err(|err| {
                    VariantIoError::Decode(format!("failed to read BCF position: {err}"))
                })?;
                validate_chrom_position_sorted(
                    &mut self.sorted_positions,
                    chrom,
                    position.get() as u64,
                    self.input_records,
                )
                .map_err(VariantIoError::from)
            }
            None => Err(VariantIoError::Decode(
                "variant stream format unknown".to_string(),
            )),
        }
    }

    fn next_block_all(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, VariantIoError> {
        self.block_keys.clear();

        let mut filled = 0usize;
        while filled < max_variants {
            let Some((_, alt_index)) = self.read_next_variant(true)? else {
                break;
            };

            let offset = filled * self.n_samples;
            let dest = &mut storage[offset..offset + self.n_samples];
            self.decode_current_variant(alt_index, dest)?;
            if let Some(key) = self.current_variant_key_for_alt(alt_index)? {
                self.block_keys.push(key.clone());
                self.collected_keys.push(key);
            }
            filled += 1;
        }

        if filled == 0 && self.stream_exhausted {
            return Ok(0);
        }

        self.emitted += filled;
        Ok(filled)
    }

    fn next_block_indices(
        &mut self,
        indices: &[usize],
        match_kinds: Option<&[MatchKind]>,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, VariantIoError> {
        self.block_keys.clear();

        let target_total = indices.len();
        let mut filled = 0usize;
        let swap_at =
            |position: usize| match_kinds.is_some_and(|kinds| kinds[position] == MatchKind::Swap);

        while filled < max_variants && self.emitted + filled < target_total {
            let position = self.emitted + filled;
            let offset = filled * self.n_samples;
            let dest = &mut storage[offset..offset + self.n_samples];

            if let Some(variant) = self.read_ahead.remove(&position) {
                dest.copy_from_slice(&variant.dosages);
                self.push_selected_variant(variant.key);
                filled += 1;
                continue;
            }

            let Some((current_index, alt_index)) = self.read_next_variant(true)? else {
                break;
            };

            // A model may list one locus's variants in another order than the file, and
            // takes a record without an ALT for every variant at its site: what is
            // needed later is decoded now, ahead of its turn.
            while let Some(&wanted) = self.reading_order.get(self.positions_read)
                && indices[wanted] == current_index
            {
                self.positions_read += 1;
                if wanted == position {
                    let key = self.decode_selected_variant(alt_index, swap_at(wanted), dest)?;
                    self.push_selected_variant(key);
                    filled += 1;
                } else {
                    let mut dosages = vec![0.0; self.n_samples];
                    let key =
                        self.decode_selected_variant(alt_index, swap_at(wanted), &mut dosages)?;
                    self.read_ahead
                        .insert(wanted, ReadAheadVariant { dosages, key });
                }
            }
        }

        if filled == 0 && self.stream_exhausted && self.emitted < target_total {
            return Err(VariantIoError::UnexpectedEof {
                expected: target_total,
                actual: self.emitted,
            });
        }

        self.emitted += filled;
        Ok(filled)
    }

    /// Decodes the current variant into `dest`: its `alt_index` ALT dosage, or
    /// its REF dosage when the selection matched it with alleles swapped.
    /// Returns the variant's key as the selection sees it.
    fn decode_selected_variant(
        &mut self,
        alt_index: usize,
        swap: bool,
        dest: &mut [f64],
    ) -> Result<Option<VariantKey>, VariantIoError> {
        self.decode_current_variant(if swap { 0 } else { alt_index }, dest)?;
        let mut key = self.current_variant_key_for_alt(alt_index)?;
        if swap
            && let Some(VariantKey {
                alleles: Some((reference, alternate)),
                ..
            }) = key.as_mut()
        {
            std::mem::swap(reference, alternate);
        }
        Ok(key)
    }

    fn push_selected_variant(&mut self, key: Option<VariantKey>) {
        if let Some(key) = key {
            self.block_keys.push(key.clone());
            self.collected_keys.push(key);
        }
    }

    fn next_block_keys(
        &mut self,
        filter: &VariantFilter,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, VariantIoError> {
        self.block_keys.clear();

        let mut filled = 0usize;
        let target_total = if self.selection_finalized {
            self.filtered_variants_hint
        } else {
            self.requested_unique
        };

        while filled < max_variants && (target_total == 0 || self.emitted + filled < target_total) {
            let Some((_, alt_index)) = self.read_next_variant(true)? else {
                break;
            };

            if let Some(key) = self.current_variant_key_for_alt(alt_index)?
                && let Some((status, requested_key)) = filter.match_key(&key)
            {
                let is_new_match = self.matched_seen.insert(requested_key.clone());
                if is_new_match {
                    let offset = filled * self.n_samples;
                    let dest = &mut storage[offset..offset + self.n_samples];
                    self.decode_current_variant(
                        if status == MatchKind::Swap {
                            0
                        } else {
                            alt_index
                        },
                        dest,
                    )?;

                    let model_key = selected_model_key(status, &requested_key, key);
                    self.block_keys.push(model_key.clone());
                    self.collected_keys.push(model_key.clone());
                    if !self.selection_finalized {
                        self.matched_keys.push(model_key);
                    }
                    filled += 1;
                    if target_total > 0 && self.emitted + filled >= target_total {
                        self.finish_scan_for_order()?;
                        self.stream_exhausted = true;
                        break;
                    }
                    continue;
                }
            }
        }

        self.emitted += filled;
        Ok(filled)
    }

    fn finalize_selection(&mut self) {
        if self.selection_finalized {
            return;
        }

        match &self.selection_plan {
            SelectionPlan::All => {
                self.filtered_variants_hint = self.emitted;
                self.total_variants_hint = Some(self.processed);
                self.variant_count.set(self.emitted);
            }
            SelectionPlan::ByIndices(_) => {
                self.total_variants_hint = Some(self.processed);
            }
            SelectionPlan::Ordered(_) => {
                self.total_variants_hint = Some(self.processed);
            }
            SelectionPlan::ByKeys(filter) => {
                let missing = filter.missing_keys(&self.matched_seen);
                self.missing_keys = Some(missing);
                self.filtered_variants_hint = self.matched_keys.len();
                self.total_variants_hint = Some(self.processed);
            }
        }

        self.selection_finalized = true;
    }

    pub fn take_selection_outcome(&mut self) -> Option<SelectionOutcome> {
        if !matches!(self.selection_plan, SelectionPlan::ByKeys(_)) {
            return None;
        }
        if !self.selection_finalized {
            self.finalize_selection();
        }
        let matched_keys = std::mem::take(&mut self.matched_keys);
        let missing_keys = self.missing_keys.take().unwrap_or_default();
        Some(SelectionOutcome {
            matched_keys,
            missing_keys,
            requested_unique: self.requested_unique,
        })
    }
}

impl Drop for VcfLikeVariantBlockSource {
    fn drop(&mut self) {
        for entry in self.spool_entries.drain(..).flatten() {
            entry.shutdown();
        }
        if let Some(root) = &self.spool_root {
            let _ = fs::remove_dir(root);
        }
    }
}

fn guess_is_variant_dataset(path: &Path) -> bool {
    if is_remote_path(path) {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        lower.ends_with(".bcf")
            || lower.ends_with(".vcf")
            || lower.ends_with(".vcf.gz")
            || lower.ends_with(".vcf.bgz")
            || lower.ends_with(".bgz")
            || lower.ends_with("/*")
            || lower.ends_with('/')
    } else if path.is_dir() {
        true
    } else {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        lower.ends_with(".bcf")
            || lower.ends_with(".vcf")
            || lower.ends_with(".vcf.gz")
            || lower.ends_with(".vcf.bgz")
    }
}

fn compute_output_hint(path: &Path) -> OutputHint {
    if is_remote_path(path) {
        let mut trimmed = path.to_string_lossy().into_owned();
        while trimmed.ends_with('*') {
            trimmed.pop();
        }
        while trimmed.ends_with('/') {
            trimmed.pop();
        }
        if trimmed.is_empty() {
            return OutputHint::RemoteStem(OsString::from("dataset"));
        }
        let stem = derive_output_stem_name(Path::new(&trimmed));
        OutputHint::RemoteStem(stem)
    } else if path.is_dir() {
        OutputHint::LocalDirectory(path.to_path_buf())
    } else {
        OutputHint::LocalFile(path.to_path_buf())
    }
}

fn output_path_from_local_input(path: &Path, filename: &str) -> PathBuf {
    append_output_filename(&local_output_base_path(path), filename)
}

fn output_path_from_remote_input(path: &Path, filename: &str) -> PathBuf {
    let stem = derive_output_stem_name(path);
    append_output_filename(Path::new(&stem), filename)
}

fn local_output_base_path(path: &Path) -> PathBuf {
    let stem = derive_output_stem_name(path);
    match path.parent() {
        Some(parent) => parent.join(&stem),
        None => PathBuf::from(stem),
    }
}

/// Derive the same output path a [`GenotypeDataset`] would produce for a
/// local input at `input_path` and a given `filename`, without actually
/// opening the dataset. This is used by the `gnomon all` driver so that the
/// projection / sex outputs land next to the original VCF even when the
/// actual compute reads from a cached converted-PLINK fileset.
pub fn derive_local_output_path(input_path: &Path, filename: &str) -> PathBuf {
    output_path_from_local_input(input_path, filename)
}

fn append_output_filename(base: &Path, filename: &str) -> PathBuf {
    let mut name = base
        .file_name()
        .map(|segment| segment.to_os_string())
        .unwrap_or_else(|| OsString::from("dataset"));
    name.push(".");
    name.push(filename);
    match base.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

fn derive_output_stem_name(path: &Path) -> OsString {
    const COMPOUND_SUFFIXES: &[&str] = &[".vcf.bgz", ".vcf.gz", ".bcf.bgz", ".bcf.gz"];
    const SIMPLE_SUFFIXES: &[&str] = &[
        ".bed", ".bim", ".fam", ".pgen", ".pvar", ".psam", ".vcf", ".bcf",
    ];

    let Some(file_name) = path.file_name() else {
        return OsString::from("dataset");
    };
    let file_name = file_name.to_string_lossy().into_owned();
    let lower = file_name.to_ascii_lowercase();
    for suffix in COMPOUND_SUFFIXES.iter().chain(SIMPLE_SUFFIXES.iter()) {
        if lower.ends_with(suffix) && file_name.len() > suffix.len() {
            return OsString::from(&file_name[..file_name.len() - suffix.len()]);
        }
    }
    Path::new(&file_name)
        .file_stem()
        .filter(|stem| !stem.is_empty())
        .map(|stem| stem.to_os_string())
        .unwrap_or_else(|| OsString::from("dataset"))
}

fn create_variant_reader_for_file(
    path: &Path,
) -> Result<
    (
        VariantStreamReader,
        VariantCompression,
        VariantFormat,
        Arc<ReadMetrics>,
    ),
    VariantIoError,
> {
    let source = open_variant_source(path)?;
    let compression = source.compression();
    let format = source.format();
    let metrics = source.metrics();

    let reader = match format {
        VariantFormat::Bcf => {
            let reader: Box<dyn Read + Send> = match compression {
                VariantCompression::Plain => Box::new(source),
                VariantCompression::Bgzf => Box::new(BgzfReader::new(source)),
            };
            VariantStreamReader::Bcf(BcfReader::from(reader))
        }
        VariantFormat::Vcf => {
            let reader: Box<dyn BufRead + Send> = match compression {
                VariantCompression::Plain => Box::new(BufReader::new(source)),
                VariantCompression::Bgzf => Box::new(BgzfReader::new(BufReader::new(source))),
            };
            VariantStreamReader::Vcf(VcfReader::new(reader))
        }
    };

    Ok((reader, compression, format, metrics))
}

/// The header of one variant file, read as the record reader reads it.
pub(crate) fn read_variant_part_header(part: &Path) -> Result<vcf::Header, VariantIoError> {
    let (mut reader, _, _, _) = create_variant_reader_for_file(part)?;
    reader.read_header(part).map_err(VariantIoError::Io)
}

fn print_variant_diagnostics(
    path: &Path,
    compression: Option<VariantCompression>,
    format: Option<VariantFormat>,
    stage: &str,
    err: &(dyn std::error::Error + '_),
) {
    let location = if is_remote_path(path) {
        "remote (GCS/HTTP)"
    } else if path.is_dir() {
        "local directory"
    } else {
        "local file"
    };

    eprintln!("Variant diagnostics:");
    eprintln!("  • Path        : {}", path.display());
    eprintln!("  • Location    : {location}");
    match format {
        Some(kind) => eprintln!("  • Format      : {:?}", kind),
        None => eprintln!("  • Format      : unknown (detected before reader initialization)"),
    }
    match compression {
        Some(mode) => eprintln!("  • Compression : {:?}", mode),
        None => eprintln!("  • Compression : unknown (detected before reader initialization)"),
    }
    eprintln!("  • Stage       : {stage}");
    eprintln!("  • Underlying error: {err}");
    let mut source = err.source();
    while let Some(cause) = source {
        eprintln!("  • Caused by   : {cause}");
        source = cause.source();
    }

    if let Some(VariantCompression::Bgzf) = compression
        && err
            .to_string()
            .to_lowercase()
            .contains("invalid bgzf header")
    {
        eprintln!(
            "  • Hint        : The BGZF stream appears corrupt or truncated; ensure the source is a complete BGZF-compressed .bcf file."
        );
    }
}

fn parse_vcf_dosage_field(
    field: &str,
    alt_index: usize,
    alt_count: usize,
    ploidy: usize,
) -> Result<Option<f64>, VariantIoError> {
    if field.is_empty() || field == "." {
        return Ok(None);
    }
    if alt_index == 0 {
        return reference_dosage_from_alt_values(
            field.split(',').map(parse_numeric_str),
            alt_count,
            ploidy,
        );
    }
    let allele_offset = alt_index
        .checked_sub(1)
        .ok_or_else(|| VariantIoError::Decode("ALT allele index must be one-based".to_string()))?;

    let mut dosage_values = field.split(',');
    let first_value = dosage_values.next().unwrap_or_default();
    if let Some(second_value) = dosage_values.next() {
        let value = match allele_offset {
            0 => first_value,
            1 => second_value,
            offset => {
                let Some(value) = dosage_values.nth(offset - 2) else {
                    return Ok(None);
                };
                value
            }
        };
        return parse_numeric_str(value);
    }

    if alt_count == 1 {
        parse_numeric_str(field)
    } else {
        Err(VariantIoError::Decode(format!(
            "multi-allelic dosage field is scalar for ALT allele index {alt_index}"
        )))
    }
}

fn reference_dosage_from_alt_values(
    values: impl IntoIterator<Item = Result<Option<f64>, VariantIoError>>,
    alt_count: usize,
    ploidy: usize,
) -> Result<Option<f64>, VariantIoError> {
    let mut total = 0.0;
    let mut count = 0;
    let mut missing = false;
    for value in values {
        count += 1;
        match value? {
            Some(value) if value.is_finite() && value >= 0.0 => total += value,
            Some(_) => {
                return Err(VariantIoError::Decode(
                    "DS values must be finite and nonnegative".into(),
                ));
            }
            None => missing = true,
        }
    }
    if count != alt_count {
        return Err(VariantIoError::Decode(format!(
            "DS field has {count} values, expected {alt_count} alternate allele dosages"
        )));
    }
    if missing {
        return Ok(None);
    }
    if total > ploidy as f64 + 1e-6 {
        return Err(VariantIoError::Decode(
            "total ALT dosage exceeds sample ploidy".into(),
        ));
    }
    Ok(Some((ploidy as f64 - total).max(0.0)))
}

fn vcf_genotype_ploidy(genotype: Option<&str>) -> usize {
    // DS without a GT ploidy annotation uses the diploid dosage convention.
    genotype
        .filter(|value| !value.is_empty() && *value != ".")
        .map_or(2, |value| value.split(['/', '|']).count())
}

fn parse_vcf_gp(
    field: &str,
    alt_index: usize,
    alt_count: usize,
) -> Result<Option<f64>, VariantIoError> {
    if field.is_empty() || field == "." {
        return Ok(None);
    }
    let values = field
        .split(',')
        .map(parse_numeric_str)
        .collect::<Result<Option<Vec<_>>, _>>()?;
    values.map_or(Ok(None), |values| {
        expected_dosage_from_gp_values(&values, alt_index, alt_count)
    })
}

/// The copies of ALT `alt_index` that a GP expects. `None` for zeros alone, which files made from
/// Oxford's have for a person without data.
fn expected_dosage_from_gp_values(
    values: &[f64],
    alt_index: usize,
    alt_count: usize,
) -> Result<Option<f64>, VariantIoError> {
    if alt_index > alt_count {
        return Err(VariantIoError::Decode(format!(
            "ALT allele index {alt_index} is out of range for {alt_count} alternate alleles"
        )));
    }
    // A probability written with two decimal places may be rounded up by half of the last.
    if values.iter().any(|&value| value > 1.005) {
        return Err(VariantIoError::Decode(
            "a GP value is more than 1, so GP does not hold probabilities: VCF 4.2 and older \
             define it as phred-scaled; remove GP from the file to use its GT"
                .to_string(),
        ));
    }
    if values.iter().any(|&value| value < 0.0) {
        return Err(VariantIoError::Decode(
            "GP probabilities must be nonnegative".to_string(),
        ));
    }
    if values.iter().all(|&value| value == 0.0) {
        return Ok(None);
    }

    let allele_count = alt_count + 1;
    if values.len() == allele_count {
        return Ok(Some(values[alt_index]));
    }
    let expected_len = allele_count
        .checked_mul(allele_count + 1)
        .map(|n| n / 2)
        .ok_or_else(|| VariantIoError::Decode("GP allele count overflow".to_string()))?;
    if values.len() != expected_len {
        return Err(VariantIoError::Decode(format!(
            "GP field has {} values, expected {expected_len} for {alt_count} alternate alleles",
            values.len()
        )));
    }

    let mut dosage = 0.0f64;
    let mut idx = 0usize;
    for second in 0..allele_count {
        for first in 0..=second {
            let copies = usize::from(first == alt_index) + usize::from(second == alt_index);
            dosage += values[idx] * copies as f64;
            idx += 1;
        }
    }
    Ok(Some(dosage))
}

/// Decodes one ALT's dosages into `dest`, returning false when the record has
/// dosages but no GT. They are on the diploid scale: a call of one allele, and the
/// dosage beside it, count twice, as the homozygous call that a `.bed` holds and
/// plink2 imports. So a heterozygous 1.0 can only come from a call of two alleles.
fn decode_vcf_record(
    record: &VcfRecord,
    alt_index: usize,
    alt_count: usize,
    n_samples: usize,
    prefer_ds: bool,
    calls_over_dosages: bool,
    dest: &mut [f64],
) -> Result<bool, VariantIoError> {
    dest[..n_samples].fill(f64::NAN);

    let samples = record.samples();
    if samples.is_empty() {
        return Ok(true);
    }

    let mut ds_index = None;
    let mut gp_index = None;
    let mut gt_index = None;
    for (idx, key) in samples.keys().iter().enumerate() {
        if prefer_ds {
            if ds_index.is_none() && key == "DS" {
                ds_index = Some(idx);
            }
            if gp_index.is_none() && key == "GP" {
                gp_index = Some(idx);
            }
        }
        if gt_index.is_none() && key == key::GENOTYPE {
            gt_index = Some(idx);
        }
    }
    if calls_over_dosages && gt_index.is_some() {
        ds_index = None;
        gp_index = None;
    }

    let dosage_format_present = prefer_ds && (ds_index.is_some() || gp_index.is_some());
    let gt_idx = match gt_index {
        Some(idx) => Some(idx),
        None if dosage_format_present => None,
        None => {
            return Err(VariantIoError::Decode(
                "VCF record is missing GT, DS, or GP FORMAT fields".to_string(),
            ));
        }
    };

    for (sample_idx, sample) in samples.iter().enumerate().take(n_samples) {
        let mut ds_field: Option<&str> = None;
        let mut gp_field: Option<&str> = None;
        let mut gt_field: Option<&str> = None;

        for (idx, field) in sample.as_ref().split(':').enumerate() {
            if prefer_ds {
                if ds_index == Some(idx) {
                    ds_field = Some(field);
                }
                if gp_index == Some(idx) {
                    gp_field = Some(field);
                }
            }
            if gt_idx == Some(idx) {
                gt_field = Some(field);
            }
        }

        let ploidy = vcf_genotype_ploidy(gt_field);
        let scale = if ploidy == 1 {
            2.0
        } else {
            1.0
        };

        if prefer_ds {
            if let Some(value) = ds_field
                && let Some(parsed) = parse_vcf_dosage_field(value, alt_index, alt_count, ploidy)?
            {
                dest[sample_idx] = scale * parsed;
                continue;
            }
            if let Some(value) = gp_field
                && let Some(parsed) = parse_vcf_gp(value, alt_index, alt_count)?
            {
                dest[sample_idx] = scale * parsed;
                continue;
            }
        }

        if let Some(value) = gt_field
            && let Some(parsed) = parse_vcf_genotype(value, alt_index)?
        {
            dest[sample_idx] = scale * parsed;
        }
    }

    Ok(gt_idx.is_some())
}

/// [`decode_vcf_record`] for a BCF record.
fn decode_bcf_record(
    record: &BcfRecord,
    header: &vcf::Header,
    alt_index: usize,
    alt_count: usize,
    n_samples: usize,
    prefer_ds: bool,
    calls_over_dosages: bool,
    dest: &mut [f64],
) -> Result<bool, VariantIoError> {
    dest[..n_samples].fill(f64::NAN);

    let samples = record
        .samples()
        .map_err(|err| VariantIoError::Decode(format!("failed to access BCF samples: {err}")))?;

    if samples.format_count() == 0 {
        return Ok(true);
    }

    // GT is read from the sample block's own bytes: noodles decodes only 8-bit
    // allele codes and panics on the 16- and 32-bit widths BCF also allows.
    let gt_series = match header.string_maps().strings().get_index_of(key::GENOTYPE) {
        Some(gt_key) => {
            use vcf::variant::record::Samples as _;
            GenotypeSeries::find(samples.as_ref(), samples.format_count(), samples.len(), gt_key)
                .map_err(|err| VariantIoError::Decode(err.to_string()))?
        }
        None => None,
    };
    let mut ds_series = None;
    let mut gp_series = None;

    for result in samples.series() {
        let series = result
            .map_err(|err| VariantIoError::Decode(format!("failed to read BCF series: {err}")))?;
        let name = series.name(header).map_err(|err| {
            VariantIoError::Decode(format!("failed to resolve BCF FORMAT name: {err}"))
        })?;

        if prefer_ds && name == "DS" {
            ds_series = Some(series);
        } else if prefer_ds && name == "GP" {
            gp_series = Some(series);
        }
    }

    if gt_series.is_none() && ds_series.is_none() && gp_series.is_none() {
        return Err(VariantIoError::Decode(
            "BCF record is missing GT, DS, or GP FORMAT fields".to_string(),
        ));
    }
    if calls_over_dosages && gt_series.is_some() {
        ds_series = None;
        gp_series = None;
    }
    if let Some(series) = ds_series {
        decode_bcf_numeric_series(
            series,
            header,
            alt_index,
            alt_count,
            gt_series.as_ref(),
            dest,
        )?;
    }
    if let Some(series) = gp_series {
        decode_bcf_gp_series(series, header, alt_index, alt_count, dest)?;
    }
    if let Some(series) = &gt_series {
        decode_bcf_genotype_series(series, alt_index, dest)?;
        for (sample_idx, value) in dest[..n_samples].iter_mut().enumerate() {
            if !value.is_nan() && bcf_genotype_ploidy(Some(series), sample_idx)? == 1 {
                *value *= 2.0;
            }
        }
    }

    Ok(gt_series.is_some())
}

fn decode_bcf_numeric_series(
    series: noodles_bcf::record::samples::Series<'_>,
    header: &vcf::Header,
    alt_index: usize,
    alt_count: usize,
    gt_series: Option<&GenotypeSeries<'_>>,
    dest: &mut [f64],
) -> Result<(), VariantIoError> {
    for (sample_idx, slot) in dest.iter_mut().enumerate() {
        if let Some(value) = series.get(header, sample_idx) {
            match value {
                Some(Ok(series_value)) => {
                    let ploidy = if alt_index == 0 {
                        bcf_genotype_ploidy(gt_series, sample_idx)?
                    } else {
                        2
                    };
                    if let Some(parsed) =
                        numeric_from_series_value(series_value, alt_index, alt_count, ploidy)?
                    {
                        *slot = parsed;
                    }
                }
                Some(Err(err)) => {
                    return Err(VariantIoError::Decode(format!(
                        "failed to decode BCF FORMAT value: {err}"
                    )));
                }
                None => {}
            }
        } else {
            return Err(VariantIoError::Decode(
                "BCF FORMAT series shorter than expected".to_string(),
            ));
        }
    }
    Ok(())
}

fn decode_bcf_genotype_series(
    series: &GenotypeSeries<'_>,
    alt_index: usize,
    dest: &mut [f64],
) -> Result<(), VariantIoError> {
    for (sample_idx, slot) in dest.iter_mut().enumerate() {
        if !slot.is_nan() {
            continue;
        }

        let Some(alleles) = series.alleles(sample_idx) else {
            return Err(VariantIoError::Decode(
                "BCF FORMAT series shorter than expected".to_string(),
            ));
        };
        if let Some(value) = dosage_from_alleles(alleles, alt_index)? {
            *slot = value;
        }
    }
    Ok(())
}

/// The ALT-`alt_index` dosage of one genotype: a count over its alleles, or
/// missing when any allele is `.` or the genotype is empty.
fn dosage_from_alleles(
    alleles: impl Iterator<Item = Result<Allele, MalformedSamples>>,
    alt_index: usize,
) -> Result<Option<f64>, VariantIoError> {
    let mut dosage = 0.0f64;
    let mut seen = false;
    for allele in alleles {
        match allele.map_err(|err| VariantIoError::Decode(err.to_string()))? {
            Some(position) if position == alt_index => {
                dosage += 1.0;
                seen = true;
            }
            Some(_) => seen = true,
            None => return Ok(None),
        }
    }
    Ok(seen.then_some(dosage))
}

fn numeric_from_series_value(
    value: SeriesValue<'_>,
    alt_index: usize,
    alt_count: usize,
    ploidy: usize,
) -> Result<Option<f64>, VariantIoError> {
    match value {
        SeriesValue::Integer(n) => {
            if alt_count == 1 {
                if alt_index == 0 {
                    reference_dosage_from_alt_values([Ok(Some(n as f64))], alt_count, ploidy)
                } else {
                    Ok(Some(n as f64))
                }
            } else {
                Err(VariantIoError::Decode(format!(
                    "multi-allelic integer dosage field is scalar for ALT allele index {alt_index}"
                )))
            }
        }
        SeriesValue::Float(n) => {
            if alt_count == 1 {
                if alt_index == 0 {
                    reference_dosage_from_alt_values([Ok(Some(n as f64))], alt_count, ploidy)
                } else {
                    Ok(Some(n as f64))
                }
            } else {
                Err(VariantIoError::Decode(format!(
                    "multi-allelic float dosage field is scalar for ALT allele index {alt_index}"
                )))
            }
        }
        SeriesValue::String(text) => {
            parse_vcf_dosage_field(text.as_ref(), alt_index, alt_count, ploidy)
        }
        SeriesValue::Array(array) => numeric_from_series_array(array, alt_index, alt_count, ploidy),
        SeriesValue::Genotype(genotype) => {
            dosage_from_series_genotype(genotype.as_ref(), alt_index)
        }
        SeriesValue::Character(_) => Ok(None),
    }
}

fn numeric_from_series_array(
    array: SeriesArray<'_>,
    alt_index: usize,
    alt_count: usize,
    ploidy: usize,
) -> Result<Option<f64>, VariantIoError> {
    if alt_index == 0 {
        return match array {
            SeriesArray::Integer(values) => reference_dosage_from_alt_values(
                values.iter().map(|item| {
                    item.map(|value| value.map(|value| value as f64))
                        .map_err(VariantIoError::Io)
                }),
                alt_count,
                ploidy,
            ),
            SeriesArray::Float(values) => reference_dosage_from_alt_values(
                values.iter().map(|item| {
                    item.map(|value| value.map(|value| value as f64))
                        .map_err(VariantIoError::Io)
                }),
                alt_count,
                ploidy,
            ),
            SeriesArray::String(values) => reference_dosage_from_alt_values(
                values.iter().map(|item| {
                    item.map_err(VariantIoError::Io).and_then(|value| {
                        value
                            .map(|value| parse_numeric_str(value.as_ref()))
                            .transpose()
                            .map(Option::flatten)
                    })
                }),
                alt_count,
                ploidy,
            ),
            SeriesArray::Character(_) => Err(VariantIoError::Decode(
                "DS cannot contain character values".into(),
            )),
        };
    }
    let allele_offset = alt_index
        .checked_sub(1)
        .ok_or_else(|| VariantIoError::Decode("ALT allele index must be one-based".to_string()))?;
    match array {
        SeriesArray::Integer(values) => match values.iter().nth(allele_offset) {
            Some(Ok(Some(value))) => Ok(Some(value as f64)),
            Some(Ok(None)) | None => Ok(None),
            Some(Err(err)) => Err(VariantIoError::Decode(format!(
                "failed to decode BCF integer array: {err}"
            ))),
        },
        SeriesArray::Float(values) => match values.iter().nth(allele_offset) {
            Some(Ok(Some(value))) => Ok(Some(value as f64)),
            Some(Ok(None)) | None => Ok(None),
            Some(Err(err)) => Err(VariantIoError::Decode(format!(
                "failed to decode BCF float array: {err}"
            ))),
        },
        SeriesArray::String(values) => match values.iter().nth(allele_offset) {
            Some(Ok(Some(value))) => parse_numeric_str(value.as_ref()),
            Some(Ok(None)) | None => Ok(None),
            Some(Err(err)) => Err(VariantIoError::Decode(format!(
                "failed to decode BCF string array: {err}"
            ))),
        },
        SeriesArray::Character(_) => Ok(None),
    }
}

fn bcf_genotype_ploidy(
    series: Option<&GenotypeSeries<'_>>,
    sample_idx: usize,
) -> Result<usize, VariantIoError> {
    let Some(series) = series else {
        return Ok(2);
    };
    let Some(alleles) = series.alleles(sample_idx) else {
        return Err(VariantIoError::Decode(
            "BCF GT series shorter than expected".into(),
        ));
    };
    let mut ploidy = 0;
    for allele in alleles {
        allele.map_err(|err| VariantIoError::Decode(err.to_string()))?;
        ploidy += 1;
    }
    if ploidy == 0 {
        return Err(VariantIoError::Decode("empty BCF genotype".into()));
    }
    Ok(ploidy)
}

fn dosage_from_series_genotype(
    genotype: &dyn series::value::Genotype,
    alt_index: usize,
) -> Result<Option<f64>, VariantIoError> {
    let mut dosage = 0.0f64;
    let mut seen = false;
    for result in genotype.iter() {
        let (position, _) = result.map_err(|err| {
            VariantIoError::Decode(format!("failed to decode genotype allele: {err}"))
        })?;
        match position {
            Some(position) if position == alt_index => {
                dosage += 1.0;
                seen = true;
            }
            Some(_) => {
                seen = true;
            }
            None => return Ok(None),
        }
    }
    if seen { Ok(Some(dosage)) } else { Ok(None) }
}

fn parse_numeric_str(text: &str) -> Result<Option<f64>, VariantIoError> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(None);
    }
    let value = trimmed.parse::<f64>().map_err(|err| {
        VariantIoError::Decode(format!("failed to parse numeric string '{trimmed}': {err}"))
    })?;
    // `inf`, `-inf` and `nan` parse, but none of them is a call: a value that
    // is not a finite number carries no genotype information, so it is missing,
    // as `project` already reads it.
    Ok(value.is_finite().then_some(value))
}

fn parse_vcf_genotype(field: &str, alt_index: usize) -> Result<Option<f64>, VariantIoError> {
    if field.is_empty() {
        return Ok(None);
    }

    let mut dosage = 0.0f64;
    let mut seen = false;
    let bytes = field.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        match bytes[idx] {
            b'/' | b'|' => {
                idx += 1;
            }
            b'.' => return Ok(None),
            b'0'..=b'9' => {
                let start = idx;
                idx += 1;
                while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                    idx += 1;
                }
                let allele = field[start..idx].parse::<usize>().map_err(|err| {
                    VariantIoError::Decode(format!(
                        "failed to parse genotype allele '{field}': {err}"
                    ))
                })?;
                if allele == alt_index {
                    dosage += 1.0;
                }
                seen = true;
            }
            other => {
                return Err(VariantIoError::Decode(format!(
                    "unexpected character '{other}' in genotype field"
                )));
            }
        }
    }

    if seen { Ok(Some(dosage)) } else { Ok(None) }
}

fn decode_plink_variant(bytes: &[u8], dest: &mut [f64], n_samples: usize, table: &[[f64; 4]; 256]) {
    debug_assert!(dest.len() >= n_samples);
    debug_assert!(bytes.len() >= n_samples.div_ceil(4));

    let (full_dest, tail_dest) = dest[..n_samples].as_chunks_mut::<4>();
    let full_bytes = full_dest.len();
    for (&byte, chunk) in bytes[..full_bytes].iter().zip(full_dest) {
        let decoded = &table[byte as usize];
        chunk[0] = decoded[0];
        chunk[1] = decoded[1];
        chunk[2] = decoded[2];
        chunk[3] = decoded[3];
    }

    if !tail_dest.is_empty() {
        let decoded = &table[bytes[full_bytes] as usize];
        match tail_dest {
            [a] => *a = decoded[0],
            [a, b] => (*a, *b) = (decoded[0], decoded[1]),
            [a, b, c] => (*a, *b, *c) = (decoded[0], decoded[1], decoded[2]),
            _ => unreachable!("a PLINK byte contains at most three tail samples"),
        }
    }
}

#[inline(always)]
fn decode_plink_variant_rows(
    bytes: &[u8],
    dest: &mut [f64],
    physical_n_samples: usize,
    sample_byte_masks: Option<&[u8]>,
    table: &[[f64; 4]; 256],
) {
    let Some(masks) = sample_byte_masks else {
        decode_plink_variant(bytes, dest, physical_n_samples, table);
        return;
    };

    debug_assert!(dest.len() <= physical_n_samples);
    debug_assert!(bytes.len() >= physical_n_samples.div_ceil(4));
    let valid = for_each_packed_masked_code(bytes, masks, dest.len(), |logical, code| {
        dest[logical] = match code {
            0 => 0.0,
            1 => f64::NAN,
            2 => 1.0,
            3 => 2.0,
            _ => unreachable!(),
        };
    });
    debug_assert!(valid.is_some());
}

#[inline(always)]
pub(crate) fn plink_standardized_code_values(mean: f64, inv: f64, weight: f64, swap: bool) -> [f64; 4] {
    let transform = |raw: f64| {
        let value = (raw - mean) * inv;
        if (weight - 1.0).abs() < f64::EPSILON {
            value
        } else {
            value * weight
        }
    };
    let mut zero = transform(0.0);
    let one = transform(1.0);
    let mut two = transform(2.0);
    if swap {
        std::mem::swap(&mut zero, &mut two);
    }
    [zero, 0.0, one, two]
}

#[inline(always)]
fn plink_standardized_byte_table(code_values: &[f64; 4]) -> [[f64; 4]; 256] {
    std::array::from_fn(|byte| {
        let byte = byte as u8;
        [
            code_values[(byte & 0b11) as usize],
            code_values[((byte >> 2) & 0b11) as usize],
            code_values[((byte >> 4) & 0b11) as usize],
            code_values[((byte >> 6) & 0b11) as usize],
        ]
    })
}

#[inline(always)]
fn decode_plink_variant_standardized_bytes(
    bytes: &[u8],
    dest: &mut [f64],
    n_samples: usize,
    byte_table: &[[f64; 4]; 256],
) {
    debug_assert!(dest.len() >= n_samples);
    debug_assert!(bytes.len() >= n_samples.div_ceil(4));

    // Whole-array stores, not `copy_from_slice`: the slice copy is an out-of-line
    // call per byte whenever it lands in another codegen unit.
    let (full_dest, tail_dest) = dest[..n_samples].as_chunks_mut::<4>();
    let full_bytes = full_dest.len();
    for (&byte, chunk) in bytes[..full_bytes].iter().zip(full_dest) {
        *chunk = byte_table[byte as usize];
    }

    if !tail_dest.is_empty() {
        let decoded = &byte_table[bytes[full_bytes] as usize];
        for (slot, &value) in tail_dest.iter_mut().zip(decoded) {
            *slot = value;
        }
    }
}

#[inline(always)]
fn decode_plink_variant_standardized_rows(
    bytes: &[u8],
    dest: &mut [f64],
    physical_n_samples: usize,
    sample_byte_masks: Option<&[u8]>,
    code_values: &[f64; 4],
) {
    let byte_table = plink_standardized_byte_table(code_values);
    let Some(masks) = sample_byte_masks else {
        decode_plink_variant_standardized_bytes(bytes, dest, physical_n_samples, &byte_table);
        return;
    };

    debug_assert!(dest.len() <= physical_n_samples);
    debug_assert!(bytes.len() >= physical_n_samples.div_ceil(4));
    let mut logical = 0usize;
    for (&byte, &mask) in bytes.iter().zip(masks) {
        if mask == 0b1111 {
            let lanes: &mut [f64; 4] = (&mut dest[logical..logical + 4])
                .try_into()
                .expect("a retained byte fills four lanes");
            *lanes = byte_table[byte as usize];
            logical += 4;
        } else {
            let mut retained = mask;
            while retained != 0 {
                let lane = retained.trailing_zeros() as usize;
                retained &= retained - 1;
                dest[logical] = byte_table[byte as usize][lane];
                logical += 1;
            }
        }
    }
    debug_assert_eq!(logical, dest.len());
}

#[inline]
fn swap_plink_dosages(dest: &mut [f64]) {
    for value in dest {
        if !value.is_nan() {
            *value = 2.0 - *value;
        }
    }
}

fn decode_table() -> &'static [[f64; 4]; 256] {
    static TABLE: OnceLock<[[f64; 4]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [[0.0f64; 4]; 256];
        for byte in 0u16..256 {
            for offset in 0..4 {
                let code = ((byte >> (offset * 2)) & 0b11) as u8;
                table[byte as usize][offset] = match code {
                    0 => 0.0,
                    1 => f64::NAN,
                    2 => 1.0,
                    3 => 2.0,
                    _ => unreachable!(),
                };
            }
        }
        table
    })
}

/// `path` as the `extension` member of its PLINK 1 fileset. A member path (`.bed`,
/// `.bim`, `.fam`) has its extension swapped; anything else is a prefix, and the
/// extension is appended. `Path::with_extension` would replace the last dot segment
/// of a per-chromosome prefix such as `acaf_threshold.chr22`, and look for
/// `acaf_threshold.bed`.
fn normalize_path(path: &Path, extension: &str) -> PathBuf {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if ext == extension => path.to_owned(),
        Some(ext)
            if ["bed", "bim", "fam"]
                .iter()
                .any(|m| ext.eq_ignore_ascii_case(m)) =>
        {
            path.with_extension(extension)
        }
        _ => append_member_extension(path, extension),
    }
}

/// `prefix` with `.extension` appended, whatever dots the prefix holds.
fn append_member_extension(prefix: &Path, extension: &str) -> PathBuf {
    let mut member = prefix.as_os_str().to_os_string();
    member.push(".");
    member.push(extension);
    PathBuf::from(member)
}

/// The member a bare local fileset prefix names: `<prefix>.bed` when that file
/// exists, else `<prefix>.pgen`. `None` for a path that exists, a remote path, or a
/// prefix with neither member, all of which open as before. `.bed` wins, as it does
/// for `gnomon score`.
fn resolve_fileset_prefix(path: &Path) -> Option<PathBuf> {
    if is_remote_path(path) || path.exists() {
        return None;
    }
    ["bed", "pgen"]
        .into_iter()
        .map(|extension| append_member_extension(path, extension))
        .find(|member| member.is_file())
}

fn is_pgen_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "pgen" | "pvar" | "psam"))
}

/// The `.pgen`, `.pvar` and `.psam` of the PLINK 2 fileset `path` names, by member
/// or by prefix. The member extensions are appended to the prefix: swapping them in
/// with `Path::with_extension` would turn `acaf_threshold.chr22.pgen` into
/// `acaf_threshold.pvar`.
fn normalize_pgen_paths(path: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let prefix = if is_pgen_path(path) {
        path.with_extension("")
    } else {
        path.to_owned()
    };
    (
        append_member_extension(&prefix, "pgen"),
        append_member_extension(&prefix, "pvar"),
        append_member_extension(&prefix, "psam"),
    )
}

/// The first six fields of a `.bim` or `.fam` line, exactly as `split_whitespace`
/// yields them, or `None` when the line has fewer.
///
/// `split_whitespace` decodes the line char by char. An ASCII line is split on
/// the ASCII members of `char::is_whitespace` (tab, LF, VT, FF, CR, space) byte
/// by byte instead; any other line still goes through `split_whitespace`.
fn first_six_fields(line: &[u8]) -> Result<Option<[&str; 6]>, str::Utf8Error> {
    let text = str::from_utf8(line)?;
    let mut fields = [""; 6];
    if !text.is_ascii() {
        let mut words = text.split_whitespace();
        for field in &mut fields {
            let Some(word) = words.next() else {
                return Ok(None);
            };
            *field = word;
        }
        return Ok(Some(fields));
    }
    let bytes = text.as_bytes();
    let is_space = |byte: u8| byte == b' ' || (b'\t'..=b'\r').contains(&byte);
    let mut cursor = 0;
    for field in &mut fields {
        while cursor < bytes.len() && is_space(bytes[cursor]) {
            cursor += 1;
        }
        if cursor == bytes.len() {
            return Ok(None);
        }
        let start = cursor;
        while cursor < bytes.len() && !is_space(bytes[cursor]) {
            cursor += 1;
        }
        *field = &text[start..cursor];
    }
    Ok(Some(fields))
}

fn read_fam_records(path: &Path) -> Result<Vec<SampleRecord>, PlinkIoError> {
    let mut reader = open_text_source(path)?;
    read_fam_records_from_source(path, &mut *reader)
}

fn read_fam_records_from_source(
    path: &Path,
    reader: &mut dyn TextSource,
) -> Result<Vec<SampleRecord>, PlinkIoError> {
    let mut records = Vec::new();
    let mut line_no = 0usize;

    while let Some(line) = reader.next_line()? {
        line_no += 1;
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let fields = first_six_fields(line).map_err(|err| PlinkIoError::Utf8 {
            path: path.display().to_string(),
            source: err,
        })?;
        let Some([fid, iid, pid, mid, sex, phenotype]) = fields else {
            return Err(PlinkIoError::MalformedRecord {
                path: path.display().to_string(),
                line: line_no,
                message: "expected 6 whitespace-delimited fields".to_string(),
            });
        };

        records.push(SampleRecord {
            family_id: fid.to_string(),
            individual_id: iid.to_string(),
            paternal_id: pid.to_string(),
            maternal_id: mid.to_string(),
            sex: sex.to_string(),
            phenotype: phenotype.to_string(),
        });
    }

    Ok(records)
}

pub(crate) struct SortedPositionError {
    chromosome: String,
    previous_position: u64,
    position: u64,
    record: usize,
}

#[derive(Default)]
pub(crate) struct ChromPositionSortState {
    current_chromosome_raw: String,
    current_chromosome_key: String,
    current_position: Option<u64>,
    previous_positions_by_chrom: HashMap<String, u64>,
}

impl ChromPositionSortState {
    #[inline]
    fn clear(&mut self) {
        self.current_chromosome_raw.clear();
        self.current_chromosome_key.clear();
        self.current_position = None;
        self.previous_positions_by_chrom.clear();
    }

    #[inline]
    pub(crate) fn observe(
        &mut self,
        chromosome: &str,
        position: u64,
        record: usize,
    ) -> Result<(), SortedPositionError> {
        if let Some(previous) = self.current_position
            && self.current_chromosome_raw == chromosome
        {
            if position < previous {
                return Err(SortedPositionError {
                    chromosome: self.current_chromosome_key.clone(),
                    previous_position: previous,
                    position,
                    record,
                });
            }
            self.current_position = Some(position);
            return Ok(());
        }

        let chromosome_key = sort_chromosome_key(chromosome);
        if let Some(previous) = self.current_position {
            self.previous_positions_by_chrom
                .insert(self.current_chromosome_key.clone(), previous);
        }

        if let Some(&previous) = self.previous_positions_by_chrom.get(&chromosome_key)
            && position < previous
        {
            return Err(SortedPositionError {
                chromosome: chromosome_key,
                previous_position: previous,
                position,
                record,
            });
        }

        self.current_chromosome_raw.clear();
        self.current_chromosome_raw.push_str(chromosome);
        self.current_chromosome_key = chromosome_key;
        self.current_position = Some(position);
        Ok(())
    }
}

fn sort_chromosome_key(chromosome: &str) -> String {
    let trimmed = chromosome.trim();
    let without_prefix = if trimmed
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("chr"))
    {
        &trimmed[3..]
    } else {
        trimmed
    };
    without_prefix.to_ascii_uppercase()
}

impl From<SortedPositionError> for VariantIoError {
    fn from(err: SortedPositionError) -> Self {
        Self::Unsorted {
            chromosome: err.chromosome,
            previous_position: err.previous_position,
            position: err.position,
            record: err.record,
        }
    }
}

fn validate_chrom_position_sorted(
    sorted_positions: &mut ChromPositionSortState,
    chromosome: &str,
    position: u64,
    record: usize,
) -> Result<(), SortedPositionError> {
    sorted_positions.observe(chromosome, position, record)
}

fn count_bim_records(path: &Path) -> Result<usize, PlinkIoError> {
    let mut iter = PlinkVariantRecordIter::new(path.to_path_buf(), open_text_source(path)?);
    let mut count = 0usize;
    let mut sorted_positions = ChromPositionSortState::default();
    // Each line is validated through its borrowed columns, so counting allocates
    // nothing per variant.
    while let Some(result) = iter.next_with(|fields, path, line| {
        let position = fields[3]
            .parse::<u64>()
            .map_err(|err| PlinkIoError::MalformedRecord {
                path: path.display().to_string(),
                line,
                message: format!(
                    "invalid position '{}' for variant {}: {err}",
                    fields[3], fields[1]
                ),
            })?;
        if position == 0 {
            return Err(PlinkIoError::MalformedRecord {
                path: path.display().to_string(),
                line,
                message: format!("position must be positive for variant {}", fields[1]),
            });
        }
        validate_chrom_position_sorted(&mut sorted_positions, fields[0], position, line).map_err(
            |err| PlinkIoError::MalformedRecord {
                path: path.display().to_string(),
                line,
                message: format!(
                    "variants are not position-sorted within chromosome {}: position {} appears after position {}",
                    err.chromosome, err.position, err.previous_position
                ),
            },
        )
    }) {
        result?;
        count += 1;
    }
    Ok(count)
}

fn is_remote_path(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.starts_with("gs://") || s.starts_with("http://") || s.starts_with("https://"))
        .unwrap_or(false)
}

fn is_http_path(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.starts_with("http://") || s.starts_with("https://"))
        .unwrap_or(false)
}

fn decode_bcf_gp_series(
    series: noodles_bcf::record::samples::Series<'_>,
    header: &vcf::Header,
    alt_index: usize,
    alt_count: usize,
    dest: &mut [f64],
) -> Result<(), VariantIoError> {
    for (sample_idx, slot) in dest.iter_mut().enumerate() {
        if !slot.is_nan() {
            continue;
        }
        let Some(value) = series.get(header, sample_idx) else {
            return Err(VariantIoError::Decode(
                "BCF GP series shorter than expected".to_string(),
            ));
        };

        match value {
            Some(Ok(SeriesValue::Array(SeriesArray::Float(v)))) => {
                let mut values = Vec::new();
                let mut missing = false;
                for item in v.iter() {
                    match item {
                        Ok(Some(value)) if value.is_finite() => values.push(value as f64),
                        Ok(Some(_)) | Ok(None) => {
                            missing = true;
                            break;
                        }
                        Err(err) => {
                            return Err(VariantIoError::Decode(format!(
                                "failed to decode BCF GP value: {err}"
                            )));
                        }
                    }
                }
                if !missing
                    && let Some(dosage) =
                        expected_dosage_from_gp_values(&values, alt_index, alt_count)?
                {
                    *slot = dosage;
                }
            }
            Some(Ok(_)) => {}
            Some(Err(err)) => {
                return Err(VariantIoError::Decode(format!(
                    "failed to decode BCF GP value: {err}"
                )));
            }
            None => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use noodles_vcf::variant::RecordBuf;
    /// A plink2 .bim lists an insertion T>TA as TA,T and the deletion as T,TA.
    /// Against a model fit on a VCF, whose insertion is (T,TA), both rows match
    /// that one model variant, one swapped and one exactly. The row in the
    /// dataset's prevailing order (here reversed, shown by every SNP) is the
    /// variant, whichever comes first in the file; without a convention the
    /// first claim stands.
    #[test]
    fn a_duplicate_claim_goes_to_the_prevailing_allele_order() {
        use super::ModelKeySelector;
        use crate::map::variant_filter::{MatchKind, VariantKey};

        let snps: Vec<VariantKey> = (0..100u64)
            .map(|i| VariantKey::new_with_alleles("1", 1_000 + i, "A", "G"))
            .collect();
        let insertion = VariantKey::new_with_alleles("1", 500, "T", "TA");
        let mut requested = snps.clone();
        requested.push(insertion.clone());

        let select = |swapped_snps: usize| {
            let mut selector = ModelKeySelector::new(&requested);
            for (i, snp) in snps.iter().enumerate() {
                let (a, b) = snp.alleles.clone().unwrap();
                let (a, b) = if i < swapped_snps { (b, a) } else { (a, b) };
                selector.observe(VariantKey::new_with_alleles("1", snp.position, &a, &b));
            }
            // The deletion row (T,TA) comes first and spells the model's key
            // exactly; the insertion row (TA,T) follows, reversed.
            selector.observe(VariantKey::new_with_alleles("1", 500, "T", "TA"));
            selector.observe(VariantKey::new_with_alleles("1", 500, "TA", "T"));
            selector.finish()
        };

        let reversed = select(100);
        assert_eq!(reversed.indices.len(), 101);
        assert_eq!(
            reversed.indices[100], 101,
            "the reversed row is the insertion"
        );
        assert_eq!(reversed.match_kinds[100], MatchKind::Swap);
        assert_eq!(reversed.keys[100], insertion);

        let same_order = select(0);
        assert_eq!(
            same_order.indices[100], 100,
            "the exact row is the insertion"
        );
        assert_eq!(same_order.match_kinds[100], MatchKind::Exact);

        let no_convention = select(50);
        assert_eq!(no_convention.indices[100], 100, "the first claim stands");
        assert_eq!(no_convention.match_kinds[100], MatchKind::Exact);
    }

    /// Under a decisive reversed convention, a lone row matching an indel in
    /// the model's own order is the deletion, not the insertion, and counts as
    /// absent; a lone SNP in that order is still the site and keeps its match.
    #[test]
    fn a_lone_minority_indel_is_absent_but_a_lone_minority_snp_matches() {
        use super::ModelKeySelector;
        use crate::map::variant_filter::{MatchKind, VariantKey};

        // The two lone rows below are unambiguous matches too, so 300 reversed
        // SNPs keep the reversed share above the 99% convention gate.
        let mut requested: Vec<VariantKey> = (0..300u64)
            .map(|i| VariantKey::new_with_alleles("1", 1_000 + i, "A", "G"))
            .collect();
        let insertion = VariantKey::new_with_alleles("1", 500, "T", "TA");
        let snp = VariantKey::new_with_alleles("1", 600, "C", "T");
        requested.push(insertion.clone());
        requested.push(snp.clone());

        let mut selector = ModelKeySelector::new(&requested);
        for i in 0..300u64 {
            selector.observe(VariantKey::new_with_alleles("1", 1_000 + i, "G", "A"));
        }
        selector.observe(VariantKey::new_with_alleles("1", 500, "T", "TA"));
        selector.observe(VariantKey::new_with_alleles("1", 600, "C", "T"));
        let result = selector.finish();
        assert_eq!(result.indices.len(), 301);
        assert_eq!(result.missing, vec![insertion]);
        assert_eq!(result.indices[300], 301, "the SNP row keeps its match");
        assert_eq!(result.match_kinds[300], MatchKind::Exact);
        assert_eq!(result.keys[300], snp);
    }

    use super::*;
    use crate::shared::files::VariantSource;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::path::Path;
    use tempfile::tempdir;

    #[test]
    fn packed_marker_selection_preserves_allele_priority_and_record_errors() {
        struct Lines {
            rows: Vec<Vec<u8>>,
            cursor: usize,
        }
        impl TextSource for Lines {
            fn next_line(&mut self) -> Result<Option<&[u8]>, crate::pipeline_error::PipelineError> {
                let row = self.rows.get(self.cursor);
                self.cursor += 1;
                Ok(row.map(Vec::as_slice))
            }
        }
        fn records(text: &[u8]) -> PlinkVariantRecordIter {
            PlinkVariantRecordIter::new(
                PathBuf::from("fixture.bim"),
                Box::new(Lines {
                    rows: text.split(|b| *b == b'\n').map(<[u8]>::to_vec).collect(),
                    cursor: 0,
                }),
            )
        }
        let exact = VariantKey::new_with_alleles("1", 10, "A", "G");
        let wildcard = VariantKey::new("1", 10);
        let reverse = VariantKey::new_with_alleles("1", 10, "G", "A");
        let swapped = VariantKey::new_with_alleles("2", 20, "T", "C");
        let missing = VariantKey::new_with_alleles("3", 30, "A", "C");
        let requested = vec![
            swapped.clone(),
            wildcard.clone(),
            exact.clone(),
            reverse.clone(),
            exact.clone(),
            missing.clone(),
        ];
        let result = select_plink_variant_records_by_keys(records(
            b"\nchr1 rs1 0 10 a g\n1 duplicate 0 10 A G\n1 rs2 0 10 G A\n1 rs3 0 10 C T\n2 rs4 0 20 C T\n"
        ), &requested).unwrap();
        assert_eq!(result.requested_unique, 5);
        assert_eq!(result.indices, vec![4, 3, 0, 2]);
        assert_eq!(
            result.keys,
            vec![
                swapped,
                VariantKey::new_with_alleles("1", 10, "C", "T"),
                exact,
                reverse
            ]
        );
        assert_eq!(
            result.match_kinds,
            vec![
                MatchKind::Swap,
                MatchKind::Wildcard,
                MatchKind::Exact,
                MatchKind::Exact
            ]
        );
        assert_eq!(result.missing, vec![missing]);
        // An already-filled exact match continues to shadow a wildcard slot.
        let shadow = select_plink_variant_records_by_keys(
            records(b"1 x 0 10 A G\n1 y 0 10 A G"),
            &requested,
        )
        .unwrap();
        assert_eq!(shadow.indices, vec![0]);
        assert!(shadow.missing.contains(&wildcard));
        for text in [b"\n1 x 0 bad A G".as_slice(), b"\n1 x 0 1 A"] {
            assert!(matches!(
                records(text).next_key(),
                Some(Err(PlinkIoError::MalformedRecord { line: 2, .. }))
            ));
        }
        assert!(matches!(
            records(b"1 x 0 1 A \xff").next_key(),
            Some(Err(PlinkIoError::Utf8 { .. }))
        ));
        let record = records(b"chr1 name 0.5 10 a g extra")
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                record.chromosome.as_str(),
                record.identifier.as_str(),
                record.genetic_distance.as_str(),
                record.position.as_str(),
                record.allele1.as_str(),
                record.allele2.as_str()
            ),
            ("chr1", "name", "0.5", "10", "a", "g")
        );
    }

    #[test]
    fn fit_artifacts_append_to_the_full_user_prefix() {
        assert_eq!(
            fit_artifact_path(Path::new("results/pop.eur"), "hwe_scores.bin"),
            PathBuf::from("results/pop.eur.hwe_scores.bin")
        );
    }

    fn fake_bcf_header() -> Vec<u8> {
        let header_text =
            b"##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\n\0";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BCF");
        bytes.push(2);
        bytes.push(2);
        bytes.extend_from_slice(&(header_text.len() as u32).to_le_bytes());
        bytes.extend_from_slice(header_text);
        bytes
    }

    fn write_fake_bcf<P: AsRef<Path>>(path: P, payload: &[u8]) -> std::io::Result<Vec<u8>> {
        let mut file = File::create(path)?;
        let header = fake_bcf_header();
        file.write_all(&header)?;
        file.write_all(payload)?;
        Ok(header)
    }

    fn read_all(mut source: VariantSource) -> Vec<u8> {
        let mut data = Vec::new();
        source.read_to_end(&mut data).unwrap();
        data
    }

    fn pack_plink_codes(codes: &[u8]) -> Vec<u8> {
        codes
            .chunks(4)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |byte, (offset, code)| byte | (code << (offset * 2)))
            })
            .collect()
    }

    #[test]
    fn plink_table_decoder_handles_full_groups_and_every_tail_width() {
        let codes = [0u8, 2, 3, 1, 2, 0, 1, 3, 3];
        let expected = [0.0, 1.0, 2.0, f64::NAN, 1.0, 0.0, f64::NAN, 2.0, 2.0];

        for n_samples in 0..=codes.len() {
            let bytes = pack_plink_codes(&codes[..n_samples]);
            let mut decoded = vec![99.0; n_samples + 3];
            decode_plink_variant(&bytes, &mut decoded, n_samples, decode_table());

            for sample in 0..n_samples {
                if expected[sample].is_nan() {
                    assert!(decoded[sample].is_nan(), "sample {sample}, n={n_samples}");
                } else {
                    assert_eq!(decoded[sample], expected[sample]);
                }
            }
            assert_eq!(&decoded[n_samples..], &[99.0; 3]);
        }
    }

    #[test]
    fn fused_plink_decode_matches_decode_then_standardize() {
        let codes = [0u8, 2, 3, 1, 2, 0, 1, 3, 3];
        let bytes = pack_plink_codes(&codes);
        let mean = 0.75;
        let inv = 1.25;

        for (weight, swap) in [(1.0, false), (0.625, false), (0.625, true)] {
            let mut expected = vec![0.0; codes.len()];
            decode_plink_variant(&bytes, &mut expected, codes.len(), decode_table());
            for value in &mut expected {
                if value.is_nan() {
                    *value = 0.0;
                } else {
                    if swap {
                        *value = 2.0 - *value;
                    }
                    *value = (*value - mean) * inv;
                    if (weight - 1.0_f64).abs() >= f64::EPSILON {
                        *value *= weight;
                    }
                }
            }

            let mut actual = vec![99.0; codes.len()];
            let code_values = plink_standardized_code_values(mean, inv, weight, swap);
            let byte_table = plink_standardized_byte_table(&code_values);
            decode_plink_variant_standardized_bytes(&bytes, &mut actual, codes.len(), &byte_table);
            assert_eq!(actual, expected, "weight={weight}, swap={swap}");
        }
    }

    #[test]
    fn standardized_plink_byte_table_covers_every_code_mask_and_tail() {
        let code_values = [-3.5, 0.0, 1.25, 7.75];
        let byte_table = plink_standardized_byte_table(&code_values);

        for raw_byte in 0u16..=u8::MAX as u16 {
            let byte = raw_byte as u8;
            for n_samples in 0..=4 {
                let mut decoded = vec![99.0; n_samples + 1];
                decode_plink_variant_standardized_bytes(
                    &[byte],
                    &mut decoded,
                    n_samples,
                    &byte_table,
                );
                for (sample, &actual) in decoded.iter().take(n_samples).enumerate() {
                    let code = ((byte >> (sample * 2)) & 0b11) as usize;
                    assert_eq!(actual, code_values[code]);
                }
                assert_eq!(decoded[n_samples], 99.0);
            }

            for mask in 0u8..=0b1111 {
                let retained = mask.count_ones() as usize;
                let mut decoded = vec![99.0; retained];
                decode_plink_variant_standardized_rows(
                    &[byte],
                    &mut decoded,
                    4,
                    Some(&[mask]),
                    &code_values,
                );
                let expected: Vec<f64> = (0..4)
                    .filter(|lane| mask & (1 << lane) != 0)
                    .map(|lane| code_values[((byte >> (lane * 2)) & 0b11) as usize])
                    .collect();
                assert_eq!(decoded, expected, "byte={byte:#04x}, mask={mask:#06b}");
            }
        }
    }

    /// Serves `object` over HTTP, one thread per connection, and records every
    /// requested inclusive byte range, the whole object's too.
    fn serve_object_ranges(object: Vec<u8>) -> (String, Arc<std::sync::Mutex<Vec<(u64, u64)>>>) {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/remote.bed", listener.local_addr().unwrap());
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let object = Arc::new(object);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (object, log) = (Arc::clone(&object), Arc::clone(&log));
                std::thread::spawn(move || {
                    let mut writer = stream.try_clone().unwrap();
                    let mut reader = BufReader::new(stream);
                    loop {
                        let mut request = String::new();
                        if reader.read_line(&mut request).unwrap_or(0) == 0 {
                            return;
                        }
                        let mut range = None;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            if line == "\r\n" {
                                break;
                            }
                            if let Some(bounds) =
                                line.to_ascii_lowercase().strip_prefix("range: bytes=")
                            {
                                let (start, end) = bounds.trim().split_once('-').unwrap();
                                range = Some((start.parse::<u64>().unwrap(), end.parse::<u64>().unwrap()));
                            }
                        }
                        let len = object.len();
                        let response = match range {
                            _ if request.starts_with("HEAD") => {
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n").into_bytes()
                            }
                            Some((start, end)) => {
                                log.lock().unwrap().push((start, end));
                                let mut response = format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{len}\r\nContent-Length: {}\r\n\r\n",
                                    end - start + 1
                                )
                                .into_bytes();
                                response.extend_from_slice(&object[start as usize..=end as usize]);
                                response
                            }
                            None => {
                                log.lock().unwrap().push((0, len as u64 - 1));
                                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n");
                                [head.as_bytes(), &object[..]].concat()
                            }
                        };
                        if writer.write_all(&response).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, requests)
    }

    #[test]
    fn remote_plink_selection_requests_only_selected_rows_and_decodes_like_local() {
        let dir = tempdir().unwrap();
        let bed_path = dir.path().join("remote.bed");
        // 8,001 samples leave a partial final byte in every row, and 4,200
        // rows make the object larger than the one block a remote BED is
        // read whole below.
        let (n_samples, bytes_per_variant, n_variants) = (8_001usize, 2_001usize, 4_200usize);
        let mut object = vec![0x6c, 0x1b, 0x01];
        for variant in 0..n_variants {
            let codes: Vec<u8> = (0..n_samples)
                .map(|sample| ((variant * 7 + sample * 3) % 4) as u8)
                .collect();
            object.extend_from_slice(&pack_plink_codes(&codes));
        }
        std::fs::write(&bed_path, &object).unwrap();
        let (url, requests) = serve_object_ranges(object);
        let remote = open_bed_source(Path::new(&url), None).unwrap();
        assert!(remote.supports_read_plan());
        let local = open_bed_source(&bed_path, None).unwrap();
        assert!(!local.supports_read_plan());

        // Two passes each, in blocks of three: out of file order, a run of
        // adjacent rows, and a repeat that falls behind the prefetch window.
        // A sample subset chosen after the first block rewinds the pass.
        let decode = |bed: BedSource, selection: Option<Vec<usize>>, samples: Option<Vec<usize>>| {
            let kinds = selection.as_ref().map(|rows| {
                (0..rows.len())
                    .map(|slot| if slot % 3 == 1 { MatchKind::Swap } else { MatchKind::Exact })
                    .collect()
            });
            let mut source =
                PlinkVariantBlockSource::new(bed, bytes_per_variant, n_samples, n_variants, selection, kinds);
            if let Some(samples) = samples {
                source.next_block_into(3, &mut vec![99.0; 3 * n_samples]).unwrap();
                source.select_samples(samples).unwrap();
            }
            let rows = source.n_samples();
            let mut decoded = Vec::new();
            let mut storage = vec![99.0; 3 * rows];
            for _ in 0..2 {
                source.reset().unwrap();
                loop {
                    let filled = source.next_block_into(3, &mut storage).unwrap();
                    if filled == 0 {
                        break;
                    }
                    decoded.extend(storage[..filled * rows].iter().map(|value| value.to_bits()));
                }
            }
            decoded
        };
        let selection = vec![31, 30, 3, 4, 5, 17, 3];
        let expected = decode(local.clone(), Some(selection.clone()), None);
        assert_eq!(expected.len(), 2 * selection.len() * n_samples);
        assert_eq!(decode(remote.clone(), Some(selection.clone()), None), expected);
        let subset = Some(vec![0, 2, 5, 6]);
        let expected = decode(local.clone(), Some(selection.clone()), subset.clone());
        assert_eq!(expected.len(), 2 * selection.len() * 4);
        assert_eq!(decode(remote.clone(), Some(selection.clone()), subset), expected);
        let row_bytes = bytes_per_variant as u64;
        let requested_selected_bytes = |byte: u64| {
            byte < 3
                || selection.iter().any(|&row| {
                    let start = 3 + row as u64 * row_bytes;
                    (start..start + row_bytes).contains(&byte)
                })
        };
        for &(start, end) in requests.lock().unwrap().iter() {
            assert!(
                (start..=end).all(requested_selected_bytes),
                "requested unselected bytes {start}-{end}"
            );
        }

        let expected = decode(local, None, None);
        assert_eq!(expected.len(), 2 * n_variants * n_samples);
        assert_eq!(decode(remote, None, None), expected);
    }

    #[test]
    fn remote_plink_rows_downloaded_for_packed_decoders_match_the_mapping() {
        let dir = tempdir().unwrap();
        let bed_path = dir.path().join("packed.bed");
        // Larger than the one block a remote BED is read whole below.
        let (n_samples, bytes_per_variant, n_variants) = (8_001usize, 2_001usize, 4_200usize);
        let mut object = vec![0x6c, 0x1b, 0x01];
        for variant in 0..n_variants {
            let codes: Vec<u8> = (0..n_samples)
                .map(|sample| ((variant * 5 + sample * 7 + sample / 11) % 4) as u8)
                .collect();
            object.extend_from_slice(&pack_plink_codes(&codes));
        }
        std::fs::write(&bed_path, &object).unwrap();
        let (url, _requests) = serve_object_ranges(object);
        // Runs of adjacent rows, a one-row gap, out of file order, and a repeat.
        let selection = vec![7, 8, 9, 11, 12, 40, 3, 4, 4, 5];
        let kinds: Vec<MatchKind> = (0..selection.len())
            .map(|slot| if slot % 4 == 2 { MatchKind::Swap } else { MatchKind::Exact })
            .collect();
        let open = |bed: BedSource| {
            PlinkVariantBlockSource::new(
                bed,
                bytes_per_variant,
                n_samples,
                n_variants,
                Some(selection.clone()),
                Some(kinds.clone()),
            )
        };
        let mut remote = open(open_bed_source(Path::new(&url), None).unwrap());
        let mut local = open(open_bed_source(&bed_path, None).unwrap());

        {
            let remote_view = remote.hard_call_packed().expect("downloaded rows are packed");
            let local_view = local.hard_call_packed().expect("mapped rows are packed");
            assert_eq!(remote_view.n_variants(), local_view.n_variants());
            for start in 0..selection.len() {
                for count in 1..=4 {
                    assert_eq!(
                        remote_view.slice(start, count),
                        local_view.slice(start, count),
                        "slice({start}, {count})"
                    );
                }
                assert_eq!(remote_view.match_kind(start), local_view.match_kind(start));
            }
        }
        assert!(matches!(remote.compact, Some(Some(_))));
        // Model gaps split runs the same way on both.
        let present: Vec<bool> = (0..selection.len() + 2)
            .map(|model| model != 1 && model != 6)
            .collect();
        {
            let remote_view = remote.hard_call_packed().unwrap().with_model_gaps(&present).unwrap();
            let local_view = local.hard_call_packed().unwrap().with_model_gaps(&present).unwrap();
            for start in 0..present.len() {
                for count in 1..=3 {
                    assert_eq!(remote_view.slice(start, count), local_view.slice(start, count));
                }
            }
        }

        let n = selection.len();
        let frequencies: Vec<f64> = (0..n).map(|variant| 0.1 + variant as f64 * 0.07).collect();
        let scales: Vec<f64> = (0..n).map(|variant| 0.5 + variant as f64 * 0.11).collect();
        let weights: Vec<f64> = (0..n).map(|variant| 1.0 + variant as f64 * 0.03).collect();
        let fused = |source: &mut PlinkVariantBlockSource| {
            source.reset().unwrap();
            let mut storage = vec![0.0; n * n_samples];
            let filled = source
                .next_standardized_block_into(n, &mut storage, &frequencies, &scales, Some(&weights))
                .unwrap();
            assert_eq!(filled, Some(n));
            storage.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(fused(&mut remote), fused(&mut local));
        let decode = |source: &mut PlinkVariantBlockSource| {
            source.reset().unwrap();
            let mut storage = vec![0.0; n * n_samples];
            assert_eq!(source.next_block_into(n, &mut storage).unwrap(), n);
            storage.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(decode(&mut remote), decode(&mut local));
    }

    /// A PGEN's rows reach the packed and fused decoders by being decoded once
    /// into compact rows, and give the mapping's slices, standardized blocks and
    /// decoded blocks. A source that cannot read a row declines them, and the
    /// streaming decoder reports the failure at the block that reaches the row.
    #[test]
    fn decoded_plink_rows_compacted_for_packed_decoders_match_the_mapping() {
        struct MemoryRows {
            bytes: Vec<u8>,
            failing: Option<std::ops::Range<u64>>,
        }
        impl crate::files::ByteRangeSource for MemoryRows {
            fn len(&self) -> u64 {
                self.bytes.len() as u64
            }

            fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
                let end = offset + dst.len() as u64;
                let overlaps = self
                    .failing
                    .as_ref()
                    .is_some_and(|failing| offset < failing.end && failing.start < end);
                if overlaps {
                    return Err(PipelineError::Io("unreadable record".to_string()));
                }
                dst.copy_from_slice(&self.bytes[offset as usize..end as usize]);
                Ok(())
            }
        }

        let dir = tempdir().unwrap();
        let bed_path = dir.path().join("decoded.bed");
        // 13 samples leave a partial final byte in every row.
        let (n_samples, bytes_per_variant, n_variants) = (13usize, 4usize, 60usize);
        let mut object = vec![0x6c, 0x1b, 0x01];
        for variant in 0..n_variants {
            let codes: Vec<u8> = (0..n_samples)
                .map(|sample| ((variant * 5 + sample * 7 + sample / 3) % 4) as u8)
                .collect();
            object.extend_from_slice(&pack_plink_codes(&codes));
        }
        std::fs::write(&bed_path, &object).unwrap();
        let decoded = |failing: Option<std::ops::Range<u64>>| {
            BedSource::from_byte_source(Arc::new(MemoryRows {
                bytes: object.clone(),
                failing,
            }))
        };
        let open = |bed: BedSource, selection: Option<Vec<usize>>, decoded_rows: bool| {
            let kinds = selection.as_ref().map(|rows| {
                (0..rows.len())
                    .map(|slot| {
                        if slot % 4 == 2 {
                            MatchKind::Swap
                        } else {
                            MatchKind::Exact
                        }
                    })
                    .collect()
            });
            let mut source = PlinkVariantBlockSource::new(
                bed,
                bytes_per_variant,
                n_samples,
                n_variants,
                selection,
                kinds,
            );
            source.decoded_rows = decoded_rows;
            source
        };

        // Runs of adjacent rows, a one-row gap, out of file order, and a repeat,
        // then every row in file order.
        for selection in [Some(vec![7, 8, 9, 11, 12, 40, 3, 4, 4, 5]), None] {
            let n = selection.as_ref().map_or(n_variants, Vec::len);
            let mut pgen = open(decoded(None), selection.clone(), true);
            let mut local = open(open_bed_source(&bed_path, None).unwrap(), selection, false);
            {
                let pgen_view = pgen.hard_call_packed().expect("decoded rows are packed");
                let local_view = local.hard_call_packed().expect("mapped rows are packed");
                assert_eq!(pgen_view.n_variants(), local_view.n_variants());
                for start in 0..n {
                    for count in 1..=4 {
                        assert_eq!(
                            pgen_view.slice(start, count),
                            local_view.slice(start, count),
                            "slice({start}, {count})"
                        );
                    }
                    assert_eq!(pgen_view.match_kind(start), local_view.match_kind(start));
                }
            }
            assert!(matches!(pgen.compact, Some(Some(_))));

            let frequencies: Vec<f64> = (0..n).map(|variant| 0.1 + variant as f64 * 0.01).collect();
            let scales: Vec<f64> = (0..n).map(|variant| 0.5 + variant as f64 * 0.11).collect();
            let weights: Vec<f64> = (0..n).map(|variant| 1.0 + variant as f64 * 0.03).collect();
            let fused = |source: &mut PlinkVariantBlockSource| {
                source.reset().unwrap();
                let mut storage = vec![0.0; n * n_samples];
                let filled = source
                    .next_standardized_block_into(
                        n,
                        &mut storage,
                        &frequencies,
                        &scales,
                        Some(&weights),
                    )
                    .unwrap();
                assert_eq!(filled, Some(n));
                storage
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(fused(&mut pgen), fused(&mut local));
            let decode = |source: &mut PlinkVariantBlockSource| {
                source.reset().unwrap();
                let mut storage = vec![0.0; n * n_samples];
                assert_eq!(source.next_block_into(n, &mut storage).unwrap(), n);
                storage
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(decode(&mut pgen), decode(&mut local));
        }

        // Row 9 cannot be read: no compact rows, and streaming decodes the rows
        // before its block and reports the failure at that block.
        let row_nine = 3 + 9 * bytes_per_variant as u64;
        let mut failing = open(decoded(Some(row_nine..row_nine + 1)), None, true);
        assert!(failing.hard_call_packed().is_none());
        assert!(matches!(failing.compact, Some(None)));
        let mut storage = vec![0.0; 8 * n_samples];
        assert_eq!(failing.next_block_into(8, &mut storage).unwrap(), 8);
        let err = failing.next_block_into(8, &mut storage).unwrap_err();
        assert!(format!("{err:?}").contains("unreadable record"), "{err:?}");
    }

    #[test]
    fn local_plink_selection_decodes_noncontiguous_mmap_columns_and_swaps() {
        let dir = tempdir().unwrap();
        let bed_path = dir.path().join("selected.bed");
        let physical_codes = [
            [0, 2, 3, 1, 3, 2, 0, 3],
            [2, 2, 2, 2, 2, 2, 2, 2],
            [3, 0, 2, 3, 1, 0, 2, 3],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 3, 2, 0, 1, 3, 2, 0],
        ];
        let mut bed = File::create(&bed_path).unwrap();
        bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
        for codes in physical_codes {
            bed.write_all(&pack_plink_codes(&codes)).unwrap();
        }
        bed.flush().unwrap();

        let mut source = PlinkVariantBlockSource::new(
            open_bed_source(&bed_path, None).unwrap(),
            2,
            8,
            5,
            Some(vec![0, 2, 4]),
            Some(vec![MatchKind::Exact, MatchKind::Exact, MatchKind::Swap]),
        );
        let mut decoded = vec![0.0; 24];
        assert_eq!(source.next_block_into(3, &mut decoded).unwrap(), 3);

        assert_eq!(&decoded[..3], &[0.0, 1.0, 2.0]);
        assert!(decoded[3].is_nan());
        assert_eq!(&decoded[4..8], &[2.0, 1.0, 0.0, 2.0]);
        assert_eq!(&decoded[8..12], &[2.0, 0.0, 1.0, 2.0]);
        assert!(decoded[12].is_nan());
        assert_eq!(&decoded[13..16], &[0.0, 1.0, 2.0]);
        assert_eq!(&decoded[16..20], &[2.0, 0.0, 1.0, 2.0]);
        assert!(decoded[20].is_nan());
        assert_eq!(&decoded[21..24], &[0.0, 1.0, 2.0]);

        let frequencies: [f64; 3] = [0.375, 0.5, 0.625];
        let scales: [f64; 3] = [0.75, 1.25, 0.5];
        let weights: [f64; 3] = [1.0, 0.625, 1.5];
        let raw_decoded = decoded;
        let mut expected = raw_decoded.clone();
        for variant in 0..3 {
            for value in &mut expected[variant * 8..(variant + 1) * 8] {
                if value.is_nan() {
                    *value = 0.0;
                } else {
                    *value = (*value - 2.0 * frequencies[variant]) * scales[variant].recip();
                    if (weights[variant] - 1.0_f64).abs() >= f64::EPSILON {
                        *value *= weights[variant];
                    }
                }
            }
        }

        let mut fused_source = PlinkVariantBlockSource::new(
            open_bed_source(&bed_path, None).unwrap(),
            2,
            8,
            5,
            Some(vec![0, 2, 4]),
            Some(vec![MatchKind::Exact, MatchKind::Exact, MatchKind::Swap]),
        );
        let mut fused = vec![99.0; 24];
        assert_eq!(
            fused_source
                .next_standardized_block_into(3, &mut fused, &frequencies, &scales, Some(&weights),)
                .unwrap(),
            Some(3)
        );
        assert_eq!(fused, expected);

        let sample_selection = vec![1, 3, 4, 7];
        let gather = |values: &[f64]| {
            let mut selected = Vec::with_capacity(3 * sample_selection.len());
            for variant in 0..3 {
                for &sample in &sample_selection {
                    selected.push(values[variant * 8 + sample]);
                }
            }
            selected
        };

        let mut subset_source = PlinkVariantBlockSource::new(
            open_bed_source(&bed_path, None).unwrap(),
            2,
            8,
            5,
            Some(vec![0, 2, 4]),
            Some(vec![MatchKind::Exact, MatchKind::Exact, MatchKind::Swap]),
        );
        subset_source
            .select_samples(sample_selection.clone())
            .unwrap();
        assert_eq!(subset_source.n_samples(), sample_selection.len());
        assert_eq!(
            subset_source
                .hard_call_packed()
                .expect("selected local BED remains packed")
                .sample_selection(),
            Some(sample_selection.as_slice())
        );
        let mut subset = vec![99.0; 3 * sample_selection.len()];
        assert_eq!(subset_source.next_block_into(3, &mut subset).unwrap(), 3);
        let expected_subset = gather(&raw_decoded);
        assert!(subset.iter().zip(&expected_subset).all(
            |(&actual, &expected)| actual == expected || (actual.is_nan() && expected.is_nan())
        ));

        let mut fused_subset_source = PlinkVariantBlockSource::new(
            open_bed_source(&bed_path, None).unwrap(),
            2,
            8,
            5,
            Some(vec![0, 2, 4]),
            Some(vec![MatchKind::Exact, MatchKind::Exact, MatchKind::Swap]),
        );
        fused_subset_source
            .select_samples(sample_selection.clone())
            .unwrap();
        let mut fused_subset = vec![99.0; 3 * sample_selection.len()];
        assert_eq!(
            fused_subset_source
                .next_standardized_block_into(
                    3,
                    &mut fused_subset,
                    &frequencies,
                    &scales,
                    Some(&weights),
                )
                .unwrap(),
            Some(3)
        );
        assert_eq!(fused_subset, gather(&expected));
    }

    #[test]
    fn variant_source_reads_single_file_without_modification() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("sample.bcf");
        let header = write_fake_bcf(&path, &[0x01, 0x02, 0x03]).unwrap();

        let source = open_variant_source(&path).unwrap();
        let bytes = read_all(source);

        let mut expected = header;
        expected.extend_from_slice(&[0x01, 0x02, 0x03]);
        assert_eq!(bytes, expected);
    }

    /// A folder with a part that is cut between two blocks is refused by that part's name,
    /// wherever it stands, by the dataset that a fit, a projection and the sex check open.
    #[test]
    fn a_folder_with_a_part_cut_between_two_blocks_is_refused() {
        use crate::map::io::VcfLikeDataset;

        let dir = tempdir().unwrap();
        let names = ["chr1.vcf.gz", "chr2.vcf.gz", "chr3.vcf.gz"];
        let mut parts = Vec::new();
        for (chromosome, name) in (1..).zip(names) {
            let text = format!(
                "##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                 #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n\
                 {chromosome}\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n"
            );
            let mut whole = Vec::new();
            noodles_bgzf::io::Writer::new(&mut whole).write_all(text.as_bytes()).unwrap();
            let path = dir.path().join(name);
            std::fs::write(&path, &whole).unwrap();
            parts.push((path, whole));
        }
        VcfLikeDataset::open(dir.path()).unwrap();
        for ((path, whole), name) in parts.iter().zip(names) {
            let last = whole.len() - crate::files::BGZF_EOF_BLOCK.len();
            // Between two blocks, and where the header of the next one is not whole.
            for cut in [last, last + 1, last + 17] {
                std::fs::write(path, &whole[..cut]).unwrap();
                let expected = format!("{name}' is truncated");
                let dataset = VcfLikeDataset::open(dir.path()).err().unwrap().to_string();
                assert!(dataset.contains(&expected), "{cut}: {dataset}");
            }
            std::fs::write(path, whole).unwrap();
        }
    }

    /// Of a remote file only the reading tells that it was cut: the block that meets its end is an
    /// error, not a shorter one.
    #[test]
    fn a_remote_file_cut_between_two_blocks_is_an_error() {
        use crate::map::fit::VariantBlockSource;
        use crate::map::io::VcfLikeDataset;

        let header = "##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
                      #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n";
        let mut whole = Vec::new();
        let mut writer = noodles_bgzf::io::Writer::new(&mut whole);
        for text in [header, "1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n", "1\t200\t.\tA\tG\t.\tPASS\t.\tGT\t1/1\n"] {
            writer.write_all(text.as_bytes()).unwrap();
            writer.flush().unwrap();
        }
        drop(writer);
        let read = |object: &[u8]| {
            let (url, _requests) = serve_object_ranges(object.to_vec());
            let dataset = VcfLikeDataset::open(url.replace("remote.bed", "cohort.vcf.gz")).unwrap();
            let mut source = dataset.block_source().unwrap();
            source.next_block_into(3, &mut [0.0; 3])
        };
        assert_eq!(read(&whole).unwrap(), 2);
        let last = whole.len() - crate::files::BGZF_EOF_BLOCK.len();
        for cut in [last, last + 1, last + 17] {
            let error = read(&whole[..cut]).unwrap_err().to_string();
            assert!(error.contains("cohort.vcf.gz' is truncated"), "{cut}: {error}");
        }
    }

    #[test]
    fn test_allele_aware_projection_logic() {
        use crate::map::fit::VariantBlockSource;
        use crate::map::io::{SelectionPlan, VcfLikeDataset};
        use crate::map::variant_filter::{VariantFilter, VariantKey};
        use std::sync::Arc;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("test.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1
1\t100\tvar1\tA\tG\t.\tPASS\t.\tGT\t0/0
1\t200\tvar2\tT\tC\t.\tPASS\t.\tGT\t0/0
1\t300\tvar3\tG\tC\t.\tPASS\t.\tGT\t0/1
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();

        let keys = vec![
            VariantKey::new_with_alleles("1", 100, "A", "G"), // Exact match (File 0/0 -> 0.0)
            VariantKey::new_with_alleles("1", 200, "C", "T"), // Swapped (File T/C=0/0 -> 0.0). Flip -> 2.0.
            VariantKey::new_with_alleles("1", 300, "G", "T"), // Mismatch (File G/C). Excluded.
        ];

        // Use into_iter() to create filter
        let filter = VariantFilter::from_keys(keys.into_iter());
        let plan = SelectionPlan::ByKeys(Arc::new(filter));

        let mut source = dataset.block_source_with_plan(plan).unwrap();
        let mut storage = vec![0.0; 100];

        let filled = source.next_block_into(10, &mut storage).unwrap();

        assert_eq!(
            filled, 2,
            "Should select 2 variants (Exact, Swapped) and exclude 1 (Mismatch)"
        );

        let values = &storage[..2];
        assert!(
            (values[0] - 0.0).abs() < 1e-6,
            "Expected dosage 0.0 for exact match"
        );
        assert!(
            (values[1] - 2.0).abs() < 1e-6,
            "Expected dosage 2.0 for swapped match (from 0.0)"
        );
    }

    #[test]
    fn vcf_genotype_parser_counts_only_requested_alt() {
        assert_eq!(parse_vcf_genotype("0/0", 1).unwrap(), Some(0.0));
        assert_eq!(parse_vcf_genotype("0/1", 1).unwrap(), Some(1.0));
        assert_eq!(parse_vcf_genotype("0/2", 1).unwrap(), Some(0.0));
        assert_eq!(parse_vcf_genotype("0/2", 2).unwrap(), Some(1.0));
        assert_eq!(parse_vcf_genotype("1/2", 1).unwrap(), Some(1.0));
        assert_eq!(parse_vcf_genotype("1/2", 2).unwrap(), Some(1.0));
        assert_eq!(parse_vcf_genotype("2/2", 1).unwrap(), Some(0.0));
        assert_eq!(parse_vcf_genotype("2/2", 2).unwrap(), Some(2.0));
        assert_eq!(parse_vcf_genotype("0/10", 10).unwrap(), Some(1.0));
        assert_eq!(parse_vcf_genotype("10|10", 10).unwrap(), Some(2.0));
        assert_eq!(parse_vcf_genotype("./10", 10).unwrap(), None);
    }

    /// Imputation INFO (DR2, R2, INFO, the IMP flag) is a statistic of the batch
    /// a record was imputed in, so it must not change what the reader delivers
    /// for any selection, block width or reset.
    #[test]
    fn dataset_source_dosages_do_not_depend_on_imputation_info() {
        let dir = tempdir().unwrap();
        let records = [
            ("1\t100\tvar1\tA\tG,T", "DR2=0.25,0.75", "1/2"),
            ("1\t200\tvar2\tA\tC", "IMP", "0/1"),
            ("1\t300\tvar3\tA\tG", "DR2=0", "1/1"),
        ];
        let write = |name: &str, annotated: bool| {
            let mut text = String::from(
                "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Imputation quality\">
##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1
",
            );
            for (site, info, call) in records {
                let info = if annotated { info } else { "." };
                text.push_str(&format!("{site}\t.\tPASS\t{info}\tGT\t{call}\n"));
            }
            let path = dir.path().join(name);
            fs::write(&path, text).unwrap();
            GenotypeDataset::open(&path, None).unwrap()
        };
        let annotated = write("annotated.vcf", true);
        let bare = write("bare.vcf", false);
        let plans = || {
            [
                SelectionPlan::All,
                SelectionPlan::ByIndices(vec![1, 2]),
                SelectionPlan::Ordered(OrderedSelectionPlan::new(
                    vec![0, 2],
                    vec![MatchKind::Exact, MatchKind::Swap],
                )),
                SelectionPlan::ByKeys(Arc::new(VariantFilter::from_keys([
                    VariantKey::new_with_alleles("1", 100, "T", "A"),
                    VariantKey::new("1", 300),
                ]))),
            ]
        };
        let read = |dataset: &GenotypeDataset, plan: SelectionPlan| {
            let mut source = dataset.block_source_with_plan(plan).unwrap();
            let mut passes = Vec::new();
            for block_width in [1, 3] {
                source.reset().unwrap();
                let mut dosages = vec![f64::NAN; block_width];
                let mut observed = Vec::new();
                loop {
                    let filled = source.next_block_into(block_width, &mut dosages).unwrap();
                    if filled == 0 {
                        break;
                    }
                    observed.extend_from_slice(&dosages[..filled]);
                }
                passes.push(observed);
            }
            passes
        };
        for (annotated_plan, bare_plan) in plans().into_iter().zip(plans()) {
            let from_annotated = read(&annotated, annotated_plan);
            assert_eq!(from_annotated[0], from_annotated[1]);
            assert_eq!(from_annotated, read(&bare, bare_plan));
        }
        assert_eq!(
            read(&annotated, SelectionPlan::All)[0],
            vec![1.0, 1.0, 1.0, 2.0]
        );
    }

    #[test]
    fn ordered_vcf_selection_applies_allele_swaps_across_blocks() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("swapped.vcf");
        fs::write(
            &path,
            "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\tvar1\tA\tG\t.\tPASS\t.\tGT\t0/0\t./.
1\t200\tvar2\tA\tC\t.\tPASS\t.\tGT\t0/1\t0/1
1\t300\tvar3\tC\tT\t.\tPASS\t.\tGT\t1/1\t0/1
",
        )
        .unwrap();
        let dataset = GenotypeDataset::open(&path, None).unwrap();
        let plan = SelectionPlan::Ordered(OrderedSelectionPlan::new(
            vec![0, 2],
            vec![MatchKind::Swap, MatchKind::Swap],
        ));
        let mut source = dataset.block_source_with_plan(plan).unwrap();
        for width in [1, 3] {
            source.reset().unwrap();
            let mut storage = vec![0.0; 2 * width];
            let mut observed = Vec::new();
            let mut keys = Vec::new();
            loop {
                let filled = source.next_block_into(width, &mut storage).unwrap();
                if filled == 0 {
                    break;
                }
                observed.extend_from_slice(&storage[..2 * filled]);
                keys.extend_from_slice(source.block_variant_keys().unwrap());
            }
            assert_eq!(observed.len(), 4);
            assert_eq!(observed[0], 2.0);
            assert!(observed[1].is_nan());
            assert_eq!(&observed[2..], &[0.0, 1.0]);
            assert_eq!(
                keys,
                vec![
                    VariantKey::new_with_alleles("1", 100, "G", "A"),
                    VariantKey::new_with_alleles("1", 300, "T", "C"),
                ]
            );
        }
        let malformed =
            SelectionPlan::Ordered(OrderedSelectionPlan::new(vec![0, 2], vec![MatchKind::Swap]));
        assert!(matches!(
            dataset.block_source_with_plan(malformed),
            Err(GenotypeIoError::Variant(VariantIoError::Decode(_)))
        ));
    }

    /// Writes the BCF of the VCF at `path` beside it.
    fn bcf_of(path: &Path) -> PathBuf {
        use noodles_vcf::variant::io::Write as _;

        let bcf_path = path.with_extension("bcf");
        let mut reader = VcfReader::new(BufReader::new(File::open(path).unwrap()));
        let header = reader.read_header().unwrap();
        let mut writer = noodles_bcf::io::Writer::new(File::create(&bcf_path).unwrap());
        writer.write_header(&header).unwrap();
        let mut record = RecordBuf::default();
        while reader.read_record_buf(&header, &mut record).unwrap() != 0 {
            writer.write_variant_record(&header, &record).unwrap();
        }
        writer.try_finish().unwrap();
        bcf_path
    }

    /// VCF 4.2 and older define GP as phred-scaled, where 0 is the certain genotype and the
    /// others have scores such as 40. Counted as probabilities, these would be copies. A DS
    /// beside them says the dosage, and GP is not read.
    #[test]
    fn a_gp_of_phred_scores_is_refused() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        for (name, format, people, expected) in [
            ("phred", "GT:GP", "0/1:35,0.0014,40\t0/0:0,30,60", None),
            ("rounded", "GT:GP", "0/1:0,1.001,0\t0/0:1,0,0", Some([1.001, 0.0])),
            ("dosage", "GT:DS:GP", "0/1:0.75:35,0.0014,40\t0/0:0:0,30,60", Some([0.75, 0.0])),
        ] {
            let path = dir.path().join(name).with_extension("vcf");
            fs::write(
                &path,
                format!(
                    "\
##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\tv1\tA\tG\t.\tPASS\t.\t{format}\t{people}
"
                ),
            )
            .unwrap();
            for path in [&path, &bcf_of(&path)] {
                let mut source = VcfLikeDataset::open(path).unwrap().block_source().unwrap();
                let mut storage = [0.0; 2];
                let read = source.next_block_into(1, &mut storage);
                match expected {
                    Some(expected) => {
                        assert_eq!(read.unwrap(), 1);
                        for (observed, expected) in storage.into_iter().zip(expected) {
                            assert!((observed - expected).abs() < 1e-6, "{observed} in {path:?}");
                        }
                    }
                    None => {
                        let refusal = read.unwrap_err().to_string();
                        assert!(refusal.contains("a GP value is more than 1"), "{refusal}");
                    }
                }
            }
        }
    }

    /// Zeros alone are no genotype, so the GT beside them counts, and without one the person
    /// is missing.
    #[test]
    fn a_gp_of_zeros_says_nothing() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let path = dir.path().join("zeros.vcf");
        fs::write(
            &path,
            "\
##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
1\t100\tv1\tA\tG\t.\tPASS\t.\tGT:GP\t0/1:0,0,0\t0/1:0.25,0.25,0.5\t./.:0,0,0
1\t200\tv2\tA\tG\t.\tPASS\t.\tGT:GP\t0/1:0,1,0\t0/1:-0.5,1,0.5\t./.:0,0,0
",
        )
        .unwrap();
        for path in [&path, &bcf_of(&path)] {
            let mut source = VcfLikeDataset::open(path).unwrap().block_source().unwrap();
            let mut storage = [0.0; 3];
            assert_eq!(source.next_block_into(1, &mut storage).unwrap(), 1);
            assert_eq!(storage[..2], [1.0, 1.25], "{path:?}");
            assert!(storage[2].is_nan(), "{path:?}");
            let refusal = source.next_block_into(1, &mut storage).unwrap_err().to_string();
            assert!(refusal.contains("nonnegative"), "{refusal}");
        }
    }

    #[test]
    fn swapped_vcf_selection_decodes_actual_reference_dosages() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("reference.vcf");
        fs::write(
            &path,
            "\
##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype probabilities\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\tv1\tA\tG,T\t.\tPASS\t.\tGT\t1/2\t1
1\t200\tv2\tA\tG,T\t.\tPASS\t.\tGT:DS\t1/2:0.8,1.1\t1:0.2,0.6
1\t300\tv3\tA\tG,T\t.\tPASS\t.\tGP\t0,0,0,0,1,0\t0.25,0.25,0.5
",
        )
        .unwrap();
        let bcf_path = bcf_of(&path);

        let keys: Vec<_> = [100, 200, 300]
            .into_iter()
            .map(|position| VariantKey::new_with_alleles("1", position, "G", "A"))
            .collect();
        for path in [&path, &bcf_path] {
            let dataset = GenotypeDataset::open(path, None).unwrap();
            for plan in [
                SelectionPlan::Ordered(OrderedSelectionPlan::new(
                    vec![0, 2, 4],
                    vec![MatchKind::Swap; 3],
                )),
                SelectionPlan::ByKeys(Arc::new(VariantFilter::from_keys(keys.clone()))),
            ] {
                let mut source = dataset.block_source_with_plan(plan).unwrap();
                let mut storage = vec![0.0; 6];
                assert_eq!(source.next_block_into(3, &mut storage).unwrap(), 3);
                for (observed, expected) in storage.into_iter().zip([0.0, 0.0, 0.1, 0.4, 0.0, 0.25])
                {
                    assert!(
                        (observed - expected).abs() < 1e-6,
                        "{observed} != {expected} for {}",
                        path.display()
                    );
                }
            }
        }
        assert_eq!(parse_vcf_gp("0.25,0.25,0.5", 2, 2).unwrap(), Some(0.5));
        assert!(parse_vcf_dosage_field("0.2", 0, 2, 2).is_err());
        assert!(parse_vcf_dosage_field("0.8,0.8", 0, 2, 1).is_err());
    }

    #[test]
    fn vcf_multiallelic_records_expand_into_alt_specific_columns() {
        use crate::map::fit::VariantBlockSource;
        use std::sync::Arc;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("multiallelic.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
1\t100\tvar1\tA\tG,T\t.\tPASS\t.\tGT\t0/1\t0/2\t1/2
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        assert_eq!(
            dataset.variant_keys_all().unwrap(),
            vec![
                VariantKey::new_with_alleles("1", 100, "A", "G"),
                VariantKey::new_with_alleles("1", 100, "A", "T"),
            ]
        );

        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 6];
        let filled = source.next_block_into(2, &mut storage).unwrap();
        assert_eq!(filled, 2);
        assert_eq!(&storage[..3], &[1.0, 0.0, 1.0]);
        assert_eq!(&storage[3..6], &[0.0, 1.0, 1.0]);

        let filter = VariantFilter::from_keys([VariantKey::new_with_alleles("1", 100, "A", "T")]);
        let mut selected = dataset
            .block_source_with_plan(SelectionPlan::ByKeys(Arc::new(filter)))
            .unwrap();
        let mut selected_storage = vec![0.0; 3];
        let selected_filled = selected.next_block_into(1, &mut selected_storage).unwrap();
        assert_eq!(selected_filled, 1);
        assert_eq!(&selected_storage, &[0.0, 1.0, 1.0]);
    }

    #[test]
    fn vcf_multiallelic_ds_uses_alt_specific_dosage_values() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("multiallelic_ds.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Alternate allele dosage\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
1\t100\tvar1\tA\tG,T\t.\tPASS\t.\tGT:DS\t0/0:1.5,0.1\t0/0:0.2,1.6\t0/0:0.7,0.8
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 6];
        let filled = source.next_block_into(2, &mut storage).unwrap();
        assert_eq!(filled, 2);
        assert_eq!(&storage[..3], &[1.5, 0.2, 0.7]);
        assert_eq!(&storage[3..6], &[0.1, 1.6, 0.8]);
    }

    #[test]
    fn vcf_multiallelic_gp_uses_alt_specific_expected_dosage_without_gt() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("multiallelic_gp.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype probabilities\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
1\t100\tvar1\tA\tG,T\t.\tPASS\t.\tGP\t0,1,0,0,0,0\t0,0,0,1,0,0\t0,0,0,0,1,0
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 6];
        let filled = source.next_block_into(2, &mut storage).unwrap();
        assert_eq!(filled, 2);
        assert_eq!(&storage[..3], &[1.0, 0.0, 1.0]);
        assert_eq!(&storage[3..6], &[0.0, 1.0, 1.0]);
    }

    #[test]
    fn vcf_multiallelic_ds_decodes_without_gt() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("multiallelic_ds_only.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Alternate allele dosage\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\tvar1\tA\tG,T\t.\tPASS\t.\tDS\t1.25,0.25\t0.5,1.75
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 4];
        let filled = source.next_block_into(2, &mut storage).unwrap();
        assert_eq!(filled, 2);
        assert_eq!(&storage[..2], &[1.25, 0.5]);
        assert_eq!(&storage[2..4], &[0.25, 1.75]);
    }

    /// A haploid call or dosage counts twice, as in a `.bed`, so that a man's X reads
    /// alike in both and a heterozygous 1.0 can only come from two alleles.
    #[test]
    fn haploid_calls_decode_as_homozygous() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("haploid.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"Alternate allele dosage\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3\tS4\tS5
X\t3000000\tgt\tA\tG\t.\tPASS\t.\tGT\t1\t0\t0/1\t1/1\t.
X\t3000100\tds\tA\tG\t.\tPASS\t.\tGT:DS\t1:1\t0:0.25\t0/1:1\t1|1:2\t.:.
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 10];
        assert_eq!(source.next_block_into(2, &mut storage).unwrap(), 2);
        let expected = [
            [2.0, 0.0, 1.0, 2.0, f64::NAN],
            [2.0, 0.5, 1.0, 2.0, f64::NAN],
        ];
        for (index, (&actual, &expected)) in storage.iter().zip(expected.as_flattened()).enumerate()
        {
            assert!(
                actual == expected || (actual.is_nan() && expected.is_nan()),
                "value {index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn vcf_swapped_key_selection_tracks_requested_key_as_matched() {
        use crate::map::variant_filter::MatchKind;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("swapped.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1
1\t100\tvar1\tA\tG\t.\tPASS\t.\tGT\t0/1
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let requested_swap = VariantKey::new_with_alleles("1", 100, "G", "A");
        let requested_missing = VariantKey::new_with_alleles("1", 100, "C", "T");
        let filter = VariantFilter::from_keys([requested_swap.clone(), requested_missing.clone()]);
        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let selection = dataset.select_variants(&filter).unwrap();

        assert_eq!(selection.indices, vec![0]);
        assert_eq!(selection.keys, vec![requested_swap.clone()]);
        assert_eq!(selection.match_kinds, vec![MatchKind::Swap]);
        assert_eq!(selection.missing, vec![requested_missing]);
    }

    #[test]
    fn vcf_block_source_rejects_unsorted_positions_within_chromosome() {
        use crate::map::fit::VariantBlockSource;

        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("unsorted.vcf");
        let vcf_content = "\
##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1
1\t200\tvar1\tA\tG\t.\tPASS\t.\tGT\t0/0
1\t100\tvar2\tC\tT\t.\tPASS\t.\tGT\t0/1
";
        {
            let mut file = File::create(&vcf_path).unwrap();
            file.write_all(vcf_content.as_bytes()).unwrap();
        }

        let dataset = VcfLikeDataset::open(&vcf_path).unwrap();
        let mut source = dataset.block_source().unwrap();
        let mut storage = vec![0.0; 8];
        let err = source.next_block_into(8, &mut storage).unwrap_err();

        match err {
            VariantIoError::Unsorted {
                chromosome,
                previous_position,
                position,
                ..
            } => {
                assert_eq!(chromosome, "1");
                assert_eq!(previous_position, 200);
                assert_eq!(position, 100);
            }
            other => panic!("expected unsorted-position error, got {other:?}"),
        }
    }

    /// Member paths are built by appending, so a per-chromosome name such as
    /// `acaf_threshold.chr22` keeps its last dot segment.
    #[test]
    fn fileset_members_keep_dotted_prefixes() {
        let d = Path::new("/data");
        assert_eq!(
            normalize_path(&d.join("acaf_threshold.chr22"), "bed"),
            d.join("acaf_threshold.chr22.bed")
        );
        assert_eq!(normalize_path(&d.join("mini"), "bed"), d.join("mini.bed"));
        assert_eq!(
            normalize_path(&d.join("mini.bed"), "bed"),
            d.join("mini.bed")
        );
        assert_eq!(
            normalize_path(&d.join("mini.bim"), "bed"),
            d.join("mini.bed")
        );
        assert_eq!(
            normalize_path(&d.join("mini.FAM"), "bed"),
            d.join("mini.bed")
        );

        let members = |stem: &str| {
            (
                d.join(format!("{stem}.pgen")),
                d.join(format!("{stem}.pvar")),
                d.join(format!("{stem}.psam")),
            )
        };
        assert_eq!(
            normalize_pgen_paths(&d.join("acaf_threshold.chr22.pgen")),
            members("acaf_threshold.chr22")
        );
        assert_eq!(
            normalize_pgen_paths(&d.join("acaf_threshold.chr22.psam")),
            members("acaf_threshold.chr22")
        );
        assert_eq!(
            normalize_pgen_paths(&d.join("cohort.pvar")),
            members("cohort")
        );
    }

    /// A bare prefix names the fileset whose member exists: `.bed` first, then
    /// `.pgen`. Existing paths, remote paths and prefixes with no member are left
    /// as they are.
    #[test]
    fn bare_prefixes_resolve_to_the_member_that_exists() {
        let dir = tempdir().unwrap();
        let touch = |name: &str| {
            let path = dir.path().join(name);
            fs::write(&path, b"").unwrap();
            path
        };
        let bed = touch("cohort.chr22.bed");
        let pgen = touch("panel.chr1.pgen");
        touch("both.bed");
        touch("both.pgen");

        assert_eq!(
            resolve_fileset_prefix(&dir.path().join("cohort.chr22")),
            Some(bed.clone())
        );
        assert_eq!(
            resolve_fileset_prefix(&dir.path().join("panel.chr1")),
            Some(pgen)
        );
        assert_eq!(
            resolve_fileset_prefix(&dir.path().join("both")),
            Some(dir.path().join("both.bed"))
        );
        assert_eq!(resolve_fileset_prefix(&bed), None);
        assert_eq!(resolve_fileset_prefix(dir.path()), None);
        assert_eq!(resolve_fileset_prefix(&dir.path().join("missing")), None);
        assert_eq!(
            resolve_fileset_prefix(Path::new("gs://bucket/cohort.chr22")),
            None
        );
    }

    #[test]
    fn count_bim_records_rejects_unsorted_positions_within_chromosome() {
        let dir = tempdir().unwrap();
        let bim_path = dir.path().join("unsorted.bim");
        let bim_content = "\
1\tvar1\t0\t200\tG\tA
1\tvar2\t0\t100\tT\tC
";
        {
            let mut file = File::create(&bim_path).unwrap();
            file.write_all(bim_content.as_bytes()).unwrap();
        }

        let err = count_bim_records(&bim_path).unwrap_err();
        match err {
            PlinkIoError::MalformedRecord { line, message, .. } => {
                assert_eq!(line, 2);
                assert!(message.contains("not position-sorted"));
                assert!(message.contains("position 100"));
                assert!(message.contains("position 200"));
            }
            other => panic!("expected malformed-record error, got {other:?}"),
        }
    }

    #[test]
    fn first_six_fields_split_like_split_whitespace() {
        let lines: [&[u8]; 14] = [
            b"1\trs1\t0\t100\tA\tG",
            b"chrX  rs2 0.5\t200 AT  G   extra field",
            b"  23\trs3\t0\t300\tA\tG  ",
            b"Y\x0brs4\x0c0\r400\tA\tG",
            b"1\trs5\t0\t500\tA",
            b"",
            b"\x0b",
            b"1\trs9\t0\t900\tA\tG\r",
            b"\x1c1\trs10\t0\t1000\tA\tG",
            b"1 rs12 0 1200 A G\n",
            "1\tid\u{e9}\t0\t600\tA\tG".as_bytes(),
            "1\u{a0}rs7\t0\t700\tA\tG\tX".as_bytes(),
            "1\u{2003}rs8\u{2003}0\u{2003}800\u{2003}A\u{2003}G".as_bytes(),
            "1\u{85}rs11\t0\t1100\tA\tG".as_bytes(),
        ];
        for line in lines {
            let text = str::from_utf8(line).expect("fixture is UTF-8");
            let words: Vec<&str> = text.split_whitespace().take(6).collect();
            let expected = <[&str; 6]>::try_from(words).ok();
            assert_eq!(
                first_six_fields(line).expect("valid UTF-8"),
                expected,
                "{text:?}"
            );
        }
        assert!(first_six_fields(b"1\trs\xff\t0\t1\tA\tG").is_err());
    }

    #[test]
    fn projection_matrix_sink_supports_mutable_mmap_output() {
        let dir = tempdir().unwrap();
        let samples = vec![
            SampleRecord {
                family_id: "F1".to_string(),
                individual_id: "SAMPLE_A".to_string(),
                paternal_id: "0".to_string(),
                maternal_id: "0".to_string(),
                sex: "0".to_string(),
                phenotype: "-9".to_string(),
            },
            SampleRecord {
                family_id: "F2".to_string(),
                individual_id: "SAMPLE_B".to_string(),
                paternal_id: "0".to_string(),
                maternal_id: "0".to_string(),
                sex: "0".to_string(),
                phenotype: "-9".to_string(),
            },
        ];
        let dataset = GenotypeDataset::Variants(VcfLikeDataset {
            input_path: dir.path().join("input.vcf"),
            parts: Vec::new(),
            sample_names: Arc::new(Vec::new()),
            samples,
            variant_count: Arc::new(VariantCountTracker::new(Some(0))),
            output_hint: OutputHint::LocalDirectory(dir.path().to_path_buf()),
        });

        let mut sink =
            create_projection_matrix_sink(&dataset, "projection_scores.bin", 2, 3, "scores")
                .expect("create sink");
        {
            let mut matrix = sink.as_mat_mut().expect("matrix view");
            matrix[(0, 0)] = 1.25;
            matrix[(1, 0)] = 2.5;
            matrix[(0, 2)] = -3.0;
        }
        let metadata = sink.finalize().expect("finalize sink");
        let scores = dataset.output_path("projection_scores.bin");

        assert!(scores.exists(), "scores file should be written");
        assert!(metadata.exists(), "metadata file should be written");

        let bytes = fs::read(scores).expect("read scores");
        let payload_end = PROJECTION_MATRIX_HEADER_LEN + (2 * 3 * std::mem::size_of::<f64>());
        let payload = &bytes[PROJECTION_MATRIX_HEADER_LEN..payload_end];
        let values: Vec<f64> = payload
            .chunks_exact(std::mem::size_of::<f64>())
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values, vec![1.25, 2.5, 0.0, 0.0, -3.0, 0.0]);

        // The header self-describes the element type at byte offset 28 so a reader can
        // decode the matrix correctly without consulting the JSON sidecar at all.
        let element_kind =
            u32::from_le_bytes(bytes[28..32].try_into().expect("element_kind bytes"));
        assert_eq!(element_kind, PROJECTION_ELEMENT_KIND_F64_LE);

        let row_id_section = &bytes[payload_end..];
        assert_eq!(&row_id_section[..8], PROJECTION_ROW_IDS_MAGIC);
        let count = u64::from_le_bytes(
            row_id_section[16..24]
                .try_into()
                .expect("row-id count bytes"),
        );
        let string_bytes = u64::from_le_bytes(
            row_id_section[24..32]
                .try_into()
                .expect("row-id string-bytes"),
        );
        assert_eq!(count, 2);
        assert_eq!(string_bytes, ("SAMPLE_A".len() + "SAMPLE_B".len()) as u64);
        let offsets_start = PROJECTION_ROW_IDS_HEADER_LEN;
        let offsets_end = offsets_start + 3 * std::mem::size_of::<u64>();
        let offsets: Vec<u64> = row_id_section[offsets_start..offsets_end]
            .chunks_exact(std::mem::size_of::<u64>())
            .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("row-id offset")))
            .collect();
        assert_eq!(offsets, vec![0, 8, 16]);
        let strings = &row_id_section[offsets_end..];
        assert_eq!(strings, b"SAMPLE_ASAMPLE_B");

        let metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(metadata).expect("read metadata")).unwrap();
        assert_eq!(metadata["version"], PROJECTION_MATRIX_VERSION);
        assert_eq!(metadata["kind"], "scores");
        assert_eq!(metadata["rows"], 2);
        assert_eq!(metadata["cols"], 3);
        assert_eq!(metadata["dtype"], "f64_le");
        assert_eq!(metadata["element_kind"], PROJECTION_ELEMENT_KIND_F64_LE);
        assert_eq!(
            metadata["binary_schema"]["matrix_header"]["fields"][4]["name"],
            "element_kind"
        );
        assert_eq!(metadata["endianness"], "little");
        assert_eq!(metadata["row_ids_embedded"], true);
        assert_eq!(metadata["row_id_field"], "IID");
        assert_eq!(metadata["binary_schema"]["file_extension"], "bin");
        assert_eq!(
            metadata["binary_schema"]["matrix_header"]["byte_length"],
            PROJECTION_MATRIX_HEADER_LEN as u64
        );
        assert_eq!(
            metadata["binary_schema"]["matrix_header"]["fields"][0]["value"],
            "GNPRJ001"
        );
        assert_eq!(
            metadata["binary_schema"]["matrix_data"]["byte_offset"],
            PROJECTION_MATRIX_HEADER_LEN as u64
        );
        assert_eq!(
            metadata["binary_schema"]["matrix_data"]["fields"][0]["encoding"],
            "f64_le[column_major]"
        );
        assert_eq!(
            metadata["binary_schema"]["row_ids"]["magic_ascii"],
            "GNPSID01"
        );
        assert_eq!(
            metadata["binary_schema"]["row_ids"]["header"]["fields"][0]["value"],
            "GNPSID01"
        );
        assert_eq!(metadata["binary_schema"]["row_ids"]["count"], 2);
        assert_eq!(metadata["binary_schema"]["row_ids"]["offsets_count"], 3);
        assert_eq!(
            metadata["binary_schema"]["row_ids"]["string_bytes"],
            ("SAMPLE_A".len() + "SAMPLE_B".len()) as u64
        );
    }

    #[test]
    fn derive_output_stem_name_preserves_intermediate_suffixes() {
        let stem = derive_output_stem_name(Path::new(
            "hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5.bcf",
        ));
        assert_eq!(
            stem,
            OsString::from("hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5")
        );
    }

    #[test]
    fn derive_output_stem_name_strips_compound_variant_suffixes() {
        let stem = derive_output_stem_name(Path::new("cohort.vcf.gz"));
        assert_eq!(stem, OsString::from("cohort"));
    }

    #[test]
    fn output_path_from_local_input_appends_output_suffix_after_dataset_stem() {
        let path = output_path_from_local_input(
            Path::new("/tmp/cohort.shapeit5.bcf"),
            "projection_scores.metadata.json",
        );
        assert_eq!(
            path,
            PathBuf::from("/tmp/cohort.shapeit5.projection_scores.metadata.json")
        );
    }

    #[test]
    fn save_projection_output_manifest_writes_json_paths() {
        let dir = tempdir().unwrap();
        let manifest_path = dir.path().join("projection_outputs.json");
        let outputs = ProjectionOutputPaths {
            scores: PathBuf::from("cohort.shapeit5.projection_scores.bin"),
            scores_metadata: PathBuf::from("cohort.shapeit5.projection_scores.metadata.json"),
            alignment: None,
            alignment_metadata: None,
        };

        save_projection_output_manifest(&manifest_path, &outputs).expect("write manifest");

        let stored: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).expect("read manifest")).unwrap();
        assert_eq!(
            stored["scores"],
            serde_json::Value::String("cohort.shapeit5.projection_scores.bin".to_string())
        );
        assert_eq!(
            stored["scores_metadata"],
            serde_json::Value::String(
                "cohort.shapeit5.projection_scores.metadata.json".to_string()
            )
        );
    }

    #[test]
    fn projection_cache_is_refused_when_the_model_file_was_replaced() {
        use crate::map::fit::{DenseBlockSource, HwePcaModel};
        use std::io::BufWriter;

        // `.project.bin` is derived from the `.json` beside it, and every path that
        // rewrites that JSON in place -- a built-in model refreshed because its pinned
        // release moved, a retrain overwriting `hwe.json` -- used to leave the old cache
        // sitting there. Magic, version and structure all still checked out, so the
        // superseded fit was preferred over the model that had just been written.
        let dir = tempdir().unwrap();
        let model_path = dir.path().join("hwe.json");

        let write_model = |model: &HwePcaModel| {
            let mut writer = BufWriter::new(File::create(&model_path).expect("create model path"));
            serde_json::to_writer(&mut writer, model).expect("write json");
            writer.flush().expect("flush json");
        };

        let first_data = vec![
            0.0, 1.0, 2.0, //
            1.0, 2.0, 0.0, //
            2.0, 1.0, 0.0, //
            1.0, 0.0, 2.0,
        ];
        let mut first_source = DenseBlockSource::new(&first_data, 3, 4).expect("dense source");
        let first = HwePcaModel::fit_k(&mut first_source, 2).expect("fit first model");
        write_model(&first);

        load_projection_model_from_path(&model_path).expect("warm cache");
        let cache_path = projection_cache_path(&model_path);
        assert!(cache_path.exists(), "first load must warm the cache");

        // A genuinely different model lands at the same path.
        let second_data = vec![
            2.0, 0.0, 1.0, 1.0, //
            0.0, 2.0, 1.0, 2.0, //
            1.0, 1.0, 2.0, 0.0, //
            2.0, 1.0, 0.0, 1.0, //
            0.0, 2.0, 2.0, 1.0,
        ];
        let mut second_source = DenseBlockSource::new(&second_data, 4, 5).expect("dense source");
        let second = HwePcaModel::fit_k(&mut second_source, 2).expect("fit second model");
        write_model(&second);

        let loaded = load_projection_model_from_path(&model_path).expect("reload model");
        assert_eq!(
            loaded.n_variants(),
            second.n_variants(),
            "a cache built from the previous model must not be served for this one"
        );
        assert_eq!(
            loaded.projection_packed_score_vectors(),
            second.projection_packed_score_vectors()
        );
    }

    #[test]
    fn projection_cache_rejects_impossible_lengths_before_allocation() {
        let dir = tempdir().unwrap();
        let model_path = dir.path().join("hwe.json");
        fs::write(&model_path, b"{}").unwrap();
        let cache_path = projection_cache_path(&model_path);
        let mut header = Vec::new();
        header.extend_from_slice(PROJECTION_CACHE_MAGIC);
        header.extend_from_slice(&PROJECTION_CACHE_VERSION.to_le_bytes());
        let (source_len, source_mtime) = projection_source_identity(&model_path).unwrap();
        for field in [
            source_len,
            source_mtime,
            3,
            1_000_000_000,
            2,
            0,
            0,
            0,
            0,
            PROJECTION_CACHE_NO_BP_WINDOW,
        ] {
            write_u64(&mut header, field).unwrap();
        }
        header.extend_from_slice(&0.0f64.to_le_bytes());
        fs::write(&cache_path, header).unwrap();
        assert!(matches!(
            read_projection_cache(&cache_path, &model_path),
            Err(DatasetOutputError::InvalidState(message)) if message.contains("file length")
        ));
        let mut truncated = b"x".as_slice();
        assert!(matches!(
            read_string_with_len(&mut truncated, usize::MAX),
            Err(DatasetOutputError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof
        ));
    }

    #[test]
    fn projection_cache_round_trip_preserves_precomputed_projection_artifacts() {
        use crate::map::fit::{DenseBlockSource, HwePcaModel};
        use std::io::BufWriter;

        let dir = tempdir().unwrap();
        let model_path = dir.path().join("hwe.json");
        let data = vec![
            0.0, 1.0, 2.0, //
            1.0, 2.0, 0.0, //
            2.0, 1.0, 0.0, //
            1.0, 0.0, 2.0,
        ];
        let mut source = DenseBlockSource::new(&data, 3, 4).expect("dense source");
        let model = HwePcaModel::fit_k(&mut source, 2).expect("fit model");

        let mut writer = BufWriter::new(File::create(&model_path).expect("create model path"));
        serde_json::to_writer(&mut writer, &model).expect("write json");
        writer.flush().expect("flush json");

        // First load has no cache yet: reads JSON and warms `.project.bin`.
        let warmed = load_projection_model_from_path(&model_path).expect("warm cache");
        assert!(projection_cache_path(&model_path).exists());
        assert_eq!(
            warmed.projection_packed_score_vectors(),
            model.projection_packed_score_vectors()
        );

        // Second load is served from the binary cache and must preserve the
        // precomputed projection artifacts byte-for-byte.
        let reloaded = load_projection_model_from_path(&model_path).expect("reload model");
        assert_eq!(
            reloaded.projection_packed_score_vectors(),
            model.projection_packed_score_vectors()
        );
        assert_eq!(
            reloaded.projection_global_info_packed(),
            model.projection_global_info_packed()
        );
    }

    /// A VCF long enough to span several key-scan batches, with multiallelic
    /// records, a chromosome change, and optionally a record noodles cannot
    /// parse or a record out of position order.
    fn key_scan_vcf(records: usize, unparsable: Option<usize>, unsorted: Option<usize>) -> String {
        let mut vcf = String::from(
            "##fileformat=VCFv4.2\n##contig=<ID=1>\n##contig=<ID=2>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for sample in 0..12 {
            vcf.push_str(&format!("\tS{sample}"));
        }
        vcf.push('\n');
        for record in 1..=records {
            let chromosome = if record <= records / 2 { "1" } else { "2" };
            let position = if unsorted == Some(record) {
                "5".to_string()
            } else if unparsable == Some(record) {
                "1x0".to_string()
            } else {
                (1000 + record * 10).to_string()
            };
            let alt = if record % 5 == 0 { "G,T" } else { "G" };
            vcf.push_str(&format!(
                "{chromosome}\t{position}\t.\tA\t{alt}\t.\tPASS\t.\tGT:DP"
            ));
            for sample in 0..12 {
                vcf.push_str(&format!(
                    "\t{}:{}",
                    ["0/0", "0/1", "1/1"][(record + sample) % 3],
                    record + sample
                ));
            }
            vcf.push('\n');
        }
        vcf
    }

    fn sequential_record_buf_keys(path: &Path) -> io::Result<Vec<VariantKey>> {
        let mut reader = VcfReader::new(BufReader::new(File::open(path)?));
        let header = reader.read_header()?;
        let mut record = RecordBuf::default();
        let mut keys = Vec::new();
        while reader.read_record_buf(&header, &mut record)? != 0 {
            let position = record.variant_start().expect("position").get() as u64;
            for alt in record.alternate_bases().iter() {
                keys.push(VariantKey::new_with_alleles(
                    record.reference_sequence_name(),
                    position,
                    record.reference_bases(),
                    alt?,
                ));
            }
        }
        Ok(keys)
    }

    #[test]
    fn parallel_key_scan_matches_a_sequential_record_buf_scan() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("scan.vcf");
        fs::write(&path, key_scan_vcf(3000, None, None)).unwrap();
        let expected = sequential_record_buf_keys(&path).expect("sequential scan");
        let dataset = VcfLikeDataset::open(&path).unwrap();
        assert_eq!(dataset.variant_keys_all().unwrap(), expected);

        let requested: Vec<VariantKey> = expected.iter().step_by(7).cloned().collect();
        let selection = dataset
            .select_variants(&VariantFilter::from_keys(requested.iter().cloned()))
            .unwrap();
        let expected_indices: Vec<usize> = (0..expected.len()).step_by(7).collect();
        assert_eq!(selection.indices, expected_indices);
        assert_eq!(selection.keys, requested);
        assert!(selection.missing.is_empty());
    }

    #[test]
    fn parallel_key_scan_reports_the_error_a_sequential_scan_reports() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("scan.vcf");

        // The unparsable position comes before the out-of-order record, so
        // the parse error is the one a sequential scan raises.
        fs::write(&path, key_scan_vcf(3000, Some(2100), Some(2500))).unwrap();
        assert!(sequential_record_buf_keys(&path).is_err());
        let dataset = VcfLikeDataset::open(&path).unwrap();
        assert!(matches!(
            dataset.variant_keys_all(),
            Err(VariantIoError::Io(_))
        ));
        assert!(matches!(
            dataset.select_variants(&VariantFilter::from_keys(std::iter::empty())),
            Err(VariantIoError::Io(_))
        ));

        fs::write(&path, key_scan_vcf(3000, None, Some(2500))).unwrap();
        let dataset = VcfLikeDataset::open(&path).unwrap();
        assert!(matches!(
            dataset.variant_keys_all(),
            Err(VariantIoError::Unsorted { record: 2500, .. })
        ));
    }

    /// A key scan leaves samples unparsed: a malformed value in a FORMAT field
    /// that nothing decodes does not stop it.
    #[test]
    fn key_scan_leaves_sample_values_unparsed() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("scan.vcf");
        let text = key_scan_vcf(300, None, None);
        fs::write(&path, &text).unwrap();
        let expected = VcfLikeDataset::open(&path)
            .unwrap()
            .variant_keys_all()
            .unwrap();

        let malformed = text.replacen("\t0/1:100\t", "\t0/1:abc\t", 1);
        assert_ne!(malformed, text);
        fs::write(&path, &malformed).unwrap();
        assert!(sequential_record_buf_keys(&path).is_err());
        assert_eq!(
            VcfLikeDataset::open(&path)
                .unwrap()
                .variant_keys_all()
                .unwrap(),
            expected
        );
    }

    /// One locus can hold an allele pair in both orientations, an insertion and
    /// a deletion at one position, and a model can hold a site's ALTs in another
    /// order than the file. A model fit on a .bim keys ALT/REF, so each record of
    /// the pair matches one model variant exactly and the other swapped: the
    /// selection must still take them in the file's order, and the VCF stream
    /// must serve the ALTs in the model's order.
    #[test]
    fn vcf_model_key_selection_keeps_mirrored_alleles_in_order() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("mirrored.vcf");
        fs::write(
            &path,
            "\
##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\tins\tT\tTA\t.\tPASS\t.\tGT\t0/0\t0/1
1\t100\tdel\tTA\tT\t.\tPASS\t.\tGT\t1/1\t0/0
1\t200\tmulti\tA\tG,C\t.\tPASS\t.\tGT\t1/2\t1/1
1\t300\tsnp\tC\tT\t.\tPASS\t.\tGT\t0/1\t1/1
",
        )
        .unwrap();
        let model_keys = vec![
            VariantKey::new_with_alleles("1", 100, "TA", "T"),
            VariantKey::new_with_alleles("1", 100, "T", "TA"),
            VariantKey::new_with_alleles("1", 200, "A", "C"),
            VariantKey::new_with_alleles("1", 200, "A", "G"),
            VariantKey::new_with_alleles("1", 300, "T", "C"),
        ];
        let dataset = GenotypeDataset::open(&path, None).unwrap();
        let selection = dataset.select_variants_by_keys(&model_keys).unwrap();
        assert_eq!(selection.indices, vec![0, 1, 3, 2, 4]);
        assert_eq!(
            selection.match_kinds,
            vec![
                MatchKind::Swap,
                MatchKind::Swap,
                MatchKind::Exact,
                MatchKind::Exact,
                MatchKind::Swap,
            ]
        );
        assert!(selection.missing.is_empty());

        // Each model variant's second-allele dosage, S1 then S2.
        let expected = [2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0];
        let plan = SelectionPlan::Ordered(OrderedSelectionPlan::new(
            selection.indices,
            selection.match_kinds,
        ));
        let mut source = dataset.block_source_with_plan(plan).unwrap();
        for width in [1, 2, 5] {
            source.reset().unwrap();
            let mut storage = vec![f64::NAN; 2 * width];
            let mut observed = Vec::new();
            let mut keys = Vec::new();
            loop {
                let filled = source.next_block_into(width, &mut storage).unwrap();
                if filled == 0 {
                    break;
                }
                observed.extend_from_slice(&storage[..2 * filled]);
                keys.extend_from_slice(source.block_variant_keys().unwrap());
            }
            assert_eq!(observed, expected, "block width {width}");
            assert_eq!(keys, model_keys, "block width {width}");
        }

        // One variant may stand at several places of a selection.
        let repeated = SelectionPlan::Ordered(OrderedSelectionPlan::new(
            vec![2, 0, 2],
            vec![MatchKind::Exact; 3],
        ));
        let mut source = dataset.block_source_with_plan(repeated).unwrap();
        let mut storage = vec![f64::NAN; 6];
        assert_eq!(source.next_block_into(3, &mut storage).unwrap(), 3);
        assert_eq!(storage, [1.0, 2.0, 0.0, 1.0, 1.0, 2.0]);
    }

    /// A row that names one allele stands for every SNP of the model at its position
    /// with that allele, whichever place either has it in. A row that names both goes
    /// first, wherever it stands in the file, an indel stays absent, and the rows of one
    /// allele say nothing about the dataset's allele order.
    #[test]
    fn a_row_that_names_one_allele_is_each_snp_that_has_it() {
        use super::ModelKeySelector;

        let key = |position, a, b| VariantKey::new_with_alleles("1", position, a, b);
        let requested = [
            key(100, "A", "G"),
            key(200, "A", "G"),
            key(300, "A", "G"),
            key(400, "A", "G"),
            key(500, "A", "G"),
            key(600, "T", "TA"),
            key(700, "A", "C"),
            key(700, "A", "G"),
            VariantKey::new("1", 900),
        ];
        let mut selector = ModelKeySelector::new(&requested);
        for row in [
            key(100, "A", "0"),
            key(200, "G", "0"),
            key(300, ".", "G"),
            key(400, "C", "0"),
            key(500, "A", "0"),
            key(500, "G", "A"),
            key(600, "T", "0"),
            key(700, "0", "A"),
            key(900, "C", "0"),
            key(900, "C", "T"),
        ] {
            selector.observe(row);
        }
        assert_eq!((selector.exact_matches, selector.swap_matches), (0, 1));
        let found = selector.finish();
        assert_eq!(found.indices, [0, 1, 2, 5, 7, 7, 9]);
        assert_eq!(
            found.match_kinds,
            [
                MatchKind::Exact,
                MatchKind::Swap,
                MatchKind::Exact,
                MatchKind::Swap,
                MatchKind::Swap,
                MatchKind::Swap,
                MatchKind::Wildcard,
            ]
        );
        assert_eq!(found.missing, [requested[3].clone(), requested[5].clone()]);
    }

    /// A model's variants are found in records without an ALT too, and decoded from
    /// their calls, whatever else the records hold. A call that the file has no data for
    /// is missing. A fit reads the ALTs alone.
    #[test]
    fn records_without_an_alt_are_calls_of_a_models_variants() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("reference.vcf");
        fs::write(
            &path,
            "\
##fileformat=VCFv4.2
##contig=<ID=1>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype probabilities\">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Reads\">
##FORMAT=<ID=RGQ,Number=1,Type=Integer,Description=\"Reference genotype quality\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
1\t100\t.\tA\t.\t.\tPASS\t.\tGT\t0/0\t./.
1\t200\t.\tC\t.\t.\tPASS\t.\tGT:GP\t0/0:1\t0/0:1
1\t250\t.\tT\t.\t.\tPASS\t.\tGT:DP:RGQ\t0/0:9:0\t0/0:9:30
1\t260\t.\tT\t.\t.\tPASS\t.\tGT:DP\t0/0:.\t0/0:0
1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0/1\t1/1
",
        )
        .unwrap();
        let bcf_path = bcf_of(&path);

        let key = |position, a, b| VariantKey::new_with_alleles("1", position, a, b);
        let model_keys = [
            key(100, "A", "G"),
            key(200, "T", "C"),
            key(200, "C", "A"),
            key(250, "T", "C"),
            key(260, "C", "T"),
            key(300, "G", "A"),
        ];
        for path in [&path, &bcf_path] {
            let dataset = GenotypeDataset::open(path, None).unwrap();
            assert_eq!(
                dataset.variant_keys_for_plan(&SelectionPlan::All).unwrap(),
                [key(300, "G", "A")]
            );
            let selection = dataset.select_variants_by_keys(&model_keys).unwrap();
            assert_eq!(selection.indices, [0, 1, 1, 2, 3, 4]);
            assert!(selection.missing.is_empty());
            let plan = SelectionPlan::Ordered(OrderedSelectionPlan::of_model_variants(selection));
            let mut source = dataset.block_source_with_plan(plan).unwrap();
            for width in [1, 6] {
                source.reset().unwrap();
                let mut storage = vec![f64::NAN; 2 * width];
                let mut observed = Vec::new();
                loop {
                    let filled = source.next_block_into(width, &mut storage).unwrap();
                    if filled == 0 {
                        break;
                    }
                    observed.extend(storage[..2 * filled].iter().map(|dosage| {
                        (!dosage.is_nan()).then_some(*dosage)
                    }));
                }
                let expected = [
                    [Some(0.0), None],
                    [Some(2.0), Some(2.0)],
                    [Some(0.0), Some(0.0)],
                    [None, Some(0.0)],
                    [Some(2.0), None],
                    [Some(1.0), Some(2.0)],
                ];
                assert_eq!(observed, expected.as_flattened(), "{}", path.display());
            }
        }
    }

    /// The PLINK readers key A1/A2, so a model fit on a VCF (REF/ALT) meets the
    /// same mirrored pair from the other side.
    #[test]
    fn plink_model_key_selection_keeps_mirrored_alleles_in_order() {
        let dir = tempdir().unwrap();
        let bed_path = dir.path().join("mirrored.bed");
        fs::write(
            bed_path.with_extension("bim"),
            "1\tins\t0\t100\tTA\tT\n1\tdel\t0\t100\tT\tTA\n1\tsnp\t0\t300\tT\tC\n",
        )
        .unwrap();
        fs::write(bed_path.with_extension("fam"), "f1\ts1\t0\t0\t0\t-9\n").unwrap();
        fs::write(&bed_path, [0x6c_u8, 0x1b, 0x01, 0, 0, 0]).unwrap();
        let model_keys = vec![
            VariantKey::new_with_alleles("1", 100, "T", "TA"),
            VariantKey::new_with_alleles("1", 100, "TA", "T"),
            VariantKey::new_with_alleles("1", 300, "C", "T"),
        ];
        let dataset = GenotypeDataset::open(&bed_path, None).unwrap();
        let selection = dataset.select_variants_by_keys(&model_keys).unwrap();
        assert_eq!(selection.indices, vec![0, 1, 2]);
        assert_eq!(selection.match_kinds, vec![MatchKind::Swap; 3]);
        assert!(selection.missing.is_empty());
    }

    /// Where a model holds one allele pair in both orientations, the dataset's
    /// allele-order convention, not the model's variant order, decides which
    /// record is which variant. A dataset ordering alleles like the model (a
    /// model fit on the same format) keeps its exact matches; a dataset with the
    /// reverse order (a plink2 .bim against a model fit on a VCF) takes the
    /// swapped variant, whichever orientation the model lists first.
    #[test]
    fn model_key_selection_follows_the_dataset_allele_order_at_mirrored_loci() {
        fn plink_dataset(dir: &Path, name: &str, rows: &[(u64, &str, &str)]) -> GenotypeDataset {
            let bed_path = dir.join(format!("{name}.bed"));
            let bim: String = rows
                .iter()
                .enumerate()
                .map(|(i, (pos, a1, a2))| format!("1\tv{i}\t0\t{pos}\t{a1}\t{a2}\n"))
                .collect();
            fs::write(bed_path.with_extension("bim"), bim).unwrap();
            fs::write(bed_path.with_extension("fam"), "f1\ts1\t0\t0\t0\t-9\n").unwrap();
            let mut bed = vec![0x6c_u8, 0x1b, 0x01];
            bed.resize(3 + rows.len(), 0);
            fs::write(&bed_path, bed).unwrap();
            GenotypeDataset::open(&bed_path, None).unwrap()
        }
        let key = |pos: u64, a: &str, b: &str| VariantKey::new_with_alleles("1", pos, a, b);
        let dir = tempdir().unwrap();

        let same = plink_dataset(
            dir.path(),
            "same",
            &[
                (50, "A", "G"),
                (100, "A", "G"),
                (200, "C", "T"),
                (300, "G", "T"),
            ],
        );
        let model = [
            key(50, "A", "G"),
            key(100, "G", "A"),
            key(100, "A", "G"),
            key(200, "C", "T"),
            key(300, "G", "T"),
        ];
        let selection = same.select_variants_by_keys(&model).unwrap();
        assert_eq!(selection.indices, vec![0, 1, 2, 3]);
        assert_eq!(selection.match_kinds, vec![MatchKind::Exact; 4]);
        assert_eq!(selection.missing, vec![key(100, "G", "A")]);

        // T>TA written ALT/REF, against a model keyed REF/ALT.
        let reversed = plink_dataset(
            dir.path(),
            "reversed",
            &[(50, "G", "A"), (100, "TA", "T"), (200, "T", "C")],
        );
        for model in [
            [
                key(50, "A", "G"),
                key(100, "T", "TA"),
                key(100, "TA", "T"),
                key(200, "C", "T"),
            ],
            [
                key(50, "A", "G"),
                key(100, "TA", "T"),
                key(100, "T", "TA"),
                key(200, "C", "T"),
            ],
        ] {
            let selection = reversed.select_variants_by_keys(&model).unwrap();
            assert_eq!(selection.indices, vec![0, 1, 2]);
            assert_eq!(selection.match_kinds, vec![MatchKind::Swap; 3]);
            assert_eq!(selection.keys[1], key(100, "T", "TA"));
            assert_eq!(selection.missing, vec![key(100, "TA", "T")]);
        }
    }
}
