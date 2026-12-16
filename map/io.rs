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
    GenomeBuild, VirtualPlink19, open_virtual_plink19_from_paths,
};
use crate::map::fit::{HwePcaModel, VariantBlockSource, for_each_packed_masked_code};
use crate::map::matching::build_of_contigs;
use crate::map::projection_model::{ProjectionModel, SourceIdentity, projection_file_path};
use crate::map::vcf::{VcfLikeDataset, VcfLikeVariantBlockSource};
use crate::map::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use crate::pipeline_error::PipelineError;
use crate::score::site::DATA_FIELDS;
use crate::shared::files::{
    BedSource, PGEN_NEEDS_BUILD, ReadMetrics, TextSource, VariantCompression, VariantFormat,
    VariantSource, list_variant_paths, open_bed_source, open_text_source, open_variant_source,
};
use memmap2::{Mmap, MmapMut, MmapOptions};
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
    #[error("Variant decode error: {0}")]
    Decode(String),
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

/// A fileset's variant table, one variant a line.
pub(crate) enum VariantLines {
    Mapped(Mmap),
    Stream(Box<dyn TextSource>),
}

#[derive(Clone, Debug)]
pub struct OrderedSelectionPlan {
    pub indices: Vec<usize>,
    pub match_kinds: Vec<MatchKind>,
}

impl OrderedSelectionPlan {
    pub fn new(indices: Vec<usize>, match_kinds: Vec<MatchKind>) -> Self {
        Self {
            indices,
            match_kinds,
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

pub(super) fn selected_model_key(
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
    /// [`GenotypeDataset::open`], without the pass that counts the rows of a `.bim`
    /// and checks their order. Projection reads every row anyway, in any order.
    pub(crate) fn open_to_project(
        path: &Path,
        genome_build: Option<GenomeBuild>,
    ) -> Result<Self, GenotypeIoError> {
        let resolved = resolve_fileset_prefix(path);
        let path = resolved.as_deref().unwrap_or(path);
        if is_pgen_path(path) || guess_is_variant_dataset(path) {
            return Self::open(path, genome_build);
        }
        Ok(Self::Plink(PlinkDataset::open_uncounted(path)?))
    }

    /// The text of the `.bim`, or of the one that a `.pvar` stands for.
    pub(crate) fn variant_lines(&self) -> Result<VariantLines, GenotypeIoError> {
        let source = match self {
            Self::Plink(dataset) if !is_remote_path(&dataset.bim_path) => {
                let file = File::open(&dataset.bim_path).map_err(VariantIoError::from)?;
                // SAFETY: the file is an input, which nothing rewrites during a run.
                let text = unsafe { Mmap::map(&file) }.map_err(VariantIoError::from)?;
                return Ok(VariantLines::Mapped(text));
            }
            Self::Plink(dataset) => open_text_source(&dataset.bim_path),
            Self::Pgen(dataset) => dataset.virtual_plink.bim_source(),
            Self::Variants(_) => unreachable!("VCF and BCF records carry their own variants"),
        };
        Ok(VariantLines::Stream(source.map_err(PlinkIoError::from)?))
    }

    pub fn open<P: AsRef<Path>>(
        path: P,
        genome_build: Option<GenomeBuild>,
    ) -> Result<Self, GenotypeIoError> {
        let path = path.as_ref();
        // A bare prefix names the fileset whose member exists, PLINK 1 or PLINK 2.
        let resolved = resolve_fileset_prefix(path);
        let path = resolved.as_deref().unwrap_or(path);
        if is_pgen_path(path) {
            let genome_build = genome_build.ok_or_else(|| {
                PlinkIoError::Pipeline(PipelineError::Io(PGEN_NEEDS_BUILD.to_string()))
            })?;
            return Ok(Self::Pgen(PgenDataset::open(path, genome_build)?));
        }
        Ok(if guess_is_variant_dataset(path) {
            Self::Variants(VcfLikeDataset::open(path)?)
        } else {
            Self::Plink(PlinkDataset::open(path)?)
        })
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
    /// A table of each person's calls and noise.
    pub quality: PathBuf,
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
    let identity = SourceIdentity::of_file(model_path)?;
    if let Err(error) = ProjectionModel::create(&projection_file_path(model_path), model, identity) {
        eprintln!("> WARNING: nobody can be projected onto this model: {error}.");
    }

    Ok(model_path.to_path_buf())
}

/// Loads the portable fitted model from the JSON artifact.
///
/// The JSON carries spectral statistics and the projection basis, but not the
/// cohort-sized training basis/scores. Those are emitted once, with row IDs, in
/// `hwe_scores.bin`; embedding them again as decimal JSON made model output
/// scale with the number of fitted samples for no projection benefit.
///
/// Projection reads [`ProjectionModel::load`] instead.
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

/// Opens the matrix file at `output_path`, for its values to be filled in place. Its
/// `.metadata.json` is written beside it when it is finished.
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
        let dataset = Self::open_uncounted(path.as_ref())?;
        let listed = count_bim_records(&dataset.bim_path)?;
        if listed != dataset.n_variants {
            return Err(PlinkIoError::TruncatedBed {
                expected: listed as u64 * dataset.bytes_per_variant as u64,
                actual: dataset.bed.len() - PLINK_HEADER_LEN,
            });
        }
        Ok(dataset)
    }

    /// Opens the fileset with as many variants as its `.bed` has rows, whatever the
    /// `.bim` lists.
    fn open_uncounted(path: &Path) -> Result<Self, PlinkIoError> {
        let bed_path = normalize_path(path, "bed");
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

        let payload = bed.len().saturating_sub(PLINK_HEADER_LEN);
        let n_variants = payload / bytes_per_variant as u64;
        if n_variants == 0 || payload % bytes_per_variant as u64 != 0 {
            return Err(PlinkIoError::TruncatedBed {
                expected: (n_variants + 1) * bytes_per_variant as u64,
                actual: payload,
            });
        }
        let n_variants = n_variants as usize;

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
        let (pgen_path, pvar_path, psam_path) = normalize_pgen_paths(path);
        let virtual_plink =
            open_virtual_plink19_from_paths(&pgen_path, &pvar_path, &psam_path, genome_build)?;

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

        Ok(Self {
            pgen_path,
            pvar_path,
            virtual_plink,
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

/// Where a dataset's results go when no other place is named.
#[derive(Clone, Debug)]
pub(super) enum OutputHint {
    LocalFile(PathBuf),
    LocalDirectory(PathBuf),
    RemoteStem(OsString),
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

pub(super) fn compute_output_hint(path: &Path) -> OutputHint {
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

pub(super) fn output_path_from_local_input(path: &Path, filename: &str) -> PathBuf {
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

pub(super) fn append_output_filename(base: &Path, filename: &str) -> PathBuf {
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

pub(super) fn decode_plink_variant(bytes: &[u8], dest: &mut [f64], n_samples: usize, table: &[[f64; 4]; 256]) {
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

pub(super) fn decode_table() -> &'static [[f64; 4]; 256] {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::path::Path;
    use tempfile::tempdir;

    #[test]
    fn fit_artifacts_append_to_the_full_user_prefix() {
        assert_eq!(
            fit_artifact_path(Path::new("results/pop.eur"), "hwe_scores.bin"),
            PathBuf::from("results/pop.eur.hwe_scores.bin")
        );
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

    /// Serves `object` to HTTP range requests, one thread per connection, and
    /// records every requested inclusive byte range.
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
                            None => b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n".to_vec(),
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
        fs::write(dir.path().join("input.fam"), "F1 SAMPLE_A 0 0 0 -9\nF2 SAMPLE_B 0 0 0 -9\n").unwrap();
        fs::write(dir.path().join("input.bim"), "1\tv\t0\t1\tA\tG\n").unwrap();
        fs::write(dir.path().join("input.bed"), [0x6c, 0x1b, 0x01, 0x00]).unwrap();
        let dataset = GenotypeDataset::open(dir.path().join("input.bed"), None).unwrap();

        let mut sink =
            create_projection_matrix_sink_at(
                &dataset,
                &dataset.output_path("projection_scores.bin"),
                2,
                3,
                "scores",
            )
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
            quality: PathBuf::from("cohort.shapeit5.projection_scores.quality.tsv"),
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
}
