use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::str;
use std::sync::{Arc, OnceLock};

use crate::adapt_plink2::{
    GenomeBuild, VirtualPlink19, open_virtual_plink19_from_paths,
};
use crate::map::fit::{VariantBlockSource, for_each_packed_masked_code};
use crate::map::output::default_output_path;
use crate::map::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use crate::map::vcf::{VcfLikeDataset, VcfLikeVariantBlockSource};
use crate::pipeline_error::PipelineError;
use crate::shared::files::{
    BedSource, PGEN_NEEDS_BUILD, TextSource, open_bed_source, open_text_source,
};
use memmap2::Mmap;
use rayon::prelude::*;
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
        let bed = open_bed_source(&bed_path)?;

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
        default_output_path(&self.bed_path, filename)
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
        default_output_path(&self.pgen_path, filename)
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
    /// packed kernels when memory allows, and kept for every pass:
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
    /// the packed kernels run on them exactly as on a mapping. A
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

/// The position of the last row on each chromosome.
#[derive(Default)]
struct ChromPositionSortState {
    current_chromosome_raw: String,
    current_chromosome_key: String,
    current_position: Option<u64>,
    previous_positions_by_chrom: HashMap<String, u64>,
}

impl ChromPositionSortState {
    /// Takes the next row. Gives its chromosome and the position before it there if that is higher.
    #[inline]
    fn observe(&mut self, chromosome: &str, position: u64) -> Result<(), (String, u64)> {
        if let Some(previous) = self.current_position
            && self.current_chromosome_raw == chromosome
        {
            if position < previous {
                return Err((self.current_chromosome_key.clone(), previous));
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
            return Err((chromosome_key, previous));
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
        sorted_positions
            .observe(fields[0], position)
            .map_err(|(chromosome, previous)| PlinkIoError::MalformedRecord {
                path: path.display().to_string(),
                line,
                message: format!(
                    "variants are not position-sorted within chromosome {chromosome}: position {position} appears after position {previous}"
                ),
            })
    }) {
        result?;
        count += 1;
    }
    Ok(count)
}

pub(super) fn is_remote_path(path: &Path) -> bool {
    path.to_str()
        .map(|s| s.starts_with("gs://") || s.starts_with("http://") || s.starts_with("https://"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::Path;
    use tempfile::tempdir;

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
        let remote = open_bed_source(Path::new(&url)).unwrap();
        assert!(remote.supports_read_plan());
        let local = open_bed_source(&bed_path).unwrap();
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
        let mut remote = open(open_bed_source(Path::new(&url)).unwrap());
        let mut local = open(open_bed_source(&bed_path).unwrap());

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
        let decode = |source: &mut PlinkVariantBlockSource| {
            source.reset().unwrap();
            let mut storage = vec![0.0; n * n_samples];
            assert_eq!(source.next_block_into(n, &mut storage).unwrap(), n);
            storage.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(decode(&mut remote), decode(&mut local));
    }

    /// A PGEN's rows reach the packed kernels by being decoded once into compact
    /// rows, and give the mapping's slices and decoded blocks. A source that cannot read a row declines them, and the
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
            let mut local = open(open_bed_source(&bed_path).unwrap(), selection, false);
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
            open_bed_source(&bed_path).unwrap(),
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
            open_bed_source(&bed_path).unwrap(),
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
        let expected_subset = gather(&decoded);
        assert!(subset.iter().zip(&expected_subset).all(
            |(&actual, &expected)| actual == expected || (actual.is_nan() && expected.is_nan())
        ));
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
}
