//! The genotypes that a path names, of any format, as a fit reads them.

use super::fileset::{FilesetBlockSource, FilesetDataset};
use super::genotypes::{HardCallPacked, VariantBlockSource};
use super::output::default_output_path;
use super::variant_filter::{MatchKind, VariantFilter, VariantKey, VariantSelection};
use super::vcf::{VcfLikeDataset, VcfLikeVariantBlockSource};
use crate::assembly::GenomeBuild;
use crate::calls::{Named, named};
use crate::files::PGEN_NEEDS_BUILD;
use crate::pipeline_error::PipelineError;
use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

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
    Fileset(#[from] PipelineError),
    #[error(transparent)]
    Variant(#[from] VariantIoError),
}

/// A person, by the six columns of a `.fam`.
#[derive(Clone, Debug)]
pub struct SampleRecord {
    pub family_id: String,
    pub individual_id: String,
    pub paternal_id: String,
    pub maternal_id: String,
    pub sex: String,
    pub phenotype: String,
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

/// Which variants of a dataset are read. They are numbered in the order of its files, once those of PLINK
/// files are sorted.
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

/// Finds the variants that a filter asks for among all of a dataset, given one after the other: the first
/// that matches each of its keys.
pub(super) struct Selecting<'f> {
    filter: &'f VariantFilter,
    seen: usize,
    matched: HashSet<VariantKey>,
    indices: Vec<usize>,
    keys: Vec<VariantKey>,
    match_kinds: Vec<MatchKind>,
}

impl<'f> Selecting<'f> {
    pub(super) fn new(filter: &'f VariantFilter) -> Self {
        Self {
            filter,
            seen: 0,
            matched: HashSet::new(),
            indices: Vec::new(),
            keys: Vec::new(),
            match_kinds: Vec::new(),
        }
    }

    /// Takes the key of the next variant.
    pub(super) fn see(&mut self, key: VariantKey) {
        if let Some((kind, requested)) = self.filter.match_key(&key)
            && self.matched.insert(requested.clone())
        {
            self.indices.push(self.seen);
            self.keys.push(selected_model_key(kind, &requested, key));
            self.match_kinds.push(kind);
        }
        self.seen += 1;
    }

    pub(super) fn finish(self) -> VariantSelection {
        VariantSelection {
            missing: self.filter.missing_keys(&self.matched),
            requested_unique: self.filter.requested_unique(),
            indices: self.indices,
            keys: self.keys,
            match_kinds: self.match_kinds,
        }
    }
}

#[derive(Debug)]
pub enum GenotypeDataset {
    Fileset(FilesetDataset),
    Variants(VcfLikeDataset),
}

impl GenotypeDataset {
    /// Opens the genotypes at `path`, local or remote: PLINK filesets by any of their files or by their
    /// prefix, a VCF or BCF file, or a directory of either.
    pub fn open<P: AsRef<Path>>(path: P, genome_build: Option<GenomeBuild>) -> Result<Self, GenotypeIoError> {
        let path = path.as_ref();
        Ok(match named(path)? {
            Named::Bed(prefixes) => Self::Fileset(FilesetDataset::of_beds(&prefixes, path.is_dir().then_some(path))?),
            Named::Pgen(_) if genome_build.is_none() => return Err(PipelineError::Io(PGEN_NEEDS_BUILD.to_string()).into()),
            Named::Pgen(prefix) => Self::Fileset(FilesetDataset::of_pgen(&prefix)?),
            Named::Variants(path) => Self::Variants(VcfLikeDataset::open(path)?),
        })
    }

    pub fn samples(&self) -> &[SampleRecord] {
        match self {
            Self::Fileset(dataset) => dataset.samples(),
            Self::Variants(dataset) => dataset.samples(),
        }
    }

    pub fn n_samples(&self) -> usize {
        self.samples().len()
    }

    /// How many variants the files hold, or 0 for a VCF or BCF in which no pass has counted them.
    pub fn n_variants(&self) -> usize {
        self.variant_count_hint().unwrap_or(0)
    }

    pub fn variant_count_hint(&self) -> Option<usize> {
        match self {
            Self::Fileset(dataset) => Some(dataset.n_variants()),
            Self::Variants(dataset) => dataset.variant_count_hint(),
        }
    }

    pub fn block_source(&self) -> Result<DatasetBlockSource, GenotypeIoError> {
        self.block_source_with_plan(SelectionPlan::All)
    }

    pub fn block_source_with_plan(&self, plan: SelectionPlan) -> Result<DatasetBlockSource, GenotypeIoError> {
        Ok(match self {
            Self::Fileset(dataset) => DatasetBlockSource::Fileset(dataset.block_source_with_plan(plan)?),
            Self::Variants(dataset) => DatasetBlockSource::Variants(dataset.block_source_with_plan(plan)?),
        })
    }

    pub fn select_variants(&self, filter: &VariantFilter) -> Result<VariantSelection, GenotypeIoError> {
        Ok(match self {
            Self::Fileset(dataset) => dataset.select_variants(filter),
            Self::Variants(dataset) => dataset.select_variants(filter)?,
        })
    }

    pub fn data_path(&self) -> &Path {
        match self {
            Self::Fileset(dataset) => dataset.input_path(),
            Self::Variants(dataset) => dataset.input_path(),
        }
    }

    pub fn output_path(&self, filename: &str) -> PathBuf {
        default_output_path(self.data_path(), filename)
    }

    pub fn variant_keys_for_plan(&self, plan: &SelectionPlan) -> Result<Vec<VariantKey>, GenotypeIoError> {
        let indices = match plan {
            SelectionPlan::ByKeys(filter) => return Ok(self.select_variants(filter)?.keys),
            SelectionPlan::All => None,
            SelectionPlan::ByIndices(indices) => Some(indices),
            SelectionPlan::Ordered(selection) => Some(&selection.indices),
        };
        let keys = match self {
            Self::Fileset(dataset) => dataset.variant_keys_all(),
            Self::Variants(dataset) => dataset.variant_keys_all()?,
        };
        let Some(indices) = indices else {
            return Ok(keys);
        };
        let selected: Option<_> = indices.iter().map(|&index| keys.get(index).cloned()).collect();
        let beyond = || PipelineError::Compute(format!("a variant past the last of {} was selected", keys.len()));
        Ok(selected.ok_or_else(beyond)?)
    }
}

/// The people numbered `people` out of `all`, or `None` where that is everyone.
pub(super) fn chosen_people(people: Vec<usize>, all: usize) -> Result<Option<Vec<usize>>, PipelineError> {
    let refused = |message: String| Err(PipelineError::Compute(message));
    let Some(&last) = people.last() else {
        return refused("nobody was selected".to_string());
    };
    if people.windows(2).any(|pair| pair[1] <= pair[0]) {
        return refused("the selected people must be in the order of the files, each once".to_string());
    }
    if last >= all {
        return refused(format!("person {} was selected of {all} people", last + 1));
    }
    Ok((people.len() < all).then_some(people))
}

#[derive(Debug)]
pub enum DatasetBlockSource {
    Fileset(FilesetBlockSource),
    Variants(VcfLikeVariantBlockSource),
}

impl VariantBlockSource for DatasetBlockSource {
    type Error = GenotypeIoError;

    fn n_samples(&self) -> usize {
        match self {
            Self::Fileset(source) => source.n_samples(),
            Self::Variants(source) => source.n_samples(),
        }
    }

    fn n_variants(&self) -> usize {
        match self {
            Self::Fileset(source) => source.n_variants(),
            Self::Variants(source) => source.n_variants(),
        }
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Fileset(source) => source.reset().map_err(GenotypeIoError::from),
            Self::Variants(source) => source.reset().map_err(GenotypeIoError::from),
        }
    }

    fn next_block_into(
        &mut self,
        max_variants: usize,
        storage: &mut [f64],
    ) -> Result<usize, Self::Error> {
        match self {
            Self::Fileset(source) => source
                .next_block_into(max_variants, storage)
                .map_err(GenotypeIoError::from),
            Self::Variants(source) => source
                .next_block_into(max_variants, storage)
                .map_err(GenotypeIoError::from),
        }
    }

    fn progress_bytes(&self) -> Option<(u64, Option<u64>)> {
        match self {
            Self::Fileset(_) => None,
            Self::Variants(source) => source.progress_bytes(),
        }
    }

    fn progress_variants(&self) -> Option<(usize, Option<usize>)> {
        match self {
            Self::Fileset(source) => source.progress_variants(),
            Self::Variants(source) => source.progress_variants(),
        }
    }

    fn block_variant_keys(&self) -> Option<&[VariantKey]> {
        match self {
            Self::Fileset(_) => None,
            Self::Variants(source) => source.block_variant_keys(),
        }
    }

    fn take_variant_keys(&mut self) -> Option<Vec<VariantKey>> {
        match self {
            Self::Fileset(_) => None,
            Self::Variants(source) => source.take_variant_keys(),
        }
    }

    fn hard_call_packed(&mut self) -> Option<HardCallPacked<'_>> {
        match self {
            Self::Fileset(source) => source.hard_call_packed(),
            Self::Variants(_) => None,
        }
    }
}

impl DatasetBlockSource {
    /// Leaves everyone out but the people numbered `people`, which ascend.
    pub fn select_samples(&mut self, people: Vec<usize>) -> Result<(), GenotypeIoError> {
        match self {
            Self::Fileset(source) => source.select_samples(people)?,
            Self::Variants(source) => source.select_samples(people)?,
        }
        Ok(())
    }

    pub fn take_selection_outcome(&mut self) -> Option<SelectionOutcome> {
        match self {
            Self::Variants(source) => source.take_selection_outcome(),
            Self::Fileset(_) => None,
        }
    }
}
