//! The genotypes that a path names, of any format, as a fit reads them.

use super::fileset::FilesetDataset;
#[cfg(test)]
use super::genotypes::VariantBlockSource;
use super::output::default_output_path;
use super::vcf::VcfLikeDataset;
use crate::assembly::GenomeBuild;
use crate::calls::{Named, Sample, named};
use crate::pipeline_error::PipelineError;
use std::path::{Path, PathBuf};

pub enum GenotypeDataset {
    Fileset(FilesetDataset),
    Variants(VcfLikeDataset),
}

impl GenotypeDataset {
    /// Opens the genotypes at `path`, local or remote: PLINK filesets by any of their files or by their
    /// prefix, a VCF or BCF file, or a directory of these.
    pub fn open(path: &Path) -> Result<Self, PipelineError> {
        let directory = path.is_dir().then_some(path);
        let named = named(path)?;
        Ok(match named.sole()? {
            Some(Named::Bed(prefixes)) => Self::Fileset(FilesetDataset::of_beds(prefixes, directory)?),
            Some(Named::Pgen(prefixes)) => Self::Fileset(FilesetDataset::of_pgens(prefixes, directory)?),
            Some(Named::Variants(path)) => Self::Variants(VcfLikeDataset::open(path)?),
            Some(Named::Several { .. }) | None => Self::Variants(VcfLikeDataset::of(path, named.open_dosages(false, None)?)),
        })
    }

    pub fn samples(&self) -> &[Sample] {
        match self {
            Self::Fileset(dataset) => dataset.samples(),
            Self::Variants(dataset) => dataset.samples(),
        }
    }

    /// The genome build that the header of a VCF or BCF tells, if it does.
    pub fn header_build(&self) -> Option<GenomeBuild> {
        match self {
            Self::Fileset(_) => None,
            Self::Variants(dataset) => dataset.header_build(),
        }
    }

    pub fn n_samples(&self) -> usize {
        self.samples().len()
    }

    /// How many variants the files hold, or 0 for a VCF or BCF in which no pass has counted them.
    pub fn n_variants(&self) -> usize {
        match self {
            Self::Fileset(dataset) => dataset.n_variants(),
            Self::Variants(dataset) => dataset.n_variants(),
        }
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

    /// Everyone's calls at every variant.
    #[cfg(test)]
    pub(crate) fn source(&self) -> Box<dyn VariantBlockSource + '_> {
        match self {
            Self::Fileset(dataset) => Box::new(dataset.source((0..dataset.n_variants()).collect(), None)),
            Self::Variants(dataset) => Box::new(dataset.stream(None, false)),
        }
    }
}
