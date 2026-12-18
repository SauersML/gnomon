//! The genotypes that a path names, of any format, as a fit reads them.

use super::fileset::FilesetDataset;
#[cfg(test)]
use super::genotypes::VariantBlockSource;
use super::output::default_output_path;
use super::vcf::VcfLikeDataset;
use crate::assembly::GenomeBuild;
use crate::calls::{Named, named};
use crate::files::PGEN_NEEDS_BUILD;
use crate::pipeline_error::PipelineError;
use std::path::{Path, PathBuf};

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

pub enum GenotypeDataset {
    Fileset(FilesetDataset),
    Variants(VcfLikeDataset),
}

impl GenotypeDataset {
    /// Opens the genotypes at `path`, local or remote: PLINK filesets by any of their files or by their
    /// prefix, a VCF or BCF file, or a directory of either.
    pub fn open(path: &Path, genome_build: Option<GenomeBuild>) -> Result<Self, PipelineError> {
        let directory = path.is_dir().then_some(path);
        Ok(match named(path)? {
            Named::Bed(prefixes) => Self::Fileset(FilesetDataset::of_beds(&prefixes, directory)?),
            Named::Pgen(_) if genome_build.is_none() => return Err(PipelineError::Io(PGEN_NEEDS_BUILD.to_string())),
            Named::Pgen(prefixes) => Self::Fileset(FilesetDataset::of_pgens(&prefixes, directory)?),
            Named::Variants(path) => Self::Variants(VcfLikeDataset::open(&path)?),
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
