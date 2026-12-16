//! The file readers scoring uses, and how a scoring run opens its genotypes.

use crate::adapt_plink2::GenomeBuild;
use crate::pipeline_error::PipelineError;
use crate::score::types::{PipelineKind, PreparationResult};
pub use crate::shared::files::{
    BedSource, ByteRangeSource, TextSource, gcs_billing_project_from_env, get_shared_runtime,
    is_pgen_path, load_adc_credentials, open_bed_source, open_plink_text_source, open_text_source,
};
use std::ops::Range;
use std::path::Path;

/// Whether `path` names a remote object rather than a local file.
pub(crate) fn is_remote(path: &Path) -> bool {
    let path = path.to_string_lossy();
    ["gs://", "http://", "https://"].iter().any(|scheme| path.starts_with(scheme))
}

/// The plan's genotype files in order, each with the rows it holds among all of them.
fn files(prep: &PreparationResult) -> Vec<(&Path, Range<u64>)> {
    match &prep.pipeline_kind {
        PipelineKind::SingleFile(path) => vec![(path.as_path(), 0..prep.total_variants_in_bim)],
        PipelineKind::MultiFile(boundaries) => boundaries
            .iter()
            .enumerate()
            .map(|(index, file)| {
                let end = boundaries.get(index + 1).map_or(prep.total_variants_in_bim, |next| next.starting_global_index);
                (file.bed_path.as_path(), file.starting_global_index..end)
            })
            .collect(),
    }
}

/// Opens every genotype file of the plan. A local file serves any row at any time; a remote one is
/// opened to fetch the plan's rows ahead of a reader that takes them in order.
pub(crate) fn open_genotypes(
    prep: &PreparationResult,
    genome_build: Option<GenomeBuild>,
) -> Result<Vec<BedSource>, PipelineError> {
    let required = &prep.required_bim_indices;
    files(prep)
        .into_iter()
        .map(|(path, rows)| {
            if !is_remote(path) {
                return open_bed_source(path, genome_build);
            }
            let first = required.partition_point(|row| row.0 < rows.start);
            let end = required.partition_point(|row| row.0 < rows.end);
            let needed: Vec<u64> = required[first..end].iter().map(|row| row.0 - rows.start).collect();
            crate::shared::files::open_bed_source_for_scoring(
                path,
                genome_build,
                &needed,
                prep.bytes_per_variant,
                rows.end - rows.start,
                0,
            )
        })
        .collect()
}

/// A `.bed` of `bytes` that gives each of them once and in order, as a remote or decoded file does.
#[cfg(test)]
pub(crate) fn once(bytes: Vec<u8>) -> Vec<BedSource> {
    use std::sync::{Arc, Mutex};

    struct Once(Vec<u8>, Mutex<u64>);

    impl ByteRangeSource for Once {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), PipelineError> {
            let mut reached = self.1.lock().unwrap();
            if offset < *reached {
                return Err(PipelineError::Io(format!("byte {offset} was read already")));
            }
            *reached = offset + dst.len() as u64;
            dst.copy_from_slice(&self.0[offset as usize..][..dst.len()]);
            Ok(())
        }
    }

    vec![BedSource::from_byte_source(Arc::new(Once(bytes, Mutex::new(0))))]
}
