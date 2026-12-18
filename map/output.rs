//! The files that a fit and a projection write.
//!
//! Each appears whole or not at all, see [`crate::output`]. A matrix of coordinates is
//! two files, `NAME.bin` and `NAME.metadata.json`. The second is written last, so its
//! presence says that the first is complete.

use super::model::HwePcaModel;
use super::projection_model::{ProjectionModel, SourceIdentity, projection_file_path};
use super::shrinkage::new_person_factors;
use crate::calls::Sample;
use crate::files::is_remote_path;
use crate::output::{prefixed_path, write_atomically};
use faer::{Mat, MatRef};
use serde::Serialize;
use serde_json::{Value, json};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DatasetOutputError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("{0}")]
    InvalidState(String),
}

/// Where the result `name` of the genotypes at `input` goes when nobody says: beside a
/// local file, inside a local directory, and for remote genotypes into the working
/// directory.
pub fn default_output_path(input: &Path, name: &str) -> PathBuf {
    if is_remote_path(input) {
        let text = input.to_string_lossy();
        let listed = text.trim_end_matches('*').trim_end_matches('/');
        return prefixed_path(Path::new(&dataset_name(Path::new(listed))), name);
    }
    if input.is_dir() {
        return input.join(name);
    }
    prefixed_path(&input.with_file_name(dataset_name(input)), name)
}

/// The name of a genotype file without the endings that say its format. Any other dot
/// belongs to the name: `chr22.filtered.bcf` is `chr22.filtered`, and so is the prefix of
/// a fileset with that name.
fn dataset_name(path: &Path) -> String {
    const ENDINGS: [&str; 13] = [
        ".vcf.bgz", ".vcf.gz", ".bcf.bgz", ".bcf.gz", ".bed", ".bim", ".fam", ".pgen", ".pvar",
        ".psam", ".vcf", ".bcf", ".bgz",
    ];
    let Some(file) = path.file_name() else {
        return "dataset".to_string();
    };
    let file = file.to_string_lossy();
    let lower = file.to_ascii_lowercase();
    let known = ENDINGS
        .iter()
        .find(|ending| lower.ends_with(*ending) && lower.len() > ending.len());
    file[..file.len() - known.map_or(0, |ending| ending.len())].to_string()
}

/// The files of a projection.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectionOutputPaths {
    pub scores: PathBuf,
    pub scores_metadata: PathBuf,
    /// A table of each person's calls and noise.
    pub quality: PathBuf,
}

/// Writes `value` as JSON that people read.
pub fn save_json(path: &Path, value: &impl Serialize) -> Result<(), DatasetOutputError> {
    write_atomically(path, |out| {
        serde_json::to_writer_pretty(&mut *out, value)?;
        out.write_all(b"\n")
    })?;
    Ok(())
}

/// Writes a fitted model, and beside it the form of it that a projection maps.
pub fn save_hwe_model_at(path: &Path, model: &HwePcaModel) -> Result<PathBuf, DatasetOutputError> {
    write_atomically(path, |out| Ok(serde_json::to_writer(out, model)?))?;
    let identity = SourceIdentity::of_file(path)?;
    if let Err(error) = ProjectionModel::create(&projection_file_path(path), model, identity) {
        eprintln!("> WARNING: nobody can be projected onto this model: {error}.");
    }
    Ok(path.to_path_buf())
}

/// Lists the samples a fit used, in the order of its coordinates.
pub fn save_sample_manifest_at(
    path: &Path,
    samples: &[Sample],
) -> Result<PathBuf, DatasetOutputError> {
    write_atomically(path, |out| {
        writeln!(out, "FID\tIID\tSEX")?;
        for Sample { fid, iid, sex } in samples {
            writeln!(out, "{fid}\t{iid}\t{sex}")?;
        }
        Ok(())
    })?;
    Ok(path.to_path_buf())
}

/// Writes where the fitted people would lie had they not been in the fit, so that new people
/// can be compared with them.
///
/// `project` puts the same people farther out: each axis follows some of their own noise,
/// and a projection of them finds it again.
pub fn save_fit_scores_at(
    path: &Path,
    model: &HwePcaModel,
    samples: &[Sample],
) -> Result<(PathBuf, PathBuf), DatasetOutputError> {
    let (Some(sample_variances), Some(squares_behind)) =
        (model.sample_variances(), model.squares_behind())
    else {
        return Err(DatasetOutputError::InvalidState(
            "a model read from a file does not hold the people it was fitted to".to_string(),
        ));
    };
    let factors = new_person_factors(
        model.sample_basis(),
        model.explained_variance(),
        sample_variances,
        squares_behind,
    );
    let fitted = model.sample_scores();
    let scores = Mat::from_fn(fitted.nrows(), fitted.ncols(), |person, axis| {
        fitted[(person, axis)] * factors[(person, axis)]
    });
    let ids: Vec<&str> = samples.iter().map(|sample| &*sample.iid).collect();
    let metadata = write_matrix(path, "scores", scores.as_ref(), &ids)?;
    Ok((path.to_path_buf(), metadata))
}

/// Writes what a fit found and how its solver ended, as `metric` and `value`.
pub fn save_fit_summary_at(
    path: &Path,
    model: &HwePcaModel,
) -> Result<PathBuf, DatasetOutputError> {
    write_atomically(path, |out| {
        writeln!(out, "metric\tvalue")?;
        writeln!(out, "n_samples\t{}", model.n_samples())?;
        writeln!(out, "n_variants\t{}", model.n_variants())?;
        writeln!(out, "total_variance\t{}", model.total_variance())?;
        for (axis, variance) in model.explained_variance().iter().enumerate() {
            writeln!(out, "explained_variance_PC{}\t{variance}", axis + 1)?;
        }
        for (axis, ratio) in model.explained_variance_ratio().iter().enumerate() {
            writeln!(out, "explained_variance_ratio_PC{}\t{ratio}", axis + 1)?;
        }
        let Some(diagnostics) = model.fit_diagnostics() else {
            return Ok(());
        };
        writeln!(out, "converged\t{}", diagnostics.converged)?;
        if let Some(determined) = diagnostics.determined {
            writeln!(out, "determined_components\t{determined}")?;
        }
        writeln!(out, "solver_passes\t{}", diagnostics.passes)?;
        writeln!(out, "restarts\t{}", diagnostics.restarts)?;
        if let Some(residual) = diagnostics.max_relative_residual {
            writeln!(out, "max_relative_residual\t{residual}")?;
        }
        if let Some(gap) = diagnostics.boundary_gap {
            writeln!(out, "boundary_gap_k_to_k_plus_1\t{gap}")?;
        }
        Ok(())
    })?;
    Ok(path.to_path_buf())
}

const MATRIX_MAGIC: &str = "GNPRJ001";
const MATRIX_VERSION: u32 = 3;
const MATRIX_HEADER_BYTES: usize = 32;
/// The header's word for little-endian `f64`, so that nobody reads the values as `f32`.
const ELEMENT_F64: u32 = 1;
const IDS_MAGIC: &str = "GNPSID01";
const IDS_VERSION: u32 = 1;
const IDS_HEADER_BYTES: usize = 32;

/// Writes `matrix`, a row for each person of `ids`, with their IDs behind it. Returns the
/// path of the description beside it.
pub fn write_matrix(
    path: &Path,
    kind: &str,
    matrix: MatRef<'_, f64>,
    ids: &[&str],
) -> Result<PathBuf, DatasetOutputError> {
    let (rows, columns) = matrix.shape();
    if rows != ids.len() {
        return Err(DatasetOutputError::InvalidState(format!(
            "{rows} people have coordinates, but the genotypes hold {}",
            ids.len()
        )));
    }
    let metadata_path = path.with_extension("metadata.json");
    // A description left from an earlier run must not vouch for a new matrix.
    match fs::remove_file(&metadata_path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error.into()),
        _ => {}
    }
    let id_bytes: usize = ids.iter().map(|id| id.len()).sum();
    write_atomically(path, |out| {
        out.write_all(MATRIX_MAGIC.as_bytes())?;
        out.write_all(&MATRIX_VERSION.to_le_bytes())?;
        out.write_all(&(rows as u64).to_le_bytes())?;
        out.write_all(&(columns as u64).to_le_bytes())?;
        out.write_all(&ELEMENT_F64.to_le_bytes())?;
        for column in matrix.col_iter() {
            for value in column.iter() {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.write_all(IDS_MAGIC.as_bytes())?;
        out.write_all(&IDS_VERSION.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&(rows as u64).to_le_bytes())?;
        out.write_all(&(id_bytes as u64).to_le_bytes())?;
        let mut end = 0u64;
        out.write_all(&end.to_le_bytes())?;
        for id in ids {
            end += id.len() as u64;
            out.write_all(&end.to_le_bytes())?;
        }
        ids.iter().try_for_each(|id| out.write_all(id.as_bytes()))
    })?;
    save_json(&metadata_path, &describe_matrix(kind, rows, columns, id_bytes))?;
    Ok(metadata_path)
}

/// Says where every part of a matrix file lies and what it means, for readers that do
/// not know the format.
fn describe_matrix(kind: &str, rows: usize, columns: usize, id_bytes: usize) -> Value {
    let header = section(
        0,
        "Fixed-size projection matrix header. Read this first to validate the file format and matrix dimensions.",
        &[
            Field::new("magic", 8, "ascii", MATRIX_MAGIC, "File signature for gnomon projection matrices."),
            Field::new("version", 4, "u32_le", MATRIX_VERSION, "Projection matrix format version."),
            Field::new("rows", 8, "u64_le", rows, "Number of matrix rows; this equals the number of projected samples."),
            Field::new("cols", 8, "u64_le", columns, "Number of matrix columns; this equals the number of projected components."),
            Field::new("element_kind", 4, "u32_le", ELEMENT_F64, "Matrix element type: 1 = little-endian float64; 2 is reserved for little-endian float32. gnomon writes 1."),
        ],
    );
    let value_bytes = rows * columns * size_of::<f64>();
    let values = section(
        MATRIX_HEADER_BYTES,
        &format!("Raw {kind} values as contiguous little-endian f64 numbers in column-major order. Element (row, col) is stored at byte offset {MATRIX_HEADER_BYTES} + ((col * {rows} + row) * 8)."),
        &[Field::new("values", value_bytes, "f64_le[column_major]", format!("{} values", rows * columns), "Dense matrix payload. Reconstruct shape as (rows, cols) using column-major order.")],
    );
    let ids_start = MATRIX_HEADER_BYTES + value_bytes;
    let ids_header = section(
        ids_start,
        "Fixed-size row-ID header describing the appended IID string table.",
        &[
            Field::new("magic", 8, "ascii", IDS_MAGIC, "File signature for the embedded row-ID section."),
            Field::new("version", 4, "u32_le", IDS_VERSION, "Row-ID section format version."),
            Field::new("reserved", 4, "u32_le", 0, "Always zero."),
            Field::new("count", 8, "u64_le", rows, "Number of embedded row IDs; this equals `rows`."),
            Field::new("string_bytes", 8, "u64_le", id_bytes, "Total byte length of the concatenated UTF-8 row-ID string table."),
        ],
    );
    let offsets_start = ids_start + IDS_HEADER_BYTES;
    let offset_bytes = (rows + 1) * size_of::<u64>();
    let offsets = section(
        offsets_start,
        "Little-endian u64 offsets into the row-ID UTF-8 string table. Length is count + 1 so each row ID can be sliced as [offsets[i], offsets[i + 1]).",
        &[Field::new("offsets", offset_bytes, "u64_le[count+1]", format!("{} offsets", rows + 1), "Offsets into the concatenated row-ID string table.")],
    );
    let strings_start = offsets_start + offset_bytes;
    let strings = section(
        strings_start,
        "Concatenated UTF-8 bytes for every row ID with no separators or terminators.",
        &[Field::new("row_id_bytes", id_bytes, "utf8_bytes", format!("{id_bytes} bytes"), "Slice with the offsets table to recover each IID string.")],
    );
    let end = strings_start + id_bytes;
    json!({
        "version": MATRIX_VERSION,
        "kind": kind,
        "layout": "column_major",
        "dtype": "f64_le",
        "element_kind": ELEMENT_F64,
        "endianness": "little",
        "rows": rows,
        "cols": columns,
        "row_order": "matches the input genotype dataset sample order",
        "row_ids_embedded": true,
        "row_id_field": "IID",
        "binary_schema": {
            "file_extension": "bin",
            "total_bytes": end,
            "matrix_header": header,
            "matrix_data": values,
            "row_ids": {
                "byte_offset": ids_start,
                "byte_length": end - ids_start,
                "description": "Embedded row-ID section appended immediately after the numeric matrix payload. It stores one IID per matrix row.",
                "magic_ascii": IDS_MAGIC,
                "version": IDS_VERSION,
                "count": rows,
                "offsets_count": rows + 1,
                "string_bytes": id_bytes,
                "header_bytes": IDS_HEADER_BYTES,
                "header": ids_header,
                "offsets_table": offsets,
                "string_table": strings,
            },
        },
    })
}

/// One part of a section, which starts where the part before it ends.
struct Field {
    name: &'static str,
    bytes: usize,
    encoding: &'static str,
    value: String,
    meaning: &'static str,
}

impl Field {
    fn new(
        name: &'static str,
        bytes: usize,
        encoding: &'static str,
        value: impl ToString,
        meaning: &'static str,
    ) -> Self {
        Self { name, bytes, encoding, value: value.to_string(), meaning }
    }
}

fn section(start: usize, meaning: &str, fields: &[Field]) -> Value {
    let mut offset = start;
    let mut described = Vec::with_capacity(fields.len());
    for field in fields {
        described.push(json!({
            "name": field.name,
            "byte_offset": offset,
            "byte_length": field.bytes,
            "encoding": field.encoding,
            "value": field.value,
            "description": field.meaning,
        }));
        offset += field.bytes;
    }
    json!({
        "byte_offset": start,
        "byte_length": offset - start,
        "description": meaning,
        "fields": described,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Reads a matrix file with nothing but its description, as a stranger would.
    #[test]
    fn a_matrix_is_read_back_by_its_description() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new").join("cohort.projection_scores.bin");
        let matrix = mat![[1.25, 0.0, -3.0], [2.5, f64::NAN, 1e-300]];
        let metadata = write_matrix(&path, "scores", matrix.as_ref(), &["A", "Zoë"]).unwrap();
        assert_eq!(metadata, dir.path().join("new").join("cohort.projection_scores.metadata.json"));

        let bytes = fs::read(&path).unwrap();
        let described: Value = serde_json::from_slice(&fs::read(metadata).unwrap()).unwrap();
        let schema = &described["binary_schema"];
        let size = |part: &Value, name: &str| part[name].as_u64().unwrap() as usize;
        let part = |part: &Value| &bytes[size(part, "byte_offset")..][..size(part, "byte_length")];
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().unwrap());
        assert_eq!(size(schema, "total_bytes"), bytes.len());

        for header in [&schema["matrix_header"], &schema["row_ids"]["header"]] {
            for field in header["fields"].as_array().unwrap() {
                let stored = part(field);
                let read = match field["encoding"].as_str().unwrap() {
                    "ascii" => String::from_utf8(stored.to_vec()).unwrap(),
                    "u32_le" => u32::from_le_bytes(stored.try_into().unwrap()).to_string(),
                    _ => word(stored).to_string(),
                };
                assert_eq!(field["value"], read, "{field}");
            }
        }
        let values: Vec<u64> = part(&schema["matrix_data"]).chunks(8).map(word).collect();
        let expected = [1.25, 2.5, 0.0, f64::NAN, -3.0, 1e-300].map(f64::to_bits);
        assert_eq!(values, expected);

        let ends: Vec<usize> = part(&schema["row_ids"]["offsets_table"])
            .chunks(8)
            .map(|end| word(end) as usize)
            .collect();
        let text = part(&schema["row_ids"]["string_table"]);
        let ids: Vec<_> = ends.windows(2).map(|end| str::from_utf8(&text[end[0]..end[1]]).unwrap()).collect();
        assert_eq!(ids, ["A", "Zoë"]);
    }

    #[test]
    fn results_go_beside_the_genotypes() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(default_output_path(dir.path(), "sex.tsv"), dir.path().join("sex.tsv"));
        for (input, expected) in [
            ("/data/cohort.vcf.gz", "/data/cohort.hwe.json"),
            ("/data/chr20.phased.shapeit5.bcf", "/data/chr20.phased.shapeit5.hwe.json"),
            ("cohort.bed", "cohort.hwe.json"),
            ("cohort.chr2", "cohort.chr2.hwe.json"),
            ("cohort.chr2.bim", "cohort.chr2.hwe.json"),
            ("gs://bucket/cohort.chr2", "cohort.chr2.hwe.json"),
            ("gs://bucket/cohort.vcf.bgz", "cohort.hwe.json"),
            ("https://host/parts.v2/*", "parts.v2.hwe.json"),
        ] {
            assert_eq!(default_output_path(Path::new(input), "hwe.json"), Path::new(expected), "{input}");
        }
    }
}
