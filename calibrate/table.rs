//! The tables calibrate reads: one row per person, columns by exact name, from TSV, CSV or Parquet.
//!
//! Every model reads `score`, `sex` and `PC1`..`PCk`, then the covariates named at training.
//! Training also reads `phenotype`, or for a survival model `age_entry`, `age_exit`, `event_target`
//! and `event_competing`, and `weights` where the table has them. Prediction reads `sample_id`, the
//! model's predictors and, for a survival model, both ages. gam reads and encodes the file and
//! refuses missing cells and labels unseen in training; this module orders the columns and checks
//! what they mean.

use std::fmt::Display;
use std::fs::File;
use std::path::Path;

use gam::data::{
    ColumnKindTag, DataError, DataSchema, EncodedDataset, SchemaColumn, UnseenCategoryPolicy,
    load_dataset_projected, load_datasetwith_schema_projected,
};
use gam::types::LinkFunction;
use ndarray::{Array2, ArrayView1};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use parquet::schema::types::Type;
use thiserror::Error;

use crate::calibrate::construction::{
    AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN, COMPETING_EVENT_COLUMN, EVENT_COLUMN, PHENOTYPE_COLUMN,
    SCORE_COLUMN, SEX_COLUMN, SPREAD_COLUMN, WEIGHT_COLUMN, pc_columns,
};
use crate::calibrate::model::{ModelFamily, TrainedModel};

const SAMPLE_ID_COLUMN: &str = "sample_id";
const SURVIVAL_OUTCOMES: [&str; 4] =
    [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN, EVENT_COLUMN, COMPETING_EVENT_COLUMN];
/// Other spellings, in any case, of a column that would be missed: a table's weights are optional,
/// so without this a misspelt column would give an unweighted fit. `weight` may also be a body's.
const MISSPELT: [(&str, &str); 4] = [
    ("pgs", SCORE_COLUMN),
    ("sample_weight", WEIGHT_COLUMN),
    ("weight", WEIGHT_COLUMN),
    ("weights", WEIGHT_COLUMN),
];
const MINIMUM_TRAINING_ROWS: usize = 20;

#[derive(Debug, Error)]
pub enum TableError {
    /// gam could not read or encode the file.
    #[error("{0}")]
    Read(#[from] DataError),
    /// The table was read, but a column does not mean what calibrate needs it to.
    #[error("{0}")]
    Refused(String),
}

/// A checked training table.
#[derive(Debug)]
pub struct TrainingTable {
    /// The predictors in the model's order, then the outcomes, then the weights.
    pub(super) data: EncodedDataset,
    /// The model the outcomes ask for.
    pub family: ModelFamily,
    pub num_pcs: usize,
    pub covariates: Vec<String>,
    /// The file's columns that training did not read.
    pub ignored: Vec<String>,
}

impl TrainingTable {
    pub fn rows(&self) -> usize {
        self.data.values.nrows()
    }

    /// How each covariate enters the model, for the user to check against what they meant.
    pub fn covariate_roles(&self) -> Vec<String> {
        let covariates = self.data.schema.columns.iter().skip(2 + self.num_pcs);
        covariates
            .take(self.covariates.len())
            .map(|SchemaColumn { name, kind, levels }| match kind {
                ColumnKindTag::Continuous => format!("{name}: smooth"),
                ColumnKindTag::Binary => format!("{name}: linear, 0 or 1"),
                ColumnKindTag::Categorical => format!("{name}: {} labels", levels.len()),
            })
            .collect()
    }
}

/// A checked prediction table, its columns in the order its model was trained on.
#[derive(Debug)]
pub struct PredictionTable {
    /// Each row's identifier exactly as written, so 000123 keeps its zeros.
    pub sample_ids: Vec<String>,
    /// The predictors, then a survival model's entry and exit ages.
    pub(super) data: EncodedDataset,
}

/// The column `name` of a table that was read with it.
pub(super) fn column<'a>(data: &'a EncodedDataset, name: &str) -> ArrayView1<'a, f64> {
    let index = data.headers.iter().position(|header| header == name);
    data.values.column(index.expect("a column that was read"))
}

/// Whether the table holds a survival model's outcomes.
pub fn has_survival_columns(path: &str) -> Result<bool, TableError> {
    let present = column_names(Path::new(path))?;
    Ok(SURVIVAL_OUTCOMES.iter().all(|name| present.iter().any(|column| column == name)))
}

pub fn load_training_table(
    path: &str,
    survival: bool,
    num_pcs: usize,
    covariates: &[String],
) -> Result<TrainingTable, TableError> {
    let path = Path::new(path);
    let present = column_names(path)?;
    check_spelling(&present, covariates, true)?;
    let mut names = vec![SCORE_COLUMN.to_string(), SEX_COLUMN.to_string()];
    names.extend(pc_columns(num_pcs));
    for name in covariates {
        let has_a_role = [SAMPLE_ID_COLUMN, PHENOTYPE_COLUMN, WEIGHT_COLUMN, SPREAD_COLUMN]
            .iter()
            .chain(&SURVIVAL_OUTCOMES)
            .any(|role| role == name);
        // gam's formulas read no other name.
        let is_plain = name.starts_with(|first: char| first.is_ascii_alphabetic() || first == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.');
        if has_a_role || names.contains(name) || !is_plain {
            let reason = if is_plain {
                "it is already in the model"
            } else {
                "its name may hold only letters, digits, '_' and '.', and no digit or '.' at the start"
            };
            return Err(TableError::Refused(format!("'{name}' cannot be a covariate: {reason}")));
        }
        names.push(name.clone());
    }
    let outcomes: &[&str] = if survival { &SURVIVAL_OUTCOMES } else { &[PHENOTYPE_COLUMN] };
    names.extend(outcomes.iter().map(ToString::to_string));
    names.push(WEIGHT_COLUMN.to_string());
    let mut requested = names.clone();
    if !present.iter().any(|column| column == WEIGHT_COLUMN) {
        requested.pop();
    }
    let read = load_dataset_projected(path, &requested)?;
    read.validate_fit_boundary(&requested.iter().cloned().collect())?;
    let data = in_order(&read, &names, covariates)?;

    let rows = data.values.nrows();
    if rows < MINIMUM_TRAINING_ROWS {
        return Err(TableError::Refused(format!(
            "training needs at least {MINIMUM_TRAINING_ROWS} rows; the table has {rows}"
        )));
    }
    check_sex(&data)?;
    for (name, values) in measurements(&data, covariates) {
        check_plink_missing(name, values)?;
    }
    let weights = column(&data, WEIGHT_COLUMN);
    refuse_row(rows, |row| weights[row] < 0.0, "'weights' is negative")?;
    if weights.sum() <= 0.0 {
        return Err(TableError::Refused("every weight is 0".to_string()));
    }
    let family = if survival {
        check_ages(&data)?;
        let [target, competing] =
            [EVENT_COLUMN, COMPETING_EVENT_COLUMN].map(|name| column(&data, name));
        let is_flag = |value: f64| value == 0.0 || value == 1.0;
        refuse_row(
            rows,
            |row| !is_flag(target[row]) || !is_flag(competing[row]),
            "'event_target' and 'event_competing' must be 0 or 1",
        )?;
        refuse_row(
            rows,
            |row| target[row] + competing[row] > 1.0,
            "'event_target' and 'event_competing' both mark an event; only the first one counts",
        )?;
        ModelFamily::Survival
    } else {
        let phenotype = column(&data, PHENOTYPE_COLUMN);
        check_plink_missing(PHENOTYPE_COLUMN, phenotype)?;
        ModelFamily::Gam(link_of(phenotype)?)
    };
    let ignored = present
        .into_iter()
        .filter(|name| name != SAMPLE_ID_COLUMN && !names.contains(name))
        .collect();
    Ok(TrainingTable { data, family, num_pcs, covariates: covariates.to_vec(), ignored })
}

pub fn load_prediction_table(path: &str, model: &TrainedModel) -> Result<PredictionTable, TableError> {
    let path = Path::new(path);
    let present = column_names(path)?;
    check_spelling(&present, &model.config.covariates, false)?;
    let trained_on = model.read_first();
    let mut schema = trained_on.data_schema.clone().ok_or_else(|| {
        TableError::Refused("the model does not name its predictors; train it again".to_string())
    })?;
    let survival = matches!(model.config.model_family, ModelFamily::Survival);
    if survival {
        schema.columns.extend([AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN].map(number));
    }
    let names: Vec<String> = schema.columns.iter().map(|column| column.name.clone()).collect();
    let read =
        load_datasetwith_schema_projected(path, &schema, UnseenCategoryPolicy::Error, &names)?;
    let data = in_order(&read, &names, &model.config.covariates)?;
    if data.values.nrows() == 0 {
        return Err(TableError::Refused("the table has no rows".to_string()));
    }
    check_sex(&data)?;
    if survival {
        check_ages(&data)?;
    }
    // One row cannot tell a missing value from a real -9, so here it only gets the warning.
    for (name, values) in measurements(&data, &model.config.covariates) {
        warn_of_plink_missing(name, values);
    }
    let beyond = beyond_training(&data, trained_on.training_feature_ranges.as_deref().unwrap_or_default());
    if !beyond.is_empty() {
        log::warn!(
            "some of the {} rows lie outside the training range, where the model only continues its \
             trend: {}",
            data.values.nrows(),
            beyond.join(", ")
        );
    }
    // Predictions are joined back to people by identifier, and a row number is none.
    let mut named = (0..present.len()).filter(|&index| present[index] == SAMPLE_ID_COLUMN);
    let (Some(index), None) = (named.next(), named.next()) else {
        return Err(TableError::Refused("the table needs one column 'sample_id'".to_string()));
    };
    let sample_ids = column_text(path, index)?;
    if sample_ids.len() != data.values.nrows() {
        return Err(TableError::Refused("the table changed while it was read".to_string()));
    }
    refuse_row(sample_ids.len(), |row| sample_ids[row].is_empty(), "'sample_id' is empty")?;
    Ok(PredictionTable { sample_ids, data })
}

/// A table opened for what gam does not give: its column names, and a column's cells as text.
enum Opened {
    Delimited(csv::Reader<File>),
    Parquet(SerializedFileReader<File>),
}

fn unreadable(path: &Path, error: impl Display) -> TableError {
    TableError::Refused(format!("cannot read '{}': {error}", path.display()))
}

/// Tells the formats apart by the file's extension, as gam does. gam refuses an extension it does
/// not know.
fn open(path: &Path) -> Result<Opened, TableError> {
    let file = File::open(path).map_err(|error| unreadable(path, error))?;
    let extension = path.extension().map(|text| text.to_string_lossy().to_ascii_lowercase());
    match extension.as_deref() {
        Some("parquet" | "pq" | "pqt") => SerializedFileReader::new(file)
            .map(Opened::Parquet)
            .map_err(|error| unreadable(path, error)),
        other => {
            let delimiter = if other == Some("csv") { b',' } else { b'\t' };
            Ok(Opened::Delimited(csv::ReaderBuilder::new().delimiter(delimiter).from_reader(file)))
        }
    }
}

/// The identifiers in the table's column `index`, exactly as written; a missing one is empty.
fn column_text(path: &Path, index: usize) -> Result<Vec<String>, TableError> {
    match open(path)? {
        Opened::Delimited(reader) => reader
            .into_records()
            .map(|record| {
                let record = record.map_err(|error| unreadable(path, error))?;
                Ok(record[index].trim().to_string())
            })
            .collect(),
        Opened::Parquet(reader) => {
            let root = reader.metadata().file_metadata().schema();
            let only = Type::group_type_builder(root.name())
                .with_fields(vec![root.get_fields()[index].clone()])
                .build()
                .map_err(|error| unreadable(path, error))?;
            let rows = reader.get_row_iter(Some(only)).map_err(|error| unreadable(path, error))?;
            rows.map(|row| {
                let row = row.map_err(|error| unreadable(path, error))?;
                Ok(match row.get_column_iter().next() {
                    None | Some((_, Field::Null)) => String::new(),
                    Some((_, Field::Str(text))) => text.trim().to_string(),
                    // A column of whole numbers with a gap in it is often stored as floats.
                    Some((_, Field::Double(number))) if number.is_nan() => String::new(),
                    Some((_, Field::Double(number))) => number.to_string(),
                    Some((_, whole @ (Field::Byte(_) | Field::Short(_) | Field::Int(_) | Field::Long(_)))) => {
                        whole.to_string()
                    }
                    Some((_, whole @ (Field::UByte(_) | Field::UShort(_) | Field::UInt(_) | Field::ULong(_)))) => {
                        whole.to_string()
                    }
                    Some((name, _)) => {
                        let reason = format!("'{name}' must hold text or whole numbers");
                        return Err(TableError::Refused(reason));
                    }
                })
            })
            .collect()
        }
    }
}

fn column_names(path: &Path) -> Result<Vec<String>, TableError> {
    Ok(match open(path)? {
        Opened::Delimited(mut reader) => {
            let header = reader.headers().map_err(|error| unreadable(path, error))?;
            header.iter().map(|name| name.trim().to_string()).collect()
        }
        Opened::Parquet(reader) => {
            let root = reader.metadata().file_metadata().schema();
            root.get_fields().iter().map(|field| field.name().to_string()).collect()
        }
    })
}

/// Refuses a table with a [`MISSPELT`] column, unless the user named it as a covariate. Prediction
/// reads no weights, so it has none to miss.
fn check_spelling(
    present: &[String],
    covariates: &[String],
    training: bool,
) -> Result<(), TableError> {
    for (other, name) in MISSPELT {
        let is_weight = name == WEIGHT_COLUMN;
        if present.iter().any(|column| column == name) || is_weight && !training {
            continue;
        }
        let found = present
            .iter()
            .find(|column| column.eq_ignore_ascii_case(other) && !covariates.contains(column));
        if let Some(found) = found {
            let doubt = if is_weight { " if it weights the rows, and to another name if not" } else { "" };
            return Err(TableError::Refused(format!("rename the column '{found}' to '{name}'{doubt}")));
        }
    }
    Ok(())
}

pub(super) fn number(name: &str) -> SchemaColumn {
    SchemaColumn { name: name.to_string(), kind: ColumnKindTag::Continuous, levels: Vec::new() }
}

/// `read`'s columns in the order of `names`, with ones for the one it may lack, the weights. A
/// covariate keeps the kind gam found; every other column is a number, and text in it is refused.
fn in_order(
    read: &EncodedDataset,
    names: &[String],
    covariates: &[String],
) -> Result<EncodedDataset, TableError> {
    let mut values = Array2::ones((read.values.nrows(), names.len()));
    let mut columns: Vec<SchemaColumn> = names.iter().map(|name| number(name)).collect();
    for (found, from) in read.schema.columns.iter().zip(read.values.columns()) {
        let Some(index) = names.iter().position(|name| *name == found.name) else { continue };
        values.column_mut(index).assign(&from);
        if covariates.contains(&found.name) {
            check_labels(found, from)?;
            columns[index] = found.clone();
        } else if found.kind == ColumnKindTag::Categorical {
            return Err(TableError::Refused(format!("'{}' holds text, not numbers", found.name)));
        }
    }
    Ok(EncodedDataset {
        headers: names.to_vec(),
        values,
        column_kinds: columns.iter().map(|column| column.kind).collect(),
        schema: DataSchema { columns },
    })
}

/// gam makes a column with any text in it a set of labels, its numbers and missing cells included.
/// One stray cell would then turn an age into thousands of labels, and `NA` would be a place.
fn check_labels(covariate: &SchemaColumn, codes: ArrayView1<f64>) -> Result<(), TableError> {
    let SchemaColumn { name, levels, .. } = covariate;
    let refuse_label = |wrong: &dyn Fn(&str) -> bool, reason: String| {
        let code = levels.iter().position(|label| wrong(label));
        code.map_or(Ok(()), |code| refuse_row(codes.len(), |row| codes[row] == code as f64, &reason))
    };
    let is_missing =
        |label: &str| ["NA", "N/A", "NULL", "NAN", "."].contains(&label.to_uppercase().as_str());
    let is_number = |label: &str| label.parse::<f64>().is_ok();
    refuse_label(&is_missing, format!("'{name}' is missing"))?;
    if levels.iter().any(|label| is_number(label)) {
        let reason = format!("'{name}' holds text here and numbers elsewhere");
        refuse_label(&|label| !is_number(label), reason)?;
    }
    Ok(())
}

/// Refuses the table at its first row that is `wrong`.
fn refuse_row(rows: usize, wrong: impl Fn(usize) -> bool, reason: &str) -> Result<(), TableError> {
    (0..rows)
        .find(|&row| wrong(row))
        .map_or(Ok(()), |row| Err(TableError::Refused(format!("row {}: {reason}", row + 1))))
}

/// `sex` enters every fit linearly. So a 1/2 coding would be predicted as one dose more than a 0/1 fit
/// gave it, and a 0 for unknown beside 1/2 would be a third dose.
fn check_sex(data: &EncodedDataset) -> Result<(), TableError> {
    let sex = column(data, SEX_COLUMN);
    refuse_row(
        sex.len(),
        |row| sex[row] != 0.0 && sex[row] != 1.0,
        "'sex' must be 0 or 1. Recode 1/2 (PLINK) as 0/1, and drop rows of unknown sex",
    )
}

fn check_ages(data: &EncodedDataset) -> Result<(), TableError> {
    let [entry, exit] = [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN].map(|name| column(data, name));
    refuse_row(entry.len(), |row| entry[row] >= exit[row], "'age_exit' must be above 'age_entry'")
}

/// The covariates that enter as numbers, not as labels or as 0/1.
fn measurements<'a>(
    data: &'a EncodedDataset,
    covariates: &'a [String],
) -> impl Iterator<Item = (&'a str, ArrayView1<'a, f64>)> {
    data.schema
        .columns
        .iter()
        .filter(|column| {
            column.kind == ColumnKindTag::Continuous && covariates.contains(&column.name)
        })
        .map(|found| (found.name.as_str(), column(data, &found.name)))
}

/// The columns with numbers outside their training range, and how many rows hold one.
fn beyond_training(data: &EncodedDataset, ranges: &[(f64, f64)]) -> Vec<String> {
    let columns = data.schema.columns.iter().zip(data.values.columns()).zip(ranges);
    columns
        .filter(|((column, _), _)| column.kind == ColumnKindTag::Continuous)
        .filter_map(|((column, values), (low, high))| {
            let rows = values.iter().filter(|&value| value < low || value > high).count();
            (rows > 0).then(|| format!("'{}' in {rows} rows (trained on {low} to {high})", column.name))
        })
        .collect()
}

fn warn_of_plink_missing(name: &str, values: ArrayView1<f64>) {
    let coded = values.iter().filter(|&&value| value == -9.0).count();
    if coded > 0 {
        log::warn!("'{name}' is exactly -9 in {coded} rows, PLINK's code for missing");
    }
}

/// PLINK writes a missing value as -9. Among 0, 1 and 2 it can mean nothing else, and it would make
/// a 0/1 column continuous. Among measurements it may be one, so there it only gets a warning.
fn check_plink_missing(name: &str, values: ArrayView1<f64>) -> Result<(), TableError> {
    if values.iter().all(|value| [-9.0, 0.0, 1.0, 2.0].contains(value)) {
        let reason = format!(
            "'{name}' is -9, PLINK's code for missing. Drop these rows and code the rest 0/1"
        );
        return refuse_row(values.len(), |row| values[row] == -9.0, &reason);
    }
    warn_of_plink_missing(name, values);
    Ok(())
}

/// Binary (the probit marginal-slope fit) exactly when the phenotype takes the values 0 and 1, and
/// continuous (the Gaussian location-scale fit) from three values up. Any other pair is a binary
/// trait in another coding, which must not be fitted as a continuous one.
fn link_of(phenotype: ArrayView1<f64>) -> Result<LinkFunction, TableError> {
    let mut distinct: Vec<f64> = Vec::with_capacity(3);
    for &value in phenotype {
        if !distinct.contains(&value) {
            distinct.push(value);
            if distinct.len() > 2 {
                return Ok(LinkFunction::Identity);
            }
        }
    }
    distinct.sort_by(f64::total_cmp);
    match distinct[..] {
        [low, high] if low == 0.0 && high == 1.0 => Ok(LinkFunction::Probit),
        [low, high] => Err(TableError::Refused(format!(
            "'phenotype' holds only {low} and {high}. Code a binary phenotype 0/1"
        ))),
        _ => Err(TableError::Refused("'phenotype' is the same in every row".to_string())),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Named columns, each with its cells as text.
    pub(crate) type Columns = Vec<(&'static str, Vec<String>)>;

    pub(crate) fn cells<T: ToString>(rows: usize, cell: impl Fn(usize) -> T) -> Vec<String> {
        (0..rows).map(|row| cell(row).to_string()).collect()
    }

    pub(crate) fn write_tsv(columns: &Columns) -> NamedTempFile {
        let mut file = tempfile::Builder::new().suffix(".tsv").tempfile().expect("a file");
        let names: Vec<&str> = columns.iter().map(|column| column.0).collect();
        writeln!(file, "{}", names.join("\t")).expect("write the header");
        for row in 0..columns[0].1.len() {
            let line: Vec<&str> = columns.iter().map(|column| column.1[row].as_str()).collect();
            writeln!(file, "{}", line.join("\t")).expect("write a row");
        }
        file
    }

    pub(crate) fn train_on(
        columns: &Columns,
        survival: bool,
        num_pcs: usize,
        covariates: &[&str],
    ) -> Result<TrainingTable, TableError> {
        let file = write_tsv(columns);
        let covariates: Vec<String> = covariates.iter().map(ToString::to_string).collect();
        load_training_table(file.path().to_str().expect("a path"), survival, num_pcs, &covariates)
    }

    fn binary() -> Columns {
        vec![
            ("PC2", cells(24, |row| 2.0 + row as f64)),
            ("phenotype", cells(24, |row| row % 2)),
            ("sample_id", cells(24, |row| format!("{row:04}"))),
            ("score", cells(24, |row| row as f64 / 8.0)),
            ("sex", cells(24, |row| row / 12)),
            ("PC1", cells(24, |row| 1.0 + row as f64)),
            ("site", cells(24, |row| ["north", "south", "east"][row % 3])),
            ("age", cells(24, |row| 40 + row)),
            ("smoker", cells(24, |row| row % 2)),
        ]
    }

    fn survival() -> Columns {
        vec![
            ("age_entry", cells(24, |row| 40 + row)),
            ("age_exit", cells(24, |row| 50 + row)),
            ("event_target", cells(24, |row| u8::from(row % 3 == 0))),
            ("event_competing", cells(24, |row| u8::from(row % 3 == 1))),
            ("score", cells(24, |row| row as f64 / 8.0)),
            ("sex", cells(24, |row| row % 2)),
        ]
    }

    fn with(mut columns: Columns, name: &'static str, cells: Vec<String>) -> Columns {
        columns.retain(|column| column.0 != name);
        columns.push((name, cells));
        columns
    }

    #[test]
    fn a_training_table_is_read_in_the_models_order_whatever_the_files() {
        let table = train_on(&binary(), false, 2, &["site", "age", "smoker"]).expect("a table");
        assert_eq!(
            table.data.headers,
            ["score", "sex", "PC1", "PC2", "site", "age", "smoker", "phenotype", "weights"]
        );
        assert!(matches!(table.family, ModelFamily::Gam(LinkFunction::Probit)));
        assert_eq!(column(&table.data, "PC1")[3], 4.0);
        assert_eq!(column(&table.data, "PC2")[3], 5.0);
        assert!(column(&table.data, "weights").iter().all(|&weight| weight == 1.0));
        // Only a covariate has the kind its cells suggest: `sex` holds 0 and 1 too.
        use ColumnKindTag::{Binary, Categorical, Continuous};
        assert_eq!(table.data.column_kinds[..7], [Continuous, Continuous, Continuous, Continuous, Categorical, Continuous, Binary]);
        assert_eq!(table.data.schema.columns[4].levels, ["east", "north", "south"]);
        assert_eq!(
            table.covariate_roles(),
            ["site: 3 labels", "age: smooth", "smoker: linear, 0 or 1"]
        );

        let table = train_on(&binary(), false, 1, &[]).expect("a table");
        assert_eq!(table.ignored, ["PC2", "site", "age", "smoker"]);
        let weighted = with(binary(), "weights", cells(24, |row| row));
        let table = train_on(&weighted, false, 0, &[]).expect("a weighted table");
        assert_eq!(column(&table.data, "weights")[5], 5.0);
    }

    #[test]
    fn numbers_outside_their_training_range_are_counted_by_column() {
        let table = train_on(&binary(), false, 1, &["site", "age"]).expect("a table");
        let mut ranges = table.data.feature_ranges();
        assert!(beyond_training(&table.data, &ranges).is_empty());
        // A model of one sex, and one of ages 42 to 60. A label has no range.
        (ranges[1], ranges[3], ranges[4]) = ((0.0, 0.0), (5.0, 5.0), (42.0, 60.0));
        assert_eq!(
            beyond_training(&table.data, &ranges),
            ["'sex' in 12 rows (trained on 0 to 0)", "'age' in 5 rows (trained on 42 to 60)"]
        );
    }

    #[test]
    fn a_table_that_would_be_misread_is_refused_by_column_and_row() {
        let at = |bad: usize, wrong: &'static str, right: &'static str| {
            cells(24, move |row| if row == bad { wrong } else { right })
        };
        let refusals: [(Columns, bool, &str); 16] = [
            (with(binary(), "score", at(6, "NaN", "1")), false, "score"),
            (with(binary(), "PC1", at(6, "NA", "1.5")), false, "PC1"),
            (with(binary(), "score", at(6, "high", "1")), false, "'score' holds text"),
            (with(binary(), "sex", at(6, "2", "1")), false, "row 7: 'sex' must be 0 or 1"),
            (with(binary(), "phenotype", cells(24, |row| 1 + row % 2)), false, "holds only 1 and 2"),
            (with(binary(), "phenotype", cells(24, |_| 0)), false, "the same in every row"),
            (with(binary(), "weights", at(6, "-1", "1")), false, "row 7: 'weights' is negative"),
            (with(binary(), "weights", cells(24, |_| 0)), false, "every weight is 0"),
            (with(binary(), "phenotype", cells(24, |row| [0, 1, -9][row % 3])), false, "row 3: 'phenotype' is -9"),
            (with(binary(), "sample_weight", cells(24, |_| 2)), false, "rename the column 'sample_weight' to 'weights'"),
            (with(binary(), "Weights", cells(24, |_| 2)), false, "rename the column 'Weights' to 'weights'"),
            (binary(), true, "age_entry"),
            (with(survival(), "sex", at(6, "2", "1")), true, "row 7: 'sex' must be 0 or 1"),
            (with(survival(), "age_exit", at(0, "40", "90")), true, "row 1: 'age_exit' must be"),
            (with(survival(), "event_target", at(6, "0.5", "0")), true, "row 7: 'event_target' and"),
            (with(survival(), "event_target", cells(24, |_| 1)), true, "row 2: 'event_target' and 'event_competing' both"),
        ];
        for (columns, survival, reason) in refusals {
            let error = train_on(&columns, survival, 0, &["PC1"][..usize::from(reason == "PC1")])
                .expect_err(reason)
                .to_string();
            assert!(error.contains(reason), "expected '{reason}' in '{error}'");
        }
        let few: Columns = binary().into_iter().map(|(name, cells)| (name, cells[..19].to_vec())).collect();
        let error = train_on(&few, false, 0, &[]).expect_err("19 rows").to_string();
        assert!(error.contains("at least 20 rows; the table has 19"), "{error}");
        for (cell, reason) in [("na", "row 7: 'site' is missing"), (".", "row 7: 'site' is missing"), ("4", "row 1: 'site' holds text here and numbers")] {
            let site = cells(24, |row| if row == 6 { cell } else { "north" });
            let error = train_on(&with(binary(), "site", site), false, 0, &["site"]).expect_err(reason);
            assert!(error.to_string().contains(reason), "{error}");
        }
        let smoker = with(binary(), "smoker", cells(24, |row| [0, 1, -9][row % 3]));
        let error = train_on(&smoker, false, 0, &["smoker"]).expect_err("-9 among 0 and 1");
        assert!(error.to_string().contains("row 3: 'smoker' is -9"), "{error}");
        let height = with(binary(), "age", cells(24, |row| if row == 6 { -9 } else { 150 + row as i32 }));
        train_on(&height, false, 0, &["age"]).expect("a measurement of -9 only gets a warning");
        let age = cells(24, |row| if row == 6 { "unknown".to_string() } else { (40 + row).to_string() });
        let error = train_on(&with(binary(), "age", age), false, 0, &["age"]).expect_err("a stray cell");
        assert!(error.to_string().contains("row 7: 'age' holds text here and numbers"), "{error}");
        for covariate in ["score", "PC1", "phenotype", "weights", "age_entry", "a b", "2nd", "a:b", ""] {
            let error = train_on(&binary(), false, 2, &[covariate]).expect_err(covariate).to_string();
            assert!(error.contains("cannot be a covariate"), "{error}");
        }
        let body = with(binary(), "weight", cells(24, |row| 60 + row));
        train_on(&body, false, 0, &["weight"]).expect("a body weight that the user named");
        let error = train_on(&body, false, 0, &["age"]).expect_err("weight, unexplained").to_string();
        assert!(error.contains("to 'weights' if it weights the rows, and to another"), "{error}");
    }

    /// A Parquet table of the one column `sample_id`.
    fn parquet_ids<T: parquet::data_type::DataType>(column: &str, ids: &[T::T]) -> NamedTempFile {
        let schema = format!("message table {{ required {column}; }}");
        let schema = parquet::schema::parser::parse_message_type(&schema).expect("a schema");
        let file = tempfile::Builder::new().suffix(".parquet").tempfile().expect("a file");
        let output = file.reopen().expect("the file");
        let mut writer =
            parquet::file::writer::SerializedFileWriter::new(output, schema.into(), Default::default())
                .expect("a writer");
        let mut rows = writer.next_row_group().expect("a row group");
        let mut column = rows.next_column().expect("a column").expect("the column");
        column.typed::<T>().write_batch(ids, None, None).expect("the identifiers");
        column.close().expect("close the column");
        rows.close().expect("close the row group");
        writer.close().expect("close the file");
        file
    }

    #[test]
    fn identifiers_are_read_as_written() {
        use parquet::data_type::{BoolType, ByteArray, ByteArrayType, DoubleType, Int64Type};

        let ids = with(binary(), "sample_id", cells(24, |row| format!("0{row:03}")));
        let file = write_tsv(&ids);
        let names = column_names(file.path()).expect("the columns");
        let index = names.iter().position(|name| name == "sample_id").expect("identifiers");
        assert_eq!(column_text(file.path(), index).expect("identifiers")[7], "0007");

        // A float holds no odd number this large, so read as one the first two would be one person.
        let ids = [9_007_199_254_740_992, 9_007_199_254_740_993, 7];
        let file = parquet_ids::<Int64Type>("int64 sample_id", &ids);
        assert_eq!(column_names(file.path()).expect("the column"), ["sample_id"]);
        let read = |file: NamedTempFile| column_text(file.path(), 0);
        assert_eq!(read(file).expect("identifiers"), ids.map(|id| id.to_string()));
        let gap = parquet_ids::<DoubleType>("double sample_id", &[7.0, f64::NAN]);
        assert_eq!(read(gap).expect("identifiers"), ["7", ""]);
        let text = [ByteArray::from("007")];
        let marked = parquet_ids::<ByteArrayType>("binary sample_id (UTF8)", &text);
        assert_eq!(read(marked).expect("identifiers"), ["007"]);
        let bytes = parquet_ids::<ByteArrayType>("binary sample_id", &text);
        assert!(read(bytes).expect_err("bytes").to_string().contains("must hold text"));
        let flags = parquet_ids::<BoolType>("boolean sample_id", &[true]);
        assert!(read(flags).expect_err("flags").to_string().contains("must hold text"));
    }

    #[test]
    fn a_survival_table_is_recognised_by_its_outcomes() {
        let is_survival = |columns: &Columns| {
            let file = write_tsv(columns);
            has_survival_columns(file.path().to_str().expect("a path")).expect("the columns")
        };
        assert!(is_survival(&survival()) && !is_survival(&binary()));
        let table = train_on(&survival(), true, 0, &[]).expect("a survival table");
        assert!(matches!(table.family, ModelFamily::Survival));
        let continuous = with(binary(), "phenotype", cells(24, |row| row as f64 / 2.0));
        let table = train_on(&continuous, false, 0, &[]).expect("a continuous table");
        assert!(matches!(table.family, ModelFamily::Gam(LinkFunction::Identity)));
    }
}
