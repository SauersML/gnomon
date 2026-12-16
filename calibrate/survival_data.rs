use crate::calibrate::construction::SCORE_COLUMN;
use crate::calibrate::survival::{
    SurvivalError, SurvivalTrainingData, validate_survival_predictors, validate_survival_training,
};
use ndarray::{Array1, Array2};
use polars::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

/// Errors surfaced while reading or validating survival datasets.
#[derive(Debug, Error)]
pub enum SurvivalDataError {
    #[error("unsupported survival covariate '{0}'; accepted predictors are score, sex, and configured PCs")]
    UnsupportedCovariate(String),
    #[error("Error from the underlying Polars library: {0}")]
    Polars(#[from] PolarsError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("The required column '{0}' was not found in the input file.")]
    ColumnNotFound(String),
    #[error(
        "Column '{column_name}' could not be converted to the expected type '{expected_type}'. (Found type: {found_type})"
    )]
    ColumnWrongType {
        column_name: String,
        expected_type: &'static str,
        found_type: String,
    },
    #[error("Missing or null values were found in the column '{0}'.")]
    MissingValues(String),
    #[error("Validation error: {0}")]
    Validation(#[from] SurvivalError),
}

/// Bundle containing validated, frequency-weighted survival training data.
#[derive(Debug)]
pub struct SurvivalTrainingBundle {
    pub data: SurvivalTrainingData,
}

/// The rows of a prediction table: each person's identifier, age window and predictors.
#[derive(Debug)]
pub struct SurvivalPredictionData {
    /// Each row's identifier, from the required `sample_id` column exactly as written.
    pub sample_ids: Vec<String>,
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub pgs: Array1<f64>,
    pub sex: Array1<f64>,
    pub pcs: Array2<f64>,
}

/// The columns a prediction needs, and those only training reads. A prediction table may hold the
/// second kind; they are ignored.
const PREDICTION_COLUMNS: [&str; 5] = ["sample_id", "age_entry", "age_exit", SCORE_COLUMN, "sex"];
const TRAINING_COLUMNS: [&str; 3] = ["event_target", "event_competing", "sample_weight"];

/// Load and validate survival training data from a TSV or Parquet file.
pub fn load_survival_training_data(
    path: &str,
    num_pcs: usize,
) -> Result<SurvivalTrainingBundle, SurvivalDataError> {
    let (df, names) = read_survival_table(path)?;
    let age_entry = extract_f64_column(&df, &names, "age_entry")?;
    let sample_weight = if names.contains_key("sample_weight") {
        extract_f64_column(&df, &names, "sample_weight")?
    } else {
        Array1::ones(age_entry.len())
    };
    let data = SurvivalTrainingData {
        age_entry,
        age_exit: extract_f64_column(&df, &names, "age_exit")?,
        event_target: extract_event_column(&df, &names, "event_target")?,
        event_competing: extract_event_column(&df, &names, "event_competing")?,
        sample_weight,
        pgs: extract_f64_column(&df, &names, SCORE_COLUMN)?,
        sex: extract_f64_column(&df, &names, "sex")?,
        pcs: extract_pcs(&df, &names, num_pcs)?,
    };
    validate_survival_training(&data)?;
    Ok(SurvivalTrainingBundle { data })
}

/// Load the rows to predict from a TSV or Parquet file. Each row's risk is over its own
/// `(age_entry, age_exit]`, so no outcome is needed.
pub fn load_survival_prediction_data(
    path: &str,
    num_pcs: usize,
) -> Result<SurvivalPredictionData, SurvivalDataError> {
    let (df, names) = read_survival_table(path)?;
    let data = SurvivalPredictionData {
        sample_ids: extract_sample_ids(&df, &names)?,
        age_entry: extract_f64_column(&df, &names, "age_entry")?,
        age_exit: extract_f64_column(&df, &names, "age_exit")?,
        pgs: extract_f64_column(&df, &names, SCORE_COLUMN)?,
        sex: extract_f64_column(&df, &names, "sex")?,
        pcs: extract_pcs(&df, &names, num_pcs)?,
    };
    validate_survival_predictors(
        data.age_entry.view(),
        data.age_exit.view(),
        data.pgs.view(),
        data.sex.view(),
        data.pcs.view(),
    )?;
    Ok(data)
}

/// The table and its columns by lower-case name. A column that is no survival input is refused; the
/// table may hold more principal components than the model uses.
fn read_survival_table(
    path: &str,
) -> Result<(DataFrame, HashMap<String, String>), SurvivalDataError> {
    let df = read_tabular(path)?;
    let names = build_case_insensitive_map(df.get_column_names());
    for name in df.get_column_names() {
        let key = name.as_str().to_ascii_lowercase();
        let known = PREDICTION_COLUMNS.contains(&key.as_str())
            || TRAINING_COLUMNS.contains(&key.as_str())
            || key.strip_prefix("pc").is_some_and(|index| index.parse::<usize>().is_ok());
        if !known {
            return Err(SurvivalDataError::UnsupportedCovariate(name.to_string()));
        }
    }
    Ok((df, names))
}

fn extract_pcs(
    df: &DataFrame,
    names: &HashMap<String, String>,
    num_pcs: usize,
) -> Result<Array2<f64>, SurvivalDataError> {
    let mut pcs = Array2::zeros((df.height(), num_pcs));
    for (index, mut column) in pcs.columns_mut().into_iter().enumerate() {
        column.assign(&extract_f64_column(df, names, &format!("pc{}", index + 1))?);
    }
    Ok(pcs)
}

/// The rows' identifiers: the required `sample_id` column (any case) exactly as
/// written. Predictions are joined back to samples by it, and a row number is not an
/// identity.
fn extract_sample_ids(
    df: &DataFrame,
    name_map: &HashMap<String, String>,
) -> Result<Vec<String>, SurvivalDataError> {
    let Some(actual) = name_map.get("sample_id") else {
        return Err(SurvivalDataError::ColumnNotFound("sample_id".to_string()));
    };
    let column = df.column(actual)?.cast(&DataType::String)?;
    if column.null_count() > 0 {
        return Err(SurvivalDataError::MissingValues(actual.clone()));
    }
    Ok(column.str()?.into_no_null_iter().map(str::to_owned).collect())
}

/// The header fields of a tab-separated file.
fn tsv_header(path: &Path) -> Result<Vec<String>, SurvivalDataError> {
    use std::io::BufRead;
    let mut line = String::new();
    std::io::BufReader::new(File::open(path)?).read_line(&mut line)?;
    Ok(line.trim_end_matches(['\n', '\r']).split('\t').map(str::to_string).collect())
}

fn read_tabular(path: &str) -> Result<DataFrame, SurvivalDataError> {
    let path = Path::new(path);
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .as_deref()
    {
        Some("parquet") | Some("pq") => {
            let file = File::open(path)?;
            ParquetReader::new(file)
                .finish()
                .map_err(SurvivalDataError::from)
        }
        _ => {
            // Identifiers are read as text, so 000123 keeps its zeros.
            let mut schema = Schema::with_capacity(1);
            if let Some(name) =
                tsv_header(path)?.into_iter().find(|name| name.eq_ignore_ascii_case("sample_id"))
            {
                schema.with_column(name.into(), DataType::String);
            }
            let file = File::open(path)?;
            CsvReadOptions::default()
                .with_has_header(true)
                .with_schema_overwrite(Some(std::sync::Arc::new(schema)))
                .map_parse_options(|options| options.with_separator(b'\t'))
                .into_reader_with_file_handle(file)
                .finish()
                .map_err(SurvivalDataError::from)
        }
    }
}

pub fn has_survival_columns(path: &str) -> Result<bool, SurvivalDataError> {
    let df = read_tabular(path)?;
    let name_map = build_case_insensitive_map(df.get_column_names());
    Ok(name_map.contains_key("age_entry")
        && name_map.contains_key("age_exit")
        && name_map.contains_key("event_target")
        && name_map.contains_key("event_competing"))
}

fn build_case_insensitive_map<I, S>(names: I) -> HashMap<String, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut map = HashMap::new();
    for name in names {
        let original = name.as_ref().to_string();
        map.insert(original.to_ascii_lowercase(), original);
    }
    map
}

fn extract_f64_column(
    df: &DataFrame,
    map: &HashMap<String, String>,
    key: &str,
) -> Result<Array1<f64>, SurvivalDataError> {
    let actual = map
        .get(&key.to_ascii_lowercase())
        .ok_or_else(|| SurvivalDataError::ColumnNotFound(key.to_string()))?;
    let series = df
        .column(actual)
        .map_err(|_| SurvivalDataError::ColumnNotFound(actual.clone()))?;
    let dtype = series.dtype().clone();
    let series = if dtype != DataType::Float64 {
        series
            .cast(&DataType::Float64)
            .map_err(|_| SurvivalDataError::ColumnWrongType {
                column_name: actual.clone(),
                expected_type: "float",
                found_type: dtype.to_string(),
            })?
    } else {
        series.clone()
    };
    let values = series.f64().expect("casted to f64");
    if values.null_count() > 0 {
        return Err(SurvivalDataError::MissingValues(actual.clone()));
    }
    Ok(Array1::from_iter(values.into_no_null_iter()))
}

/// A 0/1 event indicator; any other value, fractions included, is refused.
fn extract_event_column(
    df: &DataFrame,
    map: &HashMap<String, String>,
    key: &str,
) -> Result<Array1<u8>, SurvivalDataError> {
    let values = extract_f64_column(df, map, key)?;
    if values.iter().any(|value| *value != 0.0 && *value != 1.0) {
        return Err(SurvivalError::InvalidEventFlag.into());
    }
    Ok(values.mapv(|value| value as u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{CsvWriter, DataFrame, ParquetWriter, SerWriter, Series};
    use tempfile::{Builder, NamedTempFile};

    fn sample_dataframe() -> DataFrame {
        DataFrame::new(vec![
            Series::new("sample_id".into(), vec!["a", "b", "c"]).into(),
            Series::new("age_entry".into(), vec![50.0, 60.0, 70.0]).into(),
            Series::new("age_exit".into(), vec![55.0, 65.0, 75.0]).into(),
            Series::new("event_target".into(), vec![1i32, 0, 0]).into(),
            Series::new("event_competing".into(), vec![0i32, 1, 0]).into(),
            Series::new("sample_weight".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new(SCORE_COLUMN.into(), vec![0.1, 0.2, 0.3]).into(),
            Series::new("sex".into(), vec![0.0, 1.0, 0.0]).into(),
            Series::new("pc1".into(), vec![0.5, 0.6, 0.7]).into(),
            Series::new("pc2".into(), vec![1.5, 1.6, 1.7]).into(),
        ])
        .expect("construct sample dataframe")
    }

    fn write_tsv(df: &DataFrame) -> NamedTempFile {
        let mut file = Builder::new().suffix(".tsv").tempfile().expect("tempfile");
        let mut writer = CsvWriter::new(file.as_file_mut()).with_separator(b'\t');
        let mut clone = df.clone();
        writer.finish(&mut clone).expect("write tsv");
        file
    }

    fn write_parquet(df: &DataFrame) -> NamedTempFile {
        let mut file = Builder::new()
            .suffix(".parquet")
            .tempfile()
            .expect("tempfile");
        let writer = ParquetWriter::new(file.as_file_mut());
        let mut clone = df.clone();
        writer.finish(&mut clone).expect("write parquet");
        file
    }

    #[test]
    fn training_loader_reads_tsv() {
        let df = sample_dataframe();
        let file = write_tsv(&df);
        let bundle = load_survival_training_data(file.path().to_str().unwrap(), 2)
            .expect("load training data");
        assert_eq!(bundle.data.age_entry.len(), 3);
        assert_eq!(bundle.data.sample_weight[1], 2.0);
        assert_eq!(bundle.data.pcs.ncols(), 2);
    }

    #[test]
    fn training_loader_defaults_weights() {
        let mut df = sample_dataframe();
        df.drop_in_place("sample_weight").unwrap();
        let file = write_tsv(&df);
        let bundle = load_survival_training_data(file.path().to_str().unwrap(), 2)
            .expect("load training data");
        assert!(
            bundle
                .data
                .sample_weight
                .iter()
                .all(|&w| (w - 1.0).abs() < 1e-12)
        );
    }

    #[test]
    fn prediction_loader_reads_parquet() {
        let df = sample_dataframe();
        let file = write_parquet(&df);
        let prediction = load_survival_prediction_data(file.path().to_str().unwrap(), 2)
            .expect("load prediction");
        assert_eq!(prediction.pgs.len(), 3);
        assert_eq!(prediction.age_exit.len(), 3);
    }

    #[test]
    fn a_prediction_table_needs_no_outcomes_and_may_hold_more_pcs() {
        let mut df = sample_dataframe();
        for outcome in TRAINING_COLUMNS {
            df.drop_in_place(outcome).expect("drop an outcome column");
        }
        let file = write_tsv(&df);
        let path = file.path().to_str().expect("path");
        let data = load_survival_prediction_data(path, 1).expect("load prediction");
        assert_eq!(data.pcs.column(0).to_vec(), [0.5, 0.6, 0.7]);
        assert_eq!(data.pcs.ncols(), 1);
        assert!(matches!(
            load_survival_training_data(path, 1),
            Err(SurvivalDataError::ColumnNotFound(name)) if name == "event_target"
        ));
    }

    #[test]
    fn sex_and_event_codes_outside_zero_one_are_refused() {
        let mut plink_sex = sample_dataframe();
        plink_sex.with_column(Series::new("sex".into(), vec![1i32, 2, 1])).expect("recode sex");
        let file = write_tsv(&plink_sex);
        let path = file.path().to_str().expect("path");
        let training = load_survival_training_data(path, 2).expect_err("1/2 sex coding");
        let prediction = load_survival_prediction_data(path, 2).expect_err("1/2 sex coding");
        for error in [training, prediction] {
            assert!(
                matches!(
                    error,
                    SurvivalDataError::Validation(SurvivalError::InvalidSexCoding { row: 2, value }) if value == 2.0
                ),
                "{error}"
            );
        }

        let mut fractional = sample_dataframe();
        fractional
            .with_column(Series::new("event_target".into(), vec![0.5, 0.0, 0.0]))
            .expect("replace the events");
        let file = write_tsv(&fractional);
        assert!(matches!(
            load_survival_training_data(file.path().to_str().expect("path"), 2),
            Err(SurvivalDataError::Validation(SurvivalError::InvalidEventFlag))
        ));
    }

    #[test]
    fn loaders_reject_extra_covariates_without_a_prediction_contract() {
        let mut df = sample_dataframe();
        df.with_column(Series::new("bmi".into(), vec![22.0, 23.5, 24.1])).expect("add unsupported covariate");
        let file = write_tsv(&df);
        let path = file.path().to_str().expect("path");
        assert!(matches!(load_survival_training_data(path, 2), Err(SurvivalDataError::UnsupportedCovariate(name)) if name == "bmi"));
        assert!(matches!(load_survival_prediction_data(path, 2), Err(SurvivalDataError::UnsupportedCovariate(name)) if name == "bmi"));
    }

    #[test]
    fn loader_rejects_conflicting_events() {
        let mut df = sample_dataframe();
        df.with_column(Series::new("event_target".into(), vec![1i32, 1, 0]))
            .unwrap();
        let file = write_tsv(&df);
        let err = load_survival_training_data(file.path().to_str().unwrap(), 2)
            .expect_err("conflicting events");
        match err {
            SurvivalDataError::Validation(SurvivalError::ConflictingEvents) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn survival_predictions_keep_each_rows_sample_id() {
        use crate::calibrate::model::SurvivalPrediction;
        use crate::calibrate::output::write_survival_predictions;

        let ids = ["000123", "sample-A", "9007199254740993"];
        let mut df = sample_dataframe();
        df.drop_in_place("sample_id").expect("drop the lower-case identifiers");
        df.with_column(Series::new("Sample_ID".into(), ids.to_vec())).expect("add identifiers");
        let file = write_tsv(&df);
        let data = load_survival_prediction_data(file.path().to_str().expect("path"), 2)
            .expect("load prediction data");
        assert_eq!(data.sample_ids, ids);

        let risks = Array1::from(vec![0.1, 0.2, 0.3]);
        let prediction = SurvivalPrediction {
            cumulative_hazard_entry: risks.clone(),
            cumulative_hazard_exit: risks.clone(),
            net_risk_entry: risks.clone(),
            net_risk_exit: risks.clone(),
            conditional_risk: risks.clone(),
            logit_risk: risks.clone(),
            logit_risk_se: None,
            absolute_risk: Some(risks),
        };
        let mut table = Vec::new();
        write_survival_predictions(&mut table, &data, &prediction).expect("write the table");
        let table = String::from_utf8(table).expect("utf-8");
        let written: Vec<&str> = table
            .lines()
            .skip(1)
            .map(|line| line.split('\t').next().unwrap_or(""))
            .collect();
        assert_eq!(written, ids);
        let header = table.lines().next().expect("header");
        assert!(header.contains("\tnet_risk_entry\tnet_risk_exit\t"), "{header}");
        assert!(header.ends_with("\tabsolute_risk"), "{header}");
        assert!(table.lines().nth(2).expect("a row").ends_with("\t0.2"), "{table}");
        let without = SurvivalPrediction { absolute_risk: None, ..prediction };
        let mut table = Vec::new();
        write_survival_predictions(&mut table, &data, &without).expect("write the table");
        let table = String::from_utf8(table).expect("utf-8");
        assert!(table.lines().skip(1).all(|line| line.ends_with("\tNA")), "{table}");

        let mut unnamed = sample_dataframe();
        unnamed.drop_in_place("sample_id").expect("drop the identifiers");
        let unnamed = write_tsv(&unnamed);
        assert!(matches!(
            load_survival_prediction_data(unnamed.path().to_str().expect("path"), 2),
            Err(SurvivalDataError::ColumnNotFound(column)) if column == "sample_id"
        ));
    }
}
