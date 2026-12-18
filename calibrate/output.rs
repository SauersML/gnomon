//! The prediction tables `gnomon infer` writes, one row per sample.

use std::fmt::Display;
use std::io::{self, Write};

use gam::probability::normal_cdf;

use crate::calibrate::construction::{AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN};
use crate::calibrate::model::{Prediction, SurvivalPrediction};
use crate::calibrate::table::{PredictionTable, column};

/// Columns of the binary table: the probit index at the fitted coefficients, the posterior mean of the
/// risk, and the index's 95% interval mapped to risks through `Φ`.
pub const BINARY_PREDICTION_HEADER: &str = "sample_id\tprobit_index\tstandard_error_probit_index\tprediction\tprobability_lower_95\tprobability_upper_95";

/// Columns of the continuous (Gaussian location-scale) table: the mean and its 95% interval, and the
/// trait's standard deviation around that mean.
pub const CONTINUOUS_PREDICTION_HEADER: &str = "sample_id\tprediction\tstandard_error_mean\tmean_lower_95\tmean_upper_95\tstandard_deviation";

/// Columns of the survival table: the risk of the target event between the row's two ages, for a person
/// event-free at the first. `absolute_risk` is it with the competing event in play, `NA` from a model
/// without a competing-event fit and in a row whose integral did not settle. `net_risk` is
/// `1 − exp(−ΔH)` of the target event's cause-specific hazard, the risk were the competing event unable
/// to occur. Both are `NA` in a row whose window leaves the training ages.
pub const SURVIVAL_PREDICTION_HEADER: &str = "sample_id\tage_entry\tage_exit\tabsolute_risk\tnet_risk";

const Z_975: f64 = 1.959964;

fn write_row(out: &mut impl Write, fields: &[&dyn Display]) -> io::Result<()> {
    for (index, field) in fields.iter().enumerate() {
        if index > 0 {
            write!(out, "\t")?;
        }
        write!(out, "{field}")?;
    }
    writeln!(out)
}

/// Writes the continuous prediction table when `prediction` has a standard deviation and the binary one
/// otherwise: one row per sample, in input order.
pub fn write_predictions(
    out: &mut impl Write,
    sample_ids: &[String],
    prediction: &Prediction,
) -> io::Result<()> {
    let header = match prediction.standard_deviation {
        Some(_) => CONTINUOUS_PREDICTION_HEADER,
        None => BINARY_PREDICTION_HEADER,
    };
    writeln!(out, "{header}")?;
    for (index, sample_id) in sample_ids.iter().enumerate() {
        let [eta, mean, se] =
            [&prediction.eta, &prediction.mean, &prediction.se_eta].map(|values| values[index]);
        let interval = |center: f64| (center - Z_975 * se, center + Z_975 * se);
        if let Some(deviations) = &prediction.standard_deviation {
            let (low, high) = interval(mean);
            write_row(out, &[sample_id, &mean, &se, &low, &high, &deviations[index]])?;
        } else {
            let (low, high) = interval(eta);
            write_row(out, &[sample_id, &eta, &se, &mean, &normal_cdf(low), &normal_cdf(high)])?;
        }
    }
    Ok(())
}

/// Writes the survival prediction table: one row per sample, under its
/// identifier, in input order.
pub fn write_survival_predictions(
    out: &mut impl Write,
    table: &PredictionTable,
    prediction: &SurvivalPrediction,
) -> io::Result<()> {
    writeln!(out, "{SURVIVAL_PREDICTION_HEADER}")?;
    let [age_entry, age_exit] =
        [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN].map(|name| column(&table.data, name));
    let columns = [prediction.absolute_risk.as_ref(), Some(&prediction.net_risk)];
    for (index, sample_id) in table.sample_ids.iter().enumerate() {
        write!(out, "{sample_id}\t{}\t{}", age_entry[index], age_exit[index])?;
        for values in columns {
            match values.map(|values| values[index]) {
                Some(value) if !value.is_nan() => write!(out, "\t{value}")?,
                _ => write!(out, "\tNA")?,
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_binary_table_maps_its_interval_through_phi_and_a_continuous_one_has_a_spread() {
        let (eta, se_eta) = (array![0.5, -1.25], array![0.1, 0.2]);
        let mean = array![0.7, 0.1];
        let mut prediction = Prediction {
            eta: eta.clone(),
            mean: mean.clone(),
            se_eta: se_eta.clone(),
            standard_deviation: None,
        };
        let rows = |prediction: &Prediction| -> (String, Vec<Vec<f64>>) {
            let mut text = Vec::new();
            write_predictions(&mut text, &["8".to_string(), "9".to_string()], prediction)
                .expect("write the table");
            let text = String::from_utf8(text).expect("utf-8");
            let (header, rows) = text.split_once('\n').expect("a header");
            let numbers = |row: &str| row.split('\t').map(|cell| cell.parse().expect("a number")).collect();
            (header.to_string(), rows.lines().map(numbers).collect())
        };
        let (header, binary) = rows(&prediction);
        assert_eq!(header, BINARY_PREDICTION_HEADER);
        prediction.standard_deviation = Some(array![1.5, 2.5]);
        let (header, continuous) = rows(&prediction);
        assert_eq!(header, CONTINUOUS_PREDICTION_HEADER);
        for (row, id) in [8.0, 9.0].into_iter().enumerate() {
            let (eta, mean, se) = (eta[row], mean[row], se_eta[row]);
            let [low, high] = [-Z_975, Z_975].map(|z| normal_cdf(eta + z * se));
            assert_eq!(binary[row], [id, eta, se, mean, low, high]);
            let [low, high] = [-Z_975, Z_975].map(|z| mean + z * se);
            assert_eq!(continuous[row], [id, mean, se, low, high, 1.5 + row as f64]);
        }
    }

    #[test]
    fn a_survival_table_keeps_identifiers_and_says_na_where_a_risk_is_missing() {
        use gam::data::{DataSchema, EncodedDataset};
        let table = PredictionTable {
            sample_ids: ["000123", "sample-A"].map(str::to_string).to_vec(),
            data: EncodedDataset {
                headers: [AGE_ENTRY_COLUMN, AGE_EXIT_COLUMN].map(str::to_string).to_vec(),
                values: array![[50.0, 60.0], [51.0, 61.0]],
                schema: DataSchema { columns: Vec::new() },
                column_kinds: Vec::new(),
            },
        };
        let mut prediction = SurvivalPrediction {
            absolute_risk: Some(array![f64::NAN, 0.1]),
            net_risk: array![0.1, 0.2],
        };
        let rows = |prediction: &SurvivalPrediction| -> Vec<Vec<String>> {
            let mut text = Vec::new();
            write_survival_predictions(&mut text, &table, prediction).expect("write the table");
            let text = String::from_utf8(text).expect("utf-8");
            text.lines().map(|line| line.split('\t').map(str::to_string).collect()).collect()
        };
        let written = rows(&prediction);
        assert_eq!(written[0], ["sample_id", "age_entry", "age_exit", "absolute_risk", "net_risk"]);
        assert_eq!(written[1], ["000123", "50", "60", "NA", "0.1"]);
        assert_eq!(written[2], ["sample-A", "51", "61", "0.1", "0.2"]);
        prediction.absolute_risk = None;
        assert!(rows(&prediction)[1..].iter().all(|row| row[3] == "NA" && row[4] != "NA"));
    }
}
