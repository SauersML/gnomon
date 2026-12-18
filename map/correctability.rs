//! How far principal components can correct a study design for one ancestry axis, by the rank-one
//! spike model of each class of markers.

use serde::{Deserialize, Serialize};
use std::path::Path;

pub const CORRECTABILITY_FORMULA_CONTRACT: &str = "rank_one_hudson_fst_independent_markers_v2";

#[derive(Debug, Clone, Deserialize)]
pub struct MarkerClassInput {
    pub name: String,
    /// How many independent markers the class is worth once linkage disequilibrium is taken into
    /// account. The raw number of SNPs is far larger and would promise a correction that PCs do not give.
    pub effective_independent_markers: f64,
    pub differentiation: f64,
    pub theoretical_pc_rank: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApplicationRiskInput {
    pub susceptibility: f64,
    pub expected_pgs_variants: f64,
    pub effect_sd: f64,
    pub directional_amplification: f64,
    pub count_inflation: f64,
    pub confounder: f64,
    pub critical_signal: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CorrectabilityInput {
    pub sample_size: f64,
    pub subgroup_size: f64,
    pub fitted_pcs: usize,
    pub marker_classes: Vec<MarkerClassInput>,
    pub application: Option<ApplicationRiskInput>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MarkerClassReport {
    pub name: String,
    pub aspect_ratio: f64,
    pub bbp_spike: f64,
    pub bbp_threshold: f64,
    pub margin: f64,
    pub detectable_by_sample_pca: bool,
    pub included_by_fitted_pcs: bool,
    pub minimum_pcs_to_include_axis: Option<usize>,
    pub no_pc_count_suffices: bool,
    /// Intrinsic sample/population eigenvector overlap in the rank-one model.
    /// This does not depend on how many PCs the analyst chooses to include.
    pub sample_pc_overlap_squared: f64,
    /// Fraction of the target axis actually removed by the requested PC set.
    /// This is zero when the relevant sample PC exists but is not included.
    pub removed_axis_fraction: f64,
    pub residual_axis_fraction: f64,
    pub matched_weight: f64,
    pub information: f64,
    pub residual_susceptibility: Option<f64>,
    pub standardized_bias: Option<f64>,
    pub critical_confounding: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorrectabilityReport {
    pub formula_contract: &'static str,
    pub sample_size: f64,
    pub subgroup_size: f64,
    pub fitted_pcs: usize,
    pub effective_subgroup_size: f64,
    pub total_frequency_information: f64,
    /// Optimal independent-class information index. This is not reported as a
    /// combined BBP overlap because the single-spike overlap theorem does not
    /// identify that quantity for heterogeneous marker classes.
    pub combined_information_index: f64,
    pub any_single_class_detectable: bool,
    pub marker_classes: Vec<MarkerClassReport>,
}

fn require(holds: bool, rule: &str) -> Result<(), String> {
    if holds { Ok(()) } else { Err(format!("invalid correctability input: {rule}")) }
}

fn positive(value: f64, name: &str) -> Result<(), String> {
    require(value.is_finite() && value > 0.0, &format!("{name} must be finite and positive"))
}

fn not_negative(value: f64, name: &str) -> Result<(), String> {
    require(value.is_finite() && value >= 0.0, &format!("{name} must be finite and nonnegative"))
}

fn validate(input: &CorrectabilityInput) -> Result<(), String> {
    positive(input.sample_size, "sample_size")?;
    positive(input.subgroup_size, "subgroup_size")?;
    require(input.subgroup_size < input.sample_size, "subgroup_size must be smaller than sample_size")?;
    let classes = &input.marker_classes;
    require(!classes.is_empty(), "marker_classes must contain at least one class")?;
    for class in classes {
        require(!class.name.trim().is_empty(), "marker class names must not be empty")?;
        positive(class.effective_independent_markers, "effective_independent_markers")?;
        not_negative(class.differentiation, "differentiation")?;
        require(class.differentiation <= 1.0, "differentiation must be on the Hudson F_ST scale in [0, 1]")?;
        require(class.theoretical_pc_rank > 0, "theoretical_pc_rank is one-based and must be positive")?;
    }
    require(
        classes.iter().any(|class| class.differentiation > 0.0),
        "at least one marker class must have positive differentiation",
    )?;
    if let Some(application) = &input.application {
        positive(application.susceptibility, "application.susceptibility")?;
        positive(application.expected_pgs_variants, "application.expected_pgs_variants")?;
        positive(application.effect_sd, "application.effect_sd")?;
        not_negative(application.directional_amplification, "application.directional_amplification")?;
        not_negative(application.count_inflation, "application.count_inflation")?;
        require(application.confounder.is_finite(), "application.confounder must be finite")?;
        positive(application.critical_signal, "application.critical_signal")?;
    }
    Ok(())
}

impl ApplicationRiskInput {
    /// The susceptibility that is left when this fraction of the axis is, the standardized bias it
    /// gives, and the confounder at which that bias is critical.
    fn risk(&self, residual_axis_fraction: f64) -> (f64, f64, f64) {
        let residual = self.susceptibility * residual_axis_fraction;
        let amplification = (1.0 + self.directional_amplification + self.count_inflation)
            / (1.0 + self.count_inflation).sqrt();
        let coefficient =
            self.expected_pgs_variants.sqrt() * residual.sqrt() / self.effect_sd * amplification;
        (residual, coefficient * self.confounder, self.critical_signal / coefficient)
    }
}

pub fn calculate(input: &CorrectabilityInput) -> Result<CorrectabilityReport, String> {
    validate(input)?;

    let effective_subgroup_size =
        input.subgroup_size * (input.sample_size - input.subgroup_size) / input.sample_size;
    let matched_weight =
        |class: &MarkerClassInput| class.effective_independent_markers * class.differentiation;
    let total_matched_weight: f64 = input.marker_classes.iter().map(matched_weight).sum();

    let report = |class: &MarkerClassInput| {
        let aspect_ratio = input.sample_size / class.effective_independent_markers;
        let bbp_threshold = aspect_ratio.sqrt();
        let bbp_spike = 4.0 * class.differentiation * effective_subgroup_size;
        let detectable = bbp_spike > bbp_threshold;
        let included = detectable && class.theoretical_pc_rank <= input.fitted_pcs;
        let overlap = if detectable {
            (1.0 - aspect_ratio / bbp_spike.powi(2)) / (1.0 + aspect_ratio / bbp_spike)
        } else {
            0.0
        };
        let removed = if included { overlap } else { 0.0 };
        let risk = input.application.as_ref().map(|application| application.risk(1.0 - removed));
        MarkerClassReport {
            name: class.name.clone(),
            aspect_ratio,
            bbp_spike,
            bbp_threshold,
            margin: bbp_spike - bbp_threshold,
            detectable_by_sample_pca: detectable,
            included_by_fitted_pcs: included,
            minimum_pcs_to_include_axis: detectable.then_some(class.theoretical_pc_rank),
            no_pc_count_suffices: !detectable,
            sample_pc_overlap_squared: overlap,
            removed_axis_fraction: removed,
            residual_axis_fraction: 1.0 - removed,
            matched_weight: matched_weight(class) / total_matched_weight,
            information: class.effective_independent_markers * class.differentiation.powi(2),
            residual_susceptibility: risk.map(|(residual, _, _)| residual),
            standardized_bias: risk.map(|(_, bias, _)| bias),
            critical_confounding: risk.map(|(_, _, confounder)| confounder),
        }
    };
    let marker_classes: Vec<_> = input.marker_classes.iter().map(report).collect();
    let total_frequency_information: f64 = marker_classes.iter().map(|class| class.information).sum();

    Ok(CorrectabilityReport {
        formula_contract: CORRECTABILITY_FORMULA_CONTRACT,
        sample_size: input.sample_size,
        subgroup_size: input.subgroup_size,
        fitted_pcs: input.fitted_pcs,
        effective_subgroup_size,
        total_frequency_information,
        combined_information_index: 4.0
            * effective_subgroup_size
            * (total_frequency_information / input.sample_size).sqrt(),
        any_single_class_detectable: marker_classes.iter().any(|class| class.detectable_by_sample_pca),
        marker_classes,
    })
}

pub fn calculate_json_file(path: &Path) -> Result<String, String> {
    let json = |error: serde_json::Error| format!("JSON error: {error}");
    let input = std::fs::read(path).map_err(|error| format!("I/O error: {error}"))?;
    let report = calculate(&serde_json::from_slice(&input).map_err(json)?)?;
    serde_json::to_string_pretty(&report).map_err(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A design without an application, its classes as name, markers, differentiation and PC rank.
    fn design(
        sample_size: f64,
        subgroup_size: f64,
        fitted_pcs: usize,
        classes: &[(&str, f64, f64, usize)],
    ) -> CorrectabilityInput {
        let class = |&(name, markers, differentiation, rank): &(&str, f64, f64, usize)| MarkerClassInput {
            name: name.to_owned(),
            effective_independent_markers: markers,
            differentiation,
            theoretical_pc_rank: rank,
        };
        CorrectabilityInput {
            sample_size,
            subgroup_size,
            fitted_pcs,
            marker_classes: classes.iter().map(class).collect(),
            application: None,
        }
    }

    #[test]
    fn distinguishes_subthreshold_common_from_detectable_rare_structure() {
        let classes = [("common", 100_000.0, 0.0001, 1), ("rare", 1_000_000.0, 0.001, 1)];
        let report = calculate(&design(400_000.0, 1_000.0, 40, &classes)).expect("valid design");
        let [common, rare] = &report.marker_classes[..] else { panic!("two classes") };
        assert!(!common.detectable_by_sample_pca);
        assert!(rare.detectable_by_sample_pca);
        assert!(rare.matched_weight > common.matched_weight);
    }

    #[test]
    fn residual_susceptibility_drives_critical_confounding() {
        let mut input = design(100_000.0, 1_000.0, 40, &[("common", 100_000.0, 0.0001, 1)]);
        input.application = Some(ApplicationRiskInput {
            susceptibility: 1e-5,
            expected_pgs_variants: 10_000.0,
            effect_sd: 0.1,
            directional_amplification: 2.0,
            count_inflation: 0.0,
            confounder: 0.5,
            critical_signal: 3.85,
        });

        let report = calculate(&input).expect("valid design");
        let class = &report.marker_classes[0];
        assert_eq!(class.residual_susceptibility, Some(1e-5));
        assert!(class.standardized_bias.expect("application output") > 0.0);
        assert!(class.critical_confounding.expect("application output") > 0.0);
    }

    #[test]
    fn balanced_contrast_and_overlap_match_the_rank_one_formulas() {
        let mut input = design(1_000.0, 500.0, 2, &[("channel", 4_000.0, 0.01, 3)]);
        let report = calculate(&input).expect("valid design");
        let class = &report.marker_classes[0];
        let expected_spike: f64 = 4.0 * 0.01 * 250.0;
        let expected_aspect_ratio: f64 = 1_000.0 / 4_000.0;

        assert_eq!(report.effective_subgroup_size, 250.0);
        assert_eq!(class.bbp_spike, expected_spike);
        assert_eq!(class.bbp_threshold, expected_aspect_ratio.sqrt());
        assert!(class.detectable_by_sample_pca);
        assert!(!class.included_by_fitted_pcs);
        assert_eq!(class.minimum_pcs_to_include_axis, Some(3));
        assert!(!class.no_pc_count_suffices);
        assert!(class.sample_pc_overlap_squared > 0.0);
        assert_eq!(class.removed_axis_fraction, 0.0);
        assert_eq!(class.residual_axis_fraction, 1.0);

        input.fitted_pcs = 3;
        let included = calculate(&input).expect("valid design");
        let class = &included.marker_classes[0];
        let expected_overlap = (1.0 - expected_aspect_ratio / expected_spike.powi(2))
            / (1.0 + expected_aspect_ratio / expected_spike);

        assert!((class.sample_pc_overlap_squared - expected_overlap).abs() < 1e-15);
        assert!((class.removed_axis_fraction - expected_overlap).abs() < 1e-15);
        assert!((class.residual_axis_fraction - (1.0 - expected_overlap)).abs() < 1e-15);
    }

    #[test]
    fn rejects_differentiation_outside_the_hudson_fst_scale() {
        let refused = calculate(&design(1_000.0, 100.0, 1, &[("invalid", 10_000.0, 1.01, 1)]));
        assert!(refused.expect_err("a refusal").contains("Hudson F_ST scale"));
    }
}
