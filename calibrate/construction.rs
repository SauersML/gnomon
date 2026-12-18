//! Formula text and term specifications over the gnomon score / sex / PC
//! domain.
//!
//! gam owns basis construction, identifiability and persistence; this module
//! only names the columns and sizes the smooths. In a marginal-slope fit the
//! score is the latent coordinate (`z_column`), so it never appears among the
//! context terms of the marginal or slope formulas. The Gaussian location-scale
//! fit is requested directly, because gam's formula route refuses its link
//! wiggle, but its terms are gam's own term builder applied to the model's
//! formula text, so the fitted terms are exactly the saved formula's.

use crate::calibrate::model::{PcSmoothConfig, SmoothConfig};
use gam::data::{ColumnKindTag, EncodedDataset, SchemaColumn};
use gam::solver::fit_orchestration::WorkflowError;
use gam::terms::inference::formula_dsl::parse_formula;
use gam::terms::smooth::TermCollectionSpec;
use gam::terms::term_builder::build_termspec;

pub(crate) const SCORE_COLUMN: &str = "score";
pub(crate) const SEX_COLUMN: &str = "sex";
pub(crate) const PHENOTYPE_COLUMN: &str = "phenotype";
pub(crate) const WEIGHT_COLUMN: &str = "weights";
pub(crate) const AGE_ENTRY_COLUMN: &str = "age_entry";
pub(crate) const AGE_EXIT_COLUMN: &str = "age_exit";
pub(crate) const EVENT_COLUMN: &str = "event_target";
pub(crate) const COMPETING_EVENT_COLUMN: &str = "event_competing";

/// A Duchon smooth over `columns` with an explicit center count and gam's
/// default kernel.
fn duchon_smooth(columns: &[String], centers: usize) -> String {
    format!("s({}, bs=duchon, centers={centers})", columns.join(", "))
}

/// The Gaussian model's smooth of the score. Its center count is explicit
/// because the direct location-scale request takes term specifications, which
/// carry one; it is the user's `--pgs-centers`.
pub(crate) fn score_smooth(score_basis: &SmoothConfig) -> String {
    duchon_smooth(&[SCORE_COLUMN.to_string()], score_basis.num_centers)
}

pub(crate) fn pc_columns(num_pcs: usize) -> Vec<String> {
    (1..=num_pcs).map(|index| format!("PC{index}")).collect()
}

/// The joint Duchon smooth over `PC1..PCk` with `centers` centers; `None`
/// without PCs.
fn joint_pc_smooth(pcs: &PcSmoothConfig, centers: usize) -> Option<String> {
    (pcs.num_pcs > 0).then(|| duchon_smooth(&pc_columns(pcs.num_pcs), centers))
}

/// Each covariate's term: gam's default smooth of a continuous one, and the bare
/// column otherwise, which is linear for a 0/1 one and one effect per label for text.
pub(crate) fn covariate_terms(covariates: &[SchemaColumn]) -> Vec<String> {
    covariates
        .iter()
        .map(|SchemaColumn { name, kind, .. }| match kind {
            ColumnKindTag::Continuous => format!("s({name})"),
            ColumnKindTag::Binary | ColumnKindTag::Categorical => name.clone(),
        })
        .collect()
}

/// The context of a row: a penalized linear sex term, the joint smooth of the
/// principal components and the covariates' terms.
pub(crate) fn context_formula(pcs: &PcSmoothConfig, covariates: &[String]) -> String {
    std::iter::once(SEX_COLUMN.to_string())
        .chain(joint_pc_smooth(pcs, pcs.context_centers))
        .chain(covariates.iter().cloned())
        .collect::<Vec<_>>()
        .join(" + ")
}

/// The slope of the score: an intercept, the joint smooth of the principal
/// components and the covariates' terms. Without any of them it is constant.
pub(crate) fn slope_formula(pcs: &PcSmoothConfig, covariates: &[String]) -> String {
    std::iter::once("1".to_string())
        .chain(joint_pc_smooth(pcs, pcs.slope_centers))
        .chain(covariates.iter().cloned())
        .collect::<Vec<_>>()
        .join(" + ")
}

/// The right-hand side of the Gaussian location-scale model, shared by its mean
/// and log-scale channels: the score's smooth and the context.
pub(crate) fn gaussian_rhs(
    score_basis: &SmoothConfig,
    pcs: &PcSmoothConfig,
    covariates: &[String],
) -> String {
    format!("{} + {}", score_smooth(score_basis), context_formula(pcs, covariates))
}

/// The Gaussian location-scale channels' terms over `dataset`, built by gam's own
/// term builder from the right-hand side `rhs`, exactly as gam's formula route builds them
/// (no scale dimensions, no overrides: gam's defaults). One route, so the terms
/// fitted cannot drift from the saved formula (#2393).
pub(crate) fn gaussian_termspec(
    rhs: &str,
    dataset: &EncodedDataset,
) -> Result<TermCollectionSpec, WorkflowError> {
    let parsed = parse_formula(&format!("{PHENOTYPE_COLUMN} ~ {rhs}"))?;
    Ok(build_termspec(&parsed.terms, dataset, &dataset.column_map(), &mut Vec::new())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::model::{LinkFunction, ModelFamily};
    use gam::data::DataSchema;
    use gam::terms::basis::{DuchonOperatorPenaltySpec, MaternLengthScale};
    use gam::terms::smooth::{SmoothBasisSpec, build_term_collection_design};
    use ndarray::Array2;

    /// A predictor table in the model's order (score | sex | PC1..PCk).
    fn predictor_table(rows: usize, num_pcs: usize) -> EncodedDataset {
        let mut headers = vec![SCORE_COLUMN.to_string(), SEX_COLUMN.to_string()];
        headers.extend(pc_columns(num_pcs));
        let values = Array2::from_shape_fn((rows, headers.len()), |(row, column)| {
            if column == 1 {
                (row % 2) as f64
            } else {
                ((row * (column + 3) + 7 * column) as f64 * 0.618_033_988_749_895).fract() * 2.0 - 1.0
            }
        });
        EncodedDataset {
            schema: DataSchema {
                columns: headers
                    .iter()
                    .map(|name| SchemaColumn {
                        name: name.clone(),
                        kind: ColumnKindTag::Continuous,
                        levels: Vec::new(),
                    })
                    .collect(),
            },
            column_kinds: vec![ColumnKindTag::Continuous; headers.len()],
            headers,
            values,
        }
    }

    fn duchon_terms(
        terms: &TermCollectionSpec,
    ) -> Vec<(Vec<usize>, Option<MaternLengthScale>, f64, String)> {
        terms
            .smooth_terms
            .iter()
            .filter_map(|term| match &term.basis {
                SmoothBasisSpec::Duchon { feature_cols, spec, .. } => Some((
                    feature_cols.clone(),
                    spec.length_scale,
                    spec.power,
                    format!("{:?}", spec.operator_penalties),
                )),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn formulas_carry_one_joint_pc_smooth_and_keep_the_score_out_of_the_context() {
        let pcs = PcSmoothConfig::for_pcs(3);
        assert_eq!(
            context_formula(&pcs, &[]),
            "sex + s(PC1, PC2, PC3, bs=duchon, centers=5)"
        );
        assert_eq!(slope_formula(&pcs, &[]), "1 + s(PC1, PC2, PC3, bs=duchon, centers=5)");
        let sixteen = PcSmoothConfig::for_pcs(16);
        assert_eq!((sixteen.context_centers, sixteen.slope_centers), (24, 20));
        let continuous = ModelFamily::Gam(LinkFunction::Identity);
        let large = [(2, 20), (6, 40), (7, 45), (30, 45), (31, 47), (50, 75)].map(|(k, m)| (k, 270, m));
        let small = [(2, 60, 10), (6, 60, 10), (16, 60, 24), (6, 120, 20)];
        for (num_pcs, people, centers) in large.into_iter().chain(small) {
            let pcs = PcSmoothConfig::for_model(&continuous, num_pcs, people);
            assert_eq!(pcs.context_centers, centers, "{num_pcs} PCs, {people} people");
            pcs.validate().expect("more centers than the affine null space has columns");
        }
        for family in [ModelFamily::Gam(LinkFunction::Probit), ModelFamily::Survival] {
            assert_eq!(PcSmoothConfig::for_model(&family, 6, 270), PcSmoothConfig::for_pcs(6));
        }
        assert_eq!(context_formula(&PcSmoothConfig::for_pcs(0), &[]), "sex");
        assert_eq!(slope_formula(&PcSmoothConfig::for_pcs(0), &[]), "1");
        assert_eq!(score_smooth(&SmoothConfig { num_centers: 10 }), "s(score, bs=duchon, centers=10)");
        assert!(!context_formula(&pcs, &[]).contains(SCORE_COLUMN));
        let kinds = [ColumnKindTag::Continuous, ColumnKindTag::Binary, ColumnKindTag::Categorical];
        let covariates: Vec<SchemaColumn> = ["age.start", "smoker", "site"]
            .into_iter()
            .zip(kinds)
            .map(|(name, kind)| SchemaColumn { name: name.to_string(), kind, levels: Vec::new() })
            .collect();
        let terms = covariate_terms(&covariates);
        let none = PcSmoothConfig::for_pcs(0);
        assert_eq!(context_formula(&none, &terms), "sex + s(age.start) + smoker + site");
        assert_eq!(slope_formula(&none, &terms), "1 + s(age.start) + smoker + site");
    }

    /// The Gaussian terms are gam's formula route's: the score's and the joint PC
    /// smooth on gam's default kernel, with none of the collocated mass or tension
    /// penalties the formula route leaves off (#2393), and the linear sex term.
    #[test]
    fn gaussian_terms_are_the_formula_routes_terms() {
        let table = predictor_table(96, 2);
        let terms =
            gaussian_termspec(&gaussian_rhs(&SmoothConfig { num_centers: 5 }, &PcSmoothConfig::for_pcs(2), &[]), &table)
                .expect("gam builds the terms");
        let off = format!("{:?}", DuchonOperatorPenaltySpec::all_disabled());
        assert_eq!(
            duchon_terms(&terms),
            vec![(vec![0], None, 0.0, off.clone()), (vec![2, 3], None, 0.5, off)]
        );
        assert_eq!(terms.smooth_terms.len(), 2);
        assert_eq!(terms.linear_terms.len(), 1);
        assert_eq!(terms.linear_terms[0].feature_cols, [1]);
    }

    /// gam builds the joint smooth at its default kernel and the derived center
    /// counts for every PC count up to 16, in the context and in the slope.
    #[test]
    fn gam_builds_the_default_joint_pc_smooth_at_every_pc_count_to_sixteen() {
        for num_pcs in 1..=16 {
            let pcs = PcSmoothConfig::for_pcs(num_pcs);
            pcs.validate().expect("the derived configuration is valid");
            let table = predictor_table(96, num_pcs);
            let continuous = PcSmoothConfig::for_model(&ModelFamily::Gam(LinkFunction::Identity), num_pcs, 270);
            for centers in [pcs.context_centers, pcs.slope_centers, continuous.context_centers] {
                let rhs = gaussian_rhs(
                    &SmoothConfig { num_centers: 5 },
                    &PcSmoothConfig { context_centers: centers, ..pcs },
                    &[],
                );
                let terms = gaussian_termspec(&rhs, &table)
                .unwrap_or_else(|error| panic!("{num_pcs} PCs with {centers} centers: {error}"));
                build_term_collection_design(table.values.view(), &terms).unwrap_or_else(|error| {
                    panic!("{num_pcs} PCs with {centers} centers: {error}")
                });
            }
        }
    }

    #[test]
    fn a_joint_pc_smooth_gam_would_refuse_is_refused_by_name_first() {
        let pcs = PcSmoothConfig::for_pcs(16);
        let too_few = PcSmoothConfig { slope_centers: 17, ..pcs };
        let error = too_few.validate().expect_err("17 centers for 16 PCs");
        assert!(error.contains("slope has 17 centers for 16 PCs"), "{error}");
    }
}
