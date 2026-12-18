//! How near to zero new people land on an axis, compared with the people it was fitted on.
//!
//! An axis is drawn through the fitted people, their noise included, so it follows some of that
//! noise, and their coordinates hold it. A new person's do not. With `C` the covariance between
//! the fitted people and `l` the eigenvalues of its noise alone, people who are alike apart from
//! their noise have on an axis of variance `λ` coordinates that are, new over fitted,
//!
//! ```text
//! ρ = 1 / mean over l of λ/(λ − l).
//! ```
//!
//! Of the noise eigenvalues only the mean `μ` and the mean square are needed: genotypes at many
//! variants give them the Marchenko–Pastur distribution, which the two fix. With `z = λ/μ` and `y`
//! the variance of `l/μ`, `ρ` is then the larger root of `z·ρ² − (z + y − 1)·ρ + y = 0`. An axis
//! with `z` up to `(1 + √y)²` is no larger than noise alone makes one, and has no such factor.

use super::model::HwePcaModel;

/// The factor on each axis of `model`, as [`expected_scales`] gives it. `None` for a model that was
/// read from a file, which does not say what its noise was like.
pub(super) fn new_person_scales(model: &HwePcaModel) -> Option<Vec<Option<f64>>> {
    let squares = model.squares_behind()?;
    Some(expected_scales(model.explained_variance(), model.total_variance(), squares, model.n_samples()))
}

/// The factor on each axis, or `None` on one that does not stand out of the noise.
///
/// `variances` are those of the axes, and `total` and `squares_behind` the sum of all eigenvalues of
/// the covariance between the `people`, and of the squares of those that belong to no axis.
fn expected_scales(
    variances: &[f64],
    total: f64,
    squares_behind: f64,
    people: usize,
) -> Vec<Option<f64>> {
    // One direction between the people has no variance, since genotypes are centred.
    let others = people.saturating_sub(1 + variances.len()) as f64;
    let mean = (total - variances.iter().sum::<f64>()) / others;
    // 0 at least, which a sum of squares that was estimated can miss.
    let spread = (squares_behind / others / (mean * mean) - 1.0).max(0.0);
    let edge = (1.0 + spread.sqrt()).powi(2);
    let scale = |variance: &f64| {
        let size = variance / mean;
        let sum = size + spread - 1.0;
        (size > edge).then(|| (sum + (sum * sum - 4.0 * spread * size).sqrt()) / (2.0 * size))
    };
    if others > 0.0 && mean > 0.0 {
        variances.iter().map(scale).collect()
    } else {
        vec![None; variances.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the spiked model, where the factor is known from the variance `spike` that an axis has
    /// in the population, in units of the noise's, and from how many variants there are per person.
    #[test]
    fn the_factor_is_that_of_the_spiked_model() {
        const PEOPLE: usize = 1_001;
        for variants_per_person in [0.5, 3.0, 40.0] {
            let least = 1.0 + f64::sqrt(variants_per_person);
            let spikes = [30.0 * least, 3.0 * least, 1.1 * least];
            // Noise eigenvalues have the mean 1 and the variance 1/variants_per_person.
            let variances = spikes.map(|spike| {
                spike * (spike - 1.0 + variants_per_person) / ((spike - 1.0) * variants_per_person)
            });
            let others = (PEOPLE - 1 - spikes.len()) as f64;
            let total = others + variances.iter().sum::<f64>();
            let squares_behind = others * (1.0 + 1.0 / variants_per_person);
            let found = expected_scales(&variances, total, squares_behind, PEOPLE);
            for (found, spike) in found.iter().zip(spikes) {
                let expected = (spike - 1.0) / (spike - 1.0 + variants_per_person);
                assert!((found.unwrap() - expected).abs() < 1e-9, "{found:?} for {expected}");
            }
        }
    }

    #[test]
    fn an_axis_within_the_noise_has_no_factor() {
        // The noise reaches from 0 to 4 where there are as many variants as people.
        let found = expected_scales(&[9.0, 3.9], 112.9, 200.0, 103);
        assert!(found[0].is_some() && found[1].is_none(), "{found:?}");
        // Every direction between three people is an axis, so nothing tells the noise.
        assert_eq!(expected_scales(&[2.0, 1.0], 3.0, 0.0, 3), [None, None]);
    }
}
