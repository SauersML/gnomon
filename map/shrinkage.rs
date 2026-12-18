//! Where on an axis a fitted person would lie had they not been in the fit.
//!
//! An axis is drawn through the fitted people, their noise included, so it follows some of that
//! noise, and their coordinates hold it. A new person's do not, and lie nearer to zero. How much
//! nearer depends on the person: genotypes of people from a more diverse population vary more
//! around what the axes say of them, and one noise for everybody misses that.
//!
//! With `λ` the variance of the axis and `G` the resolvent at `λ` of the noise between the fitted
//! people, the coordinate that person `i` would have as a new one is the fitted one times
//! `ρ = 1 / (λ·G_ii)`. Two numbers give it where the noise of different people is independent:
//! the person's own noise `n`, and `c`, the sum over all others of the squared covariance of their
//! noise with this person's, over `n`. That square is on average proportional to the noise of both
//! people, so `c` is the same for everybody. `ρ` is then the larger root of
//!
//! ```text
//! λ·ρ² − (λ + c − n)·ρ + c = 0.
//! ```
//!
//! Where the root is not real the axis is no larger than noise alone makes one, and its real part
//! is taken.

use faer::{Mat, MatRef};

/// The part of a person that the axes have to leave over for it to tell the person's noise.
const LEAST_ROOM: f64 = 1e-9;

/// The factor of each fitted person (row) on each axis (column).
///
/// `basis` holds the unit vectors of the axes over the people and `variances` the axes' variances.
/// `sample_variances` is the diagonal of the covariance between the people, and `squares_behind`
/// the sum of the squares of its eigenvalues that belong to no axis.
pub(super) fn new_person_factors(
    basis: MatRef<'_, f64>,
    variances: &[f64],
    sample_variances: &[f64],
    squares_behind: f64,
) -> Mat<f64> {
    let people = basis.nrows();
    let mut noise = Vec::with_capacity(people);
    let (mut sum, mut sum_of_squares) = (0.0, 0.0);
    for (person, &variance) in sample_variances.iter().enumerate() {
        // One direction between the people has no variance, since genotypes are centred.
        let mut room = 1.0 - 1.0 / people as f64;
        let mut left = variance;
        for (axis, along) in variances.iter().enumerate() {
            let share = basis[(person, axis)].powi(2);
            room -= share;
            left -= along * share;
        }
        // Without room the axes hold all there is of the person. Nothing tells their noise then,
        // and at 0 they stay where they are.
        let own = if room > LEAST_ROOM { (left / room).max(0.0) } else { 0.0 };
        sum += room * own;
        sum_of_squares += room * own * own;
        noise.push(own);
    }
    // 0 at least, which a sum of squares that was estimated can miss.
    let shared = if sum > 0.0 { ((squares_behind - sum_of_squares) / sum).max(0.0) } else { 0.0 };
    Mat::from_fn(people, variances.len(), |person, axis| {
        factor(variances[axis], noise[person], shared)
    })
}

/// The larger root in the module's text, or its real part. Deep inside the noise that can pass 1,
/// but nobody lies further out for not having been in the fit.
fn factor(variance: f64, noise: f64, shared: f64) -> f64 {
    let sum = variance + shared - noise;
    let root = (sum * sum - 4.0 * shared * variance).max(0.0).sqrt();
    ((sum + root) / (2.0 * variance)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PEOPLE: usize = 1_001;

    /// Axes on which everybody lies equally far out, and the diagonal that goes with `noise`.
    fn even_axes(variances: &[f64], noise: impl Fn(usize) -> f64) -> (Mat<f64>, Vec<f64>, f64) {
        let share = 1.0 / PEOPLE as f64;
        let room = 1.0 - share * (1 + variances.len()) as f64;
        let along = share * variances.iter().sum::<f64>();
        let basis = Mat::from_fn(PEOPLE, variances.len(), |_, _| share.sqrt());
        (basis, (0..PEOPLE).map(|person| along + room * noise(person)).collect(), room)
    }

    /// Against the spiked model, where the factor is known from the variance `spike` that an axis has
    /// in the population, in units of the noise's, and from how many variants there are per person.
    #[test]
    fn with_equal_noise_the_factor_is_that_of_the_spiked_model() {
        for variants_per_person in [0.5, 3.0, 40.0] {
            let least = 1.0 + f64::sqrt(variants_per_person);
            let spikes = [30.0 * least, 3.0 * least, 1.1 * least];
            // Noise eigenvalues have the mean 1 and the variance 1/variants_per_person.
            let variances = spikes.map(|spike| {
                spike * (spike - 1.0 + variants_per_person) / ((spike - 1.0) * variants_per_person)
            });
            let (basis, diagonal, room) = even_axes(&variances, |_| 1.0);
            let squares_behind = PEOPLE as f64 * room * (1.0 + 1.0 / variants_per_person);
            let found = new_person_factors(basis.as_ref(), &variances, &diagonal, squares_behind);
            for (axis, spike) in spikes.into_iter().enumerate() {
                let expected = (spike - 1.0) / (spike - 1.0 + variants_per_person);
                for person in [0, PEOPLE - 1] {
                    let found = found[(person, axis)];
                    assert!((found - expected).abs() < 1e-9, "{found} for {expected}");
                }
            }
        }
    }

    /// With very many variants the noise of two people has no covariance, and a person loses the
    /// share of the axis's variance that is their own noise.
    #[test]
    fn who_has_more_noise_moves_in_further() {
        let noise = |person: usize| if person % 2 == 0 { 1.3 } else { 0.8 };
        let (basis, diagonal, room) = even_axes(&[5.0], noise);
        let squares_behind = (0..PEOPLE).map(|person| room * noise(person).powi(2)).sum();
        let found = new_person_factors(basis.as_ref(), &[5.0], &diagonal, squares_behind);
        for person in 0..4 {
            let expected = 1.0 - noise(person) / 5.0;
            assert!((found[(person, 0)] - expected).abs() < 1e-6, "{} for {expected}", found[(person, 0)]);
        }
    }

    #[test]
    fn people_stay_where_nothing_tells_their_noise() {
        // Every direction between three people is an axis.
        let (a, b) = (0.5_f64.sqrt(), (1.0_f64 / 6.0).sqrt());
        let basis = Mat::from_fn(3, 2, |person, axis| [[a, b], [-a, b], [0.0, -2.0 * b]][person][axis]);
        let diagonal: Vec<f64> = (0..3)
            .map(|person| 2.0 * basis[(person, 0)].powi(2) + basis[(person, 1)].powi(2))
            .collect();
        let found = new_person_factors(basis.as_ref(), &[2.0, 1.0], &diagonal, 0.0);
        for person in 0..3 {
            for axis in 0..2 {
                assert!((found[(person, axis)] - 1.0).abs() < 1e-12, "{found:?}");
            }
        }
    }

    #[test]
    fn an_axis_within_the_noise_never_moves_anybody_out() {
        for shared in [0.0, 0.1, 1.0, 3.0] {
            for variance in [0.05, 0.5, 1.0, 2.0, 7.0] {
                let found = factor(variance, 1.0, shared);
                assert!((0.0..=1.0).contains(&found), "{found} at {variance}, {shared}");
            }
        }
    }
}
