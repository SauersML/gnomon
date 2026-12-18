use super::*;
use crate::map::testing::{bits, transposed_product, with_threads};

/// `C = V·diag(λ)·Vᵀ` for the reflector `V = I − 2vvᵀ`, which is orthonormal and its own
/// inverse: the eigenpairs are known exactly and a product costs two updates of rank one, so
/// the blocks can be as narrow beside the space as they are in a real fit. A Krylov method
/// from a random start cannot tell a reflector from any other basis.
///
/// `X = V·diag(√λ)`, so the factor's image is the reflected vector on the way.
struct Reflected {
    /// Not increasing, so that the `i`-th value belongs to the `i`-th axis.
    spectrum: Vec<f64>,
    reflector: Vec<f64>,
}

fn reflected(spectrum: Vec<f64>, seed: u64) -> Reflected {
    let n = spectrum.len();
    let raw = random_start_block(n, 1, seed);
    let length = raw.as_ref().norm_l2();
    let reflector = (0..n).map(|row| raw[(row, 0)] / length).collect();
    Reflected {
        spectrum,
        reflector,
    }
}

impl Reflected {
    /// `V·e_i = e_i − 2·v_i·v`.
    fn exact(&self, axis: usize, row: usize) -> f64 {
        f64::from(u8::from(axis == row)) - 2.0 * self.reflector[axis] * self.reflector[row]
    }
}

impl BlockOperator for Reflected {
    fn dim(&self) -> usize {
        self.spectrum.len()
    }

    fn factor_rows(&self) -> Option<usize> {
        Some(self.spectrum.len())
    }

    fn begin_pass(&mut self, pass: usize, most: usize) {
        assert!(pass <= most);
    }

    fn apply_block(
        &mut self,
        mut out: MatMut<'_, f64>,
        mut factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        let v = &self.reflector;
        let n = v.len();
        for col in 0..q.ncols() {
            let along: f64 = (0..n).map(|row| v[row] * q[(row, col)]).sum();
            let mut back = 0.0;
            for row in 0..n {
                let turned = q[(row, col)] - 2.0 * along * v[row];
                if let Some(factor) = factor.as_mut() {
                    factor[(row, col)] = turned * self.spectrum[row].sqrt();
                }
                out[(row, col)] = turned * self.spectrum[row];
                back += v[row] * out[(row, col)];
            }
            for row in 0..n {
                out[(row, col)] -= 2.0 * back * v[row];
            }
        }
        Ok(())
    }
}

/// `100·ratio^i + 1`: some axes over a flat rest.
fn geometric(n: usize, ratio: f64) -> Vec<f64> {
    (0..n).map(|i| 100.0 * ratio.powi(i as i32) + 1.0).collect()
}

fn params(k: usize, n: usize) -> BlockKrylovParams {
    BlockKrylovParams::auto(k, n, 1 << 30)
}

fn solve(op: &mut Reflected, k: usize, params: BlockKrylovParams) -> Eigenpairs {
    let pairs = block_krylov_eigen(op, k, params).expect("the operator cannot fail");
    assert_eq!(pairs.vectors.ncols(), pairs.values.len());
    pairs
}

fn assert_values(pairs: &Eigenpairs, spectrum: &[f64], tolerance: f64) {
    for (value, expected) in pairs.values.iter().zip(spectrum) {
        assert!(
            (value - expected).abs() <= tolerance * expected.max(1.0),
            "{value} for {expected} among {:?}",
            pairs.values
        );
    }
}

/// The squares behind the pairs come from `width` random directions, which leave a standard
/// error of `√(2·Σλ⁴/width)`.
fn assert_squares_behind(pairs: &Eigenpairs, spectrum: &[f64], width: usize) {
    let behind = &spectrum[pairs.values.len()..];
    let sum = |power: i32| behind.iter().map(|value| value.powi(power)).sum::<f64>();
    let error = (2.0 * sum(4) / width as f64).sqrt();
    assert!(
        (pairs.squares_behind - sum(2)).abs() <= 5.0 * error,
        "{} for {}, give or take {error}",
        pairs.squares_behind,
        sum(2)
    );
}

/// `max ‖C u − θ u‖ / θ` by a product with the operator, and `Xᵀ·u` from the same one.
fn measured(op: &mut Reflected, pairs: &Eigenpairs) -> (f64, Mat<f64>) {
    let (n, k) = (pairs.vectors.nrows(), pairs.vectors.ncols());
    let mut image = Mat::<f64>::zeros(n, k);
    let mut products = Mat::<f64>::zeros(n, k);
    op.apply_block(
        image.as_mut(),
        Some(products.as_mut()),
        pairs.vectors.as_ref(),
    )
    .expect("the operator cannot fail");
    let worst = (0..k)
        .map(|col| {
            let value = pairs.values[col];
            let square: f64 = (0..n)
                .map(|row| (image[(row, col)] - value * pairs.vectors[(row, col)]).powi(2))
                .sum();
            square.sqrt() / value
        })
        .fold(0.0, f64::max);
    (worst, products)
}

fn distance(left: &Mat<f64>, right: &Mat<f64>) -> f64 {
    (left - right).as_ref().norm_l2()
}

/// The residual is reported as *the* residual, not as a bound, so it is compared with the
/// measured one while it is still far from roundoff. A projection of an idealized recurrence
/// instead of the one that ran shows here and nowhere else.
#[test]
fn the_reported_residual_is_the_residual() {
    let (n, k) = (1500, 5);
    let mut op = reflected(geometric(n, 0.95), 41);
    for max_passes in [2, 3, 4, 5] {
        let unreachable = BlockKrylovParams {
            max_passes,
            residual_tol: 0.0,
            ..params(k, n)
        };
        let pairs = solve(&mut op, k, unreachable);
        assert_eq!(pairs.diagnostics.passes, max_passes);
        let reported = pairs.diagnostics.max_relative_residual.expect("measured");
        let (residual, _) = measured(&mut op, &pairs);
        assert!(residual > 1e-9, "{residual} is roundoff already");
        assert!(
            (reported - residual).abs() <= 1e-6 * residual,
            "{max_passes} passes: {reported} reported, {residual} measured"
        );
    }
}

/// A budget for two blocks makes the basis restart every other pass, and a block of 400
/// does the same through the dense ceiling, with room for the images. Either way the run
/// gets where it would have got, and `Xᵀ·u` belongs to the vectors returned.
#[test]
fn restarts_change_the_memory_and_not_the_answer() {
    let (n, k) = (1500, 6);
    // Behind the axes it goes on falling, so that 400 columns do not exhaust it at once.
    let spectrum: Vec<f64> = geometric(n, 0.85)
        .iter()
        .enumerate()
        .map(|(i, value)| value + 4.0 * (1.0 - i as f64 / n as f64))
        .collect();
    let mut op = reflected(spectrum.clone(), 17);
    let exact = BlockKrylovParams {
        residual_tol: 1e-9,
        ..params(k, n)
    };
    let tight = BlockKrylovParams {
        basis_budget_bytes: 1,
        ..exact
    };
    let wide = BlockKrylovParams {
        block_width: 400,
        ..exact
    };
    for (params, restarted, images) in [
        (exact, false, true),
        (tight, true, false),
        (wide, true, true),
    ] {
        let pairs = solve(&mut op, k, params);
        let found = pairs.diagnostics;
        assert_eq!(found.restarts > 0, restarted, "{found:?}");
        assert!(
            found.max_relative_residual.expect("measured") <= params.residual_tol,
            "{found:?}"
        );
        assert_eq!(found.determined, Some(k));
        assert_values(&pairs, &spectrum, 1e-9);
        assert_squares_behind(&pairs, &spectrum, params.block_width);
        let (_, products) = measured(&mut op, &pairs);
        assert_eq!(pairs.factor_products.is_some(), images);
        if let Some(assembled) = &pairs.factor_products {
            assert!(distance(assembled, &products) <= 1e-10 * products.as_ref().norm_l2());
        }
    }
}

/// Wide enough that the Gram–Schmidt products split into several leaves, with and without
/// restarts.
#[test]
fn the_same_bits_come_out_at_any_thread_count() {
    let (n, k) = (20_000, 6);
    let spectrum = geometric(n, 0.8);
    let width = params(k, n).block_width;
    assert!(n > crate::map::partitioned::leaf_rows(n, width * width));
    for basis_budget_bytes in [1 << 30, 1] {
        let run = |threads: usize| {
            let params = BlockKrylovParams {
                basis_budget_bytes,
                ..params(k, n)
            };
            let mut op = reflected(spectrum.clone(), 21);
            with_threads(threads, || solve(&mut op, k, params))
        };
        let serial = run(1);
        for threads in [2, 3, 8] {
            let parallel = run(threads);
            let [left, right] =
                [&serial, &parallel].map(|pairs| format!("{:?}", pairs.diagnostics));
            assert_eq!(left, right, "{threads} threads");
            assert_eq!(serial.values, parallel.values, "{threads} threads");
            assert!(
                bits(&serial.vectors) == bits(&parallel.vectors),
                "{threads} threads"
            );
            assert!(
                serial.factor_products.as_ref().map(bits)
                    == parallel.factor_products.as_ref().map(bits),
                "{threads} threads"
            );
        }
    }
}

/// The point of a block: these take a handful of passes where a vector at a time would
/// take the hundred dimensions of the space they span.
#[test]
fn clear_axes_take_a_handful_of_passes() {
    let halving = |n: usize| {
        (0..n)
            .map(|i| 50.0 * 0.5f64.powi(i.min(60) as i32))
            .collect()
    };
    let few = |values: &[f64], n: usize| {
        let mut spectrum = vec![0.0; n];
        spectrum[..values.len()].copy_from_slice(values);
        spectrum
    };
    // Spectrum, components, passes at most, pairs there are, how many are determined.
    let cases: [(Vec<f64>, usize, usize, usize, usize); 6] = [
        (halving(2000), 10, 6, 10, 10),
        (geometric(1500, 0.75), 8, 8, 8, 8),
        // The range has four dimensions, and then the block has nothing to add. That is an
        // answer, seen at once if what is left is measured by the size of the image.
        (few(&[50.0, 30.0, 18.0, 9.0], 800), 3, 3, 3, 3),
        // Three axes, and ten asked for: seven directions of rounding error are not given.
        (few(&[5e4, 4e2, 3.0], 12), 10, 3, 3, 3),
        (few(&[5e4, 4e2, 3.0], 300), 10, 3, 3, 3),
        (vec![0.0; 600], 4, 3, 1, 0),
    ];
    for (spectrum, k, most, given, determined) in cases {
        let n = spectrum.len();
        let mut op = reflected(spectrum.clone(), 12);
        let pairs = solve(&mut op, k, params(k, n));
        let found = pairs.diagnostics;
        assert!(
            found.converged && found.passes <= most,
            "{n}, {k}: {found:?}"
        );
        assert_eq!(pairs.values.len(), given, "{n}, {k}: {:?}", pairs.values);
        assert_eq!(found.determined, Some(determined), "{n}, {k}: {found:?}");
        assert_values(&pairs, &spectrum, 1e-6);
    }
}

/// The basis fills the whole space within a few passes, and little of the last block
/// is new: the answer has to be as exact there as anywhere.
#[test]
fn a_cohort_smaller_than_the_search_space_is_solved_to_rounding() {
    for (n, k) in [(12, 3), (50, 10), (60, 40), (200, 20), (200, 40), (300, 20)] {
        let mut spectrum = vec![30.0, 12.0, 8.0, 5.0];
        spectrum.extend((4..n).map(|i| 1.6 - 1.2 * (i - 4) as f64 / (n - 4) as f64));
        let mut op = reflected(spectrum.clone(), 43);
        let params = BlockKrylovParams {
            residual_tol: 1e-9,
            ..params(k, n)
        };
        let pairs = solve(&mut op, k, params);
        let (residual, _) = measured(&mut op, &pairs);
        assert!(residual <= 2e-9, "{n}, {k}: {residual:.1e}");
        assert_eq!(pairs.diagnostics.determined, Some(k), "{n}, {k}");
        assert_values(&pairs, &spectrum, 1e-9);
        let overlap = transposed_product(&pairs.vectors, &pairs.vectors);
        let apart = distance(&overlap, &Mat::identity(k, k));
        assert!(apart <= 1e-12, "{n}, {k}: off orthonormal by {apart:.1e}");
    }
}

/// Ten axes of a cohort with four: the four come back exact, the six behind them as
/// directions that carry the variance reported for them, and the count says which is
/// which. More passes would not change that.
#[test]
fn axes_past_the_structure_are_given_and_marked() {
    let (n, k) = (1500, 10);
    let mut spectrum = vec![164.0, 162.0, 160.0, 155.0];
    spectrum.extend((4..n).map(|i| 2.62 - 0.5 * (i - 4) as f64 / (n - 4) as f64));
    let mut op = reflected(spectrum.clone(), 23);
    for max_passes in [32, 64] {
        let params = BlockKrylovParams {
            max_passes,
            ..params(k, n)
        };
        let pairs = solve(&mut op, k, params);
        let found = pairs.diagnostics;
        let (residual, _) = measured(&mut op, &pairs);
        assert_eq!(pairs.values.len(), k);
        assert!(
            found.converged && residual <= BASIS_RESIDUAL,
            "{residual:.1e}: {found:?}"
        );
        assert!(found.passes < max_passes, "{found:?}");
        assert_eq!(found.determined, Some(4), "{found:?}");
        assert_values(&pairs, &spectrum, BASIS_RESIDUAL);
        // A thousandth of what the four have, and it is seen beside them.
        assert_squares_behind(&pairs, &spectrum, params.block_width);
        for axis in 0..4 {
            assert!((pairs.values[axis] / spectrum[axis] - 1.0).abs() <= 1e-12);
            let vector = |row: usize| pairs.vectors[(row, axis)];
            let overlap: f64 = (0..n).map(|row| op.exact(axis, row) * vector(row)).sum();
            let square: f64 = (0..n)
                .map(|row| (vector(row) - overlap.signum() * op.exact(axis, row)).powi(2))
                .sum();
            assert!(
                square.sqrt() <= 1e-10,
                "axis {axis} is {:.1e} off",
                square.sqrt()
            );
        }
    }
}

/// What stands behind the last axis decides whether it counts, and never whether it is
/// given.
#[test]
fn the_last_axis_counts_if_the_next_one_stands_apart() {
    let steep: Vec<f64> = (0..1494).map(|i| 2.4 * 0.9f64.powi(i)).collect();
    let flat: Vec<f64> = (0..195)
        .map(|i| 4.98 - 1.5 * f64::from(i) / 195.0)
        .collect();
    let leading = [9.0, 8.0, 7.0, 5.0];
    // How far the next value lies behind the last one asked for, the rest of the spectrum,
    // how exact the pairs have to be, and how many count.
    for (gap, rest, tolerance, determined) in [
        // The same value twice, and to a part in 1e5: any mixture of the two would do.
        (0.0, &steep, 1e-6, 3),
        (1e-5, &steep, 1e-6, 3),
        (4e-4, &flat, BASIS_RESIDUAL, 3),
        (9e-4, &flat, BASIS_RESIDUAL, 3),
        (1.1e-3, &flat, BASIS_RESIDUAL, 4),
        (3e-3, &flat, BASIS_RESIDUAL, 4),
    ] {
        let mut spectrum = leading.to_vec();
        spectrum.push(5.0 * (1.0 - gap));
        spectrum.extend(rest);
        let (n, k) = (spectrum.len(), leading.len());
        let mut op = reflected(spectrum.clone(), 37);
        let pairs = solve(&mut op, k, params(k, n));
        let found = pairs.diagnostics;
        assert_eq!(pairs.values.len(), k);
        assert!(
            found.max_relative_residual.expect("measured") <= tolerance,
            "{gap}: {found:?}"
        );
        assert_eq!(found.determined, Some(determined), "{gap}: {found:?}");
        assert_values(&pairs, &spectrum, tolerance);
    }

    // No gap anywhere: eight directions of the most variance, none of which is an axis.
    let spectrum: Vec<f64> = (0..1000).map(|i| 10.0 - 0.002 * f64::from(i)).collect();
    let mut op = reflected(spectrum.clone(), 16);
    let pairs = solve(&mut op, 8, params(8, 1000));
    assert!(pairs.diagnostics.converged, "{:?}", pairs.diagnostics);
    assert_eq!(pairs.diagnostics.determined, Some(0));
    assert_values(&pairs, &spectrum, BASIS_RESIDUAL);

    // The last axis lies inside a cluster far tighter than `CLUSTER_GAP`, but that stands
    // clear of what is behind it and resolves in a few passes: it is waited for.
    let mut spectrum = vec![10.0, 9.0, 8.0, 7.0];
    spectrum.extend((0..12).map(|i| 5.0 - 1e-3 * f64::from(i)));
    spectrum.extend((0..1484).map(|i| 0.5 * 0.99f64.powi(i)));
    let mut op = reflected(spectrum, 29);
    let found = solve(&mut op, 6, params(6, 1500)).diagnostics;
    assert!(
        found.max_relative_residual.expect("measured") <= 1e-6,
        "{found:?}"
    );
    assert_eq!(found.determined, Some(4));
}

/// `basis·along + z·beta`.
fn rebuilt(basis: &Mat<f64>, along: &Mat<f64>, z: &Mat<f64>, beta: &Mat<f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(z.nrows(), beta.ncols());
    mul_rows(
        out.as_mut(),
        Accum::Add,
        basis.as_ref(),
        along.as_ref(),
        1.0,
    );
    mul_rows(out.as_mut(), Accum::Add, z.as_ref(), beta.as_ref(), 1.0);
    out
}

/// A block that is almost inside the basis: what it adds is orthogonal to rounding,
/// and the block is written out in full.
#[test]
fn a_block_almost_inside_the_basis_extends_it_exactly() {
    let (n, width) = (40, 10);
    let mut inside = random_start_block(n, width, 3);
    orthonormalize(inside.as_mut());
    let fresh = random_start_block(n, width, 4);
    let mixed = random_start_block(width, width, 5);
    // Three columns have a part in 1e12 of something new, the others nothing.
    let share = Mat::from_fn(width, width, |row, col| {
        if row == col && col < 3 { 1e-12 } else { 0.0 }
    });
    let mut z = rebuilt(&inside, &mixed, &fresh, &share);
    let image = z.clone();
    let (along, beta, rank) =
        extend_basis(&[inside.as_ref()], z.as_mut(), 0.0, orthonormalize_panels);
    assert_eq!(rank, 3);
    let shared = transposed_product(&inside, &z);
    assert!(shared.as_ref().norm_l2() <= 1e-13, "{shared:?}");
    assert!(distance(&rebuilt(&inside, &along, &z, &beta), &image) <= 1e-13);
}

/// Eighteen columns in three panels, mixtures of three directions whose sizes lie four
/// orders apart: three are found, and what is left of the others stays out of the later
/// panels. And two copies of a column, one in its panel and one in the next, become 0.
#[test]
fn dependent_columns_are_found_in_their_panel_and_behind_it() {
    let (n, width) = (300, 18);
    let nothing = Mat::<f64>::zeros(n, 0);
    let none = Mat::<f64>::zeros(0, width);
    let directions = random_start_block(n, 3, 6);
    let shares = random_start_block(width, 3, 7);
    let mixture = Mat::from_fn(3, width, |row, col| {
        [5e4, 4e2, 3.0][row] * shares[(col, row)]
    });
    let mixed = rebuilt(&nothing, &none, &directions, &mixture);
    let mut copied = random_start_block(n, width, 99);
    for row in 0..n {
        copied[(row, 5)] = copied[(row, 2)];
        copied[(row, 13)] = copied[(row, 3)];
    }
    for (image, expected) in [(mixed, 3), (copied, width - 2)] {
        let mut q = image.clone();
        let (r, rank) = orthonormalize(q.as_mut());
        assert_eq!(rank, expected);
        let off = distance(&rebuilt(&nothing, &none, &q, &r), &image) / image.as_ref().norm_l2();
        assert!(off <= 1e-14, "{off:.1e} of the block is lost");
        let overlap = transposed_product(&q, &q);
        for col in 0..width {
            for row in 0..width {
                let unit = f64::from(u8::from(row == col && overlap[(col, col)] > 0.5));
                assert!(
                    (overlap[(row, col)] - unit).abs() <= 1e-13,
                    "({row}, {col})"
                );
                assert!(row <= col || r[(row, col)] == 0.0, "R at ({row}, {col})");
            }
        }
    }
}

#[test]
fn a_gap_counts_only_where_it_stays_open() {
    let theta = [100.0, 80.0, 40.0, 39.9];
    let count = |residuals: [f64; 4]| determined_pairs(&theta, &residuals, 3);
    assert_eq!(count([0.0; 4]), 3);
    // 40 stands 0.25% clear of 39.9, unless that one can still rise by 0.07.
    assert_eq!(count([0.0, 0.0, 0.0, 0.05]), 3);
    assert_eq!(count([0.0, 0.0, 0.0, 0.07]), 2);
    // A pair short of the tolerance ends the count, whatever comes behind it.
    assert_eq!(count([0.0, 1e-3, 0.0, 0.0]), 1);

    // Nothing behind the last pair: it is compared with 0.
    assert_eq!(residual_targets(&theta[..3], 3, 1e-6).len(), 3);
    assert_eq!(determined_pairs(&theta[..3], &[0.0; 3], 3), 3);
    // A gap that is closed already cannot open again, so nobody waits for it.
    assert_eq!(residual_targets(&[5.0, 4.999], 1, 1e-6)[1], f64::INFINITY);
}

#[test]
fn a_residual_that_gets_there_in_time_is_waited_for() {
    let targets = [1e-6, 1e-6];
    let falling_by = |factor: f64| -> Vec<Vec<f64>> {
        (0..6)
            .map(|pass| vec![1e-9, 1e-2 * factor.powi(pass)])
            .collect()
    };
    // Falling to a fifth each pass it needs one more; by 14 percent, some fifty.
    assert!(!out_of_reach(&falling_by(0.2), &targets, 1));
    assert!(out_of_reach(&falling_by(0.86), &targets, 10));
    assert!(!out_of_reach(&falling_by(0.86), &targets, 20));
    // Standing still, too few passes to tell, and nothing left to reach.
    assert!(out_of_reach(&falling_by(1.0), &targets, 1_000));
    assert!(!out_of_reach(&falling_by(1.0)[..RATE_WINDOW], &targets, 1));
    assert!(!out_of_reach(&falling_by(1.0), &[1e-6, 1.0], 1));
}

/// A centred covariance annihilates the all-ones vector, so a start along it is wasted.
#[test]
fn the_start_has_no_constant_direction() {
    let block = random_start_block(500, 8, 7);
    for column in block.col_iter() {
        assert!(column.iter().sum::<f64>().abs() < 1e-9);
    }
}
