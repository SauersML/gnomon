//! Dense products whose arithmetic does not depend on the thread count.
//!
//! faer parallelizes a product by cutting it into as many pieces as it has
//! threads, and the pieces decide how every sum is grouped. The answer then
//! depends on the thread count at the level of roundoff, which near-degenerate
//! principal axes amplify into visible rotations. faer's parallel kernels also
//! run on spindle, whose barrier spin-waits: at 32 threads that waiting was 60%
//! of a PCA's cycles.
//!
//! The kernels here cut a product into row leaves whose size is a function of
//! the product's shape alone, run every leaf through faer's sequential kernel,
//! and combine the leaves in a fixed order. Rayon decides only which thread
//! computes which leaf, so the result is the same bits on one thread or on a
//! hundred, and no thread spins waiting for another.
//!
//! The same holds for the tiles a streamed product arrives in.
//! [`gram_rows_in_chunks`] and [`add_mul_rows_in_chunks`] take a tile's columns
//! a fixed number at a time, so a product split into tiles at chunk multiples
//! gives the bits of the product taken whole, and a memory budget that widens
//! or narrows the tiles changes only how much is held at once.

use super::model::HwePcaError;
use dyn_stack::{MemBuffer, MemStack};
use faer::diag::Diag;
use faer::linalg::evd;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, unzip, zip};
use rayon::prelude::*;

/// Floating-point operations a leaf is given at least, so that its arithmetic
/// dwarfs the cost of scheduling it.
const LEAF_FLOPS: usize = 1 << 21;

/// Most leaves one product is cut into: enough to keep a few hundred threads
/// busy, few enough that a Gram reduction allocates a bounded number of small
/// matrices.
const MAX_LEAVES: usize = 1 << 10;

/// Rows per leaf for a product over `rows` rows costing `flops_per_row` each.
///
/// A pure function of the shape. It must never consult the thread count, the
/// cache sizes or anything else about the machine: the leaves group every sum,
/// so the leaves are part of the answer.
pub(super) fn leaf_rows(rows: usize, flops_per_row: usize) -> usize {
    if rows == 0 {
        return 1;
    }
    let for_work = LEAF_FLOPS.div_ceil(flops_per_row.max(1));
    let for_count = rows.div_ceil(MAX_LEAVES);
    for_work.max(for_count).min(rows)
}

/// `out ← out + alpha·a·b` for [`Accum::Add`], `out ← alpha·a·b` for
/// [`Accum::Replace`], one row leaf at a time.
pub(super) fn mul_rows(
    out: MatMut<'_, f64>,
    accum: Accum,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    alpha: f64,
) {
    let leaf = leaf_rows(out.nrows(), a.ncols().saturating_mul(b.ncols()));
    mul_rows_in_leaves(out, accum, a, b, alpha, a.ncols().max(1), leaf);
}

/// `out ← out + alpha·a·b`, taking `a`'s columns `chunk` at a time.
///
/// Every entry of `out` takes one addition per chunk, in column order, and
/// each addition is a product whose shape is fixed by `chunk` and by row leaves
/// sized for `leaf_cols` columns, not by `a`'s width. Applied to consecutive
/// column tiles of a matrix, each a whole number of chunks wide, this gives the
/// bits of the matrix applied whole.
pub(super) fn add_mul_rows_in_chunks(
    out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    alpha: f64,
    chunk: usize,
    leaf_cols: usize,
) {
    let leaf = leaf_rows(out.nrows(), leaf_cols.saturating_mul(b.ncols()));
    mul_rows_in_leaves(out, Accum::Add, a, b, alpha, chunk, leaf);
}

/// Row `i` of the product depends only on row `i` of `a`, so the leaves write
/// disjoint rows and there is nothing to combine.
fn mul_rows_in_leaves(
    out: MatMut<'_, f64>,
    accum: Accum,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    alpha: f64,
    chunk: usize,
    leaf: usize,
) {
    debug_assert_eq!((out.nrows(), out.ncols()), (a.nrows(), b.ncols()));
    debug_assert_eq!(a.ncols(), b.nrows());
    out.par_row_chunks_mut(leaf)
        .enumerate()
        .for_each(|(index, mut rows)| {
            let a = a.subrows(index * leaf, rows.nrows());
            // Once at least: a product over no columns still replaces what was there.
            for first in (0..a.ncols().max(1)).step_by(chunk) {
                let width = chunk.min(a.ncols() - first);
                matmul(
                    rows.as_mut(),
                    if first == 0 { accum } else { Accum::Add },
                    a.subcols(first, width),
                    b.subrows(first, width),
                    alpha,
                    Par::Seq,
                );
            }
        });
}

/// `lower ← lower + a·aᵀ` on and below the diagonal, one row leaf at a time.
///
/// A leaf ending at row `r` multiplies into columns `0..r` alone, half the work
/// of the whole square. What it leaves above the diagonal is unspecified.
pub(super) fn add_gram_lower(lower: MatMut<'_, f64>, a: MatRef<'_, f64>) {
    debug_assert_eq!((lower.nrows(), lower.ncols()), (a.nrows(), a.nrows()));
    let leaf = leaf_rows(a.nrows(), a.ncols().saturating_mul(a.nrows()) / 2);
    lower
        .par_row_chunks_mut(leaf)
        .enumerate()
        .for_each(|(index, rows)| {
            let first = index * leaf;
            let end = first + rows.nrows();
            matmul(
                rows.subcols_mut(0, end),
                Accum::Add,
                a.subrows(first, end - first),
                a.subrows(0, end).transpose(),
                1.0,
                Par::Seq,
            );
        });
}

/// `out ← aᵀ·b`, summed over row leaves along a fixed binary tree.
///
/// Every entry of the product sums over every row, so leaves cannot write
/// disjoint entries. Each leaf forms `aᵀ·b` over its own rows, and sibling
/// subtrees are added, left into right's complement, at splits fixed by the
/// leaf count.
pub(super) fn gram_rows(out: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
    let leaf = gram_leaf_rows(a.nrows(), a.ncols().saturating_mul(b.ncols()));
    gram_rows_in_leaves(out, a, b, leaf);
}

/// Fewest rows a Gram leaf sums over. A partial product over a few dozen rows is less
/// accurate than one over them all, and exact merges recover only part of that. Leaves
/// this tall keep small cohorts whole and leave 100,000 samples a dozen.
const GRAM_MIN_LEAF_ROWS: usize = 8192;

/// Rows per Gram leaf: `leaf_rows`, raised to `GRAM_MIN_LEAF_ROWS`. A pure
/// function of the shape, like `leaf_rows`.
fn gram_leaf_rows(rows: usize, flops_per_row: usize) -> usize {
    leaf_rows(rows, flops_per_row)
        .max(GRAM_MIN_LEAF_ROWS)
        .min(rows.max(1))
}

fn gram_rows_in_leaves(out: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>, leaf: usize) {
    debug_assert_eq!(a.nrows(), b.nrows());
    debug_assert_eq!((out.nrows(), out.ncols()), (a.ncols(), b.ncols()));
    let leaves = a.nrows().div_ceil(leaf);
    if leaves <= 1 {
        matmul(out, Accum::Replace, a.transpose(), b, 1.0, Par::Seq);
        return;
    }
    let (sum, compensation) = gram_subtree(a, b, leaf, 0, leaves);
    // The compensation carries every rounding error the merges dropped, so
    // adding it once at the root recovers the accuracy of one whole product.
    zip!(out, sum.as_ref(), compensation.as_ref())
        .for_each(|unzip!(into, sum, compensation)| *into = *sum + *compensation);
}

/// `aᵀ·b` over leaves `first..first + count` as a sum and the rounding errors
/// its merges dropped.
///
/// Plain additions of the partials lose accuracy that one whole product keeps. The TwoSum of
/// two partials is exact as a sum plus an error term, and the error terms accumulate
/// separately, so the tree loses nothing its leaves did not.
fn gram_subtree(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    leaf: usize,
    first: usize,
    count: usize,
) -> (Mat<f64>, Mat<f64>) {
    if count == 1 {
        let start = first * leaf;
        let rows = leaf.min(a.nrows() - start);
        let mut product = Mat::zeros(a.ncols(), b.ncols());
        matmul(
            product.as_mut(),
            Accum::Replace,
            a.subrows(start, rows).transpose(),
            b.subrows(start, rows),
            1.0,
            Par::Seq,
        );
        let compensation = Mat::zeros(a.ncols(), b.ncols());
        return (product, compensation);
    }
    let left_count = count / 2;
    let ((mut left, mut left_compensation), (right, right_compensation)) = rayon::join(
        || gram_subtree(a, b, leaf, first, left_count),
        || gram_subtree(a, b, leaf, first + left_count, count - left_count),
    );
    zip!(
        left.as_mut(),
        left_compensation.as_mut(),
        right.as_ref(),
        right_compensation.as_ref()
    )
    .for_each(|unzip!(sum, compensation, from, from_compensation)| {
        // TwoSum (Knuth): s = fl(x + y); the rounding error of s is exact in
        // e = (x - (s - z)) + (y - z) with z = s - x.
        let x = *sum;
        let y = *from;
        let s = x + y;
        let z = s - x;
        let e = (x - (s - z)) + (y - z);
        *sum = s;
        *compensation += *from_compensation + e;
    });
    (left, left_compensation)
}

/// `out ← aᵀ·b`, taking `a`'s columns `chunk` at a time.
///
/// Row `j` of the product depends only on column `j` of `a`, so the chunks
/// write disjoint rows, and each is a [`gram_rows`] product whose leaves follow
/// the chunk's shape. A column's bits then depend on the chunk it falls in,
/// never on how wide a tile it arrived in.
pub(super) fn gram_rows_in_chunks(
    out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    chunk: usize,
) {
    out.par_row_chunks_mut(chunk)
        .enumerate()
        .for_each(|(index, rows)| {
            let width = rows.nrows();
            gram_rows(rows, a.subcols(index * chunk, width), b);
        });
}

/// The eigenvalues of a symmetric `matrix` given by its lower triangle, largest first, and
/// their eigenvectors.
///
/// faer's `self_adjoint_eigen` runs at the process-wide parallelism, and a
/// parallel tridiagonalization groups its sums by the thread count. This is the
/// same decomposition with the same parameters at `Par::Seq`, and it consults
/// no global state.
pub(super) fn eigen_descending(
    matrix: MatRef<'_, f64>,
) -> Result<(Vec<f64>, Mat<f64>), HwePcaError> {
    let dim = matrix.nrows();
    let mut values = Diag::<f64>::zeros(dim);
    let mut vectors = Mat::<f64>::zeros(dim, dim);
    let mut memory = MemBuffer::new(evd::self_adjoint_evd_scratch::<f64>(
        dim,
        evd::ComputeEigenvectors::Yes,
        Par::Seq,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        matrix,
        values.as_mut(),
        Some(vectors.as_mut()),
        Par::Seq,
        MemStack::new(&mut memory),
        Default::default(),
    )
    .map_err(|error| HwePcaError::Eigen(format!("eigendecomposition failed: {error:?}")))?;
    let values = values.as_ref();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    Ok((
        order.iter().map(|&column| values[column]).collect(),
        Mat::from_fn(dim, dim, |row, rank| vectors[(row, order[rank])]),
    ))
}

#[cfg(test)]
mod tests;
