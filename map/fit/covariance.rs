//! Products with the covariance of the standardized genotypes, and the covariance itself
//! where a cohort is small enough to form it.

use crate::map::blocklanczos::BlockOperator;
use crate::map::genotypes::{
    DEFAULT_BLOCK_WIDTH, HardCallPacked, MORE_THAN_HINTED, NO_VARIANTS, VariantBlockSource,
    as_columns,
};
use crate::map::model::{HwePcaError, HweScaler, VariantStatistics};
use crate::map::packed::{LEAF_ROWS, Product};
use crate::map::partitioned::{add_gram_lower, add_mul_rows_in_chunks, gram_rows_in_chunks};
use crate::map::progress::{Progress, Stage, StageProgress};
use faer::prelude::ReborrowMut;
use faer::{Mat, MatMut, MatRef};
use rayon::prelude::*;
use std::sync::mpsc::sync_channel;
use std::thread;

/// `C = XXᵀ/(n−1)` for the standardized, LD-weighted genotypes `X` of `source`, a column
/// for each variant of `scaler`. Every product reads the genotypes again.
pub(super) struct StandardizedCovarianceOp<'a> {
    source: &'a mut dyn VariantBlockSource,
    n_samples: usize,
    block_capacity: usize,
    /// Variants each product takes at a time; see [`super::budget::product_chunk_width`].
    product_chunk: usize,
    scaler: &'a HweScaler,
    ld_weights: Option<&'a [f64]>,
    /// The diagonal of `C`, a value for each person. The first product takes it along; until
    /// then it is empty.
    pub(super) sample_variances: Vec<f64>,
    pub(super) progress: StageProgress,
}

impl<'a> StandardizedCovarianceOp<'a> {
    pub(super) fn new(
        source: &'a mut dyn VariantBlockSource,
        block_capacity: usize,
        product_chunk: usize,
        scaler: &'a HweScaler,
        ld_weights: Option<&'a [f64]>,
    ) -> Self {
        Self {
            n_samples: source.n_samples(),
            source,
            block_capacity,
            product_chunk,
            scaler,
            ld_weights,
            sample_variances: Vec::new(),
            progress: Progress::Silent.start(Stage::Components, 0),
        }
    }

    pub(super) fn n_variants(&self) -> usize {
        self.scaler.scales.len()
    }

    fn scale(&self) -> f64 {
        1.0 / ((self.n_samples - 1) as f64)
    }

    /// Hands `multiply` the genotypes as the source's 2-bit calls, ready for blocks of `width`
    /// columns, and what to tell about progress. `None` for a source that has no such calls.
    ///
    /// Run the packed product on a Rayon worker so each short parallel loop need not
    /// wake an outside caller. Only the packed reader can wait on its independent
    /// read-ahead thread here. Streamed readers use the pool to decode their tiles.
    fn with_packed<T: Send>(
        &mut self,
        width: usize,
        multiply: impl FnOnce(&Product<'_>, &(dyn Fn(usize) + Sync)) -> T + Send,
    ) -> Option<T> {
        let scale = self.scale();
        let packed = self.source.hard_call_packed()?;
        let code_values = packed_code_values(&packed, self.scaler, self.ld_weights)?;
        let genotypes = Product::new(&packed, &code_values, self.n_samples, width)?;
        if self.sample_variances.is_empty() {
            self.sample_variances = vec![0.0; self.n_samples];
            genotypes.add_row_squares(scale, &mut self.sample_variances);
        }
        let progress = &self.progress;
        Some(rayon::scope(|_| {
            multiply(&genotypes, &|variants| progress.advance(variants))
        }))
    }

    /// Whether [`Self::apply_gram`] can be used: only the source's 2-bit calls can be
    /// multiplied from the variants' side.
    pub(super) fn multiplies_in_either_order(&mut self) -> bool {
        self.with_packed(1, |_, _| ()).is_some()
    }

    /// `image ← X·rhs` and `out ← XᵀX·rhs/(n−1)`, for a block with a row per variant.
    pub(super) fn apply_gram(
        &mut self,
        image: MatMut<'_, f64>,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        let scale = self.scale();
        self.with_packed(rhs.ncols(), |genotypes, progress| {
            genotypes.gram(scale, rhs, image, out, progress);
        })
        .ok_or_else(|| HwePcaError::Eigen("the source no longer has its 2-bit calls".into()))
    }
}

impl BlockOperator for StandardizedCovarianceOp<'_> {
    fn dim(&self) -> usize {
        self.n_samples
    }

    fn factor_rows(&self) -> Option<usize> {
        Some(self.n_variants())
    }

    fn begin_pass(&mut self, pass: usize, most: usize) {
        self.progress.begin_pass(pass, most);
    }

    /// `Xᵀ·q` is no extra work: every tile forms its rows on the way to `C·q`.
    fn apply_block(
        &mut self,
        mut out: MatMut<'_, f64>,
        mut factor: Option<MatMut<'_, f64>>,
        q: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        out.fill(0.0);
        let scale = self.scale();
        let multiplied = self.with_packed(q.ncols(), |genotypes, progress| {
            let factor = factor.as_mut().map(|factor| factor.rb_mut());
            genotypes.covariance(scale, q, out.rb_mut(), factor, progress);
        });
        if multiplied.is_some() {
            return Ok(());
        }

        // Every other source decodes tiles of f64.
        let n_variants = self.n_variants();
        let mut projections = Mat::<f64>::zeros(self.block_capacity, q.ncols());
        let first_product = self.sample_variances.is_empty();
        if first_product {
            self.sample_variances = vec![0.0; self.n_samples];
        }
        for_each_standardized_tile(
            self.source,
            self.scaler,
            self.ld_weights,
            n_variants,
            self.block_capacity,
            |start, block| {
                let filled = block.ncols();
                let mut projection = projections.as_mut().subrows_mut(0, filled);
                // Both products take the tile a chunk at a time: its width
                // follows the memory budget and must not decide how any sum is
                // grouped.
                gram_rows_in_chunks(projection.as_mut(), block, q, self.product_chunk);
                if let Some(factor) = factor.as_mut() {
                    factor
                        .rb_mut()
                        .subrows_mut(start, filled)
                        .copy_from(projection.as_ref());
                }
                add_mul_rows_in_chunks(
                    out.rb_mut(),
                    block,
                    projection.as_ref(),
                    scale,
                    self.product_chunk,
                    DEFAULT_BLOCK_WIDTH,
                );
                if first_product {
                    add_row_squares(&mut self.sample_variances, block, scale);
                }
                self.progress.advance(start + filled);
            },
        )
    }
}

/// `sums[i] ← sums[i] + scale·‖block[i, ·]‖²`, every row's squares in the order of the columns.
fn add_row_squares(sums: &mut [f64], block: MatRef<'_, f64>, scale: f64) {
    sums.par_chunks_mut(LEAF_ROWS)
        .enumerate()
        .for_each(|(part, sums)| {
            let rows = block.subrows(part * LEAF_ROWS, sums.len());
            for column in rows.col_iter() {
                for (sum, value) in sums.iter_mut().zip(column.iter()) {
                    *sum += scale * value * value;
                }
            }
        });
}

/// The standardized value of every variant at each of its 2-bit codes in `packed`, or
/// `None` where the view has fewer variants than the scaler.
fn packed_code_values(
    packed: &HardCallPacked<'_>,
    scaler: &HweScaler,
    ld_weights: Option<&[f64]>,
) -> Option<Vec<[f64; 4]>> {
    let variants = scaler.scales.len();
    if packed.n_variants() < variants {
        return None;
    }
    Some(
        (0..variants)
            .map(|variant| {
                let mean = 2.0 * scaler.frequencies[variant];
                let inv = scaler.scales[variant].recip();
                let weight = ld_weights.map_or(1.0, |weights| weights[variant]);
                let value = |dosage: f64| (dosage - mean) * inv * weight;
                // Codes 0 to 3: no copy, missing, one copy, two copies.
                [value(0.0), 0.0, value(1.0), value(2.0)]
            })
            .collect(),
    )
}

/// Runs `consume(first_variant, tile)` over every standardized, LD-weighted
/// tile of `source`, from its first variant on.
///
/// Two buffers alternate: a second thread decodes the next tile into the source's own while
/// the caller multiplies the one it was given. The source must hold exactly
/// `expected_variants`, the count the statistics were computed from.
fn for_each_standardized_tile(
    source: &mut dyn VariantBlockSource,
    scaler: &HweScaler,
    ld_weights: Option<&[f64]>,
    expected_variants: usize,
    block_capacity: usize,
    mut consume: impl FnMut(usize, MatRef<'_, f64>),
) -> Result<(), HwePcaError> {
    let n_samples = source.n_samples();
    let (tile_sender, tiles) = sync_channel::<Vec<f64>>(1);
    let (free_sender, free) = sync_channel::<Vec<f64>>(1);
    let spare = vec![0.0; n_samples * block_capacity];
    free_sender.send(spare).expect("the receiver is alive");
    // The solver tells how far its pass has come.
    let silent = Progress::Silent.start(Stage::Components, 0);

    thread::scope(|scope| {
        let reader = scope.spawn(move || {
            source.for_each_block(block_capacity, &silent, &mut |_, block| {
                // Neither channel closes before the source ends, unless the caller has given up.
                let given_up = || HwePcaError::InvalidInput("nobody takes the genotypes any more");
                let tile = std::mem::replace(block, free.recv().map_err(|_| given_up())?);
                tile_sender.send(tile).map_err(|_| given_up())
            })
        });

        // Owned here, so that returning early hangs up on the reading thread.
        let (tiles, free_sender) = (tiles, free_sender);
        let mut processed = 0usize;
        for mut tile in tiles {
            let filled = tile.len() / n_samples;
            if processed + filled > expected_variants {
                return Err(HwePcaError::InvalidInput(
                    "VariantBlockSource returned more variants than observed",
                ));
            }
            scaler.standardize(&mut tile, n_samples, processed, ld_weights);
            consume(processed, as_columns(&mut tile, n_samples).as_ref());
            processed += filled;
            // The reading thread is gone once the source has ended.
            let _ = free_sender.send(tile);
        }
        reader
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        if processed != expected_variants {
            return Err(HwePcaError::InvalidInput(
                "VariantBlockSource terminated early",
            ));
        }
        Ok(())
    })
}

/// The variant statistics and the sample covariance `X·Xᵀ/(n−1)`, from one read of the
/// source.
pub(super) fn statistics_and_covariance(
    source: &mut dyn VariantBlockSource,
    block_capacity: usize,
    progress: Progress,
    n_variants_hint: usize,
    ld_weights: Option<&[f64]>,
) -> Result<(VariantStatistics, Mat<f64>), HwePcaError> {
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();
    let mut covariance = Mat::<f64>::zeros(n_samples, n_samples);
    let stage = progress.start(Stage::AlleleStatistics, n_variants_hint);
    source.for_each_block(block_capacity, &stage, &mut |start, calls| {
        if n_variants_hint > 0 && start + calls.len() / n_samples > n_variants_hint {
            return Err(HwePcaError::InvalidInput(MORE_THAN_HINTED));
        }
        statistics.push_calls(calls, n_samples);
        let scaler = &statistics.scaler;
        scaler.standardize(calls, n_samples, start, ld_weights);
        add_gram_lower(covariance.as_mut(), as_columns(calls, n_samples).as_ref());
        Ok(())
    })?;
    if statistics.len() == 0 {
        return Err(HwePcaError::InvalidInput(NO_VARIANTS));
    }
    let scale = 1.0 / (n_samples as f64 - 1.0);
    for col in 0..n_samples {
        for row in col..n_samples {
            covariance[(row, col)] *= scale;
            covariance[(col, row)] = covariance[(row, col)];
        }
    }
    Ok((statistics, covariance))
}

#[cfg(test)]
mod tests;
