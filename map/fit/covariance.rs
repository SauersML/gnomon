//! Products with the covariance of the standardized genotypes, which is never formed for them.

use crate::map::genotypes::{
    DEFAULT_BLOCK_WIDTH, HardCallPacked, MORE_THAN_HINTED, NO_VARIANTS, VariantBlockSource,
    as_columns, for_each_block,
};
use crate::map::model::{
    HWE_SCALE_FLOOR, HwePcaError, HweScaler, VariantStatistics, apply_ld_weights,
};
use crate::map::packed::{covariance_product, gram_product, serves as packed_serves};
use crate::map::partitioned::{add_gram_lower, add_mul_rows_in_chunks, gram_rows_in_chunks};
use crate::map::progress::{Progress, Stage, StageProgress};
use crate::map::variant_filter::MatchKind;
use faer::prelude::ReborrowMut;
use faer::{Mat, MatMut, MatRef, Par};
use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::thread;

pub(super) struct StandardizedCovarianceOp<'a, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    source: Mutex<&'a mut S>,
    pub(super) n_samples: usize,
    block_capacity: usize,
    /// Variants each product takes at a time; see [`super::budget::product_chunk_width`].
    product_chunk: usize,
    scale: f64,
    scaler: HweScaler,
    pub(super) observed_variants: usize,
    ld_weights: Option<Arc<[f64]>>,
    pub(super) progress: StageProgress,
}

impl<'a, S> StandardizedCovarianceOp<'a, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    pub(super) fn new(
        source: &'a mut S,
        block_capacity: usize,
        product_chunk: usize,
        scaler: HweScaler,
        ld_weights: Option<Arc<[f64]>>,
        progress: StageProgress,
    ) -> Self {
        let n_samples = source.n_samples();
        let scale = 1.0 / ((n_samples - 1) as f64);
        Self {
            source: Mutex::new(source),
            n_samples,
            block_capacity,
            product_chunk,
            scale,
            observed_variants: scaler.scales.len(),
            scaler,
            ld_weights,
            progress,
        }
    }

    pub(super) fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Counts one more pass and tells the progress display.
    pub(super) fn begin_pass(&self, passes: &AtomicUsize, max_passes: usize) {
        let pass = passes.fetch_add(1, AtomicOrdering::Relaxed) + 1;
        self.progress.begin_pass(pass, max_passes);
    }

    /// `out ← C·rhs`, and, when `factor` is given, `factor ← Xᵀ·rhs` for the
    /// standardized (and LD-weighted) genotypes `X` with `C = XXᵀ/(n−1)`.
    ///
    /// The second product is not extra work: it is the projection every tile
    /// forms on the way to `C·rhs`, kept instead of overwritten by the next
    /// tile. It is what lets the block solver hand back the loadings'
    /// cross-products without another traversal.
    pub(super) fn apply_with_factor(
        &self,
        mut out: MatMut<'_, f64>,
        mut factor: Option<MatMut<'_, f64>>,
        rhs: MatRef<'_, f64>,
        par: Par,
    ) -> Result<(), HwePcaError> {
        debug_assert_eq!(out.nrows(), self.n_samples);
        debug_assert_eq!(rhs.nrows(), self.n_samples);
        debug_assert!(factor.as_ref().is_none_or(|factor| {
            factor.nrows() == self.observed_variants && factor.ncols() == rhs.ncols()
        }));

        out.fill(0.0);
        if rhs.ncols() == 0 {
            return Ok(());
        }

        // A source that hands out its 2-bit codes takes the whole product from
        // them; see `super::packed`. Every other source decodes f64 tiles.
        if self.try_apply_hardcall_packed(
            out.rb_mut(),
            factor.as_mut().map(|factor| factor.rb_mut()),
            rhs,
        ) {
            return Ok(());
        }

        let mut guard = self
            .source
            .lock()
            .expect("covariance source mutex poisoned");
        let source: &mut S = &mut guard;
        let mut projections = Mat::<f64>::zeros(self.block_capacity, rhs.ncols());
        for_each_standardized_tile(
            source,
            &self.scaler,
            self.ld_weights.as_deref(),
            self.observed_variants,
            self.block_capacity,
            par,
            |start, block| {
                let filled = block.ncols();
                let mut projection = projections.as_mut().subrows_mut(0, filled);
                // Both products take the tile a chunk at a time: its width
                // follows the memory budget and must not decide how any sum is
                // grouped.
                gram_rows_in_chunks(projection.as_mut(), block, rhs, self.product_chunk);
                if let Some(factor) = factor.as_mut() {
                    factor
                        .rb_mut()
                        .submatrix_mut(start, 0, filled, rhs.ncols())
                        .copy_from(projection.as_ref());
                }
                add_mul_rows_in_chunks(
                    out.rb_mut(),
                    block,
                    projection.as_ref(),
                    self.scale,
                    self.product_chunk,
                    DEFAULT_BLOCK_WIDTH,
                );
                self.progress.advance(start + filled);
            },
        )
    }
}

impl<'a, S> StandardizedCovarianceOp<'a, S>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    /// `out ← out + C·rhs`, and `factor ← Xᵀ·rhs` when given, straight from
    /// the source's 2-bit codes; see [`crate::map::packed`]. `false` leaves both
    /// untouched, for a source with no packed view or one that cannot serve
    /// the product.
    fn try_apply_hardcall_packed(
        &self,
        out: MatMut<'_, f64>,
        factor: Option<MatMut<'_, f64>>,
        rhs: MatRef<'_, f64>,
    ) -> bool {
        let mut guard = self
            .source
            .lock()
            .expect("covariance source mutex poisoned");
        let source: &mut S = &mut guard;
        if source.reset().is_err() {
            return false;
        }
        let Some(packed) = source.hard_call_packed() else {
            return false;
        };
        let Some(code_values) = self.packed_code_values(&packed) else {
            return false;
        };
        covariance_product(
            &packed,
            &code_values,
            self.scale,
            rhs,
            out,
            factor,
            &|variants| self.progress.advance(variants),
        )
    }

    /// `image ← X·rhs`, and `out ← XᵀX·rhs/(n−1)` when given, for a block with
    /// a row per observed variant, straight from the source's 2-bit codes; see
    /// [`crate::map::packed::gram_product`]. `false` leaves both untouched, on the
    /// same terms as [`Self::try_apply_hardcall_packed`].
    pub(super) fn try_apply_gram_packed(
        &self,
        image: MatMut<'_, f64>,
        out: Option<MatMut<'_, f64>>,
        rhs: MatRef<'_, f64>,
    ) -> bool {
        let mut guard = self
            .source
            .lock()
            .expect("covariance source mutex poisoned");
        let source: &mut S = &mut guard;
        if source.reset().is_err() {
            return false;
        }
        let Some(packed) = source.hard_call_packed() else {
            return false;
        };
        let Some(code_values) = self.packed_code_values(&packed) else {
            return false;
        };
        gram_product(
            &packed,
            &code_values,
            self.scale,
            rhs,
            image,
            out,
            &|variants| self.progress.advance(variants),
        )
    }

    /// Whether the source hands out a packed view that serves every row and
    /// observed variant, so that products can multiply in either order.
    pub(super) fn packed_gram_available(&self) -> bool {
        let mut guard = self
            .source
            .lock()
            .expect("covariance source mutex poisoned");
        let source: &mut S = &mut guard;
        if source.reset().is_err() {
            return false;
        }
        let Some(packed) = source.hard_call_packed() else {
            return false;
        };
        self.packed_code_values(&packed).is_some()
            && packed_serves(&packed, self.n_samples, self.observed_variants)
    }

    /// The standardized value of every observed variant at each of its 2-bit
    /// codes in `packed`, or `None` when the view or the scaler covers fewer
    /// variants than were observed.
    fn packed_code_values(&self, packed: &HardCallPacked<'_>) -> Option<Vec<[f64; 4]>> {
        let variants = self.observed_variants;
        let freqs = self.scaler.allele_frequencies();
        let scales = self.scaler.variant_scales();
        if packed.n_variants() < variants || freqs.len() < variants || scales.len() < variants {
            return None;
        }
        // The scaler was estimated from the logically oriented stream, while
        // the view holds physical BED codes: a swapped match maps physical
        // dosage 0 to logical dosage 2, so its code values trade places.
        Some(
            (0..variants)
                .map(|variant| {
                    let mean = 2.0 * freqs[variant];
                    let inv = scales[variant].max(HWE_SCALE_FLOOR).recip();
                    let weight = self
                        .ld_weights
                        .as_deref()
                        .map_or(1.0, |weights| weights[variant]);
                    let value = |dosage: f64| (dosage - mean) * inv * weight;
                    let (zero, one, two) = (value(0.0), value(1.0), value(2.0));
                    // Codes 0 to 3: no copy, missing, one copy, two copies.
                    match packed.match_kind(variant) {
                        MatchKind::Swap => [two, 0.0, one, zero],
                        _ => [zero, 0.0, one, two],
                    }
                })
                .collect(),
        )
    }
}

/// Runs `consume(first_variant, tile)` over every standardized, LD-weighted
/// tile of `source`, from its first variant on.
///
/// Two buffers alternate: a second thread decodes the next tile while the
/// caller multiplies the current one. The stream must hold exactly
/// `expected_variants`, the count the statistics were computed from.
fn for_each_standardized_tile<S>(
    source: &mut S,
    scaler: &HweScaler,
    ld_weights: Option<&[f64]>,
    expected_variants: usize,
    block_capacity: usize,
    par: Par,
    mut consume: impl FnMut(usize, MatRef<'_, f64>),
) -> Result<(), HwePcaError>
where
    S: VariantBlockSource + Send,
    S::Error: Error + Send + Sync + 'static,
{
    const BUFFERS: usize = 2;
    let n_samples = source.n_samples();
    // A buffer, and how many variants of it are filled.
    let (tile_sender, tiles) = sync_channel::<Result<(Vec<f64>, usize), HwePcaError>>(BUFFERS);
    let (free_sender, free) = sync_channel::<Vec<f64>>(BUFFERS);
    for _ in 0..BUFFERS {
        free_sender
            .send(vec![0.0f64; n_samples * block_capacity])
            .expect("the receiver is alive");
    }

    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;
    thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(mut storage) = free.recv() {
                let tile = match source.next_block_into(block_capacity, &mut storage) {
                    // Dropping the sender is what ends the consumer's loop.
                    Ok(0) => return,
                    Ok(filled) => Ok((storage, filled)),
                    Err(error) => Err(HwePcaError::Source(Box::new(error))),
                };
                let failed = tile.is_err();
                if tile_sender.send(tile).is_err() || failed {
                    return;
                }
            }
        });

        // Owned here, so that returning early hangs up on the reading thread.
        let (tiles, free_sender) = (tiles, free_sender);
        let mut processed = 0usize;
        for tile in tiles.iter() {
            let (mut storage, filled) = tile?;
            let variants = processed..processed + filled;
            if variants.end > expected_variants {
                return Err(HwePcaError::InvalidInput(
                    "VariantBlockSource returned more variants than observed",
                ));
            }
            let mut block = as_columns(&mut storage[..n_samples * filled], n_samples);
            scaler.standardize_block(block.rb_mut(), variants.clone(), par);
            if let Some(weights) = ld_weights {
                apply_ld_weights(block.rb_mut(), variants.clone(), weights);
            }
            consume(processed, block.as_ref());
            processed = variants.end;
            // The reading thread is gone once the stream has ended.
            let _ = free_sender.send(storage);
        }
        if processed != expected_variants {
            return Err(HwePcaError::InvalidInput(
                "VariantBlockSource terminated early",
            ));
        }
        Ok(())
    })
}

/// The variant statistics and the lower triangle of the sample covariance
/// `X·Xᵀ/(n−1)`, from one read of the source.
pub(super) fn compute_stats_and_covariance_blockwise<S>(
    source: &mut S,
    block_capacity: usize,
    par: Par,
    progress: Progress,
    n_variants_hint: usize,
    ld_weights: Option<Arc<[f64]>>,
) -> Result<(VariantStatistics, Mat<f64>), HwePcaError>
where
    S: VariantBlockSource,
    S::Error: Error + Send + Sync + 'static,
{
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();
    let mut covariance = Mat::<f64>::zeros(n_samples, n_samples);
    source
        .reset()
        .map_err(|err| HwePcaError::Source(Box::new(err)))?;
    let stats_progress = progress.start(Stage::AlleleStatistics, n_variants_hint);
    for_each_block(source, block_capacity, &stats_progress, |start, values| {
        let mut block = as_columns(values, n_samples);
        let variants = start..start + block.ncols();
        if n_variants_hint > 0 && variants.end > n_variants_hint {
            return Err(HwePcaError::InvalidInput(MORE_THAN_HINTED));
        }
        statistics.push_block(block.as_ref(), par);
        statistics
            .scaler
            .standardize_block(block.rb_mut(), variants.clone(), par);
        if let Some(weights) = &ld_weights {
            apply_ld_weights(block.rb_mut(), variants, weights);
        }
        add_gram_lower(covariance.as_mut(), block.as_ref());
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
