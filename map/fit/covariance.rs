//! Products with the covariance of the standardized genotypes, and the covariance itself
//! where a cohort is small enough to form it.

use crate::map::blocklanczos::BlockOperator;
use crate::map::genotypes::{
    DEFAULT_BLOCK_WIDTH, HardCallPacked, MORE_THAN_HINTED, NO_VARIANTS, VariantBlockSource,
    as_columns, for_each_block,
};
use crate::map::model::{
    HWE_SCALE_FLOOR, HwePcaError, HweScaler, VariantStatistics, apply_ld_weights,
};
use crate::map::packed::{covariance_product, gram_product, serves};
use crate::map::partitioned::{add_gram_lower, add_mul_rows_in_chunks, gram_rows_in_chunks};
use crate::map::progress::{Progress, Stage, StageProgress};
use crate::map::variant_filter::MatchKind;
use faer::prelude::ReborrowMut;
use faer::{Mat, MatMut, MatRef, Par};
use std::ops::Range;
use std::sync::mpsc::sync_channel;
use std::thread;

/// `C = XXᵀ/(n−1)` for the standardized, LD-weighted genotypes `X` of `source`, a column
/// for each variant of `scaler`. Every product reads the genotypes again.
pub(super) struct StandardizedCovarianceOp<'a, S> {
    source: &'a mut S,
    n_samples: usize,
    block_capacity: usize,
    /// Variants each product takes at a time; see [`super::budget::product_chunk_width`].
    product_chunk: usize,
    par: Par,
    scaler: &'a HweScaler,
    ld_weights: Option<&'a [f64]>,
    pub(super) progress: StageProgress,
}

impl<'a, S: VariantBlockSource> StandardizedCovarianceOp<'a, S> {
    pub(super) fn new(
        source: &'a mut S,
        block_capacity: usize,
        product_chunk: usize,
        par: Par,
        scaler: &'a HweScaler,
        ld_weights: Option<&'a [f64]>,
    ) -> Self {
        Self {
            n_samples: source.n_samples(),
            source,
            block_capacity,
            product_chunk,
            par,
            scaler,
            ld_weights,
            progress: Progress::Silent.start(Stage::Components, 0),
        }
    }

    pub(super) fn n_variants(&self) -> usize {
        self.scaler.scales.len()
    }

    fn scale(&self) -> f64 {
        1.0 / ((self.n_samples - 1) as f64)
    }

    /// Runs `product` on the source's 2-bit calls and the standardized value of every
    /// variant at each code. `None` for a source that has no such calls.
    fn with_packed<T>(
        &mut self,
        product: impl FnOnce(&HardCallPacked<'_>, &[[f64; 4]], &StageProgress) -> T,
    ) -> Option<T> {
        self.source.reset().ok()?;
        let packed = self.source.hard_call_packed()?;
        let code_values = packed_code_values(&packed, self.scaler, self.ld_weights)?;
        Some(product(&packed, &code_values, &self.progress))
    }

    /// Whether [`Self::apply_gram`] can be used: only the source's 2-bit calls can be
    /// multiplied from the variants' side.
    pub(super) fn multiplies_in_either_order(&mut self) -> bool {
        let n_samples = self.n_samples;
        self.with_packed(|packed, values, _| serves(packed, n_samples, values.len())) == Some(true)
    }

    /// `image ← X·rhs` and `out ← XᵀX·rhs/(n−1)`, for a block with a row per variant.
    pub(super) fn apply_gram(
        &mut self,
        image: MatMut<'_, f64>,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
    ) -> Result<(), HwePcaError> {
        let scale = self.scale();
        let served = self.with_packed(|packed, values, progress| {
            let advance = |variants| progress.advance(variants);
            gram_product(packed, values, scale, rhs, image, Some(out), &advance)
        });
        if served == Some(true) {
            Ok(())
        } else {
            Err(HwePcaError::Eigen(
                "the packed genotype view stopped serving covariance products".into(),
            ))
        }
    }
}

impl<S: VariantBlockSource> BlockOperator for StandardizedCovarianceOp<'_, S> {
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
        let served = self.with_packed(|packed, values, progress| {
            let factor = factor.as_mut().map(|factor| factor.rb_mut());
            let advance = |variants| progress.advance(variants);
            covariance_product(packed, values, scale, q, out.rb_mut(), factor, &advance)
        });
        if served == Some(true) {
            return Ok(());
        }

        // Every other source decodes tiles of f64.
        let n_variants = self.n_variants();
        let mut projections = Mat::<f64>::zeros(self.block_capacity, q.ncols());
        for_each_standardized_tile(
            self.source,
            self.scaler,
            self.ld_weights,
            n_variants,
            self.block_capacity,
            self.par,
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
                self.progress.advance(start + filled);
            },
        )
    }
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
    // The scaler was estimated from the logically oriented stream, while
    // the view holds physical BED codes: a swapped match maps physical
    // dosage 0 to logical dosage 2, so its code values trade places.
    Some(
        (0..variants)
            .map(|variant| {
                let mean = 2.0 * scaler.frequencies[variant];
                let inv = scaler.scales[variant].max(HWE_SCALE_FLOOR).recip();
                let weight = ld_weights.map_or(1.0, |weights| weights[variant]);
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

fn standardize(
    mut block: MatMut<'_, f64>,
    variants: Range<usize>,
    scaler: &HweScaler,
    ld_weights: Option<&[f64]>,
    par: Par,
) {
    scaler.standardize_block(block.rb_mut(), variants.clone(), par);
    if let Some(weights) = ld_weights {
        apply_ld_weights(block, variants, weights);
    }
}

/// Runs `consume(first_variant, tile)` over every standardized, LD-weighted
/// tile of `source`, from its first variant on.
///
/// Two buffers alternate: a second thread decodes the next tile while the
/// caller multiplies the current one. The stream must hold exactly
/// `expected_variants`, the count the statistics were computed from.
fn for_each_standardized_tile<S: VariantBlockSource>(
    source: &mut S,
    scaler: &HweScaler,
    ld_weights: Option<&[f64]>,
    expected_variants: usize,
    block_capacity: usize,
    par: Par,
    mut consume: impl FnMut(usize, MatRef<'_, f64>),
) -> Result<(), HwePcaError> {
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

    source.reset().map_err(HwePcaError::from_source)?;
    thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok(mut storage) = free.recv() {
                let tile = match source.next_block_into(block_capacity, &mut storage) {
                    // Dropping the sender is what ends the consumer's loop.
                    Ok(0) => return,
                    Ok(filled) => Ok((storage, filled)),
                    Err(error) => Err(HwePcaError::from_source(error)),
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
            standardize(block.rb_mut(), variants.clone(), scaler, ld_weights, par);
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

/// The variant statistics and the sample covariance `X·Xᵀ/(n−1)`, from one read of the
/// source.
pub(super) fn statistics_and_covariance<S: VariantBlockSource>(
    source: &mut S,
    block_capacity: usize,
    par: Par,
    progress: Progress,
    n_variants_hint: usize,
    ld_weights: Option<&[f64]>,
) -> Result<(VariantStatistics, Mat<f64>), HwePcaError> {
    let n_samples = source.n_samples();
    let mut statistics = VariantStatistics::default();
    let mut covariance = Mat::<f64>::zeros(n_samples, n_samples);
    source.reset().map_err(HwePcaError::from_source)?;
    let stage = progress.start(Stage::AlleleStatistics, n_variants_hint);
    for_each_block(source, block_capacity, &stage, |start, values| {
        let mut block = as_columns(values, n_samples);
        let variants = start..start + block.ncols();
        if n_variants_hint > 0 && variants.end > n_variants_hint {
            return Err(HwePcaError::InvalidInput(MORE_THAN_HINTED));
        }
        statistics.push_block(block.as_ref(), par);
        standardize(
            block.rb_mut(),
            variants,
            &statistics.scaler,
            ld_weights,
            par,
        );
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
