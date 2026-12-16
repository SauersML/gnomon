//! Products with the standardized genotypes, taken straight from 2-bit calls.
//!
//! # One kernel for both directions
//!
//! Off missing calls a standardized genotype is linear in its dosage,
//! `z = base + step·d` with `d` in {0, 1, 2}, and a missing call is the mean
//! dosage. So `Xᵀ·Q` needs only `Σ d·q` over the rows and `X·P` only
//! `Σ d·(step·p)` over the variants: sums whose weights are 0, 1 or 2.
//!
//! Eight terms at a time, such a sum is two table rows. With `once` the terms
//! whose dosage is at least one and `twice` those whose dosage is two, both as
//! bytes, it is `table[once] + table[twice]`, where `table` holds the sum of
//! every subset of the eight. [`accumulate`] adds those two rows, and is the
//! whole inner loop of both products: for `Xᵀ·Q` a table covers eight rows of
//! `Q` and serves every variant of a tile, for `X·P` it covers eight variants'
//! images and serves every row of a leaf. A table is built where it is used and
//! stays in the core's own cache.
//!
//! Each variant counts the allele that makes its commoner homozygote dosage
//! zero, so no sum is a small difference of large ones.
//!
//! # The same bits on every machine
//!
//! The kernels only add, and multiply once a missing call, so vector width cannot
//! reach the answer. Leaves, tiles and slabs are fixed by the shape of the
//! product, partial sums merge in a fixed order, and rayon decides only which
//! thread computes which.
//!
//! # Single and double precision
//!
//! [`Precision::Single`] keeps the running sums of one leaf by one tile in f32,
//! a few hundred additions, and carries them on in f64. Such a product is within
//! [`SINGLE_PRODUCT_ERROR`] of the exact one, and twice as many columns fit a
//! vector. The block solver asks for it once an error of that size can no
//! longer reach its answer.

use super::fit::{HardCallPacked, even_bits};
use faer::{MatMut, MatRef};
use rayon::prelude::*;
use std::ops::{Add, Range};
use std::sync::{Mutex, MutexGuard};

/// Rows per leaf, a multiple of the 32 calls in a word.
pub(crate) const LEAF_ROWS: usize = 1024;

/// Variants per tile, a multiple of [`GROUP`].
const TILE_VARIANTS: usize = 1024;

/// Terms one table covers, and the subsets of them it holds.
const GROUP: usize = 8;
const SUBSETS: usize = 1 << GROUP;

/// Block columns are padded to a multiple of this many.
pub(crate) const COLUMN_STEP: usize = 16;

/// Bytes of a table row, which holds as many block columns as fit. A whole table
/// is 256 of them and has to stay in the first-level cache beside a few sums.
const TABLE_ROW_BYTES: usize = 64;

/// Independent tasks to have in flight. A cohort of few leaves takes several
/// tiles at once to reach it. It moves work between threads, never a sum.
const TASKS: usize = 128;

const CALLS_PER_WORD: usize = 32;
const LEAF_WORDS: usize = LEAF_ROWS / CALLS_PER_WORD;
const LEAF_GROUPS: usize = LEAF_ROWS / GROUP;

/// Variants whose masks are gathered before they are stored: a cache line's
/// worth for each group of rows.
const GATHERED: usize = 32;
const EVEN_BITS: u64 = 0x5555_5555_5555_5555;

/// Bound on the error of a single-precision product, relative to the norm of
/// the operator, that callers may plan with. Ordinary blocks stay near 2e-7.
///
/// A constant column is the worst, since its running sums never cancel and
/// round alike in every leaf: 5e-6 on 2,107 samples by 2,125 independent
/// variants, and more on more samples. The solver has none to give. A
/// standardized variant sums to zero, so every image, and with it every block
/// after the first, is orthogonal to the constant.
pub(crate) const SINGLE_PRODUCT_ERROR: f64 = 1.0e-5;

/// The arithmetic of the running sums; see the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precision {
    Single,
    Double,
}

trait Real: Copy + Default + Send + Sync + Add<Output = Self> {
    /// Block columns of one table row.
    const COLUMNS: usize = TABLE_ROW_BYTES / size_of::<Self>();
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

/// `z = base + step·d` for one variant, and `mean`, the dosage at which `z` is
/// zero. `d` counts copies of the allele code 11 carries, or of the other one
/// when `flipped`.
#[derive(Clone, Copy)]
struct Coding {
    base: f64,
    step: f64,
    mean: f64,
    flipped: bool,
}

impl Coding {
    fn new(values: &[f64; 4]) -> Self {
        let [zero, one, two] = [values[0], values[2], values[3]];
        let flipped = two.abs() < zero.abs();
        let base = if flipped { two } else { zero };
        let step = one - base;
        let mean = if step == 0.0 { 0.0 } else { -base / step };
        Self {
            base,
            step,
            mean,
            flipped,
        }
    }

    /// Splits a leaf's `words` into its masks. `valid` has the even bit of every
    /// call to keep.
    #[inline(always)]
    fn split(&self, words: &[u64; LEAF_WORDS], valid: &[u64; LEAF_WORDS], out: &mut LeafMasks) {
        // Counting the other allele swaps codes 00 and 11 and keeps 10 and 01.
        let flip = if self.flipped { !0 } else { 0 };
        for index in 0..LEAF_WORDS {
            let word = words[index];
            let differ = (word ^ (word >> 1)) & EVEN_BITS;
            let word = word ^ (flip & !(differ | (differ << 1)));
            let (low, high) = (word, word >> 1);
            let once = even_bits(high & valid[index]) as u32;
            let twice = even_bits(high & low & valid[index]) as u32;
            out.once[4 * index..4 * index + 4].copy_from_slice(&once.to_le_bytes());
            out.twice[4 * index..4 * index + 4].copy_from_slice(&twice.to_le_bytes());
            out.missing[index] = low & !high & valid[index];
        }
    }
}

/// One variant's calls in a leaf. Bit `r` of byte `g` is row `8·g + r`.
struct LeafMasks {
    /// Dosage at least one.
    once: [u8; LEAF_GROUPS],
    /// Dosage two.
    twice: [u8; LEAF_GROUPS],
    /// Missing, two bits a call as in the packed words.
    missing: [u64; LEAF_WORDS],
}

impl LeafMasks {
    fn new() -> Self {
        Self {
            once: [0; LEAF_GROUPS],
            twice: [0; LEAF_GROUPS],
            missing: [0; LEAF_WORDS],
        }
    }

    /// Appends `(row, member)` for every missing call.
    #[inline(always)]
    fn note_missing(&self, member: usize, missing: &mut Vec<(u32, u32)>) {
        for (index, &absent) in self.missing.iter().enumerate() {
            let mut absent = absent;
            while absent != 0 {
                let row = index * CALLS_PER_WORD + absent.trailing_zeros() as usize / 2;
                absent &= absent - 1;
                missing.push((row as u32, member as u32));
            }
        }
    }
}

/// The even bit of every call a leaf of `count` rows holds.
fn valid_calls(count: usize) -> [u64; LEAF_WORDS] {
    std::array::from_fn(|index| match count.saturating_sub(index * CALLS_PER_WORD) {
        0 => 0,
        calls if calls >= CALLS_PER_WORD => EVEN_BITS,
        calls => EVEN_BITS & ((1u64 << (2 * calls)) - 1),
    })
}

/// Where each leaf's logical rows sit among the packed physical ones.
enum Rows<'a> {
    Whole {
        bytes_needed: usize,
    },
    /// A strictly increasing subset: the retained lanes of every byte, and the
    /// byte and lane each leaf starts at.
    Selected {
        masks: &'a [u8],
        starts: Vec<(usize, u32)>,
        bytes_needed: usize,
    },
}

impl<'a> Rows<'a> {
    fn new(packed: &'a HardCallPacked<'_>, n_samples: usize) -> Option<Self> {
        match (packed.sample_selection(), packed.sample_byte_masks()) {
            (None, None) => Some(Self::Whole {
                bytes_needed: n_samples.div_ceil(4),
            }),
            (Some(selection), Some(masks)) => {
                let bytes_needed = selection.last().map_or(0, |&last| last / 4 + 1);
                if selection.len() != n_samples || masks.len() < bytes_needed {
                    return None;
                }
                let starts = selection
                    .iter()
                    .step_by(LEAF_ROWS)
                    .map(|&physical| (physical / 4, (physical % 4) as u32))
                    .collect();
                Some(Self::Selected {
                    masks,
                    starts,
                    bytes_needed,
                })
            }
            _ => None,
        }
    }

    fn bytes_needed(&self) -> usize {
        match self {
            Self::Whole { bytes_needed } | Self::Selected { bytes_needed, .. } => *bytes_needed,
        }
    }

    /// The `count` calls of `leaf`, 32 a word. Bits past the last call are
    /// unspecified.
    #[inline(always)]
    fn words(&self, bytes: &[u8], leaf: usize, count: usize, words: &mut [u64; LEAF_WORDS]) {
        match self {
            Self::Whole { .. } => {
                let bytes = &bytes[leaf * LEAF_ROWS / 4..][..count.div_ceil(4)];
                let (full, tail) = bytes.as_chunks::<8>();
                for (word, chunk) in words.iter_mut().zip(full) {
                    *word = u64::from_le_bytes(*chunk);
                }
                if !tail.is_empty() {
                    let mut last = [0u8; 8];
                    last[..tail.len()].copy_from_slice(tail);
                    words[full.len()] = u64::from_le_bytes(last);
                }
            }
            Self::Selected { masks, starts, .. } => {
                let (first_byte, first_lane) = starts[leaf];
                select_words(bytes, masks, first_byte, first_lane, count, words);
            }
        }
    }
}

/// Packs the retained calls from `first_lane` of `first_byte` on into words.
#[inline(always)]
fn select_words(
    bytes: &[u8],
    masks: &[u8],
    first_byte: usize,
    first_lane: u32,
    count: usize,
    words: &mut [u64],
) {
    let mut lanes = masks[first_byte] & (0b1111u8 << first_lane);
    let mut index = first_byte;
    let mut written = 0usize;
    let mut word = 0u64;
    while written < count {
        let byte = bytes[index];
        if lanes == 0b1111 && written % CALLS_PER_WORD <= CALLS_PER_WORD - 4 {
            word |= u64::from(byte) << (2 * (written % CALLS_PER_WORD));
            written += 4;
            if written % CALLS_PER_WORD == 0 {
                words[written / CALLS_PER_WORD - 1] = word;
                word = 0;
            }
        } else {
            while lanes != 0 && written < count {
                let lane = lanes.trailing_zeros();
                lanes &= lanes - 1;
                let code = u64::from((byte >> (2 * lane)) & 0b11);
                word |= code << (2 * (written % CALLS_PER_WORD));
                written += 1;
                if written % CALLS_PER_WORD == 0 {
                    words[written / CALLS_PER_WORD - 1] = word;
                    word = 0;
                }
            }
        }
        index += 1;
        if written < count {
            lanes = masks[index];
        }
    }
    // Four retained calls are taken whole, so `written` can pass `count`.
    let last = count.div_ceil(CALLS_PER_WORD) - 1;
    if written.div_ceil(CALLS_PER_WORD) - 1 == last && written % CALLS_PER_WORD != 0 {
        words[last] = word;
    }
}

/// Transposes an 8 × 8 bit matrix: bit `c` of byte `r` goes to bit `r` of
/// byte `c`.
#[inline(always)]
fn transpose_bits(mut x: u64) -> u64 {
    let swap = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= swap ^ (swap << 7);
    let swap = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= swap ^ (swap << 14);
    let swap = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ swap ^ (swap << 28)
}

/// `table[s] ← Σ_{i in s} rows[i]` for every subset `s` of `rows`.
#[inline(always)]
fn build_table<T: Real, const W: usize>(rows: &[&[T; W]], table: &mut [[T; W]]) {
    table[0] = [T::default(); W];
    for (bit, row) in rows.iter().enumerate() {
        let (known, fresh) = table.split_at_mut(1 << bit);
        for (slot, prior) in fresh.iter_mut().zip(known.iter()) {
            for column in 0..W {
                slot[column] = prior[column] + row[column];
            }
        }
    }
}

/// `sums[i] ← sums[i] + table[once_i] + table[twice_i]`, with `once` the low
/// byte of a mask and `twice` the high one.
#[inline(always)]
fn accumulate<T: Real, const W: usize>(
    sums: &mut [[T; W]],
    masks: &[u16],
    table: &[[T; W]; SUBSETS],
) {
    for (sum, &mask) in sums.iter_mut().zip(masks) {
        let once = &table[usize::from(mask & 0xFF)];
        let twice = &table[usize::from(mask >> 8)];
        for column in 0..W {
            sum[column] = sum[column] + (once[column] + twice[column]);
        }
    }
}

#[inline(always)]
fn row<T, const W: usize>(rows: &[T], index: usize, stride: usize, first: usize) -> &[T; W] {
    rows[index * stride + first..][..W]
        .try_into()
        .expect("a padded row holds the whole column group")
}

/// Runs a block with the column count as a constant, so its loops compile to
/// whole vectors.
macro_rules! by_columns {
    ($columns:expr, $W:ident => $body:block) => {
        match $columns {
            8 => {
                const $W: usize = 8;
                $body
            }
            16 => {
                const $W: usize = 16;
                $body
            }
            32 => {
                const $W: usize = 32;
                $body
            }
            other => unreachable!("a column group of {other}"),
        }
    };
}

/// One worker's buffers.
struct Scratch<T> {
    masks: Vec<u16>,
    /// `(row in leaf, variant in tile)` of every missing call.
    missing: Vec<(u32, u32)>,
    table: Vec<T>,
    sums: Vec<T>,
}

/// The per-variant rows `X·P` adds: `step·p` a dosage, and `-base·p` for a
/// missing call, which cancels the base every row is given at the end.
struct Images<'i, T> {
    steps: &'i [T],
    imputed: &'i [T],
}

/// A packed view and a block shape, checked and sized once.
struct Product<'a> {
    rows: Rows<'a>,
    slices: Vec<&'a [u8]>,
    codings: Vec<Coding>,
    n_samples: usize,
    /// Columns of a padded row.
    stride: usize,
    /// `(first column, columns)` of every table's column group.
    groups: Vec<(usize, usize)>,
    leaves: usize,
    leaves_per_slab: usize,
    slabs: usize,
    /// Tiles taken at once.
    batch_tiles: usize,
    level: Level,
}

impl<'a> Product<'a> {
    /// `None` when the view cannot serve `n_samples` rows of every variant.
    /// Every count here is at least one.
    fn new<T: Real>(
        packed: &'a HardCallPacked<'_>,
        code_values: &[[f64; 4]],
        n_samples: usize,
        width: usize,
    ) -> Option<Self> {
        let rows = Rows::new(packed, n_samples)?;
        let slices = (0..code_values.len())
            .map(|variant| packed.slice(variant, 1))
            .collect::<Option<Vec<&[u8]>>>()?;
        if slices.iter().any(|bytes| bytes.len() < rows.bytes_needed()) {
            return None;
        }
        let stride = width.next_multiple_of(COLUMN_STEP);
        let groups = (0..stride)
            .step_by(T::COLUMNS)
            .map(|first| (first, T::COLUMNS.min(stride - first)))
            .collect();
        let leaves = n_samples.div_ceil(LEAF_ROWS);
        let leaves_per_slab = leaves.div_ceil(TASKS);
        Some(Self {
            rows,
            slices,
            codings: code_values.iter().map(Coding::new).collect(),
            n_samples,
            stride,
            groups,
            leaves,
            leaves_per_slab,
            slabs: leaves.div_ceil(leaves_per_slab),
            batch_tiles: (TASKS / leaves).clamp(1, TASKS),
            level: Level::detect(),
        })
    }

    fn leaf_count(&self, leaf: usize) -> usize {
        LEAF_ROWS.min(self.n_samples - leaf * LEAF_ROWS)
    }

    fn scratch<T: Real>(&self) -> Vec<Mutex<Scratch<T>>> {
        let side = LEAF_ROWS.max(TILE_VARIANTS);
        (0..rayon::current_num_threads().max(1))
            .map(|_| {
                Mutex::new(Scratch {
                    masks: vec![0; LEAF_GROUPS * TILE_VARIANTS],
                    missing: Vec::new(),
                    table: vec![T::default(); SUBSETS * T::COLUMNS],
                    sums: vec![T::default(); side * self.stride],
                })
            })
            .collect()
    }

    /// The batches of variants a pass takes in turn. While `work` has one, a
    /// second thread touches the next one's pages in file order, so a file
    /// larger than memory is read ahead of the arithmetic.
    fn for_each_batch(&self, mut work: impl FnMut(Range<usize>)) {
        let variants = self.slices.len();
        let step = self.batch_tiles * TILE_VARIANTS;
        for first in (0..variants).step_by(step) {
            let end = (first + step).min(variants);
            let next = &self.slices[end..(end + step).min(variants)];
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    for bytes in next {
                        for page in bytes.chunks(4096) {
                            std::hint::black_box(page[0]);
                        }
                    }
                });
                work(first..end);
            });
        }
    }

    /// `images ← Xᵀ·Q` for `variants`, a padded row each. `q` holds `Q` by rows
    /// and `totals` its column sums.
    fn project<T: Real>(
        &self,
        variants: Range<usize>,
        q: &[T],
        totals: &[f64],
        scratch: &[Mutex<Scratch<T>>],
        partials: &mut [f64],
        images: &mut [f64],
    ) {
        let stride = self.stride;
        let first = variants.start;
        let partial_len = TILE_VARIANTS * stride;
        let tiles = variants.len().div_ceil(TILE_VARIANTS);
        partials[..tiles * self.slabs * partial_len]
            .par_chunks_mut(partial_len)
            .enumerate()
            .for_each(|(task, partial)| {
                let (tile, slab) = (task / self.slabs, task % self.slabs);
                let start = first + tile * TILE_VARIANTS;
                let members = start..(start + TILE_VARIANTS).min(variants.end);
                let partial = &mut partial[..members.len() * stride];
                partial.fill(0.0);
                let mut scratch = worker(scratch);
                let leaves = slab * self.leaves_per_slab..(slab + 1) * self.leaves_per_slab;
                for leaf in leaves.start..leaves.end.min(self.leaves) {
                    self.level
                        .project_leaf(self, members.clone(), leaf, q, partial, &mut scratch);
                }
            });
        let partials = &*partials;
        images[..variants.len() * stride]
            .par_chunks_mut(stride)
            .with_min_len(GROUP)
            .enumerate()
            .for_each(|(offset, image)| {
                let (tile, local) = (offset / TILE_VARIANTS, offset % TILE_VARIANTS);
                image.fill(0.0);
                for slab in 0..self.slabs {
                    let partial = &partials[(tile * self.slabs + slab) * partial_len..];
                    for (sum, value) in image.iter_mut().zip(&partial[local * stride..]) {
                        *sum += value;
                    }
                }
                let Coding { base, step, .. } = self.codings[first + offset];
                for (value, total) in image.iter_mut().zip(totals) {
                    *value = base * total + step * *value;
                }
            });
    }

    /// `out ← out + scale·X·P` less the base every row shares, which goes into
    /// `shared`, for the images `P` of `variants`. `out` holds padded rows.
    #[allow(clippy::too_many_arguments)]
    fn scatter<T: Real>(
        &self,
        variants: Range<usize>,
        images: &[f64],
        scale: f64,
        scratch: &[Mutex<Scratch<T>>],
        partials: &mut Vec<T>,
        out: &mut [f64],
        shared: &mut [f64],
    ) {
        let stride = self.stride;
        let scaled = |factor: fn(&Coding) -> f64| -> Vec<T> {
            images[..variants.len() * stride]
                .par_chunks(stride)
                .zip(&self.codings[variants.clone()])
                .flat_map_iter(|(image, coding)| {
                    let factor = scale * factor(coding);
                    image.iter().map(move |value| T::from_f64(factor * value))
                })
                .collect()
        };
        let steps = scaled(|coding| coding.step);
        let imputed = scaled(|coding| -coding.base);
        for (image, coding) in images.chunks(stride).zip(&self.codings[variants.clone()]) {
            for (sum, value) in shared.iter_mut().zip(image) {
                *sum += scale * coding.base * value;
            }
        }
        let images = Images {
            steps: &steps,
            imputed: &imputed,
        };
        let tiles = variants.len().div_ceil(TILE_VARIANTS);
        let tile_range = |tile: usize| {
            let start = variants.start + tile * TILE_VARIANTS;
            start..(start + TILE_VARIANTS).min(variants.end)
        };
        let leaf_len = LEAF_ROWS * stride;

        if tiles == 1 {
            out.par_chunks_mut(leaf_len)
                .enumerate()
                .for_each(|(leaf, out)| {
                    let mut scratch = worker(scratch);
                    let mut sums = std::mem::take(&mut scratch.sums);
                    let sums_here = &mut sums[..out.len()];
                    self.level.scatter_leaf(
                        self,
                        tile_range(0),
                        variants.start,
                        leaf,
                        &images,
                        sums_here,
                        &mut scratch,
                    );
                    self.add_leaf(sums_here, out);
                    scratch.sums = sums;
                });
            return;
        }

        // Too few leaves to keep the threads busy: every tile gets its own sums
        // over every row, and the tiles are added in order afterwards.
        partials.resize(tiles * self.leaves * leaf_len, T::default());
        partials
            .par_chunks_mut(leaf_len)
            .enumerate()
            .for_each(|(task, sums)| {
                let (tile, leaf) = (task / self.leaves, task % self.leaves);
                let mut scratch = worker(scratch);
                self.level.scatter_leaf(
                    self,
                    tile_range(tile),
                    variants.start,
                    leaf,
                    &images,
                    &mut sums[..self.leaf_count(leaf) * stride],
                    &mut scratch,
                );
            });
        let partials = &*partials;
        out.par_chunks_mut(leaf_len)
            .enumerate()
            .for_each(|(leaf, out)| {
                for tile in 0..tiles {
                    let first = (tile * self.leaves + leaf) * leaf_len;
                    self.add_leaf(&partials[first..first + out.len()], out);
                }
            });
    }

    /// Adds a leaf's sums, a block of rows a column group, to its padded rows.
    fn add_leaf<T: Real>(&self, sums: &[T], out: &mut [f64]) {
        let rows = out.len() / self.stride;
        for &(first, columns) in &self.groups {
            let sums = &sums[first * rows..][..columns * rows];
            for (out, sums) in out
                .chunks_exact_mut(self.stride)
                .zip(sums.chunks_exact(columns))
            {
                for (out, sum) in out[first..first + columns].iter_mut().zip(sums) {
                    *out += sum.to_f64();
                }
            }
        }
    }

    /// A leaf's `Σ d·q` for the variants `members`, added to `partial`.
    #[inline(always)]
    fn project_leaf<T: Real>(
        &self,
        members: Range<usize>,
        leaf: usize,
        q: &[T],
        partial: &mut [f64],
        scratch: &mut Scratch<T>,
    ) {
        let count = self.leaf_count(leaf);
        let variants = members.len();
        let codings = &self.codings[members.clone()];
        let Scratch {
            masks,
            missing,
            table,
            sums,
        } = scratch;
        missing.clear();
        let valid = valid_calls(count);
        let mut words = [0u64; LEAF_WORDS];
        let mut split = LeafMasks::new();
        // Written straight to `masks`, one variant's groups lie a tile apart and
        // fall into a few sets of the cache.
        let mut gathered = [[0u16; GATHERED]; LEAF_GROUPS];
        for (block, (slices, block_codings)) in self.slices[members]
            .chunks(GATHERED)
            .zip(codings.chunks(GATHERED))
            .enumerate()
        {
            let first = block * GATHERED;
            for (lane, (bytes, coding)) in slices.iter().zip(block_codings).enumerate() {
                self.rows.words(bytes, leaf, count, &mut words);
                coding.split(&words, &valid, &mut split);
                for (group, gathered) in gathered.iter_mut().enumerate() {
                    gathered[lane] = u16::from_le_bytes([split.once[group], split.twice[group]]);
                }
                split.note_missing(first + lane, missing);
            }
            for (masks, gathered) in masks.chunks_exact_mut(variants).zip(&gathered) {
                masks[first..first + slices.len()].copy_from_slice(&gathered[..slices.len()]);
            }
        }
        let q = &q[leaf * LEAF_ROWS * self.stride..][..count * self.stride];
        for &(first, columns) in &self.groups {
            by_columns!(columns, W => {
                let (table, _) = table[..SUBSETS * W].as_chunks_mut::<W>();
                let table: &mut [[T; W]; SUBSETS] =
                    table.try_into().expect("the table holds every subset");
                let (sums, _) = sums[..variants * W].as_chunks_mut::<W>();
                sums.fill([T::default(); W]);
                for (group, masks) in masks[..count.div_ceil(GROUP) * variants]
                    .chunks_exact(variants)
                    .enumerate()
                {
                    let zero = [T::default(); W];
                    let mut rows = [&zero; GROUP];
                    let members = GROUP.min(count - group * GROUP);
                    for (offset, slot) in rows[..members].iter_mut().enumerate() {
                        *slot = row(q, group * GROUP + offset, self.stride, first);
                    }
                    build_table(&rows[..members], table);
                    accumulate(sums, masks, table);
                }
                // Not onto `sums`: they are at their largest by now, and equal
                // terms would all round the same way.
                for &(sample, variant) in missing.iter() {
                    let variant = variant as usize;
                    let mean = codings[variant].mean;
                    let values: &[T; W] = row(q, sample as usize, self.stride, first);
                    let partial = &mut partial[variant * self.stride + first..][..W];
                    for (partial, value) in partial.iter_mut().zip(values) {
                        *partial += mean * value.to_f64();
                    }
                }
                for (partial, sums) in partial.chunks_exact_mut(self.stride).zip(sums.iter()) {
                    for (partial, sum) in partial[first..first + W].iter_mut().zip(sums) {
                        *partial += sum.to_f64();
                    }
                }
            });
        }
    }

    /// `sums ← Σ d·(step·p)` for a leaf's rows over the variants `members`, a
    /// block of rows for every column group. `images` starts at `first_image`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn scatter_leaf<T: Real>(
        &self,
        members: Range<usize>,
        first_image: usize,
        leaf: usize,
        images: &Images<'_, T>,
        sums: &mut [T],
        scratch: &mut Scratch<T>,
    ) {
        let count = self.leaf_count(leaf);
        let Scratch {
            masks,
            missing,
            table,
            ..
        } = scratch;
        let valid = valid_calls(count);
        let mut words = [0u64; LEAF_WORDS];
        let mut split = LeafMasks::new();
        sums.fill(T::default());
        for start in members.clone().step_by(GROUP) {
            let group = start..(start + GROUP).min(members.end);
            missing.clear();
            // 8 × 8 blocks of calls, a variant to a byte.
            let (mut once, mut twice) = ([0u64; LEAF_GROUPS], [0u64; LEAF_GROUPS]);
            for (offset, variant) in group.clone().enumerate() {
                self.rows
                    .words(self.slices[variant], leaf, count, &mut words);
                self.codings[variant].split(&words, &valid, &mut split);
                for block in 0..LEAF_GROUPS {
                    once[block] |= u64::from(split.once[block]) << (8 * offset);
                    twice[block] |= u64::from(split.twice[block]) << (8 * offset);
                }
                split.note_missing(offset, missing);
            }
            for (masks, (once, twice)) in masks[..LEAF_ROWS]
                .chunks_exact_mut(GROUP)
                .zip(once.iter().zip(&twice))
            {
                let once = transpose_bits(*once).to_le_bytes();
                let twice = transpose_bits(*twice).to_le_bytes();
                for row in 0..GROUP {
                    masks[row] = u16::from_le_bytes([once[row], twice[row]]);
                }
            }
            let masks = &masks[..count];
            let image = start - first_image;
            for &(first, columns) in &self.groups {
                let sums = &mut sums[first * count..][..columns * count];
                by_columns!(columns, W => {
                    let (table, _) = table[..SUBSETS * W].as_chunks_mut::<W>();
                    let table: &mut [[T; W]; SUBSETS] =
                        table.try_into().expect("the table holds every subset");
                    let (sums, _) = sums.as_chunks_mut::<W>();
                    let zero = [T::default(); W];
                    let mut rows = [&zero; GROUP];
                    for (offset, slot) in rows[..group.len()].iter_mut().enumerate() {
                        *slot = row(images.steps, image + offset, self.stride, first);
                    }
                    build_table(&rows[..group.len()], table);
                    accumulate(sums, masks, table);
                    for &(sample, offset) in missing.iter() {
                        let values: &[T; W] =
                            row(images.imputed, image + offset as usize, self.stride, first);
                        let sum = &mut sums[sample as usize];
                        for column in 0..W {
                            sum[column] = sum[column] + values[column];
                        }
                    }
                });
            }
        }
    }
}

/// The vector instructions the kernels are compiled for. They decide speed
/// alone: the kernels only add and multiply, in one order.
#[derive(Clone, Copy)]
enum Level {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Level {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
        }
        Self::Portable
    }

    fn project_leaf<T: Real>(
        self,
        product: &Product<'_>,
        members: Range<usize>,
        leaf: usize,
        q: &[T],
        partial: &mut [f64],
        scratch: &mut Scratch<T>,
    ) {
        match self {
            Self::Portable => product.project_leaf(members, leaf, q, partial, scratch),
            // SAFETY: `detect` saw these instructions on this CPU.
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe {
                project_leaf_avx2(product, members, leaf, q, partial, scratch);
            },
            // SAFETY: `detect` saw these instructions on this CPU.
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => unsafe {
                project_leaf_avx512(product, members, leaf, q, partial, scratch);
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_leaf<T: Real>(
        self,
        product: &Product<'_>,
        members: Range<usize>,
        first_image: usize,
        leaf: usize,
        images: &Images<'_, T>,
        sums: &mut [T],
        scratch: &mut Scratch<T>,
    ) {
        match self {
            Self::Portable => {
                product.scatter_leaf(members, first_image, leaf, images, sums, scratch);
            }
            // SAFETY: `detect` saw these instructions on this CPU.
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe {
                scatter_leaf_avx2(product, members, first_image, leaf, images, sums, scratch);
            },
            // SAFETY: `detect` saw these instructions on this CPU.
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => unsafe {
                scatter_leaf_avx512(product, members, first_image, leaf, images, sums, scratch);
            },
        }
    }
}

macro_rules! compiled_for {
    ($features:tt, $project:ident, $scatter:ident) => {
        /// # Safety
        /// The CPU must support the enabled features.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $features)]
        unsafe fn $project<T: Real>(
            product: &Product<'_>,
            members: Range<usize>,
            leaf: usize,
            q: &[T],
            partial: &mut [f64],
            scratch: &mut Scratch<T>,
        ) {
            product.project_leaf(members, leaf, q, partial, scratch);
        }

        /// # Safety
        /// The CPU must support the enabled features.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $features)]
        unsafe fn $scatter<T: Real>(
            product: &Product<'_>,
            members: Range<usize>,
            first_image: usize,
            leaf: usize,
            images: &Images<'_, T>,
            sums: &mut [T],
            scratch: &mut Scratch<T>,
        ) {
            product.scatter_leaf(members, first_image, leaf, images, sums, scratch);
        }
    };
}
compiled_for!("avx2", project_leaf_avx2, scatter_leaf_avx2);
compiled_for!(
    "avx512f,avx512bw,avx512vl",
    project_leaf_avx512,
    scatter_leaf_avx512
);

/// The calling worker's buffers. Nothing that holds them waits on rayon, so a
/// worker cannot be asked for them twice.
fn worker<T>(scratch: &[Mutex<Scratch<T>>]) -> MutexGuard<'_, Scratch<T>> {
    let index = rayon::current_thread_index().unwrap_or(0);
    scratch[index % scratch.len()]
        .lock()
        .expect("packed product scratch poisoned")
}

/// `matrix` by rows, each padded with zeros to `stride` columns.
fn padded_rows<T: Real>(matrix: MatRef<'_, f64>, stride: usize) -> Vec<T> {
    let mut rows = vec![T::default(); matrix.nrows() * stride];
    rows.par_chunks_mut(LEAF_ROWS * stride)
        .enumerate()
        .for_each(|(leaf, rows)| {
            for column in 0..matrix.ncols() {
                for (offset, row) in rows.chunks_exact_mut(stride).enumerate() {
                    row[column] = T::from_f64(matrix[(leaf * LEAF_ROWS + offset, column)]);
                }
            }
        });
    rows
}

/// `out ← out + rows + shared`, for the padded `rows` of [`Product::scatter`].
fn add_padded_rows(rows: &[f64], shared: &[f64], stride: usize, out: MatMut<'_, f64>) {
    out.par_row_chunks_mut(LEAF_ROWS)
        .zip(rows.par_chunks(LEAF_ROWS * stride))
        .for_each(|(mut out, rows)| {
            for column in 0..out.ncols() {
                for (row, values) in rows.chunks_exact(stride).enumerate() {
                    out[(row, column)] += values[column] + shared[column];
                }
            }
        });
}

/// The sum of every column of `matrix`, padded with zeros to `stride`.
fn column_totals(matrix: MatRef<'_, f64>, stride: usize) -> Vec<f64> {
    (0..stride)
        .into_par_iter()
        .map(|column| {
            if column >= matrix.ncols() {
                return 0.0;
            }
            (0..matrix.nrows()).map(|row| matrix[(row, column)]).sum()
        })
        .collect()
}

/// `out ← out + scale·X·Xᵀ·rhs`, and `factor ← Xᵀ·rhs` when given, for the
/// standardized genotypes behind `packed`: logical variant `j` takes the value
/// `code_values[j][c]` wherever its 2-bit code is `c`. The three called values
/// of a variant are equally spaced and a missing call's is zero.
///
/// Returns `false` having written nothing when the view cannot serve every row
/// and variant; the caller then takes the product another way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_product(
    packed: &HardCallPacked<'_>,
    code_values: &[[f64; 4]],
    scale: f64,
    rhs: MatRef<'_, f64>,
    out: MatMut<'_, f64>,
    factor: Option<MatMut<'_, f64>>,
    precision: Precision,
    progress: &(dyn Fn(usize) + Sync),
) -> bool {
    match precision {
        Precision::Single => {
            covariance_in::<f32>(packed, code_values, scale, rhs, out, factor, progress)
        }
        Precision::Double => {
            covariance_in::<f64>(packed, code_values, scale, rhs, out, factor, progress)
        }
    }
}

fn covariance_in<T: Real>(
    packed: &HardCallPacked<'_>,
    code_values: &[[f64; 4]],
    scale: f64,
    rhs: MatRef<'_, f64>,
    out: MatMut<'_, f64>,
    mut factor: Option<MatMut<'_, f64>>,
    progress: &(dyn Fn(usize) + Sync),
) -> bool {
    let (n_samples, width) = (rhs.nrows(), rhs.ncols());
    let variants = code_values.len();
    if out.nrows() != n_samples
        || out.ncols() != width
        || factor
            .as_ref()
            .is_some_and(|factor| factor.nrows() != variants || factor.ncols() != width)
    {
        return false;
    }
    if n_samples == 0 || width == 0 || variants == 0 {
        if let Some(factor) = factor.as_mut() {
            factor.fill(0.0);
        }
        return true;
    }
    let Some(product) = Product::new::<T>(packed, code_values, n_samples, width) else {
        return false;
    };
    let stride = product.stride;
    let q = padded_rows::<T>(rhs, stride);
    let totals = column_totals(rhs, stride);
    let mut buffers = Buffers::new(&product, variants);
    let mut rows = vec![0.0f64; n_samples * stride];
    let mut shared = vec![0.0f64; stride];
    product.for_each_batch(|batch| {
        let Buffers {
            scratch,
            images,
            projected,
            scattered,
        } = &mut buffers;
        product.project(batch.clone(), &q, &totals, scratch, projected, images);
        let images = &images[..batch.len() * stride];
        if let Some(factor) = factor.as_mut() {
            copy_images(images, stride, batch.start, factor);
        }
        product.scatter(
            batch.clone(),
            images,
            scale,
            scratch,
            scattered,
            &mut rows,
            &mut shared,
        );
        progress(batch.end);
    });
    add_padded_rows(&rows, &shared, stride, out);
    true
}

/// What a pass reuses from batch to batch.
struct Buffers<T> {
    scratch: Vec<Mutex<Scratch<T>>>,
    images: Vec<f64>,
    projected: Vec<f64>,
    scattered: Vec<T>,
}

impl<T: Real> Buffers<T> {
    fn new(product: &Product<'_>, variants: usize) -> Self {
        let tiles = product.batch_tiles.min(variants.div_ceil(TILE_VARIANTS));
        let tile_len = TILE_VARIANTS * product.stride;
        Self {
            scratch: product.scratch(),
            images: vec![0.0; tiles * tile_len],
            projected: vec![0.0; tiles * product.slabs * tile_len],
            scattered: Vec::new(),
        }
    }
}

/// Copies padded image rows to `factor`'s rows from `first` on.
fn copy_images(images: &[f64], stride: usize, first: usize, factor: &mut MatMut<'_, f64>) {
    for column in 0..factor.ncols() {
        for (offset, image) in images.chunks_exact(stride).enumerate() {
            factor[(first + offset, column)] = image[column];
        }
    }
}

/// `image ← X·rhs`, and `out ← scale·Xᵀ·image` when given, for the same
/// genotypes as [`covariance_product`] and a block `rhs` with a row per
/// variant: the product of the variant-side operator `scale·XᵀX`, and with no
/// `out`, the lift of variant-side vectors onto the samples.
///
/// `image` and `out` are overwritten. Returns `false` having written nothing
/// on the same terms as [`covariance_product`]. `progress` sees the variants of
/// both multiplications, half of the count each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gram_product(
    packed: &HardCallPacked<'_>,
    code_values: &[[f64; 4]],
    scale: f64,
    rhs: MatRef<'_, f64>,
    image: MatMut<'_, f64>,
    out: Option<MatMut<'_, f64>>,
    precision: Precision,
    progress: &(dyn Fn(usize) + Sync),
) -> bool {
    match precision {
        Precision::Single => gram_in::<f32>(packed, code_values, scale, rhs, image, out, progress),
        Precision::Double => gram_in::<f64>(packed, code_values, scale, rhs, image, out, progress),
    }
}

fn gram_in<T: Real>(
    packed: &HardCallPacked<'_>,
    code_values: &[[f64; 4]],
    scale: f64,
    rhs: MatRef<'_, f64>,
    mut image: MatMut<'_, f64>,
    mut out: Option<MatMut<'_, f64>>,
    progress: &(dyn Fn(usize) + Sync),
) -> bool {
    let (n_samples, width) = (image.nrows(), rhs.ncols());
    let variants = code_values.len();
    if rhs.nrows() != variants
        || image.ncols() != width
        || out
            .as_ref()
            .is_some_and(|out| out.nrows() != variants || out.ncols() != width)
    {
        return false;
    }
    if n_samples == 0 || width == 0 || variants == 0 {
        image.fill(0.0);
        if let Some(out) = out.as_mut() {
            out.fill(0.0);
        }
        return true;
    }
    let Some(product) = Product::new::<T>(packed, code_values, n_samples, width) else {
        return false;
    };
    let stride = product.stride;
    let halves = if out.is_some() { 2 } else { 1 };
    let mut buffers = Buffers::<T>::new(&product, variants);
    let mut rows = vec![0.0f64; n_samples * stride];
    let mut shared = vec![0.0f64; stride];
    product.for_each_batch(|batch| {
        let images = &mut buffers.images[..batch.len() * stride];
        images.fill(0.0);
        for column in 0..width {
            for (offset, image) in images.chunks_exact_mut(stride).enumerate() {
                image[column] = rhs[(batch.start + offset, column)];
            }
        }
        product.scatter(
            batch.clone(),
            images,
            1.0,
            &buffers.scratch,
            &mut buffers.scattered,
            &mut rows,
            &mut shared,
        );
        progress(batch.end / halves);
    });
    image.fill(0.0);
    add_padded_rows(&rows, &shared, stride, image.as_mut());

    if let Some(out) = out.as_mut() {
        let q = padded_rows::<T>(image.as_ref(), stride);
        let totals = column_totals(image.as_ref(), stride);
        product.for_each_batch(|batch| {
            let Buffers {
                scratch,
                images,
                projected,
                ..
            } = &mut buffers;
            product.project(batch.clone(), &q, &totals, scratch, projected, images);
            for value in &mut images[..batch.len() * stride] {
                *value *= scale;
            }
            copy_images(&images[..batch.len() * stride], stride, batch.start, out);
            progress((variants + batch.end) / 2);
        });
    }
    true
}

/// Whether the products can serve `n_samples` rows of `variants` variants from
/// `packed`.
pub(crate) fn serves(packed: &HardCallPacked<'_>, n_samples: usize, variants: usize) -> bool {
    let Some(rows) = Rows::new(packed, n_samples) else {
        return false;
    };
    (0..variants).all(|variant| {
        packed
            .slice(variant, 1)
            .is_some_and(|bytes| bytes.len() >= rows.bytes_needed())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every way of taking the eight calls of a word apart, against the calls.
    #[test]
    fn planes_and_transposition_follow_the_calls() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..200 {
            state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(23) ^ 0x5DEE_CE66;
            for (values, flipped) in [
                ([-0.4, 0.0, 0.6, 1.6], false),
                ([-1.6, 0.0, -0.6, 0.4], true),
            ] {
                let coding = Coding::new(&values);
                assert_eq!(coding.flipped, flipped);
                let calls = 19;
                let mut split = LeafMasks::new();
                let valid = valid_calls(CALLS_PER_WORD + calls);
                coding.split(&[state; LEAF_WORDS], &valid, &mut split);
                assert!(split.once[8..].iter().all(|&byte| byte == 0));
                let second = |bytes: &[u8]| {
                    u32::from_le_bytes(bytes[4..8].try_into().expect("four groups a word"))
                };
                let (once, twice) = (second(&split.once), second(&split.twice));
                let mut listed = Vec::new();
                split.note_missing(3, &mut listed);
                let missing = listed
                    .iter()
                    .filter(|&&(row, member)| member == 3 && row >= 32)
                    .fold(0u32, |plane, &(row, _)| plane | 1 << (row - 32));
                for call in 0..CALLS_PER_WORD {
                    let code = (state >> (2 * call)) & 0b11;
                    let bit = |plane: u32| f64::from((plane >> call) & 1);
                    if call >= calls {
                        assert_eq!(bit(once) + bit(twice) + bit(missing), 0.0);
                        continue;
                    }
                    assert_eq!(bit(missing) == 1.0, code == 1);
                    let dosage = bit(once) + bit(twice) + bit(missing) * coding.mean;
                    let z = coding.base + coding.step * dosage;
                    assert!((z - values[code as usize]).abs() < 1.0e-15);
                }
            }
            let transposed = transpose_bits(state);
            for r in 0..8 {
                for c in 0..8 {
                    assert_eq!((state >> (8 * r + c)) & 1, (transposed >> (8 * c + r)) & 1);
                }
            }
        }
    }

    /// A subset's calls, packed again, are the calls of its rows in order.
    #[test]
    fn selected_words_hold_the_retained_calls_in_order() {
        const PHYSICAL: usize = 5_000;
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 33
        };
        let bytes: Vec<u8> = (0..PHYSICAL.div_ceil(4)).map(|_| draw() as u8).collect();
        for keep_of_16 in [1u64, 9, 15, 16] {
            let selection: Vec<usize> =
                (0..PHYSICAL).filter(|_| draw() % 16 < keep_of_16).collect();
            let packed =
                HardCallPacked::new(&bytes, bytes.len(), 1).with_sample_selection(&selection);
            let rows = Rows::new(&packed, selection.len()).expect("a valid selection");
            for (leaf, chosen) in selection.chunks(LEAF_ROWS).enumerate() {
                let mut words = [0u64; LEAF_WORDS];
                rows.words(&bytes, leaf, chosen.len(), &mut words);
                for (index, &physical) in chosen.iter().enumerate() {
                    let word = words[index / CALLS_PER_WORD];
                    assert_eq!(
                        (word >> (2 * (index % CALLS_PER_WORD))) & 0b11,
                        u64::from(bytes[physical / 4] >> (2 * (physical % 4))) & 0b11,
                        "leaf {leaf} row {index}"
                    );
                }
            }
        }
    }
}
