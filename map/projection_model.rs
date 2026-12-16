//! A fitted PCA model laid out for projection and read through a memory mapping.
//!
//! The portable model is JSON, and parsing one takes seconds. The first
//! projection with a model writes this file beside it. Later ones map it, so
//! loading reads the header, and projecting reads only the variants it uses.
//!
//! Layout, little endian, every section on a 64-byte boundary:
//!
//! | section     | content                                                     |
//! |-------------|-------------------------------------------------------------|
//! | header      | magic, version, sizes, and the identity of the source model |
//! | meta        | JSON: genome build and the rows of each chromosome          |
//! | positions   | `u32` per variant, ascending within a chromosome            |
//! | allele ends | `u32` per variant, where its text ends in `alleles`         |
//! | alleles     | both alleles of each variant, separated by a tab            |
//! | gram        | `VᵀV`, upper triangle by rows                               |
//! | rows        | per variant: mean dosage, factor, then its `k` loadings     |

use super::fit::HwePcaModel;
use super::io::{DatasetOutputError, load_model_from_path};
use super::variant_filter::VariantKey;
use crate::output::write_atomically;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fs::{self, File};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const MAGIC: &[u8; 8] = b"GNPROJM1";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
const HEADER_BYTES: usize = 128;
/// Doubles in a variant's row ahead of its loadings.
const ROW_PREFIX: usize = 2;

const _: () = assert!(
    cfg!(target_endian = "little"),
    "the file is mapped as it is"
);

/// What a projection file was built from. A file built from anything else is stale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceIdentity([u8; 32]);

impl SourceIdentity {
    /// The length and modification time of a model on disk. Hashing hundreds of
    /// megabytes on every load would cost more than the projection file saves.
    pub fn of_file(path: &Path) -> std::io::Result<Self> {
        let metadata = fs::metadata(path)?;
        let modified = metadata
            .modified()?
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos());
        let mut identity = [0; 32];
        identity[..8].copy_from_slice(&metadata.len().to_le_bytes());
        identity[8..24].copy_from_slice(&modified.to_le_bytes());
        Ok(Self(identity))
    }

    /// The SHA-256 of a published model.
    pub fn of_digest(digest: [u8; 32]) -> Self {
        Self(digest)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Meta {
    genome_build: Option<String>,
    chromosomes: Vec<Chromosome>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Chromosome {
    name: String,
    start: usize,
    end: usize,
}

enum Image {
    Mapped(Mmap),
    /// Words rather than bytes, for the alignment.
    Held(Vec<u64>),
}

impl Image {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(map) => map,
            Self::Held(words) => {
                // SAFETY: any initialized `u64` is eight valid bytes.
                unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8) }
            }
        }
    }
}

struct Sections {
    positions: Range<usize>,
    allele_ends: Range<usize>,
    alleles: Range<usize>,
    gram: Range<usize>,
    rows: Range<usize>,
    end: usize,
}

impl Sections {
    /// `None` when the sizes overflow, as those of a damaged header may.
    fn new(meta: usize, variants: usize, alleles: usize, components: usize) -> Option<Self> {
        let after = |previous: usize, bytes: usize| -> Option<Range<usize>> {
            let start = previous.checked_next_multiple_of(ALIGN)?;
            Some(start..start.checked_add(bytes)?)
        };
        let positions = after(HEADER_BYTES.checked_add(meta)?, variants.checked_mul(4)?)?;
        let allele_ends = after(positions.end, variants.checked_mul(4)?)?;
        let alleles = after(allele_ends.end, alleles)?;
        let gram = after(alleles.end, triangle(components).checked_mul(8)?)?;
        let row_bytes = components.checked_add(ROW_PREFIX)?.checked_mul(8)?;
        let rows = after(gram.end, variants.checked_mul(row_bytes)?)?;
        let end = rows.end.checked_next_multiple_of(ALIGN)?;
        Some(Self {
            positions,
            allele_ends,
            alleles,
            gram,
            rows,
            end,
        })
    }
}

/// Entries of a symmetric `n` by `n` matrix's upper triangle.
pub(crate) fn triangle(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Adds `v vᵀ` to an upper triangle stored by rows.
#[inline]
pub(crate) fn add_outer(triangle: &mut [f64], v: &[f64]) {
    let mut rest = triangle;
    for (k, &left) in v.iter().enumerate() {
        let (row, tail) = rest.split_at_mut(v.len() - k);
        for (sum, &right) in row.iter_mut().zip(&v[k..]) {
            *sum += left * right;
        }
        rest = tail;
    }
}

/// One variant of the model.
#[derive(Clone, Copy)]
pub(crate) struct Variant<'m> {
    /// Mean dosage of the second allele, `2p`.
    pub mean: f64,
    /// Turns a centred dosage into the value the fit saw: the LD weight over the
    /// Hardy-Weinberg scale, or zero for a variant without variance.
    pub factor: f64,
    pub loadings: &'m [f64],
}

/// See the module documentation.
pub struct ProjectionModel {
    image: Image,
    sections: Sections,
    variants: usize,
    components: usize,
    meta: Meta,
}

impl std::fmt::Debug for ProjectionModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectionModel")
            .field("variants", &self.variants)
            .field("components", &self.components)
            .field("meta", &self.meta)
            .finish_non_exhaustive()
    }
}

fn invalid(message: impl Into<String>) -> DatasetOutputError {
    DatasetOutputError::InvalidState(message.into())
}

/// Views bytes as numbers. Every section starts on a 64-byte boundary of an
/// image that itself starts on at least an eight-byte one.
fn view<T: Copy>(bytes: &[u8]) -> &[T] {
    // SAFETY: only called for `u32` and `f64`, for which every bit pattern is valid.
    let (before, values, after) = unsafe { bytes.align_to::<T>() };
    assert!(before.is_empty() && after.is_empty(), "misaligned section");
    values
}

/// The name a chromosome goes by here, whatever the file calls it: without a
/// `chr` prefix, in upper case, and with PLINK's numeric codes spelled out. The
/// pseudoautosomal regions carry X coordinates, so they count as X.
pub(crate) fn chromosome_name(label: &str) -> Cow<'_, str> {
    let label = label.trim();
    let bare = match label.get(..3) {
        Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &label[3..],
        _ => label,
    };
    match bare {
        "23" | "25" => return Cow::Borrowed("X"),
        "24" => return Cow::Borrowed("Y"),
        "26" => return Cow::Borrowed("MT"),
        _ => {}
    }
    let upper = if bare.bytes().any(|byte| byte.is_ascii_lowercase()) {
        Cow::Owned(bare.to_ascii_uppercase())
    } else {
        Cow::Borrowed(bare)
    };
    match upper.as_ref() {
        "XY" | "PAR1" | "PAR2" => Cow::Borrowed("X"),
        "M" => Cow::Borrowed("MT"),
        _ => upper,
    }
}

impl ProjectionModel {
    /// Lays out a fitted model in memory.
    pub fn from_fit(model: &HwePcaModel) -> Result<Self, DatasetOutputError> {
        let image = Self::layout(model, SourceIdentity([0; 32]))?;
        Self::from_image(Image::Held(image))
    }

    /// The model stored as JSON at `path`, from the projection file beside it when
    /// that was built from this very JSON. Otherwise the JSON is parsed and the
    /// projection file written for the next run. A directory that cannot be
    /// written only costs that run the parse again.
    pub fn load(path: &Path) -> Result<Self, DatasetOutputError> {
        let identity = SourceIdentity::of_file(path)?;
        let cache = projection_file_path(path);
        if let Some(model) = Self::open(&cache, identity) {
            return Ok(model);
        }
        let image = Self::layout(&load_model_from_path(path)?, identity)?;
        Self::store(&cache, image)
    }

    /// Lays out `model` and writes it to `path`.
    pub fn create(
        path: &Path,
        model: &HwePcaModel,
        identity: SourceIdentity,
    ) -> Result<Self, DatasetOutputError> {
        Self::store(path, Self::layout(model, identity)?)
    }

    /// Maps the projection file at `path`. `None` when there is none, or when it is
    /// damaged or was built from another source, all of which a rebuild cures.
    pub fn open(path: &Path, identity: SourceIdentity) -> Option<Self> {
        let file = File::open(path).ok()?;
        // SAFETY: the file is only ever replaced whole, by renaming over it.
        let map = unsafe { Mmap::map(&file) }.ok()?;
        if map.get(HEADER_BYTES - 32..HEADER_BYTES)? != identity.0 {
            return None;
        }
        Self::from_image(Image::Mapped(map)).ok()
    }

    fn store(path: &Path, image: Vec<u64>) -> Result<Self, DatasetOutputError> {
        let image = Image::Held(image);
        if let Err(error) = write_atomically(path, |out| out.write_all(image.bytes())) {
            eprintln!(
                "> The projection model could not be kept at {} ({error}); the next run parses the model again.",
                path.display()
            );
        }
        Self::from_image(image)
    }

    fn from_image(image: Image) -> Result<Self, DatasetOutputError> {
        let damaged = || invalid("damaged projection model file");
        let bytes = image.bytes();
        let header = bytes.get(..HEADER_BYTES).ok_or_else(damaged)?;
        if &header[..8] != MAGIC || view::<u32>(&header[8..12]) != [VERSION] {
            return Err(damaged());
        }
        let size = |at: usize| usize::try_from(view::<u64>(&header[at..at + 8])[0]).ok();
        let [Some(components), Some(variants), Some(meta), Some(alleles)] =
            [16, 24, 32, 40].map(size)
        else {
            return Err(damaged());
        };
        let sections = Sections::new(meta, variants, alleles, components).ok_or_else(damaged)?;
        if sections.end != bytes.len() || components == 0 {
            return Err(damaged());
        }
        let meta: Meta = serde_json::from_slice(&bytes[HEADER_BYTES..HEADER_BYTES + meta])?;
        if meta
            .chromosomes
            .iter()
            .any(|chromosome| chromosome.start > chromosome.end || chromosome.end > variants)
        {
            return Err(damaged());
        }
        Ok(Self {
            sections,
            variants,
            components,
            meta,
            image,
        })
    }

    fn layout(
        model: &HwePcaModel,
        identity: SourceIdentity,
    ) -> Result<Vec<u64>, DatasetOutputError> {
        let (variants, components) = (model.n_variants(), model.components());
        let keys = model.variant_keys().unwrap_or(&[]);
        if !keys.is_empty() && keys.len() != variants {
            return Err(invalid(format!(
                "Model stores {} variant keys but reports {variants} variants",
                keys.len()
            )));
        }

        // Rows go by chromosome, in the model's order, and then by position.
        let mut names: Vec<String> = Vec::new();
        let mut order: Vec<(usize, u64, usize)> = Vec::with_capacity(keys.len());
        for (variant, key) in keys.iter().enumerate() {
            let name = chromosome_name(&key.chromosome);
            let chromosome = match names.iter().rposition(|known| *known == name) {
                Some(known) => known,
                None => {
                    names.push(name.into_owned());
                    names.len() - 1
                }
            };
            order.push((chromosome, key.position, variant));
        }
        order.sort_unstable();
        let chromosomes = names
            .into_iter()
            .enumerate()
            .map(|(chromosome, name)| Chromosome {
                name,
                start: order.partition_point(|entry| entry.0 < chromosome),
                end: order.partition_point(|entry| entry.0 <= chromosome),
            })
            .collect();

        let mut allele_text = Vec::with_capacity(keys.len() * 3);
        let mut allele_ends = Vec::with_capacity(variants);
        let mut positions = Vec::with_capacity(variants);
        for &(_, position, variant) in &order {
            let (first, second) = keys[variant].alleles.as_ref().ok_or_else(|| {
                invalid("the model stores positions without alleles, so nothing says which allele it counts; fit it again")
            })?;
            allele_text.extend_from_slice(first.as_bytes());
            allele_text.push(b'\t');
            allele_text.extend_from_slice(second.as_bytes());
            let end = u32::try_from(allele_text.len());
            allele_ends.push(end.map_err(|_| invalid("the model's alleles exceed 4 GiB"))?);
            let position = u32::try_from(position);
            positions.push(position.map_err(|_| invalid("a model position exceeds 32 bits"))?);
        }
        positions.resize(variants, 0u32);
        allele_ends.resize(variants, allele_text.len() as u32);

        let meta = serde_json::to_vec(&Meta {
            genome_build: model.genome_build().map(str::to_string),
            chromosomes,
        })?;
        let sections = Sections::new(meta.len(), variants, allele_text.len(), components)
            .ok_or_else(|| invalid("the model is too large to lay out"))?;

        let mut image = vec![0u64; sections.end / 8];
        // SAFETY: as in `Image::bytes`, and any bytes are a valid `u64`.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(image.as_mut_ptr().cast::<u8>(), sections.end)
        };
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..12].copy_from_slice(&VERSION.to_le_bytes());
        for (at, size) in [
            (16, components),
            (24, variants),
            (32, meta.len()),
            (40, allele_text.len()),
        ] {
            bytes[at..at + 8].copy_from_slice(&(size as u64).to_le_bytes());
        }
        bytes[HEADER_BYTES - 32..HEADER_BYTES].copy_from_slice(&identity.0);
        bytes[HEADER_BYTES..HEADER_BYTES + meta.len()].copy_from_slice(&meta);
        for (section, values) in [
            (&sections.positions, &positions),
            (&sections.allele_ends, &allele_ends),
        ] {
            for (slot, value) in bytes[section.clone()].chunks_exact_mut(4).zip(values) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes[sections.alleles.clone()].copy_from_slice(&allele_text);

        let (frequencies, scales) = (
            model.scaler().allele_frequencies(),
            model.scaler().variant_scales(),
        );
        let weights = model.ld().map(|ld| ld.weights.as_slice());
        let loadings = model.variant_loadings();
        let mut gram = vec![0.0f64; triangle(components)];
        let mut row = vec![0.0f64; components + ROW_PREFIX];
        let slots = bytes[sections.rows.clone()].chunks_exact_mut(row.len() * 8);
        for (slot, target) in slots.enumerate() {
            let variant = order.get(slot).map_or(slot, |entry| entry.2);
            let scale = scales[variant];
            let weight = weights.map_or(1.0, |weights| weights[variant]);
            row[0] = 2.0 * frequencies[variant];
            row[1] = if scale > 0.0 {
                scale.recip() * weight
            } else {
                0.0
            };
            for (k, value) in row[ROW_PREFIX..].iter_mut().enumerate() {
                *value = loadings[(variant, k)];
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(invalid(format!("model variant {variant} is not finite")));
            }
            add_outer(&mut gram, &row[ROW_PREFIX..]);
            for (target, value) in target.chunks_exact_mut(8).zip(&row) {
                target.copy_from_slice(&value.to_le_bytes());
            }
        }
        for (slot, value) in bytes[sections.gram.clone()].chunks_exact_mut(8).zip(&gram) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        Ok(image)
    }

    pub fn n_variants(&self) -> usize {
        self.variants
    }

    pub fn components(&self) -> usize {
        self.components
    }

    pub fn genome_build(&self) -> Option<&str> {
        self.meta.genome_build.as_deref()
    }

    /// Whether the model says which variants it holds.
    pub fn has_variant_keys(&self) -> bool {
        !self.meta.chromosomes.is_empty()
    }

    /// The rows of a chromosome named as [`chromosome_name`] names it.
    pub(crate) fn chromosome_rows(&self, name: &str) -> Range<usize> {
        self.meta
            .chromosomes
            .iter()
            .find(|chromosome| chromosome.name == name)
            .map_or(0..0, |chromosome| chromosome.start..chromosome.end)
    }

    pub(crate) fn positions(&self) -> &[u32] {
        view(&self.image.bytes()[self.sections.positions.clone()])
    }

    /// Both alleles of a variant. The model counts copies of the second.
    pub(crate) fn alleles(&self, row: usize) -> (&[u8], &[u8]) {
        let ends: &[u32] = view(&self.image.bytes()[self.sections.allele_ends.clone()]);
        let start = if row == 0 { 0 } else { ends[row - 1] as usize };
        let text = &self.image.bytes()[self.sections.alleles.clone()][start..ends[row] as usize];
        let tab = text
            .iter()
            .position(|&byte| byte == b'\t')
            .unwrap_or(text.len());
        (&text[..tab], text.get(tab + 1..).unwrap_or(&[]))
    }

    /// How many rows before this one hold the same variant.
    pub(crate) fn repeats_before(&self, row: usize) -> usize {
        let positions = self.positions();
        if row == 0 || positions[row - 1] != positions[row] {
            return 0;
        }
        let starts = self
            .meta
            .chromosomes
            .iter()
            .map(|chromosome| chromosome.start);
        let first = starts.filter(|&start| start <= row).max().unwrap_or(0);
        (first..row)
            .rev()
            .take_while(|&other| positions[other] == positions[row])
            .filter(|&other| self.alleles(other) == self.alleles(row))
            .count()
    }

    /// The variants the model holds, in row order.
    pub fn variant_keys(&self) -> Vec<VariantKey> {
        let text = |allele: &[u8]| String::from_utf8_lossy(allele).into_owned();
        let mut keys = Vec::with_capacity(self.variants);
        for chromosome in &self.meta.chromosomes {
            for row in chromosome.start..chromosome.end {
                let (first, second) = self.alleles(row);
                keys.push(VariantKey {
                    chromosome: chromosome.name.clone(),
                    position: u64::from(self.positions()[row]),
                    alleles: Some((text(first), text(second))),
                });
            }
        }
        keys
    }

    /// `VᵀV` over the whole model, as [`triangle`] entries.
    pub(crate) fn gram(&self) -> &[f64] {
        view(&self.image.bytes()[self.sections.gram.clone()])
    }

    #[inline]
    pub(crate) fn variant(&self, row: usize) -> Variant<'_> {
        let width = self.components + ROW_PREFIX;
        let rows: &[f64] = view(&self.image.bytes()[self.sections.rows.clone()]);
        let row = &rows[row * width..(row + 1) * width];
        Variant {
            mean: row[0],
            factor: row[1],
            loadings: &row[ROW_PREFIX..],
        }
    }
}

/// Where the projection file of the JSON model at `path` goes.
pub fn projection_file_path(path: &Path) -> PathBuf {
    path.with_extension("projection-model")
}

/// Small cohorts and the models fitted on them.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::map::fit::DenseBlockSource;

    /// Uniform numbers in `0..1`, the same for a seed every time.
    pub fn uniform(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The calls of people from two populations, by variant and then by person.
    pub fn cohort(people: usize, variants: usize, seed: u64) -> Vec<f64> {
        let (mut frequency, mut draw) = (uniform(7), uniform(seed));
        let mut calls = Vec::with_capacity(people * variants);
        for _ in 0..variants {
            let frequencies = [0.1 + 0.8 * frequency(), 0.1 + 0.8 * frequency()];
            for person in 0..people {
                let copies = [draw(), draw()].map(|u| f64::from(u < frequencies[person % 2]));
                calls.push(copies[0] + copies[1]);
            }
        }
        calls
    }

    pub fn key(chromosome: &str, position: u64, first: &str, second: &str) -> VariantKey {
        VariantKey::new_with_alleles(chromosome, position, first, second)
    }

    /// A/G SNPs on chromosome 1.
    pub fn snps(variants: usize) -> Vec<VariantKey> {
        (0..variants as u64)
            .map(|variant| key("1", 1000 + 10 * variant, "A", "G"))
            .collect()
    }

    pub fn fitted(calls: &[f64], keys: Vec<VariantKey>, components: usize) -> HwePcaModel {
        let mut source =
            DenseBlockSource::new(calls, calls.len() / keys.len(), keys.len()).expect("cohort");
        let mut model = HwePcaModel::fit_k(&mut source, components).expect("fit");
        model.set_variant_keys(Some(keys));
        model
    }

    /// A model of the variants `keys`, fitted on a cohort of forty.
    pub fn model_of(keys: Vec<VariantKey>, components: usize) -> ProjectionModel {
        let model = fitted(&cohort(40, keys.len(), 1), keys, components);
        ProjectionModel::from_fit(&model).expect("layout")
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{cohort, fitted, key, snps};
    use super::*;

    #[test]
    fn rows_are_sorted_and_carry_the_fitted_numbers() {
        let keys = vec![
            key("chr2", 500, "C", "T"),
            key("X", 40, "A", "G"),
            key("2", 100, "TA", "T"),
            key("x", 30, "G", "A"),
            key("2", 500, "C", "G"),
        ];
        let fit = fitted(&cohort(12, 5, 3), keys, 2);
        let model = ProjectionModel::from_fit(&fit).unwrap();
        assert_eq!(model.chromosome_rows("2"), 0..3);
        assert_eq!(model.chromosome_rows("X"), 3..5);
        assert_eq!(model.chromosome_rows("1"), 0..0);
        assert_eq!(model.positions(), [100, 500, 500, 30, 40]);
        assert_eq!(model.alleles(0), (&b"TA"[..], &b"T"[..]));
        assert_eq!(model.alleles(4), (&b"A"[..], &b"G"[..]));
        let mut gram = vec![0.0; triangle(2)];
        for (row, variant) in [2, 0, 4, 3, 1].into_iter().enumerate() {
            let stored = model.variant(row);
            assert_eq!(
                stored.mean,
                2.0 * fit.scaler().allele_frequencies()[variant]
            );
            assert_eq!(stored.factor, 1.0 / fit.scaler().variant_scales()[variant]);
            let loadings = [0, 1].map(|k| fit.variant_loadings()[(variant, k)]);
            assert_eq!(stored.loadings, loadings);
            add_outer(&mut gram, &loadings);
        }
        assert_eq!(model.gram(), gram);
    }

    /// The projection file serves the model it was built from and no other, and a
    /// damaged one is built again.
    #[test]
    fn a_stale_or_damaged_projection_file_is_built_again() {
        let dir = tempfile::tempdir().unwrap();
        let json = dir.path().join("cohort.hwe.json");
        let cache = projection_file_path(&json);
        let write = |variants: usize| {
            let fit = fitted(&cohort(12, variants, 3), snps(variants), 2);
            fs::write(&json, serde_json::to_vec(&fit).unwrap()).unwrap();
        };
        write(9);
        assert_eq!(ProjectionModel::load(&json).unwrap().n_variants(), 9);
        let identity = SourceIdentity::of_file(&json).unwrap();
        let mapped = ProjectionModel::open(&cache, identity).expect("written by the first load");
        assert!(matches!(mapped.image, Image::Mapped(_)));
        assert_eq!(mapped.variant_keys(), snps(9));

        write(11);
        assert!(ProjectionModel::open(&cache, SourceIdentity::of_file(&json).unwrap()).is_none());
        assert_eq!(ProjectionModel::load(&json).unwrap().n_variants(), 11);

        let identity = SourceIdentity::of_file(&json).unwrap();
        let whole = fs::read(&cache).unwrap();
        let mut huge = whole.clone();
        huge[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        for damaged in [
            &whole[..whole.len() - 8],
            &whole[..40],
            &whole[..0],
            &huge[..],
        ] {
            fs::write(&cache, damaged).unwrap();
            assert!(ProjectionModel::open(&cache, identity).is_none());
        }
        assert_eq!(ProjectionModel::load(&json).unwrap().n_variants(), 11);
        assert!(ProjectionModel::open(&cache, identity).is_some());
    }
}
