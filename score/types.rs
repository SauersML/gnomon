// ========================================================================================
//                             High-Level Data Contracts
// ========================================================================================

// This file is ONLY for types that are SHARED BETWEEN FILES, not types that only are used in one file.

use crate::adapt_plink2::GenomeBuild;
use crate::score::cells::ExactPlan;
use crate::score::unmatched::Coverage;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenomicRegion {
    pub chromosome: u8,
    pub start: u32,
    pub end: u32,
}

impl GenomicRegion {
    #[inline]
    pub fn contains(&self, key: (u8, u32)) -> bool {
        key.0 == self.chromosome && key.1 >= self.start && key.1 <= self.end
    }
}

/// The score files of a run, and how to read them.
#[derive(Debug, Clone, Copy)]
pub struct ScoreFiles<'a> {
    pub paths: &'a [PathBuf],
    /// The scores restricted to a region, by name.
    pub regions: Option<&'a HashMap<String, GenomicRegion>>,
    /// The genotypes' build, when it is known without looking at them, and what says so.
    pub genome_build: Option<(GenomeBuild, &'a str)>,
    /// Leave out rows that weigh several variants together instead of refusing their file
    /// (`--leave-out-joint-rows`).
    pub leave_out_joint_rows: bool,
}

impl<'a> ScoreFiles<'a> {
    pub fn new(paths: &'a [PathBuf]) -> Self {
        Self { paths, regions: None, genome_build: None, leave_out_joint_rows: false }
    }
}

/// What a score lacks because its rows that weigh several variants together were left out.
#[derive(Debug, Clone, PartialEq)]
pub struct JointRows {
    pub score: String,
    pub rows: u64,
    /// Their share of the sum of the absolute weights of all the score's rows.
    pub share: f64,
}

impl fmt::Display for GenomicRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chr{}:{}-{}", chromosome_label(self.chromosome), self.start, self.end)
    }
}

/// A chromosome's number, by any of its usual names. The pseudoautosomal regions have names of
/// their own in PLINK files (`25`, `XY`, `PAR1`, `PAR2`) and X positions, so they are X.
pub fn parse_chromosome_label(label: &str) -> Result<u8, String> {
    let label = label.trim();
    let name = match label.get(..3) {
        Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &label[3..],
        _ => label,
    };
    if let Ok(number) = name.parse::<u8>() {
        return Ok(if number == 25 { 23 } else { number });
    }
    [("X", 23), ("Y", 24), ("MT", 26), ("M", 26), ("XY", 23), ("PAR1", 23), ("PAR2", 23)]
        .into_iter()
        .find(|(known, _)| name.eq_ignore_ascii_case(known))
        .map(|(_, number)| number)
        .ok_or_else(|| {
            format!(
                "Invalid chromosome format '{label}'. Expected a number, 'X', 'Y', 'XY', 'MT', or a 'chr' prefix."
            )
        })
}

/// The name of chromosome `number` in messages and reports.
pub fn chromosome_label(number: u8) -> String {
    match number {
        23 => "X".to_string(),
        24 => "Y".to_string(),
        26 => "MT".to_string(),
        n => n.to_string(),
    }
}

/// What one copy of an allele adds to a score that gives it `weight`. Everybody is written with two
/// copies on every chromosome; on Y and MT the two are one, as `plink2 --score` counts them.
pub fn weight_per_copy(chromosome: u8, weight: f64) -> f64 {
    if matches!(chromosome, 24 | 26) { weight / 2.0 } else { weight }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chromosome_label_supports_common_variants() {
        assert_eq!(parse_chromosome_label("1").unwrap(), 1);
        assert_eq!(parse_chromosome_label("chr2").unwrap(), 2);
        assert_eq!(parse_chromosome_label("chrX").unwrap(), 23);
        for name in ["25", "XY", "chrxy", "PAR1", "par2"] {
            assert_eq!(parse_chromosome_label(name).unwrap(), 23);
        }
        assert_eq!(parse_chromosome_label("MT").unwrap(), 26);
        assert_eq!(parse_chromosome_label("chrM").unwrap(), 26);
    }

    #[test]
    fn parse_chromosome_label_rejects_unicode_without_panicking() {
        for label in ["🧬1", "éé", "c日本", "chr🧬"] {
            assert!(parse_chromosome_label(label).is_err());
        }
    }

    #[test]
    fn genomic_region_contains_enforces_bounds() {
        let region = GenomicRegion {
            chromosome: 1,
            start: 100,
            end: 200,
        };

        assert!(region.contains((1, 150)));
        assert!(!region.contains((1, 50)));
        assert!(!region.contains((2, 150)));
        assert!(!region.contains((1, 250)));
    }
}

/// The payload sent from the I/O producer to the compute consumers. It contains
/// the raw data for one variant and the necessary metadata to process it.
#[derive(Debug)]
pub struct WorkItem {
    pub data: Vec<u8>,
    pub reconciled_variant_index: ReconciledVariantIndex,
}

/// A boundary marker for a single fileset within a virtually-merged collection.
/// It contains the path to the .bed file and the starting global index for its variants.
#[derive(Debug, Clone)]
pub struct FilesetBoundary {
    pub bed_path: PathBuf,
    pub bim_path: PathBuf,
    pub fam_path: PathBuf,
    pub starting_global_index: u64,
}

/// This enum makes the pipeline choice a type-safe property of the computation.
/// At compile time, the program knows whether it's dealing with one file or many,
/// making it impossible to call the wrong I/O logic.
#[derive(Debug)]
pub enum PipelineKind {
    /// The simple case: one fileset, one .bed file to mmap.
    SingleFile(PathBuf),
    /// The multi-file case: a "virtual" fileset composed of multiple physical files.
    MultiFile(Vec<FilesetBoundary>),
}

/// Contains the score-specific information for a complex variant.
/// This is the part of a rule that changes for each score file.
#[derive(Debug, Clone)]
pub struct ScoreInfo {
    /// The effect allele as defined in the score file. This could theoretically
    /// differ between scores for the same variant.
    pub effect_allele: String,
    /// The other (non-effect) allele for the variant, used for disambiguation.
    pub other_allele: String,
    /// The effect weight for this specific score.
    pub weight: f64,
    /// The global column index for the score this rule applies to.
    pub score_column_index: ScoreColumnIndex,
}

/// A self-contained, grouped unit of work for a single unique complex variant.
/// This struct holds information that is shared across all scores that use this variant.
#[derive(Debug, Clone)]
pub struct GroupedComplexRule {
    /// The canonical chromosome and position for this complex locus. This information
    /// is vital for generating informative error messages.
    pub locus_chr_pos: (String, u32),

    /// A list of all plausible BIM contexts (genotype definitions). This data is
    /// now stored only once per complex variant, not duplicated for every score.
    pub possible_contexts: Vec<(BimRowIndex, String, String)>, // (BimRowIndex, allele1, allele2)

    /// How many contexts, the last ones, are rows that hold one allele alone. Their call of a
    /// person counts where no other context of the variant has one.
    pub one_allele: usize,

    /// A list of all scores that apply to this set of contexts.
    pub score_applications: Vec<ScoreInfo>,

    /// Whether every context's allele 2 is its REF as the genotypes write it, as the rows of a
    /// `.pvar` carry it. A `.bim` writes no REF, and the site rule reads one from the alleles.
    pub reference_declared: bool,
}
/// Defines the subset of individuals to be processed by the engine.
///
/// This enum makes the program's control flow explicit and type-safe. It is
/// impossible to ambiguously handle the "all vs. subset" cases.
#[derive(Debug)]
pub enum PersonSubset {
    /// Process all individuals from the .fam file.
    All,
    /// Process only a specific subset of individuals.
    /// Contains the sorted, 0-based indices from the original .fam file.
    Indices(Vec<u32>),
}

/// A "proof token" containing the complete, validated, and "compiled" blueprint for a
/// polygenic score calculation.
///
/// The successful creation of this struct is a guarantee that all input files were
/// valid and consistent. It contains the hyper-optimized data matrices that the
/// compute engine will execute.
#[derive(Debug)]
pub struct PreparationResult {
    // --- Private, compiled data matrices ---
    // These fields are private to guarantee their invariants. They are created once
    // by the `prepare` module and can only be read by downstream modules.
    exact: ExactPlan,
    sparse_score_columns: Vec<u32>,
    sparse_row_offsets: Vec<u64>,

    // --- Public metadata & lookup tables ---
    /// The sorted list of original `.bim` row indices for the "fast path."
    /// This is used by the I/O producer to filter the `.bed` file for all
    /// simple, unambiguous variants. The indices are global across all filesets.
    pub required_bim_indices: Vec<BimRowIndex>,
    /// A list of self-contained, grouped rules for variants that require complex,
    /// deferred resolution (the "slow path"). Each rule represents one unique
    /// complex variant and all scores that use it.
    pub complex_rules: Vec<GroupedComplexRule>,
    /// A map from a person's original .fam index to their compact output index.
    /// `None` if the person is not in the scored subset.
    pub person_fam_to_output_idx: Vec<Option<OutputPersonIndex>>,
    /// A map from the final, compact output index back to the original .fam file index.
    /// This is a critical optimization for the variant-major path.
    pub output_idx_to_fam_idx: Vec<OriginalPersonIndex>,
    /// The names of the scores being calculated, corresponding to matrix columns.
    pub score_names: Vec<String>,
    /// A vector containing the total number of variants that contribute to each score.
    /// This is used as the denominator for per-variant-average and missing % calculations.
    /// The order matches `score_names`.
    pub score_variant_counts: Vec<u32>,
    /// The scores that lack their joint rows.
    pub joint_rows: Vec<JointRows>,
    /// How many rows of each score, before `--blocks` splits it, the genotypes hold.
    pub coverage: Coverage,
    /// The exact subset of individuals to be processed.
    pub person_subset: PersonSubset,
    /// The list of Individual IDs (IIDs) for the individuals being scored, in the
    /// final output order.
    pub final_person_iids: Vec<String>,
    /// The number of individuals that will actually be scored in this run.
    pub num_people_to_score: usize,
    /// The total number of individuals found in the original .fam file.
    pub total_people_in_fam: usize,
    /// The total number of variants found across all original .bim files.
    pub total_variants_in_bim: u64,
    /// The number of variants successfully reconciled and included in the matrices.
    /// This corresponds to the number of rows in the compiled matrices.
    pub num_reconciled_variants: usize,
    /// The number of bytes per variant in the .bed file, calculated as CEIL(total_people_in_fam / 4).
    pub bytes_per_variant: u64,
    /// Flags indicating whether the required BIM indices correspond to complex contexts.
    required_is_complex: Vec<u8>,
    /// Mapping of kept byte positions used for complex variant spooling.
    /// Entries are sorted and unique to allow linear compaction during streaming.
    spool_compact_byte_index: Vec<u32>,
    /// Dense lookup table mapping original byte indices to compact spool indices.
    spool_dense_map: Vec<i32>,
    /// The number of bytes written per spooled variant row.
    spool_bytes_per_variant: u64,
    /// The type-safe representation of the I/O pipeline strategy.
    pub pipeline_kind: PipelineKind,
}

impl PreparationResult {
    /// The constructor is crate-private, enforcing the "Airlock" pattern.
    /// Only the `prepare` module can construct this "proof token".
    pub fn new(
        exact: ExactPlan,
        sparse_score_columns: Vec<u32>,
        sparse_row_offsets: Vec<u64>,
        required_bim_indices: Vec<BimRowIndex>,
        complex_rules: Vec<GroupedComplexRule>,
        score_names: Vec<String>,
        score_variant_counts: Vec<u32>,
        person_subset: PersonSubset,
        final_person_iids: Vec<String>,
        num_people_to_score: usize,
        total_people_in_fam: usize,
        total_variants_in_bim: u64,
        num_reconciled_variants: usize,
        bytes_per_variant: u64,
        person_fam_to_output_idx: Vec<Option<OutputPersonIndex>>,
        output_idx_to_fam_idx: Vec<OriginalPersonIndex>,
        required_is_complex: Vec<u8>,
        spool_compact_byte_index: Vec<u32>,
        spool_dense_map: Vec<i32>,
        spool_bytes_per_variant: u64,
        pipeline_kind: PipelineKind,
    ) -> Self {
        Self {
            exact,
            sparse_score_columns,
            sparse_row_offsets,
            required_bim_indices,
            complex_rules,
            score_names,
            score_variant_counts,
            joint_rows: Vec::new(),
            coverage: Coverage::default(),
            person_subset,
            final_person_iids,
            num_people_to_score,
            total_people_in_fam,
            total_variants_in_bim,
            num_reconciled_variants,
            bytes_per_variant,
            person_fam_to_output_idx,
            output_idx_to_fam_idx,
            required_is_complex,
            spool_compact_byte_index,
            spool_dense_map,
            spool_bytes_per_variant,
            pipeline_kind,
        }
    }

    // --- Public Getters for Private Data ---

    /// The plan's weights as exact integers, and the rounding of finished cells.
    #[inline(always)]
    pub fn exact(&self) -> &ExactPlan {
        &self.exact
    }

    /// Every CSR entry's weight: the f64 it was parsed from, recovered from the exact plan.
    pub fn sparse_weights(&self) -> Vec<f64> {
        let columns = &self.sparse_score_columns;
        (0..columns.len())
            .map(|entry| self.exact.entry_weight_f64(entry, columns[entry] as usize))
            .collect()
    }

    /// Every CSR entry's missing correction, as the join computed it.
    pub fn sparse_missing_corrections(&self) -> Vec<f64> {
        let columns = &self.sparse_score_columns;
        (0..columns.len())
            .map(|entry| self.exact.entry_correction_f64(entry, columns[entry] as usize))
            .collect()
    }

    /// Every score's flipped-allele baseline, rounded once from its exact value.
    pub fn baseline_missing_sum_by_score(&self) -> Vec<f64> {
        (0..self.score_names.len())
            .map(|score| self.exact.baseline_f64(score))
            .collect()
    }

    #[inline(always)]
    pub fn sparse_score_columns(&self) -> &[u32] {
        &self.sparse_score_columns
    }

    #[inline(always)]
    pub fn sparse_row_offsets(&self) -> &[u64] {
        &self.sparse_row_offsets
    }

    /// The bytes the CSR holds on the heap: the exact plan, the columns and the row offsets.
    pub fn csr_heap_bytes(&self) -> usize {
        self.exact
            .heap_bytes()
            .saturating_add(self.sparse_score_columns.capacity() * std::mem::size_of::<u32>())
            .saturating_add(self.sparse_row_offsets.capacity() * std::mem::size_of::<u64>())
    }

    #[inline(always)]
    pub fn sparse_row_range(&self, variant_idx: ReconciledVariantIndex) -> std::ops::Range<usize> {
        let idx = variant_idx.0 as usize;
        debug_assert!(idx + 1 < self.sparse_row_offsets.len());
        let start = self.sparse_row_offsets[idx] as usize;
        let end = self.sparse_row_offsets[idx + 1] as usize;
        debug_assert!(end >= start);
        debug_assert!(end <= self.sparse_score_columns.len());
        start..end
    }

    #[inline(always)]
    pub fn variant_csr_view(&self, reconciled_idx: ReconciledVariantIndex) -> VariantCsrView<'_> {
        let range = self.sparse_row_range(reconciled_idx);
        VariantCsrView {
            score_columns: &self.sparse_score_columns[range.clone()],
            first_entry: range.start,
        }
    }

    #[inline(always)]
    pub fn original_person_index_for_output(
        &self,
        output_idx: OutputPersonIndex,
    ) -> OriginalPersonIndex {
        self.output_idx_to_fam_idx[output_idx.0 as usize]
    }

    #[inline(always)]
    pub fn required_is_complex(&self) -> &[u8] {
        &self.required_is_complex
    }

    #[inline(always)]
    pub fn spool_compact_byte_index(&self) -> &[u32] {
        &self.spool_compact_byte_index
    }

    #[inline(always)]
    pub fn spool_dense_map(&self) -> &[i32] {
        &self.spool_dense_map
    }

    #[inline(always)]
    pub fn spool_bytes_per_variant(&self) -> u64 {
        self.spool_bytes_per_variant
    }
}

// ========================================================================================
//                            Primitive Type Definitions
// ========================================================================================

/// An index into the original, full .fam file (e.g., one of 150,000).
///
/// This newtype prevents confusion between different index spaces at compile time.
/// The `#[repr(transparent)]` attribute guarantees this is a zero-cost abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct OriginalPersonIndex(pub u32);

/// An index into the compact, scored output person domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct OutputPersonIndex(pub u32);

/// An index into the original, full .bim file.
/// This wraps a u64, which is sufficient for a virtually unlimited number of
/// variants when merging filesets. This is a zero-cost abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BimRowIndex(pub u64);

/// An index into the reconciled variant rows.
/// This wraps a u32, which is sufficient for >4 billion variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ReconciledVariantIndex(pub u32);

/// An index corresponding to a specific score (a column in the conceptual matrix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ScoreColumnIndex(pub usize);

/// An index into the flattened CSR non-zero entry arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CsrEntryIndex(pub usize);

/// One matched CSR contribution for a variant: its score and its entry in the exact plan.
#[derive(Debug, Clone, Copy)]
pub struct CsrContribution {
    pub score_column: ScoreColumnIndex,
    pub entry: usize,
}

/// A read-only view over one variant's CSR contributions.
#[derive(Debug, Clone, Copy)]
pub struct VariantCsrView<'a> {
    score_columns: &'a [u32],
    first_entry: usize,
}

impl<'a> VariantCsrView<'a> {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.score_columns.is_empty()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.score_columns.len()
    }

    /// Walks the row by index: an iterator adapter over the slice can stay out of line in
    /// builds with several codegen units, a call per row visit in the scoring loops.
    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = CsrContribution> + 'a {
        let score_columns = self.score_columns;
        let first_entry = self.first_entry;
        (0..score_columns.len()).map(move |i| CsrContribution {
            score_column: ScoreColumnIndex(score_columns[i] as usize),
            entry: first_entry + i,
        })
    }
}
