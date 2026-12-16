//! Sites whose doses read several rows: a variant measured by more than one row, and the REF of a
//! site with several variants.
//!
//! Each reading of such a site a score needs becomes one more row of PLINK calls, made from the
//! site's rows 32 people at a time, so the engine scores it like any row of the file. A call 11
//! there is two copies of the scored allele, 10 one, 00 none and 01 an unknown dose.

use crate::pipeline_error::PipelineError;
use crate::score::cells::LaneTerm;
use crate::score::kernel::{LOW_BITS, WORD_CALLS};
use crate::score::site::{RowMatch, Site, SiteAllele};
use crate::score::types::{GroupedComplexRule, PreparationResult};
use rayon::prelude::*;

/// Loci a warning names as examples.
const MAX_CONFLICT_EXAMPLES: usize = 5;

/// People whose calls disagree, for one application of one rule: ((rule, application), people).
pub(crate) type Conflict = ((usize, usize), u64);

/// A site, its rows and the rows made from them.
pub(crate) struct SitePlan {
    rule: usize,
    /// The required row of each row of the site.
    pub(crate) rows: Vec<u32>,
    /// The last of them in the file, with which the site can be read.
    pub(crate) last: u32,
    /// The variant each row measures.
    variants: Vec<usize>,
    /// Whether each row's ALT is its allele 1: its REF is allele 2.
    alternate_is_allele1: Vec<bool>,
    /// How many rows name both of their alleles. The ones after them hold one allele alone.
    naming: usize,
    pub(crate) derived: Vec<DerivedRow>,
}

/// The calls of one allele of a site, and what they add.
pub(crate) struct DerivedRow {
    allele: SiteAllele,
    /// Whether the dose waits on every variant of the site: a (variant, score) that names the
    /// site's REF does.
    whole_site: bool,
    pub(crate) terms: Vec<LaneTerm>,
    /// The applications that count a missing dose here: the first of each (variant, score).
    counting: Vec<usize>,
}

/// One variant's copies of its ALT over the rows measuring it so far, for 32 people: the calls in
/// two bits, and masks in the low bit of each.
#[derive(Clone, Copy, Default)]
struct Measured {
    /// What the first called row says, as the calls of a row whose allele 1 is the ALT.
    calls: u64,
    called: u64,
    /// Where a later called row gave other copies.
    disagree: u64,
}

/// The two bits of every call that `mask` marks in its low bit.
fn both(mask: u64) -> u64 {
    mask * 3
}

/// Calls with allele 1 and allele 2 exchanged. A missing call stays one.
fn exchanged(calls: u64) -> u64 {
    calls ^ both(!(calls ^ (calls >> 1)) & LOW_BITS)
}

/// The plan of every rule, in the order the file completes their sites.
pub(crate) fn plan_sites(prep: &PreparationResult) -> Result<Vec<SitePlan>, PipelineError> {
    let mut sites = prep
        .complex_rules
        .par_iter()
        .enumerate()
        .map(|(index, rule)| SitePlan::new(prep, index, rule))
        .collect::<Result<Vec<_>, PipelineError>>()?;
    sites.sort_by_key(|site| site.last);
    Ok(sites)
}

impl SitePlan {
    /// The plan of `rule`, one site's rows and the score rows whose doses read several of them. The
    /// join built it by the site rule, so every score row names one allele of the site.
    fn new(prep: &PreparationResult, index: usize, rule: &GroupedComplexRule) -> Result<Self, PipelineError> {
        let locus = format!("{}:{}", rule.locus_chr_pos.0, rule.locus_chr_pos.1);
        let contexts = &rule.possible_contexts;
        let written: Vec<(usize, &str, &str)> = contexts
            .iter()
            .enumerate()
            .map(|(context, (_, allele1, allele2))| (context, allele2.as_str(), allele1.as_str()))
            .collect();
        let site = Site::new(&written, rule.reference_declared);
        let alleles = rule
            .score_applications
            .iter()
            .map(|score| match site.match_row(&score.effect_allele, &score.other_allele) {
                RowMatch::Scores(allele) => Ok(allele),
                RowMatch::NoVariant | RowMatch::Several => Err(PipelineError::Compute(format!(
                    "A plan's complex rule at {locus} holds a score row naming {} and {}, which name no one allele of its site.",
                    score.effect_allele, score.other_allele
                ))),
            })
            .collect::<Result<Vec<SiteAllele>, PipelineError>>()?;
        let rows = contexts
            .iter()
            .map(|(row, _, _)| {
                prep.required_bim_indices.binary_search(row).map(|required| required as u32).map_err(|_| {
                    PipelineError::Compute(format!("A plan's complex rule at {locus} reads row {}, which the plan does not.", row.0))
                })
            })
            .collect::<Result<Vec<u32>, PipelineError>>()?;
        let pair = |index: usize| (alleles[index].variant(), rule.score_applications[index].score_column_index);
        let mut derived: Vec<DerivedRow> = Vec::new();
        for (application, score) in rule.score_applications.iter().enumerate() {
            let allele = alleles[application];
            let whole_site = (0..alleles.len())
                .any(|other| pair(other) == pair(application) && site.reads_whole_site(alleles[other]));
            let counts = (0..application).all(|earlier| pair(earlier) != pair(application));
            let at = derived.iter().position(|row| (row.allele, row.whole_site) == (allele, whole_site));
            let at = at.unwrap_or_else(|| {
                derived.push(DerivedRow { allele, whole_site, terms: Vec::new(), counting: Vec::new() });
                derived.len() - 1
            });
            let row = &mut derived[at];
            prep.exact().push_application(score.score_column_index.0, score.weight, counts, &mut row.terms);
            if counts {
                row.counting.push(application);
            }
        }
        Ok(Self {
            rule: index,
            last: rows.iter().copied().max().unwrap_or(0),
            rows,
            variants: site.row_variants().to_vec(),
            // A row whose first written allele, allele 2, is its REF has allele 1 as its ALT.
            alternate_is_allele1: site.first_is_reference().to_vec(),
            naming: contexts.len() - rule.one_allele,
            derived,
        })
    }

    /// Makes the derived rows of `people` people from the packed calls of the site's rows, one after
    /// another in `out`, and adds whose calls disagree to `conflicts`. A variant's copies of its ALT
    /// are the one value its called rows agree on: its rows are measurements of one quantity, and a
    /// missing call is no measurement. A row holding one allele alone, which may be a probe for
    /// another allele than the variant's, is read where no other row has a call. The site's REF
    /// copies are the ploidy, two on a `.bed`, less every ALT's at the site; a variant's own REF
    /// copies are two less its ALT's.
    pub(crate) fn derive(&self, rows: &[&[u8]], people: usize, out: &mut [u8], conflicts: &mut Vec<Conflict>) {
        let words = people.div_ceil(WORD_CALLS);
        let variants = self.variants.iter().max().map_or(0, |last| last + 1);
        let mut measured = vec![Measured::default(); variants];
        let mut disagreeing = vec![0u64; self.derived.len()];
        for word in 0..words {
            let left = people - word * WORD_CALLS;
            let within = if left < WORD_CALLS { LOW_BITS & ((1 << (2 * left)) - 1) } else { LOW_BITS };
            measured.fill(Measured::default());
            for (context, row) in rows.iter().enumerate() {
                let calls = u64::from_le_bytes(row.as_chunks::<8>().0[word]);
                let state = &mut measured[self.variants[context]];
                let mut called = (!calls | (calls >> 1)) & within;
                if context >= self.naming {
                    called &= !state.called;
                }
                let calls = if self.alternate_is_allele1[context] { calls } else { exchanged(calls) };
                let differs = calls ^ state.calls;
                state.disagree |= state.called & called & (differs | (differs >> 1));
                state.calls |= calls & both(called & !state.called);
                state.called |= called;
            }
            // Everyone's copies of every ALT together, none to two, or more where no mask has them.
            let (mut none, mut one, mut two) = (within, 0u64, 0u64);
            let (mut called, mut disagree) = (within, 0u64);
            for state in &measured {
                let (low, high) = (state.calls, state.calls >> 1);
                let (zero, single, double) = (low & high, high & !low, !low & !high);
                (none, one, two) =
                    (none & zero, (one & zero) | (none & single), (two & zero) | (one & single) | (none & double));
                called &= state.called;
                disagree |= state.disagree;
            }
            let fits = none | one | two;
            for (index, row) in self.derived.iter().enumerate() {
                let state = &measured[row.allele.variant()];
                let (known, conflict) = if row.whole_site {
                    (called & !disagree & fits, disagree | (called & !fits))
                } else {
                    (state.called & !state.disagree, state.disagree)
                };
                let calls = match row.allele {
                    SiteAllele::Alternate(_) => exchanged(state.calls),
                    SiteAllele::Reference(_) if row.whole_site => both(none) | (one << 1),
                    SiteAllele::Reference(_) => state.calls,
                };
                let calls = (calls & both(known)) | (within & !known);
                out[(index * words + word) * 8..][..8].copy_from_slice(&calls.to_le_bytes());
                disagreeing[index] += u64::from((conflict & within).count_ones());
            }
        }
        for (row, people) in self.derived.iter().zip(disagreeing) {
            if people > 0 {
                conflicts.extend(row.counting.iter().map(|&application| ((self.rule, application), people)));
            }
        }
    }
}

/// The warning for doses left missing because calls disagreed, naming the first loci. None when
/// every call agreed.
pub(crate) fn conflict_report(conflicts: &[Conflict], prep_result: &PreparationResult) -> Option<String> {
    use std::fmt::Write;
    if conflicts.is_empty() {
        return None;
    }
    let total: u64 = conflicts.iter().map(|(_, count)| count).sum();
    let mut text = String::new();
    writeln!(
        text,
        "> Warning: {total} dose(s) at {} (variant, score) pair(s) are missing because the calls they need disagree: rows measuring one variant give different copies, or the ALTs' copies at a site pass the ploidy. Examples:",
        conflicts.len()
    )
    .unwrap();
    for &((rule_idx, application_idx), count) in conflicts.iter().take(MAX_CONFLICT_EXAMPLES) {
        let rule = &prep_result.complex_rules[rule_idx];
        let score_info = &rule.score_applications[application_idx];
        writeln!(
            text,
            ">   - {}:{} effect allele {} (other {}) in score '{}': {count} people",
            rule.locus_chr_pos.0,
            rule.locus_chr_pos.1,
            score_info.effect_allele,
            score_info.other_allele,
            prep_result.score_names[score_info.score_column_index.0]
        )
        .unwrap();
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::cells::ExactPlan;
    use crate::score::engine::{self, Dispatch, Outcome, Settings, Split};
    use crate::score::io::{BedSource, once, open_bed_source};
    use crate::score::pipeline::MemoryBudget;
    use crate::score::types::{
        BimRowIndex, FilesetBoundary, PersonSubset, PipelineKind, ScoreColumnIndex, ScoreInfo,
    };
    use ahash::AHashMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicU64;

    /// A plan of `rules` alone, which require every one of the file's `total_variants` rows.
    fn test_prep_result(
        rules: Vec<GroupedComplexRule>,
        total_people: usize,
        kept: &[u32],
        num_scores: usize,
        total_variants: usize,
    ) -> PreparationResult {
        let names: Vec<String> = (0..num_scores).map(|i| format!("S{i}")).collect();
        let offsets = vec![0; total_variants + 1];
        PreparationResult {
            exact: ExactPlan::new(Vec::new(), &[], &[], &offsets, &rules, &names).expect("exact plan"),
            sparse_score_columns: Vec::new(),
            sparse_row_offsets: offsets,
            required_bim_indices: (0..total_variants as u64).map(BimRowIndex).collect(),
            complex_rules: rules,
            score_names: names,
            score_variant_counts: vec![0; num_scores],
            coverage: Default::default(),
            person_subset: PersonSubset::Indices(kept.to_vec()),
            final_person_iids: kept.iter().map(|person| format!("IID{person}")).collect(),
            num_people_to_score: kept.len(),
            total_variants_in_bim: total_variants as u64,
            bytes_per_variant: total_people.div_ceil(4) as u64,
            pipeline_kind: PipelineKind::SingleFile(PathBuf::from("test")),
        }
    }

    fn score(prep: &PreparationResult, sources: &[BedSource], dispatch: Dispatch, split: Split) -> Result<Outcome, PipelineError> {
        let scored = AtomicU64::new(0);
        let settings = Settings { budget: MemoryBudget::of(usize::MAX, 0), dispatch, split, scored: &scored };
        engine::run(prep, sources, &settings)
    }

    /// A small deterministic generator, so the scenarios need no seeding API.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn bed_bytes(rows: &[Vec<u8>]) -> Vec<u8> {
        let mut data = vec![0x6c, 0x1b, 0x01];
        for row in rows {
            data.extend_from_slice(row);
        }
        data
    }

    /// Random packed genotypes (missing calls and padding bits included) and random sites: a REF
    /// written in one of two frames, ALTs drawn from a small vocabulary so a variant is often
    /// measured by several rows, and score rows naming an ALT or the REF of a variant. Rows are
    /// often shared between sites, so the calls of one variant's rows agree only by chance.
    struct Scenario {
        total_people: usize,
        rows: Vec<Vec<u8>>,
        rules: Vec<GroupedComplexRule>,
        kept: Vec<u32>,
        num_scores: usize,
    }

    impl Scenario {
        fn random(seed: u64, total_people: usize, keep_all: bool) -> Self {
            // Each ALT beside the REF C, and the same variant written in the frame of the REF CA.
            const VARIANTS: [[(&str, &str); 2]; 3] = [
                [("C", "T"), ("CA", "TA")],
                [("C", "G"), ("CA", "GA")],
                [("C", "A"), ("CA", "AA")],
            ];
            let mut rng = SplitMix64(seed);
            let num_variants = 40;
            // Rows that often agree: each row is a copy of an earlier one with a few calls changed.
            let mut rows: Vec<Vec<u8>> = Vec::new();
            for _ in 0..num_variants {
                let row = match rows.len() {
                    0 => (0..total_people.div_ceil(4)).map(|_| rng.next() as u8).collect(),
                    known => {
                        let mut row = rows[rng.below(known)].clone();
                        for byte in &mut row {
                            if rng.below(4) == 0 {
                                *byte ^= 1 << (2 * rng.below(4));
                            }
                        }
                        row
                    }
                };
                rows.push(row);
            }
            let num_scores = 1 + rng.below(4);
            let mut rules = Vec::new();
            for rule_idx in 0..60 {
                let num_contexts = 2 + rng.below(5);
                let possible_contexts: Vec<(BimRowIndex, String, String)> = (0..num_contexts)
                    .map(|_| {
                        let (reference, alternate) = VARIANTS[rng.below(VARIANTS.len())][rng.below(2)];
                        // A `.bim` writes its alleles in either order.
                        let (allele1, allele2) = if rng.below(2) == 0 {
                            (alternate, reference)
                        } else {
                            (reference, alternate)
                        };
                        (
                            BimRowIndex(rng.below(num_variants) as u64),
                            allele1.to_string(),
                            allele2.to_string(),
                        )
                    })
                    .collect();
                let score_applications = (0..1 + rng.below(4))
                    .map(|_| {
                        let (_, allele1, allele2) = &possible_contexts[rng.below(num_contexts)];
                        let (effect_allele, other_allele) = if rng.below(2) == 0 {
                            (allele1.clone(), allele2.clone())
                        } else {
                            (allele2.clone(), allele1.clone())
                        };
                        ScoreInfo {
                            effect_allele,
                            other_allele,
                            weight: rng.unit() * 3.0 - 1.5,
                            score_column_index: ScoreColumnIndex(rng.below(num_scores)),
                        }
                    })
                    .collect();
                rules.push(GroupedComplexRule {
                    locus_chr_pos: ("22".to_string(), 1000 + rule_idx),
                    possible_contexts,
                    one_allele: rng.below(num_contexts),
                    score_applications,
                    reference_declared: false,
                });
            }
            // A site with more rows than a table covers, one variant measured by all of them.
            rules.push(GroupedComplexRule {
                locus_chr_pos: ("22".to_string(), 5000),
                possible_contexts: (0..6)
                    .map(|variant| (BimRowIndex(variant), "G".to_string(), "A".to_string()))
                    .collect(),
                one_allele: 0,
                score_applications: vec![
                    ScoreInfo {
                        effect_allele: "G".to_string(),
                        other_allele: "A".to_string(),
                        weight: 0.7,
                        score_column_index: ScoreColumnIndex(0),
                    },
                    ScoreInfo {
                        effect_allele: "A".to_string(),
                        other_allele: "G".to_string(),
                        weight: -0.3,
                        score_column_index: ScoreColumnIndex(0),
                    },
                ],
                reference_declared: false,
            });

            let mut kept: Vec<u32> = (0..total_people as u32)
                .filter(|_| keep_all || rng.below(3) != 0)
                .collect();
            if kept.is_empty() {
                kept.push(total_people as u32 - 1);
            }
            Self {
                total_people,
                rows,
                rules,
                kept,
                num_scores,
            }
        }

        fn genotype(&self, bim_row_index: BimRowIndex, fam_idx: usize) -> u8 {
            (self.rows[bim_row_index.0 as usize][fam_idx / 4] >> ((fam_idx % 4) * 2)) & 0b11
        }

        fn prep_result(&self) -> PreparationResult {
            test_prep_result(self.rules.clone(), self.total_people, &self.kept, self.num_scores, self.rows.len())
        }

        /// The rows as local files that start at `starts`, and the plan that reads them there.
        fn local(&self, dir: &Path, starts: &[usize]) -> (PreparationResult, Vec<BedSource>) {
            let mut prep = self.prep_result();
            let mut boundaries = Vec::new();
            let mut sources = Vec::new();
            for (part, &start) in starts.iter().enumerate() {
                let end = starts.get(part + 1).copied().unwrap_or(self.rows.len());
                let bed_path = dir.join(format!("part{part}-of-{}.bed", starts.len()));
                std::fs::write(&bed_path, bed_bytes(&self.rows[start..end])).expect("write test bed");
                sources.push(open_bed_source(&bed_path, None).expect("open test bed"));
                boundaries.push(FilesetBoundary {
                    bim_path: bed_path.with_extension("bim"),
                    fam_path: bed_path.with_extension("fam"),
                    bed_path,
                    starting_global_index: start as u64,
                });
            }
            if starts.len() > 1 {
                prep.pipeline_kind = PipelineKind::MultiFile(boundaries);
            }
            (prep, sources)
        }
    }

    /// The site rule person by person: every person, every rule, every application, in that
    /// order, with each variant's copies taken from the list of its rows' called copies.
    fn reference_resolve(
        scenario: &Scenario,
        prep_result: &PreparationResult,
    ) -> Outcome {
        let num_scores = prep_result.score_names.len();
        let exact = prep_result.exact();
        let stride = exact.stride();
        let mut scores = vec![0i64; prep_result.num_people_to_score * stride];
        let mut counts = vec![0u32; prep_result.num_people_to_score * num_scores];
        let mut conflicts: AHashMap<(usize, usize), u64> = AHashMap::new();
        for (person, &fam_idx) in scenario.kept.iter().enumerate() {
            let fam_idx = fam_idx as usize;
            for (rule_idx, rule) in prep_result.complex_rules.iter().enumerate() {
                let rows: Vec<(usize, &str, &str)> = rule
                    .possible_contexts
                    .iter()
                    .enumerate()
                    .map(|(context, (_, allele1, allele2))| (context, allele2.as_str(), allele1.as_str()))
                    .collect();
                let site = Site::new(&rows, rule.reference_declared);
                let variants = site.variants().len();
                // Every variant's called copies of its ALT, over its rows.
                let mut called: Vec<Vec<u32>> = vec![Vec::new(); variants];
                for (context, (bim_row, _, _)) in rule.possible_contexts.iter().enumerate() {
                    let allele1 = match scenario.genotype(*bim_row, fam_idx) {
                        0b00 => 2,
                        0b10 => 1,
                        0b11 => 0,
                        _ => continue,
                    };
                    // A row whose REF is allele 2 has allele 1 as its ALT.
                    let copies = if site.first_is_reference()[context] { allele1 } else { 2 - allele1 };
                    let called = &mut called[site.row_variants()[context]];
                    if called.is_empty() || context < rows.len() - rule.one_allele {
                        called.push(copies);
                    }
                }
                // Each variant's copies: Some(Ok) when its calls agree, Some(Err) when they do not.
                let copies: Vec<Option<Result<u32, ()>>> = called
                    .iter()
                    .map(|calls| {
                        let first = *calls.first()?;
                        Some(if calls.iter().all(|&c| c == first) { Ok(first) } else { Err(()) })
                    })
                    .collect();
                let alleles: Vec<SiteAllele> = rule
                    .score_applications
                    .iter()
                    .map(|info| match site.match_row(&info.effect_allele, &info.other_allele) {
                        RowMatch::Scores(allele) => allele,
                        other => panic!("scenario rule names no one allele: {other:?}"),
                    })
                    .collect();
                let key = |index: usize| {
                    (
                        alleles[index].variant(),
                        rule.score_applications[index].score_column_index.0,
                    )
                };
                for (index, score_info) in rule.score_applications.iter().enumerate() {
                    let column = score_info.score_column_index.0;
                    let first_of_pair = (0..index).all(|earlier| key(earlier) != key(index));
                    let whole_site = (0..alleles.len())
                        .any(|other| key(other) == key(index) && site.reads_whole_site(alleles[other]));
                    let dose: Result<u32, bool> = if whole_site {
                        if copies.iter().any(|c| matches!(c, Some(Err(())))) {
                            Err(true)
                        } else if copies.iter().any(Option::is_none) {
                            Err(false)
                        } else {
                            let alternates: u32 = copies.iter().map(|c| c.unwrap().unwrap()).sum();
                            match (alleles[index], alternates) {
                                (_, total) if total > 2 => Err(true),
                                (SiteAllele::Reference(_), total) => Ok(2 - total),
                                (SiteAllele::Alternate(variant), _) => Ok(copies[variant].unwrap().unwrap()),
                            }
                        }
                    } else {
                        // A variant's own REF copies are two less its ALT's.
                        match (alleles[index], copies[alleles[index].variant()]) {
                            (SiteAllele::Alternate(_), Some(Ok(copies))) => Ok(copies),
                            (SiteAllele::Reference(_), Some(Ok(copies))) => Ok(2 - copies),
                            (_, Some(Err(()))) => Err(true),
                            (_, None) => Err(false),
                        }
                    };
                    match dose {
                        Ok(0) => {}
                        Ok(dose) => {
                            let mut terms = Vec::new();
                            exact.push_application(column, score_info.weight, false, &mut terms);
                            for term in terms {
                                let lane = &mut scores[person * stride + term.lane as usize];
                                *lane = lane.wrapping_add(term.adds[dose as usize]);
                            }
                        }
                        Err(conflict) => {
                            if first_of_pair {
                                counts[person * num_scores + column] += 1;
                                if conflict {
                                    *conflicts.entry((rule_idx, index)).or_default() += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut conflicts: Vec<((usize, usize), u64)> = conflicts.into_iter().collect();
        conflicts.sort_unstable();
        Outcome { cells: scores, counts, conflicts }
    }

    #[test]
    fn derived_rows_score_what_the_site_rule_gives_each_person() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut conflicting, mut reference_scored) = (0u64, false);
        for (seed, total_people, keep_all) in [
            (1, 1, true),
            (2, 3, true),
            (3, 5, false),
            (4, 37, true),
            (5, 37, false),
            (6, 1001, false),
            (7, 1003, true),
        ] {
            let scenario = Scenario::random(seed, total_people, keep_all);
            let prep = scenario.prep_result();
            let want = reference_resolve(&scenario, &prep);
            conflicting += want.conflicts.iter().map(|(_, count)| count).sum::<u64>();
            reference_scored |= plan_sites(&prep).expect("site plans").iter().any(|site| {
                site.derived.iter().any(|row| row.whole_site && matches!(row.allele, SiteAllele::Reference(_)))
            });
            let scenario_dir = dir.path().join(format!("seed{seed}"));
            std::fs::create_dir_all(&scenario_dir).expect("scenario dir");
            for (dispatch, split) in [
                (Dispatch::Decide, Split::Decide),
                (Dispatch::Dense, Split::People),
                (Dispatch::Sparse, Split::Rows),
            ] {
                let whole = scenario.local(&scenario_dir, &[0]);
                let parts = scenario.local(&scenario_dir, &[0, 13, 29]);
                for (label, (prep, sources)) in
                    [("whole", whole), ("parts", parts), ("once", (scenario.prep_result(), once(bed_bytes(&scenario.rows))))]
                {
                    let got = score(&prep, &sources, dispatch, split).expect("scores");
                    let context = format!("seed {seed}, {total_people} people, {label}, {dispatch:?} {split:?}");
                    assert!(got.cells == want.cells, "cells: {context}");
                    assert_eq!(got.counts, want.counts, "{context}");
                    assert_eq!(got.conflicts, want.conflicts, "{context}");
                }
            }
        }
        // The scenarios must reach disagreeing measurements and REF doses, not only lone ALTs.
        assert!(conflicting > 0 && reference_scored);
    }

    /// The rule with `rows` at one site, given as (allele 1, allele 2) with the calls of four
    /// people each, and `applications` as (effect, other, weight) of one score.
    fn site_prep(rows: &[(&str, &str, [u8; 4])], applications: &[(&str, &str, f64)]) -> (PreparationResult, Vec<Vec<u8>>) {
        let rule = GroupedComplexRule {
            locus_chr_pos: ("1".to_string(), 100),
            possible_contexts: rows
                .iter()
                .enumerate()
                .map(|(row, (allele1, allele2, _))| (BimRowIndex(row as u64), allele1.to_string(), allele2.to_string()))
                .collect(),
            one_allele: 0,
            score_applications: applications
                .iter()
                .map(|&(effect, other, weight)| ScoreInfo {
                    effect_allele: effect.to_string(),
                    other_allele: other.to_string(),
                    weight,
                    score_column_index: ScoreColumnIndex(0),
                })
                .collect(),
            reference_declared: false,
        };
        let bed_rows = rows
            .iter()
            .map(|(_, _, calls)| {
                vec![calls.iter().enumerate().fold(0u8, |byte, (person, call)| byte | (call << (2 * person)))]
            })
            .collect();
        (test_prep_result(vec![rule], 4, &[0, 1, 2, 3], 1, rows.len()), bed_rows)
    }

    /// Each person's sum and missing count for the one score of `prep_result` over `bed_rows`, and
    /// the doses its warning counts.
    fn resolved_site(prep_result: &PreparationResult, bed_rows: &[Vec<u8>]) -> (Vec<f64>, Vec<u32>, u64) {
        let got = score(prep_result, &once(bed_bytes(bed_rows)), Dispatch::Decide, Split::Decide).expect("scores");
        let stride = prep_result.exact().stride();
        let sums = got.cells.chunks(stride).map(|lanes| prep_result.exact().sum(0, lanes)).collect();
        (sums, got.counts, got.conflicts.iter().map(|(_, count)| count).sum())
    }

    // PLINK codes: 00 two copies of allele 1, 10 one, 11 none, 01 missing.
    const HOM_ALT: u8 = 0b00;
    const HET: u8 = 0b10;
    const HOM_REF: u8 = 0b11;
    const MISSING: u8 = 0b01;

    #[test]
    fn the_ref_of_a_split_site_is_the_ploidy_less_every_alt() {
        // A>G and A>T split: people G/A, T/A, G/T and T/T.
        let rows = [
            ("G", "A", [HET, HOM_REF, HET, HOM_REF]),
            ("T", "A", [HOM_REF, HET, HET, HOM_ALT]),
        ];
        let (prep_result, bed_rows) = site_prep(&rows, &[("A", "G", 1.0)]);
        assert_eq!(resolved_site(&prep_result, &bed_rows), (vec![1.0, 1.0, 0.0, 0.0], vec![0; 4], 0));
        // Named through the other ALT, it is the same allele.
        let (prep_result, bed_rows) = site_prep(&rows, &[("A", "T", 1.0)]);
        assert_eq!(resolved_site(&prep_result, &bed_rows).0, vec![1.0, 1.0, 0.0, 0.0]);
        // A missing call on either row leaves the REF's dose unknown; ALTs past the ploidy conflict.
        let rows = [
            ("G", "A", [MISSING, HOM_ALT, HET, HOM_REF]),
            ("T", "A", [HOM_REF, HET, MISSING, HOM_REF]),
        ];
        let (prep_result, bed_rows) = site_prep(&rows, &[("A", "G", 1.0), ("G", "A", 0.5)]);
        assert_eq!(resolved_site(&prep_result, &bed_rows), (vec![0.0, 0.0, 0.0, 2.0], vec![1, 1, 1, 0], 1));
    }

    #[test]
    fn repeated_rows_of_one_variant_score_the_dose_their_calls_agree_on() {
        let rows = [
            ("G", "A", [HET, HOM_ALT, MISSING, HET]),
            ("G", "A", [HET, HET, HOM_REF, MISSING]),
        ];
        let (prep_result, bed_rows) = site_prep(&rows, &[("G", "A", 1.0)]);
        // Agreeing calls give their dose, a missing call is no measurement, and calls that
        // disagree leave the dose missing and are reported.
        assert_eq!(resolved_site(&prep_result, &bed_rows), (vec![1.0, 0.0, 0.0, 1.0], vec![0, 1, 0, 0], 1));
        // One missing dose per (variant, score), however many rows of the score name the variant.
        let (prep_result, bed_rows) = site_prep(&rows, &[("G", "A", 1.0), ("A", "G", 0.25)]);
        assert_eq!(resolved_site(&prep_result, &bed_rows), (vec![1.25, 0.0, 0.5, 1.25], vec![0, 1, 0, 0], 1));
    }

    #[test]
    fn a_truncated_bed_is_an_error_that_names_the_row() {
        let scenario = Scenario::random(12, 10, true);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("truncated.bed");
        let mut data = bed_bytes(&scenario.rows);
        data.truncate(data.len() - 1);
        std::fs::write(&path, data).expect("write truncated bed");
        let sources = [open_bed_source(&path, None).expect("open truncated bed")];
        let Err(error) = score(&scenario.prep_result(), &sources, Dispatch::Decide, Split::Decide) else {
            panic!("a truncated row must fail the run");
        };
        assert!(error.to_string().contains("variant at BIM row 39"), "{error}");
    }
}
