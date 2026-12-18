//! Weights meet calls: for each site of a batch, which row a weight counts, and which allele of it.
//!
//! Most weights count a row of the batch as it is. Three doses are no single row's, and a row of the
//! batch's kind is made for each: the copies of a variant that several rows measure, the copies of
//! the REF at a site with several variants, and the copies of a variant whose score names that REF
//! too, which wait for the whole site (`score/site.rs`). All three are one rule. A made row holds the
//! copies of one allele for the people whose variants there are all called, by rows that agree, with
//! at most two copies in all. Anybody else has a missing call in it. A row that holds one allele
//! alone fills in where no other row of the variant has a call.
//!
//! Dominant and recessive rows count half of `min(d, 2 - d)` of the `d` copies beside half of the
//! copies themselves ([`Factor::Unlike`]). The row that holds `min(d, 2 - d)` is a made one too.

use crate::assembly::SharedSnps;
use crate::calls::dosage::{Dose, pass as beyond_rounding};
use crate::calls::{Calls, Chrom, Positions, SiteBatch, Unit};
use crate::score::blocks::BlockPartition;
use crate::score::site::{
    BothWays, RowMatch, ScoreStrand, Site, SiteAllele, TurnedPairs, UNSEEN, add_row, match_lone_row,
    names_no_alternate, trimmed,
};
use crate::score::unmatched::{Lost, Rows, Strands, Unmatched, UnmatchedRows, alleles_seen};
use crate::score::weights::{Factor, Weight};
use rayon::prelude::*;
use std::ops::Range;

/// What a copy of one allele of a row adds: `digits * 10^exponent`, as [`Weight::per_copy`] gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Term {
    /// A row of the batch, or, from the batch's length on, one of [`Joined::made`].
    pub(crate) row: u32,
    /// A score's column, or with blocks also that of one of its blocks.
    pub(crate) column: u32,
    pub(crate) digits: i64,
    pub(crate) exponent: i16,
    /// Whether the weight counts the row's first allele: two copies less those of the second.
    pub(crate) first: bool,
    /// Whether a missing call lacks the score a variant: true for one term of each variant and score.
    pub(crate) counts: bool,
}

/// What some rows of a batch add to the scores.
#[derive(Debug)]
pub(crate) struct Joined {
    /// The rows made after the batch's own, of the same kind.
    pub(crate) made: Calls<'static>,
    /// By row, and then by column.
    pub(crate) terms: Vec<Term>,
}

/// The weights of a run, and what the rows so far say of them.
pub(crate) struct Join<'w> {
    /// In genome order.
    weights: &'w [Weight],
    /// The (effect, other) alleles that the weights name.
    pairs: &'w [(Box<str>, Box<str>)],
    /// Those pairs on the other strand, where they are single bases.
    turned: TurnedPairs,
    /// The strand of each score's rows that fit on both; of a score past the end, as written.
    strands: &'w [ScoreStrand],
    people: usize,
    scores: usize,
    /// The blocks (`--blocks`) whose parts of each score have columns after the score's own.
    blocks: Option<&'w BlockPartition>,
    /// Whether to keep the weights that add no variant to their score.
    unmatched: bool,
}

/// How much of the scores the genotypes hold. Each thread counts for itself.
#[derive(Debug)]
pub(crate) struct Counts {
    /// The variants that each column is matched to.
    pub(crate) variants: Vec<u32>,
    /// For each score, its rows that name an allele of them.
    pub(crate) rows: Vec<Rows>,
    /// For each score, its SNPs at positions where the genotypes have one.
    pub(crate) snps: Vec<SharedSnps>,
    /// For each score, its rows by the strand they fit on, and those that name no allele of the genotypes.
    pub(crate) strands: Vec<Strands>,
    pub(crate) lost: Vec<Lost>,
}

impl Counts {
    pub(crate) fn new(scores: usize, columns: usize) -> Self {
        Self {
            variants: vec![0; columns],
            rows: vec![Rows::default(); scores],
            snps: vec![SharedSnps::default(); scores],
            strands: vec![Strands::default(); scores],
            lost: vec![Lost::default(); scores],
        }
    }

    /// Takes back what the marked `scores` have counted.
    pub(crate) fn clear(&mut self, scores: &[bool]) {
        let per_score = self.variants.len() / scores.len().max(1);
        for score in (0..scores.len()).filter(|&score| scores[score]) {
            self.variants[score * per_score..(score + 1) * per_score].fill(0);
            self.rows[score] = Rows::default();
            self.snps[score] = SharedSnps::default();
            self.strands[score] = Strands::default();
            self.lost[score] = Lost::default();
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.variants.iter_mut().zip(&other.variants).for_each(|(all, variants)| *all += variants);
        self.rows.iter_mut().zip(&other.rows).for_each(|(all, rows)| all.merge(rows));
        self.snps.iter_mut().zip(&other.snps).for_each(|(all, snps)| all.merge(snps));
        self.strands.iter_mut().zip(&other.strands).for_each(|(all, strands)| all.merge(strands));
        self.lost.iter_mut().zip(&other.lost).for_each(|(all, rows)| all.merge(rows));
    }
}

/// What a stretch of the genotypes says of the weights there, beside their [`Counts`].
#[derive(Debug)]
pub(crate) struct Found {
    /// The weights from the first position to the last of each stretch.
    weights: Vec<Range<usize>>,
    pub(crate) conflicts: Conflicts,
    /// The weights that add no variant to their score, if they are asked for.
    pub(crate) unmatched: Option<UnmatchedRows>,
}

impl Found {
    pub(crate) fn new(unmatched: bool) -> Self {
        Self {
            weights: Vec::new(),
            conflicts: Conflicts::default(),
            unmatched: unmatched.then(UnmatchedRows::new),
        }
    }

    /// Adds what another stretch of the genotypes, or the weights of other chromosomes, have. The
    /// warnings give their examples in the order these come.
    pub(crate) fn merge(&mut self, found: Self) {
        self.weights.extend(found.weights);
        self.conflicts.merge(found.conflicts);
        if let (Some(all), Some(unmatched)) = (&mut self.unmatched, found.unmatched) {
            all.merge(unmatched);
        }
    }

    /// Takes back what was found of the marked `scores`, but for the calls that disagree.
    pub(crate) fn clear(&mut self, scores: &[bool]) {
        if let Some(unmatched) = &mut self.unmatched {
            unmatched.clear(scores);
        }
    }

    /// Tells of the `weights` at the `covered` positions, which lie inside a gVCF's blocks without a base
    /// there, that they do, and counts them as `lost` to their scores.
    pub(crate) fn lie_in_blocks(&mut self, weights: &[Weight], covered: &Positions, lost: &mut [Lost]) {
        let lies = |(chromosome, position)| covered.on(&Chrom::Number(chromosome)).binary_search(&position).is_ok();
        if let Some(unmatched) = &mut self.unmatched {
            unmatched.lie_in_blocks(lies);
        }
        for weight in weights.iter().filter(|weight| weight.of_row() && lies(weight.key())) {
            lost[weight.column as usize].in_reference_block.add(weight.value());
        }
    }
}

impl<'w> Join<'w> {
    /// `weights` ascend by position. The rows no genotypes match are kept when `unmatched`.
    pub(crate) fn new(
        weights: &'w [Weight],
        pairs: &'w [(Box<str>, Box<str>)],
        scores: usize,
        people: usize,
        blocks: Option<&'w BlockPartition>,
        unmatched: bool,
    ) -> Self {
        Self { weights, pairs, turned: TurnedPairs::new(pairs), strands: &[], people, scores, blocks, unmatched }
    }

    /// The same weights, where each score's rows that do not show their strand are on that of `strands`.
    pub(crate) fn on(self, strands: &'w [ScoreStrand]) -> Self {
        Self { strands, ..self }
    }

    /// How the row of a `weight` `meets` a site, as its file has it and on the other strand.
    fn both(&self, weight: &Weight, meets: impl Fn(&str, &str) -> RowMatch) -> BothWays {
        let (effect, other) = &self.pairs[weight.pair as usize];
        BothWays::new((effect, other), self.turned.of(weight.pair, self.strand(weight)), meets)
    }

    /// What is known of the strand of the score of a `weight`.
    fn strand(&self, weight: &Weight) -> ScoreStrand {
        self.strands.get(weight.column as usize).copied().unwrap_or_default()
    }

    /// What tells the alleles of a `weight`, as written and on the other strand.
    fn told_by(&self, weight: &Weight) -> (u32, bool) {
        (weight.pair, self.strand(weight).looked_up)
    }

    /// What of these counts for a `weight`. `whole` says whether the genotypes name both alleles at the site.
    fn decide(&self, weight: &Weight, row: &BothWays, whole: bool, counts: &mut Counts) -> RowMatch {
        let score = self.strand(weight);
        if weight.of_row() {
            counts.strands[weight.column as usize].add(weight.value(), row, score, whole);
        }
        row.on(score)
    }

    pub(crate) fn weights(&self) -> &'w [Weight] {
        self.weights
    }

    /// The counts of a thread that has matched nothing yet.
    pub(crate) fn counts(&self) -> Counts {
        Counts::new(self.scores, self.scores * self.blocks.map_or(1, BlockPartition::columns_per_score))
    }

    /// What no genotypes say yet.
    pub(crate) fn found(&self) -> Found {
        Found::new(self.unmatched)
    }

    /// Where the weights lie, and so what to read of the genotypes.
    pub(crate) fn positions(&self) -> Positions {
        let sites = self.weights.chunk_by(|a, b| a.key() == b.key());
        sites.map(|site| (Chrom::Number(site[0].chromosome), site[0].position)).collect()
    }

    /// Matches the weights at the positions of `rows`, which hold every row of `batch` at each of
    /// them. The dosages of the batch count `unit`. Stretches of the genotypes may be matched at once,
    /// in any order; [`Found::merge`] puts together what they found, and [`Join::finish`] ends it.
    pub(crate) fn rows(
        &self,
        batch: &SiteBatch<'_>,
        rows: Range<usize>,
        unit: Unit,
        counts: &mut Counts,
    ) -> (Joined, Found) {
        let mut plan = Plan { rows: batch.len(), terms: Vec::new(), recipes: Vec::new() };
        let mut found = self.found();
        if let Some(chromosome) = batch.chrom.number()
            && let Some(&first) = batch.pos[rows.clone()].first()
        {
            let start = self.weights.partition_point(|weight| weight.key() < (chromosome, first));
            let (mut next, mut row) = (start, rows.start);
            for site in batch.pos[rows].chunk_by(|a, b| a == b) {
                let key = (chromosome, site[0]);
                let rows = row..row + site.len();
                row = rows.end;
                let absent = self.weights[next..].iter().take_while(|weight| weight.key() < key).count();
                pass(self.weights, next..next + absent, self.pairs, &mut found.unmatched);
                next += absent;
                let here = self.weights[next..].iter().take_while(|weight| weight.key() == key).count();
                if here > 0 {
                    self.site(batch, rows, &self.weights[next..next + here], &mut plan, counts, &mut found);
                }
                next += here;
            }
            found.weights.push(start..next);
        }
        let Plan { mut terms, recipes, .. } = plan;
        terms.sort_by_key(|term| (term.row, term.column));
        let (made, conflicts) = make(&recipes, &batch.calls, self.people, unit);
        let mut doses: Vec<(u32, &str, u64)> = Vec::new();
        for (recipe, people) in recipes.iter().zip(conflicts) {
            for variant in &recipe.scored {
                let mut site = doses.iter_mut().rev().take_while(|(position, ..)| *position == recipe.position);
                match site.find(|(_, earlier, _)| *earlier == variant.as_str()) {
                    Some((.., doses)) => *doses += people,
                    None => doses.push((recipe.position, variant, people)),
                }
            }
        }
        for (position, variant, doses) in doses {
            found.conflicts.add(doses, || format!("{}:{position} {variant}", batch.chrom));
        }
        (Joined { made, terms }, found)
    }

    /// Adds to what all stretches `found` the weights that lie in none of them. The stretches may be in
    /// any order: a VCF may keep chromosome 10 ahead of 2.
    pub(crate) fn finish(&self, found: &mut Found) {
        let mut held = std::mem::take(&mut found.weights);
        held.sort_unstable_by_key(|weights| (weights.start, weights.end));
        held.push(self.weights.len()..self.weights.len());
        let mut next = 0;
        for weights in held {
            pass(self.weights, next..weights.start, self.pairs, &mut found.unmatched);
            next = weights.end;
        }
    }

    /// Plans what the `weights` at one position count of its `rows`.
    fn site(
        &self,
        batch: &SiteBatch<'_>,
        rows: Range<usize>,
        weights: &[Weight],
        plan: &mut Plan,
        counts: &mut Counts,
        found: &mut Found,
    ) {
        let pairs = self.pairs;
        let per_score = self.blocks.map_or(1, BlockPartition::columns_per_score) as u32;
        let block = self.blocks.map(|blocks| 1 + blocks.assign(weights[0].key()));
        let columns = |score: u32| [Some(0), block].into_iter().flatten().map(move |place| score * per_score + place);

        // Most sites are one row that holds both of its alleles, and want nothing made. It is planned
        // without a [`Site`]; the report of unmatched weights needs one.
        let alleles = batch.alleles.get(rows.start);
        if rows.len() == 1
            && alleles.0 != UNSEEN
            && alleles.1 != UNSEEN
            && found.unmatched.is_none()
            && weights.iter().all(|weight| weight.factor == Factor::Copies)
        {
            let start = plan.terms.len();
            let mut decided: Option<((u32, bool), BothWays, Option<bool>)> = None;
            for weight in weights {
                let (_, both, same_snp) = match decided {
                    Some(earlier @ (told_by, ..)) if told_by == self.told_by(weight) => earlier,
                    _ => {
                        let (effect, other) = &pairs[weight.pair as usize];
                        let both = self.both(weight, |effect, other| match_lone_row(effect, other, alleles));
                        let same_snp = same_snp((effect, other), std::iter::once(alleles));
                        *decided.insert((self.told_by(weight), both, same_snp))
                    }
                };
                let decision = self.decide(weight, &both, true, counts);
                if let Some(same) = same_snp {
                    counts.snps[weight.column as usize].add(same);
                }
                let RowMatch::Scores(allele) = decision else {
                    counts.lost[weight.column as usize].add(decision, weight.value());
                    continue;
                };
                counts.rows[weight.column as usize].add(weight.value());
                let (digits, exponent) = weight.per_copy();
                plan.terms.extend(columns(weight.column).map(|column| Term {
                    row: rows.start as u32,
                    column,
                    digits,
                    exponent,
                    first: matches!(allele, SiteAllele::Reference(_)),
                    counts: false,
                }));
            }
            let terms = &mut plan.terms[start..];
            terms.sort_by_key(|term| term.column);
            for of_column in terms.chunk_by_mut(|a, b| a.column == b.column) {
                of_column[0].counts = true;
                counts.variants[of_column[0].column as usize] += 1;
            }
            return;
        }

        let declared = batch.declared[rows.clone()].iter().all(|&declared| declared);
        // The rows as the site rule reads them, and for each, the batch's row and whether it holds one
        // allele alone: such a row stands for several.
        let mut written: Vec<(usize, &str, &str)> = Vec::with_capacity(rows.len());
        let mut sources = Vec::with_capacity(rows.len());
        for row in rows.clone() {
            let record = batch.record[row] as usize;
            let named = weights.iter().flat_map(|weight| {
                let (effect, other) = &pairs[weight.pair as usize];
                std::iter::once((&**effect, &**other)).chain(self.turned.of(weight.pair, self.strand(weight)))
            });
            let one_allele = add_row(&mut written, record, batch.alleles.get(row), named);
            sources.resize(written.len(), (row, one_allele));
        }
        let site = Site::new(&written, declared);
        let whole = !sources.iter().any(|&(_, one_allele)| one_allele);
        // Whether the genotypes themselves hold an allele. Beside one that stands alone, the site has all that
        // the scores of the run put there.
        let held = |allele: &str| {
            written.iter().zip(&sources).any(|(&(_, first, second), &(row, one_allele))| {
                let (first, second) = if one_allele { batch.alleles.get(row) } else { trimmed(first, second) };
                allele == first || allele == second
            })
        };
        let mut seen = None;
        let mut leave_out = |unmatched: &mut Option<UnmatchedRows>, weight: &Weight, why: Unmatched| {
            if let Some(unmatched) = unmatched
                && weight.of_row()
            {
                let seen = *seen.get_or_insert_with(|| {
                    unmatched.add_seen(alleles_seen(written.iter().map(|&(_, first, second)| (first, second))))
                });
                let (effect, other) = &pairs[weight.pair as usize];
                unmatched.add(weight.column as usize, weight.key(), (effect, other), why, seen);
            }
        };

        // The scores name few allele pairs at a position, however many scores there are.
        let mut decisions: Vec<((u32, bool), BothWays, Option<bool>)> = Vec::new();
        let mut named: Vec<(SiteAllele, &Weight)> = Vec::new();
        for weight in weights {
            let (effect, other) = &pairs[weight.pair as usize];
            let (both, same_snp) = match decisions.iter().find(|(told_by, ..)| *told_by == self.told_by(weight)) {
                Some(&(_, both, same_snp)) => (both, same_snp),
                None => {
                    // What a row without an other allele meets does not depend on another score's rows.
                    let both = self.both(weight, |effect, other| match site.scored(effect, other) {
                        RowMatch::Scores(_) if other == "." && !held(effect) => RowMatch::NoVariant,
                        met => met,
                    });
                    // As the file names them: a row of one allele stands for whatever the scores put beside it.
                    let same_snp = same_snp((effect, other), rows.clone().map(|row| batch.alleles.get(row)));
                    decisions.push((self.told_by(weight), both, same_snp));
                    (both, same_snp)
                }
            };
            let decision = self.decide(weight, &both, whole, counts);
            if let Some(same) = same_snp.filter(|_| weight.of_row()) {
                counts.snps[weight.column as usize].add(same);
            }
            if weight.of_row() {
                counts.lost[weight.column as usize].add(decision, weight.value());
            }
            if let RowMatch::Scores(allele) = decision {
                if weight.of_row() {
                    counts.rows[weight.column as usize].add(weight.value());
                }
                named.push((allele, weight));
            } else if let Some(why) = Unmatched::of(decision) {
                leave_out(&mut found.unmatched, weight, why);
            }
        }
        let mut measured: Vec<Vec<Measure>> = vec![Vec::new(); site.variants().len()];
        // The rows of one allele, once each, as they measure an ALT that nobody with a call there has.
        let mut without: Vec<Measure> = Vec::new();
        for ((&(row, one_allele), &variant), first_is_reference) in
            sources.iter().zip(site.row_variants()).zip(site.first_is_reference())
        {
            let measure = Measure { row, first: !first_is_reference, one_allele };
            measured[variant].push(measure);
            if one_allele && without.last().is_none_or(|last| last.row != row) {
                without.push(measure);
            }
        }
        for (variant, rows) in site.variants().iter().zip(&mut measured) {
            // Beside other ALTs, a gVCF's placeholder is every allele that its record does not name.
            if variant.alternate != UNSEEN && names_no_alternate(variant.alternate) {
                rows.extend(&without);
            }
            rows.sort_by_key(|measure| measure.one_allele);
        }
        let text = |variant: usize| {
            let (reference, alternate) = site.variants()[variant].written;
            format!("{reference}>{alternate}")
        };
        let position = weights[0].position;
        // The made rows of this site: whether each reads the whole site or one variant's rows, the
        // variant whose ALT it counts, or the REF, and whether it gives the unlike copies.
        let mut made: Vec<((bool, Option<usize>, bool), usize)> = Vec::new();
        named.sort_by_key(|(allele, weight)| (allele.variant(), weight.column));
        for of_variant in named.chunk_by(|a, b| a.0.variant() == b.0.variant()) {
            let variant = of_variant[0].0.variant();
            for group in of_variant.chunk_by(|a, b| a.1.column == b.1.column) {
                let score = group[0].1.column;
                for column in columns(score) {
                    counts.variants[column as usize] += 1;
                }
                if found.unmatched.is_some() && group.len() > 1 {
                    let mut by_text: Vec<&Weight> =
                        group.iter().map(|&(_, weight)| weight).filter(|weight| weight.of_row()).collect();
                    by_text.sort_by_key(|weight| &pairs[weight.pair as usize]);
                    for weight in by_text.into_iter().skip(1) {
                        leave_out(&mut found.unmatched, weight, Unmatched::SameVariant);
                    }
                }
                let whole_site = group.iter().any(|&(allele, _)| site.reads_whole_site(allele));
                for (index, &(allele, weight)) in group.iter().enumerate() {
                    let of_reference = matches!(allele, SiteAllele::Reference(_));
                    let unlike = weight.factor == Factor::Unlike;
                    let (row, first) = match measured[variant][..] {
                        [Measure { row, first, .. }] if !whole_site && !unlike => (row, first != of_reference),
                        _ => {
                            let counted = (!(whole_site && of_reference)).then_some(variant);
                            let key = (whole_site, counted, unlike);
                            let row = match made.iter().find(|(earlier, _)| *earlier == key) {
                                Some(&(_, row)) => row,
                                None => {
                                    let (variants, counted) = if whole_site {
                                        (measured.clone(), counted)
                                    } else {
                                        (vec![measured[variant].clone()], Some(0))
                                    };
                                    let row = plan.make(Recipe { variants, counted, unlike, position, scored: Vec::new() });
                                    made.push((key, row));
                                    row
                                }
                            };
                            // Alone, a made row counts the ALT, and its unlike copies are the REF's too.
                            (row, !whole_site && of_reference && !unlike)
                        }
                    };
                    let (digits, exponent) = weight.per_copy();
                    plan.terms.extend(columns(score).map(|column| Term {
                        row: row as u32,
                        column,
                        digits,
                        exponent,
                        first,
                        counts: index == 0,
                    }));
                }
                // A person's missing call is told once a variant: by the REF's row, which misses the
                // same people as the variant's waiting row.
                let told = (whole_site, (!whole_site).then_some(variant), false);
                if let Some((_, row)) = made.iter().find(|(key, _)| *key == told) {
                    plan.recipes[row - plan.rows].scores(text(variant));
                }
            }
        }
    }
}

/// Whether the SNP that a score `row` names is one of the site `written` at its position, all trimmed as
/// for the score. The site holds both of the row's alleles then: the REF and an ALT, or two ALTs. `None`
/// where that says nothing of the genome build: one side has no SNP there, or an allele it does not name,
/// or the site holds the two alleles of the other strand.
pub(crate) fn same_snp<'a>(row: (&str, &str), written: impl Iterator<Item = (&'a str, &'a str)>) -> Option<bool> {
    // One bit for each base, in an order that puts A opposite T and C opposite G.
    let base = |allele: &str| match allele.as_bytes() {
        b"A" => 0b0001u8,
        b"C" => 0b0010,
        b"G" => 0b0100,
        b"T" => 0b1000,
        _ => 0,
    };
    let snp = |(a, b): (&str, &str)| {
        let (a, b) = trimmed(a, b);
        (base(a) != 0 && base(b) != 0 && a != b).then(|| base(a) | base(b))
    };
    let row = snp(row)?;
    let across = row.reverse_bits() >> 4;
    let (mut site, mut open) = (0, false);
    for alleles in written {
        match snp(alleles) {
            Some(bases) => site |= bases,
            None => open |= alleles.0 == UNSEEN || alleles.1 == UNSEEN,
        }
    }
    if site & row == row {
        Some(true)
    } else if site == 0 || open || site & across == across {
        None
    } else {
        Some(false)
    }
}

/// Records the weights in `range`, at positions where the genotypes have no variant, in `unmatched`.
fn pass(weights: &[Weight], range: Range<usize>, pairs: &[(Box<str>, Box<str>)], unmatched: &mut Option<UnmatchedRows>) {
    let Some(unmatched) = unmatched else {
        return;
    };
    for weight in &weights[range] {
        let (effect, other) = &pairs[weight.pair as usize];
        unmatched.add(weight.column as usize, weight.key(), (effect, other), Unmatched::NoVariant, 0);
    }
}

/// What a batch's weights count, before the made rows have calls.
struct Plan {
    /// The batch's own rows.
    rows: usize,
    terms: Vec<Term>,
    recipes: Vec<Recipe>,
}

impl Plan {
    /// The row that `recipe` makes.
    fn make(&mut self, recipe: Recipe) -> usize {
        self.recipes.push(recipe);
        self.rows + self.recipes.len() - 1
    }
}

/// A row of the batch that measures a variant.
#[derive(Clone, Copy)]
struct Measure {
    row: usize,
    /// Whether its first allele is the variant's ALT.
    first: bool,
    /// Whether it holds one allele alone.
    one_allele: bool,
}

/// A row to make: the copies of one allele, for the people whose `variants` are all called.
struct Recipe {
    /// The rows of each variant, those that hold one allele alone last.
    variants: Vec<Vec<Measure>>,
    /// The variant whose ALT the row counts, or `None` for the REF.
    counted: Option<usize>,
    /// Whether the row gives `min(d, 2 - d)` of those `d` copies.
    unlike: bool,
    position: u32,
    /// The variants that a missing call here takes from a score, as text, for the warning.
    scored: Vec<String>,
}

impl Recipe {
    fn scores(&mut self, variant: String) {
        if !self.scored.contains(&variant) {
            self.scored.push(variant);
        }
    }

    /// The codes of the 32 people whose codes `word` gives for a row, and the people whose rows
    /// disagree or whose copies pass two, as the low bits of their codes. Each quantity is one bit a
    /// person, at the low bit of the person's code.
    fn codes(&self, word: impl Fn(usize) -> u64) -> (u64, u64) {
        const LOW: u64 = 0x5555_5555_5555_5555;
        let (mut uncalled, mut disagree, mut beyond) = (0u64, 0u64, 0u64);
        // The people with one copy so far, and with two.
        let (mut one, mut two) = (0u64, 0u64);
        let mut counted = (0u64, 0u64);
        for (variant, rows) in self.variants.iter().enumerate() {
            let (mut low, mut high, mut called) = (0u64, 0u64, 0u64);
            for &Measure { row, first, one_allele } in rows {
                let code = word(row);
                let (row_low, row_high) = (code & LOW, code >> 1 & LOW);
                let row_called = (!row_low | row_high) & LOW;
                // Two copies less these: codes 0 and 3 change places.
                let (row_low, row_high) = if first { (!row_high & LOW, !row_low & LOW) } else { (row_low, row_high) };
                if !one_allele {
                    disagree |= called & row_called & (low ^ row_low | high ^ row_high);
                }
                let new = row_called & !called;
                (low, high, called) = (low | new & row_low, high | new & row_high, called | row_called);
            }
            uncalled |= !called & LOW;
            let (has_one, has_two) = (high & !low, high & low);
            beyond |= one & has_two | two & high;
            let none = LOW & !(one | two);
            (one, two) = (one & !high | none & has_one, two | one & has_one | none & has_two);
            if self.counted == Some(variant) {
                counted = (low, high);
            }
        }
        let (low, high) = if self.counted.is_some() { counted } else { (LOW & !(one | two), LOW & !two) };
        let (low, high) = if self.unlike { (0, high & !low) } else { (low, high) };
        let conflict = disagree | beyond & !uncalled;
        let missing = uncalled | conflict;
        (low & !missing | missing | (high & !missing) << 1, conflict)
    }

    /// The dosage of a person whose dosage of a row `digits` gives, where `two` is two copies, and
    /// whether the person's rows disagree or the copies pass two by more than their rounding.
    fn dosage(&self, digits: impl Fn(usize) -> i32, two: i32, unit: Unit) -> (i32, bool) {
        let copies = |rows: &[Measure]| {
            let mut agreed = None;
            for &Measure { row, first, one_allele } in rows {
                if one_allele && agreed.is_some() {
                    break;
                }
                let digits = digits(row);
                if digits != i32::MIN {
                    let digits = if first { two - digits } else { digits };
                    if agreed.is_some_and(|agreed| agreed != digits) {
                        return Err(());
                    }
                    agreed = Some(digits);
                }
            }
            Ok(agreed)
        };
        let (mut total, mut counted, mut uncalled) = (0, None, false);
        for (variant, rows) in self.variants.iter().enumerate() {
            match copies(rows) {
                Err(()) => return (i32::MIN, true),
                Ok(None) => uncalled = true,
                Ok(Some(digits)) => {
                    total += i64::from(digits);
                    if self.counted == Some(variant) {
                        counted = Some(digits);
                    }
                }
            }
        }
        if uncalled {
            return (i32::MIN, false);
        }
        if total > i64::from(two) {
            let written = self.variants.iter().filter_map(|rows| copies(rows).ok()?).map(|digits| written(digits, unit));
            if beyond_rounding(written, 2) {
                return (i32::MIN, true);
            }
        }
        let copies = counted.unwrap_or((i64::from(two) - total).max(0) as i32);
        (if self.unlike { copies.min(two - copies) } else { copies }, false)
    }
}

/// The calls of the rows that `recipes` make of a batch's `calls` for `people`, and for each how many
/// people miss it because their rows disagree or their copies pass two.
fn make(recipes: &[Recipe], calls: &Calls<'_>, people: usize, unit: Unit) -> (Calls<'static>, Vec<u64>) {
    match calls {
        Calls::Hard { bytes, stride } => {
            let mut made = vec![0u8; recipes.len() * stride];
            let conflicts = made
                .par_chunks_mut((*stride).max(1))
                .zip(recipes)
                .map(|(row, recipe)| {
                    let mut conflicts = 0;
                    for (index, out) in row.chunks_mut(8).enumerate() {
                        let width = out.len();
                        let word = |row: usize| {
                            let start = row * stride + 8 * index;
                            let mut word = [0; 8];
                            word[..width].copy_from_slice(&bytes[start..start + width]);
                            u64::from_le_bytes(word)
                        };
                        let (codes, conflict) = recipe.codes(word);
                        // The codes past the last person are 0.
                        let held = match people - 32 * index {
                            held @ 1..32 => (1 << (2 * held)) - 1,
                            _ => u64::MAX,
                        };
                        out.copy_from_slice(&(codes & held).to_le_bytes()[..width]);
                        conflicts += u64::from((conflict & held).count_ones());
                    }
                    conflicts
                })
                .collect();
            (Calls::Hard { bytes: made.into(), stride: *stride }, conflicts)
        }
        Calls::Dosed { digits } => {
            let two = match unit {
                Unit::Decimal(places) => 2 * 10i32.pow(places.into()),
                Unit::Binary(places) => 2i32 << places,
            };
            let mut made = vec![0i32; recipes.len() * people];
            let conflicts = made
                .par_chunks_mut(people.max(1))
                .zip(recipes)
                .map(|(row, recipe)| {
                    let mut conflicts = 0;
                    for (person, out) in row.iter_mut().enumerate() {
                        let (dosage, conflict) = recipe.dosage(|row| digits[row * people + person], two, unit);
                        *out = dosage;
                        conflicts += u64::from(conflict);
                    }
                    conflicts
                })
                .collect();
            (Calls::Dosed { digits: made.into() }, conflicts)
        }
    }
}

/// A dosage as it was written: of a `.pgen`, the shortest decimal that is stored as `digits`.
fn written(digits: i32, unit: Unit) -> Dose {
    match unit {
        Unit::Decimal(places) => Dose { digits: digits.into(), places },
        Unit::Binary(binary) => {
            let digits = i64::from(digits);
            let nearest = |value: i64, from: i64, to: i64| (2 * value * to + from) / (2 * from);
            (0..=5u8)
                .find_map(|places| {
                    let (one, power) = (1i64 << binary, 10i64.pow(places.into()));
                    let decimal = nearest(digits, one, power);
                    (nearest(decimal, power, one) == digits).then_some(Dose { digits: decimal, places })
                })
                .expect("five places tell 16,384ths apart")
        }
    }
}

/// The doses that are missing because the rows they need disagree, and the first variants with some.
#[derive(Debug, Default)]
pub(crate) struct Conflicts {
    doses: u64,
    variants: u64,
    examples: Vec<String>,
}

impl Conflicts {
    const EXAMPLES: usize = 5;

    fn add(&mut self, doses: u64, variant: impl Fn() -> String) {
        if doses == 0 {
            return;
        }
        self.doses += doses;
        self.variants += 1;
        if self.examples.len() < Self::EXAMPLES {
            self.examples.push(format!("{} ({doses})", variant()));
        }
    }

    fn merge(&mut self, later: Self) {
        self.doses += later.doses;
        self.variants += later.variants;
        self.examples.extend(later.examples);
        self.examples.truncate(Self::EXAMPLES);
    }

    pub(crate) fn report(&self) {
        if self.doses > 0 {
            eprintln!(
                "> Warning: {} dose(s) at {} variant(s) are missing because the rows measuring them disagree, or the ALTs' copies at their position add up to more than two. Examples: {}",
                self.doses,
                self.variants,
                self.examples.join(", ")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::Alleles;
    use crate::score::exact::{nearest_f64, read_decimal};
    use std::borrow::Cow;

    const NANO: Unit = Unit::Decimal(9);

    /// A row of a batch: its record, its alleles and each person's copies of the second.
    type Row<'a> = (u32, &'a str, &'a str, Vec<Option<i32>>);

    /// A batch at positions on chromosome 1, with hard calls, or with dosages where a copy is `one`.
    fn batch_of(sites: &[(u32, Vec<Row<'_>>)], declared: bool, one: Option<i32>) -> SiteBatch<'static> {
        let (mut pos, mut record, mut alleles) = (Vec::new(), Vec::new(), Alleles::default());
        let (mut bytes, mut digits, mut stride) = (Vec::new(), Vec::new(), 0);
        for (position, rows) in sites {
            for (number, first, second, copies) in rows {
                pos.push(*position);
                record.push(*number);
                alleles.push(first, second);
                stride = copies.len().div_ceil(4);
                let code = |copies: &Option<i32>| copies.map_or(1, |copies| [0, 2, 3][copies as usize]);
                match one {
                    None => bytes.extend(
                        copies.chunks(4).map(|four| four.iter().rev().fold(0u8, |byte, copies| byte << 2 | code(copies))),
                    ),
                    Some(one) => digits.extend(copies.iter().map(|copies| copies.map_or(i32::MIN, |copies| copies * one))),
                }
            }
        }
        let calls = match one {
            None => Calls::Hard { bytes: Cow::Owned(bytes), stride },
            Some(_) => Calls::Dosed { digits: digits.into() },
        };
        SiteBatch { chrom: Chrom::parse("1"), declared: vec![declared; pos.len()], pos, alleles, record, calls }
    }

    /// `(position, effect allele, other allele, column, value)` as weights and their pairs.
    fn weights_of(rows: &[(u32, &str, &str, u32, f64)]) -> (Vec<Weight>, Vec<(Box<str>, Box<str>)>) {
        let weights = (0..).zip(rows).map(|(pair, &(position, _, _, column, value))| {
            let (digits, exponent) = read_decimal(&value.to_string()).expect("a weight");
            Weight { factor: Factor::Copies, chromosome: 1, exponent, position, pair, column, digits }
        });
        (weights.collect(), rows.iter().map(|&(_, effect, other, ..)| (effect.into(), other.into())).collect())
    }

    /// Joins a batch's rows at once.
    fn whole(join: &Join<'_>, batch: &SiteBatch<'_>, unit: Unit) -> (Joined, Counts, Found) {
        let mut counts = join.counts();
        let (joined, found) = join.rows(batch, 0..batch.len(), unit, &mut counts);
        (joined, counts, found)
    }

    /// The lines of the report of the weights that `found` leaves out.
    fn left_out(found: Found, scores: &[&str]) -> Vec<String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("unmatched.tsv");
        let names: Vec<String> = scores.iter().map(|name| name.to_string()).collect();
        found.unmatched.expect("the report").write(&path, &names).expect("write");
        std::fs::read_to_string(&path).expect("read").lines().skip(1).map(str::to_string).collect()
    }

    /// Each person's sum and missing count for each column.
    fn scored(batch: &SiteBatch<'_>, joined: &Joined, unit: Unit, people: usize, columns: usize) -> Vec<Vec<(f64, u32)>> {
        let one = match unit {
            Unit::Decimal(places) => 10f64.powi(places.into()),
            Unit::Binary(places) => 2f64.powi(places.into()),
        };
        let dose = |row: usize, person: usize| {
            let (calls, row) = if row < batch.len() { (&batch.calls, row) } else { (&joined.made, row - batch.len()) };
            match calls {
                Calls::Hard { bytes, stride } => {
                    [Some(0.0), None, Some(1.0), Some(2.0)][usize::from(bytes[row * stride + person / 4] >> (2 * (person % 4)) & 3)]
                }
                Calls::Dosed { digits } => {
                    let digits = digits[row * people + person];
                    (digits != i32::MIN).then(|| f64::from(digits) / one)
                }
            }
        };
        (0..people)
            .map(|person| {
                let mut row = vec![(0.0, 0); columns];
                for term in &joined.terms {
                    let (sum, missing) = &mut row[term.column as usize];
                    match dose(term.row as usize, person) {
                        Some(dose) => *sum += nearest_f64(term.digits, term.exponent) * if term.first { 2.0 - dose } else { dose },
                        None => *missing += u32::from(term.counts),
                    }
                }
                row
            })
            .collect()
    }

    /// Every layout of the same genotypes gives each score the copies of its effect allele: one
    /// record, split records in any order, repeated rows of which some lack calls, and .bim rows with
    /// their alleles in any order, as hard calls and as dosages. So do weights of the unlike copies.
    #[test]
    fn every_layout_of_a_site_gives_the_true_doses() {
        const PEOPLE: usize = 37;
        const BASES: [&str; 4] = ["C", "T", "G", "A"];
        let mut state = 0x2406u64;
        let mut below = |limit: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % limit
        };
        for _ in 0..400 {
            let alts = 1 + below(3);
            let genotypes: Vec<[usize; 2]> = (0..PEOPLE).map(|_| [below(alts + 1), below(alts + 1)]).collect();
            let copies = |allele: usize| genotypes.iter().map(move |pair| pair.iter().filter(|&&held| held == allele).count() as i32);
            let rows: Vec<(u32, &str, &str, u32, f64)> = (0..1 + below(6))
                .map(|_| {
                    let (alt, column, value) = (BASES[1 + below(alts)], below(3) as u32, below(9) as f64 - 4.0);
                    if below(2) == 0 { (7, alt, "C", column, value) } else { (7, "C", alt, column, value) }
                })
                .collect();
            let (mut weights, pairs) = weights_of(&rows);
            for weight in &mut weights {
                weight.factor = if below(3) == 0 { Factor::Unlike } else { Factor::Copies };
            }
            let expected: Vec<Vec<(f64, u32)>> = (0..PEOPLE)
                .map(|person| {
                    let mut sums = vec![(0.0, 0); 3];
                    for (&(_, effect, _, column, value), weight) in rows.iter().zip(&weights) {
                        let allele = BASES.iter().position(|&base| base == effect).expect("a base");
                        let copies = copies(allele).nth(person).expect("a person");
                        let dose = f64::from(copies);
                        sums[column as usize].0 += value * if weight.of_row() { dose } else { dose.min(2.0 - dose) / 2.0 };
                    }
                    sums
                })
                .collect();

            let row = |record: usize, alt: usize| (record as u32, "C", BASES[alt], copies(alt).map(Some).collect::<Vec<_>>());
            let joined: Vec<Row> = (1..=alts).map(|alt| row(0, alt)).collect();
            let split: Vec<Row> = (1..=alts).rev().map(|alt| row(alt, alt)).collect();
            // Each person is called by at least one of a variant's rows.
            let mut repeated = Vec::new();
            for alt in 1..=alts {
                let (mut one, mut other) = (row(alt, alt), row(alt + 9, alt));
                for person in 0..PEOPLE {
                    match below(4) {
                        0 => one.3[person] = None,
                        1 => other.3[person] = None,
                        _ => {}
                    }
                }
                repeated.extend([one, other]);
            }
            let mut turned = repeated.clone();
            for (_, first, second, copies) in &mut turned {
                if below(2) == 0 {
                    std::mem::swap(first, second);
                    copies.iter_mut().flatten().for_each(|copies| *copies = 2 - *copies);
                }
            }
            for (layout, declared) in [(joined, true), (split, true), (repeated, true), (turned, false)] {
                for (one, unit) in [(None, Unit::Decimal(0)), (Some(1_000_000_000), NANO), (Some(1 << 14), Unit::Binary(14))] {
                    let batch = batch_of(&[(7, layout.clone())], declared, one);
                    let join = Join::new(&weights, &pairs, 3, PEOPLE, None, false);
                    let (joined, _, found) = whole(&join, &batch, unit);
                    assert_eq!(scored(&batch, &joined, unit, PEOPLE, 3), expected, "{rows:?} {layout:?} {unit:?}");
                    assert_eq!(found.conflicts.doses, 0);
                    assert!(joined.terms.is_sorted_by_key(|term| (term.row, term.column)));
                }
            }
        }
    }

    /// A row alone at its position is planned as any other site is, which the report of unmatched weights
    /// makes it.
    #[test]
    fn asking_for_the_report_changes_no_term() {
        let named = [("C", "T"), ("T", "C"), ("T", "."), ("C", "."), ("C", "A/T"), ("CA", "CT"), ("CA", "C"), ("A", "G"), (".", "C")];
        let rows: Vec<_> = (0..).zip(named).map(|(index, (effect, other))| (7, effect, other, (8 - index) / 2, 1.5)).collect();
        let (weights, pairs) = weights_of(&rows);
        let blocks = BlockPartition::chromosomes();
        let alleles = ["C", "T", "CA", "CT", "CAA", UNSEEN, "<NON_REF>"];
        let mut scoring = 0;
        for (first, second) in alleles.iter().flat_map(|&first| alleles.map(|second| (first, second))) {
            for (declared, blocks) in [(true, None), (false, None), (true, Some(&blocks))] {
                let batch = batch_of(&[(7, vec![(0, first, second, vec![Some(1), None])])], declared, None);
                let planned = [false, true].map(|unmatched| {
                    let join = Join::new(&weights, &pairs, 5, 2, blocks, unmatched);
                    let (joined, counts, found) = whole(&join, &batch, Unit::Decimal(0));
                    scoring += usize::from(!joined.terms.is_empty());
                    format!("{joined:?} {counts:?} {:?}", found.conflicts)
                });
                assert_eq!(planned[0], planned[1], "{first} {second}");
            }
        }
        assert!(scoring > 100, "{scoring}");
    }

    /// Where nobody carries a second allele, a row that leaves it unnamed scores as one that names it,
    /// for every allele the scores put there; a call of C says nothing about an insertion after it.
    #[test]
    fn a_row_of_one_allele_scores_every_allele_beside_it() {
        let rows = [(7, "T", "C", 0, 1.0), (7, "C", "T", 0, 10.0), (7, "C", "G", 1, 1.0), (7, "C", ".", 2, 1.0), (7, "A", "T", 3, 1.0), (7, "CA", "C", 3, 1.0)];
        let (weights, pairs) = weights_of(&rows);
        let calls = |copies: i32| vec![Some(copies), None];
        let layouts = [
            (vec![(0, "C", UNSEEN, calls(0))], true),
            (vec![(0, UNSEEN, "C", calls(2))], false),
            (vec![(0, "C", UNSEEN, calls(0))], false),
            (vec![(0, "C", "T", calls(0)), (1, "C", "G", calls(0))], true),
        ];
        for (layout, declared) in layouts {
            for (one, unit) in [(None, Unit::Decimal(0)), (Some(1_000_000_000), NANO)] {
                let batch = batch_of(&[(7, layout.clone())], declared, one);
                let join = Join::new(&weights, &pairs, 4, 2, None, false);
                let (joined, counts, _) = whole(&join, &batch, unit);
                assert_eq!(counts.variants, [1, 1, 1, 0], "{layout:?}");
                assert_eq!(
                    scored(&batch, &joined, unit, 2, 4),
                    [[(20.0, 0), (2.0, 0), (2.0, 0), (0.0, 0)], [(0.0, 1), (0.0, 1), (0.0, 1), (0.0, 0)]],
                    "{layout:?} {unit:?}"
                );
            }
        }
    }

    /// An array's probe for an ALT that nobody carries, beside the ones that see a person's.
    #[test]
    fn a_row_of_one_allele_fills_in_where_no_other_has_a_call() {
        let (weights, pairs) = weights_of(&[(7, "T", "C", 0, 1.0), (7, "C", "G", 1, 1.0)]);
        // The people: one copy of T; T not called; G not called; no call.
        let lone = vec![Some(0), Some(0), Some(0), None];
        let of_t = vec![Some(1), None, Some(1), None];
        let of_g = vec![Some(0), Some(1), None, None];
        let twos = lone.iter().map(|copies| copies.map(|copies| 2 - copies)).collect();
        for (first, declared) in [((0, "C", UNSEEN, lone), true), ((0, UNSEEN, "C", twos), false)] {
            let site = vec![first, (1, "C", "T", of_t.clone()), (2, "C", "G", of_g.clone())];
            for (one, unit) in [(None, Unit::Decimal(0)), (Some(1_000_000_000), NANO)] {
                let batch = batch_of(&[(7, site.clone())], declared, one);
                let join = Join::new(&weights, &pairs, 2, 4, None, false);
                let (joined, _, found) = whole(&join, &batch, unit);
                assert_eq!(
                    scored(&batch, &joined, unit, 4, 2),
                    [[(1.0, 0), (1.0, 0)], [(0.0, 0), (1.0, 0)], [(1.0, 0), (1.0, 0)], [(0.0, 1), (0.0, 1)]],
                    "{unit:?}"
                );
                assert_eq!(found.conflicts.doses, 0);
            }
        }
    }

    /// Two scores at a site of two split ALTs, one naming the REF: its weights wait for every ALT, and
    /// the other's reads its own rows alone.
    #[test]
    fn a_missing_or_doubtful_call_is_missing_where_it_is_needed() {
        let (weights, pairs) = weights_of(&[(7, "T", "C", 0, 1.0), (7, "C", "T", 0, 10.0), (7, "T", "C", 1, 1.0)]);
        // T twice, then G. The people: called; one T row missing; no T call; the T rows disagree; G
        // missing; three copies in all; two copies of T with G missing.
        let site = vec![
            (0, "C", "T", vec![Some(1), None, None, Some(0), Some(1), Some(2), Some(2)]),
            (1, "C", "T", vec![Some(1), Some(1), None, Some(1), None, Some(2), Some(2)]),
            (2, "C", "G", vec![Some(1), Some(0), Some(0), Some(0), None, Some(1), None]),
        ];
        for (one, unit) in [(None, Unit::Decimal(0)), (Some(1_000_000_000), NANO)] {
            let batch = batch_of(&[(7, site.clone())], true, one);
            let join = Join::new(&weights, &pairs, 2, 7, None, false);
            let (joined, counts, found) = whole(&join, &batch, unit);
            assert_eq!(counts.variants, [1, 1]);
            let (missing, called) = ((0.0, 1), |sum: f64| (sum, 0));
            assert_eq!(
                scored(&batch, &joined, unit, 7, 2),
                [
                    [called(1.0), called(1.0)],
                    [called(11.0), called(1.0)],
                    [missing, missing],
                    [missing, missing],
                    [missing, called(1.0)],
                    [missing, called(2.0)],
                    [missing, called(2.0)],
                ]
            );
            // The disagreeing rows take a dose from both scores, and the third copy from the first.
            assert_eq!((found.conflicts.doses, found.conflicts.variants), (3, 1));
            assert_eq!(found.conflicts.examples, ["1:7 C>T (3)"]);
        }
    }

    #[test]
    fn rounded_dosages_may_pass_two_copies_and_leave_no_ref() {
        let (weights, pairs) = weights_of(&[(7, "C", "T", 0, 1.0)]);
        for unit in [NANO, Unit::Binary(14)] {
            let stored = |hundredths: i32| match unit {
                Unit::Decimal(_) => hundredths * 10_000_000,
                Unit::Binary(_) => (hundredths * 16_384 + 50) / 100,
            };
            let row = |record, alt, doses: [i32; 3]| (record, "C", alt, doses.map(|dose| Some(stored(dose))).to_vec());
            // 1.51 and 0.50 are 2.00 rounded; 1.52 and 0.50 are not.
            let batch = batch_of(&[(7, vec![row(0, "T", [151, 152, 100]), row(1, "G", [50, 50, 100])])], true, Some(1));
            let join = Join::new(&weights, &pairs, 1, 3, None, false);
            let (joined, _, found) = whole(&join, &batch, unit);
            assert_eq!(scored(&batch, &joined, unit, 3, 1), [[(0.0, 0)], [(0.0, 1)], [(0.0, 0)]], "{unit:?}");
            assert_eq!(found.conflicts.doses, 1);
        }
    }

    /// Weights before, between and after the batches' sites, and ones no allele there carries, are the
    /// unmatched rows; the others count one variant a score.
    #[test]
    fn every_weight_is_matched_or_reported() {
        let (weights, pairs) = weights_of(&[
            (5, "T", "C", 0, 1.0),
            (7, "A", "C", 0, 1.0),
            (7, "C", "T", 0, 1.0),
            (7, "T", "C", 0, 1.0),
            (8, "T", "C", 0, 1.0),
            (9, "T", "C", 0, 1.0),
        ]);
        let row = || vec![(0, "C", "T", vec![Some(1)])];
        let batch = batch_of(&[(6, row()), (7, row()), (8, row())], true, None);
        for parts in [vec![0..3], vec![0..1, 1..3], vec![0..2, 2..3], vec![0..1, 1..2, 2..2, 2..3]] {
            let join = Join::new(&weights, &pairs, 1, 1, None, true);
            let mut counts = join.counts();
            let stretches: Vec<(Joined, Found)> = parts
                .iter()
                .rev()
                .map(|rows| join.rows(&batch, rows.clone(), Unit::Decimal(0), &mut counts))
                .collect();
            let (mut terms, mut found) = (Vec::new(), join.found());
            for (joined, here) in stretches.into_iter().rev() {
                terms.extend(joined.terms.iter().map(|term| (term.row, term.first, term.counts)));
                found.merge(here);
            }
            assert_eq!(terms, [(1, true, true), (1, false, false), (2, false, true)], "{parts:?}");
            join.finish(&mut found);
            assert_eq!((&counts.variants[..], counts.rows[0]), (&[2][..], Rows { count: 3, weight: 3.0 }), "{parts:?}");
            assert_eq!(
                left_out(found, &["S"]),
                [
                    "S\t1:5\tT\tC\tno_variant_at_position\t.",
                    "S\t1:7\tA\tC\tno_allele_pair\tC/T",
                    "S\t1:7\tT\tC\tsame_variant\tC/T",
                    "S\t1:9\tT\tC\tno_variant_at_position\t.",
                ],
                "{parts:?}"
            );
        }
    }

    #[test]
    fn a_shared_snp_has_the_same_alleles_or_others_or_leaves_it_open() {
        let row = ("A", "C");
        for (written, same) in [
            (&[("C", "A")][..], Some(true)),
            (&[("A", "G")], Some(false)),
            (&[("A", "G"), ("A", "C")], Some(true)),
            // A SNP that a record with a longer REF writes out.
            (&[("CTG", "ATG"), ("CTG", "C")], Some(true)),
            // Two ALTs of one site.
            (&[("G", "A"), ("G", "C")], Some(true)),
            // The other strand, an allele the file does not name, and other kinds of variants.
            (&[("T", "G")], None),
            (&[("C", "T"), ("C", "G")], None),
            (&[("A", UNSEEN)], None),
            (&[("A", UNSEEN), ("A", "G")], None),
            (&[("A", "AC")], None),
            (&[("A", "<*>"), ("A", "T")], Some(false)),
            (&[], None),
        ] {
            assert_eq!(same_snp(row, written.iter().copied()), same, "{written:?}");
        }
        assert_eq!(same_snp(("A", "."), [("A", "G")].into_iter()), None);
        assert_eq!(same_snp(("AT", "A"), [("A", "G")].into_iter()), None);
        assert_eq!(same_snp(("A", "T"), [("C", "G")].into_iter()), Some(false));
    }

    /// With blocks, a weight counts in its score's own column and in that of the block it lies in.
    #[test]
    fn a_block_s_column_holds_the_part_of_the_score_inside_it() {
        let blocks = BlockPartition::from_bed_text("1\t0\t150\n1\t150\t300\n").expect("blocks");
        let (weights, pairs) =
            weights_of(&[(100, "T", "C", 0, 1.0), (200, "T", "C", 1, 10.0), (200, "T", "C", 0, 3.0), (400, "C", "T", 0, 5.0)]);
        let row = |copies| vec![(0, "C", "T", vec![copies])];
        let batch = batch_of(&[(100, row(Some(1))), (200, row(Some(2))), (400, row(None))], true, None);
        let join = Join::new(&weights, &pairs, 2, 1, Some(&blocks), false);
        let (joined, counts, _) = whole(&join, &batch, Unit::Decimal(0));
        // Of each score: all of it, what lies in no block, and the two blocks.
        assert_eq!(counts.variants, [3, 1, 1, 1, 1, 0, 0, 1]);
        assert_eq!(
            scored(&batch, &joined, Unit::Decimal(0), 1, 8),
            [[(7.0, 1), (0.0, 1), (1.0, 0), (6.0, 0), (20.0, 0), (0.0, 0), (0.0, 0), (20.0, 0)]]
        );
    }

    /// A file may keep chromosome 10 ahead of 2: the weights between them are not unmatched for that.
    #[test]
    fn chromosomes_in_any_order_leave_the_same_weights_out() {
        let (mut weights, pairs) = weights_of(&[7, 7, 8, 7].map(|position| (position, "T", "C", 0, 1.0)));
        for (weight, chromosome) in weights.iter_mut().zip([2, 10, 10, 11]) {
            weight.chromosome = chromosome;
        }
        for order in [["2", "10"], ["10", "2"]] {
            let join = Join::new(&weights, &pairs, 1, 1, None, true);
            let (mut counts, mut found) = (join.counts(), join.found());
            assert_eq!(join.positions().on(&Chrom::parse("10")), [7, 8]);
            for label in order {
                let mut batch = batch_of(&[(7, vec![(0, "C", "T", vec![Some(1)])])], true, None);
                batch.chrom = Chrom::parse(label);
                let (joined, here) = join.rows(&batch, 0..batch.len(), Unit::Decimal(0), &mut counts);
                assert_eq!(joined.terms.len(), 1);
                found.merge(here);
            }
            join.finish(&mut found);
            assert_eq!(counts.variants, [2], "{order:?}");
            assert_eq!(
                left_out(found, &["S"]),
                ["S\t10:8\tT\tC\tno_variant_at_position\t.", "S\t11:7\tT\tC\tno_variant_at_position\t."],
                "{order:?}"
            );
        }
    }

    /// A row whose alleles may be several there is left out alone: one of an insertion whose REF a
    /// `.bim` leaves open, and one that needs an ALT which its record lists twice.
    #[test]
    fn a_row_that_may_mean_several_alleles_is_left_out_alone() {
        let (weights, pairs) = weights_of(&[(7, "CA", "C", 0, 1.0), (7, "G", "C", 0, 1.0), (7, "T", "C", 0, 1.0), (7, "C", "G", 1, 1.0)]);
        let row = |record, alt, copies| (record, "C", alt, vec![Some(copies)]);
        let insertions = (vec![row(0, "CA", 0), row(1, "CAA", 1), row(2, "G", 1)], false);
        let twice = (vec![row(0, "T", 0), row(0, "T", 1), row(0, "G", 1)], true);
        for ((layout, declared), several) in [(insertions, ["CA\tC", "C\tG"]), (twice, ["T\tC", "C\tG"])] {
            let batch = batch_of(&[(7, layout)], declared, None);
            let join = Join::new(&weights, &pairs, 2, 1, None, true);
            let (joined, _, mut found) = whole(&join, &batch, Unit::Decimal(0));
            assert_eq!(scored(&batch, &joined, Unit::Decimal(0), 1, 2), [[(1.0, 0), (0.0, 0)]], "{several:?}");
            join.finish(&mut found);
            let mut lines = left_out(found, &["R", "S"]);
            lines.retain(|line| line.contains("\tseveral_alleles\t"));
            assert_eq!(lines.len(), 2, "{lines:?}");
            assert!(lines.iter().zip(several).all(|(line, alleles)| line.contains(alleles)), "{lines:?}");
        }
    }

    #[test]
    fn a_stored_16384th_reads_as_the_decimal_it_came_from() {
        for (digits, dose) in [(24_740, (151, 2)), (8_192, (5, 1)), (24_904, (152, 2)), (32_768, (2, 0)), (0, (0, 0))] {
            let read = written(digits, Unit::Binary(14));
            assert_eq!((read.digits, read.places), dose, "{digits}");
        }
        assert!((0..=2 << 14).all(|digits| written(digits, Unit::Binary(14)).places <= 5));
    }

    /// A row that is scored never speaks for another genome build, however the site writes its alleles.
    #[test]
    fn a_scored_row_is_no_evidence_of_another_build() {
        let alleles = ["A", "C", "G", "T", "CA", "GA", "CAA", UNSEEN];
        let pairs: Vec<(&str, &str)> =
            alleles.iter().flat_map(|&a| alleles.map(|b| (a, b))).filter(|(a, b)| a != b).collect();
        let mut scored = 0;
        for &(effect, other) in &pairs {
            for &one in &pairs {
                for &two in &pairs {
                    for declared in [false, true] {
                        let site = Site::new(&[(0, one.0, one.1), (1, two.0, two.1)], declared);
                        if let RowMatch::Scores(_) = site.match_row(effect, other) {
                            scored += 1;
                            let same = same_snp((effect, other), [one, two].into_iter());
                            assert_ne!(same, Some(false), "{effect} {other} at {one:?} {two:?}");
                        }
                    }
                }
            }
        }
        assert!(scored > 1_000, "{scored}");
    }
}
