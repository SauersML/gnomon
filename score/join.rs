//! Weights meet calls: for each site of a batch, which row a weight counts, and which allele of it.
//!
//! Most weights count a row of the batch as it is. Three doses are no single row's, and a row of the
//! batch's kind is made for each: the copies of a variant that several rows measure, the copies of
//! the REF at a site with several variants, and the copies of a variant whose score names that REF
//! too, which wait for the whole site (`score/site.rs`). All three are one rule. A made row holds the
//! copies of one allele for the people whose variants there are all called, by rows that agree, with
//! at most two copies in all. Anybody else has a missing call in it.

use crate::calls::{Calls, SiteBatch, Unit};
use crate::score::native_vcf::dosage::{Dose, reference_dosage};
use crate::score::prepare::EffectOnlyMatches;
use crate::score::site::{RowMatch, Site, SiteAllele, UNSEEN, names_no_single_other_allele, unseen_alleles};
use crate::score::unmatched::{Unmatched, UnmatchedRows, alleles_seen};
use crate::score::weights::Weight;
use rayon::prelude::*;
use std::ops::Range;

/// A weight on one allele of a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Term {
    /// A row of the batch, or, from the batch's length on, one of [`Joined::made`].
    pub(crate) row: u32,
    pub(crate) column: u32,
    pub(crate) weight: f64,
    /// Whether the weight counts the row's first allele: two copies less those of the second.
    pub(crate) first: bool,
    /// Whether a missing call lacks the score a variant: true for one term of each variant and score.
    pub(crate) counts: bool,
}

/// What a batch adds to the scores.
#[derive(Debug)]
pub(crate) struct Joined {
    /// The rows made after the batch's own, of the same kind.
    pub(crate) made: Calls<'static>,
    /// By row.
    pub(crate) terms: Vec<Term>,
}

/// The weights of a run on their way through the batches, both in genome order.
pub(crate) struct Join<'w> {
    weights: &'w [Weight],
    /// The (effect, other) alleles that the weights name.
    pairs: &'w [(Box<str>, Box<str>)],
    people: usize,
    /// How many weights the batches so far have passed.
    passed: usize,
    /// For each score, the variants it is matched to.
    pub(crate) matched: Vec<u32>,
    pub(crate) effect_only: EffectOnlyMatches,
    pub(crate) conflicts: Conflicts,
    pub(crate) unmatched: Option<UnmatchedRows>,
}

impl<'w> Join<'w> {
    /// `weights` ascend by position. Their unmatched rows are kept in `unmatched`, if it is given.
    pub(crate) fn new(
        weights: &'w [Weight],
        pairs: &'w [(Box<str>, Box<str>)],
        scores: usize,
        people: usize,
        unmatched: Option<UnmatchedRows>,
    ) -> Self {
        Self {
            weights,
            pairs,
            people,
            passed: 0,
            matched: vec![0; scores],
            effect_only: EffectOnlyMatches::default(),
            conflicts: Conflicts::default(),
            unmatched,
        }
    }

    /// Matches the weights at the positions of `batch`, whose dosages count `unit`.
    pub(crate) fn batch(&mut self, batch: &SiteBatch<'_>, unit: Unit) -> Result<Joined, String> {
        let mut plan = Plan { rows: batch.len(), terms: Vec::new(), recipes: Vec::new() };
        if let Some(chromosome) = batch.chrom.number() {
            let mut start = 0;
            for site in batch.pos.chunk_by(|a, b| a == b) {
                let rows = start..start + site.len();
                start = rows.end;
                let weights = self.weights_at((chromosome, site[0]));
                if !weights.is_empty() {
                    self.site(batch, rows, weights, &mut plan)?;
                }
            }
        }
        let Plan { mut terms, recipes, .. } = plan;
        terms.sort_by_key(|term| term.row);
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
            self.conflicts.add(doses, || format!("{}:{position} {variant}", batch.chrom));
        }
        Ok(Joined { made, terms })
    }

    /// Passes the weights that lie after every batch.
    pub(crate) fn finish(&mut self) {
        self.pass(self.weights.len() - self.passed);
    }

    /// The weights at `key`, once those before it are passed.
    fn weights_at(&mut self, key: (u8, u32)) -> &'w [Weight] {
        let weights = self.weights;
        let rest = &weights[self.passed..];
        self.pass(rest.iter().take_while(|weight| weight.key < key).count());
        let rest = &weights[self.passed..];
        let here = &rest[..rest.iter().take_while(|weight| weight.key == key).count()];
        self.passed += here.len();
        here
    }

    /// Passes the next `count` weights: the genotypes have no variant at their positions.
    fn pass(&mut self, count: usize) {
        let absent = &self.weights[self.passed..self.passed + count];
        self.passed += count;
        if let Some(unmatched) = &mut self.unmatched {
            for weight in absent {
                let (effect, other) = &self.pairs[weight.pair as usize];
                unmatched.add(weight.column as usize, weight.key, (effect, other), Unmatched::NoVariant, 0);
            }
        }
    }

    /// Plans what the `weights` at one position count of its `rows`.
    fn site(
        &mut self,
        batch: &SiteBatch<'_>,
        rows: Range<usize>,
        weights: &[Weight],
        plan: &mut Plan,
    ) -> Result<(), String> {
        let pairs = self.pairs;
        let declared = batch.declared[rows.clone()].iter().all(|&declared| declared);
        // The rows as the site rule reads them, and the batch's row behind each: one that holds one
        // allele alone stands for several.
        let mut written: Vec<(usize, &str, &str)> = Vec::with_capacity(rows.len());
        let mut sources = Vec::with_capacity(rows.len());
        for row in rows {
            let record = batch.record[row] as usize;
            let named = weights.iter().map(|weight| {
                let (effect, other) = &pairs[weight.pair as usize];
                (&**effect, &**other)
            });
            match batch.alleles.get(row) {
                (UNSEEN, known) if known != UNSEEN => {
                    written.extend(unseen_alleles(known, named).map(|allele| (record, allele, known)));
                }
                (known, UNSEEN) if known != UNSEEN => {
                    written.extend(unseen_alleles(known, named).map(|allele| (record, known, allele)));
                }
                (first, second) => written.push((record, first, second)),
            }
            sources.resize(written.len(), row);
        }
        let site = Site::new(&written, declared);
        let mut seen = None;
        let mut leave_out = |unmatched: &mut Option<UnmatchedRows>, weight: &Weight, why: Unmatched| {
            if let Some(unmatched) = unmatched {
                let seen = *seen.get_or_insert_with(|| {
                    unmatched.add_seen(alleles_seen(written.iter().map(|&(_, first, second)| (first, second))))
                });
                let (effect, other) = &pairs[weight.pair as usize];
                unmatched.add(weight.column as usize, weight.key, (effect, other), why, seen);
            }
        };

        // The scores name few allele pairs at a position, however many scores there are.
        let mut decisions: Vec<(u32, RowMatch)> = Vec::new();
        let mut named: Vec<(SiteAllele, &Weight)> = Vec::new();
        for weight in weights {
            let (effect, other) = &pairs[weight.pair as usize];
            let decision = match decisions.iter().find(|(pair, _)| *pair == weight.pair) {
                Some(&(_, decision)) => decision,
                None => {
                    let decision = site.match_row(effect, other);
                    decisions.push((weight.pair, decision));
                    decision
                }
            };
            if names_no_single_other_allele(other) {
                self.effect_only.record(decision, weight.key);
            }
            match (decision, Unmatched::of(decision, other)) {
                (RowMatch::Scores(allele), _) => named.push((allele, weight)),
                (_, Some(why)) => leave_out(&mut self.unmatched, weight, why),
                (_, None) => {
                    return Err(refusal(&site, decision, declared, (&batch.chrom.to_string(), weight.key.1), (effect, other)));
                }
            }
        }
        if let Some(twice) = site.listed_twice()
            && let Some((_, weight)) = named
                .iter()
                .find(|(allele, _)| allele.variant() == twice || matches!(allele, SiteAllele::Reference(_)))
        {
            let (reference, alternate) = site.variants()[twice].written;
            return Err(format!(
                "A record at {}:{} lists the ALT {alternate} of REF {reference} twice, so the copies of {alternate} that a score row there needs are unknown. List each ALT of a record once.",
                batch.chrom, weight.key.1
            ));
        }

        // The rows of each variant, and whether a row's first allele is the variant's ALT.
        let mut measured: Vec<Vec<(usize, bool)>> = vec![Vec::new(); site.variants().len()];
        for ((row, &variant), first_is_reference) in sources.into_iter().zip(site.row_variants()).zip(site.first_is_reference()) {
            measured[variant].push((row, !first_is_reference));
        }
        let text = |variant: usize| {
            let (reference, alternate) = site.variants()[variant].written;
            format!("{reference}>{alternate}")
        };
        let position = weights[0].key.1;
        // The made rows of this site: the REF's, and each variant's alone or waiting for the site.
        let mut reference_row = None;
        named.sort_by_key(|(allele, weight)| (allele.variant(), weight.column));
        for of_variant in named.chunk_by(|a, b| a.0.variant() == b.0.variant()) {
            let variant = of_variant[0].0.variant();
            let (mut alone, mut waiting) = (None, None);
            for group in of_variant.chunk_by(|a, b| a.1.column == b.1.column) {
                let column = group[0].1.column;
                self.matched[column as usize] += 1;
                if self.unmatched.is_some() && group.len() > 1 {
                    let mut by_text: Vec<&Weight> = group.iter().map(|&(_, weight)| weight).collect();
                    by_text.sort_by_key(|weight| &pairs[weight.pair as usize]);
                    for weight in &by_text[1..] {
                        leave_out(&mut self.unmatched, weight, Unmatched::SameVariant);
                    }
                }
                let whole_site = group.iter().any(|&(allele, _)| site.reads_whole_site(allele));
                for (index, &(allele, weight)) in group.iter().enumerate() {
                    let of_reference = matches!(allele, SiteAllele::Reference(_));
                    let (row, first) = match measured[variant][..] {
                        _ if whole_site && of_reference => {
                            let row = *reference_row
                                .get_or_insert_with(|| plan.make(Recipe::new(measured.clone(), None, position)));
                            (row, false)
                        }
                        _ if whole_site => {
                            let row = *waiting
                                .get_or_insert_with(|| plan.make(Recipe::new(measured.clone(), Some(variant), position)));
                            (row, false)
                        }
                        [(row, first_is_alternate)] => (row, first_is_alternate != of_reference),
                        _ => {
                            let rows = vec![measured[variant].clone()];
                            let row = *alone.get_or_insert_with(|| plan.make(Recipe::new(rows, Some(0), position)));
                            (row, of_reference)
                        }
                    };
                    plan.terms.push(Term { row: row as u32, column, weight: weight.value, first, counts: index == 0 });
                }
                // A person's missing call is counted once a variant: by the REF's row, which misses
                // the same people as the variant's waiting row.
                let counted = if whole_site { reference_row } else { alone };
                if let Some(row) = counted {
                    plan.recipes[row - plan.rows].scores(text(variant));
                }
            }
        }
        Ok(())
    }
}

/// The error for a row naming `effect` and `other` that the site refuses.
fn refusal(
    site: &Site<'_>,
    decision: RowMatch,
    declared: bool,
    (chromosome, position): (&str, u32),
    (effect, other): (&str, &str),
) -> String {
    let RowMatch::Several(first, second) = decision else {
        let rows = if declared { "records" } else { ".bim rows" };
        let unread = site.unread_error(chromosome, position, effect, other, rows);
        return if declared {
            unread
        } else {
            format!(
                "{unread} Score genotypes that declare their REF instead, a .pgen fileset or a VCF or BCF file, or remove the variant the row does not mean."
            )
        };
    };
    let several = |rows| site.several_error(chromosome, position, effect, other, (first, second), rows);
    if !declared {
        return format!(
            "{}: remove the other's .bim row from the genotypes, or the row from the score file.",
            several(".bim row")
        );
    }
    // Unsplit, a filter on REF and ALT drops a whole multiallelic record with every ALT it carries,
    // so the example splits first.
    let second = site.variants()[second];
    let (reference, alternate) = (second.reference, second.alternate);
    format!(
        "{}, for example splitting multiallelic records and dropping the one with REF {reference} and ALT {alternate}: bcftools norm -m -any INPUT | bcftools view -e 'CHROM==\"{chromosome}\" && POS=={position} && REF==\"{reference}\" && ALT==\"{alternate}\"'.",
        several("record")
    )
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

/// A row to make: the copies of one allele, for the people whose `variants` are all called.
struct Recipe {
    /// For each variant, the batch's rows that measure it, and whether a row's first allele is its ALT.
    variants: Vec<Vec<(usize, bool)>>,
    /// The variant whose ALT the row counts, or `None` for the REF.
    counted: Option<usize>,
    position: u32,
    /// The variants that a missing call here takes from a score, as text, for the warning.
    scored: Vec<String>,
}

impl Recipe {
    fn new(variants: Vec<Vec<(usize, bool)>>, counted: Option<usize>, position: u32) -> Self {
        Self { variants, counted, position, scored: Vec::new() }
    }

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
            for &(row, first) in rows {
                let code = word(row);
                let (row_low, row_high) = (code & LOW, code >> 1 & LOW);
                let row_called = (!row_low | row_high) & LOW;
                // Two copies less these: codes 0 and 3 change places.
                let (row_low, row_high) = if first { (!row_high & LOW, !row_low & LOW) } else { (row_low, row_high) };
                disagree |= called & row_called & (low ^ row_low | high ^ row_high);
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
        let conflict = disagree | beyond & !uncalled;
        let missing = uncalled | conflict;
        (low & !missing | missing | (high & !missing) << 1, conflict)
    }

    /// The dosage of a person whose dosage of a row `digits` gives, where `two` is two copies, and
    /// whether the person's rows disagree or the copies pass two by more than their rounding.
    fn dosage(&self, digits: impl Fn(usize) -> i32, two: i32, unit: Unit) -> (i32, bool) {
        let copies = |rows: &[(usize, bool)]| {
            let mut agreed = None;
            for &(row, first) in rows {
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
            let written: Vec<Dose> =
                self.variants.iter().filter_map(|rows| copies(rows).ok()?).map(|digits| written(digits, unit)).collect();
            if reference_dosage(&written, Dose::copies(2)).is_none() {
                return (i32::MIN, true);
            }
        }
        (counted.unwrap_or((i64::from(two) - total).max(0) as i32), false)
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
            (Calls::Dosed { digits: made }, conflicts)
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
    use crate::calls::{Alleles, Chrom};
    use std::borrow::Cow;

    const NANO: Unit = Unit::Decimal(9);

    /// A row of a batch: its record, its alleles and each person's copies of the second.
    type Written<'a> = (u32, &'a str, &'a str, Vec<Option<i32>>);

    /// A batch at positions on chromosome 1, with hard calls, or with dosages where a copy is `one`.
    fn batch_of(sites: &[(u32, Vec<Written<'_>>)], declared: bool, one: Option<i32>) -> SiteBatch<'static> {
        let (mut pos, mut record, mut alleles) = (Vec::new(), Vec::new(), Alleles::default());
        let (mut bytes, mut digits, mut stride) = (Vec::new(), Vec::new(), 0);
        for (position, rows) in sites {
            for (number, first, second, copies) in rows {
                pos.push(*position);
                record.push(*number);
                alleles.push(first, second);
                stride = copies.len().div_ceil(4);
                for four in copies.chunks(4) {
                    let code = |copies: &Option<i32>| copies.map_or(1, |copies| [0, 2, 3][copies as usize]);
                    bytes.push(four.iter().rev().fold(0u8, |byte, copies| byte << 2 | code(copies)));
                }
                digits.extend(copies.iter().map(|copies| copies.map_or(i32::MIN, |copies| copies * one.unwrap_or(1))));
            }
        }
        let calls = match one {
            None => Calls::Hard { bytes: Cow::Owned(bytes), stride },
            Some(_) => Calls::Dosed { digits },
        };
        SiteBatch { chrom: Chrom::parse("1"), declared: vec![declared; pos.len()], pos, alleles, record, calls }
    }

    /// `(position, effect allele, other allele, column, value)` as weights and their pairs.
    fn weights_of(rows: &[(u32, &str, &str, u32, f64)]) -> (Vec<Weight>, Vec<(Box<str>, Box<str>)>) {
        let weights = (0..).zip(rows).map(|(pair, &(position, _, _, column, value))| Weight { key: (1, position), pair, column, value });
        (weights.collect(), rows.iter().map(|&(_, effect, other, ..)| (effect.into(), other.into())).collect())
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
                        Some(dose) => *sum += term.weight * if term.first { 2.0 - dose } else { dose },
                        None => *missing += u32::from(term.counts),
                    }
                }
                row
            })
            .collect()
    }

    /// Every layout of the same genotypes gives each score the copies of its effect allele: one
    /// record, split records in any order, repeated rows of which some lack calls, and .bim rows with
    /// their alleles in any order, as hard calls and as dosages.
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
            let (weights, pairs) = weights_of(&rows);
            let expected: Vec<Vec<(f64, u32)>> = (0..PEOPLE)
                .map(|person| {
                    let mut sums = vec![(0.0, 0); 3];
                    for &(_, effect, _, column, value) in &rows {
                        let allele = BASES.iter().position(|&base| base == effect).expect("a base");
                        sums[column as usize].0 += value * f64::from(copies(allele).nth(person).expect("a person"));
                    }
                    sums
                })
                .collect();

            let row = |record: usize, alt: usize| (record as u32, "C", BASES[alt], copies(alt).map(Some).collect::<Vec<_>>());
            let joined: Vec<Written> = (1..=alts).map(|alt| row(0, alt)).collect();
            let split: Vec<Written> = (1..=alts).rev().map(|alt| row(alt, alt)).collect();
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
                    let mut join = Join::new(&weights, &pairs, 3, PEOPLE, None);
                    let joined = join.batch(&batch, unit).expect("a join");
                    assert_eq!(scored(&batch, &joined, unit, PEOPLE, 3), expected, "{rows:?} {layout:?} {unit:?}");
                    assert_eq!(join.conflicts.doses, 0);
                    assert!(joined.terms.is_sorted_by_key(|term| term.row));
                }
            }
        }
    }

    /// Where nobody carries a second allele, a row that leaves it unnamed scores as one that names it,
    /// for every allele the scores put there; a call of C says nothing about an insertion after it.
    #[test]
    fn a_row_of_one_allele_scores_every_allele_beside_it() {
        let rows = [(7, "T", "C", 0, 1.0), (7, "C", "T", 0, 10.0), (7, "C", "G", 1, 1.0), (7, "C", ".", 2, 1.0), (7, "A", "G", 3, 1.0), (7, "CA", "C", 3, 1.0)];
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
                let mut join = Join::new(&weights, &pairs, 4, 2, None);
                let joined = join.batch(&batch, unit).expect("a join");
                assert_eq!(join.matched, [1, 1, 1, 0], "{layout:?}");
                assert_eq!(
                    scored(&batch, &joined, unit, 2, 4),
                    [[(20.0, 0), (2.0, 0), (2.0, 0), (0.0, 0)], [(0.0, 1), (0.0, 1), (0.0, 1), (0.0, 0)]],
                    "{layout:?} {unit:?}"
                );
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
            let mut join = Join::new(&weights, &pairs, 2, 7, None);
            let joined = join.batch(&batch, unit).expect("a join");
            assert_eq!(join.matched, [1, 1]);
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
            assert_eq!((join.conflicts.doses, join.conflicts.variants), (3, 1));
            assert_eq!(join.conflicts.examples, ["1:7 C>T (3)"]);
            join.conflicts.report();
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
            let mut join = Join::new(&weights, &pairs, 1, 3, None);
            let joined = join.batch(&batch, unit).expect("a join");
            assert_eq!(scored(&batch, &joined, unit, 3, 1), [[(0.0, 0)], [(0.0, 1)], [(0.0, 0)]], "{unit:?}");
            assert_eq!(join.conflicts.doses, 1);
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
        let mut join = Join::new(&weights, &pairs, 1, 1, Some(UnmatchedRows::new()));
        let row = || vec![(0, "C", "T", vec![Some(1)])];
        let first = join.batch(&batch_of(&[(6, row()), (7, row())], true, None), Unit::Decimal(0)).expect("a join");
        assert_eq!(first.terms.iter().map(|term| (term.row, term.first, term.counts)).collect::<Vec<_>>(), [(1, true, true), (1, false, false)]);
        let second = join.batch(&batch_of(&[(8, row())], true, None), Unit::Decimal(0)).expect("a join");
        assert_eq!(second.terms.len(), 1);
        join.finish();
        assert_eq!(join.matched, [2]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("unmatched.tsv");
        join.unmatched.expect("the report").write(&path, &["S".to_string()]).expect("write");
        let text = std::fs::read_to_string(&path).expect("read");
        assert_eq!(
            text.lines().skip(1).collect::<Vec<_>>(),
            [
                "S\t1:5\tT\tC\tno_variant_at_position\t.",
                "S\t1:7\tA\tC\tno_allele_pair\tC/T",
                "S\t1:7\tT\tC\tsame_variant\tC/T",
                "S\t1:9\tT\tC\tno_variant_at_position\t.",
            ]
        );
    }

    #[test]
    fn a_stored_16384th_reads_as_the_decimal_it_came_from() {
        for (digits, dose) in [(24_740, (151, 2)), (8_192, (5, 1)), (24_904, (152, 2)), (32_768, (2, 0)), (0, (0, 0))] {
            let read = written(digits, Unit::Binary(14));
            assert_eq!((read.digits, read.places), dose, "{digits}");
        }
        assert!((0..=2 << 14).all(|digits| written(digits, Unit::Binary(14)).places <= 5));
    }
}
