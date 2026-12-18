//! Finds a model's variants in a dataset, and which allele the dataset counts.
//!
//! A dataset record is offered as chromosome, position and two alleles, where its
//! calls count copies of the second. It names a model variant when both hold the
//! same two alleles, in either order, on either strand. What one record cannot
//! show, the whole dataset does:
//!
//! - *Strand.* `A/G` read on the other strand is `T/C`, which says so by itself.
//!   `A/T` reads `T/A`, which looks like the same strand with the alleles
//!   exchanged. Such a palindromic variant is used only when the other variants
//!   agree on a strand.
//! - *Allele order.* `T/TA` is an insertion and `TA/T` a deletion, two different
//!   variants. A VCF lists the reference allele first, plink2's `.bim` last.
//! - *Genome build.* Positions of another build hit model positions by chance,
//!   with alleles that do not fit.

use super::projection_model::ProjectionModel;
use crate::adapt_plink2::GenomeBuild;
use crate::assembly::{Known, Reach, find_build};
use crate::calls::Chrom;
use std::ops::Range;

/// Share of the telling variants, in percent, that must agree on a strand or on an
/// allele order before the others are read by it.
const CONVENTION_PERCENT: usize = 99;

/// Records at model positions needed before their alleles can speak against the
/// dataset, and the share of them, in percent, that must fit.
const BUILD_RECORDS: usize = 100;
const BUILD_PERCENT: usize = 75;

/// How a record's alleles relate to a model variant's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fit {
    /// The record lists the model's two alleles in the other order.
    pub swapped: bool,
    /// The record reads the other strand.
    pub flipped: bool,
    pub kind: Kind,
    /// The same record also names another variant at this position in the other
    /// order: an insertion and a deletion.
    pub ambiguous: bool,
    /// The record names one of the two alleles, which everyone in it carries.
    pub alone: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Snp,
    /// A SNP that reads the same on both strands, up to the allele order.
    Palindrome,
    /// Alleles of which one starts with the other.
    Indel,
    Other,
    /// A SNP inside a gVCF's block, whose record says that these people have the
    /// reference there, and not which allele that is.
    Covered,
}

/// A dataset row that may be a model variant.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub row: usize,
    pub source: usize,
    pub fit: Fit,
}

/// What the records seen so far show about the dataset.
#[derive(Clone, Debug, Default)]
pub(crate) struct Evidence {
    /// SNPs that are not palindromic, by strand.
    same_strand: usize,
    other_strand: usize,
    /// Unambiguous matches, by allele order.
    same_order: usize,
    other_order: usize,
    /// Those of them that are no indels, by allele order. An indel in the other order
    /// may be another variant, which says nothing about the order.
    orders: [usize; 2],
    /// SNP records at a model SNP whose alleles do not fit it.
    misfits: usize,
    /// Model SNPs inside a gVCF's blocks.
    pub covered: usize,
    /// The last position on each chromosome.
    reach: Reach,
}

impl Evidence {
    fn count(&mut self, fit: Fit) {
        if fit.kind == Kind::Snp {
            let strand = if fit.flipped {
                &mut self.other_strand
            } else {
                &mut self.same_strand
            };
            *strand += 1;
        }
        // Where a `.bim` puts a `0` depends on which allele these people carry.
        if !fit.ambiguous && !fit.alone && fit.kind != Kind::Palindrome {
            let order = if fit.swapped {
                &mut self.other_order
            } else {
                &mut self.same_order
            };
            *order += 1;
            if fit.kind != Kind::Indel {
                self.orders[usize::from(fit.swapped)] += 1;
            }
        }
    }

    pub fn telling_snps(&self) -> usize {
        self.same_strand + self.other_strand
    }

    pub fn conventions(&self) -> Conventions {
        let agree = |share: usize, rest: usize| {
            share > 0 && share * 100 >= (share + rest) * CONVENTION_PERCENT
        };
        Conventions {
            strand: if self.telling_snps() == 0 || agree(self.same_strand, self.other_strand) {
                Strand::Same
            } else if agree(self.other_strand, self.same_strand) {
                Strand::Other
            } else {
                Strand::Mixed
            },
            swapped: if agree(self.same_order, self.other_order) {
                Some(false)
            } else if agree(self.other_order, self.same_order) {
                Some(true)
            } else {
                None
            },
            always_swapped: match (self.orders[0], self.orders[1]) {
                (1.., 0) => Some(false),
                (0, 1..) => Some(true),
                _ => None,
            },
        }
    }

    /// Refuses a dataset on another genome build than the model, by the one `stated` for it, by its
    /// `header`, by its positions, or by its alleles at the model's.
    pub fn check_build(
        &self,
        model: Option<&str>,
        stated: Option<GenomeBuild>,
        header: Option<GenomeBuild>,
    ) -> Result<(), String> {
        if let Some(model) = model.and_then(build_named) {
            let known = find_build(stated.map(|build| (build, "--build")), header, &self.reach);
            if let Some((data, source)) = known.build().filter(|(data, _)| *data != model) {
                return Err(format!(
                    "the genotypes are on {data} ({source}) and the model is on {model}. Convert the genotypes to {model} first; projecting them as they are would place every person wrongly"
                ));
            }
            if let Known::Neither(why) | Known::AtOdds(why) = known {
                return Err(format!(
                    "the model is on {model}, and the build of the genotypes is not clear: {why}. {}",
                    self.reach.way_out(&model.to_string())
                ));
            }
        }
        let fitting = self.telling_snps();
        let seen = fitting + self.misfits;
        if seen >= BUILD_RECORDS && fitting * 100 < seen * BUILD_PERCENT {
            return Err(format!(
                "only {fitting} of the {seen} SNPs at positions of model SNPs have the model's alleles, as happens when the genotypes are on another genome build than the model ({})",
                model.unwrap_or("build not recorded")
            ));
        }
        Ok(())
    }
}

/// The build that has any of these usual names.
fn build_named(name: &str) -> Option<GenomeBuild> {
    let name = name.to_ascii_lowercase();
    if name.contains("38") {
        Some(GenomeBuild::Grch38)
    } else if name.contains("37") || name.contains("hg19") {
        Some(GenomeBuild::Grch37)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Strand {
    Same,
    Other,
    Mixed,
}

/// How the dataset as a whole writes alleles, next to the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Conventions {
    pub strand: Strand,
    /// Whether it lists them in the other order. `None` when it follows no order.
    pub swapped: Option<bool>,
    /// The same without an exception. Calls of a reference allele that the dataset does
    /// not name are read by this: a variant that the model lists the other way round
    /// would count for its other allele, and nothing would show it.
    pub always_swapped: Option<bool>,
}

impl Conventions {
    /// Whether the record counts the model's first allele rather than its second,
    /// or `None` when it is not this variant or does not show that it is.
    pub fn read(self, fit: Fit) -> Option<bool> {
        match (fit.kind, self.swapped) {
            (Kind::Palindrome, _) => match self.strand {
                Strand::Same => Some(fit.swapped),
                Strand::Other => Some(!fit.swapped),
                Strand::Mixed => None,
            },
            (Kind::Indel, Some(swapped)) => (fit.swapped == swapped).then_some(swapped),
            (Kind::Indel, None) if fit.ambiguous => None,
            (Kind::Covered, _) => self.always_swapped,
            _ => Some(fit.swapped),
        }
    }
}

fn complement(base: u8) -> Option<u8> {
    match base.to_ascii_uppercase() {
        b'A' => Some(b'T'),
        b'C' => Some(b'G'),
        b'G' => Some(b'C'),
        b'T' => Some(b'A'),
        _ => None,
    }
}

fn is_snp(first: &[u8], second: &[u8]) -> bool {
    matches!((first, second), (&[a], &[b]) if complement(a).is_some() && complement(b).is_some())
}

/// Compares a record's alleles with a model variant's.
fn compare(record: (&[u8], &[u8]), model: (&[u8], &[u8])) -> Option<Fit> {
    let same = |a: &[u8], b: &[u8]| a.eq_ignore_ascii_case(b);
    let other = |a: &[u8], b: &[u8]| matches!((a, b), (&[a], &[b]) if complement(a) == Some(b.to_ascii_uppercase()));
    let (swapped, flipped) = if same(record.0, model.0) && same(record.1, model.1) {
        (false, false)
    } else if same(record.0, model.1) && same(record.1, model.0) {
        (true, false)
    } else if other(record.0, model.0) && other(record.1, model.1) {
        (false, true)
    } else if other(record.0, model.1) && other(record.1, model.0) {
        (true, true)
    } else {
        return None;
    };
    let starts =
        |long: &[u8], short: &[u8]| long.len() > short.len() && same(&long[..short.len()], short);
    let kind = if is_snp(model.0, model.1) {
        if other(model.0, model.1) {
            Kind::Palindrome
        } else {
            Kind::Snp
        }
    } else if starts(model.0, model.1) || starts(model.1, model.0) {
        Kind::Indel
    } else {
        Kind::Other
    };
    Some(Fit {
        swapped,
        flipped,
        kind,
        ambiguous: false,
        alone: false,
    })
}

/// The base that a record leaves unnamed, when the one it names is a SNP's.
/// `known` may read either strand; so does the answer.
fn unnamed(known: &[u8], model: (&[u8], &[u8])) -> Option<u8> {
    let (&[known], (&[a], &[b])) = (known, model) else {
        return None;
    };
    let (a, b) = (a.to_ascii_uppercase(), b.to_ascii_uppercase());
    let known = known.to_ascii_uppercase();
    let (flipped_a, flipped_b) = (complement(a)?, complement(b)?);
    [
        (a, b),
        (b, a),
        (flipped_a, flipped_b),
        (flipped_b, flipped_a),
    ]
    .into_iter()
    .find_map(|(one, other)| (one == known).then_some(other))
}

/// How a record relates to a model variant. An allele that it does not name is `None`: a
/// `.bim` row of a site where nobody differs reads `0`, and a VCF record reads `.`. Everyone
/// carries the one it names there, which reads the same for every SNP at the position.
fn relate(record: [Option<&[u8]>; 2], model: (&[u8], &[u8])) -> Option<Fit> {
    let alone = |fit: Fit| Fit { alone: true, ..fit };
    match record {
        [Some(first), Some(second)] => compare((first, second), model),
        [Some(first), None] => compare((first, &[unnamed(first, model)?]), model).map(alone),
        [None, Some(second)] => compare((&[unnamed(second, model)?], second), model).map(alone),
        [None, None] => None,
    }
}

/// Walks a dataset's rows alongside the model.
pub(crate) struct Matcher<'m> {
    model: &'m ProjectionModel,
    /// The chromosome of the last row offered, and the model's rows there that do not lie
    /// before it.
    chrom: Option<Chrom>,
    ahead: Range<usize>,
    pub evidence: Evidence,
    /// The records that may be model variants.
    pub candidates: Vec<Candidate>,
    /// Whether the dataset has a record at the position of each model row, matching or not.
    pub visited: Vec<bool>,
}

impl<'m> Matcher<'m> {
    pub fn new(model: &'m ProjectionModel) -> Self {
        Self {
            model,
            chrom: None,
            ahead: 0..0,
            evidence: Evidence::default(),
            candidates: Vec::new(),
            visited: vec![false; model.n_variants()],
        }
    }

    /// Offers the next row of the dataset, its alleles as a [`SiteBatch`] names them. Rows
    /// come one chromosome after another, positions ascending. Says whether it may be a
    /// variant of the model, and then keeps it as a candidate that is known by `source`.
    ///
    /// [`SiteBatch`]: crate::calls::SiteBatch
    pub fn offer(
        &mut self,
        chrom: &Chrom,
        position: u32,
        (first, second): (&str, &str),
        source: usize,
    ) -> bool {
        let rows = self.rows_at(chrom, position);
        let before = self.candidates.len();
        if (first, second) == ("N", ".") {
            self.cover(rows, source);
        } else {
            self.visited[rows.clone()].fill(true);
            fn named(allele: &str) -> Option<&[u8]> {
                (allele != ".").then_some(allele.as_bytes())
            }
            self.compare(rows, [named(first), named(second)], source);
        }
        self.candidates.len() > before
    }

    /// The model rows at one position.
    fn rows_at(&mut self, chrom: &Chrom, position: u32) -> Range<usize> {
        if self.chrom.as_ref() != Some(chrom) {
            self.ahead = self.model.chromosome_rows(&chrom.to_string());
            self.chrom = Some(chrom.clone());
        }
        let positions = self.model.positions();
        while self.ahead.start < self.ahead.end && positions[self.ahead.start] < position {
            self.ahead.start += 1;
        }
        let here = positions[self.ahead.clone()].iter().take_while(|&&at| at == position);
        self.ahead.start..self.ahead.start + here.count()
    }

    /// Takes the calls of a gVCF's block, whose record does not say which base the reference
    /// has here, for every SNP at a position inside it. Indels stay absent, as at the block's
    /// own position.
    fn cover(&mut self, rows: Range<usize>, source: usize) {
        for row in rows {
            let (first, second) = self.model.alleles(row);
            if is_snp(first, second) {
                self.visited[row] = true;
                self.evidence.covered += 1;
                let fit = Fit {
                    swapped: false,
                    flipped: false,
                    kind: Kind::Covered,
                    ambiguous: false,
                    alone: true,
                };
                self.candidates.push(Candidate { row, source, fit });
            }
        }
    }

    fn compare(&mut self, rows: Range<usize>, record: [Option<&[u8]>; 2], source: usize) {
        let model = self.model;
        let before = self.candidates.len();
        self.candidates.extend(rows.clone().filter_map(|row| {
            let fit = relate(record, model.alleles(row))?;
            Some(Candidate { row, source, fit })
        }));
        let fits = &mut self.candidates[before..];
        let several = fits.len() > 1;
        for Candidate { fit, .. } in fits.iter_mut() {
            fit.ambiguous = several && !fit.alone;
            self.evidence.count(*fit);
        }
        let single = match record {
            [Some(first), Some(second)] => is_snp(first, second),
            [Some(known), None] | [None, Some(known)] => known.len() == 1,
            [None, None] => false,
        };
        // A SNP of the dataset at a SNP of the model, with other alleles.
        if fits.is_empty() && single {
            let snp = rows.into_iter().any(|row| {
                let (first, second) = model.alleles(row);
                is_snp(first, second)
            });
            self.evidence.misfits += usize::from(snp);
        }
    }

    /// Takes in how far the dataset reaches on each chromosome, wherever its rows lie.
    pub fn reached(&mut self, highest: &[(Chrom, u32)]) {
        for (chrom, last) in highest {
            if let Some(number) = chrom.number() {
                self.evidence.reach.add(number, u64::from(*last));
            }
        }
    }
}

/// A model variant and the dataset row that holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Match {
    pub row: usize,
    pub source: usize,
    /// The dataset's row counts the model's first allele.
    pub swapped: bool,
}

/// Picks one record for each model variant, in model order. Of several records that
/// name one variant, one that names both its alleles wins over one that names the one
/// everyone carries: an array may have a probe for C>G, which nobody has, beside one
/// for C>T. Then the one in the dataset's own allele order wins, as the other may be
/// another indel, then one in which somebody has a call, which `uncalled` denies of the
/// others, then the first.
/// Rows that repeat a variant take its records in turn, as they came in the fit.
pub(crate) fn resolve(
    mut candidates: Vec<Candidate>,
    conventions: Conventions,
    model: &ProjectionModel,
    uncalled: impl Fn(usize) -> bool,
) -> Vec<Match> {
    let odd = |fit: Fit| {
        !fit.alone
            && conventions
                .swapped
                .is_some_and(|swapped| fit.swapped != swapped)
    };
    candidates.sort_unstable_by_key(|&Candidate { row, source, fit }| {
        (row, fit.alone, odd(fit), uncalled(source), source)
    });
    candidates
        .chunk_by(|a, b| a.row == b.row)
        .filter_map(|claims| {
            let row = claims[0].row;
            claims
                .iter()
                .filter_map(|&Candidate { source, fit, .. }| {
                    let swapped = conventions.read(fit)?;
                    Some(Match { row, source, swapped })
                })
                .nth(model.repeats_before(row))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::projection_model::testing::{key, model_of, snps};
    use super::*;
    use crate::map::variant_filter::VariantKey;

    /// `model` against the rows of a `.bim`, which a source gives in genome order. Each is
    /// known by its place in the file.
    fn offered<'m>(model: &'m ProjectionModel, bim: &[VariantKey]) -> Matcher<'m> {
        let mut rows: Vec<_> = (0..)
            .zip(bim)
            .map(|(at, row)| (Chrom::parse(&row.chromosome), row.position as u32, at, row))
            .collect();
        rows.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
        let mut matcher = Matcher::new(model);
        for (chrom, position, at, row) in rows {
            let (first, second) = row.alleles.as_ref().expect("alleles");
            fn named(allele: &str) -> &str {
                if allele == "0" { "." } else { allele }
            }
            matcher.offer(&chrom, position, (named(first), named(second)), at);
            matcher.reached(&[(chrom, position)]);
        }
        matcher
    }

    /// The model variants found, as (model row, dataset row, swapped).
    fn found(model: &[VariantKey], dataset: &[VariantKey]) -> Vec<(usize, usize, bool)> {
        let model = model_of(model.to_vec(), 1);
        let Matcher { evidence, candidates, .. } = offered(&model, dataset);
        resolve(candidates, evidence.conventions(), &model, |_| false)
            .into_iter()
            .map(|found| (found.row, found.source, found.swapped))
            .collect()
    }

    fn with(mut keys: Vec<VariantKey>, more: &[VariantKey]) -> Vec<VariantKey> {
        keys.extend_from_slice(more);
        keys
    }

    /// `snps`, as another file writes them.
    fn rewritten(count: usize, first: &str, second: &str) -> Vec<VariantKey> {
        snps(count)
            .iter()
            .map(|snp| key("1", snp.position, first, second))
            .collect()
    }

    #[test]
    fn snps_match_in_either_order_and_on_either_strand() {
        for (first, second, swapped) in [
            ("A", "G", false),
            ("G", "A", true),
            ("T", "C", false),
            ("C", "T", true),
            ("a", "g", false),
        ] {
            let matches = found(&snps(100), &rewritten(100, first, second));
            assert_eq!(matches.len(), 100, "{first}/{second}");
            assert!(
                matches.iter().all(|found| found.2 == swapped),
                "{first}/{second}"
            );
        }
        assert!(found(&snps(100), &rewritten(100, "A", "C")).is_empty());
    }

    /// A/T reads T/A on the other strand, so what an A/T row counts depends on the
    /// strand that the other SNPs show, and on nothing when they show both.
    #[test]
    fn palindromes_follow_the_strand_of_the_dataset() {
        let palindrome = [key("1", 9_000, "A", "T")];
        let model = with(snps(200), &palindrome);
        let last =
            |dataset: Vec<VariantKey>| found(&model, &with(dataset, &palindrome)).get(200).copied();
        assert_eq!(last(rewritten(200, "A", "G")), Some((200, 200, false)));
        assert_eq!(last(rewritten(200, "T", "C")), Some((200, 200, true)));
        let mixed = with(
            rewritten(200, "T", "C")[..100].to_vec(),
            &rewritten(200, "A", "G")[100..],
        );
        assert_eq!(last(mixed), None);
    }

    /// A plink2 .bim lists an insertion T>TA as TA,T and the deletion as T,TA.
    /// Against a model fitted on a VCF, whose insertion is (T,TA), the row in the
    /// dataset's prevailing order is the variant, whichever comes first; without an
    /// order the first row stands.
    #[test]
    fn indels_follow_the_allele_order_of_the_dataset() {
        let pair = [key("1", 9_000, "T", "TA"), key("1", 9_000, "TA", "T")];
        let model = with(snps(100), &pair[..1]);
        let last = |dataset: Vec<VariantKey>| found(&model, &with(dataset, &pair))[100];
        assert_eq!(last(rewritten(100, "A", "G")), (100, 100, false));
        assert_eq!(last(rewritten(100, "G", "A")), (100, 101, true));
        let mixed = with(
            rewritten(100, "G", "A")[..50].to_vec(),
            &rewritten(100, "A", "G")[50..],
        );
        assert_eq!(last(mixed), (100, 100, false));

        // The model holds both. Each row is one of them, by the dataset's order.
        let model = with(snps(100), &pair);
        let reversed = found(&model, &with(rewritten(100, "G", "A"), &pair));
        assert_eq!(reversed[100..], [(100, 101, true), (101, 100, true)]);
        let same = found(&model, &with(rewritten(100, "A", "G"), &pair));
        assert_eq!(same[100..], [(100, 100, false), (101, 101, false)]);
        // Without an order, either row could be either variant.
        let mixed = with(
            rewritten(100, "G", "A")[..50].to_vec(),
            &rewritten(100, "A", "G")[50..],
        );
        assert_eq!(found(&model, &with(mixed, &pair)).len(), 100);
    }

    /// In a dataset that reverses the model's order, a lone indel row in the model's
    /// order is the other variant. A SNP row in it is still the site.
    #[test]
    fn a_lone_row_in_the_other_order_is_another_indel_but_the_same_snp() {
        let lone = [key("1", 9_000, "T", "TA"), key("1", 9_100, "C", "T")];
        let model = with(snps(300), &lone);
        let matches = found(&model, &with(rewritten(300, "G", "A"), &lone));
        assert_eq!(matches.len(), 301);
        assert_eq!(matches[300], (301, 301, false));
    }

    /// A .bim names one allele, and 0, where everyone has two copies of it. A person
    /// alone has many such rows, and they are calls like any other.
    #[test]
    fn a_row_that_names_one_allele_matches_the_snp_it_is_an_allele_of() {
        let model = with(
            snps(100),
            &[key("1", 9_000, "A", "T"), key("1", 9_100, "T", "TA")],
        );
        let rows = [
            key("1", 1_000, "0", "G"),
            key("1", 1_010, "0", "A"),
            key("1", 1_020, "0", "C"),
            key("1", 9_000, "0", "A"),
            key("1", 9_100, "0", "T"),
        ];
        let dataset = with(rewritten(100, "A", "G")[3..].to_vec(), &rows);
        let matches = found(&model, &dataset);
        // `C` is `G` read on the other strand, which puts both strands in the file,
        // but not for one SNP in a hundred.
        assert_eq!(
            matches[..3],
            [(0, 97, false), (1, 98, true), (2, 99, false)]
        );
        assert_eq!(matches[100..], [(100, 100, true)]);
    }

    /// A row that names one allele gives way to one that names both, whichever comes
    /// first and whichever way round the file lists alleles, and says nothing about
    /// that order: it depends on the allele these people carry.
    #[test]
    fn a_row_that_names_both_alleles_goes_before_one_that_names_one() {
        let model = with(snps(100), &[key("1", 9_000, "C", "T")]);
        let (one, both) = (key("1", 9_000, "0", "C"), key("1", 9_000, "C", "T"));
        for (first, second) in [("A", "G"), ("G", "A")] {
            let snps = rewritten(100, first, second);
            let named = with(snps.clone(), &[both.clone(), one.clone()]);
            assert_eq!(found(&model, &named)[100..], [(100, 100, false)]);
            let named = with(snps, &[one.clone(), both.clone()]);
            assert_eq!(found(&model, &named)[100..], [(100, 101, false)]);
        }

        // The others list alleles as the model does, so TA/T is not its T/TA.
        let model = with(snps(200), &[key("1", 9_000, "T", "TA")]);
        let lone = with(
            rewritten(200, "0", "A")[..100].to_vec(),
            &rewritten(200, "A", "G")[100..],
        );
        let dataset = with(lone, &[key("1", 9_000, "TA", "T")]);
        assert_eq!(found(&model, &dataset).len(), 200);
    }

    /// Files list some variants twice, with different calls.
    #[test]
    fn a_variant_listed_twice_keeps_its_two_records_apart() {
        let twice = [key("1", 9_000, "C", "T"), key("1", 9_000, "C", "T")];
        // The next chromosome starts where this one ends.
        let next = [key("2", 9_000, "C", "T")];
        let model = with(with(snps(100), &twice), &next);
        let matches = found(&model, &model);
        assert_eq!(
            matches[100..],
            [(100, 100, false), (101, 101, false), (102, 102, false)]
        );
        // One record is one of the two.
        let once = with(with(snps(100), &twice[..1]), &next);
        let matches = found(&model, &once);
        assert_eq!(matches[100..], [(100, 100, false), (102, 101, false)]);
    }

    /// Where everyone has the reference allele, nobody has any of the others.
    #[test]
    fn a_row_of_the_reference_alone_speaks_for_every_alternate() {
        let alternates = [key("1", 9_000, "C", "T"), key("1", 9_000, "C", "A")];
        let model = with(snps(100), &alternates);
        let matches = found(&model, &with(snps(100), &[key("1", 9_000, "0", "C")]));
        assert_eq!(matches[100..], [(100, 100, true), (101, 100, true)]);
    }

    #[test]
    fn chromosomes_match_under_all_their_names_and_rows_in_any_order() {
        let model = [
            key("X", 100, "A", "G"),
            key("X", 200, "A", "G"),
            key("MT", 50, "A", "G"),
            key("2", 10, "A", "G"),
        ];
        for (x, mt) in [("23", "26"), ("chrX", "chrM"), ("x", "MT"), ("25", "M")] {
            let matches = found(
                &model,
                &[
                    key("chr2", 10, "A", "G"),
                    key(x, 200, "A", "G"),
                    key(mt, 50, "A", "G"),
                    key(x, 100, "A", "G"),
                ],
            );
            let sources: Vec<usize> = matches.iter().map(|found| found.1).collect();
            assert_eq!(sources, [3, 1, 2, 0], "{x} {mt}");
        }
    }

    #[test]
    fn another_genome_build_is_refused() {
        let model = model_of(snps(400), 1);
        let evidence = |rows: &[VariantKey]| offered(&model, rows).evidence;
        // Positions that agree by chance, with alleles that do not.
        let mut rows = rewritten(400, "A", "C");
        assert!(evidence(&rows[..99]).check_build(None, None, None).is_ok());
        assert!(evidence(&rows).check_build(None, None, None).is_err());
        rows[..300].clone_from_slice(&snps(400)[..300]);
        assert!(evidence(&rows).check_build(None, None, None).is_ok());

        let same = evidence(&snps(400));
        let (grch37, grch38) = (Some(GenomeBuild::Grch37), Some(GenomeBuild::Grch38));
        assert!(same.check_build(Some("GRCh38"), None, None).is_ok());
        assert!(same.check_build(Some("GRCh38"), grch38, None).is_ok());
        assert!(same.check_build(Some("hg38"), grch37, None).is_err());
        assert!(same.check_build(Some("hg38"), None, grch37).is_err());
        assert!(same.check_build(Some("hg38"), grch38, grch37).is_ok());
        // Chromosome 1 ends at 248,956,422 in GRCh38 and chromosome 3 at 198,022,430
        // in GRCh37.
        let end_of_37 = evidence(&with(snps(400), &[key("1", 249_000_000, "A", "G")]));
        assert!(end_of_37.check_build(Some("GRCh38"), None, None).is_err());
        assert!(end_of_37.check_build(Some("GRCh37"), None, None).is_ok());
        let refused = end_of_37.check_build(Some("GRCh38"), None, grch38).unwrap_err();
        assert!(refused.contains("on GRCh38 (by the contig lengths of the header), but 1:249000000"), "{refused}");
        assert!(refused.contains("pass --build GRCh37"), "{refused}");
        assert!(end_of_37.check_build(Some("GRCh38"), grch38, None).is_err());
        // No build has this one, so stating one is no way out.
        let nowhere = evidence(&with(snps(400), &[key("1", 250_000_000, "A", "G")]));
        for (stated, header) in [(None, None), (grch38, None), (None, grch38)] {
            let refused = nowhere.check_build(Some("GRCh38"), stated, header).unwrap_err();
            assert!(refused.contains("1:250000000") && refused.contains("take that variant out"), "{refused}");
            assert!(!refused.contains("pass --build"), "{refused}");
        }
        let end_of_38 = evidence(&with(snps(400), &[key("chr3", 198_100_000, "A", "G")]));
        assert!(end_of_38.check_build(Some("GRCh37"), None, None).is_err());
        assert!(end_of_38.check_build(Some("GRCh38"), None, None).is_ok());
        // X tells it too, by any of its names.
        for x in ["X", "chrX", "23", "25"] {
            let end_of_38 = evidence(&with(snps(400), &[key(x, 155_900_000, "A", "G")]));
            assert!(end_of_38.check_build(Some("GRCh37"), None, None).is_err(), "{x}");
        }
    }
}
