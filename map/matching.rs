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
use rayon::prelude::*;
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

/// A dataset record that may be a model variant.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub row: u32,
    pub source: u64,
    pub fit: Fit,
    /// Nobody has a call in it. False for a fileset's row whose calls have not been read.
    pub uncalled: bool,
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
    pub fn add(&mut self, other: &Self) {
        self.same_strand += other.same_strand;
        self.other_strand += other.other_strand;
        self.same_order += other.same_order;
        self.other_order += other.other_order;
        self.orders[0] += other.orders[0];
        self.orders[1] += other.orders[1];
        self.misfits += other.misfits;
        self.covered += other.covered;
        self.reach.merge(&other.reach);
    }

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

/// A record's alleles, `None` for one it does not name: a `.bim` row of a site
/// where nobody differs reads `0`, and a VCF record reads `.`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Alleles<'a> {
    pub first: Option<&'a [u8]>,
    pub second: Option<&'a [u8]>,
}

/// Walks a dataset's records alongside the model. Records in position order cost
/// one step each; any other order costs a search.
pub(crate) struct Matcher<'m> {
    model: &'m ProjectionModel,
    label: Vec<u8>,
    rows: Range<usize>,
    cursor: usize,
    chromosome: Option<u8>,
    pub evidence: Evidence,
    /// Rows at whose position the dataset has a record, matching or not.
    pub visited: Vec<u32>,
}

impl<'m> Matcher<'m> {
    pub fn new(model: &'m ProjectionModel) -> Self {
        Self {
            model,
            label: Vec::new(),
            rows: 0..0,
            cursor: 0,
            chromosome: None,
            evidence: Evidence::default(),
            visited: Vec::new(),
        }
    }

    /// The model rows at the position of a record.
    pub fn locate(&mut self, label: &[u8], position: u64) -> Range<usize> {
        let rows = self.rows_at(label, position);
        self.visited.extend(rows.start as u32..rows.end as u32);
        rows
    }

    /// The model rows at one position.
    pub fn rows_at(&mut self, label: &[u8], position: u64) -> Range<usize> {
        if self.label != label {
            let chrom = Chrom::parse(&String::from_utf8_lossy(label));
            self.rows = self.model.chromosome_rows(&chrom.to_string());
            self.cursor = self.rows.start;
            self.chromosome = chrom.number();
            self.label.clear();
            self.label.extend_from_slice(label);
        }
        if let Some(chromosome) = self.chromosome {
            self.evidence.reach.add(chromosome, position);
        }
        let positions = self.model.positions();
        let at = |row: usize| u64::from(positions[row]);
        if self.cursor > self.rows.start && at(self.cursor - 1) >= position {
            self.cursor = self.rows.start;
        }
        // Gallop, then search the last stride.
        let mut stride = 1;
        let mut low = self.cursor;
        while low + stride <= self.rows.end && at(low + stride - 1) < position {
            low += stride;
            stride *= 2;
        }
        let high = (low + stride).min(self.rows.end);
        low += positions[low..high].partition_point(|&at| u64::from(at) < position);
        self.cursor = low;
        let mut end = low;
        while end < self.rows.end && at(end) == position {
            end += 1;
        }
        low..end
    }

    /// Offers the calls of a gVCF's block at the rows of a position inside it, and calls
    /// `found` with every SNP there. Indels stay absent, as at the block's own position.
    pub fn cover(&mut self, rows: Range<usize>, mut found: impl FnMut(usize, Fit)) {
        for row in rows {
            let (first, second) = self.model.alleles(row);
            if is_snp(first, second) {
                self.visited.push(row as u32);
                self.evidence.covered += 1;
                found(
                    row,
                    Fit {
                        swapped: false,
                        flipped: false,
                        kind: Kind::Covered,
                        ambiguous: false,
                        alone: true,
                    },
                );
            }
        }
    }

    /// Offers one record at the model rows [`Self::locate`] gave for it, and calls
    /// `found` with every variant it may be.
    pub fn compare(
        &mut self,
        rows: Range<usize>,
        alleles: Alleles<'_>,
        mut found: impl FnMut(usize, Fit),
    ) {
        let model = self.model;
        let (first, second) = match (alleles.first, alleles.second) {
            (Some(first), Some(second)) => (first, second),
            (None, None) => return,
            (Some(known), None) | (None, Some(known)) => {
                // Everyone carries the one allele named, which reads the same for
                // every SNP at the position.
                let mut fits = 0;
                for row in rows.clone() {
                    let listed = model.alleles(row);
                    let Some(other) = unnamed(known, listed) else {
                        continue;
                    };
                    let pair = if alleles.first.is_some() {
                        (known, std::slice::from_ref(&other))
                    } else {
                        (std::slice::from_ref(&other), known)
                    };
                    if let Some(fit) = compare(pair, listed) {
                        let fit = Fit { alone: true, ..fit };
                        self.evidence.count(fit);
                        found(row, fit);
                        fits += 1;
                    }
                }
                if fits == 0 && known.len() == 1 {
                    self.count_misfit(rows);
                }
                return;
            }
        };
        let fits = rows
            .clone()
            .filter_map(|row| Some((row, compare((first, second), model.alleles(row))?)));
        let count = fits.clone().count();
        if count == 0 {
            if is_snp(first, second) {
                self.count_misfit(rows);
            }
            return;
        }
        for (row, fit) in fits {
            let fit = Fit {
                ambiguous: count > 1,
                ..fit
            };
            self.evidence.count(fit);
            found(row, fit);
        }
    }

    /// Counts a record with single-base alleles that fits none of `rows`, if one
    /// of those is a SNP.
    fn count_misfit(&mut self, rows: Range<usize>) {
        let snp = rows.into_iter().any(|row| {
            let (first, second) = self.model.alleles(row);
            is_snp(first, second)
        });
        self.evidence.misfits += usize::from(snp);
    }

    /// Offers a line of a `.bim`, the `source`-th record. `false` for a blank one.
    fn offer_bim_line(
        &mut self,
        line: &[u8],
        source: u64,
        candidates: &mut Vec<Candidate>,
    ) -> Result<bool, String> {
        let mut fields = line
            .split(|byte| byte.is_ascii_whitespace())
            .filter(|field| !field.is_empty());
        let Some(chromosome) = fields.next() else {
            return Ok(false);
        };
        let (Some(name), Some(position), Some(first), Some(second)) =
            (fields.next(), fields.nth(1), fields.next(), fields.next())
        else {
            return Err("expected 6 whitespace-delimited fields".to_string());
        };
        let position = std::str::from_utf8(position)
            .ok()
            .and_then(|text| text.parse::<u64>().ok())
            .ok_or_else(|| {
                format!(
                    "invalid position '{}' for variant {}",
                    String::from_utf8_lossy(position),
                    String::from_utf8_lossy(name)
                )
            })?;
        let rows = self.locate(chromosome, position);
        if !rows.is_empty() {
            fn named(allele: &[u8]) -> Option<&[u8]> {
                (!matches!(allele, b"0" | b".")).then_some(allele)
            }
            let alleles = Alleles {
                first: named(first),
                second: named(second),
            };
            self.compare(rows, alleles, |row, fit| {
                candidates.push(Candidate {
                    row: row as u32,
                    source,
                    fit,
                    uncalled: false,
                });
            });
        }
        Ok(true)
    }
}

/// What a `.bim` holds of the model.
#[derive(Default)]
pub(crate) struct Listing {
    pub candidates: Vec<Candidate>,
    pub evidence: Evidence,
    pub visited: Vec<u32>,
    pub records: u64,
}

/// Bytes of a `.bim` one task reads.
const BIM_CHUNK: usize = 1 << 20;

/// Finds the model's variants in the text of a `.bim`.
pub(crate) fn match_bim_text(text: &[u8], model: &ProjectionModel) -> Result<Listing, String> {
    let mut starts = vec![0];
    while let Some(target) = starts.last().map(|start| start + BIM_CHUNK)
        && target < text.len()
        && let Some(newline) = text[target..].iter().position(|&byte| byte == b'\n')
    {
        starts.push(target + newline + 1);
    }
    starts.push(text.len());
    let parts: Vec<_> = starts
        .par_windows(2)
        .map(|bounds| {
            let mut lines = text[bounds[0]..bounds[1]].split(|&byte| byte == b'\n');
            let mut read = 0;
            let listing = match_bim_lines(model, |visit| {
                for line in &mut lines {
                    read += 1;
                    visit(line)?;
                }
                Ok(())
            });
            (read, listing)
        })
        .collect();
    let mut whole = Listing::default();
    let mut lines_before = 0;
    for (lines, part) in parts {
        let part = part.map_err(|error| format!("line {}: {error}", lines_before + lines))?;
        lines_before += lines - 1;
        let before = whole.records;
        whole
            .candidates
            .extend(part.candidates.into_iter().map(|found| Candidate {
                source: found.source + before,
                ..found
            }));
        whole.evidence.add(&part.evidence);
        whole.visited.extend(part.visited);
        whole.records += part.records;
    }
    Ok(whole)
}

/// Finds the model's variants in the lines that `lines` gives its argument.
pub(crate) fn match_bim_lines(
    model: &ProjectionModel,
    lines: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>,
) -> Result<Listing, String> {
    let mut matcher = Matcher::new(model);
    let mut candidates = Vec::new();
    let mut records = 0;
    lines(&mut |line| {
        records += u64::from(matcher.offer_bim_line(line, records, &mut candidates)?);
        Ok(())
    })?;
    Ok(Listing {
        candidates,
        evidence: matcher.evidence,
        visited: matcher.visited,
        records,
    })
}

/// A model variant and the dataset record that holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Match {
    pub row: usize,
    pub source: u64,
    /// The record counts the model's first allele.
    pub swapped: bool,
}

/// Picks one record for each model variant, in model order. Of several records that
/// name one variant, one that names both its alleles wins over one that names the one
/// everyone carries: an array may have a probe for C>G, which nobody has, beside one
/// for C>T. Then the one in the dataset's own allele order wins, as the other may be
/// another indel, then one in which somebody has a call, then the first.
/// Rows that repeat a variant take its records in turn, as they came in the fit.
pub(crate) fn resolve(
    mut candidates: Vec<Candidate>,
    conventions: Conventions,
    model: &ProjectionModel,
) -> Vec<Match> {
    let odd = |fit: Fit| {
        !fit.alone
            && conventions
                .swapped
                .is_some_and(|swapped| fit.swapped != swapped)
    };
    candidates.sort_unstable_by_key(|found| {
        let fit = found.fit;
        (found.row, fit.alone, odd(fit), found.uncalled, found.source)
    });
    candidates
        .chunk_by(|a, b| a.row == b.row)
        .filter_map(|claims| {
            let row = claims[0].row as usize;
            claims
                .iter()
                .filter_map(|found| {
                    Some(Match {
                        row,
                        source: found.source,
                        swapped: conventions.read(found.fit)?,
                    })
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

    fn bim(rows: &[VariantKey]) -> String {
        rows.iter()
            .enumerate()
            .map(|(at, row)| {
                let (first, second) = row.alleles.as_ref().expect("alleles");
                format!(
                    "{}\tv{at}\t0\t{}\t{first}\t{second}\n",
                    row.chromosome, row.position
                )
            })
            .collect()
    }

    /// The model variants found, as (model row, dataset row, swapped).
    fn found(model: &[VariantKey], dataset: &[VariantKey]) -> Vec<(usize, u64, bool)> {
        let model = model_of(model.to_vec(), 1);
        let listing = match_bim_text(bim(dataset).as_bytes(), &model).unwrap();
        assert_eq!(listing.records, dataset.len() as u64);
        let conventions = listing.evidence.conventions();
        resolve(listing.candidates, conventions, &model)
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
            let sources: Vec<u64> = matches.iter().map(|found| found.1).collect();
            assert_eq!(sources, [3, 1, 2, 0], "{x} {mt}");
        }
    }

    #[test]
    fn another_genome_build_is_refused() {
        let model = model_of(snps(400), 1);
        let evidence = |rows: &[VariantKey]| {
            match_bim_text(bim(rows).as_bytes(), &model)
                .unwrap()
                .evidence
        };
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

    /// The pieces that a long `.bim` is read in agree with reading it through.
    #[test]
    fn a_long_bim_is_the_same_in_pieces() {
        let model = model_of(snps(500), 1);
        let filler = "7\tfiller\t0\t12345\tA\tG\n".repeat(BIM_CHUNK / 20);
        let text = bim(&snps(500)).replace(
            "\tv250\t",
            &format!("\tv250\t0\t3510\tA\tG\n{filler}1\tx\t"),
        );
        assert!(text.len() > BIM_CHUNK);
        let whole = match_bim_lines(&model, |visit| {
            text.lines().try_for_each(|line| visit(line.as_bytes()))
        })
        .unwrap();
        let pieces = match_bim_text(text.as_bytes(), &model).unwrap();
        assert_eq!(pieces.records, whole.records);
        let rows = |listing: Listing| {
            let conventions = listing.evidence.conventions();
            resolve(listing.candidates, conventions, &model)
        };
        assert_eq!(rows(pieces), rows(whole));

        let lines = text.lines().count();
        let broken = format!("{text}\n1\tshort\t0\t5\n");
        let Err(error) = match_bim_text(broken.as_bytes(), &model) else {
            panic!("a line of four fields was read");
        };
        assert!(
            error.starts_with(&format!("line {}: ", lines + 2)),
            "{error}"
        );
        let Err(error) = match_bim_text(b"1\tv\t0\t1x\tA\tG\n", &model) else {
            panic!("a position of 1x was read");
        };
        assert_eq!(error, "line 1: invalid position '1x' for variant v");
    }
}
