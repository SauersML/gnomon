//! The account of a score's rows the genotypes hold and of those they do not (#2383).
//!
//! Every run writes a [`Coverage`]: for each score, how many of its rows matched, how many did not,
//! and the share of its absolute weight these hold.
//!
//! `--unmatched-report PATH` writes a line for each weight of a score row that adds no variant to
//! its score: the score, the row's variant and alleles as its score file writes them,
//! why, and the alleles the genotypes hold at its position. So for every score, the weights its
//! rows hold are its #SCORE_VARIANT_COUNT and its lines in the report, exactly. The one site rule of
//! [`crate::score::site`] decides a row in every format, so the report is the same file for a joined
//! or split VCF, a BCF or a PGEN of the same genotypes, and for a `.bed` wherever its alleles read as
//! the REF the others declare (a `.bim` declares none).
//!
//! Why a row adds no variant:
//! - `no_variant_at_position`: the genotypes hold no variant at its position.
//! - `in_reference_block`: a gVCF's block covers its position, without the base the reference holds.
//! - `no_allele_pair`: they hold variants there, but none carries the row's alleles.
//! - `several_alleles`: the row's alleles are more than one allele of the site, or a `.bim`, which
//!   writes no REF, leaves open which: an insertion and a deletion of the same bases, say.
//! - `outside_region`: its score is restricted to a region the row lies outside.
//! - `no_other_allele`: its other allele is N, which pairs with no variant.
//! - `strand_unknown`: its alleles fit as written and on the other strand, as A/T and C/G do, and too many
//!   of its score's other rows are on the other strand to tell, or too few.
//! - `same_variant`: another row of the score names the variant this row names. A variant counts
//!   once in its score however many rows name it, and each row's weight adds to its dose; of the
//!   rows naming one variant, the first by effect and then other allele text is the one counted.
//!
//! A row [`crate::score::weights`] leaves out for want of a position or an additive weight is in
//! its warning instead.

use crate::score::site::{RowMatch, Strand, trimmed};
use crate::score::types::chromosome_label;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

/// Rows of a score, and the sum of their absolute weights.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rows {
    pub count: u64,
    pub weight: f64,
}

impl Rows {
    pub(crate) fn add(&mut self, weight: f64) {
        self.count += 1;
        self.weight += weight.abs();
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.weight += other.weight;
    }
}

/// The rows of a score that name single bases, by the strand on which the genotypes hold their alleles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Strands {
    /// Those that fit as written alone, and on the other strand alone.
    pub written: u64,
    pub other: u64,
    /// Those that fit on both, as A/T and C/G rows do.
    pub either: u64,
}

impl Strands {
    pub(crate) fn add(&mut self, written: RowMatch, turned: RowMatch) {
        match (written, turned) {
            (RowMatch::Scores(_), RowMatch::NoVariant) => self.written += 1,
            (RowMatch::NoVariant, RowMatch::Scores(_)) => self.other += 1,
            (RowMatch::NoVariant, _) | (_, RowMatch::NoVariant) => {}
            _ => self.either += 1,
        }
    }

    pub(crate) fn merge(&mut self, more: &Self) {
        self.written += more.written;
        self.other += more.other;
        self.either += more.either;
    }

    /// The strand of the rows that fit on both, by the share `p` of the others that are on the other strand.
    /// The squared error of a row is `4p` as written, `4(1 - p)` turned, and 1 left out, so the least is as
    /// written up to a quarter, turned from three quarters on, and left out between. One row more as
    /// written keeps very few rows from turning a score.
    pub(crate) fn strand(&self) -> Strand {
        let (other, all) = (4 * self.other, self.written + self.other + 1);
        if other <= all {
            Strand::Written
        } else if other >= 3 * all {
            Strand::Other
        } else {
            Strand::Unknown
        }
    }

    /// The rows that were turned to the other strand, and those left out because it is open.
    fn turned_and_open(&self) -> (u64, u64) {
        match self.strand() {
            Strand::Written => (self.other, 0),
            Strand::Other => (self.other + self.either, 0),
            Strand::Unknown => (self.other, self.either),
        }
    }
}

/// For each score, all its rows and those naming an allele the genotypes hold, and the strands of these. A
/// row outside the score's region is in none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coverage {
    pub all: Vec<Rows>,
    pub matched: Vec<Rows>,
    pub strands: Vec<Strands>,
}

impl Coverage {
    /// How many scores a run prints the account of; its file holds them all.
    const PRINTED: usize = 5;

    /// The share of `score`'s absolute weight that its unmatched rows hold. The two sums round
    /// apart, so the counts say when it is nothing or all.
    fn unmatched_share(&self, score: usize) -> f64 {
        let (all, matched) = (self.all[score], self.matched[score]);
        if matched.count == all.count {
            0.0
        } else if matched.count == 0 {
            1.0
        } else if all.weight == 0.0 {
            0.0
        } else {
            (1.0 - matched.weight / all.weight).clamp(0.0, 1.0)
        }
    }

    /// Writes the account of the scores `names` to `path`, and prints that of the scores that
    /// lose the largest shares.
    pub fn report<'n>(&self, path: &Path, names: impl Iterator<Item = &'n String>) -> io::Result<()> {
        let mut scores: Vec<(&String, u64, u64, f64)> = names
            .enumerate()
            .map(|(score, name)| {
                let matched = self.matched[score].count;
                (name, matched, self.all[score].count - matched, self.unmatched_share(score))
            })
            .collect();
        crate::output::write_atomically(path, |writer| {
            let columns = "rows_matched\trows_unmatched\tunmatched_weight_share\trows_turned\trows_strand_unknown";
            writeln!(writer, "#score\t{columns}")?;
            for ((name, matched, unmatched, share), strands) in scores.iter().zip(&self.strands) {
                let (turned, open) = strands.turned_and_open();
                writeln!(writer, "{name}\t{matched}\t{unmatched}\t{share:.6}\t{turned}\t{open}")?;
            }
            Ok(())
        })?;
        self.report_strands(&scores.iter().map(|score| score.0).collect::<Vec<_>>());
        scores.sort_by(|a, b| b.3.total_cmp(&a.3));
        for (name, matched, unmatched, share) in scores.iter().take(Self::PRINTED) {
            eprintln!(
                "> Score '{name}': the genotypes hold {matched} of its {} rows; the other {unmatched} have {:.1}% of its absolute weight.",
                matched + unmatched,
                share * 100.0
            );
        }
        let low = scores.iter().filter(|(_, matched, unmatched, _)| matched < unmatched).count();
        if low > 0 {
            eprintln!(
                "> Warning: the genotypes hold less than half of the rows of {low} score(s). Do not compare these with the same scores of other genotypes."
            );
        }
        eprintln!("> Matched and unmatched rows of {} score(s) written to {}", scores.len(), path.display());
        Ok(())
    }

    /// Prints how many rows were on the other strand, and how many may be, of the scores `names`.
    fn report_strands(&self, names: &[&String]) {
        let of_rows = |rows: fn((u64, u64)) -> u64| {
            let counts = self.strands.iter().map(|strands| rows(strands.turned_and_open()));
            let mut with: Vec<(usize, u64)> = counts.enumerate().filter(|&(_, rows)| rows > 0).collect();
            with.sort_by_key(|&(score, rows)| (std::cmp::Reverse(rows), score));
            (with.iter().map(|(_, rows)| rows).sum::<u64>(), with.len(), with.first().map(|&(score, _)| score))
        };
        if let (rows, scores, Some(most)) = of_rows(|(turned, _)| turned) {
            eprintln!(
                "> Turned {rows} row(s) of {scores} score(s) that name their alleles on the other strand than the genotypes (most: '{}').",
                names[most]
            );
        }
        if let (rows, scores, Some(most)) = of_rows(|(_, open)| open) {
            let Strands { written, other, .. } = self.strands[most];
            eprintln!(
                "> Warning: Left out {rows} row(s) of {scores} score(s) whose alleles fit on both strands, as A/T and C/G do: the other rows of these scores are partly on one strand and partly on the other, so nothing tells which these are on (most: '{}', with {other} of {} on the other strand).",
                names[most],
                written + other
            );
        }
    }
}

/// Weights from score rows that name no single other allele, by how they matched the variants at
/// their loci, and those of any row left out because its alleles are several there. Each weight is
/// one score column of one score file row. Their positions are for the report alone: of a file with
/// one person in it, they tell what that person carries.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EffectOnlyMatches {
    matched: u64,
    several_rows: u64,
    no_row: u64,
}

impl EffectOnlyMatches {
    pub(crate) fn record(&mut self, decision: RowMatch) {
        match decision {
            RowMatch::Scores(_) => self.matched += 1,
            RowMatch::Several => self.several_rows += 1,
            RowMatch::NoVariant => self.no_row += 1,
            // The account of the strands tells of these.
            RowMatch::EitherStrand => {}
        }
    }

    pub(crate) fn merge(&mut self, later: &Self) {
        self.matched += later.matched;
        self.several_rows += later.several_rows;
        self.no_row += later.no_row;
    }

    pub(crate) fn report(&self) {
        if self.matched > 0 {
            eprintln!(
                "> Matched {} weight(s) from score rows that name no single other allele on their effect allele, at loci where it names one allele of the variants there.",
                self.matched
            );
        }
        let skipped = self.several_rows + self.no_row;
        if skipped == 0 {
            return;
        }
        eprintln!(
            "> Warning: Left out {skipped} weight(s) of score rows: {} whose alleles may be more than one allele of the variants at their position, and {} that name no single other allele and whose effect allele no variant there carries. --unmatched-report PATH writes them to a file. To score the first kind, keep in the genotypes only the variant the row means, or score a format that writes the REF where the file is a .bim.",
            self.several_rows, self.no_row
        );
    }
}

/// Why a weight of a score row adds no variant to its score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Unmatched {
    NoVariant,
    InReferenceBlock,
    NoAllelePair,
    SeveralAlleles,
    OutsideRegion,
    NoOtherAllele,
    SameVariant,
    StrandUnknown,
}

impl Unmatched {
    fn label(self) -> &'static str {
        match self {
            Self::NoVariant => "no_variant_at_position",
            Self::InReferenceBlock => "in_reference_block",
            Self::NoAllelePair => "no_allele_pair",
            Self::SeveralAlleles => "several_alleles",
            Self::OutsideRegion => "outside_region",
            Self::NoOtherAllele => "no_other_allele",
            Self::SameVariant => "same_variant",
            Self::StrandUnknown => "strand_unknown",
        }
    }

    /// Why a row that meets its site as `decision` is not scored, if it is not.
    pub(crate) fn of(decision: RowMatch) -> Option<Self> {
        match decision {
            RowMatch::NoVariant => Some(Self::NoAllelePair),
            RowMatch::Several => Some(Self::SeveralAlleles),
            RowMatch::EitherStrand => Some(Self::StrandUnknown),
            RowMatch::Scores(_) => None,
        }
    }
}

/// The alleles a site's rows hold, as the report writes them: each row's two alleles without the
/// trailing bases they share, in text order, and the rows in text order, comma-separated. Every
/// representation holds one row an ALT, so a joined record and the records it splits into, and a
/// `.bim` row whichever allele it writes first, give the same text.
pub(crate) fn alleles_seen<'a>(rows: impl Iterator<Item = (&'a str, &'a str)>) -> Arc<str> {
    let mut pairs: Vec<(&str, &str)> = rows
        .map(|(first, second)| {
            let (first, second) = trimmed(first, second);
            if first <= second { (first, second) } else { (second, first) }
        })
        .collect();
    pairs.sort_unstable();
    let text: Vec<String> = pairs.iter().map(|(first, second)| format!("{first}/{second}")).collect();
    text.join(",").into()
}

/// The unscored weights of a run that keeps its rows' alleles as text, for `--unmatched-report`.
#[derive(Debug)]
pub(crate) struct UnmatchedRows {
    /// The rows' alleles, which the lines hold as spans.
    alleles: String,
    lines: Vec<RowLine>,
    /// The alleles seen at each position with an unscored weight, after none at all.
    seen: Vec<Arc<str>>,
}

/// An unscored weight: its score, its row's position and alleles, why, and the alleles seen there,
/// by index into `UnmatchedRows::seen`.
#[derive(Debug, Clone, Copy)]
struct RowLine {
    score: usize,
    key: (u8, u32),
    effect_allele: (usize, usize),
    other_allele: (usize, usize),
    reason: Unmatched,
    seen: u32,
}

impl UnmatchedRows {
    pub(crate) fn new() -> Self {
        Self {
            alleles: String::new(),
            lines: Vec::new(),
            seen: vec![Arc::from("")],
        }
    }

    /// Keeps the alleles seen at a position, and gives their index.
    pub(crate) fn add_seen(&mut self, seen: Arc<str>) -> u32 {
        self.seen.push(seen);
        (self.seen.len() - 1) as u32
    }

    /// Records a weight of score `score`, of the row at `key` naming `effect_allele` and
    /// `other_allele`, as unscored for `reason`, with the alleles seen at `seen`; 0 is none.
    pub(crate) fn add(
        &mut self,
        score: usize,
        key: (u8, u32),
        (effect_allele, other_allele): (&str, &str),
        reason: Unmatched,
        seen: u32,
    ) {
        let mut span = |allele: &str| {
            let start = self.alleles.len();
            self.alleles.push_str(allele);
            (start, self.alleles.len())
        };
        let (effect_allele, other_allele) = (span(effect_allele), span(other_allele));
        self.lines.push(RowLine {
            score,
            key,
            effect_allele,
            other_allele,
            reason,
            seen,
        });
    }

    /// Takes back the lines of the marked `scores`.
    pub(crate) fn clear(&mut self, scores: &[bool]) {
        self.lines.retain(|line| !scores[line.score]);
    }

    /// Adds the lines of `other`.
    pub(crate) fn merge(&mut self, other: Self) {
        let (text, seen) = (self.alleles.len(), self.seen.len() as u32 - 1);
        let moved = |(start, end): (usize, usize)| (start + text, end + text);
        self.alleles.push_str(&other.alleles);
        self.seen.extend(other.seen.into_iter().skip(1));
        self.lines.extend(other.lines.into_iter().map(|line| RowLine {
            effect_allele: moved(line.effect_allele),
            other_allele: moved(line.other_allele),
            seen: if line.seen == 0 { 0 } else { line.seen + seen },
            ..line
        }));
    }

    /// Says of the lines whose position has no variant that a gVCF's block covers it, where it `lies` in one.
    pub(crate) fn lie_in_blocks(&mut self, lies: impl Fn((u8, u32)) -> bool) {
        for line in self.lines.iter_mut().filter(|line| line.reason == Unmatched::NoVariant && lies(line.key)) {
            line.reason = Unmatched::InReferenceBlock;
        }
    }

    /// Writes the report of these weights to `path`, naming score `i` `score_names[i]`: by score name,
    /// position, alleles and reason, so one set of rows gives one file.
    pub(crate) fn write(mut self, path: &Path, score_names: &[String]) -> io::Result<()> {
        let (alleles, seen) = (std::mem::take(&mut self.alleles), std::mem::take(&mut self.seen));
        let allele = |(start, end): (usize, usize)| &alleles[start..end];
        let written = |line: &RowLine| {
            let RowLine { score, key, effect_allele, other_allele, reason, seen: place } = *line;
            (score_names[score].as_str(), key, allele(effect_allele), allele(other_allele), reason, &*seen[place as usize])
        };
        self.lines.sort_unstable_by(|a, b| written(a).cmp(&written(b)));
        crate::output::write_atomically(path, |writer| {
            writeln!(writer, "#score\tvariant_id\teffect_allele\tother_allele\treason\talleles_seen")?;
            for line in &self.lines {
                let (score, (chromosome, position), effect_allele, other_allele, reason, seen) = written(line);
                let (chromosome, seen) = (chromosome_label(chromosome), if seen.is_empty() { "." } else { seen });
                let reason = reason.label();
                writeln!(writer, "{score}\t{chromosome}:{position}\t{effect_allele}\t{other_allele}\t{reason}\t{seen}")?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::site::Site;

    #[test]
    fn a_score_that_loses_no_row_or_every_row_loses_no_weight_or_all_of_it() {
        let rows = |weights: &[f64]| {
            let mut rows = Rows::default();
            weights.iter().for_each(|&weight| rows.add(weight));
            rows
        };
        let share = |all: &[f64], matched: &[f64]| {
            Coverage {
                all: vec![rows(all)],
                matched: vec![rows(matched)],
                strands: vec![Strands::default()],
            }
            .unmatched_share(0)
        };
        // These three weights sum to another f64 in the other order.
        assert_eq!(share(&[0.1, 0.2, 0.3], &[0.3, 0.2, 0.1]), 0.0);
        assert_eq!(share(&[0.1, 0.2, 0.3], &[]), 1.0);
        assert_eq!(share(&[0.0, 0.0], &[0.0]), 0.0);
        assert_eq!(share(&[-3.0, 1.0], &[1.0]), 0.75);
        assert_eq!(share(&[], &[]), 0.0);
    }

    /// PGS000041 of the PGS Catalog has 912 rows on the other strand beside 1,138 as written.
    #[test]
    fn the_rows_that_show_their_strand_tell_that_of_the_others() {
        for (written, other, strand) in [
            (0, 0, Strand::Written),
            (1_000, 3, Strand::Written),
            (74, 25, Strand::Written),
            (74, 26, Strand::Unknown),
            (1_138, 912, Strand::Unknown),
            (0, 1, Strand::Unknown),
            (0, 3, Strand::Other),
            (3, 1_000, Strand::Other),
        ] {
            assert_eq!(Strands { written, other, either: 5 }.strand(), strand, "{written} {other}");
        }
    }

    #[test]
    fn a_joined_record_its_split_records_and_a_bim_row_see_the_same_alleles() {
        let joined = alleles_seen([("CA", "CAA"), ("CA", "C")].into_iter());
        let split = alleles_seen([("C", "CA"), ("CA", "C")].into_iter());
        let bim = alleles_seen([("CA", "C"), ("C", "CA")].into_iter());
        assert_eq!(&*joined, "C/CA,C/CA");
        assert_eq!(joined, split);
        assert_eq!(joined, bim);
        assert_eq!(&*alleles_seen([("A", "T"), ("A", "G")].into_iter()), "A/G,A/T");
    }

    #[test]
    fn a_row_at_a_site_is_unscored_only_when_no_allele_or_several_alleles_carry_it() {
        let rows = [(0, "A", "G"), (1, "A", "T")];
        let site = Site::new(&rows, true);
        assert_eq!(Unmatched::of(site.match_row("G", "A")), None);
        assert_eq!(Unmatched::of(site.match_row("A", "T")), None);
        assert_eq!(Unmatched::of(site.match_row("C", "A")), Some(Unmatched::NoAllelePair));
        assert_eq!(Unmatched::of(site.match_row("A", ".")), None);
        let separate = [(0, "A", "G"), (1, "C", "G")];
        let site = Site::new(&separate, true);
        assert_eq!(Unmatched::of(site.match_row("G", ".")), Some(Unmatched::SeveralAlleles));
    }
}
