//! The account of a score's rows the genotypes hold and of those they do not (#2383).
//!
//! Every run writes a [`Coverage`]: for each score, how many of its rows count, how many are lost and why,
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
//! A row [`crate::score::weights`] leaves out for want of a position or an additive weight has no line there.
//! The [`Coverage`] counts it.

use crate::score::site::{BothWays, RowMatch, ScoreStrand, Strand, trimmed};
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

/// The rows of a score that name single bases, by the strand they are on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strands {
    /// Those that show the score's strand: they fit as written alone, or on the other strand alone.
    pub written: u64,
    pub other: u64,
    /// Those that are on the strand of the score, as A/T and C/G rows and rows without an other allele are.
    pub either: u64,
    /// Those counted on the other strand, and those left out because the score's strand is unknown.
    pub turned: u64,
    pub open: Rows,
}

impl Strands {
    /// Adds a row of `score` with this `weight`. `whole` says whether the genotypes name both alleles at its site.
    pub(crate) fn add(&mut self, weight: f64, row: &BothWays, score: ScoreStrand, whole: bool) {
        match row.speaks_for(score, whole) {
            Some(Strand::Written) => self.written += 1,
            Some(Strand::Other) => self.other += 1,
            Some(Strand::Unknown | Strand::Unshown) | None => {}
        }
        self.either += u64::from(row.follows(score));
        match row.on(score) {
            RowMatch::EitherStrand => self.open.add(weight),
            met @ RowMatch::Scores(_) => self.turned += u64::from(met != row.written),
            RowMatch::NoVariant | RowMatch::Several => {}
        }
    }

    pub(crate) fn merge(&mut self, more: &Self) {
        self.written += more.written;
        self.other += more.other;
        self.either += more.either;
        self.turned += more.turned;
        self.open.merge(&more.open);
    }

    /// The strand of the rows that do not show theirs, by the share `p` of the others that are on the other strand.
    /// The squared error of a row is `4p` as written, `4(1 - p)` turned, and 1 left out, so the least is as
    /// written up to a quarter, turned from three quarters on, and left out between. One row more as
    /// written keeps very few rows from turning a score.
    pub(crate) fn strand(&self) -> Strand {
        let (other, all) = (4 * self.other, self.written + self.other + 1);
        if self.written + self.other == 0 {
            Strand::Unshown
        } else if other <= all {
            Strand::Written
        } else if other >= 3 * all {
            Strand::Other
        } else {
            Strand::Unknown
        }
    }
}

/// How many scores a run prints the account of.
const PRINTED: usize = 5;

/// Prints for each score of `gnomon adapt`, given with all its rows, how many of them were on the other strand,
/// and how many may be and were left out, with their share of its absolute weight.
pub(crate) fn report_strands<'n>(scores: impl Iterator<Item = (&'n String, &'n Rows, &'n Strands)>) {
    let mut scores: Vec<_> = scores.filter(|(_, _, strands)| strands.turned + strands.open.count > 0).collect();
    scores.sort_by_key(|(_, _, strands)| std::cmp::Reverse(strands.turned + strands.open.count));
    for (name, rows, Strands { turned, open, .. }) in scores.iter().take(PRINTED) {
        let turned = format!("{turned} of {} variants were written on the other strand and were turned", rows.count);
        if open.count == 0 {
            eprintln!("> Score '{name}': {turned}.");
        } else {
            let share = if rows.weight > 0.0 { 100.0 * open.weight / rows.weight } else { 0.0 };
            eprintln!(
                "> Warning: score '{name}': {turned}; {} with {share:.1}% of its absolute weight could not be decided and were left out, because nothing shows which strand they are on.",
                open.count
            );
        }
    }
    if scores.len() > PRINTED {
        eprintln!("> {} more score(s) have variants written on the other strand.", scores.len() - PRINTED);
    }
}

/// The rows of a score at positions of the genotypes that add nothing to it, beside those of unknown strand,
/// which [`Strands`] counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lost {
    pub in_reference_block: Rows,
    pub no_allele_pair: Rows,
    pub several_alleles: Rows,
}

impl Lost {
    /// Adds a row with this `weight` that meets its site as `decision`, if it is lost there.
    pub(crate) fn add(&mut self, decision: RowMatch, weight: f64) {
        match decision {
            RowMatch::NoVariant => self.no_allele_pair.add(weight),
            RowMatch::Several => self.several_alleles.add(weight),
            RowMatch::EitherStrand | RowMatch::Scores(_) => {}
        }
    }

    pub(crate) fn merge(&mut self, more: &Self) {
        self.in_reference_block.merge(&more.in_reference_block);
        self.no_allele_pair.merge(&more.no_allele_pair);
        self.several_alleles.merge(&more.several_alleles);
    }
}

/// The rows of a score that no genotypes can match: without a position, an effect allele or a weight, with an N
/// as other allele, and with a weight for several variants together. A score with a region has only the second
/// kind, as nothing says where the others lie.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Unusable {
    pub unplaced: Rows,
    pub no_other_allele: Rows,
    pub joint: Rows,
}

impl Unusable {
    pub(crate) fn merge(&mut self, more: &Self) {
        self.unplaced.merge(&more.unplaced);
        self.no_other_allele.merge(&more.no_other_allele);
        self.joint.merge(&more.joint);
    }
}

/// Why rows of a score are lost: the reason in the columns of `.matched.tsv`, in words, and what can be done.
const LOSSES: [(&str, &str, &str); 8] = [
    (
        "no_variant_at_position",
        "the genotypes have no variant at the position",
        "Genotypes with more variants, such as imputed ones, lose fewer rows. gnomon adapt moves the weight of missing variants to variants nearby.",
    ),
    (
        "in_reference_block",
        "a reference block of the gVCF covers the position and does not give the base there",
        "--reference GENOME.fa, the genome that the gVCF was called on, gives the bases in its reference blocks.",
    ),
    ("no_allele_pair", "the genotypes have other alleles at the position", ""),
    (
        "several_alleles",
        "more than one allele of the genotypes fits",
        "Where more than one allele fits, keep only the variant that the row means. A .bim does not say which allele is the reference; a .pgen, VCF or BCF does.",
    ),
    ("strand_unknown", "nothing shows which strand the row is on", ""),
    ("no_other_allele", "the other allele is N", ""),
    ("unplaced", "the score file gives no position, allele or weight that can be read", ""),
    ("joint", "the weight is for several variants together", ""),
];

/// For each score, its variants among the genotypes, its rows with a position, those naming an allele the
/// genotypes hold, the strands of these, and the lost ones. A row outside the score's region is in none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coverage {
    pub variants: Vec<u32>,
    pub all: Vec<Rows>,
    pub matched: Vec<Rows>,
    pub strands: Vec<Strands>,
    pub lost: Vec<Lost>,
    pub unusable: Vec<Unusable>,
    /// The share of a score's weight that `gnomon adapt` lost when it made the score, which has no rows here.
    pub lost_before: Vec<Option<f64>>,
}

impl Coverage {
    /// All rows of `score`.
    fn total(&self, score: usize) -> Rows {
        let (mut total, Unusable { unplaced, joint, .. }) = (self.all[score], self.unusable[score]);
        total.merge(&unplaced);
        total.merge(&joint);
        total
    }

    /// The lost rows of `score`, by [`LOSSES`].
    fn losses(&self, score: usize) -> [Rows; LOSSES.len()] {
        let Lost { in_reference_block, no_allele_pair, several_alleles } = self.lost[score];
        let Unusable { unplaced, no_other_allele, joint } = self.unusable[score];
        let elsewhere = [in_reference_block, no_allele_pair, several_alleles, self.strands[score].open, no_other_allele];
        let mut known = self.matched[score];
        elsewhere.iter().for_each(|rows| known.merge(rows));
        let count = self.all[score].count.saturating_sub(known.count);
        let weight = if count > 0 { (self.all[score].weight - known.weight).max(0.0) } else { 0.0 };
        let [block, pair, several, strand, other] = elsewhere;
        [Rows { count, weight }, block, pair, several, strand, other, unplaced, joint]
    }

    /// The share of `score`'s absolute weight that its lost rows hold. The two sums round
    /// apart, so the counts say when it is nothing or all.
    fn lost_share(&self, score: usize) -> f64 {
        let (total, matched) = (self.total(score), self.matched[score]);
        if matched.count == total.count {
            0.0
        } else if matched.count == 0 {
            1.0
        } else if total.weight == 0.0 {
            0.0
        } else {
            (1.0 - matched.weight / total.weight).clamp(0.0, 1.0)
        }
    }

    /// The rows of `score` that name a variant which another of its rows names too.
    fn same_variant(&self, score: usize) -> u64 {
        self.matched[score].count.saturating_sub(self.variants[score].into())
    }

    /// Whether `score` loses more than half of its rows or of its weight.
    fn loses_most(&self, score: usize) -> bool {
        2 * self.matched[score].count < self.total(score).count || self.lost_share(score) > 0.5
    }

    /// Writes the account of the scores `names` to `path`, and prints that of the scores that lose the largest
    /// shares. The unmatched rows are `listed` already where `--unmatched-report` asked for them.
    pub fn report(&self, path: &Path, names: &[String], listed: bool) -> io::Result<()> {
        crate::output::write_atomically(path, |writer| {
            write!(writer, "#score\trows_matched\trows_unmatched\tunmatched_weight_share\trows_turned\trows_same_variant")?;
            LOSSES.iter().try_for_each(|(reason, ..)| write!(writer, "\trows_{reason}"))?;
            write!(writer, "\tweight_lost_by_adapt")?;
            for (score, name) in names.iter().enumerate() {
                let (matched, turned) = (self.matched[score].count, self.strands[score].turned);
                let (unmatched, share) = (self.total(score).count - matched, self.lost_share(score));
                write!(writer, "\n{name}\t{matched}\t{unmatched}\t{share:.6}\t{turned}\t{}", self.same_variant(score))?;
                self.losses(score).iter().try_for_each(|rows| write!(writer, "\t{}", rows.count))?;
                match self.lost_before[score] {
                    Some(share) => write!(writer, "\t{share:.4}")?,
                    None => write!(writer, "\tNA")?,
                }
            }
            writeln!(writer)
        })?;
        for line in self.account(names, listed) {
            eprintln!("> {line}");
        }
        eprintln!("> How many rows of each score count, and why others are lost: {}", path.display());
        Ok(())
    }

    /// What a run says of the rows that count and of those that are lost.
    fn account(&self, names: &[String], listed: bool) -> Vec<String> {
        let lost = |score: usize| self.total(score).count - self.matched[score].count;
        let mut losing: Vec<usize> = (0..names.len()).filter(|&score| lost(score) > 0).collect();
        losing.sort_by(|&a, &b| self.lost_share(b).total_cmp(&self.lost_share(a)).then(lost(b).cmp(&lost(a))));
        let mut lines = Vec::new();
        // One score is told of whatever it loses.
        let told = if names.len() == 1 { vec![0] } else { losing.iter().take(PRINTED).copied().collect() };
        for &score in &told {
            self.account_of(score, &names[score], &mut lines);
        }
        if names.len() > 1 {
            let more = losing.len() - told.len();
            if more > 0 {
                lines.push(format!("{more} more score(s) lose rows."));
            }
            if losing.len() < names.len() {
                lines.push(format!("{} score(s) lose no row.", names.len() - losing.len()));
            }
            let most = losing.iter().filter(|&&score| self.loses_most(score)).count();
            if most > 0 {
                lines.push(format!("Warning: {most} of the {} scores lose more than half of their rows or weight.", names.len()));
            }
            let having = |rows: &dyn Fn(usize) -> u64| (0..names.len()).filter(|&score| rows(score) > 0).count();
            let (turned, same) = (having(&|score| self.strands[score].turned), having(&|score| self.same_variant(score)));
            if turned + same > 0 {
                lines.push(format!("{turned} score(s) have rows that were on the other strand and were turned, and {same} have several rows for one variant."));
            }
        }
        let made = self.lost_before.iter().flatten().count();
        if names.len() > 1 && made > 0 {
            lines.push(format!("gnomon adapt made {made} of the scores. The column weight_lost_by_adapt says what they had lost before."));
        }
        if losing.is_empty() {
            return lines;
        }
        lines.push("Compare these scores only with those of people whose genotypes lose the same rows.".to_string());
        for (place, (_, _, help)) in LOSSES.iter().enumerate().filter(|(_, (_, _, help))| !help.is_empty()) {
            if losing.iter().any(|&score| self.losses(score)[place].count > 0) {
                lines.push(help.to_string());
            }
        }
        if !listed {
            lines.push("--unmatched-report PATH lists the lost rows, with the alleles that the genotypes have there.".to_string());
        }
        lines
    }

    /// Adds to `lines` how many rows of `score` count, and what became of the others.
    fn account_of(&self, score: usize, name: &str, lines: &mut Vec<String>) {
        let rows = |count: u64| if count == 1 { "1 row".to_string() } else { format!("{count} rows") };
        let (total, matched, share) = (self.total(score), self.matched[score].count, self.lost_share(score));
        let warning = if self.loses_most(score) { "Warning: " } else { "" };
        let lost = total.count - matched;
        lines.push(match (matched, lost) {
            (0, 0) => format!("Score '{name}' has no rows to count."),
            (_, 0) => format!("Score '{name}': all of its rows count ({matched})."),
            (0, _) => format!("{warning}Score '{name}': none of its rows count ({lost}), and it is 0 for everybody."),
            _ => format!(
                "{warning}Score '{name}': {matched} of its {} rows count. Lost: {} with {} of its absolute weight.",
                total.count,
                rows(lost),
                percent(share)
            ),
        });
        for (Rows { count, weight }, (_, reason, _)) in self.losses(score).iter().zip(LOSSES).filter(|(rows, _)| rows.count > 0) {
            let share = if total.weight > 0.0 { weight / total.weight } else { 0.0 };
            lines.push(format!("  {} ({}): {reason}", rows(*count), percent(share)));
        }
        if let Some(share) = self.lost_before[score] {
            lines.push(format!("  gnomon adapt made this score, and {} of the original's weight was lost before", percent(share)));
        }
        let turned = self.strands[score].turned;
        if turned > 0 {
            lines.push(format!("  {} on the other strand: turned, and counted", rows(turned)));
        }
        let same = self.same_variant(score);
        if same > 0 {
            lines.push(format!("  {} naming a variant that another row names: the weights add up, which is wrong if a row is a repeat", rows(same)));
        }
    }
}

/// A share as a percentage. One that is not nothing or all does not read as if it were.
fn percent(share: f64) -> String {
    let percent = 100.0 * share;
    if percent > 0.0 && percent < 0.05 {
        "less than 0.1%".to_string()
    } else if percent < 100.0 && percent >= 99.95 {
        "more than 99.9%".to_string()
    } else {
        format!("{percent:.1}%")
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

    fn rows(weights: &[f64]) -> Rows {
        let mut rows = Rows::default();
        weights.iter().for_each(|&weight| rows.add(weight));
        rows
    }

    /// A score of `all` rows, of which `matched` count, each for a variant of its own.
    fn of_one(all: &[f64], matched: &[f64]) -> Coverage {
        Coverage {
            variants: vec![matched.len() as u32],
            all: vec![rows(all)],
            matched: vec![rows(matched)],
            strands: vec![Strands::default()],
            lost: vec![Lost::default()],
            unusable: vec![Unusable::default()],
            lost_before: vec![None],
        }
    }

    #[test]
    fn a_score_that_loses_no_row_or_every_row_loses_no_weight_or_all_of_it() {
        let share = |all: &[f64], matched: &[f64]| of_one(all, matched).lost_share(0);
        // These three weights sum to another f64 in the other order.
        assert_eq!(share(&[0.1, 0.2, 0.3], &[0.3, 0.2, 0.1]), 0.0);
        assert_eq!(share(&[0.1, 0.2, 0.3], &[]), 1.0);
        assert_eq!(share(&[0.0, 0.0], &[0.0]), 0.0);
        assert_eq!(share(&[-3.0, 1.0], &[1.0]), 0.75);
        assert_eq!(share(&[], &[]), 0.0);
        assert_eq!([0.0, 0.0004, 0.0005, 0.123, 0.9996, 1.0].map(percent), [
            "0.0%", "less than 0.1%", "0.1%", "12.3%", "more than 99.9%", "100.0%"
        ]);
    }

    /// Every row is counted or lost for one reason, and the run says which, and what helps.
    #[test]
    fn a_run_says_how_much_of_a_score_is_lost_and_why() {
        let names = ["S".to_string()];
        let whole = of_one(&[1.0, 2.0], &[1.0, 2.0]);
        assert_eq!(whole.account(&names, false), ["Score 'S': all of its rows count (2)."]);

        let mut some = of_one(&[10.0, 10.0, 10.0, 5.0, 4.0, 3.0, 2.0, 1.0], &[10.0, 10.0, 10.0]);
        some.variants = vec![2];
        some.strands[0] = Strands { turned: 1, open: rows(&[3.0]), ..Strands::default() };
        some.lost[0] = Lost { no_allele_pair: rows(&[4.0]), ..Lost::default() };
        some.unusable[0] = Unusable { unplaced: rows(&[5.0]), no_other_allele: rows(&[2.0]), joint: Rows::default() };
        assert_eq!(some.losses(0).map(|rows| rows.count), [2, 0, 1, 0, 1, 1, 1, 0]);
        let told = [
            "Score 'S': 3 of its 9 rows count. Lost: 6 rows with 40.0% of its absolute weight.",
            "  2 rows (12.0%): the genotypes have no variant at the position",
            "  1 row (8.0%): the genotypes have other alleles at the position",
            "  1 row (6.0%): nothing shows which strand the row is on",
            "  1 row (4.0%): the other allele is N",
            "  1 row (10.0%): the score file gives no position, allele or weight that can be read",
            "  1 row on the other strand: turned, and counted",
            "  1 row naming a variant that another row names: the weights add up, which is wrong if a row is a repeat",
        ];
        let said = some.account(&names, true);
        assert_eq!(said[0], format!("Warning: {}", told[0]));
        assert_eq!(said[1..8], told[1..]);
        assert_eq!((said.len(), said[9].contains("gnomon adapt")), (10, true), "{said:?}");
        some.lost_before = vec![Some(0.05)];
        let said = some.account(&names, false);
        assert_eq!(said[6], "  gnomon adapt made this score, and 5.0% of the original's weight was lost before");
        assert!(said[11].starts_with("--unmatched-report PATH"), "{said:?}");

        // Of several scores, those that lose most are told of, and the others counted.
        let both = Coverage {
            variants: vec![1, 2],
            all: vec![rows(&[1.0, 1.0]); 2],
            matched: vec![rows(&[1.0]), rows(&[1.0, 1.0])],
            strands: vec![Strands::default(); 2],
            lost: vec![Lost::default(); 2],
            unusable: vec![Unusable::default(); 2],
            lost_before: vec![None; 2],
        };
        let said = both.account(&["HALF".to_string(), "WHOLE".to_string()], true);
        assert_eq!(said[..3], [
            "Score 'HALF': 1 of its 2 rows count. Lost: 1 row with 50.0% of its absolute weight.",
            "  1 row (50.0%): the genotypes have no variant at the position",
            "1 score(s) lose no row.",
        ]);
    }

    /// PGS000041 of the PGS Catalog has 1,138 rows that show they are as written, and 912 that seem to be on
    /// the other strand.
    #[test]
    fn the_rows_that_show_their_strand_tell_that_of_the_others() {
        for (written, other, strand) in [
            (0, 0, Strand::Unshown),
            (1, 0, Strand::Written),
            (1_000, 3, Strand::Written),
            (74, 25, Strand::Written),
            (74, 26, Strand::Unknown),
            (1_138, 912, Strand::Unknown),
            (0, 1, Strand::Unknown),
            (0, 3, Strand::Other),
            (3, 1_000, Strand::Other),
        ] {
            assert_eq!(Strands { written, other, ..Strands::default() }.strand(), strand, "{written} {other}");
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
