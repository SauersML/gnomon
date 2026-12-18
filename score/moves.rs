//! What stands for the variants that genotypes lack: the table that `gnomon adapt` makes, and the scores
//! that it changes.
//!
//! A line of the table gives a missing variant, one of its neighbours, and how many copies of the missing
//! allele a copy of the neighbour's stands for. The table belongs to a panel and a list of variants, and
//! serves every score. The SHA-256 of the file is its version: each changed score names it, and
//! `gnomon score` passes it on to the results.

use crate::calls::{SiteBatch, listed_variants};
use crate::output::write_atomically;
use crate::pipeline_error::PipelineError;
use crate::score::site::{BothWays, RowMatch, ScoreStrand, Site, SiteAllele, UNSEEN, add_row, on_other_strand};
use crate::score::types::{chromosome_label, parse_chromosome_label};
use crate::score::unmatched::Strands;
use crate::score::weights::{Factor, LOST_HEADER, MOVES_HEADER, Pairs, Weight, Weights};
use ahash::AHashMap;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;

/// The line above the table's rows.
pub(crate) const COLUMNS: &str =
    "missing_id\tmissing_allele\tmissing_other_allele\tneighbor_id\tneighbor_allele\tneighbor_other_allele\tweight";
/// The comment that says which genome build the table's positions are on.
pub(crate) const BUILD: &str = "#genome_build=";

/// The effect allele and the other allele of a row.
pub(crate) type Alleles<'a> = (&'a str, &'a str);

/// The rows of the scores, as their files have them and on the other strand.
pub(crate) struct BothStrands<'a> {
    pairs: &'a [(Box<str>, Box<str>)],
    /// Those pairs on the other strand, where they are single bases.
    turned: Vec<Option<(Box<str>, Box<str>)>>,
    /// The strand of each score's rows that do not show theirs.
    strands: Vec<ScoreStrand>,
}

impl<'a> BothStrands<'a> {
    /// The rows that do not show their strand are as written until [`Self::settle`] says otherwise.
    pub(crate) fn new(weights: &'a Weights) -> Self {
        let pairs = weights.pairs();
        let turned = pairs.iter().map(|(effect, other)| on_other_strand(effect, other)).collect();
        Self { pairs, turned, strands: weights.strands() }
    }

    /// Settles each score's strand by its rows that show theirs.
    pub(crate) fn settle(&mut self, strands: &[Strands]) {
        self.strands.iter_mut().zip(strands).for_each(|(score, rows)| score.strand = rows.strand());
    }

    /// The alleles of a weight's row, as written and on the other strand.
    fn alleles(&self, weight: &Weight) -> (Alleles<'_>, Option<Alleles<'_>>) {
        let (effect, other) = &self.pairs[weight.pair as usize];
        let turned = self.turned[weight.pair as usize].as_ref();
        ((&**effect, &**other), turned.map(|(effect, other)| (&**effect, &**other)))
    }

    /// How a weight's row meets what `meets` looks in, as written and on the other strand.
    fn both(&self, weight: &Weight, meets: impl Fn(&str, &str) -> RowMatch) -> BothWays {
        let (written, turned) = self.alleles(weight);
        BothWays::new(written, turned, meets)
    }

    /// How a weight's row meets it on the strand that counts, and its alleles there.
    pub(crate) fn meet(&self, weight: &Weight, meets: impl Fn(&str, &str) -> RowMatch) -> (RowMatch, Alleles<'_>) {
        let both = self.both(weight, meets);
        let met = both.on(self.strands[weight.column as usize]);
        let (written, turned) = self.alleles(weight);
        (met, turned.filter(|_| met != both.written).unwrap_or(written))
    }
}

/// The variants that genotypes have, on each chromosome.
pub(crate) struct Sites(AHashMap<u8, SiteBatch<'static>>);

/// The allele of a listed variant that a score row counts. The alleles are as the list writes them.
#[derive(Clone, Copy)]
pub(crate) struct Listed<'a> {
    pub(crate) reference: &'a str,
    pub(crate) alternate: &'a str,
    /// Whether it is the REF, and whether that is what all ALTs of the site leave.
    pub(crate) counts_reference: bool,
    pub(crate) whole_site: bool,
}

impl Sites {
    pub(crate) fn read(path: &Path) -> Result<Self, PipelineError> {
        let listed = listed_variants(path)?;
        Ok(Self(listed.into_iter().filter_map(|batch| Some((batch.chrom.number()?, batch))).collect()))
    }

    /// The listed positions of a chromosome, in order.
    pub(crate) fn positions(&self, chromosome: u8) -> &[u32] {
        self.0.get(&chromosome).map_or(&[][..], |batch| batch.pos.as_slice())
    }

    /// The rows at a position: the record of each, its alleles, and whether the first is declared the REF.
    pub(crate) fn rows(&self, (chromosome, position): (u8, u32)) -> impl Iterator<Item = (usize, (&str, &str), bool)> {
        self.0.get(&chromosome).into_iter().flat_map(move |batch| {
            let start = batch.pos.partition_point(|&before| before < position);
            let rows = (start..batch.len()).take_while(move |&row| batch.pos[row] == position);
            rows.map(move |row| (batch.record[row] as usize, batch.alleles.get(row), batch.declared[row]))
        })
    }

    /// The site at `key`, as it is read for a row that may name any of `pairs`.
    fn site<'s>(&'s self, key: (u8, u32), pairs: impl Iterator<Item = Alleles<'s>> + Clone) -> Option<Site<'s>> {
        let (mut written, mut all_declared) = (Vec::new(), true);
        for (record, alleles, declared) in self.rows(key) {
            add_row(&mut written, record, alleles, pairs.clone());
            all_declared &= declared;
        }
        (!written.is_empty()).then(|| Site::new(&written, all_declared))
    }

    /// The same for the row of a weight.
    fn site_of<'s>(&'s self, weight: &Weight, rows: &'s BothStrands<'_>) -> Option<Site<'s>> {
        let (written, turned) = rows.alleles(weight);
        self.site(weight.key(), std::iter::once(written).chain(turned))
    }

    /// The listed allele that is `effect` beside `other` at `key`.
    pub(crate) fn find<'s>(&'s self, key: (u8, u32), effect: &'s str, other: &'s str) -> Option<Listed<'s>> {
        let site = self.site(key, std::iter::once((effect, other)))?;
        match site.scored(effect, other) {
            RowMatch::Scores(allele) => Some(Listed::of(&site, allele)),
            _ => None,
        }
    }

    /// What `gnomon score` counts for the row of a weight, or why it counts nothing.
    pub(crate) fn find_row<'s>(&'s self, weight: &Weight, rows: &'s BothStrands<'_>) -> Result<Listed<'s>, RowMatch> {
        let site = self.site_of(weight, rows).ok_or(RowMatch::NoVariant)?;
        match rows.meet(weight, |effect, other| site.scored(effect, other)).0 {
            RowMatch::Scores(allele) => Ok(Listed::of(&site, allele)),
            met => Err(met),
        }
    }
}

impl<'a> Listed<'a> {
    fn of(site: &Site<'a>, allele: SiteAllele) -> Self {
        let (reference, alternate) = site.variants()[allele.variant()].written;
        Self {
            reference,
            alternate,
            counts_reference: matches!(allele, SiteAllele::Reference(_)),
            whole_site: site.reads_whole_site(allele),
        }
    }
}

/// The table as it is read.
pub(crate) struct Moves {
    sha256: String,
    build: Option<String>,
    pairs: Pairs,
    /// Each missing variant's position and pair of alleles, in order, and where its neighbours lie.
    missing: Vec<(((u8, u32), u32), Range<usize>)>,
    neighbors: Vec<Neighbor>,
}

struct Neighbor {
    key: (u8, u32),
    pair: u32,
    weight: f64,
}

impl Moves {
    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("Could not read '{}': {error}", path.display()))?;
        let mut moves = Self {
            sha256: hex::encode(Sha256::digest(&bytes)),
            build: None,
            pairs: Pairs::default(),
            missing: Vec::new(),
            neighbors: Vec::new(),
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| format!("'{}' is not UTF-8 text.", path.display()))?;
        let mut lines = (1..).zip(text.lines());
        loop {
            match lines.next() {
                Some((_, COLUMNS)) => break,
                Some((_, line)) if line.starts_with('#') => {
                    moves.build = line.strip_prefix(BUILD).map(str::to_string).or(moves.build);
                }
                _ => {
                    return Err(format!(
                        "'{}' is not a table that gnomon adapt made: its columns are {}.",
                        path.display(),
                        COLUMNS.replace('\t', ", ")
                    ));
                }
            }
        }
        for (number, line) in lines {
            moves.add(line).ok_or_else(|| {
                format!("'{}' line {number}: not a missing variant, a neighbour and a weight.", path.display())
            })?;
        }
        moves.missing.sort_unstable_by_key(|(variant, _)| *variant);
        if let Some(twice) = moves.missing.windows(2).find(|two| two[0].0 == two[1].0) {
            let ((chromosome, position), _) = twice[0].0;
            return Err(format!(
                "'{}' has a missing variant at {}:{position} in two places.",
                path.display(),
                chromosome_label(chromosome)
            ));
        }
        Ok(moves)
    }

    fn add(&mut self, line: &str) -> Option<()> {
        let key = |id: &str| {
            let (chromosome, position) = id.split_once(':')?;
            Some((parse_chromosome_label(chromosome).ok()?, position.parse::<u32>().ok()?))
        };
        let fields: Vec<&str> = line.split('\t').collect();
        let &[missing, allele, other, neighbor, its_allele, its_other, weight] = &fields[..] else {
            return None;
        };
        let weight = weight.parse::<f64>().ok().filter(|weight| weight.is_finite())?;
        let missing = (key(missing)?, self.pairs.id(allele, other));
        let at = self.neighbors.len();
        self.neighbors.push(Neighbor { key: key(neighbor)?, pair: self.pairs.id(its_allele, its_other), weight });
        match self.missing.last_mut() {
            Some((last, neighbors)) if *last == missing => neighbors.end += 1,
            _ => self.missing.push((missing, at..at + 1)),
        }
        Some(())
    }

    /// Where the neighbours lie that stand for `effect` beside `other`, and the sign of their weights. A copy
    /// more of one allele is a copy less of the other.
    fn find(&self, key: (u8, u32), effect: &str, other: &str) -> Option<(f64, Range<usize>)> {
        [(1.0, effect, other), (-1.0, other, effect)].into_iter().find_map(|(sign, effect, other)| {
            let pair = self.pairs.find(effect, other)?;
            let at = self.missing.binary_search_by_key(&(key, pair), |(variant, _)| *variant).ok()?;
            Some((sign, self.missing[at].1.clone()))
        })
    }

    /// How a row with `effect` beside `other` meets the missing variants.
    fn meets(&self, key: (u8, u32), effect: &str, other: &str) -> RowMatch {
        match self.find(key, effect, other) {
            Some((sign, _)) if sign > 0.0 => RowMatch::Scores(SiteAllele::Alternate(0)),
            Some(_) => RowMatch::Scores(SiteAllele::Reference(0)),
            None => RowMatch::NoVariant,
        }
    }

    /// For each score, its rows by the strand on which `sites`, or else the table, has their alleles.
    pub(crate) fn strands(&self, held: &[Weight], rows: &BothStrands<'_>, sites: &Sites) -> Vec<Strands> {
        let mut strands = vec![Strands::default(); rows.strands.len()];
        for weight in held.iter().filter(|weight| weight.of_row()) {
            let listed = sites.site_of(weight, rows);
            let listed = listed.map(|site| rows.both(weight, |effect, other| site.scored(effect, other)));
            let (row, whole) = match listed.filter(|row| !row.fits_nowhere()) {
                Some(row) => (row, sites.rows(weight.key()).all(|(_, alleles, _)| alleles.0 != UNSEEN && alleles.1 != UNSEEN)),
                None => (rows.both(weight, |effect, other| self.meets(weight.key(), effect, other)), true),
            };
            let score = weight.column as usize;
            strands[score].add(weight.value(), &row, rows.strands[score], whole);
        }
        strands
    }

    /// Writes each of the scores, for genotypes that have the variants of `sites` alone, to a PGS Catalog
    /// file in `directory`. A weight at another variant moves to the neighbours that stand for it, and is
    /// left out where the table has none or `sites` lacks one of them. So is one whose strand is unknown.
    pub(crate) fn write_scores(
        &self,
        weights: &Weights,
        held: &[Weight],
        strands: &BothStrands<'_>,
        sites: &Sites,
        build: Option<String>,
        directory: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if let Some(name) = weights.names.iter().find(|name| name.contains(['/', '\\'])) {
            return Err(format!("The score name '{name}' cannot name a file: it has a slash.").into());
        }
        if let (Some(of_scores), Some(of_table)) = (&build, &self.build)
            && of_scores != of_table
        {
            return Err(format!("The scores are on {of_scores} and the table on {of_table}.").into());
        }
        let build = build.or_else(|| self.build.clone());
        let neighbors: Vec<Option<Listed<'_>>> = self
            .neighbors
            .par_iter()
            .map(|neighbor| {
                let (effect, other) = &self.pairs.pairs[neighbor.pair as usize];
                sites.find(neighbor.key, effect, other).filter(|listed| !listed.whole_site)
            })
            .collect();
        let mut of_score: Vec<Vec<usize>> = vec![Vec::new(); weights.names.len()];
        for (index, weight) in held.iter().enumerate() {
            of_score[weight.column as usize].push(index);
        }
        let used: Vec<bool> = weights
            .names
            .par_iter()
            .zip(&weights.rows)
            .zip(&of_score)
            .map(|((name, of_all), places)| {
                let (rows, lost) = self.rows(held, places, strands, sites, &neighbors);
                let lost = if of_all.weight > 0.0 { lost / of_all.weight } else { 0.0 };
                write_atomically(&directory.join(format!("{name}.txt")), |writer| {
                    write_score(writer, name, build.as_deref(), &self.sha256, lost, &rows)
                })?;
                Ok(!rows.is_empty())
            })
            .collect::<io::Result<_>>()?;
        if !used.contains(&true) {
            return Err("The list has no variant of the scores, and the table moves none of their weights. Are all of them on the same genome build?".into());
        }
        eprintln!("> {} score(s) written to {} with the table {}", used.len(), directory.display(), self.sha256);
        Ok(())
    }

    /// The rows of the score whose weights are those of `held` at `places`, and the absolute weight that is
    /// in none of them.
    fn rows<'s>(
        &self,
        held: &[Weight],
        places: &[usize],
        strands: &'s BothStrands<'_>,
        sites: &'s Sites,
        neighbors: &[Option<Listed<'s>>],
    ) -> (Vec<Row<'s>>, f64) {
        let mut rows = Vec::with_capacity(places.len());
        let mut lost = 0.0;
        // What the alternate allele of each neighbour gains.
        let mut gains: AHashMap<Variant<'_>, f64> = AHashMap::new();
        for &index in places {
            let weight = &held[index];
            let listed = sites.find_row(weight, strands);
            if let Ok(listed) = listed {
                let counts = match weight.factor {
                    Factor::Copies => Counts::Copies,
                    // Its other half follows it, with the opposite sign if the row is recessive.
                    Factor::HalfCopies if held[index + 1].digits == weight.digits => Counts::Dominant,
                    Factor::HalfCopies => Counts::Recessive,
                    Factor::Unlike => continue,
                };
                // As the score file has it: `value` may differ in the last digit.
                let value: f64 = format!("{}e{}", weight.digits, weight.exponent).parse().expect("a decimal number");
                let variant = (weight.key(), listed.reference, listed.alternate);
                rows.push(Row { variant, reference: listed.counts_reference, whole_site: listed.whole_site, counts, value });
            } else if weight.factor != Factor::Unlike
                && !matches!(listed, Err(RowMatch::EitherStrand))
                && let (RowMatch::Scores(_), (effect, other)) =
                    strands.meet(weight, |effect, other| self.meets(weight.key(), effect, other))
                && let Some((sign, near)) = self.find(weight.key(), effect, other)
                && let Some(listed) = neighbors[near.clone()].iter().copied().collect::<Option<Vec<_>>>()
            {
                for (neighbor, listed) in self.neighbors[near].iter().zip(listed) {
                    let sign = if listed.counts_reference { -sign } else { sign };
                    let gain = sign * weight.share() * weight.value() * neighbor.weight;
                    *gains.entry((neighbor.key, listed.reference, listed.alternate)).or_default() += gain;
                }
            } else {
                lost += weight.share() * weight.value().abs();
            }
        }
        for row in rows.iter_mut().filter(|row| row.counts == Counts::Copies && !row.whole_site) {
            if let Some(gain) = gains.remove(&row.variant) {
                row.value += if row.reference { -gain } else { gain };
            }
        }
        rows.extend(gains.into_iter().map(|(variant, value)| Row {
            variant,
            reference: false,
            whole_site: false,
            counts: Counts::Copies,
            value,
        }));
        rows.sort_by_key(|row| (row.variant, row.reference));
        (rows, lost)
    }
}

/// A listed variant's position, REF and ALT.
type Variant<'a> = ((u8, u32), &'a str, &'a str);

/// How many copies of its effect allele a written row counts.
#[derive(Clone, Copy, PartialEq)]
enum Counts {
    Copies,
    Dominant,
    Recessive,
}

/// A row of a changed score.
struct Row<'a> {
    variant: Variant<'a>,
    /// Whether it counts the REF, and whether that is what all ALTs of the site leave.
    reference: bool,
    whole_site: bool,
    counts: Counts,
    value: f64,
}

fn write_score(
    writer: &mut impl Write,
    name: &str,
    build: Option<&str>,
    table: &str,
    lost: f64,
    rows: &[Row<'_>],
) -> io::Result<()> {
    writeln!(writer, "#pgs_id={name}")?;
    if let Some(build) = build {
        writeln!(writer, "{BUILD}{build}")?;
    }
    writeln!(writer, "#{MOVES_HEADER}={table}")?;
    writeln!(writer, "#{LOST_HEADER}={lost:.4}")?;
    writeln!(writer, "chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\tis_dominant\tis_recessive")?;
    for row in rows {
        let ((chromosome, position), reference, alternate) = row.variant;
        let (effect, other) = if row.reference { (reference, alternate) } else { (alternate, reference) };
        let yes = |counts: Counts| if row.counts == counts { "True" } else { "False" };
        writeln!(
            writer,
            "{}\t{position}\t{effect}\t{other}\t{}\t{}\t{}",
            chromosome_label(chromosome),
            row.value,
            yes(Counts::Dominant),
            yes(Counts::Recessive)
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(rows: &str) -> Result<Moves, String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("moves.tsv");
        std::fs::write(&path, format!("{BUILD}GRCh38\n{COLUMNS}\n{rows}")).expect("written");
        Moves::read(&path)
    }

    #[test]
    fn a_missing_allele_has_the_lines_of_its_own_pair_or_of_the_other_way_round() {
        let moves = read("1:5\tA\tC\t1:3\tG\tT\t0.5\n1:5\tA\tC\t1:9\tG\tA\t-0.25\n1:5\tG\tC\t1:3\tG\tT\t1\nX:7\tT\tC\t23:8\tG\tT\t2\n");
        let moves = moves.expect("a table");
        assert_eq!(moves.build.as_deref(), Some("GRCh38"));
        assert_eq!(moves.sha256.len(), 64);
        for (key, effect, other, found) in [
            ((1, 5), "A", "C", Some((1.0, 0..2))),
            ((1, 5), "C", "A", Some((-1.0, 0..2))),
            ((1, 5), "G", "C", Some((1.0, 2..3))),
            ((1, 5), "A", "G", None),
            ((23, 7), "T", "C", Some((1.0, 3..4))),
            ((1, 7), "T", "C", None),
        ] {
            assert_eq!(moves.find(key, effect, other), found, "{key:?} {effect} {other}");
        }
        assert_eq!(moves.neighbors[3].key, (23, 8));
    }

    #[test]
    fn what_is_not_a_table_fails() {
        for rows in [
            "1:5\tA\tC\t1:3\tG\tT\n",
            "1:5\tA\tC\t1:3\tG\tT\tNaN\n",
            "5\tA\tC\t1:3\tG\tT\t1\n",
            "1:5\tA\tC\t1:3\tG\tT\t1\n1:6\tA\tC\t1:3\tG\tT\t1\n1:5\tA\tC\t1:9\tG\tT\t1\n",
        ] {
            assert!(read(rows).is_err(), "{rows}");
        }
    }
}
