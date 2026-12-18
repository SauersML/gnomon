//! `gnomon adapt`: a score for genotypes that lack some of its variants.
//!
//! A chip or an imputation panel lacks variants that a score has weights for. They still show in what lies
//! near them, since people with one allele of a variant mostly share the alleles around it. So a missing
//! variant's weight moves to its neighbours, by the coefficients of its regression on them in a reference
//! panel of whole genomes. The genotypes themselves are not needed, only the list of their variants. The
//! coefficients go into a table, and that is all the changed scores are made from.
//!
//! Two variants also go together because both are commoner in one population than in another, however far
//! apart they lie. That says nothing of the people within a population, so every population's mean is
//! taken out before anything is fitted.
//!
//! The panel's people are split into [`PARTS`] parts, and each part is predicted by a regression on the
//! others. A weight moves only where that comes closer to the variant than leaving it out does, over all
//! ancestry groups together. Asking it of every group leaves many weights behind for a group that hardly has
//! the variant, and the scores of all groups lose by that. What then moves is fitted on everybody. The scores
//! that the report compares are those of the predicted parts, so nobody is in the regression that they judge.

use crate::assembly::SharedSnps;
use crate::calls::{CallSource, Calls, Chrom, Positions, Sample, SiteBatch};
use crate::text::open_text_source;
use crate::output::{prefixed_path, write_atomically};
use crate::pipeline_error::PipelineError;
use crate::score::join::same_snp;
use crate::score::moves::{Alleles, BUILD, BothStrands, COLUMNS, Moves, Sites};
use crate::score::run::{Options, Scored, score};
use crate::score::site::{RowMatch, Site, SiteAllele, UNSEEN};
use crate::score::types::{ScoreFiles, chromosome_label};
use crate::score::unmatched::report_strands;
use crate::score::weights::{Factor, Weight, Weights};
use ahash::AHashMap;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::error::Error;
use std::io::{self, Write as _};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// How far from a missing variant its neighbours may lie.
const WINDOW: u32 = 500_000;
/// The parts of the panel that are each predicted from the others.
const PARTS: usize = 5;
/// How many neighbours a regression chooses among: those with the highest correlations.
const CANDIDATES: usize = 200;
/// How many neighbours a weight moves to at most.
const MOST_NEIGHBORS: usize = 16;
/// The least sum of squares that a variant needs in the people a regression is fitted on: about as many
/// people have its rarer allele.
const LEAST_SQUARES: f32 = 5.0;
/// The same for an ancestry group whose correlation the report gives.
const LEAST_JUDGED: f64 = 2.0;
/// The share of a variant's squares that its prediction has to stay under to move its weight.
const MOST_MISSED: f64 = 0.98;
/// The fewest people a panel needs.
const LEAST_PEOPLE: usize = 100;
/// The panel's rows that are read at once, and the variants that are held before a round of regressions.
const BATCH_ROWS: usize = 4096;
const HELD: usize = 16_384;
/// The least weight that the table's five decimals can write.
const LEAST_WEIGHT: f64 = 5e-6;

/// Copies of the second allele by PLINK code.
const COPIES: [f64; 4] = [0.0, f64::NAN, 1.0, 2.0];

type Failure = Box<dyn Error + Send + Sync>;

/// Where it comes from what stands for a missing variant.
pub enum Source<'a> {
    /// A table that an earlier run made.
    Table(&'a Path),
    /// A panel of whole genomes, and the table of its people.
    Panel(&'a mut dyn CallSource, &'a Path),
}

/// Writes the scores of `files` for genotypes that have the variants listed in `sites` alone, and gives the
/// path of their directory. With a panel it writes the table too, how well each missing variant is
/// predicted, and how close the scores come.
pub fn adapt(files: &ScoreFiles, sites: &Path, source: Source<'_>, out: &Path) -> Result<PathBuf, Failure> {
    let sites = Sites::read(sites)?;
    let weights = Weights::read(files, false)?;
    let held = weights.at_once()?;
    let build = files.genome_build.map(|(build, _)| build.to_string()).or_else(|| weights.stated_build());
    let made = prefixed_path(out, "moves.tsv");
    let mut strands = BothStrands::new(&weights);
    let (table, of_scores) = match source {
        Source::Table(table) => {
            let table = Moves::read(table)?;
            strands.settle(&table.strands(held, &strands, &sites));
            let of_scores = table.strands(held, &strands, &sites);
            (table, of_scores)
        }
        Source::Panel(panel, populations) => {
            let people = People::read(populations, panel.samples())?;
            let scored = score(panel, files, &Options::default())?;
            strands.settle(&scored.coverage.strands);
            let mut fit = Fit::new(&weights, held, &strands, &sites, &people);
            let wanted = fit.wanted();
            let budget = BATCH_ROWS * panel.samples().len().div_ceil(4);
            panel.for_each_batch(Some(&wanted), budget, &mut |batch| fit.visit(&batch))?;
            fit.settle(u32::MAX);
            if fit.snps.one_build() == Some(false) {
                return Err(format!(
                    "The panel and the listed variants are on different genome builds: at {} positions where both have a SNP, {} have the same two alleles.",
                    fit.snps.same + fit.snps.other,
                    fit.snps.same
                )
                .into());
            }
            // The files of a folder come in the order of their names, the table in that of the genome.
            fit.table.sort_by_key(|(key, _)| *key);
            write_atomically(&made, |writer| {
                if let Some(build) = &build {
                    writeln!(writer, "{BUILD}{build}")?;
                }
                writeln!(writer, "{COLUMNS}")?;
                fit.table.iter().try_for_each(|(_, line)| writeln!(writer, "{line}"))
            })?;
            fit.write_missing(&prefixed_path(out, "missing.tsv"))?;
            fit.write_comparison(&prefixed_path(out, "adapted.tsv"), &scored)?;
            (Moves::read(&made)?, scored.coverage.strands)
        }
    };
    let scores = weights.names.iter().zip(&weights.rows).zip(&of_scores);
    report_strands(scores.map(|((name, rows), strands)| (name, rows, strands)));
    let directory = prefixed_path(out, "scores");
    table.write_scores(&weights, held, &strands, &sites, build, &directory)?;
    Ok(directory)
}

/// A number of the reports with so many decimals; what rounds to zero has no sign.
fn rounded(value: f64, decimals: usize) -> String {
    let scale = 10f64.powi(decimals as i32);
    format!("{:.decimals$}", (value * scale).round() / scale + 0.0)
}

/// The people of the panel who have a population and no parent in it, part by part.
struct People {
    /// Each one's place among the calls of a row.
    places: Vec<usize>,
    /// The number of each one's population and ancestry group.
    population: Vec<usize>,
    group: Vec<usize>,
    /// Where each part lies among them.
    parts: Vec<Range<usize>>,
    populations: usize,
    /// The names of the ancestry groups.
    groups: Vec<String>,
}

impl People {
    /// Reads a `.psam`, or another table with a header, whose columns name each person's population and
    /// ancestry group, and may name the parents. A child's chromosomes are those of its parents, who would
    /// be judged by a regression on themselves.
    fn read(path: &Path, samples: &[Sample]) -> Result<Self, String> {
        let failed = |problem: String| format!("'{}': {problem}", path.display());
        let mut text = open_text_source(path).map_err(|err| failed(err.to_string()))?;
        let mut header: Option<(bool, Vec<String>)> = None;
        let place: AHashMap<&str, usize> = samples.iter().map(|sample| &*sample.iid).zip(0..).collect();
        // Each one's population as the names of its group and its own.
        let mut listed: Vec<Option<(String, String)>> = vec![None; samples.len()];
        while let Some(line) = text.next_line().map_err(|err| failed(err.to_string()))? {
            let line = String::from_utf8_lossy(line);
            let line = line.trim_end();
            if line.is_empty() || line.starts_with("##") {
                continue;
            }
            let split = |tabs: bool| -> Vec<&str> {
                if tabs { line.split('\t').map(str::trim).collect() } else { line.split_whitespace().collect() }
            };
            let Some((tabs, names)) = &header else {
                let tabs = line.contains('\t');
                let names = split(tabs).iter().map(|name| name.trim_start_matches('#').to_ascii_lowercase()).collect();
                header = Some((tabs, names));
                continue;
            };
            let fields = split(*tabs);
            let field = |wanted: &[&str]| {
                let column = names.iter().position(|name| wanted.contains(&name.as_str()))?;
                fields.get(column).copied()
            };
            let (Some(iid), Some(population), Some(group)) = (
                field(&["iid", "sample", "sampleid"]),
                field(&["population", "pop"]),
                field(&["superpop", "super_pop", "superpopulation"]),
            ) else {
                return Err(failed("it needs the columns IID, Population and SuperPop, with a value in each row".to_string()));
            };
            let Some(&person) = place.get(iid) else { continue };
            let parents = [field(&["pat", "fatherid"]), field(&["mat", "motherid"])];
            let child = parents.into_iter().flatten().any(|parent| place.contains_key(parent));
            if !child && ![population, group].iter().any(|name| matches!(*name, "" | "NA" | ".")) {
                listed[person] = Some((group.to_string(), population.to_string()));
            }
        }
        let names: BTreeSet<&(String, String)> = listed.iter().flatten().collect();
        let names: Vec<&(String, String)> = names.into_iter().collect();
        let groups: BTreeSet<&String> = names.iter().map(|(group, _)| group).collect();
        let groups: Vec<String> = groups.into_iter().cloned().collect();

        let mut people: Vec<(usize, usize)> = listed
            .iter()
            .enumerate()
            .filter_map(|(person, name)| Some((names.binary_search(&name.as_ref()?).expect("a listed name"), person)))
            .collect();
        if people.len() < LEAST_PEOPLE {
            return Err(failed(format!(
                "it gives {} of the panel's {} people a population and no parent in the panel, and {LEAST_PEOPLE} are needed",
                people.len(),
                samples.len()
            )));
        }
        // They go round the parts, one population after another, so each part has some of every one.
        people.sort_unstable();
        let mut people: Vec<(usize, usize, usize)> =
            people.into_iter().enumerate().map(|(at, (population, person))| (at % PARTS, person, population)).collect();
        people.sort_unstable();
        let start = |part: usize| people.partition_point(|&(of, ..)| of < part);
        Ok(Self {
            parts: (0..PARTS).map(|part| start(part)..start(part + 1)).collect(),
            places: people.iter().map(|&(_, person, _)| person).collect(),
            population: people.iter().map(|&(.., population)| population).collect(),
            group: people
                .iter()
                .map(|&(.., population)| groups.binary_search(&names[population].0).expect("a listed group"))
                .collect(),
            populations: names.len(),
            groups,
        })
    }

    fn len(&self) -> usize {
        self.places.len()
    }

    /// Everybody's copies of a row's second allele, NaN for a missing call.
    fn copies(&self, calls: &[u8]) -> Vec<f64> {
        self.places.iter().map(|&place| COPIES[usize::from(calls[place / 4] >> (2 * (place % 4)) & 3)]).collect()
    }

    /// Takes each population's mean out of `values`, a missing one being at the mean, and gives the means.
    fn center(&self, values: &mut [f64]) -> Vec<f64> {
        let mut sums = vec![(0.0, 0.0); self.populations];
        for (value, &population) in values.iter().zip(&self.population).filter(|(value, _)| !value.is_nan()) {
            sums[population].0 += value;
            sums[population].1 += 1.0;
        }
        let means: Vec<f64> = sums.iter().map(|&(sum, count)| sum / f64::max(count, 1.0)).collect();
        for (value, &population) in values.iter_mut().zip(&self.population) {
            *value = if value.is_nan() { 0.0 } else { *value - means[population] };
        }
        means
    }

    /// The sums of `values` over each ancestry group.
    fn by_group(&self, values: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut sums = vec![0.0; self.groups.len()];
        values.zip(&self.group).for_each(|(value, &group)| sums[group] += value);
        sums
    }

    /// The correlation of `a` with `b` within each ancestry group, both without the populations' means.
    fn correlations(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let products = |a: &[f64], b: &[f64]| self.by_group(a.iter().zip(b).map(|(a, b)| a * b));
        let (both, of_a, of_b) = (products(a, b), products(a, a), products(b, b));
        (0..self.groups.len()).map(|group| both[group] / (of_a[group] * of_b[group]).sqrt()).collect()
    }
}

/// The allele of the panel's site that a score row counts.
#[derive(Clone, Copy)]
struct Place {
    variant: usize,
    /// Whether it is the variant's REF, and whether that is what all the site's ALTs leave.
    reference: bool,
    whole_site: bool,
}

impl Place {
    fn of(site: &Site<'_>, allele: SiteAllele) -> Self {
        Self {
            variant: allele.variant(),
            reference: matches!(allele, SiteAllele::Reference(_)),
            whole_site: site.reads_whole_site(allele),
        }
    }
}

/// What becomes of a weight.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fate {
    /// It stays where it is: the genotypes have its variant.
    Stays,
    /// Its alleles do not show which strand they are on, and its score's is unknown.
    StrandUnknown,
    /// The panel does not have the variant either.
    NotInPanel,
    /// Its neighbours do not predict it.
    NotPredicted,
    Moved,
}

/// A variant that the genotypes and the panel have.
struct Neighbor {
    position: u32,
    /// Its REF and ALT as the list writes them. The doses count the ALT.
    alleles: (Box<str>, Box<str>),
    means: Vec<f64>,
    /// The sum of the squares of its doses in each part.
    squares: [f32; PARTS],
}

/// A missing variant that the panel has.
struct Target<'a> {
    position: u32,
    /// The allele pairs by which score rows name it, on the panel's strand, and for each 1 if its first allele
    /// is the one the doses count, and -1 if it is the other. None where the doses are 1 for two different
    /// alleles and 0 for two alike: a neighbour's copies do not say that.
    names: Vec<(Alleles<'a>, f64)>,
    doses: Vec<f32>,
    means: Vec<f64>,
    squares: [f32; PARTS],
    /// The places of its weights, and what each adds for one of the doses.
    weights: Vec<(usize, f64)>,
}

/// What one position of the panel holds.
#[derive(Default)]
struct Read<'a> {
    /// The neighbours, with their doses.
    neighbors: Vec<(Neighbor, Vec<f32>)>,
    targets: Vec<Target<'a>>,
    /// The places of the weights whose strand is unknown.
    open: Vec<usize>,
    /// Whether it has a SNP that is listed there.
    same_snp: Option<bool>,
}

/// What a missing variant's neighbours say of it.
#[derive(Default)]
struct Prediction {
    /// How the predicted doses go with its own in each ancestry group that has it.
    correlations: Vec<Option<f64>>,
    moves: bool,
    /// The neighbours, by their places among those held, and their coefficients.
    onto: Vec<(usize, f64)>,
    /// The dose where none of the neighbours' alleles is, over everybody.
    constant: f64,
    /// How far each person's dose is from the one predicted without them.
    errors: Vec<f32>,
}

/// The regressions of all missing variants, as the panel is read.
struct Fit<'a> {
    weights: &'a Weights,
    held: &'a [Weight],
    /// What becomes of each of the weights held.
    fates: Vec<Fate>,
    strands: &'a BothStrands<'a>,
    sites: &'a Sites,
    people: &'a People,
    /// The chromosome that is read, and what of it is still needed: the doses lie one neighbour after another.
    chromosome: u8,
    neighbors: Vec<Neighbor>,
    doses: Vec<f32>,
    targets: Vec<Target<'a>>,
    /// How many variants to hold before the next regressions.
    most: usize,
    snps: SharedSnps,
    /// The rows of the table of neighbours.
    table: Vec<((u8, u32), String)>,
    /// How many missing variants moved, and the report's line on each.
    moved: usize,
    lines: Vec<((u8, u32), String)>,
    /// For each score, what each person's lacks without the missing variants, and with their neighbours.
    without: Vec<Vec<f64>>,
    with: Vec<Vec<f64>>,
}

impl<'a> Fit<'a> {
    fn new(
        weights: &'a Weights,
        held: &'a [Weight],
        strands: &'a BothStrands<'a>,
        sites: &'a Sites,
        people: &'a People,
    ) -> Self {
        let fates = held.par_iter().map(|weight| match sites.find_row(weight, strands) {
            Ok(_) => Fate::Stays,
            Err(RowMatch::EitherStrand) => Fate::StrandUnknown,
            Err(_) => Fate::NotInPanel,
        });
        let nothing = vec![vec![0.0; people.len()]; weights.names.len()];
        Self {
            weights,
            held,
            fates: fates.collect(),
            strands,
            sites,
            people,
            chromosome: 0,
            neighbors: Vec::new(),
            doses: Vec::new(),
            targets: Vec::new(),
            most: HELD,
            snps: SharedSnps::default(),
            table: Vec::new(),
            moved: 0,
            lines: Vec::new(),
            without: nothing.clone(),
            with: nothing,
        }
    }

    /// Where to read the panel: at the missing variants and at the listed ones near them.
    fn wanted(&self) -> Positions {
        let fates = self.held.iter().zip(&self.fates);
        let mut missing: Vec<(u8, u32)> =
            fates.filter(|(_, fate)| **fate == Fate::NotInPanel).map(|(weight, _)| weight.key()).collect();
        missing.dedup();
        let mut wanted = missing.clone();
        for of_chromosome in missing.chunk_by(|a, b| a.0 == b.0) {
            let chromosome = of_chromosome[0].0;
            let mut next = 0;
            for &position in self.sites.positions(chromosome) {
                next += of_chromosome[next..].iter().take_while(|(_, at)| at.saturating_add(WINDOW) < position).count();
                if of_chromosome.get(next).is_some_and(|(_, at)| *at <= position.saturating_add(WINDOW)) {
                    wanted.push((chromosome, position));
                }
            }
        }
        wanted.into_iter().map(|(chromosome, position)| (Chrom::Number(chromosome), position)).collect()
    }

    /// Takes in the next rows of the panel.
    fn visit(&mut self, batch: &SiteBatch<'_>) -> Result<(), PipelineError> {
        let Some(chromosome) = batch.chrom.number() else {
            return Ok(());
        };
        if chromosome != self.chromosome {
            self.settle(u32::MAX);
            self.chromosome = chromosome;
        }
        let mut sites: Vec<Range<usize>> = Vec::new();
        for of_site in batch.pos.chunk_by(|a, b| a == b) {
            let start = sites.last().map_or(0, |last| last.end);
            sites.push(start..start + of_site.len());
        }
        let read: Vec<_> = sites.into_par_iter().map(|rows| self.read_site(batch, rows)).collect();
        for Read { neighbors, targets, open, same_snp } in read {
            for (neighbor, doses) in neighbors {
                self.neighbors.push(neighbor);
                self.doses.extend(doses);
            }
            self.targets.extend(targets);
            open.into_iter().for_each(|index| self.fates[index] = Fate::StrandUnknown);
            same_snp.into_iter().for_each(|same| self.snps.add(same));
        }
        if self.neighbors.len() + self.targets.len() >= self.most
            && let Some(&last) = batch.pos.last()
        {
            self.settle(last);
        }
        Ok(())
    }

    fn read_site(&self, batch: &SiteBatch<'_>, rows: Range<usize>) -> Read<'a> {
        let Calls::Hard { bytes, stride } = &batch.calls else {
            unreachable!("a panel is opened for its hard calls");
        };
        let key = (self.chromosome, batch.pos[rows.start]);
        let declared = batch.declared[rows.clone()].iter().all(|&declared| declared);
        let rows: Vec<usize> = rows
            .filter(|&row| {
                let (first, second) = batch.alleles.get(row);
                first != UNSEEN && second != UNSEEN
            })
            .collect();
        if rows.is_empty() {
            return Read::default();
        }
        let written: Vec<(usize, &str, &str)> = rows
            .iter()
            .map(|&row| {
                let (first, second) = batch.alleles.get(row);
                (batch.record[row] as usize, first, second)
            })
            .collect();
        let site = Site::new(&written, declared);
        // Everybody's copies of a variant's ALT.
        let alternate = |variant: usize| -> Vec<f64> {
            let row = site.row_variants().iter().position(|&of_row| of_row == variant).expect("a variant has a row");
            let mut copies = self.people.copies(&bytes[rows[row] * stride..][..*stride]);
            if !site.first_is_reference()[row] {
                copies.iter_mut().for_each(|copies| *copies = 2.0 - *copies);
            }
            copies
        };

        let (mut neighbors, mut shared) = (Vec::new(), None);
        for (number, variant) in site.variants().iter().enumerate() {
            let alleles = (variant.alternate, variant.reference);
            shared = shared.max(same_snp(alleles, self.sites.rows(key).map(|(_, alleles, _)| alleles)));
            let listed = self.sites.find(key, alleles.0, alleles.1).filter(|listed| !listed.whole_site);
            let Some(listed) = listed.filter(|_| site.listed_twice() != Some(number)) else { continue };
            let mut copies = alternate(number);
            if listed.counts_reference {
                copies.iter_mut().for_each(|copies| *copies = 2.0 - *copies);
            }
            let (doses, means, squares) = self.prepared(copies);
            if squares.iter().sum::<f32>() >= LEAST_SQUARES {
                let alleles = (listed.reference.into(), listed.alternate.into());
                neighbors.push((Neighbor { position: key.1, alleles, means, squares }, doses));
            }
        }

        // The REF of a site with several ALTs is one variant, whichever of them a row names beside it.
        let mut targets: Vec<((Option<usize>, bool), Target<'a>)> = Vec::new();
        let mut open = Vec::new();
        let start = self.held.partition_point(|weight| weight.key() < key);
        let here = self.held[start..].iter().take_while(|weight| weight.key() == key);
        for (index, weight) in (start..).zip(here).filter(|(index, _)| self.fates[*index] == Fate::NotInPanel) {
            let (met, alleles) = self.strands.meet(weight, |effect, other| site.scored(effect, other));
            let place = match met {
                RowMatch::Scores(allele) => Place::of(&site, allele),
                RowMatch::EitherStrand => {
                    open.push(index);
                    continue;
                }
                _ => continue,
            };
            let unlike = weight.factor == Factor::Unlike;
            // Two copies less those of the ALT: the two are the same for everybody.
            let sign = if place.reference && !place.whole_site { -1.0 } else { 1.0 };
            let name = (!unlike).then_some((alleles, sign));
            let per_dose = if unlike { 1.0 } else { sign };
            let adds = (index, per_dose * weight.share() * weight.value());
            let what = ((!place.whole_site).then_some(place.variant), unlike);
            if let Some((_, target)) = targets.iter_mut().find(|(held, _)| *held == what) {
                target.weights.push(adds);
                let names = &mut target.names;
                let swapped = (alleles.1, alleles.0);
                if !names.iter().any(|&(named, _)| named == alleles || !place.whole_site && named == swapped) {
                    names.extend(name);
                }
                continue;
            }
            let mut copies = if place.whole_site {
                let mut left = vec![2.0; self.people.len()];
                for number in 0..site.variants().len() {
                    left.iter_mut().zip(alternate(number)).for_each(|(left, copies)| *left -= copies);
                }
                left.iter().map(|&left| if left < 0.0 { f64::NAN } else { left }).collect()
            } else {
                alternate(place.variant)
            };
            if unlike {
                // NaN stays: `f64::min` would drop it.
                copies.iter_mut().filter(|copies| **copies > 1.0).for_each(|copies| *copies = 2.0 - *copies);
            }
            let (doses, means, squares) = self.prepared(copies);
            let names = name.into_iter().collect();
            targets.push((what, Target { position: key.1, names, doses, means, squares, weights: vec![adds] }));
        }
        let targets = targets.into_iter().map(|(_, target)| target).collect();
        Read { neighbors, targets, open, same_snp: shared }
    }

    /// `copies` without the populations' means, those means, and the sum of squares in each part.
    fn prepared(&self, mut copies: Vec<f64>) -> (Vec<f32>, Vec<f64>, [f32; PARTS]) {
        let means = self.people.center(&mut copies);
        let squares = std::array::from_fn(|part| {
            copies[self.people.parts[part].clone()].iter().map(|copies| copies * copies).sum::<f64>() as f32
        });
        (copies.into_iter().map(|copies| copies as f32).collect(), means, squares)
    }

    /// Settles the missing variants whose neighbours have all been read, now that the panel is read up to
    /// the position `reached`, and lets go of the neighbours that no later one can have.
    fn settle(&mut self, reached: u32) {
        let ready = self.targets.partition_point(|target| target.position.saturating_add(WINDOW) <= reached);
        let targets: Vec<Target<'a>> = self.targets.drain(..ready).collect();
        let found: Vec<Prediction> = targets.par_chunks(8).flat_map_iter(|targets| self.predict(targets)).collect();
        self.record(&targets, &found);
        let from = self.targets.first().map_or(reached, |target| target.position).saturating_sub(WINDOW);
        let passed = self.neighbors.partition_point(|neighbor| neighbor.position < from);
        self.neighbors.drain(..passed);
        self.doses.drain(..passed * self.people.len());
        self.most = HELD.max(2 * (self.neighbors.len() + self.targets.len()));
    }

    /// Predicts `targets`, which lie close to each other, from their neighbours.
    fn predict(&self, targets: &[Target<'_>]) -> Vec<Prediction> {
        let people = self.people.len();
        let near = |first: u32, last: u32| {
            let start = self.neighbors.partition_point(|neighbor| neighbor.position.saturating_add(WINDOW) < first);
            start..self.neighbors.partition_point(|neighbor| neighbor.position <= last.saturating_add(WINDOW))
        };
        let all = near(targets[0].position, targets[targets.len() - 1].position);
        let doses = &self.doses[all.start * people..all.end * people];
        let doses = MatRef::from_column_major_slice(doses, people, all.len());
        let of_targets: Vec<f32> = targets.iter().flat_map(|target| &target.doses).copied().collect();
        let of_targets = MatRef::from_column_major_slice(&of_targets, people, targets.len());
        let products: Vec<Mat<f32>> = self.people.parts.iter().map(|part| products(doses, of_targets, part)).collect();
        targets
            .iter()
            .enumerate()
            .map(|(number, target)| {
                if target.names.is_empty() {
                    return Prediction::default();
                }
                let window = near(target.position, target.position);
                self.regress(target, window, |part, neighbor| products[part][(neighbor - all.start, number)])
            })
            .collect()
    }

    /// The regressions of `target` on the neighbours in `window`, one without each part and one on
    /// everybody. `product` gives the products of its doses in a part with those of a neighbour.
    fn regress(&self, target: &Target<'_>, window: Range<usize>, product: impl Fn(usize, usize) -> f32) -> Prediction {
        let people = self.people;
        let fitted = |without: usize| (0..PARTS).filter(move |&part| part != without);
        let candidates: Vec<Vec<usize>> = (0..=PARTS)
            .map(|without| {
                if fitted(without).map(|part| target.squares[part]).sum::<f32>() < LEAST_SQUARES {
                    return Vec::new();
                }
                let mut ranked: Vec<(f32, usize)> = window
                    .clone()
                    .filter_map(|neighbor| {
                        let squares: f32 = fitted(without).map(|part| self.neighbors[neighbor].squares[part]).sum();
                        let product: f32 = fitted(without).map(|part| product(part, neighbor)).sum();
                        (squares >= LEAST_SQUARES).then(|| (product * product / squares, neighbor))
                    })
                    .collect();
                if ranked.len() > CANDIDATES {
                    ranked.select_nth_unstable_by(CANDIDATES, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    ranked.truncate(CANDIDATES);
                }
                ranked.into_iter().map(|(_, neighbor)| neighbor).collect()
            })
            .collect();
        let mut chosen = candidates.concat();
        chosen.sort_unstable();
        chosen.dedup();
        let of_neighbor = |neighbor: usize| &self.doses[neighbor * people.len()..][..people.len()];
        let doses: Vec<f32> = chosen.iter().flat_map(|&neighbor| of_neighbor(neighbor)).copied().collect();
        let doses = MatRef::from_column_major_slice(&doses, people.len(), chosen.len());
        let among: Vec<Mat<f32>> = people.parts.iter().map(|part| products(doses, doses, part)).collect();

        let fit = |without: usize| -> Vec<(usize, f64)> {
            let mut candidates = candidates[without].clone();
            candidates.sort_unstable();
            let places: Vec<usize> =
                candidates.iter().map(|neighbor| chosen.binary_search(neighbor).expect("a chosen neighbour")).collect();
            let with_target: Vec<f64> =
                candidates.iter().map(|&neighbor| fitted(without).map(|part| f64::from(product(part, neighbor))).sum()).collect();
            let gram = |a: usize, b: usize| {
                fitted(without).map(|part| f64::from(among[part][(places[a], places[b])])).sum::<f64>()
            };
            pursue(gram, with_target).into_iter().map(|(place, coefficient)| (candidates[place], coefficient)).collect()
        };

        let doses: Vec<f64> = target.doses.iter().map(|&dose| f64::from(dose)).collect();
        let mut predicted = vec![0.0; people.len()];
        // The part of each error that all people of a population share.
        let mut shared: Vec<f64> = people.population.iter().map(|&population| target.means[population]).collect();
        for (without, part) in people.parts.iter().enumerate() {
            for (neighbor, coefficient) in fit(without) {
                let (doses, means) = (of_neighbor(neighbor), &self.neighbors[neighbor].means);
                for person in part.clone() {
                    predicted[person] += coefficient * f64::from(doses[person]);
                    shared[person] -= coefficient * means[people.population[person]];
                }
            }
        }
        let squares = people.by_group(doses.iter().map(|dose| dose * dose));
        let missed = people.by_group(doses.iter().zip(&predicted).map(|(dose, predicted)| (dose - predicted).powi(2)));
        let correlations = people.correlations(&doses, &predicted).into_iter().zip(&squares);
        let correlations =
            correlations.map(|(value, &squares)| Some(value).filter(|value| squares >= LEAST_JUDGED && value.is_finite())).collect();
        if missed.iter().sum::<f64>() >= MOST_MISSED * squares.iter().sum::<f64>() {
            return Prediction { correlations, ..Prediction::default() };
        }
        let onto = fit(PARTS);
        let constant = |&population: &usize| {
            let of_neighbors = onto.iter().map(|&(neighbor, coefficient)| coefficient * self.neighbors[neighbor].means[population]);
            target.means[population] - of_neighbors.sum::<f64>()
        };
        Prediction {
            correlations,
            moves: true,
            constant: people.population.iter().map(constant).sum::<f64>() / people.len() as f64,
            errors: (0..people.len()).map(|person| (doses[person] - predicted[person] + shared[person]) as f32).collect(),
            onto,
        }
    }

    /// Notes what was found for `targets`.
    fn record(&mut self, targets: &[Target<'_>], found: &[Prediction]) {
        // Y and MT have one copy where the calls say two.
        let copies = if matches!(self.chromosome, 24 | 26) { 0.5 } else { 1.0 };
        let chromosome = chromosome_label(self.chromosome);
        let mut adds: Vec<(usize, usize, f64)> = Vec::new();
        for (number, (target, prediction)) in targets.iter().zip(found).enumerate() {
            for &(index, weight) in &target.weights {
                adds.push((self.held[index].column as usize, number, copies * weight));
                self.fates[index] = if prediction.moves { Fate::Moved } else { Fate::NotPredicted };
            }
            self.moved += usize::from(prediction.moves);
            for &((allele, other), sign) in &target.names {
                let key = (self.chromosome, target.position);
                let what = if prediction.moves {
                    let constant = if sign > 0.0 { prediction.constant } else { 2.0 - prediction.constant };
                    format!("moved\t{}\t{}", prediction.onto.len(), rounded(constant, 5))
                } else {
                    "not_predicted\t0\tNA".to_string()
                };
                let line = self.line(key, (allele, other), &what, prediction.correlations.iter().copied());
                self.lines.push((key, line));
                for &(neighbor, coefficient) in &prediction.onto {
                    let Neighbor { position, alleles: (reference, alternate), .. } = &self.neighbors[neighbor];
                    let weight = sign * coefficient;
                    if weight.abs() >= LEAST_WEIGHT {
                        let line = format!(
                            "{chromosome}:{}\t{allele}\t{other}\t{chromosome}:{position}\t{alternate}\t{reference}\t{weight:.5}",
                            target.position
                        );
                        self.table.push((key, line));
                    }
                }
            }
        }
        adds.sort_unstable_by_key(|&(score, number, _)| (score, number));
        let population = &self.people.population;
        self.without.par_iter_mut().zip(&mut self.with).enumerate().for_each(|(score, (without, with))| {
            let start = adds.partition_point(|&(of_score, ..)| of_score < score);
            for &(_, number, weight) in adds[start..].iter().take_while(|&&(of_score, ..)| of_score == score) {
                let (target, prediction) = (&targets[number], &found[number]);
                for (person, (without, with)) in without.iter_mut().zip(&mut *with).enumerate() {
                    let dose = f64::from(target.doses[person]) + target.means[population[person]];
                    *without += weight * dose;
                    *with += weight * if prediction.moves { f64::from(prediction.errors[person]) } else { dose };
                }
            }
        });
    }

    /// The report's line on a missing variant.
    fn line(
        &self,
        (chromosome, position): (u8, u32),
        (allele, other): Alleles<'_>,
        found: &str,
        correlations: impl Iterator<Item = Option<f64>>,
    ) -> String {
        let mut line = format!("{}:{position}\t{allele}\t{other}\t{found}", chromosome_label(chromosome));
        correlations.for_each(|value| line += &value.map_or("\tNA".to_string(), |value| format!("\t{}", rounded(value, 4))));
        line
    }

    /// Writes what became of each missing variant.
    fn write_missing(&mut self, path: &Path) -> io::Result<()> {
        let mut lines = std::mem::take(&mut self.lines);
        let of_fate = |wanted: Fate| {
            let fates = self.held.iter().zip(&self.fates).filter(|(_, fate)| **fate == wanted);
            let mut variants: Vec<((u8, u32), u32)> = fates.map(|(weight, _)| (weight.key(), weight.pair)).collect();
            variants.sort_unstable();
            variants.dedup();
            variants
        };
        let (unknown, open) = (of_fate(Fate::NotInPanel), of_fate(Fate::StrandUnknown));
        eprintln!(
            "> {} variants of the scores moved to their neighbours. Of the other missing ones, {} are not in the panel.",
            self.moved,
            unknown.len()
        );
        let nothing = || std::iter::repeat_n(None::<f64>, self.people.groups.len());
        for (variants, status) in [(unknown, "not_in_panel\t0\tNA"), (open, "strand_unknown\t0\tNA")] {
            for (key, pair) in variants {
                let (allele, other) = &self.weights.pairs().pairs[pair as usize];
                lines.push((key, self.line(key, (allele, other), status, nothing())));
            }
        }
        lines.sort_by_key(|(key, _)| *key);
        write_atomically(path, |writer| {
            write!(writer, "missing_id\tmissing_allele\tmissing_other_allele\tstatus\tneighbors\tconstant")?;
            self.people.groups.iter().try_for_each(|group| write!(writer, "\tcorrelation_{group}"))?;
            writeln!(writer)?;
            lines.iter().try_for_each(|(_, line)| writeln!(writer, "{line}"))
        })
    }

    /// Writes how close each score comes to the one with all variants, in each ancestry group.
    fn write_comparison(&self, path: &Path, scored: &Scored) -> io::Result<()> {
        let scores = self.weights.names.len();
        let (mut missing, mut lost) = (vec![0.0; scores], vec![0.0; scores]);
        for (weight, fate) in self.held.iter().zip(&self.fates) {
            let (score, size) = (weight.column as usize, weight.share() * weight.value().abs());
            missing[score] += if *fate == Fate::Stays { 0.0 } else { size };
            lost[score] += if matches!(fate, Fate::Stays | Fate::Moved) { 0.0 } else { size };
        }
        let people = self.people;
        let sizes = people.by_group(std::iter::repeat_n(1.0, people.len()));
        write_atomically(path, |writer| {
            writeln!(writer, "score\tancestry\tpeople\tweight_missing\tweight_lost\tcorrelation_before\tcorrelation_after\tshift_before\tshift_after")?;
            for (score, name) in self.weights.names.iter().enumerate() {
                let mut full: Vec<f64> = people.places.iter().map(|&place| scored.sum(place, score)).collect();
                let of_all = self.weights.rows[score].weight;
                let share = |weight: f64| if of_all > 0.0 { weight / of_all } else { 0.0 };
                let compared = [&self.without[score], &self.with[score]].map(|lacks| {
                    let mut kept: Vec<f64> = full.iter().zip(lacks).map(|(full, lacks)| full - lacks).collect();
                    people.center(&mut kept);
                    let sums = people.by_group(lacks.iter().map(|lacks| -lacks));
                    let shifts: Vec<f64> = sums.iter().zip(&sizes).map(|(sum, size)| sum / size).collect();
                    // What all groups share moves the score's zero and no one's rank.
                    let common = shifts.iter().sum::<f64>() / shifts.len() as f64;
                    (kept, shifts.into_iter().map(|shift| shift - common).collect::<Vec<f64>>())
                });
                people.center(&mut full);
                let spread = (full.iter().map(|full| full * full).sum::<f64>() / people.len() as f64).sqrt();
                let correlations = compared.each_ref().map(|(kept, _)| people.correlations(kept, &full));
                let shown = |value: f64| if value.is_finite() { rounded(value, 4) } else { "NA".to_string() };
                for (group, ancestry) in people.groups.iter().enumerate() {
                    writeln!(
                        writer,
                        "{name}\t{ancestry}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}",
                        sizes[group],
                        share(missing[score]),
                        share(lost[score]),
                        shown(correlations[0][group]),
                        shown(correlations[1][group]),
                        shown(compared[0].1[group] / spread),
                        shown(compared[1].1[group] / spread)
                    )?;
                }
            }
            Ok(())
        })
    }
}

/// The products of the columns of `a` with those of `b` over the `rows` of a part.
fn products(a: MatRef<'_, f32>, b: MatRef<'_, f32>, rows: &Range<usize>) -> Mat<f32> {
    let mut out = Mat::zeros(a.ncols(), b.ncols());
    let (a, b) = (a.subrows(rows.start, rows.len()), b.subrows(rows.start, rows.len()));
    matmul(out.as_mut(), Accum::Replace, a.transpose(), b, 1.0, Par::Seq);
    out
}

/// Orthogonal matching pursuit. The variable that goes best with what is left joins the regression, all
/// coefficients are fitted anew, and so on, up to [`MOST_NEIGHBORS`]. It needs products alone: `gram` of two
/// variables and `with_target` of each with what is predicted. Gives the chosen ones and their coefficients.
fn pursue(gram: impl Fn(usize, usize) -> f64, mut with_target: Vec<f64>) -> Vec<(usize, f64)> {
    let count = with_target.len();
    let squares: Vec<f64> = (0..count).map(|at| gram(at, at)).collect();
    // What the chosen ones leave of each variable's squares, and each variable along the directions that they add.
    let mut left = squares.clone();
    let mut directions: Vec<Vec<f64>> = Vec::new();
    let (mut chosen, mut along) = (Vec::new(), Vec::new());
    while chosen.len() < MOST_NEIGHBORS {
        let explains = |at: usize| with_target[at] * with_target[at] / squares[at];
        // One that the chosen ones already give adds nothing but noise.
        let open = (0..count).filter(|&at| left[at] > 1e-4 * squares[at]);
        let Some(next) = open.max_by(|&a, &b| explains(a).total_cmp(&explains(b))) else { break };
        let length = left[next].sqrt();
        let direction: Vec<f64> = (0..count)
            .map(|at| {
                let before: f64 = directions.iter().map(|direction| direction[next] * direction[at]).sum();
                (gram(next, at) - before) / length
            })
            .collect();
        let step = with_target[next] / length;
        for at in 0..count {
            with_target[at] -= step * direction[at];
            left[at] -= direction[at] * direction[at];
        }
        chosen.push(next);
        along.push(step);
        directions.push(direction);
    }
    // The chosen ones along the directions are a triangle: the last coefficient first.
    for at in (0..chosen.len()).rev() {
        along[at] /= directions[at][chosen[at]];
        for before in 0..at {
            along[before] -= directions[before][chosen[at]] * along[at];
        }
    }
    chosen.into_iter().zip(along).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A target that is a sum of three variables is found again exactly, with what lies beside them left out,
    /// and a copy of a chosen variable is not chosen too.
    #[test]
    fn pursuit_finds_the_variables_that_make_the_target() {
        let mut state = 7u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 1000) as f64 / 500.0 - 1.0
        };
        let mut columns: Vec<Vec<f64>> = (0..12).map(|_| (0..300).map(|_| random()).collect()).collect();
        columns.push(columns[4].clone());
        let target: Vec<f64> = (0..300).map(|row| 2.0 * columns[1][row] - columns[4][row] + 0.5 * columns[9][row]).collect();
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let with_target = columns.iter().map(|column| product(column, &target)).collect();
        let found = pursue(|a, b| product(&columns[a], &columns[b]), with_target);
        let fitted = |of: &[usize]| found.iter().filter(|(at, _)| of.contains(at)).map(|(_, value)| value).sum::<f64>();
        for (of, expected) in [(&[1][..], 2.0), (&[4, 12], -1.0), (&[9], 0.5)] {
            assert!((fitted(of) - expected).abs() < 1e-9, "{of:?}: {}", fitted(of));
        }
        assert!(found.iter().filter(|(at, _)| [4, 12].contains(at)).count() == 1);
        assert!(found.iter().filter(|(at, _)| ![1, 4, 9, 12].contains(at)).all(|(_, value)| value.abs() < 1e-9));
    }
}
