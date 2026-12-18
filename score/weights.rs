//! Score files, read into memory: once, or where their weights would take too much of it, once to count
//! them and once more for each group of chromosomes, whose weights are then held alone.
//!
//! Two layouts are read, as plain text, gzip or BGZF, with rows in any order: a PGS Catalog file as
//! published, and a table headed `variant_id`, `effect_allele`, `other_allele` and one column per
//! score, whose ids are `chr:pos`.
//!
//! A row that names no variant is left out on its own, counted by reason. A file with a weight that is
//! not a finite number, a table's position that is not a number, or rows that weigh several variants
//! together fails the run: a score without them is another score. Such rows can be left out on
//! request, and the output then says what is missing.

use crate::assembly::GenomeBuild;
use crate::assembly::{Known, Reach, SharedSnps};
use crate::score::exact::{WeightSpan, read_decimal};
use crate::score::site::{BothWays, RowMatch, on_other_strand};
use crate::score::types::{GenomicRegion, JointRows, ScoreFiles, parse_chromosome_label};
use crate::score::unmatched::{Rows, Unmatched, Unusable};
use ahash::AHashMap;
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A score file is parsed in blocks of about this many bytes, each on its own thread.
const BLOCK_BYTES: usize = 1 << 20;

/// The columns of a PGS Catalog file that mark a row as a weight of several variants together, and
/// what they say of it.
const JOINT: [(&str, &str); 4] = [
    ("is_interaction", "for an interaction"),
    ("is_haplotype", "for a haplotype"),
    ("is_diplotype", "for a diplotype"),
    (INCLUSION, "that count only under a condition"),
];

/// The column that says in words when a row counts, mostly by the genotype at another variant.
const INCLUSION: &str = "inclusion_criteria";
/// What `gnomon adapt` writes above a score's rows: the version of the table that changed them.
pub(crate) const MOVES_HEADER: &str = "moves_sha256";
/// And the share of the original score's absolute weight that is not in them.
pub(crate) const LOST_HEADER: &str = "weight_lost";

/// The share of the available memory the weights may take: the allele pairs and the plan made from
/// them come on top.
const MEMORY_SHARE: u64 = 4;

#[cfg(test)]
std::thread_local! {
    /// Set by tests to hold at most so many weights at once.
    pub(in crate::score) static MOST_WEIGHTS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

const NO_POSITION: &str = "no position on chromosomes 1-22, X, Y or MT";

/// What a weight multiplies, of `d` copies of the effect allele.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Factor {
    /// `d`.
    Copies,
    /// Half of `d`: of a dominant or recessive row, beside its [`Factor::Unlike`].
    HalfCopies,
    /// Half of `min(d, 2 - d)`, which is 1 where a person's two alleles differ and 0 where they don't.
    Unlike,
}

/// How many copies of its effect allele a row needs. As in `plink2 --score`, a dominant row counts
/// `min(d, 1)` of `d` copies and a recessive one `max(d - 1, 0)`, dosages too: half of `d`, and half of
/// `min(d, 2 - d)` more or less.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inheritance {
    Additive,
    Dominant,
    Recessive,
}

/// A weight of a score row: `digits * 10^exponent`, the shortest decimal of the f64 its text reads
/// as, without trailing zeros. The [`Factor::Unlike`] of a recessive row has the opposite sign.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Weight {
    pub(crate) factor: Factor,
    pub(crate) chromosome: u8,
    pub(crate) exponent: i16,
    pub(crate) position: u32,
    /// The row's alleles, by index into [`Weights::pairs`].
    pub(crate) pair: u32,
    /// The score, by index into [`Weights::names`].
    pub(crate) column: u32,
    pub(crate) digits: i64,
}

/// Every weight of a run's score files.
#[derive(Debug, Default)]
pub(crate) struct Weights {
    /// The scores, in the order of their names.
    pub(crate) names: Vec<String>,
    /// Every weight as [`Weights::group`] orders them, when they are held at once.
    held: Option<Vec<Weight>>,
    /// The chromosomes whose weights are held together, in ascending order.
    pub(crate) groups: Vec<RangeInclusive<u8>>,
    /// How many weights each chromosome has.
    by_chromosome: Vec<u64>,
    /// The rows of each score that have a position, within its region.
    pub(crate) rows: Vec<Rows>,
    /// Those that no genotypes can match.
    pub(crate) unusable: Vec<Unusable>,
    /// The share of each score's weight that `gnomon adapt` lost, if it made the score.
    pub(crate) lost_before: Vec<Option<f64>>,
    /// What the arithmetic of each score has to hold of its weights, a copy each.
    pub(crate) spans: Vec<WeightSpan>,
    /// For `--unmatched-report`, the weights left out here that have a position.
    pub(crate) left_out: Vec<(Weight, Unmatched)>,
    /// The scores whose region holds none of their weights.
    pub(crate) empty_regions: Vec<String>,
    builds: Vec<FileBuild>,
    /// The scores that lack their joint rows.
    pub(crate) joint_rows: Vec<JointRows>,
    /// The scores that `gnomon adapt` changed, each with the version of its table.
    pub(crate) moves: Vec<(String, String)>,
    files: Vec<PathBuf>,
    pairs: Pairs,
    skipped: Skipped,
}

impl Weights {
    /// Reads the score files. For a score with a region, only the weights inside it are read. The
    /// weights this leaves out are kept when `keep_left_out`.
    pub(crate) fn read(score_files: &ScoreFiles, keep_left_out: bool) -> Result<Self, String> {
        // While they are sorted, weights take twice their size.
        let (_, available) = crate::memory::memory_bytes();
        let most = available / MEMORY_SHARE / (2 * size_of::<Weight>() as u64);
        #[cfg(test)]
        let most = MOST_WEIGHTS.get().unwrap_or(most);
        let mut files = score_files.paths.to_vec();
        files.sort();
        files.dedup();
        let tally = Tally::new(most);
        let mut tables = read_tables(&files, score_files, keep_left_out, 0..=u8::MAX, &tally)?;
        let mut read = tables.iter().map(|(path, _)| *path).peekable();
        for path in &files {
            if read.next_if_eq(&path).is_none() {
                eprintln!(
                    "> Warning: '{}' gives a weight per genotype (dosage_0_weight, dosage_1_weight, dosage_2_weight) and no additive effect_weight, so its score is left out.",
                    path.display()
                );
            }
        }

        let mut owners: Vec<(&String, &PathBuf)> = tables
            .iter()
            .flat_map(|(path, table)| table.names.iter().map(move |name| (name, *path)))
            .collect();
        owners.sort();
        if let Some(pair) = owners.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(format!(
                "Duplicate Score ID '{}' detected!\n  File 1: '{}'\n  File 2: '{}'\nPlease ensure each score column has a unique identifier.",
                pair[0].0,
                pair[0].1.display(),
                pair[1].1.display()
            ));
        }
        if owners.is_empty() {
            return Err("No score file holds a score with additive weights.".to_string());
        }
        let names: Vec<String> = owners.into_iter().map(|(name, _)| name.clone()).collect();
        let columns: AHashMap<&str, u32> = names.iter().map(String::as_str).zip(0..).collect();

        let mut all = Self {
            rows: vec![Rows::default(); names.len()],
            unusable: vec![Unusable::default(); names.len()],
            lost_before: vec![None; names.len()],
            spans: vec![WeightSpan::default(); names.len()],
            ..Self::default()
        };
        for (path, table) in &mut tables {
            all.joint_rows.extend(table.joint_rows.take());
            all.moves.extend(table.moves.take().map(|version| (table.names[0].clone(), version)));
            let columns: Vec<u32> = table.names.iter().map(|name| columns[name.as_str()]).collect();
            all.builds.push(FileBuild { path: path.clone(), build: table.build, scores: columns.clone() });
            all.lost_before[columns[0] as usize] = table.lost_before;
            for block in &mut table.blocks {
                let pairs: Vec<u32> = block
                    .pairs
                    .rows()
                    .map(|(effect, other, looked_up)| all.pairs.id(effect, other, looked_up))
                    .collect();
                let left_out = std::mem::take(&mut block.left_out);
                all.left_out.extend(left_out.iter().map(|(weight, why)| (weight.placed(&pairs, &columns), *why)));
                for (reason, (count, examples)) in std::mem::take(&mut block.skipped.0) {
                    all.skipped.add(reason, count, &examples);
                }
                for (((&column, rows), unusable), span) in columns.iter().zip(&block.rows).zip(&block.unusable).zip(&block.spans) {
                    all.rows[column as usize].merge(rows);
                    all.unusable[column as usize].merge(unusable);
                    all.spans[column as usize].merge(span);
                }
            }
        }
        all.names = names;
        if tally.held.into_inner() <= most {
            all.held = Some(all.placed(tables)?);
        }
        all.by_chromosome = tally.by_chromosome.into_iter().map(AtomicU64::into_inner).collect();
        all.groups = groups(&all.by_chromosome, most);
        all.joint_rows.sort_by(|a, b| a.score.cmp(&b.score));
        all.moves.sort();
        if let Some(regions) = score_files.regions {
            all.empty_regions = all
                .names
                .iter()
                .zip(&all.rows)
                .filter(|(name, rows)| rows.count == 0 && regions.contains_key(*name))
                .map(|(name, _)| name.clone())
                .collect();
        }
        all.files = files;
        Ok(all)
    }

    /// The weights on the chromosomes of `group`, one of [`Weights::groups`], by position, and at one
    /// position in the order of the files and their rows. `score_files` is what was read.
    pub(crate) fn group(
        &self,
        score_files: &ScoreFiles,
        group: &RangeInclusive<u8>,
    ) -> Result<Cow<'_, [Weight]>, String> {
        if let Some(held) = &self.held {
            return Ok(Cow::Borrowed(held));
        }
        let tables = read_tables(&self.files, score_files, false, group.clone(), &Tally::new(u64::MAX))?;
        let weights = self.placed(tables)?;
        let counted: u64 = self.by_chromosome[usize::from(*group.start())..=usize::from(*group.end())].iter().sum();
        if weights.len() as u64 != counted {
            return Err(format!(
                "The score files changed while they were read: chromosomes {} to {} had {counted} weights and now have {}.",
                group.start(),
                group.end(),
                weights.len()
            ));
        }
        Ok(Cow::Owned(weights))
    }

    /// All weights as [`Weights::group`] orders them, where they fit in memory together.
    pub(crate) fn at_once(&self) -> Result<&[Weight], &'static str> {
        self.held.as_deref().ok_or("The scores have more weights than the memory holds at once. Give fewer of them in one run.")
    }

    /// The weights of `tables` in the order of [`Weights::group`].
    fn placed(&self, tables: Vec<(&PathBuf, Table)>) -> Result<Vec<Weight>, String> {
        let blocks = tables.iter().flat_map(|(_, table)| &table.blocks);
        let mut weights = Vec::with_capacity(blocks.map(|block| block.weights.len()).sum());
        for (path, table) in tables {
            let changed = || format!("Score file '{}' changed while it was read.", path.display());
            let columns = table.names.iter().map(|name| self.names.binary_search(name).ok().map(|column| column as u32));
            let columns: Vec<u32> = columns.collect::<Option<_>>().ok_or_else(changed)?;
            for block in table.blocks {
                let pairs = block.pairs.rows().map(|(effect, other, looked_up)| self.pairs.find(effect, other, looked_up));
                let pairs: Vec<u32> = pairs.collect::<Option<_>>().ok_or_else(changed)?;
                weights.extend(block.weights.iter().map(|weight| weight.placed(&pairs, &columns)));
            }
        }
        weights.par_sort_by_key(Weight::key);
        Ok(weights)
    }

    /// How many weights there are to score.
    pub(crate) fn count(&self) -> u64 {
        self.by_chromosome.iter().sum()
    }

    /// The chromosomes that have weights.
    pub(crate) fn chromosomes(&self) -> impl Iterator<Item = u8> {
        (0..=u8::MAX).zip(&self.by_chromosome).filter(|(_, count)| **count > 0).map(|(chromosome, _)| chromosome)
    }

    /// Every (effect, other) allele pair the rows name. The other allele is "." where a row gives
    /// none, and `A/G` where it lists candidates.
    pub(crate) fn pairs(&self) -> &Pairs {
        &self.pairs
    }

    /// Tells the user what was left out.
    pub(crate) fn report(&self) {
        for (reason, (count, examples)) in &self.skipped.0 {
            let examples: Vec<String> = examples
                .iter()
                .map(|&(file, line)| format!("{} line {line}", self.files[file].display()))
                .collect();
            eprintln!("> Warning: left out {count} score row(s): {reason} (first: {}).", examples.join(", "));
        }
        for JointRows { score, kinds, .. } in &self.joint_rows {
            eprintln!("> Warning: score '{score}' lacks its rows that are not weights of one variant: {kinds}. The output says so in its #LEFT_OUT lines.");
        }
        let mut tables: BTreeMap<&str, usize> = BTreeMap::new();
        self.moves.iter().for_each(|(_, table)| *tables.entry(table).or_default() += 1);
        for (table, count) in tables {
            eprintln!("> {count} score(s) changed by gnomon adapt with the table {table}");
        }
        for name in &self.empty_regions {
            eprintln!("> Warning: score '{name}' has no weights within the requested region.");
        }
    }
}

impl Weight {
    pub(crate) fn key(&self) -> (u8, u32) {
        (self.chromosome, self.position)
    }

    /// The weight, up to a few roundings: enough for its share of a score.
    pub(crate) fn value(&self) -> f64 {
        self.digits as f64 * 10f64.powi(self.exponent.into())
    }

    /// The digits and the exponent of what one copy of the effect allele adds, or an unlike one.
    /// Everybody is written with two copies on every chromosome; on Y and MT the two are one, as
    /// `plink2 --score` counts them.
    pub(crate) fn per_copy(&self) -> (i64, i16) {
        match (self.factor, self.chromosome) {
            (Factor::HalfCopies | Factor::Unlike, _) | (Factor::Copies, 24 | 26) => half(self.digits, self.exponent),
            (Factor::Copies, _) => (self.digits, self.exponent),
        }
    }

    /// The part of its row's weight that this is.
    pub(crate) fn share(&self) -> f64 {
        if self.factor == Factor::Copies { 1.0 } else { 0.5 }
    }

    /// Whether this is its row's only weight, or the first of two.
    pub(crate) fn of_row(&self) -> bool {
        self.factor != Factor::Unlike
    }

    /// This weight of a block, with the indices its pair and its column have among those of all files.
    fn placed(&self, pairs: &[u32], columns: &[u32]) -> Self {
        Self { pair: pairs[self.pair as usize], column: columns[self.column as usize], ..*self }
    }
}

/// Half of `digits * 10^exponent`.
fn half(digits: i64, exponent: i16) -> (i64, i16) {
    if digits % 2 == 0 { (digits / 2, exponent) } else { (5 * digits, exponent - 1) }
}

/// How many weights the files have, counted while they are read. Past `most`, blocks are counted and
/// their weights dropped.
struct Tally {
    most: u64,
    held: AtomicU64,
    by_chromosome: Vec<AtomicU64>,
}

impl Tally {
    fn new(most: u64) -> Self {
        Self { most, held: AtomicU64::new(0), by_chromosome: (0..=u8::MAX).map(|_| AtomicU64::new(0)).collect() }
    }

    fn count(&self, weights: &mut Vec<Weight>) {
        for run in weights.chunk_by(|a, b| a.chromosome == b.chromosome) {
            self.by_chromosome[usize::from(run[0].chromosome)].fetch_add(run.len() as u64, Ordering::Relaxed);
        }
        let count = weights.len() as u64;
        if self.held.fetch_add(count, Ordering::Relaxed) + count > self.most {
            *weights = Vec::new();
        }
    }
}

/// Neighboring chromosomes with at most `most` weights together, or one with more.
fn groups(by_chromosome: &[u64], most: u64) -> Vec<RangeInclusive<u8>> {
    let mut groups = Vec::new();
    let (mut first, mut held) = (0, 0);
    for (chromosome, &count) in (0..=u8::MAX).zip(by_chromosome) {
        if held > 0 && count > 0 && held + count > most {
            groups.push(first..=chromosome - 1);
            (first, held) = (chromosome, 0);
        }
        held += count;
    }
    groups.push(first..=u8::MAX);
    groups
}

/// A score file, the genome build it says its positions are on, and its scores.
#[derive(Debug)]
struct FileBuild {
    path: PathBuf,
    build: Option<u8>,
    scores: Vec<u32>,
}

/// The number by which score files name a build.
fn number(build: GenomeBuild) -> u8 {
    match build {
        GenomeBuild::Grch37 => 37,
        GenomeBuild::Grch38 => 38,
    }
}

/// The genotypes and the scores have to be on one genome build. Nothing is taken for granted here: what
/// the user, the headers, the positions and the alleles say must agree, and one of them has to tell.
impl Weights {
    /// Refuses files that say they are on two builds, or on another one than the `genotypes`, which
    /// `reach` that far, and genotypes that are at odds with themselves.
    pub(crate) fn check_builds(&self, genotypes: &Known<'_>, reach: &Reach) -> Result<(), String> {
        let target = self.stated_builds().next().map_or("the build of the score".to_string(), |(build, _)| build_name(build));
        let (known, why, help) = match genotypes {
            Known::AtOdds(why) => {
                return Err(format!("The build of the genotypes is not clear: {why}. {}.", reach.way_out(&target)));
            }
            Known::Neither(why) => (
                None,
                format!("the genotypes are on neither GRCh37 nor GRCh38: {why}"),
                format!("{}.", reach.way_out(&target)),
            ),
            Known::Either => (None, String::new(), String::new()),
            Known::Named(build, source) => (
                Some(number(*build)),
                format!("the genotypes are on {build} ({source})"),
                format!("{OTHER_FILE} If the genotypes' build is not what it seems, state it with --build."),
            ),
            Known::Only(build, why) => (
                Some(number(*build)),
                format!("the genotypes are on {build} ({why})"),
                format!("{OTHER_FILE} If that position is wrong, correct it or take that variant out."),
            ),
        };
        // Positions speak against GRCh37 and GRCh38 alone, whose lengths are known.
        let named = matches!(genotypes, Known::Named(..));
        if *genotypes != Known::Either
            && let Some((build, path)) = self.stated_builds().find(|(build, _)| Some(*build) != known && (named || *build != 36))
        {
            return Err(contradiction(build, path, &why, &help));
        }
        let mut stated = self.stated_builds();
        let first = stated.next().map(|(build, _)| build);
        stated.find(|(build, _)| Some(*build) != first).map_or(Ok(()), |(build, path)| {
            let why = format!("another score file is on {}", first.map(build_name).unwrap_or_default());
            Err(contradiction(build, path, &why, OTHER_FILE))
        })
    }

    /// Refuses a score whose SNPs are not those of the genotypes at the same positions, by the `snps`
    /// of each score.
    pub(crate) fn check_alleles(&self, snps: &[SharedSnps]) -> Result<(), String> {
        for file in &self.builds {
            for &score in &file.scores {
                let shared @ SharedSnps { same, other } = snps[score as usize];
                if shared.one_build() == Some(false) {
                    return Err(format!(
                        "Score '{}' of '{}' and the genotypes are on different genome builds: at {} positions where both have a SNP, {same} have the same two alleles. {OTHER_FILE}",
                        self.names[score as usize],
                        file.path.display(),
                        same + other
                    ));
                }
            }
        }
        Ok(())
    }

    /// Finds the build of `genotypes` that nothing told so far by their `snps` in each score, and refuses
    /// them where a file states its build and nothing shows that it is theirs. A file that states none
    /// gets a warning there.
    pub(crate) fn settle_build(&self, genotypes: &Known<'_>, snps: &[SharedSnps]) -> Result<(), String> {
        let told = genotypes.build().map(|(build, _)| number(build));
        let shows = |file: &&FileBuild| file.scores.iter().any(|&score| snps[score as usize].one_build() == Some(true));
        if let Some((build, path)) = self.stated_builds().next()
            && told != Some(build)
        {
            let Some(shown) = self.builds.iter().filter(|file| file.build.is_some()).find(shows) else {
                let help = if build == 36 { OTHER_FILE } else { "State theirs with --build 37 or --build 38." };
                return Err(format!(
                    "Nothing shows which genome build the genotypes are on, and score file '{}' is on {}. {help}",
                    path.display(),
                    build_name(build)
                ));
            };
            eprintln!(
                "> The genotypes are on {}: their alleles are those of '{}' at the positions they share.",
                build_name(build),
                shown.path.display()
            );
        }
        let mut open = self.builds.iter().filter(|file| file.build.is_none() && !shows(file));
        if let Some(first) = open.next() {
            eprintln!(
                "> Warning: {} score file(s) do not say their genome build and share too few SNPs with the genotypes to show that it is theirs (first: {}). A line '#genome_build=GRCh38' at the top of a file says it.",
                1 + open.count(),
                first.path.display()
            );
        }
        Ok(())
    }

    /// The build that the files state, if one does.
    pub(crate) fn stated_build(&self) -> Option<String> {
        self.stated_builds().next().map(|(build, _)| build_name(build))
    }

    /// The builds that files state, each with its file.
    fn stated_builds(&self) -> impl Iterator<Item = (u8, &Path)> {
        self.builds.iter().filter_map(|file| Some((file.build?, &*file.path)))
    }
}

fn build_name(build: u8) -> String {
    if build == 36 { "NCBI36".to_string() } else { format!("GRCh{build}") }
}

/// What helps where a score is not on the genotypes' build.
const OTHER_FILE: &str = "Use the score's file for the genotypes' build: the PGS Catalog has one for GRCh37 and one for GRCh38.";

fn contradiction(build: u8, path: &Path, why: &str, help: &str) -> String {
    format!("Score file '{}' is on {}, but {why}. {help}", path.display(), build_name(build))
}

/// Allele pairs, each held once: a file of SNVs names a dozen.
#[derive(Debug, Default)]
pub(crate) struct Pairs {
    pub(crate) pairs: Vec<(Box<str>, Box<str>)>,
    /// Each pair on the other strand, where it names single bases alone.
    turned: Vec<Option<(Box<str>, Box<str>)>>,
    /// Whether the other allele of each, or that it has none, is what the PGS Catalog looked up.
    looked_up: Vec<bool>,
    /// Each pair's index, by its two alleles with a tab between, which no field contains, and one more tab after
    /// what was looked up.
    index: AHashMap<Box<str>, u32>,
    text: String,
}

impl Pairs {
    pub(crate) fn id(&mut self, effect: &str, other: &str, looked_up: bool) -> u32 {
        self.text.clear();
        self.text.extend([effect, "\t", other, if looked_up { "\t" } else { "" }]);
        if let Some(&id) = self.index.get(self.text.as_str()) {
            return id;
        }
        let id = self.pairs.len() as u32;
        self.pairs.push((effect.into(), other.into()));
        self.turned.push(on_other_strand(effect, other, looked_up));
        self.looked_up.push(looked_up);
        self.index.insert(self.text.as_str().into(), id);
        id
    }

    pub(crate) fn find(&self, effect: &str, other: &str, looked_up: bool) -> Option<u32> {
        self.index.get([effect, "\t", other, if looked_up { "\t" } else { "" }].concat().as_str()).copied()
    }

    /// The effect allele and the other allele of each, and whether the other one was looked up.
    fn rows(&self) -> impl Iterator<Item = (&str, &str, bool)> {
        self.pairs.iter().zip(&self.looked_up).map(|((effect, other), &looked_up)| (&**effect, &**other, looked_up))
    }

    /// The alleles of a `pair` on the other strand.
    pub(crate) fn turned(&self, pair: u32) -> Option<(&str, &str)> {
        self.turned[pair as usize].as_ref().map(|(effect, other)| (&**effect, &**other))
    }

    /// How a row with this `pair` `meets` a site, as its file has it and on the other strand.
    pub(crate) fn both(&self, pair: u32, meets: impl Fn(&str, &str) -> RowMatch) -> BothWays {
        let (effect, other) = &self.pairs[pair as usize];
        BothWays::new((effect, other), self.turned(pair), self.looked_up[pair as usize], meets)
    }
}

/// How many rows each reason left out, with the file and line of the first few.
#[derive(Debug, Default)]
struct Skipped(BTreeMap<&'static str, (u64, Vec<(usize, u64)>)>);

impl Skipped {
    const EXAMPLES: usize = 3;

    fn add(&mut self, reason: &'static str, count: u64, examples: &[(usize, u64)]) {
        let (total, shown) = self.0.entry(reason).or_default();
        *total += count;
        shown.extend(examples.iter().take(Self::EXAMPLES - shown.len()));
    }
}

/// One file's scores, with its rows in blocks in file order.
struct Table {
    names: Vec<String>,
    /// The genome build the file says its positions are on.
    build: Option<u8>,
    joint_rows: Option<JointRows>,
    /// The version of the table that changed the score.
    moves: Option<String>,
    /// The share of the original score's weight that was lost then.
    lost_before: Option<f64>,
    blocks: Vec<Block>,
}

/// Rows of one file. A weight's pair and column are indices into the block's pairs and the file's
/// scores.
#[derive(Default)]
struct Block {
    weights: Vec<Weight>,
    /// The rows with a position that each of the file's scores has here, within its region, and those that no
    /// genotypes can match.
    rows: Vec<Rows>,
    unusable: Vec<Unusable>,
    /// What each of their weights here takes.
    spans: Vec<WeightSpan>,
    left_out: Vec<(Weight, Unmatched)>,
    pairs: Pairs,
    skipped: Skipped,
    /// For each of [`JOINT`], its rows and the sum of their absolute weights.
    joint: [(u64, f64); JOINT.len()],
    /// The sum of the absolute weights of all rows, in a file with one of those columns.
    absolute: f64,
}

/// A row's position, effect allele, other allele, whether the PGS Catalog looked that one up, and weights, one per
/// score of its file.
type Row<'a> = ((u8, u32), &'a str, &'a str, bool, &'a [&'a str]);

/// How to read one file's rows.
struct Reader<'a> {
    /// Rows on other chromosomes are passed over.
    chromosomes: RangeInclusive<u8>,
    tally: &'a Tally,
    file: usize,
    path: &'a Path,
    /// The columns of a PGS Catalog file; `None` for a table.
    catalog: Option<Catalog>,
    /// Each score's region.
    regions: Vec<Option<GenomicRegion>>,
    keep_left_out: bool,
}

/// Where a PGS Catalog file keeps what a row needs.
struct Catalog {
    /// The (chromosome, position) columns, in the order to try them.
    positions: Vec<(usize, usize)>,
    effect: usize,
    weight: usize,
    other: Option<usize>,
    /// The other alleles that the PGS Catalog looked up for a score without that column.
    looked_up: Option<usize>,
    /// Where the PGS Catalog has a row's position from.
    source: Option<usize>,
    description: Option<usize>,
    dominant: Option<usize>,
    recessive: Option<usize>,
    /// The columns of [`JOINT`] the file has.
    joint: [Option<usize>; JOINT.len()],
}

/// Opens a score file as text. Its first bytes, not its name, say whether it is compressed: renamed
/// copies keep or lose `.gz`.
fn open_text(path: &Path) -> io::Result<Box<dyn BufRead + Send>> {
    let mut file = BufReader::new(File::open(path)?);
    if file.fill_buf()?.starts_with(&[0x1F, 0x8B]) {
        // BGZF is a series of gzip members.
        Ok(Box::new(BufReader::new(MultiGzDecoder::new(file))))
    } else {
        Ok(Box::new(file))
    }
}

/// Reads the rows of `files` on `chromosomes`, and says which file each table is from.
fn read_tables<'a>(
    files: &'a [PathBuf],
    score_files: &ScoreFiles,
    keep_left_out: bool,
    chromosomes: RangeInclusive<u8>,
    tally: &Tally,
) -> Result<Vec<(&'a PathBuf, Table)>, String> {
    let read: Vec<Result<Option<Table>, String>> = files
        .par_iter()
        .enumerate()
        .map(|(file, path)| read_table(file, path, score_files, keep_left_out, chromosomes.clone(), tally))
        .collect();
    let mut tables = Vec::with_capacity(files.len());
    for (path, table) in files.iter().zip(read) {
        tables.extend(table?.map(|table| (path, table)));
    }
    let joint = tables.iter().filter_map(|(path, table)| Some((path, table.joint_rows.as_ref()?)));
    let joint: Vec<String> = joint.map(|(path, rows)| format!("\n  {}: {}", path.display(), rows.kinds)).collect();
    if !joint.is_empty() && !score_files.leave_out_joint_rows {
        return Err(format!(
            "{} score file(s) have rows that are not weights of one variant:{}\ngnomon cannot score them, and a score without them is another score. --leave-out-joint-rows scores the other rows, and the output then says how many rows and how much of the weight are missing.",
            joint.len(),
            joint.concat()
        ));
    }
    Ok(tables)
}

/// Reads one file, or returns `None` when its only weights are per genotype.
fn read_table(
    file: usize,
    path: &Path,
    score_files: &ScoreFiles,
    keep_left_out: bool,
    chromosomes: RangeInclusive<u8>,
    tally: &Tally,
) -> Result<Option<Table>, String> {
    let unreadable = |error: io::Error| format!("Could not read score file '{}': {error}", path.display());
    let mut text = open_text(path).map_err(unreadable)?;
    let (mut original_build, mut harmonized_build, mut id, mut moves, mut lost_before) = (None, None, None, None, None);
    let mut line = String::new();
    let mut line_number = 0u64;
    loop {
        line.clear();
        if text.read_line(&mut line).map_err(unreadable)? == 0 {
            return Err(format!("Score file '{}' has no header line.", path.display()));
        }
        line_number += 1;
        let Some(comment) = line.strip_prefix('#') else {
            if line.trim().is_empty() {
                continue;
            }
            break;
        };
        match comment.trim_start_matches('#').trim().split_once('=') {
            Some(("genome_build", build)) => original_build = known_build(build),
            Some(("HmPOS_build", build)) => harmonized_build = known_build(build),
            Some(("pgs_id", value)) => id = Some(value.to_string()),
            Some((MOVES_HEADER, value)) => moves = Some(value.to_string()),
            Some((LOST_HEADER, value)) => lost_before = value.parse().ok(),
            _ => {}
        }
    }

    let header: Vec<&str> = line.trim().split('\t').collect();
    let find = |name: &str| header.iter().position(|&column| column == name);
    let (names, catalog) = match header.as_slice() {
        ["variant_id", "effect_allele", "other_allele", names @ ..] if !names.is_empty() => {
            if names.contains(&"") {
                return Err(format!("Empty score name in '{}'.", path.display()));
            }
            (names.iter().map(|name| name.to_string()).collect(), None)
        }
        _ => {
            if find("effect_weight").is_none() && find("dosage_1_weight").is_some() {
                return Ok(None);
            }
            let required = |name: &str| {
                find(name).ok_or_else(|| {
                    format!(
                        "Score file '{}' line {line_number}: the header has no '{name}' column, only: {}. A score file is a PGS Catalog file, or tab-separated columns variant_id, effect_allele, other_allele and one for each score.",
                        path.display(),
                        header.join(", ")
                    )
                })
            };
            let harmonized = find("hm_chr").zip(find("hm_pos"));
            let original = find("chr_name").zip(find("chr_position"));
            // The two agree only where both builds are the same, or neither is known.
            let positions = match (original_build, harmonized_build) {
                (Some(_), None) => vec![original],
                (original_build, harmonized_build) if original_build == harmonized_build => {
                    vec![harmonized, original]
                }
                _ => vec![harmonized],
            };
            let other = find("other_allele");
            let catalog = Catalog {
                positions: positions.into_iter().flatten().collect(),
                effect: required("effect_allele")?,
                weight: required("effect_weight")?,
                other,
                looked_up: if other.is_none() { find("hm_inferOtherAllele") } else { None },
                source: find("hm_source"),
                description: find("variant_description"),
                dominant: find("is_dominant"),
                recessive: find("is_recessive"),
                joint: JOINT.map(|(name, _)| find(name)),
            };
            (vec![score_name(id, path)], Some(catalog))
        }
    };
    let reader = Reader {
        chromosomes,
        tally,
        file,
        path,
        catalog,
        regions: names.iter().map(|name| score_files.regions.and_then(|regions| regions.get(name)).copied()).collect(),
        keep_left_out,
    };

    // One thread at a time reads the next block, up to its last line end, while others parse.
    let mut next_line = line_number + 1;
    let mut rest = Vec::new();
    let mut ended = false;
    let blocks = std::iter::from_fn(move || {
        if ended {
            return None;
        }
        let mut bytes = std::mem::take(&mut rest);
        loop {
            match text.by_ref().take(BLOCK_BYTES as u64).read_to_end(&mut bytes) {
                Ok(0) => ended = true,
                Ok(_) => match memchr::memrchr(b'\n', &bytes) {
                    Some(end) => rest = bytes.split_off(end + 1),
                    None => continue,
                },
                Err(error) => {
                    ended = true;
                    return Some((next_line, Err(error)));
                }
            }
            let first_line = next_line;
            next_line += memchr::memchr_iter(b'\n', &bytes).count() as u64;
            return Some((first_line, Ok(bytes)));
        }
    });
    let mut parsed: Vec<(u64, Result<Block, String>)> = blocks
        .par_bridge()
        .map(|(first_line, bytes)| {
            let block = bytes.map_err(unreadable).and_then(|bytes| reader.block(first_line, &bytes));
            (first_line, block)
        })
        .collect();
    parsed.sort_by_key(|(first_line, _)| *first_line);
    let blocks: Vec<Block> = parsed.into_iter().map(|(_, block)| block).collect::<Result<_, _>>()?;
    let joint_rows = joint_rows(&names[0], &blocks);
    Ok(Some(Table { names, build: harmonized_build.or(original_build), joint_rows, moves, lost_before, blocks }))
}

/// What `score`, the one score of a PGS Catalog file, lacks without its rows that weigh several variants
/// together, when it has any.
fn joint_rows(score: &str, blocks: &[Block]) -> Option<JointRows> {
    let (mut kinds, mut rows, mut weight) = (Vec::new(), 0, 0.0);
    for (index, (column, what)) in JOINT.into_iter().enumerate() {
        let of_kind = || blocks.iter().map(|block| block.joint[index]);
        let count: u64 = of_kind().map(|(rows, _)| rows).sum();
        if count > 0 {
            rows += count;
            weight += of_kind().map(|(_, weight)| weight).sum::<f64>();
            kinds.push(format!("{count} {what} ({column})"));
        }
    }
    let absolute: f64 = blocks.iter().map(|block| block.absolute).sum();
    let share = if absolute > 0.0 { weight / absolute } else { 0.0 };
    (rows > 0).then(|| JointRows { score: score.to_string(), rows, kinds: kinds.join(", "), share })
}

/// The number of a genome build a PGS Catalog header names.
fn known_build(name: &str) -> Option<u8> {
    match name.trim().to_ascii_lowercase().as_str() {
        "ncbi36" | "hg18" | "36" => Some(36),
        "grch37" | "hg19" | "37" => Some(37),
        "grch38" | "hg38" | "38" => Some(38),
        _ => None,
    }
}

/// A PGS Catalog score's name: its id, or its folder and file name where the header gives none.
fn score_name(id: Option<String>, path: &Path) -> String {
    if let Some(id) = id.filter(|id| !id.eq_ignore_ascii_case("PGS_SCORE")) {
        return id;
    }
    let text = |name: Option<&OsStr>| name.map(|name| name.to_string_lossy().into_owned());
    let stem = text(path.file_stem()).unwrap_or_default();
    match text(path.parent().and_then(Path::file_name)) {
        Some(folder) => format!("{folder}_{stem}"),
        None => stem,
    }
}

impl Reader<'_> {
    /// The rows of `bytes`, whole lines of the file from line `first_line` on.
    fn block(&self, first_line: u64, bytes: &[u8]) -> Result<Block, String> {
        let text = std::str::from_utf8(bytes).map_err(|error| {
            let before = memchr::memchr_iter(b'\n', &bytes[..error.valid_up_to()]).count() as u64;
            format!("Score file '{}' line {}: not UTF-8 text.", self.path.display(), first_line + before)
        })?;
        let mut block = Block {
            rows: vec![Rows::default(); self.regions.len()],
            unusable: vec![Unusable::default(); self.regions.len()],
            spans: vec![WeightSpan::default(); self.regions.len()],
            ..Block::default()
        };
        let mut fields = Vec::new();
        for (line_number, line) in (first_line..).zip(text.split('\n')) {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            fields.clear();
            fields.extend(line.split('\t').map(str::trim));
            let mut inheritance = Inheritance::Additive;
            if let Some(catalog) = &self.catalog {
                if catalog.joint.iter().any(Option::is_some) {
                    let weight = fields.get(catalog.weight).and_then(|text| text.parse::<f64>().ok());
                    let weight = weight.filter(|weight| weight.is_finite()).map_or(0.0, f64::abs);
                    block.absolute += weight;
                    if let Some(kind) = catalog.joint(&fields) {
                        let (rows, sum) = &mut block.joint[kind];
                        *rows += 1;
                        *sum += weight;
                        if self.regions[0].is_none() {
                            block.unusable[0].joint.add(weight);
                        }
                        continue;
                    }
                }
                inheritance = catalog.inheritance(&fields).ok_or_else(|| {
                    format!("Score file '{}' line {line_number}: the row is both dominant and recessive.", self.path.display())
                })?;
            }
            let row = match &self.catalog {
                Some(catalog) => catalog.row(&fields),
                None => self.table_row(&fields, line_number)?,
            };
            let here = [(self.file, line_number)];
            let (key, effect, other, looked_up, weights) = match row {
                Ok(row) => row,
                Err(reason) => {
                    block.skipped.add(reason, 1, &here);
                    for (column, region) in self.regions.iter().enumerate() {
                        let text = self.catalog.as_ref().map_or(3 + column, |catalog| catalog.weight);
                        let text = fields.get(text).copied().unwrap_or_default();
                        // A table's score does not use a row where it has no weight, and a region holds no row
                        // without a position.
                        if region.is_none() && (self.catalog.is_some() || !text.is_empty()) {
                            let weight = text.parse::<f64>().ok().filter(|weight| weight.is_finite());
                            block.unusable[column].unplaced.add(weight.unwrap_or_default());
                        }
                    }
                    continue;
                }
            };
            if !self.chromosomes.contains(&key.0) {
                continue;
            }
            let unknown_other = other == "N";
            if unknown_other {
                block.skipped.add("the other_allele is N, which no variant carries", 1, &here);
            }
            let pair = block.pairs.id(effect, other, looked_up);
            for ((column, region), text) in (0..).zip(&self.regions).zip(weights) {
                if text.is_empty() {
                    continue;
                }
                let (digits, exponent) = read_decimal(text).map_err(|problem| {
                    format!(
                        "Invalid weight '{text}' on line {line_number} of score file '{}': {problem}. Weights must be finite numbers; leave the field empty for a score that does not use the variant.",
                        self.path.display()
                    )
                })?;
                let (factor, unlike) = match (inheritance, key.0) {
                    // With the one copy of Y and MT the three are the same.
                    (Inheritance::Additive, _) | (_, 24 | 26) => (Factor::Copies, None),
                    (Inheritance::Dominant, _) => (Factor::HalfCopies, Some(digits)),
                    (Inheritance::Recessive, _) => (Factor::HalfCopies, Some(-digits)),
                };
                let weight = Weight { factor, chromosome: key.0, exponent, position: key.1, pair, column, digits };
                let why = if region.is_some_and(|region| !region.contains(key)) {
                    Unmatched::OutsideRegion
                } else {
                    block.rows[column as usize].add(weight.value());
                    if !unknown_other {
                        let unlike = unlike.map(|digits| Weight { factor: Factor::Unlike, digits, ..weight });
                        for weight in [Some(weight), unlike].into_iter().flatten() {
                            let (digits, exponent) = weight.per_copy();
                            block.spans[column as usize].add(digits, exponent);
                            block.weights.push(weight);
                        }
                        continue;
                    }
                    block.unusable[column as usize].no_other_allele.add(weight.value());
                    Unmatched::NoOtherAllele
                };
                if self.keep_left_out {
                    block.left_out.push((weight, why));
                }
            }
        }
        self.tally.count(&mut block.weights);
        Ok(block)
    }

    /// A table's row, or why it is left out.
    fn table_row<'a>(
        &self,
        fields: &'a [&'a str],
        line_number: u64,
    ) -> Result<Result<Row<'a>, &'static str>, String> {
        let &[id, effect, other, ref weights @ ..] = fields else {
            return Ok(Err("fewer than the columns variant_id, effect_allele and other_allele"));
        };
        if id.is_empty() || effect.is_empty() || other.is_empty() {
            return Ok(Err("an empty variant_id, effect_allele or other_allele"));
        }
        let (chromosome, position) = id.split_once(':').unwrap_or((id, ""));
        let Ok(chromosome) = parse_chromosome_label(chromosome) else {
            return Ok(Err(NO_POSITION));
        };
        let position = position.trim().parse::<u32>().map_err(|error| {
            format!(
                "Score file '{}' line {line_number}: Invalid position '{position}': {error}",
                self.path.display()
            )
        })?;
        Ok(Ok(((chromosome, position), effect, other, false, weights)))
    }
}

/// Whether a row has a yes in `column`.
fn is_marked(fields: &[&str], column: Option<usize>) -> bool {
    column.and_then(|column| fields.get(column)).is_some_and(|text| text.eq_ignore_ascii_case("true") || *text == "1")
}

impl Catalog {
    /// How many copies a row needs, or `None` where it says two things.
    fn inheritance(&self, fields: &[&str]) -> Option<Inheritance> {
        match (is_marked(fields, self.dominant), is_marked(fields, self.recessive)) {
            (false, false) => Some(Inheritance::Additive),
            (true, false) => Some(Inheritance::Dominant),
            (false, true) => Some(Inheritance::Recessive),
            (true, true) => None,
        }
    }

    /// Which of [`JOINT`] a row is marked as, if any.
    fn joint(&self, fields: &[&str]) -> Option<usize> {
        JOINT.iter().zip(self.joint).position(|(&(name, _), column)| match name {
            INCLUSION => column.and_then(|column| fields.get(column)).is_some_and(|text| !text.is_empty()),
            _ => is_marked(fields, column),
        })
    }

    /// A PGS Catalog row, or why it is left out.
    fn row<'a>(&self, fields: &'a [&'a str]) -> Result<Row<'a>, &'static str> {
        let field = |column: usize| fields.get(column).copied().filter(|text| !text.is_empty());
        let key = self
            .positions
            .iter()
            .find_map(|&(chromosome, position)| {
                let chromosome = parse_chromosome_label(field(chromosome)?).ok()?;
                Some((chromosome, field(position)?.parse::<u32>().ok()?))
            })
            .ok_or(NO_POSITION)?;
        let effect = field(self.effect).ok_or("no effect_allele")?;
        field(self.weight).ok_or("no effect_weight")?;
        let found = self.looked_up.and_then(field);
        let other = self
            .other
            .and_then(field)
            .or(found)
            .or_else(|| other_allele_in_description(field(self.description?)?, effect));
        // It looks at the places it has from Ensembl. A place from the author or by liftover was not looked at.
        let looked_up = found.is_some()
            || (other.is_none() && self.looked_up.is_some() && self.source.and_then(field) == Some("ENSEMBL"));
        Ok((key, effect, other.unwrap_or("."), looked_up, &fields[self.weight..=self.weight]))
    }
}

/// The allele beside `effect` in a variant description that ends in two alleles, such as
/// `1:100:G:A`. Some rows leave the other allele empty and spell it out only there.
fn other_allele_in_description<'a>(description: &'a str, effect: &str) -> Option<&'a str> {
    let fields: Vec<&str> = description.split(':').map(str::trim).collect();
    let [_, _, .., first, second] = fields[..] else {
        return None;
    };
    let is_sequence = |text: &str| !text.is_empty() && text.bytes().all(|base| b"ACGTacgt".contains(&base));
    if !is_sequence(first) || !is_sequence(second) || first.eq_ignore_ascii_case(second) {
        None
    } else if effect.eq_ignore_ascii_case(first) {
        Some(second)
    } else if effect.eq_ignore_ascii_case(second) {
        Some(first)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::exact::nearest_f64;
    use std::collections::HashMap;
    use std::io::Write;

    fn read_with(
        files: &[(&str, &[u8])],
        options: ScoreFiles,
    ) -> Result<Weights, String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths: Vec<PathBuf> = files
            .iter()
            .map(|(name, bytes)| {
                let path = dir.path().join(name);
                std::fs::write(&path, bytes).expect("write score file");
                path
            })
            .collect();
        Weights::read(&ScoreFiles { paths: &paths, ..options }, true)
    }

    fn read(name: &str, text: &str) -> Result<Weights, String> {
        read_with(&[(name, text.as_bytes())], ScoreFiles::new(&[]))
    }

    fn describe(weights: &Weights, weight: &Weight) -> String {
        let (effect, other) = &weights.pairs().pairs[weight.pair as usize];
        let (chromosome, position) = weight.key();
        let name = &weights.names[weight.column as usize];
        format!("{chromosome}:{position} {effect} {other} {name} {}", nearest_f64(weight.digits, weight.exponent))
    }

    fn rows(weights: &Weights) -> Vec<String> {
        weights.held.iter().flatten().map(|weight| describe(weights, weight)).collect()
    }

    /// Each reason rows were left out for, with their count and the lines of the first.
    fn skipped(weights: &Weights) -> Vec<(&'static str, u64, Vec<u64>)> {
        let lines = |examples: &[(usize, u64)]| examples.iter().map(|&(_, line)| line).collect();
        weights.skipped.0.iter().map(|(reason, (count, shown))| (*reason, *count, lines(shown))).collect()
    }

    fn catalog(columns: &str, rows: &str) -> String {
        format!(
            "###PGS CATALOG SCORING FILE - test\n#pgs_id=PGS_T\n#genome_build=hg19\n#HmPOS_build=GRCh38\n{columns}\n{rows}"
        )
    }

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).expect("gzip");
        encoder.finish().expect("gzip trailer")
    }

    fn bgzf(bytes: &[u8]) -> Vec<u8> {
        let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
        writer.write_all(bytes).expect("bgzf");
        writer.finish().expect("bgzf end marker")
    }

    #[test]
    fn a_table_is_sorted_and_keeps_its_file_order_at_one_position() {
        let weights = read(
            "s.tsv",
            "##source=test\n\nvariant_id\teffect_allele\tother_allele\tB\tA\n\
             chr2:5\tA\tG\t0.5\t\n1:200\tT\tC\t1\t2\r\n\n1:200\tG\tC\t3\t1.0000000000000002\n#note\n1:100\tC\t.\t-1e-3\t5",
        )
        .unwrap();
        assert_eq!(weights.names, ["A", "B"]);
        assert_eq!(
            rows(&weights),
            [
                "1:100 C . B -0.001",
                "1:100 C . A 5",
                "1:200 T C B 1",
                "1:200 T C A 2",
                "1:200 G C B 3",
                "1:200 G C A 1.0000000000000002",
                "2:5 A G B 0.5",
            ]
        );
        assert!(skipped(&weights).is_empty());
    }

    #[test]
    fn rows_a_table_cannot_place_are_left_out_alone() {
        let weights = read(
            "s.tsv",
            "variant_id\teffect_allele\tother_allele\tS\n8_KI270821V1_ALT:5\tA\tG\t1\n1:7\tA\n1:8\tA\t\t1\n1:9\tA\tN\t2\n1:10\tA\tG\t3\n",
        )
        .unwrap();
        assert_eq!(rows(&weights), ["1:10 A G S 3"]);
        assert_eq!(
            skipped(&weights),
            [
                ("an empty variant_id, effect_allele or other_allele", 1, vec![4]),
                ("fewer than the columns variant_id, effect_allele and other_allele", 1, vec![3]),
                (NO_POSITION, 1, vec![2]),
                ("the other_allele is N, which no variant carries", 1, vec![5]),
            ]
        );
        let left_out: Vec<_> = weights.left_out.iter().map(|(w, why)| (describe(&weights, w), *why)).collect();
        assert_eq!(left_out, [("1:9 A N S 2".to_string(), Unmatched::NoOtherAllele)]);
        // The row that ends before its weights is one of no score.
        let [unplaced, no_other_allele] = [2, 1].map(|count| Rows { count, weight: 2.0 });
        assert_eq!(weights.unusable, [Unusable { unplaced, no_other_allele, joint: Rows::default() }]);
        assert_eq!(weights.rows, [Rows { count: 2, weight: 5.0 }]);
    }

    #[test]
    fn what_is_not_a_score_file_fails_with_its_line() {
        let table = "variant_id\teffect_allele\tother_allele\tS\n1:1\tA\tG\t1\n";
        for (row, message) in [
            ("1:x\tA\tG\t1\n", "line 3: Invalid position 'x'"),
            ("1:2\tA\tG\tNA\n", "Invalid weight 'NA' on line 3"),
            ("1:2\tA\tG\tinf\n", "Invalid weight 'inf' on line 3"),
        ] {
            let error = read("s.tsv", &format!("{table}{row}")).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
        let error = read_with(&[("s.tsv", &[table.as_bytes(), b"1:2\t\xFF\tG\t1\n"].concat())], ScoreFiles::new(&[])).unwrap_err();
        assert!(error.contains("line 3: not UTF-8"), "{error}");
        assert!(read("s.tsv", "#only\n").unwrap_err().contains("no header line"));
        let error = read("s.tsv", "chr_name chr_position effect_allele\n").unwrap_err();
        assert!(error.contains("no 'effect_allele' column"), "{error}");
        let error = read_with(&[("a.tsv", table.as_bytes()), ("b.tsv", table.as_bytes())], ScoreFiles::new(&[])).unwrap_err();
        assert!(error.contains("Duplicate Score ID 'S'"), "{error}");
    }

    #[test]
    fn catalog_positions_come_from_the_build_that_is_known() {
        let columns = "chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\thm_chr\thm_pos";
        let text = catalog(columns, "1\t100\tA\tG\t0.5\t1\t900\n1\t200\tA\tG\t0.7\t\t\n");
        // Lifted over: the second row has no place in GRCh38, and its GRCh37 one is no substitute.
        let lifted = read("s.txt", &text).unwrap();
        assert_eq!(rows(&lifted), ["1:900 A G PGS_T 0.5"]);
        assert_eq!(skipped(&lifted), [(NO_POSITION, 1, vec![7])]);
        assert_eq!(lifted.unusable[0].unplaced, Rows { count: 1, weight: 0.7 });
        let same = read("s.txt", &text.replace("hg19", "GRCh38")).unwrap();
        assert_eq!(rows(&same), ["1:200 A G PGS_T 0.7", "1:900 A G PGS_T 0.5"]);
        let original = read("s.txt", &text.replace("#HmPOS_build=GRCh38\n", "")).unwrap();
        assert_eq!(rows(&original), ["1:100 A G PGS_T 0.5", "1:200 A G PGS_T 0.7"]);
    }

    #[test]
    fn weights_that_do_not_fit_are_read_by_groups_of_chromosomes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = [dir.path().join("a.tsv"), dir.path().join("b.tsv")];
        let header = "variant_id\teffect_allele\tother_allele";
        let a = format!("{header}\tB\tC\n2:7\tA\tG\t1\t2\nX:1\tA\tG\t3\t\n1:9\tAT\tA\t4\t5\n2:7\tG\tA\t\t6\n");
        std::fs::write(&paths[0], a).expect("write");
        std::fs::write(&paths[1], format!("{header}\tA\n2:7\tC\t.\t7\n1:9\tA\tG\t8\n3:1\tA\tG\t9\n")).expect("write");
        let files = ScoreFiles::new(&paths);
        let read = |most| {
            MOST_WEIGHTS.set(Some(most));
            let weights = Weights::read(&files, false).expect("read");
            MOST_WEIGHTS.set(None);
            let mut rows = Vec::new();
            for group in &weights.groups {
                rows.extend(weights.group(&files, group).expect("group").iter().map(|weight| describe(&weights, weight)));
            }
            (rows, weights)
        };
        let (rows, all) = read(9);
        assert_eq!((rows.len(), all.groups.len(), all.held.is_some()), (9, 1, true));
        assert_eq!(rows[..4], ["1:9 AT A B 4", "1:9 AT A C 5", "1:9 A G A 8", "2:7 A G B 1"]);
        // Chromosomes 1, 2, 3 and X have 3, 4, 1 and 1 weights.
        for (most, groups) in [(8, vec![0..=22, 23..=255]), (4, vec![0..=1, 2..=2, 3..=255]), (0, vec![0..=1, 2..=2, 3..=22, 23..=255])] {
            let (again, some) = read(most);
            assert_eq!((again, &some.groups, some.held.is_some()), (rows.clone(), &groups, false), "{most}");
            assert_eq!((&some.rows, some.chromosomes().collect::<Vec<_>>()), (&all.rows, vec![1, 2, 3, 23]));
        }

        // A row added between the readings, with a known score and alleles.
        let (_, some) = read(0);
        let more = std::fs::read_to_string(&paths[1]).expect("read") + "3:2\tA\tG\t9\n";
        std::fs::write(&paths[1], more).expect("write");
        assert!(some.group(&files, &(0..=1)).is_ok());
        assert!(some.group(&files, &(3..=22)).unwrap_err().contains("had 1 weights and now have 2"));
    }

    #[test]
    fn a_file_on_another_build_than_the_genotypes_is_refused() {
        let columns = "chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\thm_chr\thm_pos";
        let text = catalog(columns, "1\t100\tA\tG\t0.5\t1\t900\n");
        // Its positions are the harmonized ones, on GRCh38.
        let lifted = read("s.txt", &text).unwrap();
        let (grch37, grch38) = (Known::Named(GenomeBuild::Grch37, "header"), Known::Named(GenomeBuild::Grch38, "header"));
        let only_37 = Known::Only(GenomeBuild::Grch37, "1:248956423 is past the end".to_string());
        let neither = Known::Neither("too far".to_string());
        // No build has this place.
        let mut far = Reach::default();
        far.add(1, 250_000_000);
        assert_eq!((lifted.check_builds(&grch38, &far), lifted.check_builds(&Known::Either, &far)), (Ok(()), Ok(())));
        // --build is no help where a position speaks against the score's build.
        for (genotypes, why, help) in [
            (&grch37, "is on GRCh38, but the genotypes are on GRCh37 (header)", "state it with --build"),
            (&only_37, "are on GRCh37 (1:248956423", "If that position is wrong"),
            (&neither, "neither GRCh37 nor GRCh38: too far", "convert the genotypes to GRCh38"),
            (&Known::AtOdds("said to be on GRCh38, but".to_string()), "not clear: said to be on GRCh38", "to GRCh38 first."),
        ] {
            let error = lifted.check_builds(genotypes, &far).unwrap_err();
            assert!(error.contains(why) && error.contains(help), "{error}");
            assert_eq!(error.contains("--build"), genotypes == &grch37, "{error}");
        }
        let other = text.replace("PGS_T", "PGS_U").replace("#HmPOS_build=GRCh38\n", "");
        let original = read("s.txt", &other).unwrap();
        assert_eq!((original.check_builds(&grch37, &far), original.check_builds(&only_37, &far)), (Ok(()), Ok(())));
        assert!(original.check_builds(&grch38, &far).unwrap_err().contains("is on GRCh37, but the genotypes are on GRCh38 (header)"));
        let two = [("a.txt", text.as_bytes()), ("b.txt", other.as_bytes())];
        let error = read_with(&two, ScoreFiles::new(&[])).unwrap().check_builds(&Known::Either, &far).unwrap_err();
        assert!(error.contains("b.txt' is on GRCh37, but another score file is on GRCh38"), "{error}");

        let snps = |same, other| [SharedSnps { same, other }];
        assert_eq!(lifted.check_alleles(&snps(3, 2)), Ok(()));
        assert!(lifted.check_alleles(&snps(3, 20)).unwrap_err().contains("at 23 positions where both have a SNP, 3 have"));
        assert_eq!(lifted.settle_build(&Known::Either, &snps(40, 1)), Ok(()));
        assert_eq!(lifted.settle_build(&grch38, &snps(1, 0)), Ok(()));
        assert!(lifted.settle_build(&Known::Either, &snps(1, 0)).unwrap_err().contains("State theirs with --build"));
        // Positions cannot speak against a build whose lengths are not known, and so not for it.
        let oldest = read("s.txt", &other.replace("hg19", "hg18")).unwrap();
        assert_eq!((oldest.check_builds(&only_37, &far), oldest.check_builds(&neither, &far)), (Ok(()), Ok(())));
        assert!(oldest.check_builds(&grch37, &far).unwrap_err().contains("is on NCBI36"));
        let error = oldest.settle_build(&only_37, &snps(1, 0)).unwrap_err();
        assert!(error.contains("is on NCBI36. Use the score's file") && !error.contains("--build"), "{error}");
        assert_eq!(oldest.settle_build(&only_37, &snps(40, 0)), Ok(()));
        let unstated = read("s.tsv", "variant_id\teffect_allele\tother_allele\tS\n1:1\tA\tG\t1\n").unwrap();
        assert_eq!((unstated.check_builds(&grch37, &far), unstated.check_builds(&neither, &far)), (Ok(()), Ok(())));
        assert_eq!(unstated.settle_build(&Known::Either, &snps(1, 0)), Ok(()));
        assert_eq!(unstated.rows, [Rows { count: 1, weight: 1.0 }]);
    }

    #[test]
    fn catalog_rows_without_an_allele_pair_keep_what_they_have() {
        let columns = "effect_allele\teffect_weight\tvariant_description\thm_chr\thm_pos\thm_inferOtherAllele";
        let rows_text = "C\t-0.25\t\t1\t300\t\nA\t0.5\t\t1\t100\tG/T\nA\t0.75\t1:200:G:A\t1\t200\t\nT\t1\t1:400:G:A\t1\t400\t\n";
        let weights = read("s.txt", &catalog(columns, rows_text)).unwrap();
        assert_eq!(
            rows(&weights),
            ["1:100 A G/T PGS_T 0.5", "1:200 A G PGS_T 0.75", "1:300 C . PGS_T -0.25", "1:400 T . PGS_T 1"]
        );
        assert_eq!(other_allele_in_description("chr1:100:G:A", "g"), Some("A"));
        assert_eq!(other_allele_in_description("1:100:N:A", "A"), None);
        assert_eq!(other_allele_in_description("1:G:A", "A"), None);
    }

    #[test]
    fn rows_that_weigh_several_variants_refuse_their_file() {
        let columns = "effect_allele\tother_allele\teffect_weight\thm_chr\thm_pos\tis_interaction";
        let alone = "A\tG\t1\t1\t1\tFALSE\nA\tG\t-3\t1\t2\t\n";
        let joint = "A\tG\t-4\t1\t6\tTRUE\nA_x_G\t\t8\t\t\t1\n";
        let read = |rows: String, leave_out_joint_rows| {
            let options = ScoreFiles { leave_out_joint_rows, ..ScoreFiles::new(&[]) };
            read_with(&[("s.txt", catalog(columns, &rows).as_bytes())], options)
        };
        assert!(read(alone.to_string(), false).unwrap().joint_rows.is_empty());

        let error = read(format!("{alone}{joint}"), false).unwrap_err();
        assert!(error.contains("s.txt: 2 for an interaction (is_interaction)\n"), "{error}");
        assert!(error.contains("--leave-out-joint-rows"), "{error}");
        let left_out = read(format!("{alone}{joint}"), true).unwrap();
        assert_eq!(rows(&left_out), ["1:1 A G PGS_T 1", "1:2 A G PGS_T -3"]);
        // 4 + 8 of the 1 + 3 + 4 + 8 the rows weigh.
        let kinds = "2 for an interaction (is_interaction)".to_string();
        assert_eq!(left_out.joint_rows, [JointRows { score: "PGS_T".to_string(), rows: 2, kinds, share: 0.75 }]);
        assert_eq!(left_out.unusable[0].joint, Rows { count: 2, weight: 12.0 });
    }

    #[test]
    fn dominant_and_recessive_rows_are_two_halves() {
        let columns = "effect_allele\tother_allele\teffect_weight\thm_chr\thm_pos\tis_dominant\tis_recessive";
        let read = |rows: &str| read("s.txt", &catalog(columns, rows));
        let rows = "A\tG\t2\t1\t1\tTRUE\tFALSE\nA\tG\t0.3\t1\t2\tFalse\tTrue\nA\tG\t0.3\tY\t3\t1\t\nA\tG\t0.3\tMT\t4\t\t1\nA\tG\t5\t1\t5\t\t\n";
        let weights = read(rows).unwrap();
        let held = weights.held.iter().flatten();
        let halves: Vec<_> = held.map(|weight| (weight.position, weight.factor, weight.per_copy())).collect();
        assert_eq!(
            halves,
            [
                (1, Factor::HalfCopies, (1, 0)),
                (1, Factor::Unlike, (1, 0)),
                (2, Factor::HalfCopies, (15, -2)),
                (2, Factor::Unlike, (-15, -2)),
                (5, Factor::Copies, (5, 0)),
                // Of two written copies.
                (3, Factor::Copies, (15, -2)),
                (4, Factor::Copies, (15, -2)),
            ]
        );
        let error = read("A\tG\t2\t1\t1\tTRUE\tTRUE\n").unwrap_err();
        assert!(error.contains("line 6: the row is both dominant and recessive"), "{error}");
    }

    #[test]
    fn a_row_with_a_condition_refuses_its_file() {
        let columns = "effect_allele\tother_allele\teffect_weight\thm_chr\thm_pos\tinclusion_criteria";
        let read = |criterion: &str, leave_out_joint_rows| {
            let rows = format!("A\tG\t1\t1\t1\t\nA\tG\t3\t1\t2\t{criterion}\n");
            let options = ScoreFiles { leave_out_joint_rows, ..ScoreFiles::new(&[]) };
            read_with(&[("s.txt", catalog(columns, &rows).as_bytes())], options)
        };
        assert_eq!(rows(&read("", false).unwrap()), ["1:1 A G PGS_T 1", "1:2 A G PGS_T 3"]);
        let criterion = "Included if the person has no copy of A at 1:1";
        let error = read(criterion, false).unwrap_err();
        let kinds = "1 that count only under a condition (inclusion_criteria)".to_string();
        assert!(error.contains(&format!("s.txt: {kinds}\n")), "{error}");
        let left_out = read(criterion, true).unwrap();
        assert_eq!(rows(&left_out), ["1:1 A G PGS_T 1"]);
        assert_eq!(left_out.joint_rows, [JointRows { score: "PGS_T".to_string(), rows: 1, kinds, share: 0.75 }]);
    }

    #[test]
    fn a_score_of_genotype_weights_is_left_out_beside_others() {
        let text = catalog(
            "effect_allele\tother_allele\tdosage_0_weight\tdosage_1_weight\tdosage_2_weight\thm_chr\thm_pos",
            "A\tG\t0\t0.1\t0.3\t1\t100\n",
        );
        assert!(read("s.txt", &text).is_err());
        let table = b"variant_id\teffect_allele\tother_allele\tS\n1:1\tA\tG\t1\n";
        let weights = read_with(&[("a.txt", text.as_bytes()), ("b.tsv", table)], ScoreFiles::new(&[])).unwrap();
        assert_eq!(weights.names, ["S"]);
    }

    #[test]
    fn a_copy_on_y_and_mt_has_half_of_the_weight() {
        let table = "variant_id\teffect_allele\tother_allele\tA\nX:1\tA\tG\t0.3\nY:1\tA\tG\t-0.3\nMT:1\tA\tG\t40\n";
        let weights = read("s.tsv", table).unwrap();
        let per_copy: Vec<_> = weights.held.iter().flatten().map(|weight| (weight.chromosome, weight.per_copy())).collect();
        assert_eq!(per_copy, [(23, (3, -1)), (24, (-15, -2)), (26, (2, 1))]);
    }

    #[test]
    fn a_region_keeps_its_score_s_weights_inside_it() {
        let table = b"variant_id\teffect_allele\tother_allele\tA\tB\tC\n1:10\tA\tG\t1\t2\t3\n1:20\tA\tG\t4\t5\t6\n";
        let region = |start, end| GenomicRegion { chromosome: 1, start, end };
        let regions = HashMap::from([("A".to_string(), region(15, 25)), ("C".to_string(), region(30, 40))]);
        let weights = read_with(&[("s.tsv", table)], ScoreFiles { regions: Some(&regions), ..ScoreFiles::new(&[]) }).unwrap();
        assert_eq!(rows(&weights), ["1:10 A G B 2", "1:20 A G A 4", "1:20 A G B 5"]);
        assert_eq!(weights.empty_regions, ["C"]);
        assert_eq!(weights.left_out.len(), 3);
        assert!(weights.left_out.iter().all(|(_, why)| *why == Unmatched::OutsideRegion));
    }

    #[test]
    fn every_encoding_of_a_file_of_many_blocks_reads_alike() {
        // Over two blocks, and many BGZF members, in descending order with one bad row near the end.
        let mut text = String::from("variant_id\teffect_allele\tother_allele\tS\n");
        for i in 0..120_000 {
            text.push_str(&format!("1:{}\tA\tG\t0.{i:06}\n", 1_000_000 - i));
        }
        text.push_str("HLA:1\tA\tG\t1\n");
        assert!(text.len() > 2 * BLOCK_BYTES);
        let plain = read("s.tsv", &text).unwrap();
        let held = plain.held.as_ref().unwrap();
        assert_eq!(held.len(), 120_000);
        assert!(held.is_sorted_by_key(Weight::key));
        assert_eq!(skipped(&plain), [(NO_POSITION, 1, vec![120_002])]);
        for (name, bytes) in [("s.tsv.gz", gzip(text.as_bytes())), ("s.tsv", bgzf(text.as_bytes()))] {
            let read = read_with(&[(name, &bytes)], ScoreFiles::new(&[])).unwrap();
            assert_eq!(rows(&read), rows(&plain), "{name}");
            assert_eq!(skipped(&read), skipped(&plain), "{name}");
        }
        let truncated = gzip(text.as_bytes());
        assert!(read_with(&[("s.tsv.gz", &truncated[..truncated.len() / 2])], ScoreFiles::new(&[])).is_err());
    }
}
