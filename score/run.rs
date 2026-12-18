//! A run of `gnomon score`: the weights of its score files, met by the rows of a [`CallSource`] and
//! added up for each person.

use crate::assembly::{Reach, find_build};
use crate::calls::{CallSource, Chrom};
use crate::filters::FailedFilters;
use crate::keep::kept_people;
use crate::pipeline_error::PipelineError;
use crate::score::blocks::BlockPartition;
use crate::score::budget::MemoryBudget;
use crate::score::columns::Columns;
use crate::score::engine::{Settings, Sums};
use crate::score::exact::WeightSpan;
use crate::score::join::{Counts, Found, Join};
use crate::score::site::Strand;
use crate::score::types::{JointRows, ScoreFiles};
use crate::score::unmatched::{Coverage, EffectOnlyMatches};
use crate::score::weights::Weights;
use ahash::AHashSet;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

pub use crate::score::engine::{Dispatch, Split};

/// What a run may be asked for besides its scores and genotypes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    /// The file that lists the people to score (`--keep`).
    pub keep: Option<&'a Path>,
    /// The blocks whose parts of each score get columns of their own (`--blocks`), and how many there
    /// may be.
    pub blocks: Option<&'a BlockPartition>,
    pub blocks_max: Option<usize>,
    /// Where to write the weights that add no variant to their score (`--unmatched-report`).
    pub unmatched_report: Option<&'a Path>,
    /// How to compute, which alters no value.
    pub dispatch: Dispatch,
    pub split: Split,
}

/// The finished columns of a run. With blocks, a score's columns are its own and those of its blocks.
pub struct Scored {
    pub people: Vec<String>,
    pub scores: Vec<String>,
    pub columns: Vec<String>,
    /// The variants of each column, and those of them that each person has no call of: person by
    /// person, a count for each column.
    pub variants: Vec<u32>,
    pub missing: Vec<u32>,
    pub coverage: Coverage,
    /// The scores that lack their joint rows.
    pub joint_rows: Vec<JointRows>,
    /// The scores that `gnomon adapt` changed, each with the version of its table.
    pub moves: Vec<(String, String)>,
    /// The filters that the records read had failed.
    pub failed_filters: FailedFilters,
    arithmetic: Columns,
    cells: Vec<i64>,
}

impl Scored {
    /// The exact sum of a column for a person, rounded once.
    pub fn sum(&self, person: usize, column: usize) -> f64 {
        self.quotient(person, column, 1)
    }

    /// That sum divided by the variants it counts, and rounded once; 0 where it counts none.
    pub fn average(&self, person: usize, column: usize) -> f64 {
        self.quotient(person, column, self.variants[column] - self.missing[person * self.columns.len() + column])
    }

    fn quotient(&self, person: usize, column: usize, divisor: u32) -> f64 {
        let lanes = self.arithmetic.lanes();
        self.arithmetic.quotient(column, &self.cells[person * lanes..(person + 1) * lanes], divisor)
    }
}

/// Scores the genotypes of `source` with the weights of `files`.
pub fn score(
    source: &mut dyn CallSource,
    files: &ScoreFiles,
    options: &Options<'_>,
) -> Result<Scored, Box<dyn Error + Send + Sync>> {
    let Options { keep, blocks, blocks_max, unmatched_report, dispatch, split } = *options;
    let samples = source.samples();
    let everyone = samples.len();
    let kept = kept_people(keep, samples.iter().map(|sample| sample.iid.as_str()))?;
    let people: Vec<String> = kept.iter().map(|&place| samples[place].iid.clone()).collect();
    if let Some(iid) = repeated(&people) {
        return Err(format!("Several people of the genotypes have the IID '{iid}', and the results could not tell them apart.").into());
    }

    let weights = Weights::read(files, unmatched_report.is_some())?;
    weights.report();
    let (stated, header, mut reach) = (files.genome_build, source.build(), Reach::default());
    weights.check_builds(&find_build(stated, header, &reach), &reach)?;

    let scores = weights.names.len();
    if let Some(blocks) = blocks {
        blocks.check_block_budget(blocks_max, scores, people.len())?;
    }
    let per_score = blocks.map_or(1, BlockPartition::columns_per_score);
    let columns = blocks.map_or_else(|| weights.names.clone(), |blocks| blocks.column_names(&weights.names));
    // The column of a block has room for all of its score.
    let spans: Vec<WeightSpan> =
        weights.spans.iter().flat_map(|span| std::iter::repeat_n(span, per_score)).cloned().collect();
    let arithmetic = Columns::new(&spans, source.unit());
    drop(spans);

    let places: Option<Vec<u32>> = keep.map(|_| kept.iter().map(|&place| place as u32).collect());
    let (mut counts, mut found) = (Counts::new(scores, columns.len()), Found::new(unmatched_report.is_some()));
    let passed = AtomicU64::new(0);
    let (mut failed_filters, mut in_blocks) = (FailedFilters::default(), 0);
    // The strand of each score's A/T and C/G rows is known once all its rows were seen. Few scores have them on
    // another than the one written, and only those are summed again.
    let mut strands = vec![Strand::default(); scores];
    let mut again: Option<Vec<bool>> = None;
    let sums = with_progress(&passed, weights.count(), || {
        let mut started: Option<(MemoryBudget, Sums<'_>)> = None;
        loop {
            for group in &weights.groups {
                let mut held = weights.group(files, group)?;
                if let Some(again) = &again {
                    held = Cow::Owned(held.iter().filter(|weight| again[weight.column as usize]).copied().collect());
                }
                // The budget is read with weights in memory, and before there are sums.
                let (budget, sums) = started
                    .get_or_insert_with(|| (MemoryBudget::default(), Sums::new(&arithmetic, everyone, places.as_deref())));
                let settings = Settings { budget: *budget, dispatch, split, passed: &passed };
                let join =
                    Join::new(&held, weights.pairs(), scores, people.len(), blocks, unmatched_report.is_some()).on(&strands);
                let (matched, mut here) = sums.add(source, &join, &settings)?;
                for (chrom, highest) in source.highest() {
                    if let Some(chromosome) = chrom.number() {
                        reach.add(chromosome, u64::from(*highest));
                    }
                }
                weights.check_builds(&find_build(stated, header, &reach), &reach)?;
                if let Some(filters) = source.failed_filters().filter(|_| again.is_none()) {
                    failed_filters.merge(filters);
                }
                if let Some(covered) = source.in_blocks().filter(|covered| !covered.is_empty()) {
                    let lie_there = here.lie_in_blocks(&held, covered);
                    in_blocks += if again.is_none() { lie_there } else { 0 };
                }
                if again.is_some() {
                    // The first pass told of every call that disagrees with another.
                    here.conflicts = Default::default();
                }
                counts.merge(&matched);
                found.merge(here);
            }
            if again.is_some() {
                break;
            }
            let known: Vec<Strand> = counts.strands.iter().map(|rows| rows.strand()).collect();
            let changed: Vec<bool> =
                known.iter().zip(&counts.strands).map(|(&strand, rows)| strand != Strand::Written && rows.either > 0).collect();
            if !changed.contains(&true) {
                break;
            }
            strands = known;
            let columns: Vec<bool> = changed.iter().flat_map(|&changed| std::iter::repeat_n(changed, per_score)).collect();
            started.as_mut().expect("the chromosomes are in one group at least").1.clear(&columns);
            let rows = weights.rows.iter().zip(&changed).filter(|(_, changed)| **changed).map(|(rows, _)| rows.count);
            passed.store(weights.count().saturating_sub(rows.sum()), Ordering::Relaxed);
            counts.clear(&changed);
            found.clear(&changed);
            again = Some(changed);
        }
        Ok::<_, Box<dyn Error + Send + Sync>>(started.expect("the chromosomes are in one group at least").1)
    })?;
    let Sums { cells, missing, .. } = sums;

    let mut effect_only = EffectOnlyMatches::default();
    counts.effect_only.iter().for_each(|rows| effect_only.merge(rows));
    effect_only.report();
    found.conflicts.report();
    if in_blocks > 0 {
        eprintln!(
            "> Warning: {in_blocks} of {} weights are not scored: they lie inside reference blocks of this gVCF, which give the calls there but not the base the reference holds. To score them, give the genome the file was called on: --reference GENOME.fa",
            weights.rows.iter().map(|rows| rows.count).sum::<u64>()
        );
    }
    if let (Some(path), Some(mut report)) = (unmatched_report, found.unmatched) {
        for (weight, reason) in &weights.left_out {
            let (effect, other) = &weights.pairs()[weight.pair as usize];
            report.add(weight.column as usize, weight.key(), (effect, other), *reason, 0);
        }
        report.write(path, &weights.names).map_err(|error| format!("Could not write '{}': {error}", path.display()))?;
        eprintln!("> Unmatched score rows written to {}", path.display());
    }
    weights.check_alleles(&counts.snps)?;
    if counts.variants.iter().all(|&variants| variants == 0) {
        return Err(why_nothing_matched(source, &weights)?.into());
    }
    weights.settle_build(&find_build(stated, header, &reach), &counts.snps)?;
    Ok(Scored {
        people,
        columns,
        variants: counts.variants,
        missing,
        coverage: Coverage { all: weights.rows, matched: counts.rows, strands: counts.strands },
        scores: weights.names,
        joint_rows: weights.joint_rows,
        moves: weights.moves,
        failed_filters,
        arithmetic,
        cells,
    })
}

/// An IID that several of `people` have.
fn repeated(people: &[String]) -> Option<&String> {
    let mut seen = AHashSet::with_capacity(people.len());
    people.iter().find(|iid| !seen.insert(iid.as_str()))
}

/// Does `work`, and says every ten seconds how many of its `total` weights it has `passed`.
fn with_progress<T>(passed: &AtomicU64, total: u64, work: impl FnOnce() -> T) -> T {
    std::thread::scope(|scope| {
        let (working, ended) = channel::<()>();
        scope.spawn(move || {
            while ended.recv_timeout(Duration::from_secs(10)) == Err(RecvTimeoutError::Timeout) {
                let passed = passed.load(Ordering::Relaxed);
                eprintln!("> Progress: {passed}/{total} weights ({}%)", 100 * passed / total.max(1));
            }
        });
        let result = work();
        drop(working);
        result
    })
}

/// Why no weight met a variant, as far as the chromosomes of the two sides tell.
fn why_nothing_matched(source: &mut dyn CallSource, weights: &Weights) -> Result<String, PipelineError> {
    let whole = |chrom: Chrom| if chrom == Chrom::Number(25) { Chrom::Number(23) } else { chrom };
    let genotypes: BTreeSet<Chrom> = source.loci()?.into_iter().map(|(chrom, _)| whole(chrom)).collect();
    let scores: BTreeSet<Chrom> = weights.chromosomes().map(Chrom::Number).collect();
    let list = |chroms: &BTreeSet<Chrom>| chroms.iter().map(Chrom::to_string).collect::<Vec<_>>().join(", ");
    let why = if genotypes.is_empty() {
        "The genotypes hold no variant.".to_string()
    } else if scores.is_empty() {
        "The score files hold no weight that has a position and lies in its score's region.".to_string()
    } else if genotypes.is_disjoint(&scores) {
        format!("They share no chromosome: the genotypes are on {}, and the scores on {}.", list(&genotypes), list(&scores))
    } else {
        "They share chromosomes, so they may be on different genome builds, or write their alleles in different ways."
            .to_string()
    };
    Ok(format!("No row of the score files names a variant of the genotypes. {why}"))
}

#[cfg(test)]
mod variant_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::BedCalls;
    use crate::score::weights::MOST_WEIGHTS;
    use std::path::PathBuf;

    /// Two scores of 60 variants on three chromosomes, for nine people whose calls follow a pattern with
    /// missing ones, against sums worked out person by person. Some people alone, the weights of one
    /// chromosome at a time, and parts by chromosome all give the same numbers.
    #[test]
    fn people_groups_and_blocks_leave_each_sum_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name);
        let code = |row: usize, person: usize| ((row * 7 + person * 5 + row * person / 3) % 4) as u8;
        let place = |row: usize| (1 + row / 20, 100 + 10 * (row % 20));
        let weight = |row: usize| (row as i64 - 25) * 3;
        let (mut bim, mut bed) = (String::new(), vec![0x6c, 0x1b, 1]);
        let mut table = "variant_id\teffect_allele\tother_allele\tFIRST\tSECOND\n".to_string();
        for row in 0..60 {
            let (chromosome, position) = place(row);
            bim += &format!("{chromosome}\tv{row}\t0\t{position}\tG\tA\n");
            bed.extend((0..9).collect::<Vec<_>>().chunks(4).map(|four| {
                four.iter().rev().fold(0u8, |byte, &person| byte << 2 | code(row, person))
            }));
            let second = if row % 3 == 0 { "0.5" } else { "" };
            table += &format!("{chromosome}:{position}\tG\tA\t{}e-2\t{second}\n", weight(row));
        }
        std::fs::write(path("g.bim"), bim).unwrap();
        std::fs::write(path("g.bed"), bed).unwrap();
        let fam: String = (0..9).map(|person| format!("F P{person} 0 0 0 -9\n")).collect();
        std::fs::write(path("g.fam"), fam).unwrap();
        std::fs::write(path("keep.txt"), "P7\nP2\n").unwrap();
        let files = [path("scores.tsv")];
        std::fs::write(&files[0], table).unwrap();

        // The first allele of a .bim is the one a code of 0 has two of.
        let copies = |row, person| [Some(2), None, Some(1), Some(0)][usize::from(code(row, person))];
        let expected = |person: usize, second: bool, rows: std::ops::Range<usize>| {
            let of_score = rows.filter(|row| !second || row % 3 == 0);
            let doses: Vec<(i64, Option<i64>)> = of_score.map(|row| (weight(row), copies(row, person))).collect();
            let hundredths: i64 = doses
                .iter()
                .filter_map(|&(weight, copies)| Some(copies? * if second { 50 } else { weight }))
                .sum();
            let missing = doses.iter().filter(|(_, copies)| copies.is_none()).count() as u32;
            (hundredths as f64 / 100.0, missing, doses.len() as u32)
        };
        let run = |options: Options<'_>| {
            let mut source = BedCalls::open(&[path("g")]).unwrap();
            score(&mut source, &ScoreFiles::new(&files), &options).unwrap()
        };
        let check = |scored: &Scored, person: usize, place: usize, column: usize, expected: (f64, u32, u32)| {
            let (sum, missing, variants) = expected;
            assert_eq!(scored.sum(place, column), sum, "P{person}, {}", scored.columns[column]);
            assert_eq!(scored.missing[place * scored.columns.len() + column], missing);
            assert_eq!(scored.variants[column], variants);
            let used = f64::from(variants - missing).max(1.0);
            let average = scored.average(place, column);
            assert!((average - sum / used).abs() <= 1e-15 * average.abs(), "{average} is not {sum}/{used}");
        };

        let keep = path("keep.txt");
        for most in [None, Some(20)] {
            MOST_WEIGHTS.set(most);
            for (keep, people) in [(None, (0..9).collect::<Vec<_>>()), (Some(&*keep), vec![2, 7])] {
                let scored = run(Options { keep, ..Options::default() });
                assert_eq!(scored.columns, ["FIRST", "SECOND"]);
                assert_eq!(scored.people, people.iter().map(|person| format!("P{person}")).collect::<Vec<_>>());
                for (at, &person) in people.iter().enumerate() {
                    check(&scored, person, at, 0, expected(person, false, 0..60));
                    check(&scored, person, at, 1, expected(person, true, 0..60));
                }
            }
            let blocks = BlockPartition::chromosomes();
            let scored = run(Options { blocks: Some(&blocks), ..Options::default() });
            let per_score = blocks.columns_per_score();
            for person in 0..9 {
                for (score, second) in [false, true].into_iter().enumerate() {
                    check(&scored, person, person, score * per_score, expected(person, second, 0..60));
                    for chromosome in 1..=3 {
                        // Its place after the score's own column and that of what no block holds.
                        let rows = 20 * (chromosome - 1)..20 * chromosome;
                        check(&scored, person, person, score * per_score + 1 + chromosome, expected(person, second, rows));
                    }
                }
            }
        }
        MOST_WEIGHTS.set(None);
    }

    /// A run that matches nothing says what the two sides have, and one with two people of a name
    /// doesn't start.
    #[test]
    fn a_run_without_a_match_or_with_a_name_twice_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, bytes: &[u8]| {
            let path: PathBuf = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        write("g.bed", &[0x6c, 0x1b, 1, 0b1110]);
        write("g.bim", b"1\tv\t0\t100\tG\tA\n");
        write("g.fam", b"F A 0 0 0 -9\nF B 0 0 0 -9\n");
        let refusal = |row: &str| {
            let files = [write("s.tsv", format!("variant_id\teffect_allele\tother_allele\tS\n{row}\tG\tA\t1\n").as_bytes())];
            let mut source = BedCalls::open(&[dir.path().join("g")]).unwrap();
            score(&mut source, &ScoreFiles::new(&files), &Options::default()).map(|scored| scored.sum(0, 0)).map_err(|error| error.to_string())
        };
        assert_eq!(refusal("1:100"), Ok(1.0));
        let other_chromosome = refusal("2:100").unwrap_err();
        assert!(other_chromosome.contains("the genotypes are on 1, and the scores on 2"), "{other_chromosome}");
        let other_place = refusal("1:101").unwrap_err();
        assert!(other_place.contains("different genome builds"), "{other_place}");
        write("g.fam", b"F A 0 0 0 -9\nG A 0 0 0 -9\n");
        let twice = refusal("1:100").unwrap_err();
        assert!(twice.contains("have the IID 'A'"), "{twice}");
    }
}
