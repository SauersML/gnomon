//! Places people on the axes of a fitted PCA model.
//!
//! With `V` the loadings of the variants a person has calls for, and `y` their
//! standardized calls, their coordinates are the least-squares solution
//! `(VᵀV)⁻¹ Vᵀy`. Variants without a call drop out of both factors, so a gap makes
//! a coordinate noisier but does not pull it towards zero. How much noisier is
//! reported for every person, and a person whose calls leave an axis open gets no
//! coordinates at all.
//!
//! A person's coordinates have the same bits whoever is projected with them, on any
//! number of threads: terms are added in groups of four and blocks of [`BLOCK`]
//! variants whatever the division of the work.

use super::matching::Match;
use super::projection_model::{ProjectionModel, add_outer, triangle};
use crate::genotype_table::{
    REGISTER_COLUMNS, SAMPLE_TILE, TABLE_BUDGET_BYTES, TABLE_ROWS, VARIANTS_PER_TABLE,
    accumulate_rows, add_row, build_table, consecutive_keys, table_columns,
};
use rayon::prelude::*;
use std::array;
use std::ops::Range;

/// Matched variants summed on their own before they join a person's total.
pub(crate) const BLOCK: usize = 256;
/// People who share one set of lookup tables.
pub(crate) const PEOPLE: usize = 4 * SAMPLE_TILE;
/// Fewest people for whom building the tables pays.
const TABLE_PEOPLE: usize = 128;
/// People whose missing calls are counted together.
const GAP_PEOPLE: usize = 256;
/// Information about an axis, given the axes before it, below which a person's
/// calls do not determine it, as a share of the model's mean per axis.
const MIN_INFORMATION: f64 = 1.0e-5;

/// Genotypes of consecutive matched variants, a row each, over every person of the
/// dataset. Both count the second allele of the dataset's record.
pub(crate) enum Rows<'a> {
    /// PLINK 1 `.bed` codes, four people to a byte.
    Calls(Vec<&'a [u8]>),
    /// Copies of the allele, NaN for missing.
    Dosages(Vec<&'a [f64]>),
}

/// A variant as its calls enter the sums.
struct Term<'m> {
    loadings: &'m [f64],
    mean: f64,
    factor: f64,
    swapped: bool,
}

impl<'m> Term<'m> {
    fn new(model: &'m ProjectionModel, found: &Match) -> Self {
        let variant = model.variant(found.row);
        Self {
            loadings: variant.loadings,
            mean: variant.mean,
            factor: variant.factor,
            swapped: found.swapped,
        }
    }

    /// The standardized value of a dosage, zero for a missing one.
    fn value(&self, dosage: f64) -> f64 {
        if dosage.is_nan() {
            return 0.0;
        }
        let dosage = if self.swapped { 2.0 - dosage } else { dosage };
        (dosage - self.mean) * self.factor
    }

    /// [`Self::value`] of each `.bed` code.
    fn code_values(&self) -> [f64; 4] {
        [0.0, f64::NAN, 1.0, 2.0].map(|dosage| self.value(dosage))
    }
}

/// The sums of a group of people over all matched variants so far.
pub(crate) struct Projector<'m> {
    model: &'m ProjectionModel,
    people: Range<usize>,
    /// `Vᵀy`, the components of each person together.
    sums: Vec<f64>,
    missing: Vec<u32>,
    /// `Σ vvᵀ` over each person's missing calls, for [`GAP_PEOPLE`] people a
    /// vector, which stays empty while they miss nothing.
    gaps: Vec<Vec<f64>>,
    rows: Vec<usize>,
}

impl<'m> Projector<'m> {
    /// `people` are those of the dataset to project, from a multiple of [`PEOPLE`].
    pub fn new(model: &'m ProjectionModel, people: Range<usize>) -> Self {
        assert_eq!(people.start % PEOPLE, 0);
        Self {
            model,
            sums: vec![0.0; people.len() * model.components()],
            missing: vec![0; people.len()],
            gaps: vec![Vec::new(); people.len().div_ceil(GAP_PEOPLE)],
            rows: Vec::new(),
            people,
        }
    }

    /// Forgets every variant added.
    pub fn restart(&mut self) {
        *self = Self::new(self.model, self.people.clone());
    }

    /// Adds the next matched variants. Every call but the last must bring a multiple
    /// of [`BLOCK`].
    pub fn add(&mut self, matches: &[Match], rows: &Rows<'_>) {
        assert_eq!(self.rows.len() % BLOCK, 0, "a short block must be the last");
        self.rows.extend(matches.iter().map(|found| found.row));
        let (model, k) = (self.model, self.model.components());
        let first = self.people.start;
        self.sums
            .par_chunks_mut(PEOPLE * k)
            .enumerate()
            .for_each(|(tile, totals)| {
                let start = first + tile * PEOPLE;
                let people = start..start + totals.len() / k;
                let blocks: Vec<Vec<f64>> = (0..matches.len().div_ceil(BLOCK))
                    .into_par_iter()
                    .map(|block| {
                        let block = block * BLOCK..((block + 1) * BLOCK).min(matches.len());
                        let terms: Vec<Term<'_>> = matches[block.clone()]
                            .iter()
                            .map(|found| Term::new(model, found))
                            .collect();
                        let mut sums = vec![0.0; people.len() * k];
                        match rows {
                            Rows::Calls(rows) => {
                                add_calls(&terms, &rows[block], people.clone(), k, &mut sums);
                            }
                            Rows::Dosages(rows) => {
                                let rows = &rows[block];
                                add_directly(
                                    &terms,
                                    people.clone(),
                                    k,
                                    &mut sums,
                                    |term, person| terms[term].value(rows[term][person]),
                                );
                            }
                        }
                        sums
                    })
                    .collect();
                for block in &blocks {
                    add_row(totals, block);
                }
            });
        self.add_gaps(matches, rows);
    }

    fn add_gaps(&mut self, matches: &[Match], rows: &Rows<'_>) {
        let (model, size) = (self.model, triangle(self.model.components()));
        let first = self.people.start;
        self.gaps
            .par_iter_mut()
            .zip(self.missing.par_chunks_mut(GAP_PEOPLE))
            .enumerate()
            .for_each(|(tile, (gaps, missing))| {
                let start = first + tile * GAP_PEOPLE;
                let count = missing.len();
                let mut add = |person: usize, row: usize| {
                    if gaps.is_empty() {
                        gaps.resize(count * size, 0.0);
                    }
                    missing[person] += 1;
                    let gap = &mut gaps[person * size..(person + 1) * size];
                    add_outer(gap, model.variant(row).loadings);
                };
                for (index, found) in matches.iter().enumerate() {
                    match rows {
                        Rows::Calls(rows) => {
                            let codes = &rows[index][start / 4..(start + count).div_ceil(4)];
                            for (at, codes) in codes.chunks(8).enumerate() {
                                let mut word = [0; 8];
                                word[..codes.len()].copy_from_slice(codes);
                                let word = u64::from_le_bytes(word);
                                let mut gaps = word & !(word >> 1) & 0x5555_5555_5555_5555;
                                while gaps != 0 {
                                    let person = at * 32 + gaps.trailing_zeros() as usize / 2;
                                    if person < count {
                                        add(person, found.row);
                                    }
                                    gaps &= gaps - 1;
                                }
                            }
                        }
                        Rows::Dosages(rows) => {
                            for (person, dosage) in
                                rows[index][start..start + count].iter().enumerate()
                            {
                                if dosage.is_nan() {
                                    add(person, found.row);
                                }
                            }
                        }
                    }
                }
            });
    }

    /// Solves for everyone's coordinates. `constant` lists model variants outside the
    /// dataset at which everyone has the dosage given.
    pub fn finish(self, constant: &[(usize, f64)]) -> Result<Projection, String> {
        let (model, k) = (self.model, self.model.components());
        let mut shift = vec![0.0; k];
        for &(row, dosage) in constant {
            let variant = model.variant(row);
            let value = (dosage - variant.mean) * variant.factor;
            for (sum, loading) in shift.iter_mut().zip(variant.loadings) {
                *sum += value * loading;
            }
        }
        let mut rows = self.rows;
        rows.extend(constant.iter().map(|&(row, _)| row));

        let whole = model.gram();
        let mean = (0..k).map(|axis| whole[diagonal(k, axis)]).sum::<f64>() / k as f64;
        let floor = MIN_INFORMATION * mean;
        let information = information(model, &mut rows)?;
        let best = Factor::new(whole.to_vec(), k, floor).map(|factor| factor.variances());
        let noise = |factor: &Factor| {
            best.as_ref().map_or(f64::INFINITY, |best| {
                let ratios = factor
                    .variances()
                    .into_iter()
                    .zip(best)
                    .map(|(own, best)| own / best);
                ratios.fold(0.0, f64::max).sqrt()
            })
        };
        let shared = Factor::new(information.clone(), k, floor);
        let shared_noise = shared.as_ref().map_or(f64::INFINITY, noise);
        // Solving with a matrix that is the identity up to the rounding of its own
        // sums would only add that rounding to the scores.
        let solved = rows.len() == model.n_variants() && is_identity(whole, k, rows.len());

        let mut scores = self.sums;
        let size = triangle(k);
        let noise: Vec<f64> = scores
            .par_chunks_exact_mut(k)
            .enumerate()
            .map(|(person, scores)| {
                for (score, shift) in scores.iter_mut().zip(&shift) {
                    *score += shift;
                }
                if self.missing[person] == 0 {
                    match &shared {
                        Some(factor) if !solved => factor.solve(scores),
                        Some(_) => {}
                        None => scores.fill(f64::NAN),
                    }
                    return shared_noise;
                }
                let gap = &self.gaps[person / GAP_PEOPLE][person % GAP_PEOPLE * size..][..size];
                let own = information
                    .iter()
                    .zip(gap)
                    .map(|(all, gap)| all - gap)
                    .collect();
                match Factor::new(own, k, floor) {
                    Some(factor) => {
                        factor.solve(scores);
                        noise(&factor)
                    }
                    None => {
                        scores.fill(f64::NAN);
                        f64::INFINITY
                    }
                }
            })
            .collect();
        let used = rows.len();
        Ok(Projection {
            components: k,
            scores,
            used: self
                .missing
                .iter()
                .map(|&missing| used - missing as usize)
                .collect(),
            noise,
        })
    }
}

/// Where people landed.
#[derive(Debug)]
pub struct Projection {
    pub components: usize,
    /// The components of each person together, NaN for a person whose calls do not
    /// determine them.
    pub scores: Vec<f64>,
    /// Model variants each person has a call for.
    pub used: Vec<usize>,
    /// How many times larger the standard error of a person's coordinate is than with
    /// every variant of the model, for the coordinate where that is most.
    pub noise: Vec<f64>,
}

/// Adds four standardized calls times their loadings to a person's sums.
#[inline(always)]
fn add_group(sums: &mut [f64], values: [f64; 4], loadings: [&[f64]; 4]) {
    let k = sums.len();
    let [a, b, c, d] = loadings.map(|loadings| &loadings[..k]);
    let [u, v, w, x] = values;
    for axis in 0..k {
        sums[axis] += ((u * a[axis] + v * b[axis]) + w * c[axis]) + x * d[axis];
    }
}

/// Adds the variants person by person, with `value` of a term and a person.
#[inline(always)]
fn add_directly(
    terms: &[Term<'_>],
    people: Range<usize>,
    k: usize,
    sums: &mut [f64],
    value: impl Fn(usize, usize) -> f64,
) {
    for (group, members) in terms.chunks(VARIANTS_PER_TABLE).enumerate() {
        let loadings = array::from_fn(|member| members.get(member).unwrap_or(&members[0]).loadings);
        for (person, sums) in people.clone().zip(sums.chunks_exact_mut(k)) {
            let values = array::from_fn(|member| {
                if member < members.len() {
                    value(group * VARIANTS_PER_TABLE + member, person)
                } else {
                    0.0
                }
            });
            add_group(sums, values, loadings);
        }
    }
}

fn add_calls(terms: &[Term<'_>], rows: &[&[u8]], people: Range<usize>, k: usize, sums: &mut [f64]) {
    let values: Vec<[f64; 4]> = terms.iter().map(Term::code_values).collect();
    if people.len() < TABLE_PEOPLE {
        add_directly(terms, people, k, sums, |term, person| {
            values[term][usize::from(rows[term][person / 4] >> (2 * (person % 4)) & 3)]
        });
        return;
    }
    // Each group of four variants has 256 combinations of calls, and a table of the
    // sums `add_group` would form for them, in the same order of additions.
    let width = table_columns(k);
    let table_len = TABLE_ROWS * width;
    let pass = VARIANTS_PER_TABLE * (TABLE_BUDGET_BYTES / (8 * table_len)).max(1);
    let mut tables = Vec::new();
    let mut keys = Vec::new();
    for start in (0..terms.len()).step_by(pass) {
        let pass = start..(start + pass).min(terms.len());
        let groups = pass.len().div_ceil(VARIANTS_PER_TABLE);
        tables.resize(groups * table_len, 0.0);
        for (group, table) in tables[..groups * table_len]
            .chunks_exact_mut(table_len)
            .enumerate()
        {
            let mut calls = vec![0.0; VARIANTS_PER_TABLE * 4 * width];
            let group = start + group * VARIANTS_PER_TABLE;
            for term in group..(group + VARIANTS_PER_TABLE).min(terms.len()) {
                for (code, value) in values[term].iter().enumerate() {
                    let at = ((term - group) * 4 + code) * width;
                    for (call, loading) in calls[at..at + k].iter_mut().zip(terms[term].loadings) {
                        *call = value * loading;
                    }
                }
            }
            build_table(&calls, width, table);
        }
        for (tile, sums) in sums.chunks_mut(SAMPLE_TILE * k).enumerate() {
            let first = people.start + tile * SAMPLE_TILE;
            let count = sums.len() / k;
            keys.resize(groups * count, 0);
            let keys = &mut keys[..groups * count];
            for (rows, keys) in rows[pass.clone()]
                .chunks(VARIANTS_PER_TABLE)
                .zip(keys.chunks_exact_mut(count))
            {
                consecutive_keys(rows, first, keys);
            }
            if k <= REGISTER_COLUMNS {
                accumulate_rows(keys, groups, &tables, k, sums);
                continue;
            }
            for (keys, table) in keys.chunks_exact(count).zip(tables.chunks_exact(table_len)) {
                for (&key, sums) in keys.iter().zip(sums.chunks_exact_mut(k)) {
                    add_row(sums, &table[usize::from(key) * width..][..k]);
                }
            }
        }
    }
}

/// `Σ vvᵀ` over the model variants `rows`, which it sorts.
fn information(model: &ProjectionModel, rows: &mut [usize]) -> Result<Vec<f64>, String> {
    let size = triangle(model.components());
    rows.par_sort_unstable();
    if let Some(pair) = rows.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(format!(
            "the genotypes list the variant at position {} twice, under two names of its chromosome",
            model.positions()[pair[0]]
        ));
    }
    let sum = |rows: &[usize]| {
        let parts: Vec<Vec<f64>> = rows
            .par_chunks(4096)
            .map(|rows| {
                let mut part = vec![0.0; size];
                for &row in rows {
                    add_outer(&mut part, model.variant(row).loadings);
                }
                part
            })
            .collect();
        parts.iter().fold(vec![0.0; size], |mut sum, part| {
            add_row(&mut sum, part);
            sum
        })
    };
    if rows.len() * 2 < model.n_variants() {
        return Ok(sum(&*rows));
    }
    let mut present = rows.iter().copied().peekable();
    let absent: Vec<usize> = (0..model.n_variants())
        .filter(|row| present.next_if_eq(row).is_none())
        .collect();
    let mut information = model.gram().to_vec();
    for (all, absent) in information.iter_mut().zip(sum(&absent)) {
        *all -= absent;
    }
    Ok(information)
}

/// Where the `axis`-th diagonal entry of a `k` by `k` upper triangle is.
fn diagonal(k: usize, axis: usize) -> usize {
    axis * (2 * k + 1 - axis) / 2
}

/// Whether a sum of `terms` outer products is the identity up to its rounding, which
/// `terms · ε` bounds for entries whose terms have magnitudes that sum to one.
fn is_identity(matrix: &[f64], k: usize, terms: usize) -> bool {
    let tolerance = 8.0 * terms as f64 * f64::EPSILON;
    (0..k).all(|axis| {
        let row = &matrix[diagonal(k, axis)..][..k - axis];
        (row[0] - 1.0).abs() <= tolerance && row[1..].iter().all(|entry| entry.abs() <= tolerance)
    })
}

/// `R` of a Cholesky factorization `RᵀR`, an upper triangle by rows.
struct Factor {
    k: usize,
    r: Vec<f64>,
}

impl Factor {
    /// `None` when a pivot does not exceed `floor`.
    fn new(mut matrix: Vec<f64>, k: usize, floor: f64) -> Option<Self> {
        for axis in 0..k {
            let (done, below) = matrix.split_at_mut(diagonal(k, axis) + k - axis);
            let row = &mut done[diagonal(k, axis)..];
            if !(row[0] > floor) {
                return None;
            }
            let root = row[0].sqrt();
            for entry in row.iter_mut() {
                *entry /= root;
            }
            let mut start = 0;
            for column in 1..row.len() {
                let rest = &row[column..];
                for (entry, right) in below[start..start + rest.len()].iter_mut().zip(rest) {
                    *entry -= rest[0] * right;
                }
                start += rest.len();
            }
        }
        Some(Self { k, r: matrix })
    }

    fn row(&self, axis: usize) -> &[f64] {
        &self.r[diagonal(self.k, axis)..][..self.k - axis]
    }

    /// Solves `Rᵀy = b` in place, for a `b` that is zero before `first`.
    fn solve_transposed(&self, b: &mut [f64], first: usize) {
        for axis in first..self.k {
            let row = self.row(axis);
            b[axis] /= row[0];
            let solved = b[axis];
            for (rest, entry) in b[axis + 1..].iter_mut().zip(&row[1..]) {
                *rest -= solved * entry;
            }
        }
    }

    fn solve(&self, b: &mut [f64]) {
        self.solve_transposed(b, 0);
        for axis in (0..self.k).rev() {
            let row = self.row(axis);
            let known: f64 = row[1..]
                .iter()
                .zip(&b[axis + 1..])
                .map(|(r, x)| r * x)
                .sum();
            b[axis] = (b[axis] - known) / row[0];
        }
    }

    /// The diagonal of `(RᵀR)⁻¹`: the variance of each coordinate, in units of the
    /// variance of a standardized call around its expectation.
    fn variances(&self) -> Vec<f64> {
        (0..self.k)
            .map(|axis| {
                let mut unit = vec![0.0; self.k];
                unit[axis] = 1.0;
                self.solve_transposed(&mut unit, axis);
                unit.iter().map(|entry| entry * entry).sum()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::projection_model::testing::{cohort, model_of, snps, uniform};
    use super::*;

    const VARIANTS: usize = 2 * BLOCK + 3;

    /// The calls of `people`, a share of them missing.
    fn gapped(people: usize, share: f64) -> Vec<f64> {
        let mut draw = uniform(5);
        let mut calls = cohort(people, VARIANTS, 9);
        for call in &mut calls {
            if draw() < share {
                *call = f64::NAN;
            }
        }
        calls
    }

    /// Every variant of the model, every third with its alleles exchanged.
    fn all_variants() -> Vec<Match> {
        (0..VARIANTS)
            .map(|row| Match {
                row,
                source: row as u64,
                swapped: row % 3 == 0,
            })
            .collect()
    }

    fn pack(calls: &[f64], people: usize) -> Vec<Vec<u8>> {
        calls
            .chunks_exact(people)
            .map(|calls| {
                let mut bytes = vec![0u8; people.div_ceil(4)];
                for (person, &call) in calls.iter().enumerate() {
                    let code = if call.is_nan() {
                        1
                    } else {
                        [0, 2, 3][call as usize]
                    };
                    bytes[person / 4] |= code << (2 * (person % 4));
                }
                bytes
            })
            .collect()
    }

    fn project(model: &ProjectionModel, calls: &[f64], people: usize, packed: bool) -> Projection {
        let mut projector = Projector::new(model, 0..people);
        let matches = all_variants();
        let packed = packed.then(|| pack(calls, people));
        // In two rounds, to cover sums that carry over.
        for rows in [0..BLOCK, BLOCK..VARIANTS] {
            let genotypes = match &packed {
                Some(bytes) => Rows::Calls(bytes[rows.clone()].iter().map(Vec::as_slice).collect()),
                None => Rows::Dosages(
                    calls
                        .chunks_exact(people)
                        .skip(rows.start)
                        .take(rows.len())
                        .collect(),
                ),
            };
            projector.add(&matches[rows], &genotypes);
        }
        projector.finish(&[]).unwrap()
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// At the least-squares solution the residual is orthogonal to every axis, over
    /// the variants the person has calls for.
    #[test]
    fn coordinates_solve_the_least_squares_problem() {
        let (people, k) = (5, 4);
        let model = model_of(snps(VARIANTS), k);
        let calls = gapped(people, 0.3);
        let found = project(&model, &calls, people, true);
        for person in 0..people {
            let scores = &found.scores[person * k..][..k];
            let mut gradient = vec![0.0; k];
            let mut size = 0.0;
            let mut used = 0;
            for place in all_variants() {
                let term = Term::new(&model, &place);
                let call = calls[place.row * people + person];
                if call.is_nan() {
                    continue;
                }
                used += 1;
                let fitted: f64 = scores.iter().zip(term.loadings).map(|(s, v)| s * v).sum();
                let residual = term.value(call) - fitted;
                size += residual * residual;
                for (sum, loading) in gradient.iter_mut().zip(term.loadings) {
                    *sum += residual * loading;
                }
            }
            assert_eq!(found.used[person], used);
            assert!(found.noise[person] > 1.0 && found.noise[person] < 2.0);
            for sum in gradient {
                assert!(
                    sum.abs() <= 1e-12 * f64::sqrt(size) * VARIANTS as f64,
                    "{sum:e}"
                );
            }
        }
    }

    /// The table, direct and dosage kernels add in the same order, so company,
    /// format and thread count do not move a bit.
    #[test]
    fn a_person_gets_the_same_bits_alone_and_in_a_cohort() {
        let people = TABLE_PEOPLE + 77;
        let calls = gapped(people, 0.05);
        for k in [3, 8, REGISTER_COLUMNS + 3] {
            let model = model_of(snps(VARIANTS), k);
            let together = project(&model, &calls, people, true);
            let dosages = project(&model, &calls, people, false);
            assert_eq!(
                bits(&together.scores),
                bits(&dosages.scores),
                "{k} components"
            );
            let single = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let serial = single.install(|| project(&model, &calls, people, true));
            assert_eq!(
                bits(&together.scores),
                bits(&serial.scores),
                "{k} components"
            );
            for person in [0, 1, TABLE_PEOPLE, people - 1] {
                let own: Vec<f64> = calls.iter().skip(person).step_by(people).copied().collect();
                let alone = project(&model, &own, 1, true);
                let row = person * k..(person + 1) * k;
                assert_eq!(
                    bits(&alone.scores),
                    bits(&together.scores[row]),
                    "person {person}, {k} components"
                );
                assert_eq!(alone.noise[0].to_bits(), together.noise[person].to_bits());
            }
        }
    }

    /// Someone whose calls are exactly what their coordinates predict keeps those
    /// coordinates however many of the calls are missing.
    #[test]
    fn missing_calls_do_not_pull_coordinates_towards_zero() {
        let k = 3;
        let model = model_of(snps(VARIANTS), k);
        let truth = [4.0, -2.0, 1.0];
        let exact: Vec<f64> = all_variants()
            .iter()
            .map(|place| {
                let variant = model.variant(place.row);
                let value: f64 = truth.iter().zip(variant.loadings).map(|(s, v)| s * v).sum();
                let dosage = variant.mean + value / variant.factor;
                if place.swapped { 2.0 - dosage } else { dosage }
            })
            .collect();
        for keep in [1, 2, 10] {
            let mut calls = exact.clone();
            for (row, call) in calls.iter_mut().enumerate() {
                if row % keep != 0 {
                    *call = f64::NAN;
                }
            }
            let found = project(&model, &calls, 1, false);
            for (score, truth) in found.scores.iter().zip(truth) {
                assert!(
                    (score - truth).abs() < 1e-9,
                    "one call in {keep}: {score} for {truth}"
                );
            }
        }
    }

    #[test]
    fn calls_that_leave_an_axis_open_give_no_coordinates() {
        let k = 4;
        let model = model_of(snps(VARIANTS), k);
        let mut calls = cohort(3, VARIANTS, 9);
        // One call fewer than there are axes, and none at all.
        for row in 0..VARIANTS {
            if row >= k - 1 {
                calls[3 * row + 1] = f64::NAN;
            }
            calls[3 * row + 2] = f64::NAN;
        }
        let found = project(&model, &calls, 3, true);
        assert!(found.scores[..k].iter().all(|score| score.is_finite()));
        assert_eq!(found.noise[0], 1.0);
        assert!(found.scores[k..].iter().all(|score| score.is_nan()));
        assert_eq!(found.noise[1..], [f64::INFINITY; 2]);
        assert_eq!(found.used, [VARIANTS, k - 1, 0]);
    }

    /// A variant that the dataset lacks and one that nobody has a call for say the
    /// same, and so do a variant given as a constant and one read from calls.
    #[test]
    fn absent_variants_count_as_missing_and_constants_as_calls() {
        let (people, k) = (3, 4);
        let model = model_of(snps(VARIANTS), k);
        for lacking in [5, VARIANTS / 5 * 4] {
            let mut calls = gapped(people, 0.1);
            let mut absent = all_variants();
            let present = absent.split_off(lacking);
            let rows: Vec<&[f64]> = calls.chunks_exact(people).skip(lacking).collect();
            let mut projector = Projector::new(&model, 0..people);
            projector.add(&present, &Rows::Dosages(rows.clone()));
            let without = projector.finish(&[]).unwrap();
            let mut projector = Projector::new(&model, 0..people);
            projector.add(&present, &Rows::Dosages(rows));
            let constant: Vec<_> = absent.iter().map(|place| (place.row, 2.0)).collect();
            let reference = projector.finish(&constant).unwrap();

            calls[..lacking * people].fill(f64::NAN);
            let missing = project(&model, &calls, people, true);
            for place in &absent {
                let call = if place.swapped { 0.0 } else { 2.0 };
                calls[place.row * people..][..people].fill(call);
            }
            let called = project(&model, &calls, people, true);
            for (found, expected) in [(without, missing), (reference, called)] {
                assert_eq!(found.used, expected.used);
                for (score, expected) in found.scores.iter().zip(&expected.scores) {
                    assert!((score - expected).abs() < 1e-9 * (1.0 + expected.abs()));
                }
            }
        }
    }
}
