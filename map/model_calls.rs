//! Reads the calls that genotypes hold at the variants of a model, and projects them.
//!
//! Every format comes through a [`CallSource`], so a person gets the same bits from a
//! `.bed`, a `.pgen` and a VCF of the same calls.

use super::absent::Census;
use super::matching::{Conventions, Match, Matcher, resolve};
use super::project::{BLOCK, Projector, Rows};
use super::projection_model::ProjectionModel;
use super::vcf::{digits_per_copy, write_copies};
use crate::adapt_plink2::GenomeBuild;
use crate::calls::{CallSource, Calls, SiteBatch, Unit};
use crate::pipeline_error::PipelineError;
use rayon::prelude::*;
use std::time::{Duration, Instant};

/// Bytes of calls to read before they are projected.
const ROUND_BYTES: usize = 64 << 20;
/// Bytes of block sums that a round may leave to be added up.
const SUM_BYTES: usize = 128 << 20;
/// Bytes of calls held back while the genotypes have not shown how they write alleles.
const HELD_BYTES: usize = 1 << 30;
/// SNPs that show how genotypes write alleles.
pub(super) const TELLING_SNPS: usize = 1000;
/// Time between two reports on a long read.
const REPORT: Duration = Duration::from_secs(30);

/// Genotypes, to be read at the variants of a model.
pub(crate) struct ModelCalls<'m> {
    model: &'m ProjectionModel,
    pub source: Box<dyn CallSource>,
    /// The build that the user says the genotypes are on.
    stated_build: Option<GenomeBuild>,
    /// Variants to hold before projecting them, a multiple of [`BLOCK`].
    pub(super) round: usize,
    /// How the genotypes write alleles, once a pass has shown it.
    pub(super) conventions: Option<Conventions>,
}

/// What a pass over genotypes found of the model.
pub(crate) struct Overlap<'m> {
    pub matcher: Matcher<'m>,
    pub census: Census,
}

impl<'m> ModelCalls<'m> {
    pub fn new(
        model: &'m ProjectionModel,
        source: Box<dyn CallSource>,
        stated_build: Option<GenomeBuild>,
    ) -> Self {
        let people = source.samples().len();
        let row_bytes = Held::new(people, source.unit()).row_bytes();
        let blocks = (ROUND_BYTES / (BLOCK * row_bytes))
            .min(SUM_BYTES / (8 * people * model.components()));
        Self {
            model,
            source,
            stated_build,
            round: blocks.max(1) * BLOCK,
            conventions: None,
        }
    }

    /// Gives `projector` every variant of the model that the genotypes hold.
    pub fn feed(&mut self, projector: &mut Projector<'m>) -> Result<Overlap<'m>, PipelineError> {
        let (overlap, used) = self.pass(projector, self.conventions)?;
        let evidence = &overlap.matcher.evidence;
        let shown = evidence.conventions();
        // How the blocks of a gVCF are read matters only to a file that has some.
        let blocks = evidence.covered > 0;
        let read_by = |by: Conventions| {
            (by.strand, by.swapped, by.always_swapped.filter(|_| blocks))
        };
        let known = self.conventions.replace(shown).is_some();
        if known || used.map(read_by) == Some(read_by(shown)) {
            return Ok(overlap);
        }
        // The first SNPs did not speak for the file. Start over, knowing.
        projector.restart();
        Ok(self.pass(projector, Some(shown))?.0)
    }

    /// Reads the genotypes once, by `conventions` or else by those that their first SNPs
    /// show. Returns the ones used.
    fn pass(
        &mut self,
        projector: &mut Projector<'m>,
        conventions: Option<Conventions>,
    ) -> Result<(Overlap<'m>, Option<Conventions>), PipelineError> {
        let mut pass = Pass {
            model: self.model,
            projector,
            round: self.round,
            stated_build: self.stated_build,
            header_build: self.source.build(),
            conventions,
            overlap: Overlap {
                matcher: Matcher::new(self.model),
                census: Census::default(),
            },
            held: Held::new(self.source.samples().len(), self.source.unit()),
            ready: Vec::new(),
        };
        let mut reported = Instant::now();
        let sites = self.model.sites();
        self.source.for_each_batch(Some(&sites), ROUND_BYTES, &mut |batch| {
            if reported.elapsed() >= REPORT {
                reported = Instant::now();
                eprintln!("> Projected up to {}:{}", batch.chrom, batch.pos[0]);
            }
            pass.take(&batch)
        })?;
        // How far each chromosome reaches tells the build of files whose header does not.
        pass.overlap.matcher.reached(self.source.highest());
        pass.release(true)?;
        Ok((pass.overlap, pass.conventions))
    }
}

/// One pass over genotypes, which projects the matched variants as they fill blocks.
struct Pass<'p, 'm> {
    model: &'m ProjectionModel,
    projector: &'p mut Projector<'m>,
    round: usize,
    stated_build: Option<GenomeBuild>,
    /// The build that the genotypes' own header tells.
    header_build: Option<GenomeBuild>,
    conventions: Option<Conventions>,
    overlap: Overlap<'m>,
    /// The rows of the matcher's candidates and of `ready`, whose `source` is a row here.
    held: Held,
    /// Matched variants that do not fill a block yet.
    ready: Vec<Match>,
}

impl Pass<'_, '_> {
    /// Takes the rows of `batch` that may be variants of the model. The rows of one position
    /// settle together.
    fn take(&mut self, batch: &SiteBatch<'_>) -> Result<(), PipelineError> {
        self.overlap.census.first_is_reference = batch.declared[0];
        let mut wanted = Vec::new();
        let mut rows = 0..batch.len();
        for at_position in batch.pos.chunk_by(|a, b| a == b) {
            if wanted.len() >= self.round {
                self.held.extend(batch, &std::mem::take(&mut wanted));
                self.release(false)?;
            }
            for row in rows.by_ref().take(at_position.len()) {
                let source = self.held.counts.len() + wanted.len();
                let alleles = batch.alleles.get(row);
                if self.overlap.matcher.offer(&batch.chrom, at_position[0], alleles, source) {
                    wanted.push(row);
                }
            }
        }
        self.held.extend(batch, &wanted);
        self.release(false)
    }

    /// Projects what is held, as far as it fills blocks, or all of it at the end.
    fn release(&mut self, end: bool) -> Result<(), PipelineError> {
        let Overlap { matcher, census } = &mut self.overlap;
        let evidence = &matcher.evidence;
        if self.conventions.is_none()
            && !end
            && evidence.telling_snps() < TELLING_SNPS
            && self.held.counts.len() * self.held.row_bytes() < HELD_BYTES
        {
            return Ok(());
        }
        evidence
            .check_build(self.model.genome_build(), self.stated_build, self.header_build)
            .map_err(PipelineError::Compute)?;
        let conventions = *self.conventions.get_or_insert(evidence.conventions());
        let candidates = std::mem::take(&mut matcher.candidates);
        let counts = &self.held.counts;
        let uncalled = |source: usize| counts[source] == [0; 3];
        self.ready.extend(resolve(candidates, conventions, self.model, uncalled));
        let count = if end {
            self.ready.len()
        } else {
            self.ready.len() / BLOCK * BLOCK
        };
        let matches = &self.ready[..count];
        self.projector.add(matches, &self.held.rows(matches));
        for found in matches {
            census.add(self.model, found, counts[found.source]);
        }
        self.ready.drain(..count);
        self.held.keep(&mut self.ready);
        Ok(())
    }
}

/// Rows of calls that wait to be projected.
struct Held {
    people: usize,
    calls: Stored,
    /// How many people have no, one and two copies in each row.
    counts: Vec<[usize; 3]>,
}

enum Stored {
    /// `.bed` codes, where the genotypes hold hard calls alone.
    Codes(Vec<u8>),
    /// Copies of the second allele, NaN for missing, and how many digits of a dosage are one.
    Copies(Vec<f64>, f64),
}

impl Held {
    fn new(people: usize, unit: Unit) -> Self {
        let calls = match unit {
            Unit::Decimal(0) => Stored::Codes(Vec::new()),
            unit => Stored::Copies(Vec::new(), digits_per_copy(unit)),
        };
        Self { people, calls, counts: Vec::new() }
    }

    fn row_bytes(&self) -> usize {
        match self.calls {
            Stored::Codes(_) => self.people.div_ceil(4),
            Stored::Copies(..) => 8 * self.people,
        }
    }

    /// Adds `rows` of `batch`.
    fn extend(&mut self, batch: &SiteBatch<'_>, rows: &[usize]) {
        let people = self.people;
        let counts: Vec<[usize; 3]> = match (&mut self.calls, &batch.calls) {
            (Stored::Codes(held), Calls::Hard { bytes, stride }) => {
                let start = held.len();
                held.resize(start + rows.len() * stride, 0);
                held[start..]
                    .par_chunks_exact_mut(*stride)
                    .zip(rows)
                    .map(|(codes, row)| {
                        codes.copy_from_slice(&bytes[row * stride..][..*stride]);
                        count_codes(codes, people)
                    })
                    .collect()
            }
            (Stored::Codes(_), Calls::Dosed { .. }) => {
                unreachable!("a source of whole copies gave parts of one")
            }
            (Stored::Copies(held, digits), _) => {
                let start = held.len();
                held.resize(start + rows.len() * people, 0.0);
                held[start..]
                    .par_chunks_exact_mut(people)
                    .zip(rows)
                    .map(|(copies, &row)| {
                        write_copies(batch, row, false, *digits, copies);
                        count_copies(copies)
                    })
                    .collect()
            }
        };
        self.counts.extend(counts);
    }

    /// The rows that `matches` name, in their order.
    fn rows(&self, matches: &[Match]) -> Rows<'_> {
        match &self.calls {
            Stored::Codes(held) => Rows::Calls(rows_of(held, self.people.div_ceil(4), matches)),
            Stored::Copies(held, _) => Rows::Dosages(rows_of(held, self.people, matches)),
        }
    }

    /// Lets go of every row that `matches` do not name.
    fn keep(&mut self, matches: &mut [Match]) {
        fn only<T: Copy>(held: &mut Vec<T>, width: usize, matches: &[Match]) {
            let kept = rows_of(held, width, matches).concat();
            held.clear();
            held.extend(kept);
        }
        match &mut self.calls {
            Stored::Codes(held) => only(held, self.people.div_ceil(4), matches),
            Stored::Copies(held, _) => only(held, self.people, matches),
        }
        self.counts = matches.iter().map(|found| self.counts[found.source]).collect();
        for (row, found) in matches.iter_mut().enumerate() {
            found.source = row;
        }
    }
}

fn rows_of<'a, T>(held: &'a [T], width: usize, matches: &[Match]) -> Vec<&'a [T]> {
    let row = |found: &Match| &held[found.source * width..][..width];
    matches.iter().map(row).collect()
}

/// How many of the people in a `.bed` row have no, one and two copies.
fn count_codes(codes: &[u8], people: usize) -> [usize; 3] {
    let mut counts = [0; 3];
    for (at, &codes) in codes.iter().enumerate() {
        let used = match people - 4 * at {
            rest @ 1..4 => 0x55 >> (8 - 2 * rest),
            _ => 0x55,
        };
        let (low, high) = (codes & used, codes >> 1 & used);
        counts[0] += (used & !(high | low)).count_ones() as usize;
        counts[1] += (high & !low).count_ones() as usize;
        counts[2] += (high & low).count_ones() as usize;
    }
    counts
}

/// How many people have no, one and two copies, by the nearest of these.
fn count_copies(copies: &[f64]) -> [usize; 3] {
    let mut counts = [0; 3];
    for copies in copies.iter().filter(|copies| !copies.is_nan()) {
        counts[copies.round().clamp(0.0, 2.0) as usize] += 1;
    }
    counts
}
