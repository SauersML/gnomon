//! Genotypes of every format as one stream of batches of whole sites.
//!
//! A [`CallSource`] gives the rows at the positions a caller wants, in genome order, whatever
//! order its files keep them in. A row is one ALT allele of a VCF, BCF or `.pvar` record, or one
//! `.bim` row, with every person's call of it as PLINK 2-bit codes, or as exact dosages. An
//! allele that a file leaves unnamed, a record's missing ALT or a `0` in a `.bim`, is `.`. All rows
//! at a position come in one batch, so a caller can settle a site from its batch alone.

mod bed;
mod cohort;
pub(crate) mod dosage;
mod fetched;
mod numbered;
mod open;
mod people;
mod pgen;
mod rows;
mod variants;
#[cfg(test)]
pub(crate) mod written;

pub use bed::BedCalls;
pub(crate) use numbered::{NumberedRows, RowCalls};
pub(crate) use open::open_to_project;
pub use open::{Named, named, open_hard_calls};
pub use pgen::PgenCalls;
pub(crate) use rows::listed_variants;
pub use variants::{Progress, Share, VariantCalls};

pub use crate::assembly::GenomeBuild as Build;
use crate::filters::FailedFilters;
use crate::pipeline_error::PipelineError;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// A chromosome, however a file spells it: with or without `chr`, in any case.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Chrom {
    /// By number: X is 23, Y 24 and MT 26. PLINK's 25, the pseudoautosomal part of X, is X.
    Number(u8),
    /// Any other sequence by its name, in capitals and without `chr`.
    Named(Box<str>),
}

impl Chrom {
    pub fn parse(label: &str) -> Self {
        if let Ok(number) = crate::score::types::parse_chromosome_label(label) {
            return Self::Number(number);
        }
        let label = label.trim();
        let name = match label.get(..3) {
            Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &label[3..],
            _ => label,
        };
        Self::Named(name.to_ascii_uppercase().into())
    }

    /// The chromosome of a row's locus: as [`Self::parse`] gives it, but 25 where `label` names the
    /// pseudoautosomal part of X alone, as `25`, `XY`, `PAR1` and `PAR2` do.
    pub(crate) fn of_locus(label: &str) -> Self {
        match Self::parse(label) {
            // X itself is `X` or `23`.
            Self::Number(23) if !label.trim_end().ends_with(['X', 'x', '3']) => Self::Number(25),
            chrom => chrom,
        }
    }

    pub fn number(&self) -> Option<u8> {
        match self {
            Self::Number(number) => Some(*number),
            Self::Named(_) => None,
        }
    }

    /// Whether this is one of the chromosomes 1 to 22.
    pub(crate) fn is_autosome(&self) -> bool {
        matches!(self, Self::Number(1..=22))
    }
}

impl fmt::Display for Chrom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(23) => f.write_str("X"),
            Self::Number(24) => f.write_str("Y"),
            Self::Number(26) => f.write_str("MT"),
            Self::Number(number) => write!(f, "{number}"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// A set of 1-based positions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Positions(BTreeMap<Chrom, Vec<u32>>);

impl Positions {
    /// The positions the set holds on `chrom`, ascending, each once.
    pub fn on(&self, chrom: &Chrom) -> &[u32] {
        self.0.get(chrom).map_or(&[][..], Vec::as_slice)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Those that lie on none of `chroms`.
    fn without(&self, chroms: &[(Chrom, u32)]) -> Self {
        let others = self.0.iter().filter(|(chrom, _)| !chroms.iter().any(|(held, _)| held == *chrom));
        Self(others.map(|(chrom, positions)| (chrom.clone(), positions.clone())).collect())
    }
}

impl FromIterator<(Chrom, u32)> for Positions {
    fn from_iter<I: IntoIterator<Item = (Chrom, u32)>>(positions: I) -> Self {
        let mut held: BTreeMap<Chrom, Vec<u32>> = BTreeMap::new();
        for (chrom, position) in positions {
            held.entry(chrom).or_default().push(position);
        }
        for positions in held.values_mut() {
            positions.sort_unstable();
            positions.dedup();
        }
        Self(held)
    }
}

/// Two alleles a row, `(first, second)`, in one buffer.
#[derive(Clone, Debug, Default)]
pub struct Alleles {
    text: String,
    /// Where each row's first and second allele end.
    ends: Vec<(usize, usize)>,
}

impl Alleles {
    pub fn push(&mut self, first: &str, second: &str) {
        self.text.push_str(first);
        let middle = self.text.len();
        self.text.push_str(second);
        self.ends.push((middle, self.text.len()));
    }

    /// The alleles of `row`.
    pub fn get(&self, row: usize) -> (&str, &str) {
        let start = row.checked_sub(1).map_or(0, |before| self.ends[before].1);
        let (middle, end) = self.ends[row];
        (&self.text[start..middle], &self.text[middle..end])
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
}

/// Consecutive rows of one chromosome, with every row at each of their positions.
#[derive(Debug)]
pub struct SiteBatch<'a> {
    pub chrom: Chrom,
    /// Each row's 1-based position, ascending.
    pub pos: Vec<u32>,
    pub alleles: Alleles,
    /// The record each row comes from: the rows of one multiallelic record share a number.
    pub record: Vec<u32>,
    /// Whether each row's first allele is the REF, as VCF, BCF and `.pvar` declare it. A `.bim`
    /// declares none.
    pub declared: Vec<bool>,
    pub calls: Calls<'a>,
}

impl SiteBatch<'_> {
    /// The rows the batch holds.
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// The batch with calls of its own, to keep after the visit or to send to another thread.
    pub fn into_owned(self) -> SiteBatch<'static> {
        let Self { chrom, pos, alleles, record, declared, calls } = self;
        let calls = match calls {
            Calls::Hard { bytes, stride } => Calls::Hard { bytes: Cow::Owned(bytes.into_owned()), stride },
            Calls::Dosed { digits } => Calls::Dosed { digits: Cow::Owned(digits.into_owned()) },
        };
        SiteBatch { chrom, pos, alleles, record, declared, calls }
    }
}

/// The calls of a batch's rows, row after row.
#[derive(Debug)]
pub enum Calls<'a> {
    /// PLINK 2-bit codes that count the second allele, four people a byte from the low bits up:
    /// 0 for none, 2 for one, 3 for two and 1 for a missing call. A row takes `stride` bytes, and
    /// the codes past its last person are 0.
    Hard { bytes: Cow<'a, [u8]>, stride: usize },
    /// Copies of the second allele: each person's count of the source's unit, from 0 to exactly two
    /// copies, or `i32::MIN` for a missing dosage. A source cuts what rounding put above that.
    Dosed { digits: Cow<'a, [i32]> },
}

/// The part of a copy that the dosages of a source count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// 10 to the power of minus this: 9 for a VCF or BCF, and 0 where there are hard calls alone.
    Decimal(u8),
    /// 2 to the power of minus this: a `.pgen` stores 16,384ths, `Binary(14)`.
    Binary(u8),
}

/// A run of rows of one chromosome: that chromosome, and each row's position. Rows that a file puts
/// into the pseudoautosomal part of X by their chromosome's name are on 25 here, and on X in a batch.
pub type Locus = (Chrom, Vec<u32>);

/// One person of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    /// The family a `.fam` or `.psam` names; the IID where a `.psam` names none.
    pub fid: String,
    pub iid: String,
    /// 1 for male, 2 for female and 0 where the file does not say.
    pub sex: u8,
}

/// Genotypes that can be read as batches of whole sites.
pub trait CallSource: Send {
    /// The people of every row, in the order of its calls.
    fn samples(&self) -> &[Sample];

    /// The genome build that the files' headers tell, if they do.
    fn build(&self) -> Option<Build>;

    /// The unit of every dosage, or whole copies where the files hold hard calls alone.
    fn unit(&self) -> Unit;

    /// Where every row with a second allele lies, in the order of the files, without its calls.
    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError>;

    /// Gives `visit` every row at a wanted position, or every row for `None`: one chromosome after
    /// another, positions ascending, and the rows of one position in the order of the files. The
    /// chromosomes of PLINK filesets come by number and then by name, whatever order they are kept
    /// in, those of VCF and BCF files as the files keep them, and those of a folder with several kinds of
    /// files kind after kind. A batch holds about `budget`
    /// bytes at most, of calls and of the `.pgen` records they are read from, and more only where
    /// one position's rows take more.
    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>;

    /// The positions the last [`for_each_batch`](Self::for_each_batch) wanted that have no row though
    /// a gVCF's block covers them, since no genome gives the base there. `None` for a source of files
    /// that have no blocks.
    fn in_blocks(&self) -> Option<&Positions> {
        None
    }

    /// The highest position of any row on each chromosome, wanted or not, as the last pass found them: one
    /// past the end of a chromosome tells that the files are of another build. Of a VCF or BCF they are those
    /// of the records that the pass read, which an index may have led past others, and 0 on a chromosome that
    /// it was led past altogether.
    fn highest(&self) -> &[(Chrom, u32)] {
        &[]
    }

    /// The filters that records failed whose calls the last [`for_each_batch`](Self::for_each_batch)
    /// gave, or gave as missing. `None` for a source of files without a FILTER.
    fn failed_filters(&self) -> Option<&FailedFilters> {
        None
    }

    /// Lets the first pass over VCF or BCF files read them together with those of other sources, which hold
    /// the other shares. A source of other files drops its own.
    fn share_reading(&mut self, share: Share) {
        drop(share);
    }

    /// How far a pass over VCF or BCF files has come, also for another thread to look at. `None` for a source
    /// of other files.
    fn progress(&self) -> Option<Arc<Progress>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chromosome_is_one_however_it_is_spelled() {
        for (labels, shown) in [
            (["chr7", "7", " 7"], "7"),
            (["chrX", "x", "23"], "X"),
            (["chrM", "MT", "26"], "MT"),
            (["chrXY", "PAR2", "25"], "X"),
            (["chrUn_KI270302v1", "un_ki270302v1", "CHRUN_KI270302V1"], "UN_KI270302V1"),
        ] {
            let chrom = Chrom::parse(labels[0]);
            assert!(labels.iter().all(|label| Chrom::parse(label) == chrom), "{labels:?}");
            assert_eq!(chrom.to_string(), shown);
            let locus = if labels[0] == "chrXY" { Chrom::Number(25) } else { chrom };
            assert!(labels.iter().all(|label| Chrom::of_locus(label) == locus), "{labels:?}");
        }
        assert!(Chrom::parse("chr2") < Chrom::parse("chr10") && Chrom::parse("MT") < Chrom::parse("chrUn_1"));
        assert_eq!(Chrom::parse("chrUn_1").number(), None);
    }

    #[test]
    fn positions_ascend_once_each() {
        let one = || Chrom::parse("1");
        let positions: Positions = [(one(), 9), (one(), 3), (Chrom::parse("X"), 5), (one(), 9)].into_iter().collect();
        assert_eq!(positions.on(&one()), [3, 9]);
        assert_eq!(positions.on(&Chrom::parse("chrX")), [5]);
        assert!(positions.on(&Chrom::parse("2")).is_empty());
    }
}
