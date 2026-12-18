//! The rows of PLINK filesets by number, in the order of their files.
//!
//! A fit reads its rows many times, in the order its model keeps, and multiplies them packed as they
//! are. So these are given as a `.bed` holds them, whatever they are stored as.

use super::pgen::Records;
use super::rows::{Keep, Row, Rows, failed};
use super::{BedCalls, CallSource, Chrom, PgenCalls};
use crate::pipeline_error::PipelineError;
use memmap2::Mmap;
use std::path::{Path, PathBuf};

/// Bytes of rows, with the records they are decoded from, that one round of a read holds.
const ROUND_LEN: usize = 64 << 20;
/// Bytes ahead of the first row of a `.bed`.
const HEADER_LEN: usize = super::bed::MAGIC.len();

/// The rows of one cohort in PLINK 1 filesets, or in a PLINK 2 one.
pub(crate) struct NumberedRows {
    filesets: Filesets,
    found: Rows,
    /// The one local `.bed` that holds every row, each at its number.
    mapped: Option<Mmap>,
}

enum Filesets {
    Bed(BedCalls),
    Pgen(PgenCalls, Vec<Records>),
}

/// A row's place and alleles, of which its codes count the second.
pub(crate) struct NumberedSite<'r> {
    pub(crate) chrom: &'r Chrom,
    pub(crate) pos: u32,
    pub(crate) alleles: (&'r str, &'r str),
}

impl NumberedRows {
    /// The rows of the PLINK 1 filesets at `prefixes`, one fileset after the other.
    pub(crate) fn of_beds(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let calls = BedCalls::open(prefixes)?;
        let found = calls.rows(Keep::All)?;
        ascending(&found, |fileset| calls.table(fileset), "plink --make-bed")?;
        let mapped = calls.map()?.filter(|bed| bed.len() == HEADER_LEN + found.rows.len() * calls.stride());
        Ok(Self { filesets: Filesets::Bed(calls), found, mapped })
    }

    /// The rows of the PLINK 2 fileset at `prefix`: one for each ALT, and one for a record without any.
    pub(crate) fn of_pgen(prefix: PathBuf) -> Result<Self, PipelineError> {
        let calls = PgenCalls::open(&[prefix])?;
        let (found, records) = calls.rows(Keep::All)?;
        ascending(&found, |fileset| calls.table(fileset), "plink2 --sort-vars")?;
        Ok(Self { filesets: Filesets::Pgen(calls, records), found, mapped: None })
    }

    pub(crate) fn len(&self) -> usize {
        self.found.rows.len()
    }

    pub(crate) fn people(&self) -> usize {
        match &self.filesets {
            Filesets::Bed(calls) => calls.samples().len(),
            Filesets::Pgen(calls, _) => calls.samples().len(),
        }
    }

    /// Bytes a row takes.
    pub(crate) fn stride(&self) -> usize {
        self.people().div_ceil(4)
    }

    pub(crate) fn site(&self, row: usize) -> NumberedSite<'_> {
        let row = &self.found.rows[row];
        let (first, second) = self.found.alleles_of(row);
        NumberedSite {
            chrom: self.found.chrom_of(row),
            pos: row.pos,
            // The codes of a `.bed` count its second allele, and those that a `.pgen` is decoded to its REF.
            alleles: match self.filesets {
                Filesets::Bed(_) => (first, second),
                Filesets::Pgen(..) => (second, first),
            },
        }
    }

    /// Every row, one after the other, where a local file holds them so.
    pub(crate) fn mapped(&self) -> Option<&[u8]> {
        self.mapped.as_deref().map(|bed| &bed[HEADER_LEN..])
    }

    /// Reads the rows numbered `rows`, in any order, into `codes`, one after the other.
    pub(crate) fn read(&self, rows: &[usize], mut codes: &mut [u8]) -> Result<(), PipelineError> {
        let mut rest = rows;
        while !rest.is_empty() {
            let mut len = 0;
            let fits = |&&row: &&usize| {
                len += self.read_len(&self.found.rows[row]);
                len <= ROUND_LEN
            };
            let taken = rest.iter().take_while(fits).count().max(1);
            let (round, after) = rest.split_at(taken);
            let (mine, tail) = std::mem::take(&mut codes).split_at_mut(taken * self.stride());
            (rest, codes) = (after, tail);
            let round: Vec<Row> = round.iter().map(|&row| self.found.rows[row]).collect();
            match &self.filesets {
                Filesets::Bed(calls) => calls.read(&round, mine)?,
                Filesets::Pgen(calls, records) => calls.read_as_bed(&round, records, mine)?,
            }
        }
        Ok(())
    }

    /// Bytes that a read of `row` holds.
    fn read_len(&self, row: &Row) -> usize {
        match &self.filesets {
            Filesets::Bed(_) => self.stride(),
            Filesets::Pgen(calls, _) => self.stride() + calls.stored_len(row),
        }
    }
}

/// Refuses rows of which one lies before another ahead of it on its chromosome, or at no position:
/// windows of neighbours are taken in the order of the files. `table` names the file that lists a
/// fileset's rows, and `sorts` what puts them in order.
fn ascending<'p>(
    found: &Rows,
    table: impl Fn(u32) -> &'p Path,
    sorts: &str,
) -> Result<(), PipelineError> {
    // X and the pseudoautosomal part that a file names apart from it are each in order.
    let mut last = vec![[0u32; 2]; found.chroms.len()];
    for row in &found.rows {
        let last = &mut last[row.chrom as usize][usize::from(row.pseudoautosomal)];
        if row.pos == 0 || row.pos < *last {
            let (chrom, variant) = (found.chrom_of(row), row.record + 1);
            let problem = match row.pos {
                0 => format!("variant {variant}, on chromosome {chrom}, has position 0; leave it out"),
                pos => format!("variant {variant}, at {chrom}:{pos}, comes after one at {chrom}:{last}; sort them with {sorts}"),
            };
            return Err(failed(table(row.fileset), problem));
        }
        *last = row.pos;
    }
    if found.rows.is_empty() {
        return Err(failed(table(0), "it lists no variants"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// plink2 writes most of these 1,500 variants against the one before that they are linked to. In
    /// whatever order they are read, they are the rows of the `.bed` they were made from.
    #[test]
    fn linked_records_give_the_rows_of_their_bed_in_any_order() {
        let fixture = |name: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join("data/testdata").join(name);
        let beds = NumberedRows::of_beds(&[fixture("ld")]).expect("the .bed");
        let pgen = NumberedRows::of_pgen(fixture("ld_p")).expect("the .pgen");
        let expected = beds.mapped().expect("one local .bed");
        let (count, stride) = (pgen.len(), pgen.stride());
        assert_eq!((count, pgen.people(), expected.len()), (1500, 200, 1500 * 50));
        for row in 0..count {
            let (a, b) = (beds.site(row), pgen.site(row));
            assert_eq!((a.chrom, a.pos, a.alleles), (b.chrom, b.pos, b.alleles), "row {row}");
        }
        // 1,009 is a prime, so each row is read once.
        let scattered = (0..count).map(|row| row * 1009 % count).collect();
        let orders: [Vec<usize>; 4] =
            [(0..count).collect(), scattered, (0..count).step_by(37).collect(), vec![1499, 0, 1499, 750, 1499, 0]];
        for order in orders {
            let mut codes = vec![0; order.len() * stride];
            for rows in [&pgen, &beds] {
                codes.fill(0xaa);
                rows.read(&order, &mut codes).expect("read");
                for (&row, codes) in order.iter().zip(codes.chunks_exact(stride)) {
                    assert_eq!(codes, &expected[row * stride..][..stride], "row {row}");
                }
            }
        }
    }
}
