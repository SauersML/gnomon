//! The rows of PLINK filesets by number, in the order of their files or, where that is not the genome's,
//! in the genome's.
//!
//! A fit reads its rows many times, in the order its model keeps, and multiplies them packed as they
//! are. So these are given as a `.bed` holds them, whatever they are stored as, but for those with dosages.

use super::pgen::Records;
use super::rows::{Keep, Row, Rows, failed};
use super::{BedCalls, CallSource, Chrom, PgenCalls, Sample};
use crate::pipeline_error::PipelineError;
use memmap2::Mmap;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// Bytes of rows, with the records they are decoded from, that one round of a read holds.
const ROUND_LEN: usize = 64 << 20;
/// Bytes ahead of the first row of a `.bed`.
const HEADER_LEN: usize = super::bed::MAGIC.len();

/// The rows of one cohort in PLINK 1 filesets, or in a PLINK 2 one.
pub(crate) struct NumberedRows {
    filesets: Filesets,
    found: Rows,
    /// The one local `.bed` whose rows these are, each at its number.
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

/// Everybody's copies of a row's second allele.
pub(crate) enum RowCalls<'c> {
    /// As a `.bed` codes them.
    Codes(&'c [u8]),
    /// In 16,384ths of a copy, `i32::MIN` where a call is missing.
    Dosages(&'c [i32]),
}

impl NumberedRows {
    /// The rows of the PLINK 1 filesets at `prefixes`, one fileset after the other.
    pub(crate) fn of_beds(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let calls = BedCalls::open(prefixes)?;
        let mut found = calls.rows(Keep::All)?;
        put_in_order(&mut found, |fileset| calls.table(fileset))?;
        let as_stored = found.rows.iter().zip(0..).all(|(row, number)| row.record == number);
        let mapped = calls.map()?.filter(|bed| as_stored && bed.len() == HEADER_LEN + found.rows.len() * calls.stride());
        Ok(Self { filesets: Filesets::Bed(calls), found, mapped })
    }

    /// The rows of the PLINK 2 filesets at `prefixes`, one fileset after the other: one for each ALT, and one
    /// for a record without any.
    pub(crate) fn of_pgens(prefixes: &[PathBuf]) -> Result<Self, PipelineError> {
        let calls = PgenCalls::open(prefixes)?;
        let (mut found, records) = calls.rows(Keep::All)?;
        put_in_order(&mut found, |fileset| calls.table(fileset))?;
        Ok(Self { filesets: Filesets::Pgen(calls, records), found, mapped: None })
    }

    pub(crate) fn len(&self) -> usize {
        self.found.rows.len()
    }

    pub(crate) fn samples(&self) -> &[Sample] {
        match &self.filesets {
            Filesets::Bed(calls) => calls.samples(),
            Filesets::Pgen(calls, _) => calls.samples(),
        }
    }

    /// Bytes a row takes.
    pub(crate) fn stride(&self) -> usize {
        self.samples().len().div_ceil(4)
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

    /// Whether row number `row` holds dosages, which codes cannot say.
    pub(crate) fn holds_dosages(&self, row: usize) -> bool {
        match &self.filesets {
            Filesets::Bed(_) => false,
            Filesets::Pgen(calls, _) => calls.holds_dosages(&self.found.rows[row]),
        }
    }

    /// Reads the rows numbered `rows`, in any order, into `codes`, one after the other.
    pub(crate) fn read(&self, rows: &[usize], codes: &mut [u8]) -> Result<(), PipelineError> {
        self.in_rounds(rows, codes, self.stride(), |round, codes| match &self.filesets {
            Filesets::Bed(calls) => calls.read(round, codes),
            Filesets::Pgen(calls, records) => calls.read_as_bed(round, records, codes),
        })
    }

    /// Reads the rows numbered `rows`, in any order, and has `write` put each into its `width` values of `out`.
    pub(crate) fn read_each(
        &self,
        rows: &[usize],
        out: &mut [f64],
        width: usize,
        write: impl Fn(RowCalls<'_>, &mut [f64]) + Sync,
    ) -> Result<(), PipelineError> {
        self.in_rounds(rows, out, width, |round, out| match &self.filesets {
            Filesets::Bed(calls) => {
                let mut codes = vec![0; round.len() * self.stride()];
                calls.read(round, &mut codes)?;
                out.par_chunks_mut(width)
                    .zip(codes.par_chunks(self.stride()))
                    .for_each(|(out, codes)| write(RowCalls::Codes(codes), out));
                Ok(())
            }
            Filesets::Pgen(calls, records) => calls.read_each(round, records, out, width, &write),
        })
    }

    /// Hands the rows numbered `rows` to `read` in rounds of [`ROUND_LEN`] bytes at most, with the `width`
    /// values of `out` for each.
    fn in_rounds<T>(
        &self,
        rows: &[usize],
        mut out: &mut [T],
        width: usize,
        read: impl Fn(&[Row], &mut [T]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut rest = rows;
        while !rest.is_empty() {
            let mut len = 0;
            let fits = |&&row: &&usize| {
                len += self.read_len(&self.found.rows[row]);
                len <= ROUND_LEN
            };
            let taken = rest.iter().take_while(fits).count().max(1);
            let (round, after) = rest.split_at(taken);
            let (mine, tail) = std::mem::take(&mut out).split_at_mut(taken * width);
            (rest, out) = (after, tail);
            read(&round.iter().map(|&row| self.found.rows[row]).collect::<Vec<Row>>(), mine)?;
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

/// Makes neighbours on a chromosome neighbours among the rows, since windows of them are taken in the order
/// of the rows, and leaves out rows at position 0, which have no place in the genome. Rows that are
/// neighbours already stay where they are, whichever chromosome comes first. `table` names the file that
/// lists a fileset's rows, for the line on stderr that says what was done.
fn put_in_order<'p>(found: &mut Rows, table: impl Fn(u32) -> &'p Path) -> Result<(), PipelineError> {
    let Some(first) = found.rows.first().map(|row| row.fileset) else {
        return Err(failed(table(0), "it lists no variants"));
    };
    let listed = found.rows.len();
    found.rows.retain(|row| row.pos != 0);
    let nowhere = listed - found.rows.len();
    if nowhere > 0 {
        eprintln!("> Note: '{}' gives {nowhere} of {listed} variants position 0; they are left out.", table(first).display());
    }
    if found.rows.is_empty() {
        return Err(failed(table(first), "it gives no variant a position"));
    }

    // X and the pseudoautosomal part that a file names apart from it are each a chromosome here.
    let part = |row: &Row| (row.chrom, row.pseudoautosomal);
    let mut seen = vec![[false; 2]; found.chroms.len()];
    let unsorted = found.rows.chunk_by(|a, b| part(a) == part(b)).find(|run| {
        let seen = &mut seen[run[0].chrom as usize][usize::from(run[0].pseudoautosomal)];
        std::mem::replace(seen, true) || !run.is_sorted_by_key(|row| row.pos)
    });
    if let Some(run) = unsorted {
        eprintln!("> Note: the variants of '{}' are not sorted by position; gnomon sorts them as it reads.", table(run[0].fileset).display());
        found.sort();
        found.rows.sort_by_key(part);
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
        let pgen = NumberedRows::of_pgens(&[fixture("ld_p")]).expect("the .pgen");
        let expected = beds.mapped().expect("one local .bed");
        let (count, stride) = (pgen.len(), pgen.stride());
        assert_eq!((count, pgen.samples().len(), expected.len()), (1500, 200, 1500 * 50));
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
