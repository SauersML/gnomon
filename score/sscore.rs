//! The results file of a run.

use crate::score::run::Scored;
use crate::score::types::{GenomicRegion, JointRows};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;

/// About how much text a thread formats at once, so that the rows take little beside the sums.
const BLOCK_BYTES: usize = 1 << 20;

impl Scored {
    /// Writes a row a person to `path`. For each column it has the average over the variants with a
    /// call and the percentage without one, which is 100 where the genotypes hold no variant of the
    /// column. With `components` it has the sum and the number of variants without a call, and the
    /// lines before the rows say how many variants there are.
    pub fn write(
        &self,
        path: &Path,
        regions: Option<&HashMap<String, GenomicRegion>>,
        components: bool,
    ) -> io::Result<()> {
        crate::output::write_atomically(path, |writer| {
            self.write_header(writer, regions, components)?;
            write_rows(writer, &self.people, self.columns.len(), |text, person, column| {
                let missing = self.missing[person * self.columns.len() + column];
                let mut buffer = ryu::Buffer::new();
                text.push(b'\t');
                if components {
                    text.extend_from_slice(buffer.format(self.sum(person, column)).as_bytes());
                    write!(text, "\t{missing}").expect("a vector takes any text");
                } else {
                    let share = match self.variants[column] {
                        0 => 100.0,
                        variants => missing as f32 / variants as f32 * 100.0,
                    };
                    text.extend_from_slice(buffer.format(self.average(person, column)).as_bytes());
                    text.push(b'\t');
                    text.extend_from_slice(buffer.format(share).as_bytes());
                }
            })
        })
    }

    fn write_header(
        &self,
        writer: &mut impl Write,
        regions: Option<&HashMap<String, GenomicRegion>>,
        components: bool,
    ) -> io::Result<()> {
        if components {
            writeln!(writer, "#SCORE_VARIANT_COUNT\tSCORE\tCOUNT")?;
            for (name, count) in self.columns.iter().zip(&self.variants) {
                writeln!(writer, "#SCORE_VARIANT_COUNT\t{name}\t{count}")?;
            }
        }
        let mut restricted = self.columns.iter().filter_map(|name| Some((name, regions?.get(name)?))).peekable();
        if restricted.peek().is_some() {
            writeln!(writer, "#REGION\tSCORE\tINTERVAL")?;
        }
        for (name, region) in restricted {
            writeln!(writer, "#REGION\t{name}\t{region}")?;
        }
        if !self.joint_rows.is_empty() {
            writeln!(writer, "#LEFT_OUT\tSCORE\tROWS\tSHARE_OF_ABSOLUTE_WEIGHT")?;
        }
        for JointRows { score, rows, share } in &self.joint_rows {
            writeln!(writer, "#LEFT_OUT\t{score}\t{rows}\t{share:.6}")?;
        }
        let of_column = if components { ["SUM", "MISSING_CT"] } else { ["AVG", "MISSING_PCT"] };
        write!(writer, "#IID")?;
        for name in &self.columns {
            write!(writer, "\t{name}_{}\t{name}_{}", of_column[0], of_column[1])?;
        }
        writeln!(writer)
    }
}

/// Writes a row for each of `people`: the IID, and what `cell` adds to the text for the person's place
/// and each column. Threads format blocks of rows, which are written in order.
fn write_rows(
    writer: &mut impl Write,
    people: &[String],
    columns: usize,
    cell: impl Fn(&mut Vec<u8>, usize, usize) + Sync,
) -> io::Result<()> {
    // A cell is mostly two tabs, a sum of up to 24 characters and a short share.
    let row_bytes = people.first().map_or(16, String::len) + 1 + columns * 36;
    let rows = (BLOCK_BYTES / row_bytes).max(1);
    let mut texts = vec![Vec::new(); rayon::current_num_threads()];
    let together = rows * texts.len();
    for (round, of_round) in people.chunks(together).enumerate() {
        texts.par_iter_mut().zip(of_round.par_chunks(rows)).enumerate().for_each(|(block, (text, of_block))| {
            text.clear();
            let first = round * together + block * rows;
            for (person, iid) in (first..).zip(of_block) {
                text.extend_from_slice(iid.as_bytes());
                (0..columns).for_each(|column| cell(text, person, column));
                text.push(b'\n');
            }
        });
        for text in &texts[..of_round.len().div_ceil(rows)] {
            writer.write_all(text)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::VariantCalls;
    use crate::score::run::{Options, score};
    use crate::score::types::ScoreFiles;

    /// Rows so wide that a block holds two, and so many that every thread formats several blocks.
    #[test]
    fn rows_formatted_together_are_those_formatted_one_by_one() {
        let columns = BLOCK_BYTES / 100;
        for people in [0, 1, 6 * rayon::current_num_threads() + 1] {
            let people: Vec<String> = (0..people).map(|person| format!("P{person}")).collect();
            let digit = |person: usize, column: usize| b'0' + ((7 * person + column) % 10) as u8;
            let mut written = Vec::new();
            write_rows(&mut written, &people, columns, |text, person, column| text.push(digit(person, column)))
                .expect("written");
            let mut expected = Vec::new();
            for (person, iid) in people.iter().enumerate() {
                expected.extend_from_slice(iid.as_bytes());
                expected.extend((0..columns).map(|column| digit(person, column)));
                expected.push(b'\n');
            }
            assert!(written == expected, "{} people", people.len());
        }
    }

    /// The genotypes hold no variant of T, so nothing is known of it.
    #[test]
    fn the_file_gives_averages_or_components() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = |name: &str, text: String| {
            let path = dir.path().join(name);
            std::fs::write(&path, text).expect("write");
            path
        };
        let genotypes = file(
            "cohort.vcf",
            "##fileformat=VCFv4.2\n##contig=<ID=1>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1\tP2\n\
             1\t5\t.\tC\tT\t.\t.\t.\tGT\t0/1\t1/1\n1\t9\t.\tC\tT\t.\t.\t.\tGT\t1/1\t./.\n"
                .to_string(),
        );
        let files = [("S", "1:5\tT\tC\t0.5\n1:9\tT\tC\t2\n"), ("T", "1:7\tT\tC\t1\n")]
            .map(|(name, rows)| file(name, format!("variant_id\teffect_allele\tother_allele\t{name}\n{rows}")));
        let mut source = VariantCalls::open(&genotypes).expect("opened");
        let mut scored = score(&mut source, &ScoreFiles::new(&files), &Options::default()).expect("scored");
        let results = dir.path().join("results.sscore");
        let text = |scored: &Scored, regions: Option<&HashMap<String, GenomicRegion>>, components| {
            scored.write(&results, regions, components).expect("written");
            std::fs::read_to_string(&results).expect("read")
        };
        assert_eq!(
            text(&scored, None, false),
            "#IID\tS_AVG\tS_MISSING_PCT\tT_AVG\tT_MISSING_PCT\n\
             P1\t2.25\t0.0\t0.0\t100.0\nP2\t1.0\t50.0\t0.0\t100.0\n"
        );
        scored.joint_rows.push(JointRows { score: "S".to_string(), rows: 2, share: 0.125 });
        let regions = HashMap::from([("S".to_string(), GenomicRegion { chromosome: 23, start: 1, end: 9 })]);
        assert_eq!(
            text(&scored, Some(&regions), true),
            "#SCORE_VARIANT_COUNT\tSCORE\tCOUNT\n#SCORE_VARIANT_COUNT\tS\t2\n#SCORE_VARIANT_COUNT\tT\t0\n\
             #REGION\tSCORE\tINTERVAL\n#REGION\tS\tchrX:1-9\n\
             #LEFT_OUT\tSCORE\tROWS\tSHARE_OF_ABSOLUTE_WEIGHT\n#LEFT_OUT\tS\t2\t0.125000\n\
             #IID\tS_SUM\tS_MISSING_CT\tT_SUM\tT_MISSING_CT\nP1\t4.5\t0\t0.0\t0\nP2\t1.0\t1\t0.0\t0\n"
        );
    }
}
