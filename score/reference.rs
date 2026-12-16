//! The bases of a reference genome, for the positions whose calls a gVCF gives without them.

use crate::score::types::{chromosome_label, parse_chromosome_label};
use memchr::{memchr, memchr_iter};
use memmap2::Mmap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A reference genome's FASTA file, read where it lies.
pub(crate) struct Reference {
    path: PathBuf,
    text: Mmap,
    /// Found when a base is first asked for, which only a gVCF does: it reads the whole file.
    sequences: OnceLock<Vec<Sequence>>,
}

/// One chromosome's sequence.
struct Sequence {
    chromosome: u8,
    /// The part of the text that holds it.
    text: Range<usize>,
    /// The bases on each of its lines but the last, and the bytes with the line's end.
    line_bases: usize,
    line_bytes: usize,
}

impl Reference {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let unusable = |reason: &str| format!("Could not read the reference genome '{}': {reason}.", path.display());
        let file = File::open(path).map_err(|err| unusable(&err.to_string()))?;
        // SAFETY: the map is read only, and nothing here writes to the file.
        let text = unsafe { Mmap::map(&file) }.map_err(|err| unusable(&err.to_string()))?;
        if text.first() != Some(&b'>') {
            return Err(unusable("it is not an uncompressed FASTA file"));
        }
        Ok(Self {
            path: path.to_path_buf(),
            text,
            sequences: OnceLock::new(),
        })
    }

    /// The base at `position`, counted from 1, of `chromosome`; `None` where the genome has none, or
    /// holds an N.
    pub(crate) fn base(&self, chromosome: u8, position: u32) -> Option<&'static str> {
        let sequences = self.sequences.get_or_init(|| sequences(&self.text));
        let sequence = sequences.iter().find(|sequence| sequence.chromosome == chromosome)?;
        let index = (position as usize).checked_sub(1)?;
        let offset = index / sequence.line_bases * sequence.line_bytes + index % sequence.line_bases;
        let base = self.text[sequence.text.clone()].get(offset)?.to_ascii_uppercase();
        ["A", "C", "G", "T"].into_iter().find(|name| name.as_bytes() == [base])
    }

    /// Refuses a genome that has another base at `position` of `chromosome` than the input, whose
    /// REF there starts with `base`.
    pub(crate) fn check(&self, chromosome: u8, position: u32, base: u8) -> Result<(), String> {
        let written = base.to_ascii_uppercase();
        match self.base(chromosome, position) {
            Some(own) if b"ACGT".contains(&written) && own.as_bytes() != [written] => Err(format!(
                "The reference genome '{}' has {own} at {}:{position}, where the input has {}, so the input was called on another one. Give that one with --reference.",
                self.path.display(),
                chromosome_label(chromosome),
                char::from(written)
            )),
            _ => Ok(()),
        }
    }
}

/// The sequences of `text` that are named as a chromosome.
fn sequences(text: &[u8]) -> Vec<Sequence> {
    let starts: Vec<usize> = memchr_iter(b'>', text)
        .filter(|&start| start == 0 || text[start - 1] == b'\n')
        .collect();
    let ends = starts.iter().skip(1).copied().chain([text.len()]);
    starts
        .iter()
        .zip(ends)
        .filter_map(|(&start, end)| {
            let header = &text[start + 1..start + memchr(b'\n', &text[start..end])?];
            let name = header.split(|byte| byte.is_ascii_whitespace()).next()?;
            let chromosome = parse_chromosome_label(std::str::from_utf8(name).ok()?).ok()?;
            let sequence = start + header.len() + 2..end;
            let line_bytes = memchr(b'\n', &text[sequence.clone()]).map_or(sequence.len(), |end| end + 1);
            let line_bases = text[sequence.start..sequence.start + line_bytes].trim_ascii_end().len();
            (line_bases > 0).then_some(Sequence {
                chromosome,
                text: sequence,
                line_bases,
                line_bytes,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bases_are_read_across_lines_and_checked_against_the_input() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("genome.fa");
        for end in ["\n", "\r\n"] {
            let text = [">chr1 the first", "ACGT", "acgt", "NA", ">other", "TTTT", ">MT", "GATTACA"].join(end);
            std::fs::write(&path, text).expect("write FASTA");
            let genome = Reference::open(&path).expect("open");
            let read = |chromosome: u8, positions: Range<u32>| -> Vec<Option<&str>> {
                positions.map(|position| genome.base(chromosome, position)).collect()
            };
            let (a, c, g, t) = (Some("A"), Some("C"), Some("G"), Some("T"));
            assert_eq!(read(1, 0..12), [None, a, c, g, t, a, c, g, t, None, a, None]);
            assert_eq!(read(26, 1..9), [g, a, t, t, a, c, a, None]);
            assert_eq!(read(2, 1..2), [None]);
            assert_eq!(genome.check(1, 2, b'c'), Ok(()));
            assert_eq!(genome.check(1, 9, b'C'), Ok(()));
            assert_eq!(genome.check(2, 9, b'C'), Ok(()));
            let refused = genome.check(1, 5, b'G').expect_err("another base");
            assert!(refused.contains("has A at 1:5, where the input has G"), "{refused}");
        }
        std::fs::write(&path, b"\x1f\x8b\x08").expect("write");
        assert!(Reference::open(&path).is_err());
    }
}
