//! What the scoring files share.

use crate::adapt_plink2::GenomeBuild;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenomicRegion {
    pub chromosome: u8,
    pub start: u32,
    pub end: u32,
}

impl GenomicRegion {
    #[inline]
    pub fn contains(&self, key: (u8, u32)) -> bool {
        key.0 == self.chromosome && key.1 >= self.start && key.1 <= self.end
    }
}

/// The score files of a run, and how to read them.
#[derive(Debug, Clone, Copy)]
pub struct ScoreFiles<'a> {
    pub paths: &'a [PathBuf],
    /// The scores restricted to a region, by name.
    pub regions: Option<&'a HashMap<String, GenomicRegion>>,
    /// The genotypes' build, when it is known without looking at them, and what says so.
    pub genome_build: Option<(GenomeBuild, &'a str)>,
    /// Leave out rows that weigh several variants together instead of refusing their file
    /// (`--leave-out-joint-rows`).
    pub leave_out_joint_rows: bool,
}

impl<'a> ScoreFiles<'a> {
    pub fn new(paths: &'a [PathBuf]) -> Self {
        Self { paths, regions: None, genome_build: None, leave_out_joint_rows: false }
    }
}

/// What a score lacks because its rows that weigh several variants together were left out.
#[derive(Debug, Clone, PartialEq)]
pub struct JointRows {
    pub score: String,
    pub rows: u64,
    /// Their share of the sum of the absolute weights of all the score's rows.
    pub share: f64,
}

impl fmt::Display for GenomicRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chr{}:{}-{}", chromosome_label(self.chromosome), self.start, self.end)
    }
}

/// A chromosome's number, by any of its usual names. The pseudoautosomal regions have names of
/// their own in PLINK files (`25`, `XY`, `PAR1`, `PAR2`) and X positions, so they are X.
pub fn parse_chromosome_label(label: &str) -> Result<u8, String> {
    let label = label.trim();
    let name = match label.get(..3) {
        Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &label[3..],
        _ => label,
    };
    if let Ok(number) = name.parse::<u8>() {
        return Ok(if number == 25 { 23 } else { number });
    }
    [("X", 23), ("Y", 24), ("MT", 26), ("M", 26), ("XY", 23), ("PAR1", 23), ("PAR2", 23)]
        .into_iter()
        .find(|(known, _)| name.eq_ignore_ascii_case(known))
        .map(|(_, number)| number)
        .ok_or_else(|| {
            format!(
                "Invalid chromosome format '{label}'. Expected a number, 'X', 'Y', 'XY', 'MT', or a 'chr' prefix."
            )
        })
}

/// The name of chromosome `number` in messages and reports.
pub fn chromosome_label(number: u8) -> String {
    match number {
        23 => "X".to_string(),
        24 => "Y".to_string(),
        26 => "MT".to_string(),
        n => n.to_string(),
    }
}

/// What one copy of an allele adds to a score that gives it `weight`. Everybody is written with two
/// copies on every chromosome; on Y and MT the two are one, as `plink2 --score` counts them.
pub fn weight_per_copy(chromosome: u8, weight: f64) -> f64 {
    if matches!(chromosome, 24 | 26) { weight / 2.0 } else { weight }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chromosome_label_supports_common_variants() {
        assert_eq!(parse_chromosome_label("1").unwrap(), 1);
        assert_eq!(parse_chromosome_label("chr2").unwrap(), 2);
        assert_eq!(parse_chromosome_label("chrX").unwrap(), 23);
        for name in ["25", "XY", "chrxy", "PAR1", "par2"] {
            assert_eq!(parse_chromosome_label(name).unwrap(), 23);
        }
        assert_eq!(parse_chromosome_label("MT").unwrap(), 26);
        assert_eq!(parse_chromosome_label("chrM").unwrap(), 26);
    }

    #[test]
    fn parse_chromosome_label_rejects_unicode_without_panicking() {
        for label in ["🧬1", "éé", "c日本", "chr🧬"] {
            assert!(parse_chromosome_label(label).is_err());
        }
    }

    #[test]
    fn genomic_region_contains_enforces_bounds() {
        let region = GenomicRegion {
            chromosome: 1,
            start: 100,
            end: 200,
        };

        assert!(region.contains((1, 150)));
        assert!(!region.contains((1, 50)));
        assert!(!region.contains((2, 150)));
        assert!(!region.contains((1, 250)));
    }
}
