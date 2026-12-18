use crate::calls::{Chrom, Positions};
use crate::pipeline_error::PipelineError;
use crate::text::open_text_source;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::HashSet;
use std::io;
use std::path::Path;

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct VariantKey {
    #[serde(deserialize_with = "stored_chromosome")]
    pub chromosome: String,
    pub position: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alleles: Option<(String, String)>,
}

/// The name that [`VariantKey::new`] gives a chromosome, for a stored one: a model may hold the name
/// of the file it was fitted on, such as `23`, and has to match files that say `chrX`.
fn stored_chromosome<'de, D: Deserializer<'de>>(stored: D) -> Result<String, D::Error> {
    Ok(Chrom::parse(&String::deserialize(stored)?).to_string())
}

impl VariantKey {
    pub fn new(chromosome: &str, position: u64) -> Self {
        Self {
            chromosome: Chrom::parse(chromosome).to_string(),
            position,
            alleles: None,
        }
    }

    pub fn new_with_alleles(
        chromosome: &str,
        position: u64,
        ref_allele: &str,
        alt_allele: &str,
    ) -> Self {
        Self {
            chromosome: Chrom::parse(chromosome).to_string(),
            position,
            alleles: Some((normalize_allele(ref_allele), normalize_allele(alt_allele))),
        }
    }

    pub(crate) fn chrom(&self) -> Chrom {
        Chrom::parse(&self.chromosome)
    }
}

/// Normalizes an allele for hashing/comparison: trims surrounding whitespace and
/// upper-cases. Chromosomes are already normalized to upper-case, so without this
/// a model key carrying `A/G` and a dataset record carrying `a/g` would compare
/// unequal and the variant would silently drop out of the projection overlap.
fn normalize_allele(allele: &str) -> String {
    allele.trim().to_ascii_uppercase()
}

#[derive(Debug)]
pub enum VariantListError {
    Io(io::Error),
    Parse { line: usize, message: String },
}

impl From<io::Error> for VariantListError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PipelineError> for VariantListError {
    fn from(err: PipelineError) -> Self {
        Self::Io(io::Error::other(err.to_string()))
    }
}

/// The places that a list of variants names.
#[derive(Clone, Debug)]
pub struct VariantFilter {
    unique: HashSet<VariantKey>,
}

fn is_header(chrom: &str, position: &str) -> bool {
    let is_one_of = |text: &str, names: [&str; 3]| names.iter().any(|name| text.eq_ignore_ascii_case(name));
    is_one_of(chrom, ["chrom", "chr", "chromosome"]) && is_one_of(position, ["pos", "position", "bp"])
}

impl VariantFilter {
    /// The variants that a list names by a chromosome and a position on each line, whatever follows
    /// them. The first line may be a header.
    pub fn from_file(path: &Path) -> Result<Self, VariantListError> {
        let mut reader = open_text_source(path)?;
        let mut unique = HashSet::new();
        let mut may_be_header = true;
        let mut line = 0;
        while let Some(text) = reader.next_line()? {
            line += 1;
            let wrong = |message: String| VariantListError::Parse { line, message };
            let text = std::str::from_utf8(text)
                .map_err(|error| wrong(format!("line is not valid UTF-8: {error}")))?;
            let mut fields = text.split_whitespace();
            let Some(chrom) = fields.next().filter(|field| !field.starts_with('#')) else {
                continue;
            };
            let position = fields.next().ok_or_else(|| wrong("expected a position column".into()))?;
            if std::mem::take(&mut may_be_header) && is_header(chrom, position) {
                continue;
            }
            match position.parse() {
                Ok(0) => return Err(wrong("position must be positive".into())),
                Ok(position) => unique.insert(VariantKey::new(chrom, position)),
                Err(_) => return Err(wrong(format!("invalid position value: {position}"))),
            };
        }
        if unique.is_empty() {
            return Err(VariantListError::Parse {
                line: 0,
                message: "variant list did not contain any usable records".into(),
            });
        }
        Ok(Self { unique })
    }

    /// The place of `key`, whatever its alleles are, if the list names it.
    pub(crate) fn place_of(&self, key: &VariantKey) -> Option<VariantKey> {
        let place = VariantKey { chromosome: key.chromosome.clone(), position: key.position, alleles: None };
        self.unique.contains(&place).then_some(place)
    }

    /// Where the variants lie.
    pub(crate) fn positions(&self) -> Positions {
        let position = |key: &VariantKey| Some((key.chrom(), u32::try_from(key.position).ok()?));
        self.unique.iter().filter_map(position).collect()
    }

    pub(crate) fn chromosomes(&self) -> impl Iterator<Item = Chrom> + '_ {
        self.unique.iter().map(VariantKey::chrom)
    }

    /// Drops the variants outside chromosomes 1 to 22.
    pub(crate) fn retain_autosomes(&mut self) {
        self.unique.retain(|key| key.chrom().is_autosome());
    }

    pub fn requested_unique(&self) -> usize {
        self.unique.len()
    }
}

/// What a variant's calls have to be like for a fit to use it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Filters {
    /// The least minor allele frequency.
    pub maf: Option<f64>,
    /// The largest share of the people without a call.
    pub geno: Option<f64>,
}

impl Filters {
    pub fn keep_everything(self) -> bool {
        self.maf.is_none() && self.geno.is_none()
    }

    /// Whether a variant stays that has `calls` calls among `people`, of `copies` copies
    /// together.
    pub fn keep(self, copies: f64, calls: usize, people: usize) -> bool {
        let missing = (people - calls) as f64;
        let frequency = (copies / (2.0 * calls as f64)).clamp(0.0, 1.0);
        self.geno.is_none_or(|most| missing <= most * people as f64)
            && self
                .maf
                .is_none_or(|least| calls > 0 && frequency.min(1.0 - frequency) >= least)
    }
}

/// How many copies there are among `calls` together, and how many of these are no missing call.
pub(super) fn sum_and_count(calls: &[f64]) -> (f64, usize) {
    let present = calls.iter().filter(|call| !call.is_nan());
    (present.clone().sum(), present.count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn parse_list(contents: &str) -> Result<VariantFilter, VariantListError> {
        let mut file = tempfile::NamedTempFile::new().expect("variant list fixture");
        file.write_all(contents.as_bytes())
            .expect("write variant list");
        VariantFilter::from_file(file.path())
    }

    #[test]
    fn chromosome_normalization_preserves_unicode_contigs() {
        assert_eq!(VariantKey::new(" 日本語 ", 1).chromosome, "日本語");
        assert_eq!(VariantKey::new(" éé ", 1).chromosome, "éé");
        assert_eq!(VariantKey::new(" ChR日本語 ", 1).chromosome, "日本語");
        for x in [" cHrX ", "23", "chr25", "PAR1"] {
            assert_eq!(VariantKey::new(x, 1).chromosome, "X");
        }
    }

    /// A model stored under any name of a chromosome matches data under any other.
    #[test]
    fn a_stored_key_matches_whatever_its_file_called_the_chromosome() {
        for names in [&["X", "23", "chrX", "x", "25", "XY", "PAR1"][..], &["MT", "26", "chrM", "M"], &["Y", "24"], &["7", "chr7"]] {
            for stored in names {
                let stored = format!(r#"[{{"chromosome":"{stored}","position":5,"alleles":["A","G"]}}]"#);
                let stored: Vec<VariantKey> = serde_json::from_str(&stored).expect("stored keys");
                assert_eq!(stored[0].chromosome, names[0]);
                for data in names {
                    assert_eq!(stored[0], VariantKey::new_with_alleles(data, 5, "A", "G"), "{data}");
                }
            }
        }
    }

    #[test]
    fn autosomes_are_the_chromosomes_1_to_22() {
        for name in ["1", "22", "chr7", "CHR07", " 10 "] {
            assert!(VariantKey::new(name, 1).chrom().is_autosome(), "{name}");
        }
        for name in [
            "0", "23", "25", "X", "chrXY", "PAR1", "Y", "MT", "chrM", "1_alt", "chr", "",
        ] {
            assert!(!VariantKey::new(name, 1).chrom().is_autosome(), "{name}");
        }
        let mut filter = parse_list("chr1 5\nX 5\nchrM 9\n22 7\n").expect("list");
        filter.retain_autosomes();
        assert_eq!(filter.requested_unique(), 2);
        assert!(filter.place_of(&VariantKey::new("22", 7)).is_some());
    }

    #[test]
    fn variant_list_accepts_only_an_initial_recognized_header() {
        for header in ["chr pos", "CHROM BP", "chromosome position"] {
            let filter = parse_list(&format!("# comment\n\n{header}\nchr1 42\n2 73\n"))
                .expect("valid header");
            assert_eq!(filter.requested_unique(), 2);
            for (chrom, position, named) in [("1", 42, true), ("2", 73, true), ("1", 73, false)] {
                let place = VariantKey::new(chrom, position);
                let found = filter.place_of(&VariantKey::new_with_alleles(chrom, position, "A", "G"));
                assert_eq!(found, named.then_some(place));
            }
        }
        let filter = parse_list("1 42\n2 73\n").expect("headerless list");
        assert_eq!(filter.requested_unique(), 2);
    }

    #[test]
    fn variant_list_never_silently_drops_malformed_positions() {
        for (contents, expected_line) in [
            ("1 invalid\n2 73\n", 1),
            ("1 42\n2 invalid\n3 73\n", 2),
            ("1 42\nchrom pos\n2 73\n", 2),
            ("1 pos\n2 73\n", 1),
            ("chr pos\n1 0\n2 73\n", 2),
        ] {
            assert!(
                matches!(parse_list(contents), Err(VariantListError::Parse { line, .. }) if line == expected_line),
                "malformed row must be reported at line {expected_line}: {contents:?}"
            );
        }
    }
}
