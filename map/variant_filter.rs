use crate::pipeline_error::PipelineError;
use crate::shared::files::open_text_source;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io;
use std::path::Path;

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct VariantKey {
    pub chromosome: String,
    pub position: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alleles: Option<(String, String)>,
}

impl VariantKey {
    pub fn new(chromosome: &str, position: u64) -> Self {
        let chromosome = normalize_chromosome(chromosome);
        Self {
            chromosome,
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
        let chromosome = normalize_chromosome(chromosome);
        Self {
            chromosome,
            position,
            alleles: Some((normalize_allele(ref_allele), normalize_allele(alt_allele))),
        }
    }
}

/// Normalizes an allele for hashing/comparison: trims surrounding whitespace and
/// upper-cases. Chromosomes are already normalized to upper-case, so without this
/// a model key carrying `A/G` and a dataset record carrying `a/g` would compare
/// unequal and the variant would silently drop out of the projection overlap.
fn normalize_allele(allele: &str) -> String {
    allele.trim().to_ascii_uppercase()
}

fn normalize_chromosome(chromosome: &str) -> String {
    without_chr(chromosome).to_ascii_uppercase()
}

pub(crate) fn without_chr(chromosome: &str) -> &str {
    let name = chromosome.trim();
    match name.get(..3) {
        Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &name[3..],
        _ => name,
    }
}

/// Whether `chromosome` is one of 1 to 22, with or without `chr`. X, Y, MT, the
/// pseudoautosomal codes, unplaced variants and other contigs are not.
pub(crate) fn is_autosome(chromosome: &str) -> bool {
    without_chr(chromosome)
        .parse::<u8>()
        .is_ok_and(|number| (1..=22).contains(&number))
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

#[derive(Clone, Debug)]
pub struct VariantFilter {
    unique: HashSet<VariantKey>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    Exact,
    Wildcard,
    Swap,
}

impl VariantFilter {
    pub fn from_file(path: &Path) -> Result<Self, VariantListError> {
        let mut reader = open_text_source(path)?;
        let mut unique = HashSet::new();
        let mut first_record = true;

        let mut line_number = 0usize;
        while let Some(raw_line) = reader.next_line()? {
            line_number += 1;
            let line = std::str::from_utf8(raw_line).map_err(|err| VariantListError::Parse {
                line: line_number,
                message: format!("line is not valid UTF-8: {err}"),
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            let mut fields = trimmed.split_whitespace();
            let chrom = match fields.next() {
                Some(value) => value,
                None => continue,
            };
            let pos_text = match fields.next() {
                Some(value) => value,
                None => {
                    return Err(VariantListError::Parse {
                        line: line_number,
                        message: "expected a position column".into(),
                    });
                }
            };

            let is_first_record = first_record;
            first_record = false;
            if is_first_record
                && (chrom.eq_ignore_ascii_case("chrom")
                    || chrom.eq_ignore_ascii_case("chr")
                    || chrom.eq_ignore_ascii_case("chromosome"))
                && (pos_text.eq_ignore_ascii_case("pos")
                    || pos_text.eq_ignore_ascii_case("position")
                    || pos_text.eq_ignore_ascii_case("bp"))
            {
                continue;
            }

            let position: u64 = match pos_text.parse() {
                Ok(value) if value > 0 => value,
                Ok(_) => {
                    return Err(VariantListError::Parse {
                        line: line_number,
                        message: "position must be positive".into(),
                    });
                }
                Err(_) => {
                    return Err(VariantListError::Parse {
                        line: line_number,
                        message: format!("invalid position value: {pos_text}"),
                    });
                }
            };

            let key = VariantKey::new(chrom, position);
            unique.insert(key);
        }

        if unique.is_empty() {
            return Err(VariantListError::Parse {
                line: 0,
                message: "variant list did not contain any usable records".into(),
            });
        }

        Ok(Self { unique })
    }

    pub fn from_keys(keys: impl IntoIterator<Item = VariantKey>) -> Self {
        let mut unique = HashSet::new();
        for key in keys {
            unique.insert(key);
        }
        Self { unique }
    }

    /// Drops the variants outside the autosomes and returns how many those were.
    pub(crate) fn retain_autosomes(&mut self) -> usize {
        let requested = self.unique.len();
        self.unique.retain(|key| is_autosome(&key.chromosome));
        requested - self.unique.len()
    }

    pub fn match_status(&self, key: &VariantKey) -> Option<MatchKind> {
        self.match_key(key).map(|(kind, _)| kind)
    }

    pub fn match_key(&self, key: &VariantKey) -> Option<(MatchKind, VariantKey)> {
        if self.unique.contains(key) {
            return Some((MatchKind::Exact, key.clone()));
        }
        if let Some((ref r, ref a)) = key.alleles {
            let wildcard = VariantKey {
                chromosome: key.chromosome.clone(),
                position: key.position,
                alleles: None,
            };
            if self.unique.contains(&wildcard) {
                return Some((MatchKind::Wildcard, wildcard));
            }

            let swapped = VariantKey {
                chromosome: key.chromosome.clone(),
                position: key.position,
                alleles: Some((a.clone(), r.clone())),
            };
            if self.unique.contains(&swapped) {
                return Some((MatchKind::Swap, swapped));
            }
        }
        None
    }

    pub fn contains(&self, key: &VariantKey) -> bool {
        self.match_status(key).is_some()
    }

    pub fn requested_unique(&self) -> usize {
        self.unique.len()
    }

    pub fn missing_keys(&self, matched: &HashSet<VariantKey>) -> Vec<VariantKey> {
        self.unique
            .iter()
            .filter(|key| !matched.contains(*key))
            .cloned()
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct VariantSelection {
    pub indices: Vec<usize>,
    pub keys: Vec<VariantKey>,
    pub match_kinds: Vec<MatchKind>,
    pub missing: Vec<VariantKey>,
    pub requested_unique: usize,
}

impl VariantSelection {
    pub fn matched_unique(&self) -> usize {
        self.keys.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::Path;

    #[test]
    fn autosomes_are_the_chromosomes_1_to_22() {
        for name in ["1", "22", "chr7", "CHR07", " 10 "] {
            assert!(is_autosome(name), "{name}");
        }
        for name in [
            "0", "23", "25", "X", "chrXY", "Y", "MT", "chrM", "1_alt", "chr", "",
        ] {
            assert!(!is_autosome(name), "{name}");
        }
        let mut filter = parse_list("chr1 5\nX 5\nchrM 9\n22 7\n").expect("list");
        assert_eq!(filter.retain_autosomes(), 2);
        assert_eq!(filter.requested_unique(), 2);
        assert!(filter.contains(&VariantKey::new("22", 7)));
    }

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
        assert_eq!(VariantKey::new(" cHrX ", 1).chromosome, "X");
    }

    #[test]
    fn variant_list_accepts_only_an_initial_recognized_header() {
        for header in ["chr pos", "CHROM BP", "chromosome position"] {
            let filter = parse_list(&format!("# comment\n\n{header}\nchr1 42\n2 73\n"))
                .expect("valid header");
            assert_eq!(filter.requested_unique(), 2);
            assert!(filter.contains(&VariantKey::new("1", 42)));
            assert!(filter.contains(&VariantKey::new("2", 73)));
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

    #[test]
    fn variant_filter_loads_remote_variant_list() {
        let url = "https://github.com/SauersML/genomic_pca/raw/refs/heads/main/data/GSAv2_hg38.tsv";
        let filter = VariantFilter::from_file(Path::new(url))
            .expect("remote variant list should be parsed successfully");

        assert!(
            filter.requested_unique() > 10,
            "expected multiple variants to be parsed"
        );
        assert!(filter.contains(&VariantKey::new("1", 102_914_837)));
    }
}
