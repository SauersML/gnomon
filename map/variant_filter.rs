use crate::calls::{Chrom, Positions};
use crate::pipeline_error::PipelineError;
use crate::shared::files::open_text_source;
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
                let filter = VariantFilter::from_keys(stored);
                for data in names {
                    for (first, second, kind) in [("A", "G", MatchKind::Exact), ("G", "A", MatchKind::Swap)] {
                        let found = filter.match_key(&VariantKey::new_with_alleles(data, 5, first, second));
                        assert_eq!(found.map(|(kind, _)| kind), Some(kind), "{data}");
                    }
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
        assert!(filter.contains(&VariantKey::new("22", 7)));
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
