//! The FILTER of VCF, BCF and `.pvar` records: whether a record failed one, and what a run says about those.

use std::collections::BTreeMap;
use std::path::Path;

/// The filters that the text of a FILTER column says its record failed; empty for a record that
/// passed or was not filtered.
pub(crate) fn failed(filter: &str) -> &str {
    if matches!(filter, "." | "PASS") { "" } else { filter }
}

/// Why `--set-failed-calls-missing` is refused for `genotypes` without a FILTER.
pub(crate) fn no_filter(genotypes: &Path) -> String {
    format!("--set-failed-calls-missing needs a VCF, BCF or .pgen: '{}' has no FILTER.", genotypes.display())
}

/// The sites a run read whose record failed a filter, and how many of them failed each. The
/// converter's report names them as here.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
pub struct FailedFilters {
    #[serde(rename = "failed_filter_records")]
    sites: usize,
    #[serde(rename = "failed_filters")]
    by_name: BTreeMap<String, usize>,
}

impl FailedFilters {
    /// Counts a site whose record failed `filters`, if there are any.
    pub(crate) fn add(&mut self, filters: &str) {
        if filters.is_empty() {
            return;
        }
        self.sites += 1;
        for name in filters.split(';') {
            *self.by_name.entry(name.to_string()).or_default() += 1;
        }
    }

    /// Adds the sites that `other` counts.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.sites += other.sites;
        for (name, sites) in &other.by_name {
            *self.by_name.entry(name.clone()).or_default() += sites;
        }
    }

    /// Says how many of the sites a run `used` failed a filter and which, and what became of their
    /// calls: `missing` with `--set-failed-calls-missing`.
    pub fn report(&self, used: &str, missing: bool) {
        if self.sites == 0 {
            return;
        }
        let mut names: Vec<_> = self.by_name.iter().collect();
        names.sort_by_key(|&(_, sites)| std::cmp::Reverse(sites));
        let names: Vec<String> = names.into_iter().map(|(name, sites)| format!("{name} {sites}")).collect();
        let calls = if missing {
            "Their calls are missing"
        } else {
            "Their calls count all the same; to leave them missing, add --set-failed-calls-missing"
        };
        eprintln!("> {} {used} site(s) failed a filter ({}). {calls}.", self.sites, names.join(", "));
    }
}
