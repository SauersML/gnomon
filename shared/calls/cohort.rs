//! One cohort whose files are of several kinds, as a folder may hold them.
//!
//! Each chromosome comes from the first kind that holds a row of it, so some may be in `.bed` filesets and
//! others in `.pgen` ones. Which chromosomes a kind holds is known once a pass has gone over its files.

use super::rows::failed;
use super::{Build, CallSource, Calls, Chrom, Locus, Positions, Progress, Sample, SiteBatch, Unit};
use crate::filters::FailedFilters;
use crate::pipeline_error::PipelineError;
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The genotypes of one kind, with what its files are called.
pub(super) type Kind = (&'static str, Box<dyn CallSource>);

pub(super) struct Cohort {
    folder: PathBuf,
    /// In the order in which they are asked for a chromosome. A VCF comes first.
    kinds: Vec<Kind>,
    samples: Vec<Sample>,
    /// As in [`CallSource::highest`] and [`CallSource::failed_filters`].
    highest: Vec<(Chrom, u32)>,
    failed_filters: Option<FailedFilters>,
    /// Whether a pass has said which files it read.
    said: bool,
}

impl Cohort {
    /// The `kinds` of genotypes in `folder`, whose files must all list the same people in the same order.
    pub(super) fn new(folder: &Path, kinds: Vec<Kind>) -> Result<Self, PipelineError> {
        let mut samples = kinds[0].1.samples().to_vec();
        for (kind, source) in &kinds[1..] {
            let refused = |problem: String| {
                failed(folder, format!("a folder is read as one cohort, but {problem}. Name the files of one kind instead of the folder"))
            };
            if let Some(problem) = difference((kinds[0].0, &samples[..]), (*kind, source.samples())) {
                return Err(refused(problem));
            }
            for (person, other) in samples.iter_mut().zip(source.samples()) {
                if person.sex == 0 {
                    person.sex = other.sex;
                } else if other.sex != 0 && other.sex != person.sex {
                    return Err(refused(format!("its {kind} files give '{}' another sex than those before them", person.iid)));
                }
            }
        }
        Ok(Self { folder: folder.to_path_buf(), kinds, samples, highest: Vec::new(), failed_filters: None, said: false })
    }

    /// Says once, in one line, which files the chromosomes come from.
    fn say(&mut self, taken: &Taken) {
        if !taken.given.is_empty() && !std::mem::replace(&mut self.said, true) {
            eprintln!("> {}: {}.", self.folder.display(), taken.told());
        }
    }
}

/// How the people of two kinds of files differ, with their names, or `None` where they are the same in the same
/// order.
fn difference((one, ones): (&str, &[Sample]), (other, others): (&str, &[Sample])) -> Option<String> {
    let place = ones.iter().zip(others).position(|(a, b)| a.iid != b.iid);
    if place.is_none() && ones.len() == others.len() {
        return None;
    }
    let mut said = Vec::new();
    for (kind, mine, theirs) in [(one, ones, others), (other, others, ones)] {
        let theirs: HashSet<&str> = theirs.iter().map(|person| person.iid.as_str()).collect();
        let alone: Vec<&str> = mine.iter().map(|person| person.iid.as_str()).filter(|iid| !theirs.contains(iid)).collect();
        let (first, more) = alone.split_at(alone.len().min(5));
        if !first.is_empty() {
            let more = if more.is_empty() { String::new() } else { format!(" and {} more", more.len()) };
            said.push(format!("only its {kind} files list '{}'{more}", first.join("', '")));
        }
    }
    Some(match place {
        _ if !said.is_empty() => said.join(" and "),
        Some(at) => format!(
            "its people are in different orders: person {} is '{}' in its {one} files and '{}' in its {other} files",
            at + 1,
            ones[at].iid,
            others[at].iid
        ),
        None => format!("its {one} files list {} people and its {other} files {}, some of them twice", ones.len(), others.len()),
    })
}

/// The chromosomes that the kinds before one hold, and which each kind gave or left to those.
#[derive(Default)]
struct Taken {
    held: BTreeSet<Chrom>,
    given: Vec<String>,
    left: Vec<String>,
}

impl Taken {
    /// Takes in what a pass over a kind has found, and adds to `highest` what is said of the chromosomes that
    /// it gave.
    fn add(&mut self, kind: &str, found: &[(Chrom, u32)], highest: &mut Vec<(Chrom, u32)>) {
        let (left, given): (Vec<_>, Vec<_>) = found.iter().cloned().partition(|(chrom, _)| self.held.contains(chrom));
        for (chroms, said) in [(&given, &mut self.given), (&left, &mut self.left)] {
            if !chroms.is_empty() {
                said.push(format!("{} from its {kind} files", listed(chroms.iter().map(|(chrom, _)| chrom))));
            }
        }
        self.held.extend(given.iter().map(|(chrom, _)| chrom.clone()));
        highest.extend(given);
    }

    fn told(&self) -> String {
        let left = if self.left.is_empty() { String::new() } else { format!(", and not {}", self.left.join(" or ")) };
        format!("reading chromosomes {}{left}", self.given.join(" and "))
    }
}

/// `chroms` in the order of the genome, as `1-21, X`, and how many have other names.
fn listed<'c>(chroms: impl Iterator<Item = &'c Chrom>) -> String {
    let chroms: BTreeSet<&Chrom> = chroms.collect();
    let numbers: Vec<u8> = chroms.iter().filter_map(|chrom| chrom.number()).collect();
    let mut said: Vec<String> = Vec::new();
    for run in numbers.chunk_by(|a, b| a + 1 == *b && *b <= 22) {
        match run {
            [first, _, .., last] => said.push(format!("{first}-{last}")),
            few => said.extend(few.iter().map(|&number| Chrom::Number(number).to_string())),
        }
    }
    if chroms.len() > numbers.len() {
        said.push(format!("{} of other names", chroms.len() - numbers.len()));
    }
    said.join(", ")
}

/// The chromosome that holds a locus on `chrom`: X for its pseudoautosomal part.
fn whole(chrom: Chrom) -> Chrom {
    if chrom == Chrom::Number(25) { Chrom::Number(23) } else { chrom }
}

/// Puts dosages that count in `from` into `to`: beside those of a VCF, the 16,384ths of a copy of a `.pgen`
/// become the nearest billionths.
fn convert(calls: &mut Calls<'_>, from: Unit, to: Unit) {
    if let (Calls::Dosed { digits }, Unit::Binary(binary), Unit::Decimal(places)) = (calls, from, to) {
        let one = 10i64.pow(places.into());
        for dosage in digits.to_mut().iter_mut().filter(|dosage| **dosage != i32::MIN) {
            *dosage = ((i64::from(*dosage) * one + (1i64 << (binary - 1))) >> binary) as i32;
        }
    }
}

impl CallSource for Cohort {
    fn samples(&self) -> &[Sample] {
        &self.samples
    }

    fn build(&self) -> Option<Build> {
        self.kinds.iter().find_map(|(_, source)| source.build())
    }

    fn unit(&self) -> Unit {
        // That of a VCF, where there is one with dosages, since it comes first.
        let mut units = self.kinds.iter().map(|(_, source)| source.unit());
        units.find(|unit| *unit != Unit::Decimal(0)).unwrap_or(Unit::Decimal(0))
    }

    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
        let (mut taken, mut loci) = (Taken::default(), Vec::new());
        self.highest.clear();
        for (kind, source) in &mut self.kinds {
            let mut of_kind = source.loci()?;
            of_kind.retain(|(chrom, _)| !taken.held.contains(&whole(chrom.clone())));
            loci.append(&mut of_kind);
            taken.add(kind, source.highest(), &mut self.highest);
        }
        self.say(&taken);
        Ok(loci)
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let unit = self.unit();
        let mut taken = Taken::default();
        self.highest.clear();
        self.failed_filters = None;
        for (at, (kind, source)) in self.kinds.iter_mut().enumerate() {
            let rest: Option<Positions> = match wanted {
                _ if at == 0 => None,
                Some(wanted) => Some(wanted.without(&taken.held)),
                // Asked for every row, a kind would also read the calls that are not taken from it. A row
                // without a second allele has no locus, and nothing to count.
                None => {
                    let loci = source.loci()?.into_iter().map(|(chrom, positions)| (whole(chrom), positions));
                    let free = loci.filter(|(chrom, _)| !taken.held.contains(chrom));
                    Some(free.flat_map(|(chrom, positions)| positions.into_iter().map(move |pos| (chrom.clone(), pos))).collect())
                }
            };
            let of_kind = source.unit();
            source.for_each_batch(rest.as_ref().or(wanted), budget, &mut |mut batch| {
                convert(&mut batch.calls, of_kind, unit);
                visit(batch)
            })?;
            if let Some(filters) = source.failed_filters() {
                self.failed_filters.get_or_insert_default().merge(filters);
            }
            taken.add(kind, source.highest(), &mut self.highest);
        }
        self.say(&taken);
        Ok(())
    }

    fn in_blocks(&self) -> Option<&Positions> {
        self.kinds.iter().find_map(|(_, source)| source.in_blocks())
    }

    fn highest(&self) -> &[(Chrom, u32)] {
        &self.highest
    }

    fn failed_filters(&self) -> Option<&FailedFilters> {
        self.failed_filters.as_ref()
    }

    fn progress(&self) -> Option<Arc<Progress>> {
        self.kinds.iter().find_map(|(_, source)| source.progress())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn people(names: &[&str]) -> Vec<Sample> {
        names.iter().map(|name| Sample { fid: "0".to_string(), iid: name.to_string(), sex: 0 }).collect()
    }

    #[test]
    fn people_who_differ_are_named() {
        let of = |ones: &[&str], others: &[&str]| difference((".bed", &people(ones)[..]), (".pgen", &people(others)[..]));
        assert_eq!(of(&["a", "b"], &["a", "b"]), None);
        assert_eq!(of(&["a", "b"], &["a", "c"]).as_deref(), Some("only its .bed files list 'b' and only its .pgen files list 'c'"));
        assert_eq!(of(&["a"], &["a", "b", "c"]).as_deref(), Some("only its .pgen files list 'b', 'c'"));
        let many = of(&["a", "b", "c", "d", "e", "f", "g", "h"], &["a"]).expect("people of one kind alone");
        assert_eq!(many, "only its .bed files list 'b', 'c', 'd', 'e', 'f' and 2 more");
        let order = of(&["a", "b", "c"], &["a", "c", "b"]).expect("another order");
        assert!(order.ends_with("person 2 is 'b' in its .bed files and 'c' in its .pgen files"), "{order}");
        assert!(of(&["a", "a"], &["a"]).expect("a person twice").contains("2 people"));
    }

    #[test]
    fn a_chromosome_is_taken_from_the_first_kind_that_holds_it() {
        let held = |labels: &[&str], last: u32| -> Vec<(Chrom, u32)> { labels.iter().map(|label| (Chrom::parse(label), last)).collect() };
        let (mut taken, mut highest) = (Taken::default(), Vec::new());
        taken.add(".bed", &held(&["2", "1", "3", "X", "GL1"], 7), &mut highest);
        taken.add(".pgen", &held(&["1", "2", "22", "Y"], 9), &mut highest);
        assert_eq!(highest, [held(&["2", "1", "3", "X", "GL1"], 7), held(&["22", "Y"], 9)].concat());
        assert_eq!(
            taken.told(),
            "reading chromosomes 1-3, X, 1 of other names from its .bed files and 22, Y from its .pgen files, and not 1, 2 from its .pgen files"
        );
    }

    #[test]
    fn dosages_beside_those_of_a_vcf_are_the_nearest_billionths() {
        let mut calls = Calls::Dosed { digits: vec![0, 1, 8_192, 16_384, 32_768, i32::MIN].into() };
        convert(&mut calls, Unit::Binary(14), Unit::Binary(14));
        convert(&mut calls, Unit::Binary(14), Unit::Decimal(9));
        let Calls::Dosed { digits } = calls else { panic!("dosages") };
        // A 16,384th is 61,035.15625 billionths.
        assert_eq!(digits[..], [0, 61_035, 500_000_000, 1_000_000_000, 2_000_000_000, i32::MIN]);
    }
}
