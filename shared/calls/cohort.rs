//! One cohort whose files are of several kinds, as a folder may hold them.
//!
//! Each chromosome comes from the first kind that holds a row of it, so some may be in `.bed` filesets and
//! others in `.pgen` ones. What a VCF holds is known once a pass has gone over it, and only then are the
//! filesets of the other kinds chosen. One that has no chromosome to give is not opened, whoever its people are.

use super::rows::{chromosomes, failed};
use super::{Build, CallSource, Calls, Chrom, Locus, Positions, Progress, Sample, SiteBatch, Unit, people};
use crate::filters::FailedFilters;
use crate::pipeline_error::PipelineError;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) type Opened = Result<Box<dyn CallSource>, PipelineError>;

/// The filesets of one kind in a folder.
pub(super) struct Filesets {
    /// The extensions of the files with the calls, with the variants and with the people.
    pub(super) members: [&'static str; 3],
    pub(super) prefixes: Vec<PathBuf>,
    /// Opens some of them as one cohort.
    pub(super) open: Box<dyn Fn(&[PathBuf]) -> Opened + Send>,
}

pub(super) struct Cohort {
    folder: PathBuf,
    /// The kind that is asked first for a chromosome, a VCF where there is one, with what its files are called.
    /// Its people are the cohort's.
    first: (&'static str, Box<dyn CallSource>),
    /// The other kinds, in the order in which they are asked.
    others: Vec<Filesets>,
    /// Those of the others that are read, once a pass has gone over the first kind.
    needed: Option<Vec<Needed>>,
    unit: Unit,
    /// As in [`CallSource::highest`] and [`CallSource::failed_filters`].
    highest: Vec<(Chrom, u32)>,
    failed_filters: Option<FailedFilters>,
}

/// The filesets of one kind that hold a chromosome which no kind before it does.
struct Needed {
    calls: Box<dyn CallSource>,
    /// Where each person of the cohort is among theirs.
    places: Vec<usize>,
}

impl Cohort {
    pub(super) fn new(folder: &Path, first: (&'static str, Box<dyn CallSource>), others: Vec<Filesets>) -> Self {
        let hard = Unit::Decimal(0);
        let unit = match first.1.unit() {
            Unit::Decimal(0) => {
                // A fileset that cannot be opened says so when it is needed.
                let each = others.iter().flat_map(|filesets| filesets.prefixes.chunks(1).filter_map(move |one| (filesets.open)(one).ok()));
                each.map(|calls| calls.unit()).find(|unit| *unit != hard).unwrap_or(hard)
            }
            unit => unit,
        };
        Self { folder: folder.to_path_buf(), first, others, needed: None, unit, highest: Vec::new(), failed_filters: None }
    }

    /// Whether the first kind, which has to be filesets, lists every chromosome that the others do. Says then
    /// which files are not used.
    pub(super) fn first_suffices(&mut self) -> Result<bool, PipelineError> {
        self.first.1.loci()?;
        let (needed, said) = self.choose()?;
        if needed.is_empty() {
            eprintln!("> {}: {said}.", self.folder.display());
        }
        Ok(needed.is_empty())
    }

    /// Takes in what a pass over the first kind has found. The first such pass settles which filesets are read,
    /// and says so.
    fn begin(&mut self) -> Result<(), PipelineError> {
        if self.needed.is_none() {
            let (needed, said) = self.choose()?;
            eprintln!("> {}: {said}.", self.folder.display());
            self.needed = Some(needed);
        }
        self.highest = self.first.1.highest().to_vec();
        self.failed_filters = self.first.1.failed_filters().cloned();
        Ok(())
    }

    /// The filesets that hold a chromosome which no kind before theirs does, and what is read from where.
    fn choose(&self) -> Result<(Vec<Needed>, String), PipelineError> {
        let (first, calls) = (self.first.0, &self.first.1);
        let cohort = calls.samples();
        let mut held: BTreeSet<Chrom> = calls.highest().iter().map(|(chrom, _)| chrom.clone()).collect();
        let from = |kind: &str, chroms: &BTreeSet<Chrom>| (!chroms.is_empty()).then(|| format!("{} from its {kind} files", listed(chroms)));
        let mut given = Vec::from_iter(from(first, &held));
        let (mut needed, mut left, mut unused) = (Vec::new(), Vec::new(), Vec::new());
        for filesets in &self.others {
            let kind = format!(".{}", filesets.members[0]);
            let (mut new, mut old, mut prefixes) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
            // The names of the files that are not used, by what is said of their people.
            let mut idle: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for prefix in &filesets.prefixes {
                let [file, variants, list] = filesets.members.map(|member| PathBuf::from(format!("{}.{member}", prefix.display())));
                let (known, more): (BTreeSet<Chrom>, BTreeSet<Chrom>) = chromosomes(&variants)?.partition(|chrom| held.contains(chrom));
                if more.is_empty() {
                    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
                    idle.entry(strangers(cohort, people::read(&list))).or_default().push(name);
                } else {
                    new.extend(more);
                    old.extend(known);
                    prefixes.push(prefix.clone());
                }
            }
            unused.extend(idle.into_iter().map(|(who, names)| match &names[..] {
                [name] => format!("{name}{}", if who.is_empty() { who } else { format!(", which has {who}") }),
                _ => format!("{} and {} more{}", names[0], names.len() - 1, if who.is_empty() { who } else { format!(", which have {who}") }),
            }));
            if prefixes.is_empty() {
                continue;
            }
            given.extend(from(&kind, &new));
            left.extend(from(&kind, &old));
            let calls = (filesets.open)(&prefixes)?;
            let refused = |problem: String| {
                failed(&self.folder, format!("a folder is read as one cohort, but {problem}. Name the files of one kind instead of the folder"))
            };
            let places = places(cohort, calls.samples()).ok_or_else(|| refused(difference((first, cohort), (&kind[..], calls.samples()))))?;
            let mut pairs = cohort.iter().zip(places.iter().map(|&place| calls.samples()[place].sex));
            if let Some((person, _)) = pairs.find(|(person, sex)| person.sex != 0 && *sex != 0 && person.sex != *sex) {
                return Err(refused(format!("its {kind} files give '{}' another sex than its {first} files", person.iid)));
            }
            held.extend(new);
            needed.push(Needed { calls, places });
        }
        let mut said = format!("reading chromosomes {}", given.join(" and "));
        for (before, those) in [(", and not ", left.join(" or ")), (". Not used: ", unused.join("; "))] {
            if !those.is_empty() {
                said = said + before + &those;
            }
        }
        Ok((needed, said))
    }
}

fn iids(people: &[Sample]) -> impl Iterator<Item = &str> {
    people.iter().map(|person| person.iid.as_str())
}

/// Where each of `people` is among the `others`, by their IIDs, or `None` where those are not the same people.
fn places(people: &[Sample], others: &[Sample]) -> Option<Vec<usize>> {
    if iids(people).eq(iids(others)) {
        return Some((0..people.len()).collect());
    }
    // An IID that two people have tells neither.
    let distinct = iids(people).collect::<HashSet<_>>().len();
    if (distinct, others.len()) != (people.len(), people.len()) {
        return None;
    }
    let at: HashMap<&str, usize> = iids(others).zip(0..).collect();
    iids(people).map(|iid| at.get(iid).copied()).collect()
}

/// What tells the people `listed` beside a file from the `cohort`, or nothing where they are the same.
fn strangers(cohort: &[Sample], listed: Result<Vec<Sample>, PipelineError>) -> String {
    let Ok(listed) = listed else {
        return "no people that can be read".to_string();
    };
    if places(cohort, &listed).is_some() {
        return String::new();
    }
    let known: HashSet<&str> = iids(cohort).collect();
    match iids(&listed).filter(|iid| !known.contains(iid)).count() {
        0 => format!("only {} of the people", listed.len()),
        1 => "1 other person".to_string(),
        others => format!("{others} other people"),
    }
}

/// How the people of two kinds of files, who are not the same, differ, with their names.
fn difference((one, ones): (&str, &[Sample]), (other, others): (&str, &[Sample])) -> String {
    let mut said = Vec::new();
    for (kind, mine, theirs) in [(one, ones, others), (other, others, ones)] {
        let theirs: HashSet<&str> = iids(theirs).collect();
        let alone: Vec<&str> = iids(mine).filter(|iid| !theirs.contains(iid)).collect();
        let (first, more) = alone.split_at(alone.len().min(5));
        if !first.is_empty() {
            let more = if more.is_empty() { String::new() } else { format!(" and {} more", more.len()) };
            said.push(format!("only its {kind} files list '{}'{more}", first.join("', '")));
        }
    }
    if said.is_empty() {
        return format!("its {one} files list {} people and its {other} files {}, some of them twice", ones.len(), others.len());
    }
    said.join(" and ")
}

/// `chroms` in the order of the genome, as `1-21, X`, and how many have other names.
fn listed(chroms: &BTreeSet<Chrom>) -> String {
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

/// Puts the calls of each row into the order of the people whose `places` in it these are.
fn reorder(calls: &mut Calls<'_>, places: &[usize]) {
    if places.is_sorted() {
        return;
    }
    match calls {
        Calls::Hard { bytes, stride } => {
            let mut ordered = vec![0u8; bytes.len()];
            for (from, to) in bytes.chunks_exact(*stride).zip(ordered.chunks_exact_mut(*stride)) {
                for (person, &place) in places.iter().enumerate() {
                    to[person / 4] |= (from[place / 4] >> (2 * (place % 4)) & 3) << (2 * (person % 4));
                }
            }
            *bytes = Cow::Owned(ordered);
        }
        Calls::Dosed { digits } => {
            let rows = digits.chunks_exact(places.len());
            let ordered: Vec<i32> = rows.flat_map(|row| places.iter().map(move |&place| row[place])).collect();
            *digits = Cow::Owned(ordered);
        }
    }
}

/// Whether `chrom` is among those that have been `held`.
fn holds(held: &[(Chrom, u32)], chrom: &Chrom) -> bool {
    held.iter().any(|(one, _)| one == chrom)
}

/// Adds to those `held` the chromosomes `found` that are not among them.
fn add(held: &mut Vec<(Chrom, u32)>, found: &[(Chrom, u32)]) {
    let new: Vec<(Chrom, u32)> = found.iter().filter(|(chrom, _)| !holds(held, chrom)).cloned().collect();
    held.extend(new);
}

impl CallSource for Cohort {
    fn samples(&self) -> &[Sample] {
        self.first.1.samples()
    }

    fn build(&self) -> Option<Build> {
        // No fileset tells one.
        self.first.1.build()
    }

    fn unit(&self) -> Unit {
        self.unit
    }

    fn loci(&mut self) -> Result<Vec<Locus>, PipelineError> {
        let mut loci = self.first.1.loci()?;
        self.begin()?;
        for Needed { calls, .. } in self.needed.iter_mut().flatten() {
            let of_kind = calls.loci()?;
            loci.extend(of_kind.into_iter().filter(|(chrom, _)| !holds(&self.highest, &whole(chrom.clone()))));
            add(&mut self.highest, calls.highest());
        }
        Ok(loci)
    }

    fn for_each_batch(
        &mut self,
        wanted: Option<&Positions>,
        budget: usize,
        visit: &mut dyn FnMut(SiteBatch<'_>) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        self.first.1.for_each_batch(wanted, budget, visit)?;
        self.begin()?;
        let unit = self.unit;
        for Needed { calls, places } in self.needed.iter_mut().flatten() {
            let rest: Positions = match wanted {
                Some(wanted) => wanted.without(&self.highest),
                // Asked for every row, a kind would also read the calls that are not taken from it. A row
                // without a second allele has no locus, and nothing to count.
                None => {
                    let loci = calls.loci()?.into_iter().map(|(chrom, positions)| (whole(chrom), positions));
                    let free = loci.filter(|(chrom, _)| !holds(&self.highest, chrom));
                    free.flat_map(|(chrom, positions)| positions.into_iter().map(move |pos| (chrom.clone(), pos))).collect()
                }
            };
            let own = calls.unit();
            calls.for_each_batch(Some(&rest), budget, &mut |mut batch| {
                convert(&mut batch.calls, own, unit);
                reorder(&mut batch.calls, places);
                visit(batch)
            })?;
            if let Some(filters) = calls.failed_filters() {
                self.failed_filters.get_or_insert_default().merge(filters);
            }
            add(&mut self.highest, calls.highest());
        }
        Ok(())
    }

    fn in_blocks(&self) -> Option<&Positions> {
        self.first.1.in_blocks()
    }

    fn highest(&self) -> &[(Chrom, u32)] {
        &self.highest
    }

    fn failed_filters(&self) -> Option<&FailedFilters> {
        self.failed_filters.as_ref()
    }

    fn progress(&self) -> Option<Arc<Progress>> {
        self.first.1.progress()
    }
}

#[cfg(test)]
mod tests {
    use super::super::BedCalls;
    use super::*;

    fn people(names: &[&str]) -> Vec<Sample> {
        names.iter().map(|name| Sample { fid: "0".to_string(), iid: name.to_string(), sex: 0 }).collect()
    }

    #[test]
    fn people_who_differ_are_named() {
        let of = |ones: &[&str], others: &[&str]| difference((".bed", &people(ones)[..]), (".pgen", &people(others)[..]));
        assert_eq!(of(&["a", "b"], &["a", "c"]), "only its .bed files list 'b' and only its .pgen files list 'c'");
        assert_eq!(of(&["a"], &["a", "b", "c"]), "only its .pgen files list 'b', 'c'");
        let many = of(&["a", "b", "c", "d", "e", "f", "g", "h"], &["a"]);
        assert_eq!(many, "only its .bed files list 'b', 'c', 'd', 'e', 'f' and 2 more");
        assert!(of(&["a", "a"], &["a"]).contains("2 people"));
    }

    #[test]
    fn people_are_found_by_their_names() {
        let of = |ones: &[&str], others: &[&str]| places(&people(ones), &people(others));
        assert_eq!(of(&["a", "b", "c"], &["c", "a", "b"]), Some(vec![1, 2, 0]));
        assert_eq!(of(&["a", "a"], &["a", "a"]), Some(vec![0, 1]));
        for others in [&["a", "b"][..], &["a", "b", "d"], &["a", "b", "b"], &["a", "b", "c", "d"]] {
            assert_eq!(of(&["a", "b", "c"], others), None);
            assert_eq!(of(others, &["a", "b", "c"]), None);
        }
        let mut calls = Calls::Dosed { digits: vec![1, 2, 3, 4, 5, 6].into() };
        reorder(&mut calls, &[1, 2, 0]);
        let Calls::Dosed { digits } = calls else { panic!("dosages") };
        assert_eq!(digits[..], [2, 3, 1, 5, 6, 4]);
    }

    /// Writes a fileset with one row on each of `chroms`, in which everyone's call is that of their name.
    fn fileset(folder: &Path, name: &str, chroms: &[&str], people: &[&str]) -> PathBuf {
        let write = |end: &str, bytes: &[u8]| std::fs::write(folder.join(format!("{name}.{end}")), bytes).expect("write");
        write("bim", chroms.iter().map(|chrom| format!("{chrom} v 0 7 A G\n")).collect::<String>().as_bytes());
        write("fam", people.iter().map(|person| format!("0 {person} 0 0 0 0\n")).collect::<String>().as_bytes());
        let row = people.chunks(4).map(|four| four.iter().rev().fold(0u8, |byte, person| byte << 2 | person.as_bytes()[0] & 3));
        write("bed", &[vec![0x6c, 0x1b, 0x01], row.collect::<Vec<u8>>().repeat(chroms.len())].concat());
        folder.join(name)
    }

    #[test]
    fn a_fileset_is_read_for_the_chromosomes_that_no_other_kind_holds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cohort = ["a", "b", "c", "d", "e"];
        let first = fileset(dir.path(), "first", &["2", "1", "3", "X"], &cohort);
        let same = fileset(dir.path(), "same", &["1", "22", "GL1"], &["e", "c", "a", "b", "d"]);
        let known = fileset(dir.path(), "known", &["2"], &cohort);
        let other = fileset(dir.path(), "other", &["1", "X"], &["a", "f", "g"]);
        let few = fileset(dir.path(), "few", &["3"], &["a", "b"]);
        let strange = fileset(dir.path(), "strange", &["Y"], &["a", "b", "c", "d", "f"]);
        std::fs::write(other.with_extension("bed"), "").expect("no calls");
        let open = |prefixes: &[PathBuf]| -> Opened { Ok(Box::new(BedCalls::open(prefixes)?)) };
        let of = |prefixes: Vec<PathBuf>| {
            let others = Filesets { members: ["bed", "bim", "fam"], prefixes, open: Box::new(open) };
            Cohort::new(dir.path(), ("VCF or BCF", open(std::slice::from_ref(&first)).expect("filesets")), vec![others])
        };

        let mut folder = of(vec![same, known, other, few]);
        let mut rows = Vec::new();
        for wanted in [None, Some(["1", "22", "Y"].map(|chrom| (Chrom::parse(chrom), 7)).into_iter().collect::<Positions>())] {
            folder
                .for_each_batch(wanted.as_ref(), 1 << 20, &mut |batch| {
                    let Calls::Hard { bytes, stride: 2 } = &batch.calls else { panic!("hard calls of five people") };
                    // Everyone's call is that of their name: 1, 2, 3, 0 and 1.
                    assert_eq!(bytes[..], [0b00_11_10_01, 0b01], "{}", batch.chrom);
                    rows.push(batch.chrom.to_string());
                    Ok(())
                })
                .expect("a pass");
        }
        assert_eq!(rows, ["1", "2", "3", "X", "22", "GL1", "1", "22"]);
        let chroms = |found: Vec<Chrom>| found.iter().map(Chrom::to_string).collect::<Vec<_>>().join(" ");
        assert_eq!(chroms(folder.loci().expect("loci").into_iter().map(|(chrom, _)| chrom).collect()), "2 1 3 X 22 GL1");
        assert_eq!(folder.highest().len(), 6);
        assert_eq!(
            folder.choose().expect("a choice").1,
            "reading chromosomes 1-3, X from its VCF or BCF files and 22, 1 of other names from its .bed files, \
             and not 1 from its .bed files. Not used: known.bed; other.bed, which has 2 other people; \
             few.bed, which has only 2 of the people"
        );
        let refusal = of(vec![strange]).loci().expect_err("other people").to_string();
        assert!(refusal.contains("only its VCF or BCF files list 'e' and only its .bed files list 'f'"), "{refusal}");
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
