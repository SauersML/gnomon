//! Which human genome build the positions of a file are on.

use crate::calls::Chrom;

/// The human genome build that positions are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenomeBuild {
    Grch37,
    Grch38,
}

impl GenomeBuild {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "37" | "grch37" | "hg19" => Ok(Self::Grch37),
            "38" | "grch38" | "hg38" => Ok(Self::Grch38),
            _ => Err(format!("unsupported genome build '{value}'; expected 37 or 38")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Grch37 => "GRCh37",
            Self::Grch38 => "GRCh38",
        }
    }
}

impl std::fmt::Display for GenomeBuild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The lengths of chromosomes 1 to 22, X and Y in GRCh37 and in GRCh38.
const LENGTHS: [(u32, u32); 24] = [
    (249_250_621, 248_956_422),
    (243_199_373, 242_193_529),
    (198_022_430, 198_295_559),
    (191_154_276, 190_214_555),
    (180_915_260, 181_538_259),
    (171_115_067, 170_805_979),
    (159_138_663, 159_345_973),
    (146_364_022, 145_138_636),
    (141_213_431, 138_394_717),
    (135_534_747, 133_797_422),
    (135_006_516, 135_086_622),
    (133_851_895, 133_275_309),
    (115_169_878, 114_364_328),
    (107_349_540, 107_043_718),
    (102_531_392, 101_991_189),
    (90_354_753, 90_338_345),
    (81_195_210, 83_257_441),
    (78_077_248, 80_373_285),
    (59_128_983, 58_617_616),
    (63_025_520, 64_444_167),
    (48_129_895, 46_709_983),
    (51_304_566, 50_818_468),
    (155_270_560, 156_040_895),
    (59_373_566, 57_227_415),
];

fn length(build: GenomeBuild, (grch37, grch38): (u32, u32)) -> u32 {
    match build {
        GenomeBuild::Grch37 => grch37,
        GenomeBuild::Grch38 => grch38,
    }
}

/// The build that has the lengths a file declares for its chromosomes, 23 for X and 24 for Y. `None`
/// when neither has one of them, or each has some.
pub(crate) fn build_with_lengths(declared: impl Iterator<Item = (u8, u32)>) -> Option<GenomeBuild> {
    let (mut grch37, mut grch38) = (false, false);
    for (chromosome, length) in declared {
        if let Some(&(of_37, of_38)) = usize::from(chromosome).checked_sub(1).and_then(|at| LENGTHS.get(at)) {
            grch37 |= length == of_37;
            grch38 |= length == of_38;
        }
    }
    match (grch37, grch38) {
        (true, false) => Some(GenomeBuild::Grch37),
        (false, true) => Some(GenomeBuild::Grch38),
        _ => None,
    }
}

/// The last position of a file on each of the chromosomes 1 to 22, X and Y.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reach([u64; 24]);

impl Reach {
    /// Takes in a position on a chromosome by its number: 23 for X, as is 25, and 24 for Y.
    pub(crate) fn add(&mut self, chromosome: u8, position: u64) {
        let chromosome = if chromosome == 25 { 23 } else { chromosome };
        if let Some(last) = usize::from(chromosome).checked_sub(1).and_then(|at| self.0.get_mut(at)) {
            *last = (*last).max(position);
        }
    }

    /// Says which position there is not in `build`, if there is one.
    fn past_end(&self, build: GenomeBuild) -> Option<String> {
        let mut chromosomes = (1..).zip(self.0.iter().zip(LENGTHS));
        let (chromosome, (last, _)) = chromosomes.find(|(_, (last, lengths))| **last > u64::from(length(build, *lengths)))?;
        Some(format!("{}:{last} is past the end of that chromosome in {build}", Chrom::Number(chromosome)))
    }

    /// What helps where [`find_build`] gives none for these positions, in a use that takes genotypes on
    /// `target`. Stating a build helps only if it has every position.
    pub(crate) fn way_out(&self, target: &str) -> String {
        let fits = [GenomeBuild::Grch37, GenomeBuild::Grch38].into_iter().find(|build| self.past_end(*build).is_none());
        let state = fits.map(|build| format!("If they are on {build}, pass --build {build}. ")).unwrap_or_default();
        format!("{state}If a position named here is wrong, correct it or take that variant out. Otherwise convert the genotypes to {target} first")
    }
}

/// What is known of the build that the positions of a file are on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Known<'a> {
    /// It is this one, and by what.
    Named(GenomeBuild, &'a str),
    /// Of GRCh37 and GRCh38 only this one has every position, and why. An older build may have them too.
    Only(GenomeBuild, String),
    /// Both have every position.
    Either,
    /// Neither does.
    Neither(String),
    /// The build that is stated, or that the header tells, lacks a position.
    AtOdds(String),
}

impl Known<'_> {
    /// The build, if it is known, and what tells it.
    pub(crate) fn build(&self) -> Option<(GenomeBuild, &str)> {
        match self {
            Self::Named(build, source) => Some((*build, *source)),
            Self::Only(build, why) => Some((*build, why.as_str())),
            Self::Either | Self::Neither(_) | Self::AtOdds(_) => None,
        }
    }
}

/// The build of a file, the same way for every use and format: the one stated for it, with who states
/// it, or else the one that has the contig lengths of its `header`. Either has to have all its
/// positions, and without them the positions alone tell it, if they do.
pub(crate) fn find_build<'a>(
    stated: Option<(GenomeBuild, &'a str)>,
    header: Option<GenomeBuild>,
    reach: &Reach,
) -> Known<'a> {
    if let Some((build, source)) = stated.or(header.map(|build| (build, "by the contig lengths of the header"))) {
        return match reach.past_end(build) {
            None => Known::Named(build, source),
            Some(why) => Known::AtOdds(format!("the genotypes are said to be on {build} ({source}), but {why}")),
        };
    }
    match (reach.past_end(GenomeBuild::Grch37), reach.past_end(GenomeBuild::Grch38)) {
        (None, None) => Known::Either,
        (None, Some(why)) => Known::Only(GenomeBuild::Grch37, why),
        (Some(why), None) => Known::Only(GenomeBuild::Grch38, why),
        (Some(one), Some(other)) => Known::Neither(format!("{one}, and {other}")),
    }
}

/// The SNPs of one file at positions where another has a SNP too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedSnps {
    /// Those with the same two alleles in both.
    pub(crate) same: u64,
    /// Those with other alleles, on either strand.
    pub(crate) other: u64,
}

impl SharedSnps {
    pub(crate) fn add(&mut self, same: bool) {
        if same { self.same += 1 } else { self.other += 1 }
    }

    pub(crate) fn merge(&mut self, more: &Self) {
        self.same += more.same;
        self.other += more.other;
    }

    /// Whether the files are on one genome build, or `None` where so few SNPs leave it open. On one
    /// build nearly all have the same alleles. On two, positions meet by chance, and so do alleles: at
    /// most half are the same. So each SNP with the same alleles doubles the odds of one build, and
    /// each other one, at up to one in sixteen on one build, divides them by eight. A million to one
    /// decides, either way.
    pub(crate) fn one_build(&self) -> Option<bool> {
        let doublings = self.same as i64 - 3 * self.other as i64;
        (doublings.abs() >= 20).then_some(doublings > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GenomeBuild::{Grch37, Grch38};

    #[test]
    fn declared_lengths_name_the_build() {
        let build = |lengths: &[(u8, u32)]| build_with_lengths(lengths.iter().copied());
        assert_eq!(build(&[(1, 249_250_621), (26, 16_569)]), Some(Grch37));
        assert_eq!(build(&[(1, 1_000), (24, 57_227_415)]), Some(Grch38));
        assert_eq!(build(&[(1, 248_387_328), (0, 5)]), None);
        assert_eq!(build(&[(1, 249_250_621), (2, 242_193_529)]), None);
    }

    /// The last position of a chromosome is in the build, and the next one is not.
    #[test]
    fn a_position_past_the_end_of_a_chromosome_rules_its_build_out() {
        for (at, &(grch37, grch38)) in LENGTHS.iter().enumerate() {
            let known = |position: u32| {
                let mut reach = Reach::default();
                reach.add(at as u8 + 1, position.into());
                find_build(None, None, &reach)
            };
            let (shorter, longer) = (grch37.min(grch38), grch37.max(grch38));
            let only = if longer == grch37 { Grch37 } else { Grch38 };
            assert_eq!(known(shorter), Known::Either);
            for position in [shorter + 1, longer] {
                assert!(matches!(known(position), Known::Only(build, _) if build == only), "{at} {position}");
            }
            assert!(matches!(known(longer + 1), Known::Neither(_)), "{at}");
        }
    }

    #[test]
    fn what_is_stated_stands_over_the_header_and_both_must_fit_the_positions() {
        let reach = |places: &[(u8, u64)]| {
            let mut reach = Reach::default();
            places.iter().for_each(|&(chromosome, position)| reach.add(chromosome, position));
            reach
        };
        let nowhere = Reach::default();
        assert_eq!(find_build(None, None, &nowhere), Known::Either);
        assert!(matches!(find_build(None, Some(Grch37), &nowhere), Known::Named(Grch37, why) if why.contains("header")));
        // Only GRCh38 has this place on X, which PLINK numbers 23 and, in part, 25.
        for x in [23, 25] {
            let on_38 = reach(&[(x, 155_500_000)]);
            assert!(matches!(find_build(None, None, &on_38), Known::Only(Grch38, why) if why.contains("X:155500000")));
            assert!(matches!(find_build(None, Some(Grch37), &on_38), Known::AtOdds(why) if why.contains("header")));
            assert!(matches!(find_build(Some((Grch37, "--build")), None, &on_38), Known::AtOdds(why) if why.contains("--build")));
            assert_eq!(find_build(Some((Grch38, "--build")), Some(Grch37), &on_38), Known::Named(Grch38, "--build"));
        }
        // Only GRCh37 has this one on Y, so no build has both.
        let mut both = reach(&[(24, 58_000_000)]);
        assert!(matches!(find_build(None, None, &both), Known::Only(Grch37, _)));
        both.merge(&reach(&[(23, 155_500_000)]));
        assert!(matches!(find_build(None, None, &both), Known::Neither(why) if why.contains("X:") && why.contains("Y:")));
        // Other sequences have no length here.
        assert_eq!(find_build(None, None, &reach(&[(0, 900_000_000), (26, 900_000_000)])), Known::Either);
    }

    #[test]
    fn shared_snps_tell_one_build_from_two_once_there_are_enough() {
        for (same, other, one_build) in [
            (0, 0, None),
            (19, 0, None),
            (20, 0, Some(true)),
            (0, 6, None),
            (0, 7, Some(false)),
            (22, 1, None),
            (23, 1, Some(true)),
            (1_000, 5, Some(true)),
            (250, 750, Some(false)),
        ] {
            assert_eq!(SharedSnps { same, other }.one_build(), one_build, "{same} {other}");
        }
    }
}
