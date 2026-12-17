//! What tells the human genome build of a file: the lengths of its chromosomes, and the SNPs it shares
//! with a file whose build is known.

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

/// The length of a chromosome, 1 to 22, 23 for X or 24 for Y, in build 37 or 38.
fn chromosome_length(build: u8, chromosome: u8) -> Option<u32> {
    let &(grch37, grch38) = LENGTHS.get(usize::from(chromosome).checked_sub(1)?)?;
    match build {
        37 => Some(grch37),
        38 => Some(grch38),
        _ => None,
    }
}

/// Whether the chromosome of `key` ends before its position in a build, 37 or 38.
pub(crate) fn is_past_end(build: u8, key: (u8, u32)) -> bool {
    chromosome_length(build, key.0).is_some_and(|length| key.1 > length)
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

/// The build, 37 or 38, that has the chromosome lengths a file declares. `None` when neither has
/// one of them, or each has some.
pub(crate) fn build_with_lengths(declared: impl Iterator<Item = (u8, u32)>) -> Option<u8> {
    let (mut grch37, mut grch38) = (false, false);
    for (chromosome, length) in declared {
        grch37 |= chromosome_length(37, chromosome) == Some(length);
        grch38 |= chromosome_length(38, chromosome) == Some(length);
    }
    match (grch37, grch38) {
        (true, false) => Some(37),
        (false, true) => Some(38),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_lengths_name_the_build() {
        let build = |lengths: &[(u8, u32)]| build_with_lengths(lengths.iter().copied());
        assert_eq!(build(&[(1, 249_250_621), (26, 16_569)]), Some(37));
        assert_eq!(build(&[(1, 1_000), (24, 57_227_415)]), Some(38));
        assert_eq!(build(&[(1, 248_387_328), (0, 5)]), None);
        assert_eq!(build(&[(1, 249_250_621), (2, 242_193_529)]), None);
    }

    #[test]
    fn a_position_is_past_the_end_of_its_chromosome_in_one_build() {
        for (build, last) in [(37, 249_250_621), (38, 248_956_422)] {
            assert!(!is_past_end(build, (1, last)) && is_past_end(build, (1, last + 1)));
        }
        assert!(!is_past_end(38, (26, u32::MAX)) && !is_past_end(36, (1, u32::MAX)));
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
