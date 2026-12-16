//! The chromosome lengths of the human genome builds, which tell a file's build.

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
pub(crate) fn chromosome_length(build: u8, chromosome: u8) -> Option<u32> {
    let &(grch37, grch38) = LENGTHS.get(usize::from(chromosome).checked_sub(1)?)?;
    match build {
        37 => Some(grch37),
        38 => Some(grch38),
        _ => None,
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
    use super::build_with_lengths;

    #[test]
    fn declared_lengths_name_the_build() {
        let build = |lengths: &[(u8, u32)]| build_with_lengths(lengths.iter().copied());
        assert_eq!(build(&[(1, 249_250_621), (26, 16_569)]), Some(37));
        assert_eq!(build(&[(1, 1_000), (24, 57_227_415)]), Some(38));
        assert_eq!(build(&[(1, 248_387_328), (0, 5)]), None);
        assert_eq!(build(&[(1, 249_250_621), (2, 242_193_529)]), None);
    }
}
