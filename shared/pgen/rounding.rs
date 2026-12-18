//! What a reader of hard calls makes of a stored dosage where the record's own hard call is missing: the
//! whole count of copies within a tenth of it, as of a VCF's DS, and else the call stays missing.

/// A dosage of one copy, as a `.pgen` stores it.
const COPY: u16 = 1 << 14;
/// A dosage that is missing.
pub(super) const NONE: u16 = u16::MAX;
/// How far a dosage may lie from a whole count and still be read as it: a tenth of a copy.
const TOLERANCE: u16 = COPY / 10;

/// The whole count of copies that `dosage` is read as, or `None` when none is near enough.
pub(super) fn whole_copies(dosage: u16) -> Option<u64> {
    let copies = (u32::from(dosage) + u32::from(COPY / 2)) / u32::from(COPY);
    let distance = u32::from(dosage).abs_diff(copies * u32::from(COPY));
    (copies <= 2 && distance <= u32::from(TOLERANCE)).then_some(u64::from(copies))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1,638 of a copy's 16,384 parts are a little less than a tenth of it, and 1,639 a little more.
    #[test]
    fn a_dosage_is_a_whole_count_within_a_tenth_of_a_copy() {
        for (dosage, copies) in [
            (0, Some(0)),
            (1_638, Some(0)),
            (1_639, None),
            (COPY - 1_639, None),
            (COPY - 1_638, Some(1)),
            (COPY + 1_638, Some(1)),
            (COPY + 1_639, None),
            (COPY + COPY / 2, None),
            (2 * COPY - 1_638, Some(2)),
            (2 * COPY, Some(2)),
            (2 * COPY + 1_639, None),
            (3 * COPY, None),
            (NONE - 1, None),
            (NONE, None),
        ] {
            assert_eq!(whole_copies(dosage), copies, "{dosage}");
        }
    }
}
