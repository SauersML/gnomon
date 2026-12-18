//! Which ALT a call holds, at a variant with several.
//!
//! The first track counts the copies of any ALT. For calls that hold another ALT than the first, a second
//! track says which: first for those of the REF and an ALT, then for those of two ALTs.

use super::refused;
use super::tracks::{LOW_BITS, Rest, people_in, set};
use crate::pipeline_error::PipelineError;

/// Turns `categories`, the copies of any ALT, into those of a later ALT than the first at a record that
/// names nobody who carries it: none wherever there is a call.
pub(super) fn nobody_carries(categories: &mut [u64]) {
    for word in categories {
        let missing = *word & *word >> 1 & LOW_BITS;
        *word = missing | missing << 1;
    }
}

/// Reads the second track of a record of `alts` ALTs, and turns `categories`, the copies of any of them,
/// into those of number `alt`, from 1. Gives how many people carry two ALTs that differ.
pub(super) fn count_one(
    rest: &mut Rest<'_>,
    people: usize,
    categories: &mut [u64],
    alts: u16,
    alt: u16,
) -> Result<usize, PipelineError> {
    if alts < 2 {
        return Err(refused("it holds calls of several ALTs, but its .pvar line names one at most"));
    }
    let of_one_alt = people_in(categories, 1);
    let of_two_alts = people_in(categories, 2);
    if alt > 1 {
        nobody_carries(categories);
    }
    let forms = rest.byte()?;

    let others = named(rest, people, forms & 0x0f, &of_one_alt)?;
    let width = match alts {
        2 => 0,
        3 => 1,
        4..=5 => 2,
        6..=17 => 4,
        18..=257 => 8,
        _ => 16,
    };
    // The first ALT is not among those that can be named.
    let held = rest.numbers(width, others.len())?;
    for (&person, held) in others.iter().zip(held) {
        set(categories, person as usize, u64::from(held + 2 == u32::from(alt)));
    }

    let others = named(rest, people, forms >> 4, &of_two_alts)?;
    let pairs: Vec<[u32; 2]> = if alts == 2 {
        // One of them is the second ALT, and a bit says whether the other is.
        rest.numbers(1, others.len())?.into_iter().map(|both| [1 + both, 2]).collect()
    } else {
        let width = match alts {
            3..=4 => 2,
            5..=16 => 4,
            17..=256 => 8,
            _ => 16,
        };
        let held = rest.numbers(width, 2 * others.len())?;
        held.as_chunks::<2>().0.iter().map(|pair| pair.map(|held| held + 1)).collect()
    };
    for (&person, pair) in others.iter().zip(&pairs) {
        let copies = pair.iter().filter(|&&held| held == u32::from(alt)).count();
        set(categories, person as usize, copies as u64);
    }
    Ok(pairs.iter().filter(|[one, other]| one != other).count())
}

/// Those of `holders` that carry another ALT than the first, as one of three `form`s names them: by a bit
/// for each holder, by a list, or not at all when there are none.
fn named(rest: &mut Rest<'_>, people: usize, form: u8, holders: &[u32]) -> Result<Vec<u32>, PipelineError> {
    match form {
        0 => Ok(rest.set_bits(holders.len())?.into_iter().map(|holder| holders[holder as usize]).collect()),
        1 => {
            let listed = rest.listed(people)?;
            if listed.iter().any(|person| holders.binary_search(person).is_err()) {
                return Err(refused("its record names the ALT of a person whose call holds none, or another number of them"));
            }
            Ok(listed)
        }
        15 => Ok(Vec::new()),
        _ => Err(refused(format!("its record names ALTs in form {form}, which there is not"))),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{number, pack};
    use super::super::tracks::get;
    use super::*;

    /// Calls of 40 people at a record of `alts` ALTs, and the record's tracks with the ALTs named in
    /// `form`: 0 for bits, 1 for a list.
    fn record(alts: u16, form: u8) -> (Vec<Option<(u16, u16)>>, Vec<u8>, Vec<u8>) {
        let call = |person: u16| match person % 5 {
            0 => None,
            1 => Some((0, 0)),
            2 => Some((0, 1 + person / 5 % alts)),
            3 => Some((1 + person / 5 % alts, 1 + person / 5 % alts)),
            _ => {
                let (one, other) = (1 + person / 5 % alts, 1 + (person / 5 + 1) % alts);
                Some((one.min(other), one.max(other)))
            }
        };
        let calls: Vec<Option<(u16, u16)>> = (0..40).map(call).collect();
        let category = |call: &Option<(u16, u16)>| call.map_or(3, |(one, other)| u8::from(one > 0) + u8::from(other > 0));
        let categories = pack(&calls.iter().map(category).collect::<Vec<u8>>());

        fn bits(bits: impl Iterator<Item = bool>) -> Vec<u8> {
            let bits: Vec<bool> = bits.collect();
            let byte = |eight: &[bool]| eight.iter().enumerate().map(|(at, &bit)| u8::from(bit) << at).sum::<u8>();
            bits.chunks(8).map(byte).collect()
        }
        let numbers = |width: u32, numbers: Vec<u16>| bits(numbers.into_iter().flat_map(|number| (0..width).map(move |at| number >> at & 1 == 1)));
        let of = |wanted: u8| calls.iter().enumerate().filter(move |(_, call)| category(call) == wanted);
        // Calls of the first ALT alone are not named.
        let named = |call: &Option<(u16, u16)>| call.is_some_and(|(_, other)| other > 1);
        let who = |wanted: u8| {
            if form == 0 {
                return bits(of(wanted).map(|(_, call)| named(call)));
            }
            let people: Vec<usize> = of(wanted).filter(|(_, call)| named(call)).map(|(person, _)| person).collect();
            let steps = people.windows(2).flat_map(|pair| number((pair[1] - pair[0]) as u64));
            number(people.len() as u64).into_iter().chain([people[0] as u8]).chain(steps).collect()
        };
        let held = |wanted: u8| of(wanted).filter(|(_, call)| named(call)).filter_map(|(_, call)| *call);
        let mut track = vec![form | form << 4];
        track.extend(who(1));
        let width = [0, 0, 0, 1, 2, 2, 4][usize::from(alts)];
        track.extend(numbers(width, held(1).map(|(_, other)| other - 2).collect()));
        track.extend(who(2));
        track.extend(if alts == 2 {
            bits(held(2).map(|(one, _)| one == 2))
        } else {
            let width = [0, 0, 0, 2, 2, 4, 4][usize::from(alts)];
            numbers(width, held(2).flat_map(|(one, other)| [one - 1, other - 1]).collect())
        });
        (calls, categories, track)
    }

    #[test]
    fn each_alt_is_counted_by_itself() {
        for (alts, form) in (2..=6u16).flat_map(|alts| [(alts, 0u8), (alts, 1)]) {
            let (calls, stored, track) = record(alts, form);
            for alt in 1..=alts {
                let mut categories = Vec::new();
                Rest(&stored).categories(calls.len(), 0, &[], &mut categories).expect("the first track");
                let mut rest = Rest(&track);
                let differ = count_one(&mut rest, calls.len(), &mut categories, alts, alt).expect("the second track");
                assert!(rest.0.is_empty(), "{alts} ALTs, form {form}");
                assert_eq!(differ, calls.iter().flatten().filter(|(one, other)| *one > 0 && one != other).count());
                for (person, call) in calls.iter().enumerate() {
                    let copies = call.map_or(3, |(one, other)| u64::from(one == alt) + u64::from(other == alt));
                    assert_eq!(get(&categories, person), copies, "ALT {alt} of {alts}, form {form}, person {person}");
                }
            }
        }
    }

    #[test]
    fn a_track_that_does_not_fit_the_calls_is_refused() {
        for (track, alts, expected) in [
            (vec![0xffu8], 1u16, "names one at most"),
            (vec![0xf1, 1, 0], 2, "whose call holds none"),
            (vec![0xf2], 2, "form 2"),
            (vec![0xf0], 2, "ends too early"),
        ] {
            // The REF twice, the REF and an ALT, two ALTs.
            let error = count_one(&mut Rest(&track), 3, &mut [0b10_01_00], alts, 1).expect_err(expected);
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }
    }
}
