//! The tracks of a `.pgen` record, one after the other.
//!
//! The first holds a category for each person: 0, 1 or 2 copies of any ALT, or 3 where the call is
//! missing. Categories are kept two bits each, those of person `i` at bit `2 * (i % 32)` of word
//! `i / 32`, and past the last person they are 0.

use super::refused;
use crate::pipeline_error::PipelineError;

pub(super) const MISSING: u64 = 3;
/// The low bit of each category in a word.
pub(super) const LOW_BITS: u64 = 0x5555_5555_5555_5555;

/// Whether the categories of a record of `kind` are written as what differs from another record's.
pub(super) fn is_linked(kind: u8) -> bool {
    matches!(kind & 7, 2 | 3)
}

/// What has not been read yet of a record.
pub(super) struct Rest<'r>(pub(super) &'r [u8]);

impl<'r> Rest<'r> {
    pub(super) fn take(&mut self, count: usize) -> Result<&'r [u8], PipelineError> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or_else(|| refused("its record ends too early"))?;
        self.0 = rest;
        Ok(taken)
    }

    pub(super) fn byte(&mut self) -> Result<u8, PipelineError> {
        Ok(self.take(1)?[0])
    }

    /// A number in as many bytes as it needs, 7 bits in each, the lowest first.
    fn number(&mut self) -> Result<u64, PipelineError> {
        let mut number = 0;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            number |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(number);
            }
        }
        Err(refused("its record holds a number of more than 64 bits"))
    }

    /// `count` numbers of `width` bits each, the lowest first.
    pub(super) fn numbers(&mut self, width: usize, count: usize) -> Result<Vec<u32>, PipelineError> {
        let bytes = self.take((width * count).div_ceil(8))?;
        let bit = |at: usize| u32::from(bytes[at / 8] >> (at % 8) & 1);
        Ok((0..count).map(|number| (0..width).map(|at| bit(number * width + at) << at).sum::<u32>()).collect())
    }

    /// Which of the next `count` bits are set.
    pub(super) fn set_bits(&mut self, count: usize) -> Result<Vec<u32>, PipelineError> {
        let bytes = self.take(count.div_ceil(8))?;
        let mut set = Vec::with_capacity(bytes.iter().map(|byte| byte.count_ones() as usize).sum());
        for (at, &byte) in (0u32..).step_by(8).zip(bytes) {
            let mut left = byte;
            while left != 0 {
                set.push(at + left.trailing_zeros());
                left &= left - 1;
            }
        }
        set.truncate(set.partition_point(|&bit| (bit as usize) < count));
        Ok(set)
    }

    /// How many of the next `count` bits are set.
    pub(super) fn count_bits(&mut self, count: usize) -> Result<usize, PipelineError> {
        let bytes = self.take(count.div_ceil(8))?;
        let set: u32 = bytes.iter().map(|byte| byte.count_ones()).sum();
        let past = match (bytes.last(), count % 8) {
            (Some(last), used @ 1..) => (last >> used).count_ones(),
            _ => 0,
        };
        Ok((set - past) as usize)
    }

    /// Reads a list of some of `people`, ascending: for each group of 64 its first number, then for all
    /// groups but the last how many bytes it takes, then with `categories` one for each person listed, and
    /// then how far each number lies past the one before it. `visit` gets each person, with 0 where there
    /// are no categories.
    fn list(&mut self, people: usize, categories: bool, mut visit: impl FnMut(usize, u64)) -> Result<(), PipelineError> {
        let count = self.number()? as usize;
        if count == 0 {
            return Ok(());
        }
        if count > people {
            return Err(refused("a list in its record names more people than the file holds"));
        }
        let width = number_width(people);
        let firsts = self.take(count.div_ceil(64) * width)?;
        let lens = self.take(count.div_ceil(64) - 1)?;
        let categories = self.take(if categories { count.div_ceil(4) } else { 0 })?;
        for (group, first) in firsts.chunks_exact(width).enumerate() {
            let mut person = [0u8; 8];
            person[..width].copy_from_slice(first);
            let mut person = u64::from_le_bytes(person);
            let unread = self.0.len();
            for index in 64 * group..count.min(64 * group + 64) {
                if index % 64 != 0 {
                    person = person.saturating_add(self.number()?);
                }
                if person >= people as u64 {
                    return Err(refused("a list in its record names a person past the last"));
                }
                let category = categories.get(index / 4).map_or(0, |four| four >> (2 * (index % 4)) & 3);
                visit(person as usize, u64::from(category));
            }
            if lens.get(group).is_some_and(|&len| unread - self.0.len() != usize::from(len) + 63) {
                return Err(refused("a list in its record is not as long as it says"));
            }
        }
        Ok(())
    }

    /// The people a list names that has no categories.
    pub(super) fn listed(&mut self, people: usize) -> Result<Vec<u32>, PipelineError> {
        let mut listed = Vec::new();
        self.list(people, false, |person, _| listed.push(person as u32))?;
        Ok(listed)
    }

    /// Reads the first track of a record of `kind` into `categories`. `anchor` holds those of the record
    /// it is written against, if it is.
    pub(super) fn categories(
        &mut self,
        people: usize,
        kind: u8,
        anchor: &[u64],
        categories: &mut Vec<u64>,
    ) -> Result<(), PipelineError> {
        categories.resize(people.div_ceil(32), 0);
        match kind & 7 {
            0 => fill(categories, self.take(people.div_ceil(4))?, u64::from_le_bytes),
            1 => {
                let (clear, set) = match self.byte()? {
                    1 => (0, 1),
                    2 => (0, 2),
                    3 => (0, 3),
                    5 => (1, 2),
                    6 => (1, 3),
                    9 => (2, 3),
                    other => return Err(refused(format!("its record names a pair of calls {other}, which there is not"))),
                };
                fill(categories, self.take(people.div_ceil(8))?, |bits| {
                    let ones = spread(u32::from_le_bytes(bits)) * 3;
                    repeated(clear) & !ones | repeated(set) & ones
                });
            }
            2 | 3 => categories.copy_from_slice(anchor),
            // Everybody carries the REF twice, and no list follows.
            5 => {
                categories.fill(0);
                return Ok(());
            }
            filled => categories.fill(repeated(u64::from(filled) - 4)),
        }
        if kind & 7 != 0 {
            self.list(people, true, |person, category| set(categories, person, category))?;
        }
        if kind & 7 == 3 {
            // The two homozygotes trade places: the high bit turns where the low one is clear.
            for word in &mut *categories {
                *word ^= (!*word & LOW_BITS) << 1;
            }
        }
        if let (Some(last), used @ 1..) = (categories.last_mut(), people % 32) {
            *last &= (1 << (2 * used)) - 1;
        }
        Ok(())
    }

    /// Passes over the track that says how each of `hets` calls is phased. Its first bit says whether a
    /// bit for each of them follows that tells which are phased at all.
    pub(super) fn pass_phase(&mut self, hets: usize) -> Result<(), PipelineError> {
        if self.0.first().is_some_and(|first| first & 1 == 1) {
            let phased = self.count_bits(1 + hets)? - 1;
            self.take(phased.div_ceil(8))?;
        } else {
            self.take((1 + hets).div_ceil(8))?;
        }
        Ok(())
    }
}

/// The bytes a list writes a person's number in: as many as the count of people takes, so two for 256
/// people, although the last of them is number 255.
fn number_width(people: usize) -> usize {
    match people {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xff_ffff => 3,
        _ => 4,
    }
}

/// Fills `categories` with a `word` for every `N` of `bytes`. The last, short of some, is copied into
/// zeros; copying the others too would keep the loop from being made of wide instructions.
fn fill<const N: usize>(categories: &mut [u64], bytes: &[u8], word: impl Fn([u8; N]) -> u64) {
    let (whole, rest) = bytes.as_chunks::<N>();
    for (categories, bytes) in categories.iter_mut().zip(whole) {
        *categories = word(*bytes);
    }
    if let Some(categories) = categories.get_mut(whole.len()) {
        let mut last = [0u8; N];
        last[..rest.len()].copy_from_slice(rest);
        *categories = word(last);
    }
}

fn repeated(category: u64) -> u64 {
    category * LOW_BITS
}

/// Moves bit `i` of `bits` to bit `2 * i`.
fn spread(bits: u32) -> u64 {
    let mut spread = u64::from(bits);
    spread = (spread | spread << 16) & 0x0000_ffff_0000_ffff;
    spread = (spread | spread << 8) & 0x00ff_00ff_00ff_00ff;
    spread = (spread | spread << 4) & 0x0f0f_0f0f_0f0f_0f0f;
    spread = (spread | spread << 2) & 0x3333_3333_3333_3333;
    (spread | spread << 1) & LOW_BITS
}

pub(super) fn get(categories: &[u64], person: usize) -> u64 {
    categories[person / 32] >> (2 * (person % 32)) & 3
}

pub(super) fn set(categories: &mut [u64], person: usize, category: u64) {
    let word = &mut categories[person / 32];
    let shift = 2 * (person % 32);
    *word = *word & !(3 << shift) | category << shift;
}

/// The people of `word` in `category`, by the low bit of each. For 0 it would also give those past the last.
fn in_category(word: u64, category: u64) -> u64 {
    let differs = word ^ repeated(category);
    !(differs | differs >> 1) & LOW_BITS
}

/// How many people are in `category`: 1, 2 or 3.
pub(super) fn count(categories: &[u64], category: u64) -> usize {
    categories.iter().map(|&word| in_category(word, category).count_ones() as usize).sum()
}

/// The people in `category`, 1, 2 or 3, ascending.
pub(super) fn people_in(categories: &[u64], category: u64) -> Vec<u32> {
    let mut people = Vec::new();
    for (first, &word) in (0u32..).step_by(32).zip(categories) {
        let mut left = in_category(word, category);
        while left != 0 {
            people.push(first + left.trailing_zeros() / 2);
            left &= left - 1;
        }
    }
    people
}

#[cfg(test)]
mod tests {
    use super::super::tests::{number, pack};
    use super::*;

    #[test]
    fn a_number_in_a_list_is_as_wide_as_the_count_of_people() {
        for (people, width) in [(255, 1), (256, 2), (65_535, 2), (65_536, 3), ((1 << 24) - 1, 3), (1 << 24, 4)] {
            assert_eq!(number_width(people), width, "{people} people");
        }
        // People 10, 15, 115 and 235 of 256 carry one copy.
        let record = [4u8, 10, 0, 0b01_01_01_01, 5, 100, 120];
        let mut categories = Vec::new();
        Rest(&record).categories(256, 4, &[], &mut categories).expect("read");
        assert_eq!(people_in(&categories, 1), [10, 15, 115, 235]);
        assert_eq!((count(&categories, 1), count(&categories, 2), count(&categories, 3)), (4, 0, 0));
    }

    /// 79 of two million people: a whole group of 64, whose steps take one to three bytes, and another.
    #[test]
    fn a_list_of_two_groups_is_read_whole() {
        const PEOPLE: usize = 2_000_000;
        let steps = [1u32, 200, 20_000, 2, 3, 150, 4_000];
        let mut expected = vec![1_000u32];
        for step in steps.iter().cycle().take(63) {
            expected.push(expected.last().expect("a person") + step);
        }
        expected.push(1_200_000);
        for step in [2u32, 5_000, 180_000, 1, 2, 7_000, 3, 1, 400, 80_000, 2, 1, 1, 2] {
            expected.push(expected.last().expect("a person") + step);
        }
        let categories: Vec<u8> = (0..expected.len()).map(|index| index as u8 & 3).collect();
        let steps_of = |group: &[u32]| group.windows(2).flat_map(|pair| number(u64::from(pair[1] - pair[0]))).collect::<Vec<u8>>();
        let (first, second) = (steps_of(&expected[..64]), steps_of(&expected[64..]));
        for with_categories in [false, true] {
            let mut list = number(expected.len() as u64);
            list.extend([expected[0], expected[64]].iter().flat_map(|person| person.to_le_bytes()[..3].to_vec()));
            let len_at = list.len();
            list.push(u8::try_from(first.len() - 63).expect("a short group"));
            if with_categories {
                list.extend(pack(&categories));
            }
            list.extend(first.iter().chain(&second));
            let mut listed = Vec::new();
            let mut rest = Rest(&list);
            rest.list(PEOPLE, with_categories, |person, category| listed.push((person as u32, category))).expect("a list");
            assert!(rest.0.is_empty());
            let wanted = expected.iter().zip(&categories).map(|(&person, &category)| (person, u64::from(category) * u64::from(with_categories)));
            assert!(listed.iter().copied().eq(wanted));
            list[len_at] += 1;
            let error = Rest(&list).list(PEOPLE, with_categories, |_, _| {}).expect_err("a group of another length");
            assert!(error.to_string().contains("not as long as it says"), "{error}");
        }
    }

    #[test]
    fn a_list_stays_within_the_people() {
        for (record, expected) in [
            (vec![1u8, 9, 1], "names a person past the last"),
            (vec![2, 0, 0b01_01, 9], "names a person past the last"),
            (vec![10, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], "names more people"),
            (vec![2, 0, 0b01_01], "ends too early"),
            (vec![0xff; 11], "more than 64 bits"),
        ] {
            let error = Rest(&record).categories(9, 4, &[], &mut Vec::new()).expect_err(expected);
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn bits_past_the_last_are_not_read() {
        for count in 0..=17usize {
            let bytes = vec![0xffu8; count.div_ceil(8)];
            assert_eq!(Rest(&bytes).count_bits(count).expect("bits"), count);
            assert_eq!(Rest(&bytes).set_bits(count).expect("bits"), (0..count as u32).collect::<Vec<u32>>());
        }
        assert_eq!(Rest(&[0b1010_0100, 0b1]).set_bits(9).expect("bits"), [2, 5, 7, 8]);
        assert_eq!(Rest(&[0b1110_0100]).numbers(2, 4).expect("numbers"), [0, 1, 2, 3]);
        assert_eq!(Rest(&[0x34, 0x12]).numbers(16, 1).expect("numbers"), [0x1234]);
        assert_eq!(Rest(&[]).numbers(0, 3).expect("numbers"), [0, 0, 0]);
    }
}
