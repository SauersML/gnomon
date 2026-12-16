//! The two loops that add packed calls to people's sums.
//!
//! A row holds one variant's two-bit PLINK calls, 32 people a word. Common rows go four at a time
//! through tables: a person's four calls are a byte, and the byte's table entry is what the four
//! rows add. Rare rows walk only the people whose call differs from the row's usual one.
//!
//! Every term is an integer and lanes add with wrapping arithmetic, so no choice made here or by
//! the caller (tables or walks, tile sizes, threads, the order of rows) can alter a bit.
//!
//! A table lane carries a count of missing calls in its low bits, under the sum: a pass over rows
//! gives both, and [`unpack`] splits them. The caller bounds each pass so that the parts never meet.

use std::simd::{Simd, cmp::SimdPartialEq, num::SimdUint};

/// Rows that share a table.
pub(crate) const GROUP_ROWS: usize = 4;
/// Tables one step adds at most: their entries for one person are summed in registers.
pub(crate) const MAX_GROUPS: usize = 16;
/// People whose keys and sums a step keeps in cache together.
pub(crate) const TILE: usize = 2048;
/// Calls in a word.
pub(crate) const WORD_CALLS: usize = 32;
/// The low bit of every call.
pub(crate) const LOW_BITS: u64 = 0x5555_5555_5555_5555;
/// A tile of a row that is not there: everyone's call is 00, which adds nothing.
static ABSENT: [u8; TILE / 4] = [0; TILE / 4];

/// One row's packed terms: what calls 00, 01, 10 and 11 add to each of a block's `W` lanes.
pub(crate) type RowTerms<const W: usize> = [[i64; W]; 4];

/// Per-thread buffers of [`add_rows`] for blocks of `W` lanes.
#[derive(Default)]
pub(crate) struct Scratch<const W: usize> {
    /// `MAX_GROUPS` tables of 256 entries.
    tables: Vec<[i64; W]>,
    /// `MAX_GROUPS` runs of `TILE` keys.
    keys: Vec<u8>,
}

impl<const W: usize> Scratch<W> {
    pub(crate) const BYTES: usize = MAX_GROUPS * (256 * W * size_of::<i64>() + TILE);
}

/// Adds `rows` (indices into `calls`, whose rows are `row_bytes` apart) with their `terms` to the
/// sums of the people from `first`, a multiple of 32. `row_bytes` is a multiple of 8.
pub(crate) fn add_rows<const W: usize>(
    calls: &[u8],
    row_bytes: usize,
    rows: &[u32],
    terms: &[RowTerms<W>],
    first: usize,
    sums: &mut [[i64; W]],
    scratch: &mut Scratch<W>,
) {
    assert!(first % WORD_CALLS == 0 && rows.len() == terms.len());
    scratch.tables.resize(MAX_GROUPS * 256, [0; W]);
    scratch.keys.resize(MAX_GROUPS * TILE, 0);
    let mut at = 0;
    while at < rows.len() {
        // The most tables that fill a step, in powers of two so that each step's loop is unrolled.
        let left = (rows.len() - at).div_ceil(GROUP_ROWS);
        let groups = MAX_GROUPS.min(1 << left.ilog2());
        let end = rows.len().min(at + groups * GROUP_ROWS);
        let (rows, terms) = (&rows[at..end], &terms[at..end]);
        for (group, table) in terms.chunks(GROUP_ROWS).zip(scratch.tables.as_chunks_mut::<256>().0) {
            build_table(group, table);
        }
        for (tile, sums) in sums.chunks_mut(TILE).enumerate() {
            let start = (first + tile * TILE) / 4;
            let bytes = sums.len().div_ceil(WORD_CALLS) * 8;
            for (group, keys) in rows.chunks(GROUP_ROWS).zip(scratch.keys.as_chunks_mut::<TILE>().0) {
                let row = |v: usize| match group.get(v) {
                    Some(&row) => &calls[row as usize * row_bytes + start..][..bytes],
                    None => &ABSENT[..bytes],
                };
                write_keys([row(0), row(1), row(2), row(3)], &mut keys[..4 * bytes]);
            }
            match groups {
                1 => look_up::<W, 1>(&scratch.tables, &scratch.keys, sums),
                2 => look_up::<W, 2>(&scratch.tables, &scratch.keys, sums),
                4 => look_up::<W, 4>(&scratch.tables, &scratch.keys, sums),
                8 => look_up::<W, 8>(&scratch.tables, &scratch.keys, sums),
                _ => look_up::<W, MAX_GROUPS>(&scratch.tables, &scratch.keys, sums),
            }
        }
        at = end;
    }
}

/// Entry `k` = the sum over the group's rows `v` of `terms[v][(k >> 2v) & 3]`; absent rows add
/// nothing. Each row's four codes extend the sums of the rows ahead of it.
#[inline(never)]
fn build_table<const W: usize>(terms: &[RowTerms<W>], table: &mut [[i64; W]; 256]) {
    let absent = [[0; W]; 4];
    let row = |v: usize| terms.get(v).unwrap_or(&absent);
    table[..4].copy_from_slice(row(0));
    extend_table::<W, 4>(row(1), table);
    extend_table::<W, 16>(row(2), table);
    extend_table::<W, 64>(row(3), table);
}

#[inline(always)]
fn extend_table<const W: usize, const DONE: usize>(terms: &RowTerms<W>, table: &mut [[i64; W]; 256]) {
    for code in (0..4).rev() {
        for entry in 0..DONE {
            let mut sum = table[entry];
            for lane in 0..W {
                sum[lane] = sum[lane].wrapping_add(terms[code][lane]);
            }
            table[code * DONE + entry] = sum;
        }
    }
}

/// Every person's key: their calls in four rows, the first row's in the low bits. 32 people a
/// step, by a butterfly transpose of the rows' words on eight u32 lanes.
#[inline(never)]
fn write_keys(rows: [&[u8]; GROUP_ROWS], keys: &mut [u8]) {
    let words = rows.map(|row| row.as_chunks::<8>().0);
    let (steps, _) = keys.as_chunks_mut::<WORD_CALLS>();
    let n = steps.len();
    let words = [&words[0][..n], &words[1][..n], &words[2][..n], &words[3][..n]];
    let lane = |bytes: &[u8; 8]| Simd::<u8, 8>::from_array(*bytes).cast::<u32>();
    for (step, out) in steps.iter_mut().enumerate() {
        let mut word = lane(&words[0][step])
            | (lane(&words[1][step]) << 8)
            | (lane(&words[2][step]) << 16)
            | (lane(&words[3][step]) << 24);
        let swap = (word ^ (word >> 6)) & Simd::splat(0x00cc_00cc);
        word ^= swap ^ (swap << 6);
        let swap = (word ^ (word >> 12)) & Simd::splat(0x0000_f0f0);
        word ^= swap ^ (swap << 12);
        for (quad, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(word.to_array()) {
            *quad = value.to_le_bytes();
        }
    }
}

/// Adds each person's entry of each of `G` tables to their sums.
#[inline(never)]
fn look_up<const W: usize, const G: usize>(tables: &[[i64; W]], keys: &[u8], sums: &mut [[i64; W]]) {
    let tables: &[[[i64; W]; 256]; G] = tables.as_chunks::<256>().0[..G].try_into().unwrap();
    let keys: &[[u8; TILE]; G] = keys.as_chunks::<TILE>().0[..G].try_into().unwrap();
    let people = sums.len().min(TILE);
    let sums = &mut sums[..people];
    for person in 0..people {
        let mut sum = sums[person];
        for group in 0..G {
            sum = plus(sum, &tables[group][usize::from(keys[group][person])]);
        }
        sums[person] = sum;
    }
}

/// `a + b` lane by lane: whole vectors at the widths blocks take, so that a sum stays in one
/// register whatever the optimizer makes of the loop around it.
#[inline(always)]
pub(crate) fn plus<const W: usize>(mut a: [i64; W], b: &[i64; W]) -> [i64; W] {
    if W % 8 == 0 {
        for (a, b) in a.as_chunks_mut::<8>().0.iter_mut().zip(b.as_chunks::<8>().0) {
            *a = (Simd::from_array(*a) + Simd::from_array(*b)).to_array();
        }
    } else if W % 4 == 0 {
        for (a, b) in a.as_chunks_mut::<4>().0.iter_mut().zip(b.as_chunks::<4>().0) {
            *a = (Simd::from_array(*a) + Simd::from_array(*b)).to_array();
        }
    } else {
        for lane in 0..W {
            a[lane] = a[lane].wrapping_add(b[lane]);
        }
    }
    a
}

/// A packed lane's sum and its count of missing calls, which holds the low `count_bits` bits.
#[inline(always)]
pub(crate) fn unpack(lane: i64, count_bits: u32) -> (i64, u32) {
    (lane >> count_bits, (lane & ((1i64 << count_bits) - 1)) as u32)
}

/// Calls `visit(person, code)` for every one of the first `people` calls of `row` that is not
/// `usual`, in order. `row` is whole words.
#[inline(always)]
pub(crate) fn for_each_other(row: &[u8], usual: u8, people: usize, mut visit: impl FnMut(usize, u8)) {
    const WORDS: usize = 8;
    let usual = u64::from(usual) * LOW_BITS;
    let mut word_at = |index: usize, word: u64| {
        let differs = word ^ usual;
        let mut others = (differs | (differs >> 1)) & LOW_BITS;
        let first = index * WORD_CALLS;
        if people - first < WORD_CALLS {
            others &= (1u64 << (2 * (people - first))) - 1;
        }
        while others != 0 {
            let bit = others.trailing_zeros();
            others &= others - 1;
            visit(first + (bit / 2) as usize, ((word >> bit) & 3) as u8);
        }
    };
    let (words, _) = row.as_chunks::<8>();
    let words = &words[..people.div_ceil(WORD_CALLS)];
    let (blocks, rest) = words.as_chunks::<WORDS>();
    for (block, words) in blocks.iter().enumerate() {
        let words = words.map(u64::from_le_bytes);
        // On a rare row most blocks hold nobody to visit.
        let mut differ = Simd::from_array(words).simd_ne(Simd::splat(usual)).to_bitmask();
        while differ != 0 {
            let at = differ.trailing_zeros() as usize;
            differ &= differ - 1;
            word_at(block * WORDS + at, words[at]);
        }
    }
    for (at, word) in rest.iter().enumerate() {
        word_at(blocks.len() * WORDS + at, u64::from_le_bytes(*word));
    }
}

/// How many of the first `people` calls of `row` are each code, from at most 64 evenly spaced
/// runs of eight words: the counts of the calls read, which are all of them in a short row.
pub(crate) fn sample_codes(row: &[u8], people: usize) -> [u64; 4] {
    const RUNS: usize = 64;
    const RUN_WORDS: usize = 8;
    let (words, _) = row.as_chunks::<8>();
    let words = &words[..people.div_ceil(WORD_CALLS)];
    let runs = words.len().div_ceil(RUN_WORDS);
    let step = runs.div_ceil(RUNS).max(1);
    let mut codes = [0u64; 4];
    for run in (0..runs).step_by(step) {
        let start = run * RUN_WORDS;
        let end = words.len().min(start + RUN_WORDS);
        let mut counts = [0u32; 3];
        for word in &words[start..end] {
            let word = u64::from_le_bytes(*word);
            let (low, high) = (word & LOW_BITS, (word >> 1) & LOW_BITS);
            counts[0] += (low & !high).count_ones();
            counts[1] += (high & !low).count_ones();
            counts[2] += (low & high).count_ones();
        }
        // Calls after the last person are zeros, so only code 00 has to leave them out.
        let calls = people.min(end * WORD_CALLS) - start * WORD_CALLS;
        codes[0] += calls as u64 - counts.iter().map(|&count| u64::from(count)).sum::<u64>();
        for (code, count) in codes[1..].iter_mut().zip(counts) {
            *code += u64::from(count);
        }
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn row_bytes(people: usize) -> usize {
        people.div_ceil(WORD_CALLS) * 8
    }

    /// Random rows of whole words, zero past the last person.
    fn random_calls(rng: &mut Rng, people: usize, rows: usize, other_in: u64) -> Vec<u8> {
        let mut calls = vec![0u8; rows * row_bytes(people)];
        for row in calls.chunks_exact_mut(row_bytes(people)) {
            let usual = (rng.next() & 3) as u8;
            for person in 0..people {
                let code = if rng.next() % other_in == 0 { (rng.next() & 3) as u8 } else { usual };
                row[person / 4] |= code << (2 * (person % 4));
            }
        }
        calls
    }

    fn code(row: &[u8], person: usize) -> usize {
        usize::from((row[person / 4] >> (2 * (person % 4))) & 3)
    }

    fn check_tables<const W: usize>(rng: &mut Rng, people: usize, rows: usize, first: usize) {
        let width = row_bytes(people);
        let calls = random_calls(rng, people, rows, 2);
        // Every other row, in descending order, so rows and slots differ.
        let picked: Vec<u32> = (0..rows as u32).rev().step_by(2).collect();
        let terms: Vec<RowTerms<W>> =
            picked.iter().map(|_| std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as i64))).collect();
        let mut sums = vec![[7i64; W]; people - first];
        add_rows(&calls, width, &picked, &terms, first, &mut sums, &mut Scratch::default());
        for (at, sum) in sums.iter().enumerate() {
            let mut want = [7i64; W];
            for (&row, terms) in picked.iter().zip(&terms) {
                let call = code(&calls[row as usize * width..], first + at);
                for lane in 0..W {
                    want[lane] = want[lane].wrapping_add(terms[call][lane]);
                }
            }
            assert_eq!(sum, &want, "width {W} people {people} rows {rows} person {}", first + at);
        }
    }

    #[test]
    fn tables_add_each_persons_terms() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (people, rows, first) in [(1, 1, 0), (31, 9, 0), (33, 40, 32), (2100, 130, 0), (4200, 7, 64)] {
            check_tables::<1>(&mut rng, people, rows, first);
            check_tables::<4>(&mut rng, people, rows, first);
            check_tables::<8>(&mut rng, people, rows, first);
        }
    }

    #[test]
    fn walks_visit_every_call_that_is_not_the_usual_one() {
        let mut rng = Rng(3);
        for people in [1usize, 31, 32, 33, 256, 257, 900] {
            for other_in in [1, 5, 300] {
                let row = random_calls(&mut rng, people, 1, other_in);
                for usual in 0..4u8 {
                    let mut seen = Vec::new();
                    for_each_other(&row, usual, people, |person, code| seen.push((person, code)));
                    let want: Vec<(usize, u8)> = (0..people)
                        .map(|person| (person, code(&row, person) as u8))
                        .filter(|&(_, code)| code != usual)
                        .collect();
                    assert_eq!(seen, want, "people {people} usual {usual}");
                }
            }
        }
    }

    #[test]
    fn a_short_rows_sample_counts_every_call() {
        let mut rng = Rng(11);
        for people in [1usize, 32, 45, 5000] {
            let row = random_calls(&mut rng, people, 1, 3);
            let mut want = [0u64; 4];
            for person in 0..people {
                want[code(&row, person)] += 1;
            }
            assert_eq!(sample_codes(&row, people), want, "people {people}");
        }
        let people = 1_000_000;
        let row = random_calls(&mut rng, people, 1, 10);
        let sampled = sample_codes(&row, people);
        assert!(sampled.iter().sum::<u64>() <= 64 * 8 * 32);
        let usual = (0..4).max_by_key(|&code| sampled[code]).unwrap();
        assert!(sampled[usual] * 10 > sampled.iter().sum::<u64>() * 9);
    }

    #[test]
    fn a_packed_lane_splits_into_its_sum_and_count() {
        for (sum, count) in [(0i64, 0u32), (-1, 5), (123_456, 127), (-(1 << 40), 1)] {
            assert_eq!(unpack((sum << 7) + i64::from(count), 7), (sum, count));
        }
    }
}
