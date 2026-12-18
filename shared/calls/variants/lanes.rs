//! The calls or dosages of eight or sixteen people at once, where a record writes them as nearly every
//! record does. Of whom that is not so, each function says, and the caller reads them one by one.

use std::simd::prelude::*;

/// People whose dosages are read at once.
pub(super) const DOSED: usize = 8;

/// The lowest of every four bits.
const EVERY_FOURTH: u64 = 0x1111_1111_1111_1111;

/// `bytes` over and over.
fn every(bytes: [u8; 4]) -> u8x64 {
    u32x16::splat(u32::from_le_bytes(bytes)).to_le_bytes()
}

/// The codes for ALT number `alt` of sixteen people whose `columns` are each two alleles of one
/// character, missing or of a number up to `most`, and a tab, or `None` when one of them is anything
/// else. `phase`, a `/` or a `|`, is what stands between the two alleles of most.
#[inline]
pub(super) fn codes_of_columns(columns: &[u8; 64], phase: u8, alt: usize, most: usize) -> Option<u32> {
    let columns = u8x64::from_array(*columns);
    let most = most.min(9) as u8;
    // A digit becomes its number, and the phase and the tab become 0.
    let read = columns ^ every([b'0', phase, b'0', b'\t']);
    let usual = read.simd_le(every([most, 0, most, 0]));
    let mut missing = 0;
    if !usual.all() {
        let unusual = read.simd_eq(every([b'0' ^ b'.', b'/' ^ b'|', b'0' ^ b'.', 0]));
        if !(usual | unusual).all() {
            return None;
        }
        let unusual = unusual.to_bitmask();
        missing = (unusual | unusual >> 2) & EVERY_FOURTH;
    }
    // No digit names an ALT past the ninth.
    let alt = if alt < 10 { b'0' + alt as u8 } else { 0 };
    let same = columns.simd_eq(u8x64::splat(alt)).to_bitmask();
    let either = (same | same >> 2) & EVERY_FOURTH & !missing;
    let both = same & same >> 2 & EVERY_FOURTH | missing;
    // Each person's two bits move together from the start of their four.
    let codes = either << 1 | both;
    let codes = (codes | codes >> 2) & 0x0f0f_0f0f_0f0f_0f0f;
    let codes = (codes | codes >> 4) & 0x00ff_00ff_00ff_00ff;
    let codes = (codes | codes >> 8) & 0x0000_ffff_0000_ffff;
    Some((codes | codes >> 16) as u32)
}

/// The codes for ALT number `alt` of sixteen people whose 8-bit GT is each two of `values`, or `None`
/// when one of them names an allele past number `most` or has none at all.
#[inline]
pub(super) fn codes_of_pairs(values: &[u8; 32], alt: usize, most: usize) -> Option<u32> {
    const EVERY_SECOND: u32 = 0x5555_5555;
    let is = |values: u8x32, value: u8| values.simd_eq(u8x32::splat(value));
    let values = u8x32::from_array(*values);
    // A value is twice the allele's number and two, and one more when phased.
    let named = values & u8x32::splat(!1);
    let usual = (named - u8x32::splat(2)).simd_le(u8x32::splat(2 * most.min(62) as u8));
    // No 8-bit value names an allele past number 62, and no even one is 1.
    let target = u8::try_from(2 * alt + 2).ok().filter(|target| *target < 0x80).unwrap_or(1);
    let mut same = is(named, target).to_bitmask() as u32;
    let mut missing = 0;
    if !usual.all() {
        // The second allele of a person who has one is as the first here, as their one copy counts twice.
        let unnamed = is(named, 0) | is(values, 0x80);
        let absent = is(values, 0x81);
        if !(usual | unnamed | absent).all() || absent.to_bitmask() as u32 & EVERY_SECOND != 0 {
            return None;
        }
        same |= same << 1 & absent.to_bitmask() as u32;
        let unnamed = unnamed.to_bitmask() as u32;
        missing = (unnamed | unnamed >> 1) & EVERY_SECOND;
    }
    let either = (same | same >> 1) & EVERY_SECOND & !missing;
    let both = same & same >> 1 & EVERY_SECOND | missing;
    Some(either << 1 | both)
}

/// Where the column of each of `people` starts in `columns`, and then where one after the last would,
/// [`DOSED`] times.
pub(super) fn column_starts(columns: &[u8], people: usize) -> Result<Vec<u32>, String> {
    if columns.len() >= u32::MAX as usize - 64 {
        return Err("its line is longer than 4 GiB".to_string());
    }
    let wrong = |listed: usize| Err(format!("it has the calls of {listed} people, not of {people}"));
    if columns.is_empty() {
        return wrong(0);
    }
    let mut starts = vec![0; people + DOSED];
    let mut found = 1;
    let (chunks, rest) = columns.as_chunks::<64>();
    let mut last = [0; 64];
    last[..rest.len()].copy_from_slice(rest);
    for (chunk, after) in chunks.iter().chain([&last]).zip((1u32..).step_by(64)) {
        let mut tabs = u8x64::from_array(*chunk).simd_eq(u8x64::splat(b'\t')).to_bitmask();
        let next = found + tabs.count_ones() as usize;
        if next > people {
            return wrong(memchr::memchr_iter(b'\t', columns).count() + 1);
        }
        // Four at a time whether there are as many or not, which spares a guess of where they end. Columns
        // with dosages are mostly 9 to 30 bytes long, so that one or two rounds do for all of a chunk.
        while found < next {
            for start in &mut starts[found..found + 4] {
                *start = after + tabs.trailing_zeros();
                tabs &= tabs.wrapping_sub(1);
            }
            found += 4;
        }
        found = next;
    }
    if found < people {
        return wrong(found);
    }
    starts[people..].fill(columns.len() as u32 + 1);
    Ok(starts)
}

/// The bytes at `at` of `columns`, with tabs for those past its end.
#[inline]
fn piece<const N: usize>(columns: &[u8], at: usize) -> [u8; N] {
    let rest = columns.get(at..).unwrap_or_default();
    rest.first_chunk().copied().unwrap_or_else(|| {
        let mut piece = [b'\t'; N];
        piece[..rest.len()].copy_from_slice(rest);
        piece
    })
}

/// The dosages, in billionths of a copy, of the people whose columns begin at `starts`, and a bit for
/// each of them that has one here: whose column starts with two alleles, each the REF, the one ALT or
/// missing, and goes on with a DS of up to two copies in digits, of which at most five are places. It
/// counts as it is written.
#[inline]
pub(super) fn doses_of_columns(columns: &[u8], starts: &[u32; DOSED]) -> ([i32; DOSED], u8) {
    // Two alleles and a colon, and the eight bytes after them.
    let heads = starts.map(|start| {
        let [a, b, c, d, text @ ..] = piece::<12>(columns, start as usize);
        (u32::from_le_bytes([a, b, c, d]), u64::from_le_bytes(text))
    });
    let genotypes = u32x8::from_array(heads.map(|(genotype, _)| genotype)).to_le_bytes();
    let is = |bytes: [u8; 4]| genotypes.simd_eq(u32x8::splat(u32::from_le_bytes(bytes)).to_le_bytes());
    let known = (is(*b"0/0:") | is(*b"1|1:") | is(*b"./.:")).to_simd().cast::<u8>();
    let known = u32x8::from_le_bytes(known).simd_eq(u32x8::splat(u32::MAX));

    let texts = u64x8::from_array(heads.map(|(_, text)| text));
    let bytes = texts.to_le_bytes();
    let ends = bytes.simd_eq(u8x64::splat(b'\t')) | bytes.simd_eq(u8x64::splat(b':'));
    let ends = u64x8::from_le_bytes(ends.to_simd().cast::<u8>());
    // The bytes ahead of the first end, and the first byte in any case, so that an empty DS is no 0.
    let ahead = (ends - u64x8::splat(1)) & !ends | u64x8::splat(0xff);
    let read = ((texts ^ u64x8::splat(u64::from_le_bytes(*b"0.000000"))) & ahead).to_le_bytes();
    let most = u64x8::splat(u64::from_le_bytes([2, 0, 9, 9, 9, 9, 9, 9])).to_le_bytes();
    let past = u64x8::from_le_bytes(read.saturating_sub(most));
    let plain = past.simd_eq(u64x8::splat(0)) & ends.simd_ne(u64x8::splat(0));

    // Two digits become their number, and then each half of the eight bytes its share of the billionths.
    let twos = u16x32::from_le_bytes(read);
    let tens = u64x8::splat(u64::from_le_bytes([100, 0, 10, 0, 10, 0, 10, 0]));
    let twos = (twos & u16x32::splat(0xff)) * u16x32::from_le_bytes(tens.to_le_bytes()) + (twos >> u16x32::splat(8));
    let halves = u32x16::from_le_bytes(twos.to_le_bytes());
    let halved = |first: u64, second: u64| u32x16::from_le_bytes(u64x8::splat(first | second << 32).to_le_bytes());
    let halves = (halves & u32x16::splat(0xffff)) * halved(1, 100) + (halves >> u32x16::splat(16));
    let shares = u64x8::from_le_bytes((halves * halved(10_000_000, 1_000)).to_le_bytes());
    let doses = (shares + (shares >> u64x8::splat(32))).cast::<u32>();
    let within = doses.simd_le(u32x8::splat(2_000_000_000));
    (doses.cast::<i32>().to_array(), (plain.cast::<i32>() & known & within).to_bitmask() as u8)
}

/// The dosages, in billionths of a copy, of people with these 8-bit GTs and floats of a DS, and a bit for
/// each of them that has one here: whose alleles are each the REF, the one ALT or missing, and whose DS
/// has at most six places in its shortest decimal, from 0 to 2. No other decimal of as many places
/// reads back as the same float.
#[inline]
pub(super) fn doses_of_floats(alleles: [[u8; 2]; DOSED], values: [f32; DOSED]) -> ([i32; DOSED], u8) {
    // Past 5 is an allele after the one ALT, or one that is not there.
    let known = u16x8::from_array(alleles.map(u16::from_le_bytes)).to_le_bytes().simd_le(u8x16::splat(5));
    let known = u16x8::from_le_bytes(known.to_simd().cast::<u8>()).simd_eq(u16x8::splat(u16::MAX));
    let values = f32x8::from_array(values);
    let million = f32x8::splat(1e6);
    let places = (values * million + f32x8::splat(0.5)).cast::<i32>();
    let same = (places.cast::<f32>() / million).simd_eq(values);
    let within = places.cast::<u32>().simd_le(u32x8::splat(2_000_000));
    ((places * i32x8::splat(1_000)).to_array(), (same & within & known.cast::<i32>()).to_bitmask() as u8)
}

#[cfg(test)]
mod tests {
    use super::super::{Genotype, column_call, series_call, short_ds};
    use super::*;
    use crate::bcf_genotypes::{GenotypeSeries, Series};
    use crate::calls::dosage::Dose;

    /// Numbers below what it is asked for, the same ones in every run.
    fn draws() -> impl FnMut(usize) -> usize {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        move |below| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 33) as usize % below
        }
    }

    /// The codes of `calls`, or `None` when one of them is refused.
    fn slowly(calls: impl Iterator<Item = Result<Genotype, String>>) -> Option<u32> {
        calls.zip((0..32).step_by(2)).try_fold(0, |codes, (call, place)| Some(codes | u32::from(call.ok()?.code()) << place))
    }

    #[test]
    fn sixteen_columns_give_the_codes_of_each() {
        let mut draw = draws();
        let (mut read, mut refused) = (0, 0);
        for round in 0..60_000 {
            // Mostly calls of the kind that is read, some of any others as long.
            let odd = [0, 0, 1, 40][round % 4];
            let phase = [b'/', b'|'][draw(2)];
            let columns: [u8; 64] = std::array::from_fn(|at| match (at % 4, draw(400) < odd) {
                (_, true) => b"/|.\t:0129x\n\0\xac"[draw(13)],
                (0 | 2, _) => b"00001.1289"[draw([5, 7, 10][round % 3])],
                (1, _) => [phase, b'/', b'|'][draw([1, 3][round / 12 % 2])],
                _ => b'\t',
            });
            for (alt, most) in [(1, 1), (1, 3), (2, 3), (9, 9), (10, 12)] {
                let whole = |column: &[u8]| {
                    let ends = |byte: u8| matches!(byte, b'/' | b'|' | b':');
                    !ends(column[0]) && matches!(column[1], b'/' | b'|') && !ends(column[2]) && column[3] == b'\t'
                };
                let calls = columns.chunks(4).map(|column| column_call(&column[..3], 0, alt, most));
                let expected = slowly(calls).filter(|_| columns.chunks(4).all(whole));
                assert_eq!(codes_of_columns(&columns, phase, alt, most), expected, "{:?}, {alt} of {most}", String::from_utf8_lossy(&columns));
                read += usize::from(expected.is_some());
                refused += usize::from(expected.is_none());
            }
        }
        assert!(read > 50_000 && refused > 50_000, "{read} and {refused}");
    }

    #[test]
    fn sixteen_pairs_give_the_codes_of_each() {
        let mut draw = draws();
        let (mut read, mut refused) = (0, 0);
        for round in 0..60_000 {
            // Two alleles, one, or a missing one, and now and then any value at all.
            let values: [u8; 32] = std::array::from_fn(|at| match (draw([1_000, 50][round % 2]), at % 2) {
                (0, _) => draw(256) as u8,
                (1, _) => [0, 1, 0x80][draw(3)],
                (2, 1) => 0x81,
                _ => 2 + draw([4, 8][round / 2 % 2]) as u8,
            });
            for (alt, most) in [(1, 1), (1, 3), (2, 3), (3, 62), (62, 63), (63, 70), (300, 300)] {
                let series = Series { kind: 1, len: 2, values: &values };
                let series = GenotypeSeries::of(series, 16).expect("a GT series");
                let expected = slowly((0..16).map(|person| series_call(&series, person, alt, most)));
                // A person without a first allele is left to the caller.
                let expected = expected.filter(|_| values.iter().step_by(2).all(|&first| first != 0x81));
                assert_eq!(codes_of_pairs(&values, alt, most), expected, "{values:?}, {alt} of {most}");
                read += usize::from(expected.is_some());
                refused += usize::from(expected.is_none());
            }
        }
        assert!(read > 50_000 && refused > 50_000, "{read} and {refused}");
    }

    #[test]
    fn every_column_starts_after_a_tab() {
        let mut draw = draws();
        for people in [1, 2, 7, 8, 9, 63, 64, 65, 500] {
            for longest in [1, 2, 9, 150] {
                let columns: Vec<String> = (0..people).map(|_| "x".repeat(draw(longest) + usize::from(people == 1))).collect();
                let line = columns.join("\t");
                if line.is_empty() {
                    continue;
                }
                let starts = column_starts(line.as_bytes(), people).expect("a column each");
                assert_eq!(starts.len(), people + DOSED);
                for (column, place) in columns.iter().zip(starts.windows(2)) {
                    assert_eq!(&line[place[0] as usize..place[1] as usize - 1], column);
                }
                for others in [people - 1, people + 1, people + 100] {
                    let wrong = format!("it has the calls of {people} people, not of {others}");
                    assert_eq!(column_starts(line.as_bytes(), others), Err(wrong));
                }
            }
        }
        assert_eq!(column_starts(b"", 1), Err("it has the calls of 0 people, not of 1".to_string()));
    }

    #[test]
    fn eight_columns_give_the_dosages_as_written() {
        let mut draw = draws();
        let mut read = 0;
        let written = ["0", "1", "2", "2.0", "2.00001", "2.1", "3", "9", "10", "1.", ".", "", "0..1", "0.1.", "0,1", "1e-3", "-0", ".5", "0.12345", "0.123456", "0.1234567", "x", "nan"];
        for _ in 0..40_000 {
            let columns: [String; DOSED] = std::array::from_fn(|_| {
                let kinds = [4, 4, 5, 10][draw(4)];
                let gt = ["0/0", "0|1", "1/1", "./.", ".|1", "0", "1/2", "0/1/1", "0-1", ""][draw(kinds)];
                let ds = match draw(12) {
                    0 => written[draw(written.len())].to_string(),
                    1 => format!("{:.places$}", draw(2_100_000) as f64 / 1e6, places = draw(7)),
                    _ => format!("{}", draw(2_000) as f64 / 1e3),
                };
                format!("{gt}:{ds}{}", ["", ":", ":0.1,0.9,0", ":x"][draw(4)])
            });
            let line = columns.join("\t");
            let starts = column_starts(line.as_bytes(), DOSED).expect("a column each");
            let (doses, plain) = doses_of_columns(line.as_bytes(), starts.first_chunk().expect("eight"));
            for (person, column) in columns.iter().enumerate() {
                let expected = short_ds(column.as_bytes());
                let ds = column.split(':').nth(1).unwrap_or_default();
                let quick = expected.is_some() && ds.len() < 8 && ds.starts_with(|first: char| first.is_ascii_digit());
                assert_eq!(plain >> person & 1 == 1, quick, "{column}");
                if quick {
                    assert_eq!(Some(doses[person]), expected, "{column}");
                    read += 1;
                }
            }
        }
        assert!(read > 200_000, "{read}");
        // One person's column may end the text, as may its DS.
        let mut starts = [0; DOSED];
        starts[1] = 100;
        let (doses, plain) = doses_of_columns(b"0/1:0.5", &starts);
        assert_eq!((doses[0], plain), (500_000_000, 0b1111_1101));
    }

    #[test]
    fn eight_floats_give_their_shortest_decimals() {
        let written = (0..=2_010_000).step_by(7).map(|places| (f64::from(places) / 1e6) as f32);
        let any = (0..200_000u32).map(|step| f32::from_bits(step.wrapping_mul(0x9e37_79b9)));
        let values: Vec<f32> = written.chain(any).chain([-0.0, 2.0, 1e-7, -1e-7, -0.5, f32::NAN, f32::INFINITY, f32::MAX]).collect();
        let mut read = 0;
        for (values, odd) in values.as_chunks::<DOSED>().0.iter().zip((0..=2 * DOSED).cycle()) {
            // One person's allele, or nobody's, is another than the REF and the one ALT.
            let mut alleles = [[2, 5]; DOSED];
            if let Some(alleles) = alleles.get_mut(odd / 2) {
                alleles[odd % 2] = [6, 0x81][odd / 2 % 2];
            }
            let (doses, plain) = doses_of_floats(alleles, *values);
            for (person, &value) in values.iter().enumerate() {
                if plain >> person & 1 == 1 {
                    assert_eq!(alleles[person], [2, 5]);
                    let dose = Dose::from_f32(value).expect("a dosage").billionths();
                    assert_eq!(Some(doses[person]), dose, "{value:e}");
                    read += 1;
                }
            }
        }
        assert!(read > 249_000, "{read}");
    }
}
