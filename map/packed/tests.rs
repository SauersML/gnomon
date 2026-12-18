use super::*;
use crate::map::genotypes::ChosenPeople;

/// Every way of taking the eight calls of a word apart, against the calls.
#[test]
fn planes_and_transposition_follow_the_calls() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..200 {
        state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(23) ^ 0x5DEE_CE66;
        for (values, flipped) in [
            ([-0.4, 0.0, 0.6, 1.6], false),
            ([-1.6, 0.0, -0.6, 0.4], true),
        ] {
            let coding = Coding::new(&values);
            assert_eq!(coding.flipped, flipped);
            let calls = 19;
            let mut split = LeafMasks::new();
            let valid = valid_calls(CALLS_PER_WORD + calls);
            coding.split(&[state; LEAF_WORDS], &valid, &mut split);
            assert!(split.once[8..].iter().all(|&byte| byte == 0));
            let second = |bytes: &[u8]| {
                u32::from_le_bytes(bytes[4..8].try_into().expect("four groups a word"))
            };
            let (once, twice) = (second(&split.once), second(&split.twice));
            let mut listed = Vec::new();
            split.note_missing(3, &mut listed);
            let missing = listed
                .iter()
                .filter(|&&(row, member)| member == 3 && row >= 32)
                .fold(0u32, |plane, &(row, _)| plane | 1 << (row - 32));
            for call in 0..CALLS_PER_WORD {
                let code = (state >> (2 * call)) & 0b11;
                let bit = |plane: u32| f64::from((plane >> call) & 1);
                if call >= calls {
                    assert_eq!(bit(once) + bit(twice) + bit(missing), 0.0);
                    continue;
                }
                assert_eq!(bit(missing) == 1.0, code == 1);
                let dosage = bit(once) + bit(twice) + bit(missing) * coding.mean;
                let z = coding.base + coding.step * dosage;
                assert!((z - values[code as usize]).abs() < 1.0e-15);
            }
        }
        let transposed = transpose_bits(state);
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!((state >> (8 * r + c)) & 1, (transposed >> (8 * c + r)) & 1);
            }
        }
    }
}

/// A subset's calls, packed again, are the calls of its rows in order.
#[test]
fn selected_words_hold_the_retained_calls_in_order() {
    const PHYSICAL: usize = 5_000;
    let mut state = 7u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let bytes: Vec<u8> = (0..PHYSICAL.div_ceil(4)).map(|_| draw() as u8).collect();
    for keep_of_16 in [1u64, 9, 15, 16] {
        let selection: Vec<usize> = (0..PHYSICAL).filter(|_| draw() % 16 < keep_of_16).collect();
        let people = ChosenPeople::new(selection.clone(), bytes.len());
        let packed = HardCallPacked::new(&bytes, bytes.len(), 1).of_people(Some(&people));
        let values = [[0.0, 0.0, 1.0, 2.0]];
        let product = Product::new(&packed, &values, selection.len(), 1).expect("they are there");
        for (leaf, chosen) in selection.chunks(LEAF_ROWS).enumerate() {
            let mut words = [0u64; LEAF_WORDS];
            product.rows.words(&bytes, leaf, chosen.len(), &mut words);
            for (index, &physical) in chosen.iter().enumerate() {
                let word = words[index / CALLS_PER_WORD];
                assert_eq!(
                    (word >> (2 * (index % CALLS_PER_WORD))) & 0b11,
                    u64::from(bytes[physical / 4] >> (2 * (physical % 4))) & 0b11,
                    "leaf {leaf} row {index}"
                );
            }
        }
    }
}
