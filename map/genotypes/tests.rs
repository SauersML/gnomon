use super::*;
use crate::map::store::pack_calls;
use crate::map::testing::silent;

#[test]
fn packed_hard_call_counts_match_decoded_values_for_every_tail() {
    let pattern = [0.0, 1.0, 2.0, f64::NAN, 2.0, 0.0, f64::NAN, 1.0, 2.0];
    let values: Vec<f64> = pattern.into_iter().cycle().take(70).collect();

    // Calls come 4 to a byte and 32 to a word.
    for n_samples in (0..=9usize).chain([31, 32, 33, 63, 64, 65, 70]) {
        let mut packed = vec![0u8; n_samples.div_ceil(4)];
        assert!(pack_calls(&mut packed, &values[..n_samples]));
        let everyone = HardCallPacked::new(&packed, packed.len(), 1);
        assert_eq!(
            everyone.sample_missing_counts(n_samples, &silent()),
            Some(
                values[..n_samples]
                    .iter()
                    .map(|value| usize::from(value.is_nan()))
                    .collect()
            )
        );

        let sums = |people: &[usize]| {
            let calls = people.iter().map(|&person| values[person]);
            let calls: Vec<f64> = calls.filter(|call| call.is_finite()).collect();
            let squares = calls.iter().map(|call| call * call);
            (calls.iter().sum::<f64>(), squares.sum::<f64>(), calls.len())
        };
        let all: Vec<usize> = (0..n_samples).collect();
        assert_eq!(everyone.moments(0, n_samples), Some(sums(&all)));

        let some = (0..n_samples).filter(|person| person % 3 != 1).collect();
        let people = ChosenPeople::new(some, packed.len());
        let theirs = everyone.of_people(Some(&people)).moments(0, n_samples);
        assert_eq!(theirs, Some(sums(people.numbers())));
    }
}

#[test]
fn packed_sample_missing_counts_match_selected_logical_rows() {
    const SAMPLES: usize = 7;
    const VARIANTS: usize = 4;
    let data = vec![
        f64::NAN,
        0.0,
        1.0,
        2.0,
        f64::NAN,
        0.0,
        2.0,
        0.0,
        f64::NAN,
        1.0,
        f64::NAN,
        2.0,
        0.0,
        2.0,
        0.0,
        1.0,
        2.0,
        0.0,
        1.0,
        2.0,
        0.0,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ];
    let bytes_per_variant = SAMPLES.div_ceil(4);
    let mut bytes = vec![0u8; bytes_per_variant * VARIANTS];
    for variant in 0..VARIANTS {
        let source = &data[variant * SAMPLES..(variant + 1) * SAMPLES];
        let packed = &mut bytes[variant * bytes_per_variant..(variant + 1) * bytes_per_variant];
        assert!(pack_calls(packed, source));
    }

    let packed = HardCallPacked::new(&bytes, bytes_per_variant, VARIANTS);
    assert_eq!(
        packed.sample_missing_counts(SAMPLES, &silent()),
        Some(vec![2, 2, 1, 2, 2, 1, 1]),
        "the padded tail lane must not become a sample"
    );

    let people = ChosenPeople::new(vec![0, 3, 5], bytes_per_variant);
    let selected = packed.of_people(Some(&people));
    assert_eq!(
        selected.sample_missing_counts(3, &silent()),
        Some(vec![2, 2, 1])
    );
}
