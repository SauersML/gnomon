use super::*;

#[test]
fn hard_call_pair_kernels_count_the_same_integers() {
    // 131 samples leave a partial last word, so padding bits are in play.
    // Complete markers skip the masking; every pairing of complete, sparsely
    // missing and mostly missing markers has to come out as counted one by one.
    const N_SAMPLES: usize = 131;
    let column = |seed: usize, missing_every: Option<usize>| -> Vec<f64> {
        (0..N_SAMPLES)
            .map(|sample| {
                if missing_every.is_some_and(|every| (sample * 7 + seed) % every == 0) {
                    f64::NAN
                } else {
                    ((sample * (seed + 3) + seed * seed) % 3) as f64
                }
            })
            .collect()
    };
    let planes: Vec<LdBitplanes> = [
        column(1, None),
        column(2, None),
        column(3, Some(11)),
        column(4, Some(5)),
        column(5, Some(2)),
    ]
    .iter()
    .map(|values| {
        let mut planes = LdBitplanes::default();
        assert!(planes.fill(values));
        planes
    })
    .collect();
    assert!(planes[1].is_complete(N_SAMPLES));
    assert!(!planes[2].is_complete(N_SAMPLES));

    let calls = |planes: &LdBitplanes, sample: usize| {
        let bit = |plane: &[u64]| ((plane[sample / 64] >> (sample % 64)) & 1) as f64;
        (
            bit(&planes.present),
            bit(&planes.het) + 2.0 * bit(&planes.alt),
        )
    };
    for (a, i) in planes.iter().enumerate() {
        for (b, j) in planes.iter().enumerate() {
            let mut counted = LdPairSums {
                count: 0.0,
                sum_i: 0.0,
                sum_j: 0.0,
                cross: 0.0,
            };
            for sample in 0..N_SAMPLES {
                let ((has_i, call_i), (has_j, call_j)) = (calls(i, sample), calls(j, sample));
                counted.count += has_i * has_j;
                counted.sum_i += call_i * has_j;
                counted.sum_j += call_j * has_i;
                counted.cross += call_i * call_j;
            }
            assert_eq!(
                hard_call_pair_sums(i, j, N_SAMPLES),
                counted,
                "markers {a} and {b}"
            );
        }
    }
}
