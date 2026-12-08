//! The vector float kernels against their references: bit for bit without
//! FMA (special values included), within a bound with it.

use victory_simd::float::{FloatKernels, SCALAR, vector_kernels};

fn floats(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
        })
        .collect()
}

/// Values the arithmetic must carry through exactly as the reference does.
fn specials(n: usize) -> Vec<f32> {
    let all = [0.0, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, f32::MIN_POSITIVE / 4.0, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-30, -3.5];
    (0..n).map(|i| all[(i * 7 + i / 3) % all.len()]).collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn mac(k: &FloatKernels, inputs: &[Vec<f32>; 6]) -> (Vec<f32>, Vec<f32>) {
    let (mut yr, mut yi) = (inputs[0].clone(), inputs[1].clone());
    (k.complex_mac)(&mut yr, &mut yi, &inputs[2], &inputs[3], &inputs[4], &inputs[5]);
    (yr, yi)
}

fn inputs(seed: u64, n: usize, special: bool) -> [Vec<f32>; 6] {
    std::array::from_fn(|i| if special && i % 2 == 1 { specials(n + i)[i..].to_vec() } else { floats(seed * 6 + i as u64, n) })
}

#[test]
fn complex_mac_is_the_reference_to_the_bit_at_every_length() {
    let Some(k) = vector_kernels(false) else { return };
    for n in 0..70 {
        for special in [false, true] {
            let inputs = inputs(n as u64, n, special);
            let (gr, gi) = mac(&k, &inputs);
            let (wr, wi) = mac(&SCALAR, &inputs);
            assert!(same_bits(&gr, &wr) && same_bits(&gi, &wi), "n = {n}, special = {special}");
        }
    }
}

#[test]
fn complex_mac_with_fma_stays_within_a_few_ulps_of_the_reference() {
    let Some(k) = vector_kernels(true) else { return };
    for n in [0, 1, 7, 8, 9, 1024, 1031] {
        let inputs = inputs(n as u64 + 99, n, false);
        let (gr, gi) = mac(&k, &inputs);
        let (wr, wi) = mac(&SCALAR, &inputs);
        for (g, w) in gr.iter().chain(&gi).zip(wr.iter().chain(&wi)) {
            // Terms are below 64 in size: two roundings of one differ by little.
            assert!((g - w).abs() <= 64.0 * f32::EPSILON * 4.0, "{g} vs {w}");
        }
    }
}

#[test]
fn butterflies_are_the_reference_to_the_bit_at_every_length() {
    let Some(k) = vector_kernels(false) else { return };
    for n in 0..70 {
        for special in [false, true] {
            let i = inputs(n as u64 + 7, n, special);
            let run = |k: &FloatKernels| {
                let (mut ar, mut ai, mut br, mut bi) = (i[0].clone(), i[1].clone(), i[2].clone(), i[3].clone());
                (k.butterflies)(&mut ar, &mut ai, &mut br, &mut bi, &i[4], &i[5]);
                [ar, ai, br, bi]
            };
            let (got, want) = (run(&k), run(&SCALAR));
            for (g, w) in got.iter().zip(&want) {
                assert!(same_bits(g, w), "n = {n}, special = {special}");
            }
        }
    }
}

#[test]
fn scale_is_the_reference_to_the_bit_at_every_length() {
    let Some(k) = vector_kernels(false) else { return };
    for n in 0..70 {
        for input in [floats(n as u64, n), specials(n)] {
            for factor in [1.0, 0.5 / 2048.0, -3.0, 0.0, f32::INFINITY] {
                let (mut got, mut want) = (vec![9.0; n], vec![9.0; n]);
                (k.scale)(&mut got, &input, factor);
                (SCALAR.scale)(&mut want, &input, factor);
                assert!(same_bits(&got, &want), "n = {n}, factor = {factor}");
            }
        }
    }
}

#[test]
#[should_panic]
fn slices_of_different_lengths_are_refused() {
    let k = vector_kernels(false).unwrap_or(SCALAR);
    let (mut yr, mut yi) = (vec![0.0; 9], vec![0.0; 9]);
    (k.complex_mac)(&mut yr, &mut yi, &[0.0; 9], &[0.0; 9], &[0.0; 9], &[0.0; 8]);
}
