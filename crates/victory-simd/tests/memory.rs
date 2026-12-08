//! The vector byte scans against their references: every length up to a
//! few vectors, every unaligned start, a difference at every position.

use victory_simd::memory::{ByteKernels, SCALAR, vector_kernels};

/// A small deterministic generator (no randomness crates in the workspace).
fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u8
        })
        .collect()
}

fn agree(k: &ByteKernels, a: &[u8], b: &[u8]) {
    assert_eq!((k.common_prefix)(a, b), (SCALAR.common_prefix)(a, b), "common_prefix of {} and {} bytes", a.len(), b.len());
    assert_eq!((k.differing_prefix)(a, b), (SCALAR.differing_prefix)(a, b), "differing_prefix of {} and {} bytes", a.len(), b.len());
}

#[test]
fn equal_buffers_are_equal_to_the_end_at_every_length_and_start() {
    let Some(k) = vector_kernels() else { return };
    let base = bytes(1, 600);
    for start in 0..33 {
        for n in 0..=(600 - start - 1).min(300) {
            let a = &base[start..start + n];
            let b = base[start..start + n].to_vec();
            assert_eq!((k.common_prefix)(a, &b), n);
            assert_eq!((k.differing_prefix)(a, &b), 0);
            agree(&k, a, &b);
        }
    }
}

#[test]
fn one_difference_is_found_at_every_position() {
    let Some(k) = vector_kernels() else { return };
    let a = bytes(2, 520);
    for start in [0, 1, 7, 31] {
        let a = &a[start..];
        for at in 0..a.len() {
            let mut b = a.to_vec();
            b[at] ^= 0x80;
            assert_eq!((k.common_prefix)(a, &b), at);
            agree(&k, a, &b);
        }
    }
}

#[test]
fn a_differing_stretch_ends_at_the_first_equal_byte() {
    let Some(k) = vector_kernels() else { return };
    let a = bytes(3, 300);
    for end in 0..a.len() {
        // All different up to `end`, then equal.
        let b: Vec<u8> = a.iter().enumerate().map(|(i, &x)| if i < end { !x } else { x }).collect();
        assert_eq!((k.differing_prefix)(&a, &b), end);
        agree(&k, &a, &b);
    }
}

#[test]
fn slices_of_different_lengths_stop_at_the_shorter() {
    let Some(k) = vector_kernels() else { return };
    let a = bytes(4, 200);
    for n in [0, 1, 31, 32, 33, 127, 128, 129, 199] {
        agree(&k, &a, &a[..n]);
        agree(&k, &a[..n], &a);
        let not: Vec<u8> = a.iter().map(|x| !x).collect();
        agree(&k, &a[..n], &not);
    }
}

#[test]
fn random_pairs_agree_with_the_reference() {
    let Some(k) = vector_kernels() else { return };
    for seed in 0..200 {
        let n = (seed as usize * 37) % 700;
        let a = bytes(seed, n);
        // Mostly equal, with a few differing bytes and stretches.
        let mut b = a.clone();
        let noise = bytes(seed + 1000, n);
        for i in 0..n {
            if noise[i] < 6 {
                b[i] ^= 1;
            }
        }
        let mut at = 0;
        while at < n {
            agree(&k, &a[at..], &b[at..]);
            at += 1 + (noise[at] as usize % 41);
        }
    }
}

/// Scan rates, scalar against vector, on the two shapes `changed_runs`
/// meets: a 64 KiB page run that did not change (one `common_prefix` over
/// all of it), and one rewritten throughout (one `differing_prefix`). The
/// median of 15 rounds. Run with
/// `cargo test --release -p victory-simd --test memory scan_rate -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn scan_rate_scalar_against_vector() {
    let Some(vector) = vector_kernels() else { return };
    const LEN: usize = 64 << 10;
    const PASSES: usize = 2000;
    let a = bytes(1, LEN);
    let same = a.clone();
    let other: Vec<u8> = a.iter().map(|&x| !x).collect();
    let rate = |scan: fn(&[u8], &[u8]) -> usize, b: &[u8]| {
        let mut rounds: Vec<f64> = (0..15)
            .map(|_| {
                let start = std::time::Instant::now();
                for _ in 0..PASSES {
                    std::hint::black_box(scan(std::hint::black_box(&a), std::hint::black_box(b)));
                }
                (LEN * PASSES) as f64 / start.elapsed().as_secs_f64() / 1e9
            })
            .collect();
        rounds.sort_by(f64::total_cmp);
        rounds[rounds.len() / 2]
    };
    for (name, scalar, vector, b) in [
        ("common_prefix, unchanged", SCALAR.common_prefix, vector.common_prefix, &same),
        ("differing_prefix, rewritten", SCALAR.differing_prefix, vector.differing_prefix, &other),
    ] {
        let (before, after) = (rate(scalar, b), rate(vector, b));
        println!("{name:<28}: scalar {before:6.2} GB/s, vector {after:6.2} GB/s ({:.1}x)", after / before);
    }
}
