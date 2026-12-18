//! Exact AVX2 baseline for the same eight RGB8 buffers consumed by the AIE kernel.

use std::arch::x86_64::*;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const FRAMES: usize = 8;
const CHANNELS: usize = 1280 * 720 * 3;
const PAIRS: usize = FRAMES * (FRAMES - 1) / 2;

#[target_feature(enable = "avx2")]
unsafe fn squared_error(a: &[u8], b: &[u8]) -> u64 {
    let mut total = 0;
    for (a, b) in a.chunks(128 * 1024).zip(b.chunks(128 * 1024)) {
        let mut sums = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();
        let (aa, bb) = (a.chunks_exact(32), b.chunks_exact(32));
        let (tail_a, tail_b) = (aa.remainder(), bb.remainder());
        for (x, y) in aa.zip(bb) {
            // SAFETY: Each slice has exactly 32 readable bytes. Unaligned loads are used.
            let (x, y) = unsafe {
                (_mm256_loadu_si256(x.as_ptr().cast()), _mm256_loadu_si256(y.as_ptr().cast()))
            };
            let diff = _mm256_or_si256(_mm256_subs_epu8(x, y), _mm256_subs_epu8(y, x));
            let lo = _mm256_unpacklo_epi8(diff, zero);
            let hi = _mm256_unpackhi_epi8(diff, zero);
            // At most 4 * 255^2 per lane per iteration, times 4096 iterations,
            // so the 32-bit lane remains below INT32_MAX.
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(lo, lo));
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(hi, hi));
        }
        let mut lanes = [0i32; 8];
        // SAFETY: The unaligned store covers exactly the size of lanes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums) };
        total += lanes.into_iter().map(|value| value as u64).sum::<u64>();
        total += tail_a.iter().zip(tail_b).map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2)).sum::<u64>();
    }
    total
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !is_x86_feature_detected!("avx2") {
        return Err("this baseline requires AVX2".into());
    }
    let folder = std::env::args_os().nth(1).ok_or("expected an RGB8 fixture directory")?;
    let folder = Path::new(&folder);
    let mut timings = Vec::new();
    for i in 0..6 {
        let input = std::fs::read(folder.join(format!("{i}.rgb")))?;
        let oracle = std::fs::read(folder.join(format!("{i}.scores")))?;
        assert_eq!(input.len(), FRAMES * CHANNELS);
        assert_eq!(oracle.len(), PAIRS * 8);
        let mut scores = [0; PAIRS];
        let start = Instant::now();
        let pixels = black_box(&input);
        let mut pair = 0;
        for left in 1..FRAMES {
            for right in 0..left {
                let a = &pixels[left * CHANNELS..(left + 1) * CHANNELS];
                let b = &pixels[right * CHANNELS..(right + 1) * CHANNELS];
                // SAFETY: Feature detection above enables AVX2 and both inputs have the same size.
                scores[pair] = unsafe { squared_error(a, b) };
                pair += 1;
            }
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000_f64;
        for (pair, expected) in oracle.chunks_exact(8).enumerate() {
            assert_eq!(scores[pair], u64::from_le_bytes(expected.try_into()?), "frame set {i}, pair {pair}");
        }
        if i > 0 {
            timings.push(elapsed);
        }
    }
    timings.sort_by(f64::total_cmp);
    println!("sets=5 p50_ms={:.4} p95_ms={:.4}", timings[2], timings[4]);
    Ok(())
}
