//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.
//!
//! The per-bin multiply-accumulate, the FFT stages with eight or more
//! butterflies to a group and the output's scaling run on
//! `victory-simd`'s float kernels (`VICTORY_SIMD_AUDIO=0`: the scalar
//! loops). They do the same arithmetic in the same order per bin, so the
//! output is the same to the bit unless `VICTORY_SIMD_FMA=1`.

const N: usize = 2048;
const B: usize = 1024;
const TRAILER: u32 = 0xFFFF_ACE1;

use victory_simd::float::FloatKernels;

/// The fewest butterflies in a group that go to the vector kernel: one vector's.
const WIDE_STAGE: usize = 8;

/// A complex radix-2 FFT of 2048 points.
struct Fft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
    /// Each stage's twiddles in a row (`cos[k * step]` for k below the
    /// stage's half, the stage of half `h` from `h - 1` on), and the sines
    /// times the forward and the inverse sign: what the vector kernel loads.
    stage_cos: Vec<f32>,
    stage_sin: [Vec<f32>; 2],
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let rev = (0..N).map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16).collect();
        let (cos, sin) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (cos, sin);
        let mut stage_cos = vec![0f32; N - 1];
        let mut stage_sin = [vec![0f32; N - 1], vec![0f32; N - 1]];
        let mut half = 1;
        while half < N {
            let step = N / (2 * half);
            for k in 0..half {
                stage_cos[half - 1 + k] = cos[k * step];
                stage_sin[0][half - 1 + k] = sin[k * step];
                stage_sin[1][half - 1 + k] = -sin[k * step];
            }
            half *= 2;
        }
        Fft { cos, sin, rev, stage_cos, stage_sin }
    })
}

impl Fft {
    /// In place; `inverse` flips the sign of the exponent and does not scale.
    #[cfg(test)]
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        self.run_with(re, im, inverse, victory_simd::float::float_kernels());
    }

    fn run_with(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool, kernels: FloatKernels) {
        for i in 0..N {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= N {
            let half = len / 2;
            let step = N / len;
            if kernels.vector && half >= WIDE_STAGE {
                let (wr, wi) = (&self.stage_cos[half - 1..len - 1], &self.stage_sin[usize::from(inverse)][half - 1..len - 1]);
                for start in (0..N).step_by(len) {
                    let (ar, br) = re[start..start + len].split_at_mut(half);
                    let (ai, bi) = im[start..start + len].split_at_mut(half);
                    (kernels.butterflies)(ar, ai, br, bi, wr, wi);
                }
                len *= 2;
                continue;
            }
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Self {
            h_re,
            h_im,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            head: 0,
            quiet: usize::MAX,
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        self.process_with(input, output, gain, victory_simd::float::float_kernels());
    }

    fn process_with(&mut self, input: &[f32], output: &mut [f32], gain: f32, kernels: FloatKernels) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        if silent {
            self.x_re[slot..slot + B].fill(0.0);
            self.x_im[slot..slot + B].fill(0.0);
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            let mut re = [0f32; N];
            let mut im = [0f32; N];
            for (r, &v) in re.iter_mut().zip(input) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            fft().run_with(&mut re, &mut im, false, kernels);
            self.x_re[slot..slot + B].copy_from_slice(&re[..B]);
            self.x_im[slot..slot + B].copy_from_slice(&im[..B]);
        }
        // sum over k of X[t-k] * H[k]
        let mut yr = [0f32; N];
        let mut yi = [0f32; N];
        for k in 0..self.parts {
            let x = ((self.head + self.parts - k) % self.parts) * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            (kernels.complex_mac)(&mut yr[..B], &mut yi[..B], xr, xi, hr, hi);
        }
        // the spectrum of a real signal: the upper half mirrors the lower (Nyquist bin stays 0)
        for bin in 1..B {
            yr[N - bin] = yr[bin];
            yi[N - bin] = -yi[bin];
        }
        yi[0] = 0.0;
        fft().run_with(&mut yr, &mut yi, true, kernels);
        let scale = gain / N as f32;
        let n = output.len().min(B);
        (kernels.scale)(&mut output[..n], &yr[B..B + n], scale);
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn the_vector_kernels_give_the_scalar_output_to_the_bit() {
        let Some(vector) = victory_simd::float::vector_kernels(false) else { return };
        let scalar = victory_simd::float::SCALAR;
        // Both FFT directions on their own, with values the arithmetic must carry exactly.
        for inverse in [false, true] {
            let mut re: [f32; N] = std::array::from_fn(|i| ((i * 7919 % 257) as f32 - 128.0) / 37.0);
            let mut im: [f32; N] = std::array::from_fn(|i| if i % 97 == 3 { f32::MIN_POSITIVE / 8.0 } else { (i % 13) as f32 * 0.25 });
            let (mut re2, mut im2) = (re, im);
            fft().run_with(&mut re, &mut im, inverse, scalar);
            fft().run_with(&mut re2, &mut im2, inverse, vector);
            assert!(re.iter().zip(&re2).chain(im.iter().zip(&im2)).all(|(a, b)| a.to_bits() == b.to_bits()), "inverse {inverse}");
        }
        // The convolution over several blocks, silence and non-finite input included.
        let ir: Vec<f32> = (0..3100).map(|i| ((i * 53 % 89) as f32 - 44.0) / 300.0).collect();
        let (mut a, mut b) = (Convolver::new(&layout(&ir)).unwrap(), Convolver::new(&layout(&ir)).unwrap());
        for block in 0..8 {
            let input: Vec<f32> = (0..B)
                .map(|i| match block {
                    2 => 0.0,
                    5 if i == 17 => f32::NAN,
                    _ => ((i * 31 + block * 7) % 61) as f32 / 30.0 - 1.0,
                })
                .collect();
            let (mut out_a, mut out_b) = (vec![0f32; B], vec![0f32; B]);
            a.process_with(&input, &mut out_a, 0.75, scalar);
            b.process_with(&input, &mut out_b, 0.75, vector);
            assert!(out_a.iter().zip(&out_b).all(|(x, y)| x.to_bits() == y.to_bits()), "block {block}");
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// One block's time, scalar kernels against vector ones, for responses
    /// of the sizes the title's were seen at. The median of 15 rounds of
    /// 400 blocks each; noise input, so the silent-ring shortcut never fires.
    /// Run with `cargo test --release -p victory-hle --lib block_time -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn block_time_scalar_against_vector() {
        let Some(vector) = victory_simd::float::vector_kernels(false) else { return };
        let scalar = victory_simd::float::SCALAR;
        let mut seed = 0x2545_f491u32;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        let input: Vec<f32> = (0..B * 16).map(|_| noise()).collect();
        for samples in [B / 2, 45 * B, 186 * B] {
            let ir: Vec<f32> = (0..samples).map(|_| noise() * 0.01).collect();
            let time = |kernels: FloatKernels| {
                let mut c = Convolver::new(&layout(&ir)).unwrap();
                let mut out = vec![0f32; B];
                let mut rounds: Vec<f64> = (0..15)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        for i in 0..400 {
                            let at = (i % 16) * B;
                            c.process_with(std::hint::black_box(&input[at..at + B]), &mut out, 0.75, kernels);
                        }
                        std::hint::black_box(&out);
                        start.elapsed().as_secs_f64() * 1e6 / 400.0
                    })
                    .collect();
                rounds.sort_by(f64::total_cmp);
                (c.parts, rounds[rounds.len() / 2])
            };
            let (parts, before) = time(scalar);
            let (_, after) = time(vector);
            println!("{parts:>3} response blocks: scalar {before:6.1} us, vector {after:6.1} us a block ({:.2}x)", before / after);
        }
    }
}
