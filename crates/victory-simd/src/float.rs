//! Float kernels of the DSP convolution, eight lanes at a time.
//!
//! The convolution (`victory-hle`'s `dsp::convolve`) keeps spectra as
//! separate real and imaginary arrays, which is what makes eight bins one
//! vector without any shuffling. Three loops of it are here:
//! [`FloatKernels::complex_mac`] (the sum of X·H over the partitions),
//! [`FloatKernels::butterflies`] (one radix-2 FFT stage's butterflies of
//! one group, run where a group holds at least a vector of them) and
//! [`FloatKernels::scale`] (the output's gain).
//!
//! Without `VICTORY_SIMD_FMA=1` every lane does the reference's multiplies,
//! adds and subtracts in the reference's order, and Rust does not contract
//! them: results are the same to the bit, NaN and infinity included. With
//! it, `complex_mac` rounds once per multiply-add instead of twice; the
//! difference is bounded by a few units in the last place of each term.

use std::sync::OnceLock;

use crate::dispatch::{Subsystem, config};

/// `y += x * h` over complex numbers held as real and imaginary arrays.
pub type ComplexMac = fn(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]);

/// One group's radix-2 butterflies: with `b' = b * w`, `a, b <- a + b', a - b'`.
pub type Butterflies = fn(ar: &mut [f32], ai: &mut [f32], br: &mut [f32], bi: &mut [f32], wr: &[f32], wi: &[f32]);

/// `out = input * factor`.
pub type Scale = fn(out: &mut [f32], input: &[f32], factor: f32);

/// The float kernels chosen for this process. Every slice of a call must
/// be of one length (the kernels panic otherwise, as indexing would).
#[derive(Clone, Copy)]
pub struct FloatKernels {
    pub complex_mac: ComplexMac,
    pub butterflies: Butterflies,
    pub scale: Scale,
    /// Whether these are the vector kernels (so a caller can skip work only they need).
    pub vector: bool,
}

/// The kernels `VICTORY_SIMD`, `VICTORY_SIMD_AUDIO` and `VICTORY_SIMD_FMA` choose.
pub fn float_kernels() -> FloatKernels {
    static KERNELS: OnceLock<FloatKernels> = OnceLock::new();
    *KERNELS.get_or_init(|| {
        let config = config();
        if !config.enabled(Subsystem::Audio) {
            return SCALAR;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let mut kernels = AVX;
            if config.fma {
                kernels.complex_mac = avx::complex_mac_fma;
            }
            if config.verify {
                kernels = verified(config.fma);
            }
            kernels
        }
        #[cfg(not(target_arch = "x86_64"))]
        SCALAR
    })
}

/// The references.
pub const SCALAR: FloatKernels =
    FloatKernels { complex_mac: scalar::complex_mac, butterflies: scalar::butterflies, scale: scalar::scale, vector: false };

#[cfg(target_arch = "x86_64")]
const AVX: FloatKernels = FloatKernels { complex_mac: avx::complex_mac, butterflies: avx::butterflies, scale: avx::scale, vector: true };

/// The vector kernels where this processor has them (`fma` with the fused
/// multiply-accumulate where it has FMA too), for differential tests.
#[doc(hidden)]
pub fn vector_kernels(fma: bool) -> Option<FloatKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        let cpu = crate::cpu();
        if cpu.avx && (!fma || cpu.fma) {
            let mut kernels = AVX;
            if fma {
                kernels.complex_mac = avx::complex_mac_fma;
            }
            return Some(kernels);
        }
    }
    let _ = fma;
    None
}

/// `VICTORY_SIMD_VERIFY`: each vector kernel run beside its reference on
/// copies of the same inputs, with a warning (once) where they differ.
/// The vector kernel's result is the one kept. Allocates; a test run's.
#[cfg(target_arch = "x86_64")]
fn verified(fma: bool) -> FloatKernels {
    FloatKernels {
        complex_mac: if fma {
            |yr, yi, xr, xi, hr, hi| {
                let (mut wr, mut wi) = (yr.to_vec(), yi.to_vec());
                scalar::complex_mac(&mut wr, &mut wi, xr, xi, hr, hi);
                avx::complex_mac_fma(yr, yi, xr, xi, hr, hi);
                // Fused results differ in the last bits; only a gross difference is one.
                let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x - y).abs() <= 1e-4 * x.abs().max(y.abs()).max(1.0));
                differs("complex_mac (fma)", !(near(yr, &wr) && near(yi, &wi)));
            }
        } else {
            |yr, yi, xr, xi, hr, hi| {
                let (mut wr, mut wi) = (yr.to_vec(), yi.to_vec());
                scalar::complex_mac(&mut wr, &mut wi, xr, xi, hr, hi);
                avx::complex_mac(yr, yi, xr, xi, hr, hi);
                differs("complex_mac", !same_bits(yr, &wr) || !same_bits(yi, &wi));
            }
        },
        butterflies: |ar, ai, br, bi, wr, wi| {
            let (mut war, mut wai, mut wbr, mut wbi) = (ar.to_vec(), ai.to_vec(), br.to_vec(), bi.to_vec());
            scalar::butterflies(&mut war, &mut wai, &mut wbr, &mut wbi, wr, wi);
            avx::butterflies(ar, ai, br, bi, wr, wi);
            differs("butterflies", !same_bits(ar, &war) || !same_bits(ai, &wai) || !same_bits(br, &wbr) || !same_bits(bi, &wbi));
        },
        scale: |out, input, factor| {
            let mut want = out.to_vec();
            scalar::scale(&mut want, input, factor);
            avx::scale(out, input, factor);
            differs("scale", !same_bits(out, &want));
        },
        vector: true,
    }
}

#[cfg(target_arch = "x86_64")]
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(target_arch = "x86_64")]
fn differs(kernel: &'static str, differs: bool) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if differs && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(kernel, "VICTORY_SIMD_VERIFY: the vector kernel differs from the reference");
    }
}

/// The references: the loops as the convolution wrote them.
pub mod scalar {
    pub fn complex_mac(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
        let n = yr.len();
        assert!(yi.len() == n && xr.len() == n && xi.len() == n && hr.len() == n && hi.len() == n);
        for bin in 0..n {
            yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
            yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
        }
    }

    pub fn butterflies(ar: &mut [f32], ai: &mut [f32], br: &mut [f32], bi: &mut [f32], wr: &[f32], wi: &[f32]) {
        let n = ar.len();
        assert!(ai.len() == n && br.len() == n && bi.len() == n && wr.len() == n && wi.len() == n);
        for k in 0..n {
            let (tr, ti) = (br[k] * wr[k] - bi[k] * wi[k], br[k] * wi[k] + bi[k] * wr[k]);
            br[k] = ar[k] - tr;
            bi[k] = ai[k] - ti;
            ar[k] += tr;
            ai[k] += ti;
        }
    }

    pub fn scale(out: &mut [f32], input: &[f32], factor: f32) {
        assert_eq!(out.len(), input.len());
        for (o, &v) in out.iter_mut().zip(input) {
            *o = v * factor;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    const LANES: usize = 8;

    /// # Safety
    /// AVX; every slice `n` long.
    #[target_feature(enable = "avx")]
    unsafe fn complex_mac_avx(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32], n: usize) {
        let whole = n / LANES * LANES;
        let mut k = 0;
        while k < whole {
            // SAFETY: eight lanes from `k`, inside every slice (`k + 8 <= n`).
            unsafe {
                let (vxr, vxi) = (_mm256_loadu_ps(xr.as_ptr().add(k)), _mm256_loadu_ps(xi.as_ptr().add(k)));
                let (vhr, vhi) = (_mm256_loadu_ps(hr.as_ptr().add(k)), _mm256_loadu_ps(hi.as_ptr().add(k)));
                let re = _mm256_sub_ps(_mm256_mul_ps(vxr, vhr), _mm256_mul_ps(vxi, vhi));
                let im = _mm256_add_ps(_mm256_mul_ps(vxr, vhi), _mm256_mul_ps(vxi, vhr));
                _mm256_storeu_ps(yr.as_mut_ptr().add(k), _mm256_add_ps(_mm256_loadu_ps(yr.as_ptr().add(k)), re));
                _mm256_storeu_ps(yi.as_mut_ptr().add(k), _mm256_add_ps(_mm256_loadu_ps(yi.as_ptr().add(k)), im));
            }
            k += LANES;
        }
        super::scalar::complex_mac(&mut yr[whole..n], &mut yi[whole..n], &xr[whole..n], &xi[whole..n], &hr[whole..n], &hi[whole..n]);
    }

    /// # Safety
    /// AVX and FMA; every slice `n` long.
    #[target_feature(enable = "avx,fma")]
    unsafe fn complex_mac_fused(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32], n: usize) {
        let whole = n / LANES * LANES;
        let mut k = 0;
        while k < whole {
            // SAFETY: as in `complex_mac_avx`.
            unsafe {
                let (vxr, vxi) = (_mm256_loadu_ps(xr.as_ptr().add(k)), _mm256_loadu_ps(xi.as_ptr().add(k)));
                let (vhr, vhi) = (_mm256_loadu_ps(hr.as_ptr().add(k)), _mm256_loadu_ps(hi.as_ptr().add(k)));
                let re = _mm256_fmsub_ps(vxr, vhr, _mm256_mul_ps(vxi, vhi));
                let im = _mm256_fmadd_ps(vxr, vhi, _mm256_mul_ps(vxi, vhr));
                _mm256_storeu_ps(yr.as_mut_ptr().add(k), _mm256_add_ps(_mm256_loadu_ps(yr.as_ptr().add(k)), re));
                _mm256_storeu_ps(yi.as_mut_ptr().add(k), _mm256_add_ps(_mm256_loadu_ps(yi.as_ptr().add(k)), im));
            }
            k += LANES;
        }
        super::scalar::complex_mac(&mut yr[whole..n], &mut yi[whole..n], &xr[whole..n], &xi[whole..n], &hr[whole..n], &hi[whole..n]);
    }

    /// # Safety
    /// AVX; every slice `n` long.
    #[target_feature(enable = "avx")]
    unsafe fn butterflies_avx(ar: &mut [f32], ai: &mut [f32], br: &mut [f32], bi: &mut [f32], wr: &[f32], wi: &[f32], n: usize) {
        let whole = n / LANES * LANES;
        let mut k = 0;
        while k < whole {
            // SAFETY: eight lanes from `k`, inside every slice.
            unsafe {
                let (vbr, vbi) = (_mm256_loadu_ps(br.as_ptr().add(k)), _mm256_loadu_ps(bi.as_ptr().add(k)));
                let (vwr, vwi) = (_mm256_loadu_ps(wr.as_ptr().add(k)), _mm256_loadu_ps(wi.as_ptr().add(k)));
                let tr = _mm256_sub_ps(_mm256_mul_ps(vbr, vwr), _mm256_mul_ps(vbi, vwi));
                let ti = _mm256_add_ps(_mm256_mul_ps(vbr, vwi), _mm256_mul_ps(vbi, vwr));
                let (var, vai) = (_mm256_loadu_ps(ar.as_ptr().add(k)), _mm256_loadu_ps(ai.as_ptr().add(k)));
                _mm256_storeu_ps(br.as_mut_ptr().add(k), _mm256_sub_ps(var, tr));
                _mm256_storeu_ps(bi.as_mut_ptr().add(k), _mm256_sub_ps(vai, ti));
                _mm256_storeu_ps(ar.as_mut_ptr().add(k), _mm256_add_ps(var, tr));
                _mm256_storeu_ps(ai.as_mut_ptr().add(k), _mm256_add_ps(vai, ti));
            }
            k += LANES;
        }
        super::scalar::butterflies(&mut ar[whole..n], &mut ai[whole..n], &mut br[whole..n], &mut bi[whole..n], &wr[whole..n], &wi[whole..n]);
    }

    /// # Safety
    /// AVX; both slices `n` long.
    #[target_feature(enable = "avx")]
    unsafe fn scale_avx(out: &mut [f32], input: &[f32], factor: f32, n: usize) {
        let whole = n / LANES * LANES;
        let f = _mm256_set1_ps(factor);
        let mut k = 0;
        while k < whole {
            // SAFETY: eight lanes from `k`, inside both.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(k), _mm256_mul_ps(_mm256_loadu_ps(input.as_ptr().add(k)), f)) };
            k += LANES;
        }
        super::scalar::scale(&mut out[whole..n], &input[whole..n], factor);
    }

    pub(super) fn complex_mac(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
        let n = yr.len();
        assert!(yi.len() == n && xr.len() == n && xi.len() == n && hr.len() == n && hi.len() == n);
        // SAFETY: chosen only where the processor has AVX; the lengths are checked.
        unsafe { complex_mac_avx(yr, yi, xr, xi, hr, hi, n) }
    }

    pub(super) fn complex_mac_fma(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
        let n = yr.len();
        assert!(yi.len() == n && xr.len() == n && xi.len() == n && hr.len() == n && hi.len() == n);
        // SAFETY: chosen only where the processor has AVX and FMA; the lengths are checked.
        unsafe { complex_mac_fused(yr, yi, xr, xi, hr, hi, n) }
    }

    pub(super) fn butterflies(ar: &mut [f32], ai: &mut [f32], br: &mut [f32], bi: &mut [f32], wr: &[f32], wi: &[f32]) {
        let n = ar.len();
        assert!(ai.len() == n && br.len() == n && bi.len() == n && wr.len() == n && wi.len() == n);
        // SAFETY: as `complex_mac`'s.
        unsafe { butterflies_avx(ar, ai, br, bi, wr, wi, n) }
    }

    pub(super) fn scale(out: &mut [f32], input: &[f32], factor: f32) {
        let n = out.len();
        assert_eq!(input.len(), n);
        // SAFETY: as `complex_mac`'s.
        unsafe { scale_avx(out, input, factor, n) }
    }
}
