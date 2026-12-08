//! Byte comparison of owned buffers.
//!
//! [`ByteKernels::common_prefix`] and [`ByteKernels::differing_prefix`] are
//! the two scans a diff into runs is made of: how far two buffers stay
//! equal, then how far they stay different. `shadow::changed_runs` walked
//! both a byte (or eight) at a time over pages that hardly ever differ.
//! The vector scans compare 32 bytes an instruction, 128 a test while the
//! buffers stay equal, and find the first byte that ends a stretch from
//! the comparison mask, so the answer is the reference's to the byte.
//! Loads are unaligned and never pass the shorter slice's end; the rest
//! is done a byte at a time.

use std::sync::OnceLock;

use crate::dispatch::{Subsystem, config};

/// The comparison kernels chosen for this process.
#[derive(Clone, Copy)]
pub struct ByteKernels {
    /// How many bytes from the start `a` and `b` have equal (at most the shorter's length).
    pub common_prefix: fn(&[u8], &[u8]) -> usize,
    /// How many bytes from the start `a` and `b` have all different (at most the shorter's length).
    pub differing_prefix: fn(&[u8], &[u8]) -> usize,
    /// Whether these are the vector kernels (a caller keeps its own scalar loop otherwise).
    pub vector: bool,
}

/// The kernels `VICTORY_SIMD` and `VICTORY_SIMD_MEMORY` choose.
pub fn byte_kernels() -> ByteKernels {
    static KERNELS: OnceLock<ByteKernels> = OnceLock::new();
    *KERNELS.get_or_init(|| {
        let config = config();
        if !config.enabled(Subsystem::Memory) {
            return SCALAR;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if config.verify { VERIFIED } else { AVX2 }
        }
        #[cfg(not(target_arch = "x86_64"))]
        SCALAR
    })
}

/// The references.
pub const SCALAR: ByteKernels = ByteKernels { common_prefix: scalar::common_prefix, differing_prefix: scalar::differing_prefix, vector: false };

#[cfg(target_arch = "x86_64")]
const AVX2: ByteKernels = ByteKernels { common_prefix: avx2::common_prefix, differing_prefix: avx2::differing_prefix, vector: true };

#[cfg(target_arch = "x86_64")]
const VERIFIED: ByteKernels = ByteKernels {
    common_prefix: |a, b| verified("common_prefix", avx2::common_prefix(a, b), scalar::common_prefix(a, b)),
    differing_prefix: |a, b| verified("differing_prefix", avx2::differing_prefix(a, b), scalar::differing_prefix(a, b)),
    vector: true,
};

/// `VICTORY_SIMD_VERIFY`: the reference's answer, with a warning (once) where the vector kernel's differs.
#[cfg(target_arch = "x86_64")]
fn verified(kernel: &'static str, got: usize, want: usize) -> usize {
    if got != want {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(kernel, got, want, "VICTORY_SIMD_VERIFY: the vector kernel differs from the reference");
        }
    }
    want
}

/// The references, a byte at a time.
pub mod scalar {
    pub fn common_prefix(a: &[u8], b: &[u8]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    pub fn differing_prefix(a: &[u8], b: &[u8]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x != y).count()
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{__m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    /// The 32 bytes at `at` of each: the mask of the bytes that are equal.
    ///
    /// # Safety
    /// AVX2, and `at + 32` within both.
    #[target_feature(enable = "avx2")]
    unsafe fn equal_mask(a: *const u8, b: *const u8, at: usize) -> u32 {
        // SAFETY: the caller's: 32 bytes inside both.
        let (x, y) = unsafe { (_mm256_loadu_si256(a.add(at).cast::<__m256i>()), _mm256_loadu_si256(b.add(at).cast::<__m256i>())) };
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn common_prefix_avx2(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut at = 0;
        // Four vectors a test while the buffers stay equal.
        while at + 128 <= n {
            // SAFETY: 128 bytes inside both.
            let all = unsafe {
                let mut all = _mm256_cmpeq_epi8(_mm256_loadu_si256(pa.add(at).cast()), _mm256_loadu_si256(pb.add(at).cast()));
                for k in [32, 64, 96] {
                    let same = _mm256_cmpeq_epi8(_mm256_loadu_si256(pa.add(at + k).cast()), _mm256_loadu_si256(pb.add(at + k).cast()));
                    all = _mm256_and_si256(all, same);
                }
                _mm256_movemask_epi8(all) as u32
            };
            if all != u32::MAX {
                break;
            }
            at += 128;
        }
        while at + 32 <= n {
            // SAFETY: 32 bytes inside both.
            let same = unsafe { equal_mask(pa, pb, at) };
            if same != u32::MAX {
                return at + (!same).trailing_zeros() as usize;
            }
            at += 32;
        }
        at + super::scalar::common_prefix(&a[at..n], &b[at..n])
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn differing_prefix_avx2(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let mut at = 0;
        while at + 32 <= n {
            // SAFETY: 32 bytes inside both.
            let same = unsafe { equal_mask(a.as_ptr(), b.as_ptr(), at) };
            if same != 0 {
                return at + same.trailing_zeros() as usize;
            }
            at += 32;
        }
        at + super::scalar::differing_prefix(&a[at..n], &b[at..n])
    }

    pub(super) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
        // SAFETY: only chosen by `byte_kernels` when the processor has AVX2.
        unsafe { common_prefix_avx2(a, b) }
    }

    pub(super) fn differing_prefix(a: &[u8], b: &[u8]) -> usize {
        // SAFETY: as `common_prefix`'s.
        unsafe { differing_prefix_avx2(a, b) }
    }
}

/// The vector kernels where this processor has them, for differential tests.
#[doc(hidden)]
pub fn vector_kernels() -> Option<ByteKernels> {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu().avx2 {
        return Some(AVX2);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chosen_kernels_answer_as_the_reference_does() {
        let k = byte_kernels();
        assert_eq!((k.common_prefix)(b"abcd", b"abXd"), 2);
        assert_eq!((k.differing_prefix)(b"abcd", b"xycd"), 2);
    }
}
