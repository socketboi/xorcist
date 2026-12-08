//! Shared SIMD kernels, each beside the scalar code it must agree with.
//!
//! VIctory already required AVX2 (the title's own code uses it), and the
//! hottest loops that needed it had grown their own intrinsics in place:
//! `safecopy`'s put and merge, `torn`'s hash, `shadow`'s word runs. What
//! was left were scalar loops over owned buffers (the byte scan behind
//! `shadow::changed_runs`, the convolution's per-bin multiply-accumulate and
//! its FFT). This crate holds the kernels for those, once, so a second
//! consumer does not write a third copy.
//!
//! Every kernel has a scalar reference here ([`memory`], [`float`]) that is
//! what `VICTORY_SIMD=baseline` runs and what the tests compare against.
//! The integer and byte kernels give the reference's result bit for bit.
//! The float kernels do too unless `VICTORY_SIMD_FMA=1`: Rust does not
//! contract `a * b + c`, and the vector code does the same multiplies,
//! adds and subtracts in the same order per lane.
//!
//! The processor is asked once ([`features`]), the switches read once
//! ([`dispatch`]); callers take a kernel table per buffer, never per element.
//! Nothing here touches title memory: inputs are slices the caller owns or
//! holds still. Fault-safe copies stay in `victory-gpu`'s assembly.

pub mod dispatch;
pub mod features;
pub mod float;
pub mod memory;

pub use dispatch::{Subsystem, config, enabled};
pub use features::{CpuFeatures, cpu};
