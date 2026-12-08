//! Which kernels run: the processor's answer and the switches, read once.
//!
//! `VICTORY_SIMD` picks the mode: `auto` (the default) and `avx2` use the
//! vector kernels where the processor has them; `baseline` runs every
//! kernel of this crate on its scalar reference. Asking for `avx2` on a
//! processor without it is refused with a warning and runs the baseline:
//! nothing executes an instruction the processor lacks. The baseline turns
//! off only the kernels here; VIctory itself still requires AVX2 (the
//! existing assembly and intrinsics in `victory-gpu` are not switched).
//!
//! Each consumer has a switch of its own, on unless `0`, as the
//! `toggled!` switches of `victory-gpu` are (read the same way here,
//! because this crate sits below that one): `VICTORY_SIMD_MEMORY` and
//! `VICTORY_SIMD_AUDIO`. The global baseline overrides them.
//! `VICTORY_SIMD_FMA=1` lets the float kernels fuse multiplies and adds
//! (off by default: results then differ in the last bits from the
//! reference). `VICTORY_SIMD_VERIFY=1` runs the reference beside each
//! vector kernel on the same inputs and warns on the first difference; a
//! check for a test run, not for play.

use std::sync::OnceLock;

use crate::features::{CpuFeatures, cpu};

/// `VICTORY_SIMD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Baseline,
    Avx2,
}

/// The consumers that can be switched apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subsystem {
    /// Byte comparison of owned buffers (`shadow::changed_runs`).
    Memory,
    /// The DSP convolution: complex multiply-accumulate, FFT, scaling.
    Audio,
}

/// The switches as read, and what the processor allows of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdConfig {
    /// What was asked for.
    pub asked: SimdMode,
    /// Whether vector kernels run at all (the mode and the processor allow them).
    pub vector: bool,
    pub memory: bool,
    pub audio: bool,
    /// Fused multiply-add in the float kernels (asked for, and the processor has FMA).
    pub fma: bool,
    pub verify: bool,
    pub cpu: CpuFeatures,
}

/// Why a configuration could not be had as asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// `VICTORY_SIMD` was not one of `auto`, `baseline`, `avx2`.
    UnknownMode(String),
    /// `VICTORY_SIMD=avx2` on a processor without it.
    NoAvx2,
    /// `VICTORY_SIMD_FMA=1` on a processor without FMA.
    NoFma,
}

impl SimdConfig {
    /// The configuration `get` (an environment) and `cpu` give, with what
    /// had to be refused.
    pub fn read(cpu: CpuFeatures, get: impl Fn(&str) -> Option<String>) -> (SimdConfig, Vec<Refused>) {
        let mut refused = Vec::new();
        let toggled = |name: &str| get(name).is_none_or(|v| v != "0");
        let asked_for = |name: &str| get(name).is_some_and(|v| v == "1");
        let asked = match get("VICTORY_SIMD").as_deref().map(str::trim) {
            None | Some("") | Some("auto") => SimdMode::Auto,
            Some("baseline") => SimdMode::Baseline,
            Some("avx2") => SimdMode::Avx2,
            Some(other) => {
                refused.push(Refused::UnknownMode(other.to_owned()));
                SimdMode::Auto
            }
        };
        let vector = match asked {
            SimdMode::Baseline => false,
            SimdMode::Auto => cpu.avx2,
            SimdMode::Avx2 => {
                if !cpu.avx2 {
                    refused.push(Refused::NoAvx2);
                }
                cpu.avx2
            }
        };
        let fma = vector && asked_for("VICTORY_SIMD_FMA");
        if fma && !cpu.fma {
            refused.push(Refused::NoFma);
        }
        let config = SimdConfig {
            asked,
            vector,
            memory: vector && toggled("VICTORY_SIMD_MEMORY"),
            audio: vector && toggled("VICTORY_SIMD_AUDIO"),
            fma: fma && cpu.fma,
            verify: vector && asked_for("VICTORY_SIMD_VERIFY"),
            cpu,
        };
        (config, refused)
    }

    /// Whether `subsystem` runs its vector kernels.
    pub fn enabled(&self, subsystem: Subsystem) -> bool {
        match subsystem {
            Subsystem::Memory => self.memory,
            Subsystem::Audio => self.audio,
        }
    }
}

/// The process's configuration: read from the environment the first time,
/// logged once, kept.
pub fn config() -> &'static SimdConfig {
    static CONFIG: OnceLock<SimdConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let (config, refused) = SimdConfig::read(cpu(), |name| std::env::var(name).ok());
        for refusal in &refused {
            match refusal {
                Refused::UnknownMode(mode) => {
                    tracing::warn!(mode = %mode, "VICTORY_SIMD is auto, baseline or avx2; running auto")
                }
                Refused::NoAvx2 => tracing::warn!("VICTORY_SIMD=avx2, but the processor has no AVX2; running the baseline"),
                Refused::NoFma => tracing::warn!("VICTORY_SIMD_FMA=1, but the processor has no FMA; not fusing"),
            }
        }
        tracing::info!(
            cpu = %config.cpu.names(),
            mode = ?config.asked,
            vector = config.vector,
            memory = config.memory,
            audio = config.audio,
            fma = config.fma,
            verify = config.verify,
            "SIMD kernels"
        );
        config
    })
}

/// Whether `subsystem` runs its vector kernels in this process.
pub fn enabled(subsystem: Subsystem) -> bool {
    config().enabled(subsystem)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> CpuFeatures {
        CpuFeatures { avx: true, avx2: true, fma: true, bmi1: true, bmi2: true, popcnt: true, erms: true }
    }

    fn read(cpu: CpuFeatures, env: &[(&str, &str)]) -> (SimdConfig, Vec<Refused>) {
        SimdConfig::read(cpu, |name| env.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned()))
    }

    #[test]
    fn auto_uses_what_the_processor_has() {
        let (on, refused) = read(all(), &[]);
        assert!(on.vector && on.memory && on.audio && !on.fma && !on.verify);
        assert!(refused.is_empty());
        let (off, refused) = read(CpuFeatures { avx2: false, ..all() }, &[]);
        assert!(!off.vector && !off.memory && !off.audio);
        assert!(refused.is_empty());
    }

    #[test]
    fn baseline_overrides_every_subsystem() {
        let (c, _) = read(all(), &[("VICTORY_SIMD", "baseline"), ("VICTORY_SIMD_MEMORY", "1"), ("VICTORY_SIMD_FMA", "1")]);
        assert!(!c.vector && !c.memory && !c.audio && !c.fma && !c.verify);
        assert!(!c.enabled(Subsystem::Memory) && !c.enabled(Subsystem::Audio));
    }

    #[test]
    fn an_avx2_request_without_avx2_is_refused_safely() {
        let (c, refused) = read(CpuFeatures::default(), &[("VICTORY_SIMD", "avx2")]);
        assert!(!c.vector && !c.memory && !c.audio);
        assert_eq!(refused, vec![Refused::NoAvx2]);
    }

    #[test]
    fn subsystems_switch_off_with_zero_only() {
        let (c, _) = read(all(), &[("VICTORY_SIMD_MEMORY", "0"), ("VICTORY_SIMD_AUDIO", "no")]);
        assert!(!c.memory && c.audio);
    }

    #[test]
    fn fma_is_asked_for_and_needs_the_processor() {
        let (c, _) = read(all(), &[("VICTORY_SIMD_FMA", "true")]);
        assert!(!c.fma);
        let (c, _) = read(all(), &[("VICTORY_SIMD_FMA", "1")]);
        assert!(c.fma);
        let (c, refused) = read(CpuFeatures { fma: false, ..all() }, &[("VICTORY_SIMD_FMA", "1")]);
        assert!(!c.fma);
        assert_eq!(refused, vec![Refused::NoFma]);
    }

    #[test]
    fn an_unknown_mode_runs_auto() {
        let (c, refused) = read(all(), &[("VICTORY_SIMD", "avx512")]);
        assert_eq!(c.asked, SimdMode::Auto);
        assert!(c.vector);
        assert_eq!(refused, vec![Refused::UnknownMode("avx512".into())]);
    }
}
