//! Switches of the rewrites that make translated shaders cheaper on any
//! host (the `VICTORY_RDNA_FLOAT` rewrites of [`super::rdna`] are the ones
//! that apply only on the console's own kind of hardware). Each rewrite is exact (the program stores the same bits
//! with it as without) and on unless its switch is `0`; every switch is read
//! by the translation, so each is part of [`super::translation_fingerprint`]
//! (`build.rs` lists the `VICTORY_*` names in this crate's source).
//!
//! | Switch | Rewrite |
//! |--------|---------|
//! | `VICTORY_MINMAX_NONZERO` | the test for two zeros in a maximum or minimum is left out where one operand is a constant that is not zero |
//! | `VICTORY_MED3_CLAMP` | the median of a value and two constants is a clamp |
//! | `VICTORY_LEGACY_MUL_FORMS` (off unless `1`) | a legacy product (`0 × anything = +0`) of a value with itself is a plain product; of a value and a finite constant of size over 1, a plain product plus +0 |
//!
//! Rewrites that would leave out denormal flushes of values that cannot be
//! denormals are not here: the float lowering does not flush denormals
//! (`lower/minmax.rs`), so there is nothing for them to leave out.

use std::sync::OnceLock;

/// One rewrite of this module's table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rewrite {
    MinMaxNonzero = 1,
    Med3Clamp = 2,
    /// `v_mul_legacy_f32` and the legacy multiply-adds, by [`legacy_mul_form`]: the zero
    /// test and its select are left out where they cannot change a bit. The console's
    /// legacy product is `+0` where a factor is ±0 (an infinity or NaN the other) and the
    /// IEEE product elsewhere. `x × x`: the IEEE square is already `+0` at ±0 and equals
    /// it elsewhere. `k × x` with `k` finite and `|k| > 1`: `k × x` rounds to 0 only where
    /// `x` is ±0 (never by underflow, `|k × x| > |x|`), so adding `+0` gives `+0` there
    /// and changes nothing else (nor does a driver's fusing the two into one FMA: the sum is
    /// rounded once from the exact product). Not `|k| = 1`: a compiler may drop the product
    /// by 1 and let a signalling NaN through unquieted, which the `+0` would then quiet. Off by default (`VICTORY_LEGACY_MUL_FORMS=1`
    /// on) until a game run has compared pictures; the oracle checks both forms
    /// (`oracle64::legacy_mul_forms_are_exact`).
    LegacyMulForms = 4,
}

/// Every rewrite.
#[cfg(test)]
pub(crate) const ALL: u32 = 7;

/// The switches, by rewrite.
const SWITCHES: [(Rewrite, &str); 3] = [
    (Rewrite::MinMaxNonzero, "VICTORY_MINMAX_NONZERO"),
    (Rewrite::Med3Clamp, "VICTORY_MED3_CLAMP"),
    (Rewrite::LegacyMulForms, "VICTORY_LEGACY_MUL_FORMS"),
];

/// The rewrites off unless their switch is `1` (the others are on unless `0`).
const OFF_BY_DEFAULT: u32 = Rewrite::LegacyMulForms as u32;

/// The rewrites on, as a set of [`Rewrite`] bits, by the environment.
fn from_environment() -> u32 {
    from_values(|name| std::env::var_os(name))
}

/// [`from_environment`] of the values `get` gives. Pure, for testing.
fn from_values(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> u32 {
    SWITCHES
        .iter()
        .filter(|(r, name)| {
            let v = get(name);
            if OFF_BY_DEFAULT & *r as u32 != 0 { v.is_some_and(|v| v == "1") } else { v.is_none_or(|v| v != "0") }
        })
        .fold(0, |set, (r, _)| set | *r as u32)
}

/// What [`Rewrite::LegacyMulForms`] lowers the legacy product `a × b` to, given whether
/// the two operands are one value and the constant one of them is (if any).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LegacyForm {
    /// The zero test and select stay.
    Tested,
    /// A plain product.
    Plain,
    /// A plain product plus `+0`.
    PlusZero,
}

/// See [`LegacyForm`]; `on`: whether the rewrite is.
pub(crate) fn legacy_mul_form(on: bool, same: bool, constant: Option<f32>) -> LegacyForm {
    if !on {
        return LegacyForm::Tested;
    }
    if same {
        return LegacyForm::Plain;
    }
    match constant {
        Some(k) if k.is_finite() && k.abs() > 1.0 => LegacyForm::PlusZero,
        _ => LegacyForm::Tested,
    }
}

/// Whether `r` is on.
pub(crate) fn on(r: Rewrite) -> bool {
    #[cfg(test)]
    if let Some(set) = FOR_TEST.get() {
        return set & r as u32 != 0;
    }
    static SET: OnceLock<u32> = OnceLock::new();
    *SET.get_or_init(from_environment) & r as u32 != 0
}

#[cfg(test)]
thread_local! {
    /// Tests only: the rewrites on for this thread.
    static FOR_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Tests only: runs `f` with exactly the rewrites in `set` on, on this
/// thread (a translation runs on the thread that asks for it).
#[cfg(test)]
pub(crate) fn with<R>(set: u32, f: impl FnOnce() -> R) -> R {
    let old = FOR_TEST.replace(Some(set));
    let r = f();
    FOR_TEST.set(old);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each switch is among the `VICTORY_*` names `build.rs` finds, so its
    /// value joins the translation fingerprint and the shader cache's key.
    #[test]
    fn every_rewrite_has_a_switch_in_the_fingerprint() {
        for (r, name) in SWITCHES {
            assert!(
                env!("VICTORY_SHADER_SWITCHES").split(',').any(|n| n == name),
                "{r:?}: {name}"
            );
        }
        let all = SWITCHES.iter().fold(0, |s, (r, _)| s | *r as u32);
        assert_eq!(all, ALL);
    }

    #[test]
    fn the_rewrites_are_on_unless_a_switch_says_0() {
        // (the tests run without the switches set)
        assert_eq!(from_environment(), ALL & !OFF_BY_DEFAULT);
        let one = |name: &str| (name == "VICTORY_LEGACY_MUL_FORMS").then(|| std::ffi::OsString::from("1"));
        assert_eq!(from_values(one), ALL);
        let zero = |name: &str| (name == "VICTORY_LEGACY_MUL_FORMS").then(|| std::ffi::OsString::from("0"));
        assert_eq!(from_values(zero), ALL & !OFF_BY_DEFAULT);
        with(Rewrite::Med3Clamp as u32, || {
            assert!(on(Rewrite::Med3Clamp));
            assert!(!on(Rewrite::MinMaxNonzero));
        });
        with(0, || assert!(!on(Rewrite::Med3Clamp)));
        with(ALL, || assert!(on(Rewrite::MinMaxNonzero)));
    }

    #[test]
    fn legacy_forms_only_where_exact() {
        use LegacyForm::*;
        assert_eq!(legacy_mul_form(false, true, Some(2.0)), Tested);
        assert_eq!(legacy_mul_form(true, true, None), Plain);
        assert_eq!(legacy_mul_form(true, false, Some(1.0)), Tested);
        assert_eq!(legacy_mul_form(true, false, Some(-1.0)), Tested);
        assert_eq!(legacy_mul_form(true, false, Some(1.000_000_1)), PlusZero);
        assert_eq!(legacy_mul_form(true, false, Some(-255.0)), PlusZero);
        assert_eq!(legacy_mul_form(true, false, Some(0.5)), Tested);
        assert_eq!(legacy_mul_form(true, false, Some(0.0)), Tested);
        assert_eq!(legacy_mul_form(true, false, Some(f32::INFINITY)), Tested);
        assert_eq!(legacy_mul_form(true, false, Some(f32::NAN)), Tested);
        assert_eq!(legacy_mul_form(true, false, None), Tested);
    }
}
