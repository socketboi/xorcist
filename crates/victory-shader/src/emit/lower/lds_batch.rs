//! One meeting of the host waves for a run of LDS accesses only one half of the console wave
//! makes (`VICTORY_LDS_BATCH=1`, off).
//!
//! A console wave64 program run as two host waves of 32 keeps the console's order of LDS
//! accesses by a meeting of the two host waves before each access whose order counts
//! ([`super::LdsOrder`]): what the other half wrote before is seen, and what it reads later
//! is not yet overwritten. Two accesses need a meeting between them only if a lane of one half
//! makes the first and a lane of the other half the second (within one half, the host wave
//! runs them in order, as the console does). So where every lane that makes an access is in
//! one half, and the access before it in the same block (with no meeting since) was too, of
//! the same half, the meeting before it changes nothing and is left out: the other half
//! makes no LDS access from the meeting before the run to the meeting after it.
//!
//! Which lanes make an access: a lane runs it where its block's [`Structured::reach`] and
//! its guard hold. When that implies the lane's bit of a compare of its thread id `v0`
//! (as the program received it) with a constant `k` ([`Structured::masks`]), the lane is
//! thread `k`, which in a group whose first dimension is a multiple of 64 is console lane
//! `k % 64` of its wave: half `k % 64 / 32`. `CS_WriteRasterClassificationResults`
//! (`b8f3f7979d6bbc50`, 1,024 threads) has thread 0 clear 800 dwords of LDS in 400
//! `ds_write2_b32` before the group's first `s_barrier`: 400 meetings of console wave 0's two
//! host waves, one after the other, now one.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg};
use crate::structure::{Bool, Meets, Structured};

/// Whether runs of one-half LDS accesses share a meeting: only with `VICTORY_LDS_BATCH=1`.
/// Part of the translation: the shader cache keys on it.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_BATCH").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// What the last [`one_half`] on this thread found: (offset of the access, half).
    pub(crate) static LAST: std::cell::RefCell<Vec<(usize, u8)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The LDS accesses (block, instruction) that only lanes of one half of the console wave make,
/// with that half (0: lanes 0..31, 1: lanes 32..63). Empty unless [`on`] and a console wave64
/// compute program with groups of `threads` whose first dimension is a multiple of 64.
pub(super) fn one_half(p: &Program, st: &Structured, threads: [u32; 3]) -> HashMap<(usize, usize), u8> {
    let mut out = HashMap::new();
    if !on() || !p.wave64 || !threads[0].is_multiple_of(64) {
        return out;
    }
    let Some(&(_, v0)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)) else {
        return out;
    };
    // the lane bits of compares `v0 == k`, with k's half
    let mut tests: Vec<(Bool, u8)> = Vec::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &inst.fields else { continue };
        if !matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32") || v.dpp.is_some() || v.sdwa.is_some() || v.neg != 0 || v.abs != 0 {
            continue;
        }
        let constant = |op: &Operand| match *op {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        };
        let thread = |op: &Operand| matches!(*op, Operand::Vector { reg: 0, .. }) && inst.read(Reg::V(0)) == Some(v0);
        let k = match v.src.as_slice() {
            [a, b, ..] if thread(b) => constant(a),
            [a, b, ..] if thread(a) => constant(b),
            _ => None,
        };
        let Some(k) = k else { continue };
        let Some(Operand::Scalar { code, .. }) = v.dst else { continue };
        let Some(low) = inst.write(Reg::S(code)) else { continue };
        let Some(&bit) = st.masks.get(&low) else { continue };
        tests.push((bit, (k % 64 / 32) as u8));
    }
    if tests.is_empty() {
        return out;
    }
    let mut meets = Meets::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if !matches!(inst.fields, Fields::Ds { gds: false, .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            let mut runs = vec![(st.reach[b], true)];
            if let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() {
                runs.push((g, true));
            }
            for &(bit, half) in &tests {
                let mut not = runs.clone();
                not.push((bit, false));
                // (no lane runs it without being thread k)
                if !st.bools.meet_seen(&not, &mut meets) {
                    out.insert((b, i), half);
                    break;
                }
            }
        }
    }
    #[cfg(test)]
    LAST.set(out.iter().map(|(&(b, i), &h)| (p.blocks[b].insts[i].machine.offset, h)).collect());
    out
}
