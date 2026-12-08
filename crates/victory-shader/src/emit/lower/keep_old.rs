//! Guard selects that keep an old value no lane can read (`VICTORY_GUARD_LIVENESS=1`, off).
//!
//! A vector instruction that a lane reaches with its EXEC bit clear ([`Structured::guards`]) keeps
//! the register's old value in that lane: the lowering selects between the new value and the old
//! one. The select is needed only if such a lane can read what it kept before the register is
//! written again in that lane. [`free_writes`] finds the guarded VGPR writes where no lane can:
//! their result is lowered without the select (the lanes outside EXEC then hold the new value,
//! which nothing reads).
//!
//! The analysis follows each guarded write's value `w` through its uses, carrying the lanes that
//! hold the old value under the name `w` ("bad" lanes, a conjunction of conditions, at first
//! "the guard does not hold"):
//!
//! - an instruction that reads `w` in its own lane (an operand, an address, data, or the old value
//!   of a destination it writes only in part): the lanes it runs in (its block's
//!   [`Structured::reach`] and its guard) must hold no bad lane ([`crate::structure::Bools::meet`]
//!   finds none; a search too large to finish counts as one found). A reader that also writes the
//!   register counts as a reader in the lanes it runs, and keeps `w` in the others: its result is
//!   followed with the same bad lanes;
//! - an instruction that reads `w` only as the old value of a destination it writes whole (a
//!   plain VALU result, no DPP or SDWA, no 16-bit or lane form): in the lanes it runs `w` is gone,
//!   in the others it is kept: its result is followed with the bad lanes that it does not run in
//!   (none when it has no guard);
//! - an instruction that reads `w` from another lane (`v_readlane`, `v_readfirstlane`, the
//!   permutes, DPP, `ds_swizzle`/`ds_(b)permute`, a sample whose level of detail comes from the
//!   quad) refuses the write: it may read a bad lane;
//! - a join (`phi`) over a forward edge is followed with the same bad lanes; over a back edge the
//!   write is refused (the guards on the next turn of the loop are of new values).
//!
//! Why the conditions can be compared: a value read at `U` is defined by `W` on every path to
//! `U` (SSA), so between the last run of `W` and `U` no block is run that defines a value the
//! guard of `W` tests (those blocks dominate `W`: from one of them to `U` without `W` again would
//! be a path to `U` that avoids `W`). The same holds from a reader that keeps `w` to the readers
//! of its result, and across a join over a forward edge. The conditions are thus all of the same
//! lane at one time. Over a back edge they are not (the loop's values change), hence the refusal.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Bool, Meets, Structured};

/// Whether guard selects no lane needs are left out: only with `VICTORY_GUARD_LIVENESS=1`.
/// Part of the translation: the shader cache keys on it.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_LIVENESS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// What the last [`free_writes_of`] on this thread found: the offsets its IR blocks start
    /// at, and each guarded VGPR write it looked at (offset, VGPR, free).
    pub(crate) static LAST: std::cell::RefCell<(Vec<usize>, Vec<(usize, u16, bool)>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    /// The offset of a write whose analysis is printed step by step.
    pub(crate) static TRACE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TRACING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

macro_rules! trace {
    ($($t:tt)*) => {
        #[cfg(test)]
        if TRACING.get() {
            eprintln!($($t)*);
        }
    };
}

/// Where a value is read.
#[derive(Debug, Clone, Copy)]
enum Use {
    /// Instruction `i` of block `b` reads it from `Reg`.
    Inst(usize, usize, Reg),
    /// Phi `k` of block `b` takes it from predecessor `p` (an index into `preds`).
    Phi(usize, usize, usize),
}

/// Values followed per guarded write before it is refused.
const BUDGET: usize = 4096;

/// Whether `inst` may read a VGPR of another lane than its own (or let a lane's register decide
/// another lane's result).
pub(super) fn cross_lane(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.contains("lane")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swap")
                || name.starts_with("v_interp")
        }
        Fields::Ds { .. } => name.contains("swizzle") || name.contains("permute") || name.contains("gws"),
        // A sample or gather without an explicit level or derivatives takes its level from the
        // quad's coordinates.
        Fields::Image { .. } => {
            let sampled = name.starts_with("image_sample") || name.starts_with("image_gather");
            let explicit = name.contains("_lz") || name.contains("_l_") || name.ends_with("_l") || name.contains("_d");
            sampled && !explicit
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
        Fields::Buffer { .. } | Fields::Flat { .. } => false,
        // anything else (exports, interpolation, ray queries): not followed
        _ => true,
    }
}

/// Whether `inst` writes VGPR `reg` whole in every lane it runs, from operands other than `reg`:
/// a plain 32-bit VALU result.
fn writes_whole(inst: &crate::ir::Inst, reg: u16) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    let name = inst.name();
    if v.dpp.is_some()
        || v.sdwa.is_some()
        || v.opsel != 0
        || name.contains("16")
        || name.contains("lane")
        || name.contains("mac")
        || name.contains("dot")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.starts_with("v_interp")
    {
        return false;
    }
    let Some(Operand::Vector { reg: d, dwords }) = v.dst else { return false };
    if !(d..d.saturating_add(u16::from(dwords.max(1)))).contains(&reg) {
        return false;
    }
    // (the operand ranges themselves: an operand naming the register reads its old value)
    !v.src.iter().any(|op| match *op {
        Operand::Vector { reg: s, dwords } => (s..s.saturating_add(u16::from(dwords.max(1)))).contains(&reg),
        _ => false,
    })
}

/// The guarded VGPR writes whose old value no lane can read, by the value they write (see the
/// module notes). Empty unless [`on`].
pub(super) fn free_writes(p: &Program, st: &Structured) -> HashSet<Value> {
    if !on() {
        return HashSet::new();
    }
    free_writes_of(p, st)
}

pub(super) fn free_writes_of(p: &Program, st: &Structured) -> HashSet<Value> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (k, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = k;
    }
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            for (at, &a) in phi.args.iter().enumerate() {
                uses.entry(a).or_default().push(Use::Phi(b, k, at));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                uses.entry(v).or_default().push(Use::Inst(b, i, reg));
            }
        }
    }
    let mut meets = Meets::default();
    let mut free = HashSet::new();
    #[cfg(test)]
    let mut seen: Vec<(usize, u16, bool)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() else { continue };
            let Fields::Valu(v) = &inst.fields else { continue };
            let name = inst.name();
            if v.dpp.is_some() || name.contains("lane") || name.starts_with("v_movrel") || name.starts_with("v_swap") {
                continue;
            }
            for &(reg, w) in &inst.writes {
                if !matches!(reg, Reg::V(_)) {
                    continue;
                }
                let mut budget = BUDGET;
                #[cfg(test)]
                TRACING.set(TRACE.get() == Some(inst.machine.offset));
                trace!("keep_old: write {:#x} {reg:?} guard {g:?}", inst.machine.offset);
                let ok = unread(p, st, &uses, &rpo, w, &[(g, false)], &mut budget, &mut meets);
                if ok {
                    free.insert(w);
                }
                #[cfg(test)]
                if let Reg::V(r) = reg {
                    seen.push((inst.machine.offset, r, ok));
                }
            }
        }
    }
    #[cfg(test)]
    LAST.set((p.blocks.iter().map(|b| b.offset).collect(), seen));
    free
}

/// Whether no lane of `bad` (lanes where `v` holds a value that would have been kept) reads `v`
/// or a value that keeps it.
#[allow(clippy::too_many_arguments)]
fn unread(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    rpo: &[usize],
    v: Value,
    bad: &[(Bool, bool)],
    budget: &mut usize,
    meets: &mut Meets,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let Some(list) = uses.get(&v) else { return true };
    trace!("keep_old:  value {v:?} bad {bad:?}: {} uses", list.len());
    for &u in list {
        trace!("keep_old:   use {u:?} at {:#x}", match u {
            Use::Inst(b, i, _) => p.blocks[b].insts[i].machine.offset,
            Use::Phi(b, ..) => p.blocks[b].offset,
        });
        match u {
            Use::Phi(b, k, at) => {
                let block = &p.blocks[b];
                let Some(&pred) = block.preds.get(at) else { return false };
                if rpo[b] == usize::MAX || rpo[pred] == usize::MAX || rpo[b] <= rpo[pred] {
                    // a back edge (or a block not reached): not followed
                    return false;
                }
                if !unread(p, st, uses, rpo, block.phis[k].value, bad, budget, meets) {
                    return false;
                }
            }
            Use::Inst(b, i, reg) => {
                let inst = &p.blocks[b].insts[i];
                if cross_lane(inst) {
                    return false;
                }
                let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
                let Reg::V(r) = reg else {
                    // (a VGPR value read as a scalar: not followed)
                    return false;
                };
                let result = inst.write(reg);
                if let Some(next) = result
                    && writes_whole(inst, r)
                {
                    // only the old value of a destination written whole
                    let Some(g) = guard else { continue };
                    let mut more = bad.to_vec();
                    more.push((g, false));
                    if !unread(p, st, uses, rpo, next, &more, budget, meets) {
                        return false;
                    }
                    continue;
                }
                // a reader in the lanes it runs
                let mut runs = bad.to_vec();
                runs.push((st.reach[b], true));
                if let Some(g) = guard {
                    runs.push((g, true));
                }
                if st.bools.meet_seen(&runs, meets) {
                    trace!("keep_old:   a bad lane reads it: refused");
                    return false;
                }
                trace!("keep_old:   reader in lanes {:?} / {guard:?}: no bad lane", st.reach[b]);
                // (a bad lane that gets here does not run it, and keeps `v` in what it writes)
                if let Some(next) = result
                    && guard.is_some()
                    && !unread(p, st, uses, rpo, next, bad, budget, meets)
                {
                    return false;
                }
            }
        }
    }
    true
}
