//! Proof of a table SRV access guarded by a packed UNORM texture ID.
//! The proof covers every lane and coordinate. The runtime still has to
//! establish that the comparison is false for the actual bound views.

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg, Value};
use crate::resource::{Resources, Role, Source};
use crate::structure::{Atom, Bool};
use crate::{Container, FourCC, HwStage, RootParam, RootType, native_programs};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TableEntry {
    pub slot: u8,
    pub byte_offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct IdGuard {
    pub texture: TableEntry,
    pub constant: TableEntry,
    pub constant_byte: u32,
    pub constant_required: u32,
    /// Low and high channels in the shader's logical component order.
    pub channels: [u8; 2],
}

pub fn id_guard(container: &[u8], blocked: TableEntry) -> Option<IdGuard> {
    let c = Container::parse(container).ok()?;
    let programs = native_programs(c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?.data).ok()?;
    let [native] = programs.as_slice() else { return None };
    if native.stage != HwStage::Ps {
        return None;
    }
    let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).ok()?;
    // Restrict the proof to an acyclic shader with fixed descriptor table
    // operands. Every use of the blocked descriptor must be covered.
    if p.blocks.iter().enumerate().any(|(b, block)| block.preds.iter().any(|&pred| pred >= b)) {
        return None;
    }
    let st = crate::structure::structure(&p).ok()?;
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
    let mut by_entry = Vec::new();
    for desc in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        by_entry.push((desc.site, binding(&res, &native.layout, &desc.source)?));
    }
    let mut accesses = by_entry.iter().filter(|entry| entry.1 == blocked);
    let (b, i) = accesses.next()?.0;
    if accesses.next().is_some() {
        return None;
    }
    if p.blocks[b].insts[i].name() != "image_load" {
        return None;
    }
    let reach = st.reach[b];
    let guard = st.guards[b][i].unwrap_or(Bool::TRUE);
    let defs: std::collections::HashMap<_, _> = p.blocks.iter().enumerate().flat_map(|(b, block)| {
        block.insts.iter().enumerate().flat_map(move |(i, inst)| inst.writes.iter()
            .map(move |&(reg, value)| (value, ((b, i), inst, reg))))
    }).collect();
    let at = |value| {
        let &(site, inst, register) = defs.get(&value)?;
        // The inputs to the predicate and the comparison execute in the
        // entry block. Their results cannot come from an inactive old VGPR.
        (site.0 == 0 && st.guards[site.0][site.1].is_none()).then_some((site, inst, register))
    };
    let entry = |site| by_entry.iter().find(|e| e.0 == site).map(|e| e.1);
    let converted = |value| {
        let (_, inst, _) = at(value)?;
        let [source] = valu(inst, "v_cvt_u32_f32")? else { return None };
        reads(inst, *source)
    };
    let unpack = |value| {
        let (_, mul, _) = at(converted(value)?)?;
        let [a, b] = valu(mul, "v_mul_legacy_f32")? else { return None };
        let bits = Operand::Literal(255.0f32.to_bits());
        let operand = if *a == bits { *b } else if *b == bits { *a } else { return None };
        let (site, load, reg) = at(reads(mul, operand)?)?;
        let Fields::Image { data: Operand::Vector { reg: first, .. }, dmask, dim: 1,
            a16: false, d16: false, tfe: false, lwe: false, .. } = load.fields else { return None };
        if load.name() != "image_load" {
            return None;
        }
        let Reg::V(reg) = reg else { return None };
        let channel = (0..4).filter(|channel| dmask & (1 << channel) != 0)
            .nth(usize::from(reg.checked_sub(first)?))?;
        Some((site, channel))
    };
    let match_compare = |value| {
        let (_, cmp, _) = at(value)?;
        let [a, b] = valu(cmp, "v_cmpx_eq_u32").or_else(|| valu(cmp, "v_cmp_eq_u32"))?
            else { return None };
        for (packed, constant) in [(*a, *b), (*b, *a)] {
            let candidate = || {
                let (_, pack, _) = at(reads(cmp, packed)?)?;
                let [hi, Operand::Const(136), lo] = valu(pack, "v_lshl_or_b32")? else { return None };
                let (hi_site, hi) = unpack(reads(pack, *hi)?)?;
                let (lo_site, lo) = unpack(reads(pack, *lo)?)?;
                if hi_site != lo_site {
                    return None;
                }
                let (cb_site, cb, reg) = at(converted(reads(cmp, constant)?)?)?;
                let Fields::Smem { data: Some(Operand::Scalar { code: first, dwords }), offset,
                    soffset: Operand::Scalar { code: crate::gfx10::NULL, .. } | Operand::Const(128), .. }
                    = cb.fields else { return None };
                let Reg::S(reg) = reg else { return None };
                if !cb.name().starts_with("s_buffer_load_dword") || offset < 0 {
                    return None;
                }
                let texture = entry(hi_site)?;
                let constant = entry(cb_site)?;
                (texture != blocked && constant != blocked && texture != constant
                    && by_entry.iter().filter(|entry| entry.1 == texture).count() == 1
                    && by_entry.iter().filter(|entry| entry.1 == constant).count() == 1).then_some(IdGuard {
                    texture, constant, constant_byte: offset as u32 + u32::from(reg.checked_sub(first)?) * 4,
                    constant_required: offset as u32 + u32::from(dwords) * 4,
                    channels: [lo, hi],
                })
            };
            if let Some(result) = candidate() {
                return Some(result);
            }
        }
        None
    };
    st.bools.support(reach).into_iter().chain(st.bools.support(guard)).find_map(|atom| {
        let Atom::Lane(value) = atom else { return None };
        let condition = st.bools.atom_condition(atom)?;
        if st.bools.meet(&[(reach, true), (guard, true), (condition, false)]) {
            return None;
        }
        match_compare(value)
    })
}

#[cfg(test)]
#[test]
fn archived_pixel_guard() {
    let Some(file) = std::env::var_os("XORCIST_ID_GUARD_FIXTURE") else { return };
    let shader = std::fs::read(file).expect("archived pixel shader");
    let guard = id_guard(&shader, TableEntry { slot: 0, byte_offset: 32 }).expect("strict ID predicate");
    assert_eq!(guard.texture, TableEntry { slot: 0, byte_offset: 0 });
    assert_eq!(guard.constant, TableEntry { slot: 0, byte_offset: 96 });
    assert_eq!(guard.constant_byte, 8);
    assert_eq!(guard.constant_required, 32);
    assert_eq!(guard.channels, [2, 3]);
    assert!(id_guard(&shader, guard.texture).is_none());
}

fn binding(res: &Resources, layout: &[RootParam], source: &Source) -> Option<TableEntry> {
    let Source::Loaded { load, first } = *source else { return None };
    let address = res.scalar.iter().find(|(site, _)| *site == load)?.1;
    let base = layout.get(address.param)?;
    (base.root == RootType::Table && address.dynamic.is_none() && address.dynamic2.is_none())
        .then_some(TableEntry { slot: base.slot, byte_offset: address.offset.checked_add(u32::from(first) * 4)? })
}

fn reads(inst: &Inst, operand: Operand) -> Option<Value> {
    inst.read(match operand {
        Operand::Scalar { code, dwords: 1 } => Reg::S(code),
        Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
        _ => return None,
    })
}

fn valu<'a>(inst: &'a Inst, name: &str) -> Option<&'a [Operand]> {
    let Fields::Valu(v) = &inst.fields else { return None };
    (inst.name() == name && v.neg == 0 && v.abs == 0 && v.neg_hi == 0 && v.opsel == 0
        && v.opsel_hi == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none())
        .then_some(v.src.as_slice())
}
