//! Hardware ray tracing (`VICTORY_HW_RT=1`, `lower/rayquery.rs`): the
//! lifting of the console's traversal loops to DXR 1.1 `RayQuery`.
//!
//! - An unmatched node test fails translation when hardware RT owns its
//!   acceleration structure. The software mode still emits a walk.
//! - A `RayQuery` program as `rayquery.rs` emits it (handle in the entry, the
//!   structure at [`SLOT_TLAS_BASE`], `Proceed` loop, committed getters)
//!   passes `dxil.dll` and makes a compute pipeline on WARP with the root
//!   signature the host builds for it.
//! - Offline, by hand (`--ignored`): the title's ray-tracing programs of a
//!   local `known-shaders.bin` (`VICTORY_KNOWN_SHADERS`, never in the
//!   repository), how many of their loops are lifted, and that every lifted
//!   one validates. It prints counts and the programs' short hashes only.
//!
//! Written for this tree; the lifting is ported from
//! Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c, original by dakisback2 85b0b11b.

use super::bitcode::{Attr, Cast, Term, pred};
use super::intersect_tests::{WHOLE, native, program};
use super::shader::{SLOT_TLAS_BASE, Shader, rq_op};
use super::{HostShader, TEST_HW_RT, lower, validator};
use crate::native::HwStage;
use crate::{io, ir, resource, structure};

#[test]
fn native_traversal_mask_error_keeps_the_exact_retry() {
    use crate::ShaderError;

    let mask = ShaderError::Unsupported { offset: 0xae80, what: lower::MASK_ELSEWHERE };
    assert!(super::mask_needs_native_wave(&mask));
    assert!(super::mask_needs_native_wave(&ShaderError::NativeTraversalLowering { cause: Box::new(mask) }));
    let unsupported = ShaderError::Unsupported { offset: 0xae80, what: lower::LANE_MASK };
    assert!(!super::mask_needs_native_wave(&ShaderError::NativeTraversalLowering { cause: Box::new(unsupported) }));
}

/// A stackless walk for a synthetic tree consisting of an identity instance
/// and one triangle. The instance supplies the BLAS base; the triangle
/// updates the incoming extent only when the node test hits it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walk {
    Canonical,
    ObserveCandidate,
    NestedCandidateBranches,
    NestedQuery,
    NestedWaterfall,
    NestedWaterfallScalar,
    NestedExchange,
    NestedLds,
    NestedCombination,
    RememberLastCandidate,
    WrongBaseUnits,
    OverwrittenHighWord,
    MaskedHighWord,
    TruncatedHighWord,
    SubtractedNode,
    LoopStore,
}

impl Walk {
    fn has_child(self) -> bool {
        matches!(self, Self::NestedQuery | Self::NestedWaterfall | Self::NestedWaterfallScalar | Self::NestedExchange |
            Self::NestedLds | Self::NestedCombination)
    }
}

/// Each active lane selects one of two buffer descriptors in distinct
/// table slots. The matching lanes read their buffer and leave the retry.
fn callback_waterfall(a: &mut crate::fold::Asm, shared_retry_effect: bool) {
    use crate::fold::{int, sgpr, vgpr};
    a.vop3("v_and_b32", 57, 0, &[int(1), vgpr(0)]);
    a.vop3("v_add_nc_u32", 57, 0, &[int(1), vgpr(57)]);
    a.vop3("v_lshlrev_b32", 57, 0, &[int(5), vgpr(57)]);
    a.vop1("v_mov_b32", 58, int(0));
    a.sop1("s_mov_b64", 98, sgpr(126));
    a.sop1("s_mov_b64", 100, sgpr(126));
    let head = a.words.len();
    a.vop1("v_readfirstlane_b32", 97, vgpr(57));
    a.words.extend([
        0x7DA4_0000 | 57 << 9 | 97, // v_cmpx_eq_u32 exec, s97, v57
        0xF408_1702, 97 << 25, // s_load_dwordx4 s[92:95], s[4:5], s97
        0xBF8C_C07F, // lgkmcnt(0)
        0xE030_1000, 0x8017_3B3A, // buffer_load_dword v59, v58, s[92:95], 0 offen
        0xBF8C_3F70, // vmcnt(0)
    ]);
    if shared_retry_effect {
        callback_lds(a);
    }
    // Keep the address of the descriptor for lanes still waiting.
    a.sop1("s_andn2_wrexec_b64", 100, sgpr(100));
    let delta = i16::try_from(head as isize - a.words.len() as isize - 1).expect("short retry");
    a.sopp("s_cbranch_execnz", delta as u16);
    a.sop1("s_mov_b64", 126, sgpr(98));
}

/// A shared address makes the return values observable across callbacks.
fn callback_lds(a: &mut crate::fold::Asm) {
    use crate::fold::{int, vgpr};
    a.vop1("v_mov_b32", 60, int(0));
    a.vop1("v_mov_b32", 61, int(1));
    a.words.extend([
        0xD834_0000, 0x0000_3C3C, // ds_write_b32 [v60], v60
        0xBF8C_C07F,
        0xD8D8_0000, 0x3E00_003C, // ds_read_b32 v62, [v60]
        0xBF8C_C07F,
        0xD8C0_0000, 0x3E3D_3E3C, // ds_cmpst_rtn_b32 v62, [v60], v62, v61
        0xBF8C_C07F,
        0xD880_0000, 0x3F00_3D3C, // ds_add_rtn_u32 v63, [v60], v61
        0xBF8C_C07F, // lgkmcnt(0)
    ]);
    a.vop3("v_add_nc_u32", 48, 0, &[vgpr(48), vgpr(62)]);
    a.vop3("v_add_nc_u32", 48, 0, &[vgpr(48), vgpr(63)]);
    a.words.extend([
        0xD8B4_0000, 0x3F00_3D3C, // ds_wrxchg_rtn_b32 v63, [v60], v61
        0xBF8C_C07F,
    ]);
    a.vop3("v_add_nc_u32", 48, 0, &[vgpr(48), vgpr(63)]);
}

fn append_instance_walk(a: &mut crate::fold::Asm, walk: Walk, base: u8) -> u8 {
    use crate::fold::{Asm, Src, int, sgpr, vgpr};
    use crate::gfx10::{self, Encoding};
    let nested = walk == Walk::NestedCandidateBranches;
    let observes = walk.has_child() || matches!(walk, Walk::ObserveCandidate | Walk::RememberLastCandidate | Walk::NestedCandidateBranches);
    let vr = |r: u8| base + r;
    let v = |r| vgpr(vr(r));
    let sr = |r| if base == 0 { r } else {
        match r {
            106..=112 => r - 22,
            _ => r,
        }
    };
    let sc = |r| sgpr(sr(r));
    let jump = |asm: &mut Asm, target: usize| {
        let delta = i16::try_from(target as isize - asm.words.len() as isize - 1).expect("short branch");
        asm.sopp("s_cbranch_scc0", delta as u16);
    };
    let finish_skip = |asm: &mut Asm, branch: usize| {
        let delta = u16::try_from(asm.words.len() - branch - 1).expect("short forward branch");
        asm.words[branch] |= u32::from(delta);
    };
    if base == 0 {
        a.words.extend([0xF408_0402, 0xFA00_0020]); // s_load_dwordx4 s[16:19], s[4:5], 0x20
        if walk == Walk::OverwrittenHighWord {
            a.sop1("s_mov_b32", 17, int(0));
        } else if matches!(walk, Walk::MaskedHighWord | Walk::TruncatedHighWord) {
            let mask = if walk == Walk::MaskedHighWord { 0xffff } else { 0xff };
            a.sop2("s_and_b32", 17, sgpr(17), Src::Lit(mask));
        }
        a.sop2("s_lshr_b64", 20, sgpr(16), int(if walk == Walk::WrongBaseUnits { 7 } else { 8 }));
    }
    a.vop1("v_mov_b32", vr(28), sc(20));
    a.vop1("v_mov_b32", vr(29), sc(21));
    a.vop1("v_mov_b32", vr(30), int(6)); // instance at the root
    a.vop1("v_mov_b32", vr(3), Src::Lit(8.0f32.to_bits()));
    a.vop1("v_mov_b32", vr(4), Src::Lit(2.0f32.to_bits()));
    if base == 0 {
        a.vop3("v_cmp_gt_u32", sr(106), 0, &[sc(0), vgpr(0)]);
        a.vop3("v_cndmask_b32", vr(4), 0, &[int(0), v(4), sc(106)]);
    } else {
        a.vop3("v_and_b32", vr(52), 0, &[int(1), vgpr(0)]);
        a.vop3("v_lshlrev_b32", vr(4), 0, &[int(30), v(52)]);
    }
    for r in [5, 6, 7, 8, 24] {
        a.vop1("v_mov_b32", vr(r), int(0));
    }
    a.vop1("v_mov_b32", vr(9), Src::Lit(1.0f32.to_bits()));
    if observes {
        a.vop1("v_mov_b32", vr(48), int(0));
    }
    for r in [10, 11, 12] {
        a.vop1("v_rcp_f32", vr(r), v(r - 3));
    }
    if base == 0 {
        for (r, word) in [(25, crate::bvh::BOX_SORT), (27, 0x8900_03ff)] {
            a.sop1("s_mov_b32", r, Src::Lit(word));
        }
        a.sop1("s_mov_b32", 24, int(0));
        a.sop1("s_mov_b32", 26, int(-1));
    }
    a.sopp("s_branch", 0);
    let header = a.words.len();
    a.vop3("v_lshlrev_b64", vr(32), 0, &[int(5), v(28)]);
    let node_address = if walk == Walk::SubtractedNode { "v_sub_co_u32" } else { "v_add_co_u32" };
    a.vop3(node_address, vr(1), sr(106), &[v(32), v(30)]);
    a.vop3("v_add_co_ci_u32", vr(2), sr(108), &[v(33), int(0), sc(106)]);
    let addrs = u32::from(base) * 0x0101_0101;
    a.words.extend([0xF19C_9F07, u32::from(sr(24) / 4) << 16 | u32::from(vr(13)) << 8 | u32::from(vr(1)),
        0x0504_0302 + addrs, 0x0908_0706 + addrs, 0x000C_0B0A + (addrs & 0x00ff_ffff)]);
    // Load instance/leaf metadata at (node_pointer & ~7) * 8 + 48.
    a.vop3("v_and_b32", vr(34), 0, &[int(-8), v(1)]);
    a.vop3("v_lshlrev_b32", vr(34), 0, &[int(3), v(34)]);
    a.vop3("v_lshrrev_b32", vr(35), 0, &[int(29), v(1)]);
    a.vop3("v_lshlrev_b32", vr(36), 0, &[int(3), v(2)]);
    a.vop3("v_or_b32", vr(35), 0, &[v(35), v(36)]);
    let load = u32::from(gfx10::opcode(Encoding::Global, "global_load_dwordx4").expect("global load"));
    a.words.extend([0xDC00_8030 | load << 18, 0x007D_0000 | u32::from(vr(40)) << 24 | u32::from(vr(34))]);
    a.vop3("v_lshrrev_b32", vr(36), 0, &[int(3), v(30)]);
    a.vop3("v_and_b32", vr(37), 0, &[int(7), v(30)]);
    a.vop3("v_cmp_eq_u32", sr(106), 0, &[int(6), v(37)]);
    a.vop3("v_cndmask_b32", vr(38), 0, &[int(0), v(30), sc(106)]);
    a.vop3("v_cndmask_b32", vr(39), 0, &[v(30), int(0), sc(106)]);
    a.vop3("v_and_b32", vr(44), 0, &[Src::Lit(0xff00_0000), v(40)]);
    a.vop3("v_mul_i32_i24", vr(45), 0, &[int(0), v(41)]);
    let opacity = if observes { 8 } else { 4 };
    a.vop3("v_and_or_b32", vr(45), 0, &[v(45), int(3), int(opacity)]);
    a.vop3("v_lshlrev_b32", vr(45), 0, &[int(2), v(45)]);
    a.vop3("v_bfi_b32", vr(24), 0, &[int(60), v(45), v(24)]);
    a.vop1("v_rcp_f32", vr(46), v(14));
    a.vop3("v_mul_f32", vr(47), 0, &[v(46), v(13)]);
    a.vop3("v_cmp_le_f32", sr(108), 0, &[int(0), v(47)]);
    a.vop3("v_cmp_lt_f32", sr(110), 0, &[v(47), v(3)]);
    a.sop2("s_and_b64", sr(108), sc(108), sc(110));
    a.sop2("s_andn2_b64", sr(108), sc(108), sc(106));
    if observes {
        a.vop1("v_mov_b32", vr(49), int(0)); // forced nonopaque
        a.sop1("s_mov_b64", sr(50), sc(126));
        a.sop2("s_and_b64", sr(126), sc(126), sc(108));
        a.words.push(0x7DAA_0081 | 49 << 9); // v_cmpx_ne_u32 exec, 1, v49
        let skip_candidate = a.words.len();
        a.sopp("s_cbranch_execz", 0);
        // The live-out observes candidate T without replacing the input TMax.
        if walk.has_child() {
            let t = append_instance_walk(a, Walk::Canonical, 64);
            a.vop3("v_add_nc_u32", 51, 0, &[vgpr(t), v(47)]);
            if matches!(walk, Walk::NestedWaterfall | Walk::NestedWaterfallScalar | Walk::NestedCombination) {
                callback_waterfall(a, walk == Walk::NestedCombination);
                a.vop3("v_add_nc_u32", 51, 0, &[v(51), vgpr(59)]);
                if walk == Walk::NestedWaterfallScalar {
                    a.vop3("v_add_nc_u32", 51, 0, &[v(51), sgpr(97)]);
                }
            }
            a.vop3("v_add_nc_u32", 48, 0, &[v(48), v(51)]);
            if matches!(walk, Walk::NestedExchange | Walk::NestedCombination) {
                a.vop1("v_readfirstlane_b32", 92, vgpr(t));
                a.vop3("v_readlane_b32", 93, 0, &[vgpr(t), int(40)]);
                a.vop3("v_cmp_ne_u32", 94, 0, &[int(0), vgpr(t)]);
                a.sop1("s_bcnt1_i32_b64", 96, sgpr(94));
                a.vop3("v_add_nc_u32", 48, 0, &[v(48), sgpr(92)]);
                a.vop3("v_add_nc_u32", 48, 0, &[v(48), sgpr(93)]);
                a.vop3("v_add_nc_u32", 48, 0, &[v(48), sgpr(96)]);
                a.vop3("v_xor_b32", 57, 0, &[int(32), vgpr(0)]);
                a.vop3("v_lshlrev_b32", 57, 0, &[int(2), vgpr(57)]);
                a.words.extend([0xDACC_0000, 0x3B00_0000 | u32::from(t) << 8 | 57]);
                a.vop3("v_add_nc_u32", 48, 0, &[v(48), vgpr(59)]);
            }
            if matches!(walk, Walk::NestedLds | Walk::NestedCombination) {
                callback_lds(a);
            }
        } else if nested {
            a.vop1("v_mov_b32", vr(51), int(1));
            a.vop3("v_and_b32", vr(52), 0, &[int(1), vgpr(0)]);
            a.vop3("v_cmp_eq_u32", sr(56), 0, &[int(0), v(52)]);
            a.sop1("s_and_saveexec_b64", sr(58), sc(56));
            let skip_even = a.words.len();
            a.sopp("s_cbranch_execz", 0);
            a.vop1("v_mov_b32", vr(51), v(47));
            a.vop3("v_cmp_gt_f32", sr(56), 0, &[v(47), Src::Lit(3.5f32.to_bits())]);
            a.sop1("s_and_saveexec_b64", sr(60), sc(56));
            let skip_far = a.words.len();
            a.sopp("s_cbranch_execz", 0);
            a.vop1("v_mov_b32", vr(51), int(2));
            finish_skip(a, skip_far);
            a.sop1("s_mov_b64", sr(126), sc(60));
            finish_skip(a, skip_even);
            a.sop1("s_mov_b64", sr(126), sc(58));
            a.vop3("v_add_nc_u32", vr(48), 0, &[v(48), v(51)]);
        } else {
            let lhs = if walk == Walk::RememberLastCandidate { 47 } else { 48 };
            a.vop3("v_add_nc_u32", vr(48), 0, &[v(lhs), v(47)]);
        }
        finish_skip(a, skip_candidate);
        a.sop1("s_mov_b64", sr(126), sc(50));
    } else {
        a.vop3("v_cndmask_b32", vr(3), 0, &[v(3), v(47), sc(108)]);
    }
    a.vop3("v_cndmask_b32", vr(28), 0, &[v(28), v(42), sc(106)]);
    a.vop3("v_cndmask_b32", vr(29), 0, &[v(29), v(43), sc(106)]);
    if observes {
        a.vop3("v_cmp_eq_u32", sr(112), 0, &[int(0), v(30)]);
        a.vop3("v_cndmask_b32", vr(30), 0, &[int(0), int(1), sc(112)]);
    } else {
        a.vop1("v_mov_b32", vr(30), int(0)); // triangle at the BLAS root
    }
    if walk == Walk::LoopStore {
        a.words.extend([0xE070_1000, 0x8002_0300]); // observable traversal-loop store
    }
    // All rays in the group visit the same instance and only visit the BLAS
    // when the instance mask permits it. The observing variant walks both
    // triangle kinds of the BLAS node before terminating.
    a.vop3("v_cmp_ne_u32", sr(108), 0, &[int(0), v(44)]);
    a.sop2("s_and_b64", sr(108), sc(108), sc(106));
    if observes {
        a.sop2("s_or_b64", sr(108), sc(108), sc(112));
    }
    a.sopc("s_cmp_eq_u32", sc(108), int(0));
    jump(a, header);
    vr(if observes { 48 } else { 3 })
}

fn single_instance_walk(walk: Walk) -> crate::native::NativeProgram {
    use crate::fold::{Asm, int, sgpr, vgpr};
    let mut a = Asm::default();
    let result = append_instance_walk(&mut a, walk, 0);
    a.vop1("v_mov_b32", 5, vgpr(result));
    a.vop3("v_cmp_gt_u32", 106, 0, &[sgpr(0), vgpr(0)]);
    a.sop1("s_bcnt1_i32_b64", 7, sgpr(106));
    a.vop1("v_mov_b32", 6, sgpr(7));
    a.vop1("v_readfirstlane_b32", 12, vgpr(5));
    a.vop3("v_readlane_b32", 13, 0, &[vgpr(5), int(40)]);
    a.vop1("v_mov_b32", 7, sgpr(12));
    a.vop1("v_mov_b32", 8, sgpr(13));
    a.vop3("v_lshlrev_b32", 9, 0, &[int(4), vgpr(0)]);
    a.words.extend([0xE078_1000, 0x8002_0509]); // store v[5:8]
    let mut native = super::wave64_tests::native(&a.words);
    native.vgprs = if walk.has_child() { 117 } else { 53 };
    if matches!(walk, Walk::NestedLds | Walk::NestedCombination)
        && let crate::native::StageIo::Cs(cs) = &mut native.io
    {
        cs.rsrc2 |= 1 << 15;
    }
    native
}

#[test]
fn recognises_single_instance_triangle_walk_from_isa() {
    check_recognised_walk(Walk::Canonical, "recognised");
}

#[test]
fn recognises_tlas_with_descriptor_metadata_masked_off() {
    check_recognised_walk(Walk::MaskedHighWord, "masked-tlas");
}

#[test]
fn recognises_candidate_callback_with_invariant_extent_from_isa() {
    check_recognised_walk(Walk::ObserveCandidate, "observed");
}

#[test]
fn recognises_candidate_callback_with_nested_exec_branches() {
    check_recognised_walk(Walk::NestedCandidateBranches, "nested-callback");
}

#[test]
fn recognises_nested_query_from_isa() {
    check_recognised_walk(Walk::NestedQuery, "nested-query");
}

#[test]
fn recognises_nested_query_with_descriptor_waterfall() {
    check_recognised_walk(Walk::NestedWaterfall, "nested-waterfall");
}

#[test]
fn rejects_nested_query_with_unproved_callback_effects() {
    let _rt = HwRt::on(true);
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    use super::wave_cfg::{self, Mode};
    for (walk, name, witness) in [
        (Walk::NestedWaterfallScalar, "nested-waterfall-scalar", "s_cbranch_execnz"),
        (Walk::NestedExchange, "nested-exchange", "v_readlane_b32"),
        (Walk::NestedLds, "nested-lds", "ds_cmpst_rtn_b32"),
        (Walk::NestedCombination, "nested-combination", "ds_add_rtn_u32"),
    ] {
        let native = single_instance_walk(walk);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        assert_eq!(insts().filter(|i| i.name() == "image_bvh64_intersect_ray").count(), 2);
        assert!(insts().any(|i| i.name() == witness));
        if walk == Walk::NestedCombination {
            for op in ["ds_cmpst_rtn_b32", "ds_wrxchg_rtn_b32", "ds_add_rtn_u32"] {
                assert!(insts().any(|i| i.name() == op), "{op}");
            }
        }
        if matches!(walk, Walk::NestedWaterfallScalar | Walk::NestedCombination) {
            let st = structure::structure(&p).expect("structure the retry");
            let descriptors = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("track descriptor selection");
            assert_eq!(descriptors.waterfall.compares.len(), 1);
            assert_eq!(descriptors.waterfall.reads.len(), 1);
        }
        if let Some(output) = std::env::var_os("XORCIST_LIFTED_QUERY_OUTPUT") {
            std::fs::write(std::path::PathBuf::from(output).join(format!("{name}.isa")), &native.code)
                .expect("save nested traversal machine code");
        }
        for mode in [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective] {
            let error = wave_cfg::emit(&container, &native, &p, mode).unwrap_err();
            let reason = match (walk, mode) {
                (Walk::NestedWaterfallScalar | Walk::NestedCombination, Mode::Native) => "callback has a cycle",
                (Walk::NestedWaterfallScalar | Walk::NestedCombination, _) => "uniform loop exits",
                (Walk::NestedLds, Mode::PairedBaseline | Mode::PairedSelective) => "common path to the exchange",
                _ => "callback can require wave participation",
            };
            assert!(error.to_string().contains(reason), "{name} {mode:?}: {error}");
            eprintln!("{name} {mode:?}: {error}");
        }
    }
}

#[test]
fn rejects_a_callback_that_observes_the_last_candidate() {
    let _rt = HwRt::on(true);
    let native = single_instance_walk(Walk::RememberLastCandidate);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let result = super::wave_cfg::emit(&container, &native, &p, super::wave_cfg::Mode::Native);
    assert!(result.is_err(), "last-candidate output changes if DXR visits in a different order");
}

fn check_recognised_walk(walk: Walk, output_name: &str) {
    let _rt = HwRt::on(true);
    use super::wave_cfg::{self, Mode};
    let native = single_instance_walk(walk);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let output = std::env::var_os("XORCIST_LIFTED_QUERY_OUTPUT").map(std::path::PathBuf::from);
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref());
    let queries = if walk.has_child() { 2 } else { 1 };
    if let Some(output) = &output {
        std::fs::write(output.join(format!("{output_name}.isa")), &native.code)
            .expect("save traversal machine code");
    }
    for (mode, name) in [(Mode::Native, "native"), (Mode::PairedBaseline, "paired"), (Mode::PairedSelective, "selective")] {
        let mut variant = wave_cfg::emit(&container, &native, &p, mode)
            .unwrap_or_else(|error| panic!("{mode:?}: {error}"));
        assert_eq!(variant.shader.ray_queries.lifted(), queries);
        assert_eq!(variant.shader.ray_queries.tlas_srvs, [(SLOT_TLAS_BASE, 1, 8)]);
        if let Ok(validator) = &mut validator {
            validator.validate(&mut variant.shader.dxil).expect("valid automatically lifted DXIL");
        }
        if let Some(output) = &output {
            std::fs::write(output.join(format!("{output_name}-{name}.dxil")), &variant.shader.dxil)
                .expect("save automatically lifted DXIL");
        }
    }
}

#[test]
fn native_traversal_refuses_an_observable_loop_store_and_a_wrong_tlas_base_unit() {
    let _rt = HwRt::on(true);
    use super::wave_cfg::{self, Mode};
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    for (case, native) in [
        ("observable store", single_instance_walk(Walk::LoopStore)),
        ("wrong address units", single_instance_walk(Walk::WrongBaseUnits)),
        ("overwritten descriptor word", single_instance_walk(Walk::OverwrittenHighWord)),
        ("truncated descriptor address", single_instance_walk(Walk::TruncatedHighWord)),
        ("wrong node arithmetic", single_instance_walk(Walk::SubtractedNode)),
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let error = wave_cfg::emit(&container, &native, &p, Mode::Native).unwrap_err();
        assert!(matches!(error, crate::ShaderError::NativeTraversalUnavailable { .. }), "{case}: {error}");
    }
}

/// A GFX10/SSA input for checking the lowering boundary. The synthetic loop
/// deliberately does not implement the guest BVH format. The fixture supplies
/// only the recogniser's result, so the real lifter owns all DXIL control flow.
#[test]
fn experimental_cfg_lifts_queries_and_rejoins_before_ballot() {
    use super::wave_cfg::{self, Mode};

    let before = [
        0x7E02_02FF, 0x4000_0000, // v1 = 2.0 (miss)
        0x7E04_0280, // v2 = 0.0
        0x7E06_02F2, // v3 = 1.0
        0x7E08_02FF, 0x4100_0000, // v4 = 8.0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0x0202_0280, // v_cndmask_b32 v1, 0.0, v1, vcc
    ];
    let opaque = [
        0x7E0A_0280, // v5 = placeholder for the lifted live-out
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_FFFD, // s_cbranch_scc0 back to the placeholder
    ];
    let candidates = [
        0x7E0A_0280, // v5 = placeholder for committed status
        0x7E14_0280, // v10 = placeholder for candidate T
        0x7E16_0280, // v11 = placeholder for previous committed T
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF84_FFFA, // s_cbranch_scc0 back to the placeholder
    ];
    let after = [
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x7E0C_0207, // v_mov_b32 v6, s7
        0x7E1E_0305, // v_mov_b32 v15, v5: check uniformity through a copy
        0x7E18_050F, // v_readfirstlane_b32 s12, v15
        0xD760_000D, 0x0001_5105, // v_readlane_b32 s13, v5, 40
        0x7E0E_020C, // v_mov_b32 v7, s12
        0x7E10_020D, // v_mov_b32 v8, s13
        0x341A_0084, // v_lshlrev_b32 v13, 4, v0
        0xE078_1000, 0x8002_050D, // buffer_store_dwordx4 v[5:8], v13, s[8:11], 0 offen
    ];
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let _fixture = lower::rayquery::fixture_plan();
    let output = std::env::var_os("XORCIST_LIFTED_QUERY_OUTPUT").map(std::path::PathBuf::from);
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref());
    for (shape, traversal) in [("opaque", opaque.as_slice()), ("candidates", candidates.as_slice())] {
        let mut words = before.to_vec();
        words.extend([0x7E12_0280, 0xBF82_0000]); // v9 = 0, branch to the traversal loop
        words.extend(traversal);
        if shape == "candidates" {
            words.push(0x7E0A_0309); // v_mov_b32 v5, v9: export the number of callbacks
        }
        words.extend(after);
        let native = super::wave64_tests::native(&words);
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        for (mode, name) in [(Mode::Native, "native"), (Mode::PairedBaseline, "paired"), (Mode::PairedSelective, "selective")] {
            let mut report = wave_cfg::emit(&container, &native, &program, mode)
                .unwrap_or_else(|error| panic!("{shape} {mode:?}: {error}"));
            assert_eq!(report.shader.ray_queries.lifted(), 1);
            assert_eq!(report.retired_exchange_fences, 0, "guest loop is cyclic");
            if let Ok(validator) = &mut validator {
                validator.validate(&mut report.shader.dxil).expect("valid lifted DXIL");
            }
            if let Some(output) = &output {
                std::fs::write(output.join(format!("lifted-{shape}-{name}.dxil")), &report.shader.dxil)
                    .expect("save lifted DXIL");
            }
        }
    }
    let mut bad = before.to_vec();
    bad.extend([0x7E12_0280, 0xBF82_0000]);
    bad.extend(&candidates[..3]);
    bad.push(0xBF8A_0000); // s_barrier inside the candidate callback
    bad.extend(&candidates[3..5]);
    bad.extend([0xBF84_FFF9, 0x7E0A_0309]);
    bad.extend(after);
    let native = super::wave64_tests::native(&bad);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    for mode in [Mode::PairedBaseline, Mode::PairedSelective] {
        let error = wave_cfg::emit(&container, &native, &program, mode).unwrap_err();
        assert!(error.to_string().contains("callback can require wave participation"), "{error}");
    }
}

/// `TEST_HW_RT` set for the scope (and the host's 32-lane waves, as NVIDIA's).
struct HwRt(Option<bool>, Option<u32>);

impl HwRt {
    fn on(on: bool) -> Self {
        Self(TEST_HW_RT.replace(Some(on)), lower::TEST_HOST_WAVE.replace(Some(32)))
    }
}

impl Drop for HwRt {
    fn drop(&mut self) {
        TEST_HW_RT.set(self.0);
        lower::TEST_HOST_WAVE.set(self.1);
    }
}

fn lowered(words: &[u32]) -> Result<(Vec<u8>, super::RayQueries), crate::ShaderError> {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    assert!(l.tlas_srvs.is_empty() || l.ray_queries.lifted() > 0);
    Ok((l.dxil, l.ray_queries))
}

/// `TEST_MISS` set for the scope (as `VICTORY_BVH_MISS=1`).
struct Miss(bool);

impl Miss {
    fn on() -> Self {
        Self(super::lower::intersect::TEST_MISS.replace(true))
    }
}

impl Drop for Miss {
    fn drop(&mut self) {
        super::lower::intersect::TEST_MISS.set(self.0);
    }
}

#[test]
fn uncaptured_native_traversal_rejects_both_node_test_forms_while_software_walks() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        {
            let _g = HwRt::on(false);
            let (walk, counters) = lowered(&words).expect("software traversal");
            assert_eq!(counters, super::RayQueries::default());
            let _m = Miss::on();
            let (miss, _) = lowered(&words).expect("explicit software diagnostic");
            assert_ne!(miss, walk, "wide={wide}: software traversal is retained");
        }
        let _g = HwRt::on(true);
        assert!(matches!(
            lowered(&words),
            Err(crate::ShaderError::NativeTraversalUnavailable { .. })
        ), "wide={wide}: unlifted traversal must not emit a shader");
    }
}

#[test]
fn disabling_native_lift_does_not_authorize_synthetic_results() {
    let _g = HwRt::on(true);
    let old = super::TEST_HW_RT_LIFT.replace(Some(false));
    let out = lowered(&program(true, WHOLE));
    super::TEST_HW_RT_LIFT.set(old);
    assert!(matches!(out, Err(crate::ShaderError::NativeTraversalUnavailable { .. })));
}

/// A compute program as `emit_ray_query` builds one: the handle allocated in
/// the entry block, `TraceRayInline` on the structure at [`SLOT_TLAS_BASE`],
/// a `Proceed` loop committing non-opaque triangles, the committed getters,
/// stored to the root UAV `u0`.
fn ray_query_program() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let zero = s.m.i32(0);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let (ox, oy, oz) = (f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0));
    let (dx, dy, dz) = (f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0));
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    s.ray_query_trace_inline(entry, rq, tlas, zero, mask, [ox, oy, oz], tmin, [dx, dy, dz], tmax);
    let (head, body, commit, latch, done) =
        (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(entry, Term::Br(head));
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, body, done));
    let kind = s.ray_query_state_i32(body, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(body, pred::EQ, kind, zero);
    s.m.terminate(body, Term::CondBr(triangle, commit, latch));
    s.ray_query_commit_non_opaque(commit, rq);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));
    let i32t = s.t.i32;
    let void = s.t.void;
    let status = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let u = s.ray_query_state_vec_f32(done, rq, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, 0);
    let u = s.m.cast(done, Cast::Bitcast, u, i32t);
    let front = s.ray_query_state_i1(done, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
    let front = s.m.cast(done, Cast::ZExt, front, i32t);
    let instance = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_INSTANCE_ID);
    let row = s.ray_query_state_matrix_f32(done, rq, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
    let row = s.m.cast(done, Cast::Bitcast, row, i32t);
    let undef = s.m.undef(i32t);
    let (mask4, align) = (s.m.i8(15), s.m.i32(4));
    let (at0, at16) = (s.m.i32(0), s.m.i32(16));
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at0, undef, status, t, u, front, mask4, align]);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at16, undef, instance, row, zero, zero, mask4, align]);
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Cs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TLAS_BASE],
        root_uavs: vec![0],
        root_indexed_views: Vec::new(),
        ray_queries: super::RayQueries {
            tlas_srvs: vec![(SLOT_TLAS_BASE, 1, 0)],
            found: [1, 0],
            lifted: [1, 0],
            why: None,
        },
    }
}

#[test]
fn a_ray_query_program_declares_inline_ray_tracing() {
    let cs = ray_query_program();
    let c = crate::dxbc::Container::parse(&cs.dxil).expect("a container");
    let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().expect("8 bytes"));
    assert_ne!(features & 0x10_0000, 0, "SFI0 declares Raytracing_Tier_1_1");
}

#[test]
fn a_ray_query_program_validates_and_makes_a_pipeline_on_warp() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_RAYTRACING_TIER_1_1,
    };
    let mut cs = ray_query_program();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut cs.dxil).expect("dxil.dll accepts the RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
    let host = super::host::Host::new(true).expect("WARP");
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: the query writes the structure of the given size.
    let tier = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    }
    .is_ok()
        && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !tier {
        eprintln!("WARP without DXR 1.1 here: pipeline not made");
        return;
    }
    host.compute_pipeline(&cs).expect("a compute pipeline with the structure as root SRV t230");
}

/// `cargo test -p victory-shader --features host rayquery_tests -- --ignored --nocapture`
/// with `VICTORY_KNOWN_SHADERS` the path of a local `known-shaders.bin`.
#[test]
#[ignore = "reads a local shader cache of the title (VICTORY_KNOWN_SHADERS)"]
fn the_local_shader_cache_lifts_its_ray_queries() {
    let Some(path) = std::env::var_os("VICTORY_KNOWN_SHADERS") else {
        eprintln!("VICTORY_KNOWN_SHADERS not set: skipped");
        return;
    };
    let bytes = std::fs::read(&path).expect("the shader cache");
    let _g = HwRt::on(true);
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let (mut programs, mut whole, mut partly, mut none, mut failed, mut invalid) = (0, 0, 0, 0, 0, 0);
    let (mut found, mut lifted) = ([0u32; 2], [0u32; 2]);
    let mut reasons: std::collections::BTreeMap<String, u32> = Default::default();
    let mut pos = 0;
    while pos + 37 <= bytes.len() {
        let hash = &bytes[pos + 1..pos + 9];
        let len = u32::from_le_bytes(bytes[pos + 33..pos + 37].try_into().expect("4")) as usize;
        pos += 37;
        let Some(container) = bytes.get(pos..pos + len) else { break };
        pos += len;
        let Ok(c) = crate::dxbc::Container::parse(container) else { continue };
        let Some(part) = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)) else {
            continue;
        };
        let Ok(natives) = crate::native_programs(part.data) else { continue };
        let walks = natives.iter().filter(|n| n.stage == HwStage::Cs).any(|n| {
            crate::gfx10::decode(&n.code).is_ok_and(|insts| {
                insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
            })
        });
        if !walks {
            continue;
        }
        programs += 1;
        let short: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        match super::translate(container) {
            Ok(mut hs) => {
                let rq = &hs.ray_queries;
                for k in 0..2 {
                    found[k] += u32::from(rq.found[k]);
                    lifted[k] += u32::from(rq.lifted[k]);
                }
                if let Some(why) = &rq.why {
                    *reasons.entry(why.clone()).or_default() += 1;
                }
                let (n, m) = (rq.lifted(), rq.found());
                match (n, m) {
                    (0, _) => none += 1,
                    (n, m) if n == m => whole += 1,
                    _ => partly += 1,
                }
                eprintln!("{short} lifted {n} of {m} (bvh64 {}/{}, bvh32 {}/{}) {:?}", rq.lifted[0], rq.found[0], rq.lifted[1], rq.found[1], rq.why);
                if n > 0
                    && let Some(v) = v.as_mut()
                    && let Err(e) = v.validate(&mut hs.dxil)
                {
                    invalid += 1;
                    eprintln!("  {short} does not validate: {e}");
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("{short} not translated: {e}");
            }
        }
    }
    eprintln!(
        "ray-tracing programs {programs}: all lifted {whole}, partly {partly}, none {none}, not translated {failed}, lifted not validating {invalid}; loops bvh64 {}/{}, bvh32 {}/{}",
        lifted[0], found[0], lifted[1], found[1]
    );
    for (why, n) in &reasons {
        eprintln!("  {n:5} {why}");
    }
    assert_eq!(invalid, 0, "every lifted program validates");
}
