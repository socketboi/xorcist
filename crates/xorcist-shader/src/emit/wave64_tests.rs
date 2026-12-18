//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
pub(super) fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false).map(|(shader, _)| shader)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    Ok((shader, lowered.wave_size))
}

#[test]
fn backward_permute_wraps_within_its_half_and_zeros_inactive_sources() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    if let Some(host) = &host {
        // SAFETY: the feature, output type and size agree.
        unsafe {
            host.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut waves).cast(),
                    size_of_val(&waves) as u32,
                )
                .unwrap();
        }
    }
    for threads in [64, 128] {
        let code = [
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A04_00A0, // v_xor_b32 v2, 32, v0
            0x3404_0482, // v_lshlrev_b32 v2, 2, v2
            0x7E06_0280, // v_mov_b32 v3, 0
            0x4A08_008D, // v_add_nc_u32 v4, 13, v0
            0x7D82_0000, // v_cmp_lt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xDACC_0004,
            0x0300_0402, // ds_bpermute_b32 v3, v2, v4 offset:4
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xE070_1000,
            0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0
        ];
        let native = native_of(&code, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        for width in [32, 64] {
            let shader = lowered_on(&native, &p, &HashSet::new(), width).expect("permute translation");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                v.validate(&mut shader.dxil.clone()).expect("permute DXIL");
            }
            let Some(host) = &host else { continue };
            if !waves.WaveOps.as_bool()
                || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&width)
            {
                continue;
            }
            let (root, pso) = host.compute_pipeline(&shader).expect("permute pipeline");
            for threshold in [0, 10, 31, 32, 53, 63, 101] {
                let mut words = vec![0; shader.user_data_dwords() as usize];
                words[0] = threshold;
                let actual = host
                    .dispatch(&root, &pso, &Dispatch {
                        roots: vec![(0, Root::Constants(words))],
                        views: &[View::RawUav(threads)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    })
                    .unwrap();
                let expected: Vec<_> = (0..threads)
                    .map(|lane| {
                        let source = (lane & !31) | ((lane + 1) & 31);
                        if lane > threshold && source > threshold {
                            source + 13
                        } else {
                            0
                        }
                    })
                    .collect();
                assert_eq!(
                    actual[0], expected,
                    "threshold {threshold}, {threads} threads, wave {width}"
                );
            }
            eprintln!("permute GPU readback passed for {threads} threads at width {width}");
        }
    }
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

#[test]
fn a_later_half_wave_exchange_preserves_an_earlier_unread_result() {
    let mut words = vec![
        0xD760_000E, 0x0001_0B00, // v_readlane_b32 s14, v0, 5
        0xD760_000F, 0x0001_5100, // v_readlane_b32 s15, v0, 40
        0x7E0E_0300,              // v_mov_b32 v7, v0
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend([
        0x7E04_020E, 0x7E06_020F, 0x7E08_0207, // s14, s15 and s7 to v2..v4
        0x341E_0084,                          // v_lshlrev_b32 v15, 4, v0
    ]);
    for (i, reg) in [2, 3, 4, 0].into_iter().enumerate() {
        // Store each result at this lane's 16-byte output record.
        words.extend([0xE070_1000 | (4 * i as u32), 0x8002_000F | (reg << 8)]);
    }
    let native = native(&words);
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let shader = lowered(&native, &p, &HashSet::new()).unwrap();
    let Some(text) = super::tests::dump_dxil(&shader.dxil) else {
        eprintln!("no DXC disassembler");
        return;
    };
    // This group contains one logical wave and the guest declares no LDS. Each
    // broadcast uses word zero; the reduction writes the two partial results
    // to words zero and one. Take the arrays from the actual DXIL pointers.
    let mut arrays = std::collections::HashMap::new();
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    for line in text.lines().map(str::trim) {
        let Some((op, pointer)) = line.split_once("addrspace(3)* ") else { continue };
        let pointer = pointer.split(',').next().unwrap();
        if let Some((result, _)) = op.split_once(" = getelementptr ") {
            arrays.insert(result, pointer);
        } else if op.starts_with("store i32 %") {
            writes.push(arrays[pointer]);
        } else if op.contains(" = load i32, ") {
            reads.push(arrays[pointer]);
        }
    }
    let [first, second, reduction] = writes[..] else { panic!("exchange stores: {writes:?}") };
    let [a, b, lo, hi] = reads[..] else { panic!("exchange loads: {reads:?}") };
    // Fault injection: issue all three sites' writes before reading any site.
    let mut lds = std::collections::HashMap::new();
    for (location, value) in [((first, 0), 5), ((second, 0), 40), ((reduction, 0), 31), ((reduction, 1), 63)] {
        lds.insert(location, value);
    }
    assert_eq!([lds[&(a, 0)], lds[&(b, 0)], lds[&(lo, 0)], lds[&(hi, 1)]], [5, 40, 31, 63]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    dispatched_words(shader, constants, 1).map(|words| words[0])
}

/// The first `dwords` dwords of the UAV after `shader` ran with root constants `constants`;
/// none without a device that takes it.
fn dispatched_words(shader: &HostShader, constants: &[u32], dwords: u32) -> Option<Vec<u32>> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..dwords as usize].to_vec())
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `XORCIST_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 64-bit mask the program does not track, read as a number by a select, in a console wave of
/// 64 that runs as two host waves of 32 (the DPP move makes it take the console's lanes, so the
/// halves form): `v_cndmask_b32` reads s[2:3] (root constants), so each lane takes its own bit of
/// it, lanes 32-63 the high dword's. Their host lane numbers are 0-31 in the second host wave, so
/// they must be numbered by their console lane, not by the host lane.
#[test]
fn lanes_past_32_take_the_high_dword_of_a_mask_held_as_a_number() {
    let words = [
        0x7E0E_02FA,
        0xFFFF_B100, // v_mov_b32_dpp v7, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        0xD501_0005,
        0x0009_0280, // v_cndmask_b32 v5, 0, 1, s[2:3]
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    for (lo, hi) in [(0x5555_0F0F, 0xA0F0_1234), (u32::MAX, 0), (0, u32::MAX)] {
        let Some(out) = dispatched_words(&shader, &[0, 0, lo, hi], 64) else {
            return;
        };
        for lane in 0..64u32 {
            let bit = if lane < 32 {
                (lo >> lane) & 1
            } else {
                (hi >> (lane - 32)) & 1
            };
            assert_eq!(
                out[lane as usize], bit,
                "lane {lane} of the mask {hi:08x}{lo:08x}"
            );
        }
    }
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/Xorcist bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (shader, _) = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The wave size a lowering of `native` at a host of 32-lane waves asks for, and the shader.
fn lowered_with_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> (Option<u32>, HostShader) {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    (lowered.wave_size, shader)
}

/// Two console waves in a group of 128 threads, each run as two host waves of 32. Lane t goes
/// round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that of lane
/// t ^ 63 (in the other host wave of its console wave) with no barrier between, as one console
/// wave may; after the loop every lane adds lane 63's sum (`v_readlane_b32`). The loop's back
/// edge is taken as the console takes it, by each console wave as a whole, and the two console
/// waves go round 4 and 8 times: their host waves meet per console wave
/// ([`lower::with_pair_meetings`]). A group barrier in the loop would wait for the threads of
/// the console wave that left it (`CS_DefragHeap_ComputeRelocations`, groups of 128, whose
/// console waves walk a heap each its own way).
#[test]
fn console_waves_of_one_group_meet_on_their_own_in_loops_of_their_own() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    // per lane, the loop's LDS write and read stand where not every lane runs: still 64 lanes,
    // and the lowering names the loop
    lower::take_needs();
    let (wave, _) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(64));
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::with_pair_meetings(|| lower::branches_around(&st, &needs)), Some(vec![back]));
    // the back edge taken per console wave: waves of 32, meeting per console wave
    let wide = HashSet::from([back]);
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &wide));
    assert_eq!(wave, Some(32));
    assert!(lower::take_needs().is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: each wave's lanes in step, writes before reads
    let console = |s0: u32| {
        let mut out = [0u32; 128];
        let mut lds = [0u32; 128];
        for w in 0..2u32 {
            let lanes = 64 * w..64 * w + 64;
            let mut sum: Vec<u32> = lanes.clone().map(|t| s0.wrapping_add(t)).collect();
            for round in 0..8 {
                let on: Vec<u32> = lanes.clone().filter(|t| round < (t >> 4) + 1).collect();
                if on.is_empty() {
                    break;
                }
                for &t in &on {
                    lds[t as usize] = sum[(t - 64 * w) as usize];
                }
                for &t in &on {
                    let k = (t - 64 * w) as usize;
                    sum[k] = sum[k].wrapping_add(lds[(t ^ 63) as usize]);
                }
            }
            let last = sum[63];
            for t in lanes {
                out[t as usize] = sum[(t - 64 * w) as usize].wrapping_add(last);
            }
        }
        out
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for s0 in [0u32, 1000, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = console(s0);
        assert_eq!(&out[0][..128], &want[..], "s0 = {s0:#x}");
    }
    eprintln!("ran on the hardware device: both console waves' loops, as the console runs them");
}

/// Runs `shader` (one 64-thread group, one raw UAV of `out_dwords` dwords, root constant `s0`)
/// on both the hardware SM 6.6 device (when waves are 32) and WARP, returning `(label, words)`.
fn run_group64_on_hosts(shader: &HostShader, s0: u32, out_dwords: u32) -> Vec<(&'static str, Vec<u32>)> {
    let mut ran = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{label} device rejected compute pipeline (WaveSize(32)?): {e}; skipped");
                continue;
            }
        };
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(out_dwords)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        ran.push((label, out[0][..out_dwords as usize].to_vec()));
    }
    ran
}

/// One 64-thread console wave on a 32-lane host: half-wave 0 (lanes 0..31) runs 2 rounds of a
/// per-lane loop while half-wave 1 (lanes 32..63) runs 4 rounds, writing each lane's LDS dword
/// and reading partner `t ^ 63` in the other half without a barrier. Tested for both a 1-block
/// loop (`head == latch`) and a 2-block loop (`head -> latch`, write in `head`, read in `latch`,
/// where treating `latch` as all-lane previously inserted deadlocking group barriers inside the
/// divergent loop). Un-widened lowering must keep `wave == 64` and name `latch`; widened lowering
/// must emit `wave == 32`, validate, and match the console on hardware and WARP.
#[test]
fn one_console_wave_divergent_loop_lds_widens_for_one_and_two_block_loops() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        let mut words = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0x2C0E_0085, // v_lshrrev_b32 v7, 5, v0: 0 (lanes 0..31), 1 (lanes 32..63)
            0x340E_0E81, // v_lshlrev_b32 v7, 1, v7: 0 or 2
            0x4A0E_0E82, // v_add_nc_u32 v7, 2, v7: 2 rounds vs 4 rounds
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
        ];
        let head_word = words.len();
        words.extend_from_slice(&[
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
        ]);
        if two_blocks {
            words.extend_from_slice(&[
                0xBF82_0001, // s_branch +1 (splits head -> latch)
                0xBF80_0000, // s_nop 0
            ]);
        }
        words.extend_from_slice(&[
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A04_0902, // v_add_nc_u32 v2, v2, v4
            0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
            0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5
        ]);
        let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
        words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
        words.extend_from_slice(&[
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ]);
        let mut native = native_of(&words, true, 64);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let write_blk = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "ds_write_b32"))
            .expect("write block");
        let latch = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
            .expect("latch block");
        assert_eq!(write_blk != latch, two_blocks);

        lower::take_needs();
        let (wave, _) = lowered_with_wave(&native, &p, &HashSet::new());
        assert_eq!(wave, Some(64), "two_blocks={two_blocks}: un-widened loop must not split at wave32");
        let needs = lower::take_needs();
        let st = structure::structure(&p).expect("structure");
        assert_eq!(lower::branches_around(&st, &needs), Some(vec![latch]));

        let wide = HashSet::from([latch]);
        let (wave, shader) = lowered_with_wave(&native, &p, &wide);
        assert_eq!(wave, Some(32));
        assert!(lower::take_needs().is_empty());
        if let Some(v) = &mut validator {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }

        let console = |s0: u32| {
            let mut sum: Vec<u32> = (0..64u32).map(|t| s0.wrapping_add(t)).collect();
            let mut lds = [0u32; 64];
            for round in 0..4u32 {
                let on: Vec<usize> = (0..64usize)
                    .filter(|&t| round < if t < 32 { 2 } else { 4 })
                    .collect();
                for &t in &on {
                    lds[t] = sum[t];
                }
                for &t in &on {
                    sum[t] = sum[t].wrapping_add(lds[t ^ 63]);
                }
            }
            sum
        };
        for s0 in [0u32, 37, 0xFFFF_FE00] {
            let want = console(s0);
            let ran = run_group64_on_hosts(&shader, s0, 64);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                assert_eq!(got, want, "{label}, two_blocks={two_blocks}, s0={s0:#x}");
                if s0 == 0 {
                    eprintln!("ran divergent LDS loop (two_blocks={two_blocks}) on {label}");
                }
            }
        }
    }
}

/// One 64-thread console wave on a 32-lane host: half-wave 0 (lanes 0..31) runs 2 rounds while
/// half-wave 1 (lanes 32..63) runs 4 rounds of a loop containing cross-half wave reduction
/// (`WAVE_OR_V7_TO_S7`), cross-half `v_readfirstlane_b32`, or cross-half 64-bit wave ballot
/// (`s_bcnt1_i32_b64 exec`), in both 1-block (`head == latch`) and 2-block (`head -> latch`)
/// forms. Un-widened lowering must refuse and name `latch`; widened lowering must validate and
/// produce exact 64-lane results on hardware (including rounds 2..3 where only half 1 is active).
#[test]
fn one_console_wave_divergent_loop_wave_ops_widen_for_one_and_two_block_loops() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        for kind in ["reduction", "firstlane", "ballot"] {
            let mut words = vec![
                0x3406_0082, // v_lshlrev_b32 v3, 2, v0: byte offset 4 * t
                0x7E08_0280, // v_mov_b32 v4, 0: accumulator
                0x7E0A_0280, // v_mov_b32 v5, 0: round counter
                0x2C0C_0085, // v_lshrrev_b32 v6, 5, v0: 0 or 1
                0x340C_0C81, // v_lshlrev_b32 v6, 1, v6: 0 or 2
                0x4A0C_0C82, // v_add_nc_u32 v6, 2, v6: 2 rounds (half 0) vs 4 rounds (half 1)
                0x7E10_0281, // v_mov_b32 v8, 1
            ];
            if kind == "firstlane" {
                // Make the shader cross 32-lane halves so `v_readfirstlane_b32` exchanges halves.
                words.extend_from_slice(&[
                    0xD765_000A,
                    0x0001_007E, // v_mbcnt_lo_u32_b32 v10, exec_lo, 0
                ]);
            }
            words.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
            let head_word = words.len();
            words.extend_from_slice(&[
                0x2C0E_0081, // v_lshrrev_b32 v7, 1, v0
                0x340E_1107, // v_lshlrev_b32 v7, v7, v8: 1 << (t >> 1)
            ]);
            if two_blocks {
                words.extend_from_slice(&[
                    0xBF82_0001, // s_branch +1 (splits head -> latch)
                    0xBF80_0000, // s_nop 0
                ]);
            }
            words.push(0x3408_0881); // v_lshlrev_b32 v4, 1, v4
            match kind {
                "reduction" => {
                    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
                    words.push(0x3A08_0807); // v_xor_b32 v4, s7, v4
                }
                "firstlane" => {
                    words.extend_from_slice(&[
                        0x4A12_00FF,
                        100,         // v_add_nc_u32 v9, 100, v0
                        0x7E0C_0509, // v_readfirstlane_b32 s6, v9
                        0x4A08_0806, // v_add_nc_u32 v4, s6, v4
                    ]);
                }
                "ballot" => {
                    words.extend_from_slice(&[
                        0xBE87_107E, // s_bcnt1_i32_b64 s7, exec
                        0x4A08_0807, // v_add_nc_u32 v4, s7, v4
                    ]);
                }
                _ => unreachable!(),
            }
            words.extend_from_slice(&[
                0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
                0x7DA8_0B06, // v_cmpx_gt_u32 exec, v6, v5
            ]);
            let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
            words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
            words.extend_from_slice(&[
                0xBEFE_040E, // s_mov_b64 exec, s[14:15]
                0xE070_1000,
                0x8002_0403, // buffer_store_dword v4, v3, s[8:11], 0 offen
            ]);
            let native = native_of(&words, true, 64);
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let latch = (0..p.blocks.len())
                .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
                .expect("latch block");

            lower::take_needs();
            let per_lane = lowered(&native, &p, &HashSet::new());
            let want_err = match kind {
                "reduction" => "a wave reduction where not every lane runs",
                "firstlane" => "a first-lane read where not every lane runs",
                "ballot" => lower::DIVERGENT_MASK_EXCHANGE,
                _ => unreachable!(),
            };
            assert!(
                matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == want_err),
                "two_blocks={two_blocks}, kind={kind}: {:?}",
                per_lane.err()
            );
            let needs = lower::take_needs();
            let st = structure::structure(&p).expect("structure");
            assert_eq!(lower::branches_around(&st, &needs), Some(vec![latch]));

            let shader = lowered(&native, &p, &HashSet::from([latch])).expect("widened lower");
            if let Some(v) = &mut validator {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }

            let mut want = vec![0u32; 64];
            for round in 0..4u32 {
                let first_lane = if round < 2 { 100u32 } else { 132u32 };
                let wave_or = if round < 2 { u32::MAX } else { 0xFFFF_0000 };
                let active = if round < 2 { 64u32 } else { 32u32 };
                for (t, acc) in want.iter_mut().enumerate() {
                    if round < if t < 32 { 2 } else { 4 } {
                        *acc = match kind {
                            "reduction" => acc.wrapping_shl(1) ^ wave_or,
                            "firstlane" => acc.wrapping_shl(1).wrapping_add(first_lane),
                            "ballot" => acc.wrapping_shl(1).wrapping_add(active),
                            _ => unreachable!(),
                        };
                    }
                }
            }
            let ran = run_group64_on_hosts(&shader, 0, 64);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                assert_eq!(got, want, "{label}, two_blocks={two_blocks}, kind={kind}");
                eprintln!(
                    "ran divergent wave-op loop (two_blocks={two_blocks}, kind={kind}) on {label}"
                );
            }
        }
    }
}

/// `CS_SortRayTiles`-style looped LDS atomics (`ds_add_rtn_u32` and `ds_add_u32`) after an
/// `s_barrier` in a 64-thread Wave64 shader with divergent iteration counts across halves and
/// lanes that skip the loop completely (`t >= s0`), for both 1-block and 2-block loops: lowers
/// directly to `wave == 32` without widening, emits fence-only `dx.op.barrier` (`mode == 8`)
/// inside the loop, validates, and produces exact reservations and totals on hardware and WARP.
#[test]
fn cs_sort_ray_tiles_divergent_loop_atomics_stay_wave32_with_fence_only() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        let mut words = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x7E04_0280, // v_mov_b32 v2, 0: bin 0 byte offset
            0x7E14_0284, // v_mov_b32 v10, 4: bin 1 byte offset
            0x7E12_02C1, // v_mov_b32 v9, -1: sentinel for lanes that skip the loop
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2: zero LDS before the barrier
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x2C0C_0085, // v_lshrrev_b32 v6, 5, v0: 0 (lanes 0..31) or 1 (lanes 32..63)
            0x340E_0C81, // v_lshlrev_b32 v7, 1, v6
            0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7: 0 or 3
            0x4A0C_0C82, // v_add_nc_u32 v6, 2, v6: 2 rounds (half 0) vs 5 rounds (half 1)
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: lanes below s0 enter the loop
        ];
        let skip_branch = words.len();
        words.push(0); // patched to s_cbranch_execz after_loop
        words.extend_from_slice(&[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E10_0281, // v_mov_b32 v8, 1
        ]);
        let head_word = words.len();
        words.extend_from_slice(&[
            0xD880_0000,
            0x0900_0802, // ds_add_rtn_u32 v9, v2, v8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ]);
        if two_blocks {
            words.extend_from_slice(&[
                0xBF82_0001, // s_branch +1 (splits head -> latch)
                0xBF80_0000, // s_nop 0
            ]);
        }
        words.extend_from_slice(&[
            0xD800_0000,
            0x0000_080A, // ds_add_u32 v10, v8
            0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
            0x7DA8_0B06, // v_cmpx_gt_u32 exec, v6, v5
        ]);
        let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
        words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
        let after_loop = words.len();
        words[skip_branch] = 0xBF88_0000 | ((after_loop - (skip_branch + 1)) as u16 as u32);
        words.extend_from_slice(&[
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xBF8A_0000, // s_barrier
            0xD8D8_0000,
            0x0300_0002, // ds_read_b32 v3, v2
            0xD8D8_0000,
            0x0400_000A, // ds_read_b32 v4, v10
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x3408_0890, // v_lshlrev_b32 v4, 16, v4
            0x3806_0903, // v_or_b32 v3, v3, v4
            0xE070_1000,
            0x8002_0901, // buffer_store_dword v9, v1, s[8:11], 0 offen
            0xE070_1100,
            0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen offset:256
        ]);
        let mut native = native_of(&words, true, 64);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        lower::take_needs();
        let (wave, shader) = lowered_with_wave(&native, &p, &HashSet::new());
        assert_eq!(wave, Some(32), "two_blocks={two_blocks}: looped atomics must stay wave32");
        assert!(lower::take_needs().is_empty());
        let modes = super::bitcode::census::barrier_modes(&shader.dxil).expect("barrier modes");
        assert_eq!(
            modes.iter().filter(|&&m| m == 8).count(),
            2,
            "two_blocks={two_blocks}: both looped atomics must emit fence-only barrier(8), got {modes:?}"
        );
        if let Some(v) = &mut validator {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }

        for s0 in [64u32, 48, 32, 0] {
            let total: u32 = (0..s0).map(|t| if t < 32 { 2 } else { 5 }).sum();
            let packed = total | (total << 16);
            let ran = run_group64_on_hosts(&shader, s0, 128);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                for t in 0..64usize {
                    assert_eq!(got[64 + t], packed, "{label}, two_blocks={two_blocks}, s0={s0}, lane={t}");
                    if (t as u32) >= s0 {
                        assert_eq!(got[t], u32::MAX, "{label}, skipped lane {t}");
                    } else {
                        assert!(got[t] < total, "{label}, lane {t} ticket {} >= {total}", got[t]);
                    }
                }
                let mut tickets: Vec<u32> = got[..s0 as usize].to_vec();
                tickets.sort_unstable();
                tickets.dedup();
                assert_eq!(tickets.len(), s0 as usize, "{label}, two_blocks={two_blocks}, s0={s0}: duplicate tickets");
                if s0 == 64 {
                    eprintln!("ran CS_SortRayTiles-style atomic loop (two_blocks={two_blocks}) on {label}");
                }
            }
        }
    }
}

/// Which LDS accesses need the host waves of their console wave to meet
/// ([`lower::LdsOrder`]): before a barrier a lane writes its dword and reads it back (the
/// order counts); after it the lanes read and add with atomics only (it does not: a read
/// there may see another lane's atomic, so it is not taken as alike in every lane).
#[test]
fn lds_accesses_after_the_last_plain_write_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD800_0000,
        0x0000_0001, // ds_add_u32 v1, v0
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st);
    let name = |&(b, i): &(usize, usize)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset);
    let mut unordered: Vec<_> = order.unordered.iter().map(name).collect();
    unordered.sort_unstable_by_key(|x| x.1);
    let unstable: Vec<_> = order.unstable.iter().map(name).collect();
    assert_eq!(unordered.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32", "ds_add_u32"]);
    assert_eq!(unstable.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert!(unordered[0].1 > 0x10, "the read after the barrier");
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `XORCIST_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // SAFETY: tests that read this switch hold ONE_AT_A_TIME
        unsafe { std::env::set_var("XORCIST_THREAD_TICKET", if ticket { "1" } else { "0" }) };
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        unsafe { std::env::remove_var("XORCIST_THREAD_TICKET") };
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

fn native_lds64(body: &[u32], lds_blocks: u32) -> NativeProgram {
    let mut prog = native(body);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.rsrc2 |= lds_blocks << 15;
    }
    prog
}

fn ds_enc_w(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn buffer_store_uav(vdata: u8, vaddr_bytes: u8) -> [u32; 2] {
    [
        0x38u32 << 26 | 0x1Cu32 << 18 | 0x1000,
        0x80u32 << 24 | 2u32 << 16 | (u32::from(vdata) << 8) | u32::from(vaddr_bytes),
    ]
}

fn run_wave32_lds_on_hardware(
    label: &str,
    native: &NativeProgram,
    constants: [u32; 2],
    uav_dwords: u32,
) -> Option<Vec<u32>> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered_res = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let low = lowered_res.expect("wave32 lower failed");
    assert_eq!(low.wave_size, Some(32), "{label}: expected recovered WaveSize(32)");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = low.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: low.dxil,
        user_data: low.user_data,
        samplers: low.samplers,
        static_samplers: Vec::new(),
        root_cbvs: low.root_cbvs,
        root_srvs: low.root_srvs,
        root_uavs: low.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let hardware_required = std::env::var_os("XORCIST_REQUIRE_HW_GPU").is_some_and(|value| value == "1");
    let host = match Host::new(false) {
        Ok(h) => h,
        Err(e) => {
            if hardware_required {
                panic!("hardware SM 6.6 D3D12 device required (XORCIST_REQUIRE_HW_GPU=1): {e}");
            }
            eprintln!("no SM 6.6 hardware device; not run");
            return None;
        }
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) if !hardware_required && e.contains("maximum wave lane count") => {
            eprintln!("{label}: device does not support WaveSize(32) ({e}); not run");
            return None;
        }
        Err(e) => panic!("{label}: hardware GPU must accept recovered WaveSize(32) pipeline: {e}"),
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(uav_dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("{label}: hardware dispatch failed: {e}"));
    eprintln!("{label}: ran recovered WaveSize(32) on hardware D3D12 device (no skip)");
    Some(out.into_iter().next().unwrap())
}

/// Refinement A hardware GPU test: inside a per-lane branch across both 32-lane halves of a
/// console Wave64 group, writes `[16, 20)` while reading `[4, 12)`, plus a post-branch read
/// of `[16, 20)`. Executes on hardware D3D12 with bit-exact 64-lane + barrier semantics.
#[test]
fn lds_disjoint_ranges_in_lane_branch_execute_wave32_on_hardware() {
    // Init (all block): lds[tid * 4] = (tid + 1) * 10
    // Inside if (v0 < s0): ds_write_b32(16, s1), r4 = ds_read_b32(4), r8 = ds_read_b32(8),
    //   uav[tid] = r4 + r8 + tid;
    // After branch (all block): uav[64 + tid] = ds_read_b32(16)
    let v_mov_s = |d: u8, s: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(s);
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_k = |d: u8, k: u8, s: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };
    let v_mul24_k = |d: u8, k: u8, s: u8| {
        0x1600_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };

    let mut inner = vec![
        v_mov_k(2, 0),
        v_mov_s(3, 1), // v3 = s1
    ];
    inner.extend(ds_enc_w(0x0d, 16, 0, 2, 3, 0, 0)); // ds_write_b32 addr=0+16, data=v3
    inner.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 4)); // v4 = ds_read_b32 addr=0+4 (=20)
    inner.extend(ds_enc_w(0x36, 8, 0, 2, 0, 0, 5)); // v5 = ds_read_b32 addr=0+8 (=30)
    inner.push(v_add_vv(6, 4, 5));
    inner.push(v_add_vv(6, 6, 0)); // v6 = 20 + 30 + tid
    inner.push(v_lshlrev_k(7, 2, 0)); // v7 = tid * 4
    inner.extend(buffer_store_uav(6, 7));

    let mut words = vec![
        v_lshlrev_k(2, 2, 0),     // v2 = tid * 4
        v_add_k(3, 1, 0),         // v3 = tid + 1
        v_mul24_k(3, 10, 3),      // v3 = (tid + 1) * 10
    ];
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0)); // lds[tid * 4] = v3
    words.extend([
        0x7D88_0000,                        // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                        // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (inner.len() as u32), // s_cbranch_execz
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x36, 16, 0, 2, 0, 0, 8)); // v8 = lds[16]
    words.push(v_lshlrev_k(7, 2, 0));
    words.push(0x4A0E_0EFF);
    words.push(256); // v_add_nc_u32 v7, 256, v7
    words.extend(buffer_store_uav(8, 7));

    let native = native_lds64(&words, 1);
    for &(active, secret) in &[(48u32, 0xCAFE_1234u32), (64, 0xABCD_5678), (12, 0x9988_7766)] {
        let Some(out) = run_wave32_lds_on_hardware("lds_disjoint_ranges", &native, [active, secret], 128) else {
            return;
        };
        for tid in 0..64u32 {
            let expected_branch = if tid < active { 50 + tid } else { 0 };
            assert_eq!(out[tid as usize], expected_branch, "tid={tid}, active={active}");
            assert_eq!(out[(64 + tid) as usize], secret, "post-barrier tid={tid}, active={active}");
        }
    }
}

/// Refinement A hardware GPU test with dual-offset `ds_write2_b32`/`ds_read2_b32` and
/// 128-bit `ds_write_b128`/`ds_read_b128` inside a divergent branch across both halves.
#[test]
fn lds_dual_and_b128_disjoint_execute_wave32_on_hardware() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_k = |d: u8, k: u8, s: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };

    // Init all: lds[tid * 4] = tid + 10 (fills [0..256)).
    // Branch (v0 < s0):
    //   ds_write2_b32 off0=64 (256), off1=65 (260), data0=v3(=11), data1=v4(=22) -> [256, 264)
    //   ds_read2_b32 v[8:9], addr=0, off0=2 (8), off1=3 (12) -> [8, 16) (= 12, 13)
    //   ds_write_b128 addr=0+272, v[10:13] (= 1, 2, 3, 4) -> [272, 288)
    //   ds_read_b128 v[12:15], addr=0+16 (= 14, 15, 16, 17) -> [16, 32)
    //   uav[tid] = v8 + v9 + v12 + v15 = 12 + 13 + 14 + 17 = 56
    // After branch: uav[64 + tid] = lds[256] + lds[260] + lds[272] + lds[284] = 11 + 22 + 1 + 4 = 38.
    let mut inner = vec![
        v_mov_k(2, 0),
        v_mov_k(3, 11),
        v_mov_k(4, 22),
        v_mov_k(10, 1),
        v_mov_k(11, 2),
        v_mov_k(12, 3),
        v_mov_k(13, 4),
    ];
    inner.extend(ds_enc_w(0x0e, 64, 65, 2, 3, 4, 0)); // ds_write2_b32
    inner.extend(ds_enc_w(0x37, 2, 3, 2, 0, 0, 8)); // ds_read2_b32 -> v[8:9]
    inner.extend(ds_enc_w(0xdf, 272u16 as u8, (272u16 >> 8) as u8, 2, 10, 0, 0)); // ds_write_b128
    inner.extend(ds_enc_w(0xff, 16, 0, 2, 0, 0, 12)); // ds_read_b128 -> v[12:15]
    inner.push(v_add_vv(6, 8, 9));
    inner.push(v_add_vv(6, 6, 12));
    inner.push(v_add_vv(6, 6, 15));
    inner.push(v_lshlrev_k(7, 2, 0));
    inner.extend(buffer_store_uav(6, 7));

    let mut words = vec![v_lshlrev_k(2, 2, 0), v_add_k(3, 10, 0)];
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0));
    words.extend([
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x37, 64, 65, 2, 0, 0, 8)); // v[8:9] = [11, 22]
    words.extend(ds_enc_w(0xff, 272u16 as u8, (272u16 >> 8) as u8, 2, 0, 0, 12)); // v[12:15] = [1, 2, 3, 4]
    words.push(v_add_vv(6, 8, 9));
    words.push(v_add_vv(6, 6, 12));
    words.push(v_add_vv(6, 6, 15));
    words.push(v_lshlrev_k(7, 2, 0));
    words.push(0x4A0E_0EFF);
    words.push(256);
    words.extend(buffer_store_uav(6, 7));

    let native = native_lds64(&words, 2);
    let Some(out) = run_wave32_lds_on_hardware("lds_dual_and_b128_disjoint", &native, [44, 0], 128) else {
        return;
    };
    for tid in 0..64u32 {
        assert_eq!(out[tid as usize], if tid < 44 { 56 } else { 0 }, "tid={tid}");
        assert_eq!(out[(64 + tid) as usize], 38, "post tid={tid}");
    }
}

/// Refinement B hardware GPU test: lane-private 8-byte struct (`tid * 8 + 0`, `tid * 8 + 4`)
/// with a returning atomic `ds_add_rtn_u32` and private read/write inside a divergent branch
/// on hardware D3D12, compared against exact Wave64 results.
#[test]
fn lds_lane_private_with_rtn_atomic_executes_wave32_on_hardware() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_lit = |d: u8, lit: u32, s: u8| {
        [
            0x4A00_00FF | (u32::from(d) << 17) | (u32::from(s) << 9),
            lit,
        ]
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };
    let v_mul24_k = |d: u8, k: u8, s: u8| {
        0x1600_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };

    // Init all: lds[tid * 8 + 0] = 100 + tid, lds[tid * 8 + 4] = 200 + tid * 3.
    // Inside if (v0 < s0):
    //   old = ds_add_rtn_u32(tid * 8 + 0, 50)
    //   b   = ds_read_b32(tid * 8 + 4)
    //   ds_write_b32(tid * 8 + 4, old + b)
    //   uav[tid] = old
    // After branch (all):
    //   uav[64 + tid]  = lds[tid * 8 + 0]
    //   uav[128 + tid] = lds[tid * 8 + 4]
    let mut inner = vec![v_lshlrev_k(2, 3, 0), v_mov_k(3, 50)];
    inner.extend(ds_enc_w(0x20, 0, 0, 2, 3, 0, 4)); // v4 = ds_add_rtn_u32
    inner.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 5)); // v5 = lds[tid*8 + 4]
    inner.push(v_add_vv(6, 4, 5));
    inner.extend(ds_enc_w(0x0d, 4, 0, 2, 6, 0, 0)); // lds[tid*8 + 4] = old + b
    inner.push(v_lshlrev_k(7, 2, 0));
    inner.extend(buffer_store_uav(4, 7));

    let mut words = vec![v_lshlrev_k(2, 3, 0)];
    words.extend(v_add_lit(3, 100, 0));
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0));
    words.push(v_mul24_k(4, 3, 0));
    words.extend(v_add_lit(4, 200, 4));
    words.extend(ds_enc_w(0x0d, 4, 0, 2, 4, 0, 0));
    words.extend([
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    words.push(v_lshlrev_k(2, 3, 0));
    words.extend(ds_enc_w(0x36, 0, 0, 2, 0, 0, 8));
    words.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 9));
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(v_add_lit(7, 256, 7));
    words.extend(buffer_store_uav(8, 7));
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(v_add_lit(7, 512, 7));
    words.extend(buffer_store_uav(9, 7));

    let native = native_lds64(&words, 2);
    for &active in &[40u32, 64] {
        let Some(out) = run_wave32_lds_on_hardware("lds_lane_private_rtn_atomic", &native, [active, 0], 192) else {
            return;
        };
        for tid in 0..64u32 {
            let active_lane = tid < active;
            let expected_old = if active_lane { 100 + tid } else { 0 };
            let expected_slot0 = if active_lane { 150 + tid } else { 100 + tid };
            let expected_slot1 = if active_lane {
                300 + 4 * tid
            } else {
                200 + 3 * tid
            };
            assert_eq!(out[tid as usize], expected_old, "old tid={tid}");
            assert_eq!(out[(64 + tid) as usize], expected_slot0, "slot0 tid={tid}");
            assert_eq!(out[(128 + tid) as usize], expected_slot1, "slot1 tid={tid}");
        }
    }
}

/// Negative Wave64 hardware test: when a divergent region contains a returning atomic at a
/// shared uniform address, lowering keeps `WaveSize(64)` and does NOT unsafely lower to 32.
#[test]
fn lds_shared_returning_atomic_stays_wave64() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let mut inner = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    inner.extend(ds_enc_w(0x20, 0, 0, 2, 3, 0, 4));
    inner.extend([0x38u32 << 26 | 0x1Cu32 << 18, 0x80u32 << 24 | 2u32 << 16 | (4 << 8)]);
    let mut words = vec![
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ];
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    let native = native_lds64(&words, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let low = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    lower::TEST_HOST_WAVE.set(was);
    assert_eq!(low.wave_size, Some(64));
}

/// Negative + opt-in hardware test for unproven dynamic write-only LDS in a divergent region:
/// keeps `WaveSize(64)` by default, and lowers/executes as `WaveSize(32)` only when
/// `XORCIST_LDS_WRITE_ONLY_OK=1` is enabled on a 32-lane host.
#[test]
fn lds_unresolved_dynamic_waw_stays_wave64_by_default_and_lowers_only_with_opt_in() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    // `v_mul_hi_u32 v2, v0, v0` evaluates to 0 for `tid` in 0..64 while staying
    // unmodelled in `eval_inst`, producing an unresolved dynamic address (`expr == None`).
    let v_mul_hi_u32 = |d: u8, a: u8, b: u8| -> [u32; 2] {
        [
            (0xD4u32 << 24) | (0x16Au32 << 16) | u32::from(d),
            ((256 + u32::from(b)) << 9) | (256 + u32::from(a)),
        ]
    };

    let mut inner = Vec::new();
    inner.extend(v_mul_hi_u32(2, 0, 0)); // runtime 0, statically `expr == None`
    inner.push(v_mov_k(3, 11));
    inner.push(v_mov_k(4, 22));
    inner.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0)); // ds_write_b32 [v2], 11
    inner.extend(ds_enc_w(0x0d, 0, 0, 2, 4, 0, 0)); // ds_write_b32 [v2], 22

    let mut words = vec![
        0x7D88_0000,                        // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                        // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (inner.len() as u32), // s_cbranch_execz
    ];
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x36, 0, 0, 2, 0, 0, 5)); // v5 = lds[0]
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(buffer_store_uav(5, 7));

    let native = native_lds64(&words, 1);

    // 1. Default (`XORCIST_LDS_WRITE_ONLY_OK` off): MUST stay Wave64.
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let low_default = super::lds::with_test_write_only_ok(false, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower")
    });
    lower::TEST_HOST_WAVE.set(was);
    assert_eq!(
        low_default.wave_size,
        Some(64),
        "unresolved dynamic write-only LDS must stay Wave64 by default"
    );

    // 2. Opt-in (`XORCIST_LDS_WRITE_ONLY_OK=1`): lowers to Wave32 and runs on hardware D3D12.
    let out = super::lds::with_test_write_only_ok(true, || {
        run_wave32_lds_on_hardware("lds_unresolved_dynamic_waw_opt_in", &native, [64, 0], 64)
    });
    if let Some(out) = out {
        for tid in 0..64usize {
            assert_eq!(out[tid], 22, "tid={tid}");
        }
    }
}

/// Tile compute shader LDS pattern: thread 0 alone stores the tile's starting maximum (0,
/// dword 0) and minimum (-1, dword 1), then every thread `ds_max_u32`s and `ds_min_u32`s its
/// key in and reads both back. `max_start` replaces the 0; `stray` adds a dynamic-address
/// write; `atomics: false` omits the atomics.
fn tile_min_max(max_start: u32, stray: bool, atomics: bool) -> NativeProgram {
    let mut body = vec![
        0xBE8C_047E,           // s_mov_b64 s[12:13], exec
        0x7D92_0080,           // v_cmpx_eq_u32 exec, 0, v0
        0x7E06_02FF,
        max_start,             // v_mov_b32 v3, max_start
        0x7E08_02C1,           // v_mov_b32 v4, -1
        0x7E0A_0280,           // v_mov_b32 v5, 0
        0xD838_0100,
        0x0004_0305,           // ds_write2_b32 v5, v3, v4 offset1:1
        0xBEFE_040C,           // s_mov_b64 exec, s[12:13]
        0x7E0A_0280,           // v_mov_b32 v5, 0
    ];
    if stray {
        body.extend([0xD834_0000, 0x0000_0000]); // ds_write_b32 v0, v0
    }
    if atomics {
        body.extend([
            0xD81C_0004,
            0x0000_0005, // ds_min_u32 v5, v0 offset:4
            0xD820_0000,
            0x0000_0005, // ds_max_u32 v5, v0
        ]);
    }
    body.extend([0xD8DC_0100, 0x0600_0005]); // ds_read2_b32 v[6:7], v5 offset1:1
    body.extend([
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 6 << 8, // buffer_store_dword v6, off, s[8:11], 0
    ]);
    let mut program = native(&body);
    if let StageIo::Cs(cs) = &mut program.io {
        cs.rsrc2 |= 1 << 15;
    }
    program
}

#[test]
fn accumulator_inits_are_hoisted_to_the_start() {
    let hoists = |program: NativeProgram| {
        let p = crate::spill::build(&program).unwrap();
        lower::lds_init_hoists(&p, 128)
    };
    assert_eq!(hoists(tile_min_max(0, false, true)), [(0, 0), (1, u32::MAX)]);
    // A start value that is not the maximum's identity stays unhoisted.
    assert_eq!(hoists(tile_min_max(5, false, true)), [(1, u32::MAX)]);
    // Plain stores without atomics are not accumulators.
    assert_eq!(hoists(tile_min_max(0, false, false)), []);
    // Any dynamic-address write prevents hoisting.
    assert_eq!(hoists(tile_min_max(0, true, true)), []);
    // The shader still lowers and passes DXIL validation.
    let program = tile_min_max(0, false, true);
    let p = crate::spill::build(&program).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &program.layout, program.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &program).unwrap();
    let shader = lower::lower(&lower::Parts {
        native: &program,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .unwrap();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        v.validate(&mut dxil).unwrap();
    }
}

/// A select on a lane mask held as a number takes the lane's own bit of it, so the program
/// needs the console's lanes, as one reading the mask through a guard or as data does. It
/// was lowered without them: in a release build each lane took the bit of its host lane
/// (with no wave size, whatever the host's waves are); a debug build stopped on the
/// assertion in `cross_lane`.
#[test]
fn a_select_on_a_mask_held_as_a_number_keeps_the_consoles_lanes() {
    let words = [
        0xBEEA_03FF, // s_mov_b32 vcc_lo, 0x55555555 (every other lane)
        0x5555_5555,
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x0200_0A80, // v_cndmask_b32 v0, 0, v5, vcc_lo
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    // 64 threads in waves of 32: two console waves, and no LDS
    let native = native_of(&words, false, 64);
    let p = crate::spill::build(&native).expect("build");
    let (wave, _) = lowered_with_wave(&native, &p, &HashSet::new());
    assert_eq!(wave, Some(32));
}

#[test]
fn native_wave64_counts_disabled_lanes_inside_an_exec_branch() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: output byte offset
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0005, // s_cbranch_execz restore
        0xBE8E_087E, // s_not_b64 s[14:15], exec
        0xBE87_100E, // s_bcnt1_i32_b64 s7, s[14:15]
        0x7E04_0207, // v_mov_b32 v2, s7
        0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBEFE_040C, // restore: s_mov_b64 exec, s[12:13]
    ];
    let native = native_of(&words, true, 128);
    let p = crate::spill::build(&native).expect("guest program");
    let st = structure::structure(&p).expect("guest structure");
    let io = io::raise(&p, &native).expect("guest inputs");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("guest bindings");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let before = super::emit_program_plain(&c, &native, &p, &st, &io, &res);
    let after = super::emit(&c, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    assert!(matches!(before, Err(ShaderError::Unsupported { what: lower::MASK_ELSEWHERE, .. })));
    let shader = after.expect("native EXEC reconvergence");
    let dxil = crate::Container::parse(&shader.dxil).expect("DXIL container");
    let psv = dxil.part(crate::FourCC::PSV0).expect("PSV0").data;
    assert_eq!([20, 24].map(|at| u32::from_le_bytes(psv[at..at + 4].try_into().unwrap())), [64; 2]);

    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    if unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,
        (&raw mut caps).cast(), size_of_val(&caps) as u32) }.is_err()
        || !(caps.WaveLaneCountMin..=caps.WaveLaneCountMax).contains(&64)
    {
        return;
    }
    for limit in [0u32, 1, 31, 32, 63, 64, 79, 127, 128] {
        let out = run_on_card(&shader, 128, &[limit], false).expect("Native Wave64 dispatch");
        for lane in 0..128u32 {
            let active = limit.saturating_sub(lane / 64 * 64).min(64);
            assert_eq!(out[0][lane as usize], if lane < limit { 64 - active } else { 0 },
                "limit {limit}, lane {lane}");
        }
    }
}

#[test]
fn native_compute_first_lane_declares_the_guest_width() {
    let words = [
        0x7E06_0500, // v_readfirstlane_b32 s3, v0
        0x7E04_0203, // v_mov_b32 v2, s3
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    for (wave64, expected) in [(true, 64), (false, 32)] {
        let native = native_of(&words, wave64, 128);
        let p = crate::spill::build(&native).expect("guest program");
        let st = structure::structure(&p).expect("guest structure");
        let io = io::raise(&p, &native).expect("guest inputs");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("guest bindings");
        let was = lower::TEST_HOST_WAVE.replace(Some(64));
        let result = super::emit_program_plain(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE.set(was);
        let (_, width) = result.expect("native first-lane shader");
        assert_eq!(width, Some(expected));
    }
}

/// One console wave (64 threads) run as two host waves of 32: a per-lane loop (lane t adds 1
/// to its sum (t >> 4) + 1 times), then `if ((t & 31) < s1)` the lane writes its sum to LDS
/// and adds that of lane t ^ 32, in the other host wave. Per lane, that exchange stands where
/// not every lane runs: the lowering asks for 64-lane waves and names the `if`, whose branch
/// [`super::widen`] then takes wave-wide, for waves of 32.
/// The retry of [`super::emit_program`] that takes the loop's branches by each host wave
/// together still asks for 64 lanes here (the loop is not what needs them). It took the
/// first lowering's named blocks with it, so `widen` saw none and gave up at waves of 64,
/// which a 32-lane host refuses ("no wave32 lowering for this wave64 program").
#[test]
fn a_loop_retry_that_still_needs_64_lanes_leaves_the_widening_its_blocks() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00A0, // v_xor_b32 v3, 32, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other host wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x4A04_0481, // loop: v_add_nc_u32 v2, 1, v2
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFFC, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x3610_009F, // v_and_b32 v8, 31, v0
        0x7D88_1001, // v_cmp_gt_u32 vcc, s1, v8
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0006, // s_cbranch_execz past
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0xBEFE_040C, // past: s_mov_b64 exec, s[12:13]
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    assert!(!lower::loop_branches(&p, &st).is_empty(), "a per-lane loop for the retry to take");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("an empty container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    lower::take_needs();
    let widened = super::widen(&c, &native, &p, false, super::WidenMode::All, false);
    lower::take_needs();
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = widened.expect("widened");
    assert_eq!(wave, Some(32), "the `if` taken wave-wide: waves of 32");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: the wave's lanes in step, writes before reads
    let console = |s0: u32, s1: u32| {
        let looped: Vec<u32> = (0..64u32).map(|t| s0.wrapping_add(t).wrapping_add((t >> 4) + 1)).collect();
        (0..64u32)
            .map(|t| {
                let mine = looped[t as usize];
                if (t & 31) < s1 { mine.wrapping_add(looped[(t ^ 32) as usize]) } else { mine }
            })
            .collect::<Vec<u32>>()
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for (s0, s1) in [(0u32, 32u32), (1000, 0), (7, 20), (0xFFFF_FF00, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            match (u.root, u.slot, u.dword) {
                (RootType::Constants, 0, 0) => ud[u.index as usize] = s0,
                (RootType::Constants, 0, 1) => ud[u.index as usize] = s1,
                _ => {}
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(&out[0][..64], &console(s0, s1)[..], "s0 = {s0:#x}, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the loop, then both halves' exchange, as the console runs them");
}

/// The structure builder's group prefix sums (wave64, 256 or 512 threads),
/// words 0x14c..0x210 as the console compiler made them: each wave's last lane
/// parks its total in shared memory, a barrier, then every wave but the first
/// adds up the totals of the waves before it in a loop over a lane test
/// (`v_cmpx_eq_u32 exec, s18, v7`) that carries the running sum in `s17` with a
/// `v_readfirstlane_b32` of `s17 + lds[s18 * 4]`. `addr` is the register the
/// loop's `ds_read_b32` takes its address from: v8 (the program's,
/// `v_mov_b32 v8, s16`) or v0 (a per-lane address, to test refusal).
fn prefix_sum_words(addr: u32) -> Vec<u32> {
    vec![
        0x7E0C_0300, // v_mov_b32 v6, v0 (the lane's own partial sum)
        0x7E0E_0300, // v_mov_b32 v7, v0
        0xBE80_0380, // 14c s_mov_b32 s0, 0
        0xBE81_03C1, // 150 s_mov_b32 s1, -1
        0x4A0C_0D07, // 154 v_add_nc_u32 v6, v7, v6
        0xD765_0007, // 158 v_mbcnt_lo_u32_b32 v7, -1, 0
        0x0001_00C1,
        0xD760_0006, // 160 v_readlane_b32 s6, v6, 31
        0x0001_3F06,
        0xD766_0009, // 168 v_mbcnt_hi_u32_b32 v9, -1, v7
        0x0002_0EC1,
        0x2C0E_0086, // 170 v_lshrrev_b32 v7, 6, v0 (the console wave's number in the group)
        0xD501_0008, // 174 v_cndmask_b32 v8, 0, s6, s[0:1]
        0x0000_0C80,
        0xBE80_047E, // 17c s_mov_b64 s[0:1], exec
        0x4A0C_0D08, // 180 v_add_nc_u32 v6, v8, v6
        0x7DA4_12BF, // 184 v_cmpx_eq_u32 exec, 63, v9 (the wave's last lane)
        0x3410_0E82, // 188 v_lshlrev_b32 v8, 2, v7
        0xD834_0000, // 18c ds_write_b32 v8, v6 (the wave's total)
        0x0000_0608,
        0xBEFE_0400, // 194 s_mov_b64 exec, s[0:1]
        0xBF8C_C07F, // 198 s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // 19c s_barrier
        0xBF80_0000, // 1a0 (pad)
        0xBF80_0000,
        0x7E10_0280, // 1a8 v_mov_b32 v8, 0
        0xBE80_047E, // 1ac s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // 1b0 v_cmpx_ne_u32 exec, 0, v7 (every wave but the first)
        0xBF88_0014, // 1b4 s_cbranch_execz 0x208
        0xBE82_047E, // 1b8 s_mov_b64 s[2:3], exec
        0xBE86_047E, // 1bc s_mov_b64 s[6:7], exec
        0xBE92_0380, // 1c0 s_mov_b32 s18, 0
        0xBE91_0380, // 1c4 s_mov_b32 s17, 0
        0xBF82_0003, // 1c8 s_branch 0x1d8
        0xBF80_0000, // 1cc (pad)
        0x87FE_0610, // 1d0 s_and_b64 exec, s[16:17], s[6:7]
        0x7E22_0508, // 1d4 v_readfirstlane_b32 s17, v8 (the running sum)
        0x8F10_8212, // 1d8 s_lshl_b32 s16, s18, 2
        0x8112_8112, // 1dc s_add_i32 s18, s18, 1
        0x7E10_0210, // 1e0 v_mov_b32 v8, s16
        0xD8D8_0000, // 1e4 ds_read_b32 v8, v{addr}
        0x0800_0000 | addr,
        0xBF8C_C07F, // 1ec s_waitcnt lgkmcnt(0)
        0x4A10_1011, // 1f0 v_add_nc_u32 v8, s17, v8
        0xBE90_047E, // 1f4 s_mov_b64 s[16:17], exec
        0x7DA4_0E12, // 1f8 v_cmpx_eq_u32 exec, s18, v7
        0xBF80_0000, // 1fc s_nop 0
        0x8A86_7E06, // 200 s_andn2_b64 s[6:7], s[6:7], exec
        0xBF85_FFF2, // 204 s_cbranch_scc1 0x1d0
        0xBEFE_0400, // 208 s_mov_b64 exec, s[0:1]
        0x4A0C_0D08, // 20c v_add_nc_u32 v6, v8, v6
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0040, // ds_write_b32 v1, v6 offset:64 (keeps the sum live)
        0x0000_0601,
        S_ENDPGM,
    ]
}

fn lower_wave64_on_32(words: &[u32], threads: u32) -> Result<lower::Lowered, ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 15, // 2560 bytes: the totals and one dword a thread
            threads: [threads, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, true, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev = lower::TEST_HOST_WAVE.replace(Some(32));
    let out = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(prev);
    out
}

#[test]
fn the_builders_prefix_sum_lowers_exactly_on_32_lane_waves() {
    for threads in [256, 512] {
        if let Err(e) = lower_wave64_on_32(&prefix_sum_words(8), threads) {
            panic!("{threads} threads: the builder's prefix sum must lower on 32-lane waves, got: {e}");
        }
    }
}

#[test]
fn a_first_lane_read_of_a_per_lane_shared_memory_read_is_still_refused() {
    let err = lower_wave64_on_32(&prefix_sum_words(0), 256)
        .err()
        .expect("a per-lane shared-memory read must not count as uniform")
        .to_string();
    assert!(err.contains("a first-lane read where not every lane runs"), "got: {err}");
}

#[test]
fn a_first_lane_read_of_a_uniform_shared_memory_read_lowers_on_wave32() {
    let make = |addr: u32| {
        vec![
            0xBE90_0380, // s_mov_b32 s16, 0
            0xBE91_0380, // s_mov_b32 s17, 0
            0xD760_0004, // v_readlane_b32 s4, v0, 0 (halves exchange)
            0x0001_0100,
            0x7D88_0081, // v_cmp_gt_u32_e32 vcc, 1, v0
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBF88_0005, // s_cbranch_execz -> restore exec
            0x7E02_0210, // v_mov_b32 v1, s16
            0xD8D8_0000, // ds_read_b32 v2, v{addr}
            0x0200_0000 | addr,
            0x4A10_0411, // v_add_nc_u32 v8, s17, v2
            0x7E22_0508, // v_readfirstlane_b32 s17, v8
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x8011_0411, // s_add_u32 s17, s17, s4
            0x7E06_0211, // v_mov_b32 v3, s17
            0xD834_0000, // ds_write_b32 v0, v3
            0x0000_0300,
            S_ENDPGM,
        ]
    };
    if let Err(e) = lower_wave64_on_32(&make(1), 128) {
        panic!("a uniform ds_read_b32 plus a scalar must count as uniform, got: {e}");
    }
    let err = lower_wave64_on_32(&make(0), 128)
        .err()
        .expect("per-lane ds_read_b32 must be refused")
        .to_string();
    assert!(err.contains("a first-lane read where not every lane runs"), "got: {err}");
}

#[test]
fn the_builders_prefix_sum_lowers_and_validates_as_a_spilled_dispatch_x_program() {
    // Spilled user-data table (s[0:1], user data 16), so DispatchX counts
    // threads (`USER_DISPATCH_THREADS_X`) and threads past the count stay
    // under `partial_active` for the barrier and two-wave exchange.
    let words = prefix_sum_words(8);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 5 << 15, // s[0:1]: spilled table pointer; 2560 bytes LDS
            threads: [256, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    assert!(crate::spill::is_spilled(&native));
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev = lower::TEST_HOST_WAVE.replace(Some(32));
    let out = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(prev);
    let out = out.unwrap_or_else(|e| panic!("spilled prefix sum must lower on 32-lane waves, got: {e}"));
    let counts = RootType::Other(super::USER_DISPATCH_THREADS_X);
    assert!(
        out.user_data.iter().any(|u| u.root == counts && u.dword == 256),
        "the program does not take the DispatchX thread count of x"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = out.dxil.clone();
        v.validate(&mut copy).unwrap_or_else(|e| panic!("DXIL validation failed: {e}"));
    }
}

/// Spilled 64-thread wave64 compute program dispatched with a thread count
/// (`USER_DISPATCH_THREADS_X`): stores `(bit count of EXEC on entry, wave OR of
/// 1 << (lane >> 1))` at `uav[lane * 2..]`. On 64-lane waves threads past the
/// count return at entry; on 32-lane waves they stay under `partial_active`
/// for the two-wave exchange while excluded from the ballot, wave OR, and store.
#[test]
fn threads_past_a_dispatch_x_count_do_nothing() {
    let mut words = vec![
        // The spilled table's descriptor-table offset (user data 16) from s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25,   // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (8 bytes a lane)
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0207, // v_mov_b32 v3, s7
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        S_ENDPGM,
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1, // s[0:1]: the spilled table's pointer
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    assert!(crate::spill::is_spilled(&native));
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();
    let counts = RootType::Other(super::USER_DISPATCH_THREADS_X);
    for host_wave in [64u32, 32] {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(was);
        let lowered = lowered.unwrap_or_else(|e| panic!("lower (waves of {host_wave}): {e}"));
        assert!(
            lowered.user_data.iter().any(|u| u.root == counts && u.dword == 64),
            "waves of {host_wave}: the program does not take the thread count of x"
        );
        let shader = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed (waves of {host_wave}): {e}"));
        }
        let Some(host) = host.as_ref() else { continue };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take the waves-of-{host_wave} form; not run");
            continue;
        };
        // (count, threads that run, their wave OR: bits 0..ceil(n / 2))
        for (count, active, or) in [(45u32, 45usize, 0x007F_FFFFu32), (1, 1, 1), (0, 64, u32::MAX)] {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in shader.user_data.iter().filter(|u| u.root == counts && u.dword == 64) {
                ud[u.index as usize] = count;
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed (waves of {host_wave}, count {count}): {e}"));
            for lane in 0..64 {
                let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
                let expected = if lane < active { (active as u32, or) } else { (0, 0) };
                assert_eq!(got, expected, "waves of {host_wave}, count {count}, lane {lane}");
            }
        }
    }
}

/// Spilled 64-thread wave64 compute program dispatched with a thread count
/// (`USER_DISPATCH_THREADS_X`): saves EXEC with `s_or_saveexec_b64`, zeroes
/// inactive lanes with `v_cndmask_b32`, runs a 64-lane DPP + readlane prefix
/// sum and reads lane 63's wave total, then restores EXEC across a block
/// boundary (so `v_cndmask_b32` lowers directly rather than collapsing into a
/// single-block whole-wave section) and stores `(prefix, total)` per active
/// lane. Both lowerings need the invocations past the count for the prefix
/// sum, and `v_cndmask_b32` has to read the saved dispatch mask so those
/// invocations contribute zero.
#[test]
fn cndmask_saved_exec_respects_dispatch_x_partial_active() {
    let dpp_row_shr = |shift: u32| -> [u32; 2] {
        [
            0x4A0A_0AFA, // v_add_nc_u32_dpp v5, v5, v5 ...
            0xFF08_0005 | ((0x110 + shift) << 8), // row_shr:shift row_mask:0xf bank_mask:0xf bound_ctrl:1
        ]
    };
    let mut words = vec![
        // The spilled table's descriptor-table offset (user data 16) from s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25,   // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        // Each lane starts with lane + 1 (1..=64).
        0x4A0A_0081, // v_add_nc_u32 v5, 1, v0
        // Enable all 64 lanes, saving entry EXEC in s[12:13], then zero inactive lanes.
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0005,
        0x80 | (261 << 9) | (12 << 18), // v_cndmask_b32 v5, 0, v5, s[12:13]
    ];
    // 16-lane row inclusive prefix sum via DPP.
    for shift in [1u32, 2, 4, 8] {
        words.extend_from_slice(&dpp_row_shr(shift));
    }
    // Propagate row totals across rows 1, 2, and 3, then read lane 63's total.
    words.extend_from_slice(&[
        0xD760_0006,
        261 | ((128 + 15) << 9), // v_readlane_b32 s6, v5, 15
        0xBE8E_03FF,
        0xFFFF_0000, // s_mov_b32 s14, 0xffff0000
        0xBE8F_0380, // s_mov_b32 s15, 0
        0xD501_0006,
        0x80 | (6 << 9) | (14 << 18), // v_cndmask_b32 v6, 0, s6, s[14:15]
        0x4A0A_0B06,                  // v_add_nc_u32 v5, v6, v5
        0xD760_0006,
        261 | ((128 + 31) << 9), // v_readlane_b32 s6, v5, 31
        0xBE8E_0380, // s_mov_b32 s14, 0
        0xBE8F_03FF,
        0x0000_FFFF, // s_mov_b32 s15, 0x0000ffff
        0xD501_0006,
        0x80 | (6 << 9) | (14 << 18), // v_cndmask_b32 v6, 0, s6, s[14:15]
        0x4A0A_0B06,                  // v_add_nc_u32 v5, v6, v5
        0xD760_0006,
        261 | ((128 + 47) << 9), // v_readlane_b32 s6, v5, 47
        0xBE8E_0380, // s_mov_b32 s14, 0
        0xBE8F_03FF,
        0xFFFF_0000, // s_mov_b32 s15, 0xffff0000
        0xD501_0006,
        0x80 | (6 << 9) | (14 << 18), // v_cndmask_b32 v6, 0, s6, s[14:15]
        0x4A0A_0B06,                  // v_add_nc_u32 v5, v6, v5
        0xD760_0007,
        261 | ((128 + 63) << 9), // v_readlane_b32 s7, v5, 63
        // Restore EXEC in a separate basic block so `v_cndmask_b32` lowers directly.
        0xBF82_0000, // s_branch +0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (8 bytes a lane)
        0x7E04_0305, // v_mov_b32 v2, v5 (inclusive prefix sum)
        0x7E06_0207, // v_mov_b32 v3, s7 (wave total from lane 63)
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        S_ENDPGM,
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1, // s[0:1]: the spilled table's pointer
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    assert!(crate::spill::is_spilled(&native));
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let counts = RootType::Other(super::USER_DISPATCH_THREADS_X);
    for host_wave in [64u32, 32] {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(was);
        let lowered = lowered.unwrap_or_else(|e| panic!("lower (waves of {host_wave}): {e}"));
        assert!(
            lowered.user_data.iter().any(|u| u.root == counts && u.dword == 64),
            "waves of {host_wave}: the program does not take the thread count of x"
        );
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            ray_queries: Default::default(),
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed (waves of {host_wave}): {e}"));
        }
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else { continue };
            let Ok((root, pso)) = host.compute_pipeline(&shader) else {
                eprintln!("{label} does not take the waves-of-{host_wave} form; not run");
                continue;
            };
            for (count, active) in [(1u32, 1usize), (5, 5), (32, 32), (37, 37), (63, 63), (0, 64)] {
                let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                for u in shader.user_data.iter().filter(|u| u.root == counts && u.dword == 64) {
                    ud[u.index as usize] = count;
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[View::RawUav(128)],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("dispatch failed ({label}, waves of {host_wave}, count {count}): {e}")
                    });
                let total = (active * (active + 1) / 2) as u32;
                for lane in 0..64 {
                    let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
                    let expected = if lane < active {
                        (((lane + 1) * (lane + 2) / 2) as u32, total)
                    } else {
                        (0, 0)
                    };
                    assert_eq!(
                        got, expected,
                        "{label}, waves of {host_wave}, count {count}, lane {lane}"
                    );
                }
            }
            eprintln!("{label}: DispatchX prefix and total matched for the {host_wave}-lane lowering");
        }
    }
}

/// Synthetic fixed-lane broadcast into one UAV dword per thread.
/// Every source is a nonzero base plus the thread index, not a uniform value.
fn nv05d1_lane_read_program(
    wave64: bool,
    threads: u32,
    lane: u32,
    whole_wave: bool,
) -> NativeProgram {
    let mov = |dst: u32, src: u32| {
        0x7E00_0200 | dst << 17 | src
    };

    let mut body = vec![
        0x4A0E_00FF, 0x1234_0000, // v_add_nc_u32 v7, 0x12340000, v0
    ];

    if whole_wave {
        body.push(if wave64 {
            0xBE8C_25C1 // s_or_saveexec_b64 s[12:13], -1
        } else {
            0xBE8C_3DC1 // s_or_saveexec_b32 s12, -1
        });
    }

    body.extend([
        0xD760_0006,
        263 | ((128 + lane) << 9),
        // v_readlane_b32 s6, v7, lane
    ]);

    if whole_wave {
        body.push(if wave64 {
            0xBEFE_040C // s_mov_b64 exec, s[12:13]
        } else {
            0xBEFE_030C // s_mov_b32 exec_lo, s12
        });
    }

    body.extend([
        mov(8, 6),   // v_mov_b32 v8, s6
        mov(10, 263), // ordinary vector use of v7
        0x3412_0082, // v_lshlrev_b32 v9, 2, v0
    ]);

    body.extend(buffer_store_uav(8, 9));

    native_of(&body, wave64, threads)
}

#[test]
fn nv05d1_native_readlane_gpu_reference() {
    for (wave64, threads, lane) in [
        (false, 32, 0),
        (false, 32, 15),
        (false, 32, 31),
        (true, 64, 0),
        (true, 64, 31),
        (true, 64, 32),
        (true, 64, 63),
    ] {
        let native = nv05d1_lane_read_program(
            wave64, threads, lane, false
        );

        let p = ir::build(
            &native.code,
            native.wave64,
            native.vgprs,
        ).expect("IR");

        assert!(
            p.blocks.iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.name() == "v_readlane_b32"),
            "fixed-lane read must survive IR unspill"
        );

        let shader = lowered_on(
            &native,
            &p,
            &HashSet::new(),
            32,
        ).expect("ordinary lane-read lowering");

        if let Ok(mut validator) = validator::Validator::load(
            validator::Validator::default_path().as_deref()
        ) {
            let mut copy = shader.dxil.clone();
            validator.validate(&mut copy)
                .expect("DXIL validation");
        }

        let Some(got) = dispatched_words(
            &shader,
            &[0; 4],
            threads,
        ) else {
            return; // dispatched_words says why (no SM 6.6 hardware device)
        };

        assert_eq!(
            got,
            vec![0x1234_0000 + lane; threads as usize],
            "wave64={wave64}, selected lane={lane}"
        );

        eprintln!(
            "NV05D1_REFERENCE_PASS wave64={wave64} lane={lane}"
        );
    }
}

#[test]
fn nv05d1_whole_wave_readlane_refusal() {
    let mut refused = 0;

    for (wave64, threads, lane) in [
        (false, 32, 0),
        (false, 32, 15),
        (false, 32, 31),
        (true, 64, 0),
        (true, 64, 31),
        (true, 64, 32),
        (true, 64, 63),
    ] {
        let native = nv05d1_lane_read_program(
            wave64, threads, lane, true
        );

        let p = ir::build(
            &native.code,
            native.wave64,
            native.vgprs,
        ).expect("IR");

        let count: usize = (0..p.blocks.len())
            .map(|b| super::wave::sections(&p, b).len())
            .sum();

        assert_eq!(count, 1, "whole-wave section");

        assert!(
            p.blocks.iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.name() == "v_readlane_b32"),
            "fixed-lane read must survive IR unspill"
        );

        match lowered_on(
            &native,
            &p,
            &HashSet::new(),
            32,
        ) {
            Err(error) => {
                assert!(
                    matches!(&error, ShaderError::Unsupported { what, .. }
                        if *what == "a whole-wave section step the simulation does not follow"),
                    "unexpected refusal: {error:?}"
                );
                eprintln!(
                    "NV05D1_REFUSAL wave64={wave64} lane={lane}: {error:?}"
                );
                refused += 1;
            }
            Ok(shader) => {
                let got = dispatched_words(
                    &shader,
                    &[0; 4],
                    threads,
                ).expect("unexpected accepted shader must run");

                panic!(
                    "NV05D1_UNEXPECTED_ACCEPTANCE wave64={wave64} lane={lane}: {got:?}"
                );
            }
        }
    }

    assert_eq!(refused, 7);
}

/// The shape of the ray-tracing structure builder's two 64-thread programs refused on 32-lane
/// hosts (pipeline hashes 28918b7150a7aad5 and caa78b8ca62bc3d6): inside a per-lane skip
/// (`s_cbranch_execz`), a per-lane loop in which each lane writes its sum to LDS and adds that
/// of lane t ^ 32 (the other host wave), with no barrier between, as one console wave may.
/// Lane t is inside when (t & 31) < s0 (so its partner is too) and goes round (t >> 4) + 1
/// times; the sum starts at s1 + t and is stored to dword t. Per lane the lowering keeps
/// 64-lane waves (refused at a 32-lane host); with the branches the lowering names taken
/// wave-wide it gives waves of 32, and on the card the console's result.
#[test]
fn lds_exchange_in_a_loop_inside_a_lane_skip_needs_the_skip_wave_wide() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00A0, // v_xor_b32 v3, 32, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half)
        0x3608_009F, // v_and_b32 v4, 31, v0
        0x7D88_0800, // v_cmp_gt_u32 vcc, s0, v4
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0011, // s_cbranch_execz to the restore of EXEC (17 words on)
        0x4A04_0001, // v_add_nc_u32 v2, s1, v0: the sum starts at s1 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let native = native_lds64(&words, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let skip = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    // per lane: still 64 lanes (what the emitter then refuses at a 32-lane host)
    lower::take_needs();
    let (wave, _) = lowered_with_wave(&native, &p, &HashSet::new());
    assert_eq!(wave, Some(64), "per lane, the exchange needs the console's whole wave");
    // the branches the lowering names, widened until it needs none ([`super::widen`]'s loop)
    let mut wide = HashSet::new();
    let shader = loop {
        lower::take_needs();
        let (wave, shader) = lowered_with_wave(&native, &p, &wide);
        let needs = lower::take_needs();
        if wave == Some(32) && needs.is_empty() {
            break shader;
        }
        let st = structure::structure_wide(&p, &wide).expect("structure");
        let more: Vec<usize> =
            lower::branches_around(&st, &needs).unwrap_or_default().into_iter().filter(|b| !wide.contains(b)).collect();
        assert!(!more.is_empty(), "stuck at wave {wave:?} with {wide:?} wave-wide");
        wide.extend(more);
    };
    assert!(wide.contains(&skip), "the skip is taken wave-wide: {wide:?}");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: the wave's lanes in step, each round's writes before its reads
    let console = |s0: u32, s1: u32| {
        let mut out = [0u32; 64];
        let mut lds = [0u32; 64];
        let inside = |t: u32| (t & 31) < s0;
        let mut sum: Vec<u32> = (0..64u32).map(|t| s1.wrapping_add(t)).collect();
        for round in 0..4 {
            let on: Vec<u32> = (0..64u32).filter(|&t| inside(t) && round < (t >> 4) + 1).collect();
            for &t in &on {
                lds[t as usize] = sum[t as usize];
            }
            for &t in &on {
                sum[t as usize] = sum[t as usize].wrapping_add(lds[(t ^ 32) as usize]);
            }
        }
        for t in (0..64u32).filter(|&t| inside(t)) {
            out[t as usize] = sum[t as usize];
        }
        out
    };
    // (none inside, some lanes of each half, every lane)
    for (s0, s1) in [(0u32, 7u32), (5, 1000), (20, 0xFFFF_FF00), (32, 3)] {
        let Some(out) = dispatched_words(&shader, &[s0, s1], 64) else { return };
        assert_eq!(&out[..], &console(s0, s1)[..], "s0 = {s0}, s1 = {s1:#x}");
    }
    eprintln!("ran on the hardware device: the exchange in the loop, as the console runs it");
}

/// The programs [`super::widen`] is tried for without `XORCIST_WAVE_WIDE`: the builder's three
/// that 32-lane hosts refused (two in groups of 64; pipeline hash e63d22c4def9ba6a in groups of
/// 512), each at its own group size only.
#[test]
fn the_structure_builders_programs_are_widened_by_default() {
    let builder = [
        [0xba, 0x30, 0x55, 0x38, 0xe2, 0x8d, 0x41, 0x4c, 0xaf, 0x39, 0xa5, 0x1a, 0x4b, 0xc2, 0xf3, 0x08],
        [0xd6, 0x35, 0x3b, 0xf6, 0xdf, 0x15, 0xff, 0x8e, 0xc4, 0xaa, 0xae, 0xc1, 0x0d, 0xbf, 0x39, 0x74],
    ];
    for d in &builder {
        assert!(super::wide_by_default(d, 64));
        assert!(!super::wide_by_default(d, 128));
        assert!(!super::wide_by_default(d, 512));
    }
    let of_512 = [0xcf, 0xde, 0x86, 0x1e, 0x43, 0xde, 0x13, 0x88, 0xac, 0x25, 0xea, 0x24, 0xdf, 0xce, 0xdc, 0xd8];
    assert!(super::wide_by_default(&of_512, 512));
    assert!(!super::wide_by_default(&of_512, 64));
    assert!(!super::wide_by_default(&of_512, 128));
    assert!(!super::wide_by_default(&[0; 16], 64));
}
/// The shape of the builder's third program refused on 32-lane hosts (pipeline hash
/// e63d22c4def9ba6a, groups of 512): a ballot in a block every thread of the group runs, read
/// as a number (`s_bcnt1`) inside a skip only each console wave's first lane takes. Two console
/// waves to a group (128 threads), whose host waves meet per console wave
/// ([`lower::with_pair_meetings`]): the ballot's exchange stands at the end of the block before
/// the skip, lowered already, where a meeting cannot go; every thread of the group is there
/// once, so a group barrier can. Lane t is in the mask when t < s0; console wave w stores the
/// count of its lanes in it to dword w.
fn first_lane_counts(wrapped: bool) -> NativeProgram {
    let mut body = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE90_046A, // s_mov_b64 s[16:17], vcc
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1: the console lane
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0006, // s_cbranch_execz to the restore of EXEC
        0xBE86_1010, // s_bcnt1_i32_b64 s6, s[16:17]
        0x7E04_0206, // v_mov_b32 v2, s6
        0x2C06_0086, // v_lshrrev_b32 v3, 6, v0: the console wave
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
    ];
    body.extend(buffer_store_uav(2, 3));
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let words = if wrapped {
        // all of it inside `if (t < s1)`, taken by each console wave as a whole
        let mut w = vec![
            0x7D88_0001,                       // v_cmp_gt_u32 vcc, s1, v0
            0xBE8E_246A,                       // s_and_saveexec_b64 s[14:15], vcc
            0xBF88_0000 | body.len() as u32,   // s_cbranch_execz past it
        ];
        w.extend(body);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        w
    } else {
        body
    };
    native_of(&words, true, 128)
}

#[test]
fn a_ballot_before_a_first_lane_skip_is_exchanged_with_the_whole_group() {
    let native = first_lane_counts(false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    // (the ballot's block: the entry, which every thread runs once; the skip's block: not)
    let once = lower::once_per_thread(&st).expect("no indirect exit");
    let skip = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    let ir::Exit::Branch { not_taken: inside, .. } = p.blocks[skip].exit else { unreachable!() };
    assert!(once[skip] && !once[inside], "{once:?}");
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // (the console: each wave counts its own 64 lanes; masks across both halves)
    for s0 in [0u32, 1, 31, 32, 37, 64, 65, 100, 127, 128] {
        let Some(out) = dispatched_words(&shader, &[s0, 0], 2) else { return };
        let want = [s0.min(64), s0.saturating_sub(64).min(64)];
        assert_eq!(out, want, "s0 = {s0}");
    }
    eprintln!("ran on the hardware device: each console wave's count of both halves' lanes");
}

/// The same inside a branch each console wave takes as a whole: one console wave may skip
/// it while the other runs it, so a group barrier there would wait for threads that never
/// come. Still refused.
#[test]
fn a_ballot_inside_a_wave_wide_branch_of_several_console_waves_stays_refused() {
    let native = first_lane_counts(true);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let outer = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the outer skip");
    let wide = HashSet::from([outer]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let r = lower::with_pair_meetings(|| {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    });
    lower::TEST_HOST_WAVE.set(was);
    lower::take_needs();
    assert!(
        matches!(&r, Err(ShaderError::Unsupported { what, .. })
            if *what == "a lane mask exchanged after its block, in a group of several console waves"),
        "{:?}",
        r.map(|l| l.wave_size)
    );
}

// ---- The pair form: a half that left is not waited for, a pair that runs out stores
// ---- nothing more, and programs another form takes do not change (`lower/pair.rs`).

/// `shader` of `threads` threads on the hardware device, with the root constants `constants`
/// (s0, s1, ...) and, with `misses`, a root UAV of the pair-miss entries (root parameter 1,
/// read back after the views). `None` without a device that takes SM 6.6.
fn run_on_card(shader: &HostShader, threads: u32, constants: &[u32], misses: bool) -> Option<Vec<Vec<u32>>> {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => panic!("the pair form must run on a 32-lane card: {e}"),
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d) = (u.root, u.slot, u.dword)
            && let Some(&v) = constants.get(d as usize)
        {
            ud[u.index as usize] = v;
        }
    }
    let mut roots = vec![(0, Root::Constants(ud))];
    if misses {
        roots.push((1, Root::Uav(vec![0; 2 * super::PAIR_MISS_ENTRIES as usize])));
    }
    let out = host
        .dispatch(&root, &pso, &Dispatch { roots, views: &[View::RawUav(threads)], samplers: &[], groups: [1, 1, 1] })
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out)
}

/// `native` through the whole translation (`emit::emit`) for a host of 32-lane waves, with the
/// pair form switched on or off.
fn ladder(native: &NativeProgram, p: &ir::Program, pair: bool) -> Result<HostShader, ShaderError> {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = lower::pair::TEST_WAVE_PAIR.replace(Some(pair));
    let out = super::emit(&c, native, p, &st, &io, &res);
    lower::pair::TEST_WAVE_PAIR.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    out
}

/// The program lowered in the pair form (`wide`: its wave-wide branches), on a host of 32.
fn in_the_pair_form(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> HostShader {
    lower::with_pair_meetings(|| lowered(native, p, wide)).expect("lower in the pair form")
}

fn branches_of(p: &ir::Program, name: &str) -> HashSet<usize> {
    (0..p.blocks.len()).filter(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name)).collect()
}

/// Model a callback with lane-dependent entry and a live value per lane.
/// The two halves may meet only after the caller has established a common path.
#[test]
fn callback_firstlane_requires_a_common_path_for_paired_waves() {
    const THREADS: u32 = 128;
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: byte address
        0x7E06_0280, // v_mov_b32 v3, 0
        0x4A08_008D, // v_add_nc_u32 v4, 13, v0
        0x7D82_0000, // v_cmp_lt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz to restore
        0x7E0E_0504, // v_readfirstlane_b32 s7, v4
        0x7E06_0207, // v_mov_b32 v3, s7
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD765_0005,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v5, -1, 0
        0xD766_0005,
        0x0002_0AC1, // v_mbcnt_hi_u32_b32 v5, -1, v5: lane in the console wave
        0x4A06_0B03, // v_add_nc_u32 v3, v3, v5
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
    ];
    let native = native_of(&words, true, THREADS);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let wide = branches_of(&program, "s_cbranch_execz");
    let per_lane = lower::with_pair_meetings(|| lowered(&native, &program, &HashSet::new()));
    assert!(matches!(&per_lane, Err(ShaderError::Unsupported {
        what: "a first-lane read where not every lane runs", ..
    })), "{:?}", per_lane.err());
    let needs = lower::take_needs();
    let structure = structure::structure(&program).expect("structure");
    assert_eq!(
        lower::with_pair_meetings(|| lower::branches_around(&structure, &needs)),
        Some(wide.iter().copied().collect()),
    );

    let native64 = on_64_lanes(&native, &program);
    let paired32 = in_the_pair_form(&native, &program, &wide);
    let mut native_cases = 0;
    for limit in [0u32, 15, 31, 32, 63, 85, 95, 96, 127] {
        let expected = (0..THREADS).map(|t| {
            let first = if t > limit { (t & !63).max(limit + 1) + 13 } else { 0 };
            first + (t & 63)
        }).collect::<Vec<_>>();
        let native_readback = dispatched_words(&native64, &[limit], THREADS);
        if let Some(output) = &native_readback {
            assert_eq!(output, &expected, "native, limit {limit}");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some(output) = run_on_card(&paired32, THREADS, &[limit], true) else { return };
        assert_eq!(output[0], expected, "paired, limit {limit}");
        assert!(output[1].iter().all(|&word| word == 0), "pair meeting ran out");
        if let Some(native_output) = native_readback {
            assert_eq!(output[0], native_output, "A/B, limit {limit}");
            native_cases += 1;
        }
    }
    eprintln!("paired Wave32 first-lane readback matched the reference after reconvergence (9 paired cases, {native_cases} native)");
}

// Wave 0's lower half initializes four dwords. The group then converges at the
// barrier, and every thread, including the other console wave, publishes a read.
fn one_half_lds_initialization() -> NativeProgram {
    let mut body = vec![
        0x7E04_0200, // v_mov_b32 v2, s0: runtime LDS address
        0x7E06_028B, // v_mov_b32 v3, 11
        0x7E08_0296, // v_mov_b32 v4, 22
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz over the two dual stores
    ];
    body.extend(ds_enc_w(0x0e, 0, 1, 2, 3, 4, 0));
    body.extend(ds_enc_w(0x0e, 2, 3, 2, 3, 4, 0));
    body.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8A_0000, // s_barrier
        0x360C_0083, // v_and_b32 v6, 3, v0
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
        0x4A04_0D02, // v_add_nc_u32 v2, v2, v6
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
    ]);
    body.extend(ds_enc_w(0x36, 0, 0, 2, 0, 0, 8));
    body.extend(buffer_store_uav(8, 7));
    let mut native = native_of(&body, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    native
}

fn one_half_lds_variants() -> (NativeProgram, [HostShader; 2], Vec<(usize, u8)>) {
    use lower::lds_batch;
    let native = one_half_lds_initialization();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let wide = branches_of(&p, "s_cbranch_execz");
    let translate = |on| {
        let before = lds_batch::TEST_ON.replace(Some(on));
        lds_batch::LAST.set(Vec::new());
        let shader = in_the_pair_form(&native, &p, &wide);
        lds_batch::TEST_ON.set(before);
        (shader, lds_batch::LAST.take())
    };
    let (a, _) = translate(false);
    let (b, sites) = translate(true);
    let barriers = |shader: &HostShader| super::bitcode::census::barrier_modes(&shader.dxil).unwrap().len();
    assert!(barriers(&b) < barriers(&a), "the two instruction sites must share a meeting");
    assert_eq!(sites.len(), 2);
    (native, [a, b], sites)
}

#[test]
fn one_half_lds_batch_sites_execute_in_the_native_oracle() {
    use crate::oracle64::{self, Dispatch, Poison, World};
    let (native, _, sites) = one_half_lds_variants();
    let watch = Poison { one_half: sites.into_iter().collect(), ..Poison::default() };
    for (seed, base) in [(0, 0), (1, 16)] {
        let dispatch = Dispatch { group: [0; 3], user: vec![base, 0, 0, 0, 0] };
        let out = oracle64::run_with(&native, World { seed }, &dispatch, 100_000, Some(&watch)).unwrap();
        assert_eq!((out.halved, out.strays), (2, 0), "both marked stores must run from their proven half");
        let word = base as usize / 4;
        assert_eq!(&out.lds[word..word + 4], &[11, 22, 11, 22]);
        let expected = [11, 22].into_iter().cycle().take(128).collect::<Vec<_>>();
        assert_eq!(out.memory.words.values().copied().collect::<Vec<_>>(), expected);
    }
}

#[test]
#[ignore = "requires a 32-lane hardware D3D12 device"]
fn one_half_lds_batch_preserves_gpu_output() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (_, variants, _) = one_half_lds_variants();
    let expected = [11, 22].into_iter().cycle().take(128).collect::<Vec<_>>();
    for base in [0, 16] {
        for shader in &variants {
            let out = run_on_card(shader, 128, &[base], true).expect("hardware device");
            assert_eq!(out[0], expected, "every lane's published LDS value");
            assert!(out[1].iter().all(|&d| d == 0), "paired-wave watchdog");
        }
    }
}

/// Thread t's bit `1 << ((t >> 1) & 31)`, OR'd over the console wave by the threads below s0
/// inside `if (t < s0)`, each storing it at dword t.
fn pair_or_words() -> Vec<u32> {
    let mut words = vec![
        0x3410_0082,      // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281,      // v_mov_b32 v5, 1
        0x2C0C_0081,      // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06,      // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000,      // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,      // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0xE070_1000,
        0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    words
}

/// A lane mask read as data where not every lane runs, and a scalar it sets read after: inside
/// `if (t < s0)` the lanes count those of them with `(t >> 1) < s1` (`s_bcnt1` of a compare's
/// mask) into s7, which every thread stores after the branch (1000 where no lane of the console
/// wave went in).
const LANE_COUNT_WORDS: [u32; 13] = [
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
    0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
    0xBE87_03FF,
    1000,        // s_mov_b32 s7, 1000
    0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0002, // s_cbranch_execz past the count
    0x7D88_0C01, // v_cmp_gt_u32 vcc, s1, v6
    0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7E00_0207, // v_mov_b32 v0, s7
    0xE070_1000,
    0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
];

fn lane_count_reference(threads: u32, branch_limit: u32, count_limit: u32) -> Vec<u32> {
    (0..threads)
        .map(|thread| {
            let wave = thread & !63;
            let lanes = wave..(wave + 64).min(threads).min(branch_limit);
            if lanes.is_empty() {
                return 1000;
            }
            lanes.filter(|&lane| lane >> 1 < count_limit).count() as u32
        })
        .collect()
}

#[test]
#[ignore = "requires a physical D3D12 GPU with Wave32"]
fn experimental_cfg_lowers_nested_exec_from_guest_isa() {
    use super::wave_cfg::{self, Mode};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut words = vec![
        0x7E12_0300, // v_mov_b32 v9, v0: keep the original lane index
        0x7D88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xBF88_0000 | LANE_COUNT_WORDS.len() as u32, // skip to outer EXEC restore
    ];
    words.extend_from_slice(&LANE_COUNT_WORDS);
    words.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
    words.extend_from_slice(&[
        0x7D88_1203, // v_cmp_gt_u32 vcc, s3, v9
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xBF88_000A, // skip the lane-private effects
        0x3410_1282, // v_lshlrev_b32 v8, 2, v9
        0x7E14_02FF, // v_mov_b32 v10, 90
        90,
        0xE0C8_1100, // buffer_atomic_add v10, v8, s[8:11], offset:256
        0x8002_0A08,
        0x7E14_0283, // v_mov_b32 v10, 3
        0xE0C8_5100, // buffer_atomic_add v10, v8, s[8:11], offset:256 glc
        0x8002_0A08,
        0xE070_1200, // buffer_store_dword v10, v8, s[8:11], offset:512
        0x8002_0A08,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ]);
    let native = native(&words);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut variants = [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective]
        .map(|mode| wave_cfg::emit(&container, &native, &program, mode).unwrap_or_else(|error| panic!("{mode:?}: {error}")));
    assert_eq!(variants[0].width, 64);
    assert_eq!(variants[1].width, 32);
    assert_eq!(variants[2].width, 32);
    assert!(!variants[2].exchange_blocks.is_empty());
    assert!(variants[2].retired_exchange_fences > 0);
    assert!(variants[2].widened.len() < variants[1].widened.len());
    let output = std::env::var_os("XORCIST_WAVE_CFG_OUTPUT").map(std::path::PathBuf::from);
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("local DXIL validator");
    let host = Host::new(false).expect("physical D3D12 device");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query matches the output structure and size.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut waves).cast(), size_of_val(&waves) as u32,
        ).expect("wave capabilities");
    }
    let supported = |width| waves.WaveOps.as_bool()
        && (waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&width);
    assert!(supported(32), "the paired hardware probes require Wave32");
    let mut pipelines = Vec::new();
    for (name, variant) in ["native", "paired", "selective"].into_iter().zip(&mut variants) {
        validator.validate(&mut variant.shader.dxil).expect("valid DXIL");
        eprintln!("{name}: width {}, widened {:?}, demanded exchanges {:?}, retired fences {}",
            variant.width, variant.widened, variant.exchange_blocks, variant.retired_exchange_fences);
        if let Some(path) = &output {
            std::fs::write(path.join(format!("{name}.dxil")), &variant.shader.dxil).expect("DXIL output");
        }
        pipelines.push(if supported(variant.width) {
            Some(host.compute_pipeline(&variant.shader).expect("compute pipeline"))
        } else {
            eprintln!("{name}: width {} unsupported on this adapter", variant.width);
            None
        });
    }

    let constants = [[64, 32, 64, 37], [52, 16, 57, 0], [25, 16, 40, 64], [0, 0, 45, 54], [64, 32, 0, 24]];
    let mut timings = [Vec::new(), Vec::new(), Vec::new()];
    let mut log = String::new();
    for sample in 0..65 {
        let [branch, count, outer, local] = constants[sample % constants.len()];
        let counted = (0..branch.min(outer)).filter(|&lane| lane >> 1 < count).count() as u32;
        let expected: Vec<_> = (0..64).map(|lane| {
            if lane >= outer { 0 } else if branch == 0 { 1000 } else { counted }
        }).chain((0..64).map(|lane| if lane < local { 93 } else { 0 }))
            .chain((0..64).map(|lane| if lane < local { 90 } else { 0 })).collect();
        for i in [sample % 3, (sample + 1) % 3, (sample + 2) % 3] {
            let Some((root, pso)) = &pipelines[i] else { continue };
            let shader = &variants[i].shader;
            let mut params = vec![0; shader.user_data_dwords().max(1) as usize];
            for binding in &shader.user_data {
                if let (RootType::Constants, 0, dword) = (binding.root, binding.slot, binding.dword)
                    && let Some(&word) = [branch, count, outer, local].get(dword as usize)
                {
                    params[binding.index as usize] = word;
                }
            }
            let (words, timing) = host.dispatch_timed(root, pso, &Dispatch {
                roots: vec![(0, Root::Constants(params))], views: &[View::RawUav(192)],
                samplers: &[], groups: [1, 1, 1],
            }).expect("timed dispatch");
            assert_eq!(words[0], expected, "variant {i}, inputs {branch}/{count}/{outer}");
            let gpu_us = timing.gpu.as_secs_f64() * 1e6;
            if sample >= 5 {
                timings[i].push(gpu_us);
            }
            if output.is_some() {
                use std::fmt::Write as _;
                writeln!(log, "{sample},{i},{branch},{count},{outer},{local},{gpu_us:.3},{:?}", words[0]).expect("readback");
            }
        }
    }
    for (name, times) in ["native", "paired", "selective"].into_iter().zip(&mut timings) {
        if times.is_empty() { continue; }
        times.sort_by(f64::total_cmp);
        eprintln!("{name}: p50 {:.3} us, p95 {:.3} us, p99 {:.3} us", times[29], times[56], times[59]);
    }
    if let Some(path) = output {
        std::fs::write(path.join("readback.txt"), log).expect("hardware readback output");
        std::fs::write(path.join("guest.gfx10"), &native.code).expect("synthetic guest instruction output");
    }
}

/// A separate exit and latch, as in original LongStack. The low half retires
/// after one iteration and the high half after two. The scalar counts every
/// guest iteration while the vector counter follows EXEC.
fn divergent_exit_fixture(threads: u32) -> NativeProgram {
    native_of(&[
        0x2C0E_0085, // v_lshrrev_b32 v7, 5, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec (parent)
        0xBE94_047E, // s_mov_b64 s[20:21], exec (remaining)
        0xBE80_0380, // s_mov_b32 s0, 0
        0x8000_8100, // loop: s_add_u32 s0, s0, 1
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7D84_0B07, // v_cmp_eq_u32 vcc, v7, v5
        0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc (retiring lanes)
        0x8A94_7E14, // s_andn2_b64 s[20:21], s[20:21], exec
        0xBF84_0002, // s_cbranch_scc0 done (all remaining bits clear)
        0x87FE_1410, // s_and_b64 exec, s[16:17], s[20:21]
        0xBF82_FFF8, // s_branch loop
        0xBEFE_040E, // done: s_mov_b64 exec, s[14:15]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000, 0x8002_0501, // buffer_store_dword v5, v1, s[8:11], 0 offen
        0x7E04_0200, // v_mov_b32 v2, s0
        0xE070_1100, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:256
    ], true, threads)
}

#[test]
fn paired_cfg_remaining_mask_exit() {
    use super::wave_cfg::{self, Mode};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let native = divergent_exit_fixture(64);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let st = structure::structure(&program).expect("guest EXEC SSA");
    let exit = program.blocks.iter().position(|b| b.insts.last().is_some_and(|i| i.name() == "s_cbranch_scc0")).unwrap();
    assert_eq!(st.wave_any[exit], Some(false));
    assert!(matches!(program.blocks[exit].exit, ir::Exit::Branch { .. }));
    let output = std::env::var_os("XORCIST_WAVE_LOOP_OUTPUT").map(std::path::PathBuf::from);
    for mode in [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective] {
        let mut report = wave_cfg::emit(&container, &native, &program, mode).unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        assert_eq!(report.width, if mode == Mode::Native { 64 } else { 32 });
        if let Some(output) = &output {
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref())
                .expect("local DXIL validator");
            validator.validate(&mut report.shader.dxil).expect("valid DXIL");
            std::fs::write(output.join(format!("{mode:?}.dxil")), &report.shader.dxil).expect("save DXIL");
            let host = Host::new(false).expect("physical D3D12 device");
            let (root, pipeline) = host.compute_pipeline(&report.shader).expect("compute pipeline");
            let out = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; report.shader.user_data_dwords().max(1) as usize]))],
                views: &[View::RawUav(128)], samplers: &[], groups: [1, 1, 1],
            }).expect("paired loop execution");
            std::fs::write(output.join(format!("{mode:?}.readback")),
                out[0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).expect("save readback");
            let expected: Vec<_> = (0..64).map(|lane| 1 + (lane >> 5)).chain([2; 64]).collect();
            assert_eq!(out[0], expected, "{mode:?}: vector and scalar loop counters");
            eprintln!("{mode:?}: all vector and scalar loop counters match");
            std::fs::write(output.join("guest.gfx10"), &native.code).expect("save guest code");
        }
    }
    let outside_group = divergent_exit_fixture(128);
    assert!(wave_cfg::emit(&container, &outside_group, &program, Mode::PairedBaseline).is_err());
}

#[test]
fn adaptive_wave_selection_distinguishes_lane_local_compute_from_first_lane() {
    use super::wave_cfg::{self, Execution, Mode};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut cases = Vec::new();
    let lane_local = [0x4A04_0081]; // v_add_nc_u32 v2, 1, v0
    let first_lane = [
        0x4A04_0081, // v_add_nc_u32 v2, 1, v0
        0x7E0C_0502, // v_readfirstlane_b32 s6, v2
        0x7E04_0206, // v_mov_b32 v2, s6
    ];
    let guest_lane = [
        0xD765_0002, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xD766_0002, 0x0002_04C2, // v_mbcnt_hi_u32_b32 v2, -2, v2
    ];
    let full_lane = [
        0xD765_0002, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xBF80_0000, // s_nop 0
        0xD766_0002, 0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
    ];
    let changed_exec = [
        0x7E04_0287, // v_mov_b32 v2, 7
        0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xD765_0002, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD766_0002, 0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
    ];
    let active_lane = [
        0xD765_0002, 0x0001_007E, // v_mbcnt_lo_u32_b32 v2, exec_lo, 0
        0xD766_0002, 0x0002_047F, // v_mbcnt_hi_u32_b32 v2, exec_hi, v2
    ];
    for (body, shared, expected_words) in [
        (&lane_local[..], false, (1..=64).collect::<Vec<_>>()),
        (&first_lane[..], true, vec![1; 64]),
        (&guest_lane[..], false, (0..64).map(|lane| lane - u32::from(lane > 32)).collect()),
        (&full_lane[..], false, (0..64).collect()),
        (&changed_exec[..], false, (0..64).map(|lane| if lane < 32 { lane } else { lane - 32 + 7 }).collect()),
        (&active_lane[..], true, (0..64).collect()),
    ] {
        let mut words = body.to_vec();
        words.extend([
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ]);
        let native = native(&words);
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        assert!(wave_cfg::emit_adaptive(&container, &native, &program, &[]).is_err());
        for (supported, expected) in [
            (&[32, 64][..], Execution::NativeWave64),
            (&[32][..], Execution::PairedWave32),
        ] {
            let (execution, shader) = wave_cfg::emit_adaptive(&container, &native, &program, supported)
                .expect("exact adaptive compute");
            assert_eq!(execution, if shared { expected } else { Execution::Independent });
            if body == full_lane
                && let Some(text) = super::tests::dump_dxil(&shader.dxil)
            {
                assert!(text.contains("call i32 @dx.op.flattenedThreadIdInGroup"));
                assert!(!text.contains("call i32 @dx.op.unaryBits"), "{text}");
            }
            cases.push((execution, shader, expected_words.clone()));
        }
        if body == guest_lane {
            for (mode, execution) in [
                (Mode::Native, Execution::NativeWave64),
                (Mode::PairedBaseline, Execution::PairedWave32),
                (Mode::PairedSelective, Execution::PairedWave32),
            ] {
                let report = wave_cfg::emit(&container, &native, &program, mode)
                    .expect("forced-width lane-number reference");
                cases.push((execution, report.shader, expected_words.clone()));
            }
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    let waves = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    };
    let supports = |width| waves.is_ok() && options.WaveOps.as_bool()
        && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&width);
    for (execution, shader, expected) in cases {
        let supported = match execution {
            Execution::Independent => true,
            Execution::NativeWave64 => supports(64),
            Execution::PairedWave32 | Execution::FoldedWave32 => supports(32),
        };
        if !supported { continue; }
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive dispatch");
        assert_eq!(rows[0], expected);
    }
}

#[test]
fn adaptive_first_lane_needs_no_wave_when_its_source_is_uniform() {
    use super::wave_cfg::{self, Execution};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let container = crate::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut cases = Vec::new();
    for (add, expected_plan) in [(0x4A04_0481, Execution::Independent), (0x4A04_0081, Execution::PairedWave32)] {
        let native = native(&[
            0x7E04_0200, // v_mov_b32 v2, s0
            add, // v_add_nc_u32 v2, 1, v2 or v0
            0x7E0C_0502, // v_readfirstlane_b32 s6, v2
            0x7E04_0206, // v_mov_b32 v2, s6
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ]);
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let (plan, report) = wave_cfg::report_adaptive(&container, &native, &program, &[32])
            .expect("exact first-lane plan");
        assert_eq!(plan, expected_plan);
        assert_eq!(report.dependencies.cross_half_exchanges != 0, plan == Execution::PairedWave32);
        cases.push((report.shader, plan == Execution::Independent));
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::for_pipeline_check() else { return };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the OPTIONS1 query writes to the corresponding live output structure.
    let wave_range = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    };
    let supports_pair = wave_range.is_ok() && options.WaveOps.as_bool()
        && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&32);
    for (shader, uniform) in cases {
        if !uniform && !supports_pair {
            continue;
        }
        let (root, pipeline) = host.compute_pipeline(&shader).expect("first-lane pipeline");
        for value in [19u32, u32::MAX - 2] {
            let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if u.root == RootType::Constants && u.dword == 0 { constants[u.index as usize] = value; }
            }
            let rows = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1],
            }).expect("first-lane dispatch");
            let expected = if uniform { value.wrapping_add(1) } else { 1 };
            assert_eq!(rows[0], vec![expected; 64], "uniform={uniform} constant={value}");
        }
        eprintln!("first-lane readback matched all 64 lanes for both constants (uniform: {uniform})");
    }
}

#[test]
fn adaptive_lane_numbers_restart_in_each_logical_wave() {
    use super::wave_cfg::{self, Execution, Mode};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let lane_count = [
        0xD765_0002, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xD766_0002, 0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
    ];
    let store = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let words = [lane_count.as_slice(), &store].concat();
    let mut cases = Vec::new();
    for threads in [32, 48, 96, 128, 129, 192, 1024] {
        let native = native_of(&words, true, threads);
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        assert!(wave_cfg::emit(&container, &native, &program, Mode::PairedSelective).is_err());
        for widths in [&[32][..], &[32, 64][..]] {
            let (execution, shader) = wave_cfg::emit_adaptive(&container, &native, &program, widths)
                .expect("independent logical wave coordinates");
            assert_eq!(execution, Execution::Independent);
            cases.push((shader, threads, (0..threads).map(|thread| thread % 64).collect::<Vec<_>>()));
        }
    }

    // Reading the first lane of v0 really does need the guest wave's partition.
    let first_lane = [
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0
        0x7E04_0206, // v_mov_b32 v2, s6
    ];
    let first_lane_words = [first_lane.as_slice(), &store].concat();
    let mut cross_half_uav = cross_half_uav_order_program(5, 40, false);
    let StageIo::Cs(ref mut io) = cross_half_uav.io else { unreachable!() };
    io.threads = [128, 1, 1];
    let uav_program = ir::build(&cross_half_uav.code, cross_half_uav.wave64, cross_half_uav.vgprs)
        .expect("guest UAV ordering IR");
    for widths in [&[32][..], &[32, 64][..]] {
        for threads in [128, 192, 1024] {
            let native = native_of(&first_lane_words, true, threads);
            let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
            let (plan, shader) = wave_cfg::emit_adaptive(&container, &native, &program, widths)
                .expect("exact folded first lane");
            assert_eq!(plan, Execution::FoldedWave32);
            cases.push((shader, threads, (0..threads).map(|thread| thread & !63).collect()));
        }
        assert!(matches!(wave_cfg::emit_adaptive(&container, &cross_half_uav, &uav_program, widths),
            Err(ShaderError::Unsupported { .. })));
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for (shader, threads, expected) in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(threads)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive dispatch");
        assert_eq!(rows[0], expected, "{threads} threads");
    }
}

#[test]
fn adaptive_first_lane_is_local_to_a_single_thread_group() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut native = native_of(&[
        0x7E00_0206, // v_mov_b32 v0, s6 (group X)
        0x4A04_0081, // v_add_nc_u32 v2, 1, v0
        0x7E0E_0502, // v_readfirstlane_b32 s7, v2
        0x7E04_0207, // v_mov_b32 v2, s7
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ], true, 1);
    let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
    cs.rsrc2 = (6 << 1) | (1 << 7); // group X follows the six user SGPRs
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, &native, &program, &[32])
        .expect("one active guest thread");
    assert_eq!(plan, Execution::Independent);

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let (root, pipeline) = host.compute_pipeline(&shader).expect("singleton pipeline");
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &[View::RawUav(129)], samplers: &[], groups: [129, 1, 1],
    }).expect("singleton dispatch");
    assert_eq!(rows[0], (1..=129).collect::<Vec<_>>());
}

#[test]
fn adaptive_group_layout_preserves_thread_coordinates() {
    use super::wave_cfg::{self, Execution, Mode};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let body = [
        0x3406_0284, // v_lshlrev_b32 v3, 4, v1
        0x4A06_0700, // v_add_nc_u32 v3, v0, v3
        0x3408_0682, // v_lshlrev_b32 v4, 2, v3
        0x4A0A_0681, // v_add_nc_u32 v5, 1, v3
        0xE070_1000, 0x8002_0504, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut cases = Vec::new();
    for threads in [[1, 1, 1], [16, 16, 1], [32, 33, 1]] {
        let mut native = native(&body);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= 1 << 11;
        cs.threads = threads;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        assert!(wave_cfg::emit(&container, &native, &program, Mode::PairedSelective).is_err());
        for widths in [&[32][..], &[32, 64][..]] {
            let result = wave_cfg::emit_adaptive(&container, &native, &program, widths);
            let count = threads[0] * threads[1];
            if count > 1024 {
                assert!(matches!(result, Err(ShaderError::Unsupported {
                    what: "invalid compute group dimensions", ..
                })));
            } else {
                let (execution, shader) = result.expect("independent thread coordinates");
                assert_eq!(execution, Execution::Independent);
                cases.push((shader, count));
            }
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for (shader, count) in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(count)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive dispatch");
        assert_eq!(rows[0], (1..=count).collect::<Vec<_>>());
    }
}

#[test]
fn adaptive_multi_wave_lds_requires_private_thread_footprints() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut cases = Vec::new();
    for read_offset in [0, 256, 768] {
        let body = [
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xD8D8_0000 | read_offset, 0x0200_0001, // ds_read_b32 v2, v1 offset:read_offset
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ];
        let mut native = native_of(&body, true, 128);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= 2 << 15;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        for widths in [&[32][..], &[32, 64][..]] {
            let result = wave_cfg::emit_adaptive(&container, &native, &program, widths);
            if read_offset == 0 {
                let (execution, shader) = result.expect("thread-private LDS");
                assert_eq!(execution, Execution::Independent);
                cases.push(shader);
            } else {
                let expected = if read_offset == 256 {
                    "LDS accesses may alias across threads without a proved group barrier"
                } else {
                    "LDS footprint exceeds the allocated group memory"
                };
                assert!(matches!(result, Err(ShaderError::Unsupported { what, .. }) if what == expected),
                    "cross-thread or out-of-bounds LDS access at offset {read_offset}");
            }
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let expected: Vec<_> = (0..128).collect();
    for shader in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(128)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive LDS dispatch");
        assert_eq!(rows[0], expected);
    }
}

#[test]
fn adaptive_lds_orders_cross_wave_reads_at_a_common_barrier() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let write = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0x4A04_00FF, 128, // v_add_nc_u32 v2, 128, v0
        0xD834_0200, 0x0000_0201, // ds_write_b32 v1, v2 offset:512
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    let read = [
        0xD8D8_0100, 0x0200_0001, // ds_read_b32 v2, v1 offset:256
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let divergent_barrier = [
        0x7D88_00C0, // v_cmp_gt_u32 vcc, 64, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xBF88_0001, // s_cbranch_execz to the restore
        0xBF8A_0000, // s_barrier
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ];
    let mut cases = Vec::new();
    for (barrier, ordered) in [(&[0xBF8A_0000][..], true), (&[][..], false), (&divergent_barrier[..], false)] {
        let body = [write.as_slice(), barrier, &read].concat();
        let mut native = native_of(&body, true, 128);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= 2 << 15;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let result = wave_cfg::emit_adaptive(&container, &native, &program, &[32]);
        if ordered && super::group_sync() != 0 {
            let (execution, shader) = result.expect("LDS epochs separated by a common barrier");
            assert_eq!(execution, Execution::Independent);
            assert!(super::bitcode::census::barrier_modes(&shader.dxil).expect("barriers").contains(&11));
            cases.push(shader);
        } else {
            assert!(matches!(result, Err(ShaderError::Unsupported { .. })));
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for shader in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(128)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive barrier dispatch");
        assert_eq!(rows[0], (64..192).collect::<Vec<_>>());
    }
}

#[test]
fn adaptive_lds_resolves_forward_address_phis_per_thread() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mut shader = None;
    for equivalent in [true, false] {
        let body = [
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF84_0002, // s_cbranch_scc0 to the other address calculation
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xBF82_0002, // s_branch to the join
            if equivalent { 0x4A02_0100 } else { 0x4A02_0081 }, // v1 = v0 + v0 or v0 + 1
            0x3402_0281, // v_lshlrev_b32 v1, 1, v1
            0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xD8D8_0000, 0x0200_0001, // ds_read_b32 v2, v1
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ];
        let mut native = native_of(&body, true, 128);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= 1 << 15;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        assert!(program.blocks.iter().flat_map(|b| &b.phis).any(|p| p.reg == crate::ir::Reg::V(1)));
        let translated = wave_cfg::emit_adaptive(&container, &native, &program, &[32]);
        if equivalent {
            let (plan, compiled) = translated.expect("identical address at the join");
            assert_eq!(plan, Execution::Independent);
            shader = Some(compiled);
        } else {
            assert!(matches!(translated, Err(ShaderError::Unsupported { .. })));
        }
    }

    let shader = shader.expect("independent shader");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let (root, pipeline) = host.compute_pipeline(&shader).expect("forward-PHI pipeline");
    let expected: Vec<_> = (0..128).collect();
    for discriminator in [0, 1] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        constants[0] = discriminator;
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(constants))],
            views: &[View::RawUav(128)], samplers: &[], groups: [1, 1, 1],
        }).expect("forward-PHI dispatch");
        assert_eq!(rows[0], expected);
    }
}

#[test]
fn adaptive_lds_proves_each_component_of_permuted_addresses() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let setup = [
        0x3A04_00A0, // v_xor_b32 v2, 32, v0
        0x3404_0483, // v_lshlrev_b32 v2, 3, v2
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0
        0x4A06_00FF, 128, // v_add_nc_u32 v3, 128, v0
    ];
    let mut cases = Vec::new();
    let restrict = [0x7D88_00C0, 0xBE8E_246A]; // v0 < 64; save EXEC and select those threads
    let restore = 0xBEFE_040E; // s_mov_b64 exec, s[14:15]
    for (threads, write, read, offset, blocks, barrier, guarded, refusal) in [
        (64, 0x0e, 0x37, 1, 1, true, false, None),
        (64, 0x0e, 0x37, 1, 1, false, false, Some("may alias")),
        (128, 0x0e, 0x37, 1, 2, true, false, None),
        (128, 0x0f, 0x38, 4, 4, true, false, None),
        (128, 0x0f, 0x38, 4, 3, true, true, None),
        (128, 0x0e, 0x37, 1, 2, false, false, Some("may alias")),
        (128, 0x0e, 0x37, 2, 3, true, false, Some("may alias")),
        (128, 0x0f, 0x38, 4, 3, true, false, Some("exceeds")),
    ] {
        let mut body = setup.to_vec();
        if guarded {
            body.extend(restrict);
        }
        body.extend(ds_enc_w(write, 0, offset, 2, 0, 3, 0));
        body.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
        if guarded {
            body.push(restore);
        }
        if barrier {
            body.push(0xBF8A_0000); // s_barrier
        }
        if guarded {
            body.extend(restrict);
        }
        body.extend(ds_enc_w(read, 0, offset, 1, 0, 0, 4));
        body.push(0xBF8C_C07F);
        body.extend(buffer_store_uav(4, 1));
        body.push(0x4A0C_0284); // v_add_nc_u32 v6, 4, v1
        body.extend(buffer_store_uav(5, 6));
        if guarded {
            body.push(restore);
        }

        let mut native = native_of(&body, true, threads);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= blocks << 15;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let result = wave_cfg::emit_adaptive(&container, &native, &program, &[32, 64]);
        if let Some(reason) = refusal.or_else(|| (super::group_sync() == 0).then_some("may alias")) {
            if threads == 64 {
                assert_eq!(result.expect("implicit wave ordering").0, Execution::NativeWave64);
            } else {
                assert!(matches!(result, Err(ShaderError::Unsupported { what, .. }) if what.contains(reason)), "{result:?}");
            }
        } else {
            let (execution, shader) = result.expect("permuted composite LDS proof");
            assert_eq!(execution, Execution::Independent);
            assert!(super::bitcode::census::barrier_modes(&shader.dxil).expect("barriers").contains(&11));
            cases.push((shader, threads, guarded));
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for (shader, threads, guarded) in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive composite LDS pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(threads * 2)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive composite LDS dispatch");
        let expected: Vec<_> = (0..if guarded { 64 } else { threads })
            .flat_map(|tid| [tid ^ 32, (tid ^ 32) + 128]).collect();
        assert_eq!(&rows[0][..expected.len()], expected);
    }
}

#[test]
#[ignore = "archived LDS containers in XORCIST_LDS_COMPOSITE_FIXTURE and a D3D12 adapter"]
fn recovered_composite_lds_archive() {
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let path = std::env::var_os("XORCIST_LDS_COMPOSITE_FIXTURE").expect("directory with archived containers");
    let path = std::path::Path::new(&path);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    }.expect("wave support");
    let wave_sizes: Vec<_> = std::iter::once(None).chain([32, 64].into_iter().filter(|width| {
        options.WaveOps.as_bool() && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(width)
    }).map(Some)).collect();
    let groups = [8, 1, 1];
    let width = 16 * groups[0];
    // Equal to high16 on alternating rows after the guest's +1 to low16.
    // The guest publishes a coverage mask and a mismatch mask for every column.
    let pixels: Vec<[f32; 4]> = (0..16).flat_map(|y| (0..width).map(move |x| {
        let low = if (x + y) % 2 == 0 { 0x3f7f } else { 0x3f7e };
        [f32::from_bits(0x3f80_0000 | low), 0.0, 0.0, 0.0]
    })).collect();
    for (hash, masks) in [
        ("51f0ce64fa331f4d", [[0xffff, 0xffff], [0xaaaa, 0x5555]]),
        ("6d1f98f5094e463a", [[0, 0], [0xffff, 0xffff]]),
        // The unchecked variants read the two LDS words separately.
        ("a1c69e585da63003", [[0xffff, 0xffff], [0xaaaa, 0x5555]]),
        ("b233a46eb9e0afed", [[0, 0], [0xffff, 0xffff]]),
    ] {
        let bytes = std::fs::read(path.join(format!("{hash}.bin"))).expect("archived container");
        assert_eq!(&blake3::hash(&bytes).to_hex()[..16], hash);
        let container = crate::Container::parse(&bytes).expect("container");
        let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
            .expect("guest programs");
        let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
        let program = crate::spill::build(native).expect("guest IR");
        let expected = masks.map(|values| {
            (0..width).flat_map(|x| [values[(x % 2) as usize]; 4]).collect::<Vec<_>>()
        });
        for &wave_size in &wave_sizes {
            lower::TEST_WAVE_SIZE_METADATA.set(wave_size);
            let result = super::wave_cfg::emit_adaptive(&container, native, &program, &[32]);
            lower::TEST_WAVE_SIZE_METADATA.set(None);
            let (plan, shader) = result.expect("adaptive composite LDS lowering");
            assert_eq!(plan, super::wave_cfg::Execution::Independent);
            let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
            let rows = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
                views: &[View::Cbv(&[0; 4]), View::Texture(width, 16, &pixels),
                    View::TextureUav(width, 1), View::TextureUav(width, 1), View::Cbv(&[0; 4])],
                samplers: &[], groups,
            }).expect("archived composite LDS dispatch");
            assert_eq!(rows, expected, "{hash}, {wave_size:?}");
            eprintln!("{hash} {wave_size:?}: verified {width} texels in both UAVs");
        }
    }
}

#[test]
#[ignore = "XDXC cohort fixtures in XORCIST_WAVE_EXEC_FIXTURE and a D3D12 adapter"]
fn restored_exec_prefix_matches_the_guest_mask_on_hardware() {
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let path = std::env::var_os("XORCIST_WAVE_EXEC_FIXTURE").expect("directory with XDXC cohort fixtures");
    let path = std::path::Path::new(&path);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    }.expect("wave support");
    assert!(options.WaveOps.as_bool());
    let supports = |w| (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&w);
    let groups = [8, 1, 1];
    for wave in [32, 64].into_iter().filter(|&w| supports(w)) {
        let fixtures = [31, 32, 33, 48, 63, 65, 96, 128].map(|threads| ("cohorts", threads))
            .into_iter().chain([("guarded_lds", 128), ("group_branch", 128)]);
        for (entry, threads) in fixtures {
            let expected: Vec<_> = (0..groups[0]).flat_map(|group| (0..threads).map(move |tid| {
                let first = tid / wave * wave;
                match entry {
                    "cohorts" => {
                        let key = (tid + group) % 3;
                        let iteration = (key + 3 - (first + group) % 3) % 3;
                        (iteration << 16) | (key << 8) | (tid - first)
                    }
                    "guarded_lds" => {
                        let writer = (tid & 63) ^ 32;
                        ((writer + 1) << 16) | ((writer ^ 63) + group)
                    }
                    "group_branch" if group & 1 != 0 => first + wave - 1 + group,
                    "group_branch" => (first..first + wave).map(|thread| thread ^ group).sum(),
                    _ => unreachable!(),
                }
            })).collect();
            for opt in ["Od", "O1", "O2", "O3"] {
                for backend in ["raw", "aco-only"] {
                    let name = format!("{entry}-{threads}-wave{wave}-{opt}.{backend}.cso");
                    let bytes = std::fs::read(path.join(&name)).unwrap_or_else(|error| panic!("{name}: {error}"));
                    let shader = super::translate(&bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
                    check_sdk_dispatch(&host, &shader, groups, &expected, &name);
                }
            }
        }
    }
    if supports(32) {
        check_sdk_peer_plans(&host, path, groups, supports(64));
    }
}

fn check_sdk_dispatch(host: &Host, shader: &HostShader, groups: [u32; 3], expected: &[u32], name: &str) {
    assert_eq!(shader.root_uavs, [0], "{name}");
    let (root, pipeline) = host.compute_pipeline(shader).unwrap_or_else(|error| panic!("{name}: {error}"));
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![
            (0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize])),
            (1, Root::Uav(vec![u32::MAX; expected.len()])),
        ],
        views: &[], samplers: &[], groups,
    }).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert_eq!(rows[0], expected, "{name}");
    eprintln!("{name}: verified {} lanes", expected.len());
}

#[test]
#[ignore = "requires the archived Compute in XORCIST_PAIRED_COMPUTE_FIXTURE and a Wave32 adapter"]
fn production_wave32_loads_the_proved_paired_compute_pipeline() {
    let path = std::env::var_os("XORCIST_PAIRED_COMPUTE_FIXTURE").expect("captured Compute container");
    let bytes = std::fs::read(path).expect("captured shader bytes");
    let id = blake3::hash(&bytes).to_hex();
    let container = crate::Container::parse(&bytes).expect("guest container");
    let part = container.part(crate::FourCC::DXIL).or(container.part(crate::FourCC::ACCC)).expect("native part");
    let programs = crate::native_programs(part.data).expect("native programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("Compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let paired = super::wave_cfg::emit(&container, native, &program, super::wave_cfg::Mode::PairedSelective)
        .expect("exact paired lowering");
    assert_eq!(paired.width, 32);
    assert!(paired.dependencies.cross_half_exchanges > 0);

    super::lower::TEST_HOST_WAVE.set(Some(32));
    let translated = super::with_program(&id[..16], || super::translate(&bytes));
    super::lower::TEST_HOST_WAVE.set(None);
    let translated = translated.expect("production shader with the same program context as the worker");
    assert_eq!(translated.dxil, paired.shader.dxil, "production must use the proved path");

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let _ = host.compute_pipeline(&translated).expect("RTX Compute PSO");
    eprintln!("{}: paired Wave32 PSO, {} cross-half exchanges, {} group votes",
        &id[..16], paired.dependencies.cross_half_exchanges, paired.dependencies.group_votes);
}

fn check_sdk_peer_plans(host: &Host, path: &std::path::Path, groups: [u32; 3], wave64: bool) {
    use super::wave_cfg::{self, Execution, Mode};

    for width in [32, 64] {
        let expected: Vec<_> = (0..groups[0]).flat_map(|group| {
            (0..64).map(move |lane| (lane ^ (width / 2) ^ (group & 7)) * 3 + group)
        }).collect();
        for (entry, plan32) in [("local_peer", Execution::Independent), ("half_exchange", Execution::PairedWave32)] {
            for opt in ["Od", "O1", "O2", "O3"] {
                for backend in ["raw", "aco-only"] {
                    let name = format!("{entry}-64-wave{width}-{opt}.{backend}.cso");
                    let data = std::fs::read(path.join(&name)).unwrap_or_else(|error| panic!("{name}: {error}"));
                    if width == 32 {
                        let host_shader = super::translate(&data).unwrap_or_else(|error| panic!("{name}: {error}"));
                        check_sdk_dispatch(host, &host_shader, groups, &expected, &name);
                        continue;
                    }
                    let container = crate::Container::parse(&data).expect("SDK shader container");
                    let part = container.part(crate::FourCC::DXIL).or(container.part(crate::FourCC::ACCC))
                        .expect("SDK shader code");
                    let natives = crate::native_programs(part.data).expect("SDK program");
                    let native = natives.iter().find(|p| p.stage == HwStage::Cs).expect("SDK compute program");
                    let program = crate::spill::build(native).expect("SDK guest IR");
                    let (plan, report) = wave_cfg::report_adaptive(&container, native, &program, &[32])
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    assert_eq!(plan, plan32, "{name}");
                    if plan == Execution::PairedWave32 {
                        assert!(report.dependencies.cross_half_exchanges + report.dependencies.lds_meetings > 0, "{name}");
                    } else {
                        assert_eq!(report.dependencies, wave_cfg::Dependencies::default(), "{name}");
                    }
                    check_sdk_dispatch(host, &report.shader, groups, &expected, &format!("{name} {plan:?}"));
                    if plan == Execution::PairedWave32 {
                        for mode in [Mode::PairedBaseline, Mode::Native].into_iter().filter(|&mode| mode != Mode::Native || wave64) {
                            let report = wave_cfg::emit(&container, native, &program, mode)
                                .unwrap_or_else(|error| panic!("{name} {mode:?}: {error}"));
                            check_sdk_dispatch(host, &report.shader, groups, &expected, &format!("{name} {mode:?}"));
                        }
                    }
                }
            }
        }
    }
}

fn read_compute_archive(hash: &str) -> Vec<u8> {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("directory with archived containers");
    let path = std::path::Path::new(&path).join(format!("{hash}.bin"));
    let bytes = std::fs::read(path).expect("archived compute shader");
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], hash);
    bytes
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_folded_singleton_keeps_atomic_counter_and_payload() {
    use super::host::Stride;
    use super::wave_cfg::{self, Execution};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

    let bytes = read_compute_archive("665b261b36552c65");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let guest = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(guest).expect("guest IR");
    let (plan, folded) = wave_cfg::emit_adaptive(&container, guest, &program, &[32])
        .expect("folded singleton");
    assert_eq!(plan, Execution::FoldedWave32);
    let required_wave = |shader: &HostShader| {
        let container = crate::Container::parse(&shader.dxil).expect("host container");
        let psv = container.part(crate::FourCC::PSV0).expect("host PSV0").data;
        [20, 24].map(|at| u32::from_le_bytes(psv[at..at + 4].try_into().expect("PSV0 wave size")))
    };
    assert_eq!(required_wave(&folded), [32; 2]);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    }.expect("wave support");
    let mut cases = vec![("Folded Wave32", folded)];
    if options.WaveOps.as_bool() && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&64) {
        let was = lower::TEST_HOST_WAVE.replace(Some(64));
        let native = super::translate(&bytes);
        lower::TEST_HOST_WAVE.set(was);
        let native = native.expect("native singleton");
        assert_eq!(required_wave(&native), [64; 2]);
        cases.push(("Native Wave64", native));
    }

    // The sample and parameters make the reciprocal denominator 1. The
    // guest appends the three transformed components and the scaled scene
    // value. Its atomic return selects the record and must precede the store.
    let mut scene = [0; 512];
    scene[0x608 / 4] = 2.0f32.to_bits();
    let mut input = [0; 72];
    input[2..4].copy_from_slice(&[0.75f32.to_bits(), 0.25f32.to_bits()]);
    let texel = [[0.25; 4]];
    let mut params = [0; 52];
    params[0xa0 / 4..0xa0 / 4 + 3].copy_from_slice(&[4.0f32, 8.0, 12.0].map(f32::to_bits));
    params[0xc0 / 4..0xc0 / 4 + 3].copy_from_slice(&[1.0f32, 2.0, 3.0].map(f32::to_bits));
    let initial = [7.0f32.to_bits(); 12];
    let views: Vec<_> = (0..=20).map(|slot| match slot {
        15 => View::Buffer { data: &scene, stride: Stride::Raw },
        16 => View::Buffer { data: &input, stride: Stride::Raw },
        17 => View::Texture(1, 1, &texel),
        18 => View::TypedUav { data: &initial, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 },
        19 => View::RawUav(1),
        20 => View::Cbv(&params),
        _ => View::Cbv(&[0; 4]),
    }).collect();
    let mut folded_output = None;
    for (label, shader) in cases {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Table && u.slot == 1 { constants[u.index as usize] = 16 * 32; }
        }
        let (root, pipeline) = host.compute_pipeline(&shader).expect("archived singleton pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(constants))], views: &views, samplers: &[], groups: [1, 1, 1],
        }).expect("archived singleton dispatch");
        assert_eq!(rows[1], [1], "{label}: atomic counter");
        assert_eq!(&rows[0][..3], &[-4.0f32, -8.0, -12.0].map(f32::to_bits), "{label}: payload");
        assert!((f32::from_bits(rows[0][3]) - std::f32::consts::FRAC_1_PI).abs() < 1e-6,
            "{label}: scene value");
        assert_eq!(&rows[0][4..], &initial[4..], "{label}: inactive records");
        if let Some(folded) = &folded_output {
            assert_eq!(rows, *folded, "both UAVs must agree bit for bit");
        } else {
            folded_output = Some(rows);
        }
        eprintln!("665b261b36552c65 {label}: atomic counter and all payload components verified");
    }
}

fn independent_compute_archive(hash: &str) -> HostShader {
    use super::wave_cfg::{self, Execution};

    let bytes = read_compute_archive(hash);
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("adaptive archive lowering");
    assert_eq!(plan, Execution::Independent);
    shader
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a physical Wave32 adapter"]
fn folded_prologue_compute_pipelines_on_hardware() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut validator = super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
        .expect("Windows DXIL validator");
    for hash in ["2da4beb386509b77", "b8f3f7979d6bbc50"] {
        let bytes = read_compute_archive(hash);
        let container = crate::Container::parse(&bytes).expect("container");
        let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
            .expect("guest programs");
        let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
        let mut shader = super::wave_cfg::emit_folded_wave32(&container, native)
            .unwrap_or_else(|error| panic!("{hash}: {error}"));
        validator.validate(&mut shader.dxil).unwrap_or_else(|error| panic!("{hash}: {error}"));
        let _pipeline = host.compute_pipeline(&shader).unwrap_or_else(|error| panic!("{hash}: {error}"));
        eprintln!("{hash}: folded Wave32 compute PSO created");
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_multiwave_folded_tiles_dispatch() {
    use super::host::Stride;
    use super::wave_cfg::{self, Execution};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

    let bytes = read_compute_archive("0e0a8a266fe79a4a");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("folded tiles");
    assert_eq!(plan, Execution::FoldedWave32);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("folded tiles pipeline");

    // The guest doubles the packed tile origins and samples the atlas at
    // texel centres. Swap the two X origins to exercise the descriptor read.
    let texels: Vec<[f32; 4]> = (0..16).flat_map(|y| (0..32).map(move |x| {
        [x as f32 * 0.5, y as f32 * 0.25, (x ^ y) as f32, 0.0]
    })).collect();
    let expected: Vec<_> = texels.iter().flat_map(|pixel| [pixel[0], pixel[1], pixel[2], 1.0].map(f32::to_bits)).collect();
    let scale = [0, 0, 0, 0, 0, 0, (1.0f32 / 32.0).to_bits(), (1.0f32 / 16.0).to_bits()];
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &[View::Texture(32, 16, &texels), View::Cbv(&[0; 4]),
            View::Buffer { data: &[8, 0], stride: Stride::Format(DXGI_FORMAT_R32_UINT, 4) },
            View::TextureUav(32, 16), View::Cbv(&[0; 32]), View::Cbv(&scale)],
        samplers: &[], groups: [2, 1, 1],
    }).expect("folded tiles dispatch");
    for (index, (&got, &want)) in rows[0].iter().zip(&expected).enumerate() {
        assert_eq!(got, want, "atlas dword {index}");
    }
    assert_eq!(rows[0].len(), expected.len());
    eprintln!("0e0a8a266fe79a4a: verified {} RGBA texels", texels.len());
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_folded_lds_reduction_dispatches() {
    use super::host::Stride;
    use super::wave_cfg::{self, Execution, Mode};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let bytes = read_compute_archive("578751e8c1661b17");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, folded) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("adaptively folded LDS reduction");
    assert_eq!(plan, Execution::FoldedWave32);
    let barriers = super::bitcode::census::barrier_modes(&folded.dxil).expect("DXIL barriers");
    assert!(!barriers.is_empty() && barriers.iter().all(|&mode| mode == 9));

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let groups = 64;
    let mut cbv = [0; 32];
    cbv[0x44 / 4] = 16;
    let initial = vec![0xdead_beef; (groups + 1) * 4];
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for group in 0..groups {
        let winner = [0, 127, 128, 255][group % 4];
        for sample in 0..256 {
            let depth = match sample {
                s if s == winner => 0.125,
                7 => -1.0,
                _ => 1.0 + sample as f32 * 0.25,
            };
            let row = [group as f32 + 0.25, sample as f32 + 0.5, (sample ^ group) as f32, depth]
                .map(f32::to_bits);
            input.extend(row);
            if sample == winner {
                expected.extend(row);
            }
        }
    }
    expected.extend_from_slice(&initial[groups * 4..]);
    let views = [View::Buffer { data: &input, stride: Stride::Structured(16) },
        View::StructuredUav { data: &initial, stride: 16 }, View::Cbv(&cbv)];
    let reference = wave_cfg::emit(&container, native, &program, Mode::Native).expect("Native Wave64 reference");
    let run = |label, shader: &HostShader, root, pipeline| {
        let rows = host.dispatch(root, pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &views, samplers: &[], groups: [groups as u32, 1, 1],
        }).expect("LDS reduction dispatch");
        assert_eq!(rows, [expected.clone()], "{label}");
        eprintln!("578751e8c1661b17 {label}: {groups} reductions and the untouched sentinel matched");
    };
    let (root, pipeline) = host.compute_pipeline(&folded).expect("folded LDS reduction pipeline");
    run("Folded Wave32", &folded, &root, &pipeline);

    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let production = super::translate(&bytes);
    lower::TEST_HOST_WAVE.set(was);
    let production = production.expect("production LDS reduction");
    assert_eq!(super::bitcode::census::barrier_modes(&production.dxil).expect("production DXIL barriers"), barriers);
    let (root, pipeline) = host.compute_pipeline(&production).expect("production LDS reduction pipeline");
    run("production Wave32", &production, &root, &pipeline);

    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query writes the matching D3D12 options structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }.expect("adapter wave capabilities");
    if options.WaveLaneCountMin <= 64 && options.WaveLaneCountMax >= 64 {
        let (root, pipeline) = host.compute_pipeline(&reference.shader).expect("Native Wave64 reduction pipeline");
        run("Native Wave64", &reference.shader, &root, &pipeline);
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_folded_tile_maximum_dispatches() {
    use super::wave_cfg::{self, Execution};

    let bytes = read_compute_archive("5c6224a6bc3a4066");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("adaptive tile maximum");
    assert_eq!(plan, Execution::FoldedWave32);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("tile maximum pipeline");

    // Four tiles, with the highest sample in a different Morton quadrant
    // in each tile. The guest elects one LDS writer for each Wave64.
    let mut texels = vec![[-2.0f32; 4]; 32 * 32];
    let mut expected = Vec::new();
    for (tile, (x, y)) in [(0, 0), (12, 0), (0, 12), (12, 12)].into_iter().enumerate() {
        let index = 32 * (tile / 2 * 16 + y) + tile % 2 * 16 + x;
        let peak = 0.5 + tile as f32 * 0.25;
        texels[index][0] = peak;
        expected.extend([peak.to_bits(); 4]);
    }
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &[View::Texture(32, 32, &texels), View::TextureUav(2, 2)],
        samplers: &[], groups: [2, 2, 1],
    }).expect("tile maximum dispatch");
    assert_eq!(rows, [expected]);
    eprintln!("5c6224a6bc3a4066: four archived tile maxima matched the CPU reference");
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_transmission_prefilter_dispatches() {
    use super::wave_cfg::{self, Execution};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let bytes = read_compute_archive("2da4beb386509b77");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("adaptive transmission prefilter");
    assert_eq!(plan, Execution::FoldedWave32);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("transmission prefilter pipeline");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let production = super::translate(&bytes);
    lower::TEST_HOST_WAVE.set(was);
    let production = production.expect("production Wave32 transmission prefilter");
    let (production_root, production_pipeline) = host.compute_pipeline(&production).expect("production Wave32 pipeline");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: this feature query writes the matching D3D12 options structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    }.expect("adapter wave capabilities");
    let reference = (options.WaveLaneCountMin <= 64 && options.WaveLaneCountMax >= 64).then(|| {
        let was = lower::TEST_HOST_WAVE.replace(Some(64));
        let native = super::translate(&bytes);
        lower::TEST_HOST_WAVE.set(was);
        let native = native.expect("Native Wave64 transmission prefilter");
        let (root, pipeline) = host.compute_pipeline(&native).expect("Native Wave64 pipeline");
        (native, root, pipeline)
    });

    // The gather UAV copies the RGB gathers from the source colour
    // texture in 2-by-2 quads. Distinct channels make a permutation visible.
    let pixel = [0.125f32, 0.25, 0.5, 1.0];
    let colour = vec![pixel; 32 * 32];
    let depth = vec![[0.0; 4]; 32 * 32];
    let optional = [[0.0; 4]];
    let scene = [1.0f32.to_bits(); 64];
    for [width, height] in [[16, 16], [8, 8]] {
        let mut pass = [0; 16];
        pass[..2].copy_from_slice(&[width, height]);
        pass[6..8].fill((1.0f32 / 32.0).to_bits());
        let views: Vec<_> = (0..160).map(|slot| match slot {
            0 | 2 => View::Texture(32, 32, &depth),
            1 => View::Texture(32, 32, &colour),
            3..=8 => View::TextureUav(32, 32),
            9 => View::Cbv(&pass),
            38 => View::Cbv(&scene),
            159 => View::Texture(1, 1, &optional),
            _ => View::Cbv(&[0; 4]),
        }).collect();
        let dispatch = |shader: &HostShader, root, pipeline| {
            host.dispatch(root, pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
                views: &views, samplers: &[], groups: [1, 1, 1],
            }).expect("transmission prefilter dispatch")
        };
        let rows = dispatch(&shader, &root, &pipeline);
        let production = dispatch(&production, &production_root, &production_pipeline);
        let native = reference.as_ref().map(|(shader, root, pipeline)| dispatch(shader, root, pipeline));
        assert_eq!(rows.len(), 6);
        for y in 0..height * 2 {
            for x in 0..width * 2 {
                let i = (32 * y + x) as usize * 4;
                assert_eq!(rows[2][i..i + 4], pixel.map(f32::to_bits), "texel {x},{y} ({width}x{height})");
                assert_eq!(production[2][i..i + 4], rows[2][i..i + 4], "production texel {x},{y}");
                if let Some(native) = &native {
                    assert_eq!(native[2][i..i + 4], rows[2][i..i + 4], "Native Wave64 texel {x},{y}");
                }
            }
        }
        // The clipped case retires three waves before the barrier. Its last
        // mip reads LDS from tiles outside the authored extent. Check that
        // mip in the full group, with all four contributing tiles live.
        if width == 16 {
            assert_eq!(rows[4][..4], pixel.map(f32::to_bits), "post-barrier mip");
            assert_eq!(production[4][..4], rows[4][..4], "production post-barrier mip");
            if let Some(native) = &native {
                assert_eq!(rows[4][..4], native[4][..4], "Native Wave64 post-barrier mip");
                assert_eq!(rows[2], native[2], "Native Wave64 gathered colour");
            }
        }
        eprintln!("2da4beb386509b77: verified the {width}x{height} prefilter dispatch");
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn folded_archive_with_non_power_of_two_sides_dispatches() {
    let bytes = read_compute_archive("d5f011b145497918");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let folded = super::wave_cfg::emit_folded_wave32(&container, native);
    let default = super::translate(&bytes);
    lower::TEST_HOST_WAVE.set(was);
    let cases = [("folded", folded.expect("folded archive")), ("default", default.expect("production archive"))];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    // Both samples read a constant texture. The CBVs give the samples a
    // horizontal separation of 1/8 and a height difference of 1/40.
    // The guest reduces the slope and writes its angle to the red channel.
    let mut scene = [0; 512];
    scene[436] = 1.0f32.to_bits();
    scene[437] = 1.0f32.to_bits();
    let mut pass = [0; 16];
    pass[6] = (1.0f32 / 16.0).to_bits();
    pass[7] = (1.0f32 / 8.0).to_bits();
    pass[8] = 0.125f32.to_bits();
    pass[11] = 2;
    let texels = [[0.5f32; 4]; 16 * 8];
    let views = [View::Cbv(&scene), View::Texture(16, 8, &texels), View::TextureUav(2, 1), View::Cbv(&pass)];
    for (label, shader) in cases {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Table && u.slot == 1 { constants[u.index as usize] = 32; }
        }
        let (root, pipeline) = host.compute_pipeline(&shader).expect("archived 6x6 pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(constants))], views: &views, samplers: &[], groups: [2, 1, 1],
        }).expect("archived 6x6 dispatch");
        assert_eq!(rows[0].len(), 8);
        for rgba in rows[0].chunks_exact(4) {
            assert!((f32::from_bits(rgba[0]) - 0.2f32.atan()).abs() < 0.00005, "{label}: {rgba:x?}");
            assert_eq!(rgba[1..], [0; 3], "{label}");
        }
        eprintln!("d5f011b145497918 {label}: both texels matched the expected slope angle");
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_uniform_first_lane_dispatches_on_hardware() {
    use super::wave_cfg::{self, Execution, Mode};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

    let bytes = read_compute_archive("381f7b487b933f26");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    let program = crate::spill::build(native).expect("guest IR");
    let (plan, shader) = wave_cfg::emit_adaptive(&container, native, &program, &[32])
        .expect("adaptive first-lane shader");
    assert_eq!(plan, Execution::Independent);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    }.expect("wave support");
    let mut cases = vec![("independent", shader)];
    for (width, mode, label) in [(32, Mode::PairedSelective, "paired"), (64, Mode::Native, "native")] {
        if options.WaveOps.as_bool() && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&width) {
            let report = wave_cfg::emit(&container, native, &program, mode).expect("fixed-width reference");
            cases.push((label, report.shader));
        }
    }

    // The guest reads float strides at CBV byte offset 16 and clears five
    // regions spaced by six times the converted first component in X.
    let cbv = [0, 0, 0, 0, 2.75f32.to_bits(), 7.75f32.to_bits(), 6.75f32.to_bits(), 0];
    let initial = vec![1.0f32.to_bits(); 57 * 7 * 6 * 4];
    let views: Vec<_> = (0..=73).map(|slot| match slot {
        71 => View::TypedUav { data: &initial, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 },
        73 => View::Cbv(&cbv),
        _ => View::Cbv(&[0; 4]),
    }).collect();
    let mut expected = initial.clone();
    for region in 0..5 {
        for x in 0..8 {
            for y in 0..4 {
                for z in 0..4 {
                    let element = ((x + region * 12) * 7 + y) * 6 + z;
                    expected[element * 4..element * 4 + 4].fill(0);
                }
            }
        }
    }
    for (label, shader) in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("first-lane archive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &views,
            samplers: &[], groups: [2, 1, 1],
        }).expect("first-lane archive dispatch");
        let words = &rows[0];
        assert_eq!(words.len(), expected.len(), "{label}");
        for (index, (&got, &want)) in words.iter().zip(&expected).enumerate() {
            assert_eq!(got, want, "{label} dword {index}");
        }
        eprintln!("381f7b487b933f26 {label}: verified {} words, 640 cleared elements", words.len());
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_render_target_copy_dispatches() {
    let shader = independent_compute_archive("b6f96675c747d36a");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("render-target copy pipeline");
    let groups = [2, 3, 1];
    let [width, height, _] = groups.map(|g| g * 16);
    let texels: Vec<[f32; 4]> = (0..height).flat_map(|y| (0..width).map(move |x| {
        [x as f32 + 0.25, y as f32 + 0.5, (x ^ y) as f32 + 0.75, 1.0]
    })).collect();
    let expected: Vec<_> = texels.iter().flatten().map(|x| x.to_bits()).collect();
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &[View::Texture(width, height, &texels), View::TextureUav(width, height)],
        samplers: &[], groups,
    }).expect("archived render-target copy dispatch");
    assert_eq!(rows, [expected]);
    eprintln!("b6f96675c747d36a: verified {width} x {height} RGBA texels");
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_single_thread_compute_dispatches() {
    use super::host::Stride;

    let shader = independent_compute_archive("1b6fe0fd2e81c2dc");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("archived single-thread pipeline");

    let mut typed = [0; 10 * 4];
    let first = 0.25f32.to_bits();
    typed[9 * 4] = first;
    let mut raw = [0; 355];
    let factor = 0x3f80_0010u32;
    raw[0x588 / 4] = factor;
    let mut views = vec![View::Buffer { data: &typed, stride: Stride::Typed }, View::RawUav(64)];
    // Both guest table bases are zero. The raw input's table offset is
    // 0x280 bytes, or descriptor 20 in the host heap.
    views.extend((2..20).map(|_| View::Buffer { data: &[0], stride: Stride::Raw }));
    views.push(View::Buffer { data: &raw, stride: Stride::Raw });
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &views, samplers: &[], groups: [1, 1, 1],
    }).expect("archived single-thread dispatch");
    let mut expected = [0; 64];
    expected[16..19].copy_from_slice(&[(factor.wrapping_mul(factor) >> 5).wrapping_mul(first), 1, 1]);
    expected[48..51].copy_from_slice(&[first, 1, 1]);
    assert_eq!(rows[0], expected);
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_indirect_argument_shaders_dispatch() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    fn typed(data: &[u32]) -> View<'_> {
        View::TypedUav { data, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 }
    }
    for (hash, counts) in [
        ("2da18cc9fbbe9a91", &[0, 1, 255, 256, 257, 0x3e80_0000][..]), // lens flare cell grid
        ("d6082bcca1f67063", &[0, 1, 1024, 1025, 2048, 2049][..]), // water foam decals
    ] {
        let shader = independent_compute_archive(hash);
        let (root, pipeline) = host.compute_pipeline(&shader).expect("indirect arguments pipeline");
        for &count in counts {
            let sentinel = 0x3f80_0000;
            let input = [sentinel; 4];
            let mut cells = [sentinel; 8];
            cells[4] = count;
            let foam = [count, sentinel, sentinel, sentinel];
            let lens = hash == "2da18cc9fbbe9a91";
            let views = if lens { [typed(&input), typed(&cells)] } else { [typed(&foam), View::RawUav(4)] };
            let rows = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
                views: &views, samplers: &[], groups: [1, 1, 1],
            }).expect("indirect arguments dispatch");
            if lens {
                assert_eq!(rows[0], [count.div_ceil(256); 4], "{hash} {count}");
                assert_eq!(rows[1], cells);
            } else {
                let stored_count = if count > 2048 { 1024 } else { count };
                assert_eq!(rows[0], [stored_count; 4], "{hash} {count}");
                assert_eq!(rows[1], [3 * count.min(1024), u32::from(count != 0), 0, 0]);
            }
        }
        eprintln!("{hash}: checked {} indirect argument dispatches and both UAVs", counts.len());
    }
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_histogram_clear_preserves_the_next_element() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

    let shader = independent_compute_archive("4703408f4696cfb4");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("histogram clear pipeline");
    let initial = vec![1.0f32.to_bits(); 4 * (256 + 1)];
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
        views: &[View::TypedUav { data: &initial, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 }],
        samplers: &[], groups: [1, 1, 1],
    }).expect("archived histogram clear dispatch");
    assert_eq!(rows[0][..1024], [0; 1024]);
    assert_eq!(rows[0][1024..], initial[1024..]);
    eprintln!("4703408f4696cfb4: cleared 256 histogram elements and preserved the sentinel");
}

#[test]
#[ignore = "archived compute containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE and a D3D12 adapter"]
fn recovered_bounded_lds_histogram_matches_reference() {
    use super::wave_cfg::{self, Execution};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    let bytes = read_compute_archive("0690a5fe5ad995c5");
    let container = crate::Container::parse(&bytes).expect("container");
    let programs = crate::native_programs(container.part(crate::FourCC::DXIL).expect("DXIL").data)
        .expect("guest programs");
    let native = programs.iter().find(|p| p.stage == HwStage::Cs).expect("guest compute program");
    assert!(native.wave64);
    let program = crate::spill::build(native).expect("guest IR");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }.expect("adapter wave capabilities");
    let supports = |width| options.WaveOps.as_bool()
        && (options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&width);
    assert!(supports(32), "the adaptive archive test requires physical Wave32");

    let prior = lower::TEST_WAVE_SIZE_METADATA.replace(Some(32));
    let recovered = wave_cfg::emit_adaptive(&container, native, &program, &[32]);
    lower::TEST_WAVE_SIZE_METADATA.set(prior);
    let (plan, recovered) = recovered.expect("adaptive bounded LDS lowering");
    assert_eq!(plan, Execution::Independent);
    let mut shaders = vec![(32, recovered)];
    if supports(64) {
        let prior_width = lower::TEST_HOST_WAVE.replace(Some(64));
        let prior_metadata = lower::TEST_WAVE_SIZE_METADATA.replace(Some(64));
        let reference = super::translate(&bytes);
        lower::TEST_WAVE_SIZE_METADATA.set(prior_metadata);
        lower::TEST_HOST_WAVE.set(prior_width);
        shaders.push((64, reference.expect("Native Wave64 reference")));
    }

    let pipelines = shaders.iter().map(|(width, shader)| {
        let container = crate::Container::parse(&shader.dxil).expect("host container");
        let psv = container.part(crate::FourCC::PSV0).expect("host PSV0").data;
        assert_eq!([20, 24].map(|at| u32::from_le_bytes(psv[at..at + 4].try_into().unwrap())), [*width; 2]);
        host.compute_pipeline(shader).expect("bounded LDS histogram pipeline")
    }).collect::<Vec<_>>();
    for (groups_x, groups_y) in [(1, 1), (4, 3)] {
        let width = 16 * groups_x;
        let height = 16 * groups_y;
        for case in 0..4 {
            let accepts = |x, y| match case {
                0 => false,
                2 => (x + 3 * y) % 7 < 3,
                _ => true,
            };
            let pixels = (0..height).flat_map(|y| (0..width).map(move |x| {
                [0.0, if accepts(x, y) { 0.5 } else { 0.0 }, 0.0, 0.0]
            })).collect::<Vec<_>>();
            let mut cbv = [0; 64];
            cbv[0] = if case == 3 { (-2.0f32).to_bits() } else { 0 };
            cbv[4] = 1.0f32.to_bits(); // upper depth bound
            cbv[5] = 1.0f32.to_bits(); // depth scale
            // Guest table offsets 0x00, 0x40 and 0x60 map to host heap slots 0, 2 and 3.
            let views = [View::Texture(width, height, &pixels), View::Cbv(&[0; 64]),
                View::TextureUav(512, 16 * (groups_y - 1) + groups_x), View::Cbv(&cbv)];
            let expected = (0..groups_y).flat_map(|group_y| (0..groups_x).map(move |group_x| {
                let mut bins = [0u32; 512];
                for y in 16 * group_y..16 * (group_y + 1) {
                    for x in 16 * group_x..16 * (group_x + 1) {
                        let dx = x + if case == 3 { 512 } else { 0 };
                        let radius = ((dx * dx + y * y) as f32).sqrt();
                        let bin = ((radius * f32::from_bits(0x3f7f_ff00)) as usize).min(511);
                        bins[bin] += u32::from(accepts(x, y));
                    }
                }
                bins
            })).collect::<Vec<_>>();
            if case == 3 {
                assert!(expected.iter().all(|bins| bins[511] == 256));
            }
            for ((wave, shader), (root, pipeline)) in shaders.iter().zip(&pipelines) {
                let rows = host.dispatch(root, pipeline, &Dispatch {
                    roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords() as usize]))],
                    views: &views, samplers: &[], groups: [groups_x, groups_y, 1],
                }).expect("archived histogram dispatch");
                assert_eq!(rows.len(), 1);
                for (i, bins) in expected.iter().enumerate() {
                    let row = 16 * (i / groups_x as usize) + i % groups_x as usize;
                    let output = &rows[0][row * 2048..(row + 1) * 2048];
                    for (bin, channels) in output.chunks_exact(4).enumerate() {
                        assert_eq!(channels, [bins[bin]; 4],
                            "Wave{wave}, {groups_x}×{groups_y}, case {case}, row {row}, bin {bin}");
                    }
                }
                eprintln!("0690a5fe5ad995c5 Wave{wave}, {groups_x}×{groups_y}, case {case}: {} bins matched",
                    expected.len() * 512);
            }
        }
    }
}

#[test]
fn adaptive_lds_qualifies_order_independent_integer_reductions() {
    use super::wave_cfg::{self, Execution};

    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let setup = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0281, // v_mov_b32 v3, 1
        0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
        0xBF8C_C07F, 0xBF8A_0000, // s_waitcnt lgkmcnt(0); s_barrier
    ];
    let add = [0xD800_0000, 0x0000_0302]; // ds_add_u32 v2, v3
    let returning = [0xD880_0000, 0x0400_0302]; // ds_add_rtn_u32 v4, v2, v3
    let mixed = [add[0], add[1], 0xD82C_0000, 0x0000_0302]; // add followed by ds_xor_b32
    let read = [
        0xBF8C_C07F, 0xBF8A_0000, // s_waitcnt lgkmcnt(0); s_barrier
        0xD8D8_0000, 0x0400_0002, // ds_read_b32 v4, v2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000, 0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
    ];
    let mut cases = Vec::new();
    for (reduce, commutes) in [(&add[..], true), (&returning[..], false), (&mixed[..], false)] {
        let body = [setup.as_slice(), reduce, &read].concat();
        let mut native = native_of(&body, true, 128);
        let StageIo::Cs(ref mut cs) = native.io else { unreachable!() };
        cs.rsrc2 |= 1 << 15;
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let result = wave_cfg::emit_adaptive(&container, &native, &program, &[32]);
        if commutes && super::group_sync() != 0 {
            let (execution, shader) = result.expect("order-independent LDS reduction");
            assert_eq!(execution, Execution::Independent);
            cases.push(shader);
        } else {
            assert!(matches!(result, Err(ShaderError::Unsupported { .. })));
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    for shader in cases {
        let (root, pipeline) = host.compute_pipeline(&shader).expect("adaptive pipeline");
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &[View::RawUav(128)], samplers: &[], groups: [1, 1, 1],
        }).expect("adaptive reduction dispatch");
        assert_eq!(rows[0], vec![128; 128]);
    }
}

#[test]
fn paired_scalar_table_load_drives_one_logical_branch() {
    use super::host::Stride;
    use super::wave_cfg::{self, Mode};

    let mut native = divergent_exit_fixture(64);
    native.code.truncate(native.code.len() - 4); // append after the remaining-mask loop
    native.code.extend([
        0xF408_0302u32, 0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 32 (raw SRV)
        0xF420_0186, 0x0200_0000, // s_buffer_load_dword s6, s[12:15], s1
        0xBF06_8006, // s_cmp_eq_u32 s6, 0
        0xBF84_0002, // s_cbranch_scc0 nonzero
        0x7E04_0287, // v_mov_b32 v2, 7
        0xBF82_0001, // s_branch store
        0x7E04_0206, // nonzero: v_mov_b32 v2, s6
        0x3402_0082, // store: v_lshlrev_b32 v1, 2, v0
        0xE070_1200, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:512
        S_ENDPGM,
    ].into_iter().flat_map(u32::to_le_bytes));
    native.used.push(UsedResource {
        kind: ResourceType::Srv,
        table_offset_dwords: 8,
        ..native.used[0]
    });
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let modes = [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective];
    let variants = modes.map(|mode| {
        wave_cfg::emit(&container, &native, &program, mode).unwrap_or_else(|e| panic!("{mode:?}: {e}"))
    });
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let mut options = windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    use windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_D3D12_OPTIONS1;
    // SAFETY: the feature query can write the OPTIONS1 structure.
    let waves = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    };
    if waves.is_err() || !options.WaveOps.as_bool()
        || options.WaveLaneCountMin > 32 || options.WaveLaneCountMax < 64
    {
        return;
    }
    for (mode, variant) in modes.into_iter().zip(variants) {
        let shader = &variant.shader;
        let (root, pipeline) = host.compute_pipeline(shader).unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        for (offset, expected) in [(0, 7), (4, 41)] {
            let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if u.root == RootType::Constants && u.dword == 1 { constants[u.index as usize] = offset; }
            }
            let out = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(192), View::Buffer { data: &[0, 41], stride: Stride::Raw }],
                samplers: &[], groups: [1, 1, 1],
            }).expect("scalar table dispatch");
            let rows: Vec<_> = (0..64).map(|lane| 1 + (lane >> 5)).chain([2; 64]).chain([expected; 64]).collect();
            assert_eq!(out[0], rows, "{mode:?} offset {offset}");
        }
    }
}

#[test]
fn paired_callback_waterfall_leaves_inactive_descriptors_untouched() {
    paired_callback_waterfall(false);
}

#[test]
fn paired_callback_waterfall_preserves_the_last_cohorts_scalar() {
    paired_callback_waterfall(true);
}

fn paired_callback_waterfall(live_scalar: bool) {
    use super::host::Stride;
    use super::wave_cfg::{self, Mode};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};

    // The table starts with the output UAV. The SRVs are at byte offsets
    // 32 and 64, computed only by the callback lanes. An inactive lane's
    // zero offset must never be used to create an SRV handle. The
    // two-iteration case uses only the low half in its second callback.
    // Inactive lanes keep the sentinel through the load and contribute it
    // once the outer EXEC is restored.
    let mut native = native(&[
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0 (lane's output)
        0x7E08_0280, // v_mov_b32 v4, 0 (accumulated result)
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE87_0380, // s_mov_b32 s7, 0 (high dword of the SRV table address)
        0x7E02_0280, // outer: v_mov_b32 v1, 0 (inactive descriptor offset)
        0x7E06_0287, // v_mov_b32 v3, 7 (old destination)
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0011, // s_cbranch_execz outer_restore
        0xBE9A_107E, // s_bcnt1_i32_b64 s26, exec
        0x3602_0081, // v_and_b32 v1, 1, v0
        0x3402_0285, // v_lshlrev_b32 v1, 5, v1
        0x4A02_02A0, // v_add_nc_u32 v1, 32, v1
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xBE90_047E, // s_mov_b64 s[16:17], exec
        0x7E38_0501, // retry: v_readfirstlane_b32 s28, v1
        0x7DA4_021C, // v_cmpx_eq_u32 s28, v1
        0xF408_0503, 0x3800_0000, // s_load_dwordx4 s[20:23], s[6:7], s28
        0xE030_0000, 0x8005_0300, // buffer_load_dword v3, off, s[20:23], 0
        0xBE90_3A10, // s_andn2_wrexec_b64 s[16:17], s[16:17]
        0xBF89_FFF8, // s_cbranch_execnz retry
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x4A06_061A, // v_add_nc_u32 v3, s26, v3 (callback only)
        if live_scalar { 0x4A06_061C } else { 0xBF80_0000 }, // add the last cohort offset, or s_nop
        0xBEFE_040C, // outer_restore: s_mov_b64 exec, s[12:13]
        0x4A08_0704, // v_add_nc_u32 v4, v4, v3
        0x8080_A000, // s_sub_u32 s0, s0, 32
        0x8098_8118, // s_sub_u32 s24, s24, 1
        0xBF07_8018, // s_cmp_lg_u32 s24, 0
        if live_scalar { 0xBF80_0000 } else { 0xBF85_FFE4 }, // s_nop or s_cbranch_scc1 outer
        0xE070_1000, 0x8002_0402, // buffer_store_dword v4, v2, s[8:11], 0 offen
    ]);
    native.layout.push(RootParam { user_data: 6, slot: 2, ..native.layout[1] });
    let StageIo::Cs(cs) = &mut native.io else { unreachable!() };
    cs.rsrc2 = 7 << 1;
    native.used.push(UsedResource {
        kind: ResourceType::Srv,
        user_data: 6,
        slot: 2,
        ..native.used[0]
    });
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let st = structure::structure(&program).expect("guest EXEC");
    let res = resource::track(&program, &native.layout, native.stage, Some(&st)).expect("fixture descriptors");
    assert_eq!(res.waterfall.loads.len(), 1, "fixture exercises descriptor projection");
    let variants = [(Mode::Native, 64), (Mode::PairedBaseline, 32), (Mode::PairedSelective, 32)]
        .map(|(mode, width)| {
            let report = wave_cfg::emit(&container, &native, &program, mode)
                .unwrap_or_else(|error| panic!("{mode:?}: {error}"));
            assert_eq!(report.width, width);
            (mode, report)
        });
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query can write the OPTIONS1 structure.
    let wave_range = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32,
        )
    };
    if wave_range.is_err() || !options.WaveOps.as_bool() {
        return;
    }
    let expected: Vec<_> = (0..64).map(|lane| {
        let word = [11, 23][lane & 1];
        // The lowest active lane first selects offset 32. Offset 64 is
        // therefore the scalar visible after the retry in both callbacks.
        let callback = |cutoff| {
            if lane < cutoff { word + cutoff as u32 + 64 * u32::from(live_scalar) } else { 7 }
        };
        callback(49) + if live_scalar { 0 } else { callback(17) }
    }).collect();
    for (mode, variant) in variants {
        if !(options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&variant.width) {
            continue;
        }
        let shader = &variant.shader;
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Constants && u.dword == 0 { constants[u.index as usize] = 49; }
        }
        let (root, pipeline) = host.compute_pipeline(shader).unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        let out = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(constants))],
            views: &[View::RawUav(64), View::Buffer { data: &[11], stride: Stride::Raw },
                     View::Buffer { data: &[23], stride: Stride::Raw }],
            samplers: &[], groups: [1, 1, 1],
        }).unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        assert_eq!(out[0], expected, "{mode:?}");
        eprintln!("{mode:?}: descriptor waterfall matched all 64 lanes (live scalar: {live_scalar})");
    }
}

#[test]
fn paired_cfg_nested_remaining_masks() {
    use super::wave_cfg::{self, Mode};

    // Outer limits are one and two per half. Each inner invocation has a
    // limit of outer_iteration + lane_parity, so the two epochs take two
    // and three rounds. The atomic observes exactly which lanes participated.
    let native = native_of(&[
        0x2C0E_0085, // v_lshrrev_b32 v7, 5, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7 (outer limit)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0 (lane's output byte)
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E0A_0280, // v_mov_b32 v5, 0 (outer counter)
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // outer: s_add_u32 s0, s0, 1
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x3618_0081, // v_and_b32 v12, 1, v0
        0x4A18_1905, // v_add_nc_u32 v12, v5, v12 (inner limit)
        0x7E0C_0280, // v_mov_b32 v6, 0 (inner counter)
        0xBE96_047E, // s_mov_b64 s[22:23], exec (inner parent)
        0xBE98_047E, // s_mov_b64 s[24:25], exec (inner remaining)
        0x8001_8101, // inner: s_add_u32 s1, s1, 1
        0x4A0C_0C81, // v_add_nc_u32 v6, 1, v6
        0xE0C8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11]
        0x7D84_0D0C, // v_cmp_eq_u32 vcc, v12, v6
        0xBE9A_246A, // s_and_saveexec_b64 s[26:27], vcc
        0x8A98_7E18, // s_andn2_b64 s[24:25], s[24:25], exec
        0xBF84_0002, // s_cbranch_scc0 inner_done
        0x87FE_181A, // s_and_b64 exec, s[26:27], s[24:25]
        0xBF82_FFF6, // s_branch inner
        0xBEFE_0416, // inner_done: s_mov_b64 exec, s[22:23]
        0x7D84_0B07, // v_cmp_eq_u32 vcc, v7, v5
        0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
        0x8A94_7E14, // s_andn2_b64 s[20:21], s[20:21], exec
        0xBF84_0002, // s_cbranch_scc0 outer_done
        0x87FE_1410, // s_and_b64 exec, s[16:17], s[20:21]
        0xBF82_FFE8, // s_branch outer
        0xBEFE_040E, // outer_done: s_mov_b64 exec, s[14:15]
        0xE070_1100, 0x8002_0501, // store v5 at offset 256
        0x7E04_0200, // v_mov_b32 v2, s0
        0xE070_1200, 0x8002_0201, // store v2 at offset 512
        0x7E04_0201, // v_mov_b32 v2, s1
        0xE070_1300, 0x8002_0201, // store v2 at offset 768
    ], true, 64);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("nested guest IR");
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let output = std::env::var_os("XORCIST_WAVE_LOOP_OUTPUT").map(std::path::PathBuf::from);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = output.as_ref().map(|_| Host::new(false).expect("D3D12 device"));
    let expected: Vec<_> = (0..64).map(|lane| if lane < 32 { 1 + (lane & 1) } else { 3 + 2 * (lane & 1) })
        .chain((0..64).map(|lane| 1 + (lane >> 5)))
        .chain([2; 64]).chain([5; 64]).collect();
    for mode in [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective] {
        let report = wave_cfg::emit(&container, &native, &program, mode)
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        assert_eq!(report.width, if mode == Mode::Native { 64 } else { 32 });
        if let (Some(host), Some(output)) = (&host, &output) {
            std::fs::write(output.join(format!("nested-{mode:?}.dxil")), &report.shader.dxil).expect("save DXIL");
            let (root, pipeline) = host.compute_pipeline(&report.shader).expect("compute pipeline");
            let out = host.dispatch(&root, &pipeline, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; report.shader.user_data_dwords().max(1) as usize]))],
                views: &[View::RawUav(256)], samplers: &[], groups: [1, 1, 1],
            }).expect("nested loop execution");
            assert_eq!(out[0], expected, "{mode:?}: side effects, restored EXEC and scalar live-outs");
        }
    }
}

#[test]
fn experimental_cfg_refuses_a_reachable_cycle_without_an_exit() {
    use super::wave_cfg::{self, Mode};

    let native = native(&[0xBF82_FFFF]); // s_branch to itself
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    assert!(matches!(
        wave_cfg::emit(&container, &native, &program, Mode::PairedSelective),
        Err(ShaderError::Unsupported {
            what: "wave CFG cannot prove an exit from every reachable region", ..
        })
    ));
}

/// Compare both lowerings of the same divergent ballot/count on a device with fixed
/// Wave32 and Wave64 support. Every dispatch must agree with the console reference.
#[test]
#[ignore = "hardware benchmark requiring both Wave32 and Wave64"]
fn benchmark_native_wave64_against_paired_wave32() {
    benchmark_counted_waves(true);
}

#[test]
#[ignore = "hardware benchmark requiring Wave32"]
fn benchmark_paired_wave32_on_hardware() {
    benchmark_counted_waves(false);
}

fn benchmark_counted_waves(compare_native: bool) {
    use std::time::Duration;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory4,
    };

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("SM 6.6 hardware device");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the feature query points to the matching output struct; the LUID is the
    // device's own and DXGI supplies the adapter description.
    let desc = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut waves).cast(), size_of_val(&waves) as u32,
        ).expect("wave support");
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(host.device.GetAdapterLuid()).expect("DXGI adapter");
        adapter.GetDesc1().expect("adapter description")
    };
    assert_eq!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0, "software adapter");
    assert!(waves.WaveOps.as_bool() && waves.WaveLaneCountMin == 32);
    if compare_native {
        assert_eq!(waves.WaveLaneCountMax, 64);
    }
    let name = String::from_utf16_lossy(&desc.Description);
    eprintln!("Timing on {} (WaveLaneCount={}..={})", name.trim_end_matches('\0'),
        waves.WaveLaneCountMin, waves.WaveLaneCountMax);

    const THREADS: u32 = 128;
    const WARMUP: usize = 12;
    const SAMPLES: usize = 128;
    let native = native_of(&LANE_COUNT_WORDS, true, THREADS);
    let program = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let wide = branches_of(&program, "s_cbranch_execz");
    let (paired32, paired_width) = lower::with_pair_meetings(|| {
        lowered_counted(&native, &program, &wide, 32, false)
    }).expect("paired Wave32");
    assert_eq!(paired_width, Some(32));
    assert_eq!(paired32.root_uavs, [super::SLOT_PAIR_MISSES]);
    let mut variants = vec![("paired Wave32", paired32, true)];
    if compare_native {
        let (native64, native_width) = lowered_counted(&native, &program, &wide, 64, false).expect("native Wave64");
        assert_eq!(native_width, Some(64));
        assert!(native64.root_uavs.is_empty());
        variants.push(("native Wave64", native64, false));
    }
    let pipelines = variants.iter().map(|(_, shader, _)| host.compute_pipeline(shader).expect("compute pipeline"))
        .collect::<Vec<_>>();
    let cases = [(128, 20), (100, 40), (70, 3), (64, 32), (40, 10), (33, 16), (1, 1)]
        .map(|(branch, count)| ([branch, count], lane_count_reference(THREADS, branch, count)));
    let mut measurements: Vec<Vec<_>> = (0..variants.len()).map(|_| Vec::new()).collect();
    for sample in 0..(WARMUP + SAMPLES) {
        let (constants, expected) = &cases[sample % cases.len()];
        for index in 0..variants.len() {
            let variant = (index + sample) % variants.len();
            let (name, shader, paired) = &variants[variant];
            let mut words = vec![0; shader.user_data_dwords().max(1) as usize];
            for binding in &shader.user_data {
                if let (RootType::Constants, 0, dword) = (binding.root, binding.slot, binding.dword)
                    && let Some(&word) = constants.get(dword as usize)
                {
                    words[binding.index as usize] = word;
                }
            }
            let mut roots = vec![(0, Root::Constants(words))];
            if *paired {
                roots.push((1, Root::Uav(vec![0; 2 * super::PAIR_MISS_ENTRIES as usize])));
            }
            let (root, pso) = &pipelines[variant];
            let (output, timing) = host.dispatch_timed(root, pso, &Dispatch {
                roots, views: &[View::RawUav(THREADS)], samplers: &[], groups: [1, 1, 1],
            }).expect("timed dispatch");
            assert_eq!(output[0], *expected, "{name}, constants {constants:?}");
            if *paired {
                assert!(output[1].iter().all(|&word| word == 0), "pair meeting ran out");
            }
            if sample >= WARMUP {
                measurements[variant].push(timing);
            }
        }
    }

    for ((name, _, _), measurements) in variants.into_iter().zip(measurements) {
        let percentiles = |metric: fn(&super::host::DispatchTimings) -> Duration| {
            let mut us: Vec<_> = measurements.iter().map(|timing| metric(timing).as_secs_f64() * 1e6).collect();
            us.sort_by(f64::total_cmp);
            [50, 95, 99].map(|p| us[(us.len() * p).div_ceil(100) - 1])
        };
        eprintln!(
            "{name}: {SAMPLES} samples, p50/p95/p99 in us: CPU prepare {:.3?}, CPU submit {:.3?}, GPU dispatch {:.3?}",
            percentiles(|t| t.preparation), percentiles(|t| t.submission), percentiles(|t| t.gpu),
        );
    }
}

/// An OR inside a lane branch in the pair form (the branch taken wave-wide, the halves meeting
/// on their own), every thread of groups of two and three console waves compared with the
/// console wave's OR. The shader notes a run-out in a root UAV.
#[test]
fn halves_meeting_on_their_own_give_each_console_wave_its_or() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for threads in [128u32, 192] {
        let native = native_of(&pair_or_words(), true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        assert!(shader.root_uavs.contains(&super::SLOT_PAIR_MISSES));
        for below in [threads, 100, 70, 64, 40, 33, 10, 1] {
            let Some(out) = run_on_card(&shader, threads, &[below], true) else { return };
            let want: Vec<u32> = (0..threads)
                .map(|t| {
                    if t >= below {
                        return 0;
                    }
                    let wave = t & !63;
                    (wave..(wave + 64).min(below)).fold(0, |or, u| or | 1 << ((u >> 1) & 31))
                })
                .collect();
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, {below} in the branch");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads, {below}: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, every console wave's OR");
    }
}

/// A lane count inside a loop whose trip count differs by lane (`(t & 3) + 1`): at each turn the
/// lanes still in it count those of them with `(t >> 1) > turn` over the console wave and add
/// it. The halves meet inside the loop on their own (the loop's back edge taken wave-wide).
#[test]
fn halves_meet_inside_a_loop_whose_trip_count_differs_by_lane() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let words = [
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5: bit (t >> 1) & 31
        0x3616_0083, // v_and_b32 v11, 3, v0: the last turn
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0x7E14_0280, // v_mov_b32 v10, 0: the sum
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        // the loop: the lanes still in it with (t >> 1) > turn, counted over the console wave
        0x7D88_1306, // v_cmp_gt_u32 vcc, v6, v9
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x4A14_1407, // v_add_nc_u32 v10, s7, v10
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFF9, // s_cbranch_execnz to the compare
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xE070_1000,
        0x8002_0A08, // buffer_store_dword v10, v8, s[8:11], 0 offen
    ];
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        // (the loop's own branch, taken wave-wide: it is found by what the lowering names)
        lower::take_needs();
        let _ = lower::with_pair_meetings(|| lowered(&native, &p, &HashSet::new()));
        let needs = lower::take_needs();
        let st = structure::structure(&p).expect("structure");
        let wide: HashSet<usize> =
            lower::with_pair_meetings(|| lower::branches_around(&st, &needs)).unwrap_or_default().into_iter().collect();
        let shader = in_the_pair_form(&native, &p, &wide);
        let Some(out) = run_on_card(&shader, threads, &[], true) else { return };
        let want: Vec<u32> = (0..threads)
            .map(|t| {
                let w = t & !63;
                (0..=(t & 3)).fold(0u32, |sum, turn| {
                    let count = (w..(w + 64).min(threads)).filter(|u| u & 3 >= turn && u >> 1 > turn).count();
                    sum + count as u32
                })
            })
            .collect();
        assert_eq!(out[0][..threads as usize], want[..], "{threads} threads");
        assert!(out[1].iter().all(|&d| d == 0), "{threads} threads: a meeting ran out");
        eprintln!("ran on the hardware device: {threads} threads, every lane's sum");
    }
}

/// [`LANE_COUNT_WORDS`] in the pair form: every console wave's count exact on the card.
#[test]
fn a_lane_count_inside_a_lane_branch_read_after_it_is_exact_in_the_pair_form() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let cases = [(128u32, 20u32), (100, 40), (70, 3), (64, 32), (40, 10), (33, 16), (1, 1)];
    for threads in [128u32, 192] {
        let native = native_of(&LANE_COUNT_WORDS, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        for &(s0, s1) in cases.iter().filter(|c| c.0 <= threads) {
            let Some(out) = run_on_card(&shader, threads, &[s0, s1], true) else { return };
            let want = lane_count_reference(threads, s0, s1);
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, s0 {s0}, s1 {s1}");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, every console wave's count");
    }
}

/// A half that leaves the program is gone, and its partner stops waiting for it and reads 0 for
/// it, as the console gives for lanes that have left. In every console wave the lanes at or past
/// s2 leave at once (a whole upper half, or more), then [`LANE_COUNT_WORDS`] runs in the pair
/// form: every thread still there stores the count over the lanes still there, the threads that
/// left store nothing, and no meeting runs out (the wait for a half that left would).
#[test]
fn in_the_pair_form_a_half_that_left_is_not_waited_for_and_gives_no_lanes() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut words = vec![
        0x361A_00BF, // v_and_b32 v13, 63, v0: the console lane
        0x7D88_1A02, // v_cmp_gt_u32 vcc, s2, v13
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc: the lanes at or past s2 leave
        0xBF88_000D, // s_cbranch_execz to the end
    ];
    words.extend_from_slice(&LANE_COUNT_WORDS);
    let cases = [(128u32, 20u32, 64u32), (128, 40, 32), (100, 20, 32), (64, 32, 20), (70, 10, 33), (40, 16, 1), (192, 63, 0)];
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        // (the exit's branch and the count's, both taken wave-wide)
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        for &(s0, s1, s2) in cases.iter().filter(|c| c.0 <= threads) {
            let Some(out) = run_on_card(&shader, threads, &[s0, s1, s2], true) else { return };
            let want: Vec<u32> = (0..threads)
                .map(|t| {
                    if t & 63 >= s2 {
                        return 0;
                    }
                    let w = t & !63;
                    let there: Vec<u32> = (w..(w + 64).min(threads)).filter(|u| u & 63 < s2).collect();
                    if !there.iter().any(|&u| u < s0) {
                        return 1000;
                    }
                    there.iter().filter(|&&u| u < s0 && u >> 1 < s1).count() as u32
                })
                .collect();
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, s0 {s0}, s1 {s1}, s2 {s2}");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads, s2 {s2}: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, halves that left not waited for");
    }
}

/// A pair that runs out stores nothing more. The lanes of every upper half spin for `s1` turns
/// (a few milliseconds and more, far past the lower half's polls), and then every lane ORs over
/// its console wave and stores the result. The lower half comes to the meeting at once, waits
/// its polls out with the other half still alive, notes the program in the pair-miss buffer and
/// leaves; the upper half, at the meeting after its spin, finds it marked, or has left in the
/// loop limit. No thread stores, and the note names the program.
#[test]
fn a_pair_that_runs_out_stores_nothing_more_and_notes_its_program() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut words = vec![
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5: bit (t >> 1) & 31
        0x2C16_0085, // v_lshrrev_b32 v11, 5, v0
        0x3616_1681, // v_and_b32 v11, 1, v11: 1 in an upper half
        0x1616_1601, // v_mul_u32_u24 v11, s1, v11: the turns it spins
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0x7E14_0280, // v_mov_b32 v10, 0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
    ];
    // the spin: x = x * x + turn, four times a turn (no closed form for the card's compiler to
    // find), the turn counted up to v11 (per lane, no meeting inside)
    let adds = 64;
    for _ in 0..adds / 2 {
        words.push(0x1614_150A); // v_mul_u32_u24 v10, v10, v10
        words.push(0x4A14_130A); // v_add_nc_u32 v10, v10, v9
    }
    words.extend_from_slice(&[
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_0000 | (0x1_0000 - (adds + 4)), // s_cbranch_execnz to the first add
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x4A00_1407, // v_add_nc_u32 v0, s7, v10: the spin's result is used
        0xE070_1000,
        0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
    ]);
    let key = 0x0000_0107u32;
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let was = lower::pair::PROGRAM_KEY.replace(key);
        let shader = in_the_pair_form(&native, &p, &HashSet::new());
        lower::pair::PROGRAM_KEY.set(was);
        assert!(shader.root_uavs.contains(&super::SLOT_PAIR_MISSES));
        // (the loop's trip count is under the translator's limit: a spin of 2^19 turns)
        let Some(out) = run_on_card(&shader, threads, &[0, 1 << 19], true) else { return };
        assert!(
            out[0][..threads as usize].iter().all(|&d| d == 0),
            "{threads} threads: a pair that ran out stored {:x?}",
            &out[0][..threads as usize]
        );
        let at = 2 * (key % super::PAIR_MISS_ENTRIES) as usize;
        assert_eq!(out[1][at], key, "{threads} threads: the note names the program");
        assert!(out[1][at + 1] >= 1, "{threads} threads: the run-out is counted");
        eprintln!("ran on the hardware device: {threads} threads, {} run-outs noted, nothing stored", out[1][at + 1]);
    }
}

/// What translated before the pair form translates as it did: a program another form takes comes
/// out byte for byte the same with the form on and off, and a program whose halves part ways
/// (the lanes at or past s2 leave at once, the others loop a number of times that differs between
/// the halves, counting with `s_bcnt1` of a compare's mask) too. Groups of two and three console
/// waves.
#[test]
fn the_pair_form_leaves_every_program_another_form_takes_as_it_was() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let parts_ways = [
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x7E14_0280, // v_mov_b32 v10, 0: the sum
        0x7D88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc: the threads at or past s2 leave
        0xBF88_0010, // s_cbranch_execz to the end
        0x2C16_0085, // v_lshrrev_b32 v11, 5, v0
        0x3616_1681, // v_and_b32 v11, 1, v11: the half
        0x3618_0081, // v_and_b32 v12, 1, v0
        0x4A16_170C, // v_add_nc_u32 v11, v12, v11: the last turn
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7D88_1306, // v_cmp_gt_u32 vcc, v6, v9
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x4A14_1407, // v_add_nc_u32 v10, s7, v10
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFF9, // s_cbranch_execnz to the compare
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xE070_1000,
        0x8002_0A08, // buffer_store_dword v10, v8, s[8:11], 0 offen
    ];
    let programs: [(&str, Vec<u32>); 3] = [
        ("an OR in a lane branch", pair_or_words()),
        ("a lane count in a lane branch", LANE_COUNT_WORDS.to_vec()),
        ("halves that part ways", parts_ways.to_vec()),
    ];
    for threads in [128u32, 192] {
        for (name, words) in &programs {
            let native = native_of(words, true, threads);
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            match (ladder(&native, &p, true), ladder(&native, &p, false)) {
                (Ok(on), Ok(off)) => {
                    assert!(on.dxil == off.dxil, "{name}, {threads} threads: the pair form changed its translation");
                    assert!(!on.root_uavs.contains(&super::SLOT_PAIR_MISSES), "{name}, {threads} threads");
                }
                (Err(on), Err(off)) => assert_eq!(on.to_string(), off.to_string(), "{name}, {threads} threads"),
                (on, off) => {
                    // only a program no other form takes may come out with the form: its note buffer
                    let on = on.expect("the form only adds translations");
                    assert!(off.is_err(), "{name}, {threads} threads");
                    assert!(on.root_uavs.contains(&super::SLOT_PAIR_MISSES), "{name}, {threads} threads");
                    eprintln!("{name}, {threads} threads: no other form takes it; the pair form does");
                }
            }
        }
    }
}

/// In a dispatch counted in threads, whose threads past the count leave before the counts of
/// lanes that left are made, a half that ran out carries on as before: the lowering has no
/// run-out note and takes no part in the counts.
#[test]
fn a_counted_dispatch_keeps_the_meetings_as_they_were() {
    let native = native_of(&pair_or_words(), true, 128);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let wide = branches_of(&p, "s_cbranch_execz");
    let (counted, _) =
        lower::with_pair_meetings(|| lowered_counted(&native, &p, &wide, 32, true)).expect("lower, counted");
    assert!(!counted.root_uavs.contains(&super::SLOT_PAIR_MISSES));
    let plain = in_the_pair_form(&native, &p, &wide);
    assert!(plain.root_uavs.contains(&super::SLOT_PAIR_MISSES));
}

/// Builds a 64-thread console wave64 compute program with no lane reads and no LDS where
/// `writer` loads, increments, and stores `uav[2 * group_id]`, and `reader` subsequently loads
/// `uav[2 * group_id]` and stores the observed value to `uav[2 * group_id + 1]`.
/// When `branched` is true, each role sits inside an `s_cbranch_execz` per-lane branch separated
/// by a convergent join block; when false, both roles execute masked in one convergent block.
fn cross_half_uav_order_program(writer: u32, reader: u32, branched: bool) -> NativeProgram {
    assert!(writer < 64 && reader < 64);
    let mut words = vec![
        0x7E06_0205, // v_mov_b32 v3, s5 (GroupId.x)
        0x3406_0683, // v_lshlrev_b32 v3, 3, v3 (byte offset = group_id * 8)
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7D84_0000 | (0x80 + writer), // v_cmp_eq_u32 vcc, writer, v0
        0xBE8C_246A,                   // s_and_saveexec_b64 s[12:13], vcc
    ];
    if branched {
        words.push(0xBF88_0005); // s_cbranch_execz over load + add + store (5 words)
    }
    words.extend_from_slice(&[
        0xE030_1000,
        0x8002_0103, // buffer_load_dword v1, v3, s[8:11], 0 offen
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xE070_1000,
        0x8002_0103, // buffer_store_dword v1, v3, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7D84_0000 | (0x80 + reader), // v_cmp_eq_u32 vcc, reader, v0
        0xBE8C_246A,                   // s_and_saveexec_b64 s[12:13], vcc
    ]);
    if branched {
        words.push(0xBF88_0004); // s_cbranch_execz over load + store (4 words)
    }
    words.extend_from_slice(&[
        0xE030_1000,
        0x8002_0203, // buffer_load_dword v2, v3, s[8:11], 0 offen
        0xE070_1004,
        0x8002_0203, // buffer_store_dword v2, v3, s[8:11], 0 offen offset:4
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_ENDPGM,
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | (1 << 7), // 5 user SGPRs (s0..s4) + GroupId.x in s5
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lower_uav_order_case(
    native: &NativeProgram,
    host_wave: u32,
    uav_order_enabled: Option<bool>,
) -> (Option<u32>, HostShader) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let prev_ord = lower::TEST_UAV_ORDER.replace(uav_order_enabled);
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_UAV_ORDER.set(prev_ord);
    lower::TEST_HOST_WAVE.set(prev_wave);
    let lowered = lowered.expect("lower");
    let wave_size = lowered.wave_size;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        ray_queries: Default::default(),
    };
    (wave_size, shader)
}

/// Regression test for Marvisak's upstream issue #3766: a wave64 compute shader with no lane reads and no
/// LDS where one half writes a UAV dword and the other half subsequently loads it without an
/// `s_barrier`.
/// - On 64-lane hosts (`host_wave = 64`): requests `WaveSize(64)` at zero barrier cost.
/// - On 32-lane hosts (`host_wave = 32`): emits `dx.op.barrier(1 | 2)` (sync + UAV fence),
///   validates cleanly with `dxil.dll`, and runs 256 dispatches on hardware with 0 stale reads,
///   while the negative control confirms the barrier disappears and reports any stale reads.
#[test]
fn wave64_uav_write_then_read_without_lane_reads_or_lds_orders_across_halves() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();

    for &(writer, reader, branched, label) in &[
        (5u32, 40u32, true, "5->40 branched"),
        (40u32, 5u32, true, "40->5 branched"),
        (5u32, 40u32, false, "5->40 masked"),
        (40u32, 5u32, false, "40->5 masked"),
    ] {
        let native = cross_half_uav_order_program(writer, reader, branched);

        // (a) 64-lane host: emits WaveSize(64) and zero barriers.
        let (wave64_meta, shader64) = lower_uav_order_case(&native, 64, None);
        assert_eq!(wave64_meta, Some(64), "{label}: 64-lane host must request WaveSize(64)");
        let modes64 = super::bitcode::census::barrier_modes(&shader64.dxil).expect("barrier modes");
        assert!(
            modes64.is_empty(),
            "{label}: 64-lane host should emit zero barriers, got {modes64:?}"
        );
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader64.dxil.clone())
                .unwrap_or_else(|e| panic!("{label} (64-lane) DXIL invalid: {e}"));
        }

        // (b) 32-lane host: emits dx.op.barrier(1 | 2) = 3, validates with dxil.dll, and runs
        // 256 dispatches on hardware with 0 stale reads.
        let (wave32_meta, shader32) = lower_uav_order_case(&native, 32, None);
        assert_eq!(wave32_meta, None, "{label}: 32-lane host should not force WaveSize(64)");
        let modes32 = super::bitcode::census::barrier_modes(&shader32.dxil).expect("barrier modes");
        assert_eq!(
            modes32,
            vec![1 | 2],
            "{label}: 32-lane host must emit one group+UAV barrier (mode 3), got {modes32:?}"
        );
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader32.dxil.clone())
                .unwrap_or_else(|e| panic!("{label} (32-lane) DXIL invalid: {e}"));
        }

        if let Some(host) = &host {
            let (root, pso) = host
                .compute_pipeline(&shader32)
                .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
            let groups = 16u32;
            let ud = vec![0u32; shader32.user_data_dwords().max(1) as usize];
            let mut stale = 0u32;
            for _ in 0..256 {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &[View::RawUav(2 * groups)],
                            samplers: &[],
                            groups: [groups, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                let data = &out[0];
                for g in 0..groups as usize {
                    if data[2 * g] != 1 || data[2 * g + 1] != 1 {
                        stale += 1;
                    }
                }
            }
            assert_eq!(
                stale, 0,
                "{label}: expected 0 stale reads across 256 dispatches ({} waves), got {stale}",
                256 * groups
            );
            eprintln!("{label}: 0 / 256 dispatches stale ({} waves on hardware)", 256 * groups);
        }
    }

    // The negative control can race. Its DXIL must omit the barrier, but a
    // given adapter and run may happen to schedule every write before its read.
    if let Some(host) = &host {
        let mut unfixed_stale = 0u32;
        for &(writer, reader) in &[(5u32, 40u32), (40u32, 5u32)] {
            let native = cross_half_uav_order_program(writer, reader, true);
            let (_, unfixed) = lower_uav_order_case(&native, 32, Some(false));
            let modes = super::bitcode::census::barrier_modes(&unfixed.dxil).expect("barrier modes");
            assert!(modes.is_empty(), "negative control must emit 0 barriers, got {modes:?}");
            let (root, pso) = host.compute_pipeline(&unfixed).expect("negative control pipeline");
            let groups = 64u32;
            let ud = vec![0u32; unfixed.user_data_dwords().max(1) as usize];
            for _ in 0..64 {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &[View::RawUav(2 * groups)],
                            samplers: &[],
                            groups: [groups, 1, 1],
                        },
                    )
                    .expect("negative control dispatch");
                for g in 0..groups as usize {
                    if out[0][2 * g + 1] != 1 {
                        unfixed_stale += 1;
                    }
                }
            }
        }
        eprintln!("negative control without barrier: {unfixed_stale} stale reads observed on hardware");
    }
}

/// Negative controls for cross-half UAV ordering:
/// - Write-only, read-only, and straight-line read-then-write wave64 compute shaders emit ZERO
///   extra `dx.op.barrier` calls on 32-lane hosts and do not force `WaveSize(64)` on 64-lane hosts.
/// - Wave32 compute shaders with UAV write->read emit ZERO extra `dx.op.barrier` calls.
/// - A UAV write->read inside a single divergent per-lane branch emits a fence-only barrier
///   (`mode == 2`, never a group sync) and executes on hardware without deadlocking when one half
///   skips the branch.
#[test]
fn wave64_uav_order_negative_controls_and_divergent_safety() {
    // 1. Write-only wave64 compute shader: zero barriers, no WaveSize(64).
    let write_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000,
            0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, s64) = lower_uav_order_case(&write_only, 64, None);
    let (_, s32) = lower_uav_order_case(&write_only, 32, None);
    assert_eq!(w64, None, "write-only wave64 must not force WaveSize(64)");
    assert!(super::bitcode::census::barrier_modes(&s64.dxil).unwrap().is_empty());
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "write-only wave64 must emit 0 barriers"
    );
    let container = crate::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let program = crate::spill::build(&write_only).expect("write-only guest IR");
    super::fold_proved_compute(&container, &write_only, &program).expect("folded write-only shader");
    let exchange = cross_half_uav_order_program(5, 40, false);
    let program = crate::spill::build(&exchange).expect("UAV exchange guest IR");
    assert!(matches!(super::fold_proved_compute(&container, &exchange, &program),
        Err(ShaderError::Unsupported { what: "a folded UAV dependency requiring ordering", .. })));

    // 2. Read-only wave64 compute shader (loads from UAV): zero barriers, no WaveSize(64).
    let read_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, _) = lower_uav_order_case(&read_only, 64, None);
    let (_, s32) = lower_uav_order_case(&read_only, 32, None);
    assert_eq!(w64, None, "read-only wave64 must not force WaveSize(64)");
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "read-only wave64 must emit 0 barriers"
    );

    // 3. Straight-line read-modify-write (load before store, no load after store): zero barriers.
    let rmw_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
            0x4A04_0481, // v_add_nc_u32 v2, 1, v2
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, _) = lower_uav_order_case(&rmw_only, 64, None);
    let (_, s32) = lower_uav_order_case(&rmw_only, 32, None);
    assert_eq!(w64, None, "straight-line RMW wave64 must not force WaveSize(64)");
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "straight-line RMW wave64 must emit 0 barriers"
    );

    // 4. Wave32 compute shader with UAV store -> load: zero barriers.
    let wave32_store_load = native_of(
        &[
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xE030_0000,
            0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
            0xE070_0004,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        ],
        false,
        64,
    );
    let (_, s32) = lower_uav_order_case(&wave32_store_load, 32, None);
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "wave32 program must emit 0 UAV ordering barriers"
    );

    // 5. Divergent same-region UAV write -> read (inside `if (v0 < s0)`): must NEVER emit a
    // group sync (bit 0) inside the divergent block, and must execute on hardware without hanging
    // when half 1 skips the branch (`s0 = 16`).
    let divergent_write_read = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0 (v0 < s0)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz over store + load + store (6 words)
            0xE070_1000,
            0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        true,
        64,
    );
    let (_, div32) = lower_uav_order_case(&divergent_write_read, 32, None);
    let div_modes = super::bitcode::census::barrier_modes(&div32.dxil).expect("barrier modes");
    assert_eq!(
        div_modes,
        vec![2],
        "divergent UAV write->read must emit fence-only barrier(2), never group sync, got {div_modes:?}"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut div32.dxil.clone()).expect("divergent DXIL invalid");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(host) = Host::new(false) {
        let (root, pso) = host.compute_pipeline(&div32).expect("divergent pipeline");
        let mut ud = vec![0u32; div32.user_data_dwords().max(1) as usize];
        ud[0] = 16; // only lanes 0..15 enter; upper half (32..63) skips completely
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("divergent dispatch must not deadlock");
        let expected: Vec<u32> = (0..64).map(|i| if i < 16 { i } else { 0 }).collect();
        assert_eq!(out[0], expected);
    }
}

#[test]
#[ignore = "archived compute container and a physical Wave64 adapter"]
fn prologue_compaction_r32_uint_dispatch() {
    use super::host::Stride;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let hash = "b8f3f7979d6bbc50";
    let directory = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archived compute directory");
    let bytes = std::fs::read(std::path::Path::new(&directory).join(format!("{hash}.bin")))
        .expect("archived prologue compute container");
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], hash);
    let prior = lower::TEST_HOST_WAVE.replace(Some(64));
    let shader = super::translate(&bytes);
    lower::TEST_HOST_WAVE.set(prior);
    let shader = shader.expect("prologue compaction translation");
    let container = crate::Container::parse(&shader.dxil).expect("host container");
    let psv = container.part(crate::FourCC::PSV0).expect("host PSV0").data;
    for offset in [20, 24] {
        assert_eq!(u32::from_le_bytes(psv[offset..offset + 4].try_into().unwrap()), 64);
    }
    let (root, pipeline) = host.compute_pipeline(&shader).expect("prologue compaction pipeline");

    // Both classes include bucket 1. Bit 2 of the input also selects bucket
    // 18. The two output ranges and the flags read are disjoint.
    let count = 1024;
    let width = 64;
    let mut buffer = vec![0xdead_1234; 8192];
    let mut expected = buffer.clone();
    let mut extra = 1200;
    for lane in 0..count {
        let flags = if lane % 32 >= 16 { 5 } else { 1 };
        buffer[2 * count + lane] = flags;
        expected[2 * count + lane] = flags;
        let packed = (((lane / width) << 8) | (lane % width)) as u32 | (flags << 16);
        expected[lane] = packed;
        if flags == 5 {
            expected[extra] = packed;
            extra += 1;
        }
    }

    let mut scene = [0; 72];
    scene[0x44 / 4] = 1024.0f32.to_bits();
    scene[0x48 / 4] = 256.0f32.to_bits();
    let mut bucket_bases = [0; 50];
    bucket_bases[18 * 2] = 1100;
    let mut dispatch_bases = [0; 25];
    dispatch_bases[18] = 100;
    let params = [0, count as u32, width as u32, 0];
    let views: Vec<_> = (0..68).map(|index| match index {
        60 => View::TypedUav { data: &buffer, format: DXGI_FORMAT_R32_UINT, elem_bytes: 4 },
        64 => View::Buffer { data: &scene, stride: Stride::Raw },
        65 => View::RawUavInput(&bucket_bases),
        66 => View::RawUavInput(&dispatch_bases),
        67 => View::Cbv(&params),
        _ => View::Cbv(&[0; 4]),
    }).collect();
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Table && u.slot == 1 { constants[u.index as usize] = 64 * 32; }
    }
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(constants))], views: &views, samplers: &[], groups: [1, 1, 1],
    }).expect("prologue compaction dispatch");
    let differences: Vec<_> = rows[0].iter().zip(&expected).enumerate()
        .filter(|(_, (actual, expected))| actual != expected).take(16).collect();
    assert_eq!(rows[0].len(), expected.len());
    assert!(differences.is_empty(), "first differences {differences:?}");
    eprintln!("{hash}: all {} R32_UINT words match the CPU reference", expected.len());
}

fn native_prologue_compute(hash: &str) -> HostShader {
    let directory = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archived compute directory");
    let bytes = std::fs::read(std::path::Path::new(&directory).join(format!("{hash}.bin")))
        .expect("archived prologue compute container");
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], hash);
    let prior = lower::TEST_HOST_WAVE.replace(Some(64));
    let shader = super::translate(&bytes);
    lower::TEST_HOST_WAVE.set(prior);
    let shader = shader.expect("native Wave64 prologue translation");
    let container = crate::Container::parse(&shader.dxil).expect("host container");
    let psv = container.part(crate::FourCC::PSV0).expect("host PSV0").data;
    for offset in [20, 24] {
        assert_eq!(u32::from_le_bytes(psv[offset..offset + 4].try_into().unwrap()), 64);
    }
    shader
}

#[test]
#[ignore = "archived compute container and a physical Wave64 adapter"]
fn prologue_compaction_sparse_records_dispatch() {
    use super::host::Stride;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let hash = "b8f3f7979d6bbc50";
    let shader = native_prologue_compute(hash);
    let (root, pipeline) = host.compute_pipeline(&shader).expect("prologue compaction pipeline");

    // Alternate runs of active and inactive records inside every wave.
    // Only active records enter bucket 1, whose base and offset are zero.
    let count = 1024;
    let width = 64;
    let mut buffer = vec![0xdead_1234; 8192];
    let mut expected = buffer.clone();
    let mut output_index = 0;
    for lane in 0..count {
        let flags = u32::from(lane % 32 < 19);
        buffer[2 * count + lane] = flags;
        expected[2 * count + lane] = flags;
        if flags != 0 {
            expected[output_index] = (((lane / width) << 8) | (lane % width)) as u32 | (flags << 16);
            output_index += 1;
        }
    }

    let mut scene = [0; 72];
    scene[0x44 / 4] = 1024.0f32.to_bits();
    scene[0x48 / 4] = 256.0f32.to_bits();
    let params = [0, count as u32, width as u32, 0];
    let views: Vec<_> = (0..68).map(|index| match index {
        60 => View::TypedUav { data: &buffer, format: DXGI_FORMAT_R32_UINT, elem_bytes: 4 },
        64 => View::Buffer { data: &scene, stride: Stride::Raw },
        65 => View::RawUav(50),
        66 => View::RawUav(25),
        67 => View::Cbv(&params),
        _ => View::Cbv(&[0; 4]),
    }).collect();
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Table && u.slot == 1 { constants[u.index as usize] = 64 * 32; }
    }
    let rows = host.dispatch(&root, &pipeline, &Dispatch {
        roots: vec![(0, Root::Constants(constants))], views: &views, samplers: &[], groups: [1, 1, 1],
    }).expect("prologue compaction dispatch");
    let differences: Vec<_> = rows[0].iter().zip(&expected).enumerate()
        .filter(|(_, (actual, expected))| actual != expected).take(16).collect();
    assert_eq!(rows[0].len(), expected.len());
    assert_eq!(rows[1], [0; 50]);
    assert_eq!(rows[2], [0; 25]);
    assert!(differences.is_empty(), "first differences {differences:?}");
    eprintln!("{hash}: all {} R32_UINT words match the CPU reference", expected.len());
}

#[test]
#[ignore = "archived compute container and a physical Wave64 adapter"]
fn prologue_prefilter_native_wave64_dispatch() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("hardware adapter");
    let hash = "2da4beb386509b77";
    let shader = native_prologue_compute(hash);
    let (root, pipeline) = host.compute_pipeline(&shader).expect("prefilter pipeline");

    let pixel = [0.125f32, 0.25, 0.5, 1.0];
    let colour = vec![pixel; 32 * 32];
    let depth = vec![[0.0; 4]; 32 * 32];
    let optional = [[0.0; 4]];
    let scene = [1.0f32.to_bits(); 64];
    for [width, height] in [[16, 16], [8, 8]] {
        let mut pass = [0; 16];
        pass[..2].copy_from_slice(&[width, height]);
        pass[6..8].fill((1.0f32 / 32.0).to_bits());
        let views: Vec<_> = (0..160).map(|slot| match slot {
            0 | 2 => View::Texture(32, 32, &depth),
            1 => View::Texture(32, 32, &colour),
            3..=8 => View::TextureUav(32, 32),
            9 => View::Cbv(&pass),
            38 => View::Cbv(&scene),
            159 => View::Texture(1, 1, &optional),
            _ => View::Cbv(&[0; 4]),
        }).collect();
        let rows = host.dispatch(&root, &pipeline, &Dispatch {
            roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
            views: &views, samplers: &[], groups: [1, 1, 1],
        }).expect("prefilter dispatch");

        assert_eq!(rows.len(), 6);
        for y in 0..height * 2 {
            for x in 0..width * 2 {
                let i = (32 * y + x) as usize * 4;
                assert_eq!(rows[2][i..i + 4], pixel.map(f32::to_bits), "texel {x},{y} ({width}x{height})");
            }
        }
        // The clipped extent retires three waves. Only the full group
        // supplies all contributing LDS tiles for the last mip.
        if width == 16 {
            assert_eq!(rows[4][..4], pixel.map(f32::to_bits), "post-barrier mip");
        }
        eprintln!("{hash}: verified Native Wave64 prefilter at {width}x{height}");
    }
}
