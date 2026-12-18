//! End-to-end tests of waterfall loops over per-lane descriptors: the
//! synthetic GFX10 programs of `resource::tests` lowered to DXIL, validated
//! by `dxil.dll` when present, and run on the host GPU and WARP, each lane
//! reading the resource its own descriptor names.

use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// Lowers a wave32 compute program of 32 threads with the table of views at
/// s0 (textures, or with `buffers` structured buffers of dwords, at entries
/// 0 and 1, a raw UAV at entry 2) and the table of samplers at s1.
fn build(words: &[u32], buffers: bool) -> HostShader {
    let native = native(words, buffers, false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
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
    })
    .expect("lower");
    // One access with each lane's own heap index, no wave operation.
    assert_eq!(lowered.nonuniform_handles, 1);
    assert!(!lowered.wave_ops);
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
        root_indexed_views: Vec::new(),
    };
    validate(&shader);
    shader
}

fn native(words: &[u32], buffers: bool, wave64: bool) -> NativeProgram {
    let table = |user_data: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let range = |kind, table_offset_dwords, dwords, stride, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data,
        slot: user_data,
    };
    let views = if buffers {
        range(ResourceType::Srv, 0, 4, 4, 0)
    } else {
        range(ResourceType::Srv, 0, 8, 0, 0)
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        layout: vec![table(0), table(1)],
        used: vec![
            views,
            range(ResourceType::Uav, 16, 4, 0, 0),
            range(ResourceType::Sampler, 0, 4, 0, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [if wave64 { 64 } else { 32 }, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn validate(shader: &HostShader) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
}

/// Runs `shader` with `views` at heap indices 0.. (the UAV last) on the
/// hardware GPU and on WARP (each skipped without a device) and returns,
/// per one that ran, the UAV's 32 dwords.
pub(super) fn run(shader: &HostShader, views: &[View]) -> Vec<(&'static str, Vec<u32>)> {
    run_at_width(shader, views, None)
}

fn run_at_width(shader: &HostShader, views: &[View], width: Option<u32>) -> Vec<(&'static str, Vec<u32>)> {
    let samplers = [D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    }];
    let mut out = Vec::new();
    // One GPU test at a time, with the VALU tests: in parallel on the
    // hardware adapter and WARP the test process sometimes died of an
    // access violation (7 of 24 runs of these four tests).
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        if let Some(width) = width {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            // SAFETY: the feature query can write the OPTIONS1 structure.
            let waves = unsafe {
                host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut options).cast(), size_of_val(&options) as u32)
            };
            if waves.is_err() || !options.WaveOps.as_bool()
                || !(options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&width)
            {
                eprintln!("{label}: native Wave{width} unavailable");
                continue;
            }
        }
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(p) => p,
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        // Both tables start at heap index 0.
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            assert_eq!(u.root, RootType::Table, "{u:?}");
            ud[u.index as usize] = 0;
        }
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views,
                    samplers: &samplers,
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push((label, words[0].clone()));
    }
    out
}

/// The red channel each lane sampled from two 1x1 textures, red 1.0 at
/// heap index 0 and 2.0 at 1.
fn sampled(shader: &HostShader) -> Vec<(&'static str, Vec<f32>)> {
    let first = [[1.0f32, 0.0, 0.0, 1.0]];
    let second = [[2.0f32, 0.0, 0.0, 1.0]];
    let views = [
        View::Texture(1, 1, &first),
        View::Texture(1, 1, &second),
        View::RawUav(32),
    ];
    run(shader, &views)
        .into_iter()
        .map(|(label, words)| (label, words.into_iter().map(f32::from_bits).collect()))
        .collect()
}

#[test]
fn lanes_sample_the_texture_their_if_else_arm_chose() {
    use crate::resource::tests::WATERFALL_JOINED_WAVE32;
    let shader = build(WATERFALL_JOINED_WAVE32, false);
    for (label, red) in sampled(&shader) {
        // Lanes below 16 took the first texture, the others the second.
        let want: Vec<f32> = (0..32).map(|l| if l < 16 { 1.0 } else { 2.0 }).collect();
        assert_eq!(red, want, "{label}");
    }
}

#[test]
fn paired_wave64_sampling_keeps_both_texture_cohorts() {
    use super::wave_cfg::{self, Mode};
    use crate::resource::tests::WATERFALL_JOINED_WAVE32;

    // Use full mask pairs and put the first cohort across the half-wave
    // boundary. The descriptor dwords and image instruction are unchanged.
    let mut code: Vec<_> = WATERFALL_JOINED_WAVE32.iter().map(|&word| match word {
        0x7D88_0090 => 0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0
        0xBE94_3C6A => 0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0x8914_147E => 0x8994_147E, // s_xor_b64 s[20:21], exec, s[20:21]
        0xBE94_3D14 => 0xBE94_2514, // s_or_saveexec_b64 s[20:21], s[20:21]
        0x897E_147E => 0x89FE_147E, // s_xor_b64 exec, exec, s[20:21]
        0x887E_147E => 0x88FE_147E, // s_or_b64 exec, exec, s[20:21]
        0xBE97_037E => 0xBE96_047E, // s_mov_b64 s[22:23], exec
        0xD4E2_0015 => 0xD4E2_0014, // compare result in s[20:21]
        0xD4E2_0016 => 0xD4E2_0018, // compare result in s[24:25]
        0x8715_1615 => 0x8794_1814, // s_and_b64 s[20:21], s[20:21], s[24:25]
        0xBE95_3C15 => 0xBE94_2414, // s_and_saveexec_b64 s[20:21], s[20:21]
        0x897E_157E => 0x89FE_147E, // s_xor_b64 exec, exec, s[20:21]
        0xBEFE_0317 => 0xBEFE_0416, // s_mov_b64 exec, s[22:23]
        _ => word,
    }).collect();
    let save = code.iter().position(|&word| word == 0xBE96_047E).unwrap();
    code.splice(save..save, [
        0x7E18_0280, // v_mov_b32 v12, 0 (unchanged for unselected lanes)
        0x7D88_00B9, // v_cmp_gt_u32 vcc, 57, v0
        0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
    ]);
    let restore = code.iter().position(|&word| word == 0xBEFE_0416).unwrap();
    code.insert(restore, 0xBF82_0000); // s_branch to the shared mask restore
    code.insert(restore + 2, 0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    let container = crate::dxbc::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let mip_chain = |base| {
        [16, 4, 1].into_iter().zip([base, base + 1.0, base + 2.0])
            .flat_map(|(texels, red)| std::iter::repeat_n([red, 0.0, 0.0, 1.0], texels)).collect::<Vec<_>>()
    };
    let first = mip_chain(1.0);
    let second = mip_chain(4.0);
    let views = [View::TextureMips(4, 4, 3, &first), View::TextureMips(4, 4, 3, &second), View::RawUav(64)];
    let sample = code.iter().position(|&word| word == 0xF09C_0F08).unwrap();
    // Both coordinates equal the lane index. In the implicit case their
    // differences across a quad select the smallest mip of each texture.
    for (opcode, mip) in [(0xF09C_0F08, 0.0f32), (0xF080_0F08, 2.0)] {
        code[sample] = opcode;
        let native = native(&code, false, true);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("guest IR");
        let expected: Vec<_> = (0..64).map(|lane| match lane {
            0..48 => 1.0 + mip,
            48..57 => 4.0 + mip,
            _ => 0.0,
        }.to_bits()).collect();
        for (mode, width) in [(Mode::Native, 64), (Mode::PairedSelective, 32)] {
            let report = wave_cfg::emit(&container, &native, &p, mode).unwrap_or_else(|error| panic!("{mode:?}: {error}"));
            assert_eq!(report.width, width);
            validate(&report.shader);
            for (adapter, output) in run_at_width(&report.shader, &views, Some(width)) {
                assert_eq!(output, expected, "{adapter}: {mode:?} mip {mip}");
                eprintln!("{adapter}: {mode:?} matched all 64 texture selections at mip {mip}");
            }
        }
    }
}

/// With `XORCIST_SAMPLED_MARKS=1` a sample through a slot picked from the
/// heap marks the slot in our root UAV, and the shader still validates
/// (`build`); without it there is no such view.
#[test]
fn a_picked_texture_marks_its_slot_with_sampled_marks() {
    use super::shader::SLOT_SAMPLED;
    use crate::resource::tests::WATERFALL_JOINED_MIXED_WAVE32;
    let off = build(WATERFALL_JOINED_MIXED_WAVE32, false);
    assert!(!off.root_uavs.contains(&SLOT_SAMPLED));
    super::lower::SAMPLED_MARKS_HERE.set(Some(true));
    let on = build(WATERFALL_JOINED_MIXED_WAVE32, false);
    super::lower::SAMPLED_MARKS_HERE.set(None);
    assert!(on.root_uavs.contains(&SLOT_SAMPLED));
    assert_ne!(on.dxil, off.dxil);
}

#[test]
fn lanes_sample_the_texture_their_arm_loaded_or_picked() {
    use crate::resource::tests::WATERFALL_JOINED_MIXED_WAVE32;
    let shader = build(WATERFALL_JOINED_MIXED_WAVE32, false);
    for (label, red) in sampled(&shader) {
        // Lanes below 16 loaded entry (lane & 1); of the others, lanes
        // below 24 picked the first, the rest the second.
        let want: Vec<f32> = (0..32)
            .map(|l| match l {
                0..16 => [1.0, 2.0][l & 1],
                16..24 => 1.0,
                _ => 2.0,
            })
            .collect();
        assert_eq!(red, want, "{label}");
    }
}

#[test]
fn lanes_load_from_the_buffer_their_nested_arms_chose() {
    use crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32;
    let shader = build(WATERFALL_JOINED_BUFFER_WAVE32, true);
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let views = [
        View::Buffer {
            data: &first,
            stride: Stride::Structured(4),
        },
        View::Buffer {
            data: &second,
            stride: Stride::Structured(4),
        },
        View::RawUav(32),
    ];
    for (label, got) in run(&shader, &views) {
        // Dword `lane` of the first buffer below 16, of the second from 16
        // to 23; lanes from 24 on load and store nothing.
        let want: Vec<u32> = (0..32)
            .map(|l| match l {
                0..16 => 100 + l,
                16..24 => 200 + l,
                _ => 0,
            })
            .collect();
        assert_eq!(got, want, "{label}");
    }
}

#[test]
fn lanes_sample_the_entry_their_offset_names_in_the_console_waterfall() {
    use crate::resource::tests::WATERFALL_INDEXED_WAVE32;
    let shader = build(WATERFALL_INDEXED_WAVE32, false);
    let results = sampled(&shader);
    assert!(!results.is_empty());
    for (label, red) in results {
        // Even lanes hold entry 0's offset, odd lanes entry 1's.
        let want: Vec<f32> = (0..32).map(|l| [1.0, 2.0][l & 1]).collect();
        assert_eq!(red, want, "{label}");
    }
}

#[test]
fn lanes_sample_their_own_texture_in_a_waterfall_narrowed_by_v_cmpx() {
    use crate::resource::tests::cmpx_waterfall;
    // Lanes below 16 hold the first descriptor, the others the second.
    let want: Vec<f32> = (0..32).map(|l| if l < 16 { 1.0 } else { 2.0 }).collect();
    for folded in [false, true] {
        let shader = build(&cmpx_waterfall(false, folded), false);
        let results = sampled(&shader);
        assert!(!results.is_empty());
        for (label, red) in results {
            assert_eq!(red, want, "{label}, folded {folded}");
        }
    }
}

#[test]
fn immediate_sampler_chosen_by_control_flow() {
    let s_mov_lit = |dst: u8, lit: u32| [0xBE80_03FF | (dst as u32) << 16, lit];
    let s_mov_zero = |dst: u8| 0xBE80_0380 | (dst as u32) << 16;
    let s_load_x8 = |dst: u8, base: u8| [0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25];
    let s_load_x4_off = |dst: u8, base: u8, off: u32| [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25 | off];
    // image_sample_lz v4, v[2:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
    let image_sample_lz: [u32; 2] = [
        0x3C << 26 | 0x21 << 18 | 1 << 8 | 1 << 3, // dmask=1, dim=2D(1)
        (16u32 >> 2) << 21 | (8u32 >> 2) << 16 | 4 << 8 | 2,
    ];
    // buffer_store_dword v4, off, s[20:23], 0
    let buf_store: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 4 << 8];

    // Two distinct valid immediate sampler descriptors (different wrap/filter bits).
    let samp_a: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0000, 0];
    let samp_b: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0001, 0];

    for (case_name, alt) in [("same_sampler", samp_a), ("different_samplers", samp_b)] {
        let mut words = Vec::new();
        // s[2:3] = view table base (s0, 0).
        words.push(0xBE80_0300 | (2 << 16)); // s_mov_b32 s2, s0
        words.push(s_mov_zero(3));
        words.extend_from_slice(&s_load_x8(8, 2)); // s[8:15] = texture SRV (offset 0)
        words.extend_from_slice(&s_load_x4_off(20, 2, 64)); // s[20:23] = raw UAV (offset 16 dwords = 64B)
        // v2 = 0.5, v3 = 0.5 (sample coordinates).
        words.push(0x7E00_02F0 | (2 << 17)); // v_mov_b32 v2, 0.5
        words.push(0x7E00_02F0 | (3 << 17)); // v_mov_b32 v3, 0.5
        // s_cmp_eq_u32 s1, 0; s_cbranch_scc0 else_arm
        words.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0 (const 128)
        let br_else = words.len();
        words.push(0); // placeholder s_cbranch_scc0
        // then arm: load samp_a into s[16:19]
        for (i, &w) in samp_a.iter().enumerate() {
            words.extend_from_slice(&s_mov_lit(16 + i as u8, w));
        }
        let br_join = words.len();
        words.push(0); // placeholder s_branch
        let else_pc = words.len();
        // else arm: load alt into s[16:19]
        for (i, &w) in alt.iter().enumerate() {
            words.extend_from_slice(&s_mov_lit(16 + i as u8, w));
        }
        let join_pc = words.len();
        words[br_else] = 0xBF84_0000 | ((else_pc - br_else - 1) as u32 & 0xFFFF);
        words[br_join] = 0xBF82_0000 | ((join_pc - br_join - 1) as u32 & 0xFFFF);
        words.extend_from_slice(&image_sample_lz);
        words.extend_from_slice(&buf_store);
        words.push(0xBF81_0000); // s_endpgm

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };

        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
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
        })
        .unwrap_or_else(|e| panic!("{case_name}: lower failed: {e}"));

        let static_samplers = lowered
            .samplers
            .iter()
            .map(|&w| super::StaticSampler::from_words(w))
            .collect();
        let shader = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers,
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }

        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                continue;
            };
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{case_name}/{label}: compute_pipeline failed: {e}"));
            for branch in [0u32, 1u32] {
                let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Table, 0) => 0,
                        (RootType::Constants, 1) => branch,
                        other => panic!("unexpected user data {other:?}"),
                    };
                }
                let texels = [[1.0f32, 0.0, 0.0, 1.0]];
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[
                                View::Texture(1, 1, &texels),
                                View::Texture(1, 1, &texels),
                                View::RawUav(1),
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{case_name}/{label}: dispatch failed: {e}"));
                let got = f32::from_bits(out[0][0]);
                assert_eq!(got, 1.0, "{case_name}/{label} branch={branch}");
            }
        }
    }
}

/// With `XORCIST_SAMPLED_MARKS=1`, repeated texture samples of the same heap
/// slot along dominated IR paths emit only one mark, while distinct slots and
/// non-dominated sibling branches each emit their own mark.
#[test]
fn sampled_marks_deduplicated_along_dominated_paths_only() {
    use super::bitcode::census;
    use super::shader::SLOT_SAMPLED;

    let s_mov_lit = |dst: u8, lit: u32| [0xBE80_03FF | (dst as u32) << 16, lit];
    let s_mov_zero = |dst: u8| 0xBE80_0380 | (dst as u32) << 16;
    let s_load_x8_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let s_load_x4_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let sample_lz = |vdst: u8, tsr_base: u8| -> [u32; 2] {
        [
            0x3C << 26 | 0x21 << 18 | 1 << 8 | 1 << 3,
            (16u32 >> 2) << 21 | (tsr_base as u32 >> 2) << 16 | (vdst as u32) << 8 | 2,
        ]
    };
    let v_add_f32 = |vdst: u8, vsrc0: u8, vsrc1: u8| -> u32 {
        0x06 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (256 + vsrc0 as u32)
    };
    let buf_store: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 4 << 8];
    let samp: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0000, 0];

    let lower_and_count = |words: &[u32]| -> (u32, u32) {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 16,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        super::lower::SAMPLED_MARKS_HERE.set(Some(true));
        let lowered = census::counting(|| {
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
        })
        .expect("lower");
        super::lower::SAMPLED_MARKS_HERE.set(None);
        assert!(lowered.root_uavs.contains(&SLOT_SAMPLED));
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut lowered.dxil.clone())
                .expect("DXIL validation failed");
        }
        let c = census::take(&lowered.dxil).expect("census");
        let tex_reads = c.counts[census::KINDS.iter().position(|&k| k == "texture_read").unwrap()];
        let atomics = c.counts[census::KINDS.iter().position(|&k| k == "atomic").unwrap()];
        (tex_reads, atomics)
    };

    let preamble = || {
        let mut w = Vec::new();
        w.push(0xBE80_0300 | (2 << 16)); // s_mov_b32 s2, s0
        w.push(s_mov_zero(3));
        w.extend_from_slice(&s_load_x8_off(8, 2, 0)); // s[8:15] = tex0
        w.extend_from_slice(&s_load_x4_off(20, 2, 64)); // s[20:23] = raw UAV
        for (i, &sw) in samp.iter().enumerate() {
            w.extend_from_slice(&s_mov_lit(16 + i as u8, sw));
        }
        w.push(0x7E00_02F0 | (2 << 17)); // v2 = 0.5
        w.push(0x7E00_02F0 | (3 << 17)); // v3 = 0.5
        w
    };

    // 1. Same block: repeated sample of tex0 (both same load and a reload at offset 0) -> 1 mark.
    {
        let mut w = preamble();
        w.extend_from_slice(&s_load_x8_off(24, 2, 0)); // s[24:31] = reload tex0 (same slot)
        w.extend_from_slice(&sample_lz(4, 8));
        w.push(0x7E00_02F2 | (2 << 17)); // v_mov_b32 v2, 1.0 (distinct coord so LOADS keeps all 3)
        w.extend_from_slice(&sample_lz(5, 8));
        w.push(0x7E00_02F4 | (2 << 17)); // v_mov_b32 v2, 2.0
        w.extend_from_slice(&sample_lz(6, 24));
        w.push(v_add_f32(4, 4, 5));
        w.push(v_add_f32(4, 4, 6));
        w.extend_from_slice(&buf_store);
        w.push(0xBF81_0000);
        let (reads, atomics) = lower_and_count(&w);
        assert_eq!((reads, atomics), (3, 1), "same-block same-slot dedup");
    }

    // 2. Dominated block: entry marks tex0, branch arm samples tex0 again -> still 1 mark.
    {
        let mut w = preamble();
        w.extend_from_slice(&sample_lz(4, 8));
        w.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0
        let br_skip = w.len();
        w.push(0);
        w.extend_from_slice(&sample_lz(5, 8));
        w.push(v_add_f32(4, 4, 5));
        let join = w.len();
        w[br_skip] = 0xBF84_0000 | ((join - br_skip - 1) as u32 & 0xFFFF);
        w.extend_from_slice(&buf_store);
        w.push(0xBF81_0000);
        let (reads, atomics) = lower_and_count(&w);
        assert_eq!((reads, atomics), (2, 1), "dominated-block dedup");
    }

    // 3. Sibling branches: neither arm dominates the other -> both arms must mark tex0.
    {
        let mut w = preamble();
        w.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0
        let br_else = w.len();
        w.push(0);
        w.extend_from_slice(&sample_lz(4, 8));
        let br_join = w.len();
        w.push(0);
        let else_pc = w.len();
        w.extend_from_slice(&sample_lz(4, 8));
        let join_pc = w.len();
        w[br_else] = 0xBF84_0000 | ((else_pc - br_else - 1) as u32 & 0xFFFF);
        w[br_join] = 0xBF82_0000 | ((join_pc - br_join - 1) as u32 & 0xFFFF);
        w.extend_from_slice(&buf_store);
        w.push(0xBF81_0000);
        let (reads, atomics) = lower_and_count(&w);
        assert_eq!((reads, atomics), (2, 2), "sibling arms both mark");
    }

    // 4. Two distinct texture slots (offset 0 and offset 32) -> 2 marks,
    // batched into a single WaveIsFirstLane guard in the same basic block.
    {
        let mut w = preamble();
        w.extend_from_slice(&s_load_x8_off(24, 2, 32)); // s[24:31] = tex1
        w.extend_from_slice(&sample_lz(4, 8));
        w.extend_from_slice(&sample_lz(5, 24));
        w.push(v_add_f32(4, 4, 5));
        w.extend_from_slice(&buf_store);
        w.push(0xBF81_0000);
        let (reads, atomics) = lower_and_count(&w);
        assert_eq!((reads, atomics), (2, 2), "distinct slots both mark");
    }
}

/// Same-block wave-uniform (`!per_lane`) sampled marks are batched under one
/// `waveIsFirstLane` guard (flushing across barriers) and still mark every
/// sampled slot on both hardware GPU and WARP.
#[test]
fn sampled_marks_batch_uniform_slots_and_mark_every_slot_on_gpu() {
    use super::bitcode::census;
    use super::shader::SLOT_SAMPLED;

    let s_mov_lit = |dst: u8, lit: u32| [0xBE80_03FF | (dst as u32) << 16, lit];
    let s_mov_zero = |dst: u8| 0xBE80_0380 | (dst as u32) << 16;
    let s_load_x8_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let s_load_x4_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let sample_lz = |vdst: u8, tsr_base: u8| -> [u32; 2] {
        [
            0x3C << 26 | 0x21 << 18 | 1 << 8 | 1 << 3,
            (16u32 >> 2) << 21 | (tsr_base as u32 >> 2) << 16 | (vdst as u32) << 8 | 2,
        ]
    };
    let v_add_f32 = |vdst: u8, vsrc0: u8, vsrc1: u8| -> u32 {
        0x06 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (256 + vsrc0 as u32)
    };
    let buf_store: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 4 << 8];
    let samp: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0000, 0];

    let build_and_count = |words: &[u32]| -> (HostShader, u32, u32) {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 16,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        super::lower::SAMPLED_MARKS_HERE.set(Some(true));
        let lowered = census::counting(|| {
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
        })
        .expect("lower");
        super::lower::SAMPLED_MARKS_HERE.set(None);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut lowered.dxil.clone()).expect("DXIL validation failed");
        }
        let c = census::take(&lowered.dxil).expect("census");
        let atomics = c.counts[census::KINDS.iter().position(|&k| k == "atomic").unwrap()];
        let wave_ops = c.counts[census::KINDS.iter().position(|&k| k == "wave_op").unwrap()];
        let static_samplers = lowered
            .samplers
            .iter()
            .map(|&words| super::sampler::StaticSampler::from_words(words))
            .collect();
        let shader = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers,
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
        };
        (shader, atomics, wave_ops)
    };

    let make = |with_barrier: bool| {
        let mut w = Vec::new();
        w.push(0xBE80_0300 | (2 << 16)); // s_mov_b32 s2, s0
        w.push(s_mov_zero(3));
        w.extend_from_slice(&s_load_x8_off(8, 2, 0)); // s[8:15] = tex0
        w.extend_from_slice(&s_load_x8_off(24, 2, 32)); // s[24:31] = tex1
        w.extend_from_slice(&s_load_x4_off(20, 2, 64)); // s[20:23] = raw UAV
        for (i, &sw) in samp.iter().enumerate() {
            w.extend_from_slice(&s_mov_lit(16 + i as u8, sw));
        }
        w.push(0x7E00_02F0 | (2 << 17));
        w.push(0x7E00_02F0 | (3 << 17));
        w.extend_from_slice(&sample_lz(4, 8));
        if with_barrier {
            w.push(0xBF8A_0000); // s_barrier
        }
        w.extend_from_slice(&sample_lz(5, 24));
        w.push(v_add_f32(4, 4, 5));
        w.extend_from_slice(&buf_store);
        w.push(0xBF81_0000);
        w
    };

    // Two distinct uniform texture slots in one block share a single waveIsFirstLane guard.
    let (batched, atomics, wave_ops) = build_and_count(&make(false));
    assert_eq!((atomics, wave_ops), (2, 1), "same-block uniform marks share one wave guard");
    assert!(batched.root_uavs.contains(&SLOT_SAMPLED));
    // A barrier between them flushes the first batch before the barrier.
    let (_, atomics_b, wave_ops_b) = build_and_count(&make(true));
    assert_eq!((atomics_b, wave_ops_b), (2, 2), "s_barrier flushes queued marks before the barrier");

    // Execute the batched uniform-mark shader on hardware GPU + WARP and verify both
    // output sum (1.0 + 2.0 == 3.0) and both sampled-slot bits (0 and 1) in SLOT_SAMPLED.
    let first = [[1.0f32, 0.0, 0.0, 1.0]];
    let second = [[2.0f32, 0.0, 0.0, 1.0]];
    let views = [
        View::Texture(1, 1, &first),
        View::Texture(1, 1, &second),
        View::RawUav(1),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&batched).expect("compute_pipeline");
        let ud = vec![0u32; batched.user_data_dwords().max(1) as usize];
        let readbacks = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud)), (1, Root::Uav(vec![0u32; 4]))],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(f32::from_bits(readbacks[0][0]), 3.0, "{label}: texture sum mismatch");
        let marks = readbacks.last().expect("SLOT_SAMPLED readback");
        assert_eq!(
            marks[0] & 0b11,
            0b11,
            "{label}: batched single wave guard must mark both slot 0 and slot 1"
        );
    }
}

/// Restoring `EARLY_DEPTH_STENCIL` on pixel shaders whose only UAV is
/// `SLOT_SAMPLED`: enabled for opaque UAV-free pixel shaders (including ones
/// with loops), and withheld whenever marks are off or the shader discards,
/// exports depth/stencil/coverage, uses `pixel_mask`, or has its own UAV.
#[test]
fn sampled_marks_restore_early_depth_only_when_safe_in_pixel_shaders() {
    use super::bitcode::census;
    use super::container::SigElement;
    use super::shader::SLOT_SAMPLED;

    let s_mov_lit = |dst: u8, lit: u32| [0xBE80_03FF | (dst as u32) << 16, lit];
    let s_mov_zero = |dst: u8| 0xBE80_0380 | (dst as u32) << 16;
    let s_load_x8_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let s_load_x4_off = |dst: u8, base: u8, off: u32| {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | off,
        ]
    };
    let sample_lz = |vdst: u8, tsr_base: u8| -> [u32; 2] {
        [
            0x3C << 26 | 0x21 << 18 | 1 << 8 | 1 << 3,
            (16u32 >> 2) << 21 | (tsr_base as u32 >> 2) << 16 | (vdst as u32) << 8 | 2,
        ]
    };
    let v_add_f32 = |vdst: u8, vsrc0: u8, vsrc1: u8| -> u32 {
        0x06 << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (256 + vsrc0 as u32)
    };
    let exp_mrt0_done = [0xF800_180Fu32, 0x0404_0404]; // exp mrt0, v4, v4, v4, v4 done vm
    let buf_store: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 4 << 8];
    let buf_load: [u32; 2] = [0x38 << 26 | 0x0C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 5 << 8];
    let samp: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0000, 0];
    const EARLY_Z: u32 = 1 << 4; // DB_SHADER_CONTROL.Z_ORDER = EARLY_Z_THEN_LATE_Z

    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let depth_out = SigElement {
        name: "SV_Depth".into(),
        index: 0,
        kind: 17,
        comp: 9,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };

    let lower_ps = |words: &[u32], db_shader_control: u32, outputs: Vec<SigElement>, marks: bool, pixel_mask: bool, with_uav: bool| {
        let mut used = vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 16,
            user_data: 0,
            slot: 0,
        }];
        if with_uav {
            used.push(UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            });
        }
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used,
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        super::EARLY_DEPTH_FOR_TESTS.with(|c| c.set(Some(false)));
        super::lower::SAMPLED_MARKS_HERE.set(Some(marks));
        let run_lower = || {
            census::counting(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs,
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
            })
            .expect("lower")
        };
        let lowered = if pixel_mask {
            super::with_pixel_mask(run_lower)
        } else {
            run_lower()
        };
        super::lower::SAMPLED_MARKS_HERE.set(None);
        super::EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut lowered.dxil.clone()).expect("DXIL validation failed");
        }
        let c = census::take(&lowered.dxil).expect("census");
        let atomics = c.counts[census::KINDS.iter().position(|&k| k == "atomic").unwrap()];
        let wave_ops = c.counts[census::KINDS.iter().position(|&k| k == "wave_op").unwrap()];
        let static_samplers = lowered
            .samplers
            .iter()
            .map(|&words| super::sampler::StaticSampler::from_words(words))
            .collect();
        let shader = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Ps,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers,
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
        };
        (shader, lowered.early_depth, lowered.has_abort, atomics, wave_ops)
    };

    let ps_preamble = || {
        let mut w = Vec::new();
        w.push(0xBE80_0300 | (2 << 16)); // s_mov_b32 s2, s0
        w.push(s_mov_zero(3));
        w.extend_from_slice(&s_load_x8_off(8, 2, 0));
        w.extend_from_slice(&s_load_x8_off(24, 2, 32));
        for (i, &sw) in samp.iter().enumerate() {
            w.extend_from_slice(&s_mov_lit(16 + i as u8, sw));
        }
        w.push(0x7E00_02F0 | (2 << 17));
        w.push(0x7E00_02F0 | (3 << 17));
        w
    };

    // 1. Opaque UAV-free PS with two textures: restores Early-Z when console Z_ORDER allows it,
    // batches both marks into 1 wave guard, and stays off when marks are off or console asks LATE_Z/RE_Z.
    let mut opaque = ps_preamble();
    opaque.extend_from_slice(&sample_lz(4, 8));
    opaque.extend_from_slice(&sample_lz(5, 24));
    opaque.push(v_add_f32(4, 4, 5));
    opaque.extend_from_slice(&exp_mrt0_done);
    opaque.push(0xBF81_0000);
    let (opaque_ps, early, has_abort, atomics, wave_ops) =
        lower_ps(&opaque, EARLY_Z, vec![target.clone()], true, false, false);
    assert_eq!(
        (early, has_abort, opaque_ps.root_uavs.contains(&SLOT_SAMPLED), atomics, wave_ops),
        (true, false, true, 2, 1)
    );
    // EARLY_Z_THEN_RE_Z (3 << 4) and explicit DEPTH_BEFORE_SHADER (1 << 12) also restore Early-Z.
    assert!(lower_ps(&opaque, 3 << 4, vec![target.clone()], true, false, false).1);
    assert!(lower_ps(&opaque, 1 << 12, vec![target.clone()], true, false, false).1);
    // Console LATE_Z (0) and RE_Z (2 << 4) without DEPTH_BEFORE_SHADER must NOT force Early-Z.
    assert!(!lower_ps(&opaque, 0, vec![target.clone()], true, false, false).1);
    assert!(!lower_ps(&opaque, 2 << 4, vec![target.clone()], true, false, false).1);
    // With marks off: early_depth stays false (unchanged).
    let (off_ps, early_off, _, atomics_off, wave_ops_off) =
        lower_ps(&opaque, EARLY_Z, vec![target.clone()], false, false, false);
    assert_eq!((early_off, off_ps.root_uavs.contains(&SLOT_SAMPLED), atomics_off, wave_ops_off), (false, false, 0, 0));

    // 2. Opaque PS with an unconditional-latch loop (`s_branch head` -> emits real `abort_block`
    // with `dx.op.discard`, no console discard): still restores Early-Z.
    let mut looped = ps_preamble();
    looped.extend_from_slice(&sample_lz(4, 8));
    let head = looped.len();
    looped.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0
    let exit_br = looped.len();
    looped.push(0); // s_cbranch_scc1 done
    looped.push(v_add_f32(4, 4, 4));
    let rel = (head as isize - (looped.len() as isize + 1)) as i16 as u16;
    looped.push(0xBF82_0000 | u32::from(rel)); // s_branch head (unconditional back-edge -> abort_block)
    let done_pc = looped.len();
    looped[exit_br] = 0xBF85_0000 | ((done_pc - exit_br - 1) as u32 & 0xFFFF);
    looped.extend_from_slice(&exp_mrt0_done);
    looped.push(0xBF81_0000);
    let (looped_ps, early, has_abort, atomics, wave_ops) =
        lower_ps(&looped, EARLY_Z, vec![target.clone()], true, false, false);
    assert!(has_abort, "unconditional back-edge loop must emit abort_block with dx.op.discard");
    assert_eq!((early, looped_ps.root_uavs.contains(&SLOT_SAMPLED), atomics, wave_ops), (true, true, 1, 1));

    // Both Early-Z-restored pixel shaders (opaque + looped with real abort_block discard) must
    // compile into real D3D12 graphics pipelines on hardware GPU and WARP.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        for (name, ps) in [("opaque", &opaque_ps), ("looped", &looped_ps)] {
            let vs = super::host::stub_vs(ps).expect("stub_vs");
            host.pipeline(&vs, ps)
                .unwrap_or_else(|e| panic!("{label} {name} graphics PSO failed: {e}"));
        }
    }

    // 3. PS with DB_SHADER_CONTROL kill/coverage/no-op/conservative-Z/ROV bits: must NOT force Early-Z.
    for bit in [1 << 6, 1 << 7, 1 << 9, 1 << 10, 1 << 13, 2 << 13, 3 << 13, 1 << 15] {
        assert!(
            !lower_ps(&opaque, EARLY_Z | bit, vec![target.clone()], true, false, false).1,
            "db_shader_control bit {bit:#x} must suppress forced Early-Z"
        );
    }

    // 4. PS with pixel_mask discard: must NOT force Early-Z.
    assert!(!lower_ps(&opaque, EARLY_Z, vec![target.clone()], true, true, false).1);

    // 5. PS exporting SV_Depth: must NOT force Early-Z.
    let mut with_depth = opaque[..opaque.len() - exp_mrt0_done.len() - 1].to_vec();
    with_depth.push(0x7E0C_02F0); // v_mov_b32 v6, 0.5
    with_depth.extend_from_slice(&[0xF800_0081, 0x0000_0006]); // exp mrtz, v6, off, off, off
    with_depth.extend_from_slice(&exp_mrt0_done);
    with_depth.push(0xBF81_0000);
    assert!(!lower_ps(&with_depth, EARLY_Z, vec![target.clone(), depth_out], true, false, false).1);

    // 6. PS with a real discard branch (LaneExit::End without done export): must NOT force Early-Z.
    let mut discarding = ps_preamble();
    discarding.extend_from_slice(&sample_lz(4, 8));
    discarding.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0
    let br = discarding.len();
    discarding.push(0);
    discarding.extend_from_slice(&exp_mrt0_done);
    discarding.push(0xBF81_0000);
    let kill_pc = discarding.len();
    discarding.push(0xBF81_0000); // s_endpgm without export -> real discard
    discarding[br] = 0xBF85_0000 | ((kill_pc - br - 1) as u32 & 0xFFFF);
    assert!(!lower_ps(&discarding, EARLY_Z, vec![target.clone()], true, false, false).1);

    // 7. PS writing its own UAV: must NOT force Early-Z.
    let mut with_uav = ps_preamble();
    with_uav.extend_from_slice(&s_load_x4_off(20, 2, 64));
    with_uav.extend_from_slice(&sample_lz(4, 8));
    with_uav.extend_from_slice(&buf_store);
    with_uav.extend_from_slice(&exp_mrt0_done);
    with_uav.push(0xBF81_0000);
    assert!(!lower_ps(&with_uav, EARLY_Z, vec![target.clone()], true, false, true).1);

    // 8. PS with a read-only descriptor-heap UAV (writes_uavs == false, has_heap_uav == true):
    // must NOT force Early-Z.
    let mut ro_uav = ps_preamble();
    ro_uav.extend_from_slice(&s_load_x4_off(20, 2, 64));
    ro_uav.extend_from_slice(&sample_lz(4, 8));
    ro_uav.extend_from_slice(&buf_load);
    ro_uav.push(v_add_f32(4, 4, 5));
    ro_uav.extend_from_slice(&exp_mrt0_done);
    ro_uav.push(0xBF81_0000);
    assert!(!lower_ps(&ro_uav, EARLY_Z, vec![target], true, false, true).1);
}
