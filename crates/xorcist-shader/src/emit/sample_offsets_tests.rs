//! Packed texel offsets of synthetic 3D samples, on WARP and the host GPU.
//! RDNA 2 ISA section 8.2.5 places signed six-bit X/Y/Z offsets in one
//! whole VGPR, including when the following coordinates use A16. These
//! cases stay in DXIL SM 6.6's immediate-offset range (-8 through 7);
//! programmable offsets and the wider console range are not tested here.

use super::host::{Dispatch, Host, Root, View};
use super::intersect_tests::build_compute_shader;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

const SIZE: u32 = 16;
const BASE: i32 = 8;

// The last case sets every bit outside the three six-bit fields. They
// must not affect either the sign or the value of a component.
const CASES: [([i32; 3], u32); 8] = [
    ([0, 0, 0], 0),
    ([0, 0, 1], 0),
    ([0, 0, -1], 0),
    ([0, 0, -8], 0),
    ([0, 0, 7], 0),
    ([-2, 3, -4], 0),
    ([7, -8, 2], 0),
    ([-2, 3, -4], 0xFFC0_C0C0),
];

fn program(a16: bool) -> NativeProgram {
    let mut words = vec![
        0xBE81_0380, // s_mov_b32 s1, 0: table address's upper half
        0xF40C_0400,
        0xFA00_0000, // s_load_dwordx8 s[16:23], s[0:1], 0: 3D SRV
        0xF408_0300,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[0:1], 32: raw output UAV
        0x7E1E_0280, // v_mov_b32 v15, 0: output byte offset
    ];
    // Point filtering and clamp on all three axes. The sole mip is level 0.
    for (k, word) in [0x92u32, 0, 0, 0].into_iter().enumerate() {
        words.extend([0xBE98_03FF + ((k as u32) << 16), word]);
    }
    for (i, (offset, reserved)) in CASES.iter().enumerate() {
        let mut packed = *reserved;
        for (axis, component) in offset.iter().enumerate() {
            packed |= (*component as u32 & 0x3F) << (axis * 8);
        }
        // v0 is a whole offset word, even with A16 coordinates.
        words.extend([0x7E00_02FF, packed]);
        let coordinates = if a16 {
            // (8.5 / 16) is exactly 0x3840 in f16. X/Y share v1;
            // Z is v2's low half. The unused high half must be ignored.
            vec![0x3840_3840, 0xFFFF_3840]
        } else {
            vec![((BASE as f32 + 0.5) / SIZE as f32).to_bits(); 3]
        };
        for (reg, coordinate) in coordinates.into_iter().enumerate() {
            words.extend([0x7E00_02FF | ((reg as u32 + 1) << 17), coordinate]);
        }
        // image_sample_lz_o (opcode 0x37), dim 3D (2), dmask XYZW:
        // offset v0 then coordinates, SRV s16, sampler s24, result v10-v13.
        words.extend([
            0xF000_0F10 | (0x37 << 18),
            0x00C4_0A00 | (u32::from(a16) << 30),
        ]);
        for channel in 0..4u32 {
            // buffer_store_dword v10+channel, v15, s[12:15], 0 offen
            words.extend([
                0xE070_1000 | ((i as u32 * 4 + channel) * 4),
                0x8003_000F | ((10 + channel) << 8),
            ]);
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: [(ResourceType::Srv, 0, 8), (ResourceType::Uav, 8, 4)]
            .map(|(kind, at, dwords)| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: at,
                lower_bound: 0,
                stride: 0,
                dwords,
                user_data: 0,
                slot: 0,
            })
            .to_vec(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    }
}

#[test]
fn volume_samples_apply_all_three_packed_offsets() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let texels: Vec<[f32; 4]> = (0..SIZE * SIZE * SIZE)
        .map(|i| [(i % SIZE) as f32, (i / SIZE % SIZE) as f32, (i / (SIZE * SIZE)) as f32, 1.0])
        .collect();
    let shaders: Vec<_> = [false, true]
        .into_iter()
        .map(|a16| {
            let mut shader = build_compute_shader(&program(a16)).expect("sample offsets translate").0;
            shader.static_samplers = shader.samplers.iter().map(|&words| super::StaticSampler::from_words(words)).collect();
            assert_eq!(shader.static_samplers.len(), 1);
            assert_eq!(shader.static_samplers[0].filter, 0);
            assert_eq!(shader.static_samplers[0].address, [3; 3]);
            (a16, shader)
        })
        .collect();
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        for (a16, shader) in &shaders {
            let (root, pso) = host.compute_pipeline(shader).unwrap();
            let out = host.dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords() as usize]))],
                views: &[
                    View::Texture3D(SIZE, SIZE, SIZE, &texels),
                    View::RawUav(4 * CASES.len() as u32),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            }).unwrap();
            let got: Vec<f32> = out[0].iter().copied().map(f32::from_bits).collect();
            for (i, (offset, reserved)) in CASES.iter().enumerate() {
                let [x, y, z] = offset.map(|component| (BASE + component) as f32);
                assert_eq!(&got[i * 4..i * 4 + 4], &[x, y, z, 1.0], "{name}, a16={a16}, offset={offset:?}, reserved={reserved:#x}");
            }
            eprintln!("{name}, a16={a16}: {} volume samples matched", CASES.len());
        }
    }
}

/// A point-filtered immediate sampler with Gen9 clamp-to-border on U and V.
/// Compare explicit-LOD Gather with the hardware level-zero Gather at LOD 0.
fn border_gather_program(border: u32) -> NativeProgram {
    let mut words = vec![
        0xBE81_0380, // high half of the title table address
        0xF40C_0400, 0xFA00_0000, // Texture2D SRV into s[16:23]
        0xF408_0300, 0xFA00_0020, // output buffer UAV into s[12:15]
        0x7E1E_0280, // zero byte base for the output
    ];
    for (k, word) in [0x36, 0, 0, border << 30].into_iter().enumerate() {
        words.extend([0xBE98_03FF + ((k as u32) << 16), word]);
    }
    for (case, (u, v, offset)) in [(0.0f32, 0.5f32, None), (0.0, 0.5, Some(1)), (1.0, 1.0, None)].into_iter().enumerate() {
        if let Some(offset) = offset { words.extend([0x7E00_02FF, offset]); }
        words.extend([0x7E02_02FF, u.to_bits(), 0x7E04_02FF, v.to_bits(), 0x7E06_0280]);
        for (channel, dmask) in [1u32, 8].into_iter().enumerate() {
            let ops = if offset.is_some() { [0x54, 0x57] } else { [0x44, 0x47] };
            for (reference, op) in ops.into_iter().enumerate() {
                words.extend([
                    0xF000_0008 | (op << 18) | (dmask << 8),
                    0x00C4_0A00 | u32::from(offset.is_none()),
                ]);
                for tap in 0..4u32 {
                    let byte = ((case * 16 + channel * 8 + reference * 4) as u32 + tap) * 4;
                    words.extend([0xE070_1000 | byte, 0x8003_000F | ((10 + tap) << 8)]);
                }
            }
        }
    }
    words.push(0xBF81_0000);
    NativeProgram { code: words.into_iter().flat_map(u32::to_le_bytes).collect(), ..program(false) }
}

#[test]
fn explicit_lod_gather_keeps_border_taps_and_texel_offsets() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let texels = [[10.0, 0.0, 0.0, 20.0], [11.0, 0.0, 0.0, 21.0], [12.0, 0.0, 0.0, 22.0], [13.0, 0.0, 0.0, 23.0]];
    for (adapter, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {adapter} device; skipped");
            continue;
        };
        for border in 0..3 {
            let (mut shader, _) = build_compute_shader(&border_gather_program(border)).expect("explicit Gather translates");
            shader.static_samplers = shader.samplers.iter().map(|&words| super::StaticSampler::from_words(words)).collect();
            assert_eq!(shader.static_samplers[0].address[..2], [4, 4]);
            let (root, pso) = host.compute_pipeline(&shader).unwrap();
            let output = host.dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords() as usize]))],
                views: &[View::Texture(2, 2, &texels), View::RawUav(48)],
                samplers: &[],
                groups: [1, 1, 1],
            }).unwrap();
            let footprint = [[None, Some(2), Some(0), None], [Some(2), Some(3), Some(1), Some(0)], [None, None, None, Some(3)]];
            for (case, taps) in footprint.into_iter().enumerate() {
                for (channel, component) in [0, 3].into_iter().enumerate() {
                    let colour = if border == 2 || border == 1 && component == 3 { 1.0 } else { 0.0 };
                    let expected = taps.map(|tap| tap.map_or(colour, |i| texels[i][component]).to_bits());
                    let begin = case * 16 + channel * 8;
                    assert_eq!(&output[0][begin + 4..begin + 8], &expected, "{adapter}, hardware Gather, border={border}, case={case}, component={component}");
                    assert_eq!(&output[0][begin..begin + 4], &expected, "{adapter}, explicit Gather, border={border}, case={case}, component={component}");
                }
            }
        }
        eprintln!("{adapter}: explicit and hardware Gather matched all 72 border taps");
    }
}
