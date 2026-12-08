//! Execute original Xbox traversal ISA with independently authored Gen9
//! structures and the same guest address directory as the runtime.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{MEMORY_FAULTS, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE, USER_VIEW_ADDRESS, validator};
use super::shader::MEMORY_PAGES;
use crate::dxbc::{Container, FourCC};
use crate::native::{RootType, native_programs};

const NODE_TRACE_CAPACITY: u32 = 16;
const NODE_TRACE_WORDS: u32 = 1 + NODE_TRACE_CAPACITY * 8;
const CALLBACK_TRACE_CAPACITY: u32 = 4;
const WATERFALL_WORDS: [[u32; 1]; 2] = [[0x1122_3344], [0xa5c3_9973]];
const GUEST_BASE: u32 = 0x0200_0000;

#[test]
#[ignore = "requires the archived Collision container in the external fixture directory"]
fn export_original_collision_software() {
    use super::wave_cfg::{self, Mode};

    let dir = std::path::PathBuf::from(std::env::var_os("XORCIST_GEN9_TRAVERSAL_FIXTURE")
        .expect("external Collision fixture directory"));
    let bytes = std::fs::read(dir.join("collision.gfx10")).expect("archived Collision container");
    let container = Container::parse(&bytes).expect("Collision container");
    let part = container.part(FourCC::DXIL).or_else(|| container.part(FourCC::ACCC)).expect("Xbox ISA");
    let programs = native_programs(part.data).expect("original Xbox program");
    let [native] = programs.as_slice() else { panic!("expected one original compute program") };
    let program = crate::ir::build(&native.code, native.wave64, native.vgprs).expect("Collision guest IR");
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("Windows DXIL validator");
    super::lower::audit::GEN9.set(std::env::var("XORCIST_GEN9_ADDRESS_AUDIT").is_ok_and(|value| value == "1"));
    for mode in [Mode::Native, Mode::PairedBaseline, Mode::PairedSelective] {
        let report = wave_cfg::emit(&container, native, &program, mode)
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        let mut shader = report.shader;
        // The standalone probe binds this root contract exactly.
        assert_eq!(shader.root_srvs, [SLOT_MEMORY, 255]);
        assert_eq!(shader.root_uavs, [SLOT_FAULTS]);
        let user: Vec<_> = shader.user_data.iter().map(|u| (u.index, u.slot, u.root, u.dword)).collect();
        assert_eq!(user, [
            (4, 0, RootType::Table, 0),
            (5, 1, RootType::Table, 0),
            (6, 2, RootType::Constants, 0),
            (10, 1, RootType::Other(USER_VIEW_ADDRESS), 24),
            (11, 1, RootType::Other(USER_VIEW_ADDRESS + 1), 24),
            (12, 0, RootType::Other(USER_MEMORY_BASE), 0),
        ]);
        assert_eq!(shader.ray_queries.lifted, [0, 0]);
        validator.validate(&mut shader.dxil).unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        std::fs::write(dir.join(format!("{mode:?}.dxil")), shader.dxil).expect("write fixture DXIL");
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}

/// Independent analytic trace for the fixed multilevel scene. Both instances
/// share the same two horizontal triangles. Their world-space hit regions are
/// disjoint, although the two instance boxes overlap.
fn check_multilevel_nodes(trace: &[u32]) {
    let invalid = u32::MAX;
    let miss = [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0];
    for (lane, row) in trace.chunks_exact(NODE_TRACE_WORDS as usize).enumerate() {
        let x = (lane as f32 + 0.5) / 32.0;
        let extent: f32 = if lane & 7 == 2 { 4.0 } else { 8.0 };
        let first = x < 1.75;
        let second = x > 1.0;
        let mut expected = Vec::new();
        let mut node = |offset: u32, kind: u32, output: [u32; 4]| {
            let pointer = ((GUEST_BASE + offset) >> 3) | kind;
            expected.extend([pointer, 0, extent.to_bits(), 0]);
            expected.extend(output);
        };
        let children = match (first, second) {
            (true, true) => [14, 30, invalid, invalid],
            (true, false) => [14, invalid, invalid, invalid],
            (false, true) => [30, invalid, invalid, invalid],
            (false, false) => [invalid; 4],
        };
        node(320, 5, children);
        for (visited, offset, local_x) in [(first, 64, x), (second, 192, (x - 1.5) / 2.0)] {
            if !visited { continue; }
            node(offset, 6, [invalid; 4]);
            node(576, 4, [24, if extent > 4.0 { 32 } else { invalid }, invalid, invalid]);
            for (offset, t) in [(704, 2.0f32), (768, 4.0)] {
                if t >= extent { continue; }
                // At y=0 the triangle covers -.25 < x < .75. Its raw
                // output uses a denominator of -4 and barycentric J=.5.
                let result = if local_x < 0.75 {
                    [(-4.0 * t).to_bits(), (-4.0f32).to_bits(), (-2.0 * (local_x + 0.25)).to_bits(), (-2.0f32).to_bits()]
                } else {
                    miss
                };
                node(offset, 0, result);
            }
        }
        assert_eq!(row[0] as usize * 8, expected.len(), "lane {lane}: node count");
        assert_eq!(&row[1..1 + expected.len()], &expected, "lane {lane}: raw node trace");
    }
}

#[test]
#[ignore = "requires synthetic fixtures generated by the installed original Gen9 reference tooling"]
fn original_gen9_traversal_executes_over_guest_memory() {
    let path = std::env::var_os("XORCIST_GEN9_TRAVERSAL_FIXTURE")
        .expect("prepare an original SDK fixture with scripts/dxr-probe/run-gen9.ps1");
    let dir = std::path::PathBuf::from(path);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dxil_only = std::env::var("XORCIST_GEN9_DXIL_ONLY").is_ok_and(|value| value == "1");
    let export_signature = std::env::var_os("VICTORY_D3D12_ROOT_SIGNATURE").is_some();
    let host = (!dxil_only || export_signature).then(|| Host::new(false).expect("hardware D3D12 device"));
    let audit = std::env::var("XORCIST_GEN9_ADDRESS_AUDIT").is_ok_and(|value| value == "1");
    let cut = std::env::var("XORCIST_GEN9_CUT").ok().map(|value| value.parse::<u32>().expect("cut block"));
    assert!(!audit || cut.is_none());
    super::lower::audit::CUT.set(cut.is_some());
    let bad_descriptor = std::env::var("XORCIST_GEN9_AUDIT_BAD_DESCRIPTOR").is_ok_and(|value| value == "1");
    assert!(!bad_descriptor || audit);
    let width: u32 = std::env::var("XORCIST_GEN9_HOST_WAVE").unwrap_or_else(|_| "64".to_owned())
        .parse().expect("physical wave width");
    assert!(matches!(width, 32 | 64));
    let selective = std::env::var("XORCIST_GEN9_PAIRED_SELECTIVE").is_ok_and(|value| value == "1");
    assert!(!selective || width == 32, "selective exchange requires paired Wave32");
    super::lower::TEST_HOST_WAVE.set(Some(width));
    let page = (GUEST_BASE >> 16) as usize;
    // The raw root SRV has no descriptor bounds. The lowerer clamps to the
    // runtime's complete directory, including its unmapped sentinel page.
    // A compact fixture violates that contract when an inactive lane has a
    // stale address or an active ray observes an unmapped guest page.
    let mut directory = vec![0u32; MEMORY_PAGES as usize * 2];
    directory[page * 2] = if bad_descriptor { !super::shader::MEMORY_READ_ONLY } else { 1 };
    if let Some(cut) = cut { directory[super::lower::audit::CUT_INPUT as usize / 4] = cut; }
    let suite = std::env::var("XORCIST_GEN9_TRAVERSAL_SCENE").ok().filter(|v| !v.is_empty());
    let scenes = suite.as_deref().map_or_else(|| vec!["leaf", "offline", "box32", "box16", "instances"], |scene| vec![scene]);
    let only = std::env::var("XORCIST_GEN9_TRAVERSAL_VARIANT").ok().filter(|v| !v.is_empty());
    let samples: usize = std::env::var("XORCIST_GEN9_SAMPLES").map_or(Ok(1), |value| value.parse()).expect("sample count");
    let iterations = std::env::var("XORCIST_GEN9_ITERATIONS").is_ok_and(|value| value == "1");
    let node_trace = std::env::var("XORCIST_GEN9_NODE_TRACE").is_ok_and(|value| value == "1");
    let callback_trace = std::env::var("XORCIST_GEN9_CALLBACK_TRACE").is_ok_and(|value| value == "1");
    let waterfall_trace = std::env::var("XORCIST_GEN9_WATERFALL_TRACE").is_ok_and(|value| value == "1");
    let nested_trace = std::env::var("XORCIST_GEN9_NESTED_TRACE").is_ok_and(|value| value == "1");
    super::lower::audit::GEN9.set(audit);
    super::lower::audit::NESTED.set(nested_trace);
    let callback_event_words = 6 + u32::from(waterfall_trace) + 2 * u32::from(nested_trace);
    let callback_words = 3 + CALLBACK_TRACE_CAPACITY * callback_event_words;
    assert!(u8::from(iterations) + u8::from(node_trace) + u8::from(callback_trace) <= 1);
    assert!(!callback_trace || only.as_deref() == Some("long"));
    assert!(!waterfall_trace || callback_trace);
    assert!(!nested_trace || (waterfall_trace && suite.as_deref() == Some("multilevel")));
    assert!((1..=200).contains(&samples));
    let variants = [("short", 64), ("short32", 32), ("long", 64), ("ht", 32), ("nomultibox", 32)];
    assert!(only.as_deref().is_none_or(|name| variants.iter().any(|&(variant, _)| variant == name)));
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("Windows DXIL validator");
    let mut failures = Vec::new();

    for (variant, lanes) in variants {
        if variant == "nomultibox" && only.is_none() { continue; }
        if only.as_deref().is_some_and(|name| name != variant) { continue; }
        let variant = if suite.as_deref() == Some("edge") { format!("{variant}-edge") } else { variant.to_owned() };
        let container = std::fs::read(dir.join(format!("{variant}.cso"))).expect("original Xbox container");
        let translated = if width == 32 && lanes == 64 {
            let container = Container::parse(&container).expect("Xbox DXBC container");
            let part = container.part(FourCC::DXIL).expect("NewBE DXIL/ISA part");
            let programs = native_programs(part.data).expect("original Xbox program");
            assert_eq!(programs.len(), 1);
            let native = &programs[0];
            let mode = if selective { super::wave_cfg::Mode::PairedSelective } else { super::wave_cfg::Mode::PairedBaseline };
            crate::ir::build(&native.code, native.wave64, native.vgprs).and_then(|ir| {
                super::wave_cfg::emit(&container, native, &ir, mode)
                    .map(|report| report.shader)
            })
        } else {
            super::translate(&container)
        };
        let shader = match translated {
            Ok(shader) => shader,
            Err(error) => {
                eprintln!("{variant}: {error}");
                failures.push(variant);
                continue;
            }
        };
        validator.validate(&mut shader.dxil.clone()).expect("validate translated software traversal");
        std::fs::write(dir.join(format!("{variant}.dxil")), &shader.dxil).expect("save translated DXIL");
        if dxil_only {
            if let Some(host) = &host {
                use windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY_ALL;
                let _ = host.root_signature_for(&[(&shader, D3D12_SHADER_VISIBILITY_ALL)]).expect("root signature diagnostics");
            }
            eprintln!("{variant}: DXIL diagnostics only, no execution requested");
            continue;
        }
        let host = host.as_ref().expect("GPU execution requested");
        let (root, pso) = host.compute_pipeline(&shader).expect("software pipeline");
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            constants[u.index as usize] = match (u.root, u.dword) {
                // The translated user-data ABI takes the table base in bytes.
                (RootType::Table, 0) => 32,
                (RootType::Other(USER_VIEW_ADDRESS), 0) => (page << 16) as u32,
                (RootType::Other(kind), 0) if kind == USER_VIEW_ADDRESS + 1 => 0,
                (RootType::Other(USER_MEMORY_BASE), 0) => 0,
                _ => panic!("unbound user data: {u:?}"),
            };
        }
        let mut slots: Vec<_> = shader.root_srvs.iter().map(|&s| (s, true))
            .chain(shader.root_uavs.iter().map(|&s| (s, false))).collect();
        slots.sort_unstable();
        for &name in &scenes {
            let mut roots = vec![(0, Root::Constants(constants.clone()))];
            for (i, &binding) in slots.iter().enumerate() {
                let argument = match binding {
                    (SLOT_MEMORY, true) => Root::View { srv: true, data: directory.clone() },
                    (SLOT_FAULTS, false) => Root::Uav(vec![0; MEMORY_FAULTS as usize
                        + usize::from(audit) * super::lower::audit::WORDS + usize::from(cut.is_some())]),
                    _ => panic!("unbound view: {binding:?}"),
                };
                roots.push((i as u32 + 1, argument));
            }
            let scene = words(&std::fs::read(dir.join(format!("{name}.bvh"))).expect("scene"));
            let expected = words(&std::fs::read(dir.join(format!("{name}.oracle"))).expect("CPU ShortStack rows"));
            let null = vec![0; scene.len()];
            let result_words = lanes * (16 + u32::from(iterations) + NODE_TRACE_WORDS * u32::from(node_trace)
                + callback_words * u32::from(callback_trace));
            let mut views = vec![View::RawUavInput(&null), View::RawUavInput(&scene), View::RawUav(result_words)];
            if waterfall_trace {
                views.extend(WATERFALL_WORDS.iter().map(|data| View::Buffer { data, stride: Stride::Raw }));
            }
            let dispatch = Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] };
            let out = host.dispatch(&root, &pso, &dispatch)
                .unwrap_or_else(|e| panic!("{variant}/{name}: dispatch: {e}"));
            assert_eq!(out.len(), 2);
            let (got, faults) = (&out[0], &out[1]);
            for (label, data) in [("readback", got), ("faults", faults)] {
                std::fs::write(dir.join(format!("{variant}-{name}.{label}")),
                               data.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).expect("record readback");
            }
            if let Some(cut) = cut.filter(|&value| value != 0) {
                let reached = faults[super::lower::audit::CUT_OUTPUT as usize / 4];
                assert_eq!(reached, cut, "shader completed without reaching the checkpoint");
                eprintln!("{variant}/{name}: stopped at checkpoint {reached}");
                continue;
            }
            if audit {
                let record = &faults[MEMORY_FAULTS as usize..];
                if record[0] != 0 {
                    let [kind, pc, lane, exec, depth, lo, hi, descriptor, start] = record else { unreachable!() };
                    panic!("{variant}/{name}: address audit violation kind={kind} PC={pc:#x} lane={lane} EXEC-bit={exec} query-depth={depth:#x} address={hi:08x}{lo:08x} descriptor-or-LDS-limit={descriptor:#x} backing-start={start:#x}");
                }
                eprintln!("{variant}/{name}: address audit recorded no violation");
            }
            assert_eq!(got.len(), result_words as usize);
            assert_eq!(expected.len(), 64 * 16);
            let (got, counts) = got.split_at(lanes as usize * 16);
            if iterations {
                assert!(counts.iter().any(|&count| count > 0), "no SDK iteration counts observed");
                std::fs::write(dir.join(format!("{variant}-{name}.iterations")),
                               counts.iter().map(|count| format!("{count}\n")).collect::<String>()).expect("record iterations");
            }
            if node_trace {
                std::fs::write(dir.join(format!("{variant}-{name}.nodes")),
                               counts.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).expect("record node trace");
                let mut traces = counts.chunks_exact(NODE_TRACE_WORDS as usize);
                assert!(traces.clone().any(|trace| trace[0] > 0), "no node tests observed");
                assert!(traces.all(|trace| trace[0] <= NODE_TRACE_CAPACITY), "node trace overflow");
                if variant == "long" && name == "multilevel" { check_multilevel_nodes(counts); }
            }
            if callback_trace {
                std::fs::write(dir.join(format!("{variant}-{name}.callbacks")),
                               counts.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).expect("record callback trace");
                let mut logical_lanes = 0u64;
                let mut orders = [0u64; CALLBACK_TRACE_CAPACITY as usize];
                let mut calls = [0usize; CALLBACK_TRACE_CAPACITY as usize];
                let mut live_outer_stacks = 0;
                for (lane, row) in counts.chunks_exact(callback_words as usize).enumerate() {
                    let [count, logical, terminal, events @ ..] = row else { unreachable!() };
                    assert_eq!(*count, expected[lane * 16], "lane {lane}: callback count");
                    assert!(*count <= CALLBACK_TRACE_CAPACITY, "callback trace overflow");
                    assert!(*logical < 64);
                    let own = 1u64 << logical;
                    assert_eq!(logical_lanes & own, 0, "duplicate logical lane {logical}");
                    logical_lanes |= own;
                    let stack_slot = |pointer: u32| (pointer >> 2) & 63;
                    assert_eq!(stack_slot(*terminal), *logical, "lane {lane}: terminal stack slot");
                    for (i, event) in events.chunks_exact(callback_event_words as usize).take(*count as usize).enumerate() {
                        let exec = u64::from(event[0]) | (u64::from(event[1]) << 32);
                        assert_ne!(exec & own, 0, "lane {lane}: callback EXEC");
                        assert_eq!(stack_slot(event[2]), *logical, "lane {lane}: callback stack slot");
                        assert_eq!(event[3], expected[lane * 16 + 4 + i], "lane {lane}: callback primitive");
                        assert_eq!(event[4], exec.trailing_zeros(), "lane {lane}: first active lane");
                        assert!(event[5] < 64, "lane {lane}: atomic return outside its possible range");
                        let order = 1u64 << event[5];
                        assert_eq!(orders[i] & order, 0, "callback {i}: duplicate atomic return");
                        orders[i] |= order;
                        calls[i] += 1;
                        if waterfall_trace {
                            assert_eq!(event[6], WATERFALL_WORDS[(lane ^ i) & 1][0], "lane {lane}: callback resource");
                        }
                        if nested_trace {
                            // The nested ray is lane 4's ray from the independent CPU oracle.
                            let inner = &expected[4 * 16..5 * 16];
                            assert_eq!(inner[1], 1, "nested reference must commit a hit");
                            assert_eq!(event[7], inner[13] | (inner[0] << 16), "lane {lane}: nested hit and callback count");
                            assert_eq!(event[8], inner[12], "lane {lane}: nested committed T");
                            live_outer_stacks += u32::from(event[2] & 0xff00 != 0);
                        }
                    }
                }
                assert_eq!(logical_lanes, u64::MAX);
                if nested_trace {
                    assert!(live_outer_stacks > 0, "nested callbacks must exercise live outer stack entries");
                    eprintln!("nested traversal preserved {live_outer_stacks} live outer stacks");
                }
                for (i, count) in calls.into_iter().enumerate() {
                    let expected_order = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
                    assert_eq!(orders[i], expected_order, "callback {i}: all returned LDS values must be present");
                }
            }
            let differences: Vec<_> = got.chunks_exact(16).zip(expected.chunks_exact(16)).enumerate()
                .filter(|(_, (a, b))| a != b).collect();
            let fault_count = faults.iter().filter(|&&page| page != 0).count();
            eprintln!("{variant}/{name}: {}/{} matching lanes, {fault_count} fault entries", lanes as usize - differences.len(), lanes);
            for (lane, (got, want)) in differences.iter().take(2) {
                eprintln!("  lane {lane}: got {got:08x?}; CPU {want:08x?}");
            }
            if !differences.is_empty() || fault_count != 0 {
                failures.push(format!("{variant}/{name}"));
            } else if samples > 1 {
                let mut times = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let (mut timed, timing) = host.dispatch_timed(&root, &pso, &dispatch).expect("timed dispatch");
                    if callback_trace {
                        // The hardware can assign atomic returns to lanes in a different
                        // order on each dispatch. Check the whole permutation per callback
                        // before comparing the rest of the trace bit for bit.
                        let rows = timed[0][lanes as usize * 16..].chunks_exact_mut(callback_words as usize);
                        let mut timed_orders = [0u64; CALLBACK_TRACE_CAPACITY as usize];
                        let mut expected_orders = [0u64; CALLBACK_TRACE_CAPACITY as usize];
                        for (row, reference) in rows.zip(counts.chunks_exact(callback_words as usize)) {
                            assert_eq!(row[0], reference[0], "timed callback count");
                            for callback in 0..row[0] as usize {
                                let atomic = 3 + callback * callback_event_words as usize + 5;
                                let bit = 1u64.checked_shl(row[atomic]).expect("timed LDS atomic return");
                                assert_eq!(timed_orders[callback] & bit, 0, "duplicate timed LDS atomic return");
                                timed_orders[callback] |= bit;
                                expected_orders[callback] |= 1u64 << reference[atomic];
                                row[atomic] = reference[atomic];
                            }
                        }
                        assert_eq!(timed_orders, expected_orders, "timed LDS atomic return set");
                    }
                    assert_eq!(timed, out, "{variant}/{name}: timed readback changed");
                    times.push(timing.gpu.as_nanos());
                }
                std::fs::write(dir.join(format!("{variant}-{name}.times")),
                               times.iter().map(|ns| format!("{ns}\n")).collect::<String>()).expect("record GPU nanoseconds");
            }
        }
    }
    assert!(failures.is_empty(), "CPU differentials failed: {failures:?}");
}
