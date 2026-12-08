use super::*;
use crate::replay::queue_trace::Event;
use crate::replay::wire::{Blob, Heap, List, Pipeline, Resource, Submit, Wire};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UINT, DXGI_SAMPLE_DESC};

fn root(immutable: bool) -> Result<Blob> {
    let parameter = |kind, register| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 {
            ShaderRegister: register, ..Default::default()
        } },
    };
    let mut parameters = [
        parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 0), parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        parameter(D3D12_ROOT_PARAMETER_TYPE_UAV, 0), parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
    ];
    if immutable {
        parameters[0] = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS {
                Num32BitValues: crate::gpudetile::CONSTANTS as u32, ..Default::default()
            } },
        };
        parameters[1] = parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 0);
        parameters[3] = parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 1);
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
            NumParameters: parameters.len() as u32, pParameters: parameters.as_ptr(), ..Default::default()
        } },
    };
    let mut blob = None;
    // SAFETY: all descriptor pointers remain live while the CPU serializes the signature.
    unsafe {
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.context("missing serialized test root")?;
        Ok(Blob(std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()).to_vec()))
    }
}

fn workload() -> Result<(Frame, Trace, Vec<Cmd>)> {
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0;
    let copy_dst = D3D12_RESOURCE_STATE_COPY_DEST.0;
    let resource = |id, kind, desc, late| Resource {
        id, place: Place::Committed { props: gpu::from_props(&D3D12_HEAP_PROPERTIES {
            Type: kind, ..Default::default()
        }), flags: 0 }, desc, made_in: 0, clear: None, state: vec![0], idle: false, late, name: String::new(),
    };
    let transition = |res, sub, before, after| Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res, sub, before, after }] };
    let view = |param, kind, res| Cmd::RootView { graphics: false, kind, param, va: Va::At { res, offset: 0 } };
    let commands = vec![
        transition(4, 0, 0, copy_dst),
        Cmd::SetPredication { res: 1, offset: 24, op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO.0 },
        transition(2, ALL, 0, uav),
        Cmd::RootSignature { graphics: false, root: 21 },
        Cmd::Pipeline { pso: 23 },
        view(0, slot::SRV, 3), view(1, slot::SRV, 3), view(2, slot::UAV, 2), view(3, slot::SRV, 1),
        Cmd::Dispatch { groups: [1, 1, 1] },
        transition(2, ALL, uav, 0),
        Cmd::CopyTexture { dst: Loc::Sub { res: 4, sub: 0 }, at: [0; 3],
            src: Loc::Placed { res: 2, offset: 0, format: DXGI_FORMAT_R8G8B8A8_UINT.0,
                size: [64, 1, 1], pitch: 256 }, part: None },
        Cmd::SetPredication { res: NONE, offset: 0, op: D3D12_PREDICATION_OP_EQUAL_ZERO.0 },
        transition(4, 0, copy_dst, 0),
    ];
    let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE.0;
    let frame = Frame {
        adapter: "predicated detile preflight".into(), vendor: 0, device: 0,
        notes: vec![], heaps: vec![], query_heaps: vec![], descriptor_heaps: vec![], signatures: vec![],
        resources: vec![
            resource(1, D3D12_HEAP_TYPE_UPLOAD, gpu::from_desc(&gpu::buffer_desc(32, D3D12_RESOURCE_FLAG_NONE)), true),
            resource(2, D3D12_HEAP_TYPE_DEFAULT, gpu::from_desc(&gpu::buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)), true),
            resource(3, D3D12_HEAP_TYPE_DEFAULT, gpu::from_desc(&gpu::buffer_desc(256, D3D12_RESOURCE_FLAG_NONE)), false),
            resource(4, D3D12_HEAP_TYPE_DEFAULT, gpu::from_desc(&D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 1, DepthOrArraySize: 1,
                MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            }), true),
        ],
        roots: vec![(21, root(false)?)], codes: vec![Code { at: 0, len: 1, hash: *blake3::hash(&[0]).as_bytes() }],
        pipelines: vec![Pipeline { id: 23, name: String::new(), parts: vec![Part::Root { root: 21 },
            Part::Code { kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0, blob: 0 }] }],
        lists: vec![List { kind, commands: pack(&commands) }],
        submits: (0..3).map(|_| Submit { frame: 0, lists: vec![0], deltas: vec![], views: vec![] }).collect(),
        contents: vec![Content { res: 3, first: 0, count: 0, len: 256, file: ZERO }],
        presents: vec![],
    };
    let trace = Trace {
        events: (0..3).map(|batch| Event { queue: 4, kind, op: Op::Execute { batch: Some(batch), lists: 1 } }).collect(),
        detile_metadata: (0..3).map(|batch| {
            let mut bytes = vec![0; 32];
            bytes[16] = 125;
            bytes[24] = u8::from(batch == 1);
            (batch, 1, bytes)
        }).collect(),
        detile_scratch: vec![2],
        ..Trace::default()
    };
    Ok((frame, trace, commands))
}

fn pack(commands: &[Cmd]) -> Blob {
    let mut out = Vec::new();
    for cmd in commands { cmd.put(&mut out); }
    Blob(out)
}

#[test]
fn immutable_placed_layout_requires_exact_payload_and_original_pipeline() -> Result<()> {
    let (mut frame, mut trace, mut commands) = workload()?;
    trace.detile_metadata.clear();
    trace.detile_scratch.clear();
    trace.layout_scratch.push((2, 1, false));
    frame.resources[1].desc.alignment = 65536;
    let layout = &mut frame.resources[0];
    layout.place = Place::Placed { heap: 13, offset: 0 };
    layout.made_in = D3D12_RESOURCE_STATE_GENERIC_READ.0;
    layout.state = vec![layout.made_in as u32];
    layout.desc.alignment = 65536;
    frame.heaps.push(Heap { id: 13, size: 65536, alignment: 0,
        flags: (D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT).0,
        props: gpu::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }) });
    let payload = [0x5a; 32];
    frame.contents.push(Content { res: 1, first: 0, count: 1, len: payload.len() as u64, file: 0 });
    trace.immutable_layouts.push((1, 23, *blake3::hash(&payload).as_bytes()));
    frame.roots[0].1 = root(true)?;
    commands.retain(|cmd| !matches!(cmd, Cmd::SetPredication { .. }));
    let parameters = commands.iter().position(|cmd| matches!(cmd, Cmd::RootView { param: 0, .. })).unwrap();
    let mut job = vec![0; crate::gpudetile::CONSTANTS];
    job[1..5].copy_from_slice(&[4, 64, 1, 1]);
    job[17] = 256;
    job[19] = 64;
    commands[parameters] = Cmd::Constants { graphics: false, param: 0, offset: 0, values: job };
    frame.lists[0].commands = pack(&commands);
    let directory = tempfile::tempdir()?;
    trace.write(directory.path())?;
    assert_eq!(Trace::read(directory.path())?, trace);
    std::fs::write(directory.path().join("shaders.bin"), [0])?;
    let file = directory.path().join("contents.bin");
    std::fs::write(&file, payload)?;
    validate_archive_at(&frame, &trace, directory.path())?;
    std::fs::write(file, [0; 32])?;
    assert!(validate_archive_at(&frame, &trace, directory.path()).unwrap_err().to_string().contains("digest mismatch"));
    trace.immutable_layouts[0].1 = 24;
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("requires its recorded direct detile dispatch"));
    trace.immutable_layouts[0].1 = 23;
    let dispatch = commands.iter().position(|cmd| matches!(cmd, Cmd::Dispatch { .. })).unwrap();
    let original = commands.remove(dispatch);
    frame.lists[0].commands = pack(&commands);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("reads detile scratch rows before their dispatch"));
    commands.insert(dispatch, Cmd::Dispatch { groups: [1, 1, 0] });
    frame.lists[0].commands = pack(&commands);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("does not cover its linear scratch rows"));
    commands[dispatch] = original;
    frame.lists[0].commands = pack(&commands);
    frame.heaps[0].flags |= D3D12_HEAP_FLAG_SHARED.0;
    assert!(validate_archive(&frame, &trace).unwrap_err().to_string().contains("invalid immutable detile layout UPLOAD"));

    frame.heaps[0].flags &= !D3D12_HEAP_FLAG_SHARED.0;
    trace.layout_scratch[0].2 = true;
    frame.resources[2].desc.flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
    frame.resources[3].late = false;
    frame.contents.push(Content { res: 4, first: 0, count: 1, len: 256, file: ZERO });
    let transition = |res, sub, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES|
        Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res, sub, before: before.0, after: after.0 }] };
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let common = D3D12_RESOURCE_STATE_COMMON;
    let mut retile = vec![transition(4, 0, common, source), transition(2, ALL, common, dest),
        Cmd::CopyTexture { dst: Loc::Placed { res: 2, offset: 0, format: DXGI_FORMAT_R8G8B8A8_UINT.0,
            size: [64, 1, 1], pitch: 256 }, at: [0; 3], src: Loc::Sub { res: 4, sub: 0 }, part: None },
        transition(2, ALL, dest, srv)];
    retile.extend(commands[parameters - 2..=dispatch].iter().cloned().map(|cmd| match cmd {
        Cmd::RootView { graphics, kind, param: param @ (1 | 2), .. } =>
            Cmd::RootView { graphics, kind, param, va: Va::At { res: param + 1, offset: 0 } },
        other => other,
    }));
    retile.extend([transition(2, ALL, srv, common), transition(4, 0, source, common)]);
    frame.lists[0].commands = pack(&retile);
    validate_archive(&frame, &trace)?;
    retile.remove(2);
    frame.lists[0].commands = pack(&retile);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("retile reads linear scratch rows before their texture copy"));
    Ok(())
}

#[test]
fn preflight_accepts_sparse_host_raw_twin_heaps_and_checks_runs() -> Result<()> {
    use crate::descriptor::host::HOST_VIEW_HEAP_BOUND;
    use crate::replay::wire::{DescriptorHeap, Slot};

    let (mut frame, trace, _) = workload()?;
    frame.descriptor_heaps.push(DescriptorHeap {
        id: 8, kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0, count: HOST_VIEW_HEAP_BOUND,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0,
        runs: vec![(HOST_VIEW_HEAP_BOUND - 1, 1, Slot::EMPTY)],
    });
    validate_archive(&frame, &trace)?;
    frame.descriptor_heaps[0].count += 1;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("invalid shader-visible heap 8"));
    frame.descriptor_heaps[0].count = HOST_VIEW_HEAP_BOUND;
    frame.descriptor_heaps[0].runs[0].1 = 2;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("descriptor run exceeds its heap"));
    Ok(())
}

#[test]
fn cached_detile_preflight_requires_an_initialized_private_footprint() -> Result<()> {
    let (mut frame, mut trace, mut commands) = workload()?;
    frame.roots[0].1 = root(true)?;
    let code = crate::gpudetile::cached_shader_fixture()?;
    frame.codes[0] = Code { at: 0, len: code.len() as u64, hash: *blake3::hash(&code).as_bytes() };
    trace.detile_textures.push(4);
    commands.retain(|cmd| !matches!(cmd, Cmd::SetPredication { .. } | Cmd::RootView { param: 0, .. }));
    let dispatch = commands.iter().position(|cmd| matches!(cmd, Cmd::Dispatch { .. })).context("detile fixture dispatch")?;
    let values = [1, 4, 64, 1, 1, 0, 1, 256, 0, 64, 0, 0, 0, 0, 0, 0, 0, 256, 256, 64, 16, 32, 24, 0];
    commands.insert(dispatch, Cmd::Constants { graphics: false, param: 0, offset: 0, values: values.to_vec() });
    frame.lists[0].commands = pack(&commands);

    let archive = tempfile::tempdir()?;
    std::fs::write(archive.path().join("shaders.bin"), code)?;
    validate_archive_at(&frame, &trace, archive.path())?;
    trace.detile_metadata[0].2[24] = 1;
    let failure = validate_archive_at(&frame, &trace, archive.path()).unwrap_err();
    assert!(format!("{failure:#}").contains("uninitialized linear footprint"));
    trace.detile_metadata[0].2[24] = 0;
    trace.events[1].queue = 6;
    let failure = validate_archive_at(&frame, &trace, archive.path()).unwrap_err();
    assert!(format!("{failure:#}").contains("unordered access"));
    Ok(())
}

#[test]
fn predicated_detile_preflight_requires_per_execute_value_and_prior_texture_producer() -> Result<()> {
    let (frame, mut trace, _) = workload()?;
    let archive = tempfile::tempdir()?;
    std::fs::write(archive.path().join("shaders.bin"), [0])?;
    trace.frame_hash = Some(frame.write_hashed(&archive.path().join("frame.bin"))?);
    trace.write(archive.path())?;
    assert_eq!(Trace::read(archive.path())?, trace);
    assert_eq!(detile_predicates(archive.path())?, [false, true, false]);
    validate_archive(&frame, &trace)?;
    trace.events[1].queue = 6;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("unordered access"));
    trace.events[1].queue = 4;
    trace.detile_metadata[0].2[24] = 1;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("reads uninitialized Texture2D"));
    trace.detile_metadata[0].2[24] = 2;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("invalid detile predicate value"));
    trace.detile_metadata[0].2[24] = 0;
    let snapshot = trace.detile_metadata.remove(1);
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("missing per-Execute detile predicate snapshot"));
    trace.detile_metadata.push(snapshot.clone());
    trace.detile_metadata.push(snapshot);
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("duplicate detile metadata snapshot"));
    trace.detile_metadata.pop();
    trace.detile_metadata[1].2[16] ^= 1;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("layout bytes changed"));
    Ok(())
}

#[test]
fn predicated_detile_preflight_rejects_bad_offset_or_unclosed_scope() -> Result<()> {
    let (mut frame, trace, mut commands) = workload()?;
    commands[1] = Cmd::SetPredication { res: 1, offset: 20, op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO.0 };
    frame.lists[0].commands = pack(&commands);
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("predicate offset"));
    commands[1] = Cmd::SetPredication { res: 1, offset: 24, op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO.0 };
    commands.retain(|cmd| !matches!(cmd, Cmd::SetPredication { res: NONE, .. }));
    frame.lists[0].commands = pack(&commands);
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("not reset before Close"));
    Ok(())
}

#[test]
fn placed_detile_metadata_heap_has_no_physical_tile_role() -> Result<()> {
    let (mut frame, mut trace, _) = workload()?;
    let id = 13;
    frame.resources[0].place = Place::Placed { heap: id, offset: 0 };
    frame.heaps.push(Heap { id, size: 65536, alignment: 0, flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS.0,
        props: gpu::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }) });
    validate_archive(&frame, &trace)?;
    trace.events.insert(0, Event { queue: 4, kind: D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
        op: Op::UpdateTiles { resource: 2, heap: id, regions: 1, starts: None, sizes: None, ranges: 1,
            range_flags: None, offsets: Some(vec![0]), counts: None, flags: 0 } });
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("unsupported native tile heap"));
    Ok(())
}

#[test]
fn preexisting_detile_texture_needs_a_full_recorded_producer() -> Result<()> {
    let (mut frame, mut trace, recording) = workload()?;
    let texture = &mut frame.resources[3];
    texture.late = false;
    let Place::Committed { flags, .. } = &mut texture.place else { unreachable!() };
    *flags = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0;
    let state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0;
    texture.made_in = state;
    texture.state = vec![state as u32];
    trace.detile_textures.push(texture.id);
    let mut recording = recording;
    let last = recording.len() - 1;
    if let Cmd::Barriers { all } = &mut recording[0]
        && let [Barrier::Transition { before, .. }] = all.as_mut_slice()
    {
        *before = state;
    } else {
        anyhow::bail!("missing entry barrier");
    }
    if let Cmd::Barriers { all } = &mut recording[last]
        && let [Barrier::Transition { after, .. }] = all.as_mut_slice()
    {
        *after = state;
    } else {
        anyhow::bail!("missing exit barrier");
    }
    frame.lists[0].commands = pack(&recording);
    validate_archive(&frame, &trace)?;
    trace.detile_metadata[0].2[24] = 1;
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("reads uninitialized Texture2D"));
    trace.detile_metadata[0].2[24] = 0;
    trace.detile_textures.clear();
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("outside the native Texture2D replay contract"));
    trace.detile_textures.push(4);
    let mut partial = recording.clone();
    if let Cmd::CopyTexture { part, .. } = &mut partial[11] {
        *part = Some([0, 0, 0, 16, 1, 1]);
    } else {
        anyhow::bail!("missing texture producer");
    }
    frame.lists[0].commands = pack(&partial);
    assert!(validate_archive(&frame, &trace).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a hardware D3D12 Compute/Copy adapter, debug layer, and DXC"]
fn predicated_detile_replays_both_gpu_effects_per_flight() -> Result<()> {
    const SHADER: &str = r#"
ByteAddressBuffer input : register(t0);
ByteAddressBuffer layout : register(t2);
RWByteAddressBuffer scratch : register(u0);
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint address = i * 4;
    scratch.Store(address, input.Load(address) ^ layout.Load(16));
}
"#;
    const ROW: u64 = 256;
    const MASK: u8 = 125;
    const POISON: u8 = 0xed;
    const INPUTS: [u8; 3] = [0x23, 0x54, 0x8b];
    let (mut frame, mut trace, recording) = workload()?;
    let (adapter, name, _) = victory_shader::emit::host::hardware_adapter().context("predicate replay requires a hardware adapter")?;
    // SAFETY: the selected DXGI adapter is alive through the query.
    let adapter = unsafe { adapter.GetDesc1()? };
    frame.adapter = name;
    frame.vendor = adapter.VendorId;
    frame.device = adapter.DeviceId;
    let code = crate::hlsl::dxc_compile_for("native predicated detile replay", SHADER, "main", "cs_6_0")?;
    frame.codes[0] = Code { at: 0, len: code.len() as u64, hash: *blake3::hash(&code).as_bytes() };
    frame.lists[0].commands = pack(&recording);

    // This test also observes and poisons scratch outside the predicate scope.
    // Give that test buffer ordinary captured contents.
    trace.detile_scratch.clear();
    frame.resources[1].late = false;
    frame.contents.push(Content { res: 2, first: 0, count: 0, len: ROW, file: ZERO });
    frame.resources[3].late = false;
    if let Place::Committed { flags, .. } = &mut frame.resources[3].place {
        *flags = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0;
    }
    trace.detile_textures.push(4);
    let buffer = |id, kind, len| Resource {
        id, place: Place::Committed { props: gpu::from_props(&D3D12_HEAP_PROPERTIES {
            Type: kind, ..Default::default()
        }), flags: 0 },
        desc: gpu::from_desc(&gpu::buffer_desc(len, D3D12_RESOURCE_FLAG_NONE)),
        made_in: 0, clear: None, state: vec![0], idle: false, late: false, name: String::new(),
    };
    frame.resources.push(buffer(5, D3D12_HEAP_TYPE_UPLOAD, 4 * ROW));
    frame.contents.push(Content { res: 5, first: 0, count: 0, len: 4 * ROW, file: 0 });
    let seed: Vec<_> = INPUTS.into_iter().chain([POISON]).flat_map(|byte| [byte; ROW as usize]).collect();
    let copy = D3D12_COMMAND_LIST_TYPE_COPY.0;
    let compute = D3D12_COMMAND_LIST_TYPE_COMPUTE.0;
    let submit = |id| Op::Execute { batch: Some(id), lists: 1 };
    trace.initial_fences = vec![(11, 0), (12, 0)];
    trace.events.clear();
    frame.submits.clear();
    let mask: [u8; 4] = u32::from(MASK).to_le_bytes();
    let value = |byte: u8| mask.map(|part| byte ^ part).repeat(ROW as usize / 4);
    let mut expected = Vec::new();
    for (i, input) in INPUTS.into_iter().enumerate() {
        let output = 6 + i as u32;
        frame.resources.push(buffer(output, D3D12_HEAP_TYPE_READBACK, 2 * ROW));
        let prepare = frame.lists.len() as u32;
        frame.lists.push(List { kind: copy, commands: pack(&[
            Cmd::CopyBuffer { dst: 3, dst_at: 0, src: 5, src_at: i as u64 * ROW, len: ROW },
            Cmd::CopyBuffer { dst: 2, dst_at: 0, src: 5, src_at: 3 * ROW, len: ROW },
        ]) });
        let consume = frame.lists.len() as u32;
        frame.lists.push(List { kind: copy, commands: pack(&[
            Cmd::CopyTexture { dst: Loc::Placed { res: output, offset: 0, format: DXGI_FORMAT_R8G8B8A8_UINT.0,
                size: [64, 1, 1], pitch: ROW as u32 }, at: [0; 3], src: Loc::Sub { res: 4, sub: 0 }, part: None },
            Cmd::CopyBuffer { dst: output, dst_at: ROW, src: 2, src_at: 0, len: ROW },
        ]) });
        let batch = frame.submits.len() as u32;
        frame.submits.extend([prepare, 0, consume].map(|id|
            Submit { frame: 0, lists: vec![id], deltas: vec![], views: vec![] }));
        trace.detile_metadata[i].0 = batch + 1;
        let point = i as u64 + 1;
        let dma = |op| Event { queue: 5, kind: copy, op };
        let cs = |op| Event { queue: 4, kind: compute, op };
        trace.events.extend([
            dma(submit(batch)), dma(Op::Signal { fence: 11, value: point }),
            cs(Op::Wait { fence: 11, value: point }), cs(submit(batch + 1)),
            cs(Op::Signal { fence: 12, value: point }),
            dma(Op::Wait { fence: 12, value: point }), dma(submit(batch + 2)),
        ]);
        let mut bytes = value(if i == 1 { INPUTS[0] } else { input });
        bytes.extend(if i == 1 { vec![POISON; ROW as usize] } else { value(input) });
        expected.push((output, blake3::hash(&bytes).to_hex().to_string()));
    }

    let archive = tempfile::tempdir()?;
    let folder = archive.path();
    trace.frame_hash = Some(frame.write_hashed(&folder.join("frame.bin"))?);
    trace.write(folder)?;
    std::fs::write(folder.join("contents.bin"), seed)?;
    std::fs::write(folder.join("shaders.bin"), code)?;
    assert_eq!(detile_predicates(folder)?, [false, true, false]);
    let result = replay(folder, true)?;
    assert_eq!((result.queues, result.batches), (2, 9));
    assert_eq!(result.readbacks, expected,
        "each hit must preserve the prior texture and leave the poisoned scratch untouched");
    eprintln!("{}: predicated Compute Dispatch/copy and three distinct readbacks matched 1536 bytes",
        frame.adapter);
    Ok(())
}
