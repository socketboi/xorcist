use super::*;
use crate::replay::queue_trace::Event;
use crate::replay::record::{self, At};
use crate::replay::wire::{Blob, List, Resource, Slot, Submit, Wire};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC};

const WIDTH: u64 = 64;
// Every full plane occupies an integral number of placed-footprint
// alignment units, so the two readbacks cover the output without gaps.
const HEIGHT: u32 = 4;
const BYTES: u64 = WIDTH * HEIGHT as u64 * 4;
const VALUES: [f32; 2] = [0.25, 0.75];

fn depth_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: WIDTH, Height: HEIGHT,
        DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    }
}

fn dsv(flags: D3D12_DSV_FLAGS) -> D3D12_DEPTH_STENCIL_VIEW_DESC {
    D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, Flags: flags,
        ..Default::default()
    }
}

fn packed(commands: &[Cmd]) -> Blob {
    let mut out = Vec::new();
    for cmd in commands { cmd.put(&mut out); }
    Blob(out)
}

fn contract_workload() -> (Frame, Trace) {
    let common = D3D12_RESOURCE_STATE_COMMON.0;
    let write = D3D12_RESOURCE_STATE_DEPTH_WRITE.0;
    let transition = |before, after| Cmd::Barriers { all: vec![Barrier::Transition {
        flags: 0, res: 1, sub: 0, before, after,
    }] };
    let view = dsv(D3D12_DSV_FLAG_NONE);
    // SAFETY: the fully initialized descriptor is live for this copy.
    let slot = unsafe { Slot::new(slot::DSV, 1, NONE, (&raw const view).cast(), size_of_val(&view)) };
    let resource = |id, kind, desc, late, state| Resource {
        id, place: Place::Committed { props: gpu::from_props(&D3D12_HEAP_PROPERTIES {
            Type: kind, ..Default::default()
        }), flags: 0 }, desc, made_in: state, clear: None, state: vec![state as u32], idle: false, late, name: String::new(),
    };
    let frame = Frame {
        adapter: "native depth fixture".into(), vendor: 0, device: 0, notes: vec![], heaps: vec![],
        resources: vec![
            resource(1, D3D12_HEAP_TYPE_DEFAULT, gpu::from_desc(&depth_desc()), true, common),
            resource(2, D3D12_HEAP_TYPE_READBACK, gpu::from_desc(&gpu::buffer_desc(BYTES, D3D12_RESOURCE_FLAG_NONE)),
                false, D3D12_RESOURCE_STATE_COPY_DEST.0),
        ],
        roots: vec![], codes: vec![], pipelines: vec![], signatures: vec![], descriptor_heaps: vec![], query_heaps: vec![],
        lists: vec![
            List { kind: D3D12_COMMAND_LIST_TYPE_DIRECT.0, commands: packed(&[
                transition(common, write),
                Cmd::ClearDepth { view: slot, flags: D3D12_CLEAR_FLAG_DEPTH.0, depth: VALUES[0], stencil: 0, rects: vec![] },
                transition(write, common),
            ]) },
            List { kind: D3D12_COMMAND_LIST_TYPE_COPY.0, commands: packed(&[
                Cmd::CopyTexture { dst: Loc::Placed { res: 2, offset: 0, format: DXGI_FORMAT_R32_FLOAT.0,
                    size: [WIDTH as u32, HEIGHT, 1], pitch: (WIDTH * 4) as u32 }, src: Loc::Sub { res: 1, sub: 0 },
                    at: [0; 3], part: None },
            ]) },
        ],
        submits: (0..2).map(|id| Submit { frame: 0, lists: vec![id], deltas: vec![], views: vec![] }).collect(),
        contents: vec![], presents: vec![],
    };
    let direct = |op| Event { queue: 4, kind: D3D12_COMMAND_LIST_TYPE_DIRECT.0, op };
    let copy = |op| Event { queue: 5, kind: D3D12_COMMAND_LIST_TYPE_COPY.0, op };
    let trace = Trace { initial_fences: vec![(3, 0)], events: vec![
        direct(Op::Execute { batch: Some(0), lists: 1 }), direct(Op::Signal { fence: 3, value: 1 }),
        copy(Op::Wait { fence: 3, value: 1 }), copy(Op::Execute { batch: Some(1), lists: 1 }),
    ], ..Trace::default() };
    (frame, trace)
}

#[test]
fn depth_preflight_requires_initialization_states_and_a_cross_queue_edge() -> Result<()> {
    let (mut frame, mut trace) = contract_workload();
    validate_archive(&frame, &trace)?;
    let wait = trace.events.remove(2);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("unordered access"));
    trace.events.insert(2, wait);

    let commands = Cmd::all(&frame.lists[0].commands.0)?;
    frame.lists[0].commands = packed(&[commands[0].clone(), commands[2].clone()]);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("reads uninitialized Texture2D"));
    frame.lists[0].commands = packed(&commands[..2]);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("return depth textures and their typed counterparts to COMMON"));

    let mut partial = commands.clone();
    if let Cmd::ClearDepth { rects, .. } = &mut partial[1] { rects.push([0, 0, 4, 1]); }
    frame.lists[0].commands = packed(&partial);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("reads uninitialized Texture2D"));
    let mut denormal = commands.clone();
    if let Cmd::ClearDepth { depth, .. } = &mut denormal[1] { *depth = f32::from_bits(1); }
    frame.lists[0].commands = packed(&denormal);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("invalid native Direct depth/stencil clear"));
    let mut read_only = commands.clone();
    if let Cmd::ClearDepth { view, .. } = &mut read_only[1] {
        let desc = dsv(D3D12_DSV_FLAG_READ_ONLY_DEPTH);
        // SAFETY: the fully initialized descriptor is live for this copy.
        *view = unsafe { Slot::new(slot::DSV, 1, NONE, (&raw const desc).cast(), size_of_val(&desc)) };
    }
    frame.lists[0].commands = packed(&read_only);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("allow writes to every selected plane"));

    frame.lists[0].commands = packed(&commands);
    let copy = Cmd::all(&frame.lists[1].commands.0)?;
    frame.lists[1].commands = packed(&[
        Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 1, sub: 0,
            before: D3D12_RESOURCE_STATE_COMMON.0, after: D3D12_RESOURCE_STATE_COPY_SOURCE.0 }] },
        copy[0].clone(),
    ]);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("invalid transition for Texture2D"));

    let mut misaligned = copy;
    if let Cmd::CopyTexture { dst: Loc::Placed { offset, .. }, .. } = &mut misaligned[0] {
        *offset = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as u64;
    }
    frame.resources[1].desc.width += D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;
    frame.lists[1].commands = packed(&misaligned);
    assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("invalid full Texture2D copy footprint"));
    Ok(())
}

#[test]
fn preexisting_nonresident_depth_requires_an_archived_producer() -> Result<()> {
    let (mut frame, trace) = contract_workload();
    let depth = &mut frame.resources[0];
    let Place::Committed { flags, .. } = &mut depth.place else { unreachable!("depth fixture placement") };
    *flags = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0;
    depth.late = false;
    validate_archive(&frame, &trace)?;

    let commands = Cmd::all(&frame.lists[0].commands.0)?;
    frame.lists[0].commands = packed(&[commands[0].clone(), commands[2].clone()]);
    let failure = validate_archive(&frame, &trace).unwrap_err();
    assert!(format!("{failure:#}").contains("reads uninitialized Texture2D 1 subresource 0"));
    Ok(())
}

#[test]
fn direct_depth_clears_are_recorded_and_replayed_with_copy_queue_readbacks() -> Result<()> {
    const CHILD: &str = "XORCIST_TEST_DEPTH_REPLAY";
    const TEST: &str = "replay::native::depth_fixture::direct_depth_clears_are_recorded_and_replayed_with_copy_queue_readbacks";
    if let Some(archive) = debug_fixture_path() {
        replay(&archive, true)?;
        return Ok(());
    }
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1").output()?;
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(output.status.success(), "native depth recorder fixture failed: {}", String::from_utf8_lossy(&output.stdout));
        return Ok(());
    }
    let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
        ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
        return Ok(());
    };
    let mut device = None;
    // SAFETY: the hardware adapter remains live.
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
    let device: ID3D12Device = device.context("native depth recorder device")?;
    let directory = tempfile::tempdir()?;
    let archive = record::start(record::Settings {
        folder: directory.path().to_owned(), at: At::Trigger, frames: 1, always: false,
    }, &device)?;
    // Two mips/slices and two planes. Both planes of mip one use
    // naturally aligned rows, allowing byte-for-byte readback with no gaps.
    const PLANE_WIDTH: usize = 512;
    const PLANE_HEIGHT: usize = 2;
    const DEPTH: u32 = 3;
    const STENCIL: u32 = 7;
    const DEPTH_LEN: usize = PLANE_WIDTH * PLANE_HEIGHT * 4;
    const STENCIL_LEN: usize = PLANE_WIDTH * PLANE_HEIGHT;
    const GENERATION: usize = DEPTH_LEN + STENCIL_LEN;
    const RECT: windows::Win32::Foundation::RECT =
        windows::Win32::Foundation::RECT { left: 3, top: 0, right: 97, bottom: 1 };
    const SAMPLE_BYTES: usize = PLANE_WIDTH * PLANE_HEIGHT * 8;
    let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK,
        (GENERATION * 2) as u64, D3D12_RESOURCE_FLAG_NONE)?;
    let (sample_output, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, SAMPLE_BYTES as u64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let (sample_readback, sample_data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK,
        (SAMPLE_BYTES * 2) as u64, D3D12_RESOURCE_FLAG_NONE)?;
    record::name(&readback, "native depth/stencil readback");
    record::name(&sample_readback, "native depth/stencil SRV readback");
    const SAMPLES: &str = r#"
Texture2DArray<float> depth : register(t0);
Texture2DArray<uint2> stencil : register(t1);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint2 p : SV_DispatchThreadID) {
    int4 coord = int4(p, 0, 0);
    output.Store2((p.x + p.y * 512) * 8, uint2(asuint(depth.Load(coord)), stencil.Load(coord).g));
}
"#;
    let samples = crate::hlsl::dxc_compile_for("depth plane SRV replay", SAMPLES, "main", "cs_6_0")?;
    let mut caps = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature selector matches this writable result structure.
    let supports_direct = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,
        (&raw mut caps).cast(), size_of_val(&caps) as u32) }.is_ok()
        && caps.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    ensure!(supports_direct || std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
        "direct depth SRV replay requires shader model 6.6");
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
    };
    let supports_writable = supports_direct && [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8_UINT].into_iter().all(|format| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: the feature selector matches this writable result structure.
        (unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(), size_of_val(&support) as u32) }).is_ok()
            && support.Support1.contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
            && support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
    });
    ensure!(supports_writable || std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
        "native writable counterparts require typed R32 FLOAT and R8 UINT UAV loads/stores");
    let twin_readback = supports_writable.then(||
        gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, (GENERATION * 2) as u64, D3D12_RESOURCE_FLAG_NONE)).transpose()?;
    if let Some((resource, _)) = &twin_readback { record::name(resource, "typed counterpart readback"); }
    let direct_shader = if supports_direct {
        let mut source = SAMPLES
            .replace("Texture2DArray<float> depth : register(t0);
Texture2DArray<uint2> stencil : register(t1);",
                "cbuffer Slots : register(b3, space2) { uint physical; };")
            .replace("DescriptorTable(SRV(t0, numDescriptors=2, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE))",
                "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b3,space=2)")
            .replace("    int4 coord", "    Texture2DArray<float> depth = ResourceDescriptorHeap[physical >> 5];
    Texture2DArray<uint2> stencil = ResourceDescriptorHeap[(physical >> 5) + 1];
    int4 coord");
        if supports_writable {
            source = source.replace("    output.Store2", r#"
    RWTexture2DArray<float> depthTwin = ResourceDescriptorHeap[(physical >> 5) + 2];
    RWTexture2DArray<uint> stencilTwin = ResourceDescriptorHeap[(physical >> 5) + 3];
    depthTwin[coord.xyz] += depth.Load(coord);
    stencilTwin[coord.xyz] ^= stencil.Load(coord).g;
    output.Store2"#);
        }
        Some(crate::hlsl::dxc_compile_for("direct depth plane replay", &source, "main", "cs_6_6")?)
    } else {
        None
    };
    let mut expected = Vec::new();
    let mut expected_samples = Vec::new();
    let mut expected_twins = Vec::new();
    const OLD_DEPTH: f32 = 0.125;
    const OLD_STENCIL: u8 = 0x2a;
    for generation in 0..2 {
        expected.extend(VALUES[0].to_le_bytes().repeat(PLANE_WIDTH * PLANE_HEIGHT));
        let stencil: Vec<u8> = (0..STENCIL_LEN).map(|i| {
            if generation == 1 && (RECT.left as usize..RECT.right as usize).contains(&i) { 0x92 } else { 0x35 }
        }).collect();
        expected.extend(&stencil);
        let sampled_depth = if generation == 0 { VALUES[0] } else { 0.5 };
        let twin_depth = if generation == 0 { OLD_DEPTH } else { OLD_DEPTH + sampled_depth };
        expected_twins.extend(twin_depth.to_le_bytes().repeat(PLANE_WIDTH * PLANE_HEIGHT));
        expected_twins.extend(stencil.iter().map(|&value| if generation == 0 { OLD_STENCIL } else { OLD_STENCIL ^ value }));
        for value in stencil {
            expected_samples.extend(sampled_depth.to_le_bytes());
            expected_samples.extend(u32::from(value).to_le_bytes());
        }
    }
    // SAFETY: all resources remain live through completion. The native
    // footprints of each plane are queried before issuing its full copy.
    unsafe {
        let direct_kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let copy_kind = D3D12_COMMAND_LIST_TYPE_COPY;
        let compute_kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() });
        let (direct, copy, compute) = (queue(direct_kind)?, queue(copy_kind)?, queue(compute_kind)?);
        let fence = || device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE);
        let (cleared, dumped, sampled) = (fence()?, fence()?, fence()?);
        let desc = D3D12_RESOURCE_DESC {
            Width: 2 * PLANE_WIDTH as u64, Height: 2 * PLANE_HEIGHT as u32, DepthOrArraySize: 2,
            MipLevels: 2, Format: DXGI_FORMAT_R32G8X24_TYPELESS, ..depth_desc()
        };
        let mut depth = None;
        device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut depth)?;
        let depth: ID3D12Resource = depth.context("native D32S8 texture")?;
        let dsv_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 4, ..Default::default()
        })?;
        let base = dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let handles = [0, 1].map(|i| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * stride });
        for (i, &handle) in handles.iter().enumerate() {
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Flags: if i == 0 { D3D12_DSV_FLAG_READ_ONLY_STENCIL } else { D3D12_DSV_FLAG_READ_ONLY_DEPTH },
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: 1, FirstArraySlice: 1, ArraySize: 1 },
                },
            };
            device.CreateDepthStencilView(&depth, Some(&view), handle);
        }
        let (depth_footprints, depth_len) = gpu::footprints(&device, &desc, DEPTH, 1);
        let (stencil_footprints, stencil_len) = gpu::footprints(&device, &desc, STENCIL, 1);
        ensure!(depth_len == DEPTH_LEN as u64 && stencil_len == STENCIL_LEN as u64,
            "unexpected native depth and stencil footprints: depth {:?} {}, stencil {:?} {}",
            depth_footprints[0].Footprint, depth_len, stencil_footprints[0].Footprint, stencil_len);
        let (direct_alloc, copy_alloc): (ID3D12CommandAllocator, ID3D12CommandAllocator) =
            (device.CreateCommandAllocator(direct_kind)?, device.CreateCommandAllocator(copy_kind)?);
        let (common, write) = (D3D12_RESOURCE_STATE_COMMON.0 as u32, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
        // Seed both mip levels, slices, and planes before arming Recorder.
        // The captured depth-only clear cannot supply the live stencil bytes.
        let seed: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct_kind, &direct_alloc, None)?;
        seed.ResourceBarrier(&[gpu::transition(&depth, ALL, common, write)]);
        for mip in 0..2 {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + (2 + mip as usize) * stride };
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: 0, ArraySize: 2 },
                },
                ..Default::default()
            };
            device.CreateDepthStencilView(&depth, Some(&view), handle);
            seed.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.5, 0x35, None);
        }
        seed.ResourceBarrier(&[gpu::transition(&depth, ALL, write, common)]);
        seed.Close()?;
        direct.ExecuteCommandLists(&[Some(seed.cast()?)]);
        let initialized: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        direct.Signal(&initialized, 1)?;
        initialized.SetEventOnCompletion(1, Default::default())?;
        let mut twins = Vec::new();
        if supports_writable {
            let mut worker = Worker::new(&device, &direct)?;
            for (resource_format, view_format, seed_bytes) in [
                (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, OLD_DEPTH.to_le_bytes().to_vec()),
                (DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT, vec![OLD_STENCIL]),
            ] {
                let twin_desc = D3D12_RESOURCE_DESC {
                    Format: resource_format, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..desc
                };
                let mut twin = None::<ID3D12Resource>;
                device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE, &twin_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut twin)?;
                let twin = twin.context("native writable counterpart")?;
                let (layouts, bytes) = gpu::footprints(&device, &twin_desc, 0, 4);
                let (upload, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_FLAG_NONE)?;
                std::ptr::write_bytes(mapped, 0, bytes as usize);
                for layout in &layouts {
                    let row = seed_bytes.repeat(layout.Footprint.Width as usize);
                    for y in 0..layout.Footprint.Height {
                        let at = layout.Offset + u64::from(y) * u64::from(layout.Footprint.RowPitch);
                        std::ptr::copy_nonoverlapping(row.as_ptr(), mapped.add(at as usize), row.len());
                    }
                }
                worker.run(|list| {
                    let destination = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
                    list.ResourceBarrier(&[gpu::transition(&twin, ALL, common, destination)]);
                    for (sub, &layout) in layouts.iter().enumerate() {
                        list.CopyTextureRegion(&gpu::sub_location(&twin, sub as u32), 0, 0, 0,
                            &gpu::placed_location(&upload, layout), None);
                    }
                    list.ResourceBarrier(&[gpu::transition(&twin, ALL, destination, common)]);
                })?;
                let (copy_layout, copy_size) = gpu::footprints(&device, &twin_desc, DEPTH, 1);
                ensure!(copy_size == (PLANE_WIDTH * PLANE_HEIGHT * seed_bytes.len()) as u64,
                    "typed counterpart fixture requires tightly packed mip-one rows");
                twins.push((twin, view_format, copy_layout[0]));
            }
        }
        record::begin_native_workload()?;
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
        })?;
        let make_pipeline = |bytecode: &[u8]| -> Result<(ID3D12RootSignature, ID3D12PipelineState)> {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytecode)?;
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytecode.as_ptr().cast(), BytecodeLength: bytecode.len() },
                ..Default::default()
            })?;
            Ok((root, pso))
        };
        let table_pipeline = make_pipeline(&samples)?;
        let direct_pipeline = direct_shader.as_deref().map(make_pipeline).transpose()?;
        let compute_alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(compute_kind)?;
        let mut lists = Vec::new();
        for (i, &handle) in handles.iter().enumerate() {
            let point = i as u64 + 1;
            let clear: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct_kind, &direct_alloc, None)?;
            let selected: &[u32] = if i == 0 { &[DEPTH] } else { &[STENCIL] };
            clear.ResourceBarrier(&selected.iter().map(|&sub| gpu::transition(&depth, sub, common, write)).collect::<Vec<_>>());
            if i == 0 {
                clear.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH, VALUES[0], 0, None);
            } else {
                clear.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_STENCIL, 0.0, 0x92, Some(&[RECT]));
            }
            clear.ResourceBarrier(&selected.iter().map(|&sub| gpu::transition(&depth, sub, write, common)).collect::<Vec<_>>());
            clear.Close()?;
            // The same slots acquire a new depth slice between flights.
            // Retire the first use before overwriting its volatile views.
            if i != 0 { dumped.SetEventOnCompletion(point - 1, Default::default())?; }
            let indexed = i != 0 && direct_pipeline.is_some();
            let slot_base = if indexed { 4 } else { 0 };
            let heap_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let srv_stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            for (plane, format) in [DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT].into_iter().enumerate() {
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: 1, MipLevels: 1, FirstArraySlice: u32::from(i == 0 || plane == 1),
                            ArraySize: 1, PlaneSlice: plane as u32, ResourceMinLODClamp: 0.0,
                        },
                    },
                };
                device.CreateShaderResourceView(&depth, Some(&view),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap_base + (slot_base + plane) * srv_stride });
            }
            if indexed {
                for (plane, (texture, format, _)) in twins.iter().enumerate() {
                    let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: *format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 1, FirstArraySlice: 1, ArraySize: 1, PlaneSlice: 0 },
                        },
                    };
                    device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view),
                        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap_base + (slot_base + plane + 2) * srv_stride });
                }
            }
            let sample: ID3D12GraphicsCommandList = device.CreateCommandList(0, compute_kind, &compute_alloc, None)?;
            let depth_sub = if i == 0 { DEPTH } else { 1 };
            let shader_read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
            sample.ResourceBarrier(&[gpu::transition(&depth, depth_sub, common, shader_read),
                gpu::transition(&depth, STENCIL, common, shader_read), gpu::transition(&sample_output, ALL, common, uav)]);
            if indexed {
                for (texture, ..) in &twins {
                    sample.ResourceBarrier(&[gpu::transition(texture, DEPTH, common, uav)]);
                }
            }
            sample.SetDescriptorHeaps(&[Some(heap.clone())]);
            let (root, pso) = if indexed { direct_pipeline.as_ref().unwrap() } else { &table_pipeline };
            sample.SetComputeRootSignature(root);
            sample.SetPipelineState(pso);
            if indexed {
                sample.SetComputeRoot32BitConstant(0, (slot_base as u32) << 5, 0);
            } else {
                sample.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            }
            sample.SetComputeRootUnorderedAccessView(1, sample_output.GetGPUVirtualAddress());
            sample.Dispatch((PLANE_WIDTH / 64) as u32, PLANE_HEIGHT as u32, 1);
            sample.ResourceBarrier(&[gpu::transition(&depth, depth_sub, shader_read, common),
                gpu::transition(&depth, STENCIL, shader_read, common), gpu::transition(&sample_output, ALL, uav, common)]);
            if indexed {
                for (texture, ..) in &twins {
                    sample.ResourceBarrier(&[gpu::transition(texture, DEPTH, uav, common)]);
                }
            }
            sample.Close()?;
            let read: ID3D12GraphicsCommandList = device.CreateCommandList(0, copy_kind, &copy_alloc, None)?;
            for (sub, footprint, at) in [(DEPTH, depth_footprints[0], 0), (STENCIL, stencil_footprints[0], DEPTH_LEN)] {
                read.CopyTextureRegion(&gpu::placed_location(&readback, D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: (i * GENERATION + at) as u64, ..footprint
                }), 0, 0, 0, &gpu::sub_location(&depth, sub), None);
            }
            read.CopyBufferRegion(&sample_readback, (i * SAMPLE_BYTES) as u64, &sample_output, 0, SAMPLE_BYTES as u64);
            if indexed && let Some((destination, _)) = &twin_readback {
                for (plane, (texture, _, layout)) in twins.iter().enumerate() {
                    for (generation, sub) in [1, DEPTH].into_iter().enumerate() {
                        let byte = generation * GENERATION + plane * DEPTH_LEN;
                        read.CopyTextureRegion(&gpu::placed_location(destination, D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: byte as u64, ..*layout
                        }), 0, 0, 0, &gpu::sub_location(texture, sub), None);
                    }
                }
            }
            read.Close()?;
            if i != 0 { direct.Wait(&dumped, point - 1)?; }
            direct.ExecuteCommandLists(&[Some(clear.cast()?)]);
            direct.Signal(&cleared, point)?;
            compute.Wait(&cleared, point)?;
            compute.ExecuteCommandLists(&[Some(sample.cast()?)]);
            compute.Signal(&sampled, point)?;
            copy.Wait(&sampled, point)?;
            copy.ExecuteCommandLists(&[Some(read.cast()?)]);
            copy.Signal(&dumped, point)?;
            lists.extend([clear, sample, read]);
        }
        dumped.SetEventOnCompletion(2, Default::default())?;
        assert_eq!(std::slice::from_raw_parts(data, expected.len()), expected);
        let actual = std::slice::from_raw_parts(sample_data, expected_samples.len());
        ensure!(actual == expected_samples, "Compute depth/stencil SRVs differ at byte {:?}",
            actual.iter().zip(&expected_samples).position(|(a, b)| a != b));
        if let Some((_, mapped)) = &twin_readback {
            let actual = std::slice::from_raw_parts(*mapped, expected_twins.len());
            ensure!(actual == expected_twins, "typed counterpart UAV results differ at byte {:?}",
                actual.iter().zip(&expected_twins).position(|(a, b)| a != b));
        }
        assert_eq!(record::finish_native_workload()?, archive);
    }
    record::unhook(&device);
    let frame = Frame::read(&archive.join("frame.bin"))?;
    let id = frame.resources.iter().find(|r| r.name == "native depth/stencil readback").context("missing depth readback")?.id;
    let depth = frame.resources.iter().find(|r| r.desc.format == DXGI_FORMAT_R32G8X24_TYPELESS.0)
        .context("missing captured D32S8")?;
    ensure!(!depth.late && frame.contents.iter().filter(|c| c.res == depth.id).map(|c| c.count).sum::<u32>() == 8,
        "all eight initial depth/stencil subresources must come from Recorder");
    let mut missing_snapshot = frame.clone();
    missing_snapshot.contents.retain(|content| content.res != depth.id);
    let trace = Trace::read(&archive)?;
    assert!(format!("{:#}", validate_archive(&missing_snapshot, &trace).unwrap_err())
        .contains("requires a complete initial snapshot"));
    let result = replay(&archive, false).with_context(|| format!(
        "replay captured D32S8 identity {}, descriptors {:?}",
        depth.id, frame.resources.iter().map(|r| (r.id, r.desc.format, r.desc.flags, r.late)).collect::<Vec<_>>(),
    ))?;
    assert_eq!((result.queues, result.batches), (3, 6));
    let samples_id = frame.resources.iter().find(|r| r.name == "native depth/stencil SRV readback")
        .context("missing Compute depth readback")?.id;
    let mut expected_readbacks = vec![(id, blake3::hash(&expected).to_hex().to_string()),
        (samples_id, blake3::hash(&expected_samples).to_hex().to_string())];
    if supports_writable {
        let twins_id = frame.resources.iter().find(|r| r.name == "typed counterpart readback")
            .context("missing typed counterpart readback")?.id;
        expected_readbacks.push((twins_id, blake3::hash(&expected_twins).to_hex().to_string()));
        let mut missing = frame.clone();
        let stencil = frame.resources.iter().find(|r| r.desc.format == DXGI_FORMAT_R8_TYPELESS.0)
            .context("missing native R8 counterpart")?;
        missing.contents.retain(|content| content.res != stencil.id);
        let invalid = validate_archive_at(&missing, &trace, &archive).unwrap_err();
        assert!(format!("{invalid:#}").contains("requires a complete initial snapshot"));
        eprintln!("{name}: typed R32 FLOAT and R8 UINT UAV read-modify-write preserved {} bytes across altered and untouched subresources",
            expected_twins.len());
    }
    assert_eq!(result.readbacks, expected_readbacks);
    let mut unordered = Trace::read(&archive)?;
    let wait = unordered.events.iter().position(|event| event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0
        && matches!(event.op, Op::Wait { .. })).context("missing Compute depth-producer wait")?;
    unordered.events.remove(wait);
    assert!(format!("{:#}", validate_archive_at(&frame, &unordered, &archive).unwrap_err())
        .contains("unordered access to Subresource"));
    if supports_direct {
        let mut swapped = frame.clone();
        let mut changed = 0;
        for (_, index, value) in swapped.submits.iter_mut().flat_map(|batch| &mut batch.views) {
            if value.res == depth.id && value.kind == slot::SRV && matches!(*index, 4 | 5) {
                *index = 9 - *index;
                changed += 1;
            }
        }
        assert_eq!(changed, 2, "recorded direct depth and stencil slots");
        let error = validate_archive_at(&swapped, &trace, &archive).unwrap_err();
        assert!(format!("{error:#}").contains("direct texture view kind, format or dimension disagrees with DXIL"));
    }
    verify_fixture_debug(&archive, TEST)?;
    eprintln!("{name}: Direct D32S8 clears -> Compute plane SRVs -> Copy replay matched {} bytes across both generations",
        expected.len() + expected_samples.len());
    if supports_direct {
        eprintln!("{name}: second flight proved a directly indexed depth SRV and the adjacent stencil SRV from captured root data");
    }
    Ok(())
}
