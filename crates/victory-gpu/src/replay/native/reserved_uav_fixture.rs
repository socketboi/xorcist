//! A preseeded reserved root UAV retains its D3D12 VA across remaps. The Copy
//! reader uses a different reservation, so only the physical tile dependency
//! orders its read after the Compute RMW. The full-tile result includes all
//! bytes outside the shader's write footprint.

use super::*;
use crate::gpu_va::{OrdinarySectionFixture, reserve_buffer_on, warm_ordinary_capture_fixture};
use crate::replay::queue_trace::Event;
use crate::replay::record::{self, At};
use crate::replay::wire::{Blob, Wire};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

#[test]
fn ordinary_reserved_root_uav_replays_rmw_across_physical_remaps() -> Result<()> {
    const CHILD: &str = "XORCIST_TEST_NATIVE_RESERVED_UAV_REPLAY";
    const TEST: &str = "replay::native::reserved_uav_fixture::ordinary_reserved_root_uav_replays_rmw_across_physical_remaps";
    if let Some(archive) = debug_fixture_path() {
        replay(&archive, true)?;
        return Ok(());
    }
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1").output()?;
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(output.status.success(), "reserved root UAV capture failed: {}", String::from_utf8_lossy(&output.stdout));
        return Ok(());
    }

    let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
        ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
        return Ok(());
    };
    let mut device = None;
    // SAFETY: the hardware adapter remains live.
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
    let device: ID3D12Device = device.context("reserved root UAV Recorder device")?;
    let mut existing = D3D12_FEATURE_DATA_EXISTING_HEAPS::default();
    let mut enhanced = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: these SDK feature selectors match their writable result structures.
    let ordinary_xmem = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, (&raw mut existing).cast(), size_of_val(&existing) as u32).is_ok()
            && device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut enhanced).cast(), size_of_val(&enhanced) as u32).is_ok()
            && existing.Supported.as_bool() && enhanced.EnhancedBarriersSupported.as_bool()
    };
    if crate::pagebuf::tier(&device) < 2 || !ordinary_xmem {
        ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
            "reserved root UAV replay requires tiled resources tier 2, existing heaps and enhanced barriers");
        return Ok(());
    }

    let directory = tempfile::tempdir()?;
    let archive = record::start(record::Settings {
        folder: directory.path().to_owned(), at: At::Trigger, frames: 1, always: false,
    }, &device)?;
    const TILE: u64 = crate::pagebuf::TILE;
    const VA: u64 = 0x3200_0000;
    const BASE: u64 = 256;
    const START: usize = BASE as usize + 16;
    const END: usize = START + 8 * 4;
    const SOURCE: &str = r#"
RWByteAddressBuffer payload : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(8, 1, 1)]
void main(uint lane : SV_DispatchThreadID) {
    uint address = 16 + lane * 4;
    uint original = payload.Load(address);
    payload.Store(address, original + (0x1234abcdu ^ lane));
}
"#;
    let code = crate::hlsl::dxc_compile_for("reserved root UAV replay RMW", SOURCE, "main", "cs_6_0")?;
    let mut xmem = OrdinarySectionFixture::new(2);
    let seed: Vec<_> = (0..TILE as usize * 2).map(|i|
        (i.wrapping_mul(13) ^ (i >> 7) ^ (i >> 16).wrapping_mul(53)) as u8).collect();
    xmem.write(0, &seed);
    let backing = reserve_buffer_on(&device, VA, 2 * TILE, false).context("ordinary backing reservation")?;
    let writer = reserve_buffer_on(&device, VA + 2 * TILE, TILE, true).context("root UAV reservation")?;
    let alias = reserve_buffer_on(&device, VA + 3 * TILE, TILE, false).context("independent read alias")?;
    let backing_buffer = backing.buffer().context("backing buffer")?;
    let write_buffer = writer.buffer().context("root UAV buffer")?;
    let read_alias = alias.buffer().context("read alias buffer")?;
    let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, 2 * TILE, D3D12_RESOURCE_FLAG_NONE)?;
    let unrelated = tiles::reserve(&device, TILE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    record::name(&unrelated, "unrelated writable reservation");
    record::name(backing_buffer, "ordinary root UAV backing tiles");
    record::name(write_buffer, "ordinary root UAV writer");
    record::name(read_alias, "ordinary root UAV Copy alias");
    record::name(&readback, "ordinary root UAV readback");

    let mut expected = seed.clone();
    for tile in expected.chunks_exact_mut(TILE as usize) {
        for (lane, word) in tile[START..END].chunks_exact_mut(4).enumerate() {
            let original = u32::from_le_bytes(word.try_into()?);
            let delta = (0x1234abcdu32 ^ lane as u32).wrapping_mul(2);
            word.copy_from_slice(&original.wrapping_add(delta).to_le_bytes());
        }
    }
    // SAFETY: the fixture retains all queues, fences, resources, allocators
    // and recorded lists through the terminal Copy fence.
    unsafe {
        let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind, ..Default::default()
        });
        let (direct, compute, copy) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?,
            queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?, queue(D3D12_COMMAND_LIST_TYPE_COPY)?);
        warm_ordinary_capture_fixture(&device, &direct, &[
            (&backing, xmem.address(0)), (&writer, xmem.address(0)), (&alias, xmem.alias_address()),
        ])?;
        record::begin_native_workload()?;

        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        let allocator = |kind| device.CreateCommandAllocator::<ID3D12CommandAllocator>(kind);
        let list = |kind, alloc: &ID3D12CommandAllocator| device.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, kind, alloc, None);
        let compute_alloc = allocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let producer = list(D3D12_COMMAND_LIST_TYPE_COMPUTE, &compute_alloc)?;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
        producer.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(write_buffer)]);
        producer.ResourceBarrier(&[gpu::transition(write_buffer, ALL, 0, uav)]);
        producer.SetComputeRootSignature(&root);
        producer.SetPipelineState(&pso);
        producer.SetComputeRootUnorderedAccessView(0, write_buffer.GetGPUVirtualAddress() + BASE);
        producer.Dispatch(1, 1, 1);
        producer.ResourceBarrier(&[super::super::play::uav_barrier(Some(write_buffer))]);
        producer.Dispatch(1, 1, 1);
        producer.ResourceBarrier(&[gpu::transition(write_buffer, ALL, uav, 0)]);
        producer.Close()?;

        let produced: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let mapped: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_alloc = allocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let mut consumers = Vec::new();
        for i in 0..2 {
            if i == 1 {
                for destination in [write_buffer, read_alias] {
                    crate::gpu_va::remap_capture_alias(&copy, destination, &backing, 1);
                }
                copy.Signal(&mapped, 1)?;
                compute.Wait(&mapped, 1)?;
            }
            compute.ExecuteCommandLists(&[Some(producer.cast()?)]);
            compute.Signal(&produced, i + 1)?;
            copy.Wait(&produced, i + 1)?;
            let read = list(D3D12_COMMAND_LIST_TYPE_COPY, &copy_alloc)?;
            read.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(read_alias)]);
            read.CopyBufferRegion(&readback, TILE * i, read_alias, 0, TILE);
            read.Close()?;
            copy.ExecuteCommandLists(&[Some(read.cast()?)]);
            consumers.push(read);
        }
        copy.Signal(&done, 1)?;
        done.SetEventOnCompletion(1, Default::default())?;
        device.GetDeviceRemovedReason()?;
        ensure!(std::slice::from_raw_parts(data, expected.len()) == expected, "native root UAV RMW or tile padding differs");
        assert_eq!(record::finish_native_workload()?, archive);
    }

    record::unhook(&device);
    let mut frame = Frame::read(&archive.join("frame.bin"))?;
    assert!(frame.resources.iter().all(|resource| resource.name != "unrelated writable reservation"));
    let trace = Trace::read(&archive)?;
    let writer = frame.resources.iter().find(|r| r.name == "ordinary root UAV writer").context("captured root UAV")?.id;
    let output = frame.resources.iter().find(|r| r.name == "ordinary root UAV readback").context("captured readback")?.id;
    let replayed = replay(&archive, false)?;
    assert_eq!((replayed.queues, replayed.batches), (2, 4));
    assert_eq!(replayed.readbacks, vec![(output, blake3::hash(&expected).to_hex().to_string())]);
    verify_fixture_debug(&archive, TEST)?;

    let mut unordered = Trace::read(&archive)?;
    let first_wait = unordered.events.iter().position(|event|
        event.kind == D3D12_COMMAND_LIST_TYPE_COPY.0 && matches!(event.op, Op::Wait { .. }))
        .context("captured Copy wait for shader writes")?;
    unordered.events.remove(first_wait);
    // Isolate the physical data dependency from the alias-activation
    // barriers, which also create conservative ordering edges.
    let mut unordered_frame = Frame::read(&archive.join("frame.bin"))?;
    for list in &mut unordered_frame.lists {
        let commands = Cmd::all(&list.commands.0)?;
        list.commands.0.clear();
        for cmd in commands.iter().filter(|cmd| !matches!(cmd, Cmd::Barriers { all }
            if matches!(all.as_slice(), [Barrier::Alias { .. }])))
        {
            cmd.put(&mut list.commands.0);
        }
    }
    let error = validate_archive_at(&unordered_frame, &unordered, &archive).unwrap_err();
    assert!(format!("{error:#}").contains("unordered access to Tile"));

    let mut unordered_remap = Trace::read(&archive)?;
    let remap_wait = unordered_remap.events.iter().position(|event|
        event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0 && matches!(event.op, Op::Wait { .. }))
        .context("captured Compute wait for remap")?;
    unordered_remap.events.remove(remap_wait);
    let error = validate_archive_at(&frame, &unordered_remap, &archive).unwrap_err();
    assert!(format!("{error:#}").contains("unordered access"));

    let producer = trace.events.iter().position(|event|
        event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0 && matches!(event.op, Op::Execute { .. }))
        .context("captured RMW producer queue")?;
    let mut uninitialized = Trace::read(&archive)?;
    let mut empty = frame.heaps.first().context("captured physical heaps")?.clone();
    empty.id = frame.heaps.iter().map(|heap| heap.id).max().context("existing heap identities")? + 1;
    let empty_heap = empty.id;
    frame.heaps.push(empty);
    uninitialized.events.insert(producer, Event {
        queue: trace.events[producer].queue, kind: D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
        op: Op::UpdateTiles { resource: writer, heap: empty_heap, regions: 1, starts: None, sizes: None,
            ranges: 1, range_flags: None, offsets: Some(vec![0]), counts: None, flags: 0 },
    });
    let error = validate_archive_at(&frame, &uninitialized, &archive).unwrap_err();
    assert!(format!("{error:#}").contains("uninitialized physical tile bytes"));
    frame.heaps.pop();
    let Op::UpdateTiles { heap, range_flags, offsets, .. } = &mut uninitialized.events[producer].op else {
        anyhow::bail!("missing injected remap");
    };
    *heap = NONE;
    *range_flags = Some(vec![D3D12_TILE_RANGE_FLAG_NULL.0]);
    *offsets = None;
    let error = validate_archive_at(&frame, &uninitialized, &archive).unwrap_err();
    assert!(format!("{error:#}").contains("accesses an unmapped tile"));

    let producer_list = frame.lists.iter().position(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0)
        .context("captured RMW producer list")?;
    let commands = Cmd::all(&frame.lists[producer_list].commands.0)?;
    let mut missing_barrier = Vec::new();
    for cmd in commands.iter().filter(|cmd| !matches!(cmd, Cmd::Barriers { all }
        if matches!(all.as_slice(), [Barrier::Uav { res, .. }] if *res == writer)))
    {
        cmd.put(&mut missing_barrier);
    }
    frame.lists[producer_list].commands = Blob(missing_barrier);
    let error = validate_archive_at(&frame, &trace, &archive).unwrap_err();
    assert!(format!("{error:#}").contains("UAV"), "{error:#}");
    eprintln!("{name}: reserved root UAV replay matched {} bytes across two physical generations and retained all padding", expected.len());
    Ok(())
}
