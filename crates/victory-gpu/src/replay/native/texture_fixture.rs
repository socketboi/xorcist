use super::*;
use crate::gpu_va::{GpuRead, OrdinarySectionFixture, reserve_buffer_on, warm_ordinary_capture_fixture};
use crate::replay::record::{self, At};
use crate::replay::wire::{Blob, Wire};
use victory_formats::texture::{Dimension, PipeConfig, Swizzle, Texture, TextureDesc};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UINT, DXGI_SAMPLE_DESC};

#[test]
fn volatile_texture_sampling_replays_native_copy_compute_and_direct() -> Result<()> {
    texture_replay(false, "replay::native::texture_fixture::volatile_texture_sampling_replays_native_copy_compute_and_direct")
}

#[test]
fn direct_heap_texture_sampling_replays_native_copy_compute_and_direct() -> Result<()> {
    texture_replay(true, "replay::native::texture_fixture::direct_heap_texture_sampling_replays_native_copy_compute_and_direct")
}

fn texture_replay(bindless: bool, test: &str) -> Result<()> {
    const CHILD: &str = "XORCIST_TEST_TEXTURE_REPLAY";
    if let Some(archive) = debug_fixture_path() {
        replay(&archive, true)?;
        return Ok(());
    }
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", test, "--nocapture"]).env(CHILD, "1").output()?;
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(output.status.success(), "native texture recorder fixture failed: {}", String::from_utf8_lossy(&output.stdout));
        return Ok(());
    }
    let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
        ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
        return Ok(());
    };
    let mut device = None;
    // SAFETY: the hardware adapter remains live.
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
    let device: ID3D12Device = device.context("texture recorder device")?;
    let mut existing = D3D12_FEATURE_DATA_EXISTING_HEAPS::default();
    let mut barriers = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: the feature enums match the SDK output structures.
    let supported = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, (&raw mut existing).cast(), size_of_val(&existing) as u32).is_ok()
            && device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut barriers).cast(), size_of_val(&barriers) as u32).is_ok()
    };
    if crate::pagebuf::tier(&device) < 2 || !supported || !existing.Supported.as_bool() || !barriers.EnhancedBarriersSupported.as_bool() {
        ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
            "mapped texture replay requires tiled resources tier 2, existing heaps and enhanced barriers");
        return Ok(());
    }
    if bindless {
        let mut caps = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        // SAFETY: the feature selector matches this writable SDK structure.
        let supports = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,
            (&raw mut caps).cast(), size_of_val(&caps) as u32) }.is_ok();
        if !supports || caps.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "shader model 6.6 required");
            return Ok(());
        }
    }
    let directory = tempfile::tempdir()?;
    let archive = record::start(record::Settings {
        folder: directory.path().to_owned(), at: At::Trigger, frames: 1, always: false,
    }, &device)?;
    const TILE: u64 = crate::pagebuf::TILE;
    const VA: u64 = 0x30000000;
    const PIXELS: u64 = 24;
    const RETURN_BYTES: u64 = 512;
    const RETURN_OFFSET: u64 = TILE - RETURN_BYTES;
    const SHADER: &str = r#"
Texture2D<uint4> image : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), UAV(u0)")]
[numthreads(3, 2, 1)]
void main(uint2 p : SV_DispatchThreadID) {
    uint4 c = image.Load(int3(p, 0));
    output.Store(4 * (p.y * 3 + p.x), c.x | (c.y << 8) | (c.z << 16) | (c.w << 24));
}
"#;
    const UPDATE: &str = r#"
RWTexture2D<uint4> image : register(u0);
cbuffer Update : register(b0) { uint increment; uint apply_xor; };
[RootSignature("DescriptorTable(UAV(u0, offset=1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), RootConstants(num32BitConstants=2, b0)")]
[numthreads(3, 2, 1)]
void main(uint2 p : SV_DispatchThreadID) {
    uint4 c = image[p];
    if (apply_xor != 0) c.y ^= c.x;
    c.x = (c.x + increment) & 255;
    image[p] = c;
}
"#;
    let direct = SHADER.replace("Texture2D<uint4> image : register(t0);", "cbuffer Index : register(b3, space2) { uint physical; };")
        .replace("DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), UAV(u0)",
            "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1, b3, space=2), UAV(u0)")
        .replace("    uint4 c = image.Load", "    Texture2D<uint4> image = ResourceDescriptorHeap[physical >> 5];\n    uint4 c = image.Load");
    let (source, target) = if bindless { (direct.as_str(), "cs_6_6") } else { (SHADER, "cs_6_0") };
    let code = crate::hlsl::dxc_compile_for("native texture recorder", source, "main", target)?;
    let update_code = crate::hlsl::dxc_compile_for("native texture UAV recorder", UPDATE, "main", "cs_6_0")?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 3, Height: 2,
        DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let (footprints, size) = gpu::footprints(&device, &desc, 0, 1);
    let footprint = footprints[0];
    let returned = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: RETURN_OFFSET, ..footprint };
    ensure!(size <= TILE, "test texture footprint exceeds one physical tile");
    let guest = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d, width: 3, height: 2, depth_or_array: 1, mips: 1,
        format: DXGI_FORMAT_R8G8B8A8_UINT.0 as u32, samples: 1, swizzle: Swizzle::SW_64KB_R_X,
    }).map_err(|why| anyhow::anyhow!("could not create fixture guest layout: {why:?}"))?;
    let mut layout = guest.planes[0].layout.clone();
    layout.configure_xor(PipeConfig::Pipes32Packers8);
    ensure!(layout.size == TILE && layout.xor_equation().is_some(), "fixture requires one XOR-mapped tile");
    let raw = crate::gpudetile::layout_metadata(&layout, 0);
    let jobs = crate::gpudetile::jobs(&layout, &footprints, &[2], 1, &raw)
        .context("could not plan native detile")?;
    let source = reserve_buffer_on(&device, VA, 2 * TILE, false).context("GPU XMem source")?;
    let alias = reserve_buffer_on(&device, VA + 2 * TILE, TILE, false).context("retile source alias")?;
    let mut xmem = OrdinarySectionFixture::new(2);
    let alias_cpu = xmem.alias_address();
    let (output, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, PIXELS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let (linear, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, size.next_multiple_of(4), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let (metadata, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, raw.bytes, D3D12_RESOURCE_FLAG_NONE)?;
    let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, PIXELS * 2, D3D12_RESOURCE_FLAG_NONE)?;
    let (physical_readback, physical_data) =
        gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, RETURN_BYTES * 2, D3D12_RESOURCE_FLAG_NONE)?;
    record::name(&readback, "texture flight outputs");
    record::name(&physical_readback, "texture copies and padding");
    let expected: Vec<u8> = (0..PIXELS * 2).map(|i| (i * 13 + 19) as u8).collect();
    let transformed: Vec<u8> = expected.iter().enumerate()
        .map(|(i, value)| match i % 4 {
            0 => value.wrapping_add(3),
            1 => value ^ expected[i - 1].wrapping_add(1),
            _ => *value,
        }).collect();
    let mut physical_expected = vec![0xcc; (RETURN_BYTES * 2) as usize];
    for (image, texels) in transformed.chunks_exact(PIXELS as usize).enumerate() {
        for (row, pixels) in texels.chunks_exact(12).enumerate() {
            let at = image * RETURN_BYTES as usize + row * footprint.Footprint.RowPitch as usize;
            physical_expected[at..at + 12].copy_from_slice(pixels);
        }
    }
    let mut seed = vec![0xcc; (2 * TILE) as usize];
    for (physical, texels) in seed.chunks_exact_mut(TILE as usize).zip(expected.chunks_exact(PIXELS as usize)) {
        layout.tile(physical, 0, 0, texels, 12, 24)
            .map_err(|why| anyhow::anyhow!("could not tile fixture input: {why:?}"))?;
        assert!(physical[RETURN_OFFSET as usize..].iter().all(|&b| b == 0xcc));
    }
    let changed_texel = layout.offset(0, 0, 0, 0)
        .map_err(|why| anyhow::anyhow!("could not address fixture texel: {why:?}"))? as usize;
    seed[TILE as usize + changed_texel..TILE as usize + changed_texel + 4].fill(0x7f);
    xmem.write(0, &seed);

    // SAFETY: the fixture owns and retains all native command objects and
    // resources through the completion marker for each submission.
    unsafe {
        let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind, ..Default::default()
        });
        let (direct, compute, copy) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?,
            queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?, queue(D3D12_COMMAND_LIST_TYPE_COPY)?);
        warm_ordinary_capture_fixture(&device, &direct, &[(&source, xmem.address(0)), (&alias, alias_cpu)])?;
        {
            // A GPU-only upload destination makes the immutable layout bytes
            // part of the recorder's initial snapshot.
            let (staging, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, raw.bytes, D3D12_RESOURCE_FLAG_NONE)?;
            mapped.write_bytes(0, raw.bytes as usize);
            crate::gpudetile::write_tables(&layout, &raw, mapped);
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.CopyBufferRegion(&metadata, 0, &staging, 0, raw.bytes);
            list.Close()?;
            direct.ExecuteCommandLists(&[Some(list.cast()?)]);
            Worker::new(&device, &direct)?.idle()?;
        }
        let texture = || -> Result<ID3D12Resource> {
            let mut resource = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource,
            )?;
            resource.context("flight texture")
        };
        // One volatile texture was initialized on the live device before
        // capture. No in-window detile or copy can supply its first UAV read.
        let initial_image = if bindless { None } else {
            let resource = texture()?;
            let (staging, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE)?;
            for (row, pixels) in expected[..PIXELS as usize].chunks_exact(12).enumerate() {
                let at = footprint.Offset as usize + row * footprint.Footprint.RowPitch as usize;
                std::ptr::copy_nonoverlapping(pixels.as_ptr(), mapped.add(at), pixels.len());
            }
            Worker::new(&device, &direct)?.run(|list| {
                let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
                list.ResourceBarrier(&[gpu::transition(&resource, 0, 0, copy_dest)]);
                list.CopyTextureRegion(&gpu::sub_location(&resource, 0), 0, 0, 0,
                    &gpu::placed_location(&staging, footprint), None);
                list.ResourceBarrier(&[gpu::transition(&resource, 0, copy_dest, 0)]);
            })?;
            record::name(&resource, "preexisting volatile texture");
            Some(resource)
        };
        record::begin_native_workload()?;
        let detiler = crate::gpudetile::make(&device)?;
        let images = [initial_image.map_or_else(texture, Ok)?, texture()?];
        record::name(&images[1], "rebound texture");
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: if bindless { 17 } else { 2 },
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
        })?;
        let samplers: Option<ID3D12DescriptorHeap> = if bindless {
            Some(device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
            })?)
        } else {
            None
        };
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        let update_root: ID3D12RootSignature = device.CreateRootSignature(0, &update_code)?;
        let update_pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&update_root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: update_code.as_ptr().cast(), BytecodeLength: update_code.len() },
            ..Default::default()
        })?;
        let make_list = |kind| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list = device.CreateCommandList(0, kind, &allocator, None)?;
            Ok((allocator, list))
        };
        let (_compute_alloc, sample) = make_list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let bound = [Some(heap.clone()), samplers.clone()];
        sample.SetDescriptorHeaps(&bound[..1 + usize::from(samplers.is_some())]);
        sample.SetComputeRootSignature(&root);
        sample.SetPipelineState(&pso);
        let srv_index = if bindless { 5 } else { 0 };
        if bindless {
            sample.SetComputeRoot32BitConstant(0, srv_index << 5, 0);
        } else {
            sample.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        }
        sample.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
        sample.ResourceBarrier(&[gpu::transition(&output, ALL, 0, uav)]);
        sample.Dispatch(1, 1, 1);
        sample.ResourceBarrier(&[gpu::transition(&output, ALL, uav, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)]);
        sample.Close()?;
        let filled: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let shaded: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let consumed: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let stored: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let refreshed: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let mut retirement = Worker::new(&device, &direct)?;
        let mut upload = None;
        for (i, image) in images.iter().enumerate() {
            let point = i as u64 + 1;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UINT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let mut srv_handle = heap.GetCPUDescriptorHandleForHeapStart();
            srv_handle.ptr += stride * srv_index as usize;
            device.CreateShaderResourceView(image, (i != 0).then_some(&view), srv_handle);
            let uav_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UINT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            let mut uav_handle = heap.GetCPUDescriptorHandleForHeapStart();
            uav_handle.ptr += stride;
            device.CreateUnorderedAccessView(image, None::<&ID3D12Resource>, Some(&uav_view), uav_handle);
            if let Some(samplers) = &samplers {
                let mut handle = samplers.GetCPUDescriptorHandleForHeapStart();
                handle.ptr += 3 * device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
                let mode = if i == 0 { D3D12_TEXTURE_ADDRESS_MODE_CLAMP } else { D3D12_TEXTURE_ADDRESS_MODE_WRAP };
                device.CreateSampler(&D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT, AddressU: mode, AddressV: mode, AddressW: mode,
                    MaxAnisotropy: 1, ComparisonFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default()
                }, handle);
            }
            if i != 0 {
                xmem.write(TILE as usize + changed_texel, &expected[PIXELS as usize..PIXELS as usize + 4]);
                GpuRead { target: source.clone(), offset: TILE, bytes: TILE }.refresh(&device, &mut upload)?;
                direct.ExecuteCommandLists(&[Some(upload.as_ref().context("second texture XMem refresh")?.close()?)]);
                direct.Signal(&refreshed, 1)?;
                copy.Wait(&refreshed, 1)?;
                crate::gpu_va::remap_capture_alias(&copy, alias.buffer().unwrap(), &source, 1);
            }
            let pages = alias.buffer().unwrap();
            let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
            let initialize = if bindless || i != 0 {
                let (allocator, list) = make_list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                crate::gpudetile::record_reserved(&list.cast()?, &detiler, pages, 0, true, &metadata, &linear, &jobs);
                list.ResourceBarrier(&[gpu::transition(image, 0, 0, copy_dest)]);
                list.CopyTextureRegion(&gpu::sub_location(image, 0), 0, 0, 0,
                    &gpu::placed_location(&linear, footprint), None);
                list.ResourceBarrier(&[gpu::transition(image, 0, copy_dest, 0)]);
                list.Close()?;
                Some((allocator, list))
            } else {
                None
            };
            let (_store_alloc, store) = make_list(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32;
            store.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(pages), gpu::transition(pages, ALL, 0, copy_dest)]);
            store.CopyTextureRegion(&gpu::placed_location(pages, returned), 0, 0, 0,
                &gpu::sub_location(image, 0), None);
            store.ResourceBarrier(&[gpu::transition(pages, ALL, copy_dest, 0)]);
            store.ResourceBarrier(&[gpu::transition(pages, ALL, 0, copy_source)]);
            store.CopyBufferRegion(&physical_readback, i as u64 * RETURN_BYTES, pages, returned.Offset, RETURN_BYTES);
            store.ResourceBarrier(&[gpu::transition(pages, ALL, copy_source, 0)]);
            store.Close()?;
            let (_direct_alloc, read) = make_list(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            read.CopyBufferRegion(&readback, i as u64 * PIXELS, &output, 0, PIXELS);
            read.Close()?;
            let (_update_alloc, update) = make_list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            update.ResourceBarrier(&[gpu::transition(image, 0, 0, uav)]);
            update.SetDescriptorHeaps(&[Some(heap.clone())]);
            update.SetComputeRootSignature(&update_root);
            update.SetPipelineState(&update_pso);
            update.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            update.SetComputeRoot32BitConstants(1, 2, [1u32, 0].as_ptr().cast(), 0);
            update.Dispatch(1, 1, 1);
            update.ResourceBarrier(&[super::super::play::uav_barrier(Some(image))]);
            update.SetComputeRoot32BitConstant(1, 2, 0);
            update.SetComputeRoot32BitConstant(1, 1, 1);
            update.Dispatch(1, 1, 1);
            update.ResourceBarrier(&[gpu::transition(image, 0, uav, D3D12_RESOURCE_STATE_COMMON.0 as u32)]);
            update.Close()?;
            // Associate the mapping queue's release with its fence before
            // issuing the dependent Compute wait and alias activation.
            copy.Signal(&filled, point)?;
            direct.Wait(&shaded, point)?;
            direct.ExecuteCommandLists(&[Some(read.cast()?)]);
            direct.Signal(&consumed, point)?;
            if i != 0 {
                compute.Wait(&consumed, point - 1)?;
            }
            compute.Wait(&filled, point)?;
            let mut work = Vec::new();
            if let Some((_, list)) = &initialize { work.push(Some(list.cast()?)); }
            work.extend([Some(update.cast()?), Some(sample.cast()?)]);
            compute.ExecuteCommandLists(&work);
            compute.Signal(&shaded, point)?;
            copy.Wait(&shaded, point)?;
            copy.ExecuteCommandLists(&[Some(store.cast()?)]);
            copy.Signal(&stored, point)?;
            direct.Wait(&stored, point)?;
            let (_order_alloc, order) = make_list(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            // The producer wrote through `alias`, while this scope names
            // the same physical page through the original reservation.
            record::mapped_page_order(&order, &GpuRead {
                target: source.clone(), offset: i as u64 * TILE, bytes: TILE,
            });
            order.Close()?;
            direct.ExecuteCommandLists(&[Some(order.cast()?)]);
            retirement.idle()?;
        }
        assert_eq!(record::finish_native_workload()?, archive);
        assert_eq!(std::slice::from_raw_parts(data, transformed.len()), transformed.as_slice());
        assert_eq!(std::slice::from_raw_parts(physical_data, physical_expected.len()), physical_expected.as_slice());
    }
    record::unhook(&device);
    let mut frame = Frame::read(&archive.join("frame.bin"))?;
    let mut trace = Trace::read(&archive)?;
    let result = replay(&archive, false)?;
    assert_eq!((result.queues, result.batches), (3, 9));
    let readback = frame.resources.iter().find(|r| r.name == "texture flight outputs").unwrap().id;
    let physical = frame.resources.iter().find(|r| r.name == "texture copies and padding").unwrap().id;
    assert_eq!(result.readbacks, vec![(readback, blake3::hash(&transformed).to_hex().to_string()),
        (physical, blake3::hash(&physical_expected).to_hex().to_string())]);
    verify_fixture_debug(&archive, test)?;
    if !bindless {
        let initial = frame.resources.iter().find(|r| r.name == "preexisting volatile texture")
            .context("missing live texture")?;
        assert!(!initial.late);
        let id = initial.id;
        let mut missing = frame.clone();
        let initial = missing.contents.iter().find(|content| content.res == id)
            .context("missing initial volatile texture bytes")?;
        assert_eq!((initial.first, initial.count, initial.len), (0, 1, size));
        missing.contents.retain(|content| content.res != id);
        let error = validate_archive_at(&missing, &trace, &archive).unwrap_err();
        assert!(format!("{error:#}").contains("requires a complete initial snapshot"));
        eprintln!("{name}: restored live texture footprint {size} bytes before volatile UAV read-modify-write");
    }
    if bindless {
        let samplers = frame.descriptor_heaps.iter().find(|heap| heap.kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0)
            .context("missing bound sampler heap")?;
        assert_eq!(samplers.count, 4);
        assert_eq!(frame.submits.iter().flat_map(|batch| &batch.views)
            .filter(|(heap, index, view)| *heap == samplers.id && *index == 3 && view.kind == slot::SAMPLER).count(), 2);
        let sample = frame.lists.iter().position(|list| Cmd::all(&list.commands.0).is_ok_and(|commands|
            commands.iter().any(|cmd| matches!(cmd, Cmd::Constants { values, .. } if values == &[5 << 5]))))
            .context("missing directly indexed sampling list")?;
        let commands = Cmd::all(&frame.lists[sample].commands.0)?;
        for (index, error) in [(6, "direct slot 6"), (17, "exceeds the captured heap extent")] {
            let mut altered = Vec::new();
            for mut cmd in commands.iter().cloned() {
                if let Cmd::Constants { values, .. } = &mut cmd {
                    values[0] = index << 5;
                }
                cmd.put(&mut altered);
            }
            let original = std::mem::replace(&mut frame.lists[sample].commands, Blob(altered));
            let invalid = validate_archive_at(&frame, &trace, &archive).unwrap_err();
            assert!(format!("{invalid:#}").contains(error));
            frame.lists[sample].commands = original;
        }
        let mut duplicate_heap = Vec::new();
        for mut cmd in commands {
            if let Cmd::Heaps { heaps } = &mut cmd {
                heaps.push(heaps[0]);
            }
            cmd.put(&mut duplicate_heap);
        }
        let original = std::mem::replace(&mut frame.lists[sample].commands, Blob(duplicate_heap));
        let invalid = validate_archive_at(&frame, &trace, &archive).unwrap_err();
        assert!(format!("{invalid:#}").contains("multiple shader-visible heaps of the same kind"));
        frame.lists[sample].commands = original;
    }
    let order_lists: Vec<_> = frame.lists.iter().enumerate().filter_map(|(id, list)| {
        let commands = Cmd::all(&list.commands.0).ok()?;
        matches!(commands.as_slice(), [Cmd::MappedPageOrder { bytes: TILE, .. }]).then_some(id as u32)
    }).collect();
    assert_eq!(order_lists.len(), 2);
    let order_submit = trace.events.iter().position(|event| matches!(event.op, Op::Execute { batch: Some(batch), .. }
        if frame.submits[batch as usize].lists.contains(&order_lists[0]))).context("missing order-only submission")?;
    let order_wait = (0..order_submit).rev().find(|&at| trace.events[at].queue == trace.events[order_submit].queue
        && matches!(trace.events[at].op, Op::Wait { .. })).context("missing physical producer wait")?;
    let wait = trace.events.remove(order_wait);
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("unordered access to Tile"));
    trace.events.insert(order_wait, wait);
    let consumer_wait = trace.events.iter().position(|event|
        event.kind == D3D12_COMMAND_LIST_TYPE_DIRECT.0 && matches!(event.op, Op::Wait { .. }))
        .context("missing Direct wait for texture sampling")?;
    let wait = trace.events.remove(consumer_wait);
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("unordered access"));
    trace.events.insert(consumer_wait, wait);
    let remap = trace.events.iter().position(|event| matches!(event.op, Op::UpdateTiles { .. }))
        .context("missing physical remap")?;
    let refresh_wait = (0..remap).rev().find(|&at|
        trace.events[at].queue == trace.events[remap].queue && matches!(trace.events[at].op, Op::Wait { .. }))
        .context("missing remap wait for updated tile")?;
    let wait = trace.events.remove(refresh_wait);
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("unordered access"));
    trace.events.insert(refresh_wait, wait);
    let detile_list = frame.lists.iter().position(|list|
        Cmd::all(&list.commands.0).is_ok_and(|commands| commands.iter().any(|cmd|
            matches!(cmd, Cmd::BufferBarriers { groups } if groups.iter().flatten().any(|barrier|
                barrier.access_after == D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0)))))
        .context("missing scoped native detile")?;
    let commands = Cmd::all(&frame.lists[detile_list].commands.0)?;
    let mut unscoped = Vec::new();
    for cmd in &commands {
        if !matches!(cmd, Cmd::BufferBarriers { .. }) {
            cmd.put(&mut unscoped);
        }
    }
    let scoped = std::mem::replace(&mut frame.lists[detile_list].commands, Blob(unscoped));
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("reserved buffer SRV requires an enhanced Compute scope"));
    frame.lists[detile_list].commands = scoped;
    let update_list = frame.lists.iter().position(|list|
        Cmd::all(&list.commands.0).is_ok_and(|commands| commands.iter().any(|cmd|
            matches!(cmd, Cmd::Barriers { all } if all.iter().any(|barrier| matches!(barrier, Barrier::Uav { .. }))))))
        .context("missing texture update list")?;
    let commands = Cmd::all(&frame.lists[update_list].commands.0)?;
    let mut without_ordering = Vec::new();
    for cmd in &commands {
        if !matches!(cmd, Cmd::Barriers { all } if all.iter().any(|barrier| matches!(barrier, Barrier::Uav { .. }))) {
            cmd.put(&mut without_ordering);
        }
    }
    let ordered = std::mem::replace(&mut frame.lists[update_list].commands, Blob(without_ordering));
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("without a recorded ordering barrier"));
    frame.lists[update_list].commands = ordered;
    let rebound = frame.resources.iter().find(|r| r.name == "rebound texture").unwrap().id;
    let missing = |cmd: &Cmd| matches!(cmd, Cmd::CopyTexture { dst: Loc::Sub { res, .. }, .. } if *res == rebound);
    let mut removed = false;
    for list in &mut frame.lists {
        let mut commands = Cmd::all(&list.commands.0)?;
        if commands.iter().any(missing) {
            commands.retain(|cmd| !missing(cmd));
            let mut replacement = Vec::new();
            for cmd in commands { cmd.put(&mut replacement); }
            list.commands = Blob(replacement);
            removed = true;
        }
    }
    assert!(removed);
    assert!(format!("{:#}", validate_archive_at(&frame, &trace, &archive).unwrap_err()).contains("reads uninitialized Texture2D"));
    eprintln!("{name}: Copy, Compute and Direct replay matched both Texture2D flights and preserved 1024 bytes of physical output and padding");
    Ok(())
}
