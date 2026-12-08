//! The D16 producer is a full Clear on the native DSV. Exercise a
//! partial Mesh Draw through the guest vtable and compare the entire physical
//! allocation after both same-list and separately submitted producers.

use super::{KIB_64, ResourceDesc, RESOURCE_IIDS, mapped_htile, mapped_texture_planes, physical_fast_clear_range};
use crate::{console::Console, memcalls::sys as mem};
use crate::object::{Iid, This, guid, slot};
use anyhow::{Context, ensure};
use std::ffi::c_void;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT_S8X24_UINT};
use windows::core::Interface;

struct Guest(This);

impl Drop for Guest {
    fn drop(&mut self) {
        slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
    }
}

#[test]
#[ignore = "requires a physical mesh-capable adapter and DXC"]
fn non_tc_d16_mesh_publishes_depth_and_htile() -> anyhow::Result<()> {
    d16_mesh_publishes_depth_and_htile(Console::SeriesS, false)
}

#[test]
#[ignore = "requires a physical mesh-capable adapter and DXC"]
fn section_d16_mesh_publishes_depth_and_htile() -> anyhow::Result<()> {
    d16_mesh_publishes_depth_and_htile(Console::SeriesS, true)
}

#[test]
#[ignore = "requires a physical mesh-capable adapter and DXC in Direct mode"]
fn series_x_texture_compatible_d16_clear_publishes_htile() -> anyhow::Result<()> {
    ensure!(!crate::list::thin::on(), "requires Direct");
    d16_mesh_publishes_depth_and_htile(Console::SeriesX, false)
}

#[test]
#[ignore = "requires native Direct D3D12 depth/stencil and enhanced barriers"]
fn series_x_d32s8_copy_source_preserves_both_planes_and_htile() -> anyhow::Result<()> {
    crate::console::set(Console::SeriesX);
    crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
    ensure!(!crate::list::thin::on(), "requires Direct");
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software, "requires a hardware adapter");
    let _ = host.log_messages();
    let null: This = std::ptr::null();
    let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
    let desc = ResourceDesc { dimension: 3, alignment: 0, width: 2560, height: 1440, depth_or_array_size: 1,
        mip_levels: 1, format: 19, sample_count: 1, sample_quality: 0, layout: 0, flags: 0x0480_0002 };
    let clear_value = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0x5d } },
    };
    let span = 306 * KIB_64 as usize;
    // SAFETY: the test owns the backing, its guest objects and the output
    // buffers through the synchronously waited Direct submission.
    unsafe {
        let base = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT | 0x20_0000, mem::PAGE_READWRITE);
        ensure!(!base.is_null(), "private XMem allocation");
        crate::watch::title_xmem_committed(base as usize, span);
        crate::watch::title_write_watch_reserved(base as usize, span);
        std::ptr::write_bytes(base.cast::<u8>(), 0x9b, span);
        let mut device = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), 0);
        let device = Guest(device);
        let x1 = slot::<extern "system" fn(This, u64, *const ResourceDesc, u32, *const c_void, *const Iid, *mut This) -> i32>(device.0, 0x428);
        let mut resource = null;
        assert_eq!(x1(device.0, base as u64, &desc, 6, (&raw const clear_value).cast(), &RESOURCE_IIDS[0], &mut resource), 0);
        let resource = Guest(resource);
        let metadata = physical_fast_clear_range(resource.0).context("physical D32S8 HTile")?;
        assert_eq!(metadata.bytes, 393_216);
        assert_eq!(metadata.target.size(), span as u64);
        assert!(super::physical_depth_copy_source_profile(resource.0));
        let mut heap = null;
        let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), 0);
        let heap = Guest(heap);
        let handle = crate::descriptor::heap(heap.0).start;
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
        crate::descriptor::create_dsv(null, resource.0, (&raw const dsv).cast(), handle);
        let (mut allocator, mut list) = (null, null);
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), 0);
        let allocator = Guest(allocator);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null, &iid(ID3D12GraphicsCommandList::IID), &mut list), 0);
        let list = Guest(list);
        let barrier = |sync, access, layouts| {
            let entry = [sync, access, layouts, resource.0 as u64, u64::from(u32::MAX), 0, 0, 0];
            let group = [0x1_0000_0001u64, entry.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(list.0, 0x490)(list.0, 1, group.as_ptr().cast());
        };
        barrier(0x20_0000_1000, 0x20_0000_0080, 0x4_0000_0006);
        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const c_void)>(list.0, 0x198)(
            list.0, handle, 3, 1.0, 0x5d, 0, null.cast());
        barrier(0x1000_0000_0020, 0x80_0000_0020, 0x6_0000_0004);
        barrier(0x200_0000_1000, 0x800_0000_0080, 0x7_0000_0006);
        let target_desc = ResourceDesc { format: 39, flags: 0x8030_0002, ..desc };
        let target_span = 240 * KIB_64 as usize;
        let target_base = mem::VirtualAlloc(null.cast(), target_span, mem::MEM_RESERVE | mem::MEM_COMMIT | 0x20_0000, mem::PAGE_READWRITE);
        ensure!(!target_base.is_null(), "plain depth allocation");
        crate::watch::title_xmem_committed(target_base as usize, target_span);
        crate::watch::title_write_watch_reserved(target_base as usize, target_span);
        let mut target = null;
        assert_eq!(super::create_at_address(device.0, target_base as u64, &target_desc, u32::MAX,
            null.cast(), &RESOURCE_IIDS[0], &mut target), 0);
        let target = Guest(target);
        assert!(!mapped_htile(target.0));
        let alias_desc = ResourceDesc { format: 41, flags: 0, ..target_desc };
        let alias_words = (&raw const alias_desc).cast::<[u32; 14]>().read_unaligned();
        let alias = super::texture_at(target_base as u64, &alias_words).context("placed R32_FLOAT alias")?;
        let alias_texture = super::host_copy(alias).context("native R32_FLOAT alias")?;
        assert!(!alias_texture.texture.GetDesc().Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
        assert!(super::placed_twins(target.0).iter().any(|&(resource, _)| resource == alias));
        let src = crate::list::CopyLocation::test_subresource(resource.0, 0);
        let dst = crate::list::CopyLocation::test_subresource(target.0, 0);
        let copy = slot::<extern "system" fn(This, *const crate::list::CopyLocation, u32, u32, u32,
            *const crate::list::CopyLocation, *const [u32; 6])>(list.0, 0x80);
        copy(list.0, &dst, 0, 0, 0, &src, std::ptr::null());
        let texture = super::host_copy(resource.0).context("native DSV")?;
        let target_texture = super::host_copy(target.0).context("native plain depth")?;
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut bytes = 0;
        host.device.GetCopyableFootprints(&texture.texture.GetDesc(), 0, 2, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
        let planes = host.read_back(bytes).context("depth and stencil readback")?;
        let mut target_footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        host.device.GetCopyableFootprints(&target_texture.texture.GetDesc(), 0, 1, 0, Some(&mut target_footprint), None, None, Some(&mut bytes));
        let target_depth = host.read_back(bytes).context("copied depth readback")?;
        let mut alias_footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        host.device.GetCopyableFootprints(&alias_texture.texture.GetDesc(), 0, 1, 0, Some(&mut alias_footprint), None, None, Some(&mut bytes));
        let alias_depth = host.read_back(bytes).context("alias depth readback")?;
        let htile = host.read_back(metadata.bytes).context("HTile readback")?;
        let (sample_dest, metadata_dest) = (planes.resource().clone(), htile.resource().clone());
        let target_readback = target_depth.resource().clone();
        let target_at = target.0 as usize;
        let alias_readback = alias_depth.resource().clone();
        let alias_at = alias as usize;
        let native_read = metadata.clone();
        assert!(crate::list::external(list.0, Box::new(move |native| {
            native.keep(&texture.texture);
            native.keep(&sample_dest);
            native.keep(&metadata_dest);
            let buffer = native_read.target.buffer().expect("HTile backing buffer");
            let enhanced = native.list7().expect("enhanced copy barriers");
            crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            native.list.CopyBufferRegion(&metadata_dest, 0, buffer, native_read.offset, native_read.bytes);
            crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            native.defer_native_read(native_read);
            for (plane, footprint) in footprints.iter().enumerate() {
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture.texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: plane as u32 },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&sample_dest), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                };
                native.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            for (resource, texture, readback, footprint) in [
                (target_at, &target_texture.texture, &target_readback, target_footprint),
                (alias_at, &alias_texture.texture, &alias_readback, alias_footprint),
            ] {
                native.keep(readback);
                crate::list::ensure_state(native, resource as This, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                native.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            false
        })));
        barrier(0x1000_0000_0200, 0x80_0000_0800, 0x6_0000_0007);
        assert_eq!(slot::<extern "system" fn(This) -> i32>(list.0, 0x48)(list.0), 0);
        let before = crate::host::submissions().0;
        host.execute_guest_sync(&[list.0]);
        assert!(crate::host::submissions().1 > before);
        for (index, footprint) in footprints.iter().enumerate() {
            for y in 0..desc.height as usize {
                let row = planes.data().add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize);
                if index == 0 {
                    assert!(std::slice::from_raw_parts(row.cast::<f32>(), desc.width as usize).iter().all(|&depth| depth == 1.0));
                } else {
                    assert!(std::slice::from_raw_parts(row, desc.width as usize).iter().all(|&stencil| stencil == 0x5d));
                }
            }
        }
        for (readback, footprint) in [(target_depth, target_footprint), (alias_depth, alias_footprint)] {
            for y in 0..desc.height as usize {
                let row = readback.data().add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize);
                assert!(std::slice::from_raw_parts(row.cast::<f32>(), desc.width as usize).iter().all(|&depth| depth == 1.0));
            }
        }
        use victory_formats::htile::{Mode, Update};
        let update = Update::fast_clear(Mode::Vrs4, Some(1.0), true).context("full clear HTile encoding")?;
        let expected = 0x9b9b_9b9b & !update.mask | update.value;
        let words = std::slice::from_raw_parts(htile.data().cast::<u32>(), metadata.bytes as usize / 4);
        assert!(words.iter().all(|&word| word == expected), "physical HTile changed across COPY_SOURCE");
        ensure!(host.log_messages().is_none(), "D3D12 debug-layer messages during the copy");
    }
    eprintln!("{adapter}: D32S8 copied depth to R32, preserved stencil and physical HTile");
    Ok(())
}

fn d16_mesh_publishes_depth_and_htile(console: Console, section_backing: bool) -> anyhow::Result<()> {
    crate::console::set(console);
    crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software && host.mesh_shaders(), "physical mesh-capable adapter required");
    let ms = crate::hlsl::dxc_compile_for("depth-only test mesh", r#"
struct Vertex { float4 position : SV_Position; };
[RootSignature("")]
[OutputTopology("triangle")]
[numthreads(1,1,1)]
void main(out vertices Vertex verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    verts[0].position = float4(-1, -1, 0.25, 1);
    verts[1].position = float4(-1,  3, 0.25, 1);
    verts[2].position = float4( 3, -1, 0.25, 1);
    tris[0] = uint3(0, 1, 2);
}
"#, "main", "ms_6_5")?;
    let pipeline = Guest(crate::pipeline::depth_mesh_fixture(&ms).context("test mesh PSO")?);
    assert!(crate::pipeline::depth_stencil_state(pipeline.0).is_some());
    let thin = crate::list::thin::on();
    assert_eq!(thin, crate::list::thin::wanted());

    let null: This = std::ptr::null();
    let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
    let (width, height, pages, htile_bytes, flags) = match (console, section_backing) {
        (Console::SeriesX, _) => (1024, 4096, 132, 262_144, 0x0080_0002),
        (Console::SeriesS, true) => (640, 2560, 63, 163_840, 0x0180_0002),
        (Console::SeriesS, false) => (32, 8, 2, 16_384, 2),
    };
    let span = pages as usize * KIB_64 as usize;
    let desc = ResourceDesc { dimension: 3, alignment: 0, width: u64::from(width), height, depth_or_array_size: 1,
        mip_levels: 1, format: 53, sample_count: 1, sample_quality: 0, layout: 0,
        flags };
    let clear_value = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_D16_UNORM,
        Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 } },
    };
    // SAFETY: the test owns the native allocation, guest objects and all
    // referenced descriptors up to process exit. The clear is observed after its fence.
    unsafe {
        let mut section = section_backing.then(|| crate::gpu_va::OrdinarySectionFixture::new(pages));
        let (base, observed) = if let Some(section) = &mut section {
            section.write(0, &vec![0x9b; span]);
            (section.address(0), section.alias_address() as *const u8)
        } else {
            let base = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT | 0x20_0000, mem::PAGE_READWRITE);
            ensure!(!base.is_null(), "private XMem allocation");
            crate::watch::title_xmem_committed(base as usize, span);
            crate::watch::title_write_watch_reserved(base as usize, span);
            std::ptr::write_bytes(base.cast::<u8>(), 0x9b, span);
            (base as u64, base.cast::<u8>().cast_const())
        };
        let mut device = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), 0);
        let device = Guest(device);
        let x1 = slot::<extern "system" fn(This, u64, *const ResourceDesc, u32, *const c_void, *const Iid, *mut This) -> i32>(device.0, 0x428);
        let mut resource = null;
        assert_eq!(x1(device.0, base, &desc, 6, (&raw const clear_value).cast(), &RESOURCE_IIDS[0], &mut resource), 0);
        let resource = Guest(resource);
        assert!(mapped_htile(resource.0));
        let metadata = physical_fast_clear_range(resource.0).context("physical HTile")?;
        assert_eq!(metadata.bytes, htile_bytes);
        assert_eq!(metadata.target.is_section_texture(), section_backing);
        assert_eq!(metadata.target.private_shadow().is_some(), !section_backing);
        let planes = mapped_texture_planes(resource.0).context("D16 backing")?;
        assert_eq!(planes.len(), 1);
        let mut heap = null;
        let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), 0);
        let heap = Guest(heap);
        let handle = crate::descriptor::heap(heap.0).start;
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D16_UNORM,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
        crate::descriptor::create_dsv(null, resource.0, (&raw const dsv).cast(), handle);
        let mut allocator = null;
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), 0);
        let allocator = Guest(allocator);
        let make_list = || {
            let mut list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut list), 0);
            Guest(list)
        };
        let clear = make_list();
        let barrier = [0x20_0000_1000u64, 0x20_0000_0080, 0x4_0000_0006,
            resource.0 as u64, u64::from(u32::MAX), 0, 0, 0];
        let group = [0x1_0000_0001u64, barrier.as_ptr() as u64];
        slot::<extern "system" fn(This, u32, *const u8)>(clear.0, 0x490)(clear.0, 1, group.as_ptr().cast());
        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const c_void)>(clear.0, 0x198)(
            clear.0, handle, 1, 1.0, 0, 0, null.cast());
        let close = |list| assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        close(clear.0);
        let (mut queue, mut fence) = (null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), 0);
        let queue = Guest(queue);
        assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), 0);
        let fence = Guest(fence);
        let execute = slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50);
        execute(queue.0, 1, &clear.0);
        assert_eq!(slot::<extern "system" fn(This, This, u64) -> i32>(queue.0, 0x80)(queue.0, fence.0, 1), 0);
        assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> i32>(fence.0, 0x48)(fence.0, 1, std::ptr::null_mut()), 0);
        let read = host.read_back(metadata.bytes).context("physical metadata readback")?;
        let copy = host.new_list()?;
        let source = metadata.target.buffer().context("private HTile buffer")?;
        let enhanced = copy.list7().context("native copy barriers")?;
        crate::list::native_copy_barrier(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
        copy.list.CopyBufferRegion(read.resource(), 0, source, metadata.offset, metadata.bytes);
        crate::list::native_copy_barrier(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
        copy.defer_native_read(metadata.clone());
        copy.close();
        host.execute(&[&copy]);
        let words = std::slice::from_raw_parts(read.data().cast::<u32>(), metadata.bytes as usize / 4);
        // The Gen9 DevPC full-Clear command supplied this RMW mask and value.
        let expected = 0xfffc_0000 | (0x9b9b_9b9b & !0xffff_f00f);
        ensure!(words.iter().all(|&word| word == expected), "physical HTile after Clear: expected {expected:#010x}, first {:?}", words.first());
        let clear_bytes = std::slice::from_raw_parts(observed, span);
        assert!(clear_bytes[metadata.bytes as usize..].iter().all(|&byte| byte == 0x9b));
        let clear_bytes = clear_bytes.to_vec();
        let layout = super::texture_layout(&desc).context("Gen9 D16 layout")?.htile.context("Gen9 metadata layout")?;
        let signal = slot::<extern "system" fn(This, This, u64) -> i32>(queue.0, 0x80);
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> i32>(fence.0, 0x48);
        for right_half in [false, true] {
            let draw = make_list();
            if !right_half {
                slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const c_void)>(draw.0, 0x198)(
                    draw.0, handle, 1, 1.0, 0, 0, null.cast());
            }
            slot::<extern "system" fn(This, This)>(draw.0, 0xc8)(draw.0, pipeline.0);
            slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(draw.0, 0x190)(
                draw.0, 0, std::ptr::null(), 0, &handle);
            let viewport = D3D12_VIEWPORT { Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default() };
            let half = (width / 2) as i32;
            let left = if right_half { half } else { 0 };
            let scissor = RECT { left, top: 0, right: left + half, bottom: height as i32 };
            slot::<extern "system" fn(This, u32, *const D3D12_VIEWPORT)>(draw.0, 0xa8)(draw.0, 1, &viewport);
            slot::<extern "system" fn(This, u32, *const RECT)>(draw.0, 0xb0)(draw.0, 1, &scissor);
            slot::<extern "system" fn(This, u32, u32, u32)>(draw.0, 0x408)(draw.0, 1, 1, 1);
            close(draw.0);
            let before = crate::host::submissions().0;
            if right_half {
                execute(queue.0, 1, &clear.0);
                assert_eq!(signal(queue.0, fence.0, 3), 0);
            }
            execute(queue.0, 1, &draw.0);
            let stamp = if right_half { 4 } else { 2 };
            assert_eq!(signal(queue.0, fence.0, stamp), 0);
            assert_eq!(wait(fence.0, stamp, std::ptr::null_mut()), 0);
            if right_half {
                assert!(crate::host::submissions().0 >= before + 2, "expected separate native submissions");
            }

            let mut expected = clear_bytes.clone();
            for y in (0..height).step_by(8) {
                for x in (0..width).step_by(8) {
                    let at = (metadata.offset + layout.word_offset(x, y, 0).context("Gen9 HTile offset")?) as usize;
                    let word = 0xffff_f00f | (0x9b9b_9b9b & !0xffff_f00f);
                    expected[at..at + 4].copy_from_slice(&u32::to_le_bytes(word));
                }
            }
            let plane = &planes[0];
            for y in 0..height {
                for x in 0..width {
                    let offset = plane.layout.sample_offset(0, x, y, 0, 0).expect("Gen9 depth offset");
                    let at = (plane.source.offset + offset) as usize;
                    let depth = if (x >= width / 2) == right_half { 0x4000 } else { 0xffff };
                    expected[at..at + 2].copy_from_slice(&u16::to_le_bytes(depth));
                }
            }
            let actual = std::slice::from_raw_parts(observed, span);
            if let Some(at) = actual.iter().zip(&expected).position(|(actual, expected)| actual != expected) {
                anyhow::bail!("D16 Mesh physical byte at {at:#x}: got {:#04x}, expected {:#04x}, split={right_half}", actual[at], expected[at]);
            }
        }
        assert_eq!(host.log_messages(), None);
    }
    eprintln!("{adapter}, Thin={thin}, section={section_backing}: D16 Clear and Mesh matched depth samples, HTile and padding in both submission patterns");
    Ok(())
}
