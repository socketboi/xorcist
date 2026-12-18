//! A recording-local copy of the inputs that can exclude a depth SRV load.
//! CPU validation runs after the prefix's fence. Only the matching suffix
//! binds these copies, and no depth samples are read during validation.

use std::mem::ManuallyDrop;
use std::sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}};
use xorcist_shader::conditional_srv::{IdGuard, TableEntry};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::{host::{Host, HostList, transition}, object::This};

const SAMPLING: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
const CONSTANT: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 | SAMPLING.0);

pub(crate) struct Snapshot {
    pub(crate) guard: IdGuard,
    pub(crate) blocked: TableEntry,
    pub(crate) table: u64,
    pub(crate) texture: ID3D12Resource,
    pub(crate) texture_view: D3D12_SHADER_RESOURCE_VIEW_DESC,
    pub(crate) constant: ID3D12Resource,
    pub(crate) constant_size: u32,
    pub(crate) depth: Arc<crate::resource::HostTexture>,
    pub(crate) depth_resource: usize,
    pub(crate) plan: usize,
    pub(crate) depth_view: D3D12_SHADER_RESOURCE_VIEW_DESC,
    read: crate::texback::ReadBack,
    width: usize,
    height: usize,
    pitch: usize,
    cb_offset: usize,
    queue: AtomicUsize,
    ready: AtomicBool,
}

pub(crate) struct Inputs {
    pub(crate) guard: IdGuard,
    pub(crate) blocked: TableEntry,
    pub(crate) table: u64,
    pub(crate) texture: This,
    pub(crate) texture_view: D3D12_SHADER_RESOURCE_VIEW_DESC,
    pub(crate) constant: u64,
    pub(crate) constant_size: u32,
    pub(crate) depth: This,
    pub(crate) plan: usize,
    pub(crate) depth_view: D3D12_SHADER_RESOURCE_VIEW_DESC,
}

impl Snapshot {
    pub(crate) fn record(list: &HostList, input: Inputs) -> Option<Arc<Self>> {
        let host = crate::host::host()?;
        let source = crate::resource::host_copy(input.texture)?;
        let depth = crate::resource::host_copy(input.depth)?;
        let mut texture_view = input.texture_view;
        if texture_view.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D
            || texture_view.Format != DXGI_FORMAT_R8G8B8A8_UNORM
            || input.constant_size == 0 || input.constant_size > 65536
            || input.guard.constant_required > input.constant_size
        {
            return None;
        }
        // SAFETY: the view is a Texture2D SRV and the host resource is live.
        let (original, mut mip) = unsafe { (source.texture.GetDesc(), texture_view.Anonymous.Texture2D) };
        if original.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || original.DepthOrArraySize != 1
            || original.SampleDesc.Count != 1 || mip.PlaneSlice != 0 || mip.ResourceMinLODClamp != 0.0
            || mip.MipLevels == 0 || mip.MostDetailedMip >= u32::from(original.MipLevels)
            || !matches!(original.Format, DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM)
        {
            return None;
        }
        let subresource = mip.MostDetailedMip;
        if tracing::enabled!(target: "xorcist_gpu::htile_binding", tracing::Level::TRACE) {
            let address = crate::resource::gpu_address(input.texture);
            let mapped = crate::resource::mapped_texture(input.texture).map(|(range, _)| {
                (range.target.address(), range.offset, range.bytes, range.target.generation_at(range.offset))
            });
            let placement = crate::resource::title_texture_placement(input.texture);
            let sections = placement.and_then(|(address, bytes)| {
                crate::inplace::section_runs(usize::try_from(address).ok()?, usize::try_from(bytes).ok()?)
            });
            tracing::trace!(target: "xorcist_gpu::htile_binding",
                table = input.table, host_list = ?list.list, address = format_args!("{address:#x}"), ?mapped, ?placement,
                ?sections, ?original, srv_format = texture_view.Format.0,
                components = texture_view.Shader4ComponentMapping, subresource, "recorded conditional depth inputs");
        }
        let image_desc = D3D12_RESOURCE_DESC {
            Width: (original.Width >> subresource).max(1), Height: (original.Height >> subresource).max(1),
            MipLevels: 1, Flags: D3D12_RESOURCE_FLAG_NONE, ..original
        };
        mip.MipLevels = 1;
        mip.MostDetailedMip = 0;
        texture_view.Anonymous.Texture2D = mip;
        let texture = copy_dest(host, &image_desc)?;
        let cb_bytes = u64::from(input.constant_size.next_multiple_of(256));
        let constant = copy_dest(host, &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: cb_bytes, Height: 1, DepthOrArraySize: 1,
            MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        })?;
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0;
        // SAFETY: the footprint and byte count each have one slot.
        unsafe { host.device.GetCopyableFootprints(&image_desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes)) };
        let cb_offset = bytes.checked_next_multiple_of(512)?;
        let read = list.native_direct_read_back(cb_offset.checked_add(cb_bytes)?)?;
        let len = input.constant_size as usize;
        let cb_source = if crate::gpu_va::is_mapped_domain(input.constant) {
            let (target, offset) = crate::gpu_va::resolve(input.constant, len as u64)?;
            let buffer = target.buffer()?.clone();
            list.defer_native_read(crate::gpu_va::GpuRead { target, offset, bytes: len as u64 });
            (buffer, offset, true)
        } else {
            let (buffer, gpu) = list.place_constant(input.constant as usize, len).or_else(||
                list.scratch_held(len as u64).map(|(buffer, gpu, dst)| {
                    list.defer_exact_copy(dst, input.constant as *const u8, len);
                    (buffer, gpu)
                }))?;
            // SAFETY: the returned scratch address is within this live resource.
            let offset = gpu.checked_sub(unsafe { buffer.GetGPUVirtualAddress() })?;
            (buffer, offset, false)
        };
        list.flush_mapped_depth();
        list.leave_mesh();
        crate::list::ensure_state(list, input.texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let mut native_cb = None;
        if cb_source.2 {
            native_cb = Some(list.list7()?);
        }
        // SAFETY: these copies target retained default and readback allocations.
        // The source is the actual sampled subresource and the constant path
        // uses the same submission-time fill or the resolved guest GPU range.
        unsafe {
            let src = texture_location(&source.texture, subresource);
            let dst = texture_location(&texture, 0);
            list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            let scope = D3D12_BARRIER_SYNC_COPY;
            let access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            if let Some(enhanced) = native_cb {
                crate::list::native_buffer_access(enhanced, &cb_source.0, scope, access, false);
            }
            list.list.CopyBufferRegion(&constant, 0, &cb_source.0, cb_source.1, len as u64);
            if let Some(enhanced) = native_cb {
                crate::list::native_buffer_access(enhanced, &cb_source.0, scope, access, true);
            }
            list.list.ResourceBarrier(&[
                transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&constant, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            let rb = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(read.resource().clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: footprint.Offset + read.offset(), ..footprint
                }},
            };
            list.list.CopyTextureRegion(&rb, 0, 0, 0, &dst, None);
            ManuallyDrop::into_inner(rb.pResource);
            list.list.CopyBufferRegion(read.resource(), read.offset() + cb_offset, &constant, 0, len as u64);
            list.list.ResourceBarrier(&[
                transition(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, SAMPLING),
                transition(&constant, D3D12_RESOURCE_STATE_COPY_SOURCE, CONSTANT),
            ]);
            ManuallyDrop::into_inner(src.pResource);
            ManuallyDrop::into_inner(dst.pResource);
        }
        list.keep(&cb_source.0);
        list.keep(&source.texture);
        list.changed_something();
        Some(Arc::new(Self {
            guard: input.guard, blocked: input.blocked, table: input.table,
            texture, texture_view, constant, constant_size: input.constant_size,
            depth, depth_resource: input.depth as usize, plan: input.plan,
            depth_view: input.depth_view, read, width: image_desc.Width as usize,
            height: image_desc.Height as usize, pitch: footprint.Footprint.RowPitch as usize,
            cb_offset: cb_offset as usize, queue: AtomicUsize::new(0), ready: AtomicBool::new(false),
        }))
    }

    pub(crate) fn begin(&self, queue: usize) {
        let seen = self.queue.compare_exchange(0, queue, Ordering::AcqRel, Ordering::Acquire);
        if seen.is_err_and(|owner| owner != queue) {
            crate::host::fail(format_args!("conditional SRV snapshot recording moved to another guest queue"));
        }
        self.ready.store(false, Ordering::Release);
        crate::timeline::point("conditional depth readback issued", self.read.capacity());
    }

    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    pub(crate) fn can_draw(&self, queue: usize) -> bool {
        self.ready() && self.queue.load(Ordering::Acquire) == queue
    }

    pub(crate) fn started(&self) -> bool {
        self.queue.load(Ordering::Acquire) != 0
    }

    pub(crate) fn validate(&self) {
        // SAFETY: this queries the live device without changing its state.
        if crate::host::made_host().is_none_or(|host| unsafe { host.device.GetDeviceRemovedReason() }.is_err()) {
            crate::host::fail(format_args!("device removed before conditional SRV snapshot validation"));
        }
        // SAFETY: this callback runs after the prefix fence. The snapshot
        // remains private to its queue until the suffix runs.
        let image = unsafe { std::slice::from_raw_parts(self.read.data(), self.cb_offset) };
        let constant = unsafe { self.read.data().add(self.cb_offset + self.guard.constant_byte as usize)
            .cast::<f32>().read_unaligned() };
        let result = exclude_id(image, self.width, self.height, self.pitch,
            self.texture_view.Shader4ComponentMapping, self.guard.channels, constant);
        if let Err(reason) = result {
            crate::host::fail(format_args!("conditional depth SRV proof at table {:#x}+{}: {reason}",
                self.table, self.blocked.byte_offset));
        }
        tracing::debug!(table = self.table, depth_slot = self.blocked.byte_offset, constant,
            texels = self.width * self.height, "validated conditional depth SRV");
        self.ready.store(true, Ordering::Release);
    }

    pub(crate) fn finish_draw(&self, list: &HostList) {
        // SAFETY: the suffix used both resources in the recorded read states.
        // Restore the prefix's entry state for repeated submission.
        unsafe { list.list.ResourceBarrier(&[
            transition(&self.texture, SAMPLING, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&self.constant, CONSTANT, D3D12_RESOURCE_STATE_COPY_DEST),
        ]) };
    }
}

fn copy_dest(host: &Host, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut resource = None;
    // SAFETY: a valid committed-resource descriptor with an owned output.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc,
        D3D12_RESOURCE_STATE_COPY_DEST, None, &mut resource) }.ok()?;
    resource
}

fn texture_location(texture: &ID3D12Resource, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
    }
}

fn exclude_id(image: &[u8], width: usize, height: usize, pitch: usize, mapping: u32,
    channels: [u8; 2], constant: f32) -> Result<(), String>
{
    if !(0.0..4294967296.0f32).contains(&constant) {
        return Err(format!("unproved float-to-ID conversion for {constant:?}"));
    }
    let id = constant as u32;
    let selectors = channels.map(|component| (mapping >> (component * 3)) & 7);
    if selectors.iter().any(|&selector| selector > 5) {
        return Err(format!("invalid component mapping {mapping:#x}"));
    }
    if id > u16::MAX as u32 {
        return Ok(());
    }
    let expected = [id as u8, (id >> 8) as u8];
    let could_match = |texel: &[u8]| {
        // UNORM endpoint conversion is exact. For other values include the
        // lower integer in case Float32 conversion times 255 rounds down.
        selectors.into_iter().zip(expected).all(|(selector, expected)| {
            let value = match selector { 0..=3 => texel[selector as usize], 4 => 0, _ => 255 };
            value == expected || (1..255).contains(&value) && value - 1 == expected
        })
    };
    // Include OOB loads independently of the rasterizer and mask. Both a
    // zero result and subsequent application of forced components are safe.
    if id == 0 || could_match(&[0; 4]) {
        return Err(format!("ID {id} is possible out of bounds"));
    }
    for y in 0..height {
        let row = &image[y * pitch..y * pitch + width * 4];
        if let Some(x) = row.chunks_exact(4).position(could_match) {
            let rgba = &row[x * 4..x * 4 + 4];
            return Err(format!("ID {id} is possible at ({x}, {y}), RGBA={rgba:?}, selectors={selectors:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn id_exclusion_covers_tail_rows_mapping_and_out_of_bounds() {
    let mut image = [0; 24];
    let mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    assert!(exclude_id(&image, 2, 2, 16, mapping, [2, 3], 65535.0).is_ok());
    image[22..24].fill(255);
    assert!(exclude_id(&image, 2, 2, 16, mapping, [2, 3], 65535.0).is_err());
    assert!(exclude_id(&image, 2, 2, 16, mapping, [0, 1], 65535.0).is_ok());
    assert!(exclude_id(&image, 2, 2, 16, mapping, [0, 1], 0.0).is_err());
    let forced = (mapping & !(0x3f << 6)) | (5 << 6) | (5 << 9);
    assert!(exclude_id(&image, 2, 2, 16, forced, [2, 3], 65535.0).is_err());
}
