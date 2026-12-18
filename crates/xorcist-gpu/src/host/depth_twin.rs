use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8_UINT,
    DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};
use windows::core::{Error, Result};

use super::{HostList, PlanePass, host, plane_views, transition};
use super::native_access::{DepthAccess, HtileEvidence};

mod msaa;
pub(crate) use msaa::supported as mapped_msaa_supported;

type Pipeline = (ID3D12RootSignature, ID3D12PipelineState);

pub(crate) fn mapped_stencil_uav_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(host) = host() else { return false };
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT_R8_UINT, ..Default::default() };
        // SAFETY: the feature's output is a writable D3D12_FEATURE_DATA_FORMAT_SUPPORT.
        unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32)
        }.is_ok() && support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
    })
}

/// One recording's use of a native DSV. Physical bytes and generations
/// remain in the GPU VA ledger. This only records when the texture may be
/// ahead of those bytes within the current command segment.
pub(crate) struct MappedDepthPass {
    texture: Arc<crate::resource::HostTexture>,
    planes: Arc<[crate::resource::MappedTexturePlane]>,
    mip: u32,
    slices: Range<u32>,
    writable: u32,
    written: bool,
    expanded: Option<ExpandedDepth>,
}

pub(crate) struct ExpandedDepth {
    pub(crate) metadata: crate::gpu_va::GpuRead,
    pub(crate) selected: u32,
    pub(crate) writable: u32,
    spans: Arc<[Range<u64>]>,
    precision: xorcist_formats::htile::ZRangePrecision,
}

pub(crate) fn dsv_writable_planes(desc: &D3D12_DEPTH_STENCIL_VIEW_DESC, plane_count: usize) -> u32 {
    let depth = u32::from(desc.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 == 0);
    let stencil = u32::from(plane_count > 1 && desc.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 == 0);
    depth | stencil << 1
}

pub(crate) fn seed_mapped_dsv(
    list: &HostList, host: &super::Host, planes: &[crate::resource::MappedTexturePlane],
    texture: &ID3D12Resource, mip: u32, slices: &Range<u32>, selected: u32,
) -> Result<()> {
    if planes.first().is_some_and(|plane| plane.layout.desc.samples > 1) {
        return msaa::seed(list, host, planes, texture, selected);
    }
    for (plane, data) in planes.iter().enumerate().filter(|(index, _)| selected & (1 << index) != 0) {
        let selection = crate::texture::MappedSubresources { mips: mip..mip + 1, slices: slices.clone() };
        crate::gpudetile::upload_mapped_plane(list, host, data.source.clone(), &data.layout,
            texture, Some(selection), None, None, plane as u32)?;
    }
    Ok(())
}

pub(crate) fn publish_mapped_dsv(
    list: &HostList, host: &super::Host, planes: &[crate::resource::MappedTexturePlane],
    texture: &ID3D12Resource, mip: u32, slices: &Range<u32>, selected: u32,
) -> Result<()> {
    if planes.first().is_some_and(|plane| plane.layout.desc.samples > 1) {
        return msaa::publish(list, host, planes, texture, selected);
    }
    for (plane, data) in planes.iter().enumerate().filter(|(index, _)| selected & (1 << index) != 0) {
        for slice in slices.clone() {
            crate::gpudetile::publish_mapped_plane(list, host, &data.source, &data.layout,
                texture, mip + slice * data.layout.desc.mips, plane as u32)?;
        }
    }
    Ok(())
}

/// One mapped subresource used by the current command. Colour and depth UAV
/// representations are seeded from and published back to the same physical
/// ledger. Each view restores the native subresource's entry state.
pub(crate) struct MappedTextureUse {
    texture: Arc<crate::resource::HostTexture>,
    range: crate::gpu_va::GpuRead,
    layout: Arc<xorcist_formats::texture::Layout>,
    subresource: u32,
    restore: D3D12_RESOURCE_STATES,
    bound: D3D12_RESOURCE_STATES,
    alias: Option<Arc<crate::gpu_va::DetileAlias>>,
}

pub(crate) fn mapped_view_accesses<'a>(
    plane: &'a crate::resource::MappedTexturePlane, view: &'a crate::texture::MappedSubresources, writable: bool,
) -> impl Iterator<Item = crate::gpu_va::TextureAccess> + 'a {
    let mips = plane.layout.desc.mips;
    view.indices(mips).map(move |subresource| {
        let span = crate::gpudetile::mapped_mip_span(&plane.layout, subresource % mips, subresource / mips)
            .unwrap_or(0..plane.source.bytes);
        let packed = crate::gpu_va::PackedTextureCoverage::new(&plane.layout, &[subresource], 0).map(Arc::new);
        crate::gpu_va::TextureAccess::new(crate::gpu_va::GpuRead {
            target: plane.source.target.clone(),
            offset: plane.source.offset + span.start,
            bytes: span.end - span.start,
        }, writable, plane.source.offset, packed)
    })
}

impl HostList {
    pub(crate) fn msaa_depth_transfers(&self) -> u64 {
        self.msaa_depth_transfers.load(Ordering::Relaxed)
    }

    fn note_msaa_depth_transfer(&self) {
        self.msaa_depth_transfers.store(super::next_epoch(), Ordering::Relaxed);
        self.changed_something();
    }

    /// Mapped textures and private writable representations begin in
    /// COMMON. Scoped commands restore the whole-resource state on exit.
    pub(crate) fn mapped_texture_state(&self, texture: &Arc<crate::resource::HostTexture>) -> D3D12_RESOURCE_STATES {
        self.states.lock().unwrap_or_else(|e| e.into_inner())
            .get(&(Arc::as_ptr(texture) as usize)).map_or(D3D12_RESOURCE_STATE_COMMON, |entry| D3D12_RESOURCE_STATES(entry.1 as i32))
    }

    pub(crate) fn prepare_mapped_depth_uav(
        &self, resource: crate::object::This, write: &crate::gpu_va::DepthWrite,
    ) {
        let planes = crate::resource::mapped_texture_planes(resource).expect("mapped depth UAV has physical planes");
        for view in &write.views {
            let data = &planes[usize::from(view.stencil)];
            let texture = if view.stencil || planes.len() == 1 { &write.twin.colour }
                else { write.twin.plane.as_ref().expect("mapped D32S8 depth twin") };
            self.prepare_mapped_texture_uav(texture, data, view.mip, view.slices.clone());
        }
    }

    pub(crate) fn prepare_mapped_texture_uav(
        &self, texture: &Arc<crate::resource::HostTexture>, data: &crate::resource::MappedTexturePlane,
        mip: u32, slices: Range<u32>,
    ) {
        assert!(texture.mapped, "mapped UAV must return to COMMON at segment boundaries");
        self.prepare_mapped_view(texture, data, crate::texture::MappedSubresources {
            mips: mip..mip + 1, slices,
        }, true, None);
    }

    pub(crate) fn prepare_mapped_view(
        &self, texture: &Arc<crate::resource::HostTexture>, data: &crate::resource::MappedTexturePlane,
        selection: crate::texture::MappedSubresources, writable: bool, alias: Option<Arc<crate::gpu_va::DetileAlias>>,
    ) {
        let bound = if writable { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        self.prepare_mapped_view_in_state(texture, data, selection, bound, alias);
    }

    pub(crate) fn prepare_mapped_render_target(
        &self, texture: &Arc<crate::resource::HostTexture>, data: &crate::resource::MappedTexturePlane,
        selection: crate::texture::MappedSubresources,
    ) {
        self.flush_indirect();
        self.leave_mesh();
        self.defer_graphics_alias_check(mapped_view_accesses(data, &selection, true).collect());
        self.prepare_mapped_view_in_state(texture, data, selection, D3D12_RESOURCE_STATE_RENDER_TARGET, None);
    }

    fn prepare_mapped_view_in_state(
        &self, texture: &Arc<crate::resource::HostTexture>, data: &crate::resource::MappedTexturePlane,
        selection: crate::texture::MappedSubresources, bound: D3D12_RESOURCE_STATES, alias: Option<Arc<crate::gpu_va::DetileAlias>>,
    ) {
        let host = host().expect("native mapped texture device");
        let writable = bound != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let mip_count = data.layout.desc.mips;
        // The whole-resource tracker stays valid when all selected
        // subresources return to their state at entry to the command.
        let restore = self.mapped_texture_state(texture);
        let mut added = Vec::new();
        {
            let mut active = self.mapped_texture_uses.lock().unwrap_or_else(|e| e.into_inner());
            for subresource in selection.indices(mip_count) {
                if let Some(old) = active.iter().find(|old| Arc::ptr_eq(&old.texture, texture) && old.subresource == subresource) {
                    if old.bound != bound {
                        super::fail(format_args!("conflicting states for one mapped texture subresource in one command"));
                    }
                    continue;
                }
                active.push(MappedTextureUse { texture: texture.clone(), range: data.source.clone(), layout: data.layout.clone(),
                    subresource, restore, bound, alias: alias.clone() });
                added.push(subresource);
            }
        }
        if added.is_empty() {
            return;
        }
        self.mapped_texture_uses_active.store(true, Ordering::Release);
        self.changed_something();
        let copy = D3D12_RESOURCE_STATE_COPY_DEST;
        let barriers = |before, after| {
            if before != after {
                let barriers = added.iter().map(|&index| super::transition_subresource(&texture.texture, index, before, after))
                    .collect::<Vec<_>>();
                // SAFETY: the command holds the native texture and the indices belong to this selection.
                unsafe { crate::barstat::rb(&self.list, &barriers) };
            }
        };
        barriers(restore, copy);
        let upload = |region| {
            crate::gpudetile::upload_mapped(self, host, data.source.clone(), &data.layout,
                &texture.texture, Some(region), (!writable || alias.is_some()).then(|| texture.clone()), alias.clone())
                .unwrap_or_else(|error| super::fail(format_args!("mapped texture view seed: {error}")));
        };
        if alias.is_none() && added.len() == selection.mips.len() * selection.slices.len()
            && (added.len() == 1 || selection.mips == (0..mip_count))
        {
            upload(selection);
        } else {
            // A partial mip range across several slices must not expand
            // the reservation to the bytes of skipped mips. Those pages
            // may belong to a different alias or be unmapped. Earlier
            // descriptors may also have prepared part of this view.
            for index in &added {
                let (mip, slice) = (index % mip_count, index / mip_count);
                upload(crate::texture::MappedSubresources { mips: mip..mip + 1, slices: slice..slice + 1 });
            }
        }
        barriers(copy, bound);
        self.note_mapped_detile();
    }

    pub(super) fn take_mapped_texture_uses(&self) -> Vec<MappedTextureUse> {
        if !self.mapped_texture_uses_active.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.mapped_texture_uses_active.store(false, Ordering::Release);
        std::mem::take(&mut *self.mapped_texture_uses.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(crate) fn defer_detile(&self, upload: crate::gpu_va::DetileUse) {
        if upload.alias.is_some() {
            self.late_texture_dispatch_pending.store(true, Ordering::Relaxed);
        }
        self.deferred().recording_native.detiles.push(upload);
    }

    fn seal_late_texture_dispatch(&self) {
        if !self.late_texture_dispatch_pending.load(Ordering::Relaxed) {
            return;
        }
        self.late_texture_dispatch_pending.store(false, Ordering::Relaxed);
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        let first = plan.late_texture_dispatches.last().map_or(0, |previous| previous.end);
        assert!(first < plan.detiles.len(), "a late texture binding needs a transfer recipe");
        plan.late_texture_dispatches.push(first..plan.detiles.len());
    }

    pub(crate) fn finish_mapped_texture_uses(&self) {
        let pending = self.take_mapped_texture_uses();
        self.seal_late_texture_dispatch();
        if !self.is_native_compute() && pending.iter().any(|entry| entry.bound != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
            self.flush_indirect();
            self.leave_mesh();
        }
        for entry in pending {
            let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
            let scoped_barrier = |before, after| {
                if before != after {
                    let barrier = super::transition_subresource(&entry.texture.texture, entry.subresource, before, after);
                    // SAFETY: the recording retains the native texture and uses the same subresource as its upload.
                    unsafe { crate::barstat::rb(&self.list, &[barrier]) };
                }
            };
            let writable = entry.bound != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            if writable {
                scoped_barrier(entry.bound, copy);
                let host = host().expect("native mapped texture device");
                crate::gpudetile::publish_mapped_plane_at(self, host, &entry.range, &entry.layout,
                    &entry.texture.texture, entry.subresource, 0, entry.alias.as_deref())
                    .unwrap_or_else(|error| super::fail(format_args!("mapped texture UAV publication: {error}")));
            }
            let before = if writable { copy } else { entry.bound };
            scoped_barrier(before, entry.restore);
            self.changed_something();
        }
    }

    pub(crate) fn prepare_mapped_depth(
        &self, resource: crate::object::This, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>, stencil_writes: Option<bool>,
        native: Option<ExpandedDepth>,
    ) {
        let physical_htile = crate::resource::mapped_htile(resource);
        if physical_htile && stencil_writes.is_none() && native.is_none() {
            super::fail(format_args!("physical HTile draw requires validated incoming tile state and post-draw summarization"));
        }
        let Some(planes) = crate::resource::mapped_texture_planes(resource) else {
            self.flush_mapped_depth();
            return;
        };
        let texture = crate::resource::host_copy(resource)
            .unwrap_or_else(|| super::fail(format_args!("mapped depth attachment has no native texture")));
        let desc = desc.unwrap_or_else(|| super::fail(format_args!("mapped depth attachment has no view")));
        let (mip, slices) = dsv_subresources(&texture.texture, desc)
            .unwrap_or_else(|| super::fail(format_args!("invalid mapped depth attachment subresources")));
        let selected = if physical_htile { 2 } else { (1 << planes.len()) - 1 };
        let writable = native.as_ref().map_or_else(|| {
            if stencil_writes == Some(false) { 0 } else { dsv_writable_planes(desc, planes.len()) & selected }
        }, |native| native.writable);
        if self.mapped_depth_active.load(Ordering::Relaxed) {
            let current = self.mapped_depth.lock().unwrap_or_else(|e| e.into_inner());
            if current.as_ref().is_some_and(|pass| Arc::ptr_eq(&pass.texture, &texture)
                && pass.mip == mip && pass.slices == slices && pass.writable == writable)
            {
                return;
            }
        }
        self.flush_mapped_depth();
        self.leave_mesh();
        let host = host().expect("native mapped depth device");
        let expanded = if let Some(native) = native {
            Some(native)
        } else if physical_htile {
            let range = crate::resource::stencil_fast_clear_range(resource)
                .filter(|_| mip == 0 && slices == (0..1))
                .unwrap_or_else(|| super::fail(format_args!("physical stencil Draw requires a verified single-sample X1 layout")));
            let clear = self.require_recorded_stencil_clear(&range, &planes[1].source)
                .unwrap_or_else(|| super::fail(format_args!("physical stencil Draw has no exact Clear in this recording")));
            let spans = crate::resource::htile_active_spans(resource)
                .unwrap_or_else(|| super::fail(format_args!("physical stencil Draw has an invalid HTile footprint")));
            self.settle(&texture, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
            let mut view = *desc;
            view.Flags.0 &= !D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
            let dsv = host.dsv(&texture.texture, Some(&view));
            // SAFETY: the stencil plane is transitioned to DEPTH_WRITE and
            // the entire view has an exact guest clear value. Depth is untouched.
            unsafe { self.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_STENCIL, 0.0, clear, None) };
            Some(ExpandedDepth { metadata: range, selected, writable, spans,
                precision: xorcist_formats::htile::ZRangePrecision::MinBase })
        } else {
            None
        };
        let seed_state = if planes[0].layout.desc.samples > 1 {
            D3D12_RESOURCE_STATE_DEPTH_WRITE
        } else {
            D3D12_RESOURCE_STATE_COPY_DEST
        };
        if expanded.is_none() {
            self.settle(&texture, seed_state.0 as u32);
            seed_mapped_dsv(self, host, planes, &texture.texture, mip, &slices, selected)
                .unwrap_or_else(|error| super::fail(format_args!("mapped depth attachment seed: {error}")));
        }
        self.note_mapped_detile();
        *self.mapped_depth.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(MappedDepthPass { texture, planes: planes.clone(), mip, slices, writable, written: false, expanded });
        self.mapped_depth_active.store(true, Ordering::Release);
    }

    pub(crate) fn mapped_depth_written(&self) {
        let mut multisampled = false;
        if self.mapped_depth_active.load(Ordering::Relaxed)
            && let Some(pass) = self.mapped_depth.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            pass.written |= pass.writable != 0;
            multisampled = pass.planes[0].layout.desc.samples > 1;
        }
        if multisampled {
            self.flush_mapped_depth();
        }
    }

    pub(super) fn take_mapped_depth(&self) -> Option<MappedDepthPass> {
        if !self.mapped_depth_active.load(Ordering::Acquire) {
            return None;
        }
        self.mapped_depth_active.store(false, Ordering::Release);
        self.mapped_depth.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub(crate) fn flush_mapped_depth(&self) {
        let Some(pass) = self.take_mapped_depth().filter(|pass| pass.written) else { return };
        let _allocation_source = crate::shadow::burst::operation("mapped depth publication");
        // A draw's binding can close the preceding depth pass. Its
        // writeback belongs to that earlier pass, outside this draw's
        // simultaneous accesses, but remains in the list's native plan.
        let bindings = self.deferred().recording_native.draw_bindings.take();
        self.flush_indirect();
        self.leave_mesh();
        let host = host().expect("native mapped depth device");
        let publish_state = if pass.planes[0].layout.desc.samples > 1 {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        self.settle(&pass.texture, publish_state.0 as u32);
        publish_mapped_dsv(self, host, &pass.planes, &pass.texture.texture, pass.mip, &pass.slices, pass.writable)
            .unwrap_or_else(|error| super::fail(format_args!("mapped depth draw publication: {error}")));
        if let Some(expanded) = pass.expanded {
            crate::gpudetile::expand_depth_stencil_metadata(self, host, expanded.metadata.clone(), expanded.spans,
                expanded.precision, pass.writable)
                .unwrap_or_else(|error| super::fail(format_args!("physical depth/stencil HTile publication: {error}")));
            let written = std::array::from_fn(|plane| {
                (pass.writable & (1 << plane) != 0).then(|| pass.planes[plane].source.clone())
            });
            self.note_depth_producer(pass.texture, expanded.metadata, written, HtileEvidence::Verified);
        }
        if bindings.is_some() {
            self.deferred().recording_native.draw_bindings = bindings;
        }
    }

    /// The native DSV may be used directly if this segment already owns the
    /// exact incoming samples. Retile selected writes before publishing Raw
    /// Expanded with a conservative Hi-Z range.
    pub(crate) fn plan_physical_depth_draw(
        &self, resource: crate::object::This, desc: &D3D12_DEPTH_STENCIL_VIEW_DESC,
        selected: u32, writable: u32,
    ) -> Option<ExpandedDepth> {
        if selected & 1 != 0 && crate::resource::d16s8_htile(resource) { return None }
        let precision = crate::resource::physical_htile_draw_precision(resource)?;
        let metadata = crate::resource::physical_fast_clear_range(resource)?;
        let planes = crate::resource::mapped_texture_planes(resource)?;
        let texture = crate::resource::host_copy(resource)?;
        let (mip, slices) = dsv_subresources(&texture.texture, desc)?;
        if mip != 0 || slices != (0..1) || selected >> planes.len() != 0
            || writable == 0 || writable & !dsv_writable_planes(desc, planes.len()) != 0
        {
            return None;
        }
        self.flush_mapped_depth();
        for (index, plane) in planes.iter().enumerate().filter(|(index, _)| selected & (1 << index) != 0) {
            if !self.has_depth_producer(&texture, &metadata, &plane.source, index == 1, DepthAccess::PhysicalAttachment)
                && !self.require_submitted_depth(texture.clone(), metadata.clone(), plane.source.clone(), index == 1, DepthAccess::PhysicalAttachment)
            {
                return None;
            }
        }
        let spans = crate::resource::htile_active_spans(resource)?;
        Some(ExpandedDepth { metadata, selected, writable, spans, precision })
    }

    pub(crate) fn prepare_physical_depth_srv(&self, resource: crate::object::This, view: &[u32; 10]) -> bool {
        self.admit_physical_depth_srv(resource, view, false)
    }

    /// Publish the exact D16 shader representation when activation imports
    /// the expanded physical samples or an ordered full clear supplies them.
    pub(crate) fn publish_physical_d16_srv(&self, host: &super::Host, resource: crate::object::This,
        plane: &crate::resource::MappedTexturePlane, metadata: crate::gpu_va::GpuRead, clear: Option<f32>,
    ) -> Result<()> {
        let texture = crate::resource::physical_d16_depth_copy(resource).ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
        if let Some(depth) = clear {
            let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            self.settle(&texture, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
            let dsv = host.dsv(&texture.texture, Some(&desc));
            // SAFETY: this Direct list retains the exact single-plane DSV.
            unsafe { self.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, depth, 0, None) };
        } else {
            self.settle(&texture, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
            seed_mapped_dsv(self, host, std::slice::from_ref(plane), &texture.texture, 0, &(0..1), 1)?;
        }
        self.note_depth_producer(texture, metadata, [Some(plane.source.clone()), None], HtileEvidence::Unverified);
        Ok(())
    }

    pub(crate) fn admit_physical_depth_srv(&self, resource: crate::object::This, view: &[u32; 10], ordered: bool) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT};
        let Some(planes) = crate::resource::mapped_texture_planes(resource) else { return false };
        let d16s8 = crate::resource::d16s8_htile(resource);
        let (depth_format, stencil_format) = if d16s8 {
            (DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_X24_TYPELESS_G8_UINT)
        } else if crate::resource::depth_only_htile_clear_profile(resource) {
            let depth = if planes[0].layout.desc.element_bytes == 2 { DXGI_FORMAT_R16_UNORM } else { DXGI_FORMAT_R32_FLOAT };
            (depth, DXGI_FORMAT_UNKNOWN)
        } else {
            (DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
        };
        let format = crate::resource::pc_format(view[0]);
        let stencil = stencil_format != DXGI_FORMAT_UNKNOWN && format == stencil_format.0 as u32;
        if self.is_native_compute() || !stencil && format != depth_format.0 as u32
            || view[1] != D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 || view[4] != 0
            || !matches!(view[5], 1 | u32::MAX) || view[6] != u32::from(stencil)
        {
            return false;
        }
        let Some(metadata) = crate::resource::physical_fast_clear_range(resource)
            .or_else(|| stencil.then(|| crate::resource::stencil_fast_clear_range(resource)).flatten()) else { return false };
        if d16s8 && !stencil {
            if !crate::resource::exact_physical_d16_srv(resource, Some(view)) { return false }
            let Some(texture) = crate::resource::physical_d16_depth_copy(resource) else { return false };
            let source = &planes[0].source;
            self.flush_mapped_depth();
            if self.has_depth_producer(&texture, &metadata, source, false, DepthAccess::NativeSrv) {
                self.defer_native_read(metadata);
                self.defer_native_read(source.clone());
            } else if !ordered || !self.require_submitted_depth(texture.clone(), metadata, source.clone(), false, DepthAccess::NativeSrv) {
                return false;
            }
            self.settle(&texture, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
            return true;
        }
        let Some(texture) = crate::resource::host_copy(resource) else { return false };
        let Some(plane) = planes.get(usize::from(stencil)) else { return false };
        self.flush_mapped_depth();
        if !self.has_depth_producer(&texture, &metadata, &plane.source, stencil, DepthAccess::NativeSrv) {
            if !stencil || crate::resource::stencil_fast_clear_range(resource).is_none() {
                return ordered && self.require_submitted_depth(texture, metadata, plane.source.clone(), stencil, DepthAccess::NativeSrv);
            }
            let Some(clear) = self.require_recorded_stencil_clear(&metadata, &plane.source) else {
                return ordered && self.require_submitted_depth(texture, metadata, plane.source.clone(), stencil, DepthAccess::NativeSrv);
            };
            let Some(host) = host() else { return false };
            let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            self.flush_indirect();
            self.leave_mesh();
            self.settle(&texture, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
            let dsv = host.dsv(&texture.texture, Some(&desc));
            // SAFETY: the retained DSV covers the single verified full stencil clear.
            unsafe { self.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_STENCIL, 0.0, clear, None) };
        }
        if stencil {
            // The stencil SRV reads the native subresource. The underlying
            // intervals are ordered and checked for alias changes without
            // importing HTile or the guest sample bytes for this read.
            self.defer_native_order(metadata);
            self.defer_native_order(plane.source.clone());
        } else {
            self.defer_native_read(metadata);
            self.defer_native_read(plane.source.clone());
        }
        tracing::debug!(address = format_args!("{:#x}", crate::resource::gpu_address(resource)),
            stencil, "bound physical depth/stencil SRV from the recorded producer");
        true
    }

    pub(crate) fn prepare_physical_read_only_depth(&self, resource: crate::object::This, depth: bool, stencil: bool) -> bool {
        // Even an endpoint clear cannot make D24 raster-depth comparisons
        // use the guest's incoming D16 quantization.
        if depth && crate::resource::d16s8_htile(resource) { return false }
        let Some(metadata) = crate::resource::physical_fast_clear_range(resource) else { return false };
        let Some(planes) = crate::resource::mapped_texture_planes(resource) else { return false };
        let Some(texture) = crate::resource::host_copy(resource) else { return false };
        self.flush_mapped_depth();
        let needs = [depth, stencil];
        for (index, needed) in needs.into_iter().enumerate() {
            if needed && !planes.get(index).is_some_and(|plane|
                self.has_depth_producer(&texture, &metadata, &plane.source, index == 1, DepthAccess::PhysicalAttachment)
                    || self.require_submitted_depth(texture.clone(), metadata.clone(), plane.source.clone(), index == 1, DepthAccess::PhysicalAttachment))
            {
                return false;
            }
        }
        self.defer_native_read(metadata);
        for (plane, needed) in planes.iter().zip(needs) {
            if needed {
                self.defer_native_read(plane.source.clone());
            }
        }
        true
    }
}

/// Content versions of the DSV and its UAV twin while the texture owns its
/// backing. Physical alias generations still belong to the backing ledger.
pub(crate) struct TwinVersions {
    mips: usize,
    slices: usize,
    generation: u64,
    stamps: Vec<[u64; 2]>, // [DSV, UAV twin]
}

impl TwinVersions {
    pub(crate) fn new(mips: u16, slices: u16, stencil: bool) -> Self {
        let (mips, slices) = (usize::from(mips), usize::from(slices));
        Self { mips, slices, generation: 0, stamps: vec![[0, 0]; mips * slices * if stencil { 2 } else { 1 }] }
    }

    fn index(&self, view: &crate::gpu_va::DepthView, slice: u32) -> usize {
        (usize::from(view.stencil) * self.slices + slice as usize) * self.mips + view.mip as usize
    }

    fn next(&mut self) -> u64 {
        self.generation = self.generation.checked_add(1).expect("depth content generation exhausted");
        self.generation
    }

    pub(crate) fn invalidate(&mut self, views: Option<&[crate::gpu_va::DepthView]>) {
        let generation = self.next();
        if let Some(views) = views {
            for view in views {
                for slice in view.slices.clone() {
                    let index = self.index(view, slice);
                    self.stamps[index][0] = generation;
                }
            }
        } else {
            for stamp in &mut self.stamps {
                stamp[0] = generation;
            }
        }
    }

    pub(crate) fn sync_all(&mut self) {
        for stamp in &mut self.stamps {
            stamp[1] = stamp[0];
        }
    }

    pub(crate) fn publish(&mut self, views: &[crate::gpu_va::DepthView]) {
        let generation = self.next();
        for view in views {
            for slice in view.slices.clone() {
                let index = self.index(view, slice);
                self.stamps[index] = [generation; 2];
            }
        }
    }

    pub(crate) fn has_stale(&self) -> bool {
        self.stamps.iter().any(|stamp| stamp[0] != stamp[1])
    }

    pub(crate) fn has_multiple_subresources(&self) -> bool {
        self.stamps.len() > 1
    }

    pub(crate) fn stale(&self, views: &[crate::gpu_va::DepthView]) -> Vec<crate::gpu_va::DepthView> {
        let mut stale = Vec::new();
        for view in views {
            let mut slices = view.slices.clone().peekable();
            while let Some(first) = slices.next() {
                let stamp = self.stamps[self.index(view, first)];
                if stamp[0] == stamp[1] {
                    continue;
                }
                let mut end = first + 1;
                while slices.next_if(|&slice| {
                    let stamp = self.stamps[self.index(view, slice)];
                    stamp[0] != stamp[1]
                }).is_some() {
                    end += 1;
                }
                stale.push(crate::gpu_va::DepthView { slices: first..end, ..view.clone() });
            }
        }
        stale
    }
}

const SEED: &str = r#"
Texture2DArray<float> source : register(t0);
#if STEPS
RWTexture2DArray<uint> target : register(u0);
#else
RWTexture2DArray<float> target : register(u0);
#endif
#if STENCIL
Texture2DArray<uint2> stencil : register(t1);
RWTexture2DArray<uint> stencilTarget : register(u1);
#define ROOT "DescriptorTable(SRV(t0), UAV(u0), SRV(t1), UAV(u1))"
#else
#define ROOT "DescriptorTable(SRV(t0), UAV(u0))"
#endif
[RootSignature(ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height, layers;
    target.GetDimensions(width, height, layers);
    if (id.x >= width || id.y >= height) return;
    float depth = source.Load(int4(id.xy, 0, 0));
#if STEPS
    // Windows stores this Gen9 D16 plane as D24. A read of the normalized
    // value is within half a D16 step of the original.
    target[id] = uint(round(saturate(depth) * 65535.0f));
#else
    target[id] = depth;
#endif
#if STENCIL
    stencilTarget[id] = stencil.Load(int4(id.xy, 0, 0)).g;
#endif
}
"#;

fn make_pipeline(device: &ID3D12Device, steps: bool, stencil: bool) -> Result<Pipeline> {
    let source = format!("#define STEPS {}\n#define STENCIL {}\n{SEED}", u8::from(steps), u8::from(stencil));
    let bytes = crate::hlsl::dxc_compile_for("depth plane to UAV twin", &source, "main", "cs_6_0")?;
    // SAFETY: the shader carries its root signature. Its bytes and both
    // native objects are live through pipeline creation.
    unsafe {
        let root = device.CreateRootSignature(0, &bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

/// Seed the applicable twins. The caller supplies depth in COPY_SOURCE,
/// colour in COPY_DEST, and the optional depth twin in UAV. All states
/// are restored so the caller can use the same transitions for both routes.
pub(crate) fn seed_twins(list: &ID3D12GraphicsCommandList, depth: &ID3D12Resource,
                         twin: &crate::resource::Twin) -> Result<()> {
    if twin.plane.is_none() {
        record_twin_copy(list, depth, twin, true, None);
        return Ok(());
    }
    let host = host().ok_or_else(Error::empty)?;
    // SAFETY: the source belongs to the live twin recording.
    let source = unsafe { depth.GetDesc() };
    let stencil = match source.Format {
        DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        _ => return Err(Error::from_hresult(E_NOTIMPL)),
    };
    let stencil = stencil_support(&host.device, stencil).then_some(stencil);
    if stencil.is_none() {
        record_twin_copy(list, depth, twin, true, None);
    }
    seed_plane(list, depth, twin, source, stencil, None)
}

pub(crate) fn seed_scoped(
    list: &ID3D12GraphicsCommandList, depth: &ID3D12Resource, twin: &crate::resource::Twin,
    views: &[crate::gpu_va::DepthView],
) -> Result<()> {
    for view in views {
        let scope = ClearScope { mip: view.mip, slices: view.slices.clone(), rects: &[] };
        if view.stencil || twin.plane.is_none() {
            record_twin_copy(list, depth, twin, true, Some(&scope));
        } else {
            // SAFETY: the DSV is retained by the flight and already in COPY_SOURCE.
            seed_plane(list, depth, twin, unsafe { depth.GetDesc() }, None, Some(&scope))?;
        }
        #[cfg(test)]
        SEEDED_SUBRESOURCES.fetch_add(view.slices.len() as u64, Ordering::Relaxed);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) static SEEDED_SUBRESOURCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn stencil_support(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    static LOAD24: OnceLock<bool> = OnceLock::new();
    static LOAD32: OnceLock<bool> = OnceLock::new();
    static STORE: OnceLock<bool> = OnceLock::new();
    let query = |format| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: the structure matches the exact feature query.
        unsafe { device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), std::mem::size_of_val(&support) as u32,
        ) }.ok().map(|()| support)
    };
    let load = if format == DXGI_FORMAT_X24_TYPELESS_G8_UINT { &LOAD24 } else { &LOAD32 };
    *load.get_or_init(|| query(format).is_some_and(|s| s.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD)))
        && *STORE.get_or_init(|| query(DXGI_FORMAT_R8_UINT).is_some_and(|s| s.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)))
}

fn seed_plane(list: &ID3D12GraphicsCommandList, depth: &ID3D12Resource, twin: &crate::resource::Twin,
              source: D3D12_RESOURCE_DESC, stencil: Option<DXGI_FORMAT>, scope: Option<&ClearScope<'_>>) -> Result<()> {
    let plane = twin.plane.as_ref().expect("depth-plane twin");
    let host = host().ok_or_else(Error::empty)?;
    // SAFETY: both resources belong to the same live TwinUse.
    let target = unsafe { plane.texture.GetDesc() };
    let source_format = match source.Format {
        DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        _ => return Err(Error::from_hresult(E_NOTIMPL)),
    };
    let target_format = match target.Format {
        DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UINT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return Err(Error::from_hresult(E_NOTIMPL)),
    };
    let steps = target_format == DXGI_FORMAT_R16_UINT;
    static SEED16: OnceLock<Result<Pipeline>> = OnceLock::new();
    static SEED32: OnceLock<Result<Pipeline>> = OnceLock::new();
    static SEED16_STENCIL: OnceLock<Result<Pipeline>> = OnceLock::new();
    static SEED32_STENCIL: OnceLock<Result<Pipeline>> = OnceLock::new();
    let cache = match (steps, stencil.is_some()) {
        (true, false) => &SEED16,
        (false, false) => &SEED32,
        (true, true) => &SEED16_STENCIL,
        (false, true) => &SEED32_STENCIL,
    };
    let (root, pso) = cache.get_or_init(|| make_pipeline(&host.device, steps, stencil.is_some())).as_ref().map_err(Clone::clone)?;
    let stride = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let views = {
        let mut cached = twin.plane_seed_views.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut cached[usize::from(stencil.is_some())];
        match entry.as_ref() {
            Some(views) => views.clone(),
            None => entry.insert(make_views(&host.device, depth, &plane.texture, source, (source_format, target_format),
                stencil.map(|format| (format, &twin.colour.texture)), stride)?).clone(),
        }
    };
    // SAFETY: this prelude owns its command list. Its owning recording
    // retains the resources and the immutable paired view heap through its fence.
    unsafe {
        crate::barstat::rb(list, &[transition(depth, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        let colour = &twin.colour.texture;
        let (copy_dest, unordered) = (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if stencil.is_some() {
            crate::barstat::rb(list, &[transition(colour, copy_dest, unordered)]);
        }
        let base = views.GetGPUDescriptorHandleForHeapStart().ptr;
        let slots = if stencil.is_some() { 4 } else { 2 };
        list.SetDescriptorHeaps(&[Some(views.clone())]);
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        let (slices, mips) = scope.map_or((0..u32::from(source.DepthOrArraySize), 0..u32::from(source.MipLevels)),
            |scope| (scope.slices.clone(), scope.mip..scope.mip + 1));
        for layer in slices {
            for mip in mips.clone() {
                let slot = slots * (layer * u32::from(source.MipLevels) + mip);
                list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base + u64::from(slot) * u64::from(stride) });
                let width = ((source.Width >> mip).max(1) as u32).div_ceil(8);
                let height = (source.Height >> mip).max(1).div_ceil(8);
                list.Dispatch(width, height, 1);
            }
        }
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(
                D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::transmute_copy(&plane.texture) }) },
            ..Default::default()
        };
        let source = transition(depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        if stencil.is_some() {
            crate::barstat::rb(list, &[uav, source, transition(colour, unordered, copy_dest)]);
        } else {
            crate::barstat::rb(list, &[uav, source]);
        }
    }
    Ok(())
}

fn make_views(device: &ID3D12Device, depth: &ID3D12Resource, plane: &ID3D12Resource,
              layout: D3D12_RESOURCE_DESC, formats: (DXGI_FORMAT, DXGI_FORMAT),
              stencil: Option<(DXGI_FORMAT, &ID3D12Resource)>, stride: u32) -> Result<ID3D12DescriptorHeap> {
    let (source_format, target_format) = formats;
    let (mips, layers) = (u32::from(layout.MipLevels), u32::from(layout.DepthOrArraySize));
    let views = if stencil.is_some() { 4 } else { 2 };
    let slots = mips.checked_mul(layers).and_then(|n| n.checked_mul(views)).filter(|&n| n != 0)
        .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: target_format, ..Default::default() };
    // SAFETY: the query points to the exact SDK output type and size.
    unsafe { device.CheckFeatureSupport(
        D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), std::mem::size_of_val(&support) as u32,
    )? };
    if !support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) {
        return Err(Error::from_hresult(E_NOTIMPL));
    }
    // SAFETY: live resources and one allocated SRV/UAV pair per subresource.
    unsafe {
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: slots,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        for layer in 0..layers {
            for mip in 0..mips {
                let slot = views * (layer * mips + mip);
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: source_format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: mip, MipLevels: 1, FirstArraySlice: layer, ArraySize: 1,
                            ..Default::default()
                        },
                    },
                };
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: target_format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                            MipSlice: mip, FirstArraySlice: layer, ArraySize: 1, PlaneSlice: 0,
                        },
                    },
                };
                device.CreateShaderResourceView(depth, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + (slot * stride) as usize });
                device.CreateUnorderedAccessView(plane, None::<&ID3D12Resource>, Some(&uav),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + ((slot + 1) * stride) as usize });
                if let Some((format, target)) = stencil {
                    let mut srv = srv;
                    srv.Format = format;
                    srv.Anonymous.Texture2DArray.PlaneSlice = 1;
                    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R8_UINT, ..uav };
                    device.CreateShaderResourceView(depth, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + ((slot + 2) * stride) as usize });
                    device.CreateUnorderedAccessView(target, None::<&ID3D12Resource>, Some(&uav),
                        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + ((slot + 3) * stride) as usize });
                }
            }
        }
        Ok(heap)
    }
}

impl HostList {
    /// Prepare a UAV consumer of locally dirty depth planes before binding
    /// either guest root signature. The caller restores the guest state.
    /// A missing selection means the shader can index the heap dynamically.
    pub(crate) fn seed_dirty_depth_twins(&self, select: impl FnOnce() -> Option<Vec<usize>>) -> bool {
        if !self.has_twins.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        let dirty = self.twins.lock().unwrap_or_else(|e| e.into_inner()).iter()
            .filter(|(_, access)| access.behind[1] == Some(true) && access.twin.plane.is_some())
            .map(|(&key, access)| (key, access.depth.clone(), access.twin.clone()))
            .collect::<Vec<_>>();
        if dirty.is_empty() {
            return false;
        }
        let wanted = select();
        let mut seeded = false;
        for (key, depth, twin) in dirty {
            if wanted.as_ref().is_some_and(|ids| !ids.contains(&(std::sync::Arc::as_ptr(&depth) as usize))) {
                continue;
            }
            self.flush_indirect();
            self.settle(&depth, 0x800);
            self.alias_use_now(&depth, 0x800);
            self.settle(&twin.colour, 0x400);
            seed_twins(&self.list, &depth.texture, &twin)
                .unwrap_or_else(|error| super::fail(format_args!("could not seed depth twin before a shader read: {error}")));
            self.settle(&twin.colour, 0x8);
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&key)
                .expect("recorded depth twin").behind[1] = Some(false);
            seeded = true;
        }
        seeded
    }
}

pub(crate) fn mapped_rtv_subresources(
    desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>, layout: &D3D12_RESOURCE_DESC,
) -> Option<crate::texture::MappedSubresources> {
    if layout.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || layout.SampleDesc.Count != 1 {
        return None;
    }
    let slice_count = u32::from(layout.DepthOrArraySize);
    let (mip, first, count, plane) = if let Some(desc) = desc {
        if desc.Format.0 != 0 && desc.Format != layout.Format {
            return None;
        }
        // SAFETY: the view tag identifies which subresource member is live.
        unsafe {
            match desc.ViewDimension {
                D3D12_RTV_DIMENSION_TEXTURE2D if slice_count == 1 => {
                    let view = desc.Anonymous.Texture2D;
                    (view.MipSlice, 0, 1, view.PlaneSlice)
                }
                D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                    let view = desc.Anonymous.Texture2DArray;
                    (view.MipSlice, view.FirstArraySlice, view.ArraySize, view.PlaneSlice)
                }
                _ => return None,
            }
        }
    } else {
        (0, 0, slice_count, 0)
    };
    let end = first.checked_add(count)?;
    (plane == 0 && mip < u32::from(layout.MipLevels) && first < end && end <= slice_count)
        .then_some(crate::texture::MappedSubresources { mips: mip..mip + 1, slices: first..end })
}

pub(crate) fn dsv_subresources(
    resource: &ID3D12Resource, desc: &D3D12_DEPTH_STENCIL_VIEW_DESC,
) -> Option<(u32, Range<u32>)> {
    // SAFETY: the caller retains the live resource.
    let layout = unsafe { resource.GetDesc() };
    let multisampled = layout.SampleDesc.Count > 1;
    // SAFETY: the descriptor tag selects its subresource description.
    let (mip, first, count) = unsafe {
        match desc.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE2D if !multisampled => (desc.Anonymous.Texture2D.MipSlice, 0, 1),
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY if !multisampled => {
                let array = desc.Anonymous.Texture2DArray;
                (array.MipSlice, array.FirstArraySlice, array.ArraySize)
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMS if multisampled => (0, 0, 1),
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY if multisampled => {
                let array = desc.Anonymous.Texture2DMSArray;
                (0, array.FirstArraySlice, array.ArraySize)
            }
            _ => return None,
        }
    };
    let end = first.checked_add(count)?;
    if mip >= u32::from(layout.MipLevels) || count == 0 || end > u32::from(layout.DepthOrArraySize) {
        return None;
    }
    Some((mip, first..end))
}

pub(super) fn cleared_subresources(
    resource: &ID3D12Resource, twin: &crate::resource::Twin, desc: &D3D12_DEPTH_STENCIL_VIEW_DESC, flags: i32,
) -> Option<Vec<crate::gpu_va::DepthView>> {
    let (mip, slices) = dsv_subresources(resource, desc)?;
    let depth = flags & D3D12_CLEAR_FLAG_DEPTH.0 != 0;
    let stencil = flags & D3D12_CLEAR_FLAG_STENCIL.0 != 0 && twin.plane.is_some();
    Some([depth, stencil].into_iter().enumerate().filter(|&(_, clear)| clear)
        .map(|(plane, _)| crate::gpu_va::DepthView { mip, slices: slices.clone(), stencil: plane != 0 }).collect())
}

/// Exact guest view, interpreted after choosing the native plane representation.
pub(crate) struct ClearScope<'a> {
    pub(crate) mip: u32,
    pub(crate) slices: Range<u32>,
    pub(crate) rects: &'a [RECT],
}

impl<'a> ClearScope<'a> {
    fn from_view(view: &D3D12_UNORDERED_ACCESS_VIEW_DESC, layout: D3D12_RESOURCE_DESC, rects: &'a [RECT]) -> Option<Self> {
        // SAFETY: the view dimension selects the initialized union member.
        let (mip, first, count) = unsafe {
            match view.ViewDimension {
                D3D12_UAV_DIMENSION_TEXTURE2D => (view.Anonymous.Texture2D.MipSlice, 0, 1),
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                    let array = view.Anonymous.Texture2DArray;
                    (array.MipSlice, array.FirstArraySlice, array.ArraySize)
                }
                _ => return None,
            }
        };
        let end = first.checked_add(count)?;
        (mip < u32::from(layout.MipLevels) && count != 0 && end <= u32::from(layout.DepthOrArraySize))
            .then_some(Self { mip, slices: first..end, rects })
    }
}

impl HostList {
    /// Both representations were seeded before the ClearUAV. Publish just
    /// the view that changed; only the depth plane needs a DSV draw.
    pub(crate) fn publish_depth_clear(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        cleared: &ID3D12Resource,
        view: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
        rects: &[RECT],
    ) {
        const UAV: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SRV: u32 = 0x80;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let plane = twin.plane.as_ref().expect("depth/stencil twin");
        // SAFETY: the depth texture is live throughout the recording.
        let scope = ClearScope::from_view(view, unsafe { depth.texture.GetDesc() }, rects)
            .unwrap_or_else(|| super::fail(format_args!("invalid native depth clear view range")));
        if cleared == &plane.texture {
            self.settle(depth, DEPTH_WRITE);
            self.alias_use_now(depth, DEPTH_WRITE);
            self.settle(plane, PIXEL_SRV);
            record_plane_pass(&self.list, &depth.texture, &plane.texture, &twin.plane_views, Some(&scope))
                .unwrap_or_else(|error| super::fail(format_args!("could not publish cleared depth view: {error}")));
            self.settle(plane, UAV);
        } else {
            assert_eq!(cleared, &twin.colour.texture, "stencil clear must name its twin");
            self.settle(depth, COPY_DEST);
            self.alias_use_now(depth, COPY_DEST);
            self.settle(&twin.colour, COPY_SOURCE);
            record_twin_copy(&self.list, &depth.texture, twin, false, Some(&scope));
            self.settle(&twin.colour, UAV);
        }
        self.settle(depth, SHADER_RESOURCE);
    }
}

#[derive(Clone)]
pub(crate) struct PlaneViews {
    source: ID3D12DescriptorHeap,
    targets: ID3D12DescriptorHeap,
}

impl PlaneViews {
    fn new(device: &ID3D12Device, depth: &ID3D12Resource, plane: &ID3D12Resource,
           layout: D3D12_RESOURCE_DESC, format: DXGI_FORMAT, source_step: u32) -> Result<Self> {
        let (mips, layers) = (u32::from(layout.MipLevels), u32::from(layout.DepthOrArraySize));
        let source = plane_views(device, plane, &unsafe { plane.GetDesc() }, source_step)?;
        // SAFETY: immutable DSVs are populated once for this resource pair.
        unsafe {
            let targets: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: mips * layers, ..Default::default()
            })?;
            let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
            let base = targets.GetCPUDescriptorHandleForHeapStart().ptr;
            for slice in 0..layers {
                for mip in 0..mips {
                    let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: format, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 },
                        },
                        ..Default::default()
                    };
                    let at = base + (slice * mips + mip) as usize * stride;
                    device.CreateDepthStencilView(depth, Some(&view), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at });
                }
            }
            Ok(Self { source, targets })
        }
    }
}

/// Draws a readable twin into a writable depth plane.
/// A caller that continues recording must restore the guest's bindings.
pub(crate) fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
    views: &Mutex<Option<PlaneViews>>,
    scope: Option<&ClearScope<'_>>,
) -> windows::core::Result<()> {
    static PASS: PlanePass = PlanePass { made: Mutex::new(Vec::new()) };
    let host = host().ok_or_else(windows::core::Error::empty)?;
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let (root, pipeline) = PASS.pipeline(steps, format)
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))?;
    // SAFETY: a plain query on the device that owns the plane and heap.
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let heap = {
        let mut views = views.lock().unwrap_or_else(|e| e.into_inner());
        match views.as_ref() {
            Some(heap) => heap.clone(),
            None => views.insert(PlaneViews::new(&host.device, depth, plane, of, format, step)?).clone(),
        }
    };
    // SAFETY: the list holds this twin and its immutable heap until reset.
    let (base, target_base, target_step) = unsafe {
        list.SetDescriptorHeaps(&[Some(heap.source.clone())]);
        (heap.source.GetGPUDescriptorHandleForHeapStart(), heap.targets.GetCPUDescriptorHandleForHeapStart().ptr,
            host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize)
    };
    let (layers, mips) = (u32::from(of.DepthOrArraySize), u32::from(of.MipLevels));
    let (slices, levels) = scope.map_or((0..layers, 0..mips), |view| (view.slices.clone(), view.mip..view.mip + 1));
    for slice in slices {
        for mip in levels.clone() {
            let slot = slice * u32::from(of.MipLevels) + mip;
            let target = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: target_base + slot as usize * target_step };
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base.ptr + u64::from(slot) * u64::from(step) };
            // SAFETY: an open list, immutable SRV and live resources.
            unsafe {
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                let full = RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
                let rects = scope.filter(|view| !view.rects.is_empty()).map_or(std::slice::from_ref(&full), |view| view.rects);
                for rect in rects {
                    let scissor = RECT {
                        left: rect.left.max(0), top: rect.top.max(0),
                        right: rect.right.min(full.right), bottom: rect.bottom.min(full.bottom),
                    };
                    if scissor.left < scissor.right && scissor.top < scissor.bottom {
                        list.RSSetScissorRects(&[scissor]);
                        list.DrawInstanced(3, 1, 0, 0);
                    }
                }
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
pub(crate) fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
    scope: Option<&ClearScope<'_>>,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
    };
    let Some(through) = &twin.through else {
        // SAFETY: the two live textures have matching R32 subresources.
        unsafe {
            if let Some(scope) = scope {
                let mips = u32::from(depth.GetDesc().MipLevels);
                for slice in scope.slices.clone() {
                    let index = slice * mips + scope.mip;
                    list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                }
                #[cfg(test)]
                if !colour {
                    D32_SCOPED_PUBLISHES.fetch_add(scope.slices.len() as u64, Ordering::Relaxed);
                }
            } else {
                list.CopyResource(to, from);
            }
        }
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let mips = u32::from(of.MipLevels);
    let planes = mips * u32::from(of.DepthOrArraySize);
    let selected = || {
        let (slices, levels) = scope.map_or((0..u32::from(of.DepthOrArraySize), 0..mips),
            |view| (view.slices.clone(), view.mip..view.mip + 1));
        slices.flat_map(move |slice| levels.clone().map(move |mip| (slice * mips + mip) as usize))
    };
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        crate::barstat::rb(list, &[transition(through, common, dest)]);
        for i in selected() {
            let row = &rows[i];
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        crate::barstat::rb(list, &[transition(through, dest, source)]);
        for i in selected() {
            let row = &rows[i];
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        crate::barstat::rb(list, &[transition(through, source, common)]);
    }
}

#[cfg(test)]
pub(crate) static D32_SCOPED_PUBLISHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
