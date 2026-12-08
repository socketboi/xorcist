//! Device-local Texture2D views and full-subresource copies.
//! The archive carries host footprints, not the guest tiled layout.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT};
use windows::core::Interface;

use super::{D3D12_RESOURCE_STATE_COMMON as COMMON, Frame, gpu};
use crate::replay::wire::{Content, Desc, Loc, NONE, Place, Resource, Slot, slot};

fn depth(desc: &Desc) -> bool {
    matches!(DXGI_FORMAT(desc.format), DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS)
        && D3D12_RESOURCE_FLAGS(desc.flags).contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        && desc.flags & !(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE).0 == 0
}

fn twin_format(desc: &Desc) -> Option<DXGI_FORMAT> {
    if D3D12_RESOURCE_FLAGS(desc.flags) != D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS { return None; }
    match DXGI_FORMAT(desc.format) {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UINT => Some(DXGI_FORMAT_R8_UINT),
        _ => None,
    }
}

pub(super) fn supported(desc: &Desc) -> bool {
    desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0
        && (1..=u64::from(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION)).contains(&desc.width)
        && (1..=D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION).contains(&desc.height)
        && desc.samples == [1, 0]
        && desc.layout == D3D12_TEXTURE_LAYOUT_UNKNOWN.0
        && ((depth(desc) || twin_format(desc).is_some()) && (1..=D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION as u16).contains(&desc.depth)
            && (1..=desc.width.max(u64::from(desc.height)).ilog2() as u16 + 1).contains(&desc.mips)
            || desc.depth == 1 && desc.mips == 1 && desc.format == DXGI_FORMAT_R8G8B8A8_UINT.0
            && matches!(D3D12_RESOURCE_FLAGS(desc.flags), D3D12_RESOURCE_FLAG_NONE | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
}

pub(in crate::replay) fn texture_snapshot_candidate(desc: &Desc, place: &Place) -> bool {
    // A native snapshot has no producer coverage before the capture window.
    // Only the default zeroed allocation contract is sufficient for it.
    supported(desc) && matches!(place, Place::Committed { props, flags }
        if props.kind == D3D12_HEAP_TYPE_DEFAULT.0 && *flags == 0)
}

/// A pre-existing depth allocation or typed counterpart whose texels must
/// come from captured full-subresource producers.
pub(in crate::replay) fn producer_defined_depth_candidate(desc: &Desc, place: &Place, counterpart: bool) -> bool {
    (depth(desc) || counterpart && twin_format(desc).is_some()) && supported(desc)
        && matches!(place, Place::Committed { props, flags }
        if props.kind == D3D12_HEAP_TYPE_DEFAULT.0 && *flags == D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0)
}

pub(in crate::replay) fn detile_candidate(desc: &Desc, place: &Place) -> bool {
    supported(desc) && desc.format == DXGI_FORMAT_R8G8B8A8_UINT.0 && desc.flags == 0
        && matches!(place, Place::Committed { props, flags }
            if props.kind == D3D12_HEAP_TYPE_DEFAULT.0
                && matches!(D3D12_HEAP_FLAGS(*flags), D3D12_HEAP_FLAG_NONE | D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TextureView {
    mips: [u32; 2],
    slices: [u32; 2],
    plane: u32,
}

impl TextureView {
    pub const FIRST: Self = Self { mips: [0, 1], slices: [0, 1], plane: 0 };

    pub fn subresources(self, texture: &Texture<'_>) -> impl Iterator<Item = u32> {
        let mips = u32::from(texture.desc.mips);
        let plane_base = mips * u32::from(texture.desc.depth) * self.plane;
        (self.slices[0]..self.slices[1]).flat_map(move |slice| {
            (self.mips[0]..self.mips[1]).map(move |mip| plane_base + slice * mips + mip)
        })
    }
}

pub(super) struct Texture<'a> {
    desc: &'a Desc,
    pub snapshot: Vec<&'a Content>,
    pub detile: bool,
    pub entry: D3D12_RESOURCE_STATES,
    heap_flags: D3D12_HEAP_FLAGS,
    clear: Option<D3D12_CLEAR_VALUE>,
}

impl<'a> Texture<'a> {
    pub fn dimensions(&self) -> [u32; 2] {
        [self.desc.width as u32, self.desc.height]
    }

    pub fn subresources(&self) -> u32 {
        gpu::subresources(self.desc)
    }

    fn subresource_dimensions(&self, sub: u32) -> [u32; 2] {
        let mip = sub % u32::from(self.desc.mips);
        self.dimensions().map(|axis| (axis >> mip).max(1))
    }

    fn depth_format(&self) -> DXGI_FORMAT {
        if gpu::planes(self.desc.format) == 2 { DXGI_FORMAT_D32_FLOAT_S8X24_UINT }
        else { DXGI_FORMAT_D32_FLOAT }
    }

    pub fn depth(&self) -> bool {
        depth(self.desc)
    }

    pub fn per_subresource(&self) -> bool {
        self.depth() || twin_format(self.desc).is_some()
    }

    pub fn unordered(&self) -> bool {
        self.desc.flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0
    }

    pub fn from_frame(frame: &'a Frame, resource: &'a Resource, detile: bool) -> Result<Self> {
        let Place::Committed { props, flags } = &resource.place else {
            anyhow::bail!("texture {} requires a committed allocation for native replay", resource.id);
        };
        let [entry, ..] = resource.state.as_slice() else {
            anyhow::bail!("texture {} requires a native entry state", resource.id);
        };
        let entry = D3D12_RESOURCE_STATES(*entry as i32);
        let initial = !resource.late && !detile && texture_snapshot_candidate(&resource.desc, &resource.place);
        let produced = !resource.late && !detile && producer_defined_depth_candidate(&resource.desc, &resource.place, true);
        ensure!(resource.state.len() == 1 || (initial || produced)
            && resource.state.len() == gpu::subresources(&resource.desc) as usize
            && resource.state.iter().all(|&state| state == COMMON.0 as u32),
            "texture {} has an unsupported entry state vector", resource.id);
        let created = D3D12_RESOURCE_STATES(resource.made_in);
        let heap_flags = D3D12_HEAP_FLAGS(*flags);
        let detile_state = |state| matches!(state, D3D12_RESOURCE_STATE_COMMON | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let supported_boundary = if detile {
            detile_candidate(&resource.desc, &resource.place) && detile_state(entry) && detile_state(created)
        } else {
            let legal_flags = if depth(&resource.desc) || twin_format(&resource.desc).is_some() {
                D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
            } else {
                D3D12_HEAP_FLAG_NONE
            };
            heap_flags.0 & !legal_flags.0 == 0 && entry == COMMON
                && (initial || (produced || resource.late) && created == entry)
        };
        ensure!(supported(&resource.desc) && !resource.idle
            && props.kind == D3D12_HEAP_TYPE_DEFAULT.0 && supported_boundary,
            "texture {} is outside the native Texture2D replay contract", resource.id);
        let mut snapshot: Vec<_> = frame.contents.iter().filter(|c| c.res == resource.id).collect();
        if initial {
            snapshot.sort_unstable_by_key(|content| content.first);
            let mut end = 0;
            for content in &snapshot {
                ensure!(content.first == end && content.count > 0 && content.len > 0,
                    "texture {} snapshot has a gap or overlap", resource.id);
                end += u64::from(content.count);
            }
            ensure!(end == u64::from(gpu::subresources(&resource.desc)),
                "texture {} requires a complete initial snapshot", resource.id);
        } else {
            ensure!(snapshot.is_empty(), "texture {} has unexpected initial contents", resource.id);
        }
        let mut texture = Self { desc: &resource.desc, snapshot, detile, entry, heap_flags, clear: None };
        if let Some([format, depth_bits, stencil, ..]) = resource.clear {
            let value = f32::from_bits(depth_bits);
            ensure!(texture.depth() && format as i32 == texture.depth_format().0 && (0.0..=1.0).contains(&value),
                "texture {} has an incompatible optimized depth clear", resource.id);
            texture.clear = Some(D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT(format as i32),
                Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: value, Stencil: stencil as u8 } },
            });
        }
        Ok(texture)
    }

    pub fn snapshot_footprints(&self, device: &ID3D12Device, content: &Content)
        -> Result<Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>>
    {
        let (footprints, len) = gpu::footprints(device, &gpu::to_desc(self.desc), content.first as u32, content.count);
        ensure!(len == content.len && len < u64::MAX,
            "texture {} snapshot length does not match Windows copy footprints", content.res);
        Ok(footprints)
    }

    pub fn check_copy(&self, sub: u32, footprint: &Loc, buffer_size: u64) -> Result<u64> {
        let Loc::Placed { offset, format, size, pitch, .. } = *footprint else {
            anyhow::bail!("texture copy requires a linear placed footprint");
        };
        ensure!(sub < self.subresources(), "invalid Texture2D copy subresource");
        let [width, height] = self.subresource_dimensions(sub);
        // Windows copy footprints expose separate R32 and R8 planes of D32S8.
        let stencil = sub >= u32::from(self.desc.mips) * u32::from(self.desc.depth);
        let compatible = if stencil {
            DXGI_FORMAT(format) == DXGI_FORMAT_R8_TYPELESS
        } else if self.depth() {
            matches!(DXGI_FORMAT(format), DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_TYPELESS)
        } else if let Some(typed) = twin_format(self.desc) {
            format == self.desc.format || format == typed.0
                || typed == DXGI_FORMAT_R8_UINT && format == DXGI_FORMAT_R8_TYPELESS.0
                || typed == DXGI_FORMAT_R32_FLOAT && format == DXGI_FORMAT_R32_TYPELESS.0
        } else {
            format == self.desc.format
        };
        let row = u64::from(width) * if stencil || twin_format(self.desc) == Some(DXGI_FORMAT_R8_UINT) { 1 } else { 4 };
        ensure!(compatible && size == [width, height, 1]
            && offset.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
            && u64::from(pitch) >= row && pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
            "invalid full Texture2D copy footprint");
        let span = u64::from(pitch) * u64::from(height - 1) + row;
        ensure!(offset.checked_add(span).is_some_and(|end| end <= buffer_size),
            "Texture2D copy footprint exceeds its buffer");
        Ok(row)
    }

    pub fn check_depth_copy(&self, sub: u32, source: &Self, source_sub: u32) -> Result<()> {
        ensure!(self.depth() && source.depth() && self.depth_format() == source.depth_format()
            && sub < self.subresources() && source_sub < source.subresources(),
            "incompatible depth/stencil copy subresources");
        let plane = |texture: &Self, sub: u32| sub / (u32::from(texture.desc.mips) * u32::from(texture.desc.depth));
        ensure!(self.subresource_dimensions(sub) == source.subresource_dimensions(source_sub)
            && plane(self, sub) == plane(source, source_sub),
            "depth/stencil copy requires the same plane and full dimensions");
        Ok(())
    }

    pub fn check_srv(&self, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Result<TextureView> {
        ensure!(desc.Shader4ComponentMapping == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
            && self.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0,
            "unsupported Texture2D SRV component mapping or resource flags");
        let (mip, mips, slice, slices, plane, clamp) = match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D if self.desc.depth == 1 => {
                // SAFETY: TEXTURE2D is the checked discriminant.
                let view = unsafe { desc.Anonymous.Texture2D };
                (view.MostDetailedMip, view.MipLevels, 0, 1, view.PlaneSlice, view.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: TEXTURE2DARRAY is the checked discriminant.
                let view = unsafe { desc.Anonymous.Texture2DArray };
                (view.MostDetailedMip, view.MipLevels, view.FirstArraySlice, view.ArraySize,
                    view.PlaneSlice, view.ResourceMinLODClamp)
            }
            _ => anyhow::bail!("unsupported Texture2D SRV dimension"),
        };
        let resource = DXGI_FORMAT(self.desc.format);
        let compatible = if self.depth() {
            matches!((resource, plane, desc.Format),
                (DXGI_FORMAT_R32_TYPELESS, 0, DXGI_FORMAT_R32_FLOAT)
                | (DXGI_FORMAT_R32G8X24_TYPELESS, 0, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
                | (DXGI_FORMAT_R32G8X24_TYPELESS, 1, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT))
        } else if let Some(typed) = twin_format(self.desc) {
            desc.Format == typed && plane == 0
        } else {
            // The current color route is a single Texture2D UINT image.
            desc.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D && resource == desc.Format && plane == 0
        };
        ensure!(compatible && clamp == 0.0, "unsupported Texture2D SRV format, plane or LOD clamp");
        let all_mips = u32::from(self.desc.mips);
        let all_slices = u32::from(self.desc.depth);
        let mip_end = if mips == u32::MAX { Some(all_mips) } else { mip.checked_add(mips) };
        let mip_end = mip_end.filter(|&end| mip < end && end <= all_mips).context("Texture2D SRV mip range exceeds its texture")?;
        let slice_end = slice.checked_add(slices).filter(|&end| slice < end && end <= all_slices)
            .context("Texture2D SRV array range exceeds its texture")?;
        Ok(TextureView { mips: [mip, mip_end], slices: [slice, slice_end], plane })
    }

    pub fn check_uav(&self, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Result<TextureView> {
        ensure!(self.unordered() && desc.Format == twin_format(self.desc).unwrap_or(DXGI_FORMAT_R8G8B8A8_UINT),
            "unsupported Texture2D UAV type or format");
        let (mip, slice, count, plane) = match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D if self.desc.depth == 1 => {
                // SAFETY: TEXTURE2D is the checked discriminant.
                let view = unsafe { desc.Anonymous.Texture2D };
                (view.MipSlice, 0, 1, view.PlaneSlice)
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY if twin_format(self.desc).is_some() => {
                // SAFETY: TEXTURE2DARRAY is the checked discriminant.
                let view = unsafe { desc.Anonymous.Texture2DArray };
                (view.MipSlice, view.FirstArraySlice, view.ArraySize, view.PlaneSlice)
            }
            _ => anyhow::bail!("unsupported Texture2D UAV dimension"),
        };
        ensure!(plane == 0 && mip < u32::from(self.desc.mips), "Texture2D UAV mip or plane exceeds its texture");
        let end = slice.checked_add(count).filter(|&end| slice < end && end <= u32::from(self.desc.depth))
            .context("Texture2D UAV array range exceeds its texture")?;
        Ok(TextureView { mips: [mip, mip + 1], slices: [slice, end], plane })
    }

    pub fn check_dsv(&self, view: &Slot, clear: D3D12_CLEAR_FLAGS) -> Result<Vec<u32>> {
        ensure!(self.depth() && view.kind == slot::DSV && view.counter == NONE && view.described <= 1,
            "native depth clear requires a D32 depth-stencil view");
        let desc = saved_dsv(view);
        ensure!(desc.is_some() || self.desc.format == self.depth_format().0,
            "typeless depth requires a described DSV");
        let desc = desc.unwrap_or_else(|| D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: self.depth_format(),
            ViewDimension: if self.desc.depth == 1 { D3D12_DSV_DIMENSION_TEXTURE2D }
                else { D3D12_DSV_DIMENSION_TEXTURE2DARRAY },
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                    MipSlice: 0, FirstArraySlice: 0, ArraySize: u32::from(self.desc.depth),
                },
            }, ..Default::default()
        });
        ensure!(desc.Format == self.depth_format()
            && (desc.Flags.0 & !(D3D12_DSV_FLAG_READ_ONLY_DEPTH | D3D12_DSV_FLAG_READ_ONLY_STENCIL).0) == 0
            && (!clear.contains(D3D12_CLEAR_FLAG_DEPTH) || !desc.Flags.contains(D3D12_DSV_FLAG_READ_ONLY_DEPTH))
            && (!clear.contains(D3D12_CLEAR_FLAG_STENCIL) || !desc.Flags.contains(D3D12_DSV_FLAG_READ_ONLY_STENCIL)),
            "native DSV must allow writes to every selected plane");
        ensure!(gpu::planes(self.desc.format) == 2 || !clear.contains(D3D12_CLEAR_FLAG_STENCIL),
            "stencil clear requires a stencil plane");
        let (mip, first, len) = match desc.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE2D if self.desc.depth == 1 => {
                // SAFETY: this is the checked discriminant.
                (unsafe { desc.Anonymous.Texture2D }.MipSlice, 0, 1)
            }
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: this is the checked discriminant.
                let array = unsafe { desc.Anonymous.Texture2DArray };
                (array.MipSlice, array.FirstArraySlice, array.ArraySize)
            }
            _ => anyhow::bail!("native DSV must describe Texture2D or Texture2DArray"),
        };
        let mips = u32::from(self.desc.mips);
        let slices = u32::from(self.desc.depth);
        ensure!(mip < mips && len != 0 && first.checked_add(len).is_some_and(|end| end <= slices),
            "native DSV subresource range exceeds its texture");
        let mut selected = Vec::new();
        for (plane, flag) in [D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL].into_iter().enumerate() {
            if clear.contains(flag) {
                selected.extend((first..first + len).map(|slice| mip + slice * mips + plane as u32 * mips * slices));
            }
        }
        Ok(selected)
    }

    pub fn check_clear_rects(&self, sub: u32, rects: &[[i32; 4]]) -> Result<()> {
        let [width, height] = self.subresource_dimensions(sub).map(|axis| axis as i32);
        ensure!(rects.iter().all(|&[left, top, right, bottom]| left >= 0 && top >= 0
            && right > left && bottom > top && right <= width && bottom <= height),
            "native DSV clear rectangles must be contained in the selected mip");
        Ok(())
    }

    pub fn create(&self, device: &ID3D12Device) -> Result<ID3D12Resource> {
        if self.unordered() {
            let mut caps = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: twin_format(self.desc).unwrap_or(DXGI_FORMAT_R8G8B8A8_UINT), ..Default::default()
            };
            // SAFETY: the feature selector matches the output structure.
            unsafe {
                device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut caps).cast(), size_of_val(&caps) as u32)?;
            }
            ensure!(caps.Support1.contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
                && caps.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE),
                "adapter lacks required typed UAV loads or stores for format {:?}", caps.Format);
        }
        let mut native = None;
        // SAFETY: the bounded texture and its initial state passed archive validation.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                self.heap_flags, &gpu::to_desc(self.desc), self.entry,
                self.clear.as_ref().map(std::ptr::from_ref), &mut native,
            )?;
        }
        let texture: ID3D12Resource = native.context("could not create the captured Texture2D")?;
        if self.heap_flags.contains(D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT) {
            // SAFETY: the capture declares this pageable allocation, which
            // must be made resident before any replay queue uses it.
            let made = unsafe { device.MakeResident(&[Some(texture.cast()?)]) };
            crate::residency::trace::record(crate::residency::trace::Call::Replay, &made);
            made?;
        }
        Ok(texture)
    }

}

fn saved_dsv(view: &Slot) -> Option<D3D12_DEPTH_STENCIL_VIEW_DESC> {
    const _: () = assert!(size_of::<D3D12_DEPTH_STENCIL_VIEW_DESC>() <= size_of::<[u8; 52]>());
    // SAFETY: a described slot stores the captured native descriptor in its byte array.
    (view.described != 0).then(|| unsafe { view.desc.as_ptr().cast::<D3D12_DEPTH_STENCIL_VIEW_DESC>().read_unaligned() })
}

pub(super) struct DepthViews {
    _heap: ID3D12DescriptorHeap,
    handles: std::collections::HashMap<Slot, D3D12_CPU_DESCRIPTOR_HANDLE>,
}

impl DepthViews {
    pub fn create(
        device: &ID3D12Device, batches: &[Vec<Vec<super::Cmd>>], resources: &BTreeMap<u32, ID3D12Resource>,
    ) -> Result<Option<Self>> {
        let views: std::collections::HashSet<_> = batches.iter().flatten().flatten().filter_map(|command| {
            if let super::Cmd::ClearDepth { view, .. } = command { Some(*view) } else { None }
        }).collect();
        if views.is_empty() {
            return Ok(None);
        }
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        // SAFETY: every captured descriptor was validated with its resource in preflight.
        unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind, NumDescriptors: u32::try_from(views.len())?, ..Default::default()
            })?;
            let start = heap.GetCPUDescriptorHandleForHeapStart();
            let stride = device.GetDescriptorHandleIncrementSize(kind) as usize;
            let mut handles = std::collections::HashMap::new();
            for (index, view) in views.into_iter().enumerate() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + index * stride };
                device.CreateDepthStencilView(&resources[&view.res], saved_dsv(&view).as_ref().map(std::ptr::from_ref), handle);
                handles.insert(view, handle);
            }
            Ok(Some(Self { _heap: heap, handles }))
        }
    }

    pub fn handle(&self, view: Slot) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.handles[&view]
    }
}

pub(super) fn copy_location(buffer: &ID3D12Resource, loc: &Loc) -> D3D12_TEXTURE_COPY_LOCATION {
    let Loc::Placed { offset, format, size, pitch, .. } = *loc else {
        unreachable!("preflight only accepts linear placed footprints");
    };
    gpu::placed_location(buffer, D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(format), Width: size[0], Height: size[1],
            Depth: size[2], RowPitch: pitch,
        },
    })
}
