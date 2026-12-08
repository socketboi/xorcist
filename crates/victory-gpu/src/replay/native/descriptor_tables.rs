//! Reconstruct bounded volatile tables and proven direct slots from
//! descriptor writes in CPU issue order. Each Execute owns its heaps.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};

use super::{Buffer, Frame, bindless::ViewType, textures::{Texture, TextureView}};
use crate::descriptor::host::HOST_VIEW_HEAP_BOUND;
use crate::replay::wire::{DescriptorHeap, NONE, Slot, slot};

const TABLE_LIMIT: u32 = D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1;

pub(super) struct TableLayout {
    ranges: Vec<(Range<u32>, u8)>,
}

/// # Safety
/// The deserializer that owns `table` must keep its descriptor ranges alive.
pub(super) unsafe fn parse_table(table: &D3D12_ROOT_DESCRIPTOR_TABLE1) -> Result<TableLayout> {
    ensure!(table.NumDescriptorRanges > 0 && table.NumDescriptorRanges <= TABLE_LIMIT
        && !table.pDescriptorRanges.is_null(), "invalid descriptor table range array");
    // SAFETY: the caller retains the deserializer that owns the array.
    let ranges = unsafe { std::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize) };
    let mut previous_end = 0;
    let mut offsets = Vec::with_capacity(ranges.len());
    for range in ranges {
        let flags = range.Flags;
        let volatile = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
        let kind = match range.RangeType {
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV => slot::SRV,
            D3D12_DESCRIPTOR_RANGE_TYPE_UAV => slot::UAV,
            _ => anyhow::bail!("unsupported native descriptor range type"),
        };
        ensure!(range.NumDescriptors > 0 && range.NumDescriptors != u32::MAX
            && matches!(D3D12_DESCRIPTOR_RANGE_FLAGS(flags.0 & !volatile.0),
                D3D12_DESCRIPTOR_RANGE_FLAG_NONE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                    | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE)
            && flags.contains(volatile), "native replay requires bounded volatile descriptor ranges");
        let first = if range.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND {
            previous_end
        } else {
            range.OffsetInDescriptorsFromTableStart
        };
        let end = first.checked_add(range.NumDescriptors).filter(|&end| end <= TABLE_LIMIT)
            .context("descriptor range exceeds the supported heap size")?;
        offsets.push((first..end, kind));
        previous_end = end;
    }
    offsets.sort_unstable_by_key(|(range, _)| range.start);
    ensure!(offsets.windows(2).all(|pair| pair[0].0.end <= pair[1].0.start),
        "overlapping offsets in a native descriptor table");
    Ok(TableLayout { ranges: offsets })
}

struct HeapTimeline<'a> {
    source: &'a DescriptorHeap,
    writes: BTreeMap<u32, Slot>,
}

impl HeapTimeline<'_> {
    fn slot(&self, index: u32) -> Option<&Slot> {
        self.writes.get(&index).or_else(|| {
            let runs = &self.source.runs;
            let prior = runs.partition_point(|(start, _, _)| *start <= index);
            let (start, count, value) = runs.get(prior.checked_sub(1)?)?;
            (index - *start < *count).then_some(value)
        })
    }
}

pub(super) struct DescriptorTimeline<'a> {
    heaps: BTreeMap<u32, HeapTimeline<'a>>,
}

impl<'a> DescriptorTimeline<'a> {
    pub fn new(frame: &'a Frame) -> Result<Self> {
        let mut heaps = BTreeMap::new();
        for heap in &frame.descriptor_heaps {
            let max_count = if heap.kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 {
                D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
            } else {
                ensure!(heap.kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0,
                    "native replay accepts only shader-visible descriptor heaps");
                // Tier-three Radeon captures can contain a sparse retail
                // view heap and its raw twins. An exact native allocation
                // is required only for a proven direct index.
                HOST_VIEW_HEAP_BOUND
            };
            ensure!(heap.id != NONE && heap.count > 0 && heap.count <= max_count
                && heap.flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0,
                "invalid shader-visible heap {}: {} descriptors, flags {:#x}, maximum {}",
                heap.id, heap.count, heap.flags, max_count);
            let mut end = 0;
            for &(first, count, _) in &heap.runs {
                ensure!(count > 0 && first >= end, "unordered or overlapping descriptor runs in heap {}", heap.id);
                end = first.checked_add(count).filter(|&end| end <= heap.count)
                    .context("descriptor run exceeds its heap")?;
            }
            ensure!(heaps.insert(heap.id, HeapTimeline { source: heap, writes: BTreeMap::new() }).is_none(),
                "duplicate descriptor heap {}", heap.id);
        }
        Ok(Self { heaps })
    }

    pub fn update(&mut self, views: &[(u32, u32, Slot)]) -> Result<()> {
        let mut seen = BTreeSet::new();
        for &(id, index, value) in views {
            let heap = self.heaps.get_mut(&id).context("descriptor update refers to a missing heap")?;
            ensure!(index < heap.source.count, "descriptor update exceeds its heap");
            ensure!(seen.insert((id, index)), "duplicate slot in one Execute descriptor update");
            heap.writes.insert(index, value);
        }
        Ok(())
    }

    pub fn record_heap(&self, id: u32, output: &mut BatchDescriptors) -> Result<D3D12_DESCRIPTOR_HEAP_TYPE> {
        let heap = self.heaps.get(&id).context("binding a missing descriptor heap")?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE(heap.source.kind);
        if let std::collections::btree_map::Entry::Vacant(slot) = output.heaps.entry(id) {
            let mut captured = BatchHeap::default();
            if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
                let mut samplers = Vec::new();
                for (index, record) in (0..heap.source.count).filter_map(|index| heap.slot(index).map(|record| (index, record))) {
                    if record.kind == slot::EMPTY { continue; }
                    ensure!(record.kind == slot::SAMPLER && record.described == 1 && record.res == NONE && record.counter == NONE,
                        "invalid sampler descriptor at slot {index}");
                    const _: () = assert!(size_of::<D3D12_SAMPLER_DESC>() == 52);
                    // SAFETY: this is the captured description, whose wire
                    // bytes have no alignment guarantee.
                    let sampler = unsafe { record.desc.as_ptr().cast::<D3D12_SAMPLER_DESC>().read_unaligned() };
                    samplers.push((index, sampler));
                }
                captured.samplers = Some(samplers);
                captured.physical_count = Some(heap.source.count);
            }
            slot.insert(captured);
        }
        Ok(kind)
    }

    pub fn resolve(
        &self, heap: u32, base: u32, layout: &TableLayout, buffers: &BTreeMap<u32, Buffer<'_>>,
        textures: &BTreeMap<u32, Texture<'_>>,
        output: &mut BatchDescriptors,
    ) -> Result<Vec<ViewAccess>> {
        let source = self.heaps.get(&heap).context("root table refers to a missing descriptor heap")?;
        ensure!(source.source.kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0, "root resource table refers to a sampler heap");
        let output = output.heaps.get_mut(&heap).context("root table heap has not been captured for this Execute")?;
        let mut accesses = BTreeSet::new();
        for (range, kind) in &layout.ranges {
            let end = base.checked_add(range.end).filter(|&end| end <= source.source.count)
                .context("root descriptor range exceeds its bound heap")?;
            for index in base + range.start..end {
                let view = output.slot(source, index, buffers, textures)?;
                ensure!(view.kind() == *kind, "descriptor kind does not match the root range");
                accesses.insert(view.access());
            }
        }
        Ok(accesses.into_iter().collect())
    }

    pub fn resolve_direct(
        &self, heap: u32, slots: &BTreeSet<(u32, ViewType)>, buffers: &BTreeMap<u32, Buffer<'_>>,
        textures: &BTreeMap<u32, Texture<'_>>, output: &mut BatchDescriptors,
    ) -> Result<BTreeSet<ViewAccess>> {
        let source = self.heaps.get(&heap).context("direct heap is missing")?;
        let heap = output.heaps.get_mut(&heap).context("direct heap was not captured for this Execute")?;
        // Shader indices address the bound physical heap. Do not truncate
        // its extent to the greatest materialized descriptor.
        heap.physical_count = Some(source.source.count);
        slots.iter().map(|&(index, required)| {
            ensure!(index < source.source.count, "direct slot {index} exceeds the captured heap extent");
            let view = heap.slot(source, index, buffers, textures)
                .with_context(|| format!("direct slot {index}"))?;
            view.check_direct(required).with_context(|| format!("direct slot {index}"))?;
            Ok(view.access())
        }).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ViewAccess {
    pub kind: u8,
    pub resource: u32,
    pub texture: Option<TextureView>,
}

enum ViewDesc {
    Srv(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Uav(D3D12_UNORDERED_ACCESS_VIEW_DESC),
}

struct View {
    resource: u32,
    desc: ViewDesc,
    texture: Option<TextureView>,
}

impl View {
    fn kind(&self) -> u8 {
        match self.desc {
            ViewDesc::Srv(_) => slot::SRV,
            ViewDesc::Uav(_) => slot::UAV,
        }
    }

    fn access(&self) -> ViewAccess {
        ViewAccess { kind: self.kind(), resource: self.resource, texture: self.texture }
    }

    fn check_direct(&self, required: ViewType) -> Result<()> {
        let compatible = match (required, &self.desc) {
            (ViewType::RgbaUint2D, ViewDesc::Srv(desc)) =>
                desc.Format == DXGI_FORMAT_R8G8B8A8_UINT && desc.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D,
            (ViewType::Depth { array }, ViewDesc::Srv(desc)) =>
                matches!(desc.Format, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
                    && desc.ViewDimension == srv_dimension(array),
            (ViewType::Stencil { array }, ViewDesc::Srv(desc)) =>
                desc.Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT && desc.ViewDimension == srv_dimension(array),
            (ViewType::DepthUav { array }, ViewDesc::Uav(desc)) =>
                desc.Format == DXGI_FORMAT_R32_FLOAT && desc.ViewDimension == uav_dimension(array),
            (ViewType::StencilUav { array }, ViewDesc::Uav(desc)) =>
                desc.Format == DXGI_FORMAT_R8_UINT && desc.ViewDimension == uav_dimension(array),
            _ => false,
        };
        ensure!(self.texture.is_some() && compatible, "direct texture view kind, format or dimension disagrees with DXIL");
        Ok(())
    }

    fn from_slot(slot: &Slot, buffers: &BTreeMap<u32, Buffer<'_>>, textures: &BTreeMap<u32, Texture<'_>>) -> Result<Self> {
        if slot.kind == slot::UAV {
            ensure!(slot.described == 1 && slot.counter == NONE, "native UAV requires a described texture without a counter");
            let texture = textures.get(&slot.res).context("native UAV requires a writable Texture2D")?;
            const _: () = assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() <= size_of::<[u8; 52]>());
            // SAFETY: this captured slot has a native, possibly unaligned UAV description.
            let desc = unsafe { slot.desc.as_ptr().cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>().read_unaligned() };
            let view = texture.check_uav(&desc)?;
            return Ok(Self { resource: slot.res, desc: ViewDesc::Uav(desc), texture: Some(view) });
        }
        ensure!(slot.kind == slot::SRV && slot.described <= 1 && slot.res != NONE && slot.counter == NONE,
            "native replay requires a non-null SRV");
        let texture = textures.get(&slot.res);
        if slot.described == 0 {
            ensure!(texture.is_some_and(|texture| !texture.per_subresource()),
                "native replay requires a described SRV for raw buffers and depth planes");
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UINT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            return Ok(Self { resource: slot.res, desc: ViewDesc::Srv(desc), texture: Some(TextureView::FIRST) });
        }
        const _: () = assert!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() <= size_of::<[u8; 52]>());
        // SAFETY: the capture slot holds the Windows description's bytes,
        // but the array does not guarantee their native alignment.
        let desc = unsafe { slot.desc.as_ptr().cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>().read_unaligned() };
        if let Some(texture) = texture {
            let view = texture.check_srv(&desc)?;
            return Ok(Self { resource: slot.res, desc: ViewDesc::Srv(desc), texture: Some(view) });
        }
        let resource = buffers.get(&slot.res).context("SRV references an unknown resource")?;
        ensure!(!resource.reserved && resource.kind == D3D12_HEAP_TYPE_DEFAULT,
            "native descriptor replay requires a nonreserved DEFAULT buffer");
        ensure!(desc.Format == DXGI_FORMAT_R32_TYPELESS && desc.ViewDimension == D3D12_SRV_DIMENSION_BUFFER
            && desc.Shader4ComponentMapping == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            "native replay requires a raw buffer SRV with default component mapping");
        // SAFETY: BUFFER is the verified description discriminant.
        let buffer = unsafe { desc.Anonymous.Buffer };
        ensure!(buffer.Flags == D3D12_BUFFER_SRV_FLAG_RAW && buffer.StructureByteStride == 0
            && buffer.FirstElement.is_multiple_of(u64::from(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) / 4)
            && buffer.NumElements > 0
            && buffer.FirstElement.checked_add(u64::from(buffer.NumElements)).and_then(|end| end.checked_mul(4))
                .is_some_and(|end| end <= resource.len), "raw SRV has invalid bounds or alignment");
        Ok(Self { resource: slot.res, desc: ViewDesc::Srv(desc), texture: None })
    }
}

fn srv_dimension(array: bool) -> D3D12_SRV_DIMENSION {
    if array { D3D12_SRV_DIMENSION_TEXTURE2DARRAY } else { D3D12_SRV_DIMENSION_TEXTURE2D }
}

fn uav_dimension(array: bool) -> D3D12_UAV_DIMENSION {
    if array { D3D12_UAV_DIMENSION_TEXTURE2DARRAY } else { D3D12_UAV_DIMENSION_TEXTURE2D }
}

#[derive(Default)]
pub(super) struct BatchDescriptors {
    heaps: BTreeMap<u32, BatchHeap>,
}

#[derive(Default)]
struct BatchHeap {
    slots: BTreeMap<u32, View>,
    physical_count: Option<u32>,
    samplers: Option<Vec<(u32, D3D12_SAMPLER_DESC)>>,
}

impl BatchHeap {
    fn slot(
        &mut self, source: &HeapTimeline<'_>, index: u32, buffers: &BTreeMap<u32, Buffer<'_>>,
        textures: &BTreeMap<u32, Texture<'_>>,
    ) -> Result<&View> {
        Ok(match self.slots.entry(index) {
            std::collections::btree_map::Entry::Occupied(slot) => slot.into_mut(),
            std::collections::btree_map::Entry::Vacant(slot) => {
                let recorded = source.slot(index).context("missing slot in this Execute's descriptor snapshot")?;
                slot.insert(View::from_slot(recorded, buffers, textures)?)
            }
        })
    }
}

impl BatchDescriptors {
    pub fn materialize(
        &self, device: &ID3D12Device, resources: &BTreeMap<u32, ID3D12Resource>, view_limit: Option<u32>,
    ) -> Result<BTreeMap<u32, ID3D12DescriptorHeap>> {
        let mut heaps = BTreeMap::new();
        if self.heaps.is_empty() {
            return Ok(heaps);
        }
        for (&id, state) in &self.heaps {
            let kind = if state.samplers.is_some() {
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            } else {
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            };
            // SAFETY: this is a valid native descriptor heap type.
            let increment = unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize;
            let count = state.physical_count.unwrap_or_else(|| state.slots.last_key_value().map_or(1, |(&index, _)| index + 1));
            if kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && let Some(max) = view_limit {
                ensure!(count <= max, "replay view heap {id} needs {count} descriptors but the adapter supports {max}");
            }
            // SAFETY: slot indices are preflight-bounded, and count is positive.
            let heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind, NumDescriptors: count, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
                })?
            };
            // SAFETY: the heap remains live and owns all checked slots.
            let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
            if let Some(samplers) = &state.samplers {
                for &(index, sampler) in samplers {
                    let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + index as usize * increment };
                    // SAFETY: the snapshot contains this sampler in a slot of the retained heap.
                    unsafe { device.CreateSampler(&sampler, handle) };
                }
            }
            for (&index, view) in &state.slots {
                let resource = resources.get(&view.resource).context("missing native view resource")?;
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + index as usize * increment };
                // SAFETY: preflight checked the view and this slot is
                // inside the retained heap at the proper native stride.
                unsafe {
                    match &view.desc {
                        ViewDesc::Srv(desc) => device.CreateShaderResourceView(resource, Some(desc), handle),
                        ViewDesc::Uav(desc) => device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(desc), handle),
                    }
                }
            }
            heaps.insert(id, heap);
        }
        Ok(heaps)
    }
}
