//! The native GPU tile bindings of one reserved texture before publication.
//! The Windows resource mapping is GPU-only. CPU views only select the backing.
//! Virtual tiles are resource-relative and backing pages name a generation.

use super::{AliasFootprint, SectionIdentity, TILE_BYTES, covers_exactly};
use windows::Win32::Graphics::Direct3D12::*;

pub(super) struct VirtualTiles {
    pub(super) subresource: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) packed: bool,
    pub(super) start: usize,
    pub(super) count: usize,
}

/// Decode one-plane native tiling. For arrays D3D12 reports the first
/// packed tail and the same packing relative to the start of each slice.
/// The query entries for packed subresources carry no dimensions.
pub(super) fn resource_regions(
    total: u32,
    mips: u32,
    slices: u32,
    packed: D3D12_PACKED_MIP_INFO,
    tilings: &[D3D12_SUBRESOURCE_TILING],
) -> Option<Vec<VirtualTiles>> {
    if total == 0 || slices == 0 || !total.is_multiple_of(slices) {
        return None;
    }
    let per_slice = total / slices;
    let standard = u32::from(packed.NumStandardMips);
    let tail_levels = u32::from(packed.NumPackedMips);
    if mips == 0 || standard + tail_levels != mips {
        return None;
    }
    let tail = packed.StartTileIndexInOverallResource;
    let tail_tiles = packed.NumTilesForPackedMips;
    if tail_levels != 0 && (tail_tiles == 0 || tail.checked_add(tail_tiles)? > per_slice) {
        return None;
    }
    let mut regions = Vec::new();
    for slice in 0..slices {
        let first = slice.checked_mul(mips)?;
        let begin = slice * per_slice;
        let end = begin + per_slice;
        for mip in 0..standard {
            let subresource = first.checked_add(mip)?;
            let t = tilings.get(subresource as usize)?;
            let start = t.StartTileIndexInOverallResource;
            let width = t.WidthInTiles;
            let height = u32::from(t.HeightInTiles);
            let count = width.checked_mul(height)?.checked_mul(u32::from(t.DepthInTiles))?;
            if start == D3D12_PACKED_TILE || count == 0 || start < begin || start.checked_add(count)? > end {
                return None;
            }
            regions.push(VirtualTiles {
                subresource, width, height, packed: false, start: start as usize, count: count as usize,
            });
        }
        if tail_levels != 0 {
            regions.push(VirtualTiles {
                subresource: first.checked_add(standard)?,
                width: tail_tiles,
                height: 1,
                packed: true,
                start: (begin + tail) as usize,
                count: tail_tiles as usize,
            });
        }
    }
    Some(regions)
}

pub(super) struct TileTarget {
    pub(super) heap: ID3D12Heap,
    pub(super) tile: u32,
    /// A whole page of the section generation, or a private padding tile.
    pub(super) section_page: Option<u32>,
}

struct TileUpdate {
    heap: ID3D12Heap,
    coord: D3D12_TILED_RESOURCE_COORDINATE,
    region: D3D12_TILE_REGION_SIZE,
    starts: Vec<u32>,
    counts: Vec<u32>,
}

pub(super) struct GpuTilePlan {
    updates: Vec<TileUpdate>,
    footprint: AliasFootprint,
}

pub(super) struct GpuTileLayout<'a> {
    total: usize,
    regions: &'a [VirtualTiles],
}

impl<'a> GpuTileLayout<'a> {
    /// Reject incomplete or overlapping layouts before allocating backing.
    pub(super) fn new(total: usize, regions: &'a [VirtualTiles]) -> Option<Self> {
        let coverage: Vec<_> = regions.iter().map(|r| (r.start, r.count)).collect();
        if total == 0 || !covers_exactly(total, &coverage) {
            return None;
        }
        let mut subresources = std::collections::BTreeSet::new();
        if regions.iter().any(|r| {
            r.count == 0
                || r.width.checked_mul(r.height).is_none_or(|plane| plane == 0)
                || !subresources.insert(r.subresource)
        }) {
            return None;
        }
        Some(Self { total, regions })
    }

    /// Ownership and the native updates describe the same resolved backing.
    pub(super) fn bind(
        self,
        section: SectionIdentity,
        targets: &[TileTarget],
        orders: std::sync::Arc<crate::gpu_va::PhysicalOrders>,
    ) -> Option<GpuTilePlan> {
        if targets.len() != self.total {
            return None;
        }
        let mut updates = Vec::new();
        for r in self.regions {
            let plane = r.width * r.height;
            let tiles = &targets[r.start..r.start + r.count];
            let mut off = 0;
            while let Some(first) = tiles.get(off) {
                let same_heap = tiles[off..].iter().take_while(|t| t.heap == first.heap);
                let mut starts: Vec<u32> = Vec::new();
                let mut counts: Vec<u32> = Vec::new();
                let mut span = 0u32;
                for target in same_heap {
                    if let (Some(&start), Some(count)) = (starts.last(), counts.last_mut())
                        && start.checked_add(*count) == Some(target.tile)
                    {
                        *count += 1;
                    } else {
                        starts.push(target.tile);
                        counts.push(1);
                    }
                    span += 1;
                }
                let local = u32::try_from(off).ok()?;
                let (x, y, z) = if r.packed {
                    (local, 0, 0)
                } else {
                    (local % r.width, (local / r.width) % r.height, local / plane)
                };
                updates.push(TileUpdate {
                    heap: first.heap.clone(),
                    coord: D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: y, Z: z, Subresource: r.subresource },
                    region: D3D12_TILE_REGION_SIZE { NumTiles: span, ..Default::default() },
                    starts,
                    counts,
                });
                off += span as usize;
            }
        }
        let mut footprint = AliasFootprint::new(section, targets.iter().map(|t| t.section_page).collect(), orders);
        footprint.host_bytes = self.total as u64 * TILE_BYTES;
        Some(GpuTilePlan { updates, footprint })
    }
}

impl GpuTilePlan {

    /// Queue the already validated Windows commands. The caller must fence
    /// before making the reserved texture available to an independent queue.
    pub(super) fn enqueue(&self, queue: &ID3D12CommandQueue, texture: &ID3D12Resource) {
        for update in &self.updates {
            // SAFETY: prepare checked exact virtual coverage. The backing
            // builder resolves tiles inside retained heaps, and the caller
            // supplies the reserved texture used to obtain this tiling.
            unsafe {
                queue.UpdateTileMappings(
                    texture,
                    1,
                    Some(&raw const update.coord),
                    Some(&raw const update.region),
                    &update.heap,
                    update.starts.len() as u32,
                    None,
                    Some(update.starts.as_ptr()),
                    Some(update.counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
    }

    pub(super) fn into_footprint(self) -> AliasFootprint {
        self.footprint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_array_tail_is_relative_to_each_reported_slice() {
        let std = |start| D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 2, HeightInTiles: 2, DepthInTiles: 1, StartTileIndexInOverallResource: start,
        };
        let tail = D3D12_SUBRESOURCE_TILING { StartTileIndexInOverallResource: D3D12_PACKED_TILE, ..Default::default() };
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 1, NumPackedMips: 2, NumTilesForPackedMips: 2, StartTileIndexInOverallResource: 4,
        };
        let tilings = [std(0), tail, tail, std(6), tail, tail];
        let regions = resource_regions(12, 3, 2, packed, &tilings).unwrap();
        let positions: Vec<_> = regions.iter().map(|r| (r.subresource, r.start, r.count, r.packed)).collect();
        assert_eq!(positions, [(0, 0, 4, false), (1, 4, 2, true), (3, 6, 4, false), (4, 10, 2, true)]);
        assert!(GpuTileLayout::new(12, &regions).is_some());
        assert!(resource_regions(12, 3, 2, packed, &tilings[..3]).is_none());
        assert!(resource_regions(11, 3, 2, packed, &tilings).is_none());
        assert!(resource_regions(12, 3, 2, packed, &[std(0), tail, tail, std(5), tail, tail]).is_none());
        let wrong_tail = D3D12_PACKED_MIP_INFO { StartTileIndexInOverallResource: 3, ..packed };
        let inconsistent = resource_regions(12, 3, 2, wrong_tail, &tilings).unwrap();
        assert!(GpuTileLayout::new(12, &inconsistent).is_none());
    }

    #[test]
    fn fully_packed_arrays_and_volume_tile_dimensions_are_distinct() {
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 0, NumPackedMips: 3, NumTilesForPackedMips: 1, StartTileIndexInOverallResource: 0,
        };
        let regions = resource_regions(2, 3, 2, packed, &[]).unwrap();
        assert_eq!(regions.iter().map(|r| (r.subresource, r.start)).collect::<Vec<_>>(), [(0, 0), (3, 1)]);
        assert!(GpuTileLayout::new(2, &regions).is_some());

        let standard = D3D12_PACKED_MIP_INFO { NumStandardMips: 1, ..Default::default() };
        let tile = D3D12_SUBRESOURCE_TILING { WidthInTiles: 4, HeightInTiles: 2, DepthInTiles: 3, StartTileIndexInOverallResource: 0 };
        let regions = resource_regions(24, 1, 1, standard, &[tile]).unwrap();
        assert_eq!((regions[0].width, regions[0].height, regions[0].count), (4, 2, 24));
    }

    #[test]
    fn packed_array_last_mips_map_and_read_independent_values_on_d3d12() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::CreateEventW;
        use windows::core::Interface;

        let Some(device) = super::super::test_device("packed native array tiles") else { return };
        const MIPS: u16 = 9;
        const SLICES: u16 = 2;
        const PIXELS: [[u8; 4]; 2] = [[0x12, 0x23, 0x34, 0x45], [0xfe, 0xde, 0xbe, 0x9e]];
        // SAFETY: all native resources share this device and outlive their queue fences.
        unsafe {
            let description = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256, Height: 256, DepthOrArraySize: SLICES, MipLevels: MIPS,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut resource = None;
            device.CreateReservedResource(&description, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut resource).unwrap();
            let texture: ID3D12Resource = resource.unwrap();
            let mut total = 0;
            let mut count = u32::from(MIPS * SLICES);
            let mut packed = D3D12_PACKED_MIP_INFO::default();
            let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); count as usize];
            device.GetResourceTiling(&texture, Some(&mut total), Some(&mut packed), None, Some(&mut count), 0, tilings.as_mut_ptr());
            assert!(packed.NumPackedMips != 0, "fixture needs packed mips");
            let regions = resource_regions(total, u32::from(MIPS), u32::from(SLICES), packed, &tilings[..count as usize]).unwrap();
            let (tail_start, tail_stride) = (packed.StartTileIndexInOverallResource as usize, total as usize / usize::from(SLICES));
            assert_eq!(regions.iter().filter(|r| r.packed).map(|r| r.start).collect::<Vec<_>>(), [tail_start, tail_start + tail_stride]);

            let mut heap = None;
            device.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: u64::from(total) * TILE_BYTES,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                ..Default::default()
            }, &mut heap).unwrap();
            let heap: ID3D12Heap = heap.unwrap();
            let targets: Vec<_> = (0..total).map(|tile| TileTarget { heap: heap.clone(), tile, section_page: Some(tile) }).collect();
            let identity = SectionIdentity::for_test(1, 1);
            let mapping = GpuTileLayout::new(total as usize, &regions).unwrap()
                .bind(identity, &targets, Default::default()).unwrap();
            let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
            }).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            mapping.enqueue(&copy_queue, &texture);
            crate::host::finish_copy_mapping(&copy_queue, &fence, 1, event);

            let buffer = |kind, state| {
                let mut resource = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1024, Height: 1,
                        DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() }, state, None, &mut resource,
                ).unwrap();
                resource.unwrap()
            };
            let upload: ID3D12Resource = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback: ID3D12Resource = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            for (slice, pixel) in PIXELS.iter().enumerate() {
                std::ptr::copy_nonoverlapping(pixel.as_ptr(), ptr.cast::<u8>().add(slice * 512), pixel.len());
            }
            upload.Unmap(0, None);
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let transfer = |slice, buffer: &ID3D12Resource, read| {
                let tex = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(texture.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: u32::from(MIPS) * (slice + 1) - 1 },
                };
                let bytes = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: u64::from(slice) * 512,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 1, Height: 1, Depth: 1, RowPitch: 256 },
                    } },
                };
                let (to, from) = if read { (&bytes, &tex) } else { (&tex, &bytes) };
                list.CopyTextureRegion(to, 0, 0, 0, from, None);
                drop(std::mem::ManuallyDrop::into_inner(tex.pResource));
                drop(std::mem::ManuallyDrop::into_inner(bytes.pResource));
            };
            for slice in 0..u32::from(SLICES) { transfer(slice, &upload, false); }
            crate::barstat::rb(&list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            for slice in 0..u32::from(SLICES) { transfer(slice, &readback, true); }
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            crate::host::finish_copy_mapping(&queue, &fence, 2, event);
            CloseHandle(event).unwrap();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            for (slice, expected) in PIXELS.iter().enumerate() {
                assert_eq!(std::slice::from_raw_parts(ptr.cast::<u8>().add(slice * 512), expected.len()), expected);
            }
            readback.Unmap(0, None);
        }
    }

    #[test]
    fn layout_rejects_partial_overlapping_and_out_of_bounds_gpu_destinations() {
        let range = |start: usize, count| VirtualTiles {
            subresource: start as u32,
            width: 1,
            height: 1,
            packed: false,
            start,
            count,
        };
        assert!(GpuTileLayout::new(4, &[range(0, 2)]).is_none());
        assert!(GpuTileLayout::new(4, &[range(0, 3), range(2, 1), range(3, 1)]).is_none());
        assert!(GpuTileLayout::new(4, &[range(0, 4), range(4, 1)]).is_none());
        assert!(GpuTileLayout::new(4, &[range(0, 2), range(2, 2)]).is_some());
        let duplicate_subresource = VirtualTiles { subresource: 0, ..range(2, 2) };
        assert!(GpuTileLayout::new(4, &[range(0, 2), duplicate_subresource]).is_none());
    }
}
