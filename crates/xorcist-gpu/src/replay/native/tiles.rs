//! Validate and reconstruct linear buffer mappings. Initial bytes are
//! captured per physical tile, so multiple VAs share a single upload.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::*;

use super::{Buffer, Cmd, Frame, Op, Trace, gpu};
use crate::replay::wire::{Barrier, Heap, NONE};

const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;
type Physical = (u32, u32);
pub(super) type Uses = Vec<(Access, bool)>;
pub(super) type CommandAccesses = BTreeMap<usize, Vec<(u32, Range<u64>, TileAccess)>>;

#[derive(Clone, Copy)]
pub(super) enum TileAccess {
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Access {
    Resource(u32),
    Subresource(u32, u32),
    Tile(Physical),
}

pub(super) enum Mapping {
    Update { dst: u32, at: u32, count: u32, heap: u32, offset: u32, range_flag: D3D12_TILE_RANGE_FLAGS },
    Copy { dst: u32, at: u32, src: u32, from: u32, count: u32 },
}

pub(super) struct TilePlan<'a> {
    pub reservations: BTreeMap<u32, u32>,
    pub mappings: BTreeMap<usize, Mapping>,
    heaps: BTreeMap<u32, &'a Heap>,
    pub initial: Vec<Mapping>,
    initial_pages: BTreeMap<(u32, u32), Physical>,
    seeds: BTreeMap<Physical, &'a super::Content>,
}

impl<'a> TilePlan<'a> {
    pub fn new(frame: &'a Frame, trace: &Trace, buffers: &BTreeMap<u32, Buffer<'a>>) -> Result<Self> {
        let mut plan = Self {
            reservations: BTreeMap::new(), mappings: BTreeMap::new(), heaps: BTreeMap::new(),
            initial: Vec::new(), initial_pages: BTreeMap::new(), seeds: BTreeMap::new(),
        };
        for r in frame.resources.iter().filter(|r| buffers.get(&r.id).is_some_and(|buffer| buffer.reserved)) {
            ensure!(r.desc.width.is_multiple_of(TILE) && r.clear.is_none()
                && r.made_in == D3D12_RESOURCE_STATE_COMMON.0
                && matches!(D3D12_RESOURCE_FLAGS(r.desc.flags), D3D12_RESOURCE_FLAG_NONE | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                "unsupported reserved buffer {}", r.id);
            plan.reservations.insert(r.id, u32::try_from(r.desc.width / TILE)?);
        }
        let tile_heaps: BTreeSet<_> = trace.initial_tiles.iter().map(|tile| tile[2])
            .chain(trace.events.iter().filter_map(|event| match event.op {
                Op::UpdateTiles { heap, .. } if heap != NONE => Some(heap),
                _ => None,
            })).collect();
        for heap in frame.heaps.iter().filter(|heap| tile_heaps.contains(&heap.id)) {
            // The runtime's physical tiles can be in either device-local
            // memory or a write-back L0 pool. Replay preserves that heap;
            // the imported CPU section remains a separate copy source.
            let props = (D3D12_HEAP_TYPE(heap.props.kind), D3D12_CPU_PAGE_PROPERTY(heap.props.cpu),
                D3D12_MEMORY_POOL(heap.props.pool));
            ensure!(heap.size > 0 && heap.size.is_multiple_of(TILE)
                && matches!(props,
                    (D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN)
                    | (D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0))
                && heap.flags == D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS.0,
                "unsupported native tile heap {}", heap.id);
            ensure!(plan.heaps.insert(heap.id, heap).is_none(), "duplicate native tile heap {}", heap.id);
        }
        let coord = |value: [u32; 4]| -> Result<u32> {
            ensure!(value[1..] == [0; 3], "non-linear tile coordinate");
            Ok(value[0])
        };
        let size = |value: [u32; 5]| -> Result<u32> {
            ensure!(value[1] == 0, "box-shaped tile mapping is unsupported for buffers");
            Ok(value[0])
        };
        let fits = |res, at: u32, count| -> Result<()> {
            let len = plan.reservations.get(&res).context("tile mapping requires a reserved buffer")?;
            ensure!(count > 0 && at.checked_add(count).is_some_and(|end| end <= *len),
                "tile mapping exceeds reservation {res}");
            Ok(())
        };
        let late: std::collections::BTreeSet<_> = frame.resources.iter().filter(|r| r.late).map(|r| r.id).collect();
        for &[res, tile, heap, index] in &trace.initial_tiles {
            fits(res, tile, 1)?;
            let backing = plan.heaps.get(&heap).context("initial tile backing is missing")?;
            ensure!(!late.contains(&res) && u64::from(index) < backing.size / TILE,
                "initial tile binding is outside its lifetime or heap");
            ensure!(plan.initial_pages.insert((res, tile), (heap, index)).is_none(), "duplicate initial tile binding");
            plan.initial.push(Mapping::Update {
                dst: res, at: tile, count: 1, heap, offset: index, range_flag: D3D12_TILE_RANGE_FLAG_NONE,
            });
        }
        for (&res, buffer) in buffers.iter().filter(|(_, b)| b.reserved) {
            for &chunk in &buffer.contents {
                ensure!(chunk.len == TILE && chunk.first.is_multiple_of(TILE), "invalid initial tile snapshot extent");
                let tile = u32::try_from(chunk.first / TILE)?;
                let physical = *plan.initial_pages.get(&(res, tile)).context("initial tile snapshot has no binding")?;
                ensure!(plan.seeds.insert(physical, chunk).is_none(), "duplicate snapshot of a physical tile");
            }
        }
        ensure!(plan.initial_pages.values().all(|page| plan.seeds.contains_key(page)),
            "initial tile binding lacks physical bytes");
        for (i, event) in trace.events.iter().enumerate() {
            let mapping = match &event.op {
                Op::UpdateTiles { resource, heap, regions: 1, starts, sizes, ranges: 1, range_flags, offsets, counts, flags: 0 } => {
                    let at = starts.as_ref().map_or(Ok(0), |v| coord(v[0]))?;
                    let count = if let Some(sizes) = sizes {
                        size(sizes[0])?
                    } else if starts.is_some() {
                        1
                    } else {
                        *plan.reservations.get(resource).context("unknown reservation")?
                    };
                    fits(*resource, at, count)?;
                    ensure!(counts.as_ref().is_none_or(|v| v[0] == count), "tile region and range counts differ");
                    let range_flag = D3D12_TILE_RANGE_FLAGS(range_flags.as_ref().map_or(0, |v| v[0]));
                    let offset = offsets.as_ref().map_or(0, |v| v[0]);
                    match range_flag {
                        D3D12_TILE_RANGE_FLAG_NULL | D3D12_TILE_RANGE_FLAG_SKIP => {
                            ensure!(*heap == NONE || plan.heaps.contains_key(heap), "unknown tile heap");
                        }
                        D3D12_TILE_RANGE_FLAG_NONE | D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE => {
                            ensure!(offsets.is_some(), "missing physical tile offset");
                            let backing = plan.heaps.get(heap).context("missing physical tile heap")?;
                            let used = if range_flag == D3D12_TILE_RANGE_FLAG_NONE { count } else { 1 };
                            ensure!(offset.checked_add(used).is_some_and(|end| u64::from(end) <= backing.size / TILE),
                                "tile mapping exceeds physical backing");
                        }
                        _ => bail!("unsupported tile range flag"),
                    }
                    Mapping::Update { dst: *resource, at, count, heap: *heap, offset, range_flag }
                }
                Op::CopyTiles { dst, dst_start, src, src_start, size: region, flags: 0 } => {
                    let (at, from, count) = (coord(*dst_start)?, coord(*src_start)?, size(*region)?);
                    fits(*dst, at, count)?;
                    fits(*src, from, count)?;
                    ensure!(dst != src || at + count <= from || from + count <= at,
                        "overlapping CopyTileMappings within one reservation");
                    Mapping::Copy { dst: *dst, at, src: *src, from, count }
                }
                op if op.maps_tiles() => bail!("unsupported tile mapping shape or flags"),
                _ => continue,
            };
            plan.mappings.insert(i, mapping);
        }
        Ok(plan)
    }

    pub fn initial_state(&self) -> State {
        State {
            mapped: self.initial_pages.clone(),
            initialized: self.seeds.keys().map(|&page| (page, std::iter::once(0..TILE).collect())).collect(),
        }
    }

    pub fn stage_initial_bytes(
        &self, device: &ID3D12Device, buffers: &BTreeMap<u32, ID3D12Resource>,
        saved: &mut std::fs::File, uploads: &mut Vec<(ID3D12Resource, ID3D12Resource, u64, u64, u64)>,
    ) -> Result<()> {
        if self.seeds.is_empty() { return Ok(()); }
        let size = (self.seeds.len() as u64).checked_mul(TILE).context("initial tile staging size overflow")?;
        let (staging, mapped) = gpu::buffer(device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE)?;
        // SAFETY: this is a live UPLOAD resource mapped for its entire range.
        let output = unsafe { std::slice::from_raw_parts_mut(mapped, usize::try_from(size)?) };
        for (i, (&content, bytes)) in self.seeds.values().zip(output.chunks_exact_mut(TILE as usize)).enumerate() {
            super::load_contents(saved, content.file, bytes)?;
            uploads.push((buffers[&content.res].clone(), staging.clone(), content.first, i as u64 * TILE, TILE));
        }
        Ok(())
    }

    pub fn create_heaps(&self, device: &ID3D12Device) -> Result<BTreeMap<u32, ID3D12Heap>> {
        self.heaps.iter().map(|(&id, heap)| {
            let mut out = None;
            // SAFETY: preflight checked the kind, flags and tile-aligned size.
            unsafe {
                device.CreateHeap(&D3D12_HEAP_DESC {
                    SizeInBytes: heap.size, Properties: gpu::to_props(&heap.props),
                    Alignment: heap.alignment, Flags: D3D12_HEAP_FLAGS(heap.flags),
                }, &mut out)?;
            }
            Ok((id, out.context("tile heap creation returned no heap")?))
        }).collect()
    }
}

pub(super) fn reserve(device: &ID3D12Device, len: u64, flags: D3D12_RESOURCE_FLAGS) -> Result<ID3D12Resource> {
    let mut res = None;
    let mut tile_count = 0;
    // SAFETY: this is a fresh linear reservation with the validated extent.
    unsafe {
        device.CreateReservedResource(&gpu::buffer_desc(len, flags),
            D3D12_RESOURCE_STATE_COMMON, None, &mut res)?;
        let res = res.context("reserved buffer creation returned no buffer")?;
        device.GetResourceTiling(&res, Some(&mut tile_count), None, None, None, 0, std::ptr::null_mut());
        ensure!(u64::from(tile_count) == len / TILE, "adapter tile count differs from recorded linear layout");
        Ok(res)
    }
}

impl Mapping {
    pub fn issue(&self, queue: &ID3D12CommandQueue, buffers: &BTreeMap<u32, ID3D12Resource>, heaps: &BTreeMap<u32, ID3D12Heap>) {
        let coord = |x| D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() };
        let size = |n| D3D12_TILE_REGION_SIZE { NumTiles: n, ..Default::default() };
        let flags = D3D12_TILE_MAPPING_FLAG_NONE;
        // SAFETY: the complete graph passed preflight and the caller retains
        // both sides of each mapping through retirement of all queues.
        unsafe {
            match *self {
                Self::Update { dst, at, count, heap, offset, range_flag } => queue.UpdateTileMappings(
                    &buffers[&dst], 1, Some(&coord(at)), Some(&size(count)), heaps.get(&heap),
                    1, Some(&range_flag), Some(&offset), Some(&count), flags),
                Self::Copy { .. } => unreachable!("replay expands copies against the validated physical tile state"),
            }
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    mapped: BTreeMap<(u32, u32), Physical>,
    initialized: BTreeMap<Physical, Vec<Range<u64>>>,
}

impl State {
    pub fn remap(&mut self, mapping: &Mapping, uses: &mut Uses) -> Option<Vec<Mapping>> {
        match *mapping {
            Mapping::Update { dst, at, count, heap, offset, range_flag } => {
                uses.push((Access::Resource(dst), true));
                for n in 0..count {
                    match range_flag {
                        D3D12_TILE_RANGE_FLAG_NONE => { self.mapped.insert((dst, at + n), (heap, offset + n)); }
                        D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE => { self.mapped.insert((dst, at + n), (heap, offset)); }
                        D3D12_TILE_RANGE_FLAG_NULL => { self.mapped.remove(&(dst, at + n)); }
                        _ => {}
                    }
                }
                None
            }
            Mapping::Copy { dst, at, src, from, count } => {
                uses.push((Access::Resource(src), false));
                uses.push((Access::Resource(dst), true));
                for n in 0..count {
                    if let Some(&physical) = self.mapped.get(&(src, from + n)) {
                        self.mapped.insert((dst, at + n), physical);
                    } else {
                        self.mapped.remove(&(dst, at + n));
                    }
                }
                // Preserve the recorded logical read of the source mapping
                // and issue explicit heap updates for the destination.
                let mut updates = Vec::new();
                for tile in at..at + count {
                    let (heap, offset, flag) = self.mapped.get(&(dst, tile)).map_or(
                        (NONE, 0, D3D12_TILE_RANGE_FLAG_NULL),
                        |&(heap, offset)| (heap, offset, D3D12_TILE_RANGE_FLAG_NONE),
                    );
                    if let Some(Mapping::Update { count, heap: last_heap, offset: last_offset, range_flag, .. }) = updates.last_mut()
                        && *last_heap == heap && *range_flag == flag
                        && (flag == D3D12_TILE_RANGE_FLAG_NULL || last_offset.checked_add(*count) == Some(offset))
                    {
                        *count += 1;
                    } else {
                        updates.push(Mapping::Update { dst, at: tile, count: 1, heap, offset, range_flag: flag });
                    }
                }
                Some(updates)
            }
        }
    }

    pub fn batch(&mut self, plan: &TilePlan<'_>, lists: &[Vec<Cmd>], command_accesses: &CommandAccesses, uses: &mut Uses) -> Result<()> {
        let mut aliases = BTreeMap::new();
        for (index, command) in lists.iter().flatten().enumerate() {
            if let Some(accesses) = command_accesses.get(&index) {
                for (id, range, access) in accesses {
                    self.access_range(&mut aliases, uses, *id, range.clone(), *access)
                        .with_context(|| format!("command {index}: reserved resource {id}, bytes {range:?}"))?;
                }
            }
            if let Cmd::MappedPageOrder { res, offset, bytes } = *command {
                let first = u32::try_from(offset / TILE)?;
                let end = u32::try_from((offset + bytes).div_ceil(TILE))?;
                uses.push((Access::Resource(res), false));
                // The ledger reserves an exclusive ordering point for each
                // bound page. This does not initialize or modify any bytes.
                for (_, &tile) in self.mapped.range((res, first)..(res, end)) {
                    uses.push((Access::Tile(tile), true));
                }
            }
            if let Cmd::Barriers { all } = command {
                for barrier in all {
                    if let Barrier::Alias { after, .. } = *barrier {
                        for (&binding, &tile) in self.mapped.range((after, 0)..=(after, u32::MAX)) {
                            ensure!(aliases.insert(tile, binding).is_none_or(|prior| prior == binding),
                                "multiple physical aliases in one Execute are unsupported");
                            uses.push((Access::Tile(tile), true));
                        }
                    }
                }
            }
            if let Cmd::CopyBuffer { dst, dst_at, src, src_at, len } = *command {
                for (id, at, write) in [(src, src_at, false), (dst, dst_at, true)] {
                    if plan.reservations.contains_key(&id) {
                        self.access_range(&mut aliases, uses, id, at..at + len,
                            if write { TileAccess::Write } else { TileAccess::Read })?;
                    }
                }
            }
        }
        Ok(())
    }

    fn access_range(
        &mut self, aliases: &mut BTreeMap<Physical, (u32, u32)>, uses: &mut Uses,
        id: u32, mut range: Range<u64>, access: TileAccess,
    ) -> Result<()> {
        while range.start < range.end {
            let tile = u32::try_from(range.start / TILE)?;
            let binding = (id, tile);
            let physical = *self.mapped.get(&binding).context("accesses an unmapped tile")?;
            ensure!(aliases.insert(physical, binding).is_none_or(|prior| prior == binding),
                "physical tile aliases within a single Execute require an aliasing barrier");
            let start = range.start % TILE;
            let bytes = (TILE - start).min(range.end - range.start);
            let span = start..start + bytes;
            let initialized = self.initialized.entry(physical).or_default();
            if matches!(access, TileAccess::Write) {
                mark(initialized, span);
            } else {
                ensure!(initialized.iter().any(|r| r.start <= span.start && span.end <= r.end),
                    "resource {id}, virtual tile {tile}, physical tile {physical:?}: reads uninitialized physical tile bytes {span:?}");
            }
            uses.push((Access::Tile(physical), !matches!(access, TileAccess::Read)));
            range.start += bytes;
        }
        Ok(())
    }
}

fn mark(ranges: &mut Vec<Range<u64>>, mut written: Range<u64>) {
    let first = ranges.partition_point(|r| r.end < written.start);
    let last = ranges.partition_point(|r| r.start <= written.end);
    if first < last {
        written.start = written.start.min(ranges[first].start);
        written.end = written.end.max(ranges[last - 1].end);
    }
    ranges.splice(first..last, std::iter::once(written));
}

#[test]
fn shader_store_initializes_only_its_guaranteed_physical_bytes() -> Result<()> {
    let physical = (5, 0);
    let mut state = State { mapped: BTreeMap::from([((6, 0), physical), ((7, 0), physical)]), ..Default::default() };
    let mut uses = Uses::new();
    let written = 0..65_024;
    assert!(state.access_range(&mut BTreeMap::new(), &mut uses, 6, 0..TILE, TileAccess::ReadWrite).is_err());
    assert!(state.access_range(&mut BTreeMap::new(), &mut uses, 7, written.clone(), TileAccess::Read).is_err());
    state.access_range(&mut BTreeMap::new(), &mut uses, 6, written.clone(), TileAccess::Write)?;
    state.access_range(&mut BTreeMap::new(), &mut uses, 7, written, TileAccess::Read)?;
    assert_eq!(uses, [(Access::Tile(physical), true), (Access::Tile(physical), false)]);
    assert!(state.access_range(&mut BTreeMap::new(), &mut uses, 7, 65_024..TILE, TileAccess::Read).is_err());
    Ok(())
}
