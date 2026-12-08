//! GPU-observed source bytes for one-shot split-backing refresh lists.
//! Diagnostic copies read the destination of the real transfer.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{Cmd, ListState, Ours, Recorder, gpu, lock, note, read, recorder, snap, wire};

const SLAB_BYTES: u64 = 256 << 10;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Refresh,
    Mirror,
}

pub(in crate::replay) struct Slab {
    pub id: u32,
    pub direction: Direction,
    resource: ID3D12Resource,
    mapped: usize,
    capacity: u64,
    used: AtomicU64,
    completion: std::sync::Mutex<Option<(ID3D12Fence, u64)>>,
}

impl Slab {
    fn new(r: &Recorder, device: &ID3D12Device, capacity: u64, direction: Direction) -> windows::core::Result<Arc<Self>> {
        let _ours = Ours::new();
        let (resource, mapped) = gpu::buffer(device, D3D12_HEAP_TYPE_READBACK, capacity, D3D12_RESOURCE_FLAG_NONE)?;
        Ok(Arc::new(Self {
            id: r.id(), direction, resource, mapped: mapped as usize, capacity, used: AtomicU64::new(0),
            completion: std::sync::Mutex::new(None),
        }))
    }

    pub fn assigned(&self) -> bool {
        lock(&self.completion).is_some()
    }

    pub fn complete_after(&self, fence: &ID3D12Fence, value: u64) {
        *lock(&self.completion) = Some((fence.clone(), value));
    }

    pub fn pending(&self) -> bool {
        lock(&self.completion).as_ref().is_some_and(|(fence, value)| {
            // SAFETY: this slab retains the fence signaled after the copy.
            unsafe { fence.GetCompletedValue() < *value }
        })
    }

    pub fn bytes(&self) -> anyhow::Result<&[u8]> {
        let completion = lock(&self.completion);
        let (fence, value) = completion.as_ref().ok_or_else(|| anyhow::anyhow!("refresh slab has no execution fence"))?;
        // SAFETY: the retained fence covers every write to this one-shot slab.
        let completed = unsafe { fence.GetCompletedValue() };
        anyhow::ensure!(completed != u64::MAX && completed >= *value, "refresh snapshot did not complete successfully");
        let len = usize::try_from(self.used.load(Ordering::Acquire))?;
        // SAFETY: the mapped resource is live and no producer can write it again.
        Ok(unsafe { std::slice::from_raw_parts(self.mapped as *const u8, len) })
    }

    pub fn resource(&self) -> wire::Resource {
        let len = self.used.load(Ordering::Acquire);
        let (kind, state, name) = match self.direction {
            Direction::Refresh => (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, "GPU-observed XMem refresh"),
            Direction::Mirror => (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, "GPU-observed XMem mirror"),
        };
        wire::Resource {
            id: self.id,
            place: wire::Place::Committed {
                props: gpu::from_props(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }),
                flags: 0,
            },
            desc: gpu::from_desc(&gpu::buffer_desc(len, D3D12_RESOURCE_FLAG_NONE)),
            made_in: state.0,
            clear: None,
            state: vec![state.0 as u32],
            idle: false,
            late: false,
            name: name.into(),
        }
    }
}

#[derive(Default)]
pub(crate) struct RefreshPages {
    // The flight retains the resources as well as the Recorder. Stopping a
    // capture while a submission is pending cannot release its GPU targets.
    slabs: Vec<Arc<Slab>>,
}

pub(crate) struct Page {
    slab: Arc<Slab>,
    first: u64,
    next: u64,
}

impl RefreshPages {
    pub(crate) fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    pub(crate) fn reserve_transfer(
        &mut self, device: &ID3D12Device, import: &ID3D12Resource, len: u64, direction: Direction,
    ) -> Option<Page> {
        match self.reserve(device, import, len, direction) {
            Ok(page) => page,
            Err(error) => {
                if let Some(r) = recorder() {
                    r.problem(&format!("XMem transfer observation allocation failed: {error}"));
                }
                None
            }
        }
    }

    pub(crate) fn reserve(
        &mut self, device: &ID3D12Device, import: &ID3D12Resource, len: u64, direction: Direction,
    ) -> windows::core::Result<Option<Page>> {
        let Some(r) = recorder().filter(|_| !super::ours()) else { return Ok(None) };
        let Some(source_id) = snap::refresh_source(r, import) else { return Ok(None) };
        let slab = if let Some(slab) = self.slabs.last().filter(|slab|
            slab.direction == direction && slab.used.load(Ordering::Relaxed) + len <= slab.capacity)
        {
            slab.clone()
        } else {
            let slab = Slab::new(r, device, SLAB_BYTES.max(len), direction)?;
            self.slabs.push(slab.clone());
            slab
        };
        if !snap::register_refresh(r, source_id, &slab) { return Ok(None); }
        // A refresh list has one recording owner and is submitted only after Close.
        let first = slab.used.fetch_add(len, Ordering::Release);
        Ok(Some(Page { slab, first, next: first }))
    }
}

pub(in crate::replay) struct ShadowCopySite {
    pub offset: usize,
    pub command: Cmd,
    scratch: ID3D12Resource,
    queue: AtomicU32,
}

impl ShadowCopySite {
    pub fn identity(&self) -> usize {
        self.scratch.as_raw() as usize
    }

    /// The Recorder serializes issue. Reusing the scratch is safe on the
    /// same native queue because each Execute is followed by its own copy.
    pub fn claim_queue(&self, id: u32) -> bool {
        let current = self.queue.load(Ordering::Relaxed);
        if current == wire::NONE { self.queue.store(id, Ordering::Relaxed); }
        current == wire::NONE || current == id
    }

    pub fn readback(&self, r: &Recorder, device: &ID3D12Device, len: u64) -> windows::core::Result<ShadowReadback> {
        let slab = Slab::new(r, device, len, Direction::Refresh)?;
        slab.used.store(len, Ordering::Release);
        Ok(ShadowReadback { scratch: self.scratch.clone(), slab, len })
    }
}

pub(in crate::replay) struct ShadowReadback {
    scratch: ID3D12Resource,
    pub slab: Arc<Slab>,
    len: u64,
}

/// The private queue tail and its resources stay together until the
/// refresh marker retires, including if Recorder stops before completion.
pub(in crate::replay) struct ShadowFlight {
    _allocator: ID3D12CommandAllocator,
    list: ID3D12CommandList,
    copies: Vec<ShadowReadback>,
}

impl ShadowFlight {
    pub fn record(device: &ID3D12Device, copies: Vec<ShadowReadback>) -> windows::core::Result<Option<Self>> {
        if copies.is_empty() { return Ok(None); }
        let _ours = Ours::new();
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: this new list owns an idle allocator. Each observed scratch
        // returns to COMMON at its original copy site and after this tail.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
            let common = D3D12_RESOURCE_STATE_COMMON;
            let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            for copy in &copies {
                list.ResourceBarrier(&[crate::host::transition(&copy.scratch, common, source)]);
                list.CopyBufferRegion(&copy.slab.resource, 0, &copy.scratch, 0, copy.len);
                list.ResourceBarrier(&[crate::host::transition(&copy.scratch, source, common)]);
            }
            list.Close()?;
            Ok(Some(Self { _allocator: allocator, list: list.cast()?, copies }))
        }
    }

    pub fn issue(&self, queue: &ID3D12CommandQueue) {
        let _ours = Ours::new();
        // SAFETY: the recorder claimed this Direct queue for each scratch.
        // The real list that filled each scratch was just issued to it.
        unsafe { queue.ExecuteCommandLists(&[Some(self.list.clone())]) };
    }

    pub fn pending(&self) -> bool {
        self.copies.iter().any(|copy| !copy.slab.assigned() || copy.slab.pending())
    }
}

pub(crate) struct ShadowCopy {
    recording: Arc<ListState>,
    site: ShadowCopySite,
    destination: u64,
    len: u64,
}

/// Prepare the exact next CopyBufferRegion's observation while the list is
/// still recording. Arming a list is independent of beginning its capture.
pub(crate) fn reserve_shadow_copy(
    list: &crate::host::HostList,
    source: (&ID3D12Resource, u64),
    destination: (&ID3D12Resource, u64),
    len: u64,
) -> Option<ShadowCopy> {
    let r = recorder().filter(|r| !super::ours() && r.armed.load(Ordering::Relaxed))?;
    let recording = r.list(list.list.as_raw())?;
    // This reusable observation slot follows the primary Direct queue's FIFO.
    if recording.kind != D3D12_COMMAND_LIST_TYPE_DIRECT.0 {
        return None;
    }
    let source_id = r.resource(source.0.as_raw());
    // These CPU-visible Shadow allocations require the bytes observed at
    // this command. A committed DEFAULT source has its own replay backing.
    let observed = read(&r.resources).get(&source_id).is_some_and(|res| match &res.place {
        wire::Place::Placed { .. } => true,
        wire::Place::Committed { props, .. } => props.kind == D3D12_HEAP_TYPE_CUSTOM.0
            && props.cpu == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK.0 && props.pool == D3D12_MEMORY_POOL_L0.0,
        _ => false,
    });
    if !observed { return None; }
    let offset = {
        let inner = lock(&recording.inner);
        inner.whole.then_some(inner.bytes.len())?
    };
    let allocate = || -> windows::core::Result<ID3D12Resource> {
        let _ours = Ours::new();
        let mut device = None::<ID3D12Device>;
        // SAFETY: this live list owns a device of the requested interface.
        unsafe { list.list.GetDevice(&mut device)? };
        let device = device.ok_or_else(windows::core::Error::empty)?;
        Ok(gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_FLAG_NONE)?.0)
    };
    let scratch = match allocate() {
        Ok(scratch) => scratch,
        Err(error) => {
            r.problem(&format!("Shadow copy observation allocation failed: {error}"));
            return None;
        }
    };
    list.keep(&scratch);
    Some(ShadowCopy {
        recording,
        site: ShadowCopySite {
            offset,
            command: Cmd::CopyBuffer {
                src: source_id, src_at: source.1,
                dst: r.resource(destination.0.as_raw()), dst_at: destination.1, len,
            },
            scratch,
            queue: AtomicU32::new(wire::NONE),
        },
        destination: destination.1,
        len,
    })
}

impl ShadowCopy {
    /// The actual copy already ran in this recording and restored COMMON.
    pub(crate) fn observe(self, list: &ID3D12GraphicsCommandList7, native: &ID3D12Resource) {
        let _ours = Ours::new();
        // SAFETY: the live list retains the destination and diagnostic scratch.
        // This is the immediately preceding copy's exact produced range.
        unsafe {
            let source = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            let common = D3D12_RESOURCE_STATE_COMMON;
            let dest = D3D12_RESOURCE_STATE_COPY_DEST;
            crate::list::native_copy_barrier(list, native, source, false);
            list.ResourceBarrier(&[crate::host::transition(&self.site.scratch, common, dest)]);
            list.CopyBufferRegion(&self.site.scratch, 0, native, self.destination, self.len);
            list.ResourceBarrier(&[crate::host::transition(&self.site.scratch, dest, common)]);
            crate::list::native_copy_barrier(list, native, source, true);
        }
        lock(&self.recording.inner).shadow_copies.push(self.site);
    }
}

impl Page {
    pub(crate) fn copy(
        &mut self, list: &ID3D12GraphicsCommandList, native: &ID3D12Resource, offset: u64, len: u64,
    ) {
        // SAFETY: the list is live and Recorder-observed.
        unsafe {
            note(list.as_raw(), |r: &Recorder| {
                let id = r.resource(native.as_raw());
                match self.slab.direction {
                    Direction::Refresh => Cmd::CopyBuffer {
                        dst: id, dst_at: offset, src: self.slab.id, src_at: self.next, len,
                    },
                    Direction::Mirror => Cmd::CopyBuffer {
                        dst: self.slab.id, dst_at: self.next, src: id, src_at: offset, len,
                    },
                }
            });
        }
        self.next += len;
    }

    pub(crate) fn observe(
        self, list: &ID3D12GraphicsCommandList7, resource: &ID3D12Resource, spans: impl Iterator<Item = (u64, u64)>,
    ) {
        let _ours = Ours::new();
        let mut at = self.first;
        // SAFETY: the true writes already ran in this Direct list. Copy only
        // those ranges after the destination returns to COMMON.
        unsafe {
            crate::list::native_copy_barrier(list, resource, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            for (offset, len) in spans {
                list.CopyBufferRegion(&self.slab.resource, at, resource, offset, len);
                at += len;
            }
            crate::list::native_copy_barrier(list, resource, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
        }
        debug_assert_eq!(at, self.next);
    }

    pub(crate) fn observe_mirror(
        mut self, list: &ID3D12GraphicsCommandList7, native: &ID3D12Resource, offset: u64, len: u64,
    ) {
        self.copy(list, native, offset, len);
        let _ours = Ours::new();
        // SAFETY: the live writeback copy and this diagnostic copy read the
        // same native COPY_SOURCE, in the same list and before its scope ends.
        unsafe { list.CopyBufferRegion(&self.slab.resource, self.first, native, offset, len) };
    }

    /// Replace the imported RAM endpoint with one private replay buffer.
    /// The actual Copy or Compute transfer ran first and restored the reservation to COMMON.
    pub(crate) fn observe_transfer(
        mut self, list: &ID3D12GraphicsCommandList, native: &ID3D12Resource, offset: u64, len: u64,
    ) {
        use wire::Barrier;

        let state = match self.slab.direction {
            Direction::Refresh => D3D12_RESOURCE_STATE_COPY_DEST,
            Direction::Mirror => D3D12_RESOURCE_STATE_COPY_SOURCE,
        };
        let transition = |res, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| Barrier::Transition {
            flags: 0, res, sub: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before: before.0, after: after.0,
        };
        let common = D3D12_RESOURCE_STATE_COMMON;
        // SAFETY: the live command list and reservation are retained by the flight.
        unsafe {
            note(list.as_raw(), |r| {
                let id = r.resource(native.as_raw());
                Cmd::Barriers { all: vec![Barrier::Alias { flags: 0, before: wire::NONE, after: id }] }
            });
            note(list.as_raw(), |r| Cmd::Barriers {
                all: vec![transition(r.resource(native.as_raw()), common, state)],
            });
        }
        self.copy(list, native, offset, len);
        // SAFETY: the trace restores exactly the state used by the live transfer.
        unsafe {
            note(list.as_raw(), |r| Cmd::Barriers {
                all: vec![transition(r.resource(native.as_raw()), state, common)],
            });
        }

        // Snapshot the reservation after the real Copy. Refresh reads the
        // bytes actually transferred, even if the CPU import changes later.
        let _ours = Ours::new();
        let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // SAFETY: the real transfer left the reservation in COMMON. The slab is
        // already in COPY_DEST and stays live until the native queue fence.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(native, common, source)]);
            list.CopyBufferRegion(&self.slab.resource, self.first, native, offset, len);
            list.ResourceBarrier(&[crate::host::transition(native, source, common)]);
        }
    }
}

type QueueFence = (ID3D12Fence, u64);

/// One marker per captured submission with an observed refresh. It is
/// private to diagnostics and is never part of the serialized queue graph.
pub(in crate::replay) fn mark_submission(
    queue: &ID3D12CommandQueue, queues: &mut BTreeMap<u32, QueueFence>, id: u32,
    device: &ID3D12Device, slabs: &[Arc<Slab>],
) -> windows::core::Result<()> {
    let _ours = Ours::new();
    // SAFETY: queue, fence and all slabs belong to this live device.
    unsafe {
        let (fence, value) = match queues.entry(id) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) =>
                entry.insert((device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, 0)),
        };
        *value = value.checked_add(1).ok_or_else(windows::core::Error::empty)?;
        queue.Signal(&*fence, *value)?;
        for slab in slabs {
            slab.complete_after(fence, *value);
        }
    }
    Ok(())
}
