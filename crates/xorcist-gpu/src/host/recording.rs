//! Allocator lifetime across existing selector segments. Radeon ETW counted
//! 2,703 live allocators in the `story000` run that failed at Close. The
//! Windows contract permits multiple sealed lists on the same allocator.
//! The guest's Execute and retirement boundaries still govern each segment.

use super::{Host, HostList, LISTS};
use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
};

const MAX_SEGMENTS: u32 = 32;

/// Each segment holds this lease, including its guest replay and queued
/// executions. A whole allocator can return only after every member retires.
pub(super) struct SelectorAllocator {
    native: ID3D12CommandAllocator,
    made: u64,
    reusable: AtomicBool,
}

#[derive(Default)]
struct RetiredSelectors {
    lists: Vec<ID3D12GraphicsCommandList>,
    allocators: Vec<(ID3D12CommandAllocator, u64)>,
}

static RETIRED: Mutex<RetiredSelectors> = Mutex::new(RetiredSelectors {
    lists: Vec::new(), allocators: Vec::new(),
});

fn pool_selectors(kind: D3D12_COMMAND_LIST_TYPE) -> bool {
    kind == D3D12_COMMAND_LIST_TYPE_DIRECT && crate::list::pools()
        && crate::list::reuse_selector_segments()
}

impl Drop for SelectorAllocator {
    fn drop(&mut self) {
        if *self.reusable.get_mut() {
            let mut idle = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if idle.allocators.len() < 64 {
                idle.allocators.push((self.native.clone(), self.made));
            }
        }
    }
}

pub(super) fn retired_selector_allocator(kind: D3D12_COMMAND_LIST_TYPE)
    -> Option<(ID3D12CommandAllocator, u64)>
{
    pool_selectors(kind).then(|| RETIRED.lock().unwrap_or_else(|e| e.into_inner()).allocators.pop()).flatten()
}

pub(super) fn retired_selector_list(kind: D3D12_COMMAND_LIST_TYPE) -> Option<ID3D12GraphicsCommandList> {
    pool_selectors(kind).then(|| RETIRED.lock().unwrap_or_else(|e| e.into_inner()).lists.pop()).flatten()
}

pub(crate) fn trim_retired_selectors() {
    let retired = std::mem::take(&mut *RETIRED.lock().unwrap_or_else(|e| e.into_inner()));
    drop(retired);
}

impl Host {
    #[track_caller]
    pub(super) fn new_recording_list(&self, kind: D3D12_COMMAND_LIST_TYPE, shared: Option<((ID3D12CommandAllocator, u64), u32)>)
        -> windows::core::Result<HostList>
    {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = super::private_bytes();
        let list = self.make_list(kind, shared);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(super::private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            use windows::core::Interface;
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
            if let Ok((list, reused)) = &list {
                tracing::debug!(target: "xorcist_gpu::recording", list = ?list.submit_list.as_raw(),
                    kind = kind.0, epoch = list.epoch(), allocator_segments = list.allocator_segments.load(Ordering::Relaxed),
                    site = %std::panic::Location::caller(), "native list {}", if *reused { "reused" } else { "created" });
            }
        }
        list.map(|(list, _)| list)
    }

    /// Record the successor of an already closed Direct selector prefix.
    /// Keep a bounded group so a long guest generation doesn't grow one
    /// allocator indefinitely. The whole group follows ordinary version and
    /// fence ownership, including repeated Execute of the same fragments.
    #[track_caller]
    pub(crate) fn new_selector_tail(&self, prefix: &HostList) -> windows::core::Result<HostList> {
        let count = prefix.allocator_segments.load(Ordering::Relaxed);
        if count == MAX_SEGMENTS {
            return crate::list::direct_helper(self);
        }
        let pair = prefix.allocator.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let group = pool_selectors(prefix.kind).then(|| prefix.selector_allocator.get_or_init(|| Arc::new(SelectorAllocator {
            native: pair.0.clone(), made: pair.1, reusable: AtomicBool::new(true),
        })).clone());
        let tail = self.new_recording_list(prefix.kind, Some((pair, count + 1)))?;
        if let Some(group) = group {
            let _ = tail.selector_allocator.set(group);
        }
        prefix.allocator_segments.fetch_max(2, Ordering::Relaxed);
        Ok(tail)
    }
}

impl HostList {
    pub(crate) fn has_shared_allocator(&self) -> bool {
        self.allocator_segments.load(Ordering::Relaxed) > 1
    }

    pub(crate) fn recycle_selector_segment(mut self) {
        self.recycle_read_backs();
        if self.pending_execution().is_some() {
            return;
        }
        let Some(group) = self.selector_allocator.take() else { return };
        // The caller retired the closed recording after its last execution
        // lease and replay owner were gone. Keep the allocator lease until
        // the wrapper and its recorded resources have been released.
        let list = self.list.clone();
        drop(self);
        {
            let mut idle = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if idle.lists.len() < 2048 {
                idle.lists.push(list);
            }
        }
        drop(group);
    }

    pub(super) fn abandon_selector_segment(&mut self) {
        if let Some(group) = self.selector_allocator.get_mut() {
            group.reusable.store(false, Ordering::Relaxed);
        }
    }

    #[cfg(feature = "diagnostics")]
    #[track_caller]
    pub(super) fn trace_native_close(&self, closed: &windows::core::Result<()>) {
        use windows::core::Interface;

        if tracing::enabled!(target: "xorcist_gpu::recording", tracing::Level::DEBUG) {
            let deferred = self.deferred();
            tracing::debug!(target: "xorcist_gpu::recording", list = ?self.submit_list.as_raw(),
                epoch = self.epoch(), kind = self.kind.0, guest_calls = self.title_calls(),
                instrumented_operations = self.recorded_operations.load(Ordering::Relaxed),
                deferred_steps = deferred.copies.len(), retained_objects = deferred.kept.len(),
                standalone_upload_bytes = deferred.upload_bytes, site = %std::panic::Location::caller(),
                error = ?closed.as_ref().err().map(|error| error.code()), "native list closed");
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a physical Direct D3D12 adapter"]
fn sealed_selector_segments_share_allocators_and_replay_after_completion() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

    const SEGMENTS: usize = MAX_SEGMENTS as usize + 2;
    const BYTES: u64 = (SEGMENTS * size_of::<u32>()) as u64;
    let host = super::host().context("D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software);
    let (upload, source) = host.upload_buffer_own(BYTES).context("upload")?;
    let readback = host.read_back_buffer(BYTES).context("readback")?;
    let mut segments: Vec<HostList> = Vec::new();
    for index in 0..SEGMENTS {
        let part = match segments.last() {
            Some(prefix) => host.new_selector_tail(prefix)?,
            None => host.new_list()?,
        };
        let slots = part.allocator_segments.load(Ordering::Relaxed);
        assert_eq!(slots as usize, index % MAX_SEGMENTS as usize + 1);
        let offset = (index * size_of::<u32>()) as u64;
        // SAFETY: this copy writes one distinct word into this test's readback buffer.
        unsafe { part.list.CopyBufferRegion(&readback, offset, &upload, offset, size_of::<u32>() as u64) };
        part.close();
        segments.push(part);
    }
    assert!(segments.iter().all(HostList::has_shared_allocator));
    for generation in 1..=2u32 {
        // SAFETY: no submission of these lists overlaps the upload write or the CPU readback.
        unsafe {
            for index in 0..SEGMENTS {
                source.cast::<u32>().add(index).write((generation << 16) | index as u32);
            }
            for segment in &segments {
                host.execute_sync_internal(segment);
            }
            let mut mapped = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES as usize }), Some(&mut mapped))?;
            let actual = std::slice::from_raw_parts(mapped.cast::<u32>(), SEGMENTS);
            for (index, &word) in actual.iter().enumerate() {
                assert_eq!(word, (generation << 16) | index as u32);
            }
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
    }
    eprintln!("{adapter}: replayed all {SEGMENTS} segments across two allocators");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires a Direct D3D12 adapter and an exclusive test process"]
fn selector_pool_retains_replayable_siblings_and_reuses_the_retired_group() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use windows::core::Interface;

    let host = super::host().context("D3D12 host")?;
    let (adapter, _) = host.adapter_name().context("adapter")?;
    ensure!(pool_selectors(D3D12_COMMAND_LIST_TYPE_DIRECT), "requires the selector segment pool");
    trim_retired_selectors();
    let (upload, source) = host.upload_buffer_own(8).context("upload")?;
    let readback = host.read_back_buffer(8).context("readback")?;
    let record = |list: &HostList, offset: u64| {
        // SAFETY: this open list and both fixture buffers cover the word.
        unsafe { list.list.CopyBufferRegion(&readback, offset, &upload, offset, 4) };
        list.close();
    };
    let first = host.new_list()?;
    let first_object = first.list.as_raw();
    let allocator = first.allocator.lock().unwrap_or_else(|e| e.into_inner()).0.as_raw();
    record(&first, 0);
    let sibling = host.new_selector_tail(&first)?;
    record(&sibling, 4);
    // SAFETY: the upload buffer holds two words and has not been submitted.
    unsafe { source.cast::<u32>().write(0) };
    host.execute_sync_internal(&first);
    first.recycle_selector_segment();
    assert!(retired_selector_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).is_none());

    let replacement = host.new_selector_tail(&sibling)?;
    assert_eq!(replacement.list.as_raw(), first_object);
    record(&replacement, 0);
    for pass in 1..=2u32 {
        // SAFETY: all earlier executions completed before the CPU writes.
        unsafe {
            source.cast::<u32>().write(pass);
            source.cast::<u32>().add(1).write(17 + pass);
        }
        host.execute_sync_internal(&replacement);
        host.execute_sync_internal(&sibling);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the two synchronous copies completed and wrote both words.
        unsafe {
            readback.Map(0, None, Some(&mut mapped))?;
            assert_eq!(std::slice::from_raw_parts(mapped.cast::<u32>(), 2), &[pass, 17 + pass]);
            readback.Unmap(0, None);
        }
    }
    replacement.recycle_selector_segment();
    assert!(retired_selector_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).is_none());
    sibling.recycle_selector_segment();
    let next = host.new_list()?;
    assert_eq!(next.allocator.lock().unwrap_or_else(|e| e.into_inner()).0.as_raw(), allocator);
    record(&next, 0);
    host.execute_sync_internal(&next);

    let prefix = host.new_list()?;
    record(&prefix, 0);
    let unsubmitted = host.new_selector_tail(&prefix)?;
    drop(unsubmitted);
    host.execute_sync_internal(&prefix);
    prefix.recycle_selector_segment();
    assert!(retired_selector_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).is_none());
    eprintln!("{adapter}: reused a command list, preserved sibling replay, and reclaimed only the retired allocator group");
    Ok(())
}
