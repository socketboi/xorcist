//! Allocator lifetime across existing selector segments. Radeon ETW counted
//! 2,703 live allocators in the `story000` run that failed at Close. The
//! Windows contract permits multiple sealed lists on the same allocator.
//! The guest's Execute and retirement boundaries still govern each segment.

use super::{Host, HostList};
use std::sync::atomic::Ordering;

const MAX_SEGMENTS: u32 = 32;

impl Host {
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
        let allocator = prefix.allocator.lock().unwrap_or_else(|e| e.into_inner()).0.clone();
        let tail = self.new_recording_list(prefix.kind, Some((allocator, count + 1)))?;
        prefix.allocator_segments.fetch_max(2, Ordering::Relaxed);
        Ok(tail)
    }
}

impl HostList {
    pub(crate) fn has_shared_allocator(&self) -> bool {
        self.allocator_segments.load(Ordering::Relaxed) > 1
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
