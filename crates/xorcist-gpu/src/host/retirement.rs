//! Retirement snapshots and memory-pressure reclamation. Snapshot resource
//! identities and buffer widths describe logical references.

use std::collections::{BTreeMap, HashSet};
use std::sync::TryLockError;
use std::sync::atomic::Ordering;
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER;
use windows::core::Interface;

use super::{BURY_POOL, FINISHED, RETIRED, RETIREMENT_READY, RETIREMENT_RELEASED, Retired};

/// Releases native resource references after the same fence and grace period
/// as `bury`. An allocation can fail while descriptor or Shadow locks are
/// held, so leave type-erased destructors to the normal retirement worker.
pub(super) fn release_ready_native_resources() -> usize {
    let cutoff = FINISHED.load(Ordering::Acquire).saturating_sub(super::bury_lag());
    let mut done = Vec::new();
    for shard in &RETIRED {
        if let Ok(mut queue) = shard.try_lock() {
            let end = queue.partition_point(|(at, _)| *at <= cutoff);
            for i in (0..end).rev() {
                if matches!(&queue[i].1, Retired::Resource(..)) {
                    done.extend(queue.remove(i));
                }
            }
        }
    }
    let from_shards = done.len();
    if let Some(Some(pool)) = BURY_POOL.get()
        && let Ok(mut queue) = pool.queue.try_lock()
    {
        for batch in queue.iter_mut() {
            done.extend(batch.extract_if(.., |(_, object)| matches!(object, Retired::Resource(..))));
        }
    }
    let count = done.len();
    let tracking = count != 0 && crate::residency::trace::enabled();
    if tracking {
        RETIREMENT_READY.fetch_add(from_shards as u64, Ordering::Relaxed);
    }
    drop(done);
    if tracking {
        RETIREMENT_RELEASED.fetch_add(count as u64, Ordering::Relaxed);
    }
    count
}

#[derive(Default)]
struct Sample {
    blocked: u64,
    lagged: u64,
    ready: u64,
    any: u64,
    references: u64,
    buffer_width: u64,
    non_buffers: u64,
    identities: HashSet<usize>,
    owners: BTreeMap<(&'static str, &'static str, u32), u64>,
}

impl Sample {
    fn fence(&mut self, fence: u64, finished: u64, lag: u64) {
        if fence > finished {
            self.blocked += 1;
        } else if fence > finished.saturating_sub(lag) {
            self.lagged += 1;
        } else {
            self.ready += 1;
        }
    }

    fn resource(&mut self, identity: usize, buffer_width: impl FnOnce() -> Option<u64>) {
        self.references += 1;
        if self.identities.insert(identity) {
            match buffer_width() {
                Some(width) => self.buffer_width += width,
                None => self.non_buffers += 1,
            }
        }
    }
}

pub(crate) fn sample(started: u64, finished: u64) {
    if !crate::asked_for!("XORCIST_RETIREMENT_DETAIL") {
        return;
    }
    let mut sample = Sample::default();
    let mut skipped_shards = 0;
    for shard in &RETIRED {
        let queue = match shard.try_lock() {
            Ok(queue) => queue,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => {
                skipped_shards += 1;
                continue;
            }
        };
        for (fence, object) in queue.iter() {
            sample.fence(*fence, finished, super::bury_lag());
            let (kind, at) = match object {
                Retired::Any(_, kind, at) => {
                    sample.any += 1;
                    (*kind, *at)
                }
                Retired::Resource(resource, at) => {
                    sample.resource(resource.as_raw() as usize, || {
                        // SAFETY: the queue holds a live resource under this lock.
                        let desc = unsafe { resource.GetDesc() };
                        (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then_some(desc.Width)
                    });
                    ("ID3D12Resource", *at)
                }
            };
            *sample.owners.entry((kind, at.file(), at.line())).or_default() += 1;
        }
    }
    let mut owners: Vec<_> = sample.owners.into_iter().collect();
    owners.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    tracing::info!(
        frame = crate::frame::current(), started, finished, lag = super::bury_lag(),
        skipped_shards, blocked_entries = sample.blocked, lagged_entries = sample.lagged,
        ready_entries = sample.ready, any_entries = sample.any, resource_references = sample.references,
        unique_resources = sample.identities.len(), unique_buffer_width_bytes = sample.buffer_width,
        unique_non_buffer_resources = sample.non_buffers,
        "retirement snapshot: logical references only; shared backing, Any contents and residency unknown"
    );
    for ((kind, file, line), count) in owners.into_iter().take(8) {
        tracing::info!(kind, file, line, count, "retirement owner");
    }
}

#[cfg(test)]
mod tests {
    use super::Sample;

    #[test]
    fn distinguishes_fences_and_deduplicates_logical_resources() {
        let mut sample = Sample::default();
        for fence in [8, 9, 10, 11] {
            sample.fence(fence, 10, 1);
        }
        sample.resource(1, || Some(100));
        sample.resource(1, || panic!("duplicate resource was described again"));
        sample.resource(2, || None);
        assert_eq!((sample.ready, sample.lagged, sample.blocked), (2, 1, 1));
        assert_eq!((sample.references, sample.identities.len(), sample.buffer_width, sample.non_buffers), (3, 2, 100, 1));
    }
}
