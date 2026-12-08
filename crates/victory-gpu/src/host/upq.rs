//! Native buffer uploads. Sealed plain runs write the final buffers on COPY.
//! Pure scatter can use COMPUTE with the diagnostic switch. Both run between
//! DIRECT queue fences. Mixed batches may still stage their source in VRAM.
//! Buffers promote from COMMON and decay after ExecuteCommandLists.
//! Slots return only after the drawing fence.
use super::*;
use std::sync::atomic::AtomicU64;

/// The switch is a size gate, in MiB. Unset or `0` keeps every upload on the
/// original path; `1` admits any non-empty upload; `N` above one admits uploads of at least
/// `N` MiB, so small handoffs keep their original position and the queue is only
/// used where there is enough work to hide.
fn threshold() -> Option<u64> {
    static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        let asked = std::env::var("VICTORY_UPLOAD_QUEUE").ok()?;
        match asked.trim().parse::<u64>().ok()? {
            0 => None,
            1 => Some(0),
            // A MiB count too large to represent is a mistake in the setting, not a threshold: it
            // takes the same path as an unreadable one rather than wrapping into a small gate.
            mebibytes => mebibytes.checked_mul(1 << 20),
        }
    })
}

pub(super) fn on() -> bool {
    threshold().is_some()
}

pub(super) fn scatter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCATTER_QUEUE").as_deref() == Ok("1"))
}

/// Whether an upload of `total` bytes belongs on the copy queue at this gate.
pub(super) fn wants(total: u64) -> bool {
    gate(threshold(), total)
}

fn gate(threshold: Option<u64>, total: u64) -> bool {
    match threshold {
        Some(threshold) => total != 0 && total <= 512 << 20 && total >= threshold,
        None => false,
    }
}

const RETAINED_BYTES: u64 = 256 << 20;

fn bounce_size(total: u64) -> u64 {
    // Only leave slack when the slot can enter the free pool after DIRECT.
    if total > RETAINED_BYTES { total } else { total.next_power_of_two().max(4 << 20) }
}

pub(super) struct Slot {
    engine: Engine,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    bounce: Option<(ID3D12Resource, u64)>,
}

impl Slot {
    pub(super) fn bounce(&self) -> Option<&ID3D12Resource> {
        self.bounce.as_ref().map(|b| &b.0)
    }
}

struct Queue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    direct_ready: ID3D12Fence,
    sent: u64,
    free: Vec<Slot>,
}

// SAFETY: free-threaded D3D12 objects; each slot has one owning submission.
unsafe impl Send for Slot {}
// SAFETY: queue access and the free slots are serialized by QUEUE.
unsafe impl Send for Queue {}
static QUEUE: Mutex<Option<Option<Queue>>> = Mutex::new(None);
static COMPUTE_QUEUE: Mutex<Option<Option<Queue>>> = Mutex::new(None);
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DIRECT_RUN_BYTES: AtomicU64 = AtomicU64::new(0);
static SCATTER_BATCHES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
enum Engine {
    Copy,
    Compute,
}

impl Engine {
    fn kind(self) -> D3D12_COMMAND_LIST_TYPE {
        match self {
            Self::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
            Self::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
        }
    }

    fn pool(self) -> &'static Mutex<Option<Option<Queue>>> {
        match self {
            Self::Copy => &QUEUE,
            Self::Compute => &COMPUTE_QUEUE,
        }
    }
}

#[cfg(test)]
pub(in super::super) fn direct_run_bytes() -> u64 {
    DIRECT_RUN_BYTES.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(in super::super) fn scatter_batches() -> u64 {
    SCATTER_BATCHES.load(Ordering::Relaxed)
}

fn make_queue(device: &ID3D12Device, engine: Engine) -> Option<Queue> {
    // SAFETY: plain object creation.
    let made = unsafe {
        (|| -> windows::core::Result<Queue> {
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: engine.kind(),
                ..Default::default()
            })?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Queue {
                queue,
                fence,
                direct_ready: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                sent: 0,
                free: Vec::new(),
            })
        })()
    };
    match made {
        Ok(q) => {
            tracing::info!(?engine, "native buffer upload queue ready");
            Some(q)
        }
        Err(e) => {
            tracing::warn!(?engine, error = %e, "native buffer upload queue unavailable");
            None
        }
    }
}

fn new_slot(device: &ID3D12Device, engine: Engine) -> windows::core::Result<Slot> {
    // SAFETY: plain list and allocator creation of matching types.
    unsafe {
        let allocator = device.CreateCommandAllocator(engine.kind())?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, engine.kind(), &allocator, None)?;
        list.Close()?;
        Ok(Slot { engine, allocator, list, bounce: None })
    }
}

pub(super) struct Run<'a> {
    pub to: &'a ID3D12Resource,
    pub dst: u64,
    pub src: u64,
    pub len: u64,
}

/// Submit direct-to-destination transfers at the current position in the
/// drawing stream. Record the COPY list outside the queue lock.
///
/// # Safety
/// The immutable UPLOAD source and DEFAULT buffers are retained through
/// drawing completion. The caller holds drawing submission order. At the
/// batch boundary the destinations are COMMON, and the next DIRECT work
/// does not depend on them entering an explicit COPY_DEST state.
pub(super) unsafe fn send_runs(host: &Host, source: &ID3D12Resource, runs: &[Run<'_>]) -> Option<Slot> {
    if runs.is_empty() {
        return None;
    }
    // SAFETY: immutable source and destination ranges are held by CardPlan.
    let result = send_final(host, Engine::Copy, |list| unsafe {
        for copy in runs {
            list.CopyBufferRegion(copy.to, copy.dst, source, copy.src, copy.len);
        }
    })?;
    let bytes = runs.iter().map(|run| run.len).sum::<u64>();
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(bytes, Ordering::Relaxed);
    DIRECT_RUN_BYTES.fetch_add(bytes, Ordering::Relaxed);
    Some(result)
}

/// Same handoff as direct-to-destination Copy, for a compute-only recording.
///
/// # Safety
/// All of its resources and shader state must survive the DIRECT consumer.
/// The caller holds drawing submission order and supplies valid compute commands.
pub(super) unsafe fn send_scatter(
    host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Option<Slot> {
    let slot = send_final(host, Engine::Compute, record)?;
    SCATTER_BATCHES.fetch_add(1, Ordering::Relaxed);
    Some(slot)
}

fn send_final(
    host: &Host, engine: Engine, record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Option<Slot> {
    let pool = engine.pool();
    let spare = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let q = guard.get_or_insert_with(|| make_queue(&host.device, engine)).as_mut()?;
        let at = q.free.iter().position(|slot| slot.bounce.is_none());
        at.map(|i| q.free.swap_remove(i))
    };
    let prepared = (|| -> windows::core::Result<(Slot, ID3D12CommandList)> {
        let slot = match spare { Some(slot) => slot, None => new_slot(&host.device, engine)? };
        // SAFETY: no in-flight use of a free allocator; caller's buffer contract.
        unsafe {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            record(&slot.list);
            slot.list.Close()?;
            let list = slot.list.cast()?;
            Ok((slot, list))
        }
    })();
    let (slot, list) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            tracing::warn!(%error, "native buffer upload list could not be prepared");
            return None;
        }
    };
    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.as_mut()?.as_mut()?;
    let value = q.sent.checked_add(1).filter(|&value| value != u64::MAX)
        .unwrap_or_else(|| fail(format_args!("native upload queue fence exhausted")));
    // SAFETY: the two GPU waits order all previous writes and the next
    // consumers. No CPU wait or intermediate allocation is needed.
    unsafe {
        let drawing = host.queue();
        // Existing asynchronous MakeResident requests also precede this
        // transfer, even if they were issued after the previous submission.
        let ready = before_send_checked(drawing)
            .and_then(|()| drawing.Signal(&q.direct_ready, value))
            .and_then(|()| q.queue.Wait(&q.direct_ready, value));
        if let Err(e) = ready {
            fail(format_args!("native upload producer dependency failed ({e})"));
        }
        q.queue.ExecuteCommandLists(&[Some(list)]);
        if let Err(e) = q.queue.Signal(&q.fence, value).and_then(|()| drawing.Wait(&q.fence, value)) {
            fail(format_args!("native upload consumer dependency failed ({e})"));
        }
    }
    q.sent = value;
    Some(slot)
}

/// None means nothing was submitted; the caller must record its original uploads.
/// # Safety
/// The source's first `total` bytes are initialized and immutable until drawing finishes.
/// The caller holds drawing submission order and retains the returned slot too.
pub(super) unsafe fn send(
    host: &Host,
    drawing: &ID3D12CommandQueue,
    source: &ID3D12Resource,
    total: u64,
) -> Option<Slot> {
    if total == 0 || total > 512 << 20 {
        return None;
    }
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(|| make_queue(&host.device, Engine::Copy)).as_mut()?;
    // SAFETY: free slots have completed their drawing fence; caller retains sources.
    let made = unsafe {
        (|| -> windows::core::Result<Slot> {
            let mut slot = match q.free.pop() {
                Some(slot) => slot,
                None => new_slot(&host.device, Engine::Copy)?,
            };
            if slot.bounce.as_ref().is_none_or(|b| b.1 < total) {
                slot.bounce = None;
                let size = bounce_size(total);
                let buffer = host.uav_buffer(size).ok_or_else(windows::core::Error::empty)?;
                crate::cardledger::retag(&buffer, crate::cardledger::Kind::Scratch);
                slot.bounce = Some((buffer, size));
            }
            let bounce = slot.bounce().unwrap();
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            slot.list.CopyBufferRegion(bounce, 0, source, 0, total);
            slot.list.Close()?;
            let list = slot.list.cast()?;
            q.queue.ExecuteCommandLists(&[Some(list)]);
            q.sent += 1;
            // After Execute, failure must never return a live slot to the pool.
            if let Err(e) = q.queue.Signal(&q.fence, q.sent) {
                fail(format_args!("upload copy queue signal failed ({e})"));
            }
            if let Err(e) = drawing.Wait(&q.fence, q.sent) {
                tracing::warn!(error = %e, "upload queue GPU wait failed; waiting on CPU");
                if let Err(e) = q.fence.SetEventOnCompletion(q.sent, HANDLE::default()) {
                    fail(format_args!("upload copy queue CPU wait failed ({e})"));
                }
            }
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(total, Ordering::Relaxed);
            Ok(slot)
        })()
    };
    match made {
        Ok(slot) => Some(slot),
        Err(e) => {
            tracing::warn!(error = %e, "upload queue preparation failed; using original uploads");
            None
        }
    }
}

/// Called only after the plan's DIRECT fence, which follows the COPY fence.
pub(super) fn give_back(slot: Slot) {
    if slot.bounce.as_ref().is_some_and(|b| b.1 > RETAINED_BYTES) {
        return; // Never pooled; release without holding the shared queue lock.
    }
    let mut guard = slot.engine.pool().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(q)) = guard.as_mut() {
        if slot.bounce.is_none() && q.free.iter().filter(|slot| slot.bounce.is_none()).count() >= 32 {
            return;
        }
        q.free.push(slot);
        while q.free.iter().map(|s| s.bounce.as_ref().map_or(0, |b| b.1)).sum::<u64>() > RETAINED_BYTES {
            q.free.pop();
        }
    }
}

pub(super) fn fallback() {
    STATS[2].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn line(frames: f64) {
    if let Some(threshold) = threshold() {
        let [sent, bytes, fallback] = [0, 1, 2].map(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        let final_bytes = DIRECT_RUN_BYTES.swap(0, Ordering::Relaxed) as f64 / frames;
        if final_bytes != 0.0 {
            tracing::info!(mib_per_frame = final_bytes / 1048576.0, "native COPY writes to final buffers");
        }
        let scatter = SCATTER_BATCHES.swap(0, Ordering::Relaxed) as f64 / frames;
        if scatter != 0.0 {
            tracing::info!(batches_per_frame = scatter, "native Compute scatter uploads");
        }
        if threshold == 0 {
            tracing::info!(
                "VICTORY_UPLOAD_QUEUE: {sent:.1} uploads/frame, {:.1} MB/frame, {fallback:.1} fallbacks/frame",
                bytes / 1048576.0
            );
        } else {
            tracing::info!(
                "VICTORY_UPLOAD_QUEUE at {} MiB: {sent:.1} uploads/frame, {:.1} MB/frame, {fallback:.1} fallbacks/frame",
                threshold >> 20,
                bytes / 1048576.0
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_sends_only_what_clears_it() {
        // Unset and 0 keep every upload on the original path.
        assert!(!gate(None, 4096));
        // 1 means every non-empty upload, which is what the first version did.
        assert!(!gate(Some(0), 0));
        assert!(gate(Some(0), 1));
        assert!(gate(Some(0), 4096));
        // A size gate sends only the large handoffs, and still refuses absurd ones.
        assert!(!gate(Some(4 << 20), 4096));
        assert!(gate(Some(4 << 20), 4 << 20));
        assert!(gate(Some(4 << 20), 8 << 20));
        assert!(!gate(Some(4 << 20), (512 << 20) + 1));
    }

    #[test]
    fn a_threshold_too_large_to_hold_is_not_a_threshold() {
        // What `threshold` does with its MiB count, without reading the environment (which a test
        // cannot change once the switch has been read).
        let from_mib = |mib: u64| match mib {
            0 => None,
            1 => Some(0),
            mib => mib.checked_mul(1 << 20),
        };
        assert_eq!(from_mib(0), None);
        assert_eq!(from_mib(1), Some(0));
        assert_eq!(from_mib(4), Some(4 << 20));
        // A count that would wrap must not turn into a small gate.
        assert_eq!(from_mib(u64::MAX), None);
        assert_eq!(from_mib(u64::MAX / (1 << 20) + 1), None);
    }

    #[test]
    fn rounding_keeps_reusable_classes() {
        assert_eq!(bounce_size(1), 4 << 20);
        assert_eq!(bounce_size(129 << 20), RETAINED_BYTES);
        assert_eq!(bounce_size(RETAINED_BYTES), RETAINED_BYTES);
        assert_eq!(bounce_size(RETAINED_BYTES + 1), RETAINED_BYTES + 1);
    }

    #[test]
    #[ignore = "requires native D3D12; use an isolated process"]
    fn final_buffer_upload_waits_for_the_direct_producer_and_preserves_untouched_bytes() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let host = host().expect("D3D12 required");
        let (initial, data) = host.upload_buffer(256).unwrap();
        let (source, update) = host.upload_buffer(256).unwrap();
        let target = host.uav_buffer(256).unwrap();
        let back = host.read_back_buffer(256).unwrap();
        let (before_alloc, before) = host.make_prelude().unwrap();
        let (after_alloc, after) = host.make_prelude().unwrap();
        let queue = host.queue();
        // SAFETY: all lists, allocators and backing remain live through the
        // final fence. The gate is opened before waiting for its consumers.
        unsafe {
            data.write_bytes(0x31, 256);
            update.write_bytes(0xb7, 256);
            let gate: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            before.Reset(&before_alloc, None).unwrap();
            before.CopyBufferRegion(&target, 0, &initial, 0, 256);
            before.Close().unwrap();
            // Build all local commands before installing the test gate.
            after.Reset(&after_alloc, None).unwrap();
            after.CopyBufferRegion(&back, 0, &target, 0, 256);
            after.Close().unwrap();
            queue.Wait(&gate, 1).unwrap();
            queue.ExecuteCommandLists(&[Some(before.cast().unwrap())]);
            let slot = send_runs(host, &source, &[
                Run { to: &target, dst: 64, src: 16, len: 32 },
                Run { to: &target, dst: 192, src: 96, len: 16 },
            ]);
            let pending = {
                let guard = QUEUE.lock().unwrap();
                guard.as_ref().and_then(Option::as_ref)
                    .is_some_and(|q| q.fence.GetCompletedValue() < q.sent)
            };
            queue.ExecuteCommandLists(&[Some(after.cast().unwrap())]);
            queue.Signal(&done, 1).unwrap();
            gate.Signal(1).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            done.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 5000);
            let _ = CloseHandle(event);
            assert_eq!(waited, WAIT_OBJECT_0);
            assert_eq!(done.GetCompletedValue(), 1);
            let slot = slot.expect("native COPY batch was issued");
            assert!(slot.bounce().is_none());
            assert!(pending, "COPY passed a prior DIRECT dependency");
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let got = std::slice::from_raw_parts(mapped.cast::<u8>(), 256);
            let mut expected = [0x31; 256];
            expected[64..96].fill(0xb7);
            expected[192..208].fill(0xb7);
            assert_eq!(got, expected);
            back.Unmap(0, None);
            give_back(slot);
        }
    }

    #[test]
    #[ignore = "native D3D12 transfer of 257 MiB; run in an isolated process"]
    fn unretainable_bounce_has_no_rounding_slack() {
        let host = host().expect("D3D12 required");
        const SIZE: usize = 257 << 20;
        // SAFETY: initialize the entire immutable source before COPY, retain both
        // resources through DIRECT completion, and only then read or retire.
        unsafe {
            let (source, data) = host.upload_buffer(SIZE as u64).unwrap();
            std::ptr::write_bytes(data, 0x31, SIZE);
            std::ptr::write_bytes(data.add(SIZE - 16), 0xb7, 16);
            let slot = send(host, host.queue(), &source, SIZE as u64).unwrap();
            let bounce = slot.bounce().unwrap();
            let width = bounce.GetDesc().Width;
            let back = host.read_back_buffer(32).unwrap();
            let (alloc, list) = host.make_prelude().unwrap();
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
            list.CopyBufferRegion(&back, 0, bounce, 0, 16);
            list.CopyBufferRegion(&back, 16, bounce, (SIZE - 16) as u64, 16);
            list.Close().unwrap();
            host.queue().ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
            assert_eq!(fence.GetCompletedValue(), 1);
            let mut ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).unwrap();
            let got = std::slice::from_raw_parts(ptr.cast::<u8>(),32);
            assert_eq!(&got[..16], &[0x31;16]);
            assert_eq!(&got[16..], &[0xb7;16]);
            back.Unmap(0, None);
            give_back(slot);
            assert!(QUEUE.lock().unwrap().as_ref().unwrap().as_ref().unwrap().free.is_empty());
            assert_eq!(width, SIZE as u64);
        }
    }

    #[test]
    fn uploads_preserve_bytes_and_reuse_only_after_drawing() {
        let host = host().expect("D3D12 device required for upload queue test");
        // SAFETY: test-owned buffers; all commands finish before resources are reused.
        unsafe {
            let (source, data) = host.upload_buffer(1024).unwrap();
            let (readback, result) = host.shared_buffer(1024).unwrap();
            let card = host.uav_buffer(1024).unwrap();
            let (allocator, list) = host.make_prelude().unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            assert!(send(host, &host.queue, &source, 0).is_none());
            assert!(send(host, &host.queue, &source, (512 << 20) + 1).is_none());
            for round in 1..=3u64 {
                let expected: Vec<u8> = (0..1024).map(|i| (i as u8).wrapping_mul(37).wrapping_add(round as u8)).collect();
                std::ptr::copy_nonoverlapping(expected.as_ptr(), data, 1024);
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                // Unaligned sizes/offsets, separated ranges, and a repeated source span.
                let slot = send(host, &host.queue, &source, 1024).expect("copy queue must upload");
                let bounce = slot.bounce().unwrap();
                for (dst, src, len) in [(0, 3, 13), (300, 311, 257), (600, 3, 13)] {
                    list.CopyBufferRegion(&card, dst, bounce, src, len);
                }
                crate::barstat::rb(&list, &[transition(&card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&readback, 0, &card, 0, 1024);
                list.Close().unwrap();
                host.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                host.queue.Signal(&fence, round).unwrap();
                fence.SetEventOnCompletion(round, HANDLE::default()).unwrap();
                let bytes = std::slice::from_raw_parts(result, 1024);
                assert_eq!(&bytes[..13], &expected[3..16]);
                assert_eq!(&bytes[300..557], &expected[311..568]);
                assert_eq!(&bytes[600..613], &expected[3..16]);
                give_back(slot);
            }
        }
    }
}
