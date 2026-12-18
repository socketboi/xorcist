//! Memory pressure reporting and identification of the failing step of a
//! shared-buffer allocation, and what the device says of its memory pools.

use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;

impl super::Host {
    /// Where a buffer shaders write and only the card reads back lives: the card's own memory, or
    /// where the card and the CPU share one pool ([`Host::unified_memory`]) the PC's, which costs
    /// what the buffer asks: a committed device-local buffer of 64 KiB took 258 KiB of video
    /// memory on a Radeon 780M, a write-back one in L0 64 KiB, and shaders store to both at the
    /// same rate (`pagebuf::tests::small_committed_buffers_of_each_heap_type_cost_what_they_ask`,
    /// `bus::shader_reads_and_stores_by_where_a_buffer_lies`).
    pub(crate) fn unordered_access_heap(&self) -> D3D12_HEAP_PROPERTIES {
        if self.unified_memory() {
            D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            }
        } else {
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
        }
    }

    /// Whether the card and the CPU share one memory pool (`D3D12_FEATURE_ARCHITECTURE.UMA`):
    /// an integrated adapter. Memory "on the card" is then the PC's memory as well, so a second
    /// side of a buffer copy there holds the same bytes again in the same RAM.
    pub(crate) fn unified_memory(&self) -> bool {
        self.memory_architecture().is_some_and(|(unified, _)| unified)
    }

    /// What the device says of its memory, asked once: (one pool for the CPU and the card, and
    /// that pool cache coherent). `None` if it would not say.
    pub(crate) fn memory_architecture(&self) -> Option<(bool, bool)> {
        static ARCHITECTURE: OnceLock<Option<(bool, bool)>> = OnceLock::new();
        *ARCHITECTURE.get_or_init(|| {
            let architecture = query_memory_architecture(&self.device).ok()?;
            tracing::info!(unified = architecture.0, coherent = architecture.1, "the card's memory architecture");
            Some(architecture)
        })
    }
}

pub(crate) fn query_memory_architecture(device: &ID3D12Device) -> windows::core::Result<(bool, bool)> {
    let mut data = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: a plain query into a struct of its own size for node zero.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, (&raw mut data).cast(), size_of_val(&data) as u32)?;
    }
    Ok((data.UMA.as_bool(), data.CacheCoherentUMA.as_bool()))
}

pub(super) fn report_pressure(frame: u64, memory: [u64; 4]) {
    crate::cardledger::report_pressure(frame, memory);
    crate::shadow::census::start();
}

#[derive(Clone, Copy)]
enum Reclaim {
    Proactive,
    RequiredBacking,
    AllocationRetry,
}

/// Reclaim only independently owned spares and already eligible native
/// retirement references. The OOM caller can hold a Shadow or heap lock.
fn reclaim_spares(reason: &'static str, reclaim: Reclaim) -> Option<u64> {
    static RECLAIMING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _active = RECLAIMING.try_lock().ok()?;
    let mut retired = 0;
    let mut staging = (0, 0);
    let (nominal, released) = crate::cardledger::measure_releases(|| {
        if !matches!(reclaim, Reclaim::AllocationRetry) {
            staging = crate::texture::reclaim_idle_staging();
        }
        retired = super::retirement::release_ready_native_resources();
        let spare = super::free_all_spares();
        let (shared, card) = crate::ahead::release_idle();
        let (_, empty_heaps) = crate::pool::release_empty_texture_blocks();
        let rt_spares = if matches!(reclaim, Reclaim::Proactive) { 0 } else { crate::hwrt::release_idle_leases() };
        spare + shared + card + empty_heaps + super::uav_pool::trim_uav_spare_to(0)
            + crate::pool::release_empty_staging_blocks(!matches!(reclaim, Reclaim::Proactive))
            + crate::texture::trim_spare_linear() + crate::texback::trim_read_backs() + rt_spares
    });
    let reclaimed = released.unwrap_or(nominal);
    // A native reference can be the final owner with the ledger disabled.
    // The optional accounting must not decide whether the same allocation is retried.
    let released_ownership = retired != 0 || nominal != 0 || staging.0 != 0;
    if released_ownership || reclaimed != 0 {
        tracing::info!(reason, retired_references = retired, spare_nominal_bytes = nominal,
            staging_buffers = staging.0, staging_logical_bytes = staging.1,
            ledger_released_bytes = ?released, "GPU memory pressure reclamation");
    }
    released_ownership.then_some(reclaimed)
}

/// One proactive look before the bindless pass takes the heap's sweep lock.
pub(crate) fn reclaim_before_heap_pass(frame: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = frame.saturating_add(1);
    if serial_heap_preparation() && LAST.fetch_max(frame, Relaxed) < frame {
        let _ = reclaim_spares("before heap buffer pass", Reclaim::Proactive);
    }
}

pub(crate) fn serial_heap_preparation() -> bool {
    crate::residency::limited_host_ram() && crate::residency::pressured()
}

/// A required mapping could not get any complete set of fresh tiles. The
/// tile pool has already returned the partial allocation and released its
/// lock. Free ready backing before a second allocation is attempted.
pub(crate) fn reclaim_for_paged_tiles() -> Option<u64> {
    reclaim_spares("required paged tile backing", Reclaim::RequiredBacking)
}

/// A guarded draw is about to sample this texture. Its allocation and
/// resource lock have already been released before reclaiming staging.
pub(crate) fn reclaim_for_required_texture() {
    let _ = reclaim_spares("required sparse texture backing", Reclaim::RequiredBacking);
}

/// A recording can hold pressure for many seconds without a new Present.
/// Close cannot replay it after an OOM, so reclaim ready memory beforehand.
pub(super) fn reclaim_before_close() {
    use std::time::{Duration, Instant};
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    if !serial_heap_preparation() { return; }
    let Ok(mut last) = LAST.try_lock() else { return };
    if last.is_some_and(|then| then.elapsed() < Duration::from_millis(500)) { return; }
    *last = Some(Instant::now());
    drop(last);
    let _ = reclaim_spares("before command list close", Reclaim::Proactive);
}

/// Retry an isolated allocation after releasing spare or retired backing. The maker
/// owns all outputs of a failed attempt and drops them before returning.
pub(crate) fn retry_gpu_allocation<T>(
    reason: &'static str, make: impl Fn() -> windows::core::Result<T>,
) -> windows::core::Result<T> {
    let (made, reclaimed) = super::make_or_free_and_retry(make, || reclaim_spares(reason, Reclaim::AllocationRetry));
    if let Some(reclaimed) = reclaimed {
        tracing::info!(reason, reclaimed_bytes = reclaimed, succeeded = made.is_ok(), "retried GPU allocation");
    }
    made
}

fn failed(
    result: windows::core::Result<()>,
    stage: &'static str,
    size: u64,
    caller: &'static std::panic::Location<'static>,
) -> windows::core::Result<()> {
    result.inspect_err(|error| {
        tracing::warn!(%error, stage, size, caller = %caller, "shared buffer allocation step failed");
        if crate::shadow::burst::enabled() {
            let source = crate::shadow::burst::source();
            tracing::info!(frame = crate::frame::current(), %error, stage, size, %caller, operation = source.operation,
                owner = source.owner, request_start = source.address, request_bytes = source.bytes, "shadow burst allocation failed");
        }
    })
}

pub(super) fn shared_buffer(
    device: &ID3D12Device,
    heap: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    buffer: &mut Option<ID3D12Resource>,
    data: &mut *mut std::ffi::c_void,
    caller: &'static std::panic::Location<'static>,
) -> windows::core::Result<()> {
    let (made, freed) = super::make_or_free_and_retry(
        || attempt((None, std::ptr::null_mut()), |(buffer, data)| {
            shared_buffer_once(device, heap, desc, buffer, data, caller)
        }),
        || reclaim_spares("shared buffer OOM", Reclaim::AllocationRetry),
    );
    if let Some(freed) = freed {
        tracing::warn!(
            size = desc.Width, reclaimed_bytes = freed, measured_by_ledger = crate::cardledger::on(),
            succeeded = made.is_ok(), "retried shared buffer after releasing unused spares"
        );
    }
    let (made_buffer, made_data) = made?;
    *buffer = made_buffer;
    *data = made_data;
    Ok(())
}

fn attempt<T>(mut outputs: T, make: impl FnOnce(&mut T) -> windows::core::Result<()>) -> windows::core::Result<T> {
    make(&mut outputs)?;
    Ok(outputs)
}

fn shared_buffer_once(
    device: &ID3D12Device,
    heap: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    buffer: &mut Option<ID3D12Resource>,
    data: &mut *mut std::ffi::c_void,
    caller: &'static std::panic::Location<'static>,
) -> windows::core::Result<()> {
    let size = desc.Width;
    // SAFETY: descriptions and output are valid for a committed buffer.
    failed(unsafe {
        device.CreateCommittedResource(
            heap, super::buffer_not_resident(), desc, D3D12_RESOURCE_STATE_COMMON, None, buffer,
        )
    }, "CreateCommittedResource", size, caller)?;
    let resource = buffer.as_ref().ok_or_else(|| {
        tracing::warn!(size, caller = %caller, "shared buffer creation returned no resource");
        windows::core::Error::empty()
    })?;
    failed(super::buffer_resident(device, resource), "buffer_resident", size, caller)?;
    failed(super::buffer_mapped(device), "buffer_mapped", size, caller)?;
    // SAFETY: the live CPU-visible resource and output pointer are valid.
    failed(unsafe { resource.Map(0, None, Some(data)) }, "Map", size, caller)
}

#[cfg(test)]
mod tests {
    use super::attempt;
    use std::cell::Cell;
    use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};

    struct Allocation<'a>(&'a Cell<u32>);

    impl Drop for Allocation<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    #[ignore = "requires native D3D12 and XORCIST_CARD_LEDGER=1"]
    fn recovery_counts_the_backing_only_after_the_last_native_owner() {
        let host = super::super::host().expect("native D3D12 adapter");
        let (buffer, _) = host.shared_buffer_own(96 << 10).expect("committed shared buffer");
        let retained = buffer.clone();
        // SAFETY: this live committed buffer has an allocation of its own.
        let bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[buffer.GetDesc()]).SizeInBytes };
        let (nominal, released) = crate::cardledger::measure_releases(|| {
            drop(buffer);
            bytes
        });
        assert_eq!((nominal, released), (bytes, Some(0)));
        let (_, released) = crate::cardledger::measure_releases(|| {
            drop(retained);
            bytes
        });
        assert_eq!(released, Some(bytes));
    }

    #[test]
    fn failed_allocation_is_dropped_before_spares_are_freed_and_retried() {
        let attempts = Cell::new(0);
        let dropped = Cell::new(0);
        let (made, freed) = super::super::make_or_free_and_retry(
            || attempt(None, |output| {
                *output = Some(Allocation(&dropped));
                attempts.set(attempts.get() + 1);
                if attempts.get() == 1 { Err(E_OUTOFMEMORY.into()) } else { Ok(()) }
            }),
            || {
                assert_eq!(dropped.get(), 1);
                Some(6 << 20)
            },
        );
        assert_eq!(attempts.get(), 2);
        assert_eq!(freed, Some(6 << 20));
        assert!(made.is_ok());
        assert_eq!(dropped.get(), 1);
        drop(made);
        assert_eq!(dropped.get(), 2);
    }

    #[test]
    fn non_oom_failure_is_not_retried_or_replaced() {
        let dropped = Cell::new(0);
        let (made, freed) = super::super::make_or_free_and_retry(
            || attempt(None, |output| {
                *output = Some(Allocation(&dropped));
                Err(E_FAIL.into())
            }),
            || panic!("non-OOM failure freed spares"),
        );
        assert_eq!(made.err().map(|error| error.code()), Some(E_FAIL));
        assert_eq!(freed, None);
        assert_eq!(dropped.get(), 1);
    }
}
