//! Ordered readback for the uniform raw inputs of a bindless access.
//! The 780M Thin trace at cd3cbbd0 reaches a GPU-written selector at
//! 0x3d22358. A recording captures the descriptor's host resource and the
//! Direct submission supplies the flight number. The list's fence retires
//! the readback before the queue can proceed past the protected operation.

use std::{collections::{HashMap, HashSet}, sync::{Arc, Mutex, atomic::{AtomicU64, AtomicUsize, Ordering}}};
use xorcist_shader::emit::bindless::RawSelectorInput;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::{descriptor::{TableRecord, View}, gpu_va::GpuRead, host::HostList};

mod chains;
pub(crate) use chains::mixed_batch as mixed_gpu_batch;
#[cfg(feature = "diagnostics")]
pub(crate) mod residency;

/// Bound the commands, retained views, and readback bytes in one selector
/// submission. Each dependency level can consume any number of batches.
pub(crate) const BATCH_WORDS: usize = 1024;
// Every address in a dependency level is known before it is recorded. Keep
// a wide RAW view in one copy and wait, within the shader's snapshot budget.
// The union across several views can still need multiple readbacks.
const CONTINUATION_BATCH_WORDS: usize = xorcist_shader::emit::bindless::MAX_RAW_SELECTOR_WORDS as usize;
// Small dependency levels often read several fields of the same record in
// different rounds. Limit the extra bytes per snapshot independently of the
// wide selector budget. Wide levels keep their dense exact copies.
const WINDOW_BYTES: u64 = 256;
const MAX_WINDOW_SOURCES: usize = 64;

#[cfg(feature = "diagnostics")]
mod counts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) static SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPERS: AtomicU64 = AtomicU64::new(0);
    pub(super) static GUARDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SPARSE_STATUS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PROVENANCE: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPER_RAW: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPER_CONSTANT: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPER_MIXED: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPER_GROUPS: AtomicU64 = AtomicU64::new(0);
    pub(super) static HELPER_CHAINS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SCAN_BATCHES: AtomicU64 = AtomicU64::new(0);
    pub(super) static SCAN_ROWS: AtomicU64 = AtomicU64::new(0);
    pub(super) static MULTI_HOP_JOBS: AtomicU64 = AtomicU64::new(0);
    static HOST_BATCHES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn take() -> [u64; 14] {
        let host = crate::host::submissions().0;
        [SNAPSHOTS.swap(0, Relaxed), HELPERS.swap(0, Relaxed), GUARDS.swap(0, Relaxed),
            MULTI_HOP_JOBS.swap(0, Relaxed), host.saturating_sub(HOST_BATCHES.swap(host, Relaxed)),
            SPARSE_STATUS.swap(0, Relaxed), PROVENANCE.swap(0, Relaxed), HELPER_RAW.swap(0, Relaxed),
            HELPER_CONSTANT.swap(0, Relaxed), HELPER_MIXED.swap(0, Relaxed), HELPER_GROUPS.swap(0, Relaxed),
            HELPER_CHAINS.swap(0, Relaxed), SCAN_BATCHES.swap(0, Relaxed), SCAN_ROWS.swap(0, Relaxed)]
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn measure_present(present: u64, draws: u64) {
    if crate::asked_for!("XORCIST_BINDLESS_CENSUS") {
        crate::draw::closed::report(present);
    }
    if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
        let [snapshots, helpers, guards, multi_hop_jobs, host_batches, sparse_status, provenance,
            helper_raw, helper_constant, helper_mixed, helper_groups, helper_chains, scan_batches, scan_rows] = counts::take();
        if draws >= 500 {
            tracing::info!(target: "xorcist_gpu::bindless_frame", present, snapshots, helpers, guards,
                multi_hop_jobs, host_batches, sparse_status, provenance, helper_raw, helper_constant,
                helper_mixed, helper_groups, helper_chains, scan_batches, scan_rows, "bindless work between native Presents");
        }
    }
}

/// A temporary CBV's immutable native contents. The same allocation is
/// bound by the continuation, even when its native descriptor index changes.
pub(crate) struct BoundConstant {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) size: u32,
    pub(crate) stamp: (u64, [u32; 3]),
    pub(crate) cpu_copy: Option<Arc<ConstantBytes>>,
}

/// Bytes supplied to a private UPLOAD CBV by the ordered prefix. Keep a
/// CPU copy at the same refresh point, since reading the original guest
/// address later could see another write and UPLOAD memory is write-combined.
#[derive(Default)]
pub(crate) struct ConstantBytes(Mutex<Option<Vec<u8>>>);

impl ConstantBytes {
    /// `dst` must cover the sealed recording's retained upload range.
    pub(crate) unsafe fn copy(&self, src: *const u8, dst: *mut u8, len: usize) -> bool {
        let _span = crate::timeline::span("selector.copy-cpu-constant");
        let mut saved = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = saved.get_or_insert_with(|| vec![0; len]);
        if !crate::host::read_into(src, bytes) {
            *saved = None;
            return false;
        }
        // SAFETY: the upload has space for its own CBV and cannot alias this copy.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len); }
        true
    }

    fn word(&self, offset: u32) -> Option<u32> {
        let offset = offset as usize;
        let saved = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = saved.as_ref()?.get(offset..offset + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    }
}

/// Stamped range on the canonical backing. A prefix can read its DWORDs
/// directly even when the Draw will need a differently aligned native SRV.
pub(crate) struct BoundRawView {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) stamp: (u64, [u32; 3]),
    pub(crate) shadow: Arc<crate::shadow::Shadow>,
}

pub(crate) struct Source {
    input: RawSelectorInput,
    address: u64,
    buffer: ID3D12Resource,
    offset: u64,
    known: Option<u32>,
    binding: Option<(TableRecord, Option<u32>)>,
    shadow: Option<Arc<crate::shadow::Shadow>>,
    mapped: Option<GpuRead>,
    constant: Option<Arc<BoundConstant>>,
    raw_view: Option<Arc<BoundRawView>>,
    view_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SelectorWord {
    address: u64,
    offset: u64,
    buffer: usize,
    known: Option<u32>,
    heap: usize,
    stamp: (u64, [u32; 3]),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WindowKey {
    heap: usize,
    stamp: (u64, [u32; 3]),
    buffer: usize,
    start: u64,
}

impl Source {
    pub(crate) fn excludes_private_write(&self, buffer: &ID3D12Resource, at: u64, size: u64) -> bool {
        let start = if self.input.queries_raw_view_bytes() { Some(self.address) }
            else { self.address.checked_sub(u64::from(self.input.byte_offset)) };
        self.buffer != *buffer && self.mapped.is_none() && start.is_some_and(|start|
            start.checked_add(self.view_bytes.max(4)).is_some_and(|end| end <= at || at.saturating_add(size) <= start))
    }

    pub(crate) fn disjoint_uav(&self, list: &HostList, buffer: &ID3D12Resource, address: u64, bytes: u64) -> bool {
        self.known.is_some() || self.buffer != *buffer
            && self.raw_view.as_ref().is_none_or(|view| view.shadow.buffer != *buffer)
            && address.checked_add(bytes).is_some_and(|end| end <= self.address || self.address.saturating_add(4) <= address)
            && crate::host::disjoint_shader_buffer_sections(self.address, address, bytes)
            && self.mapped.as_ref().is_none_or(|read| list.check_legacy_draw_attachment(address, bytes, std::iter::once(read.clone())))
    }

    /// The prefix copies the retained resource directly. A private Graphics
    /// slot proves its origin while recording, but the GPU copy never binds
    /// that slot. Keep checking the guest descriptor and backing after it goes.
    pub(crate) fn release_probe_slot(&mut self, owns: impl FnOnce(usize, u32) -> bool) {
        if self.binding.as_ref().is_some_and(|(binding, slot)| slot.is_some_and(|slot| owns(binding.heap_address(), slot))) {
            self.validate();
            if let Some((_, slot)) = &mut self.binding {
                *slot = None;
            }
        }
    }

    pub(crate) fn resolve(
        list: &HostList, input: RawSelectorInput, heap: &crate::descriptor::Heap,
        slot: u32, handle: u64, view: &View,
    ) -> Option<Self> {
        Self::resolve_backing(list, input, heap, Some(slot), handle, view)
    }

    pub(crate) fn resolve_constant(
        input: RawSelectorInput, heap: &crate::descriptor::Heap, slot: Option<u32>, handle: u64,
        view: &View, constant: Arc<BoundConstant>,
    ) -> Option<Self> {
        let View::Constant(base, size) = *view else { return None };
        let binding = TableRecord::retain(heap, handle, view)?;
        let word = u64::from(input.byte_offset);
        let allocation_bytes = u64::from(size).next_multiple_of(256);
        // SAFETY: the retained buffer is the resource used to create the CBV.
        let (gpu, desc) = unsafe { (constant.buffer.GetGPUVirtualAddress(), constant.buffer.GetDesc()) };
        let start = constant.gpu.checked_sub(gpu)?;
        if !input.constant || constant.size != size || binding.static_stamp()? != constant.stamp
            || !word.is_multiple_of(4) || word.checked_add(4)? > u64::from(size)
            || !constant.gpu.is_multiple_of(256) || start.checked_add(allocation_bytes)? > desc.Width
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &constant.buffer, false))
        {
            return None;
        }
        Some(Self { input, address: base.checked_add(word)?, buffer: constant.buffer.clone(), offset: start + word, known: None,
            binding: Some((binding, slot)), shadow: None, mapped: None, constant: Some(constant), raw_view: None,
            view_bytes: u64::from(size) })
    }

    pub(crate) fn resolve_raw_view(
        input: RawSelectorInput, heap: &crate::descriptor::Heap,
        handle: u64, view: &View, raw_view: Arc<BoundRawView>,
    ) -> Option<Self> {
        let binding = TableRecord::retain(heap, handle, view)?;
        let (address, bytes) = crate::descriptor::host::buffer_range(view)?;
        let query = input.queries_raw_view_bytes();
        let word = if query { 0 } else { u64::from(input.byte_offset) };
        let offset = raw_view.shadow.offset_in(address)?;
        if input.constant || (address, bytes) != (raw_view.address, raw_view.bytes)
            || binding.static_stamp()? != raw_view.stamp || !word.is_multiple_of(4)
            || !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) || raw_view.shadow.left(address) < bytes
        {
            return None;
        }
        let known = if query { Some(u32::try_from(bytes).ok()?) } else { (word >= bytes).then_some(0) };
        let offset = if known.is_some() { offset } else { offset.checked_add(word)? };
        Some(Self { input, address: address.checked_add(word)?, buffer: raw_view.shadow.buffer.clone(), offset, known,
            binding: Some((binding, None)), shadow: Some(raw_view.shadow.clone()), mapped: None,
            constant: None, raw_view: Some(raw_view), view_bytes: bytes })
    }

    fn resolve_backing(
        list: &HostList, input: RawSelectorInput, heap: &crate::descriptor::Heap,
        slot: Option<u32>, handle: u64, view: &View,
    ) -> Option<Self> {
        let binding = TableRecord::retain(heap, handle, view)?;
        let (base, bytes) = if input.constant {
            let View::Constant(base, size) = *view else { return None };
            (base, u64::from(size))
        } else {
            crate::descriptor::host::buffer_range(view)?
        };
        let query = input.queries_raw_view_bytes();
        let word = if query { 0 } else { u64::from(input.byte_offset) };
        if !word.is_multiple_of(4) { return None }
        let zero = word.checked_add(4)? > bytes;
        let structured = if query || zero {
            // A bounded raw descriptor determines its length and returns zero out of bounds.
            // Root descriptors and CBVs have different bounds contracts.
            use xorcist_shader::emit::bindless::HeapReadKind;
            let raw = crate::descriptor::host::matches_bindless_table_entry(view, HeapReadKind::Raw);
            let structured = crate::descriptor::host::structured_srv_for_raw_twin(view);
            if input.constant || bytes < 4 || !bytes.is_multiple_of(4) || !(raw || structured) { return None }
            structured
        } else {
            false
        };
        let known = if query { Some(u32::try_from(bytes).ok()?) } else { zero.then_some(0) };
        let address = base.checked_add(word)?;
        let read_address = if known.is_some() { base } else { address };
        let (buffer, offset, shadow, mapped) = if crate::gpu_va::is_mapped_domain(read_address) {
            let (target, offset) = crate::gpu_va::resolve(read_address, 4)?;
            (target.buffer()?.clone(), offset, None, Some(GpuRead { target, offset, bytes: 4 }))
        } else {
            let shadow = if input.constant { crate::shadow::find(base, bytes)? }
                else { crate::descriptor::host::buffer_copy(view)?.0 };
            if shadow.left(read_address) < 4 || shadow.offset_in(read_address).is_none() {
                return None;
            }
            if known.is_none() { list.check_stencil_snapshot_read(read_address, &shadow); }
            (shadow.buffer.clone(), shadow.offset(read_address), Some(shadow), None)
        };
        // SAFETY: this is the live resource just resolved from the view.
        let desc = unsafe { buffer.GetDesc() };
        // The proven shaders use the descriptor's byte offset directly.
        // A raw twin with a rounded-down base needs a different proof.
        let native_base = offset.checked_sub(if known.is_some() { 0 } else { word })?;
        if structured && !crate::descriptor::host::structured_srv_has_exact_raw_window(view, native_base, desc.Width) {
            return None;
        }
        if slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &buffer, !input.constant)) || !offset.is_multiple_of(4)
            || !native_base.is_multiple_of(if input.constant { 256 } else { 16 })
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset.checked_add(4)? > desc.Width
        {
            tracing::debug!(target: "xorcist_gpu::htile_binding", ?input, ?slot, native_base, offset, width = desc.Width,
                "dependent selector does not match the retained buffer binding");
            return None;
        }
        // A retained window can only extend within this one native backing.
        // The exact single-word path above also supports partially covered views.
        let view_bytes = shadow.as_ref().filter(|shadow| shadow.offset_in(base).is_some()
            && shadow.left(base) >= bytes && native_base.checked_add(bytes).is_some_and(|end| end <= desc.Width))
            .map_or(0, |_| bytes);
        Some(Self { input, address, buffer, offset, known, binding: Some((binding, slot)), shadow, mapped,
            constant: None, raw_view: None, view_bytes })
    }

    pub(crate) fn validate(&self) {
        self.validate_backing();
        if self.binding.as_ref().is_some_and(|(binding, slot)| {
            slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &self.buffer, !self.input.constant))
        }) {
            crate::host::fail(format_args!("bindless selector raw slot changed at {:#x}", self.address));
        }
    }

    fn validate_backing(&self) {
        if self.binding.as_ref().is_some_and(|(binding, _)| {
            binding.static_stamp().is_none_or(|(handle, stamp)| crate::descriptor::record_at(handle) != Some(stamp))
        }) || self.shadow.as_ref().is_some_and(|shadow| !shadow.current_private_backing() || shadow.is_taken_over())
        {
            crate::host::fail(format_args!("bindless selector backing changed at {:#x}", self.address));
        }
    }

    fn word(&self) -> Option<SelectorWord> {
        let binding = &self.binding.as_ref()?.0;
        Some(SelectorWord {
            address: self.address, offset: self.offset, buffer: self.buffer.as_raw() as usize,
            known: self.known, heap: binding.heap_address(), stamp: binding.static_stamp()?,
        })
    }

    fn cpu_copy(&self) -> Option<&ConstantBytes> {
        self.constant.as_ref()?.cpu_copy.as_deref()
    }

    fn cpu_value(&self) -> Option<u32> {
        let Some(copy) = self.cpu_copy() else { return self.known };
        Some(copy.word(self.input.byte_offset).unwrap_or_else(||
            crate::host::fail(format_args!("bindless selector CBV was not refreshed before its checkpoint"))))
    }

    fn window(&self) -> Option<(WindowKey, u64)> {
        if self.known.is_some() || self.cpu_copy().is_some() || self.mapped.is_some()
            || !(self.constant.is_some() || self.shadow.as_ref().is_some_and(|shadow| !shadow.in_place() && !shadow.paged()))
        {
            return None;
        }
        // Copy extra bytes only from a private native backing, wholly inside
        // the pinned view. In-place ranges need a separate physical proof.
        let word = self.word()?;
        let at = u64::from(self.input.byte_offset);
        let base = at / WINDOW_BYTES * WINDOW_BYTES;
        let bytes = self.view_bytes.checked_sub(base)?.min(WINDOW_BYTES) / 4 * 4;
        if at - base + 4 > bytes { return None }
        let start = word.offset.checked_sub(at - base)?;
        Some((WindowKey { heap: word.heap, stamp: word.stamp, buffer: word.buffer, start }, bytes))
    }
}

/// A sampling phase writes to its own destination. It can leave each
/// backing in COPY_SOURCE for all its reads, including distinct overlays of
/// the same native buffer. Upload sources remain in GENERIC_READ.
fn begin_source_copies<'a>(
    enhanced: &ID3D12GraphicsCommandList7, sources: impl Iterator<Item = &'a Source>,
) -> Vec<&'a ID3D12Resource> {
    let mut seen = HashSet::new();
    let mut transitioned = Vec::new();
    for source in sources {
        if source.known.is_none() && source.cpu_copy().is_none()
            && seen.insert(source.buffer.as_raw() as usize)
        {
            // SAFETY: the retained buffer is in COMMON at this copy phase.
            unsafe { crate::list::native_copy_barrier(enhanced, &source.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false) };
            transitioned.push(&source.buffer);
        }
    }
    transitioned
}

fn end_source_copies(enhanced: &ID3D12GraphicsCommandList7, transitioned: Vec<&ID3D12Resource>) {
    for buffer in transitioned {
        // SAFETY: this is the matching end of the COPY_SOURCE access.
        unsafe { crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true) };
    }
}

struct SnapshotInputs {
    sources: Vec<Source>,
    descriptors: Vec<(u64, [u32; 3])>,
}

pub(crate) struct Snapshot {
    inputs: Arc<SnapshotInputs>,
    domains: Vec<(Source, usize)>,
    readback: std::sync::Mutex<SnapshotReadback>,
    readback_words: Vec<usize>,
    windows: Vec<(WindowKey, usize, usize)>,
    chain: Option<(chains::Batch, u64)>,
    submission: AtomicU64,
    queue: AtomicUsize,
    mappings: std::sync::Mutex<Vec<Option<(u64, u64)>>>,
    words: std::sync::Mutex<Option<Flight>>,
    #[cfg(test)]
    observations: std::sync::Mutex<Vec<(u64, u32)>>,
}

#[derive(Clone, Copy)]
enum SnapshotUse { Recording, Helper }

enum SnapshotReadback {
    // The guest can execute the same saved prefix again.
    Recording(Option<Arc<crate::texback::ReadBack>>),
    // A continuation creates each helper for one checked Direct submission.
    Helper { buffer: Option<Arc<crate::texback::ReadBack>>, issued: bool, #[cfg(feature = "diagnostics")] offset: u64 },
    Recycled,
}

impl SnapshotReadback {
    fn readback(&self) -> Option<&crate::texback::ReadBack> {
        match self {
            Self::Recording(buffer) | Self::Helper { buffer, .. } => buffer.as_deref(),
            Self::Recycled => crate::host::fail(format_args!("the selector helper's readback has already been recycled")),
        }
    }
}

fn recycle_completed_readback(readback: crate::texback::ReadBack) {
    crate::timeline::point("recycled one-use selector readback", readback.capacity());
    readback.recycle();
}

#[derive(Clone)]
struct FlightWords {
    submission: u64,
    values: Vec<u32>,
    mappings: Vec<Option<(u64, u64)>>,
}

type Windows = HashMap<WindowKey, Box<[u32]>>;

struct Flight {
    words: FlightWords,
    windows: Windows,
    domains: HashMap<(SelectorWord, u64), Box<[u32]>>,
}

fn verify_domains() -> bool {
    cfg!(feature = "diagnostics") && crate::asked_for!("XORCIST_SEGMENT_RANGES")
}

/// Stamped observations retained by native submission. The lookup indexes
/// are needed only while building the continuation, not to validate it.
#[derive(Clone)]
pub(crate) struct ProofRounds(Vec<(Arc<SnapshotInputs>, Arc<FlightWords>)>);

pub(crate) struct Proof {
    pub(crate) rounds: ProofRounds,
    domains: HashMap<(SelectorWord, u64), Box<[u32]>>,
    by_input: HashMap<RawSelectorInput, u32>,
    by_word: HashMap<SelectorWord, u32>,
    windows: Windows,
    chain_words: HashMap<SelectorWord, u32>,
    conditional_words: HashMap<SelectorWord, Option<u32>>,
    #[cfg(feature = "diagnostics")]
    conditional_jobs: usize,
    #[cfg(feature = "diagnostics")]
    conditional_consumed: usize,
    #[cfg(feature = "diagnostics")]
    helper_submissions: usize,
    #[cfg(feature = "diagnostics")]
    helper_readbacks: usize,
    #[cfg(feature = "diagnostics")]
    elided_submissions: usize,
    #[cfg(feature = "diagnostics")]
    elided_readbacks: usize,
}

impl ProofRounds {
    fn samples(&self) -> impl Iterator<Item = (&Source, u32)> {
        self.0.iter().flat_map(|(snapshot, words)| snapshot.sources.iter().zip(words.values.iter().copied()))
    }

    /// Guest-visible observations are comparable even when a different native
    /// heap slot or readback pack supplies them. The lease digest separately
    /// identifies the actual captured versions within this process.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn execution_digests(&self) -> (blake3::Hash, blake3::Hash) {
        let mut observations: Vec<_> = self.samples().map(|(source, value)| {
            (source.address, source.view_bytes, source.input.byte_offset, source.input.constant, value)
        }).collect();
        observations.sort_unstable();
        observations.dedup();
        let mut logical = blake3::Hasher::new();
        for (address, bytes, offset, constant, value) in observations {
            logical.update(&address.to_le_bytes());
            logical.update(&bytes.to_le_bytes());
            logical.update(&offset.to_le_bytes());
            logical.update(&[u8::from(constant)]);
            logical.update(&value.to_le_bytes());
        }
        let mut leases = blake3::Hasher::new();
        for (inputs, words) in &self.0 {
            for &(handle, stamp) in &inputs.descriptors {
                leases.update(&[0]);
                leases.update(&handle.to_le_bytes());
                for word in stamp { leases.update(&word.to_le_bytes()); }
            }
            for (source, &mapping) in inputs.sources.iter().zip(&words.mappings) {
                leases.update(&[1]);
                leases.update(&source.address.to_le_bytes());
                leases.update(&source.offset.to_le_bytes());
                let stamp = source.binding.as_ref().and_then(|(record, _)| record.static_stamp());
                leases.update(&[u8::from(stamp.is_some()), u8::from(mapping.is_some())]);
                if let Some((handle, stamp)) = stamp {
                    leases.update(&handle.to_le_bytes());
                    for word in stamp { leases.update(&word.to_le_bytes()); }
                }
                if let Some((generation, backing)) = mapping {
                    leases.update(&generation.to_le_bytes());
                    leases.update(&backing.to_le_bytes());
                }
            }
        }
        (logical.finalize(), leases.finalize())
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report_sparse_miss(&self, index: u32) {
        // The snapshot already exists and has passed GPU verification.
        // Show matching selector words and their neighbours without a second
        // readback or a retained copy of the full guest buffer.
        let matches = self.samples().filter(|(source, value)| {
            !source.input.constant && !source.input.queries_raw_view_bytes()
                && (*value == index || *value & 0x00ff_ffff == index)
        });
        for (source, value) in matches.take(8) {
            let neighbours: Vec<_> = self.samples().filter_map(|(peer, bits)| {
                (peer.buffer == source.buffer && peer.address.abs_diff(source.address) <= 64
                    && !peer.input.queries_raw_view_bytes())
                    .then_some((peer.input.byte_offset, bits))
            }).take(24).collect();
            let mut cpu = [0; 4];
            let cpu_word = crate::host::read_into(source.address as *const u8, &mut cpu)
                .then(|| u32::from_le_bytes(cpu));
            let binding = source.binding.as_ref().and_then(|(record, _)| record.static_stamp());
            let shadow = source.shadow.as_ref().map(|shadow| shadow.id());
            tracing::warn!(index, ?source.input, address = format_args!("{:#x}", source.address),
                word = format_args!("{value:#010x}"), ?neighbours, ?cpu_word, ?binding, ?shadow,
                "ordered selector at sparse texture miss");
        }
    }

    pub(crate) fn validate(&self) {
        let _span = crate::timeline::span("selector.validate");
        for (snapshot, words) in &self.0 {
            if snapshot.descriptors.iter().any(|&(handle, stamp)| crate::descriptor::record_at(handle) != Some(stamp)) {
                crate::host::fail(format_args!("mesh table changed after selector submission {}", words.submission));
            }
            for (source, mapping) in snapshot.sources.iter().zip(&words.mappings) {
                source.validate_backing();
                if let Some(read) = &source.mapped
                    && read.target.generation_at(read.offset).map(|g| (g.mapping, g.backing)) != *mapping
                {
                    crate::host::fail(format_args!("mesh selector mapping changed after submission {}", words.submission));
                }
            }
        }
    }
}

impl Proof {
    fn from_flight(inputs: Arc<SnapshotInputs>, flight: Flight) -> Self {
        let mut proof = Self { rounds: ProofRounds(Vec::new()), by_input: HashMap::new(), by_word: HashMap::new(),
            windows: Windows::new(), chain_words: HashMap::new(), domains: HashMap::new(),
            conditional_words: Default::default(),
            #[cfg(feature = "diagnostics")]
            conditional_jobs: 0,
            #[cfg(feature = "diagnostics")]
            conditional_consumed: 0,
            #[cfg(feature = "diagnostics")]
            helper_submissions: 0,
            #[cfg(feature = "diagnostics")]
            helper_readbacks: 0,
            #[cfg(feature = "diagnostics")]
            elided_submissions: 0,
            #[cfg(feature = "diagnostics")]
            elided_readbacks: 0,
        };
        proof.append_flight(inputs, flight);
        proof
    }

    fn append_flight(&mut self, inputs: Arc<SnapshotInputs>, flight: Flight) {
        self.windows.extend(flight.windows);
        self.domains.extend(flight.domains);
        self.append_words(inputs, flight.words);
    }

    fn append_words(&mut self, inputs: Arc<SnapshotInputs>, words: FlightWords) {
        self.by_input.reserve(words.values.len());
        self.by_word.reserve(words.values.len());
        for (source, &value) in inputs.sources.iter().zip(&words.values) {
            #[cfg(feature = "diagnostics")]
            if verify_domains() && let Some(early) = self.domain_word(source) && early != value {
                crate::host::fail(format_args!("segment selector changed at {:#x} between prefix and helper", source.address));
            }
            self.by_input.entry(source.input).or_insert(value);
            if let Some(word) = source.word() { self.by_word.entry(word).or_insert(value); }
        }
        self.rounds.0.push((inputs, Arc::new(words)));
    }

    fn record_chain_word(&mut self, key: Option<SelectorWord>, value: u32, conditional: bool) {
        let Some(key) = key else { return };
        if conditional {
            self.conditional_words.entry(key).and_modify(|previous| {
                if *previous != Some(value) { *previous = None; }
            }).or_insert(Some(value));
            return;
        }
        let previous = self.chain_words.insert(key, value);
        if previous.is_some_and(|previous| previous != value) {
            crate::host::fail(format_args!("RAW selector program backing changed within a Draw"));
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn mixed_timeline(&self) -> [usize; 6] {
        [self.conditional_jobs, self.conditional_consumed, self.helper_submissions, self.helper_readbacks,
            self.elided_submissions, self.elided_readbacks]
    }

    fn domain_word(&self, source: &Source) -> Option<u32> {
        if self.domains.is_empty() || source.known.is_some() || source.mapped.is_some()
            || source.input.constant || !source.input.byte_offset.is_multiple_of(4) { return None }
        let mut key = source.word()?;
        let offset = source.input.byte_offset;
        key.address = key.address.checked_sub(u64::from(offset))?;
        key.offset = key.offset.checked_sub(u64::from(offset))?;
        self.domains.get(&(key, source.view_bytes))?.get((offset / 4) as usize).copied()
    }

    fn resolve_prepared(&mut self, sources: Vec<Source>) -> Vec<Source> {
        // Extents and out-of-view zeroes come from pinned descriptors.
        // Private upload CBVs already have the exact bytes supplied by the
        // retired prefix. Mapped sources still need native generation checks.
        let mut deferred = Vec::new();
        let mut ready = Vec::new();
        let mut values = Vec::new();
        let mut reused = 0;
        let mut chained = 0;
        for source in sources {
            let word = source.mapped.is_none().then(|| source.word()).flatten();
            let chain = word.and_then(|word| self.chain_words.get(&word).copied());
            chained += usize::from(chain.is_some());
            let value = source.mapped.is_none().then(|| source.cpu_value()).flatten().or(chain).or_else(|| {
                let (window, _) = source.window()?;
                let i = usize::try_from((source.offset - window.start) / 4).ok()?;
                let value = *self.windows.get(&window)?.get(i)?;
                reused += 1;
                Some(value)
            }).or_else(|| {
                let value = self.conditional_words.get(&word?).copied().flatten()?;
                #[cfg(feature = "diagnostics")]
                { self.conditional_consumed += 1; }
                Some(value)
            });
            let value = value.or_else(|| (!verify_domains()).then(|| self.domain_word(&source)).flatten());
            if let Some(value) = value {
                // A window match provides bytes, not a licence to reuse a
                // descriptor. Validate the newly resolved source and add it
                // to the normal consumed-word and GPU guard checks.
                source.validate();
                ready.push(source);
                values.push(value);
            } else {
                deferred.push(source);
            }
        }
        if reused != 0 {
            tracing::debug!(target: "xorcist_gpu::htile_binding", reused, remaining = deferred.len(), "reused retired selector window");
        }
        if chained != 0 {
            tracing::debug!(target: "xorcist_gpu::htile_binding", chained, remaining = deferred.len(), "consumed fused GPU selector words");
        }
        if !values.is_empty() {
            let words = FlightWords { submission: self.submission(), mappings: vec![None; values.len()], values };
            self.append_words(Arc::new(SnapshotInputs { sources: ready, descriptors: Vec::new() }), words);
        }
        deferred
    }

    pub(crate) fn submission(&self) -> u64 {
        self.rounds.0[0].1.submission
    }

    pub(crate) fn observed(&self, input: RawSelectorInput) -> Option<u32> {
        self.by_input.get(&input).copied()
    }

    pub(crate) fn resolve(&self, source: &Source) -> Option<u32> {
        self.by_word.get(&source.word()?).copied()
    }

    pub(crate) fn constant(&self, stamp: (u64, [u32; 3])) -> Option<Arc<BoundConstant>> {
        self.rounds.samples().find_map(|(source, _)| source.constant.as_ref()
            .filter(|constant| constant.stamp == stamp).cloned())
    }

    pub(crate) fn raw_view(&self, stamp: (u64, [u32; 3])) -> Option<Arc<BoundRawView>> {
        self.rounds.samples().find_map(|(source, _)| source.raw_view.as_ref()
            .filter(|view| view.stamp == stamp).cloned())
    }

    pub(crate) fn consumed_by(&self, sources: &[Source]) -> bool {
        let consumed: HashSet<_> = sources.iter().filter_map(Source::word).collect();
        self.rounds.samples().all(|(sample, _)| sample.word().is_some_and(|key| consumed.contains(&key)))
    }
}

/// Original stage data for the archived dependent selector expressions.
/// A rebased slot can expire at the prefix fence, so keep its guest handle.
pub(crate) struct SelectorStage {
    pub(crate) user: Vec<u32>,
    pub(crate) plan: Arc<xorcist_shader::emit::bindless::HeapPlan>,
    pub(crate) rebased: Vec<(u32, u64)>,
    pub(crate) constants: std::collections::BTreeMap<u32, Arc<BoundConstant>>,
    pub(crate) raw_views: std::collections::BTreeMap<u32, Arc<BoundRawView>>,
    pub(crate) gpu_conditions: bool,
}

impl SelectorStage {
    #[cfg(test)]
    fn pending(&self, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>) -> Option<Vec<RawSelectorInput>> {
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        for read in self.plan.reads() {
            for input in read.pending_selectors(&self.user, self.gpu_conditions, &mut fetch)? {
                if seen.insert(input) { pending.push(input) }
            }
        }
        Some(pending)
    }

    fn source(&self, list: &HostList, heap: &crate::descriptor::Heap, descriptors: &[(u64, [u32; 3])], input: RawSelectorInput) -> Option<Source> {
        let host = heap.host()?;
        let native = host.read_slot(input.descriptor_index, !input.constant)?;
        let (handle, slot) = if native < host.count() {
            (heap.handle(native)?, Some(native))
        } else {
            let Some(handle) = self.rebased.iter().find_map(|&(at, handle)| (at == native).then_some(handle)) else {
                tracing::debug!(target: "xorcist_gpu::htile_binding", native, ?input,
                    "dependent selector has no retained table entry");
                return None;
            };
            // Only reuse a rebased view proved by the prefix's table records.
            if !descriptors.iter().any(|&(at, stamp)| {
                at == handle && crate::descriptor::record_at(handle) == Some(stamp)
            }) {
                tracing::debug!(target: "xorcist_gpu::htile_binding", native, handle, ?input,
                    "dependent selector table entry no longer matches the prefix stamp");
                return None;
            }
            (handle, None)
        };
        let view = crate::descriptor::view(handle)?;
        if !input.constant && let Some(raw_view) = self.raw_views.get(&native) {
            return Source::resolve_raw_view(input, heap, handle, &view, raw_view.clone());
        }
        if input.constant && slot.is_none()
            && matches!(view, View::Constant(address, _) if !crate::gpu_va::is_mapped_domain(address))
        {
            return Source::resolve_constant(input, heap, None, handle, &view, self.constants.get(&native)?.clone());
        }
        // A recycled dynamic slot supplies no evidence. Sample its stamped
        // guest view's GPU backing, then require the rebuilt raw slot to
        // resolve to this same descriptor and byte in the original Draw.
        let source = Source::resolve_backing(list, input, heap, slot, handle, &view);
        if source.is_none() {
            tracing::debug!(target: "xorcist_gpu::htile_binding", native, handle, ?input, ?view,
                "dependent selector backing could not be retained");
        }
        source
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn profile_mode() -> Option<bool> {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XORCIST_PROTECTED_PROFILE").as_deref() {
        Ok("serial") => Some(true),
        Ok("checked") => Some(false),
        _ => None,
    })
}

/// A dependency level is local to one invocation. Another invocation can
/// use identical numeric slots with a different heap or a different producer.
pub(crate) struct ChainJob<'a> {
    stages: &'a [SelectorStage],
    heap: Option<&'a crate::descriptor::Heap>,
    proof: &'a mut Proof,
    reads: Vec<(&'a SelectorStage, &'a xorcist_shader::emit::bindless::HeapRead)>,
    max_rounds: usize,
}

impl<'a> ChainJob<'a> {
    pub(crate) fn new(proof: &'a mut Proof, stages: &'a [SelectorStage], heap: Option<&'a crate::descriptor::Heap>) -> Self {
        let max_rounds = if stages.iter().all(|stage| stage.gpu_conditions) {
            stages.iter().flat_map(|stage| stage.plan.reads()).map(|read| read.selector_rounds(true)).max().unwrap_or(0) + 1
        } else {
            3
        };
        let reads = stages.iter().flat_map(|stage| stage.plan.reads().iter().map(move |read| (stage, read))).collect();
        Self { stages, heap, proof, reads, max_rounds }
    }

    fn pending(&mut self, level: usize) -> Option<Vec<(&'a SelectorStage, RawSelectorInput)>> {
        let _span = crate::timeline::span("selector.pending");
        let proof = &self.proof;
        let reads = &mut self.reads;
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        let mut unfinished = 0;
        for i in 0..reads.len() {
            let (stage, read) = reads[i];
            let mut missing = false;
            let needed = read.pending_selectors(&stage.user, stage.gpu_conditions, |input| {
                let observed = proof.observed(input);
                missing |= observed.is_none();
                observed
            })?;
            if missing {
                reads[unfinished] = (stage, read);
                unfinished += 1;
            }
            for input in needed {
                if seen.insert(input) { pending.push((stage, input)) }
            }
        }
        reads.truncate(unfinished);
        if !pending.is_empty() && level >= self.max_rounds {
            tracing::debug!(target: "xorcist_gpu::htile_binding", max_rounds = self.max_rounds, count = pending.len(),
                "bindless selector dependencies exceeded the proven round count");
            return None;
        }
        Some(pending)
    }
}

/// All words at this level were requested from completed proofs. Pack
/// neighbouring independent requests into one private list. The original
/// graphics Executes, CPU publications and queue markers never enter here.
fn resolve_chains(
    host: &crate::host::Host, guest: Option<usize>, jobs: &mut [ChainJob<'_>], batch_words: usize,
    mut source: impl FnMut(usize, &HostList, &SelectorStage, &ChainJob<'_>, RawSelectorInput) -> Option<Source>,
) -> Option<()> {
    let mut helpers: Vec<HostList> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let serial = profile_mode() == Some(true);
    #[cfg(not(feature = "diagnostics"))]
    let serial = false;
    let limit = if serial { 1 } else { 4 };
    for level in 1.. {
        let pending = jobs.iter_mut().map(|job| job.pending(level)).collect::<Option<Vec<_>>>()?;
        let mut batches = pending.iter().enumerate().flat_map(|(i, inputs)|
            inputs.chunks(batch_words).map(move |chunk| (i, chunk))).peekable();
        if batches.peek().is_none() {
            for list in helpers { crate::list::recycle_direct_helper(list); }
            return Some(());
        }
        while batches.peek().is_some() {
            let mut snapshots = Vec::new();
            let mut lists = Vec::new();
            // Keep the original cap on submitted source words. Never fuse
            // two chunks of the same proof into a single list.
            let mut budget = batch_words.checked_mul(limit)?;
            while let Some(&(_, first)) = batches.peek() {
                if first.len() > budget || lists.len() == limit { break }
                let mut span = crate::timeline::span("selector.reset-helper");
                let list = if let Some(list) = helpers.pop() {
                    list.reset();
                    list
                } else {
                    crate::list::direct_helper(host).ok()?
                };
                let mut layouts = Vec::new();
                let mut total = 0u64;
                let mut retained = ProofRounds(Vec::new());
                let mut last = None;
                let mut remaining = batch_words;
                while let Some(&(i, batch)) = batches.peek() {
                    if last == Some(i) || batch.len() > remaining || batch.len() > budget { break }
                    batches.next();
                    last = Some(i);
                    remaining -= batch.len();
                    budget -= batch.len();
                    let job = &mut jobs[i];
                    job.proof.rounds.validate();
                    span.next("selector.resolve-sources");
                    let sources = batch.iter().map(|&(stage, input)| {
                        let resolved = source(i, &list, stage, job, input);
                        if resolved.is_none() {
                            tracing::debug!(target: "xorcist_gpu::htile_binding", ?input, level,
                                "could not retain a dependent bindless selector source");
                        }
                        resolved
                    }).collect::<Option<Vec<_>>>()?;
                    let proof = &mut *job.proof;
                    #[cfg(feature = "diagnostics")]
                    let consumed = proof.conditional_consumed;
                    let sources = proof.resolve_prepared(sources);
                    #[cfg(feature = "diagnostics")]
                    if verify_domains() && !sources.is_empty() {
                        let covered = sources.iter().filter(|s| proof.domain_word(s).is_some()).count();
                        tracing::info!(target: "xorcist_gpu::segment", prefix = proof.submission(), level,
                            words = sources.len(), covered, "checked selector domain");
                    }
                    if sources.is_empty() {
                        #[cfg(feature = "diagnostics")]
                        if proof.conditional_consumed != consumed {
                            proof.elided_readbacks += 1;
                            proof.elided_submissions += 1;
                        }
                        continue;
                    }
                    let chain = job.heap.and_then(|heap| chains::Batch::plan(&list, heap,
                        &proof.rounds.0[0].0.descriptors, Some(proof), job.stages, &sources));
                    let layout = Snapshot::layout(sources, chain, Vec::new())?;
                    retained.0.extend(proof.rounds.0.iter().cloned());
                    let at = total;
                    total = total.checked_add(layout.bytes)?;
                    layouts.push((i, at, layout));
                }
                if layouts.is_empty() {
                    list.close();
                    helpers.push(list);
                    continue;
                }
                span.next("selector.record-snapshot");
                let shared = Snapshot::storage(&list, total)?;
                for (i, at, layout) in layouts {
                    let buffer = if layout.bytes == 0 { None } else { shared.clone() };
                    #[cfg(feature = "diagnostics")]
                    if buffer.is_some() && at == 0 { jobs[i].proof.helper_readbacks += 1; }
                    let snapshot = Snapshot::record_layout(&list, layout, Vec::new(), SnapshotUse::Helper, buffer, at)?;
                    snapshots.push((i, snapshot));
                }
                list.retain_mesh_proof(retained, Vec::new());
                span.next("selector.close-helper");
                list.close();
                lists.push(list);
            }
            if !lists.is_empty() {
                #[cfg(feature = "diagnostics")]
                {
                    jobs[snapshots[0].0].proof.helper_submissions += 1;
                    if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
                        counts::HELPER_GROUPS.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let mut span = crate::timeline::span("selector.submit-helper");
                helpers.extend(host.execute_checked_direct(lists, guest));
                span.next("selector.extend-proof");
                for (i, snapshot) in snapshots {
                    let proof = &mut *jobs[i].proof;
                    let (inputs, words) = snapshot.take_flight()?;
                    proof.append_flight(inputs, words);
                    snapshot.collect_chains(proof);
                }
            }
        }
    }
    unreachable!()
}

pub(crate) fn resolve_mesh_packet(host: &crate::host::Host, guest: usize, jobs: &mut [ChainJob<'_>]) -> Option<()> {
    resolve_chains(host, Some(guest), jobs, CONTINUATION_BATCH_WORDS,
        |_, list, stage, job, input| stage.source(list, job.heap?, &job.proof.rounds.0[0].0.descriptors, input))
}

pub(crate) fn resolve_mesh_chain(
    host: &crate::host::Host, guest: usize, proof: &mut Proof, stages: &[SelectorStage], heap: &crate::descriptor::Heap,
) -> Option<()> {
    resolve_mesh_packet(host, guest, &mut [ChainJob::new(proof, stages, Some(heap))])
}

const COMPARE: &str = r#"
ByteAddressBuffer observed : register(t0);
ByteAddressBuffer expected : register(t1);
RWByteAddressBuffer predicate : register(u0);
cbuffer Count : register(b0) { uint words; }
[RootSignature("SRV(t0), SRV(t1), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(64,1,1)]
void main(uint3 lane : SV_DispatchThreadID) {
    if (lane.x >= words) return;
    uint2 check = expected.Load2(8 + lane.x * 8);
    if (observed.Load(check.x) != check.y) {
        uint previous;
        predicate.InterlockedOr(0, 1, previous);
    }
}
"#;

struct ComparePipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn compare_pipeline(host: &crate::host::Host) -> Option<&'static ComparePipeline> {
    static PIPELINE: std::sync::OnceLock<Option<ComparePipeline>> = std::sync::OnceLock::new();
    PIPELINE.get_or_init(|| {
        let code = crate::hlsl::compile_compute("mesh selector match", COMPARE).ok()?;
        selector_pipeline(host, &code)
    }).as_ref()
}

fn selector_pipeline(host: &crate::host::Host, code: &[u8]) -> Option<ComparePipeline> {
    // SAFETY: the shader carries its root signature. Both inputs live
    // through synchronous pipeline creation.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, code).ok()?;
        let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        }).ok()?;
        Some(ComparePipeline { root, pso })
    }
}

/// GPU comparison in the resumed list. Predication applies only to the
/// original draw. No command released from its queue turn can overtake it.
pub(crate) struct Guard {
    predicate: ID3D12Resource,
    actual: ID3D12Resource,
    result: crate::texback::ReadBack,
    sparse_check: std::cell::Cell<bool>,
    #[cfg(feature = "diagnostics")]
    argument_bytes: std::cell::Cell<usize>,
    resident_tables: std::cell::RefCell<Vec<Arc<crate::host::sparse_resident::Table>>>,
    resident_views: std::cell::RefCell<Vec<crate::host::sparse_resident::View>>,
    #[cfg(feature = "diagnostics")]
    provenance: std::cell::RefCell<Option<SparseProvenance>>,
    #[cfg(feature = "diagnostics")]
    residency: Option<std::cell::RefCell<residency::Capture>>,
}

#[cfg(feature = "diagnostics")]
pub(crate) struct SparseUse {
    pub(crate) index: u32,
    pub(crate) kind: u8,
    pub(crate) native_slot: u32,
    pub(crate) native_format: u32,
    pub(crate) stamp: [u32; 3],
    pub(crate) texture: Option<u64>,
}

#[cfg(feature = "diagnostics")]
struct SparseProvenance {
    generation: u32,
    rows: Vec<SparseUse>,
    buffer: ID3D12Resource,
    readback: crate::texback::ReadBack,
}

#[cfg(feature = "diagnostics")]
pub(crate) fn observes_sparse_pipeline(name: &str) -> bool {
    static FILTER: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    FILTER.get_or_init(|| {
        if !xorcist_shader::emit::sparse_provenance_on() { return None; }
        let value = std::env::var("XORCIST_SPARSE_PROVENANCE").ok()?;
        if value == "1" { return Some(Vec::new()); }
        let hashes: Vec<_> = value.split(',').map(str::trim)
            .filter(|hash| hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase).collect();
        (!hashes.is_empty()).then_some(hashes)
    }).as_ref().is_some_and(|filter| filter.is_empty() || filter.iter().any(|hash| name.contains(hash)))
}

impl Guard {
    pub(crate) fn record(list: &HostList, proof: &Proof) -> Option<Self> {
        Self::record_after(list, proof, None)
    }

    /// The preceding list has closed its predicate and sparse UAV scopes.
    /// Include their zero checks in this list's ordinary GPU comparison.
    /// A failed comparison propagates through the entire ordered packet,
    /// while each original status remains available for FIFO attribution.
    pub(crate) fn record_after(list: &HostList, proof: &Proof, previous: Option<&Guard>) -> Option<Self> {
        use crate::list::native_copy_barrier;
        let host = crate::host::host()?;
        let pipeline = compare_pipeline(host)?;
        let enhanced = list.list7()?;
        // The stamped descriptor determines any known extent and out-of-view
        // zero. The guard rereads only words that depend on GPU contents.
        let mut samples: Vec<_> = proof.rounds.samples().filter(|(source, _)| source.known.is_none()).collect();
        samples.sort_unstable_by_key(|(source, _)| (source.buffer.as_raw() as usize, source.offset));
        let mut status = Vec::new();
        if let Some(previous) = previous {
            status.push((previous.predicate.clone(), 8u64));
            if previous.sparse_check.get() {
                #[cfg(feature = "diagnostics")]
                let sparse = previous.provenance.borrow().as_ref()
                    .map_or_else(|| previous.actual.clone(), |trace| trace.buffer.clone());
                #[cfg(not(feature = "diagnostics"))]
                let sparse = previous.actual.clone();
                status.push((sparse, 4));
            }
        }
        let words = u32::try_from(samples.len()).ok()?
            .checked_add(status.iter().map(|(_, size)| (*size / 4) as u32).sum())?;
        let groups = words.div_ceil(64);
        if groups > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION { return None }
        let mut spans: Vec<(&Source, u64, u64)> = Vec::new();
        let mut checks = Vec::with_capacity(samples.len() + 1);
        checks.push([0u32, 0]);
        let mut bytes = 0;
        for &(source, value) in &samples {
            // Merge adjacent words and small record gaps. The comparison
            // addresses only the requested DWORDs within those copies.
            if let Some((first, to, length)) = spans.last_mut()
                && first.buffer == source.buffer && source.offset - first.offset <= *length + 12
            {
                let offset = source.offset - first.offset;
                checks.push([u32::try_from(*to + offset).ok()?, value]);
                *length = (*length).max(offset.checked_add(4)?);
                bytes = to.checked_add(*length)?;
            } else {
                checks.push([u32::try_from(bytes).ok()?, value]);
                spans.push((source, bytes, 4));
                bytes = bytes.checked_add(4)?;
            }
        }
        let mut status_at = bytes;
        for (_, size) in &status {
            for _ in 0..size / 4 {
                checks.push([u32::try_from(bytes).ok()?, 0]);
                bytes = bytes.checked_add(4)?;
            }
        }
        // The global Direct scratch is reused in execution order. A successor
        // must not overwrite its predecessor's sparse flag while gathering
        // words, so it leases disjoint storage through the common fence.
        let (actual, predicate) = if previous.is_some() {
            (list.copy_scratch(bytes)?, list.copy_scratch(8)?)
        } else {
            list.selector_guard_scratch(bytes.max(4))?
        };
        let (expected, expected_at, cpu) = list.scratch_at(u64::from(words + 1) * 8)?;
        // The two argument samples share the existing predicate fence and
        // lease. The larger allocation is confined to the comparison run.
        let mut result_bytes = 12;
        if cfg!(feature = "diagnostics") && crate::asked_for!("XORCIST_SEGMENT_ARGUMENTS") {
            result_bytes += 40;
        }
        let result = list.native_direct_read_back(result_bytes)?;
        // SAFETY: the upload fits the records. Each copy is inside one
        // retained backing, and each check references its copied DWORD.
        unsafe {
            std::ptr::copy_nonoverlapping(checks.as_ptr(), cpu.cast(), checks.len());
            for &(source, _) in &samples {
                if let Some(read) = &source.mapped {
                    list.defer_native_read(read.clone());
                }
            }
            native_copy_barrier(enhanced, &actual, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            let transitioned = begin_source_copies(enhanced, samples.iter().map(|&(source, _)| source));
            for (source, to, length) in &spans {
                list.list.CopyBufferRegion(&actual, *to, &source.buffer, source.offset, *length);
                list.keep(&source.buffer);
            }
            end_source_copies(enhanced, transitioned);
            for (resource, size) in status {
                // SAFETY: record_result returned these exact ranges to COMMON.
                // All packet members execute on the same ordered Direct queue.
                native_copy_barrier(enhanced, &resource, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                list.list.CopyBufferRegion(&actual, status_at, &resource, 0, size);
                native_copy_barrier(enhanced, &resource, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                list.keep(&resource);
                status_at += size;
            }
            native_copy_barrier(enhanced, &actual, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            native_copy_barrier(enhanced, &predicate, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            list.list.CopyBufferRegion(&predicate, 0, &expected, expected_at, 8);
            native_copy_barrier(enhanced, &predicate, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            let sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
            let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
            crate::list::native_buffer_access(enhanced, &actual, sync, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false);
            crate::list::native_buffer_access(enhanced, &predicate, sync, access, false);
            list.list.SetPipelineState(&pipeline.pso);
            list.list.SetComputeRootSignature(&pipeline.root);
            list.list.SetComputeRootShaderResourceView(0, actual.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, expected.GetGPUVirtualAddress() + expected_at);
            list.list.SetComputeRootUnorderedAccessView(2, predicate.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(3, words, 0);
            list.list.Dispatch(groups.max(1), 1, 1);
            crate::list::native_buffer_access(enhanced, &actual, sync, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, true);
            crate::list::native_buffer_access(enhanced, &predicate, sync, access, true);
            crate::list::native_buffer_access(enhanced, &predicate, D3D12_BARRIER_SYNC_PREDICATION,
                D3D12_BARRIER_ACCESS_PREDICATION, false);
        }
        if words > BATCH_WORDS as u32 {
            tracing::debug!(target: "xorcist_gpu::htile_binding", words, bytes, copies = spans.len(),
                "recorded packed selector verification");
        }
        list.changed_something();
        Some(Self { predicate, actual, result, sparse_check: std::cell::Cell::new(false),
            #[cfg(feature = "diagnostics")]
            argument_bytes: Default::default(),
            resident_tables: Default::default(),
            resident_views: Default::default(),
            #[cfg(feature = "diagnostics")]
            provenance: Default::default(),
            #[cfg(feature = "diagnostics")]
            residency: residency::Capture::requested(),
        })
    }

    pub(crate) fn defer_resident_table(&self, table: Arc<crate::host::sparse_resident::Table>) {
        self.resident_tables.borrow_mut().push(table);
    }

    pub(crate) fn defer_resident_view(&self, view: crate::host::sparse_resident::View) {
        self.resident_views.borrow_mut().push(view);
    }

    pub(crate) fn publish_resident_tables(&self) {
        crate::host::sparse_resident::publish_views(self.resident_views.take());
        crate::host::sparse_resident::publish(self.resident_tables.take());
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn retain_sparse_provenance(&self, list: &HostList, generation: u32, rows: Vec<SparseUse>) -> Option<()> {
        let mut provenance = self.provenance.borrow_mut();
        if self.sparse_check.get() || provenance.is_some() || rows.is_empty() { return None; }
        let bytes = rows.len() as u64 * 4;
        *provenance = Some(SparseProvenance { generation, rows,
            buffer: list.copy_scratch(4 + bytes)?, readback: list.native_direct_read_back(bytes)?,
        });
        Some(())
    }

    pub(crate) fn sparse_check_address(&self, list: &HostList) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let provenance = self.provenance.borrow();
        #[cfg(feature = "diagnostics")]
        let target = provenance.as_ref().map(|trace| (&trace.buffer, 4 + trace.rows.len() as u64 * 4));
        #[cfg(feature = "diagnostics")]
        let (buffer, bytes) = target.unwrap_or((&self.actual, 4));
        #[cfg(not(feature = "diagnostics"))]
        let (buffer, bytes) = (&self.actual, 4);
        #[cfg(feature = "diagnostics")]
        let traced = target.is_some();
        #[cfg(not(feature = "diagnostics"))]
        let traced = false;
        if !self.sparse_check.get() {
            let enhanced = list.list7()?;
            let (zero, offset, cpu) = if traced {
                let (zero, cpu) = list.upload(crate::host::host()?, bytes)?;
                (zero, 0, cpu)
            } else {
                list.scratch_at(bytes)?
            };
            // SAFETY: both ranges cover the flag and any diagnostic rows.
            // The comparison has released its scratch before the draw uses it.
            unsafe {
                std::ptr::write_bytes(cpu, 0, bytes as usize);
                crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                list.list.CopyBufferRegion(buffer, 0, &zero, offset, bytes);
                crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                crate::list::native_buffer_access(enhanced, buffer, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, false);
            }
            self.sparse_check.set(true);
        }
        // SAFETY: the list retains the ordered scratch allocation.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    pub(crate) fn enable(&self, list: &HostList) {
        // SAFETY: the comparison published a naturally aligned 64-bit predicate.
        unsafe { list.list.SetPredication(&self.predicate, 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO) };
    }

    pub(crate) fn disable(&self, list: &HostList) {
        // SAFETY: predication belongs to this open list and this draw scope.
        unsafe { list.list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
    }

    pub(crate) fn record_result(&self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
            counts::GUARDS.fetch_add(1, Ordering::Relaxed);
            if self.sparse_check.get() {
                counts::SPARSE_STATUS.fetch_add(1, Ordering::Relaxed);
                if self.provenance.borrow().is_some() { counts::PROVENANCE.fetch_add(1, Ordering::Relaxed); }
            }
        }
        let enhanced = list.list7().expect("guard used enhanced barriers");
        // SAFETY: the predicate and its readback are both live. Predication
        // is disabled before copying so a failed match is also observable.
        unsafe {
            crate::list::native_buffer_access(enhanced, &self.predicate, D3D12_BARRIER_SYNC_PREDICATION,
                D3D12_BARRIER_ACCESS_PREDICATION, true);
            crate::list::native_copy_barrier(enhanced, &self.predicate, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            list.list.CopyBufferRegion(self.result.resource(), self.result.offset(), &self.predicate, 0, 8);
            crate::list::native_copy_barrier(enhanced, &self.predicate, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            if self.sparse_check.get() {
                #[cfg(feature = "diagnostics")]
                let provenance = self.provenance.borrow();
                #[cfg(feature = "diagnostics")]
                let buffer = provenance.as_ref().map_or(&self.actual, |trace| &trace.buffer);
                #[cfg(not(feature = "diagnostics"))]
                let buffer = &self.actual;
                crate::list::native_buffer_access(enhanced, buffer, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
                crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                list.list.CopyBufferRegion(self.result.resource(), self.result.offset() + 8, buffer, 0, 4);
                #[cfg(feature = "diagnostics")]
                if let Some(trace) = &*provenance {
                    list.list.CopyBufferRegion(trace.readback.resource(), trace.readback.offset(), buffer, 4, trace.rows.len() as u64 * 4);
                }
                crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            }
        }
    }

    /// Observe the original GPU operand and the record passed to D3D12 at
    /// the same execution point. Only defined fields of a single, always
    /// active record are comparable. Never sample unused padding or slots.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn observe_indirect(&self, list: &HostList, kind: u32,
        source: (&crate::shadow::Shadow, u64), native: (&ID3D12Resource, u64),
    ) {
        use crate::residency::{HeapClass, class_of};
        if !crate::asked_for!("XORCIST_SEGMENT_ARGUMENTS") { return; }
        let bytes = match kind { 0 => 16u64, 1 => 20, 10 => 12, _ => return };
        let (shadow, address) = source;
        let (buffer, at) = native;
        let class = class_of(&shadow.buffer);
        let upload = matches!(class, HeapClass::Staging | HeapClass::MappedVram);
        if !(upload || shadow.in_place() || shadow.paged() || matches!(class, HeapClass::DeviceLocal | HeapClass::CpuVisible)) {
            return;
        }
        let enhanced = list.list7().expect("checked guard uses enhanced barriers");
        let state = list.indirect_state(buffer);
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // SAFETY: the retained argument and scratch ranges were checked
        // for the original Execute. Restore both before predication starts.
        unsafe {
            if !upload { crate::list::native_copy_barrier(enhanced, &shadow.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false); }
            list.list.CopyBufferRegion(self.result.resource(), self.result.offset() + 12, &shadow.buffer, shadow.offset(address), bytes);
            if !upload { crate::list::native_copy_barrier(enhanced, &shadow.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true); }
            if !state.contains(copy) {
                crate::barstat::rb(&list.list, &[crate::host::transition(buffer, state, copy)]);
            }
            list.list.CopyBufferRegion(self.result.resource(), self.result.offset() + 32, buffer, at, bytes);
            if !state.contains(copy) {
                crate::barstat::rb(&list.list, &[crate::host::transition(buffer, copy, state)]);
            }
        }
        self.argument_bytes.set(bytes as usize);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report_indirect(&self, prefix: u64) {
        let n = self.argument_bytes.get();
        if n == 0 { return; }
        let words = |offset: usize| {
            let mut out = [0u32; 5];
            for (i, dst) in out[..n / 4].iter_mut().enumerate() {
                // SAFETY: retirement has completed both bounded GPU copies.
                *dst = unsafe { self.result.data().add(offset + i * 4).cast::<u32>().read_unaligned() };
            }
            out
        };
        let (source, executed) = (&words(12)[..n / 4], &words(32)[..n / 4]);
        tracing::info!(target: "xorcist_gpu::segment", prefix, ?source, ?executed, same = source == executed,
            "protected indirect operands");
    }

    pub(crate) fn matched(&self) -> bool {
        // SAFETY: the caller has synchronously retired this continuation.
        unsafe { self.result.data().cast::<u64>().read_unaligned() == 0 }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report_sparse_provenance(&self, submission: u64) {
        if !self.sparse_check.get() { return; }
        let provenance = self.provenance.borrow();
        let Some(trace) = &*provenance else { return };
        for (i, row) in trace.rows.iter().enumerate() {
            // SAFETY: the guarded Draw and the diagnostic readback have retired.
            let generation = unsafe { trace.readback.data().cast::<u32>().add(i).read_unaligned() };
            if generation == trace.generation {
                tracing::info!(target: "xorcist_gpu::sparse_provenance", submission, generation, index = row.index,
                    kind = row.kind, native_slot = row.native_slot, native_format = row.native_format,
                    view_id = row.stamp[1], view_generation = row.stamp[2], texture = ?row.texture,
                    "shader selected a leased sparse descriptor");
            } else if generation != 0 {
                tracing::warn!(target: "xorcist_gpu::sparse_provenance", submission, generation,
                    expected = trace.generation, "sparse provenance generation differs from its recording");
            }
        }
    }

    pub(crate) fn missing_sparse_texture(&self) -> Option<(u32, &'static str)> {
        if !self.sparse_check.get() { return None }
        // SAFETY: the resumed list completed its status readback.
        let status = unsafe { self.result.data().add(8).cast::<u32>().read_unaligned() };
        let shift = xorcist_shader::emit::SPARSE_MISS_SHIFT;
        let name = match status >> shift {
            0 if status == 0 => return None,
            1 => "Texture2D",
            2 => "Texture2DArray",
            3 => "Texture2D<uint>",
            4 => "TextureCube",
            _ => "unknown dimension",
        };
        let index = if status == u32::MAX { u32::MAX } else { status & ((1 << shift) - 1) };
        Some((index, name))
    }

    /// The continuation and all its result copies have retired and will
    /// not be replayed. Give the leases back after checking their contents.
    pub(crate) fn recycle_result(self) {
        recycle_completed_readback(self.result);
        #[cfg(feature = "diagnostics")]
        if let Some(trace) = self.provenance.into_inner() {
            recycle_completed_readback(trace.readback);
        }
    }
}

pub(crate) fn unarmed_sparse_check_address() -> Option<u64> {
    static BUFFER: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    let buffer = BUFFER.get_or_init(|| crate::host::host()?.uav_buffer_now(4)).as_ref()?;
    // SAFETY: this resource lives for the process. Unarmed graphics draws
    // issue only neutral atomics to it on the Direct queue, with no readers.
    Some(unsafe { buffer.GetGPUVirtualAddress() })
}

/// Finalise copy ranges before allocating the readback. Packet members
/// share storage, never the meaning of a descriptor index or a result word.
struct CopyLayout {
    sources: Vec<Source>,
    chain: Option<chains::Batch>,
    domains: Vec<(Source, usize)>,
    copies: Vec<(usize, u64, u64, u64)>,
    readback_words: Vec<usize>,
    windows: Vec<(WindowKey, usize, usize)>,
    chain_at: u64,
    bytes: u64,
}

impl Snapshot {
    pub(crate) fn is_helper(&self) -> bool {
        matches!(*self.readback.lock().unwrap_or_else(|e| e.into_inner()), SnapshotReadback::Helper { .. })
    }

    #[cfg(test)]
    pub(crate) fn record(list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>) -> Option<Arc<Self>> {
        Self::record_batch(list, sources, descriptors, None, SnapshotUse::Recording)
    }

    // Compile the possible inputs of later selector levels into this prefix.
    // Only the address varies at execution time. The table stamp, backing
    // and complete accessible range must already be known. No speculative
    // word becomes a binding or a proof until the actual chain requests it.
    fn plan_domains(
        list: &HostList, heap: &crate::descriptor::Heap, descriptors: &[(u64, [u32; 3])],
        stages: &[SelectorStage],
    ) -> Vec<(Source, usize)> {
        let Some(host) = heap.host() else { return Vec::new() };
        let mut domains = Vec::new();
        let mut seen = HashSet::new();
        for stage in stages {
            let mut entries = Vec::new();
            for read in stage.plan.reads() {
                if read.selector_rounds(stage.gpu_conditions) > 0 {
                    read.selector_table_entries(stage.gpu_conditions, &mut entries);
                }
            }
            entries.sort_unstable();
            entries.dedup();
            for (word, entry, constant) in entries {
                if constant { continue }
                let Some(slot) = stage.user.get(word as usize).and_then(|base| (base / 32).checked_add(entry)) else { continue };
                if slot < host.count() || !stage.rebased.iter().any(|&(at, _)| at == slot) { continue }
                let Some(descriptor_index) = host.raw_index_for_slot(slot) else { continue };
                let input = RawSelectorInput { descriptor_index, byte_offset: u32::MAX, constant: false };
                let Some(mut view) = stage.source(list, heap, descriptors, input) else { continue };
                if !(4..=16384).contains(&view.view_bytes) || view.known != Some(view.view_bytes as u32)
                    || view.mapped.is_some() || !view.view_bytes.is_multiple_of(4)
                    || !view.shadow.as_ref().is_some_and(|s| !s.in_place() && !s.paged()
                        && s.current_private_backing() && !s.is_taken_over())
                { continue }
                // The extent query retained byte zero of this exact private
                // view. Request a copy instead of returning the known size.
                view.input.byte_offset = 0;
                view.known = None;
                if let Some(key) = view.word() && seen.insert((key, view.view_bytes)) {
                    domains.push((view, 0));
                }
            }
        }
        domains.sort_by_key(|(view, _)| view.view_bytes);
        let mut remaining = 32768;
        domains.retain(|(view, _)| {
            if view.view_bytes > remaining { return false }
            remaining -= view.view_bytes;
            true
        });
        domains
    }

    pub(crate) fn record_prefix(
        list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>,
        stages: &[SelectorStage], heap: &crate::descriptor::Heap,
    ) -> Option<Arc<Self>> {
        let chain = chains::Batch::plan(list, heap, &descriptors, None, stages, &sources);
        let domains = if crate::asked_for!("XORCIST_SEGMENT_RESOLVE")
            && sources.iter().any(|s| s.known.is_none() && s.cpu_copy().is_none()) {
            Self::plan_domains(list, heap, &descriptors, stages)
        } else { Vec::new() };
        Self::record_packet(list, sources, descriptors, chain, SnapshotUse::Recording, domains)
    }

    #[cfg(test)]
    fn record_batch(list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>,
        chain: Option<chains::Batch>, usage: SnapshotUse,
    ) -> Option<Arc<Self>> {
        Self::record_packet(list, sources, descriptors, chain, usage, Vec::new())
    }

    fn record_packet(list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>,
        chain: Option<chains::Batch>, usage: SnapshotUse, domains: Vec<(Source, usize)>,
    ) -> Option<Arc<Self>> {
        let layout = Self::layout(sources, chain, domains)?;
        let buffer = Self::storage(list, layout.bytes)?;
        Self::record_layout(list, layout, descriptors, usage, buffer, 0)
    }

    fn storage(list: &HostList, bytes: u64) -> Option<Option<Arc<crate::texback::ReadBack>>> {
        if bytes == 0 { return Some(None) }
        Some(Some(Arc::new(list.native_direct_read_back(bytes).or_else(|| {
            tracing::warn!(bytes, "could not allocate mesh selector readback");
            None
        })?)))
    }

    fn layout(sources: Vec<Source>, chain: Option<chains::Batch>, mut domains: Vec<(Source, usize)>) -> Option<CopyLayout> {
        if sources.is_empty() { return None }
        let capture_windows = sources.len() <= MAX_WINDOW_SOURCES;
        let fused = chain.as_ref().map_or_else(HashMap::new, chains::Batch::first_words);
        let mut words: Vec<_> = sources.iter().enumerate()
            .filter(|(_, source)| source.known.is_none() && source.cpu_copy().is_none() && !fused.contains_key(&source.input))
            .map(|(index, source)| {
                let window = capture_windows.then(|| source.window()).flatten();
                let (start, length) = window.map_or((source.offset, 4), |(key, length)| (key.start, length));
                (index, source, start, length, window.map(|(key, _)| key))
            }).collect();
        words.sort_unstable_by_key(|&(_, source, start, _, _)| (source.buffer.as_raw() as usize, start));
        let mut readback_words = vec![0; sources.len()];
        let mut windows = Vec::new();
        let mut captured = HashSet::new();
        let mut copies: Vec<(usize, u64, u64, u64)> = Vec::new();
        let mut bytes = 0;
        for (index, source, start, length, window) in words {
            let end = start.checked_add(length)?;
            // Merge views of the same backing, including short padding
            // between exact reads on one private shadow.
            let to = if let Some((first, from, to, through)) = copies.last_mut()
                && sources[*first].buffer == source.buffer
                && (start <= *through
                    || start - *through <= 12
                        && sources[*first].shadow.as_ref().zip(source.shadow.as_ref())
                            .is_some_and(|(first, next)| Arc::ptr_eq(first, next)))
            {
                *through = (*through).max(end);
                bytes = *to + (*through - *from);
                *to + (start - *from)
            } else {
                let to = bytes;
                copies.push((index, start, to, end));
                bytes += length;
                to
            };
            readback_words[index] = (to + (source.offset - start)) as usize / 4;
            if let Some(window) = window && captured.insert(window) {
                windows.push((window, to as usize / 4, length as usize / 4));
            }
        }
        for (source, at) in &mut domains {
            *at = usize::try_from(bytes).ok()?;
            bytes = bytes.checked_add(source.view_bytes)?;
        }
        let readback_bytes = bytes.checked_add(chain.as_ref().map_or(0, chains::Batch::bytes))?;
        for (i, source) in sources.iter().enumerate() {
            if let Some(&word) = fused.get(&source.input) { readback_words[i] = bytes as usize / 4 + word; }
        }
        tracing::trace!(sources = sources.len(), copies = copies.len(), windows = windows.len(), bytes, "recorded bindless selector readback");
        Some(CopyLayout { sources, chain, domains, copies, readback_words, windows, chain_at: bytes, bytes: readback_bytes })
    }

    fn record_layout(list: &HostList, layout: CopyLayout, descriptors: Vec<(u64, [u32; 3])>, usage: SnapshotUse,
        readback: Option<Arc<crate::texback::ReadBack>>, offset: u64,
    ) -> Option<Arc<Self>> {
        if list.is_native_compute() || !offset.is_multiple_of(4) { return None }
        let enhanced = list.list7()?;
        let CopyLayout { sources, chain, mut domains, copies, mut readback_words, mut windows, chain_at, bytes } = layout;
        if bytes != 0 && offset.checked_add(bytes)? > readback.as_ref()?.capacity() { return None }
        if offset != 0 {
            let base = usize::try_from(offset / 4).ok()?;
            for word in &mut readback_words { *word = word.checked_add(base)?; }
            for (_, at, _) in &mut windows { *at = at.checked_add(base)?; }
            for (_, at) in &mut domains { *at = at.checked_add(usize::try_from(offset).ok()?)?; }
        }
        let bytes = chain_at.checked_add(offset)?;
        list.flush_indirect();
        list.flush_mapped_depth();
        list.leave_mesh();
        let transitioned = begin_source_copies(enhanced, sources.iter().chain(domains.iter().map(|(s, _)| s)));
        for source in &sources {
            if source.known.is_none() && let Some(read) = &source.mapped {
                // Native submission validates the reservation and waits for
                // its producer before this command list enters the queue.
                list.defer_native_read(read.clone());
            }
        }
        for (index, start, to, end) in copies {
            let source = &sources[index];
            let readback = readback.as_ref().expect("GPU selector words have readback storage");
            // SAFETY: each run holds validated DWORDs, with any padding
            // confined to one private shadow. The destination fits the lease.
            unsafe { list.list.CopyBufferRegion(readback.resource(), readback.offset() + offset + to,
                &source.buffer, start, end - start) };
        }
        for (source, at) in &domains {
            let buffer = readback.as_ref().expect("selector domain has readback storage");
            // SAFETY: the entire view is within one retained private backing.
            // Its destination follows the word copies and precedes chain output.
            unsafe { list.list.CopyBufferRegion(buffer.resource(), buffer.offset() + *at as u64,
                &source.buffer, source.offset, source.view_bytes) };
        }
        end_source_copies(enhanced, transitioned);
        if let Some(chain) = &chain {
            chain.record(list, readback.as_ref().expect("GPU chain has readback storage"), bytes);
        }
        list.changed_something();
        let readback = match usage {
            SnapshotUse::Recording => SnapshotReadback::Recording(readback),
            SnapshotUse::Helper => SnapshotReadback::Helper { buffer: readback, issued: false, #[cfg(feature = "diagnostics")] offset },
        };
        let snapshot = Arc::new(Self {
            inputs: Arc::new(SnapshotInputs { sources, descriptors }),
            readback: std::sync::Mutex::new(readback),
            readback_words, windows, domains, chain: chain.map(|chain| (chain, bytes)), submission: AtomicU64::new(0),
            queue: AtomicUsize::new(0), mappings: Default::default(), words: Default::default(),
            #[cfg(test)]
            observations: Default::default(),
        });
        list.set_bindless_snapshot(snapshot.clone());
        Some(snapshot)
    }

    pub(crate) fn begin(&self, submission: u64) {
        {
            let mut readback = self.readback.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *readback {
                SnapshotReadback::Recording(_) => {}
                SnapshotReadback::Helper { issued, .. } if !*issued => *issued = true,
                SnapshotReadback::Helper { .. } | SnapshotReadback::Recycled =>
                    crate::host::fail(format_args!("a selector helper cannot be submitted twice")),
            }
            #[cfg(feature = "diagnostics")]
            if let Some(buffer) = readback.readback()
                && !matches!(*readback, SnapshotReadback::Helper { offset, .. } if offset != 0) {
                crate::timeline::point("selector snapshot readback issued", buffer.capacity());
                if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
                    if matches!(*readback, SnapshotReadback::Helper { .. }) {
                        counts::HELPERS.fetch_add(1, Ordering::Relaxed);
                        let sources = self.inputs.sources.iter().filter(|source| source.known.is_none() && source.cpu_copy().is_none());
                        let constant = sources.clone().any(|source| source.input.constant);
                        let raw = self.chain.is_some() || sources.clone().any(|source| !source.input.constant);
                        let category = match (constant, raw) {
                            (true, false) => &counts::HELPER_CONSTANT,
                            (true, true) => &counts::HELPER_MIXED,
                            _ => &counts::HELPER_RAW,
                        };
                        category.fetch_add(1, Ordering::Relaxed);
                        if self.chain.is_some() { counts::HELPER_CHAINS.fetch_add(1, Ordering::Relaxed); }
                    } else {
                        counts::SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        for (source, _) in &self.domains { source.validate(); }
        if let Some((chain, _)) = &self.chain {
            chain.validate();
            #[cfg(feature = "diagnostics")]
            chain.measure();
        }
        let mut mappings = self.mappings.lock().unwrap_or_else(|e| e.into_inner());
        mappings.clear();
        for source in &self.inputs.sources {
            source.validate();
            mappings.push(source.mapped.as_ref().map(|read| {
                let generation = read.target.generation_at(read.offset).unwrap_or_else(||
                    crate::host::fail(format_args!("bindless selector has no backing at {:#x}", source.address)));
                tracing::trace!(target: "xorcist_gpu::htile_binding", submission,
                    address = format_args!("{:#x}", source.address), mapping = generation.mapping,
                    backing = generation.backing, "bound GPU bindless selector to its submitted mapping");
                (generation.mapping, generation.backing)
            }));
        }
        if self.submission.compare_exchange(0, submission, Ordering::AcqRel, Ordering::Acquire).is_err() {
            crate::host::fail(format_args!("bindless selector readback is still in flight"));
        }
        *self.words.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Private XMem has a single address. Refuse even a speculative window
    /// into a depth handback, including the chain evaluator's wider reads.
    pub(crate) fn excludes_private_write(&self, buffer: &ID3D12Resource, at: u64, size: u64) -> bool {
        let separate = |s: &Source| s.excludes_private_write(buffer, at, size);
        self.inputs.sources.iter().all(separate) && self.domains.iter().all(|(s, _)| separate(s))
            && self.chain.as_ref().is_none_or(|(chain, _)| chain.sources_match(separate))
    }

    pub(crate) fn ready(&self) -> bool {
        self.words.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub(crate) fn enter_queue(&self, queue: usize) {
        if self.queue.compare_exchange(0, queue, Ordering::AcqRel, Ordering::Acquire)
            .is_err_and(|owner| owner != queue)
        {
            crate::host::fail(format_args!("mesh selector recording moved to another guest Direct queue"));
        }
    }

    pub(crate) fn take_proof(&self) -> Option<Proof> {
        let (inputs, words) = self.take_flight()?;
        let mut proof = Proof::from_flight(inputs, words);
        self.collect_chains(&mut proof);
        Some(proof)
    }

    fn take_flight(&self) -> Option<(Arc<SnapshotInputs>, Flight)> {
        let words = self.words.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        Some((self.inputs.clone(), words))
    }

    fn collect_chains(&self, proof: &mut Proof) {
        let mut readback = self.readback.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((chain, start)) = &self.chain {
            chain.collect(proof, readback.readback().expect("GPU chain has readback storage"), *start);
        }
        if let SnapshotReadback::Helper { buffer, .. } = &mut *readback {
            let completed = buffer.take();
            *readback = SnapshotReadback::Recycled;
            drop(readback);
            // Keep the lease until every partition has consumed its chain.
            if let Some(completed) = completed.and_then(Arc::into_inner) { recycle_completed_readback(completed); }
        }
    }

    pub(crate) fn retire(&self) {
        let submission = self.submission.load(Ordering::Acquire);
        if submission == 0 || crate::host::made_host().is_none_or(|host| {
            // SAFETY: this queries the live device.
            unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        }) {
            crate::host::fail(format_args!("bindless selector readback has no completed GPU submission"));
        }
        let storage = self.readback.lock().unwrap_or_else(|e| e.into_inner());
        let readback = storage.readback();
        let mut words = Vec::with_capacity(self.inputs.sources.len());
        for (source, &word) in self.inputs.sources.iter().zip(&self.readback_words) {
            let value = if let Some(value) = source.cpu_value() { value } else {
                // SAFETY: the fence retired the copy of this word and the
                // recording cannot reuse it while it is in flight.
                let readback = readback.expect("GPU selector word has readback storage");
                unsafe { readback.data().cast::<u32>().add(word).read_unaligned() }
            };
            words.push(value);
            if source.input.queries_raw_view_bytes() {
                tracing::debug!(target: "xorcist_gpu::htile_binding", submission,
                    descriptor_index = source.input.descriptor_index, bytes = value,
                    "resolved retained raw selector view extent");
            } else if self.inputs.sources.len() <= 64 {
                tracing::debug!(target: "xorcist_gpu::htile_binding", submission,
                    descriptor_index = source.input.descriptor_index, byte_offset = source.input.byte_offset,
                    backing = source.shadow.as_ref().map(|shadow| shadow.id()), value = format_args!("{value:#010x}"),
                    bounds_zero = source.known == Some(0), "resolved ordered bindless selector");
            }
            #[cfg(test)]
            self.observations.lock().unwrap_or_else(|e| e.into_inner()).push((submission, value));
        }
        if self.inputs.sources.len() > 64 {
            tracing::debug!(target: "xorcist_gpu::htile_binding", submission, words = words.len(),
                logical_bytes = words.len() * 4, "resolved ordered bindless selector batch");
        }
        let mappings = self.mappings.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let windows = self.windows.iter().map(|&(key, start, length)| {
            let readback = readback.expect("selector windows have readback storage");
            let words = (start..start + length).map(|index| {
                // SAFETY: this exact copy lies within the readback lease,
                // and this submission's fence has retired the whole span.
                unsafe { readback.data().cast::<u32>().add(index).read_unaligned() }
            }).collect();
            (key, words)
        }).collect();
        let domains = self.domains.iter().map(|(source, at)| {
            source.validate_backing();
            let buffer = readback.expect("selector domain has readback storage");
            let values = (0..source.view_bytes as usize / 4).map(|i| {
                // SAFETY: the fence covers the whole domain. Storage is
                // locked against reuse until the per-flight copy completes.
                unsafe { buffer.data().add(*at + i * 4).cast::<u32>().read_unaligned() }
            }).collect();
            ((source.word().expect("retained selector domain"), source.view_bytes), values)
        }).collect();
        drop(storage);
        *self.words.lock().unwrap_or_else(|e| e.into_inner()) = Some(Flight {
            words: FlightWords { submission, values: words, mappings }, windows, domains,
        });
        self.submission.store(0, Ordering::Release);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 and enhanced barriers"]
fn packed_selector_guard_checks_all_records_and_ignores_padding() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::list::native_copy_barrier;
    let host = crate::host::host().context("native Direct adapter")?;
    let count = 307_200u32;
    let bytes = u64::from(count) * 16;
    let buffer = host.uav_buffer_now(bytes).context("selector records")?;
    let (upload, cpu) = host.upload_buffer_own(bytes).context("fixture upload")?;
    let sources = (0..count).map(|record| {
        let byte_offset = record * 16 + 12;
        let offset = u64::from(byte_offset);
        Source {
            input: RawSelectorInput { descriptor_index: 7, byte_offset, constant: false },
            address: offset, buffer: buffer.clone(), offset, known: None,
            binding: None, shadow: None, mapped: None, constant: None, raw_view: None, view_bytes: 0,
        }
    }).collect();
    let expected = (0..count).collect::<Vec<_>>();
    let missing_index = 8_641u32;
    // SAFETY: the upload allocation holds four DWORDs per record.
    unsafe {
        std::ptr::write_bytes(cpu, 0, bytes as usize);
        for &record in &expected {
            cpu.cast::<u32>().add(record as usize * 4 + 3).write(record);
        }
        cpu.cast::<u32>().add(2).write((4 << xorcist_shader::emit::SPARSE_MISS_SHIFT) | missing_index);
    }
    let prefix = host.new_list()?;
    let enhanced = prefix.list7().context("enhanced barriers")?;
    // SAFETY: both resources cover the full fixture, and the barriers put
    // the source records back into COMMON before sampling them.
    unsafe {
        native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
        prefix.list.CopyBufferRegion(&buffer, 0, &upload, 0, bytes);
        native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
    }
    let snapshot = Snapshot::record(&prefix, sources, Vec::new()).context("whole selector level readback")?;
    prefix.close();
    host.execute(&[&prefix]);
    let proof = snapshot.take_proof().context("retired selector level")?;
    ensure!(proof.rounds.0[0].1.values == expected, "wide readback changed a selector word");
    let mut recorded = Vec::new();
    for (changed, at, missing) in [(false, bytes - 8, None), (false, bytes - 8, Some(missing_index)),
        (true, bytes - 4, None)]
    {
        let list = host.new_list()?;
        let enhanced = list.list7().context("enhanced barriers")?;
        // Force the guard's CPU records away from the beginning of a chunk.
        list.scratch(256).context("leading scratch allocation")?;
        // SAFETY: both copies fit the retained buffers. The latter changes
        // either padding or the last nonzero selector before verification.
        unsafe {
            native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            list.list.CopyBufferRegion(&buffer, 0, &upload, 0, bytes);
            list.list.CopyBufferRegion(&buffer, at, &upload, 28, 4);
            native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
        }
        let guard = Guard::record(&list, &proof).context("large selector guard")?;
        guard.sparse_check_address(&list).context("cube status word")?;
        if missing.is_some() {
            let scope = D3D12_BARRIER_SYNC_PIXEL_SHADING;
            let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
            // SAFETY: Inject the same encoded DWORD a pixel would report.
            // The test owns both buffers and restores the draw's exit scope.
            unsafe {
                crate::list::native_buffer_access(enhanced, &guard.actual, scope, access, true);
                native_copy_barrier(enhanced, &guard.actual, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                list.list.CopyBufferRegion(&guard.actual, 0, &upload, 8, 4);
                native_copy_barrier(enhanced, &guard.actual, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                crate::list::native_buffer_access(enhanced, &guard.actual, scope, access, false);
            }
        }
        guard.record_result(&list);
        list.close();
        recorded.push((list, guard, changed, missing));
    }
    if !crate::list::thin::on() {
        ensure!(recorded[0].1.predicate == recorded[1].1.predicate, "Direct guard pool did not share its predicate");
    }
    let (lists, results): (Vec<_>, Vec<_>) = recorded.into_iter()
        .map(|(list, guard, changed, missing)| (list, (guard, changed, missing))).unzip();
    let verify = || -> anyhow::Result<()> {
        for (guard, changed, missing) in &results {
            ensure!(guard.matched() != *changed, "packed guard result disagrees with last selector change");
            ensure!(guard.missing_sparse_texture() == missing.map(|index| (index, "TextureCube")),
                "wrong missing cube index or dimension in draw status");
        }
        Ok(())
    };
    let serial = std::time::Instant::now();
    for list in &lists { host.execute(&[list]); }
    verify()?;
    let serial = serial.elapsed();
    let before = crate::host::submissions().0;
    let batch = std::time::Instant::now();
    let lists = host.execute_checked_direct(lists, None);
    verify()?;
    let batch = batch.elapsed();
    ensure!(crate::host::submissions() == (before + 1, before + 1), "checked batch used more than one retirement");
    host.execute(&[&lists[0]]);
    ensure!(results[0].0.matched(), "replayed packed guard lost its input records");
    ensure!(results[0].0.missing_sparse_texture().is_none(), "replayed guard kept a previous cube status");
    // Each head is followed by two independent, valid selector sets. Only
    // the first packet may publish the two sentinel writes. A wrong selector
    // and a sparse miss must both reach the third Execute without CPU help.
    let mut replayed = Vec::new();
    for (head, (prior, changed, missing)) in lists.into_iter().zip(&results) {
        let mut packet = vec![head];
        let mut guards = Vec::new();
        let effects = host.read_back(16).context("linked predicate effects")?;
        for i in 0..2u64 {
            let list = host.new_list()?;
            let enhanced = list.list7().context("linked barriers")?;
            // SAFETY: restore all source DWORDs before each valid comparison.
            // The readback, upload and original buffer outlive the packet.
            unsafe {
                native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                list.list.CopyBufferRegion(&buffer, 0, &upload, 0, bytes);
                native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                list.list.CopyBufferRegion(effects.resource(), i * 4, &upload, 0, 4);
            }
            let guard = Guard::record_after(&list, &proof, Some(guards.last().unwrap_or(prior)))
                .context("linked GPU predicate")?;
            guard.enable(&list);
            // SAFETY: the retained upload contains the nonzero record at 28.
            unsafe { list.list.CopyBufferRegion(effects.resource(), i * 4, &upload, 28, 4); }
            guard.disable(&list);
            guard.record_result(&list);
            list.close();
            packet.push(list);
            guards.push(guard);
        }
        let before = crate::host::submissions().0;
        let mut packet = host.issue_direct_segment(packet, None, Vec::new(), true).wait();
        ensure!(crate::host::submissions() == (before + 1, before + 1));
        let valid = !changed && missing.is_none();
        for (i, guard) in guards.iter().enumerate() {
            ensure!(guard.matched() == valid, "lost GPU status in successor {i}");
            // SAFETY: one fence covers the two separate output DWORDs.
            let effect = unsafe { effects.data().cast::<u32>().add(i).read_unaligned() };
            ensure!(effect == u32::from(valid), "wrong predicated successor effect {effect}");
        }
        replayed.push(packet.remove(0));
    }
    let lists = replayed;
    let completed = results.iter().map(|(guard, _, _)| (guard.result.resource().as_raw(), guard.result.offset()))
        .collect::<Vec<_>>();
    for (guard, _, _) in results { guard.recycle_result(); }
    if !crate::list::thin::on() && crate::texback::readback_pool() {
        let next = lists[0].native_direct_read_back(12).context("recycled guard readback")?;
        ensure!(completed.contains(&(next.resource().as_raw(), next.offset())),
            "the completed guard lease was not available to the next Direct user");
        next.recycle();
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    eprintln!("three identical checks of {count} selectors across {bytes} bytes, separate {serial:?}, batched {batch:?}, relay={}",
        crate::host::relay());
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 and enhanced barriers"]
fn direct_selector_reads_retained_cbv_after_private_slot_is_recycled() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::descriptor::{self, SparseSlots};
    crate::console::set(crate::console::Console::SeriesX);
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, _) = host.adapter_name().context("adapter")?;
    let _ = host.log_messages();
    let (guest, handle) = descriptor::test_view_heap(2);
    let heap = descriptor::heap(guest);
    let native = heap.host().context("native view heap")?;
    let mut memory = [0u32; 64];
    let address = memory.as_ptr() as u64;
    let guest_cbv = |address: u64, size| descriptor::create_cbv(std::ptr::null(),
        &[address as u32, (address >> 32) as u32, size, 0], handle);
    guest_cbv(address, 256);
    let view = descriptor::view(handle).context("guest CBV")?;
    let stamp = (handle, descriptor::record_at(handle).context("guest CBV stamp")?);
    let value = 0x1234_abcd;
    let dependent = 0xfedc_0987;
    let (upload, cpu) = host.upload_buffer_own(512).context("native CBV storage")?;
    // SAFETY: the upload spans the CBV at offset 256.
    let gpu = unsafe {
        std::ptr::write_bytes(cpu, 0, 512);
        upload.GetGPUVirtualAddress() + 256
    };
    let prefix = host.new_list()?;
    // SAFETY: offset 256 starts the retained CBV in this 512-byte allocation.
    let cpu_copy = prefix.defer_selector_constant(unsafe { cpu.add(256) }, address as *const u8, 256);
    let constant = Arc::new(BoundConstant { buffer: upload, gpu, size: 256, stamp, cpu_copy: Some(cpu_copy) });
    let (lease, slot) = SparseSlots::reserve(heap, 1).context("private table entry")?;
    native.constant_at(slot, &constant.buffer, constant.gpu, constant.size);
    let input = RawSelectorInput { descriptor_index: slot, byte_offset: 32, constant: true };
    assert!(Source::resolve_constant(RawSelectorInput { byte_offset: 256, ..input }, heap, Some(slot), handle, &view, constant.clone()).is_none());
    let mut source = Source::resolve_constant(input, heap, Some(slot), handle, &view, constant.clone()).context("actual CBV")?;
    source.release_probe_slot(|_, index| index == slot);
    drop(lease);
    // Replace the released slot's contents without assuming the allocator
    // immediately issues the same slot number on this heap.
    native.make_null(slot);
    let snapshot = Snapshot::record(&prefix, vec![source], vec![stamp]).context("selector checkpoint")?;
    assert!(snapshot.readback.lock().unwrap().readback().is_none());
    // The prefix must capture the bytes at submission, including a later word
    // which the first selector round did not request.
    memory[8] = value;
    memory[16] = dependent;
    std::hint::black_box(&memory);
    prefix.close();
    host.execute(&[&prefix]);
    memory[16] = 17;
    std::hint::black_box(&memory);
    let mut proof = snapshot.take_proof().context("completed selector checkpoint")?;
    assert_eq!(proof.observed(input), Some(value));
    let later = RawSelectorInput { byte_offset: 64, ..input };
    let sample = Source::resolve_constant(later, heap, None, handle, &view, constant.clone()).context("dependent CBV word")?;
    assert!(proof.resolve_prepared(vec![sample]).is_empty());
    assert_eq!(proof.observed(later), Some(dependent));
    let (resumed, next) = SparseSlots::reserve(heap, 1).context("continuation slot")?;
    let actual = proof.constant(stamp).context("retained CBV must reach continuation")?;
    native.constant_at(next, &actual.buffer, actual.gpu, actual.size);
    let source = Source::resolve_constant(RawSelectorInput { descriptor_index: next, ..input }, heap, Some(next), handle, &view, actual.clone())
        .context("rebound continuation CBV")?;
    assert_eq!(proof.resolve(&source), Some(value));
    let later = Source::resolve_constant(RawSelectorInput { descriptor_index: next, ..later }, heap, Some(next), handle, &view, actual)
        .context("rebound dependent CBV word")?;
    assert_eq!(proof.resolve(&later), Some(dependent));
    let sources = vec![source, later];
    assert!(proof.consumed_by(&sources));
    let continuation = host.new_list()?;
    let guard = Guard::record(&continuation, &proof).context("selector GPU guard")?;
    continuation.retain_mesh_proof(proof.rounds, sources);
    guard.record_result(&continuation);
    continuation.close();
    host.execute(&[&continuation]);
    assert!(guard.matched());
    guest_cbv(address + 4, 252);
    let replacement = descriptor::view(handle).context("replacement guest CBV")?;
    assert!(Source::resolve_constant(input, heap, None, handle, &replacement, constant).is_none());
    drop(resumed);
    descriptor::test_release_heap(guest);
    ensure!(host.log_messages().is_none(), "D3D12 debug-layer messages during CBV snapshot");
    eprintln!("{adapter}: retained selector {value:#010x} across slot recycling and continuation fence");
    Ok(())
}

#[cfg(test)]
fn record_selector_tail_texture(
    list: &HostList, host: &crate::host::Host, target: Arc<crate::gpu_va::Region>,
) -> anyhow::Result<ID3D12Resource> {
    use anyhow::{Context, ensure};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
    use xorcist_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    let pipes = crate::console::current().pipes();
    let mut guest = Texture::resource(&TextureDesc {
        dimension: Dimension::Tex2d, width: 32, height: 32, depth_or_array: 1, mips: 1,
        format: DXGI_FORMAT_R32_UINT.0 as u32, samples: 1, swizzle: Swizzle::SW_64KB_R_X,
    }, 0, pipes).map_err(|error| anyhow::anyhow!("texture layout: {error:?}"))?;
    let layout = &mut guest.planes[0].layout;
    layout.configure_xor(pipes);
    ensure!(layout.size <= target.size());
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 32, DepthOrArraySize: 1,
        MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the test texture uses a valid description and begins in COPY_DEST for its detile.
    unsafe { host.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
        D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture)? };
    let texture = texture.context("detile destination")?;
    let representation = Arc::new(crate::resource::HostTexture::committed_fixture(texture.clone(), 0x400));
    crate::gpudetile::upload_mapped(list, host, GpuRead { target, offset: 0, bytes: layout.size },
        layout, &texture, None, Some(representation), None)?;
    let readback = host.read_back_buffer(32 * 256).context("detile readback")?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    // SAFETY: the source and destination remain live through the shared fence and the readback has space for the footprint.
    unsafe {
        host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, None);
        list.list.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let source = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let destination = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
        list.list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
    }
    list.keep(&texture);
    list.keep(&readback);
    Ok(readback)
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 and enhanced barriers"]
fn direct_selector_reads_the_aligned_srv_after_private_slot_is_recycled() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::descriptor::{self, SparseSlots};

    crate::console::set(crate::console::Console::SeriesX);
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, _) = host.adapter_name().context("adapter")?;
    let _ = host.log_messages();
    #[repr(align(16))]
    struct Memory([u32; 100]);
    struct Registration(u64);
    impl Drop for Registration {
        fn drop(&mut self) { crate::shadow::unregister(self.0 as usize, self.0); }
    }
    let mut memory = Box::new(Memory([0; 100]));
    let expected = 0x8123_abcd;
    let neighbour = 0x9876_5432;
    let chained_value = 0x5678_abcd;
    let other_chained_value = 0xfedc_0987;
    let third_value = 0xd16f_a110;
    memory.0[53] = !expected;
    memory.0[55] = neighbour;
    memory.0[57] = expected;
    memory.0[69] = other_chained_value;
    memory.0[82] = 0x8176_abcd;
    memory.0[94] = chained_value;
    memory.0[95] = third_value;
    let base = memory.0.as_ptr() as u64;
    crate::shadow::register(base as usize, base, 400);
    let _registration = Registration(base);
    let (guest, handle) = descriptor::test_view_heap(2);
    let heap = descriptor::heap(guest);
    let native = heap.host().context("native view heap")?;
    let resource = [1, 0, 0, 0, 400, 0, 1, 65537, 0, 1, 0, 1, 0, 0];
    let mut words = [0, 1, 5768, 0, 1, 0, 3, 100, 0, 0, base as u32, (base >> 32) as u32, 0, 0, 0, 0];
    descriptor::create_placed_srv(std::ptr::null(), &resource, &words, handle);
    let view = descriptor::view(handle).context("placed structured view")?;
    let (shadow, address, bytes) = descriptor::host::buffer_copy(&view).context("registered Shadow range")?;
    assert_eq!((address, bytes), (base + 100, 300));
    let offset = shadow.offset(address);
    assert!(descriptor::host::buffer_needs_raw_alignment(&view, offset));
    let stamp = (handle, descriptor::record_at(handle).context("guest SRV stamp")?);
    let prefix = host.new_list()?;
    shadow.refresh(&prefix, address, bytes);
    let raw_view = Arc::new(BoundRawView { address, bytes, stamp, shadow });
    let (lease, slot) = SparseSlots::reserve(heap, 1).context("private table entry")?;
    let input = RawSelectorInput { descriptor_index: slot, byte_offset: 128, constant: false };
    let previous = RawSelectorInput { byte_offset: 112, ..input };
    let reused = RawSelectorInput { byte_offset: 120, ..input };
    let uncaptured = RawSelectorInput { byte_offset: 260, ..input };
    let outside = RawSelectorInput { byte_offset: 300, ..input };
    let extent = RawSelectorInput { byte_offset: u32::MAX, ..input };
    let source = Source::resolve_raw_view(input, heap, handle, &view, raw_view.clone())
        .context("canonical selector without an aligned allocation")?;
    let prior = Source::resolve_raw_view(previous, heap, handle, &view, raw_view.clone())
        .context("previous record in the same canonical view")?;
    let zero = Source::resolve_raw_view(outside, heap, handle, &view, raw_view.clone())
        .context("DWORD just outside the aligned view")?;
    let size = Source::resolve_raw_view(extent, heap, handle, &view, raw_view.clone())
        .context("stamped raw view extent")?;
    let later = Source::resolve_raw_view(reused, heap, handle, &view, raw_view.clone())
        .context("sibling word to be discovered from the snapshot")?;
    let missing = Source::resolve_raw_view(uncaptured, heap, handle, &view, raw_view.clone())
        .context("word in a different window")?;
    drop(lease);
    native.make_null(slot);
    let snapshot = Snapshot::record(&prefix, vec![source, prior], vec![stamp]).context("selector checkpoint")?;
    assert_eq!(snapshot.readback_words, [32, 28]);
    assert_eq!(snapshot.windows.len(), 1);
    prefix.close();
    host.execute(&[&prefix]);
    let mut proof = snapshot.take_proof().context("completed selector checkpoint")?;
    let submission = proof.submission();
    let pending = proof.resolve_prepared(vec![zero, missing, size, later]);
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].input, uncaptured);
    assert_eq!(proof.observed(uncaptured), None);
    assert_eq!(proof.observed(reused), Some(neighbour));
    assert_eq!(proof.submission(), submission);
    assert_eq!(proof.observed(input), Some(expected));
    assert_eq!(proof.observed(previous), Some(!expected));
    assert_eq!(proof.observed(outside), Some(0));
    assert_eq!(proof.observed(extent), Some(300));

    let (resumed, next) = SparseSlots::reserve(heap, 1).context("continuation slot")?;
    let retained = proof.raw_view(stamp).context("retained canonical backing")?;
    let continuation = host.new_list()?;
    let buffer = continuation.copy_scratch(bytes).context("Draw's aligned scratch")?;
    crate::draw::copy_aligned_srv(&continuation, &retained.shadow.buffer, offset, &buffer, bytes);
    ensure!(native.buffer_copy_at(next, &view, &buffer, 0));
    continuation.defer_native_descriptor(TableRecord::retain_showing(heap, handle, &view, next, &buffer)
        .context("native aligned descriptor")?);
    let source = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..input },
        heap, handle, &view, retained.clone()).context("rebound aligned SRV")?;
    let prior = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..previous },
        heap, handle, &view, retained.clone()).context("rebound previous record")?;
    let zero = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..outside },
        heap, handle, &view, retained.clone()).context("rebound out-of-bounds DWORD")?;
    let size = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..extent },
        heap, handle, &view, retained.clone()).context("rebound raw view extent")?;
    let later = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..reused },
        heap, handle, &view, retained).context("rebound cached word")?;
    assert_eq!(proof.resolve(&source), Some(expected));
    assert_eq!(proof.resolve(&prior), Some(!expected));
    assert_eq!(proof.resolve(&zero), Some(0));
    assert_eq!(proof.resolve(&size), Some(300));
    assert_eq!(proof.resolve(&later), Some(neighbour));
    let guard = Guard::record(&continuation, &proof).context("selector GPU guard")?;
    let sources = vec![source, prior, zero, size, later];
    assert!(proof.consumed_by(&sources));
    continuation.retain_mesh_proof(proof.rounds.clone(), sources);
    guard.record_result(&continuation);
    continuation.close();
    let tail = host.new_list()?;
    let tail_source = Source::resolve_raw_view(input, heap, handle, &view, raw_view.clone())
        .context("independent snapshot source")?;
    let (constant, constant_offset, dst) = tail.scratch_at(4).context("ordinary CBV upload")?;
    let constant_readback = tail.native_direct_read_back(4).context("ordinary CBV readback")?;
    tail.defer_exact_copy(dst, (&raw const memory.0[95]).cast(), 4);
    // SAFETY: the source belongs to the tail's retained upload arena and the readback has space for the DWORD.
    unsafe { tail.list.CopyBufferRegion(constant_readback.resource(), constant_readback.offset(), &constant, constant_offset, 4) };
    let mut tail_sources = vec![tail_source];
    let mapped_input = RawSelectorInput { descriptor_index: next, byte_offset: 0, constant: false };
    const MAPPED: u64 = 0xa5_0d80_0000;
    let page = crate::pagebuf::TILE;
    let ordinary = if crate::pagebuf::tier(&host.device) >= 2 {
        let target = crate::gpu_va::reserve_gpu_buffer(MAPPED, page).context("selector reservation")?;
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(1);
        section.write(0, &third_value.to_le_bytes().repeat(page as usize / 4));
        crate::queue::map_native_test_page(MAPPED, section.address(0));
        let pixels = record_selector_tail_texture(&tail, host, target.clone())?;
        tail_sources.push(Source {
            input: mapped_input, address: MAPPED, buffer: target.buffer().context("mapped selector buffer")?.clone(),
            offset: 0, known: None, binding: None, shadow: None,
            mapped: Some(GpuRead { target, offset: 0, bytes: 4 }),
            constant: None, raw_view: None, view_bytes: 4,
        });
        Some((section, pixels))
    } else { None };
    let tail_snapshot = Snapshot::record(&tail, tail_sources, vec![stamp])
        .context("independent selector tail")?;
    tail.mark_private_selector_tail();
    tail.close();
    assert!(tail.private_selector_refusal().is_none() && continuation.can_share_selector_fence(&tail));
    let tail = crate::list::fixture_segment(tail);
    let before = crate::host::submissions().0;
    let retired = host.issue_checked_direct_and_snapshot(vec![continuation], None,
        Some(tail.clone())).wait();
    assert_eq!(crate::host::submissions().0 - before, 1);
    let tail_proof = tail_snapshot.take_proof().context("shared snapshot retirement")?;
    tail_proof.rounds.validate();
    assert_eq!(tail_proof.observed(input), Some(expected));
    // SAFETY: both native Executes have retired at the shared fence.
    assert_eq!(unsafe { constant_readback.data().cast::<u32>().read_unaligned() }, third_value);
    if crate::host::late() {
        let head = host.issue_checked_direct(retired, None);
        let head_number = if crate::host::relay() {
            head.submission_number().context("protected recording on the relay")?
        } else {
            assert!(head.submission_number().is_none());
            crate::host::submissions().0
        };
        let tail_number = host.execute_late(vec![tail], vec![0], crate::host::DirectQueueSource::Internal);
        assert_eq!(tail_number, head_number + 1);
        assert_eq!(head.wait().len(), 1);
        // The returned head need not share the tail's fence. Descriptor
        // residency (host::settle) says nothing about readback retirement.
        crate::host::settle_for_fence();
        assert!(crate::host::submissions().1 >= tail_number);
        let replayed = tail_snapshot.take_proof().context("pipelined selector after its own fence")?;
        replayed.rounds.validate();
        assert_eq!(replayed.observed(input), Some(expected));
    }
    if let Some((section, pixels)) = ordinary {
        assert_eq!(tail_proof.observed(mapped_input), Some(third_value));
        let mut texel = std::ptr::null_mut();
        // SAFETY: the shared fence completed the copy into this CPU-visible buffer.
        unsafe {
            pixels.Map(0, None, Some(&mut texel))?;
            assert_eq!(texel.cast::<u32>().read_unaligned(), third_value);
            pixels.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        drop(tail_proof);
        drop(tail_snapshot);
        crate::gpu_va::unregister_sparse_range(MAPPED as usize, (MAPPED + page) as usize);
        drop(section);
        eprintln!("{adapter}: read a mapped selector and detiled texture through the shared fence");
    }
    assert!(guard.matched());

    let fused_list = host.new_list()?;
    let source = |input| Source::resolve_raw_view(input, heap, handle, &view, raw_view.clone())
        .context("canonical RAW chain source");
    let second_handle = handle + u64::from(descriptor::increment_size(std::ptr::null(), 0));
    words[4] = 0;
    descriptor::create_placed_srv(std::ptr::null(), &resource, &words, second_handle);
    let second_view = descriptor::view(second_handle).context("second placed structured view")?;
    let second_stamp = (second_handle, descriptor::record_at(second_handle).context("second guest SRV stamp")?);
    let (shadow, address, bytes) = descriptor::host::buffer_copy(&second_view).context("second Shadow range")?;
    assert_eq!((address, bytes), (base, 300));
    let other = Arc::new(BoundRawView { address, bytes, stamp: second_stamp, shadow });
    let other_source = |input| Source::resolve_raw_view(input, heap, second_handle, &second_view, other.clone())
        .context("second RAW chain source");
    let other_input = RawSelectorInput { descriptor_index: slot + 1, byte_offset: 228, ..input };
    let arithmetic = xorcist_shader::emit::bindless::RawChainAddress {
        input_mask: 255, excluded: None, scale: 4, add: 0u32.wrapping_sub(544), output_mask: u32::MAX, add_after_mask: 0,
    };
    let third_address = xorcist_shader::emit::bindless::RawChainAddress {
        add: 0u32.wrapping_sub(260), ..arithmetic
    };
    let batch = chains::fixture_paths(&fused_list, heap, vec![source(extent)?, other_source(extent)?], [
        (input, 0, vec![(1, arithmetic, None), (0, third_address, None)], false),
        (previous, 0, vec![(1, arithmetic, None)], false),
        (other_input, 1, vec![(0, arithmetic, None)], true),
    ]).context("fused selector compute batch")?;
    let fused = Snapshot::record_batch(&fused_list, vec![source(input)?, source(previous)?],
        vec![stamp, second_stamp], Some(batch), SnapshotUse::Helper)
        .context("one RAW chain readback")?;
    assert_eq!(fused.readback_words, [0, 5]);
    assert!(fused.windows.is_empty());
    fused_list.close();
    let before_fused = crate::host::submissions().0;
    let fused_lists = host.execute_checked_direct(vec![fused_list], None);
    assert_eq!(crate::host::submissions().0 - before_fused, 1);
    let mut fused_proof = fused.take_proof().context("retired chain snapshot")?;
    assert!(matches!(*fused.readback.lock().unwrap(), SnapshotReadback::Recycled));
    let in_range = RawSelectorInput { byte_offset: 276, ..input };
    let other_in_range = RawSelectorInput { byte_offset: 276, ..other_input };
    let third_in_range = RawSelectorInput { byte_offset: 280, ..input };
    let out_of_range = RawSelectorInput { byte_offset: arithmetic.offset(!expected).unwrap(), ..other_input };
    let results = || -> anyhow::Result<_> {
        Ok(vec![other_source(other_input)?, source(in_range)?, other_source(other_in_range)?,
            other_source(out_of_range)?, source(third_in_range)?])
    };
    assert_eq!(fused_proof.observed(other_input), None);
    assert!(fused_proof.resolve_prepared(results()?).is_empty());
    assert_eq!(fused_proof.observed(other_input), Some(expected));
    #[cfg(feature = "diagnostics")]
    assert_eq!(fused_proof.mixed_timeline(), [1, 2, 0, 0, 0, 0]);
    assert_eq!(fused_proof.observed(in_range), Some(chained_value));
    assert_eq!(fused_proof.observed(other_in_range), Some(other_chained_value));
    assert_eq!(fused_proof.observed(out_of_range), Some(0));
    assert_eq!(fused_proof.observed(third_in_range), Some(third_value));
    drop(fused_lists);

    // Replay the same source words with an ordered native readback at each
    // step. The offsets are recomputed from the earlier result in each run.
    let serial_at = crate::host::submissions().0;
    let serial_word = |source: Source| -> anyhow::Result<u32> {
        let input = source.input;
        let list = host.new_list()?;
        let snapshot = Snapshot::record(&list, vec![source], Vec::new()).context("serial selector readback")?;
        list.close();
        let _lists = host.execute_checked_direct(vec![list], None);
        snapshot.take_proof().and_then(|proof| proof.observed(input)).context("serial selector observation")
    };
    let a = serial_word(source(input)?)?;
    let b_at = arithmetic.offset(a).context("serial second address")?;
    let b = serial_word(other_source(RawSelectorInput { byte_offset: b_at, ..other_input })?)?;
    let c_at = third_address.offset(b).context("serial third address")?;
    let c = serial_word(source(RawSelectorInput { byte_offset: c_at, ..input })?)?;
    assert_eq!([a, b, c], [expected, other_chained_value, third_value]);
    assert_eq!(c, fused_proof.observed(third_in_range).unwrap());
    assert_eq!(crate::host::submissions().0 - serial_at, 3);
    eprintln!("{adapter}: three dependent DWORDs [{a:08x}, {b:08x}, {c:08x}] in one checked submission versus three");
    let mut consumed = vec![source(input)?, source(previous)?];
    consumed.extend(results()?);
    assert!(fused_proof.consumed_by(&consumed));

    // The test word admits one record. Other rows may supply their guard
    // observations but must leave their payloads unavailable to the proof.
    use xorcist_shader::emit::bindless::{RawRecordScan, RecordWordGuard};
    let scan_started = std::time::Instant::now();
    let scan_list = host.new_list()?;
    let plan = RawRecordScan { view: input.descriptor_index, stride: 144, field: 136, records: None,
        guards: vec![RecordWordGuard { offset: 84, shift: 24, value: 0x81, equal: true }] };
    let batch = chains::fixture_scan(&scan_list, heap, source(extent)?, plan).context("strided RAW record scan")?;
    let scan = Snapshot::record_batch(&scan_list, vec![source(extent)?], vec![stamp], Some(batch), SnapshotUse::Helper)
        .context("combined RAW scan readback")?;
    let scan_at = crate::host::submissions().0;
    scan_list.close();
    let _scan_lists = host.execute_checked_direct(vec![scan_list], None);
    ensure!(crate::host::submissions().0 - scan_at == 1);
    let mut scan_proof = scan.take_proof().context("retired RAW record scan")?;
    let guard_inputs = [84, 228].map(|byte_offset| RawSelectorInput { byte_offset, ..input });
    let guard_sources = guard_inputs.iter().copied().map(source).collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(scan_proof.resolve_prepared(guard_sources).is_empty());
    let inactive = RawSelectorInput { byte_offset: 136, ..input };
    let remaining = scan_proof.resolve_prepared(vec![source(third_in_range)?, source(inactive)?]);
    ensure!(remaining.len() == 1 && remaining[0].input == inactive);
    ensure!(scan_proof.observed(extent) == Some(300) && scan_proof.observed(third_in_range) == Some(third_value));
    let scan_elapsed = scan_started.elapsed();
    let mut consumed = guard_inputs.iter().copied().map(source).collect::<anyhow::Result<Vec<_>>>()?;
    consumed.extend([source(extent)?, source(third_in_range)?]);
    ensure!(scan_proof.consumed_by(&consumed));
    let serial_started = std::time::Instant::now();
    let serial_at = crate::host::submissions().0;
    let check_list = host.new_list()?;
    let guards = guard_inputs.iter().copied().map(source).collect::<anyhow::Result<Vec<_>>>()?;
    let check = Snapshot::record(&check_list, guards, vec![stamp]).context("serial RAW guard readback")?;
    check_list.close();
    let _check_lists = host.execute_checked_direct(vec![check_list], None);
    let mut check_proof = check.take_proof().context("retired RAW guard readback")?;
    let mut selected = Vec::new();
    for guard in guard_inputs {
        let word = check_proof.observed(guard).context("serial guard observation")?;
        ensure!(scan_proof.observed(guard) == Some(word));
        if word >> 24 == 0x81 {
            let payload = RawSelectorInput { byte_offset: guard.byte_offset + 52, ..input };
            // Both predicates occupied the first private snapshot window.
            // The chosen field lies in the next window and needs a GPU read.
            let pending = check_proof.resolve_prepared(vec![source(payload)?]);
            ensure!(pending.len() == 1);
            let data = serial_word(pending.into_iter().next().context("unobserved payload")?)?;
            ensure!(scan_proof.observed(payload) == Some(data));
            selected.push((payload, data));
        }
    }
    ensure!(selected == [(third_in_range, third_value)]);
    ensure!(crate::host::submissions().0 - serial_at == 2);
    eprintln!("{adapter}: identical strided RAW guard words and payload, one readback and submission ({scan_elapsed:?}) versus two ({:?})",
        serial_started.elapsed());

    #[cfg(feature = "diagnostics")]
    {
        let (logical, leases) = fused_proof.rounds.execution_digests();
        let mut repacked = fused_proof.rounds.clone();
        repacked.0.reverse();
        assert_eq!(logical, repacked.execution_digests().0, "changing the order of readback rounds changed the observations");
        assert_ne!(leases, repacked.execution_digests().1, "the evidence lost the original lease order");
        Arc::make_mut(&mut repacked.0[0].1).values[0] ^= 1;
        assert_ne!(logical, repacked.execution_digests().0, "the evidence ignored a changed GPU selector word");
        let mut remapped = fused_proof.rounds.clone();
        Arc::make_mut(&mut remapped.0[0].1).mappings[0] = Some((1, 2));
        assert_eq!(logical, remapped.execution_digests().0);
        assert_ne!(leases, remapped.execution_digests().1, "the evidence ignored a changed backing generation");
    }

    let bounded_list = host.new_list()?;
    let bound = xorcist_shader::emit::bindless::RawChainBound { bias: u32::MAX, limit: 3, tail: 1 };
    let address = xorcist_shader::emit::bindless::RawChainAddress { add: 268, ..arithmetic };
    let batch = chains::fixture(&bounded_list, heap, vec![source(extent)?], &[(input, [0, 0])], address, Some(bound))
        .context("bounded RAW selector batch")?;
    let bounded = Snapshot::record_batch(&bounded_list, vec![source(input)?], vec![stamp], Some(batch), SnapshotUse::Recording)
        .context("bounded RAW selector readback")?;
    bounded_list.close();
    host.execute(&[&bounded_list]);
    let mut bounded_proof = bounded.take_proof().context("retired bounded chain")?;
    let candidates = [268, 272, 276, 280].map(|byte_offset| RawSelectorInput { byte_offset, ..input });
    let sources = candidates.into_iter().map(source).collect::<anyhow::Result<Vec<_>>>()?;
    assert!(bounded_proof.resolve_prepared(sources).is_empty());
    assert_eq!(candidates.map(|candidate| bounded_proof.observed(candidate)),
        [Some(0), Some(0), Some(chained_value), Some(third_value)]);

    // The dependency at 276 lies beyond the prefix word's window. Read
    // both levels in the prefix and compare with the ordered GPU results.
    let packet_list = host.new_list()?;
    let packet = Snapshot::record_packet(&packet_list, vec![source(input)?], vec![stamp], None,
        SnapshotUse::Recording, vec![(source(RawSelectorInput { byte_offset: 0, ..input })?, 0)])
        .context("dependent selector packet")?;
    packet_list.close();
    let sample_packet = || -> anyhow::Result<Proof> {
        host.execute(&[&packet_list]);
        let mut sample = packet.take_proof().context("completed selector packet")?;
        assert_eq!(sample.observed(in_range), None);
        assert_eq!(sample.domain_word(&other_source(other_in_range)?), None);
        assert_eq!(sample.domain_word(&source(outside)?), None);
        assert!(sample.resolve_prepared(vec![source(in_range)?, source(outside)?]).is_empty());
        assert_eq!(sample.observed(outside), Some(0));
        sample.rounds.validate();
        Ok(sample)
    };
    let sampled = sample_packet()?;
    assert_eq!(sampled.observed(in_range), Some(chained_value));

    let change = host.new_list()?;
    let enhanced = change.list7().context("enhanced barriers")?;
    let (upload, cpu) = host.upload_buffer_own(4).context("new selector value")?;
    let buffer = &raw_view.shadow.buffer;
    // SAFETY: the two copies update the observed DWORDs inside the canonical
    // shadow before either verification on the same queue.
    unsafe {
        cpu.cast::<u32>().write(!neighbour);
        crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
        change.list.CopyBufferRegion(buffer, offset + 120, &upload, 0, 4);
        change.list.CopyBufferRegion(buffer, offset + 276, &upload, 0, 4);
        crate::list::native_copy_barrier(enhanced, buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
    }
    let guard = Guard::record(&change, &proof).context("selector GPU guard after GPU write")?;
    guard.record_result(&change);
    let fused_guard = Guard::record(&change, &fused_proof).context("fused selector guard after GPU write")?;
    fused_guard.record_result(&change);
    let packet_guard = Guard::record(&change, &sampled).context("dependent selector packet guard")?;
    packet_guard.record_result(&change);
    change.close();
    host.execute(&[&change]);
    assert!(!guard.matched(), "the final guard compares the window's reused word");
    assert!(!fused_guard.matched(), "the final guard compares the GPU chain's downstream word");
    assert!(!packet_guard.matched(), "the final guard compares the consumed packet word");
    assert_eq!(sample_packet()?.observed(in_range), Some(!neighbour));
    words[4] = 0;
    descriptor::create_placed_srv(std::ptr::null(), &resource, &words, handle);
    let replacement = descriptor::view(handle).context("replacement guest SRV")?;
    assert!(Source::resolve_raw_view(input, heap, handle, &replacement, raw_view).is_none());
    drop(resumed);
    descriptor::test_release_heap(guest);
    ensure!(host.log_messages().is_none(), "D3D12 debug-layer messages during raw snapshot");
    eprintln!("{adapter} Thin={}: retained unaligned guest SRV selector {expected:#010x} across slot recycling and continuation fence",
        crate::list::thin::on());
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires Radeon 780M and Enhanced Barriers"]
fn radeon_780m_bindless_snapshot_resamples_gpu_writes() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::list::native_copy_barrier;

    let host = crate::host::host().context("D3D12 host")?;
    let (name, software) = host.adapter_name().context("selected adapter")?;
    ensure!(name.contains("780M") && !software, "expected Radeon 780M hardware, got {name}");
    const ADDRESS: u64 = 0x3d22358;
    let buffer = host.uav_buffer_now(ADDRESS + 8).context("selector buffer")?;
    let list = host.new_list().context("selector Direct list")?;
    let source = |descriptor_index, offset: u64, known| Source {
        input: RawSelectorInput { descriptor_index, byte_offset: offset as u32, constant: false },
        address: offset, buffer: buffer.clone(), offset, known,
        binding: None, shadow: None, mapped: None, constant: None, raw_view: None, view_bytes: 0,
    };
    let snapshot = Snapshot::record(&list, vec![source(3436020, ADDRESS + 4, None), source(3436021, ADDRESS, None),
        source(3436022, ADDRESS, None), source(3436023, ADDRESS, Some(0))], Vec::new()).context("bindless readback recording")?;
    assert_eq!(snapshot.readback_words, [1, 0, 0, 0]);
    list.close();

    let mut previous_submission = 0;
    for (i, value) in [0x1122_3344u32, 0xfeed_7ca2, 0x0000_0017].into_iter().enumerate() {
        let producer = host.new_list().context("producer Direct list")?;
        let enhanced = producer.list7().context("Enhanced Barriers")?;
        let (upload, cpu) = host.upload_buffer_own(8).context("producer upload")?;
        // SAFETY: this writes the test upload, then GPU commands update the
        // live selector buffer and an adjacent sentinel in queue order.
        unsafe {
            cpu.cast::<[u32; 2]>().write([value, !value]);
            native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            producer.list.CopyBufferRegion(&buffer, ADDRESS, &upload, 0, 8);
            native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
        }
        producer.changed_something();
        producer.close();
        if i == 1 {
            host.execute(&[&producer]);
            host.execute(&[&list]);
        } else {
            host.execute(&[&producer, &list]);
        }
        let observations = snapshot.observations.lock().unwrap();
        let submission = observations[i * 4].0;
        ensure!(submission > previous_submission, "selector submission {submission} did not advance");
        assert_eq!(observations[i * 4..][..4], [(submission, !value), (submission, value), (submission, value), (submission, 0)]);
        previous_submission = submission;
        eprintln!("{name} submission {submission}, selector {ADDRESS:#x} = {value:#010x}");
    }
    let proof = snapshot.take_proof().context("last flight proof")?;
    for matches in [true, false] {
        let draw = host.new_list()?;
        let (upload, cpu) = host.upload_buffer_own(8).context("predicate fixture upload")?;
        let effect = host.read_back(4).context("predicated copy readback")?;
        // SAFETY: the upload holds two DWORDs and all resources in the
        // predication experiment stay live through the synchronous Execute.
        unsafe {
            cpu.cast::<[u32; 2]>().write([0, 0x7777aaaa]);
            if !matches {
                let enhanced = draw.list7().context("Enhanced Barriers")?;
                native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                draw.list.CopyBufferRegion(&buffer, ADDRESS, &upload, 4, 4);
                native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            }
            draw.list.CopyBufferRegion(effect.resource(), 0, &upload, 0, 4);
        }
        let guard = Guard::record(&draw, &proof).context("selector compare")?;
        guard.enable(&draw);
        // SAFETY: the GPU predicate controls this copy to the retained
        // readback. A changed selector must suppress the copy.
        unsafe { draw.list.CopyBufferRegion(effect.resource(), 0, &upload, 4, 4) };
        guard.disable(&draw);
        guard.record_result(&draw);
        draw.close();
        host.execute(&[&draw]);
        // SAFETY: Execute has retired the copies.
        let observed = unsafe { effect.data().cast::<u32>().read_unaligned() };
        ensure!(guard.matched() == matches && observed == if matches { 0x7777aaaa } else { 0 },
            "predicate or effect disagreed for selector match {matches}: {observed:#x}");
        eprintln!("{name} selector match {matches}, predicated effect {observed:#x}");
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 and both archived graphics shaders in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn native_batches_archived_dependent_selector_chain() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use xorcist_shader::emit;

    let host = crate::host::host().context("D3D12 host")?;
    let (name, _) = host.adapter_name().context("selected adapter")?;
    let archive = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").context("archive directory")?;
    let archive = std::path::Path::new(&archive);
    const TWIN: u32 = 1 << 21;
    let old = emit::raw_views();
    emit::set_raw_views(TWIN);
    let stages = ["38399c460697b9ae", "68cf7088c42fc83f"].map(|hash| -> anyhow::Result<_> {
        let container = std::fs::read(archive.join(format!("{hash}.cdxil")))?;
        ensure!(&blake3::hash(&container).to_hex()[..16] == hash, "archived shader hash");
        let host = emit::translate(&container)?;
        let reads = emit::bindless::prove(&container, &host).context("proof for archived shader")?;
        let mut user = vec![0; host.user_data_dwords() as usize];
        user[8] = 320;
        user[14] = 64;
        let plan = Arc::new(emit::bindless::HeapPlan::new(reads));
        Ok(SelectorStage { user, plan, rebased: Vec::new(), constants: Default::default(), raw_views: Default::default(), gpu_conditions: false })
    });
    emit::set_raw_views(old);
    let [mesh, pixel] = stages;
    let stages = [mesh?, pixel?];
    const STRIDE: u64 = 4096;
    const BYTES: u64 = 512 * STRIDE;
    let input = |slot, byte_offset| RawSelectorInput { descriptor_index: TWIN | slot, byte_offset, constant: false };
    let offset = |raw: RawSelectorInput| {
        let slot = u64::from(raw.descriptor_index.checked_sub(TWIN)?);
        let offset = u64::from(raw.byte_offset);
        (slot < 512 && offset < STRIDE).then_some(slot * STRIDE + offset)
    };
    let first = input(1, 20);
    let buffer = host.uav_buffer_now(BYTES).context("GPU selector fixture")?;
    let source = |input| {
        let offset = offset(input)?;
        Some(Source { input, address: offset, buffer: buffer.clone(), offset, known: None, binding: None,
            shadow: None, mapped: None, constant: None, raw_view: None, view_bytes: 0 })
    };
    let roots = stages.iter().map(|stage| stage.pending(|_| None).context("root inputs"))
        .collect::<Result<Vec<_>, _>>()?.into_iter().flatten().map(|input| source(input).context("root fixture address"))
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = host.new_list()?;
    let snapshot = Snapshot::record(&prefix, roots, Vec::new()).context("initial GPU snapshot")?;
    prefix.close();

    for (first_value, second_value, second, last, expected) in [
        (3u32, 0x0005_0000, input(99, 160), [input(54, 136), input(54, 140)], [0x1122_3344, 0x5566_7788]),
        (4, 0x0007_0000, input(99, 208), [input(54, 184), input(54, 188)], [0xfeed_7ca2, 0x0000_0017]),
    ] {
        let producer = host.new_list()?;
        let (upload, cpu) = host.upload_buffer_own(BYTES).context("selector producer data")?;
        // SAFETY: all writes and the GPU copy fit the retained fixture allocation.
        unsafe {
            std::ptr::write_bytes(cpu, 0, BYTES as usize);
            for (input, value) in [(first, first_value), (second, second_value), (last[0], expected[0]), (last[1], expected[1])] {
                cpu.add(offset(input).context("fixture address")? as usize).cast::<u32>().write(value);
            }
            // The same descriptor indices in another invocation address
            // different bytes. The two terminal DWORDs must never cross.
            for (input, value) in [(second, second_value), (last[0], !expected[0]), (last[1], !expected[1])] {
                let at = offset(input).context("second fixture address")?;
                ensure!(at + 4 <= BYTES / 2);
                cpu.add((BYTES / 2 + at) as usize).cast::<u32>().write(value);
            }
            let enhanced = producer.list7().context("Enhanced Barriers")?;
            crate::list::native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            producer.list.CopyBufferRegion(&buffer, 0, &upload, 0, BYTES);
            crate::list::native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
        }
        producer.changed_something();
        producer.close();
        host.execute(&[&producer, &prefix]);
        let mut proof = snapshot.take_proof().context("GPU prefix proof")?;
        let mut requested = Vec::new();
        resolve_chains(host, None, &mut [ChainJob::new(&mut proof, &stages, None)], 1, |_, _, _, _, input| {
            requested.push(input);
            source(input)
        }).with_context(|| format!("resolve dependent GPU offsets {requested:?}"))?;
        let rounds = &proof.rounds.0;
        ensure!(rounds.len() == 4 && rounds[0].1.submission < rounds[1].1.submission
            && rounds[1].1.submission < rounds[2].1.submission && rounds[2].1.submission == rounds[3].1.submission);
        ensure!(rounds[1].0.sources.iter().any(|source| source.input == second));
        ensure!(last.iter().all(|input| rounds[2..].iter().any(|(snapshot, _)|
            snapshot.sources.iter().any(|source| source.input == *input))));
        ensure!(last.map(|input| proof.observed(input)) == expected.map(Some));

        host.execute(&[&prefix]);
        let mut left = snapshot.take_proof().context("left prefix")?;
        host.execute(&[&prefix]);
        let mut right = snapshot.take_proof().context("right prefix")?;
        let before = crate::host::submissions().0;
        resolve_chains(host, None, &mut [
            ChainJob::new(&mut left, &stages, None), ChainJob::new(&mut right, &stages, None),
        ], 4, |i, _, _, _, input| {
            let mut s = source(input)?;
            if i == 1 {
                s.offset += BYTES / 2;
                s.address = s.offset;
            }
            Some(s)
        }).context("packed dependent helper levels")?;
        ensure!(crate::host::submissions() == (before + 2, before + 2));
        for (index, (a, b)) in left.rounds.0.iter().zip(&right.rounds.0).enumerate().skip(1) {
            ensure!(a.1.submission == before + index as u64 && a.1.submission == b.1.submission);
        }
        ensure!(last.map(|input| left.observed(input)) == expected.map(Some));
        ensure!(last.map(|input| right.observed(input)) == expected.map(|word| Some(!word)));
        #[cfg(feature = "diagnostics")]
        ensure!(left.helper_readbacks + right.helper_readbacks == 2);
        eprintln!("{name}: two invocations with identical slots, two levels, two shared readbacks, independent DWORDs");

        for changed in [false, true] {
            let check = host.new_list()?;
            if changed {
                let enhanced = check.list7().context("Enhanced Barriers")?;
                // SAFETY: copy an unrelated fixture DWORD over the final selector after its fence.
                unsafe {
                    crate::list::native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                    check.list.CopyBufferRegion(&buffer, offset(last[1]).context("final fixture offset")?, &upload, 0, 4);
                    crate::list::native_copy_barrier(enhanced, &buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                }
            }
            let guard = Guard::record(&check, &proof).context("whole-chain predicate")?;
            guard.record_result(&check);
            check.close();
            host.execute(&[&check]);
            ensure!(guard.matched() != changed, "whole-chain guard did not detect the last selector change");
        }
        eprintln!("{name}: three selector levels in three ordered submissions, offsets {} -> {} -> {:?}, final DWORDs {expected:08x?}, final-word change rejected",
            first.byte_offset, second.byte_offset, last.map(|input| input.byte_offset));
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}
