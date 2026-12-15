//! Ordered readback for the uniform raw inputs of a bindless access.
//! The 780M Thin trace at cd3cbbd0 reaches a GPU-written selector at
//! 0x3d22358. A recording captures the descriptor's host resource and the
//! Direct submission supplies the flight number. The list's fence retires
//! the readback before the queue can proceed past the protected operation.

use std::{collections::{HashMap, HashSet}, sync::{Arc, atomic::{AtomicU64, AtomicUsize, Ordering}}};
use xorcist_shader::emit::bindless::{HeapRead, RawSelectorInput};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::{descriptor::{TableRecord, View}, gpu_va::GpuRead, host::HostList};

/// Bound the commands, retained views, and readback bytes in one selector
/// submission. Each dependency level can consume any number of batches.
pub(crate) const BATCH_WORDS: usize = 1024;

/// A temporary CBV's immutable native contents. The same allocation is
/// bound by the continuation, even when its native descriptor index changes.
pub(crate) struct BoundConstant {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) size: u32,
    pub(crate) stamp: (u64, [u32; 3]),
    pub(crate) upload: bool,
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

impl Source {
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
            binding: Some((binding, slot)), shadow: None, mapped: None, constant: Some(constant), raw_view: None })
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
            constant: None, raw_view: Some(raw_view) })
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
        if query || zero {
            // A bounded raw descriptor determines its length and returns zero out of bounds.
            // Root descriptors and CBVs have different bounds contracts.
            use xorcist_shader::emit::bindless::HeapReadKind;
            let raw = crate::descriptor::host::matches_bindless_table_entry(view, HeapReadKind::Raw);
            let twin = heap.host()?.has_raw_twins() && crate::descriptor::host::structured_srv_for_raw_twin(view);
            if input.constant || bytes < 4 || !bytes.is_multiple_of(4) || !(raw || twin) { return None }
        }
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
        if slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &buffer, !input.constant)) || !offset.is_multiple_of(4)
            || !native_base.is_multiple_of(if input.constant { 256 } else { 16 })
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset.checked_add(4)? > desc.Width
        {
            tracing::debug!(target: "xorcist_gpu::htile_binding", ?input, ?slot, native_base, offset, width = desc.Width,
                "dependent selector does not match the retained buffer binding");
            return None;
        }
        Some(Self { input, address, buffer, offset, known, binding: Some((binding, slot)), shadow, mapped, constant: None, raw_view: None })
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
        if source.known.is_none() && source.constant.as_ref().is_none_or(|constant| !constant.upload)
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
    readback: crate::texback::ReadBack,
    readback_words: Vec<usize>,
    submission: AtomicU64,
    queue: AtomicUsize,
    mappings: std::sync::Mutex<Vec<Option<(u64, u64)>>>,
    words: std::sync::Mutex<Option<FlightWords>>,
    #[cfg(test)]
    observations: std::sync::Mutex<Vec<(u64, u32)>>,
}

#[derive(Clone)]
struct FlightWords {
    submission: u64,
    values: Vec<u32>,
    mappings: Vec<Option<(u64, u64)>>,
}

#[derive(Clone)]
pub(crate) struct Proof {
    // The continuation needs the stamped sources and observed words.
    // Only the original recording owns its repeatable GPU destination.
    rounds: Vec<(Arc<SnapshotInputs>, Arc<FlightWords>)>,
    by_input: HashMap<RawSelectorInput, u32>,
    by_word: HashMap<SelectorWord, u32>,
}

impl Proof {
    pub(crate) fn submission(&self) -> u64 {
        self.rounds[0].1.submission
    }

    fn extend(&mut self, next: Self) {
        self.rounds.extend(next.rounds);
        for (input, value) in next.by_input { self.by_input.entry(input).or_insert(value); }
        for (word, value) in next.by_word { self.by_word.entry(word).or_insert(value); }
    }

    fn samples(&self) -> impl Iterator<Item = (&Source, u32)> {
        self.rounds.iter().flat_map(|(snapshot, words)| snapshot.sources.iter().zip(words.values.iter().copied()))
    }

    fn observed(&self, input: RawSelectorInput) -> Option<u32> {
        self.by_input.get(&input).copied()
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
            tracing::warn!(index, ?source.input, address = format_args!("{:#x}", source.address),
                word = format_args!("{value:#010x}"), ?neighbours, "ordered selector at sparse texture miss");
        }
    }

    pub(crate) fn resolve(&self, source: &Source) -> Option<u32> {
        self.by_word.get(&source.word()?).copied()
    }

    pub(crate) fn constant(&self, stamp: (u64, [u32; 3])) -> Option<Arc<BoundConstant>> {
        self.samples().find_map(|(source, _)| source.constant.as_ref()
            .filter(|constant| constant.stamp == stamp).cloned())
    }

    pub(crate) fn raw_view(&self, stamp: (u64, [u32; 3])) -> Option<Arc<BoundRawView>> {
        self.samples().find_map(|(source, _)| source.raw_view.as_ref()
            .filter(|view| view.stamp == stamp).cloned())
    }

    pub(crate) fn consumed_by(&self, sources: &[Source]) -> bool {
        let consumed: HashSet<_> = sources.iter().filter_map(Source::word).collect();
        self.samples().all(|(sample, _)| sample.word().is_some_and(|key| consumed.contains(&key)))
    }

    pub(crate) fn validate(&self) {
        for (snapshot, words) in &self.rounds {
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

/// Original stage data for the archived dependent selector expressions.
/// A rebased slot can expire at the prefix fence, so keep its guest handle.
pub(crate) struct SelectorStage {
    pub(crate) user: Vec<u32>,
    pub(crate) reads: Vec<HeapRead>,
    pub(crate) rebased: Vec<(u32, u64)>,
    pub(crate) constants: std::collections::BTreeMap<u32, Arc<BoundConstant>>,
    pub(crate) raw_views: std::collections::BTreeMap<u32, Arc<BoundRawView>>,
    pub(crate) gpu_conditions: bool,
}

impl SelectorStage {
    fn pending(&self, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>) -> Option<Vec<RawSelectorInput>> {
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        for read in &self.reads {
            for input in read.pending_selectors(&self.user, self.gpu_conditions, &mut fetch)? {
                if seen.insert(input) { pending.push(input) }
            }
        }
        Some(pending)
    }

    fn source(&self, list: &HostList, heap: &crate::descriptor::Heap, proof: &Proof, input: RawSelectorInput) -> Option<Source> {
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
            if !proof.rounds[0].0.descriptors.iter().any(|&(at, stamp)| {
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

/// Copy-only Direct submissions in the original Draw's FIFO turn. Carry
/// that guest queue into the native submission so reads of a physical
/// depth/stencil plane can prove their earlier producer in that queue.
fn resolve_chain(
    host: &crate::host::Host, guest: Option<usize>, proof: &mut Proof, stages: &[SelectorStage], batch_words: usize,
    mut source: impl FnMut(&HostList, &SelectorStage, &Proof, RawSelectorInput) -> Option<Source>,
) -> Option<()> {
    let max_rounds = if stages.iter().all(|stage| stage.gpu_conditions) {
        // The guest prefix records at most one batch. The first helper
        // turn can finish that same dependency level before advancing.
        stages.iter().flat_map(|stage| &stage.reads).map(|read| read.selector_rounds(true)).max().unwrap_or(0) + 1
    } else {
        3
    };
    let mut level = 1;
    let mut helper: Option<HostList> = None;
    loop {
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        for stage in stages {
            for input in stage.pending(|input| proof.observed(input))? {
                if seen.insert(input) { pending.push((stage, input)) }
            }
        }
        if pending.is_empty() {
            if let Some(list) = helper { crate::list::recycle_direct_helper(list); }
            return Some(());
        }
        if level >= max_rounds {
            tracing::debug!(target: "xorcist_gpu::htile_binding", max_rounds, count = pending.len(),
                "bindless selector dependencies exceeded the proven round count");
            return None;
        }
        for batch in pending.chunks(batch_words) {
            proof.validate();
            if let Some(list) = &helper {
                list.reset();
            } else {
                helper = Some(crate::list::direct_helper(host).ok()?);
            }
            let list = helper.as_ref()?;
            let sources = batch.iter().map(|&(stage, input)| {
                let resolved = source(list, stage, proof, input);
                if resolved.is_none() {
                    tracing::debug!(target: "xorcist_gpu::htile_binding", ?input, level,
                        "could not retain a dependent bindless selector source");
                }
                resolved
            }).collect::<Option<Vec<_>>>()?;
            let snapshot = Snapshot::record(list, sources, Vec::new())?;
            list.retain_mesh_proof(proof.clone(), Vec::new());
            list.close();
            host.execute_sync_direct(list, guest);
            proof.extend(snapshot.take_proof()?);
        }
        level += 1;
    }
}

pub(crate) fn resolve_mesh_chain(
    host: &crate::host::Host, guest: usize, proof: &mut Proof, stages: &[SelectorStage], heap: &crate::descriptor::Heap,
) -> Option<()> {
    resolve_chain(host, Some(guest), proof, stages, BATCH_WORDS, |list, stage, proof, input| stage.source(list, heap, proof, input))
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
        // SAFETY: the shader carries its root signature. Both inputs live
        // through synchronous pipeline creation.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).ok()?;
            Some(ComparePipeline { root, pso })
        }
    }).as_ref()
}

/// GPU comparison in the resumed list. Predication applies only to the
/// original draw. No command released from its queue turn can overtake it.
pub(crate) struct Guard {
    predicate: ID3D12Resource,
    actual: ID3D12Resource,
    result: crate::texback::ReadBack,
    sparse_check: std::cell::Cell<bool>,
}

impl Guard {
    pub(crate) fn record(list: &HostList, proof: &Proof) -> Option<Self> {
        use crate::list::native_copy_barrier;
        let host = crate::host::host()?;
        let pipeline = compare_pipeline(host)?;
        let enhanced = list.list7()?;
        // The stamped descriptor determines any known extent and out-of-view
        // zero. The guard rereads only words that depend on GPU contents.
        let mut samples: Vec<_> = proof.samples().filter(|(source, _)| source.known.is_none()).collect();
        samples.sort_unstable_by_key(|(source, _)| (source.buffer.as_raw() as usize, source.offset));
        let words = u32::try_from(samples.len()).ok()?;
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
        let (actual, predicate) = list.selector_guard_scratch(bytes.max(4))?;
        let (expected, expected_at, cpu) = list.scratch_at(u64::from(words + 1) * 8)?;
        let result = list.native_direct_read_back(12)?;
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
        Some(Self { predicate, actual, result, sparse_check: std::cell::Cell::new(false) })
    }

    pub(crate) fn sparse_check_address(&self, list: &HostList) -> Option<u64> {
        if !self.sparse_check.get() {
            let enhanced = list.list7()?;
            let (zero, offset, cpu) = list.scratch_at(4)?;
            // SAFETY: the comparison has finished reading this scratch
            // buffer before the draw uses its first word as a failure flag.
            unsafe {
                cpu.cast::<u32>().write_unaligned(0);
                crate::list::native_copy_barrier(enhanced, &self.actual, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                list.list.CopyBufferRegion(&self.actual, 0, &zero, offset, 4);
                crate::list::native_copy_barrier(enhanced, &self.actual, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                crate::list::native_buffer_access(enhanced, &self.actual, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, false);
            }
            self.sparse_check.set(true);
        }
        // SAFETY: the list retains the ordered scratch allocation.
        Some(unsafe { self.actual.GetGPUVirtualAddress() })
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
                crate::list::native_buffer_access(enhanced, &self.actual, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
                crate::list::native_copy_barrier(enhanced, &self.actual, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                list.list.CopyBufferRegion(self.result.resource(), self.result.offset() + 8, &self.actual, 0, 4);
                crate::list::native_copy_barrier(enhanced, &self.actual, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            }
        }
    }

    pub(crate) fn matched(&self) -> bool {
        // SAFETY: the caller has synchronously retired this continuation.
        unsafe { self.result.data().cast::<u64>().read_unaligned() == 0 }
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
}

pub(crate) fn unarmed_sparse_check_address() -> Option<u64> {
    static BUFFER: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    let buffer = BUFFER.get_or_init(|| crate::host::host()?.uav_buffer_now(4)).as_ref()?;
    // SAFETY: this resource lives for the process. Unarmed graphics draws
    // issue only neutral atomics to it on the Direct queue, with no readers.
    Some(unsafe { buffer.GetGPUVirtualAddress() })
}

impl Snapshot {
    pub(crate) fn record(list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>) -> Option<Arc<Self>> {
        if sources.is_empty() || list.is_native_compute() { return None }
        let enhanced = list.list7()?;
        let mut words: Vec<_> = sources.iter().enumerate().filter(|(_, source)| source.known.is_none()).collect();
        words.sort_unstable_by_key(|(_, source)| (source.buffer.as_raw() as usize, source.offset));
        let mut readback_words = vec![0; sources.len()];
        let mut copies: Vec<(&Source, u64, u64)> = Vec::new();
        let mut bytes = 0;
        for (index, source) in words {
            // Chain traversal usually visits a record's fields out of order.
            // Pack contiguous and repeated words without reading any gap or
            // changing the proof's descriptor order.
            if let Some((first, to, length)) = copies.last_mut()
                && first.buffer == source.buffer && source.offset - first.offset <= *length
            {
                let offset = source.offset - first.offset;
                readback_words[index] = (*to + offset) as usize / 4;
                *length = (*length).max(offset + 4);
                bytes = *to + *length;
            } else {
                readback_words[index] = bytes as usize / 4;
                copies.push((source, bytes, 4));
                bytes += 4;
            }
        }
        let readback = list.native_direct_read_back(bytes.max(4)).or_else(|| {
            tracing::warn!(bytes, "could not allocate mesh selector readback");
            None
        })?;
        tracing::trace!(sources = sources.len(), copies = copies.len(), bytes, "recorded bindless selector readback");
        list.flush_indirect();
        list.flush_mapped_depth();
        list.leave_mesh();
        let transitioned = begin_source_copies(enhanced, sources.iter());
        for source in &sources {
            if source.known.is_none() && let Some(read) = &source.mapped {
                // Native submission validates the reservation and waits for
                // its producer before this command list enters the queue.
                list.defer_native_read(read.clone());
            }
        }
        for (source, to, bytes) in copies {
            // SAFETY: every byte in a run is a validated source DWORD, and
            // the destination lies in the leased readback range.
            unsafe { list.list.CopyBufferRegion(readback.resource(), readback.offset() + to,
                &source.buffer, source.offset, bytes) };
        }
        end_source_copies(enhanced, transitioned);
        list.changed_something();
        let snapshot = Arc::new(Self {
            inputs: Arc::new(SnapshotInputs { sources, descriptors }),
            readback, readback_words, submission: AtomicU64::new(0),
            queue: AtomicUsize::new(0),
            words: Default::default(), mappings: Default::default(),
            #[cfg(test)]
            observations: Default::default(),
        });
        list.set_bindless_snapshot(snapshot.clone());
        Some(snapshot)
    }

    pub(crate) fn begin(&self, submission: u64) {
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
        let words = self.words.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let mut by_input = HashMap::with_capacity(words.values.len());
        let mut by_word = HashMap::with_capacity(words.values.len());
        for (source, &value) in self.inputs.sources.iter().zip(&words.values) {
            by_input.entry(source.input).or_insert(value);
            if let Some(word) = source.word() { by_word.entry(word).or_insert(value); }
        }
        Some(Proof { rounds: vec![(self.inputs.clone(), Arc::new(words))], by_input, by_word })
    }

    pub(crate) fn retire(&self) {
        let submission = self.submission.load(Ordering::Acquire);
        if submission == 0 || crate::host::made_host().is_none_or(|host| {
            // SAFETY: this queries the live device.
            unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        }) {
            crate::host::fail(format_args!("bindless selector readback has no completed GPU submission"));
        }
        let mut words = Vec::with_capacity(self.inputs.sources.len());
        for (source, &word) in self.inputs.sources.iter().zip(&self.readback_words) {
            let value = if let Some(value) = source.known { value } else {
                // SAFETY: the fence retired the copy of this word and the
                // recording cannot reuse it while it is in flight.
                unsafe { self.readback.data().cast::<u32>().add(word).read_unaligned() }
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
        *self.words.lock().unwrap_or_else(|e| e.into_inner()) = Some(FlightWords { submission, values: words, mappings });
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
    let count = 65_536u32;
    let bytes = u64::from(count) * 16;
    let buffer = host.uav_buffer_now(bytes).context("selector records")?;
    let (upload, cpu) = host.upload_buffer_own(bytes).context("fixture upload")?;
    let sources = (0..count).map(|record| {
        let byte_offset = record * 16 + 12;
        let offset = u64::from(byte_offset);
        Source {
            input: RawSelectorInput { descriptor_index: 7, byte_offset, constant: false },
            address: offset, buffer: buffer.clone(), offset, known: None,
            binding: None, shadow: None, mapped: None, constant: None, raw_view: None,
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
    let proof = Proof {
        rounds: vec![(Arc::new(SnapshotInputs { sources, descriptors: Vec::new() }),
            Arc::new(FlightWords { submission: 0, values: expected, mappings: Vec::new() }))],
        by_input: HashMap::new(), by_word: HashMap::new(),
    };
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
    host.execute(&[&recorded[0].0, &recorded[1].0, &recorded[2].0]);
    for (_, guard, changed, missing) in &recorded {
        ensure!(guard.matched() != *changed, "packed guard result disagrees with last selector change");
        ensure!(guard.missing_sparse_texture() == missing.map(|index| (index, "TextureCube")),
            "wrong missing cube index or dimension in draw status");
    }
    host.execute(&[&recorded[0].0]);
    ensure!(recorded[0].1.matched(), "replayed packed guard lost its input records");
    ensure!(recorded[0].1.missing_sparse_texture().is_none(), "replayed guard kept a previous cube status");
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    eprintln!("checked {count} selectors across {bytes} bytes, including mismatch on the last record");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 and enhanced barriers"]
fn direct_selector_reads_retained_cbv_after_private_slot_is_recycled() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::descriptor::{self, SparseSlots};
    crate::console::set(crate::console::Console::SeriesX);
    ensure!(!crate::list::thin::on());
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software);
    let _ = host.log_messages();
    let (guest, handle) = descriptor::test_view_heap(2);
    let heap = descriptor::heap(guest);
    let native = heap.host().context("native view heap")?;
    let memory = [0u32; 64];
    let address = memory.as_ptr() as u64;
    let guest_cbv = |address: u64, size| descriptor::create_cbv(std::ptr::null(),
        &[address as u32, (address >> 32) as u32, size, 0], handle);
    guest_cbv(address, 256);
    let view = descriptor::view(handle).context("guest CBV")?;
    let stamp = (handle, descriptor::record_at(handle).context("guest CBV stamp")?);
    let value = 0x1234_abcd;
    let (upload, cpu) = host.upload_buffer_own(512).context("native CBV storage")?;
    // SAFETY: the upload spans the CBV at offset 256 and its selector at offset 32.
    let gpu = unsafe {
        std::ptr::write_bytes(cpu, 0, 512);
        cpu.add(288).cast::<u32>().write(value);
        upload.GetGPUVirtualAddress() + 256
    };
    let constant = Arc::new(BoundConstant { buffer: upload, gpu, size: 256, stamp, upload: true });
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
    let prefix = host.new_list()?;
    let snapshot = Snapshot::record(&prefix, vec![source], vec![stamp]).context("selector checkpoint")?;
    prefix.close();
    host.execute(&[&prefix]);
    let proof = snapshot.take_proof().context("completed selector checkpoint")?;
    assert_eq!(proof.observed(input), Some(value));
    let (resumed, next) = SparseSlots::reserve(heap, 1).context("continuation slot")?;
    let actual = proof.constant(stamp).context("retained CBV must reach continuation")?;
    native.constant_at(next, &actual.buffer, actual.gpu, actual.size);
    let source = Source::resolve_constant(RawSelectorInput { descriptor_index: next, ..input }, heap, Some(next), handle, &view, actual)
        .context("rebound continuation CBV")?;
    assert_eq!(proof.resolve(&source), Some(value));
    let continuation = host.new_list()?;
    let guard = Guard::record(&continuation, &proof).context("selector GPU guard")?;
    continuation.retain_mesh_proof(proof, vec![source]);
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
#[test]
#[ignore = "requires native Direct D3D12 and enhanced barriers"]
fn direct_selector_reads_the_aligned_srv_after_private_slot_is_recycled() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::descriptor::{self, SparseSlots};

    crate::console::set(crate::console::Console::SeriesX);
    ensure!(!crate::list::thin::on());
    let host = crate::host::host().context("native D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software);
    let _ = host.log_messages();
    #[repr(align(16))]
    struct Memory([u32; 100]);
    struct Registration(u64);
    impl Drop for Registration {
        fn drop(&mut self) { crate::shadow::unregister(self.0 as usize, self.0); }
    }
    let mut memory = Box::new(Memory([0; 100]));
    let expected = 0x8123_abcd;
    memory.0[57] = expected;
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
    let outside = RawSelectorInput { byte_offset: 300, ..input };
    let extent = RawSelectorInput { byte_offset: u32::MAX, ..input };
    let source = Source::resolve_raw_view(input, heap, handle, &view, raw_view.clone())
        .context("canonical selector without an aligned allocation")?;
    let zero = Source::resolve_raw_view(outside, heap, handle, &view, raw_view.clone())
        .context("DWORD just outside the aligned view")?;
    let size = Source::resolve_raw_view(extent, heap, handle, &view, raw_view.clone())
        .context("stamped raw view extent")?;
    drop(lease);
    native.make_null(slot);
    let snapshot = Snapshot::record(&prefix, vec![source, zero, size], vec![stamp]).context("selector checkpoint")?;
    prefix.close();
    host.execute(&[&prefix]);
    let proof = snapshot.take_proof().context("completed selector checkpoint")?;
    assert_eq!(proof.observed(input), Some(expected));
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
    let zero = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..outside },
        heap, handle, &view, retained.clone()).context("rebound out-of-bounds DWORD")?;
    let size = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..extent },
        heap, handle, &view, retained).context("rebound raw view extent")?;
    assert_eq!(proof.resolve(&source), Some(expected));
    assert_eq!(proof.resolve(&zero), Some(0));
    assert_eq!(proof.resolve(&size), Some(300));
    let guard = Guard::record(&continuation, &proof).context("selector GPU guard")?;
    continuation.retain_mesh_proof(proof, vec![source, zero, size]);
    guard.record_result(&continuation);
    continuation.close();
    host.execute(&[&continuation]);
    assert!(guard.matched());
    words[4] = 0;
    descriptor::create_placed_srv(std::ptr::null(), &resource, &words, handle);
    let replacement = descriptor::view(handle).context("replacement guest SRV")?;
    assert!(Source::resolve_raw_view(input, heap, handle, &replacement, raw_view).is_none());
    drop(resumed);
    descriptor::test_release_heap(guest);
    ensure!(host.log_messages().is_none(), "D3D12 debug-layer messages during raw snapshot");
    eprintln!("{adapter}: retained unaligned guest SRV selector {expected:#010x} across slot recycling and continuation fence");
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
        binding: None, shadow: None, mapped: None, constant: None, raw_view: None,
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
#[ignore = "requires Radeon 780M and both archived graphics shaders in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn radeon_780m_resolves_archived_dependent_selector_chain() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use xorcist_shader::emit;

    let host = crate::host::host().context("D3D12 host")?;
    let (name, software) = host.adapter_name().context("selected adapter")?;
    ensure!(name.contains("780M") && !software, "expected Radeon 780M hardware, got {name}");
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
        Ok(SelectorStage { user, reads, rebased: Vec::new(), constants: Default::default(), raw_views: Default::default(), gpu_conditions: false })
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
            shadow: None, mapped: None, constant: None, raw_view: None })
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
        resolve_chain(host, None, &mut proof, &stages, 1, |_, _, _, input| {
            requested.push(input);
            source(input)
        }).with_context(|| format!("resolve dependent GPU offsets {requested:?}"))?;
        let rounds = &proof.rounds;
        ensure!(rounds.len() == 4 && rounds.windows(2).all(|pair| pair[0].1.submission < pair[1].1.submission));
        ensure!(rounds[1].0.sources.iter().any(|source| source.input == second));
        ensure!(last.iter().all(|input| rounds[2..].iter().any(|(snapshot, _)|
            snapshot.sources.iter().any(|source| source.input == *input))));
        ensure!(last.map(|input| proof.observed(input)) == expected.map(Some));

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
        eprintln!("{name}: three selector levels in four ordered submissions, offsets {} -> {} -> {:?}, final DWORDs {expected:08x?}, final-word change rejected",
            first.byte_offset, second.byte_offset, last.map(|input| input.byte_offset));
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}
