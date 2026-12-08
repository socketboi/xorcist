//! Ordered readback for the uniform raw inputs of a bindless access.
//! The 780M Thin trace at cd3cbbd0 reaches a GPU-written selector at
//! 0x3d22358. A recording captures the descriptor's host resource and the
//! Direct submission supplies the flight number. The list's fence retires
//! the readback before the queue can proceed past the protected operation.

use std::sync::{Arc, atomic::{AtomicU64, AtomicUsize, Ordering}};
use victory_shader::emit::bindless::{HeapRead, RawSelectorInput};
use windows::Win32::Graphics::Direct3D12::*;

use crate::{descriptor::{TableRecord, View}, gpu_va::GpuRead, host::HostList};

/// A temporary CBV's immutable native contents. The same allocation is
/// bound by the continuation, even when its native descriptor index changes.
pub(crate) struct BoundConstant {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) size: u32,
    pub(crate) stamp: (u64, [u32; 3]),
    pub(crate) upload: bool,
}

/// Owned bytes used by an aligned raw SRV in the selector prefix and Draw.
pub(crate) struct BoundRawView {
    pub(crate) buffer: ID3D12Resource,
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
    binding: Option<(TableRecord, Option<u32>)>,
    shadow: Option<Arc<crate::shadow::Shadow>>,
    mapped: Option<GpuRead>,
    constant: Option<Arc<BoundConstant>>,
    raw_view: Option<Arc<BoundRawView>>,
}

impl Source {
    pub(crate) fn disjoint_uav_buffer(&self, shadow: &crate::shadow::Shadow, address: u64, bytes: u64) -> bool {
        self.buffer != shadow.buffer
            && self.raw_view.as_ref().is_none_or(|view| view.shadow.buffer != shadow.buffer)
            && address.checked_add(bytes).is_some_and(|end| end <= self.address || self.address.saturating_add(4) <= address)
            && crate::host::disjoint_shader_buffer_sections(self.address, address, bytes)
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
        Some(Self { input, address: base.checked_add(word)?, buffer: constant.buffer.clone(), offset: start + word,
            binding: Some((binding, slot)), shadow: None, mapped: None, constant: Some(constant), raw_view: None })
    }

    pub(crate) fn resolve_raw_view(
        input: RawSelectorInput, heap: &crate::descriptor::Heap, slot: Option<u32>,
        handle: u64, view: &View, raw_view: Arc<BoundRawView>,
    ) -> Option<Self> {
        let binding = TableRecord::retain(heap, handle, view)?;
        let (address, bytes) = crate::descriptor::host::buffer_range(view)?;
        let offset = u64::from(input.byte_offset);
        if input.constant || (address, bytes) != (raw_view.address, raw_view.bytes)
            || binding.static_stamp()? != raw_view.stamp || !offset.is_multiple_of(4)
            || offset.checked_add(4)? > bytes
            || slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &raw_view.buffer, true))
        {
            return None;
        }
        Some(Self { input, address: address.checked_add(offset)?, buffer: raw_view.buffer.clone(), offset,
            binding: Some((binding, slot)), shadow: Some(raw_view.shadow.clone()), mapped: None,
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
        let offset = u64::from(input.byte_offset);
        if !offset.is_multiple_of(4) || offset.checked_add(4)? > bytes {
            tracing::debug!(target: "victory_gpu::htile_binding", ?input, base, bytes,
                "bindless selector is outside the bound view");
            return None;
        }
        let address = base.checked_add(offset)?;
        let (buffer, offset, shadow, mapped) = if crate::gpu_va::is_mapped_domain(address) {
            let (target, offset) = crate::gpu_va::resolve(address, 4)?;
            (target.buffer()?.clone(), offset, None, Some(GpuRead { target, offset, bytes: 4 }))
        } else {
            let shadow = if input.constant { crate::shadow::find(base, bytes)? }
                else { crate::descriptor::host::buffer_copy(view)?.0 };
            if shadow.left(address) < 4 || shadow.offset_in(address).is_none() {
                return None;
            }
            list.check_stencil_snapshot_read(address, &shadow);
            (shadow.buffer.clone(), shadow.offset(address), Some(shadow), None)
        };
        // SAFETY: this is the live resource just resolved from the view.
        let desc = unsafe { buffer.GetDesc() };
        // The proven shaders use the descriptor's byte offset directly.
        // A raw twin with a rounded-down base needs a different proof.
        let native_base = offset.checked_sub(u64::from(input.byte_offset))?;
        if slot.is_some_and(|slot| !binding.still_shows_buffer(slot, &buffer, !input.constant)) || !offset.is_multiple_of(4)
            || !native_base.is_multiple_of(if input.constant { 256 } else { 16 })
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset.checked_add(4)? > desc.Width
        {
            tracing::debug!(target: "victory_gpu::htile_binding", ?input, ?slot, native_base, offset, width = desc.Width,
                "dependent selector does not match the retained buffer binding");
            return None;
        }
        Some(Self { input, address, buffer, offset, binding: Some((binding, slot)), shadow, mapped, constant: None, raw_view: None })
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

    fn same_word(&self, other: &Self) -> bool {
        self.address == other.address && self.offset == other.offset
            && self.buffer == other.buffer
            && self.binding.as_ref().zip(other.binding.as_ref())
                .is_some_and(|((left, _), (right, _))| left.same_record(right))
    }

    fn copy_word(&self, list: &HostList, enhanced: &ID3D12GraphicsCommandList7, to: &ID3D12Resource, offset: u64) {
        let transition = self.constant.as_ref().is_none_or(|constant| !constant.upload);
        // SAFETY: validation bounded the read. The caller retains the source
        // and destination; owned upload buffers stay in GENERIC_READ.
        unsafe {
            if transition { crate::list::native_copy_barrier(enhanced, &self.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false); }
            list.list.CopyBufferRegion(to, offset, &self.buffer, self.offset, 4);
            if transition { crate::list::native_copy_barrier(enhanced, &self.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true); }
        }
    }
}

pub(crate) struct Snapshot {
    sources: Vec<Source>,
    readback: crate::texback::ReadBack,
    submission: AtomicU64,
    queue: AtomicUsize,
    descriptors: Vec<(u64, [u32; 3])>,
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
    rounds: Vec<(Arc<Snapshot>, FlightWords)>,
}

impl Proof {
    pub(crate) fn submission(&self) -> u64 {
        self.rounds[0].1.submission
    }

    fn extend(&mut self, next: Self) {
        self.rounds.extend(next.rounds);
    }

    fn samples(&self) -> impl Iterator<Item = (&Source, u32)> {
        self.rounds.iter().flat_map(|(snapshot, words)| snapshot.sources.iter().zip(words.values.iter().copied()))
    }

    fn observed(&self, input: RawSelectorInput) -> Option<u32> {
        self.samples().find_map(|(source, value)| (source.input == input).then_some(value))
    }

    pub(crate) fn resolve(&self, source: &Source) -> Option<u32> {
        self.samples().find_map(|(old, value)| old.same_word(source).then_some(value))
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
        self.samples().all(|(sample, _)| sources.iter().any(|source| sample.same_word(source)))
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
        for read in &self.reads {
            for input in read.pending_selectors(&self.user, self.gpu_conditions, &mut fetch)? {
                if !pending.contains(&input) { pending.push(input) }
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
                tracing::debug!(target: "victory_gpu::htile_binding", native, ?input,
                    "dependent selector has no retained table entry");
                return None;
            };
            // Only reuse a rebased view proved by the prefix's table records.
            if !proof.rounds[0].0.descriptors.iter().any(|&(at, stamp)| {
                at == handle && crate::descriptor::record_at(handle) == Some(stamp)
            }) {
                tracing::debug!(target: "victory_gpu::htile_binding", native, handle, ?input,
                    "dependent selector table entry no longer matches the prefix stamp");
                return None;
            }
            (handle, None)
        };
        let view = crate::descriptor::view(handle)?;
        if !input.constant && let Some(raw_view) = self.raw_views.get(&native) {
            return Source::resolve_raw_view(input, heap, slot, handle, &view, raw_view.clone());
        }
        if input.constant && slot.is_none()
            && matches!(view, View::Constant(address, _) if !crate::gpu_va::is_mapped_domain(address))
            && !crate::list::thin::on() && crate::console::current() == crate::console::Console::SeriesX
        {
            return Source::resolve_constant(input, heap, None, handle, &view, self.constants.get(&native)?.clone());
        }
        // A recycled dynamic slot supplies no evidence. Sample its stamped
        // guest view's GPU backing, then require the rebuilt raw slot to
        // resolve to this same descriptor and byte in the original Draw.
        let source = Source::resolve_backing(list, input, heap, slot, handle, &view);
        if source.is_none() {
            tracing::debug!(target: "victory_gpu::htile_binding", native, handle, ?input, ?view,
                "dependent selector backing could not be retained");
        }
        source
    }
}

/// One copy-only Direct submission per dependency level. The caller owns the
/// original Draw's FIFO turn throughout the walk.
fn resolve_chain(
    host: &crate::host::Host, proof: &mut Proof, stages: &[SelectorStage],
    mut source: impl FnMut(&HostList, &SelectorStage, &Proof, RawSelectorInput) -> Option<Source>,
) -> Option<()> {
    let max_rounds = if stages.iter().all(|stage| stage.gpu_conditions) {
        stages.iter().flat_map(|stage| &stage.reads).map(|read| read.selector_rounds(true)).max().unwrap_or(0)
    } else {
        3
    };
    loop {
        let mut pending = Vec::new();
        for stage in stages {
            for input in stage.pending(|input| proof.observed(input))? {
                if !pending.iter().any(|&(_, old)| input == old) { pending.push((stage, input)) }
            }
        }
        if pending.is_empty() { return Some(()) }
        if proof.rounds.len() >= max_rounds {
            tracing::debug!(target: "victory_gpu::htile_binding", max_rounds, count = pending.len(),
                "bindless selector dependencies exceeded the proven round count");
            return None;
        }
        proof.validate();
        let list = host.new_list().ok()?;
        let sources = pending.into_iter().map(|(stage, input)| {
            let resolved = source(&list, stage, proof, input);
            if resolved.is_none() {
                tracing::debug!(target: "victory_gpu::htile_binding", ?input, round = proof.rounds.len() + 1,
                    "could not retain a dependent bindless selector source");
            }
            resolved
        })
            .collect::<Option<Vec<_>>>()?;
        let snapshot = Snapshot::record(&list, sources, Vec::new())?;
        list.retain_mesh_proof(proof.clone(), Vec::new());
        list.close();
        host.execute_sync_internal(&list);
        proof.extend(snapshot.take_proof()?);
    }
}

pub(crate) fn resolve_mesh_chain(
    host: &crate::host::Host, proof: &mut Proof, stages: &[SelectorStage], heap: &crate::descriptor::Heap,
) -> Option<()> {
    resolve_chain(host, proof, stages, |list, stage, proof, input| stage.source(list, heap, proof, input))
}

const COMPARE: &str = r#"
ByteAddressBuffer observed : register(t0);
ByteAddressBuffer expected : register(t1);
RWByteAddressBuffer predicate : register(u0);
cbuffer Count : register(b0) { uint words; }
[RootSignature("SRV(t0), SRV(t1), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    uint difference = 0;
    for (uint i = 0; i < words; ++i)
        difference |= observed.Load(i * 4) ^ expected.Load(i * 4);
    predicate.Store2(0, uint2(difference == 0 ? 1 : 0, 0));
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
    result: crate::texback::ReadBack,
}

impl Guard {
    pub(crate) fn record(list: &HostList, proof: &Proof) -> Option<Self> {
        use crate::list::native_copy_barrier;
        let host = crate::host::host()?;
        let pipeline = compare_pipeline(host)?;
        let enhanced = list.list7()?;
        let values: Vec<_> = proof.samples().map(|(_, value)| value).collect();
        let words = u32::try_from(values.len()).ok()?;
        let bytes = u64::from(words) * 4;
        let actual = host.uav_buffer_now(bytes)?;
        let (expected, cpu) = host.upload_buffer_own(bytes)?;
        let predicate = host.uav_buffer_now(8)?;
        let result = host.read_back(8)?;
        // SAFETY: the private upload fits the expected words. All default
        // buffers are retained through execution and begin in COMMON.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), cpu.cast(), words as usize);
            native_copy_barrier(enhanced, &actual, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            for (i, (source, _)) in proof.samples().enumerate() {
                if let Some(read) = &source.mapped {
                    list.defer_native_read(read.clone());
                }
                source.copy_word(list, enhanced, &actual, (i as u64) * 4);
                list.keep(&source.buffer);
            }
            native_copy_barrier(enhanced, &actual, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            let sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
            let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
            crate::list::native_buffer_access(enhanced, &predicate, sync, access, false);
            list.list.SetPipelineState(&pipeline.pso);
            list.list.SetComputeRootSignature(&pipeline.root);
            list.list.SetComputeRootShaderResourceView(0, actual.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, expected.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(2, predicate.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(3, words, 0);
            list.list.Dispatch(1, 1, 1);
            crate::list::native_buffer_access(enhanced, &predicate, sync, access, true);
            crate::list::native_buffer_access(enhanced, &predicate, D3D12_BARRIER_SYNC_PREDICATION,
                D3D12_BARRIER_ACCESS_PREDICATION, false);
        }
        list.keep(&actual);
        list.keep(&expected);
        list.changed_something();
        Some(Self { predicate, result })
    }

    pub(crate) fn enable(&self, list: &HostList) {
        // SAFETY: the comparison published a naturally aligned 64-bit predicate.
        unsafe { list.list.SetPredication(&self.predicate, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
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
            list.list.CopyBufferRegion(self.result.resource(), 0, &self.predicate, 0, 8);
        }
    }

    pub(crate) fn matched(&self) -> bool {
        // SAFETY: the caller has synchronously retired this continuation.
        unsafe { self.result.data().cast::<u64>().read_unaligned() == 1 }
    }
}

impl Snapshot {
    pub(crate) fn record(list: &HostList, sources: Vec<Source>, descriptors: Vec<(u64, [u32; 3])>) -> Option<Arc<Self>> {
        if sources.is_empty() || list.is_native_compute() { return None }
        let enhanced = list.list7()?;
        let readback = crate::host::host()?.read_back((sources.len() as u64) * 4)?;
        list.flush_indirect();
        list.flush_mapped_depth();
        list.leave_mesh();
        for (i, source) in sources.iter().enumerate() {
            if let Some(read) = &source.mapped {
                // Native submission validates the reservation and waits for
                // its producer before this command list enters the queue.
                list.defer_native_read(read.clone());
            }
            source.copy_word(list, enhanced, readback.resource(), (i as u64) * 4);
        }
        list.changed_something();
        let snapshot = Arc::new(Self {
            sources, readback, submission: AtomicU64::new(0), descriptors,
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
        for source in &self.sources {
            source.validate();
            mappings.push(source.mapped.as_ref().map(|read| {
                let generation = read.target.generation_at(read.offset).unwrap_or_else(||
                    crate::host::fail(format_args!("bindless selector has no backing at {:#x}", source.address)));
                tracing::trace!(target: "victory_gpu::htile_binding", submission,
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

    pub(crate) fn take_proof(self: &Arc<Self>) -> Option<Proof> {
        let words = self.words.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        Some(Proof { rounds: vec![(self.clone(), words)] })
    }

    pub(crate) fn retire(&self) {
        let submission = self.submission.load(Ordering::Acquire);
        if submission == 0 || crate::host::made_host().is_none_or(|host| {
            // SAFETY: this queries the live device.
            unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        }) {
            crate::host::fail(format_args!("bindless selector readback has no completed GPU submission"));
        }
        let mut words = Vec::with_capacity(self.sources.len());
        for (i, source) in self.sources.iter().enumerate() {
            // SAFETY: the submission fence has retired the entire readback
            // copy and the recording cannot reuse it while it is in flight.
            let value = unsafe { self.readback.data().cast::<u32>().add(i).read_unaligned() };
            words.push(value);
            tracing::debug!(target: "victory_gpu::htile_binding", submission,
                descriptor_index = source.input.descriptor_index, address = format_args!("{:#x}", source.address),
                backing = source.shadow.as_ref().map(|shadow| shadow.id()), value = format_args!("{value:#010x}"),
                "read ordered GPU bindless selector");
            #[cfg(test)]
            self.observations.lock().unwrap_or_else(|e| e.into_inner()).push((submission, value));
        }
        let mappings = self.mappings.lock().unwrap_or_else(|e| e.into_inner()).clone();
        *self.words.lock().unwrap_or_else(|e| e.into_inner()) = Some(FlightWords { submission, values: words, mappings });
        self.submission.store(0, Ordering::Release);
    }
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
    let (reused, index) = SparseSlots::reserve(heap, 1).context("recycled table entry")?;
    assert_eq!(index, slot);
    native.make_null(index);
    let prefix = host.new_list()?;
    let snapshot = Snapshot::record(&prefix, vec![source], vec![stamp]).context("selector checkpoint")?;
    prefix.close();
    host.execute(&[&prefix]);
    let proof = snapshot.take_proof().context("completed selector checkpoint")?;
    assert_eq!(proof.observed(input), Some(value));
    let (resumed, next) = SparseSlots::reserve(heap, 1).context("continuation slot")?;
    assert_ne!(next, slot);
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
    drop((reused, resumed));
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
    let buffer = host.uav_buffer_now(bytes).context("owned aligned buffer")?;
    let prefix = host.new_list()?;
    shadow.refresh(&prefix, address, bytes);
    crate::draw::copy_aligned_srv(&prefix, &shadow.buffer, offset, &buffer, bytes);
    prefix.keep(&buffer);
    let raw_view = Arc::new(BoundRawView { buffer, address, bytes, stamp, shadow });
    let (lease, slot) = SparseSlots::reserve(heap, 1).context("private table entry")?;
    ensure!(native.buffer_copy_at(slot, &view, &raw_view.buffer, 0));
    let input = RawSelectorInput { descriptor_index: slot, byte_offset: 128, constant: false };
    let mut source = Source::resolve_raw_view(input, heap, Some(slot), handle, &view, raw_view.clone())
        .context("bound aligned SRV")?;
    source.release_probe_slot(|_, index| index == slot);
    drop(lease);
    let (reused, index) = SparseSlots::reserve(heap, 1).context("recycled SRV entry")?;
    assert_eq!(index, slot);
    native.make_null(index);
    let snapshot = Snapshot::record(&prefix, vec![source], vec![stamp]).context("selector checkpoint")?;
    prefix.close();
    host.execute(&[&prefix]);
    let proof = snapshot.take_proof().context("completed selector checkpoint")?;
    assert_eq!(proof.observed(input), Some(expected));

    let (resumed, next) = SparseSlots::reserve(heap, 1).context("continuation slot")?;
    let retained = proof.raw_view(stamp).context("retained aligned backing")?;
    ensure!(native.buffer_copy_at(next, &view, &retained.buffer, 0));
    let source = Source::resolve_raw_view(RawSelectorInput { descriptor_index: next, ..input },
        heap, Some(next), handle, &view, retained).context("rebound aligned SRV")?;
    assert_eq!(proof.resolve(&source), Some(expected));
    let continuation = host.new_list()?;
    let guard = Guard::record(&continuation, &proof).context("selector GPU guard")?;
    continuation.retain_mesh_proof(proof, vec![source]);
    guard.record_result(&continuation);
    continuation.close();
    host.execute(&[&continuation]);
    assert!(guard.matched());
    words[4] = 0;
    descriptor::create_placed_srv(std::ptr::null(), &resource, &words, handle);
    let replacement = descriptor::view(handle).context("replacement guest SRV")?;
    assert!(Source::resolve_raw_view(input, heap, None, handle, &replacement, raw_view).is_none());
    drop((reused, resumed));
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
    let snapshot = Snapshot::record(&list, vec![Source {
        input: RawSelectorInput { descriptor_index: 3436020, byte_offset: ADDRESS as u32, constant: false },
        address: ADDRESS, buffer: buffer.clone(), offset: ADDRESS,
        binding: None, shadow: None, mapped: None, constant: None, raw_view: None,
    }], Vec::new()).context("bindless readback recording")?;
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
        let (submission, observed) = observations[i];
        ensure!(submission > previous_submission && observed == value, "submission {submission} read {observed:#x}, expected {value:#x}");
        previous_submission = submission;
        eprintln!("{name} submission {submission}, selector {ADDRESS:#x} = {observed:#010x}");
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
    use victory_shader::emit;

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
        Some(Source { input, address: offset, buffer: buffer.clone(), offset, binding: None,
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
        resolve_chain(host, &mut proof, &stages, |_, _, _, input| {
            requested.push(input);
            source(input)
        }).with_context(|| format!("resolve dependent GPU offsets {requested:?}"))?;
        let rounds = &proof.rounds;
        ensure!(rounds.len() == 3 && rounds.windows(2).all(|pair| pair[0].1.submission < pair[1].1.submission));
        ensure!(rounds[1].0.sources.iter().any(|source| source.input == second));
        ensure!(last.iter().all(|input| rounds[2].0.sources.iter().any(|source| source.input == *input)));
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
        eprintln!("{name}: three ordered selector rounds, offsets {} -> {} -> {:?}, final DWORDs {expected:08x?}, final-word change rejected",
            first.byte_offset, second.byte_offset, last.map(|input| input.byte_offset));
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}
