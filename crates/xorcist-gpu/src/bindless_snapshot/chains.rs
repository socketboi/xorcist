//! Run dependent selector reads on the Direct queue while the first-level
//! snapshot is in flight. Only the continuation's exact admission can use
//! the returned bytes, and those words then enter the Draw's normal guard.

use super::*;
use crate::descriptor::SparseSlots;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
use xorcist_shader::emit::bindless::{HeapReadKind, RawChainAddress, RawChainBound, RawRecordScan};

const MAX_RECORDS: usize = CONTINUATION_BATCH_WORDS;
const JOB_BYTES: usize = 32;
const STEP_BYTES: usize = 64;
const SCAN_BYTES: usize = 48;
const GUARD_BYTES: usize = 16;
const SHADER: &str = r#"
ByteAddressBuffer records : register(t0);
RWByteAddressBuffer results : register(u0);
cbuffer Bounds : register(b0) { uint count; uint stepsOffset; uint scanRecords; }
uint load_bounded(ByteAddressBuffer source, uint bias, uint bytes, uint offset) {
    if (offset >= bytes) return 0;
    return source.Load(bias + offset);
}
void scan_record(uint3 lane) {
    uint address = stepsOffset + lane.y * 48;
    uint4 view = records.Load4(address);
    uint4 plan = records.Load4(address + 16);
    uint guardCount = records.Load(address + 32);
    if (lane.x >= view.w) return;
    ByteAddressBuffer source = ResourceDescriptorHeap[NonUniformResourceIndex(view.x)];
    uint base = lane.x * plan.x;
    uint result = (plan.z + lane.x * (guardCount + 2)) * 4;
    bool selected = true;
    for (uint g = 0; g < guardCount; ++g) {
        uint4 test = records.Load4(plan.w + 16 * g);
        uint word = load_bounded(source, view.y, view.z, base + test.x);
        results.Store(result + 4 * g, word);
        selected = selected && (((word >> test.y) == test.z) == (test.w != 0));
    }
    uint value = 0;
    if (selected) value = load_bounded(source, view.y, view.z, base + plan.y);
    results.Store2(result + 4 * guardCount, uint2(selected ? 1 : 0, value));
}
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0), RootConstants(num32BitConstants=3,b0)")]
[numthreads(64,1,1)]
void main(uint3 lane : SV_DispatchThreadID) {
    if (scanRecords != 0) {
        scan_record(lane);
        return;
    }
    if (lane.x >= count) return;
    uint address = 32 * lane.x;
    uint4 firstView = records.Load4(address);
    uint2 path = records.Load2(address + 16);
    ByteAddressBuffer first = ResourceDescriptorHeap[NonUniformResourceIndex(firstView.x)];
    uint word = first.Load(firstView.y + firstView.z);
    uint result = firstView.w * 4;
    results.Store(result, word);
    result += 4;
    for (uint hop = 0; hop < path.y; ++hop) {
        uint step = stepsOffset + 64 * (path.x + hop);
        uint4 view = records.Load4(step);
        uint4 a = records.Load4(step + 16);
        uint4 b = records.Load4(step + 32);
        uint4 bound = records.Load4(step + 48);
        ByteAddressBuffer source = ResourceDescriptorHeap[NonUniformResourceIndex(view.x)];
        uint elements = b.w == 0 ? 1 : min(word + bound.x, bound.y) + bound.z;
        for (uint i = 0; i < elements; ++i) {
            uint input = (b.w == 0 ? word : i) & a.x;
            uint offset = ((input * a.w + b.x) & b.y) + b.z;
            uint value = 0;
            if (a.z != 0 && input == a.y) offset = 0xffffffff;
            else if (offset < view.z) value = source.Load(view.y + offset);
            results.Store2(result, uint2(offset, value));
            result += 8;
            word = value;
        }
    }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Hop {
    view: usize,
    address: RawChainAddress,
    bound: Option<RawChainBound>,
}

#[derive(PartialEq, Eq, Hash)]
struct Program {
    first: usize,
    steps: Vec<Hop>,
}

struct Job {
    input: RawSelectorInput,
    program: usize,
    result: u32,
    seeded: bool,
    conditional: bool,
}

struct Scan {
    plan: RawRecordScan,
    view: usize,
    records: u32,
    result: u32,
}

impl Scan {
    fn wants(&self, input: RawSelectorInput) -> bool {
        if input.constant || input.descriptor_index != self.plan.view { return false }
        if input.queries_raw_view_bytes() { return true }
        let matches = |field| input.byte_offset.checked_sub(field)
            .is_some_and(|offset| offset.is_multiple_of(self.plan.stride) && offset / self.plan.stride < self.records);
        matches(self.plan.field) || self.plan.guards.iter().any(|guard| matches(guard.offset))
    }
}

/// A whole private view already pinned by the same descriptor protocol as a
/// selector extent. The native RAW view starts at the preceding aligned byte.
/// The shader adds the alignment bias after checking the guest view bounds.
struct ViewRange {
    source: Source,
    base: u32,
    bytes: u32,
}

impl ViewRange {
    fn retain(source: Source) -> Option<Self> {
        if source.mapped.is_some() || !source.shadow.as_ref().is_some_and(|s| !s.in_place() && !s.paged()) {
            return None;
        }
        let base = u32::try_from(source.offset).ok()?;
        let bytes = u32::try_from(source.view_bytes).ok()?;
        if source.known != Some(bytes) || bytes == 0 || !(base | bytes).is_multiple_of(4) { return None; }
        base.checked_add(bytes)?;
        Some(Self { source, base, bytes })
    }

    fn word(&self, offset: u32) -> Option<SelectorWord> {
        if offset >= self.bytes || !offset.is_multiple_of(4) { return None; }
        let mut word = self.source.word()?;
        word.address = word.address.checked_add(u64::from(offset))?;
        word.offset += u64::from(offset);
        word.known = None;
        Some(word)
    }
}

pub(super) struct Batch {
    heap: ID3D12DescriptorHeap,
    _slots: SparseSlots,
    views: Vec<ViewRange>,
    programs: Vec<Program>,
    jobs: Vec<Job>,
    scans: Vec<Scan>,
    steps_offset: u32,
    scans_offset: u32,
    result_words: u32,
    pipeline: &'static ComparePipeline,
    input: (ID3D12Resource, u64),
    output: ID3D12Resource,
    required_views: Vec<bool>,
}

pub(crate) fn mixed_batch() -> bool { crate::asked_for!("XORCIST_BINDLESS_MIXED_BATCH") }

impl Batch {
    pub(super) fn plan(
        list: &HostList, heap: &crate::descriptor::Heap, descriptors: &[(u64, [u32; 3])],
        proof: Option<&Proof>, stages: &[SelectorStage], sources: &[Source],
    ) -> Option<Self> {
        let available: HashMap<_, _> = sources.iter().filter_map(|source| {
            if source.input.constant || source.mapped.is_some() { return None; }
            Some((source.input, source.word()?))
        }).collect();
        // Add conditional results only to a prefix that already needs GPU
        // observations. An otherwise CPU-only prefix must stay CPU-only.
        let mixed = proof.is_none() && mixed_batch()
            && sources.iter().any(|source| source.known.is_none() && source.cpu_copy().is_none())
            && stages.iter().flat_map(|stage| stage.plan.reads()).any(|read| read.selector_rounds(true) > 1)
            && stages.iter().flat_map(|stage| stage.plan.reads()).any(|read| !read.sparse && read.selector_rounds(true) != 0);
        if available.is_empty() && !mixed || available.len() > MAX_RECORDS { return None; }
        let mut views = Vec::new();
        let mut slots = HashMap::new();
        let mut programs = Vec::<Program>::new();
        let mut jobs = Vec::new();
        let mut scans = Vec::<Scan>::new();
        let mut selected = HashMap::<RawSelectorInput, Vec<usize>>::new();
        let mut result_words = 0;
        for (conditional, stage) in [false, true].into_iter()
            .filter(|&conditional| !conditional || mixed)
            .flat_map(|conditional| stages.iter().map(move |stage| (conditional, stage)))
        {
            let fetch = |input| proof.and_then(|proof| proof.observed(input));
            let mut paths = if conditional {
                stage.plan.conditional_raw_paths(&stage.user, stage.gpu_conditions, fetch)
            } else if cfg!(feature = "diagnostics") && !crate::toggled!("XORCIST_BINDLESS_PROGRAMS") {
                // Same admission and native shader for the differential, with
                // the old two-read planning boundary.
                use xorcist_shader::emit::bindless::{RawPath, RawPathStep};
                let mut chains = Vec::new();
                for read in stage.plan.reads() {
                    read.raw_chains(&stage.user, stage.gpu_conditions, fetch, &mut chains);
                }
                chains.into_iter().map(|chain| RawPath { first: chain.first, offsets: chain.offsets,
                    steps: vec![RawPathStep { view: chain.second, address: chain.address, bound: chain.bound }],
                }).collect()
            } else {
                stage.plan.raw_paths(&stage.user, stage.gpu_conditions, fetch)
            };
            // Schedule the longest admitted fragment before any of its
            // prefixes, so each word can feed later hops on the GPU.
            paths.sort_by_key(|path| std::cmp::Reverse(path.steps.len()));
            let range = |index| {
                let native = heap.host()?.read_slot(index, true)?;
                if proof.is_none() {
                    // The prefix may still be preparing ordinary heap slots.
                    // Its private rebased table already prepares and refreshes
                    // these views, including views behind a GPU condition.
                    if !stage.rebased.iter().any(|&(slot, _)| native == slot) { return None; }
                }
                let declared = stage.plan.reads().iter().any(|read| read.kind == HeapReadKind::Raw
                    && (conditional || read.is_used_with(&stage.user, stage.gpu_conditions, |_| None) == Some(true))
                    && read.index.evaluate(&stage.user) == Some(index));
                if !(declared || conditional && stage.raw_views.contains_key(&native)) { return None; }
                ViewRange::retain(stage.source(list, heap, descriptors, RawSelectorInput {
                    descriptor_index: index, byte_offset: u32::MAX, constant: false,
                })?)
            };
            let mut stage_views = HashMap::new();
            let mut index = |guest, views: &mut Vec<ViewRange>| *stage_views.entry(guest).or_insert_with(|| {
                let view = range(guest)?;
                Some(*slots.entry(view.source.word()?).or_insert_with(|| {
                    let at = views.len();
                    views.push(view);
                    at
                }))
            });
            for path in paths {
                let ready = path.offsets.into_iter().filter_map(|byte_offset| {
                    let input = RawSelectorInput { descriptor_index: path.first, byte_offset, constant: false };
                    let word = available.get(&input).copied();
                    (word.is_some() || conditional).then_some((input, word))
                }).collect::<Vec<_>>();
                if ready.is_empty() { continue; }
                let Some(first) = index(path.first, &mut views) else { continue; };
                let steps = path.steps.iter().map_while(|step| Some(Hop {
                    view: index(step.view, &mut views)?, address: step.address, bound: step.bound,
                })).collect::<Vec<_>>();
                if steps.is_empty() && !conditional { continue; }
                let words = 1 + steps.iter().map(|hop| 2 * hop.bound.map_or(1, RawChainBound::maximum)).sum::<u32>();
                let program = Program { first, steps };
                let mut program_index = None;
                for (input, word) in ready {
                    if program.steps.is_empty() && word.is_some() { continue; }
                    let Some(first_word) = views[first].word(input.byte_offset) else { continue; };
                    if word.is_some_and(|word| first_word != word) { continue; }
                    let supplied = selected.entry(input).or_default();
                    if supplied.iter().any(|&old| {
                        let old = &programs[old];
                        old.first == first && old.steps.starts_with(&program.steps)
                    }) { continue; }
                    if result_words + words > MAX_RECORDS as u32 * 3 { break; }
                    let selected_program = *program_index.get_or_insert_with(|| {
                        let i = programs.len();
                        programs.push(Program { first, steps: program.steps.clone() });
                        i
                    });
                    supplied.push(selected_program);
                    jobs.push(Job { input, program: selected_program, result: result_words, seeded: word.is_some(), conditional });
                    result_words += words;
                }
            }
            if !conditional && (!cfg!(feature = "diagnostics") || crate::toggled!("XORCIST_BINDLESS_FRONTIER")) {
                for plan in stage.plan.raw_record_scans(&stage.user, stage.gpu_conditions, fetch) {
                    if !plan.stride.is_multiple_of(4)
                        || plan.guards.iter().any(|guard| !guard.offset.is_multiple_of(4) || guard.shift >= 32)
                        || !available.keys().any(|input| input.descriptor_index == plan.view && !input.constant)
                    {
                        continue;
                    }
                    let Some(view) = index(plan.view, &mut views) else { continue };
                    if scans.iter().any(|scan| scan.view == view && scan.plan == plan) { continue }
                    let Some(records) = plan.record_count(views[view].bytes).filter(|&n| n != 0) else { continue };
                    let last = (records - 1) * plan.stride;
                    if plan.guards.iter().any(|guard| last.checked_add(guard.offset).is_none()) { continue }
                    let words = u64::from(records) * (plan.guards.len() as u64 + 2);
                    if u64::from(result_words) + words > (MAX_RECORDS as u64 * 3) || scans.len() == u16::MAX as usize { continue }
                    let scan = Scan { plan, view, records, result: result_words };
                    if !available.keys().copied().any(|input| scan.wants(input)) { continue }
                    scans.push(scan);
                    result_words += words as u32;
                }
            }
        }
        if jobs.is_empty() && scans.is_empty() { return None; }
        Self::prepare(list, heap, views, programs, jobs, scans, result_words)
    }

    fn prepare(list: &HostList, guest: &crate::descriptor::Heap, views: Vec<ViewRange>,
        programs: Vec<Program>, jobs: Vec<Job>, scans: Vec<Scan>, result_words: u32,
    ) -> Option<Self> {
        static PIPELINE: std::sync::OnceLock<Option<ComparePipeline>> = std::sync::OnceLock::new();
        let host = crate::host::host()?;
        let pipeline = PIPELINE.get_or_init(|| {
            let code = crate::hlsl::dxc_compile_for("dependent RAW selectors", SHADER, "main", "cs_6_6").ok()?;
            selector_pipeline(host, &code)
        }).as_ref()?;
        let native = guest.host()?;
        let (slots, first_slot) = SparseSlots::reserve(guest, u32::try_from(views.len()).ok()?)?;
        for (i, view) in views.iter().enumerate() {
            let bias = view.base % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;
            native.snapshot_srv(first_slot + i as u32, &view.source.buffer, &D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV {
                    FirstElement: u64::from((view.base - bias) / 4), NumElements: (bias + view.bytes) / 4, StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                } },
            });
        }
        let output = list.copy_scratch(u64::from(result_words) * 4)?;
        let steps_offset = u32::try_from(jobs.len().checked_mul(JOB_BYTES)?).ok()?;
        let total_steps = programs.iter().map(|program| program.steps.len()).sum::<usize>();
        let scans_offset = (steps_offset as usize).checked_add(total_steps.checked_mul(STEP_BYTES)?)?;
        let guards_offset = scans_offset.checked_add(scans.len().checked_mul(SCAN_BYTES)?)?;
        let guard_count = scans.iter().map(|scan| scan.plan.guards.len()).sum::<usize>();
        let upload_bytes = u32::try_from(guards_offset.checked_add(guard_count.checked_mul(GUARD_BYTES)?)?).ok()?;
        let (upload, at, cpu) = list.scratch_at(u64::from(upload_bytes))?;
        let mut step_ranges = Vec::with_capacity(programs.len());
        let mut step_index = 0;
        for program in &programs {
            step_ranges.push((step_index, program.steps.len() as u32));
            for hop in &program.steps {
                let v = &views[hop.view];
                let addr = hop.address;
                let [bias, limit, tail, bounded] = hop.bound.map_or([0; 4], |b| [b.bias, b.limit, b.tail, 1]);
                let entry = [
                    first_slot + hop.view as u32, v.base % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, v.bytes, 0,
                    addr.input_mask, addr.excluded.unwrap_or(0), u32::from(addr.excluded.is_some()), addr.scale,
                    addr.add, addr.output_mask, addr.add_after_mask, bounded, bias, limit, tail, 0,
                ];
                // SAFETY: the upload reserves a disjoint 64-byte range per hop after all job records.
                unsafe { cpu.add(steps_offset as usize).cast::<[u32; 16]>().add(step_index as usize).write_unaligned(entry); }
                step_index += 1;
            }
        }
        for (i, job) in jobs.iter().enumerate() {
            let first = programs[job.program].first;
            let (start, count) = step_ranges[job.program];
            let entry = [first_slot + first as u32, views[first].base % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT,
                job.input.byte_offset, job.result, start, count, 0, 0];
            // SAFETY: this job owns a disjoint 32-byte range at the front of the upload lease.
            unsafe { cpu.cast::<[u32; 8]>().add(i).write_unaligned(entry); }
        }
        let mut guard_offset = guards_offset;
        for (i, scan) in scans.iter().enumerate() {
            let view = &views[scan.view];
            let entry = [first_slot + scan.view as u32, view.base % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT,
                view.bytes, scan.records, scan.plan.stride, scan.plan.field, scan.result, guard_offset as u32,
                scan.plan.guards.len() as u32, 0, 0, 0];
            // SAFETY: scan headers and tests each have disjoint ranges after all chain records.
            unsafe { cpu.add(scans_offset + i * SCAN_BYTES).cast::<[u32; 12]>().write_unaligned(entry); }
            for guard in &scan.plan.guards {
                let entry = [guard.offset, guard.shift, guard.value, u32::from(guard.equal)];
                // SAFETY: each guard uses one allocated 16-byte record.
                unsafe { cpu.add(guard_offset).cast::<[u32; 4]>().write_unaligned(entry); }
                guard_offset += GUARD_BYTES;
            }
        }
        let mut required_views = vec![false; views.len()];
        for job in jobs.iter().filter(|job| !job.conditional) {
            let program = &programs[job.program];
            required_views[program.first] = true;
            for hop in &program.steps { required_views[hop.view] = true; }
        }
        for scan in &scans { required_views[scan.view] = true; }
        Some(Self { heap: native.heap.clone(), _slots: slots, views, programs, jobs, scans, steps_offset,
            scans_offset: scans_offset as u32,
            result_words, pipeline, input: (upload, at), output, required_views })
    }

    pub(super) fn bytes(&self) -> u64 { u64::from(self.result_words) * 4 }

    pub(super) fn first_words(&self) -> HashMap<RawSelectorInput, usize> {
        self.jobs.iter().filter(|job| !job.conditional).map(|job| (job.input, job.result as usize)).collect()
    }

    pub(super) fn sources_match(&self, mut check: impl FnMut(&Source) -> bool) -> bool {
        self.views.iter().all(|view| check(&view.source))
    }

    pub(super) fn validate(&self) {
        // Candidate observations read private physical backing. If their
        // guest record changes, exact source resolution will not match and
        // cannot use the saved observation. Required reads still validate
        // the descriptor and backing at every original proof boundary.
        for (view, required) in self.views.iter().zip(&self.required_views) {
            if *required { view.source.validate(); }
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn measure(&self) {
        let jobs = self.jobs.len() as u64;
        let chained = self.jobs.iter().filter(|job| self.programs[job.program].steps.len() > 1).count() as u64;
        crate::timeline::point("selector program jobs", jobs);
        if chained != 0 {
            crate::timeline::point("selector program multi-hop jobs", chained);
            if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
                super::counts::MULTI_HOP_JOBS.fetch_add(chained, Ordering::Relaxed);
            }
        }
        if !self.scans.is_empty() {
            let rows = self.scans.iter().map(|scan| u64::from(scan.records)).sum::<u64>();
            crate::timeline::point("selector program strided records", rows);
            if crate::asked_for!("XORCIST_EXECUTION_TRACE") {
                super::counts::SCAN_BATCHES.fetch_add(1, Ordering::Relaxed);
                super::counts::SCAN_ROWS.fetch_add(rows, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn record(&self, list: &HostList, readback: &crate::texback::ReadBack, offset: u64) {
        use crate::list::{native_buffer_access, native_copy_barrier};
        let enhanced = list.list7().expect("RAW snapshot already requires enhanced barriers");
        let mut seen = HashSet::new();
        let buffers: Vec<_> = self.views.iter().map(|view| &view.source.buffer)
            .filter(|buffer| seen.insert(buffer.as_raw() as usize)).collect();
        let (inputs, at) = &self.input;
        let count = self.jobs.len() as u32;
        let sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        self.validate();
        // SAFETY: these leases hold the heap and all indexed native views.
        // The snapshot returns the inputs to COMMON before this dispatch.
        // Each job owns a disjoint, bounded result range.
        unsafe {
            for buffer in &buffers { native_buffer_access(enhanced, buffer, sync, srv, false); }
            native_buffer_access(enhanced, &self.output, sync, uav, false);
            list.list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.list.SetPipelineState(&self.pipeline.pso);
            list.list.SetComputeRootSignature(&self.pipeline.root);
            list.list.SetComputeRootShaderResourceView(0, inputs.GetGPUVirtualAddress() + at);
            list.list.SetComputeRootUnorderedAccessView(1, self.output.GetGPUVirtualAddress());
            if count != 0 {
                let constants = [count, self.steps_offset, 0];
                list.list.SetComputeRoot32BitConstants(2, 3, constants.as_ptr().cast(), 0);
                list.list.Dispatch(count.div_ceil(64), 1, 1);
            }
            if let Some(records) = self.scans.iter().map(|scan| scan.records).max() {
                let constants = [0, self.scans_offset, 1];
                list.list.SetComputeRoot32BitConstants(2, 3, constants.as_ptr().cast(), 0);
                list.list.Dispatch(records.div_ceil(64), self.scans.len() as u32, 1);
            }
            for buffer in &buffers { native_buffer_access(enhanced, buffer, sync, srv, true); }
            native_buffer_access(enhanced, &self.output, sync, uav, true);
            native_copy_barrier(enhanced, &self.output, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            list.list.CopyBufferRegion(readback.resource(), readback.offset() + offset, &self.output, 0, self.bytes());
            native_copy_barrier(enhanced, &self.output, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
        }
        list.changed_something();
    }

    pub(super) fn collect(&self, proof: &mut Proof, readback: &crate::texback::ReadBack, start: u64) {
        self.validate();
        for job in &self.jobs {
            // SAFETY: the fenced dispatch writes the first word for each job
            // and then exactly the number of records determined by that word.
            let words = unsafe { readback.data().add(start as usize).cast::<u32>().add(job.result as usize) };
            // SAFETY: this is the header of the validated readback interval.
            let mut word = unsafe { words.read_unaligned() };
            if job.seeded && proof.observed(job.input) != Some(word) {
                if job.conditional { continue; }
                crate::host::fail(format_args!("RAW selector chain diverged from its first-level snapshot"));
            }
            let program = &self.programs[job.program];
            if job.conditional {
                #[cfg(feature = "diagnostics")]
                { proof.conditional_jobs += 1; }
                if !job.seeded {
                    proof.record_chain_word(self.views[program.first].word(job.input.byte_offset), word, true);
                }
            }
            let mut cursor = 1;
            for hop in &program.steps {
                let count = hop.bound.map_or(1, |bound| bound.count(word));
                for lane in 0..count {
                    // SAFETY: this job's submitted fence retired all of the
                    // result pairs. Each address and count uses the previous
                    // word only after the preceding record was verified.
                    let [offset, value] = unsafe { words.add(cursor).cast::<[u32; 2]>().read_unaligned() };
                    cursor += 2;
                    let input = hop.bound.map_or(word, |_| lane);
                    if hop.address.offset(input).unwrap_or(u32::MAX) != offset {
                        crate::host::fail(format_args!("RAW selector chain returned a different dependent address"));
                    }
                    proof.record_chain_word(self.views[hop.view].word(offset), value, job.conditional);
                    word = value;
                }
            }
        }
        for scan in &self.scans {
            let view = &self.views[scan.view];
            let count = scan.plan.guards.len();
            for record in 0..scan.records {
                let base = record * scan.plan.stride;
                let result = scan.result as usize + record as usize * (count + 2);
                // SAFETY: the completed dispatch writes exactly this row's words in the bounded result interval.
                let words = unsafe { std::slice::from_raw_parts(readback.data().add(start as usize).cast::<u32>().add(result), count + 2) };
                let mut selected = true;
                for (test, &value) in scan.plan.guards.iter().zip(words) {
                    selected &= ((value >> test.shift) == test.value) == test.equal;
                    proof.record_chain_word(view.word(base + test.offset), value, false);
                }
                if words[count] != u32::from(selected) {
                    crate::host::fail(format_args!("RAW selector scan returned a different record predicate"));
                }
                if selected { proof.record_chain_word(view.word(base + scan.plan.field), words[count + 1], false); }
            }
        }
        tracing::debug!(target: "xorcist_gpu::htile_binding", submission = proof.submission(), jobs = self.jobs.len(), views = self.views.len(),
            "retired fused GPU RAW selector batch");
    }
}

#[cfg(test)]
pub(super) fn fixture(
    list: &HostList, heap: &crate::descriptor::Heap, views: Vec<Source>, inputs: &[(RawSelectorInput, [usize; 2])],
    arithmetic: RawChainAddress, bound: Option<RawChainBound>,
) -> Option<Batch> {
    fixture_paths(list, heap, views, inputs.iter().map(|&(input, [first, second])| {
        (input, first, vec![(second, arithmetic, bound)], false)
    }))
}

#[cfg(test)]
pub(super) fn fixture_paths(
    list: &HostList, heap: &crate::descriptor::Heap, views: Vec<Source>,
    inputs: impl IntoIterator<Item = (RawSelectorInput, usize, Vec<(usize, RawChainAddress, Option<RawChainBound>)>, bool)>,
) -> Option<Batch> {
    let mut result_words = 0;
    let mut jobs = Vec::new();
    let mut programs = Vec::new();
    for (input, first, steps, conditional) in inputs {
        jobs.push(Job { input, program: programs.len(), result: result_words, seeded: !conditional, conditional });
        result_words += 1 + steps.iter().map(|&(_, _, bound)| 2 * bound.map_or(1, RawChainBound::maximum)).sum::<u32>();
        programs.push(Program { first, steps: steps.into_iter().map(|(view, address, bound)| Hop { view, address, bound }).collect() });
    }
    let views = views.into_iter().map(ViewRange::retain).collect::<Option<_>>()?;
    Batch::prepare(list, heap, views, programs, jobs, Vec::new(), result_words)
}

#[cfg(test)]
pub(super) fn fixture_scan(list: &HostList, heap: &crate::descriptor::Heap, view: Source, plan: RawRecordScan) -> Option<Batch> {
    let view = ViewRange::retain(view)?;
    let records = plan.record_count(view.bytes)?;
    let words = records.checked_mul(plan.guards.len() as u32 + 2)?;
    let scan = Scan { plan, view: 0, records, result: 0 };
    Batch::prepare(list, heap, vec![view], Vec::new(), Vec::new(), vec![scan], words)
}
