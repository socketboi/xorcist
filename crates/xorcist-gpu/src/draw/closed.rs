//! A graphics recording can keep its native list open when all dynamically
//! reachable texture rows are known before submission. The original shader
//! still computes the index on the GPU. Each candidate gets a real view and
//! retains its descriptor and backing through the list's ordinary fence.

use super::{HostPipeline, RootType, State, This, View};
use std::collections::{BTreeMap, HashMap};
use windows::Win32::Graphics::Direct3D12::*;
use xorcist_shader::emit::{
    SPARSE_TEXTURE_ARRAY_KIND, SPARSE_TEXTURE_KIND, SPARSE_TEXTURE_UINT,
    SLOT_MEMORY, SLOT_SPARSE_TEXTURES,
    bindless::{self, HeapReadKind},
};

pub(super) type Stage = BTreeMap<(u32, u8), ([u32; 3], u64)>;

// Cap speculative admission work independently of the shader's sparse table.
// The ordinary ordered path retains its existing guest descriptor limits.
const LIMIT: usize = 64;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Reason {
    NoGpuSelector,
    IncompletePlan,
    WritesOrAddressReads,
    OpenBinding,
    OpenIndex,
    UnsealedTexture,
}

fn on() -> bool { crate::asked_for!("XORCIST_BINDLESS_CLOSED") }

pub(super) fn enabled() -> bool {
    on() || cfg!(feature = "diagnostics") && crate::asked_for!("XORCIST_BINDLESS_CENSUS")
}

pub(super) fn select(state: &mut State, pipeline: &HostPipeline) -> Option<Vec<Stage>> {
    let result = prove(state, pipeline);
    #[cfg(feature = "diagnostics")]
    if let Some(kind) = state.closed_measure_kind.take() {
        counts::note(kind, result.as_ref().map(|_| ()).map_err(|&reason| reason));
    }
    if on() { result.ok() } else { None }
}

fn prove(state: &State, pipeline: &HostPipeline) -> Result<Vec<Stage>, Reason> {
    let mut plans = Vec::with_capacity(pipeline.stages.len());
    let mut dynamic = false;
    for stage in &pipeline.stages {
        let shader = stage.translated();
        if bindless::uses_resource_heap(&shader.host) == Some(false) {
            plans.push(None);
            continue;
        }
        let plan = pipeline.bindless_plan(stage).ok_or(Reason::IncompletePlan)?;
        dynamic |= plan.reads().iter().any(|read| read.selector_rounds(true) > 0);
        plans.push(Some(plan));
    }
    if !dynamic { return Err(Reason::NoGpuSelector) }
    if pipeline.stages.iter().any(has_untracked_effects) {
        return Err(Reason::WritesOrAddressReads);
    }
    let heap_object = state.heaps[0];
    if heap_object == 0 { return Err(Reason::OpenBinding) }
    let heap = crate::descriptor::heap(heap_object as This);
    let native = crate::host::host().ok_or(Reason::OpenBinding)?;
    let mut formats = HashMap::new();
    pipeline.stages.iter().zip(plans).map(|(stage, plan)| {
        let mut rows = Stage::new();
        let Some(plan) = plan else { return Ok(rows) };
        let shader = stage.translated();
        let mut user = vec![Some(0); stage.user_data.map_or(0, |(_, dwords)| dwords as usize)];
        for word in &shader.host.user_data {
            let value = user.get_mut(word.index as usize).ok_or(Reason::IncompletePlan)?;
            *value = match word.root {
                // Private table offsets and synthetic host words are decided
                // during binding. A proof may narrow them without assuming
                // any particular value.
                RootType::Table | RootType::Other(_) => None,
                _ => Some(state.user_value(false, word.slot, word.root, word.dword)),
            };
        }
        for read in plan.reads() {
            if !read.sparse {
                if read.selector_rounds(true) != 0 { return Err(Reason::OpenBinding) }
                continue;
            }
            if !shader.host.root_srvs.contains(&SLOT_SPARSE_TEXTURES) {
                return Err(Reason::IncompletePlan);
            }
            let kind = match read.kind {
                HeapReadKind::Texture { dimension }
                    if matches!(u32::from(dimension), SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_ARRAY_KIND) => dimension,
                HeapReadKind::UintTexture2D => (SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_UINT) as u8,
                _ => return Err(Reason::OpenBinding),
            };
            for index in read.closed_candidates(&user, LIMIT).ok_or(Reason::OpenIndex)? {
                if let std::collections::btree_map::Entry::Vacant(row) = rows.entry((index, kind)) {
                    row.insert(texture(state, heap, index, kind, |format|
                        *formats.entry(format).or_insert_with(|| format_support(native, format)))
                        .ok_or(Reason::UnsealedTexture)?);
                }
            }
            if rows.len() > LIMIT { return Err(Reason::OpenIndex) }
        }
        Ok(rows)
    }).collect()
}

pub(super) fn has_untracked_effects(stage: &crate::pipeline::host::Stage) -> bool {
    let shader = stage.translated();
    shader.writes || shader.stores_by_address || shader.host.root_srvs.contains(&SLOT_MEMORY)
        || stage.shader.ambient.is_some() || stage.shader.mirror.is_some()
}

fn texture(
    state: &State, heap: &crate::descriptor::Heap, index: u32, kind: u8,
    support: impl FnOnce(u32) -> D3D12_FORMAT_SUPPORT1,
) -> Option<([u32; 3], u64)> {
    let handle = heap.handle(index)?;
    let words = crate::descriptor::record_at(handle)?;
    let key = (u64::from(words[2]) << 32) | u64::from(words[1]);
    let (_, view, held) = heap.sparse_texture_candidate(index, key)?;
    // Only the ordinary live view of a read-only committed texture belongs
    // to this proof. A placed allocation or canonical console null can need
    // additional rules to preserve its observable representation.
    let View::Shader(_, Some(_)) = view else { return None };
    let held = held?;
    let resource = held.get();
    if state.targets.contains(&(resource as usize)) || state.depth == resource as usize { return None }
    let copy = backing(&held)?;
    let (format, _) = crate::descriptor::sparse_texture_desc(&view)?;
    let uint = u32::from(kind) & SPARSE_TEXTURE_UINT != 0;
    let required = if uint {
        if !crate::descriptor::host::uint_texture_format(format) { return None }
        D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
    } else {
        if !crate::descriptor::host::float_sample_format(format) { return None }
        D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
    };
    let native_view = crate::descriptor::host::sparse_texture_view(&view, kind)?;
    let (native_format, _) = crate::descriptor::sparse_texture_desc(&native_view)?;
    (crate::descriptor::record_at(handle) == Some(words) && support(native_format).contains(required))
        .then_some((words, copy.serial))
}

fn backing(held: &crate::resource::Held) -> Option<std::sync::Arc<crate::resource::HostTexture>> {
    let resource = held.get();
    crate::resource::made_copy(resource).filter(|copy| owned(resource, copy))
}

pub(super) fn current(stage: &Stage, entry: (u32, u8), resource: This, copy: &crate::resource::HostTexture) -> bool {
    stage.get(&entry).is_some_and(|&(_, serial)| copy.serial == serial && owned(resource, copy))
}

pub(super) fn owned(resource: This, copy: &crate::resource::HostTexture) -> bool {
    crate::resource::owns_committed_backing(resource) && copy.flags() & 0xf == 0
        && !copy.mapped && copy.aliased_rt.is_none() && copy.tiled.is_none() && copy.base == 0
}

pub(super) fn format_support(native: &crate::host::Host, format: u32) -> D3D12_FORMAT_SUPPORT1 {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(crate::resource::pc_format(format) as i32),
        ..Default::default()
    };
    // SAFETY: the typed D3D12 format query receives the corresponding structure.
    unsafe { native.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
        (&mut support as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
        std::mem::size_of_val(&support) as u32) }
        .ok().map_or_else(D3D12_FORMAT_SUPPORT1::default, |_| support.Support1)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn begin(state: &mut State, mesh: bool, indirect: bool) {
    if !crate::asked_for!("XORCIST_BINDLESS_CENSUS") { return }
    let kind = if indirect { 2 } else { usize::from(mesh) };
    counts::begin(kind);
    state.closed_measure_kind = Some(kind);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(present: u64) {
    counts::report(present);
}

#[cfg(feature = "diagnostics")]
mod counts {
    use super::Reason;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static TOTAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static OUTCOMES: [[AtomicU64; 7]; 3] = [const { [const { AtomicU64::new(0) }; 7] }; 3];

    pub(super) fn begin(kind: usize) { TOTAL[kind].fetch_add(1, Relaxed); }

    pub(super) fn note(kind: usize, outcome: Result<(), Reason>) {
        let outcome = outcome.err().map_or(0, |reason| reason as usize + 1);
        OUTCOMES[kind][outcome].fetch_add(1, Relaxed);
    }

    pub(super) fn report(present: u64) {
        for (i, kind) in ["Draw", "DispatchMesh", "ExecuteIndirect"].into_iter().enumerate() {
            let total = TOTAL[i].swap(0, Relaxed);
            let [sealed, no_selector, incomplete, writable, open_binding, open_index, unsealed_texture] =
                OUTCOMES[i].each_ref().map(|count| count.swap(0, Relaxed));
            if total != 0 {
                tracing::info!(target: "xorcist_gpu::bindless_frame", present, kind, total, sealed,
                    no_selector, incomplete, writable, open_binding, open_index, unsealed_texture,
                    "closed descriptor admission census");
            }
        }
    }
}

#[test]
#[ignore = "requires a native D3D12 adapter with Shader Model 6.6 and DXC"]
fn sealed_rows_bind_gpu_selected_texture_and_reject_descriptor_rewrites() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
    use crate::{descriptor, host, object, resource};

    let adapter = host::host().context("D3D12 adapter")?;
    let (heap_object, _) = descriptor::test_view_heap(2);
    let heap = descriptor::heap(heap_object);
    let native_heap = heap.host().context("native view heap")?;
    let mut state = State::default();
    state.heaps[0] = heap_object as usize;
    let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let guid = ID3D12Resource::IID;
    let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
    let null = std::ptr::null();
    let view = [DXGI_FORMAT_R32_UINT.0 as u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    let kind = (SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_UINT) as u8;
    let mut resources = Vec::new();
    let mut sealed = Stage::new();
    for (index, width) in [(0, 32), (1, 64)] {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: 32,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        let mut resource = null;
        ensure!(resource::create_committed(null, (&raw const properties).cast(), 0, (&raw const desc).cast(),
            0, null.cast(), &iid, &mut resource) == 0, "guest texture");
        resources.push(resource);
        resource::sparse_texture_copy(resource).ok().flatten().context("native texture backing")?;
        descriptor::create_srv(null, resource, &view, heap.handle(index).context("guest SRV slot")?);
        assert!(texture(&state, heap, index, SPARSE_TEXTURE_KIND as u8, |format|
            format_support(adapter, format)).is_none());
        sealed.insert((index, kind), texture(&state, heap, index, kind, |format|
            format_support(adapter, format)).context("sealed typed row")?);
    }

    let list = adapter.new_list()?;
    let reads = sealed.keys().copied().collect();
    let table = state.sparse_texture_table(&list, &reads, &mut Vec::new(), (false, false), Some(&sealed))
        .context("publish sealed sparse table into a normal native recording")?;
    let shader = crate::hlsl::dxc_compile_for("closed sparse table", r#"
ByteAddressBuffer table: register(t0);
RWByteAddressBuffer output: register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)")]
[numthreads(1,1,1)]
void main(uint3 group: SV_GroupID) {
    uint row = (group.x ^ 1) + 1;
    uint slot = table.Load(row * 16 + 4);
    Texture2D<uint> view = ResourceDescriptorHeap[slot];
    uint width, height;
    view.GetDimensions(width, height);
    output.Store4(group.x * 16, uint4(row, slot, width, height));
}
"#, "main", "cs_6_6")?;
    let output = adapter.uav_buffer_now(32).context("output")?;
    let readback = list.native_direct_read_back(32).context("readback")?;
    // SAFETY: all objects belong to the same device. The native list
    // retains the actual sparse descriptors and their texture resources.
    let (_root, _pso) = unsafe {
        let root: ID3D12RootSignature = adapter.device.CreateRootSignature(0, &shader)?;
        let pso: ID3D12PipelineState = adapter.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        })?;
        list.list.ResourceBarrier(&[host::transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.list.SetDescriptorHeaps(&[Some(native_heap.heap.clone())]);
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list.SetComputeRootShaderResourceView(0, table);
        list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.list.Dispatch(2, 1, 1);
        list.list.ResourceBarrier(&[host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.list.CopyBufferRegion(readback.resource(), readback.offset(), &output, 0, 32);
        (root, pso)
    };
    list.close();
    adapter.execute(&[&list]);
    // SAFETY: both rows were written and the list's fence has retired.
    let [large, small] = unsafe { readback.data().cast::<[[u32; 4]; 2]>().read_unaligned() };
    assert_eq!([large[0], large[2], large[3]], [2, 64, 32], "{large:?} {small:?}");
    assert_eq!([small[0], small[2], small[3]], [1, 32, 32], "{large:?} {small:?}");
    assert_ne!(large[1], small[1], "{large:?} {small:?}");
    ensure!(adapter.log_messages().is_none(), "D3D12 rejected the sealed table");
    drop(list);

    descriptor::create_srv(null, resources[1], &view, heap.handle(0).context("rewritten slot")?);
    let list = adapter.new_list()?;
    ensure!(state.sparse_texture_table(&list, &reads, &mut Vec::new(), (false, false), Some(&sealed)).is_none(),
        "rewritten descriptor unexpectedly accepted under its old generation");
    drop(list);
    descriptor::test_release_heap(heap_object);
    for resource in resources { resource::resource_release(resource); }
    Ok(())
}
