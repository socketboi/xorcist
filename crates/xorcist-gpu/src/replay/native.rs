//! Native playback of a closed buffer and compute recording. The same queue
//! trace orders all host queues. Initial setup completes before playback.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::gpu::{self, Worker};
use super::queue_trace::{MappingCompletions, NativeSchedule, Op, Trace};
use super::wire::{ALL, Barrier, BufferBarrier, Cmd, Code, Content, Frame, Loc, NONE, Part, Place, Va, ZERO, slot};

mod descriptor_tables;
mod bindless;
#[cfg(test)]
mod descriptor_fixture;
#[cfg(test)]
mod descriptor_epoch;
#[cfg(test)]
mod resident_bindings;
#[cfg(test)]
mod resident_selectors;
#[cfg(test)]
mod depth_fixture;
#[cfg(test)]
mod predication_fixture;
#[cfg(test)]
mod reserved_uav_fixture;
#[cfg(test)]
mod texture_fixture;
mod tiles;
mod detile_footprint;
mod textures;
mod timestamps;
pub(super) use textures::{detile_candidate, producer_defined_depth_candidate, texture_snapshot_candidate};
use descriptor_tables::{BatchDescriptors, DescriptorTimeline, TableLayout, ViewAccess};
use tiles::{Access, TilePlan};
use textures::Texture;
use timestamps::TimestampPlan;

pub struct Report {
    pub queues: usize,
    pub batches: usize,
    pub preparation: Duration,
    pub issue: Duration,
    pub completion: Duration,
    pub readbacks: Vec<(u32, String)>,
    /// Nondeterministic query results. Only the resolved bytes are exposed.
    pub timestamps: Vec<TimestampReadback>,
}

pub struct TimestampReadback {
    pub resource: u32,
    pub offset: u64,
    pub queue: u32,
    pub frequency_hz: u64,
    pub ticks: Vec<u64>,
}

struct Buffer<'a> {
    kind: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    len: u64,
    contents: Vec<&'a Content>,
    reserved: bool,
}

impl Buffer<'_> {
    fn initial_state(&self) -> D3D12_RESOURCE_STATES {
        gpu::buffer_initial_state(self.kind)
    }
}

struct Root<'a> {
    bytes: &'a [u8],
    parameters: Vec<RootParameter>,
    direct: bool,
}

enum RootParameter {
    View { kind: u8, register: u32, space: u32 },
    Table(TableLayout),
    Constants { words: usize, register: u32, space: u32 },
}

struct DirectShader {
    bindings: BTreeSet<bindless::Binding>,
    texture_store: Option<bindless::TextureStore>,
}

struct ComputePipeline<'a> {
    root: u32,
    code: u32,
    parts: &'a [Part],
}

use crate::signature::Constants as IndirectConstants;

struct DispatchSignature {
    stride: u32,
    root: u32,
    constants: Vec<IndirectConstants>,
}

impl DispatchSignature {
    fn from_wire(signature: &super::wire::Signature) -> Result<Self> {
        let dispatch = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32;
        let constant = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT.0 as u32;
        let (last, prefix) = signature.args.split_last().context("empty indirect signature")?;
        ensure!(last[0] == dispatch && (signature.root == NONE) == prefix.is_empty(),
            "unsupported indirect dispatch signature {}", signature.id);
        let mut constants = Vec::<IndirectConstants>::new();
        let mut bytes = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u32;
        for &[kind, param, offset, words] in prefix {
            ensure!(kind == constant && words != 0 && offset.checked_add(words).is_some_and(|end| end <= 64)
                && constants.last().is_none_or(|prior| (param, offset) >= (prior.param, prior.offset + prior.words)),
                "indirect dispatch requires ordered, address-free root constant arguments");
            constants.push(IndirectConstants { param, offset, words });
            bytes = bytes.checked_add(words * 4).context("indirect dispatch stride overflows")?;
        }
        ensure!(signature.stride >= bytes && signature.stride.is_multiple_of(4),
            "invalid indirect dispatch stride");
        Ok(Self { stride: signature.stride, root: signature.root, constants })
    }

    fn create(&self, device: &ID3D12Device, roots: &BTreeMap<u32, ID3D12RootSignature>) -> Result<ID3D12CommandSignature> {
        let mut arguments: Vec<_> = self.constants.iter().map(|&IndirectConstants { param, offset, words }| D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                RootParameterIndex: param, DestOffsetIn32BitValues: offset, Num32BitValuesToSet: words,
            } },
        }).collect();
        arguments.push(D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        });
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: self.stride,
            NumArgumentDescs: arguments.len().try_into()?,
            pArgumentDescs: arguments.as_ptr(),
            NodeMask: 0,
        };
        let mut signature = None;
        let root = if self.root == NONE { None } else { Some(roots.get(&self.root).context("missing native indirect root")?) };
        // SAFETY: the validated signature, arguments and optional root remain live during the call.
        unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
        signature.context("missing native dispatch command signature")
    }
}

fn indirect_word(ranges: &[IndirectConstants], param: u32, word: u32) -> bool {
    ranges.iter().any(|range| range.param == param && (range.offset..range.offset + range.words).contains(&word))
}

struct Plan<'a> {
    buffers: BTreeMap<u32, Buffer<'a>>,
    detile_metadata: Vec<BTreeMap<u32, &'a [u8]>>,
    private_uploads: BTreeSet<u32>,
    textures: BTreeMap<u32, Texture<'a>>,
    roots: BTreeMap<u32, Root<'a>>,
    pipelines: BTreeMap<u32, ComputePipeline<'a>>,
    shaders: BTreeMap<u32, Vec<u8>>,
    signatures: BTreeMap<u32, DispatchSignature>,
    batches: Vec<Vec<Vec<Cmd>>>,
    descriptors: Vec<BatchDescriptors>,
    schedule: NativeSchedule<'a>,
    tiles: TilePlan<'a>,
    tile_copy_updates: BTreeMap<usize, Vec<tiles::Mapping>>,
    mapping_completions: MappingCompletions,
    timestamps: TimestampPlan,
    readback_outputs: BTreeSet<u32>,
}

#[derive(Debug)]
pub(super) struct UnknownTransition {
    pub resource: u32,
    subresource: u32,
    before: i32,
    after: i32,
}

impl std::fmt::Display for UnknownTransition {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "unknown transition resource {}, subresource {:#x}, states {:#x} -> {:#x}",
            self.resource, self.subresource, self.before, self.after)
    }
}

impl std::error::Error for UnknownTransition {}

#[derive(Debug)]
pub(super) struct UnknownCopySource {
    pub resource: u32,
    offset: u64,
    destination: u32,
    destination_offset: u64,
    len: u64,
}

impl std::fmt::Display for UnknownCopySource {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "missing copy source {} at {} for {} bytes to {} at {}",
            self.resource, self.offset, self.len, self.destination, self.destination_offset)
    }
}

impl std::error::Error for UnknownCopySource {}

fn root_signature(bytes: &[u8]) -> Result<Root<'_>> {
    // SAFETY: the blob is live through deserialization and the COM object
    // owns the returned description.
    unsafe {
        let mut decoder: Option<ID3D12VersionedRootSignatureDeserializer> = None;
        D3D12CreateVersionedRootSignatureDeserializer(bytes.as_ptr().cast(), bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID, std::ptr::from_mut(&mut decoder).cast())?;
        let decoder = decoder.context("missing captured root signature deserializer")?;
        let desc = decoder.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1)?;
        let desc = &(*desc).Anonymous.Desc_1_1;
        let direct = desc.Flags == D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        ensure!((desc.Flags == D3D12_ROOT_SIGNATURE_FLAG_NONE || direct) && desc.NumStaticSamplers == 0,
            "native replay has unsupported root flags {:#x} or static samplers {}",
            desc.Flags.0, desc.NumStaticSamplers);
        let parameters = if desc.NumParameters == 0 { &[] }
            else { std::slice::from_raw_parts(desc.pParameters, desc.NumParameters as usize) };
        let parameters = parameters.iter().map(|param| {
            ensure!(param.ShaderVisibility == D3D12_SHADER_VISIBILITY_ALL, "unsupported compute root visibility");
            match param.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_SRV | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    let view = param.Anonymous.Descriptor;
                    let kind = if param.ParameterType == D3D12_ROOT_PARAMETER_TYPE_SRV { slot::SRV } else { slot::UAV };
                    Ok(RootParameter::View { kind, register: view.ShaderRegister, space: view.RegisterSpace })
                }
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE =>
                    Ok(RootParameter::Table(descriptor_tables::parse_table(&param.Anonymous.DescriptorTable)?)),
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let constants = param.Anonymous.Constants;
                    let words = constants.Num32BitValues as usize;
                    ensure!((1..=64).contains(&words), "invalid compute root constant count");
                    Ok(RootParameter::Constants { words, register: constants.ShaderRegister, space: constants.RegisterSpace })
                }
                _ => bail!("unsupported compute root parameter"),
            }
        }).collect::<Result<_>>()?;
        Ok(Root { bytes, parameters, direct })
    }
}

impl<'a> Plan<'a> {
    #[cfg(test)]
    fn new(frame: &'a Frame, trace: &'a Trace) -> Result<Self> {
        Self::at(frame, trace, None)
    }

    fn at(frame: &'a Frame, trace: &'a Trace, folder: Option<&Path>) -> Result<Self> {
        ensure!(frame.notes.is_empty(), "native buffer replay has coverage gaps: {}", frame.notes.join("; "));
        ensure!(frame.presents.is_empty(), "native buffer replay requires a workload without presentation");
        let counts: Vec<_> = frame
            .submits
            .iter()
            .map(|batch| batch.lists.len())
            .collect();
        let schedule = trace.schedule(counts)?;
        let heap_ids: BTreeSet<_> = frame.heaps.iter().map(|heap| heap.id).collect();
        ensure!(heap_ids.len() == frame.heaps.len(), "duplicate native replay heap identity");
        let mut detile_metadata = vec![BTreeMap::new(); frame.submits.len()];
        let mut private_uploads = BTreeSet::new();
        let private_scratch: BTreeSet<_> = trace.detile_scratch.iter().copied().collect();
        ensure!(private_scratch.len() == trace.detile_scratch.len(), "duplicate detile scratch resource");
        let detile_textures: BTreeSet<_> = trace.detile_textures.iter().copied().collect();
        ensure!(detile_textures.len() == trace.detile_textures.len(), "duplicate detile texture resource");
        let mut layout_bytes = BTreeMap::new();
        for (batch, res, bytes) in &trace.detile_metadata {
            let snapshots = detile_metadata.get_mut(*batch as usize).context("predicate snapshot has no Execute")?;
            ensure!((24..=65536).contains(&bytes.len()) && snapshots.insert(*res, bytes.as_slice()).is_none(),
                "invalid or duplicate detile metadata snapshot");
            let layout = &bytes[..bytes.len() - 8];
            ensure!(layout_bytes.insert(*res, layout).is_none_or(|previous| previous == layout),
                "layout bytes changed between executions of one detile recording");
            private_uploads.insert(*res);
        }
        let immutable_layouts: BTreeMap<_, _> = trace.immutable_layouts.iter().map(|&(res, pso, _)| (res, pso)).collect();
        ensure!(immutable_layouts.len() == trace.immutable_layouts.len(), "duplicate immutable detile layout upload");
        let layout_scratch: BTreeMap<_, _> = trace.layout_scratch.iter().map(|&(scratch, layout, retile)| (scratch, (layout, retile))).collect();
        ensure!(layout_scratch.len() == trace.layout_scratch.len()
            && layout_scratch.values().map(|&(layout, _)| layout).collect::<BTreeSet<_>>().len() == layout_scratch.len()
            && layout_scratch.values().all(|(layout, _)| immutable_layouts.contains_key(layout)),
            "invalid private layout scratch ownership");
        let mut buffers = BTreeMap::new();
        let mut textures = BTreeMap::new();
        let mut late_readbacks = BTreeSet::new();
        for r in &frame.resources {
            if layout_scratch.contains_key(&r.id) {
                ensure!(!immutable_layouts.contains_key(&r.id) && !private_uploads.contains(&r.id)
                    && !private_scratch.contains(&r.id) && !detile_textures.contains(&r.id), "conflicting private layout scratch roles");
                let buffer = layout_scratch_buffer(frame, r)?;
                ensure!(buffers.insert(r.id, buffer).is_none(), "duplicate private layout scratch resource");
                continue;
            }
            if immutable_layouts.contains_key(&r.id) {
                ensure!(!private_uploads.contains(&r.id) && !private_scratch.contains(&r.id)
                    && !detile_textures.contains(&r.id), "conflicting immutable detile layout role");
                let buffer = immutable_layout_buffer(frame, r)?;
                ensure!(buffers.insert(r.id, buffer).is_none(), "duplicate immutable detile layout resource");
                continue;
            }
            if private_scratch.contains(&r.id) {
                ensure!(!private_uploads.contains(&r.id) && !r.idle
                    && r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0
                    && r.desc.flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 && r.desc.width > 0
                    && matches!(&r.place, Place::Committed { props, .. } if props.kind == D3D12_HEAP_TYPE_DEFAULT.0)
                    && r.state == [0] && !frame.contents.iter().any(|c| c.res == r.id),
                    "invalid private detile scratch resource");
                let buffer = Buffer { kind: D3D12_HEAP_TYPE_DEFAULT,
                    flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, len: r.desc.width, contents: Vec::new(), reserved: false };
                ensure!(buffers.insert(r.id, buffer).is_none(), "duplicate detile scratch resource");
                continue;
            }
            if private_uploads.contains(&r.id) {
                let upload = match &r.place {
                    Place::Committed { props, .. } => props.kind == D3D12_HEAP_TYPE_UPLOAD.0,
                    Place::Placed { heap, .. } => frame.heaps.iter().any(|entry| entry.id == *heap
                        && entry.props.kind == D3D12_HEAP_TYPE_UPLOAD.0),
                    _ => false,
                };
                ensure!(upload && r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0
                    && r.desc.flags == 0 && !frame.contents.iter().any(|c| c.res == r.id),
                    "detile metadata must describe a private UPLOAD buffer");
                let buffer = Buffer { kind: D3D12_HEAP_TYPE_UPLOAD, flags: D3D12_RESOURCE_FLAG_NONE,
                    len: r.desc.width, contents: Vec::new(), reserved: false };
                ensure!(buffers.insert(r.id, buffer).is_none(), "duplicate detile metadata resource");
                continue;
            }
            if textures::supported(&r.desc) {
                ensure!(!buffers.contains_key(&r.id) && !textures.contains_key(&r.id),
                    "duplicate resource identity {}", r.id);
                textures.insert(r.id, Texture::from_frame(frame, r, detile_textures.contains(&r.id))?);
                continue;
            }
            let (kind, reserved) = match &r.place {
                Place::Committed { props, flags: 0 } => (D3D12_HEAP_TYPE(props.kind), false),
                // The live allocator makes an ordinary committed buffer resident before using it.
                // Player creates its own resident DEFAULT allocation before seeding or issuing work.
                Place::Committed { props, flags } if *flags == D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0
                    && props.kind == D3D12_HEAP_TYPE_DEFAULT.0
                    && props.cpu == D3D12_CPU_PAGE_PROPERTY_UNKNOWN.0
                    && props.pool == D3D12_MEMORY_POOL_UNKNOWN.0 => (D3D12_HEAP_TYPE_DEFAULT, false),
                Place::Reserved {} => (D3D12_HEAP_TYPE_DEFAULT, true),
                _ => bail!(
                    "resource {} ({:?}) has unsupported placement {:?} for native buffer replay (descriptor {:?}, created in {:#x})",
                    r.id, r.name, r.place, r.desc, r.made_in
                ),
            };
            let flags = D3D12_RESOURCE_FLAGS(r.desc.flags);
            let late_readback = r.late && kind == D3D12_HEAP_TYPE_READBACK;
            if late_readback {
                let Place::Committed { props, .. } = &r.place else { unreachable!("readback buffer placement") };
                let state = D3D12_RESOURCE_STATE_COPY_DEST.0;
                ensure!(props.cpu == D3D12_CPU_PAGE_PROPERTY_UNKNOWN.0 && props.pool == D3D12_MEMORY_POOL_UNKNOWN.0
                    && r.made_in == state && r.state == [state as u32] && r.clear.is_none()
                    && r.desc.layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR.0 && r.desc.format == 0
                    && r.desc.height == 1 && r.desc.depth == 1 && r.desc.mips == 1 && r.desc.samples == [1, 0],
                    "late timestamp sink {} has an invalid readback description", r.id);
                late_readbacks.insert(r.id);
            }
            ensure!(
                (reserved || !r.late || late_readback)
                    && !r.idle
                    && r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0
                    && (flags == D3D12_RESOURCE_FLAG_NONE
                        || kind == D3D12_HEAP_TYPE_DEFAULT && flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                    && r.desc.width > 0
                    && matches!(
                        kind,
                        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK
                    ),
                "resource {} ({:?}) is outside the native buffer replay contract (placement {:?}, dimension {}, width {}, format {}, flags {:#x}, created in {:#x}, late {}, idle {})",
                r.id, r.name, r.place, r.desc.dimension, r.desc.width, r.desc.format, r.desc.flags, r.made_in, r.late, r.idle
            );
            let contents = initial_contents(frame, r, kind, reserved)?;
            let buffer = Buffer { kind, flags, len: r.desc.width, contents, reserved };
            ensure!(
                // Earlier Recorder archives wrote COMMON for CPU-visible
                // buffers. Their committed heap fixes the actual state.
                r.state == [buffer.initial_state().0 as u32] || r.state == [0],
                "buffer {} has an unsupported initial state",
                r.id
            );
            ensure!(!textures.contains_key(&r.id) && buffers.insert(r.id, buffer).is_none(),
                "duplicate resource identity {}", r.id);
        }
        let mut archived_layouts = BTreeMap::new();
        if !immutable_layouts.is_empty() {
            let mut saved = folder.map(|path| File::open(path.join("contents.bin"))).transpose()?;
            for &(id, _, digest) in &trace.immutable_layouts {
                let buffer = buffers.get(&id).context("immutable detile layout resource is missing")?;
                if let Some(saved) = &mut saved {
                    let mut bytes = vec![0; buffer.len as usize];
                    load_contents(saved, buffer.contents[0].file, &mut bytes)?;
                    ensure!(blake3::hash(&bytes).as_bytes() == &digest, "immutable detile layout {id} digest mismatch");
                    archived_layouts.insert(id, bytes);
                }
            }
        }
        ensure!(detile_textures.iter().all(|id| textures.contains_key(id)),
            "detile texture declaration has no matching supported Texture2D");
        ensure!(layout_scratch.keys().all(|id| buffers.contains_key(id)), "private layout scratch allocation is missing");
        let mut decoded = BTreeMap::new();
        let mut root_ids = BTreeSet::new();
        let mut pipeline_ids = BTreeSet::new();
        let mut signature_ids = BTreeSet::new();
        for &id in frame.submits.iter().flat_map(|batch| &batch.lists) {
            if let std::collections::btree_map::Entry::Vacant(slot) = decoded.entry(id) {
                let list = frame.lists.get(id as usize).context("missing command list")?;
                let commands = Cmd::all(&list.commands.0)?;
                for cmd in &commands {
                    match *cmd {
                        Cmd::RootSignature { graphics: false, root } => { root_ids.insert(root); }
                        Cmd::Pipeline { pso } => { pipeline_ids.insert(pso); }
                        Cmd::Indirect { signature, .. } => { signature_ids.insert(signature); }
                        _ => {}
                    }
                }
                slot.insert((list.kind, commands));
            }
        }
        let mut pipelines = BTreeMap::new();
        for pipeline in frame.pipelines.iter().filter(|pipeline| pipeline_ids.contains(&pipeline.id)) {
            let (mut signature, mut shader, mut flags) = (None, None, false);
            for part in &pipeline.parts {
                match part {
                    Part::Root { root } if signature.is_none() => signature = Some(*root),
                    Part::Code { kind, blob } if *kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0
                        && shader.is_none() && frame.codes.get(*blob as usize).is_some() => shader = Some(*blob),
                    Part::Plain { kind, data } if *kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0
                        && !flags && data.0.len() == 4 => flags = true,
                    _ => bail!("pipeline {} has an unsupported compute subobject", pipeline.id),
                }
            }
            let state = ComputePipeline {
                root: signature.context("compute pipeline lacks its captured root")?,
                code: shader.context("compute pipeline lacks captured shader bytecode")?,
                parts: &pipeline.parts,
            };
            root_ids.insert(state.root);
            ensure!(pipelines.insert(pipeline.id, state).is_none(), "duplicate pipeline {}", pipeline.id);
        }
        let mut roots = BTreeMap::new();
        for (id, blob) in frame.roots.iter().filter(|(id, _)| root_ids.contains(id)) {
            let root = root_signature(&blob.0).with_context(|| format!("compute root {id}"))?;
            ensure!(roots.insert(*id, root).is_none(), "duplicate root {id}");
        }
        ensure!(pipelines.values().all(|pipeline| roots.contains_key(&pipeline.root)), "compute pipeline root is missing");
        let shaders = folder.map_or(Ok(BTreeMap::new()), |folder| load_shaders(folder, &frame.codes, &pipelines))?;
        let immutable_pipelines: BTreeSet<_> = immutable_layouts.values().copied().collect();
        let cached_pipelines: BTreeSet<_> = pipelines.iter().filter_map(|(&id, pipeline)| {
            (!private_uploads.is_empty() && shaders.contains_key(&pipeline.code)
                && crate::gpudetile::matches_cached_shader(&frame.codes[pipeline.code as usize].hash)).then_some(id)
        }).collect();
        let transfers: BTreeMap<_, _> = pipelines.iter().filter_map(|(&id, pipeline)| {
            if cached_pipelines.contains(&id) { return Some((id, false)); }
            let immutable = immutable_pipelines.contains(&id);
            if (!immutable && private_uploads.is_empty()) || !shaders.contains_key(&pipeline.code) { return None; }
            // load_shaders verified this digest against the exact captured CS.
            let hash = &frame.codes[pipeline.code as usize].hash;
            let retile = [false, true].into_iter().find(|&retile| (!retile || immutable)
                && crate::gpudetile::matches_transfer_shader(hash, retile))?;
            Some((id, retile))
        }).collect();
        let mut direct = BTreeMap::new();
        for pipeline in pipelines.values().filter(|pipeline| roots[&pipeline.root].direct) {
            if let std::collections::btree_map::Entry::Vacant(slot) = direct.entry(pipeline.code) {
                let shader = shaders.get(&pipeline.code).context("missing DXIL for proof of direct heap access")?;
                let (bindings, texture_store) = bindless::prove_direct(shader)
                    .with_context(|| format!("direct heap DXIL {}", pipeline.code))?;
                slot.insert(DirectShader { bindings, texture_store });
            }
        }
        let mut signatures = BTreeMap::new();
        for signature in frame.signatures.iter().filter(|signature| signature_ids.contains(&signature.id)) {
            let dispatch = DispatchSignature::from_wire(signature)?;
            if dispatch.root != NONE {
                let root = roots.get(&dispatch.root).context("missing indirect command root signature")?;
                ensure!(dispatch.constants.iter().all(|&IndirectConstants { param, offset, words }|
                    matches!(root.parameters.get(param as usize), Some(RootParameter::Constants { words: total, .. })
                        if *total >= (offset + words) as usize)),
                    "indirect signature root constant range exceeds its parameter");
            }
            ensure!(signatures.insert(signature.id, dispatch).is_none(),
                "duplicate indirect command signature {}", signature.id);
        }

        let mut batches = Vec::new();
        let mut descriptors = Vec::new();
        let mut descriptor_timeline = DescriptorTimeline::new(frame)?;
        let mut accesses = Vec::new();
        let mut tile_accesses = Vec::new();
        let mut texture_accesses = Vec::new();
        let mut readback_writes = BTreeMap::<u32, Vec<(u64, u64)>>::new();
        let mut cached_rows = BTreeMap::new();
        for (i, batch) in frame.submits.iter().enumerate() {
            ensure!(batch.deltas.is_empty(), "batch {i} has unsupported CPU buffer updates");
            descriptor_timeline.update(&batch.views)?;
            let mut batch_descriptors = BatchDescriptors::default();
            let mut lists = Vec::new();
            let mut read = BTreeSet::new();
            let mut written = BTreeSet::new();
            let mut states = BTreeMap::new();
            let mut buffer_scopes = BTreeMap::new();
            let mut persistent_textures = BTreeSet::new();
            let mut subresource_states = BTreeMap::new();
            let mut pending_uavs = BTreeSet::new();
            let mut command_accesses = tiles::CommandAccesses::new();
            let mut command_index = 0;
            let mut texture_use = Vec::new();
            let mut used_metadata = BTreeSet::new();
            for &id in &batch.lists {
                let (kind, commands) = &decoded[&id];
                ensure!(
                    *kind == schedule.kinds[i].0,
                    "recorded list {id} differs from its queue type"
                );
                let mut list_plan = ListPlan {
                    buffers: &buffers, textures: &textures, roots: &roots,
                    pipelines: &pipelines, signatures: &signatures, kind: schedule.kinds[i],
                    states: &mut states, subresource_states: &mut subresource_states, buffer_scopes: &mut buffer_scopes,
                    read: &mut read, written: &mut written, readback_writes: &mut readback_writes,
                    persistent_textures: &mut persistent_textures, pending_uavs: &mut pending_uavs,
                    command_accesses: &mut command_accesses, command_index,
                    texture_use: &mut texture_use,
                    descriptors: &descriptor_timeline, batch_descriptors: &mut batch_descriptors,
                    root: None, pipeline: None, views: BTreeMap::new(), heap: None, sampler_heap: None, tables: BTreeMap::new(),
                    constants: BTreeMap::new(), direct: &direct, root_heap: None,
                    private_uploads: &private_uploads, metadata: &detile_metadata[i],
                    immutable_layouts: &immutable_layouts,
                    archived_layouts: &archived_layouts, transfers: &transfers,
                    layout_scratch: &layout_scratch, scratch_rows: BTreeSet::new(),
                    cached_pipelines: &cached_pipelines, cached_rows: &mut cached_rows,
                    private_scratch: &private_scratch,
                    used_metadata: &mut used_metadata, predication: None,
                };
                for cmd in commands {
                    list_plan.command(cmd).with_context(|| format!("native replay batch {i}, list {id}"))?;
                    list_plan.command_index += 1;
                }
                command_index = list_plan.command_index;
                ensure!(list_plan.predication.is_none(), "detile predicate was not reset before Close");
                lists.push(commands.clone());
            }
            ensure!(used_metadata.len() == detile_metadata[i].len(), "detile snapshot is unused in batch {i}");
            ensure!(buffer_scopes.is_empty(), "batch {i} leaves an enhanced buffer scope open");
            ensure!(subresource_states.values().all(|&state| state == D3D12_RESOURCE_STATE_COMMON),
                "batch {i} must return depth textures and their typed counterparts to COMMON at submission boundaries");
            ensure!(persistent_textures.is_empty() || schedule.kinds[i] == D3D12_COMMAND_LIST_TYPE_COPY,
                "batch {i} leaves a Texture2D in a non-decaying state");
            accesses.push((read, written));
            tile_accesses.push(command_accesses);
            texture_accesses.push(texture_use);
            batches.push(lists);
            descriptors.push(batch_descriptors);
        }
        let timestamps = TimestampPlan::new(&frame.query_heaps, trace, &batches)?;
        ensure!(late_readbacks.iter().all(|id| timestamps.sinks.contains_key(id)),
            "late readback needs a dedicated timestamp resolve and cannot contain deterministic output");
        for (&id, buffer) in &buffers {
            if buffer.kind == D3D12_HEAP_TYPE_READBACK {
                if timestamps.sinks.contains_key(&id) {
                    // The timestamp plan proved ordering on exact byte ranges.
                    // Other producers cannot participate in these timing sinks.
                    ensure!(!readback_writes.contains_key(&id),
                        "timestamp readback {id} also contains deterministic results");
                    continue;
                }
                let Some(ranges) = readback_writes.get_mut(&id) else {
                    // The recorder also inventories live, pooled readbacks
                    // whose producers ran outside the captured window.
                    ensure!(accesses.iter().all(|(read, written)| !read.contains(&id) && !written.contains(&id)),
                        "readback {id} is accessed without a supported producer");
                    continue;
                };
                ranges.sort_unstable();
                let mut covered = 0;
                for &(start, end) in ranges.iter() {
                    ensure!(start <= covered, "readback {id} contains unwritten bytes");
                    covered = covered.max(end);
                }
                ensure!(
                    covered == buffer.len,
                    "readback {id} contains unwritten bytes"
                );
            }
        }
        let mut mirrors = BTreeSet::new();
        for &(id, _) in &trace.mirror_hashes {
            ensure!(!timestamps.sinks.contains_key(&id) && mirrors.insert(id)
                && readback_writes.contains_key(&id),
                "invalid or duplicate mirror readback {id}");
        }
        let tiles = TilePlan::new(frame, trace, &buffers)?;
        let initial_textures = textures.iter().flat_map(|(&res, texture)| {
            (0..texture.subresources()).filter(move |_| !texture.snapshot.is_empty()).map(move |sub| (res, sub))
        }).collect();
        let (tile_copy_updates, mapping_completions) = check_dependencies(trace, &schedule.edges, &accesses, &batches, &tiles, &tile_accesses,
            TextureHazards { initial: initial_textures, batches: &texture_accesses })?;
        Ok(Self {
            buffers,
            detile_metadata,
            private_uploads,
            textures,
            roots,
            pipelines,
            shaders,
            signatures,
            batches,
            descriptors,
            schedule,
            tiles,
            tile_copy_updates,
            mapping_completions,
            timestamps,
            readback_outputs: readback_writes.into_keys().collect(),
        })
    }
}

fn layout_scratch_buffer<'a>(frame: &'a Frame, r: &super::wire::Resource) -> Result<Buffer<'a>> {
    let desc = &r.desc;
    let flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ensure!(matches!(&r.place, Place::Committed { props, flags }
        if props.kind == D3D12_HEAP_TYPE_DEFAULT.0 && props.cpu == D3D12_CPU_PAGE_PROPERTY_UNKNOWN.0
            && props.pool == D3D12_MEMORY_POOL_UNKNOWN.0
            && matches!(D3D12_HEAP_FLAGS(*flags), D3D12_HEAP_FLAG_NONE | D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT))
        && !r.idle && r.clear.is_none() && r.made_in == 0 && r.state == [0]
        && desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0 && desc.layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR.0
        && desc.alignment == u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
        && desc.flags == flags.0 && desc.format == 0 && desc.samples == [1, 0]
        && desc.height == 1 && desc.depth == 1 && desc.mips == 1 && (4..=u64::from(u32::MAX)).contains(&desc.width)
        && desc.width.is_multiple_of(4) && !frame.contents.iter().any(|content| content.res == r.id),
        "invalid private layout scratch DEFAULT buffer {}", r.id);
    Ok(Buffer { kind: D3D12_HEAP_TYPE_DEFAULT, flags, len: desc.width, contents: Vec::new(), reserved: false })
}

fn immutable_layout_buffer<'a>(frame: &'a Frame, r: &super::wire::Resource) -> Result<Buffer<'a>> {
    let upload = |props: &super::wire::HeapProps| {
        props.kind == D3D12_HEAP_TYPE_UPLOAD.0 && props.cpu == D3D12_CPU_PAGE_PROPERTY_UNKNOWN.0
            && props.pool == D3D12_MEMORY_POOL_UNKNOWN.0
    };
    let alignment = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let valid_place = match &r.place {
        Place::Committed { props, flags } => upload(props)
            && matches!(D3D12_HEAP_FLAGS(*flags), D3D12_HEAP_FLAG_NONE | D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT),
        Place::Placed { heap, offset } => frame.heaps.iter().any(|entry| entry.id == *heap && upload(&entry.props)
            && (entry.flags & !D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0) == D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS.0
            && offset.is_multiple_of(alignment) && offset.checked_add(alignment).is_some_and(|end| end <= entry.size)),
        _ => false,
    };
    let state = D3D12_RESOURCE_STATE_GENERIC_READ.0;
    let desc = &r.desc;
    ensure!(valid_place && !r.idle && r.clear.is_none() && r.made_in == state && r.state == [state as u32]
        && desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0 && desc.layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR.0
        && desc.alignment == alignment && desc.flags == 0 && desc.format == 0 && desc.samples == [1, 0]
        && desc.height == 1 && desc.depth == 1 && desc.mips == 1 && (16..=alignment).contains(&desc.width)
        && desc.width.is_multiple_of(4), "invalid immutable detile layout UPLOAD resource {}", r.id);
    let contents: Vec<_> = frame.contents.iter().filter(|content| content.res == r.id).collect();
    ensure!(matches!(contents.as_slice(), [content]
        if content.first == 0 && content.count == 1 && content.len == desc.width && content.file != ZERO),
        "immutable detile layout {} requires one exact payload", r.id);
    Ok(Buffer { kind: D3D12_HEAP_TYPE_UPLOAD, flags: D3D12_RESOURCE_FLAG_NONE, len: desc.width, contents, reserved: false })
}

fn initial_contents<'a>(frame: &'a Frame, r: &super::wire::Resource, kind: D3D12_HEAP_TYPE, reserved: bool) -> Result<Vec<&'a Content>> {
    let mut chunks = frame.contents.iter().filter(|c| c.res == r.id).collect::<Vec<_>>();
    if kind == D3D12_HEAP_TYPE_READBACK {
        ensure!(chunks.is_empty(), "initial readback contents are unsupported");
        return Ok(chunks);
    }
    if reserved {
        return Ok(chunks);
    }
    chunks.sort_unstable_by_key(|content| content.first);
    let mut end = 0u64;
    for content in &chunks {
        ensure!(content.first == end && content.len > 0, "buffer {} snapshot has a gap or overlap", r.id);
        end = end.checked_add(content.len).context("buffer snapshot length overflow")?;
    }
    ensure!(end == r.desc.width, "buffer {} requires a complete initial snapshot", r.id);
    Ok(chunks)
}

struct ListPlan<'a, 'frame> {
    buffers: &'a BTreeMap<u32, Buffer<'frame>>,
    textures: &'a BTreeMap<u32, Texture<'frame>>,
    roots: &'a BTreeMap<u32, Root<'frame>>,
    pipelines: &'a BTreeMap<u32, ComputePipeline<'frame>>,
    signatures: &'a BTreeMap<u32, DispatchSignature>,
    kind: D3D12_COMMAND_LIST_TYPE,
    states: &'a mut BTreeMap<u32, D3D12_RESOURCE_STATES>,
    subresource_states: &'a mut BTreeMap<(u32, u32), D3D12_RESOURCE_STATES>,
    buffer_scopes: &'a mut BTreeMap<u32, D3D12_BARRIER_ACCESS>,
    read: &'a mut BTreeSet<u32>,
    written: &'a mut BTreeSet<u32>,
    readback_writes: &'a mut BTreeMap<u32, Vec<(u64, u64)>>,
    persistent_textures: &'a mut BTreeSet<u32>,
    pending_uavs: &'a mut BTreeSet<Access>,
    command_accesses: &'a mut tiles::CommandAccesses,
    command_index: usize,
    texture_use: &'a mut Vec<(u32, u32, TextureUse)>,
    descriptors: &'a DescriptorTimeline<'frame>,
    batch_descriptors: &'a mut BatchDescriptors,
    root: Option<u32>,
    pipeline: Option<u32>,
    views: BTreeMap<u32, (u8, u32, u64)>,
    heap: Option<u32>,
    sampler_heap: Option<u32>,
    root_heap: Option<u32>,
    tables: BTreeMap<u32, Vec<ViewAccess>>,
    constants: BTreeMap<u32, Vec<Option<u32>>>,
    direct: &'a BTreeMap<u32, DirectShader>,
    private_uploads: &'a BTreeSet<u32>,
    immutable_layouts: &'a BTreeMap<u32, u32>,
    archived_layouts: &'a BTreeMap<u32, Vec<u8>>,
    transfers: &'a BTreeMap<u32, bool>,
    layout_scratch: &'a BTreeMap<u32, (u32, bool)>,
    scratch_rows: BTreeSet<(u32, LinearRows)>,
    cached_pipelines: &'a BTreeSet<u32>,
    cached_rows: &'a mut BTreeMap<u32, (u32, BTreeSet<LinearRows>)>,
    private_scratch: &'a BTreeSet<u32>,
    metadata: &'a BTreeMap<u32, &'frame [u8]>,
    used_metadata: &'a mut BTreeSet<u32>,
    predication: Option<DetileScope>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LinearRows {
    offset: u64,
    pitch: u32,
    visible_bytes: u64,
    count: u32,
}

impl LinearRows {
    fn copy(location: &Loc, visible_bytes: u64) -> Result<Self> {
        let Loc::Placed { offset, size: [_, count, 1], pitch, .. } = *location else {
            bail!("private layout scratch requires a complete 2D copy footprint");
        };
        Ok(Self { offset, pitch, visible_bytes, count })
    }

    fn dispatch(constants: &[Option<u32>], groups: [u32; 3], len: u64, retile: bool) -> Result<Self> {
        let word = |at: usize| constants.get(at).copied().flatten().context("missing private layout dispatch constant");
        let element = word(1)?;
        let width = word(2)?;
        let count = word(3)?;
        let pitch = word(17)?;
        let offset = u64::from(word(16)?);
        let visible_bytes = u64::from(width) * u64::from(element);
        let packed_bytes = visible_bytes.next_multiple_of(4);
        ensure!(matches!(element, 1 | 2 | 4 | 8 | 16) && width != 0 && count != 0 && word(4)? == 1
            && offset.is_multiple_of(u64::from(element.max(4))) && pitch.is_multiple_of(element.max(4))
            && packed_bytes <= u64::from(pitch) && (u64::from(count) - 1) * u64::from(pitch) + offset + packed_bytes <= len,
            "private layout dispatch exceeds its linear scratch footprint");
        let columns = u32::try_from(packed_bytes / u64::from(element.max(4)))?;
        ensure!(columns == word(19)? && groups == [if retile { width } else { columns }.div_ceil(64), count, 1],
            "private layout dispatch does not cover its linear scratch rows");
        Ok(Self { offset, pitch, visible_bytes, count })
    }
}

// GDKX 261000 SetPredication remarks: each new list starts disabled and
// an operation is suppressed when its value matches the selected comparison.
// Only detile's binary CPU-owned latch and its Dispatch/copy scope have an
// available per-Execute snapshot. Keep the hardware predicate on replay.
struct DetileScope {
    metadata: u32,
    skip: bool,
    scratch: Option<u32>,
    copied: bool,
}

fn detile_predicate(bytes: &[u8], len: u64, offset: u64) -> Result<bool> {
    ensure!(bytes.len() as u64 == len && offset >= 16 && offset.is_multiple_of(8) && offset.checked_add(8) == Some(len),
        "invalid detile metadata width or predicate offset");
    let value = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().expect("validated predicate extent"));
    ensure!(value <= 1, "invalid detile predicate value");
    Ok(value == 1)
}

impl ListPlan<'_, '_> {
    fn is_cached_detile(&self) -> bool {
        self.pipeline.is_some_and(|pso| self.cached_pipelines.contains(&pso))
    }

    fn cached_view(&self, parameter: u32) -> Option<u32> {
        if !self.is_cached_detile() { return None; }
        self.views.get(&parameter).map(|&(_, resource, _)| resource)
    }

    fn cached_detile_value(&self, metadata: u32) -> Result<bool> {
        let bytes = self.metadata.get(&metadata).context("missing per-Execute detile cache decision")?;
        let constants = self.constants.get(&0).context("missing cached detile job constants")?;
        let offset = constants.get(22).copied().flatten().context("missing detile cache decision offset")?;
        ensure!(constants.get(23) == Some(&Some(0)), "diagnostic witness escaped the cached detile recording");
        detile_predicate(bytes, self.buffers[&metadata].len, u64::from(offset))
    }

    fn supports_scoped_texture_state(&self, texture: &Texture<'_>, state: D3D12_RESOURCE_STATES) -> bool {
        // Both shader queue kinds can record full buffered plane copies.
        // DSV writes still require Direct. Copy uses implicit COMMON layout.
        matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
            && match state {
                D3D12_RESOURCE_STATE_COMMON | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST => true,
                D3D12_RESOURCE_STATE_DEPTH_WRITE => texture.depth() && self.kind == D3D12_COMMAND_LIST_TYPE_DIRECT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS => texture.unordered(),
                _ => false,
            }
    }

    fn subresource_access(&self, resource: u32, sub: u32, wanted: D3D12_RESOURCE_STATES) -> Result<()> {
        let texture = &self.textures[&resource];
        let state = self.subresource_states.get(&(resource, sub)).copied().unwrap_or(texture.entry);
        if self.kind == D3D12_COMMAND_LIST_TYPE_COPY {
            // Copy has a COMMON texture layout. Direct must return the
            // selected plane to COMMON before the recorded fence handoff.
            ensure!(wanted == D3D12_RESOURCE_STATE_COPY_SOURCE && state == D3D12_RESOURCE_STATE_COMMON,
                "Copy-queue scoped texture readback requires COMMON layout");
        } else {
            ensure!(self.supports_scoped_texture_state(texture, wanted) && state == wanted,
                "native texture {resource} subresource {sub} requires an explicit compatible state: {:?} needs {wanted:?}, found {state:?}", self.kind);
        }
        Ok(())
    }

    fn access(&mut self, resource: u32, wanted: D3D12_RESOURCE_STATES) -> Result<()> {
        ensure!(!self.immutable_layouts.contains_key(&resource) || wanted == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            "immutable detile layout escaped its read-only shader binding");
        if let Some(&(_, retile)) = self.layout_scratch.get(&resource) {
            let valid = if retile {
                matches!(wanted, D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
            } else {
                matches!(wanted, D3D12_RESOURCE_STATE_UNORDERED_ACCESS | D3D12_RESOURCE_STATE_COPY_SOURCE)
            };
            ensure!(valid, "private layout scratch access disagrees with its transfer direction");
        }
        if self.private_scratch.contains(&resource) {
            ensure!((self.predication.as_ref().is_some_and(|scope| scope.scratch == Some(resource))
                || self.cached_view(2) == Some(resource))
                && matches!(wanted, D3D12_RESOURCE_STATE_UNORDERED_ACCESS | D3D12_RESOURCE_STATE_COPY_SOURCE),
                "private detile scratch escaped its predicate scope");
        }
        if self.private_uploads.contains(&resource) {
            ensure!(wanted == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                && (self.predication.as_ref().is_some_and(|scope| scope.metadata == resource)
                    || self.cached_view(3) == Some(resource)),
                "detile metadata escaped its predicate scope");
        }
        if let Some(texture) = self.textures.get(&resource) {
            ensure!(!texture.per_subresource(), "texture access requires an explicit subresource");
            ensure!(!texture.detile || self.kind != D3D12_COMMAND_LIST_TYPE_COPY || texture.entry == D3D12_RESOURCE_STATE_COMMON,
                "detile texture access requires a queue that accepts its native entry state");
            ensure!(matches!(wanted, D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COPY_SOURCE
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
                || wanted == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && texture.unordered(),
                "unsupported Texture2D access state");
            let state = self.states.entry(resource).or_insert(texture.entry);
            if *state == D3D12_RESOURCE_STATE_COMMON && wanted != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                *state = wanted;
                if wanted == D3D12_RESOURCE_STATE_COPY_DEST {
                    self.persistent_textures.insert(resource);
                }
            }
            ensure!(*state == wanted, "Texture2D {resource} needs state {wanted:?}, found {state:?}");
            return Ok(());
        }
        let buffer = self.buffers.get(&resource).context("unknown buffer access")?;
        if let Some(&access) = self.buffer_scopes.get(&resource) {
            ensure!(matches!((access, wanted),
                (D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE)
                | (D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST)
                | (D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
                | (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
                | (D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)),
                "buffer {resource} access does not match its enhanced scope");
            return Ok(());
        }
        ensure!(!buffer.reserved || wanted != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            "reserved buffer SRV requires an enhanced Compute scope");
        ensure!(!buffer.reserved || wanted != D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            "reserved buffer indirect read requires an enhanced scope");
        let state = self.states.entry(resource).or_insert_with(|| buffer.initial_state());
        if *state == D3D12_RESOURCE_STATE_COMMON {
            // These legacy buffer states can be implicitly promoted on
            // Windows. Legacy buffer state decays at the Execute boundary.
            *state = wanted;
        }
        ensure!(state.contains(wanted), "buffer {resource} needs state {wanted:?}, found {state:?}");
        Ok(())
    }

    fn barrier(&mut self, barrier: &Barrier) -> Result<()> {
        match *barrier {
            Barrier::Transition { flags: 0, res, sub, before, after }
                if self.textures.get(&res).is_some_and(Texture::per_subresource) =>
            {
                let texture = &self.textures[&res];
                let legal = |state| self.supports_scoped_texture_state(texture, D3D12_RESOURCE_STATES(state));
                ensure!(before != after && legal(before) && legal(after),
                    "invalid transition for Texture2D {res} on {:?}: {before:#x} -> {after:#x}", self.kind);
                let selection = if sub == ALL { 0..texture.subresources() } else {
                    ensure!(sub < texture.subresources(), "invalid depth transition subresource");
                    sub..sub + 1
                };
                for sub in selection {
                    let state = self.subresource_states.entry((res, sub)).or_insert(texture.entry);
                    ensure!(state.0 == before, "invalid transition for Texture2D {res} subresource {sub}");
                    *state = D3D12_RESOURCE_STATES(after);
                    self.pending_uavs.remove(&Access::Subresource(res, sub));
                    self.texture_use.push((res, sub, TextureUse::Transition));
                }
            }
            Barrier::Transition { flags: 0, res, sub: ALL | 0, before, after } if self.textures.contains_key(&res) => {
                let texture = &self.textures[&res];
                let state = self.states.entry(res).or_insert(texture.entry);
                ensure!(!texture.detile || self.kind != D3D12_COMMAND_LIST_TYPE_COPY || texture.entry == D3D12_RESOURCE_STATE_COMMON,
                    "detile texture transition requires a queue that accepts its native entry state");
                let legal = |flags| {
                    matches!(D3D12_RESOURCE_STATES(flags),
                    D3D12_RESOURCE_STATE_COMMON | D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COPY_SOURCE)
                    || self.kind != D3D12_COMMAND_LIST_TYPE_COPY
                        && (flags == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
                            || texture.unordered() && flags == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0)
                };
                ensure!(state.0 == before && before != after && legal(before) && legal(after),
                    "invalid transition for Texture2D {res}");
                self.pending_uavs.remove(&Access::Resource(res));
                *state = D3D12_RESOURCE_STATES(after);
                if *state == texture.entry {
                    self.persistent_textures.remove(&res);
                } else {
                    self.persistent_textures.insert(res);
                }
                self.written.insert(res);
            }
            Barrier::Transition { flags: 0, res, sub: sub @ (ALL | 0), before, after } => {
                let buffer = self.buffers.get(&res).ok_or(UnknownTransition { resource: res, subresource: sub, before, after })?;
                ensure!(!self.buffer_scopes.contains_key(&res), "legacy transition inside an enhanced buffer scope");
                let state = self.states.entry(res).or_insert_with(|| buffer.initial_state());
                let copy_legal = |s| matches!(D3D12_RESOURCE_STATES(s), D3D12_RESOURCE_STATE_COMMON
                    | D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST);
                let indirect_reads = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
                    | D3D12_RESOURCE_STATE_COPY_SOURCE.0;
                let legal = |s| copy_legal(s) || self.kind != D3D12_COMMAND_LIST_TYPE_COPY
                    && (s & !indirect_reads == 0
                        || s == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
                            && buffer.flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
                let valid_states = if buffer.reserved {
                    // Copy and Compute split transfers use scoped copy states.
                    matches!(self.kind, D3D12_COMMAND_LIST_TYPE_COPY | D3D12_COMMAND_LIST_TYPE_COMPUTE) && (matches!(
                        (D3D12_RESOURCE_STATES(before), D3D12_RESOURCE_STATES(after)),
                        (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST)
                            | (D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
                    ) || self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE && before != after && legal(before) && legal(after)
                        && [before, after].contains(&D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0))
                } else {
                    before != after && legal(before) && legal(after)
                };
                ensure!(buffer.kind == D3D12_HEAP_TYPE_DEFAULT && state.0 == before && valid_states,
                    "invalid transition for buffer {res}");
                *state = D3D12_RESOURCE_STATES(after);
                self.pending_uavs.remove(&Access::Resource(res));
                self.written.insert(res);
            }
            Barrier::Uav { flags: 0, res: NONE }
                if matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE) =>
            {
                // This orders UAV accesses on the issuing queue without adding a fence or a resource write.
                self.pending_uavs.clear();
            }
            Barrier::Uav { flags: 0, res } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY
                && self.textures.get(&res).is_some_and(Texture::per_subresource) =>
            {
                ensure!(self.subresource_states.range((res, 0)..=(res, u32::MAX))
                    .any(|(_, &state)| state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    "UAV barrier requires a Texture2D subresource in UNORDERED_ACCESS state");
                self.pending_uavs.retain(|access| !matches!(access, Access::Subresource(resource, _) if *resource == res));
            }
            Barrier::Uav { flags: 0, res } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                ensure!(self.states.get(&res) == Some(&D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    "UAV barrier requires a resource in UNORDERED_ACCESS state");
                self.pending_uavs.remove(&Access::Resource(res));
                self.written.insert(res);
            }
            Barrier::Alias { flags: 0, before: NONE, after }
                if matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COPY | D3D12_COMMAND_LIST_TYPE_COMPUTE) =>
            {
                ensure!(self.buffers.get(&after).is_some_and(|b| b.reserved)
                    && !self.buffer_scopes.contains_key(&after)
                    && self.states.get(&after).is_none_or(|&state| state == D3D12_RESOURCE_STATE_COMMON),
                    "alias activation requires a reserved buffer in COMMON");
                self.written.insert(after);
            }
            Barrier::Transition { flags: 0, res, sub, before, after }
                if !self.textures.contains_key(&res) && !self.buffers.contains_key(&res) =>
            {
                return Err(UnknownTransition { resource: res, subresource: sub, before, after }.into());
            }
            _ => bail!("unsupported native replay barrier {barrier:?}"),
        }
        Ok(())
    }

    fn buffer_barrier(&mut self, b: &BufferBarrier) -> Result<()> {
        let buffer = self.buffers.get(&b.res).context("unknown enhanced barrier buffer")?;
        ensure!(buffer.kind == D3D12_HEAP_TYPE_DEFAULT && b.offset == 0 && (b.size == u64::MAX || b.size == buffer.len),
            "enhanced buffer barrier requires a whole DEFAULT buffer");
        ensure!(self.states.get(&b.res).is_none_or(|&state| state == D3D12_RESOURCE_STATE_COMMON),
            "enhanced buffer barrier requires legacy COMMON");
        let access = |a| D3D12_BARRIER_ACCESS(a);
        let sync = |s| D3D12_BARRIER_SYNC(s);
        let common = (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
        let before = (sync(b.sync_before), access(b.access_before));
        let after = (sync(b.sync_after), access(b.access_after));
        let legal = |(sync, access)| {
            sync == D3D12_BARRIER_SYNC_COPY
                && matches!(access, D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_COPY_DEST)
                || buffer.reserved && self.kind != D3D12_COMMAND_LIST_TYPE_COPY
                    && sync == D3D12_BARRIER_SYNC_EXECUTE_INDIRECT && access == D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                || buffer.reserved && matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && sync == D3D12_BARRIER_SYNC_COMPUTE_SHADING
                    && (access == D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                        || access == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            && buffer.flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
        };
        if before == common && legal(after) {
            ensure!(self.buffer_scopes.insert(b.res, after.1).is_none(), "enhanced buffer scope already open");
        } else if legal(before) && after == common {
            ensure!(self.buffer_scopes.remove(&b.res) == Some(before.1), "enhanced buffer scope does not match its opener");
            self.pending_uavs.remove(&Access::Resource(b.res));
        } else {
            bail!("unsupported enhanced buffer synchronization or access masks for resource {} on {:?}: {before:?} -> {after:?}", b.res, self.kind);
        }
        self.written.insert(b.res);
        Ok(())
    }

    fn xor_footprint(&self, pso: u32, param: u32, groups: Option<[u32; 3]>, offset: u64, len: u64, retile: bool)
        -> Result<Option<detile_footprint::Footprint>>
    {
        if self.transfers.get(&pso) != Some(&retile) || param != if retile { 2 } else { 1 } { return Ok(None); }
        let (Some(groups), Some(&(slot::SRV, layout, 0))) = (groups, self.views.get(&3)) else { return Ok(None); };
        let bytes: &[u8] = if let Some(scope) = &self.predication {
            if retile || scope.metadata != layout || scope.skip { return Ok(None); }
            let bytes = self.metadata.get(&layout).context("missing per-Execute XOR transfer layout")?;
            // SetPredication already checked the aligned final DWORD pair
            // and its binary value. Only the immutable prefix holds tables.
            &bytes[..bytes.len() - 8]
        } else if self.cached_view(3) == Some(layout) {
            if self.cached_detile_value(layout)? { return Ok(None); }
            let bytes = self.metadata.get(&layout).context("missing per-Execute cached XOR transfer layout")?;
            &bytes[..bytes.len() - 8]
        } else {
            if self.immutable_layouts.get(&layout) != Some(&pso) { return Ok(None); }
            if retile {
                let Some(&(slot::SRV, scratch, 0)) = self.views.get(&1) else { return Ok(None); };
                if self.layout_scratch.get(&scratch) != Some(&(layout, true)) { return Ok(None); }
            }
            self.archived_layouts.get(&layout).context("missing immutable XOR transfer layout")?
        };
        let constants = self.constants.get(&0).context("missing XOR transfer constants")?;
        detile_footprint::xor_block(constants, groups, bytes, offset, len, retile)
    }

    fn dispatch_bindings(&mut self, groups: Option<[u32; 3]>, indirect_constants: &[IndirectConstants]) -> Result<()> {
        let root = self.root.context("dispatch without a compute signature")?;
        let pso = self.pipeline.context("dispatch without a compute pipeline")?;
        let complete = self.roots[&root].parameters.iter().enumerate().all(|(param, layout)| {
            let param = param as u32;
            match layout {
                RootParameter::View { .. } => self.views.contains_key(&param),
                RootParameter::Table(_) => self.tables.contains_key(&param),
                RootParameter::Constants { words, .. } => (0..*words).all(|word| {
                    let word = word as u32;
                    indirect_word(indirect_constants, param, word)
                        || self.constants.get(&param).and_then(|values| values.get(word as usize)).is_some_and(Option::is_some)
                }),
            }
        });
        ensure!(self.pipelines[&pso].root == root && complete, "dispatch bindings are incomplete");
        if let Some(&(_, resource, _)) = self.views.get(&3)
            && let Some(&producer) = self.immutable_layouts.get(&resource)
        {
            ensure!(producer == pso && groups.is_some() && self.predication.is_none()
                && matches!(self.roots[&root].parameters.as_slice(), [
                    RootParameter::Constants { words: crate::gpudetile::CONSTANTS, register: 0, space: 0 },
                    RootParameter::View { kind: slot::SRV, register: 0, space: 0 },
                    RootParameter::View { kind: slot::UAV, register: 0, space: 0 },
                    RootParameter::View { kind: slot::SRV, register: 1, space: 0 }]),
                "immutable detile layout requires its recorded direct detile dispatch and root ABI");
        }
        for (&param, &(_, scratch, _)) in &self.views {
            if let Some(&(layout, retile)) = self.layout_scratch.get(&scratch) {
                ensure!(self.views.get(&3) == Some(&(slot::SRV, layout, 0))
                    && self.immutable_layouts.get(&layout) == Some(&pso)
                    && param == if retile { 1 } else { 2 }, "private layout scratch does not belong to this dispatch");
                let constants = self.constants.get(&0).context("private layout scratch has no job constants")?;
                let groups = groups.context("private layout scratch does not support ExecuteIndirect")?;
                let rows = LinearRows::dispatch(constants, groups, self.buffers[&scratch].len, retile)?;
                if retile {
                    ensure!(self.scratch_rows.contains(&(scratch, rows)), "retile reads linear scratch rows before their texture copy");
                } else {
                    self.scratch_rows.insert((scratch, rows));
                }
            }
        }
        let direct = if self.roots[&root].direct {
            self.direct_bindings(root, pso, indirect_constants)?
        } else {
            BTreeSet::new()
        };
        let mut skip = self.predication.as_ref().is_some_and(|scope| scope.skip);
        if let Some(metadata) = self.cached_view(3) {
            skip = self.cached_detile_value(metadata)?;
        }
        let mut uavs = BTreeSet::new();
        for (param, (kind, res, offset)) in self.views.iter().map(|(&param, &view)| (param, view)).collect::<Vec<_>>() {
            if kind == slot::SRV {
                self.access(res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)?;
                if !skip {
                    self.read.insert(res);
                    let buffer = &self.buffers[&res];
                    if buffer.reserved && groups.is_none_or(|groups| !groups.contains(&0)) {
                        let exact = self.xor_footprint(pso, param, groups, offset, buffer.len, false)?;
                        let commands = self.command_accesses.entry(self.command_index).or_default();
                        if let Some(exact) = exact {
                            commands.extend(exact.ranges.into_iter().map(|range| (res, range, tiles::TileAccess::Read)));
                        } else {
                            // An unrecognized root SRV has no descriptor bounds.
                            commands.push((res, 0..buffer.len, tiles::TileAccess::Read));
                        }
                    }
                }
            } else {
                self.access(res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
                if !skip { self.written.insert(res); }
                let buffer = &self.buffers[&res];
                if buffer.reserved {
                    ensure!(self.predication.is_none(), "reserved root UAV in an unsupported predicated Dispatch");
                    if groups.is_none_or(|groups| !groups.contains(&0)) {
                        if let Some(exact) = self.xor_footprint(pso, param, groups, offset, buffer.len, true)? {
                            let access = if exact.element < 4 { tiles::TileAccess::ReadWrite } else { tiles::TileAccess::Write };
                            self.command_accesses.entry(self.command_index).or_default()
                                .extend(exact.ranges.into_iter().map(|range| (res, range, access)));
                            uavs.insert(Access::Resource(res));
                            continue;
                        }
                        let store = self.direct.get(&self.pipelines[&pso].code)
                            .filter(|_| self.roots[&root].direct)
                            .and_then(|shader| shader.texture_store.as_ref().filter(|store|
                                shader.bindings.first().is_some_and(|binding| binding.index == store.source)));
                        // Dimensions come from the single-mip Texture2D view
                        // resolved on this Execute, not the recording's slot.
                        let exact = match (groups, store, &self.roots[&root].parameters[param as usize], direct.first()) {
                            (Some(groups), Some(store), RootParameter::View { register, space, .. }, Some(texture))
                                if (*register, *space) == (store.register, store.space) && direct.len() == 1 =>
                            {
                                store.range(groups, self.textures[&texture.resource].dimensions(), offset, buffer.len)
                            }
                            _ => None,
                        };
                        let (range, access) = exact.map_or((offset..buffer.len, tiles::TileAccess::ReadWrite),
                            |range| (range, tiles::TileAccess::Write));
                        self.command_accesses.entry(self.command_index).or_default().push((res, range, access));
                        uavs.insert(Access::Resource(res));
                    }
                }
            }
        }
        let table_views: Vec<_> = self.tables.values().flatten().copied()
            .chain(direct).collect();
        for ViewAccess { kind, resource, texture } in table_views {
            let state = if kind == slot::UAV { D3D12_RESOURCE_STATE_UNORDERED_ACCESS }
                else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            if let Some(view) = texture {
                let image = &self.textures[&resource];
                for sub in view.subresources(image) {
                    if image.per_subresource() {
                        self.subresource_access(resource, sub, state)?;
                    }
                    // Without a proof of complete coverage, a UAV access
                    // needs previous contents and may update the selected mip.
                    let operation = if kind == slot::UAV && image.per_subresource() {
                        uavs.insert(Access::Subresource(resource, sub));
                        TextureUse::PartialWrite
                    } else {
                        TextureUse::Read
                    };
                    self.texture_use.push((resource, sub, operation));
                }
                if image.per_subresource() {
                    // Scoped views don't add resource-wide ordering between
                    // independent planes, slices or mips.
                    continue;
                }
            }
            self.access(resource, state)?;
            self.read.insert(resource);
            if kind == slot::UAV {
                self.written.insert(resource);
                uavs.insert(Access::Resource(resource));
            }
        }
        // The archive gives descriptor ranges, but no per-dispatch texel
        // footprints. Only captured synchronization proves ordering here.
        ensure!(self.pending_uavs.is_disjoint(&uavs),
            "repeated UAV access without a recorded ordering barrier");
        self.pending_uavs.extend(uavs);
        Ok(())
    }

    fn direct_bindings(&mut self, root: u32, pso: u32, indirect_constants: &[IndirectConstants]) -> Result<BTreeSet<ViewAccess>> {
        let heap = self.root_heap.filter(|heap| Some(*heap) == self.heap)
            .context("direct heap changed after the root signature was bound")?;
        let shader = self.direct.get(&self.pipelines[&pso].code).context("missing direct heap DXIL proof")?;
        let mut reachable = BTreeSet::new();
        for &bindless::Binding { index, addend, view } in &shader.bindings {
            let base = match index {
                bindless::Index::Immediate(value) => value,
                bindless::Index::RootDword { register, space, dword, shift } => {
                    let mut matching = self.roots[&root].parameters.iter().enumerate()
                        .filter(|&(_, param)| matches!(param, RootParameter::Constants {
                            register: r, space: s, ..
                        } if *r == register && *s == space));
                    let (parameter, _) = matching.next().context("direct index CBuffer has no root constants")?;
                    ensure!(matching.next().is_none(), "multiple root constants match the direct index CBuffer");
                    ensure!(!indirect_word(indirect_constants, parameter as u32, dword as u32),
                        "GPU-written indirect constants cannot select direct heap descriptors");
                    let word = self.constants.get(&(parameter as u32)).and_then(|words| words.get(dword))
                        .and_then(|word| *word).context("direct index root DWORD was not initialized")?;
                    word >> shift
                }
            };
            let index = base.checked_add(addend).context("direct heap slot index overflows")?;
            reachable.insert((index, view));
        }
        self.descriptors.resolve_direct(heap, &reachable, self.buffers, self.textures, self.batch_descriptors)
    }

    fn texture_buffer_access(&mut self, location: &Loc, row_bytes: u64, access: tiles::TileAccess) {
        let Loc::Placed { res, offset, size, pitch, .. } = *location else {
            unreachable!("validated texture footprint");
        };
        if self.buffers[&res].reserved {
            let ranges = (0..u64::from(size[1])).map(|row| {
                let at = offset + row * u64::from(pitch);
                (res, at..at + row_bytes, access)
            });
            self.command_accesses.entry(self.command_index).or_default().extend(ranges);
        }
    }

    fn indirect_read(&mut self, resource: u32, at: u64, len: u64) -> Result<()> {
        let buffer = self.buffers.get(&resource).context("missing indirect buffer")?;
        ensure!(buffer.kind != D3D12_HEAP_TYPE_READBACK
            && at.is_multiple_of(4) && at.checked_add(len).is_some_and(|end| end <= buffer.len),
            "invalid indirect buffer range for resource {resource}");
        if buffer.reserved && len != 0 {
            self.command_accesses.entry(self.command_index).or_default().push((resource, at..at + len, tiles::TileAccess::Read));
        }
        self.access(resource, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)?;
        self.read.insert(resource);
        Ok(())
    }

    fn command(&mut self, cmd: &Cmd) -> Result<()> {
        if self.predication.is_some() {
            ensure!(matches!(cmd, Cmd::SetPredication { .. } | Cmd::Barriers { .. }
                | Cmd::BufferBarriers { .. } | Cmd::ComputeUavSync { .. }
                | Cmd::RootSignature { .. } | Cmd::Pipeline { .. }
                | Cmd::Constants { .. } | Cmd::RootView { .. } | Cmd::Dispatch { .. }
                | Cmd::CopyTexture { dst: Loc::Sub { .. }, src: Loc::Placed { .. }, .. }),
                "unsupported command in a detile predicate scope");
        }
        match *cmd {
            Cmd::SetPredication { res: NONE, offset, op } => {
                let scope = self.predication.take().context("detile predicate reset without a latch")?;
                ensure!(offset == 0 && op == D3D12_PREDICATION_OP_EQUAL_ZERO.0
                    && scope.scratch.is_some() && scope.copied, "incomplete detile predicate scope");
            }
            Cmd::SetPredication { res, offset, op } => {
                ensure!(self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE && self.predication.is_none()
                    && op == D3D12_PREDICATION_OP_NOT_EQUAL_ZERO.0,
                    "unsupported detile predicate queue, nesting, or operation");
                let bytes = self.metadata.get(&res).context("missing per-Execute detile predicate snapshot")?;
                let buffer = self.buffers.get(&res).context("missing detile predicate resource")?;
                let skip = detile_predicate(bytes, buffer.len, offset)?;
                ensure!(self.used_metadata.insert(res), "detile metadata reused within one Execute");
                self.predication = Some(DetileScope { metadata: res, skip, scratch: None, copied: false });
            }
            Cmd::CopyBuffer { dst, dst_at, src, src_at, len } => {
                ensure!(!self.layout_scratch.contains_key(&src) && !self.layout_scratch.contains_key(&dst)
                    && !self.private_scratch.contains(&src) && !self.private_scratch.contains(&dst),
                    "private layout scratch cannot be copied as an ordinary buffer");
                let from = self.buffers.get(&src).ok_or(UnknownCopySource {
                    resource: src, offset: src_at, destination: dst, destination_offset: dst_at, len,
                })?;
                let to = self.buffers.get(&dst).context("missing copy destination")?;
                ensure!(len != 0 && src != dst && from.kind != D3D12_HEAP_TYPE_READBACK
                    && to.kind != D3D12_HEAP_TYPE_UPLOAD
                    && src_at.checked_add(len).is_some_and(|end| end <= from.len)
                    && dst_at.checked_add(len).is_some_and(|end| end <= to.len), "invalid buffer copy");
                if to.kind == D3D12_HEAP_TYPE_READBACK {
                    self.readback_writes.entry(dst).or_default().push((dst_at, dst_at + len));
                }
                self.access(src, D3D12_RESOURCE_STATE_COPY_SOURCE)?;
                self.access(dst, D3D12_RESOURCE_STATE_COPY_DEST)?;
                self.read.insert(src);
                self.written.insert(dst);
            }
            Cmd::CopyTexture { dst: Loc::Sub { res: dst, sub }, src: ref src @ Loc::Placed { res: src_id, .. },
                at: [0, 0, 0], part: None } =>
            {
                let texture = self.textures.get(&dst).context("copy destination is not a supported Texture2D")?;
                let buffer = self.buffers.get(&src_id).context("missing Texture2D copy source")?;
                let cached = self.private_scratch.contains(&src_id) && self.cached_view(2) == Some(src_id);
                ensure!(!texture.detile || cached || (self.predication.is_some()
                    && (self.private_scratch.contains(&src_id) || !buffer.contents.is_empty())),
                    "detile texture requires its captured predicated producer and observed scratch");
                ensure!(buffer.kind != D3D12_HEAP_TYPE_READBACK, "Texture2D copy requires a readable buffer");
                let row_bytes = texture.check_copy(sub, src, buffer.len)?;
                if cached || self.layout_scratch.contains_key(&src_id) {
                    ensure!(self.scratch_rows.contains(&(src_id, LinearRows::copy(src, row_bytes)?)),
                        "texture copy reads detile scratch rows before their dispatch");
                }
                let skip = if let Some(scope) = &mut self.predication {
                    ensure!(scope.scratch == Some(src_id), "detile copy does not read its Dispatch scratch");
                    scope.copied = true;
                    scope.skip
                } else {
                    false
                };
                self.access(src_id, D3D12_RESOURCE_STATE_COPY_SOURCE)?;
                if texture.per_subresource() {
                    self.subresource_access(dst, sub, D3D12_RESOURCE_STATE_COPY_DEST)?;
                } else {
                    self.access(dst, D3D12_RESOURCE_STATE_COPY_DEST)?;
                }
                if skip {
                    // The host cache reported a hit. Replay must prove an
                    // earlier producer of the preserved texture.
                    self.read.insert(dst);
                } else {
                    self.read.insert(src_id);
                    if !texture.per_subresource() { self.written.insert(dst); }
                    self.texture_buffer_access(src, row_bytes, tiles::TileAccess::Read);
                }
                self.texture_use.push((dst, sub, if skip { TextureUse::Read } else { TextureUse::FullWrite }));
            }
            Cmd::CopyTexture { dst: ref loc @ Loc::Placed { res: dst, offset, size, pitch, .. },
                src: Loc::Sub { res: src, sub }, at: [0, 0, 0], part: None } => {
                let texture = self.textures.get(&src).context("copy source is not a supported Texture2D")?;
                let buffer = self.buffers.get(&dst).context("missing Texture2D copy buffer")?;
                ensure!(buffer.kind != D3D12_HEAP_TYPE_UPLOAD, "Texture2D copy requires a writable buffer");
                let row_bytes = texture.check_copy(sub, loc, buffer.len)?;
                if texture.per_subresource() {
                    self.subresource_access(src, sub, D3D12_RESOURCE_STATE_COPY_SOURCE)?;
                } else {
                    self.access(src, D3D12_RESOURCE_STATE_COPY_SOURCE)?;
                    self.read.insert(src);
                }
                self.access(dst, D3D12_RESOURCE_STATE_COPY_DEST)?;
                if self.layout_scratch.contains_key(&dst) {
                    self.scratch_rows.insert((dst, LinearRows::copy(loc, row_bytes)?));
                }
                self.written.insert(dst);
                self.texture_use.push((src, sub, TextureUse::Read));
                if buffer.kind == D3D12_HEAP_TYPE_READBACK {
                    self.readback_writes.entry(dst).or_default().extend((0..u64::from(size[1])).map(|row| {
                        let at = offset + row * u64::from(pitch);
                        (at, at + row_bytes)
                    }));
                }
                self.texture_buffer_access(loc, row_bytes, tiles::TileAccess::Write);
            }
            Cmd::CopyTexture { dst: Loc::Sub { res: dst, sub: dst_sub }, src: Loc::Sub { res: src, sub: src_sub },
                at: [0, 0, 0], part: None } =>
            {
                let to = self.textures.get(&dst).context("missing depth copy destination")?;
                let from = self.textures.get(&src).context("missing depth copy source")?;
                ensure!(self.kind == D3D12_COMMAND_LIST_TYPE_DIRECT && (dst, dst_sub) != (src, src_sub),
                    "native depth copy between textures requires Direct and distinct subresources");
                to.check_depth_copy(dst_sub, from, src_sub)?;
                self.subresource_access(dst, dst_sub, D3D12_RESOURCE_STATE_COPY_DEST)?;
                self.subresource_access(src, src_sub, D3D12_RESOURCE_STATE_COPY_SOURCE)?;
                self.texture_use.push((src, src_sub, TextureUse::Read));
                self.texture_use.push((dst, dst_sub, TextureUse::FullWrite));
            }
            Cmd::ClearDepth { view, flags, depth, ref rects, .. } => {
                let flags = D3D12_CLEAR_FLAGS(flags);
                ensure!(self.kind == D3D12_COMMAND_LIST_TYPE_DIRECT
                    && flags.0 != 0 && (flags.0 & !(D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL).0) == 0
                    && (!flags.contains(D3D12_CLEAR_FLAG_DEPTH)
                        || (0.0..=1.0).contains(&depth) && (depth == 0.0 || depth.is_normal())),
                    "invalid native Direct depth/stencil clear");
                let texture = self.textures.get(&view.res).context("missing depth texture for DSV clear")?;
                let coverage = if rects.is_empty() { TextureUse::FullWrite } else { TextureUse::PartialWrite };
                for sub in texture.check_dsv(&view, flags)? {
                    texture.check_clear_rects(sub, rects)?;
                    self.subresource_access(view.res, sub, D3D12_RESOURCE_STATE_DEPTH_WRITE)?;
                    self.texture_use.push((view.res, sub, coverage));
                }
            }
            Cmd::Barriers { ref all } => {
                for barrier in all { self.barrier(barrier)?; }
            }
            Cmd::ComputeUavSync { count } => {
                ensure!(matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && (1..=gpu::MAX_COMPUTE_UAV_SYNCS).contains(&count), "invalid Compute UAV scope");
                self.pending_uavs.clear();
            }
            Cmd::BufferBarriers { ref groups } => {
                ensure!(!groups.is_empty(), "empty enhanced barrier call");
                let mut seen = BTreeSet::new();
                for group in groups {
                    for barrier in group {
                        ensure!(seen.insert(barrier.res), "repeated buffer in one enhanced barrier call");
                        self.buffer_barrier(barrier)?;
                    }
                }
            }
            Cmd::MappedPageOrder { res, offset, bytes } => {
                let buffer = self.buffers.get(&res).context("missing mapped page ordering reservation")?;
                ensure!(matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && buffer.reserved && bytes != 0 && offset.checked_add(bytes).is_some_and(|end| end <= buffer.len),
                    "invalid mapped page ordering range or queue");
            }
            Cmd::RootSignature { graphics: false, root } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                let signature = self.roots.get(&root).with_context(|| format!("missing compute root {root}"))?;
                self.root_heap = if signature.direct {
                    Some(self.heap.context("direct resource heap must be bound before the root signature")?)
                } else {
                    None
                };
                if self.root.replace(root) != Some(root) {
                    self.views.clear();
                    self.tables.clear();
                    self.constants.clear();
                }
            }
            Cmd::Constants { graphics: false, param, offset, ref values } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                let root = self.root.context("constants without a compute signature")?;
                let Some(&RootParameter::Constants { words, .. }) = self.roots[&root].parameters.get(param as usize) else {
                    bail!("compute parameter {param} does not describe root constants");
                };
                let first = offset as usize;
                let end = first.checked_add(values.len()).filter(|&end| end <= words && first < end)
                    .context("root constant update is out of bounds")?;
                for (slot, &value) in self.constants.entry(param).or_insert_with(|| vec![None; words])[first..end].iter_mut().zip(values) {
                    *slot = Some(value);
                }
            }
            Cmd::Pipeline { pso } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                ensure!(self.pipelines.contains_key(&pso), "missing compute pipeline {pso}");
                self.pipeline = Some(pso);
            }
            Cmd::RootView { graphics: false, kind, param, va: Va::At { res, offset } } => {
                let root = self.root.context("root view without a compute signature")?;
                let buffer = self.buffers.get(&res).with_context(||
                    format!("root view buffer is missing: resource {res}, parameter {param}, offset {offset:#x}, kind {kind}"))?;
                ensure!((!buffer.reserved || matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && matches!(kind, slot::SRV | slot::UAV))
                    && matches!(self.roots[&root].parameters.get(param as usize),
                    Some(RootParameter::View { kind: expected, .. }) if *expected == kind) && offset < buffer.len
                    && offset.is_multiple_of(u64::from(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT))
                    && buffer.kind != D3D12_HEAP_TYPE_READBACK
                    && (kind != slot::UAV || buffer.flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)),
                    "invalid compute root view {param}");
                if self.private_uploads.contains(&res) {
                    ensure!(kind == slot::SRV && param == 3 && offset == 0
                        && (self.predication.as_ref().is_some_and(|scope| scope.metadata == res) || self.is_cached_detile()),
                        "private detile metadata used outside its layout binding");
                }
                if self.immutable_layouts.contains_key(&res) {
                    ensure!(kind == slot::SRV && param == 3 && offset == 0,
                        "immutable detile layout bound outside its layout root SRV");
                }
                if let Some(&(_, retile)) = self.layout_scratch.get(&res) {
                    ensure!(offset == 0 && (kind, param) == if retile { (slot::SRV, 1) } else { (slot::UAV, 2) },
                        "private layout scratch bound outside its transfer root view");
                }
                if self.private_scratch.contains(&res) {
                    ensure!(kind == slot::UAV && param == 2 && offset == 0
                        && (self.predication.is_some() || self.is_cached_detile()),
                        "private detile scratch used outside its predicate scope");
                }
                if self.predication.is_some() && kind == slot::UAV {
                    ensure!(param == 2 && offset == 0, "invalid root scratch UAV for predicated detile");
                }
                self.views.insert(param, (kind, res, offset));
            }
            Cmd::Heaps { ref heaps } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                let (mut heap, mut samplers) = (None, None);
                for &id in heaps {
                    let kind = self.descriptors.record_heap(id, self.batch_descriptors)?;
                    let binding = if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER { &mut samplers } else { &mut heap };
                    ensure!(binding.replace(id).is_none(), "multiple shader-visible heaps of the same kind");
                }
                if self.heap != heap || self.sampler_heap != samplers {
                    self.tables.clear();
                    self.root_heap = None;
                    self.heap = heap;
                    self.sampler_heap = samplers;
                }
            }
            Cmd::Table { graphics: false, param, heap, slot } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                let root = self.root.context("table binding without a compute signature")?;
                let Some(RootParameter::Table(layout)) = self.roots[&root].parameters.get(param as usize) else {
                    bail!("compute parameter {param} does not describe a descriptor table");
                };
                ensure!(self.heap == Some(heap), "compute table refers to an unbound descriptor heap");
                let entries = self.descriptors.resolve(heap, slot, layout, self.buffers,
                    self.textures, self.batch_descriptors)?;
                self.tables.insert(param, entries);
            }
            Cmd::Dispatch { groups } if self.kind != D3D12_COMMAND_LIST_TYPE_COPY => {
                ensure!(groups.iter().all(|&count| count <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION),
                    "invalid dispatch group counts");
                if let Some(scope) = &mut self.predication {
                    ensure!(!scope.copied && self.tables.is_empty() && self.views.get(&3) == Some(&(slot::SRV, scope.metadata, 0)),
                        "predicated detile Dispatch requires its private layout data");
                    let Some(&(slot::UAV, scratch, 0)) = self.views.get(&2) else {
                        bail!("predicated detile Dispatch requires a root scratch UAV");
                    };
                    ensure!(!self.buffers[&scratch].reserved && self.buffers[&scratch].kind == D3D12_HEAP_TYPE_DEFAULT
                        && scope.scratch.is_none_or(|previous| previous == scratch)
                        && groups.iter().all(|&count| count != 0)
                        && self.views.values().filter(|(kind, ..)| *kind == slot::UAV).count() == 1,
                        "predicated detile Dispatch has invalid scratch or group count");
                    scope.scratch = Some(scratch);
                }
                if self.is_cached_detile() {
                    let Some(&(slot::SRV, metadata, 0)) = self.views.get(&3) else {
                        bail!("cached detile requires its Execute layout snapshot");
                    };
                    let Some(&(slot::UAV, scratch, 0)) = self.views.get(&2) else {
                        bail!("cached detile requires its private linear footprint");
                    };
                    let root = self.root.context("cached detile requires its recorded root signature")?;
                    ensure!(self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE && self.predication.is_none()
                        && self.private_uploads.contains(&metadata) && self.private_scratch.contains(&scratch)
                        && self.views.len() == 3 && self.tables.is_empty()
                        && matches!(self.roots[&root].parameters.as_slice(), [
                            RootParameter::Constants { words: crate::gpudetile::CONSTANTS, register: 0, space: 0 },
                            RootParameter::View { kind: slot::SRV, register: 0, space: 0 },
                            RootParameter::View { kind: slot::UAV, register: 0, space: 0 },
                            RootParameter::View { kind: slot::SRV, register: 1, space: 0 }]),
                        "invalid cached detile bindings");
                    let skip = self.cached_detile_value(metadata)?;
                    let constants = self.constants.get(&0).context("cached detile requires its job constants")?;
                    let rows = LinearRows::dispatch(constants, groups, self.buffers[&scratch].len, false)?;
                    let (owner, previous) = self.cached_rows.entry(scratch).or_insert_with(|| (metadata, BTreeSet::new()));
                    ensure!(*owner == metadata, "cached detile scratch changed its layout ownership");
                    if skip {
                        ensure!(previous.contains(&rows), "cached detile reads an uninitialized linear footprint");
                    } else {
                        previous.insert(rows);
                    }
                    self.used_metadata.insert(metadata);
                    self.scratch_rows.insert((scratch, rows));
                }
                self.dispatch_bindings(Some(groups), &[])?;
            }
            Cmd::Indirect { signature, most, args, at, count, count_at }
                if matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE) =>
            {
                ensure!(!self.is_cached_detile(), "cached detile requires an explicit dispatch");
                let signature = self.signatures.get(&signature).context("missing indirect dispatch signature")?;
                ensure!(signature.root == NONE || self.root == Some(signature.root), "indirect signature and bound root differ");
                self.indirect_read(args, at, u64::from(signature.stride) * u64::from(most))?;
                ensure!(count_at.is_multiple_of(4), "unaligned indirect count offset");
                if count != NONE {
                    self.indirect_read(count, count_at, 4)?;
                }
                self.dispatch_bindings(None, &signature.constants)?;
                // Windows resets exactly the words set by the command
                // signature, independently of the GPU-selected record count.
                if let Some(root) = self.root {
                    for &IndirectConstants { param, offset, words } in &signature.constants {
                        let RootParameter::Constants { words: width, .. } = self.roots[&root].parameters[param as usize]
                        else { unreachable!("indirect constants validated against their root") };
                        let values = self.constants.entry(param).or_insert_with(|| vec![None; width]);
                        values[offset as usize..(offset + words) as usize].fill(Some(0));
                    }
                }
            }
            Cmd::EndQuery { kind, .. }
                if matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && kind == D3D12_QUERY_TYPE_TIMESTAMP.0 => {}
            Cmd::ResolveQuery { kind, count, dst, at, .. }
                if matches!(self.kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
                    && kind == D3D12_QUERY_TYPE_TIMESTAMP.0 =>
            {
                let buffer = self.buffers.get(&dst).context("missing timestamp readback")?;
                ensure!(buffer.kind == D3D12_HEAP_TYPE_READBACK && !buffer.reserved
                    && at.is_multiple_of(8) && count != 0
                    && at.checked_add(8 * u64::from(count)).is_some_and(|end| end <= buffer.len),
                    "invalid terminal timestamp readback {dst}");
                self.access(dst, D3D12_RESOURCE_STATE_COPY_DEST)?;
                // A physical buffer has a single GPU writer at a time even
                // when each writer targets a separate timestamp byte range.
                self.written.insert(dst);
            }
            _ => bail!("native buffer replay does not implement command {cmd:?}"),
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum TextureUse {
    Read,
    FullWrite,
    PartialWrite,
    Transition,
}

struct TextureHazards<'a> {
    initial: BTreeSet<(u32, u32)>,
    batches: &'a [Vec<(u32, u32, TextureUse)>],
}

/// A vector clock established using only captured dependencies. No implicit
/// edge is introduced between different queues for a conflicting access.
fn check_dependencies(
    trace: &Trace,
    edges: &[Vec<usize>],
    accesses: &[(BTreeSet<u32>, BTreeSet<u32>)],
    batches: &[Vec<Vec<Cmd>>],
    tiles: &TilePlan<'_>,
    tile_accesses: &[tiles::CommandAccesses],
    textures: TextureHazards<'_>,
) -> Result<(BTreeMap<usize, Vec<tiles::Mapping>>, MappingCompletions)> {
    let TextureHazards { initial: mut initialized_textures, batches: texture_accesses } = textures;
    let mut ids = BTreeMap::new();
    let mut positions = Vec::new();
    let mut serials: Vec<usize> = Vec::new();
    for event in &trace.events {
        let next = ids.len();
        let q = *ids.entry(event.queue).or_insert(next);
        serials.resize(ids.len(), 0);
        serials[q] += 1;
        positions.push((q, serials[q]));
    }
    let mut clocks = vec![vec![0; ids.len()]; edges.len()];
    let mut last_uses: BTreeMap<Access, BTreeMap<usize, (usize, bool)>> = BTreeMap::new();
    let mut live_reservations = BTreeMap::<u32, BTreeMap<usize, usize>>::new();
    let mut mapped = tiles.initial_state();
    let mut tile_copy_updates = BTreeMap::new();
    let mut mapping_completions = MappingCompletions::new();
    // Consumer queue -> producer queue -> ordinal covered by a recorded wait.
    let mut waited = vec![BTreeMap::<usize, BTreeMap<usize, (u32, u64)>>::new(); ids.len()];
    let mut observed = vec![vec![0; ids.len()]; ids.len()];
    for i in super::queue_trace::topological_order(edges)? {
        let mut clock = vec![0usize; ids.len()];
        for &pred in &edges[i] {
            for (here, &before) in clock.iter_mut().zip(&clocks[pred]) {
                *here = (*here).max(before);
            }
        }
        let (q, ordinal) = positions[i];
        clock[q] = ordinal;
        if let Op::Wait { fence, value } | Op::ObservedCompletion { fence, value } = trace.events[i].op
            && let Some(producer) = edges[i].iter().copied().find(|&pred|
                trace.events[pred].queue != trace.events[i].queue
                    && matches!(trace.events[pred].op, Op::Signal { fence: id, value: signaled } if id == fence && signaled >= value))
        {
            for (source, &through) in clocks[producer].iter().enumerate() {
                if source == q || through == 0 { continue; }
                if matches!(trace.events[i].op, Op::ObservedCompletion { .. }) {
                    observed[q][source] = observed[q][source].max(through);
                } else {
                    waited[q].entry(source).or_default().entry(through).or_insert((fence, value));
                }
            }
        }
        let mut uses = Vec::new();
        if let Some(mapping) = tiles.mappings.get(&i) {
            if let Some(updates) = mapped.remap(mapping, &mut uses) {
                tile_copy_updates.insert(i, updates);
            }
            for &(access, write) in &uses {
                let (Access::Resource(destination), true) = (access, write) else { continue };
                let history = live_reservations.entry(destination).or_default();
                for (&source, &prior) in history.iter() {
                    if source == q || observed[q][source] >= prior { continue; }
                    // The Windows debug layer validates a tile mapping call at
                    // CPU issue even when its GPU Wait is queued correctly.
                    // Gate only on recorded fences covering native GPU uses
                    // of this destination reservation. Reading the logical
                    // source of CopyTiles adds no native GPU access.
                    let (_, &(fence, value)) = waited[q].get(&source).and_then(|points| points.range(prior..).next())
                        .with_context(|| format!("unordered access to reservation {destination} at queue event {i}"))?;
                    mapping_completions.entry(i).or_default().entry(fence)
                        .and_modify(|old| *old = (*old).max(value)).or_insert(value);
                }
                history.insert(q, ordinal);
            }
        } else if let Op::Execute { batch: Some(batch), .. } = trace.events[i].op {
            for &(res, sub, operation) in &texture_accesses[batch as usize] {
                let key = (res, sub);
                match operation {
                    TextureUse::FullWrite => { initialized_textures.insert(key); }
                    TextureUse::Read | TextureUse::PartialWrite => {
                        ensure!(initialized_textures.contains(&key), "reads uninitialized Texture2D {res} subresource {sub}");
                    }
                    TextureUse::Transition => {}
                }
                uses.push((Access::Subresource(res, sub), !matches!(operation, TextureUse::Read)));
            }
            let (read, written) = &accesses[batch as usize];
            for &resource in read.union(written).filter(|&&r| tiles.reservations.contains_key(&r)) {
                live_reservations.entry(resource).or_default().insert(q, ordinal);
            }
            uses.extend(read.iter().map(|&r| (Access::Resource(r), false)));
            uses.extend(written.iter().map(|&r| (Access::Resource(r), !tiles.reservations.contains_key(&r))));
            if !tiles.reservations.is_empty() {
                mapped.batch(tiles, &batches[batch as usize], &tile_accesses[batch as usize], &mut uses)
                    .with_context(|| format!("physical tile dependencies for native replay batch {batch}"))?;
            }
        }
        for (res, write) in uses {
            let history = last_uses.entry(res).or_default();
            // A later read does not subsume the dependency needed by a reader.
            for (&key, &(prior, prior_write)) in history.iter() {
                ensure!(!(write || prior_write) || clock[key / 2] >= prior,
                    "unordered access to {res:?} at queue event {i}");
            }
            history.insert(q * 2 + usize::from(write), (ordinal, write));
        }
        clocks[i] = clock;
    }
    Ok((tile_copy_updates, mapping_completions))
}

#[cfg(test)]
pub(super) fn validate_archive(frame: &Frame, trace: &Trace) -> Result<()> {
    Plan::new(frame, trace).map(|_| ())
}

pub(super) fn validate_archive_at(frame: &Frame, trace: &Trace, folder: &Path) -> Result<()> {
    Plan::at(frame, trace, Some(folder)).map(|_| ())
}

fn open_contents(folder: &Path, buffers: &BTreeMap<u32, Buffer<'_>>, textures: &BTreeMap<u32, Texture<'_>>) -> Result<File> {
    let file = File::open(folder.join("contents.bin")).context("open native replay contents.bin")?;
    let bytes = file.metadata()?.len();
    for content in buffers.values().flat_map(|buffer| &buffer.contents)
        .chain(textures.values().flat_map(|texture| &texture.snapshot))
    {
        ensure!(content.file == ZERO || content.file.checked_add(content.len).is_some_and(|end| end <= bytes),
            "captured content for resource {} exceeds contents.bin", content.res);
    }
    Ok(file)
}

fn load_contents(saved: &mut File, file: u64, out: &mut [u8]) -> Result<()> {
    if file == ZERO {
        out.fill(0);
    } else {
        saved.seek(SeekFrom::Start(file))?;
        saved.read_exact(out)?;
    }
    Ok(())
}

fn load_shaders(
    folder: &Path, codes: &[Code], pipelines: &BTreeMap<u32, ComputePipeline<'_>>,
) -> Result<BTreeMap<u32, Vec<u8>>> {
    let mut cached = BTreeMap::new();
    if pipelines.is_empty() {
        return Ok(cached);
    }
    let mut shaders = File::open(folder.join("shaders.bin")).context("open native replay shaders.bin")?;
    let shader_bytes = shaders.metadata()?.len();
    for pipeline in pipelines.values() {
        if let std::collections::btree_map::Entry::Vacant(slot) = cached.entry(pipeline.code) {
            let info = &codes[pipeline.code as usize];
            ensure!(info.len > 0 && info.at.checked_add(info.len).is_some_and(|end| end <= shader_bytes),
                "invalid captured shader byte range");
            let mut code = vec![0; usize::try_from(info.len)?];
            shaders.seek(SeekFrom::Start(info.at))?;
            shaders.read_exact(&mut code)?;
            ensure!(blake3::hash(&code).as_bytes() == &info.hash, "captured shader digest mismatch");
            slot.insert(code);
        }
    }
    Ok(cached)
}

fn emit_buffer_scopes(
    list: &ID3D12GraphicsCommandList,
    groups: &[Vec<BufferBarrier>],
    buffers: &BTreeMap<u32, ID3D12Resource>,
) -> Result<()> {
    let list: ID3D12GraphicsCommandList7 = list.cast()?;
    let groups: Vec<Vec<_>> = groups.iter().map(|group| group.iter().map(|barrier| D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(barrier.sync_before), SyncAfter: D3D12_BARRIER_SYNC(barrier.sync_after),
        AccessBefore: D3D12_BARRIER_ACCESS(barrier.access_before), AccessAfter: D3D12_BARRIER_ACCESS(barrier.access_after),
        // SAFETY: this borrows the existing COM reference held by buffers.
        pResource: unsafe { std::mem::transmute_copy(&buffers[&barrier.res]) },
        Offset: barrier.offset, Size: barrier.size,
    }).collect()).collect();
    let native: Vec<_> = groups.iter().map(|group| D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: group.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: group.as_ptr() },
    }).collect();
    // SAFETY: preflight validated all fields; groups and referenced buffers are live.
    unsafe { list.Barrier(&native) };
    Ok(())
}

pub fn replay(folder: &Path, debug: bool) -> Result<Report> {
    let began = Instant::now();
    let folder = super::play::find(folder)?;
    let (frame, hash) = Frame::read_hashed(&folder.join("frame.bin"))?;
    let trace = Trace::read(&folder)?;
    trace.bind_frame(hash)?;
    let plan = Plan::at(&frame, &trace, Some(&folder))?;
    let mut saved = open_contents(&folder, &plan.buffers, &plan.textures)?;
    let (device, info) = super::play::make_device(&frame, debug, false)?;
    ensure!(
        !debug || info.is_some(),
        "requested D3D12 debug layer is unavailable"
    );
    if plan.batches.iter().flatten().flatten().any(|cmd|
        matches!(cmd, Cmd::BufferBarriers { .. } | Cmd::ComputeUavSync { .. }))
    {
        ensure!(gpu::supports_enhanced_barriers(&device)?, "native replay requires enhanced barriers for this archive");
    }
    if plan.roots.values().any(|root| root.direct) {
        let mut caps = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        // SAFETY: the feature selector matches this writable SDK structure.
        unsafe { device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut caps).cast(), size_of_val(&caps) as u32)? };
        ensure!(caps.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0,
            "native replay requires shader model 6.6 for direct heap access");
    }
    let mut buffers = BTreeMap::new();
    let mut uploads = Vec::new();
    let mut readbacks = Vec::new();
    for (&id, buffer) in &plan.buffers {
        if plan.private_uploads.contains(&id) { continue; }
        let len = usize::try_from(buffer.len)?;
        if buffer.reserved {
            buffers.insert(id, tiles::reserve(&device, buffer.len, buffer.flags)?);
            continue;
        }
        let (native, mapped) = gpu::buffer(&device, buffer.kind, buffer.len, buffer.flags)?;
        if !buffer.contents.is_empty() {
            let (staging, to) = if buffer.kind == D3D12_HEAP_TYPE_DEFAULT {
                let (staging, mapped) = gpu::buffer(
                    &device,
                    D3D12_HEAP_TYPE_UPLOAD,
                    buffer.len,
                    D3D12_RESOURCE_FLAG_NONE,
                )?;
                (Some(staging), mapped)
            } else {
                (None, mapped)
            };
            // SAFETY: this is our upload allocation, mapped for all `len` bytes.
            let out = unsafe { std::slice::from_raw_parts_mut(to, len) };
            for content in &buffer.contents {
                let start = usize::try_from(content.first)?;
                let end = start + usize::try_from(content.len)?;
                load_contents(&mut saved, content.file, &mut out[start..end])?;
            }
            if let Some(staging) = staging {
                uploads.push((native.clone(), staging, 0, 0, buffer.len));
            }
        } else if plan.readback_outputs.contains(&id) || plan.timestamps.sinks.contains_key(&id) {
            readbacks.push((id, mapped, len));
        }
        buffers.insert(id, native);
    }
    let mut texture_seeds = Vec::new();
    for (&id, texture) in &plan.textures {
        buffers.insert(id, texture.create(&device)?);
        if texture.snapshot.is_empty() { continue; }
        let mut pieces = Vec::new();
        for content in &texture.snapshot {
            let footprints = texture.snapshot_footprints(&device, content)?;
            let (upload, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD,
                content.len, D3D12_RESOURCE_FLAG_NONE)?;
            // SAFETY: this is our upload allocation, mapped for all captured bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(mapped, usize::try_from(content.len)?) };
            load_contents(&mut saved, content.file, bytes)?;
            pieces.push((upload, content.first as u32, footprints));
        }
        texture_seeds.push((id, pieces));
    }
    if debug {
        for (&id, resource) in &buffers {
            // SAFETY: this live replay resource owns a copy of the label.
            unsafe { resource.SetName(&windows::core::HSTRING::from(format!("replay resource {id}")))? };
        }
    }
    let depth_views = textures::DepthViews::create(&device, &plan.batches, &buffers)?;
    let mut roots = BTreeMap::<u32, ID3D12RootSignature>::new();
    for (&id, root) in &plan.roots {
        // SAFETY: this is the serialized root layout checked by preflight.
        roots.insert(id, unsafe { device.CreateRootSignature(0, root.bytes)? });
    }
    let mut pipelines = BTreeMap::new();
    if !plan.pipelines.is_empty() {
        let native: ID3D12Device2 = device.cast()?;
        for (&id, pipeline) in &plan.pipelines {
            let pso = super::pso::make(&native, pipeline.parts,
                |root| roots.get(&root).cloned(), |code| plan.shaders.get(&code).cloned())
                .map_err(|why| anyhow::anyhow!("could not reconstruct compute pipeline {id}: {why}"))?;
            pipelines.insert(id, pso);
        }
    }
    let signatures = plan.signatures.iter().map(|(&id, signature)| Ok((id, signature.create(&device, &roots)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let queries = plan.timestamps.materialize(&device)?;
    let mut batches = Vec::new();
    let mut allocators = Vec::new();
    let view_limit = crate::descriptor::host::max_shader_visible_views(&device);
    let descriptor_heaps = plan.descriptors.iter().map(|batch| batch.materialize(&device, &buffers, view_limit))
        .collect::<Result<Vec<_>>>()?;
    // SAFETY: this is a live D3D12 device and the heap kind is valid.
    let descriptor_stride = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let mut native_metadata = Vec::new();
    for (batch, ((lists, &kind), heaps)) in plan.batches.iter().zip(&plan.schedule.kinds).zip(&descriptor_heaps).enumerate() {
        let mut metadata = BTreeMap::new();
        for (&res, &bytes) in &plan.detile_metadata[batch] {
            let (upload, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD,
                bytes.len() as u64, D3D12_RESOURCE_FLAG_NONE)?;
            // SAFETY: this flight's private upload has exactly this mapped length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len()) };
            metadata.insert(res, upload);
        }
        let mut native = Vec::new();
        for commands in lists {
            // SAFETY: preflight checked queue type, roles, references and bounds.
            unsafe {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, kind, &allocator, None)?;
                for cmd in commands {
                    match *cmd {
                        Cmd::CopyBuffer { dst, dst_at, src, src_at, len } =>
                            list.CopyBufferRegion(&buffers[&dst], dst_at, &buffers[&src], src_at, len),
                        Cmd::CopyTexture { dst: Loc::Sub { res: dst, sub }, src: ref loc @ Loc::Placed { res: src, .. }, .. } =>
                            list.CopyTextureRegion(&gpu::sub_location(&buffers[&dst], sub), 0, 0, 0,
                                &textures::copy_location(&buffers[&src], loc), None),
                        Cmd::CopyTexture { dst: ref loc @ Loc::Placed { res: dst, .. }, src: Loc::Sub { res: src, sub }, .. } =>
                            list.CopyTextureRegion(&textures::copy_location(&buffers[&dst], loc), 0, 0, 0,
                                &gpu::sub_location(&buffers[&src], sub), None),
                        Cmd::CopyTexture { dst: Loc::Sub { res: dst, sub: dst_sub }, src: Loc::Sub { res: src, sub: src_sub }, .. } =>
                            list.CopyTextureRegion(&gpu::sub_location(&buffers[&dst], dst_sub), 0, 0, 0,
                                &gpu::sub_location(&buffers[&src], src_sub), None),
                        Cmd::ClearDepth { view, flags, depth, stencil, ref rects } => {
                            let rects: Vec<_> = rects.iter().map(|&[left, top, right, bottom]| {
                                windows::Win32::Foundation::RECT { left, top, right, bottom }
                            }).collect();
                            list.ClearDepthStencilView(depth_views.as_ref().expect("validated depth views").handle(view),
                                D3D12_CLEAR_FLAGS(flags), depth, stencil, (!rects.is_empty()).then_some(rects.as_slice()));
                        }
                        Cmd::Barriers { ref all } => {
                            let barriers = all.iter().map(|barrier| match *barrier {
                                Barrier::Transition { res, sub, before, after, .. } =>
                                    gpu::transition(&buffers[&res], sub, before as u32, after as u32),
                                Barrier::Uav { res: NONE, .. } => super::play::uav_barrier(None),
                                Barrier::Uav { res, .. } => super::play::uav_barrier(Some(&buffers[&res])),
                                Barrier::Alias { after, .. } => crate::alias_rt::aliasing_barrier(&buffers[&after]),
                            }).collect::<Vec<_>>();
                            if !barriers.is_empty() { list.ResourceBarrier(&barriers); }
                        }
                        Cmd::BufferBarriers { ref groups } => emit_buffer_scopes(&list, groups, &buffers)?,
                        Cmd::ComputeUavSync { count } => gpu::compute_uav_sync(&list, count)?,
                        // Preflight proved the edge. The captured queue events
                        // issue the waits, including elided live waits.
                        Cmd::MappedPageOrder { .. } => {},
                        Cmd::SetPredication { res, offset, op } =>
                            list.SetPredication((res != NONE).then(|| &metadata[&res]),
                                offset, D3D12_PREDICATION_OP(op)),
                        Cmd::RootSignature { root, .. } => list.SetComputeRootSignature(&roots[&root]),
                        Cmd::Constants { param, offset, ref values, .. } =>
                            list.SetComputeRoot32BitConstants(param, values.len() as u32, values.as_ptr().cast(), offset),
                        Cmd::Pipeline { pso } => list.SetPipelineState(&pipelines[&pso]),
                        Cmd::Heaps { heaps: ref ids } => {
                            let bound = ids.iter().map(|id| Some(heaps[id].clone())).collect::<Vec<_>>();
                            list.SetDescriptorHeaps(&bound);
                        }
                        Cmd::Table { param, heap, slot, .. } => {
                            let mut handle = heaps[&heap].GetGPUDescriptorHandleForHeapStart();
                            handle.ptr += u64::from(slot) * u64::from(descriptor_stride);
                            list.SetComputeRootDescriptorTable(param, handle);
                        }
                        Cmd::RootView { kind, param, va: Va::At { res, offset }, .. } => {
                            let address = metadata.get(&res).unwrap_or_else(|| &buffers[&res]).GetGPUVirtualAddress() + offset;
                            if kind == slot::SRV { list.SetComputeRootShaderResourceView(param, address); }
                            else { list.SetComputeRootUnorderedAccessView(param, address); }
                        }
                        Cmd::Dispatch { groups: [x, y, z] } => list.Dispatch(x, y, z),
                        Cmd::EndQuery { heap, index, .. } =>
                            list.EndQuery(&queries[&heap], D3D12_QUERY_TYPE_TIMESTAMP, index),
                        Cmd::ResolveQuery { heap, first, count, dst, at, .. } =>
                            list.ResolveQueryData(&queries[&heap], D3D12_QUERY_TYPE_TIMESTAMP,
                                first, count, &buffers[&dst], at),
                        Cmd::Indirect { signature, most, args, at, count, count_at } =>
                            list.ExecuteIndirect(&signatures[&signature], most, &buffers[&args], at,
                                (count != NONE).then(|| &buffers[&count]), count_at),
                        _ => unreachable!("command rejected during preflight"),
                    }
                }
                list.Close()?;
                native.push(Some(list.cast()?));
                allocators.push(allocator);
            }
        }
        native_metadata.push(metadata);
        batches.push(native);
    }
    plan.tiles.stage_initial_bytes(&device, &buffers, &mut saved, &mut uploads)?;
    let tile_heaps = plan.tiles.create_heaps(&device)?;
    if !uploads.is_empty() || !texture_seeds.is_empty() || !plan.tiles.initial.is_empty() {
        // SAFETY: queue and staging resources are owned locally. All
        // captured pipelines and command lists were compiled successfully.
        let queue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())? };
        for mapping in &plan.tiles.initial {
            mapping.issue(&queue, &buffers, &tile_heaps);
        }
        Worker::new(&device, &queue)?.run(|list| {
            // SAFETY: open list and live default/UPLOAD allocations.
            unsafe {
                for (to, from, dst_at, src_at, len) in &uploads {
                    list.CopyBufferRegion(to, *dst_at, from, *src_at, *len);
                }
                for &(id, ref pieces) in &texture_seeds {
                    let texture = &buffers[&id];
                    let (common, target) = (D3D12_RESOURCE_STATE_COMMON.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
                    list.ResourceBarrier(&[gpu::transition(texture, ALL, common, target)]);
                    for (upload, first, footprints) in pieces {
                        for (index, &footprint) in footprints.iter().enumerate() {
                            list.CopyTextureRegion(&gpu::sub_location(texture, first + index as u32), 0, 0, 0,
                                &gpu::placed_location(upload, footprint), None);
                        }
                    }
                    list.ResourceBarrier(&[gpu::transition(texture, ALL, target, common)]);
                }
            }
        })?;
    }
    let preparation = began.elapsed();
    let time = plan.schedule.run(&device, &batches, &plan.timestamps.queues(), debug, &plan.mapping_completions, |index, queue| {
        let mappings = plan.tile_copy_updates.get(&index).map_or_else(
            || std::slice::from_ref(&plan.tiles.mappings[&index]), Vec::as_slice,
        );
        for mapping in mappings {
            mapping.issue(queue, &buffers, &tile_heaps);
        }
    })?;
    let mut hashes = Vec::new();
    let mut timestamps = Vec::new();
    for (id, data, len) in readbacks {
        if let Some(spans) = plan.timestamps.sinks.get(&id) {
            for span in spans {
                let start = usize::try_from(span.bytes.start)?;
                let size = usize::try_from(span.bytes.end - span.bytes.start)?;
                // SAFETY: this exact readback range was written by ResolveQueryData and its queue finished.
                let bytes = unsafe { std::slice::from_raw_parts(data.add(start), size) };
                let ticks = bytes.chunks_exact(8)
                    .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8-byte timestamp")))
                    .collect();
                timestamps.push(TimestampReadback { resource: id, offset: span.bytes.start,
                    queue: span.queue, frequency_hz: time.timestamp_frequencies[&span.queue], ticks });
            }
        } else {
            // SAFETY: the live readback is fully written and all producers finished.
            let bytes = unsafe { std::slice::from_raw_parts(data, len) };
            hashes.push((id, blake3::hash(bytes).to_hex().to_string()));
        }
    }
    for &(id, digest) in &trace.mirror_hashes {
        let expected = blake3::Hash::from_bytes(digest).to_hex();
        ensure!(hashes.iter().any(|(res, actual)| *res == id && actual.as_str() == expected.as_str()),
            "XMem mirror {id} differs from captured GPU bytes");
    }
    if let Some(info) = info {
        let failures = super::play::debug_messages(&info);
        ensure!(failures.is_empty(), "{}", failures.join("\n"));
    }
    Ok(Report {
        queues: time.queues,
        batches: batches.len(),
        preparation,
        issue: time.issued,
        completion: time.completed,
        readbacks: hashes,
        timestamps,
    })
}

#[cfg(test)]
pub(crate) fn detile_predicates(folder: &Path) -> Result<Vec<bool>> {
    let folder = super::play::find(folder)?;
    let (frame, hash) = Frame::read_hashed(&folder.join("frame.bin"))?;
    let trace = Trace::read(&folder)?;
    trace.bind_frame(hash)?;
    validate_archive_at(&frame, &trace, &folder)?;
    Ok(trace.detile_metadata.iter().map(|(_, _, bytes)| bytes[bytes.len() - 8] == 1).collect())
}

#[cfg(test)]
pub(crate) fn verify_mapping_completion(folder: &Path) -> Result<()> {
    let trace = Trace::read(&super::play::find(folder)?)?;
    ensure!(trace.events.iter().any(|event| matches!(event.op, Op::ObservedCompletion { .. })),
        "no CPU-observed mapping fence was captured");
    Ok(())
}

#[cfg(test)]
pub(crate) fn verify_indirect_producer_wait(folder: &Path) -> Result<()> {
    let folder = super::play::find(folder)?;
    let (frame, hash) = Frame::read_hashed(&folder.join("frame.bin"))?;
    let mut trace = Trace::read(&folder)?;
    trace.bind_frame(hash)?;
    validate_archive_at(&frame, &trace, &folder)?;
    let mut indirect = None;
    let mut executions = 0;
    for event in &trace.events {
        let Op::Execute { batch: Some(batch), .. } = event.op else { continue };
        for &list in &frame.submits[batch as usize].lists {
            for command in Cmd::all(&frame.lists[list as usize].commands.0)? {
                if let Cmd::Indirect { signature, args, count, most, at, .. } = command {
                    ensure!(args == count && most == 2, "mixed capture lost its GPU argument/count buffer");
                    ensure!(event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0, "indirect dispatch lost its Compute queue");
                    let signature = frame.signatures.iter().find(|saved| saved.id == signature)
                        .context("missing mixed dispatch command signature")?;
                    let range = at..at + u64::from(signature.stride) * u64::from(most);
                    let flight = (event.queue, args, range);
                    ensure!(indirect.as_ref().is_none_or(|first| first == &flight),
                        "mixed capture changed its independent indirect queue or argument range");
                    indirect = Some(flight);
                    executions += 1;
                }
            }
        }
    }
    ensure!(executions == 2, "expected two independent indirect flights");
    let (consumer, args, range) = indirect.context("missing indirect consumer")?;
    let writes: BTreeSet<_> = trace.events.iter().filter_map(|event| match event.op {
        Op::Signal { fence, value } if event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0
            && event.queue != consumer => Some((fence, value)),
        _ => None,
    }).collect();
    let before = trace.events.len();
    trace.events.retain(|event| event.queue != consumer || match event.op {
        Op::Wait { fence, value } | Op::ObservedCompletion { fence, value } => !writes.contains(&(fence, value)),
        _ => true,
    });
    ensure!(trace.events.len() < before, "no captured sampler-to-indirect wait");
    let error = validate_archive_at(&frame, &trace, &folder).expect_err("unordered indirect capture must fail preflight");
    let detail = format!("{error:#}");
    let tile = range.start / crate::pagebuf::TILE;
    let within_tile = range.start % crate::pagebuf::TILE..range.end - tile * crate::pagebuf::TILE;
    ensure!(detail.contains(&format!("reserved resource {args}, bytes {range:?}"))
        && detail.contains(&format!("reads uninitialized physical tile bytes {within_tile:?}")),
        "removing the sampler dependency failed for an unrelated reason: {error:#}");
    eprintln!("Removing the sampler-to-indirect wait rejected reserved argument buffer {args}, bytes {range:?}");
    Ok(())
}

#[cfg(test)]
pub(super) fn debug_fixture_path() -> Option<std::path::PathBuf> {
    std::env::var_os("XORCIST_TEST_REPLAY_DEBUG_ARCHIVE").map(Into::into)
}

#[cfg(test)]
pub(super) fn verify_fixture_debug(folder: &Path, test: &str) -> Result<()> {
    if std::env::var_os("XORCIST_TEST_REPLAY_DEBUG").is_none() {
        return Ok(());
    }
    // Enable the debug layer before creating the first device in the child.
    let output = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", test, "--nocapture"])
        .env("XORCIST_TEST_REPLAY_DEBUG_ARCHIVE", folder)
        .output()?;
    ensure!(output.status.success(), "debug-layer replay failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    eprintln!("native archive replayed without D3D12 debug-layer errors");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::queue_trace::Event;
    use crate::replay::wire::{Blob, Heap, List, Resource, Slot, Submit, Wire};

    #[test]
    fn indirect_signature_preserves_full_address_free_constant_records() {
        let dispatch = [D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32, 0, 0, 0];
        let address = [D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW.0 as u32, 0, 0, 0];
        let constant = [D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT.0 as u32, 2, 0, 1];
        let mut signature = crate::replay::wire::Signature {
            id: 21, stride: 16, args: vec![dispatch], root: NONE,
        };
        assert_eq!(DispatchSignature::from_wire(&signature).unwrap().stride, 16);
        signature.stride = 13;
        assert!(DispatchSignature::from_wire(&signature).is_err());
        signature.stride = 16;
        signature.args.insert(0, address);
        assert!(DispatchSignature::from_wire(&signature).is_err());
        signature.args.remove(0);
        signature.root = 12;
        assert!(DispatchSignature::from_wire(&signature).is_err());
        signature.args.insert(0, constant);
        let parsed = DispatchSignature::from_wire(&signature).unwrap();
        assert_eq!((parsed.root, parsed.stride, parsed.constants.as_slice()), (12, 16, &[IndirectConstants { param: 2, offset: 0, words: 1 }][..]));
        signature.args[0][2] = 64;
        assert!(DispatchSignature::from_wire(&signature).is_err());
        signature.args.insert(0, address);
        signature.args[1] = constant;
        signature.stride = 24;
        assert!(DispatchSignature::from_wire(&signature).is_err());
    }

    #[test]
    fn initial_buffer_snapshot_requires_exact_coverage() {
        let (mut frame, trace, _) = workload();
        frame.contents[0].len = 128;
        frame.contents.push(Content { res: 0, first: 128, count: 0, len: 128, file: 128 });
        frame.contents.reverse();
        validate_archive(&frame, &trace).unwrap();
        for first in [127, 129] {
            frame.contents[0].first = first;
            let error = validate_archive(&frame, &trace).unwrap_err();
            assert!(error.to_string().contains("gap or overlap"));
        }
    }

    #[test]
    fn preflight_recreates_host_nonresident_default_buffers_as_resident() -> Result<()> {
        let (mut frame, trace, _) = workload();
        let set_flags = |resource: &mut Resource, new_flags| {
            let Place::Committed { flags, .. } = &mut resource.place else { unreachable!("committed fixture buffer") };
            *flags = new_flags;
        };
        let nonresident = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0;
        set_flags(&mut frame.resources[1], nonresident);
        assert_eq!(Plan::new(&frame, &trace)?.buffers[&1].kind, D3D12_HEAP_TYPE_DEFAULT);
        set_flags(&mut frame.resources[1], nonresident | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0);
        assert!(validate_archive(&frame, &trace).unwrap_err().to_string().contains("unsupported placement"));
        set_flags(&mut frame.resources[1], 0);
        set_flags(&mut frame.resources[0], nonresident);
        assert!(validate_archive(&frame, &trace).unwrap_err().to_string().contains("unsupported placement"));
        Ok(())
    }

    #[test]
    fn preflight_checks_content_file_before_replay() -> Result<()> {
        let (mut frame, trace, data) = workload();
        let directory = tempfile::tempdir()?;
        let folder = directory.path();
        let plan = Plan::new(&frame, &trace)?;
        let error = open_contents(folder, &plan.buffers, &plan.textures).unwrap_err();
        assert!(error.to_string().contains("open native replay contents.bin"));

        let path = folder.join("contents.bin");
        std::fs::write(&path, &data[..data.len() - 1])?;
        let error = open_contents(folder, &plan.buffers, &plan.textures).unwrap_err();
        assert!(error.to_string().contains("resource 0 exceeds contents.bin"));
        std::fs::write(&path, &data)?;
        // The populated chunk ends exactly at EOF. The other resources use the ZERO sentinel.
        assert!(open_contents(folder, &plan.buffers, &plan.textures).is_ok());

        frame.contents[0].file = u64::MAX - 1;
        let plan = Plan::new(&frame, &trace)?;
        let error = open_contents(folder, &plan.buffers, &plan.textures).unwrap_err();
        assert!(error.to_string().contains("resource 0 exceeds contents.bin"));
        Ok(())
    }

    #[test]
    fn preflight_checks_shader_file_and_digest_before_replay() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let folder = directory.path();
        let code = [1u8, 2, 3];
        let codes = [Code { at: 1, len: 3, hash: *blake3::hash(&code).as_bytes() }];
        let pipelines = BTreeMap::from([(0, ComputePipeline { root: 0, code: 0, parts: &[] })]);
        assert!(load_shaders(folder, &codes, &BTreeMap::new())?.is_empty());
        let error = load_shaders(folder, &codes, &pipelines).unwrap_err();
        assert!(error.to_string().contains("open native replay shaders.bin"));

        let path = folder.join("shaders.bin");
        std::fs::write(&path, [0, 1, 2])?;
        let error = load_shaders(folder, &codes, &pipelines).unwrap_err();
        assert!(error.to_string().contains("invalid captured shader byte range"));
        std::fs::write(&path, [0, 1, 2, 4])?;
        let error = load_shaders(folder, &codes, &pipelines).unwrap_err();
        assert!(error.to_string().contains("captured shader digest mismatch"));
        std::fs::write(&path, [0, 1, 2, 3])?;
        assert_eq!(load_shaders(folder, &codes, &pipelines)?[&0], code);
        Ok(())
    }

    #[test]
    fn projected_resources_cannot_leave_live_references() -> Result<()> {
        use super::super::snap::check_resource_projection;
        let (mut frame, mut trace, _) = workload();
        let (id, heap) = (53, 49);
        let omitted = std::collections::HashMap::from([(id, heap)]);
        let internal = std::collections::HashSet::from([7]);
        let check = |frame: &Frame, trace: &Trace| check_resource_projection(frame, trace, &omitted, &internal);
        check(&frame, &trace)?;
        Plan::new(&frame, &trace)?;

        let view = Slot { kind: slot::SRV, res: id, ..Slot::EMPTY };
        frame.descriptor_heaps.push(super::super::wire::DescriptorHeap { id: 8, kind: 0, count: 1, flags: 1, runs: vec![(0, 1, view)] });
        assert!(check(&frame, &trace).unwrap_err().to_string().contains("import 53"));
        frame.descriptor_heaps.clear();
        frame.submits[0].views.push((8, 0, Slot { res: 1, counter: id, ..view }));
        assert!(check(&frame, &trace).unwrap_err().to_string().contains("import 53"));
        frame.submits[0].views[0].2.counter = 7;
        assert!(check(&frame, &trace).unwrap_err().to_string().contains("native command-list allocation 7"));
        frame.submits[0].views.clear();
        trace.initial_tiles.push([1, 0, heap, 0]);
        assert!(check(&frame, &trace).unwrap_err().to_string().contains("heap 49"));
        trace.initial_tiles.clear();
        trace.events.push(Event { queue: 4, kind: 3, op: Op::CopyTiles {
            dst: 1, dst_start: [0; 4], src: id, src_start: [0; 4], size: [1, 0, 0, 0, 0], flags: 0,
        } });
        assert!(check(&frame, &trace).unwrap_err().to_string().contains("import 53"));
        trace.events.pop();

        for src in [id, 7] {
            let mut bytes = Vec::new();
            Cmd::CopyBuffer { dst: 3, dst_at: 0, src, src_at: 0, len: 256 }.put(&mut bytes);
            frame.lists[0].commands = Blob(bytes);
            check(&frame, &trace)?;
            let failure = Plan::new(&frame, &trace).err().context("native command lookup accepted an omitted allocation")?;
            assert_eq!(failure.downcast_ref::<UnknownCopySource>().map(|error| error.resource), Some(src));
        }
        Ok(())
    }

    fn workload() -> (Frame, Trace, Vec<u8>) {
        const LEN: u64 = 256;
        let data: Vec<_> = (0..LEN).map(|i| (i * 13 + 19) as u8).collect();
        let buffer = |id, kind, state: D3D12_RESOURCE_STATES| Resource {
            id,
            place: Place::Committed {
                props: gpu::from_props(&D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                }),
                flags: 0,
            },
            desc: gpu::from_desc(&gpu::buffer_desc(LEN, D3D12_RESOURCE_FLAG_NONE)),
            made_in: state.0,
            clear: None,
            state: vec![state.0 as u32],
            idle: false,
            late: false,
            name: format!("test buffer {id}"),
        };
        let list = |kind: D3D12_COMMAND_LIST_TYPE, src, dst| {
            let mut out = Vec::new();
            Cmd::CopyBuffer {
                dst,
                dst_at: 0,
                src,
                src_at: 0,
                len: LEN,
            }
            .put(&mut out);
            List {
                kind: kind.0,
                commands: Blob(out),
            }
        };
        let frame = Frame {
            adapter: "native-queue fixture".into(),
            vendor: 0,
            device: 0,
            notes: vec![],
            heaps: vec![],
            resources: vec![
                buffer(0, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ),
                buffer(1, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON),
                buffer(2, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON),
                buffer(3, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST),
            ],
            roots: vec![],
            codes: vec![],
            pipelines: vec![],
            signatures: vec![],
            descriptor_heaps: vec![],
            query_heaps: vec![],
            lists: vec![
                list(D3D12_COMMAND_LIST_TYPE_DIRECT, 2, 3),
                list(D3D12_COMMAND_LIST_TYPE_COMPUTE, 1, 2),
                list(D3D12_COMMAND_LIST_TYPE_COPY, 0, 1),
            ],
            submits: (0..3)
                .map(|i| Submit {
                    frame: 0,
                    lists: vec![i],
                    deltas: vec![],
                    views: vec![],
                })
                .collect(),
            contents: (0..3)
                .map(|id| Content {
                    res: id,
                    first: 0,
                    count: 0,
                    len: LEN,
                    file: if id == 0 { 0 } else { ZERO },
                })
                .collect(),
            presents: vec![],
        };
        let direct = |op| Event {
            queue: 4,
            kind: D3D12_COMMAND_LIST_TYPE_DIRECT.0,
            op,
        };
        let compute = |op| Event {
            queue: 7,
            kind: D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            op,
        };
        let copy = |op| Event {
            queue: 5,
            kind: D3D12_COMMAND_LIST_TYPE_COPY.0,
            op,
        };
        let submit = |batch| Op::Execute {
            batch: Some(batch),
            lists: 1,
        };
        let trace = Trace {
            initial_fences: vec![(3, 0), (8, 0), (11, 4)],
            events: vec![
                direct(Op::Wait { fence: 8, value: 1 }),
                direct(submit(0)),
                compute(Op::Wait { fence: 3, value: 1 }),
                compute(submit(1)),
                compute(Op::Signal { fence: 8, value: 1 }),
                copy(Op::Wait { fence: 11, value: 5 }),
                copy(submit(2)),
                copy(Op::Signal { fence: 3, value: 1 }),
                Event::host_signal(11, 5),
            ],
            ..Trace::default()
        };
        (frame, trace, data)
    }

    #[test]
    fn preflight_distinguishes_unused_readbacks_from_incomplete_outputs() -> Result<()> {
        let (mut frame, mut trace, _) = workload();
        let mut unused = frame.resources[3].clone();
        unused.id = 42;
        frame.resources.push(unused);
        assert_eq!(Plan::new(&frame, &trace)?.readback_outputs, BTreeSet::from([3]));

        trace.mirror_hashes.push((42, [0; 32]));
        assert!(validate_archive(&frame, &trace).unwrap_err().to_string().contains("invalid or duplicate mirror readback 42"));
        trace.mirror_hashes.clear();
        frame.resources[3].desc.width += 8;
        assert!(validate_archive(&frame, &trace).unwrap_err().to_string().contains("readback 3 contains unwritten bytes"));
        Ok(())
    }

    #[test]
    fn preflight_requires_buffer_order_and_matching_native_list_types() {
        let (mut frame, mut trace, _) = workload();
        let global_uav = Cmd::Barriers { all: vec![Barrier::Uav { flags: 0, res: NONE }] };
        let with_uav = |commands: &[u8]| {
            let mut out = Vec::new();
            global_uav.put(&mut out);
            out.extend_from_slice(commands);
            Blob(out)
        };
        frame.lists[0].commands = with_uav(&frame.lists[0].commands.0);
        frame.lists[1].commands = with_uav(&frame.lists[1].commands.0);
        assert!(Plan::new(&frame, &trace).is_ok());
        let invalid_copy = with_uav(&frame.lists[2].commands.0);
        let copy = std::mem::replace(&mut frame.lists[2].commands, invalid_copy);
        let invalid = Plan::new(&frame, &trace).err().unwrap();
        assert!(format!("{invalid:#}").contains("unsupported native replay barrier"));
        frame.lists[2].commands = copy;
        let wait = trace.events.remove(0);
        assert!(
            Plan::new(&frame, &trace)
                .err()
                .unwrap()
                .to_string()
                .contains("unordered access")
        );
        trace.events.insert(0, wait);
        frame.lists[1].kind = D3D12_COMMAND_LIST_TYPE_DIRECT.0;
        assert!(
            Plan::new(&frame, &trace)
                .err()
                .unwrap()
                .to_string()
                .contains("queue type")
        );
        trace.initial_fences[0].1 = u64::MAX;
        assert!(
            trace
                .schedule(vec![1; 3])
                .err()
                .unwrap()
                .to_string()
                .contains("sentinel")
        );
    }

    #[test]
    fn copy_alias_and_legacy_transitions_still_require_physical_mapping() {
        for kind in [D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            check_copy_scopes_with_physical_mapping(kind);
        }
    }

    fn check_copy_scopes_with_physical_mapping(kind: D3D12_COMMAND_LIST_TYPE) {
        let (mut frame, mut trace, _) = workload();
        let tile = u64::from(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES);
        frame.resources[1].place = Place::Reserved {};
        frame.resources[1].desc.width = tile;
        frame.resources[1].late = true;
        frame.contents.retain(|content| content.res != 1);
        frame.resources[0].desc.width = tile;
        frame.contents[0].len = tile;
        frame.contents[0].file = ZERO;
        frame.heaps.push(Heap {
            id: 42, size: tile, alignment: 0, flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS.0,
            props: gpu::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }),
        });
        let at = trace.events.iter().position(|event| matches!(event.op, Op::Execute { batch: Some(2), .. })).unwrap();
        let queue = trace.events[at].queue;
        for event in trace.events.iter_mut().filter(|event| event.queue == queue) {
            event.kind = kind.0;
        }
        frame.lists[2].kind = kind.0;
        trace.events.insert(at, Event {
            queue, kind: kind.0,
            op: Op::UpdateTiles {
                resource: 1, heap: 42, regions: 1, starts: None, sizes: None, ranges: 1,
                range_flags: None, offsets: Some(vec![0]), counts: None, flags: 0,
            },
        });
        let copy = Cmd::CopyBuffer { dst: 1, dst_at: 0, src: 0, src_at: 0, len: tile };
        let encode = |after: D3D12_RESOURCE_STATES| {
            let mut out = Vec::new();
            let common = D3D12_RESOURCE_STATE_COMMON.0;
            let dest = D3D12_RESOURCE_STATE_COPY_DEST.0;
            Cmd::Barriers { all: vec![Barrier::Alias { flags: 0, before: NONE, after: 1 }] }.put(&mut out);
            Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 1, sub: ALL, before: common, after: dest }] }.put(&mut out);
            copy.put(&mut out);
            Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 1, sub: ALL, before: dest, after: after.0 }] }.put(&mut out);
            Blob(out)
        };
        frame.lists[2].commands = encode(D3D12_RESOURCE_STATE_COMMON);
        validate_archive(&frame, &trace).unwrap();
        let open = BufferBarrier { res: 1, sync_before: D3D12_BARRIER_SYNC_ALL.0,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, access_before: D3D12_BARRIER_ACCESS_COMMON.0,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, offset: 0, size: u64::MAX };
        let close = BufferBarrier { sync_before: open.sync_after, sync_after: open.sync_before,
            access_before: open.access_after, access_after: open.access_before, ..open.clone() };
        let scope_list = if kind == D3D12_COMMAND_LIST_TYPE_COPY { 2 } else { 0 };
        let original_len = frame.lists[scope_list].commands.0.len();
        Cmd::BufferBarriers { groups: vec![vec![open]] }.put(&mut frame.lists[scope_list].commands.0);
        Cmd::BufferBarriers { groups: vec![vec![close]] }.put(&mut frame.lists[scope_list].commands.0);
        let append_scope = validate_archive(&frame, &trace);
        if kind == D3D12_COMMAND_LIST_TYPE_COPY {
            assert!(format!("{:#}", append_scope.unwrap_err()).contains("unsupported enhanced buffer synchronization or access masks"));
        } else {
            append_scope.unwrap();
        }
        frame.lists[scope_list].commands.0.truncate(original_len);
        frame.lists[2].commands = encode(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("invalid transition for buffer 1"));
        frame.lists[2].commands = encode(D3D12_RESOURCE_STATE_COMMON);
        trace.events.remove(at);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("accesses an unmapped tile"));
    }

    #[test]
    fn timestamp_replay_preflight_requires_issued_slots_and_dedicated_readbacks() -> Result<()> {
        let (mut frame, mut trace, _) = timestamp_workload()?;
        validate_archive(&frame, &trace)?;
        frame.resources[4].late = true;
        validate_archive(&frame, &trace)?;
        let commands = Cmd::all(&frame.lists[1].commands.0)?;
        let original = frame.lists[1].commands.clone();
        let write_commands = |commands: &[Cmd]| {
            let mut out = Vec::new();
            for command in commands {
                command.put(&mut out);
            }
            Blob(out)
        };
        frame.lists[1].commands = write_commands(&commands[1..]);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("unissued"));

        let mut early = commands.clone();
        early.swap(2, 3);
        frame.lists[1].commands = write_commands(&early);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("unissued"));

        for (replacement, expected) in [(7, "invalid terminal timestamp readback"),
            (248, "invalid terminal timestamp readback")] {
            let mut invalid = commands.clone();
            let Cmd::ResolveQuery { ref mut at, .. } = invalid[3] else { unreachable!() };
            *at = replacement;
            frame.lists[1].commands = write_commands(&invalid);
            assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains(expected));
        }

        let mut mixed = commands.clone();
        let Cmd::ResolveQuery { ref mut dst, .. } = mixed[3] else { unreachable!() };
        *dst = 3;
        frame.lists[1].commands = write_commands(&mixed);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("deterministic"));

        let mut overlap = commands.clone();
        let Cmd::ResolveQuery { ref mut at, .. } = overlap[3] else { unreachable!() };
        *at = 24;
        frame.lists[1].commands = write_commands(&overlap);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("overlapping queue"));

        let mut foreign_slots = commands.clone();
        let Cmd::ResolveQuery { ref mut first, .. } = foreign_slots[3] else { unreachable!() };
        *first = 2;
        frame.lists[1].commands = write_commands(&foreign_slots);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("foreign-queue"));

        frame.lists[1].commands = original;
        frame.resources[3].late = true;
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("late readback needs a dedicated timestamp resolve"));
        frame.resources[3].late = false;
        frame.contents.push(Content { res: 4, first: 0, count: 1, len: 16, file: ZERO });
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("initial readback contents are unsupported"));
        frame.contents.pop();
        for (src, dst, expected) in [(0, 4, "timestamp readback 4 also contains deterministic results"),
            (4, 1, "invalid buffer copy")]
        {
            let mut used_as_data = commands.clone();
            used_as_data.insert(1, Cmd::CopyBuffer { dst, dst_at: 0, src, src_at: 0, len: 16 });
            frame.lists[1].commands = write_commands(&used_as_data);
            assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains(expected));
        }
        frame.lists[1].commands = write_commands(&commands);
        trace.mirror_hashes.push((4, [0; 32]));
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("mirror readback"));
        trace.mirror_hashes.clear();

        frame.query_heaps[0].kind = D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP.0;
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("invalid timestamp heap"));
        frame.query_heaps[0].kind = D3D12_QUERY_HEAP_TYPE_TIMESTAMP.0;

        let mut independent_direct = Cmd::all(&frame.lists[0].commands.0)?;
        let Cmd::CopyBuffer { ref mut src, .. } = independent_direct[1] else { unreachable!() };
        *src = 0;
        frame.lists[0].commands = write_commands(&independent_direct);
        validate_archive(&frame, &trace)?;
        trace.events.remove(0);
        assert!(format!("{:#}", validate_archive(&frame, &trace).unwrap_err()).contains("unordered access to Resource(4)"));
        Ok(())
    }

    fn timestamp_workload() -> Result<(Frame, Trace, Vec<u8>)> {
        let (mut frame, trace, bytes) = workload();
        let mut sink = frame.resources[3].clone();
        sink.id = 4;
        frame.resources.push(sink);
        frame.query_heaps.push(super::super::wire::QueryHeap {
            id: 4,
            kind: D3D12_QUERY_HEAP_TYPE_TIMESTAMP.0,
            count: 4,
        });
        for (list, first, at) in [(1, 0, 8), (0, 2, 32)] {
            let kind = D3D12_QUERY_TYPE_TIMESTAMP.0;
            let mut commands = Vec::new();
            Cmd::EndQuery { heap: 4, kind, index: first }.put(&mut commands);
            for command in Cmd::all(&frame.lists[list].commands.0)? {
                command.put(&mut commands);
            }
            Cmd::EndQuery { heap: 4, kind, index: first + 1 }.put(&mut commands);
            Cmd::ResolveQuery { heap: 4, kind, first, count: 2, dst: 4, at }.put(&mut commands);
            frame.lists[list].commands = Blob(commands);
        }
        Ok((frame, trace, bytes))
    }

    #[test]
    #[ignore = "requires a native D3D12 adapter and debug layer"]
    fn saved_trace_runs_native_timestamps_separately_from_data_hash() -> Result<()> {
        const CHILD: &str = "XORCIST_TEST_NATIVE_TIMESTAMPS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "replay::native::tests::saved_trace_runs_native_timestamps_separately_from_data_hash",
                    "--ignored", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            eprint!("{}", String::from_utf8_lossy(&child.stderr));
            ensure!(child.status.success(), "{}", String::from_utf8_lossy(&child.stdout));
            return Ok(());
        }
        let (mut frame, mut trace, bytes) = timestamp_workload()?;
        frame.resources[4].late = true;
        let (adapter, name, _) = xorcist_shader::emit::host::hardware_adapter()
            .context("native replay requires a hardware adapter")?;
        // SAFETY: the live selected DXGI adapter.
        let adapter = unsafe { adapter.GetDesc1()? };
        frame.vendor = adapter.VendorId;
        frame.device = adapter.DeviceId;
        frame.adapter = name;
        let folder = tempfile::tempdir()?;
        let path = folder.path();
        trace.frame_hash = Some(frame.write_hashed(&path.join("frame.bin"))?);
        trace.write(path)?;
        std::fs::write(path.join("contents.bin"), &bytes)?;
        let result = replay(path, true)?;
        assert_eq!(result.readbacks, vec![(3, blake3::hash(&bytes).to_hex().to_string())]);
        assert_eq!(result.timestamps.len(), 2);
        for (timing, (queue, offset)) in result.timestamps.iter().zip([(7, 8), (4, 32)]) {
            assert_eq!((timing.resource, timing.queue, timing.offset), (4, queue, offset));
            assert!(timing.frequency_hz > 0);
            let [first, last] = timing.ticks.as_slice() else { panic!("expected two timestamp slots") };
            assert!(*first > 0 && last >= first);
            eprintln!("{} queue {queue}: {} ticks at {} Hz", frame.adapter, last - first, timing.frequency_hz);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a native D3D12 adapter and debug layer"]
    fn saved_trace_runs_copy_compute_and_direct_with_exact_readback() -> Result<()> {
        const CHILD: &str = "XORCIST_TEST_NATIVE_QUEUE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Enabling the D3D12 debug layer after another test created a
            // device invalidates that device. Use a fresh process for the GPU test.
            let child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "replay::native::tests::saved_trace_runs_copy_compute_and_direct_with_exact_readback", "--ignored", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            eprint!("{}", String::from_utf8_lossy(&child.stderr));
            ensure!(
                child.status.success(),
                "{}",
                String::from_utf8_lossy(&child.stdout)
            );
            return Ok(());
        }
        let (mut frame, mut trace, bytes) = workload();
        let (adapter, name, _) = xorcist_shader::emit::host::hardware_adapter()
            .context("native replay requires a hardware adapter")?;
        // SAFETY: the live selected DXGI adapter.
        let adapter = unsafe { adapter.GetDesc1()? };
        frame.vendor = adapter.VendorId;
        frame.device = adapter.DeviceId;
        frame.adapter = name;
        let folder = tempfile::tempdir()?;
        let path = folder.path();
        trace.frame_hash = Some(frame.write_hashed(&path.join("frame.bin"))?);
        trace.write(path)?;
        std::fs::write(path.join("contents.bin"), &bytes)?;
        let result = replay(path, true)?;
        assert_eq!(result.queues, 3);
        assert_eq!(result.batches, 3);
        assert_eq!(
            result.readbacks,
            vec![(3, blake3::hash(&bytes).to_hex().to_string())]
        );
        eprintln!(
            "{}: three-queue preparation {:.3} ms, issue {:.3} ms, completion {:.3} ms",
            frame.adapter,
            result.preparation.as_secs_f64() * 1e3,
            result.issue.as_secs_f64() * 1e3,
            result.completion.as_secs_f64() * 1e3
        );
        native_dispatch(&frame, &trace, &bytes)?;
        replay_captured_dispatch(frame, trace, &bytes)?;
        Ok(())
    }

    fn replay_captured_dispatch(mut frame: Frame, mut trace: Trace, bytes: &[u8]) -> Result<()> {
        const SHADER: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    dst.Store(i * 4, src.Load(i * 4) ^ 0x5a5a3177);
}
"#;
        let code = crate::hlsl::dxc_compile_for("archived native compute dispatch", SHADER, "main", "cs_6_0")?;
        frame.roots.push((12, Blob(code.clone())));
        frame.codes.push(crate::replay::wire::Code { at: 0, len: code.len() as u64, hash: *blake3::hash(&code).as_bytes() });
        frame.pipelines.push(crate::replay::wire::Pipeline {
            id: 19, name: "Archived XOR workload".into(),
            parts: vec![Part::Root { root: 12 }, Part::Code { kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0, blob: 0 }],
        });
        frame.resources[2].desc.flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        const INPUT_OFFSET: u64 = 16;
        const OUTPUT_OFFSET: u64 = 32;
        for (res, offset) in [(1, INPUT_OFFSET), (2, OUTPUT_OFFSET)] {
            frame.resources[res].desc.width += offset;
            frame.contents[res].len += offset;
        }
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0;
        let commands = vec![
            Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 2, sub: ALL, before: 0, after: uav }] },
            Cmd::RootSignature { graphics: false, root: 12 },
            Cmd::Pipeline { pso: 19 },
            Cmd::RootView { graphics: false, kind: slot::SRV, param: 0, va: Va::At { res: 1, offset: INPUT_OFFSET } },
            Cmd::RootView { graphics: false, kind: slot::UAV, param: 1, va: Va::At { res: 2, offset: OUTPUT_OFFSET } },
            Cmd::Dispatch { groups: [1, 1, 1] },
            Cmd::Barriers { all: vec![Barrier::Uav { flags: 0, res: NONE }] },
            Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 2, sub: ALL, before: uav,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE.0 }] },
        ];
        let encode = |commands: &[Cmd]| {
            let mut out = Vec::new();
            for cmd in commands { cmd.put(&mut out); }
            Blob(out)
        };
        let len = bytes.len() as u64;
        frame.lists[0].commands = encode(&[Cmd::CopyBuffer { dst: 3, dst_at: 0, src: 2, src_at: OUTPUT_OFFSET, len }]);
        frame.lists[2].commands = encode(&[Cmd::CopyBuffer { dst: 1, dst_at: INPUT_OFFSET, src: 0, src_at: 0, len }]);
        let mut incomplete = commands.clone();
        incomplete.retain(|cmd| !matches!(cmd, Cmd::RootView { kind: slot::UAV, .. }));
        frame.lists[1].commands = encode(&incomplete);
        let missing = Plan::new(&frame, &trace).err().context("missing UAV binding was accepted")?;
        assert!(format!("{missing:#}").contains("dispatch bindings"));
        let mut wrong_state = commands.clone();
        wrong_state[0] = Cmd::Barriers { all: vec![Barrier::Transition { flags: 0, res: 2, sub: ALL,
            before: D3D12_RESOURCE_STATE_COPY_DEST.0, after: uav }] };
        frame.lists[1].commands = encode(&wrong_state);
        let bad_barrier = Plan::new(&frame, &trace).err().context("incorrect transition was accepted")?;
        assert!(format!("{bad_barrier:#}").contains("invalid transition"));
        frame.lists[1].commands = encode(&commands);
        let dependency = trace.events.iter().position(|event|
            event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0 && matches!(event.op, Op::Wait { fence: 3, .. }))
            .context("missing fixture wait")?;
        let wait = trace.events.remove(dependency);
        let unordered = Plan::new(&frame, &trace).err().context("dispatch accepted an unordered copy producer")?;
        assert!(format!("{unordered:#}").contains("unordered access"));
        trace.events.insert(dependency, wait);
        let folder = tempfile::tempdir()?;
        let path = folder.path();
        trace.frame_hash = Some(frame.write_hashed(&path.join("frame.bin"))?);
        trace.write(path)?;
        std::fs::write(path.join("contents.bin"), bytes)?;
        std::fs::write(path.join("shaders.bin"), &code)?;
        let result = replay(path, true)?;
        let expected = bytes.chunks_exact(4).flat_map(|b|
            (u32::from_le_bytes(b.try_into().unwrap()) ^ 0x5a5a3177).to_le_bytes()).collect::<Vec<_>>();
        assert_eq!((result.queues, result.batches), (3, 3));
        assert_eq!(result.readbacks, vec![(3, blake3::hash(&expected).to_hex().to_string())]);
        let mut corrupt = code;
        corrupt[0] ^= 1;
        std::fs::write(path.join("shaders.bin"), corrupt)?;
        let digest = replay(path, false).err().context("corrupted shader was accepted")?;
        assert!(format!("{digest:#}").contains("shader digest mismatch"));
        eprintln!("Archived Copy -> native Compute Dispatch -> Direct matched 256 transformed bytes");
        Ok(())
    }

    fn native_dispatch(frame: &Frame, trace: &Trace, bytes: &[u8]) -> Result<()> {
        const SHADER: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    dst.Store(i * 4, src.Load(i * 4) ^ 0x5a5a3177);
    if (i == 0) {
        dst.Store3(256, uint3(src.Load(0) & 1, 1, 1));
    }
}
"#;
        // The preceding replay enabled the debug layer before creating any device.
        let (device, _) = super::super::play::make_device(frame, false, false)?;
        let info: ID3D12InfoQueue = device.cast().context("indirect fixture requires the debug layer")?;
        let code =
            crate::hlsl::dxc_compile_for("native queue dependency test", SHADER, "main", "cs_6_0")
                .context("compiling compute queue fixture")?;
        let len = bytes.len() as u64;
        let (upload, src) = gpu::buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            len,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let (input, _) = gpu::buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            len,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let (output, _) = gpu::buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            len + 12,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let (result, _) = gpu::buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            len + 12,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let (readback, dst) = gpu::buffer(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            len,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        // SAFETY: all buffers, queues and lists are retained until the submitted GPU work completes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), src, bytes.len());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                ..Default::default()
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            device.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0,
            }, None::<&ID3D12RootSignature>, &mut signature)?;
            let signature = signature.context("creating indirect dispatch signature")?;
            let schedule = trace.schedule(vec![1; 3])?;
            let mut allocators = Vec::new();
            let mut batches = Vec::new();
            for kind in schedule.kinds.iter().copied() {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, kind, &allocator, None)?;
                match kind {
                    D3D12_COMMAND_LIST_TYPE_COPY => {
                        list.CopyBufferRegion(&input, 0, &upload, 0, len)
                    }
                    D3D12_COMMAND_LIST_TYPE_COMPUTE => {
                        list.ResourceBarrier(&[gpu::transition(
                            &output,
                            super::super::wire::ALL,
                            D3D12_RESOURCE_STATE_COMMON.0 as u32,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                        )]);
                        list.SetComputeRootSignature(&root);
                        list.SetPipelineState(&pso);
                        list.SetComputeRootShaderResourceView(0, input.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                        list.Dispatch(1, 1, 1);
                        list.ResourceBarrier(&[gpu::transition(
                            &output,
                            super::super::wire::ALL,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                            D3D12_RESOURCE_STATE_COMMON.0 as u32,
                        )]);
                    }
                    D3D12_COMMAND_LIST_TYPE_DIRECT => {
                        let indirect_and_read =
                            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        list.ResourceBarrier(&[
                            gpu::transition(&output, super::super::wire::ALL,
                                D3D12_RESOURCE_STATE_COMMON.0 as u32, indirect_and_read.0 as u32),
                            gpu::transition(&result, super::super::wire::ALL,
                                D3D12_RESOURCE_STATE_COMMON.0 as u32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
                        ]);
                        list.SetComputeRootSignature(&root);
                        list.SetPipelineState(&pso);
                        list.SetComputeRootShaderResourceView(0, output.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(1, result.GetGPUVirtualAddress());
                        list.ExecuteIndirect(&signature, 1, &output, len, None::<&ID3D12Resource>, 0);
                        list.ResourceBarrier(&[gpu::transition(&result, super::super::wire::ALL,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)]);
                        list.CopyBufferRegion(&readback, 0, &result, 0, len);
                    }
                    _ => unreachable!("fixture queue type"),
                }
                list.Close()?;
                batches.push(vec![Some(list.cast()?)]);
                allocators.push(allocator);
            }
            schedule.run(&device, &batches, &BTreeSet::new(), false, &MappingCompletions::new(),
                |_, _| unreachable!("fixture has no tile mappings"))?;
            let actual = std::slice::from_raw_parts(dst, bytes.len());
            // Both shaders ran: the first produced the indirect arguments
            // and XOR'd the data. The indirect consumer XOR'd it back.
            assert_eq!(actual, bytes);
        }
        let failures = super::super::play::debug_messages(&info);
        ensure!(failures.is_empty(), "{}", failures.join("\n"));
        eprintln!(
            "native Compute producer and Direct ExecuteIndirect matched all {} bytes behind queue waits",
            bytes.len()
        );
        Ok(())
    }
}
