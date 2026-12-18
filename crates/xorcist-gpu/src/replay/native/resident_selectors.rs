//! Resolve captured dynamic texture keys without materialising them on the
//! CPU. Scope each lookup to its command table and compare its authority
//! with the immutable resident payload before publishing the native slot.

use std::{collections::{BTreeMap, HashMap, HashSet}, path::Path, time::{Duration, Instant}};

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;

use crate::{host::{Host, HostList, transition}, replay::wire::{Dec, Wire}};
use super::resident_bindings::{Binding, default_table};

mod segment;

const ABSENT: u32 = u32::MAX;
const WIDTH: usize = 64;

const PRODUCE: &str = r#"
ByteAddressBuffer inputs : register(t0);
RWByteAddressBuffer keys : register(u0);
cbuffer Bounds : register(b0) { uint count, first, total; }
[RootSignature("SRV(t0), UAV(u0), RootConstants(num32BitConstants=3,b0)")]
[numthreads(64, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    if (lane.x >= count) return;
    // The source is captured selector output, stored in reverse order.
    // The resolver receives the key from this GPU producer.
    uint id = first + lane.x;
    keys.Store(id * 4, inputs.Load((total - 1 - id) * 4));
}
"#;

const RESOLVE: &str = r#"
ByteAddressBuffer keys : register(t0);
ByteAddressBuffer requests : register(t1);
ByteAddressBuffer records : register(t2);
ByteAddressBuffer bindings : register(t3);
RWByteAddressBuffer output : register(u0);
cbuffer Bounds : register(b0) { uint count, snapshots, rows, versions, firstRequest; }
[RootSignature("SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0), RootConstants(num32BitConstants=5,b0)")]
[numthreads(64, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    if (lane.x >= count) return;
    uint id = firstRequest + lane.x;
    uint request = id * 56;
    uint snapshot = requests.Load(request);
    uint4 key = uint4(requests.Load2(request + 4), keys.Load(id * 4), requests.Load(request + 12));
    uint slot = 0xffffffff;
    uint error = 1;
    if (snapshot < snapshots) {
        uint2 range = records.Load2(snapshot * 8);
        error = 2;
        if (range.x <= rows && range.y <= rows - range.x) {
            uint first = range.x;
            uint last = first + range.y;
            uint base = snapshots * 8;
            while (first < last) {
                uint mid = first + (last - first) / 2;
                uint2 row = records.Load2(base + mid * 16);
                if (row.x < key.z || (row.x == key.z && row.y < key.w)) first = mid + 1;
                else last = mid;
            }
            if (first < range.x + range.y) {
                uint4 row = records.Load4(base + first * 16);
                if (all(row.xy == key.zw) && row.z < versions) {
                    uint binding = row.z * 48;
                    uint4 identity = bindings.Load4(binding + 16);
                    uint4 authority = bindings.Load4(binding + 32);
                    error = 3;
                    if (all(bindings.Load4(binding) == key) && identity.x == requests.Load(request + 16)) {
                        error = 4;
                        if (all(identity.yzw == requests.Load4(request + 16).yzw)) {
                            error = 5;
                            if (all(authority.xy == requests.Load2(request + 32))) {
                                error = 6;
                                if (all(authority.zw == requests.Load2(request + 40))) {
                                    error = 7;
                                    if (requests.Load(request + 52) == 1) {
                                        error = 0;
                                        slot = row.w;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    output.Store4(id * 16, uint4(slot, error, id, requests.Load(request + 48)));
}
"#;

// Each request holds the recorded authority independently of the resident
// table. The index is produced by a different GPU dispatch.
type Request = [u32; 14];
type Output = [u32; 4];

struct Command {
    prefix: u64,
    first: usize,
    end: usize,
}

#[derive(Default)]
struct Workload {
    inputs: Vec<u32>,
    requests: Vec<Request>,
    snapshots: Vec<[u32; 2]>,
    rows: Vec<[u32; 4]>,
    versions: Vec<Binding>,
    expected: Vec<Output>,
    observed_commands: HashSet<u64>,
    observed: usize,
    rewrites: Vec<(usize, usize)>,
    commands: Vec<Command>,
}

impl Workload {
    fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let mut input = Dec::new(&bytes);
        ensure!(input.take(8)? == b"XORRSEL1", "invalid captured selector workload");
        let snapshots = u32::get(&mut input)?;
        let mut replay = Self::default();
        let mut versions = HashMap::new();
        let mut resident_ranges = HashMap::new();
        let mut last_version = HashMap::<[u32; 4], (Binding, usize)>::new();
        for snapshot in 0..snapshots {
            let prefix = u64::get(&mut input)?;
            let first = replay.requests.len();
            let cohort = u32::get(&mut input)?;
            let count = u32::get(&mut input)?;
            ensure!((0..4).contains(&cohort) && count != 0, "invalid captured table header");
            let mut rows = BTreeMap::new();
            for _ in 0..count {
                let record = Binding::get(&mut input)?;
                let slot = u32::get(&mut input)?;
                let observed = u32::get(&mut input)?;
                ensure!(observed <= 1 && slot != ABSENT, "invalid captured selection or native slot");
                let [lo, hi, index, kind, ..] = record;
                let version = *versions.entry(record).or_insert_with(|| {
                    let id = replay.versions.len() as u32;
                    replay.versions.push(record);
                    id
                });
                ensure!(rows.insert((index, kind), [index, kind, version, slot]).is_none(),
                    "duplicate typed index in command {prefix}");
                let [format, tag, view, generation, backing_lo, backing_hi, owner, flags] = record[4..].try_into()?;
                let at = replay.requests.len();
                if let Some((previous, before)) = last_version.insert([lo, hi, index, kind], (record, at))
                    && previous[5..8] != record[5..8]
                {
                    replay.rewrites.push((before, at));
                }
                replay.push(index, [snapshot, lo, hi, kind, format, tag, view, generation,
                    backing_lo, backing_hi, owner, flags, cohort | (observed << 2), 1], slot, 0)?;
                if observed != 0 {
                    replay.observed += 1;
                    replay.observed_commands.insert(prefix);
                }
            }
            let rows: Vec<_> = rows.into_values().collect();
            let start = u32::try_from(replay.rows.len())?;
            let range = *resident_ranges.entry(rows).or_insert_with_key(|rows| {
                replay.rows.extend_from_slice(rows);
                [start, count]
            });
            replay.snapshots.push(range);
            let end = replay.requests.len();
            if let Some(command) = replay.commands.last_mut().filter(|command| command.prefix == prefix) {
                command.end = end;
            } else {
                replay.commands.push(Command { prefix, first, end });
            }
        }
        ensure!(input.bytes.is_empty(), "unexpected bytes after captured selector workload");
        ensure!(replay.observed != 0, "capture needs observed selections");
        Ok(replay)
    }

    fn push(&mut self, index: u32, request: Request, slot: u32, error: u32) -> Result<()> {
        self.expected.push([slot, error, self.requests.len().try_into()?, request[12]]);
        self.requests.push(request);
        self.inputs.push(index);
        Ok(())
    }

    fn invalid_requests(&mut self) -> Result<()> {
        let request = self.requests[0];
        let index = self.inputs[0];
        for (word, code) in [(0, 1), (3, 2), (4, 3), (7, 4), (8, 5), (10, 6), (11, 6)] {
            let mut invalid = request;
            invalid[word] = ABSENT;
            self.push(index, invalid, ABSENT, code)?;
        }
        self.push(ABSENT, request, ABSENT, 2)?;
        let absent_from = self.snapshots.iter().position(|&[start, len]| {
            !self.rows[start as usize..(start + len) as usize].iter()
                .any(|row| row[..2] == [index, request[3]])
        }).context("capture needs a command that did not lease the first texture")?;
        let mut outside_scope = request;
        outside_scope[0] = absent_from.try_into()?;
        self.push(index, outside_scope, ABSENT, 2)?;
        for (before, after) in self.rewrites.clone() {
            let mut stale = self.requests[before];
            stale[0] = self.requests[after][0];
            // The new snapshot contains the same logical index but has
            // published a new descriptor identity since the old request.
            let code = if stale[4] == self.requests[after][4] { 4 } else { 3 };
            self.push(self.inputs[before], stale, ABSENT, code)?;
        }
        Ok(())
    }

    fn add_physical_alias_requests(&mut self, host: &Host) -> Result<()> {
        let [first, next] = Self::physical_alias_decisions(host)?;
        // The key, view stamp, backing and resident slot are identical.
        // The second command's original access proof refuses the alias.
        let mut request = self.requests[0];
        request[13] = u32::from(first);
        self.push(self.inputs[0], request, self.expected[0][0], 0)?;
        request[13] = u32::from(next);
        self.push(self.inputs[0], request, ABSENT, 7)?;
        Ok(())
    }

    fn physical_alias_decisions(host: &Host) -> Result<[bool; 2]> {
        use crate::gpu_va::{GpuRead, OrdinarySectionFixture, section_texture};
        let tile = crate::pagebuf::TILE;
        let mut section = OrdinarySectionFixture::new(4);
        let alias = section.alias_address() + 3 * tile;
        let native = host.new_list()?;
        let first = section_texture(section.address(0), 3 * tile).context("first physical attachment")?;
        let next = section_texture(section.address((3 * tile) as usize), tile).context("overlapping physical attachment")?;
        let authorise = |target, bytes| {
            native.mapped_draw_bindings(Some(GpuRead { target, offset: 0, bytes }), Vec::new(),
                || native.track_sparse_texture(alias, tile)).0
        };
        let first = authorise(first, 3 * tile);
        let next = authorise(next, tile);
        ensure!(first && !next, "physical section alias was not isolated from the earlier attachment");
        Ok([first, next])
    }
}

struct Kernel(ID3D12RootSignature, ID3D12PipelineState);

impl Kernel {
    fn new(host: &Host, label: &str, shader: &str) -> Result<Self> {
        let code = crate::hlsl::dxc_compile_for(label, shader, "main", "cs_6_6")?;
        // SAFETY: this DXIL carries a root signature and remains alive while
        // D3D12 creates the pipeline. The result retains both native objects.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            Ok(Self(root, pso))
        }
    }

    fn record(&self, list: &HostList, inputs: &[&ID3D12Resource], output: &ID3D12Resource, constants: &[u32], groups: u32) {
        // SAFETY: callers pass buffers previously sized for their
        // kernel, documented register layouts, and legal dispatch dimensions.
        unsafe {
            list.list.SetPipelineState(&self.1);
            list.list.SetComputeRootSignature(&self.0);
            for (param, buffer) in inputs.iter().enumerate() {
                list.list.SetComputeRootShaderResourceView(param as u32, buffer.GetGPUVirtualAddress());
            }
            let output_param = inputs.len() as u32;
            list.list.SetComputeRootUnorderedAccessView(output_param, output.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstants(output_param + 1, constants.len() as u32, constants.as_ptr().cast(), 0);
            list.list.Dispatch(groups, 1, 1);
        }
    }
}

fn barrier(list: &HostList, buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    // SAFETY: the recorder supplies the previous state of each owned buffer.
    unsafe { list.list.ResourceBarrier(&[transition(buffer, before, after)]) };
}

fn submit(host: &Host, list: &HostList) {
    list.changed_something();
    list.close();
    host.execute(&[list]);
}

struct Resident {
    source: ID3D12Resource,
    requests: ID3D12Resource,
    records: ID3D12Resource,
    versions: ID3D12Resource,
}

impl Resident {
    fn stage(host: &Host, workload: &Workload) -> Result<Self> {
        let list = host.new_list()?;
        let mut reversed = workload.inputs.clone();
        reversed.reverse();
        let (source_upload, source) = default_table(host, &list, &reversed)?;
        let (request_upload, requests) = default_table(host, &list, workload.requests.as_flattened())?;
        let mut table_data = workload.snapshots.as_flattened().to_vec();
        table_data.extend_from_slice(workload.rows.as_flattened());
        let (record_upload, records) = default_table(host, &list, &table_data)?;
        let (version_upload, versions) = default_table(host, &list, workload.versions.as_flattened())?;
        submit(host, &list);
        drop((source_upload, request_upload, record_upload, version_upload));
        Ok(Self { source, requests, records, versions })
    }
}

fn compare(
    host: &Host, workload: &Workload, resident: &Resident, producer: &Kernel, resolver: &Kernel, split: bool,
) -> Result<Duration> {
    let count = u32::try_from(workload.requests.len())?;
    let groups = u32::try_from(workload.requests.len().div_ceil(WIDTH))?;
    ensure!(groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION
        && count <= u32::MAX / 56, "captured workload exceeds this replay's dispatch or addressing limit");
    let mut list = host.new_list()?;
    let keys_bytes = u64::from(count) * 4;
    let output_bytes = u64::from(count) * 16;
    let keys = host.uav_buffer_now(keys_bytes).context("selector output")?;
    let output = host.uav_buffer_now(output_bytes).context("resident resolver output")?;
    let mut staged = None;
    let start = Instant::now();
    barrier(&list, &keys, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    producer.record(&list, &[&resident.source], &keys, &[count, 0, count], groups);
    let keys = if split {
        let readback = list.native_direct_read_back(keys_bytes).context("intermediate selector readback")?;
        barrier(&list, &keys, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: both objects cover the complete key stream at these offsets.
        unsafe { list.list.CopyBufferRegion(readback.resource(), readback.offset(), &keys, 0, keys_bytes) };
        submit(host, &list);
        // SAFETY: submission synchronously retired the copy.
        let result = unsafe { std::slice::from_raw_parts(readback.data().cast::<u32>(), count as usize) };
        ensure!(result == workload.inputs, "selector producer changed captured indices");
        list = host.new_list()?;
        let (upload, buffer) = default_table(host, &list, result)?;
        staged = Some(upload);
        buffer
    } else {
        barrier(&list, &keys, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        keys
    };
    let readback = list.native_direct_read_back(output_bytes).context("final resolver readback")?;
    barrier(&list, &output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    resolver.record(&list, &[&keys, &resident.requests, &resident.records, &resident.versions], &output,
        &[count, workload.snapshots.len().try_into()?, workload.rows.len().try_into()?, workload.versions.len().try_into()?, 0], groups);
    barrier(&list, &output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    // SAFETY: the resolver wrote every output row before this ordered copy.
    unsafe { list.list.CopyBufferRegion(readback.resource(), readback.offset(), &output, 0, output_bytes) };
    submit(host, &list);
    let elapsed = start.elapsed();
    // SAFETY: the final fence covers every output and both paths use its
    // full byte range. The CPU oracle includes the exact captured native slot.
    let result = unsafe { std::slice::from_raw_parts(readback.data().cast::<Output>(), count as usize) };
    for (index, (got, expected)) in result.iter().zip(&workload.expected).enumerate() {
        ensure!(got == expected, "resident selector {index}: {got:?}, expected {expected:?}");
    }
    ensure!(host.log_messages().is_none(), "D3D12 rejected resident selector replay");
    drop(staged);
    Ok(elapsed)
}

#[test]
#[ignore = "requires captured selector workload and a native D3D12 SM 6.6 adapter"]
fn resident_selectors_resolve_captured_indices_without_an_intermediate_readback() -> Result<()> {
    let path = std::env::var_os("XORCIST_RESIDENT_SELECTOR_REPLAY").context("captured resident selector file")?;
    let mut workload = Workload::read(Path::new(&path))?;
    ensure!(!workload.rewrites.is_empty(), "capture needs live descriptor rewrites");
    let candidates = workload.requests.len();
    workload.invalid_requests()?;
    let negatives = workload.requests.len() - candidates;
    let host = crate::host::host().context("D3D12 adapter")?;
    let (adapter, _) = host.adapter_name().context("adapter identity")?;
    workload.add_physical_alias_requests(host)?;
    let producer = Kernel::new(host, "captured selector producer", PRODUCE)?;
    let resolver = Kernel::new(host, "command-scoped resident selector resolution", RESOLVE)?;
    let resident = Resident::stage(host, &workload)?;
    let split = compare(host, &workload, &resident, &producer, &resolver, true)?;
    let gpu_only = compare(host, &workload, &resident, &producer, &resolver, false)?;
    eprintln!("{adapter}: {candidates} candidate checks and {} observed indices across {} commands; {negatives} negative requests and two native alias decisions",
        workload.observed, workload.observed_commands.len());
    eprintln!("{} command tables, {} resident slot rows and {} view/backing versions",
        workload.snapshots.len(), workload.rows.len(), workload.versions.len());
    eprintln!("split: 2 submissions, 2 reads ({split:?}); GPU dependency: 1 submission, 1 final read ({gpu_only:?})");
    Ok(())
}
