//! Replay the descriptor metadata of retired title commands without
//! replaying their graphics effects. Immutable pages preserve the recorded
//! versions even when a logical binding changes later in the same trace.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;

use crate::{host::{Host, HostList}, replay::wire::{Dec, Wire}};

const PAGE_ROWS: usize = 64;
const ABSENT: u32 = u32::MAX;
pub(super) type Binding = [u32; 12];
type PageKey = [u32; 4];

const VERIFY: &str = r#"
ByteAddressBuffer requests : register(t0);
ByteAddressBuffer directory : register(t1);
ByteAddressBuffer pages : register(t2);
ByteAddressBuffer bindings : register(t3);
RWByteAddressBuffer result : register(u0);
cbuffer Bounds : register(b0) { uint count, directories, pageCount, bindingCount, first; }
[RootSignature("SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0), RootConstants(num32BitConstants=5,b0)")]
[numthreads(64, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    uint id = first + lane.x;
    if (id >= count) return;
    uint at = id * 52;
    uint4 key = requests.Load4(at);
    uint entry = requests.Load(at + 48);
    uint error = 1;
    uint index = 0xffffffff;
    if (entry < directories) {
        uint4 dir = directory.Load4(entry * 20);
        error = 2;
        if (all(dir == uint4(key.xy, key.w, key.z / 64))) {
            uint page = directory.Load(entry * 20 + 16);
            error = 3;
            if (page < pageCount) {
                uint binding = pages.Load((page * 64 + key.z % 64) * 4);
                if (binding < bindingCount) {
                    uint4 identity = bindings.Load4(binding * 48 + 16);
                    error = 4;
                    if (all(bindings.Load4(binding * 48) == key) && identity.x == requests.Load(at + 16)) {
                        error = 5;
                        if (all(identity.yzw == requests.Load4(at + 16).yzw)) {
                            error = 6;
                            if (all(bindings.Load4(binding * 48 + 32) == requests.Load4(at + 32))) {
                                index = binding;
                                error = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    result.Store2(id * 8, uint2(index, error));
}
"#;

struct Replay {
    directory: Vec<[u32; 5]>,
    pages: Vec<[u32; PAGE_ROWS]>,
    bindings: Vec<Binding>,
    requests: Vec<[u32; 13]>,
    expected: Vec<[u32; 2]>,
}

impl Replay {
    fn read(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let mut input = Dec::new(&bytes);
        ensure!(input.take(8)? == b"XORRSID1", "invalid captured descriptor metadata header");
        let count = u32::get(&mut input)?;
        let mut replay = Self {
            directory: Vec::new(), pages: Vec::new(), bindings: Vec::new(),
            requests: Vec::new(), expected: Vec::new(),
        };
        let mut versions = HashMap::<Binding, u32>::new();
        let mut page_ids = HashMap::<[u32; PAGE_ROWS], u32>::new();
        let mut live = HashMap::<PageKey, u32>::new();
        let mut table_ids = HashSet::new();
        let mut directories = HashMap::<[u32; 5], u32>::new();
        for _ in 0..count {
            let prefix = u64::get(&mut input)?;
            let ordinal = u32::get(&mut input)?;
            let len = u32::get(&mut input)?;
            ensure!(len != 0 && table_ids.insert((prefix, ordinal)), "empty or duplicate captured table");
            let mut changed = BTreeMap::<PageKey, [u32; PAGE_ROWS]>::new();
            let mut table = Vec::new();
            let mut keys = HashSet::new();
            for _ in 0..len {
                let record = Binding::get(&mut input)?;
                let [lo, hi, index, kind, ..] = record;
                ensure!(keys.insert([lo, hi, index, kind]), "duplicate logical view in captured table");
                let n = *versions.entry(record).or_insert_with(|| {
                    let id = replay.bindings.len() as u32;
                    replay.bindings.push(record);
                    id
                });
                let key = [lo, hi, kind, index / PAGE_ROWS as u32];
                let page = changed.entry(key).or_insert_with(|| live.get(&key)
                    .map_or([ABSENT; PAGE_ROWS], |&id| replay.pages[id as usize]));
                page[index as usize % PAGE_ROWS] = n;
                table.push((record, key, n));
            }
            for (key, page) in changed {
                let id = *page_ids.entry(page).or_insert_with(|| {
                    let id = replay.pages.len() as u32;
                    replay.pages.push(page);
                    id
                });
                live.insert(key, id);
            }
            for (record, key, binding) in table {
                let [lo, hi, kind, page] = key;
                let dir = [lo, hi, kind, page, live[&key]];
                let d = *directories.entry(dir).or_insert_with(|| {
                    let id = replay.directory.len() as u32;
                    replay.directory.push(dir);
                    id
                });
                let mut request = [0; 13];
                request[..12].copy_from_slice(&record);
                request[12] = d;
                replay.requests.push(request);
                replay.expected.push([binding, 0]);
            }
        }
        ensure!(input.bytes.is_empty(), "unexpected bytes after captured metadata");
        ensure!(!replay.requests.is_empty(), "no captured descriptor lookups");
        Ok(replay)
    }

    fn add_invalid_versions(&mut self) {
        let real = self.requests[0];
        for (word, code) in [(12, 1), (3, 2), (4, 4), (6, 5), (8, 6), (10, 6)] {
            let mut request = real;
            request[word] = if word == 12 { ABSENT } else { request[word] ^ 0x8000_0000 };
            self.requests.push(request);
            self.expected.push([ABSENT, code]);
        }
    }

    fn execute(&self, host: &Host) -> Result<()> {
        let code = crate::hlsl::dxc_compile_for("captured resident descriptor metadata", VERIFY, "main", "cs_6_6")?;
        // SAFETY: the compiled shader carries its root signature. Both are
        // retained by this call until the recorded GPU work has retired.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let list = host.new_list()?;
        let (req_upload, requests) = default_table(host, &list, self.requests.as_flattened())?;
        let (dir_upload, directory) = default_table(host, &list, self.directory.as_flattened())?;
        let (page_upload, pages) = default_table(host, &list, self.pages.as_flattened())?;
        let (binding_upload, bindings) = default_table(host, &list, self.bindings.as_flattened())?;
        let length = u64::try_from(self.requests.len())? * 8;
        let result = host.uav_buffer_now(length).context("resident verification UAV")?;
        let readback = list.native_direct_read_back(length).context("resident verification readback")?;
        let count = u32::try_from(self.requests.len())?;
        let mut constants = [count, self.directory.len().try_into()?, self.pages.len().try_into()?,
            self.bindings.len().try_into()?, 0];
        // SAFETY: input and output buffers cover the sizes published in the
        // constants. The GPU guards every indirection before dereferencing it.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(&result, D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootSignature(&root);
            for (param, buffer) in [&requests, &directory, &pages, &bindings].into_iter().enumerate() {
                list.list.SetComputeRootShaderResourceView(param as u32, buffer.GetGPUVirtualAddress());
            }
            list.list.SetComputeRootUnorderedAccessView(4, result.GetGPUVirtualAddress());
            const ROWS_PER_DISPATCH: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION * 64;
            for first in (0..count).step_by(ROWS_PER_DISPATCH as usize) {
                constants[4] = first;
                list.list.SetComputeRoot32BitConstants(5, 5, constants.as_ptr().cast(), 0);
                list.list.Dispatch((count - first).min(ROWS_PER_DISPATCH).div_ceil(64), 1, 1);
            }
            list.list.ResourceBarrier(&[crate::host::transition(&result, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(readback.resource(), readback.offset(), &result, 0, length);
        }
        list.changed_something();
        list.close();
        host.execute(&[&list]);
        // SAFETY: the fence covers every output row and the readback has the
        // complete result allocation. The captured oracle is checked row by row.
        let output = unsafe { std::slice::from_raw_parts(readback.data().cast::<[u32; 2]>(), self.expected.len()) };
        for (index, (got, expected)) in output.iter().zip(&self.expected).enumerate() {
            ensure!(got == expected, "captured descriptor lookup {index}: {got:?}, expected {expected:?}");
        }
        ensure!(host.log_messages().is_none(), "D3D12 rejected resident metadata replay");
        drop((req_upload, dir_upload, page_upload, binding_upload));
        Ok(())
    }
}

pub(super) fn default_table(host: &Host, list: &HostList, words: &[u32]) -> Result<(ID3D12Resource, ID3D12Resource)> {
    let bytes = std::mem::size_of_val(words) as u64;
    ensure!(bytes != 0 && bytes <= u64::from(u32::MAX), "table exceeds ByteAddressBuffer addressing");
    let (upload, mapped) = host.upload_buffer_own(bytes).context("resident table staging")?;
    let table = host.uav_buffer_now(bytes).context("resident DEFAULT table")?;
    // SAFETY: the upload and DEFAULT resources cover the exact table bytes
    // and the caller retains both objects until submission completes.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), mapped, bytes as usize);
        list.list.ResourceBarrier(&[crate::host::transition(&table, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.list.CopyBufferRegion(&table, 0, &upload, 0, bytes);
        list.list.ResourceBarrier(&[crate::host::transition(&table, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
    }
    Ok((upload, table))
}

#[test]
#[ignore = "requires captured descriptor leases and a native D3D12 SM 6.6 adapter"]
fn resident_pages_replay_captured_descriptor_versions() -> Result<()> {
    let path = std::env::var_os("XORCIST_RESIDENT_METADATA_REPLAY").context("captured descriptor lease file")?;
    let mut replay = Replay::read(std::path::Path::new(&path))?;
    let observed = replay.requests.len();
    replay.add_invalid_versions();
    let host = crate::host::host().context("D3D12 adapter")?;
    let (adapter, _) = host.adapter_name().context("adapter identity")?;
    replay.execute(host)?;
    eprintln!("{adapter}: {observed} captured checks; {} immutable bindings, {} pages, {} directory rows",
        replay.bindings.len(), replay.pages.len(), replay.directory.len());
    Ok(())
}
