//! A sealed set of typed views for an ordered run of graphics commands.
//! One GPU producer resolves the requests. A second dispatch checks the
//! versions and generates the native Draw packets and the first-error bound.
//! A run ends before any guest-visible operation that needs CPU publication.

use std::{mem::ManuallyDrop, time::{Duration, Instant}};

use anyhow::{Context, Result, ensure};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};

use crate::host::{Host, HostList};

const DRAWS: u32 = 64;
const SLOTS: u32 = 4;
const WIDTH: u32 = DRAWS + 1;
const TARGET_PITCH: u64 = 512;
const STATUS_BYTES: u64 = DRAWS as u64 * 4;
const PACKET_BYTES: u32 = 24;
const TEXTURE_VALUES: [u32; SLOTS as usize] = [31, 47, 59, 71];

// Every logical slot names an exact immutable native view and both of its
// independently dated identities. Kind 1 denotes the R32_UINT Texture2D ABI.
const VIEWS: [[u32; 4]; SLOTS as usize] = [[2, 11, 51, 1], [0, 17, 61, 1], [3, 23, 71, 1], [1, 29, 81, 1]];

// First packet, packet count, inherited graphics pipeline. No span can cross
// a guest-visible observation or a change to the sealed descriptor versions.
const SPANS: [[u32; 3]; 3] = [[0, 17, 0], [17, 24, 1], [41, 23, 0]];

const PRODUCE: &str = r#"
ByteAddressBuffer seeds : register(t0);
RWByteAddressBuffer requests : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    uint id = lane.x;
    uint4 seed = seeds.Load4(16 * id);
    uint logical = seed.x == 0xffffffff ? 9 : (seed.x + 7 * id) & 3;
    requests.Store4(16 * id, uint4(logical, seed.yzw));
}
"#;

const ADMIT: &str = r#"
ByteAddressBuffer requests : register(t0);
ByteAddressBuffer views : register(t1);
RWByteAddressBuffer packets : register(u0);
RWByteAddressBuffer validPrefix : register(u1);
RWByteAddressBuffer failures : register(u2);
cbuffer Bounds : register(b0) { uint viewCount; uint nativeSlots; }
[RootSignature("SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2), RootConstants(num32BitConstants=2,b0)")]
[numthreads(64, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    uint id = lane.x;
    uint4 request = requests.Load4(id * 16);
    uint failure = 1;
    if (request.x < viewCount) {
        uint4 view = views.Load4(request.x * 16);
        if (view.y != request.y) failure = 2;
        else if (view.z != request.z) failure = 3;
        else if (view.w != 1 || request.w != 1) failure = 4;
        else if (view.x >= nativeSlots) failure = 5;
        else {
            failure = 0;
            packets.Store4(id * 24, uint4(id, view.x, 2, 1));
            packets.Store2(id * 24 + 16, uint2(0, 0));
        }
    }
    failures.Store(id * 4, failure);
    if (failure != 0) {
        uint previous;
        validPrefix.InterlockedMin(0, id, previous);
    }
}
"#;

const SPLIT_PREFIX: &str = r#"
ByteAddressBuffer validPrefix : register(t0);
ByteAddressBuffer spans : register(t1);
RWByteAddressBuffer drawCounts : register(u0);
cbuffer Bounds : register(b0) { uint spanCount; }
[RootSignature("SRV(t0), SRV(t1), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(32, 1, 1)]
void main(uint3 lane : SV_DispatchThreadID) {
    if (lane.x >= spanCount) return;
    uint prefix = validPrefix.Load(0);
    uint2 span = spans.Load2(lane.x * 8);
    drawCounts.Store(lane.x * 4, prefix > span.x ? min(span.y, prefix - span.x) : 0);
}
"#;

const DRAW: &str = r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=2,b0)"
cbuffer Draw : register(b0) { uint ordinal; uint physical; }
[RootSignature(ROOT)]
float4 vertex(uint vertexId : SV_VertexID) : SV_Position {
    // The last pixel is shared by all Draws. Its final value witnesses the
    // last permitted command across inherited graphics states.
    uint column = vertexId == 0 ? ordinal : 64;
    return float4((float(column) + 0.5) * (2.0 / 65.0) - 1.0, 0, 0, 1);
}
[RootSignature(ROOT)]
uint pixel() : SV_Target {
    Texture2D<uint> data = ResourceDescriptorHeap[NonUniformResourceIndex(physical)];
    return data.Load(int3(0, 0, 0));
}
[RootSignature(ROOT)]
uint pixel_second() : SV_Target {
    Texture2D<uint> data = ResourceDescriptorHeap[NonUniformResourceIndex(physical)];
    return data.Load(int3(0, 0, 0)) + 1000;
}
"#;

struct ComputePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl ComputePass {
    fn new(host: &Host, label: &str, source: &str) -> Result<Self> {
        let code = crate::hlsl::dxc_compile_for(label, source, "main", "cs_6_6")?;
        // SAFETY: the compiled shader carries its root signature. The device
        // retains the resulting pipeline and the fixture retains the root.
        unsafe {
            let root = host.device.CreateRootSignature(0, &code)?;
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root), CS: bytecode(&code), ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }

    fn bind(&self, list: &HostList) {
        // SAFETY: the fixture retains the pipeline and root through the fence.
        unsafe {
            list.list.SetPipelineState(&self.pso);
            list.list.SetComputeRootSignature(&self.root);
        }
    }
}

fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() }
}

fn texture(host: &Host, width: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: 1,
        DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags, ..Default::default() };
    let mut result = None;
    // SAFETY: the description and result storage are sized and live through creation.
    unsafe { host.device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut result)?; }
    result.context("epoch texture")
}

fn footprint(buffer: &ID3D12Resource, width: u32, offset: u64) -> D3D12_TEXTURE_COPY_LOCATION {
    // SAFETY: the copy location borrows the COM handle and the caller retains it.
    D3D12_TEXTURE_COPY_LOCATION { pResource: ManuallyDrop::new(unsafe { std::mem::transmute_copy(buffer) }),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_UINT, Width: width,
            Height: 1, Depth: 1, RowPitch: (width * 4).next_multiple_of(256) },
        } },
    }
}

fn subresource(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    // SAFETY: the copy location borrows the COM handle and the caller retains it.
    D3D12_TEXTURE_COPY_LOCATION { pResource: ManuallyDrop::new(unsafe { std::mem::transmute_copy(texture) }),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } }
}

fn state(list: &HostList, resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    // SAFETY: the fixture tracks these states and retains the resources through the fence.
    unsafe { list.list.ResourceBarrier(&[crate::host::transition(resource, before, after)]); }
}

fn upload<T: Copy>(host: &Host, data: &[T]) -> Result<ID3D12Resource> {
    let (resource, cpu) = host.upload_buffer_own(size_of_val(data) as u64).context("epoch upload")?;
    // SAFETY: the upload has exactly enough space for the fixture data.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast(), cpu, size_of_val(data)); }
    Ok(resource)
}

struct Rig<'a> {
    host: &'a Host,
    produce: ComputePass,
    admit: ComputePass,
    split_prefix: ComputePass,
    draw_root: ID3D12RootSignature,
    draw_psos: [ID3D12PipelineState; 2],
    signature: ID3D12CommandSignature,
    spans: ID3D12Resource,
    views: ID3D12DescriptorHeap,
    _textures: Vec<ID3D12Resource>,
    _rtv_heap: ID3D12DescriptorHeap,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    target: ID3D12Resource,
}

impl<'a> Rig<'a> {
    fn new(host: &'a Host) -> Result<Self> {
        let produce = ComputePass::new(host, "epoch request producer", PRODUCE)?;
        let admit = ComputePass::new(host, "epoch admission", ADMIT)?;
        let split_prefix = ComputePass::new(host, "epoch counts for inherited graphics states", SPLIT_PREFIX)?;
        let vertex = crate::hlsl::dxc_compile_for("epoch point vertices", DRAW, "vertex", "vs_6_6")?;
        let pixel = crate::hlsl::dxc_compile_for("epoch typed texture sample", DRAW, "pixel", "ps_6_6")?;
        let pixel_second = crate::hlsl::dxc_compile_for("epoch second graphics state", DRAW, "pixel_second", "ps_6_6")?;
        let target = texture(host, u64::from(WIDTH), D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET)?;
        let spans = upload(host, &SPANS.map(|[first, count, _]| [first, count]))?;
        let mut pixels = [0u32; 128 * SLOTS as usize];
        for (tex, pixel) in pixels.chunks_exact_mut(128).zip(TEXTURE_VALUES) { tex[0] = pixel; }
        let staging = upload(host, &pixels)?;
        let setup = host.new_list()?;
        // SAFETY: all descriptors, resources and shaders survive recording and setup execution.
        unsafe {
            let draw_root = host.device.CreateRootSignature(0, &vertex)?;
            let mut formats = [DXGI_FORMAT(0); 8];
            formats[0] = DXGI_FORMAT_R32_UINT;
            let make_pso = |bytecode_ps| host.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(std::mem::transmute_copy(&draw_root))), VS: bytecode(&vertex), PS: bytecode_ps,
                BlendState: D3D12_BLEND_DESC { RenderTarget: [D3D12_RENDER_TARGET_BLEND_DESC {
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8, ..Default::default()
                }; 8], ..Default::default() },
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(), ..Default::default() },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC { DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default() },
                SampleMask: u32::MAX, PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, NumRenderTargets: 1,
                RTVFormats: formats, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
            });
            let draw_psos = [make_pso(bytecode(&pixel))?, make_pso(bytecode(&pixel_second))?];
            let elements = [D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: 0, DestOffsetIn32BitValues: 0, Num32BitValuesToSet: 2,
                } },
            }, D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, ..Default::default() }];
            let mut signature = None;
            host.device.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: PACKET_BYTES, NumArgumentDescs: 2,
                pArgumentDescs: elements.as_ptr(), NodeMask: 0 }, &draw_root, &mut signature)?;
            let views: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: SLOTS, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let rtv_heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
            })?;
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            host.device.CreateRenderTargetView(&target, None, rtv);
            let mut textures = Vec::new();
            let first = views.GetCPUDescriptorHandleForHeapStart().ptr;
            let stride = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            for slot in 0..SLOTS {
                let tex = texture(host, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
                setup.list.CopyTextureRegion(&subresource(&tex), 0, 0, 0, &footprint(&staging, 1, u64::from(slot) * 512), None);
                state(&setup, &tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                host.device.CreateShaderResourceView(&tex, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + slot as usize * stride });
                textures.push(tex);
            }
            setup.changed_something();
            setup.close();
            host.execute(&[&setup]);
            Ok(Self { host, produce, admit, split_prefix, draw_root, draw_psos, signature: signature.context("epoch command signature")?, spans,
                views, _textures: textures, _rtv_heap: rtv_heap, rtv, target })
        }
    }

    fn bind_draw(&self, list: &HostList) {
        // SAFETY: these resources and descriptors are sealed for the entire replay.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.list.SetGraphicsRootSignature(&self.draw_root);
            list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            list.list.RSSetViewports(&[D3D12_VIEWPORT { Width: WIDTH as f32, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            list.list.RSSetScissorRects(&[RECT { right: WIDTH as i32, bottom: 1, ..Default::default() }]);
            list.list.OMSetRenderTargets(1, Some(&self.rtv), false, None);
        }
    }

    fn produce_requests(&self, list: &HostList, seeds: &ID3D12Resource, requests: &ID3D12Resource, after: D3D12_RESOURCE_STATES) {
        self.produce.bind(list);
        state(list, requests, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // SAFETY: both buffers cover one complete request per lane.
        unsafe {
            list.list.SetComputeRootShaderResourceView(0, seeds.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(1, requests.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.list.ClearRenderTargetView(self.rtv, &[0.0; 4], None);
        }
        state(list, requests, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, after);
    }

    fn record_target_readback(&self, list: &HostList, back: &crate::texback::ReadBack) {
        state(list, &self.target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: the texture row fits the readback footprint at byte zero.
        unsafe { list.list.CopyTextureRegion(&footprint(back.resource(), WIDTH, back.offset()), 0, 0, 0, &subresource(&self.target), None); }
        state(list, &self.target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }

    fn batched(&self, seeds: &ID3D12Resource, views: &ID3D12Resource) -> Result<Outcome> {
        let start = Instant::now();
        let submissions = crate::host::submissions().0;
        let list = self.host.new_list()?;
        let buffer = |bytes| self.host.uav_buffer_now(bytes).context("epoch scratch");
        let requests = buffer(16 * u64::from(DRAWS))?;
        let packets = buffer(u64::from(PACKET_BYTES * DRAWS))?;
        let count = buffer(4)?;
        let span_counts = buffer(4 * SPANS.len() as u64)?;
        let failures = buffer(STATUS_BYTES)?;
        let initial_count = upload(self.host, &[DRAWS])?;
        let back = self.host.read_back(TARGET_PITCH + STATUS_BYTES + 4).context("epoch result")?;
        self.produce_requests(&list, seeds, &requests, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        state(&list, &count, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: count is a four-byte DEFAULT buffer and the upload holds one DWORD.
        unsafe { list.list.CopyBufferRegion(&count, 0, &initial_count, 0, 4); }
        state(&list, &count, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for buffer in [&packets, &failures] { state(&list, buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); }
        self.admit.bind(&list);
        // SAFETY: the validator bounds both table lookup and native slot. Only
        // packet rows before the first error are consumed by ExecuteIndirect.
        unsafe {
            list.list.SetComputeRootShaderResourceView(0, requests.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, views.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(2, packets.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(3, count.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(4, failures.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstants(5, 2, [SLOTS; 2].as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
        }
        state(&list, &count, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        state(&list, &span_counts, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        self.split_prefix.bind(&list);
        // SAFETY: the barrier orders the atomic first-error reduction before
        // computing the span counts. A failure gates every later graphics span.
        unsafe {
            list.list.SetComputeRootShaderResourceView(0, count.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, self.spans.GetGPUVirtualAddress());
            list.list.SetComputeRootUnorderedAccessView(2, span_counts.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(3, SPANS.len() as u32, 0);
            list.list.Dispatch((SPANS.len() as u32).div_ceil(32), 1, 1);
        }
        for buffer in [&packets, &span_counts] {
            state(&list, buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        }
        self.bind_draw(&list);
        // SAFETY: both DEFAULT buffers are in INDIRECT_ARGUMENT, and their
        // write scopes finished before the processor consumes their contents.
        unsafe {
            for (span, [first, count, pso]) in SPANS.into_iter().enumerate() {
                list.list.SetPipelineState(&self.draw_psos[pso as usize]);
                list.list.ExecuteIndirect(&self.signature, count, &packets, u64::from(first * PACKET_BYTES),
                    &span_counts, span as u64 * 4);
            }
        }
        self.record_target_readback(&list, &back);
        state(&list, &count, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        state(&list, &failures, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: the target, failure array and count have disjoint readback ranges.
        unsafe {
            list.list.CopyBufferRegion(back.resource(), back.offset() + TARGET_PITCH, &failures, 0, STATUS_BYTES);
            list.list.CopyBufferRegion(back.resource(), back.offset() + TARGET_PITCH + STATUS_BYTES, &count, 0, 4);
        }
        self.complete(&list);
        let [prefix] = read_words(&back, TARGET_PITCH + STATUS_BYTES);
        ensure!(prefix <= DRAWS);
        let failure = if prefix < DRAWS { read_words::<1>(&back, TARGET_PITCH + 4 * u64::from(prefix))[0] } else { 0 };
        Ok(Outcome { image: read_words(&back, 0), prefix, failure, submitted: crate::host::submissions().0 - submissions,
            readbacks: 1, elapsed: start.elapsed() })
    }

    fn serial(&self, seeds: &ID3D12Resource, views: &[[u32; 4]; SLOTS as usize]) -> Result<Outcome> {
        let start = Instant::now();
        let submissions = crate::host::submissions().0;
        let requests = self.host.uav_buffer_now(16 * u64::from(DRAWS)).context("epoch requests")?;
        let produce = self.host.new_list()?;
        self.produce_requests(&produce, seeds, &requests, D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.complete(&produce);
        let back = self.host.read_back(16).context("serial request")?;
        let mut prefix = 0;
        let mut failure = 0;
        let mut readbacks = 0;
        for ordinal in 0..DRAWS {
            let observe = self.host.new_list()?;
            // SAFETY: the completed producer left the requested row in COPY_SOURCE.
            unsafe { observe.list.CopyBufferRegion(back.resource(), back.offset(), &requests, u64::from(ordinal) * 16, 16); }
            self.complete(&observe);
            readbacks += 1;
            let request = read_words(&back, 0);
            let slot = match admit_host(views, request) {
                Ok(slot) => slot,
                Err(reason) => { failure = reason; break; }
            };
            let draw = self.host.new_list()?;
            let packet = upload(self.host, &[ordinal, slot, 2, 1, 0, 0])?;
            self.bind_draw(&draw);
            // SAFETY: GENERIC_READ includes indirect arguments. This packet
            // has the identical signature and resource index as the GPU packet.
            unsafe {
                draw.list.SetPipelineState(&self.draw_psos[pipeline_of(ordinal)]);
                draw.list.ExecuteIndirect(&self.signature, 1, &packet, 0, None::<&ID3D12Resource>, 0);
            }
            self.complete(&draw);
            prefix += 1;
        }
        let output = self.host.new_list()?;
        let back = self.host.read_back(TARGET_PITCH).context("serial output")?;
        self.record_target_readback(&output, &back);
        self.complete(&output);
        Ok(Outcome { image: read_words(&back, 0), prefix, failure, submitted: crate::host::submissions().0 - submissions,
            readbacks: readbacks + 1, elapsed: start.elapsed() })
    }

    fn complete(&self, list: &HostList) {
        list.changed_something();
        list.close();
        self.host.execute(&[list]);
    }
}

fn pipeline_of(ordinal: u32) -> usize {
    SPANS.iter().find_map(|&[first, count, pso]| (first..first + count).contains(&ordinal).then_some(pso as usize))
        .expect("the test Draw belongs to a graphics span")
}

fn admit_host(views: &[[u32; 4]], [logical, descriptor, backing, kind]: [u32; 4]) -> Result<u32, u32> {
    let &[slot, version, generation, format] = views.get(logical as usize).ok_or(1u32)?;
    if version != descriptor { return Err(2) }
    if generation != backing { return Err(3) }
    if format != 1 || kind != 1 { return Err(4) }
    if slot >= SLOTS { return Err(5) }
    Ok(slot)
}

fn read_words<const N: usize>(back: &crate::texback::ReadBack, offset: u64) -> [u32; N] {
    // SAFETY: the fixture calls this after its fence with a sized, initialized range.
    unsafe { back.data().add(offset as usize).cast::<[u32; N]>().read_unaligned() }
}

struct Outcome {
    image: [u32; WIDTH as usize],
    prefix: u32,
    failure: u32,
    submitted: u64,
    readbacks: u32,
    elapsed: Duration,
}

#[test]
#[ignore = "requires RTX or WARP with SM 6.6 and a D3D12 debug layer"]
fn gpu_descriptor_epoch_replays_the_same_draws_and_stops_at_the_first_invalid_binding() -> Result<()> {
    let host = crate::host::host().context("native Direct D3D12 host")?;
    let (adapter, _) = host.adapter_name().context("selected adapter")?;
    let rig = Rig::new(host)?;
    for (cause, first) in [(0u32, 64usize), (1, 17), (2, 17), (3, 17), (4, 17), (5, 17), (1, 0), (3, 40)] {
        let mut views = VIEWS;
        let logical = |id| (3 + 7 * id) & 3;
        let mut seeds: Vec<_> = (0..DRAWS).map(|id| {
            let [_, generation, backing, kind] = VIEWS[logical(id) as usize];
            [3, generation, backing, kind]
        }).collect();
        match cause {
            1 => seeds[first][0] = u32::MAX,
            2 => seeds[first][1] += 1,
            3 => seeds[first][2] += 1,
            4 => seeds[first][3] += 1,
            // A corrupted sealed admission table must stop before its first use.
            5 => views[logical(first as u32) as usize][0] = SLOTS,
            _ => {}
        }
        let first = if cause == 5 { (0..4).find(|&index| logical(index) == logical(first as u32)).unwrap() } else { first as u32 };
        if first + 1 < DRAWS { seeds[first as usize + 1][0] = u32::MAX; }
        let immutable_table = upload(host, &views)?;
        let seeds = upload(host, &seeds)?;
        // Alternate the first arm between cases. Each run clears its target
        // and creates fresh stream storage for the same GPU producer inputs.
        let (serial, batched) = if cause.is_multiple_of(2) {
            (rig.serial(&seeds, &views)?, rig.batched(&seeds, &immutable_table)?)
        } else {
            let batched = rig.batched(&seeds, &immutable_table)?;
            (rig.serial(&seeds, &views)?, batched)
        };
        let value = |ordinal| {
            let bias = if pipeline_of(ordinal) == 1 { 1000 } else { 0 };
            TEXTURE_VALUES[VIEWS[logical(ordinal) as usize][0] as usize] + bias
        };
        let mut expected = std::array::from_fn(|id| if (id as u32) < first { value(id as u32) } else { 0 });
        if first != 0 { expected[DRAWS as usize] = value(first - 1); }
        ensure!(serial.image == expected && batched.image == expected, "incorrect selected or suppressed texture for {cause}");
        ensure!((serial.prefix, serial.failure) == (first, cause) && (batched.prefix, batched.failure) == (first, cause));
        ensure!(batched.submitted == 1 && serial.submitted == 2 + u64::from(2 * first + u32::from(cause != 0)));
        eprintln!("{adapter} Thin={} cause={cause} valid_draws={first} serial_submits={} gpu_submits={} serial_readbacks={} gpu_readbacks={} serial_us={} gpu_us={}",
            crate::list::thin::on(), serial.submitted, batched.submitted, serial.readbacks, batched.readbacks,
            serial.elapsed.as_micros(), batched.elapsed.as_micros());
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}
