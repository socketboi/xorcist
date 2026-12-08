//! Sample-preserving transfer between a native D32S8 DSV and expanded
//! Gen9 Z-X sample planes. The host's HTile is managed by its driver.
//! These transfers never read or write the guest HTile plane.

use super::{HostList, Pipeline};
use crate::resource::MappedTexturePlane;
use std::{ops::Range, sync::{Arc, OnceLock}};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
    DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, DXGI_SAMPLE_DESC,
};
use windows::core::{Error, Result};

const SOURCE: &str = include_str!("msaa.hlsl");

fn sample_stores(layout: &victory_formats::texture::Layout) -> Arc<[Range<u64>]> {
    let shape = &layout.mips[0];
    let [bw, bh, _] = layout.block;
    let bytes = u64::from(layout.desc.element_bytes * layout.desc.samples);
    let mut runs: Vec<Range<u64>> = Vec::new();
    let mut edge = Vec::new();
    let mut append = |range: Range<u64>| {
        if let Some(last) = runs.last_mut().filter(|last| last.end == range.start) {
            last.end = range.end;
        } else {
            runs.push(range);
        }
    };
    for row in 0..shape.height.div_ceil(bh) {
        let y = row * bh;
        for column in 0..shape.width.div_ceil(bw) {
            let x = column * bw;
            if shape.width - x >= bw && shape.height - y >= bh {
                // Every byte of a complete macro block belongs to some
                // sample, regardless of the within-block XOR.
                let block = u64::from(row) * u64::from(shape.pitch / bw) + u64::from(column);
                let start = shape.offset + block * layout.alignment;
                append(start..start + layout.alignment);
                continue;
            }
            for py in y..(y + bh).min(shape.height) {
                for px in x..(x + bw).min(shape.width) {
                    edge.push(layout.sample_offset(0, px, py, 0, 0).expect("configured MSAA layout"));
                }
            }
            edge.sort_unstable();
            for start in edge.drain(..) {
                append(start..start + bytes);
            }
        }
    }
    runs.into()
}

pub(crate) fn supported(device: &ID3D12Device, samples: u32) -> bool {
    let mut quality = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, SampleCount: samples, ..Default::default()
    };
    // SAFETY: the output structure matches the selected feature query.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, (&raw mut quality).cast(),
            std::mem::size_of_val(&quality) as u32).is_ok()
        && quality.NumQualityLevels > 0
    }
}

struct Seed {
    root: ID3D12RootSignature,
    /// Zero for a depth or stencil export draw, otherwise the stencil bit to invert.
    draws: Vec<(u8, ID3D12PipelineState)>,
    clear_stencil: bool,
}

fn make_seed(device: &ID3D12Device, samples: u32, planes: u32) -> Result<Seed> {
    let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the output structure matches the selected feature query.
    let stencil_export = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut caps).cast(),
            std::mem::size_of_val(&caps) as u32).is_ok()
        && caps.PSSpecifiedStencilRefSupported.as_bool()
    };
    let source = format!("#define IMPORT_SAMPLES\n{SOURCE}");
    let vs = crate::hlsl::dxc_compile_for("MSAA depth seed", &source, "vertex", "vs_6_0")?;
    // SAFETY: the vertex shader carries the import root signature.
    let root = unsafe { device.CreateRootSignature(0, &vs)? };
    let mut draws = Vec::new();
    let clear_stencil = planes & 2 != 0 && !stencil_export;
    if planes & 2 != 0 && stencil_export {
        let ps = crate::hlsl::dxc_compile_for("MSAA depth and stencil seed", &source, "seed", "ps_6_0")?;
        draws.push((0, seed_pso(device, &root, &vs, &ps, samples, planes, 0)?));
    } else {
        if planes & 1 != 0 {
            let ps = crate::hlsl::dxc_compile_for("MSAA depth seed", &source, "seed_depth", "ps_6_0")?;
            draws.push((0, seed_pso(device, &root, &vs, &ps, samples, 1, 0)?));
        }
        if clear_stencil {
            let ps = crate::hlsl::dxc_compile_for("MSAA stencil bit seed", &source, "seed_stencil_bit", "ps_6_0")?;
            for bit in 0..8 {
                let mask = 1 << bit;
                draws.push((mask, seed_pso(device, &root, &vs, &ps, samples, 2, mask)?));
            }
        }
    }
    Ok(Seed { root, draws, clear_stencil })
}

fn seed_pso(device: &ID3D12Device, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8],
            samples: u32, planes: u32, bit: u8) -> Result<ID3D12PipelineState> {
    let stencil = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: if bit == 0 { D3D12_STENCIL_OP_REPLACE } else { D3D12_STENCIL_OP_INVERT },
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    // SAFETY: shader bytecode and the root remain live for pipeline creation.
    unsafe {
        device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(), MultisampleEnable: true.into(), ..Default::default()
            },
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: (planes & 1 != 0).into(),
                DepthWriteMask: if planes & 1 != 0 { D3D12_DEPTH_WRITE_MASK_ALL } else { D3D12_DEPTH_WRITE_MASK_ZERO },
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                StencilEnable: (planes & 2 != 0).into(), StencilReadMask: u8::MAX,
                StencilWriteMask: if bit == 0 { u8::MAX } else { bit },
                FrontFace: stencil, BackFace: stencil,
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        })
    }
}

fn make_publish(device: &ID3D12Device, samples: u32) -> Result<Pipeline> {
    let source = format!("#define SAMPLES {samples}\n{SOURCE}");
    let cs = crate::hlsl::dxc_compile_for("MSAA depth publication", &source, "publish", "cs_6_0")?;
    // SAFETY: the shader carries its root signature and lives through creation.
    unsafe {
        let root = device.CreateRootSignature(0, &cs)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

struct Plan<'a> {
    buffers: [&'a ID3D12Resource; 2],
    addresses: [u64; 2],
    constants: [u32; 9],
    equations: ID3D12Resource,
}

fn plan<'a>(host: &super::super::Host, planes: &'a [MappedTexturePlane], selected: u32) -> Result<Plan<'a>> {
    let [depth, stencil] = planes else { return Err(Error::from_hresult(E_INVALIDARG)) };
    let invalid = || Error::from_hresult(E_INVALIDARG);
    let constants = [
        depth.layout.desc.width, depth.layout.desc.height,
        depth.layout.block[0], depth.layout.block[1], depth.layout.mips[0].pitch / depth.layout.block[0],
        stencil.layout.block[0], stencil.layout.block[1], stencil.layout.mips[0].pitch / stencil.layout.block[0],
        selected,
    ];
    let mut equations = [[0u32; 2]; 32];
    for (plane, rows) in planes.iter().zip(equations.chunks_exact_mut(16)) {
        let equation = plane.layout.multisample_equation().ok_or_else(invalid)?;
        for (row, &[x, y, _]) in rows.iter_mut().zip(equation) {
            *row = [x.into(), y.into()];
        }
    }
    let buffers = [depth.source.target.buffer().ok_or_else(invalid)?, stencil.source.target.buffer().ok_or_else(invalid)?];
    let bytes = std::mem::size_of_val(&equations);
    let (metadata, destination) = host.upload_buffer(bytes as u64).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    // SAFETY: the upload owns exactly this metadata span; the buffers are live.
    let addresses = unsafe {
        std::ptr::copy_nonoverlapping(equations.as_ptr().cast::<u8>(), destination, bytes);
        [buffers[0].GetGPUVirtualAddress() + depth.source.offset, buffers[1].GetGPUVirtualAddress() + stencil.source.offset]
    };
    Ok(Plan { buffers, addresses, constants, equations: metadata })
}

/// Record the conversion on the list that owns both the plane accesses and
/// the render target. The caller restores any guest graphics bindings.
pub(super) fn seed(list: &HostList, host: &super::super::Host, planes: &[MappedTexturePlane],
                   target: &ID3D12Resource, selected: u32) -> Result<()> {
    static PIPELINES: [[OnceLock<Result<Seed>>; 3]; 3] = [const { [const { OnceLock::new() }; 3] }; 3];
    let samples = planes[0].layout.desc.samples;
    let class = (samples.trailing_zeros() - 1) as usize;
    let seed = PIPELINES[class][(selected - 1) as usize].get_or_init(|| make_seed(&host.device, samples, selected))
        .as_ref().map_err(Clone::clone)?;
    let plan = plan(host, planes, selected)?;
    let enhanced = list.list7().ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    let dsv = host.dsv(target, Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS,
        ..Default::default()
    }));
    let [width, height] = [plan.constants[0], plan.constants[1]];
    let scope = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    let access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    // SAFETY: Direct list, live DSV in DEPTH_WRITE, declared plane buffers.
    unsafe {
        crate::list::native_buffer_access(enhanced, plan.buffers[0], scope, access, false);
        if plan.buffers[0] != plan.buffers[1] {
            crate::list::native_buffer_access(enhanced, plan.buffers[1], scope, access, false);
        }
        list.list.SetGraphicsRootSignature(&seed.root);
        list.list.SetGraphicsRoot32BitConstants(0, 9, plan.constants.as_ptr().cast(), 0);
        list.list.SetGraphicsRootShaderResourceView(1, plan.addresses[0]);
        list.list.SetGraphicsRootShaderResourceView(2, plan.addresses[1]);
        list.list.SetGraphicsRootShaderResourceView(3, plan.equations.GetGPUVirtualAddress());
        list.list.OMSetRenderTargets(0, None, false, Some(&dsv));
        list.list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default()
        }]);
        list.list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 }]);
        list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        // The fixed-function path starts at zero and inverts only one bit
        // per surviving sample. It leaves the guest's stencil reference alone.
        if seed.clear_stencil {
            list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_STENCIL, 0.0, 0, None);
        }
        for (bit, pso) in &seed.draws {
            list.list.SetPipelineState(pso);
            list.list.SetGraphicsRoot32BitConstant(0, u32::from(*bit), 9);
            list.list.DrawInstanced(3, 1, 0, 0);
        }
        list.list.OMSetRenderTargets(0, None, false, None);
        crate::list::native_buffer_access(enhanced, plan.buffers[0], scope, access, true);
        if plan.buffers[0] != plan.buffers[1] {
            crate::list::native_buffer_access(enhanced, plan.buffers[1], scope, access, true);
        }
    }
    for (_, plane) in planes.iter().enumerate().filter(|(index, _)| selected & (1 << index) != 0) {
        list.defer_native_read(plane.source.clone());
    }
    list.keep(target);
    list.keep(&plan.equations);
    list.note_msaa_depth_transfer();
    Ok(())
}

/// Publish selected planes while retaining the other plane and all padding.
pub(super) fn publish(list: &HostList, host: &super::super::Host, planes: &[MappedTexturePlane],
                      source: &ID3D12Resource, selected: u32) -> Result<()> {
    static PIPELINES: [OnceLock<Result<Pipeline>>; 3] = [const { OnceLock::new() }; 3];
    let samples = planes[0].layout.desc.samples;
    let class = (samples.trailing_zeros() - 1) as usize;
    let (root, pso) = PIPELINES[class].get_or_init(|| make_publish(&host.device, samples)).as_ref().map_err(Clone::clone)?;
    let plan = plan(host, planes, selected)?;
    let enhanced = list.list7().ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    let heap: ID3D12DescriptorHeap;
    // SAFETY: Direct list, live depth resource in NON_PIXEL_SHADER_RESOURCE,
    // two immutable native views, and retained UAV-capable plane buffers.
    unsafe {
        heap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
        })?;
        let mut handle = heap.GetCPUDescriptorHandleForHeapStart();
        let stride = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        for format in [DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT] {
            host.device.CreateShaderResourceView(source, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
            }), handle);
            handle.ptr += stride as usize;
        }
        list.list.OMSetRenderTargets(0, None, false, None);
        if planes[0].source.target.private_shadow().is_none() {
            list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(plan.buffers[0])]);
        }
        crate::list::native_buffer_access(enhanced, plan.buffers[0], scope, access, false);
        if plan.buffers[0] != plan.buffers[1] {
            if planes[1].source.target.private_shadow().is_none() {
                list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(plan.buffers[1])]);
            }
            crate::list::native_buffer_access(enhanced, plan.buffers[1], scope, access, false);
        }
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(root);
        list.list.SetPipelineState(pso);
        list.list.SetComputeRoot32BitConstants(0, 9, plan.constants.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.list.SetComputeRootShaderResourceView(2, plan.equations.GetGPUVirtualAddress());
        list.list.SetComputeRootUnorderedAccessView(3, plan.addresses[0]);
        list.list.SetComputeRootUnorderedAccessView(4, plan.addresses[1]);
        list.list.Dispatch(plan.constants[0].div_ceil(8), plan.constants[1].div_ceil(8), 1);
        crate::list::native_buffer_access(enhanced, plan.buffers[0], scope, access, true);
        if plan.buffers[0] != plan.buffers[1] {
            crate::list::native_buffer_access(enhanced, plan.buffers[1], scope, access, true);
        }
    }
    for (_, plane) in planes.iter().enumerate().filter(|(index, _)| selected & (1 << index) != 0) {
        list.defer_native_write(crate::gpu_va::GpuWrite {
            target: plane.source.target.clone(), offset: plane.source.offset, bytes: plane.source.bytes,
            stores: Some(plane.sample_stores.get_or_init(|| sample_stores(&plane.layout)).clone()), htile: None,
        });
    }
    list.keep(&heap);
    list.keep(source);
    list.keep(&plan.equations);
    list.note_msaa_depth_transfer();
    Ok(())
}
