//! Exact R8_UINT texture atomics on devices whose supported atomic view is
//! R32_UINT. The caller proves byte-valued OR operands and an exclusive UAV
//! view before it records the widening and the writeback in draw order.

use std::sync::{Arc, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_UINT};

use crate::{descriptor::host::HostHeap, host::HostList, resource::HostTexture};

const COPY: &str = r#"
cbuffer Params : register(b0) { uint readSlot; uint writeSlot; }
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=2,b0)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Texture2D<uint> source = ResourceDescriptorHeap[readSlot];
    RWTexture2D<uint> target = ResourceDescriptorHeap[writeSlot];
    uint width, height;
    target.GetDimensions(width, height);
    if (id.x < width && id.y < height) target[id.xy] = source.Load(int3(id.xy, 0));
}
"#;

pub(crate) fn needs_widening(format: u32) -> bool {
    if format != DXGI_FORMAT_R8_UINT.0 as u32 { return false }
    static REQUIRED: OnceLock<bool> = OnceLock::new();
    *REQUIRED.get_or_init(|| !crate::descriptor::host::buffer_format_support(DXGI_FORMAT_R8_UINT)
        .Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS))
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pipeline(device: &ID3D12Device) -> Option<&'static Pipeline> {
    static COPY_PSO: OnceLock<Option<Pipeline>> = OnceLock::new();
    COPY_PSO.get_or_init(|| {
        let dxil = crate::hlsl::dxc_compile_for("unsigned texture widening and writeback", COPY, "main", "cs_6_6").ok()?;
        // SAFETY: the compiled shader has its root signature. The descriptor
        // borrows the shader and signature through synchronous creation.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &dxil).ok()?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
                ..Default::default()
            }).ok()?;
            Some(Pipeline { root, pso })
        }
    }).as_ref()
}

pub(crate) struct Copy {
    pub(crate) original: Arc<HostTexture>,
    pub(crate) atomic: Arc<HostTexture>,
    first: u32,
    groups: [u32; 2],
    pipeline: &'static Pipeline,
}

impl Copy {
    pub(crate) fn new(native_heap: &HostHeap, first: u32, original: Arc<HostTexture>, atomic: Arc<HostTexture>) -> Option<Self> {
        let device = &crate::host::host()?.device;
        use crate::descriptor::host::buffer_format_support;
        let byte = buffer_format_support(DXGI_FORMAT_R8_UINT);
        let wide = buffer_format_support(DXGI_FORMAT_R32_UINT);
        if !byte.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
            || !byte.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
            || !wide.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
            || !wide.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS)
        {
            return None;
        }
        let pipeline = pipeline(device)?;
        // SAFETY: both copies retain their native textures.
        let (small, wide) = unsafe { (original.texture.GetDesc(), atomic.texture.GetDesc()) };
        if small.Width != wide.Width || small.Height != wide.Height
            || small.Format != DXGI_FORMAT_R8_UINT || wide.Format != DXGI_FORMAT_R32_UINT
        {
            return None;
        }
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let uav = |format: DXGI_FORMAT| [format.0 as u32, D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        native_heap.snapshot_srv(first, &original.texture, &srv(small.Format));
        native_heap.snapshot_srv(first + 2, &atomic.texture, &srv(wide.Format));
        if !native_heap.retained_texture_uav_at(first + 1, &atomic.texture, &uav(wide.Format))
            || !native_heap.retained_texture_uav_at(first + 3, &original.texture, &uav(small.Format))
        {
            return None;
        }
        Some(Self { original, atomic, first,
            groups: [u32::try_from(small.Width).ok()?.div_ceil(8), small.Height.div_ceil(8)], pipeline })
    }

    pub(crate) fn record(&self, list: &HostList, widening: bool) {
        let (source, target, slot) = if widening {
            (&self.original, &self.atomic, self.first)
        } else {
            (&self.atomic, &self.original, self.first + 2)
        };
        list.leave_mesh();
        crate::list::ensure_texture_state(list, source.clone(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
        crate::list::ensure_texture_state(list, target.clone(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
        let parameters = [slot, slot + 1];
        // SAFETY: the original graphics heap remains bound. The list retains
        // the slots and both textures, and their states were ordered above.
        unsafe {
            list.list.SetPipelineState(&self.pipeline.pso);
            list.list.SetComputeRootSignature(&self.pipeline.root);
            list.list.SetComputeRoot32BitConstants(0, 2, parameters.as_ptr().cast(), 0);
            list.list.Dispatch(self.groups[0], self.groups[1], 1);
        }
        if widening {
            let barrier = crate::host::uav_barrier(&target.texture);
            // SAFETY: this orders the completed widening before guest atomics.
            unsafe { crate::barstat::rb(&list.list, &[barrier]) };
        }
        list.retain_ordered_texture(target.clone());
        list.changed_something();
    }
}
