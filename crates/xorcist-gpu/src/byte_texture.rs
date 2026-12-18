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
    extent: [u64; 2],
    groups: [u32; 2],
    pipeline: &'static Pipeline,
}

pub(crate) type Scratch = ([u64; 2], Arc<HostTexture>);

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
            extent: [small.Width, u64::from(small.Height)],
            groups: [u32::try_from(small.Width).ok()?.div_ceil(8), small.Height.div_ceil(8)], pipeline })
    }

    pub(crate) fn write_back(self, list: &HostList) {
        self.record(list, false);
        list.recycle_byte_atomic_scratch(self.extent, self.atomic);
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

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    #[test]
    #[ignore = "requires a D3D12 device with Shader Model 6.6 and the Debug Layer"]
    fn ordered_byte_atomic_passes_reuse_scratch_without_leaking_texels() -> anyhow::Result<()> {
        let host = crate::host::host().context("D3D12 host")?;
        let (adapter, software) = host.adapter_name().context("D3D12 adapter")?;
        if crate::asked_for!("XORCIST_D3D12_WARP") {
            anyhow::ensure!(software, "the WARP regression selected {adapter}");
        }
        let heap = HostHeap::new(false, 16).context("view heap")?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 5, Height: 3,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
        };
        let pso = |body: &str| -> anyhow::Result<Pipeline> {
            let source = format!(r#"
cbuffer Params : register(b0) {{ uint slot; uint value; }}
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=2,b0)")]
[numthreads(1,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{{
    RWTexture2D<uint> target = ResourceDescriptorHeap[slot];
    {body}
}}
"#);
            let dxil = crate::hlsl::dxc_compile_for("byte texture scratch regression", &source, "main", "cs_6_6")?;
            // SAFETY: the blob contains the root used by the compiled shader.
            unsafe {
                let root = host.device.CreateRootSignature(0, &dxil)?;
                let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
                    ..Default::default()
                })?;
                Ok(Pipeline { root, pso })
            }
        };
        let initialize = pso("target[id.xy] = value;")?;
        let atomic = pso("InterlockedOr(target[uint2(1, 2)], value);")?;
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0;
        // SAFETY: both outputs hold one subresource's footprint.
        unsafe {
            host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
        }
        let list = host.new_list()?;
        let other_list = host.new_list()?;
        let dispatch = |pipeline: &Pipeline, slot: u32, value: u32, groups: [u32; 2]| {
            let params = [slot, value];
            // SAFETY: this test keeps the pipeline and the descriptor heap through execution.
            unsafe {
                list.list.SetPipelineState(&pipeline.pso);
                list.list.SetComputeRootSignature(&pipeline.root);
                list.list.SetComputeRoot32BitConstants(0, 2, params.as_ptr().cast(), 0);
                list.list.Dispatch(groups[0], groups[1], 1);
            }
        };
        // SAFETY: the shader-visible heap covers all descriptor references below.
        unsafe { list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]); }
        let mut first_serial = None;
        let mut checks = Vec::new();
        for (pass, (value, mask)) in [(0x21, 0x84), (0x4a, 0x11), (0x02, 0x40)].into_iter().enumerate() {
            if pass == 2 {
                let (extent, texture) = list.park_byte_atomic_scratch().context("spare after writeback")?;
                list.close();
                assert!(list.take_byte_atomic_scratch(extent).is_none());
                host.execute_sync_internal(&list);
                list.reset();
                // SAFETY: this subsequent recording retains the same heap.
                unsafe { list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]); }
                list.recycle_byte_atomic_scratch(extent, texture);
            }
            let mut original = None;
            // SAFETY: a valid single-sample, single-mip texture description.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut original,
                )?;
            }
            let original = Arc::new(HostTexture::committed_fixture(original.context("R8_UINT texture")?, 0));
            let wide = crate::resource::widened_byte_texture(&list, &original).context("R32_UINT scratch")?;
            assert_eq!(wide.serial, *first_serial.get_or_insert(wide.serial));
            let first = heap.dynamic_table(4).context("copy descriptors")?;
            let copy = Copy::new(&heap, first, original.clone(), wide).context("byte copy")?;
            assert!(list.take_byte_atomic_scratch([5, 3]).is_none());
            crate::list::ensure_texture_state(&list, original.clone(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
            dispatch(&initialize, first + 3, value, [5, 3]);
            copy.record(&list, true);
            dispatch(&atomic, first + 1, mask, [1, 1]);
            copy.write_back(&list);
            assert!(other_list.take_byte_atomic_scratch([5, 3]).is_none());
            crate::list::ensure_texture_state(&list, original.clone(), D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            let read = host.read_back(bytes).context("byte texture readback")?;
            let src = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: this layout borrows the texture retained by the list.
                pResource: unsafe { std::mem::transmute_copy(&original.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: this layout borrows the readback retained in checks.
                pResource: unsafe { std::mem::transmute_copy(read.resource()) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: the list retains the ordered texture and checks holds the readback through the fence.
            unsafe { list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None); }
            checks.push((read, value as u8, mask as u8));
        }
        list.close();
        assert!(list.take_byte_atomic_scratch([5, 3]).is_none());
        host.execute_sync_internal(&list);
        for (read, value, mask) in checks {
            for y in 0..3 {
                for x in 0..5 {
                    let offset = y * footprint.Footprint.RowPitch as usize + x;
                    // SAFETY: the completed readback covers the entire footprint.
                    let actual = unsafe { read.data().add(offset).read() };
                    assert_eq!(actual, if (x, y) == (1, 2) { value | mask } else { value });
                }
            }
        }
        anyhow::ensure!(host.log_messages().is_none(), "D3D12 Debug Layer reported messages");
        eprintln!("{adapter}: three R8_UINT textures matched using one R32_UINT scratch across two submissions");
        Ok(())
    }
}
