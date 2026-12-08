use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

pub(super) fn tier(device: &ID3D12Device) -> i32 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
    // SAFETY: the query writes one Options6 structure.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS6,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    }
    .map_or(0, |()| options.VariableShadingRateTier.0)
}

pub(super) fn apply(
    list: &ID3D12GraphicsCommandList,
    tier: i32,
    rate: u32,
) -> Result<(), &'static str> {
    if tier == D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED.0 {
        return if rate == 0 {
            Ok(())
        } else {
            Err("native VRS Tier 1 is required")
        };
    }
    let list = list
        .cast::<ID3D12GraphicsCommandList5>()
        .map_err(|_| "native graphics command list 5 is required")?;
    // SAFETY: an open direct list, a validated basic rate, and the default
    // two pass-through combiners (unused on Tier 1, defined on Tier 2).
    unsafe { list.RSSetShadingRate(D3D12_SHADING_RATE(rate as i32), None) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::{List, boxed, host_list_held, shading_rate};
    use crate::object::{This, slot};
    use windows::Win32::Foundation::{CloseHandle, RECT, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UINT, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    const SHADER: &str = r#"
#define RS "RootFlags(0)"
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
}
[RootSignature(RS)]
uint4 ps(uint rate : SV_ShadingRate) : SV_Target {
    return uint4(rate, 17, 29, 255);
}
"#;

    #[test]
    fn hardware_shading_rate_reaches_pixels_and_survives_a_segment_cut() {
        let Some(host) = crate::host::host() else {
            assert!(
                std::env::var_os("VICTORY_REQUIRE_TEST_VRS").is_none(),
                "native adapter required"
            );
            return;
        };
        let native_tier = tier(&host.device);
        if native_tier < D3D12_VARIABLE_SHADING_RATE_TIER_2.0 {
            assert!(
                std::env::var_os("VICTORY_REQUIRE_TEST_VRS").is_none(),
                "Tier 2 required for SV_ShadingRate readback"
            );
            return;
        }
        if let Some((adapter, _)) = host.adapter_name() {
            eprintln!("VRS hardware adapter {adapter}, tier {native_tier}");
        }
        let vs = crate::hlsl::dxc_compile_for("native VRS test", SHADER, "vs", "vs_6_4").unwrap();
        let ps = crate::hlsl::dxc_compile_for("native VRS test", SHADER, "ps", "ps_6_4").unwrap();
        let bytecode = |bytes: &Vec<u8>| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let guest = boxed(0, std::ptr::null(), false);
        let this: This = std::ptr::from_ref::<List>(&guest).cast();
        let first = host_list_held(this).unwrap();
        let last = host.new_list().unwrap();
        let device = &host.device;
        let mut target: Option<ID3D12Resource> = None;
        let readback = host.read_back(16 * 256).unwrap();
        let format = DXGI_FORMAT_R8G8B8A8_UINT;
        // SAFETY: all native resources and borrowed descriptors are alive until the
        // fence completes. The footprint describes a 64x16 RGBA texture.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).unwrap();
            let sample = DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            };
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: bytecode(&vs),
                PS: bytecode(&ps),
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleMask: u32::MAX,
                SampleDesc: sample,
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = format;
            pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 15;
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).unwrap();
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 64,
                        Height: 16,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: sample,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut target,
                )
                .unwrap();
            let target = target.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);
            let bind = |list: &ID3D12GraphicsCommandList| {
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pso);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: 64.0,
                    Height: 16.0,
                    MaxDepth: 1.0,
                    ..Default::default()
                }]);
            };
            let draw = |list: &ID3D12GraphicsCommandList, band: i32| {
                list.RSSetScissorRects(&[RECT {
                    left: band * 16,
                    right: (band + 1) * 16,
                    top: 0,
                    bottom: 16,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            };
            bind(&first.list);
            let offset = if crate::device::newer() { 0x3f0 } else { 0x3e0 };
            let set: extern "system" fn(This, u32, *const [u32; 2]) = slot(this, offset);
            assert_eq!(set as *const (), shading_rate as *const ());
            for (band, rate) in [0, 1, 4].into_iter().enumerate() {
                set(this, rate, std::ptr::null());
                draw(&first.list, band as i32);
            }
            // State recorded through the guest ABI is reapplied to a fresh native list.
            set(this, 5, &[0, 0]);
            guest.state.lock().unwrap().replay(&last);
            bind(&last.list);
            draw(&last.list, 3);
            last.list.ResourceBarrier(&[crate::host::transition(
                &target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                ..Default::default()
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(readback.resource()),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: 64,
                            Height: 16,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            last.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            first.close();
            last.close();
            let commands = [
                Some(first.list.cast().unwrap()),
                Some(last.list.cast().unwrap()),
            ];
            host.queue().ExecuteCommandLists(&commands);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ready = CreateEventW(None, false, false, None).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ready).unwrap();
            let waited = WaitForSingleObject(ready, 10_000);
            CloseHandle(ready).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            device.GetDeviceRemovedReason().unwrap();
            let pixels = std::slice::from_raw_parts(readback.data().cast::<[u8; 4]>(), 64 * 16);
            for (index, &pixel) in pixels.iter().enumerate() {
                let expected = [0, 1, 4, 5][index % 64 / 16];
                assert_eq!(pixel, [expected, 17, 29, 255], "pixel {index}");
            }
        }
        readback.recycle();
    }
}
