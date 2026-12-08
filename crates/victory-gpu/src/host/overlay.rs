//! A box of ours drawn see-through over the picture: the stats panel with
//! `VICTORY_PANEL_SEE` (25, 50 or 75: how much of the picture shows through its
//! background). Its text stays solid. Without this the box is copied over the
//! picture as it is (`CopyTextureRegion`), which cannot blend.
//!
//! The box is painted on the CPU as 8-bit RGBA (sRGB), its alpha 255 where
//! there is text and 0 for the background, into a buffer in the card's
//! memory; one triangle over the box's rectangle reads its pixel from that
//! buffer and blends it over the back buffer.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Foundation::RECT;
use windows::core::s;

use super::{Host, HostList, transition};

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0)"
cbuffer Set : register(b0) { uint left; uint top; uint pitch; uint linear_light; float solid; uint s0; uint s1; uint s2; };
ByteAddressBuffer picture : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target {
    uint2 p = uint2(at.xy) - uint2(left, top);
    uint word = picture.Load(p.y * pitch + p.x * 4);
    float4 c = float4(word & 255, (word >> 8) & 255, (word >> 16) & 255, word >> 24) / 255.0;
    if (linear_light != 0) {
        float3 lo = c.rgb / 12.92;
        float3 hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        c.rgb = lerp(hi, lo, step(c.rgb, 0.04045));
    }
    return float4(c.rgb, c.a > 0.5 ? 1.0 : solid);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    ps: Vec<u8>,
    /// One pipeline for each back buffer format met.
    made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let made = || -> windows::core::Result<Pass> {
            let vs = super::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
            let ps = super::compile(SOURCE, s!("shade"), s!("ps_5_1"))?;
            // SAFETY: the root signature is inside the pixel shader.
            let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
            Ok(Pass { root, vs, ps, made: Mutex::default() })
        };
        made().inspect_err(|e| tracing::warn!(error = %e, "no see-through draw for the stats panel: it is drawn solid")).ok()
    })
    .as_ref()
}

impl Pass {
    fn pipeline(&self, host: &Host, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pipeline)) = made.iter().find(|m| m.0 == format.0) {
            return pipeline.clone();
        }
        let pipeline = self
            .make(host, format)
            .inspect_err(|e| tracing::warn!(error = %e, format = format.0, "no see-through pipeline for this back buffer format"))
            .ok();
        made.push((format.0, pipeline.clone()));
        pipeline
    }

    fn make(&self, host: &Host, format: DXGI_FORMAT) -> windows::core::Result<ID3D12PipelineState> {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blend = D3D12_BLEND_DESC::default();
        // Ours over what is there by our alpha; the back buffer's alpha kept.
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0x7,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        // SAFETY: the description points at live data and never releases its pointer.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&self.vs[..]),
                PS: code(&self.ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// How much of the box's background is solid (0 to 1) for `VICTORY_PANEL_SEE`
/// (percent seen through), or none for a solid box.
pub(super) fn solid() -> Option<f32> {
    let see: f32 = std::env::var("VICTORY_PANEL_SEE").ok()?.trim().parse().ok()?;
    (see > 0.0).then(|| 1.0 - see.clamp(0.0, 100.0) / 100.0)
}

/// Whether the back buffer's format can take the draw (its values are what
/// [`super::font::encode`] writes for it).
pub(super) fn takes(format: DXGI_FORMAT) -> bool {
    [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT].contains(&format)
}

/// Records the box `picture` (RGBA8 rows of `pitch` bytes, `size` pixels,
/// readable by pixel shaders) blended over `back` (in the copy destination
/// state, as the overlays have it, and left so) at `at`, its background
/// `solid` (0 to 1). False if nothing was recorded.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    host: &Host,
    list: &HostList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    (width, height): (u32, u32),
    picture: &ID3D12Resource,
    pitch: u32,
    at: (u32, u32),
    size: (u32, u32),
    solid: f32,
) -> bool {
    if !takes(format) || at.0 >= width || at.1 >= height {
        return false;
    }
    let Some(pass) = pass(host) else { return false };
    let Some(pipeline) = pass.pipeline(host, format) else { return false };
    let rtv = host.rtv(Some(back), None);
    let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
    let words = [at.0, at.1, pitch, linear, solid.to_bits(), 0, 0, 0];
    let rect = RECT {
        left: at.0 as i32,
        top: at.1 as i32,
        right: (at.0 + size.0).min(width) as i32,
        bottom: (at.1 + size.1).min(height) as i32,
    };
    list.keep(&pipeline);
    let l = &list.list;
    // SAFETY: an open list; live resources; the pass's objects live as long
    // as the process.
    unsafe {
        crate::barstat::rb(l, &[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        l.SetGraphicsRootSignature(&pass.root);
        l.SetPipelineState(&pipeline);
        l.SetGraphicsRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
        l.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[rect]);
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        l.DrawInstanced(3, 1, 0, 0);
        crate::barstat::rb(l, &[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
    }
    true
}
