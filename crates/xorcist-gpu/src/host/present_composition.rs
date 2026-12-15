//! Gen9 PresentX names committed swap resources (Gen9 reference tooling, PresentX
//! Remarks and Frame scheduling and presentation, Initialization). Keep
//! eligible colour resources in one NT-shareable display allocation so a
//! later presentation route can track availability of the actual resource.
//! Window composition and token scheduling are independent of this placement.

use super::*;

/// ALLOW_DISPLAY in the guest ABI is a heap flag. The Windows allocation
/// additionally needs SHARED for same-adapter D3D11 Composition import.
pub(crate) fn shared_heap(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
) -> Option<(D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS)> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.MipLevels != 1
        || desc.SampleDesc.Count != 1
        || desc.SampleDesc.Quality != 0
        || desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        || !matches!(desc.Format,
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM |
            DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R16G16B16A16_FLOAT)
    {
        return None;
    }
    let mut display = D3D12_FEATURE_DATA_DISPLAYABLE::default();
    let mut format = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: desc.Format, ..Default::default() };
    // SAFETY: both output records are paired with the feature and size required by D3D12.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_DISPLAYABLE, (&raw mut display).cast(),
            std::mem::size_of_val(&display) as u32).ok()?;
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut format).cast(),
            std::mem::size_of_val(&format) as u32).ok()?;
    }
    (display.DisplayableTexture.as_bool()
        && display.SharedResourceCompatibilityTier.0 >= D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_2.0
        && format.Support1.contains(D3D12_FORMAT_SUPPORT1_DISPLAY)).then_some((
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1,
            ..Default::default()
        },
        D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_DISPLAY,
    ))
}
