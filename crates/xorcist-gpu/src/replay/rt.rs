//! Resource-addressed subset of native DXR used by the frame recorder.
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN};

pub(super) const AS_STATE: i32 = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0;
pub(super) const ALIGNMENT: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;
pub(super) const CURRENT_SIZE: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE;

impl super::wire::Slot {
    // The address is in the SRV union. The first eight bytes contain
    // format and dimension, unlike BufferLocation in a CBV.
    pub(super) fn as_location(&self) -> Option<u64> {
        let union = std::mem::offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous);
        let dimension = i32::from_le_bytes(self.desc[4..8].try_into().ok()?);
        if self.kind != super::wire::slot::SRV || self.described == 0
            || dimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0
        {
            return None;
        }
        Some(u64::from_le_bytes(self.desc[union..union + 8].try_into().ok()?))
    }

    pub(super) fn set_as_offset(&mut self, resource: u32, offset: u64) {
        let union = std::mem::offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous);
        self.res = resource;
        self.desc[union..union + 8].copy_from_slice(&offset.to_le_bytes());
    }
}

pub(super) fn vertex_bytes(count: u32, stride: u64) -> Option<u64> {
    if count < 3 || !count.is_multiple_of(3) || stride < 12 || !stride.is_multiple_of(4) {
        return None;
    }
    u64::from(count - 1).checked_mul(stride)?.checked_add(12)
}

pub(super) fn supported_flags(build: i32, geometry: i32) -> bool {
    const BUILD: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY.0;
    const GEOMETRY: i32 = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0
        | D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0;
    build & !BUILD == 0 && geometry & !GEOMETRY == 0
}

pub(super) fn geometry(
    vertices: u64,
    count: u32,
    stride: u64,
    flags: i32,
) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                VertexCount: count,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: vertices,
                    StrideInBytes: stride,
                },
                ..Default::default()
            },
        },
    }
}

pub(super) fn inputs(
    geometry: &D3D12_RAYTRACING_GEOMETRY_DESC,
    flags: i32,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geometry,
        },
    }
}
