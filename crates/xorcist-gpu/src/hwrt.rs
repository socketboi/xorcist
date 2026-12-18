//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `XORCIST_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, Xorcist intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.
//!
//! Ported from Leslie-d-a's hardware RT fork 61e389e0 + 5f55bca8 (hwrt branch
//! 7fdb87fa); original by dakisback2's Linux fork ecc49d5b and 72f8316a
//! (GPL-3.0). Adapted to this tree: its descriptor views, residency books and
//! counters.
//!
//! What the card is given is made safe at each build (#3706, a device removal
//! after minutes with no command of the title's among those it stopped):
//! - compatibility index streams are copied on the card and a triangle naming a vertex at or past
//!   `VertexCount` becomes `0,0,0` (`clamp_ib`), at every build and refit,
//!   whatever the CPU could read of the title's buffer, and a geometry that
//!   cannot be given keeps its place as an inactive one, so `GeometryIndex`
//!   stays the title's (idea from mrvdkpro/Xorcist-NativeRT);
//! - mapped Gen9 R16_UINT and R32_UINT indices already have the Windows
//!   layout. The build reads the guest range directly through the ledger;
//! - decoded and Shadow float positions still use the legacy NaN and range
//!   sanitation (`copy_vb`, [`sane_position`]); native mapped float2 and
//!   float3 positions retain their original bytes and transform. A zero-stride
//!   stream expands the shared position in the same format;
//! - every build has scratch and instance memory of its own, used again only
//!   once the list that used it has run its last time ([`LeasePool`]), and a
//!   TLAS keeps the BLASes it may name until it is built again or let go
//!   (idea from akimfomin's lab fork issue #8 (TuxBox #455)).

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`xorcist-hle`'s `xboxbvh` calls them from its exports), as `descriptor.rs`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// `XORCIST_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The title's `XboxBvhBuilder` calls (`xorcist-hle`'s `xboxbvh` module, in
/// place of the title's DLL) become DXR 1.1 structures built by the host, and
/// the translator lifts the console's traversal loops to `RayQuery`
/// (`xorcist_shader::emit::hw_rt`, the same variable). Not with
/// `XORCIST_BVH_BUILDER=1`: the DLL is replaced, so its builder never runs;
/// with both set hardware ray tracing is kept and `XORCIST_BVH_BUILDER` is
/// made `0` here, at load, before anything reads it.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("XORCIST_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("XORCIST_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "XORCIST_HW_RT=1 with XORCIST_BVH_BUILDER=1: hardware ray tracing kept, the title's structure builder off"
            );
            // SAFETY: read once at load (the HLE module list), before the
            // threads that read the builder's switch run.
            unsafe { std::env::set_var("XORCIST_BVH_BUILDER", "0") };
        }
        if on && !xorcist_shader::emit::hw_rt_lift() {
            tracing::warn!(
                "XORCIST_HW_RT_LIFT=0 (diagnostic): no traversal loop lifted, shaders requiring native traversal will fail"
            );
        }
        on
    })
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default when `XORCIST_HW_RT=1`; set `XORCIST_HW_RT_REFIT=0` to
/// force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `XORCIST_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: NativeAsCopy },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeAsCopy {
    Clone,
    Compact,
}

impl NativeAsCopy {
    fn guest(mode: u32) -> Option<Self> {
        match mode {
            0 => Some(Self::Clone),
            1 => Some(Self::Compact),
            _ => None,
        }
    }

    fn native(self, source_flags: i32) -> Option<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE> {
        match self {
            Self::Clone => Some(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE),
            Self::Compact if source_flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 != 0 => {
                Some(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT)
            }
            Self::Compact => None,
        }
    }
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. the title's quant24 (16) is decoded to float3.
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
pub(crate) fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

/// Standard mapped positions follow the Gen9 triangle ABI, including packed
/// formats without a trailing alpha component. The separate compressed
/// geometry route owns its winding flags. Float2/float3 have a native-format
/// zero-stride expansion; other zero-stride formats need their own proof.
fn mapped_vertex_input(vertex_buffer: u64, vertex_format: u32, index_format: u32, vertex_stride: u64) -> Option<(DXGI_FORMAT, u64)> {
    let format = DXGI_FORMAT(vertex_format as i32);
    let stride = u64::from(vertex_stride as u32);
    (dxr_vertex_align(format).is_some()
        && (stride != 0 || matches!(format, DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R32G32B32_FLOAT))
        && matches!(DXGI_FORMAT(index_format as i32), DXGI_FORMAT_UNKNOWN | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
        && crate::gpu_va::is_mapped_domain(vertex_buffer))
        .then_some((format, stride))
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

pub(crate) fn dxr_position_bytes(fmt: DXGI_FORMAT) -> u64 {
    match fmt {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_SNORM | DXGI_FORMAT_R16G16B16A16_UNORM => 6,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_SNORM => 3,
        _ => format_bytes(fmt),
    }
}

/// Byte envelope of one BLAS input. The address identifies the guest range
/// to resolve at submission. It does not identify a physical allocation or
/// certify which content generation a build will read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GeometryRange {
    pub(crate) start: u64,
    end: u64,
}

impl GeometryRange {
    pub(crate) fn strided(start: u64, count: u64, stride: u64, element_bytes: u64) -> Option<Self> {
        if start == 0 || element_bytes == 0 {
            return None;
        }
        let last = count.checked_sub(1)?.checked_mul(stride)?;
        let end = start.checked_add(last)?.checked_add(element_bytes)?;
        Some(Self { start, end })
    }

    pub(crate) fn bytes(self) -> u64 {
        self.end - self.start
    }

    /// The compatibility `clamp_ib` shader loads a 16-bit index from its
    /// containing dword. Native DXR only needs the declared index bytes.
    fn index_words(self) -> Option<Self> {
        let start = self.start & !3;
        (start != 0).then_some(Self { start, end: self.end.checked_next_multiple_of(4)? })
    }

    fn read(self, list: &HostList) -> Option<u64> {
        crate::shadow::geometry_read(list, self.start, self.bytes())
    }
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    // Views the runtime keeps in its books alone (`XORCIST_SOFT_VIEWS`) are
    // placeholders to Windows until something touches them: make them
    // mappings of the host's before asking about the pages, as every touch
    // the fault handler does not see must (`watch::materialize`). Without
    // this nearly every the title's quant24 VB and meshlet IB read as not there
    // and the ray-tracing scene had 7 meshes instead of ~950 (nvrt-1).
    crate::watch::materialize(addr as usize, max_bytes as usize);
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    while cur < end {
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain VirtualQuery on a process VA.
        let got = unsafe { VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT {
            break;
        }
        if (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    cur.saturating_sub(addr)
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let layout = meshlet_layout(ib, icount, vertex_count)?;
    // SAFETY: the decoder reads only values in the checked sections.
    // The noncached path continues to read each referenced word directly.
    let word = |offset: usize| unsafe { ((ib as usize + offset) as *const u32).read_unaligned() };
    Some(decode_meshlet(
        ib_va,
        layout,
        |id| (word(12 + id * 16), word(16 + id * 16)),
        |t| word(layout.packed + t * 4),
        |i| unsafe { ((ib as usize + layout.vertices + i * 2) as *const u16).read_unaligned() },
        vertex_count,
        flip_winding,
        stage,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MeshletLayout {
    meshlets: u32,
    packed_triangles: u32,
    triangles: u32,
    packed: usize,
    vertices: usize,
    readable_vertices: usize,
}

impl MeshletLayout {
    fn meshlet_bytes(self) -> usize {
        // The encoded 11-bit meshlet ID cannot address more headers.
        (self.meshlets as usize).min(1 << 11) * 16
    }

    fn triangle_bytes(self) -> usize {
        self.triangles as usize * 4
    }

    fn header_matches(self, ib: u64) -> bool {
        let mut header = [0; 8];
        crate::host::read_into(ib as *const u8, &mut header)
            && meshlet_dword(&header, 0) & 0x1_FFFF == self.meshlets
            && meshlet_dword(&header, 4) == self.packed_triangles
    }
}

fn meshlet_layout(ib: u64, icount: u32, vertex_count: u32) -> Option<MeshletLayout> {
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 || !title_readable(ib, 12) {
        return None;
    }
    let mut header = [0; 8];
    if !crate::host::read_into(ib as *const u8, &mut header) {
        return None;
    }
    let meshlets = meshlet_dword(&header, 0) & 0x1_FFFF;
    let packed_triangles = meshlet_dword(&header, 4);
    let triangles = req_tris.min(packed_triangles);
    if meshlets == 0 || triangles == 0 {
        return None;
    }
    let packed = 12 + meshlets as usize * 16;
    let vertices = packed + packed_triangles as usize * 4;
    if !title_readable(ib, vertices as u64) {
        return None;
    }
    // A triangle reaches only a 17-bit base plus a 7-bit local index.
    let vi_addr = ib.checked_add(vertices as u64)?;
    let readable_vertices = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) as usize / 2;
    (readable_vertices != 0).then_some(MeshletLayout {
        meshlets, packed_triangles, triangles, packed, vertices, readable_vertices,
    })
}

fn meshlet_dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("meshlet dword"))
}

fn meshlet_vertex_indices(
    packed: u32,
    layout: MeshletLayout,
    header: impl FnOnce(usize) -> (u32, u32),
) -> Option<[usize; 3]> {
    let id = (packed >> 21) as usize;
    if id >= layout.meshlets as usize {
        return None;
    }
    let (m0, m1) = header(id);
    let base = ((m0 << 2) & 0x1_0000) | (m1 & 0xffff);
    let indices = [0, 7, 14].map(|shift| (base + ((packed >> shift) & 0x7f)) as usize);
    indices.iter().all(|&i| i < layout.readable_vertices).then_some(indices)
}

#[allow(clippy::too_many_arguments)]
fn decode_meshlet(
    ib_va: u64,
    layout: MeshletLayout,
    header: impl Fn(usize) -> (u32, u32),
    packed: impl Fn(usize) -> u32,
    vertex: impl Fn(usize) -> u16,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> (u64, u32) {
    let stage_off = align_stage(stage);
    stage.reserve(layout.triangles as usize * 6);
    let mut bad_tris = 0u32;
    for t in 0..layout.triangles as usize {
        let tri = meshlet_vertex_indices(packed(t), layout, &header).map(|indices| {
            let mut indices = indices.map(|i| u32::from(vertex(i)));
            if flip_winding {
                indices.swap(0, 2);
            }
            indices
        });
        let value = match tri {
            Some(tri) if sane_triangle(tri, vertex_count) == tri => tri,
            _ => {
                bad_tris += 1;
                [0; 3]
            }
        };
        for index in value {
            stage.extend_from_slice(&(index as u16).to_le_bytes());
        }
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris = layout.triangles,
                bad_tris,
                num_meshlets = layout.meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    (stage_off, layout.triangles * 3)
}

/// Exact owned version of the bytes that feed this CPU decoder. It covers
/// only the meshlet index input, not the other geometry inputs to DXR.
#[derive(PartialEq, Eq)]
struct MeshletInput {
    layout: MeshletLayout,
    headers: Box<[u8]>,
    triangles: Box<[u8]>,
    vertices: Box<[u8]>,
}

impl MeshletInput {
    const MAX_METADATA_BYTES: usize = 1 << 20;

    fn matches(&self, ib: u64, layout: MeshletLayout) -> bool {
        if self.layout != layout {
            return false;
        }
        let mut scratch = [0; 4096];
        for (offset, expected) in [
            (12, &*self.headers),
            (layout.packed, &*self.triangles),
            (layout.vertices, &*self.vertices),
        ] {
            for (chunk, expected) in expected.chunks(scratch.len()).enumerate() {
                let Some(at) = (ib as usize).checked_add(offset + chunk * scratch.len()) else {
                    return false;
                };
                let bytes = &mut scratch[..expected.len()];
                if !crate::host::read_into(at as *const u8, bytes) || bytes != expected {
                    return false;
                }
            }
        }
        layout.header_matches(ib)
    }

    fn capture(ib: u64, layout: MeshletLayout, previous: Option<&Self>) -> Option<Self> {
        if layout.meshlet_bytes() + layout.triangle_bytes() > Self::MAX_METADATA_BYTES {
            return None;
        }
        let read = |offset: usize, len: usize| {
            let mut bytes = vec![0; len].into_boxed_slice();
            let at = (ib as usize).checked_add(offset)? as *const u8;
            (bytes.is_empty() || crate::host::read_into(at, &mut bytes)).then_some(bytes)
        };
        let headers = read(12, layout.meshlet_bytes())?;
        let triangles = read(layout.packed, layout.triangle_bytes())?;
        let vertex_bytes = if let Some(old) = previous.filter(|old| {
            old.layout == layout && old.headers == headers && old.triangles == triangles
        }) {
            old.vertices.len()
        } else {
            // With unchanged headers and triangles every possible read is
            // inside the same vertex prefix, including index type and order.
            (0..triangles.len()).step_by(4)
                .filter_map(|at| {
                    meshlet_vertex_indices(meshlet_dword(&triangles, at), layout, |id| {
                        (meshlet_dword(&headers, id * 16), meshlet_dword(&headers, id * 16 + 4))
                    })
                })
                .flatten()
                .max()
                .map_or(0, |last| (last + 1) * 2)
        };
        let vertices = read(layout.vertices, vertex_bytes)?;
        // A changed layout would relocate the arrays in the guest source.
        if !layout.header_matches(ib) {
            return None;
        }
        Some(Self { layout, headers, triangles, vertices })
    }

    fn bytes(&self) -> u64 {
        (self.headers.len() + self.triangles.len() + self.vertices.len()) as u64
    }

    fn decode(&self, ib: u64, vertex_count: u32, flip_winding: bool, stage: &mut Vec<u8>) -> u32 {
        decode_meshlet(
            ib,
            self.layout,
            |id| (meshlet_dword(&self.headers, id * 16), meshlet_dword(&self.headers, id * 16 + 4)),
            |t| meshlet_dword(&self.triangles, t * 4),
            |i| u16::from_le_bytes(self.vertices[2 * i..2 * i + 2].try_into().expect("meshlet vertex")),
            vertex_count,
            flip_winding,
            stage,
        ).1
    }
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// What the builds are given: indices in range, sane positions, a place for
// every geometry (#3706)
// ---------------------------------------------------------------------------

/// The bits of 1e10 as an `f32`: a position component whose magnitude's bits
/// are above these is farther than 1e10, infinite or NaN (`copy_vb` compares
/// the same bits).
const FAR_BITS: u32 = 0x5015_02F9;
/// A quiet NaN: a vertex DXR is given with it makes its triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

/// A vertex position as the builds are given it: with a component not finite
/// or farther than 1e10, NaN (an inactive triangle, which a build must take;
/// infinities and huge values it need not). The rule of `copy_vb`, for the
/// vertices decoded on the CPU. (Idea from mrvdkpro/Xorcist-NativeRT.)
fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// A triangle's indices as the builds are given them: one naming a vertex at
/// or past `vertex_count` becomes `0,0,0` (degenerate: it keeps its place, so
/// `PrimitiveIndex` stays the title's). The rule of `clamp_ib`, for the
/// indices decoded on the CPU. (Idea from mrvdkpro/Xorcist-NativeRT.)
fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// The copies made on the card before a BLAS build: `clamp_ib` (title
/// indices, 16 or 32 bits, to 32-bit ones in range) and `copy_vb` (float
/// positions to float3 with [`sane_position`]'s rule, or bit-exact repetition
/// of one mapped position when the stride is zero). Integer work on the bits
/// only, so no compiler folds a NaN test away. Sources are read through a
/// root view 16-byte aligned, `src_bias` bytes in.
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    if (limit == 0) {
        if (mode == 2) {
            g_dst.Store2(v * 8, g_src.Load2(src_bias));
        } else {
            g_dst.Store3(v * 12, g_src.Load3(src_bias));
        }
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// The most threads one of the sanitising copies is given (one dimension of
/// 64-thread groups).
const SANITIZE_MOST: u32 = 65_535 * 64;

/// The smallest piece of scratch or instance memory handed out.
const LEASE_MIN: u64 = 64 << 10;
/// The most bytes of pieces given back kept for the next builds; past it a
/// piece given back is let go.
const LEASE_SPARE: u64 = 256 << 20;

/// Pieces of card memory for the structure builds' scratch, instances and
/// sanitised copies, by size (at least [`LEASE_MIN`]). A piece
/// taken is the taker's alone until it is given back, which happens when the
/// list that used it is reset after its last execution ([`HostList::hold`]):
/// two lists, or two executions in flight, never share one. Before, one
/// scratch buffer and one instance buffer served every list. (Idea from
/// akimfomin's lab fork issue #8 (TuxBox #455).)
struct LeasePool<T> {
    free: Vec<(u64, T)>,
    free_bytes: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self { free: Vec::new(), free_bytes: 0 }
    }

    /// The size of the piece that holds `bytes`.
    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// A free piece of size `bucket`, if one was given back.
    fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _)| *b == bucket)?;
        let (b, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    /// `piece` (of size `bucket`) given back; returned when the spare
    /// pieces are at their most, to be let go.
    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > LEASE_SPARE {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece));
        None
    }
}

/// A piece of [`LeasePool`] that a list holds until it is reset.
struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        crate::cardledger::retag(&buffer, crate::cardledger::Kind::RtLeaseSpare);
        let over = match manager() {
            Some(mgr) => mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, buffer),
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

/// The BLAS buffers a TLAS may name (those of the remap table it was built
/// from): kept with it until it is built again or let go, then retired, so
/// that a BLAS built anew elsewhere or evicted is never freed under a TLAS
/// still used. (Idea from akimfomin's lab fork issue #8 (TuxBox
/// #455).)
#[derive(Default)]
struct BlasRefs {
    held: Vec<Arc<HostAs>>,
    /// The console BLAS of each slot of the table (0: empty): what the
    /// card's marks of use ([`Feedback`]) name.
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, least recently used out (#3706)
// ---------------------------------------------------------------------------

// #3706: BLASes went only when the title freed their memory. RTX 4090: AS
// memory 370 MB at 3 min, 1,583 MB at 20 min (10.2k BLAS live); RTX 5070 Ti
// 16 GB: the card's memory grew 1.1-1.2 GB per 3 min, past the budget within
// 4 min, then a device loss. Past a budget, the BLASes no TLAS instance named
// for longest go; one named again is built again from the title's last
// request (through the per-frame budget, its instances masked meanwhile).
// Which BLASes the instances name is known only on the card: the remap marks
// the table slots it finds ([`REMAP_HLSL`], `g_used`), copied back and read
// once the list is reset after its last execution ([`Feedback`]). (Point of
// akimfomin on #3706: never free under a TLAS still in flight.)

/// The BLAS budget: this share (percent) of the card's local budget (DXGI)...
const BLAS_BUDGET_SHARE: u64 = 10;
/// ...at most...
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
/// ...and at least (before the budget is known too).
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
/// Past the budget, BLASes go until live is this share (percent) of it.
const BLAS_EVICT_DOWN_TO: u64 = 90;
/// A BLAS named by an instance (or asked for by the title) in the last this
/// many frames whose TLASes all came back stays.
const BLAS_KEEP_FRAMES: u64 = 120;
/// BLASes evicted per frame, at most.
const BLAS_EVICT_PER_FRAME: usize = 512;
/// A TLAS whose marks have not come back after this many frames (a list
/// never reset) no longer holds the judgement back.
const FEEDBACK_LOST_FRAMES: u64 = 600;
/// Frames between two looks at the card's budget.
const BUDGET_LOOK_FRAMES: u64 = 300;

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown).
fn blas_budget(local: u64) -> u64 {
    (local / 100 * BLAS_BUDGET_SHARE).clamp(BLAS_BUDGET_LEAST, BLAS_BUDGET_MOST)
}

/// BLAS memory since the start: made, and let go after the last fence that
/// could see it (all, and of those evicted).
#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

/// Use one committed-resource granule for several small native COMPACTs.
/// The opaque AS ranges inside the buffer have their own 256-byte alignment.
const COMPACT_PAGE_BYTES: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
const AS_ALIGNMENT: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

struct CompactPage {
    buffer: ID3D12Resource,
    gpu_base: u64,
    free: Mutex<crate::pool::Ranges>,
}

struct CompactSlot {
    page: Arc<CompactPage>,
    offset: u64,
    bytes: u64,
}

impl Drop for CompactSlot {
    fn drop(&mut self) {
        self.page.free.lock().unwrap_or_else(|e| e.into_inner()).give(self.offset, self.bytes);
    }
}

#[derive(Default)]
struct CompactPages(Mutex<Vec<Weak<CompactPage>>>);

impl CompactPages {
    fn take(&self, device: &ID3D12Device, bytes: u64) -> Option<CompactSlot> {
        debug_assert!(bytes > 0 && bytes.is_multiple_of(AS_ALIGNMENT));
        if bytes > COMPACT_PAGE_BYTES / 2 {
            return None;
        }
        let mut pages = self.0.lock().unwrap_or_else(|e| e.into_inner());
        pages.retain(|page| page.strong_count() != 0);
        for page in pages.iter().filter_map(Weak::upgrade) {
            let at = page.free.lock().unwrap_or_else(|e| e.into_inner()).take(bytes, AS_ALIGNMENT);
            if let Some(offset) = at {
                return Some(CompactSlot { page, offset, bytes });
            }
        }
        let buffer = create_default_buffer(
            device,
            COMPACT_PAGE_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        ).ok()?;
        crate::cardledger::retag(&buffer, crate::cardledger::Kind::AccelStructure);
        name(&buffer, || "hwrt compact BLAS page".to_owned());
        // SAFETY: this live AS-state buffer stays with every leased range.
        let gpu_base = unsafe { buffer.GetGPUVirtualAddress() };
        let mut free = crate::pool::Ranges::new(COMPACT_PAGE_BYTES);
        let offset = free.take(bytes, AS_ALIGNMENT).expect("a new page fits the compact range");
        let page = Arc::new(CompactPage { buffer, gpu_base, free: Mutex::new(free) });
        pages.push(Arc::downgrade(&page));
        Some(CompactSlot { page, offset, bytes })
    }
}

/// The bytes of one BLAS, from its making until no holder is left: the
/// lookup table ([`HostAs`], retired past the fences at its drop) and every
/// TLAS or table in flight that may name it ([`BlasRefs`], retired likewise).
/// Counted freed at its drop, never before.
struct BlasMemory {
    bytes: u64,
    evicted: std::sync::atomic::AtomicBool,
    ledger: &'static Ledger,
    compact_slot: Option<CompactSlot>,
}

impl BlasMemory {
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory {
            bytes,
            evicted: std::sync::atomic::AtomicBool::new(false),
            ledger,
            compact_slot: None,
        }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A BLAS of the lookup table as the eviction sees it: its console keys
/// (copies share one structure) and bytes.
struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

/// When each BLAS was last named or asked for, the title's last request for
/// each (what it is built again from), and those evicted.
struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    recipes: HashMap<u64, OwnedBuild>,
    evicted: HashMap<u64, OwnedBuild>,
    /// TLAS builds whose marks have not come back: stamp, frame.
    in_flight: std::collections::BTreeMap<u32, u64>,
    stamp: u32,
    /// Evicted BLASes an instance named: to build again.
    wanted: Vec<u64>,
    /// Queued to be built again; counted when given.
    rebuilding: std::collections::HashSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: std::collections::BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            rebuilding: std::collections::HashSet::new(),
        }
    }

    /// The title asked for `b` at `frame`: in use, and its request is what
    /// it is built again from (a full build: no update, no postbuild).
    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let mut recipe = b.clone();
        recipe.flags &= !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    /// A native AS snapshot cannot be recovered from mutable guest geometry.
    fn keep_snapshot(&mut self, dest: u64, frame: u64) {
        self.forget(|key| key == dest);
        self.last.insert(dest, frame);
    }

    /// Forgets the BLASes `gone` names (the title freed their memory).
    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
    }

    /// A TLAS built at `frame` whose marks will come back: its stamp
    /// (never 0, never one in flight).
    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// The marks of TLAS `stamp` came back: the instances named `used`.
    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key) && !self.rebuilding.contains(&key) && !self.wanted.contains(&key) {
                self.wanted.push(key);
            }
        }
    }

    /// The newest frame up to which every TLAS's marks are known: nothing
    /// is judged on a frame whose TLASes are still in flight.
    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    /// The BLASes of `live` to evict to free `excess` bytes, least recently
    /// used first: only those with a recipe, not `skip`ped, and named by no
    /// TLAS for [`Self::keep`] frames before the horizon.
    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// `key` was evicted: kept to be built again when named.
    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    /// The evicted BLASes named since, with what to build them from.
    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// The eviction, since the start: 0 BLASes evicted, 1 their bytes, 2 built
/// again after eviction, 3 named again after eviction, 4 the budget (bytes),
/// 5 TLAS marks read, 6 lost (a list dropped unread).
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The card's marks of the BLASes a TLAS's instances named
/// ([`REMAP_HLSL`]'s `g_used`, a `u32` per table slot equal to `stamp`
/// where found), copied into `readback`. Held by the list
/// ([`HostList::hold`]): read when it is reset after its last execution.
struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    /// The table the list was given at submission ([`BlasRefs::slots`]).
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

/// The slots of `marks` equal to `stamp`, as the keys `slots` names.
fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: a readback buffer of at least `cap` words, the list
            // that copied into it reset after its last execution.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb)
        {
            retire_resource(over);
        }
    }
}

/// The sanitised copies of one BLAS batch: pieces of [`LeasePool`] filled in
/// turn, 16-byte aligned.
#[derive(Default)]
struct Work {
    /// The piece being filled: its buffer, GPU address and size.
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    /// The pieces written since the last flush: made readable by the builds
    /// (`NON_PIXEL_SHADER_RESOURCE`) before them, unordered access again
    /// after.
    touched: Vec<ID3D12Resource>,
}

// ---------------------------------------------------------------------------
// Per-frame budget of AS residency recovery (#3706)
// ---------------------------------------------------------------------------

// The budget applies only to rebuilds requested by eviction feedback.
// Guest build commands issue in their own list, including every build in
// Batched2X. Chunk limits bound preparation and scratch independently.
const BUILDS_PER_FRAME: u32 = 256;
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
const REFITS_PER_FRAME: u32 = 2048;

/// One chunk of BLAS work (its own DRED marker): builds and input bytes.
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

/// What a BLAS request costs: builds and rehydrates share one budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

/// What the current frame has given so far.
#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0 }
    }

    /// Starts a new frame and reports recovery builds from the previous one.
    fn roll(&mut self, frame: u64) -> Option<u32> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some(self.builds);
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    /// Whether `job` of `bytes` of inputs fits, counted if so.
    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    /// Counted whether it fits or not.
    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

/// Requests waiting for a later frame, by destination, in order of first
/// request.
struct Backlog<T> {
    order: std::collections::VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog { order: std::collections::VecDeque::new(), items: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    /// `item` waits; a newer request for the same destination replaces what
    /// waits there, at its first place. Whether it is new.
    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    /// Those that `budget` admits, oldest first. Builds (with rehydrates) and
    /// refits each stop at their first refused: none passes one older.
    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = std::collections::VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    /// Keeps those whose destination `keep` says; how many went.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

/// `items` (their input bytes, in order) cut into chunks of at most `most`
/// and `most_bytes` (one alone may pass `most_bytes`).
fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

/// Bytes a BLAS request reads: its indices, vertices and boxes.
fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_buffer, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let vertices = if let Some((format, stride)) = mapped_vertex_input(vertex_buffer, vertex_format, index_format, vertex_stride) {
                    u64::from(vertex_count).checked_sub(1).map_or(0, |last| {
                        last.saturating_mul(stride).saturating_add(dxr_position_bytes(format))
                    })
                } else {
                    let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                    u64::from(vertex_count).saturating_mul(stride)
                };
                u64::from(index_count).saturating_mul(index).saturating_add(vertices)
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.checked_sub(1).map_or(0, |last| {
                last.saturating_mul(stride).saturating_add(size_of::<D3D12_RAYTRACING_AABB>() as u64)
            }),
        })
        .fold(0u64, u64::saturating_add)
}

/// The waiting requests and the frame's budget.
struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

static RECOVERY_BACKLOG_FRAMES: AtomicU64 = AtomicU64::new(0);
static BLAS_CHUNKS: AtomicU64 = AtomicU64::new(0);
static RECOVERIES_PROMOTED_FOR_COPY: AtomicU64 = AtomicU64::new(0);
static MOST_RECOVERIES_PER_FRAME: AtomicU64 = AtomicU64::new(0);
static MOST_WAITING_RECOVERIES: AtomicU64 = AtomicU64::new(0);
static LAST_MASKED_INSTANCES: AtomicU64 = AtomicU64::new(0);

/// The remap table ([`REMAP_HLSL`]) of `cap` (a power of two) slots: `live`
/// (console BLAS, host BLAS) by linear probing, those in `waiting` with host
/// address 0 (the shader masks their instances: a brief miss, never a stale
/// structure). The places in `live` of the BLASes the table names.
fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &std::collections::HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: std::collections::HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

/// What [`REMAP_HLSL`] finds for console BLAS `key` in `entries`.
#[cfg(test)]
#[derive(PartialEq, Eq, Debug)]
enum Remap {
    Host(u64),
    NotReady,
    Missing,
}

#[cfg(test)]
fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
    let mask = entries.len() - 1;
    let slot = (hash_u64(key) as usize) & mask;
    for step in 0..64 {
        let e = entries[(slot + step) & mask];
        if e[0] == 0 {
            break;
        }
        if e[0] == key {
            return if e[1] != 0 { Remap::Host(e[1]) } else { Remap::NotReady };
        }
    }
    Remap::Missing
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // This build's mark (never 0) in `g_used`, a word per table slot.
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    // Named by an instance (built, waiting or evicted): the
                    // LRU's mark, read back once the list has run.
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    // Host address 0: its build waits for a later frame
                    // (the per-frame budget): masked meanwhile.
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// The title's index buffer (0 without one): the topology must be
        /// the same under a DXR 1.1 `PERFORM_UPDATE` refit. The host's copy
        /// moves at every build (`clamp_ib`), the title's buffer does not.
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

/// `topology`: the title's index buffer of each geometry ([`GeomKey`]).
fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// The title's index buffer of each geometry ([`GeomKey`]).
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
    repeat: bool,
}

struct ReadyBlas<'a> {
    dest_va: u64,
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    scratch_bytes: u64,
    postbuild: &'a [(u64, u32)],
    repeat: bool,
}

/// The immutable recording is the build recipe and owns its native result.
/// Only a completed execution of that recording can certify a reuse.
#[derive(Default)]
pub(crate) struct RepeatBlas {
    built: Option<(u64, Vec<crate::gpu_va::PoolRangeVersion>)>,
}

impl RepeatBlas {
    pub(crate) fn at_submit(
        &mut self,
        versions: Option<Vec<crate::gpu_va::PoolRangeVersion>>,
        submission: u64,
        finished: u64,
    ) -> bool {
        if let Some((built, old)) = &self.built
            && *built <= finished && versions.as_ref() == Some(old)
        {
            #[cfg(test)]
            BLAS_RECORDING_REUSES.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        self.built = versions.map(|versions| (submission, versions));
        #[cfg(test)]
        if self.built.is_some() {
            BLAS_RECORDING_BUILDS.fetch_add(1, Ordering::Relaxed);
        }
        false
    }
}

#[cfg(test)]
static BLAS_RECORDING_REUSES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static BLAS_RECORDING_BUILDS: AtomicU64 = AtomicU64::new(0);

impl HostAs {
    pub(crate) fn gpu_address(&self) -> u64 {
        self.gpu_va
    }

    fn keep_blas_backing(&self, list: &HostList) {
        if let Some(memory) = &self.memory {
            // Dedicated allocations also have a generation that a closed
            // recording may read or overwrite on a later Execute.
            list.hold(Box::new(memory.clone()));
        }
        list.keep(&self.buffer);
    }

    fn shown(self: &Arc<Self>) -> Arc<Self> {
        self.clone()
    }

    /// Resolve dependencies from the same immutable snapshot that supplied
    /// addresses to this generation's instance remap. A GPU-built instance
    /// array can select any BLAS made available by that snapshot.
    pub(crate) fn for_each_blas(&self, mut visit: impl FnMut(&Arc<Self>)) {
        let refs = self.refs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(refs) = refs.as_ref() {
            refs.held.iter().for_each(&mut visit);
        } else if self.kind == AsKind::Tlas && self.num_descs != 0 {
            crate::host::fail(format_args!("native TLAS at {:#x} has no issued BLAS snapshot", self.gpu_va));
        }
    }

    pub(crate) fn built_on_compute(&self) -> bool {
        self.compute_build.load(Ordering::Acquire)
    }

    pub(crate) fn note_native_issue(self: &Arc<Self>) {
        if self.kind != AsKind::Tlas {
            return;
        }
        self.tlas_submitted.store(true, Ordering::Release);
        if let Some(address) = self.publication.get().and_then(Weak::upgrade) {
            let old = address.issued.lock().unwrap_or_else(|e| e.into_inner()).replace(self.clone());
            drop(old);
        }
    }
}

pub(crate) struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    /// Direct-queue issue point for this TLAS backing. Holding the entry in
    /// a recording prevents its buffer from being reused under another build.
    tlas_submitted: AtomicBool,
    compute_build: AtomicBool,
    publication: OnceLock<Weak<TlasPublication>>,
    pub(crate) order: Mutex<crate::gpu_va::AccelerationOrder>,
    /// A TLAS: the BLASes its last build may name ([`BlasRefs`]).
    refs: Mutex<Option<Arc<BlasRefs>>>,
    /// A BLAS: its bytes in the budget's ledger ([`BlasMemory`]).
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        // Defer GPU resource release past in-flight submissions; a BLAS's
        // bytes are counted freed then too.
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None => retire_resource(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Copied sequentially into each TLAS upload buffer with zero WC reads.
/// Only recordings and TLASes own the snapshot. An outdated CPU cache
/// cannot pin the BLASes after their addresses are removed from the maps.
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    /// The buffers of the BLASes in `entries`.
    refs: Weak<BlasRefs>,
}

struct DecodedIb {
    input: Option<MeshletInput>,
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
}

type MeshletKey = (u64, u32, u32, bool);

/// A separate budget for cached committed upload buffers. The scratch leases
/// and BLAS ledger account for different resources.
const MESHLET_CACHE_BYTES: u64 = 256 << 20;

struct MeshletCacheEntry<T> {
    value: T,
    bytes: u64,
    used_at: AtomicU64,
}

struct MeshletCache<T> {
    entries: HashMap<MeshletKey, MeshletCacheEntry<T>>,
    bytes: u64,
    limit: u64,
    /// Frees may happen while a cache miss is being decoded outside the lock.
    generation: u64,
}

impl<T> MeshletCache<T> {
    fn new(limit: u64) -> Self {
        Self { entries: HashMap::new(), bytes: 0, limit, generation: 0 }
    }

    fn get(&self, key: &MeshletKey, frame: u64) -> Option<&T> {
        let entry = self.entries.get(key)?;
        entry.used_at.fetch_max(frame, Ordering::Relaxed);
        Some(&entry.value)
    }

    /// Keep a new entry and give back anything to release outside the lock.
    /// At the limit, leave room for more misses before another walk.
    fn insert(&mut self, key: MeshletKey, value: T, bytes: u64, frame: u64, generation: u64) -> Vec<T> {
        debug_assert!(!self.entries.contains_key(&key));
        if bytes > self.limit || generation != self.generation {
            return vec![value];
        }
        let mut retired = Vec::new();
        if self.bytes > self.limit - bytes {
            let target = (self.limit - self.limit / 4).min(self.limit - bytes);
            let mut oldest: Vec<_> = self.entries.iter()
                .filter_map(|(&key, entry)| {
                    let used_at = entry.used_at.load(Ordering::Relaxed);
                    (used_at < frame).then_some((used_at, key))
                })
                .collect();
            oldest.sort_unstable();
            for (_, key) in oldest {
                if self.bytes <= target {
                    break;
                }
                if let Some(entry) = self.entries.remove(&key) {
                    self.bytes -= entry.bytes;
                    retired.push(entry.value);
                }
            }
            // A frame whose working set fills the cache uses this buffer
            // for its recording without displacing buffers it already used.
            if self.bytes > self.limit - bytes {
                retired.push(value);
                return retired;
            }
        }
        self.bytes += bytes;
        self.entries.insert(key, MeshletCacheEntry { value, bytes, used_at: AtomicU64::new(frame) });
        retired
    }

    fn remove(&mut self, key: &MeshletKey) -> Option<T> {
        let entry = self.entries.remove(key)?;
        self.bytes -= entry.bytes;
        Some(entry.value)
    }

    fn forget(&mut self, lo: u64, hi: u64) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1);
        self.entries.extract_if(|&(va, ..), _| lo <= va && va < hi)
            .map(|(_, entry)| {
                self.bytes -= entry.bytes;
                entry.value
            })
            .collect()
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    /// `SANITIZE_HLSL`: its root signature, `clamp_ib`, `copy_vb`.
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    /// Three NaN vertices (at 0) and a NaN box (at 64): what a geometry that
    /// cannot be given is built from, inactive, in its place.
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    compact_pages: CompactPages,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<AsMap>,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    /// Per console address, the bottom structure whose build or copy lies in lists submitted so
    /// far: what a top level's instances are given. `as_map` is written as lists are recorded,
    /// up to a frame ahead of the submitting thread, and a top level's table is filled as its
    /// list is submitted: filled from `as_map` it named structures the card had not built yet,
    /// whose memory rays then walked (a lost card with no list of ours stopped; RTX 4080, 30 Nov 2026).
    /// Lock order: after `as_map`.
    shown: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Cache of decoded title meshlet index buffers, bounded in committed upload bytes.
    /// Skinned dynamic BLAS updates reuse the same immutable meshlet IB every frame.
    decoded_ibs: RwLock<MeshletCache<Arc<DecodedIb>>>,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    /// Only a hint for widening `VertexCount`: every build's indices are
    /// clamped on the card against the count given (`clamp_ib`).
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
    /// BLAS requests past the frame's budget (#3706). Lock order:
    /// `blas_table`, this, `as_map`.
    queue: Mutex<BlasQueue>,
    /// The BLAS budget's LRU (#3706). Lock order: `blas_table`, `queue`,
    /// this, `as_map`.
    lru: Mutex<BlasLru>,
    /// Readback buffers for the TLASes' marks ([`Feedback`]).
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    /// The BLAS budget in bytes and the frame it was looked at.
    blas_budget: Mutex<(u64, u64)>,
}

/// A guest VA can have several staged generations. The address lifetime is
/// shared across them until that VA is removed, even if an older staged
/// generation is issued while a newer one is still only recorded.
#[derive(Default)]
struct TlasPublication {
    issued: Mutex<Option<Arc<HostAs>>>,
}

#[derive(Default)]
struct AsMap(HashMap<u64, AsAddress>);

struct AsAddress {
    recorded: Arc<HostAs>,
    publication: Option<Arc<TlasPublication>>,
}

impl AsMap {
    fn get(&self, address: &u64) -> Option<&Arc<HostAs>> {
        self.0.get(address).map(|address| &address.recorded)
    }

    fn insert(&mut self, address: u64, recorded: Arc<HostAs>) {
        let publication = if recorded.kind == AsKind::Tlas {
            let publication = self.0.get(&address).and_then(|entry| entry.publication.clone()).unwrap_or_default();
            let lifetime = Arc::downgrade(&publication);
            let assigned = recorded.publication.get_or_init(|| lifetime.clone());
            assert!(Weak::ptr_eq(assigned, &lifetime), "a TLAS generation has exactly one address lifetime");
            Some(publication)
        } else {
            None
        };
        self.0.insert(address, AsAddress { recorded, publication });
    }

    fn values(&self) -> impl Iterator<Item = &Arc<HostAs>> {
        self.0.values().map(|address| &address.recorded)
    }

    fn iter(&self) -> impl Iterator<Item = (&u64, &Arc<HostAs>)> {
        self.0.iter().map(|(va, address)| (va, &address.recorded))
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn remove(&mut self, address: &u64) -> Option<Arc<HostAs>> {
        self.0.remove(address).map(|entry| entry.recorded)
    }

    fn retain(&mut self, mut keep: impl FnMut(&u64, &Arc<HostAs>) -> bool) {
        self.0.retain(|address, entry| keep(address, &entry.recorded));
    }
}

/// A volatile descriptor captures the requested virtual address epoch at
/// guest Execute. The native worker chooses its issued generation after the
/// guest queue's waits, then both binding and scheduling use that same Arc.
pub(crate) struct TlasBinding {
    publication: Arc<TlasPublication>,
    resolved: OnceLock<Arc<HostAs>>,
}

impl TlasBinding {
    pub(crate) fn resolve(&self, preceding_writes: &[Arc<HostAs>]) -> Option<&Arc<HostAs>> {
        if let Some(generation) = self.resolved.get() {
            return Some(generation);
        }
        let local = preceding_writes.iter().rev().find(|generation| generation.publication.get().is_some_and(|publication|
            std::ptr::eq(publication.as_ptr(), Arc::as_ptr(&self.publication))));
        let generation = local.cloned().or_else(|| self.publication.issued.lock().unwrap_or_else(|e| e.into_inner()).clone())?;
        Some(self.resolved.get_or_init(|| generation))
    }

    pub(crate) fn resolved(&self) -> Option<&Arc<HostAs>> {
        self.resolved.get()
    }
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static TLAS_REFITS: AtomicU64 = AtomicU64::new(0);
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us,
// (ours) 14: bytes of host structures alive, 15: bytes decoded (quant24
// vertices, meshlet indices)

/// What the builds were given since the start (#3706): 0 index buffers
/// clamped on the card, 1 vertex buffers sanitised on the card, 2 geometries
/// given inactive in their place, 3 geometries whose `VertexCount` stays
/// below an index the CPU saw (those triangles degenerate), 4 pieces of
/// scratch/instance/copy memory made, 5 their bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops, as their translations come (from
/// the translator or the shader cache): all lifted, some, none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Their dispatches since the last report line: all lifted, some, none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// 0: every loop lifted, 1: some, 2: none; `None` without loops.
fn lift_class(q: &xorcist_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// A compute program's translation is there (`crate::pipeline`): one line
/// for one with traversal loops, how many of them run on the card's ray
/// tracing hardware and why the first that does not.
pub(crate) fn note_program(container: &[u8], q: &xorcist_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        program = format_args!("{:08x}", xorcist_shader::emit::program_key(container)),
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// A dispatch of a compute program ([`note_program`]).
pub(crate) fn note_dispatch(q: &xorcist_shader::emit::RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// The lines of the log every five seconds, over `frames` frames.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); per frame \
         {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: no DXR 1.1 manager (the card lacks tier 1.1, or it failed to start)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| if e.kind == AsKind::Blas { (b + 1, t) } else { (b, t + 1) })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), TLAS live {tlas} \
         (builds {}), TLAS asked {} found / {} misses (console TLAS with no host one), copies {}, evicted {}, \
         quant24 VB {} / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: index buffers clamped on the card {}, vertex buffers sanitised {}, geometries \
         given inactive in their place {}, with indices past their vertex count {}; build memory pieces made {} \
         ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
    );
    let (meshlets, meshlet_bytes) = {
        let cache = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
        (cache.entries.len(), cache.bytes)
    };
    tracing::info!(
        "hardware RT meshlet index cache: {meshlets} buffers, {} MB kept of {} MB",
        meshlet_bytes >> 20,
        MESHLET_CACHE_BYTES >> 20,
    );
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    // The card's count of instances masked for a BLAS not built yet, as of
    // its last copy back (every TLAS build).
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb.as_ref().map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(LAST_MASKED_INSTANCES.swap(masked_total, Ordering::Relaxed));
    tracing::info!(
        "hardware RT residency recovery budget (per frame {BUILDS_PER_FRAME} builds+rehydrates / {} MB inputs, {REFITS_PER_FRAME} refits): \
         per frame at most {} given; at most {} waiting, {waiting} now; frames with a backlog {}; \
         BLAS chunks {}; promoted by copy {}; instances masked \
         for a BLAS not built yet {masked}",
        BUILD_BYTES_PER_FRAME >> 20,
        MOST_RECOVERIES_PER_FRAME.swap(0, Ordering::Relaxed),
        MOST_WAITING_RECOVERIES.swap(0, Ordering::Relaxed),
        RECOVERY_BACKLOG_FRAMES.load(Ordering::Relaxed),
        BLAS_CHUNKS.load(Ordering::Relaxed),
        RECOVERIES_PROMOTED_FOR_COPY.load(Ordering::Relaxed),
    );
    // The BLAS budget (#3706): live in the lookup table (each structure
    // once), pinned (out of it, still held by a TLAS or a list in flight),
    // freed only past the last fence that could see them.
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, b), e| (n + 1, b + e.size))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.lock().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; evicted {} ({} MB), {evicted_now}          evicted now, named again {}, rebuilt after eviction {}; bytes freed past their fence {} MB (of them evicted {} MB);          requests kept {kept}; TLAS marks read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    let res = res.ok_or_else(windows::core::Error::empty)?;
    // (Its caller says what it is for: [`crate::cardledger::retag`].)
    crate::cardledger::made(device, &res, crate::cardledger::Kind::OtherLocal);
    Ok(res)
}

/// Names one of our structures or their scratch, so that a device-removed
/// page fault (`crate::host::log_removal_context`) says it was inside one.
/// Only with the faulting address kept ([`crate::host::dred_kept`]).
fn name(buffer: &ID3D12Resource, text: impl FnOnce() -> String) {
    if crate::host::dred_kept().0 {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { buffer.SetName(&windows::core::HSTRING::from(text())) };
    }
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        // SAFETY: compiled shaders carrying the same root signature.
        let (sanitize_root, clamp_ib_pso, copy_vb_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&clamp_code)?;
            let copy = pso(&copy_code)?;
            (root, clamp, copy)
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain upload buffer creation, filled once through a map.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                // NaN everywhere: nine vertex components, then the box.
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (XORCIST_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            inactive,
            leases: Mutex::new(LeasePool::new()),
            compact_pages: CompactPages::default(),
            empty_tlas,
            as_map: RwLock::new(AsMap::default()),
            as_map_version: AtomicU64::new(1),
            shown: RwLock::new(HashMap::new()),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(MeshletCache::new(MESHLET_CACHE_BYTES)),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(CAPS), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((BLAS_BUDGET_LEAST, u64::MAX)),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        crate::cardledger::retag(&buffer, crate::cardledger::Kind::AccelStructure);
        name(&buffer, || "hwrt empty TLAS".to_owned());
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        crate::cardledger::retag(&scratch, crate::cardledger::Kind::RtScratch);
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            tlas_submitted: AtomicBool::new(true),
            compute_build: AtomicBool::new(false),
            publication: OnceLock::new(),
            order: Mutex::default(),
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    /// A piece of card memory of at least `bytes` (unordered access, as a
    /// build's scratch and the instance remap's output need) that only
    /// `list` uses until it is reset after its last execution
    /// ([`LeasePool`]): its buffer and its GPU address.
    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = bytes.max(LEASE_MIN).next_multiple_of(AS_ALIGNMENT);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                name(&made, || format!("hwrt scratch/work lease {bucket} bytes"));
                made
            }
        };
        crate::cardledger::retag(&buffer, crate::cardledger::Kind::RtScratch);
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease { buffer: Some(buffer.clone()), bucket }));
        Some((buffer, gpu_va))
    }

    /// A readback buffer of at least `bytes` (copy destination) for one
    /// [`Feedback`], which gives it back: its buffer and size.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    /// The BLAS budget (#3706): [`blas_budget`] of the card's local budget,
    /// looked at every [`BUDGET_LOOK_FRAMES`] frames.
    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= BUDGET_LOOK_FRAMES {
            if let Some([local, ..]) = host().and_then(|h| h.video_memory()) {
                b.0 = blas_budget(local);
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    /// Past the BLAS budget, the least recently named BLASes go from the
    /// lookup table, down to [`BLAS_EVICT_DOWN_TO`] percent of it (#3706).
    /// Their memory stays while a TLAS or a list in flight holds it
    /// ([`BlasMemory`]); named again, they are built again (`blas_work`).
    /// Never one waiting, nor one without a request to build it from.
    fn evict_over_budget(&self, frame: u64, waiting: &std::collections::HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas { keys: Vec::new(), bytes: entry.size })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        let mut victim_keys = Vec::new();
        for i in victims {
            let b = &live[i];
            victim_keys.extend(b.keys.iter().copied());
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        let keys: std::collections::HashSet<u64> = victim_keys.into_iter().collect();
        self.hide(|k| keys.contains(&k));
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        // (Dropped out of the locks: each structure retires past the fences.)
        drop(gone);
    }

    /// `bytes` of [`Work`] (16-byte aligned): a new piece when the one being
    /// filled is full. Its GPU address.
    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used.checked_add(bytes).is_some_and(|end| end <= *cap)
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(list, size)?;
        // SAFETY: the lease holds a live buffer.
        let capacity = unsafe { buffer.GetDesc().Width };
        work.piece = Some((buffer.clone(), va, capacity));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }
    /// One of `SANITIZE_HLSL`'s copies: `count` threads from `src` (any
    /// 4-byte aligned card address) to `dst` (16-byte aligned).
    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        pso: &ID3D12PipelineState,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            list4.SetComputeRootSignature(&self.sanitize_root);
            list4.SetPipelineState(pso);
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// A geometry that cannot be given, inactive in its place (NaN vertices
    /// or box), so the geometries after it keep their `GeometryIndex`.
    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    fn compact_blas_enabled(kind: AsKind, size: u64) -> bool {
        kind == AsKind::Blas && size <= COMPACT_PAGE_BYTES / 2
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_as_generation(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
    ) -> Option<Arc<HostAs>> {
        let pack_compact = Self::compact_blas_enabled(kind, size);
        self.allocate_as(
            console_va, kind, size.max(256).next_multiple_of(256), allow_update, base_flags,
            update_scratch, geom_keys, num_descs, pack_compact,
        )
    }

    fn publish_as_generation(&self, console_va: u64, entry: &Arc<HostAs>) {
        if crate::pagemap::on() {
            crate::pagemap::declare(console_va, entry.size, crate::pagemap::ACCEL);
        }
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone());
        }
        if entry.kind == AsKind::Blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        } else {
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_as(
        &self,
        console_va: u64,
        kind: AsKind,
        need: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        pack_compact: bool,
    ) -> Option<Arc<HostAs>> {
        // The driver aligns committed allocations. Multiple live TLAS
        // versions can each reserve the requested capacity.
        let alloc_size = need;
        let compact_slot = if pack_compact { self.compact_pages.take(&self.device, alloc_size) } else { None };
        let (buffer, gpu_va) = if let Some(slot) = &compact_slot {
            (slot.page.buffer.clone(), slot.page.gpu_base + slot.offset)
        } else {
            let buffer = crate::host::retry_gpu_allocation("acceleration structure result OOM", || create_default_buffer(
                &self.device,
                alloc_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )).inspect_err(|error| tracing::warn!(%error, console_va, alloc_size, ?kind,
                "host acceleration result allocation failed")).ok()?;
            crate::cardledger::retag(&buffer, crate::cardledger::Kind::AccelStructure);
            name(&buffer, || format!("hwrt {kind:?} for console {console_va:#x}"));
            // SAFETY: live resource.
            let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, gpu_va)
        };
        STATS[14].fetch_add(alloc_size, Ordering::Relaxed);
        Some(Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            tlas_submitted: AtomicBool::new(false),
            compute_build: AtomicBool::new(false),
            publication: OnceLock::new(),
            order: Mutex::default(),
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas).then(|| {
                let mut memory = BlasMemory::new(alloc_size, &LEDGER);
                memory.compact_slot = compact_slot;
                Arc::new(memory)
            }),
        }))
    }

    /// Populates `dst_ptr` (write-combined `UPLOAD` buffer of `cap` `[u64; 2]`
    /// slots) with a linear-probing `console_blas_va -> host_blas_va` hash
    /// table. Reuses the table in cached CPU RAM while the map version and
    /// snapshot still match, then issues one write-only `memcpy` into WC memory.
    /// The BLASes the table names ([`BlasRefs`]).
    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        let ver = self.as_map_version.load(Ordering::Acquire);
        let refs = if cached.version == ver && cached.cap == cap
            && let Some(refs) = cached.refs.upgrade()
        {
            refs
        } else {
            // Those waiting for their build, and those evicted (#3706):
            // host address 0, masked; an evicted one named is marked, and
            // built again.
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: std::collections::HashSet<u64> = queue.waiting.keys().collect();
            waiting.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            let map = self.shown.read().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            let mut entries_of = Vec::new();
            for (&c_va, entry) in map.iter() {
                if c_va != 0 {
                    live.push((c_va, entry.gpu_va));
                    entries_of.push(entry);
                }
            }
            let (entries, named) = table_entries(cap, &live, &waiting);
            let mut held = Vec::with_capacity(named.len());
            for i in named {
                held.push(entries_of[i].clone());
            }
            drop(entries_of);
            drop(map);
            let slots = entries.iter().map(|e| e[0]).collect();
            cached.entries = entries;
            cached.version = ver;
            cached.cap = cap;
            let refs = Arc::new(BlasRefs { held, slots });
            cached.refs = Arc::downgrade(&refs);
            refs
        };
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots from `plane_upload`.
        unsafe {
            std::ptr::copy_nonoverlapping(cached.entries.as_ptr(), dst_ptr, cap as usize);
        }
        refs
    }

    /// What top levels submitted from `list` on may name at these console addresses: from when
    /// `list` is submitted, behind what is recorded in it so far.
    fn show(&self, list: &HostList, items: Vec<(u64, Arc<HostAs>)>) {
        if items.is_empty() {
            return;
        }
        list.at_submit(move || {
            let Some(mgr) = manager() else { return };
            let mut old = Vec::new();
            let mut changed = false;
            {
                let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
                for (va, new) in &items {
                    if shown.get(va).is_some_and(|s| s.gpu_va == new.gpu_va) {
                        continue;
                    }
                    changed = true;
                    old.extend(shown.insert(*va, new.clone()));
                }
            }
            if changed {
                mgr.as_map_version.fetch_add(1, Ordering::Release);
            }
            if !old.is_empty() {
                retire(old);
            }
        });
    }

    /// Validate the captured source backing in the one native queue's order
    /// before publishing this snapshot to subsequent TLAS remaps.
    fn publish_copy(&self, dest: u64, src: u64, source_gpu: u64, new: Arc<HostAs>) -> bool {
        let mut shown = self.shown.write().unwrap_or_else(|e| e.into_inner());
        if shown.get(&src).is_none_or(|s| s.gpu_va != source_gpu) {
            return false;
        }
        // Re-executing the same recorded list writes the same destination.
        if shown.get(&dest).is_some_and(|current| current.gpu_va == new.gpu_va) {
            return true;
        }
        let previous = shown.insert(dest, new);
        self.as_map_version.fetch_add(1, Ordering::Release);
        drop(shown);
        if let Some(previous) = previous {
            retire(previous);
        }
        true
    }

    /// No top level names these addresses any more.
    fn hide(&self, gone: impl Fn(u64) -> bool) {
        let mut shown = self.shown.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = shown.keys().copied().filter(|&k| gone(k)).collect();
        let old: Vec<_> = keys.iter().filter_map(|k| shown.remove(k)).collect();
        if !old.is_empty() {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        drop(shown);
        if !old.is_empty() {
            retire(old);
        }
    }

    /// Looks up or decodes a title meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        let frame = crate::frame::current();
        let (previous, generation) = {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            (cache.get(&key, frame).cloned(), cache.generation)
        };
        let layout = meshlet_layout(key.0, icount, vertex_count)?;
        if let Some(previous) = &previous
            && previous.input.as_ref().is_some_and(|input| input.matches(key.0, layout))
        {
            list.keep(&previous.buffer);
            return Some((previous.gpu_va, previous.icount));
        }
        let input = MeshletInput::capture(key.0, layout, previous.as_ref().and_then(|e| e.input.as_ref()));
        let mut bytes = Vec::new();
        let decoded_icount = match &input {
            Some(input) => input.decode(ib_va, vertex_count, flip_winding, &mut bytes),
            None => decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?.1,
        };
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            crate::cardledger::made(&self.device, &buffer, crate::cardledger::Kind::Shared);
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb {
                input,
                buffer,
                gpu_va,
                icount: decoded_icount,
            })
        };
        // A committed buffer uses a whole D3D12 placement unit even when
        // its useful data is only a few hundred bytes.
        let (entry, retired) = if let Some(input) = &entry.input {
            let charge = width.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
                + input.bytes();
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            match cache.get(&key, frame) {
                Some(existing) if existing.input == entry.input => (existing.clone(), vec![entry]),
                _ if cache.generation != generation => (entry, Vec::new()),
                _ => {
                    let old = cache.remove(&key);
                    let mut retired = cache.insert(key, entry.clone(), charge, frame, generation);
                    retired.extend(old);
                    (entry, retired)
                }
            }
        } else {
            (entry, Vec::new())
        };
        list.keep(&entry.buffer);
        drop(retired);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some((entry.gpu_va, entry.icount))
    }

    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        let scratch = |bytes| list.blas_scratch(bytes, || self.lease(list, bytes).map(|(_, gpu)| gpu));
        let parallel = (!crate::host::serial_heap_preparation()).then(|| scratch(wave_scratch)).flatten();
        let (scratch_base, serial) = if let Some(gpu) = parallel {
            (gpu, false)
        } else {
            let bytes = wave.iter().map(|r| r.scratch_bytes).max().unwrap_or(wave_scratch);
            let gpu = scratch(bytes).unwrap_or_else(|| crate::host::fail(format_args!(
                "hardware RT: cannot allocate {bytes} bytes of BLAS scratch for an ordered wave ({wave_scratch} bytes in parallel)"
            )));
            if wave_scratch > bytes && wave_scratch >= 1 << 20 {
                tracing::info!(builds = wave.len(), parallel_bytes = wave_scratch, scratch_bytes = bytes,
                    "ordered BLAS builds share recording scratch");
            }
            (gpu, true)
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            r.dest_as.keep_blas_backing(list);
            if let Some(ref src) = r.src_as {
                src.keep_blas_backing(list);
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };


            let scratch_offset = if serial { 0 } else { r.scratch_off };
            // SAFETY: open list, live resources kept on `list`, and scratch
            // is either disjoint or ordered by the previous build's barrier.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + scratch_offset,
                    },
                    None,
                );
                if serial {
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                }
            }
            if r.repeat {
                list.note_repeat_blas();
            }
        }
        if !serial {
            // SAFETY: open list. One UAV barrier completes the concurrent wave.
            unsafe { list4.ResourceBarrier(std::slice::from_ref(&uav_barrier)) };
        }
        STATS[11].fetch_add(1, Ordering::Relaxed);

        for r in wave.iter() {
            list.note_acceleration_write(&r.dest_as);
            self.publish_as_generation(r.dest_va, &r.dest_as);
        }
        self.show(list, wave.iter().map(|r| (r.dest_va, r.dest_as.shown())).collect());
        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(list, list4, r.dest_as.gpu_va, r.dest_as.size, r.postbuild);
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        // The sanitised copies, written by `SANITIZE_HLSL` in unordered
        // access, are read by the builds as their inputs: readable for them
        // (the transition waits for the writes), unordered access again after.
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, pieces the list holds.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(list, list4, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            if let Some((gpu, dst)) = list.existing_upload_space(len) {
                list.at_submit(move || {
                    // SAFETY: the upload range belongs to this recording and fits the input.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len()) };
                });
                gpu
            } else {
                let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                    // SAFETY: `plane_upload` allocated `len` writable bytes.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len()) };
                }) else {
                    crate::host::fail(format_args!("hardware RT: cannot allocate {len} bytes of BLAS staging"));
                };
                list.keep(&buf);
                // SAFETY: live upload buffer kept on `list`.
                unsafe { buf.GetGPUVirtualAddress() }
            }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute writes to VBs/IBs and prior BLAS builds
        // are visible to this batch.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB so huge static rehydrate bursts stay
        // VRAM-friendly while per-frame dynamic refit batches run in 1 wave.
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            // Resolve a refit source only after an earlier build of the same
            // guest AS has been encoded. Its host VA is part of that generation.
            if wave.iter().any(|r| r.dest_va == pb.dest_va || r.dest_va == pb.source_va) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                let source = self.as_map.read().unwrap_or_else(|e| e.into_inner())
                    .get(&pb.source_va).filter(|entry| {
                        entry.kind == AsKind::Blas && entry.allow_update && entry.update_scratch > 0
                            && (cur_base_flags & !ALLOW_COMPACT) == (entry.base_flags & !ALLOW_COMPACT)
                            && entry.geom_keys == geom_keys
                    }).cloned();
                source.map(|src_as| {
                    // Copy-on-write even when the guest updates in place.
                    // A table or TLAS can hold the native source without a HostAs reference.
                    let dest_as = self.reserve_as_generation(
                        pb.dest_va,
                        AsKind::Blas,
                        src_as.size,
                        src_as.allow_update,
                        src_as.base_flags,
                        src_as.update_scratch,
                        src_as.geom_keys.clone(),
                        src_as.num_descs,
                    ).unwrap_or_else(|| {
                        crate::host::fail(format_args!(
                            "hardware RT: cannot allocate refit BLAS at {:#x} (size {} bytes)",
                            pb.dest_va, src_as.size
                        ))
                    });
                    let uf = src_as.base_flags | PERFORM_UPDATE;
                    let us = src_as.update_scratch;
                    (src_as, dest_as, uf, us)
                })
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some(dest_as) = self.reserve_as_generation(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                    ) else {
                        crate::host::fail(format_args!(
                            "hardware RT: cannot allocate BLAS at {:#x} (result size {} bytes, scratch size {} bytes)",
                            pb.dest_va, info.ResultDataMaxSizeInBytes, info.ScratchDataSizeInBytes
                        ));
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                dest_va: pb.dest_va,
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                scratch_bytes: need_aligned,
                postbuild: pb.postbuild,
                repeat: pb.repeat,
            });
        }
        self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
    }

    /// What a BLAS request costs ([`Budget`]): a refit only when its source
    /// can be refitted.
    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    /// Encode every guest request in command order. Recovery of an evicted
    /// BLAS is host work and cannot replace or postpone a guest request.
    fn blas_work(&self, list: &HostList, bound: &mut bool, new: Vec<OwnedBuild>, single_build_call: bool) {
        let isolated = (single_build_call && new.len() == 1 && list.title_calls() == 1 && list.untouched()
            && !list.is_native_compute()).then(|| new[0].dest_va);

        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        let frame = crate::frame::current();
        let moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            if let Some(given) = budget.roll(frame) {
                MOST_RECOVERIES_PER_FRAME.fetch_max(u64::from(given), Ordering::Relaxed);
                if !waiting.is_empty() {
                    RECOVERY_BACKLOG_FRAMES.fetch_add(1, Ordering::Relaxed);
                }
                // Once a frame (#3706): the evicted BLASes an instance named
                // wait for their build again, behind those waiting; then,
                // past the BLAS budget, the least recently named go.
                let wanted = self.lru.lock().unwrap_or_else(|e| e.into_inner()).take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                let held: std::collections::HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    moved |= waiting.remove(b.dest_va).is_some();
                    lru.rebuilding.remove(&b.dest_va);
                    lru.asked(b, frame);
                }
            }
            for (_, b, job) in waiting.take(budget) {
                moved = true;
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            MOST_WAITING_RECOVERIES.fetch_max(waiting.len() as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            moved
        };
        if moved {
            // The remap table masks those waiting, names those built.
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        go.extend(new.into_iter().filter(|b| b.dest_va != 0 && !b.is_tlas).map(|b| {
            let job = self.job_of(&b);
            let bytes = input_bytes(&b);
            (b, job, bytes)
        }));
        if go.is_empty() {
            return;
        }
        let repeat = go.len() == 1 && isolated == Some(go[0].0.dest_va);
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let count = parts.len();
        let mut go = go.into_iter();
        for (k, r) in parts.into_iter().enumerate() {
            let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
            BLAS_CHUNKS.fetch_add(1, Ordering::Relaxed);
            // A marker before each chunk (diagnostics, `XORCIST_D3D12_DRED=1`):
            // a device removal among the structure builds names it (#3706).
            #[cfg(feature = "diagnostics")]
            {
                let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                let (builds, rehydrates, refits) = (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                let first = chunk.first().map_or(0, |c| c.0.dest_va);
                list.note_op(|| {
                    format!(
                        "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                         refits, {mb:.1} MB inputs, first {first:#x}",
                        k + 1
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (k, count);
            let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
            self.execute_blas_batch(list, bound, &builds, repeat);
        }
    }

    /// Promote a pending source build before the ordered copy.
    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let from = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.waiting.contains(dest) {
                drop(q);
                crate::host::fail(format_args!("hardware RT copy destination {dest:#x} has a pending build"));
            }
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                RECOVERIES_PROMOTED_FOR_COPY.fetch_add(1, Ordering::Relaxed);
            }
            from
        };
        if let Some((b, _, _)) = from {
            self.as_map_version.fetch_add(1, Ordering::Release);
            BLAS_CHUNKS.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: 1 waiting build {src:#x} (to {dest:#x})"));
            self.execute_blas_batch(list, bound, std::slice::from_ref(&b), false);
        }
    }

    /// `bound`: set when it bound a pipeline of its own (the sanitising
    /// copies; the title's is set again before its next dispatch).
    fn execute_blas_batch(&self, list: &HostList, bound: &mut bool, builds: &[OwnedBuild], repeat: bool) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();
            // These Gen9 flags only select how the same native build recipe
            // is constructed and what later operations the result permits.
            // An update, rehydrate or postbuild output has additional inputs
            // or writes and cannot use this recording-only reuse proof.
            const REPEAT_FLAGS: u32 = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY.0) as u32;
            let mut repeat = repeat && b.flags & !REPEAT_FLAGS == 0 && b.source_va == 0 && !b.is_rehydrate
                && b.postbuild.is_empty();

            // Every geometry of the title's keeps its place (`GeometryIndex`):
            // one that cannot be given is given inactive.
            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, vertex_buffer, transform3x4, .. } => {
                        repeat &= crate::gpu_va::is_mapped_domain(vertex_buffer)
                            && (index_buffer == 0 || crate::gpu_va::is_mapped_domain(index_buffer))
                            && (transform3x4 == 0 || crate::gpu_va::is_mapped_domain(transform3x4));
                        match self.prepare_triangles(list, &list4, bound, b, g, &mut stage, &mut work, was_update_req) {
                            Some((desc, staged)) => {
                                // SAFETY: prepare_triangles returned a TRIANGLES descriptor.
                                let triangles = unsafe { desc.Anonymous.Triangles };
                                repeat &= staged == 0 && (transform3x4 == 0 || triangles.Transform3x4 != 0);
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                let indexed = triangles.IndexCount != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                repeat = false;
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(list, gflags, count, start_address, stride);
                        repeat &= desc.is_some() && crate::gpu_va::is_mapped_domain(start_address);
                        let desc = desc.unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                    repeat,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A procedural geometry as the build is given it, `None` if it cannot be.
    fn prepare_aabbs(
        &self,
        list: &HostList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        // Gen9 and Windows require eight-byte alignment. The step controls
        // where each box starts, so zero and overlapping records are valid.
        let alignment = u64::from(D3D12_RAYTRACING_AABB_BYTE_ALIGNMENT);
        if !start_address.is_multiple_of(alignment) || !stride.is_multiple_of(alignment) {
            return None;
        }
        let aabb_bytes = size_of::<D3D12_RAYTRACING_AABB>() as u64;
        let input = GeometryRange::strided(start_address, count, stride, aabb_bytes)?;
        let host_aabb = input.read(list)?;
        if host_aabb == 0 || !host_aabb.is_multiple_of(alignment) {
            return None;
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    /// A triangle geometry as the build is given it, and which of its
    /// addresses are offsets into `stage` (bits: 1 vertices, 2 indices, 4
    /// transform); `None` if it cannot be given. Indices are in range of the
    /// vertex count given. Decoded and Shadow positions use
    /// [`sane_position`] or `copy_vb`; a mapped float position stream uses
    /// its native DXR format.
    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        // Bit 15 of StrideInBytes is title's winding-flip flag
        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;
        let native_input = mapped_vertex_input(vertex_buffer, vertex_format, index_format, vertex_stride);

        // Where the vertices come from: decoded into `stage` (sane already),
        // or the title's buffer on the card.
        let (mut vfmt, mut host_vb, mut vstride, vb_staged) = if vertex_format == TITLE_QUANT24_VFMT && native_input.is_none() {
            if crate::gpu_va::is_mapped_domain(vertex_buffer) {
                crate::host::fail(format_args!("quant24 vertex decoding requires the GPU VA path"));
            }
            let Some((vb_off, bias, scale, swizzle, first_pos)) =
                decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage)
            else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "hwrt: failed to decode the title's quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "hwrt: decoded the title's quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
        } else {
            // The old CPU quant24 reader also used numeric format 16.
            // A standard mapped stream uses the actual Gen9 DXGI enum.
            let vfmt = native_input.map_or_else(|| pc_vertex_format(vertex_format), |(format, _)| format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = native_input.map_or(if actual_stride != 0 { actual_stride } else { fmt_sz }, |(_, stride)| stride);
            if vfmt == DXGI_FORMAT_R10G10B10A2_UNORM && vstride != 4 {
                return None;
            }
            let input = GeometryRange::strided(
                vertex_buffer, u64::from(vertex_count), vstride, dxr_position_bytes(vfmt),
            )?;
            let host_vb = input.read(list)?;
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            (vfmt, host_vb, vstride, false)
        };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if crate::gpu_va::is_mapped_domain(index_buffer) {
                crate::host::fail(format_args!("meshlet decoding requires the GPU VA path"));
            }
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            // Decoded on the CPU: triangles out of range are `0,0,0`
            // ([`sane_triangle`]).
            let decoded = if !b.is_rehydrate {
                // A skinning update can reuse the decoded meshlet input
                // after the CPU-readable source bytes match exactly.
                self.cached_meshlet_ib(list, index_buffer, index_count, vertex_count, flip_winding)
            } else {
                // Static rehydrated BLASes are built once: pack into the
                // shared batch upload chunk without allocating per-mesh buffers.
                decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage).map(
                    |(off, n)| {
                        STATS[9].fetch_add(1, Ordering::Relaxed);
                        STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                        staged |= 2;
                        (off, n)
                    },
                )
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode title meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else if crate::gpu_va::is_mapped_domain(index_buffer)
            && matches!(DXGI_FORMAT(index_format as i32), DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
            && index_count >= 3 && index_count.is_multiple_of(3)
        {
            // Gen9 and Windows agree on the standard index layout, extent,
            // and alignment. In particular R16_UINT needs only 2-byte
            // alignment. Track the exact range of indices and retain its
            // mapping and backing through the build's GPU fence.
            let ifmt = DXGI_FORMAT(index_format as i32);
            let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2 } else { 4 };
            let input = GeometryRange::strided(index_buffer, u64::from(index_count), isize, isize)?;
            let host_ib = input.read(list)?;
            if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                return None;
            }
            (host_ib, index_count, ifmt, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let input = GeometryRange::strided(index_buffer, u64::from(icount), isize, isize)?;
                let native_input = crate::gpu_va::is_mapped_domain(index_buffer);
                let fetch = if native_input && isize == 2 { input.index_words()? } else { input };
                let host_ib = fetch.read(list)?.checked_add(input.start - fetch.start)?;
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                let mut eff_vc = vertex_count;
                // Shared terrain/patch pools sometimes pass a sub-patch
                // `vertex_count` smaller than `max_idx + 1`: widen the vertex
                // count when the same shadow buffer covers it. What the CPU
                // reads is a hint only (a buffer it cannot read, or one the
                // card writes, may hold other indices): the indices the build
                // reads are clamped on the card against the count given.
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = if was_update_req {
                    self.validated_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key).copied()
                } else {
                    None
                };
                let scanned_max = if native_input {
                    // The native bytes follow GPU ordering. A CPU alias
                    // cannot be used to infer their index range.
                    None
                } else if let Some(m) = cached_max {
                    Some(m)
                } else if title_readable(index_buffer, input.bytes()) {
                    let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                        // SAFETY: `title_readable` verified the logical index range.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .map_or(0, u32::from)
                    } else {
                        // SAFETY: `title_readable` verified the logical index range.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .unwrap_or(0)
                    };
                    if !b.is_rehydrate {
                        self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(ib_key, m);
                    }
                    Some(m)
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    if !vb_staged
                        && let Some(expanded) = GeometryRange::strided(
                            vertex_buffer, u64::from(max_idx) + 1, vstride, dxr_position_bytes(vfmt),
                        )
                        && let Some(sh_exp) = crate::shadow::find(expanded.start, expanded.bytes())
                        && sh_exp.gpu(vertex_buffer) == host_vb
                    {
                        sh_exp.refresh(list, expanded.start, expanded.bytes());
                        list.keep(&sh_exp.buffer);
                        eff_vc = exp_vc;
                    } else {
                        // Before, the whole geometry was left out (and those
                        // after it took its `GeometryIndex`): now only its
                        // triangles past the vertex count degenerate.
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "hwrt: BLAS index past the vertex count; those triangles degenerate"
                            );
                        }
                    }
                }
                // The build's indices: the title's copied on the card, each
                // triangle naming a vertex at or past `eff_vc` made `0,0,0`.
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let dst = self.work(list, work, u64::from(tris) * 12)?;
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices"));
                self.sanitize(list4, &self.clamp_ib_pso, host_ib, dst, tris, eff_vc, u32::from(isize == 4));
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        // Mapped Gen9 float2/float3 has the Windows byte layout. Keep the guest
        // stride and let DXR apply Transform3x4 to the original positions.
        // Clipping before the transform can discard a valid triangle.
        // A zero guest stride repeats one position at every vertex index.
        // The native zero-stride build removed the device on RTX. Expand
        // that one position bit for bit and preserve the original topology:
        // distinct indices at the same position can separate in an update.
        let broadcast = native_input.is_some_and(|(_, stride)| stride == 0);
        if !vb_staged && (broadcast || (native_input.is_none() && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT)))
        {
            if !broadcast && vcount_eff > SANITIZE_MOST {
                return None;
            }
            let output_stride = if broadcast { dxr_position_bytes(vfmt) } else { 12 };
            let size = u64::from(vcount_eff) * output_stride;
            let dst = match self.work(list, work, size) {
                Some(dst) => dst,
                None if broadcast => crate::host::fail(format_args!("cannot allocate {size} bytes for a zero-stride DXR vertex stream")),
                None => return None,
            };
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            for first in (0..vcount_eff).step_by(SANITIZE_MOST as usize) {
                self.sanitize(list4, &self.copy_vb_pso, host_vb, dst + u64::from(first) * output_stride,
                    (vcount_eff - first).min(SANITIZE_MOST), vstride as u32, components);
            }
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            if !broadcast {
                vfmt = DXGI_FORMAT_R32G32B32_FLOAT;
            }
            (host_vb, vstride) = (dst, output_stride);
        }

        let host_tx = if let Some(input) = GeometryRange::strided(transform3x4, 1, 0, 48) {
            if let Some(tx) = input.read(list) {
                if tx.is_multiple_of(u64::from(D3D12_RAYTRACING_TRANSFORM3X4_BYTE_ALIGNMENT)) {
                    tx
                } else if !crate::gpu_va::is_mapped_domain(transform3x4) && title_readable(transform3x4, 48) {
                    let tx_off = align_stage(stage);
                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                    let slice = unsafe { std::slice::from_raw_parts(transform3x4 as *const u8, 48) };
                    stage.extend_from_slice(slice);
                    staged |= 4;
                    tx_off
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    /// `bound`: set when it bound a pipeline of its own (the title's are set
    /// again before its next dispatch, `crate::list::external`).
    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &OwnedBuild) {
        use crate::host::fail;

        const UPDATE: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        const ALLOW_UPDATE: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;

        if !b.is_tlas {
            self.execute_blas_batch(list, bound, std::slice::from_ref(b), false);
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            fail(format_args!("TLAS {:#x} requires a native DXR command list", b.dest_va));
        };
        if b.dest_va == 0 {
            fail(format_args!("TLAS destination is null"));
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let flags = pc_build_flags(b.flags, want_compaction);
        let base_flags = flags & !UPDATE;
        let allow_update = base_flags.contains(ALLOW_UPDATE);
        let source = if flags.contains(UPDATE) {
            let source = self.as_map.read().unwrap_or_else(|e| e.into_inner()).get(&b.source_va).cloned();
            let Some(source) = source.filter(|source|
                source.kind == AsKind::Tlas && source.allow_update && source.num_descs == b.num_descs
                    && source.base_flags & !ALLOW_UPDATE.0 == base_flags.0 & !ALLOW_UPDATE.0)
            else {
                fail(format_args!("TLAS update {:#x} has no compatible source at {:#x}", b.dest_va, b.source_va));
            };
            if list.is_native_compute() {
                fail(format_args!("TLAS update {:#x} requires an ordered Direct submission", b.dest_va));
            }
            if source.built_on_compute() {
                list.note_acceleration_read(&source);
            }
            Some(source)
        } else {
            None
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            let n = b.num_descs;
            if n > 0 && b.instance_descs_va == 0 {
                fail(format_args!("TLAS {:#x} has {n} instances without a GPU address", b.dest_va));
            }
            // The submission-time remap must retain the BLAS snapshot on
            // this result even if the guest VA is already being rerecorded.
            let result = Arc::new(OnceLock::<Arc<HostAs>>::new());
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if n > 0 {
                let ibytes = u64::from(n) * 64;
                let Some(src_gpu) = crate::shadow::geometry_read(list, b.instance_descs_va, ibytes) else {
                    fail(format_args!("TLAS {:#x} cannot resolve {n} instance descriptors at {:#x}", b.dest_va, b.instance_descs_va));
                };
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                // Instances of this build's own: another list's remap, or
                // another execution of this one in flight, never writes them.
                let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                    fail(format_args!("TLAS {:#x} cannot allocate {ibytes} bytes for instance remap", b.dest_va));
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings!
                // Reused in cached CPU RAM while the snapshot is still live,
                // then copied into the upload chunk (zero WC memory reads).
                let approx_blas = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len()
                    + self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.len()
                    + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
                let table_bytes = u64::from(cap) * 16;
                // The marks of the BLASes its instances name (#3706): a
                // word per slot, copied back, read when the list is reset.
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    fail(format_args!("TLAS {:#x} cannot allocate BLAS feedback", b.dest_va));
                };
                let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                    fail(format_args!("TLAS {:#x} cannot allocate BLAS feedback readback", b.dest_va));
                };
                let given: Arc<Mutex<Option<Arc<BlasRefs>>>> = Arc::new(Mutex::new(None));
                let given_fill = given.clone();
                let result = result.clone();
                let Some(table_buf) = list.plane_upload(table_bytes, (0, 0), move |dst_ptr| {
                    let Some(mgr) = manager() else { return };
                    let t0 = std::time::Instant::now();
                    let refs = mgr.fill_blas_table(cap, dst_ptr as *mut [u64; 2]);
                    *given_fill.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
                    let old = match result.get() {
                        Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs),
                        None => Some(refs),
                    };
                    if let Some(old) = old {
                        retire(old);
                    }
                    STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }) else {
                    fail(format_args!("TLAS {:#x} cannot allocate its BLAS remap table", b.dest_va));
                };
                list.keep(&table_buf);
                let stamp = self.lru.lock().unwrap_or_else(|e| e.into_inner()).submit(crate::frame::current());
                list.keep(&readback);
                list.hold(Box::new(Feedback { stamp, cap, readback: Some(readback.clone()), bucket: rb_bucket, table: given }));

                let stats_buf = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    pool.stats.clone()
                };

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                // SAFETY: open list, live buffers kept on list, the title's binding is set again after it (`bound`).
                unsafe {
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, used_va);
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    list4.ResourceBarrier(&[
                        inst_to_read,
                        crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                    list4.ResourceBarrier(&[crate::host::transition(
                        &used_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                *bound = true;
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: n,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let (capacity, scratch, update_scratch) = if let Some(source) = &source {
                (source.size, source.update_scratch, source.update_scratch)
            } else {
                let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                // SAFETY: the inputs contain the validated count and a live GPU address.
                unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
                if info.ResultDataMaxSizeInBytes == 0 {
                    fail(format_args!("host rejected TLAS {:#x} prebuild inputs", b.dest_va));
                }
                (info.ResultDataMaxSizeInBytes, info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes)
            };
            let Some((_, scratch_va)) = self.lease(list, scratch) else {
                fail(format_args!("cannot allocate {scratch} scratch bytes for TLAS {:#x}", b.dest_va));
            };
            let Some(dest_as) = self.reserve_as_generation(
                b.dest_va,
                AsKind::Tlas,
                capacity,
                allow_update,
                base_flags.0,
                if allow_update { update_scratch } else { 0 },
                Vec::new(),
                inputs.NumDescs,
            ) else {
                fail(format_args!("cannot allocate TLAS backing at {:#x}", b.dest_va));
            };
            assert!(result.set(dest_as.clone()).is_ok(), "one backing per recorded TLAS build");
            if list.is_native_compute() && n == 0 && b.postbuild.is_empty() {
                dest_as.compute_build.store(true, Ordering::Release);
            }
            list.note_acceleration_write(&dest_as);
            let source_va = source.as_ref().map_or(0, |source| source.gpu_va);
            if !list.is_native_compute() {
                let dest_as = dest_as.clone();
                let guest_source = b.source_va;
                list.at_submit(move || {
                    if let Some(source) = &source
                        && !source.tlas_submitted.load(Ordering::Acquire)
                    {
                        fail(format_args!("TLAS update source {guest_source:#x} was not issued before its consumer"));
                    }
                    dest_as.tlas_submitted.store(true, Ordering::Release);
                });
            } else {
                list.hold(Box::new(dest_as.clone()));
            }

            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: source_va,
                        ScratchAccelerationStructureData: scratch_va,
                    },
                    None,
                );
                if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            self.publish_as_generation(b.dest_va, &dest_as);
            self.emit_postbuild(list, &list4, dest_as.gpu_va, capacity, &b.postbuild);
            if source_va != 0 {
                TLAS_REFITS.fetch_add(1, Ordering::Relaxed);
            }
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            // Only a list running the instance remapper owns the Direct
            // statistics buffer. A zero-instance build has no remap and
            // may run on Compute concurrently with that Direct work.
            {
                let (remap_matched, remap_missed, first_missed_blas) = if n == 0 {
                    (0, 0, 0)
                } else {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                    return;
                }
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(
                    tlas_builds = tlas_n,
                    tlas_refits = TLAS_REFITS.load(Ordering::Relaxed),
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (pc_type, bytes) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    let Some(sh) = crate::shadow::find(dest_va, 8) else {
                        continue;
                    };
                    sh.refresh(list, dest_va, 8);
                    sh.gpu_writes(list, dest_va, 8);
                    list.keep(&sh.buffer);
                    // SAFETY: live buffer.
                    let at = unsafe { sh.buffer.GetGPUVirtualAddress() } + sh.offset(dest_va);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; the shadow buffer is written by
                    // copies here as below (common state, promoted).
                    unsafe { list4.WriteBufferImmediate(2, words.as_ptr(), None) };
                    #[cfg(feature = "diagnostics")]
                    crate::dxr::note_answer("hardware", if info_type == 0 { "compacted" } else { "current" }, None, [size, 0, 0]);
                    continue;
                }
                PostbuildAnswer::Host(t, bytes) => (t, bytes),
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes(list, dest_va, bytes);
            list.keep(&sh.buffer);
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            // SAFETY: open list, live buffers kept on list.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[to_src]);
                list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[to_uav]);
            }
        }
    }

    fn execute_copy(&self, list: &HostList, dest: u64, src: u64, mode: NativeAsCopy) {
        use crate::host::fail;

        let Some(source) = self.as_map.read().unwrap_or_else(|e| e.into_inner()).get(&src).cloned()
        else {
            fail(format_args!("hardware RT {mode:?} source {src:#x} has no native acceleration structure"));
        };
        let Some(native_mode) = mode.native(source.base_flags) else {
            fail(format_args!("hardware RT COMPACT source {src:#x} lacks ALLOW_COMPACTION"));
        };
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            fail(format_args!("hardware RT {mode:?} needs a native DXR command list"));
        };
        if source.kind == AsKind::Tlas {
            if mode != NativeAsCopy::Clone || list.is_native_compute() || dest == 0 || dest == src {
                fail(format_args!("hardware RT TLAS {mode:?} {src:#x} to {dest:#x} requires a distinct destination and ordered Direct CLONE"));
            }
            self.clone_tlas(list, &list4, dest, src, source);
            return;
        }
        // The source allocation is an upper bound for both modes. Actual
        // COMPACT sizing requires the native postbuild result.
        let Some(new) = self.allocate_as(
            dest,
            AsKind::Blas,
            source.size,
            source.allow_update,
            source.base_flags,
            source.update_scratch,
            source.geom_keys.clone(),
            source.num_descs,
            mode == NativeAsCopy::Compact,
        ) else {
            fail(format_args!("hardware RT {mode:?} could not allocate destination {dest:#x}"));
        };

        // A copy may reuse BLAS storage. Publish a new native generation so
        // already recorded readers keep their backing, and later TLAS
        // builds resolve this address to the replacement.
        {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if map.get(&dest).is_some_and(|old| old.kind != AsKind::Blas) {
                drop(map);
                drop(lru);
                fail(format_args!("hardware RT BLAS {mode:?} destination {dest:#x} has a TLAS identity"));
            }
            lru.keep_snapshot(dest, crate::frame::current());
            map.insert(dest, new.clone());
        }
        if crate::pagemap::on() {
            crate::pagemap::declare(dest, source.size, crate::pagemap::ACCEL);
        }

        // Hold both physical buffers and their memory charges until this
        // recording's final GPU execution completes.
        let source_gpu = source.gpu_va;
        list.hold(Box::new(source.shown()));
        list.hold(Box::new(new.shown()));
        // SAFETY: the distinct resources are AS-state buffers and are held
        // by the list. The UAV barriers order the producer and consumers.
        unsafe { native_copy_as(&list4, new.gpu_va, source_gpu, native_mode) };
        list.note_acceleration_write(&new);

        let shown = new.shown();
        list.at_submit(move || {
            let Some(mgr) = manager() else {
                fail(format_args!("native AS manager missing at {mode:?} submission"));
            };
            if !mgr.publish_copy(dest, src, source_gpu, shown.clone()) {
                fail(format_args!("hardware RT {mode:?} {src:#x} to {dest:#x} lacks the recorded source in submission order"));
            }
        });
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }

    fn clone_tlas(&self, list: &HostList, list4: &ID3D12GraphicsCommandList4, dest: u64, src: u64, source: Arc<HostAs>) {
        use crate::host::fail;

        let clone = self.reserve_as_generation(dest, AsKind::Tlas, source.size, source.allow_update,
            source.base_flags, source.update_scratch, Vec::new(), source.num_descs).unwrap_or_else(|| {
            fail(format_args!("hardware RT could not allocate TLAS CLONE destination {dest:#x}"))
        });
        // SAFETY: the two AS allocations are distinct and the submission
        // callback below owns both until this recording retires.
        unsafe { native_copy_as(list4, clone.gpu_va, source.gpu_va, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
        if source.built_on_compute() {
            list.note_acceleration_read(&source);
        }
        list.note_acceleration_write(&clone);
        self.publish_as_generation(dest, &clone);
        list.at_submit(move || {
            if !source.tlas_submitted.load(Ordering::Acquire) {
                fail(format_args!("TLAS CLONE source {src:#x} was not issued before its consumer"));
            }
            // CLONE fixes self-pointers, but retains the native BLAS addresses.
            // Copy their leases from the source generation at each Execute.
            let refs = source.refs.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if source.num_descs != 0 && refs.is_none() {
                fail(format_args!("TLAS CLONE source {src:#x} is missing its BLAS references"));
            }
            let old = std::mem::replace(&mut *clone.refs.lock().unwrap_or_else(|e| e.into_inner()), refs);
            if let Some(old) = old {
                retire(old);
            }
            clone.tlas_submitted.store(true, Ordering::Release);
        });
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
}

/// SAFETY: use an open direct list and nonoverlapping live AS-state
/// resources sized for the mode. They must survive the execution fence.
unsafe fn native_copy_as(
    list: &ID3D12GraphicsCommandList4,
    dest: u64,
    src: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
) {
    let order = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: preconditions are on the caller; the barriers order AS reads
    // and writes before and after the driver's opaque copy.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&order));
        list.CopyRaytracingAccelerationStructure(dest, src, mode);
        list.ResourceBarrier(std::slice::from_ref(&order));
    }
}

static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();

/// Scratch and feedback buffers already returned by their recording.
/// Only inspect an initialized manager, since its own allocations can retry.
pub(crate) fn release_idle_leases() -> u64 {
    let Some(mgr) = MGR.get().and_then(Option::as_ref) else { return 0 };
    let mut bytes = 0;
    for pool in [&mgr.leases, &mgr.readbacks] {
        let Ok(mut pool) = pool.try_lock() else { continue };
        bytes += std::mem::take(&mut pool.free_bytes);
        let idle = std::mem::take(&mut pool.free);
        drop(pool);
        drop(idle);
    }
    bytes
}

fn manager() -> Option<&'static HwRtManager> {
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "XORCIST_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `xorcist-hle` (`XboxBvhBuilder.dll`) and `xorcist-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_buffer,
                    vertex_stride,
                    ..
                } => {
                    let native_input = mapped_vertex_input(vertex_buffer, vertex_format, index_format, vertex_stride);
                    let vfmt = native_input.map_or_else(|| pc_vertex_format(vertex_format), |(format, _)| format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    if vfmt == DXGI_FORMAT_R10G10B10A2_UNORM && native_input.is_some_and(|(_, stride)| stride != 4) {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if let Some((_, stride)) = native_input {
                                        if stride == 0 { dxr_position_bytes(vfmt) } else { stride }
                                    } else if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || !stride.is_multiple_of(u64::from(D3D12_RAYTRACING_AABB_BYTE_ALIGNMENT)) {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
    #[cfg(feature = "diagnostics")]
    crate::dxr::note_answer(
        "hardware",
        "prebuild",
        crate::dxr::shape_key(inputs as u64),
        [out.result_data_max_size, out.scratch_data_size, out.update_scratch_data_size],
    );
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    /// Written as a constant (`WriteBufferImmediate`, two dwords): a size.
    Size(u64),
    /// Emitted by the host and copied: this type, this many bytes.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// The compacted and current sizes are the size told at prebuild
/// ([`told_size`]), as the title's own builder path answers them
/// (`XORCIST_BVH_SIZE_ANSWER`, on by default): the title copies the
/// structure into memory of that size and places what follows after it.
/// The host's own numbers are another card's layout, with no promise of
/// being a multiple of 256, and nothing of the title's structure memory is
/// read on this path (the host holds the structures), so only the
/// placement they cause matters (#3706: misaligned views on NVIDIA).
fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    use crate::host::fail;

    let Some(mode) = NativeAsCopy::guest(mode) else {
        fail(format_args!("hardware RT AS copy mode {mode:#x} has no native translation"));
    };
    if list.is_null() || dest_va == 0 || src_va == 0 || dest_va == src_va
        || !dest_va.is_multiple_of(256) || !src_va.is_multiple_of(256)
    {
        fail(format_args!("invalid hardware RT {mode:?} addresses {src_va:#x} to {dest_va:#x}"));
    }
    let op = HwRtOp::Copy { dest: dest_va, src: src_va, mode };
    if !crate::list::external(list, Box::new(move |host| execute_op(host, op))) {
        fail(format_args!("hardware RT {mode:?} has no command recording"));
    }
}

/// Executes a recorded `HwRtOp` on a real `HostList` (now, or in the title
/// list's order with `XORCIST_THIN=1`: `crate::list::external`). Whether it
/// bound a pipeline of its own.
pub(crate) fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else {
        if let HwRtOp::Copy { mode, .. } = op {
            crate::host::fail(format_args!("hardware RT {mode:?} needs native DXR support"));
        }
        return false;
    };
    let mut bound = false;
    let _span = crate::timeline::span("hwrt: an op");
    // In the trail a device loss prints (`crate::host::log_removal_context`):
    // our own work on the card, beside the title's.
    crate::host::trail(|| match &op {
        HwRtOp::Build(builds) => {
            let tlas = builds.iter().filter(|b| b.is_tlas).count();
            let rehydrates = builds.iter().filter(|b| b.is_rehydrate).count();
            format!(
                "hardware RT: {} structure builds recorded ({tlas} TLAS, {rehydrates} rehydrates), list {:#x}",
                builds.len(),
                std::ptr::from_ref(list) as usize
            )
        }
        HwRtOp::Copy { dest, src, mode } => {
            format!("hardware RT: structure copy recorded {src:#x} to {dest:#x} ({mode:?})")
        }
    });
    match op {
        HwRtOp::Build(builds) => {
            // A marker before each piece of our own work on the card
            // (diagnostics, `XORCIST_D3D12_DRED=1`): a device removal among
            // the structure builds names them (#3706: none of the title's
            // commands was among those a removal stopped). BLAS work goes
            // in chunks with markers of their own (`blas_work`).
            let single_build_call = builds.len() == 1;
            let mut run: Vec<OwnedBuild> = Vec::new();
            for b in builds {
                if !b.is_tlas {
                    run.push(b);
                    continue;
                }
                // Encode the earlier guest BLAS requests before the TLAS.
                mgr.blas_work(list, &mut bound, std::mem::take(&mut run), false);
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| format!("hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"));
                }
                mgr.execute_build(list, &mut bound, &b);
            }
            if !run.is_empty() {
                mgr.blas_work(list, &mut bound, run, single_build_call);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(list, dest, src, mode);
        }
    }
    bound
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let entry = mgr.as_map.read().unwrap_or_else(|e| e.into_inner())
            .get(&console_tlas_va).filter(|entry| entry.kind == AsKind::Tlas).cloned();
        if let Some(entry) = entry {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            // The root view consumes the native TLAS and the generations of
            // the BLASes it names. A replacement at the guest VA must not
            // retire those dependencies while this recording can still run.
            // Low tags 1 and 2 are the same list's buffer preparation keys.
            // Native AS GPU addresses are 256-byte aligned.
            let gpu_va = entry.gpu_va;
            if list.first_use(gpu_va as usize | 3) {
                if list.is_native_compute() || entry.built_on_compute() {
                    list.note_acceleration_read(&entry);
                }
                list.hold(Box::new(entry));
            }
            return gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// A bounded native descriptor captures the actual requested generation.
/// Its slot and backing are kept through this execution's native fence.
pub(crate) fn tlas_binding(console_tlas_va: u64) -> Option<TlasBinding> {
    if console_tlas_va == 0 {
        return None;
    }
    let map = manager()?.as_map.read().unwrap_or_else(|e| e.into_inner());
    let address = map.0.get(&console_tlas_va)?;
    Some(TlasBinding { publication: address.publication.as_ref()?.clone(), resolved: OnceLock::new() })
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return Some((entry.gpu_va, entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    if len == 0 || !requested() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    if crate::pagemap::on() {
        crate::pagemap::undeclare(lo, len as u64);
    }
    let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    map.retain(|&va, _| !(lo <= va && va < hi));
    let mut removed = before - map.len();
    drop(map);
    mgr.hide(|va| lo <= va && va < hi);
    // Requests waiting for a structure there go with it.
    removed += mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.retain(|va| !(lo <= va && va < hi));
    // Nor are those evicted built again.
    mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).forget(|va| lo <= va && va < hi);
    let stale = {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ibs.forget(lo, hi)
    };
    drop(stale);
    {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        vibs.retain(|&(ib_va, ..), _| !(lo <= ib_va && ib_va < hi));
    }
    if removed > 0 {
        mgr.as_map_version.fetch_add(1, Ordering::Release);
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}


#[cfg(test)]
mod differential;

#[cfg(test)]
mod tests {
    use super::{FAR_BITS, LEASE_MIN, LEASE_SPARE, LeasePool, NAN_BITS, SANITIZE_HLSL, lift_class, sane_position, sane_triangle};
    use super::{Backlog, BlasJob, Budget, Caps, Remap, chunks, remap_lookup, table_entries};
    use std::collections::HashSet;
    use xorcist_shader::emit::RayQueries;

    const SMALL: Caps = Caps { builds: 2, bytes: 100, refits: 3 };

    #[test]
    fn blas_geometry_ranges_exclude_trailing_stride_and_preserve_alias_addresses() {
        use super::GeometryRange;
        let tile = crate::pagebuf::TILE;
        let source = GeometryRange::strided(tile - 56, 2, 32, 24).unwrap();
        assert_eq!(source, GeometryRange { start: tile - 56, end: tile });
        assert_eq!(source.bytes(), 56);
        assert_eq!(GeometryRange::strided(tile - 16, 1, 0, 48).unwrap().end, tile + 32);
        assert_ne!(source, GeometryRange::strided(2 * tile - 56, 2, 32, 24).unwrap());
        assert_eq!(GeometryRange::strided(tile, 3, 0, 24).unwrap().bytes(), 24);
    }

    #[test]
    fn blas_geometry_ranges_check_overflow_and_exclude_adjacent_halfwords() {
        use super::GeometryRange;
        let tile = crate::pagebuf::TILE;
        let indices = GeometryRange::strided(tile - 2, 3, 2, 2).unwrap();
        assert_eq!(indices, GeometryRange { start: tile - 2, end: tile + 4 });
        assert_eq!(indices.index_words().unwrap(), GeometryRange { start: tile - 4, end: tile + 4 });
        let last = GeometryRange::strided(tile - 8, 3, 2, 2).unwrap();
        assert_eq!(last.end, tile - 2);
        let last = GeometryRange::strided(tile - 6, 3, 2, 2).unwrap();
        assert_eq!(last, GeometryRange { start: tile - 6, end: tile });
        assert_eq!(GeometryRange::strided(tile, 0, 1, 1), None);
        assert_eq!(GeometryRange::strided(tile, 1, 1, 0), None);
        assert_eq!(GeometryRange::strided(0, 1, 1, 1), None);
        assert_eq!(GeometryRange::strided(tile, 3, u64::MAX, 1), None);
        assert_eq!(GeometryRange::strided(u64::MAX - 1, 1, 0, 1).unwrap().index_words(), None);
        assert_eq!(GeometryRange::strided(u64::MAX - 2, 1, 0, 3), None);
    }

    #[test]
    fn blas_geometry_ranges_ignore_alpha_in_packed_positions() {
        use super::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT, GeometryRange, dxr_position_bytes};
        let tile = crate::pagebuf::TILE;
        for (format, stride) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, 3),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 6),
            (DXGI_FORMAT_R10G10B10A2_UNORM, 4),
        ] {
            let range = GeometryRange::strided(tile - 3 * stride, 3, stride, dxr_position_bytes(format)).unwrap();
            assert_eq!(range.end, tile, "format {format:?}");
        }
    }

    /// #3706: every size the title is told, at prebuild and after a build,
    /// is a multiple of 256, so what the title places after a structure
    /// keeps its alignment, whatever the host's own numbers are.
    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        use super::{PostbuildAnswer, postbuild_answer, told_size};
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256, "{host:#x} -> {told:#x}");
            for kind in [0, 3] {
                assert_eq!(postbuild_answer(kind, host), PostbuildAnswer::Size(told), "kind {kind}");
            }
        }
        // A compacted size is never more than the size told at prebuild.
        assert_eq!(postbuild_answer(0, told_size(1000)), PostbuildAnswer::Size(told_size(1000)));
        assert!(matches!(postbuild_answer(2, 0x1234), PostbuildAnswer::Host(_, 16)));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        // A newer request for one waiting keeps its first place.
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new(), "the frame's budget is spent");
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), [(3, 3), (4, 40)]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        // 2 does not fit after 1; 3 would, but does not pass it.
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2], "alone in its frame, whatever its size");
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some(1));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        // 0x2000 has an old structure but its new build waits; 0x3000 has none yet.
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0], "the table keeps alive only what it names");
        // Built: named again.
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(super::REMAP_HLSL.contains("not_ready = !found;"));
        assert!(super::REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code = crate::host::compile(super::REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(chunks(&[60, 60, 30, 10, 500, 1], 4, 100), [0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [[0.0, -0.0, 1.0], [1e10, -1e10, 5e9], [f32::MIN_POSITIVE, -3.5, 123_456.78]];
        for p in kept {
            assert_eq!(sane_position(p).map(f32::to_bits), p.map(f32::to_bits), "{p:?} kept as is");
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [[f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0], [0.0, 0.0, f32::NAN], [far, 0.0, 0.0], [0.0, -far, 0.0], [1.0, 2.0, -3e38]] {
            let s = sane_position(p);
            assert!(s.iter().all(|c| c.to_bits() == NAN_BITS), "{p:?} becomes NaN (an inactive triangle), got {s:?}");
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0], "one index at the count");
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0], "no vertex: degenerate");
        // A buffer keeps one triangle per triangle: `PrimitiveIndex` stays.
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib.chunks(3).map(|t| sane_triangle([t[0], t[1], t[2]], 6)).collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn the_card_copies_follow_the_cpu_rules_and_compile() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"), "copy_vb compares FAR_BITS");
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"), "copy_vb writes NAN_BITS");
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb")] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
    }

    #[test]
    fn the_meshlet_cache_releases_cold_buffers_and_keeps_hot_ones() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(4 * allocation);
        let generation = cache.generation;
        let key = |va| (va, 3, 3, false);
        for i in 1..=4 {
            assert!(cache.insert(key(i), i, allocation, i, generation).is_empty());
        }
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.insert(key(5), 5, allocation, 5, generation), [2]);
        assert!(cache.get(&key(2), 5).is_none());
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.get(&key(3), 5), Some(&3));
        assert_eq!(cache.get(&key(4), 5), Some(&4));
        assert_eq!(cache.insert(key(6), 6, allocation, 5, generation), [6]);
        assert!(cache.get(&key(6), 5).is_none());
        assert_eq!(cache.bytes, 4 * allocation);
    }

    fn meshlet_fixture() -> [u32; 16] {
        let mut words = [0; 16];
        words[0] = 1; // One 16-byte meshlet header at byte 12.
        words[1] = 1; // One packed triangle at byte 28.
        words[7] = (2 << 14) | (1 << 7);
        words[8] = 1 << 16; // uint16 vertex indices 0, 1, 2 at byte 32.
        words[9] = 2;
        words
    }

    #[test]
    fn meshlet_input_versions_include_each_decoder_dependency() {
        let mut fixture = meshlet_fixture();
        let ib = fixture.as_ptr() as u64;
        let observe = |previous| {
            let layout = super::meshlet_layout(ib, 3, 5).unwrap();
            super::MeshletInput::capture(ib, layout, previous).unwrap()
        };
        let original = observe(None);
        assert!(original == observe(Some(&original)));
        let mut stage = Vec::new();
        original.decode(ib, 5, false, &mut stage);
        assert_eq!(stage, [0, 0, 1, 0, 2, 0]);
        let mut direct = Vec::new();
        super::decode_title_meshlet_ib(ib, 3, 5, false, &mut direct).unwrap();
        assert_eq!(direct, stage);

        fixture[9] = 3;
        std::hint::black_box(&fixture);
        let changed_indices = observe(Some(&original));
        assert!(changed_indices != original);
        assert!(!original.matches(ib, original.layout));
        assert!(changed_indices.matches(ib, changed_indices.layout));
        stage.clear();
        changed_indices.decode(ib, 5, false, &mut stage);
        assert_eq!(stage, [0, 0, 1, 0, 3, 0]);

        fixture[7] = (1 << 14) | (2 << 7);
        assert!(observe(Some(&changed_indices)) != changed_indices);
        fixture[7] = (2 << 14) | (1 << 7);
        fixture[4] = 1; // Header m1 changes the base vertex lookup.
        let changed_header = observe(Some(&changed_indices));
        assert!(changed_header != changed_indices);
        stage.clear();
        changed_header.decode(ib, 5, true, &mut stage);
        assert_eq!(stage, [0, 0, 3, 0, 1, 0]);
        std::hint::black_box(&fixture);
    }

    #[test]
    #[ignore = "requires a native D3D12 test device"]
    fn native_meshlet_cache_reuses_only_an_exact_cpu_input_version() {
        let host = crate::host::host().expect("native D3D12 test device");
        let mgr = super::manager().expect("native DXR 1.1 test device");
        let mut fixture = Box::new(meshlet_fixture());
        let ib = fixture.as_ptr() as u64;
        let list = host.new_list().unwrap();
        let make = || {
            let (gpu_va, count) = mgr.cached_meshlet_ib(&list, ib, 3, 4, false).unwrap();
            assert_eq!(count, 3);
            let cache = mgr.decoded_ibs.read().unwrap();
            let entry = cache.get(&(ib, 3, 4, false), crate::frame::current()).unwrap();
            assert_eq!(entry.gpu_va, gpu_va);
            entry.clone()
        };

        let before = make();
        assert_eq!(before.gpu_va, make().gpu_va);
        fixture[9] = 3;
        std::hint::black_box(&fixture);
        let after = make();
        assert_ne!(before.gpu_va, after.gpu_va);
        assert_eq!(after.gpu_va, make().gpu_va);

        let readback = host.read_back(16).unwrap();
        // SAFETY: two live GPU-visible upload buffers and a live readback.
        unsafe {
            list.list.CopyBufferRegion(readback.resource(), 0, &before.buffer, 0, 6);
            list.list.CopyBufferRegion(readback.resource(), 8, &after.buffer, 0, 6);
        }
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason().unwrap() };
        // SAFETY: the waited GPU list wrote both 6-byte results.
        let before = unsafe { readback.data().cast::<[u16; 3]>().read_unaligned() };
        let after = unsafe { readback.data().add(8).cast::<[u16; 3]>().read_unaligned() };
        assert_eq!(before, [0, 1, 2]);
        assert_eq!(after, [0, 1, 3]);
        mgr.decoded_ibs.write().unwrap().forget(ib, ib + 1);
        eprintln!("native copied meshlet indices at one guest VA: {before:?} -> {after:?}");
    }

    #[test]
    fn the_meshlet_cache_releases_freed_ranges_and_skips_unusable_misses() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(2 * allocation);
        let key = (64, 3, 3, false);
        let generation = cache.generation;
        assert!(cache.insert(key, 1, allocation, 1, generation).is_empty());
        assert_eq!(cache.forget(64, 128), [1]);
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.insert(key, 2, allocation, 2, generation), [2]);
        assert_eq!(cache.insert(key, 3, 3 * allocation, 2, cache.generation), [3]);
        assert!(cache.get(&key, 2).is_none());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        // Two builds in flight (two lists): neither finds a spare, both make
        // their own.
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        // The first list is reset: its piece is the next build's.
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None, "another size: not that piece");
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None, "taken: not handed out again");
        // Past the spare bound a piece given back is let go.
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4), "over the spare bound: let go");
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn a_program_is_counted_by_how_many_of_its_loops_were_lifted() {
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries { found, lifted, ..Default::default() };
        assert_eq!(lift_class(&RayQueries::default()), None, "no traversal loop: not counted");
        assert_eq!(lift_class(&q([2, 3], [2, 3])), Some(0), "all lifted");
        assert_eq!(lift_class(&q([2, 3], [1, 3])), Some(1), "partly");
        assert_eq!(lift_class(&q([0, 4], [0, 0])), Some(2), "none: the software walk");
    }

    // --- BLAS budget, least recently used out (#3706) ---

    use super::{AsKind, BlasLru, BlasMemory, HwRtManager, Ledger, LiveBlas, OwnedBuild, OwnedGeometry, blas_budget, marked};

    fn blas(dest: u64, flags: u32) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: vec![(0x2000, 0)],
        }
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter().map(|&k| LiveBlas { keys: vec![k], bytes: 100 }).collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    #[ignore = "requires a native D3D12 and DXR 1.1 test device"]
    fn work_allocations_do_not_exceed_the_leased_buffer() {
        let host = crate::host::host().expect("native D3D12 test device");
        let (adapter, software) = host.adapter_name().expect("adapter identity");
        assert!(!software, "scratch regression requires hardware: {adapter}");
        if let Ok(requested) = std::env::var("XORCIST_ADAPTER") {
            assert!(adapter.to_lowercase().contains(&requested.to_lowercase()), "selected {adapter}, requested {requested}");
        }
        eprintln!("scratch regression adapter: {adapter}");
        let mgr = super::manager().expect("native DXR 1.1 test device");
        let list = host.new_list().unwrap();
        let mut work = super::Work::default();
        let first = mgr.work(&list, &mut work, (5 << 20) - 1).unwrap();
        let (buffer, base, capacity) = work.piece.as_ref().unwrap();
        // SAFETY: the list holds this live buffer.
        assert_eq!(*capacity, unsafe { buffer.GetDesc().Width });
        assert_eq!(first, *base);
        assert_eq!(*capacity, 5 << 20);
        let first_buffer = buffer.clone();
        let second = mgr.work(&list, &mut work, 1 << 20).unwrap();
        let (second_buffer, second_base, second_capacity) = work.piece.as_ref().unwrap();
        assert_ne!(&first_buffer, second_buffer);
        assert_eq!(second, *second_base);
        assert_eq!(*second_capacity, 4 << 20);
        let second_buffer = second_buffer.clone();
        let third = mgr.work(&list, &mut work, 17).unwrap();
        assert_eq!(third, second + (1 << 20));
        assert!(third.is_multiple_of(16));
        let fourth = mgr.work(&list, &mut work, (3 << 20) - 32).unwrap();
        assert_eq!(fourth, third + 32);
        let fifth = mgr.work(&list, &mut work, 1).unwrap();
        let (last_buffer, last_base, _) = work.piece.as_ref().unwrap();
        assert_ne!(&second_buffer, last_buffer);
        assert_eq!(fifth, *last_base);
    }

    #[test]
    fn only_small_blas_allocations_use_compact_pages() {
        assert!(HwRtManager::compact_blas_enabled(AsKind::Blas, 32 << 10));
        assert!(HwRtManager::compact_blas_enabled(AsKind::Blas, super::COMPACT_PAGE_BYTES / 2));
        assert!(!HwRtManager::compact_blas_enabled(AsKind::Tlas, 32 << 10));
        assert!(!HwRtManager::compact_blas_enabled(AsKind::Blas, (super::COMPACT_PAGE_BYTES / 2) + 256));
    }

    #[test]
    fn the_budget_is_a_tenth_of_the_cards_capped_at_1_5_gb() {
        assert_eq!(blas_budget(0), 256 << 20, "unknown: the least");
        assert_eq!(blas_budget(10_000 << 20), 1000 << 20);
        assert_eq!(blas_budget(22_000 << 20), 1536 << 20, "RTX 4090: capped");
    }

    /// Nothing is judged on a frame whose TLASes have not come back: a BLAS
    /// a TLAS in flight may name stays, however old its last known use.
    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "the TLAS of frame 10 is in flight");
        // It came back naming 0xA: used at 10.
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "horizon 100: used at 10, kept 100 frames");
        lru.complete(stamp2, []);
        assert_eq!(keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)), vec![0xA], "all back, unused since 10");
        // One whose list was never reset stops holding the judgement back.
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(lru.victims(10 + super::FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false).len(), 1);
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)), vec![0xB, 0xC, 0xA], "oldest first; 0xD too recent");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)), vec![0xB, 0xC], "enough bytes");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)), vec![0xB], "at most one");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)), vec![0xC, 0xA], "one waiting stays");
        // A mark of use moves one to the back.
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)), vec![0xC, 0xA]);
        // One with no request to build it from again never goes.
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty(), "0xE has no request");
    }

    /// Bytes stay counted (pinned) while the lookup table, a TLAS or a list
    /// in flight holds them, and freed only once the last holder is let go
    /// past its fence.
    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        memory.evicted.store(true, super::Ordering::Relaxed);
        // Out of the lookup table: retired with its buffer (here, a list of
        // what waits for the fences).
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 0, "still retired, under a fence");
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096);
        // The other way round: the fence passes first, a TLAS holds it on.
        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096, "the TLAS still holds it");
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096, "not evicted");
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        // A refit later: its geometries are the newest.
        let mut refit = blas(0xA, update | 4);
        refit.geometries = vec![OwnedGeometry::Aabbs { flags: 0, count: 2, start_address: 0x3000, stride: 24 }];
        lru.asked(&refit, 2);
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty(), "not named");
        // The card marks the slot of 0xA (the table lists it masked).
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4, "a full build, not an update");
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty(), "the title reads no postbuild of ours");
        assert!(matches!(r.geometries[0], OwnedGeometry::Aabbs { count: 2, start_address: 0x3000, .. }));
        assert!(lru.rebuilding.contains(&0xA));
        // Its build goes through the frame's budget like any other.
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        // The title asking for it itself first replaces what was evicted.
        lru.evict(0xA);
        lru.asked(&blas(0xA, 0), 60);
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty(), "the title's own build, nothing to build again");
        // Freed by the title: forgotten.
        lru.evict(0xA);
        lru.forget(|k| k == 0xA);
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    #[ignore = "requires native DXR 1.1 hardware and DXC"]
    fn native_blas_clone_and_compact_execute_in_order_and_publish_distinct_backings() {
        blas_copy_contract(false, RayFixture::Opaque);
    }

    #[test]
    #[ignore = "requires native DXR 1.1 hardware and DXC"]
    fn ray_query_uses_geometry_from_independent_gpu_va() {
        blas_copy_contract(true, RayFixture::Opaque);
    }

    #[test]
    #[ignore = "requires RTX DXR and native tiled buffer mappings"]
    fn repeated_blas_execute_reuses_only_current_pool_geometry() {
        use super::{BLAS_RECORDING_BUILDS, BLAS_RECORDING_REUSES, HwRtOp, manager};
        use crate::gpu_va::{GpuWrite, allocate_gpu_page_pool, reserve_gpu_buffer};
        use crate::object::{IUNKNOWN, S_OK, This, release, slot};
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;

        const PAGE: u64 = crate::pagebuf::TILE;
        const VA: u64 = 0xa2_0000_0000;
        const ALIAS: u64 = VA + PAGE;
        const FIRST: u64 = VA + 2 * PAGE;
        const SECOND: u64 = VA + 3 * PAGE;
        const RESULT: u64 = VA + 4 * PAGE;
        let host = crate::host::host().expect("native D3D12 device");
        let mgr = manager().expect("native DXR runtime");
        let _geometry = reserve_gpu_buffer(VA, PAGE).unwrap();
        let alias = reserve_gpu_buffer(ALIAS, PAGE).unwrap();
        let first = allocate_gpu_page_pool(FIRST, PAGE).unwrap();
        let second = allocate_gpu_page_pool(SECOND, PAGE).unwrap();
        let triangle = [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.];
        let bytes = |values: [f32; 9]| values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        // SAFETY: initialisation takes place before either page is read by the GPU.
        unsafe {
            first.write_pool(0, &bytes(triangle)).unwrap();
            let mut displaced = triangle;
            displaced[0] = 10.;
            second.write_pool(0, &bytes(displaced)).unwrap();
        }
        crate::queue::map_native_test_page(VA, FIRST);
        crate::queue::map_native_test_page(ALIAS, FIRST);
        let build = OwnedBuild {
            dest_va: RESULT, source_va: 0, is_tlas: false, is_rehydrate: false,
            flags: 0, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
            geometries: vec![OwnedGeometry::Triangles {
                flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: VA, vertex_stride: 12,
            }],
        };
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(crate::list::create_allocator(null, 0, &IUNKNOWN, &mut allocator), S_OK);
        let open = || {
            let mut list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator, null, &IUNKNOWN, &mut list), S_OK);
            list
        };
        let close = |list| assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), S_OK);
        let record = || {
            let list = open();
            crate::list::record_hwrt(list, HwRtOp::Build(vec![build.clone()]));
            close(list);
            list
        };
        let current = || mgr.as_map.read().unwrap().get(&RESULT).unwrap().clone();
        let trace_with = |structures, rays, expected| {
            let probe = host.new_list().unwrap();
            let list4 = probe.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
            let output = ray_query_copy_results(host, mgr, &probe, &list4, structures, rays);
            probe.close();
            host.execute(&[&probe]);
            // SAFETY: the waited GPU copy produced all four results.
            assert_eq!(unsafe { output.data().cast::<[u32; 4]>().read_unaligned() }, [expected; 4]);
        };
        let trace_structure = |structures, expected| trace_with(structures, RayFixture::Opaque, expected);
        let trace = |target, expected| trace_structure(RayStructures::Bottom([target; 4]), expected);
        let counts = || (BLAS_RECORDING_BUILDS.load(Relaxed), BLAS_RECORDING_REUSES.load(Relaxed));
        let before = counts();
        let list = record();
        host.execute_guest_sync(&[list]);
        let output = current();
        trace(output.gpu_va, 0xf00d);
        host.execute_guest_sync(&[list]);
        // SAFETY: the earlier GPU reads completed. This write is outside the vertex range.
        unsafe { first.write_pool(128, &[1, 2, 3, 4]).unwrap() };
        host.execute_guest_sync(&[list]);
        assert_eq!(counts(), (before.0 + 1, before.1 + 2));
        // SAFETY: the earlier GPU reads completed, and this overwrites one position component.
        unsafe { first.write_pool(0, &10.0f32.to_le_bytes()).unwrap() };
        host.execute_guest_sync(&[list]);
        trace(output.gpu_va, u32::MAX);

        let writer = open();
        let (upload, cpu) = host.upload_buffer(256).unwrap();
        // SAFETY: the upload maps 256 writable bytes and has not been submitted.
        unsafe { cpu.cast::<u32>().write(0) };
        assert!(crate::list::external(writer, Box::new(move |list| {
            let alias_buffer = alias.buffer().unwrap();
            let commands = list.list.cast::<ID3D12GraphicsCommandList7>().unwrap();
            // SAFETY: the closed list retains both resources and restores the
            // writable alias to its common state after the copy.
            unsafe {
                commands.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(alias_buffer)]);
                crate::list::native_copy_barrier(&commands, alias_buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                commands.CopyBufferRegion(alias_buffer, 0, &upload, 0, 4);
                crate::list::native_copy_barrier(&commands, alias_buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            }
            list.keep(&upload);
            list.defer_native_write(GpuWrite { target: alias.clone(), offset: 0, bytes: 4, stores: None, htile: None });
            false
        })));
        close(writer);
        // The build sees the old bytes when the GPU write follows the build.
        host.execute_guest_sync(&[list, writer]);
        trace(output.gpu_va, u32::MAX);
        assert_eq!(counts(), (before.0 + 2, before.1 + 3));
        host.execute_guest_sync(&[list]);
        trace(output.gpu_va, 0xf00d);
        // SAFETY: the earlier GPU reads completed.
        unsafe { first.write_pool(0, &10.0f32.to_le_bytes()).unwrap() };
        host.execute_guest_sync(&[list]);
        trace(output.gpu_va, u32::MAX);
        // A pending overlapping producer before the build forbids reuse.
        host.execute_guest_sync(&[writer, list]);
        trace(output.gpu_va, 0xf00d);
        assert_eq!(counts(), (before.0 + 4, before.1 + 3));

        crate::queue::map_native_test_page(VA, SECOND);
        let replacement = record();
        host.execute_guest_sync(&[replacement]);
        let newer = current();
        assert_ne!(output.gpu_va, newer.gpu_va);
        trace(newer.gpu_va, u32::MAX);
        trace(output.gpu_va, 0xf00d);
        host.execute_guest_sync(&[list]);
        trace(output.gpu_va, u32::MAX);
        assert_eq!(counts(), (before.0 + 6, before.1 + 3));

        const TOP: u64 = RESULT + PAGE;
        let instance = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
            _bitfield1: (0xff << 24) | 0xbeef,
            AccelerationStructure: RESULT,
            ..Default::default()
        };
        // SAFETY: all earlier flights completed. The Gen9-compatible fixture
        // instance is fully initialized and fits in this mapped page.
        unsafe {
            second.write_pool(0, &0.0f32.to_le_bytes()).unwrap();
            let bytes = std::slice::from_raw_parts(std::ptr::from_ref(&instance).cast(), size_of_val(&instance));
            second.write_pool(256, bytes).unwrap();
        }
        let mixed = open();
        let top = OwnedBuild {
            dest_va: TOP, source_va: 0, is_tlas: true, is_rehydrate: false,
            flags: 0, num_descs: 1, instance_descs_va: VA + 256, geometries: Vec::new(), postbuild: Vec::new(),
        };
        crate::list::record_hwrt(mixed, HwRtOp::Build(vec![build.clone(), top.clone()]));
        close(mixed);
        for _ in 0..2 {
            host.execute_guest_sync(&[mixed]);
            let top = mgr.as_map.read().unwrap().get(&TOP).unwrap().clone();
            trace_structure(RayStructures::Top([top.gpu_va; 4]), 0xbeef);
        }
        assert_eq!(counts(), (before.0 + 6, before.1 + 3), "a mixed BLAS/TLAS call cannot be skipped");
        mgr.as_map.write().unwrap().remove(&TOP);

        const SOURCE: u64 = TOP + PAGE;
        const REFIT: u64 = SOURCE + PAGE;
        assert!(super::blas_refit_enabled(), "this fixture requires native BLAS refits");
        // SAFETY: all earlier flights completed. The two inputs now produce
        // distinct hits while retaining the same update-compatible topology.
        unsafe { first.write_pool(0, &10.0f32.to_le_bytes()).unwrap() };
        let allow_update = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
        let source = OwnedBuild { dest_va: SOURCE, flags: allow_update, ..build.clone() };
        let mut refit = OwnedBuild {
            dest_va: REFIT, source_va: SOURCE,
            flags: allow_update | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32,
            ..source.clone()
        };
        let OwnedGeometry::Triangles { vertex_buffer, .. } = &mut refit.geometries[0] else { unreachable!() };
        *vertex_buffer = ALIAS;
        let before_refit = super::STATS[1].load(Relaxed);
        let chain = open();
        crate::list::record_hwrt(chain, HwRtOp::Build(vec![source, refit]));
        close(chain);
        assert_eq!(super::STATS[1].load(Relaxed), before_refit + 1, "the chain must encode one native refit, not a second build");
        for (flight, (source_hit, refit_hit)) in [(0xf00d, u32::MAX), (u32::MAX, 0xf00d)].into_iter().enumerate() {
            if flight == 1 {
                // SAFETY: the first Execute and both RayQueries have retired.
                unsafe {
                    first.write_pool(0, &0.0f32.to_le_bytes()).unwrap();
                    second.write_pool(0, &10.0f32.to_le_bytes()).unwrap();
                }
            }
            host.execute_guest_sync(&[chain]);
            let map = mgr.as_map.read().unwrap();
            let source = map.get(&SOURCE).unwrap().clone();
            let refit = map.get(&REFIT).unwrap().clone();
            drop(map);
            assert_ne!(source.gpu_va, refit.gpu_va);
            trace(source.gpu_va, source_hit);
            trace(refit.gpu_va, refit_hit);
        }
        eprintln!("BLAS batch: both Executes ran the native refit and returned different expected source/destination RayQuery results after the input writes");
        release(chain);
        eprintln!("BLAS pool geometry: three redundant builds avoided; GPU writer before/after build, partial CPU write, remap and distinct native generations matched");
        // A guest TLAS can consume the last BLAS in the same submission.
        // Exceed the previous guest frame limit without signalling Present.
        let batch_start = REFIT + PAGE;
        let batch_end = batch_start + u64::from(super::BUILDS_PER_FRAME) * PAGE;
        let batch_top = batch_end + PAGE;
        let last = D3D12_RAYTRACING_INSTANCE_DESC { AccelerationStructure: batch_end, ..instance };
        // SAFETY: all earlier flights completed and the instance fits in the mapped page.
        unsafe {
            second.write_pool(0, &0.0f32.to_le_bytes()).unwrap();
            let bytes = std::slice::from_raw_parts(std::ptr::from_ref(&last).cast(), size_of_val(&last));
            second.write_pool(256, bytes).unwrap();
        }
        let batch = open();
        let mut builds: Vec<_> = (batch_start..=batch_end).step_by(PAGE as usize)
            .map(|dest_va| OwnedBuild { dest_va, ..build.clone() }).collect();
        builds.push(OwnedBuild { dest_va: batch_top, ..top });
        crate::list::record_hwrt(batch, HwRtOp::Build(builds));
        close(batch);
        host.execute_guest_sync(&[batch]);
        let map = mgr.as_map.read().unwrap();
        assert_eq!((batch_start..=batch_end).step_by(PAGE as usize).filter(|va| map.get(va).is_some()).count(),
            super::BUILDS_PER_FRAME as usize + 1);
        let tlas = map.get(&batch_top).unwrap().clone();
        drop(map);
        trace_structure(RayStructures::Top([tlas.gpu_va; 4]), 0xbeef);
        eprintln!("BLAS batch: 257 guest builds in one submission; TLAS RayQuery observed the last build");
        release(batch);

        let scaled_va = batch_top + PAGE;
        let scale = 2.0f32.powi(35);
        let transform = [
            scale.recip(), 0., 0., 0.,
            0., scale.recip(), 0., 0.,
            0., 0., scale.recip(), 0.,
        ];
        let transform_offset = 1024;
        // SAFETY: the previous GPU consumer has retired; the ranges are
        // disjoint and both fit in the mapped page.
        unsafe {
            second.write_pool(0, &bytes([0., 0., 0., scale, 0., 0., 0., scale, 0.])).unwrap();
            let transform_bytes: Vec<_> = transform.into_iter().flat_map(f32::to_le_bytes).collect();
            second.write_pool(transform_offset, &transform_bytes).unwrap();
        }
        let mut scaled = OwnedBuild { dest_va: scaled_va, ..build };
        let OwnedGeometry::Triangles { transform3x4, .. } = &mut scaled.geometries[0] else { unreachable!() };
        *transform3x4 = VA + transform_offset as u64;
        let scaled_list = open();
        let copies = super::SANITY[1].load(Relaxed);
        crate::list::record_hwrt(scaled_list, HwRtOp::Build(vec![scaled]));
        close(scaled_list);
        host.execute_guest_sync(&[scaled_list]);
        let version = mgr.as_map.read().unwrap().get(&scaled_va).unwrap().clone();
        trace(version.gpu_va, 0xf00d);
        assert_eq!(super::SANITY[1].load(Relaxed), copies, "native DXR copied the mapped vertex positions");
        // SAFETY: the previous BLAS build and its RayQuery have retired.
        unsafe { second.write_pool(transform_offset + 12, &10.0f32.to_le_bytes()).unwrap() };
        host.execute_guest_sync(&[scaled_list]);
        trace(version.gpu_va, u32::MAX);
        release(scaled_list);
        eprintln!("BLAS native float3 kept finite positions above 1e10 and observed a transform write on repeated Execute without vertex copies");
        let last_indexed = scaled_va + 2 * PAGE;
        // SAFETY: all previous consumers have finished. The position and
        // index streams fit in the page backing the reserved geometry buffer.
        unsafe { second.write_pool(0, &bytes(triangle)).unwrap() };
        for (format, index_offset, index_size, destination) in [
            (DXGI_FORMAT_R16_UINT, 2050, 2, scaled_va + PAGE),
            (DXGI_FORMAT_R32_UINT, 4096, 4, last_indexed),
        ] {
            let indices: Vec<_> = [0u32, 1, 2].into_iter()
                .flat_map(|index| index.to_le_bytes().into_iter().take(index_size)).collect();
            // SAFETY: this new index range has no in-flight users.
            unsafe { second.write_pool(index_offset, &indices).unwrap() };
            let indexed_list = open();
            crate::list::record_hwrt(indexed_list, HwRtOp::Build(vec![OwnedBuild {
                dest_va: destination, source_va: 0, is_tlas: false, is_rehydrate: false,
                flags: 0, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
                geometries: vec![OwnedGeometry::Triangles {
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                    index_format: format.0 as u32, vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                    index_count: 3, vertex_count: 3, index_buffer: VA + index_offset as u64,
                    vertex_buffer: VA, vertex_stride: 12,
                }],
            }]));
            close(indexed_list);
            let counts_before = counts();
            let copies = super::SANITY[0].load(Relaxed);
            host.execute_guest_sync(&[indexed_list]);
            let version = mgr.as_map.read().unwrap().get(&destination).unwrap().clone();
            trace(version.gpu_va, 0xf00d);
            // SAFETY: the previous build and traversal retired. A write to
            // the index immediately before the stream must not invalidate it.
            unsafe { second.write_pool(index_offset - index_size, &indices[..index_size]).unwrap() };
            host.execute_guest_sync(&[indexed_list]);
            assert_eq!(counts(), (counts_before.0 + 1, counts_before.1 + 1));
            // SAFETY: previous consumers retired. Make the triangle
            // degenerate by replacing its third index with the first.
            unsafe {
                second.write_pool(index_offset + 2 * index_size, &indices[..index_size]).unwrap();
            }
            host.execute_guest_sync(&[indexed_list]);
            trace(version.gpu_va, u32::MAX);
            assert_eq!(counts(), (counts_before.0 + 2, counts_before.1 + 1));
            assert_eq!(super::SANITY[0].load(Relaxed), copies, "native DXR copied mapped indices");
            release(indexed_list);
        }
        eprintln!("BLAS native R16/R32 indices: four hit/miss rays each, adjacent writes reused, index writes rebuilt, no index copies");
        const WIDE: u64 = 0xa2_0010_0000;
        const STRIDE: u64 = 0x8004;
        let _wide = reserve_gpu_buffer(WIDE, 2 * PAGE).unwrap();
        crate::queue::map_native_test_page(WIDE, FIRST);
        crate::queue::map_native_test_page(WIDE + PAGE, SECOND);
        // SAFETY: all earlier flights retired. Seed both a tightly packed
        // triangle and the two later positions of a sparse strided triangle.
        unsafe {
            first.write_pool(0, &bytes(triangle)).unwrap();
            first.write_pool(STRIDE as usize, &bytes(triangle)[12..24]).unwrap();
            second.write_pool((2 * STRIDE - PAGE) as usize, &bytes(triangle)[24..36]).unwrap();
        }
        let last_stride = last_indexed + PAGE;
        let copies = super::SANITY[1].load(Relaxed);
        {
            let list = open();
            crate::list::record_hwrt(list, HwRtOp::Build(vec![OwnedBuild {
                dest_va: last_stride, source_va: 0, is_tlas: false, is_rehydrate: false,
                flags: 0, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
                geometries: vec![OwnedGeometry::Triangles {
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                    index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                    index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: WIDE,
                    vertex_stride: (1 << 48) | STRIDE,
                }],
            }]));
            close(list);
            host.execute_guest_sync(&[list]);
            let version = mgr.as_map.read().unwrap().get(&last_stride).unwrap().clone();
            eprintln!("BLAS native float3 wide-stride build retired");
            trace(version.gpu_va, 0xf00d);
            release(list);
        }
        assert_eq!(super::SANITY[1].load(Relaxed), copies);
        eprintln!("BLAS native float3 stride: two-page 0x8004 stream hit; upper stride bits ignored");
        let broadcast_va = last_stride + PAGE;
        let expanded_va = broadcast_va + PAGE;
        let broadcast = OwnedBuild {
            dest_va: broadcast_va, source_va: 0, is_tlas: false, is_rehydrate: false,
            flags: allow_update, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
            geometries: vec![OwnedGeometry::Triangles {
                flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: WIDE, vertex_stride: 1 << 48,
            }],
        };
        let mut expanded = OwnedBuild {
            dest_va: expanded_va, source_va: broadcast_va,
            flags: allow_update | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32,
            ..broadcast.clone()
        };
        let OwnedGeometry::Triangles { vertex_stride, .. } = &mut expanded.geometries[0] else { unreachable!() };
        *vertex_stride = 12;
        let before = super::STATS[1].load(Relaxed);
        let inactive = super::SANITY[2].load(Relaxed);
        let copies = super::SANITY[1].load(Relaxed);
        let build_and_trace = |build: OwnedBuild, expected| {
            let va = build.dest_va;
            let list = open();
            crate::list::record_hwrt(list, HwRtOp::Build(vec![build]));
            close(list);
            host.execute_guest_sync(&[list]);
            let version = mgr.as_map.read().unwrap().get(&va).unwrap().clone();
            trace(version.gpu_va, expected);
            release(list);
        };
        build_and_trace(broadcast, u32::MAX);
        build_and_trace(expanded, 0xf00d);
        assert_eq!(super::STATS[1].load(Relaxed), before + 1);
        assert_eq!(super::SANITY[1].load(Relaxed), copies + 1);
        assert_eq!(super::SANITY[2].load(Relaxed), inactive);
        eprintln!("BLAS zero-stride float3: repeated guest position missed; native refit from the same topology hit all rays");
        let aabb_va = expanded_va + PAGE;
        let aabb_update_va = aabb_va + PAGE;
        let shape: [f32; 10] = [0., 0., 0., 1., 1., 1., 0., 2., 2., 1.];
        let shape: Vec<_> = shape.into_iter().flat_map(f32::to_le_bytes).collect();
        let offset = 512;
        // SAFETY: all earlier GPU consumers have retired and this page is live.
        unsafe { first.write_pool(offset, &shape).unwrap() };
        let repeated_aabb = OwnedBuild {
            dest_va: aabb_va, source_va: 0, is_tlas: false, is_rehydrate: false,
            flags: allow_update, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
            geometries: vec![OwnedGeometry::Aabbs {
                flags: 0, count: 2, start_address: WIDE + offset as u64, stride: 0,
            }],
        };
        let overlapping_aabb = OwnedBuild {
            dest_va: aabb_update_va, source_va: aabb_va,
            flags: allow_update | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32,
            geometries: vec![OwnedGeometry::Aabbs {
                flags: 0, count: 2, start_address: WIDE + offset as u64, stride: 16,
            }],
            ..repeated_aabb.clone()
        };
        let before = super::STATS[1].load(Relaxed);
        for (build, expected) in [(repeated_aabb, 0b11), (overlapping_aabb, 0b01)] {
            let dest = build.dest_va;
            let list = open();
            crate::list::record_hwrt(list, HwRtOp::Build(vec![build]));
            close(list);
            host.execute_guest_sync(&[list]);
            let version = mgr.as_map.read().unwrap().get(&dest).unwrap().clone();
            trace_with(RayStructures::Bottom([version.gpu_va; 4]), RayFixture::ProceduralIndices, expected);
            release(list);
        }
        assert_eq!(super::STATS[1].load(Relaxed), before + 1);
        assert_eq!(super::SANITY[2].load(Relaxed), inactive);
        eprintln!("BLAS mapped AABBs: zero stride produced both primitive IDs; native refit with overlapping 16-byte stride produced only ID 0");
        let flat_va = aabb_update_va + PAGE;
        let flat_update_va = flat_va + PAGE;
        let flat_offset = 4096;
        let xy = |point: [f32; 2]| point.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        // SAFETY: the previous consumers have retired. These writes seed a
        // sparse float2 stream, with its third vertex on the other page.
        unsafe {
            first.write_pool(flat_offset, &xy([0., 0.])).unwrap();
            first.write_pool(flat_offset + STRIDE as usize, &xy([scale, 0.])).unwrap();
            second.write_pool(flat_offset + (2 * STRIDE - PAGE) as usize, &xy([0., scale])).unwrap();
            let transform_bytes: Vec<_> = transform.into_iter().flat_map(f32::to_le_bytes).collect();
            second.write_pool(transform_offset, &transform_bytes).unwrap();
        }
        let flat = OwnedBuild {
            dest_va: flat_va, source_va: 0, is_tlas: false, is_rehydrate: false,
            flags: allow_update, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
            geometries: vec![OwnedGeometry::Triangles {
                flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                transform3x4: VA + transform_offset as u64,
                index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: DXGI_FORMAT_R32G32_FLOAT.0 as u32,
                index_count: 0, vertex_count: 3, index_buffer: 0,
                vertex_buffer: WIDE + flat_offset as u64, vertex_stride: 1 << 48,
            }],
        };
        let mut flat_update = OwnedBuild {
            dest_va: flat_update_va, source_va: flat_va,
            flags: allow_update | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32,
            ..flat.clone()
        };
        let OwnedGeometry::Triangles { vertex_stride, .. } = &mut flat_update.geometries[0] else { unreachable!() };
        *vertex_stride |= STRIDE;
        let before = super::STATS[1].load(Relaxed);
        let copies = super::SANITY[1].load(Relaxed);
        build_and_trace(flat, u32::MAX);
        assert_eq!(super::SANITY[1].load(Relaxed), copies + 1, "zero stride must broadcast the two components");
        build_and_trace(flat_update, 0xf00d);
        assert_eq!(super::STATS[1].load(Relaxed), before + 1, "float2 stays the native format across refit");
        assert_eq!(super::SANITY[1].load(Relaxed), copies + 1, "wide float2 refit must use the guest stream directly");
        assert_eq!(super::SANITY[2].load(Relaxed), inactive);
        eprintln!("BLAS mapped float2: zero stride missed, native wide-stride refit scaled positions above 1e10 into four hits without a vertex copy");
        let hinted_va = flat_update_va + PAGE;
        let hinted_offset = 8192;
        // SAFETY: all earlier GPU consumers have retired and this page is live.
        unsafe { first.write_pool(hinted_offset, &bytes(triangle)).unwrap() };
        let hinted = open();
        crate::list::record_hwrt(hinted, HwRtOp::Build(vec![OwnedBuild {
            dest_va: hinted_va, source_va: 0, is_tlas: false, is_rehydrate: false, num_descs: 1,
            flags: allow_update | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            instance_descs_va: 0, postbuild: Vec::new(),
            geometries: vec![OwnedGeometry::Triangles {
                flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: WIDE + hinted_offset as u64, vertex_stride: 12,
            }],
        }]));
        close(hinted);
        let before = counts();
        host.execute_guest_sync(&[hinted]);
        let hinted_as = mgr.as_map.read().unwrap().get(&hinted_va).unwrap().clone();
        trace(hinted_as.gpu_va, 0xf00d);
        // SAFETY: the first build and RayQuery retired; this write is outside XYZ.
        unsafe { first.write_pool(hinted_offset + 64, &1u32.to_le_bytes()).unwrap() };
        host.execute_guest_sync(&[hinted]);
        trace(hinted_as.gpu_va, 0xf00d);
        assert_eq!(counts(), (before.0 + 1, before.1 + 1));
        // SAFETY: the second RayQuery retired; change a tracked coordinate.
        unsafe { first.write_pool(hinted_offset, &10.0f32.to_le_bytes()).unwrap() };
        host.execute_guest_sync(&[hinted]);
        trace(hinted_as.gpu_va, u32::MAX);
        assert_eq!(counts(), (before.0 + 2, before.1 + 1));
        release(hinted);
        eprintln!("BLAS ALLOW_UPDATE | PREFER_FAST_TRACE: unchanged physical geometry reused; partial in-range write rebuilt and changed RayQuery");
        let packed_va = hinted_va + PAGE;
        let wide_half_va = packed_va + PAGE;
        let half_stride = 0x8002;
        let half_offset = 32758;
        let packed_offset = 16384;
        let half = |point: [u16; 3]| point.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        // SAFETY: all earlier consumers retired. These writes seed packed
        // UNORM vertices without alpha and a half stream across two pages.
        unsafe {
            first.write_pool(packed_offset, &[0, 0, 0, 255, 0, 0, 0, 255, 0]).unwrap();
            first.write_pool(half_offset, &half([0, 0, 0])).unwrap();
            first.write_pool(half_offset + half_stride, &half([0x3c00, 0, 0])).unwrap();
            second.write_pool(half_offset + 2 * half_stride - PAGE as usize, &half([0, 0x3c00, 0])).unwrap();
        }
        let before = super::SANITY[1].load(Relaxed);
        for (destination, format, offset, stride) in [
            (packed_va, DXGI_FORMAT_R8G8B8A8_UNORM, packed_offset, 3),
            (wide_half_va, DXGI_FORMAT_R16G16B16A16_FLOAT, half_offset, half_stride),
        ] {
            build_and_trace(OwnedBuild {
                dest_va: destination, source_va: 0, is_tlas: false, is_rehydrate: false, flags: 0, num_descs: 1,
                instance_descs_va: 0, postbuild: Vec::new(),
                geometries: vec![OwnedGeometry::Triangles {
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                    index_format: DXGI_FORMAT_UNKNOWN.0 as u32, vertex_format: format.0 as u32,
                    index_count: 0, vertex_count: 3, index_buffer: 0, vertex_buffer: WIDE + offset as u64,
                    vertex_stride: (1 << 48) | stride as u64,
                }],
            }, 0xf00d);
        }
        assert_eq!(super::SANITY[1].load(Relaxed), before, "native packed vertex streams must not be copied");
        assert_eq!(super::SANITY[2].load(Relaxed), inactive);
        eprintln!("BLAS native packed positions: RGB8 stride 3 and half3 stride 0x8002 produced four hits each without copies");
        let exercised = |va| [RESULT, TOP, SOURCE, REFIT].contains(&va) || (batch_start..=wide_half_va).contains(&va);
        mgr.hide(exercised);
        mgr.as_map.write().unwrap().retain(|&va, _| !exercised(va));
        mgr.lru.lock().unwrap().forget(exercised);
        release(replacement);
        release(mixed);
        release(writer);
        release(list);
        release(allocator);
    }

    #[test]
    #[ignore = "requires native DXR 1.1 hardware, Wave64 and DXC"]
    fn native_wave64_ballot_and_readlane_inside_divergent_ray_query_callback() {
        blas_copy_contract(false, RayFixture::TriangleWave64);
    }

    #[test]
    #[ignore = "requires native DXR 1.1 hardware, Wave32, Wave64 and DXC"]
    fn procedural_ray_query_native_and_paired_waves_match_after_reconvergence() {
        blas_copy_contract(false, RayFixture::ProceduralWave64);
        blas_copy_contract(false, RayFixture::ProceduralPaired32);
    }

    #[test]
    #[ignore = "requires native DXR 1.1 hardware, Wave32 and DXC"]
    fn procedural_ray_query_paired_wave32_matches_after_reconvergence() {
        blas_copy_contract(false, RayFixture::ProceduralPaired32);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RayFixture {
        Opaque,
        ProceduralIndices,
        TriangleWave64,
        ProceduralWave64,
        ProceduralPaired32,
    }

    impl RayFixture {
        fn procedural(self) -> bool {
            matches!(self, Self::ProceduralWave64 | Self::ProceduralPaired32)
        }

        fn paired(self) -> bool {
            self == Self::ProceduralPaired32
        }
    }

    fn blas_copy_contract(native_gpu_va: bool, rays: RayFixture) {
        use super::{NativeAsCopy, AsKind, create_default_buffer, manager};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;

        let host = crate::host::host().expect("native D3D12 test device");
        let mgr = manager().expect("native DXR 1.1 test device");
        let source_key = 0x3000_0000;
        let clone_key = 0x3010_0000;
        let compact_key = 0x3020_0000;
        let packed_copy_key = 0x3030_0000;
        let list = host.new_list().unwrap();
        let (data, displaced) = if rays.procedural() {
            ([0.0f32, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0],
             [10.0f32, 0.0, 0.0, 11.0, 1.0, 0.5, 0.0, 0.0, 0.0])
        } else {
            ([0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
             [10.0f32, 0.0, 0.0, 11.0, 0.0, 0.0, 10.0, 1.0, 0.0])
        };
        const VA: u64 = 0x95_0000_0000;
        const PAGE: u64 = crate::pagebuf::TILE;
        let reservation = native_gpu_va.then(|| crate::gpu_va::reserve_gpu_buffer(VA, PAGE).expect("GPU VA for DXR geometry"));
        let mut ordinary = native_gpu_va.then(|| {
            [data, displaced].map(|triangle| {
                let mut section = crate::gpu_va::OrdinarySectionFixture::new(1);
                // SAFETY: the live array covers the triangle's nine floats.
                section.write(0, unsafe { std::slice::from_raw_parts(triangle.as_ptr().cast::<u8>(), 36) });
                section
            })
        });
        let vertex_va = if let Some(sections) = &ordinary {
            crate::queue::map_native_test_page(VA, sections[0].address(0));
            crate::shadow::geometry_read(&list, VA, 100).expect("resolve native guest DXR geometry")
        } else {
            let (vertices, mapped) = host.upload_buffer(128).unwrap();
            // SAFETY: the mapping covers both nine-float fixture records.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), mapped, 36);
                std::ptr::copy_nonoverlapping(displaced.as_ptr().cast::<u8>(), mapped.add(64), 36);
            }
            let address = unsafe { vertices.GetGPUVirtualAddress() };
            list.keep(&vertices);
            address
        };
        let geometry = if rays.procedural() {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vertex_va,
                            StrideInBytes: 24,
                        },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        VertexCount: 3,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vertex_va,
                            StrideInBytes: 12,
                        },
                        ..Default::default()
                    },
                },
            }
        };
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: flags,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geometry },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let capacity = info.ResultDataMaxSizeInBytes.next_multiple_of(super::AS_ALIGNMENT);
        assert!(capacity > 0 && capacity <= super::COMPACT_PAGE_BYTES / 2);

        // A retained copy of the memory charge keeps the exact subrange
        // allocated even though the manager's logical reference is gone.
        let pages = super::CompactPages::default();
        let first = pages.take(&host.device, capacity).unwrap();
        let page = std::sync::Arc::downgrade(&first.page);
        let first_offset = first.offset;
        let mut charge = BlasMemory::new(capacity, &super::LEDGER);
        charge.compact_slot = Some(first);
        let charge = std::sync::Arc::new(charge);
        let held = charge.clone();
        drop(charge);
        let next = pages.take(&host.device, capacity).unwrap();
        assert_ne!(next.offset, first_offset);
        drop(held);
        let reused = pages.take(&host.device, capacity).unwrap();
        assert_eq!(reused.offset, first_offset);
        drop(next);
        drop(reused);
        assert!(page.upgrade().is_none());

        let source = mgr.reserve_as_generation(
            source_key, AsKind::Blas, capacity, false, flags.0, 0, Vec::new(), 1,
        ).unwrap();
        assert!(!mgr.publish_copy(clone_key, source_key, source.gpu_va, source.shown()));
        let scratch = create_default_buffer(
            &host.device, info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ).unwrap();
        let sizes = create_default_buffer(
            &host.device, 32, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ).unwrap();
        let readback = host.read_back(32).unwrap();
        let list4 = list.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        // SAFETY: one live triangle, and separate AS and scratch allocations
        // live through the synchronous submission.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: source.gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
        }
        mgr.publish_as_generation(source_key, &source);
        mgr.show(&list, vec![(source_key, source.shown())]);
        mgr.execute_copy(&list, clone_key, source_key, NativeAsCopy::Clone);
        mgr.execute_copy(&list, compact_key, clone_key, NativeAsCopy::Compact);
        mgr.execute_copy(&list, packed_copy_key, compact_key, NativeAsCopy::Compact);
        let entry = |key| mgr.as_map.read().unwrap().get(&key).unwrap().clone();
        let clone = entry(clone_key);
        let compact = entry(compact_key);
        let packed_copy = entry(packed_copy_key);
        let addresses = [source.gpu_va, clone.gpu_va, compact.gpu_va, packed_copy.gpu_va];
        assert_eq!(addresses.into_iter().collect::<HashSet<_>>().len(), 4);
        assert!(addresses.iter().all(|at| at.is_multiple_of(super::AS_ALIGNMENT)));
        assert_eq!(compact.buffer.as_raw(), packed_copy.buffer.as_raw());
        assert!(compact.gpu_va.abs_diff(packed_copy.gpu_va) >= capacity);
        let (shared_bytes, dedicated_bytes) = unsafe {
            let allocation = |buffer: &ID3D12Resource| {
                host.device.GetResourceAllocationInfo(0, &[buffer.GetDesc()]).SizeInBytes
            };
            (allocation(&compact.buffer), 2 * allocation(&clone.buffer))
        };
        assert!(shared_bytes > 0 && shared_bytes < dedicated_bytes);
        assert!(!mgr.shown.read().unwrap().contains_key(&clone_key));

        // Replace the source geometry in place after the copies. Only the
        // copied BLASes should still hit the original geometry.
        let (list, list4, vertex_after) = if let Some(sections) = &ordinary {
            list.close();
            host.execute(&[&list]);
            let region = reservation.as_ref().unwrap();
            let before = region.generation_at(0).expect("first geometry backing");
            crate::queue::map_native_test_page(VA, sections[1].address(0));
            let after = region.generation_at(0).expect("replacement geometry backing");
            assert_ne!(before.backing, after.backing);
            assert!(before.mapping < after.mapping);
            let next = host.new_list().unwrap();
            let next4 = next.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
            let address = crate::shadow::geometry_read(&next, VA, 36).unwrap();
            assert_eq!(vertex_va, address);
            eprintln!("DXR rebuild uses the same native VA after remapping ordinary XMem geometry");
            (next, next4, address)
        } else {
            (list, list4, vertex_va + 64)
        };
        let mut shifted = geometry;
        unsafe {
            if rays.procedural() {
                shifted.Anonymous.AABBs.AABBs.StartAddress = vertex_after;
            } else {
                shifted.Anonymous.Triangles.VertexBuffer.StartAddress = vertex_after;
            }
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: source.gpu_va,
                    Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &shifted },
                        ..inputs
                    },
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list4.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        }
        let ray_readback = ray_query_copy_results(host, mgr, &list, &list4, RayStructures::Bottom(addresses), rays);
        // SAFETY: all resources remain live. Copies order each AS before
        // these driver queries. A fence is waited before reading the reply.
        unsafe {
            list4.EmitRaytracingAccelerationStructurePostbuildInfo(
                &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: sizes.GetGPUVirtualAddress(),
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE,
                },
                &addresses,
            );
            list4.ResourceBarrier(&[crate::host::transition(
                &sizes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list4.CopyBufferRegion(readback.resource(), 0, &sizes, 0, 32);
            list4.ResourceBarrier(&[crate::host::transition(
                &sizes, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason().unwrap() };
        // SAFETY: the waited GPU copy produced four u64 replies.
        let sizes_read = unsafe { readback.data().cast::<[u64; 4]>().read_unaligned() };
        assert!(sizes_read[0] > 0 && sizes_read[0] <= capacity);
        assert_eq!(sizes_read[0], sizes_read[1]);
        assert!(sizes_read[2] > 0 && sizes_read[2] <= sizes_read[1]);
        assert!(sizes_read[3] > 0 && sizes_read[3] <= sizes_read[2]);
        let ids = [u32::MAX, 0xf00d, 0xf00d, 0xf00d];
        let expected = if rays != RayFixture::Opaque {
            ids.into_iter().flat_map(|id| {
                (0..64).flat_map(move |lane| {
                    let candidate = id != u32::MAX && lane < 48;
                    let commit = candidate && lane % 2 == 0;
                    if rays.procedural() {
                        let callbacks = if id == u32::MAX { 0 } else { 48 };
                        [
                            if commit { id } else { u32::MAX },
                            callbacks * 2 + u32::from(candidate),
                            if commit { 24 } else { 0 },
                            if commit { 2.25f32.to_bits() } else { 0 },
                        ]
                    } else if commit {
                        [id, 64, 24, 40]
                    } else {
                        [u32::MAX, 64, 0, u32::MAX]
                    }
                })
            }).collect::<Vec<_>>()
        } else {
            ids.to_vec()
        };
        let check_rays = || {
            // SAFETY: ray_query_copy_results allocates this word count and records a
            // complete copy; the caller waits for the list before inspecting it.
            let actual = unsafe { std::slice::from_raw_parts(ray_readback.data().cast::<u32>(), expected.len()) };
            assert_eq!(actual, expected);
        };
        check_rays();
        for (key, address) in [source_key, clone_key, compact_key, packed_copy_key].into_iter().zip(addresses) {
            assert_eq!(mgr.shown.read().unwrap().get(&key).unwrap().gpu_va, address);
        }
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason().unwrap() };
        let repeated = unsafe { readback.data().cast::<[u64; 4]>().read_unaligned() };
        assert_eq!(repeated, sizes_read);
        check_rays();
        if rays == RayFixture::Opaque {
            let replace = host.new_list().unwrap();
            let replace4 = replace.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
            mgr.execute_copy(&replace, compact_key, source_key, NativeAsCopy::Compact);
            let replacement = entry(compact_key);
            assert_ne!(replacement.gpu_va, compact.gpu_va);
            assert_eq!(mgr.shown.read().unwrap().get(&compact_key).unwrap().gpu_va, compact.gpu_va);
            let addresses = [source.gpu_va, compact.gpu_va, replacement.gpu_va, packed_copy.gpu_va];
            let query = ray_query_copy_results(host, mgr, &replace, &replace4, RayStructures::Bottom(addresses), rays);
            replace.close();
            for _ in 0..2 {
                host.execute(&[&replace]);
                assert_eq!(mgr.shown.read().unwrap().get(&compact_key).unwrap().gpu_va, replacement.gpu_va);
                // SAFETY: the waited GPU copy produced all four ray results.
                let hits = unsafe { query.data().cast::<[u32; 4]>().read_unaligned() };
                assert_eq!(hits, [u32::MAX, 0xf00d, u32::MAX, 0xf00d]);
            }
        }
        if rays.procedural() {
            let path = if rays.paired() { "paired Wave32" } else { "native Wave64" };
            eprintln!("{path} procedural RayQuery: all 256 lanes matched candidate, committed T and LDS atomic counts");
        } else if rays == RayFixture::TriangleWave64 {
            eprintln!("native Wave64 RayQuery callback: all 256 lanes matched, including the 24-lane ballot and shuffle from lane 40");
        } else {
            eprintln!("native DXR source/CLONE/COMPACT/COMPACT sizes {sizes_read:?}, RayQuery results {ids:x?}");
        }
        eprintln!("two native compact copies allocate {shared_bytes} bytes in one resource vs {dedicated_bytes} bytes dedicated");
        mgr.hide(|va| [source_key, clone_key, compact_key, packed_copy_key].contains(&va));
        mgr.as_map.write().unwrap().retain(|va, _| ![source_key, clone_key, compact_key, packed_copy_key].contains(va));
        mgr.lru.lock().unwrap().forget(|va| [source_key, clone_key, compact_key, packed_copy_key].contains(&va));
        if native_gpu_va && rays == RayFixture::Opaque {
            tlas_refit_contract(host, mgr, &clone, &compact);
            let section = &mut ordinary.as_mut().unwrap()[1];
            // The first triangle misses. Only the indices at the mapped
            // tile's final six bytes select the second, hittable triangle.
            // SAFETY: data contains nine initialized f32 positions.
            section.write(36, unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), 36) });
            let index_offset = PAGE - 6;
            section.write(index_offset as usize, &[3, 0, 4, 0, 5, 0]);
            let native = host.new_list().unwrap();
            let native4 = native.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
            mgr.execute_blas_batch(&native, &mut false, &[OwnedBuild {
                dest_va: source_key, source_va: 0, is_tlas: false, is_rehydrate: false,
                flags: 0, num_descs: 1, instance_descs_va: 0, postbuild: Vec::new(),
                geometries: vec![OwnedGeometry::Triangles {
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32, transform3x4: 0,
                    index_format: DXGI_FORMAT_R16_UINT.0 as u32,
                    vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                    index_count: 3, vertex_count: 6, index_buffer: VA + index_offset,
                    vertex_buffer: VA, vertex_stride: 12,
                }],
            }], false);
            let indexed = entry(source_key);
            let output = ray_query_copy_results(
                host, mgr, &native, &native4, RayStructures::Bottom([indexed.gpu_va; 4]), RayFixture::Opaque,
            );
            native.close();
            host.execute(&[&native]);
            // SAFETY: the waited GPU copy produced all four RayQuery results.
            assert_eq!(unsafe { output.data().cast::<[u32; 4]>().read_unaligned() }, [0xf00d; 4]);
            eprintln!("native R16 index build at a tile edge produced four RayQuery hits");
            mgr.hide(|va| va == source_key);
            mgr.as_map.write().unwrap().remove(&source_key);
        }
    }

    fn tlas_refit_contract(
        host: &crate::host::Host, mgr: &super::HwRtManager, first: &std::sync::Arc<super::HostAs>, second: &std::sync::Arc<super::HostAs>,
    ) {
        use super::OwnedBuild;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        const INSTANCES: u64 = 0x96_0000_0000;
        const TOP: u64 = 0x98_0000_0000;
        const FIRST: u64 = TOP + 0x10000;
        const SECOND: u64 = TOP + 0x20000;
        const CLONED: u64 = TOP + 0x30000;
        let page = crate::pagebuf::TILE;
        let _instances = crate::gpu_va::reserve_gpu_buffer(INSTANCES, page).unwrap();
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(1);
        let initial = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
            _bitfield1: (0xff << 24) | 0xbeef,
            AccelerationStructure: FIRST,
            ..Default::default()
        };
        let mut displaced = initial;
        displaced.Transform[3] = 8.0;
        displaced.AccelerationStructure = SECOND;
        let records = [initial, displaced];
        // SAFETY: two initialized, tightly laid out 64-byte instance descriptors.
        section.write(0, unsafe { std::slice::from_raw_parts(records.as_ptr().cast(), size_of_val(&records)) });
        crate::queue::map_native_test_page(INSTANCES, section.address(0));
        let list = host.new_list().unwrap();
        let list4 = list.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        let mut bound = false;
        let mut build = OwnedBuild {
            dest_va: TOP, source_va: 0, is_tlas: true, is_rehydrate: false,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32,
            num_descs: 1, instance_descs_va: INSTANCES, geometries: Vec::new(), postbuild: Vec::new(),
        };
        let current = || mgr.as_map.read().unwrap().get(&TOP).unwrap().clone();
        mgr.show(&list, vec![(FIRST, first.shown())]);
        mgr.execute_build(&list, &mut bound, &build);
        let version = current();
        assert!(version.update_scratch > 0);
        assert!(!version.tlas_submitted.load(std::sync::atomic::Ordering::Acquire));
        let reader = host.new_list().unwrap();
        let reader4 = reader.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        let captured = super::tlas_gpu_va(&reader, TOP);
        assert_eq!(captured, version.gpu_va);
        let captured_version = std::sync::Arc::downgrade(&version);
        mgr.execute_copy(&list, CLONED, TOP, super::NativeAsCopy::Clone);
        let clone = mgr.as_map.read().unwrap().get(&CLONED).unwrap().clone();
        let captured_clone = super::tlas_gpu_va(&reader, CLONED);
        assert_eq!(captured_clone, clone.gpu_va);
        assert_ne!(captured_clone, captured);
        let cloned_version = std::sync::Arc::downgrade(&clone);
        let reader_output = ray_query_copy_results(host, mgr, &reader, &reader4,
            RayStructures::Top([captured, captured_clone, captured, captured_clone]), RayFixture::Opaque);
        reader.close();
        mgr.show(&list, vec![(SECOND, second.shown())]);
        build.source_va = TOP;
        build.instance_descs_va += 64;
        build.flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let refits = super::TLAS_REFITS.load(std::sync::atomic::Ordering::Relaxed);
        mgr.execute_build(&list, &mut bound, &build);
        assert_eq!(super::TLAS_REFITS.load(std::sync::atomic::Ordering::Relaxed), refits + 1);
        let replacement = current();
        assert_ne!(replacement.gpu_va, version.gpu_va);
        let tops = [version.gpu_va, replacement.gpu_va, version.gpu_va, replacement.gpu_va];
        let output = ray_query_copy_results(host, mgr, &list, &list4, RayStructures::Top(tops), RayFixture::Opaque);
        list.close();
        for flight in 0..2 {
            if flight != 0 {
                mgr.hide(|va| va == SECOND);
            }
            host.execute(&[&list]);
            // SAFETY: the synchronous submission completed its four output writes.
            assert_eq!(unsafe { output.data().cast::<[u32; 4]>().read_unaligned() },
                [0xbeef, u32::MAX, 0xbeef, u32::MAX]);
        }
        {
            let refs = version.refs.lock().unwrap();
            let refs = refs.as_ref().unwrap();
            assert!(refs.slots.contains(&FIRST) && !refs.slots.contains(&SECOND));
        }
        assert!(replacement.refs.lock().unwrap().as_ref().unwrap().slots.contains(&SECOND));
        assert!(std::sync::Arc::ptr_eq(
            version.refs.lock().unwrap().as_ref().unwrap(), clone.refs.lock().unwrap().as_ref().unwrap(),
        ), "the cloned TLAS must retain the exact BLAS snapshot of the version it copied");
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("XORCIST_NATIVE_COMPUTE") {
            tlas_native_compute_reader(host, mgr, &list, &clone, CLONED);
            native_compute_tlas_table(host, mgr, CLONED, TOP, false, false);
            native_compute_tlas_table(host, mgr, CLONED, TOP, true, false);
            native_compute_tlas_table(host, mgr, CLONED, TOP, true, true);
        }
        mgr.as_map.write().unwrap().remove(&CLONED);
        drop(list);
        drop(version);
        drop(clone);
        assert!(captured_version.upgrade().is_some(), "the recorded root view must own its TLAS generation");
        assert!(cloned_version.upgrade().is_some(), "a copied TLAS has the same root-view lifetime contract");
        host.execute(&[&reader]);
        // SAFETY: the separate reader's four GPU queries and copy retired.
        assert_eq!(unsafe { reader_output.data().cast::<[u32; 4]>().read_unaligned() }, [0xbeef; 4]);
        eprintln!("native TLAS CLONE and root views retained the original BLAS references after VA replacement and builder release");
        eprintln!("native TLAS refit retained both recorded generations and passed all four RayQuery results twice");
        mgr.hide(|va| [FIRST, SECOND].contains(&va));
        mgr.as_map.write().unwrap().remove(&TOP);
    }

    #[cfg(feature = "diagnostics")]
    fn native_compute_tlas_table(host: &crate::host::Host, mgr: &super::HwRtManager, hit: u64, miss: u64, same_address: bool, static_descriptor: bool) {
        use crate::draw::{State, TablePlan};
        use crate::object::{S_OK, This, guid, release, slot};
        use std::{sync::Arc, time::{Duration, Instant}};
        use xorcist_shader::{ResourceType, RootType, UsedResource};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::{GUID, Interface};

        const COMPUTE_GUEST: usize = 0xfe11;
        let addresses = if same_address { [0x98_0012_0000; 2] } else { [0x98_0010_0000, 0x98_0011_0000] };
        let null: This = std::ptr::null();
        let iid = |id: GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let clone = |dest, source| {
            let builder = host.new_list().unwrap();
            mgr.execute_copy(&builder, dest, source, super::NativeAsCopy::Clone);
            builder.close();
            (builder, mgr.as_map.read().unwrap().get(&dest).map(Arc::downgrade).unwrap())
        };
        let (first_builder, first_generation) = clone(addresses[0], hit);
        host.execute(&[&first_builder]);
        drop(first_builder);
        let (second_builder, second_generation) = clone(addresses[1], miss);
        // Record C at the same VA while B is still staged. B must become
        // visible on issue while C remains unissued.
        let (second_builder, stale) = if same_address {
            (Some(second_builder), Some(clone(addresses[1], hit)))
        } else {
            host.execute(&[&second_builder]);
            drop(second_builder);
            (None, None)
        };
        let generations = [first_generation, second_generation];

        let source = r#"
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), UAV(u0)")]
[numthreads(4, 1, 1)]
void main(uint i : SV_GroupIndex) {
    RayDesc ray;
    ray.Origin = float3(0.25, 0.25, -2);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 4;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed()) {}
    output.Store(i * 4, query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedInstanceID() : 0xffffffff);
}
"#;
        let guest_source = if static_descriptor {
            std::borrow::Cow::Owned(source.replace("DESCRIPTORS_VOLATILE | ", ""))
        } else {
            std::borrow::Cow::Borrowed(source)
        };
        let guest_code = crate::hlsl::dxc_compile_for("guest AS table", &guest_source, "main", "cs_6_6").unwrap();
        let host_source = source
            .replace("RaytracingAccelerationStructure scene : register(t0);", "cbuffer Binding : register(b0) { uint tableOffset; }")
            .replace("DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE))",
                "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")
            .replace("    RayDesc ray;", "    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[tableOffset / 32];\n    RayDesc ray;");
        let code = crate::hlsl::dxc_compile_for("native heap-indexed AS table", &host_source, "main", "cs_6_6").unwrap();
        let (heap, handle) = crate::descriptor::test_view_heap(2);
        let set_view = |address| {
            let desc = [0, D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
            crate::descriptor::create_srv(null, null, &desc, handle);
        };
        // Record with one real device address, then choose the other before
        // the first Execute. Repeat the same recording with a new guest slot.
        set_view(addresses[1]);
        let mut signature = null;
        // SAFETY: the live shader and serialized root blob cover the sizes passed to the SDK.
        let root: ID3D12RootSignature = unsafe {
            let mut decoded: Option<ID3D12VersionedRootSignatureDeserializer> = None;
            D3D12CreateVersionedRootSignatureDeserializer(guest_code.as_ptr().cast(), guest_code.len(),
                &ID3D12VersionedRootSignatureDeserializer::IID, (&raw mut decoded).cast()).unwrap();
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(decoded.unwrap().GetUnconvertedRootSignatureDesc(), &mut blob, None).unwrap();
            let blob = blob.unwrap();
            assert_eq!(crate::root::create(null, 0, blob.GetBufferPointer().cast(), blob.GetBufferSize(),
                &crate::root::ROOT_SIGNATURE_IIDS[0], &mut signature), S_OK);
            host.device.CreateRootSignature(0, &code).unwrap()
        };
        // SAFETY: the shader and matching root signature remain live for pipeline creation.
        let pso: ID3D12PipelineState = unsafe { host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        }) }.unwrap();
        let mut allocator = null;
        let mut guest = null;
        assert_eq!(crate::list::create_allocator(null, 2, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(null, 0, 2, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut guest), S_OK);
        let list = crate::list::host_list(guest).unwrap();
        assert!(list.is_native_compute());
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_root_signature(true, signature);
        state.set_table(true, 0, handle);
        let plan = TablePlan::new(&[UsedResource { kind: ResourceType::Srv, root: RootType::Table,
            table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 }], &[]);
        let table = state.tables(list, &plan, true, &mut Vec::new(), &mut Vec::new());
        let &[(0, offset)] = &table[..] else { panic!("expected one leased AS descriptor table") };
        let heap_host = crate::descriptor::heap(heap).host().unwrap();
        let readback = host.read_back(16).unwrap();
        let output = super::create_default_buffer(&host.device, 16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS).unwrap();
        for resource in [&output, readback.resource()] {
            list.keep(resource);
        }
        list.keep(&root);
        list.keep(&pso);
        // SAFETY: this recording owns the root, resources and leased shader-visible descriptor range.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRoot32BitConstant(0, offset, 0);
            list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(readback.resource(), 0, &output, 0, 16);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        assert_eq!(slot::<extern "system" fn(This) -> i32>(guest, 0x48)(guest), S_OK);
        let (_, access) = list.compute_packet().unwrap();
        let access = access.unwrap();
        let record = access.descriptors.iter().find(|record| record.has_late_view()).unwrap();
        let static_words = crate::descriptor::record_at(handle).unwrap();
        assert!(record.accepts_current_view());

        let queue = crate::gpu_va::compute_queue_for_capture_fixture(&host.device, COMPUTE_GUEST).unwrap();
        // SAFETY: both test fences stay live through both native executions.
        let (gate, done): (ID3D12Fence, ID3D12Fence) = unsafe {
            (host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap())
        };
        let commit = || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !crate::gpu_va::native_committed(COMPUTE_GUEST) {
                assert!(Instant::now() < deadline, "native AS table flight did not issue");
                std::thread::yield_now();
            }
        };
        let read = |value, expected| {
            // SAFETY: the observed fence follows the copy into this live readback mapping.
            unsafe {
                let event = CreateEventW(None, false, false, None).unwrap();
                done.SetEventOnCompletion(value, event).unwrap();
                let waited = WaitForSingleObject(event, 5_000);
                CloseHandle(event).unwrap();
                assert_eq!(waited, WAIT_OBJECT_0);
                assert_eq!(readback.data().cast::<[u32; 4]>().read_unaligned(), [expected; 4]);
            }
        };
        if !static_descriptor {
            set_view(addresses[0]);
        }
        unsafe { queue.Wait(&gate, 1).unwrap() };
        let (first, _) = crate::list::detach(&[guest]);
        crate::gpu_va::submit_compute(&host.device, COMPUTE_GUEST, 0, first).unwrap();
        commit();
        unsafe { queue.Signal(&done, 1).unwrap(); queue.Wait(&gate, 2).unwrap() };
        if static_descriptor {
            assert_eq!(crate::descriptor::record_at(handle), Some(static_words));
        } else {
            set_view(addresses[1]);
        }
        let (second, _) = crate::list::detach(&[guest]);
        if let Some(second_builder) = second_builder {
            host.execute(&[&second_builder]);
        }
        crate::gpu_va::submit_compute(&host.device, COMPUTE_GUEST, 0, second).unwrap();
        for address in addresses {
            mgr.as_map.write().unwrap().remove(&address);
        }
        assert!(generations.iter().all(|generation| generation.strong_count() > 0));
        unsafe { gate.Signal(1).unwrap() };
        read(1, 0xbeef);
        commit();
        if let Some((stale, stale_generation)) = stale {
            let (recycled, generation) = clone(addresses[1], hit);
            let recycled_address = super::tlas_binding(addresses[1]).unwrap();
            assert!(recycled_address.publication.issued.lock().unwrap().is_none());
            assert!(!generation.ptr_eq(&stale_generation));
            // Stale's descriptor address was destroyed and reused. Its
            // delayed issue must not publish into this new address lifetime.
            host.execute(&[&stale]);
            assert!(recycled_address.publication.issued.lock().unwrap().is_none());
            drop(recycled);
            mgr.as_map.write().unwrap().remove(&addresses[1]);
        }
        unsafe { queue.Signal(&done, 2).unwrap(); gate.Signal(2).unwrap() };
        read(2, u32::MAX);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !crate::gpu_va::mapping_ready(COMPUTE_GUEST) {
            assert!(Instant::now() < deadline, "native AS table flight did not retire");
            std::thread::yield_now();
        }
        assert!(generations.iter().all(|generation| generation.strong_count() == 0));
        if static_descriptor {
            assert_eq!(crate::descriptor::record_at(handle), Some(static_words));
            assert!(super::tlas_binding(hit).is_some());
            set_view(hit);
            assert_ne!(crate::descriptor::record_at(handle), Some(static_words));
            assert!(!record.accepts_current_view(), "a static guest AS descriptor accepted a different guest address");
        }
        drop(access);
        release(guest);
        release(allocator);
        release(signature);
        crate::descriptor::test_release_heap(heap);
        readback.recycle();
        crate::gpu_va::retire_mapping_lane(COMPUTE_GUEST);
        assert!(host.log_messages().is_none(), "D3D12 debug layer reported an AS table error");
        if static_descriptor {
            eprintln!("Static Compute AS descriptor with DATA_VOLATILE kept identical guest words while two flights observed distinct issued TLAS generations");
        } else if same_address {
            eprintln!("Volatile Compute AS table used issued A then issued B while C was unissued at the same VA; delayed C could not publish to the recycled VA");
        } else {
            eprintln!("Volatile Compute AS table rebound after Close; overlapping captures returned distinct hits and misses and retained both generations only through their fences");
        }
    }

    #[cfg(feature = "diagnostics")]
    fn tlas_native_compute_reader(
        host: &crate::host::Host, mgr: &super::HwRtManager, builder: &crate::host::HostList,
        version: &std::sync::Arc<super::HostAs>, guest_va: u64,
    ) {
        use crate::object::{S_OK, This, guid, release, slot};
        use std::time::{Duration, Instant};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::{GUID, Interface};

        const COMPUTE_GUEST: usize = 0xfe10;
        let null: This = std::ptr::null();
        let mut device = null;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), S_OK);
        let iid = |id: GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let mut allocator = null;
        assert_eq!(crate::list::create_allocator(device, 2, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        let mut guest = null;
        assert_eq!(crate::list::create_list(device, 0, 2, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut guest), S_OK);
        let compute = crate::list::host_list(guest).expect("native Compute recording");
        assert!(compute.is_native_compute());
        let compute4 = compute.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        let captured = super::tlas_gpu_va(compute, guest_va);
        assert_eq!(captured, version.gpu_va);
        let output = ray_query_copy_results(host, mgr, compute, &compute4,
            RayStructures::Top([captured; 4]), RayFixture::Opaque);
        // A different native AS generation may be written while the held
        // reader only shares the immutable source with the copy.
        let unrelated = host.new_list().unwrap();
        let unrelated4 = unrelated.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        let unrelated_va = guest_va + 0x10000;
        mgr.execute_copy(&unrelated, unrelated_va, guest_va, super::NativeAsCopy::Clone);
        let unrelated_gpu = super::tlas_gpu_va(&unrelated, unrelated_va);
        let unrelated_output = ray_query_copy_results(host, mgr, &unrelated, &unrelated4,
            RayStructures::Top([unrelated_gpu; 4]), RayFixture::Opaque);
        unrelated.close();
        let close: extern "system" fn(This) -> i32 = slot(guest, 0x48);
        assert_eq!(close(guest), S_OK);
        let (lists, order) = crate::list::detach(&[guest]);
        assert_eq!(order, [0]);
        release(guest);
        release(allocator);

        let queue = crate::gpu_va::compute_queue_for_capture_fixture(&host.device, COMPUTE_GUEST).unwrap();
        // SAFETY: queue, fence and event remain live until each signal retires.
        let (gate, compute_done) = unsafe {
            let gate: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            (gate, done)
        };
        crate::gpu_va::submit_compute(&host.device, COMPUTE_GUEST, 0, lists).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !crate::gpu_va::native_committed(COMPUTE_GUEST) {
            assert!(Instant::now() < deadline, "native Compute reader did not issue");
            std::thread::yield_now();
        }
        // SAFETY: the queue signal follows the reader that was just issued.
        unsafe { queue.Signal(&compute_done, 1).unwrap() };
        let (_, previous) = crate::gpu_va::acceleration_point_fixture(version).unwrap();
        let witness = std::thread::spawn({
            let captured = version.clone();
            move || {
                let blocked = (|| {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        if let Some((fence, value)) = crate::gpu_va::acceleration_point_fixture(&captured)
                            && value > previous
                        {
                            std::thread::sleep(Duration::from_millis(100));
                            // SAFETY: the witness retains the live Direct fence.
                            return unsafe { fence.GetCompletedValue() } < value;
                        }
                        if Instant::now() >= deadline {
                            return false;
                        }
                        std::thread::yield_now();
                    }
                })();
                // SAFETY: release the live GPU gate even if the observation failed.
                unsafe { gate.Signal(1).unwrap() };
                blocked
            }
        });
        host.execute(&[&unrelated]);
        // SAFETY: this synchronous Direct submission completed its four writes.
        assert_eq!(unsafe { unrelated_output.data().cast::<[u32; 4]>().read_unaligned() }, [0xbeef; 4]);
        assert_eq!(unsafe { compute_done.GetCompletedValue() }, 0, "an unrelated AS write waited for the Compute reader");
        host.execute(&[builder]);
        assert!(witness.join().unwrap(), "repeated Direct AS writes passed an outstanding Compute reader");
        // SAFETY: the Direct writer waited for an internal Compute fence,
        // and this marker is queued just after it on the same native lane.
        unsafe {
            let event = CreateEventW(None, false, false, None).unwrap();
            compute_done.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 5_000);
            CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            assert_eq!(output.data().cast::<[u32; 4]>().read_unaligned(), [0xbeef; 4]);
        }
        output.recycle();
        unrelated_output.recycle();
        mgr.as_map.write().unwrap().remove(&unrelated_va);
        crate::gpu_va::retire_mapping_lane(COMPUTE_GUEST);
        eprintln!("Native Compute RayQuery guarded re-Execute of its Direct TLAS writer while a separate TLAS clone and four independent hit IDs completed");

        for late in [false, true] {
            let empty_va = guest_va + 0x20000 + u64::from(late) * 0x10000;
            native_compute_tlas_direct_prefix(host, mgr, device, empty_va, COMPUTE_GUEST, late);
        }
    }

    #[cfg(feature = "diagnostics")]
    fn native_compute_tlas_direct_prefix(
        host: &crate::host::Host, mgr: &super::HwRtManager, device: crate::object::This,
        empty_va: u64, compute_guest: usize, late: bool,
    ) {
        use crate::object::{S_OK, This, guid, release, slot};
        use std::time::{Duration, Instant};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::{GUID, Interface};

        // A genuine empty guest TLAS is buildable on Compute without an
        // instance-remap upload. Its native result must also order Direct.
        let null: This = std::ptr::null();
        let iid = |id: GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let create = |kind| {
            let mut allocator = null;
            let mut guest = null;
            assert_eq!(crate::list::create_allocator(device, kind, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(device, 0, kind, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut guest), S_OK);
            (guest, allocator)
        };
        let (guest, allocator) = create(2);
        let close: extern "system" fn(This) -> i32 = slot(guest, 0x48);
        let build = crate::list::host_list(guest).unwrap();
        assert!(build.is_native_compute());
        mgr.execute_build(build, &mut false, &super::OwnedBuild {
            dest_va: empty_va, source_va: 0, is_tlas: true, is_rehydrate: false, flags: 0, num_descs: 0,
            instance_descs_va: 0, geometries: Vec::new(), postbuild: Vec::new(),
        });
        let empty = mgr.as_map.read().unwrap().get(&empty_va).unwrap().clone();
        assert_ne!(empty.gpu_va, mgr.empty_tlas.gpu_va);
        assert!(crate::gpu_va::acceleration_point_fixture(&empty).is_none());
        let build4 = build.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        let same_recording = super::tlas_gpu_va(build, empty_va);
        let compute_miss = ray_query_copy_results(host, mgr, build, &build4,
            RayStructures::Top([same_recording; 4]), RayFixture::Opaque);
        assert_eq!(close(guest), S_OK);
        let (lists, order) = crate::list::detach(&[guest]);
        assert_eq!(order, [0]);
        release(guest);
        release(allocator);

        let (prefix_guest, prefix_allocator) = create(0);
        let prefix = crate::list::host_list(prefix_guest).unwrap();
        let prefix_readback = host.read_back(16).unwrap();
        const PREFIX: [u32; 4] = [0x41937f28, 0x87314156, 0x2aae4dc6, 0x66e8f621];
        let (upload, data) = prefix.upload(host, 16).unwrap();
        // SAFETY: the upload and readback each cover sixteen bytes and the
        // command list and this scope retain both resources through the copy.
        unsafe {
            data.cast::<[u32; 4]>().write_unaligned(PREFIX);
            prefix.list.CopyBufferRegion(prefix_readback.resource(), 0, &upload, 0, 16);
        }
        assert_eq!(close(prefix_guest), S_OK);

        let (direct_guest, direct_allocator) = create(0);
        let direct = crate::list::host_list(direct_guest).unwrap();
        let direct4 = direct.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
        assert_eq!(super::tlas_gpu_va(direct, empty_va), empty.gpu_va);
        let direct_miss = ray_query_copy_results(host, mgr, direct, &direct4,
            RayStructures::Top([empty.gpu_va; 4]), RayFixture::Opaque);
        assert_eq!(close(direct_guest), S_OK);

        let queue = crate::gpu_va::compute_queue_for_capture_fixture(&host.device, compute_guest).unwrap();
        // SAFETY: the witness releases the live native queue's gate.
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        // SAFETY: the queue-local observer signals just before the dependency.
        let boundary: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { queue.Wait(&gate, 1).unwrap() };
        crate::gpu_va::submit_compute(&host.device, compute_guest, 0, lists).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !crate::gpu_va::native_committed(compute_guest) {
            assert!(Instant::now() < deadline, "native Compute empty writer did not issue");
            std::thread::yield_now();
        }
        let (producer, producer_value) = crate::gpu_va::acceleration_point_fixture(&empty).unwrap();
        let witness = std::thread::spawn({
            let empty = empty.clone();
            let boundary = boundary.clone();
            let prefix_data = prefix_readback.data() as usize;
            move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                let observed = loop {
                    // SAFETY: the witness owns the live boundary and producer fences.
                    if unsafe { boundary.GetCompletedValue() } == 1
                        && let Some((fence, value)) = crate::gpu_va::acceleration_read_point_fixture(&empty)
                    {
                        // SAFETY: late mode's prefix precedes the observed Signal. Ordinary mode
                        // reads the data only after the whole original submission completes.
                        break unsafe {
                            (!late || (prefix_data as *const [u32; 4]).read_unaligned() == PREFIX)
                                && producer.GetCompletedValue() < producer_value
                                && fence.GetCompletedValue() < value
                        };
                    }
                    if Instant::now() >= deadline {
                        break false;
                    }
                    std::thread::yield_now();
                };
                // SAFETY: release the same live fence the native producer waits for.
                unsafe { gate.Signal(1).unwrap() };
                observed
            }
        });
        crate::gpu_va::observe_direct_acceleration_boundary(boundary);
        let grouped = if late {
            let (lists, order) = crate::list::detach(&[prefix_guest, direct_guest]);
            assert_eq!(order, [0, 1]);
            let (before, _) = crate::host::submissions();
            host.execute_parts(lists, order, &[1], crate::host::DirectQueueSource::Internal) == before + 1
        } else {
            host.execute(&[prefix, direct]);
            true
        };
        assert!(witness.join().unwrap(), "Direct dependency was not observed at the expected boundary, late={late}");
        assert!(grouped, "the two guest parts must stay inside one Direct host submission");
        let (fence, value) = crate::gpu_va::acceleration_read_point_fixture(&empty).unwrap();
        // SAFETY: each list's readback copy precedes the completed Direct fence.
        unsafe {
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(value, event).unwrap();
            let waited = WaitForSingleObject(event, 5_000);
            CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            assert_eq!(prefix_readback.data().cast::<[u32; 4]>().read_unaligned(), PREFIX);
            assert_eq!(compute_miss.data().cast::<[u32; 4]>().read_unaligned(), [u32::MAX; 4]);
            assert_eq!(direct_miss.data().cast::<[u32; 4]>().read_unaligned(), [u32::MAX; 4]);
        }
        release(prefix_guest);
        release(prefix_allocator);
        release(direct_guest);
        release(direct_allocator);
        prefix_readback.recycle();
        compute_miss.recycle();
        direct_miss.recycle();
        mgr.as_map.write().unwrap().remove(&empty_va);
        crate::gpu_va::retire_mapping_lane(compute_guest);
        if late {
            eprintln!("Direct independent prefix completed before the existing guest part boundary for gated Compute TLAS consumption");
        } else {
            eprintln!("Ordinary Direct batch retained its original Execute boundary and respected the gated Compute TLAS dependency");
        }
    }

    enum RayStructures {
        Bottom([u64; 4]),
        Top([u64; 4]),
    }

    fn ray_query_copy_results(
        host: &crate::host::Host,
        mgr: &super::HwRtManager,
        list: &crate::host::HostList,
        list4: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList4,
        structures: RayStructures,
        rays: RayFixture,
    ) -> crate::texback::ReadBack {
        use super::create_default_buffer;
        use windows::Win32::Graphics::Direct3D12::*;

        let shader = r#"
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer results : register(u0);
cbuffer Slot : register(b0) { uint index; };
#if PROCEDURAL
groupshared uint candidate_count[2];
groupshared uint commit_count[2];
#endif
[RootSignature("SRV(t0), UAV(u0), RootConstants(num32BitConstants=1, b0)")]
#if CALLBACK
[WaveSize(HOST_WAVE)]
[numthreads(64, 1, 1)]
#else
[numthreads(1, 1, 1)]
#endif
void main(uint thread : SV_GroupIndex) {
    RayDesc ray;
    ray.Origin = float3(0.25, 0.25, -2);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 4;
#if AABB_INDICES
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    uint mask = 0;
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            uint primitive = query.CandidatePrimitiveIndex();
            mask |= primitive < 31 ? 1u << primitive : 0x80000000u;
        }
    }
    results.Store(index * 4, mask);
#else
#if CALLBACK
#if PAIRED
    uint lane = thread;
#else
    uint lane = WaveGetLaneIndex();
#endif
    if (lane >= 48) ray.Origin.x = 4.0;
    uint count = 0;
#if PROCEDURAL
    if (thread < 2) {
        candidate_count[thread] = 0;
        commit_count[thread] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint saw_candidate = 0;
#else
    uint shuffled = 0xffffffff;
#endif
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed()) {
#if PROCEDURAL
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            saw_candidate = 1;
            InterlockedAdd(candidate_count[lane >> 5], 1);
            if ((lane & 1) == 0) {
                InterlockedAdd(commit_count[lane >> 5], 1);
#if !PAIRED
                uint4 ballot = WaveActiveBallot(true);
                count = countbits(ballot.x) + countbits(ballot.y);
#endif
                query.CommitProceduralPrimitiveHit(2.25);
            }
        }
#else
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && (lane & 1) == 0) {
            uint4 ballot = WaveActiveBallot(true);
            count = countbits(ballot.x) + countbits(ballot.y);
            shuffled = WaveReadLaneAt(lane, 40);
            query.CommitNonOpaqueTriangleHit();
        }
#endif
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed()) {}
#endif
#if PROCEDURAL
    bool hit = query.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT;
    GroupMemoryBarrierWithGroupSync();
#if PAIRED
    // Both halves have left traversal. This fixture has one AABB per ray, so
    // the counters describe the same candidate set as the native ballot.
    count = hit ? commit_count[0] + commit_count[1] : 0;
#endif
    uint callbacks = candidate_count[0] + candidate_count[1];
    results.Store4((index * 64 + lane) * 16, uint4(
        hit ? query.CommittedInstanceID() : 0xffffffff, callbacks * 2 + saw_candidate,
        count, hit ? asuint(query.CommittedRayT()) : 0));
#else
    uint id = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT
        ? query.CommittedInstanceID() : 0xffffffff;
#if CALLBACK
    results.Store4((index * 64 + lane) * 16, uint4(id, WaveGetLaneCount(), count, shuffled));
#else
    results.Store(index * 4, id);
#endif
#endif
#endif
}
"#;
        let callback = !matches!(rays, RayFixture::Opaque | RayFixture::ProceduralIndices);
        let wave_size = if rays.paired() { 32 } else { 64 };
        let shader = format!(
            "#define CALLBACK {}\n#define PROCEDURAL {}\n#define PAIRED {}\n#define AABB_INDICES {}\n#define HOST_WAVE {wave_size}\n{shader}",
            u8::from(callback), u8::from(rays.procedural()), u8::from(rays.paired()), u8::from(rays == RayFixture::ProceduralIndices),
        );
        let code = crate::hlsl::dxc_compile_for("AS copy test", &shader, "main", "cs_6_6").unwrap();
        let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code) }.unwrap();
        let pso: ID3D12PipelineState = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }.unwrap();

        let result_bytes = if callback { 4 * 64 * 16 } else { 16 };
        let output = create_default_buffer(&host.device, result_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS).unwrap();
        let readback = host.read_back(result_bytes).unwrap();
        let tops = match structures {
            RayStructures::Top(tops) => tops,
            RayStructures::Bottom(addresses) => {
                let (upload, mapped) = host.upload_buffer(4 * 64).unwrap();
                let mut tops = [0; 4];
                for (i, bottom) in addresses.into_iter().enumerate() {
                    let item = D3D12_RAYTRACING_INSTANCE_DESC {
                        Transform: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
                        _bitfield1: (0xff << 24) | 0xf00d,
                        AccelerationStructure: bottom,
                        ..Default::default()
                    };
                    unsafe { mapped.add(i * 64).cast::<D3D12_RAYTRACING_INSTANCE_DESC>().write_unaligned(item) };
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                        NumDescs: 1,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            InstanceDescs: unsafe { upload.GetGPUVirtualAddress() } + (i * 64) as u64,
                        },
                        ..Default::default()
                    };
                    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
                    let top = create_default_buffer(&host.device, info.ResultDataMaxSizeInBytes,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE).unwrap();
                    let scratch = create_default_buffer(&host.device, info.ScratchDataSizeInBytes,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).unwrap();
                    list.keep(&top);
                    list.keep(&scratch);
                    unsafe {
                        tops[i] = top.GetGPUVirtualAddress();
                        list4.BuildRaytracingAccelerationStructure(
                            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                                DestAccelerationStructureData: tops[i],
                                Inputs: inputs,
                                SourceAccelerationStructureData: 0,
                                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                            },
                            None,
                        );
                    }
                }
                list.keep(&upload);
                tops
            }
        };
        list.keep(&root);
        list.keep(&pso);
        list.keep(&output);
        unsafe {
            list4.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
            list4.SetComputeRootSignature(&root);
            list4.SetPipelineState(&pso);
            list4.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            for (i, top) in tops.into_iter().enumerate() {
                list4.SetComputeRootShaderResourceView(0, top);
                list4.SetComputeRoot32BitConstant(2, i as u32, 0);
                list4.Dispatch(1, 1, 1);
            }
            list4.ResourceBarrier(&[crate::host::transition(
                &output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list4.CopyBufferRegion(readback.resource(), 0, &output, 0, result_bytes);
            list4.ResourceBarrier(&[crate::host::transition(
                &output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        readback
    }

    #[test]
    fn native_copy_modes_keep_their_sdk_contract() {
        use super::NativeAsCopy;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
        };
        let allow = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        assert_eq!(NativeAsCopy::guest(0), Some(NativeAsCopy::Clone));
        assert_eq!(NativeAsCopy::guest(1), Some(NativeAsCopy::Compact));
        for mode in [2, 3, 4, u32::MAX] {
            assert!(NativeAsCopy::guest(mode).is_none());
        }
        assert_eq!(NativeAsCopy::Clone.native(0), Some(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE));
        assert!(NativeAsCopy::Compact.native(0).is_none());
        assert_eq!(NativeAsCopy::Compact.native(allow), Some(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT));
    }

    #[test]
    fn native_copy_snapshots_are_never_evicted_into_mutable_geometry_recipes() {
        let mut lru = BlasLru::new(10);
        let source = 0x100;
        let dest = 0x200;
        lru.asked(&blas(source, 0), 1);
        lru.asked(&blas(dest, 0), 1);
        lru.keep_snapshot(dest, 2);
        let live = [
            LiveBlas { keys: vec![source], bytes: 256 },
            LiveBlas { keys: vec![dest], bytes: 256 },
        ];
        assert_eq!(lru.victims(100, &live, 512, 2, |_| false), [0]);
        lru.evict(dest);
        let s = lru.submit(100);
        lru.complete(s, [dest]);
        assert!(lru.take_wanted().is_empty());
    }
}
