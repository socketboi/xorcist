//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;

use xorcist_formats::texture;

/// `XORCIST_DEMOTE=1`: textures unused longest made small while the card is
/// over its budget.
#[cfg(windows)]
mod demote;

/// `XORCIST_TEX_RESIDENCY=1`: the card kept under a target by evicting the
/// textures no shader sampled for longest whole, to tiny copies.
#[cfg(windows)]
mod texres;

/// `XORCIST_TEX_PARK=2`: host copies moved whole between the card and the
/// PC's memory to keep the card under its target.
#[cfg(windows)]
mod park;

/// `XORCIST_TEXTURE_QUALITY=high|medium`: large textures' host copies made
/// without their top level(s) for the run.
#[cfg(windows)]
pub(crate) mod quality;

/// Since the start, by `XORCIST_TEX_PARK=2`: copies parked and their bytes,
/// copies brought back to the card and their bytes (`crate::pool`'s line).
#[cfg(windows)]
pub(crate) use park::MOVES as PARK_MOVES;

/// `XORCIST_TEX_PARK_CHECK=1` (off by default; counted always, said with
/// the park's line): what proves that no slot shows a host copy before its
/// bytes are in. Since the start, by the indices below.
#[cfg(windows)]
pub(crate) static PARK_CHECK: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Slots made at once (not after an upload) from a host copy no upload has
/// filled yet, of a texture whose copy was moved: the fault this guards
/// against (the aim: 0).
#[cfg(windows)]
pub(crate) const CHECK_MOVED_EARLY: usize = 0;
/// The same of any other texture (a first copy: as before the park, stage 1
/// too; the lists already on the card may read it for a frame).
#[cfg(windows)]
pub(crate) const CHECK_OTHER_EARLY: usize = 1;
/// Slots of moved copies left showing the old copy until the new one's
/// upload has run.
#[cfg(windows)]
pub(crate) const CHECK_DEFERRED: usize = 2;
/// Of those, made again from the new copy once that upload had run.
#[cfg(windows)]
pub(crate) const CHECK_FLIPPED: usize = 3;

/// Whether title texture `this`'s host copy was moved whole and its new
/// copy is not known shown yet ([`Hosted::moved`]).
#[cfg(windows)]
pub(crate) fn park_moved(this: This) -> bool {
    !this.is_null() && resource(this).host.moved.load(std::sync::atomic::Ordering::Relaxed)
}

/// A slot was made again from the moved copy of title texture `this` after
/// its upload had run: later slots of it may be made at once.
#[cfg(windows)]
pub(crate) fn park_moved_shown(this: This) {
    if !this.is_null() {
        resource(this).host.moved.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// [`PARK_CHECK`]: a slot of title texture `this` is made at once from its
/// host copy; counted when no upload has filled that copy yet.
#[cfg(windows)]
pub(crate) fn park_check_at_once(this: This) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let Some(copy) = made_copy(this) else { return };
    if copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return;
    }
    let i = if park_moved(this) { CHECK_MOVED_EARLY } else { CHECK_OTHER_EARLY };
    PARK_CHECK[i].fetch_add(1, Relaxed);
}

/// Whether texture residency is on (`XORCIST_TEX_RESIDENCY=1` with
/// `XORCIST_SAMPLED_MARKS=1`).
#[cfg(windows)]
pub(crate) fn tex_residency_on() -> bool {
    texres::on()
}

/// Whether texture residency has textures evicted to their tiny copies.
#[cfg(windows)]
pub(crate) fn tex_residency_watching() -> bool {
    texres::watching()
}

/// A readback of the sampled marks completed (`crate::sampled`).
#[cfg(windows)]
pub(crate) fn tex_residency_poke() {
    texres::poke();
}

/// Whether title texture `this` is evicted to its tiny copy by texture
/// residency: its tiny copy is made whatever the room.
#[cfg(windows)]
pub(crate) fn tex_residency_evicted(this: This) -> bool {
    texres::evicted_tiny(this)
}

/// Whether texture residency runs in mode 2 (`XORCIST_TEX_RESIDENCY=2`).
#[cfg(windows)]
pub(crate) fn tex_residency_two() -> bool {
    texres::two()
}

/// Whether texture residency runs in mode 3 (`XORCIST_TEX_RESIDENCY=3`).
#[cfg(windows)]
pub(crate) fn tex_residency_three() -> bool {
    texres::three()
}

/// Texture residency mode 3: a texture pass of a view heap lets the
/// textures made small for want of room grow, by the room eviction made
/// and a byte budget a frame, the most recently sampled first.
#[cfg(windows)]
pub(crate) fn tex_residency_grow(memory: Option<[u64; 4]>, frame: u64) {
    texres::grow_three(memory, frame);
}

/// Texture residency mode 3: the frames between two readbacks of the
/// sampled marks (full rate for a while after a large camera move, an
/// eviction or a return; else one in `XORCIST_TEX_RESIDENCY_MARKS_EVERY`).
/// `None`: not mode 3.
#[cfg(windows)]
pub(crate) fn tex_residency_marks_cadence(frame: u64) -> Option<u64> {
    texres::marks_cadence(frame)
}

/// Texture residency mode 3: a readback of the marks copied in frame
/// `copied` was consumed in frame `frame`: `marked` slots, `fresh` of them
/// not marked in the readback before, the consuming took `nanos`.
#[cfg(windows)]
pub(crate) fn tex_residency_marks_read(copied: u64, frame: u64, marked: u64, fresh: u64, nanos: u64) {
    texres::marks_read(copied, frame, marked, fresh, nanos);
}

/// Texture residency mode 2: the title slots of heap `heap_id` whose
/// texture came back from its tiny copy, for the texture pass to serve
/// first, whatever its time, bytes and the card's room.
#[cfg(windows)]
pub(crate) fn tex_residency_urgent(heap_id: u64) -> Vec<u32> {
    texres::urgent(heap_id)
}

/// Texture residency mode 2: urgent slots of heap `heap_id` the pass did
/// not find due; asked again at its next run.
#[cfg(windows)]
pub(crate) fn tex_residency_urgent_again(heap_id: u64, slots: Vec<u32>) {
    texres::urgent_again(heap_id, slots);
}

/// Texture residency mode 2, the defragmentation of texture blocks
/// (`XORCIST_TEX_DEFRAG=1`): records this frame's moves into `list` (the
/// present's, on the direct queue) and whether it recorded any (then
/// [`tex_defrag_sent`] after its submission).
#[cfg(windows)]
pub(crate) fn tex_defrag_on_present(
    host: &crate::host::Host,
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    frame: u64,
) -> bool {
    texres::defrag_on_present(host, list, frame)
}

/// The list [`tex_defrag_on_present`] recorded into was submitted with
/// fence value `fence` (0: run and waited for already).
#[cfg(windows)]
pub(crate) fn tex_defrag_sent(fence: u64) {
    texres::defrag_sent(fence);
}

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn levels_from(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

#[cfg(test)]
pub(crate) fn readback_test_descriptions() -> (HeapProperties, ResourceDesc) {
    (
        HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 0, visible_nodes: 0 },
        ResourceDesc {
            dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array_size: 1,
            mip_levels: 1, format: 41, sample_count: 1, sample_quality: 0, layout: 0, flags: 4,
        },
    )
}

/// As [`readback_test_descriptions`], a 256x256 R8_UNORM render target: the
/// kind the title's water reads on the CPU (#4533).
#[cfg(test)]
pub(crate) fn target_readback_test_descriptions() -> (HeapProperties, ResourceDesc) {
    let (heap, desc) = readback_test_descriptions();
    (heap, ResourceDesc { format: 61, flags: 1, ..desc })
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// normal_placed (descriptor.rs) clears the padding words on either side of these spans.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
#[cfg(windows)]
const ALLOW_DISPLAY: u32 = 0x8;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// Bytes, width and height of one complete storage block. Packed RGB
/// shares two color components across two adjacent texels on the same row.
fn texel_block(format: u32) -> Option<(u64, u64, u64)> {
    if matches!(format, 68 | 69) {
        return Some((4, 2, 1));
    }
    let (bytes, block) = element(format)?;
    Some((bytes, block, block))
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`xorcist-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick,
/// 2 and 3 the 64 KiB standard mode (`texture::layout_swizzle`).
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = texture::layout_swizzle(dimension, desc.layout, desc.flags)?;
    texture::Texture::resource(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    }, desc.flags, crate::console::current().pipes())
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        return layout_footprint(desc, &t);
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block_width, block_height) = texel_block(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block_width);
            let h = (height >> mip).max(1).div_ceil(block_height);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// The known console layout's alignment, including any larger requested
/// alignment. Unknown formats can use the generic size estimate for resource
/// allocation, but the estimate cannot prove that title memory is absent.
fn layout_footprint(desc: &ResourceDesc, layout: &texture::Texture) -> Option<AllocationInfo> {
    let alignment = desc.alignment.max(layout.alignment);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo { size: layout.size.checked_next_multiple_of(alignment)?, alignment })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// Last physical page generation shared by this twin and an aliased DSV.
    pub(crate) alias_generation: std::sync::atomic::AtomicU64,
    pub(crate) subresources: std::sync::Mutex<crate::host::depth_twin::TwinVersions>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    /// Immutable SRVs and DSVs for the depth-plane pass, created on its first use.
    pub(crate) plane_views: std::sync::Mutex<Option<crate::host::depth_twin::PlaneViews>>,
    /// Immutable SRV/UAV pairs of the depth plane and its compute twin.
    pub(crate) plane_seed_views: std::sync::Mutex<[Option<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap>; 2]>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether title texture `this` already has a lazily allocated colour twin.
#[cfg(windows)]
pub(crate) fn has_twin(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    if !lazy_twins() {
        // Made at the first question, so no sync into the twin is skipped
        // (a twin made later started from stale content: block artifacts).
        return ensure_twin(this).is_some();
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    made.as_ref().is_some_and(|(_, twin)| twin.is_some())
}

/// `XORCIST_LAZY_TWINS=1`: depth reads defer allocating the twin until a UAV
/// view or a DSV writer needs to track its contents.
#[cfg(windows)]
fn lazy_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_LAZY_TWINS").is_some_and(|v| v == "1"))
}

/// Ensures title texture `this`'s depth-UAV colour twin is allocated if eligible.
#[cfg(windows)]
fn ensure_twin(this: This) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.flags & 6 != 6 || r.desc.dimension == BUFFER {
        return None;
    }
    // Ensure the primary host texture exists first.
    let _ = hosted(this, true)?;
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let (host, twin) = made.as_mut()?;
    if let Some(existing) = twin.as_ref() {
        return Some(existing.clone());
    }
    if r.host.twin_tried.swap(true, Relaxed) {
        return None;
    }
    let created = twin_texture(&r.desc, &host.texture, host.mapped);
    if r.desc.flags & 6 == 6 {
        tracing::info!(
            resource = ?this,
            desc = ?r.desc,
            twin = created.is_some(),
            "depth texture with unordered access (lazy twin)"
        );
    }
    *twin = created.clone();
    created
}

/// The colour twin of title texture `this`, if it has one (allocated lazily on
/// first UAV use).
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    ensure_twin(this)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = ensure_twin(this)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    Some(unsafe { &*std::ptr::from_ref(&twin.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let twin = ensure_twin(this)?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `XORCIST_DEPTH_TWINS=0` makes none (such views stay null),
/// `XORCIST_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `XORCIST_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    mapped: bool,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("XORCIST_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("XORCIST_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    let initial = if mapped { 0 } else { UNORDERED_ACCESS };
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(initial as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    #[cfg(feature = "diagnostics")]
    if mapped { crate::replay::record::register_mapped_depth_counterpart(&texture); }
    let _ = crate::host::resident_soon(&host.device, &texture, false);
    crate::cardledger::made(&host.device, &texture, crate::cardledger::Kind::TwinTexture);
    crate::host::hot(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil && !mapped {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        crate::cardledger::retag(&buffer, crate::cardledger::Kind::TwinTexture);
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("XORCIST_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(initial as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            #[cfg(feature = "diagnostics")]
            if mapped { crate::replay::record::register_mapped_depth_counterpart(&texture); }
            let _ = crate::host::resident_soon(&host.device, &texture, false);
            crate::cardledger::made(&host.device, &texture, crate::cardledger::Kind::TwinTexture);
            crate::host::hot(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            let mut plane = HostTexture::new(texture, initial);
            plane.mapped = mapped;
            std::sync::Arc::new(plane)
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    // SAFETY: the live native texture resolves any implicit mip count.
    let host_layout = unsafe { depth.GetDesc() };
    let mut colour = HostTexture::new(texture, initial);
    colour.mapped = mapped;
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(colour),
        behind: std::sync::atomic::AtomicU32::new(0),
        alias_generation: Default::default(),
        subresources: std::sync::Mutex::new(crate::host::depth_twin::TwinVersions::new(host_layout.MipLevels, host_layout.DepthOrArraySize, stencil)),
        through,
        plane,
        plane_views: Default::default(),
        plane_seed_views: Default::default(),
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Views made in another format than their typed host texture's, since the
/// start ([`note_cast`]).
pub(crate) static CAST_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a `kind` of view ("render target", "shader resource", ...) whose
/// title format `view` is not its typed host texture's `own`: D3D12 has
/// such a view read or write in the texture's format (shader views are
/// given it, `descriptor::host::fits`) or leaves it to the driver (render
/// targets), so an sRGB view of UNORM memory loses its conversion - linear
/// light stored in 8 bits without it keeps few steps in the dark. Each pair
/// is said once, with what the host allows of format casts.
/// shortcut: instrumentation for the posterised colours on NVIDIA
/// (2026-11-26); typeless host textures and the same format pass silently.
#[cfg(windows)]
pub(crate) fn note_cast(kind: &'static str, own: u32, view: u32) {
    if view == 0 || view == own || target_format(view) == own {
        return;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if typeless {
        return;
    }
    CAST_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<(&'static str, u32, u32)>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 128 && seen.insert((kind, own, view)) {
        let (fully_typed, relaxed) = casting_support();
        tracing::info!(
            kind,
            texture_format = own,
            view_format = view,
            same_family = family(own) == family(view),
            srgb_pair = SRGB.iter().any(|&(s, l)| (s == view && l == own) || (s == own && l == view)),
            host_casts_fully_typed = fully_typed,
            host_relaxed_casts = relaxed,
            "a view in another format than its typed host texture"
        );
    }
}

/// Whether the host may view a typed texture in another format of its
/// family (`CastingFullyTypedFormatSupported`), and in castable formats
/// named at creation (`RelaxedFormatCastingSupported`).
#[cfg(windows)]
pub(crate) fn casting_support() -> (bool, bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    static SUPPORT: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *SUPPORT.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return (false, false);
        };
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: feature structures of their sizes.
        let (a, b) = unsafe {
            (
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
                ),
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                ),
            )
        };
        let support = (
            a.is_ok() && o3.CastingFullyTypedFormatSupported.as_bool(),
            b.is_ok() && o12.RelaxedFormatCastingSupported.as_bool(),
        );
        tracing::info!(fully_typed = support.0, relaxed = support.1, "host format casting");
        support
    })
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// A default single-slice Texture2D UAV inherits its typed host format.
/// Descriptor classification can ask before the texture has been materialised.
#[cfg(windows)]
pub(crate) fn default_texture_2d_uav_format(this: This) -> Option<u32> {
    let desc = &resource(this).desc;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.dimension != 3 || desc.depth_or_array_size != 1 || desc.flags & (DEPTH | UNORDERED) != UNORDERED {
        return None;
    }
    let format = target_format(pc_format(desc.format));
    // These allocations have typeless host backing and require an explicit view.
    if SRGB.iter().any(|&(srgb, _)| srgb == format) || (matches!(format, 16 | 17) && placed_colour_uav_layout(desc)) {
        return None;
    }
    Some(format)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a guest buffer, excluding trailing row padding.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block_width, block_height) = texel_block(self.format)?;
        if self.width == 0 || self.height == 0 || self.depth == 0 {
            return None;
        }
        let lines = u64::from(self.height).div_ceil(block_height).checked_mul(u64::from(self.depth))?;
        let row = u64::from(self.width).div_ceil(block_width).checked_mul(element)?;
        let pitch = u64::from(self.row_pitch);
        if pitch < row {
            return None;
        }
        pitch.checked_mul(lines - 1)?.checked_add(row)
    }

    /// The initialized fields and byte offset, without ABI padding.
    pub(crate) fn words(self) -> [u64; 4] {
        [
            self.offset,
            u64::from(self.format) | u64::from(self.width) << 32,
            u64::from(self.height) | u64::from(self.depth) << 32,
            u64::from(self.row_pitch),
        ]
    }

    pub(crate) fn from_words(words: [u64; 4]) -> Self {
        Self {
            offset: words[0],
            format: words[1] as u32,
            width: (words[1] >> 32) as u32,
            height: words[2] as u32,
            depth: (words[2] >> 32) as u32,
            row_pitch: words[3] as u32,
        }
    }

    /// The guest offset selects source bytes. Once staged in its own buffer,
    /// the Windows copy starts at zero while keeping a compatible row pitch.
    #[cfg(windows)]
    pub(crate) fn native_upload(self) -> Option<(NativePlacedFootprint, usize)> {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        if !self.row_pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) {
            return None;
        }
        let bytes = self.bytes()?;
        self.offset.checked_add(bytes)?;
        let bytes = usize::try_from(isize::try_from(bytes).ok()?).ok()?;
        Some((Self { offset: 0, ..self }.native(), bytes))
    }

    #[cfg(windows)]
    fn native(self) -> NativePlacedFootprint {
        use windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        NativePlacedFootprint {
            Offset: self.offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(self.format as i32),
                Width: self.width,
                Height: self.height,
                Depth: self.depth,
                RowPitch: self.row_pitch,
            },
        }
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block_width, block_height) = texel_block(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block_height) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block_width) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch.checked_mul(lines)?, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT as NativePlacedFootprint;

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// Rows written by one texture-to-buffer copy. The compact host copy has no
/// gaps between its slices. The guest advances by its full footprint height.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) struct ReadbackRows {
    pub(crate) row: usize,
    pub(crate) rows: usize,
    pub(crate) depth: usize,
    pub(crate) pitch: usize,
    pub(crate) slice_pitch: usize,
}

#[cfg(windows)]
impl ReadbackRows {
    pub(crate) fn guest_bytes(&self) -> usize {
        (self.depth - 1) * self.slice_pitch + (self.rows - 1) * self.pitch + self.row
    }
}

#[cfg(windows)]
impl PlacedFootprint {
    /// A compact host footprint and the first byte and row layout to update
    /// in the guest. Padding and texels outside the destination box stay put.
    pub(crate) fn readback_region(
        &self,
        origin: [u32; 3],
        extent: [u32; 3],
    ) -> Option<(NativePlacedFootprint, u64, u64, ReadbackRows)> {
        let bounds = [self.width, self.height, self.depth];
        for i in 0..3 {
            if extent[i] == 0 || origin[i].checked_add(extent[i])? > bounds[i] {
                return None;
            }
        }
        let (element, block) = element(self.format)?;
        let (bytes, wide, high) = if matches!(self.format, 68 | 69) {
            (4, 2, 1)
        } else {
            (element, block, block)
        };
        let [x, y, z] = origin.map(u64::from);
        if x % wide != 0 || y % high != 0 {
            return None;
        }
        let pitch = u64::from(self.row_pitch);
        if u64::from(self.width).div_ceil(wide) * bytes > pitch {
            return None;
        }
        let slice_pitch = pitch.checked_mul(u64::from(self.height).div_ceil(high))?;
        let offset = self
            .offset
            .checked_add(z.checked_mul(slice_pitch)?)?
            .checked_add((y / high).checked_mul(pitch)?)?
            .checked_add(x / wide * bytes)?;
        let [width, height, depth] = extent;
        // Placed footprints describe whole blocks even when the source mip is
        // narrower than one. A logical 1x1 BC mip has a 4x4 host footprint.
        let compact = Self {
            width: width.checked_next_multiple_of(wide as u32)?,
            height: height.checked_next_multiple_of(high as u32)?,
            depth: 1,
            ..*self
        };
        let (mut host, [slice_bytes, row, rows, _]) = compact.host_rows()?;
        host.depth = depth;
        let size = slice_bytes.checked_mul(u64::from(depth))?;
        let span = (u64::from(depth) - 1)
            .checked_mul(slice_pitch)?
            .checked_add((rows - 1).checked_mul(pitch)?)?
            .checked_add(row)?;
        offset.checked_add(span)?;
        usize::try_from(size).ok()?;
        usize::try_from(span).ok()?;
        let shape = ReadbackRows {
            row: row.try_into().ok()?,
            rows: rows.try_into().ok()?,
            depth: depth as usize,
            pitch: pitch.try_into().ok()?,
            slice_pitch: slice_pitch.try_into().ok()?,
        };
        Some((host.native(), size, offset, shape))
    }
}

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block_width, block_height) = texel_block(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block_width);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block_height);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block_width * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block_height).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries relative to the caller's base.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = 0u64;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                let offset = end.next_multiple_of(PLACEMENT);
                footprint.offset = base.wrapping_add(offset);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one's fields, then a sampler feedback
/// mip region (width, height, depth). As a C structure the region follows
/// the flags at once, in the 4 bytes the plain description ends with as
/// padding: 64 bytes, as the host's `D3D12_RESOURCE_DESC1`, not the 72 of
/// a plain description with the region after it. An array of them is read
/// at that stride.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 64);
const _: () = assert!(std::mem::offset_of!(ResourceDesc1, flags) == 48);
const _: () = assert!(std::mem::offset_of!(ResourceDesc1, mip_region) == 52);

impl ResourceDesc1 {
    /// The plain description it starts with.
    fn plain(&self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let plain: Vec<ResourceDesc> = descs.iter().map(ResourceDesc1::plain).collect();
    let total = place(plain.iter(), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: 1,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
struct ResourceAllocator {
    alloc: AllocRoutine,
    free: FreeRoutine,
    title_observes: fn() -> bool,
}

static ALLOCATOR: std::sync::OnceLock<ResourceAllocator> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine, title_observes: fn() -> bool) {
    let _ = ALLOCATOR.set(ResourceAllocator { alloc, free, title_observes });
}

/// The physical mapping selected by a guest GPU page-copy range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSource {
    Consecutive(u64),
    Repeated(u64),
    Unmap,
}

/// One validated, page-aligned operation in a guest GPU page-copy batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageMapping {
    pub to: u64,
    pub len: u64,
    pub source: PageSource,
}

/// Runtime page mapping backend. It resolves, applies and, on recoverable
/// failure, restores the whole ordered batch.
pub type PageMapper = fn(&[PageMapping]) -> bool;

static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(allocator) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new((allocator.alloc)(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(allocator)) => (allocator.free)(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    /// An implicit DEFAULT heap with no title-visible allocation. The host
    /// DSV owns its own metadata and only logical depth/stencil can escape.
    PrivateDepth,
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    #[cfg(windows)]
    GpuVa(std::sync::Arc<crate::gpu_va::Region>),
    #[cfg(windows)]
    MappedTexture {
        planes: std::sync::Arc<[MappedTexturePlane]>,
        /// Whole-resource X1 address. X2 places each component separately.
        address: Option<u64>,
        physical_htile: bool,
    },
}

#[cfg(windows)]
pub(crate) struct MappedTexturePlane {
    pub(crate) source: crate::gpu_va::GpuRead,
    pub(crate) layout: std::sync::Arc<texture::Layout>,
    pub(crate) sample_stores: std::sync::OnceLock<std::sync::Arc<[std::ops::Range<u64>]>>,
}

#[cfg(windows)]
impl MappedTexturePlane {
    fn new(mut layout: texture::Layout, target: std::sync::Arc<crate::gpu_va::Region>, offset: u64) -> Self {
        layout.configure_xor(crate::console::current().pipes());
        Self {
            source: crate::gpu_va::GpuRead { target, offset, bytes: layout.size },
            layout: std::sync::Arc::new(layout),
            sample_stores: std::sync::OnceLock::new(),
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) alias_layout: Option<ResourceDesc>,
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// Full precision shader view of a mapped Gen9 D16S8 depth plane.
    d16_depth_srv: std::sync::Mutex<Option<std::sync::Arc<HostTexture>>>,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// State of a GPU VA representation returns to COMMON at the end of
    /// each recording, so either native queue can consume it.
    pub(crate) mapped: bool,
    pub(crate) queue_order: std::sync::Mutex<crate::gpu_va::BindingOrder>,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Backed by physical-page aliased Tier-2 heap tiles (`crate::alias_rt`):
    /// physical page footprint used to emit D3D12 aliasing barriers only on
    /// cross-resource write handoffs.
    pub(crate) aliased_rt: Option<crate::alias_rt::AliasFootprint>,
    /// Overflow tiles leased from `alias_rt`'s pool; dropped after `texture` so
    /// the tiles are returned only once the reserved resource is released.
    _overflow_tiles: Option<crate::alias_rt::OverflowLease>,
    /// Made without its top level(s) for `XORCIST_TEXTURE_QUALITY`: the
    /// console-layout bytes that saves (0: not cut), counted alive in
    /// [`quality::COUNTS`] while it lives.
    pub(crate) cut_saved: u64,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// Zero normally, or the reason the last host creation could not finish.
    creation: std::sync::atomic::AtomicU8,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// When [`slot_evict`] last let its host copy go with its slots
    /// (`crate::host::moment`; 0: not since it came back), and when a copy
    /// made after that came back: not taken so again for [`PROTECT_MS`].
    slot_evicted: std::sync::atomic::AtomicU64,
    slot_returned: std::sync::atomic::AtomicU64,
    /// Whether lazy depth-UAV twin creation was already attempted.
    twin_tried: std::sync::atomic::AtomicBool,
    /// For want of the card's room its host copy is made from this level on
    /// ([`make_small`]; 0: none): the texture shows its small levels, not a
    /// stand-in or another texture, until [`grow_small`] lets it have the
    /// levels its views ask for.
    small: std::sync::atomic::AtomicU32,
    /// With texture residency mode 2 (`XORCIST_TEX_RESIDENCY=2`): the frame
    /// in which something other than the making of a slot last asked for the
    /// host copy (a draw, a copy, a list; `crate::descriptor::describing`
    /// says which is which); 0 never.
    asked: std::sync::atomic::AtomicU64,
    /// Its next host copy is made in the PC's memory (`XORCIST_TEX_PARK=2`,
    /// [`park`]): set when the copy is parked, cleared when it is promoted.
    park: std::sync::atomic::AtomicBool,
    /// `XORCIST_TEXTURE_QUALITY`: the level its host copies begin at at
    /// least for the run (0: whole), decided at its first copy
    /// ([`quality::cut`]). Not small: such a copy never waits to grow.
    cut: std::sync::atomic::AtomicU32,
    /// Its host copy was moved whole ([`park`]) and the new one's upload has
    /// not been seen run by a slot yet: its slots show the old copy until
    /// then (`descriptor::host`'s `texture_slot_flip_moved`), never the new
    /// one before its bytes are in.
    moved: std::sync::atomic::AtomicBool,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`XORCIST_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("XORCIST_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After xorcist-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &xorcist_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    // A copy made small (for want of room, or shrunk) keeps its small levels
    // until `grow_small` lets it have more: replaced here, it was made small
    // again at once, and again at the next view of it, each old copy held for
    // a second before it went (runs lt1 and lt2: 18 GB of the card's 11 in
    // use within a minute, then a list that would not close).
    if r.host.small.load(Relaxed) != 0 {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    }
    // (A copy cut for `XORCIST_TEXTURE_QUALITY` begins a level or two after
    // the one its views ask for: [`quality::target`].)
    if host.base == 0 || host.base <= quality::target(r, base_level(&r.desc, first)) {
        return;
    }
    // One the host GPU wrote holds what title memory does not: made again
    // from title memory it lost it (a baked make-up copied into such a
    // view's resource went black when the face came closer; ScarlettPort,
    // 2026-11-27). Kept; the copies into it make it whole first
    // (`crate::list`, [`placed_twins`]).
    if placed_copied() && crate::texture::host_wrote(this as usize) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        if crate::pagemap::on() {
            pagemap_host(r, false);
        }
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Whether a new texture the title fills is made from its small levels when
/// the card has no room ([`make_small`]) instead of waiting for room
/// (`XORCIST_SMALL_WHEN_FULL=0`: it waits, as before). Waiting, a slot of it
/// showed the neutral texture (black surfaces, indoors above all) or went on
/// showing the texture it showed before (`XORCIST_KEEP_SHOWN`: wrong
/// textures, the whole world in long sessions): the card stays full in play
/// (run lc1: over the line from the second minute on, 109,242 slots shown
/// neutral and 167,450 kept on another texture by then). A texture streamer
/// shows a texture from its small levels until the large ones are in; so
/// does this.
#[cfg(windows)]
pub(crate) fn small_when_full() -> bool {
    crate::toggled!("XORCIST_SMALL_WHEN_FULL") && held_only()
}

/// The most bytes of the console layout a host copy made for want of room
/// may take (`XORCIST_SMALL_COPY_KB`, 256 KiB by default: a 256x256 texture
/// of a byte a texel and its smaller levels).
#[cfg(windows)]
fn small_copy_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("XORCIST_SMALL_COPY_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256).max(16) << 10
    })
}

/// The level a small host copy of a texture described by `desc` begins at:
/// the first level whose levels from it on take at most `most` bytes of the
/// console layout, as the host can have it as level 0 ([`base_level`]); 0:
/// the texture cannot be cut so (one level, not 2D, an XOR layout ...).
#[cfg(windows)]
fn small_base(desc: &ResourceDesc, most: u64) -> u32 {
    let levels = u32::from(desc.mip_levels);
    if levels <= 1 {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    let first = (1..levels).find(|&level| layout.bytes_from(read_from(layout, level)) <= most).unwrap_or(levels - 1);
    base_level(desc, first)
}

/// Textures made small for want of room ([`make_small`]), oldest first, for
/// [`grow_small`].
#[cfg(windows)]
static SMALL: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// The level a host copy of `r` begins at for its views (`hosted_with`):
/// the first level a view or [`want_level`] asked for, as a level the host
/// can have as level 0; 0 if none said.
#[cfg(windows)]
fn views_base(r: &Resource) -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    let wanted = r.host.wanted.load(Relaxed);
    let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
    match wanted.min(viewed) {
        u32::MAX => 0,
        first => base_level(&r.desc, first),
    }
}

/// Since the start: textures made small for want of room; those grown to
/// their levels again; those gone before they grew.
#[cfg(windows)]
pub(crate) static SMALL_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start: textures without a smaller level, small whole, made whole
/// for want of room ([`make_small`]).
#[cfg(windows)]
pub(crate) static SMALL_COUNTS_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start, why a texture waiting for room was not made small: the
/// switch off; not a texture the title fills; not placed; an alias; it has a
/// host copy; refused; no smaller level the host can begin at; then, counted
/// by the pass (`draw.rs`): the pass's count reached, the card past 97 % with
/// the blocks' free part, the slot's view neither a shader view of a texture
/// nor a view of a texture placed in the title's heap.
#[cfg(windows)]
pub(crate) static SMALL_WHY: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Of the slots counted as with no texture view in [`SMALL_WHY`]: no view
/// read; a view of a buffer; an unordered access view; another view.
#[cfg(windows)]
pub(crate) static SMALL_NO_VIEW: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Textures made small for want of room and not grown yet.
#[cfg(windows)]
pub(crate) fn small_waiting() -> usize {
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Since the start, with `XORCIST_TEX_PARK=1` (`crate::pool::park_on`):
/// textures the card had no room for whose whole copy was let be made (in a
/// card hole, else parked); those that could not be ([`park_admit`]), which
/// went the old way.
#[cfg(windows)]
pub(crate) static PARK_ADMITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether title texture `this`, which the card has no room for, may have its
/// whole host copy (the levels its views show) made now with
/// `XORCIST_TEX_PARK=1`: one the texture pool places (`crate::pool::texture`),
/// so that what fits no card hole is parked and nothing is made as a
/// committed texture on the card. Never from its small levels: whole from
/// the first frame it is shown.
#[cfg(windows)]
pub(crate) fn park_admit(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let ok = !this.is_null() && {
        let r = resource(this);
        r.host.small.load(Relaxed) == 0 && parkable(&r.desc, r.host.clear.is_some(), crate::tiles::wanted())
    };
    PARK_ADMITS[usize::from(!ok)].fetch_add(1, Relaxed);
    ok
}

/// [`park_admit`]'s test of a texture by its description: one the title
/// fills, of one sample, with no clear value, of a layout the upload reads
/// (no XOR mode), and no levels on demand (`tiles`: reserved textures on the
/// card). The texture pool takes such a one (`host_texture_as`).
#[cfg(windows)]
fn parkable(desc: &ResourceDesc, clear: bool, tiles: bool) -> bool {
    fills(desc)
        && desc.sample_count <= 1
        && !clear
        && !tiles
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
}

/// The card has no room for new textures (`room`): title texture `this`,
/// which has no host copy yet, gets one of its small levels only
/// ([`small_base`]), and is grown when there is room ([`grow_small`]).
/// False if it cannot be (not a placed 2D texture the title fills with
/// several levels, it has a host copy, the switch is off): it waits for room
/// as before.
#[cfg(windows)]
pub(crate) fn make_small(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let why = |reason: usize| {
        SMALL_WHY[reason].fetch_add(1, Relaxed);
        false
    };
    if this.is_null() || !small_when_full() {
        return why(0);
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !fills(&r.desc) {
        return why(1);
    }
    if !r.host.placed.load(Relaxed) {
        return why(2);
    }
    if alias_of(this).is_some() {
        return why(3);
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    // It has a host copy already (a slot written with another view of it, or
    // a new record of the same view): shown from that copy, which takes no
    // more of the card. Held instead, the slot showed the neutral texture
    // while the card was full (run lt6: 31,402 such refusals, black models
    // indoors). A copy without all its levels is marked small, so that its
    // views do not replace it (`want_level`) before there is room.
    if let Some((host, _)) = made.as_ref() {
        SMALL_WHY[4].fetch_add(1, Relaxed);
        // (One cut for `XORCIST_TEXTURE_QUALITY` alone is whole for the
        // setting: not small, it waits for nothing.)
        if host.base > quality::target(r, views_base(r)) && r.host.small.load(Relaxed) == 0 {
            r.host.small.store(host.base, Relaxed);
            drop(made);
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
            SMALL_COUNTS[0].fetch_add(1, Relaxed);
        }
        return true;
    }
    if r.host.creation.load(Relaxed) == CREATION_REFUSED {
        return why(5);
    }
    if r.host.small.load(Relaxed) != 0 {
        return true;
    }
    let base = small_base(&r.desc, small_copy_most());
    // `XORCIST_TEXTURE_QUALITY`: a copy cut at that level or later is as
    // small as a small copy already and needs no growing: made as it is.
    if base != 0 && quality::mode() != quality::Quality::Full && {
        let views = views_base(r);
        let cut = quality::target(r, views);
        cut > views && base <= cut
    } {
        SMALL_COUNTS_WHOLE.fetch_add(1, Relaxed);
        return true;
    }
    if base == 0 {
        // No smaller level to begin at (one level, a layout not cut so),
        // but small whole: all of it, as cheap as a small copy (run lt6:
        // 267,009 such refusals, each slot neutral while the card was full).
        if footprint(&r.desc).is_some_and(|f| f.size <= small_copy_most()) {
            SMALL_COUNTS_WHOLE.fetch_add(1, Relaxed);
            return true;
        }
        return why(6);
    }
    r.host.small.store(base, Relaxed);
    drop(made);
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
    SMALL_COUNTS[0].fetch_add(1, Relaxed);
    true
}

/// With room again: textures made small ([`make_small`]) get the levels
/// their views ask for, the oldest first, up to `most` bytes of their whole
/// console layouts this call. A host copy made small is replaced (as by
/// [`want_level`]: made and uploaded at the next texture pass, its slots
/// showing the small one until that upload has run); one not made yet just
/// loses the mark. Returns how many grew.
#[cfg(windows)]
pub(crate) fn grow_small(most: u64) -> usize {
    grow_small_ranked(None, most).0
}

/// Texture residency mode 3: whether title texture `at` was made small for
/// want of room and waits to grow; if so it is taken off that list (texture
/// residency keeps it as evicted to its small copy instead).
#[cfg(windows)]
fn small_adopt(at: usize) -> bool {
    let mut list = SMALL.lock().unwrap_or_else(|e| e.into_inner());
    match list.iter().position(|&a| a == at) {
        Some(pos) => {
            list.remove(pos);
            true
        }
        None => false,
    }
}

/// The textures made small for want of room and waiting to grow, as a set.
#[cfg(windows)]
fn small_set() -> std::collections::HashSet<usize> {
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
}

/// [`grow_small`], those of `rank` first, the highest rank first (texture
/// residency mode 3: the frame a shader last sampled them), then the rest
/// oldest first. How many grew, and their whole console layouts' bytes.
#[cfg(windows)]
fn grow_small_ranked(rank: Option<&std::collections::HashMap<usize, u64>>, most: u64) -> (usize, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut list = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    if list.is_empty() {
        return (0, 0);
    }
    let mut keep = Vec::new();
    let mut grew = 0;
    let mut bytes = 0u64;
    {
        // (Not waited for: the sweep holds the table a while; see
        // `copy_state_now`.)
        let Some(all) = textures_now() else {
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(list);
            return (0, 0);
        };
        if let Some(rank) = rank.filter(|r| !r.is_empty()) {
            // (Stable: among the unranked, the oldest first as before.)
            list.sort_by_key(|at| std::cmp::Reverse(rank.get(at).copied().unwrap_or(0)));
        }
        for at in list {
            if !all.contains(&at) {
                SMALL_COUNTS[2].fetch_add(1, Relaxed);
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if r.host.small.load(Relaxed) == 0 {
                continue;
            }
            if bytes >= most {
                keep.push(at);
                continue;
            }
            let mut made = match r.host.made.try_lock() {
                Ok(made) => made,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    keep.push(at);
                    continue;
                }
            };
            r.host.small.store(0, Relaxed);
            SMALL_COUNTS[1].fetch_add(1, Relaxed);
            // (A copy that holds the levels its views asked for, as one made
            // small for having a copy already may: kept, not made again.)
            let asked = r.host.wanted.load(Relaxed);
            if made
                .as_ref()
                .is_some_and(|(host, _)| {
                    host.base > quality::target(r, if asked == u32::MAX { 0 } else { base_level(&r.desc, asked) })
                })
            {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    if crate::pagemap::on() {
                        pagemap_host(r, false);
                    }
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                // Its slots are due at the next pass, which makes the copy
                // with the levels their views show and shows it once its
                // upload has run (`HostHeap::texture_slot_flip`): until then
                // they show the small one.
                remade_due(r);
            }
            bytes += quality::whole_bytes(r).unwrap_or(0);
            grew += 1;
        }
    }
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(keep);
    (grew, bytes)
}

/// The slots of title texture `r`, whose host copy was taken out to be made
/// again with other levels, are due at the next texture pass (as if its
/// memory had been mapped again: `descriptor::host::remapped`).
#[cfg(windows)]
fn remade_due(r: &Resource) {
    // Its first byte alone: the slots of views that begin there. The title
    // packs other textures where its larger levels would be, and a range of
    // its whole size made theirs due as well.
    crate::descriptor::host::remapped(r.data() as usize, 1);
}


/// Whether the card may still take small copies ([`make_small`]) while it has
/// no room for whole ones: what is in use, less the free part of the texture
/// blocks (a small copy is cut from those first: `crate::pool`), under 97
/// hundredths of its budget (past the budget the system moves the card's
/// memory into the PC's). Counted without the blocks' free part, the card
/// in play stood at 99 % of its budget with 1.7 GB free in them, and not one
/// small copy was made (run lt3).
#[cfg(windows)]
pub(crate) fn small_room(memory: Option<[u64; 4]>) -> bool {
    match memory {
        Some([budget, used, ..]) => used.saturating_sub(crate::pool::texture_room()) < budget / 100 * 97,
        None => true,
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Title textures the host renders to or writes ([`fills`] false), since the
/// start: made, and released by the title. For the memory line: if the title
/// goes on making them and releases few, the host copies the sweep never lets
/// go are ones the title still holds (#791).
#[cfg(windows)]
pub(crate) static TARGET_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`textures`], or None while another thread holds the table.
#[cfg(windows)]
fn textures_now() -> Option<std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>>> {
    match TEXTURES.try_lock() {
        Ok(all) => Some(all),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// A title texture held alive by an owned reference ([`alias_of`]); the
/// reference is let go when this is dropped. Fork PR #1336 (CwWwWwW,
/// f8fab6fb), as carried in CuteBooty's 8 GB fork.
#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Held {
    /// The caller holds a lock that prevents freeing the object, such as
    /// the descriptor generation's read guard.
    pub(crate) unsafe fn retain_alive(this: This) -> Option<Self> {
        object::add_ref_alive(this).then_some(Self(this))
    }

    /// The texture the handle keeps alive.
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        crate::object::release_boxed::<Resource>(self.0);
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `XORCIST_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture is pinned under the table's lock and handed back held: once
/// the lock is let go the title can drop its last reference, and the
/// caller's alias copy still needs it (use-after-free, or a copy from the
/// next texture at the same address). One already being released is not
/// returned. Fork PR #1336 (CwWwWwW, f8fab6fb).
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_with(this, |other| crate::object::add_ref_alive(other).then(|| Held(other))).flatten()
}

/// Whether [`alias_of`] would find a live texture for `this`, for callers
/// that only ask: checks liveness under the table lock without bumping or
/// dropping the texture's reference count.
#[cfg(windows)]
pub(crate) fn is_aliased(this: This) -> bool {
    alias_with(this, crate::object::is_alive).unwrap_or(false)
}

/// The lookup behind [`alias_of`]: `found` runs on the texture while the
/// table's lock is still held.
#[cfg(windows)]
fn alias_with<R>(this: This, found: impl FnOnce(This) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("XORCIST_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("XORCIST_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    // (Still under `targets`: a texture leaves the table before it is freed.)
    same.then(|| found(other))
}

/// Says (once per kind of pair, at most 64 lines) that the texture the
/// title placed at `address` ([`texture_at`]), `this`, lies inside the
/// memory of a texture the host renders to or writes without starting
/// where that texture starts. [`alias_of`] finds only a view at the very
/// start; one placed further in (a level, a layer, a corner of an atlas) is
/// filled from title memory, which the host's writes never reach: what
/// lay there before (another texture's bytes) or zeros. Diagnostics for
/// textures that read as noise or black where the title rendered them.
#[cfg(windows)]
fn placed_inside_target(address: u64, this: This) {
    let hit = {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        // Release removes the entry under the same lock before freeing it.
        targets.range(..address).next_back().map(|(&start, &other)| {
            (start, other, resource(other as This).desc)
        })
    };
    let Some((start, other, target)) = hit else {
        return;
    };
    let r = resource(this);
    let Some(size) = footprint(&target).map(|f| f.size) else {
        return;
    };
    if address >= start.saturating_add(size) {
        return;
    }
    static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 8]>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let pair = [
        r.desc.width as u32,
        r.desc.height,
        r.desc.format,
        u32::from(r.desc.mip_levels),
        target.width as u32,
        target.height,
        target.format,
        u32::from(target.mip_levels),
    ];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 64 && said.insert(pair) {
        tracing::warn!(
            view = ?this,
            texture = ?other,
            offset = format_args!("{:#x}", address - start),
            target_bytes = size,
            target_flags = format_args!("{:#x}", target.flags),
            "a placed texture lies inside the memory of a texture the host writes, not at its start: it is filled from title memory, which the host's writes never reach (width, height, format, levels of each): {pair:?}"
        );
    }
}

/// Whether host copies are made on first use. On by default;
/// `XORCIST_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether the title fills a texture it placed in memory with the resource
/// description `desc` (as words) itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn placed_fills(desc: &[u32; 14]) -> bool {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    fills(&d)
}

/// The words of the shader view a texture's own view is (a view written
/// without a description: format, dimension, mapping, a pad, then the
/// first level, levels, first slice and slices), as the title's views are
/// kept (`crate::descriptor::View`); `None` for a buffer.
#[cfg(windows)]
pub(crate) fn own_view_words(this: This) -> Option<[u32; 10]> {
    if this.is_null() {
        return None;
    }
    let d = &resource(this).desc;
    let slices = u32::from(d.depth_or_array_size.max(1));
    let samples = d.sample_count > 1;
    // SRV dimensions: 1D 2, 1D array 3, 2D 4, 2D array 5, 2D multisampled
    // 6 and its array 7, 3D 8.
    let dimension = match d.dimension {
        2 if slices > 1 => 3,
        2 => 2,
        3 if samples && slices > 1 => 7,
        3 if samples => 6,
        3 if slices > 1 => 5,
        3 => 4,
        TEXTURE_3D => 8,
        _ => return None,
    };
    // (Only arrays have slices there: other dimensions keep a plane or a
    // clamp in those words.)
    let array = if matches!(dimension, 3 | 5 | 7) { slices } else { 0 };
    Some([d.format, dimension, 0, 0, 0, u32::MAX, 0, array, 0, 0])
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block_width, block_height)) = texel_block(desc.format) else {
        return false;
    };
    let mips = mip_count(desc);
    if mips > u64::BITS {
        return false;
    }
    let (width, height) = (desc.width, u64::from(desc.height));
    let layers = u64::from(desc.depth_or_array_size.max(1));
    let samples = u64::from(desc.sample_count.max(1));
    let mut remaining = most;
    for mip in 0..mips {
        let depth = if desc.dimension == TEXTURE_3D { (layers >> mip).max(1) } else { layers };
        let size = (width >> mip).max(1).div_ceil(block_width)
            .saturating_mul((height >> mip).max(1).div_ceil(block_height))
            .saturating_mul(bytes)
            .saturating_mul(depth)
            .saturating_mul(samples);
        let Some(after) = remaining.checked_sub(size) else { return false };
        remaining = after;
    }
    true
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `XORCIST_UNORDERED_NOW_KB` is the
/// most its texels take, 1024 by default; 0: none does, as before.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("XORCIST_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .and_then(|kb| kb.checked_mul(1024))
            .unwrap_or(1 << 20)
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

#[cfg(windows)]
const CREATION_PRESSURED: u8 = 1;
#[cfg(windows)]
const CREATION_REFUSED: u8 = 2;

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let state = r.host.creation.load(std::sync::atomic::Ordering::Relaxed);
    r.desc.dimension != BUFFER
        && state != CREATION_REFUSED
        && (lazy() || state == CREATION_PRESSURED)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_guest(this, make).ok().flatten()
}

#[cfg(windows)]
fn hosted_guest(this: This, make: bool) -> Result<Option<Made>, TextureDeferred> {
    hosted_guest_with_cooldown(this, make, true)
}

#[cfg(windows)]
fn hosted_guest_with_cooldown(this: This, make: bool, respect_cooldown: bool) -> Result<Option<Made>, TextureDeferred> {
    let swap = resource(this).committed_swap_resource();
    hosted_with(this, make, respect_cooldown, |desc, state, clear, reserved, alias| {
        try_host_texture(desc, state, clear, reserved, alias, swap)
    })
}

/// The allocation is still eligible after the renderer's memory cooldown.
#[cfg(windows)]
#[derive(Debug)]
pub(crate) struct TextureDeferred;

#[cfg(windows)]
fn hosted_with(
    this: This,
    make: bool,
    respect_cooldown: bool,
    create: impl FnOnce(&ResourceDesc, u32, *const c_void, bool, Option<(usize, u64)>) -> TextureAllocation,
) -> Result<Option<Made>, TextureDeferred> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return Ok(None);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        let state = r.host.creation.load(Relaxed);
        if !make || state == CREATION_REFUSED {
            return Ok(None);
        }
        if state == CREATION_PRESSURED && respect_cooldown && crate::residency::upload_refused() {
            return Err(TextureDeferred);
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true, None).map(|(t, _)| t) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        // The level it would begin at without `XORCIST_TEXTURE_QUALITY`, and
        // what the setting saves on it.
        let mut held_base = u32::MAX;
        let mut cut_saved = 0;
        // Why not cut, for the setting's census (`None`: not counted).
        let quality_on = quality::mode() != quality::Quality::Full && fills(&r.desc);
        let mut why = None;
        let aliased = shape_fits && r.host.placed.load(Relaxed) && held_only() && is_aliased(this);
        if shape_fits && r.host.placed.load(Relaxed) && held_only() && !aliased {
            base = views_base(r);
            // Made small for want of room ([`make_small`]): from that level
            // on (a level the host can have as level 0, as `base` is).
            base = base.max(r.host.small.load(Relaxed));
            // `XORCIST_TEXTURE_QUALITY`: a level or two after the one its
            // views show (a level the host can have as level 0 too).
            if quality_on {
                match quality::cut(this, r, base, false) {
                    Ok(cut) => {
                        cut_saved = quality::saved(&r.desc, base, cut);
                        held_base = base;
                        base = cut;
                        why = Some(quality::Why::Reduced);
                    }
                    Err(w) => why = Some(w),
                }
            }
        } else if quality_on {
            why = Some(if tiled.is_some() || crate::tiles::wanted() {
                quality::Why::LevelsOnDemand
            } else if !shape_fits {
                quality::why_not_desc(&r.desc, quality::mode(), 0).err().unwrap_or(quality::Why::Other)
            } else if !r.host.placed.load(Relaxed) {
                quality::Why::NotPoolPlaceable
            } else if aliased {
                quality::Why::AliasOrWritten
            } else {
                quality::Why::Other
            });
        }
        let alias = (!fills(&r.desc) && !r.data().is_null())
            .then(|| (r.data() as usize, footprint(&r.desc).map_or(0, |f| f.size)));
        let created = match texture {
            Some(texture) => Ok(Some((texture, None))),
            // Parked by the moves ([`park`]): made in the PC's memory.
            None if r.host.park.load(Relaxed) && crate::pool::park_on() => {
                crate::pool::parked_next(|| create(&r.desc.levels_from(base), r.host.state, clear, false, alias))
            }
            None => create(&r.desc.levels_from(base), r.host.state, clear, false, alias),
        };
        let (texture, aliased_rt) = match created {
            Ok(Some(texture)) => texture,
            Err(error) if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY => {
                crate::residency::allocation_error(&error);
                r.host.creation.store(CREATION_PRESSURED, Relaxed);
                return Err(TextureDeferred);
            }
            _ => {
                r.host.creation.store(CREATION_REFUSED, Relaxed);
                return Ok(None);
            }
        };
        if state == CREATION_PRESSURED {
            r.host.creation.store(0, Relaxed);
        }
        r.host.twin_tried.store(false, Relaxed);
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match (tiled, aliased_rt) {
            (Some(tiled), _) => HostTexture::new_tiled(texture, state, tiled),
            (None, Some((fp, overflow))) => HostTexture::new_aliased_rt(texture, state, fp, overflow),
            (None, None) => HostTexture::new(texture, state),
        };
        host.base = base;
        if host.aliased_rt.is_some() && base == 0 {
            host.alias_layout = Some(r.desc);
        }
        host.mapped = matches!(r.backing, Backing::MappedTexture { .. });
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if cut_saved > 0 {
            host.cut_saved = cut_saved;
            quality::made(cut_saved, held_base > 0);
        }
        if let Some(why) = why {
            quality::census(why, host.bytes);
        }
        // (Counted as a copy of the levels its views show, not as low
        // detail, when the setting alone cut it.)
        if held_base.min(base) > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), None));
        if crate::pagemap::on() {
            pagemap_host(r, true);
        }
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
        // Let go by `slot_evict` (`XORCIST_SLOT_EVICT=1`) and back: counted,
        // and not taken so again for a while (memory stack by skornuta,
        // skornuta/xorcist-memory-stack 57fb136, GPL-3.0).
        let evicted = r.host.slot_evicted.swap(0, Relaxed);
        if evicted != 0 {
            let now = crate::host::moment();
            SLOT_EVICT[3].fetch_add(1, Relaxed);
            SLOT_EVICT[4].fetch_add(u64::from(!crate::host::long_ago(evicted, FAST_BACK_MS, 0)), Relaxed);
            SLOT_EVICT[5].fetch_add(now.wrapping_sub(evicted) & 0xffff_ffff, Relaxed);
            r.host.slot_returned.store(now.max(1), Relaxed);
        }
    }
    // Texture residency mode 2: asked for by a list, not by a slot's making.
    if texres::two() && !crate::descriptor::describing() {
        let frame = crate::frame::current();
        if r.host.asked.load(Relaxed) != frame {
            r.host.asked.store(frame, Relaxed);
        }
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
        // The card ledger's list of the largest objects: used now.
        if crate::cardledger::on()
            && let Some((host, twin)) = made.as_ref()
        {
            crate::cardledger::touch(&host.texture);
            if let Some(twin) = twin {
                crate::cardledger::touch(&twin.colour.texture);
                if let Some(plane) = &twin.plane {
                    crate::cardledger::touch(&plane.texture);
                }
            }
        }
    }
    Ok(made.clone())
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// The byte limit on host copies of title textures, if
/// `XORCIST_TEXTURE_BUDGET_MB` is set.
#[cfg(windows)]
fn texture_budget_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("XORCIST_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    })
}

/// Byte size of title texture object `this`'s console layout, for upload
/// headroom accounting when a `View::Shader` has no host copy yet.
#[cfg(windows)]
pub(crate) fn object_texture_bytes(this: This) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    quality::whole_bytes(resource(this))
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `XORCIST_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). The default reserve is 3 GiB,
/// or 2.5 GiB when the DXGI budget is at most 8 GiB. Past the budget the system
/// moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let mut weighed = None;
    let answer = room_weighing(memory, &mut weighed);
    if crate::bench::on() {
        ROOM_WEIGHED.store(weighed.map_or(0, |w: u64| w.saturating_add(1)), Relaxed);
        ROOM_ASKED.store(((crate::host::now_ms() + 1) << 1) | u64::from(answer), Relaxed);
    }
    answer
}

/// [`room`]'s answer; `weighed_out` is what it weighed against its line,
/// when it weighed.
#[cfg(windows)]
fn room_weighing(memory: Option<[u64; 4]>, weighed_out: &mut Option<u64>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    let limit = texture_budget_limit();
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            // Keep a bounded part of the line for slots that have never had a
            // host texture: those draw black while the normal queue fills the
            // line. The 72% setting is unchanged; this only reserves headroom
            // inside it.
            let line = line_less_headroom(budget);
            let weighed = queue_use(memory, used);
            *weighed_out = Some(weighed);
            let credited = weighed < line;
            // The card's memory in use as the system counts it, with what
            // lies free in texture blocks (`XORCIST_ROOM_REAL`, on by default;
            // `=0` as before). Ported from readmet3xt-lab/foxhound commit
            // 4349ab56 (GPL-3.0-or-later). The room above takes that free space
            // for room, which it is only for a texture that fits a hole: when
            // fragmented holes let `used - free_in_blocks` stay below `line`
            // even though process usage is within 256 MiB of `budget` (or over
            // it), new heap allocations push card memory into system RAM and
            // risk TDRs.
            if real_budget_blocks(credited, budget, used) {
                let n = ROOM_REAL[0].fetch_add(1, Relaxed) + 1;
                let on = crate::toggled!("XORCIST_ROOM_REAL");
                if n == 1 || n.is_multiple_of(20_000) {
                    tracing::info!(
                        times = n,
                        in_use_mb = used >> 20,
                        budget_mb = budget >> 20,
                        free_in_blocks_mb = crate::pool::texture_room() >> 20,
                        refused = on,
                        "room for textures by what lies free in texture blocks alone: the card's memory in use is at its budget (XORCIST_ROOM_REAL, on unless =0, says no room then)"
                    );
                }
                return room_allowed(credited, budget, used, on);
            }
            credited
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The card's memory in use as the texture queue counts it ([`room`]) and
/// slot eviction with it ([`slot_evict`]): `used` as the system says, less
/// what lies free in texture blocks, plus what is kept for card copies of
/// title buffers not made yet and for render targets.
#[cfg(windows)]
fn queue_use(memory: Option<[u64; 4]>, used: u64) -> u64 {
    counted_use(used, crate::pool::texture_room(), crate::shadow::card_room_kept() + targets_room_kept(memory))
}

/// [`queue_use`] from its parts.
#[cfg_attr(not(windows), allow(dead_code))]
fn counted_use(used: u64, free_in_blocks: u64, kept: u64) -> u64 {
    used.saturating_sub(free_in_blocks) + kept
}

/// How near its budget the card's memory in use may come before
/// `XORCIST_ROOM_REAL` says there is no room ([`room`]).
#[cfg(any(windows, test))]
const REAL_MARGIN: u64 = 256 << 20;

/// Since the start: askings of [`room`] that found room by the free space in
/// texture blocks alone, with the card's memory in use at its budget.
#[cfg(windows)]
static ROOM_REAL: [std::sync::atomic::AtomicU64; 1] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 1];

/// Whether `credited` found room only by subtracting fragmented free space in
/// texture blocks while process VRAM usage is within [`REAL_MARGIN`] of
/// `budget` (inclusive) or over it.
///
/// Ported from `readmet3xt-lab/foxhound` commit `4349ab56` (GPL-3.0-or-later).
#[cfg(any(windows, test))]
fn real_budget_blocks(credited: bool, budget: u64, used: u64) -> bool {
    credited && used >= budget.saturating_sub(REAL_MARGIN)
}

/// Applies the `XORCIST_ROOM_REAL` guard decision when `guard_on` is enabled.
#[cfg(any(windows, test))]
fn room_allowed(credited: bool, budget: u64, used: u64, guard_on: bool) -> bool {
    credited && !(guard_on && real_budget_blocks(credited, budget, used))
}

/// `XORCIST_TEXTURE_FIRST_UPLOAD_MB` (default 128, 0..=512), the bounded
/// allowance over the normal 72% line for slots that draw black until they
/// have a host texture. 0 keeps the old strict line.
#[cfg(windows)]
/// The bytes of the card's budget first uploads leave free
/// (`XORCIST_TEXTURE_KEEP_FREE_MB`, default 512; 0: no such reserve, as
/// before). A run that ran to its budget had the driver refuse a command
/// list and end the run (2026-11-30, 8 GiB card); 512 MB was the free space
/// a run that did not end there had. More free space makes the idle sweep
/// take copies the scene is using.
#[cfg(windows)]
fn keep_free_bytes() -> u64 {
    static KEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_KEEP_FREE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(512 << 20, |mb| mb.min(8192) << 20)
    })
}

/// The bytes of host texture copies the dynamic reserve leaves room for:
/// the card's budget less \`XORCIST_TEXTURE_KEEP_FREE_MB\` and the bytes the
/// title holds on the card that are not host copies (render targets,
/// buffers, scratch). \`None\` with the reserve off or no card query.
#[cfg(windows)]
fn dynamic_texture_cap(memory: Option<[u64; 4]>) -> Option<u64> {
    let keep = keep_free_bytes();
    if keep == 0 {
        return None;
    }
    let [budget, used, ..] = memory?;
    let total = HOST_TEXTURES[1].load(std::sync::atomic::Ordering::Relaxed);
    let others = used.saturating_sub(total);
    Some(budget.saturating_sub(keep).saturating_sub(others))
}

fn first_upload_allowance_mb() -> u64 {
    static ALLOWANCE_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ALLOWANCE_MB.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_FIRST_UPLOAD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .clamp(0, 512)
    })
}

/// A small, hard-capped allowance over the normal texture room line, spent
/// only on a slot that has never had a host texture: that slot draws black
/// while it waits ([`draw.rs`](crate::draw)'s face-texture note). It never
/// crosses 80% of the card's budget. Render-target and buffer-copy reserves
/// still have to fit in the remaining budget, so a burst that would exhaust
/// the card as a whole shuts it off.
/// `XORCIST_TEXTURE_FIRST_UPLOAD_MB` (default 128, 0..=512) sets it; 0 keeps
/// the old strict line.
#[cfg(windows)]
pub(crate) fn room_for_first_upload(memory: Option<[u64; 4]>, reserve: u64) -> bool {
    let mb = first_upload_allowance_mb();
    let filled = KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total();
    // `XORCIST_TEXTURE_BUDGET_MB` was checked only once the normal room line
    // had refused, so a card with room took textures past it. An explicit
    // budget is a hard limit: no first upload may take the host copies past
    // it, whatever the card still has free.
    if let Some(limit) = texture_budget_limit() {
        // Every host texture, not only the copies the title fills: the memory
        // line's `host textures` bytes are what the card and the PC pay for.
        let total = HOST_TEXTURES[1].load(std::sync::atomic::Ordering::Relaxed);
        if total.saturating_add(reserve) > limit {
            FIRST_UPLOAD_REASONS[FirstUpload::ExplicitBudget as usize]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
    }
    // A card that runs out of its budget mid-frame has the driver refuse a
    // command list and the run ends there (2026-11-30: 8 GiB card, texture
    // copies 5.1 GiB of 7.4 GiB, "a host command list did not reset
    // (0x8007000E)"). Keep `XORCIST_TEXTURE_KEEP_FREE_MB` (1 GiB by
    // default, 0: off as before) of the card's budget free: the cap for the
    // host copies is what the budget leaves after the other card bytes
    // (render targets, buffers, scratch) and that reserve, so it moves with
    // the scene instead of a fixed byte count.
    if let Some(cap) = dynamic_texture_cap(memory) {
        let total = HOST_TEXTURES[1].load(std::sync::atomic::Ordering::Relaxed);
        if total.saturating_add(reserve) > cap {
            FIRST_UPLOAD_REASONS[FirstUpload::ExplicitBudget as usize]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
    }
    // One look at the free part of the texture heaps: the same bytes are
    // subtracted from `used` below, and are what a placed texture takes before
    // a new block is asked for (pool.rs `texture_room`).
    let free_blocks = crate::pool::texture_room();
    let counted = memory.map_or(0, |[_, used, ..]| {
        used.saturating_sub(free_blocks) + crate::shadow::card_room_kept() + targets_room_kept(memory)
    });
    let why = first_upload_decision(
        memory,
        reserve,
        room(memory),
        texture_budget_limit().is_some(),
        mb,
        filled,
        counted,
        free_blocks,
        // Only looked at over budget (issue #1496); a walk of every block's
        // ranges under the pool's lock otherwise.
        // ponytail: a scan per over-budget decision; keep a running widest in
        // pool.rs if it shows in a profile.
        if memory.is_some_and(|[budget, used, ..]| used >= budget) { crate::pool::texture_widest_free(reserve) } else { 0 },
    );
    FIRST_UPLOAD_REASONS[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    why == FirstUpload::Allow
}

/// Why a slot that has never had a host texture was refused or admitted just
/// over the room line. The order is the order of the checks in
/// [`room_for_first_upload`], so a log can say which bound held it back.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FirstUpload {
    Allow,
    ExplicitBudget,
    NoMemory,
    AllowanceOff,
    /// The bytes in host copies of title textures, plus this upload, reached
    /// the 72% line with the first-upload allowance (never past 80%).
    FilledCeiling,
    /// The title's whole card use, including render targets and buffer
    /// copies, plus this upload, reached the card's budget.
    WholeCard,
}

/// Counters for the first-upload decisions since the last frame-rate line.
#[cfg(windows)]
pub(crate) static FIRST_UPLOAD_REASONS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The decision [`room_for_first_upload`] makes, with every input passed in
/// so it can be replayed against a log line in a test.
#[cfg(any(windows, test))]
#[allow(clippy::too_many_arguments)]
fn first_upload_decision(
    memory: Option<[u64; 4]>,
    reserve: u64,
    room_ok: bool,
    explicit_limit: bool,
    allowance_mb: u64,
    filled: u64,
    _counted: u64,
    free_blocks: u64,
    widest_free: u64,
) -> FirstUpload {
    if room_ok {
        return FirstUpload::Allow;
    }
    // An explicit byte limit on texture copies stays absolute.
    if explicit_limit {
        return FirstUpload::ExplicitBudget;
    }
    let Some([budget, used, ..]) = memory else { return FirstUpload::NoMemory; };
    if allowance_mb == 0 {
        return FirstUpload::AllowanceOff;
    }
    let ceiling = room_line(budget).saturating_add(allowance_mb << 20).min(budget / 100 * 80);
    // The 80% ceiling is on bytes held by host copies of textures, not on
    // every byte the title has on the card. Using `used - free texture
    // blocks` here counted the title's render targets twice: at 22:41:23
    // they held 2,663 MB of the 6,016 MB weighed, and at 22:44:24 the target
    // reserve was gone but 6,156 MB was still weighed against a 5,204 MB
    // face ceiling. In both cases only 5,023 MB was in texture copies, so
    // no black slot could ever be admitted. Count the texture copies; keep
    // the whole-card guard below so a burst that would exhaust the budget
    // still shuts off.
    if filled.saturating_add(reserve) >= ceiling {
        return FirstUpload::FilledCeiling;
    }
    // A placed texture takes the free part of the texture heaps first (pool.rs
    // `texture`), so an upload that fits there commits no more card memory at
    // all. The fresh 2026-11-28 00:47:46 line had 893 MB free in those blocks
    // while `used - free + reserves` was 7,316 MB against a 7,070 MB budget:
    // charging the upload to that sum refused 60,000 faces in five seconds,
    // though nothing they needed would have grown the card's use. Only bytes
    // past the free blocks can ask for a new heap; those still have to fit
    // under the budget. `counted` is kept for diagnostics and the line, not
    // charged twice.
    //
    // `free_blocks` overstates that room, though: it counts pieces given back
    // that rest for 2.5 s (pool.rs `REST`) and free space split into ranges
    // too small for the texture. Issue #1496 had 17,043 MiB in use against a
    // 14,767 MiB budget with 16 MiB "free": each small first upload fit that
    // sum and was allowed (71,820, none refused at the whole card), though
    // one that finds no usable range makes the pool ask for a new block. So
    // over budget an upload must fit in a free range that exists now
    // (`widest_free`).
    let new_card_bytes = reserve.saturating_sub(free_blocks);
    let needs_new_block = new_card_bytes > 0 || reserve > widest_free;
    if needs_new_block && used.saturating_add(new_card_bytes) >= budget {
        return FirstUpload::WholeCard;
    }
    FirstUpload::Allow
}

/// How many more bytes of first uploads the hard guards can take now: the
/// smaller of the room under the 80% texture-copy ceiling and the room under
/// the whole-card budget, before charging the current upload. `draw.rs` uses
/// this in place of a flat rate cap for its per-window admission, so a slot
/// that [`room_for_first_upload`] allows is not held back by an arbitrary
/// number. The guards themselves, the 72% line, and the explicit
/// `XORCIST_TEXTURE_FIRST_UPLOAD_WINDOW_MB` override are unchanged.
#[cfg(windows)]
pub(crate) fn first_upload_headroom(memory: Option<[u64; 4]>) -> u64 {
    let filled = KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total();
    let free_blocks = crate::pool::texture_room();
    first_upload_headroom_from(memory, first_upload_allowance_mb(), filled, free_blocks)
}

/// The headroom calculation with every input passed in, so a test can replay
/// a room line from a log.
#[cfg(any(windows, test))]
fn first_upload_headroom_from(
    memory: Option<[u64; 4]>,
    allowance_mb: u64,
    filled: u64,
    free_blocks: u64,
) -> u64 {
    let Some([budget, used, ..]) = memory else { return 0 };
    let ceiling = room_line(budget)
        .saturating_add(allowance_mb << 20)
        .min(budget / 100 * 80);
    // first_upload_decision uses strict limits for texture bytes and any
    // growth in card use. All existing pool space can still be reused.
    let texture_room = ceiling.saturating_sub(filled).saturating_sub(1);
    let new_card_room = budget.saturating_sub(used).saturating_sub(1);
    texture_room.min(free_blocks.saturating_add(new_card_room))
}

/// Takes the first-upload decision counters for the frame-rate line.
#[cfg(windows)]
pub(crate) fn first_upload_reasons() -> [u64; 6] {
    use std::sync::atomic::Ordering::Relaxed;
    FIRST_UPLOAD_REASONS
        .iter()
        .map(|c| c.swap(0, Relaxed))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `XORCIST_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
///
/// Once the world has made a real set of targets (a quarter of the reserve
/// or more) and they have not grown by 64 MiB for
/// `XORCIST_CARD_ROOM_FOR_TARGETS_SETTLE_MS` (20,000; 0: kept for the run,
/// as before), nothing is kept: at 1440p the targets level off at 2.1-2.9
/// GB, and at the 1706x960 Quality render scale they level off at about
/// 1,402 MB. The rest of the 3,072 MB stayed reserved for targets that
/// never came while thousands of textures waited for room (fresh retest
/// 2026-11-28 00:06:25: 1,532 MB kept, 53,235 first uploads refused at
/// the whole-card budget in five seconds). The reserve comes back when
/// the targets grow by 64 MiB again (a new scene's), for as long again.
#[cfg(windows)]
pub(crate) fn targets_room_kept(memory: Option<[u64; 4]>) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // Eight-GiB cards commonly expose a DXGI budget near 7 GiB. Keeping the
    // larger-card 3-GiB render-target reserve on them can starve texture
    // uploads while targets are still growing. Keep 2.5 GiB by default on
    // those cards; actual target allocations still count against the budget.
    static REQUESTED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let requested = *REQUESTED.get_or_init(|| {
        std::env::var("XORCIST_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.min(8192) << 20)
    });
    let most = requested.unwrap_or(match memory {
        Some([budget, ..]) if budget <= (8u64 << 30) => 2560 << 20,
        _ => 3072 << 20,
    });
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("XORCIST_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    // Every host texture's bytes less those of the copies the title fills,
    // plus the physical heap bytes held by aliased transient targets.
    let targets = HOST_TEXTURES[1]
        .load(Relaxed)
        .saturating_sub(KINDS[1].load(Relaxed))
        .saturating_add(crate::alias_rt::allocated_bytes());
    // The most the targets have held this run: what the room is sized by
    // (`targets_kept_from_peak`), unless the switch above set it flat.
    static PEAK: AtomicU64 = AtomicU64::new(0);
    let peak = PEAK.fetch_max(targets, Relaxed).max(targets);
    // The targets' bytes at their last change of 64 MiB or more, and when
    // they last grew by that much.
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = (GREW[0].load(Relaxed), GREW[1].load(Relaxed));
    let (last, since) = targets_seen(last, since, targets, now);
    GREW[0].store(last, Relaxed);
    GREW[1].store(since, Relaxed);
    static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FLAT.get_or_init(|| std::env::var_os("XORCIST_CARD_ROOM_FOR_TARGETS_MB").is_some()) {
        return targets_kept(most, targets, now.saturating_sub(since), settle);
    }
    targets_kept_from_peak(most, targets, peak)
}

/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(any(windows, test))]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// What [`targets_room_kept`] keeps of `most`: what the targets do not
/// hold yet, or nothing once a real set of targets has stopped growing for
/// `settle` ms (`still_ms`; `settle` 0: always kept).
///
/// The earlier half-of-the-reserve floor was wrong at the 1706x960 render
/// scale of DLSS Quality. The world's targets levelled off at 1,402 MiB,
/// just under half of the 3,072 MiB reserve, so 1,670 MiB stayed kept for
/// targets that never came. `room_for_first_upload` then refused every
/// never-before-seen texture at the whole-card budget (53,235 in five
/// seconds at 00:06:25), leaving their slots black. A quarter of the
/// reserve still proves the world made its targets; once they have stopped
/// growing, the unused reserve is returned. If a new scene grows them by
/// 64 MiB, [`targets_seen`] starts the clock and the reserve comes back.
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if settle > 0 && targets >= most / 4 && still_ms >= settle {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`targets_room_kept`] keeps of `most` without the flat switch: half
/// as much again as the targets have held at their most (`peak`), and at
/// least 256 MiB, never more than `most`.
///
/// The flat 3,072 MB is only ever given back once the targets hold half of
/// it, which the runtime's own targets of a 720p world (the SeriesS and
/// SeriesX2 profiles) never do: measured on an 8 GB card (RTX 4060 Laptop,
/// 2026-11-27) the targets held 390 MB, so 2,675 MB stayed reserved for
/// them for the whole run, and the texture queue weighed 6,182 MB against a
/// line of 6,181 MB with the card 41 % used ("no room, new textures wait"):
/// the skin textures of passers-by and the coffee shop's waitress were never
/// uploaded (black faces, the phone's screen empty) until the reserve was
/// cut by hand. Sized by the peak, the same run keeps 195 MB, and the
/// targets of a 1440p world (peak 2.9 GB) still get what they had.
#[cfg(any(windows, test))]
fn targets_kept_from_peak(most: u64, targets: u64, peak: u64) -> u64 {
    /// Room for targets to grow into while they are still being made.
    const LEAST: u64 = 256 << 20;
    peak.saturating_add(peak / 2).max(LEAST).min(most).saturating_sub(targets)
}

/// What [`room`] weighs now, in MB, for the log: the card's budget, its
/// use, the free part of the texture blocks, what is kept for card copies
/// of title buffers and for render targets, and the line. `None` without
/// the system's numbers, or under `XORCIST_TEXTURE_BUDGET_MB` (which
/// weighs the textures' own bytes instead).
#[cfg(windows)]
pub(crate) fn room_terms(memory: Option<[u64; 4]>) -> Option<[u64; 8]> {
    if std::env::var_os("XORCIST_TEXTURE_BUDGET_MB").is_some() {
        return None;
    }
    let [budget, used, ..] = memory?;
    Some(
        [
            budget,
            used,
            crate::pool::texture_room(),
            crate::shadow::card_room_kept(),
            targets_room_kept(memory),
            texture_line(budget),
            // What `room()` actually compares against, after the headroom
            // kept inside the 72% line, and the texture bytes that count
            // toward first uploads. Logging only the raw line made the
            // starvation look like it began 20 seconds later than it did.
            texture_line(budget).saturating_sub(face_headroom_bytes()),
            KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total(),
        ]
        .map(|bytes| bytes >> 20),
    )
}

/// What [`room`] weighed against its line at its last asking, in bytes plus
/// one: the card's memory in use less what lies free in texture blocks,
/// plus the room kept for card copies of title buffers and for render
/// targets; 0 when that asking answered without weighing (under the floor,
/// a byte limit, no budget). For the benchmark record, while it is on; its
/// moment is [`ROOM_ASKED`]'s (two stores: a reader may see one asking's
/// and the other's of an asking on another thread a moment apart).
#[cfg(windows)]
pub(crate) static ROOM_WEIGHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`room`]'s last asking, for the benchmark record while it is on:
/// `host::now_ms` plus one, shifted up by one, with the answer in the
/// lowest bit (0: never asked).
#[cfg(windows)]
pub(crate) static ROOM_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`room_lately`]'s last asking: the tenth of a second of it, counted from
/// 1, and its answer in the lowest bit (0: never asked).
#[cfg(windows)]
pub(crate) static ROOM_LATELY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = ROOM_LATELY.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    ROOM_LATELY.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `XORCIST_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// Unless that switch is set the line is [`line_for`] the budget instead.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// Headroom left inside the normal texture line for first uploads of slots
/// that draw black until they have a host texture (`XORCIST_FACE_HEADROOM_MB`,
/// default 256, 0..=512). This does not change
/// `XORCIST_TEXTURE_ROOM_PERCENT`; it stops the ordinary queue from spending
/// the whole allowance before a face gets one.
#[cfg(windows)]
fn face_headroom_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("XORCIST_FACE_HEADROOM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            .clamp(0, 512)
            << 20
    })
}

/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: `XORCIST_TEXTURE_ROOM_PERCENT`'s share of it if set, else
/// [`line_for`] it. An automatic frame-generation setting without an
/// available backend caps this at 80 % to leave more room for other GPU work.
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    // Texture residency keeps the card at its target by evicting what no
    // shader samples: the room it makes is room for the textures waiting
    // (the face headroom is kept inside the target, as inside the line).
    if texres::on() {
        return texres::target(budget) + face_headroom_bytes();
    }
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let percent = if *SET.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_ROOM_PERCENT").is_some()) {
        Some(room_percent())
    } else {
        None
    };
    // (Read once: the benchmark record asks for the line every frame.)
    static FRAMEGEN_RESERVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let framegen_reserve = *FRAMEGEN_RESERVE
        .get_or_init(|| std::env::var_os("XORCIST_FRAMEGEN_ROOM_RESERVE").is_some());
    room_line_for(budget, percent, framegen_reserve, crate::streamline::framegen_available())
}

/// The line [`room`] weighs against for a budget of `budget` (the capped
/// one, as `Host::video_memory` gives it): [`room_line`] less the face
/// headroom. `None` under `XORCIST_TEXTURE_BUDGET_MB`, where `room` weighs
/// the copies' own bytes against that limit instead. For the benchmark
/// record.
#[cfg(windows)]
pub(crate) fn bench_texture_line(budget: u64) -> Option<u64> {
    if texture_budget_limit().is_some() {
        return None;
    }
    Some(line_less_headroom(budget))
}

/// [`room_line`] less the face headroom: what [`room`] weighs against, and
/// [`texture_line`] gives the record, from one place.
#[cfg(windows)]
fn line_less_headroom(budget: u64) -> u64 {
    texture_line(budget).saturating_sub(face_headroom_bytes())
}

#[cfg(any(windows, test))]
fn room_line_for(budget: u64, percent: Option<u64>, framegen_reserve: bool, framegen_available: bool) -> u64 {
    if framegen_reserve && !framegen_available {
        return budget / 100 * percent.unwrap_or(80).min(80);
    }
    percent.map_or_else(|| line_for(budget), |p| budget / 100 * p.clamp(50, 97))
}

/// The budget less what is left free for the host's own needs that are
/// made with no room test (render target bursts, buffer copies, upload
/// buffers): 768 MiB or a twentieth of the budget, whichever is more; never
/// under 90 % of it. A flat 90 % left 1,060 MB of a 10,600 MB budget unused
/// while new textures waited (2026-11-26 16:52 run: "no room" at 9,526 to
/// 9,881 MB weighed against 9,519 to 9,583); this gives about 290 MB of it
/// to textures there, and keeps 90 % on cards of 7.5 GB or less.
#[cfg(any(windows, test))]
fn line_for(budget: u64) -> u64 {
    budget.saturating_sub((768u64 << 20).max(budget / 20)).max(budget / 100 * 90)
}

// --- The texture line under the PC's commit ---------------------------------
//
// On NVIDIA the card's memory the layer holds is mapped into the process by
// the driver (write-combined private pages, `crate::procmem::card_mapped`) and
// counted in its private bytes, the commit Windows has to back with RAM or the
// page file. The texture queue fills the card up to its line whatever the PC's
// commit: on an RTX 5080 with 32 GB of RAM the process went from 28.4 to
// 33.1 GB private in five minutes of walking while the card went from 12.4 to
// 15.2 GB, the PC's commit left 0.3-2.4 GB, and Windows grew its page file
// during camera turns (24.6 -> 26.6 GB). On another 32 GB PC the 28 -> 3 fps
// drops went away with a 32-64 GB page file (#3443).
//
// So while the PC's commit left (of the moment, without the page file's
// growth) is under `XORCIST_TEXTURE_COMMIT_FLOOR_MB`, the texture line comes
// down by what it lacks, a step at a time, and the sweep and slot eviction let
// idle textures go down to it as on a smaller card. It comes down further
// only once the card's use has followed, and not while texture blocks hold
// much free space: textures let go out of blocks that stay (holes) give no
// commit back, and new textures fill those holes first. It goes back up
// slowly once the commit has room.

/// The PC's commit the texture queue keeps free, in bytes
/// (`XORCIST_TEXTURE_COMMIT_FLOOR_MB`, 4096; `0`: none, the line as before).
#[cfg(windows)]
fn commit_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_COMMIT_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(COMMIT_FLOOR_MB)
            << 20
    })
}

/// [`commit_floor`]'s default, in MiB: the line under which the layer's own
/// pressure starts (`crate::residency`: 4 GiB of commit).
#[cfg(any(windows, test))]
const COMMIT_FLOOR_MB: u64 = 4096;
/// The most the line comes down by in a second, and goes back up by.
#[cfg(any(windows, test))]
const CUT_DOWN_STEP: u64 = 256 << 20;
#[cfg(any(windows, test))]
const CUT_UP_STEP: u64 = 128 << 20;
/// How far over the floor the commit left must be before the line goes up.
#[cfg(any(windows, test))]
const CUT_HYSTERESIS: u64 = 1 << 30;
/// Free space in texture blocks from which the line goes no deeper.
#[cfg(any(windows, test))]
const CUT_HOLES: u64 = 2 * CUT_DOWN_STEP;

/// How far the line is down now, in bytes.
#[cfg(windows)]
static COMMIT_CUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start: seconds the line was cut, and the deepest cut.
#[cfg(windows)]
static COMMIT_CUT_SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the line's cut looks at, once a second.
#[derive(Clone, Copy, Debug)]
#[cfg(any(windows, test))]
struct CutInputs {
    /// [`commit_floor`]; 0: off.
    floor: u64,
    /// Whether the card's memory counts in the process's commit.
    counted_in_commit: bool,
    /// The PC's commit left now, without the page file's growth.
    headroom: u64,
    /// The card's use as the texture queue counts it ([`queue_use`]).
    counted: u64,
    /// The texture line before the cut.
    line: u64,
    /// How near the cut line the use must be to count as there (2 % of the
    /// budget: the band the sweep's card rule lets nothing go in).
    slack: u64,
    /// The deepest cut allowed.
    most: u64,
    /// Free space in texture blocks (`crate::pool::texture_room`).
    holes: u64,
}

/// The cut after a second with `t`.
#[cfg(any(windows, test))]
fn next_cut(cut: u64, t: CutInputs) -> u64 {
    if t.floor == 0 || !t.counted_in_commit {
        return 0;
    }
    let cut = cut.min(t.most);
    if t.headroom >= t.floor + CUT_HYSTERESIS {
        return cut.saturating_sub(CUT_UP_STEP);
    }
    // Short of the floor by less than the hysteresis: as it is.
    if t.headroom >= t.floor
        // The use has not come down to the line yet: the sweep is on its way.
        || t.counted > t.line.saturating_sub(cut) + t.slack
        // The textures that went left holes in blocks that stay: no commit
        // came back, and new textures take that room first.
        || t.holes >= CUT_HOLES
    {
        return cut;
    }
    (cut + (t.floor - t.headroom).min(CUT_DOWN_STEP)).min(t.most)
}

/// How far the texture line is down for the PC's commit now, in bytes.
#[cfg(windows)]
pub(crate) fn commit_cut() -> u64 {
    COMMIT_CUT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The line the texture queue weighs the card's use against ([`room`]),
/// what the sweep and slot eviction let idle textures go down to, before the
/// headroom kept for faces: [`room_line`] less [`commit_cut`].
#[cfg(windows)]
pub(crate) fn texture_line(budget: u64) -> u64 {
    room_line(budget).saturating_sub(commit_cut())
}

/// Once a second, by the submission sweep: the texture line's cut for the
/// PC's commit ([`next_cut`]), and a line when it starts, ends, or every
/// 30 s while it lasts.
#[cfg(windows)]
pub(crate) fn commit_cut_tick(memory: Option<[u64; 4]>) {
    use std::sync::atomic::Ordering::Relaxed;
    let floor = commit_floor();
    let Some([budget, used, ..]) = memory else { return };
    let Some(status) = crate::residency::memory_status() else { return };
    let mapped = crate::procmem::card_mapped();
    let line = room_line(budget).saturating_sub(face_headroom_bytes());
    let inputs = CutInputs {
        floor,
        // Half the card's use is mapped into the process: its commit counts
        // the card's memory (none of it on drivers that do not map it).
        counted_in_commit: mapped.is_some_and(|wc| wc >= used / 2),
        headroom: status.ullAvailPageFile,
        counted: queue_use(memory, used),
        line,
        slack: budget / 50,
        most: (budget / 4).min(line.saturating_sub(texture_floor_bytes(Some(budget)))),
        holes: crate::pool::texture_room(),
    };
    let was = COMMIT_CUT.load(Relaxed);
    let cut = next_cut(was, inputs);
    COMMIT_CUT.store(cut, Relaxed);
    if cut > 0 {
        COMMIT_CUT_SEEN[0].fetch_add(1, Relaxed);
        COMMIT_CUT_SEEN[1].fetch_max(cut, Relaxed);
    }
    static SAID_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let started_or_ended = (was == 0) != (cut == 0);
    if started_or_ended || (cut > 0 && now >= SAID_AT.load(Relaxed) + 30_000) {
        SAID_AT.store(now, Relaxed);
        tracing::info!(
            "texture line under the PC's commit (XORCIST_TEXTURE_COMMIT_FLOOR_MB={}): {} MB down ({} MB at most), the line {} MB; \
             the PC's commit left {} MB (of a limit of {} MB, without the page file's growth); the card {} MB in use of a budget of \
             {} MB ({} MB free in texture blocks), {} MB of the process's private bytes write-combined (the card's memory \
             mapped into it); cut {} s since the start, at most {} MB",
            floor >> 20,
            cut >> 20,
            inputs.most >> 20,
            line.saturating_sub(cut) >> 20,
            status.ullAvailPageFile >> 20,
            status.ullTotalPageFile >> 20,
            used >> 20,
            budget >> 20,
            inputs.holes >> 20,
            mapped.unwrap_or(0) >> 20,
            COMMIT_CUT_SEEN[0].load(Relaxed),
            COMMIT_CUT_SEEN[1].load(Relaxed) >> 20,
        );
    }
}

/// Whether the card can give `len` more bytes to a copy of title memory (a ray-tracing arena or a
/// window's card side) now, with `used` of the budget in use: the use with it must stay at or
/// under the line the texture queue keeps ([`room_line`]). That leaves the room the queue, the
/// render targets and DLSS's scratch need: a flat 97 % left 3 % (about 200 MB of an 8 GB card's
/// budget) and the card went over its budget after two minutes with ray tracing, DLSS recording
/// no upscale for want of VRAM (RTX 3070, `XORCIST_MEMORY_CARD_MB=768`, #971).
#[cfg(windows)]
pub(crate) fn card_copy_fits(budget: u64, used: u64, len: u64) -> bool {
    under_line(room_line(budget), used, len)
}

#[cfg(any(windows, test))]
fn under_line(line: u64, used: u64, len: u64) -> bool {
    used.saturating_add(len) <= line
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), quality::whole_bytes(r).unwrap_or(0), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`XORCIST_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`xorcist_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// What the player asked for with a key, done by the next look of
/// [`let_go_idle`]: [`FLUSH_SOFT`] (F8) lets idle texture copies go now, to
/// make room; [`FLUSH_HARD`] (F7) takes those idle for less too, also ones
/// that just came back, and gives back what else the host only keeps:
/// texture staging buffers, spare scratch chunks, and the process's working
/// set (its pages come back as they are touched). A long hitch.
#[cfg(windows)]
static FLUSH_ASKED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(windows)]
pub(crate) const FLUSH_SOFT: u8 = 1;
#[cfg(windows)]
pub(crate) const FLUSH_HARD: u8 = 2;

#[cfg(windows)]
pub(crate) fn ask_flush(kind: u8) {
    FLUSH_ASKED.fetch_max(kind, std::sync::atomic::Ordering::Relaxed);
}

/// What a copy must have been idle for to go at a flush of `kind`: one only
/// its texture holds, and one that slots show (by their tables' stamps;
/// longer, as for those a copy in use does not say so itself). Never nothing:
/// a slot the card is reading at this moment must not be written.
#[cfg(windows)]
fn flush_idle_ms(kind: u8) -> (u64, u64) {
    if kind == FLUSH_HARD {
        (1_000, 3_000)
    } else {
        (3_000, 10_000)
    }
}

/// Gives the process's working set back to the system: what is touched again
/// comes back from memory (or the page file) by a fault each.
#[cfg(windows)]
fn empty_working_set() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32EmptyWorkingSet(process: windows_sys::Win32::Foundation::HANDLE) -> i32;
    }
    // SAFETY: this process's pseudo handle.
    crate::memcalls::metered(crate::memcalls::Api::EmptyWorkingSet, 0, || unsafe {
        K32EmptyWorkingSet(windows_sys::Win32::System::Threading::GetCurrentProcess()) != 0
    })
}

/// `XORCIST_TEXTURE_SOFT_MB`: past this many bytes of host copies of
/// textures the title fills, the sweep lets go of those idle
/// [`SOFT_IDLE_MS`] and more down to it ([`soft_keep`]). Unset: none.
/// Unlike `XORCIST_TEXTURE_BUDGET_MB` it never refuses a new copy: at 5,000
/// that limit turned the cafe black (run f-l12: 4,731 passes made none for
/// lack of room) while copies idle for seconds stayed.
pub(crate) fn soft_budget() -> Option<u64> {
    static SOFT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SOFT.get_or_init(|| {
        let mb = std::env::var("XORCIST_TEXTURE_SOFT_MB").ok()?.trim().parse::<u64>().ok()?;
        (mb > 0).then_some(mb << 20)
    })
}

/// Idle time of a copy that may go past the soft budget.
const SOFT_IDLE_MS: u64 = 5_000;

/// Sweeps that went past the soft budget ([`soft_budget`]), since the start.
pub(crate) static SOFT_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The sweep's idle time and bytes at most (`kept`) with `filled` bytes of
/// copies against a soft budget of `soft`: under it as they are; over it,
/// the copies idle [`SOFT_IDLE_MS`] go down to it at least, and what the
/// card's own rule lets go as well.
fn soft_keep(filled: u64, soft: u64, kept: (u64, u64)) -> (u64, u64) {
    let (idle_ms, most) = kept;
    if filled <= soft {
        return kept;
    }
    let over = filled - soft;
    if idle_ms > SOFT_IDLE_MS { (SOFT_IDLE_MS, over) } else { (idle_ms, most.max(over)) }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits, or by the
/// sweep's thread (`crate::host::sweeper`, why that holds is said there).
/// `XORCIST_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let flush = FLUSH_ASKED.swap(0, Relaxed);
    // (Its own thread, started once; nothing when off.)
    demote::start();
    texres::start();
    park::start();
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("XORCIST_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    // The card's rule keeps idle copies for ten minutes while the card has
    // room. When the PC's own commit is the limit, only copies for title
    // memory that is no longer mapped are taken, after 5 s (1 s under
    // 8 GiB): a mapped, hot texture keeps the full cache. If the card itself
    // is already pressured, keep VRAM eviction active instead of letting host
    // pressure short-circuit it.
    // (A flush also takes copies whose title memory is still mapped.)
    let host_idle = if flush != 0 { None } else { crate::residency::host_texture_idle_ms() };
    let card_rule = match memory {
        // A flush takes every copy idle that long, whatever the line says.
        _ if flush != 0 => (flush_idle_ms(flush).0, u64::MAX),
        Some([budget, used, ..]) if keep => {
            let used = used.saturating_sub(crate::pool::texture_room())
                + crate::shadow::card_room_kept()
                + targets_room_kept(memory);
            let line = texture_line(budget).saturating_sub(face_headroom_bytes());
            crate::host::vram_keep_below(budget, used, line)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    let (idle_ms, most, unmapped_only) = idle_sweep_policy(host_idle, card_rule);
    // Past the soft budget the copies idle for a while go down to it, as on
    // a full card; nothing is refused for it ([`room`] stands).
    let (idle_ms, most) = match soft_budget().or_else(|| dynamic_texture_cap(memory)) {
        Some(soft) => {
            let filled = HOST_TEXTURES[1].load(Relaxed);
            let kept = soft_keep(filled, soft, (idle_ms, most));
            if kept != (idle_ms, most) {
                SOFT_SWEEPS.fetch_add(1, Relaxed);
            }
            kept
        }
        None => (idle_ms, most),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    // Before the table's lock: the pools' own (see [`compact_sparse`]).
    let sparse = if flush == 0 { compact_plan(memory) } else { None };
    let all = textures();
    // (Measured on the sweep's thread, `crate::host::sweeper`.)
    let held = std::time::Instant::now();
    // First, whatever the card's use: copies of placed textures the title
    // streamed out (their first page unmapped) that nothing holds and nothing
    // asked for in `STREAMED_OUT_IDLE_MS`. The title cannot read them, and by
    // age alone they stayed (census run f-h1: 2.0 GB of them on average,
    // 4.4 GB at most, three quarters held by nothing and idle 30 s and more,
    // while the sweep let go older copies still mapped and 9,224 of those were
    // made and uploaded again). A part of the table at each look.
    if sweep_unmapped_on() {
        const PART: usize = 8192;
        static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let (mut looked, mut next) = (0, 0);
        for &at in all.range(FROM.load(Relaxed)..).take(PART) {
            looked += 1;
            next = at + 1;
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if !streamed_out_candidate(
                r.host.placed.load(Relaxed),
                fills(&r.desc),
                used,
                used != 0 && crate::host::long_ago(used, STREAMED_OUT_IDLE_MS, IDLE_FRAMES),
                crate::texture::host_wrote(at),
            ) || crate::texture::committed(r.data().cast_const(), 1)
            {
                continue;
            }
            let gone = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let free = made.as_ref().is_some_and(|(host, _)| {
                    crate::host::long_ago(r.host.used.load(Relaxed), STREAMED_OUT_IDLE_MS, IDLE_FRAMES)
                        && std::sync::Arc::strong_count(host) == 1
                        && crate::host::references(&host.texture) == 1
                });
                if free {
                    let Some(copy) = r.take_unmapped_host(&mut made) else { continue };
                    if crate::pagemap::on() {
                        pagemap_host(r, false);
                    }
                    crate::texture::unstage(at as This);
                    r.host.wanted.store(u32::MAX, Relaxed);
                    r.host.used.store(0, Relaxed);
                    Some(copy)
                } else {
                    None
                }
            };
            if let Some((host, _)) = gone {
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                STREAMED_OUT[0].fetch_add(1, Relaxed);
                STREAMED_OUT[1].fetch_add(host.bytes, Relaxed);
                went += 1;
                bytes += host.bytes;
                if first.is_none() {
                    first = Some(at);
                }
                crate::host::retire(host);
            }
        }
        FROM.store(if looked == PART { next } else { 0 }, Relaxed);
    }
    let began = std::time::Instant::now();
    const PART: usize = 8192;
    const MAX_SWEEP_US: u128 = 4_000;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let full_scan = flush != 0 || whole;
    let from = if full_scan { 0 } else { FROM.load(Relaxed) };
    // With a limit, the longest idle first (bounded by `PART` unless forced/whole).
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        if full_scan {
            for &at in all.iter() {
                // SAFETY: as below.
                let r = unsafe { &*(at as *const Resource) };
                let used = r.host.used.load(Relaxed);
                if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                    by_age.push((used & 0xffff_ffff, at));
                }
            }
        } else {
            let (mut scanned, mut last_at) = (0usize, 0usize);
            for &at in all.range(from..).take(PART) {
                scanned += 1;
                last_at = at;
                // SAFETY: as below.
                let r = unsafe { &*(at as *const Resource) };
                let used = r.host.used.load(Relaxed);
                if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                    by_age.push((used & 0xffff_ffff, at));
                }
            }
            FROM.store(if scanned == PART { last_at + 1 } else { 0 }, Relaxed);
        }
        by_age.sort_unstable();
    }
    // Without one, a bounded slice of textures at each look (`XORCIST_TEXTURE_SWEEP=whole`: all).
    let part = if most != u64::MAX {
        0
    } else if full_scan {
        usize::MAX
    } else {
        PART
    };
    let mut looked = 0usize;
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if !full_scan && most == u64::MAX {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        if !full_scan && (looked & 255) == 0 && began.elapsed().as_micros() >= MAX_SWEEP_US {
            if most == u64::MAX {
                FROM.store(at + 1, Relaxed);
            }
            break;
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || r.committed_swap_resource()
            || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) || crate::texture::host_wrote(at)
        {
            continue;
        }
        if unmapped_only {
            // All of the placed texture's range, not just its first page:
            // a smaller-but-mapped part would be lost with the copy. With
            // neither end committed this is two queries and no walk
            // (`texture::mapped_bytes`); a mapped first page answers at
            // once. Portions mapped between the ends make it skip.
            let unmapped = r.host.placed.load(Relaxed)
                && footprint(&r.desc).is_some_and(|f| {
                    f.size > 0 && crate::texture::mapped_bytes(r.data().cast_const(), f.size as usize) == 0
                });
            if !unmapped {
                // Mapped, hot: the card's rule still decides when it may go.
                continue;
            }
        }
        let gone = {
            let mut made = if unmapped_only {
                let Ok(made) = r.host.made.try_lock() else { continue };
                made
            } else {
                r.host.made.lock().unwrap_or_else(|e| e.into_inner())
            };
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                let pressure_gone = if unmapped_only {
                    let Backing::Address(address) = r.backing else { continue };
                    if !r.host.placed.load(Relaxed) || crate::texture::host_wrote(at) {
                        continue;
                    }
                    let Some(size) = texture_layout(&r.desc)
                        .and_then(|layout| layout_footprint(&r.desc, &layout))
                        .and_then(|footprint| usize::try_from(footprint.size).ok())
                    else {
                        continue;
                    };
                    let Some(reading) = crate::watch::title_memory_reading_now() else { continue };
                    if !crate::texture::wholly_unmapped(address as usize, size, &reading) {
                        continue;
                    }
                    // Detach before the remap guard goes away. The guard is
                    // released before taking the staging lock.
                    made.take()
                } else {
                    None
                };
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                // Not used since: the looks pass it by (`used == 0`) until
                // a use makes its copy again. Kept, it stayed idle and every
                // look over the line sorted and locked it, finding nothing
                // to let go: a look cost 3 ms after a minute and 14 ms after
                // 30 (issue #12). The next use stamps it under this lock.
                r.host.used.store(0, Relaxed);
                pressure_gone.or_else(|| made.take())
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            if crate::pagemap::on() {
                pagemap_host(r, false);
            }
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            if unmapped_only {
                HOST_PRESSURE[0].fetch_add(1, Relaxed);
                HOST_PRESSURE[1].fetch_add(host.bytes, Relaxed);
            }
            crate::host::retire(host);
        }
    }
    if let Some(sparse) = sparse {
        compact_sparse(&all, &sparse);
    }
    // The table of textures is let go first: `reclaim_dead_render_targets`
    // takes `TARGETS_AT` before `textures()` and queries descriptor heaps
    // outside `textures()`, and `slot_evict` takes `textures()` itself (a lock
    // taken twice by one thread waits for ever).
    drop(all);
    crate::host::sweeper::held(crate::host::sweeper::Held::TexturesLook, held);
    reclaim_dead_render_targets();
    if most != u64::MAX {
        SWEEP_LIMITED[0].fetch_add(1, Relaxed);
        SWEEP_LIMITED[1].fetch_add(most, Relaxed);
        SWEEP_LIMITED[2].fetch_add(bytes, Relaxed);
        SWEEP_LIMITED[3].fetch_add(by_age.len() as u64, Relaxed);
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    // Memory stack by skornuta (skornuta/xorcist-memory-stack 57fb136,
    // GPL-3.0): `XORCIST_SLOT_EVICT=1`; without it, nothing.
    let slot_idle_ms = if flush != 0 { flush_idle_ms(flush).1 } else { card_rule.0 };
    // (On the sweep's thread a slice of its own, with no lock held.)
    crate::host::sweeper::slice("the slot eviction");
    let (slot_went, slot_bytes) = slot_evict(memory, slot_idle_ms, IDLE_FRAMES, flush);
    if flush == FLUSH_HARD {
        let (staged, staged_bytes) = crate::texture::let_go_staging(flush_idle_ms(flush).0);
        crate::host::drop_spare_chunks();
        let emptied = empty_working_set();
        tracing::info!(
            "hard flush (F7): also {staged} texture staging buffers ({} MB) let go and spare scratch chunks trimmed; \
             working set given back: {emptied}",
            staged_bytes >> 20
        );
    }
    if flush != 0 {
        let [budget, used] = memory.map_or([0, 0], |[budget, used, ..]| [budget, used]);
        tracing::info!(
            "texture flush ({}): {} host copies let go, {} MB: {went} held by their texture alone ({} MB), {slot_went} shown by \
             slots ({} MB); the card used {} MB of a budget of {} MB before it",
            if flush == FLUSH_HARD { "F7" } else { "F8" },
            went + slot_went,
            (bytes + slot_bytes) >> 20,
            bytes >> 20,
            slot_bytes >> 20,
            used >> 20,
            budget >> 20
        );
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Decides `(idle_ms, most, unmapped_only)` for [`let_go_idle`].
///
/// When the card itself is pressured (`card_most != u64::MAX` or `card_idle < 60_000`),
/// VRAM eviction stays active even if host memory pressure (`host_idle`) is also
/// present, so mapped idle textures are still reclaimed to keep the card under
/// budget. Otherwise, when only host memory is pressured, only unmapped placed
/// textures are reclaimed using `host_idle`.
fn idle_sweep_policy(host_idle: Option<u64>, card_rule: (u64, u64)) -> (u64, u64, bool) {
    let (card_idle, card_most) = card_rule;
    let card_pressured = card_most != u64::MAX || card_idle < 60_000;
    if card_pressured {
        (card_idle, card_most, false)
    } else if let Some(ms) = host_idle {
        (ms, u64::MAX, true)
    } else {
        (card_idle, card_most, false)
    }
}

// Slot eviction: memory stack by skornuta (skornuta/xorcist-memory-stack 57fb136, GPL-3.0),
// patches 06 and 07 and the slot eviction of their base.

/// Counts of [`slot_evict`]: textures let go though slots showed them,
/// their bytes, slots put back to waiting, textures made again since, of
/// them those back within [`FAST_BACK_MS`] (bad victims), the summed
/// tenths of a second they were away, and attempts given up because a draw
/// used the texture meanwhile.
#[cfg(windows)]
pub(crate) static SLOT_EVICT: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`slot_evict`] as of its last pass that looked at textures: whether it
/// is evicting (between its two lines, on the way down); of the
/// idle-looking textures (the last, their count), those it kept because a
/// draw's table showed one of their slots within the idle time, and those
/// it may not take because a slot shaders pick by index (or a dynamic one,
/// or one no table showed lately) shows them.
#[cfg(windows)]
pub(crate) static SLOT_STATE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A texture back within this time was a bad victim; one that came back
/// is not a victim again for [`PROTECT_MS`].
#[cfg(windows)]
const FAST_BACK_MS: u64 = 2_000;
#[cfg(windows)]
const PROTECT_MS: u64 = 60_000;

/// For the frame-rate line, with `XORCIST_SLOT_EVICT=1`: what [`slot_evict`]
/// did since the last line, when it did anything. Its counts were kept but
/// written nowhere, so a log could not tell whether eviction was at work
/// while textures came and went (#955).
#[cfg(windows)]
pub(crate) fn slot_evict_line() {
    use std::sync::atomic::Ordering::Relaxed;
    if slot_evict_settings().is_none() {
        return;
    }
    // The independent lifetime report also reads these counters.
    static LAST: std::sync::Mutex<[u64; 8]> = std::sync::Mutex::new([0; 8]);
    let counts = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        eviction_delta(&mut last, SLOT_EVICT.each_ref().map(|c| c.load(Relaxed)))
    };
    let state = SLOT_STATE.each_ref().map(|c| c.load(Relaxed));
    if let Some(text) = slot_evict_text(counts, state) {
        tracing::info!("{text}");
    }
}

#[cfg(windows)]
fn eviction_delta(last: &mut [u64; 8], totals: [u64; 8]) -> [u64; 8] {
    let before = std::mem::replace(last, totals);
    std::array::from_fn(|i| totals[i].wrapping_sub(before[i]))
}

/// [`slot_evict_line`]'s text from [`SLOT_EVICT`]'s counts since the last
/// line and [`SLOT_STATE`]; `None` when nothing was let go, put back to
/// waiting, made again or given up.
#[cfg(windows)]
fn slot_evict_text(counts: [u64; 8], state: [u64; 4]) -> Option<String> {
    let [gone, bytes, waiting, back, soon, away, given_up, _] = counts;
    if gone + waiting + back + given_up == 0 {
        return None;
    }
    let [on, kept, blocked, idle] = state;
    // Tenths of a second, summed over the textures made again.
    let away = if back == 0 { 0.0 } else { away as f64 / 10.0 / back as f64 };
    Some(format!(
        "slot eviction since the last line (XORCIST_SLOT_EVICT=1): {gone} host copies of textures let go though slots showed them ({:.1} MB), {waiting} slots put back to waiting; {back} let go before and made again, {soon} of them within {} s (let go too soon), away {away:.1} s on average; {given_up} given up as a draw used the texture meanwhile. Evicting: {}; of the last {idle} idle-looking textures, {kept} kept as a draw's table showed them, {blocked} not to be taken (a slot shaders pick by index shows them)",
        bytes as f64 / 1e6,
        FAST_BACK_MS / 1000,
        if on != 0 { "yes" } else { "no" },
    ))
}

/// `XORCIST_SLOT_EVICT=1` (off by default): under pressure, idle host
/// copies of textures the title fills are let go although title slots a
/// draw reads through a table show them. Two lines: eviction starts above
/// `XORCIST_SLOT_EVICT_PERCENT` of the card's budget (85, 50 to 97) and
/// goes on, at most `XORCIST_SLOT_EVICT_MB` (256, 16 to 2048) a sweep,
/// until the card is under `XORCIST_SLOT_EVICT_LOW_PERCENT` (the high one
/// less 10, 40 to the high one less 1). The high one, the low one and the
/// cap in bytes.
#[cfg(windows)]
fn slot_evict_settings() -> Option<(u64, u64, u64)> {
    static S: std::sync::OnceLock<Option<(u64, u64, u64)>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (std::env::var("XORCIST_SLOT_EVICT").is_ok_and(|v| v == "1")).then(|| {
            let high = num("XORCIST_SLOT_EVICT_PERCENT").unwrap_or(85).clamp(50, 97);
            let low = num("XORCIST_SLOT_EVICT_LOW_PERCENT").unwrap_or(high.saturating_sub(10)).clamp(40, high - 1);
            (high, low, num("XORCIST_SLOT_EVICT_MB").unwrap_or(256).clamp(16, 2048) << 20)
        })
    })
}

/// Whether [`slot_evict`] is on (`XORCIST_SLOT_EVICT=1`), for its log line.
#[cfg(windows)]
pub(crate) fn slot_evict_on() -> bool {
    slot_evict_settings().is_some()
}

/// What a [`slot_evict`] pass does, with the card's `used` bytes of
/// its budget: whether eviction is on from here (`evicting`: it was on after
/// the last pass) and how many bytes to let go now. It starts once the card
/// is over `high` bytes, then lets go of the excess over `low`,
/// at most `cap` a pass, until it reaches `low`, and stops: the card does
/// not sit on one line, freeing and making copies again every second.
#[cfg_attr(not(windows), allow(dead_code))]
fn slot_plan(evicting: bool, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= high {
        return (false, 0);
    }
    match used.saturating_sub(low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

/// In the automatic budget's counted path, the queue's byte line can be
/// lower than the rounded, clamped percentage. It refuses at equality.
/// Keep the six-point gap below that line even when it falls below the
/// usual range, so the pass does not evict and refill at the same line.
#[cfg(any(windows, test))]
fn slot_plan_for_queue(
    evicting: bool,
    budget: u64,
    counted: u64,
    (high, low, cap): (u64, u64, u64),
    line: u64,
    align: bool,
) -> (bool, u64) {
    let percent = budget / 100;
    let (high, low) = if align && line > 0 {
        let high = (percent * high).min(line - 1);
        let low = (percent * low).min(high.saturating_sub(percent * 6));
        (high, low)
    } else {
        let line_pct = (line * 100 / budget.max(1)).clamp(50, 97);
        let high = high.min(line_pct);
        let low = low.min(high.saturating_sub(6).max(40));
        (percent * high, percent * low)
    };
    slot_plan(evicting, counted, high, low, cap)
}

/// The latest frame of `ring` (frame, milliseconds, oldest first) at or
/// before `at_ms`; `None` if the ring does not reach back that far.
#[cfg_attr(not(windows), allow(dead_code))]
fn frame_at(ring: &std::collections::VecDeque<(u64, u64)>, at_ms: u64) -> Option<u64> {
    ring.iter().rev().find(|&&(_, ms)| ms <= at_ms).map(|&(frame, _)| frame)
}

/// The addresses of the oldest of `copies` (address, last use, bytes),
/// sorted, whose bytes first cover `need`.
#[cfg_attr(not(windows), allow(dead_code))]
fn oldest_covering(mut copies: Vec<(usize, u64, u64)>, need: u64) -> Vec<usize> {
    copies.sort_by_key(|&(_, used, _)| used);
    let mut sum = 0u64;
    let mut out: Vec<usize> = copies
        .into_iter()
        .take_while(|&(_, _, bytes)| {
            let more = sum < need;
            sum += bytes;
            more
        })
        .map(|(at, ..)| at)
        .collect();
    out.sort_unstable();
    out
}

/// With [`slot_evict_settings`], under pressure: lets go of idle host
/// copies of textures the title fills that only title slots hold, the ones
/// a draw reads through a table (`crate::descriptor::evictable_slots`).
/// The sweep ([`let_go_idle`]) takes only copies nothing but their title
/// texture holds, and a texture drawn through a table always has a slot
/// that shows it.
///
/// The slots go back to waiting first (null views: nothing reads the
/// resource through them any more; `crate::descriptor::evict_slots`), then
/// the copy is taken under its lock if still idle and held by no list,
/// and retired behind the running submissions; else the slots are made
/// again before the next submission. A list holds a copy by `Arc`
/// (`strong_count`): such a texture is never taken. A draw that reads the
/// texture through a table makes the copy again from title memory, and its
/// slot after the list ([`hosted`], `HostHeap::mirror_after`). A texture
/// any of whose slots a draw's table showed after "idle time ago" is kept:
/// a texture drawn through a table every frame never asks for its host
/// copy again, so its last use says nothing of that, and only its slots'
/// table stamps do. That frame is read from a ring of (frame, time) points
/// kept at most one a second, two minutes of them. A texture that came
/// back is not taken again for [`PROTECT_MS`].
///
/// shortcut: as the sweep's, a thread that took a view of the copy and has
/// not yet recorded its use is protected by the idle time alone.
/// Milliseconds to wait before running [`slot_evict`] again after a pass.
/// Empty passes (when bindless textures block eviction) back off for 15 s so
/// descriptor-heap scans do not stall every second for zero gain.
fn slot_evict_backoff_ms(evicted: u64, over_budget: bool) -> u64 {
    if evicted == 0 {
        15_000
    } else if over_budget {
        2_000
    } else {
        5_000
    }
}

/// Called by the sweep with the table of textures let go; holds it itself.
/// Whether a render-target / UAV host copy qualifies for dead-RT reclamation:
/// either its title memory is unmapped and idle (`UNMAPPED_IDLE_MS`), or a newer
/// target was created at the same title address ([`superseded`]) and this older
/// copy has been idle (`SUPERSEDED_IDLE_MS`).
#[cfg(windows)]
const SUPERSEDED_IDLE_MS: u64 = 10_000;
#[cfg(windows)]
const UNMAPPED_IDLE_MS: u64 = 30_000;
#[cfg(windows)]
const RT_IDLE_FRAMES: u64 = 60;

#[cfg(windows)]
fn dead_rt_reclaimable(
    is_unmapped: bool,
    is_superseded: bool,
    idle_unmapped: bool,
    idle_superseded: bool,
) -> bool {
    (is_superseded && idle_superseded) || (is_unmapped && idle_unmapped)
}

/// Records `(frame, now_ms)` at most once per second and returns the frame
/// number `idle_ms` ago from the 120-second ring, shared by [`slot_evict`] and
/// [`reclaim_dead_render_targets`].
#[cfg(windows)]
fn record_frame_ring(frame: u64, now_ms: u64, idle_ms: u64) -> Option<u64> {
    static RING: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    // (At most a point a second: the sweep runs at every submission.)
    if ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
        ring.push_back((frame, now_ms));
    }
    while ring.len() > 120 {
        ring.pop_front();
    }
    frame_at(&ring, now_ms.saturating_sub(idle_ms))
}

// --- Compaction of sparse texture blocks under the PC's commit ---------------
//
// On NVIDIA the card's memory the layer holds counts in the process's commit
// one to one (#4288), and a 64 MiB block of textures counts whole however
// little of it is taken. A run on an RTX 5070 (12 GB), 32 GB of RAM, a 20 GB
// page file, Series X 1440p with frame generation (2026-11-30): 47 GB
// committed, 1.5 GB of RAM free, 2.8 GB free in texture blocks, and then the
// device was removed. The texture line's cut (`commit_cut_tick`) stood still
// all the while, rightly: with that much free in blocks, letting textures go
// by age leaves holes and gives no commit back.
//
// What does give it back is a block emptied whole. So while the PC is short
// of commit and the blocks hold holes, the idle textures of the blocks that
// are mostly empty go (under a fill line, not sorted by it), a bounded amount a look:
// their blocks then empty and the pool lets them go. A texture let go is made
// and uploaded again at its next use, as after any sweep.

/// Blocks under this many thousandths full are compacted.
#[cfg(windows)]
const COMPACT_SPARSE_PER_MILLE: u64 = 350;
/// The least idle time of a texture compaction lets go.
#[cfg(windows)]
const COMPACT_IDLE_MS: u64 = 3000;
/// The most compaction lets go at one look, and its time.
#[cfg(windows)]
const COMPACT_MOST: u64 = 384 << 20;
#[cfg(windows)]
const COMPACT_MOST_US: u128 = 3000;
/// Free bytes in texture blocks under which there is nothing to compact.
#[cfg(windows)]
const COMPACT_HOLES: u64 = 512 << 20;

/// The PC's commit left under which compaction runs
/// (`XORCIST_COMPACT_COMMIT_FLOOR_MB`, 4096 by default, where the layer's
/// own pressure starts (`crate::residency`); `0`: only for the card).
#[cfg(windows)]
fn compact_commit_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("XORCIST_COMPACT_COMMIT_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4096)
            << 20
    })
}

/// Since the start: looks that compacted, textures let go, their bytes.
#[cfg(windows)]
static COMPACTED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `XORCIST_COMPACT_SPARSE=0` turns compaction off.
#[cfg(windows)]
fn compact_on() -> bool {
    crate::toggled!("XORCIST_COMPACT_SPARSE")
}

/// The same while the card is over its budget.
#[cfg(windows)]
const COMPACT_SPARSE_PER_MILLE_CARD: u64 = 500;
/// The least time between two compactions.
#[cfg(windows)]
const COMPACT_EVERY_MS: u64 = 5000;

/// The sparse blocks to empty now, or `None`: compaction off, too little free
/// in texture blocks, or neither the PC short of commit nor the card over its
/// budget.
///
/// The card over its budget is the second reason (run of 2026-11-30, RTX 5070,
/// Series X 1440p, frame generation 2x, 32 minutes): 12.0 GB in use of a
/// budget of 10.7 from the tenth minute on, 1.8 GB of that free in texture
/// blocks, 41 "out of VRAM" warnings of frame generation, frames of 900 ms
/// and then the device removed. The queue's room takes the holes off the use,
/// so nothing made it let them go; the card pays for them all the same. Over
/// the budget the blocks under half full are compacted, a look in five
/// seconds at most.
#[cfg(windows)]
fn compact_plan(memory: Option<[u64; 4]>) -> Option<std::collections::HashSet<(usize, usize)>> {
    use std::sync::atomic::Ordering::Relaxed;
    if !compact_on() || !crate::pool::on() || crate::pool::texture_room() < COMPACT_HOLES {
        return None;
    }
    let floor = compact_commit_floor();
    let short_of_commit =
        floor != 0 && crate::residency::memory_status().is_some_and(|status| status.ullAvailPageFile < floor);
    let card_over = memory.is_some_and(|[budget, used, ..]| used > budget);
    if !short_of_commit && !card_over {
        return None;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + COMPACT_EVERY_MS {
        return None;
    }
    LAST.store(now, Relaxed);
    let per_mille = if card_over { COMPACT_SPARSE_PER_MILLE_CARD } else { COMPACT_SPARSE_PER_MILLE };
    let sparse = crate::pool::sparse_texture_blocks(per_mille);
    (!sparse.is_empty()).then_some(sparse)
}

/// Lets the idle textures of `sparse` blocks go ([`compact_plan`]), as the
/// sweep lets an idle texture go: held by its title texture alone, no list
/// and no slot on it.
#[cfg(windows)]
fn compact_sparse(all: &std::collections::BTreeSet<usize>, sparse: &std::collections::HashSet<(usize, usize)>) {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let began = std::time::Instant::now();
    let (mut went, mut bytes, mut looked) = (0u64, 0u64, 0usize);
    // Where the last look stopped: a look bounded in time goes on from there,
    // so the whole table is reached over a few looks (as the sweep's `FROM`).
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let from = FROM.load(Relaxed);
    let mut stopped_at = None;
    for &at in all.range(from..).chain(all.range(..from)) {
        if bytes >= COMPACT_MOST || (looked & 255) == 255 && began.elapsed().as_micros() >= COMPACT_MOST_US {
            stopped_at = Some(at);
            break;
        }
        looked += 1;
        // SAFETY: a texture leaves the table before it is freed, under the
        // table's lock, which the caller holds (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, COMPACT_IDLE_MS, IDLE_FRAMES) || crate::texture::host_wrote(at) {
            continue;
        }
        let Ok(mut made) = r.host.made.try_lock() else { continue };
        let take = made.as_ref().is_some_and(|(host, _)| {
            crate::host::long_ago(r.host.used.load(Relaxed), COMPACT_IDLE_MS, IDLE_FRAMES)
                && std::sync::Arc::strong_count(host) == 1
                && crate::host::references(&host.texture) == 1
                && crate::pool::block_of(&host.texture).is_some_and(|b| sparse.contains(&b))
        });
        if !take {
            continue;
        }
        // As in `let_go_idle`: under the lock, the next use must not find the
        // staging state of the texture let go, and it stamps `used` anew.
        crate::texture::unstage(at as This);
        r.host.wanted.store(u32::MAX, Relaxed);
        r.host.used.store(0, Relaxed);
        let gone = made.take();
        drop(made);
        if let Some((host, _)) = gone {
            if crate::pagemap::on() {
                pagemap_host(r, false);
            }
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            crate::host::retire(host);
        }
    }
    FROM.store(stopped_at.unwrap_or(0), Relaxed);
    if went == 0 {
        return;
    }
    let looks = COMPACTED[0].fetch_add(1, Relaxed) + 1;
    COMPACTED[1].fetch_add(went, Relaxed);
    COMPACTED[2].fetch_add(bytes, Relaxed);
    if looks.is_power_of_two() || looks.is_multiple_of(30) {
        tracing::info!(
            "texture compaction (XORCIST_COMPACT_SPARSE; the PC short of commit or the card over its budget): {went} idle \
             textures ({} MB) let go from {} sparse blocks; since the start {} looks, {} textures, {} MB",
            bytes >> 20,
            sparse.len(),
            looks,
            COMPACTED[1].load(Relaxed),
            COMPACTED[2].load(Relaxed) >> 20,
        );
    }
}

/// Every 5 s, reclaims idle render-target / UAV host copies whose title memory
/// has been unmapped (30 s / 60 frames idle) or superseded by a newer target at
/// the same title address (10 s / 60 frames idle), including copies pinned only
/// by stale title descriptor slots. Called with `TEXTURES` released so
/// `TARGETS_AT` and `SHADER_HEAPS` never nest under `TEXTURES`.
#[cfg(windows)]
fn reclaim_dead_render_targets() {
    use std::sync::atomic::Ordering::Relaxed;
    static NEXT_DEAD_RT_SWEEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now_ms = crate::host::now_ms();
    let next_rt = NEXT_DEAD_RT_SWEEP.load(Relaxed);
    let (every_ms, unmapped_ms, frames) = dead_rt_timing(dead_rt_fast());
    if now_ms < next_rt
        || NEXT_DEAD_RT_SWEEP
            .compare_exchange(next_rt, now_ms.saturating_add(every_ms), Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    reclaim_dead_render_targets_with(now_ms, SUPERSEDED_IDLE_MS, unmapped_ms, frames);
}

/// `XORCIST_DEAD_RT_FAST=1` (off by default): host copies of targets whose
/// title memory is wholly unmapped go after 2 s and 60 frames unused, looked
/// for every second, in place of 30 s and 60 frames every 5 s. The title
/// cannot read a texture in memory it unmapped (the console's GPU would
/// fault), and memory it maps there again holds other bytes, not these, so
/// nothing it can read changes. Superseded targets wait as before.
#[cfg(windows)]
fn dead_rt_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("XORCIST_DEAD_RT_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("targets in unmapped title memory go after 2 s and 60 frames unused (XORCIST_DEAD_RT_FAST=1)");
        }
        on
    })
}

/// [`reclaim_dead_render_targets`]'s period, and how long a target in
/// unmapped title memory waits (ms, frames), with [`dead_rt_fast`] or not.
#[cfg(windows)]
fn dead_rt_timing(fast: bool) -> (u64, u64, u64) {
    if fast { (1_000, 2_000, RT_IDLE_FRAMES) } else { (5_000, UNMAPPED_IDLE_MS, RT_IDLE_FRAMES) }
}

#[cfg(windows)]
fn reclaim_dead_render_targets_with(
    now_ms: u64,
    superseded_idle_ms: u64,
    unmapped_idle_ms: u64,
    idle_frames: u64,
) -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    // Copy `TARGETS_AT` before taking `textures()` so the two locks are never
    // held together (matching `targets_census`).
    let newest = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut unmapped_rts = 0u64;
    let mut superseded_rts = 0u64;
    let mut slot_rts = 0u64;
    let mut dead_bytes = 0u64;
    let mut slot_candidates: Vec<(usize, usize, u64, bool)> = Vec::new();
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: table lock `all` is held.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used == 0 || fills(&r.desc) || r.committed_swap_resource() {
                continue;
            }
            let data = r.data() as u64;
            if data == 0 {
                continue;
            }
            // (The shorter of the two waits first: with the defaults the
            // superseded one, as before.)
            if !crate::host::long_ago(used, superseded_idle_ms.min(unmapped_idle_ms), idle_frames) {
                continue;
            }
            let idle_superseded = crate::host::long_ago(used, superseded_idle_ms, idle_frames);
            let is_superseded = superseded(&newest, at, data);
            let idle_unmapped = crate::host::long_ago(used, unmapped_idle_ms, idle_frames);
            let is_unmapped = idle_unmapped && !crate::texture::committed(r.data().cast_const(), 1);
            if !dead_rt_reclaimable(is_unmapped, is_superseded, idle_unmapped, idle_superseded) {
                continue;
            }
            let min_idle_ms = if is_superseded { superseded_idle_ms } else { unmapped_idle_ms };
            let (gone, slot_raw) = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let mut pinned_raw = None;
                let idle = made.as_ref().is_some_and(|(host, twin)| {
                    let basic = crate::host::long_ago(r.host.used.load(Relaxed), min_idle_ms, idle_frames)
                        && std::sync::Arc::strong_count(host) == 1
                        && twin.as_ref().is_none_or(|t| {
                            std::sync::Arc::strong_count(&t.colour) == 1
                                && crate::host::references(&t.colour.texture) == 1
                        });
                    if !basic {
                        return false;
                    }
                    if crate::host::references(&host.texture) == 1 {
                        true
                    } else {
                        pinned_raw = Some(windows::core::Interface::as_raw(&host.texture) as usize);
                        false
                    }
                });
                if idle {
                    // Not superseded: only once the whole backing is unmapped,
                    // not its first page alone.
                    let copy = if is_superseded { made.take() } else { r.take_unmapped_host(&mut made) };
                    if copy.is_some() {
                        if crate::pagemap::on() {
                            pagemap_host(r, false);
                        }
                        r.host.used.store(0, Relaxed);
                        r.host.twin_tried.store(false, Relaxed);
                    }
                    (copy, None)
                } else {
                    (None, pinned_raw)
                }
            };
            if let Some((host, twin)) = gone {
                if is_superseded {
                    superseded_rts += 1;
                } else {
                    unmapped_rts += 1;
                }
                dead_bytes += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                crate::host::retire(host);
                if let Some(twin) = twin {
                    crate::host::retire(twin);
                }
            } else if let Some(raw) = slot_raw {
                slot_candidates.push((at, raw, min_idle_ms, is_superseded));
            }
        }
    }
    // `TEXTURES` is dropped before querying descriptor heaps or evicting slots.
    if !slot_candidates.is_empty() {
        let frame = crate::frame::current();
        if let Some(cutoff) = record_frame_ring(frame, now_ms, superseded_idle_ms) {
            let mut raws = std::collections::HashMap::with_capacity(slot_candidates.len());
            for &(at, raw, ..) in &slot_candidates {
                raws.insert(raw, at);
            }
            let slots = crate::descriptor::evictable_dead_rt_slots(&raws, frame, cutoff);
            for (at, raw, min_idle_ms, is_superseded) in slot_candidates {
                let Some(evict) = slots.get(&at) else {
                    continue;
                };
                let (reset, busy) = crate::descriptor::evict_dead_rt_slots(at, raw, evict);
                if busy {
                    if reset > 0 {
                        crate::descriptor::texture_made(at);
                    }
                    continue;
                }
                let (gone, alive) = {
                    let all = textures();
                    if !all.contains(&at) {
                        (None, false)
                    } else {
                        // SAFETY: `all` is held and contains `at`.
                        let r = unsafe { &*(at as *const Resource) };
                        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                        let idle = made.as_ref().is_some_and(|(host, twin)| {
                            windows::core::Interface::as_raw(&host.texture) as usize == raw
                                && crate::host::long_ago(r.host.used.load(Relaxed), min_idle_ms, idle_frames)
                                && std::sync::Arc::strong_count(host) == 1
                                && crate::host::references(&host.texture) == 1
                                && twin.as_ref().is_none_or(|t| {
                                    std::sync::Arc::strong_count(&t.colour) == 1
                                        && crate::host::references(&t.colour.texture) == 1
                                })
                        });
                        if idle {
                            r.host.used.store(0, Relaxed);
                            r.host.twin_tried.store(false, Relaxed);
                            // (Idle: there is a copy to take.)
                            if crate::pagemap::on() {
                                pagemap_host(r, false);
                            }
                            (made.take(), true)
                        } else {
                            (None, true)
                        }
                    }
                };
                match gone {
                    Some((host, twin)) => {
                        if is_superseded {
                            superseded_rts += 1;
                        } else {
                            unmapped_rts += 1;
                        }
                        slot_rts += 1;
                        dead_bytes += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                        crate::host::retire(host);
                        if let Some(twin) = twin {
                            crate::host::retire(twin);
                        }
                    }
                    None if alive && reset > 0 => {
                        crate::descriptor::texture_made(at);
                    }
                    None => {}
                }
            }
        }
    }
    if unmapped_rts + superseded_rts > 0 {
        tracing::info!(
            unmapped_rts,
            superseded_rts,
            slot_rts,
            freed_mb = dead_bytes >> 20,
            "reclaimed dead idle render targets"
        );
    }
    (unmapped_rts, superseded_rts, slot_rts, dead_bytes)
}

#[cfg(windows)]
fn slot_evict(video: Option<[u64; 4]>, idle_ms: u64, frames: u64, flush: u8) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let forced = flush != 0;
    static NEXT_SLOT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now_ms = crate::host::now_ms();
    let frame = crate::frame::current();
    let over_budget = video.is_some_and(|[budget, used, ..]| used >= budget);
    let evict_idle_ms = if over_budget {
        3_000
    } else {
        idle_ms.clamp(4_000, 15_000)
    };
    let cutoff = record_frame_ring(frame, now_ms, evict_idle_ms);
    // (After the ring above, which a flush reads with the switch off too.)
    // A flush needs neither the switch nor the card's numbers.
    let settings = slot_evict_settings().zip(video);
    if settings.is_none() && !forced {
        return (0, 0);
    }
    static EVICTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let need = match settings {
        _ if forced => u64::MAX,
        Some(((high, low, cap), [budget, used, ..])) => {
            let room_eff = texture_line(budget).saturating_sub(face_headroom_bytes());
            // Counted as the texture queue counts it, what is kept for card
            // copies of buffers and for render targets included: else the
            // queue says "no room, new textures wait" while eviction, short
            // of those ~740 MB, never starts, and the textures wait for good
            // (#3829: 5,365 MB against the queue's line of 5,272 MB, 4,621 MB
            // against eviction's 5,251 MB; on an 8 GB card the waiting
            // textures flicker black). `XORCIST_SLOT_EVICT_KEPT=0`: as
            // before, without them.
            let count_kept = crate::toggled!("XORCIST_SLOT_EVICT_KEPT");
            let counted = if count_kept {
                queue_use(video, used)
            } else {
                used.saturating_sub(crate::pool::texture_room())
            };
            let cap = if over_budget { cap.max(768 << 20) } else { cap };
            let align = count_kept
                && texture_budget_limit().is_none()
                && KINDS[1].load(Relaxed) + crate::tiles::given_total() >= texture_floor_bytes(Some(budget));
            let (on, need) =
                slot_plan_for_queue(EVICTING.load(Relaxed), budget, counted, (high, low, cap), room_eff, align);
            EVICTING.store(on, Relaxed);
            SLOT_STATE[0].store(u64::from(on), Relaxed);
            need
        }
        None => 0,
    };
    if need == 0 {
        return (0, 0);
    }
    // Not yet a frame `evict_idle_ms` back: nothing is known idle by its slots.
    let Some(cutoff) = cutoff else {
        return (0, 0);
    };
    if !forced && now_ms < NEXT_SLOT_MS.load(Relaxed) {
        return (0, 0);
    }
    let protect_ms = if over_budget { 10_000 } else { PROTECT_MS };
    let job = SlotJob { need, evict_idle_ms, frames, frame, cutoff, protect_ms, flush };
    // A flush (F7, F8) says at once what it let go, so it looks here; so
    // does the sweep's own thread (`XORCIST_SWEEP_OFF_THREAD`), already off
    // the submitting thread, which hands its look on to no other.
    let here = crate::host::sweeper::here();
    if !forced && slot_evict_aside() && !here {
        slot_look_aside(job);
        return (0, 0);
    }
    // On the sweep's thread a part of the table at a time, as aside, with a
    // slice between parts: a texture leaves the table before it is freed,
    // under this lock (`Drop for Resource`), and held to the end of the
    // whole table (some 24 ms standing, 2026-11-30) it stood every title
    // thread that made or released a texture behind a thread below normal.
    // What the look finds is looked at again under the lock before it goes
    // (`slot_apply`), so a table that changes between parts changes nothing.
    // Elsewhere the whole table under one hold, as before.
    let most = if here { SLOT_LOOK_PART } else { usize::MAX };
    let mut look = SlotLook::default();
    let mut from = 0usize;
    loop {
        let all = textures();
        let held = std::time::Instant::now();
        let (part, next) = table_part(&all, from, most);
        for &at in &part {
            slot_look(at, &job, &mut look);
        }
        drop(all);
        crate::host::sweeper::held(crate::host::sweeper::Held::SlotLook, held);
        crate::host::sweeper::slice("the slot eviction's look at the textures");
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    let victims = slot_choose(look, &job);
    let (n, bytes) = slot_apply(victims, &job, false);
    // (#2549: a pass that let nothing go backs off longer.)
    if !forced {
        NEXT_SLOT_MS.store(now_ms.saturating_add(slot_evict_backoff_ms(n, over_budget)), Relaxed);
    }
    (n, bytes)
}

/// What a [`slot_evict`] pass asks for: the bytes to let go, how long and
/// for how many frames a copy must have been unused, the frame of the pass
/// and the frame `evict_idle_ms` before it, how long a texture that came
/// back is not taken again, and the flush asked for (0: none).
#[cfg(windows)]
#[derive(Clone, Copy)]
struct SlotJob {
    need: u64,
    evict_idle_ms: u64,
    frames: u64,
    frame: u64,
    cutoff: u64,
    protect_ms: u64,
    flush: u8,
}

/// What [`slot_look`] found: the idle copies (address, last use, bytes) and
/// the host texture of each (raw pointer to address).
#[cfg(windows)]
#[derive(Default)]
struct SlotLook {
    copies: Vec<(usize, u64, u64)>,
    raws: std::collections::HashMap<usize, usize>,
}

/// A texture [`slot_choose`] picked: its address, its host texture (raw
/// pointer) and its slots (heap, index, picked by index).
#[cfg(windows)]
struct SlotVictim {
    at: usize,
    raw: usize,
    slots: Vec<crate::descriptor::EvictionSlot>,
}

/// [`slot_evict`]'s look at title texture `at`; the caller holds the table.
#[cfg(windows)]
fn slot_look(at: usize, job: &SlotJob, look: &mut SlotLook) {
    use std::sync::atomic::Ordering::Relaxed;
    // SAFETY: as in `let_go_idle` (the caller holds the table).
    let r = unsafe { &*(at as *const Resource) };
    if !fills(&r.desc) || crate::texture::host_wrote(at) {
        return;
    }
    let back = r.host.slot_returned.load(Relaxed);
    if job.flush != FLUSH_HARD && back != 0 && !crate::host::long_ago(back, job.protect_ms, 0) {
        return;
    }
    let stamp = r.host.used.load(Relaxed);
    if stamp == 0 || !crate::host::long_ago(stamp, job.evict_idle_ms, job.frames) {
        return;
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((host, _)) = made.as_ref()
        && std::sync::Arc::strong_count(host) == 1
    {
        look.copies.push((at, stamp & 0xffff_ffff, host.bytes));
        look.raws.insert(windows::core::Interface::as_raw(&host.texture) as usize, at);
    }
}

/// Of what [`slot_look`] found, the textures whose slots may all be let go
/// (`crate::descriptor::evictable_slots`), the oldest first, until their
/// bytes cover the job's need.
#[cfg(windows)]
fn slot_choose(look: SlotLook, job: &SlotJob) -> Vec<SlotVictim> {
    use std::sync::atomic::Ordering::Relaxed;
    let SlotLook { mut copies, raws } = look;
    if copies.is_empty() {
        return Vec::new();
    }
    let held = std::time::Instant::now();
    let (mut slots, kept, blocked, cold) = crate::descriptor::evictable_slots(&raws, job.frame, job.cutoff);
    crate::host::sweeper::held(crate::host::sweeper::Held::Heaps, held);
    crate::host::sweeper::slice("the slot eviction's evicting");
    SLOT_STATE[3].store(raws.len() as u64, Relaxed);
    SLOT_STATE[2].store(blocked, Relaxed);
    SLOT_STATE[1].store(kept, Relaxed);
    {
        let cold: std::collections::HashSet<usize> = cold.into_iter().collect();
        let bytes: u64 = copies.iter().filter(|c| cold.contains(&c.0)).map(|c| c.2).sum();
        crate::sampled::COLD[0].store(blocked, Relaxed);
        crate::sampled::COLD[1].store(cold.len() as u64, Relaxed);
        crate::sampled::COLD[2].store(bytes, Relaxed);
    }
    copies.retain(|&(at, ..)| slots.contains_key(&at));
    let raw_of: std::collections::HashMap<usize, usize> = raws.iter().map(|(&raw, &at)| (at, raw)).collect();
    oldest_covering(copies, job.need)
        .into_iter()
        .filter_map(|at| Some(SlotVictim { at, raw: *raw_of.get(&at)?, slots: slots.remove(&at)? }))
        .collect()
}

/// Whether [`slot_evict`]'s look runs on a thread of its own
/// (`XORCIST_SLOT_EVICT_ASIDE`, on unless `0`). With the card over its line
/// every pass looked at every title texture under the table's lock and at
/// every slot of every heap (`crate::descriptor::evictable_slots`), on the
/// submitting thread: 28-79 ms a second on an 8 GB card (#1644), 57-104 ms
/// on an RTX 4080 16 GB at 4K output with about 58,000 title textures (a
/// fork's run R8, 2026-11-29, 200 sweeps of 20 ms or more). Aside, the table
/// is held [`SLOT_LOOK_PART`] entries at a time and the choice is carried
/// out at the next submission's sweep ([`slot_evict_ready`]), each texture
/// looked at again first ([`slot_still_victim`]); one whose state changed
/// in between is kept. The rules, the order and the caps are the same; only
/// where and when the look runs moves. A flush (F7, F8) still looks on the
/// submitting thread. `XORCIST_SLOT_EVICT_ASIDE=0`: every pass there, as
/// before.
#[cfg(windows)]
fn slot_evict_aside() -> bool {
    crate::toggled!("XORCIST_SLOT_EVICT_ASIDE")
}

/// Since the start, of slot eviction aside: looks, their microseconds, the
/// longest look's; textures let go at the next sweep, those kept at their
/// second look, and the longest carrying out (microseconds).
#[cfg(windows)]
static SLOT_ASIDE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The table's entries looked at under one hold of its lock, aside.
#[cfg(windows)]
const SLOT_LOOK_PART: usize = 4096;

/// A look aside is running (one at a time).
#[cfg(windows)]
static SLOT_LOOKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The choice of the last look aside, waiting for the next sweep.
#[cfg(windows)]
static SLOT_READY: std::sync::Mutex<Option<(SlotJob, Vec<SlotVictim>)>> = std::sync::Mutex::new(None);

#[cfg(windows)]
static SLOT_HAS_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Up to `most` entries of the table `all` from `from` on, and where the
/// next part begins (`None`: that was the last).
#[cfg_attr(not(windows), allow(dead_code))]
fn table_part(all: &std::collections::BTreeSet<usize>, from: usize, most: usize) -> (Vec<usize>, Option<usize>) {
    let part: Vec<usize> = all.range(from..).take(most).copied().collect();
    let next = match part.last() {
        Some(&last) if part.len() == most => last.checked_add(1),
        _ => None,
    };
    (part, next)
}

/// Begins [`slot_evict`]'s look on a thread of its own, unless one runs.
#[cfg(windows)]
fn slot_look_aside(job: SlotJob) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    if SLOT_LOOKING.swap(true, AcqRel) {
        return;
    }
    let look = move || {
        // Cleared however the look ends, a panic included: else no look
        // would run again.
        struct Done;
        impl Drop for Done {
            fn drop(&mut self) {
                SLOT_LOOKING.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _done = Done;
        let began = std::time::Instant::now();
        let mut look = SlotLook::default();
        let mut from = 0usize;
        loop {
            let all = textures();
            let (part, next) = table_part(&all, from, SLOT_LOOK_PART);
            for &at in &part {
                slot_look(at, &job, &mut look);
            }
            drop(all);
            match next {
                Some(next) => from = next,
                None => break,
            }
        }
        // (The slots after the table: a thread making a slot takes the
        // table under the slot's lock.)
        let victims = slot_choose(look, &job);
        let us = began.elapsed().as_micros() as u64;
        SLOT_ASIDE[0].fetch_add(1, Relaxed);
        SLOT_ASIDE[1].fetch_add(us, Relaxed);
        SLOT_ASIDE[2].fetch_max(us, Relaxed);
        if !victims.is_empty() {
            *SLOT_READY.lock().unwrap_or_else(|e| e.into_inner()) = Some((job, victims));
            SLOT_HAS_READY.store(true, Release);
        }
        let n = SLOT_ASIDE[0].load(Relaxed);
        if n.is_power_of_two() || n.is_multiple_of(64) {
            let s = SLOT_ASIDE.each_ref().map(|c| c.load(Relaxed));
            tracing::info!(
                "slot eviction aside (XORCIST_SLOT_EVICT_ASIDE), since the start: {} looks off the submitting thread, {:.1} ms each, \
                 the longest {:.1}; {} textures let go at the next sweep, {} kept at their second look, the longest carrying out {:.2} ms",
                s[0],
                s[1] as f64 / 1e3 / s[0].max(1) as f64,
                s[2] as f64 / 1e3,
                s[3],
                s[4],
                s[5] as f64 / 1e3
            );
        }
    };
    if std::thread::Builder::new().name("xorcist-slot-look".into()).spawn(look).is_err() {
        SLOT_LOOKING.store(false, Release);
    }
}

/// At every submission's sweep: carries out the choice a look aside made,
/// if one is waiting ([`slot_evict_aside`]).
#[cfg(windows)]
pub(crate) fn slot_evict_ready() {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
    if !SLOT_HAS_READY.load(Acquire) || !SLOT_HAS_READY.swap(false, AcqRel) {
        return;
    }
    let Some((job, victims)) = SLOT_READY.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let began = std::time::Instant::now();
    slot_apply(victims, &job, true);
    SLOT_ASIDE[5].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
}

/// Whether `victim`, chosen by a look aside a while ago, may still be let
/// go: still in the table, still unused for the job's idle time, the same
/// host copy held by its texture alone, and every one of its slots still
/// showing it and still safe to put back to waiting
/// (`crate::descriptor::slots_still_evictable`). A slot made of the copy
/// since was a use of it (`hosted` stamps `used`), so it fails the second.
#[cfg(windows)]
fn slot_still_victim(victim: &SlotVictim, job: &SlotJob) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let same = {
        let all = textures();
        all.contains(&victim.at) && {
            // SAFETY: in the table, which is held.
            let r = unsafe { &*(victim.at as *const Resource) };
            let stamp = r.host.used.load(Relaxed);
            stamp != 0
                && crate::host::long_ago(stamp, job.evict_idle_ms, job.frames)
                && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(host, _)| {
                    std::sync::Arc::strong_count(host) == 1
                        && windows::core::Interface::as_raw(&host.texture) as usize == victim.raw
                })
        }
    };
    // (The slots after the table, as in the look.)
    same && crate::descriptor::slots_still_evictable(victim.raw, &victim.slots, crate::frame::current(), job.cutoff)
}

/// Lets go of the host copies of `victims` with their slots; how many and
/// their bytes. `again`: they were chosen a while ago, aside, and each is
/// looked at once more first ([`slot_still_victim`]), and kept unless it
/// passes.
#[cfg(windows)]
fn slot_apply(victims: Vec<SlotVictim>, job: &SlotJob, again: bool) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let &SlotJob { evict_idle_ms, frames, .. } = job;
    let (mut n, mut bytes) = (0u64, 0u64);
    for victim in victims {
        if again && !slot_still_victim(&victim, job) {
            SLOT_ASIDE[4].fetch_add(1, Relaxed);
            continue;
        }
        let SlotVictim { at, raw, slots } = victim;
        // Keep the texture if a slot is busy or has changed, even if some
        // of its other slots were already reset.
        let (reset, changed) = crate::descriptor::evict_slots(at, raw, &slots, job.cutoff);
        SLOT_EVICT[2].fetch_add(reset, Relaxed);
        if changed {
            SLOT_EVICT[6].fetch_add(1, Relaxed);
            continue;
        }
        let outcome = {
            let all = textures();
            if !all.contains(&at) {
                None
            } else {
                // SAFETY: `at` is still in `TEXTURES` under the held lock.
                let r = unsafe { &*(at as *const Resource) };
                let gone = {
                    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = !changed && made.as_ref().is_some_and(|(host, _)| {
                        crate::host::long_ago(r.host.used.load(Relaxed), evict_idle_ms, frames)
                            && std::sync::Arc::strong_count(host) == 1
                            && windows::core::Interface::as_raw(&host.texture) as usize == raw
                    });
                    if idle {
                        // As the sweep lets a copy go (`let_go_idle`).
                        crate::texture::unstage(at as This);
                        r.host.wanted.store(u32::MAX, Relaxed);
                        r.host.used.store(0, Relaxed);
                        r.host.slot_evicted.store(crate::host::moment().max(1), Relaxed);
                        made.take()
                    } else {
                        None
                    }
                };
                if gone.is_some() {
                    r.host.gone.store(true, Relaxed);
                    if crate::pagemap::on() {
                        pagemap_host(r, false);
                    }
                }
                Some(gone)
            }
        };
        match outcome {
            Some(Some((host, _))) => {
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                SLOT_EVICT[0].fetch_add(1, Relaxed);
                SLOT_EVICT[1].fetch_add(host.bytes, Relaxed);
                n += 1;
                bytes += host.bytes;
                SLOT_ASIDE[3].fetch_add(u64::from(again), Relaxed);
                crate::host::retire(host);
            }
            Some(None) => {
                // Used meanwhile: its slots are made again before the next
                // submission.
                SLOT_EVICT[6].fetch_add(1, Relaxed);
                crate::descriptor::texture_made(at);
            }
            None => {}
        }
    }
    if n > 0 {
        crate::host::trail(|| format!("sweep: {n} host copies let go with their slots under pressure ({} KiB)", bytes >> 10));
    }
    (n, bytes)
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Host copies the sweep let go because the PC's memory was tight, and their
/// bytes, since the start.
#[cfg(windows)]
static HOST_PRESSURE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_pressure_reclaimed() -> [u64; 2] {
    [
        HOST_PRESSURE[0].load(std::sync::atomic::Ordering::Relaxed),
        HOST_PRESSURE[1].load(std::sync::atomic::Ordering::Relaxed),
    ]
}


/// Since the start: host copies of placed textures the title streamed out
/// that [`let_go_idle`] let go first, and their bytes.
#[cfg(windows)]
pub(crate) static STREAMED_OUT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How long a copy of a streamed-out texture must have been unused (ms):
/// twice as long as the pass over textures picked by index waits before it
/// gives up a streamed-out slot (`XORCIST_TEXTURE_AWAY_MS`, 3,000), so that a
/// texture the title moves in its streaming memory (unmapped, then mapped
/// again soon) keeps its copy. At 3,000 the copies of streamed-out textures
/// fell from 2.0 to 0.3 GB on average, but 17,190 copies (3.7 GB) were made
/// and uploaded again against 9,226 (1.3 GB) without it (runs f-s1, f-h1).
#[cfg(windows)]
const STREAMED_OUT_IDLE_MS: u64 = 6_000;

/// Whether [`let_go_idle`] lets go of copies of streamed-out textures first,
/// whatever the card's use (`XORCIST_SWEEP_UNMAPPED=0`: not, as before: by age
/// alone and only past the line).
#[cfg(windows)]
fn sweep_unmapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_SWEEP_UNMAPPED").is_none_or(|v| v != "0"))
}

/// Whether a host copy is one to look at for [`let_go_idle`]'s first part,
/// before its memory is asked about and its holders counted: of a placed
/// texture the title fills, asked for once (`used` not 0) and not for a
/// while (`idle`), and not written by the host (its contents are the host's
/// alone).
#[cfg(any(windows, test))]
fn streamed_out_candidate(placed: bool, fills: bool, used: u64, idle: bool, host_wrote: bool) -> bool {
    placed && fills && used != 0 && idle && !host_wrote
}

/// Since the start, of the sweeps that had a limit (the card over its
/// line, [`crate::host::vram_keep_below`]): how many, the bytes they were to
/// let go, the bytes they let go, and the copies old enough they looked at.
#[cfg(windows)]
pub(crate) static SWEEP_LIMITED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// For the memory line: what holds the host copies of placed textures the
/// title fills whose title memory is not mapped now (their first page), from
/// every 4th such copy: pairs of count and bytes for all of them; held by a
/// list not reset yet (another `Arc` of the copy); held by another reference
/// to the host texture (a slot, a list's transition, a twin); never asked for
/// (`used` 0, which the sweep passes over); asked for within the last 5 s;
/// within 5 to 30 s; written by the host (the sweep keeps those); and the
/// rest, which nothing holds and the sweep may let go (idle 30 s and more).
/// A copy is counted in the first of these that applies after "all".
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn unmapped_holders() -> [u64; 16] {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 4;
    let mut c = [0u64; 16];
    let mut seen = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.placed.load(Relaxed) {
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, _)) = made.as_ref() else {
            continue;
        };
        if !host.filled {
            continue;
        }
        seen += 1;
        if !seen.is_multiple_of(EVERY) || crate::texture::committed(r.data().cast_const(), 1) {
            continue;
        }
        let bytes = host.bytes * EVERY;
        let mut add = |i: usize| {
            c[2 * i] += EVERY;
            c[2 * i + 1] += bytes;
        };
        add(0);
        let used = r.host.used.load(Relaxed);
        let which = if std::sync::Arc::strong_count(host) > 1 {
            1
        } else if crate::host::references(&host.texture) > 1 {
            2
        } else if used == 0 {
            3
        } else if !crate::host::long_ago(used, 5_000, 4) {
            4
        } else if !crate::host::long_ago(used, 30_000, 4) {
            5
        } else if crate::texture::host_wrote(at) {
            6
        } else {
            7
        };
        add(which);
    }
    c
}

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones, those whose title memory the title made a newer target
/// at since ([`superseded`]), and those whose title memory is not mapped now,
/// placed or not. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line; on an 8 GB card they grew by 1.4 GB over a session (#791).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census(chunk: Option<usize>) -> [u64; 16] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 16];
    // The newest target at each address, copied before the textures' lock is
    // taken, so that the two are never held together.
    let newest = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    walk_textures(chunk, |at, r| {
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            return;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            return;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            return;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
        if superseded(&newest, at, r.data() as u64) {
            add(12);
        }
        if !crate::texture::committed(r.data().cast_const(), 1) {
            add(14);
        }
    });
    c
}

/// Whether the target `at`, whose title memory is at `address`, is no longer
/// the newest target there: the title made another at the same memory after
/// it ([`TARGETS_AT`], `newest`, holds the newest at each address). Its host
/// copy then holds what the title no longer draws to there.
#[cfg(windows)]
fn superseded(newest: &std::collections::BTreeMap<u64, usize>, at: usize, address: u64) -> bool {
    address != 0 && newest.get(&address).is_some_and(|&n| n != at)
}

/// Bytes the ranges `[start, start + len)` cover together: what the console
/// holds of title memory several targets lie in.
fn union_bytes(mut ranges: Vec<(u64, u64)>) -> u64 {
    ranges.sort_unstable();
    let (mut sum, mut end) = (0u64, 0u64);
    for (start, len) in ranges {
        let stop = start.saturating_add(len);
        if stop <= end {
            continue;
        }
        sum += stop - start.max(end);
        end = stop;
    }
    sum
}

/// What one class of the title's targets holds on the host, for
/// [`card_ledger_targets`]: [count, bytes] of all, superseded, first page
/// unmapped, unused 600+ frames, named by a list or a slot now, of placed
/// ones (title memory), and the title memory those placed ones lie in.
#[cfg(any(windows, test))]
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
struct TargetTally {
    all: [u64; 2],
    superseded: [u64; 2],
    unmapped: [u64; 2],
    unused: [u64; 2],
    named: [u64; 2],
    placed: [u64; 2],
}

#[cfg(any(windows, test))]
fn tally_line(frame: u64, tallies: &[(&str, TargetTally)], placed_title: u64, placed_union: u64, shared_addresses: [u64; 2]) -> Vec<String> {
    let mb = |b: u64| (b + (1 << 19)) >> 20;
    let mut first = format!(
        "card ledger targets, frame {frame}, title textures the host renders to or writes with a host copy, MB (count): \
         all / superseded / first page unmapped / unused 600+ frames / held by a list or slot:"
    );
    for (name, t) in tallies {
        first.push_str(&format!(
            " {name} {} ({}) / {} ({}) / {} ({}) / {} ({}) / {} ({});",
            mb(t.all[1]),
            t.all[0],
            mb(t.superseded[1]),
            t.superseded[0],
            mb(t.unmapped[1]),
            t.unmapped[0],
            mb(t.unused[1]),
            t.unused[0],
            mb(t.named[1]),
            t.named[0]
        ));
    }
    first.pop();
    first.truncate(399);
    let placed: [u64; 2] = tallies.iter().fold([0, 0], |a, (_, t)| [a[0] + t.placed[0], a[1] + t.placed[1]]);
    let second = format!(
        "card ledger targets in title memory: {} host copies, {} MB on the card; their title footprints {} MB lie in {} MB \
         of title memory (what the console holds for them); {} addresses with more than one live target, {} MB of copies \
         past the largest there",
        placed[0],
        mb(placed[1]),
        mb(placed_title),
        mb(placed_union),
        shared_addresses[0],
        mb(shared_addresses[1])
    );
    vec![first, second]
}

#[cfg(test)]
mod card_ledger_target_tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn the_union_counts_overlapping_title_memory_once() {
        assert_eq!(union_bytes(Vec::new()), 0);
        // Two targets at one address, one inside another, one apart.
        let ranges = vec![(100 * MIB, 16 * MIB), (100 * MIB, 8 * MIB), (104 * MIB, 4 * MIB), (200 * MIB, 2 * MIB)];
        assert_eq!(union_bytes(ranges), 18 * MIB);
        // Overlapping in part, in any order.
        assert_eq!(union_bytes(vec![(10 * MIB, 10 * MIB), (0, 15 * MIB)]), 20 * MIB);
        // Touching ranges.
        assert_eq!(union_bytes(vec![(0, MIB), (MIB, MIB)]), 2 * MIB);
    }

    #[test]
    fn the_target_lines_stay_under_400_characters_at_their_widest() {
        let wide = TargetTally {
            all: [99_999, 99_999 * 1024 * MIB],
            superseded: [99_999, 99_999 * 1024 * MIB],
            unmapped: [99_999, 99_999 * 1024 * MIB],
            unused: [99_999, 99_999 * 1024 * MIB],
            named: [99_999, 99_999 * 1024 * MIB],
            placed: [99_999, 99_999 * 1024 * MIB],
        };
        let tallies = [("render-target", wide), ("depth", wide), ("uav", wide)];
        let out = tally_line(u64::from(u32::MAX), &tallies, u64::MAX / 4, u64::MAX / 4, [99_999, u64::MAX / 4]);
        assert_eq!(out.len(), 2);
        for line in &out {
            assert!(line.len() < 400, "{} characters: {line}", line.len());
        }
        let small = TargetTally { all: [3, 30 * MIB], superseded: [1, 10 * MIB], placed: [2, 20 * MIB], ..Default::default() };
        let out = tally_line(600, &[("render-target", small)], 24 * MIB, 16 * MIB, [1, 8 * MIB]);
        assert!(out[0].ends_with("render-target 30 (3) / 10 (1) / 0 (0) / 0 (0) / 0 (0)"), "{}", out[0]);
        assert!(out[1].contains("2 host copies, 20 MB on the card; their title footprints 24 MB lie in 16 MB"), "{}", out[1]);
        assert!(out[1].contains("1 addresses with more than one live target, 8 MB"), "{}", out[1]);
    }

    #[cfg(windows)]
    #[test]
    fn the_fast_look_at_dead_targets_shortens_only_the_unmapped_wait() {
        assert_eq!(dead_rt_timing(false), (5_000, UNMAPPED_IDLE_MS, RT_IDLE_FRAMES));
        let (every, unmapped, frames) = dead_rt_timing(true);
        assert!(every < 5_000 && unmapped < UNMAPPED_IDLE_MS);
        // The frames waited, which superseded targets share, are as before.
        assert_eq!(frames, RT_IDLE_FRAMES);
    }
}

/// For the card ledger (`XORCIST_CARD_LEDGER=1`), every 600 frames: the
/// host copies of the title's render targets, depth textures and textures
/// shaders write (twins counted with their depth texture), by what may let
/// them go: superseded at their address, title memory unmapped, unused for
/// 600 frames, held by a list or a slot; and for those in title memory, the
/// title memory they lie in, which is what the console holds for them.
#[cfg(windows)]
pub(crate) fn card_ledger_targets(frame: u64) -> Vec<String> {
    use std::sync::atomic::Ordering::Relaxed;
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let newest = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut tallies = [("render-target", TargetTally::default()), ("depth", TargetTally::default()), ("uav", TargetTally::default())];
    let mut ranges = Vec::new();
    let mut at_address: std::collections::HashMap<u64, Vec<u64>> = std::collections::HashMap::new();
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: the table's lock is held; a texture leaves it before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if fills(&r.desc) {
                continue;
            }
            let Ok(made) = r.host.made.try_lock() else { continue };
            let Some((host, twin)) = made.as_ref() else { continue };
            let bytes = host.bytes
                + twin.as_ref().map_or(0, |t| t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes));
            let class = if r.desc.flags & DEPTH != 0 {
                1
            } else if r.desc.flags & TARGET != 0 {
                0
            } else {
                2
            };
            let t = &mut tallies[class].1;
            let add = |field: &mut [u64; 2]| {
                field[0] += 1;
                field[1] += bytes;
            };
            add(&mut t.all);
            let data = r.data() as u64;
            if superseded(&newest, at, data) {
                add(&mut t.superseded);
            }
            let placed = matches!(r.backing, Backing::Address(_));
            if placed && !crate::texture::committed(r.data().cast_const(), 1) {
                add(&mut t.unmapped);
            }
            let used = r.host.used.load(Relaxed);
            if frame.saturating_sub(used >> 32) >= 600 {
                add(&mut t.unused);
            }
            if std::sync::Arc::strong_count(host) > 1 || crate::host::references(&host.texture) > 1 {
                add(&mut t.named);
            }
            if placed {
                add(&mut t.placed);
                let len = footprint(&r.desc).map_or(0, |f| f.size);
                ranges.push((data, len));
                at_address.entry(data).or_default().push(bytes);
            }
        }
    }
    let shared = at_address.values().filter(|v| v.len() > 1).fold([0u64, 0u64], |a, v| {
        let mut v = v.clone();
        v.sort_unstable_by(|a, b| b.cmp(a));
        [a[0] + 1, a[1] + v[1..].iter().sum::<u64>()]
    });
    let title: u64 = ranges.iter().map(|r| r.1).sum();
    tally_line(frame, &tallies, title, union_bytes(ranges), shared)
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census(chunk: Option<usize>) -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    walk_textures(chunk, |_, r| {
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    });
    count
}

/// Calls `each` with every title texture alive and its resource, holding the
/// textures' lock for at most `chunk` of them at a time (`None`: for the
/// whole walk, as the memory line did on the presenting thread before). The
/// whole walk of 450-560k textures held the lock 22-146 ms (two play runs on
/// an 8 GB card) while every texture made or freed waited for it. In
/// chunks the counts are of textures alive at slightly different times,
/// which is good enough for a memory line.
#[cfg(all(windows, feature = "diagnostics"))]
fn walk_textures(chunk: Option<usize>, mut each: impl FnMut(usize, &Resource)) {
    use std::ops::Bound::{Excluded, Unbounded};
    let Some(chunk) = chunk.map(|c| c.max(1)) else {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`: the lock is held while `each`
            // runs, and a texture leaves the table before it is freed.
            each(at, unsafe { &*(at as *const Resource) });
        }
        return;
    };
    let mut after: Option<usize> = None;
    loop {
        let all = textures();
        let range = match after {
            None => all.range::<usize, _>(..),
            Some(a) => all.range((Excluded(a), Unbounded)),
        };
        let mut n = 0;
        for &at in range.take(chunk) {
            // SAFETY: as above.
            each(at, unsafe { &*(at as *const Resource) });
            after = Some(at);
            n += 1;
        }
        drop(all);
        if n < chunk {
            break;
        }
        std::thread::yield_now();
    }
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer's own host copies hold in the card's memory, by kind, for
/// the memory line with `XORCIST_CARD_BREAKDOWN=1` (a diagnostics aid).
#[cfg(windows)]
pub(crate) fn breakdown() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(
        "host textures {} ({} MB), aliased targets {} MB, free texture blocks {} MB",
        HOST_TEXTURES[0].load(Relaxed),
        HOST_TEXTURES[1].load(Relaxed) >> 20,
        crate::alias_rt::allocated_bytes() >> 20,
        crate::pool::texture_room() >> 20
    )
}

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    // SAFETY: both queries use the live resource and its own D3D12 device.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if texture.GetDevice(&mut device).is_err() {
            return 0;
        }
        let Some(device) = device else { return 0 };
        let desc = texture.GetDesc();
        device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn resident_view_bytes(&self) -> Option<u64> {
        (self.bytes != 0 && self.flags & 7 == 0 && !self.mapped && self.aliased_rt.is_none() && self.tiled.is_none())
            .then_some(self.bytes)
    }

    #[cfg(test)]
    pub(crate) fn committed_fixture(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> Self {
        Self::new(texture, state)
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            alias_layout: None,
            texture,
            d16_depth_srv: Default::default(),
            state: std::sync::atomic::AtomicU32::new(state),
            mapped: false,
            queue_order: Default::default(),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            aliased_rt: None,
            _overflow_tiles: None,
            cut_saved: 0,
        }
    }

    /// A physical-page aliased transient render target/depth/UAV texture
    /// (`crate::alias_rt`): physical heap bytes are tracked in `alias_rt`, so
    /// individual aliases are counted as 0 bytes in `HOST_TEXTURES[1]`.
    fn new_aliased_rt(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        footprint: crate::alias_rt::AliasFootprint,
        overflow: crate::alias_rt::OverflowLease,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        crate::alias_rt::made(serial, &footprint, || {
            format!(
                "aliased texture {}x{}x{} levels {} format {} flags {:#x}",
                desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, flags
            )
        });
        HostTexture {
            alias_layout: None,
            texture,
            d16_depth_srv: Default::default(),
            state: std::sync::atomic::AtomicU32::new(state),
            mapped: false,
            queue_order: Default::default(),
            bytes: 0,
            filled: false,
            tiled: None,
            base: 0,
            serial,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            aliased_rt: Some(footprint),
            _overflow_tiles: Some(overflow),
            cut_saved: 0,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            alias_layout: None,
            texture,
            d16_depth_srv: Default::default(),
            state: std::sync::atomic::AtomicU32::new(state),
            mapped: false,
            queue_order: Default::default(),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            aliased_rt: None,
            _overflow_tiles: None,
            cut_saved: 0,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if let Some(fp) = &self.aliased_rt {
            crate::alias_rt::dropped(self.serial, fp);
        }
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
        if self.cut_saved > 0 {
            quality::gone(self.cut_saved);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_resource_for_upload(this).ok().flatten()
}

/// As `host_resource`, preserving temporary memory failure for a queued upload.
#[cfg(windows)]
pub(crate) fn host_resource_for_upload<'a>(
    this: This,
) -> Result<Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource>, TextureDeferred> {
    if this.is_null() {
        return Ok(None);
    }
    let Some((host, _)) = hosted_guest(this, true)? else {
        return Ok(None);
    };
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Ok(Some(unsafe { &*std::ptr::from_ref(&host.texture) }))
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A proven sparse selector is consumed by this draw. After releasing idle
/// allocations, make one demand attempt even during the prefetch cooldown.
/// Permanent refusals and continued pressure retain their distinct results.
#[cfg(windows)]
pub(crate) fn sparse_texture_copy(this: This) -> Result<Option<std::sync::Arc<HostTexture>>, TextureDeferred> {
    if this.is_null() {
        return Ok(None);
    }
    hosted_guest(this, true).or_else(|_| {
        crate::host::reclaim_for_required_texture();
        hosted_guest_with_cooldown(this, true, false)
    }).map(|made| made.map(|(texture, _)| texture))
}

/// Guest texture UAVs in the supported subset use one stable host texture.
/// Written textures cannot be resized or evicted as recreatable uploads.
#[cfg(windows)]
pub(crate) fn dedicated_colour_uav(this: This) -> bool {
    let resource = resource(this);
    resource.desc.dimension != BUFFER
        && matches!(resource.backing, Backing::Committed(_))
        && resource.desc.flags & 0x6 == 0x4
}

#[cfg(windows)]
pub(crate) fn committed_barrier_x_colour(this: This) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE_DEFAULT;
    // Exclude RT, depth, DENY_SHADER_RESOURCE, and Gen9 creation flags.
    // This is the aggregate-state path, without guest compression metadata.
    let resource = resource(this);
    dedicated_colour_uav(this) && resource.desc.flags == 4
        && resource.heap.kind == D3D12_HEAP_TYPE_DEFAULT.0 as u32 && resource.heap_flags == 0
}

/// Destination owned by a sealed volatile binding. Detiling a different
/// guest address must never overwrite the title resource's shared copy.
#[cfg(windows)]
pub(crate) fn volatile_texture(this: This, writable: bool) -> Option<std::sync::Arc<HostTexture>> {
    use windows::Win32::Graphics::Direct3D12::*;
    let state = if writable { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }.0 as u32;
    let texture = host_texture(&resource(this).desc, state, std::ptr::null())?;
    Some(std::sync::Arc::new(HostTexture::new(texture, state)))
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
#[allow(dead_code)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false, None).map(|(t, _)| t)
}

/// Temporary native UAV used for an exact byte texture atomic pass. Its
/// size and states use the normal texture allocator and submission tracker.
#[cfg(windows)]
pub(crate) fn widened_byte_texture(list: &crate::host::HostList, original: &HostTexture) -> Option<std::sync::Arc<HostTexture>> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_UINT};
    // SAFETY: the source is retained for this query.
    let native = unsafe { original.texture.GetDesc() };
    if native.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || native.Format != DXGI_FORMAT_R8_UINT
        || native.MipLevels != 1 || native.DepthOrArraySize != 1 || native.SampleDesc.Count != 1
        || native.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    if let Some(texture) = list.take_byte_atomic_scratch([native.Width, u64::from(native.Height)]) {
        return Some(texture);
    }
    let desc = ResourceDesc {
        dimension: native.Dimension.0 as u32, alignment: 0,
        width: native.Width, height: native.Height, depth_or_array_size: 1, mip_levels: 1,
        format: DXGI_FORMAT_R32_UINT.0 as u32, sample_count: 1, sample_quality: 0, layout: 0,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32,
    };
    let state = D3D12_RESOURCE_STATE_COMMON.0 as u32;
    let (texture, _) = crate::host::retry_gpu_allocation("byte texture atomic backing OOM", || {
        try_host_texture(&desc, state, std::ptr::null(), false, None, false)
    }).inspect_err(crate::residency::allocation_error).ok().flatten()?;
    Some(std::sync::Arc::new(HostTexture::new(texture, state)))
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
    alias: Option<(usize, u64)>,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Option<(crate::alias_rt::AliasFootprint, crate::alias_rt::OverflowLease)>)> {
    try_host_texture(desc, state, clear, reserved, alias, false)
        .inspect_err(crate::residency::allocation_error)
        .ok()
        .flatten()
}

#[cfg(windows)]
type TextureAllocation = windows::core::Result<Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    Option<(crate::alias_rt::AliasFootprint, crate::alias_rt::OverflowLease)>,
)>>;

#[cfg(windows)]
fn try_host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
    alias: Option<(usize, u64)>,
    swap: bool,
) -> TextureAllocation {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return Ok(None);
    }
    let Some(host) = crate::host::host() else { return Ok(None) };
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // Gen9 permits uint64 atomics on a two-component colour allocation.
    // Retain one Windows backing for the FLOAT and UINT views of that family.
    if matches!(d.format, 16 | 17) && placed_colour_uav_layout(desc) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // SAFETY: d has Windows layout after stripping the guest-specific fields.
    let display = (swap && !reserved).then(|| unsafe { &*(&raw const d).cast::<D3D12_RESOURCE_DESC>() })
        .and_then(|d| crate::host::present_composition::shared_heap(&host.device, d));
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel). A reserved texture must stay whole so `tiles` can map it.
    if display.is_none()
        && !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Ok(Some((t, None)));
    }
    // Physical-page transient RT/DS/UAV aliasing (`crate::alias_rt`): mirror
    // the title's XMemMapPhysicalPages aliasing onto shared Tier-2 heap tiles.
    // Mode 2: a depth texture shaders also write is aliased only with its
    // twin copies made uses in GPU order (`crate::alias_rt::depth_twins`;
    // `XORCIST_ALIAS_DEPTH_TWINS=0` refuses it: its twin was copied into it
    // when a list closed, after passes the list recorded later may have
    // taken its tiles).
    let depth_twin = desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0;
    let twin_refused = depth_twin && crate::alias_rt::strict() && !crate::alias_rt::depth_twins();
    if twin_refused && alias.is_some() && !fills(desc) && !reserved {
        crate::alias_rt::refuse(crate::alias_rt::Refusal::DepthTwin, alias.map_or(0, |a| a.1));
    }
    if display.is_none()
        && !reserved
        && !fills(desc)
        && !twin_refused
        && let Some((addr, xbox_bytes)) = alias
    {
        let initial_state = D3D12_RESOURCE_STATES(
            crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
        );
        // SAFETY: `d` has PC layout matching `D3D12_RESOURCE_DESC`; `clear_value` matches `D3D12_CLEAR_VALUE`.
        let d3d_desc = unsafe { &*(&raw const d).cast::<D3D12_RESOURCE_DESC>() };
        let d3d_clear = clear_value
            .as_ref()
            .map(|v| unsafe { &*std::ptr::from_ref(v).cast::<D3D12_CLEAR_VALUE>() });
        if let Some((t, fp, overflow)) =
            crate::alias_rt::try_create(host, d3d_desc, initial_state, d3d_clear, addr, xbox_bytes)
        {
            crate::host::name(&t, || {
                format!("aliased RT {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
            });
            return Ok(Some((t, Some((fp, overflow)))));
        }
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // Never without zeros: unordered access (`XORCIST_NOT_ZEROED`).
        let level = if fills(desc) {
            1
        } else if desc.flags & UNORDERED == 0 {
            2
        } else {
            0
        };
        let create = |heap: &D3D12_HEAP_PROPERTIES, flags, texture: &mut Option<ID3D12Resource>| {
            // SAFETY: both descriptions have the host layout and the out pointer is ours.
            unsafe { host.device.CreateCommittedResource(
                heap,
                flags,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                texture,
            ) }
        };
        match display {
            Some((properties, flags)) => create(&properties, flags, &mut texture),
            None => create(&heap, crate::host::fresh(level), &mut texture),
        }
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
        return Err(e);
    }
    if display.is_none()
        && !reserved
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident_soon(&host.device, t, true)
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        return Err(e);
    }
    if let Some(t) = &texture {
        if !reserved && crate::cardledger::on() {
            // (A reserved texture has no memory of its own: its tiles are
            // counted with the heaps they come from.)
            let kind = if d.flags & DEPTH != 0 {
                crate::cardledger::Kind::DepthTarget
            } else if d.flags & TARGET != 0 {
                crate::cardledger::Kind::RenderTarget
            } else if d.flags & UNORDERED != 0 {
                crate::cardledger::Kind::UavTexture
            } else {
                crate::cardledger::Kind::TextureCommitted
            };
            crate::cardledger::made(&host.device, t, kind);
        }
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
        if !reserved && d.flags & (TARGET | DEPTH | UNORDERED) != 0 {
            crate::host::hot(&host.device, t);
        }
    }
    Ok(texture.map(|t| (t, None)))
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    let data = r.data();
    (r.desc.dimension != BUFFER && !data.is_null()).then_some((data.cast_const(), r.desc))
}

#[cfg(windows)]
pub(crate) fn mapped_texture<'a>(this: This) -> Option<(&'a crate::gpu_va::GpuRead, &'a texture::Layout)> {
    let plane = mapped_texture_planes(this)?.first()?;
    Some((&plane.source, &plane.layout))
}

#[cfg(windows)]
pub(crate) fn mapped_texture_planes<'a>(this: This) -> Option<&'a std::sync::Arc<[MappedTexturePlane]>> {
    if this.is_null() {
        return None;
    }
    match &resource(this).backing {
        Backing::MappedTexture { planes, .. } => Some(planes),
        _ => None,
    }
}

#[cfg(windows)]
pub(crate) fn mapped_htile(this: This) -> bool {
    !this.is_null() && matches!(&resource(this).backing, Backing::MappedTexture { physical_htile: true, .. })
}

#[cfg(windows)]
pub(crate) fn texture_compatible_htile(this: This) -> bool {
    let desc = resource(this).desc;
    const FORCE_TEXTURE_COMPATIBILITY: u32 = 0x0080_0000;
    (matches!(desc.format, 19 | 20) || depth_only_htile_clear_profile(this))
        && desc.sample_count == 1 && desc.flags & FORCE_TEXTURE_COMPATIBILITY != 0
}

#[cfg(windows)]
pub(crate) fn depth_only_htile_clear_profile(this: This) -> bool {
    let desc = resource(this).desc;
    // On Series X, DevPC records the same full D16 clear for the
    // texture-compatible profile with or without DENY_DEPTH_EXPCLEAR.
    let series_x_d16_tc = matches!(desc.format, 53 | 55) && desc.flags == 0x0080_0002
        && crate::console::current() == crate::console::Console::SeriesX && !crate::list::thin::on();
    (series_x_d16_tc || matches!(desc.format, 39 | 40 | 53 | 55) && matches!(desc.flags, 2 | 0x0180_0002))
        && desc.sample_count == 1 && desc.mip_levels == 1 && desc.depth_or_array_size == 1
}

#[cfg(windows)]
pub(crate) fn physical_htile_backing(this: This) -> Option<crate::gpu_va::GpuRead> {
    if !mapped_htile(this) {
        return None;
    }
    let target = mapped_texture_planes(this)?.first()?.source.target.clone();
    Some(crate::gpu_va::GpuRead { bytes: target.size(), target, offset: 0 })
}

/// DevPC Gen9 emits the same two cache scopes for this non-TC D16
/// UNDEFINED-to-SRV barrier with and without DISCARD. The reverse barrier
/// emits cache ordering only. Neither scope produces guest metadata.
#[cfg(windows)]
pub(crate) fn htile_srv_barrier_preserves_backing(this: This) -> bool {
    let desc = resource(this).desc;
    let extent = (desc.width, desc.height);
    let direct_series_x = crate::console::current() == crate::console::Console::SeriesX && !crate::list::thin::on();
    desc.format == 53 && desc.flags == 0x0100_0002
        && (extent == (1280, 720) || direct_series_x && extent == (2560, 1440))
        && desc.sample_count == 1 && desc.mip_levels == 1 && desc.depth_or_array_size == 1
        && physical_htile_backing(this).is_some_and(|backing| backing.target.is_section_texture())
}

#[cfg(windows)]
pub(crate) fn report_physical_htile(this: This) {
    let desc = resource(this).desc;
    let backing = physical_htile_backing(this);
    tracing::error!(
        address = format_args!("{:#x}", gpu_address(this)),
        ?desc,
        neutral_profile = htile_neutral_scope_profile(this),
        precision = ?physical_htile_precision(this),
        metadata_bytes = ?texture_layout(&desc).and_then(|layout| layout.htile).map(|htile| htile.size),
        backing_bytes = ?backing.as_ref().map(|read| read.bytes),
        section_backing = backing.as_ref().is_some_and(|read| read.target.is_section_texture()),
        private_backing = backing.as_ref().is_some_and(|read| read.target.private_shadow().is_some()),
        "physical HTile barrier profile refused"
    );
    #[cfg(feature = "diagnostics")]
    if let Some(host) = crate::host::made_host() {
        host.report_depth_authorities(gpu_address(this), backing.as_ref(), made_copy(this).as_ref());
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn depth_ledger_address() -> Option<u64> {
    static ADDRESS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *ADDRESS.get_or_init(|| {
        let value = std::env::var("XORCIST_DEPTH_LEDGER_ADDRESS").ok()?;
        u64::from_str_radix(value.trim_start_matches("0x"), 16).ok()
    })
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn depth_ledger_watched(address: u64, bytes: u64) -> bool {
    depth_ledger_address().is_some_and(|watch| address <= watch && watch - address < bytes)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn trace_depth_view(this: This, handle: u64, kind: &str) {
    if depth_ledger_address().is_none() || !is_resource(this) { return }
    let Backing::MappedTexture { address: Some(address), physical_htile: true, .. } = resource(this).backing else { return };
    if depth_ledger_watched(address, 1) {
        tracing::info!(target: "xorcist_gpu::depth_ledger", address, ?this, handle, kind, "depth view recorded");
    }
}

#[cfg(windows)]
pub(crate) fn stencil_fast_clear_range(this: This) -> Option<crate::gpu_va::GpuRead> {
    let desc = resource(this).desc;
    // The full 4-bit VRS RMW is verified for texture-compatible D32S8
    // with expanded depth clears forbidden and stencil compression enabled.
    const VERIFIED_FLAGS: u32 = 0x0180_0002;
    if desc.flags != VERIFIED_FLAGS || !matches!(desc.format, 19 | 20) || !texture_compatible_htile(this)
        || desc.mip_levels != 1 || desc.depth_or_array_size != 1
    {
        return None;
    }
    let mut range = physical_htile_backing(this)?;
    range.bytes = texture_layout(&desc)?.htile?.size;
    range.target.is_section_texture().then_some(range)
}

#[cfg(windows)]
pub(crate) fn full_depth_stencil_clear_profile(this: This) -> bool {
    let desc = resource(this).desc;
    matches!(desc.format, 19 | 20 | 118) && matches!(desc.flags, 2 | 0x0180_0002 | 0x0480_0002)
        && desc.sample_count == 1 && desc.mip_levels == 1 && desc.depth_or_array_size == 1
}

#[cfg(windows)]
pub(crate) fn physical_fast_clear_range(this: This) -> Option<crate::gpu_va::GpuRead> {
    if !full_depth_stencil_clear_profile(this) && !depth_only_htile_clear_profile(this) {
        return None;
    }
    let mut range = physical_htile_backing(this)?;
    range.bytes = texture_layout(&resource(this).desc)?.htile?.size;
    (range.target.is_section_texture() || range.target.private_shadow().is_some()).then_some(range)
}

/// A texture-compatible one-subresource D16S8 placement has a separate
/// 16-bit UNORM plane and an 8-bit stencil plane. Every sample bit pattern
/// can be represented in Expanded after the previous contents are discarded.
#[cfg(windows)]
pub(crate) fn d16s8_htile(this: This) -> bool {
    resource(this).desc.format == 118
}

#[cfg(windows)]
pub(crate) fn d16s8_without_htile(this: This) -> bool {
    d16s8_htile(this) && resource(this).desc.flags & texture::DENY_DEPTH_STENCIL_HTILE != 0
}

#[cfg(windows)]
pub(crate) fn exact_physical_d16_srv(this: This, view: Option<&[u32; 10]>) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_TEXTURE2D;
    view.is_some_and(|view| view[0] == 119 && view[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32
        && view[4] == 0 && matches!(view[5], 1 | u32::MAX) && view[6] == 0)
        && mapped_htile(this) && d16s8_htile(this)
}

#[cfg(windows)]
pub(crate) fn physical_d16_depth_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_TYPELESS;
    if !mapped_htile(this) || !d16s8_htile(this) { return None }
    let desc = resource(this).desc;
    if desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32 || desc.sample_count != 1
        || desc.depth_or_array_size != 1 || desc.mip_levels != 1
    {
        return None;
    }
    // The DSV generation owns the shader representation. A later guest
    // resource over the same physical pages starts with its own generation.
    let dsv = host_copy(this)?;
    let mut slot = dsv.d16_depth_srv.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        let desc = ResourceDesc { format: DXGI_FORMAT_R16_TYPELESS.0 as u32, alignment: 0, layout: 0,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32, ..desc };
        let state = D3D12_RESOURCE_STATE_COMMON.0 as u32;
        let texture = host_texture(&desc, state, std::ptr::null())?;
        let mut copy = HostTexture::new(texture, state);
        copy.mapped = true;
        *slot = Some(std::sync::Arc::new(copy));
    }
    slot.clone()
}

#[cfg(windows)]
pub(crate) fn htile_neutral_scope_profile(this: This) -> bool {
    let desc = resource(this).desc;
    match desc.flags {
        0x0180_0002 => full_depth_stencil_clear_profile(this) || depth_only_htile_clear_profile(this),
        0x0480_0002 => matches!(desc.format, 19 | 20) && full_depth_stencil_clear_profile(this),
        _ => false,
    }
}

#[cfg(windows)]
pub(crate) fn physical_depth_copy_source_profile(this: This) -> bool {
    let desc = resource(this).desc;
    crate::console::current() == crate::console::Console::SeriesX && !crate::list::thin::on()
        && matches!(desc.format, 19 | 20) && desc.flags == 0x0480_0002
        && desc.sample_count == 1 && desc.mip_levels == 1 && desc.depth_or_array_size == 1
        && physical_htile_backing(this).is_some_and(|backing| backing.target.private_shadow().is_some())
}

#[cfg(windows)]
pub(crate) fn physical_depth_copy_target(dst: This, src: This) -> bool {
    if dst.is_null() || src.is_null() {
        return false;
    }
    let dest = resource(dst).desc;
    let source = resource(src).desc;
    dest.dimension == 3 && dest.format == 39 && dest.flags == 0x8030_0002 && dest.layout == 0
        && dest.sample_count == 1 && dest.sample_quality == 0 && dest.mip_levels == 1 && dest.depth_or_array_size == 1
        && (dest.width, dest.height) == (source.width, source.height)
}

#[cfg(windows)]
pub(crate) struct HtileActivation {
    pub metadata: crate::gpu_va::GpuRead,
    pub precision: xorcist_formats::htile::ZRangePrecision,
    pub stencil: bool,
    pub float_depth: bool,
}

#[cfg(windows)]
pub(crate) fn physical_htile_precision(this: This) -> Option<xorcist_formats::htile::ZRangePrecision> {
    if !htile_neutral_scope_profile(this) {
        return None;
    }
    htile_zrange_precision(this)
}

#[cfg(windows)]
pub(crate) fn physical_htile_draw_precision(this: This) -> Option<xorcist_formats::htile::ZRangePrecision> {
    let desc = resource(this).desc;
    if matches!(desc.format, 53 | 55) && depth_only_htile_clear_profile(this) {
        // D16 uses the ranged depth fields even without texture compatibility.
        // The Draw planner still requires a producer for the native samples.
        return htile_zrange_precision(this);
    }
    physical_htile_precision(this)
}

#[cfg(windows)]
fn htile_zrange_precision(this: This) -> Option<xorcist_formats::htile::ZRangePrecision> {
    use xorcist_formats::htile::ZRangePrecision;
    // The DevPC DSV selects zBase's endpoint from the descriptor's
    // optimization. This is solely an encoding choice for the Hi-Z bounds.
    let optimization = resource(this).host.clear.map(|value| f32::from_bits(value[1]));
    if optimization.is_some_and(|depth| !(0.0..=1.0).contains(&depth)) {
        return None;
    }
    Some(if optimization.is_none_or(|depth| depth > 0.5) { ZRangePrecision::MaxBase } else { ZRangePrecision::MinBase })
}

#[cfg(windows)]
pub(crate) fn htile_discard(this: This) -> Option<HtileActivation> {
    let desc = resource(this).desc;
    let float_depth = matches!(desc.format, 19 | 20 | 39 | 40);
    let stencil = matches!(desc.format, 19 | 20 | 118);
    let precision = physical_htile_precision(this)?;
    let mut range = physical_htile_backing(this)?;
    range.bytes = texture_layout(&desc)?.htile?.size;
    (range.target.is_section_texture() || range.target.private_shadow().is_some())
        .then_some(HtileActivation { metadata: range, precision, stencil, float_depth })
}

#[cfg(windows)]
pub(crate) fn htile_active_spans(this: This) -> Option<std::sync::Arc<[std::ops::Range<u64>]>> {
    let desc = resource(this).desc;
    let layout = texture_layout(&desc)?.htile?;
    let width = u32::try_from(desc.width).ok()?;
    let mut words = Vec::new();
    words.try_reserve_exact(width.div_ceil(8) as usize * desc.height.div_ceil(8) as usize).ok()?;
    for y in (0..desc.height).step_by(8) {
        for x in (0..width).step_by(8) {
            words.push(layout.word_offset(x, y, 0)?);
        }
    }
    words.sort_unstable();
    let mut spans: Vec<std::ops::Range<u64>> = Vec::new();
    for offset in words {
        if !offset.is_multiple_of(4) || offset + 4 > layout.size {
            return None;
        }
        if let Some(last) = spans.last_mut() {
            if offset < last.end {
                return None;
            }
            if offset == last.end {
                last.end += 4;
                continue;
            }
        }
        spans.push(offset..offset + 4);
    }
    Some(spans.into())
}

/// Observes the CPU view at a rejected access without synchronizing the GPU.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn log_physical_htile_cpu_modes(this: This) {
    let desc = resource(this).desc;
    let Some(layout) = texture_layout(&desc).and_then(|texture| texture.htile) else { return };
    let address = gpu_address(this);
    let Ok(bytes) = usize::try_from(layout.size) else { return };
    let mut image = Vec::new();
    if image.try_reserve_exact(bytes).is_err() {
        return;
    }
    image.resize(bytes, 0);
    if !crate::host::read_into(address as *const u8, &mut image) {
        tracing::debug!(address = format_args!("{address:#x}"), "physical HTile CPU view is unreadable");
        return;
    }
    let mut z_masks = [0u64; 16];
    for slice in 0..u32::from(desc.depth_or_array_size) {
        for y in (0..desc.height).step_by(8) {
            for x in (0..desc.width as u32).step_by(8) {
                if let Some(offset) = layout.word_offset(x, y, slice)
                    && let Some(&first) = image.get(offset as usize)
                {
                    z_masks[usize::from(first & 15)] += 1;
                }
            }
        }
    }
    let backing = physical_htile_backing(this);
    let current = backing.as_ref().map(|range| {
        let (_, spans) = crate::gpu_va::private_xmem_snapshot(range.target.address(), range.bytes);
        spans
    });
    let shadow_write_pending = backing.as_ref().and_then(|range| range.target.private_shadow())
        .map(|shadow| {
            let (start, size) = shadow.span();
            shadow.writes_pending_in(start as usize, (start + size) as usize)
        });
    tracing::debug!(address = format_args!("{address:#x}"), ?z_masks, ?current, ?shadow_write_pending,
        "physical HTile zMask counts in the CPU view");
}

#[cfg(windows)]
pub(crate) fn mapped_msaa_depth(this: This) -> bool {
    mapped_texture_planes(this).is_some_and(|planes| planes[0].layout.desc.samples > 1)
}

#[cfg(windows)]
pub(crate) fn mapped_colour_uav(this: This) -> bool {
    mapped_texture_planes(this).is_some() && resource(this).desc.flags & 6 == 4
}

#[cfg(windows)]
pub(crate) fn mapped_colour_rt(this: This) -> bool {
    mapped_texture_planes(this).is_some() && resource(this).desc.flags & 1 != 0
}

#[cfg(windows)]
pub(crate) fn mapped_colour_format_is(this: This, format: u32) -> bool {
    mapped_colour_uav(this) && resource(this).desc.format == format
}

#[cfg(windows)]
fn mapped_colour_uav_format(format: u32) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    mapped_colour_format_supported(format, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
}

#[cfg(windows)]
fn mapped_colour_format_supported(
    format: u32,
    required1: windows::Win32::Graphics::Direct3D12::D3D12_FORMAT_SUPPORT1,
    required2: windows::Win32::Graphics::Direct3D12::D3D12_FORMAT_SUPPORT2,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    if DEPTH_FORMATS.iter().any(|&(depth, _)| depth == format)
        || texture::format(format).is_none_or(|f| f.block != 1 || f.stencil)
        || pc_format(format) != format || target_format(format) != format || family(format + 1) == format
    {
        return false;
    }
    let Some(host) = crate::host::host() else { return false };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32), ..Default::default()
    };
    // SAFETY: the query writes to the feature structure of the specified size.
    unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(),
        size_of_val(&support) as u32) }.is_ok()
        && support.Support1.contains(required1) && support.Support2.contains(required2)
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

#[cfg(windows)]
pub(crate) fn owns_committed_backing(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Committed(_))
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_guest_backing(this: This) -> (&'static str, u32, u32, u64) {
    let resource = resource(this);
    let (kind, offset) = match resource.backing {
        Backing::Committed(_) => ("committed", 0),
        Backing::PrivateDepth => ("private depth", 0),
        Backing::Placed { offset, .. } => ("heap placement", offset),
        Backing::Address(_) => ("guest address", 0),
        Backing::GpuVa(_) => ("GPU VA", 0),
        Backing::MappedTexture { .. } => ("mapped texture", 0),
    };
    (kind, resource.heap.kind, resource.heap_flags, offset)
}

#[cfg(windows)]
pub(crate) fn title_texture_placement(this: This) -> Option<(u64, u64)> {
    if this.is_null() { return None }
    let resource = resource(this);
    let Backing::Address(address) = resource.backing else { return None };
    let layout = texture_layout(&resource.desc)?;
    let footprint = layout_footprint(&resource.desc, &layout)?;
    Some((address as u64, footprint.size))
}

/// Physical span sampled by a single-slice placed Texture2D SRV. A streamed
/// texture can share its virtual allocation with another resource after the
/// last visible mip. The view and its packed tail define the alias check.
#[cfg(windows)]
pub(crate) fn sparse_texture_srv_extent(this: This, words: &[u32; 10]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_TEXTURE2D;
    let whole = title_texture_placement(this)?;
    let d = &resource(this).desc;
    if words[1] != D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 || words[6] != 0 || f32::from_bits(words[7]) != 0.0
        || d.depth_or_array_size != 1 || d.sample_count != 1 || d.flags & (7 | 0x0040_0000) != 0
    {
        return Some(whole);
    }
    let (layout, address, _) = title_texture(this)?;
    let (start, bytes) = texture2d_srv_span(&layout, words[4], words[5])?;
    Some((u64::try_from(address).ok()?.checked_add(start)?, bytes))
}

#[cfg(windows)]
fn placed_colour_sample_bytes(d: &ResourceDesc) -> Option<u64> {
    // XG_XS 261000 resolves default-layout uncompressed colour targets to
    // 64KB_R_X on both consoles, with or without ALLOW_UNORDERED_ACCESS.
    let default_rtv = d.layout == 0 && matches!(d.flags, 0x0030_0001 | 0x0030_0005);
    let explicit_uav = d.flags == 0x0030_0004 && d.layout == 0x102;
    if d.dimension != 3 || d.depth_or_array_size != 1 || d.sample_count != 1 || d.sample_quality != 0
        || !(default_rtv || explicit_uav)
        || !texture::format(d.format).is_some_and(|format| format.block == 1 && !format.stencil)
    {
        return None;
    }
    let layout = texture_layout(d)?;
    let [plane] = layout.planes.as_slice() else { return None };
    if layout.htile.is_some() || layout.dcc.is_some() || plane.offset != 0 || plane.stencil {
        return None;
    }
    Some(layout_footprint(d, &layout)?.size)
}

/// A guarded read of an original colour target retains the full placement.
/// The verified Gen9 single-slice colour RTV layouts and uncompressed
/// 256B_D UAV layout use the same ownership proof for every mip.
#[cfg(windows)]
pub(crate) fn sparse_colour_target_srv_extent(this: This, words: &[u32; 10], copy: &HostTexture) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let resource = resource(this);
    let desc = &resource.desc;
    let sample_only = desc.layout == 0 && desc.flags == 0x0030_0005;
    let flat = words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 && words[6] == 0
        && f32::from_bits(words[7]) == 0.0;
    let single_slice_uav = desc.flags == 0x0030_0004
        && words[1] == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32
        && words[6..9] == [0, 1, 0] && f32::from_bits(words[9]) == 0.0;
    let mips = mip_count(desc).checked_sub(words[4])?;
    if words[0] != desc.format || !(flat || single_slice_uav)
        || mips == 0 || words[5] == 0 || words[5] != u32::MAX && words[5] > mips
    {
        return None;
    }
    match &resource.backing {
        Backing::Committed(memory) if resource.committed_swap_resource()
            && desc.format == DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32
            && (placed_colour_uav_layout(desc) || sample_only && single_texture2d_subresource(desc)) =>
        {
            let layout = texture_layout(desc)?;
            if layout.dcc.is_some() == sample_only { return None }
            let size = layout_footprint(desc, &layout)?.size;
            (size <= memory.layout.size() as u64).then(|| (memory.address(), size))
        }
        Backing::Address(address) => {
            let bytes = placed_colour_sample_bytes(desc)?;
            // SAFETY: the retained original Windows texture is live.
            let native = unsafe { copy.texture.GetDesc() };
            if native.Format.0 as u32 != desc.format
                || family(desc.format) == desc.format && family(desc.format + 1) == desc.format
                || u32::from(native.MipLevels) != mip_count(desc) || copy.base != 0 || copy.tiled.is_some()
            {
                return None;
            }
            Some((*address as u64, bytes))
        }
        _ => None,
    }
}

/// Gen9 depth textures with compression and HTile disabled own only sample
/// storage. A matching SRV reads the ordinary native DSV backing,
/// including writes published by the single-plane depth twin.
#[cfg(windows)]
pub(crate) fn sparse_placed_depth_extent(this: This, words: &[u32; 10], flat: bool) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM};
    const DEPTH_AND_UNORDERED_WITHOUT_COMPRESSION: u32 = 0x8030_0006;
    let d = &resource(this).desc;
    let mips = mip_count(d);
    let view_matches = match words[1] {
        dim if dim == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 => d.depth_or_array_size == 1 && words[6] == 0,
        // A Windows Texture2D SRV of an array addresses only slice zero.
        // Preserve the guest view's range when lowering its dimension.
        dim if dim == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32 && flat =>
            d.depth_or_array_size != 0 && words[6..9] == [0, 1, 0],
        dim if dim == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32 =>
            words[7] != 0 && words[6].checked_add(words[7])? <= u32::from(d.depth_or_array_size) && words[8] == 0,
        _ => false,
    };
    if d.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32 || d.sample_count != 1 || d.sample_quality != 0
        || d.format != DXGI_FORMAT_R16_TYPELESS.0 as u32 || d.flags != DEPTH_AND_UNORDERED_WITHOUT_COMPRESSION
        || words[0] != DXGI_FORMAT_R16_UNORM.0 as u32 || !view_matches
        || words[4] >= mips || words[5] == 0 || (words[5] != u32::MAX && words[5] > mips - words[4])
    {
        return None;
    }
    title_texture_placement(this)
}

#[cfg(all(windows, test))]
#[test]
fn sparse_colour_target_retains_the_complete_gen9_sample_range() {
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array_size: 1,
        mip_levels: 6, format: 57, sample_count: 1, sample_quality: 0, layout: 0x102, flags: 0x0030_0004,
    };
    assert_eq!(placed_colour_sample_bytes(&desc), Some(174_848));
    assert_eq!(placed_colour_sample_bytes(&ResourceDesc { flags: 4, ..desc }), None);
    let unorm = ResourceDesc { width: 32, mip_levels: 1, format: 61, ..desc };
    assert_eq!(placed_colour_sample_bytes(&unorm), Some(8192));
    let float = ResourceDesc { width: 1280, height: 720, format: 41, ..unorm };
    assert_eq!(placed_colour_sample_bytes(&float), Some(3_686_400));
    let packed = ResourceDesc { width: 640, height: 360, mip_levels: 5, format: 26, ..desc };
    assert_eq!(placed_colour_sample_bytes(&packed), Some(1_237_760));
    assert_eq!(placed_colour_sample_bytes(&ResourceDesc { flags: 0xc00005, layout: 0, ..packed }), None);
    assert_eq!(placed_colour_sample_bytes(&ResourceDesc { depth_or_array_size: 2, ..packed }), None);
    let fp16 = ResourceDesc { mip_levels: 1, format: 10, layout: 0, flags: 0x0030_0001, ..desc };
    assert_eq!(placed_colour_sample_bytes(&fp16), Some(524_288));
    let mipped = ResourceDesc { width: 300, height: 200, mip_levels: 3, flags: 0x0030_0005, ..fp16 };
    assert_eq!(placed_colour_sample_bytes(&mipped), Some(1_114_112));
}

#[cfg(all(windows, test))]
#[test]
fn sparse_depth_srv_requires_a_matching_view_of_samples_without_metadata() {
    let bytes = 3_145_728;
    let memory = vec![0u8; bytes + 65_536];
    let address = (memory.as_ptr() as u64).next_multiple_of(65_536);
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 512, height: 512, depth_or_array_size: 6,
        mip_levels: 1, format: 53, sample_count: 1, sample_quality: 0, layout: 0, flags: 0x8030_0006,
    };
    let extent = |desc, view: [u32; 10], flat| {
        let mut guest = std::ptr::null();
        assert_eq!(create_at_address(std::ptr::null(), address, &desc, 0, std::ptr::null(),
            &PAGEABLE_IIDS[0], &mut guest), S_OK);
        let resource = Held(guest);
        sparse_placed_depth_extent(resource.get(), &view, flat)
    };
    let mut view = [56, 5, 5768, 0, 0, 1, 0, 6, 0, 0];
    assert_eq!(extent(desc, view, false), Some((address, bytes as u64)));
    assert_eq!(extent(desc, view, true), None);
    assert_eq!(extent(ResourceDesc { flags: 0x8030_0002, ..desc }, view, false), None);
    view[6] = 1;
    assert_eq!(extent(desc, view, false), None);
    view[7] = 5;
    assert_eq!(extent(desc, view, false), Some((address, bytes as u64)));
    let three = ResourceDesc { width: 256, height: 256, depth_or_array_size: 3, ..desc };
    view[7] = 1;
    assert_eq!(extent(three, view, true), None);
    view[6] = 0;
    assert_eq!(extent(three, view, true), Some((address, 393_216)));
    view = [56, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    assert_eq!(extent(desc, view, true), None);
    let flat = ResourceDesc { width: 768, height: 768, depth_or_array_size: 1, ..desc };
    assert_eq!(extent(flat, view, true), Some((address, 1_179_648)));
}

#[cfg(windows)]
fn texture2d_srv_span(layout: &xorcist_formats::texture::Layout, first: u32, levels: u32) -> Option<(u64, u64)> {
    let end = if levels == u32::MAX { layout.desc.mips } else { first.checked_add(levels)? };
    if first >= end || end > layout.desc.mips {
        return None;
    }
    // A selected tail mip can use any bytes in its physical tail block.
    // Non-tail mips are in descending mip order in a one-slice layout.
    let last = layout.mips.get(usize::try_from(end - 1).ok()?)?;
    let start = if last.tail.is_some() { 0 } else { last.offset };
    let stop = layout.bytes_from(first);
    let bytes = stop.checked_sub(start)?;
    (bytes != 0).then_some((start, bytes))
}

#[cfg(all(windows, test))]
#[test]
fn placed_bc7_srv_uses_the_xg_visible_mip_blocks() {
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 1024, height: 1024,
        depth_or_array_size: 1, mip_levels: 9, format: 98, sample_count: 1,
        sample_quality: 0, layout: 0x10a, flags: 0x0030_0000,
    };
    let texture = texture_layout(&desc).expect("BC7 layout");
    let layout = &texture.planes[0].layout;
    // Stock XG_XS 261000 reports these blocks on Series S and Series X.
    assert_eq!(texture2d_srv_span(layout, 1, 8), Some((0, 393_216)));
    assert_eq!(texture2d_srv_span(layout, 0, 1), Some((393_216, 1_048_576)));
    assert_eq!(texture2d_srv_span(layout, 8, 2), None);
}

/// Only known footprints may prove a texture disjoint from a widened UAV.
#[cfg(windows)]
pub(crate) fn checked_texture_alias_extent(this: This) -> Option<(u64, u64)> {
    if this.is_null() { return None }
    let resource = resource(this);
    let Backing::Address(address) = resource.backing else { return None };
    let layout = texture_layout(&resource.desc)?;
    if resource.desc.flags & texture::ALLOW_DCC != 0 && layout.dcc.is_none() { return None }
    Some((address as u64, layout_footprint(&resource.desc, &layout)?.size))
}

#[cfg(windows)]
pub(crate) fn checked_placed_texture_alias_extent(unordered: bool, desc: &[u32; 14], words: &[u32; 16]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2D};
    // SAFETY: the words are a descriptor with the ResourceDesc layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let layout = texture_layout(&d)?;
    if d.flags & texture::ALLOW_DCC != 0 && layout.dcc.is_none() { return None }
    let address = u64::from(words[10]) | u64::from(words[11]) << 32;
    // Gen9 XG_XS places the largest mip last for this single-plane layout.
    // A placed read-only view only accesses the retained mip blocks and can
    // share its reservation with another resource outside that span.
    if !unordered && words[0] == d.format && words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32
        && words[6] == 0 && f32::from_bits(words[7]) == 0.0 && d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
        && d.depth_or_array_size == 1 && d.sample_count == 1 && d.flags & (7 | texture::ALLOW_DCC) == 0
        && let [plane] = layout.planes.as_slice()
    {
        let (offset, bytes) = texture2d_srv_span(&plane.layout, words[4], words[5])?;
        return Some((address.checked_add(plane.offset)?.checked_add(offset)?, bytes));
    }
    Some((address, layout_footprint(&d, &layout)?.size))
}

#[cfg(all(windows, test))]
#[test]
fn raw_placed_bc1_srv_isolated_by_visible_mips() {
    let desc = [3, 0, 0, 0, 512, 0, 256, 0x7_0001, 71, 1, 0, 0x105, 0x30_0000, 0];
    let mut view = [71, 4, 5768, 0, 1, 6, 0, 0, 0, 0, 0x4000, 8, 0, 0, 0, 3];
    let base = 0x8_0000_4000;
    assert_eq!(checked_placed_texture_alias_extent(false, &desc, &view), Some((base, 24_576)));
    view[4] = 0;
    view[5] = 1;
    assert_eq!(checked_placed_texture_alias_extent(false, &desc, &view), Some((base + 24_576, 65_536)));
    view[5] = 8;
    assert_eq!(checked_placed_texture_alias_extent(false, &desc, &view), None);
    view[5] = u32::MAX;
    assert_eq!(checked_placed_texture_alias_extent(false, &desc, &view), Some((base, 90_112)));
    assert_eq!(checked_placed_texture_alias_extent(true, &desc, &view), Some((base, 90_112)));
}

/// Extent to protect when a typed UAV reuses an ordinary native texture.
/// The Gen9 default R_X layout for this class has a DCC plane following the
/// samples. Include its allocation pages in the alias check.
#[cfg(windows)]
pub(crate) fn placed_colour_uav_extent(this: This) -> Option<(u64, u64)> {
    if this.is_null() { return None }
    let resource = resource(this);
    let Backing::Address(address) = resource.backing else { return None };
    let d = &resource.desc;
    let layout = texture_layout(d)?;
    // The Gen9 256B_D R32_UINT UAV with compression data denied has one
    // data plane. XG_XS agrees with the ordinary layout on both consoles.
    const DENY_COMPRESSION_DATA: u32 = 0x0030_0000;
    const ALLOW_UNORDERED_ACCESS: u32 = 4;
    const SWIZZLE_256B_D: u32 = 0x102;
    let samples_only = d.format == 42 && d.layout == SWIZZLE_256B_D
        && d.flags == DENY_COMPRESSION_DATA | ALLOW_UNORDERED_ACCESS && single_texture2d_subresource(d);
    if !samples_only && !(placed_colour_uav_layout(d) && layout.dcc.is_some()) {
        return None;
    }
    Some((address as u64, layout_footprint(d, &layout)?.size))
}

#[cfg(windows)]
fn placed_colour_uav_layout(d: &ResourceDesc) -> bool {
    const COLOUR_UAV: u32 = 1 | 4;
    const TEXTURE_COMPATIBLE: u32 = 0x0080_0000;
    d.flags == COLOUR_UAV | texture::ALLOW_DCC | TEXTURE_COMPATIBLE && d.layout == 0 && single_texture2d_subresource(d)
}

#[cfg(windows)]
fn single_texture2d_subresource(d: &ResourceDesc) -> bool {
    d.dimension == 3 && d.sample_count == 1 && d.sample_quality == 0 && d.mip_levels == 1 && d.depth_or_array_size == 1
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    let data = r.data();
    (r.desc.dimension == BUFFER && !data.is_null()).then_some((data, r.desc.width))
}

#[cfg(windows)]
pub(crate) fn native_gpu_buffer<'a>(this: This) -> Option<(&'a std::sync::Arc<crate::gpu_va::Region>, u64)> {
    if this.is_null() {
        return None;
    }
    let resource = resource(this);
    let Backing::GpuVa(ref region) = resource.backing else { return None };
    Some((region, resource.desc.width))
}

#[cfg(windows)]
pub(crate) fn buffer_size(this: This) -> Option<u64> {
    if this.is_null() { return None; }
    let desc = &resource(this).desc;
    (desc.dimension == BUFFER).then_some(desc.width)
}

#[cfg(windows)]
pub(crate) fn is_buffer(this: This) -> bool {
    buffer_size(this).is_some()
}

// Keep the nonblocking remap guard through detachment, but not through staging cleanup.
#[cfg(windows)]
fn take_if_unmapped<T>(at: usize, len: usize, slot: &mut Option<T>) -> Option<T> {
    if at == 0 || len == 0 || at.checked_add(len).is_none() {
        return None;
    }
    let reading = crate::watch::title_memory_reading_of_now(at, len)?;
    if !crate::texture::wholly_unmapped(at, len, &reading) {
        return None;
    }
    slot.take()
}

impl Resource {
    /// The guest can still present this exact allocation after a long idle spell.
    #[cfg(windows)]
    fn committed_swap_resource(&self) -> bool {
        matches!(&self.backing, Backing::Committed(_))
            && self.heap.kind == windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE_DEFAULT.0 as u32
            && self.heap_flags & ALLOW_DISPLAY != 0
    }

    #[cfg(windows)]
    fn take_unmapped_host(&self, made: &mut Option<Made>) -> Option<Made> {
        let Backing::Address(address) = self.backing else { return None };
        let size = usize::try_from(layout_footprint(&self.desc, &texture_layout(&self.desc)?)?.size).ok()?;
        take_if_unmapped(address as usize, size, made)
    }

    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            Backing::PrivateDepth => std::ptr::null_mut(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            #[cfg(windows)]
            Backing::GpuVa(_) | Backing::MappedTexture { .. } => std::ptr::null_mut(),
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

#[cfg(windows)]
pub(crate) fn private_depth(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::PrivateDepth)
}

/// A D16 texture whose guest object exposes no backing address or physical
/// mapping. Its DSV and logical SRV can share the original Windows texture.
#[cfg(windows)]
pub(crate) fn private_logical_d16(this: This) -> bool {
    if !private_depth(this) { return false }
    let desc = &resource(this).desc;
    desc.dimension == 3 && desc.format == 53 && desc.flags == 2
        && desc.sample_count == 1 && desc.sample_quality == 0
}

/// None for a depth layout whose metadata allocation has not been modeled.
fn guest_htile(desc: &ResourceDesc) -> Option<bool> {
    const DEPTH: u32 = 2;
    if desc.flags & DEPTH == 0 || desc.flags & texture::DENY_DEPTH_STENCIL_HTILE != 0 {
        return Some(false);
    }
    let layout = texture_layout(desc)?;
    let format = pc_format(desc.format);
    let known_depth = DEPTH_FORMATS.iter().any(|&(typed, typeless)| format == typed || format == typeless);
    if !known_depth || desc.dimension != 3 || layout.planes[0].layout.desc.swizzle != texture::Swizzle::SW_64KB_Z_X {
        return None;
    }
    Some(layout.htile.is_some())
}

fn private_depth_backing(heap: HeapProperties, heap_flags: u32, title_observes: bool) -> bool {
    const DEFAULT_HEAP: u32 = 1;
    heap.kind == DEFAULT_HEAP && heap.cpu_pages == 0 && heap.pool == 0 && heap_flags == 0 && !title_observes
}

/// What the page map (`crate::pagemap`) knows a resource by: where its
/// memory starts and its bytes (a buffer's width, a texture's footprint).
/// None without an address or without bytes.
fn pagemap_range(r: &Resource) -> Option<(u64, u64)> {
    let at = r.data() as u64;
    let len = if r.desc.dimension == BUFFER { r.desc.width } else { footprint(&r.desc).map_or(0, |f| f.size) };
    (at != 0 && len != 0).then_some((at, len))
}

/// Tells the page map the host texture of `r` was made (`alive`) or let go:
/// the same range both times.
#[cfg(windows)]
fn pagemap_host(r: &Resource, alive: bool) {
    if let Some((at, len)) = pagemap_range(r) {
        crate::pagemap::host_texture(at, len, alive);
    }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    mut desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    // Gen9 DevPC and Windows GetDesc return the resolved mip count for
    // textures created with MipLevels=0. Subresource addressing needs that
    // same count to locate each array slice and plane in the host copy.
    if desc.dimension != BUFFER && desc.mip_levels == 0 {
        desc.mip_levels = mip_count(&desc) as u16;
    }
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            creation: std::sync::atomic::AtomicU8::new(0),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            slot_evicted: std::sync::atomic::AtomicU64::new(0),
            slot_returned: std::sync::atomic::AtomicU64::new(0),
            twin_tried: std::sync::atomic::AtomicBool::new(false),
            small: std::sync::atomic::AtomicU32::new(0),
            asked: std::sync::atomic::AtomicU64::new(0),
            park: std::sync::atomic::AtomicBool::new(false),
            cut: std::sync::atomic::AtomicU32::new(0),
            moved: std::sync::atomic::AtomicBool::new(false),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if !resource.data().is_null() {
            crate::texback::replaced(resource.data() as usize);
        }
        if !fills(&desc) {
            TARGET_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !matches!(resource.backing, Backing::PrivateDepth) {
                TARGETS_AT
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(resource.data() as u64, at);
            }
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER && !resource.data().is_null() {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        let allow_uav = (desc.flags & 0x4) != 0;
        crate::shadow::register_with_flags(at, resource.data() as u64, desc.width, allow_uav);
    }
    // The page map: what the title's memory at the resource is.
    if crate::pagemap::on()
        && let Some((at, len)) = pagemap_range(&resource)
    {
        let mut kinds = if desc.dimension == BUFFER { crate::pagemap::BUFFER } else { crate::pagemap::TEXTURE };
        if desc.flags & 0x1 != 0 {
            kinds |= crate::pagemap::RENDER_TARGET;
        }
        if desc.flags & 0x2 != 0 {
            kinds |= crate::pagemap::DEPTH;
        }
        if desc.flags & 0x4 != 0 {
            kinds |= crate::pagemap::UAV;
        }
        crate::pagemap::declare(at, len, kinds);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        if let Backing::MappedTexture { address: Some(address), physical_htile: true, .. } = self.backing
            && depth_ledger_watched(address, 1)
        {
            let object = std::ptr::from_ref(self);
            tracing::info!(target: "xorcist_gpu::depth_ledger", address, ?object, "released guest depth placement");
        }
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            crate::readwatch::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                TARGET_TEXTURES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // The page map: the host copy and the resource are gone.
        if crate::pagemap::on() {
            if made.is_some() {
                pagemap_host(self, false);
            }
            if let Some((at, len)) = pagemap_range(self) {
                crate::pagemap::undeclare(at, len);
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER && !self.data().is_null() {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let Some(htile) = guest_htile(&desc) else {
        tracing::warn!(?desc, "committed depth has an unmodeled guest metadata layout");
        return object::E_NOTIMPL;
    };
    let backing = if htile {
        let title_observes = ALLOCATOR.get().is_some_and(|allocator| (allocator.title_observes)());
        if !private_depth_backing(heap, heap_flags, title_observes) {
            tracing::warn!(heap = ?heap, heap_flags, title_observes, "committed depth exposes its guest HTile allocation");
            return object::E_NOTIMPL;
        }
        Backing::PrivateDepth
    } else {
        match Memory::for_resource(info, heap.kind) {
            Ok(memory) => Backing::Committed(memory),
            Err(hr) => return hr,
        }
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Component placement exposes the individual GPU addresses, including
/// metadata. It cannot be represented by an implicit host depth heap.
pub(crate) extern "system" fn create_component_placed(
    _: This,
    components: *const c_void,
    desc: *const ResourceDesc,
    _: u32,
    _: *const c_void,
    _: *const Iid,
    out: *mut This,
) -> HRESULT {
    if components.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title supplied a non-null optional destination.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = std::ptr::null();
    }
    tracing::warn!("CreateComponentPlacedResourceX requires guest-visible component addresses");
    object::E_NOTIMPL
}

/// Gen9 X2 can place each depth/stencil plane at a separate GPU VA.
/// Metadata-free colour and plain resources share the CreatePlacedResourceX1 path.
pub(crate) extern "system" fn create_component_placed2(
    this: This,
    components: *const u64,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: a non-null optional output points at one writable slot.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = std::ptr::null();
    }
    // SAFETY: the title provides the Gen9 DESC1.
    let Some(desc) = (unsafe { desc.as_ref() }) else { return E_INVALIDARG };
    if components.is_null() {
        return E_INVALIDARG;
    }
    if desc.mip_region != [0; 3] {
        tracing::warn!("CreateComponentPlacedResourceX2 sampler-feedback placement is unsupported");
        return object::E_NOTIMPL;
    }
    let plain = desc.plain();
    #[cfg(windows)]
    if mapped_depth_desc(&plain) {
        return create_component_mapped_depth(components, plain, layout, clear, iid, out);
    }
    #[cfg(windows)]
    if mapped_colour_target_desc(&plain) {
        const COMMON: u32 = 0;
        const R_X: u32 = 0x100 | texture::Swizzle::SW_64KB_R_X.0;
        const S_X: u32 = 0x100 | texture::Swizzle::SW_64KB_S_X.0;
        if plain.sample_count != 1 || plain.sample_quality != 0 || !matches!(plain.layout, R_X | S_X) || layout != COMMON {
            return object::E_NOTIMPL;
        }
        // SAFETY: this selects NonAARenderTarget.ColorSamples. The flags
        // exclude CMask and DCC, so there are no other active components.
        let address = unsafe { components.read() };
        return create_mapped_texture_placement(address, plain, layout, clear, iid, out);
    }
    const ALLOW_DEPTH_STENCIL: u32 = 2;
    if desc.flags & (texture::ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        tracing::warn!(format = desc.format, flags = format_args!("{:#x}", desc.flags), samples = desc.sample_count,
            "CreateComponentPlacedResourceX2 requires separate guest render or depth planes");
        return object::E_NOTIMPL;
    }
    // SAFETY: Resource.BaseAddress is the first member; the inactive union
    // bytes need not be initialized.
    let address = unsafe { components.read() };
    create_at_address(this, address, &plain, layout, clear, iid, out)
}

/// Gen9 DENY_DEPTH_STENCIL_HTILE excludes the guest metadata plane.
#[cfg(windows)]
fn mapped_depth_desc(desc: &ResourceDesc) -> bool {
    const DEPTH: u32 = 2;
    const UAV: u32 = 4;
    const Z_X: u32 = 0x100 | texture::Swizzle::SW_64KB_Z_X.0;
    let required = DEPTH | texture::DENY_DEPTH_STENCIL_HTILE;
    desc.flags & required == required && desc.flags & !(required | UAV) == 0
        && desc.dimension == 3
        && match desc.format {
            19 | 20 | 39 | 40 => true,
            // Metadata-free D16 uses bit-preserving narrow retile. The
            // R16 UAV Depth Twin has different guest conversion semantics.
            53 | 55 => desc.layout == Z_X && desc.flags & UAV == 0,
            _ => false,
        }
}

/// Compression metadata has no guest backing when the descriptor denies
/// colour compression and does not request DCC.
#[cfg(windows)]
fn mapped_colour_target_desc(desc: &ResourceDesc) -> bool {
    const DENY_COLOR_COMPRESSION: u32 = 0x0010_0000;
    const UAV: u32 = 4;
    let required = texture::ALLOW_RENDER_TARGET | DENY_COLOR_COMPRESSION;
    desc.flags & required == required && desc.flags & !(required | UAV) == 0 && desc.dimension == 3
}

#[cfg(windows)]
fn create_component_mapped_depth(
    components: *const u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    const UAV: u32 = 4;
    const DEFAULT: HeapProperties = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    // Component VAs expose the guest layout directly. Only the Gen9 Z-X
    // layout has been verified for the D16/D32/D32S8 data planes here.
    const Z_X: u32 = 0x100 | texture::Swizzle::SW_64KB_Z_X.0;
    if desc.layout != Z_X || layout != COMMON || desc.sample_count != 1 || desc.sample_quality != 0 {
        return object::E_NOTIMPL;
    }
    let Some(texture) = texture_layout(&desc) else { return E_INVALIDARG };
    if texture.htile.is_some() {
        return E_INVALIDARG;
    }
    if texture.planes.len() == 2 && desc.flags & UAV != 0 && !crate::host::depth_twin::mapped_stencil_uav_supported() {
        return object::E_NOTIMPL;
    }
    let mut planes = Vec::with_capacity(texture.planes.len());
    for plane in texture.planes {
        // SAFETY: Gen9's DepthTarget and DepthStencilTarget start with
        // DepthSamples. Only the latter supplies StencilSamples at word 2.
        // The excluded HTile plane does not require the intervening word.
        let address = unsafe { components.add(if plane.stencil { 2 } else { 0 }).read() };
        let alignment = desc.alignment.max(plane.layout.alignment);
        if address == 0 || !alignment.is_power_of_two() || !address.is_multiple_of(alignment) {
            return E_INVALIDARG;
        }
        let Some((target, offset)) = crate::gpu_va::resolve(address, plane.layout.size) else { return E_INVALIDARG };
        if !target.unordered() {
            return object::E_NOTIMPL;
        }
        // Resolve every plane before handing the guest an object. Each
        // plane's binding and generations live in the existing GPU VA ledger.
        planes.push(MappedTexturePlane::new(plane.layout, target, offset));
    }
    hand_out_resource(desc, DEFAULT, 0, Backing::MappedTexture { planes: planes.into(), address: None, physical_htile: false }, COMMON, clear, iid, out)
}

/// Keep the records of live registrations. Issued handles stay retired so a
/// late unregister cannot remove a newer pool at the same address.
struct PagePools {
    last_handle: usize,
    live: BTreeMap<usize, (u64, u32)>,
}

static PAGE_POOLS: std::sync::Mutex<PagePools> = std::sync::Mutex::new(PagePools {
    last_handle: 0,
    live: BTreeMap::new(),
});

fn page_pools() -> std::sync::MutexGuard<'static, PagePools> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    let Some(handle) = pools.last_handle.checked_add(1) else {
        return E_OUTOFMEMORY;
    };
    pools.live.insert(handle, (address, pages));
    pools.last_handle = handle;
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(handle) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    if page_pools().live.remove(&handle).is_some() {
        S_OK
    } else {
        E_INVALIDARG
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. Registered GPU VA is distinct from CPU memory.
/// `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if placed_depth_htile(&desc) && crate::gpu_va::is_private_xmem(address) {
        return create_mapped_texture_placement(address, desc, layout, clear, iid, out);
    }
    if guest_htile(&desc) != Some(false) {
        let texture = texture_layout(&desc);
        let footprint = texture.as_ref().and_then(|texture| layout_footprint(&desc, texture));
        #[cfg(windows)]
        if placed_depth_htile(&desc) && footprint.as_ref().is_some_and(|footprint| {
            address.checked_add(footprint.size).is_some()
                && matches!(crate::inplace::cover(address as usize, footprint.size as usize),
                    crate::inplace::Cover::Run(..) | crate::inplace::Cover::Scattered)
        }) {
            return create_mapped_texture_placement(address, desc, layout, clear, iid, out);
        }
        #[cfg(windows)]
        let backing = match footprint.as_ref() {
            Some(footprint) if crate::gpu_va::resolve(address, footprint.size).is_some() => "mapped_gpu_va",
            Some(_) if crate::gpu_va::is_mapped_domain(address) => "incomplete_gpu_va",
            Some(footprint) if usize::try_from(address).ok().zip(usize::try_from(footprint.size).ok())
                .is_some_and(|(at, len)| crate::inplace::private_whole(at, len)) => "committed_private",
            Some(footprint) if usize::try_from(address).ok().zip(usize::try_from(footprint.size).ok())
                .is_some_and(|(at, len)| crate::watch::sparse_graphics_placeholder(at, len)) => "sparse_placeholder",
            Some(_) => "unresolved",
            None => "unknown_footprint",
        };
        #[cfg(not(windows))]
        let backing = "unresolved";
        #[cfg(windows)]
        let private_generations = footprint.as_ref().filter(|_| backing == "committed_private")
            .map(|footprint| crate::gpu_va::private_xmem_snapshot(address, footprint.size).1);
        #[cfg(windows)]
        let xmem_views = footprint.as_ref().filter(|_| backing == "unresolved")
            .and_then(|footprint| {
                let at = usize::try_from(address).ok()?;
                let len = usize::try_from(footprint.size).ok()?;
                at.checked_add(len)?;
                Some(crate::inplace::cover_layout(at, len))
            });
        let planes = texture.as_ref().map(|texture| {
            texture.planes.iter().map(|plane| (plane.stencil, plane.offset, plane.layout.size)).collect::<Vec<_>>()
        });
        tracing::warn!(
            address = format_args!("{address:#x}"), ?desc, initial_layout = layout, backing,
            placement_bytes = footprint.as_ref().map(|footprint| footprint.size),
            placement_alignment = footprint.as_ref().map(|footprint| footprint.alignment),
            htile_bytes = texture.as_ref().and_then(|texture| texture.htile.map(|htile| htile.size)),
            sample_planes = ?planes,
            private_generations = ?{
                #[cfg(windows)]
                { private_generations }
                #[cfg(not(windows))]
                { () }
            },
            xmem_views = ?{
                #[cfg(windows)]
                { xmem_views }
                #[cfg(not(windows))]
                { () }
            },
            "CreatePlacedResourceX1 cannot preserve the supplied guest HTile backing"
        );
        if !out.is_null() {
            // SAFETY: the caller provided writable output storage.
            unsafe { out.write(std::ptr::null_mut()) };
        }
        return object::E_NOTIMPL;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    #[cfg(windows)]
    {
        const ALLOW_UNORDERED: u32 = 4;
        let native_desc = desc.dimension == BUFFER && desc.flags & !ALLOW_UNORDERED == 0
            && clear.is_null() && layout == u32::MAX;
        let buffer_desc = desc.width != 0 && desc.height == 1 && desc.depth_or_array_size == 1
            && desc.mip_levels == 1 && desc.format == 0 && desc.sample_count == 1
            && desc.sample_quality == 0 && desc.layout == 1;
        let unordered = desc.flags & ALLOW_UNORDERED != 0;
        let private_msaa = mapped_depth_desc(&desc) && matches!(desc.format, 19 | 20)
            && matches!(desc.sample_count, 2 | 4 | 8)
            && crate::gpu_va::is_private_xmem(address);
        if desc.dimension != BUFFER && (crate::gpu_va::is_mapped_domain(address)
            || crate::watch::sparse_graphics_placeholder(address as usize, 1) || private_msaa)
        {
            return create_mapped_texture_placement(address, desc, layout, clear, iid, out);
        }
        if crate::gpu_va::is_mapped_domain(address) {
            if !native_desc {
                return object::E_NOTIMPL;
            }
            if !buffer_desc {
                return E_INVALIDARG;
            }
            let Some((region, offset)) = crate::gpu_va::resolve(address, desc.width) else { return E_INVALIDARG };
            if offset != 0 || (unordered && !region.unordered()) {
                return E_INVALIDARG;
            }
            return hand_out_resource(desc, DEFAULT, 0, Backing::GpuVa(region), COMMON, clear, iid, out);
        }
        // A sparse linear placement with both guest protections disabled
        // starts with no CPU or GPU backing. Keep the CPU reservation intact.
        if native_desc && buffer_desc && address.is_multiple_of(KIB_64)
            && let Some(bytes) = desc.width.checked_next_multiple_of(KIB_64)
            && let Ok(len) = usize::try_from(bytes)
            && let Some(reservation) = crate::watch::sparse_graphics_reservation(address as usize, len)
        {
            let _reading = crate::watch::title_memory_reading_of(address as usize, len);
            if crate::watch::uncommitted_range(address as usize, len)
                && crate::inplace::cover(address as usize, len) == crate::inplace::Cover::None
            {
                let Some(region) = crate::gpu_va::reserve_sparse_buffer(address, bytes, unordered, reservation)
                    .or_else(|| crate::watch::publish_sparse_graphics(address as usize, len, reservation, || {
                        crate::gpu_va::resolve(address, desc.width).filter(|(region, offset)| {
                            *offset == 0 && (!unordered || region.unordered())
                        }).map(|(region, _)| region)
                    }))
                else {
                    return object::E_NOTIMPL;
                };
                return hand_out_resource(desc, DEFAULT, 0, Backing::GpuVa(region), COMMON, clear, iid, out);
            }
        }
    }
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

#[cfg(windows)]
fn placed_depth_htile(desc: &ResourceDesc) -> bool {
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    const FORCE_TEXTURE_COMPATIBILITY: u32 = 0x0080_0000;
    const FORCE_HTILE_TEXTURE_COMPATIBILITY: u32 = 0x100;
    const DENY_DEPTH_EXPCLEAR: u32 = 0x0100_0000;
    const DENY_DEPTH_PLANES: u32 = 0x0200_0000;
    const DENY_STENCIL_SMEM: u32 = 0x0400_0000;
    let known = DEPTH | UNORDERED | FORCE_TEXTURE_COMPATIBILITY | FORCE_HTILE_TEXTURE_COMPATIBILITY
        | DENY_DEPTH_EXPCLEAR | DENY_DEPTH_PLANES | DENY_STENCIL_SMEM;
    desc.dimension == 3 && desc.flags & DEPTH != 0 && desc.flags & !known == 0
        && matches!((desc.format, desc.sample_count), (19 | 20, 1 | 2 | 4 | 8) | (39 | 40 | 53 | 55 | 118, 1))
        && (desc.flags & UNORDERED == 0 || matches!((desc.format, desc.sample_count), (19 | 20, 1)))
        && desc.sample_quality == 0
        && desc.mip_levels == 1 && desc.depth_or_array_size == 1 && guest_htile(desc) == Some(true)
}

/// A texture at a contiguous guest GPU VA. Component placement can call
/// this directly without admitting a legacy CPU-only alias as a fallback.
#[cfg(windows)]
fn create_mapped_texture_placement(
    address: u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This,
) -> HRESULT {
    use windows::Win32::Graphics::Direct3D12::{D3D12_FORMAT_SUPPORT1_RENDER_TARGET, D3D12_FORMAT_SUPPORT2_NONE};
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    const ALLOW_UNORDERED: u32 = 4;
    let unordered = desc.flags & ALLOW_UNORDERED != 0;
    let physical_htile = placed_depth_htile(&desc);
    let depth = mapped_depth_desc(&desc) || physical_htile;
    let msaa = depth
        && matches!(desc.format, 19 | 20)
        && texture::layout_swizzle(texture::Dimension::Tex2d, desc.layout, desc.flags) == Some(texture::Swizzle::SW_64KB_Z_X)
        && matches!(desc.sample_count, 2 | 4 | 8) && desc.mip_levels == 1 && desc.depth_or_array_size == 1
        && !unordered
        && crate::host::host().is_some_and(|host| crate::host::depth_twin::mapped_msaa_supported(&host.device, desc.sample_count));
    // A writable placement needs a defined guest byte layout.
    // UNKNOWN and driver-selected swizzle need a layout query.
    let defined_layout = desc.layout & !0xff == 0x100 || matches!(desc.layout, 1 | texture::LAYOUT_64KB_STANDARD);
    let colour_uav = desc.flags == ALLOW_UNORDERED && desc.dimension == 3 && defined_layout
        && mapped_colour_uav_format(desc.format);
    let colour_rt = mapped_colour_target_desc(&desc) && defined_layout
        && mapped_colour_format_supported(desc.format, D3D12_FORMAT_SUPPORT1_RENDER_TARGET, D3D12_FORMAT_SUPPORT2_NONE)
        && (!unordered || mapped_colour_uav_format(desc.format));
    if desc.flags & texture::ALLOW_RENDER_TARGET != 0 && !colour_rt {
        tracing::warn!(flags = format_args!("{:#x}", desc.flags), format = desc.format,
            "mapped render target requires a supported explicit Gen9 layout and no guest colour metadata");
    }
    if (!depth && !colour_rt && (!(desc.flags == 0 || colour_uav) || !clear.is_null()))
        || !(matches!(layout, u32::MAX | COMMON) || ((msaa || physical_htile) && matches!(layout, 4..=6)))
        || (desc.sample_count != 1 && !msaa) || desc.sample_quality != 0
    {
        return object::E_NOTIMPL;
    }
    let Some(texture) = texture_layout(&desc) else { return E_INVALIDARG };
    let Some(footprint) = layout_footprint(&desc, &texture) else { return E_INVALIDARG };
    // The sample shaders use 32-bit byte offsets relative to each plane VA.
    if msaa && texture.planes.iter().any(|plane| plane.layout.size > u64::from(u32::MAX) + 1) {
        return object::E_NOTIMPL;
    }
    if (texture.htile.is_some() && !physical_htile) || address == 0 || !address.is_multiple_of(footprint.alignment) {
        return E_INVALIDARG;
    }
    if texture.planes.len() != 1 && !depth {
        return object::E_NOTIMPL;
    }
    if unordered && !physical_htile && texture.planes.len() == 2 && !crate::host::depth_twin::mapped_stencil_uav_supported() {
        return object::E_NOTIMPL;
    }
    let resolved = if physical_htile {
        let target = if crate::gpu_va::is_private_xmem(address) {
            crate::gpu_va::private_texture(address, footprint.size)
        } else {
            crate::gpu_va::section_texture(address, footprint.size)
        };
        target.map(|target| (target, 0))
    } else { crate::gpu_va::resolve(address, footprint.size).or_else(|| {
        if msaa && crate::gpu_va::may_be_private_xmem(address, address.checked_add(footprint.size)?)
            && let Some(target) = crate::gpu_va::private_texture(address, footprint.size)
        {
            return Some((target, 0));
        }
        let size = footprint.size.checked_next_multiple_of(KIB_64)?;
        let len = usize::try_from(size).ok()?;
        let at = usize::try_from(address).ok()?;
        if !address.is_multiple_of(KIB_64) {
            return None;
        }
        let reservation = crate::watch::sparse_graphics_reservation(at, len)?;
        let _read = crate::watch::title_memory_reading_of(at, len);
        if !crate::watch::uncommitted_range(at, len) || crate::inplace::cover(at, len) != crate::inplace::Cover::None {
            return None;
        }
        crate::gpu_va::reserve_sparse_buffer(address, size, true, reservation).map(|target| (target, 0))
            .or_else(|| crate::watch::publish_sparse_graphics(at, len, reservation, || {
                crate::gpu_va::resolve(address, footprint.size)
            }))
    }) };
    let Some((target, offset)) = resolved else {
        if physical_htile {
            tracing::warn!(address = format_args!("{address:#x}"), bytes = footprint.size,
                "CreatePlacedResourceX1 could not bind the complete physical HTile placement to the XMem ledger");
            return object::E_NOTIMPL;
        }
        return E_INVALIDARG;
    };
    if (depth || colour_uav || colour_rt) && !target.unordered() {
        return object::E_NOTIMPL;
    }
    #[cfg(feature = "diagnostics")]
    if physical_htile && tracing::enabled!(tracing::Level::DEBUG) {
        let mut bytes = [0; 9];
        let optimization = (!clear.is_null() && crate::host::read_into(clear.cast(), &mut bytes)).then_some(bytes);
        let (_, backing) = crate::gpu_va::private_xmem_snapshot(address, footprint.size);
        tracing::debug!(address = format_args!("{address:#x}"), ?desc, initial_layout = layout,
            ?optimization, ?backing, "placed physical HTile");
    }
    let planes = texture.planes.into_iter().map(|plane|
        MappedTexturePlane::new(plane.layout, target.clone(), offset + plane.offset)).collect();
    let result = hand_out_resource(desc, DEFAULT, 0, Backing::MappedTexture { planes, address: Some(address), physical_htile }, COMMON, clear, iid, out);
    #[cfg(feature = "diagnostics")]
    if result == S_OK && physical_htile && depth_ledger_watched(address, footprint.size) {
        // SAFETY: the successful call supplied a live result to this output slot.
        let object = unsafe { out.read() };
        let (_, generation) = crate::gpu_va::private_xmem_snapshot(address, footprint.size);
        tracing::info!(target: "xorcist_gpu::depth_ledger", address, ?object, ?desc, layout, ?generation,
            "created guest depth placement");
    }
    result
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: nothing outside `copystat` (itself diagnostics-only) consumes
/// [`placed_filler_twins`], so a build without that feature carries
/// neither this set nor its own mutex, nor the per-call tracking in
/// [`texture_at`] that would otherwise take it on every placed-texture
/// lookup, hit or not.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds
/// only; see [`PLACED_RAW`].
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes. A texture in an XOR mode at a block
/// boundary (as the ocean's height map in `SW_64KB_R_X`) is addressed with
/// the console's pipes and packers
/// ([`xorcist_formats::texture::Layout::configure_xor`]).
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(xorcist_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [mut plane]: [_; 1] = t.planes.try_into().ok()?;
    let data = r.data();
    if data.is_null() {
        return None;
    }
    let at = (data as usize).checked_add(usize::try_from(plane.offset).ok()?)?;
    // The XOR modes' addresses assume a block-aligned start.
    if at.is_multiple_of(plane.layout.alignment as usize) {
        plane.layout.configure_xor(crate::console::current().pipes());
    }
    let bytes = usize::try_from(plane.layout.size).ok()?;
    Some((plane.layout, at, bytes))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// For `crate::readwatch`: where texture `this` lies in title memory, the
/// bytes it takes there, and what it is (its kind as `XORCIST_TEXTURE_BACK`
/// takes it, then the rest of its description); `None` for a buffer.
#[cfg(windows)]
pub(crate) fn read_watch_label(this: This) -> Option<(usize, usize, String)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let size = footprint(&r.desc)?.size as usize;
    let d = &r.desc;
    let label = format!(
        "{}x{}f{} ({}D, {} deep, {} levels, {} samples, flags {:#x})",
        d.width,
        d.height,
        d.format,
        d.dimension.saturating_sub(1),
        d.depth_or_array_size,
        d.mip_levels,
        d.sample_count,
        d.flags
    );
    Some((r.data() as usize, size, label))
}

/// The bytes of title memory a texture resource takes; `None` for a buffer,
/// a null handle, or a description without a size.
#[cfg(windows)]
pub(crate) fn texture_bytes(this: This) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    footprint(&r.desc).map(|f| f.size)
}

/// Whether a texture placed in title memory ([`texture_at`]: the textures views pick by
/// address, the pass over textures picked by index among them) lies over any of `[from, to)`.
/// Conservative: one that begins more than 256 MiB before `from` is not looked at; more than
/// 4,096 that begin before it, or one of unknown size, answer yes
/// (`crate::host::card_steps`, stage 3).
#[cfg(windows)]
pub(crate) fn placed_texture_over(from: u64, to: u64) -> bool {
    const LOOKBACK: u64 = 256 << 20;
    const MOST: usize = 4096;
    if from >= to {
        return false;
    }
    let before: Vec<(u64, usize)> = {
        let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let mut before = Vec::new();
        for (&(at, _), &r) in map.range((from.saturating_sub(LOOKBACK), [0; 14])..(to, [0; 14])) {
            if at >= from || before.len() >= MOST {
                return true;
            }
            before.push((at, r));
        }
        before
    };
    // (Placed textures are kept for the run: the handles stay good outside the lock.)
    before.into_iter().any(|(at, r)| texture_bytes(r as This).is_none_or(|bytes| at.saturating_add(bytes) > from))
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(windows)]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

#[cfg(windows)]
pub(crate) fn hold_texture_at_made(address: u64, desc: &[u32; 14]) -> Option<Held> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let &found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    // SAFETY: the placement map lock prevents destruction from completing.
    unsafe { Held::retain_alive(found as This) }
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether views placed over a title texture the host copied into read
/// that texture, and copies into it reach the views placed there before
/// (`XORCIST_PLACED_COPIED=0`: no, as before). Ported from ScarlettPort.
#[cfg(windows)]
pub(crate) fn placed_copied() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_PLACED_COPIED").is_none_or(|v| v != "0"))
}

/// The subresource of a host copy that holds title subresource `sub` of a
/// texture of `levels` levels a slice, when the copy begins at title level
/// `base` ([`HostTexture::base`]: held levels) and holds
/// `host_levels` levels a slice: level − base of the same array and plane
/// slice. `None`
/// where the copy does not hold that level (below its base, or past its
/// last level).
pub(crate) fn host_subresource(sub: u32, levels: u32, base: u32, host_levels: u32) -> Option<u32> {
    let (levels, host_levels) = (levels.max(1), host_levels.max(1));
    let (level, slice_and_plane) = (sub % levels, sub / levels);
    let held = level.checked_sub(base)?;
    (held < host_levels).then_some(held + slice_and_plane * host_levels)
}

/// Whether level `host_level` of a host texture of `host` (width, height)
/// is as large as level `level` of a title texture of `title`: a copy the
/// title made into that level then fits it as it fits the title's.
pub(crate) fn same_extent(title: (u64, u32), level: u32, host: (u64, u32), host_level: u32) -> bool {
    let side = |v: u64, l: u32| (v >> l.min(63)).max(1);
    side(title.0, level) == side(host.0, host_level)
        && side(u64::from(title.1), level) == side(u64::from(host.1), host_level)
}

/// The host copy of title texture `this` (made now if need be) and its
/// subresource that holds the title's subresource `sub`
/// ([`host_subresource`]), when that subresource is as large as the
/// title's ([`same_extent`]). `None`: no copy, or the copy does not hold
/// that level (a copy made into it would be one D3D12 refuses: the list
/// does not close, 0x80070057). Title level L of a copy that begins at
/// level B is its level L − B, not L.
#[cfg(windows)]
pub(crate) fn host_target<'a>(this: This, sub: u32) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)> {
    use windows::core::Interface;
    let texture = host_resource(this)?;
    let copy = made_copy(this)?;
    // (Replaced between the two: asked again at the next copy.)
    if copy.texture.as_raw() != texture.as_raw() {
        return None;
    }
    let r = resource(this);
    let levels = u32::from(r.desc.mip_levels).max(1);
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let host_levels = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    let planes = crate::device::planes(d.Format.0 as u32)?;
    let host_sub = host_subresource(sub, levels, copy.base, host_levels)?;
    // Each plane contains every array slice (or one slice for a 3D texture).
    (host_sub / host_levels < slices * planes
        && same_extent((r.desc.width, r.desc.height), sub % levels, (d.Width, d.Height), host_sub % host_levels))
    .then_some((texture, host_sub))
}

/// Of title subresources `0..count`, those both ends of a copy hold: the
/// pairs (`twin`'s host subresource, `source`'s), each end mapping a title
/// subresource to the host one that holds it, or `None`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn held_pairs(count: u32, twin: impl Fn(u32) -> Option<u32>, source: impl Fn(u32) -> Option<u32>) -> Vec<(u32, u32)> {
    (0..count).filter_map(|sub| Some((twin(sub)?, source(sub)?))).collect()
}

/// For a whole copy (`CopyResource`) from title texture `src`, whose host
/// copy is `from`, into a view `twin` placed over the destination
/// ([`placed_twins`]), whose host copy is `to`, when the two host copies
/// are laid out otherwise (one begins at a later level: held levels): the
/// pairs of host subresources (`to`'s, `from`'s) that hold the same title
/// subresource at the same size ([`host_target`] at both ends, every
/// level, array slice and plane). Empty: none, or a copy replaced since.
#[cfg(windows)]
pub(crate) fn whole_copy_pairs(
    twin: This,
    to: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    src: This,
    from: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Vec<(u32, u32)> {
    use windows::core::Interface;
    let levels = u32::from(resource(src).desc.mip_levels).max(1);
    // SAFETY: a live texture.
    let d = unsafe { from.GetDesc() };
    // (Held levels keep every slice: the host's slices are the title's.)
    let slices = if d.Dimension == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    let Some(planes) = crate::device::planes(d.Format.0 as u32) else {
        return Vec::new();
    };
    let end = |this: This, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, sub: u32| {
        host_target(this, sub).filter(|(t, _)| t.as_raw() == texture.as_raw()).map(|(_, s)| s)
    };
    held_pairs(levels * slices * planes, |sub| end(twin, to, sub), |sub| end(src, from, sub))
}

/// Copies into views placed over a texture the host copied into
/// ([`placed_twins`]) left out because the view's host copy does not hold
/// the level (it begins at a later one) or is laid out otherwise: since
/// the start.
pub(crate) static TWIN_COPIES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes one [`TWIN_COPIES_LEFT_OUT`], said for the first few.
#[cfg(windows)]
pub(crate) fn twin_copy_left_out(twin: This, sub: u32, why: &str) {
    let n = TWIN_COPIES_LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(1024) {
        let base = made_copy(twin).map(|c| c.base);
        tracing::info!(
            twin = ?twin,
            subresource = sub,
            base = ?base,
            left_out = n,
            why,
            "a copy into a view placed over a texture the host copied into is left out: its host copy does not hold that level as the title's"
        );
    }
}

/// The resources [`texture_at`] made for views placed where title texture
/// `this` lies, before the host copied into `this`, laid out alike: the same
/// width, height and layers, the same bytes per element or block, and no
/// more levels than `this` (each with its levels). They were filled from
/// title memory, and a copy into `this` is made into them too, level by
/// level. The title copies compressed blocks through a texture of another
/// block format (a BC3 texture of 11 levels the make-up is copied into, a
/// BC7 view of 9 levels over the same memory that the face samples): on the
/// console those are the same bytes.
#[cfg(windows)]
pub(crate) fn placed_twins(this: This) -> Vec<(This, u32)> {
    if this.is_null() || !placed_copied() {
        return Vec::new();
    }
    let Some((at, d)) = texture_memory(this) else {
        return Vec::new();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&d).cast::<[u32; 14]>().read_unaligned() };
    let address = at as u64;
    let block = |f: u32| element(pc_format(f));
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .filter(|&((_, k), &r)| {
            r != this as usize
                && (k[4], k[5], k[6]) == (words[4], words[5], words[6])
                && k[7] & 0xFFFF == words[7] & 0xFFFF
                && (1..=words[7] >> 16).contains(&(k[7] >> 16))
                && block(k[8]).is_some()
                && block(k[8]) == block(words[8])
        })
        .map(|((_, k), &r)| (r as This, k[7] >> 16))
        .collect()
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `XORCIST_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Only the diagnostics-only filler-twins tracking below reads `raw`;
    // the functional cache key is `key` alone.
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("XORCIST_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    // A title texture at that address that the host copied into, laid out
    // alike, is what the view reads: on the console the copy wrote this very
    // memory. A resource of our own for the view was filled from title
    // memory, which the copy never reached (`XORCIST_PLACED_COPIED=0`: as
    // before). The decoration bake copies a character's make-up, stubble and
    // beard into a new 256x256 BC7 texture, and the face samples it through
    // such a view: the face showed zeros (no beard, no make-up) or another
    // texture's bytes, a different face in every launch (ScarlettPort,
    // 2026-11-27; the upstream NVIDIA fork, the boat man's beard, 2026-11-28).
    if placed_copied()
        && let Some(written) = crate::texture::host_written_like(address, desc)
    {
        return Some(written);
    }
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only: without
    // that feature this whole block -- its mutex, its set, and its O(seen
    // so far at this address) scan on every new raw description -- does
    // not exist, not just "does nothing"; see `PLACED_RAW`.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    tracing::debug!(
        address = format_args!("{address:#x}"),
        width = d.width,
        height = d.height,
        depth_or_array = d.depth_or_array_size,
        mips = d.mip_levels,
        format = d.format,
        flags = format_args!("{:#x}", d.flags),
        layout = format_args!("{:#x}", d.layout),
        "placed texture from a view"
    );
    // (The table's lock goes before anything below takes it again.)
    drop(map);
    // Over a texture the host copied into, of another block format: its
    // levels from that texture, not from title memory.
    if placed_copied()
        && let Some(source) = crate::texture::host_written_block_like(address, desc)
    {
        crate::texture::seed_later(out as This, source);
    } else {
        crate::texture::placed_in_host_written(address, desc);
    }
    placed_inside_target(address, out);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    if guest_htile(&desc) != Some(false) {
        tracing::warn!(offset, "CreatePlacedResource may expose guest depth metadata through its heap");
        return object::E_NOTIMPL;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    let data = resource(this).data();
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
    }
    if data.is_null() { E_INVALIDARG } else { S_OK }
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

pub(crate) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    #[cfg(windows)]
    if let Backing::GpuVa(ref region) = r.backing {
        return region.address();
    }
    #[cfg(windows)]
    if let Backing::MappedTexture { address: Some(address), .. } = r.backing {
        return address;
    }
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::PrivateDepth => unreachable!("private depth has no GPU address"),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            #[cfg(windows)]
            Backing::GpuVa(_) | Backing::MappedTexture { .. } => unreachable!("CPU address is unavailable"),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};
const _: () = assert!(object::slots(&HEAP_FUNCTIONS) >= object::console_slots::HEAP);

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};
const _: () = assert!(object::slots(&RESOURCE_FUNCTIONS) >= object::console_slots::RESOURCE);

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn unregistering_page_pools_reclaims_their_records() {
        let device = crate::device::device();
        let register = slot::<extern "system" fn(This, u64, u32, *mut usize) -> HRESULT>(device, 0x250);
        let unregister = slot::<extern "system" fn(This, usize) -> HRESULT>(device, 0x258);
        let before = page_pools().live.len();
        let backing = Memory::zeroed(2 * KIB_64, KIB_64).unwrap();
        let base = backing.address();
        let mut keep = 0;
        assert_eq!(register(device, base, 1, &mut keep), S_OK);
        let mut previous = 0;
        for _ in 0..4096 {
            let mut handle = 0;
            assert_eq!(register(device, base + KIB_64, 1, &mut handle), S_OK);
            assert_ne!(handle, keep);
            assert_eq!(unregister(device, previous), E_INVALIDARG);
            assert_eq!(unregister(device, handle), S_OK);
            previous = handle;
        }
        assert_eq!(unregister(device, keep), S_OK);
        assert_eq!(page_pools().live.len(), before);
    }

    // Slot eviction's tests: memory stack by skornuta (skornuta/xorcist-memory-stack 57fb136,
    // GPL-3.0).

    /// The slot eviction line says nothing while nothing happened, and what
    /// was let go, made again and given up when something did (#955).
    #[test]
    #[cfg(windows)]
    fn the_slot_eviction_line_tells_what_eviction_did() {
        let mut last = [0; 8];
        let cumulative = [3, 12_000_000, 7, 2, 1, 50, 1, 0];
        assert_eq!(eviction_delta(&mut last, cumulative), cumulative);
        assert_eq!(eviction_delta(&mut last, cumulative), [0; 8]);
        assert_eq!(last, cumulative);
        assert_eq!(slot_evict_text([0; 8], [1, 5, 2, 40]), None);
        // 50 tenths of a second away for the two made again.
        let text = slot_evict_text([3, 12_000_000, 7, 2, 1, 50, 1, 0], [1, 5, 2, 40]).unwrap();
        for part in [
            "3 host copies",
            "(12.0 MB)",
            "7 slots put back",
            "2 let go before and made again",
            "1 of them within 2 s",
            "away 2.5 s",
            "1 given up",
            "Evicting: yes",
            "40 idle-looking",
            "5 kept",
            "2 not to be taken",
        ] {
            assert!(text.contains(part), "{part:?} in {text:?}");
        }
        // Only made again, nothing let go this time: still told.
        assert!(slot_evict_text([0, 0, 0, 1, 0, 30, 0, 0], [0, 0, 0, 0]).is_some_and(|t| t.contains("Evicting: no")));
    }

    #[cfg(windows)]
    #[test]
    fn idle_detach_keeps_a_mapped_middle_page() {
        use crate::memcalls::sys::{MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 4096;
        // SAFETY: only operate on our own three-page test reservation.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            let middle = base.byte_add(PAGE);
            assert_eq!(VirtualAlloc(middle, PAGE, MEM_COMMIT, PAGE_READWRITE), middle);
            let mut owner = Some(7);
            assert_eq!(take_if_unmapped(base as usize, 3 * PAGE, &mut owner), None);
            assert_eq!(owner, Some(7));
            assert_ne!(VirtualFree(middle, PAGE, MEM_DECOMMIT), 0);
            assert_eq!(take_if_unmapped(base as usize, 3 * PAGE, &mut owner), Some(7));
            assert_eq!(owner, None);
            assert_ne!(VirtualFree(base, 0, MEM_RELEASE), 0);
        }
    }

    /// The look aside walks the table a part at a time: every entry once,
    /// in order, whatever the part's size, and an empty table in one part.
    #[test]
    fn the_table_is_walked_in_parts_every_entry_once() {
        let all: std::collections::BTreeSet<usize> = (0..10_000).map(|i| 0x1000 + i * 0x40).collect();
        for most in [1, 7, 4096, 10_000, 20_000] {
            let (mut seen, mut from, mut parts) = (Vec::new(), 0usize, 0);
            loop {
                let (part, next) = super::table_part(&all, from, most);
                assert!(part.len() <= most);
                seen.extend(part);
                parts += 1;
                match next {
                    Some(next) => from = next,
                    None => break,
                }
            }
            assert_eq!(seen, all.iter().copied().collect::<Vec<_>>(), "parts of {most}");
            assert!(parts <= all.len() / most + 1);
        }
        let (part, next) = super::table_part(&std::collections::BTreeSet::new(), 0, 16);
        assert!(part.is_empty() && next.is_none());
        // The highest address ends the walk.
        let top: std::collections::BTreeSet<usize> = [usize::MAX].into();
        assert_eq!(super::table_part(&top, 0, 1), (vec![usize::MAX], None));
    }

    /// A choice made aside is carried out only for textures still in the
    /// table: one freed since is kept (counted), never read.
    #[cfg(windows)]
    #[test]
    fn a_texture_freed_since_the_look_aside_is_left_alone() {
        use std::sync::atomic::Ordering::Relaxed;
        let job = super::SlotJob {
            need: 1 << 20,
            evict_idle_ms: 5000,
            frames: 4,
            frame: 100,
            cutoff: 50,
            protect_ms: super::PROTECT_MS,
            flush: 0,
        };
        let kept = super::SLOT_ASIDE[4].load(Relaxed);
        let gone = super::SLOT_ASIDE[3].load(Relaxed);
        // (An address no resource has: it must not be read.)
        let slot = crate::descriptor::EvictionSlot { heap: 0x30, heap_id: 1, index: 1, indexed: false, key: 1 };
        let victim = super::SlotVictim { at: 0x10, raw: 0x20, slots: vec![slot] };
        assert_eq!(super::slot_apply(vec![victim], &job, true), (0, 0));
        assert!(super::SLOT_ASIDE[4].load(Relaxed) > kept);
        assert_eq!(super::SLOT_ASIDE[3].load(Relaxed), gone);
    }

    #[cfg(windows)]
    #[test]
    fn slot_eviction_keeps_a_texture_when_a_descriptor_is_busy() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(4, 4, 28, 1);
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
        let raw = {
            let (host, _) = super::hosted(image, true).expect("test host texture");
            host.texture.as_raw() as usize
        };
        let r = super::resource(image);
        r.host.used.store(crate::host::moment().max(1), Relaxed);
        let job = super::SlotJob {
            need: 1,
            evict_idle_ms: 0,
            frames: 0,
            frame: 0,
            cutoff: 0,
            protect_ms: 0,
            flush: 0,
        };
        let result = crate::descriptor::with_texture_eviction_heap(|heap, host| {
            let _busy = host.lock_made_for_test(0);
            let slot = crate::descriptor::EvictionSlot { heap, heap_id: host.id(), index: 0, indexed: false, key: 0 };
            let victim = super::SlotVictim { at: image as usize, raw, slots: vec![slot] };
            super::slot_apply(vec![victim], &job, false)
        });
        let still_made = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            .is_some_and(|(host, _)| host.texture.as_raw() as usize == raw);
        assert_eq!(resource_release(image), 0);
        assert_eq!(result, (0, 0), "a busy descriptor must retain the host texture");
        assert!(still_made);
    }

    #[cfg(windows)]
    #[test]
    fn a_rewritten_texture_descriptor_survives_a_stale_eviction() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let make = || {
            let desc = texture(8, 8, 28, 2);
            let mut title = null;
            assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut title), S_OK);
            title
        };
        // The same host object can also survive a rewrite to a different mip.
        let mip1 = [28, 4, 0x1688, 0, 1, 1, 0, 0, 0, 0];
        for same_texture in [false, true] {
            let original = make();
            let replacement = if same_texture { original } else { make() };
            let (result, preserved) = crate::descriptor::with_texture_eviction_heap(|heap, host| {
                let handle = crate::descriptor::heap(heap as This).start;
                crate::descriptor::create_srv(null, original, null.cast(), handle);
                assert!(host.mirror(0, handle, true).is_some());
                let raw = {
                    let (texture, _) = super::hosted(original, false).expect("first host texture");
                    assert_eq!(host.shows(0, &texture.texture), Some(true));
                    texture.texture.as_raw() as usize
                };
                let before = crate::descriptor::record_at(handle).unwrap();
                let found = host.slots_showing(&std::collections::HashSet::from([raw]), 0, 0);
                assert_eq!(found.len(), 1);
                let (index, _, key, _, _, _) = found[0];
                let slot = crate::descriptor::EvictionSlot { heap, heap_id: host.id(), index, indexed: false, key };
                let victim = super::SlotVictim { at: original as usize, raw, slots: vec![slot] };

                let next_view: *const [u32; 10] = if same_texture { &mip1 } else { null.cast() };
                crate::descriptor::create_srv(null, replacement, next_view, handle);
                assert!(host.mirror(0, handle, true).is_some());
                assert_ne!(crate::descriptor::record_at(handle).unwrap(), before);
                super::resource(original).host.used.store(crate::host::moment().max(1), Relaxed);
                let job = super::SlotJob { need: 1, evict_idle_ms: 0, frames: 0, frame: 0, cutoff: 0, protect_ms: 0, flush: 0 };
                let result = super::slot_apply(vec![victim], &job, false);
                let (texture, _) = super::hosted(replacement, false).expect("replacement host texture");
                let preserved = host.texture_slot_made_from(0, handle)
                    && host.shows(0, &texture.texture) == Some(true);

                let [_, view, generation] = crate::descriptor::record_at(handle).unwrap();
                let current = crate::descriptor::EvictionSlot {
                    heap,
                    heap_id: host.id(),
                    index: 0,
                    indexed: false,
                    key: u64::from(generation) << 32 | u64::from(view),
                };
                let replacement_raw = texture.texture.as_raw() as usize;
                host.make_again(0);
                assert!(!host.made(0));
                assert_eq!(host.shows(0, &texture.texture), Some(true));
                assert_eq!(crate::descriptor::evict_slots(replacement as usize, replacement_raw, std::slice::from_ref(&current), 0), (0, true));
                assert!(host.mirror(0, handle, true).is_some());
                assert_eq!(crate::descriptor::evict_slots(replacement as usize, replacement_raw, &[current], 0), (1, false));
                assert!(!host.made(0));
                (result, preserved)
            });
            if !same_texture {
                assert_eq!(resource_release(replacement), 0);
            }
            assert_eq!(resource_release(original), 0);
            assert_eq!((result, preserved), ((0, 0), true), "same texture: {same_texture}");
        }
    }

    /// Between the lines nothing starts; over the high one eviction starts
    /// and takes the excess over the low one, a capped step at a time, until
    /// the card is under the low one.
    #[test]
    fn slot_eviction_starts_high_and_stops_low() {
        let (high, low, cap) = (850, 750, 50);
        // Idle between the lines: nothing.
        assert_eq!(slot_plan(false, 800, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, 850, high, low, cap), (false, 0));
        // Over the high line: on, down toward the low one, capped.
        assert_eq!(slot_plan(false, 900, high, low, cap), (true, 50));
        assert_eq!(slot_plan(false, 860, high, low, cap), (true, 50));
        // On, between the lines: it goes on (the line it stops at is the low one).
        assert_eq!(slot_plan(true, 800, high, low, cap), (true, 50));
        assert_eq!(slot_plan(true, 770, high, low, cap), (true, 20));
        // Under the low line: off, and it stays off until the high one again.
        assert_eq!(slot_plan(true, 750, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, 840, high, low, cap), (false, 0));
    }

    /// #3829's figures (RTX 4060 Ti 8 GB, budget 6,910 MB): the queue said
    /// "no room" at 5,365 MB against its line of 5,272 MB while eviction,
    /// without what is kept for card copies (115 MB) and render targets
    /// (629 MB), saw 4,621 MB against its start line of 76 % and never
    /// started. Counted as the queue counts it, it starts.
    #[test]
    fn slot_eviction_starts_where_the_queue_says_no_room() {
        let mb = |v: u64| v << 20;
        let (budget, used, free, kept) = (mb(6910), mb(5494), mb(873), mb(115 + 629));
        let line = mb(5272);
        let settings = (85, 75, mb(256));
        let queue = counted_use(used, free, kept);
        assert_eq!(queue, mb(5365));
        assert!(queue >= line, "the queue says no room");
        let (on, _) = slot_plan_for_queue(false, budget, counted_use(used, free, 0), settings, line, false);
        assert!(!on, "without what is kept, eviction stays off");
        let (on, need) = slot_plan_for_queue(false, budget, queue, settings, line, true);
        assert!(on, "counted as the queue counts it, eviction starts");
        assert_eq!(need, mb(256), "capped at a pass's bytes");
    }

    #[test]
    fn slot_eviction_can_open_room_at_the_exact_byte_line() {
        let mb = |n: u64| n << 20;
        // A 50% texture room setting is supported. The 256 MiB face
        // headroom puts the queue below the minimum percentage for eviction.
        let budget = mb(6910);
        let line = room_line_for(budget, Some(50), false, false) - mb(256);
        let settings = (85, 75, mb(256));
        assert_eq!(
            slot_plan_for_queue(false, budget, line, settings, line, false),
            (false, 0),
        );
        assert_eq!(
            slot_plan_for_queue(false, budget, line - 1, settings, line, true),
            (false, 0),
        );
        assert_eq!(
            slot_plan_for_queue(false, budget, line, settings, line, true),
            (true, mb(256)),
        );
        let stop = line - 1 - budget / 100 * 6;
        assert_eq!(
            slot_plan_for_queue(true, budget, stop + mb(32), settings, line, true),
            (true, mb(32)),
        );
        assert_eq!(
            slot_plan_for_queue(true, budget, stop, settings, line, true),
            (false, 0),
        );
    }

    #[test]
    fn the_frame_ring_says_the_frame_at_a_time_back() {
        let ring: std::collections::VecDeque<(u64, u64)> = [(100, 1_000), (114, 2_000), (130, 3_000)].into();
        assert_eq!(frame_at(&ring, 2_500), Some(114));
        assert_eq!(frame_at(&ring, 3_000), Some(130));
        assert_eq!(frame_at(&ring, 999), None, "the ring does not reach back that far");
    }

    /// The oldest copies go first, until their bytes cover the need; the
    /// answer is sorted by address.
    #[test]
    fn the_oldest_copies_covering_the_need_go() {
        let copies = vec![(0x300, 30, 10), (0x100, 10, 10), (0x200, 20, 10), (0x400, 40, 10)];
        assert_eq!(oldest_covering(copies.clone(), 15), vec![0x100, 0x200]);
        assert_eq!(oldest_covering(copies.clone(), 10), vec![0x100]);
        assert_eq!(oldest_covering(copies.clone(), 0), Vec::<usize>::new());
        assert_eq!(oldest_covering(copies, 1000), vec![0x100, 0x200, 0x300, 0x400]);
    }

    /// A slot's table stamp is the frame plus one in 31 bits: "seen since
    /// the cutoff" holds for a frame after it, also across the wrap, and
    /// never for a slot never seen.
    #[test]
    fn a_slot_seen_by_a_table_after_the_cutoff_is_seen_since() {
        use crate::descriptor::host::seen_since;
        let stamp = |frame: u64| (frame as u32).wrapping_add(1) & 0x7fff_ffff;
        assert!(seen_since(stamp(1_000), 900, 1_010));
        assert!(!seen_since(stamp(900), 900, 1_010), "at the cutoff is not after it");
        assert!(!seen_since(stamp(800), 900, 1_010));
        assert!(!seen_since(0, 900, 1_010), "never seen");
        // The read bit set: the same.
        assert!(seen_since(stamp(1_000) | 1 << 31, 900, 1_010));
        // Across the 31-bit wrap.
        let top = (1u64 << 31) - 3;
        assert!(seen_since(stamp(top + 5), top, top + 10));
        assert!(!seen_since(stamp(top - 1), top, top + 10));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a Windows 11 hardware adapter with D3D11 Composition and D3D12 displayable sharing"]
    fn committed_guest_swap_resource_is_imported_by_composition() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HMODULE};
        use windows::Win32::Graphics::CompositionSwapchain::{CreatePresentationFactory, IPresentationFactory};
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
        use windows::Win32::Graphics::Direct3D11::*;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
        use windows::core::{Interface, PCWSTR};

        let host = crate::host::host().context("test requires a hardware D3D12 Host")?;
        // SAFETY: query a live adapter and construct a D3D11 device on exactly that adapter.
        let device = unsafe {
            let dxgi: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let adapter: IDXGIAdapter = dxgi.EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let mut device = None;
            D3D11CreateDevice(&adapter, D3D_DRIVER_TYPE_UNKNOWN, HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT, None, D3D11_SDK_VERSION, Some(&mut device), None, None)?;
            device.context("D3D11 did not return the same-adapter device")?
        };
        let importer: ID3D11Device1 = device.cast()?;
        // SAFETY: the official factory, manager and buffers use the live D3D11 device.
        let composition = unsafe {
            let factory: IPresentationFactory = CreatePresentationFactory(&device)?;
            ensure!(factory.IsPresentationSupported() != 0, "test requires native Composition support");
            factory.CreatePresentationManager()?
        };
        for (format, flags) in [
            (DXGI_FORMAT_B8G8R8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            (DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            (DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        ] {
            let desc = ResourceDesc { flags: flags.0 as u32, ..texture(64, 64, format.0 as u32, 1) };
            let mut guest = std::ptr::null();
            let hr = create_committed3(std::ptr::null(), &PROPERTIES, ALLOW_DISPLAY, &desc, 0,
                std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut guest);
            ensure!(hr == S_OK, "guest ALLOW_DISPLAY creation failed for {format:?}: {hr:#x}");
            let guest = Held(guest);
            let copy = host_copy(guest.get()).context("no native allocation for guest swap resource")?;
            ensure!(host_copy(guest.get()).is_some_and(|again| std::sync::Arc::ptr_eq(&again, &copy)),
                "repeated resolution replaced the display allocation");
            drop(guest);
            let mut heap = D3D12_HEAP_FLAGS::default();
            // SAFETY: the retained HostTexture holds the native allocation after guest Release.
            let opened: ID3D11Texture2D = unsafe {
                copy.texture.GetHeapProperties(None, Some(&mut heap))?;
                ensure!(heap.contains(D3D12_HEAP_FLAG_ALLOW_DISPLAY | D3D12_HEAP_FLAG_SHARED),
                    "{format:?} received an ordinary host heap: {heap:?}");
                let handle = host.device.CreateSharedHandle(&copy.texture, None, GENERIC_ALL.0, PCWSTR::null())?;
                let opened = importer.OpenSharedResource1(handle);
                CloseHandle(handle)?;
                opened?
            };
            let mut d3d11 = D3D11_TEXTURE2D_DESC::default();
            // SAFETY: check attributes on the imported texture, register it, then drop the
            // D3D12 owner to confirm the compositor's buffer keeps a live allocation.
            unsafe {
                opened.GetDesc(&mut d3d11);
                ensure!(d3d11.Format == format
                    && d3d11.MiscFlags & D3D11_RESOURCE_MISC_SHARED_DISPLAYABLE.0 as u32 != 0,
                    "the same-adapter import lost its displayable representation: {d3d11:?}");
                let buffer = composition.AddBufferFromResource(&opened)?;
                drop(opened);
                drop(copy);
                ensure!(buffer.IsAvailable()? != 0, "new composition buffer is busy before a presentation");
            }
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        Ok(())
    }

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // The six levels of a 256 x 256 R16 texture take 174,720 bytes.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(!made_with_view(&with(texture(256, 256, 57, 6), flags), MIB), "flags {flags:#x}");
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), 512 << 10));
        assert!(!made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), (512 << 10) - 1));
        // With a one-texel height, successive levels halve in size.
        let thin = with(texture(8192, 1, 57, 14), 0x4);
        assert!(!made_with_view(&thin, 24 << 10));
        assert!(made_with_view(&thin, 32 << 10));
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires XORCIST_D3D12_WARP=1 and a readback for 256x256f41"]
    fn only_addressable_textures_record_readbacks() {
        use xorcist_formats::texture::Swizzle;

        assert!(crate::switch::on("XORCIST_D3D12_WARP"));
        let adapter = crate::host::warp_adapter().expect("verified D3D12 software adapter");
        let host = crate::host::host().expect("D3D12 software device");
        // SAFETY: queries of the verified adapter and our live device.
        let (software, active) = unsafe { (adapter.GetDesc().unwrap().AdapterLuid, host.device.GetAdapterLuid()) };
        assert_eq!((active.HighPart, active.LowPart), (software.HighPart, software.LowPart));

        let null = std::ptr::null();
        let storage = vec![0u8; 256 * 256 * 4 + (64 << 10) + 256];
        let base = (storage.as_ptr() as usize).next_multiple_of(64 << 10);
        for (swizzle, bias, remap, records) in [
            (Swizzle::SW_4KB_S, 0, false, true),
            (Swizzle::SW_64KB_R_X, 0, false, true),
            (Swizzle::SW_64KB_R_X, 256, false, false),
            (Swizzle::SW_4KB_S, 0, true, false),
        ] {
            let desc = ResourceDesc { layout: 0x100 | swizzle.0, flags: 4, ..texture(256, 256, 41, 1) };
            let mut title = null;
            assert_eq!(
                create_at_address(null, (base + bias) as u64, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut title),
                S_OK
            );
            assert!(crate::texback::wanted(title));
            assert!(host_copy(title).is_some());
            let list = host.new_list().unwrap();
            list.texture_written(title);
            list.texture_written(title);
            if remap {
                let (_, at, size) = title_texture(title).unwrap();
                crate::texback::remapped(at, size);
            }
            list.close();
            assert_eq!(list.has_recorded_work(), records, "swizzle {}, bias {bias}, remap {remap}", swizzle.0);
            drop(list);
            assert_eq!(resource_release(title), 0);
        }
    }

    pub(super) fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    #[test]
    fn implicit_mip_chain_is_used_for_texture_subresources() {
        let null = std::ptr::null();
        for (desc, levels) in [
            (ResourceDesc { dimension: 2, depth_or_array_size: 64, ..texture(16, 1, 28, 0) }, 5),
            (ResourceDesc { depth_or_array_size: 3, ..texture(32, 24, 28, 0) }, 6),
            (ResourceDesc { dimension: TEXTURE_3D, depth_or_array_size: 32, ..texture(8, 4, 28, 0) }, 6),
            (texture(512, 256, 98, 0), 10),
        ] {
            let mut handle = null;
            assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut handle), S_OK);
            let mut returned = desc;
            resource_desc(handle, &mut returned);
            assert_eq!(returned.mip_levels, levels);
            if desc.dimension == 3 && desc.depth_or_array_size > 1 {
                let heap = heap(footprint(&desc).unwrap().size);
                let mut placed = null;
                assert_eq!(create_placed(null, heap, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
                resource_desc(placed, &mut returned);
                assert_eq!(returned.mip_levels, levels);
                #[cfg(windows)]
                if crate::host::host().is_some() {
                    let last = u32::from(levels) * u32::from(desc.depth_or_array_size) - 1;
                    assert_eq!(host_target(placed, last).map(|(_, sub)| sub), Some(last));
                    assert!(host_target(placed, last + 1).is_none());
                }
                assert_eq!(resource_release(placed), 0);
                slot::<Release>(heap, 0x10)(heap);
            }
            assert_eq!(resource_release(handle), 0);
        }
    }

    #[test]
    #[cfg(windows)]
    fn xor_layouts_are_addressed_at_a_block_boundary() {
        // SW_4KB_S always; the XOR modes (SW_64KB_R_X, SW_64KB_S_X) only at
        // a 64 KiB boundary.
        for (swizzle, bias, addressable) in [(0x105, 0, true), (0x11b, 0, true),
            (0x11b, 256, false), (0x119, 0, true), (0x119, 4096, false)] {
            let desc = ResourceDesc { layout: swizzle, flags: 4, ..texture(256, 256, 41, 1) };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 65536 + bias];
            let at = (memory.as_ptr() as usize).next_multiple_of(65536) + bias;
            let mut r = std::ptr::null();
            assert_eq!(create_at_address(std::ptr::null(), at as u64, &desc, 0,
                std::ptr::null(), &PAGEABLE_IIDS[0], &mut r), object::S_OK);
            let destination = title_texture(r).map(|(layout, base, extent)| (layout.addressable(), base, extent));
            assert_eq!(destination, Some((addressable, at, bytes)), "layout {swizzle:#x}, {bias} bytes off");
            assert_eq!(resource_release(r), 0);
        }
    }

    /// A texture made for want of room keeps the small levels only: a
    /// 2048x2048 BC7 chain (a byte a texel) within 256 KiB starts at a
    /// 256x256 level or smaller, never at level 0, and is one the host can
    /// have as level 0; a texture of one level is not cut.
    #[test]
    fn a_small_copy_keeps_only_the_small_levels() {
        const BC7: u32 = 98;
        let desc = texture(2048, 2048, BC7, 12);
        let base = small_base(&desc, 256 << 10);
        assert!((3..12).contains(&base), "base {base}");
        assert_eq!(base, base_level(&desc, base), "a level the host can begin at");
        let layout = &texture_layout(&desc).expect("a console layout").planes[0].layout;
        assert!(layout.bytes_from(read_from(layout, base)) <= 256 << 10);
        assert!(small_base(&desc, 64 << 10) >= base, "less room, smaller copy");
        assert_eq!(small_base(&texture(2048, 2048, BC7, 1), 256 << 10), 0);
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// Only a resource made at an address the title mapped can lose its
    /// memory while it lives (`crate::texture::staged` asks only of those).
    #[test]
    fn only_resources_at_a_title_address_may_lose_their_memory() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        assert!(!at_title_address(committed));
        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        assert!(!at_title_address(placed));
        let title = vec![0u8; KIB_64 as usize];
        let mut at = null;
        assert_eq!(
            create_at_address(null, title.as_ptr() as u64, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut at),
            S_OK
        );
        assert!(at_title_address(at));
        assert!(!at_title_address(null));
        for r in [committed, placed, at, heap] {
            slot::<Release>(r, 0x10)(r);
        }
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    /// The newer description has the host's C layout: the mip region right
    /// after the flags, 64 bytes in all, so an array of them is read at the
    /// stride the caller wrote it with.
    #[cfg(windows)]
    #[test]
    fn newer_descriptions_have_the_host_layout() {
        use std::mem::offset_of;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1;
        assert_eq!(size_of::<ResourceDesc1>(), size_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(
            offset_of!(ResourceDesc1, flags),
            offset_of!(D3D12_RESOURCE_DESC1, Flags)
        );
        assert_eq!(
            offset_of!(ResourceDesc1, mip_region),
            offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion)
        );
    }

    /// Two newer descriptions, laid out one after another as a C array:
    /// both are read whole, and placed as the plain ones are.
    #[test]
    fn newer_descriptions_place_as_the_plain_ones() {
        let newer = |d: ResourceDesc| ResourceDesc1 {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            layout: d.layout,
            flags: d.flags,
            mip_region: [0; 3],
        };
        let plain = [buffer(100), texture(256, 256, 28, 0)];
        let descs = plain.map(newer);
        let no_info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let (mut want, mut got) = (no_info, no_info);
        allocation_info(&mut want, std::ptr::null(), 0, 2, plain.as_ptr());
        let mut each = [AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        }; 2];
        allocation_info2(&mut got, std::ptr::null(), 0, 2, descs.as_ptr(), each.as_mut_ptr());
        assert_eq!(got, want);
        assert_eq!(each[0].offset, 0);
        assert_eq!(each[1].offset, KIB_64);
        assert_eq!(each[1].size, footprint(&plain[1]).unwrap().size);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn upload_footprints_add_the_base_after_placing_bc7_mips() {
        let desc = texture(32, 20, 98, 3);
        // Native GetCopyableFootprints places this BC7 chain at relative
        // offsets 0, 1536 and 2560 regardless of the caller's buffer offset.
        for base in [0, 256, 512, 513] {
            let mut layouts = [NO_FOOTPRINT; 3];
            let mut total = 0;
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                3,
                base,
                layouts.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            assert_eq!(layouts.map(|l| l.offset), [base, base + 1536, base + 2560]);
            assert_eq!(total, 2848);
        }
    }

    #[test]
    fn footprint_size_only_is_independent_of_the_upload_buffer_base() {
        let desc = texture(32, 20, 98, 3);
        let mut total = 0;
        copyable_footprints(
            std::ptr::null(),
            &desc,
            1,
            2,
            256,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        );
        // Two mips require 576 bytes, then 448 bytes of padding, then 288 bytes.
        assert_eq!(total, 1312);
    }

    #[test]
    fn packed_rgb_copy_footprints_keep_whole_horizontal_pairs() {
        // Native GetCopyableFootprints for a 6x3 texture at byte 256.
        for format in [68, 69] {
            let desc = texture(6, 3, format, 3);
            let mut layouts = [NO_FOOTPRINT; 3];
            let (mut rows, mut sizes, mut total) = ([0; 3], [0; 3], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                3,
                256,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );
            assert_eq!(layouts.map(|l| (l.width, l.height)), [(6, 3), (4, 1), (2, 1)]);
            assert_eq!(layouts.map(|l| l.offset), [256, 1280, 1792]);
            assert_eq!(rows, [3, 1, 1]);
            assert_eq!(sizes, [12, 8, 4]);
            assert_eq!(total, 1540);
            let odd = PlacedFootprint { width: 3, height: 3, ..layouts[0] };
            assert_eq!(odd.bytes(), Some(520));
            assert_eq!(odd.host_rows().unwrap().1, [768, 8, 3, 256]);

            // The one-texel-wide second mip still uses four bytes per row.
            let chain = texture(2, 13_000, format, 2);
            assert_eq!(footprint(&chain).unwrap().size, 2 * KIB_64);
        }
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn host_texture_oom_cools_down_then_recovers() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::Error;

        // Isolate the renderer-wide OOM backoff from parallel test windows.
        const CHILD: &str = "XORCIST_TEST_HOST_TEXTURE_OOM";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "resource::tests::host_texture_oom_cools_down_then_recovers",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("XORCIST_LAZY_TEXTURES", "1")
                .env("XORCIST_TEXTURE_POOL", "0")
                .env("XORCIST_STAGING_POOL", "0")
                .env("XORCIST_GPU_DETILE", "0")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let new_image = || {
            let null = std::ptr::null();
            let mut image = null;
            assert_eq!(
                create_committed(
                    null,
                    &PROPERTIES,
                    0,
                    &texture(4, 4, 28, 1),
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut image
                ),
                S_OK
            );
            Held(image)
        };
        let image = new_image();
        let first = hosted_with(image.get(), true, true, |_, _, _, _, _| {
            Err(Error::from_hresult(E_OUTOFMEMORY))
        });
        assert!(
            host_waits(image.get()),
            "the temporarily refused texture lost its waiting slots"
        );
        assert!(first.is_err());
        assert!(
            hosted_with(image.get(), true, true, |_, _, _, _, _| panic!(
                "retried during cooldown"
            ))
            .is_err()
        );
        let required = new_image();
        assert!(hosted_with(required.get(), true, true, |_, _, _, _, _| {
            Err(Error::from_hresult(E_OUTOFMEMORY))
        }).is_err());
        if let Some(host) = crate::host::host() {
            let copy = sparse_texture_copy(required.get()).unwrap().expect("demand retry reached the adapter");
            assert!(std::sync::Arc::ptr_eq(&copy, &made_copy(required.get()).unwrap()));

            let desc = ResourceDesc { layout: 0x102, ..texture(16, 16, 28, 1) };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 256];
            let address = (memory.as_ptr() as u64).next_multiple_of(256);
            let mut placed = std::ptr::null();
            assert_eq!(create_at_address(std::ptr::null(), address, &desc, 0, std::ptr::null(),
                &PAGEABLE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            let list = host.new_list().unwrap();
            crate::residency::allocation_error(&Error::from_hresult(E_OUTOFMEMORY));
            crate::texture::upload_from_view(&list, placed.get(), 0, false);
            assert!(!crate::texture::upload_listed(&list, placed.get(), 0));
            crate::texture::upload_from_view(&list, placed.get(), 0, true);
            assert!(crate::texture::upload_listed(&list, placed.get(), 0));
        }
        let stop = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while crate::residency::upload_refused() {
            assert!(std::time::Instant::now() < stop);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if crate::host::host().is_some() {
            let copy = host_copy(image.get()).expect("a later allocation should reach the adapter");
            assert!(std::sync::Arc::ptr_eq(
                &copy,
                &made_copy(image.get()).unwrap()
            ));
            assert!(!host_waits(image.get()));
        }
        let invalid = new_image();
        let rejected = hosted_with(invalid.get(), true, true, |_, _, _, _, _| {
            Err(Error::from_hresult(E_INVALIDARG))
        });
        assert!(matches!(rejected, Ok(None)));
        assert!(!host_waits(invalid.get()));
        assert!(matches!(
            hosted_with(invalid.get(), true, false, |_, _, _, _, _| panic!(
                "retried bad desc"
            )),
            Ok(None)
        ));
    }

    #[cfg(windows)]
    #[test]
    fn native_upload_rebases_guest_placement_and_checks_span_and_pitch() {
        let guest = PlacedFootprint { offset: 256, format: 28, width: 4, height: 4, depth: 2, row_pitch: 256 };
        let (native, bytes) = guest.native_upload().unwrap();
        assert_eq!((guest.offset, native.Offset, native.Footprint.RowPitch, bytes), (256, 0, 256, 1808));
        assert!(PlacedFootprint { row_pitch: 12, ..guest }.bytes().is_none());
        assert!(PlacedFootprint { row_pitch: 128, ..guest }.native_upload().is_none());
        assert!(PlacedFootprint { width: 0, ..guest }.native_upload().is_none());
        assert!(PlacedFootprint { offset: u64::MAX - 256, ..guest }.native_upload().is_none());
        assert!(PlacedFootprint { height: u32::MAX, depth: u32::MAX, ..guest }.bytes().is_none());
    }

    #[cfg(windows)]
    #[test]
    fn readback_regions_preserve_row_and_slice_offsets() {
        let footprint = PlacedFootprint { offset: 512, format: 28, width: 8, height: 5, depth: 4, row_pitch: 256 };
        let (host, bytes, offset, rows) = footprint.readback_region([3, 1, 1], [2, 2, 2]).unwrap();
        assert_eq!((host.Footprint.Width, host.Footprint.Height, host.Footprint.Depth, host.Footprint.RowPitch), (2, 2, 2, 256));
        assert_eq!((bytes, offset, rows.row, rows.rows, rows.depth), (1024, 2060, 8, 2, 2));
        assert_eq!((rows.pitch, rows.slice_pitch, rows.guest_bytes()), (256, 1280, 1544));
        assert!(footprint.readback_region([7, 0, 0], [2, 1, 1]).is_none());
        assert!(footprint.readback_region([0, 1, 1], [1, 0, 1]).is_none());
        assert!(PlacedFootprint { offset: u64::MAX - 1, ..footprint }.readback_region([0; 3], [1; 3]).is_none());

        let bc1 = PlacedFootprint { offset: 0, format: 71, width: 12, height: 8, depth: 1, row_pitch: 24 };
        let (_, _, offset, rows) = bc1.readback_region([4, 4, 0], [4, 4, 1]).unwrap();
        assert_eq!((offset, rows.row, rows.rows), (32, 8, 1));
        assert!(bc1.readback_region([2, 0, 0], [4, 4, 1]).is_none());
        for logical in 1..=3 {
            let (host, _, _, rows) = bc1.readback_region([0; 3], [logical, logical, 1]).unwrap();
            assert_eq!((host.Footprint.Width, host.Footprint.Height, rows.row, rows.rows), (4, 4, 8, 1));
        }

        let packed = PlacedFootprint { format: 68, width: 5, height: 3, row_pitch: 12, ..bc1 };
        let (_, _, offset, rows) = packed.readback_region([2, 1, 0], [3, 2, 1]).unwrap();
        assert_eq!((offset, rows.row, rows.rows), (16, 8, 2));
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        const GUEST_OFFSET: usize = 256;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer((1024 + GUEST_OFFSET) as u64),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the source buffer covers the footprint and its placement prefix.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024 + GUEST_OFFSET) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: PlacedFootprint { offset: GUEST_OFFSET as u64, ..rows },
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        // A small source box updates just two texels on each of two rows in the guest buffer.
        let mut destination = null;
        assert_eq!(create_committed(null, &PROPERTIES, 0, &buffer(2048), 0, null.cast(), iid, &mut destination), S_OK);
        let (output, _) = buffer_bytes(destination).unwrap();
        // SAFETY: the newly created buffer owns all 2048 bytes until the GPU work has landed.
        unsafe { std::ptr::write_bytes(output, 0xa5, 2048) };
        let destination_location = Location { resource: destination, kind: 1, footprint: PlacedFootprint { width: 8, height: 8, ..rows } };
        let source_box = [1u32, 1, 0, 3, 3, 1];
        slot::<Copy>(list, 0x80)(list, &destination_location, 0, 0, 0, &to, source_box.as_ptr().cast());
        // A null box copies the full 4x4 source into a different corner of the larger footprint.
        slot::<Copy>(list, 0x80)(list, &destination_location, 3, 3, 0, &to, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let image_copy = host_copy(image).unwrap();
        let host_image = &image_copy.texture;
        let back = host.new_list().unwrap();
        let before = image_copy.state.swap(0x800, std::sync::atomic::Ordering::Relaxed);
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&image_copy) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            if before != 0x800 {
                crate::barstat::rb(&back.list, &[crate::host::transition(
                    host_image, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[GUEST_OFFSET + at..GUEST_OFFSET + at + 16], "row {row}");
        }
        let mut expected = [0xa5; 2048];
        for line in 0..2 {
            let from = GUEST_OFFSET + (1 + line) * 256 + 4;
            expected[line * 256..line * 256 + 8].copy_from_slice(&bytes[from..from + 8]);
        }
        for line in 0..4 {
            let from = GUEST_OFFSET + line * 256;
            let to = (3 + line) * 256 + 12;
            expected[to..to + 16].copy_from_slice(&bytes[from..from + 16]);
        }
        // SAFETY: the queue and all readback work completed before the check.
        let actual = unsafe { std::slice::from_raw_parts(output, 2048) };
        assert_eq!(actual.iter().zip(expected).position(|(a, b)| *a != b), None, "guest readback changed an unrelated byte or lost a copied texel");
        object::release(destination);
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `XORCIST_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            crate::barstat::rb(l, &[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            crate::barstat::rb(l, &[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            crate::barstat::rb(l, &[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            crate::barstat::rb(l, &[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            crate::barstat::rb(l, &[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            crate::barstat::rb(l, &[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            crate::barstat::rb(l, &[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            crate::barstat::rb(l, &[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            crate::barstat::rb(l, &[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            crate::barstat::rb(l, &[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        let _ = draw_depth_classes(1);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a D3D12 device and depth-plane twins"]
    fn depth_array_draw_keeps_the_first_slices_view() {
        draw_depth_classes(257).expect("requires a D3D12 device and depth-plane twins");
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 depth/stencil planes and DXC"]
    fn depth_and_stencil_seed_their_twins_after_dsv_clears() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_UINT,
            DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        };
        let host = crate::host::host().context("native depth twin host")?;
        let null = std::ptr::null();
        const SUBRESOURCES: u32 = 4;
        let format_support = |format| -> anyhow::Result<_> {
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
            // SAFETY: the structure matches the exact feature query.
            unsafe { host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), std::mem::size_of_val(&support) as u32,
            ) }?;
            Ok(support)
        };
        let stencil_store = format_support(DXGI_FORMAT_R8_UINT)?.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
        for (format, dsv_format, bytes) in [
            (118, DXGI_FORMAT_D24_UNORM_S8_UINT, 2usize),
            (20, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 4usize),
        ] {
            let stencil_format = if bytes == 2 { DXGI_FORMAT_X24_TYPELESS_G8_UINT } else { DXGI_FORMAT_X32_TYPELESS_G8X24_UINT };
            let fused = stencil_store && format_support(stencil_format)
                .is_ok_and(|s| s.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD));
            let before = TWINS[3].load(std::sync::atomic::Ordering::Relaxed);
            let desc = ResourceDesc { flags: 6, depth_or_array_size: 2, mip_levels: 2, ..texture(8, 8, format, 1) };
            let mut depth = null;
            assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32,
                null.cast(), &RESOURCE_IIDS[0], &mut depth), S_OK);
            let _depth = Held(depth);
            let source = host_resource(depth).context("host depth/stencil")?;
            let twin = super::twin(depth).context("depth/stencil twin")?;
            let plane = &twin.plane.as_ref().context("depth plane twin")?.texture;
            let make_readback = |texture: &ID3D12Resource| -> anyhow::Result<_> {
                let mut layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); SUBRESOURCES as usize];
                let mut size = 0;
                // SAFETY: layouts has one element for each subresource of this single-plane texture.
                unsafe { host.device.GetCopyableFootprints(
                    &texture.GetDesc(), 0, SUBRESOURCES, 0, Some(layouts.as_mut_ptr()), None, None, Some(&mut size),
                ) };
                Ok((host.read_back_buffer(size).context("twin readback")?, layouts))
            };
            let depth_read = make_readback(plane)?;
            let stencil_read = make_readback(&twin.colour.texture)?;
            let consume = host.new_list()?;
            assert!(consume.twin_use(depth, true, false));
            // SAFETY: both twins enter the list in UAV state. The recorded
            // prelude seeds them if the Direct writer dirtied their planes.
            unsafe {
                for (texture, (out, layouts)) in [(plane, &depth_read), (&twin.colour.texture, &stencil_read)] {
                    let before = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    consume.list.ResourceBarrier(&[crate::host::transition(texture, before, copy)]);
                    for (subresource, fp) in layouts.iter().enumerate() {
                        let src = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource as u32 },
                        };
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(out),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
                        };
                        consume.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                    }
                    consume.list.ResourceBarrier(&[crate::host::transition(texture, copy, before)]);
                }
            }
            consume.close();
            let generations = if bytes == 2 { 3 } else { 2 };
            for generation in 0..generations {
                let mut classes = match generation {
                    0 => [0u16, 1, 257, 65535],
                    1 => [65534u16, 128, 32768, 0],
                    _ => [129u16, 33, 17, 7],
                };
                let zs = classes.map(|n| f32::from(n) * f32::from_bits(0x3780_0080));
                let stencils = [17u8, 49, 171, 235].map(|n| n ^ (generation as u8 * 31));
                let writer = host.new_list()?;
                assert!(writer.twin_use(depth, false, true));
                crate::list::ensure_state(&writer, depth, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
                for i in 0..SUBRESOURCES {
                    let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: dsv_format, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: i % 2, FirstArraySlice: i / 2, ArraySize: 1 },
                        },
                        ..Default::default()
                    };
                    let at = host.dsv(source, Some(&view));
                    // SAFETY: an open Direct list and a DSV of exactly one subresource.
                    unsafe { writer.list.ClearDepthStencilView(at, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                        zs[i as usize], stencils[i as usize], None) };
                }
                let shader_case = if generation == 2 {
                    let pipeline = depth_twin_rmw_fixture(host)?;
                    let mut heap = null;
                    let heap_iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49,
                        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
                    let heap_desc = [0u32, 1, 1, 0, 0, 0, 0, 0];
                    assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap), S_OK);
                    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() },
                        },
                    };
                    let at = crate::descriptor::heap(heap).start;
                    crate::descriptor::create_uav(null, depth, null, (&raw const uav).cast(), at);
                    let mut state = crate::draw::State::default();
                    state.set_pipeline(pipeline);
                    state.set_heaps(&[heap]);
                    state.set_table(true, 1, at);
                    state.dispatch(&writer, 1, 1, 1, 0);
                    classes[0] ^= 1;
                    Some((pipeline, heap))
                } else {
                    None
                };
                writer.close();
                for replay in 0..2 {
                    if replay == 0 {
                        host.execute(&[&writer, &consume]);
                    } else {
                        host.execute(&[&consume]);
                    }
                    crate::host::settle_for_fence();
                    for (texture, (out, layouts), element_bytes) in [
                        ("depth", &depth_read, bytes), ("stencil", &stencil_read, 1),
                    ] {
                        let mut data = std::ptr::null_mut();
                        // SAFETY: the consuming submission has retired, and footprints define the readback bounds.
                        unsafe {
                            out.Map(0, None, Some(&mut data))?;
                            for (i, fp) in layouts.iter().enumerate() {
                                let expected = match element_bytes {
                                    1 => &stencils[i].to_le_bytes()[..],
                                    2 => &classes[i].to_le_bytes()[..],
                                    _ => &zs[i].to_bits().to_le_bytes()[..],
                                };
                                for row in 0..fp.Footprint.Height as usize {
                                    let offset = fp.Offset as usize + row * fp.Footprint.RowPitch as usize;
                                    let span = std::slice::from_raw_parts(data.cast::<u8>().add(offset),
                                        fp.Footprint.Width as usize * element_bytes);
                                    assert!(span.chunks_exact(element_bytes).all(|texel| texel == expected),
                                        "{texture} format {format} generation {generation} subresource {i}: expected {expected:?}, got {:?}", &span[..element_bytes]);
                                }
                            }
                            out.Unmap(0, None);
                        }
                    }
                }
                if let Some((pipeline, heap)) = shader_case {
                    for object in [pipeline, heap] {
                        crate::object::slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                    }
                }
            }
            let stencil_copy_passes = TWINS[3].load(std::sync::atomic::Ordering::Relaxed) - before;
            assert_eq!(stencil_copy_passes == 0, fused, "stencil preparation must follow the adapter's format capabilities");
            eprintln!("depth/stencil format {format}: {generations} DSV generations and unchanged replays reached all four depth and stencil twin subresources; stencil staging passes: {stencil_copy_passes}");
            if bytes == 2 {
                eprintln!("same-list DSV clear -> guest depth UAV RMW: class 129 became 128 without changing the stencil");
            }
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        Ok(())
    }

    #[cfg(windows)]
    fn depth_twin_rmw_fixture(host: &crate::host::Host) -> anyhow::Result<This> {
        use windows::Win32::Graphics::Direct3D12::*;
        let dxil = crate::hlsl::dxc_compile_for("depth twin same-list RMW", r#"
cbuffer Slot : register(b0) { uint descriptorOffset; };
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    RWTexture2DArray<uint> twin = ResourceDescriptorHeap[descriptorOffset / 32];
    twin[id] = twin[id] ^ 1;
}
"#, "main", "cs_6_6")?;
        // SAFETY: the blob contains the root signature and lives through PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &dxil)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        Ok(crate::pipeline::compute_twin_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Depth twin RMW".into(), state: String::new(),
        }, dxil))
    }

    #[cfg(windows)]
    fn draw_depth_classes(slices: u16) -> Option<()> {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let host = crate::host::host()?;
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            depth_or_array_size: slices,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let _owner = Held(depth);
        let host_depth = host_resource(depth).unwrap();
        let plane = twin_plane_resource(depth)?;
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 2048];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
            // All other slices match the class-65 draw at every texel.
            pattern[1024 + at..1026 + at].copy_from_slice(&65u16.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(pattern.len() as u64).unwrap();
        // SAFETY: the buffer's mapping, as large as the pattern.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, pattern.len()) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            crate::barstat::rb(l, &[moved(plane, written, dest)]);
            for slice in 0..u32::from(slices) {
                let mut layer = whole(plane);
                layer.Anonymous.SubresourceIndex = slice;
                let mut footprint = rows_of(53);
                footprint.Offset = if slice == 0 { 0 } else { 1024 };
                l.CopyTextureRegion(&layer, 0, 0, 0, &rows(&upload, footprint), None);
            }
            crate::barstat::rb(l, &[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { ArraySize: 1, ..Default::default() },
                },
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                crate::barstat::rb(l, &[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            crate::barstat::rb(l, &[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        let coverage: [u8; 16] = std::array::from_fn(|i| read[i / 4 * 256 + i % 4]);
        // SAFETY: the CPU has finished reading the mapped bytes.
        unsafe { readback.Unmap(0, Some(&D3D12_RANGE::default())) };
        let expected = CLASSES.map(|class| if matches!(class, 65 | 129) { 255 } else { 0 });
        assert_eq!(coverage, expected, "slice zero of {slices}");
        Some(())
    }

    #[test]
    fn depth_metadata_requires_private_allocation_or_a_physical_codec() {
        let null = std::ptr::null();
        let mut depth = ResourceDesc { flags: 2, ..texture(64, 64, 40, 1) };
        assert_eq!(guest_htile(&depth), Some(true));
        assert!(private_depth_backing(PROPERTIES, 0, false));
        assert!(!private_depth_backing(PROPERTIES, 0, true));
        assert!(!private_depth_backing(PROPERTIES, 1, false));
        assert!(!private_depth_backing(HeapProperties { kind: 4, ..PROPERTIES }, 0, false));
        let mut output = null;
        assert_eq!(create_committed(null, &PROPERTIES, 1, &depth, 0, null.cast(), &RESOURCE_IIDS[0], &mut output),
            object::E_NOTIMPL);
        assert!(output.is_null());
        let heap = heap(4 * KIB_64);
        assert_eq!(create_placed(null, heap, 0, &depth, 0, null.cast(), &RESOURCE_IIDS[0], &mut output),
            object::E_NOTIMPL);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);
        let components = [KIB_64, 2 * KIB_64];
        output = std::ptr::dangling();
        assert_eq!(create_component_placed(null, components.as_ptr().cast(), &depth, 0,
            null.cast(), &RESOURCE_IIDS[0], &mut output), object::E_NOTIMPL);
        assert!(output.is_null());
        depth.mip_levels = 2;
        assert_eq!(guest_htile(&depth), Some(false));
        depth.layout = 1;
        assert_eq!(guest_htile(&depth), None);
        depth.flags |= texture::DENY_DEPTH_STENCIL_HTILE;
        assert_eq!(guest_htile(&depth), Some(false));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native GPU-only BatchX and D3D12 readback"]
    fn component_placed_x2_uses_the_same_gpu_va_across_remaps() -> anyhow::Result<()> {
        use anyhow::Context;
        const VA: u64 = 0x9d_0000_0000;
        const PAGE: u64 = crate::pagebuf::TILE;
        let host = crate::host::host().context("native D3D12 Host")?;
        let region = crate::gpu_va::reserve_gpu_buffer(VA, PAGE).context("guest GPU VA reservation")?;
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(2);
        let pattern = |seed: u8| (0..PAGE as usize).map(|i| (i as u8).wrapping_mul(13) ^ seed).collect::<Vec<_>>();
        let first = pattern(0x13);
        let second = pattern(0xc9);
        section.write(0, &first);
        section.write(PAGE as usize, &second);

        let null = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev: This = std::ptr::null();
        assert_eq!(crate::device::create(null, &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        type Place = extern "system" fn(This, *const u64, *const ResourceDesc1, u32, *const c_void, *const Iid, *mut This) -> HRESULT;
        let place = slot::<Place>(dev, 0x430);
        let desc = ResourceDesc1 {
            dimension: BUFFER, alignment: 0, width: PAGE, height: 1, depth_or_array_size: 1, mip_levels: 1,
            format: 0, sample_count: 1, sample_quality: 0, layout: 1, flags: 0, mip_region: [0; 3],
        };
        let mut out: This = std::ptr::null();
        assert_eq!(place(dev, &VA, &desc, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
        let placed = Held(out);
        let (resolved, size) = native_gpu_buffer(placed.get()).context("native buffer backing")?;
        assert_eq!(size, PAGE);
        assert_eq!(gpu_address(placed.get()), VA);
        assert!(std::sync::Arc::ptr_eq(resolved, &region));

        let readback = host.read_back(PAGE).context("component placement readback")?;
        let buffer = region.buffer().context("native reserved buffer")?;
        for (page, data) in [&first, &second].into_iter().enumerate() {
            crate::queue::map_native_test_page(VA, section.address(page * PAGE as usize));
            let list = host.new_list()?;
            // SAFETY: this ordered Direct copy uses the live reservation and readback.
            unsafe {
                list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(buffer)]);
                list.list.CopyBufferRegion(readback.resource(), 0, buffer, 0, PAGE);
            }
            list.close();
            host.execute(&[&list]);
            // SAFETY: the copy retired and wrote all bytes of the readback.
            assert_eq!(unsafe { std::slice::from_raw_parts(readback.data(), PAGE as usize) }, data.as_slice());
        }
        for unsupported in [ResourceDesc1 { flags: 2, ..desc }, ResourceDesc1 { mip_region: [1, 1, 1], ..desc }] {
            out = std::ptr::dangling();
            assert_eq!(place(dev, &VA, &unsupported, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut out), object::E_NOTIMPL);
            assert!(out.is_null());
        }
        object::release(dev);
        anyhow::ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        eprintln!("Gen9 X2 used one guest GPU VA and preserved both 64 KiB remap outputs");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a native adapter for private XMem MSAA writeback"]
    fn private_x1_msaa_clear_publishes_all_samples_through_shadow() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::memcalls::sys as mem;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT};
        use windows::core::Interface;

        struct GuestObject(This);
        impl Drop for GuestObject {
            fn drop(&mut self) {
                slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
            }
        }
        crate::console::set(crate::console::Console::SeriesS);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let host = crate::host::host().context("native D3D12 Host")?;
        let (adapter, software) = host.adapter_name().context("DXGI adapter")?;
        ensure!(!software, "expected a physical adapter");
        let thin = crate::list::thin::on();
        assert_eq!(thin, crate::list::thin::wanted());
        let span = 3 * KIB_64 as usize;
        let null: This = std::ptr::null();
        let iid = |guid: windows::core::GUID| crate::object::guid(guid.data1, guid.data2, guid.data3, guid.data4);

        // SAFETY: the test owns the VA and every resource and waits for
        // the producing queue before examining or releasing the backing.
        unsafe {
            let base = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT | 0x20_0000, mem::PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            crate::watch::title_xmem_committed(base as usize, span);
            crate::watch::title_write_watch_reserved(base as usize, span);
            std::ptr::write_bytes(base, 0x9b, span);
            let mut desc = ResourceDesc { flags: 2, layout: 0,
                sample_count: 4, ..texture(1, 1, 19, 1) };
            let mut device = null;
            assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), S_OK);
            let device = GuestObject(device);
            let mut resource = null;
            let x1 = slot::<extern "system" fn(This, u64, *const ResourceDesc, u32, *const c_void, *const Iid, *mut This) -> HRESULT>(device.0, 0x428);
            assert_eq!(x1(device.0, base as u64, &desc, 4, null.cast(), &RESOURCE_IIDS[0], &mut resource), S_OK);
            let physical = Held(resource);
            assert!(mapped_htile(physical.get()));
            assert_eq!(gpu_address(physical.get()), base as u64);
            assert!(std::slice::from_raw_parts(base, span).iter().all(|&byte| byte == 0x9b));
            drop(physical);

            desc.flags |= texture::DENY_DEPTH_STENCIL_HTILE;
            assert_eq!(x1(device.0, base as u64, &desc, 4, null.cast(), &RESOURCE_IIDS[0], &mut resource), S_OK);
            let resource = Held(resource);
            assert_eq!(gpu_address(resource.get()), base as u64);
            let planes = mapped_texture_planes(resource.get()).context("physical MSAA planes")?;
            assert!(planes.iter().all(|plane| plane.source.target.private_shadow().is_some()));

            let mut heap = null;
            let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
            let heap = GuestObject(heap);
            let handle = crate::descriptor::heap(heap.0).start;
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS, ..Default::default() };
            crate::descriptor::create_dsv(null, resource.get(), (&raw const dsv).cast(), handle);
            let mut allocator = null;
            let mut commands = null;
            assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
            let allocator = GuestObject(allocator);
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
            let commands = GuestObject(commands);
            let rect = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(commands.0, 0x198)(
                commands.0, handle, 3, 0.75, 0x3e, 1, &rect);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands.0, 0x48)(commands.0), S_OK);
            let mut queue = null;
            let mut fence = null;
            let queue_desc = [0u32; 4];
            assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), S_OK);
            let queue = GuestObject(queue);
            assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), S_OK);
            let fence = GuestObject(fence);
            slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &commands.0);
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, fence.0, 1), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(
                fence.0, 1, std::ptr::null_mut()), S_OK);
            let mut expected = vec![0x9b; span];
            for sample in 0..4 {
                let depth = planes[0].source.offset as usize
                    + planes[0].layout.sample_offset(0, 0, 0, 0, sample).expect("Gen9 depth offset") as usize;
                let stencil = planes[1].source.offset as usize
                    + planes[1].layout.sample_offset(0, 0, 0, 0, sample).expect("Gen9 stencil offset") as usize;
                expected[depth..depth + 4].copy_from_slice(&0.75f32.to_le_bytes());
                expected[stencil] = 0x3e;
            }
            let actual = std::slice::from_raw_parts(base, span);
            if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                anyhow::bail!("physical byte at {at:#x}: got {:#04x}, expected {:#04x}", actual[at], expected[at]);
            }
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 debug layer: {error}");
            }
            drop(commands);
            drop(resource);
            assert!(crate::watch::title_memory_free_with(base as usize, 0, true, ||
                mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0));

            let single_sample = ResourceDesc {
                flags: 2 | 0x0080_0000 | 0x0400_0000, width: 1280, height: 720, sample_count: 1, ..desc
            };
            let footprint = 5_046_272;
            let pixels = mem::VirtualAlloc(null.cast(), footprint, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).cast::<u8>();
            assert!(!pixels.is_null());
            crate::watch::title_xmem_committed(pixels as usize, footprint);
            std::ptr::write_bytes(pixels, 0x6d, footprint);
            let mut placed = null;
            assert_eq!(x1(device.0, pixels as u64, &single_sample, 6, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            assert!(mapped_htile(placed.get()));
            assert_eq!(mapped_texture_planes(placed.get()).context("physical single-sample planes")?
                .iter().map(|plane| plane.source.offset).collect::<Vec<_>>(), [131_072, 4_063_232]);
            // Gen9 enhanced texture barrier, as a little-endian array of
            // the four scopes, layouts, resource pointer, range and flags.
            let barrier = [0x20_0000_1000u64, 0x20_0000_0080, 0x4_0000_0006,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let undefined = [0x20_0000_0000u64, 0x20_8000_0000, 0x4_ffff_ffff,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let combined_read = [0x1020_0000_0020u64, 0xc0_0000_0020, 0x13_0000_0004,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let shader_read = [0x1000_0000_1020u64, 0x80_0000_00c0, 0x6_0000_0013,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let depth_plane_read = [0x1000_0000_1000u64, 0xc0_0000_0080, 0x13_0000_0006,
                placed.get() as u64, 1 << 32, 1 << 32, 1 << 32, 0];
            let depth_plane_shader = [0x1000_0000_1000u64, 0x80_0000_00c0, 0x6_0000_0013,
                placed.get() as u64, 1 << 32, 1 << 32, 1 << 32, 0];
            let release = [0x1000u64, 0x8000_0000_0000_0080, 0xffff_ffff_0000_0006,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let shader_scope = [0x10_0000_0080u64, 0x80_0000_0010];
            let groups = [0x1_0000_0000u64, shader_scope.as_ptr() as u64,
                0x1_0000_0001, barrier.as_ptr() as u64];
            let mut transition_list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut transition_list), S_OK);
            let transition_list = GuestObject(transition_list);
            slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                transition_list.0, 2, groups.as_ptr().cast());
            // Read the same physical allocation before the logical UNDEFINED
            // transition. The prior access and clear share one native Execute.
            let backing = physical_fast_clear_range(placed.get()).context("private HTile backing")?;
            let witness = host.read_back(4).context("pre-clear HTile witness")?;
            let destination = witness.resource().clone();
            assert!(crate::list::external(transition_list.0, Box::new(move |list| {
                list.defer_native_read(backing.clone());
                let source = backing.target.buffer().expect("private HTile buffer");
                let enhanced = list.list7().expect("enhanced buffer access");
                let sync = D3D12_BARRIER_SYNC_COPY;
                let access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
                crate::list::native_buffer_access(enhanced, source, sync, access, false);
                list.list.CopyBufferRegion(&destination, 0, source, backing.offset, 4);
                crate::list::native_buffer_access(enhanced, source, sync, access, true);
                list.keep(&destination);
                list.keep(source);
                true
            })));
            let group = [0x1_0000_0001u64, undefined.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                transition_list.0, 1, group.as_ptr().cast());
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
            crate::descriptor::create_dsv(null, placed.get(), (&raw const dsv).cast(), handle);
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(transition_list.0, 0x198)(
                transition_list.0, handle, 3, 0.75, 7, 0, null.cast());
            let group = [0x1_0000_0001u64, combined_read.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                transition_list.0, 1, group.as_ptr().cast());
            let group = [0x1_0000_0001u64, shader_read.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                transition_list.0, 1, group.as_ptr().cast());
            for plane in [&depth_plane_read, &depth_plane_shader] {
                let group = [0x1_0000_0001u64, plane.as_ptr() as u64];
                slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                    transition_list.0, 1, group.as_ptr().cast());
            }
            let group = [0x1_0000_0001u64, release.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(transition_list.0, 0x490)(
                transition_list.0, 1, group.as_ptr().cast());
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(transition_list.0, 0x48)(transition_list.0), S_OK);
            slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &transition_list.0);
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, fence.0, 2), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(
                fence.0, 2, std::ptr::null_mut()), S_OK);
            assert_eq!(std::slice::from_raw_parts(witness.data(), 4), &[0x6d; 4]);
            let mut expected = vec![0x6d; footprint];
            let range = physical_fast_clear_range(placed.get()).context("private HTile clear interval")?;
            for word in expected[..range.bytes as usize].chunks_exact_mut(4) {
                let old = u32::from_le_bytes(word.try_into().unwrap());
                word.copy_from_slice(&((old & !0xfffff33f) | 0xbffc0000).to_le_bytes());
            }
            let actual = std::slice::from_raw_parts(pixels, footprint);
            if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                anyhow::bail!("private fast clear byte at {at:#x}: got {:#04x}, expected {:#04x}", actual[at], expected[at]);
            }
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 transition debug layer: {error}");
            }
            drop(transition_list);

            let mut writer = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut writer), S_OK);
            let writer = GuestObject(writer);
            let group = [0x1_0000_0001u64, undefined.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(writer.0, 0x490)(writer.0, 1, group.as_ptr().cast());
            let depth_bits = 0x3f12_3457;
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(writer.0, 0x198)(
                writer.0, handle, 3, f32::from_bits(depth_bits), 7, 0, null.cast());
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(writer.0, 0x48)(writer.0), S_OK);
            assert!(range.target.private_shadow().is_some());

            let twin = host_copy(placed.get()).context("ordered physical depth native DSV")?;
            let vs = crate::hlsl::dxc_compile_for("ordered physical depth Draw", r#"
[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0.375, 1);
}
"#, "main", "vs_6_0")?;
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &vs)?;
            let target = placed.get() as usize;
            let record_draw = |write_stencil: bool| -> anyhow::Result<GuestObject> {
                let mut commands = null;
                assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                    &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
                let commands = GuestObject(commands);
                let face = D3D12_DEPTH_STENCILOP_DESC {
                    StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                    StencilPassOp: if write_stencil { D3D12_STENCIL_OP_REPLACE } else { D3D12_STENCIL_OP_KEEP },
                    StencilFunc: if write_stencil { D3D12_COMPARISON_FUNC_ALWAYS } else { D3D12_COMPARISON_FUNC_EQUAL },
                };
                let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(), ..Default::default()
                    },
                    DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: (!write_stencil).into(), DepthWriteMask: if write_stencil {
                            D3D12_DEPTH_WRITE_MASK_ZERO
                        } else { D3D12_DEPTH_WRITE_MASK_ALL },
                        DepthFunc: D3D12_COMPARISON_FUNC_LESS, StencilEnable: true.into(), StencilReadMask: u8::MAX,
                        StencilWriteMask: if write_stencil { u8::MAX } else { 0 }, FrontFace: face, BackFace: face,
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    DSVFormat: dsv.Format,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                })?;
                let root = root.clone();
                assert!(crate::list::external(commands.0, Box::new(move |list| {
                    let resource = target as This;
                    let (reads, writes, limit) = if write_stencil { (2, 2, 4) } else { (3, 1, 8) };
                    let pass = list.plan_physical_depth_draw(resource, &dsv, reads, writes).expect("ordered writable DSV");
                    list.prepare_mapped_depth(resource, Some(&dsv), None, Some(pass));
                    crate::list::ensure_state(list, resource, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
                    let texture = host_copy(resource).expect("ordered Draw DSV");
                    let native_dsv = host.dsv(&texture.texture, Some(&dsv));
                    list.keep(&root);
                    list.keep(&pso);
                    list.list.SetGraphicsRootSignature(&root);
                    list.list.SetPipelineState(&pso);
                    list.list.OMSetRenderTargets(0, None, false, Some(&native_dsv));
                    list.list.OMSetStencilRef(0xa5);
                    list.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 1280.0, Height: 720.0, MaxDepth: 1.0, ..Default::default() }]);
                    list.list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: limit, bottom: limit }]);
                    list.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    list.list.DrawInstanced(3, 1, 0, 0);
                    list.mapped_depth_written();
                    list.flush_mapped_depth();
                    true
                })));
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands.0, 0x48)(commands.0), S_OK);
                Ok(commands)
            };
            let stencil_draw = record_draw(true)?;
            let depth_draw = record_draw(false)?;

            let both_formats = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT];
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })?;
            let mut srv_handle = heap.GetCPUDescriptorHandleForHeapStart();
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            for (plane, format) in both_formats.into_iter().enumerate() {
                host.device.CreateShaderResourceView(&twin.texture, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1, PlaneSlice: plane as u32, ..Default::default()
                    } },
                }), srv_handle);
                srv_handle.ptr += step;
            }
            let cs = crate::hlsl::compile_compute("ordered physical depth SRVs", r#"
Texture2D<float> depth : register(t0);
Texture2D<uint2> stencil : register(t1);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2)), UAV(u0)")]
[numthreads(3,1,1)]
void main(uint id : SV_DispatchThreadID) {
    int3 at = int3(id == 0 ? uint2(1,1) : id == 1 ? uint2(5,5) : uint2(1279,719), 0);
    output.Store2(id * 8, uint2(asuint(depth.Load(at)), stencil.Load(at).g));
}
"#)?;
            let cs_root: ID3D12RootSignature = host.device.CreateRootSignature(0, &cs)?;
            let cs_pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&cs_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
                ..Default::default()
            })?;
            let output = host.read_back(24).context("ordered physical depth SRV readback")?;
            let readback = output.resource().clone();
            let gpu = host.uav_buffer_now(24).context("ordered SRV output")?;
            let mut reader = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut reader), S_OK);
            let reader = GuestObject(reader);
            let other = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(!other.is_null());
            crate::watch::title_xmem_committed(other as usize, span);
            let other_start = other as u64;
            assert!(crate::list::external(reader.0, Box::new(move |list| {
                let resource = target as This;
                let backing = physical_htile_backing(resource).expect("physical depth placement");
                assert!(list.check_legacy_draw_attachment(other_start, span as u64, std::iter::once(backing.clone())));
                assert!(!list.check_legacy_draw_attachment(backing.target.address(), backing.bytes, std::iter::once(backing)));
                for (plane, format) in both_formats.into_iter().enumerate() {
                    let view = [format.0 as u32, D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32,
                        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, plane as u32, 0, 0, 0];
                    assert!(!list.admit_physical_depth_srv(resource, &view, false));
                    assert!(list.admit_physical_depth_srv(resource, &view, true));
                }
                crate::list::ensure_state(list, resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
                let enhanced = list.list7().expect("physical depth SRV barriers");
                crate::list::native_buffer_access(enhanced, &gpu, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, false);
                let table = heap.GetGPUDescriptorHandleForHeapStart();
                list.keep(&heap);
                list.keep(&cs_root);
                list.keep(&cs_pso);
                list.keep(&gpu);
                list.keep(&readback);
                list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.list.SetComputeRootSignature(&cs_root);
                list.list.SetPipelineState(&cs_pso);
                list.list.SetComputeRootDescriptorTable(0, table);
                list.list.SetComputeRootUnorderedAccessView(1, gpu.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
                crate::list::native_buffer_access(enhanced, &gpu, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
                crate::list::native_copy_barrier(enhanced, &gpu, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                list.list.CopyBufferRegion(&readback, 0, &gpu, 0, 24);
                crate::list::native_copy_barrier(enhanced, &gpu, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                true
            })));
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(reader.0, 0x48)(reader.0), S_OK);
            let ordered = [writer.0, stencil_draw.0, depth_draw.0, reader.0];
            let mut ordered_fence = null;
            assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut ordered_fence), S_OK);
            let ordered_fence = GuestObject(ordered_fence);
            let mut stamp = 0;
            let execute = slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50);
            let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80);
            let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(ordered_fence.0, 0x48);
            let planes = mapped_texture_planes(placed.get()).context("ordered physical depth planes")?;
            let htile_spans = htile_active_spans(placed.get()).context("ordered physical HTile words")?;
            for split in [false, true, true] {
                let before = crate::host::submissions().0;
                let batches: Vec<_> = if split { ordered.chunks(1).collect() } else { vec![ordered.as_slice()] };
                for batch in batches {
                    execute(queue.0, batch.len() as u32, batch.as_ptr());
                    // A guest signal keeps the Execute boundaries visible without a CPU wait.
                    stamp += 1;
                    assert_eq!(signal(queue.0, ordered_fence.0, stamp), S_OK);
                }
                assert_eq!(wait(ordered_fence.0, stamp, std::ptr::null_mut()), S_OK);
                if split {
                    assert!(crate::host::submissions().0 >= before + ordered.len() as u64);
                }
                let gpu = std::slice::from_raw_parts(output.data().cast::<u32>(), 6);
                assert_eq!(gpu, [0.375f32.to_bits(), 0xa5, depth_bits, 7, depth_bits, 7]);
                // Gen9 Raw Expanded, MaxBase, with the original VRS bits.
                let expected_htile = (0x6d6d6d6d & !0xfffff33f) | 0xfffff30f;
                for at in htile_spans.iter().cloned().flat_map(|span| span.step_by(4)) {
                    let word = pixels.add((range.offset + at) as usize).cast::<u32>().read_unaligned();
                    assert_eq!(word, expected_htile, "physical HTile at {at:#x}");
                }
                for (x, y, depth, stencil) in [(1, 1, 0.375f32.to_bits(), 0xa5), (5, 5, depth_bits, 7), (1279, 719, depth_bits, 7)] {
                    let sample = |plane: &MappedTexturePlane| {
                        let offset = plane.layout.sample_offset(0, x, y, 0, 0).expect("ordered tiled sample");
                        pixels.add((plane.source.offset + offset) as usize)
                    };
                    assert_eq!(sample(&planes[0]).cast::<u32>().read_unaligned(), depth, "physical depth sample ({x}, {y})");
                    assert_eq!(sample(&planes[1]).read(), stencil, "physical stencil sample ({x}, {y})");
                }
            }
            eprintln!("{adapter}, Thin={thin}: Clear -> stencil Draw -> depth Draw -> both SRVs, one Execute and two repeats with distinct Executes");
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 ordered physical depth debug layer: {error}");
            }
            drop(reader);
            drop(depth_draw);
            drop(stencil_draw);
            drop(writer);
            assert!(crate::watch::title_memory_free_with(other_start as usize, 0, true, ||
                mem::VirtualFree(other, 0, mem::MEM_RELEASE) != 0));
            drop(placed);
            assert!(crate::watch::title_memory_free_with(pixels as usize, 0, true, ||
                mem::VirtualFree(pixels.cast(), 0, mem::MEM_RELEASE) != 0));

            let mut section = crate::gpu_va::OrdinarySectionFixture::new(4);
            let section_offset = KIB_64 as usize;
            let span = 3 * section_offset;
            let at = section.alias_address() + KIB_64;
            let mut image = vec![0x51; span];
            section.write(section_offset, &image);
            let section_desc = ResourceDesc { flags: 0x0180_0002, width: 128, height: 128, ..single_sample };
            let mut placed = null;
            assert_eq!(x1(device.0, at, &section_desc, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            assert_eq!(gpu_address(placed.get()), at);
            let backing = physical_htile_backing(placed.get()).context("section-backed physical HTile")?;
            image[section_offset] = 0x72;
            section.write(2 * section_offset, &[0x72]);
            let copy = host.new_list()?;
            let readback = host.read_back(span as u64).context("section-backed X1 readback")?;
            let barriers = copy.list7().context("section-backed X1 barriers")?;
            let native = backing.target.buffer().context("section-backed X1 native buffer")?;
            copy.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
            crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            copy.list.CopyBufferRegion(readback.resource(), 0, native, 0, span as u64);
            crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            copy.defer_native_read(backing);
            copy.close();
            host.execute(&[&copy]);
            assert_eq!(std::slice::from_raw_parts(readback.data(), span), &image);
            assert_eq!(std::slice::from_raw_parts(at as *const u8, span), &image);
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 section-backed X1 debug layer: {error}");
            }

            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
            crate::descriptor::create_dsv(null, placed.get(), (&raw const dsv).cast(), handle);
            let htile = stencil_fast_clear_range(placed.get()).context("section HTile clear interval")?;
            let mut clear_list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut clear_list), S_OK);
            let clear_list = GuestObject(clear_list);
            let barrier = [0x20_0000_0000u64, 0x20_8000_0000, 0x4_ffff_ffff,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let group = [0x1_0000_0001u64, barrier.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(clear_list.0, 0x490)(
                clear_list.0, 1, group.as_ptr().cast());
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(clear_list.0, 0x198)(
                clear_list.0, handle, 2, 0.0, 0xa5, 0, null.cast());
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(clear_list.0, 0x48)(clear_list.0), S_OK);
            for value in 3..=4 {
                slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &clear_list.0);
                assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, fence.0, value), S_OK);
                assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(
                    fence.0, value, std::ptr::null_mut()), S_OK);
                assert_eq!(htile.published_stencil_clear(), Some(0xa5));
            }
            for word in image[..htile.bytes as usize].chunks_exact_mut(4) {
                let old = u32::from_le_bytes(word.try_into().unwrap());
                word.copy_from_slice(&(old & !0x330).to_le_bytes());
            }
            assert_eq!(std::slice::from_raw_parts(at as *const u8, span), &image);
            // A CPU write through the source mapping must replace the exact
            // clear stamp, even though the placed texture uses its alias.
            image[0] = 0xff;
            section.write(section_offset, &[image[0]]);
            host.execute(&[&copy]);
            assert_eq!(std::slice::from_raw_parts(readback.data(), span), &image);
            assert_eq!(htile.published_stencil_clear(), None);
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 stencil fast-clear debug layer: {error}");
            }

            let expand = host.new_list()?;
            let backing = physical_htile_backing(placed.get()).context("physical stencil placement")?;
            let root_address = section.address(0);
            let root = crate::shadow::find(root_address, 1).context("legacy section root shadow")?;
            let read_bytes = 16;
            let alias = crate::inplace::section_runs(at as usize, read_bytes).context("physical stencil alias")?;
            assert!(!backing.target.disjoint_section(&alias));
            expand.mapped_draw_bindings(Some(backing), Vec::new(), || {
                expand.check_stencil_root_read(&root, root_address, read_bytes as u64);
                true
            });
            crate::gpudetile::clear_stencil_metadata(&expand, host, htile.clone(), 0xa5)?;
            let stencil_srv = [DXGI_FORMAT_X32_TYPELESS_G8X24_UINT.0 as u32, D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 1, 0, 0, 0];
            assert!(expand.prepare_physical_depth_srv(placed.get(), &stencil_srv));
            expand.prepare_mapped_depth(placed.get(), Some(&dsv), Some(true), None);
            let twin = host_copy(placed.get()).context("physical stencil native DSV")?;
            let native_dsv = host.dsv(&twin.texture, Some(&dsv));
            let region = RECT { left: 3, top: 4, right: 12, bottom: 11 };
            expand.list.ClearDepthStencilView(native_dsv, D3D12_CLEAR_FLAG_STENCIL, 0.0, 0xa7, Some(&[region]));
            expand.mapped_depth_written();
            expand.flush_mapped_depth();
            assert!(expand.prepare_physical_depth_srv(placed.get(), &stencil_srv));
            expand.close();
            host.execute(&[&expand]);
            let spans = htile_active_spans(placed.get()).context("active HTile words")?;
            for word in image[..htile.bytes as usize].chunks_exact_mut(4) {
                let old = u32::from_le_bytes(word.try_into().unwrap());
                word.copy_from_slice(&(old & !0x330).to_le_bytes());
            }
            for range in spans.iter() {
                for word in image[range.start as usize..range.end as usize].chunks_exact_mut(4) {
                    let old = u32::from_le_bytes(word.try_into().unwrap());
                    word.copy_from_slice(&(old | 0x300).to_le_bytes());
                }
            }
            let stencil = &mapped_texture_planes(placed.get()).context("section stencil plane")?[1];
            for y in 0..section_desc.height {
                for x in 0..section_desc.width as u32 {
                    let offset = stencil.layout.sample_offset(0, x, y, 0, 0).expect("stencil sample address");
                    image[(stencil.source.offset + offset) as usize] =
                        if (3..12).contains(&x) && (4..11).contains(&y) { 0xa7 } else { 0xa5 };
                }
            }
            let actual = std::slice::from_raw_parts(at as *const u8, span);
            if let Some((offset, (&actual, &expected))) = actual.iter().zip(&image).enumerate()
                .find(|(_, (actual, expected))| actual != expected)
            {
                anyhow::bail!("expanded stencil byte {offset:#x}: actual {actual:#x}, expected {expected:#x}");
            }
            assert_eq!(htile.published_stencil_clear(), None);
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 expanded stencil debug layer: {error}");
            }

            let mut scattered = crate::gpu_va::OrdinarySectionFixture::new(51);
            let page = KIB_64 as usize;
            let span = 49 * page;
            let mut expected = vec![0x9b; span];
            for (index, word) in expected[..page].chunks_exact_mut(4).enumerate() {
                let rate = index as u32 & 0x0f;
                let vrs = ((rate & 3) << 6) | ((rate >> 2) << 10);
                word.copy_from_slice(&((0xa5bc_923d & !0xcc0) | vrs).to_le_bytes());
            }
            expected[page..33 * page].fill(0xc3);
            let gap = vec![0x25; 2 * page];
            scattered.write(0, &expected[..page]);
            scattered.write(page, &gap);
            scattered.write(3 * page, &expected[page..]);
            let source = scattered.address(0) as *const u8;
            scattered.with_scattered_alias(|address| {
                let desc = ResourceDesc { flags: 0x0180_0002, width: 1024, height: 1024, format: 118, ..single_sample };
                let optimization = [118u32, 1.0f32.to_bits(), 0, 0, 0];
                let mut placed = null;
                assert_eq!(x1(device.0, address, &desc, u32::MAX, optimization.as_ptr().cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
                let placed = Held(placed);
                assert_eq!(gpu_address(placed.get()), address);
                let planes = mapped_texture_planes(placed.get()).context("scattered D16S8 sample planes")?;
                assert_eq!(planes[0].source.offset, KIB_64);
                assert_eq!(planes[1].source.offset, 33 * KIB_64);
                let backing = physical_htile_backing(placed.get()).context("scattered physical HTile")?;
                let check_physical = |wanted: &[u8], stage: &str| -> anyhow::Result<()> {
                    let copy = host.new_list()?;
                    let readback = host.read_back(span as u64).context("scattered X1 readback")?;
                    let barriers = copy.list7().context("scattered X1 barriers")?;
                    let native = backing.target.buffer().context("scattered X1 native buffer")?;
                    copy.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
                    crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                    copy.list.CopyBufferRegion(readback.resource(), 0, native, 0, span as u64);
                    crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                    copy.defer_native_read(backing.clone());
                    copy.close();
                    host.execute(&[&copy]);
                    let gpu = std::slice::from_raw_parts(readback.data(), span);
                    let scattered = std::slice::from_raw_parts(address as *const u8, span);
                    let contiguous = std::slice::from_raw_parts(source, span + gap.len());
                    for (view, actual, expected) in [("GPU", gpu, wanted),
                        ("scattered alias", scattered, wanted),
                        ("contiguous metadata", &contiguous[..page], &wanted[..page]),
                        ("contiguous gap", &contiguous[page..3 * page], gap.as_slice()),
                        ("contiguous samples", &contiguous[3 * page..], &wanted[page..]),
                    ] {
                        if let Some(at) = actual.iter().zip(expected).position(|(a, b)| a != b) {
                            anyhow::bail!("{stage}: {view} byte {at:#x}: got {:#04x}, expected {:#04x}", actual[at], expected[at]);
                        }
                    }
                    if let Some(error) = host.log_messages() {
                        anyhow::bail!("D3D12 scattered X1 debug layer: {error}");
                    }
                    Ok(())
                };
                check_physical(&expected, "before discard")?;

                let mut discard_list = null;
                assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                    &iid(ID3D12GraphicsCommandList::IID), &mut discard_list), S_OK);
                let discard_list = GuestObject(discard_list);
                let discard = [0x1000_0000_0000u64, 0x80_8000_0000, 0x6_ffff_ffff,
                    placed.get() as u64, u64::from(u32::MAX), 0, 0, 1];
                let group = [0x1_0000_0001u64, discard.as_ptr() as u64];
                slot::<extern "system" fn(This, u32, *const u8)>(discard_list.0, 0x490)(
                    discard_list.0, 1, group.as_ptr().cast());
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(discard_list.0, 0x48)(discard_list.0), S_OK);
                let submit = |commands: &GuestObject, value| {
                    slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &commands.0);
                    assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, fence.0, value), S_OK);
                    assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(
                        fence.0, value, std::ptr::null_mut()), S_OK);
                };
                submit(&discard_list, 5);
                // This is the runtime's documented conservative Expanded
                // representation for the descriptor's MaxBase precision.
                for word in expected[..page].chunks_exact_mut(4) {
                    let old = u32::from_le_bytes(word.try_into().unwrap());
                    word.copy_from_slice(&((old & 0xcc0) | 0xfffff30f).to_le_bytes());
                }
                check_physical(&expected, "after discard")?;
                let metadata = htile_discard(placed.get()).context("D16S8 metadata interval")?.metadata;
                assert_eq!(metadata.published_htile_write(), Some(crate::memory_content::HtileWrite::DiscardedExpanded));

                let stencil_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_X24_TYPELESS_G8_UINT;
                let native = host_copy(placed.get()).context("native D16S8 stencil view")?;
                let exact_depth = physical_d16_depth_copy(placed.get()).context("native D16S8 depth view")?;
                let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
                })?;
                host.device.CreateShaderResourceView(&native.texture, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: stencil_format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1, PlaneSlice: 1, ..Default::default()
                    } },
                }), heap.GetCPUDescriptorHandleForHeapStart());
                let start = heap.GetCPUDescriptorHandleForHeapStart();
                let second = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr
                    + host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize };
                host.device.CreateShaderResourceView(&exact_depth.texture, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1, ..Default::default()
                    } },
                }), second);
                let shader = crate::hlsl::compile_compute("D16S8 after physical activation", r#"
Texture2D<uint2> stencil : register(t0);
Texture2D<float> depth_samples : register(t1);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2)), UAV(u0)")]
[numthreads(2,1,1)]
void main(uint id : SV_DispatchThreadID) {
    int3 coord = int3(id == 0 ? uint2(17,9) : uint2(512,512), 0);
    output.Store2(id * 8, uint2(stencil.Load(coord).g, uint(round(depth_samples.Load(coord) * 65535.0))));
}
"#)?;
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root), CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len(),
                    }, ..Default::default()
                })?;
                let output = host.read_back(16).context("D16S8 sample readback")?;
                let readback = output.resource().clone();
                let gpu = host.uav_buffer_now(16).context("D16S8 sample output")?;
                let mut reader = null;
                assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                    &iid(ID3D12GraphicsCommandList::IID), &mut reader), S_OK);
                let reader = GuestObject(reader);
                let release = [0x1000u64, 0x8000_0000_0000_0080, 0xffff_ffff_0000_0006,
                    placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
                let activate = [0x1000_0000_0000u64, 0x80_8000_0000, 0x6_ffff_ffff,
                    placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
                for scope in [release, activate] {
                    let group = [0x1_0000_0001u64, scope.as_ptr() as u64];
                    slot::<extern "system" fn(This, u32, *const u8)>(reader.0, 0x490)(reader.0, 1, group.as_ptr().cast());
                }
                let title_resource = placed.get() as usize;
                let record_read = |reader: This| {
                    let (heap, root, pso, gpu, readback) = (heap.clone(), root.clone(), pso.clone(), gpu.clone(), readback.clone());
                    assert!(crate::list::external(reader, Box::new(move |list| {
                        let resource = title_resource as This;
                        let mut view = [120, D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32,
                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 1, 0, 0, 0];
                        assert!(list.admit_physical_depth_srv(resource, &view, true));
                        crate::list::ensure_state(list, resource, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
                        view[0] = 119;
                        view[6] = 0;
                        assert!(list.admit_physical_depth_srv(resource, &view, true));
                        list.keep(&heap);
                        list.keep(&root);
                        list.keep(&pso);
                        list.keep(&gpu);
                        list.keep(&readback);
                        let enhanced = list.list7().expect("physical sample barriers");
                        let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
                        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                        crate::list::native_buffer_access(enhanced, &gpu, scope, uav, false);
                        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                        list.list.SetComputeRootSignature(&root);
                        list.list.SetPipelineState(&pso);
                        list.list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
                        list.list.SetComputeRootUnorderedAccessView(1, gpu.GetGPUVirtualAddress());
                        list.list.Dispatch(1, 1, 1);
                        crate::list::native_buffer_access(enhanced, &gpu, scope, uav, true);
                        crate::list::native_copy_barrier(enhanced, &gpu, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                        list.list.CopyBufferRegion(&readback, 0, &gpu, 0, 16);
                        crate::list::native_copy_barrier(enhanced, &gpu, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                        true
                    })));
                };
                record_read(reader.0);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(reader.0, 0x48)(reader.0), S_OK);
                let data = || std::array::from_fn::<_, 4, _>(|index| output.data().cast::<u32>().add(index).read_unaligned());
                submit(&reader, 6);
                assert_eq!(data(), [0x9b, 0xc3c3, 0x9b, 0xc3c3]);

                let sections = crate::inplace::section_runs(source as usize, 4).context("contiguous HTile section")?;
                let [(identity, offset, 4)] = sections.as_slice() else { anyhow::bail!("expected one HTile section word") };
                let changed = 0x1234_544au32;
                source.cast_mut().cast::<u32>().write_unaligned(changed);
                identity.publish_content(*offset, 4).context("CPU alias HTile write")?;
                assert_eq!(metadata.published_htile_write(), None);
                expected[..4].copy_from_slice(&((changed & 0xcc0) | 0xfffff30f).to_le_bytes());
                let sample = planes[1].source.offset + planes[1].layout.sample_offset(0, 17, 9, 0, 0).expect("stencil sample address");
                expected[sample as usize] = 0x56;
                let at = source.add(sample as usize + gap.len());
                let sections = crate::inplace::section_runs(at as usize, 1).context("contiguous stencil section")?;
                let [(identity, offset, 1)] = sections.as_slice() else { anyhow::bail!("expected one stencil section byte") };
                at.cast_mut().write(0x56);
                identity.publish_content(*offset, 1).context("CPU alias stencil write")?;
                let sample = planes[0].source.offset + planes[0].layout.sample_offset(0, 17, 9, 0, 0).expect("depth sample address");
                expected[sample as usize..sample as usize + 2].copy_from_slice(&0x8123u16.to_le_bytes());
                let at = source.add(sample as usize + gap.len());
                let sections = crate::inplace::section_runs(at as usize, 2).context("contiguous depth section")?;
                let [(identity, offset, 2)] = sections.as_slice() else { anyhow::bail!("expected one depth sample") };
                at.cast_mut().cast::<u16>().write_unaligned(0x8123);
                identity.publish_content(*offset, 2).context("CPU alias depth write")?;
                submit(&discard_list, 7);
                check_physical(&expected, "after discard replay")?;
                assert_eq!(metadata.published_htile_write(), Some(crate::memory_content::HtileWrite::DiscardedExpanded));
                submit(&reader, 8);
                assert_eq!(data(), [0x56, 0x8123, 0x9b, 0xc3c3]);

                let mut clear_list = null;
                assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                    &iid(ID3D12GraphicsCommandList::IID), &mut clear_list), S_OK);
                let clear_list = GuestObject(clear_list);
                let to_write = [0x20_0000_1000u64, 0x20_0000_0080, 0x4_0000_0006,
                    placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
                let group = [0x1_0000_0001u64, to_write.as_ptr() as u64];
                slot::<extern "system" fn(This, u32, *const u8)>(clear_list.0, 0x490)(clear_list.0, 1, group.as_ptr().cast());
                let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(118),
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
                crate::descriptor::create_dsv(null, placed.get(), (&raw const dsv).cast(), handle);
                let clear = slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(clear_list.0, 0x198);
                clear(clear_list.0, handle, 1, 1.0, 0, 0, null.cast());
                clear(clear_list.0, handle, 2, 0.0, 0xe3, 0, null.cast());
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(clear_list.0, 0x48)(clear_list.0), S_OK);
                submit(&clear_list, 9);
                for word in expected[..page].chunks_exact_mut(4) {
                    let old = u32::from_le_bytes(word.try_into().unwrap());
                    word.copy_from_slice(&((old & 0xcc0) | 0xfffc0000).to_le_bytes());
                }
                assert_eq!(metadata.published_stencil_clear(), Some(0xe3));
                check_physical(&expected, "after separate depth and stencil clears")?;
                let mut after_clear = null;
                assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                    &iid(ID3D12GraphicsCommandList::IID), &mut after_clear), S_OK);
                let after_clear = GuestObject(after_clear);
                record_read(after_clear.0);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(after_clear.0, 0x48)(after_clear.0), S_OK);
                submit(&after_clear, 10);
                assert_eq!(data(), [0xe3, 0xffff, 0xe3, 0xffff]);
                drop(exact_depth);
                drop(native);
                drop(placed);
                submit(&after_clear, 11);
                assert_eq!(data(), [0xe3, 0xffff, 0xe3, 0xffff]);
                eprintln!("D16S8 sampling survived discard, an aliased sample write, full clears and guest Release");
                Ok(())
            })?;

            let desc = ResourceDesc { width: 16, height: 16, ..single_sample };
            let span = super::footprint(&desc).context("physical Draw allocation")?.size as usize;
            let mut section = crate::gpu_va::OrdinarySectionFixture::new((span / page) as u32 + 2);
            let at = section.alias_address() + KIB_64;
            let mut image = vec![0x6d; span + 2 * page];
            section.write(0, &image);
            let mut placed = null;
            assert_eq!(x1(device.0, at, &desc, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            crate::descriptor::create_dsv(null, placed.get(), (&raw const dsv).cast(), handle);
            let shader = crate::hlsl::dxc_compile_for("physical depth/stencil Draw fixture", r#"
[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0.375, 1);
}
"#, "main", "vs_6_0")?;
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let face = D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                StencilPassOp: D3D12_STENCIL_OP_REPLACE, StencilFunc: D3D12_COMPARISON_FUNC_EQUAL,
            };
            let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(), ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS, StencilEnable: true.into(),
                    StencilReadMask: 0x0f, StencilWriteMask: 0xf0, FrontFace: face, BackFace: face,
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: dsv.Format,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            })?;
            let mut draw_list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut draw_list), S_OK);
            let draw_list = GuestObject(draw_list);
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(draw_list.0, 0x198)(
                draw_list.0, handle, 3, 0.75, 0x37, 0, null.cast());
            let target = placed.get() as usize;
            assert!(crate::list::external(draw_list.0, Box::new(move |list| {
                let resource = target as This;
                let plan = list.plan_physical_depth_draw(resource, &dsv, 3, 3).expect("exact incoming Draw planes");
                list.prepare_mapped_depth(resource, Some(&dsv), None, Some(plan));
                crate::list::ensure_state(list, resource, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
                let texture = host_copy(resource).expect("physical Draw native DSV");
                let native_dsv = host.dsv(&texture.texture, Some(&dsv));
                list.keep(&root);
                list.keep(&pso);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.OMSetRenderTargets(0, None, false, Some(&native_dsv));
                list.list.OMSetStencilRef(0xb7);
                list.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 16.0, Height: 16.0, MaxDepth: 1.0, ..Default::default() }]);
                list.list.RSSetScissorRects(&[RECT { left: 3, top: 4, right: 12, bottom: 11 }]);
                list.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.mapped_depth_written();
                list.flush_mapped_depth();
                true
            })));
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(draw_list.0, 0x48)(draw_list.0), S_OK);
            let mut draw_fence = null;
            assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut draw_fence), S_OK);
            let draw_fence = GuestObject(draw_fence);
            slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &draw_list.0);
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, draw_fence.0, 1), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(draw_fence.0, 0x48)(
                draw_fence.0, 1, std::ptr::null_mut()), S_OK);
            let metadata = physical_fast_clear_range(placed.get()).context("physical Draw metadata range")?;
            let spans = htile_active_spans(placed.get()).context("physical Draw active HTile words")?;
            for word in image[page..page + metadata.bytes as usize].chunks_exact_mut(4) {
                let old = u32::from_le_bytes(word.try_into().unwrap());
                word.copy_from_slice(&((old & 0xcc0) | 0xbffc0000).to_le_bytes());
            }
            for range in spans.iter() {
                let active = crate::gpu_va::GpuRead { target: metadata.target.clone(),
                    offset: metadata.offset + range.start, bytes: range.end - range.start };
                assert_eq!(active.published_htile_write(), Some(crate::memory_content::HtileWrite::Expanded { planes: 3 }));
                for word in image[page + range.start as usize..page + range.end as usize].chunks_exact_mut(4) {
                    let old = u32::from_le_bytes(word.try_into().unwrap());
                    word.copy_from_slice(&((old & 0xcc0) | 0xfffff30f).to_le_bytes());
                }
            }
            let planes = mapped_texture_planes(placed.get()).context("physical Draw planes")?;
            for (index, plane) in planes.iter().enumerate() {
                let bytes = plane.layout.desc.element_bytes as usize;
                for y in 0..16 {
                    for x in 0..16 {
                        let inside = (3..12).contains(&x) && (4..11).contains(&y);
                        let offset = plane.layout.sample_offset(0, x, y, 0, 0).expect("physical Draw sample offset");
                        let begin = page + (plane.source.offset + offset) as usize;
                        let value = if index == 0 {
                            let depth = if inside { 0.375f32 } else { 0.75 };
                            depth.to_bits()
                        } else if inside { 0xb7 } else { 0x37 };
                        image[begin..begin + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
                    }
                }
            }
            for address in [section.address(0), at - KIB_64] {
                let actual = std::slice::from_raw_parts(address as *const u8, image.len());
                if let Some(offset) = actual.iter().zip(&image).position(|(a, b)| a != b) {
                    anyhow::bail!("physical Draw byte {offset:#x}: got {:#04x}, expected {:#04x}", actual[offset], image[offset]);
                }
            }
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 physical Draw debug layer: {error}");
            }

            let mut section = crate::gpu_va::OrdinarySectionFixture::new(77);
            let image = vec![0x19; footprint];
            section.write(0, &image);
            let address = section.address(0);
            let desc = ResourceDesc { flags: 0x0180_0006, height: 736, format: 19, ..single_sample };
            let mut placed = null;
            assert_eq!(x1(device.0, address, &desc, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            assert_eq!(gpu_address(placed.get()), address);
            assert!(mapped_htile(placed.get()) && depth_and_unordered(placed.get()));
            let depth = host_copy(placed.get()).context("physical D32S8 native DSV")?;
            let flags = depth.texture.GetDesc().Flags;
            assert!(flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
            assert!(!flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            assert_eq!(std::slice::from_raw_parts(address as *const u8, footprint), &image);
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 physical DSV/UAV placement debug layer: {error}");
            }

            let mut clear_fence = null;
            assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut clear_fence), S_OK);
            let clear_fence = GuestObject(clear_fence);
            let mut signal = 0;
            for (format, dsv_format, depth, word) in [(53, 55, 1.0, 0xfffc0000), (39, 40, 0.75, 0xbffc0000),
                (118, 118, 1.0, 0xfffc0000), (19, 20, 0.75, 0xbffc0000)]
            {
                let stencil = matches!(format, 19 | 118);
                let profiles = if stencil { &[2, 0x0180_0002, 0x0480_0002][..] } else { &[2, 0x0180_0002] };
                for &flags in profiles {
                    let desc = ResourceDesc { flags, width: 32, height: 8, format, ..single_sample };
                    let span = super::footprint(&desc).context("physical Clear allocation")?.size as usize;
                    let pixels = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).cast::<u8>();
                    assert!(!pixels.is_null());
                    crate::watch::title_xmem_committed(pixels as usize, span);
                    std::ptr::write_bytes(pixels, 0x8e, span);
                    let mut placed = null;
                    assert_eq!(x1(device.0, pixels as u64, &desc, 6, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
                    let placed = Held(placed);
                    let metadata = physical_fast_clear_range(placed.get()).context("physical Clear metadata")?;
                    let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(dsv_format),
                        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default()
                    };
                    crate::descriptor::create_dsv(null, placed.get(), (&raw const dsv).cast(), handle);
                    let mut expected = vec![0x8e; span];
                    let clears = if stencil { &[1, 2, 3][..] } else { &[1] };
                    for &planes in clears {
                        let mut list = null;
                        assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                            &iid(ID3D12GraphicsCommandList::IID), &mut list), S_OK);
                        let list = GuestObject(list);
                        let value = if planes == 3 { 0.0 } else { depth };
                        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(list.0, 0x198)(
                            list.0, handle, planes, value, 0xa5, 0, null.cast());
                        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list.0, 0x48)(list.0), S_OK);
                        slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &list.0);
                        signal += 1;
                        assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, clear_fence.0, signal), S_OK);
                        assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(clear_fence.0, 0x48)(
                            clear_fence.0, signal, std::ptr::null_mut()), S_OK);
                        let (mask, bits) = match planes {
                            1 => (0xfffff00f, word),
                            2 => (0x330, 0),
                            _ => (0xfffff33f, 0),
                        };
                        for sample in expected[..metadata.bytes as usize].chunks_exact_mut(4) {
                            let old = u32::from_le_bytes(sample.try_into().unwrap());
                            sample.copy_from_slice(&((old & !mask) | bits).to_le_bytes());
                        }
                        let actual = std::slice::from_raw_parts(pixels, span);
                        if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                            anyhow::bail!("physical Clear format={format}, flags={flags:#x}, planes={planes}, byte={at:#x}: actual={:#04x}, expected={:#04x}",
                                actual[at], expected[at]);
                        }
                    }
                    drop(placed);
                    assert!(crate::watch::title_memory_free_with(pixels as usize, 0, true, ||
                        mem::VirtualFree(pixels.cast(), 0, mem::MEM_RELEASE) != 0));
                }
            }
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D3D12 full HTile Clear profiles debug layer: {error}");
            }

            let d32 = ResourceDesc { flags: 0x0180_0002, ..texture(33, 19, 39, 1) };
            let span = super::footprint(&d32).context("D32 HTile footprint")?.size as usize;
            let pixels = mem::VirtualAlloc(null.cast(), span, mem::MEM_RESERVE | mem::MEM_COMMIT | 0x20_0000, mem::PAGE_READWRITE).cast::<u8>();
            assert!(!pixels.is_null());
            crate::watch::title_xmem_committed(pixels as usize, span);
            crate::watch::title_write_watch_reserved(pixels as usize, span);
            std::ptr::write_bytes(pixels, 0x6d, span);
            let optimization = [40u32, 0, 0, 0, 0];
            let mut placed = null;
            assert_eq!(x1(device.0, pixels as u64, &d32, u32::MAX, optimization.as_ptr().cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            let layout = mapped_texture_planes(placed.get()).context("D32 sample plane")?;
            let plane = &layout[0];
            let mut expected = vec![0x6d; span];
            let patterns = [0x80000000u32, 1, 0x3f7fffff, 0x7fc08000, 0xbf800000, 0x3f800001, 0x7f800000];
            for y in 0..d32.height {
                for x in 0..d32.width as u32 {
                    let value = patterns[(y * d32.width as u32 + x) as usize % patterns.len()];
                    let offset = plane.layout.sample_offset(0, x, y, 0, 0)
                        .map_err(|error| anyhow::anyhow!("D32 sample at ({x}, {y}): {error:?}"))?;
                    let at = (plane.source.offset + offset) as usize;
                    pixels.add(at).cast::<u32>().write_unaligned(value);
                    let retained = if value <= 0x3f800000 || value == 0x80000000 { value } else { 0x3f800000 };
                    expected[at..at + 4].copy_from_slice(&retained.to_le_bytes());
                }
            }
            let activation = htile_discard(placed.get()).context("D32 discard metadata")?;
            for word in expected[..activation.metadata.bytes as usize].chunks_exact_mut(4) {
                word.copy_from_slice(&(0x6d6d6d6du32 & 0x00000ff0).to_le_bytes());
            }
            for range in htile_active_spans(placed.get()).context("D32 active HTile words")?.iter() {
                for word in expected[range.start as usize..range.end as usize].chunks_exact_mut(4) {
                    word.copy_from_slice(&((0x6d6d6d6d & 0x00000ff0) | 0x0003f00fu32).to_le_bytes());
                }
            }
            let mut list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut list), S_OK);
            let list = GuestObject(list);
            let discard = [0x1000_0000_0000u64, 0x80_8000_0000, 0x6_ffff_ffff,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 1];
            let group = [0x1_0000_0001u64, discard.as_ptr() as u64];
            slot::<extern "system" fn(This, u32, *const u8)>(list.0, 0x490)(list.0, 1, group.as_ptr().cast());
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list.0, 0x48)(list.0), S_OK);
            slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &list.0);
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.0, 0x80)(queue.0, fence.0, 8), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(
                fence.0, 8, std::ptr::null_mut()), S_OK);
            let actual = std::slice::from_raw_parts(pixels, span);
            if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                anyhow::bail!("D32 discard byte {at:#x}: got {:#04x}, expected {:#04x}", actual[at], expected[at]);
            }
            if let Some(error) = host.log_messages() {
                anyhow::bail!("D32 discard debug layer: {error}");
            }
            drop(list);
            drop(placed);
            assert!(crate::watch::title_memory_free_with(pixels as usize, 0, true, ||
                mem::VirtualFree(pixels.cast(), 0, mem::MEM_RELEASE) != 0));
        }
        eprintln!("{adapter}, Series S, Thin={thin}: physical HTile placement preserved backing, and metadata-free X1 published all four depth/stencil samples");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 MSAA and ordinary XMem remapping"]
    fn mapped_msaa_clear_preserves_samples_across_remap() -> anyhow::Result<()> {
        crate::console::set(crate::console::Console::SeriesS);
        for samples in [2, 4, 8] {
            mapped_msaa_remap_fixture(samples)?;
        }
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 MSAA and ordinary XMem remapping"]
    fn mapped_msaa_clear_preserves_samples_across_remap_series_x() -> anyhow::Result<()> {
        crate::console::set(crate::console::Console::SeriesX);
        for samples in [2, 4, 8] {
            mapped_msaa_remap_fixture(samples)?;
        }
        Ok(())
    }

    #[cfg(windows)]
    fn mapped_msaa_remap_fixture(samples: u32) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let console = crate::console::current();
        let va = 0x9d_4000_0000 + u64::from(samples) * 4 * KIB_64
            + (u64::from(console == crate::console::Console::SeriesX) << 28);
        struct GuestObject(This);
        impl GuestObject {
            fn get(&self) -> This { self.0 }
        }
        impl Drop for GuestObject {
            fn drop(&mut self) {
                slot::<Release>(self.0, 0x10)(self.0);
            }
        }
        let host = crate::host::host().context("native D3D12 Host")?;
        let (adapter, software) = host.adapter_name().context("DXGI adapter identity")?;
        ensure!(!software, "MSAA remap requires a physical D3D12 device");
        let debug = host.device.cast::<ID3D12InfoQueue>().is_ok();
        if cfg!(feature = "diagnostics") && crate::switch::on("XORCIST_D3D12_DEBUG") {
            ensure!(debug, "requested D3D12 debug layer is unavailable");
        }
        let thin = crate::list::thin::on();
        assert_eq!(thin, crate::list::thin::wanted());
        eprintln!("{adapter}, {}, MSAA={samples}, Thin={thin}, D3D12 debug={debug}", console.name());
        let desc = ResourceDesc {
            flags: 2 | texture::DENY_DEPTH_STENCIL_HTILE,
            layout: 0x100 | texture::Swizzle::SW_64KB_Z_X.0,
            sample_count: samples,
            ..texture(7, 5, 19, 1)
        };
        let span = 2 * KIB_64;
        let _region = crate::gpu_va::reserve_gpu_uav_buffer(va, span).context("MSAA reservation")?;
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(4);
        let cpu = section.alias_address() as usize;
        let null: This = std::ptr::null();
        let iid = |guid: windows::core::GUID| {
            crate::object::guid(guid.data1, guid.data2, guid.data3, guid.data4)
        };
        let mut resource = null;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let dev = GuestObject(dev);
        type Place = extern "system" fn(This, u64, *const ResourceDesc1, u32, *const c_void, *const Iid, *mut This) -> HRESULT;
        let place = slot::<Place>(dev.get(), 0x428);
        let desc1 = ResourceDesc1 {
            dimension: desc.dimension, alignment: desc.alignment, width: desc.width, height: desc.height,
            depth_or_array_size: desc.depth_or_array_size, mip_levels: desc.mip_levels, format: desc.format,
            sample_count: desc.sample_count, sample_quality: desc.sample_quality, layout: desc.layout,
            flags: desc.flags, mip_region: [0; 3],
        };
        let with_htile = ResourceDesc1 { flags: 2, ..desc1 };
        assert_eq!(place(dev.get(), va, &with_htile, 4, null.cast(), &RESOURCE_IIDS[0], &mut resource), object::E_NOTIMPL);
        assert!(resource.is_null());
        assert_eq!(place(dev.get(), va, &desc1, 4, null.cast(), &RESOURCE_IIDS[0], &mut resource), S_OK);
        let resource = Held(resource);
        assert_eq!(gpu_address(resource.get()), va);
        let planes = mapped_texture_planes(resource.get()).context("physical MSAA planes")?;
        let mut heap = null;
        let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(),
            &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        let heap = GuestObject(heap);
        let handle = crate::descriptor::heap(heap.get()).start;
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS,
            ..Default::default()
        };
        crate::descriptor::create_dsv(null, resource.get(), (&raw const dsv).cast(), handle);
        let (mut allocator, mut commands) = (null, null);
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        let allocator = GuestObject(allocator);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator.get(), null,
            &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let commands = GuestObject(commands);
        // A partial clear must seed the untouched stencil samples from the
        // backing. A full stencil clear here would hide a broken stencil import.
        let rect = RECT { left: 1, top: 1, right: 4, bottom: 3 };
        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(commands.get(), 0x198)(
            commands.get(), handle, 3, 0.75, 0x3e, 1, &rect);
        let shader = crate::hlsl::dxc_compile_for("guest MSAA draw fixture", r#"
[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0.875, 1);
}
"#, "main", "vs_6_0")?;
        // SAFETY: the live shader blob and root signature outlive PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso = host.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                SampleMask: 0b0101,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(), MultisampleEnable: true.into(), ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
                ..Default::default()
            })?;
            (root, pso)
        };
        let pipeline = GuestObject(crate::pipeline::graphics_fixture(crate::pipeline::host::HostPipeline {
            compute: false, mesh: false, uses_depth_stencil: true, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped MSAA sample-mask fixture".into(), state: String::new(),
        }));
        let viewport = D3D12_VIEWPORT { Width: desc.width as f32, Height: desc.height as f32, MaxDepth: 1.0, ..Default::default() };
        let draw_rect = [2, 0, 5, 2];
        slot::<extern "system" fn(This, This)>(commands.get(), 0xc8)(commands.get(), pipeline.get());
        slot::<extern "system" fn(This, u32)>(commands.get(), 0xa0)(commands.get(), 4);
        slot::<extern "system" fn(This, u32, *const D3D12_VIEWPORT)>(commands.get(), 0xa8)(commands.get(), 1, &viewport);
        slot::<extern "system" fn(This, u32, *const [i32; 4])>(commands.get(), 0xb0)(commands.get(), 1, &draw_rect);
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(commands.get(), 0x190)(
            commands.get(), 0, std::ptr::null(), 0, &handle);
        slot::<extern "system" fn(This, u32, u32, u32, u32)>(commands.get(), 0x60)(commands.get(), 3, 1, 0, 0);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands.get(), 0x48)(commands.get()), S_OK);

        for generation in 0..2 {
            let backing = generation * span;
            let mut initial = vec![0x9b; span as usize];
            let mut expected = initial.clone();
            for (p, plane) in planes.iter().enumerate() {
                let bytes = plane.layout.desc.element_bytes as usize;
                for y in 0..desc.height {
                    for x in 0..desc.width as u32 {
                        for sample in 0..samples {
                            let at = p * KIB_64 as usize
                                + plane.layout.sample_offset(0, x, y, 0, sample).expect("Gen9 MSAA sample") as usize;
                            let value = if p == 0 { ((sample + generation as u32 + 1) as f32 * 0.0625).to_bits() }
                                else { (x * 53 + y * 101 + sample * 37 + generation as u32 * 11) & 255 };
                            let result = if p == 0 && (2..5).contains(&x) && y < 2 && 0b0101 & (1 << sample) != 0 {
                                0.875f32.to_bits()
                            } else if (1..4).contains(&x) && (1..3).contains(&y) {
                                if p == 0 { 0.75f32.to_bits() } else { 0x3e }
                            } else { value };
                            initial[at..at + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
                            expected[at..at + bytes].copy_from_slice(&result.to_le_bytes()[..bytes]);
                        }
                    }
                }
            }
            section.write(backing as usize, &initial);
            for page in [0, KIB_64] {
                crate::queue::map_native_test_page(va + page, section.address((backing + page) as usize));
            }
            let queue_desc = [0u32; 4];
            let mut queue = null;
            assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), S_OK);
            let queue = GuestObject(queue);
            let mut fence = null;
            assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), S_OK);
            let fence = GuestObject(fence);
            let before = crate::gpu_va::measurements::snapshot()[1];
            slot::<extern "system" fn(This, u32, *const This)>(queue.get(), 0x50)(queue.get(), 1, &commands.get());
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue.get(), 0x80)(queue.get(), fence.get(), 1), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.get(), 0x48)(
                fence.get(), 1, std::ptr::null_mut()), S_OK);
            // SAFETY: the completed Direct writeback is visible in the ordinary XMem section.
            let observed = unsafe { std::slice::from_raw_parts((cpu + backing as usize) as *const u8, span as usize) };
            assert_eq!(observed.iter().zip(&expected).position(|(a, b)| a != b), None, "MSAA generation {generation}");
            let copied = crate::gpu_va::measurements::snapshot()[1] - before;
            assert_eq!(copied, desc.width * u64::from(desc.height) * u64::from(samples) * 5);
            eprintln!("MSAA {samples}× remap {generation}: mirrored {copied} of {span} bytes");
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        eprintln!("Gen9 X1 kept its VA and preserved both 64 KiB sample planes across two remap generations");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires Enhanced Barriers and ordinary XMem"]
    fn mapped_d16_srv_discard_preserves_both_physical_planes() -> anyhow::Result<()> {
        check_mapped_d16_srv_discard(crate::console::Console::SeriesS, 1280, 720, 32, 98_304)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires Direct Enhanced Barriers and ordinary XMem"]
    fn mapped_series_x_d16_srv_discard_preserves_both_physical_planes() -> anyhow::Result<()> {
        check_mapped_d16_srv_discard(crate::console::Console::SeriesX, 2560, 1440, 126, 393_216)
    }

    #[cfg(windows)]
    fn check_mapped_d16_srv_discard(
        console: crate::console::Console, width: u64, height: u32, pages: u32, metadata_bytes: u64,
    ) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        let bytes = pages as usize * KIB_64 as usize;
        struct GuestObject(This);
        impl Drop for GuestObject {
            fn drop(&mut self) {
                slot::<Release>(self.0, 0x10)(self.0);
            }
        }
        crate::console::set(console);
        let host = crate::host::host().context("native D3D12 host")?;
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(pages + 2);
        let image: Vec<_> = (0..bytes + 2 * KIB_64 as usize)
            .map(|at| (at ^ (at >> 16) ^ (at >> 9)).wrapping_mul(13) as u8).collect();
        section.write(0, &image);
        let alias = section.alias_address();
        let desc = ResourceDesc { flags: 0x0100_0002, ..texture(width, height, 53, 1) };
        assert_eq!(texture_layout(&desc).and_then(|layout| layout.htile).unwrap().size, metadata_bytes);
        let null = std::ptr::null();
        let iid = |guid: windows::core::GUID| {
            crate::object::guid(guid.data1, guid.data2, guid.data3, guid.data4)
        };
        let mut allocator = null;
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        let allocator = GuestObject(allocator);
        let mut queue = null;
        let queue_desc = [0u32, 0, 0, 0];
        assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), S_OK);
        let queue = GuestObject(queue);
        let mut fence = null;
        assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), S_OK);
        let fence = GuestObject(fence);

        let probe = |address: u64, expected: &[u8], stamp| -> anyhow::Result<()> {
            let mut placed = null;
            assert_eq!(create_at_address(null, address, &desc, u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
            let placed = Held(placed);
            let backing = physical_htile_backing(placed.get()).context("physical D16 section")?;
            let mut list = null;
            assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut list), S_OK);
            let list = GuestObject(list);
            let discard = [0x1000_0000_0000u64, 0x80_8000_0000, 0x6_ffff_ffff,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 1];
            let release = [0x1000u64, 0x8000_0000_0000_0080, 0xffff_ffff_0000_0006,
                placed.get() as u64, u64::from(u32::MAX), 0, 0, 0];
            let barrier = slot::<extern "system" fn(This, u32, *const u8)>(list.0, 0x490);
            for scope in [discard, release] {
                let group = [0x1_0000_0001u64, scope.as_ptr() as u64];
                let input = group.as_ptr().cast();
                let crate::list::PackedGroups::Narrow(items) = crate::list::pack_barrier_groups(1, input, false, false) else {
                    anyhow::bail!("D16 X1 barrier did not retain its backing scope");
                };
                assert_eq!(items.len(), 1);
                barrier(list.0, 1, input);
            }
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list.0, 0x48)(list.0), S_OK);
            slot::<extern "system" fn(This, u32, *const This)>(queue.0, 0x50)(queue.0, 1, &list.0);
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(
                queue.0, crate::queue::signal_slot(queue.0))(queue.0, fence.0, stamp), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence.0, 0x48)(fence.0, stamp, std::ptr::null_mut()), S_OK);

            let copy = host.new_list()?;
            let readback = host.read_back(bytes as u64).context("D16 physical readback")?;
            let barriers = copy.list7().context("D16 copy barriers")?;
            let native = backing.target.buffer().context("D16 section buffer")?;
            // SAFETY: the live readback and native section cover the complete X1 footprint.
            unsafe {
                copy.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
                crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                copy.list.CopyBufferRegion(readback.resource(), 0, native, 0, bytes as u64);
                crate::list::native_copy_barrier(barriers, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            }
            assert_eq!(backing.published_htile_write(), None);
            copy.defer_native_read(backing);
            copy.close();
            host.execute(&[&copy]);
            // SAFETY: execution is complete, and both views address the full footprint.
            let gpu = unsafe { std::slice::from_raw_parts(readback.data(), bytes) };
            let cpu = unsafe { std::slice::from_raw_parts(address as *const u8, bytes) };
            assert_eq!(gpu.iter().zip(expected).position(|(a, b)| a != b), None, "GPU raw view");
            assert_eq!(cpu.iter().zip(expected).position(|(a, b)| a != b), None, "CPU alias");
            Ok(())
        };
        probe(alias, &image[..bytes], 1)?;
        let scattered = [&image[..KIB_64 as usize], &image[3 * KIB_64 as usize..]].concat();
        section.with_scattered_alias(|address| probe(address, &scattered, 2))?;
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        eprintln!("{bytes} bytes preserved through contiguous and scattered D16 backing, Thin={}",
            crate::list::thin::on());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 depth, narrow retile, and ordinary XMem"]
    fn mapped_d16_clear_preserves_physical_alias_bytes_across_remap() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D16_UNORM;
        use windows::core::Interface;

        const VA: u64 = 0x9d_2000_0000;
        const ALIAS: u64 = VA + 16 * KIB_64;
        const WIDTH: u32 = 131;
        const HEIGHT: u32 = 133;
        struct GuestObject(This);
        impl Drop for GuestObject {
            fn drop(&mut self) {
                slot::<Release>(self.0, 0x10)(self.0);
            }
        }
        let host = crate::host::host().context("native D3D12 Host")?;
        let desc = ResourceDesc {
            flags: 2 | texture::DENY_DEPTH_STENCIL_HTILE,
            layout: 0x100 | texture::Swizzle::SW_64KB_Z_X.0,
            ..texture(u64::from(WIDTH), HEIGHT, DXGI_FORMAT_D16_UNORM.0 as u32, 1)
        };
        let layout = texture_layout(&desc).context("metadata-free Gen9 D16 layout")?;
        assert!(layout.htile.is_none());
        let span = layout.planes[0].layout.size.next_multiple_of(KIB_64);
        let extent = span + KIB_64;
        let _depth = crate::gpu_va::reserve_gpu_uav_buffer(VA, span).context("depth GPU VA")?;
        let raw = crate::gpu_va::reserve_gpu_buffer(ALIAS, extent).context("partially overlapping linear GPU VA")?;
        let mut section = crate::gpu_va::OrdinarySectionFixture::new(2 * (extent / KIB_64) as u32);
        let cpu_alias = section.alias_address() as usize;
        let null = std::ptr::null();
        let iid = |guid: windows::core::GUID| {
            crate::object::guid(guid.data1, guid.data2, guid.data3, guid.data4)
        };

        let mut texture = null;
        assert_eq!(create_at_address(null, VA, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut texture), S_OK);
        let texture = Held(texture);
        let [plane] = mapped_texture_planes(texture.get()).context("physical D16 placement")?.as_ref() else {
            anyhow::bail!("D16 has one physical plane");
        };
        let guest = &plane.layout;
        let mut heap = null;
        let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(),
            &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        let heap = GuestObject(heap);
        let handle = crate::descriptor::heap(heap.0).start;
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D16_UNORM,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        crate::descriptor::create_dsv(null, texture.get(), (&raw const dsv).cast(), handle);
        let (mut allocator, mut commands) = (null, null);
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        let allocator = GuestObject(allocator);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator.0, null,
            &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let commands = GuestObject(commands);
        let rect = RECT { left: 7, top: 11, right: 113, bottom: 121 };
        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const RECT)>(commands.0, 0x198)(
            commands.0, handle, 1, 1.0, 0, 1, &rect);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands.0, 0x48)(commands.0), S_OK);
        let clear = crate::list::host_list(commands.0).context("guest Direct clear")?;

        let readback = host.read_back(extent).context("physical alias readback")?;
        let copy = host.new_list()?;
        let native = raw.buffer().context("partially overlapping linear GPU buffer")?;
        let enhanced = copy.list7().context("native copy barrier")?;
        // SAFETY: the command holds the native source, readback and matching ledger read.
        unsafe {
            copy.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
            crate::list::native_copy_barrier(enhanced, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            copy.list.CopyBufferRegion(readback.resource(), 0, native, 0, extent);
            crate::list::native_copy_barrier(enhanced, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
        }
        copy.defer_native_read(crate::gpu_va::GpuRead { target: raw.clone(), offset: 0, bytes: extent });
        copy.close();

        // Official Gen9 XG_XS Series X element addresses over the exact
        // physical fixture, including untouched padding and neighbour tile.
        let oracle = [0x61cb_6b3a_2705_0599, 0x7509_b048_7710_5689];
        for (generation, fingerprint) in oracle.into_iter().enumerate() {
            let physical = generation as u64 * extent;
            let mut expected = (0..extent as usize)
                .map(|at| (at ^ (at >> 9) ^ (physical >> 14) as usize).wrapping_mul(13) as u8)
                .collect::<Vec<_>>();
            section.write(physical as usize, &expected);
            for page in (0..extent).step_by(KIB_64 as usize) {
                let source = section.address((physical + page) as usize);
                // One leading neighbour belongs only to the linear alias.
                crate::queue::map_native_test_page(ALIAS + page, source);
                if page >= KIB_64 {
                    crate::queue::map_native_test_page(VA + page - KIB_64, source);
                }
            }
            for y in rect.top..rect.bottom {
                for x in rect.left..rect.right {
                    let at = (KIB_64 + guest.offset(0, x as u32, y as u32, 0).expect("Gen9 D16 texel")) as usize;
                    expected[at..at + 2].copy_from_slice(&u16::MAX.to_le_bytes());
                }
            }
            host.execute(&[clear, &copy]);
            // SAFETY: Direct execution retired. Both aliases cover this entire extent.
            let gpu = unsafe { std::slice::from_raw_parts(readback.data(), extent as usize) };
            let cpu = unsafe { std::slice::from_raw_parts((cpu_alias + physical as usize) as *const u8, extent as usize) };
            assert_eq!(gpu.iter().zip(&expected).position(|(a, b)| a != b), None, "GPU alias, generation {generation}");
            assert_eq!(cpu.iter().zip(&expected).position(|(a, b)| a != b), None, "CPU alias, generation {generation}");
            let observed = gpu.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3));
            assert_eq!(observed, fingerprint, "XG_XS Series X, generation {generation}");
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        eprintln!("Guest D16 rectangle, two ordinary XMem generations, {extent} raw bytes compared per alias and generation");
        Ok(())
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires native Direct execution and XORCIST_RECORD_ALWAYS=1"]
    fn shadow_copy_records_bytes_selected_after_the_capture_boundary() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::memcalls::sys::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows::Win32::Graphics::Direct3D12::{ID3D12CommandAllocator, ID3D12GraphicsCommandList};
        use windows::core::Interface;

        const VA: u64 = 0x9e_0000_0000;
        const POOL: u64 = VA + 0x10_0000;
        const PAGE: u64 = crate::pagebuf::TILE;
        let host = crate::host::host().context("native D3D12 Host")?;
        ensure!(crate::replay::record::on(), "set XORCIST_RECORD before creating the host");
        let region = crate::gpu_va::reserve_gpu_buffer(VA, PAGE).context("guest GPU VA reservation")?;
        let _pool = crate::gpu_va::allocate_vram_page_pool(POOL, PAGE).context("GPU page pool")?;
        // SAFETY: the fixture owns the committed memory and all writers below.
        let cpu = unsafe { VirtualAlloc(std::ptr::null_mut(), PAGE as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        ensure!(!cpu.is_null(), "ordinary guest source allocation");
        let pattern = |seed: u8| (0..PAGE as usize).map(|i| (i as u8).wrapping_mul(13) ^ seed).collect::<Vec<_>>();
        let before = pattern(0x17);
        let after = pattern(0xc3);
        // SAFETY: the fixture's committed allocation covers this entire range.
        unsafe { std::ptr::copy_nonoverlapping(before.as_ptr(), cpu.cast(), before.len()) };

        let null = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev: This = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let desc = crate::gpu_va::buffer_desc(PAGE);
        let make_buffer = |address| {
            let mut out: This = null;
            assert_eq!(create_at_address(dev, address, (&raw const desc).cast(), u32::MAX, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
            Held(out)
        };
        let source = make_buffer(cpu as u64);
        let target = make_buffer(VA);
        crate::queue::map_native_test_page(VA, POOL);

        let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let (mut allocator, mut commands): (This, This) = (null, null);
        assert_eq!(crate::list::create_allocator(dev, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 0, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let copy: extern "system" fn(This, This, u64, This, u64, u64) = slot(commands, 0x78);
        copy(commands, target.get(), 0, source.get(), 0, PAGE);
        let close: extern "system" fn(This) -> HRESULT = slot(commands, 0x48);
        assert_eq!(close(commands), S_OK);
        let producer = crate::list::host_list(commands).context("guest producer HostList")?;
        host.execute(&[producer]);

        let readback = host.read_back(PAGE).context("captured output readback")?;
        let consumer = host.new_list()?;
        let native = region.buffer().context("native target")?;
        // SAFETY: the live Direct list copies one complete reserved tile to the retained readback.
        unsafe {
            consumer.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
            consumer.list.CopyBufferRegion(readback.resource(), 0, native, 0, PAGE);
        }
        consumer.close();
        crate::replay::record::begin_native_workload()?;
        crate::watch::writing(cpu as usize, after.len());
        // SAFETY: the warmup retired and the fixture can update its ordinary source.
        unsafe { std::ptr::copy_nonoverlapping(after.as_ptr(), cpu.cast(), after.len()) };
        crate::watch::title_memory_written(cpu as usize, after.len(), false);

        host.execute(&[producer, &consumer]);
        // SAFETY: Direct execution retired the entire output readback.
        assert_eq!(unsafe { std::slice::from_raw_parts(readback.data(), after.len()) }, after.as_slice());
        let archive = crate::replay::record::finish_native_workload()?;
        let report = crate::replay::native::replay(&archive, true)?;
        let digest = blake3::hash(&after).to_hex();
        assert!(report.readbacks.iter().any(|(_, hash)| hash == digest.as_str()));
        assert!(host.log_messages().is_none(), "D3D12 debug layer reported errors");

        object::release(commands);
        object::release(allocator);
        drop(source);
        drop(target);
        object::release(dev);
        crate::watch::title_memory_freed(cpu as usize, 0);
        // SAFETY: the fixture no longer has readers of the allocation.
        unsafe { VirtualFree(cpu, 0, MEM_RELEASE) };
        eprintln!("pre-closed guest copy replayed all {PAGE} bytes from post-boundary Shadow refresh");
        Ok(())
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    /// The first part of the sweep looks only at copies of placed textures
    /// the title fills, asked for once and not lately, and not written by the
    /// host; whether their memory went is asked of those alone.
    /// Under the soft budget the sweep is the card's; over it, copies idle
    /// five seconds go down to it, and never fewer than the card's rule lets go.
    #[test]
    fn past_the_soft_budget_idle_copies_go_down_to_it() {
        let gb = 1u64 << 30;
        assert_eq!(soft_keep(6 * gb, 7 * gb, (600_000, u64::MAX)), (600_000, u64::MAX));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (600_000, u64::MAX)), (SOFT_IDLE_MS, 2 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (1_500, 3 * gb)), (1_500, 3 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (5_000, gb)), (5_000, 2 * gb));
    }

    #[test]
    fn streamed_out_candidates_are_idle_placed_filled_copies() {
        assert!(streamed_out_candidate(true, true, 7, true, false));
        // A texture object of its own: not streamed.
        assert!(!streamed_out_candidate(false, true, 7, true, false));
        // A render target or a texture shaders write: the host's contents.
        assert!(!streamed_out_candidate(true, false, 7, true, false));
        assert!(!streamed_out_candidate(true, true, 7, true, true));
        // Never asked for (no copy made yet) or asked for lately.
        assert!(!streamed_out_candidate(true, true, 0, true, false));
        assert!(!streamed_out_candidate(true, true, 7, false, false));
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// The texture queue's line: the budget less 768 MiB or 5 %, never under
    /// 90 % of it.
    #[test]
    fn room_line_follows_the_budget() {
        const MIB: u64 = 1 << 20;
        // 10,600 MB: 768 MiB free (92.8 %), not 1,060 MB.
        assert_eq!(line_for(10_600 * MIB), 9_832 * MIB);
        // 24 GB: 5 % free.
        assert_eq!(line_for(24_000 * MIB), 22_800 * MIB);
        // 6 GB: 90 % (768 MiB would be more than a tenth).
        assert_eq!(line_for(6_000 * MIB), 6_000 * MIB / 100 * 90);
        assert_eq!(line_for(0), 0);
    }

    /// The bench's 16 GB card (budget 15,209 MB) on a 32 GB PC: the line, the
    /// slack and the deepest cut as `commit_cut_tick` makes them, no holes.
    fn cut_inputs(headroom_mb: u64, counted_mb: u64) -> CutInputs {
        const MIB: u64 = 1 << 20;
        let budget = 15_209 * MIB;
        let line = line_for(budget) - 256 * MIB;
        CutInputs {
            floor: COMMIT_FLOOR_MB * MIB,
            counted_in_commit: true,
            headroom: headroom_mb * MIB,
            counted: counted_mb * MIB,
            line,
            slack: budget / 50,
            most: (budget / 4).min(line - texture_floor_bytes(Some(budget))),
            holes: 64 * MIB,
        }
    }

    /// Off by its switch (0), or where the card's memory is not in the
    /// process's commit: the line is never cut, whatever the commit left.
    #[test]
    fn the_line_is_not_cut_when_off_or_when_the_card_is_not_in_the_commit() {
        let mut off = cut_inputs(500, 14_000);
        off.floor = 0;
        assert_eq!(next_cut(768 << 20, off), 0);
        let mut not_counted = cut_inputs(500, 14_000);
        not_counted.counted_in_commit = false;
        assert_eq!(next_cut(768 << 20, not_counted), 0);
        // With room on the PC: nothing either.
        assert_eq!(next_cut(0, cut_inputs(6_000, 14_000)), 0);
        assert_eq!(next_cut(0, cut_inputs(4_500, 14_000)), 0);
    }

    /// Short of commit with the card at its line: one step down, or what is
    /// short if that is less.
    #[test]
    fn short_of_commit_the_line_comes_down_a_step() {
        const MIB: u64 = 1 << 20;
        assert_eq!(next_cut(0, cut_inputs(1_500, 13_900)), CUT_DOWN_STEP);
        // 100 MB short: 100 MB down.
        assert_eq!(next_cut(0, cut_inputs(3_996, 13_900)), 100 * MIB);
        // Followed: the next step.
        let t = cut_inputs(1_700, 0);
        assert_eq!(next_cut(CUT_DOWN_STEP, t), 2 * CUT_DOWN_STEP);
    }

    /// Not deeper while the card's use has not followed the last step (the
    /// sweep is still letting textures go), nor while texture blocks hold
    /// 512 MiB free: what went left holes, which gives no commit back.
    #[test]
    fn the_line_waits_for_the_card_and_for_blocks_to_go() {
        let cut = CUT_DOWN_STEP;
        let t = cut_inputs(1_500, 14_300);
        assert!(t.counted > t.line - cut + t.slack);
        assert_eq!(next_cut(cut, t), cut);
        let mut t = cut_inputs(1_500, 0);
        t.counted = t.line - cut;
        assert_eq!(next_cut(cut, t), 2 * cut);
        t.holes = CUT_HOLES;
        assert_eq!(next_cut(cut, t), cut);
    }

    /// Never deeper than the deepest cut: a quarter of the budget, and the
    /// texture floor kept.
    #[test]
    fn the_cut_stops_at_its_most() {
        let t = cut_inputs(100, 0);
        assert_eq!(next_cut(t.most - (64 << 20), t), t.most);
        assert_eq!(next_cut(t.most, t), t.most);
        assert_eq!(next_cut(t.most + (1 << 30), cut_inputs(4_200, 0)), t.most);
        assert!(t.line - t.most >= texture_floor_bytes(Some(15_209 << 20)));
        assert_eq!(t.most, (15_209u64 << 20) / 4);
    }

    /// The line goes back up by the smaller step once the commit left is a
    /// GiB over the floor, and holds between the floor and that.
    #[test]
    fn with_room_again_the_line_goes_back_up_slowly() {
        let cut = 3 * CUT_DOWN_STEP;
        assert_eq!(next_cut(cut, cut_inputs(4_600, 13_000)), cut);
        assert_eq!(next_cut(cut, cut_inputs(5_200, 13_000)), cut - CUT_UP_STEP);
        assert_eq!(next_cut(CUT_UP_STEP / 2, cut_inputs(9_000, 13_000)), 0);
    }

    /// A walk, a second at a time, from the card at its line and 1.2 GB of
    /// commit left. The sweep brings the card's use down to the cut line
    /// within the second. When the textures that go empty whole blocks, the
    /// commit left rises by what went: the cut settles at what was short and
    /// the commit left at the floor. When they leave holes (no block goes),
    /// the commit left stays: the cut stops once the holes reach 512 MiB.
    #[test]
    fn a_walk_settles_at_the_floor_or_stops_at_holes() {
        const MIB: u64 = 1 << 20;
        for blocks_go in [true, false] {
            let start = cut_inputs(1_200, 0);
            let mut counted = start.line;
            let mut cut = 0u64;
            for _ in 0..120 {
                let mut t = start;
                let went = start.line - counted;
                t.counted = counted;
                t.headroom = if blocks_go { start.headroom + went } else { start.headroom };
                t.holes = if blocks_go { 0 } else { went };
                cut = next_cut(cut, t);
                counted = counted.min(start.line - cut);
            }
            let went = start.line - counted;
            if blocks_go {
                assert_eq!(cut, 2_896 * MIB, "what was short");
                assert_eq!(start.headroom + went, start.floor);
            } else {
                assert_eq!(cut, CUT_HOLES, "holes: two steps");
            }
        }
    }

    /// A copy of title memory fits while the use with it stays at the texture queue's line.
    #[test]
    fn copies_stop_at_the_texture_line() {
        const MIB: u64 = 1 << 20;
        // 8 GB card (6,934 MB budget): the line is 90 %, 6,240 MB, not 97 % (6,726 MB).
        let budget = 6_934 * MIB;
        let line = line_for(budget);
        assert_eq!(line, budget / 100 * 90);
        assert!(under_line(line, 5_000 * MIB, 256 * MIB));
        assert!(under_line(line, line - 64 * MIB, 64 * MIB));
        assert!(!under_line(line, line - 64 * MIB, 64 * MIB + 1));
        // Where the old gate (97 %) still said yes.
        assert!(!under_line(line, 6_500 * MIB, 64 * MIB));
        // 16 GB card (14,000 MB budget): the line is 13,232 MB, 348 MB under 97 %; typical sizes decide as before.
        let line = line_for(14_000 * MIB);
        assert_eq!(line, 13_232 * MIB);
        assert!(under_line(line, 8_000 * MIB, 768 * MIB));
        assert!(under_line(line, 12_000 * MIB, 256 * MIB));
        assert!(!under_line(line, 13_300 * MIB, 64 * MIB));
        assert!(!under_line(0, 0, 1));
    }

    #[test]
    fn unsupported_frame_generation_uses_the_conservative_texture_limit() {
        const MIB: u64 = 1 << 20;
        let budget = 5_221 * MIB;
        assert_eq!(room_line_for(budget, Some(86), true, false), budget / 100 * 80);
        assert_eq!(room_line_for(budget, Some(86), true, true), budget / 100 * 86);
        assert_eq!(room_line_for(budget, Some(86), false, false), budget / 100 * 86);
    }

    /// The room kept for render targets goes once the world's targets are
    /// made and have stopped growing, and comes back when they grow again.
    #[test]
    fn room_for_targets_is_given_up_once_they_settle() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // Before the world: kept, however long.
        assert_eq!(targets_kept(most, 652 * MIB, 300_000, 20_000), 2420 * MIB);
        // On 8 GB GPUs / Series S / DLSS, world targets settle around 1,185-1,450 MB.
        assert_eq!(targets_kept(most, 1185 * MIB, 25_000, 20_000), 0);
        // The world's first frames: still growing.
        assert_eq!(targets_kept(most, 2083 * MIB, 5_000, 20_000), 989 * MIB);
        // Settled: nothing kept.
        assert_eq!(targets_kept(most, 2432 * MIB, 20_000, 20_000), 0);
        // The 1706x960 Quality render scale settles below half the reserve.
        // It still made its targets, so the unused part goes back; otherwise
        // every texture that has never been uploaded is refused at the
        // whole-card budget and its slot draws black.
        assert_eq!(targets_kept(most, 1402 * MIB, 60_000, 20_000), 0);
        assert_eq!(targets_kept(most, 1402 * MIB, 5_000, 20_000), 1670 * MIB);
        // `XORCIST_CARD_ROOM_FOR_TARGETS_SETTLE_MS=0`: kept as before.
        assert_eq!(targets_kept(most, 2432 * MIB, 600_000, 0), 640 * MIB);

        // Growth of 64 MiB restarts the clock; less does not.
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2050 * MIB, 9_000), (2000 * MIB, 1_000));
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2064 * MIB, 9_000), (2064 * MIB, 9_000));
        // A fall lowers the record without restarting it, so growing back
        // counts as growth.
        let (last, since) = targets_seen(2400 * MIB, 1_000, 1000 * MIB, 9_000);
        assert_eq!((last, since), (1000 * MIB, 1_000));
        assert_eq!(targets_seen(last, since, 2400 * MIB, 30_000), (2400 * MIB, 30_000));
    }

    /// The room kept for render targets follows the most they have held,
    /// not a flat 3,072 MB.
    #[test]
    fn room_for_targets_follows_their_peak() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // The SeriesS profile on an 8 GB card: the targets stay at 390 MB,
        // and 195 MB is kept where the flat reserve kept 2,682 MB.
        assert_eq!(targets_kept_from_peak(most, 390 * MIB, 390 * MIB), 195 * MIB);
        // A world's first frames: half as much again as their peak so far.
        assert_eq!(targets_kept_from_peak(most, 650 * MIB, 650 * MIB), 325 * MIB);
        // 1440p: the peak passes what the switch allows; never more than it.
        assert_eq!(targets_kept_from_peak(most, 2900 * MIB, 2900 * MIB), 172 * MIB);
        // A scene's targets given back: the peak still holds what they may want.
        assert_eq!(targets_kept_from_peak(most, 0, 2900 * MIB), most);
        // Nothing made yet: at least 256 MiB.
        assert_eq!(targets_kept_from_peak(most, 0, 0), 256 * MIB);
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use crate::memcalls::sys::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// Once render targets settle, their reserve must stop vetoing the first
    /// upload of a slot that still draws black. The whole-card guard stays.
    #[test]
    fn first_upload_decision_lets_settled_targets_stop_vetoing_faces() {
        const MIB: u64 = 1 << 20;
        let budget = 6794 * MIB;
        let used = 5842 * MIB;
        let blocks = 539 * MIB;
        let buffers = 149 * MIB;
        let targets = 0;
        let counted = used.saturating_sub(blocks) + buffers + targets;
        let filled = 5023 * MIB;
        let reserve = 12 * MIB;
        let ceiling = super::room_line(budget).saturating_add(128 * MIB).min(budget / 100 * 80);
        assert!(filled + reserve < ceiling, "{filled} + {reserve} >= {ceiling}");
        assert!(counted + reserve < budget, "{counted} + {reserve} >= {budget}");
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted,
                blocks,
                blocks
            ),
            super::FirstUpload::Allow
        );
    }

    /// Replays the fresh retest's 00:06:25 room line exactly. The world's
    /// targets had settled at 1,402 MiB, below the old half-of-3,072 floor,
    /// so 1,532 MiB was still counted as kept for them. That alone pushed the
    /// old whole-card sum over the budget and refused 53,235 first uploads in
    /// five seconds. A placed texture of one MiB fits in the 468 MiB of free
    /// texture blocks, so it commits no new card memory and must not be refused
    /// for a reserve that is not spent.
    #[test]
    fn settled_targets_were_the_whole_card_veto_in_the_fresh_retest() {
        const MIB: u64 = 1 << 20;
        let budget = 6729 * MIB;
        let used = 5717 * MIB;
        let blocks = 468 * MIB;
        let buffers = 158 * MIB;
        let filled = 1707 * MIB;
        let reserve = MIB;
        let old_targets = 1532 * MIB;
        let counted_old = used - blocks + buffers + old_targets;
        let counted_new = used - blocks + buffers + super::targets_kept(
            3072 * MIB,
            1402 * MIB,
            60_000,
            20_000,
        );
        assert!(counted_old >= budget, "{counted_old} < {budget}");
        assert!(counted_new < budget, "{counted_new} >= {budget}");
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted_old,
                blocks,
                blocks
            ),
            super::FirstUpload::Allow
        );
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted_new,
                blocks,
                blocks
            ),
            super::FirstUpload::Allow
        );
        // The guard is not gone: a texture that needs a new block and would
        // take the card past its budget is still refused.
        let big = blocks + (budget - used) + 1;
        assert!(big > blocks && used + (big - blocks) >= budget);
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                big,
                false,
                false,
                128,
                filled,
                counted_new,
                blocks,
                blocks
            ),
            super::FirstUpload::WholeCard
        );
    }

    /// The 00:47:46 line of the latest retest: the card was already over its
    /// budget, but 893 MiB of the texture heaps were free. Small first uploads
    /// were refused at the whole-card budget in that window while their faces
    /// drew black, though a placed texture would not have grown the card's use.
    #[test]
    fn a_full_card_with_free_texture_blocks_still_admits_faces() {
        const MIB: u64 = 1 << 20;
        let budget = 7070 * MIB;
        let used = 7743 * MIB;
        let free_blocks = 893 * MIB;
        let buffers = 59 * MIB;
        let targets = 407 * MIB;
        let filled = 1922 * MIB;
        let reserve = MIB;
        let counted = used - free_blocks + buffers + targets;
        assert!(used >= budget && free_blocks >= reserve);
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, 0, 0]),
                reserve,
                false,
                false,
                128,
                filled,
                counted,
                free_blocks,
                free_blocks
            ),
            super::FirstUpload::Allow
        );
        // The window's cap is the free blocks, not zero from `budget - counted`.
        let cap = super::first_upload_headroom_from(
            Some([budget, used, 0, 0]),
            128,
            filled,
            free_blocks,
        );
        assert_eq!(cap, free_blocks);
    }

    /// Issue #1496, the T+16 min line on a 16 GB card: 17,043 MiB in use
    /// against a 14,767 MiB budget, 16 MiB "free" in texture blocks, 9,708 MiB
    /// in texture copies. That free figure counts pieces still resting
    /// (pool.rs `REST`) and scattered small ranges, so a 256 KiB first upload
    /// "fit" and the pool made a new 64 MiB block for it: 71,820 allowed, 0
    /// refused at the whole card. Over budget, an upload is admitted only
    /// into a free range that exists now.
    #[test]
    fn an_over_budget_card_refuses_faces_with_no_free_range_for_them() {
        const MIB: u64 = 1 << 20;
        let budget = 14767 * MIB;
        let used = 17043 * MIB;
        let free_blocks = 16 * MIB;
        let filled = 9708 * MIB;
        let reserve = 256 << 10;
        let decide = |widest| {
            super::first_upload_decision(
                Some([budget, used, 0, 0]),
                reserve,
                false,
                false,
                128,
                filled,
                0,
                free_blocks,
                widest,
            )
        };
        assert_eq!(decide(64 << 10), super::FirstUpload::WholeCard);
        // A range it fits in takes no new card memory: still admitted.
        assert_eq!(decide(reserve), super::FirstUpload::Allow);
    }

    /// After the stale reserve is gone, the fresh retest still held 25,717
    /// first uploads at 00:09:20 though every hard guard said `Allow`. The
    /// flat 128 MiB window cap was the only remaining gate; the real headroom
    /// under the 80% ceiling and the budget was 957 MiB. The window now uses
    /// that headroom unless the user set an explicit cap.
    #[test]
    fn first_upload_window_uses_the_hard_ceiling_headroom_from_the_retest() {
        const MIB: u64 = 1 << 20;
        let budget = 7029 * MIB;
        let used = 6072 * MIB;
        let filled = 1831 * MIB;
        assert_eq!(
            super::first_upload_headroom_from(Some([budget, used, 0, 0]), 128, filled, 0),
            957 * MIB - 1
        );
        // The old flat cap would have let only 128 MiB through, 87% less.
        const { assert!(128 * MIB * 7 < 957 * MIB) };
    }

    #[test]
    fn first_upload_cost_is_counted_once_at_the_card_budget_boundary() {
        const MIB: u64 = 1 << 20;
        let budget = 4096 * MIB;
        let memory = Some([budget, budget - 1, 0, 0]);
        let free = 10 * MIB;
        let filled = 100 * MIB;
        let decide = |bytes, widest| {
            super::first_upload_decision(memory, bytes, false, false, 128, filled, 0, free, widest)
        };
        assert_eq!(decide(free, free), super::FirstUpload::Allow);
        assert_eq!(decide(free + 1, free), super::FirstUpload::WholeCard);
        let cap = super::first_upload_headroom_from(memory, 128, filled, free);
        assert_eq!(cap, free, "the pass still has to charge the accepted upload");
    }

    /// Each guard that can refuse a never-uploaded slot is named, so a log
    /// can say whether the ceiling, the whole card, or a switch held it back.
    #[test]
    fn first_upload_decision_names_the_bound_that_refused_it() {
        const MIB: u64 = 1 << 20;
        let budget = 7051 * MIB;
        let memory = Some([budget, 6172 * MIB, 539 * MIB, 149 * MIB]);
        let ceiling = super::room_line(budget).saturating_add(128 * MIB).min(budget / 100 * 80);
        assert_eq!(
            super::first_upload_decision(memory, 0, false, true, 128, 0, 0, 0, 0),
            super::FirstUpload::ExplicitBudget
        );
        assert_eq!(
            super::first_upload_decision(None, 0, false, false, 128, 0, 0, 0, 0),
            super::FirstUpload::NoMemory
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, false, false, 0, 0, 0, 0, 0),
            super::FirstUpload::AllowanceOff
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, false, false, 128, ceiling, 0, 0, 0),
            super::FirstUpload::FilledCeiling
        );
        // 880 MiB past the 6,172 MiB in use needs a new block and reaches the
        // 7,051 MiB budget; a byte that fits in free blocks would not.
        assert_eq!(
            super::first_upload_decision(memory, 880 * MIB, false, false, 128, 0, 0, 0, 0),
            super::FirstUpload::WholeCard
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, true, false, 128, ceiling, budget, 0, 0),
            super::FirstUpload::Allow
        );
    }

    /// Fork PR #1336 (CwWwWwW, f8fab6fb): the source a placed view aliases
    /// is held while the caller copies it: the title may let go of its own
    /// reference between the lookup and the copy (or a recording thread
    /// may), and the copy still needs it.
    #[cfg(windows)]
    #[test]
    fn an_alias_source_is_held_after_the_title_releases_it() {
        use std::sync::atomic::Ordering::Relaxed;

        struct ResourceGuard(This);
        impl ResourceGuard {
            fn release_now(&mut self) -> u32 {
                let ptr = std::mem::replace(&mut self.0, std::ptr::null());
                if ptr.is_null() { 0 } else { resource_release(ptr) }
            }
        }
        impl Drop for ResourceGuard {
            fn drop(&mut self) {
                let _ = self.release_now();
            }
        }

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut raw_source = null;
        let mut raw_view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &source_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut raw_source),
            S_OK
        );
        let mut source = ResourceGuard(raw_source);
        assert_eq!(
            create_at_address(null, resource(source.0).data() as u64, &texture(4, 4, 67, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut raw_view),
            S_OK
        );
        let mut view = ResourceGuard(raw_view);
        resource(view.0).host.placed.store(true, Relaxed);
        assert!(is_aliased(view.0), "the lookup alone finds it too");
        let held = alias_of(view.0).expect("an alias source");
        assert_eq!(held.get(), source.0);
        let source_addr = source.0 as usize;
        // The title lets go: the pin, not the title's reference, keeps the
        // source (and the copy about to be made from it) alive.
        assert_eq!(source.release_now(), 1);
        assert!(is_aliased(view.0), "the pinned source is still live");
        assert!(host_resource(held.get()).is_some(), "a held source is still copyable");
        assert!(textures().contains(&source_addr), "the held source is not freed");
        drop(held);
        assert!(!textures().contains(&source_addr), "the last reference frees it");
        assert!(!is_aliased(view.0));
        assert!(alias_of(view.0).is_none());
        assert_eq!(view.release_now(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn is_aliased_ignores_dying_target_with_zero_refcount() {
        use std::sync::atomic::Ordering::Relaxed;

        struct ResourceGuard(This);
        impl ResourceGuard {
            fn release_now(&mut self) -> u32 {
                let ptr = std::mem::replace(&mut self.0, std::ptr::null());
                if ptr.is_null() { 0 } else { resource_release(ptr) }
            }
        }
        impl Drop for ResourceGuard {
            fn drop(&mut self) {
                let _ = self.release_now();
            }
        }

        struct RefRestore(This);
        impl Drop for RefRestore {
            fn drop(&mut self) {
                crate::object::add_ref(self.0);
            }
        }

        let null = std::ptr::null();
        let mut raw_source = null;
        let mut raw_view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &source_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut raw_source),
            S_OK
        );
        let mut source = ResourceGuard(raw_source);
        assert_eq!(
            create_at_address(null, resource(source.0).data() as u64, &texture(4, 4, 67, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut raw_view),
            S_OK
        );
        let mut view = ResourceGuard(raw_view);
        resource(view.0).host.placed.store(true, Relaxed);
        assert!(is_aliased(view.0));
        {
            // Simulate the window between `release_boxed` dropping `refs` to 0
            // and `Resource::drop` removing the entry from `TARGETS_AT`.
            assert_eq!(crate::object::release(source.0), 0);
            let _restore = RefRestore(source.0);
            assert!(!is_aliased(view.0), "dying target must not appear aliased");
            assert!(alias_of(view.0).is_none(), "dying target must not be pinned");
        }
        assert!(is_aliased(view.0));
        assert_eq!(source.release_now(), 0);
        assert_eq!(view.release_now(), 0);
    }

    /// A target the title made another target at the same memory after is
    /// told apart from the newest one there, and both count as made and as
    /// released (the memory line's census, #791).
    #[test]
    fn a_target_with_a_newer_one_at_its_memory_is_superseded() {
        use std::sync::atomic::Ordering::Relaxed;

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        // Unordered access: a texture the host writes, not one the title fills.
        let target = ResourceDesc { flags: 4, ..texture(4, 4, 28, 1) };
        assert!(!fills(&target));
        let [made, released] = TARGET_TEXTURES.each_ref().map(|n| n.load(Relaxed));
        let (mut older, mut newer) = (null, null);
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut older),
            S_OK
        );
        let at = resource(older).data() as u64;
        assert_eq!(
            create_at_address(null, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut newer),
            S_OK
        );
        let newest = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(superseded(&newest, older as usize, at), "the older one");
        assert!(!superseded(&newest, newer as usize, at), "the newest one");
        assert!(!superseded(&newest, older as usize, at + 4096), "no target there");
        // (Other tests make and release textures meanwhile: at least ours.)
        assert!(TARGET_TEXTURES[0].load(Relaxed) >= made + 2);
        resource_release(newer);
        resource_release(older);
        assert!(TARGET_TEXTURES[1].load(Relaxed) >= released + 2);
    }

    #[test]
    fn texture_bytes_sizes_textures_and_skips_buffers_and_null() {
        let null = std::ptr::null();
        assert_eq!(texture_bytes(null), None, "null resource has no texture footprint");

        let tex_desc = texture(64, 64, 28, 1);
        let expected = footprint(&tex_desc).map(|f| f.size);
        assert!(expected.is_some_and(|n| n >= 64 * 64 * 4));
        let mut tex = null;
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &tex_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut tex),
            S_OK
        );
        assert_eq!(texture_bytes(tex), expected);
        resource_release(tex);

        let buf_desc = ResourceDesc { dimension: BUFFER, width: 4096, height: 1, depth_or_array_size: 1, mip_levels: 1, ..tex_desc };
        let mut buf = null;
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &buf_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut buf),
            S_OK
        );
        assert_eq!(texture_bytes(buf), None, "buffers must not report a texture footprint");
        resource_release(buf);
    }

    #[test]
    fn idle_sweep_policy_keeps_vram_eviction_active_under_host_pressure() {
        // Neither card nor host pressured: card's relaxed 10-minute rule.
        assert_eq!(idle_sweep_policy(None, (600_000, u64::MAX)), (600_000, u64::MAX, false));

        // Only host pressured: unmapped-only sweep at host_idle.
        assert_eq!(idle_sweep_policy(Some(1_000), (600_000, u64::MAX)), (1_000, u64::MAX, true));
        assert_eq!(idle_sweep_policy(Some(5_000), (600_000, u64::MAX)), (5_000, u64::MAX, true));

        // Both card (vram_keep_below) and host pressured: card eviction wins.
        assert_eq!(idle_sweep_policy(Some(1_000), (0, 256 << 20)), (0, 256 << 20, false));
        assert_eq!(idle_sweep_policy(Some(5_000), (5_000, 128 << 20)), (5_000, 128 << 20, false));

        // Both card (XORCIST_TEXTURE_KEEP=0/1 short idle_ms) and host pressured: card eviction wins.
        assert_eq!(idle_sweep_policy(Some(1_000), (5_000, u64::MAX)), (5_000, u64::MAX, false));
        assert_eq!(idle_sweep_policy(Some(5_000), (1_000, u64::MAX)), (1_000, u64::MAX, false));
    }

    #[cfg(windows)]
    #[test]
    fn parkable_textures_are_those_the_texture_pool_places() {
        let (_, mut d) = readback_test_descriptions();
        d.flags = 0;
        d.mip_levels = 9;
        let laid_out = texture_layout(&d).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
        assert_eq!(parkable(&d, false, false), laid_out);
        // Not with a clear value, with levels on demand, several samples,
        // or written by the card (target, depth, unordered access).
        assert!(!parkable(&d, true, false));
        assert!(!parkable(&d, false, true));
        let mut multi = d;
        multi.sample_count = 4;
        assert!(!parkable(&multi, false, false));
        for flags in [1, 2, 4] {
            let mut written = d;
            written.flags = flags;
            assert!(!parkable(&written, false, false), "flags {flags}");
        }
        let mut buffer = d;
        buffer.dimension = BUFFER;
        assert!(!parkable(&buffer, false, false));
    }

    #[test]
    fn real_budget_blocks_near_or_over_vram_budget() {
        const MIB: u64 = 1 << 20;
        let budget = 11_013 * MIB;
        let just_under = budget - super::REAL_MARGIN - 1;
        let at_margin = budget - super::REAL_MARGIN;
        // Normal headroom (> 256 MiB below budget): allowed whether guard is on or off.
        assert!(!super::real_budget_blocks(true, budget, just_under));
        assert!(!super::real_budget_blocks(true, budget, 9_500 * MIB));
        assert!(super::room_allowed(true, budget, just_under, true));
        assert!(super::room_allowed(true, budget, just_under, false));
        // Inclusive 256 MiB boundary and over-budget: blocked when enabled, allowed with =0.
        assert!(super::real_budget_blocks(true, budget, at_margin));
        assert!(!super::room_allowed(true, budget, at_margin, true));
        assert!(super::room_allowed(true, budget, at_margin, false));
        assert!(super::real_budget_blocks(true, budget, 11_350 * MIB));
        assert!(!super::room_allowed(true, budget, 11_350 * MIB, true));
        assert!(super::room_allowed(true, budget, 11_350 * MIB, false));
        // Already refused by `credited == false`: refused regardless of `XORCIST_ROOM_REAL`.
        assert!(!super::real_budget_blocks(false, budget, 11_350 * MIB));
        assert!(!super::room_allowed(false, budget, 11_350 * MIB, false));
        // Extreme u64::MAX and 0 boundaries must not overflow or underflow.
        assert!(super::real_budget_blocks(true, u64::MAX, u64::MAX - 1));
        assert!(super::real_budget_blocks(true, 0, 0));
    }

    /// A texture asked for without memory of its own (levels on demand,
    /// `crate::tiles`) is a reserved one, which the card cuts into tiles. It
    /// was cut from a block of the pool where the pool would have it (a
    /// texture the title fills: every one levels on demand asks for), so
    /// `Tiled::make` found no tiles, the old kind was made, and
    /// `XORCIST_LEVELS_ON_DEMAND=1` changed nothing for it.
    #[cfg(windows)]
    #[test]
    fn a_texture_asked_for_without_memory_is_not_cut_from_a_block() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a struct of its own size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
        };
        if asked.is_err() || options.TiledResourcesTier.0 < 2 {
            return; // no tiled resources as levels on demand needs them
        }
        // BC7, 1024x1024, the whole chain: what the title streams.
        const LEVELS: u16 = 11;
        let desc = texture(1024, 1024, 98, LEVELS);
        assert!(fills(&desc));
        let reserved = host_texture_as(&desc, 0, std::ptr::null(), true, None).expect("a reserved texture").0;
        assert!(
            crate::tiles::Tiled::make(&host.device, &reserved, u32::from(LEVELS)).is_some(),
            "the card cuts a reserved texture into tiles; one placed in a block has none"
        );
    }

    #[cfg(windows)]
    #[test]
    fn dead_rt_reclaimable_policy_matrix() {
        assert!(!dead_rt_reclaimable(false, false, false, false));
        assert!(!dead_rt_reclaimable(false, false, true, true));
        // Superseded RT needs its 10 s idle window.
        assert!(!dead_rt_reclaimable(false, true, false, false));
        assert!(dead_rt_reclaimable(false, true, false, true));
        // Unmapped RT needs its 30 s idle window unless also superseded.
        assert!(!dead_rt_reclaimable(true, false, false, true));
        assert!(dead_rt_reclaimable(true, false, true, true));
        assert!(dead_rt_reclaimable(true, true, false, true));
    }

    #[cfg(windows)]
    #[test]
    fn reclaim_dead_render_targets_frees_idle_superseded_and_keeps_newest_and_recent() {
        use std::sync::atomic::Ordering::Relaxed;

        // The scan visits process-wide texture and descriptor state. Other
        // tests can touch or sweep it between the fixture's setup and scan.
        let test = concat!(module_path!(), "::reclaim_dead_render_targets_frees_idle_superseded_and_keeps_newest_and_recent")
            .split_once("::").unwrap().1;
        if std::env::var("XORCIST_ISOLATED_GPU_TEST").as_deref().ok() != Some(test) {
            crate::run_test_in_child(test).unwrap();
            return;
        }
        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let target = ResourceDesc { flags: 4, ..texture(64, 64, 28, 1) };
        let (mut older_idle, mut older_recent, mut newer) = (null, null, null);
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut older_idle),
            S_OK
        );
        let at = resource(older_idle).data() as u64;
        assert_eq!(
            create_at_address(null, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut older_recent),
            S_OK
        );
        assert_eq!(
            create_at_address(null, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut newer),
            S_OK
        );

        // Allocate host copies for all three render targets.
        assert!(hosted(older_idle, true).is_some());
        assert!(hosted(older_recent, true).is_some());
        assert!(hosted(newer, true).is_some());

        // Wait briefly if needed so `host::moment()` tenths tick past 1, then
        // mark `older_idle` & `newer` as old (`used = 1`) and `older_recent` as
        // fresh (`moment + 100` tenths) so the assertions always execute.
        while (crate::host::moment() & 0xffff_ffff) < 2 {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let now = crate::host::moment();
        let old_stamp = 1u64;
        let fresh_stamp = now.saturating_add(100);
        assert!(crate::host::long_ago(old_stamp, 100, 0));
        assert!(!crate::host::long_ago(fresh_stamp, 100, 0));

        resource(older_idle).host.used.store(old_stamp, Relaxed);
        resource(newer).host.used.store(old_stamp, Relaxed);
        resource(older_recent).host.used.store(fresh_stamp, Relaxed);

        let (_, superseded_count, _, freed_bytes) =
            reclaim_dead_render_targets_with(crate::host::now_ms(), 100, UNMAPPED_IDLE_MS, 0);
        assert!(superseded_count >= 1, "idle superseded RT should be reclaimed");
        assert!(freed_bytes > 0);
        assert!(
            resource(older_idle).host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none(),
            "idle superseded RT host copy must be freed"
        );
        assert!(
            resource(older_recent).host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
            "recently used superseded RT must stay until idle window elapses"
        );
        assert!(
            resource(newer).host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
            "newest RT at the address must not be reclaimed while mapped"
        );

        resource_release(newer);
        resource_release(older_recent);
        resource_release(older_idle);
    }

    #[cfg(windows)]
    #[test]
    fn evict_dead_rt_slots_guards_expected_raw_and_unpins_matching_slot() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let target = ResourceDesc { flags: 4, ..texture(64, 64, 28, 1) };
        let mut rt = null;
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut rt),
            S_OK
        );
        let copy = host_copy(rt).expect("host copy for RT");
        let raw = windows::core::Interface::as_raw(&copy.texture) as usize;
        drop(copy);

        let (h, start) = crate::descriptor::test_view_heap(16);
        let heap_at = h as usize;
        crate::descriptor::create_srv(null, rt, std::ptr::null(), start);
        let host_heap = crate::descriptor::heap(h).host().expect("host view heap");
        assert!(host_heap.mirror(0, start, true).is_some(), "slot 0 mirrored");
        assert!(host_heap.made(0), "slot 0 must be made before eviction");

        // Discovery finds slot 0 for this dead RT candidate.
        let mut raws = std::collections::HashMap::new();
        raws.insert(raw, rt as usize);
        let found = crate::descriptor::evictable_dead_rt_slots(&raws, 100, 10);
        assert_eq!(found.get(&(rt as usize)).map(Vec::as_slice), Some([(heap_at, 0u32)].as_slice()));

        // Mismatched `expected_raw` must leave a concurrently-reused slot untouched.
        assert_eq!(
            crate::descriptor::evict_dead_rt_slots(rt as usize, raw.wrapping_add(0x100), &[(heap_at, 0)]),
            (0, false)
        );
        assert!(host_heap.made(0), "mismatched expected_raw must not evict live slot");

        // Matching `expected_raw` resets the slot cleanly.
        assert_eq!(
            crate::descriptor::evict_dead_rt_slots(rt as usize, raw, &[(heap_at, 0)]),
            (1, false)
        );
        assert!(!host_heap.made(0), "matching expected_raw must clear slot 0");

        crate::descriptor::test_release_heap(h);
        resource_release(rt);
    }

    #[test]
    fn slot_evict_backoff_slows_empty_passes() {
        assert_eq!(slot_evict_backoff_ms(0, false), 15_000);
        assert_eq!(slot_evict_backoff_ms(0, true), 15_000);
        assert_eq!(slot_evict_backoff_ms(10, true), 2_000);
        assert_eq!(slot_evict_backoff_ms(10, false), 5_000);
    }

    #[test]
    fn placed_colour_uav_allocation_keeps_the_next_buffer_clear_of_dcc() {
        let colour = ResourceDesc { flags: 0x00c0_0005, ..texture(320, 180, 62, 1) };
        let buffer = ResourceDesc {
            dimension: BUFFER, width: 115200, height: 1, depth_or_array_size: 1,
            mip_levels: 1, format: 0, layout: 1, flags: 0, ..colour
        };
        let mut offsets = [0; 2];
        let total = place([colour, buffer].iter(), |i, entry| offsets[i] = entry.offset);
        assert_eq!(offsets, [0, 0x30000]);
        assert_eq!((total.size, total.alignment), (0x50000, 0x10000));
    }

    #[test]
    fn allocation_info_preserves_sub_64k_alignments() {
        type GetInfo = extern "system" fn(
            *mut AllocationInfo,
            This,
            u32,
            u32,
            *const ResourceDesc,
        ) -> *mut AllocationInfo;
        type GetInfo2 = extern "system" fn(
            *mut AllocationInfo,
            This,
            u32,
            u32,
            *const ResourceDesc1,
            *mut AllocationInfo1,
        ) -> *mut AllocationInfo;

        let device = crate::device::device();
        let get_info = slot::<GetInfo>(device, 0xc8);
        let get_info2 = slot::<GetInfo2>(device, 0x360);
        let invalid = AllocationInfo {
            size: u64::MAX,
            alignment: 0,
        };
        let invalid_each = AllocationInfo1 {
            offset: u64::MAX,
            alignment: 0,
            size: u64::MAX,
        };
        let wrap1 = |d: ResourceDesc| ResourceDesc1 {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            layout: d.layout,
            flags: d.flags,
            mip_region: [0; 3],
        };

        // 1. Sub-64 KiB console textures keep their 4 KiB and 256-byte alignments,
        // and GetResourceAllocationInfo2's total agrees with each[0].
        let bc7_4k = texture(512, 512, 98, 10);
        let bc7_fp = footprint(&bc7_4k).unwrap();
        assert_eq!(bc7_fp.alignment, 0x1000);
        let mut out = invalid;
        let ret = get_info(&mut out, device, 0, 1, &bc7_4k);
        assert_eq!(ret, &raw mut out);
        assert_eq!(out, bc7_fp);
        let mut each1 = [invalid_each; 1];
        let mut out2 = invalid;
        let bc7_desc1 = [wrap1(bc7_4k)];
        let ret2 = get_info2(
            &mut out2,
            device,
            0,
            1,
            bc7_desc1.as_ptr(),
            each1.as_mut_ptr(),
        );
        assert_eq!(ret2, &raw mut out2);
        assert_eq!(out2, out);
        assert_eq!(
            each1[0],
            AllocationInfo1 {
                offset: 0,
                alignment: bc7_fp.alignment,
                size: bc7_fp.size,
            }
        );

        let linear_256b = ResourceDesc {
            layout: 1,
            ..texture(64, 64, 28, 1)
        };
        let linear_fp = footprint(&linear_256b).unwrap();
        assert_eq!(linear_fp.alignment, 256);
        get_info(&mut out, device, 0, 1, &linear_256b);
        assert_eq!(out, linear_fp);
        let linear_desc1 = [wrap1(linear_256b)];
        get_info2(
            &mut out2,
            device,
            0,
            1,
            linear_desc1.as_ptr(),
            each1.as_mut_ptr(),
        );
        assert_eq!(out2, linear_fp);
        assert_eq!(
            each1[0],
            AllocationInfo1 {
                offset: 0,
                alignment: 256,
                size: linear_fp.size,
            }
        );

        // 2. Mixed sub-64 KiB and 64 KiB arrays preserve offsets and max alignment.
        let sub_pair = [wrap1(linear_256b), wrap1(bc7_4k)];
        let mut each2 = [invalid_each; 2];
        get_info2(
            &mut out2,
            device,
            0,
            2,
            sub_pair.as_ptr(),
            each2.as_mut_ptr(),
        );
        let bc7_off = linear_fp.size.next_multiple_of(bc7_fp.alignment);
        assert_eq!(out2.alignment, bc7_fp.alignment);
        assert_eq!(out2.size, bc7_off + bc7_fp.size);
        assert_eq!(each2[0].offset, 0);
        assert_eq!(each2[1].offset, bc7_off);

        let mixed3 = [wrap1(bc7_4k), wrap1(buffer(100)), wrap1(linear_256b)];
        let mut each3 = [invalid_each; 3];
        get_info2(&mut out2, device, 0, 3, mixed3.as_ptr(), each3.as_mut_ptr());
        let buf_off = bc7_fp.size.next_multiple_of(KIB_64);
        let lin_off = buf_off + KIB_64;
        assert_eq!(
            out2,
            AllocationInfo {
                size: lin_off + linear_fp.size,
                alignment: KIB_64,
            }
        );
        assert_eq!(each3[0].offset, 0);
        assert_eq!(each3[1].offset, buf_off);
        assert_eq!(each3[2].offset, lin_off);
    }

    /// A copy into title subresource `sub` lands in the host copy's level
    /// `level - base` of the same slice, or nowhere: a 1024x1024 BC7
    /// texture of 11 levels whose copy begins at level 3 (128x128, 8
    /// levels) took a copy into title level 0 at its own level 0, which
    /// D3D12 refuses (the list did not close, 0x80070057).
    #[test]
    fn a_copy_into_a_held_copy_takes_its_own_level() {
        // Whole copies: the title's index.
        assert_eq!(host_subresource(0, 11, 0, 11), Some(0));
        assert_eq!(host_subresource(5, 11, 0, 11), Some(5));
        // Begins at level 3: level 0..2 are not held, level 3 is its 0.
        assert_eq!(host_subresource(0, 11, 3, 8), None);
        assert_eq!(host_subresource(2, 11, 3, 8), None);
        assert_eq!(host_subresource(3, 11, 3, 8), Some(0));
        assert_eq!(host_subresource(10, 11, 3, 8), Some(7));
        // Slices: the same slice of the copy (title 11 levels a slice, the
        // copy 8): slice 2, level 4 is title 26, the copy's 2 * 8 + 1.
        assert_eq!(host_subresource(26, 11, 3, 8), Some(17));
        // A copy with fewer levels than the title's past its base.
        assert_eq!(host_subresource(10, 11, 3, 5), None);
        // Sizes: title level 3 of 1024 is the copy's level 0 of 128.
        assert!(same_extent((1024, 1024), 3, (128, 128), 0));
        assert!(!same_extent((1024, 1024), 0, (128, 128), 0), "the refused copy");
        assert!(same_extent((1024, 512), 10, (128, 64), 7), "both 1x1");
        assert!(!same_extent((1024, 1024), 3, (256, 256), 0));
    }

    /// A whole copy between host copies laid out otherwise goes level by
    /// level: a twin whose copy begins at level 3 of 11 (8 held) takes title
    /// levels 3..=10 of each slice from a source holding all 11, at their
    /// own indices at each end; levels it does not hold are left out.
    #[test]
    fn a_whole_copy_into_a_held_twin_takes_the_levels_both_hold() {
        let twin = |sub| host_subresource(sub, 11, 3, 8);
        let source = |sub| host_subresource(sub, 11, 0, 11);
        let pairs = held_pairs(2 * 11, twin, source);
        assert_eq!(pairs.len(), 2 * 8);
        assert_eq!(pairs[0], (0, 3));
        assert_eq!(pairs[7], (7, 10));
        assert_eq!(pairs[8], (8, 14), "slice 1, level 3");
        assert_eq!(pairs[15], (15, 21));
        // The other way round: a held source gives only what it holds.
        let pairs = held_pairs(11, source, twin);
        assert_eq!(pairs, (3..11).map(|l| (l, l - 3)).collect::<Vec<_>>());
        // Nothing held at one end: nothing copied.
        assert!(held_pairs(11, twin, |_| None).is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn a_placed_copy_target_keeps_the_stencil_plane() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        };
        let host = crate::host::host().expect("D3D12 test device");
        struct Texture(This);
        impl Drop for Texture {
            fn drop(&mut self) {
                resource_release(self.0);
            }
        }

        let null = std::ptr::null();
        let desc = ResourceDesc { flags: 2, depth_or_array_size: 2, ..texture(16, 16, 45, 1) };
        let mut out = null;
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
        let texture = Texture(out);
        let (gpu, _) = host_target(texture.0, 0).expect("first depth slice");
        // SAFETY: a live texture.
        let description = unsafe { gpu.GetDesc() };
        assert_eq!((description.MipLevels, description.DepthOrArraySize), (1, 2));
        let mut format = D3D12_FEATURE_DATA_FORMAT_INFO { Format: description.Format, PlaneCount: 0 };
        // SAFETY: the feature query takes this structure's size and address.
        unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut format).cast(), size_of_val(&format) as u32)
        }
        .unwrap();
        assert_eq!(format.PlaneCount, 2);
        for index in [2, 3] {
            let (_, sub) = host_target(texture.0, index).expect("valid stencil plane of a depth-stencil array");
            assert_eq!(sub, index);
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            // SAFETY: the resource is live and the query writes one footprint.
            unsafe {
                host.device.GetCopyableFootprints(&description, sub, 1, 0, Some(&mut footprint), None, None, None);
            }
            assert_eq!((footprint.Footprint.Width, footprint.Footprint.Height), (16, 16));
        }
        assert!(host_target(texture.0, 4).is_none(), "beyond both planes");
    }
}
#[cfg(all(test, windows, feature = "diagnostics"))]
mod htile_tests;
