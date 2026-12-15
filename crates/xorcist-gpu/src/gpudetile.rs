//! Texture detiling on the card (`XORCIST_GPU_DETILE`).
//!
//! Without it a title texture's memory is detiled on the PC into its
//! staging buffer (`crate::texture`, `Staging::detile`): every changed
//! texture is walked element run by element run on the submitting thread
//! and on the threads that detile ahead. With it the staging buffer holds
//! the texture's memory as the title laid it out (one plain copy on the
//! PC), and a shader detiles it on the card into a buffer laid out as the
//! host texture's subresources, from which the list copies as before.
//!
//! What the PC still does per texture: asks the write watch and guards,
//! reads and hashes the memory (change detection is as it was), and copies
//! it into the staging buffer whole. What moves to the card: the address
//! arithmetic of [`xorcist_formats::texture::Layout::detile`], element by
//! element for linear and tiled modes. The shader uses the layout's
//! pattern tables or the configured Series X/S XOR equation.
//!
//! Where it runs: in the list's prelude (`HostList::prelude`), the list
//! that runs just before the list at submission, so nothing the title's
//! list has bound is disturbed. It reads the staging buffer as the card
//! finds it when the prelude runs, which is what the PC wrote by then:
//! the same moment the copy of the CPU path read it.
//!
//! Exact: the shader moves the same bytes to the same places (a unit test
//! compares it with the CPU detile byte for byte on the software adapter);
//! levels on demand that are not the title's are zeros, by a mask the PC
//! writes beside the bytes at each detiling.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use xorcist_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;

/// `XORCIST_GPU_DETILE`: 0 (unset) off; 1 on; `alt` twenty seconds with,
/// twenty without, in turn, each change said in the log. Asked when a
/// texture's staging is made: a texture keeps the way it was made with.
pub(crate) fn on() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: OnceLock<u8> = OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("XORCIST_GPU_DETILE").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "title textures made from now on are detiled {} (XORCIST_GPU_DETILE=alt)",
                    if on { "ON THE CARD" } else { "on the PC, as usual" }
                );
            }
            on
        }
    }
}

/// The root constants of one dispatch (see [`SOURCE`]'s cbuffer).
pub(crate) const CONSTANTS: usize = 24;

/// The shader. One thread writes a whole element of 4, 8 or 16 bytes,
/// or packs the 4 or 2 smaller elements that fit in one word.
/// Separate root SRVs for the tiled bytes and their layout data. CPU
/// staging may bind the same buffer for both. GPU VA reservations bind
/// only the payload, so remapping tiled pages never remaps the equation.
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=24, b0), SRV(t0), UAV(u0), SRV(t1)"
cbuffer P : register(b0) {
    uint flags;       // bit 0: linear, bit 1: the table holds XOR masks
    uint n;           // element bytes: 1, 2, 4, 8, 16
    uint width;       // elements
    uint height;
    uint depth;
    uint first;       // the array slice
    uint slab;        // depth slices a slice of the layout holds
    uint slice_size;
    uint mip_offset;
    uint pitch;       // the mip's padded width in elements
    uint bw;
    uint bh;
    uint log2;        // log2 of the block's bytes
    uint tx;          // the mip's place in the tail block
    uint ty;
    uint tables;      // byte offset of x/y/z tables or XOR equations
    uint dst;         // byte offset of the subresource in the linear buffer
    uint row_pitch;
    uint depth_pitch;
    uint columns;     // threads that write a row
    uint mask_at;     // byte offset of the held levels' mask
    uint mip;
    uint range_begin; // permitted guest bytes, relative to the bound tiled VA
    uint range_end;
};
ByteAddressBuffer src : register(t0);
ByteAddressBuffer layout_data : register(t1);
RWByteAddressBuffer out_buf : register(u0);

uint element(uint x, uint y, uint z) {
    uint s = (first + z) / slab;
    uint inner = (first + z) % slab;
    uint base = s * slice_size + mip_offset;
    if ((flags & 1u) != 0u) {
        return base + (y * pitch + x) * n;
    }
    x += tx;
    y += ty;
    uint row = ((y / bh) * (pitch / bw)) << log2;
    uint col = (x / bw) << log2;
    if ((flags & 2u) != 0u) {
        uint address = 0u;
        uint3 coord = uint3(x, y, first + z);
        for (uint bit = 0u; bit < log2; ++bit) {
            uint3 m = layout_data.Load3(tables + bit * 12u);
            uint3 v = m & coord;
            address |= (countbits(v.x ^ v.y ^ v.z) & 1u) << bit;
        }
        return base + row + col + address;
    }
    uint py = layout_data.Load(tables + 4u * (bw + (y % bh)));
    uint pz = layout_data.Load(tables + 4u * (bw + bh + inner));
    uint px = layout_data.Load(tables + 4u * (x % bw));
    return base + row + col + (py | pz) + px;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
#ifdef DETILE_CACHED
    // The closed recording has a private cache in its linear buffer. Reuse
    // skips source reads and shader writes, then the native copy publishes the
    // cached footprint, including formats without a writable typed UAV.
    if (layout_data.Load(range_begin) != 0u) return;
    if (range_end != 0u && all(id == 0u)) out_buf.Store(range_end, 0u);
#endif
    if (id.x >= columns || id.y >= height || id.z >= depth) return;
    uint at = dst + id.z * depth_pitch + id.y * row_pitch + id.x * max(n, 4u);
    uint held = layout_data.Load(mask_at);
    bool present = mip >= 32u || ((held >> mip) & 1u) != 0u;
    // Wide elements are contiguous. Work out their tiled address once.
    if (n == 16u) {
        uint4 v = 0u;
        if (present) v = src.Load4(element(id.x, id.y, id.z));
        out_buf.Store4(at, v);
        return;
    }
    if (n == 8u) {
        uint2 v = 0u;
        if (present) v = src.Load2(element(id.x, id.y, id.z));
        out_buf.Store2(at, v);
        return;
    }
    uint v = 0u;
    if (present) {
        if (n == 4u) {
            v = src.Load(element(id.x, id.y, id.z));
        } else {
            uint per = n == 1u ? 4u : 2u;
            uint keep = n == 1u ? 0xffu : 0xffffu;
            [unroll]
            for (uint k = 0u; k < 4u; k++) {
                uint x = id.x * per + k;
                if (k < per && x < width) {
                    uint a = element(x, id.y, id.z);
                    uint w = src.Load(a & ~3u);
                    v |= ((w >> ((a & 3u) * 8u)) & keep) << (k * n * 8u);
                }
            }
        }
    }
    out_buf.Store(at, v);
}

// Each lane addresses the same guest element the detile entry point would
// read. Write only element bytes in the selected span, leaving padding and
// other producers' bytes untouched. Two small elements can share a word
// even if their coordinates belong to different rows.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void retile(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.z >= depth) return;
    uint a = element(id.x, id.y, id.z);
    if (a < range_begin || a >= range_end || n > range_end - a) return;
    uint at = dst + id.z * depth_pitch + id.y * row_pitch + id.x * n;
    if (n == 16u) {
        out_buf.Store4(a, src.Load4(at));
    } else if (n == 8u) {
        out_buf.Store2(a, src.Load2(at));
    } else if (n == 4u) {
        out_buf.Store(a, src.Load(at));
    } else {
        uint mask = n == 1u ? 0xffu : 0xffffu;
        uint value = (src.Load(at & ~3u) >> ((at & 3u) * 8u)) & mask;
        uint shift = (a & 3u) * 8u;
        uint word = a & ~3u;
        uint previous;
        out_buf.InterlockedOr(word, 0u, previous);
        [allow_uav_condition]
        for (;;) {
            uint replaced = (previous & ~(mask << shift)) | (value << shift);
            uint observed;
            out_buf.InterlockedCompareExchange(word, previous, replaced, observed);
            if (previous == observed) break;
            previous = observed;
        }
    }
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void expand_discarded_float_depth(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.z >= depth) return;
    uint address = element(id.x, id.y, id.z);
    uint payload = out_buf.Load(address);
    // Expanded accepts normalized depth samples. After DISCARD, a
    // compressed or aliased payload can contain any 32-bit pattern.
    // Preserve legal samples, including negative zero, and give invalid
    // words a legal representative of the discarded contents.
    if (payload > 0x3f800000u && payload != 0x80000000u) payload = 0x3f800000u;
    out_buf.Store(address, payload);
}
"#;

/// The shader's root signature and pipeline.
pub(crate) struct Detiler {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: immutable D3D12 objects, which are free-threaded.
unsafe impl Send for Detiler {}
// SAFETY: as above.
unsafe impl Sync for Detiler {}

/// Compiles [`SOURCE`] (`cs_5_1`, the root signature inside it) on `device`.
pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Detiler> {
    make_entry(device, DetileEntry::Detile)
}

#[derive(Clone, Copy)]
enum DetileEntry {
    Detile,
    Cached,
    Retile,
    UpdateHtileMetadata,
    ExpandDiscardedFloatDepth,
}

fn make_entry(device: &ID3D12Device, entry: DetileEntry) -> windows::core::Result<Detiler> {
    let code = compile_entry(entry)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Detiler { root, pso })
    }
}

fn compile_entry(entry: DetileEntry) -> windows::core::Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_SHADER_MACRO, ID3DBlob};
    let definitions = [D3D_SHADER_MACRO {
        Name: windows::core::s!("DETILE_CACHED"), Definition: windows::core::s!("1"),
    }, D3D_SHADER_MACRO::default()];
    let defines = matches!(entry, DetileEntry::Cached).then_some(definitions.as_ptr());
    let (source, entry) = match entry {
        DetileEntry::UpdateHtileMetadata => (UPDATE_HTILE_METADATA, windows::core::s!("main")),
        DetileEntry::Retile => (SOURCE, windows::core::s!("retile")),
        DetileEntry::ExpandDiscardedFloatDepth => (SOURCE, windows::core::s!("expand_discarded_float_depth")),
        _ => (SOURCE, windows::core::s!("main")),
    };
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out
    // pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("texture detile"),
            defines,
            None,
            entry,
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("the texture detile shader: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

// The mask selects the planes being updated and leaves the VRS fields intact.
// Each lane owns one metadata DWORD.
const UPDATE_HTILE_METADATA: &str = r#"
cbuffer Parameters : register(b0) { uint first_word; uint words; uint value; uint mask; };
RWByteAddressBuffer htile : register(u0);
[RootSignature("RootConstants(num32BitConstants=4, b0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    if (id >= words) return;
    uint address = (first_word + id) * 4;
    htile.Store(address, (htile.Load(address) & ~mask) | value);
}
"#;

pub(crate) fn clear_stencil_metadata(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    range: crate::gpu_va::GpuRead,
    stencil: u8,
) -> windows::core::Result<()> {
    let update = xorcist_formats::htile::Update::fast_clear(xorcist_formats::htile::Mode::Vrs4, None, true)
        .expect("4-bit VRS stencil clear");
    write_htile_metadata(list, host, range, None, update,
        Some(crate::memory_content::HtileWrite::Clear { depth_bits: None, stencil: Some(stencil) }))
}

pub(crate) fn clear_depth_stencil_metadata(
    list: &crate::host::HostList, host: &crate::host::Host, range: crate::gpu_va::GpuRead,
    depth: Option<f32>, stencil: Option<u8>,
) -> windows::core::Result<()> {
    let update = xorcist_formats::htile::Update::fast_clear(xorcist_formats::htile::Mode::Vrs4, depth, stencil.is_some())
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG))?;
    write_htile_metadata(list, host, range, None, update,
        Some(crate::memory_content::HtileWrite::Clear { depth_bits: depth.map(f32::to_bits), stencil }))
}

pub(crate) fn expand_depth_stencil_metadata(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    range: crate::gpu_va::GpuRead,
    spans: Arc<[std::ops::Range<u64>]>,
    precision: xorcist_formats::htile::ZRangePrecision,
    planes: u32,
) -> windows::core::Result<()> {
    use xorcist_formats::htile::{Mode, Update};
    let update = Update::raw_expanded(Mode::Vrs4, precision, planes & 1 != 0, planes & 2 != 0)
        .expect("4-bit VRS expansion");
    write_htile_metadata(list, host, range, Some(spans), update, Some(crate::memory_content::HtileWrite::Expanded { planes }))
}

pub(crate) fn discard_depth_stencil_metadata(
    list: &crate::host::HostList, host: &crate::host::Host, range: crate::gpu_va::GpuRead,
    spans: Arc<[std::ops::Range<u64>]>, precision: xorcist_formats::htile::ZRangePrecision,
    stencil: bool,
) -> windows::core::Result<()> {
    use xorcist_formats::htile::{Mode, Update};
    let expanded = Update::raw_expanded(Mode::Vrs4, precision, true, stencil).expect("4-bit VRS expansion");
    let mut padding = Vec::new();
    let mut start = 0;
    for span in spans.iter() {
        if start < span.start {
            padding.push(start..span.start);
        }
        start = span.end;
    }
    if start < range.bytes {
        padding.push(start..range.bytes);
    }
    if !padding.is_empty() {
        // The DevPC init kernel covers the metadata allocation, including
        // padding. Only the active tiles have an Expanded payload.
        write_htile_metadata(list, host, range.clone(), Some(padding.into()),
            Update { value: 0, mask: expanded.mask }, None)?;
    }
    write_htile_metadata(list, host, range, Some(spans), expanded, Some(crate::memory_content::HtileWrite::DiscardedExpanded))
}

fn write_htile_metadata(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    range: crate::gpu_va::GpuRead,
    stores: Option<Arc<[std::ops::Range<u64>]>>,
    update: xorcist_formats::htile::Update,
    htile: Option<crate::memory_content::HtileWrite>,
) -> windows::core::Result<()> {
    use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
    use windows::core::Error;
    let invalid = || Error::from_hresult(E_INVALIDARG);
    let enhanced = list.list7().filter(|_| (range.target.is_section_texture() || range.target.private_shadow().is_some()) && !list.is_native_compute())
        .ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    let buffer = range.target.buffer().ok_or_else(invalid)?;
    if range.bytes == 0 || !range.bytes.is_multiple_of(4) || !range.offset.is_multiple_of(16)
        || range.bytes > u64::from(u32::MAX)
        || range.offset.checked_add(range.bytes).is_none_or(|end| end > range.target.size())
    {
        return Err(invalid());
    }
    static SHADER: OnceLock<windows::core::Result<Detiler>> = OnceLock::new();
    let shader = SHADER.get_or_init(|| make_entry(&host.device, DetileEntry::UpdateHtileMetadata))
        .as_ref().map_err(Clone::clone)?;
    list.defer_native_read(range.clone());
    list.defer_native_write(crate::gpu_va::GpuWrite {
        target: range.target.clone(), offset: range.offset, bytes: range.bytes, stores: stores.clone(),
        htile,
    });
    list.keep(buffer);
    // SAFETY: the retained reservation covers the validated UAV interval.
    // Each invocation owns exactly one metadata DWORD.
    unsafe {
        if range.target.is_section_texture() {
            list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(buffer)]);
        }
        let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        crate::list::native_buffer_access(enhanced, buffer, scope, access, false);
        list.list.SetPipelineState(&shader.pso);
        list.list.SetComputeRootSignature(&shader.root);
        list.list.SetComputeRootUnorderedAccessView(1, buffer.GetGPUVirtualAddress() + range.offset);
        const CHUNK: u32 = 65_535 * 64;
        let whole = 0..range.bytes;
        for bytes in stores.as_deref().unwrap_or(std::slice::from_ref(&whole)) {
            let end = (bytes.end / 4) as u32;
            for first in (bytes.start as u32 / 4..end).step_by(CHUNK as usize) {
                let count = (end - first).min(CHUNK);
                let constants = [first, count, update.value & update.mask, update.mask];
                list.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                list.list.Dispatch(count.div_ceil(64), 1, 1);
            }
        }
        crate::list::native_buffer_access(enhanced, buffer, scope, access, true);
    }
    list.note_mapped_detile();
    Ok(())
}

/// Complete the sample plane for a discarded float depth resource before
/// publishing Expanded metadata. The guest address equation also protects
/// unused rows, tiles and other physical planes from this write.
pub(crate) fn expand_discarded_float_depth(
    list: &crate::host::HostList, host: &crate::host::Host,
    depth: &crate::resource::MappedTexturePlane, texture: &ID3D12Resource,
) -> windows::core::Result<()> {
    use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
    use windows::core::Error;
    let invalid = || Error::from_hresult(E_INVALIDARG);
    let layout = &depth.layout;
    let source = &depth.source;
    if layout.desc.element_bytes != 4 || layout.desc.samples != 1 || layout.desc.mips != 1 || layout.slices != 1
        || source.bytes != layout.size || source.bytes > u64::from(u32::MAX) || !source.offset.is_multiple_of(16)
        || source.offset.checked_add(source.bytes).is_none_or(|end| end > source.target.size())
    {
        return Err(invalid());
    }
    let enhanced = list.list7().filter(|_| source.target.unordered() && !list.is_native_compute())
        .ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    let buffer = source.target.buffer().ok_or_else(invalid)?;
    let (mut footprint, mut rows) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0);
    // SAFETY: the retained native texture supplies the single plane footprint.
    unsafe { host.device.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0,
        Some(&mut footprint), Some(&mut rows), None, None) };
    let raw = layout_metadata(layout, 0);
    let jobs = jobs_from(layout, &[footprint], &[rows], 1, &raw, 0..1).ok_or_else(invalid)?;
    let (metadata, data) = host.upload_buffer(raw.bytes).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    static SHADER: OnceLock<windows::core::Result<Detiler>> = OnceLock::new();
    let shader = SHADER.get_or_init(|| make_entry(&host.device, DetileEntry::ExpandDiscardedFloatDepth))
        .as_ref().map_err(Clone::clone)?;
    list.defer_native_read(source.clone());
    list.defer_native_write(crate::gpu_va::GpuWrite { target: source.target.clone(), offset: source.offset,
        bytes: source.bytes, stores: None, htile: None });
    list.keep(buffer);
    list.keep(&metadata);
    // SAFETY: both buffers cover their validated intervals on the Direct list.
    unsafe {
        write_tables(layout, &raw, data);
        if source.target.is_section_texture() {
            list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(buffer)]);
        }
        let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        crate::list::native_buffer_access(enhanced, buffer, scope, access, false);
        list.list.SetPipelineState(&shader.pso);
        list.list.SetComputeRootSignature(&shader.root);
        list.list.SetComputeRootUnorderedAccessView(2, buffer.GetGPUVirtualAddress() + source.offset);
        list.list.SetComputeRootShaderResourceView(3, metadata.GetGPUVirtualAddress());
        for job in &jobs {
            list.list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, job.constants.as_ptr().cast(), 0);
            list.list.Dispatch(job.groups[0], job.groups[1], job.groups[2]);
        }
        crate::list::native_buffer_access(enhanced, buffer, scope, access, true);
    }
    list.note_mapped_detile();
    Ok(())
}

/// A checked archive may use the HLSL-specific footprint only for exact CS
/// bytecode from this source and the corresponding entry point.
#[cfg(feature = "diagnostics")]
pub(crate) fn matches_transfer_shader(hash: &[u8; 32], retile: bool) -> bool {
    static HASHES: [OnceLock<Option<blake3::Hash>>; 2] = [const { OnceLock::new() }; 2];
    let entry = if retile { DetileEntry::Retile } else { DetileEntry::Detile };
    HASHES[usize::from(retile)].get_or_init(|| compile_entry(entry).ok().map(|blob| {
        // SAFETY: the local compiled blob owns the whole byte span.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        blake3::hash(bytes)
    })).is_some_and(|expected| expected.as_bytes() == hash)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn matches_cached_shader(hash: &[u8; 32]) -> bool {
    static HASH: OnceLock<Option<blake3::Hash>> = OnceLock::new();
    HASH.get_or_init(|| compile_entry(DetileEntry::Cached).ok().map(|blob| {
        // SAFETY: the blob retains the compiled shader's entire byte span.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        blake3::hash(bytes)
    })).is_some_and(|expected| expected.as_bytes() == hash)
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn cached_shader_fixture() -> windows::core::Result<Vec<u8>> {
    let blob = compile_entry(DetileEntry::Cached)?;
    // SAFETY: the blob retains the compiled shader's entire byte span.
    Ok(unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }.to_vec())
}

/// The host's detiler, made at the first ask; `None` (said once) if the
/// shader could not be made: textures are then detiled on the PC.
pub(crate) fn detiler() -> Option<&'static Detiler> {
    static MADE: OnceLock<Option<Detiler>> = OnceLock::new();
    MADE.get_or_init(|| {
        let host = crate::host::host()?;
        match make(&host.device) {
            Ok(d) => {
                tracing::info!("title textures are detiled on the card (XORCIST_GPU_DETILE)");
                Some(d)
            }
            Err(e) => {
                tracing::warn!(error = %e, "XORCIST_GPU_DETILE: the detile shader could not be made; textures are detiled on the PC");
                None
            }
        }
    })
    .as_ref()
}

/// Where things lie in a texture's staging buffer on the card's way: the
/// tiled bytes at 0, the held levels' mask, the pattern tables, and the
/// buffer's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Raw {
    pub(crate) mask_at: u64,
    pub(crate) tables_at: u64,
    pub(crate) bytes: u64,
}

pub(crate) fn raw_layout(layout: &Layout) -> Raw {
    let mask_at = layout.size.next_multiple_of(16);
    layout_metadata(layout, mask_at)
}

pub(crate) fn layout_metadata(layout: &Layout, mask_at: u64) -> Raw {
    let tables_at = mask_at + 16;
    let words = layout.xor_equation().map_or_else(
        || layout.pattern_tables().iter().map(|table| table.len()).sum(),
        |equations| equations.len() * 3,
    );
    Raw {
        mask_at,
        tables_at,
        bytes: tables_at + 4 * words as u64,
    }
}

/// Writes the pattern tables of `layout` and an all-held mask into the
/// staging buffer's mapping `data` ([`raw_layout`]'s places).
///
/// # Safety
/// `data` is the mapping of a buffer of at least `raw.bytes` bytes that
/// nothing else writes now.
pub(crate) unsafe fn write_tables(layout: &Layout, raw: &Raw, data: *mut u8) {
    let mut at = raw.tables_at as usize;
    // SAFETY: inside the buffer, by the caller's word.
    unsafe {
        write_mask(raw, data, u32::MAX);
        data.add((raw.mask_at + 4) as usize).write_bytes(0, (raw.tables_at - raw.mask_at - 4) as usize);
        let mut write = |v| {
            data.add(at).cast::<u32>().write_unaligned(v);
            at += 4;
        };
        if let Some(equations) = layout.xor_equation() {
            for &mask in equations.iter().flatten() {
                write(u32::from(mask));
            }
        } else {
            for table in layout.pattern_tables() {
                for &v in table {
                    write(v);
                }
            }
        }
    }
}

/// Retile's pattern tables and all-held mask are immutable. Use their exact
/// byte sequence as the key: subresource geometry and the destination range
/// live in each dispatch's root constants. A list retains its own reference
/// until its fence passes, including after the cache evicts that allocation.
#[derive(Default)]
struct RetileLayouts(Mutex<VecDeque<(Vec<u8>, ID3D12Resource)>>);

const KEPT_RETILE_LAYOUTS: usize = 32;

impl RetileLayouts {
    fn upload(&self, host: &crate::host::Host, bytes: &[u8], private: bool) -> Option<ID3D12Resource> {
        let allocate = || {
            let (resource, data) = host.upload_buffer(bytes.len() as u64)?;
            // SAFETY: this new upload's mapping spans the complete table; it is
            // initialized before the resource can be read by any command list.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
            Some(resource)
        };
        if private {
            return allocate();
        }
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(index) = entries.iter().position(|(key, _)| key == bytes) {
            let entry = entries.remove(index)?;
            let resource = entry.1.clone();
            entries.push_front(entry);
            return Some(resource);
        }
        let resource = allocate()?;
        // Bound cache ownership only. An uncommon layout can always be used.
        if entries.len() == KEPT_RETILE_LAYOUTS {
            entries.pop_back();
        }
        entries.push_front((bytes.to_vec(), resource.clone()));
        Some(resource)
    }
}

/// Writes the held levels' mask (a bit a level; levels past 31 are held).
///
/// # Safety
/// As [`write_tables`].
pub(crate) unsafe fn write_mask(raw: &Raw, data: *mut u8, held: u32) {
    // SAFETY: inside the buffer, by the caller's word.
    unsafe { data.add(raw.mask_at as usize).cast::<u32>().write_unaligned(held) };
}

/// One subresource's dispatch: its constants and its groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Job {
    pub(crate) constants: [u32; CONSTANTS],
    pub(crate) groups: [u32; 3],
}

/// The dispatches that detile every subresource of `layout` into a buffer
/// laid out as `footprints` (and `rows`), subresource `i` being mip
/// `i % mips` of slice `i / mips`; `None` if one cannot be detiled this
/// way (the texture is then detiled on the PC).
pub(crate) fn jobs(
    layout: &Layout,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    raw: &Raw,
) -> Option<Vec<Job>> {
    jobs_from(layout, footprints, rows, mips, raw, 0..)
}

fn jobs_from(
    layout: &Layout,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    raw: &Raw,
    subresources: impl Iterator<Item = u32>,
) -> Option<Vec<Job>> {
    let tables_at = u32::try_from(raw.tables_at).ok()?;
    let mask_at = u32::try_from(raw.mask_at).ok()?;
    let mut out = Vec::with_capacity(footprints.len());
    for ((footprint, &row_count), subresource) in footprints.iter().zip(rows).zip(subresources) {
        let (mip, slice) = (subresource % mips, subresource / mips);
        let p = layout.detile_params(mip, slice)?;
        let f = footprint.Footprint;
        let bytes = u64::from(p.width) * u64::from(p.element_bytes);
        let depth_pitch = u64::from(f.RowPitch) * u64::from(row_count);
        let end = footprint.Offset + depth_pitch * u64::from(f.Depth);
        if bytes > u64::from(f.RowPitch)
            || p.height > row_count
            || p.depth > f.Depth
            || end > u64::from(u32::MAX)
            || p.height > 65535
            || p.depth > 65535
        {
            return None;
        }
        let columns = if p.element_bytes >= 4 { p.width } else { bytes.div_ceil(4) as u32 };
        out.push(Job {
            constants: [
                u32::from(p.linear) | (u32::from(layout.xor_equation().is_some()) << 1),
                p.element_bytes,
                p.width,
                p.height,
                p.depth,
                p.first,
                p.slab,
                p.slice_size,
                p.mip_offset,
                p.pitch,
                p.block_w,
                p.block_h,
                p.block_log2,
                p.tail_x,
                p.tail_y,
                tables_at,
                footprint.Offset as u32,
                f.RowPitch,
                depth_pitch as u32,
                columns,
                mask_at,
                mip,
                0,
                0,
            ],
            groups: [columns.div_ceil(64), p.height, p.depth],
        });
    }
    Some(out)
}

/// Records the detiling of `raw` (a staging buffer on the card's way, in
/// an upload heap) into `linear` (a buffer shaders may write, in the
/// common state): `linear` goes to unordered access, the dispatches run,
/// and it goes back to the common state, from which the copies into the
/// texture take it (a buffer is promoted to the copy source state by the
/// copy itself). Leaves the list's compute root signature and pipeline
/// set to the detiler's.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    d: &Detiler,
    tiled: u64,
    metadata: &ID3D12Resource,
    linear: &ID3D12Resource,
    jobs: &[Job],
) {
    use crate::host::transition;
    // SAFETY: an open list; live buffers the caller keeps until the list
    // has run; the detiler's own root signature.
    unsafe {
        crate::barstat::rb(list, &[transition(linear, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(&d.root);
        list.SetPipelineState(&d.pso);
        list.SetComputeRootShaderResourceView(1, tiled);
        list.SetComputeRootUnorderedAccessView(2, linear.GetGPUVirtualAddress());
        list.SetComputeRootShaderResourceView(3, metadata.GetGPUVirtualAddress());
        for job in jobs {
            list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, job.constants.as_ptr().cast(), 0);
            list.Dispatch(job.groups[0], job.groups[1], job.groups[2]);
        }
        crate::barstat::rb(list, &[transition(linear, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
    }
}

/// Records one producer into an already initialized guest-byte buffer. The
/// root UAV starts at that producer's guest offset in the buffer. The caller
/// owns the buffer transitions, and serializes conflicting producers.
fn record_retile(
    list: &ID3D12GraphicsCommandList,
    shader: &Detiler,
    linear: &ID3D12Resource,
    metadata: &ID3D12Resource,
    tiled: u64,
    range: std::ops::Range<u32>,
    jobs: &[Job],
) {
    // Guest physical spans are page-aligned. Keep even the largest elements
    // whole at the boundary, and keep each UAV address naturally aligned.
    assert!(range.start <= range.end && range.start.is_multiple_of(16) && range.end.is_multiple_of(16));
    assert!(tiled.is_multiple_of(16));
    // SAFETY: the caller keeps the buffers alive and covers the read and
    // write ranges with the required resource states.
    unsafe {
        list.SetComputeRootSignature(&shader.root);
        list.SetPipelineState(&shader.pso);
        list.SetComputeRootShaderResourceView(1, linear.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, tiled);
        list.SetComputeRootShaderResourceView(3, metadata.GetGPUVirtualAddress());
        for job in jobs {
            let mut constants = job.constants;
            constants[22] = range.start;
            constants[23] = range.end;
            list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, constants.as_ptr().cast(), 0);
            list.Dispatch(constants[2].div_ceil(64), job.groups[1], job.groups[2]);
        }
    }
}

/// Padded byte interval covering one mip of a single-sample 2D array slice.
/// A tail mip may touch any part of its swizzle block. Dword accesses can
/// also reach padding next to a narrow element.
pub(crate) fn mapped_mip_span(layout: &Layout, mip: u32, slice: u32) -> Option<std::ops::Range<u64>> {
    use xorcist_formats::texture::Dimension;
    if layout.desc.dimension != Dimension::Tex2d || layout.desc.samples != 1 || slice >= layout.slices {
        return None;
    }
    let m = layout.mips.get(mip as usize)?;
    let base = u64::from(slice).checked_mul(layout.slice_size)?;
    let bytes = if m.tail.is_some() {
        layout.alignment
    } else {
        u64::from(m.pitch).checked_mul(u64::from(m.rows))?
            .checked_mul(u64::from(layout.desc.element_bytes))?
    };
    let start = base.checked_add(m.offset)?;
    let end = start.checked_add(bytes)?.checked_next_multiple_of(16)?;
    let start = start & !15;
    (base <= start && start < end && end <= base.checked_add(layout.slice_size)? && end <= layout.size)
        .then_some(start..end)
}

fn mapped_read_spans(layout: &Layout, selection: &crate::texture::MappedSubresources) -> Vec<std::ops::Range<u64>> {
    use xorcist_formats::texture::Dimension;
    if layout.desc.dimension != Dimension::Tex2d || !layout.slice_size.is_multiple_of(4) {
        return std::iter::once(0..layout.size).collect();
    }
    let slices = |slice: u32| u64::from(slice) * layout.slice_size;
    if selection.mips == (0..layout.desc.mips) {
        return std::iter::once(slices(selection.slices.start)..slices(selection.slices.end)).collect();
    }
    let mut spans = Vec::new();
    for slice in selection.slices.clone() {
        let first = spans.len();
        for mip in selection.mips.clone() {
            let Some(span) = mapped_mip_span(layout, mip, slice) else {
                spans.truncate(first);
                spans.push(slices(slice)..slices(slice + 1));
                break;
            };
            spans.push(span);
        }
    }
    spans.sort_unstable_by_key(|span| span.start);
    let mut count = 0;
    for i in 0..spans.len() {
        let (start, end) = (spans[i].start, spans[i].end);
        if count > 0 && spans[count - 1].end >= start {
            spans[count - 1].end = spans[count - 1].end.max(end);
        } else {
            spans[count] = start..end;
            count += 1;
        }
    }
    spans.truncate(count);
    spans
}

fn native_plane_base(desc: &D3D12_RESOURCE_DESC, plane: u32) -> Option<u32> {
    match (plane, desc.Format.0) {
        (0, _) => Some(0),
        (1, 19 | 20 | 44 | 45) if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D =>
            u32::from(desc.MipLevels).checked_mul(u32::from(desc.DepthOrArraySize)),
        _ => None,
    }
}

pub(crate) fn publish_mapped_plane(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    source: &crate::gpu_va::GpuRead,
    layout: &Layout,
    texture: &ID3D12Resource,
    subresource: u32,
    plane: u32,
) -> windows::core::Result<()> {
    publish_mapped_plane_at(list, host, source, layout, texture, subresource, plane, None)
}

/// Publish from COPY_SOURCE into the reservation used for detile. An
/// optional writable alias is bound to the selected backing at Execute.
#[expect(clippy::too_many_arguments, reason = "The optional execution-time alias is independent of the source plane and host texture")]
pub(crate) fn publish_mapped_plane_at(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    source: &crate::gpu_va::GpuRead,
    layout: &Layout,
    texture: &ID3D12Resource,
    subresource: u32,
    plane: u32,
    alias: Option<&crate::gpu_va::DetileAlias>,
) -> windows::core::Result<()> {
    let end = subresource.checked_add(1)
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG))?;
    publish_mapped_plane_range(list, host, source, layout, texture,
        PlaneSubresources { plane, subresources: subresource..end }, alias)
}

pub(crate) fn publish_mapped_texture_plane(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: &crate::resource::MappedTexturePlane,
    texture: &ID3D12Resource,
    plane: u32,
) -> windows::core::Result<()> {
    let slices = if data.layout.desc.dimension == xorcist_formats::texture::Dimension::Tex3d { 1 } else { data.layout.slices };
    let end = data.layout.desc.mips.checked_mul(slices)
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG))?;
    publish_mapped_plane_range(list, host, &data.source, &data.layout, texture,
        PlaneSubresources { plane, subresources: 0..end }, None)
}

struct PlaneSubresources {
    plane: u32,
    subresources: std::ops::Range<u32>,
}

fn publish_mapped_plane_range(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    source: &crate::gpu_va::GpuRead,
    layout: &Layout,
    texture: &ID3D12Resource,
    selection: PlaneSubresources,
    alias: Option<&crate::gpu_va::DetileAlias>,
) -> windows::core::Result<()> {
    use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
    use windows::core::Error;
    let PlaneSubresources { plane, subresources } = selection;
    let invalid = || Error::from_hresult(E_INVALIDARG);
    let enhanced = list.list7().filter(|_| source.target.unordered())
        .ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    let (native, offset) = match alias {
        Some(alias) if alias.writable => (&alias.buffer, alias.offset),
        Some(_) => return Err(invalid()),
        None => (source.target.buffer().ok_or_else(invalid)?, source.offset),
    };
    // SAFETY: the live host texture has the shape of the guest plane.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels);
    let count = u32::try_from(subresources.len()).ok().filter(|count| *count != 0).ok_or_else(invalid)?;
    let native_subresource = native_plane_base(&desc, plane).and_then(|base| base.checked_add(subresources.start)).ok_or_else(invalid)?;
    let (mut single_footprint, mut single_row) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0);
    let (mut batch_footprints, mut batch_rows);
    let (footprints, rows) = if count == 1 {
        (std::slice::from_mut(&mut single_footprint), std::slice::from_mut(&mut single_row))
    } else {
        batch_footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        batch_rows = vec![0; count as usize];
        (batch_footprints.as_mut_slice(), batch_rows.as_mut_slice())
    };
    let mut bytes = 0;
    // SAFETY: both arrays have space for every footprint in the run.
    unsafe { host.device.GetCopyableFootprints(&desc, native_subresource, count, 0,
        Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut bytes)) };
    if bytes == 0 || bytes > u64::from(u32::MAX) {
        return Err(invalid());
    }
    let raw = layout_metadata(layout, 0);
    let jobs = jobs_from(layout, footprints, rows, mips, &raw, subresources.clone()).ok_or_else(invalid)?;
    // A whole plane writes all subresources and preserves padding in place.
    // A single write retains the narrower physical ownership interval.
    let span = if count == 1 {
        mapped_mip_span(layout, subresources.start % mips, subresources.start / mips).unwrap_or(0..source.bytes)
    } else {
        0..source.bytes
    };
    let (start, end) = (span.start, span.end);
    if start >= end || end > source.bytes || !source.offset.is_multiple_of(16) {
        return Err(invalid());
    }
    let range = u32::try_from(start).map_err(|_| invalid())?..
        u32::try_from(end.checked_next_multiple_of(16).ok_or_else(invalid)?).map_err(|_| invalid())?;
    static SHADER: OnceLock<windows::core::Result<Detiler>> = OnceLock::new();
    let shader = SHADER.get_or_init(|| make_entry(&host.device, DetileEntry::Retile))
        .as_ref().map_err(Clone::clone)?;
    // Narrow elements load the containing DWORD, including on the last row.
    // Native replay assigns a unique immutable layout to each scratch resource.
    #[cfg(feature = "diagnostics")]
    let private_scratch = crate::replay::record::on();
    #[cfg(not(feature = "diagnostics"))]
    let private_scratch = false;
    let linear_bytes = bytes.next_multiple_of(4);
    let scratch = if private_scratch { host.uav_buffer_now(linear_bytes) }
        else { list.ordered_texture_scratch(host, linear_bytes) }.ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    let mut tables = vec![0; raw.bytes as usize];
    // SAFETY: the vector covers the full immutable table.
    unsafe { write_tables(layout, &raw, tables.as_mut_ptr()) };
    static LAYOUTS: RetileLayouts = RetileLayouts(Mutex::new(VecDeque::new()));
    let metadata = LAYOUTS.upload(host, &tables, private_scratch).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    #[cfg(feature = "diagnostics")]
    if private_scratch {
        crate::replay::record::register_immutable_layout(&metadata, &shader.pso, &scratch, true, &tables);
    }
    // SAFETY: the recording retains the scratch. On Direct the explicit
    // transitions make unrelated retile dispatches on the same queue reuse
    // it in order, even in one batched execution. Compute and capture have
    // private scratch. No contents survive this copy and dispatch pair.
    unsafe {
        let common = D3D12_RESOURCE_STATE_COMMON;
        let copy = D3D12_RESOURCE_STATE_COPY_DEST;
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        list.list.ResourceBarrier(&[crate::host::transition(&scratch, common, copy)]);
        for (index, &footprint) in (native_subresource..).zip(footprints.iter()) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&scratch),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.list.ResourceBarrier(&[crate::host::transition(&scratch, copy, srv)]);
        if alias.is_some() || source.target.private_shadow().is_none() {
            list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
        }
        let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        crate::list::native_buffer_access(enhanced, native, scope, access, false);
        record_retile(&list.list, shader, &scratch, &metadata, native.GetGPUVirtualAddress() + offset, range, &jobs);
        crate::list::native_buffer_access(enhanced, native, scope, access, true);
        list.list.ResourceBarrier(&[crate::host::transition(&scratch, srv, common)]);
    }
    list.keep(texture);
    list.keep(&metadata);
    if private_scratch {
        list.keep(&scratch);
    }
    // A writable alias uses the late range reserved by its corresponding
    // detile. The recording address must not enter the physical access plan.
    if alias.is_none() {
        list.defer_native_write(crate::gpu_va::GpuWrite { target: source.target.clone(),
            offset: source.offset + start, bytes: end - start, stores: None, htile: None });
    }
    list.note_mapped_detile();
    Ok(())
}

/// Record a native detile of a guest GPU mapping. The queue's access plan
/// resolves and retains the backing at submission, including ordinary
/// XMem refreshes and preceding remaps. The address itself is stable.
fn record_mapped(
    list: &crate::host::HostList,
    d: &Detiler,
    source: &crate::gpu_va::GpuRead,
    alias: Option<&crate::gpu_va::DetileAlias>,
    metadata: &ID3D12Resource,
    linear: &ID3D12Resource,
    jobs: &[Job],
) -> windows::core::Result<()> {
    let enhanced = list.list7().ok_or_else(windows::core::Error::empty)?;
    let (tiled, offset) = match alias {
        Some(alias) => (&alias.buffer, alias.offset),
        None => (source.target.buffer().ok_or_else(windows::core::Error::empty)?, source.offset),
    };
    record_reserved(enhanced, d, tiled, offset, alias.is_some(), metadata, linear, jobs);
    Ok(())
}

/// Record the address-space and shader operations shared by a guest detile
/// and its native replay validation.
#[expect(clippy::too_many_arguments, reason = "The reservation and staging buffers have independent lifetimes")]
pub(crate) fn record_reserved(
    list: &ID3D12GraphicsCommandList7,
    d: &Detiler,
    tiled: &ID3D12Resource,
    offset: u64,
    activate_alias: bool,
    metadata: &ID3D12Resource,
    linear: &ID3D12Resource,
    jobs: &[Job],
) {
    let base: &ID3D12GraphicsCommandList = list;
    // SAFETY: the published access retains the reservation. The caller
    // retains metadata and output until its submission fence completes.
    unsafe {
        if activate_alias {
            base.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(tiled)]);
        }
        let scope = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        crate::list::native_buffer_access(list, tiled, scope, access, false);
        record(base, d, tiled.GetGPUVirtualAddress() + offset, metadata, linear, jobs);
        crate::list::native_buffer_access(list, tiled, scope, access, true);
    }
}

/// A sampled host texture's upload recorded against a guest tiled buffer.
/// A recording retains its scratch and immutable metadata until retirement.
/// The queue resolves physical pages from `source` for each execution.
#[expect(clippy::too_many_arguments, reason = "The caller selects a host view, a cached representation and a late alias independently")]
pub(crate) fn upload_mapped(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    source: crate::gpu_va::GpuRead,
    layout: &Layout,
    texture: &ID3D12Resource,
    subresources: Option<crate::texture::MappedSubresources>,
    representation: Option<std::sync::Arc<crate::resource::HostTexture>>,
    alias: Option<std::sync::Arc<crate::gpu_va::DetileAlias>>,
) -> windows::core::Result<()> {
    upload_mapped_plane(list, host, source, layout, texture, subresources, representation, alias, 0)
}

#[expect(clippy::too_many_arguments, reason = "Plane, view selection, cached representation and late alias can vary independently")]
pub(crate) fn upload_mapped_plane(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    source: crate::gpu_va::GpuRead,
    layout: &Layout,
    texture: &ID3D12Resource,
    subresources: Option<crate::texture::MappedSubresources>,
    representation: Option<std::sync::Arc<crate::resource::HostTexture>>,
    alias: Option<std::sync::Arc<crate::gpu_va::DetileAlias>>,
    plane: u32,
) -> windows::core::Result<()> {
    use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
    use windows::core::Error;
    use xorcist_formats::texture::{Dimension, format};

    let d = detiler().ok_or_else(|| Error::from_hresult(E_NOTIMPL))?;
    // SAFETY: the source reservation and destination are live.
    let desc = unsafe { texture.GetDesc() };
    let plane_base = native_plane_base(&desc, plane).ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    let tiled = source.target.buffer().ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    // SAFETY: the source reservation owns the live tiled buffer.
    let tiled_width = unsafe { tiled.GetDesc() }.Width;
    let dimension = match layout.desc.dimension {
        Dimension::Tex1d => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        Dimension::Tex2d => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Dimension::Tex3d => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    };
    if source.bytes != layout.size || !source.offset.is_multiple_of(16)
        || source.offset.checked_add(source.bytes).is_none_or(|end| end > tiled_width)
        || desc.SampleDesc.Count != 1
        || (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
            && !matches!((desc.Format.0, plane), (19 | 20 | 39 | 40 | 53 | 55, _) | (44 | 45, 1)))
        || desc.Dimension != dimension || desc.Width != u64::from(layout.desc.width)
        || desc.Height != layout.desc.height || u32::from(desc.DepthOrArraySize) != layout.desc.depth
        || u32::from(desc.MipLevels) != layout.desc.mips || layout.desc.samples != 1
        || format(desc.Format.0 as u32).is_none_or(|f| {
            let bytes = if plane == 0 { f.bytes } else { 1 };
            (plane != 0 && !f.stencil) || bytes != layout.desc.element_bytes || f.block != layout.desc.block
        })
    {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    let mips = u32::from(desc.MipLevels);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    let selection = subresources.unwrap_or(crate::texture::MappedSubresources { mips: 0..mips, slices: 0..slices });
    if selection.mips.is_empty() || selection.slices.is_empty() || selection.mips.end > mips || selection.slices.end > slices {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    // The shader addresses array slices as slice * slice_size plus a
    // slice-local mip/block offset. Keep the original root SRV base, but
    // resolve and refresh only the slices the dispatched jobs can load.
    let write_alias = alias.as_ref().is_some_and(|alias| alias.writable);
    if write_alias && (selection.mips.len() != 1 || selection.slices.len() != 1 || representation.is_none()) {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    let spans = if write_alias {
        std::iter::once(mapped_mip_span(layout, selection.mips.start, selection.slices.start)
            .unwrap_or(0..source.bytes)).collect()
    } else {
        mapped_read_spans(layout, &selection)
    };
    if spans.iter().any(|span| span.end > source.bytes) {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    let reads = spans.into_iter().map(|span| crate::gpu_va::GpuRead {
        target: source.target.clone(), offset: source.offset + span.start, bytes: span.end - span.start,
    }).collect::<Vec<_>>();
    let count = selection.mips.len() * selection.slices.len();
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count];
    let mut rows = vec![0; count];
    let mut indices = Vec::with_capacity(count);
    let mut total = 0u64;
    let mip_count = selection.mips.len();
    let contiguous = mip_count == mips as usize;
    let run_size = if contiguous { count } else { mip_count };
    for (run, (footprints, rows)) in footprints.chunks_exact_mut(run_size).zip(rows.chunks_exact_mut(run_size)).enumerate() {
        let first = plane_base + (selection.slices.start + run as u32) * mips + selection.mips.start;
        let base = total.checked_next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
            .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
        // SAFETY: both slices have one entry per requested subresource.
        unsafe { host.device.GetCopyableFootprints(&desc, first, run_size as u32, base,
            Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, None) };
        let last = footprints.last().expect("nonempty footprint run");
        let extent = u64::from(last.Footprint.RowPitch) * u64::from(rows[run_size - 1]) * u64::from(last.Footprint.Depth);
        total = last.Offset.checked_add(extent).filter(|&end| extent != 0 && end <= u64::from(u32::MAX))
            .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
        indices.extend(first..first + run_size as u32);
    }
    let raw = layout_metadata(layout, 0);
    let mut jobs = jobs_from(layout, &footprints, &rows, mips, &raw, indices.iter().map(|index| index - plane_base))
        .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    let representation = representation.filter(|_| list.is_native_compute());
    let cached = representation.is_some() && !write_alias;
    let predicate = if cached {
        Some(raw.bytes.checked_next_multiple_of(8).filter(|&offset| offset <= u64::from(u32::MAX))
            .ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?)
    } else {
        None
    };
    let d = if cached {
        static CACHED: OnceLock<windows::core::Result<Detiler>> = OnceLock::new();
        CACHED.get_or_init(|| make_entry(&host.device, DetileEntry::Cached)).as_ref().map_err(Clone::clone)?
    } else {
        d
    };
    let metadata_bytes = predicate.map_or(Some(raw.bytes), |offset| offset.checked_add(8))
        .ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    let (metadata, data) = host.upload_buffer(metadata_bytes).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    let bytes = total.checked_next_multiple_of(4).filter(|bytes| (1..=u64::from(u32::MAX)).contains(bytes))
        .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    let witness = if cfg!(test) && cached && crate::asked_for!("XORCIST_TEST_DETILE_PROBE") {
        bytes.checked_add(4).filter(|&end| end <= u64::from(u32::MAX))
            .map(|_| bytes).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?
    } else {
        0
    };
    if let Some(offset) = predicate {
        for job in &mut jobs {
            job.constants[22] = offset as u32;
        }
        if let Some(first) = jobs.first_mut() {
            first.constants[23] = witness as u32;
        }
    }
    let linear = host.uav_buffer_now(bytes + u64::from(witness != 0) * 4)
        .ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
    #[cfg(feature = "diagnostics")]
    if let Some(offset) = predicate {
        // SAFETY: initialise the alignment padding as well as the bytes the
        // immutable layout tables below overwrite. The recorder reads this prefix.
        unsafe { data.write_bytes(0, offset as usize) };
        crate::replay::record::register_detile_metadata(&metadata);
        crate::replay::record::register_detile_scratch(&linear);
        crate::replay::record::register_detile_texture(texture);
    }
    // SAFETY: the mapping is exclusive and holds the full metadata span.
    unsafe { write_tables(layout, &raw, data) };
    #[cfg(feature = "diagnostics")]
    if predicate.is_none() {
        // SAFETY: write_tables initialized all the immutable layout bytes, including padding.
        crate::replay::record::register_immutable_layout(&metadata, &d.pso, &linear, false,
            unsafe { std::slice::from_raw_parts(data, raw.bytes as usize) });
    }
    #[cfg(test)]
    if witness != 0 {
        let (poison, word) = host.upload_buffer(4).ok_or_else(|| Error::from_hresult(E_OUTOFMEMORY))?;
        // SAFETY: poison is live and initialized before this recording can run.
        // This witness is after every copied footprint. On a hit the
        // shader leaves it untouched and the copy still sees valid texels.
        unsafe {
            word.cast::<u32>().write(u32::MAX);
            list.list.ResourceBarrier(&[crate::host::transition(&linear, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&linear, witness, &poison, 0, 4);
            list.list.ResourceBarrier(&[crate::host::transition(&linear, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        list.keep(&poison);
    }
    if representation.is_some() {
        // SAFETY: the aligned predicate lies in the retained upload buffer.
        // Its value is read by the shader through the layout SRV.
        let address = predicate.map(|offset| unsafe {
            let address = data.add(offset as usize).cast::<u64>();
            address.write(0);
            address as usize
        });
        list.defer_detile(crate::gpu_va::DetileUse {
            sources: reads.clone(), alias: alias.clone(), source_base: source.offset,
            packed_texels: alias.as_ref().and_then(|_| crate::gpu_va::PackedTextureCoverage::new(layout, &indices, plane_base)),
            cache: Default::default(), predicate: address,
            #[cfg(test)]
            subresources: indices.clone(),
            #[cfg(feature = "diagnostics")]
            captured_metadata: predicate.map(|offset| (metadata.clone(), offset as usize)),
            #[cfg(test)]
            scratch: linear.clone(),
            #[cfg(test)]
            witness,
            #[cfg(test)]
            reuses: std::sync::Arc::default(),
        });
    }
    record_mapped(list, d, &source, alias.as_deref(), &metadata, &linear, &jobs)?;
    if alias.is_none() {
        list.defer_native_texture_reads(reads, source.offset, layout, &indices, plane_base);
    }
    // SAFETY: the detile leaves its output in COMMON. The caller has put the
    // destination texture in COPY_DEST. The list retains both resources.
    unsafe {
        for (subresource, footprint) in indices.into_iter().zip(footprints) {
            let source = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&linear),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
            let destination = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource } };
            list.list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
        }
    }
    list.keep(&metadata);
    list.keep(&linear);
    list.keep(texture);
    Ok(())
}

/// Since the last frame-rate line: textures detiled on the card, their
/// dispatches, the bytes the PC copied into staging buffers whole for
/// them, and the microseconds that copying took; textures whose staging
/// was made for the card's way, and those that could not take it.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[cfg(test)]
mod tests {
    use super::*;
    use xorcist_formats::texture::{Dimension, PipeConfig, Swizzle, Texture, TextureDesc};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    impl Rig {
        /// The software adapter only (never the card).
        fn new() -> Option<Rig> {
            // SAFETY: plain object creation on a device of our own.
            unsafe {
                let adapter = crate::host::warp_adapter().ok()?;
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                Self::on(device?, D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
        }

        fn on(device: ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> Option<Rig> {
            // SAFETY: queue, allocator and list share this device and type.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, kind, &allocator, None).ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Rig { device, queue, allocator, list, fence, event, submitted: 0 })
            }
        }

        fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            record(&self.list);
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = windows::core::Interface::cast(&self.list).unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                assert_eq!(WaitForSingleObject(self.event, 60_000), WAIT_OBJECT_0, "the GPU detile did not finish");
                let removed = self.device.GetDeviceRemovedReason();
                assert!(removed.is_ok(), "device lost: {removed:?}");
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        fn buffer(&self, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes.max(1),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain buffer creation.
            unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out).unwrap() };
            out.unwrap()
        }
    }

    fn map(buffer: &ID3D12Resource) -> *mut u8 {
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of our own.
        unsafe { buffer.Map(0, None, Some(&mut data)).unwrap() };
        data.cast()
    }

    /// A texture case: console description and the host's.
    #[derive(Clone, Copy)]
    struct Case {
        dimension: Dimension,
        width: u32,
        height: u32,
        depth: u32,
        mips: u32,
        format: DXGI_FORMAT,
        swizzle: Swizzle,
    }

    /// The bytes the CPU detile and the card detile leave in a buffer laid
    /// out as the host texture's subresources, for `case`, from the same
    /// pseudo-random tiled bytes; `held` as the mask of held levels (the
    /// CPU's zeros for the others, as `Staging::detile` writes them).
    fn both(rig: &mut Rig, d: &Detiler, case: &Case, held: u32, pipes: PipeConfig) -> bool {
        let texture = Texture::new(&TextureDesc {
            dimension: case.dimension,
            width: case.width,
            height: case.height,
            depth_or_array: case.depth,
            mips: case.mips,
            format: case.format.0 as u32,
            samples: 1,
            swizzle: case.swizzle,
        })
        .unwrap();
        let mut layout = texture.planes[0].layout.clone();
        layout.configure_xor(pipes);
        let three_d = case.dimension == Dimension::Tex3d;
        let host_desc = D3D12_RESOURCE_DESC {
            Dimension: if three_d { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
            Width: u64::from(case.width),
            Height: case.height,
            DepthOrArraySize: case.depth as u16,
            MipLevels: case.mips as u16,
            Format: case.format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let count = if three_d { case.mips } else { case.mips * case.depth };
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut total = 0u64;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            rig.device.GetCopyableFootprints(&host_desc, 0, count, 0, Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total));
        }
        // The title's bytes.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(case.width * 31 + case.height);
        let tiled: Vec<u8> = (0..layout.size)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            })
            .collect();
        // The CPU's way, as `Staging::detile`.
        // (A last row's padding lies past `total`: room for the CPU's fills.)
        let mut cpu = vec![0xA5u8; total as usize + 4096];
        for (i, (footprint, &r)) in footprints.iter().zip(&rows).enumerate() {
            let (mip, slice) = (i as u32 % case.mips, i as u32 / case.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * r as usize * f.Depth as usize;
            let linear = &mut cpu[footprint.Offset as usize..][..len];
            if case.dimension == Dimension::Tex2d {
                let span = mapped_mip_span(&layout, mip, slice).expect("2D guest mip storage");
                let level = &layout.mips[mip as usize];
                for y in 0..level.height {
                    for x in 0..level.width {
                        let at = layout.offset(mip, x, y, slice).unwrap();
                        assert!(span.start <= at && at + u64::from(layout.desc.element_bytes) <= span.end,
                            "element outside mapped mip storage for {:?} mip {mip}, slice {slice}", case.swizzle);
                    }
                }
            }
            if mip < 32 && held & (1 << mip) == 0 {
                linear.fill(0);
                continue;
            }
            layout.detile(&tiled, mip, slice, linear, pitch, pitch * r as usize).unwrap();
        }
        // The card's way.
        let raw = raw_layout(&layout);
        let jobs = jobs(&layout, &footprints, &rows, case.mips, &raw).expect("detilable on the card");
        let upload = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, raw.bytes);
        let data = map(&upload);
        // SAFETY: the mapping holds `raw.bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(tiled.as_ptr(), data, tiled.len());
            write_tables(&layout, &raw, data);
            write_mask(&raw, data, held);
        }
        let linear = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, total);
        let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, total);
        rig.run(|list| {
            // SAFETY: the upload buffer stays alive until this run retires.
            record(list, d, unsafe { upload.GetGPUVirtualAddress() }, &upload, &linear, &jobs);
            // SAFETY: an open list; the buffers outlive the run. The linear
            // buffer is promoted to the copy source state by the copy.
            unsafe { list.CopyBufferRegion(&back, 0, &linear, 0, total) };
        });
        let read = map(&back);
        // SAFETY: the read-back buffer holds `total` bytes the list wrote.
        let card = unsafe { std::slice::from_raw_parts(read.cast_const(), total as usize) };
        // A row's own bytes must agree (the rest of a pitch is padding the
        // copy into the texture never reads).
        let mut same = true;
        for (i, (footprint, &r)) in footprints.iter().zip(&rows).enumerate() {
            let mip = i as u32 % case.mips;
            let m = &layout.mips[mip as usize];
            let n = layout.desc.element_bytes as usize;
            let f = footprint.Footprint;
            for z in 0..m.depth as usize {
                for y in 0..m.height as usize {
                    let at = footprint.Offset as usize + z * f.RowPitch as usize * r as usize + y * f.RowPitch as usize;
                    let own = m.width as usize * n;
                    if cpu[at..at + own] != card[at..at + own] {
                        if same {
                            eprintln!(
                                "{:?} {}x{}x{} {:?}: subresource {i} (mip {mip}) row {y} depth {z} differs",
                                case.swizzle, case.width, case.height, case.depth, case.format
                            );
                        }
                        same = false;
                    }
                }
            }
        }
        same
    }

    /// The card detiles every addressable mode as the CPU does, byte for
    /// byte, on the software adapter: BC and plain formats of every element
    /// size, mip tails, arrays, thick 3D, linear, and levels on demand that
    /// are not the title's.
    #[test]
    fn the_card_detiles_as_the_cpu_does() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no software adapter: not run");
            return;
        };
        let d = make(&rig.device).expect("the detile shader compiles");
        let t2 = |width, height, mips, format, swizzle| Case { dimension: Dimension::Tex2d, width, height, depth: 1, mips, format, swizzle };
        let cases = [
            t2(1024, 1024, 11, DXGI_FORMAT_BC7_UNORM, Swizzle::SW_64KB_S),
            t2(516, 264, 10, DXGI_FORMAT_BC1_UNORM, Swizzle::SW_64KB_S),
            t2(256, 256, 9, DXGI_FORMAT_BC3_UNORM, Swizzle::SW_4KB_S),
            t2(100, 60, 7, DXGI_FORMAT_BC5_UNORM, Swizzle::SW_4KB_S),
            t2(300, 200, 9, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S),
            t2(129, 65, 8, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_4KB_S),
            t2(97, 61, 7, DXGI_FORMAT_R8_UNORM, Swizzle::SW_64KB_S),
            t2(77, 33, 7, DXGI_FORMAT_R16_UNORM, Swizzle::SW_4KB_D),
            t2(64, 64, 7, DXGI_FORMAT_R16G16B16A16_FLOAT, Swizzle::SW_64KB_D),
            t2(50, 30, 6, DXGI_FORMAT_R32G32B32A32_FLOAT, Swizzle::SW_256B_S),
            t2(33, 17, 6, DXGI_FORMAT_R8_UNORM, Swizzle::SW_256B_D),
            t2(130, 70, 8, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::LINEAR),
            t2(61, 3, 6, DXGI_FORMAT_R8_UNORM, Swizzle::LINEAR),
            Case { depth: 6, ..t2(128, 128, 8, DXGI_FORMAT_BC1_UNORM, Swizzle::SW_4KB_S) },
            Case { depth: 3, ..t2(70, 70, 4, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S) },
            Case { dimension: Dimension::Tex3d, depth: 16, ..t2(64, 32, 7, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_4KB_S) },
            Case { dimension: Dimension::Tex3d, depth: 5, ..t2(67, 24, 6, DXGI_FORMAT_R16G16B16A16_FLOAT, Swizzle::SW_4KB_S) },
            Case { dimension: Dimension::Tex3d, depth: 40, ..t2(33, 20, 6, DXGI_FORMAT_R16_UNORM, Swizzle::SW_64KB_S) },
        ];
        let pipes = PipeConfig::Pipes32Packers8;
        let mut all = true;
        for case in &cases {
            all &= both(&mut rig, &d, case, u32::MAX, pipes);
        }
        // Levels on demand: levels 0 and 1 not the title's (zeros), the rest held.
        all &= both(&mut rig, &d, &cases[0], !0b11, pipes);
        all &= both(&mut rig, &d, &cases[1], !0b10, pipes);
        all &= both(&mut rig, &d, &cases[4], !0b1, pipes);
        assert!(all, "the card's detiling differs from the CPU's (see above)");
    }

    #[test]
    #[ignore = "requires a native D3D12 adapter"]
    fn xor_textures_detile_on_native_compute() {
        let host = crate::host::host().expect("native D3D12 adapter");
        let mut rig = Rig::on(host.device.clone(), D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .expect("native Compute queue");
        let detiler = make(&rig.device).expect("detile shader");
        let base = Case {
            dimension: Dimension::Tex2d, width: 547, height: 301, depth: 3, mips: 7,
            format: DXGI_FORMAT_R8G8B8A8_UNORM, swizzle: Swizzle::SW_64KB_R_X,
        };
        let cases = [
            base,
            Case { format: DXGI_FORMAT_BC7_UNORM, swizzle: Swizzle::SW_64KB_S_X, ..base },
            Case { format: DXGI_FORMAT_R8_UNORM, swizzle: Swizzle::SW_4KB_D_X, ..base },
            Case { width: 67, height: 39, depth: 17, mips: 5, dimension: Dimension::Tex3d,
                format: DXGI_FORMAT_R16_UNORM, swizzle: Swizzle::SW_64KB_S_X },
        ];
        for pipes in [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8] {
            for case in &cases {
                assert!(both(&mut rig, &detiler, case, !0b10, pipes));
            }
        }
        eprintln!("native Compute: Xbox XOR detile matched all subresource bytes for eight Series X/S cases");
    }

    #[test]
    #[ignore = "requires a native D3D12 adapter"]
    fn native_retile_preserves_overlapping_guest_bytes() {
        const PAGE: usize = 65536;
        const WIDTH: u32 = 513;
        const HEIGHT: u32 = 257;
        const MIPS: u32 = 6;
        const SLICES: u32 = 2;
        let host = crate::host::host().expect("native D3D12 adapter");
        let mut rig = Rig::on(host.device.clone(), D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("native Compute queue");
        let retile = make_entry(&rig.device, DetileEntry::Retile).expect("retile shader");
        let detile = make(&rig.device).expect("detile shader");
        let layouts = RetileLayouts::default();
        let prepare = |format: DXGI_FORMAT, swizzle, pipes, salt: usize| {
            let texture = Texture::new(&TextureDesc {
                dimension: Dimension::Tex2d, width: WIDTH, height: HEIGHT, depth_or_array: SLICES,
                mips: MIPS, format: format.0 as u32, samples: 1, swizzle,
            }).unwrap();
            let mut layout = texture.planes[0].layout.clone();
            layout.configure_xor(pipes);
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: u64::from(WIDTH),
                Height: HEIGHT, DepthOrArraySize: SLICES as u16, MipLevels: MIPS as u16,
                Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            const COUNT: usize = (MIPS * SLICES) as usize;
            let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); COUNT];
            let mut rows = [0; COUNT];
            // SAFETY: the two output arrays have COUNT entries.
            unsafe {
                rig.device.GetCopyableFootprints(&desc, 0, COUNT as u32, 0,
                    Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, None);
            }
            let last = footprints[COUNT - 1];
            let bytes = last.Offset + u64::from(last.Footprint.RowPitch * rows[COUNT - 1]);
            let linear = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ, bytes);
            let raw = layout_metadata(&layout, 0);
            let mut tables = vec![0; raw.bytes as usize];
            // SAFETY: the vector covers the full immutable table.
            unsafe { write_tables(&layout, &raw, tables.as_mut_ptr()) };
            let metadata = layouts.upload(host, &tables, false).unwrap();
            assert_eq!(layouts.upload(host, &tables, false).unwrap(), metadata);
            assert_ne!(layouts.upload(host, &tables, true).unwrap(), metadata);
            let jobs = jobs(&layout, &footprints, &rows, MIPS, &raw).unwrap();
            let payload: Vec<u8> = (0..bytes as usize).map(|i| (i ^ (i >> 7) ^ (i >> 13) ^ salt) as u8).collect();
            // SAFETY: the mapping holds exactly bytes and no command is reading it yet.
            unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), map(&linear), payload.len()) };
            (layout, linear, metadata, jobs, footprints, rows, payload, tables)
        };
        let (a_layout, a_linear, a_meta, a_jobs, a_fp, a_rows, a_payload, a_tables) =
            prepare(DXGI_FORMAT_R8_UNORM, Swizzle::SW_4KB_D_X, PipeConfig::Pipes8Packers4, 0x31);
        let (b_layout, b_linear, b_meta, b_jobs, b_fp, b_rows, b_payload, _) =
            prepare(DXGI_FORMAT_R16_UNORM, Swizzle::SW_64KB_S_X, PipeConfig::Pipes32Packers8, 0xD6);
        assert_ne!(a_meta, b_meta);

        let bytes = (a_layout.size as usize).max(PAGE + b_layout.size as usize).next_multiple_of(PAGE);
        let initial: Vec<u8> = (0..bytes).map(|i| (i.wrapping_mul(3) ^ (i >> 9) ^ 0xCB) as u8).collect();
        let upload = rig.buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ, bytes as u64);
        let physical = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST, bytes as u64);
        let a_read = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, bytes as u64);
        let both_read = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, bytes as u64);
        let sampled = rig.buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON, b_payload.len() as u64);
        let sampled_read = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, b_payload.len() as u64);
        // SAFETY: the upload buffer holds bytes and is still unsubmitted.
        unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr(), map(&upload), bytes) };
        let first = PAGE..3 * PAGE;
        let second = PAGE..3 * PAGE;
        let overlay = |backing: &mut [u8], base: usize, layout: &Layout, range: std::ops::Range<usize>,
                       footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], rows: &[u32], payload: &[u8]| {
            let mut encoded = backing[base..base + layout.size as usize].to_vec();
            for (i, (fp, &rows)) in footprints.iter().zip(rows).enumerate() {
                let pitch = fp.Footprint.RowPitch as usize;
                let at = fp.Offset as usize;
                layout.tile(&mut encoded, i as u32 % MIPS, i as u32 / MIPS,
                    &payload[at..at + pitch * rows as usize], pitch, pitch * rows as usize).unwrap();
            }
            backing[base + range.start..base + range.end].copy_from_slice(&encoded[range]);
        };
        let mut a_expected = initial;
        overlay(&mut a_expected, 0, &a_layout, first.clone(), &a_fp, &a_rows, &a_payload);
        let mut both_expected = a_expected.clone();
        overlay(&mut both_expected, PAGE, &b_layout, second.clone(), &b_fp, &b_rows, &b_payload);
        assert_ne!(&a_expected[2 * PAGE..3 * PAGE], &both_expected[2 * PAGE..3 * PAGE], "both producers change the overlap");
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        rig.run(|list| {
            use crate::host::transition;
            // SAFETY: the lists and buffers remain live until the run fences.
            // The UAV and SRV bind offset views into the same actual buffer.
            unsafe {
                let base = physical.GetGPUVirtualAddress();
                list.CopyBufferRegion(&physical, 0, &upload, 0, bytes as u64);
                list.ResourceBarrier(&[transition(&physical, D3D12_RESOURCE_STATE_COPY_DEST, uav)]);
                record_retile(list, &retile, &a_linear, &a_meta, base,
                    first.start as u32..first.end as u32, &a_jobs);
                list.ResourceBarrier(&[transition(&physical, uav, copy)]);
                list.CopyBufferRegion(&a_read, 0, &physical, 0, bytes as u64);
                list.ResourceBarrier(&[transition(&physical, copy, uav)]);
                record_retile(list, &retile, &b_linear, &b_meta, base + PAGE as u64,
                    second.start as u32..second.end as u32, &b_jobs);
                list.ResourceBarrier(&[transition(&physical, uav, copy)]);
                list.CopyBufferRegion(&both_read, 0, &physical, 0, bytes as u64);
                list.ResourceBarrier(&[transition(&physical, copy, read)]);
                record(list, &detile, base + PAGE as u64, &b_meta, &sampled, &b_jobs);
                list.CopyBufferRegion(&sampled_read, 0, &sampled, 0, b_payload.len() as u64);
            }
            // The recording holds both original allocations even after eviction.
            for byte in 0..KEPT_RETILE_LAYOUTS as u8 {
                layouts.upload(host, &[byte; 16], false).unwrap();
            }
            assert_ne!(layouts.upload(host, &a_tables, false).unwrap(), a_meta);
        });
        for (resource, expected) in [(a_read, &a_expected), (both_read, &both_expected)] {
            // SAFETY: the readback has the full buffer size and its copy has retired.
            let actual = unsafe { std::slice::from_raw_parts(map(&resource), bytes) };
            assert_eq!(actual.iter().zip(expected).position(|(a, b)| a != b), None, "physical byte differs");
        }
        if let Some(dir) = std::env::var_os("XORCIST_XG_OVERLAY_ORACLE") {
            let dir = std::path::Path::new(&dir);
            for (file, expected) in [("first.bin", &a_expected), ("both.bin", &both_expected)] {
                let oracle = std::fs::read(dir.join(file)).expect("local XG_XS overlay fixture");
                assert_eq!(oracle.len(), bytes, "{file}: physical backing length");
                assert_eq!(oracle.iter().zip(expected).position(|(a, b)| a != b), None, "{file}: XG_XS physical byte differs");
            }
            eprintln!("offline XG_XS matched both guest byte projections");
        }
        // SAFETY: the readback has the full padded footprint size and its copy has retired.
        let actual = unsafe { std::slice::from_raw_parts(map(&sampled_read), b_payload.len()) };
        let tiled = &both_expected[PAGE..PAGE + b_layout.size as usize];
        for (i, (fp, &rows)) in b_fp.iter().zip(&b_rows).enumerate() {
            let pitch = fp.Footprint.RowPitch as usize;
            let mip = i as u32 % MIPS;
            let at = fp.Offset as usize;
            let mut expected = vec![0; pitch * rows as usize];
            b_layout.detile(tiled, mip, i as u32 / MIPS, &mut expected, pitch, pitch * rows as usize).unwrap();
            let row_bytes = b_layout.mips[mip as usize].width as usize * 2;
            for (y, row) in expected.chunks_exact(pitch).enumerate() {
                assert_eq!(&actual[at + y * pitch..][..row_bytes], &row[..row_bytes], "subresource {i}, row {y}");
            }
        }
        assert_eq!(host.log_messages(), None);
        eprintln!("native Compute: incompatible guest layouts preserve physical bytes across a partial overlap");
    }

    #[test]
    #[ignore = "requires a native D3D12 adapter and XORCIST_GPU_DETILE=1"]
    fn placed_xor_texture_upload_uses_the_runtime_detiler() {
        use crate::memcalls::sys::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const WIDTH: usize = 128;
        const HEIGHT: usize = 128;
        const PITCH: usize = WIDTH * 4;
        const BYTES: usize = PITCH * HEIGHT;
        let host = crate::host::host().expect("native D3D12 adapter");
        assert!(on());
        let desc = [3u32, 0, 0, 0, WIDTH as u32, 0, HEIGHT as u32, 0x1_0001, 28, 1, 0, 0x11b, 0, 0];
        let size = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: this test owns the full committed buffer until the fence.
        let memory = unsafe {
            VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        }.cast::<u8>();
        assert!(!memory.is_null());
        let texture = crate::resource::texture_at(memory as u64, &desc).unwrap();
        let (layout, at, capacity) = crate::resource::title_texture(texture).unwrap();
        let expected = (0..BYTES).map(|i| (i ^ (i >> 7) ^ (i >> 12)) as u8).collect::<Vec<_>>();
        // SAFETY: the aligned guest allocation contains this plane.
        let tiled = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, capacity) };
        layout.tile(tiled, 0, 0, &expected, PITCH, BYTES).unwrap();
        let copy = crate::resource::host_copy(texture).unwrap();
        let list = host.new_list().unwrap();
        crate::texture::upload_from(&list, texture, 0);
        assert!(crate::texture::is_staged(texture));
        crate::list::ensure_state(&list, texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let back = host.read_back_buffer(BYTES as u64).unwrap();
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed resource pointers remain live through execution.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: WIDTH as u32, Height: HEIGHT as u32,
                        Depth: 1, RowPitch: PITCH as u32,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed resource pointers remain live through execution.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let before = STATS[0].load(std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the list is open and both copy footprints describe live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        list.close();
        host.execute(&[&list]);
        assert_eq!(STATS[0].load(std::sync::atomic::Ordering::Relaxed) - before, 1);
        assert_eq!(host.log_messages(), None);
        // SAFETY: execution has fenced the readback and the guest allocation is still live.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(map(&back).cast_const(), BYTES), expected);
            back.Unmap(0, None);
            crate::title_memory_freed(memory as usize, size);
            assert_ne!(VirtualFree(memory.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The costs this replaces, on this PC (run alone, in release:
    /// `cargo test --release -p xorcist-gpu --lib gpudetile::tests::cpu_costs -- --ignored --nocapture`).
    #[test]
    #[ignore = "a timing, not a check"]
    fn cpu_costs() {
        for (width, mips, format, swizzle) in [
            (2048u32, 12u32, DXGI_FORMAT_BC7_UNORM, Swizzle::SW_64KB_S),
            (2048, 12, DXGI_FORMAT_BC1_UNORM, Swizzle::SW_64KB_S),
            (1024, 11, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S),
            (512, 10, DXGI_FORMAT_BC7_UNORM, Swizzle::SW_4KB_S),
            (1024, 11, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_4KB_S),
        ] {
            let texture = Texture::new(&TextureDesc {
                dimension: Dimension::Tex2d,
                width,
                height: width,
                depth_or_array: 1,
                mips,
                format: format.0 as u32,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let layout = &texture.planes[0].layout;
            // Copies of the title's bytes past the CPU's caches (some 200
            // MB), read in turn: cold, as title memory is.
            let copies = ((200usize << 20) / layout.size as usize).clamp(2, 64);
            let tiled: Vec<Vec<u8>> = (0..copies).map(|c| (0..layout.size).map(|i| (i * 7 + c as u64) as u8).collect()).collect();
            // Linear rows of 256-byte aligned pitch, subresources 512 aligned.
            let mut places = vec![];
            let mut total = 0usize;
            for m in &layout.mips {
                let pitch = (m.width as usize * layout.desc.element_bytes as usize).next_multiple_of(256);
                places.push((total, pitch, m.height as usize));
                total = (total + pitch * m.height as usize).next_multiple_of(512);
            }
            // Destinations in write-combined memory, as an upload heap's
            // mapping is on a card.
            let wc = |bytes: usize| -> &'static mut [u8] {
                use crate::memcalls::sys::*;
                // SAFETY: a fresh allocation of our own, never freed (a test).
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE | PAGE_WRITECOMBINE);
                    assert!(!at.is_null());
                    std::slice::from_raw_parts_mut(at.cast::<u8>(), bytes)
                }
            };
            let linear = wc(total + 4096);
            let raw = wc(layout.size as usize);
            let time = |f: &mut dyn FnMut(&[u8])| {
                let started = std::time::Instant::now();
                for t in &tiled {
                    f(t);
                }
                started.elapsed().as_secs_f64() / copies as f64
            };
            let detile = time(&mut |t| {
                for (mip, &(at, pitch, h)) in places.iter().enumerate() {
                    layout.detile(t, mip as u32, 0, &mut linear[at..], pitch, pitch * h).unwrap();
                }
            });
            let copy = time(&mut |t| {
                raw.copy_from_slice(t);
                std::hint::black_box(&raw);
            });
            let hash = time(&mut |t| {
                std::hint::black_box(blake3::hash(t));
            });
            let mb = layout.size as f64 / 1e6;
            eprintln!(
                "{swizzle:?} {width}x{width} {format:?}: {mb:.1} MB, cold, into write-combined memory; detile {:.2} ms ({:.1} GB/s), plain copy {:.2} ms ({:.1} GB/s), blake3 {:.2} ms ({:.1} GB/s)",
                detile * 1e3,
                mb / detile / 1e3,
                copy * 1e3,
                mb / copy / 1e3,
                hash * 1e3,
                mb / hash / 1e3
            );
        }
    }
}
