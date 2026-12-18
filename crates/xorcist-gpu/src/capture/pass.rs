//! Small, ordered snapshots of bound textures around graphics or compute work.
//! An end-of-frame dump can contain a later alias or another writer's output.

use super::*;
use crate::host::HostList;
use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

pub(crate) struct Request {
    shader: String,
    pub(crate) binding: Binding,
    full: bool,
    rows: Option<u32>,
    mip: Option<u32>,
    pub(crate) plane: Option<Plane>,
    claimed: AtomicBool,
    reported: AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Binding {
    Table { root: u8, dwords: u32 },
    RenderTarget(u8),
    DepthTarget,
    IndirectDispatch,
    IndirectSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plane {
    Depth = 0,
    Stencil = 1,
}

impl Request {
    fn parse(entry: &str) -> Option<Self> {
        let (shader, slot) = entry.trim().split_once(':')?;
        let (slot, plane) = if let Some(slot) = slot.strip_suffix(":depth") {
            (slot, Some(Plane::Depth))
        } else if let Some(slot) = slot.strip_suffix(":stencil") {
            (slot, Some(Plane::Stencil))
        } else {
            (slot, None)
        };
        let (slot, rows) = match slot.rsplit_once(":rows=") {
            Some((slot, rows)) if plane.is_none() => (slot, Some(rows.parse::<u32>().ok().filter(|&n| n != 0)?)),
            Some(_) => return None,
            None => (slot, None),
        };
        let (slot, full) = slot.strip_suffix(":full").map_or((slot, false), |slot| (slot, true));
        if rows.is_some() && full { return None }
        let (slot, mip) = match slot.rsplit_once(":mip=") {
            Some((slot, mip)) if full => (slot, Some(mip.parse().ok()?)),
            Some(_) => return None,
            None => (slot, None),
        };
        if shader.len() != 16 || !shader.bytes().all(|b| b.is_ascii_hexdigit()) { return None }
        let binding = if slot == "indirect" {
            if full || rows.is_some() { return None }
            Binding::IndirectDispatch
        } else if slot == "indirect-source" && !full && rows.is_none() {
            Binding::IndirectSource
        } else if slot == "dsv" && plane.is_some() {
            Binding::DepthTarget
        } else {
            let (root, dwords) = slot.split_once(':')?;
            if root == "rtv" {
                Binding::RenderTarget(dwords.parse().ok().filter(|&slot| slot < 8)?)
            } else {
                Binding::Table { root: root.parse().ok()?, dwords: dwords.parse().ok()? }
            }
        };
        if plane.is_some() && (full || !matches!(binding, Binding::Table { .. } | Binding::DepthTarget)) { return None }
        Some(Self { shader: shader.to_ascii_lowercase(), binding, full, rows, mip, plane,
            claimed: AtomicBool::new(false), reported: AtomicBool::new(false) })
    }

    pub(crate) fn unavailable(&self, reason: &str) {
        if !self.reported.swap(true, Ordering::Relaxed) {
            tracing::warn!(shader = %self.shader, binding = ?self.binding, reason,
                "pass sample unavailable");
        }
    }
}

/// `XORCIST_DUMP_PASSES=shader:root:dwords,shader:rtv:slot,...` captures at
/// most eight bindings on their first recorded use. Append `:full` for a
/// full texture footprint up to 2 MiB, `:mip=N:full` for a specific native
/// mip, or `:rows=N` for the first N rows of a colour target within that limit.
/// `XORCIST_DUMP_PASSES_WORLD_OFFSET` restricts the requests to a frame after
/// the first world Present recorded by `XORCIST_CAPTURE_WORLD`.
/// `shader:indirect` captures the arguments of a single indirect compute
/// or mesh dispatch without a count buffer. `shader:indirect-source` observes
/// its source buffer. Table CBVs and buffer SRVs use up to 4 KiB.
/// A table buffer UAV captures up to 4 KiB before and after the command
/// when its existing backing supports an ordered Direct readback.
/// One `:depth` or `:stencil` request captures the full plane. Use
/// `shader:dsv:stencil` or `shader:dsv:depth` for a bound DSV before
/// and after a draw. Both copies share the 8 MiB limit.
/// This can observe
/// work that runs before the next frame number is known at Present.
pub(crate) fn for_shader(shader: &str) -> impl Iterator<Item = &'static Request> {
    static WORLD_OFFSET: OnceLock<Option<u64>> = OnceLock::new();
    let offset = *WORLD_OFFSET.get_or_init(|| std::env::var("XORCIST_DUMP_PASSES_WORLD_OFFSET").ok()?.parse().ok());
    let in_frame = offset.is_none_or(|offset| {
        (crate::queue::presented() + 1).checked_sub(WORLD.load(Ordering::Relaxed)) == Some(offset)
    });
    static REQUESTS: OnceLock<Vec<Request>> = OnceLock::new();
    REQUESTS.get_or_init(|| {
        std::env::var("XORCIST_DUMP_PASSES").ok().map_or_else(Vec::new, |value| {
            let mut plane = false;
            value.split(',').filter_map(Request::parse)
                .filter(|request| request.plane.is_none() || !std::mem::replace(&mut plane, true))
                .take(8).collect()
        })
    }).iter().filter(move |r| in_frame && r.shader == shader && !r.claimed.load(Ordering::Relaxed) && folder().is_some())
}

#[derive(Clone)]
pub(crate) struct BufferRange {
    pub(crate) buffer: ID3D12Resource,
    offset: u64,
    len: u64,
    placed_or_paged: bool,
    title: Option<(u64, u64)>,
}

pub(crate) type Constants = Vec<((u64, u32), BufferRange)>;

pub(crate) enum BoundInput {
    Texture(ID3D12Resource, u64),
    Constant(BufferRange),
    Buffer(BufferRange),
    WritableBuffer(BufferRange),
}

impl BufferRange {
    /// Find the title byte range in the exact backing that the descriptor
    /// already shows. The observer never allocates or refreshes a Shadow.
    pub(crate) fn from_shadow(buffer: ID3D12Resource, address: u64, bytes: u64) -> Option<Self> {
        let mut range = None;
        let mut inspect = |shadow: &std::sync::Arc<crate::shadow::Shadow>| {
            if shadow.buffer == buffer && shadow.left(address) >= bytes && shadow.offset_in(address).is_some() {
                range = Some((shadow.offset(address), shadow.in_place() || shadow.paged()));
            }
        };
        if let Some(shadow) = crate::shadow::peek_exact(address, bytes) {
            inspect(&shadow);
        }
        crate::shadow::for_each_overlapping(address, bytes, inspect);
        let (offset, placed_or_paged) = range?;
        Some(Self { buffer, offset, len: bytes.min(4096), placed_or_paged, title: None })
    }

    pub(crate) fn at_title_view(mut self, handle: u64, address: u64) -> Self {
        self.title = Some((handle, address));
        self
    }
}
thread_local! {
    static CONSTANTS: RefCell<Option<Constants>> = const { RefCell::new(None) };
}

pub(crate) fn table_constants<T>(enabled: bool, tables: impl FnOnce() -> T) -> (T, Constants) {
    if !enabled { return (tables(), Vec::new()) }
    CONSTANTS.with(|constants| *constants.borrow_mut() = Some(Vec::new()));
    let result = tables();
    (result, CONSTANTS.with(|constants| constants.borrow_mut().take().unwrap_or_default()))
}

/// Called at the native CBV write, while the actual buffer and offset are known.
pub(crate) fn note_constant(heap: u64, index: u32, buffer: &ID3D12Resource, offset: u64, len: u32) {
    CONSTANTS.with(|constants| {
        let mut tracked = constants.borrow_mut();
        if let Some(tracked) = tracked.as_mut().filter(|tracked| tracked.len() < 128) {
            tracked.push(((heap, index), BufferRange {
                buffer: buffer.clone(), offset, len: u64::from(len.min(4096)), placed_or_paged: false, title: None,
            }));
        }
    });
}

enum Layout {
    Grid(D3D12_RESOURCE_DESC),
    Footprint { footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT, subresource: u32, rows: Option<u32> },
    Buffer { offset: u64, common_scope: bool },
}

pub(crate) struct Sample {
    name: String,
    request: &'static Request,
    read: crate::texback::ReadBack,
    texture: ID3D12Resource,
    layout: Layout,
    state: D3D12_RESOURCE_STATES,
    stride: u64,
    copies: u64,
    saved: AtomicBool,
}

impl Sample {
    /// `state` belongs to the recording's already-bound copy. Leave it as
    /// found so later title barriers still use the same before-state.
    pub(crate) fn record(list: &HostList, request: &'static Request, resource: usize,
        texture: &ID3D12Resource, state: u32,
    ) -> Option<Self> {
        let frame = crate::queue::presented() + 1;
        // SAFETY: the command list's recorded state retains this copy.
        let desc = unsafe { texture.GetDesc() };
        let mip = request.mip.unwrap_or(0);
        let depth = desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let format = desc.Format.0;
        let supported = if depth {
            matches!(format, 19..=21 | 39..=41 | 44..=46 | 53..=56)
        } else {
            matches!(format, 1..=4 | 9..=14 | 15..=18 | 24..=32 | 33..=38 | 39..=43 | 53..=59 | 60..=65 | 67 | 87 | 90..=91)
        };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1
            || request.mip.is_none() && desc.MipLevels != 1
            || mip >= u32::from(desc.MipLevels) || desc.SampleDesc.Count != 1
            || request.plane.is_some() != depth || !supported
            || request.plane == Some(Plane::Stencil) && !crate::alias_rt::has_stencil(texture)
        {
            request.unavailable("requires a selected single-sample, single-slice colour mip or an available depth/stencil plane");
            return None;
        }
        let copies = if depth && request.binding != Binding::DepthTarget { 1 } else { 2 };
        let (layout, stride, shape) = if request.full || depth || request.rows.is_some() {
            let subresource = mip + request.plane.map_or(0, |plane| plane as u32 * u32::from(desc.MipLevels));
            let mut extent = desc;
            if let Some(rows) = request.rows {
                if rows > desc.Height {
                    request.unavailable("requested rows exceed texture height");
                    return None;
                }
                extent.Height = rows;
            }
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0;
            // SAFETY: exactly one subresource and output storage.
            unsafe {
                crate::host::host()?.device.GetCopyableFootprints(&extent, subresource, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let limit = if depth { (8 << 20) / copies } else { 2 << 20 };
            if bytes == 0 || bytes > limit {
                request.unavailable("full footprint is invalid or exceeds the size limit");
                return None;
            }
            let pitch = footprint.Footprint.RowPitch;
            let shape = request.rows.map_or_else(|| format!("pitch{pitch}"), |rows| format!("rows{rows}-pitch{pitch}"));
            (Layout::Footprint { footprint, subresource, rows: request.rows }, bytes.next_multiple_of(512), shape)
        } else {
            (Layout::Grid(desc), PROBE_BYTES, format!("grid{GRID}-stride{SLOT}"))
        };
        let read = Self::reserve(list, request, copies * stride)?;
        let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
        let name = format!("{}-{resource:#x}-{}x{}-f{}-{shape}", Self::label(frame, request),
            (desc.Width >> mip).max(1), (desc.Height >> mip).max(1), desc.Format.0);
        let sample = Self { name, request, read, texture: texture.clone(), layout, state, stride, copies, saved: AtomicBool::new(false) };
        sample.copy(list, 0);
        Some(sample)
    }

    pub(crate) fn buffer(list: &HostList, request: &'static Request, source: &BufferRange, constant: bool, writable: bool) -> Option<Self> {
        use crate::residency::{HeapClass, class_of};
        if request.plane.is_some() || request.rows.is_some() {
            request.unavailable("a plane or row request requires a texture binding");
            return None;
        }
        // SAFETY: the live buffer is retained by the bound table snapshot.
        let size = unsafe { source.buffer.GetDesc().Width };
        let class = class_of(&source.buffer);
        let upload = matches!(class, HeapClass::Staging | HeapClass::MappedVram);
        let common = source.placed_or_paged || matches!(class, HeapClass::DeviceLocal | HeapClass::CpuVisible);
        if writable && upload || !upload && (!common || list.list7().is_none()) {
            request.unavailable("buffer has no supported Direct readback scope");
            return None;
        }
        if source.len == 0 || source.offset.checked_add(source.len)? > size { return None }
        let copies = if writable { 2 } else { 1 };
        let read = Self::reserve(list, request, copies * source.len)?;
        let kind = if constant { "cbv" } else { "buffer" };
        let name = format!("{}-{kind}-{}B", Self::label(crate::queue::presented() + 1, request), source.len);
        if !writable && let Some((handle, address)) = source.title {
            crate::descriptor::host::view_history::report_buffer(name.as_str(), handle, address);
            let mut cpu = [0; 512];
            let len = (source.len as usize).min(cpu.len());
            let mut read = 0;
            // SAFETY: ReadProcessMemory reports unreadable title memory as an
            // error. The destination covers the bounded byte count.
            let seen = unsafe {
                windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(), address as *const _,
                    cpu.as_mut_ptr().cast(), len, &mut read,
                )
            };
            if seen != 0 && read == len {
                tracing::info!(%name, epoch = list.epoch(), bytes = len, hash = %blake3::hash(&cpu[..len]),
                    handle = format_args!("{handle:#x}"), address = format_args!("{address:#x}"),
                    "sampled guest CPU buffer at recording");
            }
        }
        let sample = Self { name, request, read, texture: source.buffer.clone(),
            layout: Layout::Buffer { offset: source.offset, common_scope: !upload },
            state: D3D12_RESOURCE_STATE_GENERIC_READ, stride: source.len, copies, saved: AtomicBool::new(false) };
        sample.copy(list, 0);
        Some(sample)
    }

    pub(crate) fn indirect_dispatch(list: &HostList, request: &'static Request,
        scratch: &ID3D12Resource, offset: u64,
    ) -> Option<Self> {
        let bytes = std::mem::size_of::<D3D12_DISPATCH_ARGUMENTS>() as u64;
        // SAFETY: the recording holds its indirect scratch resource.
        if offset.checked_add(bytes)? > unsafe { scratch.GetDesc().Width } { return None }
        let read = Self::reserve(list, request, bytes)?;
        let state = list.indirect_state(scratch);
        let name = format!("{}-{bytes}B", Self::label(crate::queue::presented() + 1, request));
        let sample = Self { name, request, read, texture: scratch.clone(),
            layout: Layout::Buffer { offset, common_scope: false }, state,
            stride: bytes, copies: 1, saved: AtomicBool::new(false) };
        sample.copy(list, 0);
        Some(sample)
    }

    fn reserve(list: &HostList, request: &'static Request, bytes: u64) -> Option<crate::texback::ReadBack> {
        if request.claimed.swap(true, Ordering::Relaxed) { return None }
        list.native_direct_read_back(bytes).or_else(|| {
            request.claimed.store(false, Ordering::Relaxed);
            request.unavailable("readback memory unavailable");
            None
        })
    }

    fn label(frame: u64, request: &Request) -> String {
        let binding = match request.binding {
            Binding::Table { root, dwords } => format!("s{root}+{dwords}"),
            Binding::RenderTarget(slot) => format!("rtv{slot}"),
            Binding::DepthTarget => "dsv".into(),
            Binding::IndirectDispatch => "indirect".into(),
            Binding::IndirectSource => "indirect-source".into(),
        };
        let mip = match request.plane {
            Some(Plane::Depth) => "-depth".into(),
            Some(Plane::Stencil) => "-stencil".into(),
            None => request.mip.map_or_else(String::new, |mip| format!("-mip{mip}")),
        };
        format!("frame-{frame}-{}-{binding}{mip}", request.shader)
    }

    pub(crate) fn record_after(&self, list: &HostList) {
        if self.copies == 2 { self.copy(list, self.stride) }
    }

    fn copy(&self, list: &HostList, offset: u64) {
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // SAFETY: the source is retained by its recorded state, and the
        // Direct readback lease is aligned and held through the fence.
        unsafe {
            if let Layout::Buffer { offset: source_offset, common_scope } = self.layout {
                // Upload heaps stay in GENERIC_READ. Shadow bindings use the
                // same ordered COMMON copy scope as the selector proof.
                let enhanced = if common_scope { list.list7() } else { None };
                let transition = !common_scope && !self.state.contains(copy);
                if let Some(enhanced) = enhanced {
                    crate::list::native_copy_barrier(enhanced, &self.texture, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                } else if transition {
                    crate::barstat::rb(&list.list, &[crate::host::transition(&self.texture, self.state, copy)]);
                }
                list.list.CopyBufferRegion(self.read.resource(), self.read.offset() + offset, &self.texture, source_offset, self.stride);
                if let Some(enhanced) = enhanced {
                    crate::list::native_copy_barrier(enhanced, &self.texture, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                } else if transition {
                    crate::barstat::rb(&list.list, &[crate::host::transition(&self.texture, copy, self.state)]);
                }
                return;
            }
            let subresource = match self.layout { Layout::Footprint { subresource, .. } => subresource, _ => 0 };
            if self.state != copy {
                crate::barstat::rb(&list.list, &[crate::host::transition_subresource(&self.texture, subresource, self.state, copy)]);
            }
            match self.layout {
                Layout::Grid(desc) => record_probe(&list.list, &self.texture, self.read.resource(), self.read.offset() + offset, &desc),
                Layout::Footprint { mut footprint, subresource, rows } => {
                    footprint.Offset += self.read.offset() + offset;
                    let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&self.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource } };
                    let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(self.read.resource()),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
                    let source = rows.map(|bottom| D3D12_BOX {
                        left: 0, top: 0, front: 0, right: footprint.Footprint.Width, bottom, back: 1,
                    });
                    list.list.CopyTextureRegion(&to, 0, 0, 0, &from, source.as_ref().map(std::ptr::from_ref));
                }
                Layout::Buffer { .. } => unreachable!(),
            }
            if self.state != copy {
                crate::barstat::rb(&list.list, &[crate::host::transition_subresource(&self.texture, subresource, copy, self.state)]);
            }
        }
    }

    pub(crate) fn save(&self) {
        if self.saved.swap(true, Ordering::Relaxed) { return }
        if let Some(folder) = folder() {
            // SAFETY: this recording's fence completed, and the readback
            // holds the mapped bytes for both grids, before then after.
            let rows = unsafe { std::slice::from_raw_parts(self.read.data(), (self.copies * self.stride) as usize) };
            if let Err(error) = std::fs::write(folder.join(format!("{}.raw", self.name)), rows) {
                tracing::warn!(name = %self.name, %error, "could not save pass texture sample");
            }
        }
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        if !self.saved.load(Ordering::Relaxed) {
            self.request.claimed.store(false, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Binding, Plane, Request};

    #[test]
    fn pass_requests_keep_table_offsets_and_validate_rtv_slots() {
        let table = Request::parse("0123456789ABCDEF:1:72").unwrap();
        assert_eq!(table.shader, "0123456789abcdef");
        assert_eq!(table.binding, Binding::Table { root: 1, dwords: 72 });
        let colour = Request::parse("0123456789abcdef:rtv:7").unwrap();
        assert_eq!(colour.binding, Binding::RenderTarget(7));
        assert!(Request::parse("0123456789abcdef:1:32:full").unwrap().full);
        assert_eq!(Request::parse("0123456789abcdef:1:32:mip=2:full").unwrap().mip, Some(2));
        assert!(Request::parse("0123456789abcdef:1:32:mip=2").is_none());
        assert_eq!(Request::parse("0123456789abcdef:rtv:0:rows=128").unwrap().rows, Some(128));
        assert!(Request::parse("0123456789abcdef:rtv:0:rows=0").is_none());
        assert!(Request::parse("0123456789abcdef:rtv:0:full:rows=4").is_none());
        assert!(Request::parse("0123456789abcdef:1:8:rows=4:depth").is_none());
        assert_eq!(Request::parse("0123456789abcdef:indirect").unwrap().binding, Binding::IndirectDispatch);
        assert_eq!(Request::parse("0123456789abcdef:indirect-source").unwrap().binding, Binding::IndirectSource);
        assert_eq!(Request::parse("0123456789abcdef:1:32:depth").unwrap().plane, Some(Plane::Depth));
        assert_eq!(Request::parse("0123456789abcdef:dsv:depth").unwrap().binding, Binding::DepthTarget);
        assert_eq!(Request::parse("0123456789abcdef:dsv:stencil").unwrap().plane, Some(Plane::Stencil));
        assert!(Request::parse("0123456789abcdef:indirect:stencil").is_none());
        assert!(Request::parse("0123456789abcdef:dsv").is_none());
        assert!(Request::parse("0123456789abcdef:1:32:full:depth").is_none());
        assert!(Request::parse("0123456789abcdef:rtv:7:depth").is_none());
        assert!(Request::parse("0123456789abcdef:rtv:8").is_none());
    }
}
