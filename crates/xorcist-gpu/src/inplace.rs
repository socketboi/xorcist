//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`XORCIST_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use crate::memcalls::sys as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `XORCIST_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("XORCIST_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `XORCIST_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory. With the launcher's
/// `XORCIST_CARD_BUFFERS_MIN_KB=64` (or `XORCIST_CARD_ALL`) every registered
/// title buffer is one of those big ones, so stage 2 then places windows
/// only; it does not place buffers as its name suggests.
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for that holds; with submissions in the air (the relay, on by default)
/// it does not, since the flights' rules know shader writes only by the
/// ranges copies declare. Do not combine 2 with late submissions: the host
/// warns at startup when it sees the combination, but nothing gates it.
///
/// A private address import pins its pages even if only an unsubmitted
/// command list holds the buffer. XMem pages with guest protection or
/// write tracking use Shadow instead. Section imports can keep their
/// own view independently of the title's mappings.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("XORCIST_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `XORCIST_INPLACE_VIEW`: 0 (unset) off. 1: a window of title memory outside buffers that
/// lies in view memory (one contiguous run of one page-pool section) is placed over our own view
/// of that run instead of being copied - only where the window would otherwise be a copy in
/// system memory. The placed copy declares its shader writes to the copy machinery (Phase 5 of
/// `docs/copy-bridges.md`), so there is no flight gate. 2: title buffers too.
pub(crate) fn view_on() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XORCIST_INPLACE_VIEW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`XORCIST_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("XORCIST_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// What kind of backing `[start, start + len)` has for a direct placement, without opening
/// anything. The two openings the layer has (see the module comment) decide what a placement can
/// use: a committed part of one private allocation, or one run of one section through a view of
/// ours. A backing is not a virtual address: keying a decision by address alone is wrong once the
/// title remaps pages, so callers re-ask this after every mapping change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Openability {
    /// Private memory, every page committed read-write in one allocation: [`place_part`] can
    /// open a part of it.
    Private,
    /// Title view memory whose bytes are one run of one section: our own view of that run could
    /// be opened (the mechanism `crate::port` uses for the sub-4-GiB graphics heap).
    View { section: usize, offset: u64 },
    /// Nothing can be opened over it; why.
    Refused(NotOpenable),
}

/// Why `[`Openability::Refused`]`: the range is not openable as a heap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NotOpenable {
    /// No view of title pages there, and not private memory committed read-write (reserved,
    /// decommitted, guarded, or memory of another kind).
    Unmapped,
    /// View memory whose pages are not one contiguous run of one section.
    Scattered,
    /// View memory with pages that are not mapped at all.
    Holes,
}

/// `[`Openability`]` of title memory `[start, start + len)`, as the view registry and Windows
/// report it now; no host object is created and the property is not reserved.
pub(crate) fn openability(start: u64, len: u64) -> Openability {
    let len = len.max(1);
    match cover(start as usize, len as usize) {
        Cover::Run(section, offset) => Openability::View { section: section.handle, offset },
        Cover::Scattered => Openability::Refused(NotOpenable::Scattered),
        Cover::Holes => Openability::Refused(NotOpenable::Holes),
        Cover::None => {
            if private_whole(start as usize, len as usize) {
                Openability::Private
            } else {
                Openability::Refused(NotOpenable::Unmapped)
            }
        }
    }
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
    /// Our own view of the section when the heap was opened on one (not on private memory):
    /// held for as long as the placed buffer lives, and unmapped after it. The heap is the field
    /// above, so it is released before the view.
    pub(crate) keep: Option<std::sync::Arc<SectionPlacement>>,
}

pub(crate) struct SectionPlacement {
    buffer: ID3D12Resource,
    pub(crate) physical: (SectionIdentity, u64),
    _view: std::sync::Arc<SectionView>,
    _orders: std::sync::Arc<crate::gpu_va::PhysicalOrders>,
}

#[cfg(test)]
impl SectionPlacement {
    pub(crate) fn shares_view(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self._view, &other._view)
    }
}

/// Our own mapping of one run of a title section, kept so that a heap opened on it outlives the
/// title's own views of the same pages: the title may unmap, remap or reprotect those freely
/// while our view stands, and our heap reads the section's committed pages through it. The view
/// is unmapped when the last placed buffer that holds it is dropped, after that buffer's heap.
pub(crate) struct SectionView {
    base: usize,
}

impl SectionView {
    /// Maps `bytes` of `section` from `offset` at an address of ours. The pages must be
    /// committed (the caller checks it first); no heap is opened here.
    pub(crate) fn map(section: usize, offset: u64, bytes: usize) -> Option<std::sync::Arc<SectionView>> {
        // SAFETY: the handle of a section the runtime made and still has a view of; a view of
        // our own of a committed range (`crate::port::open_region` asks `committed` first).
        let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes) }.Value as usize;
        if base == 0 {
            tracing::warn!(section = format_args!("{section:#x}"), offset, bytes, error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            return None;
        }
        Some(std::sync::Arc::new(SectionView { base }))
    }

    pub(crate) fn base(&self) -> usize {
        self.base
    }
}

impl Drop for SectionView {
    fn drop(&mut self) {
        // SAFETY: our own view; every heap opened on it was released before this (the field
        // order of `Placed` and `Shadow::place` keeps the heap first).
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.base as *mut c_void }) };
    }
}

// SAFETY: a mapping may be made and unmapped on any thread.
unsafe impl Send for SectionView {}
// SAFETY: as above.
unsafe impl Sync for SectionView {}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let end = start.checked_add(len.max(1)).and_then(|end| end.checked_next_multiple_of(K64 as u64)).ok_or(None)?;
    let bytes = end - at;
    if !private_whole(at as usize, bytes as usize) || private_import_pins_guest_pages(at, end) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at, keep: None })
}

fn private_import_pins_guest_pages(start: u64, end: u64) -> bool {
    if crate::shadow::has_title_memory_protection(start, end) {
        return true;
    }
    // Write tracking belongs to the whole private reservation. Probe one
    // committed system page without consuming the title's dirty bits.
    let mut page = std::ptr::null_mut();
    let mut count = 1;
    let mut granularity = 0;
    // SAFETY: the aligned address is in the queried private span. The
    // one-entry output buffer and granularity have writable storage.
    unsafe { mem::GetWriteWatch(0, start as *const c_void, 1, &mut page, &mut count, &mut granularity) == 0 }
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
///
/// This is the first mechanism's policy (`XORCIST_INPLACE=1`, `=2`), which places a copy
/// wherever the memory can be opened. `=3` and more is the fallback policy
/// ([`place_fallback`]): it places only where the copy would otherwise stay in system memory,
/// so it must not also be taken by this path for a copy a device-local side would have served.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    let level = level();
    if level >= 3 || level < if window { 1 } else { 2 } {
        return None;
    }
    place_private(start, len, window)
}

/// Private title memory in place, if it can be opened; `None` leaves the caller to make a copy.
/// No switch here: the callers that ask it have done that ([`place_for`], [`place_fallback`]).
fn place_private(start: u64, len: u64, window: bool) -> Option<Placed> {
    // What the backing is, without opening anything. Only private memory is opened by this
    // stage; view memory is turned down here (a later stage opens a view of a section run) and
    // costs nothing to classify: the view registry already knows.
    match openability(start, len) {
        Openability::Private => {}
        Openability::View { section, offset } => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            crate::residency::direct_refused(len, crate::residency::NoDirect::NotOpenable);
            if STATS[4].load(Ordering::Relaxed) <= 8 {
                tracing::debug!(
                    start = format_args!("{start:#x}"),
                    len,
                    section = format_args!("{section:#x}"),
                    offset,
                    "title memory is a view of a section run: not opened by this stage"
                );
            }
            return None;
        }
        Openability::Refused(why) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            crate::residency::direct_refused(len, crate::residency::NoDirect::NotOpenable);
            if STATS[4].load(Ordering::Relaxed) <= 8 {
                tracing::debug!(start = format_args!("{start:#x}"), len, ?why, "title memory cannot be opened: a copy instead");
            }
            return None;
        }
    }
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        crate::residency::direct_refused(len, crate::residency::NoDirect::Cap);
        return None;
    }
    let Some(host) = crate::host::host() else {
        crate::residency::direct_refused(len, crate::residency::NoDirect::HostUnavailable);
        return None;
    };
    if !part_opening(&host.device) {
        crate::residency::direct_refused(len, crate::residency::NoDirect::HostUnavailable);
        return None;
    }
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            counted(window, len);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            crate::residency::direct_refused(len, crate::residency::NoDirect::NotOpenable);
            None
        }
        Err(Some(e)) => {
            crate::residency::direct_refused(len, crate::residency::NoDirect::HostRefused);
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Whether the device has the part-opening call (`ID3D12Device13`,
/// `OpenExistingHeapFromAddress1`), asked once per process: without it every placement is refused
/// as `HostUnavailable` and the copy is made as before, without a failed host call per ask.
pub(crate) fn part_opening(device: &ID3D12Device) -> bool {
    static CAPABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CAPABLE.get_or_init(|| device.cast::<ID3D12Device13>().is_ok())
}

/// The most bytes of one section run opened as a shared region: opening locks all its pages into
/// the PC's memory, so a run larger than this is cut to the placement that asked for it.
const REGION_MOST: u64 = 512 << 20;

/// Native heap representations of registered section ranges. The guest
/// address locates a mapping, while the section generation and offset
/// establish which backing bytes a cached heap contains.
struct Region {
    buffers: BTreeMap<(u64, u64), std::sync::Weak<SectionPlacement>>,
    start: u64,
    end: u64,
    identity: SectionIdentity,
    offset: u64,
    device: ID3D12Device,
    heap: ID3D12Heap,
    view: std::sync::Arc<SectionView>,
    /// Upper bound of the range used by the low-address port, if any.
    port_end: Option<u64>,
}

impl Region {
    /// A native buffer with the same physical origin and enough bytes for
    /// the requested view. Keeping the origin preserves every view's
    /// element alignment and D3D12 resource identity.
    fn covering_prefix(&self, offset: u64, bytes: u64) -> Option<std::sync::Arc<SectionPlacement>> {
        let within = offset.checked_sub(self.offset)?;
        self.buffers.range((within, bytes)..=(within, u64::MAX))
            .find_map(|(_, binding)| binding.upgrade())
    }
}

static REGIONS: std::sync::Mutex<Vec<Region>> = std::sync::Mutex::new(Vec::new());

#[derive(Debug)]
pub(crate) enum NativeImportError {
    NotOpenable(String),
    Uncommitted,
    HostRefused(String),
    Placement(String),
}

impl NativeImportError {
    pub(crate) fn report(self) -> (crate::residency::NoDirect, String) {
        use crate::residency::NoDirect;
        match self {
            Self::NotOpenable(message) => (NoDirect::NotOpenable, message),
            Self::Uncommitted => (NoDirect::NotOpenable, "pages of the run are not committed".to_owned()),
            Self::HostRefused(message) | Self::Placement(message) => (NoDirect::HostRefused, message),
        }
    }
}

fn update_port_bounds(regions: &[Region], forgotten: u64) {
    let ports = || regions.iter().filter_map(|r| r.port_end.map(|end| (r.start, end)));
    let low = ports().map(|(start, _)| start).min().unwrap_or(0);
    let high = ports().map(|(_, end)| end).max().unwrap_or(0);
    crate::port::regions_changed(low, high, forgotten);
}

fn forget_regions_where(mut forget: impl FnMut(&Region) -> bool) {
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let mut forgotten_ports = 0;
    regions.retain(|region| {
        if forget(region) {
            forgotten_ports += u64::from(region.port_end.is_some());
            false
        } else {
            true
        }
    });
    if forgotten_ports != 0 {
        update_port_bounds(&regions, forgotten_ports);
    }
}

/// How many section runs are open right now (for the tests).
#[cfg(test)]
pub(crate) fn region_count() -> usize {
    REGIONS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

fn region_for(
    device: &ID3D12Device,
    at: u64,
    end: u64,
    port_limit: Option<u64>,
    share_prefix: bool,
) -> Result<(std::sync::Arc<SectionPlacement>, ID3D12Heap), NativeImportError> {
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let device_id = device.as_raw();
    let (stretch, offset, cache_hit, orders) = {
        let v = views();
        let Some((identity, offset)) = importable_run_in(&v, at as usize, (end - at) as usize) else {
            let cover = cover_in(&v.views, at as usize, (end - at) as usize);
            drop(v);
            if port_limit.is_some() && cover == Cover::Scattered {
                tracing::info!(
                    layout = %cover_layout(at as usize, (end - at) as usize),
                    "renderer port 1: the scattered stretch's views"
                );
            }
            return Err(NativeImportError::NotOpenable(format!(
                "not one registered native-importable section: {cover:?}"
            )));
        };
        let matches_section = |r: &Region| r.device.as_raw() == device_id && r.identity == identity;
        let covers_view = |r: &Region| r.start <= at && end <= r.end
            && r.offset.checked_add(at - r.start) == Some(offset);
        // A prefix through a second VA can use the same resource. A
        // second overlapping resource would require alias activation.
        let binding = |r: &Region| {
            if share_prefix {
                r.covering_prefix(offset, end - at)
            } else {
                let within = offset.checked_sub(r.offset)?;
                r.buffers.get(&(within, end - at))?.upgrade()
            }
        };
        let hit = regions.iter().position(|r| matches_section(r)
            && (port_limit.is_none() || covers_view(r)) && binding(r).is_some())
            .or_else(|| regions.iter().position(|r| matches_section(r) && covers_view(r)));
        let stretch = if hit.is_none() {
            Some(native_stretch_in(&v, at as usize, (end - at) as usize)
                .ok_or_else(|| NativeImportError::NotOpenable("could not retain the current section".to_owned()))?)
        } else {
            None
        };
        let orders = v.sections[&identity.handle].queue_orders.clone();
        (stretch, offset, hit, orders)
    };
    let i = if let Some(i) = cache_hit {
        i
    } else {
        let stretch = stretch.expect("a section is retained when the cache misses");
        let (first, run_offset) = (stretch.first as u64, stretch.offset);
        let mut bytes = stretch.bytes as u64;
        if let Some(limit) = port_limit {
            bytes = bytes.min(limit.saturating_sub(first));
        }
        let (mut first, mut bytes, mut section_offset) = if bytes <= REGION_MOST {
            (first, bytes, run_offset)
        } else {
            (at, end - at, offset)
        };
        if first > at || first + bytes < end || !section_offset.is_multiple_of(K64 as u64) {
            return Err(NativeImportError::NotOpenable("the section range does not contain the requested placement".to_owned()));
        }
        let Some(mut view) = SectionView::map(stretch.section as usize, section_offset, bytes as usize) else {
            return Err(NativeImportError::HostRefused("no view of the section range".to_owned()));
        };
        if !committed(view.base(), bytes as usize) {
            // A guest mapping names allocated physical pages, independent
            // of adjacent reservations. The outer run is only an import
            // cache optimization. Open the requested portion on its own
            // when uncommitted neighbours prevent importing the whole run.
            let requested = (end - at) as usize;
            if bytes == end - at || !committed(view.base() + (at - first) as usize, requested) {
                return Err(NativeImportError::Uncommitted);
            }
            view = SectionView::map(stretch.section as usize, offset, requested)
                .ok_or_else(|| NativeImportError::HostRefused("no view of the requested section range".to_owned()))?;
            (first, bytes, section_offset) = (at, requested as u64, offset);
        }
        let heap = open(device, From::Part(view.base(), bytes as usize))
            .map_err(|e| NativeImportError::HostRefused(format!("refused by the host: {e}")))?;
        regions.push(Region {
            buffers: BTreeMap::new(),
            start: first,
            end: first + bytes,
            identity: stretch.identity,
            offset: section_offset,
            device: device.clone(),
            heap,
            view,
            port_end: None,
        });
        regions.len() - 1
    };
    if let Some(limit) = port_limit && regions[i].port_end.is_none() {
        let region = &mut regions[i];
        let end = limit.min(region.end);
        region.port_end = Some(end);
        crate::port::region_used(end - region.start);
        update_port_bounds(&regions, 0);
    }
    let region = &mut regions[i];
    let range = (offset - region.offset, end - at);
    let existing = if share_prefix {
        region.covering_prefix(offset, end - at)
    } else {
        region.buffers.get(&range).and_then(|entry| entry.upgrade())
    };
    let binding = if let Some(binding) = existing {
        binding
    } else {
        let buffer = place(device, &region.heap, range.0, range.1)
            .map_err(|e| NativeImportError::Placement(format!("no buffer placed in the heap: {e}")))?;
        let binding = std::sync::Arc::new(SectionPlacement { buffer, physical: (region.identity, offset),
            _view: region.view.clone(), _orders: orders });
        region.buffers.retain(|_, entry| entry.strong_count() > 0);
        region.buffers.insert(range, std::sync::Arc::downgrade(&binding));
        binding
    };
    Ok((binding, region.heap.clone()))
}

/// The title shows other pages at these addresses. Existing placements
/// retain their buffer, heap and view through the existing submission lifetime.
fn forget_regions(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    forget_regions_where(|region| region.start < end && at < region.end);
}

pub(crate) fn place_section(
    device: &ID3D12Device,
    start: u64,
    len: u64,
    port_limit: Option<u64>,
) -> Result<Placed, NativeImportError> {
    // BatchX and native replay keep the exact copy-source resource size.
    place_section_inner(device, start, len, port_limit, false)
}

fn place_section_inner(
    device: &ID3D12Device,
    start: u64,
    len: u64,
    port_limit: Option<u64>,
    share_prefix: bool,
) -> Result<Placed, NativeImportError> {
    let alignment = K64 as u64;
    let at = start & !(alignment - 1);
    let end = start.checked_add(len.max(1)).and_then(|end| end.checked_next_multiple_of(alignment))
        .ok_or_else(|| NativeImportError::NotOpenable("placement exceeds the address space".to_owned()))?;
    if let Some(limit) = port_limit {
        if end > limit {
            return Err(NativeImportError::NotOpenable("placement exceeds the port address range".to_owned()));
        }
        if end - at > REGION_MOST {
            return Err(NativeImportError::NotOpenable(format!("{:#x} bytes, over the most of a region", end - at)));
        }
    }
    let (binding, heap) = region_for(device, at, end, port_limit, share_prefix)?;
    let buffer = binding.buffer.clone();
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at, keep: Some(binding) })
}

fn place_view_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (crate::residency::NoDirect, String)> {
    place_section_inner(device, start, len, None, true).map_err(NativeImportError::report)
}

/// [`place_fallback`]'s view-memory path, without the switch: our own view
/// of the aligned run of the section that holds `[start, start + len)`, a heap on it and a buffer
/// placed over it, with the in-place byte cap and the refusals counted.
fn place_view_checked(start: u64, len: u64, window: bool) -> Option<Placed> {
    use crate::residency::NoDirect;
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + bytes > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        crate::residency::direct_refused(bytes, NoDirect::Cap);
        return None;
    }
    let Some(host) = crate::host::host() else {
        crate::residency::direct_refused(bytes, NoDirect::HostUnavailable);
        return None;
    };
    if !part_opening(&host.device) {
        crate::residency::direct_refused(bytes, NoDirect::HostUnavailable);
        return None;
    }
    match place_view_part(&host.device, start, len) {
        Ok(placed) => {
            counted(window, len);
            Some(placed)
        }
        Err((why, message)) => {
            let stat = if matches!(why, NoDirect::HostRefused) { 5 } else { 4 };
            let n = STATS[stat].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, %message, "title memory not in place: a copy instead");
            }
            crate::residency::direct_refused(len, why);
            None
        }
    }
}

/// Which direct-placement paths a copy that was refused a device-local side may take, in order:
/// the page pool's view memory (`XORCIST_INPLACE_VIEW`), then private memory
/// (`XORCIST_INPLACE=3` and more, the fallback substitution). Pure, so the policy can be tested
/// without a device or the environment.
fn fallback_paths(level: u8, view: u8, window: bool) -> (bool, bool) {
    let view = view >= if window { 1 } else { 2 };
    let private = level >= 3;
    (view, private)
}

/// A direct placement where the policy refused the copy a device-local side: first the page
/// pool's view memory, then private memory. Those are exactly the copies that would otherwise
/// stay in system memory, so the memory class does not change; a carded copy is never replaced.
///
/// `None` leaves the caller to make the copy as before, which is the behaviour with the switches
/// off. Every refusal of an asked-for path is counted with its reason.
pub(crate) fn place_fallback(start: u64, len: u64, window: bool) -> Option<Placed> {
    let (view, private) = fallback_paths(level(), view_on(), window);
    if view && let Some(placed) = place_view_checked(start, len, window) {
        return Some(placed);
    }
    if private && let Some(placed) = place_private(start, len, window) {
        return Some(placed);
    }
    None
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Whether anything is in place at all (a quick look, for callers that
/// would have to ask the system for a range first).
pub(crate) fn holds_any() -> bool {
    STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) != 0 || crate::port::holds_any()
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew, and
/// before the title's own `VirtualFree` (`crate::watch::title_memory_freed`).
pub fn title_memory_freeing(at: usize, len: usize) {
    // Our shared region heaps there: the title's addresses show other pages now.
    forget_regions(at, len);
    // `XORCIST_PAGE_BUFFERS=2`: tiles of copies held page by page there give their memory back.
    crate::shadow::paged_freed(at as u64, len as u64);
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} not private memory committed whole or not one section run, \
         {} refused by the host, {} over XORCIST_INPLACE_MB; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7]
    );
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    let heap = unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }?;
    // The system counts it as video memory while it stands, however little of it a buffer shows.
    crate::cardledger::heap(&heap, crate::cardledger::Kind::Shared);
    crate::cardledger::shared_use(&heap, crate::cardledger::Use::Imported);
    Ok(heap)
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectionIdentity {
    handle: usize,
    generation: u64,
    native_importable: bool,
}

/// One namespace for XMem sections and D3D12-owned physical backing. A
/// representation of a section uses the section's existing generation.
pub(crate) fn next_backing_generation() -> u64 {
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    GENERATION.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
        .expect("physical backing generations exhausted") + 1
}

impl SectionIdentity {
    pub(crate) fn generation(self) -> u64 {
        self.generation
    }

    pub(crate) fn queue_orders(self) -> Option<std::sync::Arc<crate::gpu_va::PhysicalOrders>> {
        let sections = views();
        let registered = sections.sections.get(&self.handle)?;
        (registered.identity == self).then(|| registered.queue_orders.clone())
    }

    /// Publish an observed write to this exact physical allocation. Byte
    /// offsets are independent of any mapped CPU or GPU address.
    pub fn publish_content(self, offset: u64, bytes: u64) -> Option<u64> {
        let sections = views();
        let registered = sections.sections.get(&self.handle)?;
        (registered.identity == self).then_some(())?;
        registered.content.publish(offset..offset.checked_add(bytes)?, false)
    }

    /// Latest published write intersecting the requested physical range.
    pub fn latest_published_content(self, offset: u64, bytes: u64) -> Option<crate::ContentStamp> {
        let sections = views();
        let registered = sections.sections.get(&self.handle)?;
        (registered.identity == self).then_some(())?;
        registered.content.latest(offset..offset.checked_add(bytes)?)
    }

    /// Publish a CPU view from the owner of the actual section.
    pub fn bind_cpu_view(self, at: usize, len: usize, offset: u64) {
        publish_cpu_view(at, len, self.handle, offset, Some(self));
    }

    /// Drop native representations associated with this backing generation.
    pub fn retire(self) {
        retire_section(self.handle, Some(self));
    }

    /// Retire this registration and return whether the owner may reuse its
    /// storage. A section can stay alive through a Windows view even though
    /// its owner is free to recycle its bytes. Physical GPU backings and
    /// active texture orders must release their leases before that reuse.
    pub fn retire_for_reuse(self) -> bool {
        retire_section(self.handle, Some(self))
    }

    /// Run a cache lookup or publication while this exact generation is
    /// still registered. The closure must not call back into the view ledger.
    pub(crate) fn while_registered<R>(self, access: impl FnOnce() -> R) -> Option<R> {
        let registered = views();
        let (current, _) = registered.section(self.handle)?;
        (current == self).then(access)
    }

    #[cfg(test)]
    pub(crate) fn registered_for_test(handle: usize) -> Option<Self> {
        views().section(handle).map(|(identity, _)| identity)
    }

    #[cfg(test)]
    pub(crate) fn for_test(handle: usize, generation: u64) -> Self {
        Self { handle, generation, native_importable: false }
    }

    /// Views without a registered backing may still be grouped for the
    /// watcher, but cannot provide a native import or private CPU pointer.
    fn unregistered(handle: usize) -> Self {
        Self { handle, generation: 0, native_importable: false }
    }
}

/// Publish a completed GPU merge while its CPU mapping is pinned by the
/// caller. Reaching the fence and copying the bytes precede publication.
pub(crate) fn publish_landed(at: usize, len: usize) {
    let Some(end) = at.checked_add(len) else { return };
    if len == 0 || end <= VIEWS_MIN.load(Ordering::Acquire) || at >= VIEWS_MAX.load(Ordering::Acquire) {
        return;
    }
    let registered = views();
    let first = registered.views.range(..=at).next_back().map_or(at, |(&base, _)| base);
    for (&base, &(bytes, section, offset)) in registered.views.range(first..end) {
        let from = at.max(base);
        let to = end.min(base + bytes);
        if from < to
            && let Some(backing) = registered.sections.get(&section.handle)
            && backing.identity == section
        {
            backing.content.publish(offset + (from - base) as u64..offset + (to - base) as u64, true);
        }
    }
}

type ViewBinding = (usize, SectionIdentity, u64);

struct RegisteredSection {
    identity: SectionIdentity,
    bytes: u64,
    content: std::sync::Arc<crate::memory_content::Content>,
    mappings: std::sync::Arc<AtomicU64>,
    gpu_pages: std::sync::Arc<std::sync::Mutex<BTreeMap<u64, std::sync::Weak<crate::gpu_va::Backing>>>>,
    queue_orders: std::sync::Arc<crate::gpu_va::PhysicalOrders>,
}

struct Views {
    /// By address: bytes, backing generation, and offset within backing.
    views: BTreeMap<usize, ViewBinding>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(SectionIdentity, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// The current registered section and its size, by numeric handle.
    sections: BTreeMap<usize, RegisteredSection>,
    /// Our own view of a whole section, by its generation (0: failed to
    /// map), made when first asked for ([`beside`]) and kept.
    whole: Vec<(SectionIdentity, usize)>,
}

impl Views {
    fn section(&self, handle: usize) -> Option<(SectionIdentity, u64)> {
        self.sections.get(&handle).map(|section| (section.identity, section.bytes))
    }

    /// A view may be reported before its section is first registered.
    /// Attach such views to the first known generation without assigning a
    /// new identity to any already registered view of this numeric handle.
    fn attach_unregistered_views(&mut self, identity: SectionIdentity) {
        let unregistered = SectionIdentity::unregistered(identity.handle);
        let range = (unregistered, 0)..=(unregistered, u64::MAX);
        while let Some((&key, _)) = self.pages.range(range.clone()).next() {
            let shown = self.pages.remove(&key).expect("pending page still recorded");
            for &page in &shown {
                let Some((_, (_, recorded, _))) = self.views.range_mut(..=page).next_back() else { continue };
                if *recorded == unregistered {
                    *recorded = identity;
                }
            }
            self.pages.insert((identity, key.1), shown);
        }
    }

    fn whole_base(&self, identity: SectionIdentity) -> Option<usize> {
        self.whole.iter().find(|w| w.0 == identity).map(|w| w.1)
    }

    fn remove_view(&mut self, base: usize) {
        let Some((bytes, identity, offset)) = self.views.remove(&base) else {
            return;
        };
        if let Some(section) = self.sections.get(&identity.handle).filter(|s| s.identity == identity) {
            section.mappings.fetch_add(1, Ordering::Release);
        }
        for k in 0..bytes.div_ceil(K64) {
            let key = (identity, offset + (k * K64) as u64);
            if let Some(pages) = self.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    self.pages.remove(&key);
                }
                self.pages_twice = self.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }

    fn bind(&mut self, base: usize, binding: ViewBinding) {
        if self.views.get(&base) == Some(&binding) {
            return;
        }
        self.remove_view(base);
        self.views.insert(base, binding);
        let (bytes, identity, offset) = binding;
        if let Some(section) = self.sections.get(&identity.handle).filter(|s| s.identity == identity) {
            section.mappings.fetch_add(1, Ordering::Release);
        }
        for k in 0..bytes.div_ceil(K64) {
            let shown = self.pages.entry((identity, offset + (k * K64) as u64)).or_default();
            shown.push(base + k * K64);
            self.pages_twice += usize::from(shown.len() == 2);
        }
    }
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: BTreeMap::new(),
    whole: Vec::new(),
});

static VIEWS_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
static VIEWS_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PAGES_TWICE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn sync_view_bounds(v: &Views) {
    let min = v.views.first_key_value().map_or(usize::MAX, |(&base, _)| base);
    let max = v.views.last_key_value().map_or(0, |(&base, &(bytes, _, _))| base.saturating_add(bytes));
    VIEWS_MIN.store(min, Ordering::Release);
    VIEWS_MAX.store(max, Ordering::Release);
    PAGES_TWICE.store(v.pages_twice, Ordering::Release);
}

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages;
/// `native_importable` says this exact backing may be opened as a host heap.
/// In particular, disk-backed mappings under Wine are never eligible even
/// when the host import API itself returns success.
pub fn title_memory_section(section: usize, bytes: u64, native_importable: bool) -> SectionIdentity {
    let (identity, old) = {
        let mut v = views_mut();
        let identity = SectionIdentity { handle: section, generation: next_backing_generation(), native_importable };
        let previous = v.sections.insert(section, RegisteredSection {
            identity, bytes,
            content: std::sync::Arc::new(crate::memory_content::Content::new(bytes)),
            mappings: Default::default(),
            gpu_pages: Default::default(),
            queue_orders: Default::default(),
        });
        if previous.is_none() {
            v.attach_unregistered_views(identity);
        }
        (identity, previous.map(|old| old.identity))
    };
    if let Some(old) = old {
        forget_regions_where(|region| region.identity == old);
        crate::alias_rt::section_gone(old);
    }
    identity
}

/// The runtime releases the section. Remove its generation before evicting
/// derived heaps so a concurrent lookup cannot reopen the retiring backing.
pub fn title_memory_section_gone(section: usize) {
    retire_section(section, None);
}

fn retire_section(section: usize, expected: Option<SectionIdentity>) -> bool {
    let (identity, whole, reusable) = {
        let mut v = views_mut();
        if expected.is_some_and(|identity| v.section(section).map(|(registered, _)| registered) != Some(identity)) {
            return false;
        }
        // Take the generation out of lookup and test its leases under the
        // same write guard. An import already in preparation cloned the
        // physical orders while the section was registered.
        let registered = v.sections.remove(&section);
        let reusable = registered.as_ref().is_some_and(|section| std::sync::Arc::strong_count(&section.queue_orders) == 1);
        let identity = registered.map(|section| section.identity);
        let mut whole = Vec::new();
        v.whole.retain(|&(identity, base)| {
            if identity.handle != section {
                return true;
            }
            if base != 0 {
                whole.push(base);
            }
            false
        });
        (identity, whole, reusable)
    };
    if let Some(identity) = identity {
        forget_regions_where(|region| region.identity == identity);
        crate::alias_rt::section_gone(identity);
    }
    #[cfg(feature = "diagnostics")]
    crate::backing::section_gone(section);
    for base in whole {
        // SAFETY: a view of ours. Who writes through it found the section
        // in a view the title saw and holds off its unmapping
        // (`crate::watch::title_memory_reading`), which came before this.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) };
    }
    reusable
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    publish_cpu_view(at, len, section, offset, None);
}

fn publish_cpu_view(at: usize, len: usize, section: usize, offset: u64, expected: Option<SectionIdentity>) {
    let identity = {
        let mut v = views_mut();
        let identity = v.section(section).map_or_else(
            || SectionIdentity::unregistered(section),
            |(identity, _)| identity,
        );
        assert!(expected.is_none_or(|expected| identity == expected), "publishing a CPU view requires its backing lease");
        v.bind(at, (len, identity, offset));
        sync_view_bounds(&v);
        crate::watch::invalidate_reservation_observations(at, len);
        identity
    };
    #[cfg(feature = "diagnostics")]
    crate::backing::view_made(section);
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(identity, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    // The hooked view heap's way to our view there goes too.
    crate::heap_hooks::views_gone(at, len);
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        v.remove_view(base);
    }
    sync_view_bounds(&v);
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    shown_elsewhere_in([(start, end)])
}

/// Resolves all of a landing job's spans under one view-table read lock.
pub(crate) fn shown_elsewhere_in(spans: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, Vec<usize>)> {
    if PAGES_TWICE.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let min = VIEWS_MIN.load(Ordering::Acquire);
    let max = VIEWS_MAX.load(Ordering::Acquire);
    if min >= max {
        return Vec::new();
    }
    let v = views();
    let mut out = Vec::new();
    if v.pages_twice == 0 {
        return out;
    }
    for (start, end) in spans {
        if start >= end || end <= min || start >= max {
            continue;
        }
        let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
        for (&base, &view) in v.views.range(first.unwrap_or(start)..end) {
            append_other_views(&v.pages, base, view, start..end, &mut out);
        }
    }
    out
}

/// Visits a long mapping's physical page records in one tree traversal.
/// Single-page mappings retain the direct lookup.
fn append_other_views(
    pages: &BTreeMap<(SectionIdentity, u64), Vec<usize>>,
    base: usize,
    (bytes, section, offset): (usize, SectionIdentity, u64),
    query: std::ops::Range<usize>,
    out: &mut Vec<(usize, Vec<usize>)>,
) {
    let from = query.start.max(base) & !(K64 - 1);
    let to = query.end.min(base.saturating_add(bytes));
    if from >= to {
        return;
    }
    let Some(first) = from.checked_sub(base).and_then(|within| offset.checked_add(within as u64)) else {
        return;
    };
    let mut append = |page, shown: &[usize]| {
        if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
            out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
        }
    };
    if to - from <= K64 {
        if let Some(shown) = pages.get(&(section, first)) {
            append(from, shown);
        }
        return;
    }
    // Include the last intersecting page. Its start can be a valid key even
    // when an exclusive end address would overflow.
    let last = first.saturating_add(((to - from - 1) & !(K64 - 1)) as u64);
    for (&(_, at), shown) in pages.range((section, first)..=(section, last)) {
        let within = at - first;
        if within.is_multiple_of(K64 as u64) {
            append(from + within as usize, shown);
        }
    }
}

/// If `[start, start + len)` (rounded up to 64 KiB pages) is completely mapped
/// from one physical `Section` and at least one of its pages is currently
/// aliased at another virtual address (`shown.len() >= 2`), returns
/// `(section_identity, section_bytes, page_indices)`.
pub(crate) fn aliased_section_pages(start: usize, len: usize) -> Option<(SectionIdentity, u64, Vec<u32>)> {
    if PAGES_TWICE.load(Ordering::Acquire) == 0 {
        return None;
    }
    section_pages(start, len).and_then(|(section, bytes, pages, shared)| shared.then_some((section, bytes, pages)))
}

/// As [`aliased_section_pages`], whether or not a page of it is shown in a
/// second view: `(section_identity, section_bytes, page_indices, shared)`.
pub(crate) fn section_pages(start: usize, len: usize) -> Option<(SectionIdentity, u64, Vec<u32>, bool)> {
    if len == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    if end <= VIEWS_MIN.load(Ordering::Acquire) || start >= VIEWS_MAX.load(Ordering::Acquire) {
        return None;
    }
    let v = views();
    let page_start = start & !(K64 - 1);
    let page_end = end.checked_next_multiple_of(K64)?;
    let (_, &(_, section, _)) = v.views.range(..=page_start).next_back()?;
    let (current, section_bytes) = v.section(section.handle)?;
    if current != section {
        return None;
    }
    let mut pages = Vec::with_capacity((page_end - page_start) / K64);
    let mut any_aliased = false;
    let mut at = page_start;
    while at < page_end {
        let (&base, &(bytes, identity, offset)) = v
            .views
            .range(..=at)
            .next_back()
            .filter(|(base, view)| at < *base + view.0)?;
        if identity != section {
            return None;
        }
        let next = base.checked_add(bytes)?.checked_next_multiple_of(K64)?.min(page_end);
        let first = offset.checked_add((at - base) as u64)?;
        let last = first.checked_add((next - at) as u64)?;
        let indices = first / K64 as u64..last / K64 as u64;
        if last / K64 as u64 * K64 as u64 > section_bytes || last / K64 as u64 > u32::MAX as u64 + 1 {
            return None;
        }
        if !any_aliased && v.pages_twice != 0 {
            any_aliased = v.pages.range((identity, first)..(identity, last)).any(|(&(_, physical), shown)| {
                (physical - first).is_multiple_of(K64 as u64) && shown.len() >= 2
            });
        }
        pages.extend(indices.map(|i| i as u32));
        at = next;
    }
    Some((section, section_bytes, pages, any_aliased))
}

/// Why [`section_pages`] found nothing for `[start, start + len)`: `true`
/// if every 64 KiB page of it lies in a view of a physical section but not
/// all in one section's (else some page lies in no view at all: memory of
/// the title's own, not physical pages). For the aliasing's refusals.
pub(crate) fn spans_sections(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    let v = views();
    let mut first = None;
    let mut split = false;
    let Some(page_end) = end.checked_next_multiple_of(K64) else { return false };
    for at in ((start & !(K64 - 1))..page_end).step_by(K64) {
        let Some((_, &(_, identity, _))) =
            v.views.range(..=at).next_back().filter(|(base, view)| at < **base + view.0)
        else {
            return false;
        };
        split |= first.is_some_and(|f| f != identity);
        first.get_or_insert(identity);
    }
    split
}

/// Retain the exact physical page through an ordinary XMem view. The
/// imported resource is a copy source only; it is never passed to
/// UpdateTileMappings.
pub(crate) fn native_buffer_tile(device: &ID3D12Device, address: u64) -> Result<std::sync::Arc<crate::gpu_va::Backing>, NativeImportError> {
    let start = usize::try_from(address)
        .map_err(|_| NativeImportError::NotOpenable("address does not fit the host address space".to_owned()))?;
    let (identity, offset, content, mappings, representations, orders) = {
        let current = views();
        let (identity, offset) = importable_run_in(&current, start, K64)
            .ok_or_else(|| NativeImportError::NotOpenable("tile is outside a native-importable section run".to_owned()))?;
        let section = current.sections.get(&identity.handle)
            .ok_or_else(|| NativeImportError::NotOpenable("tile section is no longer registered".to_owned()))?;
        (identity, offset, section.content.clone(), section.mappings.clone(), section.gpu_pages.clone(), section.queue_orders.clone())
    };
    let mut representations = representations.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(backing) = representations.get(&offset).and_then(|weak| weak.upgrade()) {
        return Ok(backing);
    }
    let source = place_section(device, address, K64 as u64, None)?;
    #[cfg(feature = "diagnostics")]
    crate::replay::record::register_ordinary_page_import(&source.buffer, &source.heap);
    let backing = crate::gpu_va::Backing::ordinary(device, identity, offset, content, mappings, orders, source)
        .map_err(|error| NativeImportError::Placement(format!("could not create the ordinary GPU tile backing: {error}")))?;
    representations.insert(offset, std::sync::Arc::downgrade(&backing));
    Ok(backing)
}

pub(crate) fn cpu_aliases_for_page(identity: SectionIdentity, offset: u64) -> Vec<usize> {
    views().pages.get(&(identity, offset)).cloned().unwrap_or_default()
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, identity, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page - base;
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(identity, offset + within as u64)).cloned().unwrap_or_default()
}

/// The view of physical pages that holds `at`: its address and bytes, as
/// the runtime told of it ([`title_memory_view`]). One view is one mapping
/// of the host's (or one in the runtime's books alone), so a change of
/// protection over pages of one view is one call, and over two it fails.
/// `None`: no view holds it, or (`wait` false) the views are being changed
/// right now and were not waited for (a fault handler's question).
pub(crate) fn view_span(at: usize, wait: bool) -> Option<(usize, usize)> {
    if at < VIEWS_MIN.load(Ordering::Acquire) || at >= VIEWS_MAX.load(Ordering::Acquire) {
        return None;
    }
    let v = if wait {
        views()
    } else {
        match VIEWS.try_read() {
            Ok(v) => v,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        }
    };
    v.views.range(..=at).next_back().filter(|(base, view)| at < **base + view.0).map(|(&base, view)| (base, view.0))
}

/// The address of the first view the runtime told of that begins after `at`.
pub(crate) fn view_after(at: usize) -> Option<usize> {
    views().views.range(at.saturating_add(1)..).next().map(|(&base, _)| base)
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(identity: SectionIdentity, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let first = offset - offset % K64 as u64;
    for (&(_, at), shown) in v.pages.range((identity, first)..(identity, end)) {
        if at.is_multiple_of(K64 as u64) && shown.len() <= crate::watch::MANY_VIEWS {
            pages.extend(shown.iter().copied());
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(SectionIdentity, u64),
}

fn cover_in(views: &BTreeMap<usize, ViewBinding>, at: usize, len: usize) -> Cover {
    let Some(end) = at.checked_add(len.max(1)) else { return Cover::Holes };
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// Physical runs of a fully mapped guest range, measured from its first byte.
pub(crate) fn section_runs(at: usize, len: usize) -> Option<Vec<(SectionIdentity, u64, usize)>> {
    let end = at.checked_add(len)?;
    let current = views();
    let mut runs: Vec<(SectionIdentity, u64, usize)> = Vec::new();
    let mut cursor = at;
    while cursor < end {
        let (&base, &(bytes, _, _)) = current.views.range(..=cursor).next_back()?;
        let count = end.min(base.checked_add(bytes)?).checked_sub(cursor)?;
        if count == 0 {
            return None;
        }
        let (identity, _, offset) = registered_run_in(&current, cursor, count)?;
        match runs.last_mut() {
            Some((section, first, len)) if *section == identity && first.checked_add(*len as u64) == Some(offset) => {
                *len += count;
            }
            _ => runs.push((identity, offset, count)),
        }
        cursor += count;
    }
    Some(runs)
}

/// Registered physical bytes intersecting a shader view, with their offsets
/// in that view. Adjacent records with the same physical mapping are merged.
/// A broad root SRV can cross from private memory into registered views.
pub(crate) fn shader_section_runs(at: usize, len: usize) -> Option<Vec<ShaderSectionRun>> {
    let end = at.checked_add(len)?;
    let current = views();
    let first = current.views.range(..=at).next_back().map_or(at, |(&first, _)| first);
    let mut runs: Vec<ShaderSectionRun> = Vec::new();
    for (&base, &(bytes, _, _)) in current.views.range(first..end) {
        let start = base.max(at);
        let stop = base.checked_add(bytes)?.min(end);
        if stop <= start { continue }
        let len = stop - start;
        let (section, _, offset) = registered_run_in(&current, start, len)?;
        match runs.last_mut() {
            Some((guest, id, first, len_before)) if *id == section && *guest + *len_before == start - at
                && first.checked_add(*len_before as u64) == Some(offset) => *len_before += len,
            _ => runs.push((start - at, section, offset, len)),
        }
    }
    Some(runs)
}

pub(crate) type ShaderSectionRun = (usize, SectionIdentity, u64, usize);

/// A gap in the registered sections can be private memory or inaccessible.
/// Neither can alias a section-backed attachment. Other committed mappings
/// need their physical identity before a shader view can be admitted.
pub(crate) fn unaliased_shader_gap(at: usize, len: usize) -> bool {
    shader_gap(at, len, true)
}

pub(crate) fn unmapped_shader_gap(at: usize, len: usize) -> bool {
    shader_gap(at, len, false)
}

/// For a refusal's message: the Windows regions inside gaps between the
/// registered views, including any committed view deeper in a gap.
pub(crate) fn shader_gap_layout(at: usize, len: usize) -> String {
    let Some(end) = at.checked_add(len) else { return String::new() };
    let known = views();
    let first = known.views.range(..=at).next_back().map_or(at, |(&base, _)| base);
    let mut gaps = Vec::new();
    let mut cursor = at;
    for (&base, &(bytes, _, _)) in known.views.range(first..end) {
        let (from, to) = (base.max(at), base.saturating_add(bytes).min(end));
        if from > cursor {
            gaps.push((cursor, from));
        }
        cursor = cursor.max(to);
    }
    if cursor < end {
        gaps.push((cursor, end));
    }
    drop(known);
    let mut regions = Vec::new();
    for (mut from, to) in gaps {
        while from < to && regions.len() < 24 {
            // SAFETY: VirtualQuery fills the local structure without reading the guest address.
            let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let queried = unsafe { mem::VirtualQuery(from as *const _, &mut info, size_of_val(&info)) };
            let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(to);
            if queried != size_of_val(&info) || next <= from {
                regions.push(format!("{from:#x}:VirtualQuery failed"));
                break;
            }
            regions.push(format!("{from:#x}+{:#x}=state{:#x}/type{:#x}/protect{:#x}",
                next - from, info.State, info.Type, info.Protect));
            from = next;
        }
    }
    regions.join(" ")
}

fn shader_gap(at: usize, len: usize, allow_private: bool) -> bool {
    let Some(end) = at.checked_add(len) else { return false };
    let mut cursor = at;
    while cursor < end {
        // SAFETY: VirtualQuery fills the local structure without reading the guest address.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe { mem::VirtualQuery(cursor as *const _, &mut info, size_of_val(&info)) };
        let base = info.BaseAddress as usize;
        let Some(next) = base.checked_add(info.RegionSize) else { return false };
        if queried != size_of_val(&info) || base > cursor || next <= cursor
            || !(allow_private && info.Type == mem::MEM_PRIVATE || matches!(info.State, mem::MEM_FREE | mem::MEM_RESERVE))
        {
            return false;
        }
        // VirtualQuery splits a private allocation at each change of page
        // protection. The rest of the same allocation is also unaliased.
        if allow_private && info.Type == mem::MEM_PRIVATE && next < end
            && let Some((allocation, stop)) = mem::private_allocation(cursor)
            && allocation == info.AllocationBase as usize && stop >= next
        {
            cursor = stop;
            continue;
        }
        cursor = next;
    }
    true
}

pub(crate) fn overlaps_section(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else { return true };
    let current = views();
    current.views.range(..end).next_back().is_some_and(|(&start, &(bytes, _, _))| {
        start + bytes > at
    })
}

/// Diagnostics: the views over `[at, at + len)` as runs (address, bytes,
/// section, offset), joined where one continues the last; the first 24.
pub(crate) fn cover_layout(at: usize, len: usize) -> String {
    let v = views();
    let end = at + len;
    let mut runs: Vec<(usize, usize, SectionIdentity, u64)> = Vec::new();
    let start = v.views.range(..=at).next_back().map_or(at, |(&b, _)| b);
    for (&base, &(bytes, section, offset)) in v.views.range(start..end) {
        if base + bytes <= at {
            continue;
        }
        match runs.last_mut() {
            Some(r) if r.0 + r.1 == base && r.2 == section && r.3 + r.1 as u64 == offset => r.1 += bytes,
            _ => runs.push((base, bytes, section, offset)),
        }
    }
    let shown: Vec<String> = runs.iter().take(24).map(|r| format!("{:#x}+{:#x}=s{:#x}@{:#x}", r.0, r.1, r.2.handle, r.3)).collect();
    format!("{} runs: {}", runs.len(), shown.join(" "))
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
fn stretch_in(views: &BTreeMap<usize, ViewBinding>, at: usize, len: usize) -> Option<(usize, usize, SectionIdentity, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - offset as i128;
    let follows = |a: usize, s: SectionIdentity, o: u64| s == section && a as i128 - o as i128 == delta;
    let (&first, &(n, _, _)) = views.range(..=at).next_back()?;
    let mut start = first;
    for (&a, &(n, s, o)) in views.range(..first).rev() {
        if a + n != start || !follows(a, s, o) {
            break;
        }
        start = a;
    }
    let mut stop = first + n;
    for (&a, &(n, s, o)) in views.range(first + 1..) {
        if a != stop || !follows(a, s, o) {
            break;
        }
        stop = a + n;
    }
    Some((start, stop - start, section, (start as i128 - delta) as u64))
}

/// A duplicated handle to one exact, native-import-eligible section
/// generation. Keeping the duplicate through the mapping call prevents
/// handle reuse between checking eligibility and importing the backing.
pub(crate) struct NativeStretch {
    identity: SectionIdentity,
    pub(crate) first: usize,
    pub(crate) bytes: usize,
    pub(crate) section: windows_sys::Win32::Foundation::HANDLE,
    pub(crate) offset: u64,
}

impl Drop for NativeStretch {
    fn drop(&mut self) {
        // SAFETY: the duplicate made by [`native_stretch`].
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.section) };
    }
}

/// Resolve every view involved before selecting a backing representation.
fn registered_run_in(v: &Views, at: usize, len: usize) -> Option<(SectionIdentity, u64, u64)> {
    at.checked_add(len.max(1))?;
    let Cover::Run(identity, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let (current, bytes) = v.section(identity.handle)?;
    if current != identity || offset.checked_add(len.max(1) as u64)? > bytes {
        return None;
    }
    Some((identity, bytes, offset))
}

fn importable_run_in(v: &Views, at: usize, len: usize) -> Option<(SectionIdentity, u64)> {
    let (identity, _, offset) = registered_run_in(v, at, len)?;
    identity.native_importable.then_some((identity, offset))
}

#[cfg(test)]
pub(crate) fn native_stretch(at: usize, len: usize) -> Option<NativeStretch> {
    native_stretch_in(&views(), at, len)
}

/// Retain the section identified by the valid range. Neighbouring views
/// of a different generation must not enlarge the imported extent.
fn native_stretch_in(v: &Views, at: usize, len: usize) -> Option<NativeStretch> {
    let (first, bytes, identity, offset) = stretch_in(&v.views, at, len)?;
    let (current, section_bytes) = v.section(identity.handle)?;
    let requested_offset = offset.checked_add((at - first) as u64)?;
    if current != identity || !identity.native_importable
        || requested_offset.checked_add(len.max(1) as u64)? > section_bytes
    {
        return None;
    }
    let (first, bytes, offset) = if offset.checked_add(bytes as u64).is_some_and(|end| end <= section_bytes) {
        (first, bytes, offset)
    } else {
        (at, len.max(1), requested_offset)
    };
    let section = identity.handle;
    // SAFETY: a process pseudo-handle needs no closing.
    let process = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() };
    let mut duplicate: windows_sys::Win32::Foundation::HANDLE = std::ptr::null_mut();
    // SAFETY: the registered handle remains open while its title view
    // exists; source and target are this process.
    let copied = unsafe {
        windows_sys::Win32::Foundation::DuplicateHandle(
            process,
            section as _,
            process,
            &mut duplicate,
            0,
            0,
            windows_sys::Win32::Foundation::DUPLICATE_SAME_ACCESS,
        )
    };
    if copied == 0 {
        return None;
    }
    Some(NativeStretch {
        identity,
        first,
        bytes,
        section: duplicate,
        offset,
    })
}

/// `[at, at + len)` cut where the title's views of physical pages begin
/// and end (`crate::backing`): each share with the section its view shows
/// and that section's bytes, or `None` where no view is.
#[cfg(feature = "diagnostics")]
pub(crate) fn view_shares(at: usize, len: usize) -> Vec<(usize, usize, Option<(usize, u64)>)> {
    let v = views();
    crate::backing::shares_in(&v.views, at, len)
        .into_iter()
        .map(|(from, to, section)| (from, to, section.map(|s| {
            let bytes = v.section(s.handle).filter(|(current, _)| *current == s).map_or(0, |(_, bytes)| bytes);
            (s.handle, bytes)
        })))
        .collect()
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let end = at.saturating_add(len.max(1));
    if end <= VIEWS_MIN.load(Ordering::Acquire) || at >= VIEWS_MAX.load(Ordering::Acquire) {
        return None;
    }
    let known = {
        let v = views();
        let (identity, _, offset) = registered_run_in(&v, at, len)?;
        v.whole_base(identity).map(|base| (base, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let (identity, bytes, offset) = registered_run_in(&v, at, len)?;
    let base = match v.whole_base(identity) {
        Some(base) => base,
        None => {
            // SAFETY: this exact section is still registered, and the
            // caller holds off changes to the title's mapping.
            let section = identity.handle as _;
            let base = unsafe { mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.push((identity, base));
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    if page.saturating_add(K64) <= VIEWS_MIN.load(Ordering::Acquire) || page >= VIEWS_MAX.load(Ordering::Acquire) {
        return None;
    }
    for asked in [false, true] {
        {
            let v = views();
            let (identity, _, offset) = registered_run_in(&v, page, K64)?;
            if !page.is_multiple_of(K64) || !offset.is_multiple_of(K64 as u64) {
                return None;
            }
            if let Some(base) = v.whole_base(identity) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(identity, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (base != 0).then(|| (base + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether every page of `[at, at + len)` is committed. `at` may be an address of the title's or
/// of a view of ours: a view's pages are committed as a section's pages are.
pub(crate) fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at.saturating_add(len) {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const c_void, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            crate::host::before_send(&self.queue);
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use crate::memcalls::ps::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    for section in v.sections.values() {
        let (identity, bytes) = (section.identity, section.bytes);
        lines.push(format!(
            "census, a section of {} MB, {}",
            bytes >> 20,
            if identity.native_importable {
                "eligible to be opened as one native heap"
            } else {
                "excluded from native heap imports by its backing"
            }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 {
        say();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("XORCIST_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn private_shader_gap_spans_protection_changes_and_excludes_section_views() {
        let bytes = 4 * K64;
        // SAFETY: this test owns the virtual allocation and releases it below.
        let base = unsafe { mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) };
        assert!(!base.is_null());
        let at = base as usize;
        let mut old = 0;
        // SAFETY: one interior portion of the live allocation and a valid output.
        let protected = unsafe { mem::VirtualProtect((at + K64) as *const _, K64, mem::PAGE_READONLY, &mut old) };
        let whole = mem::private_allocation(at + K64);
        let unaliased = unaliased_shader_gap(at, bytes);
        let unmapped = unmapped_shader_gap(at, bytes);
        // SAFETY: no live use of this allocation remains.
        assert_ne!(unsafe { mem::VirtualFree(base, 0, mem::MEM_RELEASE) }, 0);
        assert_ne!(protected, 0);
        assert_eq!(whole, Some((at, at + bytes)));
        assert!(unaliased);
        assert!(!unmapped);
        let mapped = crate::gpu_va::OrdinarySectionFixture::new(1);
        let address = mapped.address(0) as usize;
        assert_eq!(mem::private_allocation(address), None);
        assert!(!unaliased_shader_gap(address, K64));
    }

    #[test]
    fn alias_page_range_matches_per_page_lookup() {
        let base = 8 * K64;
        let section = SectionIdentity::unregistered(7);
        let offset = 17;
        let page_offset = |i: u64| offset + i * K64 as u64;
        let mut pages = BTreeMap::from([
            ((section, page_offset(0)), vec![base, 40 * K64, 42 * K64]),
            ((section, page_offset(1)), vec![base + K64, 41 * K64]),
            ((section, page_offset(2)), vec![base + 2 * K64]),
            ((section, page_offset(3)), vec![0; crate::watch::MANY_VIEWS + 1]),
            ((section, page_offset(5)), vec![base + 5 * K64, 44 * K64]),
            ((section, page_offset(1) + 1), vec![46 * K64, 47 * K64]),
            ((SectionIdentity { generation: 1, ..section }, page_offset(4)), vec![base + 4 * K64, 43 * K64]),
        ]);
        let bytes = 6 * K64;
        for query in [base - 1..base + 1, base + 17..base + K64 + 17, base..base + bytes + 17, base + bytes..base + bytes + 1] {
            let begin = query.start.max(base) & !(K64 - 1);
            let end = query.end.min(base + bytes);
            let expected: Vec<_> = (begin..end).step_by(K64).filter_map(|page| {
                let shown = pages.get(&(section, offset + (page - base) as u64))?;
                (2..=crate::watch::MANY_VIEWS).contains(&shown.len()).then(|| {
                    (page, shown.iter().copied().filter(|&address| address != page).collect::<Vec<_>>())
                })
            }).collect();
            let mut found = Vec::new();
            append_other_views(&pages, base, (bytes, section, offset), query, &mut found);
            assert_eq!(found, expected);
        }

        let high = !(K64 as u64 - 1);
        pages.insert((section, high), vec![base + K64, 48 * K64]);
        let mut found = Vec::new();
        append_other_views(&pages, base, (2 * K64, section, high - K64 as u64), base..base + 2 * K64, &mut found);
        assert_eq!(found, [(base + K64, vec![48 * K64])]);
    }

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        let section = SectionIdentity::for_test(9, 1);
        views.insert(at, (4 * K64, section, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, section, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, section, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, section, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(section, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(section, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        let section = SectionIdentity::for_test(9, 1);
        let next_generation = SectionIdentity::for_test(9, 2);
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, section, 40 * K64 as u64));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, section, ((10 + k) * K64) as u64));
        }
        // The reused numerical handle continues in address and offset,
        // but now denotes a different backing.
        views.insert(at + 6 * K64, (K64, next_generation, 16 * K64 as u64));
        views.insert(at + 8 * K64, (K64, section, 18 * K64 as u64));
        let whole = Some((at, 6 * K64, section, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, next_generation, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(SectionIdentity::unregistered(77), 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(SectionIdentity::unregistered(77), 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    #[test]
    fn native_import_requires_the_current_eligible_section_generation() {
        const AT: usize = 0x6d00_0000_0000;
        // SAFETY: a pagefile section owned and closed by this test.
        unsafe {
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                (2 * K64) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let handle = section as usize;

            let old = title_memory_section(handle, (2 * K64) as u64, false);
            title_memory_view(AT, K64, handle, 0);
            title_memory_view(AT + K64, K64, handle, K64 as u64);
            assert!(
                native_stretch(AT, 2 * K64).is_none(),
                "an ineligible backing must not reach a native import API"
            );

            // Reusing a numeric handle with different eligibility cannot
            // bless views that still identify the previous generation.
            let current = title_memory_section(handle, (2 * K64) as u64, true);
            old.retire();
            assert_eq!(SectionIdentity::registered_for_test(handle), Some(current));
            assert!(native_stretch(AT, 2 * K64).is_none());
            views_gone(AT, K64);
            title_memory_view(AT, K64, handle, 0);
            let first = native_stretch(AT, K64).expect("current view remains eligible beside a stale view");
            assert_eq!((first.first, first.bytes), (AT, K64));
            assert!(native_stretch(AT, 2 * K64).is_none());
            views_gone(AT, 2 * K64);

            // Independent eligible sections retain their existing import.
            title_memory_view(AT, 2 * K64, handle, 0);
            let duplicate = native_stretch(AT, 2 * K64).expect("eligible current section");
            assert!(!duplicate.section.is_null());
            drop(duplicate);

            // Once the section owner is gone, even an address record that
            // has not yet been retired cannot make a recycled handle valid.
            title_memory_section_gone(handle);
            assert!(native_stretch(AT, 2 * K64).is_none());
            views_gone(AT, 2 * K64);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn cpu_section_windows_and_alias_pages_follow_the_registered_generation() {
        // SAFETY: two owned views and a pagefile section, used synchronously.
        unsafe {
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                K64 as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let first = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, K64);
            let alias = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, K64);
            let (at, other) = (first.Value as usize, alias.Value as usize);
            assert_ne!(at, 0);
            assert_ne!(other, 0);
            let handle = section as usize;
            title_memory_view(at, K64, handle, 0);
            title_memory_view(other, K64, handle, 0);
            assert!(section_pages(at, K64).is_none());
            title_memory_section(handle, K64 as u64, false);

            let (first_backing, _, first_pages) = aliased_section_pages(at, K64).unwrap();
            let (alias_backing, _, alias_pages) = aliased_section_pages(other, K64).unwrap();
            assert_eq!(first_backing, alias_backing);
            assert_eq!(first_pages, alias_pages);
            let runs = shader_section_runs(at - 16, 48).unwrap();
            assert!(runs.contains(&(16, first_backing, 0, 32)));
            let reading = crate::watch::title_memory_reading();
            (first.Value as *mut u8).write(0x5a);
            let (cpu, aliases) = beside_page(at).expect("CPU window for a native-ineligible section");
            assert_eq!(cpu, beside(other, K64).unwrap());
            assert_eq!((cpu as *const u8).read(), 0x5a);
            assert_eq!(&aliases[..2], &[at, other]);
            assert!(native_stretch(at, K64).is_none());
            drop(reading);

            // Model a recycled numeric handle with registration of a new
            // generation while metadata for old VA aliases still exists.
            title_memory_section(handle, K64 as u64, false);
            assert!(section_pages(at, K64).is_none());
            assert!(shader_section_runs(at, 32).is_none());
            let generation = SectionIdentity::registered_for_test(handle).unwrap();
            assert!(views_of_section(generation, 0, K64).is_empty());
            {
                let _reading = crate::watch::title_memory_reading();
                assert!(beside(at, K64).is_none());
                assert!(beside_page(other).is_none());
            }
            views_gone(at, K64);
            title_memory_view(at, K64, handle, 0);

            let reading = crate::watch::title_memory_reading();
            let (current_cpu, aliases) = beside_page(at).expect("new generation CPU window");
            assert_eq!((current_cpu as *const u8).read(), 0x5a);
            assert_eq!(aliases, [at, 0, 0, 0, 0, 0, 0, 0]);
            assert!(beside(other, K64).is_none());
            assert_eq!(pages_of(at), vec![at]);
            assert_eq!(pages_of(other), vec![other]);
            assert!(shown_elsewhere(at, at + K64).is_empty());
            assert_eq!(views_of_section(generation, 0, K64), vec![(at, K64)]);
            let (current_backing, _, current_pages, shared) = section_pages(at, K64).unwrap();
            assert_ne!(first_backing, current_backing);
            assert_eq!(first_pages, current_pages);
            assert!(!shared);
            drop(reading);

            title_memory_section_gone(handle);
            {
                let _reading = crate::watch::title_memory_reading();
                assert!(beside(at, K64).is_none());
            }
            views_gone(at, K64);
            views_gone(other, K64);
            assert_ne!(mem::UnmapViewOfFile(first), 0);
            assert_ne!(mem::UnmapViewOfFile(alias), 0);
            assert_ne!(windows_sys::Win32::Foundation::CloseHandle(section), 0);
        }
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `XORCIST_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            // The heap lets go of the pages a moment after its last
            // reference, if the adapter is busy with other tests' work.
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "the heap keeps the pages");
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    #[test]
    #[ignore = "requires a physical D3D12 adapter with XORCIST_INPLACE=2"]
    fn mutable_private_xmem_uses_shadow_while_a_list_holds_the_buffer() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        ensure!(level() == 2, "expected XORCIST_INPLACE=2");
        let host = crate::host::host().context("D3D12 host")?;
        let (adapter, software) = host.adapter_name().context("DXGI adapter")?;
        ensure!(!software && part_opening(&host.device), "expected native address import capability");
        let mut rig = Rig::new(&host.device)?;
        for flags in [0, MEM_WRITE_WATCH] {
            // SAFETY: the test owns this allocation until VirtualFree.
            unsafe {
                let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | flags, mem::PAGE_READWRITE).cast::<u8>();
                assert!(!base.is_null());
                crate::watch::title_xmem_committed(base as usize, 8 * K64);
                let start = base.add(2 * K64);
                let bytes = 3 * K64;
                let va = start as u64;
                start.write(0x5a);
                if flags == 0 {
                    // This range's first bytes are outside the registered
                    // protection. The host import would pin the entire heap.
                    crate::shadow::title_memory_protection(start.add(K64) as usize, K64, 0x2404);
                }
                assert!(matches!(place_part(&host.device, va, bytes as u64), Err(None)));
                if flags == MEM_WRITE_WATCH {
                    let mut page = std::ptr::null_mut();
                    let mut count = 1;
                    let mut granularity = 0;
                    assert_eq!(mem::GetWriteWatch(0, start.cast(), bytes, &mut page, &mut count, &mut granularity), 0);
                    assert_eq!((page, count), (start.cast(), 1), "admission must preserve Write Watch");
                }
                let key = base as usize;
                crate::shadow::register(key, va, bytes as u64);
                let shadow = crate::shadow::find(va, bytes as u64).context("Shadow buffer")?;
                assert!(!shadow.in_place());
                let back = rig.committed(D3D12_HEAP_TYPE_READBACK, 4, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rig.allocator, None)?;
                list.CopyBufferRegion(&back, 0, &shadow.buffer, 0, 4);
                list.Close()?;
                crate::inplace::title_memory_freeing(start as usize, K64);
                let mut old = 0;
                assert_ne!(mem::VirtualProtect(start.cast(), K64, 0x02, &mut old), 0);
                assert_eq!(old, mem::PAGE_READWRITE);
                assert_eq!(start.read(), 0x5a);
                assert_ne!(mem::VirtualProtect(start.cast(), K64, old, &mut old), 0);

                const PAGE: usize = 4096;
                let upload = rig.committed(D3D12_HEAP_TYPE_UPLOAD, (3 * PAGE) as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
                let mut mapped = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut mapped))?;
                std::ptr::write_bytes(mapped.cast::<u8>(), 0xa5, 3 * PAGE);
                upload.Unmap(0, None);
                let gate: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let queued: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &rig.allocator, None)?;
                queued.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, (3 * PAGE) as u64);
                queued.Close()?;
                rig.queue.Wait(&gate, 1)?;
                rig.queue.ExecuteCommandLists(&[Some(queued.cast()?)]);
                rig.queue.Signal(&done, 1)?;
                let middle = start.add(PAGE);
                assert!(crate::watch::title_memory_free_with(middle as usize, PAGE, false, ||
                    mem::VirtualFree(middle.cast(), PAGE, mem::MEM_DECOMMIT) != 0));
                assert_eq!(mem::VirtualAlloc(middle.cast(), PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE), middle.cast());
                crate::watch::title_xmem_committed(middle as usize, PAGE);
                std::ptr::write_bytes(start, 0x5a, 3 * PAGE);
                let replacement = crate::shadow::find(va, bytes as u64).context("replacement Shadow")?;
                assert_ne!(shadow.id(), replacement.id());
                assert_eq!(done.GetCompletedValue(), 0);
                gate.Signal(1)?;
                done.SetEventOnCompletion(1, rig.event)?;
                assert_eq!(WaitForSingleObject(rig.event, 10_000).0, 0);
                let result = rig.fetch(&shadow.buffer, 0, 3 * PAGE)?;
                assert_eq!(shadow.put_private_changed(start as usize, &[0x5a; 3 * PAGE], &result), 2 * PAGE);
                let observed = std::slice::from_raw_parts(start, 3 * PAGE);
                assert_eq!(&observed[..PAGE], &[0xa5; PAGE]);
                assert_eq!(&observed[PAGE..2 * PAGE], &[0x5a; PAGE]);
                assert_eq!(&observed[2 * PAGE..], &[0xa5; PAGE]);
                crate::shadow::unregister(key, va);
                assert!(crate::watch::title_memory_free_with(base as usize, 0, true, ||
                    mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0));
                assert_eq!(mem::VirtualAlloc(base.cast(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | flags, mem::PAGE_READWRITE), base.cast());
                crate::watch::title_xmem_committed(base as usize, 8 * K64);
                std::ptr::write_bytes(start, 0x3c, 3 * PAGE);
                assert_eq!(shadow.put_private_changed(start as usize, &[0x3c; 3 * PAGE], &result), 0);
                assert_eq!(std::slice::from_raw_parts(start, 3 * PAGE), &[0x3c; 3 * PAGE]);
                assert!(crate::watch::title_memory_free_with(base as usize, 0, true, ||
                    mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0));
                drop(list);
                drop(shadow);
            }
        }
        eprintln!("{adapter}: old Shadow wrote the two surviving pages and preserved the recommitted page");
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical D3D12 adapter"]
    fn write_watched_private_memory_imports_shares_bytes_and_keeps_watching() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let host = crate::host::host().context("D3D12 host")?;
        let (adapter, software) = host.adapter_name().context("DXGI adapter")?;
        ensure!(!software && part_opening(&host.device), "expected native address import capability");
        let mut rig = Rig::new(&host.device)?;
        // SAFETY: the test owns this allocation until VirtualFree.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            ensure!(!base.is_null());
            let start = base.add(2 * K64);
            let bytes = 3 * K64;
            let heap = open(&host.device, From::Part(start as usize, bytes)).context("open write-watched memory")?;
            let buffer = place(&host.device, &heap, 0, bytes as u64).context("place a buffer")?;
            let dirty = |reset: bool| {
                let mut pages = [std::ptr::null_mut::<c_void>(); 64];
                let mut count = pages.len();
                let mut granularity = 0;
                let status = mem::GetWriteWatch(u32::from(reset), start.cast(), bytes, pages.as_mut_ptr(), &mut count, &mut granularity);
                (status, count)
            };
            // Nothing the title wrote yet.
            let (status, count) = dirty(true);
            ensure!(status == 0, "GetWriteWatch failed on the imported range: {status}");
            eprintln!("{adapter}: pages dirty after import {count}");
            // The title's store is what the GPU reads, with no copy.
            start.add(4096).write(0x5a);
            ensure!(rig.fetch(&buffer, 4096, 1)? == [0x5a], "the GPU did not read the CPU's store");
            let (status, count) = dirty(false);
            ensure!(status == 0 && count == 1, "write watching lost the CPU store: status {status}, pages {count}");
            // The GPU's store is what the title reads.
            rig.store(&buffer, 8192, &[0xa5])?;
            ensure!(start.add(8192).read() == 0xa5, "the CPU did not read the GPU's store");
            // The title still frees the memory once the heap is gone.
            drop(buffer);
            drop(heap);
            ensure!(mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0, "VirtualFree refused after the heap went");
        }
        eprintln!("{adapter}: a write-watched private import shared its bytes and kept its watch");
        Ok(())
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }

    /// The openability predicate names the two backing kinds a placement can use and the reasons
    /// the other ranges cannot be opened, without creating anything.
    #[test]
    fn openability_names_private_and_view_memory_and_the_refusals() {
        let _turn = crate::indirect::tests::warp_turn();
        const K: usize = 64 << 10;
        // SAFETY: allocations of the test's own.
        unsafe {
            let private = mem::VirtualAlloc(std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            assert_eq!(openability(private, 4 * K as u64), Openability::Private);
            let reserved = mem::VirtualAlloc(std::ptr::null(), 8 * K, mem::MEM_RESERVE, mem::PAGE_NOACCESS) as u64;
            assert_eq!(openability(reserved, K as u64), Openability::Refused(NotOpenable::Unmapped));
            mem::VirtualFree(private as *mut c_void, 0, mem::MEM_RELEASE);
            mem::VirtualFree(reserved as *mut c_void, 0, mem::MEM_RELEASE);
        }
        // A range only the view registry knows, at one section run; then adjacent views from
        // elsewhere (scattered) and a gap (holes).
        let at = 0x7_9000_0000usize;
        title_memory_view(at, 2 * K, 77, 8 * K as u64);
        assert_eq!(openability(at as u64, 2 * K as u64), Openability::View { section: 77, offset: 8 * K as u64 });
        title_memory_view(at + 2 * K, K, 78, 0);
        assert_eq!(openability(at as u64, 3 * K as u64), Openability::Refused(NotOpenable::Scattered));
        title_memory_view(at + 4 * K, K, 77, 9 * K as u64);
        assert_eq!(openability(at as u64, 5 * K as u64), Openability::Refused(NotOpenable::Holes));
        views_gone(at, 5 * K);
        assert_eq!(openability(at as u64, K as u64), Openability::Refused(NotOpenable::Unmapped));
    }

    /// Our own view of a section run is unmapped when the last placed buffer that holds it goes,
    /// and not before: a heap is opened on it, so it must outlive the heap.
    #[test]
    fn our_section_view_is_unmapped_with_its_last_holder() {
        let _turn = crate::indirect::tests::warp_turn();
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(
                process,
                std::ptr::null(),
                8 * K,
                mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER,
                mem::PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
            .cast::<u8>();
            assert!(!hole.is_null());
            mem::VirtualFree(hole.cast(), 4 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            // A title view of the section's first four pages, committed as `xmem` commits them.
            let view = mem::MapViewOfFile3(
                section,
                process,
                hole.cast(),
                0,
                4 * K,
                mem::MEM_REPLACE_PLACEHOLDER,
                mem::PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert!(!view.Value.is_null());
            assert!(!mem::VirtualAlloc(view.Value, 4 * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
            let state = |at: usize| {
                let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                let n = mem::VirtualQuery(at as *const c_void, &mut info, std::mem::size_of_val(&info));
                if n == 0 { 0 } else { info.State }
            };
            let ours = super::SectionView::map(section as usize, 0, 2 * K).expect("a view of ours");
            let base = ours.base();
            assert_eq!(state(base), mem::MEM_COMMIT, "our view is a mapping");
            let second = ours.clone();
            drop(ours);
            assert_eq!(state(base), mem::MEM_COMMIT, "held by the second reference");
            drop(second);
            assert_ne!(state(base), mem::MEM_COMMIT, "unmapped with the last holder");
            assert_ne!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER), 0);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(4 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A window of the page pool over more than one title view is placed through our own view of
    /// its run: the card reads and writes the title's bytes, the title's views stay free to
    /// change, and our view is unmapped with the last placed buffer.
    #[test]
    fn warp_a_page_pool_window_is_placed_over_our_view_of_its_run() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return; };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        page_pool_alias_contract(&device);
    }

    #[test]
    #[ignore = "requires a native RTX device with ID3D12Device13"]
    fn native_sec_reserve_aliases_share_an_imported_backing() {
        let host = crate::host::host().expect("native D3D12 device");
        eprintln!("pagefile-section placement on {}", host.adapter_name().unwrap().0);
        page_pool_alias_contract(&host.device);
    }

    fn page_pool_alias_contract(device: &ID3D12Device) {
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            // The runtime registers a section it makes with the in-place tables, with whether the
            // host may import this exact backing; a test makes its own and registers it so.
            title_memory_section(section as usize, 8 * K as u64, true);
            // Above 4 GiB where the host still has the address: the old port gate is not part
            // of this mechanism. Any free placeholder does if the hint is taken.
            let hint = 0x60_0000_0000usize as *const c_void;
            let mut hole = mem::VirtualAlloc2(process, hint, 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
            if hole.is_null() {
                hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
            }
            assert!(!hole.is_null());
            let base = hole as u64;
            // Two title views that follow in memory and in the section: pages 0..3 and 3..8.
            mem::VirtualFree(hole.add(3 * K).cast(), 5 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(
                    section,
                    process,
                    hole.add(page * K).cast(),
                    (page * K) as u64,
                    n * K,
                    mem::MEM_REPLACE_PLACEHOLDER,
                    mem::PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let start = base + K as u64 + 0x40;
            let len = 5 * K as u64;
            let placed = place_view_part(device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let keep_base = placed.keep.as_ref().map(|binding| binding._view.base()).expect("our view is kept");
            // One region (one view and one heap) for the run, shared by the placements in it.
            assert_eq!(region_count(), 1);
            let mut rig = Rig::new(device).unwrap();
            let prefix_alias = SectionView::map(section as usize, K as u64, K).unwrap();
            title_memory_view(prefix_alias.base(), K, section as usize, K as u64);
            let prefix = place_view_part(device, prefix_alias.base() as u64 + 0x40, 100)
                .unwrap_or_else(|e| panic!("prefix alias not placed: {e:?}"));
            assert_eq!(prefix.buffer.as_raw(), placed.buffer.as_raw());
            assert_eq!(prefix.heap.as_raw(), placed.heap.as_raw());
            assert_eq!(prefix.bias, placed.bias);
            assert_eq!(region_count(), 1);
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            assert_eq!(rig.fetch(&prefix.buffer, prefix.bias, 100).unwrap(), &got[..100]);
            views_gone(prefix_alias.base(), K);
            drop((prefix, prefix_alias));
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // The title's own views may change under the heap; ours is the section's.
            let mut old = 0;
            assert_ne!(mem::VirtualProtect(views[0].Value, 256, mem::PAGE_READONLY, &mut old), 0);
            assert_ne!(mem::VirtualProtect(views[0].Value, 256, mem::PAGE_READWRITE, &mut old), 0);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card still reads the section's pages");
            // A second placement in the same run shares its view and heap.
            let second = place_view_part(device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(region_count(), 1, "the second placement shares the run's heap");
            assert_eq!(rig.fetch(&second.buffer, second.bias, 100).unwrap().len(), 100);
            let alias = SectionView::map(section as usize, 6 * K as u64, K).unwrap();
            title_memory_view(alias.base(), K, section as usize, 6 * K as u64);
            let aliased = place_view_part(device, alias.base() as u64, 100).unwrap_or_else(|e| panic!("alias not placed: {e:?}"));
            assert_eq!(second.heap.as_raw(), aliased.heap.as_raw());
            assert_eq!(second.buffer.as_raw(), aliased.buffer.as_raw());
            assert_eq!(region_count(), 1, "both virtual addresses use the same physical import");
            let heap = aliased.heap.GetDesc();
            assert!(heap.Flags.contains(D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER));
            (alias.base() as *mut u32).write(0x5a12_3456);
            assert_eq!(rig.fetch(&aliased.buffer, aliased.bias, 4).unwrap(), 0x5a12_3456_u32.to_le_bytes());
            rig.store(&aliased.buffer, aliased.bias, &0x973b_8130_u32.to_le_bytes()).unwrap();
            assert_eq!(((base + 6 * K as u64) as *const u32).read(), 0x973b_8130);
            let local = rig.committed(D3D12_HEAP_TYPE_DEFAULT, 16, D3D12_RESOURCE_STATE_COMMON).unwrap();
            // A GPU copy from the imported XMem buffer can reach VRAM
            // without an intermediate CPU staging allocation.
            rig.run(|commands| commands.CopyBufferRegion(&local, 0, &aliased.buffer, aliased.bias, 4)).unwrap();
            assert_eq!(rig.fetch(&local, 0, 4).unwrap(), 0x973b_8130_u32.to_le_bytes());
            eprintln!("one imported heap ({} bytes), one resource for two aliases; CPU write verified by GPU readback, GPU write verified through the other CPU alias", heap.SizeInBytes);
            views_gone(alias.base(), K);
            drop((aliased, alias));
            // The title showing other pages there forgets the region; what was placed keeps it
            // alive until it goes.
            crate::inplace::title_memory_freeing(base as usize, 8 * K);
            assert_eq!(region_count(), 0, "the run is forgotten");
            drop((placed, second));
            // Our view went with the last holder: the address is free again.
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let n = mem::VirtualQuery(keep_base as *const c_void, &mut info, std::mem::size_of_val(&info));
            assert!(n != 0 && info.State != mem::MEM_COMMIT, "our view is unmapped with the placed buffer");
            for view in views {
                assert_ne!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER), 0);
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            title_memory_section_gone(section as usize);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// View memory that is not one run of one section, and private memory, are refused by the
    /// page-pool placement: the caller makes a copy as before.
    #[test]
    fn place_view_part_refuses_scattered_and_private_memory() {
        const K: usize = 64 << 10;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return; };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        // SAFETY (the whole test): the sections, placeholder and views made here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let mut sections = Vec::new();
            for _ in 0..2 {
                let s = mem::CreateFileMappingW(
                    windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    mem::PAGE_READWRITE | mem::SEC_RESERVE,
                    0,
                    2 * K as u32,
                    std::ptr::null(),
                );
                assert!(!s.is_null());
                sections.push(s);
            }
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 4 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
            assert!(!hole.is_null());
            mem::VirtualFree(hole.cast(), 2 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (i, section) in sections.iter().enumerate() {
                let view = mem::MapViewOfFile3(
                    *section,
                    process,
                    hole.add(i * 2 * K).cast(),
                    0,
                    2 * K,
                    mem::MEM_REPLACE_PLACEHOLDER,
                    mem::PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, 2 * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                title_memory_view(view.Value as usize, 2 * K, *section as usize, 0);
                views.push(view);
            }
            // Adjacent in address, from two sections: scattered.
            let refused = matches!(place_view_part(&device, hole as u64, 4 * K as u64), Err((crate::residency::NoDirect::NotOpenable, _)));
            assert!(refused, "a scattered range is refused");
            // Private memory is the other mechanism's; the page-pool placement refuses it too.
            let private = mem::VirtualAlloc(std::ptr::null(), 4 * K, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(!private.is_null());
            let refused = matches!(place_view_part(&device, private as u64, 2 * K as u64), Err((crate::residency::NoDirect::NotOpenable, _)));
            assert!(refused, "private memory is not page-pool memory");
            mem::VirtualFree(private, 0, mem::MEM_RELEASE);
            for view in views {
                assert_ne!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER), 0);
            }
            crate::inplace::views_gone(hole as usize, 4 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(2 * K).cast(), 0, mem::MEM_RELEASE);
            for section in sections {
                windows_sys::Win32::Foundation::CloseHandle(section);
            }
        }
    }

    /// Our view keeps a section's pages alive after the title's own view is unmapped and the
    /// section handle closed: a page-free or a section close cannot recycle the bytes under a
    /// placed heap.
    #[test]
    fn our_view_keeps_the_sections_pages_after_the_title_lets_go() {
        let _turn = crate::indirect::tests::warp_turn();
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                4 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 4 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
            assert!(!hole.is_null());
            let view = mem::MapViewOfFile3(section, process, hole.cast(), 0, 4 * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!view.Value.is_null());
            assert!(!mem::VirtualAlloc(view.Value, 4 * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
            std::ptr::write_bytes(view.Value.cast::<u8>(), 0x5a, 4 * K);
            let ours = super::SectionView::map(section as usize, 0, 4 * K).expect("a view of ours");
            // The title lets go of its view, then of the section.
            assert_ne!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER), 0);
            windows_sys::Win32::Foundation::CloseHandle(section);
            let bytes = std::slice::from_raw_parts(ours.base() as *const u8, 4 * K);
            assert!(bytes.iter().all(|&b| b == 0x5a), "the section's pages stay with our view");
            drop(ours);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// The fallback policy: view memory first when its switch asks, private memory when
    /// `XORCIST_INPLACE=3` asks.
    #[test]
    fn the_fallback_paths_follow_the_switches() {
        // Nothing asked for: no path.
        assert_eq!(fallback_paths(0, 0, true), (false, false));
        assert_eq!(fallback_paths(2, 1, false), (false, false));
        // The legacy levels do not take the fallback path for a title buffer; =3 does, for both.
        assert_eq!(fallback_paths(2, 0, true), (false, false));
        assert_eq!(fallback_paths(2, 0, false), (false, false));
        assert_eq!(fallback_paths(3, 0, true), (false, true));
        assert_eq!(fallback_paths(3, 0, false), (false, true));
        // View memory: windows from level 1, title buffers from level 2.
        assert_eq!(fallback_paths(0, 1, true), (true, false));
        assert_eq!(fallback_paths(0, 1, false), (false, false));
        assert_eq!(fallback_paths(0, 2, false), (true, false));
        assert_eq!(fallback_paths(3, 2, false), (true, true));
    }
}
