//! A title buffer's side for shaders held on the card page by page
//! (`XORCIST_PAGE_BUFFERS=1` or `2`; off by default, and nothing here is
//! reached when it is off).
//!
//! A host copy of a title buffer is whole: the card's side of a copy of
//! 64 MB takes 64 MB, of the card's memory or, where the card has no room
//! (`crate::shadow` `card_room_for`), of the PC's (`XORCIST_CARD_ALL`'s
//! second side). The page map says that most of those bytes are never
//! written by anyone: they are zeros in title memory and zeros in the copy.
//!
//! Here the side for shaders of such a copy is a reserved buffer
//! (`CreateReservedResource`): it has its whole size and its address on the
//! card, but no memory. A 64 KiB tile of it gets memory
//! (`UpdateTileMappings`, from heaps of ours) when
//! - a send is about to carry bytes into it that are not all zeros
//!   ([`Paged::admit`], called where the changed ranges are taken for a
//!   send, `crate::shadow` `card_dirty`), or
//! - a list declares that the card writes it: a shader through an
//!   unordered-access view, or a copy on the card ([`Paged::declare`],
//!   called from `Shadow::gpu_writes` and `Shadow::shader_writes` while the
//!   list is recorded).
//!
//! A tile without private memory reads a shared zero tile. Radeon 780M
//! reported tiled resources tier 4 but faulted on a NULL-mapped buffer
//! shader read. This Shadow-only mapping uses tiled buffers and a
//! CPU-visible heap. A tile shares zero backing only while its last sent CPU
//! bytes were all zero and no list was declared to write it on the card.
//! Admission inspects the bytes about to go up for these tiles.
//!
//! A tile that gets memory holds what its last owner left. So the send that
//! gives it memory carries the whole tile from the CPU's side
//! ([`Paged::admit`] widens the range to the tile), and the mapping is made
//! on the queue right before the list of that send, by the thread that
//! sends it (`Host::card_record`). Sends are taken and sent in one order
//! (the order of the queue), so a tile said to have memory by a take has it
//! by the time any later send's list runs.
//!
//! Mode 1 (`XORCIST_PAGE_BUFFERS=1`, the prototype): only copies the card
//! has no room for whole, from [`floor`] to 1 GiB, and memory is never taken
//! back from a tile while the buffer lives.
//!
//! Mode 2 (`XORCIST_PAGE_BUFFERS=2`) is the whole answer for title buffers
//! and windows:
//! - every copy from [`floor`] to 1 GiB is made this way from the start,
//!   the ones the card would have held whole too, and so are the windows of
//!   title memory outside buffers ([`Class`]); smaller copies and copies of
//!   1 GiB and more stay whole (`crate::shadow` `card_for` says why);
//! - a tile that was never declared written by the card and whose CPU side
//!   is all zeros again gives its memory back at the next send that carries
//!   it (the same rule as above, read the other way); title memory the title
//!   frees under a copy is made zeros on the CPU's side and so goes the same
//!   way ([`Paged::freed`]). The unmapping is on the queue ahead of the send's
//!   list, and the tile goes back to the pool only once every submission
//!   that may have read through the old mapping has finished
//!   (`crate::host::retire`);
//! - tiles in the PC's memory are the fallback only: while the card has room
//!   again, tiles of copies in use that the card never wrote are moved to
//!   the card ([`Paged::want_card`]): remapped on the queue ahead of the send's
//!   list, which carries the whole tile from the CPU's side again, the old
//!   tile retired as above. Tiles the card wrote stay where they are.
//!
//! The pool has heaps in the card's memory, made while the card has room
//! under the line for copies of title buffers and under
//! `XORCIST_PAGE_BUFFERS_MB`, and, past that, heaps in the PC's memory
//! (where the adapter maps tiles from those; [`pc_tiles`]): a tile there is
//! read over the bus as a second side in the PC's memory is today, but only
//! the pages that hold something take memory.
//!
//! Mode 3 (`XORCIST_PAGE_BUFFERS=3`) keeps what mode 2 saved and drops what
//! it cost. Mode 2 on the RTX 5070 downtown (log play-20261201-073216): the
//! title's lists took 93 ms of the card a frame against 37, the sends' lists
//! 2.8 ms against 0.7 (+10 MB a frame), so the sends themselves were not the
//! cost: what the card had read in its own memory before (windows on the
//! card whole, `crate::shadow` `window_room_for`, and copies the card had
//! room for, 513 MB of whose tiles the card writes ended up in the PC's
//! memory because the pool's heaps on the card stopped at 832 MB under the
//! copy line) it now read and wrote over the bus; and 54 `UpdateTileMappings`
//! a frame (3 ms of the submitting thread) mostly for 132 tiles a frame the
//! title freed, unmapped, and took again (whole-tile sends, 10 MB a frame).
//! Mode 3:
//! - copies of title buffers are as in mode 1: only those the card has no
//!   room for whole are held page by page; a copy the card has room for stays
//!   whole on the card;
//! - windows that the path of before puts on the card whole stay so; only the
//!   windows it would make one buffer in the PC's memory, which the card
//!   reads over the bus (7.6 GB downtown), are held page by page, and with
//!   ONE side: the window's tiles come from heaps in the PC's memory each of
//!   which also holds one placed buffer over the whole heap, mapped by the
//!   CPU once ([`Heap::cpu`]). A refresh writes title bytes straight into the
//!   tile through that mapping ([`Paged::write_direct`]): no CPU mirror, no
//!   sends, no list for them. Shaders read the same memory through the
//!   reserved buffer's tile mapping, as they read a shared buffer the CPU
//!   wrote before (`a_placed_buffer_and_a_reserved_one_share_pc_tiles`
//!   proves it on the card). A tile gets memory when a refresh carries
//!   bytes that are not all zeros into it (the whole tile is written from
//!   title memory then); its mapping goes to the queue at the next
//!   submission's sends, all of a window's new tiles in one call per heap;
//! - nothing is unmapped while the buffer lives: not when its bytes are
//!   zeros again, not when the title frees the memory under it (the tile
//!   keeps its memory, and its bytes as the path of before kept them, for the
//!   title's next use of the memory);
//! - a window a shader is declared to write leaves the direct way for good
//!   ([`Paged::end_direct`]): it gets its CPU mirror (reserved until then,
//!   `crate::shadow` `CardCpu::Lazy`) from title memory and is sent whole
//!   once, and is a copy with two sides from then on (as in mode 1).
//!
//! Mode 4 (`XORCIST_PAGE_BUFFERS=4`) is mode 3 with hot pages (`crate::hotpages` chooses them,
//! by the bytes shaders read, `crate::winreads`): a tile of a window written straight in may
//! also have a tile on the card (`State::hot`), which the buffer then maps instead. Its tile in
//! the PC's memory stays the CPU's side: refreshes write title bytes there as before, and the
//! offsets written in hot tiles are sent from there to the card by the next submission's sends
//! ([`Paged::take_hot`], `crate::host` `card_record`). A move either way is a mapping on the
//! queue ahead of the send's list; a tile that goes to the card is filled whole by that list.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// The card's tile: 64 KiB.
pub(crate) const TILE: u64 = 64 << 10;

/// Tiles in one heap of the pool (64 MiB).
const HEAP_TILES: u32 = 1024;
const HEAP_BYTES: u64 = HEAP_TILES as u64 * TILE;

/// Now, or since the start:
/// 0 such buffers alive; 1 the bytes they would take whole; 2 the bytes of
/// their tiles in the card's memory; 3 the bytes of their tiles in the PC's
/// memory; 4 the bytes of the pool's heaps on the card; 5 those in the PC's
/// memory; 6 calls of `UpdateTileMappings`; 7 their microseconds; 8 such
/// buffers made in all; 9 copies that could not be made this way (they got
/// the path of before); 10 tiles given memory for bytes a send carried;
/// 11 tiles given memory for a declared write of the card's; 12 times a
/// send left a tile of zeros without memory; 13 tiles that got memory past
/// the pool's limits because nothing else was left (0 is expected);
/// mode 2: 14 tiles unmapped again because their bytes were zeros again;
/// 15 tiles unmapped because the title freed their memory; 16 tiles moved
/// from the PC's memory to the card; 17 tiles asked to move that found no
/// room on the card; 18 tiles unmapped or moved whose memory waits for the
/// submissions in the air (retired, not yet back in the pool); 19 bytes of
/// CPU mirrors' 4 KiB pages a refresh left untouched because they stayed
/// zeros (the sparse mirror: never written, never resident);
/// mode 3: 20 tiles given memory by a refresh written straight into them;
/// 21 bytes the CPU wrote straight into tiles; 22 tiles of those mapped on the
/// queue; 23 windows that left the direct way (a shader write declared);
/// 24 bytes of title memory freed under tiles that keep their memory;
/// 25 bytes sent up by sends for buffers of the class windows (any mode).
pub(crate) static STATS: [AtomicU64; 26] = [const { AtomicU64::new(0) }; 26];

/// What a buffer held page by page was made for, for the report.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// A copy of a title buffer the card had no room for whole.
    Refused = 0,
    /// A window of title memory outside buffers.
    Windows = 1,
    /// A copy of a title buffer the card had room for whole (mode 2).
    OnCard = 2,
    /// A copy of 1 GiB or more. (Named in the report only: such copies stay
    /// whole, `crate::shadow` `card_for` says why.)
    #[allow(dead_code)]
    Big = 3,
    /// A copy under [`floor`]. (Named in the report only, as `Big`.)
    #[allow(dead_code)]
    Small = 4,
}

const CLASSES: usize = 5;
const CLASS_NAMES: [&str; CLASSES] = ["refused", "windows", "on-card", "big", "small"];

/// By [`Class`]: buffers alive; bytes they would take whole; bytes of their
/// tiles on the card; bytes of their tiles in the PC's memory.
static BY_CLASS: [[AtomicU64; 4]; CLASSES] = [const { [const { AtomicU64::new(0) }; 4] }; CLASSES];

/// The switch: 0 off, 1, 2, 3 or 4 (`XORCIST_PAGE_BUFFERS`; 4 is 3 with hot pages on the card,
/// `crate::hotpages`).
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XORCIST_PAGE_BUFFERS").ok().as_deref().map(str::trim) {
        Some("2") => 2,
        Some("3") => 3,
        Some("4") => 4,
        _ if crate::asked_for!("XORCIST_PAGE_BUFFERS") => 1,
        _ => 0,
    })
}

/// Whether copies are made this way: [`mode`] 1, 2 or 3 and an adapter of
/// tiled resources tier 2 or more.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = mode();
        if mode == 0 {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let tier = tier(&host.device);
        let on = tier >= 2;
        tracing::info!(
            tier,
            on,
            mode,
            floor_kb = floor() >> 10,
            card_mb = card_most() >> 20,
            whole_when_written = whole_when_written(),
            "page buffers: copies of title buffers take memory page by page (XORCIST_PAGE_BUFFERS={mode}{})",
            match mode {
                2 => ": every copy from the floor to 1 GiB and every window, tiles given back and moved to the card",
                3 => ": copies the card has no room for, and windows outside the card with one side written straight into their tiles in the PC's memory",
                4 => ": as 3, and the pages of those windows shaders read most on tiles on the card (hot pages, sent when written)",
                _ => ": copies the card has no room for",
            }
        );
        on
    })
}

/// [`on`] in mode 2.
pub(crate) fn two() -> bool {
    on() && mode() == 2
}

/// [`on`] in mode 3 or 4 (4 is 3 and more).
pub(crate) fn three() -> bool {
    on() && mode() >= 3
}

/// [`on`] in mode 4: mode 3 and hot pages on the card (`crate::hotpages`).
pub(crate) fn four() -> bool {
    on() && mode() == 4
}

/// The adapter's tier of tiled resources (0: none, or the query failed).
pub(crate) fn tier(device: &ID3D12Device) -> i32 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its own size.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 }
}

/// The bytes from which a copy is made this way (`XORCIST_PAGE_BUFFERS_MIN_KB`;
/// 1 MiB): a smaller one has few tiles to leave empty.
pub(crate) fn floor() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("XORCIST_PAGE_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(1 << 20, |kb| kb.max(64).saturating_mul(1024))
    })
}

/// The most bytes of the pool's heaps in the card's memory
/// (`XORCIST_PAGE_BUFFERS_MB`; mode 1 2048, mode 2 what the copies and the
/// windows had on the card whole: `crate::shadow` `paged_card_most`). Past
/// it, and where the card is over the line for copies, tiles come from
/// heaps in the PC's memory.
fn card_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| match std::env::var("XORCIST_PAGE_BUFFERS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(mb) => mb << 20,
        None if mode() == 2 => crate::shadow::paged_card_most(),
        None => 2048 << 20,
    })
}

/// The rule for writes of the card's (`XORCIST_PAGE_BUFFERS_WRITTEN`):
/// `range` (the default) gives memory to the tiles of the declared range;
/// `all` gives memory to every tile of a buffer at its first declared write.
pub(crate) fn whole_when_written() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var_os("XORCIST_PAGE_BUFFERS_WRITTEN").is_some_and(|v| v == "all"))
}

/// Mode 2: whether a tile that is zeros again gives its memory back
/// (`XORCIST_PAGE_BUFFERS_UNMAP=0`: never; its zeros go up as before). A tile
/// that goes between zeros and not at every send is mapped and unmapped
/// each time: this is the switch to tell whether that costs.
fn unmapping() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::toggled!("XORCIST_PAGE_BUFFERS_UNMAP"))
}

/// Whether tiles may come from heaps in the PC's memory
/// (`XORCIST_PAGE_BUFFERS_PC=0`: never). Whether the adapter maps them is
/// found at the first such heap ([`Pool::fresh`]).
fn pc_tiles() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::toggled!("XORCIST_PAGE_BUFFERS_PC"))
}

/// Whether copies are measured ([`Seen`], `crate::shadow` `page_report`): with
/// the switch asked for, with `XORCIST_PAGE_MAP=1`, or with
/// `XORCIST_PAGE_BUFFERS_MEASURE=1` alone.
pub(crate) fn measured() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| mode() != 0 || crate::asked_for!("XORCIST_PAGE_BUFFERS_MEASURE") || crate::pagemap::on())
}

/// Measurement only: of a copy with two sides, which 64 KiB tiles of its
/// buffer ever went up holding something other than zeros, and which a
/// list was ever declared to write on the card. What a buffer held page by
/// page would have given memory to, whether it is held so or not.
pub(crate) struct Seen {
    size: u64,
    tiles: u32,
    holds: Box<[AtomicU64]>,
    declared: Box<[AtomicU64]>,
}

impl Seen {
    /// For a copy of `size` bytes, if copies are measured.
    pub(crate) fn new(size: u64) -> Option<Seen> {
        if !measured() || size == 0 {
            return None;
        }
        let tiles = size.div_ceil(TILE) as u32;
        let words = (tiles as usize).div_ceil(64);
        Some(Seen { size, tiles, holds: (0..words).map(|_| AtomicU64::new(0)).collect(), declared: (0..words).map(|_| AtomicU64::new(0)).collect() })
    }

    /// A send carries the offsets `ranges` from the CPU's side `data`: the
    /// tiles they touch that were all zeros so far are looked at whole.
    ///
    /// # Safety
    /// `data` must be readable for the copy's size.
    pub(crate) unsafe fn sent(&self, ranges: &[(usize, usize)], data: *const u8) {
        let mut last = u32::MAX;
        for &(from, to) in ranges {
            let to = to.min(self.size as usize);
            if from >= to {
                continue;
            }
            for tile in (from as u64 / TILE) as u32..=((to as u64 - 1) / TILE) as u32 {
                let (word, mask) = (&self.holds[(tile / 64) as usize], 1u64 << (tile % 64));
                if tile == last || word.load(Ordering::Relaxed) & mask != 0 {
                    continue;
                }
                last = tile;
                let (a, b) = ((u64::from(tile) * TILE) as usize, ((u64::from(tile) + 1) * TILE).min(self.size) as usize);
                // SAFETY: inside the copy's bytes, which the caller says are readable.
                if !zeros(unsafe { std::slice::from_raw_parts(data.add(a), b - a) }) {
                    word.fetch_or(mask, Ordering::Relaxed);
                }
            }
        }
    }

    /// The card is declared to write offsets `[from, to)`.
    pub(crate) fn declared(&self, from: usize, to: usize) {
        let to = to.min(self.size as usize);
        if from >= to {
            return;
        }
        for tile in (from as u64 / TILE) as u32..=((to as u64 - 1) / TILE) as u32 {
            let (word, mask) = (&self.declared[(tile / 64) as usize], 1u64 << (tile % 64));
            if word.load(Ordering::Relaxed) & mask == 0 {
                word.fetch_or(mask, Ordering::Relaxed);
            }
        }
    }

    /// The bytes of the tiles that ever held something as sent, of those
    /// ever declared written by the card, and of those that are either.
    pub(crate) fn bytes(&self) -> [u64; 3] {
        let mut tiles = [0u64; 3];
        for (h, d) in self.holds.iter().zip(self.declared.iter()) {
            let (h, d) = (h.load(Ordering::Relaxed), d.load(Ordering::Relaxed));
            tiles[0] += u64::from(h.count_ones());
            tiles[1] += u64::from(d.count_ones());
            tiles[2] += u64::from((h | d).count_ones());
        }
        // (The last tile may be short.)
        let _ = self.tiles;
        tiles.map(|t| (t * TILE).min(self.size))
    }
}

/// One heap of the pool and its free runs of tiles (first tile, tiles), in
/// order, no two touching.
struct Heap {
    heap: ID3D12Heap,
    tiles: u32,
    free: Vec<(u32, u32)>,
    /// In the card's memory; else in the PC's.
    card: bool,
    /// Mode 3, a heap in the PC's memory: where the CPU sees its first tile
    /// (0: it does not), through `_placed`, a buffer placed over the whole
    /// heap and mapped once. Tile `k` of the heap is at `cpu + k * TILE`.
    cpu: usize,
    _placed: Option<ID3D12Resource>,
}

// SAFETY: a heap of the device, named only in queue and device calls, which
// any thread may make; its free runs are plain numbers behind `POOL`'s lock.
unsafe impl Send for Heap {}

impl Heap {
    fn free_tiles(&self) -> u32 {
        self.free.iter().map(|run| run.1).sum()
    }
}

/// The pool's heaps by place; a place is empty after its heap went back.
static POOL: Mutex<Vec<Option<Heap>>> = Mutex::new(Vec::new());

struct ZeroTile {
    heap: ID3D12Heap,
    _placed: ID3D12Resource,
}

/// A single immutable system-memory tile for all internal Shadow buffers on
/// the host device. If the device cannot create and map this heap, the
/// Shadow allocator can use its existing whole-buffer backing.
fn zero_tile(device: &ID3D12Device) -> Option<&'static ZeroTile> {
    static ZERO: OnceLock<ZeroTile> = OnceLock::new();
    if let Some(zero) = ZERO.get() {
        return Some(zero);
    }
    let heap = tile_heap(device, false, TILE).ok()?;
    let (placed, data) = placed_over_bytes(device, &heap, TILE)?;
    // SAFETY: this new placed buffer maps the entire, as yet unpublished,
    // tile. No GPU operation ever writes it through a Shadow resource.
    unsafe {
        data.write_bytes(0, TILE as usize);
        placed.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: TILE as usize }));
    }
    let _ = ZERO.set(ZeroTile { heap, _placed: placed });
    ZERO.get()
}

/// A run of tiles taken from the pool: the heap's place, the heap, the
/// first tile, the tiles, and whether the heap is on the card.
struct Run {
    place: usize,
    heap: ID3D12Heap,
    first: u32,
    tiles: u32,
    card: bool,
    /// [`Heap::cpu`] of its heap.
    cpu: usize,
}

/// A buffer placed over the whole of `heap` (a heap in the PC's memory),
/// and its mapping: the CPU's way into the heap's tiles.
/// Shaders never see this buffer; they read the tiles through reserved
/// buffers mapped onto the same heap.
pub(crate) fn placed_over_bytes(device: &ID3D12Device, heap: &ID3D12Heap, bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: plain creation over a live heap of the right size, then the mapping of a buffer in
    // a heap the CPU can see (custom, write-back pages).
    let made = unsafe {
        device.CreatePlacedResource(heap, 0, &raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed).and_then(|()| {
            let b = placed.as_ref().ok_or_else(windows::core::Error::empty)?;
            b.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut data))
        })
    };
    match made {
        Ok(()) if !data.is_null() => Some((placed?, data.cast())),
        Ok(()) => None,
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %e, "page buffers: no mapped buffer over a heap in the PC's memory; windows stay whole");
            }
            None
        }
    }
}

fn make_heap(device: &ID3D12Device, card: bool, tiles: u32) -> Option<ID3D12Heap> {
    #[cfg(test)]
    if tiles > TEST_TILE_HEAP_LIMIT.load(Ordering::Relaxed) {
        return None;
    }
    let bytes = u64::from(tiles) * TILE;
    let heap = tile_heap(device, card, bytes).ok()?;
    crate::cardledger::heap(&heap, crate::cardledger::Kind::PagedSpare);
    STATS[if card { 4 } else { 5 }].fetch_add(bytes, Ordering::Relaxed);
    Some(heap)
}

pub(crate) fn tile_heap(device: &ID3D12Device, card: bool, bytes: u64) -> windows::core::Result<ID3D12Heap> {
    let properties = if card {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    } else {
        // As `Host::shared_buffer`: the PC's memory, which the card reads
        // and writes over the bus.
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    };
    let desc = D3D12_HEAP_DESC { SizeInBytes: bytes, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain creation; the out pointer is ours.
    if let Err(e) = unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, card, bytes, "page buffers: no heap for tiles");
        return Err(e);
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// The tests: while set, no tile is taken from the card (as a card that is full).
#[cfg(test)]
pub(crate) static NO_CARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static TEST_TILE_HEAP_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

#[cfg(test)]
pub(crate) fn pool_bytes() -> u64 {
    STATS[4].load(Ordering::Relaxed) + STATS[5].load(Ordering::Relaxed)
}

/// Whether the card has room for one more heap of the pool: under
/// [`card_most`], and with it the card's use stays under the line up to
/// which copies of title buffers are made (`crate::shadow` `copy_line`).
fn card_room() -> bool {
    #[cfg(test)]
    if NO_CARD.load(Ordering::Relaxed) {
        return false;
    }
    if STATS[4].load(Ordering::Relaxed) + HEAP_BYTES > card_most() {
        return false;
    }
    match crate::host::host().and_then(|h| h.video_memory()) {
        Some([budget, used, ..]) => used + HEAP_BYTES <= crate::shadow::copy_line(budget),
        None => true,
    }
}

/// The tiles that could be had on the card now: the free ones of the pool's
/// heaps there, and a heap's more while there is room for one ([`card_room`]).
/// For moving tiles from the PC's memory ([`Paged::want_card`]).
pub(crate) fn card_tiles_free() -> u32 {
    let free = POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().flatten().filter(|h| h.card).map(Heap::free_tiles).sum::<u32>();
    free + if card_room() { HEAP_TILES } else { 0 }
}

/// The free tiles of the pool's heaps on the card now (`crate::hotpages`' room).
pub(crate) fn card_tiles_spare() -> u32 {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().flatten().filter(|h| h.card).map(Heap::free_tiles).sum::<u32>()
}

/// The bytes of the pool's heaps on the card (`crate::shadow` `card_room_kept`).
pub(crate) fn card_heaps() -> u64 {
    STATS[4].load(Ordering::Relaxed)
}

/// L0 members of the tile pool. On UMA these are also in DXGI LOCAL.
pub(crate) fn pc_heaps() -> u64 {
    STATS[5].load(Ordering::Relaxed)
}

/// Where [`take_from`] may take tiles.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Where {
    /// The card first, then the PC's memory, then (`must`) the card past the limits.
    Any,
    /// The PC's memory only (the tests).
    #[cfg_attr(not(test), allow(dead_code))]
    PcOnly,
    /// The card only, within its limits, and as many as there are
    /// ([`Paged::map`]'s moves).
    CardOnly,
    /// Mode 3: the PC's memory only, heaps the CPU sees ([`Heap::cpu`]).
    Direct,
}

/// `count` tiles of the pool, in as many runs as it takes: free tiles of the
/// heaps on the card first, then a new heap there while `room` says so, then
/// tiles in the PC's memory. `None` if they cannot all be had (nothing is
/// kept then) unless `must`: then a heap on the card is made past the
/// limits.
fn take(device: &ID3D12Device, count: u32, room: &dyn Fn() -> bool, must: bool) -> Option<Vec<Run>> {
    take_from(device, count, room, must, Where::Any)
}

/// [`take`], from where `place` says. With [`Where::CardOnly`] fewer than
/// `count` tiles may come back (`None` only for none).
fn take_from(device: &ID3D12Device, count: u32, room: &dyn Fn() -> bool, must: bool, place: Where) -> Option<Vec<Run>> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut runs: Vec<Run> = Vec::new();
    let mut left = count;
    let cut = |h: &mut Heap, place: usize, left: &mut u32, runs: &mut Vec<Run>| {
        while *left > 0 {
            let Some(&(start, tiles)) = h.free.first() else {
                break;
            };
            let part = tiles.min(*left);
            runs.push(Run { place, heap: h.heap.clone(), first: start, tiles: part, card: h.card, cpu: h.cpu });
            if part == tiles {
                h.free.remove(0);
            } else {
                h.free[0] = (start + part, tiles - part);
            }
            *left -= part;
        }
    };
    let fresh = |pool: &mut Vec<Option<Heap>>, card: bool, needed: u32| -> Option<usize> {
        // Keep ordinary growth coarse. If that backing cannot be made, ask
        // for the pending physical tiles before rejecting their mapping.
        let growth = if mode() == 2 && crate::residency::pressured() { 128 } else { HEAP_TILES };
        let whole = make_heap(device, card, growth);
        let (heap, tiles) = if let Some(heap) = whole {
            (heap, growth)
        } else {
            let mut tiles = needed.min((growth / 2).max(2)).min(128);
            loop {
                if let Some(heap) = make_heap(device, card, tiles) {
                    break (heap, tiles);
                }
                if tiles == 1 { return None }
                // A failed heap leaves no mappings behind. Use multiple
                // smaller heaps when the driver can only supply part of this run.
                tiles = tiles.div_ceil(2);
            }
        };
        // Mode 3: a heap in the PC's memory is seen by the CPU too (the windows written straight
        // into their tiles take theirs only from such heaps).
        let (placed, cpu) = match (!card && (three() || place == Where::Direct))
            .then(|| placed_over_bytes(device, &heap, u64::from(tiles) * TILE)).flatten()
        {
            Some((placed, cpu)) => (Some(placed), cpu as usize),
            None => (None, 0),
        };
        let heap = Heap { heap, tiles, free: vec![(0, tiles)], card, cpu, _placed: placed };
        Some(match pool.iter().position(Option::is_none) {
            Some(place) => {
                pool[place] = Some(heap);
                place
            }
            None => {
                pool.push(Some(heap));
                pool.len() - 1
            }
        })
    };
    // In turn: the card's heaps, new ones there, the PC's, new ones there,
    // and last (`must`) the card's past the limits.
    for stage in 0..5 {
        if left == 0 {
            break;
        }
        #[cfg(test)]
        if NO_CARD.load(Ordering::Relaxed) && matches!(stage, 0 | 1 | 4) {
            continue;
        }
        let allowed_stage = match place {
            Where::Any => true,
            Where::PcOnly => matches!(stage, 2 | 3),
            Where::CardOnly => matches!(stage, 0 | 1),
            Where::Direct => matches!(stage, 2 | 3),
        };
        if !allowed_stage {
            continue;
        }
        match stage {
            0 | 2 => {
                let card = stage == 0;
                for at in 0..pool.len() {
                    if let Some(h) = pool[at].as_mut().filter(|h| h.card == card && (place != Where::Direct || h.cpu != 0)) {
                        cut(h, at, &mut left, &mut runs);
                    }
                }
            }
            1 | 3 | 4 => {
                let card = stage != 3;
                while left > 0 {
                    let allowed = match stage {
                        1 => room(),
                        3 => pc_tiles(),
                        _ => must,
                    };
                    if !allowed {
                        break;
                    }
                    let Some(at) = fresh(&mut pool, card, left) else {
                        break;
                    };
                    if place == Where::Direct && pool[at].as_ref().is_some_and(|h| h.cpu == 0) {
                        // (Kept for the copies; of no use to a window written straight in.)
                        break;
                    }
                    if let Some(h) = pool[at].as_mut() {
                        if stage == 4 {
                            STATS[13].fetch_add(u64::from(left.min(h.tiles)), Ordering::Relaxed);
                        }
                        cut(h, at, &mut left, &mut runs);
                    }
                }
            }
            _ => {}
        }
    }
    if place == Where::CardOnly {
        return (!runs.is_empty()).then_some(runs);
    }
    if left > 0 {
        let back: Vec<(usize, u32, u32)> = runs.iter().map(|r| (r.place, r.first, r.tiles)).collect();
        drop(runs);
        give_back_locked(&mut pool, &back);
        return None;
    }
    Some(runs)
}

/// Gives runs (the heap's place, first tile, tiles) back; runs that touch
/// become one. A heap with every tile free goes back, unless it is the only
/// one of its kind.
fn give_back(runs: &[(usize, u32, u32)]) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    give_back_locked(&mut pool, runs);
}

fn give_back_locked(pool: &mut [Option<Heap>], runs: &[(usize, u32, u32)]) {
    let mut places: Vec<usize> = Vec::new();
    for &(place, first, tiles) in runs {
        if let Some(Some(h)) = pool.get_mut(place) {
            h.free.push((first, tiles));
            if !places.contains(&place) {
                places.push(place);
            }
        }
    }
    for place in places {
        let Some(h) = pool[place].as_mut() else {
            continue;
        };
        h.free.sort_unstable();
        let mut joined: Vec<(u32, u32)> = Vec::with_capacity(h.free.len());
        for &(from, tiles) in &h.free {
            match joined.last_mut() {
                Some(last) if last.0 + last.1 == from => last.1 += tiles,
                _ => joined.push((from, tiles)),
            }
        }
        h.free = joined;
        let card = h.card;
        let tiles = h.tiles;
        if h.free_tiles() == tiles && pool.iter().flatten().filter(|o| o.card == card).count() > 1 {
            pool[place] = None;
            STATS[if card { 4 } else { 5 }].fetch_sub(u64::from(tiles) * TILE, Ordering::Relaxed);
        }
    }
}

/// No memory: a tile's place in [`State::at`].
const NOWHERE: u32 = u32::MAX;

/// A tile of the pool as [`State::at`] holds it: the heap's place and the
/// tile in it.
fn pack(place: usize, tile: u32) -> u32 {
    debug_assert!(tile < HEAP_TILES && place < (1 << 22));
    ((place as u32) << 10) | tile
}

fn unpack(at: u32) -> (usize, u32) {
    ((at >> 10) as usize, at & (HEAP_TILES - 1))
}

/// A tile's memory counted where it lies, by class (`sign`: given or taken).
fn count_tile(class: usize, card: bool, add: bool) {
    let (stat, by) = (&STATS[if card { 2 } else { 3 }], &BY_CLASS[class][if card { 2 } else { 3 }]);
    if add {
        stat.fetch_add(TILE, Ordering::Relaxed);
        by.fetch_add(TILE, Ordering::Relaxed);
        if card {
            crate::cardledger::place(crate::cardledger::Kind::PagedSpare, crate::cardledger::Kind::PagedTiles, TILE);
        }
    } else {
        stat.fetch_sub(TILE, Ordering::Relaxed);
        by.fetch_sub(TILE, Ordering::Relaxed);
        if card {
            crate::cardledger::unplace(crate::cardledger::Kind::PagedSpare, crate::cardledger::Kind::PagedTiles, TILE);
        }
    }
}

/// Tiles of the pool that a buffer no longer maps (unmapped or moved), held
/// until every submission that may have read through the old mapping has
/// finished (`crate::host::retire`); they go back to the pool when this goes.
struct Leaving {
    /// (place, tile in the heap, on the card)
    tiles: Vec<(usize, u32, bool)>,
    class: usize,
}

impl Drop for Leaving {
    fn drop(&mut self) {
        let back: Vec<(usize, u32, u32)> = self.tiles.iter().map(|&(place, tile, _)| (place, tile, 1)).collect();
        for &(_, _, card) in &self.tiles {
            count_tile(self.class, card, false);
        }
        STATS[18].fetch_sub(self.tiles.len() as u64, Ordering::Relaxed);
        give_back(&back);
    }
}

/// Sends `leaving` to wait for the submissions in the air (in tests with no
/// host submissions, it may wait for later ones; nothing else waits on it).
fn retire(leaving: Leaving) {
    if leaving.tiles.is_empty() {
        return;
    }
    STATS[18].fetch_add(leaving.tiles.len() as u64, Ordering::Relaxed);
    crate::host::retire(leaving);
}

struct State {
    /// A bit a tile: it has memory, or a take has said it gets memory
    /// before that take's send.
    mapped: Vec<u64>,
    /// A bit a tile: a list was declared to write it on the card and it has
    /// no memory yet; the next take gives it memory whatever its bytes.
    forced: Vec<u64>,
    /// A bit a tile: a list was ever declared to write it on the card. Such a
    /// tile is never unmapped or moved (mode 2): the card's side may hold
    /// bytes the CPU's side does not have yet.
    written: Vec<u64>,
    /// A bit a tile: to be moved to the card at its next send ([`Paged::want_card`]).
    migrate: Vec<u64>,
    /// A bit a tile: the title freed its memory ([`Paged::freed`]); counted
    /// apart when it is unmapped.
    freed: Vec<u64>,
    /// A bit a tile: its memory is on the card.
    card: Vec<u64>,
    /// Each tile's memory ([`pack`]), [`NOWHERE`] for none.
    at: Vec<u32>,
    /// Mode 3, a buffer written straight into ([`Paged::write_direct`]): where the CPU sees each
    /// tile's memory (0: none); empty for other buffers.
    cpu: Vec<usize>,
    /// Mode 3: tiles given memory by [`Paged::write_direct`] whose mapping is not on the queue
    /// yet ([`Paged::take_pending`], [`Plan::direct`]).
    pending: Vec<u32>,
    /// Mode 4, a buffer written straight into: per tile, its tile on the card ([`pack`]) while
    /// the tile is hot (shaders read it there; the CPU still writes the tile in the PC's memory,
    /// `at`/`cpu`, and what it writes is sent: `hot_dirty`), else [`NOWHERE`]. Empty for other
    /// buffers.
    hot: Vec<u32>,
    /// Mode 4: tiles to move to the card / back to the PC's memory at the next take
    /// ([`Paged::want_hot`], [`Paged::want_cold`], [`Paged::take_hot`]).
    want_in: Vec<u32>,
    want_out: Vec<u32>,
    /// Mode 4: offsets the CPU wrote into hot tiles since the last take, to be sent.
    hot_dirty: Vec<(usize, usize)>,
}

/// Mode 4 (`crate::hotpages`), since the start: 0 tiles hot now (on the card); 1 tiles moved to the
/// card; 2 tiles moved back to the PC's memory; 3 bytes sent for CPU writes into hot tiles; 4 bytes
/// sent for moves to the card (whole tiles); 5 tiles wanted on the card that found no room there;
/// 6 copies recorded for them; 7 hot tiles let go with their buffer.
pub(crate) static HOT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Mode 4: one copy of a send for a hot tile ([`Plan::hot_copies`]): from the tile's memory in
/// the PC's (`src`, the buffer placed over its heap, at `src_offset`) to the buffer at `dst`,
/// which maps the tile on the card by the time the copy runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HotCopy {
    pub(crate) dst: u64,
    pub(crate) src: ID3D12Resource,
    pub(crate) src_offset: u64,
    pub(crate) len: u64,
}

fn bit(set: &[u64], i: u32) -> bool {
    set[(i / 64) as usize] & (1 << (i % 64)) != 0
}

fn set_bit(set: &mut [u64], i: u32) {
    set[(i / 64) as usize] |= 1 << (i % 64);
}

fn clear_bit(set: &mut [u64], i: u32) {
    set[(i / 64) as usize] &= !(1 << (i % 64));
}

/// What a take decided for a buffer's tiles, done on the queue ahead of the
/// take's send ([`Paged::map`]).
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Tiles that get memory.
    pub(crate) fresh: Vec<u32>,
    /// Tiles that give their memory back (mode 2): the tile and where its
    /// memory was ([`pack`]), and whether that was the card.
    pub(crate) unmap: Vec<(u32, u32, bool)>,
    /// Tiles whose memory in the PC's memory is to move to the card (mode 2).
    pub(crate) moves: Vec<u32>,
    /// Mode 3: tiles that already have memory, chosen and written by the CPU
    /// ([`Paged::write_direct`]), to be mapped (sorted).
    pub(crate) direct: Vec<u32>,
    /// Mode 4: tiles mapped onto tiles on the card ([`pack`]) ahead of the send's list, which
    /// carries them whole from their tiles in the PC's memory ([`Plan::hot_copies`]).
    pub(crate) hot_in: Vec<(u32, u32)>,
    /// Mode 4: tiles mapped back onto their tiles in the PC's memory: (tile, its tile on the card,
    /// its tile in the PC's memory). The tile on the card goes back to the pool once the
    /// submissions in the air have finished.
    pub(crate) hot_out: Vec<(u32, u32, u32)>,
    /// Mode 4: the copies the send's list makes for hot tiles (`crate::host` `card_record`).
    pub(crate) hot_copies: Vec<HotCopy>,
}

impl Plan {
    pub(crate) fn is_empty(&self) -> bool {
        self.fresh.is_empty()
            && self.unmap.is_empty()
            && self.moves.is_empty()
            && self.direct.is_empty()
            && self.hot_in.is_empty()
            && self.hot_out.is_empty()
            && self.hot_copies.is_empty()
    }
}

/// What a buffer made this way has beside the buffer itself.
pub(crate) struct Paged {
    /// The buffer's bytes and its tiles.
    size: u64,
    tiles: u32,
    zero: Option<&'static ZeroTile>,
    zero_pending: std::sync::atomic::AtomicBool,
    state: Mutex<State>,
    /// Tiles with memory (as `State::mapped` says).
    given: AtomicU32,
    /// Whether any write of the card's was ever declared for it.
    written: std::sync::atomic::AtomicBool,
    /// [`Class`] as a number.
    class: usize,
    /// Mode 3: written straight into by the CPU, one side ([`Paged::write_direct`]), until a
    /// shader write is declared ([`Paged::end_direct`]).
    direct: std::sync::atomic::AtomicBool,
    /// Mode 3: held shared by writes straight into the tiles, alone by [`Paged::end_direct`].
    gate: std::sync::RwLock<()>,
    /// Mode 4: tiles hot now (`State::hot`), and whether a take has something to do for them.
    hot_count: AtomicU32,
    hot_work: std::sync::atomic::AtomicBool,
    /// Mode 4: per tile, bytes the CPU wrote straight in since `crate::hotpages` last looked.
    wrote: Box<[AtomicU32]>,
    /// Mode 4: per tile, what `crate::hotpages` keeps of it: bytes read and written a frame
    /// (averaged over its looks, `f32` bits).
    heat: Box<[[AtomicU32; 2]]>,
}

/// Whether every byte of `bytes` is zero.
pub(crate) fn zeros(bytes: &[u8]) -> bool {
    // SAFETY: any bytes are valid words; the unaligned ends are looked at as bytes.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

/// What a take does with the ranges of one tile ([`Paged::admit_by`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// The ranges as they are.
    Part,
    /// The whole tile, once (pushed when decided).
    Whole,
    /// Nothing.
    Skip,
}

impl Paged {
    fn new(size: u64, class: Class) -> Paged {
        let tiles = size.div_ceil(TILE) as u32;
        let words = (tiles as usize).div_ceil(64);
        let bits = || vec![0u64; words];
        // Mode 4 keeps its counts for windows only (they are the ones written straight in).
        let hot = mode() == 4 && class == Class::Windows;
        let n = if hot { tiles as usize } else { 0 };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(size, Ordering::Relaxed);
        BY_CLASS[class as usize][0].fetch_add(1, Ordering::Relaxed);
        BY_CLASS[class as usize][1].fetch_add(size, Ordering::Relaxed);
        Paged {
            size,
            tiles,
            zero: None,
            zero_pending: std::sync::atomic::AtomicBool::new(false),
            state: Mutex::new(State {
                mapped: bits(),
                forced: bits(),
                written: bits(),
                migrate: bits(),
                freed: bits(),
                card: bits(),
                at: vec![NOWHERE; tiles as usize],
                cpu: Vec::new(),
                pending: Vec::new(),
                hot: Vec::new(),
                want_in: Vec::new(),
                want_out: Vec::new(),
                hot_dirty: Vec::new(),
            }),
            given: AtomicU32::new(0),
            written: std::sync::atomic::AtomicBool::new(false),
            class: class as usize,
            direct: std::sync::atomic::AtomicBool::new(false),
            gate: std::sync::RwLock::new(()),
            hot_count: AtomicU32::new(0),
            hot_work: std::sync::atomic::AtomicBool::new(false),
            wrote: (0..n).map(|_| AtomicU32::new(0)).collect(),
            heat: (0..n).map(|_| [AtomicU32::new(0), AtomicU32::new(0)]).collect(),
        }
    }

    /// The buffer's offsets `[from, to)` of tile `tile`.
    fn span(&self, tile: u32) -> (usize, usize) {
        ((u64::from(tile) * TILE) as usize, ((u64::from(tile) + 1) * TILE).min(self.size) as usize)
    }

    /// The bytes of the tiles with memory, and the buffer's bytes.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        (u64::from(self.given.load(Ordering::Relaxed)) * TILE, self.size)
    }

    /// Its tiles' memory now: on the card, in the PC's memory (tiles).
    #[cfg(test)]
    pub(crate) fn placed(&self) -> (u32, u32) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let card: u32 = state.card.iter().map(|w| w.count_ones()).sum();
        let all = state.at.iter().filter(|&&a| a != NOWHERE).count() as u32;
        (card, all - card)
    }

    /// Whether a write of the card's was ever declared for it.
    #[cfg(test)]
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// Whether tile `tile` was ever declared written by the card.
    #[cfg(test)]
    pub(crate) fn tile_written(&self, tile: u32) -> bool {
        tile < self.tiles && bit(&self.state.lock().unwrap_or_else(|e| e.into_inner()).written, tile)
    }

    /// The card is declared to write offsets `[from, to)`, in a list that is
    /// being recorded: their tiles (every tile with [`whole_when_written`])
    /// that have no memory are noted, and returned as offsets. The caller
    /// marks those offsets changed, so that the next take ([`Paged::admit`])
    /// gives them memory and sends them whole before the list runs.
    pub(crate) fn declare(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.declare_by(from, to, whole_when_written())
    }

    /// [`Paged::declare`] by the rule given: `whole`, every tile.
    fn declare_by(&self, from: usize, to: usize, whole: bool) -> Vec<(usize, usize)> {
        self.written.store(true, Ordering::Relaxed);
        let to = to.min(self.size as usize);
        if from >= to {
            return Vec::new();
        }
        let (first, last) = if whole { (0, self.tiles - 1) } else { ((from as u64 / TILE) as u32, ((to as u64 - 1) / TILE) as u32) };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<(usize, usize)> = Vec::new();
        for tile in first..=last {
            set_bit(&mut state.written, tile);
            clear_bit(&mut state.migrate, tile);
            if bit(&state.mapped, tile) || bit(&state.forced, tile) {
                continue;
            }
            set_bit(&mut state.forced, tile);
            let (a, b) = self.span(tile);
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// A send is about to carry the offsets `ranges` (in order, joined
    /// where they touch) from the CPU's side `data` (the buffer's bytes,
    /// readable) to the buffer. Returns the ranges it is to carry instead,
    /// and what must be done to the tiles before its list runs
    /// ([`Paged::map`]):
    /// - of a tile with memory, the ranges as they are;
    /// - of a tile without, whose bytes on the CPU's side are all zeros and
    ///   which no list is declared to write: nothing (the card reads zeros
    ///   there already);
    /// - of any other tile without memory: the whole tile, which gets
    ///   memory.
    ///
    /// In mode 2 ([`two`]) also, of a tile with memory that no list was ever
    /// declared to write:
    /// - if the bytes about to go up are zeros and so is the whole tile on the
    ///   CPU's side: nothing, and the tile gives its memory back;
    /// - if it was asked to move to the card ([`Paged::want_card`]) and its
    ///   memory is in the PC's: the whole tile, which moves.
    ///
    /// # Safety
    /// `data` must be readable for the buffer's size.
    pub(crate) unsafe fn admit(&self, ranges: &[(usize, usize)], data: *const u8) -> (Vec<(usize, usize)>, Plan) {
        // SAFETY: the caller's.
        unsafe { self.admit_by(ranges, data, two()) }
    }

    /// [`Paged::admit`], in mode 2 if `two`.
    ///
    /// # Safety
    /// As [`Paged::admit`].
    unsafe fn admit_by(&self, ranges: &[(usize, usize)], data: *const u8, two: bool) -> (Vec<(usize, usize)>, Plan) {
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        let mut plan = Plan::default();
        let mut push = |a: usize, b: usize| match out.last_mut() {
            Some(last) if last.1 >= a => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        };
        // SAFETY: inside the buffer's bytes, which the caller says are readable.
        let bytes = |a: usize, b: usize| unsafe { std::slice::from_raw_parts(data.add(a), b - a) };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // The last tile decided, and what was decided for it.
        let mut decided: Option<(u32, Verdict)> = None;
        let mut unmapped = 0u32;
        for &(from, to) in ranges {
            let to = to.min(self.size as usize);
            if from >= to {
                continue;
            }
            for tile in (from as u64 / TILE) as u32..=((to as u64 - 1) / TILE) as u32 {
                let (a, b) = self.span(tile);
                let (pa, pb) = (from.max(a), to.min(b));
                let verdict = match decided {
                    Some((t, verdict)) if t == tile => {
                        if verdict == Verdict::Part {
                            push(pa, pb);
                        }
                        continue;
                    }
                    _ if !bit(&state.mapped, tile) => {
                        let forced = bit(&state.forced, tile);
                        if forced || !zeros(bytes(a, b)) {
                            clear_bit(&mut state.forced, tile);
                            set_bit(&mut state.mapped, tile);
                            plan.fresh.push(tile);
                            STATS[if forced { 11 } else { 10 }].fetch_add(1, Ordering::Relaxed);
                            Verdict::Whole
                        } else {
                            STATS[12].fetch_add(1, Ordering::Relaxed);
                            Verdict::Skip
                        }
                    }
                    _ if !two || bit(&state.written, tile) || state.at[tile as usize] == NOWHERE => Verdict::Part,
                    _ if bit(&state.migrate, tile) => {
                        clear_bit(&mut state.migrate, tile);
                        if bit(&state.card, tile) {
                            Verdict::Part
                        } else {
                            plan.moves.push(tile);
                            Verdict::Whole
                        }
                    }
                    _ if unmapping() && zeros(bytes(pa, pb)) && zeros(bytes(a, b)) => {
                        clear_bit(&mut state.mapped, tile);
                        let was = std::mem::replace(&mut state.at[tile as usize], NOWHERE);
                        let card = bit(&state.card, tile);
                        clear_bit(&mut state.card, tile);
                        let freed = bit(&state.freed, tile);
                        clear_bit(&mut state.freed, tile);
                        plan.unmap.push((tile, was, card));
                        STATS[if freed { 15 } else { 14 }].fetch_add(1, Ordering::Relaxed);
                        unmapped += 1;
                        Verdict::Skip
                    }
                    _ => Verdict::Part,
                };
                match verdict {
                    Verdict::Part => push(pa, pb),
                    Verdict::Whole => push(a, b),
                    Verdict::Skip => {}
                }
                decided = Some((tile, verdict));
            }
        }
        self.given.fetch_add(plan.fresh.len() as u32, Ordering::Relaxed);
        self.given.fetch_sub(unmapped, Ordering::Relaxed);
        (out, plan)
    }

    /// Mode 2: the title frees (or decommits) offsets `[from, to)` of the
    /// copy. Of the tiles wholly inside, those with memory that the card was
    /// never declared to write are returned as offsets: the caller makes the
    /// CPU's side zeros there and marks them changed, and the next take
    /// ([`Paged::admit`]) finds them zeros and unmaps them in the order of the
    /// queue.
    pub(crate) fn freed(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let to = to.min(self.size as usize);
        // The tiles wholly inside (the last, short tile counts when `to` is the end).
        let first = (from as u64).div_ceil(TILE) as u32;
        let end = if to == self.size as usize { self.tiles } else { (to as u64 / TILE) as u32 };
        let mut out: Vec<(usize, usize)> = Vec::new();
        if first >= end {
            return out;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for tile in first..end {
            if !bit(&state.mapped, tile) || bit(&state.written, tile) || state.at[tile as usize] == NOWHERE {
                continue;
            }
            set_bit(&mut state.freed, tile);
            let (a, b) = self.span(tile);
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// Mode 2: up to `most` tiles whose memory is in the PC's and that the
    /// card was never declared to write are to move to the card at their next
    /// send. Returned as offsets: the caller marks them changed, so the next
    /// take carries them whole ([`Paged::admit`]). Returns the tiles asked.
    pub(crate) fn want_card(&self, most: u32) -> (Vec<(usize, usize)>, u32) {
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut asked = 0u32;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for tile in 0..self.tiles {
            if asked >= most {
                break;
            }
            if state.at[tile as usize] == NOWHERE || bit(&state.card, tile) || bit(&state.written, tile) || bit(&state.migrate, tile) {
                continue;
            }
            set_bit(&mut state.migrate, tile);
            asked += 1;
            let (a, b) = self.span(tile);
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        (out, asked)
    }

    /// Does what a take decided ([`Paged::admit`]) to `buffer`'s tiles, on
    /// `queue`: ahead of what is sent to the queue after this call. Unmapped
    /// and moved tiles' old memory goes back to the pool once the
    /// submissions in the air have finished. `false` if no memory could be
    /// had for fresh tiles. The caller must stop before a submission uses
    /// those mappings.
    pub(crate) fn map(&self, queue: &ID3D12CommandQueue, device: &ID3D12Device, buffer: &ID3D12Resource, plan: &Plan) -> bool {
        if self.zero_pending.swap(false, Ordering::AcqRel) {
            self.zero_mappings(queue, buffer, &[D3D12_TILED_RESOURCE_COORDINATE::default()],
                &[D3D12_TILE_REGION_SIZE { NumTiles: self.tiles, ..Default::default() }]);
        }
        if !plan.direct.is_empty() {
            self.map_direct(queue, buffer, &plan.direct);
        }
        // Mode 4: after the tiles above (a tile given memory and made hot in one take ends on
        // the card), and ahead of the send's list, which fills the tiles moved to the card.
        if !plan.hot_out.is_empty() {
            let back: Vec<(u32, u32)> = plan.hot_out.iter().map(|&(tile, _, pc)| (tile, pc)).collect();
            Self::map_pairs(queue, buffer, &back);
            retire(Leaving { tiles: plan.hot_out.iter().map(|&(_, card, _)| (unpack(card).0, unpack(card).1, true)).collect(), class: self.class });
        }
        if !plan.hot_in.is_empty() {
            Self::map_pairs(queue, buffer, &plan.hot_in);
        }
        if !plan.unmap.is_empty() {
            self.unmap(queue, buffer, &plan.unmap);
        }
        let fresh = self.map_fresh(queue, device, buffer, &plan.fresh);
        if !plan.moves.is_empty() {
            self.move_to_card(queue, device, buffer, &plan.moves);
        }
        fresh
    }

    pub(crate) fn needs_zero_mapping(&self) -> bool {
        self.zero_pending.load(Ordering::Acquire)
    }

    /// The named regions read zeros. Only the native tiled-resource test
    /// path uses NULL here. Shadow writes promote their tiles before this
    /// buffer is accessed, including writes to a previously zero span.
    fn zero_mappings(&self, queue: &ID3D12CommandQueue, buffer: &ID3D12Resource,
        coordinates: &[D3D12_TILED_RESOURCE_COORDINATE], sizes: &[D3D12_TILE_REGION_SIZE]) {
        let heap = self.zero.map(|zero| &zero.heap);
        let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE } else { D3D12_TILE_RANGE_FLAG_NULL };
        let began = std::time::Instant::now();
        // SAFETY: the live buffer owns the regions. A single range with no
        // explicit count covers all regions and names tile 0 in the zero heap.
        unsafe {
            queue.UpdateTileMappings(
                buffer,
                coordinates.len() as u32,
                Some(coordinates.as_ptr()),
                Some(sizes.as_ptr()),
                heap,
                1,
                Some(&flag),
                Some(&0),
                None,
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        STATS[6].fetch_add(1, Ordering::Relaxed);
        STATS[7].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::host::tiles_mapped_on(queue);
    }

    /// [`Paged::map`]'s unmapping.
    fn unmap(&self, queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, unmap: &[(u32, u32, bool)]) {
        let mut tiles: Vec<u32> = unmap.iter().map(|u| u.0).collect();
        tiles.sort_unstable();
        let (coordinates, sizes) = regions(&tiles);
        self.zero_mappings(queue, buffer, &coordinates, &sizes);
        retire(Leaving { tiles: unmap.iter().map(|&(_, at, card)| (unpack(at).0, unpack(at).1, card)).collect(), class: self.class });
    }

    /// Maps the buffer's `tiles` (sorted) onto `runs` in order: a call for
    /// each heap, with the regions of the buffer that fall on it. Notes each
    /// tile's place.
    fn map_onto(&self, queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, tiles: &[u32], runs: &[Run]) {
        let mut at = 0usize;
        let mut i = 0;
        while i < runs.len() {
            let heap = &runs[i].heap;
            let mut starts: Vec<u32> = Vec::new();
            let mut counts: Vec<u32> = Vec::new();
            let mut total = 0usize;
            while i < runs.len() && runs[i].heap.as_raw() == heap.as_raw() {
                starts.push(runs[i].first);
                counts.push(runs[i].tiles);
                total += runs[i].tiles as usize;
                i += 1;
            }
            let (coordinates, sizes) = regions(&tiles[at..at + total]);
            at += total;
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; starts.len()];
            let began = std::time::Instant::now();
            // SAFETY: a live reserved buffer and a live heap of ours; the
            // regions' tiles and the ranges' tiles both add up to `total`,
            // and the arrays live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    coordinates.len() as u32,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap,
                    starts.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            STATS[6].fetch_add(1, Ordering::Relaxed);
            STATS[7].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            crate::host::tiles_mapped_on(queue);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = tiles.iter();
        for run in runs {
            for k in 0..run.tiles {
                let Some(&tile) = next.next() else {
                    break;
                };
                state.at[tile as usize] = pack(run.place, run.first + k);
                if run.card {
                    set_bit(&mut state.card, tile);
                } else {
                    clear_bit(&mut state.card, tile);
                }
                count_tile(self.class, run.card, true);
            }
        }
    }

    /// [`Paged::map`]'s fresh tiles.
    fn map_fresh(&self, queue: &ID3D12CommandQueue, device: &ID3D12Device, buffer: &ID3D12Resource, tiles: &[u32]) -> bool {
        if tiles.is_empty() {
            return true;
        }
        let Ok(count) = u32::try_from(tiles.len()) else { return false };
        let runs = take(device, count, &card_room, true).or_else(|| {
            let reclaimed = crate::host::reclaim_for_paged_tiles()?;
            let runs = take(device, count, &card_room, true);
            tracing::info!(tiles = count, required_bytes = u64::from(count) * TILE,
                reclaimed_bytes = reclaimed, succeeded = runs.is_some(), "retried required paged tiles");
            runs
        });
        let Some(runs) = runs else {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::error!(tiles = tiles.len(), "page buffers: no backing for required fresh tiles");
            }
            return false;
        };
        let mut tiles: Vec<u32> = tiles.to_vec();
        tiles.sort_unstable();
        self.map_onto(queue, buffer, &tiles, &runs);
        true
    }

    /// [`Paged::map`]'s moves: of `tiles`, those still in the PC's memory and
    /// never declared written get tiles on the card, as many as there are;
    /// the send behind carries them whole.
    fn move_to_card(&self, queue: &ID3D12CommandQueue, device: &ID3D12Device, buffer: &ID3D12Resource, tiles: &[u32]) {
        let mut tiles: Vec<u32> = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            tiles
                .iter()
                .copied()
                .filter(|&t| bit(&state.mapped, t) && state.at[t as usize] != NOWHERE && !bit(&state.card, t) && !bit(&state.written, t))
                .collect()
        };
        tiles.sort_unstable();
        tiles.dedup();
        if tiles.is_empty() {
            return;
        }
        let Some(runs) = take_from(device, tiles.len() as u32, &card_room, false, Where::CardOnly) else {
            STATS[17].fetch_add(tiles.len() as u64, Ordering::Relaxed);
            return;
        };
        let got: u32 = runs.iter().map(|r| r.tiles).sum();
        STATS[17].fetch_add((tiles.len() as u32 - got) as u64, Ordering::Relaxed);
        tiles.truncate(got as usize);
        let old: Vec<(usize, u32, bool)> = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            tiles.iter().map(|&t| (unpack(state.at[t as usize]).0, unpack(state.at[t as usize]).1, false)).collect()
        };
        self.map_onto(queue, buffer, &tiles, &runs);
        STATS[16].fetch_add(tiles.len() as u64, Ordering::Relaxed);
        retire(Leaving { tiles: old, class: self.class });
    }

    /// Mode 3: whether the CPU writes this buffer's tiles straight in (one side).
    pub(crate) fn is_direct(&self) -> bool {
        self.direct.load(Ordering::Acquire)
    }

    /// Mode 3: the buffer's offsets `[from, to)`, whose bytes are title memory at `title + from`
    /// (`title`: the title address of offset 0), go straight into the buffer's tiles, through the
    /// CPU's mapping of their heaps. A tile with memory takes the range as it is. A tile without
    /// memory whose bytes in the range are all zeros is left without (it reads zeros); any other
    /// gets a tile of a heap in the PC's memory the CPU sees, the whole tile written from title
    /// memory (what the tile held before is its last owner's), and its mapping waits for the next
    /// submission's sends ([`Paged::take_pending`]): a list that reads the buffer is submitted
    /// after them. `None` if the buffer is not written this way (any more): the caller does what
    /// it did before. Else the tiles given memory. Failure reports the number of tiles requested.
    pub(crate) fn write_direct(&self, device: &ID3D12Device, from: usize, to: usize, title: usize) -> Result<Option<u32>, usize> {
        self.write_direct_with(from, to, title, |count| take_from(device, count, &|| false, false, Where::Direct))
    }

    fn write_direct_with(&self, from: usize, to: usize, title: usize, allocate: impl FnOnce(u32) -> Option<Vec<Run>>) -> Result<Option<u32>, usize> {
        thread_local! {
            /// Title bytes of a tile without memory, as read.
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let _gate = self.gate.read().unwrap_or_else(|e| e.into_inner());
        if !self.direct.load(Ordering::Acquire) {
            return Ok(None);
        }
        let to = to.min(self.size as usize);
        if from >= to {
            return Ok(Some(0));
        }
        let (first, last) = ((from as u64 / TILE) as u32, ((to as u64 - 1) / TILE) as u32);
        // (where the CPU writes, title memory, bytes)
        let mut copies: Vec<(usize, usize, usize)> = Vec::new();
        let mut holes: Vec<u32> = Vec::new();
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for tile in first..=last {
                let (a, b) = self.span(tile);
                let (pa, pb) = (from.max(a), to.min(b));
                match state.cpu.get(tile as usize).copied().unwrap_or(0) {
                    0 => holes.push(tile),
                    cpu => copies.push((cpu + (pa - a), title + pa, pb - pa)),
                }
            }
        }
        let mut given = 0u32;
        if !holes.is_empty() {
            // Of the tiles without memory, those whose bytes in the range are not all zeros.
            let want: Vec<u32> = SCRATCH.with_borrow_mut(|scratch| {
                holes
                    .iter()
                    .copied()
                    .filter(|&tile| {
                        let (a, b) = self.span(tile);
                        let (pa, pb) = (from.max(a), to.min(b));
                        scratch.resize(pb - pa, 0);
                        // (Pages that are not there read as zeros.)
                        crate::host::copy_mapped(scratch.as_mut_ptr(), (title + pa) as *const u8, pb - pa, false);
                        !zeros(scratch)
                    })
                    .collect()
            });
            if !want.is_empty() {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                // (Another refresh of the same tile may have given it memory meanwhile.)
                let mut need: Vec<u32> = Vec::with_capacity(want.len());
                for tile in want {
                    match state.cpu[tile as usize] {
                        0 => need.push(tile),
                        cpu => {
                            let (a, b) = self.span(tile);
                            let (pa, pb) = (from.max(a), to.min(b));
                            copies.push((cpu + (pa - a), title + pa, pb - pa));
                        }
                    }
                }
                if !need.is_empty() {
                    match allocate(need.len() as u32) {
                        Some(runs) => {
                            let mut next = need.iter();
                            for run in &runs {
                                for k in 0..run.tiles {
                                    let Some(&tile) = next.next() else {
                                        break;
                                    };
                                    let (a, b) = self.span(tile);
                                    let cpu = run.cpu + (run.first + k) as usize * TILE as usize;
                                    state.at[tile as usize] = pack(run.place, run.first + k);
                                    state.cpu[tile as usize] = cpu;
                                    set_bit(&mut state.mapped, tile);
                                    clear_bit(&mut state.card, tile);
                                    state.pending.push(tile);
                                    count_tile(self.class, false, true);
                                    // The whole tile, from title memory.
                                    copies.push((cpu, title + a, b - a));
                                    given += 1;
                                }
                            }
                        }
                        None => return Err(need.len()),
                    }
                }
            }
        }
        let mut bytes = 0u64;
        for (dst, src, n) in copies {
            crate::host::copy_mapped(dst as *mut u8, src as *const u8, n, false);
            bytes += n as u64;
        }
        if !self.wrote.is_empty() {
            // Mode 4: what the CPU wrote, for the choice of hot tiles; and of hot tiles, the
            // offsets to send (noted after the bytes are in: a take that runs before this sends
            // the whole tile or these bytes, and one that runs after sends them now).
            for tile in first..=last {
                let (a, b) = self.span(tile);
                let n = (to.min(b) - from.max(a)) as u32;
                let _ = self.wrote[tile as usize].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |w| Some(w.saturating_add(n)));
            }
            if self.hot_count.load(Ordering::Acquire) > 0 {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let mut any = false;
                for tile in first..=last {
                    if state.hot.get(tile as usize).is_some_and(|&h| h != NOWHERE) {
                        let (a, b) = self.span(tile);
                        let (pa, pb) = (from.max(a), to.min(b));
                        match state.hot_dirty.last_mut() {
                            Some(last) if last.1 == pa => last.1 = pb,
                            _ => state.hot_dirty.push((pa, pb)),
                        }
                        any = true;
                    }
                }
                if any {
                    self.hot_work.store(true, Ordering::Release);
                }
            }
        }
        if given != 0 {
            self.given.fetch_add(given, Ordering::Relaxed);
            STATS[20].fetch_add(u64::from(given), Ordering::Relaxed);
        }
        STATS[21].fetch_add(bytes, Ordering::Relaxed);
        Ok(Some(given))
    }

    /// Mode 3: the tiles [`Paged::write_direct`] gave memory whose mapping is not on the queue
    /// yet (sorted), for the plan of the next send ([`Plan::direct`]); none are left behind.
    pub(crate) fn take_pending(&self) -> Vec<u32> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut tiles = std::mem::take(&mut state.pending);
        drop(state);
        tiles.sort_unstable();
        tiles.dedup();
        tiles
    }

    /// Mode 3: the buffer is written straight in no more (a shader write was declared for it):
    /// from now on it is a copy with two sides whose tiles get memory as in mode 1. Waits for
    /// writes straight in that are under way. Whether it was written so until now.
    pub(crate) fn end_direct(&self) -> bool {
        let _gate = self.gate.write().unwrap_or_else(|e| e.into_inner());
        let was = self.direct.swap(false, Ordering::AcqRel);
        if was {
            STATS[23].fetch_add(1, Ordering::Relaxed);
        }
        was
    }

    /// Mode 3: of offsets `[from, to)` that the title freed, the bytes of tiles with memory: they
    /// keep it (nothing is unmapped while the buffer lives).
    pub(crate) fn freed_kept(&self, from: usize, to: usize) -> u64 {
        let to = to.min(self.size as usize);
        if from >= to {
            return 0;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept = 0u64;
        for tile in (from as u64 / TILE) as u32..=((to as u64 - 1) / TILE) as u32 {
            if state.at[tile as usize] != NOWHERE {
                let (a, b) = self.span(tile);
                kept += (to.min(b) - from.max(a)) as u64;
            }
        }
        kept
    }

    /// Bytes `ranges` went up by a send: counted for the windows' line.
    pub(crate) fn sent(&self, ranges: &[(usize, usize)]) {
        if self.class == Class::Windows as usize {
            STATS[25].fetch_add(ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>(), Ordering::Relaxed);
        }
    }

    /// Mode 3: maps `tiles` (sorted) onto the memory [`Paged::write_direct`] chose for them, on
    /// `queue` ([`Paged::map_pairs`]).
    fn map_direct(&self, queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, tiles: &[u32]) {
        let pairs: Vec<(u32, u32)> = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            tiles.iter().map(|&tile| (tile, state.at[tile as usize])).collect()
        };
        let mapped = Self::map_pairs(queue, buffer, &pairs);
        STATS[22].fetch_add(mapped, Ordering::Relaxed);
    }

    /// Maps each buffer tile of `pairs` (sorted by tile) onto the pool's tile given with it
    /// ([`pack`]; [`NOWHERE`] ones are passed over), on `queue`: one call per heap, with the runs
    /// of tiles that follow each other in the buffer and in the heap as one region each. Returns
    /// the tiles mapped.
    fn map_pairs(queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, pairs: &[(u32, u32)]) -> u64 {
        // (heap's place, buffer's first tile, heap's first tile, tiles)
        let mut runs: Vec<(usize, u32, u32, u32)> = Vec::new();
        for &(tile, at) in pairs {
            if at == NOWHERE {
                continue;
            }
            let (place, in_heap) = unpack(at);
            match runs.last_mut() {
                Some(last) if last.0 == place && last.1 + last.3 == tile && last.2 + last.3 == in_heap => last.3 += 1,
                _ => runs.push((place, tile, in_heap, 1)),
            }
        }
        if runs.is_empty() {
            return 0;
        }
        let mut mapped = 0u64;
        runs.sort_by_key(|r| r.0);
        let heaps: Vec<(usize, ID3D12Heap)> = {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let mut places: Vec<usize> = runs.iter().map(|r| r.0).collect();
            places.dedup();
            places.into_iter().filter_map(|p| pool.get(p).and_then(Option::as_ref).map(|h| (p, h.heap.clone()))).collect()
        };
        for (place, heap) in &heaps {
            let mine: Vec<&(usize, u32, u32, u32)> = runs.iter().filter(|r| r.0 == *place).collect();
            let coordinates: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                mine.iter().map(|r| D3D12_TILED_RESOURCE_COORDINATE { X: r.1, Y: 0, Z: 0, Subresource: 0 }).collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> = mine.iter().map(|r| D3D12_TILE_REGION_SIZE { NumTiles: r.3, ..Default::default() }).collect();
            let starts: Vec<u32> = mine.iter().map(|r| r.2).collect();
            let counts: Vec<u32> = mine.iter().map(|r| r.3).collect();
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; mine.len()];
            let began = std::time::Instant::now();
            // SAFETY: a live reserved buffer and a live heap of the pool (the buffer holds the
            // tiles, so the heap stays); regions and ranges are the same runs, so their tiles add
            // up alike, and the arrays live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    coordinates.len() as u32,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap,
                    starts.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            STATS[6].fetch_add(1, Ordering::Relaxed);
            STATS[7].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            mapped += counts.iter().map(|&c| u64::from(c)).sum::<u64>();
            crate::host::tiles_mapped_on(queue);
        }
        mapped
    }

    /// Mode 4: the buffer's tiles `tiles` are to be hot (on tiles on the card) from the next take.
    pub(crate) fn want_hot(&self, tiles: &[u32]) {
        if tiles.is_empty() {
            return;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).want_in.extend_from_slice(tiles);
        self.hot_work.store(true, Ordering::Release);
    }

    /// Mode 4: the buffer's hot tiles `tiles` go back to their tiles in the PC's memory at the next take.
    pub(crate) fn want_cold(&self, tiles: &[u32]) {
        if tiles.is_empty() {
            return;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).want_out.extend_from_slice(tiles);
        self.hot_work.store(true, Ordering::Release);
    }

    /// Mode 4: whether the next take has something to do for hot tiles ([`Paged::take_hot`]).
    pub(crate) fn hot_work(&self) -> bool {
        self.hot_work.load(Ordering::Acquire)
    }

    /// Mode 4: the tiles hot now.
    #[cfg(test)]
    pub(crate) fn hot_tiles(&self) -> u32 {
        self.hot_count.load(Ordering::Acquire)
    }

    /// Where shaders read each tile now: 0 no memory (zeros), 1 the PC's memory, 2 the card.
    pub(crate) fn places(&self) -> Vec<u8> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (0..self.tiles)
            .map(|t| {
                let i = t as usize;
                if state.hot.get(i).is_some_and(|&h| h != NOWHERE) || (state.at[i] != NOWHERE && bit(&state.card, t)) {
                    2
                } else if state.at[i] != NOWHERE {
                    1
                } else {
                    0
                }
            })
            .collect()
    }

    /// Mode 4, a buffer written straight into: per tile, whether it has memory the CPU writes
    /// and whether it is hot. `None` for other buffers.
    pub(crate) fn hot_view(&self) -> Option<Vec<(bool, bool)>> {
        if self.wrote.is_empty() || !self.is_direct() {
            return None;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.hot.is_empty() {
            return None;
        }
        Some((0..self.tiles as usize).map(|t| (state.cpu[t] != 0, state.hot[t] != NOWHERE)).collect())
    }

    /// Mode 4: the bytes the CPU wrote into tile `tile` since the last call (taken).
    pub(crate) fn take_wrote(&self, tile: u32) -> u32 {
        self.wrote.get(tile as usize).map_or(0, |w| w.swap(0, Ordering::Relaxed))
    }

    /// Mode 4: what `crate::hotpages` keeps of tile `tile` (bytes read and written a frame).
    pub(crate) fn heat(&self, tile: u32) -> Option<&[AtomicU32; 2]> {
        self.heat.get(tile as usize)
    }

    /// Mode 4, the tests: where the CPU writes tile `tile` (0: no memory).
    #[cfg(test)]
    pub(crate) fn cpu_of(&self, tile: u32) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).cpu.get(tile as usize).copied().unwrap_or(0)
    }

    /// Mode 4, at a take (`crate::shadow` `card_dirty`, in the order of the queue): the moves
    /// asked for ([`Paged::want_hot`], [`Paged::want_cold`]) and the sends of what the CPU wrote
    /// into hot tiles go into `plan`. A tile moved to the card gets a tile of the pool's heaps
    /// there (as many as there is room for, `crate::hotpages::heap_room`), is mapped onto it ahead
    /// of the send's list ([`Paged::map`]) and filled whole by that list from its tile in the PC's
    /// memory, which stays the CPU's side: the CPU goes on writing there, and what it writes is
    /// sent at the next take. A tile moved back is mapped onto that tile again (its bytes are
    /// the CPU's latest); its tile on the card is retired. Nothing once the buffer left the
    /// direct way (a shader write): its tiles then stay where they are.
    pub(crate) fn take_hot(&self, device: &ID3D12Device, plan: &mut Plan) {
        if !self.hot_work.swap(false, Ordering::AcqRel) {
            return;
        }
        // (Held through the take: `end_direct` waits for it, so its whole send comes after these.)
        let _gate = self.gate.read().unwrap_or_else(|e| e.into_inner());
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut want_out = std::mem::take(&mut state.want_out);
        let want_in = std::mem::take(&mut state.want_in);
        let dirty = std::mem::take(&mut state.hot_dirty);
        if !self.is_direct() || state.hot.is_empty() {
            return;
        }
        let placed = |at: u32| -> Option<ID3D12Resource> {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            pool.get(unpack(at).0).and_then(Option::as_ref).and_then(|h| h._placed.clone())
        };
        // Back to the PC's memory.
        want_out.sort_unstable();
        want_out.dedup();
        for tile in want_out {
            let t = tile as usize;
            if t < state.hot.len() && state.hot[t] != NOWHERE {
                plan.hot_out.push((tile, state.hot[t], state.at[t]));
                state.hot[t] = NOWHERE;
                self.hot_count.fetch_sub(1, Ordering::AcqRel);
                HOT[0].fetch_sub(1, Ordering::Relaxed);
                HOT[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        // To the card.
        let mut want: Vec<u32> = want_in
            .into_iter()
            .filter(|&t| {
                let t = t as usize;
                t < state.hot.len() && state.hot[t] == NOWHERE && state.cpu[t] != 0 && state.at[t] != NOWHERE
            })
            .collect();
        want.sort_unstable();
        want.dedup();
        want.retain(|t| !plan.hot_out.iter().any(|o| o.0 == *t));
        let mut fresh: Vec<u32> = Vec::new();
        if !want.is_empty() {
            let runs = take_from(device, want.len() as u32, &crate::hotpages::heap_room, false, Where::CardOnly).unwrap_or_default();
            let mut next = want.iter();
            for run in &runs {
                for k in 0..run.tiles {
                    let Some(&tile) = next.next() else {
                        break;
                    };
                    let t = tile as usize;
                    let card = pack(run.place, run.first + k);
                    let Some(src) = placed(state.at[t]) else {
                        // (Never: a tile the CPU writes is in a heap it sees.)
                        give_back(&[(run.place, run.first + k, 1)]);
                        continue;
                    };
                    state.hot[t] = card;
                    count_tile(self.class, true, true);
                    self.hot_count.fetch_add(1, Ordering::AcqRel);
                    HOT[0].fetch_add(1, Ordering::Relaxed);
                    HOT[1].fetch_add(1, Ordering::Relaxed);
                    plan.hot_in.push((tile, card));
                    let (a, b) = self.span(tile);
                    plan.hot_copies.push(HotCopy { dst: a as u64, src, src_offset: u64::from(unpack(state.at[t]).1) * TILE, len: (b - a) as u64 });
                    HOT[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                    fresh.push(tile);
                }
            }
            HOT[5].fetch_add((want.len() - fresh.len()) as u64, Ordering::Relaxed);
        }
        // What the CPU wrote into hot tiles: per tile, one copy from the lowest offset written to
        // the highest (tiles filled whole above need none).
        let mut spans: Vec<(u32, usize, usize)> = Vec::new();
        for (from, to) in dirty {
            let to = to.min(self.size as usize);
            if from >= to {
                continue;
            }
            for tile in (from as u64 / TILE) as u32..=((to as u64 - 1) / TILE) as u32 {
                if state.hot.get(tile as usize).is_none_or(|&h| h == NOWHERE) || fresh.contains(&tile) {
                    continue;
                }
                let (a, b) = self.span(tile);
                let (pa, pb) = (from.max(a), to.min(b));
                match spans.iter_mut().rev().find(|s| s.0 == tile) {
                    Some(s) => {
                        s.1 = s.1.min(pa);
                        s.2 = s.2.max(pb);
                    }
                    None => spans.push((tile, pa, pb)),
                }
            }
        }
        for (tile, pa, pb) in spans {
            let t = tile as usize;
            let Some(src) = placed(state.at[t]) else {
                continue;
            };
            let a = (u64::from(tile) * TILE) as usize;
            plan.hot_copies.push(HotCopy {
                dst: pa as u64,
                src,
                src_offset: u64::from(unpack(state.at[t]).1) * TILE + (pa - a) as u64,
                len: (pb - pa) as u64,
            });
            HOT[3].fetch_add((pb - pa) as u64, Ordering::Relaxed);
        }
        HOT[6].fetch_add(plan.hot_copies.len() as u64, Ordering::Relaxed);
    }
}

/// The buffer's tiles `tiles` (sorted) as regions of tiles in a row.
fn regions(tiles: &[u32]) -> (Vec<D3D12_TILED_RESOURCE_COORDINATE>, Vec<D3D12_TILE_REGION_SIZE>) {
    let mut coordinates: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
    let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
    for &tile in tiles {
        match (coordinates.last(), sizes.last_mut()) {
            (Some(c), Some(s)) if c.X + s.NumTiles == tile => s.NumTiles += 1,
            _ => {
                coordinates.push(D3D12_TILED_RESOURCE_COORDINATE { X: tile, Y: 0, Z: 0, Subresource: 0 });
                sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() });
            }
        }
    }
    (coordinates, sizes)
}

impl Drop for Paged {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut back = Vec::new();
        // Mode 4: hot tiles' tiles on the card (their tiles in the PC's memory are in `at`).
        for &hot in &state.hot {
            if hot != NOWHERE {
                count_tile(self.class, true, false);
                back.push((unpack(hot).0, unpack(hot).1, 1));
                HOT[0].fetch_sub(1, Ordering::Relaxed);
                HOT[7].fetch_add(1, Ordering::Relaxed);
            }
        }
        for (tile, &at) in state.at.iter().enumerate() {
            if at == NOWHERE {
                continue;
            }
            count_tile(self.class, bit(&state.card, tile as u32), false);
            let (place, first) = unpack(at);
            back.push((place, first, 1));
        }
        give_back(&back);
        STATS[0].fetch_sub(1, Ordering::Relaxed);
        STATS[1].fetch_sub(self.size, Ordering::Relaxed);
        BY_CLASS[self.class][0].fetch_sub(1, Ordering::Relaxed);
        BY_CLASS[self.class][1].fetch_sub(self.size, Ordering::Relaxed);
    }
}

/// The object a buffer made here holds, and lets go of when the card lets
/// go of the buffer: the tiles go back to the pool then, not while a list
/// in the air still reads through them.
pub(crate) mod held {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::{GUID, HRESULT, IUnknown, Interface};

    const KEY: GUID = GUID::from_u128(0x5d1c9b3e_70a4_4c62_9f1e_b8a2d4c6e013);

    #[repr(C)]
    struct Notice {
        methods: &'static [*const (); 3],
        references: AtomicU32,
        _lease: Box<dyn Send + Sync>,
    }

    struct Methods([*const (); 3]);
    // SAFETY: function addresses only.
    unsafe impl Sync for Methods {}
    static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: COM's arguments.
        unsafe {
            if out.is_null() {
                return HRESULT(0x8000_4003_u32 as i32);
            }
            if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
                add_ref(this);
                *out = this;
                return HRESULT(0);
            }
            *out = std::ptr::null_mut();
        }
        HRESULT(0x8000_4002_u32 as i32)
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: one of ours, alive while a reference to it is.
        unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: as above; the last reference frees the box it was made as.
        unsafe {
            let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
            if left == 0 {
                drop(Box::from_raw(this.cast::<Notice>()));
            }
            left
        }
    }

    /// The native resource owns the lease through every COM reference,
    /// including descriptor slots and recorded command lists.
    pub(crate) fn hang(buffer: &ID3D12Resource, lease: impl Send + Sync + 'static) -> windows::core::Result<()> {
        let notice = Box::into_raw(Box::new(Notice {
            methods: &NOTICE.0, references: AtomicU32::new(1), _lease: Box::new(lease),
        }));
        // SAFETY: a COM object of ours with one reference, which this drops
        // at the end; the buffer takes its own.
        unsafe {
            let notice = IUnknown::from_raw(notice.cast());
            buffer.SetPrivateDataInterface(&KEY, &notice)
        }
    }
}

/// A reserved buffer of `size` bytes that shaders may write, without
/// memory, and what follows its tiles (the tests).
#[cfg(test)]
pub(crate) fn make_on(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, Arc<Paged>)> {
    make_reserved(device, size, Class::Refused, None)
}

/// [`make_on`] for a buffer of class `class`.
pub(crate) fn make_as(device: &ID3D12Device, size: u64, class: Class) -> Option<(ID3D12Resource, Arc<Paged>)> {
    make_reserved(device, size, class, Some(zero_tile(device)?))
}

fn make_reserved(device: &ID3D12Device, size: u64, class: Class, zero: Option<&'static ZeroTile>)
    -> Option<(ID3D12Resource, Arc<Paged>)>
{
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the out pointer is ours.
    if let Err(e) = unsafe { device.CreateReservedResource(&raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
        tracing::warn!(error = %e, size, "page buffers: no reserved buffer");
        return None;
    }
    let buffer = buffer?;
    let mut paged = Paged::new(size, class);
    paged.zero = zero;
    *paged.zero_pending.get_mut() = zero.is_some();
    let paged = Arc::new(paged);
    STATS[8].fetch_add(1, Ordering::Relaxed);
    held::hang(&buffer, paged.clone()).ok()?;
    Some((buffer, paged))
}

/// The buffers made by [`make`] that no copy has claimed yet, by the
/// buffer's address.
static MADE: Mutex<Vec<(usize, Arc<Paged>)>> = Mutex::new(Vec::new());

/// The side for shaders of a copy of `size` bytes of class `class`, if it is
/// to be made this way: the switch is on, the size is from [`floor`] on, and
/// a tile can be had now (so that a card and a PC that are both full leave
/// the copy to the path of before). In mode 1 only copies the card refused
/// are asked for (`crate::shadow` `card_for`); mode 2 asks for the others.
pub(crate) fn make(size: u64, class: Class) -> Option<ID3D12Resource> {
    if !on() || size < floor() || (class != Class::Refused && !two()) {
        return None;
    }
    let host = crate::host::host()?;
    // One tile, taken and given back: is there memory at all.
    let Some(probe) = take(&host.device, 1, &card_room, false) else {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    give_back(&probe.iter().map(|r| (r.place, r.first, r.tiles)).collect::<Vec<_>>());
    let Some((buffer, paged)) = make_as(&host.device, size, class) else {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    MADE.lock().unwrap_or_else(|e| e.into_inner()).push((buffer.as_raw() as usize, paged));
    Some(buffer)
}

/// Mode 3: the side for shaders of a window of `size` bytes that would otherwise be one buffer in
/// the PC's memory: a reserved buffer whose tiles the CPU writes straight into
/// ([`Paged::write_direct`]), if the switch is on, the size is from [`floor`] on, and a tile of a
/// heap the CPU sees can be had now. Claimed as [`make`]'s are ([`claim`]).
pub(crate) fn make_direct(size: u64) -> Option<ID3D12Resource> {
    if !three() || size < floor() {
        return None;
    }
    let host = crate::host::host()?;
    let (buffer, paged) = make_direct_on(&host.device, size)?;
    MADE.lock().unwrap_or_else(|e| e.into_inner()).push((buffer.as_raw() as usize, paged));
    Some(buffer)
}

/// [`make_direct`] on `device`, whatever the switch (the tests).
pub(crate) fn make_direct_on(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, Arc<Paged>)> {
    // One tile, taken and given back: is there memory the CPU sees at all.
    let Some(probe) = take_from(device, 1, &|| false, false, Where::Direct) else {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    give_back(&probe.iter().map(|r| (r.place, r.first, r.tiles)).collect::<Vec<_>>());
    let Some((buffer, paged)) = make_as(device, size, Class::Windows) else {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    {
        let mut state = paged.state.lock().unwrap_or_else(|e| e.into_inner());
        state.cpu = vec![0; paged.tiles as usize];
        if !paged.wrote.is_empty() {
            state.hot = vec![NOWHERE; paged.tiles as usize];
        }
    }
    paged.direct.store(true, Ordering::Release);
    Some((buffer, paged))
}

/// What [`make`] made beside `buffer`, once: for the copy that holds it.
pub(crate) fn claim(buffer: &ID3D12Resource) -> Option<Arc<Paged>> {
    if !on() {
        return None;
    }
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let at = made.iter().position(|(raw, _)| *raw == buffer.as_raw() as usize)?;
    Some(made.swap_remove(at).1)
}

/// `buffer`, made by [`make`], is let go before any copy claimed it.
pub(crate) fn unmade(buffer: &ID3D12Resource) {
    let _ = claim(buffer);
}

/// A copy's CPU mirror left `bytes` of its 4 KiB pages untouched because
/// they stayed zeros (mode 2's sparse mirror, `crate::shadow` `Shadow::copy`).
pub(crate) fn mirror_spared(bytes: u64) {
    STATS[19].fetch_add(bytes, Ordering::Relaxed);
}

/// The lines of the report (`crate::shadow` `page_report`): the buffers,
/// what they would take whole, and what their tiles take; in mode 2 a
/// second line by class.
pub(crate) fn line() -> String {
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let mut out = format!(
        "page buffers: {} alive ({} made, {} left to the path of before), whole {} MB; tiles with memory {} MB on the card + {} MB in the PC's memory; \
         pool heaps {} MB on the card (at most {} MB) + {} MB in the PC's memory; tiles given for sent bytes {}, for declared card writes {}, \
         zero tiles left empty at a send {}, past the limits {}; UpdateTileMappings {} calls, {} us",
        s[0],
        s[8],
        s[9],
        s[1] >> 20,
        s[2] >> 20,
        s[3] >> 20,
        s[4] >> 20,
        card_most() >> 20,
        s[5] >> 20,
        s[10],
        s[11],
        s[12],
        s[13],
        s[6],
        s[7]
    );
    if mode() == 2 {
        out.push_str(&format!(
            "; mode 2: tiles unmapped again {} (zeros again) + {} (title memory freed), moved to the card {} ({} found no room), \
             waiting for the submissions in the air {}; mirror bytes left untouched as zeros {} MB",
            s[14],
            s[15],
            s[16],
            s[17],
            s[18],
            s[19] >> 20
        ));
    }
    if mode() >= 3 {
        out.push_str(&format!(
            "; mode 3: tiles given memory by refreshes written straight in {}, {} MB written straight in, {} tiles mapped for them, \
             windows that left the direct way (a shader write) {}, title memory freed under tiles that keep their memory {} MB",
            s[20],
            s[21] >> 20,
            s[22],
            s[23],
            s[24] >> 20
        ));
    }
    out
}

/// The values of [`STATS`] and the frame at the last [`frame_line`].
static LAST_LINE: Mutex<(u64, [u64; 26])> = Mutex::new((0, [0; 26]));

/// What a run is to show of page buffers, per frame since the last call (at `frame`), and now:
/// the bytes sent up for windows (0 in mode 3: they are written straight in), the bytes written
/// straight in, tiles given memory, `UpdateTileMappings` calls and their time; of windows and of
/// copies the card had no room for, MB whole against MB of tiles in the PC's memory; and the
/// commit saved: those buffers whole (each was a buffer in the PC's memory on the path of before)
/// less the pool's heaps in the PC's memory (what is committed for their tiles now).
pub(crate) fn frame_line(frame: u64) -> String {
    let s: [u64; 26] = std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed));
    let (frames, d) = {
        let mut last = LAST_LINE.lock().unwrap_or_else(|e| e.into_inner());
        let frames = frame.saturating_sub(last.0).max(1) as f64;
        let d: [u64; 26] = std::array::from_fn(|i| s[i].saturating_sub(last.1[i]));
        *last = (frame, s);
        (frames, d)
    };
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let [windows, windows_whole, windows_card, windows_pc] = BY_CLASS[Class::Windows as usize].each_ref().map(|s| s.load(Ordering::Relaxed));
    let [_, refused_whole, refused_card, refused_pc] = BY_CLASS[Class::Refused as usize].each_ref().map(|s| s.load(Ordering::Relaxed));
    let whole_pc = windows_whole + refused_whole;
    let saved = whole_pc as i64 - s[5] as i64;
    format!(
        "page buffers per frame (XORCIST_PAGE_BUFFERS={}, {frames:.0} frames): windows sent up {:.2} MB, written straight into tiles {:.2} MB; \
         tiles given memory {:.1}; UpdateTileMappings {:.1} calls, {:.2} ms. Now: windows {windows} buffers, whole {} MB, tiles in the PC's memory {} MB \
         ({:.0}% of whole) + {} MB on the card; copies the card had no room for whole {} MB, tiles in the PC's memory {} MB + {} MB on the card; \
         the pool's heaps in the PC's memory {} MB: commit saved against those buffers whole {} MB",
        mode(),
        mb(d[25]) / frames,
        mb(d[21]) / frames,
        (d[10] + d[11] + d[20]) as f64 / frames,
        d[6] as f64 / frames,
        d[7] as f64 / frames / 1000.0,
        windows_whole >> 20,
        windows_pc >> 20,
        if windows_whole == 0 { 0.0 } else { 100.0 * windows_pc as f64 / windows_whole as f64 },
        windows_card >> 20,
        refused_whole >> 20,
        refused_pc >> 20,
        refused_card >> 20,
        s[5] >> 20,
        saved / (1 << 20),
    )
}

/// The per-class line of the report (mode 2): of each [`Class`], buffers,
/// whole MB, MB of tiles on the card, MB of tiles in the PC's memory.
pub(crate) fn class_line() -> String {
    let mut parts: Vec<String> = Vec::new();
    for (class, name) in CLASS_NAMES.iter().enumerate() {
        let [n, whole, card, pc] = BY_CLASS[class].each_ref().map(|s| s.load(Ordering::Relaxed));
        parts.push(format!("{name} {n} buffers, whole {} MB, mapped {} MB on the card + {} MB in the PC's memory", whole >> 20, card >> 20, pc >> 20));
    }
    format!("page buffers by class: {}", parts.join("; "))
}

/// The tests on the card: the host, on the card `XORCIST_ADAPTER` names, never on the RTX 5070
/// the game's benchmarks run on, its name said. `None`: not run (it says why).
#[cfg(test)]
pub(crate) fn test_card() -> Option<&'static crate::host::Host> {
    let Some((_, adapter, _)) = xorcist_shader::emit::host::hardware_adapter() else {
        eprintln!("not run: no hardware adapter");
        return None;
    };
    if adapter.contains("5070") || std::env::var_os("XORCIST_ADAPTER").is_none() {
        eprintln!("not run: XORCIST_ADAPTER must name a card other than the RTX 5070 (it is {adapter})");
        return None;
    }
    let host = crate::host::host()?;
    let (name, software) = host.adapter_name().unwrap_or_else(|| ("unknown".into(), true));
    eprintln!("adapter of the host: {name}");
    assert!(!software && !name.contains("5070"), "the host is on {name}, not the card XORCIST_ADAPTER names");
    Some(host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{compile, host, transition};
    use windows::core::s;

    #[test]
    #[ignore = "requires a physical D3D12 adapter; a measurement"]
    fn small_committed_buffers_of_each_heap_type_cost_what_they_ask() {
        let Some(host) = host() else { return };
        let usage = || host.video_memory().map(|[_, used, ..]| used).unwrap_or(0);
        eprintln!("SMALLBUF usage with the host made and nothing else: {} MB", usage() >> 20);
        type Make<'a> = Box<dyn Fn() -> bool + 'a>;
        for size in [256u64, 64 << 10, 256 << 10, 300 << 10, 1 << 20, 4 << 20, 6 << 20] {
            let count = ((256u64 << 20) / size).min(500) as usize;
            let kinds: Vec<(&str, Make)> = vec![
                ("shared", Box::new(move || host.shared_buffer_own(size).map(std::mem::forget).is_some())),
                ("upload", Box::new(move || host.upload_buffer_own(size).map(std::mem::forget).is_some())),
                ("read-back", Box::new(move || host.read_back_buffer(size).map(std::mem::forget).is_some())),
                ("default uav", Box::new(move || host.uav_buffer_now(size).map(std::mem::forget).is_some())),
            ];
            for (name, make) in kinds {
                let base = usage();
                let made = (0..count).filter(|_| make()).count();
                std::thread::sleep(std::time::Duration::from_millis(1500));
                let spent = usage().saturating_sub(base);
                eprintln!("SMALLBUF {name}: {made} buffers of {} KiB ({} MB asked): usage +{} MB ({} KiB each)", size >> 10, (made as u64 * size) >> 20, spent >> 20, (spent / made.max(1) as u64) >> 10);
            }
        }
    }

    #[test]
    #[ignore = "requires a physical D3D12 adapter; a measurement"]
    fn gpu_reads_of_shared_buffers_cost_no_more_video_memory() {
        let Some(host) = host() else { return };
        let usage = || host.video_memory().map(|[_, used, ..]| used).unwrap_or(0);
        let size = 1u64 << 20;
        let count = 256usize;
        let back = host.read_back_buffer(size).expect("read-back memory");
        let base = usage();
        let buffers: Vec<_> = (0..count).filter_map(|_| host.shared_buffer_own(size)).collect();
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let made = usage().saturating_sub(base);
        let list = host.new_list().expect("a list");
        // SAFETY: an open list; live buffers; states put back.
        unsafe {
            for (buffer, _) in &buffers {
                list.list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&back, 0, buffer, 0, size);
                list.list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
        }
        run(host, &list, "reads of shared buffers");
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let read = usage().saturating_sub(base);
        eprintln!("SHAREDREAD {count} shared buffers of 1 MiB: made +{} MB, after a GPU read of each +{} MB", made >> 20, read >> 20);
    }

    #[test]
    #[ignore = "requires a physical D3D12 adapter; a measurement"]
    fn small_heaps_cost_more_video_memory_than_their_size() {
        let Some(host) = host() else { return };
        let usage = || host.video_memory().map(|[_, used, ..]| used).unwrap_or(0);
        for card in [true, false] {
            let base = usage();
            let many: Vec<_> = (0..1000).filter_map(|_| tile_heap(&host.device, card, TILE).ok()).collect();
            std::thread::sleep(std::time::Duration::from_millis(1500));
            let spent = usage().saturating_sub(base);
            eprintln!("PAGEHEAP card={card} 1000 heaps of 64 KiB (64 MB asked): usage +{} MB", spent >> 20);
            drop(many);
            std::thread::sleep(std::time::Duration::from_millis(1500));
            let base = usage();
            let one = tile_heap(&host.device, card, 64 << 20).ok();
            std::thread::sleep(std::time::Duration::from_millis(1500));
            eprintln!("PAGEHEAP card={card} 1 heap of 64 MiB: usage +{} MB", usage().saturating_sub(base) >> 20);
            drop(one);
        }
    }

    #[test]
    fn zeros_sees_every_byte() {
        let mut bytes = vec![0u8; 70_000];
        assert!(zeros(&bytes));
        assert!(zeros(&bytes[3..65_539]));
        for at in [0, 1, 7, 8, 65_535, 69_999] {
            bytes[at] = 1;
            assert!(!zeros(&bytes), "byte {at}");
            bytes[at] = 0;
        }
        assert!(zeros(&[]));
    }

    #[test]
    fn seen_counts_tiles_that_held_something_and_tiles_declared() {
        let t = TILE as usize;
        let size = 3 * t + 100;
        let seen = Seen { size: size as u64, tiles: 4, holds: (0..1).map(|_| AtomicU64::new(0)).collect(), declared: (0..1).map(|_| AtomicU64::new(0)).collect() };
        let mut data = vec![0u8; size];
        // SAFETY: `data` is the copy's size.
        unsafe { seen.sent(&[(0, size)], data.as_ptr()) };
        assert_eq!(seen.bytes(), [0, 0, 0]);
        data[t + 1] = 1;
        data[3 * t + 99] = 1;
        unsafe { seen.sent(&[(5, 10), (t, t + 4), (3 * t + 98, size)], data.as_ptr()) };
        assert_eq!(seen.bytes(), [2 * TILE, 0, 2 * TILE]);
        seen.declared(t + 10, 2 * t + 1);
        assert_eq!(seen.bytes(), [2 * TILE, 2 * TILE, 3 * TILE]);
        seen.declared(0, size + 500);
        assert_eq!(seen.bytes(), [2 * TILE, size as u64, size as u64]);
    }

    /// The rule of [`Paged::admit`] and [`Paged::declare`], without a card.
    #[test]
    fn admit_gives_memory_only_to_tiles_that_hold_something() {
        let t = TILE as usize;
        // Four tiles and a part of a fifth.
        let size = 4 * t + 1000;
        let paged = Paged::new(size as u64, Class::Refused);
        assert_eq!(paged.tiles, 5);
        let mut data = vec![0u8; size];
        let admit = |paged: &Paged, data: &[u8], ranges: &[(usize, usize)]| {
            // SAFETY: `data` is the buffer's size.
            let (out, plan) = unsafe { paged.admit_by(ranges, data.as_ptr(), false) };
            assert!(plan.unmap.is_empty() && plan.moves.is_empty(), "mode 1 never unmaps or moves");
            (out, plan.fresh)
        };
        // All zeros: nothing goes up, nothing gets memory.
        assert_eq!(admit(&paged, &data, &[(0, size)]), (vec![], vec![]));
        // A byte in tile 1: the whole tile goes up, though the range is a few bytes.
        data[t + 5] = 9;
        assert_eq!(admit(&paged, &data, &[(t + 4, t + 8)]), (vec![(t, 2 * t)], vec![1]));
        // Again: it has memory, the range goes up as it is.
        assert_eq!(admit(&paged, &data, &[(t + 4, t + 8)]), (vec![(t + 4, t + 8)], vec![]));
        // Back to zeros: it keeps its memory, so the zeros must go up.
        data[t + 5] = 0;
        assert_eq!(admit(&paged, &data, &[(t + 4, t + 8)]), (vec![(t + 4, t + 8)], vec![]));
        // A range over tiles 0 to 2 with tile 2 holding something: tile 0 is
        // left, tile 1 goes as asked, tile 2 whole; two ranges in one tile
        // of zeros are both left.
        data[2 * t + 100] = 1;
        assert_eq!(
            admit(&paged, &data, &[(10, 20), (30, 2 * t + 50)]),
            (vec![(t, 3 * t)], vec![2])
        );
        // A declared write of the card's in the last, short tile: it gets
        // memory at the next take and goes up whole, zeros as it is.
        assert!(!paged.written());
        assert_eq!(paged.declare(4 * t + 10, 4 * t + 20), vec![(4 * t, size)]);
        assert!(paged.written());
        // (Declared again before the take: already noted.)
        assert_eq!(paged.declare(4 * t + 10, 4 * t + 20), vec![]);
        assert_eq!(admit(&paged, &data, &[(4 * t, size)]), (vec![(4 * t, size)], vec![4]));
        assert_eq!(paged.declare(4 * t, size), vec![]);
        // A declared range over a tile with memory and one without.
        assert_eq!(paged.declare(2 * t + 5, 3 * t + 5), vec![(3 * t, 4 * t)]);
        assert_eq!(paged.bytes(), (3 * TILE, size as u64));
        // The rule `all`: a declared write anywhere notes every tile without memory.
        let other = Paged::new(size as u64, Class::Refused);
        data.fill(0);
        data[5] = 1;
        assert_eq!(admit(&other, &data, &[(0, 8)]), (vec![(0, t)], vec![0]));
        assert_eq!(other.declare_by(2 * t, 2 * t + 4, true), vec![(t, size)]);
        assert_eq!(admit(&other, &data, &[(t, size)]), (vec![(t, size)], vec![1, 2, 3, 4]));
        // (Never given memory through `map`: nothing to give back.)
    }

    /// The test's stand-in for [`Paged::map`] without a card: the tiles of
    /// `plan` are noted as having memory (at a place of the pool that never
    /// exists, so nothing is given back to a real heap), on the card or not;
    /// unmapped tiles are dropped. Moves go to the card.
    fn pretend_map(paged: &Paged, plan: &Plan, card: bool) {
        const NO_HEAP: usize = (1 << 22) - 1;
        let mut state = paged.state.lock().unwrap();
        for &(tile, at, was_card) in &plan.unmap {
            assert_eq!(state.at[tile as usize], NOWHERE, "admit took the tile's place");
            assert_ne!(at, NOWHERE);
            count_tile(paged.class, was_card, false);
        }
        for &tile in &plan.fresh {
            state.at[tile as usize] = pack(NO_HEAP, tile % HEAP_TILES);
            if card {
                set_bit(&mut state.card, tile);
            }
            count_tile(paged.class, card, true);
        }
        for &tile in &plan.moves {
            assert!(!bit(&state.card, tile));
            set_bit(&mut state.card, tile);
            count_tile(paged.class, false, false);
            count_tile(paged.class, true, true);
        }
    }

    /// Mode 2's rule without a card: a tile that is zeros again and was never
    /// declared written gives its memory back; a declared one keeps it; title
    /// memory freed makes tiles go at the next take; tiles asked to move to
    /// the card go up whole and move, but not those the card wrote.
    #[test]
    fn mode_two_unmaps_zero_tiles_and_moves_unwritten_ones() {
        let t = TILE as usize;
        let size = 6 * t;
        let paged = Paged::new(size as u64, Class::Windows);
        let mut data = vec![0u8; size];
        let admit = |data: &[u8], ranges: &[(usize, usize)]| {
            // SAFETY: `data` is the buffer's size.
            unsafe { paged.admit_by(ranges, data.as_ptr(), true) }
        };
        // Tiles 0, 1, 2 and 4 hold something: they get memory (in the PC's memory).
        for tile in [0, 1, 2, 4] {
            data[tile * t + 7] = 1;
        }
        let (out, plan) = admit(&data, &[(0, size)]);
        assert_eq!(out, vec![(0, 3 * t), (4 * t, 5 * t)]);
        assert_eq!(plan.fresh, vec![0, 1, 2, 4]);
        pretend_map(&paged, &plan, false);
        assert_eq!(paged.placed(), (0, 4));
        assert_eq!(paged.bytes().0, 4 * TILE);
        // The card is declared to write tile 2.
        assert_eq!(paged.declare_by(2 * t + 8, 2 * t + 16, false), vec![]);
        // Tiles 1 and 2 become zeros again: 1 gives its memory back and nothing
        // goes up for it; 2 was declared written and keeps it, its zeros go up.
        data[t + 7] = 0;
        data[2 * t + 7] = 0;
        let (out, plan) = admit(&data, &[(t + 7, t + 8), (2 * t + 7, 2 * t + 8)]);
        assert_eq!(out, vec![(2 * t + 7, 2 * t + 8)]);
        assert_eq!(plan.fresh, vec![]);
        assert_eq!(plan.unmap.iter().map(|u| u.0).collect::<Vec<_>>(), vec![1]);
        pretend_map(&paged, &plan, false);
        assert_eq!(paged.bytes().0, 3 * TILE);
        // A part that is zeros in a tile that still holds something elsewhere: kept.
        let (out, plan) = admit(&data, &[(4 * t + 100, 4 * t + 200)]);
        assert_eq!((out, plan.is_empty()), (vec![(4 * t + 100, 4 * t + 200)], true));
        // Tile 1 holds something again: it gets memory again, whole.
        data[t + 9] = 3;
        let (out, plan) = admit(&data, &[(t + 9, t + 10)]);
        assert_eq!((out, plan.fresh.clone()), (vec![(t, 2 * t)], vec![1]));
        pretend_map(&paged, &plan, false);
        // The title frees tiles 0 and 1 and half of 2: only 0 and 1 are wholly
        // inside, and 2 was declared written anyway.
        assert_eq!(paged.freed(0, 2 * t + t / 2), vec![(0, 2 * t)]);
        // The caller makes the CPU's side zeros there and marks it changed.
        data[..2 * t].fill(0);
        let (out, plan) = admit(&data, &[(0, 2 * t)]);
        assert_eq!(out, vec![]);
        assert_eq!(plan.unmap.iter().map(|u| u.0).collect::<Vec<_>>(), vec![0, 1]);
        pretend_map(&paged, &plan, false);
        assert_eq!(paged.placed(), (0, 2));
        // Asked to move to the card: tile 4 (tile 2 was written by the card).
        let (ranges, asked) = paged.want_card(16);
        assert_eq!((ranges, asked), (vec![(4 * t, 5 * t)], 1));
        // (Asked again: already asked.)
        assert_eq!(paged.want_card(16).1, 0);
        let (out, plan) = admit(&data, &[(4 * t, 5 * t)]);
        assert_eq!(out, vec![(4 * t, 5 * t)]);
        assert_eq!(plan.moves, vec![4]);
        pretend_map(&paged, &plan, false);
        assert_eq!(paged.placed(), (1, 1));
        // On the card now: not asked again; a later send of it goes as it is.
        assert_eq!(paged.want_card(16).1, 0);
        let (out, plan) = admit(&data, &[(4 * t + 7, 4 * t + 8)]);
        assert_eq!((out, plan.is_empty()), (vec![(4 * t + 7, 4 * t + 8)], true));
        // A tile on the card that is zeros again gives its memory back too.
        data[4 * t + 7] = 0;
        let (out, plan) = admit(&data, &[(4 * t + 7, 4 * t + 8)]);
        assert_eq!(out, vec![]);
        assert_eq!(plan.unmap, vec![(4, pack((1 << 22) - 1, 4), true)]);
        pretend_map(&paged, &plan, false);
        assert_eq!(paged.placed(), (0, 1));
        assert_eq!(paged.bytes().0, TILE);
        // A tile asked to move, then declared written before its take: it stays.
        let other = Paged::new(size as u64, Class::Windows);
        data.fill(0);
        data[7] = 1;
        let (_, plan) = unsafe { other.admit_by(&[(0, t)], data.as_ptr(), true) };
        pretend_map(&other, &plan, false);
        assert_eq!(other.want_card(4).1, 1);
        other.declare_by(0, 8, false);
        let (out, plan) = unsafe { other.admit_by(&[(0, 8)], data.as_ptr(), true) };
        assert_eq!((out, plan.is_empty()), (vec![(0, 8)], true));
        assert!(other.tile_written(0));
    }

    const READ: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0), CBV(b1)"
cbuffer Part : register(b0) { uint count; uint step; };
struct Item { uint a; uint b; uint c; uint d; };
ByteAddressBuffer raw : register(t0);
StructuredBuffer<Item> items : register(t1);
RWByteAddressBuffer found : register(u0);
cbuffer Constants : register(b1) { uint4 constants[16]; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    // A word from each of `count` places `step` bytes apart, raw and structured.
    for (uint i = 0; i < count; i++) {
        found.Store(i * 8u, raw.Load(i * step));
        found.Store(i * 8u + 4u, items[i * (step / 16u)].c);
    }
    found.Store(count * 8u, constants[0].x);
    found.Store(count * 8u + 4u, constants[15].w);
}
"#;

    const WRITE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), UAV(u0)"
cbuffer Part : register(b0) { uint count; uint step; uint value; };
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint i = 0; i < count; i++) card.Store(i * step + 16u, value + i);
}
"#;

    const DRAW_VS: &str = r#"
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)"
struct Out { float4 position : SV_Position; nointerpolation uint4 word : WORD; };
[RootSignature(RS)]
Out main(uint4 word : WORD, uint id : SV_VertexID) {
    Out o;
    // One point a vertex, each in its own pixel of a 4x1 target.
    o.position = float4((float(id) + 0.5) / 2.0 - 1.0, 0.0, 0.0, 1.0);
    o.word = word;
    return o;
}
"#;

    const DRAW_PS: &str = r#"
uint4 main(float4 position : SV_Position, nointerpolation uint4 word : WORD) : SV_Target { return word; }
"#;

    fn pass(device: &ID3D12Device, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let code = compile(source, s!("main"), s!("cs_5_1")).expect("the test's shader compiles");
        // SAFETY: the code lives through the calls; the root signature is inside it.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root signature");
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .expect("pipeline");
            (root, pso)
        }
    }

    /// The word the tests put at offset `at` of a buffer.
    fn word(at: usize) -> u32 {
        0x5000_0000 | (at as u32 / 4)
    }

    /// Runs a list of ours and waits for it; the debug layer, if any, must
    /// have nothing to say.
    fn run(host: &crate::host::Host, list: &crate::host::HostList, step: &str) {
        // SAFETY: an open list of ours.
        unsafe { list.list.Close().expect("close") };
        host.execute_sync_internal(list);
        // SAFETY: a plain query.
        unsafe { host.device.GetDeviceRemovedReason().unwrap_or_else(|e| panic!("{step}: the device is gone ({e})")) };
        assert_eq!(host.log_messages(), None, "{step}");
        list.reset();
    }

    /// Reads `words` words of a read-back buffer.
    fn read_back(buffer: &ID3D12Resource, words: usize) -> Vec<u32> {
        // SAFETY: a read-back buffer of at least that size whose list has run.
        unsafe {
            let mut mapped = std::ptr::null_mut();
            buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: words * 4 }), Some(&mut mapped)).expect("map");
            let out = std::slice::from_raw_parts(mapped.cast::<u32>(), words).to_vec();
            buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            out
        }
    }

    /// What step 1 of the prototype asks of the adapter, on the adapter the
    /// host uses (the card; never the software adapter unless the host was
    /// told to use it): a reserved buffer reads zeros where it has no
    /// memory, its data where it has, a tile given memory later leaves the
    /// others as they are, copies into and out of it work, and a shader's
    /// writes land where it has memory and are dropped where it has none.
    /// With `pc`: the same with every tile in the PC's memory.
    fn reserved_buffer(pc: bool) {
        let Some(host) = host() else {
            eprintln!("no host device; skipped");
            return;
        };
        let device = &host.device;
        let tier = tier(device);
        let (adapter, software) = host.adapter_name().unwrap_or_else(|| ("unknown".into(), false));
        assert!(!software, "the host is on a software adapter; this test is for the card");
        eprintln!("adapter {adapter}: tiled resources tier {tier}; tiles in {}", if pc { "the PC's memory" } else { "the card's memory" });
        assert!(tier >= 2, "the adapter has tiled resources tier {tier}; tier 2 is needed (zeros from tiles without memory)");
        let t = TILE as usize;
        const TILES: usize = 8;
        let size = TILES * t;
        let (buffer, paged) = make_on(device, size as u64).expect("a reserved buffer");
        let room: &dyn Fn() -> bool = &|| true;
        // (As `Paged::map`, with the test's choice of where the tiles lie.)
        let give = |tiles: &[u32]| {
            for &tile in tiles {
                let runs = take_from(device, 1, room, false, if pc { Where::PcOnly } else { Where::Any }).expect("a tile of the pool");
                assert_eq!(runs.len(), 1);
                assert_eq!(runs[0].card, !pc, "where the tile lies");
                let at = D3D12_TILED_RESOURCE_COORDINATE { X: tile, Y: 0, Z: 0, Subresource: 0 };
                let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
                // SAFETY: as in `Paged::map`.
                unsafe {
                    host.queue().UpdateTileMappings(
                        &buffer,
                        1,
                        Some(&raw const at),
                        Some(&raw const region),
                        &runs[0].heap,
                        1,
                        Some(&D3D12_TILE_RANGE_FLAG_NONE),
                        Some(&runs[0].first),
                        Some(&runs[0].tiles),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                let mut state = paged.state.lock().unwrap();
                set_bit(&mut state.mapped, tile);
                state.at[tile as usize] = pack(runs[0].place, runs[0].first);
                if runs[0].card {
                    set_bit(&mut state.card, tile);
                }
                count_tile(paged.class, runs[0].card, true);
            }
        };
        // What the CPU's side holds: a word that says where it is, everywhere.
        let (upload, data) = host.upload_buffer(size as u64).expect("upload memory");
        // SAFETY: the mapping of `size` bytes.
        unsafe {
            for at in (0..size).step_by(4) {
                data.add(at).cast::<u32>().write(word(at));
            }
        }
        let found = host.uav_buffer(1 << 16).expect("a buffer for what the shader read");
        let back = host.read_back_buffer((size as u64).max(1 << 16)).expect("read-back memory");
        let (read_root, read_pso) = pass(device, READ);
        let (write_root, write_pso) = pass(device, WRITE);
        let list = host.new_list().expect("a list");
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        assert_ne!(gpu, 0, "a reserved buffer has an address on the card");
        // Sends tiles `tiles` whole from the CPU's side.
        let send = |tiles: &[usize]| unsafe {
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            for &tile in tiles {
                list.list.CopyBufferRegion(&buffer, (tile * t) as u64, &upload, (tile * t) as u64, TILE);
            }
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        };
        // What a shader reads of each tile (a word 256 bytes into it): raw,
        // structured; then a constant buffer view at tile `constants`.
        let look = |constants: usize, step: &str| -> (Vec<u32>, Vec<u32>, [u32; 2]) {
            unsafe {
                list.list.ResourceBarrier(&[
                    transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
                    transition(&found, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);
                list.list.SetComputeRootSignature(&read_root);
                list.list.SetPipelineState(&read_pso);
                let constants_of = [TILES as u32, TILE as u32];
                list.list.SetComputeRoot32BitConstants(0, 2, constants_of.as_ptr().cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, gpu + 256);
                list.list.SetComputeRootShaderResourceView(2, gpu + 256);
                list.list.SetComputeRootUnorderedAccessView(3, found.GetGPUVirtualAddress());
                list.list.SetComputeRootConstantBufferView(4, gpu + (constants * t) as u64 + 512);
                list.list.Dispatch(1, 1, 1);
                list.list.ResourceBarrier(&[
                    transition(&buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_COMMON),
                    transition(&found, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                list.list.CopyBufferRegion(&back, 0, &found, 0, 4096);
                list.list.ResourceBarrier(&[transition(&found, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
            run(host, &list, step);
            let words = read_back(&back, 2 * TILES + 2);
            ((0..TILES).map(|i| words[2 * i]).collect(), (0..TILES).map(|i| words[2 * i + 1]).collect(), [words[2 * TILES], words[2 * TILES + 1]])
        };
        // What a shader is to read of tile `i` when it has memory: raw the
        // word at 256, structured the third word of the item there.
        let raw = |i: usize| word(i * t + 256);
        let item = |i: usize| word(i * t + 256 + 8);
        let constant = |i: usize| [word(i * t + 512), word(i * t + 512 + 252)];
        let expect = |mapped: &[usize], constants: usize, step: &str| {
            let (got_raw, got_items, got_constants) = look(constants, step);
            let has = |i: usize| mapped.contains(&i);
            let want_raw: Vec<u32> = (0..TILES).map(|i| if has(i) { raw(i) } else { 0 }).collect();
            let want_items: Vec<u32> = (0..TILES).map(|i| if has(i) { item(i) } else { 0 }).collect();
            assert_eq!(got_raw, want_raw, "{step}: raw view");
            assert_eq!(got_items, want_items, "{step}: structured view");
            assert_eq!(got_constants, if has(constants) { constant(constants) } else { [0, 0] }, "{step}: constant buffer view at tile {constants}");
        };
        // The whole buffer as a copy reads it.
        let whole = |step: &str| -> Vec<u32> {
            unsafe {
                list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&back, 0, &buffer, 0, size as u64);
                list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
            run(host, &list, step);
            read_back(&back, size / 4)
        };
        let expect_whole = |mapped: &[usize], step: &str, other: &dyn Fn(usize) -> Option<u32>| {
            let got = whole(step);
            for at in (0..size).step_by(4) {
                let want = other(at).unwrap_or(if mapped.contains(&(at / t)) { word(at) } else { 0 });
                assert_eq!(got[at / 4], want, "{step}: the copy out, offset {at:#x} (tile {})", at / t);
            }
        };

        // 1. No tile has memory: zeros through every view and through a copy.
        expect(&[], 0, "no tile has memory");
        expect_whole(&[], "no tile has memory", &|_| None);

        // 2. Tiles 1 and 5 get memory and their bytes; a copy into tile 3,
        // which has none, is dropped.
        give(&[1, 5]);
        send(&[1, 3, 5]);
        expect(&[1, 5], 1, "tiles 1 and 5 have memory");
        expect(&[1, 5], 3, "tiles 1 and 5 have memory, constants at a tile without");
        expect_whole(&[1, 5], "tiles 1 and 5 have memory", &|_| None);

        // 3. Tiles 3 and 6 get memory later, in a submission of their own:
        // 1 and 5 hold what they held.
        give(&[3, 6]);
        send(&[3, 6]);
        expect(&[1, 3, 5, 6], 6, "tiles 3 and 6 given later");
        expect_whole(&[1, 3, 5, 6], "tiles 3 and 6 given later", &|_| None);

        // 4. A tile given memory with no send in between is given in the
        // same submission as a list that already ran reads of it: here only
        // that the others are untouched by the mapping alone.
        give(&[0]);
        let (got_raw, ..) = look(1, "tile 0 given, not written");
        assert_eq!(&got_raw[1..], &(1..TILES).map(|i| if [1, 3, 5, 6].contains(&i) { raw(i) } else { 0 }).collect::<Vec<_>>()[..], "the others after tile 0 was given");
        send(&[0]);
        expect(&[0, 1, 3, 5, 6], 0, "tile 0 written");

        // 5. A shader stores a word 16 bytes into every tile: it lands in
        // the tiles with memory and is dropped in the others.
        unsafe {
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetComputeRootSignature(&write_root);
            list.list.SetPipelineState(&write_pso);
            let constants = [TILES as u32, TILE as u32, 0xabc0_0000u32];
            list.list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
            list.list.SetComputeRootUnorderedAccessView(1, gpu);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
        }
        run(host, &list, "a shader's stores");
        let mapped = [0, 1, 3, 5, 6];
        expect_whole(&mapped, "after a shader's stores", &|at| (at % t == 16 && mapped.contains(&(at / t))).then(|| 0xabc0_0000 + (at / t) as u32));

        // 6. As vertices and indices: points whose vertex data and indices
        // come from the buffer, from a tile with memory and from one without.
        vertices_and_indices(host, &buffer, &upload, &back, &list);

        drop(list);
        let (given, all) = paged.bytes();
        let _ = (given, all);
        eprintln!("{}", line());
    }

    /// Step 6 of [`reserved_buffer`]: tile 1 has memory (and holds the
    /// test's words), tile 2 has none. Four points are drawn with 32-bit
    /// indices and four words of vertex data each; the vertex data of the
    /// first draw comes from tile 1 and of the second from tile 2, the
    /// indices of the third from tile 2.
    fn vertices_and_indices(host: &crate::host::Host, buffer: &ID3D12Resource, upload: &ID3D12Resource, back: &ID3D12Resource, list: &crate::host::HostList) {
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let device = &host.device;
        let t = TILE as usize;
        let vs = compile(DRAW_VS, s!("main"), s!("vs_5_1")).expect("vertex shader");
        let ps = compile(DRAW_PS, s!("main"), s!("ps_5_1")).expect("pixel shader");
        let layout = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: s!("WORD"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32A32_UINT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        // SAFETY: plain creation; everything named lives through the calls.
        let (root, pso, target, heap) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).expect("root signature");
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: layout.as_ptr(), NumElements: 1 },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = true.into();
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 15;
            desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_UINT;
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).expect("pipeline");
            let target_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32G32B32A32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut target: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &target_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut target,
                )
                .expect("a target");
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                .expect("a view heap");
            (root, pso, target.unwrap(), heap)
        };
        // Indices 0..4 at 4096 of tile 1 (it holds the test's words: put
        // the indices there with a copy from upload memory of ours).
        let (indices, indices_data) = host.upload_buffer(16).expect("upload memory");
        // SAFETY: a mapping of 16 bytes.
        unsafe { indices_data.cast::<[u32; 4]>().write([0, 1, 2, 3]) };
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_UINT, Width: 4, Height: 1, Depth: 1, RowPitch: 256 },
        };
        // (vertex data tile, index tile, what the four pixels hold)
        let with = |tile: usize| -> Vec<u32> { (0..16).map(|i| word(tile * t + 8192 + i * 4)).collect() };
        let cases: [(usize, usize, Vec<u32>, &str); 3] = [
            (1, 1, with(1), "vertices and indices from a tile with memory"),
            (2, 1, vec![0; 16], "vertices from a tile without memory"),
            // Every index reads 0: all four points are vertex 0, in pixel 0.
            (1, 2, { let mut w = vec![0; 16]; w[..4].copy_from_slice(&with(1)[..4]); w }, "indices from a tile without memory"),
        ];
        for (vertex_tile, index_tile, want, step) in cases {
            // SAFETY: an open list; live objects; the views lie in the buffer.
            unsafe {
                let view = heap.GetCPUDescriptorHandleForHeapStart();
                device.CreateRenderTargetView(&target, None, view);
                list.list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.list.CopyBufferRegion(buffer, (t + 4096) as u64, &indices, 0, 16);
                // (Into the tile without memory too: dropped.)
                list.list.CopyBufferRegion(buffer, (2 * t + 4096) as u64, &indices, 0, 16);
                list.list.CopyBufferRegion(buffer, (2 * t + 8192) as u64, upload, (t + 8192) as u64, 64);
                list.list.ResourceBarrier(&[transition(
                    buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER,
                )]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.OMSetRenderTargets(1, Some(&view), false, None);
                list.list.ClearRenderTargetView(view, &[0.0; 4], None);
                list.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 4.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
                list.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 4, bottom: 1 }]);
                list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
                list.list.IASetVertexBuffers(
                    0,
                    Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: gpu + (vertex_tile * t + 8192) as u64, SizeInBytes: 64, StrideInBytes: 16 }]),
                );
                list.list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: gpu + (index_tile * t + 4096) as u64,
                    SizeInBytes: 16,
                    Format: DXGI_FORMAT_R32_UINT,
                }));
                list.list.DrawIndexedInstanced(4, 1, 0, 0, 0);
                list.list.ResourceBarrier(&[
                    transition(buffer, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_COMMON),
                    transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                list.list.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(back),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    },
                    0,
                    0,
                    0,
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&target),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    },
                    None,
                );
                list.list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            }
            run(host, list, step);
            assert_eq!(read_back(back, 16), want, "{step}");
        }
    }

    #[test]
    #[ignore = "on the adapter: run it by name with --ignored --nocapture"]
    fn a_reserved_buffer_reads_zeros_where_it_has_no_memory() {
        reserved_buffer(false);
    }

    #[test]
    #[ignore = "on the adapter: run it by name with --ignored --nocapture"]
    fn a_reserved_buffer_with_tiles_in_pc_memory() {
        reserved_buffer(true);
    }

    #[test]
    #[ignore = "requires a tiled-resource adapter with CPU-visible buffer heaps"]
    fn shadow_zero_tiles_remain_zero_after_private_shader_writes() {
        let Some(host) = test_card() else { return };
        let device = &host.device;
        let bytes = 4 * TILE;
        let (buffer, paged) = make_as(device, bytes, Class::Refused).expect("paged Shadow buffer");
        let (upload, cpu) = host.upload_buffer(bytes).expect("upload buffer");
        let output = host.uav_buffer(bytes).expect("shader output");
        let readback = host.read_back_buffer(bytes).expect("readback buffer");
        let (read_root, read_pso) = pass(device, COPY_CS);
        let (write_root, write_pso) = pass(device, WRITE);
        let list = host.new_list().expect("Direct list");
        let tile = TILE as usize;
        // SAFETY: the upload buffer stays mapped and is idle until the list is submitted.
        let data = unsafe { std::slice::from_raw_parts_mut(cpu, bytes as usize) };
        data.fill(0);
        let record_upload = |from: usize, to: usize| {
            // SAFETY: the upload and destination ranges lie in the retained buffers.
            unsafe {
                list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.list.CopyBufferRegion(&buffer, from as u64, &upload, from as u64, (to - from) as u64);
                list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
        };
        data[tile + 4] = 0x7d;
        // SAFETY: data covers the entire reserved buffer, as required by admission.
        let (ranges, plan) = unsafe { paged.admit_by(&[(tile, 2 * tile)], data.as_ptr(), true) };
        assert_eq!(ranges, vec![(tile, 2 * tile)]);
        assert!(paged.map(host.queue(), device, &buffer, &plan));
        record_upload(tile, 2 * tile);
        run(host, &list, "initial private tile upload");

        data[tile + 4] = 0;
        let writes = paged.declare_by(2 * tile + 16, 2 * tile + 20, false);
        assert_eq!(writes, vec![(2 * tile, 3 * tile)]);
        // SAFETY: data still covers the entire reserved buffer.
        let (ranges, plan) = unsafe { paged.admit_by(&[(tile, 3 * tile)], data.as_ptr(), true) };
        assert_eq!(ranges, writes);
        assert_eq!(plan.unmap.len(), 1);
        assert!(paged.map(host.queue(), device, &buffer, &plan));
        record_upload(2 * tile, 3 * tile);
        const WORD: u32 = 0x9a12_3456;
        // SAFETY: the writable root points within the newly private tile.
        // The following read spans the whole buffer, including the zero aliases.
        unsafe {
            let gpu = buffer.GetGPUVirtualAddress();
            let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let shader_read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            let common = D3D12_RESOURCE_STATE_COMMON;
            list.list.ResourceBarrier(&[transition(&buffer, common, unordered)]);
            list.list.SetComputeRootSignature(&write_root);
            list.list.SetPipelineState(&write_pso);
            let words = [1u32, TILE as u32, WORD];
            list.list.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
            list.list.SetComputeRootUnorderedAccessView(1, gpu + 2 * TILE);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[transition(&buffer, unordered, shader_read), transition(&output, common, unordered)]);
            list.list.SetComputeRootSignature(&read_root);
            list.list.SetPipelineState(&read_pso);
            let quads = (bytes / 16) as u32;
            list.list.SetComputeRoot32BitConstants(0, 1, (&raw const quads).cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, gpu);
            list.list.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
            list.list.Dispatch(quads.div_ceil(64), 1, 1);
            list.list.ResourceBarrier(&[transition(&buffer, shader_read, common), transition(&output, unordered, copy_source)]);
            list.list.CopyBufferRegion(&readback, 0, &output, 0, bytes);
        }
        run(host, &list, "shader write after promotion and read of three zero tiles");
        let values = read_back(&readback, bytes as usize / 4);
        for (index, word) in values.into_iter().enumerate() {
            assert_eq!(word, if index * 4 == 2 * tile + 16 { WORD } else { 0 }, "DWORD {index}");
        }
    }

    /// [`Paged::map`] as the host calls it: many tiles at once over more
    /// than one run of the pool, then what a copy out reads.
    #[test]
    #[ignore = "on the adapter: run it by name with --ignored --nocapture"]
    fn map_gives_many_tiles_in_one_go() {
        let Some(host) = host() else {
            return;
        };
        if tier(&host.device) < 2 {
            return;
        }
        let t = TILE as usize;
        const TILES: usize = 40;
        let size = TILES * t - 300;
        let (buffer, paged) = make_as(&host.device, size as u64, Class::Refused).expect("a paged Shadow buffer");
        // Neighbours that take tiles, two of which give theirs back before
        // the buffer takes its own: the pool's free tiles are then in runs.
        let neighbours: Vec<_> = (0..3)
            .map(|_| {
                let (other, other_paged) = make_as(&host.device, 16 * TILE, Class::Refused).expect("a neighbour");
                assert!(other_paged.map(host.queue(), &host.device, &other, &Plan { fresh: vec![0, 2, 4], ..Default::default() }));
                (other, other_paged)
            })
            .collect();
        let (upload, data) = host.upload_buffer((TILES * t) as u64).expect("upload memory");
        // SAFETY: the mapping.
        let cpu = unsafe { std::slice::from_raw_parts_mut(data, size) };
        cpu.fill(0);
        let holding = [0usize, 1, 2, 7, 8, 20, 21, 22, 23, 39];
        for &tile in &holding {
            for at in (tile * t..((tile + 1) * t).min(size)).step_by(4096) {
                cpu[at..at + 4].copy_from_slice(&word(at).to_le_bytes());
            }
        }
        // SAFETY: the CPU's side is readable for the buffer's size.
        let (ranges, plan) = unsafe { paged.admit_by(&[(0, size)], cpu.as_ptr(), false) };
        let fresh = plan.fresh.clone();
        assert_eq!(fresh, holding.iter().map(|&t| t as u32).collect::<Vec<_>>());
        assert_eq!(ranges, vec![(0, 3 * t), (7 * t, 9 * t), (20 * t, 24 * t), (39 * t, size)]);
        let list = host.new_list().expect("a list");
        run(host, &list, "finish the neighbours' queued mappings before releasing them");
        let mut neighbours = neighbours;
        let kept = neighbours.remove(1);
        drop(neighbours);
        assert!(paged.map(host.queue(), &host.device, &buffer, &plan));
        let (on_card, in_pc) = paged.placed();
        eprintln!("the buffer's {} tiles: {on_card} on the card, {in_pc} in the PC's memory", fresh.len());
        let back = host.read_back_buffer((TILES * t) as u64).expect("read-back memory");
        // SAFETY: an open list; live buffers; the ranges lie in them.
        unsafe {
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            for &(a, b) in &ranges {
                list.list.CopyBufferRegion(&buffer, a as u64, &upload, a as u64, (b - a) as u64);
            }
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&back, 0, &buffer, 0, size as u64);
            list.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
        run(host, &list, "many tiles in one go");
        // SAFETY: the read-back buffer's mapping of at least `size` bytes.
        unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: size }), Some(&mut mapped)).expect("map");
            let got = std::slice::from_raw_parts(mapped.cast::<u8>(), size);
            assert!(got == &cpu[..], "the card's side is the CPU's side, byte for byte");
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        assert_eq!(paged.bytes(), (holding.len() as u64 * TILE, size as u64));
        drop(kept);
        eprintln!("{}", line());
    }
    #[test]
    fn direct_tile_allocation_failure_does_not_publish_or_copy() {
        let t = TILE as usize;
        let paged = Paged::new((2 * t) as u64, Class::Windows);
        let title = vec![1u8; 2 * t];
        let mut existing = vec![0x5au8; t];
        paged.state.lock().unwrap().cpu = vec![existing.as_mut_ptr() as usize, 0];
        paged.direct.store(true, Ordering::Release);

        let result = paged.write_direct_with(0, 2 * t, title.as_ptr() as usize, |count| {
            assert_eq!(count, 1);
            None
        });
        assert_eq!(result, Err(1));
        assert!(existing.iter().all(|&byte| byte == 0x5a));
        assert_eq!(paged.bytes().0, 0);
        assert!(paged.take_pending().is_empty());
        assert_eq!(paged.state.lock().unwrap().cpu[1], 0);
    }

    /// Mode 3's bookkeeping, on the CPU: bytes freed under tiles with memory are counted (they keep
    /// it), the tiles waiting for their mapping come out sorted, once, and a buffer leaves the
    /// direct way once.
    #[test]
    fn mode_three_counts_freed_bytes_and_hands_out_pending_tiles_once() {
        let t = TILE as usize;
        let paged = Paged::new((4 * t - 100) as u64, Class::Windows);
        paged.state.lock().unwrap().cpu = vec![0; 4];
        paged.direct.store(true, Ordering::Release);
        assert!(paged.is_direct());
        {
            let mut state = paged.state.lock().unwrap();
            for tile in [1u32, 3] {
                state.at[tile as usize] = pack(0, tile);
                state.cpu[tile as usize] = 0x1000 * (tile as usize + 1);
                set_bit(&mut state.mapped, tile);
            }
            state.pending.extend([3, 1, 3]);
        }
        // Tile 0 has no memory; 1 has (from 100 bytes in on); 3, the last, is cut short.
        assert_eq!(paged.freed_kept(0, 2 * t), t as u64);
        assert_eq!(paged.freed_kept(t + 100, 2 * t + 5), (t - 100) as u64);
        assert_eq!(paged.freed_kept(2 * t, 4 * t), (t - 100) as u64);
        assert_eq!(paged.freed_kept(5, 5), 0);
        assert_eq!(paged.take_pending(), vec![1, 3]);
        assert_eq!(paged.take_pending(), Vec::<u32>::new());
        let left = STATS[23].load(Ordering::Relaxed);
        assert!(paged.end_direct());
        assert!(!paged.end_direct());
        assert!(!paged.is_direct());
        assert_eq!(STATS[23].load(Ordering::Relaxed), left + 1);
        // (Nothing of the pool's: nothing to give back.)
        let mut state = paged.state.lock().unwrap();
        state.at.fill(NOWHERE);
        state.mapped.fill(0);
    }

    /// Copies a buffer, 16 bytes a thread, through a shader: what shaders read of it.
    const COPY_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint quads; };
ByteAddressBuffer from : register(t0);
RWByteAddressBuffer to : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < quads) to.Store4(id.x * 16u, from.Load4(id.x * 16u));
}
"#;

    /// Reads `quads` of 16 bytes, grid-stride, and stores a word a thread (so nothing is left out).
    const SUM_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint quads; uint threads; };
ByteAddressBuffer from : register(t0);
RWByteAddressBuffer to : register(u0);
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint4 sum = 0;
    for (uint i = id.x; i < quads; i += threads) sum += from.Load4(i * 16u);
    to.Store(id.x * 4u, sum.x ^ sum.y ^ sum.z ^ sum.w);
}
"#;

    /// Mode 3's ground, on the card `XORCIST_ADAPTER` names: the CPU writes a reserved buffer's
    /// tiles through a buffer placed over their heap in the PC's memory (mapped once, for good),
    /// and a shader that reads the reserved buffer in the next list sees the bytes, round after
    /// round, with no barrier and no copy between: no resource barrier names the reserved buffer
    /// at all (it is promoted from COMMON). The buffer's tiles lie in the heap at other places
    /// than in the buffer (a neighbour took the first ones), so the mapping is not the identity;
    /// tiles without memory read zeros while the heap's other tiles hold the neighbour's bytes;
    /// a range of zeros takes no tile; only tiles given memory are mapped, one call per heap.
    #[test]
    #[ignore = "on the card XORCIST_ADAPTER names (not the RTX 5070): run it by name with --ignored --nocapture"]
    fn a_placed_buffer_and_a_reserved_one_share_pc_tiles() {
        let Some(host) = test_card() else {
            return;
        };
        let device = &host.device;
        assert!(tier(device) >= 2, "tiled resources tier 2 is needed");
        let t = TILE as usize;
        const TILES: usize = 8;
        let size = TILES * t - 1024;
        // A neighbour written straight in first: it takes the heap's first tiles.
        let (other, other_paged) = make_direct_on(device, (3 * t) as u64).expect("a neighbour");
        let other_title = vec![0xeeu8; 3 * t];
        assert_eq!(other_paged.write_direct(device, 0, 3 * t, other_title.as_ptr() as usize), Ok(Some(3)));
        assert!(other_paged.map(host.queue(), device, &other, &Plan { direct: other_paged.take_pending(), ..Default::default() }));
        let (buffer, paged) = make_direct_on(device, size as u64).expect("a reserved buffer written straight in");
        // Title memory: zeros but for what the rounds write.
        let mut title = vec![0u8; size];
        let base = title.as_ptr() as usize;
        let out = host.uav_buffer(size as u64).expect("what the shader read");
        let back = host.read_back_buffer(size as u64).expect("read-back memory");
        let (root, pso) = pass(device, COPY_CS);
        let list = host.new_list().expect("a list");
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mapped_tiles = || STATS[22].load(Ordering::Relaxed);
        // What a shader reads of the whole buffer, in a list of its own.
        let look = |step: &str| -> Vec<u8> {
            // SAFETY: an open list; live buffers; states put back.
            unsafe {
                list.list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let quads = (size / 16) as u32;
                list.list.SetComputeRoot32BitConstants(0, 1, (&raw const quads).cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, gpu);
                list.list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                list.list.Dispatch(quads.div_ceil(64), 1, 1);
                list.list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&back, 0, &out, 0, size as u64);
                list.list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
            run(host, &list, step);
            // SAFETY: the read-back buffer's mapping of `size` bytes; its list has run.
            unsafe {
                let mut mapped = std::ptr::null_mut();
                back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: size }), Some(&mut mapped)).expect("map");
                let got = std::slice::from_raw_parts(mapped.cast::<u8>(), size).to_vec();
                back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                got
            }
        };
        // Writes `[from, to)` straight in and maps what was given, as a send does.
        let write = |title: &[u8], from: usize, to: usize| -> u32 {
            assert_eq!(title.as_ptr() as usize, base);
            let given = paged.write_direct(device, from, to, base).expect("tile allocation").expect("written straight in");
            let pending = paged.take_pending();
            assert_eq!(pending.len() as u32, given);
            if !pending.is_empty() {
                assert!(paged.map(host.queue(), device, &buffer, &Plan { direct: pending, ..Default::default() }));
            }
            given
        };
        let same = |got: &[u8], title: &[u8], step: &str| {
            if let Some(at) = got.iter().zip(title).position(|(a, b)| a != b) {
                panic!("{step}: offset {at:#x} (tile {}): the shader read {:#04x}, title memory holds {:#04x}", at / t, got[at], title[at]);
            }
        };

        // 1. Nothing written: zeros, no tile, no mapping.
        assert!(paged.map(host.queue(), device, &buffer, &Plan::default()));
        let calls = mapped_tiles();
        assert_eq!(write(&title, 0, size), 0, "a range of zeros takes no tile");
        same(&look("nothing written"), &title, "nothing written");
        assert_eq!(mapped_tiles(), calls);

        // 2. Tiles 1, 4 and 7 (the last, cut short) get bytes: three tiles, mapped in one go.
        for (tile, at) in [(1usize, 100usize), (4, 0), (7, t - 1024 - 8)] {
            for k in 0..8 {
                title[tile * t + at + k] = (tile * 16 + k + 1) as u8;
            }
        }
        assert_eq!(write(&title, 0, size), 3);
        same(&look("tiles 1, 4 and 7"), &title, "tiles 1, 4 and 7");
        let state_at: Vec<u32> = paged.state.lock().unwrap().at.clone();
        for tile in [1usize, 4, 7] {
            let (_, in_heap) = unpack(state_at[tile]);
            eprintln!("buffer tile {tile} lies at heap tile {in_heap}");
        }
        assert!([1usize, 4, 7].iter().any(|&tile| unpack(state_at[tile]).1 as usize != tile), "the mapping is not the identity");
        assert_eq!(paged.bytes().0, 3 * TILE);

        // 3. Round after round, the CPU changes bytes of tiles that have memory (and, every fifth
        // round, a tile that has none): the next list's shader sees them, with no barrier.
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut given_total = 3;
        for round in 0..40 {
            let mut tiles = vec![1usize, 4, 7];
            if round % 5 == 4 {
                let free: Vec<usize> = (0..TILES).filter(|i| state_at[*i] == NOWHERE && !tiles.contains(i) && paged.state.lock().unwrap().cpu[*i] == 0).collect();
                if let Some(&tile) = free.first() {
                    tiles.push(tile);
                }
            }
            let mut ranges = Vec::new();
            for &tile in &tiles {
                let (a, b) = paged.span(tile as u32);
                let at = a + (next() as usize % (b - a - 64));
                let len = 1 + next() as usize % 64;
                for k in 0..len {
                    title[at + k] = (next() as u8) | 1;
                }
                ranges.push((at, at + len));
            }
            let calls = mapped_tiles();
            let mut given = 0;
            for (a, b) in ranges {
                given += write(&title, a, b);
            }
            given_total += given;
            same(&look(&format!("round {round}")), &title, &format!("round {round}"));
            if given == 0 {
                assert_eq!(mapped_tiles(), calls, "round {round}: nothing mapped when no tile was given");
            }
        }
        assert_eq!(paged.bytes().0, u64::from(given_total) * TILE);
        // The neighbour's tiles still hold its bytes; ours without memory read zeros (above).
        drop(list);
        eprintln!("{}", line());
        eprintln!("{}", frame_line(0));
        drop((buffer, paged, other, other_paged, other_title));
    }

    /// GB/s a shader reads `buffer` (`bytes`) at: eight passes over it, timed on the CPU around
    /// the submission (one warm-up pass first).
    fn read_speed(host: &crate::host::Host, buffer: &ID3D12Resource, bytes: u64, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, out: &ID3D12Resource, step: &str) -> f64 {
        let list = host.new_list().expect("a list");
        const GROUPS: u32 = 2048;
        let record = |passes: u32| {
            // SAFETY: an open list; live buffers; states put back.
            unsafe {
                list.list.ResourceBarrier(&[transition(out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.list.SetComputeRootSignature(root);
                list.list.SetPipelineState(pso);
                let constants = [(bytes / 16) as u32, GROUPS * 256];
                list.list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                list.list.SetComputeRootShaderResourceView(1, buffer.GetGPUVirtualAddress());
                list.list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                for _ in 0..passes {
                    list.list.Dispatch(GROUPS, 1, 1);
                    list.list.ResourceBarrier(&[crate::host::uav_barrier(out)]);
                }
                list.list.ResourceBarrier(&[transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
            }
        };
        record(1);
        run(host, &list, step);
        const PASSES: u32 = 8;
        record(PASSES);
        let began = std::time::Instant::now();
        run(host, &list, step);
        let seconds = began.elapsed().as_secs_f64();
        let speed = (bytes * u64::from(PASSES)) as f64 / seconds / 1e9;
        eprintln!("{step}: {speed:.1} GB/s ({:.1} ms for {PASSES} passes over {} MiB)", seconds * 1e3, bytes >> 20);
        speed
    }

    /// Maps `buffer`'s tiles, in turn, onto the tiles of `runs` in the order `order` gives.
    fn map_in_order(host: &crate::host::Host, buffer: &ID3D12Resource, runs: &[Run], order: &[usize]) {
        let tiles: Vec<(&ID3D12Heap, u32)> = runs.iter().flat_map(|r| (0..r.tiles).map(move |k| (&r.heap, r.first + k))).collect();
        for (i, &from) in order.iter().enumerate() {
            let (heap, in_heap) = tiles[from];
            let at = D3D12_TILED_RESOURCE_COORDINATE { X: i as u32, Y: 0, Z: 0, Subresource: 0 };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
            // SAFETY: a live reserved buffer and heap; one tile each side.
            unsafe {
                host.queue().UpdateTileMappings(buffer, 1, Some(&raw const at), Some(&raw const region), heap, 1, Some(&D3D12_TILE_RANGE_FLAG_NONE), Some(&raw const in_heap), Some(&1), D3D12_TILE_MAPPING_FLAG_NONE);
            }
        }
    }

    /// Question (b) of the mode 2 slowdown, on the card `XORCIST_ADAPTER` names: does a shader
    /// read tiles in the PC's memory through a reserved buffer slower than one buffer committed
    /// in the PC's memory (the windows' buffer before page buffers, `Host::shared_buffer_own`)?
    /// 256 MiB each: committed; reserved over PC tiles in order; the same tiles shuffled; reserved
    /// over tiles on the card. The reserved buffer over PC tiles must read at least 0.7 times as
    /// fast as the committed one.
    #[test]
    #[ignore = "on the card XORCIST_ADAPTER names (not the RTX 5070): run it by name with --ignored --nocapture"]
    fn reads_of_pc_tiles_through_a_reserved_buffer_against_a_committed_buffer() {
        let Some(host) = test_card() else {
            return;
        };
        let device = &host.device;
        assert!(tier(device) >= 2, "tiled resources tier 2 is needed");
        const BYTES: u64 = 256 << 20;
        let tiles = (BYTES / TILE) as u32;
        let (root, pso) = pass(device, SUM_CS);
        let out = host.uav_buffer(2048 * 256 * 4).expect("a buffer for the sums");
        let committed = {
            let (buffer, data) = host.shared_buffer_own(BYTES).expect("a committed buffer in the PC's memory");
            // SAFETY: its mapping of BYTES.
            unsafe { std::ptr::write_bytes(data, 1, BYTES as usize) };
            let speed = read_speed(host, &buffer, BYTES, &root, &pso, &out, "committed in the PC's memory (CUSTOM, write-back, L0)");
            drop(buffer);
            speed
        };
        let reserved = |place: Where, shuffle: bool, step: &str| -> f64 {
            let (buffer, paged) = make_on(device, BYTES).expect("a reserved buffer");
            let runs = take_from(device, tiles, &|| true, false, place).expect("tiles of the pool");
            let got: u32 = runs.iter().map(|r| r.tiles).sum();
            assert_eq!(got, tiles, "{step}: tiles");
            assert!(runs.iter().all(|r| r.card == (place == Where::CardOnly)), "{step}: where the tiles lie");
            let mut order: Vec<usize> = (0..tiles as usize).collect();
            if shuffle {
                let mut rng = 0x9e37_79b9_7f4a_7c15u64;
                for i in (1..order.len()).rev() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    order.swap(i, rng as usize % (i + 1));
                }
            }
            map_in_order(host, &buffer, &runs, &order);
            let speed = read_speed(host, &buffer, BYTES, &root, &pso, &out, step);
            drop((buffer, paged));
            give_back(&runs.iter().map(|r| (r.place, r.first, r.tiles)).collect::<Vec<_>>());
            speed
        };
        let pc = reserved(Where::Direct, false, "reserved over tiles in the PC's memory, in order");
        let shuffled = reserved(Where::Direct, true, "reserved over tiles in the PC's memory, shuffled");
        let card = reserved(Where::CardOnly, false, "reserved over tiles on the card");
        eprintln!("PC tiles / committed: {:.2} in order, {:.2} shuffled; card tiles / committed: {:.1}", pc / committed, shuffled / committed, card / committed);
        assert!(pc >= 0.7 * committed, "PC tiles through a reserved buffer read at {pc:.1} GB/s, a committed buffer at {committed:.1}");
    }
}
