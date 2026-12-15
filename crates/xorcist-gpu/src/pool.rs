//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `XORCIST_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
const GROWTH_BACKOFF_MS: u64 = 500;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory. Keep
/// this cache to 128 MiB of host RAM while idle;
/// host-memory pressure reduces it further to one block or none.
const STAGING_KEPT: usize = 2;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
// CPU-visible pools must never inherit the texture/VRAM spare budget on
// their allocation path. Publish these even if a pool is busy during room().
static STAGING_SPARES: AtomicUsize = AtomicUsize::new(SPARE);
static BUFFER_SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let host_low = crate::residency::host_room_low();
    let limit = if host_low { SPARE } else { spares(memory, crate::host::keep_freed() && !pressure) };
    let texture_limit = texture_spares(memory, limit, spare_scale().then(ahead));
    SPARES.store(texture_limit, Ordering::Relaxed);
    let critical = crate::residency::critical_commit();
    let (staging_limit, buffers_limit) = host_spares(limit, pressure, host_low, critical);
    STAGING_SPARES.store(staging_limit, Ordering::Relaxed);
    BUFFER_SPARES.store(buffers_limit, Ordering::Relaxed);
    // `XORCIST_POOL_TRIM`: no empty texture block is kept while the card is
    // over its target; the textures waiting for room get its bytes. So too
    // with `XORCIST_TEXTURE_QUALITY` below full: the blocks its smaller
    // copies empty are given back, not kept as spares.
    let texture_trim = trim_on() || quality_trim();
    // So too with `XORCIST_TEX_PARK=1` over the park's own target: its
    // texture blocks are shut to new copies then ([`CARD_OVER`]) and go as
    // they empty.
    let park_trim = park_on() && card_over(memory, park_card_target());
    let texture_limit = if texture_trim && card_over_target(memory) || park_trim { 0 } else { texture_limit };
    if texture_trim || park_trim {
        SPARES.store(texture_limit, Ordering::Relaxed);
    }
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    // (A pool passed by is counted on the sweep's thread's line,
    // `crate::host::sweeper`.)
    for textures in [&TEXTURES, &SMALL] {
        reclaim_outside_lock(textures, tick, texture_limit);
    }
    // The parked pools are the PC's memory: one empty block each at most.
    for parked in [&PARKED, &PARKED_SMALL] {
        reclaim_outside_lock(parked, tick, PARK_SPARE);
    }
    reclaim_outside_lock(&STAGING, tick, trimmed(staging_limit, &STAGING, tick));
    for buffers in [&UPLOADS, &SHARED] {
        reclaim_outside_lock(buffers, tick, trimmed(buffers_limit, buffers, tick));
    }
    if stats_on() {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        if ASKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(5) {
            stats();
        }
    }
}

/// Whether empty texture blocks go while the card is over its target for
/// `XORCIST_TEXTURE_QUALITY` below full ([`room`]).
#[cfg(windows)]
fn quality_trim() -> bool {
    crate::resource::quality::mode() != crate::resource::quality::Quality::Full
}

#[cfg(not(windows))]
fn quality_trim() -> bool {
    false
}

fn reclaimable<B: Clone>(pool: &Mutex<Pool<B>>, tick: u64, limit: usize) -> Option<Vec<B>> {
    match pool.try_lock() {
        Ok(mut pool) => Some(pool.reclaim(tick, limit, true)),
        Err(_) => {
            // Passed by when busy: counted on the sweep's thread's line.
            crate::host::sweeper::skipped();
            None
        }
    }
}

fn reclaim_outside_lock<B: Clone>(pool: &Mutex<Pool<B>>, tick: u64, limit: usize) {
    let retired = reclaimable(pool, tick, limit);
    // D3D12 Release may enter the driver for milliseconds. The allocator
    // lock has gone, so other threads can allocate/return pieces meanwhile.
    drop(retired);
}

/// Release wholly empty texture heaps on an allocation failure, without
/// disturbing live pieces or shortening their resting period.
pub(crate) fn release_empty_texture_blocks() -> (u64, u64) {
    let mut count = 0u64;
    let mut bytes = 0u64;
    for pool in [&TEXTURES, &SMALL] {
        if let Some(retired) = reclaimable(pool, now(), 0) {
            count += retired.len() as u64;
            for heap in &retired {
                // SAFETY: the retained heap is a live D3D12 object.
                bytes = bytes.saturating_add(unsafe { heap.GetDesc() }.SizeInBytes);
            }
            drop(retired);
        }
    }
    (count, bytes)
}

// Pools that only grew give memory back (`XORCIST_POOL_TRIM=1`; off by default).

/// Whether the PC-side pools (staging of textures, blocks of upload and of
/// shared buffers) cut [`TRIM_BLOCK`] blocks instead of [`BLOCK`] ones and keep
/// their empty ones only while they grew lately ([`trimmed`]), and no empty
/// texture block is kept while the card is over its target
/// ([`card_over_target`]); `host::uav_pool` trims its spares on its window
/// as with `XORCIST_ALLOCATOR_TRIM`.
///
/// What it is for (card ledger, RTX 5070, Series X downtown): the staging
/// pool held 576 MB of blocks for some 78 MB of pieces, and the upload and
/// shared blocks 64 and 320 MB. A 64 MiB block stays while one piece in it
/// lives; pieces cut from the fullest block first ([`fullest_first`]) leave
/// the sparse blocks to empty and go, and a block of 16 MiB empties four
/// times as often as one of 64. Empty blocks are kept as before while the
/// pool grew in the last [`trim_ms`] (a load burst finds them), one after
/// that (the next burst's first block is there, made on no one's time), and
/// what the pressure rules say ([`host_spares`]) when that is fewer.
pub(crate) fn trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("XORCIST_POOL_TRIM");
        if on {
            tracing::info!(
                block_mb = TRIM_BLOCK >> 20,
                idle_ms = trim_ms(),
                card_target_mb = card_target() >> 20,
                "pools give memory back: staging and buffer blocks of 16 MiB, their empty ones kept only while they grew lately, no \
                 empty texture block over the card's target (XORCIST_POOL_TRIM=1)"
            );
        }
        on
    })
}

/// The bytes of a block of the PC-side pools with [`trim_on`].
const TRIM_BLOCK: u64 = 16 << 20;
const SMALL_STAGING_BLOCK: u64 = 4 << 20;
const PRESSURED_STAGING_BLOCK: u64 = 1 << 20;

/// The block of the PC-side pools: [`TRIM_BLOCK`] with [`trim_on`], else [`BLOCK`].
fn host_block() -> u64 {
    if trim_on() { TRIM_BLOCK } else { BLOCK }
}

/// Milliseconds after a pool last grew that it keeps its empty blocks
/// (`XORCIST_POOL_TRIM_SECS`, else 10 s).
fn trim_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("XORCIST_POOL_TRIM_SECS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(10).saturating_mul(1000)
    })
}

/// The card's memory above which no empty texture block is kept
/// (`XORCIST_POOL_TRIM_CARD_MB`, else 10,000 MB).
fn card_target() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("XORCIST_POOL_TRIM_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(10_000) << 20
    })
}

/// Whether the process uses more of the card's own memory than [`card_target`].
fn card_over_target(memory: Option<[u64; 4]>) -> bool {
    memory.is_some_and(|[_, used, ..]| used > card_target())
}

/// The empty blocks `pool` keeps now of the `limit` the rules give
/// ([`trim_on`]): all of them while it grew in the last [`trim_ms`], else
/// one at most. A pool busy now is passed by ([`reclaim_outside_lock`]).
fn trimmed<B>(limit: usize, pool: &Mutex<Pool<B>>, now: u64) -> usize {
    if !trim_on() {
        return limit;
    }
    let Ok(pool) = pool.try_lock() else {
        return limit;
    };
    kept_after_growth(limit, pool.grew, now, trim_ms())
}

/// [`trimmed`]'s rule: `limit` within `window` ms of the last growth at
/// `grew`, else at most one.
fn kept_after_growth(limit: usize, grew: u64, now: u64, window: u64) -> usize {
    if now.saturating_sub(grew) < window { limit } else { limit.min(1) }
}

/// The PC-side pools for the card ledger's report (`crate::cardledger`):
/// for each, the MB of its blocks against the MB of the pieces taken in them
/// (resting ones count as taken), its blocks and its empty ones. Pools busy
/// now are left out.
pub(crate) fn ledger_line() -> String {
    let mut line = String::from("card ledger pools of the PC, MB of blocks / of pieces in them (blocks, empty):");
    let mb = |bytes: u64| format!("{:.1}", bytes as f64 / (1u64 << 20) as f64);
    fn census_of<B: Clone>(pool: &Mutex<Pool<B>>) -> Option<(u64, u64, u64, u64)> {
        let pool = pool.try_lock().ok()?;
        let mut sizes = 0;
        let c = pool.census();
        for block in pool.blocks.iter().flatten() {
            sizes += block.size;
        }
        Some((sizes, sizes - c.free, c.blocks, c.empty))
    }
    for (name, figures) in [
        ("staging", census_of(&STAGING)),
        ("upload-blocks", census_of(&UPLOADS)),
        ("pc-blocks", census_of(&SHARED)),
    ] {
        match figures {
            Some((blocks, held, n, empty)) => line.push_str(&format!(" {name} {}/{} ({n}, {empty}),", mb(blocks), mb(held))),
            None => line.push_str(&format!(" {name} busy,")),
        }
    }
    line.pop();
    line.push_str(&format!("; trim {}", if trim_on() { "on" } else { "off" }));
    line
}

/// Caps empty texture blocks by the DXGI budget only with XORCIST_SPARE_SCALE=1.
fn spare_scale() -> bool {
    static SCALE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| std::env::var_os("XORCIST_SPARE_SCALE").is_some_and(|v| v == "1"))
}

fn texture_spares(memory: Option<[u64; 4]>, limit: usize, ripe_ahead: Option<usize>) -> usize {
    match (memory, ripe_ahead) {
        (Some([budget, ..]), Some(ripe_ahead)) => {
            // Ripe::now and Pool::rested share SPARES. Keep the ripe target and the
            // staging ceiling; the upload and shared buffer ceilings are lower still.
            let scaled = (budget / 32 / BLOCK)
                .max(ripe_ahead as u64)
                .max(STAGING_KEPT as u64)
                .min(SPARE_KEPT as u64);
            limit.min(scaled as usize)
        }
        _ => limit,
    }
}

/// The independent idle-block budgets for CPU-visible storage. No live
/// allocations or pieces still within REST are affected.
fn host_spares(texture_limit: usize, pressure: bool, host_low: bool, critical: bool) -> (usize, usize) {
    if critical {
        (0, 0)
    } else if pressure || host_low {
        (1, 1)
    } else {
        (texture_limit.min(STAGING_KEPT), BUFFERS_KEPT)
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => spare_kept(),
        _ => SPARE,
    }
}

/// Empty blocks let go to Windows, and their bytes, since the start (both
/// pools: a texture block and a staging block are the PC's memory alike).
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn let_go() -> [u64; 2] {
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed)]
}

/// [`SPARE_KEPT`], or `XORCIST_SPARE_BLOCKS` (from [`SPARE`] to it): the
/// empty blocks of textures kept while the card has room. They are the
/// card's memory, which the system counts against the PC's commit: 64 of
/// them are 4 GiB.
fn spare_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        std::env::var("XORCIST_SPARE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(SPARE_KEPT, |n| n.clamp(SPARE, SPARE_KEPT))
    })
}

/// How many empty blocks of textures are kept now, for the log.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spares_now() -> usize {
    SPARES.load(Ordering::Relaxed)
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

const DEFAULT_RIPE_BLOCKS: usize = 12;

/// Whether textures' uploads take their memory from the staging pool
/// (`XORCIST_STAGING_POOL`; default on, even with `XORCIST_TEXTURE_POOL=0`;
/// `0`: as the texture pool is). With the texture pool off it was off too, and
/// every upload made a committed upload buffer of its own in system memory and
/// waited for it to be resident: on a 16 GB PC 157,000-175,000 residency waits
/// (52 s) against 31,000 (25 s) in the same room, 34.6 s of making staging
/// buffers against 0.3 s, and 18,000-21,000 hard faults a second against 2,600
/// (runs t1, t2, t4, 2026-11-29). The staging pool's pieces are only buffers;
/// the aliasing of textures cut from blocks stays with [`on`].
pub(crate) fn staging_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XORCIST_STAGING_POOL").as_deref() {
        Ok("0") => on(),
        _ => true,
    })
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`XORCIST_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("XORCIST_RIPE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_RIPE_BLOCKS)
    })
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
pub(crate) struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    pub(crate) fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    pub(crate) fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        Some(self.split(start, size, at, len))
    }

    /// The free range that holds `len` bytes at a multiple of `align` with
    /// the least left over: where it begins, and what it leaves.
    fn tightest(&self, len: u64, align: u64) -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        for (&start, &size) in &self.0 {
            let at = start.next_multiple_of(align);
            if at + len <= start + size {
                let left = size - len;
                if best.is_none_or(|(_, b)| left < b) {
                    best = Some((start, left));
                    if left == 0 {
                        break;
                    }
                }
            }
        }
        best
    }

    /// `len` bytes at a multiple of `align` from the free range that begins
    /// at `start`: where they are; `None` if they do not fit there.
    fn take_in(&mut self, start: u64, len: u64, align: u64) -> Option<u64> {
        let size = *self.0.get(&start)?;
        let at = start.next_multiple_of(align);
        (at + len <= start + size).then(|| self.split(start, size, at, len))
    }

    /// Takes `len` bytes at `at` out of the free range `start`, `size`.
    fn split(&mut self, start: u64, size: u64, at: u64, len: u64) -> u64 {
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        at
    }

    pub(crate) fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    size: u64,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// Bytes of its pieces taken and not free again (resting ones count).
    held: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Bytes in the free ranges of retained blocks.
    free_bytes: u64,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    budget: &'static AtomicUsize,
    retry_growth_at: u64,
    /// Blocks being made ahead by a thread outside the lock ([`take_from`]),
    /// counted as empty ones so that no two threads make the same one.
    making_ahead: usize,
    /// How a piece's place is chosen ([`Fit`]).
    fit: Fit,
    /// When a block was last added (ms, [`now`]): with [`trim_on`] its
    /// empty blocks are kept a while after ([`trimmed`]).
    grew: u64,
}

/// How [`Pool::cut`] chooses where a piece goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fit {
    /// The fullest block with room first ([`fullest_first`]), its lowest
    /// place that fits.
    Fullest,
    /// As [`Fit::Best`] with `XORCIST_TEX_COMPACT=1` ([`tex_compact`]), else
    /// as [`Fit::Fullest`]: the pools of textures.
    Textures,
    /// The free range with the least left over ([`Pool::best_fit`]), while
    /// the blocks that hold something have [`COMPACT_SLACK`] free.
    #[cfg_attr(not(test), allow(dead_code))]
    Best,
}

/// `XORCIST_TEX_COMPACT=1` (off by default): textures are cut from the free
/// range of their pool that fits them closest ([`Pool::best_fit`]) instead of
/// the lowest place of the fullest block. The card's figures in a downtown
/// drive (RTX 5070, Series X, card ledger): 600 to 860 MB free inside texture
/// blocks that hold something, while textures waited for card room. A hole
/// filled by the texture that fits it best leaves the wide ranges for the
/// wide textures, which otherwise opened new blocks; blocks under a quarter
/// full come last, so they still empty and go ([`Pool::reclaim`]).
fn tex_compact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("XORCIST_TEX_COMPACT");
        if on {
            tracing::info!(
                "texture blocks: textures go to the free range that fits them closest while {} MiB or more are free in blocks that hold something (XORCIST_TEX_COMPACT=1)",
                COMPACT_SLACK >> 20
            );
        }
        on
    })
}

/// Free bytes in the blocks that hold something under which [`Fit::Best`]
/// cuts as [`Fit::Fullest`] does: a block's worth.
const COMPACT_SLACK: u64 = BLOCK;

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Self::with_budget(most, &SPARES)
    }

    /// A pool of textures ([`Fit::Textures`]).
    const fn textures(most: usize) -> Pool<B> {
        let mut pool = Self::new(most);
        pool.fit = Fit::Textures;
        pool
    }

    const fn with_budget(most: usize, budget: &'static AtomicUsize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            free_bytes: 0,
            resting: VecDeque::new(),
            spare: 0,
            most,
            budget,
            retry_growth_at: 0,
            making_ahead: 0,
            fit: Fit::Fullest,
            grew: 0,
        }
    }

    /// Whether a piece is placed by [`Pool::best_fit`] now.
    fn best_fits(&self) -> bool {
        let best = match self.fit {
            Fit::Fullest => false,
            Fit::Textures => tex_compact(),
            Fit::Best => true,
        };
        best && self.slack() >= COMPACT_SLACK
    }

    /// The free bytes of the blocks that hold something (not those of
    /// empty blocks).
    fn slack(&self) -> u64 {
        let empty: u64 = self.blocks.iter().flatten().filter(|b| b.free.whole(b.size)).map(|b| b.size).sum();
        self.free_bytes.saturating_sub(empty)
    }

    /// Where `len` bytes at a multiple of `align` go in a ripe block: the
    /// free range that fits them with the least left over, of a block a
    /// quarter full or more; of the sparser ones (the empty ones among
    /// them) only if none of those fits; between ranges that leave the
    /// same, the fuller block. The block and the place, cut; `None`: no
    /// ripe block has room.
    fn best_fit(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut best: Option<(bool, u64, std::cmp::Reverse<u64>, usize, u64)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block.as_ref().filter(|b| ripe.is(b)) else { continue };
            let Some((start, left)) = block.free.tightest(len, align) else { continue };
            let key = (block.held * 4 < block.size, left, std::cmp::Reverse(block.held), i, start);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        let (.., i, start) = best?;
        let at = self.blocks[i].as_mut()?.free.take_in(start, len, align)?;
        Some((i, at))
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    /// (`make` runs with the pool borrowed; the pools of the process are
    /// taken from with [`take_from`], which makes blocks with their lock let go.)
    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    #[cfg(test)]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_sized(len, align, now, ripe, || make().map(|memory| (memory, BLOCK)))
    }

    #[cfg(test)]
    fn take_sized(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<(B, u64)>,
    ) -> Option<(Piece, B, bool)> {
        let (i, start) = match self.cut(len, align, now, ripe)? {
            Some(found) => found,
            None => {
                if !self.may_grow(now) {
                    return None;
                }
                let Some((memory, size)) = make() else {
                    self.failed_growth(now);
                    return None;
                };
                self.add_and_cut(memory, size, ripe.started, len, align)?
            }
        };
        if self.short_ahead(now, ripe) {
            match make() {
                Some((memory, size)) => {
                    self.add(memory, size, ripe.started);
                }
                None => self.failed_growth(now),
            }
        }
        self.taken(i, start, len, ripe)
    }

    /// Where a piece of `len` bytes was cut from a block there is: `None`
    /// if it is never pooled, `Some(None)` if no block has room.
    fn cut(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Option<Option<(usize, u64)>> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = None;
        if self.best_fits() {
            found = self.best_fit(len, align, ripe);
        } else {
            // The fullest block with room first ([`fullest_first`]), else the
            // first one with room.
            let mut order: Vec<usize> = (0..self.blocks.len()).collect();
            if fullest_first() {
                order.sort_by_key(|&i| std::cmp::Reverse(self.blocks[i].as_ref().map_or(0, |b| b.held)));
            }
            for i in order {
                if let Some(block) = self.blocks[i].as_mut()
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        if found.is_some() {
            self.free_bytes -= len;
        }
        Some(found)
    }

    /// Whether a block may be made now: a failed 64 MiB block must not
    /// trigger another driver call for each small texture. Existing free
    /// ranges remain usable during backoff.
    fn may_grow(&self, now: u64) -> bool {
        now >= self.retry_growth_at
    }

    fn failed_growth(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(GROWTH_BACKOFF_MS);
    }

    /// Adds a block just made and cuts the piece from it.
    fn add_and_cut(&mut self, memory: B, size: u64, made: u64, len: u64, align: u64) -> Option<(usize, u64)> {
        let i = self.add(memory, size, made);
        let start = self.blocks[i].as_mut()?.free.take(len, align)?;
        self.free_bytes -= len;
        Some((i, start))
    }

    /// Whether a block is to be made ahead: fewer are empty (or being made)
    /// than are wanted.
    fn short_ahead(&self, now: u64, ripe: Ripe) -> bool {
        ripe.ahead > 0
            && self.may_grow(now)
            && self.blocks.iter().flatten().filter(|b| b.free.whole(b.size)).count() + self.making_ahead < ripe.ahead
    }

    /// The piece cut at `start` of block `i`, its memory, and whether it was
    /// used before.
    fn taken(&mut self, i: usize, start: u64, len: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        let block = self.blocks[i].as_mut()?;
        if ripe.ahead > 0 && !ripe.is(block) {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        block.held += len;
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn add(&mut self, memory: B, size: u64, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        let since = crate::host::now_ms();
        self.blocks[i] = Some(Block { memory, free: Ranges::new(size), size, used_to: 0, made, since, held: 0 });
        self.free_bytes += size;
        self.grew = since;
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    fn rest_for(&self, len: u64, now: u64) -> Option<std::time::Duration> {
        let &(ready, _) = self.resting.iter().find(|(_, piece)| piece.len >= len)?;
        Some(std::time::Duration::from_millis(ready.saturating_sub(now).min(REST)))
    }

    fn staging_retry_after(&self, len: u64, now: u64) -> Option<std::time::Duration> {
        self.rest_for(len, now).or_else(|| (!self.may_grow(now))
            .then(|| std::time::Duration::from_millis(self.retry_growth_at - now)))
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        drop(self.reclaim(now, self.budget.load(Ordering::Relaxed), false));
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) -> Vec<B> {
        let mut retired = Vec::new();
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                self.free_bytes += piece.len;
                block.held = block.held.saturating_sub(piece.len);
                any |= block.free.whole(block.size);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if let Some(empty) = block.as_ref().filter(|b| b.free.whole(b.size)) {
                    spare += 1;
                    if spare > most {
                        self.free_bytes -= empty.size;
                        LET_GO[0].fetch_add(1, Ordering::Relaxed);
                        LET_GO[1].fetch_add(empty.size, Ordering::Relaxed);
                        if let Some(empty) = block.take() { retired.push(empty.memory); }
                    }
                }
            }
        }
        retired
    }

    /// Dedicated upload buffers can be released before their reuse delay
    /// when every piece has been returned. Never reuse their memory in
    /// place or touch blocks with a lease still held by a recording.
    fn reclaim_returned_upload_blocks(&mut self, now: u64) -> Vec<B> {
        let mut retired = self.reclaim(now, 0, true);
        if self.resting.is_empty() { return retired }
        let mut returned = vec![0; self.blocks.len()];
        for &(_, piece) in &self.resting {
            returned[piece.block] += piece.len;
        }
        for (slot, bytes) in self.blocks.iter_mut().zip(returned) {
            if bytes != 0 && slot.as_ref().is_some_and(|block| block.held == bytes)
                && let Some(block) = slot.take()
            {
                self.free_bytes -= block.size - block.held;
                LET_GO[0].fetch_add(1, Ordering::Relaxed);
                LET_GO[1].fetch_add(block.size, Ordering::Relaxed);
                retired.push(block.memory);
            }
        }
        self.resting.retain(|&(_, piece)| self.blocks[piece.block].is_some());
        retired
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// What the blocks hold now, for [`stats`].
    fn census(&self) -> Census {
        let mut c = Census::default();
        for block in self.blocks.iter().flatten() {
            c.blocks += 1;
            c.empty += u64::from(block.free.whole(block.size));
            let mut free = 0;
            for &len in block.free.0.values() {
                free += len;
                c.ranges += 1;
                c.largest = c.largest.max(len);
                if len >= 1 << 20 {
                    c.wide += len;
                }
            }
            c.free += free;
            // (Pieces that rest count as taken: they are not free yet.)
            c.full[((block.size - free) * 4 / block.size).min(3) as usize] += 1;
        }
        c.resting = self.resting.iter().map(|(_, piece)| piece.len).sum();
        c
    }

    /// The blocks by how full they are: under a quarter, a quarter to a
    /// half, a half to three quarters, and more.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn fullness(&self) -> [u64; 4] {
        let mut n = [0u64; 4];
        for block in self.blocks.iter().flatten() {
            n[((block.held * 4 / block.size) as usize).min(3)] += 1;
        }
        n
    }
}

/// Whether a piece is cut from the fullest block that has room for it
/// (`XORCIST_POOL_FULLEST=0`: from the first one, as before). Cut from the
/// first one, new textures filled the holes old ones left in every block, so
/// that a block was seldom empty and let go: in run f-s1 the texture blocks
/// held 9.3 GB with 0.6 to 1.9 GB of them free. Cut from the fullest, the
/// sparse ones empty as their textures go and are let go
/// ([`Pool::reclaim`]).
fn fullest_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_POOL_FULLEST").is_none_or(|v| v != "0"))
}

/// A pool's blocks at one moment: how many there are and how many of them
/// are empty; the bytes free in them now, in how many ranges, the largest of
/// those, and the bytes in ranges of 1 MiB and more; the bytes of pieces
/// given back that rest; and the blocks by how full they are, in quarters.
#[derive(Default)]
struct Census {
    blocks: u64,
    empty: u64,
    free: u64,
    ranges: u64,
    largest: u64,
    wide: u64,
    resting: u64,
    full: [u64; 4],
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::textures(SPARE_KEPT));
/// Blocks of their own for the textures placed at multiples of 4 KiB
/// ([`small_placement`], [`small_apart`]).
static SMALL: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::textures(SPARE_KEPT));

/// Whether the textures placed at multiples of 4 KiB are cut from blocks of
/// their own, never beside a texture of 64 KiB multiples
/// (`XORCIST_POOL_SMALL_APART=0`: from the same blocks, as before).
///
/// Run f-ps1 (`XORCIST_POOL_SMALL=1`, the same blocks): the house's walls
/// black from their first frame, every time, and no line in the log. A probe
/// on the card (RTX 4070 Ti SUPER) placed ten kinds of the title's small
/// textures side by side at 4 KiB, eight of a kind and one of each, and all
/// kept their own bytes: the card lays them out where they were placed. What is left is a small texture in the same 64 KiB of a
/// block as a texture of 64 KiB multiples (the card maps a block's memory
/// in pages of one size or the other); apart, none is.
fn small_apart() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_POOL_SMALL_APART").is_none_or(|v| v != "0"))
}

/// The pool a texture of `alignment` is cut from, and whether it is the
/// one of small textures.
fn pool_for(alignment: u64, apart: bool) -> (&'static Mutex<Pool<ID3D12Heap>>, bool) {
    let small = apart && alignment < 64 << 10;
    (if small { &SMALL } else { &TEXTURES }, small)
}

// Parked textures (`XORCIST_TEX_PARK=1`; off by default).

/// Whether host copies of title textures the card has no room for are made
/// whole in the PC's memory ("parked") instead of from their small levels,
/// and whether texture blocks on the card grow only while the card has room.
///
/// Why (card ledger and census, RTX 5070, Series X downtown, 2026-12-01
/// runs n10/n11): the texture queue's room is the card's whole use against
/// its line, and the card's use outside textures (6.6 GB with 1.7 GB the
/// ledger cannot name) leaves about 3.1 GB of the line to textures while
/// they hold 4.6 GB of blocks. So every new texture was made from its small
/// levels (10,000-60,000 waiting to grow), and the blocks still grew: a
/// grown copy that fit no hole of the fragmented blocks took a new block
/// whatever the room, and the card stood at 11.2 GB of a 10.75 GB budget.
///
/// Parked, a texture is whole from the first frame it is shown (the shaders
/// read it over the bus; slower, never blurred). A card block is made only
/// while the texture pass found room ([`park_card_room`]); a texture that
/// fits no hole then is parked. The parked pools' blocks are the PC's memory
/// ([`parked_heap`]): `D3D12_HEAP_TYPE_CUSTOM`, `MEMORY_POOL_L0`, no CPU
/// access, which a discrete card's shaders sample from like its own.
pub(crate) fn park_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("XORCIST_TEX_PARK");
        if on {
            tracing::info!(
                "texture park: a texture the card has no room for is made whole in the PC's memory, never from its small levels; \
                 texture blocks on the card are made only while the card has room and is under {} MB (XORCIST_TEX_PARK=1)",
                park_card_target() >> 20
            );
        }
        on
    })
}

/// The card's use (DXGI's figure) over which no texture block is made on it
/// with [`park_on`] (`XORCIST_TEX_PARK_CARD_MB`, 9600).
pub(crate) fn park_card_target() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        // Not given: 9600, or nine tenths of the player's video memory limit
        // (`XORCIST_VRAM_BUDGET_MB`) where that is lower: with an 8 GB limit
        // the texture blocks kept growing to 9600 (run c1-budget8: card
        // 8.7 to 8.9 GB of an 8192 MB budget).
        let limit = std::env::var("XORCIST_VRAM_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|mb| *mb > 0);
        let default = limit.map_or(9600, |mb| (mb * 9 / 10).min(9600));
        std::env::var("XORCIST_TEX_PARK_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default).max(1024)
            << 20
    })
}

/// Whether a card block may be made for a texture now ([`park_on`]): set by
/// each texture pass ([`park_card_room`]).
static CARD_ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// The card's bytes texture blocks may still take before the next texture
/// pass weighs the card again ([`park_card_room`]): each block made takes
/// [`BLOCK`] of it ([`card_block_allowed`]). The pass's word alone let one
/// pass make blocks past the target, DXGI's figure lagging the blocks made.
static CARD_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
/// The card is over the park's target ([`park_card_target`]): no texture is
/// placed in a card hole either, so its texture blocks empty and go
/// ([`room`] keeps none spare then) while new copies are parked, whole.
/// `XORCIST_TEX_PARK_HOLES=1`: holes used all the same, as before.
static CARD_OVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The bytes texture blocks may take now for a pass that found `room` with
/// the card at `memory`: what a block more leaves under `target`
/// ([`card_may_grow`]); none without room.
pub(crate) fn card_headroom(room: bool, memory: Option<[u64; 4]>, target: u64) -> u64 {
    match memory {
        _ if !room => 0,
        None => u64::MAX,
        Some([_, used, ..]) => target.saturating_sub(used),
    }
}

/// Takes a block's bytes from `headroom` if it has them ([`CARD_HEADROOM`]).
fn take_headroom(headroom: &AtomicU64) -> bool {
    headroom
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| match left {
            u64::MAX => Some(u64::MAX),
            left if left >= BLOCK => Some(left - BLOCK),
            _ => None,
        })
        .is_ok()
}

/// Whether the card's use is over `target` ([`CARD_OVER`]).
pub(crate) fn card_over(memory: Option<[u64; 4]>, target: u64) -> bool {
    memory.is_some_and(|[_, used, ..]| used > target)
}

fn park_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On unless `XORCIST_TEX_PARK_HOLES=0`. With holes shut over the target the
    // card never came back under it (what is not texture keeps it there), so
    // every new copy was parked for the rest of the run: 73,277 textures and
    // 7.1 GB in PC memory with 2.1 GB free in the card's own blocks, 12.9 fps
    // and 41.5 GB committed (run q-base, 2026-12-01); with holes used: 2,382
    // parked (692 MB), 14.0 fps, 33.3 GB, and still no slot refused or held
    // (run q-holes).
    *ON.get_or_init(|| std::env::var("XORCIST_TEX_PARK_HOLES").map_or(true, |v| v.trim() != "0"))
}

/// Whether a texture pass that found `room` (`crate::resource::room`) with
/// the card at `memory` lets texture blocks be made on the card: room, and
/// a block more keeps the card's use at or under `target`.
pub(crate) fn card_may_grow(room: bool, memory: Option<[u64; 4]>, target: u64) -> bool {
    room && memory.is_none_or(|[_, used, ..]| used.saturating_add(BLOCK) <= target)
}

/// The texture pass's word on card blocks ([`card_may_grow`]).
pub(crate) fn park_card_room(room: bool, memory: Option<[u64; 4]>) {
    let target = park_card_target();
    CARD_ROOM.store(card_may_grow(room, memory, target), Ordering::Relaxed);
    CARD_HEADROOM.store(card_headroom(room, memory, target), Ordering::Relaxed);
    CARD_OVER.store(card_over(memory, target), Ordering::Relaxed);
}

/// Empty parked blocks kept per parked pool (the PC's memory).
const PARK_SPARE: usize = 1;
static PARK_SPARES: AtomicUsize = AtomicUsize::new(PARK_SPARE);
/// Blocks of parked textures made ahead at most ([`Ripe`]).
const PARK_AHEAD: usize = 1;

static PARKED: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::with_budget(PARK_SPARE, &PARK_SPARES));
/// The parked textures placed at multiples of 4 KiB, apart as on the card
/// ([`small_apart`]).
static PARKED_SMALL: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::with_budget(PARK_SPARE, &PARK_SPARES));

/// The parked pool for a texture of `alignment`.
fn parked_pool_for(alignment: u64, apart: bool) -> &'static Mutex<Pool<ID3D12Heap>> {
    if apart && alignment < 64 << 10 { &PARKED_SMALL } else { &PARKED }
}

fn is_parked_pool(pool: &'static Mutex<Pool<ID3D12Heap>>) -> bool {
    std::ptr::eq(pool, &PARKED) || std::ptr::eq(pool, &PARKED_SMALL)
}

/// Counters of [`park_on`], since the start, by the indices below.
pub(crate) static PARK: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Textures parked (made in the PC's memory), and their pieces' bytes.
pub(crate) const PARK_MADE: usize = 0;
pub(crate) const PARK_MADE_BYTES: usize = 1;
/// Parked textures gone, and their pieces' bytes.
pub(crate) const PARK_GONE: usize = 2;
pub(crate) const PARK_GONE_BYTES: usize = 3;
/// Card blocks not made for want of room.
pub(crate) const PARK_CARD_REFUSED: usize = 4;
/// Parked blocks made.
pub(crate) const PARK_BLOCKS_MADE: usize = 5;
/// Textures placed on the card in a hole while card blocks could not grow.
pub(crate) const PARK_HOLE_USED: usize = 6;
/// Textures parked though a card hole had room, the card being over the
/// target ([`CARD_OVER`]).
pub(crate) const PARK_HOLE_SHUT: usize = 7;

/// Parked textures now: how many and their pieces' bytes.
pub(crate) fn parked_now() -> [u64; 2] {
    let n = |i: usize| PARK[i].load(Ordering::Relaxed);
    [n(PARK_MADE).saturating_sub(n(PARK_GONE)), n(PARK_MADE_BYTES).saturating_sub(n(PARK_GONE_BYTES))]
}

/// The parked pools' blocks and the bytes free in them; the card's texture
/// blocks and the bytes free in them. For the park's line.
pub(crate) fn park_blocks() -> [u64; 4] {
    let figures = |pools: [&'static Mutex<Pool<ID3D12Heap>>; 2]| {
        let mut out = [0u64; 2];
        for pool in pools {
            let p = lock(pool);
            out[0] += p.blocks.iter().flatten().count() as u64;
            out[1] += p.free_bytes;
        }
        out
    };
    let [pb, pf] = figures([&PARKED, &PARKED_SMALL]);
    let [cb, cf] = figures([&TEXTURES, &SMALL]);
    [pb, pf, cb, cf]
}

/// A block of the card's memory for textures (`None`: refused, said).
fn card_block(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::fresh(1),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = crate::memcalls::metered(crate::memcalls::Api::D3d12Made, desc.SizeInBytes as usize, || unsafe { device.CreateHeap(&desc, &mut heap) }) {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, bytes, "no block of texture memory");
    }
    if let Some(h) = &heap {
        // (Whole and spare until textures are placed in it.)
        crate::cardledger::heap(h, crate::cardledger::Kind::TextureBlockSpare);
    }
    if let Some(h) = &heap
        && let Err(e) = crate::host::resident_soon(device, h, true)
    {
        tracing::warn!(error = %e, bytes, "a block of texture memory is not resident");
        return None;
    }
    heap
}

/// The heap properties of parked blocks: the PC's memory, which the CPU
/// does not map (a texture of the card's own layout may lie there).
fn parked_properties() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

/// A block of the PC's memory for parked textures ([`park_on`]).
fn parked_heap(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: parked_properties(),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::fresh(1),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = crate::memcalls::metered(crate::memcalls::Api::D3d12Made, desc.SizeInBytes as usize, || unsafe { device.CreateHeap(&desc, &mut heap) }) {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, "no block of the PC's memory for parked textures");
    }
    if let Some(h) = &heap {
        // (The ledger counts it as the PC's memory by its properties.)
        crate::cardledger::heap(h, crate::cardledger::Kind::TextureBlockSpare);
        PARK[PARK_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(h) = &heap
        && let Err(e) = crate::host::resident_soon(device, h, true)
    {
        tracing::warn!(error = %e, "a block of parked textures is not resident");
        return None;
    }
    heap
}

/// [`Ripe::now`] for the parked pools: fewer blocks made ahead.
fn park_ripe() -> Ripe {
    let r = Ripe::now();
    Ripe { ahead: r.ahead.min(PARK_AHEAD), ..r }
}

thread_local! {
    /// The texture this thread makes now goes to the parked pools whatever
    /// the card's room ([`parked_next`]).
    static PARK_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the textures it makes in blocks parked ([`park_on`]).
pub(crate) fn parked_next<T>(f: impl FnOnce() -> T) -> T {
    let was = PARK_NEXT.with(|p| p.replace(true));
    let out = f();
    PARK_NEXT.with(|p| p.set(was));
    out
}

/// Whether `texture` lies in a parked block (`Some(true)`), a card block
/// (`Some(false)`), or in no block of the pools (`None`).
pub(crate) fn is_parked(texture: &ID3D12Resource) -> Option<bool> {
    let (pool, _) = block_of(texture)?;
    let at = |p: &'static Mutex<Pool<ID3D12Heap>>| std::ptr::from_ref(p) as usize;
    Some(pool == at(&PARKED) || pool == at(&PARKED_SMALL))
}

/// The card's texture blocks (both pools, as [`block_of`] names them) and the
/// thousandths of each that pieces hold.
pub(crate) fn card_block_fullness() -> std::collections::HashMap<(usize, usize), u64> {
    let mut out = std::collections::HashMap::new();
    for pool in [&TEXTURES, &SMALL] {
        let at = std::ptr::from_ref(pool) as usize;
        let p = lock(pool);
        for (i, block) in p.blocks.iter().enumerate() {
            if let Some(block) = block {
                out.insert((at, i), block.held.saturating_mul(1000) / block.size.max(1));
            }
        }
    }
    out
}

/// Whether a texture made now goes straight to the parked pools.
fn park_forced() -> bool {
    park_on() && PARK_NEXT.with(std::cell::Cell::get)
}

/// Whether a block of the card may be made for a texture now: always without
/// [`park_on`]; with it, while the last texture pass said so.
fn card_block_allowed() -> bool {
    !park_on() || CARD_ROOM.load(Ordering::Relaxed) && take_headroom(&CARD_HEADROOM)
}

/// Whether a texture may go in a card hole now: always without
/// [`park_on`]; with it, while the card is not over the target ([`CARD_OVER`]).
fn card_hole_allowed() -> bool {
    !park_on() || park_holes() || !CARD_OVER.load(Ordering::Relaxed)
}
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::with_budget(STAGING_KEPT, &STAGING_SPARES));
static UPLOADS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::with_budget(BUFFERS_KEPT, &BUFFER_SPARES));
static SHARED: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::with_budget(BUFFERS_KEPT, &BUFFER_SPARES));

/// A required upload may retry after a suitable piece has rested or the
/// growth backoff expires. The caller waits with the pool unlocked.
pub(crate) fn staging_retry_delay(bytes: u64) -> Option<std::time::Duration> {
    let len = bytes.checked_next_multiple_of(512)?;
    if !staging_on() || len == 0 || len > BLOCK / 2 { return None }
    lock(&STAGING).staging_retry_after(len, now())
}

/// Reclaim empty upload buffers even during a burst with no Present. A
/// failed required allocation can also retire fully returned blocks during
/// their reuse delay. Proactive trimming leaves them available for reuse.
pub(crate) fn release_empty_staging_blocks(needed: bool) -> u64 {
    let Ok(mut pool) = STAGING.try_lock() else {
        crate::host::sweeper::skipped();
        return 0;
    };
    let retired = if needed { pool.reclaim_returned_upload_blocks(now()) } else { pool.reclaim(now(), 0, true) };
    drop(pool);
    // SAFETY: the upload buffers are live and owned by this vector.
    retired.iter().map(|upload| unsafe { upload.0.GetDesc() }.Width).sum()
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A growth callback can defer before making a driver allocation. Only
/// an allocation actually tried and refused starts the growth backoff.
enum BlockGrowth<B> {
    Deferred,
    Attempted(Option<(B, u64)>),
}

/// [`Pool::take_ripe`] of a pool behind a lock, with blocks made while the
/// lock is let go. Making one is a 64 MiB heap or upload buffer, made
/// resident and waited for until it is mapped (`crate::host::resident`,
/// `crate::host::mapped`): a tenth of a millisecond to some, but over a
/// second near the card's budget (`MakeResident` waits for the system to
/// evict first). Under the lock every thread that took a texture, or gave
/// one back, waited for that.
///
/// `ripe` is asked again once a block is made: a block is ripe once the
/// submissions begun before it was made have finished, so its mark is
/// taken after the making (a mark taken before would be too low).
///
/// Two threads that both find no room may each make a block; the second
/// is a block made ahead, or a spare that [`Pool::reclaim`] lets go.
fn take_from<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    len: u64,
    align: u64,
    ripe: impl Fn() -> Ripe,
    mut make: impl FnMut() -> Option<B>,
) -> Option<(Piece, B, bool)> {
    take_from_with_growth(pool, len, align, ripe, || BlockGrowth::Attempted(make().map(|memory| (memory, BLOCK))))
}

fn take_from_with_growth<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    len: u64,
    align: u64,
    ripe: impl Fn() -> Ripe,
    mut make: impl FnMut() -> BlockGrowth<B>,
) -> Option<(Piece, B, bool)> {
    let first = ripe();
    let mut p = lock(pool);
    let (i, start) = match p.cut(len, align, now(), first)? {
        Some(found) => found,
        None => {
            if !p.may_grow(now()) {
                return None;
            }
            drop(p);
            let made = make();
            let mark = ripe().started;
            p = lock(pool);
            let (memory, size) = match made {
                BlockGrowth::Deferred => return None,
                BlockGrowth::Attempted(Some(memory)) => memory,
                BlockGrowth::Attempted(None) => {
                    p.failed_growth(now());
                    return None;
                }
            };
            p.add_and_cut(memory, size, mark, len, align)?
        }
    };
    let ahead = p.short_ahead(now(), first);
    if ahead {
        p.making_ahead += 1;
    }
    let taken = p.taken(i, start, len, first);
    drop(p);
    if ahead {
        /// Counts the block as made (or not) even if `make` unwinds.
        struct Making<B: Clone + 'static>(&'static Mutex<Pool<B>>);
        impl<B: Clone + 'static> Drop for Making<B> {
            fn drop(&mut self) {
                let mut p = lock(self.0);
                p.making_ahead = p.making_ahead.saturating_sub(1);
            }
        }
        let making = Making(pool);
        let made = make();
        let mark = ripe().started;
        let mut p = lock(pool);
        // Counted off under the same lock the block is added under.
        std::mem::forget(making);
        p.making_ahead = p.making_ahead.saturating_sub(1);
        match made {
            BlockGrowth::Deferred => {}
            BlockGrowth::Attempted(Some((memory, size))) => {
                p.add(memory, size, mark);
            }
            BlockGrowth::Attempted(None) => p.failed_growth(now()),
        }
    }
    taken
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Free bytes available for placement in existing texture blocks.
/// Returned pieces begin contributing when reclaim makes their ranges reusable.
pub(crate) fn texture_room() -> u64 {
    lock(&TEXTURES).free_bytes + lock(&SMALL).free_bytes
}

/// The widest free range a texture of `bytes` can take without a new block:
/// in the pool it goes to ([`pool_for`], told by its size: [`widest_for`]).
/// Unlike [`texture_room`], pieces that rest are not in it, nor is free space
/// split into ranges too small to use. Taking the wider of the two pools for
/// every texture let small faces through on the large pool's room while their
/// own pool grew a block for each burst: 2026-11-30, 1.25 million faces over
/// the line in 20 minutes with none refused at the whole card, and the card at
/// 13.7 GB of a 10.6 GB budget.
pub(crate) fn texture_widest_free(bytes: u64) -> u64 {
    let widest = |p: &Pool<_>| p.blocks.iter().flatten().flat_map(|b| b.free.0.values()).copied().max().unwrap_or(0);
    let small = (small_apart() && small_placement()).then(|| widest(&lock(&SMALL)));
    widest_for(bytes, widest(&lock(&TEXTURES)), small)
}

/// The bytes a texture of `bytes` that would get no new block can take: its
/// pool's widest range after the start is aligned (`large`, `small`: each
/// pool's widest range; `small` is `None` when small textures share the large
/// pool). The host places a texture at 4 KiB, in the small pool, only when
/// its most detailed level is 64 KiB or less: a texture of 64 KiB or less in
/// all goes there, one over 256 KiB cannot (its first level is over 64 KiB
/// whatever its levels and layers), and between the two, where the size alone
/// does not tell, it must fit in either. Before, a large texture was refused
/// on the small pool's room (#4199 review).
fn widest_for(bytes: u64, large: u64, small: Option<u64>) -> u64 {
    const LARGE_ALIGN: u64 = 64 << 10;
    const SMALL_ALIGN: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let large = large.saturating_sub(LARGE_ALIGN - 1);
    let Some(small) = small.map(|s| s.saturating_sub(SMALL_ALIGN - 1)) else {
        return large;
    };
    match bytes {
        0..=0x1_0000 => small,
        0x1_0001..=0x4_0000 => large.min(small),
        _ => large,
    }
}


/// The texture blocks (both pools) that hold nothing: how many, and their
/// bytes. For the card ledger's report.
pub(crate) fn empty_texture_blocks() -> [u64; 2] {
    let mut empty = [0; 2];
    for pool in [&TEXTURES, &SMALL] {
        for block in lock(pool).blocks.iter().flatten().filter(|b| b.held == 0) {
            empty[0] += 1;
            empty[1] += block.size;
        }
    }
    empty
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn memory() -> [u64; 2] {
    let textures = (lock(&TEXTURES).blocks() + lock(&SMALL).blocks()) as u64 * BLOCK;
    let staging = lock(&STAGING).blocks.iter().flatten().map(|block| block.size).sum::<u64>();
    [textures >> 20, staging >> 20]
}

/// Whether the texture blocks are counted in the log every five seconds
/// (`XORCIST_POOL_STATS=1`; off by default): how full the blocks are, how
/// their free bytes lie, the textures by the size of their pieces, and what
/// the small ones would hold at multiples of 4 KiB ([`small_placement`]),
/// which costs one more question of the host for each texture made.
///
/// What it showed on an RTX 4070 Laptop (8 GiB), Series S profile,
/// 2026-11-27, five minutes into a run with `XORCIST_POOL_SMALL=0`: 57
/// blocks (3,648 MB) for 2,387 MB of textures, 1,260 MB of them free in 1,655
/// ranges, 25 blocks less than half full and none empty; 13,363 of 15,836
/// textures in pieces of 64 KiB, and 13,748 that would hold 222 MB at
/// multiples of 4 KiB where they held 907 MB.
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_POOL_STATS").is_some_and(|v| v == "1"))
}

/// The live textures by their piece's bytes (64 KiB and less, to 256 KiB, to
/// 1 MiB, to 4 MiB, more): how many, and the bytes.
static LIVE: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// The live textures that could lie at multiples of 4 KiB and do not: how
/// many, the bytes their pieces hold, and the bytes they would hold there.
static SMALLER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn class(len: u64) -> usize {
    match len {
        0..=0x1_0000 => 0,
        0x1_0001..=0x4_0000 => 1,
        0x4_0001..=0x10_0000 => 2,
        0x10_0001..=0x40_0000 => 3,
        _ => 4,
    }
}

/// A texture took `piece` (`made`) or gave it back; `small`: the bytes it
/// would hold at multiples of 4 KiB, 0 if it could not lie there or was not
/// asked ([`stats_on`]).
fn counted(piece: Piece, small: u64, made: bool) {
    let step = |counter: &AtomicU64, by: u64| {
        if made {
            counter.fetch_add(by, Ordering::Relaxed);
        } else {
            counter.fetch_sub(by, Ordering::Relaxed);
        }
    };
    let live = &LIVE[class(piece.len)];
    step(&live[0], 1);
    step(&live[1], piece.len);
    if small != 0 {
        step(&SMALLER[0], 1);
        step(&SMALLER[1], piece.len);
        step(&SMALLER[2], small);
    }
}

/// The log's line of [`stats_on`].
fn stats() {
    let c = lock(&TEXTURES).census();
    let live: [[u64; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| LIVE[i][j].load(Ordering::Relaxed)));
    let smaller: [u64; 3] = std::array::from_fn(|i| SMALLER[i].load(Ordering::Relaxed));
    let mb = |bytes: u64| bytes >> 20;
    tracing::info!(
        "texture blocks (XORCIST_POOL_STATS=1): {} of them ({} MB), {} MB held by {} textures, {} MB free now in {} ranges (the largest \
         {} KB; {} MB of it in ranges of 1 MiB and more), {} MB resting, {} blocks empty; blocks by how full: {} under a quarter, {} \
         under a half, {} under three quarters, {} above; textures by their piece: {} of 64 KiB ({} MB), {} to 256 KiB ({} MB), {} to \
         1 MiB ({} MB), {} to 4 MiB ({} MB), {} larger ({} MB); {} of them could lie at multiples of 4 KiB and would hold {} MB where \
         they hold {} MB",
        c.blocks,
        mb(c.blocks * BLOCK),
        mb(HELD.load(Ordering::Relaxed)),
        live.iter().map(|l| l[0]).sum::<u64>(),
        mb(c.free),
        c.ranges,
        c.largest >> 10,
        mb(c.wide),
        mb(c.resting),
        c.empty,
        c.full[0],
        c.full[1],
        c.full[2],
        c.full[3],
        live[0][0],
        mb(live[0][1]),
        live[1][0],
        mb(live[1][1]),
        live[2][0],
        mb(live[2][1]),
        live[3][0],
        mb(live[3][1]),
        live[4][0],
        mb(live[4][1]),
        smaller[0],
        mb(smaller[2]),
        mb(smaller[1]),
    );
}

/// For the memory line: texture blocks by how full they are ([`Pool::fullness`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn texture_fullness() -> [u64; 4] {
    lock(&TEXTURES).fullness()
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct StagingGrowth {
    preferred: u64,
    retry_full_at: u64,
}

impl StagingGrowth {
    /// Reuse a successful smaller size during the pool's backoff interval.
    /// On a small host under pressure, grow by 64 KiB-aligned requests
    /// above the staging floor. A power-of-two block can pin nearly twice
    /// the upload footprint before the recording's fence completes.
    fn make<T>(
        &mut self,
        bytes: u64,
        now: u64,
        block_floor: u64,
        mut make: impl FnMut(u64) -> windows::core::Result<T>,
    ) -> Result<(T, u64), (u64, windows::core::Error)> {
        let minimum = bytes.next_multiple_of(64 << 10);
        let pressured = block_floor == PRESSURED_STAGING_BLOCK;
        let request = if pressured { minimum } else { minimum.next_power_of_two() };
        let full = block_floor.max(request).min(BLOCK);
        let mut size = if now >= self.retry_full_at {
            full
        } else if self.preferred >= minimum {
            self.preferred.min(full)
        } else {
            request
        };
        let starting_size = size;
        loop {
            match make(size) {
                Ok(memory) => {
                    if size < starting_size {
                        self.preferred = size;
                        self.retry_full_at = now.saturating_add(GROWTH_BACKOFF_MS);
                    }
                    return Ok((memory, size));
                }
                Err(error) if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY && size > minimum => {
                    size = if size > (16 << 20) { (size / 2).max(minimum) } else { minimum };
                }
                Err(error) => return Err((size, error)),
            }
        }
    }
}

static STAGING_GROWTH: Mutex<StagingGrowth> = Mutex::new(StagingGrowth { preferred: BLOCK, retry_full_at: 0 });

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !staging_on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.checked_next_multiple_of(512)?;
    let (piece, memory, _) = take_from_with_growth(&STAGING, bytes, 512, || Ripe::ALL, || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return BlockGrowth::Deferred;
        }
        // Copy the growth preference so neither lock is held across D3D12 calls.
        let previous = *lock(&STAGING_GROWTH);
        let mut growth = previous;
        // Live texture uploads and recording chunks share this pool. The
        // Radeon 780M world-entry burst grew staging by hundreds of MiB in
        // one frame, and the next required 64-KiB tile heap failed. Smaller
        // blocks limit the unused pages pinned by short upload leases.
        let floor = if crate::residency::small_host_ram() {
            if crate::residency::pressured() { PRESSURED_STAGING_BLOCK } else { SMALL_STAGING_BLOCK }
        } else if trim_on() || crate::residency::pressured() {
            TRIM_BLOCK
        } else {
            BLOCK
        };
        BlockGrowth::Attempted(match growth.make(bytes, now(), floor, |size| host.try_upload_buffer_own(size)) {
            Ok(((buffer, data), size)) => {
                if growth != previous {
                    growth.retry_full_at = now().saturating_add(GROWTH_BACKOFF_MS);
                    *lock(&STAGING_GROWTH) = growth;
                }
                crate::host::name(&buffer, || "staging of textures (a block)".into());
                crate::cardledger::shared_use(&buffer, crate::cardledger::Use::TexStaging);
                Some((Upload(buffer, data), size))
            }
            Err((size, error)) => {
                crate::host::Host::report_upload_error(size, &error);
                None
            }
        })
    })?;
    let owned = StagingPiece(piece);
    // The texture upload leaves unavailable guest texels untouched. Zero
    // the lease explicitly even when it came from a new committed block.
    // SAFETY: the allocator owns this exact range until `owned` is dropped.
    let data = unsafe { memory.1.add(piece.start as usize) };
    // SAFETY: `bytes` is the size of the leased range starting at `data`.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// What [`counted`] was told of it.
    small: u64,
    /// The pool the piece goes back to.
    to: &'static Mutex<Pool<ID3D12Heap>>,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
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
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if std::ptr::eq(gone.to, &TEXTURES) || std::ptr::eq(gone.to, &SMALL) {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                crate::cardledger::unplace(crate::cardledger::Kind::TextureBlockSpare, crate::cardledger::Kind::TextureBlockUsed, gone.piece.len);
                counted(gone.piece, gone.small, false);
            } else if is_parked_pool(gone.to) {
                PARK[PARK_GONE].fetch_add(1, Ordering::Relaxed);
                PARK[PARK_GONE_BYTES].fetch_add(gone.piece.len, Ordering::Relaxed);
            }
            lock(gone.to).give(gone.piece, now());
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (as before; `XORCIST_POOL_SMALL=0`:
/// at multiples of 64 KiB, as every other texture).
///
/// Ported from Belobug/Xorcist-Belobug-AMD c278f0d, where 64 KiB multiples
/// are the default: the two device losses of the night of 2026-11-25 with
/// the pool in that fork's report (runs steps-ab2 and start-3) faulted in
/// the same kind of texture: 256x256, block-compressed, 7 levels, placed at
/// a 4 KiB multiple that is no 64 KiB one (offsets 0x406000 and 0x3fe6000 of
/// their blocks), never used before, read by the card the moment its slot
/// was made; the descriptor's base of both lies 0xa000 into the piece, on a
/// 64 KiB multiple, and its first level of 32 KiB from there ends 0x2000
/// past the piece. Why the card faulted there is not proven; textures at
/// 64 KiB multiples have none of that, for some memory (at most 60 KiB a
/// small texture). On an RTX 2060 (driver 621.14) the descriptor's base
/// moved with the offset and no further. The same build, Series S, the
/// switch alone: 13,259 textures of 64 KiB and less held 152 MB, 5,021 MB
/// in use against 5,839 MB with it off, the settled frame 12.5-13 fps
/// (77-80 ms, the card about 93 % busy) against about 10 fps and 100 ms.
/// No device loss. The texture queue was still just over its line (5,044
/// against 4,579). The play logs were captured on 2026-11-28 at 20:28 and 19:45.
fn small_placement() -> bool {
    // `XORCIST_HOT_AB` file: new placements only (each piece keeps the alignment it was made with).
    if let Some(v) = crate::hot::over("XORCIST_POOL_SMALL") {
        return v != "0";
    }
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("XORCIST_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly. (Ported
/// from Belobug/Xorcist-Belobug-AMD c278f0d.)
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::error!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    if !crate::descriptor::host::show_new_later() {
        return;
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made (with
/// `crate::descriptor::host::show_new_later` only). Ported from
/// Belobug/Xorcist-Belobug-AMD 4cd2d13.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index (`crate::descriptor::host::show_new_later`).
/// Every device loss with the pool in the report of
/// Belobug/Xorcist-Belobug-AMD (runs n08, n11, n15, steps-ab2, start-3 and a
/// user's play-1125-2107) was a page fault at the first byte of a texture
/// made that very millisecond, its title slot changed "at once" while lists
/// sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// The private data a resource cut from a block holds ([`Reclaim`]).
const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `resource` was cut from a block of this module's.
#[cfg(test)]
fn in_block(resource: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: asks only the size of the private data, if there is any.
    unsafe { resource.GetPrivateData(&KEY, &mut size, None) }.is_ok() && size > 0
}

/// Whether `texture` was placed inside a pool block (so D3D12 aliasing
/// barriers are legal on it; committed fallback textures > `TEXTURE_BLOCK`
/// must not receive aliasing barriers or `Close()` fails with `E_INVALIDARG`).
pub(crate) fn is_pooled(texture: &ID3D12Resource) -> bool {
    if !on() {
        return false;
    }
    let mut size = 0u32;
    // SAFETY: querying presence with `None` writes only `size` and does not AddRef.
    unsafe { texture.GetPrivateData(&KEY, &mut size, None).is_ok() }
}

/// The block `texture` was cut from, as (its pool's address, the block's
/// index); `None` when it was not cut from a block. For
/// [`sparse_texture_blocks`]: no pool is locked.
pub(crate) fn block_of(texture: &ID3D12Resource) -> Option<(usize, usize)> {
    let mut size = std::mem::size_of::<*mut c_void>() as u32;
    let mut unknown: *mut c_void = std::ptr::null_mut();
    // SAFETY: the private data under `KEY` is only ever a `Reclaim` of ours
    // (`give_back_to`); D3D12 hands the interface back with a reference
    // added, which `release` takes away again. The texture keeps its own
    // reference throughout, so this never frees the piece.
    unsafe {
        texture.GetPrivateData(&KEY, &mut size, Some((&raw mut unknown).cast())).ok()?;
        if unknown.is_null() {
            return None;
        }
        let reclaim = &*unknown.cast::<Reclaim>();
        let at = (std::ptr::from_ref(reclaim.to) as usize, reclaim.piece.block);
        release(unknown);
        Some(at)
    }
}

/// The blocks of textures (both pools) that hold something but are less than
/// `per_mille` thousandths full, as [`block_of`] names them: those that
/// letting their idle textures go may empty and give back
/// (`crate::resource`'s compaction under the PC's commit).
pub(crate) fn sparse_texture_blocks(per_mille: u64) -> std::collections::HashSet<(usize, usize)> {
    let mut sparse = std::collections::HashSet::new();
    for pool in [&TEXTURES, &SMALL] {
        let at = std::ptr::from_ref(pool) as usize;
        let pool = lock(pool);
        for (i, block) in pool.blocks.iter().enumerate() {
            if let Some(block) = block
                && block.held > 0
                && block.held.saturating_mul(1000) < block.size.saturating_mul(per_mille)
            {
                sparse.insert((at, i));
            }
        }
    }
    sparse
}

/// For the defragmentation of texture blocks (`XORCIST_TEX_DEFRAG=1`,
/// `crate::resource`'s `texres`): free bytes inside the blocks of textures
/// that hold something (both pools), and the blocks that hold something
/// and are under `per_mille` thousandths full, emptiest first, at most
/// `most`, as [`block_of`] names them, with the bytes they hold.
pub(crate) fn texture_blocks_sparse(per_mille: u64, most: usize) -> (u64, Vec<((usize, usize), u64)>) {
    let mut slack = 0;
    let mut sparse = Vec::new();
    for pool in [&TEXTURES, &SMALL] {
        let at = std::ptr::from_ref(pool) as usize;
        let pool = lock(pool);
        slack += pool.slack();
        for (i, block) in pool.blocks.iter().enumerate() {
            if let Some(block) = block
                && block.held > 0
                && block.held.saturating_mul(1000) < block.size.saturating_mul(per_mille)
            {
                sparse.push(((at, i), block.held));
            }
        }
    }
    sparse.sort_by_key(|&(at, held)| (held, at));
    sparse.truncate(most);
    (slack, sparse)
}

/// Where a texture moved out of block `from` goes ([`texture_moved`]): of
/// `blocks` (index, bytes held, ripe), the one that holds more than `held`
/// (never `from`, never an empty one) whose free range fits `len` at
/// `align` closest, the fuller first among equals; its index and that
/// range's start.
fn moved_place<'a>(
    blocks: impl Iterator<Item = (usize, u64, bool, &'a Ranges)>,
    from: usize,
    held: u64,
    len: u64,
    align: u64,
) -> Option<(usize, u64)> {
    let mut best: Option<(u64, std::cmp::Reverse<u64>, usize, u64)> = None;
    for (i, block_held, ripe, free) in blocks {
        if i == from || !ripe || block_held == 0 || block_held <= held {
            continue;
        }
        let Some((start, left)) = free.tightest(len, align) else { continue };
        let key = (left, std::cmp::Reverse(block_held), i, start);
        if best.is_none_or(|b| key < b) {
            best = Some(key);
        }
    }
    best.map(|(.., i, start)| (i, start))
}

/// A texture of `desc` for one that lies in block `from` ([`block_of`]):
/// placed in another block of the same pool that holds more than `from`
/// does, in the free range that fits it closest; never in a new or an empty
/// block. `None`: no such room, another pool, or the host refused.
///
/// # Safety
/// `desc` is a valid description of a texture of the pools ([`texture`]).
pub(crate) unsafe fn texture_moved(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    from: (usize, usize),
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let (len, align) = (info.SizeInBytes, info.Alignment.max(1));
    let (pool, _) = pool_for(align, small_apart());
    if std::ptr::from_ref(pool) as usize != from.0 {
        return None;
    }
    let (piece, heap) = {
        let mut p = lock(pool);
        p.rested(now());
        let held = p.blocks.get(from.1)?.as_ref()?.held;
        let ripe = Ripe::now();
        let (i, start) = moved_place(
            p.blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().map(|b| (i, b.held, ripe.is(b), &b.free))),
            from.1,
            held,
            len,
            align,
        )?;
        let at = p.blocks[i].as_mut()?.free.take_in(start, len, align)?;
        p.free_bytes -= len;
        let (piece, heap, _) = p.taken(i, at, len, ripe)?;
        (piece, heap)
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            crate::cardledger::place(crate::cardledger::Kind::TextureBlockSpare, crate::cardledger::Kind::TextureBlockUsed, piece.len);
            counted(piece, 0, true);
            give_back_to(&made, piece, 0, pool);
            made_now(&made);
            Some(made)
        }
        _ => {
            lock(pool).give(piece, now());
            None
        }
    }
}

/// Makes `texture` (a texture or a buffer) give `piece` back to `to` when
/// the last reference to it goes.
fn give_back_to(texture: &ID3D12Resource, piece: Piece, small: u64, to: &'static Mutex<Pool<ID3D12Heap>>) {
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, small, to }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    // For the census ([`stats_on`]): what its piece would be at multiples of
    // 4 KiB, if it does not lie at those and the host would have it there.
    let small = if stats_on() && info.Alignment > u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
        // SAFETY: the caller's description.
        let mut at = unsafe { *desc };
        at.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: a plain query.
        let there = unsafe { device.GetResourceAllocationInfo(0, &[at]) };
        if there.SizeInBytes != u64::MAX && there.Alignment == at.Alignment { there.SizeInBytes } else { 0 }
    } else {
        0
    };
    let (card, _) = pool_for(info.Alignment.max(1), small_apart());
    let (len, align) = (info.SizeInBytes, info.Alignment.max(1));
    // With `XORCIST_TEX_PARK=1` ([`park_on`]): a card block is made only
    // while the card has room; what fits no hole then is parked, whole.
    let on_card = if park_forced() {
        None
    } else if !card_hole_allowed() {
        PARK[PARK_HOLE_SHUT].fetch_add(1, Ordering::Relaxed);
        None
    } else {
        take_from_with_growth(card, len, align, Ripe::now, || {
            if !card_block_allowed() {
                PARK[PARK_CARD_REFUSED].fetch_add(1, Ordering::Relaxed);
                return BlockGrowth::Deferred;
            }
            let placement = align.max(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT));
            let allocation = len.checked_next_multiple_of(placement).unwrap_or(BLOCK);
            let growth = if crate::residency::pressured() { allocation.max(8 << 20) } else { BLOCK };
            let made = card_block(device, growth).map(|heap| (heap, growth)).or_else(|| {
                (allocation < growth).then(|| card_block(device, allocation)).flatten().map(|heap| (heap, allocation))
            });
            BlockGrowth::Attempted(made)
        })
    };
    let parked = on_card.is_none() && park_on();
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (pool, (piece, heap, again)) = match on_card {
        Some(taken) => {
            if park_on() && !CARD_ROOM.load(Ordering::Relaxed) {
                PARK[PARK_HOLE_USED].fetch_add(1, Ordering::Relaxed);
            }
            (card, taken)
        }
        None if parked => {
            let pool = parked_pool_for(align, small_apart());
            (pool, take_from(pool, len, align, park_ripe, || parked_heap(device))?)
        }
        None => return None,
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            if parked {
                PARK[PARK_MADE].fetch_add(1, Ordering::Relaxed);
                PARK[PARK_MADE_BYTES].fetch_add(piece.len, Ordering::Relaxed);
            } else {
                HELD.fetch_add(piece.len, Ordering::Relaxed);
                crate::cardledger::place(crate::cardledger::Kind::TextureBlockSpare, crate::cardledger::Kind::TextureBlockUsed, piece.len);
                counted(piece, small, true);
            }
            give_back_to(&made, piece, small, pool);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                // SAFETY: this is the live heap in which the piece was allocated.
                crate::book::block(&heap, &made, piece.start, unsafe { heap.GetDesc() }.SizeInBytes);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(pool).give(piece, now());
            None
        }
    }
}

/// Whether upload buffers and shared buffers (the PC's memory, which the
/// CPU maps) of up to [`BUFFER_MOST`] are cut from blocks
/// (`XORCIST_BUFFER_POOL=0`: each an allocation of its own, as before).
///
/// Each was a committed resource made resident on the thread that asked
/// for it, about a millisecond each and up to 22 ms while the system pages.
/// A play log of 2026-11-28 02:20
/// counted in each 5 seconds of play 300 to 441 upload buffers made (355 to
/// 693 ms of waiting) and 220 to 382 shared buffers (180 to 790 ms), on the
/// threads that translate and submit the title's lists; the card's own
/// buffers were 44 to 51 (about 30 ms). Cut from a block, a buffer is one
/// placement and one mapping; the block's residency is waited for once per
/// 64 MiB.
///
/// A piece used before is zeroed by the CPU before it is handed out: a
/// committed buffer starts as zeros, and callers count on that (the host
/// copies of title buffers are compared against their card side, which
/// began as zeros). The card's own buffers are not pooled: no CPU can zero
/// them.
pub(crate) fn buffers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // Off on a small host by default: the pool's 64 MiB L0 blocks sit
        // there until they are empty whole (a single cached piece pins one),
        // and with under 24 GiB of RAM the L0 caches of ours add up past
        // the 8 GiB Windows gives the card (issue #1520). A switch decides
        // as before.
        std::env::var_os("XORCIST_BUFFER_POOL").map_or_else(|| !crate::residency::small_host_ram(), |v| v != "0")
    })
}

/// The largest buffer [`cpu_buffer`] cuts from a block; larger ones are
/// allocations of their own.
const BUFFER_MOST: u64 = 4 << 20;

/// Empty blocks of buffers kept ([`room`]): they are the PC's memory, and
/// commit charge (a log of 2026-11-28 had 674 MB of it left).
const BUFFERS_KEPT: usize = 2;

/// The piece a buffer of `size` bytes takes in a block: buffers lie at
/// multiples of 64 KiB. `None`: larger than [`BUFFER_MOST`], not cut from
/// a block.
fn buffer_piece(size: u64) -> Option<u64> {
    (size <= BUFFER_MOST).then(|| size.max(1).next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)))
}

/// Where a buffer of [`cpu_buffer`] lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CpuBuffer {
    /// An upload buffer (`crate::host::Host::upload_buffer`): the card
    /// reads it, the CPU writes it (write-combined).
    Upload,
    /// A shared buffer (`crate::host::Host::shared_buffer_now`): the PC's
    /// memory, cached, which shaders may read and write.
    Shared,
}

/// Buffers cut from blocks since the start, by kind (upload, shared).
pub(crate) static CUT_BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes in a block of `kind`, mapped, all zeros: what
/// `Host::upload_buffer` or `Host::shared_buffer_now` would have made.
/// `None`: not pooled (switched off, or larger than [`BUFFER_MOST`]) or the
/// host refused; the caller makes an allocation of its own then.
pub(crate) fn cpu_buffer(device: &ID3D12Device, kind: CpuBuffer, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !buffers_on() {
        return None;
    }
    const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let len = buffer_piece(size)?;
    let pool = match kind {
        CpuBuffer::Upload => &UPLOADS,
        CpuBuffer::Shared => &SHARED,
    };
    let block = host_block();
    let (piece, heap, again) = take_from_with_growth(pool, len, ALIGN, || Ripe::ALL, || BlockGrowth::Attempted((|| {
        let properties = match kind {
            CpuBuffer::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            CpuBuffer::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: block,
            Properties: properties,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::buffer_not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = crate::memcalls::metered(crate::memcalls::Api::D3d12Made, desc.SizeInBytes as usize, || unsafe { device.CreateHeap(&desc, &mut heap) }) {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, ?kind, "no block of buffers");
            return None;
        }
        let heap = heap?;
        crate::cardledger::heap(&heap, crate::cardledger::Kind::Shared);
        let waited = crate::host::buffer_resident(device, &heap).and_then(|()| match kind {
            CpuBuffer::Upload => Ok(()),
            CpuBuffer::Shared => crate::host::buffer_mapped(device),
        });
        if let Err(e) = waited {
            tracing::warn!(error = %e, ?kind, "a block of buffers is not resident");
            return None;
        }
        Some((heap, block))
    })()))?;
    let (flags, state) = match kind {
        CpuBuffer::Upload => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
        CpuBuffer::Shared => (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let placed = unsafe { device.CreatePlacedResource(&heap, piece.start, &desc, state, None, &mut made) };
    let Some(made) = placed.ok().and(made) else {
        lock(pool).give(piece, now());
        return None;
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the whole of a CPU-visible buffer.
    if unsafe { made.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
        lock(pool).give(piece, now());
        return None;
    }
    if again {
        // SAFETY: the mapping holds `size` bytes, ours alone.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, size as usize) };
    }
    give_back_to(&made, piece, 0, pool);
    CUT_BUFFERS[kind as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::book::made(&made, || match kind {
        CpuBuffer::Upload => "an upload buffer in a block".into(),
        CpuBuffer::Shared => "a shared buffer in a block".into(),
    });
    Some((made, data.cast()))
}

/// Frames between two lines of [`park_report`].
const PARK_EVERY: u64 = 600;

/// Counters read at the start of a period and what each grew by since: the
/// period's figures of a line made from counters kept since the start.
struct Period<const N: usize> {
    from: u64,
    last: [u64; N],
}

impl<const N: usize> Period<N> {
    const fn new() -> Self {
        Period { from: 0, last: [0; N] }
    }

    /// At `frame`, with the counters at `now`: `None` before [`PARK_EVERY`]
    /// frames of the period passed; else its first frame and what each
    /// counter grew by, and a new period begins.
    fn close(&mut self, frame: u64, now: [u64; N]) -> Option<(u64, [u64; N])> {
        if frame < self.from.saturating_add(PARK_EVERY) {
            return None;
        }
        let grew = std::array::from_fn(|i| now[i].saturating_sub(self.last[i]));
        let from = std::mem::replace(&mut self.from, frame);
        self.last = now;
        Some((from, grew))
    }
}

/// The line of `XORCIST_TEX_PARK=1` every [`PARK_EVERY`] frames (texture
/// passes call it).
pub(crate) fn park_report(frame: u64, memory: Option<[u64; 4]>) {
    static PERIOD: Mutex<Period<21>> = Mutex::new(Period::new());
    let load = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let now = [
        load(&PARK[PARK_MADE]),
        load(&PARK[PARK_MADE_BYTES]),
        load(&PARK[PARK_CARD_REFUSED]),
        load(&PARK[PARK_HOLE_USED]),
        load(&crate::resource::PARK_ADMITS[0]),
        load(&crate::resource::PARK_ADMITS[1]),
        load(&crate::draw::PARK_PASS_FULL),
        load(&crate::resource::SMALL_COUNTS[0]),
        load(&PARK[PARK_BLOCKS_MADE]),
        load(&crate::resource::PARK_MOVES[0]),
        load(&crate::resource::PARK_MOVES[1]),
        load(&crate::resource::PARK_MOVES[2]),
        load(&crate::resource::PARK_MOVES[3]),
        load(&crate::resource::PARK_CHECK[crate::resource::CHECK_MOVED_EARLY]),
        load(&crate::resource::PARK_CHECK[crate::resource::CHECK_OTHER_EARLY]),
        load(&crate::resource::PARK_CHECK[crate::resource::CHECK_DEFERRED]),
        load(&crate::resource::PARK_CHECK[crate::resource::CHECK_FLIPPED]),
        load(&crate::resource::SMALL_WHY[8]),
        load(&crate::draw::SLOTS_HELD),
        load(&PARK[PARK_HOLE_SHUT]),
        load(&crate::draw::PARK_THROUGH),
    ];
    let Some((from, grew)) = lock(&PERIOD).close(frame, now) else { return };
    let [made, made_bytes, refused, hole, admitted, not_parkable, pass_full, small, blocks_made, out_n, out_bytes, back_n, back_bytes, early_moved, early_other, deferred, flipped, card_refused, held, hole_shut, through] =
        grew;
    let [parked, parked_bytes] = parked_now();
    let [park_blocks, park_free, card_blocks, card_free] = park_blocks();
    let mb = |b: u64| b >> 20;
    let (budget, used) = memory.map_or((0, 0), |[b, u, ..]| (b, u));
    tracing::info!(
        "texture park (XORCIST_TEX_PARK=1), frames {from} to {frame}: card {} MB used of a budget of {} MB (target {} MB); \
         texture blocks on the card {} ({} MB, {} MB free in them); parked now {} textures, {} MB in {} blocks of the PC's \
         memory ({} MB, {} MB free in them); this period: whole copies let be made with no card room {} (not parkable, went \
         the old way {}; made with no texture the park weighs, never held {}), parked {} ({} MB), placed in a card hole with card blocks shut {}, parked with the card over the target (card holes shut) {}, card blocks refused {}, parked \
         blocks made {}, slots left for the next pass by its byte cap {}; moves (XORCIST_TEX_PARK=2): card copies parked {} ({} MB), parked copies brought \
         back to the card {} ({} MB); slot makes refused for card room {} (the aim: 0), slots held {} (the aim: 0); check: slots made at once from a copy not filled yet, of moved copies {} (the aim: 0), \
         of others {}, slots of moved copies left on the old copy until the upload ran {}, made again then {}; made small {} (the aim: 0), waiting to grow now {} \
         (the aim: 0)",
        mb(used),
        mb(budget),
        mb(park_card_target()),
        card_blocks,
        mb(card_blocks * BLOCK),
        mb(card_free),
        parked,
        mb(parked_bytes),
        park_blocks,
        mb(park_blocks * BLOCK),
        mb(park_free),
        admitted,
        not_parkable,
        through,
        made,
        mb(made_bytes),
        hole,
        hole_shut,
        refused,
        blocks_made,
        pass_full,
        card_refused,
        held,
        out_n,
        mb(out_bytes),
        back_n,
        mb(back_bytes),
        early_moved,
        early_other,
        deferred,
        flipped,
        small,
        crate::resource::small_waiting(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_block_release_keeps_the_allocator_lock_available() {
        use std::sync::{Arc, mpsc};
        use std::time::Duration;
        struct Release {
            entered: mpsc::Sender<()>,
            finish: Mutex<mpsc::Receiver<()>>,
        }
        impl Drop for Release {
            fn drop(&mut self) {
                self.entered.send(()).unwrap();
                self.finish.lock().unwrap().recv().unwrap();
            }
        }
        let (entered, entered_rx) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel();
        let pool = Arc::new(Mutex::new(Pool::new(0)));
        pool.lock().unwrap().add(Arc::new(Release { entered, finish: Mutex::new(finish_rx) }), BLOCK, 0);
        let working = pool.clone();
        let thread = std::thread::spawn(move || reclaim_outside_lock(&working, REST, 0));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        // The simulated driver is still inside Release. Its block has
        // already left the index, and an allocator can proceed meanwhile.
        let observed = pool.try_lock().ok().map(|p| (p.blocks(), p.free_bytes));
        finish.send(()).unwrap();
        thread.join().unwrap();
        assert_eq!(observed, Some((0, 0)));
    }

    /// What size of buffer is cut from a block, and the piece it takes.
    #[test]
    fn buffers_up_to_four_mib_are_cut_at_multiples_of_64_kib() {
        assert_eq!(buffer_piece(0), Some(64 << 10));
        assert_eq!(buffer_piece(1), Some(64 << 10));
        assert_eq!(buffer_piece(64 << 10), Some(64 << 10));
        assert_eq!(buffer_piece((64 << 10) + 1), Some(128 << 10));
        assert_eq!(buffer_piece(BUFFER_MOST), Some(BUFFER_MOST));
        assert_eq!(buffer_piece(BUFFER_MOST + 1), None);
        assert_eq!(buffer_piece(64 << 20), None);
    }

    /// Upload and shared buffers cut from blocks: apart, mapped, all zeros
    /// (also a piece used again after its rest), known as cut from a block,
    /// and their pieces back in the pool once they go.
    #[test]
    fn buffers_cut_from_blocks_start_as_zeros_and_come_back() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        for kind in [CpuBuffer::Upload, CpuBuffer::Shared] {
            let a = cpu_buffer(&host.device, kind, 1000).expect("a buffer");
            let b = cpu_buffer(&host.device, kind, 70_000).expect("a buffer");
            assert!(in_block(&a.0) && in_block(&b.0));
            // SAFETY: plain queries of live buffers.
            let (at_a, at_b) = unsafe { (a.0.GetGPUVirtualAddress(), b.0.GetGPUVirtualAddress()) };
            assert!(at_a.abs_diff(at_b) >= 1000, "{kind:?}: the buffers overlap");
            // SAFETY: the buffers' mappings.
            unsafe {
                assert!(std::slice::from_raw_parts(a.1, 1000).iter().all(|&x| x == 0));
                std::ptr::write_bytes(a.1, 0xab, 1000);
                std::ptr::write_bytes(b.1, 0xcd, 70_000);
            }
            drop((a, b));
            // Past the rest, the same pieces are cut again, and zeroed.
            std::thread::sleep(std::time::Duration::from_millis(REST + 100));
            let mut again = Vec::new();
            for _ in 0..4 {
                let c = cpu_buffer(&host.device, kind, 70_000).expect("a buffer");
                // SAFETY: the buffer's mapping.
                assert!(unsafe { std::slice::from_raw_parts(c.1, 70_000) }.iter().all(|&x| x == 0), "{kind:?}: not zeros");
                again.push(c);
            }
        }
        // A committed buffer is not one.
        let (own, _) = host.upload_buffer_own(4096).expect("a buffer");
        assert!(!in_block(&own));
    }

    /// [`block_of`] names the pool and block a resource was cut from, leaves
    /// its reference count as it was (asked many times, the piece still
    /// comes back once the resource goes), and is `None` for a committed one.
    #[test]
    fn block_of_names_the_block_and_keeps_the_count() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        let a = cpu_buffer(&host.device, CpuBuffer::Upload, 1000).expect("a buffer");
        let b = cpu_buffer(&host.device, CpuBuffer::Upload, 1000).expect("a buffer");
        let (pool_a, block_a) = block_of(&a.0).expect("cut from a block");
        let (pool_b, _) = block_of(&b.0).expect("cut from a block");
        assert_eq!(pool_a, std::ptr::from_ref(&UPLOADS) as usize);
        assert_eq!(pool_a, pool_b);
        for _ in 0..1000 {
            assert_eq!(block_of(&a.0), Some((pool_a, block_a)));
        }
        // The last reference going gives the piece back (to its rest): had
        // `block_of` kept one, nothing would come back.
        let resting_before = lock(&UPLOADS).resting.len();
        drop(a);
        let resting_after = lock(&UPLOADS).resting.len();
        assert_eq!(resting_after, resting_before + 1, "the piece did not come back");
        drop(b);
        let (own, _) = host.upload_buffer_own(4096).expect("a buffer");
        assert_eq!(block_of(&own), None);
    }

    /// The card reads what the CPU wrote into an upload buffer cut from a
    /// block, and writes a shared buffer cut from a block where the CPU
    /// reads it: buffers at other places than a block's start, beside
    /// others in the same block.
    #[test]
    fn the_card_reads_and_writes_buffers_cut_from_blocks() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        const LEN: usize = 100_000;
        let device = &host.device;
        // Two of each, so that the second lies past the first in its block.
        let _first_upload = cpu_buffer(device, CpuBuffer::Upload, LEN as u64).expect("an upload buffer");
        let _first_shared = cpu_buffer(device, CpuBuffer::Shared, LEN as u64).expect("a shared buffer");
        let (from, from_data) = cpu_buffer(device, CpuBuffer::Upload, LEN as u64).expect("an upload buffer");
        let (to, to_data) = cpu_buffer(device, CpuBuffer::Shared, LEN as u64).expect("a shared buffer");
        let pattern: Vec<u8> = (0..LEN).map(|i| (i * 7 + i / 251) as u8).collect();
        // SAFETY: the buffers' mappings, `LEN` bytes each.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), from_data, LEN);
            std::ptr::write_bytes(to_data, 0xee, LEN);
        }
        // SAFETY: plain object creation and a copy between two live
        // buffers, waited for before they go.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue");
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
            list.CopyBufferRegion(&to, 0, &from, 0, LEN as u64);
            list.Close().expect("the list closed");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            queue.Signal(&fence, 1).expect("a signal");
            let started = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(started.elapsed() < std::time::Duration::from_secs(10), "the copy never ran");
                std::thread::yield_now();
            }
            assert!(std::slice::from_raw_parts(to_data, LEN) == pattern.as_slice(), "the card's copy differs");
        }
    }

    /// Acceptance: buffers of 64 KiB, the size most are, cut from a block
    /// against made each as an allocation of its own (what the threads that
    /// translate and submit lists made 60 to 90 a second of, each kind, in
    /// a play log of 2026-11-28). Prints both times; with
    /// `XORCIST_ACCEPTANCE=1`, in a release build and a run of its own
    /// (`cargo test --release -p xorcist-gpu --lib acceptance_buffers --
    /// --test-threads=1`), fails unless the pool is at least five times as
    /// fast. Measured 118 to 139 times on an RTX 5070 Ti.
    #[test]
    fn acceptance_buffers_cut_from_blocks() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        const N: usize = 256;
        const SIZE: u64 = 64 << 10;
        let best_of = |work: &mut dyn FnMut()| {
            (0..3)
                .map(|_| {
                    let began = std::time::Instant::now();
                    work();
                    began.elapsed()
                })
                .min()
                .unwrap_or_default()
        };
        for kind in [CpuBuffer::Upload, CpuBuffer::Shared] {
            let own = best_of(&mut || {
                let made: Vec<_> = (0..N)
                    .map(|_| match kind {
                        CpuBuffer::Upload => host.upload_buffer_own(SIZE),
                        CpuBuffer::Shared => host.shared_buffer_own(SIZE),
                    })
                    .collect();
                assert!(made.iter().all(Option::is_some));
            });
            // The block is made first, once, as a frame's first buffer
            // would make it; what is timed is a frame's buffers after it.
            drop(cpu_buffer(&host.device, kind, SIZE));
            let cut = best_of(&mut || {
                let made: Vec<_> = (0..N).map(|_| cpu_buffer(&host.device, kind, SIZE)).collect();
                assert!(made.iter().all(Option::is_some));
            });
            let ratio = own.as_secs_f64() / cut.as_secs_f64().max(1e-9);
            eprintln!(
                "acceptance: {N} {kind:?} buffers of 64 KiB: own allocations {:.3} ms, cut from a block {:.3} ms, {ratio:.1} times as fast",
                own.as_secs_f64() * 1e3,
                cut.as_secs_f64() * 1e3
            );
            let checked = std::env::var_os("XORCIST_ACCEPTANCE").is_some_and(|v| v == "1");
            assert!(!checked || cfg!(debug_assertions) || ratio >= 5.0, "{kind:?}: {ratio:.2} times as fast, asked for 5");
        }
    }

    /// Textures of 4 KiB multiples go to blocks of their own when kept
    /// apart; everything else, and everything when not, to the others.
    #[test]
    fn small_textures_are_cut_from_blocks_of_their_own() {
        let small = |alignment: u64, apart: bool| pool_for(alignment, apart).1;
        assert!(small(4096, true));
        assert!(!small(64 << 10, true));
        assert!(!small(4 << 20, true));
        assert!(!small(4096, false));
        assert!(std::ptr::eq(pool_for(4096, true).0, &SMALL));
        assert!(std::ptr::eq(pool_for(64 << 10, true).0, &TEXTURES));
    }

    /// A texture is judged by its own pool's room: a small face by the small
    /// pool's (the 2026-11-30 flood), a large texture by the large pool's
    /// whatever the small pool holds (#4199 review), between the two by both;
    /// a range is only as wide as what is left after its start is aligned.
    #[test]
    fn widest_free_is_its_own_pools() {
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1 << 10;
        // A 12 KiB face: the small pool full is no room, the large one's aside.
        assert_eq!(super::widest_for(12 * KIB, 300 * MIB, Some(0)), 0);
        assert_eq!(super::widest_for(12 * KIB, 300 * MIB, Some(8 * MIB)), 8 * MIB - 4095);
        // A 1 MiB texture: the small pool's room does not refuse it.
        assert_eq!(super::widest_for(MIB, 300 * MIB, Some(0)), 300 * MIB - 64 * KIB + 1);
        // 128 KiB: the size alone does not tell its pool, so it must fit in both.
        assert_eq!(super::widest_for(128 * KIB, 300 * MIB, Some(8 * MIB)), 8 * MIB - 4095);
        // Small textures sharing the large pool.
        assert_eq!(super::widest_for(12 * KIB, MIB, None), MIB - 64 * KIB + 1);
        assert_eq!(super::widest_for(12 * KIB, 1000, None), 0);
    }

    #[test]
    fn a_moved_texture_goes_to_the_tightest_hole_of_a_fuller_block() {
        use super::{Ranges, moved_place};
        let mib = 1u64 << 20;
        // Block 0: the source, 8 MiB held. Block 1: 40 MiB held, a 3 MiB
        // hole. Block 2: 60 MiB held, a 2 MiB hole. Block 3: empty.
        let mut b1 = Ranges::new(64 * mib);
        b1.split(0, 64 * mib, 0, 61 * mib);
        let mut b2 = Ranges::new(64 * mib);
        b2.split(0, 64 * mib, 0, 62 * mib);
        let b0 = Ranges::new(64 * mib);
        let b3 = Ranges::new(64 * mib);
        let blocks = || {
            [(0usize, 8 * mib, true, &b0), (1, 40 * mib, true, &b1), (2, 60 * mib, true, &b2), (3, 0, true, &b3)].into_iter()
        };
        // 2 MiB: the hole it fills exactly, in the fullest block.
        assert_eq!(moved_place(blocks(), 0, 8 * mib, 2 * mib, 64 << 10), Some((2, 62 * mib)));
        // 3 MiB: only block 1 has room (never the empty block 3, never 0).
        assert_eq!(moved_place(blocks(), 0, 8 * mib, 3 * mib, 64 << 10), Some((1, 61 * mib)));
        // 4 MiB: nowhere but the empty block or the source: none.
        assert_eq!(moved_place(blocks(), 0, 8 * mib, 4 * mib, 64 << 10), None);
        // From block 1 (40 MiB held): only fuller blocks take it.
        assert_eq!(moved_place(blocks(), 1, 40 * mib, mib, 64 << 10), Some((2, 62 * mib)));
        // An unripe block is passed over.
        let unripe = [(2usize, 60 * mib, false, &b2)].into_iter();
        assert_eq!(moved_place(unripe, 0, 8 * mib, 2 * mib, 64 << 10), None);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    /// A piece is cut from the fullest block with room, so that a sparse
    /// block empties as its pieces go and is let go.
    #[test]
    fn pieces_are_cut_from_the_fullest_block_with_room() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Two blocks: a quarter of each taken in eight pieces.
        let mut pieces = Vec::new();
        for _ in 0..16 {
            pieces.push(pool.take(BLOCK / 32, 65536, 0, make).unwrap().0);
        }
        let first = pieces[0].block;
        let mut more = Vec::new();
        while more.len() < 32 {
            let (p, _, _) = pool.take(BLOCK / 32, 65536, 0, make).unwrap();
            more.push(p);
        }
        assert!(pool.blocks() >= 2);
        // Every piece of the first block but one back: it is the sparse one.
        let (sparse, dense): (Vec<Piece>, Vec<Piece>) = pieces.into_iter().chain(more).partition(|p| p.block == first);
        let kept = sparse[0];
        for p in sparse.into_iter().skip(1) {
            pool.give(p, 0);
        }
        pool.rested(REST);
        let (p, _, _) = pool.take(BLOCK / 32, 65536, REST, make).unwrap();
        assert_ne!(p.block, kept.block, "a new piece goes to a fuller block");
        assert!(dense.iter().any(|d| d.block == p.block));
        // The last piece of the sparse block back: the block goes.
        let blocks = pool.blocks();
        pool.give(kept, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), blocks - 1);
        assert_eq!(pool.fullness().iter().sum::<u64>(), pool.blocks() as u64);
    }

    #[test]
    fn ranges_give_the_tightest_fit_and_take_there() {
        let mut r = Ranges::new(1 << 20);
        let a = r.take(1 << 16, 1 << 16).unwrap();
        let _b = r.take(1 << 17, 1 << 16).unwrap();
        let c = r.take(1 << 16, 1 << 16).unwrap();
        r.give(a, 1 << 16);
        // Free: 64 KiB at 0 and the wide rest after `c`.
        assert_eq!(r.tightest(1 << 16, 1 << 16), Some((0, 0)));
        let rest = c + (1 << 16);
        assert_eq!(r.tightest(1 << 17, 1 << 16), Some((rest, (1 << 20) - rest - (1 << 17))));
        assert_eq!(r.take_in(0, 1 << 16, 1 << 16), Some(0));
        assert_eq!(r.take_in(0, 1 << 16, 1 << 16), None);
        assert_eq!(r.tightest(1 << 20, 1 << 16), None);
    }

    /// A pool of two blocks: the first full but for a hole of three pieces
    /// of `BLOCK / 16` (at piece 4) and one of one piece (at piece 9); the
    /// second a quarter full. A block's worth free in all.
    fn holed(fit: Fit) -> Pool<u32> {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        pool.fit = fit;
        let mut n = 0;
        let mut pieces = Vec::new();
        while pieces.len() < 20 {
            pieces.push(
                pool.take(BLOCK / 16, 65536, 0, || {
                    n += 1;
                    Some(n)
                })
                .unwrap()
                .0,
            );
        }
        assert_eq!(pool.blocks(), 2);
        let first = pieces[0].block;
        for p in pieces.iter().filter(|p| p.block == first && [4, 5, 6, 9].contains(&(p.start / (BLOCK / 16)))) {
            pool.give(*p, 0);
        }
        pool.rested(REST);
        pool
    }

    #[test]
    fn best_fit_fills_the_closest_hole_and_keeps_wide_ranges() {
        let mut best = holed(Fit::Best);
        assert!(best.best_fits());
        let p = best.take(BLOCK / 16, 65536, REST, || None).unwrap().0;
        assert_eq!(p.start, 9 * (BLOCK / 16), "the hole that fits exactly");
        // As before: the lowest place of the fullest block.
        let mut fullest = holed(Fit::Fullest);
        assert!(!fullest.best_fits());
        let p = fullest.take(BLOCK / 16, 65536, REST, || None).unwrap().0;
        assert_eq!(p.start, 4 * (BLOCK / 16));
        // Textures follow the switch, off in tests.
        assert!(!holed(Fit::Textures).best_fits());
        // Under a block of slack, best fit is off.
        let mut pool: Pool<u32> = Pool::new(SPARE);
        pool.fit = Fit::Best;
        let _ = pool.take(BLOCK / 2, 65536, 0, || Some(1)).unwrap();
        let _ = pool.take(BLOCK / 4, 65536, 0, || None).unwrap();
        assert!(!pool.best_fits());
    }

    #[test]
    fn best_fit_passes_over_sparse_blocks_while_a_fuller_one_has_room() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        pool.fit = Fit::Best;
        let mut n = 0;
        let mut make = || {
            n += 1;
            Some(n)
        };
        // A full block but for a hole of two pieces, and a sparse block
        // (one piece).
        let mut dense = Vec::new();
        while dense.len() < 16 {
            dense.push(pool.take(BLOCK / 16, 65536, 0, &mut make).unwrap().0);
        }
        let sparse = pool.take(BLOCK / 16, 65536, 0, &mut make).unwrap().0;
        assert_ne!(sparse.block, dense[0].block);
        pool.give(dense[3], 0);
        pool.give(dense[4], 0);
        pool.rested(REST);
        assert!(pool.best_fits());
        // The sparse block's range would leave more, and it is under a
        // quarter full: the hole of the dense block, both pieces.
        for _ in 0..2 {
            let p = pool.take(BLOCK / 16, 65536, REST, || None).unwrap().0;
            assert_eq!(p.block, dense[0].block);
        }
        // Full now: the sparse block.
        let p = pool.take(BLOCK / 16, 65536, REST, || None).unwrap().0;
        assert_eq!(p.block, sparse.block);
    }

    #[test]
    fn the_census_counts_what_is_free_resting_and_how_full_blocks_are() {
        let mut pool: Pool<u32> = Pool::new(2);
        let (kept, ..) = pool.take(BLOCK / 2, 64 << 10, 0, || Some(1)).unwrap();
        let (given, ..) = pool.take(1 << 20, 64 << 10, 0, || Some(1)).unwrap();
        assert_eq!((kept.start, given.start), (0, BLOCK / 2));
        let c = pool.census();
        assert_eq!((c.blocks, c.empty, c.ranges, c.resting), (1, 0, 1, 0));
        assert_eq!(c.free, BLOCK / 2 - (1 << 20));
        assert_eq!(c.full, [0, 0, 1, 0]);
        // A piece given back rests: neither held nor free.
        pool.give(given, 0);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.full), (1 << 20, BLOCK / 2 - (1 << 20), [0, 0, 1, 0]));
        pool.reclaim(REST, 2, false);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.ranges, c.largest, c.wide), (0, BLOCK / 2, 1, BLOCK / 2, BLOCK / 2));
        assert_eq!(c.full, [0, 0, 1, 0]);
    }

    #[test]
    fn budget_room_tracks_free_ranges_through_release_reuse_and_trim() {
        let mut pool = Pool::new(2);
        let (first, ..) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (second, ..) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        assert_eq!(pool.free_bytes, 0);
        pool.give(first, 0);
        pool.reclaim(REST - 1, 2, false);
        assert_eq!(pool.free_bytes, 0);
        assert!(pool.take(1, 1, REST - 1, || None).is_none());
        assert_eq!(pool.free_bytes, 0);

        pool.reclaim(REST, 2, false);
        assert_eq!(pool.free_bytes, BLOCK / 2);
        let (reused, ..) = pool.take(BLOCK / 2, 1, REST, || None).unwrap();
        assert_eq!(reused, first);
        assert_eq!(pool.free_bytes, 0);
        pool.give(reused, REST);
        pool.give(second, REST);
        pool.reclaim(2 * REST, 2, true);
        assert_eq!(pool.free_bytes, BLOCK);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.free_bytes, 0);
    }

    #[test]
    fn rejected_texture_placement_stays_charged_until_reclaim() {
        static POOL: Mutex<Pool<u32>> = Mutex::new(Pool::new(2));
        let (piece, ..) = take_from(&POOL, BLOCK / 4, 1, || Ripe::ALL, || Some(1)).unwrap();
        let mut pool = lock(&POOL);
        assert_eq!(pool.free_bytes, 3 * BLOCK / 4);
        // CreatePlacedResource failed. Return the reservation without a live texture.
        pool.give(piece, 0);
        pool.reclaim(REST - 1, 2, false);
        assert_eq!(pool.free_bytes, 3 * BLOCK / 4);
        assert_eq!(pool.free_bytes, pool.census().free);
        pool.reclaim(REST, 2, false);
        assert_eq!(pool.free_bytes, BLOCK);
    }

    #[test]
    fn textures_are_counted_by_their_piece() {
        assert_eq!([0x1_0000, 0x1_0001, 0x4_0000, 0x10_0000, 0x40_0000, 0x40_0001].map(class), [0, 1, 1, 2, 3, 4]);
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn empty_texture_blocks_scale_only_when_opted_in() {
        for (gib, without_ripe, with_ripe) in [
            // Without a ripe target: a 32nd of the card, at least STAGING_KEPT (2 since 62c13818).
            (1u64, 2, 12),
            (8, 4, 12),
            (12, 6, 12),
            (16, 8, 12),
            (24, 12, 12),
            (32, 16, 16),
            (256, SPARE_KEPT, SPARE_KEPT),
        ] {
            let budget = gib << 30;
            for (percent, legacy) in [(84, SPARE_KEPT), (85, SPARE), (86, SPARE)] {
                let memory = Some([budget, (budget * percent).div_ceil(100), 0, 0]);
                let limit = spares(memory, true);
                for (ripe_ahead, expected) in [
                    (None, legacy),
                    (Some(0), legacy.min(without_ripe)),
                    (Some(DEFAULT_RIPE_BLOCKS), legacy.min(with_ripe)),
                    (Some(16), legacy.min(without_ripe.max(16))),
                ] {
                    let texture_limit = texture_spares(memory, limit, ripe_ahead);
                    assert_eq!(texture_limit, expected, "{gib} GiB at {percent}%, ripe={ripe_ahead:?}");
                    if let Some(ripe) = ripe_ahead {
                        assert_eq!(ripe.min(texture_limit), ripe.min(limit));
                    }
                }
                // room() selects SPARE under host pressure even when the card has room.
                assert_eq!(texture_spares(memory, SPARE, Some(DEFAULT_RIPE_BLOCKS)), SPARE);
            }
        }
        assert_eq!(texture_spares(None, SPARE, Some(DEFAULT_RIPE_BLOCKS)), SPARE);
        assert_eq!(
            texture_spares(Some([8 << 30, 1 << 30, 0, 0]), SPARE_KEPT, Some(SPARE_KEPT + 1)),
            SPARE_KEPT
        );
    }

    #[test]
    fn texture_scaling_does_not_trim_more_staging_or_buffer_blocks() {
        let memory = Some([8 << 30, 1 << 30, 0, 0]);
        let limit = spares(memory, true);
        let scaled = texture_spares(memory, limit, Some(0)); // Lowest cap with room.
        for (most, expected) in [(SPARE_KEPT, scaled), (STAGING_KEPT, STAGING_KEPT), (BUFFERS_KEPT, BUFFERS_KEPT)] {
            let mut pool = Pool::new(most);
            for i in 0..SPARE_KEPT {
                pool.add(i, BLOCK, 0);
            }
            pool.reclaim(0, limit, true);
            assert_eq!(pool.blocks(), most);
            // The per-allocation rested() path passes the shared limit to reclaim.
            pool.reclaim(0, scaled, false);
            assert_eq!(pool.blocks(), expected);
        }
    }

    #[test]
    fn trimmed_pools_keep_their_empty_blocks_only_after_growing_lately() {
        // Within the window: what the rules give; after it, one at most.
        assert_eq!(kept_after_growth(2, 1000, 5000, 10_000), 2);
        assert_eq!(kept_after_growth(2, 1000, 11_000, 10_000), 1);
        assert_eq!(kept_after_growth(0, 1000, 11_000, 10_000), 0);
        assert_eq!(kept_after_growth(1, 1000, 1_000_000, 10_000), 1);
        // A pool notes when it grew; reclaim with the trimmed limit lets the
        // second empty block go and keeps one.
        let mut pool: Pool<u32> = Pool::with_budget(2, &STAGING_SPARES);
        let mut n = 0;
        let mut pieces = Vec::new();
        for _ in 0..3 {
            let make = || {
                n += 1;
                Some(n)
            };
            pieces.push(pool.take(24 << 20, 512, 0, make).unwrap().0);
        }
        assert_eq!(pool.blocks(), 2);
        for piece in pieces {
            pool.give(piece, 0);
        }
        let grew = pool.grew;
        assert_eq!(pool.reclaim(REST + 1, kept_after_growth(2, grew, grew + 1, 10_000), true).len(), 0, "kept while it grew lately");
        let gone = pool.reclaim(REST + 1, kept_after_growth(2, grew, grew + 10_000, 10_000), true);
        assert_eq!(gone.len(), 1, "one empty block kept after the window");
        assert_eq!(pool.blocks(), 1);
    }

    #[test]
    fn trimmed_staging_blocks_are_small_unless_the_piece_needs_more() {
        // (The rule of `StagingGrowth::make` with `trim_on`.)
        let full = |bytes: u64| TRIM_BLOCK.max(bytes.next_multiple_of(64 << 10).next_power_of_two()).min(BLOCK);
        assert_eq!(full(4096), 16 << 20);
        assert_eq!(full(20 << 20), 32 << 20);
        assert_eq!(full(32 << 20), 32 << 20);
        assert_eq!(full(BLOCK), BLOCK);
    }

    #[test]
    fn the_card_over_its_target_keeps_no_empty_texture_block() {
        assert!(!card_over_target(None));
        assert!(!card_over_target(Some([12 << 30, card_target(), 0, 0])));
        assert!(card_over_target(Some([12 << 30, card_target() + 1, 0, 0])));
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn staging_reuses_a_smaller_block_after_out_of_memory() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;

        let mib = 1 << 20;
        let mut attempts = Vec::new();
        let mut pool = Pool::new(0);
        let mut growth = StagingGrowth { preferred: BLOCK, retry_full_at: 0 };
        let (first, size, _) = pool.take_sized(8 * mib, 512, 0, Ripe::ALL, || {
            growth.make(8 * mib, 0, BLOCK, |size| {
                attempts.push(size);
                if size > 16 * mib { Err(E_OUTOFMEMORY.into()) } else { Ok(size) }
            }).ok()
        }).unwrap();
        assert_eq!(attempts, [64 * mib, 32 * mib, 16 * mib]);
        assert_eq!(size, 16 * mib);
        let (second, _, _) = pool.take_sized(8 * mib, 512, 0, Ripe::ALL, || panic!("reuse the smaller block")).unwrap();
        assert_eq!(first.block, second.block);
        assert_eq!(second.start, 8 * mib);
        assert_eq!(pool.census().full, [0, 0, 0, 1]);
        assert_eq!(pool.fullness(), [0, 0, 0, 1]);
        assert_eq!(pool.free_bytes, 0);
        pool.give(first, 0);
        pool.give(second, 0);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 0);
        assert_eq!(pool.free_bytes, 0);
        assert_eq!(growth.make(8 * mib, 100, BLOCK, Ok).unwrap().1, 16 * mib);
        assert_eq!(growth.make(8 * mib, 500, BLOCK, Ok).unwrap().1, BLOCK);
    }

    #[test]
    fn pressured_staging_growth_fits_requests_and_preserves_quarantine() {
        let mib = 1 << 20;
        let mut growth = StagingGrowth { preferred: BLOCK, retry_full_at: 500 };
        let mut pool = Pool::new(0);
        let (first, size, _) = pool.take_sized(8 * mib, 512, 0, Ripe::ALL, || {
            growth.make(8 * mib, 0, TRIM_BLOCK, Ok).ok()
        }).unwrap();
        assert_eq!(size, 16 * mib);
        pool.give(first, 0);
        let (second, _, _) = pool.take_sized(8 * mib, 512, 1, Ripe::ALL, || {
            growth.make(8 * mib, 1, TRIM_BLOCK, Ok).ok()
        }).unwrap();
        assert_ne!(first.start, second.start, "a resting piece must not be reused");
        assert_eq!(growth.make(20 * mib, 1, TRIM_BLOCK, Ok).unwrap().1, 32 * mib);
        assert_eq!(growth.make(8 * mib, 500, BLOCK, Ok).unwrap().1, BLOCK);
        assert_eq!(growth.make(96 << 10, 500, SMALL_STAGING_BLOCK, Ok).unwrap().1, 4 * mib);
        assert_eq!(growth.make(96 << 10, 500, PRESSURED_STAGING_BLOCK, Ok).unwrap().1, mib);
        assert_eq!(growth.make(2 * mib, 500, PRESSURED_STAGING_BLOCK, Ok).unwrap().1, 2 * mib);
        assert_eq!(growth.make(5 * mib, 500, SMALL_STAGING_BLOCK, Ok).unwrap().1, 8 * mib);
        assert_eq!(growth.make(5 * mib + 1, 500, PRESSURED_STAGING_BLOCK, Ok).unwrap().1, 5 * mib + (64 << 10));
    }

    #[test]
    fn staging_retry_waits_for_a_piece_large_enough() {
        use std::time::Duration;

        let mib = 1 << 20;
        let mut pool = Pool::new(0);
        let (small, _, _) = pool.take(mib, 512, 0, || Some(1)).unwrap();
        let (large, _, _) = pool.take(2 * mib, 512, 0, || None).unwrap();
        let _still_live = pool.take(mib, 512, 0, || None).unwrap();
        pool.give(small, 10);
        pool.give(large, 100);
        assert_eq!(pool.rest_for(3 * mib, 200), None);
        pool.failed_growth(200);
        assert_eq!(pool.staging_retry_after(3 * mib, 200), Some(Duration::from_millis(GROWTH_BACKOFF_MS)));
        assert_eq!(pool.staging_retry_after(3 * mib, 200 + GROWTH_BACKOFF_MS), None);
        assert_eq!(pool.staging_retry_after(2 * mib, 200), Some(Duration::from_millis(REST - 100)));
        assert_eq!(pool.rest_for(2 * mib, REST + 100), Some(Duration::ZERO));
        pool.rested(REST + 100);
        assert_eq!(pool.rest_for(2 * mib, REST + 100), None);
        let (reused, _, _) = pool.take(2 * mib, 512, REST + 100, || None).unwrap();
        assert_eq!((reused.block, reused.start), (large.block, small.start));
    }

    #[test]
    fn staging_only_retries_out_of_memory_and_keeps_room_for_the_request() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};

        let mib = 1 << 20;
        let mut attempts = Vec::new();
        let mut growth = StagingGrowth { preferred: BLOCK, retry_full_at: 0 };
        let (size, error) = growth.make::<()>(17 * mib, 0, BLOCK, |size| {
            attempts.push(size);
            Err(E_OUTOFMEMORY.into())
        }).unwrap_err();
        assert_eq!((size, error.code()), (17 * mib, E_OUTOFMEMORY));
        assert_eq!(attempts, [64 * mib, 32 * mib, 17 * mib]);

        attempts.clear();
        let (size, error) = growth.make::<()>(17 * mib, 0, TRIM_BLOCK, |size| {
            attempts.push(size);
            Err(E_OUTOFMEMORY.into())
        }).unwrap_err();
        assert_eq!((size, error.code()), (17 * mib, E_OUTOFMEMORY));
        assert_eq!(attempts, [32 * mib, 17 * mib]);

        attempts.clear();
        let (size, error) = growth.make::<()>(mib, 0, BLOCK, |size| {
            attempts.push(size);
            Err(E_INVALIDARG.into())
        }).unwrap_err();
        assert_eq!((size, error.code()), (64 * mib, E_INVALIDARG));
        assert_eq!(attempts, [64 * mib]);
    }

    #[test]
    fn host_spare_budget_is_independent_of_vram_and_recovers() {
        assert_eq!(host_spares(SPARE_KEPT, false, false, false), (STAGING_KEPT, BUFFERS_KEPT));
        assert_eq!(host_spares(SPARE_KEPT, false, true, false), (1, 1));
        assert_eq!(host_spares(SPARE_KEPT, true, false, false), (1, 1));
        assert_eq!(host_spares(SPARE_KEPT, false, false, true), (0, 0));
        assert_eq!(host_spares(SPARE, false, false, false), (SPARE, BUFFERS_KEPT));
    }

    #[test]
    fn host_budget_survives_four_hundred_allocation_cycles() {
        // Independent fixture budgets: no modifications to production globals.
        static BUDGET: AtomicUsize = AtomicUsize::new(0);
        BUDGET.store(0, Ordering::Relaxed);
        let mut pool = Pool::with_budget(STAGING_KEPT, &BUDGET);
        // Hold half a block across all cycles. A resting piece cannot be
        // reclaimed or reused until REST has elapsed.
        let (live, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1u32)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        pool.rested(REST - 1);
        assert_eq!(pool.resting.len(), 1);
        assert_eq!(pool.blocks(), 1);
        for i in 0..400u64 {
            let tick = REST + i * (REST + 1);
            // Fill the free half of the live block, then force one new
            // block. Returning both must leave no entirely idle blocks.
            let (half, _, _) = pool.take(BLOCK / 2, 1, tick, || Some(3)).unwrap();
            assert_eq!(half.block, live.block);
            let (piece, _, _) = pool.take(BLOCK / 2, 1, tick, || Some(4)).unwrap();
            assert_ne!(piece.block, live.block);
            pool.give(half, tick);
            pool.give(piece, tick);
            pool.rested(tick + REST);
            assert_eq!(pool.census().empty, 0);
            assert_eq!(pool.blocks(), 1);
            assert!(pool.blocks[live.block].is_some());
            assert!(pool.blocks[piece.block].is_none());
        }
        // Recovery restores a bounded spare budget on the allocation path.
        BUDGET.store(2, Ordering::Relaxed);
        for i in 0..4 {
            pool.add(i, BLOCK, 0);
        }
        pool.reclaim(1_000_000, BUDGET.load(Ordering::Relaxed), true);
        assert_eq!(pool.census().empty, 2);
        assert_eq!(pool.blocks(), 3);
        BUDGET.store(0, Ordering::Relaxed);
        pool.rested(1_000_001);
        assert_eq!(pool.blocks(), 1);
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, BLOCK, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn oom_reclaim_keeps_live_and_resting_pieces_and_skips_a_busy_pool() {
        let pool = Mutex::new(Pool::new(STAGING_KEPT));
        let mut locked = pool.lock().unwrap();
        let (held, _, _) = locked.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = locked.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        locked.give(resting, 0);
        locked.add(3, BLOCK, 0);
        assert!(reclaimable(&pool, 0, 0).is_none());
        drop(locked);

        assert_eq!(reclaimable(&pool, REST - 1, 0).unwrap(), vec![3]);
        assert!(reclaimable(&pool, REST, 0).unwrap().is_empty());
        pool.lock().unwrap().give(held, REST);
        assert_eq!(reclaimable(&pool, 2 * REST, 0).unwrap(), vec![1]);
    }

    #[test]
    fn staging_pressure_releases_only_upload_blocks_with_no_live_lease() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (live, ..) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (returned_sibling, ..) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        let (returned, ..) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(returned_sibling, 0);
        pool.give(returned, 0);

        assert_eq!(pool.reclaim_returned_upload_blocks(0), [2]);
        assert_eq!(pool.resting.len(), 1);
        assert_eq!(pool.free_bytes, 0);
        let (fresh, buffer, reused) = pool.take(BLOCK / 2, 1, 0, || Some(3)).unwrap();
        assert_eq!(fresh.block, returned.block);
        assert_eq!((buffer, reused), (3, false));

        pool.give(live, REST);
        assert_eq!(pool.reclaim_returned_upload_blocks(REST), [1]);
        assert_eq!(pool.free_bytes, BLOCK / 2);
        assert!(pool.resting.is_empty());
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn speculative_staging_deferral_leaves_required_growth_available() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(STAGING_KEPT));
        let deferred = take_from_with_growth(&POOL, 512, 512, || Ripe::ALL, || BlockGrowth::Deferred);
        assert!(deferred.is_none());
        assert_eq!(lock(&POOL).retry_growth_at, 0);

        let (_, block, reused) = take_from(&POOL, 512, 512, || Ripe::ALL, || Some(7)).unwrap();
        assert_eq!(block, 7);
        assert!(!reused);
    }

    /// A block is made with the pool's lock let go (making one waits for
    /// residency, up to a second near the card's budget), it is marked with
    /// the submissions begun after its making, and a block made ahead is
    /// counted off again whether it was made or not.
    #[test]
    fn blocks_are_made_with_the_pool_let_go() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE_KEPT));
        let made = std::cell::Cell::new(0u64);
        let make = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Ten more submissions begun for every block made: a mark taken
        // before a making would be ten lower.
        let ripe = || Ripe { started: made.get() * 10, finished: 0, ahead: 2 };
        let (piece, memory, again) = take_from(&POOL, BLOCK / 2, 65536, ripe, make).unwrap();
        assert_eq!((piece.start, memory, again), (0, 1, false));
        assert_eq!(made.get(), 2, "one more made ahead");
        {
            let p = lock(&POOL);
            let marks: Vec<u64> = p.blocks.iter().flatten().map(|b| b.made).collect();
            assert_eq!(marks, [10, 20]);
            assert_eq!(p.making_ahead, 0);
            assert_eq!(p.free_bytes, BLOCK + BLOCK / 2);
        }
        // Block 2 is empty, so one more is made ahead; then that one fails.
        assert_eq!(take_from(&POOL, BLOCK / 2, 65536, ripe, make).unwrap().1, 1);
        assert_eq!(made.get(), 3);
        let refuse = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            None
        };
        let full = || Ripe { started: 100, finished: 100, ahead: 4 };
        assert!(take_from(&POOL, BLOCK / 2, 65536, full, refuse).is_some(), "cut from a block there is");
        let p = lock(&POOL);
        assert_eq!(p.making_ahead, 0, "a block not made is counted off");
        assert!(!p.may_grow(now()), "and blocks are not asked for again at once");
        assert_eq!(p.free_bytes, p.census().free);
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(pool.free_bytes, pool.census().free);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// Milliseconds calls took, summed up: mean, median, 99th percentile,
    /// longest.
    fn spread(mut ms: Vec<f64>) -> String {
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
        format!(
            "{} calls: mean {:.3} ms, median {:.3}, 99th {:.3}, longest {:.3}",
            ms.len(),
            ms.iter().sum::<f64>() / ms.len() as f64,
            at(0.5),
            at(0.99),
            ms[ms.len() - 1]
        )
    }

    /// A texture of `side` x `side` RGBA8, one level: 4 x side^2 bytes.
    fn square(side: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: side,
            Height: side as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    /// Bench (`--ignored --nocapture`, with `XORCIST_RIPE_BLOCKS=0`): a
    /// thread places textures of 256 KiB, which blocks with pieces have
    /// room for, while another places textures of 24 MiB, which need a new
    /// block every second one.
    #[test]
    #[ignore]
    fn bench_textures_placed_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let (small, big) = (square(256), square(2560));
        let stop = std::sync::atomic::AtomicBool::new(false);
        // SAFETY: valid descriptions, here and below.
        let mut keep: Vec<ID3D12Resource> = (0..4).filter_map(|_| unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) }).collect();
        let mut ms = Vec::new();
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(unsafe { texture(&host.device, &big, D3D12_RESOURCE_STATE_COMMON) });
                    if held.len() > 16 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) });
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "textures of 256 KiB placed while another thread makes blocks: {}",
            spread(ms)
        );
    }



    /// Bench (`--ignored --nocapture`): a thread stages pieces of 64 KiB
    /// while another stages pieces of 8 MiB and keeps them, so that new
    /// staging blocks are made.
    #[test]
    #[ignore]
    fn bench_staging_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut ms = Vec::new();
        let mut keep = Vec::new();
        keep.extend(staging(host, 64 << 10));
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(staging(host, 8 << 20));
                    if held.len() > 64 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(staging(host, 64 << 10));
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "staging of 64 KiB while another thread makes staging blocks: {}",
            spread(ms)
        );
    }

    /// Threads that place textures at once, some of them making new blocks
    /// (outside the pool's lock, [`take_from`]), get every texture,
    /// each in a piece of its own.
    #[test]
    fn threads_that_place_textures_at_once_make_blocks_and_keep_their_pieces_apart() {
        let Some(host) = crate::host::host() else { return };
        // 4 MiB each: 16 to a block, so 8 threads of 24 need new blocks
        // while others place theirs.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let made: Vec<ID3D12Resource> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..24)
                            // SAFETY: a valid description.
                            .filter_map(|_| unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(made.len(), 8 * 24, "every texture was placed");
        // Each texture's piece is its own: no two of a block overlap.
        let pool = lock(&TEXTURES);
        let mut taken: Vec<(usize, u64, u64)> = Vec::new();
        for (i, block) in pool.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            let mut at = 0;
            for (&start, &len) in &block.free.0 {
                if start > at {
                    taken.push((i, at, start));
                }
                at = start + len;
            }
            if at < BLOCK {
                taken.push((i, at, BLOCK));
            }
        }
        let held: u64 = taken.iter().map(|&(_, a, b)| b - a).sum();
        drop(pool);
        assert!(held >= 8 * 24 * (4 << 20), "the pieces held cover every texture");
        drop(made);
        // SAFETY: plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
    }

    /// Threads that stage at once, some making new staging blocks (outside
    /// the pool's lock), each get pieces of their own that begin as zeros.
    #[test]
    fn threads_that_stage_at_once_get_zeroed_pieces_of_their_own() {
        let Some(host) = crate::host::host() else { return };
        const BYTES: usize = 8 << 20;
        // Bytes looked at: upload memory is write-combined, and the CPU
        // reads it slowly. One in every 4 KiB, and the last.
        let looked = |data: *mut u8| (0..BYTES).step_by(4096).chain([BYTES - 1]).map(move |i| unsafe { *data.add(i) });
        std::thread::scope(|s| {
            for t in 0..8u8 {
                s.spawn(move || {
                    // 8 of 8 MiB a thread: 64 MiB each, so new blocks are made.
                    let pieces: Vec<_> = (0..8).filter_map(|_| staging(host, BYTES as u64)).collect();
                    assert_eq!(pieces.len(), 8);
                    for (_, _, offset, data) in &pieces {
                        // SAFETY: the piece's mapping, ours alone.
                        unsafe {
                            let dirty = looked(*data).enumerate().find(|&(_, byte)| byte != 0);
                            assert_eq!(dirty, None, "nonzero staging for lane {t} at buffer offset {offset:#x}");
                            std::ptr::write_bytes(*data, t + 1, BYTES);
                        }
                    }
                    for (_, _, _, data) in &pieces {
                        assert!(looked(*data).all(|b| b == t + 1), "another thread wrote this piece");
                    }
                });
            }
        });
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn card_blocks_grow_only_with_room_and_under_the_target() {
        let target = 9600 << 20;
        let at = |used: u64| Some([10_800 << 20, used, 0, 0]);
        assert!(card_may_grow(true, at(8000 << 20), target));
        assert!(card_may_grow(true, at(target - BLOCK), target));
        assert!(!card_may_grow(true, at(target - BLOCK + 1), target));
        assert!(!card_may_grow(false, at(1 << 30), target));
        // No figures from the system: the room alone.
        assert!(card_may_grow(true, None, target));
        assert!(!card_may_grow(false, None, target));
    }

    #[test]
    fn card_blocks_made_between_passes_stop_at_the_target() {
        let target = 9216 << 20;
        let at = |used: u64| Some([10_240 << 20, used, 0, 0]);
        // 3.5 blocks under the target: three blocks, then none until the
        // next pass weighs the card again.
        let headroom = AtomicU64::new(card_headroom(true, at(target - 7 * BLOCK / 2), target));
        assert!(take_headroom(&headroom));
        assert!(take_headroom(&headroom));
        assert!(take_headroom(&headroom));
        assert!(!take_headroom(&headroom));
        assert_eq!(headroom.load(Ordering::Relaxed), BLOCK / 2);
        // Over the target, or no room: none.
        assert_eq!(card_headroom(true, at(target + 1), target), 0);
        assert_eq!(card_headroom(false, at(1 << 30), target), 0);
        assert!(!take_headroom(&AtomicU64::new(0)));
        // No figures from the system: the room alone, unbounded.
        let unbounded = AtomicU64::new(card_headroom(true, None, target));
        assert!((0..1000).all(|_| take_headroom(&unbounded)));
    }

    #[test]
    fn card_holes_shut_only_over_the_target() {
        let target = 9216 << 20;
        let at = |used: u64| Some([10_240 << 20, used, 0, 0]);
        assert!(!card_over(at(target), target));
        assert!(card_over(at(target + 1), target));
        assert!(!card_over(None, target));
    }

    #[test]
    fn a_period_says_what_each_counter_grew_by_every_600_frames() {
        let mut p = Period::<2>::new();
        assert_eq!(p.close(10, [5, 50]), None);
        assert_eq!(p.close(PARK_EVERY, [7, 70]), Some((0, [7, 70])));
        assert_eq!(p.close(PARK_EVERY + 599, [9, 90]), None);
        assert_eq!(p.close(2 * PARK_EVERY, [12, 75]), Some((PARK_EVERY, [5, 5])));
        // A counter that went down (it never should) says 0, not a wrap.
        assert_eq!(p.close(3 * PARK_EVERY, [11, 80]), Some((2 * PARK_EVERY, [0, 5])));
    }

    #[test]
    fn a_shut_card_pool_still_fills_its_holes_and_makes_no_block() {
        static POOL: Mutex<Pool<u32>> = Mutex::new(Pool::new(2));
        let made = std::cell::Cell::new(0);
        let grow = || {
            made.set(made.get() + 1);
            BlockGrowth::Attempted(Some((made.get(), BLOCK)))
        };
        let (first, ..) = take_from_with_growth(&POOL, BLOCK / 4, 1, || Ripe::ALL, grow).unwrap();
        assert_eq!(made.get(), 1);
        // Shut: what fits the block's free part is cut there...
        let shut = || BlockGrowth::Deferred;
        let (second, ..) = take_from_with_growth(&POOL, BLOCK / 4, 1, || Ripe::ALL, shut).unwrap();
        assert_eq!(second.block, first.block);
        let (third, ..) = take_from_with_growth(&POOL, BLOCK / 4, 1, || Ripe::ALL, shut).unwrap();
        assert_eq!(third.block, first.block);
        // ...what does not (a quarter is left) is refused (the caller parks
        // it), no block made, and no growth backoff starts.
        assert!(take_from_with_growth(&POOL, BLOCK / 2, 1, || Ripe::ALL, shut).is_none());
        let p = lock(&POOL);
        assert_eq!(p.blocks(), 1);
        assert!(p.may_grow(now()));
    }

    #[test]
    fn parked_pools_are_apart_by_alignment_and_never_the_card_pools() {
        let small = parked_pool_for(4 << 10, true);
        let large = parked_pool_for(64 << 10, true);
        assert!(std::ptr::eq(small, &PARKED_SMALL) && std::ptr::eq(large, &PARKED));
        assert!(std::ptr::eq(parked_pool_for(4 << 10, false), &PARKED));
        for pool in [small, large] {
            assert!(is_parked_pool(pool));
        }
        for card in [&TEXTURES, &SMALL] {
            assert!(!is_parked_pool(card));
        }
        let p = parked_properties();
        assert_eq!((p.Type, p.CPUPageProperty, p.MemoryPoolPreference), (
            D3D12_HEAP_TYPE_CUSTOM,
            D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
            D3D12_MEMORY_POOL_L0
        ));
    }

    /// On the card (`XORCIST_ADAPTER`): a block of the PC's memory takes a
    /// texture of the card's own layout, which the card copies into and
    /// out of whole.
    #[test]
    fn a_parked_block_takes_a_texture_of_the_cards_layout() {
        let Some(host) = crate::host::host() else { return };
        let Some(heap) = parked_heap(&host.device) else { panic!("no parked block") };
        // SAFETY: a plain query.
        let desc = unsafe { heap.GetDesc() };
        assert_eq!(desc.Properties.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        let mut tex = square(256);
        tex.MipLevels = 9;
        // SAFETY: plain queries and creation in our block.
        unsafe {
            let info = host.device.GetResourceAllocationInfo(0, &[tex]);
            assert!(info.SizeInBytes <= BLOCK);
            let mut made: Option<ID3D12Resource> = None;
            host.device
                .CreatePlacedResource(&heap, 0, &tex, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
                .expect("a texture in a parked block");
            assert!(made.is_some());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
