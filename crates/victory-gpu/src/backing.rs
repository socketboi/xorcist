//! Diagnostics (`VICTORY_BACKING_STATS=1`, diagnostics builds): what kind of
//! host memory the bytes a refresh copies lie in, and the bytes copies in the
//! card's memory send up, logged every [`EVERY`] beside the frame-rate line
//! as `refreshed bytes by backing: ...`.
//!
//! Why: "one memory" (the card reading title memory where the title wrote
//! it) has two openings on native D3D12, and which one fits depends on where
//! the hot bytes live (`crate::inplace`):
//!
//! - a section of the page pool (`XMemAllocatePhysicalPages`, shown through
//!   `XMemMapPhysicalPages` views) opens whole as one heap
//!   (`OpenExistingHeapFromFileMapping`, only if made `SEC_COMMIT`) and is
//!   addressed by section offset; remaps change nothing it holds;
//! - private memory (`XMemVirtualAlloc` committed whole, `XMemAllocDefault`'s
//!   large blocks) opens by address (`OpenExistingHeapFromAddress`), 0.52 ms
//!   an opening, and pins it: the title cannot free, decommit or protect it
//!   until the heap is released and fenced.
//!
//! Card pull (`VICTORY_CARD_PULL`, a working-branch experiment not in this
//! tree), the first of them for the copies in the
//! card's memory, pulled 0 MB a frame on the RTX 3060 run: its count said
//! the refreshed bytes were not in the sections it had opened. This says
//! where they are instead, by allocation: the page pool by section (from
//! the views the runtime tells `crate::inplace` of, so remaps are followed
//! live), else what `VirtualQuery` says of the address (`MEM_PRIVATE` in an
//! allocation `xmem` made, other private memory such as the title's own
//! `VirtualAlloc` calls, which go to the host unhooked, its heaps and
//! stacks; `MEM_MAPPED` that is no view of the pool; the image; free or
//! reserved, read as zeros). For each allocation: its size, the bytes a
//! frame, and since the start how often it was freed (`VirtualFree` through
//! the title's hook, `XMemFreeDefault`; a section: let go) and, for a
//! section, how many views of it were made (its remaps).
//!
//! Cost: one lookup in the views' book and, outside it, one `VirtualQuery`
//! per host region, cached by region until a free or the next line (a view
//! of the pool is never cached: its book is read each time). Off unless
//! asked: thousands of refreshes a frame each take two locks here.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::memcalls::sys::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
};

/// How often the line is logged.
const EVERY: Duration = Duration::from_secs(10);

/// Whether the counts are kept: `VICTORY_BACKING_STATS=1`.
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_BACKING_STATS")
}

/// What backs a byte of title memory on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// A view of a section of the page pool, in the views' book.
    Pool = 0,
    /// Private memory in an allocation `xmem` made (`XMemVirtualAlloc`,
    /// `XMemAllocDefault`'s large blocks), as `title_memory_allocated` said.
    Xmem,
    /// Private memory nobody told of: the title's own `VirtualAlloc`,
    /// host heaps, stacks.
    Private,
    /// A mapped view that is not one of the pool's in the book.
    Mapped,
    /// An image section (the title's executable, a DLL).
    Image,
    /// Free or reserved: nothing there (copies read zeros).
    Unbacked,
}

const KINDS: usize = 6;
const NAMES: [&str; KINDS] = ["pool views", "xmem private", "other private", "other mapped", "image", "free or reserved"];

/// The allocation a byte belongs to: a section of the pool (by handle), a
/// host allocation (by `AllocationBase`), or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Owner {
    Section(usize),
    Allocation(usize),
    Nothing,
}

/// [`Kind`] of a region as `VirtualQuery` describes it; `xmem`: its
/// allocation is one `xmem` made.
pub(crate) fn kind_of(state: u32, kind: u32, xmem: bool) -> Kind {
    if state != MEM_COMMIT {
        return Kind::Unbacked;
    }
    match kind {
        MEM_IMAGE => Kind::Image,
        MEM_MAPPED => Kind::Mapped,
        MEM_PRIVATE if xmem => Kind::Xmem,
        MEM_PRIVATE => Kind::Private,
        _ => Kind::Unbacked,
    }
}

/// `[at, at + len)` cut where views of the pool begin and end, by the views'
/// book (address -> bytes, section, offset): each share with the section its
/// view shows, or `None` where no view is. Adjacent shares of one section
/// are joined.
pub(crate) fn shares_in<S: Copy + Eq>(views: &BTreeMap<usize, (usize, S, u64)>, at: usize, len: usize) -> Vec<(usize, usize, Option<S>)> {
    let end = at.saturating_add(len);
    let mut out: Vec<(usize, usize, Option<S>)> = Vec::new();
    let mut here = at;
    while here < end {
        let (to, section) = match views.range(..=here).next_back().filter(|(base, view)| here < **base + view.0) {
            Some((&base, &(bytes, section, _))) => ((base + bytes).min(end), Some(section)),
            None => (views.range(here + 1..end).next().map_or(end, |(&base, _)| base), None),
        };
        match out.last_mut() {
            Some(last) if last.1 == here && last.2 == section => last.1 = to,
            _ => out.push((here, to, section)),
        }
        here = to;
    }
    out
}

/// A host region as `VirtualQuery` found it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    end: usize,
    kind: Kind,
    owner: Owner,
    /// The bytes of the whole allocation.
    bytes: u64,
}

/// The region of `cache` (start -> region) that holds `at`.
fn cached(cache: &BTreeMap<usize, Region>, at: usize) -> Option<Region> {
    cache.range(..=at).next_back().map(|(_, r)| *r).filter(|r| at < r.end)
}

/// Regions asked of the host, by their start.
static CACHE: Mutex<BTreeMap<usize, Region>> = Mutex::new(BTreeMap::new());

/// Allocations `xmem` told of (`crate::title_memory_allocated`): start ->
/// bytes.
static XMEM: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// The `XMEM` allocation that holds `at`: its start and bytes.
fn xmem_holding(book: &BTreeMap<usize, usize>, at: usize) -> Option<(usize, usize)> {
    book.range(..=at).next_back().map(|(&a, &n)| (a, n)).filter(|&(a, n)| at < a + n)
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size; any address may be asked.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// The bytes of the host allocation at `base`: its regions summed while
/// they say the same allocation (at most 65,536 of them).
fn allocation_bytes(base: usize) -> u64 {
    let mut at = base;
    for _ in 0..65_536 {
        match query(at) {
            Some(info) if info.AllocationBase as usize == base && info.RegionSize != 0 => at = info.BaseAddress as usize + info.RegionSize,
            _ => break,
        }
    }
    (at - base) as u64
}

/// What the host says of the region at `at`.
fn region(at: usize) -> Region {
    if let Some(r) = cached(&CACHE.lock().unwrap_or_else(|e| e.into_inner()), at) {
        return r;
    }
    let Some(info) = query(at) else {
        return Region { end: usize::MAX, kind: Kind::Unbacked, owner: Owner::Nothing, bytes: 0 };
    };
    let (start, end) = (info.BaseAddress as usize, (info.BaseAddress as usize).saturating_add(info.RegionSize.max(1)));
    let base = info.AllocationBase as usize;
    let book = xmem_holding(&XMEM.lock().unwrap_or_else(|e| e.into_inner()), base.max(start));
    let kind = kind_of(info.State, info.Type, book.is_some());
    let (owner, bytes) = match (kind, book) {
        (Kind::Unbacked, _) => (Owner::Nothing, 0),
        (_, Some((a, n))) => (Owner::Allocation(a), n as u64),
        _ => (Owner::Allocation(base), allocation_bytes(base)),
    };
    let r = Region { end, kind, owner, bytes };
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).insert(start, r);
    r
}

/// `[at, at + len)` by backing: bytes, kind, owner, the owner's bytes.
pub(crate) fn classify(at: usize, len: usize) -> Vec<(usize, Kind, Owner, u64)> {
    let mut out = Vec::new();
    for (from, to, section) in crate::inplace::view_shares(at, len) {
        if let Some((section, bytes)) = section {
            out.push((to - from, Kind::Pool, Owner::Section(section), bytes));
            continue;
        }
        let mut here = from;
        while here < to {
            let r = region(here);
            let stop = r.end.clamp(here + 1, to);
            out.push((stop - here, r.kind, r.owner, r.bytes));
            here = stop;
        }
    }
    out
}

/// An allocation's bytes since the last line, refreshed and sent up.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Hot {
    kind: Option<Kind>,
    bytes: u64,
    flows: [u64; 2],
}

/// An allocation since the start: frees (a section: let go) and views made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Life {
    frees: u64,
    views: u64,
}

static HOT: Mutex<Option<HashMap<Owner, Hot>>> = Mutex::new(None);
static LIFE: Mutex<Option<HashMap<Owner, Life>>> = Mutex::new(None);
/// By flow (refreshed, sent up) and [`Kind`], since the last line.
static TOTALS: [[AtomicU64; KINDS]; 2] = [const { [const { AtomicU64::new(0) }; KINDS] }; 2];

fn note(flow: usize, at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let pieces = classify(at, len);
    for &(n, kind, _, _) in &pieces {
        TOTALS[flow][kind as usize].fetch_add(n as u64, Ordering::Relaxed);
    }
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    let hot = hot.get_or_insert_with(HashMap::new);
    for (n, kind, owner, bytes) in pieces {
        let h = hot.entry(owner).or_default();
        h.kind = Some(kind);
        h.bytes = bytes;
        h.flows[flow] += n as u64;
    }
}

/// A refresh copied title memory `[at, at + len)` into a host copy.
pub(crate) fn refreshed(at: usize, len: usize) {
    note(0, at, len);
}

/// A copy in the card's memory sends title memory `[at, at + len)` up.
pub(crate) fn sent(at: usize, len: usize) {
    note(1, at, len);
}

fn life(owner: Owner, f: impl FnOnce(&mut Life)) {
    let mut life = LIFE.lock().unwrap_or_else(|e| e.into_inner());
    f(life.get_or_insert_with(HashMap::new).entry(owner).or_default());
}

/// `xmem` allocated `[at, at + len)` (`crate::title_memory_allocated`); a
/// commit inside an allocation already known is not a new one.
pub(crate) fn allocated(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let mut book = XMEM.lock().unwrap_or_else(|e| e.into_inner());
    if xmem_holding(&book, at).is_none() {
        book.insert(at, len);
    }
    drop(book);
    forget_regions();
}

/// The title frees or decommits `[at, at + len)` (0: the whole allocation),
/// before the host does (`crate::title_memory_freed`).
pub(crate) fn freed(at: usize, len: usize) {
    if !on() {
        return;
    }
    let base = query(at).map_or(at, |info| info.AllocationBase as usize);
    let owner = {
        let mut book = XMEM.lock().unwrap_or_else(|e| e.into_inner());
        match xmem_holding(&book, at) {
            Some((a, _)) => {
                if len == 0 && a == at {
                    book.remove(&a);
                }
                Owner::Allocation(a)
            }
            None => Owner::Allocation(base),
        }
    };
    life(owner, |l| l.frees += 1);
    forget_regions();
}

/// A view of `section` was made (`crate::inplace::title_memory_view`).
pub(crate) fn view_made(section: usize) {
    if on() {
        life(Owner::Section(section), |l| l.views += 1);
    }
}

/// The runtime let go of `section`.
pub(crate) fn section_gone(section: usize) {
    if on() {
        life(Owner::Section(section), |l| l.frees += 1);
    }
}

fn forget_regions() {
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// How many of `bytes` (largest first) hold `share` of their sum.
pub(crate) fn holding(bytes: &[u64], share: f64) -> usize {
    let all: u64 = bytes.iter().sum();
    if all == 0 {
        return 0;
    }
    let mut sum = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        sum += b;
        if sum as f64 >= all as f64 * share {
            return i + 1;
        }
    }
    bytes.len()
}

/// The size class of an allocation of `bytes`: under 1 MB, to 16, to 256,
/// 256 MB and more.
pub(crate) fn size_class(bytes: u64) -> usize {
    match bytes >> 20 {
        0 => 0,
        1..16 => 1,
        16..256 => 2,
        _ => 3,
    }
}

fn owner_text(owner: Owner) -> String {
    match owner {
        Owner::Section(h) => format!("section {h:#x}"),
        Owner::Allocation(a) => format!("@{a:#x}"),
        Owner::Nothing => "nothing".into(),
    }
}

/// The line, from the totals by flow and kind, the frames, and the
/// allocations with their bytes since the last line.
fn text(totals: &[[u64; KINDS]; 2], frames: f64, hot: &[(Owner, Hot, Life)]) -> String {
    const MB: f64 = 1048576.0;
    let frames = frames.max(1.0);
    let flow = |f: usize| {
        let all: u64 = totals[f].iter().sum();
        let kinds: Vec<String> = (0..KINDS).map(|k| format!("{} {:.2}", NAMES[k], totals[f][k] as f64 / MB / frames)).collect();
        format!("{:.2} MB/frame [{}]", all as f64 / MB / frames, kinds.join(", "))
    };
    let mut sizes = [0usize; 4];
    for (_, h, _) in hot {
        sizes[size_class(h.bytes)] += 1;
    }
    let mut hot: Vec<&(Owner, Hot, Life)> = hot.iter().collect();
    hot.sort_by(|a, b| (b.1.flows[0] + b.1.flows[1]).cmp(&(a.1.flows[0] + a.1.flows[1])).then(a.0.cmp(&b.0)));
    let each: Vec<u64> = hot.iter().map(|(_, h, _)| h.flows[0] + h.flows[1]).collect();
    let most = holding(&each, 0.9);
    let listed: Vec<String> = hot
        .iter()
        .take(most.min(8))
        .map(|(owner, h, l)| {
            format!(
                "{} {} {:.1} MB: {:.2} + {:.2} MB/frame, freed {}, views made {}",
                h.kind.map_or("?", |k| NAMES[k as usize]),
                owner_text(*owner),
                h.bytes as f64 / MB,
                h.flows[0] as f64 / MB / frames,
                h.flows[1] as f64 / MB / frames,
                l.frees,
                l.views,
            )
        })
        .collect();
    format!(
        "refreshed bytes by backing: refreshed {}; sent up {}; {} allocations (<1 MB {}, 1-16 MB {}, 16-256 MB {}, >=256 MB {}); \
         90% of the bytes in {}: {} (VICTORY_BACKING_STATS)",
        flow(0),
        flow(1),
        hot.len(),
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        most,
        if listed.is_empty() { "none".into() } else { listed.join("; ") },
    )
}

/// Frames since the last line, and when it was.
static SINCE: Mutex<Option<(Instant, f64)>> = Mutex::new(None);

/// With the frame-rate line: `frames` more; the line when [`EVERY`] has
/// passed since the last.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let frames = {
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let (at, n) = since.get_or_insert((Instant::now(), 0.0));
        *n += frames;
        if at.elapsed() < EVERY {
            return;
        }
        let n = *n;
        *since = Some((Instant::now(), 0.0));
        n
    };
    let totals: [[u64; KINDS]; 2] = std::array::from_fn(|f| std::array::from_fn(|k| TOTALS[f][k].swap(0, Ordering::Relaxed)));
    let hot = HOT.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let hot: Vec<(Owner, Hot, Life)> = {
        let life = LIFE.lock().unwrap_or_else(|e| e.into_inner());
        hot.into_iter().map(|(o, h)| (o, h, life.as_ref().and_then(|l| l.get(&o).copied()).unwrap_or_default())).collect()
    };
    // Regions not told of may have changed (the title's own `VirtualAlloc`).
    forget_regions();
    tracing::info!("{}", text(&totals, frames, &hot));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memcalls::sys::{MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn host_regions_are_told_apart_by_state_and_type() {
        assert_eq!(kind_of(MEM_COMMIT, MEM_PRIVATE, true), Kind::Xmem);
        assert_eq!(kind_of(MEM_COMMIT, MEM_PRIVATE, false), Kind::Private);
        assert_eq!(kind_of(MEM_COMMIT, MEM_MAPPED, false), Kind::Mapped);
        assert_eq!(kind_of(MEM_COMMIT, MEM_IMAGE, false), Kind::Image);
        assert_eq!(kind_of(MEM_RESERVE, MEM_PRIVATE, true), Kind::Unbacked);
        assert_eq!(kind_of(MEM_FREE, 0, false), Kind::Unbacked);
    }

    #[test]
    fn a_range_is_cut_where_views_begin_and_end() {
        const K: usize = 64 << 10;
        let mut views = BTreeMap::new();
        // Two views of section 7 side by side, a hole, one of section 9.
        views.insert(10 * K, (K, 7, 0));
        views.insert(11 * K, (2 * K, 7, 5 * K as u64));
        views.insert(15 * K, (K, 9, 0));
        let shares = shares_in(&views, 9 * K + 100, 7 * K);
        assert_eq!(
            shares,
            [(9 * K + 100, 10 * K, None), (10 * K, 13 * K, Some(7)), (13 * K, 15 * K, None), (15 * K, 16 * K, Some(9)), (16 * K, 16 * K + 100, None)]
        );
        assert_eq!(shares_in(&views, 11 * K + 5, 10), [(11 * K + 5, 11 * K + 15, Some(7))]);
        assert_eq!(shares_in::<usize>(&BTreeMap::new(), 4, 8), [(4, 12, None)]);
        assert!(shares_in(&views, 4, 0).is_empty());
    }

    #[test]
    fn a_cached_region_answers_only_inside_it() {
        let mut cache = BTreeMap::new();
        let r = Region { end: 200, kind: Kind::Private, owner: Owner::Allocation(100), bytes: 100 };
        cache.insert(100, r);
        assert_eq!(cached(&cache, 100), Some(r));
        assert_eq!(cached(&cache, 199), Some(r));
        assert_eq!(cached(&cache, 200), None);
        assert_eq!(cached(&cache, 99), None);
    }

    #[test]
    fn the_allocations_that_hold_ninety_percent_are_counted_largest_first() {
        assert_eq!(holding(&[90, 5, 5], 0.9), 1);
        assert_eq!(holding(&[50, 30, 15, 5], 0.9), 3);
        assert_eq!(holding(&[], 0.9), 0);
        assert_eq!(holding(&[0, 0], 0.9), 0);
        assert_eq!([0, 1 << 20, 16 << 20, 174 << 20, 3977 << 20].map(size_class), [0, 1, 2, 2, 3]);
    }

    #[test]
    fn the_line_names_each_backing_and_the_hot_allocations() {
        let mut totals = [[0u64; KINDS]; 2];
        totals[0][Kind::Xmem as usize] = 9 << 20;
        totals[0][Kind::Pool as usize] = 1 << 20;
        totals[1][Kind::Xmem as usize] = 4 << 20;
        let hot = [
            (Owner::Allocation(0x1000_0000), Hot { kind: Some(Kind::Xmem), bytes: 174 << 20, flows: [9 << 20, 4 << 20] }, Life { frees: 0, views: 0 }),
            (Owner::Section(0x5a8), Hot { kind: Some(Kind::Pool), bytes: 185 << 20, flows: [1 << 20, 0] }, Life { frees: 0, views: 5 }),
        ];
        let line = text(&totals, 1.0, &hot);
        assert!(line.starts_with("refreshed bytes by backing: refreshed 10.00 MB/frame [pool views 1.00, xmem private 9.00,"), "{line}");
        assert!(line.contains("sent up 4.00 MB/frame"), "{line}");
        assert!(line.contains("2 allocations (<1 MB 0, 1-16 MB 0, 16-256 MB 2, >=256 MB 0)"), "{line}");
        assert!(line.contains("90% of the bytes in 1: xmem private @0x10000000 174.0 MB: 9.00 + 4.00 MB/frame, freed 0, views made 0 ("), "{line}");
    }

    /// Private memory `xmem` told of is its own; the same memory before that
    /// is other private memory; a free is counted against the allocation.
    #[test]
    fn private_memory_is_xmem_s_once_told_of() {
        const LEN: usize = 3 << 16;
        // SAFETY: a fresh allocation, released below.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        forget_regions();
        let before = classify(at + 10, 100);
        assert_eq!(before, [(100, Kind::Private, Owner::Allocation(at), LEN as u64)]);
        // (`allocated` and `freed` are off without the switch: as they would do.)
        XMEM.lock().unwrap().insert(at, LEN);
        forget_regions();
        assert_eq!(classify(at, LEN), [(LEN, Kind::Xmem, Owner::Allocation(at), LEN as u64)]);
        XMEM.lock().unwrap().remove(&at);
        forget_regions();
        // SAFETY: allocated above, not used after.
        assert_ne!(unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }, 0);
    }
}
