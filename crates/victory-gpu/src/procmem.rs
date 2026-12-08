//! What holds the process's memory, said in the log every five seconds, in
//! every build.
//!
//! `copystat`'s memory lines (diagnostics builds) sort the process's memory
//! by what the layer's own counters say. This looks at the address space
//! itself (a walk with `VirtualQuery`) and splits the committed pages by
//! what they are:
//!
//! - private pages and pages of sections at console addresses (below 1 TiB:
//!   the title's own heaps and its page views, as `copystat`'s memory map
//!   takes them);
//! - private and mapped pages at host addresses (the layer's heap, thread
//!   stacks, the card's driver, our mapped files, DirectStorage's views);
//! - images (the title's executable, its libraries, the system's).
//!
//! Beside them the counters of what the layer holds in its own memory that
//! need no lock to read (translated shaders, shader containers, the pipeline
//! library's file, host copies of title memory, texture staging, upload
//! buffers held by lists, `XMemAlloc` blocks), which only the code that makes
//! them can say.
//!
//! The line is `process memory:`. What the system counts as private and the
//! census does not find at console addresses or in our counters is "unnamed"
//! there. The write-combined private pages at host addresses are named apart:
//! on NVIDIA (RTX 5080, 32 GB PC) the card's own memory the layer holds is
//! there, mapped into the process by the driver and counted in its private
//! bytes. In 160 memory maps of 16 runs (`copystat`'s, diagnostics builds)
//! they were the card's use (DXGI's local `CurrentUsage`) plus 0.54 GB (the
//! median; -0.45 to +0.88 GB while it moved), and "unnamed" grew with the
//! card as the texture queue filled it (12.4 -> 15.2 GB in five minutes of
//! walking), then stopped. [`card_mapped`] hands them on
//! (`crate::resource::commit_cut_tick`).
//! The process heaps' retained free blocks can be asked for with
//! `VICTORY_PROCESS_HEAPS=1` (it walks the process heaps, which takes their
//! locks: off by default). The walk runs on a thread of its own, but it holds
//! the address space's lock, which the submitting thread's own calls wait
//! for: the line is made only with `VICTORY_PROCESS_MEMORY=1`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Console addresses lie below this; everything the host allocates, above.
const HOST: usize = 1 << 40;
/// The regions at host addresses named in the line, largest first.
const BIGGEST: usize = 4;

/// Blocks of the title's general allocator that are alive (`XMemAlloc`
/// without a hook of the title's own: the layer's heap), and their bytes.
static HEAP_BLOCKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Physical-memory sections made (`XMemAllocatePhysicalPages`), and the
/// bytes they reserve; their committed part is in the census.
static SECTIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Private bytes at console addresses that the last walk found (the
/// title's own heaps and stacks; [`title_own`]), and whether a walk has run.
static TITLE_PRIVATE: AtomicU64 = AtomicU64::new(0);
static WALKED: AtomicBool = AtomicBool::new(false);

/// The memory the title itself holds, as the console would count it: the
/// private pages at console addresses (the last walk's: up to five seconds
/// old), the physical-page sections it made (their reserved size: each
/// physical page once, however many views show it) and its `XMemAlloc`
/// blocks. `None` until a walk has run (`VICTORY_PROCESS_MEMORY=0`: never).
/// Not the layer's own memory: host copies, shaders and the card's driver
/// are not the title's.
pub fn title_own() -> Option<u64> {
    WALKED.load(Relaxed).then(|| {
        own_sum(TITLE_PRIVATE.load(Relaxed), SECTIONS[1].load(Relaxed), HEAP_BLOCKS[1].load(Relaxed))
    })
}

/// [`title_own`]'s three parts, added.
fn own_sum(private: u64, sections: u64, heap: u64) -> u64 {
    private.saturating_add(sections).saturating_add(heap)
}

/// An `XMemAlloc` block of `size` bytes was made (`made`) or freed.
pub fn heap_block(size: usize, made: bool) {
    if made {
        HEAP_BLOCKS[0].fetch_add(1, Relaxed);
        HEAP_BLOCKS[1].fetch_add(size as u64, Relaxed);
    } else {
        HEAP_BLOCKS[0].fetch_sub(1, Relaxed);
        HEAP_BLOCKS[1].fetch_sub(size as u64, Relaxed);
    }
}

/// A section of physical pages of `bytes` bytes was made.
pub fn section_made(bytes: u64) {
    SECTIONS[0].fetch_add(1, Relaxed);
    SECTIONS[1].fetch_add(bytes, Relaxed);
}

/// The write-combined private bytes at host addresses the last walk found,
/// plus one (0: no walk yet).
static CARD_MAPPED: AtomicU64 = AtomicU64::new(0);

/// The write-combined private bytes at host addresses the last walk found
/// (every five seconds; `None` before the first, or with
/// `VICTORY_PROCESS_MEMORY=0`): with a driver that maps the card's memory
/// into the process, the card's memory this process holds, which its commit
/// counts.
pub(crate) fn card_mapped() -> Option<u64> {
    CARD_MAPPED.load(Relaxed).checked_sub(1)
}

/// What a committed region of the address space is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Private,
    Mapped,
    Image,
}

/// A committed region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub(crate) base: usize,
    pub(crate) size: u64,
    pub(crate) kind: Kind,
    /// Its pages are write-combined (`PAGE_WRITECOMBINE`).
    pub(crate) wc: bool,
}

/// The committed bytes of the address space by owner.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) regions: u64,
    /// Private pages at console addresses, and at host addresses.
    pub(crate) private: [u64; 2],
    /// Of the private pages at host addresses, the write-combined ones: the
    /// card's memory the driver maps into the process (and our own upload
    /// buffers, a few hundred MB).
    pub(crate) write_combined: u64,
    /// Pages of sections (or files) at console addresses, and at host ones.
    pub(crate) mapped: [u64; 2],
    pub(crate) image: u64,
    /// The largest regions at host addresses: address, bytes, kind.
    pub(crate) biggest: Vec<(usize, u64, Kind)>,
}

/// Sorts committed `regions` by owner; `in_title` says whether an address
/// is the title's (a console address).
pub(crate) fn tally(regions: impl IntoIterator<Item = Region>, in_title: impl Fn(usize) -> bool) -> Census {
    let mut c = Census::default();
    for r in regions {
        c.regions += 1;
        let title = r.kind != Kind::Image && in_title(r.base);
        match (r.kind, title) {
            (Kind::Private, true) => c.private[0] += r.size,
            (Kind::Private, false) => {
                c.private[1] += r.size;
                if r.wc {
                    c.write_combined += r.size;
                }
            }
            (Kind::Mapped, true) => c.mapped[0] += r.size,
            (Kind::Mapped, false) => c.mapped[1] += r.size,
            (Kind::Image, _) => c.image += r.size,
        }
        if !title && r.kind != Kind::Image {
            let at = c.biggest.partition_point(|&(_, b, _)| b >= r.size);
            if at < BIGGEST {
                c.biggest.insert(at, (r.base, r.size, r.kind));
                c.biggest.truncate(BIGGEST);
            }
        }
    }
    c
}

/// The committed regions of this process, by a walk over the address space.
fn committed_regions() -> Vec<Region> {
    use crate::memcalls::sys::{
        MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE, VirtualQuery,
    };
    let mut out = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data the call fills in; it reads the address space's
        // bookkeeping, not the memory at `at`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let read = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if read == 0 || info.RegionSize == 0 {
            break;
        }
        if info.State == MEM_COMMIT {
            let kind = match info.Type {
                MEM_PRIVATE => Some(Kind::Private),
                MEM_MAPPED => Some(Kind::Mapped),
                MEM_IMAGE => Some(Kind::Image),
                _ => None,
            };
            if let Some(kind) = kind {
                let wc = info.Protect & PAGE_WRITECOMBINE != 0;
                out.push(Region { base: info.BaseAddress as usize, size: info.RegionSize as u64, kind, wc });
            }
        }
        match (info.BaseAddress as usize).checked_add(info.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    out
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
pub(crate) fn process_memory() -> (u64, u64) {
    use crate::memcalls::ps::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
pub(crate) fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

/// What the process heaps hold: bytes allocated and bytes committed
/// (the difference is free but kept), and how many heaps.
fn heaps() -> (u64, u64, usize) {
    use crate::memcalls::sys::{GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    // SAFETY: plain queries; the handle array is sized by the first call
    // (and some room for heaps made since).
    unsafe {
        let n = GetProcessHeaps(0, std::ptr::null_mut()) as usize;
        let mut handles = vec![std::ptr::null_mut(); n + 8];
        let n = (GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) as usize).min(handles.len());
        let (mut allocated, mut committed) = (0u64, 0u64);
        for &h in &handles[..n] {
            let mut s: HEAP_SUMMARY = std::mem::zeroed();
            s.cb = size_of::<HEAP_SUMMARY>() as u32;
            if HeapSummary(h, 0, &mut s) != 0 {
                allocated += s.cbAllocated as u64;
                committed += s.cbCommitted as u64;
            }
        }
        (allocated, committed, n)
    }
}

/// `VICTORY_PROCESS_HEAPS=2`, at most once a minute: each heap's blocks in
/// use walked (`HeapWalk`, under the heap's lock: the process's allocations
/// wait meanwhile), by heap and by size class (powers of two), the largest
/// first, to tell what holds the process's heaps (3.4 GB of them on a 16 GB
/// PC, nothing else saying what): the process's own heap is the layer's
/// and the C runtime's (Rust allocates there), the others mostly the
/// driver's.
fn heap_walk() -> Option<String> {
    use crate::memcalls::sys::{
        GetProcessHeap, GetProcessHeaps, HeapLock, HeapUnlock, HeapWalk, PROCESS_HEAP_ENTRY,
    };
    const PROCESS_HEAP_ENTRY_BUSY: u16 = 0x0004;
    let mb = |b: u64| b >> 20;
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 60_000 {
        return None;
    }
    LAST.store(now.max(1), Relaxed);
    let began = std::time::Instant::now();
    let mut per_heap: Vec<(u64, u64, bool)> = Vec::new();
    let mut classes = [(0u64, 0u64); 40];
    // SAFETY: the handles are the process's own heaps; each is locked while
    // it is walked, and the entry is the documented in/out structure.
    unsafe {
        let own = GetProcessHeap();
        let n = GetProcessHeaps(0, std::ptr::null_mut()) as usize;
        let mut handles = vec![std::ptr::null_mut(); n + 8];
        let n = (GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) as usize).min(handles.len());
        for &h in &handles[..n] {
            if HeapLock(h) == 0 {
                continue;
            }
            let mut e: PROCESS_HEAP_ENTRY = std::mem::zeroed();
            let (mut blocks, mut bytes) = (0u64, 0u64);
            while HeapWalk(h, &mut e) != 0 {
                if e.wFlags & PROCESS_HEAP_ENTRY_BUSY != 0 {
                    let size = e.cbData as u64;
                    blocks += 1;
                    bytes += size;
                    let class = (64 - size.max(1).leading_zeros()) as usize;
                    let c = &mut classes[class.min(39)];
                    c.0 += 1;
                    c.1 += size;
                }
            }
            HeapUnlock(h);
            per_heap.push((bytes, blocks, h == own));
        }
    }
    per_heap.sort_by_key(|h| std::cmp::Reverse(h.0));
    let heaps: Vec<String> = per_heap
        .iter()
        .take(5)
        .map(|&(bytes, blocks, own)| format!("{} MB in {blocks} blocks{}", mb(bytes), if own { " (the process's own)" } else { "" }))
        .collect();
    let mut by_class: Vec<(usize, (u64, u64))> = classes.iter().copied().enumerate().filter(|(_, c)| c.1 > 0).collect();
    by_class.sort_by_key(|c| std::cmp::Reverse(c.1.1));
    let sizes: Vec<String> = by_class
        .iter()
        .take(8)
        .map(|&(class, (n, bytes))| {
            let from = if class == 0 { 0 } else { 1u64 << (class - 1) };
            format!("{} MB in {n} blocks of {}..{} KiB", mb(bytes), from >> 10, (1u64 << class) >> 10)
        })
        .collect();
    Some(format!(
        "; walked in {} ms: heaps {}; by size {}",
        began.elapsed().as_millis(),
        heaps.join(", "),
        sizes.join(", ")
    ))
}

/// Whether the line is made (`VICTORY_PROCESS_MEMORY=0`: not).
/// Off unless `VICTORY_PROCESS_MEMORY=1`: the walk holds the address space's
/// lock (see [`walk_due`]), so in play it was a hitch of 0.3-1.1 s every five
/// seconds for every player (#4315). It is for memory work, not for play.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PROCESS_MEMORY").is_some_and(|v| v == "1"))
}

/// Whether the walk is due: at most every `VICTORY_PROCESS_MEMORY_S`
/// seconds (60 by default; the frame-rate line asks every 5).
///
/// The walk asks the system about every region of the address space
/// (76,000 of them in the prison prologue on 16 GB, 2026-11-30), and that
/// took 340-500 ms, at times 1.1 s, every five seconds. Meanwhile the
/// address space's lock is the walk's: the layer's own `GetWriteWatch`,
/// `VirtualProtect` and `VirtualAlloc` calls, made in every submission,
/// wait behind it (a timeline of the diagnostics build showed a frame's
/// present waiting in `VirtualQuery`).
fn walk_due() -> bool {
    static EVERY_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let every = *EVERY_MS.get_or_init(|| {
        std::env::var("VICTORY_PROCESS_MEMORY_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(60) * 1000
    });
    let now = crate::host::now_ms().max(1);
    let last = LAST.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < every {
        return false;
    }
    LAST.store(now, Relaxed);
    true
}

/// Starts the line on a thread of its own; called with the frame-rate
/// line's five-second part. A walk still running when the next is due is
/// not doubled.
pub(crate) fn line() {
    static WALKING: AtomicBool = AtomicBool::new(false);
    if !on() || !walk_due() || WALKING.swap(true, Relaxed) {
        return;
    }
    let started = std::thread::Builder::new().name("victory-process-memory".into()).spawn(|| {
        log();
        WALKING.store(false, Relaxed);
    });
    if started.is_err() {
        WALKING.store(false, Relaxed);
    }
}

fn log() {
    static N: AtomicU64 = AtomicU64::new(0);
    let started = std::time::Instant::now();
    let (working, private) = process_memory();
    let census = tally(committed_regions(), |at| at < HOST);
    TITLE_PRIVATE.store(census.private[0], Relaxed);
    WALKED.store(true, Relaxed);
    let walked = started.elapsed();
    let card = crate::host::host().and_then(|h| h.video_memory_groups()).map_or(0, |[own, _]| own[1]);
    CARD_MAPPED.store(census.write_combined + 1, Relaxed);
    let mb = |b: u64| b >> 20;
    let (free, _) = system_memory();
    let [shaders, shader_bytes, translated, translated_bytes, library, saved, trimmed] = crate::pipeline::kept();
    let copies = crate::shadow::live_copies();
    let staging = crate::texture::live_staging_bytes();
    let [lists_held, lists_held_bytes] = [crate::host::ALIVE[6].load(Relaxed), crate::host::ALIVE[7].load(Relaxed)];
    let heap = [HEAP_BLOCKS[0].load(Relaxed), HEAP_BLOCKS[1].load(Relaxed)];
    let sections = [SECTIONS[0].load(Relaxed), SECTIONS[1].load(Relaxed)];
    // CPU mirrors of host copies in temporary files' views
    // (`CARD_CPU_FILE`): mapped file pages, not commit, though counted with
    // the copies' bytes; and of all mirrors, those not kept now
    // (`VICTORY_NO_MIRROR`: discarded or out of the working set).
    let [_, file_mirrors, mirrors_off] = crate::shadow::mirror_bytes();
    // The pipeline library's file is mapped: file pages, not commit. (So are
    // the mirrors' files, said beside it.)
    let mapped_other = census.mapped[1].saturating_sub(library);
    // Ours, in the process's own commit. The texture staging and the upload
    // buffers are the card driver's (system memory it shares with the card).
    // The copies' mirrors in files' views are mapped, not private: counted
    // here they were "named" private bytes nobody had.
    let ours = shader_bytes + translated_bytes + copies[1].saturating_sub(file_mirrors) + heap[1];
    // (The title's mapped section pages are not in the private bytes, the
    // system's `PagefileUsage`: counted here they hid 6.9 GB of what the
    // layer and the driver hold behind "named" on a 16 GB PC.)
    // The card's memory the driver maps as write-combined private pages is named too (`card_mapped`, #4288).
    let found = census.private[0] + ours + census.write_combined;
    let lists = [
        crate::host::ALIVE[0].load(Relaxed),
        crate::host::PRELUDES_ALIVE.load(Relaxed),
        crate::host::preludes_idle() as u64,
        crate::list::TRIMMED_LISTS.load(Relaxed),
    ];
    let seen = census.private[0] + census.private[1] + census.mapped[0] + mapped_other;
    // At most once a minute: `HeapSummary` holds each heap's lock while it
    // counts, and with 3.6 million blocks every allocation in the process
    // waited for it. At every line (5 s) it froze the game 1.5-2 s each
    // time, 37 frames over 500 ms in three minutes of play against 4
    // without it (lowmem bench, 2026-11-30).
    static HEAPS_LAST: AtomicU64 = AtomicU64::new(0);
    let heaps_due = {
        let now = crate::host::now_ms();
        let last = HEAPS_LAST.load(Relaxed);
        (last == 0 || now.saturating_sub(last) >= 60_000) && {
            HEAPS_LAST.store(now.max(1), Relaxed);
            true
        }
    };
    let heaps = if heaps_due && std::env::var_os("VICTORY_PROCESS_HEAPS").is_some_and(|v| v != "0") {
        let (allocated, committed, n) = heaps();
        let walk = if std::env::var_os("VICTORY_PROCESS_HEAPS").is_some_and(|v| v == "2") { heap_walk() } else { None };
        format!(
            "; the process's {n} heaps hold {} MB in blocks and {} MB committed ({} MB free but kept){}",
            mb(allocated),
            mb(committed),
            mb(committed.saturating_sub(allocated)),
            walk.unwrap_or_default()
        )
    } else {
        String::new()
    };
    let biggest: Vec<String> = census
        .biggest
        .iter()
        .map(|&(at, b, k)| format!("{at:#x} {} MB {}", mb(b), if k == Kind::Private { "private" } else { "mapped" }))
        .collect();
    tracing::info!(
        n = N.fetch_add(1, Relaxed) + 1,
        "process memory: {} MB private by the system ({} MB in memory), {} MB committed found by address in {} regions \
         ({} ms): at console addresses (the title's own) {} MB private and {} MB mapped ({} sections made, {} MB \
         reserved), at host addresses {} MB private (the layer's heap, stacks, the driver; {} MB of it write-combined, the \
         card's memory the driver maps into the process: the card's own in use {} MB) and {} MB mapped (without the \
         pipeline library's file, {} MB; of it {} MB the copies' mirror files), images {} MB; the PC has {} MB free | held by us, \
         in the process: shader containers {} ({} MB), translated shaders {} ({} MB host code), host copies of title \
         memory {} ({} MB, of them {} MB CPU mirrors in files' views, mapped and not private; {} MB of all mirrors not \
         kept now), XMem heap blocks {} ({} MB); the pipeline library file {} MB, last save {} MB, {} MB let go from memory | in the \
         PC's memory shared with the card: staging of textures {} MB, upload buffers held by lists {} ({} MB) | named \
         {} MB, unnamed {} MB of the private bytes (the driver's own: host lists {}, preludes {} of them {} kept, \
         idle lists trimmed {}); largest at host addresses: {}{heaps}",
        mb(private),
        mb(working),
        mb(seen),
        census.regions,
        walked.as_millis(),
        mb(census.private[0]),
        mb(census.mapped[0]),
        sections[0],
        mb(sections[1]),
        mb(census.private[1]),
        mb(census.write_combined),
        mb(card),
        mb(mapped_other),
        mb(library),
        mb(file_mirrors),
        mb(census.image),
        mb(free),
        shaders,
        mb(shader_bytes),
        translated,
        mb(translated_bytes),
        copies[0],
        mb(copies[1]),
        mb(file_mirrors),
        mb(mirrors_off),
        heap[0],
        mb(heap[1]),
        mb(library),
        mb(saved),
        mb(trimmed),
        mb(staging),
        lists_held,
        mb(lists_held_bytes),
        mb(found),
        mb(private.saturating_sub(found)),
        lists[0],
        lists[1],
        lists[2],
        lists[3],
        if biggest.is_empty() { "none".to_owned() } else { biggest.join(", ") },
    );
    // Issue 4520: a snapshot is sized to its whole copy, however little of it is declared.
    let [sized, taken, kept, kept_bytes] = crate::shadow::snapshot_use();
    tracing::info!(
        "snapshots since the last line: {} MB sized for {} MB declared; {} idle kept for reuse, {} MB",
        mb(sized),
        mb(taken),
        kept,
        mb(kept_bytes)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(base: usize, size: u64, kind: Kind) -> Region {
        Region { base, size, kind, wc: false }
    }

    #[test]
    fn regions_are_sorted_by_owner() {
        let title = |at: usize| (0x1000..0x9000).contains(&at);
        let c = tally(
            [
                region(0x1000, 10, Kind::Private),
                region(0x2000, 20, Kind::Mapped),
                region(0x10000, 30, Kind::Private),
                region(0x20000, 40, Kind::Mapped),
                region(0x30000, 50, Kind::Image),
                region(0x4000, 60, Kind::Image),
            ],
            title,
        );
        assert_eq!(c.private, [10, 30]);
        assert_eq!(c.mapped, [20, 40]);
        assert_eq!(c.image, 110, "an image is an image wherever it lies");
        assert_eq!(c.regions, 6);
    }

    /// Write-combined private pages at host addresses (the card's memory the
    /// driver maps into the process) are counted apart, inside the private
    /// bytes; not at console addresses, not mapped sections.
    #[test]
    fn write_combined_private_pages_at_host_addresses_are_counted_apart() {
        let wc = |base: usize, size: u64, kind: Kind| Region { base, size, kind, wc: true };
        let c = tally(
            [
                wc(0x1000, 10, Kind::Private),
                wc(0x10000, 30, Kind::Private),
                region(0x20000, 40, Kind::Private),
                wc(0x30000, 50, Kind::Mapped),
            ],
            |at| at < 0x9000,
        );
        assert_eq!(c.private, [10, 70]);
        assert_eq!(c.write_combined, 30);
        assert_eq!(c.mapped, [0, 50]);
    }

    #[test]
    fn the_largest_regions_at_host_addresses_are_named_in_order() {
        let c = tally((0..10).map(|i| region(0x10_0000 + i * 0x1000, (i as u64 % 5) * 7 + 1, Kind::Private)), |_| false);
        let sizes: Vec<u64> = c.biggest.iter().map(|b| b.1).collect();
        assert_eq!(sizes.len(), BIGGEST);
        assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "{sizes:?}");
        assert_eq!(sizes[0], 29);
        let inside = tally([region(0x10, 1 << 30, Kind::Private)], |_| true);
        assert!(inside.biggest.is_empty(), "the title's own are not asked about");
    }

    #[test]
    fn the_titles_own_memory_is_its_three_parts() {
        assert_eq!(own_sum(3 << 30, 4 << 30, 1 << 20), (7 << 30) + (1 << 20));
        assert_eq!(own_sum(u64::MAX, 1, 1), u64::MAX, "saturates");
    }

    #[test]
    fn a_walk_of_this_process_finds_what_it_holds() {
        let big = vec![1u8; 64 << 20];
        let c = tally(committed_regions(), |_| false);
        assert!(c.private[1] >= 64 << 20, "{} MB private", c.private[1] >> 20);
        assert!(c.image > 0);
        assert!(c.regions > 10);
        drop(big);
    }
}