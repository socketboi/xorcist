//! Handing memory the process does not touch back to Windows
//! (`VICTORY_RAM_TRIM`; off unless asked for).
//!
//! The process commits about 32 GB and holds 20 to 38 GB in its working set
//! downtown; most of it is not touched again for minutes: the display
//! driver's shader cache files it mapped and read while pipelines were made,
//! other mapped files read once, title memory left as it was after loading,
//! our own copies nothing asked for in a while. Windows takes such pages
//! itself when memory runs out, but late, and then from every program at
//! once.
//!
//! **What this frees is RAM, not commit.** Every mode here only takes pages
//! out of the process's working set (`EmptyWorkingSet`, `VirtualUnlock` of
//! pages that are not locked). A page taken out keeps its contents: a clean
//! page of a file goes to the standby list (free memory at once, and a read
//! brings it back from there or from the file), a page the process wrote
//! goes to the modified list and from there to the page file or its file
//! only when something else wants the room; touched again, it comes back
//! (a soft fault while it is still in memory). Commit charge (private bytes,
//! what the page file must back) does not move at all. `MEM_RESET`,
//! `DiscardVirtualMemory` and `OfferVirtualMemory` are **not** used: they
//! lose contents (and do not lower commit either), and no range here has
//! contents that can be made again with certainty (a CPU mirror with
//! "changes only" is the reference that tells what changed, so discarding it
//! would send wrong bytes; title memory and the driver's files are not ours
//! to make again).
//!
//! Modes:
//!
//! - `whole`: the behaviour of KyleS98/VIctory-Neo's `mod trim` in
//!   `crates/victory-gpu/src/residency.rs` (GPL-3.0-or-later; commits
//!   `87f89c5`, `18231b9`, `bbb0995`, `d9d2c3d`; reasoning in its
//!   `docs/memory.md`), as reported in issue 4687: `K32EmptyWorkingSet` of
//!   the whole process on a thread of its own when free RAM is under a tenth
//!   of the PC's memory (3 to 8 GiB), or the working set is over two fifths
//!   of it (6 to 20 GiB, no sooner than 2 minutes after the last); 30 s
//!   between two when the last gave back 512 MB or more, else 2 minutes.
//!   Never while the driver makes pipelines: Neo traced a launch stall (the
//!   watchdog at `+0x23cf683`) to a Direct3D thread inside NVIDIA's
//!   `NvMemMapStoragex.dll` holding the driver's lock while the pages of its
//!   cache files, trimmed shortly before, came back. One difference from
//!   Neo: there, memory under a third of the line trimmed even while
//!   pipelines were made; here the pipeline gate holds always. Measured on a
//!   5070 Ti / 31 GB (issue 4687): working set 18-20 -> 11.7 GB, fps 17.5 ->
//!   19.1, but each hand-back takes ~2 s and the frames after it come late
//!   (410 and 394 ms worst): every page the game touches next is faulted
//!   back at once, and the call holds the working-set lock meanwhile.
//! - `soft`: the same two triggers, without that hitch. No whole-process
//!   call: only ranges known to be cold, a few MB a frame (`VICTORY_RAM_TRIM_SLICE_MB`,
//!   default 4, 1 to 64; and at most 2 ms of work a frame), on a thread of
//!   its own woken once a frame, so no frame waits for a long working-set
//!   operation and what comes back comes back a little at a time. It goes on
//!   until free RAM is a gigabyte over the line and the working set an
//!   eighth under its line, or nothing cold is left. Classes, in order:
//!   1. `driver-cache`: mappings of the display driver's shader cache files
//!      (NVIDIA `*.nvph` and the `DXCache`/`GLCache` folders, AMD's
//!      `DxCache`/`DxcCache`, `D3DSCache`) at host addresses. Pages of a
//!      file; read while pipelines are made, then not until a new one is
//!      (Neo measured 13.1 GB of 40 cold here). Only after a minute with no
//!      pipeline made or loaded and none waiting (the stall above).
//!   2. `mapped-file`: other mapped files at host addresses, mapped
//!      read-only (`PAGE_READONLY`/`PAGE_EXECUTE_READ`, so no page of them is
//!      dirty and nothing is written anywhere), 1 MB or more. Not images
//!      (executables and libraries) and not sections without a file (the
//!      page file backs them: those are data). After 10 s with no pipeline.
//!   3. `own`: CPU mirrors of card copies in pageable memory of ours, clean
//!      and idle for 30 s and 600 frames (`crate::shadow::idle_cpu_mirrors`;
//!      only with `VICTORY_CARD_CPU_HEAP` or the mirror folder, empty
//!      otherwise). A mirror with bytes waiting to go to the card, or whose
//!      lock is held, is not taken: no in-flight upload reads it.
//!   4. `title`: with the page map on (`VICTORY_PAGE_MAP=1`) only, title
//!      pages it declared and saw nothing of for 3,600 frames
//!      (`crate::pagemap::idle_runs`). The map does not see the title's own
//!      CPU reads, so this is checked by what comes back (below).
//!
//!   What is "cold" is checked afterwards: when a range comes round again,
//!   what of it is in memory again was touched since. A range of which more
//!   than a quarter came back is left alone for 1, 2, 4 ... 16 rounds.
//!
//! In every mode, a page is taken out only when `QueryWorkingSetEx` says it
//! is resident, not locked (`VirtualLock`: `VirtualUnlock` would unlock it)
//! and not a large page; title ranges whose region is `PAGE_GUARD` or
//! `PAGE_NOACCESS` are skipped. Write watching survives: the kernel keeps a
//! written page's dirty bit for `GetWriteWatch` when it takes the page out
//! (tested below); guard protections are not changed (taking a page out is
//! no access).
//!
//! A hard minimum working set (`VICTORY_KEEP_RAM_GB`, #568) stops both modes
//! at that size; the launcher leaves it off when this is on.
//!
//! Every 600 frames a line: the working set at the last line and now, the MB
//! taken out by class, what came back, and the milliseconds spent.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// Console addresses lie below this; the host's allocations above
/// (`crate::procmem`).
const HOST: usize = 1 << 40;
const PAGE: usize = 4096;
/// Frames between two lines.
const EVERY: u64 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Whole,
    Soft,
}

/// `VICTORY_RAM_TRIM`: `whole` or `soft`; anything else (unset, `0`) off.
pub(crate) fn mode_of(spec: Option<&str>) -> Mode {
    match spec.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("whole") => Mode::Whole,
        Some("soft") => Mode::Soft,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_RAM_TRIM").ok().as_deref()))
}

/// The two lines of a PC of `total` bytes: free memory under which it is
/// short, and the working set over which the process holds too much.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lines {
    pub(crate) short: u64,
    pub(crate) large: u64,
}

/// A tenth of the PC's memory (3 to 8 GiB) and two fifths (6 to 20 GiB), or
/// what is given in MB (`VICTORY_RAM_TRIM_FREE_MB`, `VICTORY_RAM_TRIM_SET_MB`).
pub(crate) fn lines(total: u64, free_mb: Option<u64>, set_mb: Option<u64>) -> Lines {
    Lines {
        short: free_mb.map_or((total / 10).clamp(3 * GIB, 8 * GIB), |mb| mb * MIB),
        large: set_mb.map_or((total / 5 * 2).clamp(6 * GIB, 20 * GIB), |mb| mb * MIB),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Free RAM under the short line.
    Short,
    /// The working set over the large line.
    Large,
}

/// How long after a whole-process hand-back that gave back `gave` bytes the
/// next may come, ms (Neo's `rest`).
pub(crate) fn rest(gave: u64) -> u64 {
    if gave < 512 * MIB { 120_000 } else { 30_000 }
}

/// Whether the driver has been left alone long enough for `why`: 10 s when
/// short of memory, a minute for the process's size. `busy`: pipelines wait
/// to be made or a library call runs, which holds always.
pub(crate) fn gate_open(why: Why, quiet_ms: u64, busy: bool) -> bool {
    !busy && quiet_ms >= if why == Why::Short { 10_000 } else { 60_000 }
}

/// `whole`: whether to hand back now. `since_last`: ms since the last
/// hand-back ended (`None`: none yet), which gave back `last_gave` bytes.
pub(crate) fn decide_whole(
    lines: Lines,
    free: u64,
    working_set: u64,
    quiet_ms: u64,
    busy: bool,
    since_last: Option<u64>,
    last_gave: u64,
) -> Option<Why> {
    let why = if free < lines.short {
        Why::Short
    } else if working_set >= lines.large {
        Why::Large
    } else {
        return None;
    };
    if !gate_open(why, quiet_ms, busy) {
        return None;
    }
    let wait = rest(last_gave).max(if why == Why::Short { 0 } else { 120_000 });
    match since_last {
        Some(ms) if ms < wait => None,
        _ => Some(why),
    }
}

/// `soft`: whether trimming goes on (`armed`: it went on last time). It
/// starts at a line and stops a gigabyte of free memory over the short line
/// and an eighth under the large one.
pub(crate) fn soft_wanted(lines: Lines, free: u64, working_set: u64, armed: bool) -> Option<Why> {
    if free < lines.short + if armed { GIB } else { 0 } {
        Some(Why::Short)
    } else if working_set >= if armed { lines.large - lines.large / 8 } else { lines.large } {
        Some(Why::Large)
    } else {
        None
    }
}

/// The classes of `soft`, in the order they are taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    DriverCache = 0,
    MappedFile = 1,
    Own = 2,
    Title = 3,
}
const CLASSES: usize = 4;
const CLASS_NAMES: [&str; CLASSES] = ["driver-cache", "mapped-file", "own", "title"];

/// Whether a class may be taken now: the driver's cache files only after a
/// minute with no pipeline whatever the reason, the rest by [`gate_open`].
pub(crate) fn class_open(class: Class, why: Why, quiet_ms: u64, busy: bool) -> bool {
    match class {
        Class::DriverCache => !busy && quiet_ms >= 60_000,
        _ => gate_open(why, quiet_ms, busy),
    }
}

/// Rounds a range is left alone after one in which `back` of the `taken`
/// bytes it lost last round had come back (`skipped`: the rounds it was left
/// alone the last time): more than a quarter back doubles it (1 to 16), less
/// starts again at none.
pub(crate) fn backoff(back: u64, taken: u64, skipped: u32) -> u32 {
    if taken > 0 && back.saturating_mul(4) > taken { (skipped * 2).clamp(1, 16) } else { 0 }
}

/// Whether a mapped file of that name is a display driver's shader cache.
pub(crate) fn is_driver_cache(name: &str) -> bool {
    let lower = name.to_ascii_lowercase().replace('/', "\\");
    let file = lower.rsplit('\\').next().unwrap_or("");
    (file.len() > 5 && file.ends_with(".nvph"))
        || ["\\nvidia\\dxcache\\", "\\nvidia\\glcache\\", "\\amd\\dxcache\\", "\\amd\\dxccache\\", "\\d3dscache\\"]
            .iter()
            .any(|dir| lower.contains(dir))
}

/// Whether a mapped-file region with that protection may be taken as a
/// plain mapped file: read-only views only, so no page of it is dirty.
pub(crate) fn read_only_view(protect: u32) -> bool {
    use crate::memcalls::sys::{PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_WRITECOMBINE};
    protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE) == 0 && matches!(protect & 0xff, PAGE_READONLY | PAGE_EXECUTE_READ)
}

/// The pages of a `QueryWorkingSetEx` answer that may be taken out: resident
/// (bit 0), not locked (bit 22), not large (bit 23).
pub(crate) fn takeable(flags: usize) -> bool {
    flags & 1 != 0 && flags & (1 << 22) == 0 && flags & (1 << 23) == 0
}

/// Runs of takeable pages among `flags` (page `i` at `base + i * PAGE`), as
/// (first page, pages).
pub(crate) fn runs(flags: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, f) in flags.iter().enumerate() {
        if takeable(*f) {
            match out.last_mut() {
                Some((first, n)) if *first + *n == i => *n += 1,
                _ => out.push((i, 1)),
            }
        }
    }
    out
}

// ---- figures for the line ----

/// Bytes taken out by class since the last line, what came back, µs spent,
/// whole-process hand-backs and their bytes, frames the pipeline gate held.
static TAKEN: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static BACK: AtomicU64 = AtomicU64::new(0);
static SPENT_US: AtomicU64 = AtomicU64::new(0);
static WHOLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static GATED: AtomicU64 = AtomicU64::new(0);

/// From the once-a-second sweep: the driver's quiet time and whether it is
/// busy, and what `soft` is to do.
static QUIET_MS: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicBool = AtomicBool::new(true);
/// `soft`: 0 nothing, 1 short, 2 large.
static WANT: AtomicU32 = AtomicU32::new(0);
/// [`crate::pipeline::made_so_far`] at the last sweep: a slice stops when it
/// moved.
static MADE_SEEN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn working_set() -> u64 {
    use crate::memcalls::ps::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

/// The process's hard minimum working set in bytes, if one is set
/// (`VICTORY_KEEP_RAM_GB`).
fn hard_minimum() -> Option<u64> {
    use crate::memcalls::sys::GetProcessWorkingSetSizeEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
    // SAFETY: our own process and out pointers.
    let ok = unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min, &mut max, &mut flags) } != 0;
    (ok && flags & 1 != 0).then_some(min as u64)
}

fn the_lines(total: u64) -> Lines {
    static GIVEN: OnceLock<(Option<u64>, Option<u64>)> = OnceLock::new();
    let (free, set) = *GIVEN.get_or_init(|| {
        let mb = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|v| *v > 0);
        (mb("VICTORY_RAM_TRIM_FREE_MB"), mb("VICTORY_RAM_TRIM_SET_MB"))
    });
    lines(total, free, set)
}

/// How long the display driver has been left alone, ms: since a host
/// pipeline was last made or loaded; 0 while one waits or a library call
/// runs (Neo's `quiet`).
fn quiet(now: u64, busy: bool) -> u64 {
    static SINCE: AtomicU64 = AtomicU64::new(0);
    let made = crate::pipeline::made_so_far();
    if busy || MADE_SEEN.swap(made, Relaxed) != made || SINCE.load(Relaxed) == 0 {
        SINCE.store(now.max(1), Relaxed);
        return 0;
    }
    now.saturating_sub(SINCE.load(Relaxed))
}

/// Called by `crate::residency::refresh` (the sweep, about once a second)
/// with the PC's free and whole memory.
pub(crate) fn second(free: u64, total: u64) {
    let mode = mode();
    if mode == Mode::Off || total == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms().max(1);
    if now.saturating_sub(LAST.load(Relaxed)) < 900 {
        return;
    }
    LAST.store(now, Relaxed);
    let lines = the_lines(total);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        let floor = hard_minimum();
        tracing::info!(
            target: "victory_gpu::memory",
            "RAM trim (VICTORY_RAM_TRIM={}): the process's untouched memory is handed back below {} MB free or above {} MB held, \
             never while pipelines are made; it frees RAM, not commit{}",
            if mode == Mode::Whole { "whole" } else { "soft" },
            lines.short / MIB,
            lines.large / MIB,
            floor.map_or(String::new(), |b| format!(
                "; a hard minimum working set of {} MB is set (VICTORY_KEEP_RAM_GB) and stops it there",
                b / MIB
            ))
        );
    }
    let busy = crate::pipeline::driver_busy();
    let quiet_ms = quiet(now, busy);
    BUSY.store(busy, Relaxed);
    QUIET_MS.store(quiet_ms, Relaxed);
    match mode {
        Mode::Whole => whole::look(lines, free, quiet_ms, busy, now),
        Mode::Soft => {
            let armed = WANT.load(Relaxed) != 0;
            // (The working set is asked only when the PC is not short.)
            let want = if free < lines.short + if armed { GIB } else { 0 } {
                Some(Why::Short)
            } else {
                soft_wanted(lines, free, working_set(), armed)
            };
            WANT.store(
                match want {
                    None => 0,
                    Some(Why::Short) => 1,
                    Some(Why::Large) => 2,
                },
                Relaxed,
            );
            if want.is_some() {
                soft::start();
            }
        }
        Mode::Off => {}
    }
}

/// Once a frame (the frame's end, any thread): wakes `soft`'s thread and
/// says the line every 600 frames.
pub(crate) fn frame(frame: u64) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    if mode == Mode::Soft && WANT.load(Relaxed) != 0 {
        soft::wake();
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static SET_AT_LINE: AtomicU64 = AtomicU64::new(0);
    let next = NEXT.load(Relaxed);
    if next == 0 {
        NEXT.store(frame + EVERY, Relaxed);
        SET_AT_LINE.store(working_set(), Relaxed);
        return;
    }
    if frame < next || NEXT.compare_exchange(next, frame + EVERY, Relaxed, Relaxed).is_err() {
        return;
    }
    let set = working_set();
    let before = SET_AT_LINE.swap(set, Relaxed);
    let taken: [u64; CLASSES] = std::array::from_fn(|k| TAKEN[k].swap(0, Relaxed));
    let classes = CLASS_NAMES.iter().zip(taken).map(|(n, b)| format!("{n} {}", b / MIB)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        target: "victory_gpu::memory",
        "RAM trim (VICTORY_RAM_TRIM={}), frame {frame}: working set {} -> {} MB over 600 frames, {} MB free; taken out MB: {classes}, \
         whole-process {} ({} hand-backs); came back {} MB; {} ms spent; held for pipelines {} times",
        if mode == Mode::Whole { "whole" } else { "soft" },
        before / MIB,
        set / MIB,
        crate::residency::physical_free() / MIB,
        WHOLE[1].swap(0, Relaxed) / MIB,
        WHOLE[0].swap(0, Relaxed),
        BACK.swap(0, Relaxed) / MIB,
        SPENT_US.swap(0, Relaxed) / 1000,
        GATED.swap(0, Relaxed),
    );
}

/// `whole`: Neo's hand-back (see the module's notes).
mod whole {
    use super::*;

    static RUNNING: AtomicBool = AtomicBool::new(false);
    /// When the last one ended (coarse ms; 0: none yet), and what it gave back.
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    pub(super) fn look(lines: Lines, free: u64, quiet_ms: u64, busy: bool, now: u64) {
        let last = LAST[0].load(Relaxed);
        let since = (last != 0).then(|| now.saturating_sub(last));
        // The working set is asked only when the PC is not short.
        let set = if free < lines.short { 0 } else { working_set() };
        let Some(why) = decide_whole(lines, free, set, quiet_ms, busy, since, LAST[1].load(Relaxed)) else {
            if busy && (free < lines.short || set >= lines.large) {
                GATED.fetch_add(1, Relaxed);
            }
            return;
        };
        if RUNNING.swap(true, Relaxed) {
            return;
        }
        let spawned = std::thread::Builder::new().name("victory-ram-trim".into()).spawn(move || {
            use crate::memcalls::ps::K32EmptyWorkingSet;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let (before, began) = (working_set(), std::time::Instant::now());
            // SAFETY: our own process; the call takes pages out of its
            // working set and changes nothing they hold.
            let ok = unsafe { K32EmptyWorkingSet(GetCurrentProcess()) } != 0;
            let took = began.elapsed();
            let after = working_set();
            let now_free = crate::residency::physical_free();
            WHOLE[0].fetch_add(1, Relaxed);
            WHOLE[1].fetch_add(before.saturating_sub(after), Relaxed);
            SPENT_US.fetch_add(took.as_micros() as u64, Relaxed);
            tracing::warn!(
                target: "victory_gpu::memory",
                "RAM trim (VICTORY_RAM_TRIM=whole): {}: the whole working set emptied in {} ms: {} -> {} MB, {} MB free now{}",
                match why {
                    Why::Short => format!("{} MB free, under {} MB", free / MIB, lines.short / MIB),
                    Why::Large => format!("{} MB held, over {} MB", set / MIB, lines.large / MIB),
                },
                took.as_millis(),
                before / MIB,
                after / MIB,
                now_free / MIB,
                if ok { "" } else { "; Windows refused" }
            );
            LAST[1].store(now_free.saturating_sub(free), Relaxed);
            LAST[0].store(crate::host::coarse_ms().max(1), Relaxed);
            RUNNING.store(false, Relaxed);
        });
        if spawned.is_err() {
            RUNNING.store(false, Relaxed);
        }
    }
}

/// Takes the takeable pages of `[at, at + len)` out of the working set, a
/// `QueryWorkingSetEx` of up to 1,024 pages at a time. Returns the bytes
/// found resident and taken. `info`: a buffer kept between calls.
pub(crate) fn take_range(at: usize, len: usize, info: &mut Vec<crate::memcalls::ps::PSAPI_WORKING_SET_EX_INFORMATION>) -> u64 {
    use crate::memcalls::sys::VirtualUnlock;
    use crate::memcalls::ps::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let first = at / PAGE;
    let last = (at + len).div_ceil(PAGE);
    let mut taken = 0u64;
    let mut page = first;
    let mut flags: Vec<usize> = Vec::with_capacity(1024);
    while page < last {
        let n = (last - page).min(1024);
        info.clear();
        info.extend((0..n).map(|i| crate::memcalls::ps::PSAPI_WORKING_SET_EX_INFORMATION {
            VirtualAddress: ((page + i) * PAGE) as *mut _,
            ..Default::default()
        }));
        // SAFETY: a sized buffer of the structures the query fills, our own
        // process; it reads nothing of the pages.
        let asked = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), (n * size_of_val(&info[0])) as u32) } != 0;
        if asked {
            flags.clear();
            // SAFETY: the union's plain-integer view.
            flags.extend(info.iter().map(|e| unsafe { e.VirtualAttributes.Flags }));
            for (p, count) in runs(&flags) {
                // SAFETY: `VirtualUnlock` of pages that are not locked fails
                // (ERROR_NOT_LOCKED) and takes them out of the working set,
                // the documented way to do so; their contents stay. Locked
                // pages are not in a run. An address freed meanwhile only
                // makes the call fail.
                unsafe { VirtualUnlock(((page + p) * PAGE) as *const _, count * PAGE) };
                taken += (count * PAGE) as u64;
            }
        }
        page += n;
    }
    taken
}

/// `soft`'s thread and its list of ranges.
mod soft {
    use super::*;

    struct Wake {
        frames: Mutex<u64>,
        moved: Condvar,
    }
    static WAKE: Wake = Wake { frames: Mutex::new(0), moved: Condvar::new() };
    static STARTED: std::sync::Once = std::sync::Once::new();

    pub(super) fn start() {
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new().name("victory-ram-trim".into()).spawn(run);
        });
    }

    pub(super) fn wake() {
        if let Ok(mut n) = WAKE.frames.try_lock() {
            *n += 1;
            WAKE.moved.notify_one();
        }
    }

    fn slice_bytes() -> u64 {
        static SLICE: OnceLock<u64> = OnceLock::new();
        *SLICE.get_or_init(|| {
            std::env::var("VICTORY_RAM_TRIM_SLICE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4).clamp(1, 64) * MIB
        })
    }
    const SLICE_TIME: std::time::Duration = std::time::Duration::from_millis(2);
    /// A list is made again after this long, or when it is gone through.
    const LIST_MS: u64 = 60_000;
    /// Title pages idle this many frames are cold; at most this many 64 KiB
    /// pages of them in one list (4 GiB).
    const TITLE_IDLE: u32 = 3_600;
    const TITLE_MOST: usize = 65_536;
    const MAPPED_SMALLEST: usize = 1 << 20;

    #[derive(Clone, Copy)]
    struct Range {
        at: usize,
        len: usize,
        class: Class,
        /// Where the next piece starts.
        done: usize,
        /// Resident bytes found (and taken) in this range this round.
        found: u64,
    }

    #[derive(Default, Clone, Copy)]
    struct Past {
        /// What was taken of the range the last round it was gone through.
        taken: u64,
        /// Rounds left to leave it alone, and the rounds of the last time.
        skip: u32,
        skipped: u32,
    }

    struct State {
        list: Vec<Range>,
        at: usize,
        made_at: u64,
        past: std::collections::HashMap<(usize, u8), Past>,
        title_from: usize,
        info: Vec<crate::memcalls::ps::PSAPI_WORKING_SET_EX_INFORMATION>,
    }

    fn run() {
        let mut state = State {
            list: Vec::new(),
            at: 0,
            made_at: 0,
            past: std::collections::HashMap::new(),
            title_from: 0,
            info: Vec::with_capacity(1024),
        };
        let mut seen = 0u64;
        loop {
            {
                let frames = WAKE.frames.lock().unwrap_or_else(|e| e.into_inner());
                let (frames, _) = WAKE
                    .moved
                    .wait_timeout_while(frames, std::time::Duration::from_secs(1), |n| *n == seen)
                    .unwrap_or_else(|e| e.into_inner());
                if *frames == seen {
                    continue;
                }
                seen = *frames;
            }
            let why = match WANT.load(Relaxed) {
                1 => Why::Short,
                2 => Why::Large,
                _ => continue,
            };
            let (quiet_ms, busy) = (QUIET_MS.load(Relaxed), BUSY.load(Relaxed));
            // (The driver's cache files need more: [`class_open`].)
            if !gate_open(why, quiet_ms, busy) {
                GATED.fetch_add(1, Relaxed);
                continue;
            }
            let began = std::time::Instant::now();
            slice(&mut state, why, quiet_ms, busy);
            SPENT_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
    }

    fn slice(state: &mut State, why: Why, quiet_ms: u64, busy: bool) {
        let began = std::time::Instant::now();
        let now = crate::host::coarse_ms();
        if state.at >= state.list.len() || now.saturating_sub(state.made_at) >= LIST_MS {
            close_round(state);
            make_list(state);
            state.made_at = now;
            // The list's walk is this frame's work.
            return;
        }
        let made = MADE_SEEN.load(Relaxed);
        let budget = slice_bytes();
        let mut taken = 0u64;
        while state.at < state.list.len() && taken < budget && began.elapsed() < SLICE_TIME {
            // A pipeline made or waiting since the sweep looked: stop at once.
            if crate::pipeline::made_so_far() != made || crate::pipeline::making() > 0 {
                GATED.fetch_add(1, Relaxed);
                return;
            }
            let range = &mut state.list[state.at];
            let key = (range.at, range.class as u8);
            if !class_open(range.class, why, quiet_ms, busy) || state.past.get(&key).is_some_and(|p| p.skip > 0) {
                state.at += 1;
                continue;
            }
            let mut piece = (range.len - range.done).min(4 << 20);
            if range.class == Class::Title {
                // Within one region of the title's, and none guarded or
                // without access: those are stepped over.
                match title_region(range.at + range.done) {
                    (true, left) => piece = piece.min(left),
                    (false, left) => {
                        range.done = (range.done + left.max(PAGE)).min(range.len);
                        piece = 0;
                    }
                }
            }
            if piece > 0 {
                let got = take_range(range.at + range.done, piece, &mut state.info);
                range.done += piece;
                range.found += got;
                taken += got;
                TAKEN[range.class as usize].fetch_add(got, Relaxed);
            }
            if range.done >= range.len {
                state.at += 1;
            }
        }
    }

    /// Whether the title's memory at `at` may be taken: committed, not
    /// guarded, not without access (a protection of ours or the title's);
    /// and the bytes from `at` to the end of its region.
    fn title_region(at: usize) -> (bool, usize) {
        use crate::memcalls::sys::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
        // SAFETY: a question about our own address space.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return (false, PAGE);
        }
        let left = (info.BaseAddress as usize + info.RegionSize).saturating_sub(at).max(PAGE);
        let ok = info.State == MEM_COMMIT && info.Protect & PAGE_GUARD == 0 && info.Protect & 0xff != PAGE_NOACCESS;
        (ok, left)
    }

    /// The end of a round: what came back of each range gone through is
    /// what it had in memory again, of what was taken last round.
    fn close_round(state: &mut State) {
        let mut seen = std::collections::HashSet::new();
        for range in &state.list {
            let key = (range.at, range.class as u8);
            seen.insert(key);
            let past = state.past.entry(key).or_default();
            if past.skip > 0 {
                past.skip -= 1;
                continue;
            }
            if range.done < range.len {
                continue;
            }
            // `found` this round is what was in memory again, of `taken` last
            // round (the first round: nothing known yet).
            if past.taken > 0 {
                BACK.fetch_add(range.found.min(past.taken), Relaxed);
                let skip = backoff(range.found, past.taken, past.skipped);
                past.skip = skip;
                if skip > 0 {
                    past.skipped = skip;
                }
            }
            past.taken = range.found;
        }
        state.past.retain(|k, _| seen.contains(k));
    }

    /// A new list: the walk of host addresses for mapped files, our idle
    /// mirrors, and idle title pages from the page map.
    fn make_list(state: &mut State) {
        use crate::memcalls::sys::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
        use crate::memcalls::ps::K32GetMappedFileNameW;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut list: Vec<Range> = Vec::new();
        let range = |at: usize, len: usize, class: Class| Range { at, len, class, done: 0, found: 0 };
        let mut names: std::collections::HashMap<usize, Option<bool>> = std::collections::HashMap::new();
        let mut at = HOST;
        let mut asked = 0u32;
        // SAFETY (the loop): questions about our own address space.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        while unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0 {
            let (base, size) = (info.BaseAddress as usize, info.RegionSize);
            if info.State == MEM_COMMIT && info.Type == MEM_MAPPED {
                // Whether the file is a driver cache (`Some(true)`), another
                // file (`Some(false)`), or no file (the page file's).
                let kind = *names.entry(info.AllocationBase as usize).or_insert_with(|| {
                    let mut name = [0u16; 520];
                    // SAFETY: our own process and a sized buffer.
                    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), base as *const _, name.as_mut_ptr(), name.len() as u32) } as usize;
                    (n > 0).then(|| is_driver_cache(&String::from_utf16_lossy(&name[..n.min(name.len())])))
                });
                match kind {
                    Some(true) => list.push(range(base, size, Class::DriverCache)),
                    Some(false) if size >= MAPPED_SMALLEST && read_only_view(info.Protect) => list.push(range(base, size, Class::MappedFile)),
                    _ => {}
                }
            }
            let Some(next) = base.checked_add(size.max(PAGE)) else { break };
            at = next;
            asked += 1;
            // Each question takes the address space's lock on its own; a
            // pause now and then lets the submitting thread's calls in.
            if asked.is_multiple_of(64) {
                std::thread::yield_now();
            }
        }
        let mut mirrors = Vec::new();
        crate::shadow::idle_cpu_mirrors(30_000, 600, &mut mirrors);
        list.extend(mirrors.into_iter().map(|(at, len)| range(at, len, Class::Own)));
        if crate::pagemap::on() {
            let (runs, next) = crate::pagemap::idle_runs(state.title_from, crate::frame::current(), TITLE_IDLE, TITLE_MOST);
            state.title_from = next;
            list.extend(runs.into_iter().map(|(at, len)| range(at as usize, len as usize, Class::Title)));
        }
        list.sort_by_key(|r| (r.class as u8, r.at));
        state.list = list;
        state.at = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_is_named() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::Off);
        assert_eq!(mode_of(Some(" Whole ")), Mode::Whole);
        assert_eq!(mode_of(Some("soft")), Mode::Soft);
    }

    #[test]
    fn the_lines_follow_the_pcs_memory() {
        assert_eq!(lines(32 * GIB, None, None), Lines { short: 32 * GIB / 10, large: 32 * GIB / 5 * 2 });
        assert_eq!(lines(16 * GIB, None, None), Lines { short: 3 * GIB, large: 16 * GIB / 5 * 2 });
        assert_eq!(lines(8 * GIB, None, None), Lines { short: 3 * GIB, large: 6 * GIB });
        assert_eq!(lines(128 * GIB, None, None), Lines { short: 8 * GIB, large: 20 * GIB });
        assert_eq!(lines(64 * GIB, Some(5000), Some(12000)), Lines { short: 5000 * MIB, large: 12000 * MIB });
    }

    #[test]
    fn whole_hands_back_at_the_lines_with_its_rests() {
        let l = lines(32 * GIB, None, None);
        let quiet = 120_000;
        // Neither line: nothing.
        assert_eq!(decide_whole(l, 8 * GIB, 10 * GIB, quiet, false, None, 0), None);
        // Short of memory, and over the size.
        assert_eq!(decide_whole(l, 2 * GIB, 10 * GIB, quiet, false, None, 0), Some(Why::Short));
        assert_eq!(decide_whole(l, 8 * GIB, 13 * GIB, quiet, false, None, 0), Some(Why::Large));
        // Short again 30 s after one that gave back much; not after one that gave back little.
        assert_eq!(decide_whole(l, 2 * GIB, 0, quiet, false, Some(30_000), 4 * GIB), Some(Why::Short));
        assert_eq!(decide_whole(l, 2 * GIB, 0, quiet, false, Some(29_999), 4 * GIB), None);
        assert_eq!(decide_whole(l, 2 * GIB, 0, quiet, false, Some(119_999), 100 * MIB), None);
        assert_eq!(decide_whole(l, 2 * GIB, 0, quiet, false, Some(120_000), 100 * MIB), Some(Why::Short));
        // For the size: at most every 2 minutes, whatever it gave back.
        assert_eq!(decide_whole(l, 8 * GIB, 13 * GIB, quiet, false, Some(60_000), 4 * GIB), None);
        assert_eq!(decide_whole(l, 8 * GIB, 13 * GIB, quiet, false, Some(120_000), 4 * GIB), Some(Why::Large));
        assert_eq!(rest(511 * MIB), 120_000);
        assert_eq!(rest(512 * MIB), 30_000);
    }

    #[test]
    fn nothing_while_pipelines_are_made() {
        let l = lines(32 * GIB, None, None);
        // Busy: never, however short (Neo trimmed under a third of the line; not here).
        assert_eq!(decide_whole(l, 100 * MIB, 0, 600_000, true, None, 0), None);
        // Short: after 10 s quiet; the size: after a minute.
        assert_eq!(decide_whole(l, 2 * GIB, 0, 9_999, false, None, 0), None);
        assert_eq!(decide_whole(l, 2 * GIB, 0, 10_000, false, None, 0), Some(Why::Short));
        assert_eq!(decide_whole(l, 8 * GIB, 13 * GIB, 59_999, false, None, 0), None);
        assert_eq!(decide_whole(l, 8 * GIB, 13 * GIB, 60_000, false, None, 0), Some(Why::Large));
        // The driver's cache files: a minute, whatever the reason; the rest by the gate.
        assert!(!class_open(Class::DriverCache, Why::Short, 59_999, false));
        assert!(class_open(Class::DriverCache, Why::Short, 60_000, false));
        assert!(!class_open(Class::DriverCache, Why::Large, 600_000, true));
        assert!(class_open(Class::MappedFile, Why::Short, 10_000, false));
        assert!(!class_open(Class::Own, Why::Large, 10_000, false));
        assert!(!class_open(Class::Title, Why::Short, 600_000, true));
    }

    #[test]
    fn soft_goes_on_past_the_line_it_started_at() {
        let l = lines(32 * GIB, None, None);
        assert_eq!(soft_wanted(l, l.short - 1, 0, false), Some(Why::Short));
        assert_eq!(soft_wanted(l, l.short, 0, false), None);
        // Once on: until a gigabyte over the short line.
        assert_eq!(soft_wanted(l, l.short + GIB - 1, 0, true), Some(Why::Short));
        assert_eq!(soft_wanted(l, l.short + GIB, 0, true), None);
        // And an eighth under the large line.
        assert_eq!(soft_wanted(l, 16 * GIB, l.large, false), Some(Why::Large));
        assert_eq!(soft_wanted(l, 16 * GIB, l.large - 1, false), None);
        assert_eq!(soft_wanted(l, 16 * GIB, l.large - 1, true), Some(Why::Large));
        assert_eq!(soft_wanted(l, 16 * GIB, l.large - l.large / 8 - 1, true), None);
    }

    #[test]
    fn a_range_that_comes_back_is_left_alone_longer() {
        // Nothing known, or little back: none.
        assert_eq!(backoff(0, 0, 0), 0);
        assert_eq!(backoff(100, 400, 0), 0);
        // More than a quarter back: 1, 2, 4 ... 16 rounds.
        assert_eq!(backoff(101, 400, 0), 1);
        assert_eq!(backoff(400, 400, 1), 2);
        assert_eq!(backoff(400, 400, 8), 16);
        assert_eq!(backoff(400, 400, 16), 16);
        // Cold again: back to none.
        assert_eq!(backoff(0, 400, 16), 0);
    }

    #[test]
    fn driver_caches_and_read_only_views_are_told_apart() {
        use crate::memcalls::sys::{PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY};
        assert!(is_driver_cache(r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\0002a9ddd953f4b6.nvph"));
        assert!(is_driver_cache("33CBA9DDD953F4B6.NVPH"));
        assert!(is_driver_cache(r"\Device\HarddiskVolume3\Users\x\AppData\Local\AMD\DxcCache\abc.parc"));
        assert!(is_driver_cache(r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\x\y.idx"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\cache\host-pipelines.bin"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\a.nvph\shaders.rpf"));
        assert!(!is_driver_cache(".nvph"));
        assert!(!is_driver_cache(""));
        assert!(read_only_view(PAGE_READONLY) && read_only_view(PAGE_EXECUTE_READ));
        assert!(!read_only_view(PAGE_READWRITE) && !read_only_view(PAGE_WRITECOPY) && !read_only_view(PAGE_READONLY | PAGE_GUARD));
    }

    #[test]
    fn only_resident_unlocked_small_pages_are_taken() {
        let (valid, locked, large) = (1usize, 1usize << 22, 1usize << 23);
        assert!(takeable(valid) && takeable(valid | 0x1f0));
        assert!(!takeable(0) && !takeable(valid | locked) && !takeable(valid | large));
        assert_eq!(runs(&[valid, valid, 0, valid | locked, valid, valid, valid | large]), vec![(0, 2), (4, 2)]);
        assert_eq!(runs(&[]), vec![]);
    }

    /// What the kernel does with pages taken out this way: contents and
    /// write watching stay, locked pages are not taken.
    #[test]
    fn taking_pages_out_keeps_contents_write_watch_and_locks() {
        use crate::memcalls::sys::{
            GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualLock, VirtualUnlock,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let len = 64 * PAGE;
        let mut info = Vec::new();
        // SAFETY: memory of our own, used only here.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>();
            assert!(!at.is_null());
            for i in 0..len {
                *at.add(i) = (i * 7) as u8;
            }
            // Page 3 locked: left in.
            assert!(VirtualLock(at.add(3 * PAGE).cast(), PAGE) != 0);
            let taken = take_range(at as usize, len, &mut info);
            assert!(taken > 0 && taken <= (len - PAGE) as u64, "{taken}");
            assert!(VirtualUnlock(at.add(3 * PAGE).cast(), PAGE) != 0, "the locked page stayed locked");
            // Every page written still reported by write watching.
            let mut found = vec![std::ptr::null_mut(); 64];
            let (mut count, mut granularity) = (found.len(), 0u32);
            assert_eq!(GetWriteWatch(0, at.cast(), len, found.as_mut_ptr(), &mut count, &mut granularity), 0);
            assert_eq!(count, 64, "write watching kept every written page");
            for i in 0..len {
                assert_eq!(*at.add(i), (i * 7) as u8);
            }
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }
}
