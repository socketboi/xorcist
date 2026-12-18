//! The lock-holder meter (`XORCIST_MEM_CALLS=1`; off by default): every
//! memory-management call this process makes of Windows, the title's (as
//! `xorcist-hle` carries them out) and the layer's own, timed with the
//! performance counter, per call site.
//!
//! Why: while the title streams the city in and out, the submitting thread's
//! `GetWriteWatch` calls wait (they are on the processor 8% of their time),
//! a few a frame for more than a millisecond: something holds the process's
//! address-space or working-set lock. The meter says what was running.
//!
//! How: the call sites do not name the Windows functions themselves but the
//! ones of [`sys`] (all of `windows_sys::Win32::System::Memory`, with the
//! memory-management calls wrapped) and [`ps`] (`ProcessStatus`, the working
//! set calls wrapped); the few others go through [`metered`]. Each wrapper is
//! `#[track_caller]`: the site is the caller's file and line, with no name to
//! keep. Off, a wrapper costs one load of a flag.
//!
//! What is said, every 600 frames (from the frame-rate line):
//! - `mem calls, over N frames: <site> <api>: ...` a line per site, the
//!   largest total first: calls, ms and MB a frame, the longest call, and
//!   how many fell in each of <10 us, 10-50, 50-200, 0.2-1 ms, >1 ms;
//! - `mem calls, over N frames, all: ...` the sums, the bytes newly
//!   committed or mapped (what the first touches will fault in), the page
//!   faults the process took, and the write-watch asks over 1 ms;
//! - `mem calls, long write-watch asks overlapped by: ...` for those asks:
//!   which other calls (site, API) were running at the same time, in how
//!   many of them, and for how long; `began first` counts the ones that
//!   started before the ask did (they had the lock first).
//! - And for the first [`LONG_SAID`] such asks of each 600 frames a line of
//!   its own: `mem calls: write-watch ask at <site> took X ms ...` with the
//!   calls (site, thread) running during it.
//!
//! Every thread that calls has a lane ([`Lanes`]): the call it is in now
//! (start, site) and its last [`RECENT`] calls of 20 us or more, each with a
//! sequence number so a reader on another thread sees a whole record or
//! none. A long ask reads all lanes once it returns.

use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, fence};

/// Whether the meter runs (`XORCIST_MEM_CALLS=1`).
#[inline]
pub fn on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // "Off" is only settled 30 s into the process: the play mode
            // puts its switches into the environment after the first
            // memory calls, and a meter that settled before that never ran.
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = std::env::var_os("XORCIST_MEM_CALLS").is_some_and(|v| v == "1");
            if !on {
                if START.get_or_init(std::time::Instant::now).elapsed().as_secs() >= 30 {
                    ON.store(1, Relaxed);
                }
                return false;
            }
            if ON.swap(2, Relaxed) == 0 {
                tracing::info!(
                    "mem calls: every memory-management call is timed per call site, a report every 600 frames, and the write-watch asks over 1 ms are matched with what ran (XORCIST_MEM_CALLS=1)"
                );
            }
            on
        }
    }
}

/// The memory-management calls metered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Api {
    VirtualAlloc = 0,
    VirtualAlloc2,
    VirtualFree,
    VirtualProtect,
    VirtualQuery,
    VirtualQueryEx,
    VirtualLock,
    VirtualUnlock,
    MapViewOfFile,
    MapViewOfFileEx,
    MapViewOfFile3,
    UnmapViewOfFile,
    UnmapViewOfFile2,
    UnmapViewOfFileEx,
    CreateFileMapping,
    DiscardVirtualMemory,
    OfferVirtualMemory,
    ReclaimVirtualMemory,
    PrefetchVirtualMemory,
    FlushViewOfFile,
    SetWorkingSetSize,
    GetWriteWatch,
    ResetWriteWatch,
    EmptyWorkingSet,
    QueryWorkingSetEx,
    ReadProcessMemory,
    WriteProcessMemory,
    NtWriteVirtualMemory,
    /// A D3D12 heap or CPU-visible buffer made (the driver maps it into the
    /// process: the same locks).
    D3d12Made,
}

const APIS: usize = Api::D3d12Made as usize + 1;

impl Api {
    pub fn name(self) -> &'static str {
        NAMES[self as usize]
    }

    fn from(n: u8) -> Api {
        ALL[(n as usize).min(APIS - 1)]
    }
}

const ALL: [Api; APIS] = [
    Api::VirtualAlloc,
    Api::VirtualAlloc2,
    Api::VirtualFree,
    Api::VirtualProtect,
    Api::VirtualQuery,
    Api::VirtualQueryEx,
    Api::VirtualLock,
    Api::VirtualUnlock,
    Api::MapViewOfFile,
    Api::MapViewOfFileEx,
    Api::MapViewOfFile3,
    Api::UnmapViewOfFile,
    Api::UnmapViewOfFile2,
    Api::UnmapViewOfFileEx,
    Api::CreateFileMapping,
    Api::DiscardVirtualMemory,
    Api::OfferVirtualMemory,
    Api::ReclaimVirtualMemory,
    Api::PrefetchVirtualMemory,
    Api::FlushViewOfFile,
    Api::SetWorkingSetSize,
    Api::GetWriteWatch,
    Api::ResetWriteWatch,
    Api::EmptyWorkingSet,
    Api::QueryWorkingSetEx,
    Api::ReadProcessMemory,
    Api::WriteProcessMemory,
    Api::NtWriteVirtualMemory,
    Api::D3d12Made,
];

const NAMES: [&str; APIS] = [
    "VirtualAlloc",
    "VirtualAlloc2",
    "VirtualFree",
    "VirtualProtect",
    "VirtualQuery",
    "VirtualQueryEx",
    "VirtualLock",
    "VirtualUnlock",
    "MapViewOfFile",
    "MapViewOfFileEx",
    "MapViewOfFile3",
    "UnmapViewOfFile",
    "UnmapViewOfFile2",
    "UnmapViewOfFileEx",
    "CreateFileMapping",
    "DiscardVirtualMemory",
    "OfferVirtualMemory",
    "ReclaimVirtualMemory",
    "PrefetchVirtualMemory",
    "FlushViewOfFile",
    "SetProcessWorkingSetSize",
    "GetWriteWatch",
    "ResetWriteWatch",
    "EmptyWorkingSet",
    "QueryWorkingSetEx",
    "ReadProcessMemory",
    "WriteProcessMemory",
    "NtWriteVirtualMemory",
    "D3D12 heap or mapped buffer made",
];

/// The histogram's buckets: under 10 us, 10-50, 50-200, 200 us-1 ms, over.
pub const BUCKETS: usize = 5;

/// The bucket of a call of `ns`.
pub fn bucket(ns: u64) -> usize {
    match ns {
        0..10_000 => 0,
        10_000..50_000 => 1,
        50_000..200_000 => 2,
        200_000..1_000_000 => 3,
        _ => 4,
    }
}

/// A write-watch ask this long is matched with what else ran.
pub const LONG_NS: u64 = 1_000_000;

/// What is counted of one call site (or, in [`BLAME`], of one site's calls
/// that ran during long asks).
pub struct Site {
    /// The site's `Location` address; 0: free.
    key: AtomicUsize,
    api: AtomicU8,
    count: AtomicU64,
    ns: AtomicU64,
    longest: AtomicU64,
    bytes: AtomicU64,
    /// Bytes newly committed or mapped.
    fresh: AtomicU64,
    /// [`BLAME`]: of the asks it ran during, those it began before.
    first: AtomicU64,
    hist: [AtomicU64; BUCKETS],
}

impl Site {
    const fn new() -> Site {
        Site {
            key: AtomicUsize::new(0),
            api: AtomicU8::new(0),
            count: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            longest: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            fresh: AtomicU64::new(0),
            first: AtomicU64::new(0),
            hist: [const { AtomicU64::new(0) }; BUCKETS],
        }
    }
}

/// What a report says of a site, taken out of its counters.
#[derive(Clone, Debug, PartialEq)]
pub struct Taken {
    pub key: usize,
    pub api: Api,
    pub count: u64,
    pub ns: u64,
    pub longest: u64,
    pub bytes: u64,
    pub fresh: u64,
    pub first: u64,
    pub hist: [u64; BUCKETS],
}

/// Sites by key, open addressing; a key once placed stays (a site is code).
pub struct Table<const N: usize> {
    sites: [Site; N],
}

impl<const N: usize> Table<N> {
    pub const fn new() -> Self {
        Table { sites: [const { Site::new() }; N] }
    }

    /// The site of `key`, placed if new; `None` when the table is full.
    fn site(&self, key: usize, api: Api) -> Option<&Site> {
        let start = ((key >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) % N;
        for i in 0..N {
            let site = &self.sites[(start + i) % N];
            let at = site.key.load(Acquire);
            if at == key {
                return Some(site);
            }
            if at == 0 {
                match site.key.compare_exchange(0, key, AcqRel, Acquire) {
                    Ok(_) => {
                        site.api.store(api as u8, Relaxed);
                        return Some(site);
                    }
                    Err(now) if now == key => return Some(site),
                    Err(_) => {}
                }
            }
        }
        None
    }

    /// Counts a call of `ns` at `key`.
    pub fn add(&self, key: usize, api: Api, ns: u64, bytes: u64, fresh: u64) {
        let Some(site) = self.site(key, api) else { return };
        site.count.fetch_add(1, Relaxed);
        site.ns.fetch_add(ns, Relaxed);
        site.longest.fetch_max(ns, Relaxed);
        site.bytes.fetch_add(bytes, Relaxed);
        site.fresh.fetch_add(fresh, Relaxed);
        site.hist[bucket(ns)].fetch_add(1, Relaxed);
    }

    /// Counts that `key`'s call ran `ns` of a long ask (`first`: it began
    /// before the ask), the ask's longest overlap in `longest`.
    pub fn blame(&self, key: usize, api: Api, ns: u64, first: bool) {
        let Some(site) = self.site(key, api) else { return };
        site.count.fetch_add(1, Relaxed);
        site.ns.fetch_add(ns, Relaxed);
        site.longest.fetch_max(ns, Relaxed);
        site.first.fetch_add(u64::from(first), Relaxed);
        site.hist[bucket(ns)].fetch_add(1, Relaxed);
    }

    /// The sites with calls since the last take, their counters cleared;
    /// the largest total first.
    pub fn take(&self) -> Vec<Taken> {
        let mut all: Vec<Taken> = self
            .sites
            .iter()
            .filter(|s| s.key.load(Acquire) != 0 && s.count.load(Relaxed) != 0)
            .map(|s| Taken {
                key: s.key.load(Relaxed),
                api: Api::from(s.api.load(Relaxed)),
                count: s.count.swap(0, Relaxed),
                ns: s.ns.swap(0, Relaxed),
                longest: s.longest.swap(0, Relaxed),
                bytes: s.bytes.swap(0, Relaxed),
                fresh: s.fresh.swap(0, Relaxed),
                first: s.first.swap(0, Relaxed),
                hist: std::array::from_fn(|i| s.hist[i].swap(0, Relaxed)),
            })
            .collect();
        all.sort_by(|a, b| b.ns.cmp(&a.ns).then(b.count.cmp(&a.count)));
        all
    }
}

impl<const N: usize> Default for Table<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// One call in a lane: its site, API, bytes, start and end (in performance
/// counter ticks; end 0 while it runs, start 0: none).
pub struct Call {
    seq: AtomicU32,
    key: AtomicUsize,
    api: AtomicU8,
    bytes: AtomicU64,
    start: AtomicU64,
    end: AtomicU64,
}

/// A [`Call`] as read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub key: usize,
    pub api: Api,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
}

impl Call {
    const fn new() -> Call {
        Call {
            seq: AtomicU32::new(0),
            key: AtomicUsize::new(0),
            api: AtomicU8::new(0),
            bytes: AtomicU64::new(0),
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
        }
    }

    /// Writes it (one writer: the lane's thread).
    fn write(&self, seen: Seen) {
        self.seq.fetch_add(1, Relaxed);
        fence(Release);
        self.key.store(seen.key, Relaxed);
        self.api.store(seen.api as u8, Relaxed);
        self.bytes.store(seen.bytes, Relaxed);
        self.start.store(seen.start, Relaxed);
        self.end.store(seen.end, Relaxed);
        self.seq.fetch_add(1, Release);
    }

    /// Sets the end of the call written last.
    fn ended(&self, end: u64) {
        self.seq.fetch_add(1, Relaxed);
        fence(Release);
        self.end.store(end, Relaxed);
        self.seq.fetch_add(1, Release);
    }

    /// Reads it whole, or `None` (being written, or none).
    fn read(&self) -> Option<Seen> {
        let before = self.seq.load(Acquire);
        if before & 1 != 0 {
            return None;
        }
        let seen = Seen {
            key: self.key.load(Relaxed),
            api: Api::from(self.api.load(Relaxed)),
            bytes: self.bytes.load(Relaxed),
            start: self.start.load(Relaxed),
            end: self.end.load(Relaxed),
        };
        fence(Acquire);
        (self.seq.load(Relaxed) == before && seen.start != 0).then_some(seen)
    }
}

/// The calls of the last [`RECENT`] kept of a thread.
pub const RECENT: usize = 8;

/// A call shorter than this is not kept among a lane's recent ones (it held
/// no lock for long).
pub const RECENT_NS: u64 = 20_000;

/// A thread's calls: the one it is in, its recent ones.
pub struct Lane {
    used: AtomicBool,
    thread: AtomicU32,
    now: Call,
    recent: [Call; RECENT],
    next: AtomicUsize,
}

impl Lane {
    const fn new() -> Lane {
        Lane {
            used: AtomicBool::new(false),
            thread: AtomicU32::new(0),
            now: Call::new(),
            recent: [const { Call::new() }; RECENT],
            next: AtomicUsize::new(0),
        }
    }
}

/// A call that ran while a long ask did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overlap {
    pub key: usize,
    pub api: Api,
    pub thread: u32,
    pub bytes: u64,
    /// Ticks it ran during the ask.
    pub ticks: u64,
    /// It began before the ask.
    pub first: bool,
    /// It still ran when the ask returned.
    pub running: bool,
    /// Ticks it began before the ask (0 if after).
    pub ahead: u64,
}

/// The lanes of all threads that call.
pub struct Lanes<const N: usize> {
    lanes: [Lane; N],
}

impl<const N: usize> Lanes<N> {
    pub const fn new() -> Self {
        Lanes { lanes: [const { Lane::new() }; N] }
    }

    /// A free lane for thread `thread`, or `None` if all are taken.
    pub fn take(&self, thread: u32) -> Option<usize> {
        let i = self.lanes.iter().position(|l| l.used.compare_exchange(false, true, Acquire, Relaxed).is_ok())?;
        let lane = &self.lanes[i];
        lane.thread.store(thread, Relaxed);
        lane.now.write(Seen { key: 0, api: Api::VirtualAlloc, bytes: 0, start: 0, end: 0 });
        for c in &lane.recent {
            c.write(Seen { key: 0, api: Api::VirtualAlloc, bytes: 0, start: 0, end: 0 });
        }
        Some(i)
    }

    /// Lane `i` is free again (its thread ended).
    pub fn give_back(&self, i: usize) {
        self.lanes[i].used.store(false, Release);
    }

    /// Lane `i`'s thread begins a call.
    pub fn begin(&self, i: usize, key: usize, api: Api, bytes: u64, start: u64) {
        self.lanes[i].now.write(Seen { key, api, bytes, start, end: 0 });
    }

    /// Lane `i`'s thread's call ends; kept among the recent ones if at least
    /// `keep` ticks long.
    pub fn end(&self, i: usize, end: u64, keep: u64) {
        let lane = &self.lanes[i];
        let Some(mut call) = lane.now.read() else { return };
        lane.now.ended(end);
        if end.saturating_sub(call.start) >= keep {
            call.end = end;
            let n = lane.next.fetch_add(1, Relaxed);
            lane.recent[n % RECENT].write(call);
        }
    }

    /// The calls of other lanes than `own` that ran in `[start, end)`.
    pub fn during(&self, own: Option<usize>, start: u64, end: u64) -> Vec<Overlap> {
        let mut out = Vec::new();
        for (i, lane) in self.lanes.iter().enumerate() {
            if Some(i) == own || !lane.used.load(Acquire) {
                continue;
            }
            let thread = lane.thread.load(Relaxed);
            let mut seen: Vec<Seen> = lane.recent.iter().filter_map(Call::read).collect();
            if let Some(now) = lane.now.read() {
                // (Ended: it is among the recent ones, if it was long.)
                if now.end == 0 {
                    seen.push(now);
                }
            }
            for c in seen {
                let c_end = if c.end == 0 { end } else { c.end };
                if c.start < end && c_end > start {
                    out.push(Overlap {
                        key: c.key,
                        api: c.api,
                        thread,
                        bytes: c.bytes,
                        ticks: c_end.min(end) - c.start.max(start),
                        first: c.start < start,
                        running: c.end == 0,
                        ahead: start.saturating_sub(c.start),
                    });
                }
            }
        }
        out.sort_by_key(|entry| std::cmp::Reverse(entry.ticks));
        out
    }
}

impl<const N: usize> Default for Lanes<N> {
    fn default() -> Self {
        Self::new()
    }
}

static SITES: Table<4096> = Table::new();
static BLAME: Table<1024> = Table::new();
static LANES: Lanes<256> = Lanes::new();

/// Long asks since the last report: how many, their ns, those with no call
/// of ours running, those said on a line of their own.
/// And the page faults the process took during them.
static LONG: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The long asks said one by one per report.
pub const LONG_SAID: u64 = 40;

/// The performance counter, in ticks.
#[inline]
fn ticks() -> u64 {
    let mut t = 0i64;
    // SAFETY: writes the counter into `t`.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t) };
    t as u64
}

/// Nanoseconds a tick.
fn ns_per_tick() -> f64 {
    static NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: writes the frequency into `f`.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        1e9 / f.max(1) as f64
    })
}

fn to_ns(ticks: u64) -> u64 {
    (ticks as f64 * ns_per_tick()) as u64
}

/// This thread's lane: given back when the thread ends.
struct Own(Option<usize>);

impl Drop for Own {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            LANES.give_back(i);
        }
    }
}

thread_local! {
    static OWN: std::cell::OnceCell<Own> = const { std::cell::OnceCell::new() };
}

fn own_lane() -> Option<usize> {
    OWN.try_with(|own| {
        own.get_or_init(|| {
            // SAFETY: a plain query.
            let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            Own(LANES.take(thread))
        })
        .0
    })
    .ok()
    .flatten()
}

/// A call under way, while the meter runs.
pub struct Started {
    key: usize,
    api: Api,
    bytes: u64,
    fresh: u64,
    start: u64,
    lane: Option<usize>,
    /// The process's page faults when a write-watch ask began.
    faults: u64,
}

/// Begins a call of `api` at `site` over `bytes` (`fresh`: newly committed
/// or mapped); `None` while the meter is off.
#[inline]
pub fn begin(site: &'static Location<'static>, api: Api, bytes: usize, fresh: usize) -> Option<Started> {
    if !on() {
        return None;
    }
    begin_on(site, api, bytes, fresh)
}

#[inline(never)]
fn begin_on(site: &'static Location<'static>, api: Api, bytes: usize, fresh: usize) -> Option<Started> {
    let key = site as *const Location<'static> as usize;
    let lane = own_lane();
    // (A write-watch ask notes the page faults so far, before its time
    // starts: a long one says how many the process took while it waited.)
    let faults = if api == Api::GetWriteWatch { page_faults() } else { 0 };
    let start = ticks();
    if let Some(i) = lane {
        LANES.begin(i, key, api, bytes as u64, start);
    }
    Some(Started { key, api, bytes: bytes as u64, fresh: fresh as u64, start, lane, faults })
}

/// Ends a call begun with [`begin`].
#[inline]
pub fn end(started: Option<Started>) {
    if let Some(s) = started {
        end_on(s);
    }
}

#[inline(never)]
fn end_on(s: Started) {
    let end = ticks();
    let ns = to_ns(end - s.start);
    if let Some(i) = s.lane {
        LANES.end(i, end, (RECENT_NS as f64 / ns_per_tick()) as u64);
    }
    SITES.add(s.key, s.api, ns, s.bytes, s.fresh);
    if s.api == Api::GetWriteWatch && ns >= LONG_NS {
        long_ask(&s, end, ns);
    }
}

/// A write-watch ask of over [`LONG_NS`]: what else ran during it.
#[cold]
fn long_ask(s: &Started, end: u64, ns: u64) {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    // SAFETY: plain queries of this thread's own; the caller's error stays.
    let error = unsafe { GetLastError() };
    let during = LANES.during(s.lane, s.start, end);
    let faults = page_faults().saturating_sub(s.faults);
    LONG[4].fetch_add(faults, Relaxed);
    LONG[0].fetch_add(1, Relaxed);
    LONG[1].fetch_add(ns, Relaxed);
    if during.is_empty() {
        LONG[2].fetch_add(1, Relaxed);
    }
    // One blame per site per ask: its longest overlap.
    let mut blamed: Vec<usize> = Vec::new();
    for o in &during {
        if blamed.contains(&o.key) {
            continue;
        }
        blamed.push(o.key);
        BLAME.blame(o.key, o.api, to_ns(o.ticks), o.first);
    }
    if LONG[3].fetch_add(1, Relaxed) < LONG_SAID {
        // SAFETY: a plain query.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mut what = String::new();
        for o in during.iter().take(6) {
            use std::fmt::Write;
            let _ = write!(
                what,
                "; {} {} thread {} ({} KB, began {:.2} ms {}, ran {:.2} ms of it, {})",
                site_name(o.key),
                o.api.name(),
                o.thread,
                o.bytes >> 10,
                to_ns(o.ahead) as f64 / 1e6,
                if o.first { "before it" } else { "after it began" },
                to_ns(o.ticks) as f64 / 1e6,
                if o.running { "still running" } else { "ended" },
            );
        }
        if what.is_empty() {
            what.push_str("; no memory call of ours ran during it (a page-fault storm, the driver's own calls, or a call of a thread without a lane)");
        }
        tracing::info!(
            "mem calls: write-watch ask at {} took {:.2} ms on thread {thread} ({} pages of 64 KiB; the process took {faults} page faults meanwhile){what}",
            site_name(s.key),
            ns as f64 / 1e6,
            s.bytes >> 16,
        );
    }
    // SAFETY: as above.
    unsafe { SetLastError(error) };
}

/// A site's file and line, from `crates/` on.
fn site_name(key: usize) -> String {
    if key == 0 {
        return "?".into();
    }
    // SAFETY: keys are the addresses of `&'static Location`s.
    let at = unsafe { &*(key as *const Location<'static>) };
    let file = at.file().replace('\\', "/");
    let file = file.rsplit_once("crates/").map_or(file.as_str(), |(_, f)| f).to_owned();
    format!("{file}:{}", at.line())
}

/// Runs `call`, a memory call of `api` over `bytes`, metered (for the calls
/// with no wrapper in [`sys`] or [`ps`]).
#[track_caller]
#[inline]
pub fn metered<T>(api: Api, bytes: usize, call: impl FnOnce() -> T) -> T {
    let s = begin(Location::caller(), api, bytes, 0);
    let r = call();
    end(s);
    r
}

/// What the fixes behind their own switches did, counted (said every 600
/// frames with the report, or alone when the meter is off and one counted).
#[derive(Clone, Copy, Debug)]
pub enum Fix {
    /// `XORCIST_SECTION_KEEP`: freed physical-page sections kept, their
    /// window still mapped and their pages committed.
    SectionKept = 0,
    /// Allocations served by one kept (no section made, mapped, committed).
    SectionReused,
    /// Of those, the bytes zeroed in place.
    SectionZeroed,
    /// Kept ones let go (too old, or room for a newer one).
    SectionLetGo,
    /// Allocations that found none of their size.
    SectionMissed,
    /// `XORCIST_GUARD_STREAK`: guarded blocks kept writable after write
    /// faults in that many frames in a row (`crate::watch`).
    GuardKept,
    /// Of those, kept again at the first fault after their keep ran out
    /// (the re-try found them written in the very next frame).
    GuardKeptAgain,
    /// Askings that found a kept block and left it open (told as written,
    /// no `VirtualProtect`, and no fault to open it again).
    GuardKeptAsked,
    /// Host views mapped for the title's own mapping calls
    /// (`XMemMapPhysicalPages`, its streaming pool): real views, each a
    /// `MapViewOfFile3` now and an `UnmapViewOfFile2` later.
    ViewsMappedTitle,
    /// Views the title's mapping calls kept in the books alone
    /// (`XORCIST_SOFT_VIEWS=1` or `pool`): no host call.
    ViewsNotedTitle,
    /// Host views mapped again for what stays of a larger view that an
    /// unmap cut (the neighbours of the page that changed).
    ViewsRemainder,
    /// Host views unmapped (`UnmapViewOfFile2`).
    ViewsUnmapped,
    /// `XORCIST_VIEW_READ_WINDOW`: reads of the GPU side from the title's
    /// host views served from the section's own view, no first-touch fault.
    ViewsReadWindow,
    /// Their bytes.
    ViewsReadWindowBytes,
    /// Views the title's mapping calls or the page-mapping copies were to
    /// keep in the books alone and mapped on the host after all (the
    /// section had no view of ours, or the addresses were no placeholder of
    /// their own).
    ViewsLazyFellBack,
    /// `XORCIST_GUARD_MERGE`: runs of other views of guarded pages made
    /// read-only in one `VirtualProtect` each (`crate::watch::cover`).
    GuardMergedRuns,
    /// The blocks of those runs (a call a block before).
    GuardMergedBlocks,
    /// Runs to guard that lay over more than one view, cut at the views'
    /// ends first (one call a view; before, one call that failed and then
    /// one a block).
    GuardRunsCut,
    /// The pieces they were cut into.
    GuardRunsCutPieces,
    /// `XORCIST_GUARD_WIDEN`: write faults that opened guarded blocks after
    /// theirs as well, in the same `VirtualProtect`.
    GuardWidened,
    /// The blocks opened so (each a fault and a call spared when the title
    /// goes on to write it).
    GuardWidenedBlocks,
    /// Widened openings the host refused (the faulting block opened alone
    /// after, as before).
    GuardWidenRefused,
}

const FIXES: usize = Fix::GuardWidenRefused as usize + 1;
const FIX_NAMES: [&str; FIXES] = [
    "freed sections kept (XORCIST_SECTION_KEEP)",
    "allocations served by a kept one",
    "MB zeroed for them",
    "kept ones let go",
    "allocations with none of their size kept",
    "guarded blocks kept writable (XORCIST_GUARD_STREAK)",
    "kept again at once after a re-try",
    "askings that left a kept block open, told as written",
    "title page views mapped on the host",
    "title page views kept in the books alone",
    "views mapped again for the rest of a cut view",
    "host views unmapped",
    "reads of title views from the sections' own views (XORCIST_VIEW_READ_WINDOW)",
    "MB read so",
    "views to keep in the books mapped on the host after all",
    "runs of other views guarded in one call (XORCIST_GUARD_MERGE)",
    "blocks in them",
    "runs to guard over several views, cut at the views' ends",
    "pieces they were cut into",
    "write faults that opened the blocks after theirs too (XORCIST_GUARD_WIDEN)",
    "blocks opened so",
    "widened openings the host refused",
];
static FIX_N: [AtomicU64; FIXES] = [const { AtomicU64::new(0) }; FIXES];

/// Counts `n` for a fix.
pub fn fix(what: Fix, n: u64) {
    FIX_N[what as usize].fetch_add(n, Relaxed);
}

/// What is counted for a fix since the last line (for tests).
#[cfg(test)]
pub(crate) fn fixed(what: Fix) -> u64 {
    FIX_N[what as usize].load(Relaxed)
}

/// Frames since the last report.
static FRAMES: Mutex<f64> = Mutex::new(0.0);

/// Called with each frame-rate line: every 600 frames, the report (with
/// the meter on) and the fixes' counters (when one counted).
pub fn line(frames: f64) {
    let all = {
        let mut since = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *since += frames;
        if *since < 600.0 {
            return;
        }
        std::mem::replace(&mut *since, 0.0)
    };
    if on() {
        report(all);
    }
    let fixes: [u64; FIXES] = std::array::from_fn(|i| FIX_N[i].swap(0, Relaxed));
    if fixes.iter().any(|&n| n != 0) {
        let mut said = String::new();
        for (i, n) in fixes.iter().enumerate() {
            use std::fmt::Write;
            let mb = i == Fix::SectionZeroed as usize || i == Fix::ViewsReadWindowBytes as usize;
            let n = if mb { *n as f64 / (1u64 << 20) as f64 } else { *n as f64 };
            let _ = write!(said, "{}{}: {:.2} a frame", if said.is_empty() { "" } else { "; " }, FIX_NAMES[i], n / all);
        }
        tracing::info!("mem fixes, over {all:.0} frames: {said}");
    }
}

/// The process's page faults since the start.
fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: the buffer and size describe a writable PROCESS_MEMORY_COUNTERS.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

fn report(frames: f64) {
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults = page_faults();
    let was = FAULTS.swap(faults, Relaxed);
    let sites = SITES.take();
    let blame = BLAME.take();
    let long: [u64; 5] = std::array::from_fn(|i| LONG[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64 / frames;
    let (calls, ns, bytes, fresh) = sites.iter().fold((0, 0, 0, 0), |a, s| (a.0 + s.count, a.1 + s.ns, a.2 + s.bytes, a.3 + s.fresh));
    tracing::info!(
        "mem calls, over {frames:.0} frames, all: {:.1} calls a frame, {:.2} ms a frame, {:.1} MB a frame, {:.1} MB newly committed or mapped a frame, {:.0} page faults a frame{}; write-watch asks over 1 ms: {:.2} a frame, {:.2} ms a frame, {:.2} a frame with no memory call of ours running, {:.0} page faults during them a frame; {} sites",
        per(calls),
        ms(ns),
        mb(bytes),
        mb(fresh),
        if was == 0 { 0.0 } else { per(faults.saturating_sub(was)) },
        if was == 0 { " (from the next report on)" } else { "" },
        per(long[0]),
        ms(long[1]),
        per(long[2]),
        per(long[4]),
        sites.len(),
    );
    for s in sites.iter().take(60) {
        tracing::info!(
            "mem calls, over {frames:.0} frames: {} {}: {:.2} a frame, {:.3} ms a frame, longest {:.2} ms, {:.2} MB a frame (new {:.2}); <10us {:.1} / 10-50 {:.2} / 50-200 {:.2} / 0.2-1ms {:.2} / >1ms {:.2} a frame",
            site_name(s.key),
            s.api.name(),
            per(s.count),
            ms(s.ns),
            s.longest as f64 / 1e6,
            mb(s.bytes),
            mb(s.fresh),
            per(s.hist[0]),
            per(s.hist[1]),
            per(s.hist[2]),
            per(s.hist[3]),
            per(s.hist[4]),
        );
    }
    if !blame.is_empty() {
        let mut said = String::new();
        for b in blame.iter().take(20) {
            use std::fmt::Write;
            let _ = write!(
                said,
                "; {} {}: in {} asks ({} began first), {:.2} ms overlapped, longest {:.2} ms",
                site_name(b.key),
                b.api.name(),
                b.count,
                b.first,
                b.ns as f64 / 1e6,
                b.longest as f64 / 1e6,
            );
        }
        tracing::info!("mem calls, long write-watch asks overlapped by, over {frames:.0} frames ({} asks){said}", long[0]);
    }
}

/// `windows_sys::Win32::System::Memory` with its memory-management calls
/// metered: the layer's call sites `use` this in its place.
#[allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
pub mod sys {
    use super::{Api, begin, end};
    use core::ffi::c_void;
    use std::panic::Location;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::System::Memory as m;
    pub use windows_sys::Win32::System::Memory::*;
    use windows_sys::core::{BOOL, PCWSTR};

    /// Of a `VirtualAlloc` kind, the bytes it commits.
    fn commits(kind: u32, size: usize) -> usize {
        if kind & (m::MEM_COMMIT | m::MEM_REPLACE_PLACEHOLDER) != 0 { size } else { 0 }
    }

    macro_rules! metered {
        ($api:expr, $bytes:expr, $fresh:expr, $call:expr) => {{
            let s = begin(Location::caller(), $api, $bytes, $fresh);
            let r = $call;
            end(s);
            r
        }};
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualAlloc(at: *const c_void, size: usize, kind: VIRTUAL_ALLOCATION_TYPE, protect: PAGE_PROTECTION_FLAGS) -> *mut c_void {
        metered!(Api::VirtualAlloc, size, commits(kind, size), unsafe { m::VirtualAlloc(at, size, kind, protect) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualAlloc2(
        process: HANDLE,
        at: *const c_void,
        size: usize,
        kind: VIRTUAL_ALLOCATION_TYPE,
        protect: u32,
        params: *mut MEM_EXTENDED_PARAMETER,
        count: u32,
    ) -> *mut c_void {
        metered!(Api::VirtualAlloc2, size, commits(kind, size), unsafe { m::VirtualAlloc2(process, at, size, kind, protect, params, count) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualFree(at: *mut c_void, size: usize, kind: VIRTUAL_FREE_TYPE) -> BOOL {
        metered!(Api::VirtualFree, size, 0, unsafe { m::VirtualFree(at, size, kind) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualProtect(at: *const c_void, size: usize, new: PAGE_PROTECTION_FLAGS, old: *mut PAGE_PROTECTION_FLAGS) -> BOOL {
        metered!(Api::VirtualProtect, size, 0, unsafe { m::VirtualProtect(at, size, new, old) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualQuery(at: *const c_void, info: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize {
        metered!(Api::VirtualQuery, 0, 0, unsafe { m::VirtualQuery(at, info, len) })
    }

    /// Bounds of one private allocation, including its differently protected
    /// pages. The caller still owns the mapping observation's lifetime.
    #[track_caller]
    pub(crate) fn private_allocation(at: usize) -> Option<(usize, usize)> {
        let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
        // SAFETY: the handle names this process and the query writes to the matching output structure.
        let valid = metered!(Api::VirtualQuery, 0, 0, unsafe {
            m::QueryVirtualMemoryInformation(windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _, MemoryRegionInfo, (&raw mut info).cast(), size_of_val(&info), std::ptr::null_mut())
        });
        // SAFETY: Flags is the integer representation of the region type bits.
        let flags = unsafe { info.Anonymous.Flags };
        if valid == 0 || flags & 0x1f != 1 { return None }
        let base = info.AllocationBase as usize;
        let end = base.checked_add(info.RegionSize)?;
        (base <= at && at < end).then_some((base, end))
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualQueryEx(process: HANDLE, at: *const c_void, info: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize {
        metered!(Api::VirtualQueryEx, 0, 0, unsafe { m::VirtualQueryEx(process, at, info, len) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualLock(at: *const c_void, size: usize) -> BOOL {
        metered!(Api::VirtualLock, size, 0, unsafe { m::VirtualLock(at, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn VirtualUnlock(at: *const c_void, size: usize) -> BOOL {
        metered!(Api::VirtualUnlock, size, 0, unsafe { m::VirtualUnlock(at, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn MapViewOfFile(section: HANDLE, access: FILE_MAP, high: u32, low: u32, size: usize) -> MEMORY_MAPPED_VIEW_ADDRESS {
        metered!(Api::MapViewOfFile, size, size, unsafe { m::MapViewOfFile(section, access, high, low, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn MapViewOfFileEx(section: HANDLE, access: FILE_MAP, high: u32, low: u32, size: usize, at: *const c_void) -> MEMORY_MAPPED_VIEW_ADDRESS {
        metered!(Api::MapViewOfFileEx, size, size, unsafe { m::MapViewOfFileEx(section, access, high, low, size, at) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn MapViewOfFile3(
        section: HANDLE,
        process: HANDLE,
        at: *const c_void,
        offset: u64,
        size: usize,
        kind: VIRTUAL_ALLOCATION_TYPE,
        protect: u32,
        params: *mut MEM_EXTENDED_PARAMETER,
        count: u32,
    ) -> MEMORY_MAPPED_VIEW_ADDRESS {
        metered!(Api::MapViewOfFile3, size, size, unsafe {
            m::MapViewOfFile3(section, process, at, offset, size, kind, protect, params, count)
        })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn UnmapViewOfFile(at: MEMORY_MAPPED_VIEW_ADDRESS) -> BOOL {
        metered!(Api::UnmapViewOfFile, 0, 0, unsafe { m::UnmapViewOfFile(at) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn UnmapViewOfFile2(process: HANDLE, at: MEMORY_MAPPED_VIEW_ADDRESS, flags: UNMAP_VIEW_OF_FILE_FLAGS) -> BOOL {
        metered!(Api::UnmapViewOfFile2, 0, 0, unsafe { m::UnmapViewOfFile2(process, at, flags) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn UnmapViewOfFileEx(at: MEMORY_MAPPED_VIEW_ADDRESS, flags: UNMAP_VIEW_OF_FILE_FLAGS) -> BOOL {
        metered!(Api::UnmapViewOfFileEx, 0, 0, unsafe { m::UnmapViewOfFileEx(at, flags) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn CreateFileMappingW(
        file: HANDLE,
        attributes: *const SECURITY_ATTRIBUTES,
        protect: PAGE_PROTECTION_FLAGS,
        high: u32,
        low: u32,
        name: PCWSTR,
    ) -> HANDLE {
        let size = ((high as u64) << 32 | low as u64) as usize;
        metered!(Api::CreateFileMapping, size, 0, unsafe { m::CreateFileMappingW(file, attributes, protect, high, low, name) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn DiscardVirtualMemory(at: *mut c_void, size: usize) -> u32 {
        metered!(Api::DiscardVirtualMemory, size, 0, unsafe { m::DiscardVirtualMemory(at, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn OfferVirtualMemory(at: *mut c_void, size: usize, priority: OFFER_PRIORITY) -> u32 {
        metered!(Api::OfferVirtualMemory, size, 0, unsafe { m::OfferVirtualMemory(at, size, priority) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn ReclaimVirtualMemory(at: *const c_void, size: usize) -> u32 {
        metered!(Api::ReclaimVirtualMemory, size, 0, unsafe { m::ReclaimVirtualMemory(at, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn PrefetchVirtualMemory(process: HANDLE, n: usize, ranges: *const WIN32_MEMORY_RANGE_ENTRY, flags: u32) -> BOOL {
        let size = if ranges.is_null() {
            0
        } else {
            // SAFETY: the caller passes `n` entries.
            unsafe { std::slice::from_raw_parts(ranges, n) }.iter().map(|r| r.NumberOfBytes).sum()
        };
        metered!(Api::PrefetchVirtualMemory, size, 0, unsafe { m::PrefetchVirtualMemory(process, n, ranges, flags) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn FlushViewOfFile(at: *const c_void, size: usize) -> BOOL {
        metered!(Api::FlushViewOfFile, size, 0, unsafe { m::FlushViewOfFile(at, size) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn SetProcessWorkingSetSizeEx(process: HANDLE, least: usize, most: usize, flags: SETPROCESSWORKINGSETSIZEEX_FLAGS) -> BOOL {
        metered!(Api::SetWorkingSetSize, 0, 0, unsafe { m::SetProcessWorkingSetSizeEx(process, least, most, flags) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn GetWriteWatch(
        flags: u32,
        at: *const c_void,
        size: usize,
        found: *mut *mut c_void,
        count: *mut usize,
        granularity: *mut u32,
    ) -> u32 {
        metered!(Api::GetWriteWatch, size, 0, unsafe { m::GetWriteWatch(flags, at, size, found, count, granularity) })
    }

    #[track_caller]
    #[inline]
    pub unsafe fn ResetWriteWatch(at: *const c_void, size: usize) -> u32 {
        metered!(Api::ResetWriteWatch, size, 0, unsafe { m::ResetWriteWatch(at, size) })
    }
}

/// `windows_sys::Win32::System::ProcessStatus` with its working-set calls
/// metered.
#[allow(non_snake_case, clippy::missing_safety_doc)]
pub mod ps {
    use super::{Api, begin, end};
    use core::ffi::c_void;
    use std::panic::Location;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::ProcessStatus as p;
    pub use windows_sys::Win32::System::ProcessStatus::*;
    use windows_sys::core::BOOL;

    #[track_caller]
    #[inline]
    pub unsafe fn K32EmptyWorkingSet(process: HANDLE) -> BOOL {
        let s = begin(Location::caller(), Api::EmptyWorkingSet, 0, 0);
        // SAFETY: the caller's own call.
        let r = unsafe { p::K32EmptyWorkingSet(process) };
        end(s);
        r
    }

    #[track_caller]
    #[inline]
    pub unsafe fn K32QueryWorkingSetEx(process: HANDLE, info: *mut c_void, len: u32) -> BOOL {
        // (The pages asked about, 4 KiB each, as bytes.)
        let s = begin(Location::caller(), Api::QueryWorkingSetEx, (len as usize / 16) << 12, 0);
        // SAFETY: the caller's own call.
        let r = unsafe { p::K32QueryWorkingSetEx(process, info, len) };
        end(s);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_split_at_10_50_200_us_and_1_ms() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(9_999), 0);
        assert_eq!(bucket(10_000), 1);
        assert_eq!(bucket(49_999), 1);
        assert_eq!(bucket(50_000), 2);
        assert_eq!(bucket(199_999), 2);
        assert_eq!(bucket(200_000), 3);
        assert_eq!(bucket(999_999), 3);
        assert_eq!(bucket(1_000_000), 4);
        assert_eq!(bucket(u64::MAX), 4);
    }

    #[test]
    fn api_names_follow_the_order() {
        for (i, api) in ALL.iter().enumerate() {
            assert_eq!(*api as usize, i);
            assert_eq!(Api::from(i as u8), *api);
        }
        assert_eq!(Api::GetWriteWatch.name(), "GetWriteWatch");
        assert_eq!(Api::NtWriteVirtualMemory.name(), "NtWriteVirtualMemory");
    }

    #[test]
    fn a_table_counts_per_site_and_takes_largest_first() {
        let t: Table<16> = Table::new();
        t.add(0x1000, Api::VirtualProtect, 5_000, 4096, 0);
        t.add(0x1000, Api::VirtualProtect, 2_000_000, 65536, 0);
        t.add(0x2000, Api::MapViewOfFile3, 300_000, 65536, 65536);
        let taken = t.take();
        assert_eq!(taken.len(), 2);
        assert_eq!(taken[0].key, 0x1000);
        assert_eq!(taken[0].api, Api::VirtualProtect);
        assert_eq!(taken[0].count, 2);
        assert_eq!(taken[0].ns, 2_005_000);
        assert_eq!(taken[0].longest, 2_000_000);
        assert_eq!(taken[0].bytes, 69632);
        assert_eq!(taken[0].hist, [1, 0, 0, 0, 1]);
        assert_eq!(taken[1].fresh, 65536);
        assert_eq!(taken[1].hist, [0, 0, 0, 1, 0]);
        // Taken: cleared, the sites stay.
        assert!(t.take().is_empty());
        t.add(0x2000, Api::MapViewOfFile3, 1, 0, 0);
        assert_eq!(t.take()[0].count, 1);
    }

    #[test]
    fn a_full_table_drops_new_sites_and_keeps_old_ones() {
        let t: Table<4> = Table::new();
        for k in 1..=6usize {
            t.add(k * 8, Api::VirtualAlloc, 10, 0, 0);
        }
        t.add(8, Api::VirtualAlloc, 10, 0, 0);
        let taken = t.take();
        assert_eq!(taken.len(), 4);
        assert_eq!(taken.iter().map(|s| s.count).sum::<u64>(), 5);
    }

    #[test]
    fn blame_counts_asks_and_those_begun_first() {
        let t: Table<8> = Table::new();
        t.blame(0x10, Api::UnmapViewOfFile2, 1_500_000, true);
        t.blame(0x10, Api::UnmapViewOfFile2, 500_000, false);
        let taken = t.take();
        assert_eq!(taken[0].count, 2);
        assert_eq!(taken[0].first, 1);
        assert_eq!(taken[0].longest, 1_500_000);
    }

    #[test]
    fn a_call_running_through_an_ask_is_found() {
        let lanes: Lanes<4> = Lanes::new();
        let me = lanes.take(1).unwrap();
        let other = lanes.take(2).unwrap();
        lanes.begin(other, 0xAA, Api::UnmapViewOfFile2, 65536, 100);
        // The ask, 150..400, while the unmapping still runs.
        let during = lanes.during(Some(me), 150, 400);
        assert_eq!(during.len(), 1);
        assert_eq!(during[0].key, 0xAA);
        assert_eq!(during[0].thread, 2);
        assert!(during[0].running && during[0].first);
        assert_eq!(during[0].ticks, 250);
        assert_eq!(during[0].ahead, 50);
    }

    #[test]
    fn a_call_ended_during_an_ask_is_found_and_short_or_older_ones_not() {
        let lanes: Lanes<4> = Lanes::new();
        let me = lanes.take(1).unwrap();
        let other = lanes.take(2).unwrap();
        // Long, ended before the ask: not during it.
        lanes.begin(other, 0x01, Api::VirtualProtect, 0, 10);
        lanes.end(other, 90, 20);
        // Long, ended during it.
        lanes.begin(other, 0x02, Api::VirtualFree, 0, 120);
        lanes.end(other, 300, 20);
        // Short (under `keep`): not kept.
        lanes.begin(other, 0x03, Api::VirtualQuery, 0, 310);
        lanes.end(other, 315, 20);
        // Our own: never.
        lanes.begin(me, 0x04, Api::GetWriteWatch, 0, 150);
        let during = lanes.during(Some(me), 150, 400);
        assert_eq!(during.len(), 1, "{during:?}");
        assert_eq!(during[0].key, 0x02);
        assert!(!during[0].running);
        assert_eq!(during[0].ticks, 150);
        assert!(during[0].first);
    }

    #[test]
    fn a_lane_keeps_its_last_calls_and_is_given_back() {
        let lanes: Lanes<2> = Lanes::new();
        let a = lanes.take(7).unwrap();
        let b = lanes.take(8).unwrap();
        assert!(lanes.take(9).is_none());
        for k in 0..(RECENT as u64 + 3) {
            lanes.begin(a, 0x100 + k as usize, Api::VirtualAlloc, 0, 1000 + k * 100);
            lanes.end(a, 1000 + k * 100 + 50, 1);
        }
        let during = lanes.during(Some(b), 0, u64::MAX);
        assert_eq!(during.len(), RECENT);
        assert!(during.iter().all(|o| o.key >= 0x103));
        lanes.give_back(a);
        assert!(lanes.during(Some(b), 0, u64::MAX).is_empty());
        let c = lanes.take(9).unwrap();
        assert_eq!(c, a);
        // A lane taken anew starts empty.
        assert!(lanes.during(Some(b), 0, u64::MAX).is_empty());
    }
}
