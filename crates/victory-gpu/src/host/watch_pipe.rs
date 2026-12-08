//! Single-source `GetWriteWatch` collector thread (`VICTORY_SUBMIT_PIPE=1`,
//! off by default).
//!
//! # Why a single collector thread
//! On Windows 11 (measured on RTX 4090 + Ryzen 9 9950X, 4K DLSS Quality steady
//! state on upstream `e1251c31`), `Host::submit` spends ~2.8 ms/frame asking
//! the write watch and `descriptor::sync_heaps` (`victory-heap-sync`) spends
//! ~2.25 ms/frame asking (~5.05 ms/frame combined). Calling
//! `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` concurrently from multiple threads
//! contends on Windows process-wide `AddressCreationLock` / working-set / PFN
//! locks and broadcasts cross-core TLB shootdown IPIs.
//!
//! When `VICTORY_SUBMIT_PIPE=1` is set, all `ask_once` / incremental delta
//! queries from `Host::submit` and `Tracked::take` queries from
//! `descriptor::sync_heaps` funnel onto a single resident collector thread
//! (`victory-watch-pipe`), while `watch::KERNEL_WATCH_LOCK` serializes any
//! fallback `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` from helper threads.
//! Submission askings begin as soon as `Host::submit` takes the submission
//! lock, overlapping kernel page walks with `card_steps` and `sweep`, and use
//! epoch-isolated [`WatchSnapshot`] tokens plus `SeqCst` write-epoch tracking
//! to re-ask only uncovered or concurrently written sub-ranges.
//!
//! When `VICTORY_SUBMIT_PIPE` is unset or not `"1"` (default), no collector
//! thread is spawned and runtime behaviour matches upstream verbatim.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{JoinHandle, ThreadId};

/// Whether `VICTORY_SUBMIT_PIPE` is enabled (`1`: on; off by default).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_SUBMIT_PIPE")
}

/// Whether Stage 1 FIFO [`WatchSnapshot`], incremental `delta_ranges`, and
/// `SeqCst` write-epoch tracking are enabled (`VICTORY_WATCH_PIPE_EPOCH=0`
/// disables them while keeping single-source collector serialization).
/// Always `false` when [`on`] is `false`.
pub(crate) fn epoch_on() -> bool {
    on() && crate::toggled!("VICTORY_WATCH_PIPE_EPOCH")
}

static WATCH_EPOCH: AtomicU64 = AtomicU64::new(0);
static SETTLE_GEN: AtomicU64 = AtomicU64::new(1);

/// Per-frame diagnostics counters (only logged when [`on`] is true and active):
/// `[fast_hits, delta_reasks, fallbacks, asks, tracked, coalesced]`.
static PIPE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const STAT_FAST_HIT: usize = 0;
const STAT_DELTA_REASK: usize = 1;
const STAT_FALLBACK: usize = 2;
const STAT_ASKS: usize = 3;
const STAT_TRACKED: usize = 4;
const STAT_COALESCED: usize = 5;

/// Allocates the next monotonic FIFO watch epoch (`>= 1`).
#[inline]
fn alloc_watch_epoch() -> u64 {
    WATCH_EPOCH.fetch_add(1, Ordering::AcqRel) + 1
}

/// Advances and returns the global `settle_gen` generation (`SeqCst`),
/// invalidating any speculative [`WatchSnapshot`] from earlier generations on
/// `settle` / `relay_wait` / `title_written`.
#[inline]
pub(crate) fn bump_settle_gen() -> u64 {
    SETTLE_GEN.fetch_add(1, Ordering::SeqCst) + 1
}

/// Reads the current global `settle_gen` generation (`SeqCst`).
#[inline]
fn current_settle_gen() -> u64 {
    SETTLE_GEN.load(Ordering::SeqCst)
}

/// Epoch-isolated write-watch collection snapshot bound to a FIFO submission
/// ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct WatchSnapshot {
    pub epoch: u64,
    pub hi_ep: u64,
    pub settle_gen: u64,
}

impl WatchSnapshot {
    /// Returns `true` when this snapshot carries a valid epoch and matches the
    /// current global `settle_gen`.
    #[inline]
    pub(crate) fn is_current(&self) -> bool {
        self.epoch != 0 && self.settle_gen == current_settle_gen()
    }
}

/// Drops empty ranges, sorts, and merges overlapping or touching intervals.
fn normalize_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    if out.is_empty() {
        return out;
    }
    out.sort_unstable();
    let mut write = 0usize;
    for i in 1..out.len() {
        let (a, b) = out[i];
        if a <= out[write].1 {
            out[write].1 = out[write].1.max(b);
        } else {
            write += 1;
            out[write] = (a, b);
        }
    }
    out.truncate(write + 1);
    out
}

/// Computes normalized `needed \ covered` where `covered` is already sorted
/// and disjoint.
fn subtract_ranges(needed: &[(usize, usize)], covered: &[(usize, usize)]) -> Vec<(usize, usize)> {
    debug_assert!(covered.windows(2).all(|w| w[0].0 < w[0].1 && w[0].1 < w[1].0));
    let needed_norm = normalize_ranges(needed);
    if covered.is_empty() || needed_norm.is_empty() {
        return needed_norm;
    }
    let mut delta = Vec::new();
    let mut ci = 0usize;
    for (mut ns, ne) in needed_norm {
        while ci < covered.len() && covered[ci].1 <= ns {
            ci += 1;
        }
        while ci < covered.len() && covered[ci].0 < ne {
            if ns < covered[ci].0 {
                delta.push((ns, covered[ci].0));
            }
            ns = ns.max(covered[ci].1);
            if ns >= ne {
                break;
            }
            ci += 1;
        }
        if ns < ne {
            delta.push((ns, ne));
        }
    }
    delta
}

/// Computes the exact sorted disjoint intersection `needed ∩ written`, so
/// re-asking carves only the overlapping sub-ranges rather than entire large
/// buffers.
fn intersecting_needed(needed: &[(usize, usize)], written: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let needed_norm = normalize_ranges(needed);
    let written_norm = normalize_ranges(written);
    if needed_norm.is_empty() || written_norm.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let (mut ni, mut wi) = (0usize, 0usize);
    while ni < needed_norm.len() && wi < written_norm.len() {
        let (ns, ne) = needed_norm[ni];
        let (ws, we) = written_norm[wi];
        let lo = ns.max(ws);
        let hi = ne.min(we);
        if lo < hi {
            out.push((lo, hi));
        }
        if ne <= we {
            ni += 1;
        } else {
            wi += 1;
        }
    }
    out
}

thread_local! {
    /// Set to `true` only on a `victory-watch-pipe` collector thread so
    /// re-entrant calls inside `watch.rs` execute inline without deadlocking.
    static IN_COLLECTOR: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` if the current thread is a `victory-watch-pipe` collector
/// thread.
#[inline]
fn is_collector_thread() -> bool {
    IN_COLLECTOR.get()
}

struct CompletionState {
    done: bool,
    snapshot: Option<WatchSnapshot>,
    panic: Option<Box<dyn Any + Send>>,
}

struct Completion {
    state: Mutex<CompletionState>,
    cv: Condvar,
}

impl Completion {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CompletionState {
                done: false,
                snapshot: None,
                panic: None,
            }),
            cv: Condvar::new(),
        })
    }

    fn signal_with(&self, snapshot: Option<WatchSnapshot>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.done = true;
        guard.snapshot = snapshot;
        self.cv.notify_all();
    }

    fn signal_task(&self, outcome: Result<(), Box<dyn Any + Send>>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.done = true;
        guard.panic = outcome.err();
        self.cv.notify_all();
    }

    fn wait_snapshot(&self) -> Option<WatchSnapshot> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.done {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.snapshot
    }

    fn wait_task(&self) -> Result<(), Box<dyn Any + Send>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.done {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        match guard.panic.take() {
            Some(payload) => Err(payload),
            None => Ok(()),
        }
    }

    #[cfg(test)]
    fn try_snapshot(&self) -> Option<WatchSnapshot> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.done { guard.snapshot } else { None }
    }
}

/// Handle to an asynchronous `ask_once` pass running on the single collector
/// thread concurrently with `card_steps` / `sweep`.
pub(crate) struct WatchTicket {
    done: Option<Arc<Completion>>,
    covered_ranges: Vec<(usize, usize)>,
    inline_snapshot: Option<WatchSnapshot>,
}

impl WatchTicket {
    /// Completed no-op ticket.
    pub(crate) fn empty() -> Self {
        Self {
            done: None,
            covered_ranges: Vec::new(),
            inline_snapshot: None,
        }
    }

    /// Whether this ticket represents a started collector pass (either still
    /// in flight or finished with coverage/snapshot retained).
    pub(crate) fn is_active(&self) -> bool {
        self.done.is_some() || self.inline_snapshot.is_some() || !self.covered_ranges.is_empty()
    }

    /// Normalized sorted disjoint address ranges covered by this ticket.
    #[cfg(test)]
    pub(crate) fn covered_ranges(&self) -> &[(usize, usize)] {
        &self.covered_ranges
    }

    /// Computes normalized `needed \ self.covered_ranges` so callers with
    /// additional ranges (such as `card_steps`'s `own` list) only ask the
    /// incremental delta instead of re-asking every span.
    pub(crate) fn delta_ranges(&self, needed: &[(usize, usize)]) -> Vec<(usize, usize)> {
        subtract_ranges(needed, &self.covered_ranges)
    }

    /// Returns the captured [`WatchSnapshot`] if already finished, without
    /// blocking.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Option<WatchSnapshot> {
        match &self.done {
            Some(done) => done.try_snapshot(),
            None => self.inline_snapshot,
        }
    }

    /// Blocks until the queued collector work finishes without consuming
    /// `self`, returning its [`WatchSnapshot`] when epoch tracking is on.
    pub(crate) fn finish(&mut self) -> Option<WatchSnapshot> {
        if let Some(done) = self.done.take() {
            self.inline_snapshot = done.wait_snapshot();
        }
        self.inline_snapshot
    }

    /// Waits for any in-flight collector pass to complete, discards this
    /// ticket's coverage/snapshot, and ends any kept asking it installed.
    ///
    /// Called after `waited_for_flights` / `settled_for_sweep` before a fresh
    /// `begin_sync_heaps()` round starts, ensuring `victory-heap-sync` never
    /// reads a stale pre-settle `journal().ahead`.
    pub(crate) fn cancel(&mut self) {
        if let Some(done) = self.done.take() {
            let _ = done.wait_snapshot();
        }
        self.covered_ranges.clear();
        self.inline_snapshot = None;
        crate::watch::ask_once_end();
    }

    /// Blocks until the queued collector work finishes.
    pub(crate) fn wait(mut self) {
        let _ = self.finish();
    }
}

impl Drop for WatchTicket {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            let _ = done.wait_snapshot();
        }
    }
}

struct SubmitAskItem {
    ranges: Vec<(usize, usize)>,
    epoch: u64,
    settle_gen: u64,
    done: Arc<Completion>,
}

enum PipeWork {
    /// Submission-wide `ask_once` ranges (highest priority; adjacent queued
    /// `SubmitAsk` items coalesce into a single kernel pass).
    SubmitAsk(SubmitAskItem),
    /// Generic single-source watch task (used for `Tracked::take` from
    /// `descriptor::sync_heaps` and synchronous `ask_once` / delta calls).
    Task {
        job: Box<dyn FnOnce() + Send>,
        done: Arc<Completion>,
    },
}

struct QueueState {
    shutdown: bool,
    high: VecDeque<PipeWork>,
    normal: VecDeque<PipeWork>,
    collector_id: Option<ThreadId>,
}

static GLOBAL: OnceLock<WatchPipe> = OnceLock::new();

/// Single-thread resident `GetWriteWatch` collector pipeline.
pub(crate) struct WatchPipe {
    state: Arc<(Mutex<QueueState>, Condvar)>,
    thread: Option<JoinHandle<()>>,
    asks_served: AtomicU64,
    tracked_served: AtomicU64,
    #[cfg(test)]
    coalesced_asks: Arc<AtomicU64>,
}

impl WatchPipe {
    /// Returns the global single-source watch collector pipeline, spawning it
    /// on first use. Callers must check [`on`] first so no thread is spawned
    /// when `VICTORY_SUBMIT_PIPE` is off.
    pub(crate) fn global() -> &'static Self {
        GLOBAL.get_or_init(Self::new)
    }

    /// Spawns a dedicated single collector thread (`victory-watch-pipe`).
    pub(crate) fn new() -> Self {
        let state = Arc::new((
            Mutex::new(QueueState {
                shutdown: false,
                high: VecDeque::new(),
                normal: VecDeque::new(),
                collector_id: None,
            }),
            Condvar::new(),
        ));
        let shared = Arc::clone(&state);
        let ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&ready);
        #[cfg(test)]
        let coalesced_asks = Arc::new(AtomicU64::new(0));
        #[cfg(test)]
        let coalesced_clone = Arc::clone(&coalesced_asks);

        let handle = std::thread::Builder::new()
            .name("victory-watch-pipe".into())
            .spawn(move || {
                Self::worker_loop(
                    shared,
                    ready_clone,
                    #[cfg(test)]
                    coalesced_clone,
                );
            })
            .unwrap_or_else(|e| panic!("failed to spawn victory-watch-pipe thread: {e}"));

        while !ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }

        Self {
            state,
            thread: Some(handle),
            asks_served: AtomicU64::new(0),
            tracked_served: AtomicU64::new(0),
            #[cfg(test)]
            coalesced_asks,
        }
    }

    fn worker_loop(
        state: Arc<(Mutex<QueueState>, Condvar)>,
        ready: Arc<AtomicBool>,
        #[cfg(test)] coalesced: Arc<AtomicU64>,
    ) {
        IN_COLLECTOR.set(true);
        crate::cores::keep_on_fast_cores("victory-watch-pipe");
        let mut priority = crate::cores::Priority::new();
        {
            let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.collector_id = Some(std::thread::current().id());
        }
        ready.store(true, Ordering::Release);

        loop {
            let (first, extra_asks) = {
                let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(work) = guard.high.pop_front().or_else(|| guard.normal.pop_front()) {
                        let mut extra = Vec::new();
                        if matches!(work, PipeWork::SubmitAsk(_)) {
                            while matches!(guard.high.front(), Some(PipeWork::SubmitAsk(_))) {
                                if let Some(PipeWork::SubmitAsk(item)) = guard.high.pop_front() {
                                    extra.push(item);
                                }
                            }
                        }
                        break (work, extra);
                    }
                    if guard.shutdown {
                        return;
                    }
                    guard = state.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            };

            priority.keep();

            match first {
                PipeWork::SubmitAsk(first_item) => {
                    if extra_asks.is_empty() {
                        let hi_ep = if first_item.epoch != 0 {
                            crate::watch::current_write_epoch()
                        } else {
                            0
                        };
                        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::watch::ask_once_direct(&first_item.ranges);
                        }))
                        .is_ok();
                        if !ok {
                            crate::watch::ask_once_end();
                        }
                        let snap = (ok && first_item.epoch != 0).then_some(WatchSnapshot {
                            epoch: first_item.epoch,
                            hi_ep,
                            settle_gen: first_item.settle_gen,
                        });
                        first_item.done.signal_with(snap);
                    } else {
                        let extra_count = extra_asks.len() as u64;
                        #[cfg(test)]
                        coalesced.fetch_add(extra_count, Ordering::Relaxed);
                        PIPE_STATS[STAT_COALESCED].fetch_add(extra_count, Ordering::Relaxed);

                        let mut all_ranges = first_item.ranges;
                        let mut any_epoch = first_item.epoch != 0;
                        for item in &extra_asks {
                            all_ranges.extend_from_slice(&item.ranges);
                            any_epoch |= item.epoch != 0;
                        }
                        let merged_ranges = normalize_ranges(&all_ranges);
                        let hi_ep = if any_epoch {
                            crate::watch::current_write_epoch()
                        } else {
                            0
                        };
                        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::watch::ask_once_direct(&merged_ranges);
                        }))
                        .is_ok();
                        if !ok {
                            crate::watch::ask_once_end();
                        }
                        let first_snap = (ok && first_item.epoch != 0).then_some(WatchSnapshot {
                            epoch: first_item.epoch,
                            hi_ep,
                            settle_gen: first_item.settle_gen,
                        });
                        first_item.done.signal_with(first_snap);
                        for item in extra_asks {
                            let snap = (ok && item.epoch != 0).then_some(WatchSnapshot {
                                epoch: item.epoch,
                                hi_ep,
                                settle_gen: item.settle_gen,
                            });
                            item.done.signal_with(snap);
                        }
                    }
                }
                PipeWork::Task { job, done } => {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    done.signal_task(outcome);
                }
            }
        }
    }

    /// Returns the `ThreadId` of the single collector thread.
    #[cfg(test)]
    pub(crate) fn collector_thread_id(&self) -> Option<ThreadId> {
        self.state.0.lock().unwrap_or_else(|e| e.into_inner()).collector_id
    }

    /// Enqueues `ranges` onto the single collector thread asynchronously and
    /// returns a [`WatchTicket`] that can be awaited after `card_steps`/`sweep`.
    pub(crate) fn begin_ask_once(&self, ranges: Vec<(usize, usize)>) -> WatchTicket {
        self.begin_ask_once_with_epoch(ranges, epoch_on())
    }

    /// Like [`Self::begin_ask_once`], with an explicit `epoch_enabled` flag
    /// so unit tests can exercise epoch snapshots without relying on process
    /// environment variables.
    pub(crate) fn begin_ask_once_with_epoch(
        &self,
        ranges: Vec<(usize, usize)>,
        epoch_enabled: bool,
    ) -> WatchTicket {
        let covered_ranges = normalize_ranges(&ranges);
        if covered_ranges.is_empty() {
            return WatchTicket::empty();
        }
        let epoch = if epoch_enabled { alloc_watch_epoch() } else { 0 };
        let settle_gen = current_settle_gen();
        if is_collector_thread() {
            let hi_ep = if epoch != 0 {
                crate::watch::current_write_epoch()
            } else {
                0
            };
            crate::watch::ask_once_direct(&covered_ranges);
            return WatchTicket {
                done: None,
                covered_ranges,
                inline_snapshot: (epoch != 0).then_some(WatchSnapshot {
                    epoch,
                    hi_ep,
                    settle_gen,
                }),
            };
        }
        self.asks_served.fetch_add(1, Ordering::Relaxed);
        PIPE_STATS[STAT_ASKS].fetch_add(1, Ordering::Relaxed);
        let done = Completion::new();
        {
            let mut guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.high.push_back(PipeWork::SubmitAsk(SubmitAskItem {
                ranges: covered_ranges.clone(),
                epoch,
                settle_gen,
                done: Arc::clone(&done),
            }));
        }
        self.state.1.notify_one();
        WatchTicket {
            done: Some(done),
            covered_ranges,
            inline_snapshot: None,
        }
    }

    /// Executes `f` synchronously on the single collector thread (or inline if
    /// already running on a collector thread) with `normal` priority.
    pub(crate) fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.run_with_priority(f, false)
    }

    /// Executes `f` synchronously on the single collector thread (or inline if
    /// already running on a collector thread) with `high` priority.
    pub(crate) fn run_high<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.run_with_priority(f, true)
    }

    fn run_with_priority<R: Send>(&self, f: impl FnOnce() -> R + Send, high: bool) -> R {
        if is_collector_thread() {
            return f();
        }
        let mut slot: Option<R> = None;
        let slot_addr = std::ptr::from_mut(&mut slot) as usize;
        let done = Completion::new();
        let done_clone = Arc::clone(&done);

        // Erase the borrow lifetime safely because `done.wait_task()` blocks
        // uninterruptibly until `worker_loop` has executed and dropped `job`
        // (even on panic, caught via `catch_unwind`).
        let boxed: Box<dyn FnOnce() + Send> = Box::new(move || {
            let res = f();
            // SAFETY: `slot` lives on the caller's stack frame, which remains
            // blocked in `done.wait_task()` until `done.signal_task()` runs
            // strictly after this closure completes and is dropped.
            unsafe {
                *(slot_addr as *mut Option<R>) = Some(res);
            }
        });
        // SAFETY: `static_box` is consumed and dropped inside `worker_loop`
        // strictly before `done.signal_task()` unblocks the caller's stack frame.
        let static_box: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(boxed) };

        {
            let mut guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
            let work = PipeWork::Task {
                job: static_box,
                done: done_clone,
            };
            if high {
                guard.high.push_back(work);
            } else {
                guard.normal.push_back(work);
            }
        }
        self.state.1.notify_one();
        if let Err(payload) = done.wait_task() {
            std::panic::resume_unwind(payload);
        }
        slot.expect("collector task completed without storing result")
    }

    /// Returns `(asks_served, tracked_served, coalesced_asks)` counters.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        (
            self.asks_served.load(Ordering::Relaxed),
            self.tracked_served.load(Ordering::Relaxed),
            self.coalesced_asks.load(Ordering::Relaxed),
        )
    }
}

impl Drop for WatchPipe {
    fn drop(&mut self) {
        {
            let mut guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
        }
        self.state.1.notify_all();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Ensures the `victory-watch-pipe` collector thread is spawned and warm
/// ahead of the first submission when `VICTORY_SUBMIT_PIPE=1`. No-op when off.
pub(crate) fn ensure_started() {
    if on() {
        let _ = WatchPipe::global();
    }
}

/// Begins an overlapped single-source `ask_once` on `VICTORY_SUBMIT_PIPE=1`
/// for pre-collected `ranges` (typically `batch.ranges` from `Batch::copy_spans`).
pub(crate) fn begin_ask_once(ranges: Vec<(usize, usize)>) -> WatchTicket {
    if !on() || !crate::watch::once() || ranges.is_empty() {
        return WatchTicket::empty();
    }
    WatchPipe::global().begin_ask_once(ranges)
}

/// Runs `ask_once` on the single collector thread when `VICTORY_SUBMIT_PIPE=1`,
/// or inline when off or already on the collector thread.
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !on() || is_collector_thread() {
        crate::watch::ask_once_direct(ranges);
        return;
    }
    if ranges.is_empty() {
        crate::watch::ask_once_end();
        return;
    }
    let pipe = WatchPipe::global();
    pipe.asks_served.fetch_add(1, Ordering::Relaxed);
    PIPE_STATS[STAT_ASKS].fetch_add(1, Ordering::Relaxed);
    pipe.run_high(|| crate::watch::ask_once_direct(ranges));
}

/// Incrementally asks `uncovered` and re-asks `reask` on `pipe` (or inline if
/// already on the collector thread), preserving unaffected ranges already
/// gathered by `early_watch`.
fn ask_once_delta_reask_on(pipe: &WatchPipe, uncovered: &[(usize, usize)], reask: &[(usize, usize)]) {
    if !crate::watch::once() || (uncovered.is_empty() && reask.is_empty()) {
        return;
    }
    if is_collector_thread() {
        crate::watch::ask_once_delta_reask_direct(uncovered, reask);
        return;
    }
    pipe.asks_served.fetch_add(1, Ordering::Relaxed);
    PIPE_STATS[STAT_ASKS].fetch_add(1, Ordering::Relaxed);
    pipe.run_high(|| crate::watch::ask_once_delta_reask_direct(uncovered, reask));
}

/// Completes overlapped `early_watch` on `pipe`, issuing only incremental
/// `uncovered` + intersecting `reask` queries when write-log coverage allows,
/// or falling back safely to full `ask_once(needed)` when `settle_gen` changed,
/// flights were waited for, or the write log overflowed.
fn finish_early_watch_on(
    pipe: &WatchPipe,
    mut early_watch: WatchTicket,
    needed: &[(usize, usize)],
    own_none: bool,
    waited_for_flights: bool,
    settled_before_watch: bool,
    epoch_enabled: bool,
) {
    let full_ask = |ranges: &[(usize, usize)]| {
        if ranges.is_empty() {
            crate::watch::ask_once_end();
        } else {
            pipe.asks_served.fetch_add(1, Ordering::Relaxed);
            PIPE_STATS[STAT_ASKS].fetch_add(1, Ordering::Relaxed);
            pipe.run_high(|| crate::watch::ask_once_direct(ranges));
        }
    };

    if !epoch_enabled {
        if early_watch.is_active() && own_none && !waited_for_flights && !settled_before_watch {
            early_watch.wait();
            PIPE_STATS[STAT_FAST_HIT].fetch_add(1, Ordering::Relaxed);
        } else {
            early_watch.wait();
            PIPE_STATS[STAT_FALLBACK].fetch_add(1, Ordering::Relaxed);
            full_ask(needed);
        }
        return;
    }
    if !early_watch.is_active() || waited_for_flights || settled_before_watch {
        early_watch.wait();
        if !needed.is_empty() {
            PIPE_STATS[STAT_FALLBACK].fetch_add(1, Ordering::Relaxed);
        }
        full_ask(needed);
        return;
    }
    let snap = early_watch.finish();
    if let Some(s) = snap
        && s.is_current()
        && let Some(written) = crate::watch::writes_since_epoch(s.hi_ep)
    {
        let uncovered = early_watch.delta_ranges(needed);
        let reask = intersecting_needed(needed, &written);
        if uncovered.is_empty() && reask.is_empty() {
            PIPE_STATS[STAT_FAST_HIT].fetch_add(1, Ordering::Relaxed);
        } else {
            PIPE_STATS[STAT_DELTA_REASK].fetch_add(1, Ordering::Relaxed);
            ask_once_delta_reask_on(pipe, &uncovered, &reask);
        }
    } else {
        PIPE_STATS[STAT_FALLBACK].fetch_add(1, Ordering::Relaxed);
        full_ask(needed);
    }
}

/// Completes Stage 1 `early_watch` using the global collector pipeline.
pub(crate) fn finish_early_watch(
    early_watch: WatchTicket,
    needed: &[(usize, usize)],
    own_none: bool,
    waited_for_flights: bool,
    settled_before_watch: bool,
) {
    if !on() {
        early_watch.wait();
        crate::watch::ask_once(needed);
        return;
    }
    finish_early_watch_on(
        WatchPipe::global(),
        early_watch,
        needed,
        own_none,
        waited_for_flights,
        settled_before_watch,
        epoch_on(),
    );
}

/// Runs `Tracked::take` (`descriptor::sync_heaps`) on the single collector
/// thread when `VICTORY_SUBMIT_PIPE=1`, eliminating cross-thread kernel lock
/// contention with `Host::submit`.
pub(crate) fn take_tracked(
    tracked: &crate::watch::Tracked,
    from: usize,
    to: usize,
) -> Vec<(usize, usize)> {
    if !on() || is_collector_thread() {
        return tracked.take_direct(from, to);
    }
    let pipe = WatchPipe::global();
    pipe.tracked_served.fetch_add(1, Ordering::Relaxed);
    PIPE_STATS[STAT_TRACKED].fetch_add(1, Ordering::Relaxed);
    let addr = std::ptr::from_ref(tracked) as usize;
    pipe.run(move || {
        // SAFETY: `tracked` stays alive on the caller's stack/borrowed
        // reference while `pipe.run` blocks on completion.
        let tracked = unsafe { &*(addr as *const crate::watch::Tracked) };
        tracked.take_direct(from, to)
    })
}

/// Logs per-frame `VICTORY_SUBMIT_PIPE=1` collector statistics on the frame
/// line when active. No-op when `VICTORY_SUBMIT_PIPE` is off.
pub(crate) fn log_line(frames: f64) {
    if !on() {
        return;
    }
    let [fast, delta, fallback, asks, tracked, coalesced] =
        std::array::from_fn(|i| PIPE_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if asks + tracked == 0.0 {
        return;
    }
    tracing::info!(
        "single-source watch collector per frame (VICTORY_SUBMIT_PIPE=1): {asks:.1} submit asks ({coalesced:.1} coalesced), \
         {tracked:.1} heap-sync takes; early-watch {fast:.1} fast hits, {delta:.1} delta/reask, {fallback:.1} full fallbacks"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Barrier;

    #[test]
    fn default_disabled_does_not_spawn_collector() {
        if std::env::var_os("VICTORY_SUBMIT_PIPE").is_some_and(|v| v == "1") {
            return;
        }
        assert!(!on());
        assert!(!epoch_on());
        ensure_started();
        assert!(GLOBAL.get().is_none(), "collector must not spawn when VICTORY_SUBMIT_PIPE is off");
        let empty = begin_ask_once(vec![(0x1000, 0x2000)]);
        assert!(!empty.is_active());
    }

    #[test]
    fn collector_serializes_concurrent_callers_on_single_thread() {
        let pipe = Arc::new(WatchPipe::new());
        let expected_tid = pipe.collector_thread_id().expect("collector started");
        let observed = Arc::new(Mutex::new(HashSet::new()));

        let mut handles = Vec::new();
        for t in 0..6usize {
            let p = Arc::clone(&pipe);
            let obs = Arc::clone(&observed);
            handles.push(std::thread::spawn(move || {
                let mut sum = 0usize;
                for i in 0..8usize {
                    let tid = if i % 2 == 0 {
                        p.run_high(|| {
                            assert!(is_collector_thread());
                            std::thread::current().id()
                        })
                    } else {
                        p.run(|| {
                            assert!(is_collector_thread());
                            std::thread::current().id()
                        })
                    };
                    obs.lock().unwrap().insert(tid);
                    sum += t + i;
                }
                sum
            }));
        }

        for h in handles {
            let _ = h.join().unwrap();
        }
        assert!(!is_collector_thread());
        let tids = observed.lock().unwrap();
        assert_eq!(tids.len(), 1);
        assert!(tids.contains(&expected_tid));
    }

    #[test]
    fn reentrant_run_on_collector_does_not_deadlock() {
        let pipe = WatchPipe::new();
        let val = pipe.run(|| pipe.run_high(|| 42u32));
        assert_eq!(val, 42);
    }

    #[test]
    fn collector_survives_task_panic_and_propagates_to_caller() {
        let pipe = WatchPipe::new();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pipe.run(|| -> usize { panic!("intentional collector task panic") })
        }));
        assert!(panicked.is_err(), "panic must propagate to caller instead of hanging");
        assert_eq!(pipe.run_high(|| 99u32), 99, "collector thread must stay alive after task panic");
    }

    #[test]
    fn delta_ranges_subtracts_covered_and_merges_overlaps() {
        let empty = WatchTicket::empty();
        assert!(empty.covered_ranges().is_empty());
        assert_eq!(
            empty.delta_ranges(&[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800), (0x5000, 0x5000)]),
            vec![(0x1000, 0x2800), (0x3000, 0x4000)]
        );

        let ticket = WatchTicket {
            done: None,
            covered_ranges: normalize_ranges(&[
                (0x5000, 0x7000),
                (0x1000, 0x2000),
                (0x2000, 0x3000),
                (0x9000, 0x9000),
            ]),
            inline_snapshot: None,
        };
        assert_eq!(
            ticket.covered_ranges(),
            &[(0x1000, 0x3000), (0x5000, 0x7000)]
        );

        // Fully covered by `covered_ranges`: empty delta (avoids redundant ask_once).
        assert!(ticket.delta_ranges(&[(0x1000, 0x3000), (0x5800, 0x6800)]).is_empty());

        // Partial overhangs and middle gaps yield only the uncovered intervals.
        assert_eq!(
            ticket.delta_ranges(&[(0x0800, 0x6000), (0x6800, 0x8000)]),
            vec![(0x0800, 0x1000), (0x3000, 0x5000), (0x7000, 0x8000)]
        );
    }

    #[test]
    fn intersecting_needed_returns_exact_overlapping_subranges() {
        assert!(intersecting_needed(&[(0x1000, 0x2000)], &[(0x2000, 0x3000)]).is_empty());
        assert_eq!(
            intersecting_needed(
                &[(0x1000_0000, 0x1400_0000)],
                &[(0x1001_0000, 0x1001_1000), (0x1200_0000, 0x1200_2000)],
            ),
            vec![(0x1001_0000, 0x1001_1000), (0x1200_0000, 0x1200_2000)]
        );
        assert_eq!(
            intersecting_needed(
                &[(0x1000, 0x2000), (0x3000, 0x4000)],
                &[(0x1800, 0x3800)],
            ),
            vec![(0x1800, 0x2000), (0x3000, 0x3800)]
        );
    }

    #[test]
    fn fifo_epoch_snapshot_and_settle_gen_invalidation() {
        let _one = crate::watch::one_view_test();
        let pipe = WatchPipe::new();

        let e1 = alloc_watch_epoch();
        let e2 = alloc_watch_epoch();
        assert!(e2 > e1);

        let g0 = current_settle_gen();
        let w0 = crate::watch::current_write_epoch();
        let mut t1 = pipe.begin_ask_once_with_epoch(vec![(0x1000, 0x2000)], true);
        let mut t2 = pipe.begin_ask_once_with_epoch(vec![(0x3000, 0x4000)], true);

        let s1 = t1.finish().expect("snapshot 1");
        let s2 = t2.finish().expect("snapshot 2");
        assert!(s2.epoch > s1.epoch);
        assert!(s1.hi_ep >= w0);
        assert!(s2.hi_ep >= s1.hi_ep);
        assert!(s1.settle_gen >= g0);
        assert!(s2.settle_gen >= s1.settle_gen);
        assert_eq!(t1.covered_ranges(), &[(0x1000, 0x2000)]);
        assert!(t1.delta_ranges(&[(0x1000, 0x2000)]).is_empty());
        assert_eq!(t1.delta_ranges(&[(0x1000, 0x2000), (0x3000, 0x4000)]), vec![(0x3000, 0x4000)]);

        let g1 = bump_settle_gen();
        assert!(g1 > g0);
        assert_eq!(current_settle_gen(), g1);
        assert!(!s1.is_current());
        assert!(!s2.is_current());
        crate::watch::ask_once_end();
    }

    #[test]
    fn concurrent_submit_asks_coalesce_without_losing_dirty_pages() {
        use crate::memcalls::sys::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;

        let _one = crate::watch::one_view_test();
        // SAFETY: fresh write-watched allocation freed at the end of the test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                6 * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);

        // Clear initial write-watch bits, then dirty three distinct pages.
        let (before_now, _) = crate::watch::writes(at, at + 6 * page, false).expect("watched");
        // SAFETY: committed pages inside `at`.
        unsafe {
            ((at + page) as *mut u8).write_volatile(0x11);
            ((at + 3 * page) as *mut u8).write_volatile(0x22);
            ((at + 5 * page) as *mut u8).write_volatile(0x33);
        }

        let pipe = Arc::new(WatchPipe::new());

        // Hold the collector thread briefly so all three SubmitAsk items sit in
        // `high` simultaneously and coalesce into a single kernel pass.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let blocker = {
            let pipe = Arc::clone(&pipe);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            std::thread::spawn(move || {
                pipe.run_high(move || {
                    entered.wait();
                    release.wait();
                });
            })
        };
        entered.wait();

        let mut t1 = pipe.begin_ask_once_with_epoch(vec![(at, at + 2 * page)], true);
        let mut t2 = pipe.begin_ask_once_with_epoch(vec![(at + 2 * page, at + 4 * page)], true);
        let mut t3 = pipe.begin_ask_once_with_epoch(vec![(at + 4 * page, at + 6 * page)], true);

        release.wait();
        blocker.join().unwrap();

        let s1 = t1.finish().expect("snapshot 1");
        let s2 = t2.finish().expect("snapshot 2");
        let s3 = t3.finish().expect("snapshot 3");
        assert!(s1.epoch < s2.epoch && s2.epoch < s3.epoch);
        assert_eq!(s1.hi_ep, s2.hi_ep);
        assert_eq!(s2.hi_ep, s3.hi_ep);
        assert_eq!(pipe.stats().2, 2, "three queued SubmitAsks must coalesce into one pass");

        // Every dirty page across all three coalesced ranges must already be
        // recorded in `JOURNAL.written` after the single coalesced pass (durable
        // even if an unrelated parallel test calls `ask_once_end`).
        for dirty_idx in [1usize, 3, 5] {
            let noted = crate::watch::written_asking(at / page + dirty_idx);
            assert!(
                noted.is_some_and(|w| w > before_now),
                "dirty page {dirty_idx} must not be lost under request coalescing: noted={noted:?}, before={before_now}"
            );
        }

        crate::watch::ask_once_end();
        // SAFETY: our allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn ask_once_delta_runs_on_collector_and_preserves_ahead() {
        const CHILD: &str = "VICTORY_TEST_WATCH_PIPE_DELTA_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // A private collector still shares JOURNAL.ahead and settle_gen
            // with every submission in the process. Isolate this request
            // across the initial and delta passes.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "host::watch_pipe::tests::ask_once_delta_runs_on_collector_and_preserves_ahead",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "status: {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        use crate::memcalls::sys::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;

        let _one = crate::watch::one_view_test();
        // SAFETY: fresh write-watched allocation freed at the end of the test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                6 * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);

        let (before_now, _) = crate::watch::writes(at, at + 6 * page, false).expect("watched");
        let pipe = WatchPipe::new();
        let initial = vec![(at, at + page), (at + 2 * page, at + 3 * page)];
        let needed = vec![
            (at, at + page),
            (at + 2 * page, at + 3 * page),
            (at + 4 * page, at + 5 * page),
        ];

        let mut ticket = pipe.begin_ask_once_with_epoch(initial, true);
        let snap = ticket.finish().expect("epoch snapshot");
        assert!(snap.is_current());
        for &(start, end) in &needed[..2] {
            assert!(crate::watch::asked(start, end).is_some());
        }
        let delta = ticket.delta_ranges(&needed);
        assert_eq!(delta, vec![(at + 4 * page, at + 5 * page)]);
        assert!(crate::watch::asked(at + 4 * page, at + 5 * page).is_none());

        // SAFETY: committed write-watched page inside `at`.
        unsafe { ((at + 4 * page) as *mut u8).write_volatile(0x5A) };
        let asks = pipe.stats().0;
        ask_once_delta_reask_on(&pipe, &delta, &[]);
        assert_eq!(pipe.stats().0, asks + 1);
        for (start, end) in needed {
            assert!(
                crate::watch::asked(start, end).is_some(),
                "delta pass must preserve or add the requested span {start:#x}..{end:#x}"
            );
        }
        assert!(
            crate::watch::written_asking(at / page + 4).is_some_and(|w| w > before_now),
            "delta pass must observe write on page 4"
        );

        crate::watch::ask_once_end();
        // SAFETY: our allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn finish_early_watch_fast_path_reasks_overlap_and_handles_settle_or_cancel() {
        use crate::memcalls::sys::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;

        let _one = crate::watch::one_view_test();
        // SAFETY: fresh write-watched allocation freed at the end of the test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                6 * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);

        let pipe = WatchPipe::new();

        // Case 1: unrelated `record_write_epoch` outside `needed` hits the
        // incremental fast path without triggering an extra kernel ask.
        let mut fast_hit = false;
        for _ in 0..16 {
            let ticket = pipe.begin_ask_once_with_epoch(vec![(at, at + 2 * page)], true);
            while ticket.snapshot().is_none() {
                std::thread::yield_now();
            }
            let snap = ticket.snapshot().unwrap();
            let prev_asks = pipe.stats().0;
            crate::watch::record_write_epoch(at + 5 * page, page);
            // If an unrelated parallel test perturbed global `settle_gen` or
            // `WRITE_LOG` under `VICTORY_SUBMIT_PIPE=1`, retry the isolated check.
            if !snap.is_current() || crate::watch::writes_since_epoch(snap.hi_ep).is_none() {
                ticket.wait();
                crate::watch::ask_once_end();
                continue;
            }
            finish_early_watch_on(&pipe, ticket, &[(at, at + 2 * page)], true, false, false, true);
            if pipe.stats().0 == prev_asks {
                fast_hit = true;
                break;
            }
            crate::watch::ask_once_end();
        }
        assert!(fast_hit, "unrelated write must hit incremental fast path without extra ask_once");
        crate::watch::ask_once_end();

        // Case 2: overlapping `record_write_epoch` triggers incremental reask
        // only on the intersecting sub-range and observes the dirty page.
        let (before2, _) = crate::watch::writes(at, at + 6 * page, false).expect("watched");
        let ticket2 = pipe.begin_ask_once_with_epoch(vec![(at, at + 3 * page)], true);
        while ticket2.snapshot().is_none() {
            std::thread::yield_now();
        }
        assert!(ticket2.is_active());
        // SAFETY: committed write-watched page inside `at`.
        unsafe { ((at + page) as *mut u8).write_volatile(0x3C) };
        crate::watch::record_write_epoch(at + page, page);
        let prev_asks2 = pipe.stats().0;
        finish_early_watch_on(
            &pipe,
            ticket2,
            &[(at, at + page), (at + page, at + 2 * page)],
            true,
            false,
            false,
            true,
        );
        assert_eq!(pipe.stats().0, prev_asks2 + 1);
        assert!(crate::watch::written_asking(at / page + 1).is_some_and(|w| w > before2));
        crate::watch::ask_once_end();

        // Case 3: `bump_settle_gen()` invalidates snapshot and forces full
        // re-ask, capturing dirty pages written during the settle.
        let (before3, _) = crate::watch::writes(at, at + 6 * page, false).expect("watched");
        let ticket3 = pipe.begin_ask_once_with_epoch(vec![(at, at + 2 * page)], true);
        while ticket3.snapshot().is_none() {
            std::thread::yield_now();
        }
        // SAFETY: committed write-watched page inside `at`.
        unsafe { (at as *mut u8).write_volatile(0x99) };
        let _ = bump_settle_gen();
        let prev_asks3 = pipe.stats().0;
        finish_early_watch_on(&pipe, ticket3, &[(at, at + 2 * page)], true, false, false, true);
        assert_eq!(pipe.stats().0, prev_asks3 + 1, "settle_gen bump must trigger full fallback ask");
        assert!(crate::watch::written_asking(at / page).is_some_and(|w| w > before3));
        crate::watch::ask_once_end();

        // Case 4: `WatchTicket::cancel()` clears kept asking immediately so
        // concurrent heap-sync sees fresh kernel state, and `finish_early_watch`
        // performs a full ask.
        let (before4, _) = crate::watch::writes(at, at + 6 * page, false).expect("watched");
        let mut ticket4 = pipe.begin_ask_once_with_epoch(vec![(at, at + 2 * page)], true);
        ticket4.cancel();
        assert!(!ticket4.is_active());
        // SAFETY: committed write-watched page inside `at`.
        unsafe { ((at + page) as *mut u8).write_volatile(0x77) };
        finish_early_watch_on(&pipe, ticket4, &[(at, at + 2 * page)], true, true, false, true);
        assert!(crate::watch::written_asking(at / page + 1).is_some_and(|w| w > before4));

        crate::watch::ask_once_end();
        // SAFETY: our allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn concurrent_submit_and_heap_tracked_serialize_without_deadlock_or_missed_pages() {
        use crate::memcalls::sys::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;

        let _one = crate::watch::one_view_test();
        // SAFETY: two disjoint write-watched reservations freed at the end.
        let buf_at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        // SAFETY: second independent write-watched reservation simulating a descriptor heap.
        let heap_at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(buf_at != 0 && heap_at != 0);

        let tracked = Arc::new(crate::watch::track(heap_at, 4 * page, false).expect("tracked heap"));
        // Drain initial creation-time dirty pages on `tracked`.
        let _ = tracked.take_direct(heap_at, heap_at + 4 * page);
        let _ = crate::watch::writes(buf_at, buf_at + 4 * page, false).expect("buf watched");

        let pipe = Arc::new(WatchPipe::new());
        let heap_pipe = Arc::clone(&pipe);
        let heap_tracked = Arc::clone(&tracked);
        let start_barrier = Arc::new(Barrier::new(2));
        let heap_barrier = Arc::clone(&start_barrier);

        let heap_thread = std::thread::spawn(move || {
            heap_barrier.wait();
            let mut seen_pages = 0usize;
            for round in 0..8usize {
                let target = heap_at + (round % 4) * page;
                // SAFETY: committed page inside `heap_at`.
                unsafe { (target as *mut u8).write_volatile((round as u8).wrapping_add(1)) };
                let addr = std::ptr::from_ref(&*heap_tracked) as usize;
                let taken = heap_pipe.run(move || {
                    // SAFETY: `heap_tracked` lives until `heap_pipe.run` returns.
                    let t = unsafe { &*(addr as *const crate::watch::Tracked) };
                    t.take_direct(heap_at, heap_at + 4 * page)
                });
                assert!(
                    taken.iter().any(|&(s, e)| s <= target && target < e),
                    "heap-sync round {round} missed dirty page at {target:#x}: got {taken:?}"
                );
                seen_pages += taken.len();
            }
            seen_pages
        });

        start_barrier.wait();
        for round in 0..8usize {
            let target = buf_at + (round % 4) * page;
            // SAFETY: committed page inside `buf_at`.
            unsafe { (target as *mut u8).write_volatile((round as u8).wrapping_add(0x40)) };
            let ticket = pipe.begin_ask_once_with_epoch(vec![(buf_at, buf_at + 4 * page)], true);
            finish_early_watch_on(&pipe, ticket, &[(buf_at, buf_at + 4 * page)], true, false, false, true);
            let (_, written) = crate::watch::writes(target, target + page, false).expect("buf watched");
            assert!(
                written.iter().any(|&(p, _)| p == target / page),
                "submit round {round} missed dirty page at {target:#x}"
            );
            crate::watch::ask_once_end();
        }

        let total_heap_ranges = heap_thread.join().unwrap();
        assert!(total_heap_ranges >= 8);

        // SAFETY: our allocations.
        unsafe {
            VirtualFree(heap_at as *mut _, 0, MEM_RELEASE);
            VirtualFree(buf_at as *mut _, 0, MEM_RELEASE);
        }
    }
}
