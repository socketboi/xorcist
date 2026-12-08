//! The once-a-second sweep ([`super::sweep`]) on a thread of its own, at a
//! priority below normal, in place of the submitting thread
//! (`VICTORY_SWEEP_OFF_THREAD=1`; off by default).
//!
//! Why (walking runs, Ryzen 5 5600X, RTX 3060 12 GB, Series S, 2026-11-30,
//! the pauses read off `frame chain:` lines; a build of this fork from
//! before `VICTORY_SLOT_EVICT_ASIDE`): `Host::submit` swept inline once a
//! second at a moment nothing was in the air, so the card stood idle
//! throughout. While walking a sweep cost a median of 56-67 ms (130-242 ms
//! at worst; some 20 ms more under host memory pressure, from its own
//! trims). Frames with one were busy 115-141 ms against 49-57, and a present
//! pause of ~200 ms followed within three frames after 40-78 % of sweeps:
//! 14-26 of the ~63 pauses a minute. Standing, the slot eviction
//! (`crate::resource::slot_evict`, most of it
//! `crate::descriptor::evictable_slots`) was ~85 % of the sweep's samples;
//! `VICTORY_SLOT_EVICT_ASIDE` (on by default) already moves that look off
//! the submitting thread, so what is left to move is the rest, and the gain
//! on top of it is expected to be smaller than the numbers above.
//!
//! What moves: all of the sweep's once-a-second work. The pressure trims
//! (idle lists, spare copy sources and scratch chunks, read-back buffers,
//! send buffers, spare detile buffers), the UAV spares,
//! `crate::pool::room`, the `memory now:` line, `crate::pipeline::trim_library`,
//! and the three `let_go_idle`s (windows, staging buffers, host copies of
//! textures with the slot eviction behind them); and, in diagnostics
//! builds, the memory census of `crate::copystat::log` (45-60 ms every
//! ~5 s, much of it under the table of textures' lock, [`ask_census`]).
//! The slot eviction runs within the pass, in parts of the table, rather
//! than being handed to `VICTORY_SLOT_EVICT_ASIDE`'s thread: this thread is
//! already off the submitting one, and its choice is carried out at once
//! instead of at the next submission.
//!
//! What stays on the submitting thread, and why:
//! - The word that a sweep is due ([`ask`]): an atomic swap and an unpark,
//!   never a wait. The once-a-second gate in front of it (an atomic compare)
//!   stays there too, so that the thread is not woken at every submission.
//! - `crate::inplace::tick`: it is called at every submission, not once a
//!   second, is off unless `VICTORY_INPLACE_PROBE` asks for it, and its probe
//!   reads the title's memory through the card at a moment of the
//!   submitting thread's choosing.
//! - `crate::resource::slot_evict_ready`: the carrying out of a choice
//!   `VICTORY_SLOT_EVICT_ASIDE`'s look made, as on main (with the switch no
//!   such look begins, so there is none to carry out).
//! - With `VICTORY_UPCOPY_CHECK=1` the sweep stays inline, settle and all:
//!   its look (`upcheck::at_rest`) needs the card at rest, which only the
//!   submitting thread can make.
//! - A flush asked for by a key (F7/F8) runs where the textures' sweep runs:
//!   here, with the switch.
//!
//! Why it holds on another thread, at another moment than "before a
//! submission starts" (the argument of `VICTORY_SWEEP_AHEAD`, which already
//! sweeps with flights in the air, and of `VICTORY_SLOT_EVICT_ASIDE`):
//! - Each part lets go only of what nothing names: no list (a list holds
//!   what it names until it is settled and reset, so nothing the submission
//!   being prepared names can go), no descriptor slot (`references(..) ==
//!   1`), no pass, and nothing used for seconds. Each look decides under the
//!   lock of what it takes, the lock every other thread hands objects out
//!   under: the title's threads and the list threads already run beside the
//!   sweep, and the submitting thread is now one more such. A thread that
//!   took a host texture and has not yet recorded it is protected by the
//!   idle time alone, the shortcut noted at `crate::resource::let_go_idle`.
//! - What goes, goes by [`super::retire`], which keeps it until every
//!   submission begun, and those queued, has finished: the same rule from
//!   any thread.
//! - The spare pools it trims hold only what has finished on the card; they
//!   are taken under their own locks, held for a few pointer moves, and what
//!   goes is dropped after the lock.
//! - Passes are one at a time (one thread), and a sweep asked for while one
//!   is still going replaces any not yet begun: the newest wins, and passes
//!   never pile up ([`Line`]).
//!
//! Locks: the slot eviction's look takes the table of textures a part at a
//! time (`crate::resource::SLOT_LOOK_PART`, as `VICTORY_SLOT_EVICT_ASIDE`'s
//! look does), the textures' own look is bounded by its time budget (#2549),
//! and the blocks' pools are tried and passed by when busy ([`skipped`]).
//! The windows' look takes its table's write lock for the one look, as it
//! does inline. Hold times of the long ones are measured ([`held`]) and
//! logged, with the rest, on the `sweep aside:` line once a second. A pass
//! that works more than [`SLICE`] yields between its steps ([`slice`]): on a
//! 6-core CPU the list threads have the cores first. (`slice` is never
//! called with a lock held.)
//!
//! Not #4138's shape (all periodic sweeps and the D3D12 retirement on
//! background threads at once): this is one thread for one pass, bounded
//! (newest wins, one at a time), below normal and sliced, with no lock held
//! across a yield and the submitting thread only giving the word.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the whole sweep goes to its thread (`VICTORY_SWEEP_OFF_THREAD=1`).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_SWEEP_OFF_THREAD")
}

/// What a pass is to do, taken at once ([`Line::take`]).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Due {
    /// A whole sweep, asked for at this moment (`now_ms`).
    pub(crate) whole: Option<u64>,
    /// The memory census (diagnostics).
    pub(crate) census: bool,
}

/// The work due, newest of each kind: a word given never waits on the thread
/// (both are atomics), and one given while another of its kind waits
/// replaces it.
pub(crate) struct Line {
    whole: AtomicU64,
    census: AtomicBool,
    worker: OnceLock<std::thread::Thread>,
    /// Words that replaced one not yet begun.
    replaced: AtomicU64,
}

impl Line {
    pub(crate) const fn new() -> Self {
        Self { whole: AtomicU64::new(0), census: AtomicBool::new(false), worker: OnceLock::new(), replaced: AtomicU64::new(0) }
    }

    /// The thread that takes the work: woken by every word.
    pub(crate) fn serve_here(&self) {
        let _ = self.worker.set(std::thread::current());
    }

    /// A whole sweep, asked for at `now` (in ms). True if it replaced one
    /// not yet begun.
    pub(crate) fn ask_whole(&self, now: u64) -> bool {
        let replaced = self.whole.swap(now.max(1), Ordering::AcqRel) != 0;
        if replaced {
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.wake();
        replaced
    }

    pub(crate) fn ask_census(&self) {
        self.census.store(true, Ordering::Release);
        self.wake();
    }

    fn wake(&self) {
        if let Some(worker) = self.worker.get() {
            worker.unpark();
        }
    }

    /// What is due, taken; `None` if nothing is.
    pub(crate) fn take(&self) -> Option<Due> {
        let whole = self.whole.swap(0, Ordering::AcqRel);
        let census = self.census.swap(false, Ordering::AcqRel);
        (whole != 0 || census).then_some(Due { whole: (whole != 0).then_some(whole), census })
    }

    /// What is due next, waited for: called by the thread of
    /// [`Self::serve_here`]. (An unpark before the park lets it through.)
    pub(crate) fn next(&self) -> Due {
        loop {
            if let Some(due) = self.take() {
                return due;
            }
            std::thread::park();
        }
    }
}

static LINE: Line = Line::new();

/// Whether the sweep's thread is there, made at the first call.
fn thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        let made = std::thread::Builder::new().name("victory-sweep".into()).spawn(run).is_ok();
        if made {
            tracing::info!("the sweep's thread is made: the whole sweep runs there (VICTORY_SWEEP_OFF_THREAD)");
        } else {
            tracing::warn!("the sweep's thread was not made; the sweep stays on the submitting thread");
        }
        made
    })
}

fn run() {
    crate::cores::keep_off_the_frames_cores("victory-sweep");
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    HERE.set(true);
    LINE.serve_here();
    loop {
        let due = LINE.next();
        SLICES.with_borrow_mut(|s| *s = Slices::begin("the pass's start"));
        if due.whole.is_some() {
            super::sweep_pass(false);
        }
        if due.census {
            slice("the memory census");
            #[cfg(feature = "diagnostics")]
            crate::copystat::log_memory();
        }
        let done = SLICES.with_borrow_mut(Slices::end);
        STATS.pass(&done);
        line();
    }
}

/// Asks for a whole sweep at `now`; false if there is no thread for it (the
/// caller sweeps itself). Never waits.
pub(crate) fn ask(now: u64) -> bool {
    if !thread() {
        return false;
    }
    LINE.ask_whole(now);
    true
}

/// The memory census, to the thread with [`on`]; false without it (the
/// caller takes it itself).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn ask_census() -> bool {
    if !on() || !thread() {
        return false;
    }
    LINE.ask_census();
    true
}

thread_local! {
    static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SLICES: RefCell<Slices> = RefCell::new(Slices::begin(""));
}

/// Whether this is the sweep's thread.
pub(crate) fn here() -> bool {
    HERE.get()
}

/// Work between yields, at most.
pub(crate) const SLICE: Duration = Duration::from_millis(5);
/// The yield.
const YIELD: Duration = Duration::from_millis(1);

/// A pass's time: work (yields left out), its steps, and its yields.
#[derive(Debug)]
pub(crate) struct Slices {
    step: &'static str,
    step_work: Duration,
    /// Since the last yield or step's end.
    mark: Instant,
    since_yield: Duration,
    work: Duration,
    longest_step: (Duration, &'static str),
    yields: u64,
}

impl Slices {
    pub(crate) fn begin(step: &'static str) -> Self {
        Self {
            step,
            step_work: Duration::ZERO,
            mark: Instant::now(),
            since_yield: Duration::ZERO,
            work: Duration::ZERO,
            longest_step: (Duration::ZERO, ""),
            yields: 0,
        }
    }

    fn run(&mut self) {
        let now = Instant::now();
        let ran = now - self.mark;
        self.step_work += ran;
        self.since_yield += ran;
        self.mark = now;
    }

    fn close_step(&mut self) {
        if self.step_work > self.longest_step.0 {
            self.longest_step = (self.step_work, self.step);
        }
        self.step_work = Duration::ZERO;
    }

    /// Between two pieces of work: the step is `step` from here on; past
    /// `most` of work since the last yield, `pause` is called (the yield).
    pub(crate) fn between(&mut self, step: &'static str, most: Duration, pause: impl FnOnce()) {
        self.run();
        if step != self.step {
            self.close_step();
            self.step = step;
        }
        if self.since_yield >= most {
            self.work += std::mem::take(&mut self.since_yield);
            pause();
            self.yields += 1;
            self.mark = Instant::now();
        }
    }

    pub(crate) fn end(&mut self) -> Self {
        self.run();
        self.close_step();
        self.work += std::mem::take(&mut self.since_yield);
        std::mem::replace(self, Self::begin(""))
    }
}

/// On the sweep's thread, between two pieces of a pass (never with a lock
/// held): the step is `step` from here on, and past [`SLICE`] of work the
/// thread yields. Elsewhere nothing.
pub(crate) fn slice(step: &'static str) {
    if here() {
        SLICES.with_borrow_mut(|s| s.between(step, SLICE, || std::thread::sleep(YIELD)));
    }
}

/// The locks whose hold the sweep's thread measures ([`held`]).
#[derive(Clone, Copy)]
pub(crate) enum Held {
    /// The table of textures, a part of the slot eviction's look.
    SlotLook,
    /// The heaps (read) across the slot eviction's look at their slots.
    Heaps,
    /// The table of textures, the textures' own look.
    TexturesLook,
    /// The windows' table (write), their look and removal.
    Windows,
}

const HELD_NAMES: [&str; 4] =
    ["the textures (slot eviction, a part)", "the heaps (slot eviction)", "the textures (sweep)", "the windows (write)"];

/// On the sweep's thread: the lock `what` was held from `since` to now.
pub(crate) fn held(what: Held, since: Instant) {
    if here() {
        STATS.held[what as usize].fetch_max(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// On the sweep's thread: a piece passed by because a lock was busy.
pub(crate) fn skipped() {
    if here() {
        STATS.skipped.fetch_add(1, Ordering::Relaxed);
    }
}

/// The submitting thread's time on the sweep's duties (with [`on`]: the
/// gate and the word).
pub(crate) fn submit_side(took: Duration) {
    STATS.asks.fetch_add(1, Ordering::Relaxed);
    STATS.submit_us.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

/// Since the last `sweep aside:` line.
struct Stats {
    passes: AtomicU64,
    work_us: AtomicU64,
    longest_pass_us: AtomicU64,
    longest_step: Mutex<(Duration, &'static str)>,
    yields: AtomicU64,
    asks: AtomicU64,
    submit_us: AtomicU64,
    skipped: AtomicU64,
    held: [AtomicU64; 4],
    line_at: AtomicU64,
}

static STATS: Stats = Stats {
    passes: AtomicU64::new(0),
    work_us: AtomicU64::new(0),
    longest_pass_us: AtomicU64::new(0),
    longest_step: Mutex::new((Duration::ZERO, "")),
    yields: AtomicU64::new(0),
    asks: AtomicU64::new(0),
    submit_us: AtomicU64::new(0),
    skipped: AtomicU64::new(0),
    held: [const { AtomicU64::new(0) }; 4],
    line_at: AtomicU64::new(0),
};

impl Stats {
    fn pass(&self, done: &Slices) {
        let us = done.work.as_micros() as u64;
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.work_us.fetch_add(us, Ordering::Relaxed);
        self.longest_pass_us.fetch_max(us, Ordering::Relaxed);
        self.yields.fetch_add(done.yields, Ordering::Relaxed);
        let mut longest = self.longest_step.lock().unwrap_or_else(|e| e.into_inner());
        if done.longest_step.0 > longest.0 {
            *longest = done.longest_step;
        }
    }
}

/// The `sweep aside:` line, at most once a second, from the sweep's thread.
fn line() {
    let now = super::now_ms();
    let at = STATS.line_at.load(Ordering::Relaxed);
    if now < at + 1000 {
        return;
    }
    STATS.line_at.store(now, Ordering::Relaxed);
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let ms = |us: u64| us as f64 / 1e3;
    let (step_took, step) = std::mem::take(&mut *STATS.longest_step.lock().unwrap_or_else(|e| e.into_inner()));
    let held: Vec<String> = STATS
        .held
        .iter()
        .zip(HELD_NAMES)
        .filter_map(|(us, name)| {
            let us = take(us);
            (us > 0).then(|| format!("{name} {:.1} ms", ms(us)))
        })
        .collect();
    tracing::info!(
        "sweep aside: {} passes, {:.1} ms of work (longest pass {:.1} ms, longest step {:.1} ms: {step}), {} yields, {} replaced \
         before they began; the submitting thread {:.2} ms on sweep duties in {} words; {} skipped for locks; longest lock holds: {}",
        take(&STATS.passes),
        ms(take(&STATS.work_us)),
        ms(take(&STATS.longest_pass_us)),
        step_took.as_secs_f64() * 1e3,
        take(&STATS.yields),
        take(&LINE.replaced),
        ms(take(&STATS.submit_us)),
        take(&STATS.asks),
        take(&STATS.skipped),
        if held.is_empty() { "none".to_owned() } else { held.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::{Due, Line, Slices};
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;

    fn leaked() -> &'static Line {
        Box::leak(Box::new(Line::new()))
    }

    /// A whole sweep asked for runs on the thread that serves the line, not
    /// on the one that asked.
    #[test]
    fn a_sweep_asked_for_is_taken_by_the_serving_thread() {
        let line = leaked();
        let me = std::thread::current().id();
        let (ready, is_ready) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            line.serve_here();
            ready.send(()).unwrap();
            let due = line.next();
            (std::thread::current().id(), due)
        });
        is_ready.recv().unwrap();
        assert!(!line.ask_whole(1234));
        let (them, due) = worker.join().unwrap();
        assert_ne!(them, me);
        assert_eq!(due, Due { whole: Some(1234), census: false });
    }

    /// Sweeps asked for while a pass runs do not pile up: the newest
    /// replaces any not yet begun, and the asker never waits for the pass.
    #[test]
    fn sweeps_asked_while_a_pass_runs_never_wait_and_the_newest_wins() {
        let line = leaked();
        let gate = Arc::new(Barrier::new(2));
        let (began, has_begun) = mpsc::channel();
        let worker = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                line.serve_here();
                let mut seen = Vec::new();
                for _ in 0..2 {
                    let due = line.next();
                    seen.push(due.whole.unwrap());
                    began.send(()).unwrap();
                    // The pass stands here until the test lets it go.
                    gate.wait();
                }
                seen
            })
        };
        line.ask_whole(1);
        has_begun.recv().unwrap();
        // The first pass is running and stands; three words come meanwhile,
        // each at once (were any to wait for the pass, this would hang).
        let (said, all_said) = mpsc::channel();
        std::thread::spawn(move || {
            assert!(!line.ask_whole(2));
            assert!(line.ask_whole(3));
            assert!(line.ask_whole(4));
            said.send(()).unwrap();
        });
        all_said.recv_timeout(Duration::from_secs(5)).expect("asking waited for the pass");
        gate.wait();
        has_begun.recv().unwrap();
        gate.wait();
        assert_eq!(worker.join().unwrap(), vec![1, 4]);
        assert_eq!(line.replaced.load(Relaxed), 2);
        assert!(line.take().is_none());
    }

    /// The census goes with whatever pass comes, once.
    #[test]
    fn the_census_goes_with_the_next_pass_once() {
        let line = leaked();
        line.ask_census();
        line.ask_census();
        line.ask_whole(5);
        assert_eq!(line.take(), Some(Due { whole: Some(5), census: true }));
        assert!(line.take().is_none());
    }

    /// Nothing asked: the thread finds nothing and would park; a word given
    /// before it parks is not lost.
    #[test]
    fn a_word_given_before_the_thread_parks_is_not_lost() {
        let line = leaked();
        assert!(line.take().is_none());
        line.ask_census();
        let worker = std::thread::spawn(move || {
            line.serve_here();
            line.next()
        });
        assert_eq!(worker.join().unwrap(), Due { whole: None, census: true });
    }

    /// A pass yields once its work since the last yield passes the slice,
    /// between steps; the yields' own time is not counted as work.
    #[test]
    fn a_long_pass_yields_between_slices_and_counts_only_its_work() {
        // Work is a spin (a sleep is 15.6 ms on Windows at its default
        // resolution); the slice is wide, for a loaded runner.
        let work = |ms: u64| {
            let began = std::time::Instant::now();
            while began.elapsed() < Duration::from_millis(ms) {
                std::hint::spin_loop();
            }
        };
        const MOST: Duration = Duration::from_millis(20);
        let mut s = Slices::begin("first");
        let mut paused = 0;
        work(2);
        s.between("second", MOST, || paused += 1);
        assert_eq!(paused, 0, "2 ms of work is under the slice");
        work(25);
        s.between("second", MOST, || {
            paused += 1;
            std::thread::sleep(Duration::from_millis(300));
        });
        assert_eq!(paused, 1, "27 ms of work is over it");
        work(1);
        let done = s.end();
        assert_eq!(done.yields, 1);
        assert!(done.work >= Duration::from_millis(28), "{:?}", done.work);
        assert!(done.work < Duration::from_millis(300), "the yield counted as work: {:?}", done.work);
        assert_eq!(done.longest_step.1, "second");
    }
}
