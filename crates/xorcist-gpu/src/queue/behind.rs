//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`XORCIST_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless's fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line paces runnable work at [`frames_most`] presents or [`runs_most`]
//! submissions. When dependencies stop the line, the guest can keep
//! submitting work to satisfy them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{ExecutionTag, QueueToken, This, queue_token};
use crate::host::gaps::{self, Change, Lane as Reason};

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    fn reason(_: &Self::Ask) -> Reason { Reason::Unknown }
    /// Whether it is a Present operation.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    /// For an asking made ahead ([`crate::askline`]): of a submission, the
    /// ranges of title memory its lists refresh, added to `out` (`Some(true)`);
    /// `Some(false)`: no submission; `None`: not known now.
    fn ask_ranges(&self, _out: &mut Vec<(usize, usize)>) -> Option<bool> {
        Some(false)
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Issues work once its queue dependencies are met.
    fn go(self);
    /// Called while inserting the entry into its FIFO.
    fn admit(&mut self) {}
    /// A mark taken when an entry that runs is put in the line (by the thread
    /// that puts it, before the line's lock): the round of the heaps' records
    /// begun after that (`crate::heap_marks`). 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// A released queue has no deferred work left.
    fn retired(_queue: usize) {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Released queues that still have deferred work.
    retired: Vec<usize>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }

    fn forget_if_drained(&mut self, queue: usize) -> bool {
        let Some(at) = self.retired.iter().position(|&id| id == queue) else { return false };
        if self.running == Some(queue) || self.items.iter().any(|entry| entry.queue == queue) {
            return false;
        }
        self.retired.swap_remove(at);
        self.floors.retain(|&(id, _)| id != queue);
        true
    }
}

/// A stand of [`Lane::serve`] from a [`crate::chain::stamp`] (0: not
/// timed), with the line empty or not: told to the frame chain when it ends.
struct Idle(u64, bool);

impl Drop for Idle {
    fn drop(&mut self) {
        if self.0 != 0 {
            crate::chain::submit_idle(self.1, crate::chain::stamp().saturating_sub(self.0));
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                retired: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, mut what: W, mark: u64) {
        what.admit();
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
    }

    fn retire(&self, queue: usize) {
        let ready = {
            let mut state = self.lock();
            state.retired.push(queue);
            state.forget_if_drained(queue)
        };
        if ready {
            W::retired(queue);
        }
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        gaps::change(Change::Notify);
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Pace runnable presents. When a look stopped on dependencies, the
    /// calling thread must be able to submit the work that satisfies them.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    fn finish_presents(&self) {
        let mut state = self.lock();
        while state.presents != 0 {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// For the askings made ahead ([`crate::askline`]): of the submissions
    /// in the line numbered `after` or later, up to `most` numbers, those
    /// that may be asked for now, with the ranges their lists refresh. Not
    /// one behind a wait, or behind work whose parts are not known yet, in
    /// its queue (what it reads may be written until the wait is met), nor
    /// any part of a number one of whose parts is (the answer is kept by
    /// number); nor one whose ranges cannot be read now.
    fn waiting(&self, after: u64, most: usize) -> Vec<(u64, Vec<(usize, usize)>)> {
        let mut out: Vec<(u64, Vec<(usize, usize)>)> = Vec::new();
        let mut blocked: Vec<usize> = Vec::new();
        let mut refused: Vec<u64> = Vec::new();
        let state = self.lock();
        for e in &state.items {
            if blocked.contains(&e.queue) {
                refused.push(e.number);
                continue;
            }
            if e.what.folded() || e.what.ask().is_some() {
                blocked.push(e.queue);
                refused.push(e.number);
                continue;
            }
            if e.number < after {
                continue;
            }
            let mut ranges = Vec::new();
            match e.what.ask_ranges(&mut ranges) {
                Some(true) => {}
                Some(false) => continue,
                None => {
                    refused.push(e.number);
                    continue;
                }
            }
            match out.iter_mut().find(|o| o.0 == e.number) {
                Some(o) => o.1.extend(ranges),
                None => {
                    // (Looked through to the end all the same: a later
                    // part of a number taken may stand behind a wait.)
                    if out.len() >= most {
                        continue;
                    }
                    out.push((e.number, ranges));
                }
            }
        }
        drop(state);
        out.retain(|o| !refused.contains(&o.0));
        out
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let mut blocked = Reason::Unknown;
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    gaps::change(Change::Park(if state.items.is_empty() { Reason::NoEntries } else { blocked }));
                    let empty = state.items.is_empty();
                    let idle = crate::chain::stamp();
                    let _idle = Idle(idle, empty);
                    if empty {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                gaps::change(Change::Resume);
                (state.asked, state.next)
            };
            blocked = self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    fn look(&self, limit: u64) -> Reason {
        loop {
            if let Err(blocked) = self.step(limit) { return blocked; }
        }
    }

    /// Translate a ready entry without holding the scheduler's FIFO lock.
    fn prepare_parts(entry: Entry<W>) -> (Entry<Vec<W>>, usize) {
        let began = Instant::now();
        let Entry { number, queue, what, mark } = entry;
        let runs = usize::from(what.runs());
        let parts = what.unfold();
        STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        (Entry { number, queue, what: parts, mark }, runs)
    }

    fn commit_parts(state: &mut State<W>, at: usize, entry: Entry<Vec<W>>, runs: usize) {
        let Entry { number, queue, what: parts, mark } = entry;
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> Result<(), Reason> {
        let mut heads: Vec<(u64, usize, Option<W::Ask>)> = Vec::new();
        {
            let state = self.lock();
            for entry in state.items.iter().take_while(|entry| entry.number < limit) {
                if !heads.iter().any(|head| head.1 == entry.queue) {
                    heads.push((entry.number, entry.queue, entry.what.ask()));
                }
            }
        }
        let Some((number, _, _)) = heads.iter().find(|head| head.2.as_ref().is_none_or(W::met)) else {
            #[cfg(feature = "diagnostics")]
            let tracing = crate::timeline::on();
            #[cfg(not(feature = "diagnostics"))]
            let tracing = false;
            return Err(if cfg!(test) || gaps::enabled() || tracing {
                Reason::heads(heads.iter().map(|head| head.2.as_ref().map_or(Reason::Unknown, W::reason)))
            } else {
                Reason::Unknown
            });
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == *number) else {
                return Err(Reason::Unknown);
            };
            let Some(entry) = state.items.remove(at) else {
                return Err(Reason::Unknown);
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (`crate::heap_marks`).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let queue = entry.queue;
            let (parts, original_runs) = Self::prepare_parts(entry);
            let mut state = self.lock();
            let at = state.items.iter().position(|e| e.number > parts.number).unwrap_or(state.items.len());
            Self::commit_parts(&mut state, at, parts, original_runs);
            state.running = None;
            let retired = state.forget_if_drained(queue);
            drop(state);
            if retired {
                W::retired(queue);
            }
            self.moved.notify_all();
            return Ok(());
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        // Whether anything was taken along with it.
        let mut joined = false;
        while runs > 0 {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                if free {
                    let (parts, original_runs) = Self::prepare_parts(next);
                    Self::commit_parts(&mut self.lock(), at, parts, original_runs);
                    continue;
                }
                self.lock().items.insert(at, next);
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            match entry.what.take_along(what) {
                Ok(run) => {
                    joined = true;
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = self.lock().floor(entry.queue);
            entry.what.marked(mark.max(floor));
        }
        // The askings made ahead are kept by the line's number: one prepared
        // with others taken along (their numbers differ, some may have come
        // behind a wait) uses none.
        if crate::askline::on() {
            crate::askline::serving((!joined && runs > 0).then_some(entry.number));
            crate::askline::line_moved();
        }
        entry.what.go();
        if crate::askline::on() {
            crate::askline::serving(None);
        }
        let retired = {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
            state.forget_if_drained(entry.queue)
        };
        if retired {
            W::retired(entry.queue);
        }
        self.moved.notify_all();
        Ok(())
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence to reach the value. The line holds a
    /// reference to the fence (the title may release it meanwhile), and drops
    /// it when the wait is passed or the job is thrown away.
    Wait(crate::fence::FenceRef, u64),
    WaitX(crate::fence::FenceRef, u64),
    /// A part of a submission to the queue waits for a memory value.
    Value(QueueToken, crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(QueueToken, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(QueueToken, Recordings),
    /// A position in this queue's FIFO held open until the recording tail
    /// is published. Ready prefixes replace this entry ahead of the tail.
    Open(QueueToken, std::sync::Arc<crate::list::OpenSubmission>),
    /// Parts taken along with a submission ([`crate::host::joins`]) and their
    /// starting positions in the combined order.
    Joined(QueueToken, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>),
    /// A signal of the queue's (the fence is held, as for a wait).
    Signal(QueueToken, crate::fence::FenceRef, u64),
    GpuRemap(QueueToken, crate::gpu_va::Batch),
    Dma(QueueToken, Vec<crate::gpu_va::DmaRecording>),
    Present(super::PresentPacket, Option<std::sync::Arc<super::QueueLine>>),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(crate::fence::FenceRef, u64),
    MappingFollowup(QueueToken),
    MappingAdmission(QueueToken),
    NativeWorkAdmission(QueueToken),
    NativeMapping(usize),
    Value(crate::list::ValueWait, bool),
    Lists(Recordings),
    Open(std::sync::Arc<crate::list::OpenSubmission>),
    RecordingRetired(u64),
    ConditionalDepth(std::sync::Arc<crate::conditional_depth::Snapshot>),
    MeshSnapshot(std::sync::Arc<crate::bindless_snapshot::Snapshot>),
    PreviousPresent(u64),
}

impl Job {
    fn pending_native_mapping(&self) -> Option<usize> {
        let queue = match self {
            Job::Run(queue, ..) | Job::Lists(queue, ..) | Job::Open(queue, ..)
                if queue.kind.is_some_and(crate::list::native_compute) => return None,
            Job::Value(queue, _) | Job::Run(queue, ..) | Job::Lists(queue, ..)
            | Job::Open(queue, ..) | Job::Joined(queue, ..) => queue,
            _ => return None,
        };
        (queue.mapping_engine().is_some() && !crate::gpu_va::mapping_ready(queue.id)).then_some(queue.id)
    }

    fn pending_recording(&self) -> Option<u64> {
        let lists = match self {
            Job::Run(_, lists, _) | Job::Joined(_, lists, ..) => lists,
            _ => return None,
        };
        lists.iter().filter(|list| list.mesh_continuation().is_none())
            .filter_map(|list| list.host().pending_execution()).max()
    }
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        if let Some(queue) = self.pending_native_mapping() {
            return Some(Ask::NativeMapping(queue));
        }
        match self {
            Job::Wait(fence, value) | Job::WaitX(fence, value) => Some(Ask::Wait(fence.clone(), *value)),
            Job::Signal(queue, ..) if !queue.mapping_followup_ready() =>
                Some(Ask::MappingFollowup(*queue)),
            Job::Run(queue, ..) if queue.kind.is_some_and(crate::list::native_compute) && !queue.native_work_ready() =>
                Some(Ask::NativeWorkAdmission(*queue)),
            Job::Run(_, lists, _) | Job::Joined(_, lists, ..) => {
                super::conditional_pending(lists).map(Ask::ConditionalDepth)
                    .or_else(|| super::mesh_pending(lists).map(Ask::MeshSnapshot))
                    .or_else(|| self.pending_recording().map(Ask::RecordingRetired))
            }
            Job::Dma(queue, _) if !queue.native_work_ready() => Some(Ask::NativeWorkAdmission(*queue)),
            Job::GpuRemap(queue, _) if !queue.remap_ready() => Some(Ask::MappingAdmission(*queue)),
            Job::Present(packet, None) if !crate::gpu_va::mapping_ready(packet.shown.queue.id) =>
                Some(Ask::NativeMapping(packet.shown.queue.id)),
            Job::Present(packet, _) if packet.waiting_for_present() =>
                packet.order.as_ref().map(|order| Ask::PreviousPresent(order.0)),
            Job::Value(queue, wait) => Some(Ask::Value(*wait, queue.kind.is_some_and(crate::list::native_compute))),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            Job::Open(_, list) => Some(Ask::Open(list.clone())),
            _ => self.pending_recording().map(Ask::RecordingRetired),
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..) | Job::Open(..))
    }

    fn ask_ranges(&self, out: &mut Vec<(usize, usize)>) -> Option<bool> {
        let (lists, order) = match self {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => (lists, order),
            _ => return Some(false),
        };
        for &i in order {
            let list = lists.get(i)?;
            if list.mesh_continuation().is_none() && !crate::host::refresh_spans(list.host(), out) {
                return None;
            }
        }
        Some(true)
    }

    fn unfold(self) -> Vec<Self> {
        if let Job::Open(queue, ref recording) = self {
            let (segments, closed) = recording.take();
            let mut work = Vec::new();
            let mut prefix = Vec::new();
            for (waits, segment) in segments {
                if !waits.is_empty() {
                    if !prefix.is_empty() {
                        let order = (0..prefix.len()).collect();
                        work.push(Job::Run(queue, std::mem::take(&mut prefix), order));
                    }
                    work.extend(waits.into_iter().map(|wait| Job::Value(queue, wait)));
                }
                prefix.push(segment);
            }
            if !prefix.is_empty() {
                let order = (0..prefix.len()).collect();
                work.push(Job::Run(queue, prefix, order));
            }
            let count = work.iter().filter(|job| job.runs()).count() as u64;
            QUEUED.fetch_add(count, Relaxed);
            STATS[RUNS].fetch_add(count, Relaxed);
            if closed {
                QUEUED.fetch_sub(1, Relaxed);
            } else {
                work.push(self);
            }
            return work;
        }
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the line does what is before
        // the part behind the wait.)
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::heap_marks::on() {
            return true;
        }
        match self {
            Job::Value(_, wait) => wait.met(),
            _ => true,
        }
    }

    fn admit(&mut self) {
        if let Job::Present(packet, None) = self {
            packet.admit();
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::heap_marks::set_mark(mark);
    }

    fn retired(queue: usize) {
        crate::host::two_queues::retire(queue);
        super::retire_mapping_timeline(queue);
    }

    fn reason(ask: &Ask) -> Reason {
        match ask {
            Ask::Lists(recordings) => {
                #[cfg(feature = "diagnostics")]
                if crate::timeline::on() {
                    for r in recordings.iter().filter(|r| !r.done()) {
                        crate::timeline::point("lane awaiting recording", std::sync::Arc::as_ptr(r) as u64);
                    }
                }
                let _ = recordings;
                Reason::Recording
            }
            Ask::Wait(..) | Ask::MappingFollowup(..) | Ask::MappingAdmission(..) | Ask::NativeWorkAdmission(..) |
            Ask::RecordingRetired(_) | Ask::NativeMapping(_) | Ask::ConditionalDepth(_) | Ask::MeshSnapshot(_) => Reason::Fence,
            Ask::PreviousPresent(_) => Reason::Unknown,
            Ask::Open(..) => Reason::Recording,
            Ask::Value(..) => Reason::Value,
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            Ask::Wait(fence, value) => crate::fence::completed(fence.as_this()) >= *value,
            Ask::MappingFollowup(queue) => queue.mapping_followup_ready(),
            Ask::MappingAdmission(queue) => queue.remap_ready(),
            Ask::NativeWorkAdmission(queue) => queue.native_work_ready(),
            Ask::NativeMapping(id) => crate::gpu_va::mapping_ready(*id),
            Ask::Value(wait, strict) => super::value_met(wait, *strict),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
            Ask::Open(recording) => recording.ready(),
            Ask::RecordingRetired(number) => crate::host::submissions().1 >= *number,
            Ask::ConditionalDepth(proof) => proof.ready(),
            Ask::MeshSnapshot(proof) => proof.ready(),
            Ask::PreviousPresent(id) => super::PresentOrder::ready(*id),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..) | Job::Open(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        if next.pending_recording().is_some() || next.pending_native_mapping().is_some() {
            return Err(next);
        }
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        let (queue, count, lists) = match self {
            Job::Run(queue, lists, order) => (*queue, 1, (&*lists, &*order)),
            Job::Joined(queue, lists, order, parts) => (*queue, 1 + parts.len(), (&*lists, &*order)),
            _ => return Err(next),
        };
        if queue.kind.is_some_and(crate::list::native_compute) {
            return Err(next);
        }
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        let protected = |list: &crate::host::HostList| {
            let (prefix, suffix) = list.conditional_depth_parts();
            prefix.is_some() || suffix.is_some() || list.bindless_prefix().is_some()
        };
        if lists.0.iter().any(|list| list.mesh_continuation().is_some()) || hosts().any(protected) {
            return Err(next);
        }
        match &next {
            Job::Value(_, wait) => {
                let met = wait.met();
                let ahead = !met && crate::host::late_met_known(wait) == Some(true);
                if !met && !ahead && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    return Err(next);
                }
                // Met by a flight in the air: on a queue of its own the
                // submission would wait for it.
                if ahead && crate::host::two_queues::on() && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    crate::host::two_queues::value_passed(queue.id, wait);
                }
            }
            Job::Wait(fence, value) => {
                let value = *value;
                if crate::fence::completed(fence.as_this()) < value {
                    return Err(next);
                }
            }
            // A fence value is observable at its position on this queue. A
            // later submission can depend on another queue consuming it.
            Job::Signal(..) => return Err(next),
            Job::Run(next_queue, more, order) => {
                if queue.id != next_queue.id || queue.execution != next_queue.execution || queue.execution.chained() {
                    return Err(next);
                }
                if more.iter().any(|list| list.mesh_continuation().is_some()) {
                    return Err(next);
                }
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if runs.iter().copied().any(protected) {
                    return Err(next);
                }
                if count >= most || lists.1.len() + runs.len() > most_lists || !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) | Job::Open(..) | Job::WaitX(..) | Job::GpuRemap(..) | Job::Dma(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(crate::fence::FenceRef::none(), 0));
        let (queue, mut lists, mut order, mut parts) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new()),
            Job::Joined(queue, lists, order, parts) => (queue, lists, order, parts),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        if let Job::Run(_, more, then) = next {
            parts.push(order.len());
            order.extend(then.into_iter().map(|i| i + lists.len()));
            lists.extend(more);
            STATS[JOINED].fetch_add(1, Relaxed);
        }
        *self = Job::Joined(queue, lists, order, parts);
        Ok(run)
    }

    fn go(self) {
        let began = Instant::now();
        let stamp = crate::chain::stamp();
        let shown = match &self {
            Job::Present(packet, _) => Some(packet.shown.frame),
            _ => None,
        };
        let operation = match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            Job::GpuRemap(..) => "the line: a GPU VA remap",
            Job::Dma(..) => "the line: guest DMA commands",
            _ => "the line: a wait that is met",
        };
        let _doing = crate::timeline::span(operation);
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::WaitX(..) | Job::Lists(..) | Job::Open(..) => {}
            Job::Value(queue, wait) => crate::host::two_queues::value_passed(queue.id, &wait),
            Job::Run(queue, lists, order) => {
                super::begin_conditional(queue, &lists, &order);
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.address, || format!("RUN submission of {} lists (its thread's)", order.len()));
                if super::run_mesh_continuation(queue, &lists, &order) {
                    // This queue turn synchronously retires the guarded draw.
                } else if queue.kind.is_some_and(crate::list::native_compute) {
                    super::run_compute(queue, lists, order);
                } else {
                    let after = crate::host::two_queues::take_after(queue.id);
                    let number = crate::host::two_queues::for_title(queue.kind, after, || match crate::host::host() {
                        Some(host) => host.execute_late(lists, order, queue.direct_source()),
                        None => 0,
                    });
                    queue.note_direct_work(number);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.address, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let after = crate::host::two_queues::take_after(queue.id);
                let number = crate::host::two_queues::for_title(queue.kind, after, || match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts, queue.direct_source()),
                    None => 0,
                });
                queue.note_direct_work(number);
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
            }
            Job::Signal(queue, fence, value) => queue.finish_signal(fence.as_this(), value),
            Job::GpuRemap(queue, batch) => super::run_gpu_remap(queue, batch),
            Job::Dma(queue, lists) => super::run_dma(queue, lists),
            Job::Present(packet, sync_line) => {
                packet.issue();
                QUEUED.fetch_sub(1, Relaxed);
                if let Some(line) = sync_line {
                    super::finish_present(&line);
                }
            }
        }
        // (The mark was this submission's alone.)
        crate::heap_marks::set_mark(0);
        if stamp != 0 {
            crate::chain::job(stamp, shown);
        }
        let elapsed_us = began.elapsed().as_micros() as u64;
        STATS[BUSY].fetch_add(elapsed_us, Relaxed);
        if elapsed_us >= 10_000 && crate::host::submission_timing() {
            tracing::info!(operation, elapsed_us, queued = QUEUED.load(Relaxed), "slow submission worker job");
        }
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present; parts joined; what our thread spent taking the
/// lists of submissions whose translation was done out of the line.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Microseconds of [`Lane::unfold`] (the lists detached, new host lists
/// given to the title's lists), under the line's lock and not in [`BUSY`].
const UNFOLDING: usize = 11;

/// How many submissions may be in the line when a submit call returns
/// (`XORCIST_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("XORCIST_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`XORCIST_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("XORCIST_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`XORCIST_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("XORCIST_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("XORCIST_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(any(feature = "diagnostics", feature = "ab"))]
pub(super) fn leave() {
    LANE.finish_presents();
    LANE.drain();
}

fn started() -> bool {
    if !crate::host::late_free_present() || !super::cuts() {
        tracing::warn!("XORCIST_ASYNC_SUBMIT=1 needs late presents and lists cut at waits");
        return false;
    }
    start_worker()
}

/// The same issuer runs async jobs and ready sync presentations. Native
/// mapping/fence completion threads only enqueue the DXGI work.
fn start_worker() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_submit_core("xorcist-submit");
            crate::host::watch_pipe::ensure_started();
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("xorcist-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "guest submission worker started"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// [`Lane::waiting`] of the line ([`crate::askline`]).
pub(super) fn waiting_ranges(after: u64, most: usize) -> Vec<(u64, Vec<(usize, usize)>)> {
    LANE.waiting(after, most)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

pub(super) fn retire(queue: usize) {
    LANE.retire(queue);
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This], execution: ExecutionTag) {
    let queue = QueueToken { execution, ..queue_token(this) };
    crate::chain::title_submit(super::presented());
    let thin = crate::list::thin::on();
    let append_closed = |jobs: &mut Vec<Job>, closed: &[This]| {
        if thin {
            let recordings = crate::list::thin::submitted(closed);
            if !recordings.is_empty() {
                jobs.push(Job::Lists(queue, recordings));
            }
        } else {
            jobs.extend(jobs_of(queue, closed));
        }
    };
    let mut jobs = Vec::new();
    let mut first_closed = 0;
    for (index, &list) in lists.iter().enumerate() {
        if !crate::list::is_open(list) {
            continue;
        }
        append_closed(&mut jobs, &lists[first_closed..index]);
        let open = if thin { crate::list::thin::begin_open(list) } else { crate::list::begin_open(list) };
        super::track_open(this, &open);
        jobs.push(Job::Open(queue, open));
        first_closed = index + 1;
    }
    append_closed(&mut jobs, &lists[first_closed..]);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(jobs.iter().filter(|j| matches!(j, Job::Run(..))).count() as u64, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue.id, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(queue: QueueToken, lists: &[This]) -> Vec<Job> {
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = if queue.execution.chained() { 0 }
        else { lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len()) };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue.address, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::submission_address(l) {
                Some(address) => format!("{address:#x}"),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue {} kind {:?} pipe/index {:?} priority {} token {:#x} flags {:#x} lists {named:?} (the first {first} in one piece)",
            queue.id, queue.kind, queue.console_location, queue.priority, queue.execution.token, queue.execution.flags
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(|wait| Job::Value(queue, wait)));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal follows this guest queue's entries and their publication.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let queue = queue_token(this);
    LANE.push_behind(queue.id, !queue.mapping_followup_ready(),
        Job::Signal(queue, crate::fence::FenceRef::retain(fence), value), || queue.finish_signal(fence, value));
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(queue_token(this).id, always, Job::Wait(crate::fence::FenceRef::retain(fence), value), || {});
}

pub(super) fn wait_x(this: This, fence: This, value: u64) {
    // Test the fence at its place in this queue, after any prior signal.
    LANE.push_behind(queue_token(this).id, true, Job::WaitX(crate::fence::FenceRef::retain(fence), value), || {});
}

pub(super) fn gpu_remap(this: This, batch: crate::gpu_va::Batch) {
    let queue = queue_token(this);
    LANE.push_behind(queue.id, true, Job::GpuRemap(queue, batch), || {});
}

pub(super) fn dma(this: This, lists: Vec<crate::gpu_va::DmaRecording>) {
    let queue = queue_token(this);
    LANE.push_behind(queue.id, true, Job::Dma(queue, lists), || {});
}

/// Enqueue a retained presentation on its guest queue.
pub(super) fn present(packet: super::PresentPacket) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    let frame = packet.shown.frame;
    LANE.push(packet.shown.queue.id, [Job::Present(packet, None)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    let waited = began.elapsed().as_micros() as u64;
    STATS[AT_PRESENT].fetch_add(waited, Relaxed);
    crate::chain::present_gate(frame, waited);
}

pub(super) fn issue_ready_present(packet: super::PresentPacket, line: std::sync::Arc<super::QueueLine>) {
    if !start_worker() {
        crate::host::fail(format_args!("the submission worker could not issue a queued PresentX"));
    }
    QUEUED.fetch_add(1, Relaxed);
    LANE.push(packet.shown.queue.id, [Job::Present(packet, Some(line))]);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (XORCIST_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms, and {:.2} ms more taking translated lists out of the \
         line (under its lock); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; {:.1} of the \
         submissions were prepared together with the one before them (XORCIST_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(UNFOLDING),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[JOINED] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        /// Stands for its parts, which are known once the fence has the value.
        Folded(usize, u64, Vec<T>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) | &T::Folded(fence, value, _) => {
                    Some((fence, value))
                }
                _ => None,
            }
        }
        fn reason(_: &Self::Ask) -> Reason { Reason::Fence }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Folded(..))
        }
        fn folded(&self) -> bool {
            matches!(self, T::Folded(..))
        }
        fn unfold(self) -> Vec<T> {
            match self {
                T::Folded(_, _, parts) => parts,
                other => vec![other],
            }
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self) {
            match self {
                T::Folded(..) => unreachable!("a folded one is unfolded"),
                T::Wait(..) => {},
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn ask_ranges(&self, out: &mut Vec<(usize, usize)>) -> Option<bool> {
            match self {
                T::Run(name, _) => {
                    out.push((name.len() << 16, (name.len() << 16) + 1));
                    Some(true)
                }
                // Its steps held elsewhere.
                T::Slow(..) => None,
                _ => Some(false),
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    /// The askings made ahead in the line (`crate::askline`) are for the
    /// submissions that wait at nothing: not one behind a wait or behind
    /// parts not known yet in its queue, nor one whose steps cannot be read
    /// now; those of other queues are free.
    #[test]
    fn asked_ahead_are_the_submissions_behind_no_wait() {
        let lane: Lane<T> = Lane::new();
        let log: Log = Arc::default();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        // Never signaled.
        let fence = 0x7a5c_0001usize;
        lane.push(0, [T::Run("a", log.clone()), T::Wait(fence, 1), T::Run("bb", log.clone())]);
        lane.push(1, [T::Run("ccc", log.clone()), T::Slow("d", log.clone(), gate), T::Present("p", log.clone())]);
        lane.push(1, [T::Run("eeee", log.clone())]);
        lane.push(2, [T::Folded(fence, 1, vec![]), T::Run("fffff", log.clone())]);
        let waiting = lane.waiting(0, 8);
        let numbers: Vec<u64> = waiting.iter().map(|w| w.0).collect();
        // a (0), ccc (3), eeee (6); not bb (behind the wait), d (steps
        // held), fffff (behind parts not known).
        assert_eq!(numbers, vec![0, 3, 6]);
        assert_eq!(waiting[1].1, vec![(3 << 16, (3 << 16) + 1)]);
        // From a number on, and no more than asked for.
        assert_eq!(lane.waiting(1, 8).iter().map(|w| w.0).collect::<Vec<_>>(), vec![3, 6]);
        assert_eq!(lane.waiting(0, 1).iter().map(|w| w.0).collect::<Vec<_>>(), vec![0]);
    }

    thread_local! {
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// (Ported from Belobug/Xorcist-Belobug-AMD 673be0e.) A submission is
    /// done with the mark taken when it was put in the line, or, behind a
    /// wait of its queue, at least the one taken when that wait went (what
    /// is behind a wait may be written only before it is met); one taken
    /// along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    #[test]
    fn a_guest_signal_keeps_its_position_between_joinable_runs() {
        const CHILD: &str = "XORCIST_TEST_QUEUE_SIGNAL_BOUNDARY";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "queue::behind::tests::a_guest_signal_keeps_its_position_between_joinable_runs"])
                .env(CHILD, "1")
                .env("XORCIST_JOIN_PARTS", "2")
                .env("XORCIST_WIDE_REFRESH", "1")
                .env("XORCIST_REFRESH_AHEAD", "1")
                .env("XORCIST_LIGHT_REFRESH", "1")
                .env("XORCIST_LATE_WAIT", "0")
                .output()
                .unwrap();
            assert!(output.status.success(), "signal ordering failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }

        // Use the production Lane and Job policies without a device. The
        // empty runs are joinable and each still has its own queue position.
        assert_eq!(crate::host::joins().0, 2);
        let queue = queue_token(std::ptr::null());
        let signal = fence();
        let lane = Lane::new();
        QUEUED.store(2, Relaxed);
        lane.push(queue.id, [
            Job::Run(queue, Vec::new(), Vec::new()),
            Job::Signal(queue, crate::fence::FenceRef::retain(signal as This), 1),
            Job::Run(queue, Vec::new(), Vec::new()),
        ]);
        assert_eq!(lane.step(u64::MAX), Ok(()));
        assert_eq!(QUEUED.load(Relaxed), 1);
        assert_eq!(value(signal), 0);

        assert_eq!(lane.step(u64::MAX), Ok(()));
        assert_eq!(value(signal), 1);
        assert_eq!(QUEUED.load(Relaxed), 1, "the later run is still queued");

        assert_eq!(lane.step(u64::MAX), Ok(()));
        assert_eq!(QUEUED.load(Relaxed), 0);
        assert!(lane.lock().items.is_empty());
    }

    #[test]
    fn a_delayed_fence_reports_its_head_until_the_producer_finishes() {
        let lane = Lane::new();
        let f = fence();
        let log: Log = Default::default();
        lane.push(1, [T::Wait(f, 2), T::Run("after", log.clone())]);
        assert_eq!(lane.look(u64::MAX), Reason::Fence);
        assert!(log.lock().unwrap().is_empty());
        lane.push(2, [T::Signal(f, 2, log.clone())]);
        lane.look(u64::MAX);
        assert!(lane.lock().items.is_empty());
        assert_eq!(*log.lock().unwrap(), ["signal 2", "after"]);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    #[test]
    fn reused_address_does_not_inherit_the_released_queues_wait_or_type() {
        let create = |kind| {
            let desc = super::super::QueueDesc { kind, priority: 0, flags: 0, nodes: 1 };
            let mut queue = std::ptr::null();
            assert_eq!(super::super::create(std::ptr::null(), &desc, &super::super::QUEUE_IIDS[0], &mut queue), super::super::S_OK);
            queue
        };
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let old_this = create(2);
        let old = queue_token(old_this);
        lane.push(old.id, [T::Wait(f, 1), T::Run("old", log.clone())]);
        assert_eq!(super::super::release(old_this), 0);
        lane.retire(old.id);

        let new_this = create(0);
        // Force the observable address reuse independently of the allocator.
        let new = QueueToken { address: old.address, ..queue_token(new_this) };
        assert_ne!(old.id, new.id);
        assert_eq!((old.kind, new.kind), (Some(2), Some(0)));
        lane.push(new.id, [T::Run("new", log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["new"]);
        assert!(lane.lock().retired.contains(&old.id));

        lane.push(new.id, [T::Signal(f, 1, log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["new", "signal 1", "old"]);
        let state = lane.lock();
        assert!(!state.retired.contains(&old.id));
        assert!(!state.floors.iter().any(|&(id, _)| id == old.id));
        assert_eq!(super::super::release(new_this), 0);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d"],
            "{:?}",
            lane.lock().items.len()
        );
        crate::fence::set(f as This, 9);
        look(&lane);
        assert_eq!(&log.lock().unwrap()[3..], ["held", "present", "next frame+later"]);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    #[test]
    fn present_preserves_an_unsatisfied_wait_on_another_queue() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.push(2, [T::Wait(f, 9), T::Run("held", log.clone())]);
        lane.push(1, [T::Present("present", log.clone()), T::Run("next frame", log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["present", "next frame"]);
        crate::fence::set(f as This, 9);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["present", "next frame", "held"]);
    }

    #[test]
    fn present_cannot_pass_an_untranslated_submission_on_its_queue() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.push(1, [T::Folded(f, 1, vec![T::Run("lists", log.clone())])]);
        lane.push(1, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(log.lock().unwrap().is_empty());
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["lists", "present"]);
    }
    #[test]
    fn a_strict_wait_holds_its_present_without_stalling_an_independent_queue() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let gate = fence();
        let folded_gate = fence();
        lane.push(1, [T::Wait(gate, 2), T::Present("dependent present", log.clone())]);
        lane.push(2, [T::Present("independent present", log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["independent present"]);
        lane.push(3, [T::Folded(folded_gate, 1, vec![T::Run("folded", log.clone())])]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["independent present"]);
        crate::fence::set(gate as This, 2);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["independent present", "dependent present"]);
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
