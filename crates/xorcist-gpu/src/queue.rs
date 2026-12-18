//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(windows)]
use std::sync::atomic::AtomicU8;
#[cfg(windows)]
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::{PAGEABLE_IIDS, PageMapping, PageSource};

#[cfg(windows)]
mod behind;
#[cfg(windows)]
mod segment;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    #[cfg(all(windows, feature = "diagnostics"))]
    console_location: Option<(u32, u32)>,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: Arc<QueueLine>,
    #[cfg(windows)]
    open: Mutex<Vec<std::sync::Weak<crate::list::OpenSubmission>>>,
    #[cfg(windows)]
    id: usize,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// The identity and type retained by deferred work. The numeric address is
/// kept for diagnostics only, since another COM queue may reuse it.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct QueueToken {
    id: usize,
    kind: Option<u32>,
    #[cfg(any(test, feature = "diagnostics"))]
    address: usize,
    #[cfg(feature = "diagnostics")]
    console_location: Option<(u32, u32)>,
    priority: i32,
    execution: ExecutionTag,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExecutionTag {
    token: u64,
    flags: u32,
}

impl ExecutionTag {
    fn chained(self) -> bool {
        self.flags & 2 != 0
    }
}

#[cfg(windows)]
fn queue_token(this: This) -> QueueToken {
    if this.is_null() {
        return QueueToken {
            id: 0, kind: None,
            #[cfg(any(test, feature = "diagnostics"))]
            address: 0,
            #[cfg(feature = "diagnostics")]
            console_location: None,
            priority: 0, execution: Default::default(),
        };
    }
    let q = queue(this);
    QueueToken { id: q.id, kind: Some(q.kind),
        #[cfg(any(test, feature = "diagnostics"))]
        address: this as usize,
        #[cfg(feature = "diagnostics")]
        console_location: q.console_location,
        priority: q.desc.priority, execution: Default::default() }
}

#[cfg(windows)]
fn next_queue_id() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .expect("queue identities exhausted")
}

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence to reach the value. It holds a
    /// reference to the fence: the title may release it before the wait is
    /// passed.
    Wait(crate::fence::FenceRef, u64),
    /// Full-engine WaitX. Present recovery may never pass it.
    WaitX(crate::fence::FenceRef, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>, RunPreparation),
    /// The issuer dropped the command lock to prepare this checked Draw.
    PreparingMesh,
    MeshRetirement(Box<crate::list::MeshRetirement>, Vec<crate::list::Detached>),
    Open(Arc<crate::list::OpenSubmission>),
    /// A signal of the queue's, due after what it holds before it (the fence
    /// is held as for a wait).
    Signal(crate::fence::FenceRef, u64),
    Present(Option<PresentPacket>),
    GpuRemap(crate::gpu_va::Batch),
    Dma(Vec<crate::gpu_va::DmaRecording>),
}

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum RunPreparation { Separate, MayGroup, Protected }

// SAFETY: what a line holds is host lists and the title's blocks and state
// that go with them. A line is reached only under its mutex, and the host
// objects are free-threaded: the thread that releases the line (ours or the
// title's) is not the one that filled it.
#[cfg(windows)]
unsafe impl Send for Held {}

/// A queue's line: what it holds, and whether the queue is gone. The line
/// is shared: whoever
/// runs what the line holds takes its own reference to it first, so a title
/// that releases the queue meanwhile cannot leave that thread reading freed
/// memory. A retired line keeps the work already accepted from the title.
#[cfg(windows)]
#[derive(Default)]
struct QueueLine {
    commands: Mutex<Vec<Held>>,
    retired: AtomicBool,
    drain_state: AtomicU8,
}

#[cfg(windows)]
impl QueueLine {
    /// A busy line keeps its issuer. A concurrent notification leaves a
    /// request for that issuer to check its head again before going idle.
    fn drain(&self, mut issue_ready: impl FnMut() -> bool) -> bool {
        const IDLE: u8 = 0;
        const ISSUING: u8 = 1;
        const REQUESTED: u8 = 2;

        if self.drain_state.swap(REQUESTED, Ordering::AcqRel) != IDLE {
            return false;
        }
        let mut moved = false;
        loop {
            self.drain_state.swap(ISSUING, Ordering::AcqRel);
            moved |= issue_ready();
            if self.drain_state.compare_exchange(ISSUING, IDLE, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return moved;
            }
        }
    }
}

/// The queues that hold something and their retained lines.
#[cfg(windows)]
static WAITING: Mutex<Vec<(QueueToken, Arc<QueueLine>)>> = Mutex::new(Vec::new());

/// Last Direct flight by guest queue, for guest fence publication and for
/// Compute/Copy queues crossing back to their native timeline.
#[cfg(windows)]
static GUEST_DIRECT: std::sync::LazyLock<Mutex<std::collections::BTreeMap<usize, u64>>> =
    std::sync::LazyLock::new(Mutex::default);

#[cfg(windows)]
fn retire_mapping_timeline(id: usize) {
    lock(&GUEST_DIRECT).remove(&id);
    crate::gpu_va::retire_mapping_lane(id);
}

/// Puts the queue `this` among those that hold something.
#[cfg(windows)]
fn register(this: This) {
    let line = &queue(this).held;
    let mut waiting = lock(&WAITING);
    if !waiting.iter().any(|(_, other)| Arc::ptr_eq(other, line)) {
        waiting.push((queue_token(this), line.clone()));
    }
}

#[cfg(windows)]
fn unregister(line: &Arc<QueueLine>) {
    lock(&WAITING).retain(|(_, other)| !Arc::ptr_eq(other, line));
}

/// The last release of the queue retires its shell. Accepted work on a
/// registered line and its native timeline outlive that shell.
#[cfg(windows)]
impl Drop for Queue {
    fn drop(&mut self) {
        self.held.retired.store(true, Ordering::Release);
        if behind::on() {
            behind::retire(self.id);
        } else {
            let registered = lock(&WAITING).iter().any(|(_, line)| Arc::ptr_eq(line, &self.held));
            if !registered {
                retire_mapping_timeline(self.id);
            }
        }
    }
}

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `XORCIST_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `XORCIST_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    split() && *ON.get_or_init(|| std::env::var_os("XORCIST_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// The queue issuer owns both the ready prefix and the later segments.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This], execution: ExecutionTag) {
    let parts = crate::list::detach_parts(lists);
    let preparation = if execution == ExecutionTag::default() { RunPreparation::MayGroup } else { RunPreparation::Separate };
    let queue = queue(this);
    {
        let mut held = lock(&queue.held.commands);
        for (waits, lists, order) in parts {
            held.extend(waits.into_iter().map(Held::Value));
            held.push(Held::Run(lists, order, preparation));
        }
    }
    register(this);
    queue.held.drain(|| drain_queue(queue_token(this), &queue.held));
    release_held();
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held.commands).is_empty() && crate::gpu_va::mapping_ready(queue(this).id) {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::submission_address(l) {
                Some(address) => format!("{address:#x}"),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        host.execute_guest_direct(&lists[..cut], queue_token(this).direct_source());
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = (from + 1..lists.len())
                .find(|&i| !by[i].is_empty())
                .unwrap_or(lists.len());
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order, RunPreparation::Separate));
            from = to;
        }
        lock(&queue(this).held.commands).extend(pieces);
        register(this);
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held();
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held.commands);
    if held.is_empty() && crate::gpu_va::mapping_ready(queue(this).id) {
        return false;
    }
    held.push(what());
    drop(held);
    register(this);
    true
}

/// Drain the runnable prefix of each guest queue after a dependency may have moved.
#[cfg(windows)]
pub(crate) fn release_held() {
    if behind::on() {
        // What queues stand at is looked at by the thread that runs them.
        behind::wake();
        return;
    }
    let _looking = crate::timeline::span("looking at what queues hold");
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for (q, line) in queues {
            moved |= line.drain(|| drain_queue(q, &line));
        }
        if !moved {
            break;
        }
    }
}

#[cfg(windows)]
fn drain_queue(q: QueueToken, line: &Arc<QueueLine>) -> bool {
    // This issuer owns the queue's runnable prefix, including any
    // host submission it makes. Other queues have their own issuer.
    let mut held = lock(&line.commands);
    let mut issued = false;
    let native_compute = q.kind.is_some_and(crate::list::native_compute);
    loop {
        if let Some(Held::MeshRetirement(retirement, _)) = held.first_mut() && !retirement.ready() {
            break;
        }
        match held.first() {
            None => break,
            Some(Held::PreparingMesh) => break,
            Some(Held::MeshRetirement(..)) => {}
            Some(Held::Run(..)) if native_compute && !q.native_work_ready() => break,
            Some(Held::Run(lists, ..)) if pending_run(lists).is_some() => break,
            Some(entry) if !(matches!(entry, Held::GpuRemap(_) | Held::Dma(_))
                || native_compute && matches!(entry, Held::Run(..) | Held::Open(..))) && !crate::gpu_va::mapping_ready(q.id) => break,
            Some(Held::Wait(fence, value))
                if crate::fence::completed(fence.as_this()) < *value =>
            {
                break;
            }
            Some(Held::WaitX(fence, value)) if crate::fence::completed(fence.as_this()) < *value => break,
            Some(Held::Value(wait)) if !value_met(wait, native_compute) => break,
            Some(Held::Signal(..)) if !q.mapping_followup_ready() => break,
            Some(Held::GpuRemap(..)) if !q.remap_ready() => break,
            Some(Held::Dma(..)) if !q.native_work_ready() => break,
            Some(Held::Open(open)) if !open.ready() => break,
            Some(Held::Present(Some(packet))) if packet.waiting_for_present() => break,
            Some(_) => {}
        }
        if let Some(Held::Present(packet)) = held.first_mut() {
            // Keep the FIFO position occupied, but let producers append
            // while the submission worker owns the DXGI work.
            let Some(packet) = packet.take() else { break };
            drop(held);
            behind::issue_ready_present(packet, line.clone());
            return true;
        }
        match held.remove(0) {
            Held::Wait(..) | Held::WaitX(..) => {}
            Held::Open(open) => {
                let (parts, closed) = open.take_parts();
                let mut work = Vec::new();
                for (waits, lists, order) in parts {
                    work.extend(waits.into_iter().map(Held::Value));
                    work.push(Held::Run(lists, order, RunPreparation::Separate));
                }
                if !closed {
                    work.push(Held::Open(open));
                }
                held.splice(..0, work);
            }
            Held::Value(..) => {}
            Held::PreparingMesh => unreachable!("a preparation occupies the front until its issuer publishes retirement"),
            Held::MeshRetirement(retirement, _owner) => retirement.finish(),
            Held::Run(mut lists, mut order, preparation) => {
                let draw = if preparation == RunPreparation::Protected {
                    assert!(order.iter().copied().eq(0..lists.len()) && lists.len() >= 2);
                    Some(lists[0].mesh_continuation().expect("protected segment head"))
                } else {
                    mesh_continuation_for(q, &lists, &order)
                };
                if let Some(draw) = draw {
                    let host = crate::host::host().expect("mesh continuation host");
                    // Resolving dependent selectors can submit GPU work and
                    // wait for its results. Keep this FIFO position reserved
                    // while allowing producers to append to it in parallel.
                    held.insert(0, Held::PreparingMesh);
                    drop(held);
                    let rest = if preparation == RunPreparation::Protected { &lists[1..] } else { &[][..] };
                    let mut retirement = draw.issue(host, q.id, rest, |recorded| {
                        let owner = rest.last().unwrap_or(&lists[order[0]]);
                        take_selector_packet(&mut lock(&line.commands), q, owner, recorded)
                    });
                    if let Some(submission) = retirement.shared_submission() {
                        q.note_direct_work(submission);
                    } else if retirement.can_pipeline() && !retirement.ready() {
                        // Keep the original guarded command at the head of the FIFO.
                        // Issue only the next private snapshot. Its ordinary issue path
                        // sees the head's submitted writes and waits if its inputs depend
                        // on their CPU publication. No successor Draw goes out here.
                        let next = take_private_selector_tail(&mut lock(&line.commands), q, &lists[order[0]], None);
                        if let Some(next) = next {
                            let submission = crate::host::two_queues::for_title(q.kind, 0,
                                || host.execute_late(vec![next], vec![0], q.direct_source()));
                            q.note_direct_work(submission);
                            retirement.note_pipelined_prefix(submission);
                        }
                    }
                    held = lock(&line.commands);
                    let Some(front @ Held::PreparingMesh) = held.first_mut() else {
                        crate::host::fail(format_args!("the guest queue lost its checked Draw preparation"));
                    };
                    *front = Held::MeshRetirement(Box::new(retirement), lists);
                    issued = true;
                    continue;
                }
                let parts = if preparation == RunPreparation::MayGroup && q.kind == Some(0)
                    && crate::host::late()
                {
                    group_ready_parts(&mut held, &mut lists, &mut order, crate::host::joins())
                } else {
                    Vec::new()
                };
                begin_conditional(q, &lists, &order);
                #[cfg(feature = "diagnostics")]
                crate::capture::op(q.address, || {
                    format!(
                        "RUN held submission of {} lists",
                        order.len()
                    )
                });
                // Diagnostics: the part behind this one stands at
                // waits that are met already, so the two could have
                // been one host submission (one wait for the card,
                // each range shaders write compared once).
                #[cfg(feature = "diagnostics")]
                {
                    let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                    if waits > 0
                        && matches!(held.get(waits), Some(Held::Run(..)))
                        && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                    {
                        crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                    }
                }
                if native_compute {
                    run_compute(q, lists, order);
                } else if crate::host::late()
                    && let Some(host) = crate::host::host()
                {
                    // Not waited for: the host keeps the lists
                    // until they are settled.
                    let number = crate::host::two_queues::for_title(q.kind, 0, || host.execute_parts(lists, order, &parts, q.direct_source()));
                    q.note_direct_work(number);
                } else {
                    let ran = {
                        let runs: Vec<&crate::host::HostList> =
                            order.iter().map(|&i| lists[i].host()).collect();
                        match crate::host::host() {
                            Some(host) => {
                                host.execute_direct(&runs, q.direct_source());
                                true
                            }
                            None => false,
                        }
                    };
                    // They have run: their host lists are used again.
                    if ran {
                        crate::list::recycle(lists, &order);
                    }
                }
            }
            // Behind what was sent to the card and not waited
            // for, if anything was.
            Held::Signal(fence, value) => {
                q.finish_signal(fence.as_this(), value);
            }
            Held::Present(_) => unreachable!("Present is issued with the queue mutex released"),
            Held::GpuRemap(batch) => run_gpu_remap(q, batch),
            Held::Dma(lists) => run_dma(q, lists),
        }
        issued = true;
    }
    if held.is_empty() {
        // Keep emptiness and removal atomic with respect to producers.
        // A producer that appends after this will register a fresh entry.
        unregister(line);
        if line.retired.load(Ordering::Acquire) {
            retire_mapping_timeline(q.id);
        }
    }
    issued
}

/// Build only complete prefix/marker/continuation triples. No guest
/// synchronisation item is moved. Once the snapshots have landed, the
/// continuations are consumed together in the exact original order.
#[cfg(windows)]
fn take_selector_packet(
    held: &mut Vec<Held>, queue: QueueToken, owner: &crate::list::Detached, recorded: &[crate::host::HostList],
) -> Vec<crate::list::Detached> {
    let last = recorded.last().expect("protected command");
    if !crate::asked_for!("XORCIST_QUEUE_PACKETS") || crate::list::thin::on() {
        return take_private_selector_tail(held, queue, owner, Some(last)).into_iter().collect();
    }
    // Only the private prefixes join the preceding submission. The
    // protected packet begins at the first *next* Draw. Its attachment
    // contract is independent of the PSO that submitted the prefixes.
    // Every preceding producer must still admit every private read.
    let mixed = crate::asked_for!("XORCIST_QUEUE_MIXED_PSO");
    let mut targets = owner.mesh_continuation().and_then(|draw| draw.packet_targets());
    let mut count = 0;
    for triple in held[1..].chunks_exact(3).take(8) {
        let [Held::Run(inputs, order, _), Held::Value(marker), Held::Run(draws, more, _)] = triple else { break };
        if !marker.selector_boundary() || inputs.len() != 1 || order.as_slice() != [0]
            || draws.len() != 1 || more.as_slice() != [0] || !owner.shares_recording(&inputs[0])
            || !inputs[0].paired_continuation(&draws[0]) || pending_run(inputs).is_some()
        { break }
        let Some(candidate) = draws[0].mesh_continuation().and_then(|draw| draw.packet_targets()) else { break };
        if mixed && count == 0 && targets.is_some() {
            targets = Some(candidate);
        } else if targets.as_ref() != Some(&candidate) {
            selector_batch_refused("packet attachment or pipeline boundary");
            break;
        }
        let Some(key) = &targets else { break };
        let prefix = inputs[0].host();
        if !prefix.packet_input(key.mapped) {
            selector_batch_refused("packet needs non-buffer prefix");
            break;
        }
        if recorded.iter().any(|head| !(head.can_share_selector_fence(prefix)
            || key.mapped && head.packet_depth_input(prefix))) {
            selector_batch_refused("packet prefix crosses write");
            break;
        }
        count += 1;
    }
    if count < 2 {
        // A final singleton also passed the full all-producer test above.
        // Leave its own marker and continuation in the ordinary FIFO.
        if mixed && count == 1 && recorded.len() > 1 {
            let Held::Run(inputs, order, _) = held.remove(1) else { unreachable!() };
            begin_conditional(queue, &inputs, &order);
            return inputs;
        }
        if recorded.len() > 1 { return Vec::new() }
        return take_private_selector_tail(held, queue, owner, Some(last)).into_iter().collect();
    }
    let mut prefixes = Vec::with_capacity(count);
    let mut continuations = Vec::with_capacity(count);
    let mut entries = held.drain(1..1 + 3 * count);
    for _ in 0..count {
        let Some(Held::Run(inputs, order, _)) = entries.next() else { unreachable!() };
        let Some(Held::Value(marker)) = entries.next() else { unreachable!() };
        let Some(Held::Run(draws, _, _)) = entries.next() else { unreachable!() };
        assert!(marker.selector_boundary());
        begin_conditional(queue, &inputs, &order);
        prefixes.extend(inputs);
        continuations.extend(draws);
    }
    drop(entries);
    held.insert(1, Held::Run(continuations, (0..count).collect(), RunPreparation::Protected));
    prefixes
}

#[cfg(windows)]
fn take_private_selector_tail(
    held: &mut Vec<Held>, queue: QueueToken, owner: &crate::list::Detached, recorded: Option<&crate::host::HostList>,
) -> Option<crate::list::Detached> {
    // The following prefix must be an adjacent part of the same recording.
    // A guest wait, signal, other Execute or arbitrary drawing between the
    // two operations must keep its original FIFO position.
    let Some(Held::Run(lists, order, _)) = held.get(1) else {
        selector_batch_refused("queue boundary");
        return None;
    };
    if !can_append_selector_tail(queue, owner, recorded, lists, order, &held[2..]) { return None }
    let Held::Run(mut lists, order, _) = held.remove(1) else { unreachable!("private selector tail changed under the queue lock"); };
    begin_conditional(queue, &lists, &order);
    lists.pop()
}

#[cfg(windows)]
fn can_append_selector_tail(
    queue: QueueToken, owner: &crate::list::Detached, recorded: Option<&crate::host::HostList>,
    lists: &[crate::list::Detached], order: &[usize], following: &[Held],
) -> bool {
    if order.len() != 1 || lists.len() != 1 {
        selector_batch_refused("multiple native lists");
        return false;
    }
    let next = &lists[order[0]];
    let refusal = if next.mesh_continuation().is_some() { "continuation" }
        else if !owner.shares_recording(next) { "recording boundary" }
        else if pending_run(lists).is_some() { "pending dependency" }
        else if let Some(reason) = next.host().private_selector_refusal() { reason }
        else if recorded.is_none() && !next.host().selector_prefix_reads_declared_spans() { "late texture upload spans" }
        else if recorded.is_none() && !next.host().selector_prefix_has_completed_depth(queue.direct_source()) {
            "depth producer has not landed"
        }
        else if let Some(list) = recorded && !list.can_share_selector_fence(next.host()) {
            if crate::asked_for!("XORCIST_QUEUE_SEGMENTS") {
                match segment::compile_depth_link(list, next, following) {
                    Ok(()) => return true,
                    Err(reason) => reason,
                }
            } else { "overlapping or published writes" }
        }
        else { return true };
    selector_batch_refused(refusal);
    false
}

#[cfg(windows)]
pub(crate) fn selector_batch_refused(reason: &str) {
    #[cfg(feature = "diagnostics")]
    if crate::asked_for!("XORCIST_EXECUTION_TRACE") && crate::asked_for!("XORCIST_BINDLESS_BATCH_PREFIX") {
        tracing::info!(target: "xorcist_gpu::selector_batch", reason, "selector prefix cannot share guarded submission");
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = reason;
}

/// Share CPU preparation across adjacent, ready submissions. The part offsets
/// keep each guest Execute at its original native submission boundary.
#[cfg(windows)]
fn group_ready_parts(
    held: &mut Vec<Held>, lists: &mut Vec<crate::list::Detached>, order: &mut Vec<usize>,
    (most_parts, most_lists): (usize, usize),
) -> Vec<usize> {
    if most_parts < 2 || order.is_empty() || !plain_preparation(lists) {
        return Vec::new();
    }
    let mut parts = Vec::new();
    while parts.len() + 1 < most_parts {
        let Some(Held::Run(next, next_order, RunPreparation::MayGroup)) = held.first() else { break; };
        if next_order.is_empty() || order.len() + next_order.len() > most_lists
            || !plain_preparation(next) || prior_execution(next).is_some()
        {
            break;
        }
        let next_recordings: Vec<_> = next_order.iter().map(|&index| next[index].host()).collect();
        if !crate::host::joinable(order.iter().map(|&index| lists[index].host()), &next_recordings) {
            break;
        }
        let Held::Run(more, then, _) = held.remove(0) else { unreachable!("ready part changed under the queue lock"); };
        parts.push(order.len());
        let first = lists.len();
        order.extend(then.into_iter().map(|index| first + index));
        lists.extend(more);
    }
    if !parts.is_empty() {
        crate::timeline::point("prepared adjacent Direct submissions", parts.len() as u64 + 1);
    }
    parts
}

#[cfg(windows)]
fn plain_preparation(lists: &[crate::list::Detached]) -> bool {
    lists.iter().all(|list| list.mesh_continuation().is_none() && list.host().allows_early_preparation())
}

#[cfg(windows)]
fn finish_present(line: &Arc<QueueLine>) {
    {
        let mut held = lock(&line.commands);
        assert!(matches!(held.first(), Some(Held::Present(None))));
        held.remove(0);
    }
    release_held();
}

/// Before a submission of ours that is waited for, or a wait for flights by
/// a thread of the title's: what the title gave its queues before goes to the
/// card first ([`behind`]).
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind::on() {
        behind::drain();
    }
}

/// Whether submissions go into the line of a thread of ours ([`behind`]).
#[cfg(windows)]
pub(crate) fn line_on() -> bool {
    behind::on()
}

/// Lists in the line may have been translated ([`crate::list::thin`]).
#[cfg(windows)]
pub(crate) fn line_moved() {
    behind::wake();
}

/// This thread does work the line waits for: it does not wait for the line.
#[cfg(windows)]
pub(crate) fn no_drain_here() {
    behind::no_drain_here();
}

/// The submissions waiting in the line that may be asked for ahead
/// ([`crate::askline`]), numbered `after` or later, `most` at most.
#[cfg(windows)]
pub(crate) fn waiting_ranges(after: u64, most: usize) -> Vec<(u64, Vec<(usize, usize)>)> {
    behind::waiting_ranges(after, most)
}

/// Submissions the title made that the host has not begun ([`behind`]).
#[cfg(windows)]
pub(crate) fn queued() -> u64 {
    behind::queued()
}

/// For the frame-rate line.
#[cfg(windows)]
pub(crate) fn behind_line(frames: f64) {
    census_line(frames);
    if behind::on() {
        crate::list::thin::line(frames);
        behind::line(frames);
    }
}

/// Whether each queue's submissions are counted for the frame-rate line
/// (`XORCIST_QUEUE_CENSUS=1`): how much of its work the title gives its
/// compute and copy queues, which all run on our one direct queue.
fn census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_QUEUE_CENSUS").is_some_and(|v| v == "1"))
}

/// The queues the title submitted to, in the order it first did: address,
/// kind, then submissions and lists since the last line.
/// shortcut: a queue let go of keeps its row, and one made later at the
/// same address is counted in it.
#[cfg(windows)]
static CENSUS: std::sync::Mutex<Vec<(usize, u32, u64, u64)>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn count_submission(this: This, lists: u32) {
    let mut rows = lock(&CENSUS);
    let at = this as usize;
    match rows.iter_mut().find(|r| r.0 == at) {
        Some(row) => {
            row.2 += 1;
            row.3 += u64::from(lists);
        }
        None => rows.push((at, queue(this).kind, 1, u64::from(lists))),
    }
}

fn kind_name(kind: u32) -> String {
    match kind {
        0 => "direct".into(),
        2 => "compute".into(),
        3 => "copy".into(),
        k => format!("kind {k}"),
    }
}

#[cfg(windows)]
fn census_line(frames: f64) {
    if !census() {
        return;
    }
    let mut rows = lock(&CENSUS);
    let each: Vec<String> = rows
        .iter_mut()
        .enumerate()
        .map(|(i, r)| {
            let (submissions, lists) = (std::mem::take(&mut r.2), std::mem::take(&mut r.3));
            format!(
                "{} {i} {:.1} submissions {:.1} lists",
                kind_name(r.1),
                submissions as f64 / frames,
                lists as f64 / frames
            )
        })
        .collect();
    tracing::info!("the title's queues per frame (XORCIST_QUEUE_CENSUS=1): {}", each.join(", "));
}

#[cfg(windows)]
enum PendingRun {
    ConditionalDepth(Arc<crate::conditional_depth::Snapshot>),
    SelectorSnapshot(Arc<crate::bindless_snapshot::Snapshot>),
    PriorExecution(u64),
}

#[cfg(windows)]
impl PendingRun {
    fn ready(&self) -> bool {
        match self {
            Self::ConditionalDepth(proof) => proof.ready(),
            Self::SelectorSnapshot(proof) => proof.ready(),
            Self::PriorExecution(number) => crate::host::submissions().1 >= *number,
        }
    }
}

/// A replay leases the same closed recording. Keep its guest queue runnable
/// only after the previous submission releases the native storage it uses.
#[cfg(windows)]
fn prior_execution(lists: &[crate::list::Detached]) -> Option<u64> {
    lists.iter().filter(|list| list.mesh_continuation().is_none())
        .filter_map(|list| list.host().pending_execution()).max()
}

/// Direct and Thin use the same dependencies for a closed run or a published
/// open prefix. The host still validates mutable bindings at native issue.
#[cfg(windows)]
fn pending_run(lists: &[crate::list::Detached]) -> Option<PendingRun> {
    let conditional = lists.iter().filter(|list| list.mesh_continuation().is_none())
        .find_map(|list| list.host().conditional_depth_parts().1.filter(|proof| !proof.ready()));
    let selector = || lists.iter().filter_map(crate::list::Detached::mesh_continuation)
        .find_map(crate::list::MeshContinuation::waiting_for_snapshot);
    conditional.map(PendingRun::ConditionalDepth)
        .or_else(|| selector().map(PendingRun::SelectorSnapshot))
        .or_else(|| prior_execution(lists).map(PendingRun::PriorExecution))
}

#[cfg(windows)]
fn mesh_continuation_for<'a>(q: QueueToken, lists: &'a [crate::list::Detached], order: &[usize]) -> Option<&'a crate::list::MeshContinuation> {
    let draw = lists.iter().find_map(crate::list::Detached::mesh_continuation)?;
    if q.kind != Some(0) || order.len() != 1 {
        crate::host::fail(format_args!("protected mesh continuation must occupy one guest Direct segment"));
    }
    Some(draw)
}

#[cfg(windows)]
fn run_mesh_continuation(q: QueueToken, lists: &[crate::list::Detached], order: &[usize]) -> bool {
    let Some(draw) = mesh_continuation_for(q, lists, order) else { return false };
    let host = crate::host::host().expect("mesh continuation host");
    draw.execute(host, q.id);
    true
}

#[cfg(windows)]
fn begin_conditional(q: QueueToken, lists: &[crate::list::Detached], order: &[usize]) {
    for &i in order {
        if lists[i].mesh_continuation().is_some() {
            continue;
        }
        if let Some(snapshot) = lists[i].host().bindless_prefix() {
            if q.kind != Some(0) {
                crate::host::fail(format_args!("mesh selector snapshot requires a guest Direct queue"));
            }
            snapshot.enter_queue(q.id);
        }
        let (prefix, suffix) = lists[i].host().conditional_depth_parts();
        if suffix.is_some_and(|proof| !proof.can_draw(q.id)) {
            crate::host::fail(format_args!("conditional SRV draw issued before its GPU snapshot proof"));
        }
        if let Some(prefix) = prefix {
            if q.kind != Some(0) {
                crate::host::fail(format_args!("conditional SRV snapshot requires a guest Direct queue"));
            }
            prefix.begin(q.id);
        }
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait, strict: bool) -> bool {
    if wait.met() {
        return true;
    }
    if strict || wait.prefetch || !crate::host::late() {
        return false;
    }
    #[cfg(test)]
    {
        let mut observer = lock(&VALUE_WAIT_OBSERVER);
        if observer.as_ref().is_some_and(|(address, _)| *address == wait.place().0)
            && let Some((_, reached)) = observer.take()
        {
            let _ = reached.send(crate::host::late_met_known(wait));
        }
    }
    crate::host::late_met(wait)
}

#[cfg(all(test, windows))]
static VALUE_WAIT_OBSERVER: Mutex<Option<(usize, std::sync::mpsc::Sender<Option<bool>>)>> = Mutex::new(None);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    create_queue(desc, None, iid, out)
}

fn create_queue(desc: QueueDesc, console_location: Option<(u32, u32)>, iid: *const Iid, out: *mut This) -> HRESULT {
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let _ = console_location;
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(all(windows, feature = "diagnostics"))]
        console_location,
        #[cfg(windows)]
        held: Default::default(),
        #[cfg(windows)]
        open: Default::default(),
        #[cfg(windows)]
        id: next_queue_id(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    _: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if census() {
        tracing::info!(kind = %kind_name(x.kind), engine_or_pipe = x.engine_or_pipe, queue = x.queue, flags = x.flags, "the title makes a queue (all run on our one direct queue)");
    } else {
        tracing::debug!(desc = ?x, "console command queue");
    }
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create_queue(desc, Some((x.engine_or_pipe, x.queue)), iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    // The last release drops the queue, and [`Queue`]'s drop retires its
    // line and takes it off the list.
    object::release_boxed::<Queue>(this)
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    execute_tagged(this, count, lists, ExecutionTag::default());
}

fn execute_tagged(this: This, count: u32, lists: *const This, execution: ExecutionTag) {
    if lists.is_null() {
        return;
    }
    let _called = crate::timeline::span("the title's ExecuteCommandLists");
    #[cfg(windows)]
    if census() && !this.is_null() {
        count_submission(this, count);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if lists.iter().any(|&list| crate::list::dma::is_dma(list)) {
            if this.is_null() || queue(this).kind != 3 || execution != ExecutionTag::default()
                || !lists.iter().all(|&list| crate::list::dma::is_dma(list))
            {
                crate::host::fail(format_args!("Gen9 DMA lists require a guest Copy queue and ordinary ExecuteCommandLists"));
            }
            let lists = lists.iter().map(|&list| crate::list::dma::sealed(list)
                .unwrap_or_else(|| crate::host::fail(format_args!("Open Execute of a Gen9 DMA list is unsupported")))).collect();
            if behind::on() {
                behind::dma(this, lists);
            } else {
                lock(&queue(this).held.commands).push(Held::Dma(lists));
                register(this);
                release_held();
            }
            return;
        }
        tracing::trace!(token = execution.token, flags = execution.flags, count, "guest command execution");
        let native_compute = !this.is_null() && crate::list::native_compute(queue(this).kind);
        if lists.iter().any(|&list| crate::list::is_native_compute_list(list) != native_compute) {
            crate::host::fail(format_args!("guest Compute lists require a matching native Compute queue"));
        }
        if execution.chained() {
            if lists.iter().any(|&list| !crate::list::supports_chaining(list)) {
                crate::host::fail(format_args!("CHAIN_SEGMENTS requires ENABLE_IB_CHAINING on every list"));
            }
            if lists.len() > 1 && lists.iter().any(|&list| crate::list::is_open(list)) {
                crate::host::fail(format_args!("CHAIN_SEGMENTS across multiple open lists is not implemented"));
            }
        }
        crate::list::check_put(lists, "ExecuteCommandLists");
        if behind::on() && !this.is_null() {
            behind::submit(this, lists, execution);
            return;
        }
        if lists.iter().any(|&list| crate::list::is_open(list)) {
            if this.is_null() {
                crate::host::fail(format_args!("Open Execute requires a guest queue"));
            }
            submit_open_held(this, lists);
            return;
        }
        if !this.is_null() && (execution.chained() || native_compute) {
            let parts = crate::list::detach_parts(lists);
            {
                let mut held = lock(&queue(this).held.commands);
                for (waits, segments, order) in parts {
                    held.extend(waits.into_iter().map(Held::Value));
                    held.push(Held::Run(segments, order, RunPreparation::Separate));
                }
            }
            register(this);
            release_held();
            return;
        }
        if cuts() && !this.is_null() {
            submit_cut(this, lists, execution);
            return;
        }
        if split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held.commands).extend(unmet.into_iter().map(Held::Value));
                register(this);
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order, RunPreparation::Separate)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::submission_address(l) {
                    Some(address) => format!("{address:#x}"),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        host.execute_guest_direct(lists, queue_token(this).direct_source());
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held();
        return;
    }
    let _ = (this, execution);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

#[cfg(windows)]
fn track_open(this: This, open: &Arc<crate::list::OpenSubmission>) {
    let mut active = lock(&queue(this).open);
    active.retain(|entry| entry.strong_count() > 0);
    active.push(Arc::downgrade(open));
}

#[cfg(windows)]
fn submit_open_held(this: This, lists: &[This]) {
    let mut held = Vec::new();
    for &list in lists {
        if crate::list::is_open(list) {
            let open = crate::list::begin_open(list);
            track_open(this, &open);
            held.push(Held::Open(open));
        } else {
            for (waits, segments, order) in crate::list::detach_parts(&[list]) {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(segments, order, RunPreparation::Separate));
            }
        }
    }
    lock(&queue(this).held.commands).extend(held);
    register(this);
    release_held();
}

extern "system" fn kickoff_x(this: This) {
    #[cfg(windows)]
    if !this.is_null() {
        let next = {
            let mut active = lock(&queue(this).open);
            active.retain(|entry| entry.upgrade().is_some_and(|open| !open.is_closed()));
            active.iter().find_map(std::sync::Weak::upgrade)
        };
        if let Some(open) = next {
            open.kickoff();
        }
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Retail PresentX adds source-rectangle and destination pointers, a color
/// space and seven option words after the common prefix. Older callers pass
/// only the prefix for single-plane presents.
#[cfg(windows)]
#[repr(C)]
struct RetailPlane {
    prefix: Plane,
    source_rects: *const (),
    destination: *const (),
    color_space: u32,
    options: [u32; 7],
}
#[cfg(windows)]
const _: () = assert!(size_of::<RetailPlane>() == 72);

/// Where plane `index` of a retail PresentX is shown: its first source
/// rectangle (`pSrcViewRects`, a `D3D12_RECT` per resource) and its place
/// (`pDestPlacementBase`, fractions of the screen). Only values that make
/// sense are kept: a source inside the plane's texture, a place inside the
/// screen, each with an area; else that part is the whole (as before, and
/// what a caller passing only the prefix gets for what follows it).
#[cfg(windows)]
fn placement(parameters: *const Plane, index: usize) -> crate::compose::Placement {
    let mut whole = crate::compose::Placement::WHOLE;
    let at = parameters.cast::<RetailPlane>().wrapping_add(index).cast::<u8>();
    let mut bytes = [0; size_of::<RetailPlane>()];
    if parameters.is_null() || !crate::host::read_into(at, &mut bytes) {
        return whole;
    }
    // SAFETY: the bytes of a `RetailPlane`, copied.
    let plane = unsafe { bytes.as_ptr().cast::<RetailPlane>().read_unaligned() };
    if !plane.source_rects.is_null() {
        let mut rect = [0; 16];
        if crate::host::read_into(plane.source_rects.cast(), &mut rect) {
            whole.source = Some(std::array::from_fn(|i| i32::from_ne_bytes(rect[i * 4..i * 4 + 4].try_into().unwrap())));
        }
    }
    if !plane.destination.is_null() {
        let mut rect = [0; 16];
        if crate::host::read_into(plane.destination.cast(), &mut rect) {
            let r: [f32; 4] = std::array::from_fn(|i| f32::from_ne_bytes(rect[i * 4..i * 4 + 4].try_into().unwrap()));
            whole.dest = dest_rect(r);
        }
    }
    whole
}

/// A source rectangle (left, top, right, bottom) inside a `width` by
/// `height` texture, with an area.
fn source_rect([l, t, r, b]: [i32; 4], width: u64, height: u32) -> Option<[i32; 4]> {
    let inside = 0 <= l && l < r && i64::from(r) <= width as i64 && 0 <= t && t < b && b as u32 <= height;
    inside.then_some([l, t, r, b])
}

/// A place on the screen (fractions: left, top, right, bottom) inside it,
/// with an area.
fn dest_rect([l, t, r, b]: [f32; 4]) -> Option<[f32; 4]> {
    let unit = |v: f32| (0.0..=1.0).contains(&v);
    let inside = [l, t, r, b].into_iter().all(unit) && l < r && t < b;
    inside.then_some([l, t, r, b])
}

#[cfg(windows)]
fn overlay_plane(parameters: *const Plane) -> Option<(u64, This)> {
    // Read only the second prefix at the 72-byte retail PresentX stride. A
    // caller using a different layout can still present its base plane safely.
    let second = parameters.cast::<RetailPlane>().wrapping_add(1).cast::<u8>();
    let mut prefix = [0; size_of::<Plane>()];
    if !crate::host::read_into(second, &mut prefix) {
        return None;
    }
    // SAFETY: the prefix has the C layout above and its bytes were copied.
    let plane = unsafe { prefix.as_ptr().cast::<Plane>().read_unaligned() };
    let mut pointer = [0; size_of::<This>()];
    if plane.count == 0
        || plane.resources.is_null()
        || !crate::host::read_into(plane.resources.cast(), &mut pointer)
    {
        return None;
    }
    let resource = usize::from_ne_bytes(pointer) as This;
    crate::resource::is_resource(resource).then_some((plane.token, resource))
}
/// Submit a graphics batch with its frame token and kickoff grouping.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, token: u64, flags: u32) {
    #[cfg(windows)]
    {
        let kind = (!this.is_null()).then(|| queue(this).kind);
        if flags & !3 != 0 || !matches!(kind, Some(0 | 2)) {
            crate::host::fail(format_args!("invalid ExecuteCommandLists2X queue={kind:?}, flags={flags:#x}, count={count}"));
        }
        tracing::trace!(?kind, count, token, flags, "tagged Gen9 command list execution");
    }
    // NO_SWITCH_BUFFER is a hint about a console ring packet. Windows
    // submission supplies no such packet and keeps normal hazard ordering.
    execute_tagged(this, count, lists, ExecutionTag { token, flags });
}
/// D3D12XBOX_SYNC_PARAMS on Gen9. The address and size select a cache range
/// only when a cache operation requests one.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FenceSyncParams {
    sync_flags: u32,
    control_flags: u32,
    base_address: u64,
    size_in_bytes: usize,
}

const _: () = {
    assert!(std::mem::size_of::<FenceSyncParams>() == 24);
    assert!(std::mem::offset_of!(FenceSyncParams, base_address) == 8);
    assert!(std::mem::offset_of!(FenceSyncParams, size_in_bytes) == 16);
};

const TOP_SELECT_ENGINE_PFP: u32 = 0x8000_0000;
const TOP_SELECT_ENGINE_CE: u32 = 0x4000_0000;
const ALL_WAIT_ENGINES: u32 = TOP_SELECT_ENGINE_PFP | TOP_SELECT_ENGINE_CE;
const IDLE_SELECT_ENGINE_PFP: u32 = 0x2000_0000;
const CPDMA_SELECT_ENGINE_PFP: u32 = 0x0100_0000;
const GCR_SEQUENCE_FORWARD: u32 = 0x0001_0000;
const GCR_SEQUENCE_REVERSE: u32 = 0x0002_0000;
const CS_PARTIAL_FLUSH: u32 = 0x0010_0000;

impl FenceSyncParams {
    /// With no operations requested, the IDLE and CPDMA selectors and the
    /// GCR order have nothing to modify. The GPU range also requires a cache
    /// operation. TOP PFP/CE still participate in WaitX itself.
    fn engines_without_operations(self) -> Option<u32> {
        const GCR_SEQUENCE: u32 = GCR_SEQUENCE_FORWARD | GCR_SEQUENCE_REVERSE;
        const KNOWN: u32 = ALL_WAIT_ENGINES | IDLE_SELECT_ENGINE_PFP | CPDMA_SELECT_ENGINE_PFP | GCR_SEQUENCE;
        (self.sync_flags == 0 && self.control_flags & !KNOWN == 0 && self.control_flags & GCR_SEQUENCE != GCR_SEQUENCE)
            .then_some(self.control_flags & ALL_WAIT_ENGINES)
    }

    fn compute_drain_only(self) -> bool {
        self.sync_flags == CS_PARTIAL_FLUSH
            && Self { sync_flags: 0, ..self }.engines_without_operations() == Some(0)
    }
}

fn fence_sync_params(params: *const FenceSyncParams) -> Option<FenceSyncParams> {
    if params.is_null() {
        return None;
    }
    // SAFETY: the title passes a readable D3D12XBOX_SYNC_PARAMS or null.
    Some(unsafe { params.read_unaligned() })
}

/// Signal2X applies bottom-of-pipe operations at the fence update. Gen9
/// ignores its top-of-pipe pointer. On native Compute, shader completion
/// is already required before the same queue's fence can be published.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    bottom: *const FenceSyncParams,
    _top: *const FenceSyncParams,
) -> HRESULT {
    if this.is_null() || fence.is_null() {
        return E_INVALIDARG;
    }
    if let Some(bottom) = fence_sync_params(bottom) {
        #[cfg(windows)]
        let native_compute = crate::list::native_compute(queue(this).kind);
        #[cfg(not(windows))]
        let native_compute = false;
        // The Gen9 sync control flags only select PFP/CE for top-of-pipe
        // operations or IDLE. Neither is requested by an empty bottom scope.
        if bottom.engines_without_operations().is_none() && !(native_compute && bottom.compute_drain_only()) {
            return object::E_NOTIMPL;
        }
    }
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Signal");
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        behind::signal(this, fence, value);
        return S_OK;
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if !this.is_null() {
        let deferred = {
            let mut held = lock(&queue(this).held.commands);
            let deferred = !held.is_empty() || !queue_token(this).mapping_followup_ready();
            if deferred {
                held.push(Held::Signal(crate::fence::FenceRef::retain(fence), value));
            } else {
                queue_token(this).finish_signal(fence, value);
            }
            deferred
        };
        if deferred {
            register(this);
        }
        release_held();
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}

/// WaitX can leave the graphics PFP and CE running while the fence is pending.
/// On a native Gen9 asynchronous Compute queue, the CPC fetches and issues
/// packets via the MEC. Without cache work or graphics front-end
/// participation, the existing queue gate preserves the MEC wait. Both
/// schedulers keep the wait through recovery.
extern "system" fn wait_x(this: This, fence: This, value: u64, top: *const FenceSyncParams) -> HRESULT {
    if this.is_null() || fence.is_null() {
        return E_INVALIDARG;
    }
    let engines = fence_sync_params(top).map_or(Some(0), FenceSyncParams::engines_without_operations);
    let whole_pipe = engines == Some(ALL_WAIT_ENGINES);
    #[cfg(windows)]
    let compute_pipe = engines == Some(0) && crate::list::native_compute(queue(this).kind);
    #[cfg(not(windows))]
    let compute_pipe = false;
    if !whole_pipe && !compute_pipe {
        return object::E_NOTIMPL;
    }
    #[cfg(windows)]
    {
        if behind::on() {
            // The diagnostic switch can otherwise leave unsatisfied entries
            // in the worker lane while new work starts on the direct path.
            #[cfg(any(feature = "diagnostics", feature = "ab"))]
            if crate::ab::bit("XORCIST_ASYNC_SUBMIT").is_some() {
                return object::E_NOTIMPL;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::op(this as usize, || format!("WAITX queue kind {} for fence {fence:?} value {value}", queue(this).kind));
            behind::wait_x(this, fence, value);
            return S_OK;
        }
        lock(&queue(this).held.commands).push(Held::WaitX(crate::fence::FenceRef::retain(fence), value));
        register(this);
        release_held();
        S_OK
    }
    #[cfg(not(windows))]
    {
        let _ = value;
        object::E_NOTIMPL
    }
}

/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        // Gen9 Wait is a full-engine dependency on every queue, including
        // Direct.
        let strict = crate::device::newer();
        if behind::on() {
            if strict {
                behind::wait_x(this, fence, value);
            } else {
                behind::wait(this, fence, value);
            }
            return S_OK;
        }
        let behind = {
            let mut held = lock(&queue(this).held.commands);
            let behind = !held.is_empty() || now < value;
            if behind {
                let fence = crate::fence::FenceRef::retain(fence);
                held.push(if strict { Held::WaitX(fence, value) } else { Held::Wait(fence, value) });
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind {
            register(this);
            // The fence may have got there meanwhile.
            release_held();
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since its first
/// reading.
fn gpu_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
}

/// `GetClockCalibration(gpu, cpu)`: the GPU clock and the CPU's performance
/// counter, read together (the GPU's work runs on the CPU's timeline).
extern "system" fn clock_calibration(_: This, gpu: *mut u64, cpu: *mut u64) -> HRESULT {
    if gpu.is_null() || cpu.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: both checked non-null.
    unsafe {
        gpu.write(gpu_clock());
        cpu.write(system_timestamp());
    }
    S_OK
}

/// `SuspendX(flags)`, which a title calls when the system suspends it:
/// what it gave the queues goes to the card and what was sent there is
/// settled, as before a fence wait, so nothing of it is left in flight.
extern "system" fn suspend_x(_: This, flags: u32) -> HRESULT {
    tracing::info!(flags, "the title suspends a queue");
    #[cfg(windows)]
    {
        before_sync();
        if crate::host::late() {
            crate::host::settle_for_fence();
        }
        release_held();
    }
    S_OK
}

/// `ResumeX()`: the queue takes work again; it never stopped taking it.
extern "system" fn resume_x(_: This) -> HRESULT {
    tracing::info!("the title resumes a queue");
    S_OK
}

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    #[cfg(windows)]
    ConditionalDepth,
    #[cfg(windows)]
    BindlessSnapshot,
    /// A diagnostic readback has retired at its original guest queue position.
    #[cfg(all(windows, feature = "diagnostics"))]
    PixelProbeComplete,
    #[cfg(windows)]
    OcclusionFallback(u64),
    #[cfg(windows)]
    InvalidateOcclusion,
    /// Address in the originating host list's retained readback buffer.
    #[cfg(windows)]
    PublishOcclusion { address: usize, kind: u32 },
    #[cfg(windows)]
    ResolveOcclusion { slot: usize, kind: u32, visible: u64 },
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// The bytes title memory holds at this address then (a buffer copy put
    /// behind the list, `crate::host::place::late_size_copy`).
    From(u64),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at` (for
    /// [`Written::From`], `bytes` bytes from there).
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            #[cfg(windows)]
            Written::ConditionalDepth => {
                // SAFETY: the prefix recording retains the proof through
                // the completion callback and the GPU fence has passed.
                unsafe { &*at.cast::<crate::conditional_depth::Snapshot>() }.validate();
                return;
            }
            #[cfg(windows)]
            Written::BindlessSnapshot => {
                // SAFETY: the recording retains the snapshot through the fence callback.
                unsafe { &*at.cast::<crate::bindless_snapshot::Snapshot>() }.retire();
                return;
            }
            Written::From(src) => {
                // As a copy at submission is done (`Step::Copy`): pages that
                // are not there are skipped, written pages are told.
                #[cfg(windows)]
                crate::host::copy_mapped(at, src as *const u8, bytes, true);
                // SAFETY: without a host GPU nothing else maps title memory;
                // both ranges were checked against their buffers when recorded.
                #[cfg(not(windows))]
                unsafe {
                    std::ptr::copy(src as *const u8, at, bytes)
                };
                return;
            }
            Written::Value(v) => v,
            #[cfg(all(windows, feature = "diagnostics"))]
            Written::PixelProbeComplete => crate::pixel_probe::finish_terminal(at as usize),
            #[cfg(windows)]
            Written::OcclusionFallback(v) => {
                crate::query::note_result(false);
                v
            }
            #[cfg(windows)]
            Written::InvalidateOcclusion => {
                // SAFETY: this list retains the slot until its completion writes run.
                unsafe { &*at.cast::<crate::query::Slot>() }.invalidate();
                return;
            }
            #[cfg(windows)]
            Written::PublishOcclusion { address, kind } => {
                let healthy = crate::host::host_made().is_some_and(|host| {
                    // SAFETY: read-only status query on our live device.
                    unsafe { host.device.GetDeviceRemovedReason() }.is_ok()
                });
                if healthy {
                    // SAFETY: the submission has completed and its list owns the mapped slot.
                    let value = unsafe { (address as *const u64).read() };
                    // SAFETY: the list retains the result slot through completion as well.
                    unsafe { &*at.cast::<crate::query::Slot>() }.publish(kind, value);
                }
                return;
            }
            #[cfg(windows)]
            Written::ResolveOcclusion { slot, kind, visible } => {
                // SAFETY: the resolving list retains the slot through completion.
                let measured = unsafe { &*(slot as *const crate::query::Slot) }.result(kind);
                crate::query::note_result(measured.is_some());
                measured.unwrap_or(visible)
            }
            Written::GpuTimestamp => {
                let now = gpu_clock();
                #[cfg(all(windows, feature = "diagnostics"))]
                crate::host::spans::stamped(at as usize, now);
                as_loaded(now, at as usize, gpu_load())
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::timeline::told("written when its list had run", at as usize, value);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
            #[cfg(windows)]
            windows_sys::Win32::System::Threading::WakeByAddressAll(at.cast());
        }
        // A fence's value: the events waiting for it are set.
        crate::fence::written(at as usize, bytes);
    }
}

/// What the title's GPU time is made to look like, in ticks
/// (`XORCIST_GPU_LOAD_MS`; unset: as it is).
///
/// The title asks for four GPU timestamps a frame, in pairs of 16 bytes, the
/// start in the second eight and the end in the first. All of them are written
/// when the frame's last submissions land, within microseconds, so every pair
/// says the card did nothing.
fn gpu_load() -> u64 {
    static LOAD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LOAD.get_or_init(|| {
        let ms = std::env::var("XORCIST_GPU_LOAD_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        ms * (TIMESTAMP_FREQUENCY / 1000)
    })
}

/// The timestamp written at `at` when the clock says `now`, if a pair's start
/// is to lie `load` ticks before its end.
fn as_loaded(now: u64, at: usize, load: u64) -> u64 {
    if at & 8 != 0 {
        now.saturating_sub(load).max(1)
    } else {
        now
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far (also for `crate::host::awake`, in every build).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The frame a list recorded now will be presented with. Used to lease movie
/// frame generation off in presents, not wall-clock milliseconds.
pub(crate) fn frame_count() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window, the second plane's
/// over it, each from its source rectangle into its place on the screen.
///
/// shortcut: two planes at most, one resource (view) of each, linear
/// filtering whatever the plane's scale filter, and no colour-space
/// conversion between planes.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    // D3D12XBOX_PRESENT_PLANES_MAX in the Gen9 ABI.
    if planes > 2 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    let Some(mut packet) = PresentPacket::capture(queue_token(this), planes, plane_parameters) else {
        return E_INVALIDARG;
    };
    #[cfg(not(windows))]
    let _ = this;
    // The benchmark record's title Present timing (`crate::bench`): entry
    // here, return wherever this function returns. `None` while it is off.
    let _bench = crate::bench::TitlePresent::enter();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    let called = crate::timeline::span("the title's Present");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    // A token returned before its origin holds this call, before publishing
    // the packet to either host submission path.
    #[cfg(windows)]
    if let Some(origin) = crate::frame::present_origin(packet.tokens) {
        while let Some(remaining) = origin.checked_duration_since(std::time::Instant::now()) {
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining);
        }
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    crate::texture::ahead::presented();
    #[cfg(windows)]
    crate::chain::present_called(frame);
    // An outside tool's pins, patches to the title's code (put in and taken
    // out on this thread) and screenshot requests (`XORCIST_REMOTE`).
    #[cfg(windows)]
    crate::remote::presented(frame);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::capture::poll_request(frame);
    #[cfg(windows)]
    crate::world_frame(crate::draw::drawn());
    #[cfg(all(windows, feature = "diagnostics"))]
    planes_seen(frame, planes, plane_parameters);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            // `XORCIST_EARLY_DEPTH`: what became of the console's early depth
            // test in the pixel programs translated so far.
            let [given, off, exports] = xorcist_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(
                    given,
                    off,
                    exports,
                    "pixel programs translated so far whose console code tests depth before them: given the host's early test (XORCIST_EARLY_DEPTH=1), left with the late test (switch off), left with it as they write depth, stencil or coverage"
                );
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            packet.targets = crate::capture::take_targets();
        }
    }
    #[cfg(windows)]
    {
        packet.shown.frame = frame;
        packet.shown.video = crate::streamline::take_movie_plane(frame);
        if this.is_null() {
            packet.issue();
        } else if behind::on() {
            behind::present(packet);
        } else {
            let queue = queue(this);
            {
                let mut commands = lock(&queue.held.commands);
                packet.admit();
                commands.push(Held::Present(Some(packet)));
            }
            register(this);
            queue.held.drain(|| drain_queue(queue_token(this), &queue.held));
            release_held();
        }
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    called.end();
    #[cfg(all(windows, feature = "diagnostics"))]
    frame_ends();
    #[cfg(all(windows, feature = "ab", not(feature = "diagnostics")))]
    ab_frame_ends();
    S_OK
}

/// In a build with `ab` and without diagnostics, the A/B
/// phases move on at the title's presents as [`frame_ends`] does.
#[cfg(all(windows, feature = "ab", not(feature = "diagnostics")))]
fn ab_frame_ends() {
    crate::ab::presented(|switch, was, will| {
        if switch == "XORCIST_ASYNC_SUBMIT" && was && !will {
            behind::leave();
        }
    });
}

/// Diagnostics: logs the planes a present passes each time their number
/// changes (only the first plane's first resource is shown): each
/// description's 72 bytes (the retail plane: token, count, resources, then
/// rectangles, color space and options), and the size and format of each
/// plane's first resource where its count is 1 to 8.
#[cfg(all(windows, feature = "diagnostics"))]
fn planes_seen(frame: u64, planes: u32, at: *const Plane) {
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    if LAST.swap(planes, Ordering::Relaxed) == planes || at.is_null() || planes == 0 {
        return;
    }
    let n = planes.min(4) as usize;
    // SAFETY: the title passes `planes` descriptions of 72 bytes each.
    let raw = unsafe { std::slice::from_raw_parts(at.cast::<u64>(), n * 9) };
    let words: Vec<String> = raw.iter().map(|w| format!("{w:x}")).collect();
    let mut seen = Vec::new();
    for i in 0..n {
        let (count, resources) = (raw[i * 9 + 1] as u32, raw[i * 9 + 2] as *const This);
        if !(1..=8).contains(&count) || resources.is_null() || !resources.is_aligned() {
            seen.push(format!("plane {i}: not read"));
            continue;
        }
        // SAFETY: the plane lists `count` resources.
        let first = unsafe { *resources };
        seen.push(match crate::resource::host_resource(first) {
            // SAFETY: a live host resource.
            Some(r) => {
                let d = unsafe { r.GetDesc() };
                format!("plane {i}: {count} resources, the first {}x{} format {}", d.Width, d.Height, d.Format.0)
            }
            None => format!("plane {i}: {count} resources, the first not on the host"),
        });
    }
    tracing::info!(frame, planes, raw = words.join(" "), seen = seen.join("; "), "the title's present passes another number of planes (only the first plane's first resource is shown)");
}

/// Diagnostics: the title's present is over.
#[cfg(all(windows, feature = "diagnostics"))]
fn frame_ends() {
    crate::timeline::presented();
    crate::faultbook::frame();
    crate::ab::presented(|switch, was, will| {
        if switch == "XORCIST_ASYNC_SUBMIT" && was && !will {
            behind::leave();
        }
    });
}

/// The frame a present shows, the title's resource it shows, and whether
/// that frame was classed as a movie at the title's Present.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Shown {
    queue: QueueToken,
    frame: u64,
    resource: usize,
    video: bool,
    /// Where the base plane and the overlay are shown.
    placement: [crate::compose::Placement; 2],
}

#[cfg(windows)]
struct PresentPacket {
    base: Option<crate::resource::Held>,
    overlay: Option<crate::resource::Held>,
    tokens: [u64; 2],
    order: Option<PresentOrder>,
    shown: Shown,
    #[cfg(feature = "diagnostics")]
    targets: crate::capture::TargetDumps,
}

/// Admission order of tokenized and null packets for the shared display.
/// Admission and insertion into the guest FIFO use the same queue lock.
#[cfg(windows)]
struct PendingPresents {
    next: u64,
    packets: std::collections::VecDeque<u64>,
}

#[cfg(windows)]
static PENDING_PRESENTS: Mutex<PendingPresents> = Mutex::new(PendingPresents {
    next: 0,
    packets: std::collections::VecDeque::new(),
});

#[cfg(windows)]
struct PresentOrder(u64);

#[cfg(windows)]
impl PresentOrder {
    fn admit() -> Self {
        let mut pending = lock(&PENDING_PRESENTS);
        let id = pending.next;
        pending.next += 1;
        pending.packets.push_back(id);
        Self(id)
    }

    fn ready(id: u64) -> bool {
        lock(&PENDING_PRESENTS).packets.front() == Some(&id)
    }
}

#[cfg(windows)]
impl Drop for PresentOrder {
    fn drop(&mut self) {
        let mut pending = lock(&PENDING_PRESENTS);
        if pending.packets.front() == Some(&self.0) {
            pending.packets.pop_front();
        } else {
            pending.packets.retain(|id| *id != self.0);
        }
    }
}

#[cfg(windows)]
impl PresentPacket {
    fn capture(queue: QueueToken, planes: u32, parameters: *const Plane) -> Option<Self> {
        // The title retains its plane resources for the call. Take independent
        // references and copy the placement before returning to the title.
        let retain = |resource: This| {
            if resource.is_null() || !crate::resource::is_resource(resource) {
                return None;
            }
            // SAFETY: a live resource referenced by this PresentX call.
            unsafe { crate::resource::Held::retain_alive(resource) }
        };
        let mut tokens = [0; 2];
        let base = if planes == 0 {
            None
        } else {
            // SAFETY: the title supplies the given number of planes.
            let plane = unsafe { parameters.as_ref() }?;
            if plane.count == 0 || plane.resources.is_null() {
                return None;
            }
            tokens[0] = plane.token;
            // SAFETY: at least one entry in this plane's resource array.
            Some(retain(unsafe { *plane.resources })?)
        };
        let overlay = if planes > 1 && let Some((token, resource)) = overlay_plane(parameters) {
            tokens[1] = token;
            (base.as_ref().is_none_or(|base| resource != base.get())).then(|| retain(resource)).flatten()
        } else {
            None
        };
        let placement = [base.as_ref().map(|_| placement(parameters, 0)), overlay.as_ref().map(|_| placement(parameters, 1))]
            .map(|p| p.unwrap_or(crate::compose::Placement::WHOLE));
        let resource = base.as_ref().map_or(0, |base| base.get() as usize);
        Some(Self {
            base, overlay, tokens, order: None, shown: Shown { queue, frame: 0, resource, video: false, placement },
            #[cfg(feature = "diagnostics")]
            targets: Default::default(),
        })
    }

    fn admit(&mut self) {
        // A null flip replaces the current display contents even though it
        // has no planes or frame token. It must keep its place in the stream.
        if self.base.is_none() || self.tokens != [0; 2] {
            self.order = Some(PresentOrder::admit());
        }
    }

    fn waiting_for_present(&self) -> bool {
        self.order.as_ref().is_some_and(|order| !PresentOrder::ready(order.0))
    }

    fn issue(mut self) {
        debug_assert!(!self.waiting_for_present());
        #[cfg(feature = "diagnostics")]
        self.targets.save(self.shown.frame);
        let Some(base) = &self.base else {
            if let Some(host) = crate::host::host_made() {
                match host.present_null(self.shown.frame) {
                    Ok(submission) => self.shown.queue.note_direct_work(submission),
                    Err(error) => crate::host::fail(format_args!("PresentX could not display black: {error}")),
                }
            }
            return;
        };
        if crate::host::late() && !crate::host::late_free_present() {
            crate::host::settle_for_present();
        }
        let Some(texture) = crate::resource::host_copy(base.get()) else {
            tracing::warn!(frame = self.shown.frame, "the queued PresentX plane has no host texture");
            return;
        };
        let overlay = self.overlay.as_ref().and_then(|plane| crate::resource::host_copy(plane.get()));
        for (placement, texture) in self.shown.placement.iter_mut().zip([Some(&texture), overlay.as_ref()]) {
            if let (Some(rect), Some(texture)) = (placement.source, texture) {
                // SAFETY: owning a host copy keeps the texture alive.
                let desc = unsafe { texture.texture.GetDesc() };
                placement.source = source_rect(rect, desc.Width, desc.Height);
            }
        }
        let state = texture.state.load(Ordering::Acquire);
        let overlay = overlay.as_ref().map(|o| (&o.texture, o.state.load(Ordering::Acquire)));
        show_planes(&texture.texture, state, overlay, self.shown);
    }
}

/// Shows `texture` (with optional `overlay` plane blended over it) in our window.
#[cfg(windows)]
fn show_planes(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    overlay: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    what: Shown,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    if held(what.frame) {
        return;
    }
    let presented = host.present_placed(texture, state, overlay, what.placement, what.frame, what.video);
    if let Some((_, submission)) = presented {
        what.queue.note_direct_work(submission);
    }
    #[cfg(feature = "diagnostics")]
    blinks(what.frame, what.resource as This, state, presented.map(|(black, _)| black));
    #[cfg(not(feature = "diagnostics"))]
    let _ = what.resource;
}

/// Whether frame `frame` is not shown, so the last frame shown stays on
/// screen: draws were dropped since then (their pipelines not made yet) and
/// that frame had none. On a library that lacks the title's pipelines such
/// frames came out black. At most
/// `XORCIST_HOLD_DROPPED_MS` (2 s) of frames in a row are held; after that
/// they are shown with what they have, as before, until a whole one comes.
/// A run that drops no draw shows every frame as before.
/// Counted since the last frame shown, not per frame: with `XORCIST_THIN`
/// the next frame's lists can be translated before this one is shown, so
/// their drops may hold a whole frame, but a frame with drops is never
/// taken for a whole one. A dispatch the title runs once stays dropped
/// (`XORCIST_PIPELINE_COMPUTE_WAIT`). `XORCIST_HOLD_DROPPED=1`: on.
#[cfg(windows)]
fn held(frame: u64) -> bool {
    use std::time::{Duration, Instant};
    static MOST: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var_os("XORCIST_HOLD_DROPPED").is_some_and(|v| v == "1").then(|| {
            let millis = std::env::var("XORCIST_HOLD_DROPPED_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2_000);
            tracing::info!(millis, "frames with dropped draws are held after a whole one");
            Duration::from_millis(millis)
        })
    });
    let Some(most) = most else {
        return false;
    };
    // Drops counted so far, whether the last frame shown had none, and
    // when the frames held in a row began and how many.
    static LAST: std::sync::Mutex<(u64, bool, Option<(Instant, u64)>)> = std::sync::Mutex::new((0, false, None));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let all = crate::draw::dropped_all();
    let dropped = all - last.0;
    last.0 = all;
    if dropped == 0 || !last.1 {
        if let Some((began, frames)) = last.2.take() {
            tracing::info!(frame, frames, ms = began.elapsed().as_millis() as u64, whole = dropped == 0, "frames with dropped draws held");
        }
        last.1 = dropped == 0;
        return false;
    }
    let (began, frames) = last.2.get_or_insert((Instant::now(), 0));
    if began.elapsed() < most {
        *frames += 1;
        return true;
    }
    tracing::info!(frame, frames = *frames, ms = began.elapsed().as_millis() as u64, "frames with dropped draws held to the limit; shown again as they are");
    last.2 = None;
    last.1 = false;
    false
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

#[cfg(all(test, windows))]
pub(crate) fn map_native_test_page(destination: u64, pool: u64) {
    let mut queue = std::ptr::null();
    let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
    assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut queue), S_OK);
    let range = PageRange { kind: 0, start: 0, count: 1 };
    let batch = PageBatch { destination, count: 1, ranges: &range };
    assert_eq!(copy_page_mappings(queue, 1, &batch, pool, 1, 0), S_OK);
    if behind::on() {
        behind::drain();
    }
    release(queue);
}

/// Decode all ranges before queue synchronization or modifications. The
/// Gen9 enum matches the GDKX page-mapping range type and flags reference.
/// The legacy CPU alias bridge supports only the base 64 KiB operation.
unsafe fn plan_page_mappings(
    batches: &[PageBatch], pool: u64, pool_pages: u32, flags: u32,
) -> Result<Vec<PageMapping>, HRESULT> {
    const KNOWN_FLAGS: u32 = 0x1 | 0x2; // NO_HAZARD, 2MB_PAGES
    if flags & !KNOWN_FLAGS != 0 {
        return Err(E_INVALIDARG);
    }
    if flags != 0 {
        return Err(object::E_NOTIMPL);
    }

    let source = |first: u32, pages: u32| {
        let last = first.checked_add(pages)?;
        if pool == 0 || !pool.is_multiple_of(PAGE) || last > pool_pages {
            return None;
        }
        pool.checked_add(u64::from(last) * PAGE)?;
        pool.checked_add(u64::from(first) * PAGE)
    };
    let mut plan = Vec::new();
    for batch in batches {
        if batch.count == 0 {
            continue;
        }
        if batch.ranges.is_null() || !batch.destination.is_multiple_of(PAGE) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: the caller passes readable ABI range arrays for non-null pointers.
        let ranges = unsafe { std::slice::from_raw_parts(batch.ranges, batch.count as usize) };
        let mut to = batch.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let end = to.checked_add(len).ok_or(E_INVALIDARG)?;
            let mapping = match r.kind {
                0 if len != 0 => Some(PageSource::Consecutive(source(r.start, r.count).ok_or(E_INVALIDARG)?)),
                1 if len != 0 => Some(PageSource::Repeated(source(r.start, 1).ok_or(E_INVALIDARG)?)),
                2 if len != 0 => Some(PageSource::Unmap),
                0..=3 => None,
                _ => return Err(E_INVALIDARG),
            };
            if let Some(source) = mapping {
                plan.push(PageMapping { to, len, source });
            }
            to = end;
        }
    }
    Ok(plan)
}

/// Union of the destinations which can change. Submission order still
/// follows the original plan. Landing preceding GPU writes only needs each
/// destination range once, even when several batches overlap.
#[cfg_attr(not(windows), allow(dead_code))]
fn remapped_spans(plan: &[PageMapping]) -> Vec<(u64, u64)> {
    let mut spans: Vec<_> = plan.iter().map(|mapping| (mapping.to, mapping.len)).collect();
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (to, len) in spans {
        match out.last_mut() {
            Some((start, slen)) if to <= *start + *slen => *slen = (*slen).max(to + len - *start),
            _ => out.push((to, len)),
        }
    }
    out
}

/// Whether what the queues' line holds and is free to run is run from the
/// caller's thread before each of the title's page-mapping copies
/// (`XORCIST_REMAP_SYNC=1`; off). Without it, a submission the title made
/// just before such a copy may still stand in the line ([`behind`], with
/// `XORCIST_ASYNC_SUBMIT=1` or `XORCIST_THIN=1`) when the pages are mapped.
///
/// Ported from Steenax6/Xorcist-NVID 9e7edae, df2c40c and b63c115, where it
/// was a stop-gap for a day for the host device lost at the open world's
/// entry, where the title maps pages by the thousand (removal reason: hung):
/// 34 of 115 entries lost without it, 1 of about 65 with it. Why it helped is
/// not known. It is not the order of the reads and the remap: with the line
/// run behind the remap none of 13 entries was lost, and with the
/// submissions that stood reading the pages mapped before by their physical
/// place 4 of 18 were. What the forms that held had in common is that the
/// caller does not go on until the line is empty. That fork turned it off
/// again for what it costs where the player moves and the title maps pages
/// nearly every frame: 41 ms a frame of the title's two streaming threads
/// stood in it, single calls up to 345 ms, more with list calls only written
/// down (`crate::list::thin`: the line waits for the translation too). Since
/// its texture slots show a new texture only once the texture's upload has
/// run on the card (here `crate::descriptor::host::show_after` and
/// `show_new_later`), 16 entries without it lost none (no proof: the rate
/// was low). If the device is lost at the world's entry, this switch is the
/// first thing to turn on.
///
/// That fork, after the line, also lands the flights in the air whose
/// shaders may write the pages before it maps them, and every count above
/// was taken with that. Here too ([`crate::host::land_before_remap`], from
/// Steenax6/Xorcist-NVID 20315a5), with or without this switch, unless
/// `XORCIST_LAND_BEFORE_REMAP=0`: so what the line sends here lands before
/// the remap if its shaders may write the pages. Neither is run in the game
/// here; what the switch does here is not measured.
#[cfg(windows)]
fn remap_sync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_REMAP_SYNC").is_some_and(|v| v == "1"))
}

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once, once the flights
/// sent ahead whose shaders may write the pages have landed
/// ([`crate::host::land_before_remap`]): every earlier submission has run,
/// but for those that stand in the queues' line ([`remap_sync`] runs them
/// first).
/// shortcut: a submission a queue still holds behind a wait that is not
/// met runs after the remap, where the console runs it before when it was
/// sent first (fxceless's fork #1131).
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's CopyPageMappings");
    static TRACE_REMAP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("XORCIST_REMAP_TIMING").is_some_and(|v| v == "1")
    });
    let started = TRACE_REMAP.then(std::time::Instant::now);
    let batches = if count == 0 {
        &[]
    } else {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    };
    // SAFETY: the title passes readable range arrays as part of the call.
    let plan = match unsafe { plan_page_mappings(batches, pool, pool_pages, flags) } {
        Ok(plan) if plan.is_empty() => return S_OK,
        Ok(plan) => plan,
        Err(status) => return status,
    };
    #[cfg(windows)]
    if let Some(native) = crate::gpu_va::prepare(&plan) {
        let native = match native {
            Ok(native) => native,
            Err(error) => return error,
        };
        if this.is_null() || crate::host::two_queues::on() {
            return E_INVALIDARG;
        }
        let Some(host) = crate::host::host() else { return E_FAIL };
        if behind::on() {
            behind::gpu_remap(this, native);
            return S_OK;
        }
        let mut native = Some(native);
        let token = queue_token(this);
        if token.mapping_engine().is_some() {
            lock(&queue(this).held.commands).push(Held::GpuRemap(native.take().unwrap()));
            register(this);
            release_held();
            return S_OK;
        }
        if !token.mapping_can_issue() {
            lock(&queue(this).held.commands).push(Held::GpuRemap(native.take().unwrap()));
            register(this);
            release_held();
            return S_OK;
        }
        if hold(this, || Held::GpuRemap(native.take().unwrap())) {
            register(this);
            release_held();
            return S_OK;
        }
        return host.remap_gpu_va(token.id, native.unwrap()).map_or_else(|error| error.code().0, |()| S_OK);
    }
    let _ = this;
    let Some(map) = crate::resource::page_mapper() else {
        return object::E_NOTIMPL;
    };
    let planned = started.map(|_| std::time::Instant::now());
    // With the switch: what the title sent before runs first (see above).
    #[cfg(windows)]
    if remap_sync() {
        before_sync();
    }
    let synced = started.map(|_| std::time::Instant::now());
    // And what that work's shaders write must land in the pages mapped
    // now, not in those mapped next (flights sent ahead land after their
    // submission returned). No lock of ours is held here.
    #[cfg(windows)]
    for (start, len) in remapped_spans(&plan) {
        crate::host::land_before_remap(start, len);
    }
    let landed = started.map(|_| std::time::Instant::now());
    let ok = map(&plan);
    if let (Some(started), Some(planned), Some(synced), Some(landed)) = (started, planned, synced, landed) {
        let finished = std::time::Instant::now();
        let total = finished.duration_since(started);
        if total >= std::time::Duration::from_millis(5) {
            tracing::info!(
                batches = count,
                ok,
                total_us = total.as_micros() as u64,
                plan_us = planned.duration_since(started).as_micros() as u64,
                queue_sync_us = synced.duration_since(planned).as_micros() as u64,
                land_us = landed.duration_since(synced).as_micros() as u64,
                map_us = finished.duration_since(landed).as_micros() as u64,
                "slow page-mapping copy"
            );
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
        return E_FAIL;
    }
    S_OK
}

#[cfg(windows)]
fn run_gpu_remap(queue: QueueToken, batch: crate::gpu_va::Batch) {
    let host = crate::host::host().expect("GPU VA batch validated on a live host");
    let result = if let Some((kind, priority)) = queue.mapping_engine() {
        crate::gpu_va::submit_remap(&host.device, queue.id, kind, priority, batch)
    } else {
        host.remap_gpu_va(queue.id, batch)
    };
    if let Err(error) = result {
        crate::host::fail(format_args!("the queued GPU VA remap failed: {error}"));
    }
}

#[cfg(windows)]
fn run_dma(queue: QueueToken, lists: Vec<crate::gpu_va::DmaRecording>) {
    let host = crate::host::host().expect("guest DMA validated on a live host");
    if let Err(error) = crate::gpu_va::submit_dma(&host.device, queue.id, queue.priority, lists) {
        crate::host::fail(format_args!("could not prepare guest DMA commands: {error}"));
    }
}

#[cfg(windows)]
fn run_compute(queue: QueueToken, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
    let host = crate::host::host().expect("guest Compute needs a live host");
    let submit = |commands| {
        if let Err(error) = crate::gpu_va::submit_compute(&host.device, queue.id, queue.priority, commands) {
            crate::host::fail(format_args!("could not prepare guest Compute commands: {error}"));
        }
    };
    let mut commands = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for index in order {
        let recording = std::ptr::from_ref(lists[index].host()) as usize;
        if !seen.insert(recording) {
            submit(std::mem::take(&mut commands));
            seen.clear();
            seen.insert(recording);
        }
        commands.push(lists[index].clone());
    }
    if !commands.is_empty() {
        submit(commands);
    }
}

#[cfg(windows)]
impl QueueToken {
    fn direct_source(self) -> crate::host::DirectQueueSource {
        use crate::host::DirectQueueSource;
        match self.kind {
            Some(0) => DirectQueueSource::GuestDirect(self.id),
            Some(2) => DirectQueueSource::GuestCompute(self.id),
            _ => DirectQueueSource::Internal,
        }
    }

    fn note_direct_work(self, submission: u64) {
        if self.kind.is_some() && submission != 0 {
            let mut work = lock(&GUEST_DIRECT);
            let latest = work.entry(self.id).or_default();
            *latest = (*latest).max(submission);
        }
    }

    fn mapping_followup_ready(self) -> bool {
        crate::gpu_va::mapping_ready(self.id) && self.mapping_can_issue()
    }

    fn mapping_can_issue(self) -> bool {
        crate::gpu_va::native_committed(self.id) && self.native_work_ready()
    }

    fn remap_ready(self) -> bool {
        if self.mapping_engine().is_some() {
            self.native_work_ready()
        } else {
            self.mapping_can_issue()
        }
    }

    /// Compute and DMA enter the same worker FIFO as their preceding native
    /// work. Only a predecessor issued outside that FIFO can gate admission.
    fn native_work_ready(self) -> bool {
        crate::gpu_va::direct_mapping_ready(self.id) && (self.mapping_engine().is_none() ||
            lock(&GUEST_DIRECT).get(&self.id).is_none_or(|&number| crate::host::submissions().1 >= number))
    }

    fn finish_signal(self, fence: This, value: u64) {
        // Native queue FIFO and any CPU publication of its preceding Direct
        // work have already been checked by the dispatching queue.
        if self.mapping_engine().is_some() {
            crate::fence::set(fence, value);
        } else {
            let target = lock(&GUEST_DIRECT).get(&self.id).copied().unwrap_or(0);
            crate::host::signal_after_direct(fence, value, target);
        }
    }

    fn mapping_engine(self) -> Option<(windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE, i32)> {
        use windows::Win32::Graphics::Direct3D12::*;
        let engine = match self.kind {
            Some(2) => D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Some(3) => D3D12_COMMAND_LIST_TYPE_COPY,
            _ => return None,
        };
        Some((engine, self.priority))
    }
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 19] = [
    (17, clock_calibration as *const ()), // 0x88 (newer 0x98)
    (21, suspend_x as *const ()),         // 0xa8 (newer 0xb8)
    (22, resume_x as *const ()),          // 0xb0 (newer 0xc0)
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (25, kickoff_x as *const ()),            // Gen9 0xd8
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later, the methods
/// before it kept in place. First inferred from the title's calls, now as
/// the console's `ID3D12CommandQueue` has it: the two
/// are `InsertGpuMarker` 0x70 and `InsertTimingMarker` 0x78, then Signal
/// 0x80 `(fence, value)`, `GetTimestampFrequency` 0x90 (title+0x24841a6),
/// `SuspendX`/`ResumeX` 0xb8/0xc0, `PresentX` 0x100 and
/// `ExecuteCommandLists2X` 0x118 `(count, lists, token, flags)`
/// (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// Newer queues end with `EnableLiveDebuggingX` (0x120, left missing) and
/// `WaitX` (0x128), as d3d12_xs.h has them.
const fn queue_table(newer: bool) -> [*const (); 46] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 46>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[23] = suspend_x as *const ();
        f[24] = resume_x as *const ();
        f[37] = wait_x as *const ();
    }
    f
}

static FUNCTIONS: Table<46> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<46> = Table(queue_table(true));
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUEUE);
const _: () = assert!(object::slots(&NEWER_FUNCTIONS) >= object::console_slots::QUEUE);

/// Another test may switch layouts concurrently. Use the queue's own table.
#[cfg(test)]
pub(crate) fn signal_slot(queue: This) -> usize {
    // SAFETY: one of our live queues; its first field is the table.
    let table = unsafe { *queue.cast::<*const *const ()>() };
    if table == NEWER_FUNCTIONS.0.as_ptr() { 0x80 } else { 0x70 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn the_queue_table_has_room_after_its_last_method() {
        crate::object::assert_room::<QUEUE, 46>(&super::FUNCTIONS, 38);
    }

    #[test]
    fn the_newer_queue_table_has_room_after_its_last_method() {
        crate::object::assert_room::<QUEUE, 46>(&super::NEWER_FUNCTIONS, 38);
    }

    /// Only rectangles inside the texture or the screen, with an area, are
    /// kept: anything else (including what follows a caller's short prefix)
    /// leaves the plane whole.
    #[test]
    fn present_rectangles_are_kept_only_when_they_make_sense() {
        assert_eq!(source_rect([0, 0, 1280, 720], 1920, 1080), Some([0, 0, 1280, 720]));
        assert_eq!(source_rect([0, 0, 1920, 1080], 1920, 1080), Some([0, 0, 1920, 1080]));
        for bad in [[0, 0, 1921, 1080], [0, 0, 1920, 1081], [-1, 0, 10, 10], [10, 0, 10, 10], [0, 10, 10, 5]] {
            assert_eq!(source_rect(bad, 1920, 1080), None, "{bad:?}");
        }
        assert_eq!(dest_rect([0.0, 0.0, 1.0, 1.0]), Some([0.0, 0.0, 1.0, 1.0]));
        assert_eq!(dest_rect([0.125, 0.0, 0.875, 1.0]), Some([0.125, 0.0, 0.875, 1.0]));
        for bad in [[0.0, 0.0, 1.5, 1.0], [-0.1, 0.0, 1.0, 1.0], [0.5, 0.0, 0.5, 1.0], [f32::NAN, 0.0, 1.0, 1.0]] {
            assert_eq!(dest_rect(bad), None, "{bad:?}");
        }
        assert_eq!(size_of::<RetailPlane>(), 72);
        assert_eq!(std::mem::offset_of!(RetailPlane, source_rects), 0x18);
        assert_eq!(std::mem::offset_of!(RetailPlane, destination), 0x20);
        assert_eq!(std::mem::offset_of!(RetailPlane, color_space), 0x28);
    }

    /// Both queue tables reach the console's last slot: `EnableLiveDebuggingX`
    /// 0x120 and `WaitX` 0x128 fail as unwritten slots do instead of
    /// jumping through what follows the table. The methods we answer sit
    /// where the console's `ID3D12CommandQueue` puts them in the
    /// newer layout.
    #[test]
    fn queue_tables_cover_every_console_slot() {
        // The newer table answers `WaitX` at 0x128 (`wait_x`).
        for (table, offsets) in [(&FUNCTIONS, &[0x120, 0x128][..]), (&NEWER_FUNCTIONS, &[0x120][..])] {
            for &offset in offsets {
                // SAFETY: an unwritten slot holds `object::missing`, which
                // takes no arguments.
                let f: extern "system" fn() -> HRESULT =
                    unsafe { std::mem::transmute(table.0[offset / 8]) };
                assert_eq!(f(), object::E_NOTIMPL, "{offset:#x}");
            }
        }
        let at = |offset: usize| NEWER_FUNCTIONS.0[offset / 8];
        #[rustfmt::skip]
        let slots = [
            (0x08, object::add_ref as *const (), "AddRef"),
            (0x10, release as *const (), "Release"),
            (0x50, execute as *const (), "ExecuteCommandLists"),
            (0x80, signal as *const (), "Signal"),
            (0x88, wait as *const (), "Wait"),
            (0x90, timestamp_frequency as *const (), "GetTimestampFrequency"),
            (0xe0, desc as *const (), "GetDesc"),
            (0xf8, copy_page_mappings as *const (), "CopyPageMappingsBatchX"),
            (0x100, present as *const (), "PresentX"),
            (0x110, signal2_x as *const (), "Signal2X"),
            (0x118, execute_x as *const (), "ExecuteCommandLists2X"),
            (0x128, wait_x as *const (), "WaitX"),
        ];
        for (offset, method, name) in slots {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn present_preserves_a_wait_across_multiple_frames() {
        const CHILD: &str = "XORCIST_TEST_STRICT_PRESENT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "queue::tests::present_preserves_a_wait_across_multiple_frames"])
                .env(CHILD, "1")
                .env("XORCIST_ASYNC_SUBMIT", "0")
                .output()
                .unwrap();
            assert!(output.status.success(), "strict Present test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        assert!(!crate::device::newer());
        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let compute = QueueDesc { kind: 2, ..desc };
        let (mut presenting, mut other) = (null, null);
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut presenting), S_OK);
        assert_eq!(create(null, &compute, &QUEUE_IIDS[0], &mut other), S_OK);
        let fence = || {
            let mut f = null;
            assert_eq!(crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
            f
        };
        let (never, done) = (fence(), fence());
        let value = |f: This| slot::<extern "system" fn(This) -> u64>(f, 0x40)(f);
        let wait = slot::<extern "system" fn(This, This, u64) -> HRESULT>(other, signal_slot(other) + 8);
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(other, signal_slot(other));

        // The other queue waits for a value nothing writes, then signals.
        assert_eq!(wait(other, never, 1), S_OK);
        assert_eq!(signal(other, done, 5), S_OK);
        assert_eq!(value(done), 0, "held behind the wait");
        release_held();
        assert_eq!(value(done), 0, "kept across one present");
        release_held();
        assert_eq!(value(done), 0, "still held at the next present");

        assert_eq!(crate::fence::signal(never, 1), S_OK);
        release_held();
        assert_eq!(value(done), 5);
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    fn sync_test_objects() -> (This, This) {
        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let (mut queue, mut fence) = (null, null);
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut queue), S_OK);
        assert_eq!(crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        (queue, fence)
    }

    #[test]
    fn signal2_x_rejects_bottom_effects_before_publishing_the_fence() {
        let (queue, fence) = sync_test_objects();
        // Signal2X is 0x90 bytes after Signal in both queue layouts.
        let signal2 = slot::<extern "system" fn(This, This, u64, *const FenceSyncParams, *const FenceSyncParams) -> HRESULT>(
            queue, signal_slot(queue) + 0x90);
        let compute_drain = FenceSyncParams { sync_flags: CS_PARTIAL_FLUSH, ..Default::default() };
        let cache_writeback = FenceSyncParams { sync_flags: 0x8000, ..Default::default() };
        let cache_writeback_with_selectors = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..cache_writeback };
        let conflicting = FenceSyncParams { control_flags: GCR_SEQUENCE_FORWARD | GCR_SEQUENCE_REVERSE, ..Default::default() };
        let unknown = FenceSyncParams { control_flags: 1, ..Default::default() };
        let unused_top = std::ptr::dangling();
        for bottom in [&compute_drain, &cache_writeback, &cache_writeback_with_selectors, &conflicting, &unknown] {
            assert_eq!(signal2(queue, fence, 1, bottom, unused_top), object::E_NOTIMPL);
            assert_eq!(crate::fence::completed(fence), 0);
        }
        // Selectors and the range only modify an operation when requested.
        let mut value = 0;
        for engines in [0, TOP_SELECT_ENGINE_PFP, TOP_SELECT_ENGINE_CE, ALL_WAIT_ENGINES] {
            for selectors in [0, IDLE_SELECT_ENGINE_PFP, CPDMA_SELECT_ENGINE_PFP, IDLE_SELECT_ENGINE_PFP | CPDMA_SELECT_ENGINE_PFP] {
                for sequence in [0, GCR_SEQUENCE_FORWARD, GCR_SEQUENCE_REVERSE] {
                    let bottom = FenceSyncParams { base_address: 0x1_0000, size_in_bytes: 4096,
                        control_flags: engines | selectors | sequence, ..Default::default() };
                    value += 1;
                    assert_eq!(signal2(queue, fence, value, &bottom, unused_top), S_OK);
                    assert_eq!(crate::fence::completed(fence), value);
                }
            }
        }
        assert_eq!(signal2(queue, fence, value + 1, std::ptr::null(), unused_top), S_OK);
        assert_eq!(crate::fence::completed(fence), value + 1);
        assert_eq!(release(queue), 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    }

    #[cfg(windows)]
    #[test]
    fn wait_x_only_enqueues_plain_wait_for_a_full_engine_selection() {
        // Other tests can release every held queue at present. Isolate the
        // test of an unsatisfied wait and its producer from those tests.
        const CHILD: &str = "XORCIST_TEST_WAIT_X_CHILD";
        if std::env::var_os(CHILD).is_none() {
            for async_submit in ["0", "1"] {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "queue::tests::wait_x_only_enqueues_plain_wait_for_a_full_engine_selection"])
                    .env(CHILD, "1")
                    .env("XORCIST_ASYNC_SUBMIT", async_submit)
                    .env("XORCIST_LATE_WAIT", if async_submit == "1" { "3" } else { "0" })
                    .env("XORCIST_CUT_WAITS", "1")
                    .env("XORCIST_SPLIT_WAITS", "1")
                    .env("XORCIST_THIN", "0")
                    .env_remove("XORCIST_GPU_TIMING")
                    .env_remove("XORCIST_AB")
                    .output()
                    .unwrap();
                assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            }
            return;
        }
        assert_eq!(behind::on(), std::env::var("XORCIST_ASYNC_SUBMIT").as_deref() == Ok("1"));
        let (queue, gate) = sync_test_objects();
        let mut done = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut done), S_OK);
        let full = FenceSyncParams { control_flags: ALL_WAIT_ENGINES | IDLE_SELECT_ENGINE_PFP
            | CPDMA_SELECT_ENGINE_PFP | GCR_SEQUENCE_FORWARD, ..Default::default() };
        let partial = FenceSyncParams { control_flags: TOP_SELECT_ENGINE_PFP, ..Default::default() };
        let full_and_cache = FenceSyncParams { sync_flags: 0x4000, ..full };
        let conflicting = FenceSyncParams { control_flags: full.control_flags | GCR_SEQUENCE_REVERSE, ..full };
        let unknown = FenceSyncParams { control_flags: full.control_flags | 1, ..full };
        let default = FenceSyncParams::default();
        for top in [std::ptr::null(), &default, &partial, &full_and_cache, &conflicting, &unknown] {
            assert_eq!(wait_x(queue, gate, 7, top), object::E_NOTIMPL);
        }
        assert_eq!(signal(queue, done, 1), S_OK);
        assert_eq!(crate::fence::completed(done), 1, "rejected requests must not block the queue");

        if behind::on() {
            assert_eq!(wait_x(queue, gate, 7, &full), S_OK);
            assert_eq!(signal(queue, done, 2), S_OK);
            behind::drain();
            assert_eq!(crate::fence::completed(done), 1);
            assert_eq!(crate::fence::signal(gate, 6), S_OK);
            behind::drain();
            assert_eq!(crate::fence::completed(done), 1);
            assert_eq!(crate::fence::signal(gate, 7), S_OK);
            behind::drain();
        } else {
            assert_eq!(wait_x(queue, gate, 7, &full), S_OK);
            assert_eq!(signal(queue, done, 2), S_OK);
            release_held();
            assert_eq!(crate::fence::completed(done), 1);
            assert_eq!(crate::fence::signal(gate, 6), S_OK);
            release_held();
            assert_eq!(crate::fence::completed(done), 1);
            assert_eq!(crate::fence::signal(gate, 7), S_OK);
        }
        assert_eq!(crate::fence::completed(done), 2);
        assert_eq!(release(queue), 0);
        for fence in [gate, done] {
            assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn gen9_plain_direct_wait_preserves_queue_order() {
        const CHILD: &str = "XORCIST_TEST_GEN9_DIRECT_WAIT_CHILD";
        const TEST: &str = "queue::tests::gen9_plain_direct_wait_preserves_queue_order";
        if std::env::var_os(CHILD).is_none() {
            for async_submit in ["0", "1"] {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", TEST]).env(CHILD, "1")
                    .env("XORCIST_ASYNC_SUBMIT", async_submit)
                    .env("XORCIST_LATE_WAIT", if async_submit == "1" { "3" } else { "0" })
                    .env("XORCIST_CUT_WAITS", "1")
                    .env("XORCIST_SPLIT_WAITS", "1")
                    .env("XORCIST_THIN", "0")
                    .env_remove("XORCIST_AB")
                    .env_remove("XORCIST_GPU_TIMING")
                    .output().unwrap();
                assert!(result.status.success(), "async={async_submit}:\n{}\n{}",
                    String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
            }
            return;
        }
        let mut device = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION,
            &crate::device::IID, &mut device), S_OK);
        assert!(crate::device::newer());
        let requested_async = std::env::var("XORCIST_ASYNC_SUBMIT").as_deref() == Ok("1");
        assert_eq!(behind::on(), requested_async);
        let (direct, gate) = sync_test_objects();
        let (independent, done) = sync_test_objects();
        let mut other_done = std::ptr::null();
        assert_eq!(crate::fence::create(device, 0, 0, &crate::fence::FENCE_IIDS[0], &mut other_done), S_OK);
        let wait = slot::<extern "system" fn(This, This, u64) -> HRESULT>(direct, signal_slot(direct) + 8);
        let recover = || {
            release_held();
            if behind::on() { behind::drain(); }
        };
        assert_eq!(wait(direct, gate, 7), S_OK);
        assert_eq!(signal(direct, done, 1), S_OK);
        assert_eq!(signal(independent, other_done, 1), S_OK);
        recover();
        assert_eq!(crate::fence::completed(other_done), 1);
        assert_eq!(crate::fence::completed(done), 0);
        assert_eq!(crate::fence::signal(gate, 6), S_OK);
        recover();
        assert_eq!(crate::fence::completed(done), 0);
        assert_eq!(crate::fence::signal(gate, 7), S_OK);
        recover();
        assert_eq!(crate::fence::completed(done), 1);
        for queue in [direct, independent] {
            assert_eq!(release(queue), 0);
        }
        for fence in [gate, done, other_done] {
            assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a native adapter and segmented Direct lists"]
    fn pfp_memory_wait_retains_only_the_direct_suffix() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use std::time::{Duration, Instant};
        use windows::{core::Interface, Win32::Graphics::Direct3D12::{ID3D12CommandAllocator, ID3D12GraphicsCommandList}};

        ensure!(cuts(), "PFP wait requires segmented Direct lists");
        let host = crate::host::host().context("native Direct host")?;
        let (adapter, software) = host.adapter_name().context("DXGI adapter")?;
        ensure!(!software, "expected a physical adapter");
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let null: This = std::ptr::null();
        let mut device = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), S_OK);
        assert!(crate::device::newer());
        let direct = new_queue();
        let (mut allocator, mut commands, mut independent) = (null, null, null);
        let compute = QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 1 };
        assert_eq!(create(null, &compute, &QUEUE_IIDS[0], &mut independent), S_OK);
        assert_eq!(crate::list::create_allocator(null, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let (before, gate, after) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let write = slot::<extern "system" fn(This, u64, u64, u32, u32)>(commands, 0x240);
        write(commands, before.as_ptr() as u64, 1, 0, 0);
        slot::<extern "system" fn(This, u64, u32, u64, u32)>(commands, 0x250)(commands, gate.as_ptr() as u64, 7, 9, 1);
        write(commands, after.as_ptr() as u64, 2, 0, 0);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let done = new_fence();
        let other_done = new_fence();
        execute(direct, 1, &commands);
        assert_eq!(signal(direct, done, 1), S_OK);
        assert_eq!(signal(independent, other_done, 1), S_OK);
        let until = |check: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !check() && Instant::now() < deadline {
                release_held();
                std::thread::sleep(Duration::from_millis(1));
            }
            check()
        };
        let prefix_ready = until(&|| before.load(Ordering::Acquire) == 1 && crate::fence::completed(other_done) == 1);
        gate.store(8, Ordering::Release);
        release_held();
        before_sync();
        let blocked = after.load(Ordering::Acquire) == 0 && crate::fence::completed(done) == 0;
        gate.store(10, Ordering::Release);
        let resumed = until(&|| crate::fence::completed(done) == 1);
        if !resumed {
            let mut observed = [0; 8];
            let readable = crate::host::read_into(gate.as_ptr().cast(), &mut observed);
            let token = queue_token(direct);
            let line = &queue(direct).held;
            let work = lock(&line.commands);
            let head = match work.first() {
                Some(Held::Run(..)) => "run",
                Some(Held::Value(wait)) if wait.met() => "met value",
                Some(Held::Value(_)) => "unmet value",
                Some(_) => "another command",
                None => "empty",
            };
            crate::host::fail(format_args!(
                "PFP fixture could not retire: prefix={} suffix={} gate={} readable={} direct_pending={} compute_fence={} head={head} drain={} mapping={} async={}",
                before.load(Ordering::Acquire), after.load(Ordering::Acquire), u64::from_le_bytes(observed), readable,
                work.len(), crate::fence::completed(other_done), line.drain_state.load(Ordering::Acquire),
                crate::gpu_va::mapping_ready(token.id), behind::on(),
            ));
        }
        for object in [commands, allocator, direct, independent, done, other_done, device] {
            title_release(object);
        }
        ensure!(prefix_ready && blocked && after.load(Ordering::Acquire) == 2, "PFP prefix, comparison or suffix ordering failed");
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        eprintln!("{adapter}, Thin={}: Direct prefix and independent Compute advanced before the PFP wait; its suffix resumed after publication",
            crate::list::thin::on());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a native adapter and the Direct relay"]
    fn pending_direct_memory_write_keeps_independent_queue_runnable() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use std::{sync::mpsc::channel, time::{Duration, Instant}};
        use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};

        ensure!(crate::host::late() && crate::host::relay() && cuts(), "requires relay and segmented lists");
        let host = crate::host::host().context("native Direct host")?;
        let null: This = std::ptr::null();
        let mut dev = null;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let (producer, consumer) = (new_queue(), new_queue());
        let mut independent = null;
        let desc = QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 1 };
        assert_eq!(create(dev, &desc, &QUEUE_IIDS[0], &mut independent), S_OK);
        let (read_done, independent_done) = (new_fence(), new_fence());
        let admitted = new_fence();
        assert_eq!(crate::fence::signal(admitted, 1), S_OK);
        // SAFETY: this test owns the native fence and releases its wait below.
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let value = AtomicU64::new(0);
        let consumed = AtomicU64::new(0);
        let allocate = || {
            let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
            let graphics_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
            let (mut allocator, mut list) = (null, null);
            assert_eq!(crate::list::create_allocator(dev, 0, &allocator_iid, &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, 0, allocator, null, &graphics_iid, &mut list), S_OK);
            (allocator, list)
        };
        let ((writer_allocator, writer), (reader_allocator, reader)) = (allocate(), allocate());
        // A 32-bit write overlaps a 64-bit comparison. The relay cannot
        // predict it from the write packet alone.
        const WRITTEN: u32 = 0xa173_0007;
        slot::<extern "system" fn(This, u64, u32, u32, u32)>(writer, 0x238)(writer, value.as_ptr() as u64, WRITTEN, 0, 0);
        slot::<extern "system" fn(This, u64, u32, u64, u32)>(reader, 0x250)(
            reader, value.as_ptr() as u64, 3, u64::from(WRITTEN), 0,
        );
        slot::<extern "system" fn(This, u64, u32, u32, u32, u32)>(reader, 0x248)(
            reader, value.as_ptr() as u64, 3, 7, 0xf, 0,
        );
        slot::<extern "system" fn(This, u64, u64, u32, u32)>(reader, 0x240)(reader, consumed.as_ptr() as u64, 19, 0, 0);
        for list in [writer, reader] {
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        }
        // SAFETY: the unblocked graph and its objects are kept alive by the test.
        unsafe { host.queue().Wait(&gate, 1)? };
        execute(producer, 1, &writer);
        before_sync();
        let (reached, checking) = channel();
        *lock(&VALUE_WAIT_OBSERVER) = Some((value.as_ptr() as usize, reached));
        let (observed, progress) = channel();
        let wait_for = |fence| {
            let until = Instant::now() + Duration::from_secs(3);
            while crate::fence::completed(fence) == 0 && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            crate::fence::completed(fence) == 1
        };
        let (undetermined, ran_independently, premature, unblocked) = std::thread::scope(|scope| {
            // Pointers are retained by the fixture until both workers exit.
            let (consumer, reader, read_done) = (consumer as usize, reader as usize, read_done as usize);
            let consumer = scope.spawn(move || {
                execute(consumer as This, 1, &(reader as This));
                signal(consumer as This, read_done as This, 1)
            });
            let undetermined = checking.recv_timeout(Duration::from_secs(3)) == Ok(None);
            let (independent, independent_done, admitted) = (independent as usize, independent_done as usize, admitted as usize);
            let independent = scope.spawn(move || {
                // Force the async issuer to service this lane. A bare Signal
                // with an empty lane can complete on the calling thread.
                let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
                let waited = wait_x(independent as This, admitted as This, 1, &top);
                let signaled = signal(independent as This, independent_done as This, 1);
                observed.send(waited == S_OK && signaled == S_OK && wait_for(independent_done as This)).unwrap();
            });
            let ran_independently = undetermined && progress.recv_timeout(Duration::from_secs(4)) == Ok(true);
            let premature = crate::fence::completed(read_done as This) != 0
                || consumed.load(Ordering::Acquire) != 0 || value.load(Ordering::Acquire) != 0;
            // SAFETY: release the test's native gate even if either assertion fails.
            let opened = unsafe { gate.Signal(1) };
            independent.join().unwrap();
            let submitted = consumer.join().unwrap();
            (undetermined, ran_independently, premature, opened.is_ok() && submitted == S_OK && wait_for(read_done as This))
        });
        ensure!(undetermined, "Direct never checked its memory wait while the value was unknown");
        ensure!(ran_independently, "independent Compute signal stood behind the Direct memory producer");
        ensure!(!premature, "the reader passed the wait before the producer published");
        ensure!(unblocked && value.load(Ordering::Acquire) == u64::from(WRITTEN) && consumed.load(Ordering::Acquire) == 19,
            "retirement did not publish and resume the recording through its masked wait");
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        for object in [writer, reader, writer_allocator, reader_allocator, producer, consumer, independent, read_done, independent_done, admitted, dev] {
            title_release(object);
        }
        eprintln!("Direct memory wait retained its own consumer while independent Compute advanced on {:?}", host.adapter_name());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native Direct with relay and split send disabled"]
    fn guest_direct_signal_retires_before_a_later_blocked_guest_flight() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};

        ensure!(crate::host::late_free_present() && cuts(), "test requires late submission with segmented lists");
        let requested_async = std::env::var("XORCIST_ASYNC_SUBMIT").as_deref() == Ok("1");
        ensure!(behind::on() == requested_async, "requested submission mode was not enabled");
        let host = crate::host::host().context("native Direct host")?;
        let mut dev = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION,
            &crate::device::IID, &mut dev), S_OK);
        let (first, gate_first) = (new_queue(), unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)? });
        let (second, gate_second) = (new_queue(), unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)? });
        let (first_done, second_done) = (new_fence(), new_fence());
        let values = [AtomicU64::new(0), AtomicU64::new(0)];
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
        let graphics_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let make = |address: u64, value: u64| {
            let (mut allocator, mut commands) = (std::ptr::null(), std::ptr::null());
            assert_eq!(crate::list::create_allocator(dev, 0, &allocator_iid, &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, 0, allocator, std::ptr::null(), &graphics_iid, &mut commands), S_OK);
            slot::<extern "system" fn(This, u64, u64, u32, u32)>(commands, 0x240)(commands, address, value, 0, 0);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
            (allocator, commands)
        };
        let [(first_allocator, first_list), (second_allocator, second_list)] =
            [make(values[0].as_ptr() as u64, 10), make(values[1].as_ptr() as u64, 11)];
        let wait_for = |fence| {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while crate::fence::completed(fence) == 0 && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            crate::fence::completed(fence) == 1
        };
        // Park A and then insert another native wait between the two guest
        // submissions. Signal A only after B is already in the host line.
        unsafe { host.queue().Wait(&gate_first, 1)? };
        execute(first, 1, &first_list);
        before_sync();
        unsafe { host.queue().Wait(&gate_second, 1)? };
        execute(second, 1, &second_list);
        before_sync();
        for (q, fence) in [(first, first_done), (second, second_done)] {
            assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q))(q, fence, 1), S_OK);
        }
        before_sync();
        let both_pending = [first_done, second_done].iter().all(|&f| crate::fence::completed(f) == 0);
        unsafe { gate_first.Signal(1)? };
        let first_retired = wait_for(first_done) && values[0].load(Ordering::Acquire) == 10;
        let second_pending = crate::fence::completed(second_done) == 0 && values[1].load(Ordering::Acquire) == 0;
        unsafe { gate_second.Signal(1)? };
        let second_retired = wait_for(second_done) && values[1].load(Ordering::Acquire) == 11;
        crate::host::settle_for_fence();
        ensure!(both_pending && first_retired && second_pending && second_retired,
            "Direct guest fence published outside its own flight: both pending {both_pending}, first retired {first_retired}, second pending {second_pending}, second retired {second_retired}");

        let fence = new_fence();
        let address = slot::<extern "system" fn(This) -> u64>(fence, 0x60)(fence);
        let (overwrite_allocator, overwrite) = make(address, 2);
        let (batch_gate, batch_tail): (ID3D12Fence, ID3D12Fence) = unsafe {
            (host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
        };
        unsafe { host.queue().Wait(&batch_gate, 1)? };
        execute(first, 1, &first_list);
        assert_eq!(signal(first, fence, 1), S_OK);
        execute(first, 1, &overwrite);
        before_sync();
        unsafe { host.queue().Signal(&batch_tail, 1)? };
        // Make both flights land in the same prefix. The Signal between
        // them must precede the later flight's write to the same fence VA.
        crate::host::with_direct_landing_paused(|| unsafe {
            batch_gate.Signal(1)?;
            batch_tail.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
        })?;
        crate::host::settle_for_fence();
        let ordered = crate::fence::completed(fence) == 2;
        for object in [first_list, second_list, overwrite, first_allocator, second_allocator, overwrite_allocator,
            first_done, second_done, fence, first, second, dev]
        {
            title_release(object);
        }
        ensure!(ordered, "Signal overtook the following flight's bottom-of-pipe write");
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native Direct and a desktop swap chain"]
    fn guest_present_waits_in_fifo_and_retains_its_plane() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        let host = crate::host::host().context("native Direct host")?;
        let requested_async = std::env::var("XORCIST_ASYNC_SUBMIT").as_deref() == Ok("1");
        ensure!(behind::on() == requested_async, "requested submission mode was not enabled");
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev = std::ptr::null();
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION,
            &crate::device::IID, &mut dev), S_OK);
        assert!(crate::device::newer());
        let (q, blank, later, independent) = (new_queue(), new_queue(), new_queue(), new_queue());
        let (gate, after, after_blank, after_later, other_done) = (new_fence(), new_fence(), new_fence(), new_fence(), new_fence());
        let (heap, _) = crate::resource::target_readback_test_descriptions();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
        };
        let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
        let mut texture = std::ptr::null();
        assert_eq!(crate::resource::create_committed(std::ptr::null(), &heap, 8, (&raw const desc).cast(), 0,
            std::ptr::null(), &iid, &mut texture), S_OK);
        let mut plane = RetailPlane {
            prefix: Plane { token: 0, count: 1, resources: &texture },
            source_rects: std::ptr::null(), destination: std::ptr::null(), color_space: 0, options: [0; 7],
        };
        let count = || host.present_counts().map_or(0, |(presents, _)| presents);
        let before = count();
        let wait = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q) + 8);
        let present_x = slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> HRESULT>(q, 0x100);
        let frame = frame_count();
        #[cfg(feature = "diagnostics")]
        let target_dump = crate::capture::folder()
            .filter(|_| crate::capture::dump_on() && crate::capture::listed(frame + 1))
            .map(|folder| {
                crate::capture::note_target(texture);
                folder.join(format!("frame-{}-00-{texture:?}-256x256-f28.png", frame + 1))
            });
        assert_eq!(present_x(q, 1, std::ptr::null(), std::ptr::null()), E_INVALIDARG);
        assert_eq!(frame_count(), frame);
        assert_eq!(wait(q, gate, 1), S_OK);
        let set_interval = slot::<extern "system" fn(This, This, u32, u32, u32) -> HRESULT>(dev, 0x270);
        let schedule = slot::<extern "system" fn(This, u32, u32, *const u8, u32) -> HRESULT>(dev, 0x278);
        let frame_wait = slot::<extern "system" fn(This, u32, u32, *const u8, u32, *mut u64) -> HRESULT>(dev, 0x280);
        assert_eq!(set_interval(dev, std::ptr::null(), 350_000, 1, 0), S_OK);
        assert_eq!(schedule(dev, 0, 0, std::ptr::null(), 0), S_OK);
        assert_eq!(frame_wait(dev, 0, 0, std::ptr::null(), 2, &mut plane.prefix.token), object::S_FALSE);
        let origin = crate::frame::present_origin([plane.prefix.token, 0]).context("early token origin")?;
        let called = std::time::Instant::now();
        ensure!(called < origin, "fixture did not call Present before the origin");
        assert_eq!(present_x(q, 1, &plane.prefix, std::ptr::null()), S_OK);
        ensure!(std::time::Instant::now() >= origin, "Present accepted before its origin");
        eprintln!("early guest Present waited {:?} for the software origin", called.elapsed());
        assert_eq!(signal(q, after, 1), S_OK);
        assert_eq!(present_x(blank, 0, std::ptr::null(), std::ptr::null()), S_OK);
        assert_eq!(signal(blank, after_blank, 1), S_OK);
        let mut later_texture = std::ptr::null();
        assert_eq!(crate::resource::create_committed(std::ptr::null(), &heap, 8, (&raw const desc).cast(), 0,
            std::ptr::null(), &iid, &mut later_texture), S_OK);
        let mut later_token = 0;
        assert_eq!(frame_wait(dev, 0, 1000, std::ptr::null(), 0, &mut later_token), S_OK);
        ensure!(later_token != 0 && later_token != plane.prefix.token, "fixture did not obtain a second frame token");
        plane.prefix = Plane { token: later_token, count: 1, resources: &later_texture };
        assert_eq!(present_x(later, 1, &plane.prefix, std::ptr::null()), S_OK);
        assert_eq!(signal(later, after_later, 1), S_OK);
        assert_eq!(signal(independent, other_done, 1), S_OK);
        before_sync();
        let frame_fences = || [after, after_blank, after_later].map(|fence| crate::fence::completed(fence));
        let parked_count = count();
        let parked_fences = frame_fences();
        let parked = parked_count == before && parked_fences == [0; 3];
        #[cfg(feature = "diagnostics")]
        let target_waited = target_dump.as_ref().is_none_or(|path| !path.exists());
        let progressed = crate::fence::completed(other_done) == 1;
        let retained = crate::resource::resource_release(texture) == 1
            && crate::resource::resource_release(later_texture) == 1;
        assert_eq!(title_release(q), 0);
        assert_eq!(title_release(blank), 0);
        assert_eq!(title_release(later), 0);

        assert_eq!(crate::fence::signal(gate, 1), S_OK);
        before_sync();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        // Guest fence completion does not drain a frame held for host pacing.
        // Observe both milestones before allowing the trailing null Present.
        while (frame_fences().contains(&0) || count() < before + 3)
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        crate::host::settle_for_fence();
        let presented_count = count();
        let presented_fences = frame_fences();
        let presented = presented_count == before + 3 && presented_fences == [1; 3];

        // A zero-plane Present also occupies a FIFO position and actually
        // flips the swap chain after its predecessor is released.
        assert_eq!(wait(independent, gate, 2), S_OK);
        assert_eq!(present_x(independent, 0, std::ptr::null(), std::ptr::null()), S_OK);
        assert_eq!(signal(independent, after, 2), S_OK);
        before_sync();
        let null_parked_count = count();
        let null_parked_fence = crate::fence::completed(after);
        let null_parked = null_parked_count == before + 3 && null_parked_fence == 1;
        assert_eq!(crate::fence::signal(gate, 2), S_OK);
        before_sync();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while (crate::fence::completed(after) < 2 || count() < before + 4)
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        crate::host::settle_for_fence();
        let null_presented_count = count();
        let null_presented_fence = crate::fence::completed(after);
        let null_presented = null_presented_count == before + 4 && null_presented_fence == 2;
        for object in [independent, gate, after, after_blank, after_later, other_done, dev] {
            title_release(object);
        }
        ensure!(parked && progressed && retained && presented,
            "Present ordering or plane lifetime failed: parked {parked}, independent {progressed}, retained {retained}, presented {presented}; DXGI count {before} -> {parked_count} -> {presented_count}, fences (first, blank, later) {parked_fences:?} -> {presented_fences:?}, trailing zero-plane DXGI {null_parked_count} -> {null_presented_count}, fence {null_parked_fence} -> {null_presented_fence}");
        ensure!(null_parked && null_presented,
            "zero-plane Present did not flip in queue order: DXGI {null_parked_count} -> {null_presented_count} (expected {} -> {}), fence {null_parked_fence} -> {null_presented_fence}",
            before + 3, before + 4);
        #[cfg(feature = "diagnostics")]
        ensure!(target_waited && target_dump.as_ref().is_none_or(|path| path.is_file()),
            "target capture did not follow its parked Present: waited {target_waited}, expected file {target_dump:?}");
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        Ok(())
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
        // As the console's queue has them.
        assert_eq!(new[0x98 / 8], clock_calibration as *const ()); // GetClockCalibration
        assert_eq!(new[0xb8 / 8], suspend_x as *const ()); // SuspendX
        assert_eq!(new[0xc0 / 8], resume_x as *const ()); // ResumeX
        assert_eq!(new[37], wait_x as *const ()); // 0x128
    }

    /// A calibration reads both clocks; suspending and resuming a queue
    /// succeed (the title calls SuspendX when it is suspended).
    #[test]
    fn calibration_and_suspension_are_answered() {
        let (mut gpu, mut cpu) = (0, 0);
        assert_eq!(
            clock_calibration(std::ptr::null(), &mut gpu, &mut cpu),
            S_OK
        );
        let mut later = 0;
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert_eq!(
            clock_calibration(std::ptr::null(), &mut later, &mut cpu),
            S_OK
        );
        assert!(later > gpu);
        #[cfg(windows)]
        assert!(cpu > 0);
        assert_eq!(
            clock_calibration(std::ptr::null(), std::ptr::null_mut(), &mut cpu),
            E_INVALIDARG
        );
        assert_eq!(suspend_x(std::ptr::null(), 0), S_OK);
        assert_eq!(resume_x(std::ptr::null()), S_OK);
    }

    #[test]
    fn a_pair_of_timestamps_shows_the_load_it_is_given() {
        let (start, end) = (0x000d_0419_6698, 0x000d_0419_6690);
        assert_eq!(as_loaded(5_000_000, end, 4_000_000) - as_loaded(5_000_000, start, 4_000_000), 4_000_000);
        assert_eq!(as_loaded(5_000_000, start, 0), 5_000_000);
        assert_eq!(as_loaded(5, start, 100), 1);
    }

    #[test]
    fn a_copy_behind_the_list_takes_its_source() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        Written::From(src.as_ptr() as u64).write(dst.as_mut_ptr(), 8);
        assert_eq!(dst, src);
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }

    fn new_queue() -> This {
        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 1 };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        q
    }

    fn new_fence() -> This {
        let null = std::ptr::null();
        let mut f = null;
        assert_eq!(crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
        f
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native Direct list recording in a separate process"]
    fn ready_direct_preparation_keeps_each_execute_and_stops_at_signal() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::{ID3D12CommandAllocator, ID3D12GraphicsCommandList};
        use windows::core::Interface;

        ensure!(!crate::list::thin::on(), "Direct recording fixture");
        ensure!(crate::host::late(), "requires deferred Direct submission");
        let host = crate::host::host().context("native Direct host")?;
        let null: This = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut device = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), S_OK);
        assert!(crate::device::newer());
        let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let mut allocator = null;
        assert_eq!(crate::list::create_allocator(device, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        let words = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
        let recording = |word: &AtomicU64, value| {
            let mut list = null;
            assert_eq!(crate::list::create_list(device, 0, 0, allocator, null,
                &iid(ID3D12GraphicsCommandList::IID), &mut list), S_OK);
            slot::<extern "system" fn(This, u64, u64, u32, u32)>(list, 0x240)(list, word.as_ptr() as u64, value, 0, 0);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
            let part = crate::list::detach(&[list]);
            title_release(list);
            part
        };
        let (mut first, mut order) = recording(&words[0], 11);
        let (second, second_order) = recording(&words[1], 22);
        let (third, third_order) = recording(&words[2], 33);
        title_release(allocator);
        let fence = new_fence();
        let mut held = vec![
            Held::Run(second, second_order, RunPreparation::MayGroup),
            Held::Signal(crate::fence::FenceRef::retain(fence), 1),
            Held::Run(third, third_order, RunPreparation::MayGroup),
        ];
        let parts = group_ready_parts(&mut held, &mut first, &mut order, (4, 8));
        assert_eq!(parts, vec![1]);
        assert_eq!(order, vec![0, 1]);
        assert_eq!(first.len(), 2);
        assert_eq!(held.len(), 2);
        assert!(matches!(held.first(), Some(Held::Signal(_, 1))));
        assert!(matches!(held.get(1), Some(Held::Run(..))));
        assert_eq!(crate::fence::completed(fence), 0);

        let queue = new_queue();
        let token = queue_token(queue);
        let submission = host.execute_parts(first, order, &parts, token.direct_source());
        token.note_direct_work(submission);
        assert_eq!(signal(queue, fence, 1), S_OK);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while crate::fence::completed(fence) < 1 && std::time::Instant::now() < deadline {
            release_held();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(crate::fence::completed(fence), 1);
        assert_eq!(words.each_ref().map(|word| word.load(Ordering::Acquire)), [11, 22, 0]);
        assert!(host.log_messages().is_none());
        let (adapter, _) = host.adapter_name().context("DXGI adapter")?;
        eprintln!("{adapter}: two prepared Direct Executes retired before the guest Signal");
        title_release(queue);
        title_release(fence);
        title_release(device);
        Ok(())
    }

    /// The title's own release of an object (slot 2).
    fn title_release(object: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(object, 0x10)(object)
    }

    /// How many references an object has now.
    fn refs(object: This) -> u32 {
        let counted = crate::object::add_ref(object);
        title_release(object);
        counted - 1
    }

    #[cfg(windows)]
    fn isolated_sync_queue_test(name: &str) -> bool {
        const CHILD: &str = "XORCIST_TEST_SYNC_QUEUE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(!behind::on());
            return true;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(CHILD, "1")
            .env("XORCIST_ASYNC_SUBMIT", "0")
            .env("XORCIST_THIN", "0")
            .env_remove("XORCIST_AB")
            .output().unwrap();
        assert!(output.status.success(), "{name}:\n{}\n{}", String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr));
        false
    }

    #[cfg(windows)]
    #[test]
    fn null_present_is_an_ordering_boundary_between_tokenized_frames() {
        if !isolated_sync_queue_test("queue::tests::null_present_is_an_ordering_boundary_between_tokenized_frames") {
            return;
        }
        let first = PresentOrder::admit();
        let mut blank = PresentPacket::capture(queue_token(std::ptr::null()), 0, std::ptr::null()).unwrap();
        blank.admit();
        let later = PresentOrder::admit();

        assert!(blank.waiting_for_present());
        assert!(!PresentOrder::ready(later.0));
        drop(first);
        assert!(!blank.waiting_for_present());
        assert!(!PresentOrder::ready(later.0));
        drop(blank);
        assert!(PresentOrder::ready(later.0));
    }

    /// Registration and retained dependencies outlive the guest queue shell.
    #[cfg(windows)]
    #[test]
    fn retired_line_stays_registered_until_its_accepted_work_finishes() {
        if !isolated_sync_queue_test("queue::tests::retired_line_stays_registered_until_its_accepted_work_finishes") {
            return;
        }
        let q = new_queue();
        let (gate, done) = (new_fence(), new_fence());
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(signal(q, done, 1), S_OK);
        register(q);
        let worker = {
            let waiting = lock(&WAITING);
            let mut matches = waiting.iter().filter(|(_, line)| Arc::ptr_eq(line, &queue(q).held));
            let line = matches.next().expect("registered").1.clone();
            assert!(matches.next().is_none(), "registered once");
            line
        };
        assert!(!worker.retired.load(Ordering::Acquire));
        assert_eq!(title_release(q), 0);
        assert!(worker.retired.load(Ordering::Acquire));
        assert!(lock(&WAITING).iter().any(|(_, line)| Arc::ptr_eq(line, &worker)));
        assert_eq!(crate::fence::completed(done), 0);
        assert_eq!(crate::fence::signal(gate, 1), S_OK);
        assert_eq!(crate::fence::completed(done), 1);
        assert!(lock(&worker.commands).is_empty());
        assert!(!lock(&WAITING).iter().any(|(_, line)| Arc::ptr_eq(line, &worker)));
        title_release(gate);
        title_release(done);
    }

    #[cfg(windows)]
    #[test]
    fn busy_queue_drain_allows_independent_progress_and_keeps_wake() {
        if !isolated_sync_queue_test("queue::tests::busy_queue_drain_allows_independent_progress_and_keeps_wake") {
            return;
        }

        let (first, second) = (new_queue(), new_queue());
        let (first_done, second_done) = (new_fence(), new_fence());
        for (q, done) in [(first, first_done), (second, second_done)] {
            lock(&queue(q).held.commands).push(Held::Signal(crate::fence::FenceRef::retain(done), 1));
            register(q);
        }
        let token = queue_token(first);
        let line = queue(first).held.clone();
        let (parked, started) = std::sync::mpsc::channel();
        let (resume, unpark) = std::sync::mpsc::channel();
        let (finished, independent) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let issuer = scope.spawn(move || {
                let mut initial = true;
                line.drain(|| {
                    if std::mem::take(&mut initial) {
                        let _commands = lock(&line.commands);
                        parked.send(()).unwrap();
                        unpark.recv().unwrap();
                        // Simulate a head check that found no ready work.
                        return false;
                    }
                    drain_queue(token, &line)
                })
            });
            started.recv().unwrap();
            let other = scope.spawn(move || {
                release_held();
                finished.send(()).unwrap();
            });
            let progressed = independent.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
            let before_resume = (crate::fence::completed(first_done), crate::fence::completed(second_done));
            resume.send(()).unwrap();
            let rechecked = issuer.join().unwrap();
            other.join().unwrap();
            assert!(progressed, "an independent queue waited for the parked issuer");
            assert_eq!(before_resume, (0, 1));
            assert!(rechecked, "the busy issuer lost its drain request");
            assert_eq!(crate::fence::completed(first_done), 1);
        });
        for object in [first, second, first_done, second_done] {
            assert_eq!(title_release(object), 0);
        }
    }

    /// A queued wait or
    /// signal keeps its fence, whatever the title does with its own
    /// reference, and lets it go when the command has run or the queue is
    /// gone.
    #[cfg(windows)]
    #[test]
    fn a_queued_wait_or_signal_keeps_its_fence() {
        // Other tests can pump the process-wide queue registry. The exact
        // fence reference counts here are scoped to this test's producers.
        if !isolated_sync_queue_test("queue::tests::a_queued_wait_or_signal_keeps_its_fence") {
            return;
        }
        let (q, gate, signalled) = (new_queue(), new_fence(), new_fence());
        assert_eq!(refs(gate), 1);
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(refs(gate), 2, "the queue holds the fence it waits for");
        // The queue waits, so its signal is held behind the wait.
        assert_eq!(signal(q, signalled, 3), S_OK);
        assert_eq!(refs(signalled), 2, "and the fence it will signal");
        // The title lets go of the gate: the fence is still there to be read.
        assert_eq!(title_release(gate), 1);
        assert_eq!(crate::fence::completed(gate), 0);
        // The fence is reached (by the card, here by hand): the wait is
        // passed, the signal made, and both references let go.
        crate::fence::set(gate, 1);
        release_held();
        assert_eq!(crate::fence::completed(signalled), 3);
        assert_eq!(refs(signalled), 1, "the signal has run: only the title's");
        assert!(lock(&queue(q).held.commands).is_empty());
        title_release(signalled);
        title_release(q);

        // A queue released with a wait pending keeps it until it is met.
        let (q, gate) = (new_queue(), new_fence());
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(refs(gate), 2);
        assert_eq!(title_release(q), 0);
        assert_eq!(refs(gate), 2);
        assert_eq!(crate::fence::signal(gate, 1), S_OK);
        assert_eq!(refs(gate), 1);
        title_release(gate);
    }

    /// The reference a queued command holds is another reference to the same
    /// fence, which a clone and a place taker follow.
    #[cfg(windows)]
    #[test]
    fn a_fence_reference_is_counted_and_cloned() {
        let f = new_fence();
        let held = crate::fence::FenceRef::retain(f);
        assert_eq!(held.as_this(), f);
        assert_eq!(refs(f), 2);
        let again = held.clone();
        assert_eq!(refs(f), 3);
        drop(again);
        drop(held);
        assert_eq!(refs(f), 1);
        let none = crate::fence::FenceRef::none();
        let _also = none.clone();
        drop(none);
        title_release(f);
    }

    #[test]
    fn remapped_spans_skips_untouched_ranges_and_joins_adjacent_ones() {
        let base = 0x5_0000_0000;
        let pool = 0x6_0000_0000;
        let ranges = [
            PageRange { kind: 3, start: 0, count: 1024 },
            PageRange { kind: 0, start: 10, count: 2 },
            PageRange { kind: 1, start: 12, count: 3 },
            PageRange { kind: 3, start: 0, count: 500 },
            PageRange { kind: 2, start: 0, count: 4 },
        ];
        let batch = PageBatch { destination: base, count: ranges.len() as u32, ranges: ranges.as_ptr() };
        // SAFETY: the batch borrows the live range array above.
        let plan = unsafe { plan_page_mappings(&[batch], pool, 16, 0) }.unwrap();
        assert_eq!(
            remapped_spans(&plan),
            vec![
                (base + 1024 * PAGE, 5 * PAGE),
                (base + (1024 + 5 + 500) * PAGE, 4 * PAGE),
            ]
        );
        let first = base + 1024 * PAGE;
        assert_eq!(plan, [
            PageMapping { to: first, len: 2 * PAGE, source: PageSource::Consecutive(pool + 10 * PAGE) },
            PageMapping { to: first + 2 * PAGE, len: 3 * PAGE, source: PageSource::Repeated(pool + 12 * PAGE) },
            PageMapping { to: first + 505 * PAGE, len: 4 * PAGE, source: PageSource::Unmap },
        ]);
        let overlap = PageMapping { to: first + PAGE, len: 2 * PAGE, source: PageSource::Unmap };
        assert_eq!(remapped_spans(&[plan[2], overlap, plan[0], plan[1], overlap]), remapped_spans(&plan));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a separate process with a native RTX adapter"]
    fn gen9_gpu_only_batch_hands_off_to_a_native_copy_queue() -> anyhow::Result<()> {
        use crate::gpu_va;
        use crate::object::slot;
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        const VA: u64 = 0x94_0000_0000;
        const FIRST: u64 = VA + 16 * PAGE;
        const SECOND: u64 = VA + 32 * PAGE;
        const OLD: u32 = 0x1234_abcd;
        const NEW: u32 = 0x973b_8130;
        let host = crate::host::host().context("native GPU host")?;
        eprintln!("native guest GPU VA on {}", host.adapter_name().context("adapter name")?.0);
        let buffer = gpu_va::reserve_gpu_uav_buffer(VA, PAGE * 2).context("reserved GPU buffer")?;
        let original = gpu_va::allocate_gpu_page_pool(FIRST, PAGE).context("original page pool")?;
        let next = gpu_va::allocate_gpu_page_pool(SECOND, PAGE * 2).context("replacement page pool")?;
        let (old_backing, cpu) = gpu_va::cpu_pool_fixture(&original);
        let mut dev = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let mut queue = std::ptr::null();
        assert_eq!(create(dev, &QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
        let mut guest_done = std::ptr::null();
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut guest_done), S_OK);
        let batch = slot::<extern "system" fn(This, u32, *const PageBatch, u64, u32, u32) -> HRESULT>(queue, 0xf8);
        let ranges = [PageRange { kind: 0, start: 0, count: 1 }];
        let place = PageBatch { destination: VA, count: 1, ranges: ranges.as_ptr() };
        let neighbor = PageBatch { destination: VA + PAGE, count: 1, ranges: ranges.as_ptr() };
        let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
        let native_desc = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..gpu_va::buffer_desc(PAGE)
        };
        let mut guest_buffer = std::ptr::null();
        let create_at = slot::<extern "system" fn(This, u64, *const crate::resource::ResourceDesc, u32,
            *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(dev, 0x428);
        assert_eq!(create_at(dev, VA, (&raw const native_desc).cast(), u32::MAX, std::ptr::null(), &iid, &mut guest_buffer), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(guest_buffer, 0x58)(guest_buffer), VA);

        let native = buffer.buffer().unwrap();
        let before = host.read_back_buffer(4).context("pre-remap readback")?;
        let independent_before = host.read_back_buffer(4).context("independent pre-remap readback")?;
        let after = host.read_back_buffer(4).context("post-remap readback")?;
        let list = host.new_list()?;
        let output = host.uav_buffer_now(64).context("shader output buffer")?;
        let shader = crate::hlsl::dxc_compile_for("guest GPU VA", r#"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer target : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(1,1,1)]
void main() { target.Store(0, source.Load(0)); }
"#, "main", "cs_6_0").context("GPU VA descriptor test shader")?;
        let bytes = |b: &ID3D12Resource| -> anyhow::Result<u32> {
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the corresponding queue fence completed and b owns 4 bytes.
            unsafe {
                b.Map(0, None, Some(&mut mapped))?;
                let word = mapped.cast::<u32>().read_unaligned();
                b.Unmap(0, None);
                Ok(word)
            }
        };
        // SAFETY: the native queue retains its work and this test holds the
        // lists, allocators and backing for each operation through its fence.
        unsafe {
            assert_eq!(original.write_pool(0, &OLD.to_le_bytes()), Some(1));
            assert_eq!(next.write_pool(0, &NEW.to_le_bytes()), Some(1));
            assert_eq!(next.write_pool(PAGE as usize, &[0xab]), Some(2));
            let (mut guest_copy, mut guest_compute, mut copy_done, mut compute_done) =
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null());
            assert_eq!(create(dev, &QueueDesc { kind: 3, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut guest_copy), S_OK);
            assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut guest_compute), S_OK);
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut copy_done), S_OK);
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut compute_done), S_OK);
            let block_direct: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            host.queue().Wait(&block_direct, 1)?;
            assert_eq!(batch(guest_copy, 1, &place, FIRST, 1, 0), S_OK);
            assert_eq!(signal(guest_copy, copy_done, 1), S_OK);
            assert_eq!(wait(guest_compute, copy_done, 1), S_OK);
            assert_eq!(batch(guest_compute, 1, &place, SECOND, 1, 0), S_OK);
            assert_eq!(signal(guest_compute, compute_done, 1), S_OK);
            let wait_for = |fence, value| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while crate::fence::completed(fence) < value && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                crate::fence::completed(fence) >= value
            };
            let completed_compute = wait_for(compute_done, 1);
            let compute_mapping = buffer.generation_at(0);
            assert_eq!(wait(guest_copy, compute_done, 1), S_OK);
            assert_eq!(batch(guest_copy, 1, &place, FIRST, 1, 0), S_OK);
            assert_eq!(signal(guest_copy, copy_done, 2), S_OK);
            let completed_before_direct = completed_compute && wait_for(copy_done, 2);
            let copy_mapping = buffer.generation_at(0);
            block_direct.Signal(1)?;
            ensure!(completed_before_direct, "guest Compute/Copy remapping waited for unrelated Direct work");
            let compute_mapping = compute_mapping.context("Compute mapped the new backing")?;
            let copy_mapping = copy_mapping.context("Copy restored the original backing")?;
            assert!(copy_mapping.mapping > compute_mapping.mapping);
            assert_ne!(compute_mapping.backing, copy_mapping.backing);
            for fence in [copy_done, compute_done] {
                assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
            }
            assert_eq!(release(guest_copy), 0);
            assert_eq!(release(guest_compute), 0);
            eprintln!("guest Copy -> Compute -> Copy remapped one GPU VA while native Direct was blocked");

            let mut direct_gate = std::ptr::null();
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut direct_gate), S_OK);
            let queue_wait = slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue, signal_slot(queue) + 8);
            assert_eq!(queue_wait(queue, direct_gate, 1), S_OK);
            assert_eq!(batch(queue, 1, &neighbor, SECOND + PAGE, 1, 0), S_OK);
            release_held();
            if behind::on() { behind::drain(); }
            let remap_held = buffer.generation_at(PAGE).is_none();
            assert_eq!(crate::fence::signal(direct_gate, 1), S_OK);
            if behind::on() { behind::drain(); }
            assert_eq!(slot::<extern "system" fn(This) -> u32>(direct_gate, 0x10)(direct_gate), 0);
            ensure!(remap_held, "guest Direct mapping escaped ordinary Wait");
            eprintln!("guest Direct remap respected its ordinary Wait");
            let initial = buffer.generation_at(0).context("original mapping generation")?;
            let adjacent = buffer.generation_at(PAGE).context("neighboring mapping generation")?;
            assert_eq!(adjacent.content, 2);
            assert_eq!(batch(queue, 1, &place, SECOND + 2 * PAGE, 1, 0), E_INVALIDARG);
            let invalid = [
                PageBatch { destination: VA, count: 1, ranges: ranges.as_ptr() },
                PageBatch { destination: VA + 2 * PAGE, count: 1, ranges: ranges.as_ptr() },
            ];
            assert_eq!(batch(queue, 2, invalid.as_ptr(), SECOND, 1, 0), E_INVALIDARG);
            assert_eq!(buffer.generation_at(0), Some(initial));
            assert_eq!(buffer.generation_at(PAGE), Some(adjacent));
            let mut cpu_address = std::ptr::null_mut();
            // Hold a second Map so the CPU view remains accessible after the
            // independent GPU mapping lease is retired.
            cpu.Map(0, None, Some(&mut cpu_address))?;
            assert_eq!(cpu_address.cast::<u32>().read(), OLD);
            let descriptors: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
            })?;
            let native_view = crate::descriptor::host::guest_raw_srv_fixture(guest_buffer, descriptors.GetCPUDescriptorHandleForHeapStart())
                .context("normal descriptor materialization for native guest buffer")?;
            assert_eq!(native_view.as_raw(), native.as_raw());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pipeline: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            let gate: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let producer: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let complete: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let old_done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let initial_ready: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let copy_queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let old_copy: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            old_copy.CopyBufferRegion(&independent_before, 0, native, 0, 4);
            old_copy.Close()?;
            let old_copy: ID3D12CommandList = old_copy.cast()?;
            let copy: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            copy.CopyBufferRegion(&after, 0, native, 0, 4);
            copy.Close()?;
            let copy: ID3D12CommandList = copy.cast()?;
            let event = CreateEventW(None, false, false, None)?;
            host.queue().Signal(&initial_ready, 1)?;
            copy_queue.Wait(&initial_ready, 1)?;
            copy_queue.Wait(&gate, 1)?;
            copy_queue.ExecuteCommandLists(&[Some(old_copy)]);
            copy_queue.Signal(&old_done, 1)?;
            host.queue().Wait(&old_done, 1)?;
            let gated = (|| -> anyhow::Result<()> {
                list.list.SetDescriptorHeaps(&[Some(descriptors.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pipeline);
                list.list.SetComputeRootDescriptorTable(0, descriptors.GetGPUDescriptorHandleForHeapStart());
                list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.list.Dispatch(1, 1, 1);
                list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&before, 0, &output, 0, 4);
                list.list.Close()?;
                host.execute_unwaited(&list, &producer, 1)?;
                assert_eq!(batch(queue, 1, &place, SECOND, 1, 0), S_OK);
                assert_eq!(signal(queue, guest_done, 3), S_OK);
                if behind::on() { behind::drain(); }
                assert_eq!(crate::fence::completed(guest_done), 0);
                let replacement = buffer.generation_at(0).context("replacement mapping generation")?;
                assert!(initial.mapping < replacement.mapping);
                assert_ne!(initial.backing, replacement.backing);
                assert_eq!((initial.content, replacement.content), (1, 1));
                assert_eq!(buffer.generation_at(PAGE), Some(adjacent));
                drop(original);
                gpu_va::collect();
                assert!(old_backing.upgrade().is_some(), "uncompleted mapping fence must retain the old backing");
                copy_queue.Wait(&producer, 2)?;
                copy_queue.ExecuteCommandLists(&[Some(copy)]);
                copy_queue.Signal(&complete, 1)?;
                host.queue().Signal(&producer, 2)?;
                assert_eq!(complete.GetCompletedValue(), 0);
                Ok(())
            })();
            gate.Signal(1)?;
            gated?;
            complete.SetEventOnCompletion(1, event)?;
            let reached = WaitForSingleObject(event, 10_000);
            CloseHandle(event)?;
            ensure!(reached == WAIT_OBJECT_0, "native copy queue did not complete");
            host.device.GetDeviceRemovedReason()?;
            assert_eq!(bytes(&before)?, OLD);
            assert_eq!(bytes(&independent_before)?, OLD);
            assert_eq!(bytes(&after)?, NEW);
            assert_eq!(cpu_address.cast::<u32>().read(), OLD);
            gpu_va::collect();
            assert!(old_backing.upgrade().is_none(), "mapping fence completed and old backing was retired");
            cpu.Unmap(0, None);
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while crate::fence::completed(guest_done) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(crate::fence::completed(guest_done), 3);
        // The usual guest CopyBufferRegion writes back to a normal CPU
        // buffer through Shadow, using this same native source.
        // SAFETY: a private reservation for the guest CPU buffer.
        let cpu_dest = unsafe { VirtualAlloc(std::ptr::null(), PAGE as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!cpu_dest.is_null());
        let mut dest_buffer = std::ptr::null();
        assert_eq!(create_at(dev, cpu_dest as u64, (&raw const native_desc).cast(), u32::MAX,
            std::ptr::null(), &iid, &mut dest_buffer), S_OK);
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
        let list_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let (mut allocator, mut commands) = (std::ptr::null(), std::ptr::null());
        assert_eq!(crate::list::create_allocator(dev, 0, &allocator_iid, &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 0, allocator, std::ptr::null(), &list_iid, &mut commands), S_OK);
        slot::<extern "system" fn(This, This, u64, This, u64, u64)>(commands, 0x78)(commands, dest_buffer, 0, guest_buffer, 0, 4);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        execute(queue, 1, &commands);
        if behind::on() { behind::drain(); }
        crate::host::settle_for_fence();
        // SAFETY: the CPU destination is live after submission and landing.
        assert_eq!(unsafe { cpu_dest.cast::<u32>().read() }, NEW);
        if behind::on() && crate::host::late() {
            const INDEPENDENT: u64 = SECOND + 24 * PAGE;
            let _independent = gpu_va::reserve_gpu_uav_buffer(INDEPENDENT, PAGE).context("independent GPU VA")?;
            let independent = PageBatch { destination: INDEPENDENT, count: 1, ranges: ranges.as_ptr() };
            let (mut remap_queue, mut independent_queue, mut remap_done, mut independent_done) =
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null());
            assert_eq!(create(dev, &QueueDesc { kind: 3, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut remap_queue), S_OK);
            assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut independent_queue), S_OK);
            for fence in [&mut remap_done, &mut independent_done] {
                assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], fence), S_OK);
            }
            // SAFETY: the fence is released before any assertions about progress.
            let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe { host.queue().Wait(&gate, 1)? };
            let started = crate::host::submissions().0;
            execute(queue, 1, &commands);
            execute(queue, 1, &commands);
            assert_eq!(batch(remap_queue, 1, &place, SECOND + PAGE, 1, 0), S_OK);
            assert_eq!(signal(remap_queue, remap_done, 1), S_OK);
            assert_eq!(batch(independent_queue, 1, &independent, SECOND, 1, 0), S_OK);
            assert_eq!(signal(independent_queue, independent_done, 1), S_OK);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while crate::fence::completed(independent_done) == 0 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let progress = crate::fence::completed(independent_done);
            let dependent = crate::fence::completed(remap_done);
            let (issued, retired) = crate::host::submissions();
            unsafe { gate.Signal(1)? };
            ensure!((issued, retired) == (started + 1, started), "the second Execute did not wait for the first recording");
            ensure!(progress == 1, "independent Compute mapping waited for a blocked Direct recording or a blocked Copy mapping");
            ensure!(dependent == 0, "dependent Copy mapping overtook a submitted Direct reader");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while crate::fence::completed(remap_done) == 0 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            ensure!(crate::fence::completed(remap_done) == 1, "Copy mapping failed to retire after the Direct reader");
            behind::drain();
            crate::host::settle_for_fence();
            assert_eq!(unsafe { cpu_dest.cast::<u32>().read() }, 0xab);
            assert_eq!(batch(remap_queue, 1, &place, SECOND, 1, 0), S_OK);
            assert_eq!(signal(remap_queue, remap_done, 2), S_OK);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while crate::fence::completed(remap_done) < 2 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            ensure!(crate::fence::completed(remap_done) == 2, "subsequent Copy remap did not retire");
            for fence in [remap_done, independent_done] {
                assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
            }
            assert_eq!(release(remap_queue), 0);
            assert_eq!(release(independent_queue), 0);
            eprintln!("independent Compute mapping retired while a repeated Execute and a dependent Copy mapping waited for Direct");
        }
        for object in [commands, allocator] {
            assert_eq!(slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
        }
        let copy_span = |dst, dst_offset, src, src_offset| {
            let (mut allocator, mut commands) = (std::ptr::null(), std::ptr::null());
            assert_eq!(crate::list::create_allocator(dev, 0, &allocator_iid, &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, 0, allocator, std::ptr::null(), &list_iid, &mut commands), S_OK);
            slot::<extern "system" fn(This, This, u64, This, u64, u64)>(commands, 0x78)
                (commands, dst, dst_offset, src, src_offset, 4096);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
            execute(queue, 1, &commands);
            if behind::on() { behind::drain(); }
            crate::host::settle_for_fence();
            for object in [commands, allocator] {
                assert_eq!(slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
            }
        };
        let pattern = (0..4096).map(|i| (i * 13 + 19) as u8).collect::<Vec<_>>();
        let adjacent = buffer.generation_at(PAGE);
        // SAFETY: the previous guest copy was landed and the fixture owns 64 KiB.
        unsafe {
            crate::watch::writing(cpu_dest as usize + 4096, pattern.len());
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), cpu_dest.cast::<u8>().add(4096), pattern.len());
            crate::watch::title_memory_written(cpu_dest as usize + 4096, pattern.len(), false);
        }
        let observe_pending = |offset, submit: &mut dyn FnMut() -> anyhow::Result<()>| -> anyhow::Result<u64> {
            // SAFETY: the observer signals this fixture's fence regardless
            // of whether the submission advertises its producer.
            let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe { host.queue().Wait(&gate, 1)? };
            std::thread::scope(|scope| {
                let waiter = scope.spawn(|| {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                    let seen = loop {
                        if gpu_va::pending_write_fixture(&buffer, offset) {
                            break true;
                        }
                        if std::time::Instant::now() >= deadline {
                            break false;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    };
                    let published = buffer.generation_at(0);
                    // SAFETY: the live fence belongs to this test.
                    unsafe { gate.Signal(1).unwrap() };
                    (seen, published)
                });
                let done = submit();
                let (seen, published) = waiter.join().unwrap();
                done?;
                ensure!(seen, "submitted GPU write was never pending");
                Ok(published.context("published tile")?.content)
            })
        };
        assert_eq!(observe_pending(8192, &mut || {
            copy_span(guest_buffer, 8192, dest_buffer, 4096);
            Ok(())
        })?, 1);
        assert_eq!(buffer.generation_at(0).unwrap().content, 3);
        assert_eq!(buffer.generation_at(PAGE), adjacent);
        let (_, next_cpu) = gpu_va::cpu_pool_fixture(&next);
        // SAFETY: the write's host fence completed before this shared view is read.
        unsafe {
            let mut view = std::ptr::null_mut();
            next_cpu.Map(0, None, Some(&mut view))?;
            assert_eq!(std::slice::from_raw_parts(view.cast::<u8>().add(8192), pattern.len()), pattern);
            next_cpu.Unmap(0, None);
        }
        const LOCAL: u64 = SECOND + 16 * PAGE;
        let _local = gpu_va::allocate_vram_page_pool(LOCAL, PAGE).context("device-local tile backing")?;
        assert_eq!(batch(queue, 1, &place, LOCAL, 1, 0), S_OK);
        copy_span(guest_buffer, 8192, dest_buffer, 4096);
        assert_eq!(buffer.generation_at(0).unwrap().content, 1);
        copy_span(dest_buffer, 16 * 1024, guest_buffer, 8192);
        // SAFETY: the CPU destination is live after submission and landing.
        assert_eq!(unsafe { std::slice::from_raw_parts(cpu_dest.cast::<u8>().add(16 * 1024), pattern.len()) }, pattern);
        let shader = crate::hlsl::dxc_compile_for("native GPU VA partial UAV", r#"
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(1,1,1)]
void main() {
    uint previous;
    output.InterlockedAdd(4, 1, previous);
    output.Store(0, 0x9367be12);
    output.Store(8, output.Load(8) ^ 0x6138a5fc);
}
"#, "main", "cs_6_0").context("partial UAV shader")?;
        // SAFETY: all descriptors, programs and resources remain live through
        // both submits. The guest descriptor is resolved by the runtime.
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
            })?;
            let view = crate::descriptor::host::guest_raw_uav_fixture(guest_buffer, 8192 + 16, 32, heap.GetCPUDescriptorHandleForHeapStart());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pipeline: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            let dispatch = |count: usize| -> anyhow::Result<()> {
                let mut lists = Vec::new();
                for _ in 0..count {
                    let list = host.new_list()?;
                    assert!(crate::descriptor::host::prepare_native_uav(&list, &view, true));
                    list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    list.list.SetComputeRootSignature(&root);
                    list.list.SetPipelineState(&pipeline);
                    list.list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
                    list.list.Dispatch(1, 1, 1);
                    list.close();
                    lists.push(list);
                }
                host.execute(&lists.iter().collect::<Vec<_>>());
                host.device.GetDeviceRemovedReason()?;
                Ok(())
            };
            assert_eq!(observe_pending(8192 + 16, &mut || dispatch(1))?, 1);
            assert_eq!(buffer.generation_at(0).unwrap().content, 2);
            copy_span(dest_buffer, 16 * 1024, guest_buffer, 8192);
            let mut expected = pattern;
            let apply = |bytes: &mut [u8]| {
                bytes[16..20].copy_from_slice(&0x9367be12_u32.to_le_bytes());
                let atomic = u32::from_le_bytes(bytes[20..24].try_into().unwrap()).wrapping_add(1);
                bytes[20..24].copy_from_slice(&atomic.to_le_bytes());
                let rmw = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) ^ 0x6138a5fc;
                bytes[24..28].copy_from_slice(&rmw.to_le_bytes());
            };
            apply(&mut expected);
            assert_eq!(std::slice::from_raw_parts(cpu_dest.cast::<u8>().add(16 * 1024), expected.len()), expected);
            assert_eq!(batch(queue, 1, &place, SECOND, 1, 0), S_OK);
            if behind::on() { behind::drain(); }
            dispatch(1)?;
            assert_eq!(buffer.generation_at(0).unwrap().content, 4);
            let mut view = std::ptr::null_mut();
            next_cpu.Map(0, None, Some(&mut view))?;
            assert_eq!(std::slice::from_raw_parts(view.cast::<u8>().add(8192), expected.len()), expected);
            next_cpu.Unmap(0, None);

            use windows_sys::Win32::Foundation::{CloseHandle as CloseSection, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, SEC_RESERVE, UnmapViewOfFile};
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE,
                0, (2 * PAGE) as u32, std::ptr::null());
            ensure!(!section.is_null(), "create ordinary section");
            let identity = crate::inplace::title_memory_section(section as usize, 2 * PAGE, true);
            let source = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, (2 * PAGE) as usize);
            let alias = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, (2 * PAGE) as usize);
            for view in [source, alias] {
                ensure!(!view.Value.is_null(), "ordinary XMem view");
                ensure!(!VirtualAlloc(view.Value, (2 * PAGE) as usize, MEM_COMMIT, PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, (2 * PAGE) as usize, section as usize, 0);
            }
            let baseline = gpu_va::measurements::snapshot();
            let (mut copy_mapping, mut compute_mapping, mut mapping_done) =
                (std::ptr::null(), std::ptr::null(), std::ptr::null());
            assert_eq!(create(dev, &QueueDesc { kind: 3, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut copy_mapping), S_OK);
            assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut compute_mapping), S_OK);
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut mapping_done), S_OK);
            for (page, fill) in [(0, 0x27), (1, 0x31)] {
                let mut expected = vec![fill; PAGE as usize];
                let source_page = source.Value.cast::<u8>().add(page * PAGE as usize);
                let alias_page = alias.Value.cast::<u8>().add(page * PAGE as usize);
                std::ptr::copy_nonoverlapping(expected.as_ptr(), source_page, expected.len());
                identity.publish_content(page as u64 * PAGE, PAGE).unwrap();
                let before_map = gpu_va::measurements::snapshot();
                let mapping_queue = [copy_mapping, compute_mapping][page];
                assert_eq!(batch(mapping_queue, 1, &place, source_page as u64, 1, 0), S_OK);
                assert_eq!(signal(mapping_queue, mapping_done, page as u64 + 1), S_OK);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while crate::fence::completed(mapping_done) < page as u64 + 1 && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                ensure!(crate::fence::completed(mapping_done) == page as u64 + 1, "ordinary native mapping did not retire");
                assert_eq!(gpu_va::measurements::snapshot()[..3], before_map[..3],
                    "publishing an unused mapping must not upload XMem bytes");
                let current = buffer.generation_at(0).unwrap();
                let before = observe_pending(8192 + 16, &mut || dispatch(2))?;
                // Hydration can publish a CPU alias observation after the
                // remap. The pending dispatch must publish a later generation.
                assert!(before >= current.content);
                assert!(buffer.generation_at(0).unwrap().content > before);
                apply(&mut expected[8192..]);
                apply(&mut expected[8192..]);
                let actual = std::slice::from_raw_parts(alias_page, expected.len());
                assert!(actual == expected, "ordinary alias mismatch at {:?}", actual.iter().zip(&expected)
                    .position(|(actual, expected)| actual != expected));
                if page == 1 {
                    crate::host::settle_for_fence();
                    let state = buffer.generation_at(0);
                    let pageable: ID3D12Pageable = gpu_va::mapped_heap_fixture(&buffer, 0).unwrap().cast()?;
                    host.device.Evict(&[Some(pageable.clone())])?;
                    host.device.MakeResident(&[Some(pageable)])?;
                    assert_eq!(buffer.generation_at(0), state);
                    alias_page.add(49152).write(0xeb);
                    expected[49152] = 0xeb;
                    dispatch(1)?;
                    crate::host::settle_for_fence();
                    apply(&mut expected[8192..]);
                    assert!(std::slice::from_raw_parts(source_page, expected.len()) == expected,
                        "restored ordinary heap or CPU alias data changed");
                }
            }
            let end = gpu_va::measurements::snapshot();
            let [to_vram, to_ram, copies, allocations, preparation_ns, waits] = core::array::from_fn(|i| end[i] - baseline[i]);
            eprintln!("ordinary mixed workload: {waits} host fence wait calls, including the test's explicit settles");
            eprintln!("ordinary mixed workload: RAM→VRAM={to_vram} B, VRAM→RAM={to_ram} B, {copies} copy commands");
            eprintln!("ordinary mixed workload: {allocations} GPU tile/command allocations, {preparation_ns} ns CPU mapping-copy preparation");
            assert_eq!(slot::<extern "system" fn(This) -> u32>(mapping_done, 0x10)(mapping_done), 0);
            assert_eq!(release(copy_mapping), 0);
            assert_eq!(release(compute_mapping), 0);
            for view in [source, alias] {
                crate::title_memory_freed(view.Value as usize, (2 * PAGE) as usize);
                assert_ne!(UnmapViewOfFile(view), 0);
            }
            crate::inplace::title_memory_section_gone(section as usize);
            assert_ne!(CloseSection(section), 0);
            eprintln!("ordinary XMem: Copy/Compute remaps issued no transfers until use; atomic and read-modify-write survived repeated dispatch and Evict/MakeResident");
        }
        crate::resource::resource_release(dest_buffer);
        crate::title_memory_freed(cpu_dest as usize, PAGE as usize);
        // SAFETY: the reservation was allocated by this fixture.
        assert_ne!(unsafe { VirtualFree(cpu_dest, 0, MEM_RELEASE) }, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(guest_done, 0x10)(guest_done), 0);
        assert_eq!(crate::resource::resource_release(guest_buffer), 0);
        assert_eq!(release(queue), 0);
        eprintln!("Gen9 BatchX and native Copy read {OLD:#x} before remap, {NEW:#x} after it; CPU VA kept {OLD:#x}");
        eprintln!("guest CopyBufferRegion published 4096 bytes through a shared tile and a device-local tile");
        eprintln!("shader UAV store, atomic and read-modify-write preserved untouched bytes and reused the descriptor after remap");
        Ok(())
    }

    #[test]
    #[ignore = "requires native D3D12 Compute/Copy and ordinary XMem mappings"]
    fn native_buffer_uav_clears_publish_only_the_view_bytes_after_remap() -> anyhow::Result<()> {
        run_native_buffer_uav_clear(2, false, 0)
    }

    #[test]
    #[ignore = "requires native D3D12 Direct/Copy and ordinary XMem mappings"]
    fn direct_buffer_uav_clears_publish_only_the_view_bytes_after_remap() -> anyhow::Result<()> {
        run_native_buffer_uav_clear(0, false, 0)
    }

    #[test]
    #[ignore = "requires native D3D12 Compute/Copy and ordinary XMem mappings"]
    fn native_buffer_uav_rects_preserve_gaps_after_remap() -> anyhow::Result<()> {
        run_native_buffer_uav_clear(2, true, 0)
    }

    #[test]
    #[ignore = "requires native D3D12 Direct/Copy and ordinary XMem mappings"]
    fn direct_buffer_uav_rects_preserve_gaps_after_remap() -> anyhow::Result<()> {
        run_native_buffer_uav_clear(0, true, 0)
    }

    #[test]
    #[ignore = "requires native D3D12 Compute and an ordinary XMem GPU remap"]
    fn native_buffer_uav_clear_heaps_preserve_each_recorded_slot_on_repeat() -> anyhow::Result<()> {
        run_native_buffer_uav_clear(2, true, 64)
    }

    fn run_native_buffer_uav_clear(kind: u32, use_rects: bool, extra_clears: u32) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::gpu_va;
        use crate::object::slot;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT};
        use windows::core::Interface;

        let va = 0xa5_0060_0000 + (u64::from(kind) + 4 * u64::from(use_rects) + u64::from(extra_clears)) * PAGE;
        const BYTES: usize = PAGE as usize;
        static OLD: [[u8; BYTES]; 2] = [[0x53; BYTES], [0xa6; BYTES]];
        let host = crate::host::host().context("native UAV clear host")?;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut section = gpu_va::OrdinarySectionFixture::new(2);
        for (page, initial) in OLD.iter().enumerate() {
            section.write(page * BYTES, initial);
        }
        let reservation = gpu_va::reserve_gpu_uav_buffer(va, PAGE).context("writable reservation")?;
        let mut dev = std::ptr::null();
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        ensure!(kind == 0 || crate::list::native_compute(kind), "requires native Compute");
        let null: This = std::ptr::null();
        let (mut resource, mut allocator, mut commands, mut cpu_heap, mut gpu_heap, mut producer, mut copy, mut fence) =
            (null, null, null, null, null, null, null, null);
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let buffer = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..gpu_va::buffer_desc(PAGE) };
        let create_at = slot::<extern "system" fn(This, u64, *const crate::resource::ResourceDesc, u32,
            *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(dev, 0x428);
        assert_eq!(create_at(dev, va, (&raw const buffer).cast(), u32::MAX, null.cast(), &iid(ID3D12Resource::IID), &mut resource), S_OK);
        assert_eq!(crate::list::create_allocator(dev, kind, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, kind, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        for (flags, heap) in [(0u32, &mut cpu_heap), (1, &mut gpu_heap)] {
            let desc = [0u32, 2, flags, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(dev, desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), heap), S_OK);
        }
        slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &gpu_heap);
        for (kind, queue) in [(kind, &mut producer), (3, &mut copy)] {
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
        }
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);

        let cpu = crate::descriptor::heap(cpu_heap).start;
        let gpu = crate::descriptor::heap(gpu_heap).start;
        let uav = |first, count, format, flags| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: count, Flags: flags, ..Default::default() },
            },
        };
        let rect = |left, right| RECT { left, right, top: 0, bottom: 1 };
        let raw_rects = [rect(6, 8), rect(2, 4), rect(1, 3)];
        let typed_rects = [rect(0, 1), rect(3, 4)];
        let raw_rects = if use_rects { &raw_rects[..] } else { &[] };
        let typed_rects = if use_rects { &typed_rects[..] } else { &[] };
        let raw = uav(16, if use_rects { 8 } else { 4 }, DXGI_FORMAT_R32_TYPELESS, D3D12_BUFFER_UAV_FLAG_RAW);
        for handle in [cpu, gpu] {
            crate::descriptor::create_uav(dev, resource, null, (&raw const raw).cast(), handle);
        }
        let uint = slot::<extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const crate::list::Rect)>(commands, 0x1a8);
        uint(commands, gpu, cpu, resource, &[0x35fe_ac19; 4], raw_rects.len() as u32, raw_rects.as_ptr().cast());
        let step = u64::from(crate::descriptor::increment_size(dev, 0));
        let (cpu, gpu) = (cpu + step, gpu + step);
        if kind == 0 && !use_rects && extra_clears == 0 {
            let typed_uint = uav(24, 4, DXGI_FORMAT_R32_UINT, D3D12_BUFFER_UAV_FLAG_NONE);
            crate::descriptor::create_uav(dev, resource, null, (&raw const typed_uint).cast(), cpu);
            let view = crate::descriptor::view(cpu).context("recorded typed UAV")?;
            let (at, size, desc) = crate::descriptor::host::bounded_typed_buffer_uav(&view).context("bounded typed UAV")?;
            assert_eq!((at, size), (va + 96, 16));
            assert_eq!(desc.Format, DXGI_FORMAT_R32_UINT);
            // SAFETY: the retained description has buffer dimension.
            assert_eq!(unsafe { desc.Anonymous.Buffer.FirstElement }, 0);
            let heap = crate::descriptor::heap(gpu_heap).host().context("native view heap")?;
            let slot = heap.dynamic(1).context("typed UAV slot")?;
            let backing = reservation.buffer().context("typed UAV backing")?;
            ensure!(heap.typed_buffer_uav_at(slot, &view, backing, at - va, desc));
            assert_eq!(heap.shows(slot, backing), Some(true));
            heap.release(heap.id(), slot, 1, true);
        }
        let typed = if use_rects {
            uav(12, 4, DXGI_FORMAT_R32G32_FLOAT, D3D12_BUFFER_UAV_FLAG_NONE)
        } else {
            uav(24, 4, DXGI_FORMAT_R32_FLOAT, D3D12_BUFFER_UAV_FLAG_NONE)
        };
        for handle in [cpu, gpu] {
            crate::descriptor::create_uav(dev, resource, null, (&raw const typed).cast(), handle);
        }
        let float = slot::<extern "system" fn(This, u64, u64, This, *const [f32; 4], u32, *const crate::list::Rect)>(commands, 0x1b0);
        float(commands, gpu, cpu, resource, &[0.75, 0.5, 0.25, 0.0], typed_rects.len() as u32, typed_rects.as_ptr().cast());
        // Overwrite the same guest slots before each clear. Each command
        // must read its own view even across native heap boundaries.
        for i in 0..extra_clears {
            let view = uav(u64::from(64 + 4 * i), 1, DXGI_FORMAT_R32_TYPELESS, D3D12_BUFFER_UAV_FLAG_RAW);
            for handle in [cpu, gpu] {
                crate::descriptor::create_uav(dev, resource, null, (&raw const view).cast(), handle);
            }
            uint(commands, gpu, cpu, resource, &[0x8778_a000 + i; 4], 0, std::ptr::null());
        }
        if extra_clears != 0 {
            let recorded = crate::list::host_list(commands).context("recorded UAV clear heaps")?;
            assert_eq!(recorded.with_clear_views(|arena| arena.chunks()), 3);
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        slot::<extern "system" fn(This) -> u32>(cpu_heap, 0x10)(cpu_heap);

        let wait_params = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        let batch = slot::<extern "system" fn(This, u32, *const PageBatch, u64, u32, u32) -> HRESULT>(copy, 0xf8);
        let native_readback = if use_rects {
            let source = reservation.buffer().context("native GPU backing")?;
            let readback = host.read_back_buffer(PAGE).context("native GPU readback")?;
            let list = host.new_list()?;
            // SAFETY: this test waits for every producer before submitting
            // this native copy. The buffer may promote from COMMON.
            let done: ID3D12Fence = unsafe {
                list.list.CopyBufferRegion(&readback, 0, source, 0, PAGE);
                list.list.Close()?;
                host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?
            };
            Some((list, readback, done))
        } else {
            None
        };
        let mut expected = OLD;
        let writeback = || if kind == 2 { gpu_va::measurements::compute_snapshot()[5] } else { gpu_va::measurements::snapshot()[1] };
        let before = writeback();
        for page in 0..2u32 {
            let ranges = [PageRange { kind: 0, start: page, count: 1 }];
            let mapping = PageBatch { destination: va, count: 1, ranges: ranges.as_ptr() };
            assert_eq!(batch(copy, 1, &mapping, section.address(0), 2, 0), S_OK);
            let value = u64::from(page) * 2 + 1;
            assert_eq!(signal(copy, fence, value), S_OK);
            assert_eq!(wait_x(producer, fence, value, &wait_params), S_OK);
            execute(producer, 1, &commands);
            assert_eq!(signal(producer, fence, value + 1), S_OK);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while crate::fence::completed(fence) < value + 1 {
                ensure!(std::time::Instant::now() < deadline, "native clear did not retire");
                std::thread::yield_now();
            }
            let raw_full = 64..80;
            let typed_full = 96..112;
            let raw = if use_rects { &[68..80, 88..96][..] } else { std::slice::from_ref(&raw_full) };
            let typed = if use_rects { &[96..104, 120..128][..] } else { std::slice::from_ref(&typed_full) };
            let typed_values = [0.75f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat();
            let typed_value = if use_rects { &typed_values[..] } else { &typed_values[..4] };
            for (ranges, value) in [(raw, &0x35fe_ac19u32.to_le_bytes()[..]), (typed, typed_value)] {
                for range in ranges {
                    for element in expected[page as usize][range.clone()].chunks_exact_mut(value.len()) {
                        element.copy_from_slice(value);
                    }
                }
            }
            for i in 0..extra_clears {
                let offset = 256 + i as usize * 16;
                expected[page as usize][offset..offset + 4].copy_from_slice(&(0x8778_a000 + i).to_le_bytes());
            }
            for (page, want) in expected.iter().enumerate() {
                // SAFETY: the submission and its split writeback are retired,
                // and this fixture still owns the committed CPU views.
                let actual = unsafe { std::slice::from_raw_parts(section.address(page * BYTES) as *const u8, BYTES) };
                if let Some(at) = actual.iter().zip(want).position(|(actual, want)| actual != want) {
                    anyhow::bail!("backing page {page}, byte {at}: got {:#04x}, expected {:#04x}", actual[at], want[at]);
                }
            }
            if let Some((list, readback, done)) = &native_readback {
                host.execute_unwaited(list, done, value)?;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                // SAFETY: this test owns a fence on the Direct copy.
                while unsafe { done.GetCompletedValue() } < value {
                    ensure!(std::time::Instant::now() < deadline, "native verification copy did not retire");
                    std::thread::yield_now();
                }
                let mut mapped = std::ptr::null_mut();
                // SAFETY: the native readback copy retired and wrote one page.
                let mismatch = unsafe {
                    readback.Map(0, None, Some(&mut mapped))?;
                    let actual = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES);
                    let mismatch = actual.iter().zip(&expected[page as usize])
                        .position(|(actual, want)| actual != want)
                        .map(|at| (at, actual[at], expected[page as usize][at]));
                    readback.Unmap(0, None);
                    mismatch
                };
                if let Some((at, actual, want)) = mismatch {
                    anyhow::bail!("GPU backing page {page}, byte {at}: got {actual:#04x}, expected {want:#04x}");
                }
            }
        }
        let copied_back = writeback() - before;
        assert_eq!(copied_back, if use_rects { 72 } else { 64 } + 8 * u64::from(extra_clears), "split writeback should include only the cleared bytes");
        assert!(reservation.generation_at(0).is_some());
        assert_eq!(host.log_messages(), None);
        for object in [commands, allocator, gpu_heap, resource, fence, producer, copy, dev] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        let engine = if kind == 2 { "Compute" } else { "Direct" };
        eprintln!("{engine} UAV clear: exact raw and typed views on two ordinary XMem pages after Copy remap; {copied_back} bytes written back");
        Ok(())
    }

    #[test]
    #[ignore = "requires a separate process with a native RTX adapter"]
    fn gen9_dma_list_executes_and_retires_on_guest_copy_queue() -> anyhow::Result<()> {
        use crate::gpu_va;
        use crate::object::slot;
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

        const VA: u64 = 0xa2_0000_0000;
        const BYTES: u64 = 16 * PAGE;
        const POOL: u64 = VA + 4 * BYTES;
        #[repr(C)]
        struct GuestBufferBarrier {
            sync: [u32; 2], access: [u32; 2], resource: This, offset: u64, size: u64,
        }
        const _: () = assert!(size_of::<GuestBufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());
        let host = crate::host::host().context("native GPU host")?;
        let _pool = gpu_va::allocate_vram_page_pool(POOL, BYTES * 2).context("device-local pool")?;
        let reservations = [VA, VA + BYTES, VA + 2 * BYTES].map(|at|
            gpu_va::reserve_gpu_uav_buffer(at, BYTES).expect("native reservation"));
        let mut dev = std::ptr::null();
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let (mut direct, mut dma, mut done) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
        for (kind, queue) in [(0, &mut direct), (3, &mut dma)] {
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
        }
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut done), S_OK);
        let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        let wait_guest = |queue, fence, value| {
            let wait = slot::<extern "system" fn(This, This, u64, *const FenceSyncParams) -> HRESULT>(queue, 0x128);
            assert_eq!(wait(queue, fence, value, &top), S_OK);
        };
        let batch = slot::<extern "system" fn(This, u32, *const PageBatch, u64, u32, u32) -> HRESULT>(dma, 0xf8);
        let pages = (BYTES / PAGE) as u32;
        let ranges = [PageRange { kind: 0, start: 0, count: pages }];
        for (va, page) in [(VA, 0), (VA + BYTES, 1), (VA + 2 * BYTES, 1)] {
            let map = PageBatch { destination: va, count: 1, ranges: ranges.as_ptr() };
            assert_eq!(batch(dma, 1, &map, POOL + page * BYTES, pages, 0), S_OK);
        }
        let until = |value| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while crate::fence::completed(done) < value && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            crate::fence::completed(done) >= value
        };
        assert_eq!(signal(dma, done, 1), S_OK);
        ensure!(until(1), "initial DMA mappings did not retire");
        let cpu = unsafe { VirtualAlloc(std::ptr::null(), BYTES as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        ensure!(!cpu.is_null());
        let pattern = (0..BYTES as usize).map(|i| (i ^ (i >> 7) ^ (i >> 19)) as u8).collect::<Vec<_>>();
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), cpu.cast::<u8>(), pattern.len());
        }
        let buffer_iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
        // Use the ordinary ID3D12CommandAllocator IID for both engines.
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
        let graphics_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let dma_iid = guid(0x30bc77b9, 0x8379, 0x4b25, [0x95, 0xde, 0xb8, 0x58, 0x8c, 0x42, 0x27, 0x5d]);
        let make_buffer = |address, width| {
            let create_at = slot::<extern "system" fn(This, u64, *const crate::resource::ResourceDesc, u32,
                *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(dev, 0x428);
            let desc = D3D12_RESOURCE_DESC {
                Flags: if address == cpu as u64 { D3D12_RESOURCE_FLAG_NONE } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS },
                ..gpu_va::buffer_desc(width)
            };
            let mut resource = std::ptr::null();
            assert_eq!(create_at(dev, address, (&raw const desc).cast(), u32::MAX, std::ptr::null(), &buffer_iid, &mut resource), S_OK);
            resource
        };
        let [source, destination, alias, ram] = [VA, VA + BYTES, VA + 2 * BYTES, cpu as u64].map(|at| make_buffer(at, BYTES));
        let make_list = |kind, iid| {
            let (mut allocator, mut list) = (std::ptr::null(), std::ptr::null());
            assert_eq!(crate::list::create_allocator(dev, kind, &allocator_iid, &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, kind, allocator, std::ptr::null(), iid, &mut list), S_OK);
            (allocator, list)
        };
        let (direct_allocator, upload) = make_list(0, &graphics_iid);
        let direct_copy = slot::<extern "system" fn(This, This, u64, This, u64, u64)>(upload, 0x78);
        direct_copy(upload, source, 0, ram, 0, BYTES);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(upload, 0x48)(upload), S_OK);
        execute(direct, 1, &upload);
        assert_eq!(signal(direct, done, 2), S_OK);
        ensure!(until(2), "upload did not retire");
        let (dma_allocator, list) = make_list(3, &dma_iid);
        let dma_copy = slot::<extern "system" fn(This, This, u64, This, u64, u64)>(list, 0x58);
        let dma_copy_va = slot::<extern "system" fn(This, u64, u64, u64, u32)>(list, 0xc0);
        let record_dma = |list| {
            dma_copy(list, destination, 0, source, 0, BYTES);
            dma_copy_va(list, VA + BYTES, VA + BYTES / 2, BYTES / 2, 0);
            dma_copy(list, source, 0, alias, 0, BYTES / 2);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        };
        record_dma(list);
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        unsafe { host.queue().Wait(&gate, 1)? };
        execute(dma, 1, &list);
        execute(dma, 1, &list);
        let reset = slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50);
        assert_eq!(reset(list, dma_allocator, std::ptr::null()), S_OK);
        assert_eq!(signal(dma, done, 3), S_OK);
        let independent = until(3);
        unsafe { gate.Signal(1)? };
        ensure!(independent, "DMA Execute was serialized behind blocked Direct");
        let (reader_allocator, read) = make_list(0, &graphics_iid);
        let before = reservations[1].generation_at(0).context("DMA content generation")?;
        assert!(before.content >= 4);
        direct_copy(read, ram, 0, alias, 0, BYTES);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(read, 0x48)(read), S_OK);
        execute(direct, 1, &read);
        assert_eq!(signal(direct, done, 4), S_OK);
        ensure!(until(4), "Direct consumer did not retire");
        let expected = pattern[pattern.len() / 2..].repeat(2);
        assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) }, expected);
        if crate::list::native_compute(2) {
            let native_before = gpu_va::measurements::compute_snapshot();
            let thin = crate::list::thin::on();
            let mut compute = std::ptr::null();
            assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut compute), S_OK);
            let compile_pipeline = |name: &str, source: &str| -> anyhow::Result<_> {
                let shader = crate::hlsl::dxc_compile_for(name, source, "main", "cs_6_0")?;
                let (root, pso) = unsafe {
                    let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
                    let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                        ..Default::default()
                    })?;
                    (root, pso)
                };
                Ok((crate::pipeline::host::HostPipeline {
                    compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
                    rects: false, name: name.into(), state: String::new(),
                }, shader))
            };
            let make_pipeline = |name, source| -> anyhow::Result<This> {
                let (pipeline, shader) = compile_pipeline(name, source)?;
                Ok(crate::pipeline::compute_fixture(pipeline, shader))
            };
            let pipeline = make_pipeline("Compute chain fixture", r#"
RWByteAddressBuffer output : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint address = id.x * 4;
    output.Store(address, output.Load(address) ^ 0xA13F25C7u);
}
"#)?;
            let record_dispatch = |kind, address| {
                let (allocator, recording) = make_list(kind, &graphics_iid);
                slot::<extern "system" fn(This, This)>(recording, 0xc8)(recording, pipeline);
                slot::<extern "system" fn(This, u32, u64)>(recording, 0x168)(recording, 0, address);
                assert_eq!(crate::list::is_native_compute_list(recording), kind == 2);
                if !thin {
                    assert_eq!(crate::list::host_list(recording).unwrap().is_native_compute(), kind == 2);
                }
                slot::<extern "system" fn(This, u32, u32, u32)>(recording, 0x70)(recording, (BYTES / (64 * 4)) as u32, 1, 1);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(recording, 0x48)(recording), S_OK);
                (allocator, recording)
            };
            let (compute_allocator, dispatch_list) = record_dispatch(2, VA);
            let (copy_allocator, deliver) = make_list(3, &dma_iid);
            dma_copy(deliver, destination, 0, source, 0, BYTES);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(deliver, 0x48)(deliver), S_OK);
            let compute_gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let direct_marker: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe {
                host.queue().Wait(&compute_gate, 1)?;
                host.queue().Signal(&direct_marker, 1)?;
            }
            execute(compute, 1, &dispatch_list);
            assert_eq!(signal(compute, done, 5), S_OK);
            let independent = until(5) && unsafe { direct_marker.GetCompletedValue() } == 0;
            unsafe { compute_gate.Signal(1)? };
            ensure!(independent, "guest Dispatch did not complete independently of Direct");
            let drain = |copy_wait, read_wait, last| {
                wait_guest(dma, done, copy_wait);
                execute(dma, 1, &deliver);
                assert_eq!(signal(dma, done, read_wait), S_OK);
                wait_guest(direct, done, read_wait);
                execute(direct, 1, &read);
                assert_eq!(signal(direct, done, last), S_OK);
                until(last)
            };
            ensure!(drain(5, 6, 7), "native Compute first readback");
            let changed: Vec<u8> = expected.chunks_exact(4).flat_map(|bytes| {
                (u32::from_le_bytes(bytes.try_into().unwrap()) ^ 0xA13F25C7).to_le_bytes()
            }).collect();
            ensure!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), changed.len()) } == changed,
                "first native Compute readback differs after Dispatch");
            execute(direct, 1, &upload);
            assert_eq!(signal(direct, done, 8), S_OK);
            wait_guest(compute, done, 8);
            execute(compute, 1, &dispatch_list);
            assert_eq!(signal(compute, done, 9), S_OK);
            ensure!(drain(9, 10, 11), "Direct -> Compute -> Copy -> Direct readback");
            ensure!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) } == expected,
                "Direct -> Compute -> Copy -> Direct readback differs after the second Dispatch");
            {
                use windows_sys::Win32::Foundation::{CloseHandle as CloseSection, INVALID_HANDLE_VALUE};
                use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, SEC_RESERVE, UnmapViewOfFile};
                // SAFETY: this test commits the mapped section, retains it
                // through the Compute fence and reads only its mapped page.
                unsafe {
                    let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE,
                        0, PAGE as u32, std::ptr::null());
                    ensure!(!section.is_null(), "split XMem section");
                    let section_id = crate::inplace::title_memory_section(section as usize, PAGE, true);
                    let input = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE as usize);
                    let observer = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE as usize);
                    for view in [input, observer] {
                        ensure!(!view.Value.is_null());
                        ensure!(!VirtualAlloc(view.Value, PAGE as usize, MEM_COMMIT, PAGE_READWRITE).is_null());
                        crate::inplace::title_memory_view(view.Value as usize, PAGE as usize, section as usize, 0);
                    }
                    std::ptr::copy_nonoverlapping(expected.as_ptr(), input.Value.cast::<u8>(), PAGE as usize);
                    section_id.publish_content(0, PAGE).unwrap();
                    let one = [PageRange { kind: 0, start: 0, count: 1 }];
                    let map = PageBatch { destination: VA, count: 1, ranges: one.as_ptr() };
                    assert_eq!(batch(compute, 1, &map, input.Value as u64, 1, 0), S_OK);
                    for (completed, result) in [(12, &changed), (13, &expected)] {
                        execute(compute, 1, &dispatch_list);
                        assert_eq!(signal(compute, done, completed), S_OK);
                        ensure!(until(completed), "ordinary split Compute writeback");
                        assert_eq!(std::slice::from_raw_parts(observer.Value.cast::<u8>(), PAGE as usize),
                            &result[..PAGE as usize]);
                    }
                    assert_eq!(batch(compute, 1, &map, POOL, 1, 0), S_OK);
                    assert_eq!(signal(compute, done, 14), S_OK);
                    ensure!(until(14), "split backing retirement");
                    for view in [input, observer] {
                        crate::title_memory_freed(view.Value as usize, PAGE as usize);
                        assert_ne!(UnmapViewOfFile(view), 0);
                    }
                    assert_ne!(CloseSection(section), 0);
                }
            }
            for (name, mapped_texture, copy_transition, enhanced) in [
                ("named buffer UAV", false, false, false),
                ("named texture UAV", true, false, false),
                ("named buffer copy transition", false, true, false),
                ("mixed Enhanced COPY", false, true, true),
            ] {
                let mut milestones = [std::ptr::null(); 4];
                for fence in &mut milestones {
                    assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], fence), S_OK);
                }
                let [mapped, producer_done, alias_done, disjoint_done] = milestones;
                let wait = |fence, target, time| {
                    let until = std::time::Instant::now() + time;
                    while crate::fence::completed(fence) < target && std::time::Instant::now() < until {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    crate::fence::completed(fence) >= target
                };
                let sec = std::time::Duration::from_secs(3);
                let first = [PageRange { kind: 0, start: 0, count: 1 }];
                let alias_map = PageBatch { destination: VA + 2 * BYTES, count: 1, ranges: first.as_ptr() };
                assert_eq!(batch(dma, 1, &alias_map, POOL, pages, 0), S_OK);
                let mut ordinary = gpu_va::OrdinarySectionFixture::new(1);
                ordinary.write(0, &[0x79; 64]);
                let disjoint_map = PageBatch { destination: VA + BYTES, count: 1, ranges: first.as_ptr() };
                assert_eq!(batch(dma, 1, &disjoint_map, ordinary.address(0), 1, 0), S_OK);
                // Enhanced buffer barriers cover one whole native resource.
                // Reserve exact-width views of these same physical pages.
                let exact = enhanced.then(|| {
                    [VA + 3 * BYTES + PAGE, VA + 3 * BYTES + 2 * PAGE].map(|address|
                        gpu_va::reserve_gpu_uav_buffer(address, PAGE).expect("exact barrier reservation"))
                });
                if let Some(regions) = &exact {
                    for (region, (source, count)) in regions.iter().zip([(POOL, pages), (ordinary.address(0), 1)]) {
                        let map = PageBatch { destination: region.address(), count: 1, ranges: first.as_ptr() };
                        assert_eq!(batch(dma, 1, &map, source, count, 0), S_OK);
                    }
                }
                assert_eq!(signal(dma, mapped, 1), S_OK);
                ensure!(wait(mapped, 1, sec), "physical alias remap did not retire");
                let exact_before = crate::host::place::NARROW_STATS[2].load(Ordering::Relaxed);
                let record = |resource, size| {
                    let (allocator, recording) = make_list(2, &graphics_iid);
                    if enhanced {
                        let mut entry = GuestBufferBarrier {
                            sync: [0x200; 2], access: [0x400, 0x800], resource, offset: 0, size,
                        };
                        let group = D3D12_BARRIER_GROUP {
                            Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1,
                            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: (&raw const entry).cast() },
                        };
                        let mut global = D3D12_GLOBAL_BARRIER {
                            SyncBefore: D3D12_BARRIER_SYNC_COPY, SyncAfter: D3D12_BARRIER_SYNC_COPY,
                            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST, AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        };
                        let global_group = D3D12_BARRIER_GROUP {
                            Type: D3D12_BARRIER_TYPE_GLOBAL, NumBarriers: 1,
                            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                        };
                        let groups = if size == PAGE { [group, global_group] } else { [global_group, group] };
                        let barrier = slot::<extern "system" fn(This, u32, *const D3D12_BARRIER_GROUP)>(recording, 0x490);
                        barrier(recording, groups.len() as u32, groups.as_ptr());
                        // Translation after Close must use its copied tape,
                        // including the resource retained before guest release.
                        entry.resource = std::ptr::null();
                        entry.size = 0;
                        global.SyncAfter = D3D12_BARRIER_SYNC_NONE;
                        std::hint::black_box((&entry, &global));
                        if thin {
                            assert_eq!(crate::resource::resource_release(resource), 1);
                        }
                    } else {
                        let entry = if copy_transition {
                            crate::list::Barrier::copy_destination_to_source(resource)
                        } else {
                            crate::list::Barrier::named_uav(resource)
                        };
                        let barrier = slot::<extern "system" fn(This, u32, *const crate::list::Barrier, u32, *mut std::ffi::c_void)>(recording, 0x460);
                        barrier(recording, 1, &entry, 0, std::ptr::null_mut());
                    }
                    assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(recording, 0x48)(recording), S_OK);
                    (allocator, recording)
                };
                // Both reservations still alias elsewhere. Each texture has
                // only the individually remapped page in its guest layout.
                let make_texture = |va| {
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64,
                        DepthOrArraySize: 1, MipLevels: 1,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT(0x100 | xorcist_formats::texture::Swizzle::SW_64KB_R_X.0 as i32),
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    };
                    let mut view = std::ptr::null();
                    assert_eq!(crate::resource::create_at_address(dev, va, (&raw const desc).cast(), 0,
                        std::ptr::null(), &buffer_iid, &mut view), S_OK);
                    assert_eq!(crate::resource::mapped_texture(view).unwrap().0.bytes, PAGE);
                    view
                };
                let make_view = |address| if mapped_texture { make_texture(address) } else { make_buffer(address, PAGE) };
                let (alias_page, disjoint_page) = exact.as_ref().map_or_else(
                    || (make_view(VA + 2 * BYTES), make_view(VA + BYTES)),
                    |regions| (make_view(regions[0].address()), make_view(regions[1].address())),
                );
                let (alias_allocator, alias_barrier) = record(alias_page, PAGE);
                let (disjoint_allocator, disjoint_barrier) = record(disjoint_page, u64::MAX);
                let mut aliased_queue = std::ptr::null();
                let mut disjoint_queue = std::ptr::null();
                for queue in [&mut aliased_queue, &mut disjoint_queue] {
                    assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
                }
                let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                let previous = gpu_va::gate_dma_fixture(queue_token(compute).id, &gate)?;
                execute(compute, 1, &dispatch_list);
                assert_eq!(signal(compute, producer_done, 1), S_OK);
                let deadline = std::time::Instant::now() + sec;
                while gpu_va::dma_marker_fixture(queue_token(compute).id) <= previous && std::time::Instant::now() < deadline {
                    std::thread::yield_now();
                }
                let issued = gpu_va::dma_marker_fixture(queue_token(compute).id) > previous;
                let before = gpu_va::measurements::compute_snapshot();
                execute(aliased_queue, 1, &alias_barrier);
                assert_eq!(signal(aliased_queue, alias_done, 1), S_OK);
                execute(disjoint_queue, 1, &disjoint_barrier);
                assert_eq!(signal(disjoint_queue, disjoint_done, 1), S_OK);
                let unrelated_completed = wait(disjoint_done, 1, sec);
                let alias_waited = !wait(alias_done, 1, std::time::Duration::from_millis(100));
                unsafe { gate.Signal(1)? };
                ensure!(issued && unrelated_completed && alias_waited && wait(alias_done, 1, sec)
                    && wait(producer_done, 1, sec), "{name} barrier must wait only for the physical alias: producer issued {issued}, disjoint completed {unrelated_completed}, alias waited {alias_waited}");
                let after = gpu_va::measurements::compute_snapshot();
                assert_eq!(after[4..], before[4..], "a barrier on dirty split backing must not transfer contents");
                if enhanced {
                    assert_eq!(crate::host::place::NARROW_STATS[2].load(Ordering::Relaxed), exact_before + 2,
                        "both guest Enhanced calls must reach the native emitter");
                }
                if copy_transition {
                    wait_guest(direct, alias_done, 1);
                    execute(direct, 1, &read);
                    assert_eq!(signal(direct, alias_done, 2), S_OK);
                    ensure!(wait(alias_done, 2, sec), "Direct consumer did not retire after Compute copy transition");
                    // SAFETY: the live readback view has the tested length
                    // and its CPU-visible fence has completed.
                    let output = unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) };
                    assert_eq!(&output[..PAGE as usize], &changed[..PAGE as usize], "remapped page must contain the producer's writes");
                    assert_eq!(&output[PAGE as usize..], &expected[PAGE as usize..], "the other physical pages must retain their data");
                }
                // Restore the dispatch's bytes and both original mappings.
                execute(compute, 1, &dispatch_list);
                assert_eq!(signal(compute, producer_done, 2), S_OK);
                ensure!(wait(producer_done, 2, sec), "restore first backing");
                for map in [&alias_map, &disjoint_map] {
                    assert_eq!(batch(dma, 1, map, POOL + BYTES, pages, 0), S_OK);
                }
                assert_eq!(signal(dma, mapped, 2), S_OK);
                ensure!(wait(mapped, 2, sec), "restore original alias mapping");
                if !enhanced || !thin {
                    for resource in [alias_page, disjoint_page] {
                        slot::<extern "system" fn(This) -> u32>(resource, 0x10)(resource);
                    }
                }
                for object in [alias_barrier, alias_allocator, disjoint_barrier, disjoint_allocator,
                    aliased_queue, disjoint_queue, mapped, producer_done, alias_done, disjoint_done] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
                eprintln!("Native Compute: {name} barrier waited for a physical alias; disjoint split XMem barrier retired with zero transfers");
                if copy_transition {
                    eprintln!("Direct readback after Compute copy transition verified {BYTES} bytes including the remapped page and its neighbours");
                }
                if enhanced {
                    eprintln!("Guest mixed Enhanced Barrier 0x490 reached the native Compute emitter in both group orders (Thin={thin})");
                }
            }
            {
                let mut other = std::ptr::null();
                let mut other_done = std::ptr::null();
                assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut other), S_OK);
                assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut other_done), S_OK);
                let local_gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                let guest = queue_token(compute).id;
                let previous = gpu_va::gate_dma_fixture(guest, &local_gate)?;
                execute(compute, 1, &dispatch_list);
                assert_eq!(signal(compute, done, 15), S_OK);
                let start = std::time::Instant::now();
                while gpu_va::dma_marker_fixture(guest) == previous && start.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let issued = gpu_va::dma_marker_fixture(guest) > previous;
                execute(other, 1, &dispatch_list);
                assert_eq!(signal(other, other_done, 1), S_OK);
                // Submit unrelated Copy work while the second worker is
                // parked on the first recording's exact retirement fence.
                let mut independent_done = std::ptr::null();
                assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut independent_done), S_OK);
                let independent_map = PageBatch { destination: VA + BYTES, count: 1, ranges: ranges.as_ptr() };
                assert_eq!(batch(dma, 1, &independent_map, POOL + BYTES, pages, 0), S_OK);
                assert_eq!(signal(dma, independent_done, 1), S_OK);
                let wait_fence = |fence| {
                    let start = std::time::Instant::now();
                    while crate::fence::completed(fence) < 1 && start.elapsed().as_secs() < 3 {
                        std::thread::yield_now();
                    }
                    crate::fence::completed(fence) == 1
                };
                let independent = wait_fence(independent_done);
                let waiting = crate::fence::completed(other_done) == 0;
                unsafe { local_gate.Signal(1)? };
                ensure!(issued && waiting && independent && until(15) && wait_fence(other_done),
                    "repeating a recording on another Compute queue must retire only that recording");
                for object in [independent_done, other_done, other] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
            }
            {
                let (second_allocator, second) = record_dispatch(2, VA);
                let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                let guest = queue_token(compute).id;
                let previous = gpu_va::gate_dma_fixture(guest, &gate)?;
                execute(compute, 1, &dispatch_list);
                execute(compute, 1, &second);
                assert_eq!(signal(compute, done, 16), S_OK);
                let start = std::time::Instant::now();
                while gpu_va::dma_marker_fixture(guest) < previous + 2 && start.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let issued = gpu_va::dma_marker_fixture(guest) == previous + 2;
                let not_retired = crate::fence::completed(done) < 16;
                unsafe { gate.Signal(1)? };
                ensure!(issued && not_retired && until(16), "distinct Compute flights waited for retirement");
                for object in [second, second_allocator] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
                eprintln!("RTX native Compute: two distinct submissions issued behind one closed GPU gate");
            }
            {
                let before_a = reservations[0].generation_at(0).context("first tile")?.content;
                let before_b = reservations[1].generation_at(0).context("second tile")?.content;
                let (allocator, recording) = record_dispatch(2, VA + BYTES);
                let (mut other, mut waiting, mut other_done, mut waiting_done) =
                    (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null());
                for queue in [&mut other, &mut waiting] {
                    assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
                }
                for fence in [&mut other_done, &mut waiting_done] {
                    assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], fence), S_OK);
                }
                let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                let guest = queue_token(compute).id;
                let previous = gpu_va::gate_dma_fixture(guest, &gate)?;
                execute(compute, 1, &dispatch_list);
                assert_eq!(signal(compute, done, 17), S_OK);
                let started = std::time::Instant::now();
                while gpu_va::dma_marker_fixture(guest) == previous && started.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let first_issued = gpu_va::dma_marker_fixture(guest) > previous;
                let waits = gpu_va::measurements::COMPUTE_RECORDING_WAITS.load(Ordering::Acquire);
                execute(waiting, 2, [dispatch_list, recording].as_ptr());
                let started = std::time::Instant::now();
                while gpu_va::measurements::COMPUTE_RECORDING_WAITS.load(Ordering::Acquire) == waits && started.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let blocked = gpu_va::measurements::COMPUTE_RECORDING_WAITS.load(Ordering::Acquire) > waits;
                let waiting_guest = queue_token(waiting).id;
                // This later Execute belongs in the native worker's FIFO even
                // while the first flight waits for an earlier recording use.
                // It must not issue before that flight or block other lanes.
                let alias_before = reservations[2].generation_at(0).context("alias before queued remaps")?;
                let tile = [PageRange { kind: 0, start: 0, count: 1 }];
                let alias_remap = PageBatch { destination: VA + 2 * BYTES, count: 1, ranges: tile.as_ptr() };
                assert_eq!(batch(waiting, 1, &alias_remap, POOL, 1, 0), S_OK);
                assert_eq!(batch(waiting, 1, &alias_remap, POOL + BYTES, 1, 0), S_OK);
                execute(waiting, 1, &recording);
                assert_eq!(signal(waiting, waiting_done, 1), S_OK);
                let admission_started = std::time::Instant::now();
                while gpu_va::native_work_count(waiting_guest) < 4 && admission_started.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let admitted = gpu_va::native_work_count(waiting_guest) == 4;
                let not_issued = gpu_va::dma_marker_fixture(waiting_guest) == 0;
                let alias_while_blocked = reservations[2].generation_at(0).context("blocked alias mapping")?;
                // This list also appears in the waiting batch. That batch
                // may not keep its recording lock while waiting for X.
                execute(other, 1, &recording);
                assert_eq!(signal(other, other_done, 1), S_OK);
                let started = std::time::Instant::now();
                while crate::fence::completed(other_done) < 1 && started.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let independent = crate::fence::completed(other_done) == 1;
                let observed_b = reservations[1].generation_at(0);
                let observed_a = reservations[0].generation_at(0);
                unsafe { gate.Signal(1)? };
                let started = std::time::Instant::now();
                while crate::fence::completed(waiting_done) < 1 && started.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                ensure!(first_issued && blocked && admitted && not_issued && independent && until(17)
                    && crate::fence::completed(waiting_done) == 1,
                    "the native FIFO did not admit its tail or blocked independent progress");
                assert_eq!(gpu_va::dma_marker_fixture(waiting_guest), 4);
                assert_eq!(alias_while_blocked.mapping, alias_before.mapping);
                let alias_after = reservations[2].generation_at(0).context("alias after queued remaps")?;
                assert!(alias_after.mapping > alias_before.mapping);
                assert_eq!(alias_after.backing, alias_before.backing);
                assert!(observed_b.context("second tile at fence")?.content > before_b);
                assert_eq!(observed_a.context("first tile behind gate")?.content, before_a);
                for object in [recording, allocator, other_done, waiting_done, other, waiting] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
                eprintln!("RTX native Compute: a later producer published its disjoint range on the same backing");
            }
            {
                #[repr(C)]
                struct SignatureDesc { stride: u32, count: u32, arguments: *const [u32; 4], nodes: u32 }
                let argument_va = VA + 3 * BYTES;
                let argument_pool = POOL + 2 * BYTES;
                let _pool = gpu_va::allocate_vram_page_pool(argument_pool, PAGE * 2).context("indirect backing")?;
                let _reservation = gpu_va::reserve_gpu_uav_buffer(argument_va, PAGE).context("indirect reservation")?;
                let arguments = make_buffer(argument_va, PAGE);
                // The guest layout deliberately differs from the translated
                // host layout. Guest root slot 2 DWORD 1 is host slot 1 DWORD 2.
                let guest_root_shader = crate::hlsl::dxc_compile_for("guest indirect root ABI", r#"
[RootSignature("UAV(u0), CBV(b14), RootConstants(num32BitConstants=3,b0)")]
[numthreads(1,1,1)]
void main() {}
"#, "main", "cs_6_0")?;
                let mut guest_root = std::ptr::null();
                assert_eq!(crate::root::create(dev, 0, guest_root_shader.as_ptr(), guest_root_shader.len(),
                    &crate::root::ROOT_SIGNATURE_IIDS[0], &mut guest_root), S_OK);
                let records = [[5, 2, 1, 1], [2, 0, 0, 0]];
                let desc = SignatureDesc { stride: 16, count: 2, arguments: records.as_ptr(), nodes: 0 };
                let iid = guid(0xc36a797c, 0xec80, 0x4f0a, [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1]);
                let mut signature = std::ptr::null();
                let create_signature = slot::<extern "system" fn(This, *const SignatureDesc, This, *const Iid, *mut This) -> HRESULT>(dev, 0x148);
                assert_eq!(create_signature(dev, &desc, guest_root, &iid, &mut signature), S_OK);
                let (consumer, shader) = compile_pipeline("GPU indirect dispatch parity", r#"
cbuffer Options : register(b0) { uint ignored; uint inherited; uint token; };
RWByteAddressBuffer output : register(u0);
[RootSignature("UAV(u0), RootConstants(num32BitConstants=3,b0)")]
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint previous;
    output.InterlockedXor(id.x * 4, inherited ^ token, previous);
}
"#)?;
                let indirect_consumer = crate::pipeline::compute_indirect_fixture(consumer, shader, 3,
                    [(1, 2), (2, 1)].into_iter().map(|(index, dword)| xorcist_shader::emit::UserData {
                        index, dword, slot: 2, root: xorcist_shader::RootType::Constants,
                    }).collect());
                const RESET_XOR: u32 = 0x1719_A9C7;
                const SECOND_XOR: u32 = 0xB02F_1574;
                let xor_words = |bytes: &mut [u8], groups: u32, mask: u32| {
                    for bytes in bytes.chunks_exact_mut(4).take(groups as usize * 64) {
                        let word = u32::from_le_bytes(bytes.try_into().unwrap());
                        bytes.copy_from_slice(&(word ^ mask).to_le_bytes());
                    }
                };
                let indirect_producer = make_pipeline("GPU indirect arguments and count", r#"
RWByteAddressBuffer arguments : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(1,1,1)]
void main() {
    uint2 seed = arguments.Load2(48);
    arguments.Store4(0, uint4(0xA13F25C7u ^ 0x1719A9C7u, seed.y, 1, 1));
    arguments.Store4(16, uint4(0xB02F1574u ^ 0x1719A9C7u, 2, 1, 1));
    arguments.Store4(32, uint4(0xC4467165u ^ 0x1719A9C7u, 1, 1, 1));
    arguments.Store(48, seed.x ^ 0xAB012345u);
}
"#)?;
                let bind_producer = |recording| {
                    slot::<extern "system" fn(This, This)>(recording, 0xc8)(recording, indirect_producer);
                    slot::<extern "system" fn(This, u32, u64)>(recording, 0x168)(recording, 0, argument_va);
                };
                let record_indirect = |target, scoped, max| {
                    let (allocator, recording) = make_list(2, &graphics_iid);
                    if scoped {
                        bind_producer(recording);
                        let dispatch = slot::<extern "system" fn(This, u32, u32, u32)>(recording, 0x70);
                        let barrier = slot::<extern "system" fn(This, u32, *const D3D12_BARRIER_GROUP)>(recording, 0x490);
                        for (scope, access, size) in [(0x80, 0x10, PAGE), (0x800, 0x200, u64::MAX)] {
                            dispatch(recording, 1, 1, 1);
                            let entry = GuestBufferBarrier {
                                sync: [0x80, scope], access: [0x10, access], resource: arguments, offset: 0, size,
                            };
                            let group = D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: (&raw const entry).cast() },
                            };
                            barrier(recording, 1, &group);
                        }
                    }
                    slot::<extern "system" fn(This, This)>(recording, 0xc8)(recording, indirect_consumer);
                    slot::<extern "system" fn(This, This)>(recording, 0x108)(recording, guest_root);
                    slot::<extern "system" fn(This, u32, u32, u32)>(recording, 0x128)(recording, 2, 0xDAEA_3D12, 1);
                    slot::<extern "system" fn(This, u32, u32, u32)>(recording, 0x128)(recording, 2, RESET_XOR, 2);
                    slot::<extern "system" fn(This, u32, u64)>(recording, 0x168)(recording, 0, target);
                    let issue = slot::<extern "system" fn(This, This, u32, This, u64, This, u64)>(recording, 0x1e8);
                    let args = if max == 0 { ram } else { arguments };
                    issue(recording, signature, max, args, 0, arguments, 48);
                    // The indirect guest root DWORD is now zero. This uses
                    // the still-bound neighbor, even when the GPU count is zero.
                    slot::<extern "system" fn(This, u32, u32, u32)>(recording, 0x70)(recording, 1, 1, 1);
                    assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(recording, 0x48)(recording), S_OK);
                    (allocator, recording)
                };
                let (allocator, recording) = record_indirect(VA, false, 2);
                let (second_allocator, second) = record_indirect(VA + BYTES, false, 2);
                let exact_before = crate::host::place::NARROW_STATS[2].load(Ordering::Relaxed);
                let (scoped_allocator, scoped) = record_indirect(VA, true, 2);
                let (zero_allocator, zero) = record_indirect(VA, false, 0);
                // The native lists keep the translated command signature.
                // The guest may release its signature and root before either runs.
                for object in [signature, guest_root] { crate::object::release(object); }
                let (producer_allocator, producer) = make_list(2, &graphics_iid);
                bind_producer(producer);
                slot::<extern "system" fn(This, u32, u32, u32)>(producer, 0x70)(producer, 1, 1, 1);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(producer, 0x48)(producer), S_OK);
                let (copy_allocator, upload_args) = make_list(0, &graphics_iid);
                direct_copy(upload_args, arguments, 48, ram, 0, 8);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(upload_args, 0x48)(upload_args), S_OK);
                let argument_pages = [PageRange { kind: 0, start: 0, count: 1 }];
                let map = PageBatch { destination: argument_va, count: 1, ranges: argument_pages.as_ptr() };
                let full_groups = (BYTES / (64 * 4)) as u32;
                let mut reference = expected.clone();
                for (page, completed, count) in [(0, 18, 0u32), (1, 23, 1), (0, 28, 2), (1, 33, 3)] {
                    // The scoped list runs two dependent producer dispatches.
                    // Without the first write, the second would leave a large
                    // count and ExecuteIndirect would run two records, not one.
                    let seed = [if count == 1 { count } else { count ^ 0xAB012345 }, full_groups];
                    assert_eq!(batch(compute, 1, &map, argument_pool + page * PAGE, 1, 0), S_OK);
                    assert_eq!(signal(compute, done, completed), S_OK);
                    ensure!(until(completed), "indirect argument remap");
                    unsafe {
                        crate::watch::writing(cpu as usize, 8);
                        std::ptr::copy_nonoverlapping(seed.as_ptr(), cpu.cast::<u32>(), seed.len());
                        crate::watch::title_memory_written(cpu as usize, 8, false);
                    }
                    execute(direct, 1, &upload_args);
                    assert_eq!(signal(direct, done, completed + 1), S_OK);
                    wait_guest(compute, done, completed + 1);
                    if count == 1 {
                        execute(compute, 1, &scoped);
                    } else {
                        execute(compute, 1, &producer);
                        execute(compute, 1, &recording);
                    }
                    assert_eq!(signal(compute, done, completed + 2), S_OK);
                    ensure!(drain(completed + 2, completed + 3, completed + 4), "native indirect dispatch readback");
                    for (groups, mask) in [(full_groups, 0xA13F25C7), (2, SECOND_XOR)].into_iter().take(count.min(2) as usize) {
                        xor_words(&mut reference, groups, mask);
                    }
                    xor_words(&mut reference, 1, RESET_XOR);
                    let actual = unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), reference.len()) };
                    if let Some((at, (&found, &wanted))) = actual.iter().zip(&reference).enumerate().find(|(_, (a, b))| a != b) {
                        anyhow::bail!("GPU-written indirect count {count} after remap: byte {at} was {found:#04x}, expected {wanted:#04x}");
                    }
                }
                assert_eq!(crate::host::place::NARROW_STATS[2].load(Ordering::Relaxed), exact_before + 2,
                    "both guest UAV scopes must reach the native emitter");
                eprintln!("RTX native Compute: UAV dependency and indirect argument visibility checked in the same list (Thin={thin})");
                execute(compute, 1, &dispatch_list);
                assert_eq!(signal(compute, done, 38), S_OK);
                ensure!(drain(38, 39, 40), "restore after indirect dispatch verification");
                assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) }, expected);

                let (source_reader_allocator, read_source) = make_list(0, &graphics_iid);
                direct_copy(read_source, ram, 0, source, 0, BYTES);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(read_source, 0x48)(read_source), S_OK);
                let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                let guest = queue_token(compute).id;
                let previous = gpu_va::gate_dma_fixture(guest, &gate)?;
                execute(compute, 1, &recording);
                execute(compute, 1, &second);
                assert_eq!(signal(compute, done, 41), S_OK);
                let start = std::time::Instant::now();
                while gpu_va::dma_marker_fixture(guest) < previous + 2 && start.elapsed().as_secs() < 3 {
                    std::thread::yield_now();
                }
                let both_issued = gpu_va::dma_marker_fixture(guest) == previous + 2;
                let pending = crate::fence::completed(done) < 41;
                unsafe { gate.Signal(1)? };
                ensure!(both_issued && pending && until(41), "both ExecuteIndirect flights must issue before retirement");
                let mut two_dispatches = changed.clone();
                xor_words(&mut two_dispatches, 2, SECOND_XOR);
                xor_words(&mut two_dispatches, 1, RESET_XOR);
                for (reader, value) in [(read_source, 42), (read, 43)] {
                    wait_guest(direct, done, value - 1);
                    execute(direct, 1, &reader);
                    assert_eq!(signal(direct, done, value), S_OK);
                    ensure!(until(value), "independent indirect flight readback");
                    assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), two_dispatches.len()) }, two_dispatches);
                }
                unsafe {
                    crate::watch::writing(cpu as usize, expected.len());
                    std::ptr::copy_nonoverlapping(expected.as_ptr(), cpu.cast::<u8>(), expected.len());
                    crate::watch::title_memory_written(cpu as usize, expected.len(), false);
                }
                execute(direct, 1, &upload);
                assert_eq!(signal(direct, done, 44), S_OK);
                ensure!(drain(44, 45, 46), "restore after parallel indirect flights");
                assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) }, expected);
                // The argument buffer still contains a nonzero GPU count.
                // The CPU's maximum suppresses every record, while the
                // following direct dispatch sees the reset DWORD and its
                // inherited neighbour in the same bound pipeline.
                execute(compute, 1, &zero);
                assert_eq!(signal(compute, done, 47), S_OK);
                ensure!(drain(47, 48, 49), "zero-maximum indirect root reset");
                let mut zero_reference = expected.clone();
                xor_words(&mut zero_reference, 1, RESET_XOR);
                assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), zero_reference.len()) }, zero_reference);
                execute(compute, 1, &zero);
                assert_eq!(signal(compute, done, 50), S_OK);
                ensure!(drain(50, 51, 52), "restore after zero-maximum indirect root reset");
                assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) }, expected);
                for object in [recording, allocator, producer, producer_allocator, indirect_producer, indirect_consumer, upload_args,
                    copy_allocator, arguments, second, second_allocator, scoped, scoped_allocator, read_source, source_reader_allocator,
                    zero, zero_allocator] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
                eprintln!("RTX native ExecuteIndirect: remapped GPU-written root constants and counts 0, 1, 2, 3 with max 2, reset and inherited DWORDs, two simultaneous flights; {BYTES} bytes verified per output");
            }
            let native_after = gpu_va::measurements::compute_snapshot();
            let [prep, hold, wait, refresh, up, down]: [u64; 6] = std::array::from_fn(|i| native_after[i] - native_before[i]);
            eprintln!("RTX native Compute ledger: prepare={prep} ns BINDINGS hold={hold} ns wait={wait} ns refresh={refresh} ns RAM -> VRAM={up} B VRAM -> RAM={down} B");
            if crate::asked_for!("XORCIST_NATIVE_COMPUTE_BENCH") {
                let (reference_allocator, reference) = record_dispatch(0, VA);
                let mut samples = [Vec::new(), Vec::new()];
                let mut value = 53;
                let warmup = 10;
                let pairs = 100;
                let mut transformed = false;
                for pair in 0..warmup + pairs {
                    for route in [pair % 2, 1 - pair % 2] {
                        let (queue, recording) = [(direct, reference), (compute, dispatch_list)][route];
                        let started = std::time::Instant::now();
                        execute(queue, 1, &recording);
                        assert_eq!(signal(queue, done, value), S_OK);
                        let issued = started.elapsed();
                        while crate::fence::completed(done) < value {
                            ensure!(started.elapsed().as_secs() < 3, "Compute benchmark fence did not retire");
                            std::hint::spin_loop();
                        }
                        if pair >= warmup {
                            samples[route].push((issued.as_nanos(), started.elapsed().as_nanos()));
                        }
                        transformed = !transformed;
                        ensure!(drain(value, value + 1, value + 2), "Compute route A/B readback");
                        let reference_bytes = if transformed { &changed } else { &expected };
                        let observed = unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), reference_bytes.len()) };
                        assert_eq!(observed, reference_bytes.as_slice(), "pair {pair}, route {route}");
                        value += 3;
                    }
                }
                for (route, measurements) in ["Direct", "Compute"].into_iter().zip(samples) {
                    let quantile = |issue, rank| {
                        let mut data = measurements.iter().map(|&(cpu, fence)| if issue { cpu } else { fence }).collect::<Vec<_>>();
                        data.sort_unstable();
                        data[rank]
                    };
                    eprintln!("RTX warm Dispatch {route}: n={pairs} issue ns median={} p95={} p99={} fence ns median={} p95={} p99={}",
                        quantile(true, pairs / 2), quantile(true, pairs * 95 / 100 - 1), quantile(true, pairs * 99 / 100 - 1),
                        quantile(false, pairs / 2), quantile(false, pairs * 95 / 100 - 1), quantile(false, pairs * 99 / 100 - 1));
                }
                for object in [reference, reference_allocator] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
            }
            for object in [deliver, dispatch_list, copy_allocator, compute_allocator, pipeline, compute] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
            eprintln!("RTX native Compute: Dispatch retired with Direct blocked; chain verified {BYTES} bytes; split UAV writebacks verified {PAGE} bytes through CPU alias");
        }
        if std::env::var_os("XORCIST_DMA_WARM_COMPARE").is_some() {
            let (reference_allocator, reference) = make_list(0, &graphics_iid);
            direct_copy(reference, destination, 0, source, 0, BYTES);
            direct_copy(reference, destination, 0, source, BYTES / 2, BYTES / 2);
            direct_copy(reference, source, 0, alias, 0, BYTES / 2);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(reference, 0x48)(reference), S_OK);
            record_dma(list);
            let mut measures = [Vec::new(), Vec::new()];
            const WARMUP: u64 = 10;
            const PAIRS: u64 = 36;
            let wait_spin = |value| {
                let start = std::time::Instant::now();
                while crate::fence::completed(done) < value {
                    if start.elapsed() >= std::time::Duration::from_secs(3) {
                        return false;
                    }
                    std::thread::yield_now();
                }
                true
            };
            for pair in 0..WARMUP + PAIRS {
                for turn in 0..2 {
                    let route = ((pair + turn) % 2) as usize;
                    let (queue, commands) = [(direct, reference), (dma, list)][route];
                    let value = 5 + (pair * 2 + turn) * 2;
                    let start = std::time::Instant::now();
                    execute(queue, 1, &commands);
                    assert_eq!(signal(queue, done, value), S_OK);
                    let issue = start.elapsed().as_nanos();
                    ensure!(wait_spin(value), "measured DMA submission timed out");
                    let total = start.elapsed().as_nanos();
                    execute(direct, 1, &read);
                    assert_eq!(signal(direct, done, value + 1), S_OK);
                    ensure!(wait_spin(value + 1), "measured DMA output did not land");
                    assert_eq!(unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()) }, expected);
                    if pair >= WARMUP {
                        measures[route].push((issue, total));
                    }
                }
            }
            for (route, times) in ["Direct", "Copy"].into_iter().zip(measures) {
                let percentile = |column: fn(&(u128, u128)) -> u128, pct: usize| {
                    let mut sorted: Vec<_> = times.iter().map(column).collect();
                    sorted.sort_unstable();
                    sorted[(sorted.len() * pct).div_ceil(100) - 1]
                };
                eprintln!("RTX DMA A/B {route}: n={} API issue ns median={} p95={} fence ns median={} p95={}",
                    times.len(), percentile(|t| t.0, 50), percentile(|t| t.0, 95),
                    percentile(|t| t.1, 50), percentile(|t| t.1, 95));
            }
            let (allocated, reused) = gpu_va::dma_allocations();
            assert!(reused >= PAIRS);
            eprintln!("RTX DMA allocator/list pairs: {allocated} allocated, {reused} reused after fence");
            for object in [reference, reference_allocator] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        if std::env::var_os("XORCIST_DMA_MIXED").is_some() {
            if crate::list::dma::sealed(list).is_none() {
                record_dma(list);
            }
            let shader = crate::hlsl::dxc_compile_for("DMA overlap producer", r#"
RWByteAddressBuffer output : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint value = id.x * 17 + 3;
    [loop] for (uint step = 0; step < 768; ++step) {
        value ^= value >> 13;
        value = value * 1664525u + 1013904223u;
    }
    output.Store(id.x * 4, value);
}
"#, "main", "cs_6_0").context("mixed workload shader")?;
            let producer = host.new_list()?;
            let output = host.uav_buffer_now(BYTES).context("mixed workload output")?;
            let readback = host.read_back_buffer(4).context("mixed workload readback")?;
            let direct_done: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            let begin: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
                let pipeline: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                    ..Default::default()
                })?;
                producer.list.SetComputeRootSignature(&root);
                producer.list.SetPipelineState(&pipeline);
                producer.list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
                producer.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                producer.list.Dispatch(4096, 1, 1);
                producer.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                producer.list.CopyBufferRegion(&readback, 0, &output, 0, 4);
                producer.list.Close()?;
                host.queue().Wait(&begin, 1)?;
                host.execute_unwaited(&producer, &direct_done, 1)?;
                let guest = queue_token(dma).id;
                let initial_marker = gpu_va::gate_dma_fixture(guest, &begin)?;
                for _ in 0..8 {
                    execute(dma, 1, &list);
                }
                assert_eq!(signal(dma, done, 1000), S_OK);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                let mut both_issued = false;
                while std::time::Instant::now() < deadline {
                    if gpu_va::dma_marker_fixture(guest) >= initial_marker + 8 && gpu_va::native_committed(guest) {
                        both_issued = true;
                        break;
                    }
                    std::thread::yield_now();
                }
                begin.Signal(1)?;
                ensure!(both_issued, "independent DMA commands did not reach the queue while Direct was blocked");
                let finished_copy = until(1000);
                let copy_while_direct_pending = direct_done.GetCompletedValue() == 0;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while direct_done.GetCompletedValue() == 0 && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                ensure!(direct_done.GetCompletedValue() == 1 && finished_copy, "mixed Direct/Copy workload did not retire");
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped))?;
                let actual = mapped.cast::<u32>().read_unaligned();
                readback.Unmap(0, None);
                let mut reference = 3u32;
                for _ in 0..768 {
                    reference ^= reference >> 13;
                    reference = reference.wrapping_mul(1664525).wrapping_add(1013904223);
                }
                assert_eq!(actual, reference);
                execute(direct, 1, &read);
                assert_eq!(signal(direct, done, 1001), S_OK);
                ensure!(until(1001));
                assert_eq!(std::slice::from_raw_parts(cpu.cast::<u8>(), expected.len()), expected);
                eprintln!("RTX DMA mixed: Direct ALU output and 16 MiB of Copy work verified; Copy retired before Direct={copy_while_direct_pending}");
            }
        }
        if let Ok(messages) = windows::core::Interface::cast::<ID3D12InfoQueue>(&host.device) {
            let stored = unsafe { messages.GetNumStoredMessages() };
            for index in 0..stored {
                let mut bytes = 0;
                unsafe { messages.GetMessage(index, None, &mut bytes)? };
                let mut storage = vec![0usize; bytes.div_ceil(std::mem::size_of::<usize>())];
                let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                unsafe { messages.GetMessage(index, Some(message), &mut bytes)? };
                let message = unsafe { &*message };
                if matches!(message.Severity, D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR) {
                    let description = unsafe { std::ffi::CStr::from_ptr(message.pDescription.cast()) }.to_string_lossy();
                    anyhow::bail!("D3D12 debug layer rejected DMA workload: {description}");
                }
            }
        }
        for object in [read, upload, list, reader_allocator, direct_allocator, dma_allocator, done, source, destination, alias, ram, dma, direct] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        crate::title_memory_freed(cpu as usize, BYTES as usize);
        assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
        eprintln!("RTX DMA: guest copies and replay retired on Copy with Direct blocked, aliased RAW/WAR/WAW preserved all {BYTES} bytes");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy and DXC"]
    fn native_compute_samples_a_direct_depth_writer_with_an_independent_direct_wait() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::SampleDepthStencil, AliasFixture::None)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy and DXC"]
    fn native_compute_depth_uav_publishes_to_the_dsv_allocation() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32, AliasFixture::None)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy and DXC"]
    fn native_compute_depth_stencil_uav_publishes_selected_planes_and_subresources() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32S8Array, AliasFixture::None)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy, strict texture aliasing and DXC"]
    fn native_compute_depth_survives_a_physical_alias_takeover() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32, AliasFixture::Takeover)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy, strict texture aliasing and DXC"]
    fn native_compute_depth_inherits_compatible_alias_without_a_clear() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32, AliasFixture::InheritOnWrite)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy, strict texture aliasing and DXC"]
    fn native_compute_depth_inherits_compatible_alias_for_sampling() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32, AliasFixture::InheritOnRead)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy, strict texture aliasing and DXC"]
    fn native_compute_depth_inherits_array_mips_and_preserves_siblings() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32Array, AliasFixture::InheritOnRead)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Compute/Copy, strict texture aliasing and DXC"]
    fn native_compute_depth_inherits_array_mips_on_first_uav() -> anyhow::Result<()> {
        run_native_depth_handoff(DepthFixture::D32Array, AliasFixture::InheritOnWrite)
    }

    #[cfg(windows)]
    enum DepthFixture {
        SampleDepthStencil,
        D32,
        D32S8Array,
        D32Array,
    }

    #[cfg(windows)]
    enum AliasFixture {
        None,
        Takeover,
        InheritOnRead,
        InheritOnWrite,
    }

    #[cfg(windows)]
    fn run_native_depth_handoff(shape: DepthFixture, alias: AliasFixture) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, object::slot};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, DXGI_SAMPLE_DESC,
        };
        use windows::core::Interface;

        let writable = !matches!(shape, DepthFixture::SampleDepthStencil);
        let multiplane = matches!(shape, DepthFixture::D32S8Array);
        let d32_array = matches!(shape, DepthFixture::D32Array);
        let physical = !matches!(alias, AliasFixture::None);
        let inherit = matches!(alias, AliasFixture::InheritOnRead | AliasFixture::InheritOnWrite);
        let inherit_read = matches!(alias, AliasFixture::InheritOnRead);
        let va = if d32_array { 0xb1_0000_0000 } else if inherit { 0xb0_0000_0000 } else if physical { 0xaf_0000_0000 } else if multiplane { 0xae_0000_0000 } else if writable { 0xad_0000_0000 } else { 0xac_0000_0000 };
        let single_plane_uav = writable && !multiplane;
        let array = multiplane || d32_array;
        let subresources = if array { 2u16 } else { 1 };
        let subresource_depth = |value: f32, index: usize| {
            if d32_array { value + index as f32 * 0.03125 } else { value }
        };
        let host = crate::host::host().context("native depth host")?;
        let section = gpu_va::OrdinarySectionFixture::new(1);
        let mut depth_section = physical.then(|| gpu_va::OrdinarySectionFixture::new(8));
        let _output = gpu_va::reserve_gpu_uav_buffer(va, PAGE).context("native output reservation")?;
        let null: This = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev = null;
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let make_queue = |kind| {
            let mut queue = null;
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
            queue
        };
        let [direct, compute, copy] = [0, 2, 3].map(make_queue);
        let fences = [0; 3].map(|_| {
            let mut fence = null;
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
            fence
        });
        let [fence, gate, probe] = fences;
        let (native_gate, native_probe): (ID3D12Fence, ID3D12Fence) = unsafe {
            (host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
        };
        let make_list = |kind| {
            let (mut allocator, mut commands) = (null, null);
            assert_eq!(crate::list::create_allocator(dev, kind, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, kind, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
            (allocator, commands)
        };
        let make_heap = |kind, visible, count| {
            let mut heap = null;
            let desc = [kind, count, visible, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(dev, desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
            heap
        };
        let dsvs = make_heap(3, 0, 1);
        let views = make_heap(0, 1, if multiplane { 4 } else if d32_array { 3 } else { 2 });
        let dsv_handle = crate::descriptor::heap(dsvs).start;
        let srv_handle = crate::descriptor::heap(views).start;
        let mut texture = null;
        let depth_format = if single_plane_uav { DXGI_FORMAT_D32_FLOAT } else { DXGI_FORMAT_D32_FLOAT_S8X24_UINT };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: if physical { 128 } else { 8 }, Height: if physical { 128 } else { 2 },
            DepthOrArraySize: subresources, MipLevels: subresources,
            Format: depth_format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut physical_peer = null;
        if let Some(section) = depth_section.as_mut() {
            ensure!(crate::alias_rt::depth_twins(), "requires XORCIST_ALIAS_TARGETS=2");
            let desc = D3D12_RESOURCE_DESC {
                Layout: D3D12_TEXTURE_LAYOUT(0x100 | xorcist_formats::texture::Swizzle::SW_64KB_R_X.0 as i32),
                // This fixture observes logical depth, not guest HTile bytes.
                Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 | xorcist_formats::texture::DENY_DEPTH_STENCIL_HTILE as i32),
                ..desc
            };
            for (address, resource) in [(section.address(0), &mut texture), (section.alias_address(), &mut physical_peer)] {
                assert_eq!(crate::resource::create_at_address(dev, address, (&raw const desc).cast(), 0,
                    null.cast(), &iid(ID3D12Resource::IID), resource), S_OK);
            }
        } else {
            let props = [1u32, 0, 0, 0, 0];
            assert_eq!(crate::resource::create_committed(dev, props.as_ptr().cast(), 0, (&raw const desc).cast(),
                0x10, null.cast(), &iid(ID3D12Resource::IID), &mut texture), S_OK);
        }
        let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: if single_plane_uav { DXGI_FORMAT_R32_FLOAT } else { DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS },
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        if array {
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 2, ArraySize: 2, ..Default::default() };
        }
        crate::descriptor::create_srv(dev, texture, (&raw const srv).cast(), srv_handle);
        let mut stencil_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: 1, ..Default::default() },
            },
            ..srv
        };
        let stencil_handle = crate::descriptor::heap(views).handle(1).context("stencil SRV slot")?;
        let write_handle = if multiplane {
            stencil_view.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MipLevels: 2, ArraySize: 2, PlaneSlice: 1, ..Default::default()
            };
            crate::descriptor::create_srv(dev, texture, (&raw const stencil_view).cast(), stencil_handle);
            for (slot, format, plane, slice) in [(2, DXGI_FORMAT_R32_FLOAT, 0, 1), (3, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1, 0)] {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 1, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: plane },
                    },
                };
                let handle = crate::descriptor::heap(views).handle(slot).unwrap();
                crate::descriptor::create_uav(dev, texture, null, (&raw const uav).cast(), handle);
            }
            crate::descriptor::heap(views).handle(2).unwrap()
        } else if writable {
            let mut uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default()
            };
            if d32_array {
                uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: 1, FirstArraySlice: 1, ArraySize: 1, PlaneSlice: 0,
                };
            }
            crate::descriptor::create_uav(dev, texture, null, (&raw const uav).cast(), stencil_handle);
            if d32_array {
                uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: 0, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0,
                };
                let alternate = crate::descriptor::heap(views).handle(2).unwrap();
                crate::descriptor::create_uav(dev, texture, null, (&raw const uav).cast(), alternate);
            }
            stencil_handle
        } else {
            crate::descriptor::create_srv(dev, texture, (&raw const stencil_view).cast(), stencil_handle);
            0
        };
        let close = |commands| assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let values = [(0.25f32, 0x5c), (0.75f32, 0xa7)];
        let make_writer = |texture, (value, stencil)| {
            let (allocator, commands) = make_list(0);
            for slice in 0..u32::from(subresources) {
                for mip in 0..u32::from(subresources) {
                    let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: depth_format, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 },
                        },
                        ..Default::default()
                    };
                    crate::descriptor::create_dsv(dev, texture, (&raw const dsv).cast(), dsv_handle);
                    slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const crate::list::Rect)>(commands, 0x198)(
                        commands, dsv_handle, if single_plane_uav { 1 } else { 3 },
                        subresource_depth(value, (slice * u32::from(subresources) + mip) as usize),
                        stencil, 0, std::ptr::null());
                }
            }
            close(commands);
            (allocator, commands)
        };
        let writers = values.map(|value| make_writer(texture, value));
        let mut peer_writer = physical.then(|| make_writer(physical_peer, (0.5, 0)));
        let owners = if physical {
            let depth = crate::resource::host_copy(texture).context("primary depth")?;
            let peer = crate::resource::host_copy(physical_peer).context("peer depth")?;
            let a = depth.aliased_rt.as_ref().context("primary reserved depth footprint")?;
            let b = peer.aliased_rt.as_ref().context("peer reserved depth footprint")?;
            if matches!(alias, AliasFixture::Takeover) {
                let offset = a.ranges.first().context("fixture needs a physical tile")?.0 as u64 * PAGE;
                let address = depth_section.as_ref().unwrap().address(offset as usize);
                let ordinary = crate::inplace::native_buffer_tile(&host.device, address)
                    .map_err(|error| anyhow::anyhow!("ordinary view of depth backing: {}", error.report().1))?;
                gpu_va::check_shared_ordinary_alias_order(depth.clone(), &ordinary, offset)?;
            }
            let (a, b) = (crate::alias_rt::queue_bindings(a), crate::alias_rt::queue_bindings(b));
            ensure!(!a.is_empty() && a.len() == b.len()
                && a.iter().zip(&b).all(|(a, b)| std::sync::Arc::ptr_eq(a, b)),
                "expected the same physical alias pages");
            Some((depth, peer.serial, peer.aliased_rt.clone().unwrap()))
        } else {
            None
        };
        let make_compute = |table, body, entries: &[(xorcist_shader::ResourceType, u32)], handle| -> anyhow::Result<_> {
            let guest_src = format!(r#"
[RootSignature("UAV(u0), DescriptorTable({table})")]
[numthreads(1,1,1)]
void main() {{}}
"#);
            let guest = crate::hlsl::dxc_compile_for("guest static depth table", &guest_src, "main", "cs_6_0")?;
            let native_src = format!(r#"
cbuffer TableOffset : register(b0) {{ uint tableOffset; }};
RWByteAddressBuffer output : register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(8,2,1)]
void main(uint3 id : SV_DispatchThreadID) {{
    {body}
}}
"#);
            let native = crate::hlsl::dxc_compile_for("native depth table", &native_src, "main", "cs_6_6")?;
            let (blob, root, pso) = unsafe {
                let mut decoded: Option<ID3D12VersionedRootSignatureDeserializer> = None;
                D3D12CreateVersionedRootSignatureDeserializer(guest.as_ptr().cast(), guest.len(),
                    &ID3D12VersionedRootSignatureDeserializer::IID, (&raw mut decoded).cast())?;
                let mut blob = None;
                D3D12SerializeVersionedRootSignature(decoded.context("guest depth root")?.GetUnconvertedRootSignatureDesc(), &mut blob, None)?;
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &native)?;
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: native.as_ptr().cast(), BytecodeLength: native.len() },
                    ..Default::default()
                })?;
                (blob.context("serialized depth root")?, root, pso)
            };
            let mut signature = null;
            assert_eq!(slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(dev, 0x80)(
                dev, 0, unsafe { blob.GetBufferPointer().cast() }, unsafe { blob.GetBufferSize() },
                &crate::root::ROOT_SIGNATURE_IIDS[0], &mut signature), S_OK);
            let pipeline = crate::pipeline::compute_tables_fixture(crate::pipeline::host::HostPipeline {
                compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
                rects: false, name: "native depth table".into(), state: String::new(),
            }, native, entries, true);
            let (allocator, commands) = make_list(2);
            slot::<extern "system" fn(This, This)>(commands, 0x108)(commands, signature);
            slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
            slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &views);
            slot::<extern "system" fn(This, u32, u64)>(commands, 0x118)(commands, 1, handle);
            slot::<extern "system" fn(This, u32, u64)>(commands, 0x168)(commands, 0, va);
            slot::<extern "system" fn(This, u32, u32, u32)>(commands, 0x70)(commands, 1, 1, 1);
            close(commands);
            Ok([commands, allocator, signature, pipeline])
        };
        use xorcist_shader::ResourceType::{Srv, Uav};
        let readers = if multiplane {
            make_compute("SRV(t0, numDescriptors=2, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE)", r#"
Texture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
Texture2DArray<uint2> stencil = ResourceDescriptorHeap[tableOffset / 32 + 1];
for (uint slice = 0; slice < 2; ++slice) {
    for (uint mip = 0; mip < 2; ++mip) {
        if (id.x >= (8u >> mip) || id.y >= (2u >> mip)) continue;
        int4 at = int4(id.xy, slice, mip);
        uint offset = ((slice * 2 + mip) * 16 + id.y * 8 + id.x) * 8;
        output.Store2(offset, uint2(asuint(depth.Load(at)), stencil.Load(at).g));
    }
}
"#, &[(Srv, 0), (Srv, 1)], srv_handle)?
        } else if d32_array {
            make_compute("SRV(t0, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE)", r#"
Texture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
for (uint slice = 0; slice < 2; ++slice) {
    for (uint mip = 0; mip < 2; ++mip) {
        uint index = (slice * 2 + mip) * 16 + id.y * 8 + id.x;
        output.Store(index * 4, asuint(depth.Load(int4(id.xy, slice, mip))));
    }
}
"#, &[(Srv, 0)], srv_handle)?
        } else if writable {
            make_compute("SRV(t0, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE)", r#"
Texture2D<float> depth = ResourceDescriptorHeap[tableOffset / 32];
output.Store((id.x + id.y * 8) * 4, asuint(depth.Load(int3(id.xy, 0))));
"#, &[(Srv, 0)], srv_handle)?
        } else {
            make_compute("SRV(t0, numDescriptors=2, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE)", r#"
Texture2D<float> depth = ResourceDescriptorHeap[tableOffset / 32];
Texture2D<uint2> stencil = ResourceDescriptorHeap[tableOffset / 32 + 1];
output.Store2((id.x + id.y * 8) * 8, uint2(asuint(depth.Load(int3(id.xy, 0))), stencil.Load(int3(id.xy, 0)).g));
"#, &[(Srv, 0), (Srv, 1)], srv_handle)?
        };
        let d32_array_write = r#"
RWTexture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
if ((id.x + id.y) % 2 == 0) depth[uint3(id.xy, 0)] += 0.0625;
"#;
        let depth_uav = if multiplane {
            Some(make_compute("UAV(u1, numDescriptors=2, flags=DATA_VOLATILE)", r#"
RWTexture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
RWTexture2DArray<uint> stencil = ResourceDescriptorHeap[tableOffset / 32 + 1];
if (id.x < 4 && id.y == 0 && id.x % 2 == 0) {
    depth[uint3(id.xy, 0)] += 0.0625;
    stencil[uint3(id.xy, 0)] += 9;
}
"#, &[(Uav, 0), (Uav, 1)], write_handle)?)
        } else if d32_array {
            Some(make_compute("UAV(u1, flags=DATA_VOLATILE)", d32_array_write, &[(Uav, 0)], write_handle)?)
        } else if writable {
            Some(make_compute("UAV(u1, flags=DATA_VOLATILE)", r#"
RWTexture2D<float> depth = ResourceDescriptorHeap[tableOffset / 32];
if ((id.x + id.y) % 2 == 0) depth[id.xy] = depth[id.xy] + 0.0625;
"#, &[(Uav, 0)], write_handle)?)
        } else {
            None
        };
        let plan = |commands| -> anyhow::Result<_> {
            let (_, plan) = crate::list::host_list(commands).context("guest Compute list")?.compute_packet()?;
            plan.context("native access plan")
        };
        assert_eq!(plan(readers[0])?.depth_reads.len(), 1);
        let mut commands = Vec::new();
        if let Some(writer) = depth_uav {
            let plan = plan(writer[0])?;
            let [write] = plan.depth_writes.as_slice() else { anyhow::bail!("expected one depth write") };
            assert_eq!(write.views.len(), if multiplane { 2 } else { 1 });
            commands.push(writer[0]);
        }
        commands.push(readers[0]);
        let run_compute = || execute(compute, commands.len() as u32, commands.as_ptr());
        let ranges = [PageRange { kind: 0, start: 0, count: 1 }];
        let place = PageBatch { destination: va, count: 1, ranges: ranges.as_ptr() };
        assert_eq!(copy_page_mappings(copy, 1, &place, section.address(0), 1, 0), S_OK);
        assert_eq!(signal(copy, fence, 1), S_OK);
        let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        assert_eq!(wait_x(compute, fence, 1, &top), S_OK);
        let until = |object, value| -> anyhow::Result<()> {
            let start = std::time::Instant::now();
            while crate::fence::completed(object) < value {
                ensure!(start.elapsed().as_secs() < 5, "guest GPU fence {value} did not complete");
                std::thread::yield_now();
            }
            Ok(())
        };
        until(fence, 1)?;
        let handoffs = || crate::gpu_va::DEPTH_HANDOFFS.load(std::sync::atomic::Ordering::Relaxed);
        let before = handoffs();
        let seeded = || crate::host::depth_twin::SEEDED_SUBRESOURCES.load(std::sync::atomic::Ordering::Relaxed);
        let initial_seeded = seeded();
        let scoped_published = || crate::host::depth_twin::D32_SCOPED_PUBLISHES.load(std::sync::atomic::Ordering::Relaxed);
        let initial_scoped_published = scoped_published();
        let alternate_write = std::cell::Cell::new(false);
        let check_depth = |depth: f32, stencil: u8, writes: u32, stencil_clear: Option<u8>| {
            let count = if multiplane { 128 } else if d32_array { 64 } else if writable { 16 } else { 32 };
            // SAFETY: the split XMem publication is visible after the guest Compute signal.
            let words = unsafe { std::slice::from_raw_parts(section.address(0) as *const u32, count) };
            if multiplane {
                for slice in 0..2 {
                    for mip in 0..2 {
                        for y in 0..(2 >> mip) {
                            for x in 0..(8 >> mip) {
                                let index = ((slice * 2 + mip) * 16 + y * 8 + x) * 2;
                                let changed = mip == 1 && x % 2 == 0;
                                let d = if changed && slice == 1 { depth + writes as f32 * 0.0625 } else { depth };
                                let selected = slice == 0 && mip == 1;
                                let base = if selected { stencil_clear.unwrap_or(stencil) } else { stencil };
                                let delta = if changed && selected { if stencil_clear.is_some() { 9 } else { writes * 9 } } else { 0 };
                                let s = u32::from(base) + delta;
                                assert_eq!(&words[index..index + 2], &[d.to_bits(), s], "slice {slice} mip {mip} texel ({x},{y})");
                            }
                        }
                    }
                }
            } else if d32_array {
                for (subresource, texels) in words.chunks_exact(16).enumerate() {
                    for (i, &word) in texels.iter().enumerate() {
                        let changed = subresource == 3 && (i % 8 + i / 8) % 2 == 0;
                        let additional = subresource == 0 && alternate_write.get() && (i % 8 + i / 8) % 2 == 0;
                        let expected = subresource_depth(depth, subresource)
                            + if changed { writes as f32 * 0.0625 } else if additional { 0.0625 } else { 0.0 };
                        assert_eq!(word, expected.to_bits(), "subresource {subresource} texel {i}");
                    }
                }
            } else if writable {
                for (i, &word) in words.iter().enumerate() {
                    let expected = if (i % 8 + i / 8) % 2 == 0 { depth + writes as f32 * 0.0625 } else { depth };
                    assert_eq!(word, expected.to_bits(), "texel {i}");
                }
            } else {
                assert!(words.chunks_exact(2).all(|pair| pair == [depth.to_bits(), u32::from(stencil)]), "{words:08x?}");
            }
        };
        for (i, ((_, writer), (depth, stencil))) in writers.iter().copied().zip(values).enumerate() {
            if i != 0 {
                assert_eq!(wait_x(direct, fence, 3, &top), S_OK);
                if let Some((_, commands)) = peer_writer {
                    execute(direct, 1, &commands);
                    assert_eq!(signal(direct, probe, 2), S_OK);
                    until(probe, 2)?;
                    let (depth, peer_serial, peer_footprint) = owners.as_ref().unwrap();
                    assert!(crate::alias_rt::owner_generation(depth.aliased_rt.as_ref().unwrap(), depth.serial).is_none());
                    assert!(crate::alias_rt::owner_generation(peer_footprint, *peer_serial).is_some());
                    assert!(gpu_va::alias_uses_queue(peer_footprint, D3D12_COMMAND_LIST_TYPE_DIRECT));
                    if inherit_read {
                        let (allocator, commands) = peer_writer.take().unwrap();
                        for object in [commands, allocator] {
                            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                        }
                        assert_eq!(slot::<extern "system" fn(This) -> u32>(physical_peer, 0x10)(physical_peer), 0);
                        assert!(crate::alias_rt::retains_depth_source(peer_footprint, *peer_serial));
                    }
                }
            }
            let point = 2 + i as u64 * 2;
            if i == 0 || !inherit {
                execute(direct, 1, &writer);
            }
            assert_eq!(signal(direct, fence, point), S_OK);
            if i == 0 {
                until(fence, point)?;
                // Block the actual primary Direct queue as well as the
                // guest queue. The handoff must run on its own Direct lane.
                unsafe {
                    host.queue().Wait(&native_gate, 1)?;
                    host.queue().Signal(&native_probe, 1)?;
                }
                assert_eq!(wait_x(direct, gate, 1, &top), S_OK);
                assert_eq!(signal(direct, probe, 1), S_OK);
            }
            assert_eq!(wait_x(compute, fence, point, &top), S_OK);
            if inherit_read && i == 1 {
                execute(compute, 1, &readers[0]);
                assert_eq!(signal(compute, probe, 3), S_OK);
                until(probe, 3)?;
                check_depth(0.5, 0, 0, None);
            }
            run_compute();
            assert_eq!(signal(compute, fence, point + 1), S_OK);
            let result = until(fence, point + 1);
            if i == 0 {
                let independent = crate::fence::completed(probe) == 0 && unsafe { native_probe.GetCompletedValue() } == 0;
                unsafe { native_gate.Signal(1)? };
                assert_eq!(crate::fence::signal(gate, 1), S_OK);
                ensure!(independent, "Direct wait was bypassed");
            }
            result?;
            check_depth(if inherit && i == 1 { 0.5 } else { depth }, stencil, 1, None);
            if let Some((depth, peer_serial, peer_footprint)) = &owners {
                let generation = crate::alias_rt::owner_generation(depth.aliased_rt.as_ref().unwrap(), depth.serial);
                let twin = crate::resource::twin(texture).unwrap();
                assert_eq!(generation, Some(twin.alias_generation.load(std::sync::atomic::Ordering::Acquire)));
                assert!(gpu_va::alias_uses_queue(peer_footprint, D3D12_COMMAND_LIST_TYPE_COMPUTE));
                if inherit_read && i == 1 {
                    assert!(!crate::alias_rt::retains_depth_source(peer_footprint, *peer_serial));
                }
            }
        }
        let expected = if inherit && !inherit_read { 5 } else if writable { 6 } else { 2 };
        assert_eq!(handoffs() - before, expected);
        run_compute();
        assert_eq!(signal(compute, fence, 6), S_OK);
        until(fence, 6)?;
        let final_depth = if inherit { 0.5 } else { 0.75 };
        check_depth(final_depth, 0xa7, 2, None);
        // Repeated UAV writes need publication, but their up-to-date twin
        // does not need another seed. The depth SRV state is also unchanged.
        assert_eq!(handoffs() - before, expected + u64::from(writable));
        if d32_array {
            let expected = if inherit_read { 3 } else { 2 };
            assert_eq!(scoped_published() - initial_scoped_published, expected,
                "each publication to an active DSV should copy only the written subresource");
            let expected = if inherit_read { 2 } else { 1 };
            assert_eq!(seeded() - initial_seeded, expected,
                "each seed from an active DSV should copy only the stale UAV subresource");
        }
        if writable {
            let (allocator, consumer) = make_list(0);
            let list = crate::list::host_list(consumer).context("guest Direct consumer")?;
            let depth = crate::resource::host_copy(texture).context("DSV allocation")?;
            let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                if multiplane { 8 } else if d32_array { 4 } else { 1 }];
            let mut bytes = 0;
            unsafe {
                host.device.GetCopyableFootprints(&depth.texture.GetDesc(), 0, footprints.len() as u32, 0,
                    Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
            }
            let readback = host.read_back_buffer(bytes).context("Direct depth readback")?;
            crate::list::ensure_state(list, texture, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            // SAFETY: the two resources stay live until the Direct marker
            // and every footprint describes a complete subresource.
            for (index, footprint) in footprints.iter().copied().enumerate() {
                unsafe {
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&depth.texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index as u32 },
                    };
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    };
                    list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                }
            }
            close(consumer);
            assert_eq!(wait_x(direct, fence, 6, &top), S_OK);
            execute(direct, 1, &consumer);
            assert_eq!(signal(direct, fence, 7), S_OK);
            until(fence, 7)?;
            unsafe {
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped))?;
                for (index, view) in footprints.iter().enumerate() {
                    let width = view.Footprint.Width as usize;
                    for y in 0..view.Footprint.Height as usize {
                        let row = mapped.cast::<u8>().add(view.Offset as usize + y * view.Footprint.RowPitch as usize);
                        if index < 4 {
                            let words = std::slice::from_raw_parts(row.cast::<u32>(), width);
                            for (x, &word) in words.iter().enumerate() {
                                let changed = if multiplane { index == 3 && x % 2 == 0 }
                                    else { (!d32_array || index == 3) && (!physical || x < 8 && y < 2) && (x + y) % 2 == 0 };
                                let expected = subresource_depth(final_depth, index) + if changed { 0.125 } else { 0.0 };
                                assert_eq!(word, expected.to_bits(), "Direct depth subresource {index}, ({x},{y})");
                            }
                        } else {
                            let values = std::slice::from_raw_parts(row, width);
                            for (x, &value) in values.iter().enumerate() {
                                let expected = if index == 5 && x % 2 == 0 { 0xb9 } else { 0xa7 };
                                assert_eq!(value, expected, "Direct stencil subresource {index}, ({x},{y})");
                            }
                        }
                    }
                }
                readback.Unmap(0, None);
            }
            for object in [consumer, allocator] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        if d32_array {
            let handle = crate::descriptor::heap(views).handle(2).unwrap();
            let alternate = make_compute("UAV(u1, flags=DATA_VOLATILE)", d32_array_write, &[(Uav, 0)], handle)?;
            let before = seeded();
            let published = scoped_published();
            assert_eq!(wait_x(compute, fence, 7, &top), S_OK);
            let commands = [alternate[0], readers[0]];
            execute(compute, 2, commands.as_ptr());
            assert_eq!(signal(compute, fence, 8), S_OK);
            until(fence, 8)?;
            alternate_write.set(true);
            check_depth(final_depth, 0, 2, None);
            assert_eq!(seeded() - before, u64::from(inherit_read),
                "read-side activation leaves unused twin mips stale; UAV activation seeds the entire twin");
            assert_eq!(scoped_published() - published, 1);
            for object in alternate {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        if multiplane {
            assert_eq!(seeded() - initial_seeded, 4, "only the two UAV subresources need seeding after each full DSV write");
            let (allocator, commands) = make_list(0);
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: depth_format, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: 1, FirstArraySlice: 0, ArraySize: 1 },
                },
                ..Default::default()
            };
            crate::descriptor::create_dsv(dev, texture, (&raw const dsv).cast(), dsv_handle);
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const crate::list::Rect)>(commands, 0x198)(
                commands, dsv_handle, 2, 0.0, 0x37, 0, std::ptr::null());
            close(commands);
            assert_eq!(wait_x(direct, fence, 7, &top), S_OK);
            execute(direct, 1, &commands);
            assert_eq!(signal(direct, fence, 8), S_OK);
            assert_eq!(wait_x(compute, fence, 8, &top), S_OK);
            run_compute();
            assert_eq!(signal(compute, fence, 9), S_OK);
            until(fence, 9)?;
            check_depth(final_depth, 0xa7, 3, Some(0x37));
            assert_eq!(seeded() - initial_seeded, 5, "a stencil-only clear must refresh only its mip and slice");
            for object in [commands, allocator] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
            eprintln!("Single DSV stencil clear refreshed exactly one plane/mip/slice");
        }
        until(probe, 1)?;
        assert_eq!(unsafe { native_probe.GetCompletedValue() }, 1);
        if let Some((allocator, commands)) = peer_writer {
            for object in [commands, allocator, physical_peer] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        for object in readers.into_iter().chain(depth_uav.into_iter().flatten()).chain([
            writers[0].0, writers[0].1, writers[1].0, writers[1].1,
            views, dsvs, texture, copy, direct, compute, fence, gate, probe, dev,
        ]) {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        if d32_array {
            eprintln!("Native D32 inheritance preserved both mips and both slices; scoped GPU publications: {}; scoped seeds: {}",
                scoped_published() - initial_scoped_published, seeded() - initial_seeded);
        } else if inherit_read {
            eprintln!("Native D32 SRV inherited before the first UAV and sampled the active alias bytes after producer Release");
        } else if inherit {
            eprintln!("Native D32 UAV inherited the active alias without clearing and returned the exact RMW texels");
        } else if physical {
            eprintln!("Native D32 UAV verified A → B → A on shared physical pages and reused only the current twin generation");
        } else if multiplane {
            eprintln!("Native D32S8 UAV wrote depth and stencil on different array slices; Compute and Direct verified all subresources");
        } else if writable {
            eprintln!("Direct DSV -> native Compute UAV -> DSV allocation: partial RMW matched on Compute and Direct; unchanged input reused its twin");
        } else {
            eprintln!("Direct DSV -> native Compute SRV sampled depth and stencil exactly, including with primary Direct gated; two handoffs and a transition-free repeat");
        }
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy and split XMem"]
    fn volatile_native_raw_srv_reads_a_different_backing_on_each_execute() -> anyhow::Result<()> {
        run_volatile_native_raw_view(false, false, false)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy and split XMem"]
    fn volatile_native_raw_uav_writes_only_the_bound_backing_and_range() -> anyhow::Result<()> {
        run_volatile_native_raw_view(true, false, false)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy and split XMem"]
    fn volatile_native_raw_table_preserves_sparse_srv_and_uav_offsets() -> anyhow::Result<()> {
        run_volatile_native_raw_view(true, true, false)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy, split XMem and XORCIST_ROOT_SRV_DIRECT=1"]
    fn gen9_native_compute_wait_x_allows_independent_copy_progress() -> anyhow::Result<()> {
        run_volatile_native_raw_view(false, false, true)
    }

    #[cfg(windows)]
    fn run_volatile_native_raw_view(unordered: bool, mixed_table: bool, compute_wait_x: bool) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, object::slot};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
        use windows::core::Interface;

        ensure!(!crate::pipeline::host::bounded_root_srvs(),
            "fixture declares a native root UAV and requires XORCIST_ROOT_SRV_DIRECT=1");
        const MASK: u32 = 0xd6a9_b372;
        let va = if compute_wait_x { 0xaa_0020_0000 } else if mixed_table { 0xa9_0020_0000 }
            else if unordered { 0xa8_0020_0000 } else { 0xa7_0020_0000 };
        let host = crate::host::host().context("native Compute host")?;
        let mut section = gpu_va::OrdinarySectionFixture::new(3);
        let expected = [0x149a_632au32, 0x5ab1_c20f];
        let srvs = [[0x19, 0x7f, 0x53, 0xa2], [0xfe, 0x46, 0x24, 0x88]];
        let mut contents = [[0x35; 64]; 2];
        contents[0][16..20].copy_from_slice(&expected[0].to_le_bytes());
        contents[1][32..36].copy_from_slice(&expected[1].to_le_bytes());
        contents[0][32..36].copy_from_slice(&srvs[0]);
        contents[1][48..52].copy_from_slice(&srvs[1]);
        section.write(PAGE as usize, &contents[0]);
        section.write(0, &contents[1]);
        section.write(2 * PAGE as usize, &[0x97; 64]);
        let regions = [va, va + PAGE, va + 2 * PAGE].map(|at| gpu_va::reserve_gpu_uav_buffer(at, PAGE).expect("buffer reservation"));
        let null: This = std::ptr::null();
        let (mut dev, mut copy, mut compute, mut fence, mut gate, mut allocator, mut commands, mut heap, mut signature) =
            (null, null, null, null, null, null, null, null, null);
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        ensure!(crate::list::native_compute(2));
        for (kind, queue) in [(3, &mut copy), (2, &mut compute)] {
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
        }
        for fence in [&mut fence, &mut gate] {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], fence), S_OK);
        }
        let wait_x = slot::<extern "system" fn(This, This, u64, *const FenceSyncParams) -> HRESULT>(compute, 0x128);
        let signal_x = slot::<extern "system" fn(This, This, u64, *const FenceSyncParams, *const FenceSyncParams) -> HRESULT>(compute, 0x110);
        let progress = if compute_wait_x {
            let probe = gpu_va::reserve_gpu_buffer(va + 3 * PAGE, 2 * PAGE).context("independent Copy reservation")?;
            let mut independent = null;
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut independent), S_OK);
            let graphics_engine = FenceSyncParams { control_flags: TOP_SELECT_ENGINE_PFP, ..Default::default() };
            let cache = FenceSyncParams { sync_flags: 0x4000, ..Default::default() };
            let conflicting = FenceSyncParams { control_flags: GCR_SEQUENCE_FORWARD | GCR_SEQUENCE_REVERSE, ..Default::default() };
            for params in [&graphics_engine, &cache, &conflicting] {
                assert_eq!(wait_x(compute, gate, u64::MAX, params), object::E_NOTIMPL);
            }
            let drain_and_cache = FenceSyncParams { sync_flags: CS_PARTIAL_FLUSH | 0x8000, ..Default::default() };
            assert_eq!(signal_x(compute, fence, u64::MAX, &drain_and_cache, std::ptr::null()), object::E_NOTIMPL);
            assert_eq!(crate::fence::completed(fence), 0);
            Some((probe, independent))
        } else {
            None
        };
        let resources = regions.each_ref().map(|region| {
            let desc = gpu_va::buffer_desc(PAGE);
            let mut resource = null;
            assert_eq!(crate::resource::create_at_address(dev, region.address(), (&raw const desc).cast(), u32::MAX,
                null.cast(), &iid(ID3D12Resource::IID), &mut resource), S_OK);
            resource
        });
        let [first, second, output] = resources;
        assert_eq!(crate::list::create_allocator(dev, 2, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 2, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let heap_desc = [0u32, if mixed_table { 5 } else { 1 }, 1, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        let handle = crate::descriptor::heap(heap).start;
        let view_offset = if mixed_table { 4u64 } else { 0 };
        let make_view = |resource, first_element, unordered, offset| {
            let handle = handle + offset * 32u64;
            if unordered {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV { FirstElement: first_element, NumElements: 1,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                    },
                };
                crate::descriptor::create_uav(dev, resource, null, (&raw const desc).cast(), handle);
                return;
            }
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: first_element, NumElements: 1,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
                },
            };
            crate::descriptor::create_srv(dev, resource, (&raw const desc).cast(), handle);
        };
        let set_views = |resource, first_element| {
            make_view(resource, first_element, unordered, view_offset);
            if mixed_table {
                make_view(resource, first_element + 4, false, 1);
            }
        };
        set_views(first, 0);
        let guest_src = r#"
[RootSignature("UAV(u0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE))")]
[numthreads(1,1,1)]
void main() {}
"#;
        let guest_src = if mixed_table {
            guest_src.replace("SRV(t0, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)",
                "SRV(t0, offset=1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE), UAV(u1, offset=4, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)")
        } else if unordered {
            guest_src.replace("SRV(t0,", "UAV(u1,")
        } else {
            guest_src.into()
        };
        let guest = crate::hlsl::dxc_compile_for("guest volatile raw view root", &guest_src, "main", "cs_6_0")?;
        let native_src = r#"
cbuffer TableOffset : register(b0) { uint tableOffset; };
RWByteAddressBuffer output : register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    ByteAddressBuffer input = ResourceDescriptorHeap[tableOffset / 32];
    output.Store(0, input.Load(0));
}
"#;
        let native_src = if unordered {
            native_src.replace("ByteAddressBuffer input", "RWByteAddressBuffer input")
                .replace("output.Store(0, input.Load(0));", &format!(
                    "uint old; input.InterlockedXor(0, {MASK}u, old); output.Store(0, old ^ {MASK}u);"))
        } else {
            native_src.into()
        };
        let native_src = if mixed_table {
            native_src.replace("Heap[tableOffset / 32]", "Heap[tableOffset / 32 + 4]")
                .replace("output.Store(0,", "ByteAddressBuffer extra = ResourceDescriptorHeap[tableOffset / 32 + 1]; output.Store(4, extra.Load(0)); output.Store(0,")
        } else {
            native_src
        };
        let native = crate::hlsl::dxc_compile_for("native volatile raw view", &native_src, "main", "cs_6_6")?;
        let root_desc = unsafe {
            let mut decoded: Option<ID3D12VersionedRootSignatureDeserializer> = None;
            D3D12CreateVersionedRootSignatureDeserializer(guest.as_ptr().cast(), guest.len(),
                &ID3D12VersionedRootSignatureDeserializer::IID, (&raw mut decoded).cast())?;
            let decoded = decoded.context("guest root signature deserializer")?;
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(decoded.GetUnconvertedRootSignatureDesc(), &mut blob, None)?;
            blob.context("guest root signature blob")?
        };
        let create = slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(dev, 0x80);
        unsafe {
            assert_eq!(create(dev, 0, root_desc.GetBufferPointer().cast(), root_desc.GetBufferSize(),
                &crate::root::ROOT_SIGNATURE_IIDS[0], &mut signature), S_OK);
        }
        let range = if unordered { D3D12_DESCRIPTOR_RANGE_TYPE_UAV } else { D3D12_DESCRIPTOR_RANGE_TYPE_SRV };
        assert!(crate::root::descriptor_tables(signature).is_some_and(|tables| tables.volatile_range(1, view_offset as u32, range)));
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &native)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: native.as_ptr().cast(), BytecodeLength: native.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        use xorcist_shader::ResourceType::{Srv, Uav};
        let entries = if mixed_table { vec![(Srv, 1), (Uav, 4)] } else { vec![(if unordered { Uav } else { Srv }, 0)] };
        let pipeline = crate::pipeline::compute_tables_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "native volatile raw view".into(), state: String::new(),
        }, native, &entries, true);
        slot::<extern "system" fn(This, This)>(commands, 0x108)(commands, signature);
        slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
        slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &heap);
        slot::<extern "system" fn(This, u32, u64)>(commands, 0x118)(commands, 1, handle);
        slot::<extern "system" fn(This, u32, u64)>(commands, 0x168)(commands, 0, va + 2 * PAGE);
        slot::<extern "system" fn(This, u32, u32, u32)>(commands, 0x70)(commands, 1, 1, 1);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let (_, access) = crate::list::host_list(commands).context("guest Compute recorder")?.compute_packet()?;
        let access = access.context("recorded GPU accesses")?;
        assert!(access.reads.iter().all(|read| !std::sync::Arc::ptr_eq(&read.target, &regions[0])));
        assert!(access.writes.iter().all(|write| !std::sync::Arc::ptr_eq(&write.target, &regions[0])));
        assert_eq!(access.descriptors.iter().filter(|record| record.has_late_view()).count(), entries.len());
        let output_bytes = access.writes.iter().map(|write| write.bytes).sum::<u64>();
        let mirror_bytes = || gpu_va::measurements::compute_snapshot()[5];
        let map = |destination, page| {
            let ranges = [PageRange { kind: 0, start: page, count: 1 }];
            let place = PageBatch { destination, count: 1, ranges: ranges.as_ptr() };
            assert_eq!(copy_page_mappings(copy, 1, &place, section.address(0), 3, 0), S_OK);
        };
        map(va + 2 * PAGE, 2);
        let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        let no_operation = FenceSyncParams { control_flags: IDLE_SELECT_ENGINE_PFP | CPDMA_SELECT_ENGINE_PFP
            | GCR_SEQUENCE_FORWARD, base_address: va, size_in_bytes: PAGE as usize, ..Default::default() };
        let empty_bottom = FenceSyncParams { control_flags: no_operation.control_flags | ALL_WAIT_ENGINES, ..no_operation };
        let compute_drain = FenceSyncParams { sync_flags: CS_PARTIAL_FLUSH, ..no_operation };
        for (i, input) in [second, first].into_iter().enumerate() {
            map(if i == 0 { va + PAGE } else { va }, if i == 0 { 1 } else { 0 });
            let ready = 2 * i as u64 + 1;
            assert_eq!(signal(copy, fence, ready), S_OK);
            assert_eq!(wait_x(compute, fence, ready, &top), S_OK);
            set_views(input, if i == 0 { 4 } else { 8 });
            let gate_value = i as u64 + 1;
            if compute_wait_x {
                assert_eq!(wait_x(compute, gate, gate_value, if i == 0 { std::ptr::null() } else { &no_operation }), S_OK);
            } else if i == 1 {
                assert_eq!(wait_x(compute, gate, gate_value, &top), S_OK);
            }
            let mirror_before = mirror_bytes();
            execute(compute, 1, &commands);
            if compute_wait_x {
                let bottom = if i == 0 { &empty_bottom } else { &compute_drain };
                assert_eq!(signal_x(compute, fence, ready + 1, bottom, std::ptr::null()), S_OK);
            } else {
                assert_eq!(signal(compute, fence, ready + 1), S_OK);
            }
            if i == 1 {
                assert_eq!(slot::<extern "system" fn(This) -> u32>(first, 0x10)(first), 0);
            }
            if let Some((probe, independent)) = &progress {
                // Map the inactive input page on a separate Copy queue
                // while the following Compute dispatch waits for its gate.
                map(probe.address(), i as u32);
                assert_eq!(signal(copy, *independent, gate_value), S_OK);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while crate::fence::completed(*independent) < gate_value {
                    ensure!(std::time::Instant::now() < deadline, "independent Copy did not retire during Compute WaitX");
                    std::thread::yield_now();
                }
                assert!(probe.generation_at(0).is_some());
                assert_eq!(crate::fence::completed(fence), ready, "Compute Signal escaped its WaitX");
                assert_eq!(mirror_bytes(), mirror_before, "Compute writeback escaped its WaitX");
                // SAFETY: the Copy queue only changes the probe mapping;
                // the blocked dispatch has no access to the CPU output yet.
                let output = unsafe { (section.address(2 * PAGE as usize) as *const u32).read() };
                assert_eq!(output, if i == 0 { 0x9797_9797 } else { expected[0] });
                if i == 0 {
                    assert_eq!(crate::fence::signal(gate, gate_value), S_OK);
                } else {
                    let guest = queue_token(compute).id;
                    // SAFETY: this fixture owns the native fence and will release it below.
                    let blocked: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                    let previous = gpu_va::gate_dma_fixture(guest, &blocked)?;
                    let opened_guest = crate::fence::signal(gate, gate_value) == S_OK;
                    // WaitX is satisfied. Observe actual issuance behind the native gate.
                    let committed = || gpu_va::dma_marker_fixture(guest) > previous && gpu_va::native_committed(guest);
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    while !committed() && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    let issued = committed();
                    // This is a new mapping of the inactive physical page.
                    map(probe.address() + PAGE, 1);
                    let copy_value = gate_value + 1;
                    let sent_copy = signal(copy, *independent, copy_value) == S_OK;
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    while crate::fence::completed(*independent) < copy_value && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    let copied = crate::fence::completed(*independent) == copy_value;
                    let mapped = probe.generation_at(PAGE).is_some();
                    // SAFETY: the native gate still prevents any GPU write to this view.
                    let unpublished = unsafe { (section.address(2 * PAGE as usize) as *const u32).read() };
                    let pending = crate::fence::completed(fence) == ready && unpublished == output;
                    // SAFETY: release the test gate even if any condition failed.
                    unsafe { blocked.Signal(1)? };
                    ensure!(opened_guest && issued && pending, "Signal2X published before the native Compute shader completion");
                    ensure!(sent_copy && copied && mapped, "Signal2X blocked unrelated native Copy progress");
                }
            } else if i == 1 {
                assert_eq!(crate::fence::signal(gate, gate_value), S_OK);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while crate::fence::completed(fence) <= ready {
                ensure!(std::time::Instant::now() < deadline, "native raw view submission did not retire");
                std::thread::yield_now();
            }
            // SAFETY: the split backing has published and the fixture owns the CPU view.
            let mapped = unsafe { std::slice::from_raw_parts(section.address(2 * PAGE as usize) as *const u8, 64) };
            let extra = if unordered { 4 } else { 0 };
            assert_eq!(mirror_bytes() - mirror_before, output_bytes + extra);
            let value = expected[i] ^ if unordered { MASK } else { 0 };
            assert_eq!(mapped[..4], value.to_le_bytes());
            if unordered {
                let offset = [16, 32][i];
                contents[i][offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            for (page, expected_bytes) in [1, 0].into_iter().zip(&contents) {
                // Both inputs are CPU-visible now, including untouched bytes and
                // the other backing, which must not receive the current write.
                let mapped = unsafe { std::slice::from_raw_parts(section.address(page * PAGE as usize) as *const u8, 64) };
                assert_eq!(mapped, expected_bytes);
            }
            let canary = if mixed_table {
                assert_eq!(mapped[4..8], srvs[i]);
                8
            } else {
                4
            };
            assert!(mapped[canary..].iter().all(|&byte| byte == 0x97));
            if i == 0 {
                assert!(regions[0].generation_at(0).is_none());
            }
        }
        for object in [commands, allocator, heap, signature, pipeline, output, second, gate, fence, copy, compute, dev] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        if let Some((_, independent)) = progress {
            title_release(independent);
            eprintln!("Compute WaitX held dispatches and Signal2X while independent Copy retired; CS_PARTIAL_FLUSH waited for a native Compute flight and its exact split writeback");
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        if mixed_table {
            eprintln!("Volatile table preserved SRV offset 1 and UAV offset 4 across both executions");
        }
        eprintln!("Volatile raw {} selected two ordinary XMem backings; the recorded VA stayed unmapped until the second Execute",
            if unordered { "UAV" } else { "SRV" });
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy, tiled buffers, Enhanced Barriers and DXC"]
    fn mapped_texture_payload_detiles_and_samples_on_guest_compute() -> anyhow::Result<()> {
        run_mapped_texture_sampling(false, true, false, 0)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Direct/Copy, tiled buffers, Enhanced Barriers and DXC"]
    fn placed_guest_texture_srv_follows_gpu_only_remaps() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, false, false, 0)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy, tiled buffers, Enhanced Barriers and DXC"]
    fn placed_guest_texture_srv_samples_on_native_compute() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, false, 0)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a hardware Gen9 GPU VA ledger and Compute queue"]
    fn placed_guest_texture_srv_samples_ordinary_xmem() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 0)
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires native Compute GPU VA, XORCIST_RECORD_ALWAYS=1, XORCIST_RECORD and an unpooled readback"]
    fn placed_guest_texture_records_real_detile_reuse() -> anyhow::Result<()> {
        run_mapped_texture_sampling_workload(true, true, true, 0, MappedCapture::Cold)
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires native Compute GPU VA, XORCIST_RECORD_ALWAYS=1, XORCIST_RECORD and an unpooled readback"]
    fn placed_guest_texture_capture_initializes_a_previously_detiled_footprint() -> anyhow::Result<()> {
        run_mapped_texture_sampling_workload(true, true, true, 0, MappedCapture::Warm)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires hardware D3D12 Compute/Copy, Enhanced Barriers and DXC"]
    fn placed_guest_texture_srv_samples_one_packed_mip() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 1)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires hardware D3D12 Compute/Copy, Enhanced Barriers and DXC"]
    fn volatile_mapped_srv_can_select_a_narrower_prepared_mip_range() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 2)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires hardware D3D12 Compute/Copy, Enhanced Barriers and DXC"]
    fn volatile_mapped_srv_uses_the_current_linear_or_srgb_view() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 3)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires hardware D3D12 Compute/Copy, Enhanced Barriers and DXC"]
    fn volatile_mapped_srv_can_select_a_prepared_array_slice_and_packed_mip() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 4)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Compute/Copy, tiled buffers, Enhanced Barriers and DXC"]
    fn volatile_mapped_srv_can_switch_guest_texture_backings() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 5)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_texture_partial_copy_publishes_to_physical_aliases() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 6)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires D3D12 tiled resources, Enhanced Barriers, ordinary XMem and DXC"]
    fn mapped_whole_texture_copy_snapshots_overlapping_physical_slices() -> anyhow::Result<()> {
        run_mapped_texture_copies(MappedCopyFixture::WholeColour)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires D3D12 tiled resources, Enhanced Barriers, ordinary XMem and DXC"]
    fn mapped_whole_depth_copy_preserves_both_planes() -> anyhow::Result<()> {
        const CHILD: &str = "XORCIST_TEST_MAPPED_COPY_RESOURCE_FLAGS";
        const FORCE_DECOMPRESS_EXPAND_DEPTH: u32 = 0x20;
        if std::env::var_os(CHILD).is_some() {
            return run_mapped_texture_copies(MappedCopyFixture::WholeDepth(FORCE_DECOMPRESS_EXPAND_DEPTH));
        }
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["queue::tests::mapped_whole_depth_copy_preserves_both_planes", "--exact", "--ignored", "--nocapture"])
            .env(CHILD, "1")
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::ensure!(!output.status.success() && stderr.contains("mapped CopyResourceX does not implement flags 0x20"),
            "unexpected CopyResourceX flag outcome {}\n{}\n{stderr}", output.status, String::from_utf8_lossy(&output.stdout));
        run_mapped_texture_copies(MappedCopyFixture::WholeDepth(0))
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires D3D12 tiled resources, Enhanced Barriers, ordinary XMem and DXC"]
    fn mapped_texture_copy_between_subresources_preserves_scope() -> anyhow::Result<()> {
        run_mapped_texture_copies(MappedCopyFixture::WithinTexture)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires D3D12 tiled resources, Enhanced Barriers, ordinary XMem and DXC"]
    fn mapped_texture_copy_between_depth_slices_preserves_scope() -> anyhow::Result<()> {
        run_mapped_texture_copies(MappedCopyFixture::WithinDepth)
    }

    #[cfg(windows)]
    enum MappedCopyFixture {
        WholeColour,
        WholeDepth(u32),
        WithinTexture,
        WithinDepth,
    }

    #[cfg(windows)]
    fn run_mapped_texture_copies(fixture: MappedCopyFixture) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, object::slot};
        use xorcist_formats::texture::{DENY_DEPTH_STENCIL_HTILE, Dimension, Swizzle, Texture, TextureDesc};
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_SAMPLE_DESC};

        let depth = matches!(fixture, MappedCopyFixture::WholeDepth(_) | MappedCopyFixture::WithinDepth);
        let within = matches!(fixture, MappedCopyFixture::WithinTexture | MappedCopyFixture::WithinDepth);
        let va = 0xb9_0020_0000 + (u64::from(depth) + 2 * u64::from(within)) * 0x200_0000;
        const MIPS: u32 = 4;
        // A -> B -> C -> A. B and C share a slice and the second and
        // third copies consume bytes written earlier in this same list.
        type CopyView = (usize, u32, u32, [u32; 2]);
        const BOX_SIZE: [u32; 2] = [16, 12];
        const BOX_COPIES: [(CopyView, CopyView); 3] = [
            ((0, 1, 0, [12, 8]), (0, 2, 1, [4, 3])),
            ((0, 2, 1, [4, 3]), (0, 3, 1, [5, 2])),
            ((0, 3, 1, [5, 2]), (0, 1, 0, [37, 7])),
        ];
        const DEPTH_COPIES: [(CopyView, CopyView); 3] = [
            ((0, 1, 0, [0, 0]), (0, 1, 1, [0, 0])),
            ((1, 1, 1, [0, 0]), (1, 1, 0, [0, 0])),
            ((0, 1, 1, [0, 0]), (0, 1, 0, [0, 0])),
        ];
        let copies = if depth { DEPTH_COPIES } else { BOX_COPIES };
        let desc = TextureDesc {
            dimension: Dimension::Tex2d, width: 256, height: 128, depth_or_array: 2, mips: MIPS,
            format: if depth { DXGI_FORMAT_R32G8X24_TYPELESS } else { DXGI_FORMAT_R32_UINT }.0 as u32,
            samples: 1, swizzle: if depth { Swizzle::SW_64KB_Z_X } else { Swizzle::SW_64KB_R_X },
        };
        let flags = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 | DENY_DEPTH_STENCIL_HTILE }
            else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 };
        let swizzles = [desc.swizzle, if depth || within { desc.swizzle } else { Swizzle::SW_64KB_S_X }];
        let make_layout = |swizzle| {
            let pipes = crate::console::current().pipes();
            let mut layout = Texture::resource(&TextureDesc { swizzle, ..desc }, flags, pipes)
                .map_err(|error| anyhow::anyhow!("whole-copy fixture layout: {error:?}"))?;
            for plane in &mut layout.planes {
                plane.layout.configure_xor(pipes);
            }
            Ok::<_, anyhow::Error>(layout)
        };
        let [source_layout, target_layout] = [make_layout(swizzles[0])?, make_layout(swizzles[1])?];
        let extent = source_layout.size;
        let half = (extent / 2) as usize;
        let half_pages = (half as u64 / PAGE) as u32;
        ensure!(extent == target_layout.size && extent.is_multiple_of(2 * PAGE));
        assert_eq!(source_layout.planes.len(), if depth { 2 } else { 1 });
        let mut section = gpu_va::OrdinarySectionFixture::new(3 * half_pages);
        let mut model = (0..3 * half).map(|byte| {
            let position = byte % half;
            let value = (position ^ (position >> 7) ^ (position >> 14) ^ ((byte / half) * 73)) as u8;
            if depth { value & 0x3f } else { value }
        }).collect::<Vec<_>>();
        section.write(0, &model);
        let cpu = section.alias_address() as *const u8;
        let vas = [va, va + extent];
        let resource_count = if within { 1 } else { 2 };
        let _regions = vas[..resource_count].iter().map(|&va|
            gpu_va::reserve_gpu_uav_buffer(va, extent).context("mapped texture reservation"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let null: This = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let (mut dev, mut fence, mut allocator, mut commands) = (null, null, null, null);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        let [direct, copy] = [0, 3].map(|kind| {
            let mut queue = null;
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
            queue
        });
        assert_eq!(crate::list::create_allocator(dev, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 0, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        let [source, target] = std::array::from_fn(|i| {
            if i >= resource_count { return null; }
            let (va, swizzle) = (vas[i], swizzles[i]);
            let native = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: desc.width.into(), Height: desc.height,
                DepthOrArraySize: 2, MipLevels: MIPS as u16, Format: DXGI_FORMAT(desc.format as i32),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x100 | swizzle.0 as i32), Flags: D3D12_RESOURCE_FLAGS(flags as i32),
                ..Default::default()
            };
            let mut resource = null;
            assert_eq!(crate::resource::create_at_address(dev, va, (&raw const native).cast(), 0, null.cast(),
                &iid(ID3D12Resource::IID), &mut resource), S_OK);
            resource
        });
        match fixture {
            MappedCopyFixture::WholeDepth(copy_flags) =>
                slot::<extern "system" fn(This, This, This, u32)>(commands, 0x2b0)(commands, target, source, copy_flags),
            MappedCopyFixture::WholeColour =>
                slot::<extern "system" fn(This, This, This)>(commands, 0x88)(commands, target, source),
            MappedCopyFixture::WithinTexture | MappedCopyFixture::WithinDepth => {
                use crate::list::CopyLocation;
                let list = crate::list::host_list(commands).context("in-place texture list")?;
                let texture = crate::resource::host_copy(source).context("in-place native texture")?;
                let entry_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
                crate::list::ensure_state(list, source, entry_state);
                let debug = list.list.cast::<ID3D12DebugCommandList>().ok();
                let copy_region = slot::<extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6])>(commands, 0x80);
                for ((src_plane, src_mip, src_slice, [left, top]), (dst_plane, dst_mip, dst_slice, [x, y])) in copies {
                    let src_sub = src_mip + src_slice * MIPS + 2 * MIPS * src_plane as u32;
                    let dst_sub = dst_mip + dst_slice * MIPS + 2 * MIPS * dst_plane as u32;
                    let src = CopyLocation::test_subresource(source, src_sub);
                    let dst = CopyLocation::test_subresource(source, dst_sub);
                    let area = [left, top, 0, left + BOX_SIZE[0], top + BOX_SIZE[1], 1];
                    let area = if depth { std::ptr::null() } else { &raw const area };
                    copy_region(commands, &dst, x, y, 0, &src, area);
                    assert_eq!(list.mapped_texture_state(&texture).0 as u32, entry_state,
                        "the scoped copy must preserve the state of the whole texture");
                    if let Some(debug) = &debug {
                        for subresource in [0, src_sub, dst_sub] {
                            // SAFETY: the live texture and subresources belong to this Direct list.
                            assert!(unsafe { debug.AssertResourceState(&texture.texture, subresource, entry_state) }.as_bool(),
                                "native subresource {subresource} did not return to its entry state");
                        }
                    }
                }
                let barrier = [0, source as u64,
                    u64::from(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) | (u64::from(entry_state) << 32),
                    D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u64];
                slot::<extern "system" fn(This, u32, *const u64) -> u32>(commands, 0xd0)(commands, 1, barrier.as_ptr());
            }
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let oracle_key = match fixture {
            MappedCopyFixture::WithinTexture => "XORCIST_XG_WITHIN_TEXTURE_COPY_ORACLE",
            MappedCopyFixture::WithinDepth => "XORCIST_XG_WITHIN_DEPTH_COPY_ORACLE",
            MappedCopyFixture::WholeDepth(_) => "XORCIST_XG_WHOLE_DEPTH_COPY_ORACLE",
            MappedCopyFixture::WholeColour => "XORCIST_XG_WHOLE_COPY_ORACLE",
        };
        let oracle = std::env::var_os(oracle_key).map(std::fs::read).transpose()?;
        if let Some(oracle) = &oracle { assert_eq!(oracle.len(), 3 * model.len()); }
        let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        for (flight, (from, to)) in [([0, 1], [1, 2]), ([2, 0], [0, 1]), ([1, 2], [2, 0])].into_iter().enumerate() {
            let ranges = [from, to].map(|slices| slices.map(|slice| PageRange {
                kind: 0, start: slice * half_pages, count: half_pages,
            }));
            let batches = std::array::from_fn::<_, 2, _>(|i| PageBatch { destination: vas[i], count: 2, ranges: ranges[i].as_ptr() });
            let physical_slice = |i: u32| { let at = i as usize * half; at..at + half };
            let gather = |slices: [u32; 2]| {
                [model[physical_slice(slices[0])].to_vec(), model[physical_slice(slices[1])].to_vec()].concat()
            };
            let input = gather(from);
            let mut output = if within { input.clone() } else { gather(to) };
            if within {
                let detile = |layout: &xorcist_formats::texture::Layout, bytes: &[u8], mip: u32, slice: u32| -> anyhow::Result<(Vec<u8>, usize)> {
                    let pitch = ((desc.width >> mip) * layout.desc.element_bytes) as usize;
                    let len = pitch * (desc.height >> mip) as usize;
                    let mut pixels = vec![0; len];
                    layout.detile(bytes, mip, slice, &mut pixels, pitch, len)
                        .map_err(|error| anyhow::anyhow!("decode subresource copy fixture: {error:?}"))?;
                    Ok((pixels, pitch))
                };
                for ((src_plane, src_mip, src_slice, [left, top]), (dst_plane, dst_mip, dst_slice, [x, y])) in copies {
                    assert_eq!(src_plane, dst_plane);
                    let plane = &source_layout.planes[src_plane];
                    let layout = &plane.layout;
                    let memory = &mut output[plane.offset as usize..][..layout.size as usize];
                    let (src, src_pitch) = detile(layout, memory, src_mip, src_slice)?;
                    let (mut dst, dst_pitch) = detile(layout, memory, dst_mip, dst_slice)?;
                    let texel_bytes = layout.desc.element_bytes as usize;
                    let [width, height] = if depth { [desc.width >> src_mip, desc.height >> src_mip] } else { BOX_SIZE };
                    let row_bytes = texel_bytes * width as usize;
                    for row in 0..height {
                        let read = (top + row) as usize * src_pitch + texel_bytes * left as usize;
                        let write = (y + row) as usize * dst_pitch + texel_bytes * x as usize;
                        dst[write..write + row_bytes].copy_from_slice(&src[read..read + row_bytes]);
                    }
                    layout.tile(memory, dst_mip, dst_slice, &dst, dst_pitch, dst.len())
                        .map_err(|error| anyhow::anyhow!("encode subresource copy fixture: {error:?}"))?;
                }
            } else {
                for (read, write) in source_layout.planes.iter().zip(&target_layout.planes) {
                    let src = &input[read.offset as usize..][..read.layout.size as usize];
                    let dst = &mut output[write.offset as usize..][..write.layout.size as usize];
                    for slice in 0..2 {
                        for mip in 0..MIPS {
                            let stride = ((desc.width >> mip) * read.layout.desc.element_bytes) as usize;
                            let len = stride * (desc.height >> mip) as usize;
                            let mut pixels = vec![0; len];
                            read.layout.detile(src, mip, slice, &mut pixels, stride, len)
                                .map_err(|error| anyhow::anyhow!("decode physical fixture: {error:?}"))?;
                            write.layout.tile(dst, mip, slice, &pixels, stride, len)
                                .map_err(|error| anyhow::anyhow!("encode physical fixture: {error:?}"))?;
                        }
                    }
                }
            }
            for (i, dst) in (if within { from } else { to }).into_iter().enumerate() {
                model[physical_slice(dst)].copy_from_slice(&output[i * half..(i + 1) * half]);
            }
            let ready = 2 * flight as u64 + 1;
            assert_eq!(copy_page_mappings(copy, resource_count as u32, batches.as_ptr(), section.address(0), 3 * half_pages, 0), S_OK);
            assert_eq!(signal(copy, fence, ready), S_OK);
            assert_eq!(wait_x(direct, fence, ready, &top), S_OK);
            execute(direct, 1, &commands);
            assert_eq!(signal(direct, fence, ready + 1), S_OK);
            let start = std::time::Instant::now();
            while crate::fence::completed(fence) < ready + 1 {
                ensure!(start.elapsed().as_secs() < 5, "texture copy did not retire");
                std::thread::yield_now();
            }
            // SAFETY: the Direct fence covers publication into this CPU alias.
            let actual = unsafe { std::slice::from_raw_parts(cpu, model.len()) };
            assert_eq!(actual.iter().zip(&model).position(|(a, b)| a != b), None, "physical bytes after flight {flight}");
            if let Some(oracle) = &oracle {
                let start = flight * model.len();
                assert_eq!(actual.iter().zip(&oracle[start..start + model.len()]).position(|(a, b)| a != b), None,
                    "XG_XS physical bytes after flight {flight}");
            }
        }
        ensure!(crate::host::host().context("mapped texture copy adapter")?.log_messages().is_none(), "D3D12 debug layer reported errors");
        for object in [commands, allocator, source, target, direct, copy, fence, dev] {
            if !object.is_null() {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        gpu_va::unregister_sparse_range(va as usize, (va + resource_count as u64 * extent) as usize);
        if within {
            eprintln!("Guest CopyTextureRegion preserved scoped states and physical bytes in three remaps with dependent subresource copies");
        } else {
            eprintln!("Guest CopyResource preserved physical padding across three partially overlapping remaps, {} planes, {} bytes per snapshot",
                source_layout.planes.len(), model.len());
        }
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32_clear_publishes_to_physical_aliases() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 7)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32_full_clear_preserves_physical_padding() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 8)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32_draws_publish_one_attachment_pass() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 9)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32_draws_publish_before_guest_transition() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 10)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32_twin_round_trips_through_native_compute() -> anyhow::Result<()> {
        run_mapped_texture_sampling(true, true, true, 11)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_d32s8_plane_clears_preserve_physical_aliases() -> anyhow::Result<()> {
        run_mapped_d32s8(MappedD32s8Write::None)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires D3D12 native queues, typed R8 UAV load/store, ordinary XMem and DXC"]
    fn mapped_d32s8_compute_uavs_publish_both_planes_after_remap() -> anyhow::Result<()> {
        run_mapped_d32s8(MappedD32s8Write::Dispatch)
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires native Direct/Compute/Copy, typed R8 UAV, ordinary XMem and XORCIST_RECORD_ALWAYS=1"]
    fn mapped_d32s8_indirect_replays_gpu_derived_dispatches() -> anyhow::Result<()> {
        run_mapped_d32s8(MappedD32s8Write::Indirect)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native Direct/Compute/Copy, ordinary XMem and DXC"]
    fn mapped_d32s8_compute_uav_clears_publish_both_planes_after_remap() -> anyhow::Result<()> {
        run_mapped_d32s8(MappedD32s8Write::Clear)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_colour_uav_clear_and_atomics_publish_to_copy_alias() -> anyhow::Result<()> {
        run_mapped_colour_uav(ColourUavCase::Static)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn mapped_colour_dispatch_reads_disjoint_mip_and_slice_of_its_uav() -> anyhow::Result<()> {
        run_mapped_colour_uav(ColourUavCase::Mixed)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn volatile_mapped_colour_uav_captures_backing_at_execute() -> anyhow::Result<()> {
        run_mapped_colour_uav(ColourUavCase::Volatile)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn volatile_mapped_colour_uavs_validate_physical_aliases_per_dispatch() -> anyhow::Result<()> {
        run_colour_with_overlap_check(
            "queue::tests::volatile_mapped_colour_uavs_validate_physical_aliases_per_dispatch",
            "volatile texture UAV writes overlap in physical memory within a Dispatch",
            ColourUavCase::MultipleVolatile, ColourUavCase::OverlappingVolatile,
        )
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct/Compute, ordinary XMem and DXC"]
    fn volatile_mapped_colour_srv_and_uav_check_physical_read_write_aliases() -> anyhow::Result<()> {
        run_colour_with_overlap_check(
            "queue::tests::volatile_mapped_colour_srv_and_uav_check_physical_read_write_aliases",
            "volatile texture SRV and UAV overlap in physical memory within a Dispatch",
            ColourUavCase::MixedVolatile, ColourUavCase::OverlappingMixedVolatile,
        )
    }

    #[cfg(windows)]
    fn run_colour_with_overlap_check(test: &str, error: &str, allowed: ColourUavCase, rejected: ColourUavCase) -> anyhow::Result<()> {
        const CHILD: &str = "XORCIST_TEST_OVERLAPPING_VOLATILE_TEXTURE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return run_mapped_colour_uav(rejected);
        }
        // Guest Execute has no HRESULT. Run the invalid mapping in another
        // process so the real queue's submission failure can be asserted.
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", test, "--ignored", "--nocapture"])
            .env(CHILD, "1")
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::ensure!(!output.status.success() && stderr.contains(error),
            "unexpected overlap test outcome {}\n{}\n{}", output.status, String::from_utf8_lossy(&output.stdout), stderr);
        run_mapped_colour_uav(allowed)
    }

    #[cfg(windows)]
    enum ColourUavCase { Static, Mixed, Volatile, MultipleVolatile, OverlappingVolatile, MixedVolatile, OverlappingMixedVolatile }

    #[cfg(windows)]
    fn run_mapped_colour_uav(case: ColourUavCase) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, object::slot};
        use xorcist_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        use xorcist_shader::ResourceType::{Srv, Uav};
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let late_mixed = matches!(case, ColourUavCase::MixedVolatile | ColourUavCase::OverlappingMixedVolatile);
        let mixed = matches!(case, ColourUavCase::Mixed) || late_mixed;
        let overlapping = matches!(case, ColourUavCase::OverlappingVolatile | ColourUavCase::OverlappingMixedVolatile);
        let multiple = matches!(case, ColourUavCase::MultipleVolatile | ColourUavCase::OverlappingVolatile);
        let single_late = matches!(case, ColourUavCase::Volatile);
        let late = single_late || multiple || late_mixed;
        let va: u64 = 0xb0_0020_0000 + (u64::from(mixed) + 2 * u64::from(late) + u64::from(multiple)
            + 2 * u64::from(late_mixed)) * 0x200_0000;
        let mip = if late_mixed { 2 } else { 1 };
        const SLICE: u32 = 1;
        const CLEAR: u32 = 0x8899;
        const CPU_EDIT: u32 = 0x8123_abcd;
        const CPU_SOURCE_EDIT: u32 = 229;
        let read_views = if late_mixed { [(3, 1), (2, 0)] } else { [(2, 1), (1, 0)] };
        const RECT: [i32; 4] = [3, 5, 10, 12];
        let desc = TextureDesc {
            dimension: Dimension::Tex2d, width: 256, height: 128, depth_or_array: 2, mips: 4,
            format: DXGI_FORMAT_R32_UINT.0 as u32, samples: 1, swizzle: Swizzle::SW_64KB_R_X,
        };
        let mut layout = Texture::new(&desc).map_err(|error| anyhow::anyhow!("mapped colour layout: {error:?}"))?.planes.remove(0).layout;
        layout.configure_xor(crate::console::current().pipes());
        if late_mixed {
            let (read_mip, read_slice) = read_views[0];
            assert!(layout.mips[mip as usize].tail.is_some() && layout.mips[read_mip as usize].tail.is_some());
            assert_eq!(crate::gpudetile::mapped_mip_span(&layout, mip, SLICE),
                crate::gpudetile::mapped_mip_span(&layout, read_mip, read_slice),
                "the successful dispatch must read and write distinct texels within one physical tail block");
        }
        let span = layout.size.next_multiple_of(PAGE);
        let pages = (span / PAGE) as u32;
        let mut section = gpu_va::OrdinarySectionFixture::new(3 * pages);
        let cpu = section.alias_address() as *const u8;
        let source_value = |index: usize, view: usize, x: usize, cpu_edited: bool| -> u32 {
            if cpu_edited && view == 0 && x == 1 { return CPU_SOURCE_EDIT; }
            11 + 7 * index as u32 + 13 * view as u32 + 3 * x as u32
        };
        let image = |index: usize, updated: bool, cpu_edited: bool| -> anyhow::Result<Vec<u8>> {
            let mut tiled = vec![0x53 + index as u8 * 61; span as usize];
            let width = desc.width >> mip;
            let height = desc.height >> mip;
            let mut pixels = Vec::with_capacity((4 * width * height) as usize);
            for y in 0..height {
                for x in 0..width {
                    let mut value = x * 37 + y * 307 + (index as u32 + 1) * 851;
                    if cpu_edited && (x, y) == (18, 7) { value = CPU_EDIT; }
                    if updated {
                        if !late && (3..10).contains(&x) && (5..12).contains(&y) { value = CLEAR; }
                        if matches!((x, y), (4, 6) | (18, 7)) {
                            let texel = usize::from(x == 18);
                            let delta = if mixed {
                                source_value(index, 0, texel, cpu_edited) + source_value(index, 1, texel, cpu_edited)
                            } else { 7 };
                            value += 2 * delta;
                            if late && cpu_edited && (x, y) == (4, 6) { value += 2 * delta; }
                        }
                    }
                    pixels.extend_from_slice(&value.to_le_bytes());
                }
            }
            layout.tile(&mut tiled, mip, SLICE, &pixels, (width * 4) as usize, pixels.len())
                .map_err(|error| anyhow::anyhow!("tile R32 texture: {error:?}"))?;
            if multiple {
                pixels.clear();
                for y in 0..height {
                    for x in 0..width {
                        let mut value = x * 43 + y * 199 + (index as u32 + 1) * 0x10000;
                        if updated && matches!((x, y), (9, 3) | (29, 15)) {
                            value += if cpu_edited { 52 } else { 26 };
                        }
                        pixels.extend_from_slice(&value.to_le_bytes());
                    }
                }
                layout.tile(&mut tiled, mip, 0, &pixels, (width * 4) as usize, pixels.len())
                    .map_err(|error| anyhow::anyhow!("tile second volatile UAV slice: {error:?}"))?;
            }
            if mixed {
                for (view, (mip, slice)) in read_views.into_iter().enumerate() {
                    let row = ((desc.width >> mip) * 4) as usize;
                    let mut pixels = vec![0x21 + view as u8; row * (desc.height >> mip) as usize];
                    for x in 0..2 {
                        pixels[4 * x..4 * x + 4].copy_from_slice(&source_value(index, view, x, cpu_edited).to_le_bytes());
                    }
                    layout.tile(&mut tiled, mip, slice, &pixels, row, pixels.len())
                        .map_err(|error| anyhow::anyhow!("tile input view {view}: {error:?}"))?;
                }
            }
            Ok(tiled)
        };
        let mut expected = [image(0, false, false)?, image(1, false, false)?];
        for (index, data) in expected.iter().enumerate() {
            section.write(index * span as usize, data);
        }
        let from_va = va + span;
        let to_va = from_va + span;
        let replacement_va = to_va + span;
        let _texture = gpu_va::reserve_gpu_uav_buffer(va, span).context("colour texture reservation")?;
        let _input = gpu_va::reserve_gpu_buffer(from_va, span).context("Copy source alias")?;
        let _output = gpu_va::reserve_gpu_buffer(to_va, span).context("Copy output")?;
        let _replacement = if late { Some(gpu_va::reserve_gpu_uav_buffer(replacement_va, span).context("late colour GPU VA")?) }
            else { None };
        let host = crate::host::host().context("mapped colour adapter")?;
        let null: This = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let (mut dev, mut fence, mut gate, mut direct_probe, mut resource, mut heap, mut signature) =
            (null, null, null, null, null, null, null);
        let (mut replacement, mut compute_gate) = (null, null);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        ensure!(crate::list::native_compute(2), "requires native Compute");
        let make_queue = |kind| {
            let mut out = null;
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut out), S_OK);
            out
        };
        let make_list = |kind| {
            let (mut alloc, mut commands) = (null, null);
            assert_eq!(crate::list::create_allocator(dev, kind, &iid(ID3D12CommandAllocator::IID), &mut alloc), S_OK);
            let id = if kind == 3 {
                guid(0x30bc77b9, 0x8379, 0x4b25, [0x95, 0xde, 0xb8, 0x58, 0x8c, 0x42, 0x27, 0x5d])
            } else {
                iid(ID3D12GraphicsCommandList::IID)
            };
            assert_eq!(crate::list::create_list(dev, 0, kind, alloc, null, &id, &mut commands), S_OK);
            (alloc, commands)
        };
        let [direct, compute, copy] = [0, 2, 3].map(make_queue);
        let [(da, clears), (ca, writes), (xa, reads)] = [0, 2, 3].map(make_list);
        for out in [&mut fence, &mut gate, &mut direct_probe] {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], out), S_OK);
        }
        if single_late {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut compute_gate), S_OK);
        }
        let native_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: desc.width.into(), Height: desc.height,
            DepthOrArraySize: 2, MipLevels: 4, Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x100 | desc.swizzle.0 as i32), Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert_eq!(crate::resource::create_at_address(dev, va, (&raw const native_desc).cast(), 0, null.cast(),
            &iid(ID3D12Resource::IID), &mut resource), S_OK);
        if late {
            assert_eq!(crate::resource::create_at_address(dev, replacement_va, (&raw const native_desc).cast(), 0, null.cast(),
                &iid(ID3D12Resource::IID), &mut replacement), S_OK);
        }
        let [source, target] = [from_va, to_va].map(|address| {
            let mut buffer = null;
            let desc = gpu_va::buffer_desc(span);
            assert_eq!(crate::resource::create_at_address(dev, address, (&raw const desc).cast(), u32::MAX, null.cast(),
                &iid(ID3D12Resource::IID), &mut buffer), S_OK);
            buffer
        });
        let heap_desc = [0u32, if multiple { 4 } else if mixed { 3 } else { 1 }, 1, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: SLICE, ArraySize: 1, PlaneSlice: 0 },
            },
        };
        let handle = crate::descriptor::heap(heap).start;
        crate::descriptor::create_uav(dev, resource, null, (&raw const view).cast(), handle);
        if multiple {
            let second_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0 },
                },
                ..view
            };
            let second_handle = crate::descriptor::heap(heap).handle(3).unwrap();
            crate::descriptor::create_uav(dev, replacement, null, (&raw const second_view).cast(), second_handle);
        }
        let set_srvs = |source| {
            for (index, (mip, slice)) in read_views.into_iter().enumerate() {
                let (slice, count) = if mixed && !late && index == 0 { (0, 2) } else { (slice, 1) };
                let srv = [DXGI_FORMAT_R32_UINT.0 as u32, D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32,
                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, mip, 1, slice, count, 0, 0];
                crate::descriptor::create_srv(dev, source, &srv,
                    crate::descriptor::heap(heap).handle(index as u32 + 1).unwrap());
            }
        };
        if mixed { set_srvs(resource); }
        let clear = slot::<extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const crate::list::Rect)>(clears, 0x1a8);
        if !late {
            clear(clears, handle, handle, resource, &[CLEAR; 4], 1, RECT.as_ptr().cast());
        }
        let dma = slot::<extern "system" fn(This, This, u64, This, u64, u64)>(reads, 0x58);
        dma(reads, target, 0, source, 0, span);
        let guest = r#"
[RootSignature("UAV(u0), DescriptorTable(UAV(u1))")]
[numthreads(1,1,1)]
void main() {}
"#;
        let guest = if late_mixed {
            guest.replace("UAV(u1)", "UAV(u1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE), SRV(t0, numDescriptors=2, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)")
        } else if mixed {
            guest.replace("UAV(u1)", "UAV(u1), SRV(t0, numDescriptors=2)")
        } else if multiple {
            guest.replace("UAV(u1)", "UAV(u1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE), UAV(u2, offset=3, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)")
        } else if late {
            guest.replace("UAV(u1)", "UAV(u1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)")
        } else { guest.to_owned() };
        let guest = crate::hlsl::dxc_compile_for("mapped colour guest root", &guest, "main", "cs_6_0")?;
        let shader = r#"
cbuffer B : register(b0) { uint tableOffset; }
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")]
[numthreads(2,1,1)]
void main(uint id : SV_DispatchThreadID) {
    RWTexture2DArray<uint> target = ResourceDescriptorHeap[tableOffset / 32];
    uint delta = 7;
    InterlockedAdd(target[id == 0 ? uint3(4,6,0) : uint3(18,7,0)], delta);
}
"#;
        let shader = if mixed {
            let shader = shader.replace("uint delta = 7;", r#"
    Texture2DArray<uint> differentMip = ResourceDescriptorHeap[tableOffset / 32 + 1];
    Texture2DArray<uint> differentSlice = ResourceDescriptorHeap[tableOffset / 32 + 2];
    uint delta = differentMip.Load(int4(id,0,0,0)) + differentSlice.Load(int4(id,0,0,0));
"#);
            if late { shader } else { shader.replace("differentMip.Load(int4(id,0,0,0))", "differentMip.Load(int4(id,0,1,0))") }
        } else if multiple {
            shader.replace("], delta);", r#"], delta);
    RWTexture2DArray<uint> second = ResourceDescriptorHeap[tableOffset / 32 + 3];
    InterlockedAdd(second[id == 0 ? uint3(9,3,0) : uint3(29,15,0)], 13);"#)
        } else { shader.to_owned() };
        let shader = crate::hlsl::dxc_compile_for("mapped colour atomics", &shader, "main", "cs_6_6")?;
        // SAFETY: the live shader and root signature outlive PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let entries = if mixed { &[(Uav, 0), (Srv, 1), (Srv, 2)][..] }
            else if multiple { &[(Uav, 0), (Uav, 3)][..] }
            else { &[(Uav, 0)][..] };
        let pipeline = crate::pipeline::compute_tables_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped R32 colour atomics".into(), state: String::new(),
        }, shader, entries, false);
        let create = slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(dev, 0x80);
        assert_eq!(create(dev, 0, guest.as_ptr(), guest.len(), &iid(ID3D12RootSignature::IID), &mut signature), S_OK);
        if mixed && !late {
            // Exercise scoped states inside a recording that already has a
            // whole-resource state other than COMMON.
            crate::list::ensure_state(crate::list::host_list(writes).context("colour Compute list")?, resource,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
        }
        slot::<extern "system" fn(This, This)>(writes, 0x108)(writes, signature);
        slot::<extern "system" fn(This, This)>(writes, 0xc8)(writes, pipeline);
        slot::<extern "system" fn(This, u32, *const This)>(writes, 0x100)(writes, 1, &heap);
        slot::<extern "system" fn(This, u32, u64)>(writes, 0x118)(writes, 1, handle);
        for dispatch in 0..2 {
            if dispatch == 1 && !late {
                let entry = crate::list::Barrier::named_uav(resource);
                let barrier = slot::<extern "system" fn(This, u32, *const crate::list::Barrier, u32, *mut std::ffi::c_void)>(writes, 0x460);
                barrier(writes, 1, &entry, 0, std::ptr::null_mut());
            }
            slot::<extern "system" fn(This, u32, u32, u32)>(writes, 0x70)(writes, 1, 1, 1);
        }
        if mixed && !late {
            crate::list::ensure_state(crate::list::host_list(writes).context("colour Compute list")?, resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        }
        for commands in [clears, writes, reads] {
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        }
        let (_, access) = crate::list::host_list(writes).context("colour Compute list")?.compute_packet()?;
        let access = access.context("colour access plan")?;
        if multiple {
            assert!(access.writes.is_empty() && access.reads.is_empty());
            assert_eq!(access.late_texture_dispatches, [0..2, 2..4]);
            assert_eq!(access.descriptors.len(), 2);
            assert!(access.detiles.iter().all(|transfer| transfer.alias.as_ref().is_some_and(|alias| alias.writable)));
        } else if late_mixed {
            assert!(access.writes.is_empty() && access.reads.is_empty());
            assert_eq!(access.late_texture_dispatches, [0..3, 3..6]);
            assert_eq!(access.descriptors.len(), 3);
            assert_eq!(access.detiles.iter().filter(|transfer| transfer.alias.as_ref().is_some_and(|alias| alias.writable)).count(), 2);
            set_srvs(replacement);
        } else if late {
            assert!(access.writes.is_empty() && access.reads.is_empty(), "the recording must not hold its initial backing in the access plan");
            let [first, second] = access.detiles.as_slice() else { anyhow::bail!("expected two recorded volatile texture uses") };
            let ([first_source], [second_source]) = (first.sources.as_slice(), second.sources.as_slice()) else {
                anyhow::bail!("each single-subresource UAV must have one physical range");
            };
            assert!(first.alias.as_ref().is_some_and(|alias| alias.writable) && first_source.same_range(second_source));
            assert!(first_source.bytes < span, "volatile writes must keep a bounded physical range");
            let [record] = access.descriptors.as_slice() else { anyhow::bail!("expected one leased slot shared by both Dispatches") };
            let other_mip = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: mip + 1, FirstArraySlice: SLICE, ArraySize: 1, PlaneSlice: 0 },
                },
                ..view
            };
            crate::descriptor::create_uav(dev, replacement, null, (&raw const other_mip).cast(), handle);
            assert!(!record.accepts_current_view(), "a different mip would invalidate the recorded footprints");
            crate::descriptor::create_uav(dev, resource, null, (&raw const view).cast(), handle);
            assert!(record.accepts_current_view());
        } else {
            let [barrier] = access.ordering.as_slice() else { anyhow::bail!("expected one texture barrier range") };
            assert!(barrier.same_range(crate::resource::mapped_texture(resource).unwrap().0));
            let [write] = access.writes.as_slice() else { anyhow::bail!("expected one physical interval for both Dispatch writes") };
            assert!(write.bytes < span, "UAV must publish only its physical subresource range");
            if mixed {
                assert_eq!(access.detiles.len(), 6, "each Dispatch reads one mip across both array slices and another single subresource");
                assert!(access.detiles.iter().all(|transfer| transfer.subresources.len() == 1
                    && matches!(transfer.sources.as_slice(), [source] if source.bytes <= layout.slice_size)),
                    "partial mip views must not refresh entire array slices");
            }
        }
        let output = PageRange { kind: 0, start: 2 * pages, count: pages };
        let output_batch = PageBatch { destination: to_va, count: 1, ranges: &raw const output };
        assert_eq!(copy_page_mappings(copy, 1, &output_batch, section.address(0), 3 * pages, 0), S_OK);
        let top = FenceSyncParams { control_flags: ALL_WAIT_ENGINES, ..Default::default() };
        let oracle_key = if late_mixed { "XORCIST_XG_MIXED_VOLATILE_COLOUR_ORACLE" }
            else if mixed { "XORCIST_XG_MIXED_COLOUR_ORACLE" }
            else if multiple { "XORCIST_XG_MULTIPLE_VOLATILE_COLOUR_ORACLE" }
            else if late { "XORCIST_XG_VOLATILE_COLOUR_ORACLE" }
            else { "XORCIST_XG_COLOUR_UAV_ORACLE" };
        let oracle = std::env::var_os(oracle_key).map(std::fs::read).transpose()?;
        let physical_edit = layout.offset(mip, 18, 7, SLICE).map_err(|error| anyhow::anyhow!("CPU edit offset: {error:?}"))?;
        let source_edit = layout.offset(read_views[0].0, 1, 0, read_views[0].1)
            .map_err(|error| anyhow::anyhow!("CPU source edit offset: {error:?}"))?;
        let before_compute = gpu_va::measurements::compute_snapshot();
        if overlapping {
            ensure!(2 * layout.slice_size == span && layout.slice_size.is_multiple_of(PAGE));
            let valid = PageRange { kind: 0, start: 0, count: pages };
            let swapped = [
                PageRange { kind: 0, start: pages / 2, count: pages / 2 },
                PageRange { kind: 0, start: 0, count: pages / 2 },
            ];
            let batches = [
                PageBatch { destination: va, count: 1, ranges: &raw const valid },
                PageBatch { destination: replacement_va, count: 2, ranges: swapped.as_ptr() },
            ];
            assert_eq!(copy_page_mappings(copy, 2, batches.as_ptr(), section.address(0), 3 * pages, 0), S_OK);
            assert_eq!(signal(copy, fence, 1), S_OK);
            let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while crate::fence::completed(fence) < 1 {
                ensure!(std::time::Instant::now() < end, "overlapping fixture mappings did not retire");
                std::thread::yield_now();
            }
            execute(compute, 1, &writes);
            assert_eq!(signal(compute, fence, 2), S_OK);
            while crate::fence::completed(fence) < 2 && std::time::Instant::now() < end {
                std::thread::yield_now();
            }
            anyhow::bail!("the invalid GPU submission did not report the expected physical conflict");
        }
        let images = if late { [0, 1, 1] } else { [0, 1, 0] };
        for (flight, index) in images.into_iter().enumerate() {
            let cpu_edited = flight == 2;
            if cpu_edited {
                // SAFETY: both previous GPU flights have finished. The
                // CPU alias covers this texel in the first physical image.
                // The raw write intentionally uses no notification helper.
                unsafe { cpu.add(index * span as usize + physical_edit as usize).cast_mut().cast::<u32>().write_unaligned(CPU_EDIT.to_le()) };
                if mixed {
                    // SAFETY: this is another live texel in the same retired backing.
                    unsafe { cpu.add(index * span as usize + source_edit as usize).cast_mut().cast::<u32>().write_unaligned(CPU_SOURCE_EDIT.to_le()) };
                }
            }
            let range = PageRange { kind: 0, start: index as u32 * pages, count: pages };
            let value = 4 * flight as u64 + 1;
            let inactive = PageRange { kind: 0, start: 0, count: pages };
            let mut batches = vec![
                PageBatch { destination: va, count: 1, ranges: if single_late && flight == 1 { &raw const inactive } else { &raw const range } },
                PageBatch { destination: from_va, count: 1, ranges: &raw const range },
            ];
            if multiple || late_mixed || single_late && flight == 1 {
                batches.push(PageBatch { destination: replacement_va, count: 1, ranges: &raw const range });
            }
            assert_eq!(copy_page_mappings(copy, batches.len() as u32, batches.as_ptr(), section.address(0), 3 * pages, 0), S_OK);
            assert_eq!(signal(copy, fence, value), S_OK);
            assert_eq!(wait_x(direct, fence, value, &top), S_OK);
            if !late {
                execute(direct, 1, &clears);
            }
            assert_eq!(signal2_x(direct, fence, value + 1, null.cast(), null.cast()), S_OK);
            let parked = flight as u64 + 1;
            assert_eq!(wait(direct, gate, parked), S_OK);
            assert_eq!(signal(direct, direct_probe, parked), S_OK);
            assert_eq!(wait_x(compute, fence, value + 1, &top), S_OK);
            if single_late && flight == 1 {
                assert_eq!(wait_x(compute, compute_gate, 1, &top), S_OK);
                crate::descriptor::create_uav(dev, replacement, null, (&raw const view).cast(), handle);
            }
            execute(compute, 1, &writes);
            assert_eq!(signal2_x(compute, fence, value + 2, null.cast(), null.cast()), S_OK);
            if single_late && flight == 1 {
                let blocked = crate::fence::completed(fence) < value + 2;
                crate::descriptor::create_uav(dev, resource, null, (&raw const view).cast(), handle);
                assert_eq!(crate::resource::resource_release(replacement), 0);
                assert_eq!(crate::fence::signal(compute_gate, 1), S_OK);
                ensure!(blocked, "Compute executed through the closed guest wait");
            }
            assert_eq!(wait_x(copy, fence, value + 2, &top), S_OK);
            execute(copy, 1, &reads);
            assert_eq!(signal(copy, fence, value + 3), S_OK);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while crate::fence::completed(fence) < value + 3 && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            let finished = crate::fence::completed(fence) >= value + 3;
            let held = crate::fence::completed(direct_probe) < parked;
            assert_eq!(crate::fence::signal(gate, parked), S_OK);
            ensure!(finished && held, "Compute and Copy must finish while Direct is parked");
            expected[index] = image(index, true, cpu_edited)?;
            for (image_index, data) in expected.iter().chain(std::iter::once(&expected[index])).enumerate() {
                // SAFETY: both GPU producers have published to this live CPU alias.
                let actual = unsafe { std::slice::from_raw_parts(cpu.add(image_index * span as usize), span as usize) };
                let first = actual.iter().zip(data).position(|(a, b)| a != b);
                ensure!(first.is_none(), "execution {index}, physical image {image_index}: first differing byte {first:?}");
                if image_index == 2 && !cpu_edited && let Some(oracle) = &oracle {
                    let start = index * span as usize;
                    ensure!(oracle.get(start..start + span as usize) == Some(actual), "Copy alias differs from XG_XS");
                }
            }
        }
        let compute_after = gpu_va::measurements::compute_snapshot();
        eprintln!("Compute planned {} bytes RAM to VRAM and {} bytes VRAM to RAM across six dispatches",
            compute_after[4] - before_compute[4], compute_after[5] - before_compute[5]);
        if late_mixed {
            eprintln!("Volatile texture SRV and UAV used distinct bytes of the same physical mip tail; overlapping remap rejected");
            crate::object::release(replacement);
        } else if multiple {
            eprintln!("Two volatile UAVs wrote disjoint slices of one physical backing; rejected remap with overlapping slices");
            crate::object::release(replacement);
        } else if late {
            eprintln!("Volatile texture UAV captured the replacement before descriptor overwrite and Release; checked {} physical bytes",
                2 * span);
            crate::object::release(compute_gate);
        } else {
            eprintln!("Direct colour UAV clear and native Compute atomics reached the Copy alias after BatchX; checked {} physical bytes",
                2 * span);
        }
        if mixed {
            eprintln!("One texture supplied SRVs from a different mip and a different slice while its selected UAV was written");
        }
        if (mixed || late) && let Ok(messages) = host.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: the live info queue and the sizes in its messages
            // belong to this device. The allocation below has pointer alignment.
            unsafe {
                for index in 0..messages.GetNumStoredMessages() {
                    let mut bytes = 0;
                    messages.GetMessage(index, None, &mut bytes)?;
                    let mut storage = vec![0usize; bytes.div_ceil(std::mem::size_of::<usize>())];
                    let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    messages.GetMessage(index, Some(message), &mut bytes)?;
                    let message = &*message;
                    if matches!(message.Severity, D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR) {
                        let description = std::ffi::CStr::from_ptr(message.pDescription.cast()).to_string_lossy();
                        anyhow::bail!("D3D12 debug layer rejected the mapped texture dispatch: {description}");
                    }
                }
            }
            eprintln!("D3D12 debug layer reported no errors for the mapped texture dispatch");
        }
        for obj in [writes, clears, reads, ca, da, xa, signature, pipeline, heap, source, target, resource,
            fence, gate, direct_probe, compute, copy, direct, dev] {
            crate::object::release(obj);
        }
        Ok(())
    }

    #[cfg(windows)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MappedD32s8Write {
        None,
        Dispatch,
        Clear,
        #[cfg(feature = "diagnostics")]
        Indirect,
    }

    #[cfg(windows)]
    fn run_mapped_d32s8(write: MappedD32s8Write) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, object::slot};
        use xorcist_formats::texture::{DENY_DEPTH_STENCIL_HTILE, Dimension, Swizzle, Texture, TextureDesc};
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let writable = write != MappedD32s8Write::None;
        #[cfg(feature = "diagnostics")]
        let indirect = write == MappedD32s8Write::Indirect;
        #[cfg(not(feature = "diagnostics"))]
        let indirect = false;
        let shader_writes = write == MappedD32s8Write::Dispatch || indirect;
        let component_placed = write == MappedD32s8Write::Clear;
        let va: u64 = 0xaf_0020_0000 + write as u64 * 0x200_0000;
        const MIP: u32 = 1;
        const SLICE: u32 = 1;
        const RECTS: [[i32; 4]; 2] = [[21, 7, 34, 15], [3, 4, 12, 10]];
        let desc = TextureDesc {
            dimension: Dimension::Tex2d, width: 256, height: 128, depth_or_array: 2, mips: 4,
            format: DXGI_FORMAT_R32G8X24_TYPELESS.0 as u32, samples: 1, swizzle: Swizzle::SW_64KB_Z_X,
        };
        let flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 | DENY_DEPTH_STENCIL_HTILE
            | if writable { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 } else { 0 };
        let mut layout = Texture::resource(&desc, flags, crate::console::current().pipes())
            .map_err(|error| anyhow::anyhow!("guest D32S8 layout: {error:?}"))?;
        ensure!(layout.planes.len() == 2);
        for plane in &mut layout.planes {
            plane.layout.configure_xor(crate::console::current().pipes());
        }
        let span = layout.size.next_multiple_of(PAGE);
        let pages = (span / PAGE) as u32;
        let section_pages = 2 * pages + if indirect { 3 } else { 1 };
        let mut section = gpu_va::OrdinarySectionFixture::new(section_pages);
        let alias = section.alias_address();
        let image = |index: usize, cleared: bool, restored_dsv: bool| -> anyhow::Result<Vec<u8>> {
            let mut tiled = vec![0x37 + 41 * index as u8; span as usize];
            let (width, height) = ((desc.width >> MIP) as usize, (desc.height >> MIP) as usize);
            for (p, plane) in layout.planes.iter().enumerate() {
                let element = if p == 0 { 4 } else { 1 };
                let [left, top, right, bottom] = RECTS[p];
                let mut linear = Vec::with_capacity(width * height * element);
                for y in 0..height {
                    for x in 0..width {
                        let updated = cleared && (left..right).contains(&(x as i32))
                            && (top..bottom).contains(&(y as i32));
                        let dispatched = cleared && shader_writes && matches!((x, y), (23, 8) | (4, 5))
                            && !(restored_dsv && updated);
                        if p == 0 {
                            let mut depth = if updated { 0.9375 } else { ((x + 3 * y + 7 * index) % 29 + 1) as f32 / 32.0 };
                            if dispatched { depth -= 0.0625; }
                            if cleared && write == MappedD32s8Write::Clear && (x, y) == (4, 5) { depth = 0.625; }
                            linear.extend_from_slice(&depth.to_le_bytes());
                        } else {
                            let base = if updated { 0xe9 } else { (x ^ (y * 17) ^ (index * 89)) as u8 };
                            linear.push(if cleared && write == MappedD32s8Write::Clear && (x, y) == (23, 8) { 0x63 }
                                else { base.wrapping_add(if dispatched { 6 } else { 0 }) });
                        }
                    }
                }
                let start = plane.offset as usize;
                plane.layout.tile(&mut tiled[start..][..plane.layout.size as usize], MIP, SLICE, &linear,
                    width * element, linear.len()).map_err(|error| anyhow::anyhow!("tile D32S8 plane {p}: {error:?}"))?;
            }
            Ok(tiled)
        };
        let mut expected = [image(0, false, false)?, image(1, false, false)?];
        for (index, bytes) in expected.iter().enumerate() {
            section.write(index * span as usize, bytes);
        }
        let output_at = 2 * span as usize;
        let result_sentinels = [0xA5, 0x5A];
        if indirect {
            section.write(output_at, &vec![0xCD; PAGE as usize]);
            for (i, seed) in result_sentinels.into_iter().enumerate() {
                section.write(output_at + (1 + i) * PAGE as usize, &vec![seed; PAGE as usize]);
            }
        }
        let depth_bytes = layout.planes[0].layout.size;
        let stencil_bytes = layout.planes[1].layout.size;
        let stencil_va = va + 4 * span;
        let depth_region = gpu_va::reserve_gpu_uav_buffer(va, if component_placed { depth_bytes } else { span })
            .context("D32S8 GPU VA reservation")?;
        let stencil_region = if component_placed {
            assert!(layout.planes[1].offset.is_multiple_of(PAGE));
            Some(gpu_va::reserve_gpu_uav_buffer(stencil_va, stencil_bytes).context("D32S8 stencil reservation")?)
        } else {
            None
        };
        let output_va = va + span;
        let _output = gpu_va::reserve_gpu_uav_buffer(output_va, PAGE).context("D32S8 Compute output")?;
        let result_va = output_va + PAGE;
        let _result = if indirect {
            Some(gpu_va::reserve_gpu_uav_buffer(result_va, PAGE).context("mapped D32S8 indirect result")?)
        } else {
            None
        };
        let null: This = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let (mut dev, mut copy, mut direct, mut fence, mut resource, mut heap, mut allocator, mut commands) =
            (null, null, null, null, null, null, null, null);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        let (mut compute, mut compute_alloc, mut compute_commands, mut output, mut gate, mut direct_probe) =
            (null, null, null, null, null, null);
        assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut compute), S_OK);
        assert_eq!(crate::list::create_allocator(dev, 2, &iid(ID3D12CommandAllocator::IID), &mut compute_alloc), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 2, compute_alloc, null, &iid(ID3D12GraphicsCommandList::IID),
            &mut compute_commands), S_OK);
        let output_desc = gpu_va::buffer_desc(PAGE);
        assert_eq!(crate::resource::create_at_address(dev, output_va, (&raw const output_desc).cast(), u32::MAX, null.cast(),
            &iid(ID3D12Resource::IID), &mut output), S_OK);
        for (kind, queue) in [(0, &mut direct), (3, &mut copy)] {
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], queue), S_OK);
        }
        for out in [&mut fence, &mut gate, &mut direct_probe] {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], out), S_OK);
        }
        let guest = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: desc.width.into(), Height: desc.height,
            DepthOrArraySize: 2, MipLevels: 4, Format: DXGI_FORMAT_R32G8X24_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x100 | desc.swizzle.0 as i32),
            Flags: D3D12_RESOURCE_FLAGS(flags as i32),
            ..Default::default()
        };
        if component_placed {
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: guest.Dimension, Alignment: guest.Alignment, Width: guest.Width, Height: guest.Height,
                DepthOrArraySize: guest.DepthOrArraySize, MipLevels: guest.MipLevels, Format: guest.Format,
                SampleDesc: guest.SampleDesc, Layout: guest.Layout, Flags: guest.Flags, ..Default::default()
            };
            let place = slot::<extern "system" fn(This, *const u64, *const crate::resource::ResourceDesc1, u32,
                *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(dev, 0x430);
            let unknown = D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..desc1 };
            assert_eq!(place(dev, [va, 0, stencil_va].as_ptr(), (&raw const unknown).cast(), 0,
                null.cast(), &iid(ID3D12Resource::IID), &mut resource), crate::object::E_NOTIMPL);
            assert!(resource.is_null());
            assert_eq!(place(dev, [va, 0, stencil_va + stencil_bytes].as_ptr(), (&raw const desc1).cast(), 0,
                null.cast(), &iid(ID3D12Resource::IID), &mut resource), E_INVALIDARG);
            assert!(resource.is_null());
            assert_eq!(place(dev, [va, 0, stencil_va].as_ptr(), (&raw const desc1).cast(), 0,
                null.cast(), &iid(ID3D12Resource::IID), &mut resource), S_OK);
            assert!(gpu_va::resolve(va, span).is_none(), "the depth reservation cannot contain the stencil plane");
        } else {
            assert_eq!(crate::resource::create_at_address(dev, va, (&raw const guest).cast(), 0, null.cast(),
                &iid(ID3D12Resource::IID), &mut resource), S_OK);
        }
        let (mut writer_alloc, mut writer) = (null, null);
        let writer_objects = if writable {
            assert_eq!(crate::list::create_allocator(dev, 2, &iid(ID3D12CommandAllocator::IID), &mut writer_alloc), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, 2, writer_alloc, null, &iid(ID3D12GraphicsCommandList::IID),
                &mut writer), S_OK);
            Some(record_mapped_d32s8_compute(dev, writer, resource, None, false, write == MappedD32s8Write::Clear)?)
        } else {
            None
        };
        let heap_desc = [3u32, 2, 0, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        assert_eq!(crate::list::create_allocator(dev, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 0, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
        for (index, (readonly, clear)) in [
            (D3D12_DSV_FLAG_READ_ONLY_DEPTH, D3D12_CLEAR_FLAG_STENCIL),
            (D3D12_DSV_FLAG_READ_ONLY_STENCIL, D3D12_CLEAR_FLAG_DEPTH),
        ].into_iter().enumerate() {
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Flags: readonly,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: MIP, FirstArraySlice: SLICE, ArraySize: 1 },
                },
            };
            let handle = crate::descriptor::heap(heap).handle(index as u32).unwrap();
            crate::descriptor::create_dsv(dev, resource, (&raw const dsv).cast(), handle);
            let rect = RECTS[1 - index];
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const [i32; 4])>(commands, 0x198)(
                commands, handle, clear.0 as u32, 0.9375, 0xe9, 1, &raw const rect);
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let top = FenceSyncParams { sync_flags: 0, control_flags: ALL_WAIT_ENGINES, base_address: 0, size_in_bytes: 0 };
        let sampler_objects = record_mapped_d32s8_compute(dev, compute_commands, resource, Some(output_va),
            indirect, false)?;
        let indirect_objects = indirect.then(|| record_mapped_depth_indirect(dev, output, result_va)).transpose()?;
        let mut expected_indirect = Vec::new();
        #[cfg(feature = "diagnostics")]
        // Run this ignored fixture in its own test process when arming the
        // production recorder. Its hooks and lifetime are device-wide.
        let record_replay = shader_writes
            && std::env::var_os("XORCIST_RECORD").is_some_and(|folder| !folder.is_empty());
        #[cfg(feature = "diagnostics")]
        ensure!(!indirect || record_replay, "set XORCIST_RECORD and XORCIST_RECORD_ALWAYS before creating the host");
        #[cfg(feature = "diagnostics")]
        if record_replay { crate::replay::record::begin_native_workload()?; }
        let output_range = PageRange { kind: 0, start: 2 * pages, count: 1 };
        let output_batch = PageBatch { destination: output_va, count: 1, ranges: &raw const output_range };
        assert_eq!(copy_page_mappings(copy, 1, &output_batch, section.address(0), section_pages, 0), S_OK);
        let oracle_key = match write {
            MappedD32s8Write::None => "XORCIST_XG_D32S8_ORACLE",
            MappedD32s8Write::Dispatch => "XORCIST_XG_D32S8_UAV_ORACLE",
            #[cfg(feature = "diagnostics")]
            MappedD32s8Write::Indirect => "XORCIST_XG_D32S8_UAV_ORACLE",
            MappedD32s8Write::Clear => "XORCIST_XG_D32S8_UAV_CLEAR_ORACLE",
        };
        let expected_oracle = std::env::var_os(oracle_key).map(std::fs::read).transpose()?;
        let await_guest = |target| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while crate::fence::completed(fence) < target && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            crate::fence::completed(fence) >= target
        };
        let handoff_before = gpu_va::DEPTH_HANDOFFS.load(std::sync::atomic::Ordering::Relaxed);
        let mirror_before = gpu_va::measurements::compute_snapshot()[5];
        for index in 0..2 {
            let first_page = index as u32 * pages;
            let range = PageRange { kind: 0, start: first_page,
                count: if component_placed { (depth_bytes / PAGE) as u32 } else { pages } };
            let batch = PageBatch { destination: va, count: 1, ranges: &raw const range };
            let mapped = 4 * index as u64 + 1;
            assert_eq!(copy_page_mappings(copy, 1, &batch, section.address(0), section_pages, 0), S_OK);
            if component_placed {
                let stencil = PageRange { kind: 0, start: first_page + (layout.planes[1].offset / PAGE) as u32,
                    count: (stencil_bytes / PAGE) as u32 };
                let batch = PageBatch { destination: stencil_va, count: 1, ranges: &raw const stencil };
                assert_eq!(copy_page_mappings(copy, 1, &batch, section.address(0), section_pages, 0), S_OK);
            }
            if indirect {
                let result = PageRange { kind: 0, start: 2 * pages + 1 + index as u32, count: 1 };
                let place = PageBatch { destination: result_va, count: 1, ranges: &raw const result };
                assert_eq!(copy_page_mappings(copy, 1, &place, section.address(0), section_pages, 0), S_OK);
            }
            assert_eq!(signal(copy, fence, mapped), S_OK);
            assert_eq!(wait_x(direct, fence, mapped, &top), S_OK);
            execute(direct, 1, &commands);
            assert_eq!(signal2_x(direct, fence, mapped + 1, null.cast(), null.cast()), S_OK);
            let parked = index as u64 + 1;
            assert_eq!(wait(direct, gate, parked), S_OK);
            assert_eq!(signal(direct, direct_probe, parked), S_OK);
            assert_eq!(wait_x(compute, fence, mapped + 1, &top), S_OK);
            if writable {
                execute(compute, 1, &writer);
                execute(compute, 1, &writer);
            }
            execute(compute, 1, &compute_commands);
            let completed_on = if let Some(indirect) = &indirect_objects {
                // The producer's legacy buffer access decays at the Execute
                // boundary. The consumer opens its enhanced scope after this wait.
                let drain = FenceSyncParams { sync_flags: CS_PARTIAL_FLUSH, ..Default::default() };
                assert_eq!(signal2_x(compute, indirect.ready, parked, &drain, null.cast()), S_OK);
                assert_eq!(wait_x(indirect.queue, indirect.ready, parked, &top), S_OK);
                execute(indirect.queue, 1, &indirect.list);
                indirect.queue
            } else {
                compute
            };
            assert_eq!(signal2_x(completed_on, fence, mapped + 2, null.cast(), null.cast()), S_OK);
            let compute_done = await_guest(mapped + 2);
            let direct_held = crate::fence::completed(direct_probe) < parked;
            assert_eq!(crate::fence::signal(gate, parked), S_OK);
            ensure!(compute_done && direct_held, "D32S8 sampling must complete while Direct remains parked");
            if let Some(stencil_region) = &stencil_region {
                let depth = depth_region.generation_at(0).context("depth component mapping")?;
                let stencil = stencil_region.generation_at(0).context("stencil component mapping")?;
                assert_ne!(depth.mapping, stencil.mapping, "each plane follows its own guest remap");
            }
            // SAFETY: the live CPU alias includes the output page and its Compute producer has published it.
            let sampled = unsafe { std::slice::from_raw_parts((alias + 2 * span) as *const u32, 4) };
            let difference = if shader_writes { 0.0625 } else { 0.0 };
            let added = if shader_writes { 6 } else { 0 };
            let stencil = (23u8 ^ (8 * 17) ^ (index as u8 * 89)).wrapping_add(added);
            let depth = ((4 + 3 * 5 + 7 * index) % 29 + 1) as f32 / 32.0 - difference;
            let (stencil, depth) = if write == MappedD32s8Write::Clear { (0x63, 0.625) } else { (stencil, depth) };
            let samples = [(0.9375f32 - difference).to_bits(), stencil.into(), depth.to_bits(), (0xe9 + added).into()];
            assert_eq!(sampled, samples);
            if indirect {
                let depth_step = (depth * 32.0) as u32;
                let token = (u32::from(stencil) << 16) | depth_step;
                let groups = 1 + (depth_step & 1);
                let count = 1 + u32::from(stencil & 1);
                let mut args = vec![0xCD; PAGE as usize];
                for (offset, words) in [(0, samples.as_slice()), (D32S8_ARGUMENT as usize,
                    &[token, groups, 1, 1, token | 0x80000000, groups, 1, 1, count][..])]
                {
                    for (dst, word) in args[offset..].chunks_exact_mut(4).zip(words) {
                        dst.copy_from_slice(&word.to_le_bytes());
                    }
                }
                let mut result = vec![result_sentinels[index]; PAGE as usize];
                for record in 0..count {
                    let value = token | (record << 31);
                    for group in 0..groups {
                        let offset = 4 * (record * 8 + group) as usize;
                        result[offset..offset + 4].copy_from_slice(&(value ^ group).to_le_bytes());
                    }
                }
                // SAFETY: the indirect consumer and its mirror have passed the guest fence.
                let observed_args = unsafe { std::slice::from_raw_parts((alias + 2 * span) as *const u8, PAGE as usize) };
                let result_at = alias + 2 * span + (1 + index as u64) * PAGE;
                // SAFETY: the two result pages belong to this ordinary XMem section.
                let observed_result = unsafe { std::slice::from_raw_parts(result_at as *const u8, PAGE as usize) };
                ensure!(observed_args == args, "flight {index}: sampled D32S8 argument page or padding differs");
                ensure!(observed_result == result, "flight {index}: depth-derived indirect output or padding differs");
                expected_indirect.push(blake3::hash(&result).to_hex().to_string());
            }
            expected[index] = image(index, true, false)?;
            for (image_index, bytes) in expected.iter().enumerate() {
                // SAFETY: the CPU alias remains live. The publishing fence has completed.
                let actual = unsafe { std::slice::from_raw_parts((alias as *const u8).add(image_index * span as usize), span as usize) };
                let first = actual.iter().zip(bytes).position(|(a, b)| a != b);
                ensure!(first.is_none(), "execution {index}, physical image {image_index}: first differing byte {first:?}");
                if image_index == index && let Some(oracle) = &expected_oracle {
                    let start = index * span as usize;
                    ensure!(oracle.get(start..start + span as usize) == Some(actual), "physical image {index} differs from XG_XS");
                }
            }
            if writable {
                assert_eq!(wait_x(direct, fence, mapped + 2, &top), S_OK);
                execute(direct, 1, &commands);
                assert_eq!(signal2_x(direct, fence, mapped + 3, null.cast(), null.cast()), S_OK);
                ensure!(await_guest(mapped + 3), "Direct DSV did not finish consuming the Compute writes");
                expected[index] = image(index, true, true)?;
                // SAFETY: the CPU alias remains live and the second DSV pass has published the data.
                let actual = unsafe { std::slice::from_raw_parts((alias as *const u8).add(index * span as usize), span as usize) };
                let first = actual.iter().zip(&expected[index]).position(|(a, b)| a != b);
                ensure!(first.is_none(), "Direct did not preserve the neighbouring UAV writes in image {index}: {first:?}");
            }
        }
        if writable {
            let handoffs = gpu_va::DEPTH_HANDOFFS.load(std::sync::atomic::Ordering::Relaxed) - handoff_before;
            let mirrored = gpu_va::measurements::compute_snapshot()[5] - mirror_before;
            eprintln!("Compute planned {mirrored} bytes of RAM writeback, including the sample output; {handoffs} Direct depth handoffs");
            eprintln!("Repeated D32S8 UAV updates finished while Direct was parked; checked {} physical bytes", 2 * span);
        } else {
            eprintln!("Repeated D32S8 plane clears and native Compute SRVs after BatchX; checked {} physical bytes", 2 * span);
        }
        if component_placed {
            eprintln!("Gen9 CreateComponentPlacedResourceX2 used separately reserved and remapped depth and stencil GPU VAs");
        }
        #[cfg(feature = "diagnostics")]
        if record_replay {
            let archive = crate::replay::record::finish_native_workload()?;
            let report = crate::replay::native::replay(&archive, true)?;
            // These are synthetic data patterns from both remaps, including
            // padding, intermediate mirrors, and the sample output. Player
            // also verifies the digest each live mirror supplied to Recorder.
            let mut expected = [
                "e7680fea682734bac35ccea098df1e06a27edda52c0ab1c513bf60b9cafb7212",
                "4bd1d5a0ea442807d5c7d9fc89e544b248802548ee714ae5b7ae2904a80c61b0",
                "e90f4ca22bd8bc633f65794a8b362c16fccbbf0aceb5fae5d8e64794f2d6bcd3",
                "e489ff7f34a945b36ead8de6fe54d0c7917d4914a3d0464bd5e199a23bcd9132",
                "5719f6c0f9208e868130a667e006e0b6dccd2e1fd26d6920c32e8b686bdf7fc3",
                "da89a7908a1f5823f8a64a6a34276fbd2be8fdf428ef04ddf27a9a08df3d77dd",
                "a5bb7e39c46f0ee466b0e94268f8359894ee22c51b27ec6c1485f57af42e6367",
                "76480c388d6235b25961274e8fb79e9e551930e7927a1fcf2b2474e37b4c93ca",
                "ccacd508e89b757867395fee2160f69f8bcfc91fb985f9566143e677d2161f5e",
                "724409287875331ad48ab07f13d2dafb51321af0a1d99faee441bd16cc0a9e6f",
            ];
            if indirect {
                for expected in &expected_indirect {
                    ensure!(report.readbacks.iter().any(|(_, hash)| hash == expected), "missing byte-exact indirect mirror");
                }
                ensure!(report.queues >= 4, "indirect capture lost an independent queue");
                eprintln!("Mapped D32S8 drove indirect counts 2/1 and groups 1/2 across two XMem remaps; 131072 result bytes matched live and replay; {} queues, {} batches",
                    report.queues, report.batches);
                crate::replay::native::verify_indirect_producer_wait(&archive)?;
            } else {
                expected.sort_unstable();
                let mut actual: Vec<_> = report.readbacks.iter().map(|(_, hash)| hash.as_str()).collect();
                actual.sort_unstable();
                assert_eq!(actual, expected);
                ensure!(report.queues >= 3, "D32S8 capture lost a native queue");
                eprintln!("D32S8 replay matched {} live mirror hashes on {} queues and {} batches",
                    report.readbacks.len(), report.queues, report.batches);
            }
        }
        if let Some(indirect) = indirect_objects {
            for object in [indirect.list, indirect.queue, indirect.ready].into_iter().chain(indirect.held) {
                crate::object::release(object);
            }
        }
        for obj in writer_objects.into_iter().flatten().chain([writer, writer_alloc].into_iter().filter(|obj| !obj.is_null()))
            .chain(sampler_objects).chain([compute_commands, compute_alloc, output,
            commands, allocator, heap, resource, fence, gate, direct_probe, direct, copy, compute, dev]) {
            crate::object::release(obj);
        }
        Ok(())
    }

    #[cfg(windows)]
    const D32S8_ARGUMENT: u64 = 0x100;
    #[cfg(windows)]
    const D32S8_COUNT: u64 = D32S8_ARGUMENT + 32;

    #[cfg(windows)]
    struct MappedDepthIndirect {
        queue: This,
        ready: This,
        list: This,
        held: [This; 5],
    }

    #[cfg(windows)]
    fn record_mapped_depth_indirect(dev: This, arguments: This, result_va: u64) -> anyhow::Result<MappedDepthIndirect> {
        use anyhow::Context;
        use crate::object::slot;
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;

        let host = crate::host::host().context("mapped depth indirect host")?;
        let shader = crate::hlsl::dxc_compile_for("mapped depth indirect consumer", r#"
cbuffer Params : register(b0) { uint token; }
RWByteAddressBuffer output : register(u0);
[RootSignature("UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main(uint id : SV_DispatchThreadID) {
    output.Store(4 * ((token >> 31) * 8 + id), token ^ id);
}
"#, "main", "cs_6_0")?;
        // SAFETY: the live shader and root signature cover PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let mut signature_root = std::ptr::null();
        assert_eq!(crate::root::create(dev, 0, shader.as_ptr(), shader.len(),
            &crate::root::ROOT_SIGNATURE_IIDS[0], &mut signature_root), S_OK);
        let pipeline = crate::pipeline::compute_indirect_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "D32S8-derived indirect dispatch".into(), state: String::new(),
        }, shader, 1, vec![xorcist_shader::emit::UserData {
            index: 0, dword: 0, slot: 1, root: xorcist_shader::RootType::Constants,
        }]);
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let null = std::ptr::null();
        let (mut signature, mut queue, mut ready, mut allocator, mut list, mut result) =
            (null, null, null, null, null, null);
        #[repr(C)]
        struct SignatureDesc { stride: u32, count: u32, arguments: *const [u32; 4], nodes: u32 }
        let records = [[5, 1, 0, 1], [2, 0, 0, 0]];
        let desc = SignatureDesc { stride: 16, count: 2, arguments: records.as_ptr(), nodes: 0 };
        let make_signature = slot::<extern "system" fn(This, *const SignatureDesc, This, *const Iid, *mut This) -> HRESULT>(dev, 0x148);
        assert_eq!(make_signature(dev, &desc, signature_root, &iid(ID3D12CommandSignature::IID), &mut signature), S_OK);
        assert_eq!(create(dev, &QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut ready), S_OK);
        assert_eq!(crate::list::create_allocator(dev, 2, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(dev, 0, 2, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut list), S_OK);
        let desc = crate::gpu_va::buffer_desc(PAGE);
        assert_eq!(crate::resource::create_at_address(dev, result_va, (&raw const desc).cast(), u32::MAX, null.cast(),
            &iid(ID3D12Resource::IID), &mut result), S_OK);
        slot::<extern "system" fn(This, This)>(list, 0x108)(list, signature_root);
        slot::<extern "system" fn(This, This)>(list, 0xc8)(list, pipeline);
        slot::<extern "system" fn(This, u32, u64)>(list, 0x168)(list, 0, result_va);
        slot::<extern "system" fn(This, This, u32, This, u64, This, u64)>(list, 0x1e8)(
            list, signature, 2, arguments, D32S8_ARGUMENT, arguments, D32S8_COUNT);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        Ok(MappedDepthIndirect { queue, ready, list, held: [allocator, pipeline, signature_root, signature, result] })
    }

    #[cfg(windows)]
    fn record_mapped_d32s8_compute(
        dev: This, commands: This, resource: This, output: Option<u64>, emit_indirect_args: bool, clear: bool,
    ) -> anyhow::Result<[This; 3]> {
        use anyhow::{Context, ensure};
        use crate::object::slot;
        use xorcist_shader::ResourceType::{Srv, Uav};
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        ensure!(crate::list::native_compute(2) && crate::asked_for!("XORCIST_ROOT_SRV_DIRECT"),
            "requires XORCIST_NATIVE_COMPUTE=1 and XORCIST_ROOT_SRV_DIRECT=1");
        let host = crate::host::host().context("D32S8 Compute host")?;
        let table = if output.is_some() { "SRV(t0, numDescriptors=2)" } else { "UAV(u1, numDescriptors=2)" };
        let guest = crate::hlsl::dxc_compile_for("mapped D32S8 guest root", &format!(r#"
[RootSignature("UAV(u0), DescriptorTable({table})")]
[numthreads(1,1,1)]
void main() {{}}
"#), "main", "cs_6_0")?;
        let source = if output.is_some() { r#"
cbuffer B : register(b0) { uint tableOffset; }
RWByteAddressBuffer output : register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    Texture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
    Texture2DArray<uint2> stencil = ResourceDescriptorHeap[tableOffset / 32 + 1];
    uint4 sampled = uint4(asuint(depth.Load(int4(23,8,0,0))), stencil.Load(int4(23,8,0,0)).y,
        asuint(depth.Load(int4(4,5,0,0))), stencil.Load(int4(4,5,0,0)).y);
    output.Store4(0, sampled);
    // ARGUMENT_RECORDS
}
"# } else { r#"
cbuffer B : register(b0) { uint tableOffset; }
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")]
[numthreads(2,1,1)]
void main(uint id : SV_DispatchThreadID) {
    RWTexture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
    RWTexture2DArray<uint> stencil = ResourceDescriptorHeap[tableOffset / 32 + 1];
    uint3 at = id == 0 ? uint3(23,8,0) : uint3(4,5,0);
    depth[at] -= 0.03125;
    stencil[at] = (stencil[at] + 3) & 255;
}
"# };
        let indirect_source;
        let source = if emit_indirect_args {
            indirect_source = source.replace("// ARGUMENT_RECORDS", &format!(r#"
    uint depthStep = (uint)(asfloat(sampled.z) * 32.0);
    uint token = (sampled.y << 16) | depthStep;
    uint groups = 1 + (depthStep & 1);
    output.Store4({D32S8_ARGUMENT}, uint4(token, groups, 1, 1));
    output.Store4({D32S8_ARGUMENT} + 16, uint4(token | 0x80000000u, groups, 1, 1));
    output.Store({D32S8_COUNT}, 1 + (sampled.y & 1));
"#));
            &indirect_source
        } else {
            source
        };
        let shader = crate::hlsl::dxc_compile_for("mapped D32S8 Compute", source, "main", "cs_6_6")?;
        // SAFETY: the shader and signature stay live through PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let kind = if output.is_some() { Srv } else { Uav };
        let pipeline = crate::pipeline::compute_tables_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped depth and stencil sampling".into(), state: String::new(),
        }, shader, &[(kind, 0), (kind, 1)], output.is_some());
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let (mut signature, mut heap) = (std::ptr::null(), std::ptr::null());
        let create = slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(dev, 0x80);
        assert_eq!(create(dev, 0, guest.as_ptr(), guest.len(), &iid(ID3D12RootSignature::IID), &mut signature), S_OK);
        let heap_desc = [0u32, 2, 1, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut heap), S_OK);
        let mut clear_heap = std::ptr::null();
        if clear {
            let cpu_desc = [0u32, 2, 0, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(dev, cpu_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut clear_heap), S_OK);
        }
        for (index, format) in [DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT].into_iter().enumerate() {
            let handle = crate::descriptor::heap(heap).handle(index as u32).unwrap();
            if output.is_none() {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                            MipSlice: 1, FirstArraySlice: 1, ArraySize: 1, PlaneSlice: index as u32,
                        },
                    },
                };
                crate::descriptor::create_uav(dev, resource, std::ptr::null(), (&raw const desc).cast(), handle);
                if clear {
                    let cpu = crate::descriptor::heap(clear_heap).handle(index as u32).unwrap();
                    crate::descriptor::create_uav(dev, resource, std::ptr::null(), (&raw const desc).cast(), cpu);
                }
                continue;
            }
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 1, MipLevels: 1, FirstArraySlice: 1, ArraySize: 1, PlaneSlice: index as u32, ResourceMinLODClamp: 0.0,
                    },
                },
            };
            crate::descriptor::create_srv(dev, resource, (&raw const desc).cast(), handle);
        }
        slot::<extern "system" fn(This, This)>(commands, 0x108)(commands, signature);
        slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
        slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &heap);
        slot::<extern "system" fn(This, u32, u64)>(commands, 0x118)(commands, 1, crate::descriptor::heap(heap).start);
        if let Some(output) = output {
            slot::<extern "system" fn(This, u32, u64)>(commands, 0x168)(commands, 0, output);
        }
        if clear {
            let depth = [0.625f32, 0.0, 0.0, 0.0];
            let stencil = [0x63u32, 0, 0, 0];
            let handle = |heap, index| crate::descriptor::heap(heap).handle(index).unwrap();
            slot::<extern "system" fn(This, u64, u64, This, *const [f32; 4], u32, *const [i32; 4])>(commands, 0x1b0)(
                commands, handle(heap, 0), handle(clear_heap, 0), resource, &depth, 1, &[4, 5, 5, 6]);
            slot::<extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const [i32; 4])>(commands, 0x1a8)(
                commands, handle(heap, 1), handle(clear_heap, 1), resource, &stencil, 1, &[23, 8, 24, 9]);
            crate::object::release(clear_heap);
        } else {
            slot::<extern "system" fn(This, u32, u32, u32)>(commands, 0x70)(commands, 1, 1, 1);
        }
        if output.is_none() {
            let entry = crate::list::Barrier::named_uav(resource);
            let barrier = slot::<extern "system" fn(This, u32, *const crate::list::Barrier, u32, *mut std::ffi::c_void)>(
                commands, 0x460,
            );
            barrier(commands, 1, &entry, 0, std::ptr::null_mut());
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let (_, access) = crate::list::host_list(commands).context("D32S8 Compute recording")?.compute_packet()?;
        let access = access.context("D32S8 Compute access plan")?;
        let planes = crate::resource::mapped_texture_planes(resource).unwrap();
        if output.is_none() {
            assert_eq!(access.ordering.len(), planes.len());
            assert!(access.ordering.iter().zip(planes.iter()).all(|(ordered, plane)| ordered.same_range(&plane.source)),
                "the named UAV barrier must retain the exact ranges of both physical planes");
        }
        let reads = access.reads.iter().filter(|read| planes.iter().any(|plane|
            std::sync::Arc::ptr_eq(&read.target, &plane.source.target)))
            .collect::<Vec<_>>();
        let in_plane = |target: &std::sync::Arc<crate::gpu_va::Region>, offset, bytes, plane: &crate::resource::MappedTexturePlane| {
            std::sync::Arc::ptr_eq(target, &plane.source.target) && offset >= plane.source.offset
                && offset + bytes <= plane.source.offset + plane.source.bytes
        };
        let [depth, stencil] = reads.as_slice() else { anyhow::bail!("expected one read from each physical component") };
        assert!(in_plane(&depth.target, depth.offset, depth.bytes, &planes[0]));
        assert!(in_plane(&stencil.target, stencil.offset, stencil.bytes, &planes[1]));
        if output.is_none() {
            assert!(access.depth_writes.is_empty(), "mapped writes must use the ledger instead of a Direct handoff");
            let [depth, stencil] = access.writes.as_slice() else { anyhow::bail!("expected exactly two physical writes") };
            assert!(in_plane(&depth.target, depth.offset, depth.bytes, &planes[0]));
            assert!(in_plane(&stencil.target, stencil.offset, stencil.bytes, &planes[1]));
        }
        Ok([signature, pipeline, heap])
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires native D3D12 Copy/Direct, ordinary XMem and DXC"]
    fn mapped_colour_render_targets_clear_and_draw_after_remap() -> anyhow::Result<()> {
        const OVERLAP: &str = "XORCIST_TEST_PACKED_RTV_OVERLAP_CHILD";
        if std::env::var_os(OVERLAP).is_some() {
            run_mapped_colour_targets(true, true)?;
            anyhow::bail!("Direct accepted overlapping packed RTVs");
        }
        run_mapped_colour_targets(false, false)?;
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "queue::tests::mapped_colour_render_targets_clear_and_draw_after_remap", "--ignored", "--nocapture"])
            .env(OVERLAP, "1").output()?;
        anyhow::ensure!(!output.status.success() && String::from_utf8_lossy(&output.stderr)
            .contains("mapped graphics: attachment and resource accesses overlap in physical memory"),
            "unexpected packed RTV overlap outcome: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        run_mapped_colour_targets(true, false)
    }

    #[cfg(windows)]
    fn run_mapped_colour_targets(packed: bool, overlapping: bool) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, list::CopyLocation, object::slot, resource::PlacedFootprint};
        use xorcist_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let va: u64 = 0xb9_1800_0000 + u64::from(packed) * 0x20_0000;
        let (width, height, levels) = if packed { (256u32, 128u32, 4) } else { (47u32, 29u32, 1) };
        let mips = if packed { [2, if overlapping { 2 } else { 3 }] } else { [0, 0] };
        let widths = mips.map(|mip| width >> mip);
        let heights = mips.map(|mip| height >> mip);
        let rows = widths.map(|width| width as usize * 4);
        let bytes = [rows[0] * heights[0] as usize, rows[1] * heights[1] as usize];
        const FLAGS: u32 = 0x0010_0001; // Gen9 DENY_COLOR_COMPRESSION_DATA | ALLOW_RENDER_TARGET.
        const CLEAR: [i32; 4] = [2, 3, 11, 8];
        const DRAW: [[i32; 4]; 2] = [[13, 5, 21, 10], [17, 12, 24, 16]];
        const CLEAR_COLORS: [[f32; 4]; 2] = [[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]];
        const CLEAR_BYTES: [[u8; 4]; 2] = [[0, 255, 0, 255], [255, 255, 0, 255]];
        const DRAW_BYTES: [[u8; 4]; 2] = [[255, 0, 0, 255], [0, 0, 255, 255]];
        const VS: &str = r#"
[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
float4 main(uint v : SV_VertexID) : SV_Position {
    float2 uv = float2((v << 1) & 2, v & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0.0, 1.0);
}
"#;
        const PS: &str = r#"
struct Outputs { float4 left : SV_Target0; float4 right : SV_Target1; };
Outputs main() {
    Outputs o;
    o.left = float4(1, 0, 0, 1);
    o.right = float4(0, 0, 1, 1);
    return o;
}
"#;
        let host = crate::host::host().context("mapped color hardware adapter")?;
        let _ = host.log_messages();
        if packed && !overlapping {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
            // SAFETY: the live device writes the requested feature structure.
            unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, (&raw mut options).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>() as u32)?; }
            ensure!(options.MismatchingOutputDimensionsSupported.as_bool(), "requires mixed RTV dimensions");
        }
        let swizzles = [Swizzle::SW_64KB_R_X, if packed { Swizzle::SW_64KB_R_X } else { Swizzle::SW_64KB_S_X }];
        let mut layouts = Vec::new();
        for swizzle in swizzles {
            let mut plane = Texture::resource(&TextureDesc {
                dimension: Dimension::Tex2d, width, height, depth_or_array: 1, mips: levels,
                format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, samples: 1, swizzle,
            }, FLAGS, crate::console::current().pipes())
                .map_err(|why| anyhow::anyhow!("mapped color layout: {why:?}"))?.planes.remove(0);
            plane.layout.configure_xor(crate::console::current().pipes());
            layouts.push(plane.layout);
        }
        let extent = layouts[0].size;
        assert_eq!(extent, layouts[1].size);
        if packed {
            assert_eq!(crate::gpudetile::mapped_mip_span(&layouts[0], mips[0], 0), Some(0..PAGE));
            assert_eq!(crate::gpudetile::mapped_mip_span(&layouts[1], mips[1], 0), Some(0..PAGE));
        } else {
            assert_eq!(extent, PAGE);
        }
        let mut section = gpu_va::OrdinarySectionFixture::new(4);
        let alias = section.alias_address();
        let mut physical = vec![vec![0xab; extent as usize]; 4];
        let tile = |format: usize, backing: &mut [u8], pixels: &[u8]| {
            layouts[format].tile(backing, mips[format], 0, pixels, rows[format], bytes[format])
                .map_err(|why| anyhow::anyhow!("mapped color tile: {why:?}"))
        };
        for (page, backing) in physical.iter_mut().enumerate() {
            let views = if packed { 0..2 } else { page % 2..page % 2 + 1 };
            for idx in views {
                let seed = (0..bytes[idx]).map(|at|
                    (at.wrapping_mul(13) ^ (at >> 7) ^ (page * 47)) as u8).collect::<Vec<_>>();
                tile(idx, backing, &seed)?;
            }
            section.write(page * PAGE as usize, &backing[..PAGE as usize]);
        }
        let vas = [va, va + extent];
        let _reserved = vas.map(|address| gpu_va::reserve_gpu_uav_buffer(address, extent)
            .expect("mapped color UAV-capable reservation"));
        let null: This = std::ptr::null();
        let iid = |id: windows::core::GUID| guid(id.data1, id.data2, id.data3, id.data4);
        let (mut device, mut fence) = (null, null);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut device), S_OK);
        assert_eq!(crate::fence::create(device, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        let [direct, copy] = [0, 3].map(|kind| {
            let mut queue = null;
            assert_eq!(create(device, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
            queue
        });
        let make_list = || {
            let (mut allocator, mut commands) = (null, null);
            assert_eq!(crate::list::create_allocator(device, 0, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(device, 0, 0, allocator, null, &iid(ID3D12GraphicsCommandList::IID), &mut commands), S_OK);
            (allocator, commands)
        };
        let [a, b] = [0, 1].map(|idx| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width.into(), Height: height, DepthOrArraySize: 1,
                MipLevels: levels as u16, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x100 | swizzles[idx].0 as i32), Flags: D3D12_RESOURCE_FLAGS(FLAGS as i32),
                ..Default::default()
            };
            let mut texture = null;
            let create = slot::<extern "system" fn(This, u64, *const crate::resource::ResourceDesc, u32,
                *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(device, 0x428);
            if idx == 0 {
                let compressed = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..desc };
                assert_eq!(create(device, vas[idx], (&raw const compressed).cast(), 0, null.cast(),
                    &iid(ID3D12Resource::IID), &mut texture), crate::object::E_NOTIMPL);
                assert!(texture.is_null(), "mapped color with possible metadata must have no host representation");
                assert_eq!(create(device, vas[idx], (&raw const desc).cast(), 0, null.cast(),
                    &iid(ID3D12Resource::IID), &mut texture), S_OK);
            } else {
                let desc1 = D3D12_RESOURCE_DESC1 {
                    Dimension: desc.Dimension, Width: desc.Width, Height: desc.Height, DepthOrArraySize: desc.DepthOrArraySize,
                    MipLevels: desc.MipLevels, Format: desc.Format, SampleDesc: desc.SampleDesc, Layout: desc.Layout,
                    Flags: desc.Flags, ..Default::default()
                };
                let create = slot::<extern "system" fn(This, *const u64, *const crate::resource::ResourceDesc1, u32,
                    *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(device, 0x430);
                let compressed = D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..desc1 };
                assert_eq!(create(device, [vas[idx], 0, 0].as_ptr(), (&raw const compressed).cast(), 0, null.cast(),
                    &iid(ID3D12Resource::IID), &mut texture), crate::object::E_NOTIMPL);
                assert!(texture.is_null());
                assert_eq!(create(device, [vas[idx] + extent, 0, 0].as_ptr(), (&raw const desc1).cast(), 0, null.cast(),
                    &iid(ID3D12Resource::IID), &mut texture), E_INVALIDARG);
                assert!(texture.is_null(), "component placement cannot fall back to an unregistered CPU address");
                assert_eq!(create(device, [vas[idx], 0, 0].as_ptr(), (&raw const desc1).cast(), 0, null.cast(),
                    &iid(ID3D12Resource::IID), &mut texture), S_OK);
            }
            texture
        });
        let textures = [a, b];
        let mut heap = null;
        let heap_desc = [2u32, 2, 0, 0, 0, 0, 0, 0];
        let heap_iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(device, heap_desc.as_ptr().cast(), &heap_iid, &mut heap), S_OK);
        let handles = [0, 1].map(|idx| crate::descriptor::heap(heap).start + u64::from(crate::descriptor::increment_size(device, 2)) * idx);
        for (idx, (resource, handle)) in textures.into_iter().zip(handles).enumerate() {
            let desc = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_RTV { MipSlice: mips[idx], PlaneSlice: 0 },
                },
            };
            crate::descriptor::create_rtv(device, resource, (&raw const desc).cast(), handle);
        }
        let vs = crate::hlsl::dxc_compile_for("mapped color vertex", VS, "main", "vs_6_0")?;
        let ps = crate::hlsl::dxc_compile_for("mapped color dual pixel", PS, "main", "ps_6_0")?;
        // SAFETY: shader bytecode and the root remain live while the device creates the graphics PSO.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &vs)?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(), ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 2, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[..2].fill(DXGI_FORMAT_R8G8B8A8_UNORM);
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 15;
            let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&desc)?;
            (root, pso)
        };
        let pipeline = crate::pipeline::graphics_fixture(crate::pipeline::host::HostPipeline {
            compute: false, mesh: false, uses_depth_stencil: true, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped dual colour graphics fixture".into(), state: String::new(),
        });
        let (allocator, commands) = make_list();
        let clear = slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4])>(commands, 0x1a0);
        for (handle, color) in handles.into_iter().zip(CLEAR_COLORS) {
            clear(commands, handle, &color, 1, &CLEAR);
        }
        let viewport = D3D12_VIEWPORT { Width: widths[1] as f32, Height: heights[1] as f32, MaxDepth: 1.0, ..Default::default() };
        slot::<extern "system" fn(This, u32)>(commands, 0xa0)(commands, 4);
        slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
        slot::<extern "system" fn(This, u32, *const D3D12_VIEWPORT)>(commands, 0xa8)(commands, 1, &viewport);
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(commands, 0x190)(commands, 2, handles.as_ptr(), 0, null.cast());
        for scissor in DRAW {
            slot::<extern "system" fn(This, u32, *const [i32; 4])>(commands, 0xb0)(commands, 1, &scissor);
            slot::<extern "system" fn(This, u32, u32, u32, u32)>(commands, 0x60)(commands, 3, 1, 0, 0);
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);

        let (reader_allocator, reader) = make_list();
        let mut readback = null;
        let properties = [1u32, 0, 0, 0, 0];
        let buffer_desc = gpu_va::buffer_desc((bytes[0] + bytes[1]) as u64);
        assert_eq!(crate::resource::create_committed(device, properties.as_ptr().cast(), 0, (&raw const buffer_desc).cast(),
            0, null.cast(), &iid(ID3D12Resource::IID), &mut readback), S_OK);
        let (cpu, _) = crate::resource::buffer_bytes(readback).context("guest color readback")?;
        let texture_copy = slot::<extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6])>(reader, 0x80);
        for (index, resource) in textures.into_iter().enumerate() {
            let from = CopyLocation::test_subresource(resource, mips[index]);
            let to = CopyLocation::test_footprint(readback, PlacedFootprint::from_words([
                (index * bytes[0]) as u64, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u64 | u64::from(widths[index]) << 32,
                u64::from(heights[index]) | 1 << 32, rows[index] as u64,
            ]));
            texture_copy(reader, &to, 0, 0, 0, &from, null.cast());
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(reader, 0x48)(reader), S_OK);

        let flights = if packed { [[0, 0], [2, 2], [1, 1]] } else { [[0, 1], [2, 3], [1, 0]] };
        for (turn, pages) in flights.into_iter().enumerate() {
            let ranges = pages.map(|page| PageRange { kind: 0, start: page as u32, count: 1 });
            let mappings = [0, 1].map(|index| PageBatch { destination: vas[index], count: 1, ranges: &ranges[index] });
            assert_eq!(copy_page_mappings(copy, 2, mappings.as_ptr(), section.address(0), 4, 0), S_OK);
            let remapped = turn as u64 * 2 + 1;
            assert_eq!(signal(copy, fence, remapped), S_OK);
            assert_eq!(wait(direct, fence, remapped), S_OK);
            execute(direct, 1, &commands);
            execute(direct, 1, &reader);
            assert_eq!(signal(direct, fence, remapped + 1), S_OK);
            let started = std::time::Instant::now();
            while crate::fence::completed(fence) <= remapped {
                ensure!(started.elapsed().as_secs() < 5, "mapped graphics texture draw and copy did not retire");
                std::thread::yield_now();
            }
            for (idx, page) in pages.into_iter().enumerate() {
                let mut expected = vec![0; bytes[idx]];
                layouts[idx].detile(&physical[page], mips[idx], 0, &mut expected, rows[idx], bytes[idx])
                    .map_err(|why| anyhow::anyhow!("mapped color alias interpretation: {why:?}"))?;
                if turn == 2 && !packed {
                    let mut old_view = vec![0; bytes[idx]];
                    layouts[1 - idx].detile(&physical[page], 0, 0, &mut old_view, rows[idx], bytes[idx])
                        .map_err(|why| anyhow::anyhow!("previous mapped color view: {why:?}"))?;
                    assert_ne!(expected, old_view, "swapped aliases must reinterpret the physical bytes");
                }
                for (rect, color) in [(CLEAR, CLEAR_BYTES[idx]), (DRAW[0], DRAW_BYTES[idx]), (DRAW[1], DRAW_BYTES[idx])] {
                    for y in rect[1]..rect[3] {
                        for x in rect[0]..rect[2] {
                            let at = y as usize * rows[idx] + x as usize * 4;
                            expected[at..at + 4].copy_from_slice(&color);
                        }
                    }
                }
                tile(idx, &mut physical[page], &expected)?;
                // SAFETY: Direct signal covers the guest readback and the split-backing mirror.
                let actual = unsafe { std::slice::from_raw_parts(cpu.add(idx * bytes[0]), bytes[idx]) };
                assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None, "RTV guest readback {page}");
            }
            for (page, expected) in physical.iter().enumerate() {
                // SAFETY: this live alias covers the physical section and the preceding fence has retired the writes.
                let actual = unsafe { std::slice::from_raw_parts((alias as usize + page * PAGE as usize) as *const u8, PAGE as usize) };
                assert_eq!(actual.iter().zip(&expected[..PAGE as usize]).position(|(a, b)| a != b), None, "RTV physical alias or padding {page}");
            }
        }
        ensure!(host.log_messages().is_none(), "mapped dual RTV path reported D3D12 debug-layer errors");
        if packed {
            // Offline Gen9 XG_XS Series X, including the unmodified page.
            let oracle = [0x5de5_0150_c646_d8a2, 0x899d_fdc4_fd88_3e4a, 0x86df_6a98_ade1_246a, 0xc244_0c99_ec3b_de25];
            for (page, expected) in oracle.into_iter().enumerate() {
                // SAFETY: the retained CPU alias spans all pages and all writers retired.
                let actual = unsafe { std::slice::from_raw_parts((alias as usize + page * PAGE as usize) as *const u8, PAGE as usize) };
                let digest = actual.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3));
                assert_eq!(digest, expected, "XG_XS packed RTV physical page {page}");
            }
        }
        for object in [reader, reader_allocator, commands, allocator, pipeline, readback, heap, a, b, copy, direct, fence, device] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        gpu_va::unregister_sparse_range(va as usize, (va + 2 * extent) as usize);
        if packed {
            eprintln!("Direct RTVs wrote disjoint packed mips after repeated remap; 256 KiB physical bytes matched Gen9 XG_XS and both RTVs read back");
        } else {
            eprintln!("X1 and component X2 RTV Clear/Draw after BatchX preserved texels and padding on four physical pages, including swapped aliases");
        }
        Ok(())
    }

    #[cfg(windows)]
    fn mapped_depth_writer(commands: This, device: This, resource: This, mip: u32) -> anyhow::Result<[This; 3]> {
        use anyhow::Context;
        use crate::object::slot;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        let host = crate::host::host().context("mapped depth device")?;
        let source = r#"
cbuffer B : register(b0) { uint tableOffset; }
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    RWTexture2DArray<float> depth = ResourceDescriptorHeap[tableOffset / 32];
    if ((id.x & 1u) == 0u) depth[uint3(id.xy + uint2(4,3),0)] += 0.015625;
}
"#;
        let shader = crate::hlsl::dxc_compile_for("mapped D32 UAV read-modify-write", source, "main", "cs_6_6")?;
        // SAFETY: the live shader blob and root signature outlive PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let pipeline = crate::pipeline::compute_twin_fixture(crate::pipeline::host::HostPipeline {
            compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped depth native Compute fixture".into(), state: String::new(),
        }, shader);
        let heap_iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut heap = std::ptr::null();
        let heap_desc = [0u32, 1, 1, 0, 0, 0, 0, 0];
        assert_eq!(crate::descriptor::create_heap(device, heap_desc.as_ptr().cast(), &heap_iid, &mut heap), S_OK);
        let handle = crate::descriptor::heap(heap).start;
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: 1, ArraySize: 1, PlaneSlice: 0 },
            },
        };
        crate::descriptor::create_uav(device, resource, std::ptr::null(), (&raw const uav).cast(), handle);
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV, NumDescriptors: 1,
            BaseShaderRegister: 1, Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, ..Default::default()
        };
        let params = [
            D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, ..Default::default() },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1, pDescriptorRanges: &range,
                } },
                ..Default::default()
            },
        ];
        let layout = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default()
            } },
        };
        let mut signature = std::ptr::null();
        let root_iid = guid(0xc54a6b66, 0x72df, 0x4ee8, [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14]);
        // SAFETY: the arrays backing the descriptor stay live through serialization and creation.
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&layout, &mut blob, None)
                .context("serialize mapped D32 UAV guest signature")?;
            let blob = blob.context("mapped D32 UAV guest signature blob")?;
            let create = slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(device, 0x80);
            assert_eq!(create(device, 0, blob.GetBufferPointer().cast(), blob.GetBufferSize(), &root_iid, &mut signature), S_OK);
        }
        slot::<extern "system" fn(This, This)>(commands, 0x108)(commands, signature);
        slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
        slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &heap);
        slot::<extern "system" fn(This, u32, u64)>(commands, 0x118)(commands, 1, handle);
        slot::<extern "system" fn(This, u32, u32, u32)>(commands, 0x70)(commands, 1, 1, 1);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        let (_, plan) = crate::list::host_list(commands).context("guest mapped D32 Compute list")?.compute_packet()?;
        let plan = plan.context("mapped depth UAV access plan")?;
        assert!(plan.depth_writes.is_empty(), "mapped depth UAV uses the physical ledger instead of a Direct DSV handoff");
        assert_eq!(plan.writes.len(), 1);
        Ok([signature, pipeline, heap])
    }

    #[cfg(windows)]
    fn record_mapped_depth_draws(
        commands: This, handle: u64, extent: [u32; 2], rect: [i32; 4], transition: Option<This>,
    ) -> anyhow::Result<()> {
        use anyhow::Context;
        use crate::object::slot;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
        let host = crate::host::host().context("mapped depth device")?;
        let source = r#"
[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
float4 main(uint v : SV_VertexID) : SV_Position {
    float2 uv = float2((v << 1) & 2, v & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), DEPTH_VALUE, 1);
}
"#;
        let make_pipeline = |depth: &str| -> anyhow::Result<This> {
            let source = source.replace("DEPTH_VALUE", depth);
            let vs = crate::hlsl::dxc_compile_for("mapped depth draws", &source, "main", "vs_6_0")?;
            // SAFETY: the live shader blob and root signature outlive PSO creation.
            let (root, pso) = unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &vs)?;
                let stencil = D3D12_DEPTH_STENCILOP_DESC {
                    StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                    StencilPassOp: D3D12_STENCIL_OP_KEEP, StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                };
                let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(), ..Default::default()
                    },
                    DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                        DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                        FrontFace: stencil, BackFace: stencil, ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    DSVFormat: DXGI_FORMAT_D32_FLOAT,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&desc)?;
                (root, pso)
            };
            Ok(crate::pipeline::graphics_fixture(crate::pipeline::host::HostPipeline {
            compute: false, mesh: false, uses_depth_stencil: true, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
            rects: false, name: "Mapped depth native graphics fixture".into(), state: String::new(),
            }))
        };
        let pipelines = [make_pipeline("0.96875")?, make_pipeline("0.9375")?];
        let list = crate::list::host_list(commands).context("graphics command recording")?;
        let viewport = D3D12_VIEWPORT { Width: extent[0] as f32, Height: extent[1] as f32, MaxDepth: 1.0, ..Default::default() };
        let set_pipeline = slot::<extern "system" fn(This, This)>(commands, 0xc8);
        slot::<extern "system" fn(This, u32)>(commands, 0xa0)(commands, 4);
        slot::<extern "system" fn(This, u32, *const D3D12_VIEWPORT)>(commands, 0xa8)(commands, 1, &viewport);
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(commands, 0x190)(commands, 0, std::ptr::null(), 0, &handle);
        let scissor = slot::<extern "system" fn(This, u32, *const [i32; 4])>(commands, 0xb0);
        let draw = slot::<extern "system" fn(This, u32, u32, u32, u32)>(commands, 0x60);
        let [left, top, right, bottom] = rect;
        let mid = (left + right) / 2;
        for (pipeline, rect) in pipelines.into_iter().zip([[left, top, mid, bottom], [mid, top, right, bottom]]) {
            set_pipeline(commands, pipeline);
            scissor(commands, 1, &rect);
            draw(commands, 3, 1, 0, 0);
        }
        assert_eq!(list.mapped_detiles(), 1, "adjacent draws share one mapped DSV seed");
        if let Some(resource) = transition {
            let barrier = [
                0,
                resource as u64,
                u64::from(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) | (D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u64) << 32,
                D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u64,
            ];
            slot::<extern "system" fn(This, u32, *const u64) -> u32>(commands, 0xd0)(commands, 1, barrier.as_ptr());
            assert_eq!(list.mapped_detiles(), 2, "the guest transition publishes the dirty DSV");
        }
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        assert_eq!(list.mapped_detiles(), 2, "one publication at the command-segment boundary");
        for pipeline in pipelines {
            slot::<extern "system" fn(This) -> u32>(pipeline, 0x10)(pipeline);
        }
        Ok(())
    }

    #[cfg(windows)]
    #[derive(PartialEq, Eq)]
    enum MappedCapture {
        None,
        #[cfg(feature = "diagnostics")]
        Cold,
        #[cfg(feature = "diagnostics")]
        Warm,
    }

    #[cfg(windows)]
    fn run_mapped_texture_sampling(
        guest_placement: bool,
        native_compute: bool,
        ordinary: bool,
        packed_mips: u32,
    ) -> anyhow::Result<()> {
        run_mapped_texture_sampling_workload(guest_placement, native_compute, ordinary, packed_mips, MappedCapture::None)
    }

    #[cfg(windows)]
    fn run_mapped_texture_sampling_workload(
        guest_placement: bool, native_compute: bool, ordinary: bool, packed_mips: u32, capture: MappedCapture,
    ) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::{gpu_va, gpudetile, object::slot};
        use xorcist_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows_sys::Win32::Foundation::{CloseHandle as CloseSection, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, SEC_RESERVE,
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree};

        let _record_replay = capture != MappedCapture::None;
        #[cfg(feature = "diagnostics")]
        let prewarm = capture == MappedCapture::Warm;
        #[cfg(not(feature = "diagnostics"))]
        let prewarm = false;
        let packed_mip = packed_mips != 0;
        let array_view = packed_mips == 4;
        let switch_backing = packed_mips == 5;
        let full_depth_clear = packed_mips == 8;
        let depth_draw_boundary = packed_mips == 10;
        let depth_draw = packed_mips == 9 || depth_draw_boundary;
        let depth_compute = packed_mips == 11;
        let depth_clear = packed_mips == 7 || full_depth_clear || depth_draw || depth_compute;
        let texture_copy = packed_mips == 6 || depth_clear;
        let narrow_mips = packed_mips == 2 || array_view;
        let slices = if array_view { 3 } else if texture_copy { 2 } else { 1 };
        let format_switch = packed_mips == 3;
        let va = 0xa3_0000_0000 + u64::from(guest_placement) * 0x100_0000
            + u64::from(native_compute) * 0x200_0000 + u64::from(ordinary) * 0x400_0000 + u64::from(packed_mips) * 0x800_0000;
        let (texture_width, texture_height, mips, mip) = if texture_copy {
            (256, 128, 4, 1)
        } else if array_view {
            (128, 128, 4, 1)
        } else if packed_mip {
            (32, 32, 4, 1)
        } else {
            (127, 128, 1, 0)
        };
        let (width, height) = (texture_width >> mip, texture_height >> mip);
        let row = width * 4;
        let bytes = row * height;
        const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UINT;
        let texture_format = if depth_clear { DXGI_FORMAT_R32_TYPELESS } else if format_switch { DXGI_FORMAT_R8G8B8A8_TYPELESS } else { FORMAT };
        let srv_format = if depth_clear { DXGI_FORMAT_R32_FLOAT } else if format_switch { DXGI_FORMAT_R8G8B8A8_UNORM } else { FORMAT };
        let writer_swizzle = if depth_clear { Swizzle::SW_64KB_Z_X } else { Swizzle::SW_64KB_R_X };
        ensure!(!texture_copy || crate::asked_for!("XORCIST_ROOT_SRV_DIRECT"),
            "requires XORCIST_ROOT_SRV_DIRECT=1 for the diagnostic root UAV");
        let host = crate::host::host().context("native GPU host")?;
        #[cfg(feature = "diagnostics")]
        ensure!(!_record_replay || crate::replay::record::on(), "set XORCIST_RECORD before creating the host");
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        let mut dev = std::ptr::null();
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), S_OK);
        ensure!(!native_compute || crate::list::native_compute(2), "requires XORCIST_NATIVE_COMPUTE=1");
        let mut layout = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d, width: texture_width, height: texture_height, depth_or_array: slices, mips,
            format: texture_format.0 as u32, samples: 1, swizzle: writer_swizzle,
        }).map_err(|error| anyhow::anyhow!("guest texture layout failed: {error:?}"))?.planes.remove(0).layout;
        layout.configure_xor(crate::console::current().pipes());
        let image_span = layout.size.next_multiple_of(PAGE);
        let image_pages = (image_span / PAGE) as u32;
        let sampled_offset = if array_view { layout.slice_size } else { 0 };
        let sampled_span = if array_view { (2 * layout.slice_size).next_multiple_of(PAGE) } else { image_span };
        let sampled_pages = (sampled_span / PAGE) as u32;
        ensure!(!array_view || sampled_pages < image_pages && sampled_offset.is_multiple_of(PAGE));
        let windows = if array_view {
            ensure!(layout.slice_size == 2 * PAGE && layout.first_tail_mip == mip);
            vec![(layout.slice_size, PAGE), (2 * layout.slice_size, PAGE)]
        } else {
            vec![(sampled_offset, sampled_span)]
        };
        ensure!(array_view || texture_copy || image_span == PAGE);
        ensure!(image_span * 2 <= 16 * PAGE);
        ensure!(!texture_copy || layout.slice_size.is_multiple_of(PAGE) && 2 * layout.slice_size == image_span);
        let copy_slice_pages = (layout.slice_size / PAGE) as u32;
        let pool_va = va + 16 * PAGE;
        let section = if ordinary {
            // SAFETY: this fixture creates and exclusively owns both views
            // of an ordinary reserve-only XMem backing.
            unsafe {
                let handle = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE,
                    0, (2 * image_span) as u32, std::ptr::null());
                ensure!(!handle.is_null(), "create ordinary section");
                let identity = crate::inplace::title_memory_section(handle as usize, 2 * image_span, true);
                let views = [0, 1].map(|_| MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, (2 * image_span) as usize));
                for view in views {
                    ensure!(!view.Value.is_null(), "ordinary XMem view");
                    ensure!(!VirtualAlloc(view.Value, (2 * image_span) as usize, MEM_COMMIT, PAGE_READWRITE).is_null());
                    crate::title_memory_remapped(view.Value as usize, (2 * image_span) as usize);
                    crate::inplace::title_memory_view(view.Value as usize, (2 * image_span) as usize, handle as usize, 0);
                }
                Some((handle, identity, views))
            }
        } else {
            None
        };
        let pool = if ordinary {
            None
        } else {
            Some(gpu_va::allocate_gpu_page_pool(pool_va, 2 * image_span).context("texture payload page pool")?)
        };
        let source_va = section.as_ref().map_or(pool_va, |(_, _, views)| views[0].Value as u64);
        let region = if texture_copy {
            gpu_va::reserve_gpu_uav_buffer(va, image_span)
        } else {
            gpu_va::reserve_gpu_buffer(va, image_span)
        }.context("texture payload reservation")?;
        let alternate_va = va + if texture_copy { image_span + PAGE } else { 8 * PAGE };
        let alternate = (switch_backing || texture_copy).then(|| gpu_va::reserve_gpu_buffer(alternate_va, image_span)
            .expect("alternate texture payload reservation"));
        let seeds = if ordinary { &[17usize, 113, 197, 197, 231, 231][..] } else { &[17usize, 113][..] };
        let mut expected = seeds.iter().copied().map(|seed| (0..bytes as usize)
            .map(|i| {
                if depth_clear {
                    let value = (((seed + i / 4) % 31) as f32 + 1.0) / 32.0;
                    return value.to_le_bytes()[i % 4];
                }
                let byte = (seed ^ i ^ (i >> 7) ^ (i >> 12)) as u8;
                if format_switch { [0, 64, 128, 255][usize::from((byte ^ (byte >> (2 + i % 4))) & 3)] } else { byte }
            }).collect::<Vec<_>>()).collect::<Vec<_>>();
        const UPDATE_X: usize = 4;
        const UPDATE_Y: usize = 3;
        const UPDATE_W: usize = 8;
        const UPDATE_H: usize = 8;
        const UPDATE_PITCH: usize = 256;
        const CLEAR_DEPTH: f32 = 0.96875;
        const POST_DEPTH: f32 = 0.125;
        const POST_RECT: [i32; 4] = [20, 2, 24, 6];
        let update_pixel = |x: usize, y: usize| {
            if depth_compute && x.is_multiple_of(2) { (CLEAR_DEPTH + 0.015625).to_le_bytes() }
            else if depth_draw && x >= UPDATE_W / 2 { 0.9375f32.to_le_bytes() }
            else if depth_clear { CLEAR_DEPTH.to_le_bytes() }
            else { [(x * 19 + y * 7) as u8, 217, (y * 23) as u8, 255] }
        };
        if texture_copy {
            for (index, base) in [(4, 2), (5, 0)] {
                let mut pixels = expected[base].clone();
                if full_depth_clear {
                    for pixel in pixels.chunks_exact_mut(4) {
                        pixel.copy_from_slice(&CLEAR_DEPTH.to_le_bytes());
                    }
                } else {
                    for y in 0..UPDATE_H {
                        for x in 0..UPDATE_W {
                            let at = (UPDATE_Y + y) * row as usize + (UPDATE_X + x) * 4;
                            pixels[at..at + 4].copy_from_slice(&update_pixel(x, y));
                        }
                    }
                }
                if depth_compute {
                    for y in POST_RECT[1]..POST_RECT[3] {
                        for x in POST_RECT[0]..POST_RECT[2] {
                            let at = y as usize * row as usize + x as usize * 4;
                            pixels[at..at + 4].copy_from_slice(&POST_DEPTH.to_le_bytes());
                        }
                    }
                }
                expected[index] = pixels;
            }
        }
        let tile_image = |pixels: &[u8]| -> anyhow::Result<Vec<u8>> {
            let mut tiled = vec![if depth_clear { 0x3E } else if texture_copy { 0xA7 } else { 0 }; image_span as usize];
            let first_slice = u32::from(array_view || texture_copy);
            layout.tile(&mut tiled, mip, first_slice, pixels, row as usize, bytes as usize)
                .map_err(|error| anyhow::anyhow!("guest tiling failed: {error:?}"))?;
            if narrow_mips {
                let smaller = pixels[..bytes as usize / 4].iter().map(|pixel| !pixel).collect::<Vec<_>>();
                layout.tile(&mut tiled, mip + 1, first_slice, &smaller, row as usize / 2, smaller.len())
                    .map_err(|error| anyhow::anyhow!("guest smaller mip tiling failed: {error:?}"))?;
            }
            if array_view {
                let other = pixels.iter().map(|pixel| pixel ^ 0x5d).collect::<Vec<_>>();
                layout.tile(&mut tiled, mip, 2, &other, row as usize, other.len())
                    .map_err(|error| anyhow::anyhow!("tile second slice: {error:?}"))?;
                layout.tile(&mut tiled, mip + 1, 2, &other[..other.len() / 4], row as usize / 2, other.len() / 4)
                    .map_err(|error| anyhow::anyhow!("tile second slice packed mip: {error:?}"))?;
            }
            Ok(tiled)
        };
        let write_image = |page, pixels: &[u8], alias: bool| -> anyhow::Result<()> {
            let tiled = tile_image(pixels)?;
            let offset = page * image_span as usize;
            if let Some((_, identity, views)) = &section {
                let view = views[usize::from(alias)].Value as usize + offset;
                // SAFETY: the previous image has retired and both views
                // cover this full page of the fixture's section.
                unsafe {
                    if alias {
                        crate::watch::writing(view, tiled.len());
                    }
                    std::ptr::copy_nonoverlapping(tiled.as_ptr(), view as *mut u8, tiled.len());
                    if alias {
                        crate::watch::title_memory_written(view, tiled.len(), false);
                    }
                }
                if !alias {
                    identity.publish_content(offset as u64, image_span).context("initial ordinary texture bytes")?;
                }
            } else {
                // SAFETY: this test initializes the new page pool before mapping it.
                unsafe { pool.as_ref().unwrap().write_pool(offset, &tiled) }.context("texture pool bytes")?;
            }
            Ok(())
        };
        for (page, pixels) in expected[..2].iter().enumerate() {
            write_image(page, pixels, false)?;
        }
        let sample_va = va + image_span;
        let output_pool_va = pool_va + 2 * image_span;
        let (_output_pool, _output_region, sampled) = if guest_placement {
            let pool = gpu_va::allocate_vram_page_pool(output_pool_va, PAGE).context("sampling output pages")?;
            let buffer = gpu_va::reserve_gpu_uav_buffer(sample_va, PAGE).context("sampling output VA")?;
            let resource = buffer.buffer().context("sampling output buffer")?.clone();
            (Some(pool), Some(buffer), resource)
        } else {
            (None, None, host.uav_buffer_now(PAGE).context("descriptor sampling output")?)
        };
        let payload = u64::from(bytes);
        let output_size = if _record_replay { payload * expected.len() as u64 } else { PAGE };
        let readback = host.read_back_buffer(output_size).context("consumer readback")?;
        // SAFETY: this live buffer describes the exact replay output extent.
        ensure!(!_record_replay || unsafe { readback.GetDesc() }.Width == output_size,
            "capture requires XORCIST_READ_BACK_POOL=0 for an exact readback extent");
        let raw_shader = r#"
Texture2D<uint4> tex : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    tex.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    uint4 rgba = tex.Load(int3(id.xy, 0));
    output.Store((id.y * width + id.x) * 4, rgba.x | (rgba.y << 8) | (rgba.z << 16) | (rgba.w << 24));
}
"#;
        let sampled_type = if format_switch { "float4" } else { "uint4" };
        let guest_shader = raw_shader
            .replace("Texture2D<uint4> tex : register(t0);", "cbuffer TableOffset : register(b0) { uint tableOffset; }")
            .replace("DescriptorTable(SRV(t0)), UAV(u0)", "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), UAV(u0), RootConstants(num32BitConstants=1,b0)")
            .replace("    uint width, height;", &format!("    Texture2D<{sampled_type}> tex = ResourceDescriptorHeap[tableOffset / 32];\n    uint width, height;"));
        let guest_shader = if array_view || texture_copy {
            guest_shader
                .replace("Texture2D<uint4> tex", "Texture2DArray<uint4> tex")
                .replace("uint width, height;", "uint width, height, layers;")
                .replace("tex.GetDimensions(width, height)", "tex.GetDimensions(width, height, layers)")
                .replace("int3(id.xy, 0)", "int4(id.xy, 0, 0)")
        } else if format_switch {
            guest_shader.replace("uint4 rgba = tex.Load(int3(id.xy, 0));", "uint4 rgba = uint4(round(tex.Load(int3(id.xy, 0)) * 255.0));")
        } else {
            guest_shader
        };
        let guest_shader = if depth_clear {
            guest_shader
                .replace("Texture2DArray<uint4>", "Texture2DArray<float>")
                .replace("uint4 rgba = tex.Load(int4(id.xy, 0, 0));", "uint value = asuint(tex.Load(int4(id.xy, 0, 0)));")
                .replace("rgba.x | (rgba.y << 8) | (rgba.z << 16) | (rgba.w << 24)", "value")
        } else {
            guest_shader
        };
        let (source, target) = if guest_placement { (guest_shader.as_str(), "cs_6_6") } else { (raw_shader, "cs_6_0") };
        let shader = crate::hlsl::dxc_compile_for("mapped texture sampling", source, "main", target)?;
        let native_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: texture_width.into(), Height: texture_height,
            DepthOrArraySize: slices as u16, MipLevels: mips as u16, Format: texture_format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        let mut base_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: srv_format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: if narrow_mips { 2 } else { 1 }, ..Default::default() },
                },
            };
        if array_view || texture_copy {
            base_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            base_srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: if texture_copy { 1 } else { 2 },
                FirstArraySlice: u32::from(array_view),
                ArraySize: 2,
                ..Default::default()
            };
        }
        let (mut guest_texture, mut guest_heap, mut alias_texture) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
        if guest_placement {
            let resource_iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
            let heap_iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
            let desc = D3D12_RESOURCE_DESC {
                Layout: D3D12_TEXTURE_LAYOUT(0x100 | writer_swizzle.0 as i32),
                Flags: if depth_clear {
                    D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
                        | if depth_compute { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 } else { 0 }
                        | xorcist_formats::texture::DENY_DEPTH_STENCIL_HTILE as i32)
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..native_desc
            };
            let create_at = slot::<extern "system" fn(This, u64, *const crate::resource::ResourceDesc, u32,
                *const std::ffi::c_void, *const Iid, *mut This) -> HRESULT>(dev, 0x428);
            if depth_clear {
                let compressed = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..desc };
                let mut unsupported = std::ptr::null();
                assert_eq!(create_at(dev, va, (&raw const compressed).cast(), 0, std::ptr::null(), &resource_iid, &mut unsupported),
                    crate::object::E_NOTIMPL, "mapped HTile must not be interpreted as guest texels");
                assert!(unsupported.is_null());
            }
            assert_eq!(create_at(dev, va, (&raw const desc).cast(), 0, std::ptr::null(), &resource_iid, &mut guest_texture), S_OK);
            let heap_desc = [0u32, 1, 1, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &heap_iid, &mut guest_heap), S_OK);
            let view = if packed_mip { (&raw const base_srv).cast() } else { std::ptr::null() };
            crate::descriptor::create_srv(dev, guest_texture, view, crate::descriptor::heap(guest_heap).start);
            if switch_backing || texture_copy {
                let alias_desc = if texture_copy {
                    D3D12_RESOURCE_DESC {
                        Layout: D3D12_TEXTURE_LAYOUT(0x100 | Swizzle::SW_64KB_S_X.0 as i32),
                        Flags: D3D12_RESOURCE_FLAG_NONE,
                        ..desc
                    }
                } else {
                    desc
                };
                assert_eq!(create_at(dev, alternate_va, (&raw const alias_desc).cast(), 0, std::ptr::null(), &resource_iid, &mut alias_texture), S_OK);
                if texture_copy {
                    crate::descriptor::create_srv(dev, alias_texture, view, crate::descriptor::heap(guest_heap).start);
                }
            }
            if narrow_mips {
                // A distinct guest resource names the same tiled payload.
                if !array_view {
                    assert_eq!(create_at(dev, va, (&raw const desc).cast(), 0, std::ptr::null(), &resource_iid, &mut alias_texture), S_OK);
                    assert_ne!(alias_texture, guest_texture);
                }
                let Some(crate::descriptor::View::Shader(_, Some(prepared))) =
                    crate::descriptor::view(crate::descriptor::heap(guest_heap).start)
                else {
                    anyhow::bail!("packed texture fixture has no explicit guest SRV");
                };
                let mut unprepared = prepared;
                unprepared[4] = mip + 2;
                unprepared[5] = 1;
                assert!(!crate::texture::mapped_srv_covers(&layout, &prepared, &unprepared));
                if array_view {
                    let mut unprepared = prepared;
                    unprepared[6] = 0;
                    unprepared[7] = 1;
                    assert!(!crate::texture::mapped_srv_covers(&layout, &prepared, &unprepared));
                }
            }
        }
        let alias_layout = if texture_copy {
            let (_, alias) = crate::resource::mapped_texture(alias_texture).context("alias texture guest layout")?;
            assert_ne!(alias.desc.swizzle, layout.desc.swizzle);
            assert_eq!(alias.size, image_span);
            Some(alias.clone())
        } else {
            None
        };
        let mut texture = if guest_placement { Some(crate::resource::host_copy(guest_texture).context("guest host texture")?.texture.clone()) } else { None };
        let (root, pso, heap) = unsafe {
            if !guest_placement {
                host.device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE, &native_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture)?;
            }
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            let heap: Option<ID3D12DescriptorHeap> = if guest_placement {
                None
            } else {
                let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
                })?;
                host.device.CreateShaderResourceView(texture.as_ref(), None, heap.GetCPUDescriptorHandleForHeapStart());
                Some(heap)
            };
            (root, pso, heap)
        };
        let texture = texture.context("native texture representation")?;
        let make_queue = |kind| {
            let mut queue = std::ptr::null();
            assert_eq!(create(dev, &QueueDesc { kind, priority: 0, flags: 0, nodes: 0 }, &QUEUE_IIDS[0], &mut queue), S_OK);
            queue
        };
        let engine = if native_compute { 2 } else { 0 };
        let [direct, compute, copy] = [0, engine, 3].map(make_queue);
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
        let graphics_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let make_list = |kind| {
            let (mut allocator, mut list) = (std::ptr::null(), std::ptr::null());
            assert_eq!(crate::list::create_allocator(dev, kind, &allocator_iid, &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(dev, 0, kind, allocator, std::ptr::null(), &graphics_iid, &mut list), S_OK);
            (allocator, list)
        };
        let producer = if depth_clear {
            let (allocator, commands) = make_list(0);
            let heap_iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
            let mut heap = std::ptr::null();
            let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &heap_iid, &mut heap), S_OK);
            let handle = crate::descriptor::heap(heap).start;
            let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: 1, ArraySize: 1 },
                },
                ..Default::default()
            };
            crate::descriptor::create_dsv(dev, guest_texture, (&raw const dsv).cast(), handle);
            let rect = [UPDATE_X as i32, UPDATE_Y as i32, (UPDATE_X + UPDATE_W) as i32, (UPDATE_Y + UPDATE_H) as i32];
            if depth_draw {
                record_mapped_depth_draws(commands, handle, [width, height], rect, depth_draw_boundary.then_some(guest_texture))?;
            } else {
                let rects = if full_depth_clear { std::ptr::null() } else { &raw const rect };
                slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const [i32; 4])>(commands, 0x198)(
                    commands, handle, 1, CLEAR_DEPTH, 0, u32::from(!full_depth_clear), rects);
                assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
            }
            Some((allocator, commands, std::ptr::null(), heap, std::ptr::null_mut()))
        } else if ordinary {
            // SAFETY: this test initializes the buffer once before submission.
            let cpu = unsafe { VirtualAlloc(std::ptr::null(), image_span as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            ensure!(!cpu.is_null(), "CPU tiled payload for GPU producer");
            if texture_copy {
                for y in 0..UPDATE_H {
                    for x in 0..UPDATE_W {
                        let value = update_pixel(x, y);
                        // SAFETY: this test owns and initializes the footprint before recording.
                        unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), cpu.cast::<u8>().add(y * UPDATE_PITCH + x * 4), 4) };
                    }
                }
            } else {
                let tiled = tile_image(&expected[4])?;
                unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), cpu.cast::<u8>(), tiled.len()) };
            }
            let resource_iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
            let make_buffer = |address| {
                let mut resource = std::ptr::null();
                let desc = gpu_va::buffer_desc(image_span);
                assert_eq!(crate::resource::create_at_address(dev, address, (&raw const desc).cast(), u32::MAX,
                    std::ptr::null(), &resource_iid, &mut resource), S_OK);
                resource
            };
            let source = make_buffer(cpu as u64);
            let target = if texture_copy { std::ptr::null() } else { make_buffer(if switch_backing { alternate_va } else { va }) };
            let (allocator, commands) = make_list(0);
            if texture_copy {
                use crate::list::CopyLocation;
                let dst = CopyLocation::test_subresource(guest_texture, mips + mip);
                let src = CopyLocation::test_footprint(source, crate::resource::PlacedFootprint::from_words([
                    0, FORMAT.0 as u64 | (UPDATE_W as u64) << 32, UPDATE_H as u64 | 1 << 32, UPDATE_PITCH as u64,
                ]));
                slot::<extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6])>(commands, 0x80)(
                    commands, &dst, UPDATE_X as u32, UPDATE_Y as u32, 0, &src, std::ptr::null());
            } else {
                for &(offset, bytes) in &windows {
                    slot::<extern "system" fn(This, This, u64, This, u64, u64)>(commands, 0x78)(
                        commands, target, offset, source, offset, bytes);
                }
            }
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
            Some((allocator, commands, source, target, cpu))
        } else {
            None
        };
        let depth_writers = if depth_compute {
            let (allocator, commands) = make_list(2);
            let [signature, pipeline, heap] = mapped_depth_writer(commands, dev, guest_texture, mip)?;
            let (post_allocator, post) = make_list(0);
            let handle = crate::descriptor::heap(producer.as_ref().unwrap().3).start;
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const [i32; 4])>(post, 0x198)(
                post, handle, 1, POST_DEPTH, 0, 1, &POST_RECT);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(post, 0x48)(post), S_OK);
            Some(([commands, allocator, signature, pipeline, heap], [post, post_allocator]))
        } else {
            None
        };
        let (allocator, commands) = make_list(engine);
        let list = crate::list::host_list(commands).context("native recorder")?;
        ensure!(list.is_native_compute() == native_compute);
        let guest_signature = if packed_mip {
            let range = D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                ..Default::default()
            };
            let params = [
                D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, ..Default::default() },
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                    },
                    ..Default::default()
                },
            ];
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default()
                    },
                },
            };
            let root_iid = &crate::root::ROOT_SIGNATURE_IIDS[0];
            let mut blob = None;
            let mut signature = std::ptr::null();
            // SAFETY: the versioned structure points to valid parameters and ranges.
            unsafe {
                D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
                let blob = blob.context("guest signature blob")?;
                let create = slot::<extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT>(dev, 0x80);
                assert_eq!(create(dev, 0, blob.GetBufferPointer().cast(), blob.GetBufferSize(), root_iid, &mut signature), S_OK);
            }
            assert!(crate::root::descriptor_tables(signature).is_some_and(|tables| tables.volatile_srv(1, 0)));
            slot::<extern "system" fn(This, This)>(commands, 0x108)(commands, signature);
            signature
        } else {
            std::ptr::null()
        };
        let guest_pipeline = if guest_placement {
            let pipeline = crate::pipeline::compute_binding_fixture(crate::pipeline::host::HostPipeline {
                compute: true, mesh: false, uses_depth_stencil: false, pso, root, stages: Vec::new(), raster_bindless: None, slots: 0, inputs: Vec::new(),
                rects: false, name: "Guest mapped texture SRV fixture".into(), state: String::new(),
            }, shader, true);
            slot::<extern "system" fn(This, This)>(commands, 0xc8)(commands, pipeline);
            slot::<extern "system" fn(This, u32, *const This)>(commands, 0x100)(commands, 1, &guest_heap);
            slot::<extern "system" fn(This, u32, u64)>(commands, 0x118)(
                commands, 1, crate::descriptor::heap(guest_heap).start);
            slot::<extern "system" fn(This, u32, u64)>(commands, 0x168)(commands, 0, sample_va);
            slot::<extern "system" fn(This, u32, u32, u32)>(commands, 0x70)(
                commands, width.div_ceil(8), height.div_ceil(8), 1);
            pipeline
        } else {
            let heap = heap.as_ref().unwrap();
            gpudetile::upload_mapped(list, host,
                gpu_va::GpuRead { target: region.clone(), offset: 0, bytes: PAGE }, &layout, &texture, None, None, None)?;
            // SAFETY: all descriptors, resources and state transitions outlive recording and execution.
            unsafe {
                list.list.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
                list.list.SetComputeRootUnorderedAccessView(1, sampled.GetGPUVirtualAddress());
                list.list.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
                list.list.ResourceBarrier(&[crate::host::transition(&texture,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.list.ResourceBarrier(&[crate::host::transition(&sampled,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
            }
            std::ptr::null()
        };
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(commands, 0x48)(commands), S_OK);
        if !guest_signature.is_null() {
            slot::<extern "system" fn(This) -> u32>(guest_signature, 0x10)(guest_signature);
        }
        if array_view {
            let (_, access) = list.compute_packet()?;
            let access = access.context("closed array SRV access plan")?;
            let [detile] = access.detiles.as_slice() else { anyhow::bail!("expected one array detile") };
            assert_eq!(detile.subresources, [5, 6, 9, 10]);
            assert_eq!(detile.sources.iter().map(|read| (read.offset, read.bytes)).collect::<Vec<_>>(), windows);
        }
        let scratch_probe = if packed_mips == 1 && crate::asked_for!("XORCIST_TEST_DETILE_PROBE") {
            let (_, access) = list.compute_packet()?;
            let plan = access.context("closed native access plan")?;
            let [detile] = plan.detiles.as_slice() else { anyhow::bail!("expected exactly one detile") };
            assert!(plan.descriptors.iter().any(crate::descriptor::TableRecord::has_late_view));
            assert_ne!(detile.witness, 0);
            Some((detile.scratch.clone(), detile.witness, host.read_back_buffer(4).context("detile probe readback")?))
        } else {
            None
        };
        let (consumer_allocator, consumer) = make_list(0);
        const NATIVE_COPY_OFFSET: u64 = 256;
        const PADDING: u8 = 0xed;
        struct NativeTextureCopy {
            address: u64,
            _target: std::sync::Arc<gpu_va::Region>,
            section: gpu_va::OrdinarySectionFixture,
            alias: u64,
            buffer: This,
            pitch: u32,
            mapped: This,
        }
        let native_readback = if depth_compute {
            use crate::list::CopyLocation;
            let address = output_pool_va + PAGE;
            let target = gpu_va::reserve_gpu_buffer(address, PAGE).context("GPU-only texture copy destination")?;
            let mut section = gpu_va::OrdinarySectionFixture::new(2);
            section.write(0, &vec![PADDING; 2 * PAGE as usize]);
            let alias = section.alias_address();
            let (mut buffer, mut mapped) = (std::ptr::null(), std::ptr::null());
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut mapped), S_OK);
            let desc = gpu_va::buffer_desc(PAGE);
            let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
            assert_eq!(crate::resource::create_at_address(dev, address, (&raw const desc).cast(), u32::MAX,
                std::ptr::null(), &iid, &mut buffer), S_OK);
            let subresource = mips + mip;
            let source = CopyLocation::test_subresource(guest_texture, subresource);
            let pitch = row + 256;
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let physical = crate::resource::host_resource(guest_texture).context("mapped depth copy source")?;
            // SAFETY: the source resource and the footprint output both remain live.
            unsafe { host.device.GetCopyableFootprints(&physical.GetDesc(), subresource, 1, 0, Some(&mut footprint), None, None, None) };
            ensure!(NATIVE_COPY_OFFSET + u64::from(height * pitch) <= PAGE);
            let destination = CopyLocation::test_footprint(buffer, crate::resource::PlacedFootprint::from_words([
                NATIVE_COPY_OFFSET, footprint.Footprint.Format.0 as u64 | u64::from(width) << 32,
                u64::from(height) | 1 << 32, u64::from(pitch),
            ]));
            let copy = slot::<extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6])>(consumer, 0x80);
            copy(consumer, &destination, 0, 0, 0, &source, std::ptr::null());
            Some(NativeTextureCopy { address, _target: target, section, alias, buffer, pitch, mapped })
        } else {
            None
        };
        let depth_readback = if depth_compute {
            use crate::list::CopyLocation;
            let size = 2 * bytes as usize;
            // SAFETY: this fixture owns the CPU destination until Direct retires.
            let cpu = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            ensure!(!cpu.is_null());
            let (mut buffer, mut intermediate) = (std::ptr::null(), std::ptr::null());
            let desc = gpu_va::buffer_desc(size as u64);
            let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0xf, 0xad]);
            assert_eq!(crate::resource::create_at_address(dev, cpu as u64, (&raw const desc).cast(), u32::MAX,
                std::ptr::null(), &iid, &mut buffer), S_OK);
            let subresource = mips + mip;
            let source = CopyLocation::test_subresource(guest_texture, subresource);
            let physical = crate::resource::host_resource(guest_texture).context("mapped DSV copy source")?;
            // SAFETY: the source names a live texture.
            let desc = unsafe { physical.GetDesc() };
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            // SAFETY: this is one writable footprint slot.
            unsafe { host.device.GetCopyableFootprints(&desc, subresource, 1, 0, Some(&mut footprint), None, None, None) };
            let props = [1u32, 0, 0, 0, 0];
            assert_eq!(crate::resource::create_committed(dev, props.as_ptr().cast(), 0, (&raw const desc).cast(),
                0, std::ptr::null(), &iid, &mut intermediate), S_OK);
            let temp = CopyLocation::test_subresource(intermediate, subresource);
            let copy = slot::<extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6])>(consumer, 0x80);
            copy(consumer, &temp, 0, 0, 0, &source, std::ptr::null());
            for (index, from) in [&source, &temp].into_iter().enumerate() {
                let target = CopyLocation::test_footprint(buffer, crate::resource::PlacedFootprint::from_words([
                    index as u64 * u64::from(bytes), footprint.Footprint.Format.0 as u64 | u64::from(width) << 32,
                    u64::from(height) | 1 << 32, u64::from(row),
                ]));
                copy(consumer, &target, 0, 0, 0, from, std::ptr::null());
            }
            Some((cpu, size, buffer, intermediate))
        } else {
            None
        };
        let record_readback = |consumer, offset| -> anyhow::Result<()> {
            let list = crate::list::host_list(consumer).context("Direct readback list")?;
            if let Some(target) = &_output_region {
                list.defer_native_read(gpu_va::GpuRead { target: target.clone(), offset: 0, bytes: payload });
            }
            // SAFETY: each list reads the completed Compute payload via its
            // ledger dependency and writes its own range in the retained buffer.
            unsafe {
                list.list.CopyBufferRegion(&readback, offset, &sampled, 0, payload);
                if let Some((scratch, witness, probe)) = &scratch_probe {
                    list.list.CopyBufferRegion(probe, 0, scratch, *witness, 4);
                }
            }
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(consumer, 0x48)(consumer), S_OK);
            Ok(())
        };
        let mut consumers = vec![(consumer_allocator, consumer)];
        record_readback(consumer, 0)?;
        if _record_replay {
            for index in 1..expected.len() {
                let (allocator, consumer) = make_list(0);
                record_readback(consumer, index as u64 * payload)?;
                consumers.push((allocator, consumer));
            }
        }
        let (mut remap_gate, mut probe) = (std::ptr::null(), std::ptr::null());
        for out in [&mut remap_gate, &mut probe] {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], out), S_OK);
        }
        let mut dsv_gate = std::ptr::null();
        if depth_compute {
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut dsv_gate), S_OK);
        }
        let top = FenceSyncParams { sync_flags: 0, control_flags: ALL_WAIT_ENGINES, base_address: 0, size_in_bytes: 0 };
        let map_output = || {
            let ranges = [PageRange { kind: 0, start: 0, count: 1 }];
            let place = PageBatch { destination: sample_va, count: 1, ranges: ranges.as_ptr() };
            assert_eq!(copy_page_mappings(copy, 1, &place, output_pool_va, 1, 0), S_OK);
        };
        let map_input = |index: usize| {
            let ranges = windows.iter().map(|&(offset, bytes)| PageRange {
                kind: 0, start: index as u32 * image_pages + (offset / PAGE) as u32, count: (bytes / PAGE) as u32,
            }).collect::<Vec<_>>();
            let places = windows.iter().zip(&ranges).map(|(&(offset, _), range)| PageBatch {
                destination: va + offset, count: 1, ranges: range,
            }).collect::<Vec<_>>();
            assert_eq!(copy_page_mappings(copy, places.len() as u32, places.as_ptr(), source_va, 2 * image_pages, 0), S_OK,
                "map image {index}, source {source_va:#x}, span {image_span}, selected {sampled_span}");
        };
        // The last flight can release the guest list while it is in use.
        // Keep only the test counters, with no lease on the list's resources.
        let reuse_counters = if ordinary {
            let (_, access) = list.compute_packet()?;
            access.context("texture access plan")?.detiles.iter().map(|detile| detile.reuses.clone()).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let reuses = || reuse_counters.iter().map(|count| count.load(std::sync::atomic::Ordering::Relaxed)).sum::<u64>();
        if prewarm {
            map_output();
            map_input(0);
            let mut ready = std::ptr::null();
            assert_eq!(crate::fence::create(dev, 0, 0, &crate::fence::FENCE_IIDS[0], &mut ready), S_OK);
            assert_eq!(signal(copy, ready, 1), S_OK);
            assert_eq!(wait_x(compute, ready, 1, &top), S_OK);
            for point in 2..=3 {
                execute(compute, 1, &commands);
                assert_eq!(signal2_x(compute, ready, point, std::ptr::null(), std::ptr::null()), S_OK);
                let begin = std::time::Instant::now();
                while crate::fence::completed(ready) < point {
                    ensure!(begin.elapsed().as_secs() < 5, "pre-capture detile did not retire");
                    std::thread::yield_now();
                }
            }
            assert_eq!(reuses(), 1, "an unchanged pre-capture flight must use its initialized scratch");
            crate::object::release(ready);
        }
        #[cfg(feature = "diagnostics")]
        if _record_replay {
            crate::replay::record::begin_native_workload()?;
        }
        if guest_placement && !prewarm { map_output(); }
        let entry_generation = region.generation_at(0);
        assert_eq!(entry_generation.is_some(), prewarm, "only the warmed recording starts with a mapped image");
        assert_eq!(wait(copy, remap_gate, 1), S_OK);
        let mirror_before = texture_copy.then(|| gpu_va::measurements::snapshot()[1]);
        let compute_mirror_before = depth_compute.then(|| gpu_va::measurements::compute_snapshot()[5]);
        let handoff_before = depth_compute.then(|| gpu_va::DEPTH_HANDOFFS.load(std::sync::atomic::Ordering::Relaxed));
        let mut scratch_words = Vec::new();
        let map_texture_copy = |index: u32| {
            let start = index * image_pages;
            let writer = [PageRange { kind: 0, start, count: image_pages }];
            let reader = [
                PageRange { kind: 0, start: start + copy_slice_pages, count: copy_slice_pages },
                PageRange { kind: 0, start: (1 - index) * image_pages, count: copy_slice_pages },
            ];
            let batches = [
                PageBatch { destination: va, count: 1, ranges: writer.as_ptr() },
                PageBatch { destination: alternate_va, count: 2, ranges: reader.as_ptr() },
            ];
            assert_eq!(copy_page_mappings(copy, 2, batches.as_ptr(), source_va, 2 * image_pages, 0), S_OK);
        };
        for (index, pixels) in expected.iter().enumerate() {
            if let Some(target) = &native_readback {
                let page = index as u32 % 2;
                let range = [PageRange { kind: 0, start: page, count: 1 }];
                let entry = PageBatch { destination: target.address, count: 1, ranges: range.as_ptr() };
                assert_eq!(copy_page_mappings(copy, 1, &entry, target.section.address(0), 2, 0), S_OK);
                assert_eq!(signal(copy, target.mapped, index as u64 + 1), S_OK);
            }
            if switch_backing && index == 0 {
                // Both reservations get one mapping generation. Their
                // physical pages nevertheless differ and must rebind.
                let ranges = [0, image_pages].map(|start| PageRange { kind: 0, start, count: sampled_pages });
                let batches = [va, alternate_va].into_iter().zip(&ranges).map(|(destination, range)| PageBatch {
                    destination, count: 1, ranges: range,
                }).collect::<Vec<_>>();
                assert_eq!(copy_page_mappings(copy, 2, batches.as_ptr(), source_va, 2 * image_pages, 0), S_OK);
            } else if texture_copy && index < 2 {
                map_texture_copy(index as u32);
            } else if !switch_backing && index < 2 && !(prewarm && index == 0) {
                map_input(index);
            } else if index == 2 {
                write_image(1, pixels, true)?;
            }
            let value = if depth_compute { index as u64 * 8 + 5 }
                else if texture_copy { index as u64 * 4 + 2 }
                else { index as u64 * 3 + 1 };
            if texture_copy && index == 5 {
                map_texture_copy(0);
                let ready = if depth_compute { value - 4 } else { value - 1 };
                assert_eq!(signal(copy, fence, ready), S_OK);
                assert_eq!(wait(direct, fence, ready), S_OK);
            }
            let untouched = (texture_copy && index == 4)
                .then(|| region.generation_at(0).expect("mapped writer-only slice"));
            if index == 4 || texture_copy && index == 5 {
                execute(direct, 1, &producer.as_ref().unwrap().1);
                if let Some((uav, post)) = &depth_writers {
                    let blocked = index as u64 - 3;
                    assert_eq!(signal(direct, fence, value - 3), S_OK);
                    assert_eq!(wait(direct, dsv_gate, blocked), S_OK);
                    assert_eq!(signal(direct, probe, blocked + 1), S_OK);
                    assert_eq!(wait_x(compute, fence, value - 3, &top), S_OK);
                    execute(compute, 1, &uav[0]);
                    assert_eq!(signal2_x(compute, fence, value - 2, std::ptr::null(), std::ptr::null()), S_OK);
                    let start = std::time::Instant::now();
                    while crate::fence::completed(fence) < value - 2 && start.elapsed().as_secs() < 5 {
                        std::thread::yield_now();
                    }
                    let compute_done = crate::fence::completed(fence) >= value - 2;
                    let direct_held = crate::fence::completed(probe) < blocked + 1;
                    let visible = compute_done.then(|| {
                        let physical_base = if index == 4 { image_span as usize } else { 0 };
                        let (_, _, views) = section.as_ref().unwrap();
                        [UPDATE_X as u32, UPDATE_X as u32 + 1].map(|x| {
                            let at = layout.offset(mip, x, UPDATE_Y as u32, 1).unwrap() as usize;
                            // SAFETY: Signal2X has published the Compute write to the live CPU alias.
                            unsafe { views[1].Value.cast::<u8>().add(physical_base + at).cast::<u32>().read_unaligned() }
                        })
                    });
                    assert_eq!(crate::fence::signal(dsv_gate, blocked), S_OK);
                    ensure!(compute_done && direct_held, "mapped D32 RMW must finish while Direct is held at its own wait");
                    assert_eq!(visible, Some([(CLEAR_DEPTH + 0.015625).to_bits(), CLEAR_DEPTH.to_bits()]),
                        "CPU alias sees the RMW and its unchanged neighbour before Direct resumes");
                    assert_eq!(wait_x(direct, fence, value - 2, &top), S_OK);
                    execute(direct, 1, &post[0]);
                }
                assert_eq!(signal(direct, fence, value), S_OK);
            } else {
                assert_eq!(signal(copy, fence, value), S_OK);
            }
            if index == 0 {
                assert_eq!(signal(direct, probe, 1), S_OK);
                let start = std::time::Instant::now();
                while crate::fence::completed(probe) == 0 && start.elapsed().as_secs() < 5 {
                    std::thread::yield_now();
                }
                release_held();
                let ordered = crate::fence::completed(fence) == 0 && region.generation_at(0) == entry_generation;
                let progress = crate::fence::completed(probe) != 0;
                assert_eq!(crate::fence::signal(remap_gate, 1), S_OK);
                ensure!(progress, "the independent Direct queue did not pass the Copy wait");
                ensure!(ordered, "Copy remap escaped its unsatisfied guest wait");
            }
            let swap_channels = packed_mip && !depth_clear && index % 2 == 0;
            let smaller_mip = narrow_mips && index % 2 != 0;
            let srgb = format_switch && index % 2 != 0;
            let reader_only_slice = texture_copy && index == 3;
            if packed_mip {
                let mut srv = base_srv;
                if srgb {
                    srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
                }
                if swap_channels {
                    // Swap R and B, leaving the view's format and mip coverage intact.
                    srv.Shader4ComponentMapping = (1 << 12) | 2 | (1 << 3) | (3 << 9);
                }
                if smaller_mip && array_view {
                    srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip + 1, MipLevels: 1, FirstArraySlice: 2, ArraySize: 1, ..Default::default()
                    };
                } else if smaller_mip {
                    srv.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                        MostDetailedMip: mip + 1, MipLevels: 1, ..Default::default()
                    };
                } else if reader_only_slice {
                    srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip, MipLevels: 1, FirstArraySlice: 1, ArraySize: 1, ..Default::default()
                    };
                }
                let use_alternate = switch_backing && index > 0;
                let resource = if texture_copy || use_alternate || smaller_mip && !array_view { alias_texture } else { guest_texture };
                crate::descriptor::create_srv(dev, resource, (&raw const srv).cast(),
                    crate::descriptor::heap(guest_heap).start);
            }
            assert_eq!(wait_x(compute, fence, value, &top), S_OK);
            let release_before_retirement = packed_mip && index + 1 == expected.len();
            if release_before_retirement {
                assert_eq!(wait(compute, remap_gate, 2), S_OK);
            }
            execute(compute, 1, &commands);
            assert_eq!(signal(compute, fence, value + 1), S_OK);
            if release_before_retirement {
                if texture_copy || switch_backing || smaller_mip && !array_view {
                    // The gate guarantees that the native worker has not
                    // executed the prepared binding. Destroy the new alias
                    // so a re-read of its guest descriptor would be stale.
                    let remaining = slot::<extern "system" fn(This) -> u32>(alias_texture, 0x10)(alias_texture);
                    // This fixture binds the alias when recording, so the
                    // list can retain it until its outstanding flight retires.
                    assert_eq!(remaining, u32::from(texture_copy));
                }
                for object in [commands, allocator, guest_heap, guest_texture] {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
                let waited = crate::fence::completed(fence) <= value;
                assert_eq!(crate::fence::signal(remap_gate, 2), S_OK);
                ensure!(waited, "submission passed the held Compute queue");
            }
            assert_eq!(wait_x(direct, fence, value + 1, &top), S_OK);
            if let Some(target) = &native_readback {
                assert_eq!(wait(direct, target.mapped, index as u64 + 1), S_OK);
            }
            if let Some((cpu, size, ..)) = depth_readback {
                // SAFETY: the previous Direct fence retired before this iteration.
                // Poison both destinations so even an unchanged source must be copied.
                unsafe { cpu.cast::<u8>().write_bytes(0xed, size) };
            }
            let readback_index = if _record_replay { index } else { 0 };
            execute(direct, 1, &consumers[readback_index].1);
            assert_eq!(signal(direct, fence, value + 2), S_OK);
            let start = std::time::Instant::now();
            while crate::fence::completed(fence) < value + 2 {
                ensure!(start.elapsed().as_secs() < 5, "guest texture payload consumer did not retire");
                std::thread::yield_now();
            }
            if let Some(before) = untouched {
                assert_eq!(region.generation_at(0), Some(before), "a mip write cannot publish a different physical slice");
            }
            if let Some((cpu, size, ..)) = depth_readback {
                let expected_source = if reader_only_slice { &expected[2] } else { pixels };
                // SAFETY: the guest Direct fence covers publication to this CPU buffer.
                let actual = unsafe { std::slice::from_raw_parts(cpu.cast::<u8>(), size) };
                for (route, result) in actual.chunks_exact(bytes as usize).enumerate() {
                    assert_eq!(result.iter().zip(expected_source).position(|(a, b)| a != b), None,
                        "guest CopyTextureRegion readback of writable depth, mapping {index}, route {route}");
                }
            }
            if let Some(target) = &native_readback {
                let pixels = if reader_only_slice { &expected[2] } else { pixels };
                let begin = target.alias + (index % 2) as u64 * PAGE;
                // SAFETY: Direct retirement published the written rows through the
                // independently mapped CPU alias of this live ordinary backing.
                let actual = unsafe { std::slice::from_raw_parts(begin as *const u8, PAGE as usize) };
                let mut expected = vec![PADDING; PAGE as usize];
                for (line, source) in pixels.chunks_exact(row as usize).enumerate() {
                    let at = NATIVE_COPY_OFFSET as usize + line * target.pitch as usize;
                    expected[at..at + row as usize].copy_from_slice(source);
                }
                assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None,
                    "native GPU-only destination and padding, mapping {index}");
            }
            let mut projected = Vec::new();
            let pixels = if let Some(alias) = &alias_layout {
                projected.resize(bytes as usize, 0);
                let mut tiled = tile_image(pixels)?;
                tiled.rotate_left(layout.slice_size as usize);
                alias.detile(&tiled, mip, u32::from(reader_only_slice), &mut projected, row as usize, bytes as usize)
                    .map_err(|error| anyhow::anyhow!("alias detile: {error:?}"))?;
                if index == 0 {
                    assert_ne!(&projected, pixels, "the alternate layout must reinterpret the physical bytes");
                }
                &projected
            } else {
                pixels
            };
            // SAFETY: the wait above proves the consumer has finished writing the buffer.
            unsafe {
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped))?;
                let actual = std::slice::from_raw_parts(mapped.cast::<u8>().add(readback_index * bytes as usize), bytes as usize);
                let matched = if srgb {
                    let linearize = |byte| match byte { 0 => 0, 64 => 13, 128 => 55, 255 => 255, _ => unreachable!() };
                    actual.chunks_exact(4).zip(pixels.chunks_exact(4))
                        .all(|(a, p)| a == [linearize(p[0]), linearize(p[1]), linearize(p[2]), p[3]])
                } else if smaller_mip {
                    actual[..actual.len() / 4].iter().zip(pixels).all(|(&a, &p)| a == if array_view { p ^ 0x5d } else { !p })
                } else if swap_channels {
                    actual.chunks_exact(4).zip(pixels.chunks_exact(4))
                        .all(|(a, p)| a == [p[2], p[1], p[0], p[3]])
                } else {
                    actual == pixels.as_slice()
                };
                let actual_head: [u8; 8] = actual[..8].try_into().unwrap();
                let depth_difference = depth_draw.then(|| {
                    actual.chunks_exact(4).zip(pixels.chunks_exact(4)).enumerate().find(|(_, (a, b))| a != b)
                        .map(|(index, (a, b))| (index, f32::from_le_bytes(a.try_into().unwrap()), f32::from_le_bytes(b.try_into().unwrap())))
                }).flatten();
                readback.Unmap(0, None);
                ensure!(matched, "sampled bytes differ after mapping {index}: got {actual_head:?}, original {:?}, swapped {swap_channels}, depth difference {depth_difference:?}, debug {:?}",
                    &pixels[..8], host.log_messages());
                if let Some((_, _, probe)) = &scratch_probe {
                    probe.Map(0, None, Some(&mut mapped))?;
                    let actual = mapped.cast::<u32>().read_unaligned();
                    probe.Unmap(0, None);
                    let expected = if index == 3 || index == 5 { u32::MAX } else { 0 };
                    assert_eq!(actual, expected, "detile scratch after image {index}");
                    scratch_words.push(actual);
                }
            }
        }
        if ordinary {
            let expected_reuses = if texture_copy { 1 } else { 2 + u64::from(prewarm) };
            assert_eq!(reuses(), expected_reuses, "only unchanged repeats may reuse detiled contents");
        }
        if texture_copy {
            let (_, _, views) = section.as_ref().unwrap();
            let oracle = if depth_clear {
                std::env::var_os("XORCIST_XG_D32_ORACLE").map(|dir| {
                    let file = if depth_compute { "uav.bin" } else if depth_draw { "draw.bin" }
                        else if full_depth_clear { "full.bin" } else { "partial.bin" };
                    std::fs::read(std::path::Path::new(&dir).join(file))
                }).transpose()?
            } else {
                None
            };
            if let Some(oracle) = &oracle {
                assert_eq!(oracle.len(), (2 * image_span) as usize);
            }
            for (page, pixels) in [(0, &expected[5]), (1, &expected[4])] {
                let expected_bytes = tile_image(pixels)?;
                // SAFETY: both GPU writers and the consumers have retired and the alias covers both pages.
                let actual = unsafe { std::slice::from_raw_parts(views[1].Value.cast::<u8>().add(page * image_span as usize), image_span as usize) };
                assert_eq!(actual.iter().zip(&expected_bytes).position(|(a, b)| a != b), None, "CPU physical alias page {page}");
                if let Some(oracle) = &oracle {
                    let begin = page * image_span as usize;
                    let expected = &oracle[begin..begin + image_span as usize];
                    assert_eq!(actual.iter().zip(expected).position(|(a, b)| a != b), None, "XG_XS physical alias image {page}");
                }
            }
            if oracle.is_some() {
                eprintln!("offline Gen9 XG_XS matched the full physical backing for both D32 writes");
            }
            let written = gpu_va::measurements::snapshot()[1] - mirror_before.unwrap();
            let native_copies = native_readback.as_ref().map_or(0, |_| expected.len() as u64 * u64::from(bytes));
            assert_eq!(written, if depth_compute { 4 * PAGE + native_copies } else { 2 * PAGE },
                "publication covers the written mip and the exact native destination rows");
            if let Some(before) = compute_mirror_before {
                assert_eq!(gpu_va::measurements::compute_snapshot()[5] - before, 2 * PAGE);
                assert_eq!(gpu_va::DEPTH_HANDOFFS.load(std::sync::atomic::Ordering::Relaxed), handoff_before.unwrap(),
                    "mapped Compute UAV publication must not issue a Direct DSV handoff");
                eprintln!("Compute finished both D32 writes while Direct was blocked; CPU alias matched before Direct resumed");
            }
            let operation = if depth_compute { "Direct D32 clear -> native Compute RMW -> Direct D32 clear" }
                else if depth_draw { "Direct D32 draw pass" }
                else if full_depth_clear { "Direct full D32 clear" }
                else if depth_clear { "Direct partial D32 clear" }
                else { "Direct partial texture copy" };
            eprintln!("{operation}: repeated the same recording after GPU-only remap, with exact Compute sampling and CPU alias bytes; partially overlapping layouts, RAM publication {written} bytes");
        }
        if packed_mip {
            if switch_backing {
                let first = region.generation_at(0).context("original texture mapping")?;
                let second = alternate.as_ref().unwrap().generation_at(0).context("alternate texture mapping")?;
                ensure!(first.mapping == second.mapping, "one BatchX should publish both reservations");
                eprintln!("Volatile mapped SRV switched guest GPU VA and physical XMem page; six byte-exact samples including CPU and GPU writes");
            } else if format_switch {
                eprintln!("Volatile mapped SRV alternated UNORM and sRGB on one typeless allocation; RGB conversion and unchanged alpha matched byte-for-byte");
            } else if array_view {
                assert!(region.generation_at(0).is_none());
                assert!(region.generation_at(layout.slice_size + PAGE).is_none());
                assert!(region.generation_at(2 * layout.slice_size + PAGE).is_none());
                eprintln!("Volatile mapped array SRV prepared exactly subresources [5, 6, 9, 10] in two disjoint mip-tail pages. Slice 0 and both base mips remained unmapped.");
            } else if narrow_mips {
                eprintln!("Volatile mapped SRV selected mip 2 through a different guest resource on the same tiled backing; byte-exact after the alias was destroyed behind a Compute wait");
            } else {
                eprintln!("Volatile mapped SRV used the latest swizzle on all six executions and survived Release behind a Compute wait");
            }
        }
        if scratch_probe.is_some() {
            eprintln!("GPU detile witness per flight: {scratch_words:08x?}; unchanged repeats retained the poison and returned cached texels");
        }
        ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
        #[cfg(feature = "diagnostics")]
        if _record_replay {
            let archive = crate::replay::record::finish_native_workload()?;
            let predicates = crate::replay::native::detile_predicates(&archive)?;
            assert_eq!(predicates, [false, false, false, true, false, true]);
            crate::replay::native::verify_mapping_completion(&archive)?;
            let result = crate::replay::native::replay(&archive, true)?;
            let digest = blake3::hash(&expected.concat()).to_hex();
            assert_eq!(result.queues, 3);
            ensure!(result.readbacks.iter().any(|(_, hash)| hash == digest.as_str()), "guest texture flight readbacks differ in replay");
            eprintln!("Guest texture replayed {} batches on {} queues and matched {output_size} bytes across six flights",
                result.batches, result.queues);
        }
        if !packed_mip {
            for object in [commands, allocator, guest_heap, guest_texture] {
                if !object.is_null() {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
            }
        }
        for (allocator, consumer) in consumers {
            crate::object::release(consumer);
            crate::object::release(allocator);
        }
        for object in [guest_pipeline, probe, remap_gate, dsv_gate, fence, copy, compute, direct, dev] {
            if !object.is_null() {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        if let Some((allocator, commands, source, target, cpu)) = producer {
            for object in [commands, allocator, source, target] {
                if !object.is_null() {
                    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
                }
            }
            if !cpu.is_null() {
                crate::title_memory_freed(cpu as usize, image_span as usize);
                // SAFETY: the allocator and mapping consumers have retired.
                assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
            }
        }
        if let Some((uav, post)) = depth_writers {
            for object in uav.into_iter().chain(post) {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
        }
        if let Some((cpu, size, buffer, intermediate)) = depth_readback {
            for object in [buffer, intermediate] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
            crate::title_memory_freed(cpu as usize, size);
            // SAFETY: all guest readbacks into this allocation have retired.
            assert_ne!(unsafe { VirtualFree(cpu, 0, MEM_RELEASE) }, 0);
            eprintln!("Guest CopyTextureRegion read the remapped writable depth byte-for-byte through both destinations");
        }
        let end = if let Some(target) = &native_readback {
            for object in [target.buffer, target.mapped] {
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
            }
            eprintln!("Guest CopyTextureRegion published exact rows to a remapped GPU-only buffer and preserved all padding");
            target.address + PAGE
        } else {
            output_pool_va + PAGE
        };
        gpu_va::unregister_sparse_range(va as usize, end as usize);
        ensure!(!gpu_va::is_mapped_domain(va), "texture mapping remained registered after release");
        if let Some((handle, _, views)) = section {
            for view in views {
                crate::title_memory_unmapping(view.Value as usize, (2 * image_span) as usize);
                // SAFETY: the dependent flights have retired.
                assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
            }
            crate::inplace::title_memory_section_gone(handle as usize);
            // SAFETY: all views are released and this test owns the handle.
            assert_ne!(unsafe { CloseSection(handle) }, 0);
        }
        let route = if native_compute { "native Compute" } else { "Direct" };
        if narrow_mips {
            eprintln!("Guest Copy remap -> {route} detile and descriptor sampling -> Direct readback: {} {} KiB image submissions, {bytes} or {} sampled bytes per view", expected.len(), image_span / 1024, bytes / 4);
        } else {
            eprintln!("Guest Copy remap -> {route} detile and descriptor sampling -> Direct readback: {} {} KiB image submissions, {bytes} sampled bytes each", expected.len(), image_span / 1024);
        }
        Ok(())
    }

    #[test]
    fn page_mapping_validates_late_batches_and_checks_address_overflow() {
        let source = [PageRange { kind: 0, start: 5, count: 2 }];
        let clear = [PageRange { kind: 2, start: 0, count: 1 }];
        let batch = |destination, ranges: &[PageRange]| PageBatch {
            destination, count: ranges.len() as u32, ranges: ranges.as_ptr(),
        };
        let first = batch(PAGE, &clear);
        let past_limit = batch(PAGE * 2, &source);
        assert_eq!(copy_page_mappings(std::ptr::null(), 2, [first, past_limit].as_ptr(), PAGE, 6, 0), E_INVALIDARG);
        let near_limit = !(PAGE - 1);
        let overflow = batch(near_limit, &clear);
        assert_eq!(copy_page_mappings(std::ptr::null(), 1, &overflow, 0, 0, 0), E_INVALIDARG);
        let source_overflow = batch(PAGE, &source);
        assert_eq!(copy_page_mappings(std::ptr::null(), 1, &source_overflow, near_limit - 5 * PAGE, 7, 0), E_INVALIDARG);
    }

    #[test]
    fn page_mapping_flags_never_fall_back_to_base_page_updates() {
        let null = std::ptr::null();
        for flags in [1, 2, 3] {
            assert_eq!(copy_page_mappings(null, 0, std::ptr::null(), 0, 0, flags), object::E_NOTIMPL);
        }
        assert_eq!(copy_page_mappings(null, 0, std::ptr::null(), 0, 0, 4), E_INVALIDARG);
        assert_eq!(copy_page_mappings(null, 0, std::ptr::null(), 0, 0, 0), S_OK);
    }
}
