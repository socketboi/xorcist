//! One frame written down: what its submissions run, what the card's
//! memory held at its start, and what the CPU put into memory both see
//! before each submission.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::os::windows::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HRESULT, Interface};

use super::gpu::{self, Seen, Worker};
use super::queue_trace::{Event, Op, Trace};
use super::record::{At, ClosedList, Heap, Ours, Recorder, Res, lock, not_recorded_calls, read, records_list_kind};
use super::record::refresh::{self, Slab};
use super::states::{COMMON, COPY_SOURCE, States};
use super::wire::{
    self, ALL, Cmd, Content, Delta, Loc, MISSING, NONE, Place, Slot, Va, Wire, ZERO, slot,
};

mod descriptor_window;

type Fault = Box<dyn std::error::Error + Send + Sync>;

/// A read-back buffer contents go through, and how many there are.
const STAGING: u64 = 256 << 20;
const STAGINGS: usize = 4;
/// The most of a buffer in one piece.
const PIECE: u64 = 32 << 20;
/// What the CPU changes is kept in units of.
const PAGE: usize = 4096;
/// What one thread compares at a time.
const CHUNK: usize = 1 << 20;
/// Frames waited, at the most, for one whose lists are all recorded.
const PATIENCE: u64 = 100;

#[derive(Default)]
enum Stage {
    #[default]
    Waiting,
    /// Lists are recorded, since this many presents.
    Armed(u64),
    Capturing(Box<Capture>),
    Done,
}

/// Where the recorder is.
#[derive(Default)]
pub(super) struct Phase {
    presents: u64,
    stage: Stage,
    /// Submissions of this frame so far, and lists among them that were not
    /// recorded.
    submits: u32,
    missing: u32,
    pending_waits: Vec<(ID3D12Fence, u64)>,
    shadow_flights: Vec<refresh::ShadowFlight>,
}

impl Phase {
    pub(super) fn done(&self) -> bool {
        matches!(self.stage, Stage::Done)
    }
}

/// Note the CPU issue order under the recorder lock. The D3D12 Wait itself
/// returns immediately; it must never be replaced with a CPU wait here.
pub(super) fn queue_fence(
    r: &Recorder, queue: u32, kind: i32, fence: &ID3D12Fence, value: u64, signal: bool,
    go: impl FnOnce() -> HRESULT,
) -> HRESULT {
    let mut phase = lock(&r.submits);
    let captured = match &mut phase.stage {
        Stage::Capturing(c) if c.started => Some(c.fence(r, fence)),
        _ => None,
    };
    let status = go();
    if status.is_err() || phase.done() {
        return status;
    }
    if !signal {
        // SAFETY: all fence objects in this list are retained.
        phase.pending_waits.retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
        if unsafe { fence.GetCompletedValue() } < value {
            phase.pending_waits.push((fence.clone(), value));
        }
    }
    if let (Stage::Capturing(c), Some(fence)) = (&mut phase.stage, captured) {
        let op = if signal { Op::Signal { fence, value } } else { Op::Wait { fence, value } };
        c.queue_trace.events.push(Event { queue, kind, op });
    }
    status
}

pub(super) fn cpu_signal(r: &Recorder, fence: &ID3D12Fence, value: u64, go: impl FnOnce() -> HRESULT) -> HRESULT {
    let mut phase = lock(&r.submits);
    if let Stage::Capturing(c) = &mut phase.stage && c.started {
        let id = c.fence(r, fence);
        let status = go();
        if status.is_ok() {
            c.queue_trace.events.push(Event::host_signal(id, value));
        }
        status
    } else {
        go()
    }
}

pub(super) fn completed_wait(r: &Recorder, target: Option<(u32, i32)>, fence: &ID3D12Fence, value: u64, mapping: bool) {
    let mut phase = lock(&r.submits);
    if let Stage::Capturing(c) = &mut phase.stage && c.started {
        let Some((queue, kind)) = target else {
            r.problem("completed queue dependency uses an unobserved producer or consumer queue");
            return;
        };
        let fence = c.fence(r, fence);
        let op = if mapping && c.native_workload {
            Op::ObservedCompletion { fence, value }
        } else {
            Op::Wait { fence, value }
        };
        c.queue_trace.events.push(Event { queue, kind, op });
    }
}

pub(super) fn refresh_source(r: &Recorder, source: &ID3D12Resource) -> Option<u32> {
    let phase = lock(&r.submits);
    if matches!(&phase.stage, Stage::Capturing(c) if c.native_workload) {
        return Some(r.resource(source.as_raw()));
    }
    None
}

pub(super) fn register_refresh(r: &Recorder, source: u32, slab: &Arc<Slab>) -> bool {
    let mut phase = lock(&r.submits);
    if let Stage::Capturing(c) = &mut phase.stage && c.native_workload {
        c.omitted_resources.insert(source);
        c.refresh_slabs.entry(slab.id).or_insert_with(|| slab.clone());
        return true;
    }
    false
}

pub(super) fn queue_mapping(r: &Recorder, queue: u32, kind: i32, capture: impl FnOnce() -> Op, go: impl FnOnce()) {
    let mut phase = lock(&r.submits);
    if let Stage::Capturing(c) = &mut phase.stage && c.started {
        // UpdateTileMappings changes addressing without copying physical
        // bytes. Native preflight tracks which individual bytes were seeded
        // at the boundary or first written by an observed transfer.
        c.queue_trace.events.push(Event { queue, kind, op: capture() });
    }
    go();
}

fn snapshot_blocked(phase: &mut Phase) -> bool {
    if !matches!(phase.stage, Stage::Capturing(_)) {
        return false;
    }
    unresolved_waits(phase)
}

fn unresolved_waits(phase: &mut Phase) -> bool {
    // A snapshot drains its worker queues. An incomplete wait could depend on
    // a producer whose next call would be blocked by the recorder lock.
    // SAFETY: the list holds strong references to the fence objects.
    phase.pending_waits.retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
    !phase.pending_waits.is_empty()
}

/// A submission made by go, retaining its original queue even if the frame
/// snapshot cannot yet represent all of the work.
pub(super) enum SubmitData<'a> {
    None,
    Detile(&'a [crate::gpu_va::DetileDecision<'a>]),
    Upload(&'a ID3D12Resource, &'a [u8]),
}

pub(super) fn submit(
    r: &Recorder,
    id: u32,
    kind: i32,
    queue: &ID3D12CommandQueue,
    lists: &[*mut std::ffi::c_void],
    data: SubmitData<'_>,
    go: impl FnOnce(),
) {
    let mut phase = lock(&r.submits);
    phase.shadow_flights.retain(refresh::ShadowFlight::pending);
    let closed: Vec<_> = lists.iter().map(|&p| {
        r.list(p).filter(|state| state.kind == kind)?.closed()
    }).collect();
    let native = matches!(&phase.stage, Stage::Capturing(c) if c.native_workload);
    if kind != D3D12_COMMAND_LIST_TYPE_DIRECT.0 || native {
        let mut snapshots = Vec::new();
        let mut shadow_flight = None;
        if let Stage::Capturing(c) = &mut phase.stage {
            // Metadata only. Waiting here can prevent the producer of a
            // pending Queue::Wait from ever issuing its signal.
            let batch = if records_list_kind(kind) {
                let mut commands: Vec<_> = closed.iter().map(|list| list.as_ref()?.commands.clone()).collect();
                let views = if c.native_workload {
                    if let SubmitData::Upload(upload, bytes) = data
                        && let Err(error) = c.attach_upload(r, &mut commands, upload, bytes)
                    {
                        r.problem(&format!("private submission upload: {error:#}"));
                    }
                    match c.attach_shadow_copies(r, id, &closed, &mut commands) {
                        Ok(flight) => shadow_flight = flight,
                        Err(error) => r.problem(&format!("Shadow copy observation: {error:#}")),
                    }
                    if !c.refresh_slabs.is_empty() {
                        match c.refreshes_in(&commands) {
                            Ok(found) => snapshots = found,
                            Err(error) => r.problem(&error.to_string()),
                        }
                    }
                    c.descriptor_updates_at_submit(r)
                } else {
                    Vec::new()
                };
                let batch = c.append_submit(r, kind, &commands, Vec::new(), views);
                if c.native_workload && let SubmitData::Detile(decisions) = data {
                    for decision in decisions {
                        let id = r.resource(decision.upload.as_raw());
                        if !read(&r.resources).get(&id).is_some_and(|res| res.detile_metadata.load(Ordering::Acquire)) {
                            r.problem("unregistered detile upload supplied at Execute");
                            continue;
                        }
                        let first = c.detile_producers.insert(id);
                        c.queue_trace.detile_metadata.push((batch, id, decision.snapshot(first)));
                    }
                }
                if !c.native_workload && !lists.is_empty() {
                    r.problem("copy/compute commands were captured without matching resource and descriptor snapshots");
                }
                Some(batch)
            } else {
                if !lists.is_empty() {
                    r.problem_times("lists sent to an unsupported queue type are not in the capture", lists.len() as u64);
                }
                None
            };
            c.queue_trace.events.push(Event {
                queue: id, kind, op: Op::Execute { batch, lists: lists.len() as u32 }
            });
        }
        go();
        if let Some(flight) = shadow_flight {
            flight.issue(queue);
            phase.shadow_flights.push(flight);
        }
        if !snapshots.is_empty()
            && let Stage::Capturing(c) = &mut phase.stage
            && let Err(error) = refresh::mark_submission(queue, &mut c.refresh_fences, id, &c.worker.device, &snapshots)
        {
            r.problem(&format!("refresh readback marker failed: {error}"));
        }
        return;
    }
    if snapshot_blocked(&mut phase) {
        let why: Fault = "capture cannot drain queues with an unresolved GPU wait".into();
        stop(r, &mut phase, &*why);
    }
    phase.submits += 1;
    let whole = |c: &Option<ClosedList>| c.as_ref().is_some_and(|c| c.commands.is_some());
    phase.missing += lists.iter().zip(&closed).filter(|(p, c)| !whole(c) && r.knows(**p)).count() as u32;
    if let Stage::Capturing(c) = &mut phase.stage {
        let commands: Vec<Option<Arc<Vec<u8>>>> = closed.iter().map(|c| c.as_ref()?.commands.clone()).collect();
        let _ours = Ours::new();
        if c.worker.queue != *queue {
            r.problem("multiple direct queues encountered by the frame snapshot");
            c.queue_trace.events.push(Event {
                queue: id, kind, op: Op::Execute { batch: None, lists: lists.len() as u32 }
            });
        } else {
            let batch = c.submits.len() as u32;
            match c.submit(r, queue, &commands) {
                Ok(()) => c.queue_trace.events.push(Event {
                    queue: id, kind, op: Op::Execute { batch: Some(batch), lists: lists.len() as u32 }
                }),
                Err(e) => stop(r, &mut phase, &*e),
            }
        }
    }
    go();
    let mut states = lock(&r.states);
    for change in closed.iter().flatten().flat_map(|c| c.changes.iter()) {
        states.change(change);
    }
    states.decay();
}

/// Begin an explicit capture window for a closed GPU buffer graph. Take
/// its initial snapshot at the boundary, before any recorded queue work.
pub(super) fn begin_native_workload(r: &Recorder) -> anyhow::Result<()> {
    let mut phase = lock(&r.submits);
    anyhow::ensure!(matches!(phase.stage, Stage::Waiting | Stage::Armed(_)),
        "the recorder already has an active or completed capture");
    anyhow::ensure!(!unresolved_waits(&mut phase), "cannot snapshot with an unresolved GPU wait");
    let _ours = Ours::new();
    let mut capture = Capture::new(r, true).map_err(anyhow::Error::from_boxed)?;
    if let Err(e) = capture.start(r) {
        if capture.started {
            stop(r, &mut phase, &*e);
        }
        return Err(anyhow::Error::from_boxed(e));
    }
    capture.snapshot_initial_descriptors(r);
    phase.stage = Stage::Capturing(Box::new(capture));
    r.arm(true);
    Ok(())
}

/// Finish the archive without a GPU drain. A future producer of a recorded
/// Wait can already have been issued even if the Wait has not retired yet.
pub(super) fn finish_native_workload(r: &Recorder) -> anyhow::Result<()> {
    let mut phase = lock(&r.submits);
    let Stage::Capturing(c) = &mut phase.stage else {
        anyhow::bail!("no native workload capture is active");
    };
    anyhow::ensure!(c.native_workload, "the current capture is a presentation frame");
    anyhow::ensure!(!c.refresh_slabs.values().any(|slab| slab.pending()), "refresh snapshots are still pending");
    if let Err(e) = c.finish(r) {
        stop(r, &mut phase, &*e);
        return Err(anyhow::Error::from_boxed(e));
    }
    let capture = std::mem::replace(&mut phase.stage, Stage::Done);
    phase.pending_waits.clear();
    phase.shadow_flights.retain(refresh::ShadowFlight::pending);
    r.watching.store(false, Ordering::SeqCst);
    r.arm(false);
    let held = std::mem::take(&mut *lock(&r.held));
    drop(phase);
    drop((capture, held));
    Ok(())
}

/// The capture failed.
fn stop(r: &Recorder, phase: &mut Phase, e: &(dyn std::error::Error + Send + Sync)) {
    tracing::error!("frame recorder: the capture failed: {e}");
    let _ = std::fs::write(r.folder.join("failed.txt"), e.to_string());
    phase.stage = Stage::Done;
    phase.pending_waits.clear();
    r.watching.store(false, Ordering::SeqCst);
    r.arm(false);
    let held = std::mem::take(&mut *lock(&r.held));
    drop(held);
}

pub(super) fn present(r: &Recorder, texture: &ID3D12Resource, state: u32) {
    let mut phase = lock(&r.submits);
    if matches!(&phase.stage, Stage::Capturing(c) if c.native_workload) {
        r.problem("presentation inside a closed native buffer workload");
        return;
    }
    if snapshot_blocked(&mut phase) {
        let why: Fault = "capture cannot drain queues with an unresolved GPU wait".into();
        stop(r, &mut phase, &*why);
        return;
    }
    phase.presents += 1;
    let presents = phase.presents;
    let (submits, missing) = (
        std::mem::take(&mut phase.submits),
        std::mem::take(&mut phase.missing),
    );
    let mut finished = None;
    match &mut phase.stage {
        Stage::Waiting => {
            let due = match r.settings.at {
                At::Seconds(s) => r.began.elapsed().as_secs_f64() >= s,
                At::Frame(f) => presents >= f,
                At::Trigger => false,
            };
            if due || r.settings.folder.join("go").exists() {
                tracing::info!(presents, "frame recorder: lists are recorded from now on");
                r.arm(true);
                phase.stage = Stage::Armed(presents);
            }
        }
        Stage::Armed(since) => {
            let waited = presents - *since;
            let whole = submits > 0 && missing == 0;
            if waited >= 2 && (whole || waited > PATIENCE) {
                if !whole {
                    r.problem("no frame was found whose lists were all recorded");
                }
                tracing::info!(
                    presents,
                    waited,
                    "frame recorder: the next frame is captured"
                );
                match Capture::new(r, false) {
                    Ok(c) => phase.stage = Stage::Capturing(Box::new(c)),
                    Err(e) => stop(r, &mut phase, &*e),
                }
            }
        }
        Stage::Capturing(c) if c.started => {
            let _ours = Ours::new();
            let done = c.present(r, texture, state).and_then(|()| {
                if c.frame < r.settings.frames {
                    return Ok(false);
                }
                c.finish(r)?;
                Ok(true)
            });
            match done {
                Ok(false) => {}
                Ok(true) => {
                    phase.pending_waits.clear();
                    r.watching.store(false, Ordering::SeqCst);
                    r.arm(false);
                    if let Stage::Capturing(c) = std::mem::replace(&mut phase.stage, Stage::Done) {
                        finished = Some((c, std::mem::take(&mut *lock(&r.held))));
                    }
                }
                Err(e) => stop(r, &mut phase, &*e),
            }
        }
        // A frame without a submission: the next one.
        Stage::Capturing(_) | Stage::Done => {}
    }
    drop(phase);
    // What was kept alive goes without a lock held.
    drop(finished);
}

/// What a submission reads of buffers, by id: parts of them (copied from),
/// or all (read some other way).
#[derive(Default)]
struct Reads {
    all: HashSet<u32>,
    parts: HashMap<u32, Vec<(u64, u64)>>,
}

impl Reads {
    fn note(&mut self, cmds: &[Cmd]) {
        let (all, parts) = (&mut self.all, &mut self.parts);
        let mut whole = |va: &Va| {
            if let Va::At { res, .. } = va {
                all.insert(*res);
            }
        };
        for c in cmds {
            match c {
                Cmd::RootView { va, .. }
                | Cmd::BuildTriangleBlas { vertices: va, .. }
                | Cmd::IndexBuffer {
                    view: Some((va, _, _)),
                } => whole(va),
                Cmd::VertexBuffers {
                    views: Some(views), ..
                } => views.iter().for_each(|(va, _, _)| whole(va)),
                Cmd::Indirect { args, count, .. } => {
                    for res in [*args, *count] {
                        whole(&Va::At { res, offset: 0 });
                    }
                }
                Cmd::CopyResource { src, .. } => whole(&Va::At {
                    res: *src,
                    offset: 0,
                }),
                Cmd::CopyBuffer {
                    src, src_at, len, ..
                } => parts.entry(*src).or_default().push((*src_at, src_at + len)),
                Cmd::CopyTexture {
                    src:
                        Loc::Placed {
                            res,
                            offset,
                            size,
                            pitch,
                            ..
                        },
                    ..
                } => {
                    // At the most: compressed formats have fewer rows.
                    let len = u64::from(*pitch) * u64::from(size[1]) * u64::from(size[2].max(1));
                    parts.entry(*res).or_default().push((*offset, offset + len));
                }
                _ => {}
            }
        }
    }

    /// The whole pages read of a buffer of `size` bytes; `viewed` by a
    /// descriptor, all of it is.
    fn pages(&self, id: u32, size: usize, viewed: bool) -> Vec<(usize, usize)> {
        if viewed || self.all.contains(&id) {
            return vec![(0, size)];
        }
        let Some(parts) = self.parts.get(&id) else {
            return Vec::new();
        };
        let mut pages: Vec<(usize, usize)> = parts
            .iter()
            .map(|&(from, to)| {
                (
                    from as usize / PAGE * PAGE,
                    (to as usize).next_multiple_of(PAGE).min(size),
                )
            })
            .filter(|(from, to)| from < to)
            .collect();
        pages.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (from, to) in pages {
            match out.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => out.push((from, to)),
            }
        }
        out
    }
}

/// A buffer the CPU sees.
struct CpuBuffer {
    id: u32,
    /// Held by the recorder, not by this.
    res: std::mem::ManuallyDrop<ID3D12Resource>,
    /// Where it is read: its mapping, or the read-back copy of it.
    live: *const u8,
    /// The read-back buffer and the offset in it, for one that is slow to
    /// read.
    through: Option<(usize, u64)>,
    size: usize,
    /// What it held at the submission before (zeros before the first).
    kept: Vec<u8>,
}

// SAFETY: the mapping is of a buffer the struct holds.
unsafe impl Send for CpuBuffer {}
// SAFETY: as above; the mapping is only read.
unsafe impl Sync for CpuBuffer {}

struct Capture {
    worker: Worker,
    others: Vec<Worker>,
    native_workload: bool,
    /// Objects for which the archive has no initial backing. Hooks still
    /// record their real IDs. A native preflight reference without an observed
    /// replacement (such as an XMem transfer slab) is an error.
    omitted_resources: HashSet<u32>,
    /// Retain the origin even if an allocation dies before capture completion.
    native_list_internal: HashSet<u32>,
    refresh_slabs: BTreeMap<u32, Arc<Slab>>,
    refresh_fences: BTreeMap<u32, (ID3D12Fence, u64)>,
    detile_producers: HashSet<u32>,
    private_uploads: Vec<wire::Resource>,
    problems_before: BTreeMap<String, u64>,
    started: bool,
    frame: u32,
    states: States,
    idle: HashSet<u32>,
    heaps: Vec<(Arc<Heap>, Vec<(u32, u32, Slot)>)>,
    contents: Vec<Content>,
    buffers: Vec<CpuBuffer>,
    known: HashSet<u32>,
    /// Resources descriptors name, or named during the frame.
    viewed: HashSet<u32>,
    /// Read-back buffers for the slow ones: the buffer, its mapping, size,
    /// and how much of it is taken.
    blocks: Vec<(ID3D12Resource, usize, u64, u64)>,
    deltas: File,
    delta_at: AtomicU64,
    lists: Vec<(i32, Arc<Vec<u8>>)>,
    submits: Vec<wire::Submit>,
    presents: Vec<wire::Present>,
    present_file: File,
    present_at: u64,
    calls: Vec<(String, u64)>,
    queue_trace: Trace,
    fences: Vec<ID3D12Fence>,
    began: Instant,
    took: BTreeMap<&'static str, std::time::Duration>,
}

impl Capture {
    fn fence(&mut self, r: &Recorder, fence: &ID3D12Fence) -> u32 {
        if let Some(id) = self.fences.iter().position(|f| f == fence) {
            return id as u32;
        }
        let id = self.fences.len() as u32;
        self.fences.push(fence.clone());
        // The frame-start drain completed pre-capture GPU producers. This
        // is the first recorded operation on the fence, before issuing it.
        // Shared or unhooked fences can change through unobserved producers.
        if super::record::observes_fence(fence) {
            // SAFETY: the recorder retains a reference to this live fence.
            let value = unsafe { fence.GetCompletedValue() };
            if value != u64::MAX {
                self.queue_trace.initial_fences.push((id, value));
            } else {
                r.problem("device removed while reading a queue fence baseline");
            }
        } else {
            r.problem("queue fence operation observed on a shared or unhooked fence");
        }
        id
    }

    fn new(r: &Recorder, native_workload: bool) -> Result<Capture, Fault> {
        let _ours = Ours::new();
        let device = r.device().ok_or("no device")?;
        let queues = lock(&r.queues).clone();
        let direct = queues
            .iter()
            .find(|q| q.1 == D3D12_COMMAND_LIST_TYPE_DIRECT.0)
            .ok_or("no drawing queue")?;
        let mut others = Vec::new();
        for (queue, _) in queues.iter().filter(|q| q.0 != direct.0) {
            others.push(Worker::new(&device, queue)?);
        }
        let mut calls = not_recorded_calls();
        // An armed recorder can retain lists closed before the boundary.
        // Their unsupported commands must remain visible to preflight.
        let problems_before = if native_workload && !r.armed() {
            r.problem_counts()
        } else {
            if native_workload {
                for (_, count) in &mut calls { *count = 0; }
            }
            BTreeMap::new()
        };
        Ok(Capture {
            worker: Worker::new(&device, &direct.0)?,
            others,
            native_workload,
            omitted_resources: HashSet::new(),
            native_list_internal: HashSet::new(),
            refresh_slabs: BTreeMap::new(),
            refresh_fences: BTreeMap::new(),
            detile_producers: HashSet::new(),
            private_uploads: Vec::new(),
            problems_before,
            started: false,
            frame: 0,
            states: States::default(),
            idle: HashSet::new(),
            heaps: Vec::new(),
            contents: Vec::new(),
            buffers: Vec::new(),
            known: HashSet::new(),
            viewed: HashSet::new(),
            blocks: Vec::new(),
            deltas: File::create(r.folder.join("deltas.bin"))?,
            delta_at: AtomicU64::new(0),
            lists: Vec::new(),
            submits: Vec::new(),
            presents: Vec::new(),
            present_file: File::create(r.folder.join("present.bin"))?,
            present_at: 0,
            calls,
            queue_trace: Trace::default(),
            fences: Vec::new(),
            began: Instant::now(),
            took: BTreeMap::new(),
        })
    }

    fn timed<T>(
        &mut self,
        what: &'static str,
        f: impl FnOnce(&mut Self) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        let began = Instant::now();
        let out = f(self);
        *self.took.entry(what).or_default() += began.elapsed();
        out
    }

    /// Before the first submission of the frame: what the card holds.
    fn start(&mut self, r: &Recorder) -> Result<(), Fault> {
        let mut bindings = None;
        if self.native_workload {
            let resources = read(&r.resources);
            if resources.values().any(|res| matches!(res.place, Place::Reserved {})) {
                bindings = Some(crate::gpu_va::capture_bindings().map_err(anyhow::Error::into_boxed_dyn_error)?);
            }
            let mut imports = HashSet::new();
            let supported = |res: &Res| matches!(res.place, Place::Reserved {}) && res.is_buffer()
                && matches!(D3D12_RESOURCE_FLAGS(res.desc.flags), D3D12_RESOURCE_FLAG_NONE | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if let Some(bindings) = &bindings {
                for res in resources.values().filter(|res| supported(res)) {
                    let Some(tiles) = bindings.tiles(&res.object()).map_err(anyhow::Error::into_boxed_dyn_error)? else {
                        self.omitted_resources.insert(res.id);
                        continue;
                    };
                    for tile in tiles {
                        let heap = r.captured_heap(&tile.heap).ok_or("initial backing heap was not captured at creation")?;
                        self.queue_trace.initial_tiles.push([res.id, tile.tile, heap, tile.index]);
                        imports.extend(tile.imported_source);
                    }
                }
            }
            for res in resources.values().filter(|res| !supported(res)) {
                if res.native_list_internal {
                    self.omitted_resources.insert(res.id);
                    self.native_list_internal.insert(res.id);
                    continue;
                }
                if res.detile_metadata.load(Ordering::Acquire) || res.detile_texture.load(Ordering::Acquire) {
                    continue;
                }
                if matches!(res.place, Place::Placed { .. }) && imports.contains(&res.ptr) {
                    // This window captures device-local bytes. A later upload
                    // or mirror through an omitted CPU import fails preflight.
                    self.omitted_resources.insert(res.id);
                    continue;
                }
                let gpu_only = matches!(&res.place, Place::Committed { props, .. }
                    if matches!(D3D12_HEAP_TYPE(props.kind), D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_READBACK));
                let supported_texture = super::native::texture_snapshot_candidate(&res.desc, &res.place) || res.producer_defined_depth();
                if !supported_texture && (!res.is_buffer() || !gpu_only || res.made_in == super::rt::AS_STATE) {
                    // This is the live device, which can retain resources
                    // from unrelated workloads. Only the closed graph's
                    // actual references need initial contents. Keep the
                    // recorder identity so preflight can reject a use of
                    // omitted contents, even if its descriptor was bound
                    // several submissions after the snapshot.
                    tracing::debug!(resource = res.id, place = ?res.place, dimension = res.desc.dimension,
                        bytes = res.desc.width, "native capture omitted initial resource outside its snapshot contract");
                    self.omitted_resources.insert(res.id);
                }
            }
            self.queue_trace.initial_tiles.sort_unstable();
        }
        self.began = Instant::now();
        r.watching.store(true, Ordering::SeqCst);
        self.started = true;
        for (queue, _) in lock(&r.queues).iter().filter(|(queue, _)| *queue != self.worker.queue) {
            if self.others.iter().all(|worker| worker.queue != *queue) {
                self.others.push(Worker::new(&self.worker.device, queue)?);
            }
        }
        self.worker.idle()?;
        for w in &mut self.others {
            w.idle()?;
        }
        let mut all: Vec<Arc<Res>> = Vec::new();
        {
            let live = read(&r.resources);
            let mut held = lock(&r.held);
            for res in live.values().filter(|res| !res.late && !self.omitted_resources.contains(&res.id)) {
                let object = res.object();
                // SAFETY: a live resource, or one whose end waits for the
                // lock held here (`Recorder::gone`): the count tells which.
                let count = unsafe {
                    (Interface::vtable(&*object)
                        .base__
                        .base__
                        .base__
                        .base__
                        .AddRef)(object.as_raw())
                };
                if count <= 1 {
                    // Dying: the reference does not bring it back, and
                    // giving it back would end it a second time.
                    continue;
                }
                // SAFETY: the reference just taken. (The count does not tell
                // all that are dying: `Recorder::gone` takes those out.)
                held.insert(res.id, unsafe { ID3D12Resource::from_raw(object.as_raw()) });
                all.push(res.clone());
            }
        }
        all.sort_by_key(|res| res.id);
        self.states = lock(&r.states).clone();
        self.idle = self.find_idle(&all);
        if self.native_workload {
            all.retain(|res| {
                if res.detile_metadata.load(Ordering::Acquire) || res.detile_scratch.load(Ordering::Acquire)
                    || res.detile_texture.load(Ordering::Acquire) || res.layout_scratch.get().is_some()
                {
                    return false;
                }
                let produced = res.producer_defined_depth();
                if (super::native::texture_snapshot_candidate(&res.desc, &res.place) || produced)
                    && self.states.get(res.id).is_none_or(|states| states.iter().any(|&state| state != COMMON))
                {
                    tracing::debug!(resource = res.id, "native texture snapshot requires a recorded COMMON entry state");
                    self.omitted_resources.insert(res.id);
                    return false;
                }
                !produced
            });
        }
        self.timed("contents of the card's memory", |c| c.snapshot(r, &all))?;
        drop(bindings);
        Ok(())
    }

    /// Of placed resources that overlap, those that are not the one used
    /// last.
    fn find_idle(&self, all: &[Arc<Res>]) -> HashSet<u32> {
        let mut heaps: HashMap<u32, Vec<(u64, u64, u64, u32)>> = HashMap::new();
        for res in all {
            if let Place::Placed { heap, offset } = res.place {
                // SAFETY: a plain query.
                let info = unsafe {
                    self.worker
                        .device
                        .GetResourceAllocationInfo(0, &[gpu::to_desc(&res.desc)])
                };
                let size = if info.SizeInBytes == u64::MAX {
                    res.desc.width
                } else {
                    info.SizeInBytes
                };
                let used = self.states.used.get(&res.id).copied().unwrap_or(0);
                heaps
                    .entry(heap)
                    .or_default()
                    .push((used, offset, offset + size, res.id));
            }
        }
        let mut idle = HashSet::new();
        for (_, mut list) in heaps {
            list.sort_by(|a, b| b.cmp(a));
            let mut taken: BTreeMap<u64, u64> = BTreeMap::new();
            for (_, from, to, id) in list {
                let overlaps = taken
                    .range(..to)
                    .next_back()
                    .is_some_and(|(_, &end)| end > from);
                if overlaps {
                    idle.insert(id);
                } else {
                    taken.insert(from, to);
                }
            }
        }
        idle
    }

    fn snapshot(&mut self, r: &Recorder, all: &[Arc<Res>]) -> Result<(), Fault> {
        let device = self.worker.device.clone();
        let mut pieces: Vec<Piece> = Vec::new();
        let mut seen_tiles = HashSet::new();
        let resources: BTreeMap<_, _> = all.iter().map(|r| (r.id, r)).collect();
        for &[res, tile, heap, index] in &self.queue_trace.initial_tiles {
            if seen_tiles.insert((heap, index)) {
                let res = resources.get(&res).ok_or("initial reservation retired at the capture boundary")?;
                let len = crate::pagebuf::TILE;
                pieces.push(Piece { res: (*res).clone(), first: u64::from(tile) * len, count: 1, len, at: 0 });
            }
        }
        for res in all.iter().filter(|res| res.seen == Seen::No) {
            if matches!(res.place, Place::BackBuffer {} | Place::Reserved {}) || self.idle.contains(&res.id) {
                continue;
            }
            // Native AS storage is opaque. It has no ordinary byte snapshot;
            // covered operations reconstruct it from geometry on replay.
            if res.made_in == super::rt::AS_STATE {
                continue;
            }
            if res.is_buffer() {
                let mut at = 0;
                while at < res.desc.width {
                    let len = PIECE.min(res.desc.width - at);
                    pieces.push(Piece {
                        res: res.clone(),
                        first: at,
                        count: 1,
                        len,
                        at: 0,
                    });
                    at += len;
                }
                continue;
            }
            if res.desc.samples[0] > 1 {
                r.problem("contents of multisampled textures are not in the capture");
                continue;
            }
            let desc = gpu::to_desc(&res.desc);
            let (_, total) = gpu::footprints(&device, &desc, 0, res.subs);
            if total == u64::MAX {
                r.problem("contents of a texture without a copyable layout are not in the capture");
            } else if total <= STAGING {
                pieces.push(Piece {
                    res: res.clone(),
                    first: 0,
                    count: res.subs,
                    len: total,
                    at: 0,
                });
            } else {
                for sub in 0..res.subs {
                    let (_, len) = gpu::footprints(&device, &desc, sub, 1);
                    if len <= STAGING {
                        pieces.push(Piece {
                            res: res.clone(),
                            first: u64::from(sub),
                            count: 1,
                            len,
                            at: 0,
                        });
                    } else {
                        r.problem(
                            "contents of a texture level of over 256 MB are not in the capture",
                        );
                    }
                }
            }
        }
        // Into batches, one read-back buffer each.
        let mut batches: Vec<Vec<Piece>> = vec![Vec::new()];
        let mut at = 0u64;
        for mut p in pieces {
            at = at.next_multiple_of(512);
            if at + p.len > STAGING {
                batches.push(Vec::new());
                at = 0;
            }
            p.at = at;
            at += p.len;
            if let Some(b) = batches.last_mut() {
                b.push(p);
            }
        }
        let mut stagings = Vec::new();
        let staging_size = batches.iter().filter_map(|batch| batch.last().map(|p| p.at + p.len)).max().unwrap_or(0);
        for _ in 0..STAGINGS.min(batches.iter().filter(|batch| !batch.is_empty()).count()) {
            stagings.push(gpu::buffer(
                &device,
                D3D12_HEAP_TYPE_READBACK,
                staging_size,
                D3D12_RESOURCE_FLAG_NONE,
            )?);
        }
        let file = File::create(r.folder.join("contents.bin"))?;
        let end = AtomicU64::new(0);
        let contents: std::sync::Mutex<Vec<Content>> = std::sync::Mutex::default();
        let failed: std::sync::Mutex<Option<std::io::Error>> = std::sync::Mutex::default();
        let (todo, work) = std::sync::mpsc::channel::<(usize, Vec<Piece>)>();
        let work = std::sync::Mutex::new(work);
        let (free, freed) = std::sync::mpsc::channel::<usize>();
        for i in 0..stagings.len() {
            free.send(i)?;
        }
        let maps: Vec<usize> = stagings.iter().map(|s| s.1 as usize).collect();
        std::thread::scope(|scope| -> Result<(), Fault> {
            for _ in 0..stagings.len() {
                let (work, free, maps, file, end, contents, failed) =
                    (&work, free.clone(), &maps, &file, &end, &contents, &failed);
                scope.spawn(move || {
                    loop {
                        let next = lock(work).recv();
                        let Ok((i, pieces)) = next else { break };
                        for p in pieces {
                            // SAFETY: inside the buffer's mapping; the copy
                            // into it has run.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(
                                    (maps[i] + p.at as usize) as *const u8,
                                    p.len as usize,
                                )
                            };
                            let at = if zero(bytes) {
                                ZERO
                            } else {
                                end.fetch_add(p.len, Ordering::Relaxed)
                            };
                            if at != ZERO
                                && let Err(e) = write_at(file, bytes, at)
                            {
                                lock(failed).get_or_insert(e);
                            }
                            lock(contents).push(Content {
                                res: p.res.id,
                                first: p.first,
                                count: p.count,
                                len: p.len,
                                file: at,
                            });
                        }
                        let _ = free.send(i);
                    }
                });
            }
            // Moved in: the writers end when it goes.
            let todo = todo;
            for mut pieces in batches {
                {
                    let held = lock(&r.held);
                    pieces.retain(|p| held.contains_key(&p.res.id));
                }
                if pieces.is_empty() {
                    continue;
                }
                let i = freed.recv()?;
                let value = self
                    .worker
                    .send(|list| copy_out(&device, list, &self.states, &pieces, &stagings[i].0))?;
                self.worker.wait(value)?;
                todo.send((i, pieces))?;
            }
            Ok(())
        })?;
        if let Some(e) = lock(&failed).take() {
            return Err(e.into());
        }
        self.contents = contents.into_inner().unwrap_or_else(|e| e.into_inner());
        Ok(())
    }

    /// Buffers the CPU sees that were not known yet.
    fn new_buffers(&mut self, r: &Recorder) -> Result<(), Fault> {
        let fresh: Vec<Arc<Res>> = read(&r.resources)
            .values()
            .filter(|res| {
                matches!(res.seen, Seen::Cached | Seen::Combined) && !self.known.contains(&res.id)
            })
            .cloned()
            .collect();
        for res in fresh {
            self.known.insert(res.id);
            if !res.is_buffer() {
                r.problem("contents of textures in memory the CPU sees are not in the capture");
                continue;
            }
            // Those alive at the start are held, those made since too; what
            // is not is dying.
            if !lock(&r.held).contains_key(&res.id) {
                continue;
            }
            let object = res.object();
            let size = res.desc.width as usize;
            let (live, through) = if res.seen == Seen::Cached {
                let mut data = std::ptr::null_mut();
                // SAFETY: a live buffer in memory the CPU sees.
                unsafe { object.Map(0, None, Some(&mut data))? };
                (data.cast::<u8>().cast_const(), None)
            } else {
                let room = self.blocks.iter().position(|b| b.3 + size as u64 <= b.2);
                let i = match room {
                    Some(i) => i,
                    None => {
                        let len = STAGING.max(size as u64);
                        let (b, data) = gpu::buffer(
                            &self.worker.device,
                            D3D12_HEAP_TYPE_READBACK,
                            len,
                            D3D12_RESOURCE_FLAG_NONE,
                        )?;
                        self.blocks.push((b, data as usize, len, 0));
                        self.blocks.len() - 1
                    }
                };
                let b = &mut self.blocks[i];
                let at = b.3;
                b.3 = (at + size as u64).next_multiple_of(256);
                ((b.1 + at as usize) as *const u8, Some((i, at)))
            };
            self.buffers.push(CpuBuffer {
                id: res.id,
                res: object,
                live,
                through,
                size,
                kept: vec![0; size],
            });
        }
        Ok(())
    }

    /// What changed in the buffers the CPU sees, of what a submission reads
    /// of them, since they were last looked at (the first time: what is not
    /// zero).
    fn changed(&mut self, r: &Recorder, reads: &Reads) -> Result<Vec<Delta>, Fault> {
        self.new_buffers(r)?;
        {
            let held = lock(&r.held);
            self.buffers.retain(|b| held.contains_key(&b.id));
        }
        let parts: Vec<(usize, usize, usize)> = self
            .buffers
            .iter()
            .enumerate()
            .flat_map(|(i, b)| {
                reads
                    .pages(b.id, b.size, self.viewed.contains(&b.id))
                    .into_iter()
                    .map(move |(from, to)| (i, from, to))
            })
            .collect();
        if parts.iter().any(|p| self.buffers[p.0].through.is_some()) {
            let (buffers, blocks) = (&self.buffers, &self.blocks);
            self.worker.run(|list| {
                for &(i, from, to) in &parts {
                    let b = &buffers[i];
                    if let Some((block, at)) = b.through {
                        // SAFETY: an open list and live buffers.
                        unsafe {
                            list.CopyBufferRegion(
                                &blocks[block].0,
                                at + from as u64,
                                &*b.res,
                                from as u64,
                                (to - from) as u64,
                            )
                        };
                    }
                }
            })?;
        }
        let chunks: Vec<(usize, usize, usize)> = parts
            .iter()
            .flat_map(|&(i, from, to)| {
                (from..to)
                    .step_by(CHUNK)
                    .map(move |at| (i, at, CHUNK.min(to - at)))
            })
            .collect();
        // Each chunk is one thread's; threads share what is kept by parts.
        struct Kept(*mut u8);
        // SAFETY: parts of it are used by one thread each.
        unsafe impl Sync for Kept {}
        let kept: Vec<Kept> = self
            .buffers
            .iter_mut()
            .map(|b| Kept(b.kept.as_mut_ptr()))
            .collect();
        let next = AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<Delta>> = std::sync::Mutex::default();
        let failed: std::sync::Mutex<Option<std::io::Error>> = std::sync::Mutex::default();
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 2)
            .clamp(1, 16)
            .min(chunks.len().max(1));
        let (buffers, file, end) = (&self.buffers, &self.deltas, &self.delta_at);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(b, at, len)) = chunks.get(i) else {
                            break;
                        };
                        // SAFETY: a chunk of the buffer's memory (it may
                        // change meanwhile: what is kept is what was read)
                        // and of what is kept, which no other thread has.
                        let runs = unsafe {
                            changed_runs(buffers[b].live.add(at), kept[b].0.add(at), len)
                        };
                        for (from, to) in runs {
                            // SAFETY: as above.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(kept[b].0.add(at + from), to - from)
                            };
                            let file_at = end.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            if let Err(e) = write_at(file, bytes, file_at) {
                                lock(&failed).get_or_insert(e);
                            }
                            mine.push(Delta {
                                res: buffers[b].id,
                                at: (at + from) as u64,
                                len: bytes.len() as u64,
                                file: file_at,
                            });
                        }
                    }
                    lock(&out).extend(mine);
                });
            }
        });
        if let Some(e) = lock(&failed).take() {
            return Err(e.into());
        }
        let mut out = out.into_inner().unwrap_or_else(|e| e.into_inner());
        out.sort_by_key(|d| (d.res, d.at));
        Ok(out)
    }

    fn submit(
        &mut self,
        r: &Recorder,
        _queue: &ID3D12CommandQueue,
        lists: &[Option<Arc<Vec<u8>>>],
    ) -> Result<(), Fault> {
        let first = !self.started;
        if first {
            self.start(r)?;
        } else {
            self.timed("waiting for the card", |c| Ok(c.worker.idle()?))?;
        }
        // Descriptors first: what they name is looked at below.
        let views = if first {
            self.snapshot_initial_descriptors(r);
            Vec::new()
        } else {
            self.descriptor_updates_at_submit(r)
        };
        let mut reads = Reads::default();
        for l in lists.iter().flatten() {
            reads.note(&Cmd::all(l)?);
        }
        let deltas = self.timed("what the CPU changed", |c| c.changed(r, &reads))?;
        self.append_submit(r, D3D12_COMMAND_LIST_TYPE_DIRECT.0, lists, deltas, views);
        Ok(())
    }

    fn refreshes_in(&self, lists: &[Option<Arc<Vec<u8>>>]) -> anyhow::Result<Vec<Arc<Slab>>> {
        let mut submitted = HashSet::new();
        let mut snapshots = Vec::new();
        for list in lists.iter().flatten() {
            let mut in_list = HashSet::new();
            for command in Cmd::all(list)? {
                if let Cmd::CopyBuffer { src, dst, .. } = command {
                    for id in [src, dst] {
                        if let Some(slab) = self.refresh_slabs.get(&id) && in_list.insert(id) {
                            anyhow::ensure!(!slab.assigned() && submitted.insert(id), "an observed XMem transfer list was executed twice");
                            snapshots.push(slab.clone());
                        }
                    }
                }
            }
        }
        Ok(snapshots)
    }

    /// The live prelude owns this CPU upload until its flight retires.
    /// A pooled native allocation can carry different data in each Execute.
    fn attach_upload(
        &mut self, r: &Recorder, lists: &mut [Option<Arc<Vec<u8>>>],
        upload: &ID3D12Resource, bytes: &[u8],
    ) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let source = r.resource(upload.as_raw());
        let width = bytes.len() as u64;
        let target = r.id();
        let mut referenced = false;
        for list in lists.iter_mut().flatten() {
            let mut rewritten = Vec::new();
            let mut changed = false;
            for mut command in Cmd::all(list)? {
                match &mut command {
                    Cmd::CopyBuffer { src, src_at, len, .. } if *src == source => {
                        ensure!(src_at.checked_add(*len).is_some_and(|end| end <= width),
                            "copy exceeds the sealed source upload");
                        *src = target;
                        changed = true;
                    }
                    Cmd::RootView { graphics: false, kind: slot::SRV, va: Va::At { res, offset }, .. }
                        if *res == source => {
                        ensure!(*offset < width, "SRV starts outside the sealed source upload");
                        *res = target;
                        changed = true;
                    }
                    _ => {}
                }
                command.put(&mut rewritten);
            }
            if changed {
                *list = Arc::new(rewritten);
                referenced = true;
            }
        }
        if !referenced { return Ok(()); }
        let live = read(&r.resources).get(&source).cloned().context("missing sealed source upload")?;
        ensure!(width <= live.desc.width && live.is_buffer(), "invalid sealed source upload extent");
        let state = D3D12_RESOURCE_STATE_GENERIC_READ.0;
        let file = std::fs::OpenOptions::new().write(true).open(r.folder.join("contents.bin"))?;
        let at = file.metadata()?.len();
        write_at(&file, bytes, at)?;
        self.contents.push(Content { res: target, first: 0, count: 0, len: width, file: at });
        self.private_uploads.push(wire::Resource {
            id: target,
            place: Place::Committed { props: wire::HeapProps {
                kind: D3D12_HEAP_TYPE_UPLOAD.0, cpu: 0, pool: 0,
            }, flags: 0 },
            desc: gpu::from_desc(&gpu::buffer_desc(width, D3D12_RESOURCE_FLAG_NONE)),
            made_in: state, state: vec![state as u32], clear: None, idle: false, late: false,
            name: format!("sealed upload from resource {source}"),
        });
        self.omitted_resources.insert(source);
        Ok(())
    }

    fn attach_shadow_copies(
        &mut self, r: &Recorder, queue: u32, closed: &[Option<ClosedList>], commands: &mut [Option<Arc<Vec<u8>>>],
    ) -> anyhow::Result<Option<refresh::ShadowFlight>> {
        use anyhow::{Context, ensure};
        let mut sites = HashSet::new();
        for site in closed.iter().flatten().flat_map(|list| list.shadow_copies.iter()) {
            ensure!(sites.insert(site.identity()), "one Shadow copy observation occurs twice in the same Execute batch");
            ensure!(site.claim_queue(queue), "a Shadow copy observation was reused on another native queue");
        }
        let mut copies = Vec::with_capacity(sites.len());
        for (closed, commands) in closed.iter().zip(commands) {
            let Some(closed) = closed.as_ref().filter(|list| !list.shadow_copies.is_empty()) else { continue };
            let original = commands.as_ref().context("Shadow copy observation has no closed recording")?;
            let mut rewritten = Vec::with_capacity(original.len());
            let mut first = 0;
            for site in closed.shadow_copies.iter() {
                let Cmd::CopyBuffer { dst, dst_at, src, len, .. } = site.command else {
                    anyhow::bail!("Shadow copy observation has invalid operands");
                };
                let mut expected = Vec::new();
                site.command.put(&mut expected);
                let end = site.offset.checked_add(expected.len()).context("Shadow copy recording range overflows")?;
                ensure!(site.offset >= first && original.get(site.offset..end) == Some(expected.as_slice()),
                    "Shadow copy observation does not match the recorded CopyBufferRegion");
                let copy = site.readback(r, &self.worker.device, len)?;
                rewritten.extend_from_slice(&original[first..site.offset]);
                Cmd::CopyBuffer { dst, dst_at, src: copy.slab.id, src_at: 0, len }.put(&mut rewritten);
                first = end;
                self.omitted_resources.insert(src);
                self.refresh_slabs.insert(copy.slab.id, copy.slab.clone());
                copies.push(copy);
            }
            rewritten.extend_from_slice(&original[first..]);
            *commands = Some(Arc::new(rewritten));
        }
        refresh::ShadowFlight::record(&self.worker.device, copies).context("recording the Shadow readback tail")
    }

    fn append_submit(
        &mut self,
        r: &Recorder,
        kind: i32,
        lists: &[Option<Arc<Vec<u8>>>],
        deltas: Vec<Delta>,
        views: Vec<(u32, u32, Slot)>,
    ) -> u32 {
        let mut numbers = Vec::with_capacity(lists.len());
        for l in lists {
            numbers.push(match l {
                None => {
                    r.problem(
                        "a list was submitted that was not recorded whole: its work is missing",
                    );
                    MISSING
                }
                Some(commands) => match self
                    .lists
                    .iter()
                    .position(|(existing_kind, have)| *existing_kind == kind && Arc::ptr_eq(have, commands))
                {
                    Some(i) => i as u32,
                    None => {
                        self.lists.push((kind, commands.clone()));
                        self.lists.len() as u32 - 1
                    }
                },
            });
        }
        let batch = self.submits.len() as u32;
        self.submits.push(wire::Submit {
            frame: self.frame,
            lists: numbers,
            deltas,
            views,
        });
        batch
    }

    fn present(&mut self, r: &Recorder, texture: &ID3D12Resource, state: u32) -> Result<(), Fault> {
        self.worker.idle()?;
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let (f, total) = gpu::footprints(&self.worker.device, &desc, 0, 1);
        let (back, data) = gpu::buffer(
            &self.worker.device,
            D3D12_HEAP_TYPE_READBACK,
            total,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        self.worker
            .run(|list| read_sub(list, texture, 0, state, &back, f[0]))?;
        // SAFETY: the buffer's mapping; the copy into it has run.
        let bytes = unsafe { std::slice::from_raw_parts(data, total as usize) };
        write_at(&self.present_file, bytes, self.present_at)?;
        let id = r.resource(texture.as_raw());
        let (width, height, pitch) = (desc.Width as u32, desc.Height, f[0].Footprint.RowPitch);
        self.presents.push(wire::Present {
            submits: self.submits.len() as u32,
            res: id,
            width,
            height,
            format: desc.Format.0,
            pitch,
            file: self.present_at,
        });
        self.present_at += total;
        match gpu::rgb(width, height, pitch, desc.Format.0, bytes) {
            Some(rgb) => std::fs::write(
                r.folder.join(format!("frame-{}.png", self.frame)),
                crate::capture::png(width, height, &rgb),
            )?,
            None => r.problem("the presented format is not shown in a PNG"),
        }
        self.frame += 1;
        Ok(())
    }

    /// Writes `frame.bin`.
    fn finish(&mut self, r: &Recorder) -> Result<(), Fault> {
        if !self.refresh_slabs.is_empty() {
            let gaps = r.problems_since(&self.problems_before);
            if !gaps.is_empty() {
                // A failed observation can leave a stale completion marker
                // while the actual queue still writes the diagnostic slab.
                return Err(format!("cannot read XMem observations from an incomplete capture: {}", gaps.join("; ")).into());
            }
        }
        let mut resources = std::mem::take(&mut self.private_uploads);
        let snapshotted: HashSet<_> = self.contents.iter().map(|entry| entry.res).collect();
        let mut ordinary_imports = HashMap::new();
        let mut immutable_layouts = Vec::new();
        {
            let names = lock(&r.names);
            let metadata: HashSet<_> = self.queue_trace.detile_metadata.iter().map(|(_, res, _)| *res).collect();
            for res in read(&r.resources).values() {
                // Keep a device-local spare already snapshotted at the
                // boundary. Other unclaimed spares cannot have live uses.
                if self.native_workload && (res.native_list_internal
                    || res.unclaimed_ahead.load(Ordering::Acquire) && !snapshotted.contains(&res.id))
                {
                    self.native_list_internal.insert(res.id);
                    self.omitted_resources.insert(res.id);
                    continue;
                }
                if self.native_workload && res.descriptor_metadata.load(Ordering::Acquire) {
                    if metadata.contains(&res.id) || res.detile_metadata.load(Ordering::Acquire)
                        || res.detile_scratch.load(Ordering::Acquire) || res.detile_texture.load(Ordering::Acquire)
                        || res.immutable_layout.get().is_some()
                        || res.layout_scratch.get().is_some()
                        || self.contents.iter().any(|content| content.res == res.id)
                    {
                        return Err(format!("descriptor metadata {} conflicts with captured contents or detile resources", res.id).into());
                    }
                    // This is a private allocation, not part of a shared or placed heap.
                    // Keep all captured operands; preflight rejects any use of its missing ID.
                    continue;
                }
                let immutable_layout = self.native_workload && res.immutable_layout.get().is_some();
                if self.omitted_resources.contains(&res.id) && !immutable_layout
                    || self.native_workload && res.detile_metadata.load(Ordering::Acquire) && !metadata.contains(&res.id)
                {
                    continue;
                }
                if self.native_workload && res.late && res.ordinary_page_import.load(Ordering::Acquire) {
                    let Place::Placed { heap, .. } = res.place else {
                        return Err("ordinary XMem page import lost its placement".into());
                    };
                    ordinary_imports.insert(res.id, heap);
                    self.omitted_resources.insert(res.id);
                    continue;
                }
                if self.native_workload && res.detile_scratch.load(Ordering::Acquire) {
                    self.queue_trace.detile_scratch.push(res.id);
                }
                if self.native_workload && res.detile_texture.load(Ordering::Acquire) {
                    self.queue_trace.detile_textures.push(res.id);
                }
                if immutable_layout {
                    immutable_layouts.push(res.clone());
                }
                if self.native_workload && let Some(&(layout, retile)) = res.layout_scratch.get() {
                    self.queue_trace.layout_scratch.push((res.id, layout, retile));
                }
                let state = match (res.is_buffer(), res.late) {
                    (true, _) if immutable_layout => vec![res.made_in as u32],
                    (true, _) if res.made_in == super::rt::AS_STATE => vec![res.made_in as u32],
                    (true, _) if let Place::Committed { props, .. } = &res.place =>
                        vec![gpu::buffer_initial_state(D3D12_HEAP_TYPE(props.kind)).0 as u32],
                    (true, _) => vec![COMMON],
                    (_, true) => vec![res.made_in as u32],
                    _ => self.states.get(res.id).unwrap_or(vec![COMMON]),
                };
                resources.push(wire::Resource {
                    id: res.id,
                    place: res.place.clone(),
                    desc: res.desc.clone(),
                    made_in: res.made_in,
                    clear: res.clear,
                    state,
                    idle: self.idle.contains(&res.id),
                    late: res.late,
                    name: names.get(&res.id).cloned().unwrap_or_default(),
                });
            }
        }
        self.queue_trace.detile_scratch.sort_unstable();
        self.queue_trace.detile_textures.sort_unstable();
        self.queue_trace.layout_scratch.sort_unstable();
        if !immutable_layouts.is_empty() || self.refresh_slabs.values().any(|slab| slab.assigned()) {
            let file = std::fs::OpenOptions::new().write(true).open(r.folder.join("contents.bin"))?;
            let mut end = file.metadata()?.len();
            immutable_layouts.sort_unstable_by_key(|res| res.id);
            for res in immutable_layouts {
                let (pso, bytes) = res.immutable_layout.get().ok_or("immutable detile layout registration disappeared")?;
                write_at(&file, bytes, end)?;
                self.contents.push(Content { res: res.id, first: 0, count: 1, len: bytes.len() as u64, file: end });
                self.queue_trace.immutable_layouts.push((res.id, *pso, *blake3::hash(bytes).as_bytes()));
                end += bytes.len() as u64;
            }
            for slab in self.refresh_slabs.values().filter(|slab| slab.assigned()) {
                let bytes = slab.bytes().map_err(anyhow::Error::into_boxed_dyn_error)?;
                match slab.direction {
                    refresh::Direction::Refresh => {
                        write_at(&file, bytes, end)?;
                        self.contents.push(Content { res: slab.id, first: 0, count: 1, len: bytes.len() as u64, file: end });
                        end += bytes.len() as u64;
                    }
                    refresh::Direction::Mirror => self.queue_trace.mirror_hashes.push((slab.id, *blake3::hash(bytes).as_bytes())),
                }
                resources.push(slab.resource());
            }
        }
        resources.sort_by_key(|res| res.id);
        let mut heaps: Vec<wire::Heap> = {
            let all = lock(&r.heaps);
            let mut used: HashSet<u32> = resources
                .iter()
                .filter_map(|res| {
                    if let Place::Placed { heap, .. } = res.place {
                        Some(heap)
                    } else {
                        None
                    }
                })
                .collect();
            used.extend(self.queue_trace.events.iter().filter_map(|event| match event.op {
                Op::UpdateTiles { heap, .. } if heap != NONE => Some(heap),
                _ => None,
            }));
            used.extend(self.queue_trace.initial_tiles.iter().map(|tile| tile[2]));
            used.iter().filter_map(|id| all.get(id).cloned()).collect()
        };
        heaps.sort_by_key(|h| h.id);
        // What the lists name.
        let (mut psos, mut roots, mut signatures, mut queries) = (
            HashSet::new(),
            HashSet::new(),
            HashSet::new(),
            HashSet::new(),
        );
        for (_, l) in &self.lists {
            for c in Cmd::all(l)? {
                match c {
                    Cmd::Pipeline { pso } => _ = psos.insert(pso),
                    Cmd::RootSignature { root, .. } => _ = roots.insert(root),
                    Cmd::Indirect { signature, .. } => _ = signatures.insert(signature),
                    Cmd::BeginQuery { heap, .. }
                    | Cmd::EndQuery { heap, .. }
                    | Cmd::ResolveQuery { heap, .. } => _ = queries.insert(heap),
                    _ => {}
                }
            }
        }
        let pipelines: Vec<wire::Pipeline> = {
            let all = lock(&r.pipelines);
            let names = lock(&r.names);
            let mut out: Vec<wire::Pipeline> = psos
                .iter()
                .filter_map(|id| {
                    let parts = all.get(id)?;
                    Some(wire::Pipeline {
                        id: *id,
                        parts: parts.to_vec(),
                        name: names.get(id).cloned().unwrap_or_default(),
                    })
                })
                .collect();
            out.sort_by_key(|p| p.id);
            out
        };
        roots.extend(pipelines.iter().flat_map(|p| &p.parts).filter_map(|p| {
            if let wire::Part::Root { root } = p {
                Some(*root)
            } else {
                None
            }
        }));
        let signatures: Vec<wire::Signature> = {
            let all = lock(&r.signatures);
            signatures
                .iter()
                .filter_map(|id| all.get(id).cloned())
                .collect()
        };
        roots.extend(signatures.iter().map(|s| s.root));
        roots.remove(&NONE);
        let roots: Vec<(u32, wire::Blob)> = {
            let all = lock(&r.roots);
            roots
                .iter()
                .filter_map(|id| Some((*id, wire::Blob(all.get(id)?.to_vec()))))
                .collect()
        };
        for ((what, before), (_, now)) in self.calls.iter().zip(not_recorded_calls()) {
            if now > *before {
                r.problem_times(what, now - before);
            }
        }
        if !self.native_workload && {
            let imported = lock(&r.imported_heaps);
            heaps.iter().any(|heap| imported.contains(&heap.id))
        } {
            r.problem("a heap opened from existing memory: a replay makes one like it");
        }
        let (adapter, vendor, device) = gpu::adapter(&self.worker.device);
        self.queue_trace.gaps = r.problems_since(&self.problems_before);
        let mut notes = self.queue_trace.gaps.clone();
        if self.queue_trace.events.iter().any(|event| event.op.maps_tiles()) {
            notes.push("tile mapping replay requires physical backing reconstruction".into());
        }
        let bytes: u64 = self
            .contents
            .iter()
            .filter(|c| c.file != ZERO)
            .map(|c| c.len)
            .sum();
        notes.push(format!(
            "{} submissions, {} lists, {} resources, {} pipelines; {} MB of the card's memory, {} MB of changes by the CPU; {:.1} s: {}",
            self.submits.len(),
            self.lists.len(),
            resources.len(),
            pipelines.len(),
            bytes >> 20,
            self.delta_at.load(Ordering::Relaxed) >> 20,
            self.began.elapsed().as_secs_f64(),
            self.took.iter().map(|(what, d)| format!("{what} {:.1} s", d.as_secs_f64())).collect::<Vec<_>>().join(", ")
        ));
        for n in &notes {
            tracing::info!("frame recorder: {n}");
        }
        let frame = wire::Frame {
            adapter,
            vendor,
            device,
            notes: if self.native_workload { self.queue_trace.gaps.clone() } else { notes.clone() },
            heaps,
            resources,
            roots,
            codes: lock(&r.codes).all.clone(),
            pipelines,
            signatures,
            descriptor_heaps: self
                .heaps
                .iter()
                .map(|(h, runs)| wire::DescriptorHeap {
                    id: h.id,
                    kind: h.kind,
                    count: h.count,
                    flags: h.flags,
                    runs: runs.clone(),
                })
                .collect(),
            query_heaps: {
                let all = lock(&r.queries);
                queries
                    .iter()
                    .filter_map(|id| all.get(id).cloned())
                    .collect()
            },
            lists: self
                .lists
                .iter()
                .map(|(kind, l)| wire::List {
                    kind: *kind,
                    commands: wire::Blob(l.to_vec()),
                })
                .collect(),
            submits: std::mem::take(&mut self.submits),
            contents: std::mem::take(&mut self.contents),
            presents: std::mem::take(&mut self.presents),
        };
        if self.native_workload {
            if frame.submits.is_empty() {
                return Err("native workload has no captured submissions".into());
            }
            check_resource_projection(&frame, &self.queue_trace, &ordinary_imports, &self.native_list_internal)
                .map_err(anyhow::Error::into_boxed_dyn_error)?;
            super::native::validate_archive_at(&frame, &self.queue_trace, &r.folder).map_err(|error| {
                let resource = error.downcast_ref::<super::native::UnknownTransition>().map(|failure| failure.resource)
                    .or_else(|| error.downcast_ref::<super::native::UnknownCopySource>().map(|failure| failure.resource));
                if let Some(resource) = resource
                    && let Some(live) = read(&r.resources).get(&resource)
                {
                    let boundary = if self.omitted_resources.contains(&live.id) { "omitted" } else { "recorded" };
                    error.context(format!("{boundary} resource {}: {:?}, dimension {}, format {}, {}×{}, flags {:#x}, created in {:#x}",
                        live.id, live.place, live.desc.dimension, live.desc.format, live.desc.width, live.desc.height,
                        live.desc.flags, live.made_in))
                } else {
                    error
                }
            }).map_err(anyhow::Error::into_boxed_dyn_error)?;
        }
        self.queue_trace.frame_hash = Some(frame.write_hashed(&r.folder.join("frame.bin"))?);
        self.queue_trace.write(&r.folder)?;
        std::fs::write(r.folder.join("notes.txt"), notes.join("\n"))?;
        tracing::info!(folder = %r.folder.display(), "frame recorder: the frame is captured");
        Ok(())
    }
}

/// Keep all command operands for the regular native preflight. It rejects a
/// command that refers to an absent endpoint. Also reject identity-only uses
/// here, including unused descriptor slots the Player need not materialize.
pub(super) fn check_resource_projection(
    frame: &wire::Frame, trace: &Trace, imports: &HashMap<u32, u32>, native_list_internal: &HashSet<u32>,
) -> anyhow::Result<()> {
    if imports.is_empty() && native_list_internal.is_empty() { return Ok(()); }
    let resource = |id: u32| -> anyhow::Result<()> {
        anyhow::ensure!(!imports.contains_key(&id), "ordinary XMem page import {id} has a surviving capture reference");
        anyhow::ensure!(!native_list_internal.contains(&id), "native command-list allocation {id} has a surviving capture reference");
        Ok(())
    };
    let heaps: HashSet<_> = imports.values().copied().collect();
    let heap = |id: u32| -> anyhow::Result<()> {
        anyhow::ensure!(!heaps.contains(&id), "omitted ordinary XMem heap {id} backs a captured tile mapping");
        Ok(())
    };
    let initial = frame.descriptor_heaps.iter().flat_map(|heap| heap.runs.iter());
    let updates = frame.submits.iter().flat_map(|submit| submit.views.iter());
    for (_, _, slot) in initial.chain(updates) {
        resource(slot.res)?;
        resource(slot.counter)?;
    }
    for id in frame.contents.iter().map(|entry| entry.res)
        .chain(frame.presents.iter().map(|entry| entry.res))
        .chain(frame.submits.iter().flat_map(|submit| submit.deltas.iter().map(|entry| entry.res)))
        .chain(trace.detile_metadata.iter().map(|&(_, res, _)| res))
        .chain(trace.detile_scratch.iter().copied())
        .chain(trace.detile_textures.iter().copied())
        .chain(trace.immutable_layouts.iter().map(|&(res, _, _)| res))
        .chain(trace.layout_scratch.iter().flat_map(|&(scratch, layout, _)| [scratch, layout]))
        .chain(trace.mirror_hashes.iter().map(|&(res, _)| res))
    {
        resource(id)?;
    }
    for &[id, _, physical, _] in &trace.initial_tiles {
        resource(id)?;
        heap(physical)?;
    }
    for event in &trace.events {
        match event.op {
            Op::UpdateTiles { resource: id, heap: physical, .. } => { resource(id)?; heap(physical)?; }
            Op::CopyTiles { src, dst, .. } => { resource(src)?; resource(dst)?; }
            Op::Execute { .. } | Op::Signal { .. } | Op::Wait { .. } | Op::HostSignal { .. } | Op::ObservedCompletion { .. } => (),
        }
    }
    Ok(())
}

/// A part of a resource in a read-back buffer, `at` bytes in.
struct Piece {
    res: Arc<Res>,
    first: u64,
    count: u32,
    len: u64,
    at: u64,
}

/// Records the copies of `pieces` into `to`. Textures are moved to a state
/// they can be copied from and back.
fn copy_out(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    states: &States,
    pieces: &[Piece],
    to: &ID3D12Resource,
) {
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut seen = HashSet::new();
    for p in pieces.iter().filter(|p| !p.res.is_buffer()) {
        if !seen.insert(p.res.id) {
            continue;
        }
        let from = states.get(p.res.id).unwrap_or(vec![COMMON]);
        // A Direct copy promotes ordinary textures from COMMON. Depth/stencil
        // textures require an explicit COPY_SOURCE transition.
        let depth = D3D12_RESOURCE_FLAGS(p.res.desc.flags).contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let to: Vec<u32> = from
            .iter()
            .map(|&s| {
                if (s == COMMON && !depth) || s & COPY_SOURCE != 0 {
                    s
                } else {
                    COPY_SOURCE
                }
            })
            .collect();
        gpu::moves(&p.res.object(), &from, &to, &mut before);
        gpu::moves(&p.res.object(), &to, &from, &mut after);
    }
    // SAFETY: an open list; live resources.
    unsafe {
        if !before.is_empty() {
            list.ResourceBarrier(&before);
        }
        for p in pieces {
            let object = p.res.object();
            if p.res.is_buffer() {
                list.CopyBufferRegion(to, p.at, &*object, p.first, p.len);
                continue;
            }
            let (all, _) =
                gpu::footprints(device, &gpu::to_desc(&p.res.desc), p.first as u32, p.count);
            for (i, mut f) in all.into_iter().enumerate() {
                f.Offset += p.at;
                list.CopyTextureRegion(
                    &gpu::placed_location(to, f),
                    0,
                    0,
                    0,
                    &gpu::sub_location(&object, p.first as u32 + i as u32),
                    None,
                );
            }
        }
        if !after.is_empty() {
            list.ResourceBarrier(&after);
        }
    }
}

/// Records the copy of a texture's subresource, in `state`, into `to`.
pub(super) fn read_sub(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
    state: u32,
    to: &ID3D12Resource,
    f: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let there = state == COMMON || state & COPY_SOURCE != 0;
    // SAFETY: an open list; live resources.
    unsafe {
        if !there {
            list.ResourceBarrier(&[gpu::transition(texture, ALL, state, COPY_SOURCE)]);
        }
        list.CopyTextureRegion(
            &gpu::placed_location(to, f),
            0,
            0,
            0,
            &gpu::sub_location(texture, sub),
            None,
        );
        if !there {
            list.ResourceBarrier(&[gpu::transition(texture, ALL, COPY_SOURCE, state)]);
        }
    }
}

/// A slot as it goes into the file: a constant buffer view's address as
/// buffer and offset.
fn resolved(r: &Recorder, mut s: Slot) -> Slot {
    if let Some(address) = s.as_location() {
        match r.va(address) {
            Va::At { res, offset } => s.set_as_offset(res, offset),
            Va::Null {} => {}
            Va::Unknown { .. } => r.problem("DXR capture gap: untracked acceleration structure SRV address"),
        }
        return s;
    }
    if s.kind == slot::CBV && s.described != 0 {
        match r.va(s.address()) {
            Va::At { res, offset } => {
                s.res = res;
                s.set_address(offset);
            }
            Va::Null {} => {}
            Va::Unknown { .. } => {
                // Its buffer is gone: nothing may read it.
                s = Slot {
                    kind: slot::CBV,
                    ..Slot::EMPTY
                };
            }
        }
    }
    s
}

/// The slots as runs of equal ones, empty ones left out.
fn runs_of(r: &Recorder, slots: impl Iterator<Item = Slot>) -> Vec<(u32, u32, Slot)> {
    let mut runs: Vec<(u32, u32, Slot)> = Vec::new();
    for (i, slot) in slots.enumerate() {
        if slot.kind == slot::EMPTY {
            continue;
        }
        match runs.last_mut() {
            Some((first, count, previous)) if *first + *count == i as u32 && *previous == slot => *count += 1,
            _ => runs.push((i as u32, 1, slot)),
        }
    }
    for run in &mut runs {
        run.2 = resolved(r, run.2);
    }
    runs
}

/// Whether all bytes are zero.
fn zero(bytes: &[u8]) -> bool {
    // SAFETY: any bytes are a number.
    let (a, b, c) = unsafe { bytes.align_to::<u128>() };
    a.iter().chain(c).all(|&x| x == 0) && b.iter().all(|&x| x == 0)
}

fn write_at(file: &File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        at += n as u64;
    }
    Ok(())
}

/// Compares `len` bytes at `live` with those at `kept`, page by page, brings
/// the changed ones in `kept` up to date, and answers their runs.
///
/// # Safety
/// Both are `len` bytes; `kept` is the caller's alone.
unsafe fn changed_runs(live: *const u8, kept: *mut u8, len: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < len {
        let n = PAGE.min(len - at);
        // SAFETY: the caller's.
        unsafe {
            let same = std::slice::from_raw_parts(live.add(at), n)
                == std::slice::from_raw_parts(kept.add(at), n);
            if !same {
                std::ptr::copy_nonoverlapping(live.add(at), kept.add(at), n);
                match runs.last_mut() {
                    Some(last) if last.1 == at => last.1 = at + n,
                    _ => runs.push((at, at + n)),
                }
            }
        }
        at += n;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_triangle_blas_clone_and_size_round_trip() -> anyhow::Result<()> {
        use super::super::{play, record, rt};
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        const CHILD: &str = "XORCIST_TEST_RT_CAPTURE_CHILD";
        const STRICT: &str = "XORCIST_REQUIRE_TEST_RT_CAPTURE";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "replay::snap::tests::native_triangle_blas_clone_and_size_round_trip", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "native DXR fixture failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        let strict = std::env::var_os(STRICT).is_some();
        let Some((adapter, name, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            ensure!(!strict, "native DXR adapter required");
            return Ok(());
        };
        let mut device = None;
        // SAFETY: the hardware adapter is live.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let device: ID3D12Device = device.context("native DXR fixture device")?;
        let Ok(device5) = device.cast::<ID3D12Device5>() else {
            ensure!(!strict, "DXR fixture requires device 5");
            return Ok(());
        };
        let geometry = rt::geometry(0, 3, 12, 0);
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        let inputs = rt::inputs(&geometry, flags);
        let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: one valid unindexed triangle geometry and writable prebuild info.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut sizes) };
        if sizes.ResultDataMaxSizeInBytes == 0 || sizes.ScratchDataSizeInBytes == 0 {
            ensure!(!strict, "DXR fixture requires nonzero prebuild sizes");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let folder = record::start(
            record::Settings { folder: dir.path().to_owned(), at: At::Frame(1), frames: 1, always: true },
            &device,
        )?;
        const OUT: &str = "DXR fixture size bytes";
        let captured_sizes: [u64; 3];
        let triangle = [-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0];
        // SAFETY: all resources and descriptors remain alive until the direct
        // queue's completion. Native build, clone and query have UAV barriers.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
            })?;
            let mut worker = Worker::new(&device, &queue)?;
            let make_as = || -> anyhow::Result<ID3D12Resource> {
                let mut resource = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &gpu::buffer_desc(sizes.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                    &mut resource,
                )?;
                resource.context("AS resource")
            };
            let (source, clone, compact) = (make_as()?, make_as()?, make_as()?);
            let recorder = record::recorder().context("AS descriptor recorder")?;
            let mut view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            let slot = |desc: &D3D12_SHADER_RESOURCE_VIEW_DESC|
                Slot::new(slot::SRV, NONE, NONE, std::ptr::from_ref(desc).cast(), size_of_val(desc));
            let null = slot(&view);
            assert_eq!(resolved(recorder, null), null);
            view.Anonymous.RaytracingAccelerationStructure.Location = source.GetGPUVirtualAddress();
            let original = slot(&view);
            let captured = resolved(recorder, original);
            assert_ne!(captured.res, NONE);
            assert_eq!(captured.as_location(), Some(0));
            assert_eq!(captured.desc[..16], original.desc[..16]);
            let (vb, vertices) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 36, D3D12_RESOURCE_FLAG_NONE)?;
            let (scratch, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, sizes.ScratchDataSizeInBytes,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
            let (query, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 24, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
            let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, 24, D3D12_RESOURCE_FLAG_NONE)?;
            std::ptr::copy_nonoverlapping(triangle.as_ptr().cast(), vertices, 36);
            record::name(&readback, OUT);
            let mut color: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 16, Height: 16,
                    DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut color,
            )?;
            let color = color.context("fixture present target")?;
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
            })?;
            let view = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&color, None, view);
            for frame in 0..4 {
                let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                list.ClearRenderTargetView(view, &[0.0, 0.0, 1.0, 1.0], None);
                if frame == 3 {
                    let list4: ID3D12GraphicsCommandList4 = list.cast()?;
                    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
                    let uav_barrier = || D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default()
                    };
                    list.ResourceBarrier(&[gpu::transition(&scratch, ALL, COMMON, uav),
                        gpu::transition(&query, ALL, COMMON, uav)]);
                    let geometry = rt::geometry(vb.GetGPUVirtualAddress(), 3, 12, 0);
                    list4.BuildRaytracingAccelerationStructure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: source.GetGPUVirtualAddress(),
                        Inputs: rt::inputs(&geometry, flags),
                        ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                        ..Default::default()
                    }, None);
                    list.ResourceBarrier(&[uav_barrier()]);
                    list4.CopyRaytracingAccelerationStructure(clone.GetGPUVirtualAddress(), source.GetGPUVirtualAddress(),
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE);
                    list.ResourceBarrier(&[uav_barrier()]);
                    list4.CopyRaytracingAccelerationStructure(compact.GetGPUVirtualAddress(), clone.GetGPUVirtualAddress(),
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
                    list.ResourceBarrier(&[uav_barrier()]);
                    for (n, object) in [&source, &clone, &compact].into_iter().enumerate() {
                        list4.EmitRaytracingAccelerationStructurePostbuildInfo(
                            &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                                DestBuffer: query.GetGPUVirtualAddress() + 8 * n as u64, InfoType: rt::CURRENT_SIZE,
                            },
                            &[object.GetGPUVirtualAddress()],
                        );
                    }
                    list.ResourceBarrier(&[gpu::transition(&query, ALL, uav, COPY_SOURCE)]);
                    list.CopyBufferRegion(&readback, 0, &query, 0, 24);
                }
                list.Close()?;
                queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                {
                    let _ours = Ours::new();
                    worker.idle()?;
                }
                record::present(&color, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
            captured_sizes = data.cast::<[u64; 3]>().read_unaligned();
            ensure!(captured_sizes.iter().all(|&n| n > 0 && n <= sizes.ResultDataMaxSizeInBytes), "invalid native BLAS sizes {captured_sizes:?}");
        }
        assert_eq!(record::finished(), Some(folder.clone()));
        record::unhook(&device);
        let frame = wire::Frame::read(&folder.join("frame.bin"))?;
        let commands = Cmd::all(&frame.lists[frame.submits[0].lists[0] as usize].commands.0)?;
        let rt_commands: Vec<_> = commands.iter().filter(|cmd| cmd.is_native_blas()).collect();
        assert!(matches!(rt_commands.as_slice(),
            [Cmd::BuildTriangleBlas { count: 3, stride: 12, .. }, Cmd::CloneBlas { .. },
                Cmd::CompactBlas { .. }, Cmd::BlasCurrentSize { .. }, Cmd::BlasCurrentSize { .. }, Cmd::BlasCurrentSize { .. }]));
        assert!(frame.resources.iter().filter(|r| r.made_in == rt::AS_STATE).all(|r|
            frame.contents.iter().all(|c| c.res != r.id)));
        play::verify_queue_trace(&folder)?;
        let options = play::Options { loops: 1, ..Default::default() };
        let mut player = play::Player::load(&folder, &options)?;
        player.run(&options)?;
        let Cmd::BuildTriangleBlas { vertices: Va::At { res, offset: 0 }, build_flags, .. } = rt_commands[0] else {
            anyhow::bail!("missing BLAS input");
        };
        assert_eq!(*build_flags, flags);
        assert_eq!(player.contents(*res)?.context("BLAS vertices")?, triangle.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
        let id = player.named(OUT).context("named DXR size output")?;
        let bytes = player.contents(id)?.context("DXR query readback")?;
        assert_eq!(bytes, captured_sizes.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>());
        eprintln!("{name}: native BLAS build, Clone, Compact and Current Size replay matched {captured_sizes:?} bytes");
        Ok(())
    }

    #[test]
    fn recorder_replays_initial_ordinary_xmem_aliases() -> anyhow::Result<()> {
        use super::super::{native, record};
        use anyhow::{Context, ensure};
        use crate::gpu_va::{self, DmaCopy, GpuRead, GpuWrite, OrdinarySectionFixture,
            copy_queue_for_capture_fixture, reserve_buffer_on, wait_for_capture_fixture, warm_ordinary_capture_fixture};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use wire::Wire;

        const CHILD: &str = "XORCIST_TEST_INITIAL_XMEM_REPLAY";
        const TEST: &str = "replay::snap::tests::recorder_replays_initial_ordinary_xmem_aliases";
        if let Some(archive) = native::debug_fixture_path() {
            native::replay(&archive, true)?;
            return Ok(());
        }
        if std::env::var_os(CHILD).is_none() {
            for mode in ["1", "repeat"] {
                let result = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", TEST, "--nocapture"]).env(CHILD, mode).output()?;
                eprint!("{}", String::from_utf8_lossy(&result.stderr));
                ensure!(result.status.success(), "initial XMem recorder fixture failed ({mode}): {}", String::from_utf8_lossy(&result.stdout));
            }
            return Ok(());
        }
        let Some((adapter, name, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
            return Ok(());
        };
        let mut device = None;
        // SAFETY: the hardware adapter remains live.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let device: ID3D12Device = device.context("XMem recorder device")?;
        let mut existing = D3D12_FEATURE_DATA_EXISTING_HEAPS::default();
        let mut barriers = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: both feature data structures match the SDK feature enum and ABI.
        let supported = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, (&raw mut existing).cast(), size_of_val(&existing) as u32).is_ok()
                && device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut barriers).cast(), size_of_val(&barriers) as u32).is_ok()
        };
        if crate::pagebuf::tier(&device) < 2 || !supported || !existing.Supported.as_bool() || !barriers.EnhancedBarriersSupported.as_bool() {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
                "initial XMem replay requires tiled resources tier 2, existing heaps and enhanced barriers");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let folder = record::start(record::Settings {
            folder: dir.path().to_owned(), at: At::Trigger, frames: 1, always: false,
        }, &device)?;
        const TILE: u64 = crate::pagebuf::TILE;
        const VA: u64 = 0x20000000;
        const DMA_GUEST: usize = 0x5413;
        let mut xmem = OrdinarySectionFixture::new(2);
        let alias = xmem.alias_address();
        let mut expected = [vec![0x31; TILE as usize], vec![0x79; TILE as usize]].concat();
        xmem.write(0, &expected);
        let source = reserve_buffer_on(&device, VA, 2 * TILE, false).context("GPU XMem source")?;
        let view = reserve_buffer_on(&device, VA + 2 * TILE, TILE, false).context("GPU XMem alias")?;
        let dma_target = reserve_buffer_on(&device, VA + 3 * TILE, TILE, false).context("GPU XMem DMA target")?;
        let source_native = source.buffer().unwrap();
        let view_native = view.buffer().unwrap();
        record::name(source_native, "warm ordinary XMem source");
        record::name(view_native, "warm ordinary XMem alias");
        let (intermediate, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, TILE, D3D12_RESOURCE_FLAG_NONE)?;
        let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, 2 * TILE, D3D12_RESOURCE_FLAG_NONE)?;
        record::name(&readback, "warm backing readback");
        // SAFETY: test resources and mapped memory stay live through the completion fence.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
            let consumer: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default()
            })?;
            let copy = copy_queue_for_capture_fixture(&device, DMA_GUEST)?;
            warm_ordinary_capture_fixture(&device, &queue, &[
                (&source, xmem.address(0)), (&view, alias), (&dma_target, xmem.address(TILE as usize)),
            ])?;
            {
                let (replacement, cpu) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 16, D3D12_RESOURCE_FLAG_NONE)?;
                std::ptr::write_bytes(cpu, 0x52, 16);
                Worker::new(&device, &queue)?.run(|l| l.CopyBufferRegion(source_native, 0, &replacement, 0, 16))?;
            }
            expected[..16].fill(0x52);
            assert_eq!(*(alias as *const u8), 0x31);
            record::begin_native_workload()?;
            let mut work = Worker::new(&device, &queue)?;
            work.run(|l| {
                l.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(view_native)]);
                l.CopyBufferRegion(&readback, 0, view_native, 0, TILE);
            })?;
            let patch = [0x6b; 32];
            xmem.write(TILE as usize + 64, &patch);
            expected[TILE as usize + 64..TILE as usize + 96].copy_from_slice(&patch);
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Wait(&gate, 1)?;
            let mut upload = None;
            GpuRead { target: source.clone(), offset: TILE, bytes: TILE }.refresh(&device, &mut upload)?;
            let upload = upload.context("ordinary XMem refresh commands")?;
            let mut mirror = None;
            GpuWrite { target: source.clone(), offset: 0, bytes: 16, stores: None, htile: None }.submit(&device, 1, &mut mirror)?;
            let mirror = mirror.context("ordinary XMem mirror commands")?;
            let refresh_list = upload.close()?;
            queue.ExecuteCommandLists(&[Some(refresh_list.clone()), Some(mirror.close()?)]);
            assert!(record::finish_native_workload().unwrap_err().to_string().contains("refresh snapshots are still pending"));
            assert_eq!(*(alias as *const u8), 0x31);
            gate.Signal(1)?;
            if std::env::var(CHILD).as_deref() == Ok("repeat") {
                let mut retirement = Worker::new(&device, &queue)?;
                retirement.idle()?;
                queue.Wait(&gate, 2)?;
                queue.ExecuteCommandLists(&[Some(refresh_list)]);
                let result = record::finish_native_workload();
                gate.Signal(2)?;
                retirement.idle()?;
                record::unhook(&device);
                assert!(result.unwrap_err().to_string().contains("an observed XMem transfer list was executed twice"));
                assert!(!folder.join("frame.bin").exists());
                eprintln!("{name}: incomplete capture rejected while a repeat XMem observation was pending");
                return Ok(());
            }
            gpu_va::remap_capture_alias(&queue, view_native, &source, 1);
            let mapped: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&mapped, 1)?;
            mapped.SetEventOnCompletion(1, Default::default())?;
            assert_eq!(mapped.GetCompletedValue(), 1);
            mirror.publish_writes(1);
            assert_eq!(std::slice::from_raw_parts(alias as *const u8, 24), &expected[..24]);
            wait_for_capture_fixture(&queue, &copy, &mapped, 1)?;
            gpu_va::submit_dma(&device, DMA_GUEST, 0, vec![Arc::from([DmaCopy {
                source: source.clone(), destination: dma_target, source_offset: 0,
                destination_offset: 128, bytes: 8,
            }])])?;
            let started = Instant::now();
            while !gpu_va::native_committed(DMA_GUEST) {
                ensure!(started.elapsed().as_secs() < 3, "native DMA worker did not issue");
                std::thread::yield_now();
            }
            let copied: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            copy.Signal(&copied, 1)?;
            consumer.Wait(&copied, 1)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)?;
            let enhanced: ID3D12GraphicsCommandList7 = list.cast()?;
            crate::list::native_copy_barrier(&enhanced, view_native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            list.CopyBufferRegion(&intermediate, 0, view_native, 0, TILE);
            crate::list::native_copy_barrier(&enhanced, view_native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            list.Close()?;
            consumer.ExecuteCommandLists(&[Some(list.cast()?)]);
            let produced: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            consumer.Signal(&produced, 1)?;
            copy.Wait(&produced, 1)?;
            let copy_alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let drain: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &copy_alloc, None)?;
            drain.CopyBufferRegion(&readback, TILE, &intermediate, 0, TILE);
            drain.Close()?;
            copy.ExecuteCommandLists(&[Some(drain.cast()?)]);
            assert_eq!(record::finish_native_workload()?, folder);
            Worker::new(&device, &copy)?.idle()?;
            expected[TILE as usize + 128..TILE as usize + 136].fill(0x52);
            ensure!(std::slice::from_raw_parts(xmem.address(TILE as usize) as *const u8, TILE as usize)
                == &expected[TILE as usize..], "native DMA changed bytes outside its destination or missed the CPU alias");
            let observed = std::slice::from_raw_parts(data, expected.len());
            if let Some((at, (&actual, &wanted))) = observed.iter().zip(&expected).enumerate()
                .find(|(_, (actual, wanted))| actual != wanted)
            {
                anyhow::bail!("cross-queue readback differs after native DMA at offset {at:#x}: {actual:#04x} != {wanted:#04x}");
            }
        }
        record::unhook(&device);
        let mut frame = wire::Frame::read(&folder.join("frame.bin"))?;
        let trace = Trace::read(&folder)?;
        assert_eq!(trace.initial_tiles.len(), 4);
        assert_eq!(frame.contents.len(), 5);
        assert_eq!(frame.heaps.len(), 2);
        let refresh_id = frame.resources.iter().find(|r| r.name == "GPU-observed XMem refresh").context("captured refresh resource")?.id;
        assert!(frame.contents.iter().any(|content| content.res == refresh_id && (32..=TILE).contains(&content.len)));
        let readback = frame.resources.iter().find(|r| r.name == "warm backing readback").context("readback identity")?.id;
        let replayed = native::replay(&folder, false)?;
        assert_eq!((replayed.queues, replayed.batches), (3, 5));
        let mirror_digests = trace.mirror_hashes.iter().map(|&(_, digest)| digest).collect::<HashSet<_>>();
        assert_eq!(mirror_digests, HashSet::from([
            *blake3::hash(&expected[..16]).as_bytes(), *blake3::hash(&expected[..8]).as_bytes(),
        ]));
        assert!(replayed.readbacks.contains(&(readback, blake3::hash(&expected).to_hex().to_string())));
        assert!(trace.mirror_hashes.iter().all(|(id, digest)|
            replayed.readbacks.contains(&(*id, blake3::Hash::from_bytes(*digest).to_hex().to_string()))));
        native::verify_fixture_debug(&folder, TEST)?;
        let mut unordered = Trace::read(&folder)?;
        let handoff = unordered.events.iter().position(|event| event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0
            && matches!(event.op, Op::Wait { .. })).context("Compute handoff")?;
        unordered.events.remove(handoff);
        assert!(format!("{:#}", native::validate_archive(&frame, &unordered).unwrap_err()).contains("unordered access"));
        let copy = frame.lists.iter_mut().find(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0).unwrap();
        let mut cmds = Cmd::all(&copy.commands.0)?;
        let Cmd::BufferBarriers { groups } = &mut cmds[0] else { panic!("missing enhanced copy scope"); };
        assert_eq!(groups[0][0].size, u64::MAX);
        groups[0][0].size = TILE - 1;
        let original = std::mem::take(&mut copy.commands.0);
        for cmd in cmds { cmd.put(&mut copy.commands.0); }
        assert!(format!("{:#}", native::validate_archive(&frame, &trace).unwrap_err()).contains("whole DEFAULT buffer"));
        frame.lists.iter_mut().find(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0).unwrap().commands.0 = original;
        let missing = frame.contents.iter().position(|content|
            trace.initial_tiles.iter().any(|tile| tile[0] == content.res)).context("initial tile")?;
        frame.contents.remove(missing);
        assert!(format!("{:#}", native::validate_archive(&frame, &trace).unwrap_err()).contains("lacks physical bytes"));

        // Older captures encoded this same remap as a logical mapping copy.
        // Replay both encodings against the original live readback oracle.
        let source = frame.resources.iter().find(|r| r.name == "warm ordinary XMem source").context("source identity")?.id;
        let alias = frame.resources.iter().find(|r| r.name == "warm ordinary XMem alias").context("alias identity")?.id;
        let mut legacy = Trace::read(&folder)?;
        let remap = legacy.events.iter_mut().find(|event|
            matches!(event.op, Op::UpdateTiles { resource, .. } if resource == alias)).context("captured alias remap")?;
        remap.op = Op::CopyTiles { dst: alias, dst_start: [0; 4], src: source, src_start: [1, 0, 0, 0],
            size: [1, 0, 0, 0, 0], flags: 0 };
        legacy.write(&folder)?;
        let legacy = native::replay(&folder, false)?;
        assert_eq!(replayed.readbacks, legacy.readbacks);
        assert_eq!((legacy.queues, legacy.batches), (3, 5));
        eprintln!("{name}: restored four initial ordinary XMem mappings from two physical snapshots, 131072 bytes matched");
        eprintln!("{name}: actual split-backing DMA refresh and mirror replayed with CPU alias and padding preserved");
        eprintln!("{name}: actual XMem refresh and mirror replayed through Direct, Compute and Copy after remap");
        Ok(())
    }

    #[test]
    fn recorder_replays_ordinary_xmem_native_compute_staging() -> anyhow::Result<()> {
        use super::super::{native, record};
        use anyhow::{Context, ensure};
        use crate::gpu_va::{self, GpuRead, GpuWrite, OrdinarySectionFixture, compute_queue_for_capture_fixture,
            reserve_buffer_on, wait_for_capture_fixture, warm_ordinary_capture_fixture};
        use crate::object::{HRESULT, S_OK, This, guid, slot};

        const CHILD: &str = "XORCIST_TEST_COMPUTE_XMEM_REPLAY";
        const TEST: &str = "replay::snap::tests::recorder_replays_ordinary_xmem_native_compute_staging";
        if let Some(archive) = native::debug_fixture_path() {
            native::replay(&archive, true)?;
            return Ok(());
        }
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1")
                .env("XORCIST_NATIVE_COMPUTE", "1").env("XORCIST_THIN", "0")
                .env_remove("XORCIST_GPU_TIMING").env_remove("XORCIST_GPU_TIMES").env_remove("XORCIST_AB").output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "native Compute XMem recorder failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        if xorcist_shader::emit::host::hardware_adapter().is_none() {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
            return Ok(());
        }
        let host = crate::host::host().context("native Compute recorder device")?;
        let device = &host.device;
        let mut existing = D3D12_FEATURE_DATA_EXISTING_HEAPS::default();
        let mut barriers = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: the two feature data structures match their feature queries.
        let supported = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, (&raw mut existing).cast(), size_of_val(&existing) as u32).is_ok()
                && device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut barriers).cast(), size_of_val(&barriers) as u32).is_ok()
        };
        if crate::pagebuf::tier(device) < 2 || !supported || !existing.Supported.as_bool() || !barriers.EnhancedBarriersSupported.as_bool() {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
                "native Compute XMem replay needs tiled resources, existing heaps and enhanced barriers");
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let folder = record::start(record::Settings {
            folder: temp.path().to_owned(), at: At::Trigger, frames: 1, always: false,
        }, device)?;
        const TILE: u64 = crate::pagebuf::TILE;
        const VA: u64 = 0x3210_0000;
        const GUEST: usize = 0x5414;
        const SOURCE_AT: u64 = 128;
        const DEST_AT: u64 = 320;
        let patch = [0x6b; 32];
        let bytes = patch.len() as u64;
        let mut xmem = OrdinarySectionFixture::new(2);
        let cpu_destination = xmem.alias_address() + TILE;
        xmem.write(0, &vec![0x31; TILE as usize]);
        let mut expected = vec![0x79; TILE as usize];
        xmem.write(TILE as usize, &expected);
        expected[DEST_AT as usize..(DEST_AT + bytes) as usize].copy_from_slice(&patch);
        let source = reserve_buffer_on(device, VA, TILE, false).context("Compute XMem source")?;
        let destination = reserve_buffer_on(device, VA + TILE, TILE, false).context("Compute XMem destination")?;
        let src = source.buffer().unwrap();
        let dst = destination.buffer().unwrap();
        let (readback, data) = gpu::buffer(device, D3D12_HEAP_TYPE_READBACK, TILE, D3D12_RESOURCE_FLAG_NONE)?;
        record::name(&readback, "Compute staging readback");
        let mut guest_device: This = std::ptr::null();
        let mut allocator: This = std::ptr::null();
        let mut guest: This = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(std::ptr::null(), &crate::device::CHECKED_VERSION,
            &crate::device::IID, &mut guest_device), S_OK);
        // SAFETY: test resources are live until all three queues drain.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
            let copy: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
            })?;
            let compute = compute_queue_for_capture_fixture(device, GUEST)?;
            warm_ordinary_capture_fixture(device, &queue, &[(&source, xmem.address(0)), (&destination, xmem.address(TILE as usize))])?;
            record::begin_native_workload()?;
            assert_eq!(crate::list::create_allocator(guest_device, 2, &iid(ID3D12CommandAllocator::IID), &mut allocator), S_OK);
            assert_eq!(crate::list::create_list(guest_device, 0, 2, allocator, std::ptr::null(),
                &iid(ID3D12GraphicsCommandList::IID), &mut guest), S_OK);
            let commands = crate::list::host_list(guest).context("guest Compute list")?;
            ensure!(commands.is_native_compute(), "guest list was not created as native Compute");
            let enhanced = commands.list7().context("native enhanced Compute list")?;
            commands.defer_native_read(GpuRead { target: source.clone(), offset: SOURCE_AT, bytes });
            commands.defer_native_write(GpuWrite { target: destination.clone(), offset: DEST_AT, bytes, stores: None, htile: None });
            xmem.write(SOURCE_AT as usize, &patch);
            commands.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(src), crate::alias_rt::aliasing_barrier(dst)]);
            crate::list::native_copy_barrier(enhanced, src, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            crate::list::native_copy_barrier(enhanced, dst, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            commands.list.CopyBufferRegion(dst, DEST_AT, src, SOURCE_AT, bytes);
            crate::list::native_copy_barrier(enhanced, dst, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            crate::list::native_copy_barrier(enhanced, src, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(guest, 0x48)(guest), S_OK);
            gpu_va::submit_compute(device, GUEST, 0, crate::list::detach(&[guest]).0)?;
            let started = Instant::now();
            while !gpu_va::native_committed(GUEST) {
                ensure!(started.elapsed().as_secs() < 3, "native Compute worker did not issue");
                std::thread::yield_now();
            }
            let produced: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            compute.Signal(&produced, 1)?;
            wait_for_capture_fixture(&compute, &copy, &produced, 1)?;
            let copy_alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let drain: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &copy_alloc, None)?;
            drain.CopyBufferRegion(&readback, 0, dst, 0, TILE);
            drain.Close()?;
            copy.ExecuteCommandLists(&[Some(drain.cast()?)]);
            Worker::new(device, &copy)?.idle()?;
            assert_eq!(std::slice::from_raw_parts(data, expected.len()), expected);
            assert_eq!(std::slice::from_raw_parts(cpu_destination as *const u8, expected.len()), expected);
            assert_eq!(record::finish_native_workload()?, folder);
        }
        gpu_va::retire_mapping_lane(GUEST);
        record::unhook(device);
        let release = |object| slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        assert_eq!(release(guest), 0);
        assert_eq!(release(allocator), 0);
        let frame = wire::Frame::read(&folder.join("frame.bin"))?;
        let trace = Trace::read(&folder)?;
        let refresh = frame.resources.iter().find(|r| r.name == "GPU-observed XMem refresh").context("Compute refresh slab")?;
        let mirror = frame.resources.iter().find(|r| r.name == "GPU-observed XMem mirror").context("Compute mirror slab")?;
        let readback = frame.resources.iter().find(|r| r.name == "Compute staging readback").context("Compute copy consumer")?;
        let compute_lists: Vec<_> = trace.events.iter().filter_map(|event| match event.op {
            Op::Execute { batch: Some(batch), .. } if event.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0 => Some((event.queue, batch as usize)),
            _ => None,
        }).collect();
        assert_eq!(compute_lists.len(), 3);
        assert!(compute_lists.iter().all(|&(queue, _)| queue == compute_lists[0].0));
        let copies = |(_, batch): (u32, usize)| {
            let id = frame.submits[batch].lists[0] as usize;
            Cmd::all(&frame.lists[id].commands.0)
        };
        assert!(copies(compute_lists[0])?.iter().any(|cmd| matches!(cmd, Cmd::CopyBuffer { src, .. } if *src == refresh.id)));
        assert!(copies(compute_lists[1])?.iter().any(|cmd|
            matches!(cmd, Cmd::CopyBuffer { src_at, dst_at, len, .. } if (*src_at, *dst_at, *len) == (SOURCE_AT, DEST_AT, bytes))));
        assert!(copies(compute_lists[2])?.iter().any(|cmd| matches!(cmd, Cmd::CopyBuffer { dst, len, .. } if *dst == mirror.id && *len == bytes)));
        let replayed = native::replay(&folder, false)?;
        assert!(replayed.readbacks.contains(&(readback.id, blake3::hash(&expected).to_hex().to_string())));
        assert!(replayed.readbacks.contains(&(mirror.id, blake3::hash(&patch).to_hex().to_string())));
        native::verify_fixture_debug(&folder, TEST)?;
        eprintln!("ordinary XMem refresh, guest Compute copy and mirror ran on one native Compute queue and replayed exact bytes");
        Ok(())
    }

    #[test]
    fn recorder_keeps_tile_remaps_in_native_queue_order() -> anyhow::Result<()> {
        use super::super::{native, record};
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

        const CHILD: &str = "XORCIST_TEST_TILE_MAPPING_CAPTURE";
        const TEST: &str = "replay::snap::tests::recorder_keeps_tile_remaps_in_native_queue_order";
        if let Some(archive) = native::debug_fixture_path() {
            native::replay(&archive, true)?;
            return Ok(());
        }
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1").env("XORCIST_WAIT_RESIDENT", "1").output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "tile mapping recorder fixture failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        let Some((adapter, name, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
            return Ok(());
        };
        let mut device = None;
        // SAFETY: the hardware adapter remains live.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let device: ID3D12Device = device.context("tile mapping recorder device")?;
        let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: caps is a writable OPTIONS structure of the specified size.
        unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut caps).cast(), size_of_val(&caps) as u32)? };
        if caps.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_1.0 {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "tiled resources required");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let folder = record::start(record::Settings {
            folder: dir.path().to_owned(), at: At::Trigger, frames: 1, always: false,
        }, &device)?;
        const TILE: u64 = 65536;
        let default_buffer = || gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, TILE * 2, D3D12_RESOURCE_FLAG_NONE);
        let (source, _) = default_buffer()?;
        let (input, _) = default_buffer()?;
        let (output, _) = default_buffer()?;
        let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, TILE * 2, D3D12_RESOURCE_FLAG_NONE)?;
        record::name(&readback, "mapped tiles readback");
        // SAFETY: the fixture owns the queue objects, resources and CPU mappings through completion.
        unsafe {
            let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind, ..Default::default()
            });
            let (direct, compute, copy) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?,
                queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?, queue(D3D12_COMMAND_LIST_TYPE_COPY)?);
            {
                let (upload, host) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, TILE * 2, D3D12_RESOURCE_FLAG_NONE)?;
                std::ptr::write_bytes(host, 0x35, TILE as usize);
                std::ptr::write_bytes(host.add(TILE as usize), 0xa7, TILE as usize);
                Worker::new(&device, &direct)?.run(|l| l.CopyBufferRegion(&source, 0, &upload, 0, TILE * 2))?;
            }
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut heap = None;
            device.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: TILE * 2, Properties: props,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default()
            }, &mut heap)?;
            let heap: ID3D12Heap = heap.context("tile heap")?;
            // The heap predates the capture, but no tile contains bytes the
            // workload may read until the recorded two half-page copies.
            record::begin_native_workload()?;
            let reserve = || -> anyhow::Result<ID3D12Resource> {
                let mut res = None;
                device.CreateReservedResource(&gpu::buffer_desc(TILE, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_COMMON, None, &mut res)?;
                res.context("reserved buffer")
            };
            let src = reserve()?;
            let dst = reserve()?;
            record::name(&src, "mapping source");
            record::name(&dst, "mapping destination");
            let origin = D3D12_TILED_RESOURCE_COORDINATE::default();
            let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
            let published: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let mut issued = Ok(());
            crate::host::mapped(&device)?;
            crate::host::with_copy_queue_sync(&device, |queue| {
                queue.UpdateTileMappings(&src, 1, None, None, &heap, 1, None, Some(&0), None, D3D12_TILE_MAPPING_FLAG_NONE);
                issued = queue.Signal(&published, 1);
            })?;
            issued?;
            crate::host::mapped(&device)?;
            let mut issued = Ok(());
            let mut residency_queue = None;
            crate::host::with_copy_queue_sync(&device, |queue| {
                residency_queue = Some(queue.clone());
                issued = queue.Signal(&published, 2);
            })?;
            issued?;
            assert_eq!(published.GetCompletedValue(), 2);
            let allocator = |kind| device.CreateCommandAllocator::<ID3D12CommandAllocator>(kind);
            let list = |kind, alloc: &ID3D12CommandAllocator|
                device.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, kind, alloc, None);
            let copy_alloc = allocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let compute_alloc = allocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let direct_alloc = allocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let prepared: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let mapped: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let direct_list = list(D3D12_COMMAND_LIST_TYPE_DIRECT, &direct_alloc)?;
            direct_list.CopyBufferRegion(&readback, 0, &output, 0, TILE * 2);
            direct_list.Close()?;
            direct.Wait(&mapped, 3)?;
            direct.ExecuteCommandLists(&[Some(direct_list.cast()?)]);
            copy.Wait(&published, 2)?;
            copy.Wait(&prepared, 2)?;
            copy.Wait(&gate, 1)?;
            // The producer's synchronous mapping call already waited on the CPU. Preserve that edge at replay issue time.
            record::completed_wait(residency_queue.as_ref().context("residency mapping queue")?, &copy, &published, 2, true);
            let mut flights = Vec::new();
            for (pass, tile) in [0u32, 1, 0, 1].into_iter().enumerate() {
                copy.UpdateTileMappings(&src, 1, None, None, &heap, 1, None, Some(&tile), None, D3D12_TILE_MAPPING_FLAG_NONE);
                copy.CopyTileMappings(&dst, &origin, &src, &origin, &region, D3D12_TILE_MAPPING_FLAG_NONE);
                let at = u64::from(tile) * TILE;
                let list = list(D3D12_COMMAND_LIST_TYPE_COPY, &copy_alloc)?;
                if pass < 2 {
                    list.CopyBufferRegion(&src, 0, &input, at, TILE / 2);
                    list.CopyBufferRegion(&src, TILE / 2, &input, at + TILE / 2, TILE / 2);
                } else {
                    list.CopyBufferRegion(&output, at, &dst, 0, TILE);
                }
                list.Close()?;
                copy.ExecuteCommandLists(&[Some(list.cast()?)]);
                flights.push(list);
            }
            copy.Signal(&mapped, 3)?;
            let compute_list = list(D3D12_COMMAND_LIST_TYPE_COMPUTE, &compute_alloc)?;
            compute_list.CopyBufferRegion(&input, 0, &source, 0, TILE * 2);
            compute_list.Close()?;
            compute.ExecuteCommandLists(&[Some(compute_list.cast()?)]);
            compute.Signal(&prepared, 2)?;
            assert_eq!(gate.GetCompletedValue(), 0);
            gate.Signal(1)?;
            assert_eq!(record::finish_native_workload()?, folder);
            Worker::new(&device, &direct)?.idle()?;
            let out = std::slice::from_raw_parts(data, (TILE * 2) as usize);
            for (tile, (page, expected)) in out.chunks_exact(TILE as usize).zip([0x35, 0xa7]).enumerate() {
                assert!(page.iter().all(|&b| b == expected), "tile {tile} expected {expected:#04x}, first bytes {:02x?}", &page[..8]);
            }
        }
        assert_eq!(record::finished(), Some(folder.clone()));
        record::unhook(&device);
        let frame = wire::Frame::read(&folder.join("frame.bin"))?;
        let trace = Trace::read(&folder)?;
        assert!(trace.initial_tiles.is_empty(), "the capture boundary has no seeded tile");
        let src = frame.resources.iter().find(|r| r.name == "mapping source").context("source identity")?;
        let dst = frame.resources.iter().find(|r| r.name == "mapping destination").context("destination identity")?;
        assert!(matches!(src.place, Place::Reserved {}) && matches!(dst.place, Place::Reserved {}));
        assert_eq!(frame.heaps.len(), 1);
        let mapping_events: Vec<_> = trace.events.iter().enumerate().filter(|(_, event)| event.op.maps_tiles()).collect();
        assert_eq!(mapping_events.len(), 9);
        let (_, initial) = mapping_events[0];
        assert!(matches!(initial.op, Op::UpdateTiles { resource, .. } if resource == src.id));
        let helper_ops: Vec<_> = trace.events.iter().filter(|event| event.queue == initial.queue).map(|event| &event.op).collect();
        assert!(matches!(helper_ops.as_slice(), [Op::UpdateTiles { .. }, Op::Signal { fence: shared, value: 1 },
            Op::Signal { fence: probe, value: 2 }, Op::Signal { fence: shared_again, value: 2 }, Op::Signal { fence: probe_again, value: 4 }]
            if shared == shared_again && probe == probe_again && shared != probe
                && trace.events.iter().any(|event| matches!(event.op, Op::Wait { fence, value: 2 } if fence == *shared))));
        assert!(frame.resources.iter().all(|resource| resource.desc.width != 256));
        assert!(matches!(trace.events[mapping_events[1].0 - 2].op, Op::Wait { value: 1, .. }));
        assert!(matches!(trace.events[mapping_events[1].0 - 1].op, Op::ObservedCompletion { value: 2, .. }));
        for (tile, pair) in [0, 1, 0, 1].into_iter().zip(mapping_events[1..].chunks_exact(2)) {
            let [(update_at, update), (copy_at, copy)] = pair else { unreachable!() };
            assert_eq!(update.kind, D3D12_COMMAND_LIST_TYPE_COPY.0);
            assert_eq!(update.queue, copy.queue);
            assert_eq!(*update_at + 1, *copy_at);
            assert_eq!(update.op, Op::UpdateTiles {
                resource: src.id, heap: frame.heaps[0].id, regions: 1, starts: None, sizes: None,
                ranges: 1, range_flags: None, offsets: Some(vec![tile]), counts: None, flags: 0,
            });
            assert_eq!(copy.op, Op::CopyTiles {
                dst: dst.id, dst_start: [0; 4], src: src.id, src_start: [0; 4], size: [1, 0, 0, 0, 0], flags: 0,
            });
            assert!(matches!(trace.events[*copy_at + 1].op, Op::Execute { batch: Some(_), lists: 1 }));
        }
        assert!(matches!(trace.events.last().unwrap().op, Op::HostSignal { value: 1, .. }));
        let readback = frame.resources.iter().find(|r| r.name == "mapped tiles readback").context("readback identity")?;
        let expected = [vec![0x35; TILE as usize], vec![0xa7; TILE as usize]].concat();
        let replayed = native::replay(&folder, false)?;
        assert_eq!((replayed.queues, replayed.batches), (4, 6));
        assert_eq!(replayed.readbacks, vec![(readback.id, blake3::hash(&expected).to_hex().to_string())]);
        let mut unordered = Trace::read(&folder)?;
        unordered.events.retain(|event| !matches!(event.op, Op::Wait { value: 2, .. }));
        assert!(format!("{:#}", native::validate_archive(&frame, &unordered).unwrap_err()).contains("unordered access"));
        let mut uninitialized = Trace::read(&folder)?;
        let Op::UpdateTiles { offsets: Some(offsets), .. } = &mut uninitialized.events[mapping_events[3].0].op else {
            unreachable!("second physical tile initialization");
        };
        offsets[0] = 0;
        assert!(format!("{:#}", native::validate_archive(&frame, &uninitialized).unwrap_err()).contains("uninitialized physical tile bytes"));
        let legacy = super::super::play::replay(&folder, &super::super::play::Options::default()).unwrap_err();
        assert!(legacy.to_string().contains("physical backing reconstruction"));
        native::verify_fixture_debug(&folder, TEST)?;
        eprintln!("{name}: Recorder and native Player matched 131072 bytes after remaps across Direct, Compute and two Copy queues");
        Ok(())
    }

    #[test]
    fn closed_native_workload_captures_and_replays_dispatch() -> anyhow::Result<()> {
        closed_native_indirect(false, "replay::snap::tests::closed_native_workload_captures_and_replays_dispatch")
    }

    #[test]
    fn closed_native_workload_replays_gpu_written_reserved_indirect() -> anyhow::Result<()> {
        closed_native_indirect(true, "replay::snap::tests::closed_native_workload_replays_gpu_written_reserved_indirect")
    }

    fn closed_native_indirect(reserved: bool, test: &str) -> anyhow::Result<()> {
        use super::super::{native, record};
        use super::wire::Wire;
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        const CHILD: &str = "XORCIST_TEST_CLOSED_NATIVE_CAPTURE";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", test, "--nocapture"]).env(CHILD, "1").output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "closed native recorder fixture failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        let Some((adapter, name, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
            return Ok(());
        };
        let mut device = None;
        // SAFETY: the isolated child has not yet created a D3D12 device.
        // Enable the debug layer before both capture and replay.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() && let Some(debug) = debug {
                debug.EnableDebugLayer();
            }
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        }
        let device: ID3D12Device = device.context("native recorder device")?;
        let enhanced = gpu::supports_enhanced_barriers(&device).unwrap_or(false);
        if reserved && (crate::pagebuf::tier(&device) < 2 || !enhanced) {
            ensure!(std::env::var_os("XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(),
                "reserved indirect replay requires tiled resources and enhanced barriers");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let folder = record::start(record::Settings {
            folder: dir.path().to_owned(), at: At::Trigger, frames: 1, always: false,
        }, &device)?;
        const LEN: u64 = 33 << 20;
        const ROW_BYTES: u64 = 65536;
        const ARG_OFFSET: u64 = 4;
        const ARGUMENT_BYTES: u64 = 20;
        const PRODUCER: &str = r#"
RWByteAddressBuffer args : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    args.Store3(4, uint3(256, 528, 1));
    args.Store(16, 2);
}
"#;
        const SHADER: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint2 i : SV_DispatchThreadID) {
    uint address = i.y * 65536 + i.x * 4;
    dst.Store(address, src.Load(address) ^ 0x5a5a3177);
}
"#;
        const INHERITED: [u32; 2] = [0x1199_AF07, 0xD849_352E];
        let count_offset = if reserved { 20 } else { 16 };
        let (consumer_source, producer_source) = if reserved {
            let consumer = SHADER.replace("[RootSignature",
                "cbuffer Params : register(b0) { uint begin; uint mask; uint end; };\n[RootSignature")
                .replace("SRV(t0), UAV(u0)", "SRV(t0), UAV(u0), RootConstants(num32BitConstants=3,b0)")
                .replace("0x5a5a3177", "(begin ^ mask ^ end)");
            let token = 0x5a5a3177 ^ INHERITED[0] ^ INHERITED[1];
            let producer = PRODUCER.replace("args.Store3(4,", &format!("args.Store(4, {token}u);\n    args.Store3(8,"))
                .replace("args.Store(16, 2)", "args.Store(20, 2);\n    args.Store(24, 0)");
            (consumer, producer)
        } else {
            (SHADER.into(), PRODUCER.into())
        };
        let code = crate::hlsl::dxc_compile_for("closed native recorder fixture", &consumer_source, "main", "cs_6_0")?;
        let producer = crate::hlsl::dxc_compile_for("native recorder indirect producer", &producer_source, "main", "cs_6_0")?;
        assert_eq!((ROW_BYTES / (4 * 64), LEN / ROW_BYTES), (256, 528));
        let bytes: Vec<u8> = (0..LEN as usize).map(|i| (i * 13 + 19) as u8).collect();
        let expected: Vec<u8> = bytes.chunks_exact(4).enumerate().flat_map(|(word, b)| {
            let xor = if reserved && word < 64 { INHERITED[0] ^ INHERITED[1] } else { 0x5a5a3177 };
            (u32::from_le_bytes(b.try_into().unwrap()) ^ xor).to_le_bytes()
        }).collect();
        let (source, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, LEN, D3D12_RESOURCE_FLAG_NONE)?;
        let (input, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, LEN, D3D12_RESOURCE_FLAG_NONE)?;
        let (output, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, LEN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
        let arguments = (!reserved).then(|| gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, ARGUMENT_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)).transpose()?.map(|(buffer, _)| buffer);
        let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, LEN, D3D12_RESOURCE_FLAG_NONE)?;
        let (stage, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, LEN, D3D12_RESOURCE_FLAG_NONE)?;
        let omitted = record::recorder().context("recorder with pre-capture upload")?.resource(stage.as_raw());
        record::name(&readback, "closed native readback");
        let omitted_descriptor_metadata;
        // SAFETY: the fixture owns and retains all native command objects
        // and buffers through the explicit completion point.
        unsafe {
            let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind, ..Default::default()
            });
            let (direct, copy, compute) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?,
                queue(D3D12_COMMAND_LIST_TYPE_COPY)?, queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len());
            Worker::new(&device, &direct)?.run(|list| list.CopyBufferRegion(&source, 0, &stage, 0, LEN))?;
            let gate: ID3D12Fence = device.CreateFence(4, D3D12_FENCE_FLAG_NONE)?;
            let copied: ID3D12Fence = device.CreateFence(8, D3D12_FENCE_FLAG_NONE)?;
            let dispatched: ID3D12Fence = device.CreateFence(12, D3D12_FENCE_FLAG_NONE)?;
            let done: ID3D12Fence = device.CreateFence(16, D3D12_FENCE_FLAG_NONE)?;
            copy.Wait(&gate, 5)?;
            let blocked = record::begin_native_workload().unwrap_err();
            assert!(blocked.to_string().contains("unresolved GPU wait"));
            gate.Signal(5)?;
            record::begin_native_workload()?;
            let metadata_len = crate::descriptor::host::VIEW_ADDRESSES_OFFSET + 4 * size_of::<u64>() as u64;
            let (metadata, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, metadata_len, D3D12_RESOURCE_FLAG_NONE)?;
            record::register_descriptor_metadata(&metadata, 2);
            omitted_descriptor_metadata = record::recorder().context("descriptor metadata recorder")?.resource(metadata.as_raw());
            let tile = crate::pagebuf::TILE;
            let mut tile_heap = None::<ID3D12Heap>;
            let arguments = if let Some(arguments) = arguments {
                arguments
            } else {
                let mut resource = None::<ID3D12Resource>;
                device.CreateReservedResource(&gpu::buffer_desc(tile, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_COMMON, None, &mut resource)?;
                device.CreateHeap(&D3D12_HEAP_DESC {
                    SizeInBytes: tile,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    ..Default::default()
                }, &mut tile_heap)?;
                resource.context("reserved indirect argument buffer")?
            };

            let list = |kind| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                Ok((allocator.clone(), device.CreateCommandList(0, kind, &allocator, None)?))
            };
            let (_copy_alloc, copy_list) = list(D3D12_COMMAND_LIST_TYPE_COPY)?;
            copy_list.CopyBufferRegion(&input, 0, &source, 0, LEN);
            if reserved {
                let dst = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
                copy_list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(&arguments)]);
                copy_list.ResourceBarrier(&[gpu::transition(&arguments, ALL, COMMON, dst)]);
                copy_list.CopyBufferRegion(&arguments, 0, &source, 0, tile);
                copy_list.ResourceBarrier(&[gpu::transition(&arguments, ALL, dst, COMMON)]);
            }
            copy_list.Close()?;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let mut signature_args = Vec::new();
            if reserved {
                signature_args.push(D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                        RootParameterIndex: 2, DestOffsetIn32BitValues: 1, Num32BitValuesToSet: 1,
                    } },
                });
            }
            signature_args.push(D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default()
            });
            let mut signature = None;
            device.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: (count_offset - ARG_OFFSET) as u32, NumArgumentDescs: signature_args.len() as u32,
                pArgumentDescs: signature_args.as_ptr(), NodeMask: 0,
            }, reserved.then_some(&root), &mut signature)?;
            let signature: ID3D12CommandSignature = signature.context("captured indirect dispatch signature")?;
            let producer_root: ID3D12RootSignature = device.CreateRootSignature(0, &producer)?;
            let producer_pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&producer_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: producer.as_ptr().cast(), BytecodeLength: producer.len() },
                ..Default::default()
            })?;
            let (_compute_alloc, compute_list) = list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
            compute_list.ResourceBarrier(&[gpu::transition(&arguments, ALL, COMMON, uav)]);
            compute_list.SetComputeRootSignature(&producer_root);
            compute_list.SetPipelineState(&producer_pso);
            compute_list.SetComputeRootUnorderedAccessView(0, arguments.GetGPUVirtualAddress());
            compute_list.Dispatch(1, 1, 1);
            if enhanced {
                gpu::compute_uav_sync(&compute_list, 1)?;
                compute_list.Dispatch(1, 1, 1);
            }
            compute_list.ResourceBarrier(&[gpu::transition(&arguments, ALL, uav, COMMON)]);
            compute_list.Close()?;
            let (_direct_alloc, direct_list) = list(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            if !reserved {
                direct_list.ResourceBarrier(&[gpu::transition(&arguments, ALL, COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 as u32)]);
            }
            direct_list.ResourceBarrier(&[gpu::transition(&output, ALL, COMMON, uav)]);
            direct_list.SetComputeRootSignature(&root);
            direct_list.SetPipelineState(&pso);
            direct_list.SetComputeRootShaderResourceView(0, input.GetGPUVirtualAddress());
            direct_list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            if reserved {
                direct_list.SetComputeRoot32BitConstant(2, INHERITED[0], 0);
                direct_list.SetComputeRoot32BitConstant(2, INHERITED[1], 2);
            }
            let indirect_scope = |end| -> anyhow::Result<()> {
                if reserved {
                    crate::list::native_buffer_access(&direct_list.cast()?, &arguments,
                        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, end);
                }
                Ok(())
            };
            indirect_scope(false)?;
            direct_list.ExecuteIndirect(&signature, 1, &arguments, ARG_OFFSET, &arguments, count_offset);
            if reserved {
                // A zero-count call still resets the written DWORD. The
                // later native Dispatch observes the reset and inherits both neighbors.
                direct_list.SetComputeRoot32BitConstant(2, 0xFE12_C1AC, 1);
                direct_list.ExecuteIndirect(&signature, 1, &arguments, ARG_OFFSET, &arguments, count_offset + 4);
                direct_list.ResourceBarrier(&[super::super::play::uav_barrier(Some(&output))]);
                direct_list.Dispatch(1, 1, 1);
            }
            indirect_scope(true)?;
            direct_list.ResourceBarrier(&[gpu::transition(&output, ALL, uav, COPY_SOURCE)]);
            direct_list.CopyBufferRegion(&readback, 0, &output, 0, LEN);
            direct_list.Close()?;

            direct.Wait(&dispatched, 13)?;
            direct.Wait(&copied, 9)?;
            direct.ExecuteCommandLists(&[Some(direct_list.cast()?)]);
            direct.Signal(&done, 17)?;
            compute.Wait(&copied, 9)?;
            compute.ExecuteCommandLists(&[Some(compute_list.cast()?)]);
            compute.Signal(&dispatched, 13)?;
            copy.Wait(&gate, 6)?;
            if let Some(heap) = tile_heap.as_ref() {
                copy.UpdateTileMappings(&arguments, 1, None, None, heap, 1, None, Some(&0), None, D3D12_TILE_MAPPING_FLAG_NONE);
            }
            copy.ExecuteCommandLists(&[Some(copy_list.cast()?)]);
            copy.Signal(&copied, 9)?;
            assert_eq!(done.GetCompletedValue(), 16);
            gate.Signal(6)?;
            assert_eq!(record::finish_native_workload()?, folder);
            let event = CreateEventW(None, false, false, None)?;
            done.SetEventOnCompletion(17, event)?;
            let waited = WaitForSingleObject(event, 10_000);
            CloseHandle(event)?;
            assert_eq!(waited, WAIT_OBJECT_0);
            assert_eq!(std::slice::from_raw_parts(data, LEN as usize), expected.as_slice());
        }
        let mut frame = wire::Frame::read(&folder.join("frame.bin"))?;
        assert!(frame.resources.iter().all(|res| res.id != omitted), "unused mutable upload was serialized");
        assert!(frame.resources.iter().all(|res| res.id != omitted_descriptor_metadata), "unused descriptor metadata was serialized");
        let copy = frame.lists.iter().position(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COPY.0)
            .context("captured Copy list")?;
        let mut commands = Cmd::all(&frame.lists[copy].commands.0)?;
        let Some(Cmd::CopyBuffer { src, len: LEN, .. }) = commands.first_mut() else {
            anyhow::bail!("missing exact initial Copy list");
        };
        *src = omitted;
        let original = std::mem::take(&mut frame.lists[copy].commands.0);
        for cmd in commands { cmd.put(&mut frame.lists[copy].commands.0); }
        let trace = Trace::read(&folder)?;
        let error = native::validate_archive(&frame, &trace).unwrap_err();
        assert!(format!("{error:#}").contains("missing copy source"));
        frame.lists[copy].commands.0 = original;
        assert_eq!(frame.contents.len(), if reserved { 6 } else { 7 }, "captured DEFAULT snapshots");
        if enhanced {
            let compute = frame.lists.iter().position(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE.0)
                .context("captured indirect producer list")?;
            let commands = Cmd::all(&frame.lists[compute].commands.0)?;
            assert_eq!(commands.iter().filter(|cmd| matches!(cmd, Cmd::ComputeUavSync { count: 1 })).count(), 1);
            if reserved {
                let original = std::mem::take(&mut frame.lists[compute].commands.0);
                for command in commands {
                    if !matches!(command, Cmd::ComputeUavSync { .. }) {
                        command.put(&mut frame.lists[compute].commands.0);
                    }
                }
                let error = native::validate_archive(&frame, &trace).unwrap_err();
                assert!(format!("{error:#}").contains("repeated UAV access without a recorded ordering barrier"));
                frame.lists[compute].commands.0 = original;
            }
        }
        let direct = frame.lists.iter().position(|list| list.kind == D3D12_COMMAND_LIST_TYPE_DIRECT.0)
            .context("captured indirect consumer list")?;
        let mut commands = wire::Cmd::all(&frame.lists[direct].commands.0)?;
        let mut with_metadata = commands.clone();
        let Some(Cmd::RootView { va, .. }) = with_metadata.iter_mut().find(|cmd| matches!(cmd, Cmd::RootView { kind: slot::SRV, .. })) else {
            anyhow::bail!("missing exact indirect consumer root SRV");
        };
        *va = Va::At { res: omitted_descriptor_metadata, offset: 0 };
        let original = std::mem::take(&mut frame.lists[direct].commands.0);
        for cmd in with_metadata { cmd.put(&mut frame.lists[direct].commands.0); }
        let error = native::validate_archive(&frame, &trace).unwrap_err();
        assert!(format!("{error:#}").contains(&format!("root view buffer is missing: resource {omitted_descriptor_metadata},")));
        frame.lists[direct].commands.0 = original;
        let indirect = commands.iter().position(|cmd| matches!(cmd, wire::Cmd::Indirect { .. }))
            .context("captured ExecuteIndirect")?;
        let wire::Cmd::Indirect { signature, most: 1, args, at: ARG_OFFSET, count, count_at } = commands[indirect] else {
            anyhow::bail!("missing exact captured ExecuteIndirect operands");
        };
        assert_eq!(count_at, count_offset);
        assert_eq!(args, count);
        assert_ne!(args, wire::NONE);
        let mut trace = Trace::read(&folder)?;
        let wait = trace.events.iter().position(|event| event.kind == D3D12_COMMAND_LIST_TYPE_DIRECT.0
            && matches!(event.op, Op::Wait { value: 13, .. })).context("captured indirect dependency")?;
        let removed = trace.events.remove(wait);
        let unordered = native::validate_archive(&frame, &trace).unwrap_err();
        let hazard = if reserved { "unordered access to Tile".into() } else { format!("unordered access to Resource({args})") };
        assert!(format!("{unordered:#}").contains(&hazard), "{unordered:#}");
        trace.events.insert(wait, removed);
        if reserved {
            assert_eq!(frame.signatures.iter().find(|saved| saved.id == signature).context("captured signature")?.args[0],
                [D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT.0 as u32, 2, 1, 1]);
            let original = std::mem::take(&mut frame.lists[direct].commands.0);
            for command in &commands {
                if !matches!(command, Cmd::Constants { param: 2, offset: 2, .. }) {
                    command.put(&mut frame.lists[direct].commands.0);
                }
            }
            let error = native::validate_archive(&frame, &trace).unwrap_err();
            assert!(format!("{error:#}").contains("dispatch bindings are incomplete"));

            frame.lists[direct].commands.0.clear();
            for cmd in &commands {
                if !matches!(cmd, Cmd::BufferBarriers { groups } if groups.iter().flatten().any(|barrier| barrier.res == args)) {
                    cmd.put(&mut frame.lists[direct].commands.0);
                }
            }
            let error = native::validate_archive(&frame, &trace).unwrap_err();
            assert!(format!("{error:#}").contains("indirect read requires an enhanced scope"));
            frame.lists[direct].commands.0 = original;
        }
        commands[indirect] = wire::Cmd::Indirect {
            signature, most: 2, args, at: if reserved { crate::pagebuf::TILE - 8 } else { ARG_OFFSET }, count, count_at,
        };
        frame.lists[direct].commands.0.clear();
        for cmd in &commands { cmd.put(&mut frame.lists[direct].commands.0); }
        let invalid = native::validate_archive(&frame, &trace).unwrap_err();
        assert!(format!("{invalid:#}").contains("invalid indirect buffer range"));
        let readback_id = frame.resources.iter().find(|r| r.name == "closed native readback").context("captured readback")?.id;
        let (events, _) = super::super::play::verify_queue_trace(&folder)?;
        assert_eq!(events, if reserved { 12 } else { 11 });
        let replayed = native::replay(&folder, reserved)?;
        assert_eq!((replayed.queues, replayed.batches), (3, 3));
        assert_eq!(replayed.readbacks, vec![(readback_id, blake3::hash(&expected).to_hex().to_string())]);
        eprintln!("{name}: actual Recorder archive replayed three native queues with {LEN} exact transformed bytes");
        eprintln!("Compute-written arguments and count drove native ExecuteIndirect with max count 1, reserved backing {reserved}");
        Ok(())
    }

    #[test]
    fn copy_and_compute_payloads_survive_a_pending_native_queue_wait() -> anyhow::Result<()> {
        use super::super::{play, record};
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        const CHILD: &str = "XORCIST_TEST_COPY_COMPUTE_CAPTURE_CHILD";
        const STRICT: &str = "XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE";
        if std::env::var_os(CHILD).is_none() {
            // The recorder can only be installed once in a process.
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "replay::snap::tests::copy_and_compute_payloads_survive_a_pending_native_queue_wait", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "native recorder fixture failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        let Some((adapter, name, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            ensure!(std::env::var_os(STRICT).is_none(), "native graphics adapter required");
            return Ok(());
        };
        eprintln!("Copy/Compute recorder fixture on {name}");
        let mut device = None;
        // SAFETY: the selected hardware adapter is live.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let device: ID3D12Device = device.context("native recorder device")?;
        let dir = tempfile::tempdir()?;
        let folder = record::start(
            record::Settings { folder: dir.path().to_owned(), at: At::Frame(1), frames: 1, always: true },
            &device,
        )?;
        const SHADER: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    dst.Store(i * 4, src.Load(i * 4) ^ 0x5a5a3177);
}
"#;
        let code = crate::hlsl::dxc_compile_for("copy/compute recorder fixture", SHADER, "main", "cs_6_0")?;
        let len = 256;
        let (upload, src) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, len, D3D12_RESOURCE_FLAG_NONE)?;
        let (input, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_FLAG_NONE)?;
        let (output, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
        let (readback, dst) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, len, D3D12_RESOURCE_FLAG_NONE)?;
        for (res, label) in [(&upload, "upload"), (&input, "input"), (&output, "output"), (&readback, "readback")] {
            record::name(res, label);
        }
        // SAFETY: all native command objects and mapped buffers remain live
        // through completion and all consumer work is fenced.
        unsafe {
            let bytes: Vec<u8> = (0..len as usize).map(|i| (i * 13 + 19) as u8).collect();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), src, bytes.len());
            let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind, ..Default::default()
            });
            let (direct, copy, compute) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?,
                queue(D3D12_COMMAND_LIST_TYPE_COPY)?, queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?);
            let mut draw_worker = Worker::new(&device, &direct)?;
            let gate: ID3D12Fence = device.CreateFence(4, D3D12_FENCE_FLAG_NONE)?;
            let copied: ID3D12Fence = device.CreateFence(8, D3D12_FENCE_FLAG_NONE)?;
            let finished: ID3D12Fence = device.CreateFence(12, D3D12_FENCE_FLAG_NONE)?;
            gate.Signal(5)?;
            copy.Signal(&copied, 9)?;
            let mut target: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 16, Height: 16, DepthOrArraySize: 1, MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut target,
            )?;
            let target = target.context("direct fixture target")?;
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
            })?;
            let rtv = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);
            let list = |kind| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list = device.CreateCommandList(0, kind, &allocator, None)?;
                Ok((allocator, list))
            };
            for frame in 0..4 {
                let (_alloc, draw) = list(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                draw.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], None);
                draw.Close()?;
                direct.ExecuteCommandLists(&[Some(draw.cast()?)]);
                {
                    let _ours = Ours::new();
                    draw_worker.idle()?;
                }
                if frame == 3 {
                    let (_copy_alloc, copy_list) = list(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    copy_list.CopyBufferRegion(&input, 0, &upload, 0, len);
                    copy_list.Close()?;
                    let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
                    let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })?;
                    let (_compute_alloc, compute_list) = list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
                    compute_list.ResourceBarrier(&[gpu::transition(&output, ALL, COMMON, uav)]);
                    compute_list.SetComputeRootSignature(&root);
                    compute_list.SetPipelineState(&pso);
                    compute_list.SetComputeRootShaderResourceView(0, input.GetGPUVirtualAddress());
                    compute_list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                    compute_list.Dispatch(1, 1, 1);
                    compute_list.ResourceBarrier(&[gpu::transition(&output, ALL, uav, COPY_SOURCE)]);
                    compute_list.CopyBufferRegion(&readback, 0, &output, 0, len);
                    compute_list.Close()?;
                    copy.Wait(&gate, 6)?;
                    copy.ExecuteCommandLists(&[Some(copy_list.cast()?)]);
                    copy.Signal(&copied, 10)?;
                    compute.Wait(&copied, 10)?;
                    compute.ExecuteCommandLists(&[Some(compute_list.cast()?)]);
                    compute.Signal(&finished, 13)?;
                    assert_eq!(copied.GetCompletedValue(), 9, "the native copy is still behind its original wait");
                    gate.Signal(6)?;
                    let event = CreateEventW(None, false, false, None)?;
                    finished.SetEventOnCompletion(13, event)?;
                    let waited = WaitForSingleObject(event, 10_000);
                    CloseHandle(event)?;
                    assert_eq!(waited, WAIT_OBJECT_0);
                    let actual = std::slice::from_raw_parts(dst, len as usize);
                    let expected: Vec<_> = bytes.chunks_exact(4).flat_map(|b| {
                        (u32::from_le_bytes(b.try_into().unwrap()) ^ 0x5a5a3177).to_le_bytes()
                    }).collect();
                    assert_eq!(actual, expected);
                }
                record::present(&target, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
        }
        assert_eq!(record::finished(), Some(folder.clone()));
        record::unhook(&device);
        let frame = wire::Frame::read(&folder.join("frame.bin"))?;
        let trace = Trace::read(&folder)?;
        assert_eq!(trace.initial_fences, [(0, 5), (1, 9), (2, 12)]);
        assert_eq!(trace.events.last(), Some(&Event::host_signal(0, 6)));
        assert!(trace.events.iter().any(|event| matches!(event.op, Op::Wait { fence: 0, value: 6 })));
        let batches: Vec<_> = trace.events.iter().filter_map(|event| match event.op {
            Op::Execute { batch: Some(batch), lists: 1 } => Some((event.kind, batch)),
            _ => None,
        }).collect();
        assert_eq!(batches, [
            (D3D12_COMMAND_LIST_TYPE_DIRECT.0, 0),
            (D3D12_COMMAND_LIST_TYPE_COPY.0, 1),
            (D3D12_COMMAND_LIST_TYPE_COMPUTE.0, 2),
        ]);
        let list = |batch: usize, kind| -> anyhow::Result<Vec<Cmd>> {
            let list = &frame.lists[frame.submits[batch].lists[0] as usize];
            assert_eq!(list.kind, kind);
            Ok(Cmd::all(&list.commands.0)?)
        };
        let named = |name| frame.resources.iter().find(|r| r.name == name).unwrap().id;
        let state = |name| &frame.resources.iter().find(|r| r.name == name).unwrap().state;
        assert_eq!(state("upload").as_slice(), [D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32]);
        assert_eq!(state("readback").as_slice(), [D3D12_RESOURCE_STATE_COPY_DEST.0 as u32]);
        assert_eq!(list(1, D3D12_COMMAND_LIST_TYPE_COPY.0)?, [Cmd::CopyBuffer {
            dst: named("input"), dst_at: 0, src: named("upload"), src_at: 0, len,
        }]);
        let compute = list(2, D3D12_COMMAND_LIST_TYPE_COMPUTE.0)?;
        let shader = compute.iter().position(|cmd| *cmd == Cmd::Dispatch { groups: [1, 1, 1] }).unwrap();
        assert!(compute[..shader].contains(&Cmd::RootView {
            graphics: false, kind: slot::SRV, param: 0, va: Va::At { res: named("input"), offset: 0 },
        }));
        assert!(compute[..shader].contains(&Cmd::RootView {
            graphics: false, kind: slot::UAV, param: 1, va: Va::At { res: named("output"), offset: 0 },
        }));
        assert!(compute[shader + 1..].contains(&Cmd::CopyBuffer {
            dst: named("readback"), dst_at: 0, src: named("output"), src_at: 0, len,
        }));
        assert!(!frame.pipelines.is_empty() && !frame.roots.is_empty());
        assert!(format!("{:#}", play::verify_queue_trace(&folder).unwrap_err())
            .contains("copy/compute commands were captured without matching"));
        let legacy = play::Player::load(&folder, &play::Options::default()).err().unwrap();
        assert!(format!("{legacy:#}").contains("legacy replay cannot execute captured non-direct"));
        eprintln!("Direct, Copy, Compute payload order preserved with 256 exact GPU bytes and fence baselines 5, 9, 12; CPU released the recorded wait");
        Ok(())
    }

    #[test]
    fn changes_are_found_by_page() {
        let mut live = vec![0u8; 5 * PAGE + 100];
        let mut kept = live.clone();
        let find = |live: &[u8], kept: &mut [u8]| {
            // SAFETY: two arrays of one length.
            unsafe { changed_runs(live.as_ptr(), kept.as_mut_ptr(), live.len()) }
        };
        assert!(find(&live, &mut kept).is_empty());
        live[PAGE + 5] = 1;
        live[2 * PAGE] = 2;
        live[5 * PAGE + 99] = 3;
        assert_eq!(
            find(&live, &mut kept),
            [(PAGE, 3 * PAGE), (5 * PAGE, 5 * PAGE + 100)]
        );
        assert_eq!(live, kept);
        assert!(find(&live, &mut kept).is_empty());
    }

    #[test]
    fn what_a_submission_reads() {
        let mut reads = Reads::default();
        let part = |from, len| Cmd::CopyBuffer {
            dst: 9,
            dst_at: 0,
            src: 1,
            src_at: from,
            len,
        };
        reads.note(&[
            part(100, 50),
            part(4000, 200),
            part(20_000, 1),
            Cmd::CopyTexture {
                dst: Loc::Sub { res: 9, sub: 0 },
                at: [0; 3],
                src: Loc::Placed {
                    res: 2,
                    offset: 4096,
                    format: 28,
                    size: [16, 16, 1],
                    pitch: 256,
                },
                part: None,
            },
            Cmd::Indirect {
                signature: 1,
                most: 1,
                args: 3,
                at: 8,
                count: 0,
                count_at: 0,
            },
            Cmd::RootView {
                graphics: true,
                kind: slot::CBV,
                param: 0,
                va: Va::At { res: 4, offset: 5 },
            },
        ]);
        assert_eq!(reads.pages(1, 1 << 20, false), [(0, 8192), (16384, 20480)]);
        assert_eq!(
            reads.pages(1, 20_100, false),
            [(0, 8192), (16384, 20_100)],
            "its end"
        );
        assert_eq!(reads.pages(2, 1 << 20, false), [(4096, 8192)]);
        assert_eq!(reads.pages(3, 100, false), [(0, 100)]);
        assert_eq!(reads.pages(4, 100, false), [(0, 100)]);
        assert_eq!(
            reads.pages(5, 100, true),
            [(0, 100)],
            "a descriptor names it"
        );
        assert!(reads.pages(5, 100, false).is_empty() && reads.pages(9, 100, false).is_empty());
    }

    #[test]
    fn zeros() {
        assert!(zero(&[]));
        assert!(zero(&[0; 1001]));
        for i in [0, 7, 500, 1000] {
            let mut b = [0u8; 1001];
            b[i] = 1;
            assert!(!zero(&b));
        }
    }
}
