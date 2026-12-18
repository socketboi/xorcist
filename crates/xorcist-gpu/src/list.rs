//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;
#[cfg(windows)]
pub(crate) mod dma;
#[cfg(windows)]
mod vrs;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<SharedUploads>,
    /// Explicit guest closed state (distinct from internal segment cuts).
    closed: AtomicBool,
    command_flags: std::sync::atomic::AtomicU32,
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<crate::host::HostList>>,
    #[cfg(windows)]
    native_recording: bool,
    /// A selector cut has a logical tail until the next native command.
    #[cfg(windows)]
    replay_tail: bool,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    #[cfg(windows)]
    submitted_version: std::sync::Mutex<Option<RecordedVersion>>,
    #[cfg(windows)]
    open: std::sync::Weak<OpenSubmission>,
    #[cfg(windows)]
    published: Vec<(Vec<ValueWait>, Detached)>,
    /// With `XORCIST_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
    continuation: Option<(ValueWait, std::sync::Arc<MeshContinuation>)>,
}

#[cfg(windows)]
impl Part {
    fn detach_into(self, segments: &mut Vec<(Vec<ValueWait>, Detached)>, assets: &std::sync::Arc<RecordingAssets>) {
        let Self { waits, host, continuation } = self;
        let native = Detached::new(host, assets.clone());
        let next = continuation.map(|(wait, continuation)| {
            (vec![wait], native.continuation_only(continuation))
        });
        segments.push((waits, native));
        segments.extend(next);
    }
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

#[cfg(windows)]
impl List {
    fn host(&self) -> Option<&crate::host::HostList> {
        self.host.get()?.as_ref()
    }

    fn recording_host(&self) -> Option<&crate::host::HostList> {
        if !self.native_recording { return None }
        self.host.get_or_init(|| {
            let gpu = crate::host::host()?;
            // A selector prefix has already closed. Its guest version keeps
            // the prefix and successor in order and can replay both. An
            // explicitly submitted open generation uses its existing path.
            let host = if self.replay_tail && self.open.strong_count() == 0
                && !native_compute(self.kind) && let Some(prefix) = self.earlier.last()
            {
                gpu.new_selector_tail(&prefix.host).ok()
            } else {
                fresh_list(self.kind)
            };
            let host = host.unwrap_or_else(||
                crate::host::fail(format_args!("could not allocate the native recording for a guest command list")));
            if self.replay_tail {
                self.state.lock().unwrap_or_else(|e| e.into_inner()).replay(&host);
            }
            Some(host)
        }).as_ref()
    }

    fn replace_host(&mut self, next: Option<crate::host::HostList>) -> Option<crate::host::HostList> {
        let current = self.host.take().flatten();
        if let Some(next) = next {
            self.host = std::sync::OnceLock::from(Some(next));
        }
        current
    }
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    with_state_on(host_list(this), this, std::any::type_name_of_val(&f), f);
}

/// As [`with_state`], for a call that only changes what the next draw or
/// dispatch binds, which records nothing until then: not counted as a title
/// call ([`crate::host::HostList::title_call`]); an indirect execution held
/// back may still be joined if the binding stays as it was
/// ([`crate::indirect::merge`]).
#[cfg(windows)]
fn with_binding(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    // SAFETY: binding changes are stored on the guest list and only become
    // native commands when a consumer needs them.
    let Some(list) = (unsafe { this.cast::<List>().as_ref() }) else { return };
    if !list.native_recording { return }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let method = std::any::type_name_of_val(&f);
    f(&mut list.state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::recorded(started);
        crate::copystat::by_method(method, started);
    }
}

/// As [`with_state`], for a call that sets state straight onto the host
/// list and records no work (viewports, scissors, targets, the topology): a
/// mesh pipeline bound stays bound (`crate::mesh_rest`), so the state set
/// between mesh dispatches binds nothing again.
#[cfg(windows)]
fn with_set_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let list = host_list_held(this);
    if let Some(list) = list {
        list.title_call_keeping_mesh();
    }
    with_state_on(list, this, std::any::type_name_of_val(&f), f);
}

/// As [`with_state`], with `list`, the host list of `this` as it was taken.
/// `method`: the type name of the call's closure, which names the method
/// (`XORCIST_CALL_STATS=1`, [`crate::copystat::by_method`]).
#[cfg(windows)]
fn with_state_on(
    list: Option<&crate::host::HostList>,
    this: This,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] method: &'static str,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = list else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::recorded(started);
        crate::copystat::by_method(method, started);
    }
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `XORCIST_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    // run_external records this call through with_state.
    if host_list_held(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// A hardware ray-tracing structure operation (`XORCIST_HW_RT=1`,
/// [`crate::hwrt`]) at this place of title list `this`: [`external`] work, so
/// it runs in the list's order with `XORCIST_THIN=1` and the title's binding
/// is set again after the instance remapping's dispatch. (Ported from
/// Leslie-d-a's hardware RT fork 61e389e0, which gave it an op of its own.)
#[cfg(windows)]
pub(crate) fn record_hwrt(this: This, op: crate::hwrt::HwRtOp) {
    external(this, Box::new(move |host| crate::hwrt::execute_op(host, op)));
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        // The layer's own work in the title's list (the upscaler, frame
        // generation's inputs): its uses of aliased textures are the
        // layer's, `crate::alias_rt::Via::Layer`.
        // (Work that reads where the title does names its own site inside.)
        if crate::alias_rt::layer(crate::alias_rt::Site::External, || work(host)) {
            state.replay(host);
        }
    });
}

/// The host list behind a title list, if there is a host GPU, for a call
/// that records into it: counted as a title call, which records an
/// indirect execution held back first ([`crate::host::HostList::title_call`]).
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let list = recording_list(this)?;
    list.flush_mapped_depth();
    Some(list)
}

#[cfg(windows)]
fn recording_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if let Some(list) = unsafe { this.cast::<List>().as_ref() }
        && list.open.strong_count() != 0
        && automatic_kickoffs(list)
        && list.host().is_some_and(|host| host.title_calls() >= 4096)
    {
        kickoff_x(this);
    }
    let list = host_list_held(this)?;
    list.title_call();
    Some(list)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn submission_address(this: This) -> Option<usize> {
    let list = unsafe { this.cast::<List>().as_ref() }?;
    let version = list.submitted_version.lock().unwrap_or_else(|e| e.into_inner());
    let host = match &*version {
        Some(version) => version.0.last().map(|(_, segment)| segment.host()),
        None => list.host(),
    }?;
    Some(std::ptr::from_ref(host) as usize)
}

/// As [`host_list`], not counted as a title call and recording nothing:
/// for an indirect execution, which may join the one held back
/// ([`crate::indirect::merge`]), and for calls that only change the binding
/// ([`with_binding`]).
#[cfg(windows)]
fn host_list_held<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    if list.closed.load(Ordering::Acquire) { list.host() } else { list.recording_host() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct Detached {
    recording: std::sync::Arc<RecordedSegment>,
    descriptor_snapshot: Option<crate::descriptor::NativeDescriptorSnapshot>,
    continuation: Option<std::sync::Arc<MeshContinuation>>,
}

#[cfg(windows)]
struct RecordedSegment {
    host: crate::host::HostList,
    assets: std::sync::Arc<RecordingAssets>,
}

#[cfg(windows)]
struct RecordingAssets {
    _uploads: SharedUploads,
    state: std::sync::Mutex<crate::draw::State>,
}

#[cfg(all(test, windows))]
pub(crate) fn fixture_segment(host: crate::host::HostList) -> Detached {
    Detached::new(host, std::sync::Arc::new(RecordingAssets {
        _uploads: SharedUploads::default(), state: Default::default(),
    }))
}

#[cfg(windows)]
impl Detached {
    #[expect(clippy::arc_with_non_send_sync, reason = "The native segment retains Weak references and its handoff obeys the existing scheduler contract")]
    fn new(host: crate::host::HostList, assets: std::sync::Arc<RecordingAssets>) -> Self {
        Self { recording: std::sync::Arc::new(RecordedSegment { host, assets }), descriptor_snapshot: None, continuation: None }
    }

    /// The continuation is an ordered queue entry. The prefix owns its
    /// recording assets, and the entry never needs a native list or allocator.
    fn continuation_only(&self, continuation: std::sync::Arc<MeshContinuation>) -> Self {
        Self { recording: self.recording.clone(), descriptor_snapshot: None, continuation: Some(continuation) }
    }

    pub(crate) fn mesh_continuation(&self) -> Option<&MeshContinuation> {
        self.continuation.as_deref()
    }

    pub(crate) fn shares_recording(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.recording.assets, &other.recording.assets)
    }

    pub(crate) fn paired_continuation(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.recording, &other.recording)
            && self.continuation.is_none() && matches!(other.mesh_continuation(), Some(MeshContinuation::Draw(_)))
    }

    fn for_execution(mut self) -> Self {
        self.capture_descriptors();
        self
    }

    fn capture_descriptors(&mut self) {
        if self.continuation.is_some() {
            return;
        }
        if self.host().is_native_compute() {
            self.descriptor_snapshot = self.host().capture_native_descriptors();
        } else {
            #[cfg(feature = "diagnostics")]
            self.host().trace_bound_descriptor_at_execute();
        }
    }

    pub(crate) fn descriptor_snapshot(&self) -> Option<&crate::descriptor::NativeDescriptorSnapshot> {
        self.descriptor_snapshot.as_ref()
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        assert!(self.continuation.is_none(), "a selector continuation is a logical queue turn");
        &self.recording.host
    }

    /// Releases only dynamic descriptor slots after the host fence completes.
    pub(crate) fn release_landed_slots(&mut self) {
        if let Some(recording) = std::sync::Arc::get_mut(&mut self.recording)
            && let Some(assets) = std::sync::Arc::get_mut(&mut recording.assets)
        {
            assets.state.get_mut().unwrap_or_else(|e| e.into_inner()).release_landed_slots();
        }
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        // The submitted host recording was taken from the title list.
        if let Some(recording) = std::sync::Arc::get_mut(&mut self.recording)
            && let Some(assets) = std::sync::Arc::get_mut(&mut recording.assets)
        {
            let state = assets.state.get_mut().unwrap_or_else(|e| e.into_inner());
            state.release_landed_slots();
            state.tables_done(true);
        }
    }

    /// Gives the list's scratch chunks to the next lists once its submission has landed
    /// ([`crate::host::HostList::release_scratch`]), like [`Self::release_tables`].
    pub(crate) fn release_scratch(&self) {
        if std::sync::Arc::strong_count(&self.recording) == 1 {
            self.recording.host.release_scratch();
        }
    }

    pub(crate) fn recycle_read_backs(&mut self) {
        if let Some(recording) = std::sync::Arc::get_mut(&mut self.recording) {
            recording.host.recycle_read_backs();
        }
    }
}

/// A guest Reset drops this owner. Enqueued executions retain their own
/// leases to every segment and to the upload arena shared by those segments.
#[cfg(windows)]
#[derive(Clone)]
struct RecordedVersion(std::sync::Arc<Vec<(Vec<ValueWait>, Detached)>>);

#[cfg(windows)]
impl RecordedVersion {
    #[expect(clippy::arc_with_non_send_sync, reason = "The version is published under the list's version lock and its detached segments follow the queue handoff contract")]
    fn new(segments: Vec<(Vec<ValueWait>, Detached)>) -> Self {
        Self(std::sync::Arc::new(segments))
    }
}

#[cfg(windows)]
pub(crate) struct OpenSubmission {
    list: usize,
    recorder: Option<std::sync::Arc<thin::Recording>>,
    ready: std::sync::Mutex<(Vec<(Vec<ValueWait>, Detached)>, bool)>,
}

#[cfg(windows)]
impl OpenSubmission {
    pub(crate) fn is_closed(&self) -> bool {
        self.ready.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    pub(crate) fn ready(&self) -> bool {
        let queue = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        queue.1 || !queue.0.is_empty()
    }

    fn take(&self) -> (Vec<(Vec<ValueWait>, Detached)>, bool) {
        let mut queue = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        (std::mem::take(&mut queue.0), queue.1)
    }

    pub(crate) fn take_parts(&self) -> (Parts, bool) {
        let (segments, closed) = self.take();
        // A published prefix can have been made before the next section of
        // this open list was recorded. Preserve its native issue boundary.
        (submission_parts(segments, true), closed)
    }

    pub(crate) fn kickoff(&self) {
        if self.recorder.is_some() {
            thin::kickoff_x(self.list as This);
        } else {
            kickoff_x(self.list as This);
        }
    }
}

#[cfg(windows)]
impl Drop for OpenSubmission {
    fn drop(&mut self) {
        list_release(self.list as This);
    }
}

#[cfg(windows)]
pub(crate) fn is_open(this: This) -> bool {
    unsafe { this.cast::<List>().as_ref() }.is_some_and(|list| !list.closed.load(Ordering::Acquire))
}

#[cfg(windows)]
pub(crate) fn supports_chaining(this: This) -> bool {
    const ENABLE_IB_CHAINING: u32 = 0x4;
    unsafe { this.cast::<List>().as_ref() }
        .is_some_and(|list| list.command_flags.load(Ordering::Relaxed) & ENABLE_IB_CHAINING != 0)
}

#[cfg(windows)]
fn automatic_kickoffs(list: &List) -> bool {
    const DISABLE_AUTOMATIC_KICKOFFS: u32 = 0x2;
    list.command_flags.load(Ordering::Relaxed) & DISABLE_AUTOMATIC_KICKOFFS == 0
}

#[cfg(windows)]
pub(crate) fn begin_open(this: This) -> std::sync::Arc<OpenSubmission> {
    begin_open_recording(this, this, None)
}

#[cfg(windows)]
#[expect(clippy::arc_with_non_send_sync, reason = "The open guest list stores a Weak reference and worker access is restricted to published segments")]
fn begin_open_recording(guest: This, back: This, recorder: Option<std::sync::Arc<thin::Recording>>) -> std::sync::Arc<OpenSubmission> {
    // SAFETY: the title serializes Execute, recording, and Close for an
    // open list. The worker uses only the independently published segments.
    let list = unsafe { &mut *back.cast_mut().cast::<List>() };
    if list.open.strong_count() != 0 {
        crate::host::fail(format_args!("Open Execute of an already executing open list"));
    }
    if !list.replay_tail && list.recording_host().is_none() {
        crate::host::fail(format_args!("Open Execute requires a native recording"));
    }
    object::add_ref(guest);
    let open = std::sync::Arc::new(OpenSubmission { list: guest as usize, recorder, ready: Default::default() });
    list.open = std::sync::Arc::downgrade(&open);
    if automatic_kickoffs(list) {
        publish_open(list, &open, true, false);
    }
    open
}

extern "system" fn kickoff_x(this: This) {
    #[cfg(windows)]
    if let Some(list) = unsafe { this.cast_mut().cast::<List>().as_mut() }
        && let Some(open) = list.open.upgrade()
    {
        publish_open(list, &open, true, false);
    }
    #[cfg(not(windows))]
    let _ = this;
}

#[cfg(windows)]
fn publish_open(list: &mut List, open: &OpenSubmission, seal_current: bool, ending: bool) {
    if list.host().is_some_and(|host| ending || seal_current && !host.untouched()) {
        let successor = if ending {
            None
        } else {
            Some(fresh_list(list.kind).unwrap_or_else(|| crate::host::fail(format_args!("cannot allocate the tail of an open command list"))))
        };
        let current = list.replace_host(successor).expect("open list has a host tail");
        current.close();
        list.replay_tail = false;
        list.earlier.push(Part { waits: std::mem::take(&mut list.gate), host: current, continuation: None });
    }
    if list.earlier.is_empty() && !ending {
        return;
    }
    let state = list.state.get_mut().unwrap_or_else(|e| e.into_inner());
    let owned_state = if ending { std::mem::take(state) } else { state.seal_segment() };
    let assets = std::sync::Arc::new(RecordingAssets {
        _uploads: list.uploads.get_mut().unwrap_or_else(|e| e.into_inner()).clone(),
        state: std::sync::Mutex::new(owned_state),
    });
    if let Some(tail) = list.host.get().and_then(Option::as_ref) {
        state.replay(tail);
    }
    let mut segments = Vec::new();
    for part in list.earlier.drain(..) {
        part.detach_into(&mut segments, &assets);
    }
    list.published.extend_from_slice(&segments);
    if ending {
        *list.submitted_version.get_mut().unwrap_or_else(|e| e.into_inner()) =
            Some(RecordedVersion::new(std::mem::take(&mut list.published)));
        list.open = std::sync::Weak::new();
    }
    for (_, detached) in &mut segments {
        detached.capture_descriptors();
    }
    {
        let mut ready = open.ready.lock().unwrap_or_else(|e| e.into_inner());
        ready.0.extend(segments);
        ready.1 = ending;
    }
    crate::queue::release_held();
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put there ([`idle_trim`]).
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `XORCIST_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// For the memory bench (`crate::host::membench`): the host lists idle in
/// [`IDLE`] and the scratch bytes they keep.
#[cfg(all(windows, test))]
pub(crate) fn idle() -> (usize, u64) {
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    (idle.0.len(), idle.1)
}

/// Drop old excess lists only under pressure. Recent lists and a small warm
/// reserve stay reusable; only reset, GPU-complete lists are in IDLE.
#[cfg(windows)]
pub(crate) fn trim_idle(now: u64) {
    const WARM: usize = 16;
    const REST_MS: u64 = 2_000;
    let retired = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        // Share the upstream age calculation; pressure adds a warm reserve.
        let n = stale(idle.0.iter().map(|entry| entry.2), now, REST_MS)
            .min(idle.0.len().saturating_sub(WARM));
        let retired: Vec<Idle> = idle.0.drain(..n).collect();
        idle.1 -= retired.iter().map(|entry| entry.1).sum::<u64>();
        retired
    };
    TRIMMED_LISTS.fetch_add(retired.len() as u64, std::sync::atomic::Ordering::Relaxed);
    // Releasing D3D12 objects and returning scratch must not hold the pool lock.
    drop(retired);
}

// Idle-list trim: memory stack by skornuta (skornuta/xorcist-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).

/// Idle lists destroyed by [`idle_trim`] since the start.
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// After how many seconds an idle list nobody took is destroyed, with its
/// command allocators: `XORCIST_LIST_POOL_IDLE_S=<seconds>`, or with
/// `XORCIST_ALLOCATOR_TRIM=1` its time (`crate::host::allocator_trim`);
/// neither: never, as before. The pool is last in, first out, so the
/// oldest entries are the surplus of a spike.
#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("XORCIST_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

/// How many of the first of `pushed_at` (oldest first) are older than
/// `max_age` at `now`.
#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

/// Whether host lists that have run are used again (on by default;
/// `XORCIST_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
pub(crate) fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_LIST_POOL").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
pub(crate) fn reuse_selector_segments() -> bool {
    crate::toggled!("XORCIST_SELECTOR_SEGMENT_REUSE")
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
pub(crate) fn native_compute(kind: u32) -> bool {
    kind == 2 && crate::device::newer() && crate::asked_for!("XORCIST_NATIVE_COMPUTE")
}

#[cfg(windows)]
pub(crate) fn is_native_compute_list(guest: This) -> bool {
    // SAFETY: this is called for non-DMA guest command lists.
    unsafe { guest.cast::<List>().as_ref() }.is_some_and(|list| native_compute(list.kind))
}

#[cfg(windows)]
#[track_caller]
fn fresh_list(kind: u32) -> Option<crate::host::HostList> {
    if native_compute(kind) {
        return crate::host::host().and_then(|host| host.new_typed_list(
            windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        ).ok());
    }
    crate::host::host().and_then(|host| direct_helper(host).ok())
}

/// A Direct recording that can use a retired list and its existing scratch.
#[cfg(windows)]
#[track_caller]
pub(crate) fn direct_helper(host: &crate::host::Host) -> windows::core::Result<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Ok(list),
        None => host.new_list(),
    }
}

/// The synchronous helper has completed its own fence before callers recycle it.
#[cfg(windows)]
pub(crate) fn recycle_direct_helper(list: crate::host::HostList) {
    debug_assert!(list.pending_execution().is_none());
    list.release_recorded_descriptors(true);
    if pools() { recycle_host(list); } else { list.recycle_read_backs(); }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        for &i in ran {
            if let Some(item) = lists.get(i) && std::sync::Arc::strong_count(&item.recording) == 1 {
                item.host().recycle_read_backs();
            }
        }
        return;
    }
    for (i, detached) in lists.into_iter().enumerate() {
        let Ok(RecordedSegment { host, assets }) = std::sync::Arc::try_unwrap(detached.recording) else {
            continue;
        };
        // The descriptor slots and the upload memory its commands named.
        drop(assets);
        if ran.contains(&i) {
            recycle_host(host);
        }
    }
}

/// Completed submissions retain the native allocator for the usual delay.
/// A Direct Series X flight drops its execution lease at the fence. The
/// guest version and other queued executions still own replayable segments.
#[cfg(windows)]
pub(crate) enum Landed {
    Direct(Vec<crate::host::HostList>),
    Other(Vec<Detached>, Vec<usize>),
}

#[cfg(windows)]
impl Landed {
    pub(crate) fn after_fence(lists: Vec<Detached>, ran: Vec<usize>) -> Self {
        if lists.iter().any(|detached| detached.host().is_native_compute())
        {
            return Self::Other(lists, ran);
        }
        let mut hosts = Vec::new();
        for (i, detached) in lists.into_iter().enumerate() {
            if let Some(RecordedSegment { host, assets }) = std::sync::Arc::into_inner(detached.recording) {
                drop(assets);
                let landed = ran.contains(&i);
                host.release_recorded_descriptors(landed);
                if landed {
                    hosts.push(host);
                }
            }
        }
        Self::Direct(hosts)
    }

    #[cfg(test)]
    pub(crate) fn hosts(&self) -> impl Iterator<Item = &crate::host::HostList> {
        let (hosts, lists) = match self {
            Self::Direct(hosts) => (hosts.as_slice(), &[][..]),
            Self::Other(lists, _) => (&[][..], lists.as_slice()),
        };
        hosts.iter().chain(lists.iter().map(Detached::host))
    }

    pub(crate) fn recycle(self) {
        match self {
            Self::Other(lists, order) => recycle(lists, &order),
            Self::Direct(hosts) if pools() => hosts.into_iter().for_each(recycle_host),
            Self::Direct(hosts) => hosts.iter().for_each(crate::host::HostList::recycle_read_backs),
        }
    }
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires a physical Direct D3D12 adapter"]
fn direct_fence_releases_descriptors_independently_of_allocator_parking() -> anyhow::Result<()> {
    fence_releases_descriptors(crate::console::Console::SeriesX, false)
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires a physical Direct D3D12 adapter"]
fn direct_series_s_fence_releases_descriptors_independently_of_allocator_parking() -> anyhow::Result<()> {
    fence_releases_descriptors(crate::console::Console::SeriesS, false)
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires D3D12 and XORCIST_THIN=1 without RAW twins in a separate process"]
fn thin_series_s_uses_the_same_descriptor_pool_and_fence_lifetime() -> anyhow::Result<()> {
    fence_releases_descriptors(crate::console::Console::SeriesS, true)
}

#[cfg(all(test, windows))]
fn fence_releases_descriptors(console: crate::console::Console, thin_recording: bool) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use crate::descriptor::{self, SparseSlots, TableRecord, View};
    use std::sync::Arc;

    crate::console::set(console);
    ensure!(thin::on() == thin_recording, "unexpected recording mode");
    let host = crate::host::host().context("D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(thin_recording || !software);
    let (guest, handle) = descriptor::test_view_heap(2);
    let heap = descriptor::heap(guest);
    let native = heap.host().context("descriptor heap")?;
    ensure!(native.indexed_dynamic_slots());
    let capacity = native.free_dynamic();
    let (buffer, data) = host.upload_buffer_own(256).context("selector buffer")?;
    // SAFETY: this live buffer covers the CBV's full 256-byte range.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    descriptor::create_cbv(std::ptr::null(), &[gpu as u32, (gpu >> 32) as u32, 256, 0], handle);
    let view = descriptor::view(handle).context("guest CBV")?;
    assert_eq!(view, View::Constant(gpu, 256));
    let stamp = descriptor::record_at(handle).context("guest generation")?;
    let remaining_count = capacity.checked_sub(259).context("room for table and selector")?;
    let remaining = native.dynamic_table(remaining_count).context("reserve the rest of the pool")?;
    let table = native.dynamic_table(258).context("reserve the 258-slot table")?;
    assert_eq!(table, remaining + remaining_count);
    let (lease, slot) = SparseSlots::reserve(heap, 1).context("last descriptor slot")?;
    native.constant_at(slot, &buffer, gpu, 256);
    let row = TableRecord::retain_sparse(heap, handle, &view, stamp, Arc::new(lease), Some(&buffer))
        .context("independent descriptor lease")?;
    let (readback, result) = host.shared_buffer(4).context("readback")?;
    let list = host.new_list()?;
    list.defer_native_descriptor(row);
    // SAFETY: the upload and CPU-visible destination cover the copied dword.
    unsafe {
        data.cast::<u32>().write(0x1234_abcd);
        list.list.CopyBufferRegion(&readback, 0, &buffer, 0, 4);
    }
    list.changed_something();
    list.close();
    let retained_references = crate::host::references(&buffer);
    let version = Detached::new(list, Arc::new(RecordingAssets {
        _uploads: SharedUploads::default(), state: Default::default(),
    }));
    let execute = version.clone();
    let queued = version.clone();
    host.execute(&[execute.host()]);
    let first = Landed::after_fence(vec![execute], vec![0]);
    assert_eq!(native.free_dynamic(), 0, "the guest can still execute this version");
    drop(version);
    assert_eq!(native.free_dynamic(), 0, "a queued execution still owns the slot after guest Reset");
    assert_eq!(native.shows(slot, &buffer), Some(true));
    host.execute(&[queued.host()]);
    // SAFETY: the completed Direct fence makes the readback visible to the CPU.
    assert_eq!(unsafe { result.cast::<u32>().read() }, 0x1234_abcd);
    let second = Landed::after_fence(vec![queued], vec![0]);
    assert!(matches!(&second, Landed::Direct(hosts) if hosts.len() == 1));
    assert_eq!(native.free_dynamic(), 1, "the slot returns before native allocator recycling");
    assert_eq!(crate::host::references(&buffer) + 2, retained_references,
        "the last fence releases the record and private slot references without the allocator delay");
    let (reused, index) = SparseSlots::reserve(heap, 1).context("reallocate the retired slot")?;
    assert_eq!(slot, index);
    drop(reused);
    native.release(native.id(), table, 258, true);
    native.release(native.id(), remaining, remaining_count, true);
    assert_eq!(native.free_dynamic(), capacity);
    first.recycle();
    second.recycle();
    descriptor::test_release_heap(guest);
    ensure!(host.log_messages().is_none(), "D3D12 descriptor retirement produced debug messages");
    eprintln!("{adapter}, {}, Thin={thin_recording}: reused the last slot of {capacity} after the final native fence", console.name());
    Ok(())
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires a physical Direct D3D12 adapter"]
fn dynamic_resource_is_released_only_after_final_execution() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::sync::Arc;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
        D3D12_FENCE_FLAG_NONE, D3D12_SHADER_BYTECODE, ID3D12CommandList, ID3D12CommandQueue,
        ID3D12Fence, ID3D12PipelineState, ID3D12RootSignature,
    };
    use windows::core::{Interface, s};

    let host = crate::host::host().context("D3D12 host")?;
    let (adapter, software) = host.adapter_name().context("adapter")?;
    ensure!(!software);
    let shader = crate::host::compile(r#"
#define RS "DescriptorTable(CBV(b0)), UAV(u0)"
cbuffer Data : register(b0) { uint value; }
RWStructuredBuffer<uint> output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { output[0] = value; }
"#, s!("main"), s!("cs_5_1"))?;
    // SAFETY: the compiled shader contains its root signature and lives through PSO creation.
    let (root, pso) = unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
        let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        })?;
        (root, pso)
    };
    let (guest, _) = crate::descriptor::test_view_heap(2);
    let native = crate::descriptor::heap(guest).host().context("descriptor heap")?;
    let slot = native.dynamic(1).context("dynamic slot")?;
    let (buffer, data) = host.upload_buffer_own(256).context("source")?;
    let baseline_refs = crate::host::references(&buffer);
    // SAFETY: the live upload buffer covers the CBV.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    native.constant_at(slot, &buffer, gpu, 256);
    assert_eq!(crate::host::references(&buffer), baseline_refs + 1);
    let (readback, result) = host.shared_buffer(4).context("readback")?;
    let list = host.new_list()?;
    // SAFETY: the mapped source and UAV are live, and the CBV is in the bound heap.
    unsafe {
        data.cast::<u32>().write(0x1234_abcd);
        list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list.SetComputeRootDescriptorTable(0, native.gpu_handle(slot));
        list.list.SetComputeRootUnorderedAccessView(1, readback.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
    }
    list.changed_something();
    list.close();
    let mut state = crate::draw::State::default();
    state.test_keep_dynamic(guest as usize, native.id(), slot, 1);
    let version = Detached::new(list, Arc::new(RecordingAssets {
        _uploads: SharedUploads::default(), state: std::sync::Mutex::new(state),
    }));
    let mut first = version.clone();
    let mut queued = version.clone();
    first.release_tables();
    assert_eq!(crate::host::references(&buffer), baseline_refs + 1, "an unsubmitted version retains its resource");
    host.execute(&[first.host()]);
    // SAFETY: execute waits for its Direct fence before returning.
    assert_eq!(unsafe { result.cast::<u32>().read() }, 0x1234_abcd);
    first.release_tables();
    assert_eq!(crate::host::references(&buffer), baseline_refs + 1, "a queued execution retains its resource");
    drop(version);
    drop(first);
    // SAFETY: the first execution has finished and the mapped output is writable.
    unsafe { result.cast::<u32>().write(0) };
    host.execute(&[queued.host()]);
    // SAFETY: execute waits for its Direct fence before returning.
    assert_eq!(unsafe { result.cast::<u32>().read() }, 0x1234_abcd);
    queued.release_tables();
    assert_eq!(crate::host::references(&buffer), baseline_refs, "the final completed execution releases the slot's resource");
    drop(queued);

    let slot = native.dynamic(1).context("dynamic slot after replay")?;
    native.constant_at(slot, &buffer, gpu, 256);
    let mut guest_list = boxed(0, std::ptr::null(), false);
    let allocator = Box::new(Allocator { object: Object::new(&ALLOCATOR_FUNCTIONS), kind: 0 });
    let allocator_this = std::ptr::from_ref(allocator.as_ref()).cast::<Object>();
    let guest_this = std::ptr::from_mut(guest_list.as_mut()).cast::<Object>().cast_const();
    guest_list.state.lock().unwrap_or_else(|e| e.into_inner())
        .test_keep_dynamic(guest as usize, native.id(), slot, 1);
    let host_list = guest_list.recording_host().context("guest host list")?;
    // SAFETY: the source, mapped UAV, descriptor heap, pipeline and root signature are live.
    unsafe {
        result.cast::<u32>().write(0);
        host_list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
        host_list.list.SetComputeRootSignature(&root);
        host_list.list.SetPipelineState(&pso);
        host_list.list.SetComputeRootDescriptorTable(0, native.gpu_handle(slot));
        host_list.list.SetComputeRootUnorderedAccessView(1, readback.GetGPUVirtualAddress());
        host_list.list.Dispatch(1, 1, 1);
    }
    host_list.changed_something();
    assert_eq!(close(guest_this), S_OK);
    let version = submitted_version(guest_this).context("guest recorded version")?;
    let mut execution = version.0.first().context("guest segment")?.1.clone();
    // SAFETY: fresh fences on the live D3D12 device.
    let (gate, done): (ID3D12Fence, ID3D12Fence) = unsafe {
        (host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
    };
    // SAFETY: this test owns a separate Direct queue on the live device.
    let queue: ID3D12CommandQueue = unsafe {
        host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
        })?
    };
    let command: ID3D12CommandList = execution.host().list.cast()?;
    struct FinishBlockedWork(ID3D12Fence, ID3D12Fence);
    impl Drop for FinishBlockedWork {
        fn drop(&mut self) {
            // SAFETY: both fences outlive the blocked queue work.
            unsafe {
                if let Err(error) = self.0.Signal(1) {
                    crate::host::fail(format_args!("failed to release test queue gate: {error}"));
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while self.1.GetCompletedValue() == 0 {
                    if std::time::Instant::now() >= deadline {
                        crate::host::fail(format_args!("timed out waiting for the blocked queue test"));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }
    // SAFETY: the closed list and its recording remain live through the completion fence.
    unsafe {
        queue.Wait(&gate, 1)?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if let Err(error) = queue.Signal(&done, 1) {
            crate::host::fail(format_args!("could not signal blocked Direct test: {error}"));
        }
    }
    let guard = FinishBlockedWork(gate.clone(), done.clone());
    assert_eq!(reset(guest_this, allocator_this, std::ptr::null()), S_OK);
    assert_eq!(crate::host::references(&buffer), baseline_refs + 1, "Reset must not release a queued execution's resource");
    drop(guard);
    // SAFETY: the completion fence remains live.
    ensure!(unsafe { done.GetCompletedValue() } == 1, "Direct execution did not complete");
    // SAFETY: the completion fence has passed and the output remains mapped.
    assert_eq!(unsafe { result.cast::<u32>().read() }, 0x1234_abcd);
    execution.release_tables();
    assert_eq!(crate::host::references(&buffer), baseline_refs, "Reset recording releases its resource after the fence");
    drop(execution);
    drop(guest_list);

    let direct_slot = native.dynamic(1).context("Direct slot")?;
    let compute_slot = native.dynamic(1).context("Compute slot")?;
    native.constant_at(direct_slot, &buffer, gpu, 256);
    native.constant_at(compute_slot, &buffer, gpu, 256);
    let (compute_output, compute_data) = host.shared_buffer(4).context("Compute output")?;
    let direct_list = host.new_list()?;
    let compute_list = host.new_typed_list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
    for (list, slot, output) in [(&direct_list, direct_slot, &readback), (&compute_list, compute_slot, &compute_output)] {
        // SAFETY: both open lists use live descriptor and UAV resources.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootDescriptorTable(0, native.gpu_handle(slot));
            list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
        }
        list.changed_something();
        list.close();
    }
    let assets = |slot| {
        let mut state = crate::draw::State::default();
        state.test_keep_dynamic(guest as usize, native.id(), slot, 1);
        Arc::new(RecordingAssets { _uploads: SharedUploads::default(), state: std::sync::Mutex::new(state) })
    };
    let mut direct = Detached::new(direct_list, assets(direct_slot));
    let compute = Detached::new(compute_list, assets(compute_slot));
    // SAFETY: the test owns this Compute queue and its fences.
    let (queue, gate, done): (ID3D12CommandQueue, ID3D12Fence, ID3D12Fence) = unsafe {
        (host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default()
        })?, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
    };
    let command: ID3D12CommandList = compute.host().list.cast()?;
    // SAFETY: the closed Compute recording stays live until its fence passes.
    unsafe {
        result.cast::<u32>().write(0);
        compute_data.cast::<u32>().write(0);
        queue.Wait(&gate, 1)?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if let Err(error) = queue.Signal(&done, 1) {
            crate::host::fail(format_args!("could not signal blocked Compute test: {error}"));
        }
    }
    let guard = FinishBlockedWork(gate, done.clone());
    host.execute(&[direct.host()]);
    // SAFETY: the Direct submission has completed and the output remains mapped.
    assert_eq!(unsafe { result.cast::<u32>().read() }, 0x1234_abcd);
    // SAFETY: the Compute queue is still held by the unsignalled gate.
    assert_eq!(unsafe { done.GetCompletedValue() }, 0);
    direct.release_tables();
    assert_eq!(crate::host::references(&buffer), baseline_refs + 1, "Compute retains its own descriptor resource");
    drop(direct);
    drop(guard);
    // SAFETY: the Compute fence passed and the output remains mapped.
    ensure!(unsafe { done.GetCompletedValue() } == 1, "Compute execution did not complete");
    assert_eq!(unsafe { compute_data.cast::<u32>().read() }, 0x1234_abcd);
    drop(compute);
    crate::descriptor::test_release_heap(guest);
    eprintln!("{adapter}: dynamic resources survived replay, queued Reset and independent Compute work");
    Ok(())
}

#[cfg(windows)]
fn recycle_host(host: crate::host::HostList) {
    if host.is_native_compute() {
        return;
    }
    if host.has_shared_allocator() {
        host.recycle_selector_segment();
        return;
    }
    if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
        // Its submission has run: its read-backs serve another list.
        host.recycle_read_backs();
        return;
    }
    // As the title's reset does: what the list kept for its commands
    // goes, its allocators stay.
    host.reset();
    let bytes = host.scratch_kept();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
        let now = crate::host::now_ms();
        idle.0.push(Idle(host, bytes, now));
        idle.1 += bytes;
        // With `XORCIST_ALLOCATOR_TRIM=1` (memory stack by skornuta,
        // skornuta/xorcist-memory-stack 57fb136, GPL-3.0): lists the
        // frames did not need for that long are destroyed, with their
        // allocators. Their submissions have run, as every idle list's.
        if let Some(secs) = idle_trim() {
            let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
            let gone: Vec<Idle> = idle.0.drain(..n).collect();
            idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
            TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            drop(idle);
            drop(gone);
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) -> bool {
    cut_after(this, wait, None)
}

#[cfg(windows)]
fn cut_after(this: This, wait: ValueWait, continuation: Option<std::sync::Arc<MeshContinuation>>) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.recording_host() else {
        if wait.prefetch {
            crate::host::fail(format_args!("PFP memory wait requires a host Direct list"));
        }
        return false;
    };
    if current.untouched() {
        list.gate.push(wait);
        return false;
    }
    // A selector continuation already supplies the queue boundary. Keep
    // its tail logical until guest recording needs another native command
    // list. Ordinary waits keep their native tail and allocation fallback.
    let selector = continuation.is_some();
    let tail = if selector {
        None
    } else if let Some(fresh) = fresh_list(list.kind) {
        Some(fresh)
    } else {
        if wait.prefetch {
            crate::host::fail(format_args!("could not retain the command-stream boundary for a PFP memory wait"));
        }
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return false;
    };
    #[cfg(feature = "diagnostics")]
    {
        use windows::core::Interface;
        tracing::debug!(target: "xorcist_gpu::recording", guest = ?this, list = ?current.list.as_raw(),
            selector, open = list.open.strong_count() != 0, prior_parts = list.earlier.len(), "guest segment sealed at wait");
    }
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.replace_host(tail) {
        let waits = std::mem::take(&mut list.gate);
        if !selector { list.gate.push(wait); }
        list.replay_tail = selector;
        #[cfg(feature = "diagnostics")]
        if continuation.is_some() && crate::shadow::burst::enabled() {
            static LOGICAL_TURNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let count = LOGICAL_TURNS.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::info!(count, "recorded selector continuation without a native marker list");
            }
        }
        list.earlier.push(Part { waits, host: done, continuation: continuation.map(|next| (wait, next)) });
    }
    if automatic_kickoffs(list) && let Some(open) = list.open.upgrade() {
        publish_open(list, &open, false, false);
        return true;
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
    true
}

/// End a diagnostic capture after the GPU writes the probe's output. The
/// ordinary guest queue submits the recorded prefix with its original waits.
/// The remaining commands stay behind this private wait until capture stops.
#[cfg(all(windows, feature = "diagnostics"))]
fn finish_pixel_probe_recording(this: This) {
    // SAFETY: this is a guest command list, or null. A probe ticket is
    // recorded on an existing native list.
    let existing = unsafe { this.cast::<List>().as_ref() }.and_then(List::host);
    let list = if reuse_selector_segments() { existing } else { host_list_held(this) };
    let Some(list) = list else { return };
    let Some(token) = crate::pixel_probe::take_terminal(list) else { return };
    if !crate::queue::cuts() {
        crate::host::fail(format_args!("pixel probe requires command lists segmented at memory waits"));
    }
    list.defer_write(token as *mut u8, Written::PixelProbeComplete, 0);
    if let Some(error) = crate::host::made_host().and_then(crate::host::Host::log_messages) {
        crate::host::fail(format_args!("pixel probe recording debug layer: {error}"));
    }
    static GATE: u64 = 0;
    let wait = ValueWait {
        address: (&raw const GATE) as u64,
        comparison: 1,
        reference: 0,
        mask: u32::MAX,
        wide: true,
        prefetch: false,
    };
    if !cut(this, wait) {
        crate::host::fail(format_args!("pixel probe could not seal its command-list prefix"));
    }
}

#[cfg(windows)]
fn draw_with_conditional_depth(this: This, method: &'static str, draw: DrawCall) {
    let fresh_tail = fresh_selector_tail(this);
    let Some(list) = recording_list(this) else { return };
    let mut snapshot = None;
    with_state_on(Some(list), this, method, |list, state| {
        #[cfg(feature = "diagnostics")]
        crate::draw::closed::begin(state, matches!(draw, DrawCall::Mesh(_)), false);
        snapshot = state.prepare_conditional_depth(list);
        if snapshot.is_none() {
            state.bindless_checkpoint = crate::draw::State::checkpoint_draw();
            state.bindless_cut = state.bindless_checkpoint;
            draw.record(list, state);
            state.bindless_checkpoint = false;
            state.bindless_cut = false;
        }
        #[cfg(feature = "diagnostics")]
        { state.closed_measure_kind = None; }
    });
    if seal_bindless_snapshot(this, list, draw, fresh_tail) {
        return;
    }
    if let Some(snapshot) = &snapshot {
        list.conditional_depth_prefix(snapshot.clone());
        // The ordinary part boundary keeps prefix and suffix in the guest
        // queue's FIFO. The suffix's own proof is checked by the issuer.
        static BOUNDARY: u64 = 0;
        if !cut(this, ValueWait {
            address: (&raw const BOUNDARY) as u64, comparison: 8, reference: 0,
            mask: u32::MAX, wide: true, prefetch: false,
        }) {
            crate::host::fail(format_args!("could not segment the conditional depth SRV draw"));
        }
        let Some(suffix) = host_list_held(this) else {
            crate::host::fail(format_args!("conditional depth SRV draw lost its suffix"));
        };
        suffix.conditional_depth_suffix(snapshot.clone());
        with_state_on(Some(suffix), this, method, |list, state| {
            state.with_conditional_depth(list, Some(snapshot.clone()), |state| {
                draw.record(list, state);
            });
        });
    }
}

#[cfg(windows)]
#[derive(Clone, Copy)]
enum DrawCall {
    Draw { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    Mesh([u32; 3]),
    Indirect {
        layout: (u32, u32, u32),
        address: u64,
        count: Option<u64>,
        resources: [usize; 2],
        offsets: [u64; 2],
        #[cfg(feature = "diagnostics")]
        signature_kind: u32,
    },
}

#[cfg(windows)]
impl DrawCall {
    /// Keep a signature and the named resources, never a CPU copy of the
    /// GPU-generated records. Each Execute must still resolve both ranges
    /// against its own live backing in the original queue position.
    fn validate_operands(self) -> bool {
        let Self::Indirect { layout: (kind, stride, max), resources, offsets, address, count, .. } = self else {
            return true;
        };
        let Some(bytes) = indirect_record_bytes(&[[kind, 0, 0, 0]], stride, max) else { return false };
        let resolve = |i: usize, len| {
            let (base, width) = crate::resource::buffer_bytes(resources[i] as This)?;
            indirect_buffer_address(base as u64, width, offsets[i], len)
        };
        matches!(kind, 0 | 1 | 10) && resolve(0, bytes) == Some(address)
            && match count {
                Some(at) => resolve(1, 4) == Some(at),
                None => resources[1] == 0,
            }
    }

    #[cfg(feature = "diagnostics")]
    fn profile_arguments(self) -> (&'static str, [u32; 5]) {
        match self {
            Self::Draw { count, instances, first, first_instance } => ("draw", [count, instances, first, 0, first_instance]),
            Self::Indexed { count, instances, first, base, first_instance } =>
                ("indexed", [count, instances, first, base as u32, first_instance]),
            Self::Mesh([x, y, z]) => ("mesh", [x, y, z, 0, 0]),
            Self::Indirect { layout: (kind, stride, count), count: counter, .. } =>
                ("indirect", [kind, stride, count, u32::from(counter.is_some()), 0]),
        }
    }

    fn record(self, list: &crate::host::HostList, state: &mut crate::draw::State) {
        match self {
            Self::Draw { count, instances, first, first_instance } =>
                state.draw(list, count, instances, first, first_instance),
            Self::Indexed { count, instances, first, base, first_instance } =>
                state.draw_indexed(list, count, instances, first, base, first_instance),
            Self::Mesh(groups) => state.dispatch_mesh(list, groups),
            Self::Indirect { layout, address, count, .. } => {
                if !self.validate_operands() {
                    crate::host::fail(format_args!("protected ExecuteIndirect lost its original argument or count range"));
                }
                if !state.execute_indirect(list, layout, address, count) {
                    crate::host::fail(format_args!("could not record the protected indirect draw"));
                }
            }
        }
    }
}

#[cfg(windows)]
pub(crate) enum MeshContinuation {
    Draw(Box<PendingMesh>),
    Refuse(String),
}

#[cfg(windows)]
pub(crate) struct PendingMesh {
    snapshot: std::sync::Arc<crate::bindless_snapshot::Snapshot>,
    bindings: std::sync::Mutex<crate::draw::State>,
    selector_stages: Vec<crate::bindless_snapshot::SelectorStage>,
    call: DrawCall,
    objects: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    trace_record: Option<TraceRecording>,
}

#[cfg(all(windows, feature = "diagnostics"))]
struct TraceRecording {
    id: u64,
    executions: std::sync::atomic::AtomicU64,
}

#[cfg(all(windows, feature = "diagnostics"))]
impl TraceRecording {
    fn new() -> Option<Self> {
        use std::sync::atomic::AtomicU64;
        static NEXT: AtomicU64 = AtomicU64::new(1);
        crate::asked_for!("XORCIST_EXECUTION_TRACE").then(|| Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed), executions: AtomicU64::new(0),
        })
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
struct TracedExecution {
    id: u64,
    occurrence: u64,
    queue: usize,
    call: DrawCall,
    root: Option<String>,
    selectors: blake3::Hash,
    leases: blake3::Hash,
    selector_work: [usize; 6],
}

#[cfg(windows)]
impl Drop for PendingMesh {
    fn drop(&mut self) {
        for &address in &self.objects {
            crate::object::release_retained(address as This);
        }
    }
}

#[cfg(windows)]
impl MeshContinuation {
    pub(crate) fn segment_operands_valid(&self) -> bool {
        matches!(self, Self::Draw(draw) if draw.call.validate_operands())
    }

    pub(crate) fn waiting_for_snapshot(&self) -> Option<std::sync::Arc<crate::bindless_snapshot::Snapshot>> {
        match self {
            Self::Draw(draw) if !draw.snapshot.ready() => Some(draw.snapshot.clone()),
            _ => None,
        }
    }

    pub(crate) fn execute(&self, host: &crate::host::Host, guest: usize) {
        self.issue(host, guest, &[], |_| Vec::new()).finish();
    }

    pub(crate) fn packet_targets(&self) -> Option<crate::draw::PacketTargets> {
        let Self::Draw(draw) = self else { return None };
        if !draw.call.validate_operands() { return None }
        draw.bindings.lock().unwrap_or_else(|e| e.into_inner()).packet_targets()
    }

    pub(crate) fn issue(
        &self, host: &crate::host::Host, guest: usize, rest: &[Detached],
        take_snapshots: impl FnOnce(&[crate::host::HostList]) -> Vec<Detached>,
    ) -> MeshRetirement {
        let n = 1 + rest.len();
        let mut lists = Vec::<crate::host::HostList>::with_capacity(n);
        let mut members = Vec::<MeshMember>::with_capacity(n);
        let draws = std::iter::once(self).chain(rest.iter().map(|d| d.mesh_continuation().expect("compiled continuation")))
            .map(|pending| match pending {
                Self::Draw(draw) => draw.as_ref(),
                Self::Refuse(reason) => crate::host::fail(format_args!("{reason}")),
            });
        #[cfg(feature = "diagnostics")]
        let start = std::time::Instant::now();
        let mut prepared = Vec::new();
        if n > 1 && crate::asked_for!("XORCIST_QUEUE_LEVELS") {
            let _span = crate::timeline::span("selector.packet-levels");
            prepared.extend(draws.clone().map(|draw| draw.inputs()));
            let mut jobs: Vec<_> = draws.clone().zip(&mut prepared).filter_map(|(draw, (proof, state))| {
                (!draw.selector_stages.is_empty()).then(|| crate::bindless_snapshot::ChainJob::new(
                    proof, &draw.selector_stages, Some(state.selector_heap())))
            }).collect();
            crate::bindless_snapshot::resolve_mesh_packet(host, guest, &mut jobs)
                .unwrap_or_else(|| crate::host::fail(format_args!("could not resolve packet selector dependencies")));
        }
        let mut resolved = prepared.into_iter();
        for draw in draws {
            let previous = members.last().map(|m| m.state.bindless_guard.as_ref().expect("preceding predicate"));
            let (list, member) = draw.prepare(host, guest, previous, resolved.next(),
                #[cfg(feature = "diagnostics")]
                members.is_empty().then_some(start));
            for producer in &lists {
                if let Err(reason) = producer.compile_packet_successor(&list) {
                    crate::host::fail(format_args!("protected segment lost ordered dependency: {reason}"));
                }
            }
            lists.push(list);
            members.push(member);
        }
        let batch_prefix = crate::asked_for!("XORCIST_BINDLESS_BATCH_PREFIX");
        let tracked = batch_prefix && members.iter().all(|m| m.state.can_share_guarded_graphics_fence());
        if batch_prefix && !tracked {
            crate::queue::selector_batch_refused("guarded pipeline side effects");
        }
        let next = if tracked { take_snapshots(&lists) } else { Vec::new() };
        let joined_prefix = !next.is_empty();
        let can_pipeline = n == 1 && tracked && !joined_prefix && lists[0].can_pipeline_selector_prefix();
        let recording = host.issue_direct_segment(lists, Some(guest), next, true);
        MeshRetirement {
            // ready() takes the channel result and drops its submission ID.
            #[cfg(feature = "diagnostics")]
            checked: recording.submission_number(),
            recording, members, joined_prefix, can_pipeline,
            #[cfg(feature = "diagnostics")]
            pipelined_prefix: None,
        }
    }
}

#[cfg(windows)]
thread_local! {
    static BYTE_ATOMIC_SCRATCH: std::cell::RefCell<Option<crate::byte_texture::Scratch>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(windows)]
impl PendingMesh {
    fn inputs(&self) -> (crate::bindless_snapshot::Proof, crate::draw::State) {
        let proof = self.snapshot.take_proof().unwrap_or_else(||
            crate::host::fail(format_args!("mesh continuation has no completed selector snapshot")));
        let state = self.bindings.lock().unwrap_or_else(|e| e.into_inner()).draw_bindings();
        (proof, state)
    }

    fn prepare(
        &self, host: &crate::host::Host, guest: usize, previous: Option<&crate::bindless_snapshot::Guard>,
        resolved: Option<(crate::bindless_snapshot::Proof, crate::draw::State)>,
        #[cfg(feature = "diagnostics")] start: Option<std::time::Instant>,
    ) -> (crate::host::HostList, MeshMember) {
        #[cfg(feature = "diagnostics")]
        let mut profile = crate::bindless_snapshot::profile_mode()
            .map(|_| [start.unwrap_or_else(std::time::Instant::now); 6]);
        let mut span = crate::timeline::span("selector.prefix-proof");
        let needs_chain = resolved.is_none() && !self.selector_stages.is_empty();
        let (mut proof, mut state) = resolved.unwrap_or_else(|| self.inputs());
        let submission = proof.submission();
        span.next("selector.resolve-chain");
        if needs_chain {
            crate::bindless_snapshot::resolve_mesh_chain(host, guest, &mut proof, &self.selector_stages, state.selector_heap())
                .unwrap_or_else(|| crate::host::fail(format_args!(
                    "could not resolve dependent mesh selectors after submission {submission}")));
        }
        #[cfg(feature = "diagnostics")]
        if let Some(times) = &mut profile { times[1] = std::time::Instant::now(); }
        span.next("selector.record-guard");
        let list = direct_helper(host).unwrap_or_else(|error|
            crate::host::fail(format_args!("could not allocate mesh continuation: {error}")));
        state.bindless_guard = Some(match previous {
            Some(guard) => crate::bindless_snapshot::Guard::record_after(&list, &proof, Some(guard)),
            None => crate::bindless_snapshot::Guard::record(&list, &proof),
        }
            .unwrap_or_else(|| crate::host::fail(format_args!("could not record mesh selector verification"))));
        #[cfg(feature = "diagnostics")]
        if let Some(times) = &mut profile { times[2] = std::time::Instant::now(); }
        span.next("selector.record-draw");
        state.bindless_proof = Some(proof);
        if let Some((extent, texture)) = BYTE_ATOMIC_SCRATCH.take() {
            list.recycle_byte_atomic_scratch(extent, texture);
        }
        state.replay(&list);
        self.call.record(&list, &mut state);
        #[cfg(feature = "diagnostics")]
        if let Some(times) = &mut profile { times[3] = std::time::Instant::now(); }
        span.next("selector.check-consumed");
        let sources = state.take_selector_sources();
        let proof = state.bindless_proof.take().expect("protected mesh selector proof");
        if !proof.consumed_by(&sources) {
            crate::host::fail(format_args!("protected mesh draw did not consume its selector proof"));
        }
        #[cfg(feature = "diagnostics")]
        let traced = self.trace_record.as_ref().map(|record| {
            let (selectors, leases) = proof.rounds.execution_digests();
            TracedExecution { id: record.id, occurrence: record.executions.fetch_add(1, Ordering::Relaxed),
                queue: guest, call: self.call, root: state.trace_graphics_root(), selectors, leases,
                selector_work: proof.mixed_timeline() }
        });
        list.retain_mesh_proof(proof.rounds, sources);
        let guard = state.bindless_guard.as_ref().expect("protected mesh predicate");
        guard.record_result(&list);
        let scratch = list.park_byte_atomic_scratch();
        list.close();
        span.next("selector.submit-draw");
        #[cfg(feature = "diagnostics")]
        if let Some(times) = &mut profile { times[4] = std::time::Instant::now(); }
        (list, MeshMember {
            state, scratch, submission,
            #[cfg(feature = "diagnostics")]
            traced,
            #[cfg(feature = "diagnostics")]
            profile: profile.map(|times| (self.call, times)),
        })
    }
}

/// Keep each recording and its status until every Execute on this fence
/// has landed. Report selector and sparse failures in original command order.
#[cfg(windows)]
pub(crate) struct MeshRetirement {
    recording: crate::host::DirectRetirement,
    members: Vec<MeshMember>,
    #[cfg(feature = "diagnostics")]
    checked: Option<u64>,
    joined_prefix: bool,
    can_pipeline: bool,
    #[cfg(feature = "diagnostics")]
    pipelined_prefix: Option<u64>,
}

#[cfg(windows)]
struct MeshMember {
    state: crate::draw::State,
    scratch: Option<crate::byte_texture::Scratch>,
    submission: u64,
    #[cfg(feature = "diagnostics")]
    profile: Option<(DrawCall, [std::time::Instant; 6])>,
    #[cfg(feature = "diagnostics")]
    traced: Option<TracedExecution>,
}

#[cfg(windows)]
impl MeshRetirement {
    pub(crate) fn shared_submission(&self) -> Option<u64> {
        self.joined_prefix.then(|| self.recording.submission_number()).flatten()
    }

    pub(crate) fn can_pipeline(&self) -> bool { self.can_pipeline }

    pub(crate) fn note_pipelined_prefix(&mut self, submission: u64) {
        #[cfg(feature = "diagnostics")]
        { self.pipelined_prefix = (submission != 0).then_some(submission); }
        #[cfg(not(feature = "diagnostics"))]
        let _ = submission;
    }

    pub(crate) fn ready(&mut self) -> bool {
        self.recording.ready()
    }

    pub(crate) fn finish(self) {
        let _span = crate::timeline::span("selector.retire-draw");
        #[cfg(feature = "diagnostics")]
        let checked = self.checked;
        // The interval from the last Close through the shared retirement
        // belongs to the packet once. Do not charge later recording time
        // or the common fence to every command in the diagnostic sum.
        #[cfg(feature = "diagnostics")]
        let mut retired_from = self.members.last().and_then(|member| member.profile.map(|(_, times)| times[4]));
        let lists = self.recording.wait();
        let count = self.members.len();
        assert_eq!(lists.len(), count, "checked Direct lost a packet member");
        for (i, (member, list)) in self.members.into_iter().zip(lists).enumerate() {
            member.finish(list,
                #[cfg(feature = "diagnostics")]
                (checked, self.pipelined_prefix, self.joined_prefix && i + 1 == count, i, count),
                #[cfg(feature = "diagnostics")]
                retired_from);
            #[cfg(feature = "diagnostics")]
            if retired_from.is_some() { retired_from = Some(std::time::Instant::now()); }
            #[cfg(not(feature = "diagnostics"))]
            let _ = i;
        }
    }
}

#[cfg(windows)]
impl MeshMember {
    fn finish(mut self, list: crate::host::HostList,
        #[cfg(feature = "diagnostics")] packet: (Option<u64>, Option<u64>, bool, usize, usize),
        #[cfg(feature = "diagnostics")] retired_from: Option<std::time::Instant>,
    ) {
        let submission = self.submission;
        let guard = self.state.bindless_guard.take().expect("protected mesh predicate");
        if !guard.matched() {
            crate::host::fail(format_args!("mesh selector changed after snapshot submission {submission}"));
        }
        #[cfg(feature = "diagnostics")]
        guard.report_sparse_provenance(submission);
        #[cfg(feature = "diagnostics")]
        guard.report_indirect(submission);
        if let Some((index, dimension)) = guard.missing_sparse_texture() {
            if index == u32::MAX {
                crate::host::fail(format_args!("draw selected a sparse texture descriptor outside the addressable heap range, submission {submission}"));
            }
            #[cfg(feature = "diagnostics")]
            {
                list.report_sparse_miss(index);
                crate::descriptor::host::view_history::report(index);
                tracing::warn!(index, slot = %crate::descriptor::host::slot_story(index), "sparse texture slot at completion");
            }
            crate::host::fail(format_args!("draw selected an unresolved sparse {dimension} descriptor at heap index {index}, submission {submission}"));
        }
        #[cfg(feature = "diagnostics")]
        guard.report_residency(submission);
        guard.publish_resident_tables();
        guard.recycle_result();
        BYTE_ATOMIC_SCRATCH.set(self.scratch);
        #[cfg(feature = "diagnostics")]
        if let Some(trace) = self.traced {
            let (checked, pipelined_prefix, joined_prefix, member_index, packet_size) = packet;
            let (kind, args) = trace.call.profile_arguments();
            let (argument, counter, signature) = match trace.call {
                DrawCall::Indirect { address, count, signature_kind, .. } =>
                    (Some(address), count, Some(signature_kind)),
                _ => (None, None, None),
            };
            tracing::info!(target: "xorcist_gpu::execution_trace", frame = crate::frame::current(),
                recording = trace.id, occurrence = trace.occurrence, queue = trace.queue,
                prefix = submission, ?checked, kind, ?args, ?signature, ?argument, ?counter,
                root = ?trace.root, pso = ?list.protected_pipeline_names(), selectors = %trace.selectors,
                leases = %trace.leases, joined_prefix = usize::from(joined_prefix),
                ?pipelined_prefix, member_index, packet_size,
                conditional_jobs = trace.selector_work[0], conditional_words = trace.selector_work[1],
                selector_helper_submissions = trace.selector_work[2], selector_helper_readbacks = trace.selector_work[3],
                selector_elided_submissions = trace.selector_work[4], selector_elided_readbacks = trace.selector_work[5],
                "protected execution retired");
        }
        #[cfg(feature = "diagnostics")]
        if let Some((call, mut times)) = self.profile {
            times[5] = std::time::Instant::now();
            let [start, chain, guard, record, submit, end] = times;
            let (kind, args) = call.profile_arguments();
            tracing::info!(target: "xorcist_gpu::protected_profile", submission, kind, ?args,
                pso = %list.protected_pipeline_names(), frame = crate::frame::current(),
                chain_us = (chain - start).as_micros(), guard_us = (guard - chain).as_micros(),
                record_us = (record - guard).as_micros(), close_us = (submit - record).as_micros(),
                retire_us = (end - retired_from.unwrap_or(submit)).as_micros(), "protected Draw profile");
        }
        recycle_direct_helper(list);
        tracing::debug!(target: "xorcist_gpu::htile_binding", submission, "retired bindless draw continuation");
    }
}

#[cfg(windows)]
fn fresh_selector_tail(this: This) -> bool {
    // SAFETY: the title's recording entry points pass one of our lists.
    unsafe { this.cast::<List>().as_ref() }.is_some_and(|list| {
        list.replay_tail && list.host().is_none() && list.open.strong_count() == 0
    })
}

#[cfg(windows)]
fn seal_bindless_snapshot(this: This, list: &crate::host::HostList, call: DrawCall, fresh_tail: bool) -> bool {
    let continuation = if let Some(reason) = list.take_mesh_refusal() {
        MeshContinuation::Refuse(reason)
    } else if let Some(snapshot) = list.bindless_recording() {
        if fresh_tail { list.mark_private_selector_tail(); }
        let mut bindings = None;
        with_state_on(Some(list), this, "bindless draw bindings", |_, state| {
            bindings = Some((state.draw_bindings(), state.take_selector_stages()));
        });
        let (bindings, selector_stages) = bindings.expect("mesh checkpoint retains bindings");
        let mut objects: Vec<_> = bindings.draw_objects().collect();
        if let DrawCall::Indirect { resources, .. } = call {
            objects.extend(resources.into_iter().filter(|&address| address != 0));
        }
        for &object in &objects {
            crate::object::add_ref(object as This);
        }
        MeshContinuation::Draw(Box::new(PendingMesh {
            snapshot, bindings: std::sync::Mutex::new(bindings), selector_stages, call, objects,
            #[cfg(feature = "diagnostics")]
            trace_record: TraceRecording::new(),
        }))
    } else {
        return false;
    };
    if !cut_after(this, ValueWait {
        address: (&raw const SELECTOR_BOUNDARY) as u64, comparison: 8, reference: 0,
        mask: u32::MAX, wide: true, prefetch: false,
    }, Some(std::sync::Arc::new(continuation))) {
        crate::host::fail(format_args!("could not segment the bindless selector GPU snapshot"));
    }
    true
}

#[cfg(windows)]
fn record_mesh(this: This, groups: [u32; 3], method: &'static str) {
    draw_with_conditional_depth(this, method, DrawCall::Mesh(groups));
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    let version = list.submitted_version.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(version) = &*version {
        return version.0.len() > 1 || version.0.first().is_some_and(|(waits, _)| !waits.is_empty());
    }
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Publish this recording once, then lease its existing segments.
#[cfg(windows)]
fn submitted_version(this: This) -> Option<RecordedVersion> {
    if this.is_null() {
        return None;
    }
    let list = this.cast_mut().cast::<List>();
    // SAFETY: the title passes a live list, and may not Reset while
    // publishing it. The version lock serializes deferred Execute calls.
    let mut version = unsafe { &(*list).submitted_version }.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(version) = &*version {
        return Some(version.clone());
    }
    let (host, earlier, gate, assets) = unsafe {
        let materialized = (*list).host().is_some();
        let host = if !materialized && (*list).replay_tail {
            debug_assert!((*list).gate.is_empty());
            None
        } else {
            (*list).recording_host()?;
            let host = (*list).replace_host(None)?;
            if !materialized { host.leave_open(); }
            host.close_if_left_open();
            Some(host)
        };
        let earlier = std::mem::take(&mut (*list).earlier);
        let gate = std::mem::take(&mut (*list).gate);
        let uploads = (*list).uploads.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let state = std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
        (host, earlier, gate, std::sync::Arc::new(RecordingAssets {
            _uploads: uploads,
            state: std::sync::Mutex::new(state),
        }))
    };
    let mut segments = Vec::with_capacity(earlier.len() + 1);
    for part in earlier {
        part.detach_into(&mut segments, &assets);
    }
    segments.extend(host.map(|host| (gate, Detached::new(host, assets))));
    let sealed = RecordedVersion::new(segments);
    *version = Some(sealed.clone());
    Some(sealed)
}

/// Expand each execution in FIFO, including a repeated list with waits.
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let segments = lists.iter().filter_map(|&list| submitted_version(list))
        .flat_map(|version| (0..version.0.len()).map(move |index| version.0[index].clone()))
        .map(|(waits, list)| (waits, list.for_execution()));
    submission_parts(segments, false)
}

/// A checked continuation occupies its own guest queue turn. It can only
/// publish its successors after retiring the GPU predicate and sparse status.
#[cfg(windows)]
fn submission_parts(segments: impl IntoIterator<Item = (Vec<ValueWait>, Detached)>, preserve_boundaries: bool) -> Parts {
    let mut parts: Parts = Vec::new();
    let mut extend_native = false;
    for (waits, segment) in segments {
        let checked = segment.mesh_continuation().is_some();
        if extend_native && !checked && waits.is_empty() {
            let (_, lists, order) = parts.last_mut().expect("there is a preceding native part");
            order.push(lists.len());
            lists.push(segment);
        } else {
            parts.push((waits, vec![segment], vec![0]));
        }
        extend_native = !checked && !preserve_boundaries;
    }
    parts
}

/// Lease the closed lists in one batch when there are no internal waits.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken = Vec::with_capacity(lists.len());
    for version in lists.iter().filter_map(|&list| submitted_version(list)) {
        for (waits, detached) in version.0.iter() {
            assert!(waits.is_empty(), "commands with internal waits require the segmented queue path");
            taken.push(detached.clone().for_execution());
        }
    }
    let order = (0..taken.len()).collect();
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, 0, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, desc.flags, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    flags: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if kind == 3 && crate::device::newer() {
        return dma::create(iid, out);
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.command_flags.store(flags, Ordering::Relaxed);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    let list = boxed(kind, pipeline, false);
    list.command_flags.store(flags, Ordering::Relaxed);
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        closed: AtomicBool::new(false),
        command_flags: std::sync::atomic::AtomicU32::new(0),
        #[cfg(windows)]
        host: Default::default(),
        #[cfg(windows)]
        native_recording: !thin,
        #[cfg(windows)]
        replay_tail: false,
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        submitted_version: Default::default(),
        #[cfg(windows)]
        open: Default::default(),
        #[cfg(windows)]
        published: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
/// `XORCIST_LIST_PUT_CHECK=1`: logs the first time a list's put pointer
/// or a limit is not zero at its Close, Reset or submission, with the
/// title's caller; `=2` also sets them back to zero. Off: 0.
fn put_check() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XORCIST_LIST_PUT_CHECK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// [`put_check`] for each list at `at`, called from the title's own call.
#[inline(never)]
pub(crate) fn check_put(lists: &[This], at: &str) {
    let on = put_check();
    if on == 0 {
        return;
    }
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists; the title's inlined code writes these
        // words behind our back, so they are read as memory.
        let put = unsafe { std::ptr::read_volatile(&raw const (*list).put) };
        if put == [0; 5] {
            continue;
        }
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&(this as usize)) {
            seen.push(this as usize);
            tracing::warn!(
                at,
                list = ?this,
                // SAFETY: as above.
                kind = unsafe { (*list).kind },
                put = format_args!("{:#x?}", put),
                caller = crate::object::caller(2),
                zeroed = on == 2,
                "a list's put pointer or limit is not zero"
            );
        }
        if on == 2 {
            // SAFETY: as above.
            unsafe { std::ptr::write_volatile(&raw mut (*list).put, [0; 5]) };
        }
    }
}

extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    check_put(&[this], "Close");
    #[cfg(windows)]
    if let Some(list) = unsafe { this.cast_mut().cast::<List>().as_mut() }
        && let Some(open) = list.open.upgrade()
    {
        publish_open(list, &open, true, true);
        list.closed.store(true, Ordering::Release);
        return S_OK;
    }
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { &*this.cast::<List>() }
            .closed
            .store(true, Ordering::Relaxed);
    }
    #[cfg(windows)]
    if let Some(host) = host_list_held(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if unsafe { &*this.cast::<List>() }.open.strong_count() != 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    check_put(&[this], "Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    unsafe { &(*this.cast::<List>()).uploads }
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone_from(&SharedUploads::default());
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        list.replay_tail = false;
        if let Some(version) = list.submitted_version.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let segments: Vec<_> = std::sync::Arc::unwrap_or_clone(version.0).into_iter().map(|(_, segment)| segment).collect();
            let order: Vec<_> = (0..segments.len()).collect();
            recycle(segments, &order);
        }
        // A submitted recording owns its former host list. The next one
        // takes a native list when it first records a command.
        if let Some(host) = list.host() {
            host.title_call();
            host.flush_mapped_depth();
            if host.has_shared_allocator() {
                list.host.take();
            } else {
                host.reset();
            }
        } else {
            list.host.take();
        }
        list.state.get_mut().unwrap_or_else(|e| e.into_inner()).reset(pipeline);
    }
    // SAFETY: the title passes one of our lists.
    unsafe { &*this.cast::<List>() }
        .closed
        .store(false, Ordering::Relaxed);
    crate::pipeline::bound(pipeline);
    S_OK
}

extern "system" fn clear_state(this: This, pipeline: This) {
    const DIRECT: u32 = 0;
    const COMPUTE: u32 = 2;
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    if !matches!(list.kind, DIRECT | COMPUTE) || list.closed.load(Ordering::Relaxed) {
        return;
    }
    #[cfg(windows)]
    with_state(this, |host, state| {
        // SAFETY: the current host segment is open. Draws and dispatches
        // bind the translated pipeline on demand.
        unsafe { host.list.ClearState(None) };
        state.clear_state(pipeline);
    });
    crate::pipeline::bound(pipeline);
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

#[cfg(test)]
impl Barrier {
    pub(crate) fn named_uav(resource: This) -> Self {
        Self { first: resource, ..UAV_BARRIER }
    }

    #[cfg(windows)]
    pub(crate) fn copy_destination_to_source(resource: This) -> Self {
        Self { kind: 0, flags: 0, first: resource, second: (0x400_u64 << 32) | u64::from(u32::MAX), last: 0x800 }
    }
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            if (b.second >> 32) as u32 != b.last as u32 {
                require_no_physical_htile("ResourceBarrier transition", b.first, std::ptr::null());
            }
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            // (A state change: for aliased textures, no texel read or
            // written by it, `crate::alias_rt::Via`.)
            let (texture, before) =
                crate::alias_rt::via(crate::alias_rt::Via::Barrier, || list.transition(b.first, wanted))?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => {
            require_no_physical_htile("ResourceBarrier aliasing", b.first, b.second as This);
            Some(Barrier {
                first: if b.first.is_null() { b.first } else { host(b.first)? },
                second: if b.second == 0 { 0 } else { host(b.second as This)? as u64 },
                ..*b
            })
        }
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether a full wait recorded now in the title list `this` has anything
/// to wait for (`crate::draw::State::wait_needed`).
#[cfg(windows)]
fn wait_needed(this: This) -> bool {
    let mut needed = true;
    with_state(this, |list, state| needed = state.wait_needed(list));
    needed
}

/// `XORCIST_BARRIER_STATS`: the title's wait for shader writes just recorded on `this`
/// (`global`: for every resource).
#[cfg(windows)]
fn title_wait(this: This, global: bool) {
    if crate::barstat::on() {
        with_state(this, |_, state| state.bar.wait(global));
    }
}

/// `XORCIST_WAIT_SHARE=1`: a full wait of the title is left out when the
/// call recorded before it on the same host list was a full wait too, with
/// only bindings since (pipeline, tables, views, constants, fixed function
/// state): no shader ran that a second wait could order. Only in lists whose
/// calls are written down ([`thin`]), where every call between the two is
/// seen ([`thin::binds_only`]).
fn wait_share() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XORCIST_WAIT_SHARE").as_deref() == Ok("1"))
}

thread_local! {
    /// While a written-down list is made ([`thin`]) with `wait_share`: the
    /// host list whose last recorded call was a full wait, 0 if the last
    /// was other work. `None` otherwise.
    static QUIET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Whether a full wait on `list` can be left out (`wait_share`). If not,
/// the one about to be recorded is noted.
#[cfg(windows)]
fn wait_shared(list: &crate::host::HostList) -> bool {
    use windows::core::Interface;
    let at = list.list.as_raw() as usize;
    match QUIET.get() {
        Some(q) if q == at => {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsLeftOut, 1);
            true
        }
        Some(_) => {
            QUIET.set(Some(at));
            false
        }
        None => false,
    }
}

/// `XORCIST_UAV_FOLD=1`: the unordered access barriers of one title call
/// fold into one on every resource when it has one (or names a buffer,
/// [`barrier`]), and none is kept when nothing that writes was recorded in
/// the list since our last full wait (as `XORCIST_QUIET_WAITS` for the
/// title's own). Off by default; the census is counted either way.
pub(crate) fn uav_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XORCIST_UAV_FOLD").as_deref() == Ok("1"))
}

/// Leaves out the unordered access barriers of `host` that `wrote` (a
/// shader, copy or clear since the last full wait) and `all` (a wait for
/// every resource asked for besides) make needless, keeping the rest in
/// order at the front. How many stay, and whether one on every resource
/// goes after them.
fn fold_uavs(host: &mut [Barrier], wrote: bool, all: bool) -> (usize, bool) {
    let all = wrote && (all || host.iter().any(|b| b.kind == 2 && b.first.is_null()));
    let mut n = 0;
    for i in 0..host.len() {
        if host[i].kind == 2 && (all || !wrote) {
            continue;
        }
        host[n] = host[i];
        n += 1;
    }
    (n, all)
}

/// The census of [`uav_fold`] for a call's host barriers, with a wait for
/// buffers asked for or not.
#[cfg(feature = "diagnostics")]
fn uav_census(host: &[Barrier], buffers: bool, wrote: bool) {
    use crate::copystat::{C, add};
    let globals = host.iter().filter(|b| b.kind == 2 && b.first.is_null()).count() as u64;
    let named = host.iter().filter(|b| b.kind == 2 && !b.first.is_null()).count() as u64;
    add(C::UavGlobals, globals);
    add(C::UavOnResources, named);
    let waits = globals + named + u64::from(buffers);
    if !wrote {
        add(C::UavQuiet, waits);
    } else if globals > 0 || buffers {
        add(C::UavFolded, waits - 1);
    }
}

/// How many of a call's host barriers stay, and whether a wait for every
/// resource goes after them: for buffers as before, or as [`uav_fold`] says.
#[cfg(windows)]
fn uav_waits(this: This, list: &crate::host::HostList, host: &mut [Barrier], on_buffers: bool) -> (usize, bool) {
    let named = on_buffers || host.iter().any(|b| b.kind == 2);
    let mut wrote = true;
    if named && (uav_fold() || cfg!(feature = "diagnostics")) {
        with_state(this, |list, state| wrote = state.wrote_since_wait(list));
    }
    #[cfg(feature = "diagnostics")]
    if named {
        uav_census(host, on_buffers, wrote);
    }
    if !uav_fold() {
        let all = on_buffers && wait_needed(this) && (!host.is_empty() || !wait_shared(list));
        #[cfg(feature = "diagnostics")]
        if all {
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        return (host.len(), all);
    }
    let (n, all) = fold_uavs(host, wrote, on_buffers);
    let all = all && (n > 0 || !wait_shared(list));
    if all {
        with_state(this, |_, state| state.waited());
        #[cfg(feature = "diagnostics")]
        if on_buffers {
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
    }
    (n, all)
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        let on_buffers = barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        });
        let submit = |slice: &[Barrier]| {
            if slice.iter().any(|h| h.kind == 2) {
                title_wait(this, slice.iter().any(|h| h.kind == 2 && h.first.is_null()));
            }
            if slice.is_empty() {
                return;
            }
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    slice.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { crate::barstat::rb(&list.list, host) };
        };
        // With `XORCIST_NARROW_BARRIERS` (`legacy`), skip read-only buffer
        // transitions and split-barrier begins, and scope write-involving
        // buffer barriers to all overlapping host buffer copies.
        if crate::host::place::narrow_legacy() {
            let mut host: Vec<Barrier> = barriers
                .iter()
                .filter_map(|b| host_barrier(list, b))
                .collect();
            use std::sync::atomic::Ordering::Relaxed;
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::core::Interface;
            const BEGIN_ONLY: u32 = 1;
            let enhanced = crate::host::host().is_some_and(crate::host::place::enhanced_barriers);
            let (mut skipped, mut narrowed, mut need_global) = (0u64, 0u64, false);
            let mut enhanced_bufs: Vec<D3D12_BUFFER_BARRIER> = Vec::new();
            let mut seen_bufs: Vec<This> = Vec::new();
            for b in barriers {
                if b.kind == 1 || b.first.is_null() {
                    continue;
                }
                let Some((data, size)) = crate::resource::buffer_bytes(b.first) else {
                    continue;
                };
                if b.kind == 0
                    && (b.flags & BEGIN_ONLY != 0
                        || !buffer_transition_needs_uav((b.second >> 32) as u32, b.last as u32))
                {
                    skipped += 1;
                    continue;
                }
                let shadows = crate::shadow::peek_overlapping(data as u64, size);
                if !shadows.is_empty() {
                    for shadow in shadows {
                        let raw = shadow.buffer.as_raw().cast_const().cast();
                        if enhanced {
                            if !seen_bufs.contains(&raw) {
                                seen_bufs.push(raw);
                                list.keep(&shadow.buffer);
                                enhanced_bufs.push(D3D12_BUFFER_BARRIER {
                                    SyncBefore: D3D12_BARRIER_SYNC_ALL,
                                    SyncAfter: D3D12_BARRIER_SYNC_ALL,
                                    AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                                    pResource: std::mem::ManuallyDrop::new(Some(shadow.buffer.clone())),
                                    Offset: 0,
                                    Size: u64::MAX,
                                });
                            }
                        } else if !host.iter().any(|h| h.kind == 2 && h.first == raw) {
                            list.keep(&shadow.buffer);
                            host.push(Barrier {
                                kind: 2,
                                flags: 0,
                                first: raw,
                                second: 0,
                                last: 0,
                            });
                        }
                    }
                    narrowed += 1;
                } else {
                    need_global = true;
                }
            }
            if skipped > 0 {
                crate::host::place::NARROW_STATS[4].fetch_add(skipped, Relaxed);
            }
            if narrowed > 0 {
                crate::host::place::NARROW_STATS[5].fetch_add(narrowed, Relaxed);
            }
            if !enhanced_bufs.is_empty() {
                let emitted = if let Some(list7) = list.list7() {
                    let group = [D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: enhanced_bufs.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: enhanced_bufs.as_ptr(),
                        },
                    }];
                    // SAFETY: open list; buffer resources are kept alive on `list` and in `enhanced_bufs`.
                    unsafe { list7.Barrier(&group) };
                    true
                } else {
                    false
                };
                for b in &mut enhanced_bufs {
                    // SAFETY: each entry was created with `ManuallyDrop::new(Some(clone))` once.
                    unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
                }
                if !emitted {
                    need_global = true;
                }
            }
            if need_global {
                host.push(UAV_BARRIER);
                crate::host::place::NARROW_STATS[6].fetch_add(1, Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            submit(&host);
        } else {
            // Every other batch goes through one list, short ones too: with
            // the second wave, a stack array for short batches made foliage
            // vanish. Seen in play, not yet understood.
            let mut host: Vec<Barrier> = barriers
                .iter()
                .filter_map(|b| host_barrier(list, b))
                .collect();
            let (kept, all) = uav_waits(this, list, &mut host, on_buffers);
            host.truncate(kept);
            if all {
                host.push(UAV_BARRIER);
            }
            submit(&host);
        }
        // Mode 2: activations of aliased textures after the batch's own
        // transitions (`crate::alias_rt::strict`).
        list.flush_activations();
    }
    0
}

const PREVENT_PIPELINE_SYNC: u32 = 0x0001_0000;

#[repr(C)]
#[derive(Debug, Default, PartialEq, Eq)]
struct BarrierSyncActions {
    flags: u32,
    control: u32,
    base_address: u64,
    size_in_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, PartialEq, Eq)]
struct BarrierSummaryActions {
    bottom: BarrierSyncActions,
    top: BarrierSyncActions,
    supplemental: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BarrierSummaryActions>() == 56);
    assert!(std::mem::align_of::<BarrierSummaryActions>() == 8);
    assert!(offset_of!(BarrierSummaryActions, top) == 24);
    assert!(offset_of!(BarrierSummaryActions, supplemental) == 48);
};

/// Explicit Gen9-to-Windows state mapping for a committed colour texture
/// with no RT/DS compression metadata. Do not mask off guest state bits.
fn barrier_x_colour_state(guest: u32) -> Option<u32> {
    match guest {
        0 => Some(0), // COMMON
        0x8 => Some(0x8), // UNORDERED_ACCESS
        0x40 => Some(0x40), // NON_PIXEL_SHADER_RESOURCE
        0x80 => Some(0x80), // PIXEL_SHADER_RESOURCE
        0xc0 => Some(0xc0), // both shader-resource states
        0x400 => Some(0x400), // COPY_DEST
        0x800 => Some(0x800), // COPY_SOURCE
        _ => None,
    }
}

enum BarrierXDirective {
    Uav(This),
    BufferTransition { resource: This, before: BufferBarrierAccess, after: BufferBarrierAccess },
    ColourTransition { resource: This, after: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferBarrierAccess {
    CopyDestination,
    CopySource,
}

impl BufferBarrierAccess {
    fn from_guest(state: u32) -> Option<Self> {
        match state {
            0x400 => Some(Self::CopyDestination),
            0x800 => Some(Self::CopySource),
            _ => None,
        }
    }

    #[cfg(windows)]
    fn native(self) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS {
        use windows::Win32::Graphics::Direct3D12::*;
        match self {
            Self::CopyDestination => D3D12_BARRIER_ACCESS_COPY_DEST,
            Self::CopySource => D3D12_BARRIER_ACCESS_COPY_SOURCE,
        }
    }
}

#[cfg(windows)]
enum NativeBarrierX {
    GlobalUav,
    BufferUav(crate::gpu_va::GpuRead),
    MappedUav(std::sync::Arc<[crate::resource::MappedTexturePlane]>),
    ColourUav(std::sync::Arc<crate::resource::HostTexture>),
    BufferTransition { range: crate::gpu_va::GpuRead, before: BufferBarrierAccess, after: BufferBarrierAccess },
    ColourTransition { texture: std::sync::Arc<crate::resource::HostTexture>, after: u32 },
}

#[cfg(windows)]
fn resolve_barrier_x(entry: BarrierXDirective) -> Result<NativeBarrierX, &'static str> {
    let colour = |resource| crate::resource::host_copy(resource)
        .filter(|texture| texture.aliased_rt.is_none() && texture.flags() & 4 != 0)
        .ok_or("colour directive requires one non-aliased native texture");
    Ok(match entry {
        BarrierXDirective::Uav(resource) if resource.is_null() => NativeBarrierX::GlobalUav,
        BarrierXDirective::Uav(resource) => {
            if let Some((region, bytes)) = crate::resource::native_gpu_buffer(resource) {
                NativeBarrierX::BufferUav(crate::gpu_va::GpuRead { target: region.clone(), offset: 0, bytes })
            } else if let Some(planes) = crate::resource::mapped_texture_planes(resource) {
                NativeBarrierX::MappedUav(planes.clone())
            } else {
                NativeBarrierX::ColourUav(colour(resource)?)
            }
        }
        BarrierXDirective::BufferTransition { resource, before, after } => {
            let (region, bytes) = crate::resource::native_gpu_buffer(resource).ok_or("missing native buffer")?;
            NativeBarrierX::BufferTransition {
                range: crate::gpu_va::GpuRead { target: region.clone(), offset: 0, bytes }, before, after,
            }
        }
        BarrierXDirective::ColourTransition { resource, after } => NativeBarrierX::ColourTransition { texture: colour(resource)?, after },
    })
}

fn decode_barrier_x_entry(entry: &Barrier, kind: u32) -> Result<BarrierXDirective, &'static str> {
    if entry.flags != 0 {
        return Err("split barriers and per-directive Xbox flush flags are unsupported");
    }
    match entry.kind {
        2 if entry.first.is_null() || native_uav_barrier_target(entry.first, kind) => Ok(BarrierXDirective::Uav(entry.first)),
        2 => Err("UAV target has no supported native representation"),
        0 if matches!(kind, 0 | 2) && named_native_buffer(entry.first) => {
            let subresource = entry.second as u32;
            let before = BufferBarrierAccess::from_guest((entry.second >> 32) as u32);
            let after = BufferBarrierAccess::from_guest(entry.last as u32);
            match (subresource, before, after) {
                (0 | u32::MAX, Some(before), Some(after)) if before != after => {
                    Ok(BarrierXDirective::BufferTransition { resource: entry.first, before, after })
                }
                _ => Err("native buffer transition requires its sole subresource and distinct copy accesses"),
            }
        }
        0 if kind == 0 && committed_barrier_x_colour(entry.first) => {
            let before = (entry.second >> 32) as u32;
            let after = entry.last as u32;
            if entry.second as u32 != u32::MAX || before == after || barrier_x_colour_state(before).is_none() {
                return Err("transition requires all subresources and a supported distinct before state");
            }
            let after = barrier_x_colour_state(after).ok_or("unsupported transition after state or compression-preservation bits")?;
            Ok(BarrierXDirective::ColourTransition { resource: entry.first, after })
        }
        0 => Err("transition requires a native copy buffer on Direct or Compute, or a non-RT committed colour UAV on Direct"),
        1 => Err("legacy aliasing transition cannot establish physical layout or decompression"),
        _ => Err("unknown barrier directive"),
    }
}

fn named_native_buffer(resource: This) -> bool {
    #[cfg(windows)]
    return crate::resource::is_resource(resource) && crate::resource::native_gpu_buffer(resource).is_some();
    #[cfg(not(windows))]
    {
        let _ = resource;
        false
    }
}

fn committed_barrier_x_colour(resource: This) -> bool {
    #[cfg(windows)]
    return crate::resource::is_resource(resource) && crate::resource::committed_barrier_x_colour(resource);
    #[cfg(not(windows))]
    {
        let _ = resource;
        false
    }
}

/// A report is the union of the effects of the submitted barriers. Only
/// the empty union can currently be reported exactly.
fn validate_barrier_x(
    barriers: &[Barrier],
    flags: u32,
    actions: *mut std::ffi::c_void,
    kind: u32,
) -> Result<(), &'static str> {
    if barriers.is_empty() && matches!(flags, 0 | PREVENT_PIPELINE_SYNC) {
        return Ok(());
    }
    if !matches!(flags, 0 | PREVENT_PIPELINE_SYNC) {
        return Err("unsupported shared flags");
    }
    if !actions.is_null() {
        return Err("Xbox action summaries require native Xbox synchronization");
    }
    for entry in barriers {
        let directive = decode_barrier_x_entry(entry, kind)?;
        if flags == PREVENT_PIPELINE_SYNC
            && !matches!(directive, BarrierXDirective::Uav(resource)
                if named_native_buffer_uav(resource) || committed_barrier_x_colour(resource))
        {
            return Err("PREVENT_PIPELINE_SYNC requires named native linear or uncompressed committed colour UAVs");
        }
    }
    Ok(())
}

fn named_native_buffer_uav(resource: This) -> bool {
    #[cfg(windows)]
    return crate::resource::is_resource(resource)
        && crate::resource::native_gpu_buffer(resource).is_some_and(|(buffer, _)| buffer.unordered());
    #[cfg(not(windows))]
    {
        let _ = resource;
        false
    }
}

fn native_uav_barrier_target(resource: This, kind: u32) -> bool {
    #[cfg(windows)]
    return named_native_buffer_uav(resource) || (crate::resource::is_resource(resource)
        && (crate::resource::mapped_colour_uav(resource)
            || crate::resource::dedicated_colour_uav(resource)
            // Mapped Compute depth views publish back through their colour
            // twins. Order the guest planes, never a Windows DSV as UAV.
            || (kind == 2 && crate::resource::depth_and_unordered(resource)
                && crate::resource::mapped_texture_planes(resource).is_some())));
    #[cfg(not(windows))]
    {
        let _ = (resource, kind);
        false
    }
}

fn require_barrier_x(
    this: This,
    count: u32,
    barriers: *const Barrier,
    flags: u32,
    actions: *mut std::ffi::c_void,
) -> bool {
    let validation = if count == 0 {
        validate_barrier_x(&[], flags, actions, 0)
    } else if barriers.is_null() {
        Err("the barrier array is null")
    } else {
        // SAFETY: the title supplies a live list and `count` live barrier entries.
        let kind = unsafe { (*this.cast::<List>()).kind };
        validate_barrier_x(unsafe { std::slice::from_raw_parts(barriers, count as usize) }, flags, actions, kind)
    };
    if let Err(reason) = validation {
        #[cfg(windows)]
        crate::host::fail(format_args!("ResourceBarrierX: {reason}"));
        #[cfg(not(windows))]
        {
            eprintln!("ResourceBarrierX: {reason}");
            std::process::abort();
        }
    }
    if count == 0 && !actions.is_null() {
        // SAFETY: the title supplies writable, aligned summary storage when
        // requesting the report. No effects or address ranges were emitted.
        unsafe { actions.cast::<BarrierSummaryActions>().write(BarrierSummaryActions::default()) };
    }
    // Gen9 ResourceBarrierX shared flags, Remarks: a suppressed batch still
    // performs transitions and color/depth decompression. Validation admitted
    // only unsplit named UAV directives on linear buffers or committed colour
    // textures without guest compression metadata. Neither has a transition
    // or decompression here. Real accesses retain their mapping and lifetime
    // dependencies independently of this suppressed cache operation.
    count != 0 && flags != PREVENT_PIPELINE_SYNC
}

extern "system" fn barrier_x(
    this: This,
    count: u32,
    barriers: *const Barrier,
    flags: u32,
    actions: *mut std::ffi::c_void,
) {
    if !require_barrier_x(this, count, barriers, flags, actions) {
        return;
    }
    // SAFETY: require_barrier_x validated this guest array.
    let entries = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
    #[cfg(windows)]
    with_state(this, |list, state| {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        // SAFETY: require_barrier_x checked the same live list and array.
        let kind = unsafe { (*this.cast::<List>()).kind };
        // Resolve every native representation before recording the first
        // directive. A failed allocation cannot leave half a batch recorded.
        let plan = entries.iter().map(|entry| decode_barrier_x_entry(entry, kind).and_then(resolve_barrier_x))
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|reason| crate::host::fail(format_args!("ResourceBarrierX: {reason}")));
        let enhanced = plan.iter().any(|entry| matches!(entry, NativeBarrierX::BufferTransition { .. })).then(|| {
            list.list7().filter(|_| crate::host::host().is_some_and(crate::host::place::enhanced_barriers))
                .unwrap_or_else(|| crate::host::fail(format_args!("ResourceBarrierX: copy transition requires enhanced buffer barriers")))
        });
        let mut native = Vec::with_capacity(entries.len());
        let emit = |batch: &mut Vec<D3D12_RESOURCE_BARRIER>| {
            if !batch.is_empty() {
                // SAFETY: the list is recording and owns all named resources.
                unsafe { crate::barstat::rb(&list.list, batch) };
                batch.clear();
            }
        };
        for directive in plan {
            let first = match directive {
                NativeBarrierX::BufferTransition { range, before, after } => {
                    emit(&mut native);
                    let buffer = range.target.buffer().expect("native buffer transition");
                    // CopyBufferRegion's own barriers leave the reserved
                    // resource in COMMON. Its contents have no guest layout
                    // operation. Preserve the named copy ordering and cache
                    // dependency in the same barrier dialect as native copy.
                    // SAFETY: the retained region owns the live resource and the list is recording.
                    unsafe {
                        native_buffer_transition(enhanced.expect("enhanced buffer transition"), buffer,
                            (D3D12_BARRIER_SYNC_COPY, before.native()), (D3D12_BARRIER_SYNC_COPY, after.native()));
                    }
                    list.defer_native_order(range);
                    continue;
                }
                NativeBarrierX::ColourTransition { texture, after } => {
                    emit(&mut native);
                    if let Some((resource, before)) = list.transition_copy(texture, after) {
                        let transition = crate::host::transition(resource, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32));
                        // SAFETY: the tracker owns the texture until retirement.
                        unsafe { crate::barstat::rb(&list.list, &[transition]) };
                    }
                    continue;
                }
                NativeBarrierX::MappedUav(planes) => {
                    // The view ends with a subresource transition. Detile and
                    // retile close their buffer accesses before publication.
                    emit(&mut native);
                    list.finish_mapped_texture_uses();
                    for plane in planes.iter() {
                        list.defer_native_order(plane.source.clone());
                    }
                    continue;
                }
                NativeBarrierX::GlobalUav => std::ptr::null(),
                NativeBarrierX::BufferUav(range) => {
                    let buffer = range.target.buffer().expect("native buffer");
                    list.keep(buffer);
                    let pointer = buffer.as_raw().cast_const().cast();
                    list.defer_native_order(range);
                    pointer
                }
                NativeBarrierX::ColourUav(texture) => {
                    let pointer = texture.texture.as_raw().cast_const().cast();
                    list.hold(Box::new(texture));
                    pointer
                }
            };
            // SAFETY: Barrier has the checked native ABI. The command
            // list holds the named resource until retirement.
            native.push(unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(Barrier { first, ..UAV_BARRIER }) });
        }
        emit(&mut native);
        state.synced();
    });
    #[cfg(not(windows))]
    let _ = entries;
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    ensure_transition(list, list.transition(resource, state), state);
}

#[cfg(windows)]
pub(crate) fn ensure_texture_state(list: &crate::host::HostList, texture: std::sync::Arc<crate::resource::HostTexture>, state: u32) {
    ensure_transition(list, list.transition_copy(texture, state), state);
}

#[cfg(windows)]
fn ensure_transition(
    list: &crate::host::HostList,
    changed: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    state: u32,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = changed {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { crate::barstat::rb(&list.list, &[barrier]) };
    }
    list.flush_activations();
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let placed = list.place_copy(to as usize, from as usize, len);
    let late = !placed && crate::host::place::late_size_copy(to as usize, from as usize, len);
    if placed {
        with_state(this, |_, state| state.copied());
    } else if late {
        list.defer_write(to, Written::From(from as u64), len);
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer, using the GPU when either side has independent GPU VA.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        if let Some((target, bytes)) = crate::resource::native_gpu_buffer(dst) {
            if len == 0 {
                return;
            }
            if dst_offset.checked_add(len).is_none_or(|end| end > bytes) {
                crate::host::fail(format_args!("native guest buffer copy outside its destination"));
            }
            if let Some((source, source_bytes)) = crate::resource::native_gpu_buffer(src) {
                if src_offset.checked_add(len).is_none_or(|end| end > source_bytes) || std::sync::Arc::ptr_eq(source, target) {
                    crate::host::fail(format_args!("invalid source range for native guest buffer copy"));
                }
                let source_buffer = source.buffer().unwrap();
                let destination_buffer = target.buffer().unwrap();
                let barrier = list.list7().unwrap_or_else(|| crate::host::fail(format_args!("native GPU VA copy requires enhanced buffer barriers")));
                use windows::Win32::Graphics::Direct3D12::*;
                list.keep(source_buffer);
                // SAFETY: both resources and their checked ranges are kept
                // through the submission. The recorded access plan orders
                // the copies against their current backing at execution.
                unsafe {
                    list.list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(source_buffer), crate::alias_rt::aliasing_barrier(destination_buffer)]);
                    native_copy_barrier(barrier, source_buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                    native_copy_barrier(barrier, destination_buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                    list.list.CopyBufferRegion(destination_buffer, dst_offset, source_buffer, src_offset, len);
                    native_copy_barrier(barrier, destination_buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                    native_copy_barrier(barrier, source_buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                }
                list.defer_native_read(crate::gpu_va::GpuRead { target: source.clone(), offset: src_offset, bytes: len });
                list.defer_native_write(crate::gpu_va::GpuWrite { target: target.clone(), offset: dst_offset, bytes: len, stores: None, htile: None });
                with_state(this, |_, state| state.copied());
                return;
            }
            let Some(from) = buffer_range(src, src_offset, len) else {
                crate::host::fail(format_args!("native guest destination needs a valid ordinary buffer source"));
            };
            let address = from as u64;
            let source = crate::shadow::find_read_view(address, len, len)
                .unwrap_or_else(|| crate::host::fail(format_args!("missing shadow for native guest buffer copy source")));
            source.refresh(list, address, len);
            list.keep(&source.buffer);
            let native = target.buffer().expect("native guest buffer");
            let offset = source.offset(address);
            let barrier = list.list7().unwrap_or_else(|| crate::host::fail(format_args!("native GPU VA copy requires enhanced buffer barriers")));
            // SAFETY: both checked ranges are in buffers kept by the list.
            unsafe {
                native_copy_barrier(barrier, native, windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS_COPY_DEST, false);
                #[cfg(feature = "diagnostics")]
                let capture = crate::replay::record::refresh::reserve_shadow_copy(
                    list, (&source.buffer, offset), (native, dst_offset), len,
                );
                list.list.CopyBufferRegion(native, dst_offset, &source.buffer, offset, len);
                native_copy_barrier(barrier, native, windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS_COPY_DEST, true);
                #[cfg(feature = "diagnostics")]
                if let Some(capture) = capture {
                    capture.observe(barrier, native);
                }
            }
            list.defer_native_write(crate::gpu_va::GpuWrite { target: target.clone(), offset: dst_offset, bytes: len, stores: None, htile: None });
            with_state(this, |_, state| state.copied());
        } else if let Some((source, bytes)) = crate::resource::native_gpu_buffer(src) {
            if len == 0 {
                return;
            }
            if src_offset.checked_add(len).is_none_or(|end| end > bytes) {
                crate::host::fail(format_args!("native guest buffer copy outside its source"));
            }
            let Some(to) = buffer_range(dst, dst_offset, len) else {
                crate::host::fail(format_args!("native guest buffer copy outside its destination"));
            };
            let address = to as u64;
            let dest = crate::shadow::find(address, len)
                .unwrap_or_else(|| crate::host::fail(format_args!("missing shadow for native guest buffer copy destination")));
            dest.refresh(list, address, len);
            dest.gpu_writes(list, address, len);
            let native = source.buffer().expect("native guest buffer");
            list.keep(native);
            list.defer_native_read(crate::gpu_va::GpuRead { target: source.clone(), offset: src_offset, bytes: len });
            let offset = dest.offset(address);
            // SAFETY: both checked ranges are in buffers kept by the list.
            unsafe { list.list.CopyBufferRegion(&dest.buffer, offset, native, src_offset, len) };
            with_state(this, |_, state| state.copied());
        } else if let (Some(to), Some(from)) = (buffer_range(dst, dst_offset, len), buffer_range(src, src_offset, len)) {
            buffer_copy(this, list, to, from, len as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

#[cfg(windows)]
pub(crate) unsafe fn native_copy_barrier(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7, buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, access: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS, after: bool) {
    // SAFETY: forwarded to the buffer barrier with the COPY sync scope.
    unsafe { native_buffer_access(list, buffer, windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_COPY, access, after) };
}

#[cfg(windows)]
pub(crate) unsafe fn native_buffer_access(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    sync: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC,
    access: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS,
    after: bool,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let (mut before_sync, mut after_sync) = (D3D12_BARRIER_SYNC_ALL, sync);
    let (mut before_access, mut after_access) = (D3D12_BARRIER_ACCESS_COMMON, access);
    if after {
        std::mem::swap(&mut before_sync, &mut after_sync);
        std::mem::swap(&mut before_access, &mut after_access);
    }
    // SAFETY: forwarded with the caller's live resource and open list.
    unsafe { native_buffer_transition(list, buffer, (before_sync, before_access), (after_sync, after_access)) };
}

#[cfg(windows)]
unsafe fn native_buffer_transition(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    before: (windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC, windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS),
    after: (windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC, windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS),
) {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: borrowed COM pointer and stack-owned barrier remain live for Barrier.
    unsafe {
        let barrier = D3D12_BUFFER_BARRIER {
            SyncBefore: before.0,
            SyncAfter: after.0,
            AccessBefore: before.1,
            AccessAfter: after.1,
            pResource: std::mem::transmute_copy(buffer),
            Offset: 0,
            Size: u64::MAX,
        };
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &barrier },
        }]);
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Region copies into placed twins of another format family than their
/// source, since the start: through a buffer (a texture source), retagged
/// (a buffer source) ([`twin_plan`]).
#[cfg(windows)]
pub(crate) static TWIN_ACROSS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How a region copy into a placed twin is recorded ([`twin_plan`]).
#[cfg(windows)]
#[derive(Clone, Copy)]
enum TwinPlan {
    /// As the title's copy (the twin's format is of the source's family).
    Direct,
    /// From the title's buffer, its footprint tagged with the twin's format.
    Retag(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT),
    /// The source subresource into a buffer laid out as `footprint` (the
    /// source's format), then from there into the twin (its own format).
    Through {
        footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        bytes: u64,
        twin: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    },
    /// Not recorded: across families, and no layout for the buffer.
    Left,
}

/// How to copy `from` into a placed twin of host format `twin` (#452,
/// #3901). D3D12 refuses a copy between formats of two families, block
/// formats included (BC3_UNORM_SRGB into BC7_UNORM_SRGB: the list's Close
/// fails with E_INVALIDARG and the device is lost with it), though the twin
/// lies over the destination's memory on the console and the bytes are the
/// same. A copy through a buffer is allowed when each half names its own
/// texture's format, as is one from a buffer tagged with the twin's format.
/// `from_desc` is the source texture's (none for a buffer source). Formats
/// whose elements differ in size are copied as before.
#[cfg(windows)]
fn twin_plan(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    twin: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    from: &windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_COPY_LOCATION,
    from_desc: Option<&windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>,
) -> TwinPlan {
    use windows::Win32::Graphics::Direct3D12::*;
    let buffer = from.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    let format = match (buffer, from_desc) {
        // SAFETY: a footprint location holds a footprint.
        (true, _) => unsafe { from.Anonymous.PlacedFootprint.Footprint.Format },
        (false, Some(desc)) => desc.Format,
        (false, None) => return TwinPlan::Direct,
    };
    let (a, b) = (format.0 as u32, twin.0 as u32);
    use crate::resource::{element, family};
    // Depth with stencil (two planes) and the 2x1-block formats: their
    // footprints are not laid out by `element`; as before.
    let planar = |f: u32| matches!(f, 19..=22 | 44..=47 | 68 | 69 | 118..=120);
    if a == b || family(a) == family(b) || element(a).is_none() || element(a) != element(b) || planar(a) || planar(b) {
        return TwinPlan::Direct;
    }
    if buffer {
        return TwinPlan::Retag(twin);
    }
    let Some(desc) = from_desc else { return TwinPlan::Direct };
    // SAFETY: a texture location holds a subresource index.
    let sub = unsafe { from.Anonymous.SubresourceIndex };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut bytes = 0;
    // SAFETY: plain query for one subresource.
    unsafe { device.GetCopyableFootprints(desc, sub, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes)) };
    if bytes == 0 || bytes == u64::MAX {
        return TwinPlan::Left;
    }
    TwinPlan::Through { footprint, bytes, twin }
}

/// Records the copy of `from` (`region` of it, or all) into twin `to` at
/// `at` as `plan` says; `buffer` (common, `bytes` of [`TwinPlan::Through`]
/// at least) is left common. The twin is in the copy destination state and
/// a texture source in the copy source state.
///
/// # Safety
/// An open list; live resources in both locations and `buffer`.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // a copy's own arguments, and how
unsafe fn twin_record(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    barrier: &mut dyn FnMut(&[windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER]),
    to: &windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_COPY_LOCATION,
    at: [u32; 3],
    from: &windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_COPY_LOCATION,
    region: Option<*const windows::Win32::Graphics::Direct3D12::D3D12_BOX>,
    plan: TwinPlan,
    buffer: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let [x, y, z] = at;
    match (plan, buffer) {
        // SAFETY: the caller's.
        (TwinPlan::Direct, _) => unsafe { list.CopyTextureRegion(to, x, y, z, from, region) },
        (TwinPlan::Retag(format), _) => {
            // SAFETY: a bitwise copy of the location; it holds no reference
            // of its own (`ManuallyDrop`).
            let mut from = unsafe { std::ptr::read(from) };
            from.Anonymous.PlacedFootprint.Footprint.Format = format;
            // SAFETY: the caller's; the same bytes, named in the twin's format.
            unsafe { list.CopyTextureRegion(to, x, y, z, &from, region) }
        }
        (TwinPlan::Through { footprint, twin, .. }, Some(buffer)) => {
            let middle = |format| {
                let mut part = footprint;
                part.Footprint.Format = format;
                D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: a borrowed pointer the location never releases.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: part },
                }
            };
            use crate::host::transition;
            barrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            // The whole source subresource, as the source's format lays it out
            // ... (SAFETY: the caller's; the buffer holds the footprint) ...
            unsafe { list.CopyTextureRegion(&middle(footprint.Footprint.Format), 0, 0, 0, from, None) };
            barrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            // ... then the title's region of it (the same coordinates) into
            // the twin, the same bytes named in the twin's format. A box on a
            // block format's footprint covers whole blocks: one that ended at
            // the edge of a small level (2 of 2x2) ends at the footprint's.
            let block = crate::resource::element(twin.0 as u32).map_or(1, |(_, w)| w as u32);
            // SAFETY: the title's box, or null.
            let region = region.and_then(|b| unsafe { b.as_ref() }).map(|b| D3D12_BOX {
                right: b.right.next_multiple_of(block).min(footprint.Footprint.Width.max(b.right)),
                bottom: b.bottom.next_multiple_of(block).min(footprint.Footprint.Height.max(b.bottom)),
                ..*b
            });
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(to, x, y, z, &middle(twin), region.as_ref().map(std::ptr::from_ref)) };
            barrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
        (TwinPlan::Through { .. }, None) | (TwinPlan::Left, _) => {}
    }
}

#[cfg(windows)]
struct PhysicalDepthCopy<'a> {
    list: &'a crate::host::HostList,
    samples: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
}

#[cfg(windows)]
impl PhysicalDepthCopy<'_> {
    fn copy_to(
        &mut self, from: &NativeCopyLocation, to: &NativeCopyLocation,
        footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        bytes: u64, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    ) {
        use windows::Win32::Graphics::Direct3D12::*;
        use crate::host::transition;
        let samples = self.samples.get_or_insert_with(|| {
            let samples = self.list.copy_scratch(bytes)
                .unwrap_or_else(|| crate::host::fail(format_args!("allocating an exact depth copy scratch buffer")));
            let linear = NativeCopyLocation::footprint(&samples, footprint);
            // SAFETY: the source is in COPY_SOURCE and the recording owns the scratch.
            unsafe {
                self.list.list.ResourceBarrier(&[transition(&samples, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                self.list.list.CopyTextureRegion(&linear.0, 0, 0, 0, &from.0, None);
                self.list.list.ResourceBarrier(&[transition(&samples, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            samples
        });
        let mut footprint = footprint;
        footprint.Footprint.Format = format;
        let linear = NativeCopyLocation::footprint(samples, footprint);
        // SAFETY: identical row layout was proven and the destination is in COPY_DEST.
        unsafe { self.list.list.CopyTextureRegion(&to.0, 0, 0, 0, &linear.0, None) };
    }
}

#[cfg(windows)]
impl Drop for PhysicalDepthCopy<'_> {
    fn drop(&mut self) {
        use windows::Win32::Graphics::Direct3D12::*;
        if let Some(samples) = &self.samples {
            // SAFETY: the live list retains the scratch and its last use reads it.
            unsafe { self.list.list.ResourceBarrier(&[crate::host::transition(samples, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]) };
        }
    }
}

#[cfg(windows)]
fn copy_depth_through_buffer<I: Iterator<Item = (u32, u32)>>(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    from: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    to: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    physical: Option<&mut PhysicalDepthCopy<'_>>,
    pairs: impl FnOnce(&windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> I,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
    };
    // Gen9 copies a full depth or stencil subresource. A native texture
    // copy can change FP32 subnormal bits on Radeon 780M. Use matching
    // linear footprints to preserve the bits published into guest memory.
    // SAFETY: both resources are retained by the recording.
    let (source, target) = unsafe { (from.GetDesc(), to.GetDesc()) };
    let depth_only_target = physical.is_some();
    // Sampled aliases of the destination share the R32 bytes. Some have
    // ordinary SRV allocations without ALLOW_DEPTH_STENCIL.
    let r32_alias = depth_only_target && crate::resource::family(target.Format.0 as u32) == DXGI_FORMAT_R32_TYPELESS.0 as u32;
    if !source.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        || !(r32_alias || target.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        || source.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || target.Dimension != source.Dimension
        || source.SampleDesc.Count != 1 || target.SampleDesc.Count != 1
        || !matches!(source.Format, DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_R32_TYPELESS)
        || (source.Width, source.Height, source.DepthOrArraySize, source.MipLevels)
            != (target.Width, target.Height, target.DepthOrArraySize, target.MipLevels)
    {
        return false;
    }
    if source.Format != target.Format && !(depth_only_target
        && matches!(source.Format, DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
        && r32_alias)
    {
        return false;
    }
    let footprint = |desc: &D3D12_RESOURCE_DESC, index| {
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut bytes, mut row_bytes) = (0, 0);
        // SAFETY: queries one subresource into correctly sized outputs.
        unsafe { host.device.GetCopyableFootprints(desc, index, 1, 0, Some(&mut layout), None, Some(&mut row_bytes), Some(&mut bytes)) };
        (layout, bytes, row_bytes)
    };
    let plans = pairs(&source).map(|(src, dst)| {
        let (layout, bytes, row_bytes) = footprint(&source, src);
        let (other, extent, target_row_bytes) = footprint(&target, dst);
        let a = layout.Footprint;
        let b = other.Footprint;
        (bytes != 0 && bytes != u64::MAX && bytes == extent && row_bytes == target_row_bytes
            && (a.Width, a.Height, a.Depth, a.RowPitch)
            == (b.Width, b.Height, b.Depth, b.RowPitch)
            && if depth_only_target {
                r32_alias && src == 0 && dst == 0 && row_bytes == u64::from(a.Width) * 4
            } else {
                a.Format == b.Format
            })
            .then_some((src, dst, layout, bytes, b.Format))
    }).collect::<Option<Vec<_>>>();
    let Some(plans) = plans else { return false };
    if let Some(physical) = physical {
        let [(src, dst, footprint, bytes, format)] = plans.as_slice() else { return false };
        let from = NativeCopyLocation::subresource(from, *src);
        let to = NativeCopyLocation::subresource(to, *dst);
        physical.copy_to(&from, &to, *footprint, *bytes, *format);
        return true;
    }
    let Some(bytes) = plans.iter().map(|plan| plan.3).max() else { return false };
    let scratch = list.copy_scratch(bytes)
        .unwrap_or_else(|| crate::host::fail(format_args!("allocating an exact depth copy scratch buffer")));
    tracing::debug!(subresources = plans.len(), bytes, "mapped depth copy through a device-local linear buffer");
    for (src, dst, footprint, bytes, target_format) in plans {
        let from = NativeCopyLocation::subresource(from, src);
        let to = NativeCopyLocation::subresource(to, dst);
        let plan = TwinPlan::Through { footprint, bytes, twin: target_format };
        // SAFETY: the two complete subresources have identical footprints and
        // are in copy states. The list retains the scratch, which starts and ends common.
        unsafe {
            twin_record(&list.list, &mut |barriers| crate::barstat::rb(&list.list, barriers),
                &to.0, [0; 3], &from.0, None, plan, Some(&scratch));
        }
    }
    true
}

/// The steps of one [`copy_texture_region`], timed: a read back whole; the
/// source (its upload or the footprint's buffer); the destination's first
/// contents (zeros or its upload); its levels on demand; the states and the
/// copy itself. Seen: 6 such copies a frame at about 10 ms each, with
/// nothing to say which step. A call of 4 ms or more is logged with its
/// steps.
#[cfg(all(windows, feature = "diagnostics"))]
struct CopyLaps {
    began: std::time::Instant,
    at: std::time::Instant,
    us: [u64; 5],
}

#[cfg(all(windows, feature = "diagnostics"))]
impl CopyLaps {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self { began: now, at: now, us: [0; 5] }
    }

    fn lap(&mut self, step: usize) {
        let now = std::time::Instant::now();
        self.us[step] += (now - self.at).as_micros() as u64;
        self.at = now;
    }

    fn done(&self, what: impl FnOnce() -> String) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let us = self.began.elapsed().as_micros() as u64;
        if us < 4000 {
            return;
        }
        static SLOW: AtomicU64 = AtomicU64::new(0);
        let n = SLOW.fetch_add(1, Relaxed) + 1;
        if n <= 32 || n.is_multiple_of(256) {
            let [back, source, first, levels, record] = self.us;
            tracing::info!(slow = n, us, back, source, first, levels, record, what = %what(), "a slow texture copy");
        }
    }
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        require_no_physical_htile("CopyResource", dst, src);
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            if let Some(planes) = crate::resource::mapped_texture_planes(dst) {
                let host = crate::host::host().expect("mapped texture has a native device");
                // SAFETY: this is the live command list used by the guest recording.
                let direct = unsafe { list.list.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
                if same || !direct || planes.iter().any(|plane| !plane.source.target.unordered()) {
                    crate::host::fail(format_args!("unsupported mapped CopyResource destination or command list"));
                }
                list.flush_mapped_depth();
                list.flush_indirect();
                if !crate::texture::upload_mapped_srv(list, src, None) {
                    list.twin_use(src, false, false);
                    if crate::texture::title_written(from) {
                        crate::texture::upload(list, src, from);
                    }
                }
                ensure_state(list, src, COPY_SOURCE);
                ensure_state(list, dst, COPY_DEST);
                if !copy_depth_through_buffer(list, host, from, to, None, |desc| {
                    let count = u32::from(desc.MipLevels) * u32::from(desc.DepthOrArraySize) * planes.len() as u32;
                    (0..count).map(|sub| (sub, sub))
                }) {
                    // SAFETY: the distinct textures are retained by their recorded states.
                    unsafe { list.list.CopyResource(to, from) };
                }
                // The whole source has been consumed before publishing the
                // destination. An overlapping guest VA may name its source pages.
                ensure_state(list, dst, COPY_SOURCE);
                for (plane, data) in planes.iter().enumerate() {
                    crate::gpudetile::publish_mapped_texture_plane(list, host, data, to, plane as u32)
                        .unwrap_or_else(|error| crate::host::fail(format_args!("mapped CopyResource publication failed: {error}")));
                }
                return;
            }
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            let mapped_source = !same && crate::texture::upload_mapped_srv(list, src, None);
            if !mapped_source && crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            if !mapped_source {
                list.twin_use(src, false, false);
            }
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            crate::texture::host_write_listed(list, dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
            // As for a region copy (`crate::resource::placed_twins`).
            for (twin, twin_levels) in crate::resource::placed_twins(dst) {
                // A whole copy only into a twin of as many levels and a format
                // of the same family; others get region copies only.
                let same = crate::resource::texture_memory(dst).zip(crate::resource::texture_memory(twin)).is_some_and(|((_, a), (_, b))| {
                    // SAFETY: 56 bytes in the description's layout each.
                    let (a, b) = unsafe {
                        (std::ptr::from_ref(&a).cast::<[u32; 14]>().read_unaligned(), std::ptr::from_ref(&b).cast::<[u32; 14]>().read_unaligned())
                    };
                    a[7] >> 16 == twin_levels
                        && crate::resource::family(crate::resource::pc_format(a[8])) == crate::resource::family(crate::resource::pc_format(b[8]))
                });
                if !same {
                    continue;
                }
                if !crate::texture::host_wrote(twin as usize) {
                    crate::resource::want_level(twin, 0);
                }
                let Some(other) = crate::resource::host_resource(twin) else { continue };
                // A whole copy only between host textures laid out alike (the
                // twin's and the source's, the copy's two ends). Either may
                // begin at a later level than the title's (held levels), and
                // D3D12 refuses a whole copy between unlike ones (the list
                // does not close): then each subresource both hold, at the
                // same size, is copied on its own
                // (`crate::resource::whole_copy_pairs`), and the twin is
                // not left as it was.
                // SAFETY: live textures.
                let (a, b) = unsafe { (from.GetDesc(), other.GetDesc()) };
                let alike = (a.Width, a.Height, a.DepthOrArraySize, a.MipLevels) == (b.Width, b.Height, b.DepthOrArraySize, b.MipLevels);
                let pairs = if alike { Vec::new() } else { crate::resource::whole_copy_pairs(twin, other, src, from) };
                if !alike && pairs.is_empty() {
                    crate::resource::twin_copy_left_out(twin, u32::MAX, "whole copy, no level held alike");
                    continue;
                }
                crate::texture::host_written_view(twin);
                crate::texture::host_write_listed(list, twin);
                ensure_state(list, twin, COPY_DEST);
                if alike {
                    // SAFETY: an open list; live textures laid out alike.
                    unsafe { list.list.CopyResource(other, from) };
                    continue;
                }
                use windows::Win32::Graphics::Direct3D12::{
                    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                };
                let at = |texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: a borrowed pointer the location never releases.
                    pResource: unsafe { std::mem::transmute_copy(texture) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
                };
                for (to_sub, from_sub) in pairs {
                    let (dest, source) = (at(other, to_sub), at(from, from_sub));
                    // SAFETY: an open list; live textures of one format
                    // family whose two subresources are the same size
                    // (`crate::resource::host_target`).
                    unsafe { list.list.CopyTextureRegion(&dest, 0, 0, 0, &source, None) };
                }
            }
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, flags: u32) {
    #[cfg(windows)]
    require_texture_copy_flags("CopyResourceX", dst, src, flags);
    #[cfg(not(windows))]
    let _ = flags;
    copy_resource(this, dst, src);
}

#[cfg(windows)]
fn require_texture_copy_flags(api: &str, dst: This, src: This, flags: u32) {
    if flags == 0 {
        return;
    }
    if crate::resource::private_depth(src) || crate::resource::private_depth(dst) {
        crate::host::fail(format_args!("{api} flags {flags:#x} require explicit guest depth metadata semantics"));
    }
    if crate::resource::mapped_texture_planes(src).is_some() || crate::resource::mapped_texture_planes(dst).is_some() {
        crate::host::fail(format_args!("mapped {api} does not implement flags {flags:#x}"));
    }
}

/// The tagged Gen9 ABI. Only the member selected by the kind is initialized.
#[repr(C)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    payload: CopyPayload,
}

#[repr(C)]
union CopyPayload {
    subresource: u32,
    footprint: crate::resource::PlacedFootprint,
}

#[derive(Clone, Copy, Debug)]
enum CopyRegion {
    Subresource(u32),
    Footprint(crate::resource::PlacedFootprint),
}

impl CopyLocation {
    #[cfg(test)]
    pub(crate) fn test_subresource(resource: This, subresource: u32) -> Self {
        Self { resource, kind: 0, payload: CopyPayload { subresource } }
    }

    #[cfg(test)]
    pub(crate) fn test_footprint(resource: This, footprint: crate::resource::PlacedFootprint) -> Self {
        Self { resource, kind: 1, payload: CopyPayload { footprint } }
    }

    fn region(&self) -> Option<CopyRegion> {
        // SAFETY: the title initializes the member selected by the tag.
        match self.kind {
            0 => Some(CopyRegion::Subresource(unsafe { self.payload.subresource })),
            1 => Some(CopyRegion::Footprint(unsafe { self.payload.footprint })),
            _ => None,
        }
    }

    /// The internal recording has no padding or bytes from an inactive member.
    fn words(&self) -> Option<[u64; 6]> {
        let payload = match self.region()? {
            CopyRegion::Subresource(index) => [u64::from(index), 0, 0, 0],
            CopyRegion::Footprint(footprint) => footprint.words(),
        };
        Some([
            self.resource as usize as u64,
            u64::from(self.kind),
            payload[0],
            payload[1],
            payload[2],
            payload[3],
        ])
    }

    fn from_words(words: &[u64]) -> Self {
        let kind = words[1] as u32;
        let payload = match kind {
            1 => CopyPayload { footprint: crate::resource::PlacedFootprint::from_words([words[2], words[3], words[4], words[5]]) },
            _ => CopyPayload { subresource: words[2] as u32 },
        };
        Self { resource: words[0] as usize as This, kind, payload }
    }
}

const _: () = {
    assert!(size_of::<CopyLocation>() == 48);
    assert!(std::mem::offset_of!(CopyLocation, payload) == 16);
};

/// A Windows location holding its own COM reference during command encoding.
/// Commands still use the normal flight ownership for GPU lifetime.
#[cfg(windows)]
struct NativeCopyLocation(windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_COPY_LOCATION);

#[cfg(windows)]
impl NativeCopyLocation {
    fn subresource(resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, index: u32) -> Self {
        use windows::Win32::Graphics::Direct3D12::*;
        Self(D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        })
    }

    fn footprint(
        resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Self {
        use windows::Win32::Graphics::Direct3D12::*;
        Self(D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        })
    }
}

#[cfg(windows)]
impl Drop for NativeCopyLocation {
    fn drop(&mut self) {
        // SAFETY: the constructor initialized and acquired this reference.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.0.pResource) };
    }
}

#[cfg(windows)]
fn mapped_copy_subresource(
    planes: &[crate::resource::MappedTexturePlane], subresource: u32,
) -> (u32, u32, &crate::resource::MappedTexturePlane) {
    let layout = &planes[0].layout;
    let slices = if layout.desc.dimension == xorcist_formats::texture::Dimension::Tex3d { 1 } else { layout.desc.depth };
    let plane_size = layout.desc.mips.checked_mul(slices).filter(|size| *size != 0)
        .unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped texture subresource count")));
    let plane_index = subresource / plane_size;
    let plane = planes.get(plane_index as usize)
        .unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped texture copy plane")));
    (plane_index, subresource % plane_size, plane)
}

#[cfg(windows)]
fn seed_mapped_copy_subresource(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    (plane, local, data): (u32, u32, &crate::resource::MappedTexturePlane),
) {
    let mips = data.layout.desc.mips;
    let (mip, slice) = (local % mips, local / mips);
    let selection = crate::texture::MappedSubresources { mips: mip..mip + 1, slices: slice..slice + 1 };
    crate::gpudetile::upload_mapped_plane(list, host, data.source.clone(), &data.layout,
        texture, Some(selection), None, None, plane)
        .unwrap_or_else(|error| crate::host::fail(format_args!("mapped texture copy seed failed: {error}")));
}

#[cfg(windows)]
fn copy_within_mapped_texture(
    list: &crate::host::HostList,
    resource: This,
    planes: &[crate::resource::MappedTexturePlane],
    from: u32,
    to: u32,
    [x, y, z]: [u32; 3],
    source_box: *const [u32; 6],
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let host = crate::host::host().expect("mapped texture has a native device");
    let texture = crate::resource::host_copy(resource).expect("mapped texture has a native representation");
    let source = mapped_copy_subresource(planes, from);
    let target = mapped_copy_subresource(planes, to);
    // SAFETY: this is the live list used by this recording.
    let direct = unsafe { list.list.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT;
    if !direct || !target.2.source.target.unordered() {
        crate::host::fail(format_args!("unsupported mapped texture copy destination or command list"));
    }

    list.flush_mapped_depth();
    list.flush_indirect();
    list.leave_mesh();
    let original = list.mapped_texture_state(&texture);
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let barrier = |subresource, before, after| crate::host::transition_subresource(&texture.texture, subresource, before, after);
    let both = |before, after| {
        if before != after {
            // SAFETY: the two indices address distinct live subresources.
            unsafe { crate::barstat::rb(&list.list, &[barrier(from, before, after), barrier(to, before, after)]) };
        }
    };
    both(original, copy_dest);
    seed_mapped_copy_subresource(list, host, &texture.texture, source);
    seed_mapped_copy_subresource(list, host, &texture.texture, target);
    let src = NativeCopyLocation::subresource(&texture.texture, from);
    let dst = NativeCopyLocation::subresource(&texture.texture, to);
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    // SAFETY: the source and destination have separate states. The list
    // retains the texture and the optional box follows the desktop ABI.
    unsafe {
        crate::barstat::rb(&list.list, &[barrier(from, copy_dest, copy_source)]);
    }
    if !(source_box.is_null() && [x, y, z] == [0; 3]
        && copy_depth_through_buffer(list, host, &texture.texture, &texture.texture, None, |_| std::iter::once((from, to))))
    {
        // SAFETY: the source and destination have separate copy states and the optional box follows the desktop ABI.
        unsafe { list.list.CopyTextureRegion(&dst.0, x, y, z, &src.0, host_box) };
    }
    // SAFETY: the destination copy precedes publication on the same list.
    unsafe { crate::barstat::rb(&list.list, &[barrier(to, copy_dest, copy_source)]) };
    let (plane, local, data) = target;
    crate::gpudetile::publish_mapped_plane(list, host, &data.source, &data.layout, &texture.texture, local, plane)
        .unwrap_or_else(|error| crate::host::fail(format_args!("mapped texture copy publication failed: {error}")));
    both(copy_source, original);
    list.changed_something();
}

#[cfg(windows)]
fn prepare_texture_copy_source(
    list: &crate::host::HostList, resource: This,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, subresource: u32,
) {
    if let Some(planes) = crate::resource::mapped_texture_planes(resource) {
        let host = crate::host::host().expect("mapped texture has a native device");
        // A preceding DSV draw in this segment may have written these bytes
        // through a different guest view. Publish it before reading the VA.
        list.flush_mapped_depth();
        list.flush_indirect();
        ensure_state(list, resource, COPY_DEST);
        seed_mapped_copy_subresource(list, host, texture, mapped_copy_subresource(planes, subresource));
        list.note_mapped_detile();
    } else {
        list.twin_use(resource, false, false);
        if crate::texture::title_written(texture) {
            crate::texture::upload(list, resource, texture);
        }
    }
    ensure_state(list, resource, COPY_SOURCE);
}

/// Texture copies translate initialized guest locations to native D3D12
/// locations after validating and staging guest buffer ranges.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
        use windows::core::Interface;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(dst), Some(src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let src_region = src.region();
        let dst_region = dst.region();
        let physical_depth = crate::resource::mapped_htile(src.resource);
        if crate::resource::mapped_htile(dst.resource) || physical_depth && !(source_box.is_null() && [x, y, z] == [0; 3]
            && matches!((src_region, dst_region), (Some(CopyRegion::Subresource(0)), Some(CopyRegion::Subresource(0))))
            && !list.is_native_compute() && crate::resource::physical_depth_copy_source_profile(src.resource)
            && crate::resource::physical_depth_copy_target(dst.resource, src.resource))
        {
            crate::host::fail(format_args!(
                "CopyTextureRegion requires physical HTile transfer semantics, src={:#x} {:?}, dst={:#x} {:?}, offset={:?}, box={:?}",
                crate::resource::gpu_address(src.resource), src_region, crate::resource::gpu_address(dst.resource), dst_region, [x, y, z],
                // SAFETY: the title provides an optional source box for the duration of this call.
                unsafe { source_box.as_ref() },
            ));
        }
        let (Some(dst_region), Some(src_region)) = (dst_region, src_region) else {
            tracing::warn!(dst_kind = dst.kind, src_kind = src.kind, "unknown guest texture copy location");
            return;
        };
        #[cfg(feature = "diagnostics")]
        let mut laps = CopyLaps::new();
        let dst_sub = match dst_region {
            CopyRegion::Subresource(index) => index,
            CopyRegion::Footprint(guest) => {
                let CopyRegion::Subresource(sub) = src_region else {
                    tracing::warn!("texture readback requires a guest source subresource");
                    return;
                };
                // Texture to buffer: a read back. The list copies the texels
                // into a host buffer of ours; once it has run they go to the
                // title's buffer (`HostList::defer_read_back`).
                // The title reads two tiny float targets back every frame (5x1
                // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
                // nobody wrote. `XORCIST_READ_BACK=0` leaves them unmade, as
                // before.
                static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let made = read_back(list, dst.resource, guest, [x, y, z], src.resource, sub, source_box);
                if let Err(reason) = made
                    && crate::resource::native_gpu_buffer(dst.resource).is_some()
                {
                    crate::host::fail(format_args!("native texture copy to mapped buffer: {reason}"));
                }
                #[cfg(feature = "diagnostics")]
                {
                    laps.lap(0);
                    laps.done(|| format!("read back from {:?}, {made:?}", src.resource));
                }
                if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                    static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                        return;
                    }
                    let source = crate::resource::host_resource(src.resource).map(|r| {
                        // SAFETY: a live resource.
                        let d = unsafe { r.GetDesc() };
                        format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                    });
                    tracing::info!(
                        copies = n,
                        made = ?made,
                        source = ?source,
                        source_kind = src.kind,
                        destination_kind = dst.kind,
                        destination_footprint = ?guest,
                        "a texture to buffer copy (a read back)"
                    );
                }
                return;
            }
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            tracing::warn!(dst = ?dst.resource, "texture copy destination has no native resource");
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut physical_copy = physical_depth.then_some(PhysicalDepthCopy { list, samples: None });
        let mapped_destination = crate::resource::mapped_texture_planes(dst.resource);
        if let Some(planes) = mapped_destination
            && let CopyRegion::Subresource(src_sub) = src_region
            && dst.resource == src.resource && src_sub != dst_sub
        {
            copy_within_mapped_texture(list, dst.resource, planes, src_sub, dst_sub, [x, y, z], source_box);
            return;
        }
        // The source's host texture, as recorded below (twins read its description).
        let mut source_texture = None;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        let from = match src_region {
            CopyRegion::Footprint(guest) => {
                let Some((footprint, bytes)) = guest.native_upload() else {
                    tracing::warn!(?guest, "invalid guest upload footprint");
                    return;
                };
                let Some(host) = crate::host::host() else { return };
                let Some(data) = buffer_range(src.resource, guest.offset, bytes as u64) else {
                    return;
                };
                let buffer = match list.place_source(data as usize, bytes) {
                    // What shaders wrote to it, at this place of the list.
                    Some(buffer) => buffer,
                    None => {
                        let Some((buffer, staging)) = list.upload(host, bytes as u64) else {
                            return;
                        };
                        // The list owns this mapped D3D12 upload buffer. Wine can
                        // report its address as MEM_FREE, so use the host-upload
                        // path.
                        list.defer_fill_buffer(&buffer, staging, data, bytes);
                        buffer
                    }
                };
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live buffer.
                    read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes as u64));
                }
                NativeCopyLocation::footprint(&buffer, footprint)
            }
            CopyRegion::Subresource(src_sub) => {
                let Some(texture) = crate::resource::host_resource(src.resource) else {
                    return;
                };
                source_texture = Some(texture);
                // The same subresource of one host texture on both sides (two
                // title textures over one memory): not a copy the host allows.
                // The states and the copy are left out below; the rest is
                // noted as before.
                same = texture.as_raw() == to.as_raw() && src_sub == dst_sub;
                if physical_depth {
                    // Copy plane 0 from the native DSV that produced it.
                    // The Ledger checks the corresponding depth and HTile
                    // intervals. Generic detile would import encoded samples.
                    if same || !list.prepare_physical_read_only_depth(src.resource, true, false) {
                        crate::host::fail(format_args!("CopyTextureRegion lost the current physical depth producer"));
                    }
                    list.flush_indirect();
                    list.leave_mesh();
                    ensure_state(list, src.resource, COPY_SOURCE);
                } else if !same {
                    prepare_texture_copy_source(list, src.resource, texture, src_sub);
                } else if crate::resource::mapped_texture_planes(src.resource).is_none() {
                    list.twin_use(src.resource, false, false);
                    if crate::texture::title_written(texture) {
                        crate::texture::upload(list, src.resource, texture);
                    }
                }
                NativeCopyLocation::subresource(texture, src_sub)
            }
        };
        #[cfg(feature = "diagnostics")]
        laps.lap(1);
        if let Some(planes) = mapped_destination {
            let host = crate::host::host().expect("mapped texture has a native device");
            let (plane_index, local_sub, plane) = mapped_copy_subresource(planes, dst_sub);
            let target = &plane.source;
            let layout = &plane.layout;
            if same || !target.target.unordered()
                // SAFETY: this is the live list used by this recording.
                || unsafe { list.list.GetType() } != windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT
            {
                crate::host::fail(format_args!("unsupported mapped texture copy destination or command list"));
            }
            list.flush_mapped_depth();
            list.flush_indirect();
            ensure_state(list, dst.resource, COPY_DEST);
            // Seed from the current guest bytes before a partial copy. A
            // different VA may have written these bytes since recording.
            if !physical_depth {
                seed_mapped_copy_subresource(list, host, to, (plane_index, local_sub, plane));
            }
            let to_location = NativeCopyLocation::subresource(to, dst_sub);
            let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
            let copied_depth = if source_box.is_null() && [x, y, z] == [0; 3]
                && let (Some(texture), CopyRegion::Subresource(src_sub)) = (source_texture, src_region)
            {
                copy_depth_through_buffer(list, host, texture, to, physical_copy.as_mut(), |_| std::iter::once((src_sub, dst_sub)))
            } else {
                false
            };
            if !copied_depth {
                if physical_depth {
                    crate::host::fail(format_args!("CopyTextureRegion has incompatible physical depth footprints"));
                }
                // SAFETY: both native locations name live resources in copy states.
                // The optional box uses the guest copy's native ABI.
                unsafe { list.list.CopyTextureRegion(&to_location.0, x, y, z, &from.0, host_box) };
            }
            ensure_state(list, dst.resource, COPY_SOURCE);
            crate::gpudetile::publish_mapped_plane(list, host, target, layout, to, local_sub, plane_index)
                .unwrap_or_else(|error| crate::host::fail(format_args!("mapped texture copy publication failed: {error}")));
            return;
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`XORCIST_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("XORCIST_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if !physical_depth && over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        #[cfg(feature = "diagnostics")]
        laps.lap(2);
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst_sub));
        crate::texture::host_written(dst.resource);
        #[cfg(feature = "diagnostics")]
        laps.lap(3);
        crate::texture::host_write_listed(list, dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let to_location = NativeCopyLocation::subresource(to, dst_sub);
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    match src_region { CopyRegion::Footprint(f) => Some(f), _ => None }
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        // SAFETY: an open list and initialized native locations naming live
        // resources. The box is the title's and has the same layout.
        if physical_depth {
            let host = crate::host::host().expect("physical depth copy device");
            let source = source_texture.expect("physical depth copy source");
            if !copy_depth_through_buffer(list, host, source, to, physical_copy.as_mut(), |_| std::iter::once((0, 0))) {
                crate::host::fail(format_args!("CopyTextureRegion has incompatible physical depth footprints"));
            }
        } else {
            // SAFETY: the live locations have compatible copy formats.
            unsafe { list.list.CopyTextureRegion(&to_location.0, x, y, z, &from.0, host_box) };
        }
        // Views placed over the destination before this copy have resources
        // of their own (`crate::resource::placed_twins`): they get the copy too.
        let dst_levels = crate::resource::texture_memory(dst.resource).map_or(1, |(_, d)| {
            // SAFETY: 56 bytes in the description's layout.
            (unsafe { std::ptr::from_ref(&d).cast::<[u32; 14]>().read_unaligned() }[7] >> 16).max(1)
        });
        for (twin, twin_levels) in crate::resource::placed_twins(dst.resource) {
            // The same level and layer in the twin, which may have fewer levels.
            let (level, layer) = (dst_sub % dst_levels, dst_sub / dst_levels);
            if level >= twin_levels.max(1) {
                continue;
            }
            // All of its levels, as the destination has (a copy made of the
            // levels views showed would take the copy's levels at other indices).
            if !crate::texture::host_wrote(twin as usize) {
                crate::resource::want_level(twin, 0);
            }
            // The twin's host copy may begin at a later level than the
            // title's (held levels; `want_level` keeps one the host already
            // wrote, `seed_later`): title level L is its level L - base, and
            // one it does not hold gets no copy. With the title's index the
            // copy went into a smaller level, which D3D12 refuses: the list
            // did not close (0x80070057; "the destination region extends
            // past ... BC7_TYPELESS ... only has 128 width").
            let twin_sub = level + layer * twin_levels.max(1);
            let Some((other, host_sub)) = crate::resource::host_target(twin, twin_sub) else {
                crate::resource::twin_copy_left_out(twin, twin_sub, "level not held");
                continue;
            };
            // A twin of another format family than the source: through a
            // buffer, or the title's buffer retagged (`twin_plan`). Left out
            // when no buffer is had (the copy as it is would fail the list).
            let Some(host) = crate::host::host() else { continue };
            if let Some(physical) = physical_copy.as_mut() {
                let source = source_texture.expect("physical depth copy source");
                ensure_state(list, twin, COPY_DEST);
                if !copy_depth_through_buffer(list, host, source, other, Some(physical), |_| std::iter::once((0, host_sub))) {
                    crate::host::fail(format_args!("CopyTextureRegion has incompatible physical depth twin footprints"));
                }
                crate::texture::host_written_view(twin);
                crate::texture::host_write_listed(list, twin);
                continue;
            }
            // SAFETY: a live texture.
            let twin_format = unsafe { other.GetDesc() }.Format;
            // SAFETY: a live texture (the one `from` names).
            let from_desc = source_texture.map(|t| unsafe { t.GetDesc() });
            let from_location = &from.0;
            let plan = twin_plan(&host.device, twin_format, from_location, from_desc.as_ref());
            let middle = match plan {
                TwinPlan::Through { bytes, .. } => match list.copy_scratch(bytes) {
                    Some(buffer) => Some(buffer),
                    None => {
                        crate::resource::twin_copy_left_out(twin, twin_sub, "no buffer for a copy across format families");
                        continue;
                    }
                },
                TwinPlan::Left => {
                    crate::resource::twin_copy_left_out(twin, twin_sub, "across format families, no layout for a buffer");
                    continue;
                }
                _ => None,
            };
            if !matches!(plan, TwinPlan::Direct) {
                let n = TWIN_ACROSS[usize::from(matches!(plan, TwinPlan::Retag(_)))].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        copies = n,
                        // SAFETY: a footprint location (no description) holds a footprint.
                        source = from_desc.map_or_else(|| unsafe { from_location.Anonymous.PlacedFootprint.Footprint.Format.0 as u32 }, |d| d.Format.0 as u32),
                        twin = twin_format.0 as u32,
                        through_a_buffer = middle.is_some(),
                        "a copy into a placed twin of another format family (#452)"
                    );
                }
            }
            crate::texture::host_written_view(twin);
            crate::texture::host_write_listed(list, twin);
            ensure_state(list, twin, COPY_DEST);
            let to_location = NativeCopyLocation::subresource(other, host_sub);
            // SAFETY: the open list; barriers on the list's own buffer.
            let mut barrier = |b: &[_]| unsafe { crate::barstat::rb(&list.list, b) };
            // SAFETY: as above; the twin is laid out as the destination, and
            // the buffer is the list's until it has run.
            unsafe {
                twin_record(
                    &list.list,
                    &mut barrier,
                    &to_location.0,
                    [x, y, z],
                    from_location,
                    host_box,
                    plan,
                    middle.as_ref(),
                )
            };
        }
        #[cfg(feature = "diagnostics")]
        {
            laps.lap(4);
            laps.done(|| format!("copy to {:?} kind {} from {:?} kind {}", dst.resource, dst.kind, src.resource, src.kind));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: This,
    guest: crate::resource::PlacedFootprint,
    origin: [u32; 3],
    src: This,
    sub: u32,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    let mapped = crate::resource::native_gpu_buffer(dst);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if mapped.is_none() && !*ON.get_or_init(|| std::env::var_os("XORCIST_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    let host = crate::host::host().ok_or("no host")?;
    let texture = crate::resource::host_resource(src).ok_or("no host texture")?;
    // SAFETY: the title supplies either no box or six coordinates in the D3D12 layout.
    let region = unsafe { source_box.as_ref() };
    if region.is_some_and(|&[left, top, front, right, bottom, back]| right <= left || bottom <= top || back <= front) {
        return Ok(());
    }
    let source = if mapped.is_some() || region.is_none() {
        // SAFETY: a live source texture and output space for one footprint.
        let desc = unsafe { texture.GetDesc() };
        let mut layout = windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        unsafe { host.device.GetCopyableFootprints(&desc, sub, 1, 0, Some(&mut layout), None, None, Some(&mut total)) };
        if total == u64::MAX || desc.MipLevels == 0 { return Err("invalid source subresource"); }
        let level = sub % u32::from(desc.MipLevels);
        let width = u32::try_from(desc.Width.checked_shr(level).unwrap_or(0).max(1)).map_err(|_| "source too wide")?;
        let height = desc.Height.checked_shr(level).unwrap_or(0).max(1);
        let layout = layout.Footprint;
        Some((desc, layout.Format.0 as u32, [layout.Width.min(width), layout.Height.min(height), layout.Depth]))
    } else {
        None
    };
    if mapped.is_some() {
        let (desc, format, bounds) = source.expect("mapped copy has a native source footprint");
        let depth = desc.Flags.contains(windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        validate_native_texture_buffer_copy(desc.SampleDesc.Count, depth, format, guest.words()[1] as u32,
            origin, region, bounds)?;
    }
    let extent = if let Some(&[left, top, front, right, bottom, back]) = region {
        [right - left, bottom - top, back - front]
    } else {
        // A null box copies the source subresource, which can be smaller
        // than the destination footprint.
        source.expect("full copy has a native source footprint").2
    };
    let (footprint, size, offset, shape) = guest.readback_region(origin, extent)
        .ok_or("invalid destination readback region")?;
    if let Some((target, bytes)) = mapped {
        if offset.checked_add(shape.guest_bytes() as u64).is_none_or(|end| end > bytes) {
            return Err("destination footprint exceeds the buffer");
        }
        let enhanced = list.list7().unwrap_or_else(|| crate::host::fail(format_args!(
            "native mapped texture copy requires enhanced buffer barriers"
        )));
        let destination = target.buffer().expect("native mapped texture copy destination");
        let scratch = list.copy_scratch(size).unwrap_or_else(|| crate::host::fail(format_args!(
            "allocating a native texture copy footprint"
        )));
        list.flush_mapped_depth();
        list.flush_indirect();
        prepare_texture_copy_source(list, src, texture, sub);
        let from = NativeCopyLocation::subresource(texture, sub);
        let to = NativeCopyLocation::footprint(&scratch, footprint);
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        let writes = texture_copy_spans(offset, footprint.Footprint.RowPitch, shape);
        use windows::Win32::Graphics::Direct3D12::*;
        use crate::host::transition;
        // SAFETY: the footprint and every row are inside the retained buffers.
        // Using a compact Windows footprint first lets the guest use its own
        // placement alignment, pitch and slice gaps in the destination.
        unsafe {
            let common = D3D12_RESOURCE_STATE_COMMON;
            let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
            let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            crate::barstat::rb(&list.list, &[transition(&scratch, common, copy_dest)]);
            list.list.CopyTextureRegion(&to.0, 0, 0, 0, &from.0, host_box);
            crate::barstat::rb(&list.list, &[
                transition(&scratch, copy_dest, copy_source),
                crate::alias_rt::aliasing_barrier(destination),
            ]);
            native_copy_barrier(enhanced, destination, D3D12_BARRIER_ACCESS_COPY_DEST, false);
            for (dst, src, bytes) in writes {
                list.list.CopyBufferRegion(destination, dst, &scratch, src, bytes);
                list.defer_native_write(crate::gpu_va::GpuWrite { target: target.clone(), offset: dst, bytes, stores: None, htile: None });
            }
            native_copy_barrier(enhanced, destination, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            crate::barstat::rb(&list.list, &[transition(&scratch, copy_source, common)]);
        }
        list.keep(destination);
        return Ok(());
    }
    let data = buffer_range(dst, offset, shape.guest_bytes() as u64).ok_or("a destination outside its buffer")?;
    let buffer = host.read_back(size).ok_or("no read-back buffer")?;
    prepare_texture_copy_source(list, src, texture, sub);
    let from = NativeCopyLocation::subresource(texture, sub);
    let to = NativeCopyLocation::footprint(buffer.resource(), footprint);
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {} slices of {} rows of {} bytes",
            src, sub, dst, offset, shape.depth, shape.rows, shape.row
        )
    });
    // SAFETY: an open list and initialized native locations. The list retains
    // the GPU resources through execution and the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion(&to.0, 0, 0, 0, &from.0, host_box)
    };
    list.defer_read_back(buffer, data, shape);
    Ok(())
}

#[cfg(windows)]
fn validate_native_texture_buffer_copy(
    samples: u32,
    depth: bool,
    source: u32,
    target: u32,
    origin: [u32; 3],
    region: Option<&[u32; 6]>,
    bounds: [u32; 3],
) -> Result<(), &'static str> {
    if samples != 1 {
        return Err("multisampled textures cannot copy to a placed buffer footprint");
    }
    if depth && (region.is_some() || origin != [0; 3]) {
        return Err("depth/stencil copies require the entire subresource at the destination origin");
    }
    if depth && source != target || crate::resource::family(source) != crate::resource::family(target) {
        return Err("source and destination footprint formats are incompatible");
    }
    if let Some(&[left, top, front, right, bottom, back]) = region {
        let (_, block) = crate::resource::element(source).ok_or("unsupported source footprint format")?;
        let (wide, high) = if matches!(source, 68 | 69) { (2, 1) } else { (block, block) };
        for (start, end, size, alignment) in [
            (left, right, bounds[0], wide),
            (top, bottom, bounds[1], high),
            (front, back, bounds[2], 1),
        ] {
            if start > end || end > size || !u64::from(start).is_multiple_of(alignment)
                || end != size && !u64::from(end).is_multiple_of(alignment)
            {
                return Err("source box exceeds its subresource or splits a format block");
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn texture_copy_spans(
    destination: u64,
    source_pitch: u32,
    shape: crate::resource::ReadbackRows,
) -> impl Iterator<Item = (u64, u64, u64)> {
    let row = shape.row as u64;
    let rows = shape.rows as u64;
    let depth = shape.depth as u64;
    let pitch = shape.pitch as u64;
    let slice = shape.slice_pitch as u64;
    let source_pitch = u64::from(source_pitch);
    let (count, dst_stride, src_stride, bytes) = if row != pitch || row != source_pitch {
        (rows, pitch, source_pitch, row)
    } else {
        (1, rows * row, rows * row, rows * row)
    };
    (0..depth).flat_map(move |z| (0..count).map(move |y| {
        (destination + z * slice + y * dst_stride, z * rows * source_pitch + y * src_stride, bytes)
    }))
}

#[cfg(all(test, windows))]
#[test]
fn native_texture_copy_spans_preserve_row_and_slice_padding() {
    let rows = crate::resource::ReadbackRows { row: 256, rows: 2, depth: 2, pitch: 512, slice_pitch: 2048 };
    assert_eq!(texture_copy_spans(256, 256, rows).collect::<Vec<_>>(), [
        (256, 0, 256), (768, 256, 256), (2304, 512, 256), (2816, 768, 256),
    ]);
    let packed = crate::resource::ReadbackRows { pitch: 256, ..rows };
    assert_eq!(texture_copy_spans(256, 256, packed).collect::<Vec<_>>(),
        [(256, 0, 512), (2304, 512, 512)]);
}

#[cfg(all(test, windows))]
#[test]
fn native_texture_copy_validates_depth_and_format_blocks() {
    let bounds = [15, 11, 1];
    let full = [0, 0, 0, 15, 11, 1];
    assert!(validate_native_texture_buffer_copy(1, true, 41, 41, [0; 3], None, bounds).is_ok());
    assert!(validate_native_texture_buffer_copy(1, true, 41, 41, [0; 3], Some(&full), bounds).is_err());
    assert!(validate_native_texture_buffer_copy(1, true, 41, 42, [0; 3], None, bounds).is_err());
    assert!(validate_native_texture_buffer_copy(1, true, 41, 41, [1, 0, 0], None, bounds).is_err());
    assert!(validate_native_texture_buffer_copy(4, false, 28, 28, [0; 3], None, bounds).is_err());
    assert!(validate_native_texture_buffer_copy(1, false, 71, 72, [0; 3], Some(&[4, 4, 0, 15, 11, 1]), bounds).is_ok());
    for bad in [[4, 4, 0, 16, 11, 1], [4, 4, 0, 14, 11, 1], [2, 4, 0, 15, 11, 1], [4, 4, 0, 15, 11, 2]] {
        assert!(validate_native_texture_buffer_copy(1, false, 71, 71, [0; 3], Some(&bad), bounds).is_err());
    }
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    flags: u32,
) {
    validate_texture_region_copy_flags(dst, src, flags);
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

fn validate_texture_region_copy_flags(dst: *const CopyLocation, src: *const CopyLocation, flags: u32) {
    #[cfg(windows)]
    if flags != 0 {
        // SAFETY: non-null copy locations are supplied by the caller.
        if let (Some(dst), Some(src)) = unsafe { (dst.as_ref(), src.as_ref()) } {
            require_texture_copy_flags("CopyTextureRegionX", dst.resource, src.resource, flags);
        }
    }
    #[cfg(not(windows))]
    let _ = (dst, src, flags);
}

extern "system" fn set_resource_compression_state_x(_: This, _: This, compression: u32, preserve: u32) {
    #[cfg(windows)]
    crate::host::fail(format_args!(
        "SetResourceCompressionStateX requires guest metadata state, compression={compression:#x}, preserve={preserve:#x}"
    ));
    #[cfg(not(windows))]
    let _ = (compression, preserve);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        require_no_physical_htile("ResolveSubresource", dst, src);
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        crate::texture::host_write_listed(list, dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[cfg(windows)]
fn require_no_physical_htile(operation: &str, dst: This, src: This) {
    if crate::resource::mapped_htile(dst) || crate::resource::mapped_htile(src) {
        crate::host::fail(format_args!("{operation} requires physical HTile transfer semantics, dst={dst:?}, src={src:?}"));
    }
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// A clear the host never did, counted by why: 0 colour clear with no host
/// list, 1 no view recorded at its handle, 2 no host texture, 3 to 5 the same
/// for depth clears. The first of each kind is logged with its handle, then
/// every 4096th.
#[cfg(windows)]
fn clear_lost(why: usize, handle: u64, resource: This) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LOST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    const WHY: [&str; 3] = ["no host list", "no view at the handle", "no host texture"];
    let n = LOST[why].fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(4096) {
        tracing::warn!(
            depth = why >= 3,
            why = WHY[why % 3],
            lost = n,
            handle = format_args!("{handle:#x}"),
            resource = ?resource,
            "a clear the host never did"
        );
    }
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return clear_lost(0, handle, std::ptr::null());
        };
        let Some(record) = crate::descriptor::rtv_record(handle) else {
            return clear_lost(1, handle, std::ptr::null());
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(2, handle, record.resource);
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let mapped = crate::resource::mapped_colour_rt(record.resource);
        if mapped && count == u32::MAX {
            crate::host::fail(format_args!("mapped colour metadata-only clear is unsupported"));
        }
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        if tracing::enabled!(target: "xorcist_gpu::id_origin", tracing::Level::TRACE) {
            let address = crate::resource::gpu_address(record.resource);
            tracing::trace!(target: "xorcist_gpu::id_origin", host_list = ?list.list,
                resource = ?record.resource, address = format_args!("{address:#x}"), ?color, ?rects,
                "colour clear inputs");
        }
        if mapped {
            let planes = crate::resource::mapped_texture_planes(record.resource)
                .expect("mapped render target has a physical plane");
            let backing = crate::resource::host_copy(record.resource)
                .expect("mapped render target has a native attachment");
            let desc = record.desc();
            // SAFETY: the live attachment is retained by its host copy.
            let layout = unsafe { texture.GetDesc() };
            let selection = crate::host::depth_twin::mapped_rtv_subresources(desc.as_ref(), &layout)
                .unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped render target clear view")));
            list.flush_mapped_depth();
            list.flush_indirect();
            list.finish_mapped_texture_uses();
            list.prepare_mapped_render_target(&backing, &planes[0], selection);
            let rtv = host.rtv(Some(texture), desc.as_ref());
            // SAFETY: preparation retained the target and transitioned the view's subresources.
            unsafe { list.list.ClearRenderTargetView(rtv, color, rects) };
            list.finish_mapped_texture_uses();
            return;
        }
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // A clear of every texel is the initialisation an aliased render
        // target needs after its tiles were another's: no discard.
        let whole = rects.is_none() && crate::alias_rt::whole_one_level(texture);
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) =
                crate::alias_rt::whole_init(whole, || list.transition(record.resource, RENDER_TARGET))
            {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                crate::barstat::rb(&list.list, &[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.flush_activations();
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
        list.target_written(record.resource);
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        #[cfg(feature = "diagnostics")]
        if tracing::enabled!(target: "xorcist_gpu::memory_writes", tracing::Level::TRACE)
            && let Some(view) = crate::descriptor::dsv_record(handle)
            && crate::resource::mapped_htile(view.resource)
        {
            let address = crate::resource::gpu_address(view.resource);
            tracing::trace!(target: "xorcist_gpu::memory_writes", address = format_args!("{address:#x}"),
                ?this, flags, depth_bits = format_args!("{:#x}", depth.to_bits()), stencil, count,
                "physical HTile clear requested");
        }
        require_private_depth_clear_flags(handle, flags);
        // Strip console-only clear flags; D3D12 rejects `ClearFlags == 0`.
        let flags = flags as i32 & 3;
        if flags == 0 {
            return;
        }
        with_state(this, |_, state| state.wrote());
        let Some(list) = host_list(this) else {
            return clear_lost(3, handle, std::ptr::null());
        };
        let Some(record) = crate::descriptor::dsv_record(handle) else {
            return clear_lost(4, handle, std::ptr::null());
        };
        #[cfg(feature = "diagnostics")]
        crate::resource::trace_depth_view(record.resource, handle, "ClearDepthStencilView");
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(5, handle, record.resource);
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast::<windows::Win32::Foundation::RECT>(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        let desc = record.depth_desc();
        if let Some(planes) = crate::resource::mapped_texture_planes(record.resource) {
            use crate::host::depth_twin::{dsv_subresources, dsv_writable_planes, publish_mapped_dsv, seed_mapped_dsv};
            let desc = desc.as_ref().filter(|desc| {
                flags as u32 & !dsv_writable_planes(desc, planes.len()) == 0
            }).unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped depth/stencil clear view")));
            let (mip, slices) = dsv_subresources(texture, desc)
                .unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped depth/stencil clear subresources")));
            let multisampled = planes[0].layout.desc.samples > 1;
            list.flush_indirect();
            let shape = &planes[0].layout.mips[mip as usize];
            let whole = match rects {
                None => true,
                Some([rect]) => rect.left == 0 && rect.top == 0
                    && i64::from(rect.right) == i64::from(shape.width) && i64::from(rect.bottom) == i64::from(shape.height),
                Some(_) => false,
            };
            if crate::resource::mapped_htile(record.resource) {
                let d16s8 = crate::resource::d16s8_htile(record.resource);
                // Endpoints are shared exactly by Gen9 UNORM16 and the
                // native D24S8 stand-in. Stencil has no precision conversion.
                let native_clear_exact = !d16s8 || flags & 1 == 0 || depth == 0.0 || depth == 1.0;
                if matches!(flags, 1..=3) && count == 0 && whole && mip == 0 && slices == (0..1)
                    && native_clear_exact && (flags & 2 == 0 || planes.get(1).is_some())
                    && let Some(range) = crate::resource::physical_fast_clear_range(record.resource)
                {
                    let clear_depth = (flags & 1 != 0).then_some(depth);
                    let clear_stencil = (flags & 2 != 0).then_some(stencil);
                    // DevPC's full clear RMW covers the complete metadata allocation.
                    crate::gpudetile::clear_depth_stencil_metadata(list, host, range.clone(), clear_depth, clear_stencil)
                        .unwrap_or_else(|error| crate::host::fail(format_args!("physical HTile depth/stencil clear: {error}")));
                    let native = crate::resource::host_copy(record.resource)
                        .unwrap_or_else(|| crate::host::fail(format_args!("physical HTile clear lost its native DSV")));
                    ensure_state(list, record.resource, DEPTH_WRITE);
                    let dsv = host.dsv(&native.texture, Some(desc));
                    #[cfg(feature = "diagnostics")]
                    {
                        list.note_op(|| format!("physical HTile ClearDepthStencilView address={:#x} {}x{} dsv_format={} flags={flags:#x} depth={depth} stencil={stencil}",
                            crate::resource::gpu_address(record.resource), shape.width, shape.height, desc.Format.0));
                    }
                    // SAFETY: the selected planes of the verified single subresource are writable.
                    unsafe { list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags), depth, stencil, None) };
                    if d16s8 && clear_depth.is_some() {
                        list.publish_physical_d16_srv(host, record.resource, &planes[0], range.clone(), clear_depth)
                            .unwrap_or_else(|error| crate::host::fail(format_args!("physical D16 depth clear publication: {error}")));
                    }
                    list.note_depth_producer(native, range, [clear_depth.filter(|_| !d16s8).map(|_| planes[0].source.clone()),
                        clear_stencil.map(|_| planes[1].source.clone())], crate::host::HtileEvidence::Verified);
                    return;
                }
                if flags == 2 && count == 0 && mip == 0 && slices == (0..1)
                    && let Some(range) = crate::resource::stencil_fast_clear_range(record.resource)
                {
                    crate::gpudetile::clear_stencil_metadata(list, host, range, stencil)
                        .unwrap_or_else(|error| crate::host::fail(format_args!("physical HTile stencil clear: {error}")));
                    return;
                }
                #[cfg(feature = "diagnostics")]
                {
                    crate::resource::report_physical_htile(record.resource);
                    let metadata = crate::resource::physical_htile_backing(record.resource);
                    if let Some(metadata) = &metadata {
                        list.trace_rejected_depth_clear(metadata, &planes[0].source);
                    }
                    tracing::error!(address = format_args!("{:#x}", crate::resource::gpu_address(record.resource)),
                        count, mip, ?slices, whole, view_format = desc.Format.0, view_dimension = desc.ViewDimension.0,
                        view_flags = desc.Flags.0, multisampled, native_clear_exact,
                        clear_profile = crate::resource::full_depth_stencil_clear_profile(record.resource),
                        depth_only_profile = crate::resource::depth_only_htile_clear_profile(record.resource),
                        physical_range = crate::resource::physical_fast_clear_range(record.resource).is_some(),
                        "physical HTile clear admission details");
                }
                crate::host::fail(format_args!(
                    "ClearDepthStencilView requires guest HTile fast-clear state, address={:#x}, flags={flags:#x}, full={whole}, depth={depth:?}, stencil={stencil:#04x}",
                    crate::resource::gpu_address(record.resource)
                ));
            }
            if !whole {
                ensure_state(list, record.resource, if multisampled { DEPTH_WRITE } else { COPY_DEST });
                // Only a partial clear needs the old samples of the written planes.
                seed_mapped_dsv(list, host, planes, texture, mip, &slices, flags as u32)
                    .unwrap_or_else(|error| crate::host::fail(format_args!("mapped depth/stencil clear seed: {error}")));
            }
            ensure_state(list, record.resource, DEPTH_WRITE);
            let dsv = host.dsv(texture, Some(desc));
            // SAFETY: this Direct list retains the mapped D32 resource and the view.
            unsafe { list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags), depth, stencil, rects) };
            let read = if multisampled { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32 } else { COPY_SOURCE };
            ensure_state(list, record.resource, read);
            // Write admission refreshes padding that retile leaves alone.
            publish_mapped_dsv(list, host, planes, texture, mip, &slices, flags as u32)
                .unwrap_or_else(|error| crate::host::fail(format_args!("mapped depth/stencil clear publication: {error}")));
            return;
        }
        list.twin_clear(record.resource, desc.as_ref(), flags);
        // Both planes of every texel cleared: the initialisation an aliased
        // depth texture needs after its tiles were another's, no discard.
        let whole = rects.is_none()
            && crate::alias_rt::whole_one_level(texture)
            && (flags == 3 || (flags == 1 && !crate::alias_rt::has_stencil(texture)));
        crate::alias_rt::whole_init(whole, || ensure_state(list, record.resource, DEPTH_WRITE));
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, desc.as_ref());
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("ClearDepthStencilView resource={:#x} flags={flags:#x} depth={depth} stencil={stencil:#x} rects={count}",
            record.resource as usize));
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

fn require_private_depth_clear_flags(handle: u64, flags: u32) {
    #[cfg(windows)]
    if flags & !3 != 0 && handle != 0
        && crate::descriptor::dsv_record(handle).is_some_and(|record| {
            crate::resource::private_depth(record.resource) || crate::resource::mapped_msaa_depth(record.resource)
                || crate::resource::mapped_htile(record.resource)
        })
    {
        crate::host::fail(format_args!("ClearDepthStencilView flags {flags:#x} require explicit guest depth metadata semantics"));
    }
    #[cfg(not(windows))]
    let _ = (handle, flags);
}

/// What a clear of an unordered access view sets: four integers or four
/// floats.
#[derive(Clone, Copy)]
enum ClearValues {
    Uint([u32; 4]),
    Float([f32; 4]),
}

/// `ClearUnorderedAccessViewUint` (0x1a8) and `…Float` (0x1b0), `(view in
/// the current heap, view's CPU handle, resource, values, rectangle count,
/// rectangles)`: a texture's unordered access view set to
/// `values`, on the host list at its place in the title's. The view is the
/// one the title recorded at its CPU handle. The host takes a clear's views
/// from heaps of ours ([`ClearViews`]), the shader-visible one put on the
/// list for the clear; the title's heaps, root signatures and pipeline go
/// back after, as for any external pass. The texture is the host's from
/// then on (what the title's memory holds is older).
///
/// Clears of native GPU VA buffers and mapped texture planes publish through
/// the same physical ledger as dispatch and DMA.
extern "system" fn clear_uav_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes four integers (null is tolerated).
    if let Some(&values) = unsafe { values.as_ref() } {
        clear_uav(this, cpu, resource, ClearValues::Uint(values), count, rects);
    }
}

/// See [`clear_uav_uint`].
extern "system" fn clear_uav_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes four floats (null is tolerated).
    if let Some(&values) = unsafe { values.as_ref() } {
        clear_uav(
            this,
            cpu,
            resource,
            ClearValues::Float(values),
            count,
            rects,
        );
    }
}

fn clear_uav(
    this: This,
    cpu: u64,
    resource: This,
    values: ClearValues,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        let Some(crate::descriptor::View::Unordered(viewed, counter, desc)) =
            crate::descriptor::view(cpu)
        else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    cpu,
                    "a clear of an unordered access view not recorded here: not done"
                )
            });
            return;
        };
        let resource = if resource.is_null() {
            viewed
        } else {
            resource as usize
        };
        require_no_physical_htile("ClearUnorderedAccessView", viewed as This, resource as This);
        let native_buffer = crate::resource::native_gpu_buffer(viewed as This).is_some()
            || crate::resource::native_gpu_buffer(resource as This).is_some();
        let rects: Vec<RECT> = if count > 0 && !rects.is_null() {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast::<RECT>(), count as usize) }.to_vec()
        } else {
            Vec::new()
        };
        let mapped = if crate::resource::mapped_colour_uav(viewed as This) || crate::resource::mapped_colour_uav(resource as This) {
            if resource != viewed || counter != 0 || (count != 0 && rects.is_empty()) {
                crate::host::fail(format_args!("mapped colour UAV clear requires its matching resource, valid view and readable rectangles"));
            }
            let resource = resource as This;
            let desc = desc.as_ref().map(crate::descriptor::host::uav_desc)
                .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour clear requires an explicit UAV")));
            let (texture, selection) = crate::texture::mapped_colour_uav(resource, &desc)
                .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour clear requires a typed UAV view")));
            let planes = crate::resource::mapped_texture_planes(resource).expect("mapped colour clear storage").clone();
            Some((texture, planes, 0, selection.mips.start, selection.slices, desc))
        } else if [viewed, resource].into_iter().any(|address| {
            let resource = address as This;
            crate::resource::depth_and_unordered(resource) && crate::resource::mapped_texture(resource).is_some()
        }) {
            if resource != viewed || (count != 0 && rects.is_empty()) {
                crate::host::fail(format_args!("mapped depth UAV clear requires its matching resource and readable rectangles"));
            }
            let view = crate::descriptor::View::Unordered(viewed, counter, desc);
            let (write, desc) = crate::draw::native_depth_uav(&view)
                .unwrap_or_else(|| crate::host::fail(format_args!("mapped depth UAV clear requires a supported plane view")));
            let planes = crate::resource::mapped_texture_planes(resource as This).expect("mapped depth clear storage").clone();
            let plane = &write.views[0];
            let plane_index = usize::from(plane.stencil);
            let texture = if plane.stencil || planes.len() == 1 { write.twin.colour.clone() }
                else { write.twin.plane.clone().expect("mapped D32S8 depth twin") };
            Some((texture, planes, plane_index, plane.mip, plane.slices.clone(), desc))
        } else {
            None
        };
        if let Some((texture, planes, plane, mip, slices, desc)) = mapped {
            external(this, Box::new(move |list| {
                let host = crate::host::host().expect("mapped texture clear device");
                // A preceding graphics pass can own bytes reached through
                // a different mapped view. Publish those bytes before detile.
                list.flush_mapped_depth();
                list.flush_indirect();
                list.finish_mapped_texture_uses();
                list.prepare_mapped_texture_uav(&texture, &planes[plane], mip, slices);
                record_uav_clear(&host.device, list, &texture.texture, Some(&desc), values, &rects);
                list.finish_mapped_texture_uses();
                true
            }));
        } else if native_buffer {
            if resource != viewed || (count != 0 && rects.is_empty()) {
                crate::host::fail(format_args!("native buffer UAV clear requires its matching resource and readable rectangles"));
            }
            let view = crate::descriptor::View::Unordered(viewed, counter, desc);
            external(this, Box::new(move |list| clear_native_buffer(list, &view, values, &rects)));
        } else {
            external(this, Box::new(move |list| clear_uav_on_host(list, resource as This, desc, values, &rects)));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, cpu, resource, values, count, rects);
}

/// Matching CPU-only and shader-visible UAV slots owned by one host recording.
/// A slot is immutable through every submission of that recording.
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct ClearViewArena(Vec<ClearViews>);

#[cfg(windows)]
impl ClearViewArena {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.last().is_none_or(|chunk| chunk.next == 0)
    }

    pub(crate) fn reset(&mut self) {
        // HostList resets only after retirement. Keep one chunk for reuse.
        self.0.truncate(1);
        if let Some(chunk) = self.0.first_mut() {
            chunk.next = 0;
        }
    }

    #[cfg(test)]
    pub(crate) fn chunks(&self) -> usize {
        self.0.len()
    }
}

#[cfg(windows)]
struct ClearViews {
    shader: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    cpu: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    step: u32,
    next: u32,
}

#[cfg(windows)]
impl ClearViews {
    const SLOTS: u32 = 32;

    fn new(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> windows::core::Result<Self> {
        use windows::Win32::Graphics::Direct3D12::*;
        let heap = |flags| {
            // SAFETY: both heaps use valid CBV/SRV/UAV descriptions.
            unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: Self::SLOTS,
                    Flags: flags, NodeMask: 0,
                })
            }
        };
        Ok(Self {
            shader: heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?,
            cpu: heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
            // SAFETY: a plain query to the live device.
            step: unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) },
            next: 0,
        })
    }
}

#[cfg(windows)]
fn record_uav_clear(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    list: &crate::host::HostList,
    resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: Option<&windows::Win32::Graphics::Direct3D12::D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    values: ClearValues,
    rects: &[windows::Win32::Foundation::RECT],
) {
    list.with_clear_views(|arena| {
        if arena.0.last().is_none_or(|chunk| chunk.next == ClearViews::SLOTS) {
            let chunk = ClearViews::new(device)
                .unwrap_or_else(|error| crate::host::fail(format_args!("could not allocate UAV clear descriptors: {error}")));
            arena.0.push(chunk);
        }
        arena.0.last_mut().expect("UAV clear descriptor chunk").record(device, list, resource, desc, values, rects);
    });
}

#[cfg(windows)]
fn clear_native_buffer(
    list: &crate::host::HostList,
    view: &crate::descriptor::View,
    values: ClearValues,
    rects: &[windows::Win32::Foundation::RECT],
) -> bool {
    let host = crate::host::host().expect("native buffer clear has a live device");
    let (write, desc) = crate::descriptor::host::native_buffer_clear_view(view)
        .unwrap_or_else(|| crate::host::fail(format_args!("native buffer clear requires a supported raw or typed UAV")));
    // SAFETY: native_buffer_clear_view returns only buffer UAVs.
    let elements = unsafe { desc.Anonymous.Buffer.NumElements };
    let ranges = buffer_clear_ranges(elements, rects)
        .unwrap_or_else(|| crate::host::fail(format_args!("native buffer UAV clear rectangle is outside its view")));
    let buffer = write.target.buffer().expect("native buffer clear target");
    list.flush_indirect();
    record_uav_clear(&host.device, list, buffer, Some(&desc), values, rects);
    if rects.is_empty() {
        list.defer_native_write(write);
    } else {
        let element = write.bytes / u64::from(elements);
        for &(from, to) in crate::host::normalized_ranges(&ranges, &mut Vec::new()) {
            list.defer_native_write(crate::gpu_va::GpuWrite {
                target: write.target.clone(), offset: write.offset + from as u64 * element,
                bytes: (to - from) as u64 * element, stores: None, htile: None,
            });
        }
    }
    true
}

/// Buffer rectangles use view-relative element coordinates. Merge overlap
/// for the ledger, without changing the rectangles passed to the clear.
#[cfg(windows)]
fn buffer_clear_ranges(elements: u32, rects: &[windows::Win32::Foundation::RECT]) -> Option<Vec<(usize, usize)>> {
    rects.iter().map(|rect| {
        let left = u32::try_from(rect.left).ok()?;
        let right = u32::try_from(rect.right).ok()?;
        (rect.top == 0 && rect.bottom == 1 && left < right && right <= elements)
            .then_some((left as usize, right as usize))
    }).collect()
}

#[cfg(windows)]
fn clear_uav_on_host(
    list: &crate::host::HostList,
    resource: This,
    desc: Option<[u32; 10]>,
    values: ClearValues,
    rects: &[windows::Win32::Foundation::RECT],
) -> bool {
    const UNORDERED: u32 = 0x8;
    let Some(host) = crate::host::host() else {
        return false;
    };
    let desc = desc.map(|d| crate::descriptor::host::uav_desc(&d));
    if crate::resource::depth_and_unordered(resource) {
        if list.is_native_compute() {
            crate::host::fail(format_args!("depth UAV clear requires a Direct depth publication pass"));
        }
        let depth = crate::resource::host_copy(resource).expect("depth twin has a host copy");
        let (texture, view) = crate::descriptor::host::depth_twin_clear_uav(resource, desc.as_ref())
            .unwrap_or_else(|| crate::host::fail(format_args!("could not resolve the depth UAV clear's twin view")));
        // A rectangle or a view of one subresource leaves the other texels
        // intact. Seed from an earlier DSV write before modifying the twin.
        list.seed_dirty_depth_twins(|| Some(vec![std::sync::Arc::as_ptr(&depth) as usize]));
        let twin = crate::resource::twin(resource).expect("depth UAV clear has a twin");
        let planar = twin.plane.is_some();
        assert!(list.twin_use(resource, true, !planar), "depth UAV clear must publish through its twin");
        record_uav_clear(&host.device, list, texture, Some(&view), values, rects);
        if planar {
            list.publish_depth_clear(&depth, &twin, texture, &view, rects);
        } else {
            list.twins_written();
        }
        return true;
    }
    if crate::resource::host_resource(resource).is_none() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("a clear of a buffer's unordered access view: not done"));
        return false;
    }
    // A clear of some rectangles keeps the rest: the texture's contents first.
    if crate::external::prepare_input(list, resource).is_none() {
        return false;
    }
    let Some((texture, state)) = crate::external::host_texture(list, resource, UNORDERED) else {
        return false;
    };
    if state != UNORDERED {
        return false;
    }
    record_uav_clear(&host.device, list, &texture, desc.as_ref(), values, rects);
    crate::external::output_written(resource);
    true
}

#[cfg(windows)]
impl ClearViews {
    fn record(
        &mut self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        list: &crate::host::HostList,
        texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        desc: Option<&windows::Win32::Graphics::Direct3D12::D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        values: ClearValues,
        rects: &[windows::Win32::Foundation::RECT],
    ) {
        use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE};
        let desc = desc.map(std::ptr::from_ref);
        let offset = self.next * self.step;
        self.next += 1;
        // SAFETY: an open list, a live texture in the unordered access state,
        // and a fresh slot in this recording's heaps.
        unsafe {
            let at = |heap: &windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap| {
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + offset as usize,
                }
            };
            let (shader_cpu, cpu) = (at(&self.shader), at(&self.cpu));
            device.CreateUnorderedAccessView(texture, None, desc, shader_cpu);
            device.CreateUnorderedAccessView(texture, None, desc, cpu);
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: self.shader.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(offset),
            };
            list.list.SetDescriptorHeaps(&[Some(self.shader.clone())]);
            match values {
                ClearValues::Uint(values) => list
                    .list
                    .ClearUnorderedAccessViewUint(gpu, cpu, texture, &values, rects),
                ClearValues::Float(values) => list
                    .list
                    .ClearUnorderedAccessViewFloat(gpu, cpu, texture, &values, rects),
            }
        }
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, flags: u32) {
    #[cfg(all(windows, feature = "diagnostics"))]
    tracing::trace!(target: "xorcist_gpu::memory_writes", address = format_args!("{dst:#x}"),
        bytes = len, source = format_args!("{src:#x}"), ?this, flags, "CopyMemoryToMemoryX recorded");
    #[cfg(windows)]
    if flags & !0x800 != 0 {
        // Gen9 0x800 selects CP DMA for this API. Every other nonzero
        // flag asks for an additional transformation of data or metadata.
        let operation = match flags & 0x670 {
            0x10 => "resummarize HTile",
            0x20 => "expand depth or colour",
            0x40 => "expand stencil",
            0x60 => "expand depth and stencil",
            0x400 => "invalidate HTile or propagate colour clear",
            _ => "transform resource or metadata",
        };
        crate::host::fail(format_args!(
            "CopyMemoryToMemoryX cannot {operation}, flags={flags:#x}, source={src:#x}, destination={dst:#x}, bytes={len:#x}"
        ));
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len, flags);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some((list, direct)) = occlusion_list(this, kind) {
        if direct {
            list.flush_indirect();
        }
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).begin(list, heap, kind, index, direct);
    }
    let _ = (this, heap, kind, index);
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some((list, direct)) = occlusion_list(this, kind) {
        if direct {
            list.flush_indirect();
        }
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).end(list, heap, kind, index);
    }
    let _ = (this, heap, kind, index);
}

#[cfg(windows)]
fn occlusion_list<'a>(this: This, kind: u32) -> Option<(&'a crate::host::HostList, bool)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
    if kind > 1 || !crate::query::enabled() {
        return None;
    }
    let list = host_list(this)?;
    // SAFETY: a type query on our host list.
    Some((list, unsafe { list.list.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT))
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) use the existing clock approximation. Occlusion uses measured
/// results when enabled, otherwise a conservative visible result.
extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    #[cfg(windows)]
    let measured_occlusion = kind <= BINARY && crate::query::enabled();
    #[cfg(windows)]
    let host = measured_occlusion.then(|| host_list_held(this)).flatten();
    #[cfg(windows)]
    if measured_occlusion && count != 0
        && let Some(list) = host
    {
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).hold_destination(buffer);
    }
    let _ = (heap, first);
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            #[cfg(windows)]
            let what = if measured_occlusion {
                let visible = if kind == BINARY { 1 } else { 1 << 20 };
                let slot = host.zip(first.checked_add(i as u32)).and_then(|(list, index)| {
                    list.queries.lock().unwrap_or_else(|e| e.into_inner()).result_slot(heap, index)
                });
                slot.map_or(Written::OcclusionFallback(visible), |slot| {
                    Written::ResolveOcclusion { slot, kind, visible }
                })
            } else {
                what
            };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};
const _: () = assert!(object::slots(&ALLOCATOR_FUNCTIONS) >= object::console_slots::ALLOCATOR);

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_binding(this, |state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            if crate::host::place::narrow_sync() {
                use std::sync::atomic::Ordering::Relaxed;
                if !sync_flags_need_uav(flags) {
                    crate::host::place::NARROW_STATS[7].fetch_add(1, Relaxed);
                    return;
                }
                crate::host::place::NARROW_STATS[8].fetch_add(1, Relaxed);
            }
            title_wait(this, true);
            if wait_needed(this) && !wait_shared(list) {
                // SAFETY: the same layout; no resource named.
                let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                // SAFETY: an open list.
                unsafe { crate::barstat::rb(&list.list, &[barrier]) };
            }
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Gen9 NONE specifies no synchronization operation. The range is unused
/// for an empty set. Admit the empty and all-range forms with a null base.
fn empty_gen9_pipeline_sync(flags: u32, control: u32, address: u64, size: u64) -> bool {
    const FLUSH_RANGE_ALL: u64 = 0xffff_ffff_ff00;
    flags == 0 && control == 0 && address == 0 && matches!(size, 0 | FLUSH_RANGE_ALL)
}

extern "system" fn sync_gen9(this: This, flags: u32, control: u32, address: u64, size: u64) {
    if !empty_gen9_pipeline_sync(flags, control, address, size) {
        sync(this, flags, control, address, size);
    }
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

type SharedUploads = std::sync::Arc<std::sync::Mutex<UploadArena>>;

#[derive(Default)]
struct UploadArena {
    blocks: Vec<(Upload, usize, usize)>,
}

impl UploadArena {
    fn allocate(&mut self, size: u32, alignment: u32) -> *mut u8 {
        let align = (alignment as usize).max(16);
        if !align.is_power_of_two() {
            return std::ptr::null_mut();
        }
        let size = (size as usize).max(1);
        if let Some((block, capacity, used)) = self.blocks.last_mut() {
            let base = block.start() as usize;
            if let Some(offset) = (base + *used).checked_next_multiple_of(align).map(|aligned| aligned - base)
                && let Some(end) = offset.checked_add(size).filter(|&end| end <= *capacity)
            {
                *used = end;
                // SAFETY: this unused portion is inside the retained block.
                return unsafe { block.start().add(offset) };
            }
        }
        let Some(capacity) = size.checked_add(align - 1).map(|bytes| bytes.max(64 << 10)) else {
            return std::ptr::null_mut();
        };
        let Some(mut block) = Upload::new(capacity) else {
            return std::ptr::null_mut();
        };
        let base = block.start();
        let skip = base.align_offset(align);
        // SAFETY: the allocation includes enough room for worst-case alignment.
        let at = unsafe { base.add(skip) };
        self.blocks.push((block, capacity, skip + size));
        at
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    let list = unsafe { &*this.cast::<List>() };
    let uploads = list.uploads.lock().unwrap_or_else(|e| e.into_inner());
    uploads.lock().unwrap_or_else(|e| e.into_inner()).allocate(size, alignment)
}

/// `OMSetSampleMaskX(mask)`: which samples of a 2x2 quad's pixels draws
/// may write, 16 bits per pixel.
/// Draws with a pixel shader under a mask that leaves pixels out take a
/// pipeline whose pixel shader discards them (`State::pixel_mask`), by each
/// pixel's sample 0 bit: host targets have one sample. The first mask that
/// leaves samples out is logged.
extern "system" fn sample_mask_x(this: This, mask: u64) {
    #[cfg(windows)]
    with_binding(this, |s| s.set_sample_mask(mask));
    #[cfg(not(windows))]
    let _ = this;
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if mask != u64::MAX && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves samples out: masked draws discard those pixels"
        );
    }
}

/// The distinct values a state the host does not apply has been set to,
/// the first eight: the same value again costs two loads.
struct Noted {
    last: std::sync::atomic::AtomicU64,
    any: std::sync::atomic::AtomicBool,
    seen: std::sync::Mutex<Vec<u64>>,
}

impl Noted {
    const fn new() -> Noted {
        Noted {
            last: std::sync::atomic::AtomicU64::new(0),
            any: std::sync::atomic::AtomicBool::new(false),
            seen: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// True the first time `value` is set, for the first eight values.
    fn first(&self, value: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.any.load(Relaxed) && self.last.load(Relaxed) == value {
            return false;
        }
        self.last.store(value, Relaxed);
        self.any.store(true, Relaxed);
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 8 || seen.contains(&value) {
            return false;
        }
        seen.push(value);
        true
    }
}

/// `SetPixelShaderDepthForceZOrderX(ForceOrder)` (0x248, newer lists
/// 0x258). The host has no such switch, so it is not
/// applied; each value the title sets is logged once, to show whether it
/// forces the order at all. Which value a list starts with is not
/// known, so both are logged.
// shortcut: not applied.
extern "system" fn depth_force_z_order_x(_: This, force: i32) {
    static NOTED: Noted = Noted::new();
    if NOTED.first(force as u32 as u64) {
        tracing::warn!(
            force,
            "SetPixelShaderDepthForceZOrderX: a depth order the host does not apply"
        );
    }
}

/// `RSSetShadingRate` consumes both combiner values at recording time.
extern "system" fn shading_rate(this: This, rate: u32, combiners: *const [u32; 2]) {
    validate_shading_rate(rate, combiners);
    #[cfg(windows)]
    set_shading_rate(this, rate);
    #[cfg(not(windows))]
    {
        let _ = this;
        if rate != 0 {
            unsupported_shading_rate(format_args!("a native D3D12 backend is required"));
        }
    }
}

fn supported_shading_rate(rate: u32, combiners: [u32; 2]) -> bool {
    matches!(rate, 0x0 | 0x1 | 0x4 | 0x5) && combiners == [0, 0]
}

fn validate_shading_rate(rate: u32, combiners: *const [u32; 2]) {
    // SAFETY: the title supplies null or two live combiner values.
    let combiners = unsafe { combiners.as_ref() }.copied().unwrap_or([0, 0]);
    if !supported_shading_rate(rate, combiners) {
        unsupported_shading_rate(format_args!("guest rate {rate:#x}, combiners {combiners:?}"));
    }
}

fn unsupported_shading_rate(reason: std::fmt::Arguments<'_>) -> ! {
    #[cfg(windows)]
    crate::host::fail(format_args!("RSSetShadingRate: {reason}"));
    #[cfg(not(windows))]
    {
        eprintln!("RSSetShadingRate: {reason}");
        std::process::abort();
    }
}

extern "system" fn shading_rate_x(_: This, _: *const std::ffi::c_void) {
    unsupported_shading_rate(format_args!("extended Gen9 controls require HTile/CMask and combiner semantics"));
}

#[cfg(windows)]
fn set_shading_rate(this: This, rate: u32) {
    if host_list_held(this).is_none() {
        if rate != 0 {
            unsupported_shading_rate(format_args!("no native graphics list for rate {rate:#x}"));
        }
        return;
    }
    if list_type(this) != 0 {
        unsupported_shading_rate(format_args!("non-direct guest command list"));
    }
    with_set_state(this, |host, state| {
        apply_shading_rate(host, rate);
        state.set_shading_rate(rate);
    });
}

#[cfg(windows)]
pub(crate) fn apply_shading_rate(host: &crate::host::HostList, rate: u32) {
    static TIER: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let tier = *TIER.get_or_init(|| {
        crate::host::host().map_or(0, |host| vrs::tier(&host.device))
    });
    if let Err(reason) = vrs::apply(&host.list, tier, rate) {
        unsupported_shading_rate(format_args!("{reason} for rate {rate:#x}"));
    }
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{List, Ordering, This, reuse_selector_segments, with_binding, with_set_state, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_set_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_set_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_set_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_set_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        // SAFETY: this is a guest command list, or null.
        let defer = unsafe { this.cast::<List>().as_ref() }.is_some_and(|list| {
            reuse_selector_segments() && list.replay_tail && list.host().is_none()
                && !list.closed.load(Ordering::Acquire)
        });
        if defer {
            // Replay emits the current reference when the successor first
            // records work. Until then only the guest state needs to change.
            with_binding(this, |s| s.set_stencil_ref(None, reference));
        } else {
            with_set_state(this, |list, s| s.set_stencil_ref(Some(list), reference));
        }
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_set_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_binding(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_signature(this: This, root: This) {
        with_binding(this, |s| s.set_root_signature(true, root));
    }
    pub(super) extern "system" fn graphics_signature(this: This, root: This) {
        with_binding(this, |s| s.set_root_signature(false, root));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_binding(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_binding(this, |s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_binding(this, |s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let mut range_buf = [0u64; 8];
        let handles_vec: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            let n = count as usize;
            if n <= range_buf.len() {
                for (i, slot) in range_buf[..n].iter_mut().enumerate() {
                    *slot = first + 128 * i as u64;
                }
                &range_buf[..n]
            } else {
                handles_vec = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                &handles_vec
            }
        } else {
            items(handles, count)
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_set_state(this, |list, s| s.set_targets(list, handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        let record = || super::draw_with_conditional_depth(this, "draw", super::DrawCall::Draw {
            count: vertices, instances, first, first_instance,
        });
        #[cfg(feature = "diagnostics")]
        {
            crate::pixel_probe::with_guest_draw(record);
            super::finish_pixel_probe_recording(this);
        }
        #[cfg(not(feature = "diagnostics"))]
        record();
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6).
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        super::record_mesh(this, [x, y, z], "dispatch_mesh");
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            if let Some(list) = super::host_list(this) {
                list.taint_queries();
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        super::record_mesh(this, [x, 1, 1], "dispatch_mesh_x");
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        let record = || super::draw_with_conditional_depth(this, "draw_indexed", super::DrawCall::Indexed {
            count: indices, instances, first, base, first_instance,
        });
        #[cfg(feature = "diagnostics")]
        {
            crate::pixel_probe::with_guest_draw(record);
            super::finish_pixel_probe_recording(this);
        }
        #[cfg(not(feature = "diagnostics"))]
        record();
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWS_EVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every draw recorded since the start (the warm-up start watches it).
static DRAWS_EVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws recorded since the start, any kind ([`take_counts`] empties its own count).
pub(crate) fn draws_ever() -> u64 {
    DRAWS_EVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// The byte range read by the supported single-argument host signatures.
/// Padded records are allowed, but each record must contain its argument.
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16, // draw
        1 => 20, // indexed draw
        2 | 10 | 105 => 12, // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    (max != 0 && stride >= minimum && stride.is_multiple_of(4))
        .then(|| u64::from(stride) * u64::from(max))
}

/// Validate against the resource named by the call, not just a shadow
/// window which may also cover neighboring or overlapping allocations.
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    if !offset.is_multiple_of(4) || offset.checked_add(bytes)? > width {
        return None;
    }
    let address = base.checked_add(offset)?;
    address.checked_add(bytes)?;
    Some(address)
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// Native Compute can also execute address-free root constant records when
/// their DWORDs have a lossless mapping into the translated root signature.
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    #[cfg(windows)]
    if max != 0 {
        // SAFETY: this is a guest command list, or null. An unmaterialized
        // successor has no mapped-depth pass to flush.
        let existing = unsafe { this.cast::<List>().as_ref() }.and_then(List::host);
        let list = if reuse_selector_segments() { existing } else { host_list_held(this) };
        if let Some(list) = list {
            list.flush_mapped_depth();
        }
    }
    #[cfg(windows)]
    if (!reuse_selector_segments() || is_native_compute_list(this))
        && let Some(list) = host_list_held(this)
        && list.is_native_compute()
    {
        let dispatch = crate::signature::dispatch(signature)
            .unwrap_or_else(|| crate::host::fail(format_args!("native Compute requires a checked DISPATCH signature")));
        if max == 0 {
            let named_range = |resource, offset, bytes| {
                crate::resource::buffer_size(resource)
                    .and_then(|width| indirect_buffer_address(0, width, offset, bytes))
            };
            if named_range(arguments, offset, 0).is_none()
                || (!count.is_null() && named_range(count, count_offset, 4).is_none())
            {
                crate::host::fail(format_args!("native Compute indirect dispatch requires valid argument buffer ranges"));
            }
            with_state(this, |_, state| state.zero_dispatch_indirect(&dispatch));
            return;
        }
        let bytes = u64::from(dispatch.stride) * u64::from(max);
        let range = |resource, offset, bytes| {
            crate::resource::native_gpu_buffer(resource).and_then(|(target, width)| {
                indirect_buffer_address(0, width, offset, bytes)?;
                Some(crate::gpu_va::GpuRead { target: target.clone(), offset, bytes })
            }).unwrap_or_else(|| crate::host::fail(format_args!("native Compute indirect dispatch requires mapped GPU argument buffers")))
        };
        let argument = range(arguments, offset, bytes);
        let counter = (!count.is_null()).then(|| range(count, count_offset, 4));
        with_state(this, |list, state| state.native_dispatch_indirect(list, &dispatch, max, argument, counter));
        return;
    }
    if max == 0 {
        return;
    }
    let Some((stride, args)) = crate::signature::layout(signature) else {
        #[cfg(windows)]
        if let Some(list) = host_list(this) {
            list.taint_queries();
        }
        return;
    };
    let address = indirect_record_bytes(args, stride, max).and_then(|bytes| {
        crate::resource::buffer_bytes(arguments)
            .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))
    });
    let counter = crate::resource::buffer_bytes(count)
        .and_then(|(p, width)| indirect_buffer_address(p as u64, width, count_offset, 4));
    let mut ran = false;
    #[cfg(windows)]
    if let ([[guest_kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *guest_kind == DISPATCH_SINGLE { DISPATCH } else { *guest_kind };
        let fresh_tail = fresh_selector_tail(this);
        let list = host_list_held(this);
        with_state_on(list, this, "execute_indirect", |list, s| {
            #[cfg(feature = "diagnostics")]
            if matches!(kind, 0 | 1 | 10) { crate::draw::closed::begin(s, false, true); }
            s.bindless_checkpoint = matches!(kind, 0 | 1 | 10) && crate::draw::State::checkpoint_draw();
            s.bindless_cut = s.bindless_checkpoint;
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
            s.bindless_checkpoint = false;
            s.bindless_cut = false;
            #[cfg(feature = "diagnostics")]
            { s.closed_measure_kind = None; }
        });
        if list.is_some_and(|list| seal_bindless_snapshot(this, list, DrawCall::Indirect {
            layout: (kind, stride, max), address, count: counter,
            resources: [arguments as usize, count as usize],
            offsets: [offset, count_offset],
            #[cfg(feature = "diagnostics")]
            signature_kind: *guest_kind,
        }, fresh_tail)) {
            return;
        }
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: argument range valid {}, count range valid {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.taint_queries();
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    mask: u32,
    wide: bool,
    pub(crate) prefetch: bool,
}

#[cfg(windows)]
static SELECTOR_BOUNDARY: u64 = 0;

impl ValueWait {
    #[cfg(windows)]
    pub(crate) fn selector_boundary(&self) -> bool {
        self.address == (&raw const SELECTOR_BOUNDARY) as u64 && self.comparison == 8
            && self.reference == 0 && self.mask == u32::MAX && self.wide && !self.prefetch
    }

    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `XORCIST_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return !self.prefetch;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !self.prefetch && *ASK.get_or_init(|| std::env::var_os("XORCIST_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            #[cfg(windows)]
            if self.prefetch {
                crate::host::fail(format_args!("PFP memory wait cannot read guest address {:#x}", self.address));
            }
            return !self.prefetch;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Gen9 Wait32BitValueX masks the loaded value, not the reference.
    /// Wait64BitValueX compares the entire loaded word.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = if self.wide { value } else { value & u64::from(self.mask) };
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

const SELECT_ENGINE_PFP: u32 = 1;

fn require_memory_wait(wide: bool, comparison: u32, flags: u32) {
    const SELECT_ENGINE_CE: u32 = 2;
    const SELECT_ENGINE_PFP_AND_CE: u32 = SELECT_ENGINE_PFP | SELECT_ENGINE_CE;
    const GREATER_EQUAL: u32 = 7;
    let reason = match (flags, comparison) {
        (0, 1..=8) | (SELECT_ENGINE_PFP, GREATER_EQUAL) => return,
        (0, _) => "invalid comparison",
        (SELECT_ENGINE_PFP, _) => "PFP requires GREATER_EQUAL",
        (SELECT_ENGINE_CE | SELECT_ENGINE_PFP_AND_CE, _) if crate::device::newer() => {
            "Gen9 CE selection has no verified command-stream route"
        }
        _ => "invalid engine flags",
    };
    let api = if wide { "Wait64BitValueX" } else { "Wait32BitValueX" };
    #[cfg(windows)]
    crate::host::fail(format_args!("{api}: {reason} (comparison {comparison}, flags {flags:#x})"));
    #[cfg(not(windows))]
    {
        eprintln!("{api}: {reason} (comparison {comparison}, flags {flags:#x})");
        std::process::abort();
    }
}

fn wait_for(this: This, wait: ValueWait, flags: u32) {
    let ValueWait { address, comparison, reference, mask, wide, prefetch } = wait;
    require_memory_wait(wide, comparison, flags);
    #[cfg(windows)]
    if prefetch {
        // A PFP wait prevents issuing later packets. The preceding segment
        // and unrelated guest queues remain eligible to run.
        // SAFETY: the command was issued on a live guest graphics list.
        let direct = unsafe { this.cast::<List>().as_ref() }.is_some_and(|list| list.kind == 0);
        if !direct || !crate::queue::cuts() || address == 0
            || !address.is_multiple_of(if wide { 8 } else { 4 }) || crate::gpu_va::is_mapped_domain(address)
        {
            crate::host::fail(format_args!(
                "PFP memory wait requires a Direct segment boundary and an aligned CPU-visible GPU address; address={address:#x}, reference={reference:#x}"
            ));
        }
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            mask = format_args!("{mask:#x}"),
            flags = format_args!("{flags:#x}"),
            met = ?(!prefetch).then(|| wait.met()),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {:?} mask {mask:#x} flags {flags:#x}",
                (!prefetch).then(|| wait.met())
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u32, mask: u32, flags: u32) {
    wait_for(this, ValueWait { address, comparison, reference: u64::from(reference), mask, wide: false, prefetch: flags == SELECT_ENGINE_PFP }, flags);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64, flags: u32) {
    wait_for(this, ValueWait { address, comparison, reference, mask: u32::MAX, wide: true, prefetch: flags == SELECT_ENGINE_PFP }, flags);
}

/// One of the title's barrier groups, laid out as the PC's
/// `D3D12_BARRIER_GROUP`: the kind of its barriers (0 global, 1 texture,
/// 2 buffer), how many, and where they are.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// What the barriers of a call say of unordered access (what shaders write).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupWrites {
    /// A barrier ends an unordered access: what shaders wrote is used next.
    /// Also what is not understood (a kind unknown, no groups given).
    Ended,
    /// Unordered access only begins.
    Begun,
    /// Other accesses and layouts alone.
    Other,
}

/// Each barrier of the groups as `(kind, [sync before, sync after, access
/// before, access after])`: barriers of all kinds begin with those four
/// (16, 64 and 40 bytes a global, texture and buffer barrier). `false` if
/// a group is not one of those kinds, and nothing more is read.
///
/// # Safety
/// `groups` holds `count` groups of the title, live for the call.
unsafe fn group_barriers(groups: *const u8, count: u32, mut each: impl FnMut(u32, [u32; 4])) -> bool {
    const SIZES: [usize; 3] = [16, 64, 40];
    if groups.is_null() {
        return false;
    }
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        let Some(&size) = SIZES.get(g.kind as usize) else { return false };
        if g.count > 0 && g.barriers.is_null() {
            return false;
        }
        for i in 0..g.count as usize {
            // SAFETY: `count` barriers of that size, each beginning with four 32-bit values.
            each(g.kind, unsafe { g.barriers.add(i * size).cast::<[u32; 4]>().read_unaligned() });
        }
    }
    true
}

/// What the groups say of unordered access ([`GroupWrites`]).
///
/// # Safety
/// As [`group_barriers`].
unsafe fn group_writes(groups: *const u8, count: u32) -> GroupWrites {
    const UNORDERED: u32 = 0x10;
    let mut found = GroupWrites::Other;
    // SAFETY: the caller's.
    let known = unsafe {
        group_barriers(groups, count, |_, [_, _, before, after]| {
            if before & UNORDERED != 0 {
                found = GroupWrites::Ended;
            } else if after & UNORDERED != 0 && found == GroupWrites::Other {
                found = GroupWrites::Begun;
            }
        })
    };
    if known { found } else { GroupWrites::Ended }
}

/// Which of the title's barrier groups record a wait for every earlier
/// shader write (`XORCIST_GROUP_WAITS`): `all` of them (unset: as it was),
/// `named` (the groups that name unordered access, before or after), or
/// `ended` (only the groups that end one). With `XORCIST_AB` naming the
/// switch (diagnostics builds): `all` in its phases on, `ended` in the others.
#[cfg(windows)]
fn group_waits(writes: GroupWrites) -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("XORCIST_GROUP_WAITS")) {
            return crate::ab::on(bit) || writes == GroupWrites::Ended;
        }
    }
    match group_waits_set() {
        0 => true,
        1 => writes != GroupWrites::Other,
        _ => writes == GroupWrites::Ended,
    }
}

/// `XORCIST_GROUP_WAITS`: 0 unset (`all`), 1 `named`, 2 `ended`.
#[cfg(windows)]
fn group_waits_set() -> u8 {
    static SET: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SET.get_or_init(|| match std::env::var("XORCIST_GROUP_WAITS").as_deref() {
        Ok("named") => 1,
        Ok("ended") => 2,
        _ => 0,
    })
}

/// Standard D3D12 Enhanced Barriers group descriptor as passed by the title.
#[repr(C)]
#[derive(Clone, Copy)]
struct TitleBarrierGroup {
    kind: u32,
    num: u32,
    ptr: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleGlobalBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleBufferBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: This,
    offset: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TitleTextureBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    subresources: [u32; 6],
    flags: u32,
}

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(size_of::<TitleBarrierGroup>() == size_of::<D3D12_BARRIER_GROUP>());
    assert!(size_of::<TitleGlobalBarrier>() == size_of::<D3D12_GLOBAL_BARRIER>());
    assert!(size_of::<TitleBufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());
    assert!(size_of::<TitleTextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
};

/// Compact narrowed barrier record carried across the thin recording tape.
/// `kind`: 0 = legacy-narrowed global, 1 = texture UAV, 2 = shadow buffer,
/// 3 = exact native buffer, 4 = exact global scope, 5 = physical depth layout,
/// 6 = physical depth discard, 7/8 = layout of physical depth/stencil plane,
/// 9 = private depth discard, 10 = logical depth to shader read.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CompactBarrier {
    kind: u32,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    group: u32,
    resource: This,
}

pub(crate) enum PackedGroups {
    Skip,
    Global,
    Narrow(Vec<CompactBarrier>),
    Invalid(&'static str),
    #[cfg(windows)]
    PhysicalHtile(TitleTextureBarrier),
}

/// Whether a legacy buffer state transition involves a write state or `COMMON`
/// and therefore needs an ordering barrier on the host.
fn buffer_transition_needs_uav(before: u32, after: u32) -> bool {
    // COMMON (0), UNORDERED_ACCESS (0x8), STREAM_OUT (0x100), COPY_DEST (0x400).
    const WRITE_STATES: u32 = 0x8 | 0x100 | 0x400;
    before == 0 || after == 0 || ((before | after) & WRITE_STATES) != 0
}

/// Whether console pipeline-sync flush flags include color/depth block flushes,
/// shader execution waits, full-GPU idle, or shader cache writeback/invalidation
/// that require a host barrier. Pure front-end/PFP/KCache flushes do not.
fn sync_flags_need_uav(flags: u32) -> bool {
    // Color/depth block & metadata flushes (0x3F), shader partial flushes
    // (CS/VS/PS), full idle, and L1/L2 texture/shader cache writeback/invalidate bits.
    const SYNC_MASK: u32 = 0x0000_003F
        | 0x0002_0000
        | 0x0010_0000
        | 0x0100_0000
        | 0x0020_0000
        | 0x0000_0800
        | 0x0000_1000
        | 0x0000_2000
        | 0x0004_0000
        | 0x0040_0000
        | 0x0080_0000;
    flags == 0 || (flags & SYNC_MASK) != 0
}

/// Masks a title `D3D12_BARRIER_SYNC` bitfield to valid non-split PC sync bits,
/// falling back to `SYNC_ALL (1)` if unknown bits remain or the result is empty.
fn safe_sync(bits: u32) -> u32 {
    const KNOWN: u32 = 0x0180_FFFF;
    let masked = bits & KNOWN;
    if masked == 0 || (bits & !KNOWN & !0x8000_0000) != 0 {
        1
    } else {
        masked
    }
}

fn global_barrier_needs_host(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    const NO_ACCESS: u32 = 0x8000_0000;
    // Any write access: RTV, UAV, DSV_WRITE, STREAM_OUT, COPY_DEST, RESOLVE_DEST, RT_AS_WRITE.
    const WRITE_ACCESS: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x8000;
    if sync_before == 0 || sync_after == 0 {
        return false;
    }
    // Keep COMMON (0), NO_ACCESS execution/flush barriers, and any RAW/WAR/WAW write access.
    access_before == 0
        || access_after == 0
        || access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || ((access_before | access_after) & WRITE_ACCESS) != 0
}

fn buffer_barrier_needs_host(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    const NO_ACCESS: u32 = 0x8000_0000;
    // Buffer write accesses: UAV, STREAM_OUT, COPY_DEST, RT_AS_WRITE.
    const WRITE_ACCESS: u32 = 0x10 | 0x100 | 0x400 | 0x8000;
    if sync_before == 0 || sync_after == 0 {
        return false;
    }
    // Keep COMMON (0), NO_ACCESS execution/flush barriers, and any RAW/WAR/WAW write access.
    access_before == 0
        || access_after == 0
        || access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || ((access_before | access_after) & WRITE_ACCESS) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureBarrierKind {
    Skip,
    UavOnly,
    ScopedGlobal,
}

fn classify_texture_barrier(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> TextureBarrierKind {
    const NO_ACCESS: u32 = 0x8000_0000;
    const UAV_ACCESS: u32 = 0x10;
    // Non-UAV texture writes: RTV, DSV_WRITE, COPY_DEST, RESOLVE_DEST.
    const NON_UAV_WRITE: u32 = 0x8 | 0x20 | 0x400 | 0x1000;
    if sync_before == 0 || sync_after == 0 {
        return TextureBarrierKind::Skip;
    }
    if access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || access_before == 0
        || access_after == 0
        || ((access_before | access_after) & NON_UAV_WRITE) != 0
    {
        return TextureBarrierKind::ScopedGlobal;
    }
    if access_before == UAV_ACCESS && access_after == UAV_ACCESS {
        return TextureBarrierKind::UavOnly;
    }
    if ((access_before | access_after) & UAV_ACCESS) != 0 {
        // UAV <-> SRV / other read accesses need a full stage/cache barrier,
        // not a legacy UAV-only barrier (especially for bindless SRV reads).
        return TextureBarrierKind::ScopedGlobal;
    }
    TextureBarrierKind::Skip
}

fn push_scoped_global(out: &mut Vec<CompactBarrier>, sync_before: u32, sync_after: u32) {
    let sb = safe_sync(sync_before);
    let sa = safe_sync(sync_after);
    if !out.iter().any(|c| c.kind == 0 && c.sync_before == sb && c.sync_after == sa) {
        out.push(CompactBarrier {
            kind: 0,
            sync_before: sb,
            sync_after: sa,
            access_before: 0,
            access_after: 0,
            group: 0,
            resource: std::ptr::null(),
        });
    }
}

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PhysicalDepthScope { Undefined, Write, DepthRead, ShaderRead, CombinedRead, CopySource }

#[cfg(windows)]
const LOGICAL_DEPTH_SHADER_READ: u32 = 10;

#[cfg(windows)]
impl PhysicalDepthScope {
    fn from_barrier(layout: u32, sync: u32, access: u32) -> Option<Self> {
        Some(match (layout, sync, access) {
            (u32::MAX, 0, 0x8000_0000) => Self::Undefined,
            (4, 0x20, 0x20) => Self::Write,
            (5, 0x20, 0x40) => Self::DepthRead,
            (6, 0x1000, 0x80) => Self::ShaderRead,
            (7, 0x200, 0x800) => Self::CopySource,
            (0x13, 0x1020 | 0x1000, 0xc0) => Self::CombinedRead,
            _ => return None,
        })
    }

    fn full_discard(b: TitleTextureBarrier) -> bool {
        use PhysicalDepthScope::*;
        b.flags == 1 && b.subresources[0] == u32::MAX && b.subresources[1] == 0
            && Self::from_barrier(b.layout_before, b.sync_before, b.access_before) == Some(Undefined)
            && match Self::from_barrier(b.layout_after, b.sync_after, b.access_after) {
                Some(ShaderRead | Write | DepthRead) => true,
                Some(CombinedRead) => b.sync_after == 0x1020,
                _ => false,
            }
    }

    fn full_write_to_shader_read(b: TitleTextureBarrier) -> bool {
        b.flags == 0 && b.subresources[0] == u32::MAX && b.subresources[1] == 0
            && Self::from_barrier(b.layout_before, b.sync_before, b.access_before) == Some(Self::Write)
            && Self::from_barrier(b.layout_after, b.sync_after, b.access_after) == Some(Self::ShaderRead)
    }

    fn barrier_kind(b: TitleTextureBarrier) -> Option<u32> {
        use PhysicalDepthScope::*;
        let before = Self::from_barrier(b.layout_before, b.sync_before, b.access_before)?;
        let after = Self::from_barrier(b.layout_after, b.sync_after, b.access_after)?;
        let all = b.subresources[0] == u32::MAX && b.subresources[1] == 0;
        if all && matches!((before, after, b.flags), (Undefined, ShaderRead, 0 | 1) | (ShaderRead, Undefined, 0))
            && crate::resource::htile_srv_barrier_preserves_backing(b.resource)
        {
            return Some(5);
        }
        if b.flags == 1 {
            return (Self::full_discard(b) && crate::resource::htile_discard(b.resource).is_some()).then_some(6);
        }
        if b.flags != 0 {
            return None;
        }
        if before == CopySource || after == CopySource {
            // DevPC for the texture-compatible D32S8 profile emits cache
            // ordering on entry to COPY_SOURCE without expanding HTile.
            return (all && matches!((before, after), (ShaderRead, CopySource) | (CopySource, ShaderRead))
                && crate::resource::physical_depth_copy_source_profile(b.resource)).then_some(5);
        }
        let compatible = crate::resource::texture_compatible_htile(b.resource);
        let neutral_layouts = crate::resource::htile_neutral_scope_profile(b.resource);
        if all {
            let neutral = neutral_layouts || matches!((before, after), (Undefined | ShaderRead, Write))
                || compatible && matches!((before, after), (Write, ShaderRead) | (ShaderRead, Undefined | DepthRead | CombinedRead));
            return neutral.then_some(5);
        }
        // The explicit plane matrix covers both cache scopes for Combined
        // Read. The four live layouts here retain the existing payload.
        let [0, 1, 0, 1, plane @ 0..=1, 1] = b.subresources else { return None };
        if !neutral_layouts || before == Undefined || after == Undefined { return None }
        if crate::resource::depth_only_htile_clear_profile(b.resource) {
            return (plane == 0).then_some(5);
        }
        Some(7 + plane)
    }
}

/// Classifies an enhanced `Barrier()` call while its guest array is live.
/// Exact native groups apply independently of diagnostic narrowing.
pub(crate) fn pack_barrier_groups(count: u32, groups: *const u8, narrow: bool, compute: bool) -> PackedGroups {
    if count == 0 {
        return PackedGroups::Skip;
    }
    if groups.is_null() || count > 256 {
        return PackedGroups::Global;
    }
    let mut out = Vec::new();
    let mut native = false;
    let mut physical_depth = false;
    let mut other = false;
    let mut global = false;
    let group_ptr = groups.cast::<TitleBarrierGroup>();
    for g in 0..count as usize {
        // SAFETY: title passed `count` barrier groups (`count <= 256`, non-null).
        let group = unsafe { group_ptr.add(g).read_unaligned() };
        if group.num == 0 {
            continue;
        }
        if group.ptr.is_null() || group.num > 4096 {
            return PackedGroups::Invalid("invalid barrier group array");
        }
        match group.kind {
            0 => {
                let p = group.ptr.cast::<TitleGlobalBarrier>();
                // The Recorder preserves this homogeneous enhanced group as one operation.
                // SAFETY: the live group array and its count were checked above.
                let exact_compute = compute && count == 1 && unsafe { std::slice::from_raw_parts(p, group.num as usize) }
                    .iter().copied().all(exact_global_compute_uav_barrier);
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` global barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    if exact_global_copy_barrier(b) || exact_compute {
                        out.push(CompactBarrier {
                            kind: 4, sync_before: b.sync_before, sync_after: b.sync_after,
                            access_before: b.access_before, access_after: b.access_after,
                            group: g as u32, resource: std::ptr::null(),
                        });
                        continue;
                    }
                    other = true;
                    if narrow && global_barrier_needs_host(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        push_scoped_global(&mut out, b.sync_before, b.sync_after);
                    }
                }
            }
            1 => {
                let p = group.ptr.cast::<TitleTextureBarrier>();
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` texture barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    #[cfg(all(windows, feature = "diagnostics"))]
                    if crate::resource::depth_ledger_address().is_some() && crate::resource::is_resource(b.resource)
                        && crate::resource::mapped_htile(b.resource)
                    {
                        let address = crate::resource::gpu_address(b.resource);
                        if crate::resource::depth_ledger_watched(address, 1) {
                            tracing::info!(target: "xorcist_gpu::depth_ledger", address, object = ?b.resource, compute, narrow,
                                before = b.layout_before, after = b.layout_after, b.sync_before, b.sync_after,
                                b.access_before, b.access_after, b.flags, "guest depth barrier");
                        }
                    }
                    #[cfg(windows)]
                    if PhysicalDepthScope::full_write_to_shader_read(b) && crate::resource::private_logical_d16(b.resource) {
                        if !narrow {
                            return pack_barrier_groups(count, groups, true, compute);
                        }
                        physical_depth = true;
                        out.push(CompactBarrier {
                            kind: LOGICAL_DEPTH_SHADER_READ, sync_before: b.sync_before, sync_after: b.sync_after,
                            access_before: b.access_before, access_after: b.access_after,
                            group: g as u32, resource: b.resource,
                        });
                        continue;
                    }
                    #[cfg(windows)]
                    if PhysicalDepthScope::full_discard(b) && crate::resource::private_depth(b.resource) {
                        if compute {
                            return PackedGroups::Invalid("private depth DISCARD requires a Direct list");
                        }
                        if !narrow {
                            return pack_barrier_groups(count, groups, true, compute);
                        }
                        physical_depth = true;
                        out.push(CompactBarrier {
                            kind: 9, sync_before: b.sync_before, sync_after: b.sync_after,
                            access_before: b.access_before, access_after: b.access_after,
                            group: g as u32, resource: b.resource,
                        });
                        continue;
                    }
                    #[cfg(windows)]
                    if (b.layout_before != b.layout_after || b.flags != 0) && crate::resource::mapped_htile(b.resource) {
                        if let Some(kind) = PhysicalDepthScope::barrier_kind(b) {
                            if !narrow {
                                // Keep scoped transitions for the rest of the
                                // same batch alongside this named barrier.
                                return pack_barrier_groups(count, groups, true, compute);
                            }
                            physical_depth = true;
                            out.push(CompactBarrier {
                                kind, sync_before: b.sync_before, sync_after: b.sync_after,
                                access_before: b.access_before, access_after: b.access_after,
                                group: g as u32, resource: b.resource,
                            });
                            continue;
                        }
                        return PackedGroups::PhysicalHtile(b);
                    }
                    other = true;
                    if !narrow {
                        continue;
                    }
                    match classify_texture_barrier(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        TextureBarrierKind::Skip => {}
                        TextureBarrierKind::ScopedGlobal => {
                            push_scoped_global(&mut out, b.sync_before, b.sync_after);
                        }
                        TextureBarrierKind::UavOnly => {
                            if b.resource.is_null() {
                                push_scoped_global(&mut out, b.sync_before, b.sync_after);
                            } else {
                                out.push(CompactBarrier {
                                    kind: 1,
                                    sync_before: safe_sync(b.sync_before),
                                    sync_after: safe_sync(b.sync_after),
                                    access_before: 0,
                                    access_after: 0,
                                    group: 0,
                                    resource: b.resource,
                                });
                            }
                        }
                    }
                }
            }
            2 => {
                let p = group.ptr.cast::<TitleBufferBarrier>();
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` buffer barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    match native_buffer_barrier_record(b) {
                        Ok(Some(mut copy)) => {
                            native = true;
                            copy.group = g as u32;
                            out.push(copy);
                            continue;
                        }
                        Ok(None) => other = true,
                        Err(reason) => return PackedGroups::Invalid(reason),
                    }
                    if !narrow {
                        continue;
                    }
                    if buffer_barrier_needs_host(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        if b.resource.is_null() {
                            global = true;
                            continue;
                        }
                        out.push(CompactBarrier {
                            kind: 2,
                            sync_before: safe_sync(b.sync_before),
                            sync_after: safe_sync(b.sync_after),
                            access_before: 0,
                            access_after: 0,
                            group: 0,
                            resource: b.resource,
                        });
                    }
                }
            }
            _ => {
                other = true;
                global = true;
            }
        }
    }
    if physical_depth && global {
        PackedGroups::Invalid("depth layout transition mixed with an unclassified barrier")
    } else if native && other {
        PackedGroups::Invalid("native buffer barriers require a batch of exact buffer or global directives")
    } else if global || (!narrow && other) {
        PackedGroups::Global
    } else if out.is_empty() {
        PackedGroups::Skip
    } else {
        if other {
            // A legacy-narrowed batch cannot mix exact and approximate records.
            out.retain_mut(|record| {
                if record.kind == 4 {
                    record.kind = 0;
                    return global_barrier_needs_host(record.sync_before, record.sync_after, record.access_before, record.access_after);
                }
                true
            });
        }
        PackedGroups::Narrow(out)
    }
}

fn exact_global_copy_barrier(b: TitleGlobalBarrier) -> bool {
    const SYNC_COPY: u32 = 0x200;
    b.sync_before == SYNC_COPY && b.sync_after == SYNC_COPY
        && BufferBarrierAccess::from_guest(b.access_before).is_some()
        && BufferBarrierAccess::from_guest(b.access_after).is_some()
}

fn exact_global_compute_uav_barrier(b: TitleGlobalBarrier) -> bool {
    const COMPUTE_SHADING: u32 = 0x80;
    const UNORDERED_ACCESS: u32 = 0x10;
    b.sync_before == COMPUTE_SHADING && b.sync_after == COMPUTE_SHADING
        && b.access_before == UNORDERED_ACCESS && b.access_after == UNORDERED_ACCESS
}

/// The Compute UAV scope can be expressed on a Direct or Compute
/// command list when the host device exposes Enhanced Barriers.
#[cfg(windows)]
fn exact_global_compute_supported(this: This, enhanced: bool) -> bool {
    if !enhanced || this.is_null() {
        return false;
    }
    // SAFETY: this is called only with the live command list of a guest Barrier.
    unsafe { matches!((*this.cast::<List>()).kind, 0 | 2) }
}

#[cfg(not(windows))]
fn native_buffer_barrier_record(_: TitleBufferBarrier) -> Result<Option<CompactBarrier>, &'static str> {
    Ok(None)
}

#[cfg(windows)]
enum NativeBufferScope {
    Copy(BufferBarrierAccess),
    ComputeUav,
    IndirectArgument,
}

#[cfg(windows)]
impl NativeBufferScope {
    fn from_guest(sync: u32, access: u32) -> Option<Self> {
        // Scarlett d3d12_xs.h:25700 and :25729 define these enum values.
        match (sync, access) {
            (0x200, access) => BufferBarrierAccess::from_guest(access).map(Self::Copy),
            (0x80, 0x10) => Some(Self::ComputeUav),
            (0x800, 0x200) => Some(Self::IndirectArgument),
            _ => None,
        }
    }

    fn native(self) -> (windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC,
        windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS) {
        use windows::Win32::Graphics::Direct3D12::*;
        match self {
            Self::Copy(access) => (D3D12_BARRIER_SYNC_COPY, access.native()),
            Self::ComputeUav => (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            Self::IndirectArgument => (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
        }
    }
}

#[cfg(windows)]
fn native_buffer_barrier_record(b: TitleBufferBarrier) -> Result<Option<CompactBarrier>, &'static str> {
    if !crate::resource::is_resource(b.resource) {
        return Ok(None);
    }
    let Some((region, bytes)) = crate::resource::native_gpu_buffer(b.resource) else { return Ok(None) };
    use NativeBufferScope::{ComputeUav, Copy, IndirectArgument};
    match (NativeBufferScope::from_guest(b.sync_before, b.access_before), NativeBufferScope::from_guest(b.sync_after, b.access_after)) {
        (Some(Copy(_)), Some(Copy(_))) => {}
        (Some(ComputeUav), Some(ComputeUav | IndirectArgument)) if region.unordered() => {}
        _ => return Err("unsupported native buffer synchronization or access scope"),
    }
    if b.offset != 0 || (b.size != bytes && b.size != u64::MAX) {
        return Err("native buffer barrier range must cover the whole guest buffer");
    }
    if region.size() != bytes || region.buffer().is_none() {
        return Err("native buffer barrier requires one resource-sized native buffer");
    }
    Ok(Some(CompactBarrier {
        kind: 3,
        sync_before: b.sync_before,
        sync_after: b.sync_after,
        access_before: b.access_before,
        access_after: b.access_after,
        group: 0,
        resource: b.resource,
    }))
}

/// The vectors one [`replay_narrow_barrier_groups`] call fills, kept from call
/// to call on the recording thread: a frame makes 653-816 such calls, and four
/// `Vec::new()` each was some three thousand allocations.
///
/// `D3D12_BUFFER_BARRIER::pResource` is a `ManuallyDrop` the API needs, so
/// `Vec::clear` alone would leak the reference it holds: [`BarScratch::clear`]
/// drops those and keeps the capacity.
#[cfg(windows)]
mod bar_scratch {
    use windows::Win32::Graphics::Direct3D12::*;

    use super::{Barrier, This};

    #[derive(Default)]
    pub(super) struct BarScratch {
        pub(super) globals: Vec<D3D12_GLOBAL_BARRIER>,
        pub(super) buffers: Vec<D3D12_BUFFER_BARRIER>,
        pub(super) kept: Vec<ID3D12Resource>,
        pub(super) seen: Vec<(This, u32, u32)>,
        pub(super) uavs: Vec<Barrier>,
        pub(super) groups: Vec<D3D12_BARRIER_GROUP>,
    }

    impl Drop for BarScratch {
        fn drop(&mut self) {
            self.clear();
        }
    }

    impl BarScratch {
        /// Empties every vector, dropping what `pResource` holds, and keeps the
        /// capacity.
        pub(super) fn clear(&mut self) {
            for b in &mut self.buffers {
                // SAFETY: each entry was made with `ManuallyDrop::new(Some(clone))` once.
                unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
            }
            self.buffers.clear();
            self.globals.clear();
            self.kept.clear();
            self.seen.clear();
            self.uavs.clear();
            self.groups.clear();
        }
    }

    thread_local! {
        static SCRATCH: std::cell::RefCell<BarScratch> = std::cell::RefCell::new(BarScratch::default());
    }

    /// The scratch of this thread, empty: it is taken out of the thread-local
    /// and put back, emptied, when it goes, so a panic in the caller holds
    /// nothing.
    pub(super) struct Guard {
        scratch: BarScratch,
    }

    impl std::ops::Deref for Guard {
        type Target = BarScratch;
        fn deref(&self) -> &BarScratch {
            &self.scratch
        }
    }

    impl std::ops::DerefMut for Guard {
        fn deref_mut(&mut self) -> &mut BarScratch {
            &mut self.scratch
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            self.scratch.clear();
            let scratch = std::mem::take(&mut self.scratch);
            let _ = SCRATCH.try_with(|cell| {
                if let Ok(mut cell) = cell.try_borrow_mut() {
                    *cell = scratch;
                }
            });
        }
    }

    /// The thread's scratch, empty.
    pub(super) fn take() -> Guard {
        Guard { scratch: SCRATCH.with(|cell| cell.replace(BarScratch::default())) }
    }
}

/// Replays compact narrowed enhanced barriers on `this`.
#[cfg(windows)]
pub(crate) fn replay_narrow_barrier_groups(this: This, count: usize, items: *const CompactBarrier) {
    if count == 0 || items.is_null() {
        with_state(this, |_, state| state.synced());
        return;
    }
    // SAFETY: caller passes `count` valid `CompactBarrier` records from the thin tape or stack.
    let slice = unsafe { std::slice::from_raw_parts(items, count) };
    let mut pending = slice;
    while let Some(index) = pending.iter().position(|barrier| matches!(barrier.kind, 6 | 9 | LOGICAL_DEPTH_SHADER_READ)) {
        let (before, tail) = pending.split_at(index);
        if !before.is_empty() {
            replay_narrow_barrier_slice(this, before);
        }
        let (depth, after) = tail.split_first().expect("found a depth transition");
        if depth.kind == LOGICAL_DEPTH_SHADER_READ {
            replay_logical_depth_shader_read(this, depth.resource);
        } else {
            replay_depth_discard(this, *depth);
        }
        pending = after;
    }
    if !pending.is_empty() {
        replay_narrow_barrier_slice(this, pending);
    }
}

#[cfg(windows)]
fn replay_logical_depth_shader_read(this: This, resource: This) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    let Some(list) = recording_list(this) else { return };
    if list.is_native_compute() || !crate::resource::private_logical_d16(resource) {
        crate::host::fail(format_args!("logical D16 transition requires a Direct list and an opaque depth allocation"));
    }
    let texture = crate::resource::host_copy(resource).filter(|copy| !copy.mapped && copy.aliased_rt.is_none())
        .unwrap_or_else(|| crate::host::fail(format_args!("logical D16 transition lost its native texture")));
    let sync = |_: &crate::host::HostList, state: &mut crate::draw::State| state.synced();
    with_state_on(Some(list), this, std::any::type_name_of_val(&sync), sync);
    list.flush_mapped_depth();
    list.flush_indirect();
    list.leave_mesh();
    ensure_texture_state(list, texture, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
}

#[cfg(windows)]
fn replay_depth_discard(this: This, barrier: CompactBarrier) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(list) = recording_list(this) else { return };
    let sync = |_: &crate::host::HostList, state: &mut crate::draw::State| state.synced();
    with_state_on(Some(list), this, std::any::type_name_of_val(&sync), sync);
    if list.is_native_compute() {
        crate::host::fail(format_args!("depth DISCARD requires a Direct list"));
    }
    let resource = barrier.resource;
    let physical = barrier.kind == 6;
    let activation = if physical {
        Some(crate::resource::htile_discard(resource)
            .unwrap_or_else(|| crate::host::fail(format_args!("physical depth DISCARD lost its backing"))))
    } else {
        if !crate::resource::private_depth(resource) {
            crate::host::fail(format_args!("logical depth DISCARD lost its private backing"));
        }
        None
    };
    let texture = crate::resource::host_copy(resource)
        .unwrap_or_else(|| crate::host::fail(format_args!("depth DISCARD lost its native DSV")));
    list.flush_mapped_depth();
    list.flush_indirect();
    list.leave_mesh();
    if let Some(activation) = &activation {
        list.invalidate_physical_depth_producer(&activation.metadata);
    }
    ensure_state(list, resource, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("DepthStencilDiscard resource={:#x} serial={}", resource as usize, texture.serial));
    // SAFETY: the live Direct list names the entire depth/stencil texture in
    // DEPTH_WRITE. Both planes have undefined contents after activation.
    unsafe { list.list.DiscardResource(&texture.texture, None) };
    if let Some(activation) = activation {
        let spans = crate::resource::htile_active_spans(resource)
            .unwrap_or_else(|| crate::host::fail(format_args!("physical depth DISCARD lost its tile footprint")));
        let host = crate::host::host().unwrap_or_else(|| crate::host::fail(format_args!("physical depth DISCARD has no host")));
        let planes = crate::resource::mapped_texture_planes(resource)
            .unwrap_or_else(|| crate::host::fail(format_args!("physical depth DISCARD has no sample planes")));
        if activation.float_depth {
            crate::gpudetile::expand_discarded_float_depth(list, host, &planes[0], &texture.texture)
                .unwrap_or_else(|error| crate::host::fail(format_args!("physical depth DISCARD sample expansion: {error}")));
        }
        crate::gpudetile::discard_depth_stencil_metadata(list, host, activation.metadata.clone(), spans, activation.precision, activation.stencil)
            .unwrap_or_else(|error| crate::host::fail(format_args!("physical depth DISCARD metadata: {error}")));
        // The physical representation keeps the sample bits after activation.
        // Import those bytes before admitting its native SRVs. D16S8
        // publishes the original depth bits through a separate SRV.
        let d16s8 = crate::resource::d16s8_htile(resource);
        let selected = u32::from(!d16s8) | u32::from(activation.stencil) << 1;
        ensure_state(list, resource, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
        crate::host::depth_twin::seed_mapped_dsv(list, host, planes, &texture.texture, 0, &(0..1), selected)
            .unwrap_or_else(|error| crate::host::fail(format_args!("physical depth DISCARD native publication: {error}")));
        let published = std::array::from_fn(|plane| (selected & (1 << plane) != 0).then(|| planes[plane].source.clone()));
        if d16s8 {
            list.publish_physical_d16_srv(host, resource, &planes[0], activation.metadata.clone(), None)
                .unwrap_or_else(|error| crate::host::fail(format_args!("physical D16 depth DISCARD publication: {error}")));
        }
        list.note_depth_producer(texture, activation.metadata, published, crate::host::HtileEvidence::Verified);
        tracing::debug!(address = format_args!("{:#x}", crate::resource::gpu_address(resource)), precision = ?activation.precision,
            float_depth = activation.float_depth, stencil = activation.stencil, native_planes = selected,
            "recorded physical HTile activation with discarded samples");
    }
    let read = D3D12_RESOURCE_STATE_DEPTH_READ;
    let shader = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    let state = match barrier.access_after { 0x40 => read, 0x80 => shader, 0xc0 => read | shader, _ => D3D12_RESOURCE_STATE_DEPTH_WRITE };
    ensure_state(list, resource, state.0 as u32);
}

#[cfg(windows)]
fn initial_physical_depth(b: &CompactBarrier) -> bool {
    b.kind == 5 && b.sync_before == 0 && b.access_before == 0x8000_0000 && b.access_after == 0x20
}

#[cfg(windows)]
fn replay_narrow_barrier_slice(this: This, slice: &[CompactBarrier]) {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    let exact = slice.iter().all(|barrier| barrier.kind >= 3);
    let physical_depth = slice.iter().any(|barrier| matches!(barrier.kind, 5 | 7 | 8));
    // The exact native scopes never access an unrelated mapped DSV.
    let list = if exact { recording_list(this) } else { host_list(this) };
    let Some(list) = list else { return };
    let sync = |_: &crate::host::HostList, state: &mut crate::draw::State| state.synced();
    with_state_on(Some(list), this, std::any::type_name_of_val(&sync), sync);
    let enhanced = crate::host::host().is_some_and(crate::host::place::enhanced_barriers);
    if (exact || physical_depth) && !(enhanced && list.list7().is_some()) {
        crate::host::fail(format_args!("Barrier: native buffer and global scopes require Enhanced Barriers"));
    }
    let mut g = bar_scratch::take();
    let mut depth_layouts = Vec::new();
    let mut missing_scope = None;
    for &b in slice {
        match b.kind {
            0 => {
                if enhanced {
                    g.globals.push(D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC(b.sync_before as i32),
                        SyncAfter: D3D12_BARRIER_SYNC(b.sync_after as i32),
                        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                    });
                } else {
                    missing_scope = Some(b);
                }
            }
            1 => {
                if crate::resource::is_aliased(b.resource) {
                    if enhanced {
                        let sb = D3D12_BARRIER_SYNC(b.sync_before as i32);
                        let sa = D3D12_BARRIER_SYNC(b.sync_after as i32);
                        if !g.globals.iter().any(|b| b.SyncBefore == sb && b.SyncAfter == sa) {
                            g.globals.push(D3D12_GLOBAL_BARRIER {
                                SyncBefore: sb,
                                SyncAfter: sa,
                                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                            });
                        }
                    } else {
                        missing_scope = Some(b);
                    }
                    continue;
                }
                let target = crate::resource::twin_resource(b.resource)
                    .or_else(|| crate::resource::host_resource(b.resource));
                if let Some(tex) = target {
                    let raw = tex.as_raw().cast_const().cast();
                    if !g.uavs.iter().any(|h| h.first == raw) {
                        list.keep(tex);
                        g.uavs.push(Barrier {
                            kind: 2,
                            flags: 0,
                            first: raw,
                            second: 0,
                            last: 0,
                        });
                    }
                } else {
                    missing_scope = Some(b);
                }
            }
            2 => {
                let Some((data, size)) = crate::resource::buffer_bytes(b.resource) else {
                    missing_scope = Some(b);
                    continue;
                };
                // The shadow tables' read locks are held here: only a clone of a
                // resource (an AddRef) is taken, never a host list's lock.
                crate::shadow::for_each_overlapping(data as u64, size, |shadow| {
                    let raw = shadow.buffer.as_raw();
                    if !g.kept.iter().any(|r| r.as_raw() == raw) {
                        g.kept.push(shadow.buffer.clone());
                    }
                });
                if g.kept.is_empty() && physical_depth && enhanced
                    && let Some(shadow) = crate::shadow::find(data as u64, size)
                    && shadow.left(data as u64) >= size
                {
                    // This buffer has no allocated Shadow yet. Select the
                    // same representation its next view will use so this
                    // scope can stay resource-local in the mixed batch.
                    g.kept.push(shadow.buffer.clone());
                }
                if g.kept.is_empty() {
                    missing_scope = Some(b);
                } else {
                    let bar_scratch::BarScratch { kept, buffers, seen, uavs, .. } = &mut *g;
                    for res in kept.drain(..) {
                        let raw = res.as_raw().cast_const().cast();
                        list.keep(&res);
                        if enhanced {
                            let key = (raw, b.sync_before, b.sync_after);
                            if !seen.contains(&key) {
                                seen.push(key);
                                buffers.push(D3D12_BUFFER_BARRIER {
                                    SyncBefore: D3D12_BARRIER_SYNC(b.sync_before as i32),
                                    SyncAfter: D3D12_BARRIER_SYNC(b.sync_after as i32),
                                    AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                                    pResource: std::mem::ManuallyDrop::new(Some(res)),
                                    Offset: 0,
                                    Size: u64::MAX,
                                });
                            }
                        } else if !uavs.iter().any(|h| h.first == raw) {
                            uavs.push(Barrier {
                                kind: 2,
                                flags: 0,
                                first: raw,
                                second: 0,
                                last: 0,
                            });
                        }
                    }
                }
            }
            3 if enhanced => {
                let (region, bytes) = crate::resource::native_gpu_buffer(b.resource)
                    .expect("a packed native barrier retains its guest buffer");
                let buffer = region.buffer().expect("packed native barrier GPU buffer");
                list.keep(buffer);
                list.defer_native_order(crate::gpu_va::GpuRead { target: region.clone(), offset: 0, bytes });
                let scope = |sync, access| NativeBufferScope::from_guest(sync, access).expect("packed native buffer scope").native();
                let (sync_before, access_before) = scope(b.sync_before, b.access_before);
                let (sync_after, access_after) = scope(b.sync_after, b.access_after);
                g.buffers.push(D3D12_BUFFER_BARRIER {
                    SyncBefore: sync_before,
                    SyncAfter: sync_after,
                    AccessBefore: access_before,
                    AccessAfter: access_after,
                    pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())),
                    Offset: 0,
                    Size: u64::MAX,
                });
            }
            4 if enhanced => {
                let scope = |sync, access| NativeBufferScope::from_guest(sync, access).expect("packed native global scope").native();
                let (sync_before, access_before) = scope(b.sync_before, b.access_before);
                let (sync_after, access_after) = scope(b.sync_after, b.access_after);
                g.globals.push(D3D12_GLOBAL_BARRIER {
                    SyncBefore: sync_before,
                    SyncAfter: sync_after,
                    AccessBefore: access_before,
                    AccessAfter: access_after,
                });
            }
            5 | 7 | 8 if enhanced => {
                if list.is_native_compute() {
                    crate::host::fail(format_args!("physical depth layout transition requires a Direct list"));
                }
                let range = crate::resource::physical_htile_backing(b.resource)
                    .unwrap_or_else(|| crate::host::fail(format_args!("physical depth layout transition lost its backing")));
                #[cfg(feature = "diagnostics")]
                tracing::debug!(address = format_args!("{:#x}", crate::resource::gpu_address(b.resource)),
                    list = ?list.list, sync_before = b.sync_before, sync_after = b.sync_after,
                    access_before = b.access_before, access_after = b.access_after,
                    "recorded physical HTile barrier");
                let buffer = range.target.buffer().expect("private texture backing is a buffer");
                if b.sync_after == 0 {
                    list.flush_mapped_depth();
                    // This cache-ordering barrier has no DISCARD flag or
                    // memory writes. The ledger still checks any intervening
                    // alias writes and the backing generation on reuse.
                }
                let scope = |sync, access| {
                    let access = match access {
                        0x8000_0000 => D3D12_BARRIER_ACCESS_NO_ACCESS,
                        0x80 => D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        // DSV access belongs to the native texture. The raw
                        // backing retains the guest's stage ordering.
                        _ => D3D12_BARRIER_ACCESS_COMMON,
                    };
                    (D3D12_BARRIER_SYNC(sync as i32), access)
                };
                let (sync_before, access_before) = scope(b.sync_before, b.access_before);
                let (sync_after, access_after) = scope(b.sync_after, b.access_after);
                let combined = D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
                let state = match b.access_after {
                    0x8000_0000 => D3D12_RESOURCE_STATE_COMMON,
                    0x40 => D3D12_RESOURCE_STATE_DEPTH_READ,
                    0xc0 => combined,
                    // For a plane-only SRV transition the other plane can
                    // still be bound read-only as a DSV.
                    0x80 if b.kind == 5 && b.access_before == 0xc0 => combined,
                    0x80 => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    0x800 => D3D12_RESOURCE_STATE_COPY_SOURCE,
                    _ => D3D12_RESOURCE_STATE_DEPTH_WRITE,
                };
                // UNDEFINED describes the guest DSV. The physical buffer
                // keeps its previous access across this logical transition.
                // The HTile dispatch orders its actual UAV access with its
                // resource-specific buffer barriers and the Ledger lease.
                if !initial_physical_depth(&b) {
                    list.keep(buffer);
                    g.buffers.push(D3D12_BUFFER_BARRIER {
                        SyncBefore: sync_before,
                        SyncAfter: sync_after,
                        AccessBefore: access_before,
                        AccessAfter: access_after,
                        pResource: std::mem::ManuallyDrop::new(Some(buffer.clone())),
                        Offset: 0,
                        Size: u64::MAX,
                    });
                }
                list.defer_private_backing_barrier(range);
                let plane = (b.kind >= 7).then(|| b.kind - 7);
                depth_layouts.push((b.resource, plane, state));
            }
            _ => missing_scope = Some(b),
        }
        if missing_scope.is_some() {
            break;
        }
    }
    if let Some(b) = missing_scope {
        if physical_depth {
            let (address, bytes) = if b.resource.is_null() {
                (0, None)
            } else {
                (crate::resource::gpu_address(b.resource),
                    crate::resource::buffer_bytes(b.resource).map(|(_, size)| size))
            };
            crate::host::fail(format_args!(
                "Barrier: unresolved mixed physical depth scope, kind={} resource={:?} address={address:#x} bytes={bytes:?} sync={:#x}->{:#x}",
                b.kind, b.resource, b.sync_before, b.sync_after,
            ));
        }
        crate::host::place::NARROW_STATS[3].fetch_add(1, Relaxed);
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        return;
    }
    let mut emitted_enhanced = false;
    if (!g.globals.is_empty() || !g.buffers.is_empty())
        && let Some(list7) = list.list7()
    {
        let g = &mut *g;
        g.groups.clear();
        if exact {
            let (mut buffer, mut global) = (0, 0);
            for group in slice.chunk_by(|a, b| a.group == b.group) {
                let (kind, count, barriers) = if matches!(group[0].kind, 3 | 5 | 7 | 8) {
                    let count = group.iter().filter(|b| !initial_physical_depth(b)).count();
                    let barriers = D3D12_BARRIER_GROUP_0 { pBufferBarriers: g.buffers[buffer..].as_ptr() };
                    buffer += count;
                    (D3D12_BARRIER_TYPE_BUFFER, count, barriers)
                } else {
                    let barriers = D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g.globals[global..].as_ptr() };
                    global += group.len();
                    (D3D12_BARRIER_TYPE_GLOBAL, group.len(), barriers)
                };
                if count != 0 {
                    g.groups.push(D3D12_BARRIER_GROUP { Type: kind, NumBarriers: count as u32, Anonymous: barriers });
                }
            }
        } else if !g.globals.is_empty() {
            g.groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: g.globals.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: g.globals.as_ptr(),
                },
            });
        }
        if !exact && !g.buffers.is_empty() {
            g.groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: g.buffers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: g.buffers.as_ptr(),
                },
            });
        }
        if !g.groups.is_empty() {
            // SAFETY: open list; buffer resources are kept on `list` and in `buffers`.
            unsafe { list7.Barrier(&g.groups) };
            emitted_enhanced = true;
        }
    }
    for (resource, plane, state) in depth_layouts {
        if let Some(plane) = plane {
            list.transition_physical_depth_plane(resource, plane, state.0 as u32);
        } else {
            ensure_state(list, resource, state.0 as u32);
        }
    }
    if !emitted_enhanced && (!g.globals.is_empty() || !g.buffers.is_empty()) {
        crate::host::place::NARROW_STATS[3].fetch_add(1, Relaxed);
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        return;
    }
    if !g.uavs.is_empty() {
        // SAFETY: same layout as `D3D12_RESOURCE_BARRIER`; resources kept alive on `list`.
        let host = unsafe {
            std::slice::from_raw_parts(g.uavs.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), g.uavs.len())
        };
        // SAFETY: open list and live resources.
        unsafe { list.list.ResourceBarrier(host) };
    }
    crate::host::place::NARROW_STATS[2].fetch_add(1, Relaxed);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    // The groups are read only where what they say is used: in diagnostics
    // builds, or with `XORCIST_GROUP_WAITS` set. Else every call waits, as
    // before, and nothing of them is looked at.
    #[cfg(windows)]
    let writes = if cfg!(feature = "diagnostics") || group_waits_set() != 0 {
        // SAFETY: the title's groups, for this call.
        unsafe { group_writes(groups, count) }
    } else {
        GroupWrites::Ended
    };
    // Diagnostics: counted by what they say, and left out under
    // `XORCIST_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        use crate::copystat::C;
        crate::copystat::add(C::WaitsForGroups, 1);
        crate::copystat::add(
            match writes {
                GroupWrites::Ended => C::GroupsEndWrites,
                GroupWrites::Begun => C::GroupsBeginWrites,
                GroupWrites::Other => C::GroupsOther,
            },
            1,
        );
        // SAFETY: as above.
        unsafe { group_barriers(groups, count, crate::copystat::group_barrier) };
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0 {
        let narrow = crate::host::place::narrow_groups();
        let enhanced = crate::host::host().is_some_and(crate::host::place::enhanced_barriers);
        if narrow || enhanced {
            if !groups.is_null() {
                match pack_barrier_groups(count, groups, narrow, exact_global_compute_supported(this, enhanced)) {
                    PackedGroups::Skip => {
                        with_state(this, |_, state| state.synced());
                        crate::host::place::NARROW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    PackedGroups::Narrow(items) => {
                        replay_narrow_barrier_groups(this, items.len(), items.as_ptr());
                        return;
                    }
                    PackedGroups::Global if narrow => {
                        crate::host::place::NARROW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    PackedGroups::Global => {}
                    PackedGroups::Invalid(reason) => crate::host::fail(format_args!("Barrier: {reason}")),
                    PackedGroups::PhysicalHtile(barrier) => {
                        #[cfg(feature = "diagnostics")]
                        if let Some(list) = host_list_held(this) {
                            list.report_recorded_depth_authorities(barrier.resource);
                        }
                        refuse_physical_htile_barrier(barrier);
                    }
                }
            } else if narrow {
                crate::host::place::NARROW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            with_state(this, |_, state| state.synced());
            if !crate::host::place::narrow_groups() && !group_waits(writes) {
                return;
            }
            title_wait(this, true);
            if wait_needed(this) && !wait_shared(list) {
                // SAFETY: the same layout; no resource named.
                let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                // SAFETY: an open list.
                unsafe { crate::barstat::rb(&list.list, &[barrier]) };
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

#[cfg(windows)]
fn refuse_physical_htile_barrier(b: TitleTextureBarrier) -> ! {
    crate::resource::report_physical_htile(b.resource);
    crate::host::fail(format_args!(
        "Barrier texture transition requires physical HTile semantics: address={:#x} layout={:#x}->{:#x} sync={:#x}->{:#x} access={:#x}->{:#x} subresources={:?} flags={:#x}",
        crate::resource::gpu_address(b.resource), b.layout_before, b.layout_after,
        b.sync_before, b.sync_after, b.access_before, b.access_after, b.subresources, b.flags,
    ));
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `XORCIST_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("XORCIST_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host() else {
            return;
        };
        let Some(fresh) = fresh_list(list.kind) else {
            return;
        };
        current.close();
        if let Some(done) = list.replace_host(Some(fresh)) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done, continuation: None });
        }
        if automatic_kickoffs(list) && let Some(open) = list.open.upgrade() {
            publish_open(list, &open, false, false);
            return;
        }
        if let Some(host) = list.host() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 55] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (11, clear_state as *const ()),               // 0x58
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, state::compute_signature as *const ()), // 0x108
    (34, state::graphics_signature as *const ()), // 0x110
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (53, clear_uav_uint as *const ()),            // 0x1a8
    (54, clear_uav_float as *const ()),           // 0x1b0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, depth_force_z_order_x as *const ()),     // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, shading_rate as *const ()),             // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 11] = [
    (93, kickoff_x as *const ()), // Gen9 0x2f8
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (97, set_resource_compression_state_x as *const ()), // 0x308
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later. First inferred from the title's call shapes, now as
/// the console's `ID3D12GraphicsCommandList8` has it
/// (the test `newer_list_slots_are_where_the_console_puts_them` names each one
/// we fill): ExecuteIndirect 0x1e8, bottom-of-pipe writes 0x238/0x240,
/// waits 0x248/0x250, depth bounds 0x230, `RSSetShadingRate` 0x3f0
/// (`RSSetShadingRateX` 0x400), syncs 0x418/0x420, ResetX
/// 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `Barrier(group count, groups)`, with 16-byte groups `(type, count,
/// barriers)` and 40-byte buffer barriers (title+0x95e0 builds them).
/// 0x470: `OMSetSampleMaskX(quad sample mask)`, from the title's state
/// flush. 0x4a0: `AllocateFromCommandAllocatorX`.
const NEWER_METHODS: [(usize, *const ()); 7] = [
    (128, shading_rate_x as *const ()), // 0x400
    (131, sync_gen9 as *const ()), // 0x418: SyncTopOfPipeX
    (132, sync_gen9 as *const ()), // 0x420: SyncBottomOfPipeX
    (140, barrier_x as *const ()), // 0x460: ResourceBarrierX with shared flags and output.
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
const _: () = assert!(object::slots(&LIST_FUNCTIONS) >= object::console_slots::LIST);
const _: () = assert!(object::slots(&NEWER_LIST_FUNCTIONS) >= object::console_slots::LIST);
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));
#[cfg(windows)]
const _: () = assert!(object::slots(&THIN_FUNCTIONS) >= object::console_slots::LIST);
#[cfg(windows)]
const _: () = assert!(object::slots(&NEWER_THIN_FUNCTIONS) >= object::console_slots::LIST);

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    #[ignore = "requires native Direct execution of an empty recorded list"]
    fn empty_guest_lists_defer_native_backing_and_keep_replayable_versions() -> anyhow::Result<()> {
        use anyhow::Context;
        let host = crate::host::host().context("native Direct adapter")?;
        let mut list = boxed(0, std::ptr::null(), false);
        let guest = (&raw mut *list).cast_const().cast();
        assert!(list.host().is_none());
        assert_eq!(close(guest), S_OK);
        assert!(list.host().is_none());

        let first = submitted_version(guest).context("empty recording materialized on submit")?;
        host.execute_guest_sync(&[guest]);
        host.execute_guest_sync(&[guest]);
        let replay = submitted_version(guest).context("closed recording after two executions")?;
        assert!(std::sync::Arc::ptr_eq(&first.0[0].1.recording, &replay.0[0].1.recording));

        // Reset checks the allocator handle for null and updates the guest state.
        let allocator = std::ptr::dangling();
        assert_eq!(reset(guest, allocator, std::ptr::null()), S_OK);
        assert!(list.host().is_none());
        assert_ne!(list.recording_host().context("recording after reset")?.epoch(), first.0[0].1.host().epoch());
        assert_eq!(close(guest), S_OK);
        assert!(host.log_messages().is_none());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a native Direct list and a checked readback"]
    fn selector_gate_is_a_logical_segment_of_the_native_prefix() -> anyhow::Result<()> {
        use anyhow::Context;
        fn check(host: &crate::host::Host, executing_open: bool, record_tail: bool) -> anyhow::Result<()> {
            let mut list = boxed(0, std::ptr::null(), false);
            let guest = (&raw mut *list).cast_const().cast();
            // The owned Box stands for the title's initial reference. The
            // open queue may add and release its own reference to this list.
            object::add_ref(guest);
            let open = executing_open.then(|| begin_open(guest));
            let prefix = list.recording_host().context("native selector prefix")?;
            let (upload, input) = host.upload_buffer_own(4).context("selector upload")?;
            let (readback, output) = host.shared_buffer(4).context("selector readback")?;
            // SAFETY: the prefix is open and both retained buffers cover the copy.
            unsafe {
                input.cast::<u32>().write(0x9a123456);
                prefix.list.CopyBufferRegion(&readback, 0, &upload, 0, 4);
            }
            prefix.keep(&upload);
            prefix.keep(&readback);
            let before = crate::host::LISTS[0].load(Ordering::Relaxed);
            static BOUNDARY: u64 = 0;
            let wait = ValueWait {
                address: (&raw const BOUNDARY) as u64, comparison: 8, reference: 0,
                mask: u32::MAX, wide: true, prefetch: false,
            };
            let draw = std::sync::Arc::new(MeshContinuation::Refuse("fixture never executes this turn".into()));
            assert!(cut_after(guest, wait, Some(draw.clone())));
            state::stencil_ref(guest, 12);
            state::stencil_ref(guest, 27);
            let null = std::ptr::null();
            execute_indirect(guest, null, 0, null, 0, null, 0);
            assert!(list.host().is_none(), "the logical turn must not allocate a native tail");
            if let Some(open) = &open && !record_tail {
                let (published, closed) = open.take();
                assert!(!closed);
                assert_eq!(published.len(), 2);
                assert!(published[0].1.mesh_continuation().is_none());
                assert!(std::ptr::eq(published[1].1.mesh_continuation().unwrap(), draw.as_ref()));
            }
            if record_tail {
                list.recording_host().context("native command after the selector turn")?;
            }
            assert_eq!(close(guest), S_OK);
            if let Some(open) = &open && record_tail {
                let (published, closed) = open.take_parts();
                assert!(closed);
                assert_eq!(published.len(), 3, "publishing the tail before the issuer polls must preserve the checked turn");
                assert!(published.iter().all(|(_, lists, order)| lists.len() == 1 && order == &[0]));
                assert!(published[0].1[0].mesh_continuation().is_none());
                assert!(std::ptr::eq(published[1].1[0].mesh_continuation().unwrap(), draw.as_ref()));
                assert!(published[2].1[0].mesh_continuation().is_none());
            }
            let parts = detach_parts(&[guest]);
            assert_eq!(parts.len(), 2 + usize::from(record_tail));
            let prefix = &parts[0].1[0];
            let marker = &parts[1].1[0];
            assert!(prefix.mesh_continuation().is_none());
            assert!(std::ptr::eq(marker.mesh_continuation().unwrap(), draw.as_ref()));
            assert!(std::sync::Arc::ptr_eq(&prefix.recording, &marker.recording));
            assert_eq!(parts[1].2.len(), 1);
            if record_tail {
                assert!(parts[2].1[0].mesh_continuation().is_none());
            }
            assert!(crate::host::LISTS[0].load(Ordering::Relaxed) - before <= u64::from(record_tail),
                "only a materialized tail can need a new native list");
            host.execute_sync_internal(prefix.host());
            // SAFETY: the synchronous Direct fence completed the copy.
            assert_eq!(unsafe { output.cast::<u32>().read() }, 0x9a123456);
            let replay = detach_parts(&[guest]);
            assert!(std::sync::Arc::ptr_eq(&prefix.recording, &replay[1].1[0].recording));
            if !record_tail {
                let mut next = boxed(0, std::ptr::null(), false);
                let next_guest = (&raw mut *next).cast_const().cast();
                assert_eq!(close(next_guest), S_OK);
                let combined = detach_parts(&[guest, next_guest]);
                assert_eq!(combined.len(), 3);
                assert_eq!(combined[1].2.len(), 1);
                assert!(combined[2].1[0].mesh_continuation().is_none());
            }
            assert!(host.log_messages().is_none());
            Ok(())
        }

        let host = crate::host::host().context("native Direct adapter")?;
        for executing_open in [false, true] {
            for record_tail in [false, true] {
                check(host, executing_open, record_tail)?;
            }
        }
        Ok(())
    }

    #[test]
    fn wait_value_masks_only_the_loaded_word() {
        let masked = super::ValueWait { address: 0, comparison: 5, reference: 7, mask: 0xf, wide: false, prefetch: false };
        assert!(!masked.holds_for(0xabcd_0007));
        assert!(masked.holds_for(0xabcd_0008));
        let equality = super::ValueWait { comparison: 3, reference: 0x17, ..masked };
        assert!(!equality.holds_for(0x17));
        let wide = super::ValueWait { reference: 0x1234_5678_0000_0017, wide: true, ..equality };
        assert!(!wide.holds_for(0x17));
        assert!(wide.holds_for(0x1234_5678_0000_0017));
    }

    #[test]
    fn texture_copy_recording_uses_only_the_tagged_member() {
        let location = CopyLocation {
            resource: std::ptr::null(),
            kind: 0,
            payload: CopyPayload { subresource: 17 },
        };
        let words = location.words().unwrap();
        assert_eq!(words, [0, 0, 17, 0, 0, 0]);
        assert!(matches!(CopyLocation::from_words(&words).region(), Some(CopyRegion::Subresource(17))));
        assert!(CopyLocation { kind: 2, ..location }.words().is_none());

        let words = [0, 1, 256, (8u64 << 32) | 28, (1u64 << 32) | 4, 256];
        assert_eq!(CopyLocation::from_words(&words).words(), Some(words));
    }

    use super::*;

    /// One call's unordered access barriers fold into one on every
    /// resource after a write, and go when nothing wrote; others stay in
    /// order.
    #[test]
    fn uav_barriers_fold() {
        let on = |r: usize| Barrier { first: r as This, ..UAV_BARRIER };
        let moved = |r: usize| Barrier { kind: 0, first: r as This, ..UAV_BARRIER };
        let kinds = |host: &[Barrier]| host.iter().map(|b| (b.kind, b.first as usize)).collect::<Vec<_>>();

        let mut host = [moved(1), on(2), UAV_BARRIER, moved(3), UAV_BARRIER];
        let (n, all) = fold_uavs(&mut host, true, false);
        assert_eq!((kinds(&host[..n]), all), (vec![(0, 1), (0, 3)], true));

        let mut host = [on(2), moved(1), on(4)];
        let (n, all) = fold_uavs(&mut host, true, false);
        assert_eq!((kinds(&host[..n]), all), (vec![(2, 2), (0, 1), (2, 4)], false));
        let (n, all) = fold_uavs(&mut host, true, true);
        assert_eq!((kinds(&host[..n]), all), (vec![(0, 1)], true));

        let mut host = [on(2), UAV_BARRIER, moved(1)];
        let (n, all) = fold_uavs(&mut host, false, true);
        assert_eq!((kinds(&host[..n]), all), (vec![(0, 1)], false));
    }
    use crate::object::slot;

    /// Every slot a newer list fills sits where
    /// the console's `ID3D12GraphicsCommandList8` puts
    /// the method it answers, named here by that method's name.
    #[test]
    fn newer_list_slots_are_where_the_console_puts_them() {
        let at = |offset: usize| NEWER_LIST_FUNCTIONS.0[offset / 8];
        #[rustfmt::skip]
        let slots = [
            (0x0, list_query as *const (), "QueryInterface"),
            (0x8, object::add_ref as *const (), "AddRef"),
            (0x10, list_release as *const (), "Release"),
            (0x38, object::parent_device as *const (), "GetDevice"),
            (0x40, list_type as *const (), "GetType"),
            (0x48, close as *const (), "Close"),
            (0x50, reset as *const (), "Reset"),
            (0x58, clear_state as *const (), "ClearState"),
            (0x60, state::draw as *const (), "DrawInstanced"),
            (0x68, state::draw_indexed as *const (), "DrawIndexedInstanced"),
            (0x70, state::dispatch as *const (), "Dispatch"),
            (0x78, copy_buffer_region as *const (), "CopyBufferRegion"),
            (0x80, copy_texture_region as *const (), "CopyTextureRegion"),
            (0x88, copy_resource as *const (), "CopyResource"),
            (0x98, resolve as *const (), "ResolveSubresource"),
            (0xa0, state::topology as *const (), "IASetPrimitiveTopology"),
            (0xa8, state::viewports as *const (), "RSSetViewports"),
            (0xb0, state::scissors as *const (), "RSSetScissorRects"),
            (0xb8, state::blend_factor as *const (), "OMSetBlendFactor"),
            (0xc0, state::stencil_ref as *const (), "OMSetStencilRef"),
            (0xc8, set_pipeline as *const (), "SetPipelineState"),
            (0xd0, barrier as *const (), "ResourceBarrier"),
            (0xe0, begin_query as *const (), "BeginQuery"),
            (0xe8, end_query as *const (), "EndQuery"),
            (0xf0, resolve_queries as *const (), "ResolveQueryData"),
            (0x100, state::heaps as *const (), "SetDescriptorHeaps"),
            (0x108, state::compute_signature as *const (), "SetComputeRootSignature"),
            (0x110, state::graphics_signature as *const (), "SetGraphicsRootSignature"),
            (0x118, state::compute_table as *const (), "SetComputeRootDescriptorTable"),
            (0x120, state::graphics_table as *const (), "SetGraphicsRootDescriptorTable"),
            (0x128, state::compute_constant as *const (), "SetComputeRoot32BitConstant"),
            (0x130, state::graphics_constant as *const (), "SetGraphicsRoot32BitConstant"),
            (0x138, state::compute_constants as *const (), "SetComputeRoot32BitConstants"),
            (0x140, state::graphics_constants as *const (), "SetGraphicsRoot32BitConstants"),
            (0x148, state::compute_view as *const (), "SetComputeRootConstantBufferView"),
            (0x150, state::graphics_view as *const (), "SetGraphicsRootConstantBufferView"),
            (0x158, state::compute_view as *const (), "SetComputeRootShaderResourceView"),
            (0x160, state::graphics_view as *const (), "SetGraphicsRootShaderResourceView"),
            (0x168, state::compute_view as *const (), "SetComputeRootUnorderedAccessView"),
            (0x170, state::graphics_view as *const (), "SetGraphicsRootUnorderedAccessView"),
            (0x178, state::index_buffer as *const (), "IASetIndexBuffer"),
            (0x180, state::vertex_buffers as *const (), "IASetVertexBuffers"),
            (0x190, state::targets as *const (), "OMSetRenderTargets"),
            (0x198, clear_dsv as *const (), "ClearDepthStencilView"),
            (0x1a0, clear_rtv as *const (), "ClearRenderTargetView"),
            (0x1a8, clear_uav_uint as *const (), "ClearUnorderedAccessViewUint"),
            (0x1b0, clear_uav_float as *const (), "ClearUnorderedAccessViewFloat"),
            (0x1e8, execute_indirect as *const (), "ExecuteIndirect"),
            (0x1f0, copy_memory as *const (), "CopyMemoryToMemoryX"),
            (0x230, state::depth_bounds as *const (), "OMSetDepthBoundsX"),
            (0x238, write32 as *const (), "Write32BitValueBottomOfPipeX"),
            (0x240, write64 as *const (), "Write64BitValueBottomOfPipeX"),
            (0x248, wait_value as *const (), "Wait32BitValueX"),
            (0x250, wait_value64 as *const (), "Wait64BitValueX"),
            (0x258, depth_force_z_order_x as *const (), "SetPixelShaderDepthForceZOrderX"),
            (0x280, dispatch_x as *const (), "DispatchX"),
            (0x2a8, copy_texture_region_x as *const (), "CopyTextureRegionX"),
            (0x2b0, copy_resource_x as *const (), "CopyResourceX"),
            (0x318, set_resource_compression_state_x as *const (), "SetResourceCompressionStateX"),
            (0x320, state::dispatch_mesh_x as *const (), "DispatchMeshX"),
            (0x328, driver_hint as *const (), "DriverHintX"),
            (0x3f0, shading_rate as *const (), "RSSetShadingRate"),
            (0x408, state::dispatch_mesh as *const (), "DispatchMesh"),
            (0x418, sync_gen9 as *const (), "SyncTopOfPipeX"),
            (0x420, sync_gen9 as *const (), "SyncBottomOfPipeX"),
            (0x458, reset_x as *const (), "ResetX"),
            (0x460, barrier_x as *const (), "ResourceBarrierX"),
            (0x470, sample_mask_x as *const (), "OMSetSampleMaskX"),
            (0x490, barrier_groups as *const (), "Barrier"),
            (0x4a0, allocate_upload as *const (), "AllocateFromCommandAllocatorX"),
        ];
        for (offset, method, name) in slots {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
        // Thin lists record both state changes in order.
        #[cfg(windows)]
        assert_eq!(NEWER_THIN_FUNCTIONS.0[0x3f0 / 8], thin::shading_rate as *const ());
        #[cfg(windows)]
        assert_eq!(NEWER_THIN_FUNCTIONS.0[0x460 / 8], thin::barrier_x as *const ());
        #[cfg(windows)]
        assert_eq!(
            NEWER_THIN_FUNCTIONS.0[0x470 / 8],
            thin::sample_mask as *const ()
        );
    }

    /// A state value is noted the first time it is set, for the first
    /// eight depth-order values.
    #[test]
    fn unapplied_states_are_noted_once_each() {
        let noted = Noted::new();
        let firsts: Vec<bool> = [3, 3, 4, 3, 4].map(|v| noted.first(v)).into();
        assert_eq!(firsts, [true, false, true, false, false]);
        // Eight in all.
        assert_eq!((10..20).filter(|&v| noted.first(v)).count(), 6);
        let list = std::ptr::null();
        depth_force_z_order_x(list, 1);
        depth_force_z_order_x(list, 0);
        shading_rate(list, 0, std::ptr::null());
    }

    #[test]
    fn per_draw_shading_rate_validates_guest_values() {
        for rate in 0..=16 {
            assert_eq!(supported_shading_rate(rate, [0, 0]), matches!(rate, 0 | 1 | 4 | 5));
            assert!(!supported_shading_rate(rate, [1, 0]));
            assert!(!supported_shading_rate(rate, [0, 1]));
        }
        validate_shading_rate(0x5, std::ptr::null());
        validate_shading_rate(0x5, &[0, 0]);
    }

    #[test]
    fn resource_barrier_x_reports_empty_union_through_both_guest_entry_points() {
        let dirty = || BarrierSyncActions {
            flags: u32::MAX,
            control: u32::MAX,
            base_address: u64::MAX,
            size_in_bytes: u64::MAX,
        };
        for record in [barrier_x, thin::barrier_x] {
            for flags in [0, PREVENT_PIPELINE_SYNC] {
                let mut summary = BarrierSummaryActions {
                    bottom: dirty(),
                    top: dirty(),
                    supplemental: u32::MAX,
                };
                record(std::ptr::null(), 0, std::ptr::null(), flags, (&raw mut summary).cast());
                assert_eq!(summary, BarrierSummaryActions::default());
                record(std::ptr::null(), 0, std::ptr::null(), flags, std::ptr::null_mut());
            }
        }
        assert!(validate_barrier_x(&[], PREVENT_PIPELINE_SYNC | 1, std::ptr::null_mut(), 2).is_err());
    }

    #[test]
    fn resource_barrier_x_does_not_accept_unmodeled_semantics() {
        let null = std::ptr::null_mut();
        let global = UAV_BARRIER;
        assert!(validate_barrier_x(&[], 0, null, 2).is_ok());
        assert!(validate_barrier_x(&[global], 0, null, 2).is_ok());
        assert!(validate_barrier_x(&[global], PREVENT_PIPELINE_SYNC, null, 2).is_err());
        for flags in [1, 2, 0x1_0000, u32::MAX] {
            assert!(validate_barrier_x(&[Barrier { flags, ..global }], 0, null, 2).is_err());
            assert!(validate_barrier_x(&[global], flags, null, 2).is_err());
        }
        assert!(validate_barrier_x(&[Barrier { kind: 0, ..global }], 0, null, 0).is_err());
        assert!(validate_barrier_x(&[Barrier { kind: 1, ..global }], 0, null, 0).is_err());
        assert!(validate_barrier_x(&[Barrier { first: std::ptr::dangling(), ..global }], 0, null, 0).is_err());
        assert!(validate_barrier_x(&[global], 0, std::ptr::dangling_mut(), 0).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn resource_barrier_x_orders_native_uav_dispatches() -> anyhow::Result<()> {
        run_resource_barrier_x_uav(false)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires sparse linear UAV and enhanced barriers on a native D3D12 adapter"]
    fn resource_barrier_x_orders_only_its_named_native_uav() -> anyhow::Result<()> {
        run_resource_barrier_x_uav(true)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a native D3D12 adapter with a dedicated colour UAV texture"]
    fn resource_barrier_x_orders_its_named_colour_uav() -> anyhow::Result<()> {
        use anyhow::Context;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        const SHADER: &str = r#"
cbuffer Mode : register(b0) { uint phase; };
RWTexture2D<uint> data : register(u0);
[RootSignature("RootConstants(num32BitConstants=1,b0), DescriptorTable(UAV(u0))")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint2 at = uint2(i, 0);
    if (phase == 0) data[at] = i + 137;
    else data[at] = data[at] ^ 0x5a5a3177;
}
"#;
        let host = crate::host::host().context("dedicated colour UAV hardware")?;
        let _ = host.log_messages();
        let id = crate::hlsl::compile_for("ResourceBarrierX colour UAV", SHADER, "main", "cs_5_1")?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
        };
        let props = [1u32, 0, 0, 0, 0];
        let iid = ID3D12Resource::IID;
        let iid = guid(iid.data1, iid.data2, iid.data3, iid.data4);
        let null = std::ptr::null();
        let mut texture = null;
        assert_eq!(crate::resource::create_committed(null, props.as_ptr().cast(), 0, (&raw const desc).cast(),
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, null.cast(), &iid, &mut texture), S_OK);
        let copy = crate::resource::host_copy(texture).context("committed guest colour UAV")?;
        assert!(copy.aliased_rt.is_none());
        let source = copy.texture.clone();
        let guest = boxed(0, null, false);
        let this: This = std::ptr::from_ref(&*guest).cast();
        let list = host_list_held(this).context("guest Direct recorder")?;
        let readback = host.read_back(256).context("texture readback")?;
        let intermediate = host.read_back(256).context("texture intermediate readback")?;
        // SAFETY: this is the Gen9 entry even when this isolated process has
        // not selected a title's ABI version through device startup.
        let enter: extern "system" fn(This, u32, *const Barrier, u32, *mut std::ffi::c_void) =
            unsafe { std::mem::transmute(NEWER_LIST_FUNCTIONS.0[0x460 / 8]) };
        let transition = |before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| Barrier {
            kind: 0, flags: 0, first: texture,
            second: u64::from(u32::MAX) | (u64::from(before.0 as u32) << 32), last: after.0 as u64,
        };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let to_copy = transition(uav, copy_source);
        let to_uav = transition(copy_source, uav);
        assert!(validate_barrier_x(&[UAV_BARRIER, to_copy], 0, std::ptr::null_mut(), 0).is_ok());
        assert!(validate_barrier_x(&[UAV_BARRIER, to_copy], 0, std::ptr::null_mut(), 2).is_err());
        assert!(validate_barrier_x(&[UAV_BARRIER, to_copy], PREVENT_PIPELINE_SYNC, std::ptr::null_mut(), 0).is_err());
        for invalid in [Barrier { second: to_copy.second & !u64::from(u32::MAX), ..to_copy },
            Barrier { last: to_copy.last | 0x1000_0000, ..to_copy }, Barrier { flags: 2, ..to_copy }]
        {
            assert!(validate_barrier_x(&[UAV_BARRIER, invalid], 0, std::ptr::null_mut(), 0).is_err());
        }
        // SAFETY: the fixture holds all referenced resources and descriptors until Direct completes.
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
            })?;
            host.device.CreateUnorderedAccessView(&source, None::<&ID3D12Resource>, None, heap.GetCPUDescriptorHandleForHeapStart());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &id)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: id.as_ptr().cast(), BytecodeLength: id.len() }, ..Default::default()
            })?;
            // Host dispatches isolate this test to the guest barrier entry.
            list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            ensure_state(list, texture, uav.0 as u32);
            list.list.SetComputeRoot32BitConstant(0, 0, 0);
            list.list.Dispatch(1, 1, 1);
            let calls = list.title_calls();
            for (slot, size) in [(0x418, 0), (0x420, 0xffff_ffff_ff00)] {
                let pipe: extern "system" fn(This, u32, u32, u64, u64) =
                    std::mem::transmute(NEWER_LIST_FUNCTIONS.0[slot / 8]);
                pipe(this, 0, 0, 0, size);
            }
            assert_eq!(list.title_calls(), calls, "empty Gen9 pipeline sync entered Direct recording");
            let owners = std::sync::Arc::strong_count(&copy);
            let named_uav = Barrier::named_uav(texture);
            enter(this, 1, &named_uav, PREVENT_PIPELINE_SYNC, std::ptr::null_mut());
            assert_eq!(std::sync::Arc::strong_count(&copy), owners, "suppressed colour UAV retained a texture");
            enter(this, 2, [Barrier::named_uav(texture), to_copy].as_ptr(), 0, std::ptr::null_mut());
            assert_eq!(std::sync::Arc::strong_count(&copy), owners + 1);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&source), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let destination = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(resource), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_UINT, Width: 64, Height: 1, Depth: 1, RowPitch: 256
                    },
                } },
            };
            list.list.CopyTextureRegion(&destination(intermediate.resource()), 0, 0, 0, &src, None);
            enter(this, 1, &to_uav, 0, std::ptr::null_mut());
            list.list.SetComputeRoot32BitConstant(0, 1, 0);
            list.list.Dispatch(1, 1, 1);
            enter(this, 2, [UAV_BARRIER, to_copy].as_ptr(), 0, std::ptr::null_mut());
            list.list.CopyTextureRegion(&destination(readback.resource()), 0, 0, 0, &src, None);
            list.close();
            drop(source);
            drop(copy);
            crate::resource::resource_release(texture);
            host.execute(&[list]);
            crate::host::settle_for_fence();
            host.device.GetDeviceRemovedReason()?;
            let first = std::slice::from_raw_parts(intermediate.data().cast::<u32>(), 64);
            for (index, &value) in first.iter().enumerate() {
                assert_eq!(value, index as u32 + 137);
            }
            let values = std::slice::from_raw_parts(readback.data().cast::<u32>(), 64);
            for (index, &value) in values.iter().enumerate() {
                assert_eq!(value, (index as u32 + 137) ^ 0x5a5a3177);
            }
        }
        assert_eq!(host.log_messages(), None);
        readback.recycle();
        intermediate.recycle();
        eprintln!("ResourceBarrierX named texture ordered 64 typed UAV read-modify-writes on {:?}; mixed UAV/transition batches verified both outputs", host.adapter_name());
        Ok(())
    }

    #[cfg(windows)]
    fn run_resource_barrier_x_uav(named: bool) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        const SHADER: &str = r#"
cbuffer Mode : register(b0) { uint phase; };
RWByteAddressBuffer data : register(u0);
[RootSignature("RootConstants(num32BitConstants=1, b0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint address = i * 4;
    if (phase == 0) data.Store(address, i + 137);
    else data.Store(address, data.Load(address) ^ 0x5a5a3177);
}
"#;
        let Some(host) = crate::host::host() else {
            ensure!(!named && std::env::var_os("XORCIST_REQUIRE_TEST_BARRIER_X").is_none(), "native adapter required");
            return Ok(());
        };
        if let Some((adapter, _)) = host.adapter_name() {
            eprintln!("ResourceBarrierX hardware adapter {adapter}");
        }
        let id = crate::hlsl::compile_for("ResourceBarrierX fixture", SHADER, "main", "cs_5_1")?;
        let guest = boxed(0, std::ptr::null(), false);
        let this: This = std::ptr::from_ref(&*guest).cast();
        let list = host_list_held(this).context("fixture host list")?;
        const VA: u64 = 0x99_0000_0000;
        const TILE: u64 = crate::pagebuf::TILE;
        let mut guest_buffer = std::ptr::null();
        let mut guest_colour = std::ptr::null();
        let mut reservation = None;
        let mut pool = None;
        let scratch = if named {
            reservation = Some(crate::gpu_va::reserve_gpu_uav_buffer(VA, TILE).context("reserved UAV")?);
            pool = Some(crate::gpu_va::allocate_vram_page_pool(VA + TILE, TILE).context("local UAV tile")?);
            crate::queue::map_native_test_page(VA, VA + TILE);
            let desc = D3D12_RESOURCE_DESC {
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..crate::gpu_va::buffer_desc(TILE)
            };
            let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
            assert_eq!(crate::resource::create_at_address(std::ptr::null(), VA, std::ptr::from_ref(&desc).cast(),
                u32::MAX, std::ptr::null(), &iid, &mut guest_buffer), S_OK);
            let colour = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let props = [1u32, 0, 0, 0, 0];
            assert_eq!(crate::resource::create_committed(std::ptr::null(), props.as_ptr().cast(), 0, (&raw const colour).cast(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, std::ptr::null(), &iid, &mut guest_colour), S_OK);
            reservation.as_ref().unwrap().buffer().unwrap().clone()
        } else {
            host.uav_buffer_now(256).context("fixture UAV")?
        };
        let readback = host.read_back(512).context("fixture readback")?;
        // SAFETY: all native resources and commands are retained until the
        // direct queue signals completion.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &id)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: id.as_ptr().cast(), BytecodeLength: id.len() },
                ..Default::default()
            })?;
            list.list.ResourceBarrier(&[crate::host::transition(&scratch,
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootUnorderedAccessView(1, scratch.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(0, 0, 0);
            list.list.Dispatch(1, 1, 1);
            with_state(this, |_, state| state.wrote());
            let enter: extern "system" fn(This, u32, *const Barrier, u32, *mut std::ffi::c_void) =
                std::mem::transmute(NEWER_LIST_FUNCTIONS.0[0x460 / 8]);
            let directive = Barrier { first: guest_buffer, ..UAV_BARRIER };
            let no_actions = std::ptr::null_mut();
            if named {
                let mixed = [directive, Barrier::named_uav(guest_colour)];
                assert!(validate_barrier_x(&mixed, PREVENT_PIPELINE_SYNC, no_actions, 0).is_ok());
                assert!(validate_barrier_x(&[directive, UAV_BARRIER], PREVENT_PIPELINE_SYNC, no_actions, 0).is_err());
                let per_directive = Barrier { flags: PREVENT_PIPELINE_SYNC, ..directive };
                assert!(validate_barrier_x(&[directive, per_directive], PREVENT_PIPELINE_SYNC, no_actions, 0).is_err());
                assert!(validate_barrier_x(&mixed, PREVENT_PIPELINE_SYNC, std::ptr::dangling_mut(), 0).is_err());

                enter(this, 2, mixed.as_ptr(), PREVENT_PIPELINE_SYNC, no_actions);
                let mut thin = boxed(0, std::ptr::null(), true);
                thin.thin.begin(0, std::ptr::null());
                let thin_this = std::ptr::from_mut(&mut *thin).cast();
                let enter_thin: extern "system" fn(This, u32, *const Barrier, u32, *mut std::ffi::c_void) =
                    std::mem::transmute(NEWER_THIN_FUNCTIONS.0[0x460 / 8]);
                enter_thin(thin_this, 2, mixed.as_ptr(), PREVENT_PIPELINE_SYNC, no_actions);
                assert_eq!(crate::object::add_ref(guest_buffer), 2, "suppressed thin batch retained a resource");
                assert_eq!(crate::resource::resource_release(guest_buffer), 1);
                assert_eq!(crate::resource::resource_release(guest_colour), 0, "suppressed thin batch retained colour");
            }
            // The real dependency is explicit and must still order both dispatches.
            enter(this, 1, &directive, 0, no_actions);
            list.list.SetComputeRoot32BitConstant(0, 1, 0);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(&scratch,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(readback.resource(), 0, &scratch, 0, 256);
            list.close();
            let native: ID3D12CommandList = list.list.cast()?;
            let queue = host.queue();
            queue.ExecuteCommandLists(&[Some(native)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            queue.Signal(&fence, 1)?;
            fence.SetEventOnCompletion(1, event)?;
            let waited = WaitForSingleObject(event, 10_000);
            CloseHandle(event)?;
            assert_eq!(waited, WAIT_OBJECT_0);
            host.device.GetDeviceRemovedReason()?;
            let values = std::slice::from_raw_parts(readback.data().cast::<u32>(), 64);
            for (index, &value) in values.iter().enumerate() {
                assert_eq!(value, (index as u32 + 137) ^ 0x5a5a3177);
            }
        }
        for (enhanced_api, mixed_copy) in [(false, false), (true, false), (true, true)].into_iter().filter(|_| named) {
            let copy_guest = boxed(0, std::ptr::null(), false);
            let copy_this = std::ptr::from_ref(&*copy_guest).cast();
            let copy = host_list_held(copy_this).context("fixture copy list")?;
            let enhanced = copy.list7().context("enhanced copy list")?;
            let (upload, data) = copy.upload(host, 384).context("upload for named buffer transition")?;
            let expected: Vec<u8> = (0..256_u32).map(|byte| (byte * 23 + 31) as u8).collect();
            let replacement = [0x69_u8; 128];
            let peer = if mixed_copy {
                Some((host.uav_buffer_now(256).context("second copy buffer")?, host.read_back(512).context("second readback")?))
            } else {
                None
            };
            let to_source = Barrier::copy_destination_to_source(guest_buffer);
            for subresource in [0, u32::MAX] {
                let directive = Barrier { second: (0x400_u64 << 32) | u64::from(subresource), ..to_source };
                assert!(validate_barrier_x(&[directive], 0, std::ptr::null_mut(), 0).is_ok());
            }
            assert!(validate_barrier_x(&[to_source], PREVENT_PIPELINE_SYNC, std::ptr::null_mut(), 0).is_err());
            let invalid = Barrier { second: (0x400_u64 << 32) | 1, ..to_source };
            assert!(validate_barrier_x(&[to_source, invalid], 0, std::ptr::null_mut(), 0).is_err());
            assert!(validate_barrier_x(&[to_source], 0, std::ptr::null_mut(), 3).is_err());
            let to_destination = Barrier { second: 0x800_u64 << 32, last: 0x400, ..to_source };
            let barrier = |legacy: &Barrier, size| {
                if !enhanced_api {
                    barrier_x(copy_this, 1, legacy, 0, std::ptr::null_mut());
                    return;
                }
                let entry = TitleBufferBarrier {
                    sync_before: 0x200, sync_after: 0x200,
                    access_before: (legacy.second >> 32) as u32, access_after: legacy.last as u32,
                    resource: guest_buffer, offset: 0, size,
                };
                let group = TitleBarrierGroup { kind: 2, num: 1, ptr: (&raw const entry).cast() };
                let global = TitleGlobalBarrier { sync_before: 0x200, sync_after: 0x200,
                    access_before: entry.access_before, access_after: entry.access_after };
                let global_group = TitleBarrierGroup { kind: 0, num: 1, ptr: (&raw const global).cast() };
                let batch = if mixed_copy && size == TILE { [global_group, group] } else { [group, global_group] };
                let count = if mixed_copy { 2 } else { 1 };
                let input = batch.as_ptr().cast();
                let PackedGroups::Narrow(packed) = pack_barrier_groups(count, input, false, false) else {
                    panic!("expected exact copy barriers without diagnostic narrowing");
                };
                assert_eq!(packed.iter().map(|record| (record.kind, record.group)).collect::<Vec<_>>(),
                    batch[..count as usize].iter().enumerate().map(|(index, group)| (if group.kind == 2 { 3 } else { 4 }, index as u32))
                        .collect::<Vec<_>>());
                let invalid = [entry, TitleBufferBarrier { offset: 4, ..entry }];
                let invalid = TitleBarrierGroup { num: 2, ptr: invalid.as_ptr().cast(), ..group };
                assert!(matches!(pack_barrier_groups(1, (&raw const invalid).cast(), false, false), PackedGroups::Invalid(_)));
                assert!(native_buffer_barrier_record(TitleBufferBarrier { size: 4, ..entry }).is_err());
                let unsupported = TitleGlobalBarrier { sync_before: 0x80, sync_after: 0x80, access_before: 0x10, access_after: 0x10 };
                let mixed = [group, TitleBarrierGroup { ptr: (&raw const unsupported).cast(), ..global_group }];
                for narrow in [false, true] {
                    assert!(matches!(pack_barrier_groups(2, mixed.as_ptr().cast(), narrow, false), PackedGroups::Invalid(_)));
                }
                // SAFETY: Gen9 Barrier at 0x490 uses the checked group ABI.
                let enter: extern "system" fn(This, u32, *const u8) =
                    unsafe { std::mem::transmute(NEWER_LIST_FUNCTIONS.0[0x490 / 8]) };
                let emitted = crate::host::place::NARROW_STATS[2].load(std::sync::atomic::Ordering::Relaxed);
                enter(copy_this, count, input);
                assert_eq!(crate::host::place::NARROW_STATS[2].load(std::sync::atomic::Ordering::Relaxed), emitted + 1);
            };
            // SAFETY: all copies are within the retained buffers. The guest
            // transitions are the only dependencies on the reserved buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(expected.as_ptr(), data, expected.len());
                std::ptr::copy_nonoverlapping(replacement.as_ptr(), data.add(expected.len()), replacement.len());
                native_copy_barrier(enhanced, &scratch, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                copy.list.CopyBufferRegion(&scratch, 0, &upload, 0, 256);
                if let Some((peer, _)) = &peer {
                    native_copy_barrier(enhanced, peer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                    copy.list.CopyBufferRegion(peer, 0, &upload, 0, 256);
                }
                barrier(&to_source, u64::MAX);
                copy.list.CopyBufferRegion(readback.resource(), 0, &scratch, 0, 256);
                if let Some((peer, readback)) = &peer {
                    copy.list.CopyBufferRegion(readback.resource(), 0, peer, 0, 256);
                }
                barrier(&to_destination, TILE);
                copy.list.CopyBufferRegion(&scratch, 64, &upload, 256, 128);
                if let Some((peer, _)) = &peer {
                    copy.list.CopyBufferRegion(peer, 64, &upload, 256, 128);
                }
                barrier(&to_source, TILE);
                copy.list.CopyBufferRegion(readback.resource(), 256, &scratch, 0, 256);
                if let Some((peer, readback)) = &peer {
                    copy.list.CopyBufferRegion(readback.resource(), 256, peer, 0, 256);
                    native_copy_barrier(enhanced, peer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                }
                native_copy_barrier(enhanced, &scratch, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                copy.close();
                ensure!(host.log_messages().is_none(), "D3D12 debug layer rejected the native copy recording");
                host.execute(&[copy]);
                let (first, second) = std::slice::from_raw_parts(readback.data(), 512).split_at(256);
                assert_eq!(first, expected);
                assert_eq!(second[..64], expected[..64]);
                assert_eq!(second[64..192], replacement);
                assert_eq!(second[192..], expected[192..]);
                if let Some((_, readback)) = &peer {
                    assert_eq!(std::slice::from_raw_parts(readback.data(), 512), [first, second].concat());
                }
            }
            ensure!(host.log_messages().is_none(), "D3D12 debug layer reported a barrier or access error");
            if let Some((_, readback)) = peer {
                readback.recycle();
            }
            eprintln!("{} ordered both copy access directions through native GPU VA, preserving original and partially updated outputs",
                if mixed_copy { "Mixed Enhanced Barrier" } else if enhanced_api { "Barrier" } else { "ResourceBarrierX" });
        }
        if named {
            crate::resource::resource_release(guest_buffer);
        }
        drop((reservation, pool));
        readback.recycle();
        Ok(())
    }

    /// Only the oldest idle lists, those past the age, are stale (memory
    /// stack by skornuta, skornuta/xorcist-memory-stack 57fb136, GPL-3.0).
    #[cfg(windows)]
    #[test]
    fn only_the_oldest_idle_lists_are_stale() {
        assert_eq!(stale([10, 20, 900, 950].into_iter(), 1000, 100), 2);
        assert_eq!(stale([950u64].into_iter(), 1000, 100), 0);
        assert_eq!(stale(std::iter::empty(), 1000, 100), 0);
        // A clock that reads earlier than a push does not make it stale.
        assert_eq!(stale([2000u64].into_iter(), 1000, 100), 0);
    }

    /// What barrier groups say of unordered access, from the access before
    /// and after of each barrier; groups not understood count as ending one.
    #[test]
    fn barrier_groups_are_read_for_unordered_access() {
        const UNORDERED: u32 = 0x10;
        // Global barriers: sync before, sync after, access before, access after.
        let global = |access: [[u32; 2]; 2]| access.map(|[before, after]| [0u32, 0, before, after]);
        let writes = |kind: u32, barriers: &[[u32; 4]]| {
            let group = Group { kind, count: barriers.len() as u32, barriers: barriers.as_ptr().cast() };
            // SAFETY: one group of that many barriers, alive for the call.
            unsafe { group_writes(std::ptr::from_ref(&group).cast(), 1) }
        };
        assert_eq!(writes(0, &global([[1, 2], [UNORDERED, 2]])), GroupWrites::Ended);
        assert_eq!(writes(0, &global([[1, UNORDERED], [2, 4]])), GroupWrites::Begun);
        assert_eq!(writes(0, &global([[1, 2], [4, 8]])), GroupWrites::Other);
        // A kind unknown, and no groups given.
        assert_eq!(writes(3, &global([[1, 2], [4, 8]])), GroupWrites::Ended);
        // SAFETY: nothing is read.
        assert_eq!(unsafe { group_writes(std::ptr::null(), 2) }, GroupWrites::Ended);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        let next = allocate_upload(list, 32, 0x80);
        assert!(next as usize >= p as usize + 40 && (next as usize).is_multiple_of(0x80));
        // SAFETY: both returned ranges still belong to this recording.
        assert_eq!(unsafe { p.read() }, 0xab);
        assert_eq!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().lock().unwrap().blocks.len(), 1);
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().lock().unwrap().blocks.is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[test]
    fn indirect_single_argument_records_use_their_declared_stride() {
        for (kind, stride) in [(0, 16), (1, 20), (2, 12), (10, 12), (105, 12)] {
            let args = [[kind, 0, 0, 0]];
            assert_eq!(
                indirect_record_bytes(&args, stride, 1),
                Some(u64::from(stride))
            );
            assert_eq!(
                indirect_record_bytes(&args, stride + 4, 3),
                Some(u64::from(stride + 4) * 3)
            );
            assert_eq!(indirect_record_bytes(&args, stride - 4, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride + 1, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride, 0), None);
        }
        assert_eq!(indirect_record_bytes(&[], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[999, 0, 0, 0]], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]; 2], 24, 1), None);
        let large = u32::MAX - 3;
        assert_eq!(
            indirect_record_bytes(&[[2, 0, 0, 0]], large, u32::MAX),
            Some(u64::from(large) * u64::from(u32::MAX))
        );
    }

    #[test]
    fn indirect_argument_and_count_ranges_stay_inside_the_named_buffer() {
        let base = 0x1000;
        // Three padded 16-byte records at an offset of 16.
        assert_eq!(indirect_buffer_address(base, 64, 16, 48), Some(0x1010));
        assert_eq!(indirect_buffer_address(base, 64, 20, 48), None);
        // The last dword of a count buffer is valid; the next is not.
        assert_eq!(indirect_buffer_address(base, 64, 60, 4), Some(0x103c));
        assert_eq!(indirect_buffer_address(base, 64, 64, 4), None);
        assert_eq!(indirect_buffer_address(base, 63, 60, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 1, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 64, 0), Some(0x1040));
        assert_eq!(indirect_buffer_address(base, 64, 68, 0), None);
        assert_eq!(
            indirect_buffer_address(base, u64::MAX, u64::MAX - 3, 4),
            None
        );
        assert_eq!(indirect_buffer_address(u64::MAX - 3, 64, 4, 4), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 7, 64, 4, 4), None);
    }

    #[test]
    fn indirect_method_keeps_both_console_list_slots() {
        let method = execute_indirect as *const ();
        assert_eq!(list_table(false)[59], method);
        assert_eq!(list_table(true)[61], method);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// A back-copied texture written, whose memory the title then reuses
    /// (its ticket goes stale), and written again in the same list: the
    /// second write re-registers the read-back. The old dedup stopped at the
    /// stale entry and dropped it, a missed read-back (the title's ocean
    /// height map read back nothing).
    #[cfg(windows)]
    #[test]
    fn a_rewritten_back_texture_after_reuse_is_read_back() {
        use crate::object::guid;
        use crate::resource::{create_committed, readback_test_descriptions};
        let Some(_) = crate::host::host() else {
            return; // no host GPU here
        };
        // Make 256x256 R32_FLOAT a back-copied kind, deterministically,
        // independent of the environment.
        let _test_kinds = ResetTestKinds(crate::texback::TEST_KINDS.replace(Some(&[(256, 256, 41)])));
        struct ResetTestKinds(Option<&'static [(u64, u32, u32)]>);
        impl Drop for ResetTestKinds {
            fn drop(&mut self) {
                crate::texback::TEST_KINDS.set(self.0);
            }
        }
        let null = std::ptr::null();
        let (heap, desc) = readback_test_descriptions();
        let resource = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut tex = null;
        assert_eq!(
            create_committed(null, &heap, 0, &desc, 0, null.cast(), &resource, &mut tex),
            S_OK
        );
        let (_, at, _) = crate::resource::title_texture(tex).expect("synthetic title texture");
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let new_list = || {
            let mut allocator = null;
            assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
            let mut list = null;
            assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
            (list, allocator)
        };
        let (list, allocator) = new_list();
        let host = host_list(list).expect("a host list");
        host.texture_written(tex);
        assert!(host.back_wanted_fresh(tex), "the write registered a read-back");
        // The title reuses the texture's memory: the ticket goes stale.
        crate::texback::replaced(at);
        assert!(!host.back_wanted_fresh(tex), "the reuse invalidated the read-back");
        // Written again in the same list: the read-back is re-registered, not
        // dropped (the old dedup saw an entry for this texture and stopped).
        host.texture_written(tex);
        assert!(host.back_wanted_fresh(tex), "the second write re-registered the read-back");
        host.close();
        assert_eq!(host.texture_back_count(), 1, "the rewritten texture was read back");
        eprintln!("texture ticket regression exercised on host device");
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(tex), 0);
    }

    /// #4533: a render target of a kind copied back reaches title memory.
    /// Only unordered access was copied back, and the title's water reads a
    /// 256x256 R8_UNORM target on the CPU (128 where the water is calm). A
    /// clear writes the target here, as a draw into it does.
    #[cfg(windows)]
    #[test]
    fn a_cleared_target_of_a_kind_copied_back_reaches_title_memory() {
        use crate::object::guid;
        use crate::resource::{create_committed, target_readback_test_descriptions};
        let Some(device) = crate::host::host() else {
            return; // no host GPU here
        };
        let _test_kinds = ResetTestKinds(crate::texback::TEST_KINDS.replace(Some(&[(256, 256, 61)])));
        struct ResetTestKinds(Option<&'static [(u64, u32, u32)]>);
        impl Drop for ResetTestKinds {
            fn drop(&mut self) {
                crate::texback::TEST_KINDS.set(self.0);
            }
        }
        let null = std::ptr::null();
        let (heap, desc) = target_readback_test_descriptions();
        let resource = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut tex = null;
        assert_eq!(
            create_committed(null, &heap, 0, &desc, 0, null.cast(), &resource, &mut tex),
            S_OK
        );
        let (layout, at, size) = crate::resource::title_texture(tex).expect("synthetic title target");
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let host = host_list(list).expect("a host list");
        let mut descriptor = [0u64; 14];
        let handle = descriptor.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(null, tex, null.cast(), handle);
        clear_rtv(list, handle, &[128.0 / 255.0; 4], 0, null.cast());
        host.close();
        assert_eq!(host.texture_back_count(), 1, "the cleared target was read back");
        device.execute(&[host]);

        let mut texels = vec![0u8; 256 * 256];
        // SAFETY: the texture is alive and its read-back has landed.
        let tiled = unsafe { std::slice::from_raw_parts(at as *const u8, size) };
        layout.detile(tiled, 0, 0, &mut texels, 256, 256 * 256).expect("linear texels");
        assert!(texels.iter().all(|&t| t == 128), "the clear reached title memory");
        eprintln!("render target read-back exercised on host device");
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(tex), 0);
    }

    #[test]
    fn narrow_barrier_classification() {
        // Legacy buffer transitions: read-to-read skipped, write/COMMON kept.
        assert!(!buffer_transition_needs_uav(0x40, 0x80)); // NON_PIXEL_SRV -> PIXEL_SRV
        assert!(!buffer_transition_needs_uav(0x1, 0x200)); // VERTEX_AND_CB -> INDIRECT_ARG
        assert!(buffer_transition_needs_uav(0x8, 0x40)); // UAV -> SRV
        assert!(buffer_transition_needs_uav(0x400, 0x1)); // COPY_DEST -> VERTEX_AND_CB
        assert!(buffer_transition_needs_uav(0, 0x80)); // COMMON -> SRV

        // Console pipeline sync flags: color/depth block flushes, shader partial
        // flushes, idle and L1/L2 flushes kept; pure front-end flushes skipped.
        assert!(sync_flags_need_uav(0));
        assert!(sync_flags_need_uav(0x0002_0000)); // CS partial
        assert!(sync_flags_need_uav(0x0020_0000)); // idle
        assert!(sync_flags_need_uav(0x0000_0800)); // BOP L2 writeback
        assert!(sync_flags_need_uav(0x0000_0004 | 0x0000_0008)); // color/depth block data kept
        assert!(!sync_flags_need_uav(0x4000_0000 | 0x0800_0000)); // PFP/KCache only

        // NO_ACCESS execution barriers (with non-zero syncs) are preserved across all kinds.
        assert!(global_barrier_needs_host(0x80, 0x10, 0x8000_0000, 0x8000_0000));
        assert!(buffer_barrier_needs_host(0x80, 0x800, 0x10, 0x8000_0000));
        assert_eq!(
            classify_texture_barrier(0x40, 0x10, 0x8000_0000, 0x8000_0000),
            TextureBarrierKind::ScopedGlobal
        );
        // SYNC_NONE barriers are skipped.
        assert!(!global_barrier_needs_host(0, 0x10, 0x8000_0000, 0x8000_0000));
        assert!(!buffer_barrier_needs_host(0x80, 0, 0x10, 0x80));
        assert_eq!(classify_texture_barrier(0, 0x10, 0x8, 0x80), TextureBarrierKind::Skip);

        // WAR (read -> write) barriers are preserved; pure read -> read barriers are skipped.
        assert!(global_barrier_needs_host(0x10, 0x40, 0x80, 0x8)); // SRV -> RTV
        assert!(!global_barrier_needs_host(0x10, 0x80, 0x80, 0x80)); // SRV -> SRV
        assert!(buffer_barrier_needs_host(0x10, 0x80, 0x80, 0x10)); // SRV -> UAV
        assert!(!buffer_barrier_needs_host(0x8, 0x10, 0x1, 0x80)); // VB -> SRV

        // Enhanced texture barriers: RTV -> SRV narrows to a deduplicated stage-scoped global
        // barrier (never dropped), pure read -> read is skipped, and UAV -> UAV targets the texture.
        let tex_rt_to_srv = [
            TitleTextureBarrier {
                sync_before: 0x40,   // RENDER_TARGET
                sync_after: 0x10,    // PIXEL_SHADING
                access_before: 0x8,  // RENDER_TARGET
                access_after: 0x80,  // SHADER_RESOURCE
                layout_before: 4,
                layout_after: 5,
                resource: std::ptr::null(),
                subresources: [0; 6],
                flags: 0,
            },
            TitleTextureBarrier {
                sync_before: 0x40,
                sync_after: 0x10,
                access_before: 0x8,
                access_after: 0x80,
                layout_before: 4,
                layout_after: 5,
                resource: std::ptr::null(),
                subresources: [0; 6],
                flags: 0,
            },
        ];
        let group = TitleBarrierGroup {
            kind: 1,
            num: 2,
            ptr: tex_rt_to_srv.as_ptr().cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast(), true, false) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 0);
                assert_eq!(items[0].sync_before, 0x40);
                assert_eq!(items[0].sync_after, 0x10);
            }
            _ => panic!("expected deduplicated scoped global barrier for RTV -> SRV"),
        }

        let tex_read_to_read = TitleTextureBarrier {
            sync_before: 0x10,   // PIXEL_SHADING
            sync_after: 0x200,   // COPY
            access_before: 0x80, // SHADER_RESOURCE
            access_after: 0x800, // COPY_SOURCE
            layout_before: 5,
            layout_after: 6,
            resource: std::ptr::null(),
            subresources: [0; 6],
            flags: 0,
        };
        let group = TitleBarrierGroup {
            kind: 1,
            num: 1,
            ptr: (&raw const tex_read_to_read).cast(),
        };
        assert!(matches!(pack_barrier_groups(1, (&raw const group).cast(), true, false), PackedGroups::Skip));

        let fake_res = 0x1234usize as This;
        let tex_uav_to_uav = TitleTextureBarrier {
            sync_before: 0x80,   // COMPUTE_SHADING
            sync_after: 0x80,    // COMPUTE_SHADING
            access_before: 0x10, // UNORDERED_ACCESS
            access_after: 0x10,  // UNORDERED_ACCESS
            layout_before: 7,
            layout_after: 7,
            resource: fake_res,
            subresources: [0; 6],
            flags: 0,
        };
        let group = TitleBarrierGroup {
            kind: 1,
            num: 1,
            ptr: (&raw const tex_uav_to_uav).cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast(), true, false) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 1);
                assert_eq!(items[0].resource, fake_res);
            }
            _ => panic!("expected targeted texture UAV barrier"),
        }

        // Enhanced buffer UAV -> indirect barrier narrows to one CompactBarrier.
        let buf_uav = TitleBufferBarrier {
            sync_before: 0x80,   // COMPUTE_SHADING
            sync_after: 0x800,   // EXECUTE_INDIRECT
            access_before: 0x10, // UNORDERED_ACCESS
            access_after: 0x200, // INDIRECT_ARGUMENT
            resource: fake_res,
            offset: 0,
            size: u64::MAX,
        };
        let group = TitleBarrierGroup {
            kind: 2,
            num: 1,
            ptr: (&raw const buf_uav).cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast(), true, false) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 2);
                assert_eq!(items[0].sync_before, 0x80);
                assert_eq!(items[0].sync_after, 0x800);
                assert_eq!(items[0].resource, fake_res);
            }
            _ => panic!("expected narrowed buffer barrier"),
        }

        // Split sync flag is stripped; unknown bits fall back to SYNC_ALL (1).
        assert_eq!(safe_sync(0x80 | 0x8000_0000), 0x80);
        assert_eq!(safe_sync(0x0001_0000), 1);
    }

    #[test]
    fn exact_compute_uav_globals_keep_access_scope_in_the_recording() {
        let barrier = TitleGlobalBarrier {
            sync_before: 0x80, sync_after: 0x80,
            access_before: 0x10, access_after: 0x10,
        };
        let group = TitleBarrierGroup { kind: 0, num: 1, ptr: (&raw const barrier).cast() };
        let input = (&raw const group).cast();
        for narrow in [false, true] {
            let PackedGroups::Narrow(items) = pack_barrier_groups(1, input, narrow, true) else {
                panic!("expected an exact Compute UAV global scope");
            };
            assert_eq!(items.len(), 1);
            let record = items[0];
            assert_eq!((record.kind, record.group), (4, 0));
            assert_eq!((record.sync_before, record.sync_after), (0x80, 0x80));
            assert_eq!((record.access_before, record.access_after), (0x10, 0x10));
        }
        assert!(matches!(pack_barrier_groups(1, input, false, false), PackedGroups::Global));
    }

    /// `ClearDepthStencilView` calls whose flags mask to zero after stripping
    /// console-only bits must be ignored instead of passing `ClearFlags = 0`
    /// to D3D12 or transitioning the depth target.
    #[cfg(windows)]
    #[test]
    fn clear_dsv_skips_empty_masked_flags() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
            DXGI_SAMPLE_DESC,
        };
        use windows::core::{GUID, Interface};

        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();

        let null = std::ptr::null();
        let iid = |g: GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let mut allocator = null;
        let mut list = null;
        let mut heap = null;
        let mut texture = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let heap_desc = [3u32, 1, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                heap_desc.as_ptr().cast(),
                &iid(ID3D12DescriptorHeap::IID),
                &mut heap,
            ),
            S_OK
        );
        // Check the legacy clear path for a texture with no guest HTile.
        let tex_desc: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | (1 << 16), 40, 1, 0, 0, 0x80000002, 0];
        let props = [1u32, 0, 0, 0, 0];
        assert_eq!(
            crate::resource::create_committed(
                null,
                props.as_ptr().cast(),
                0,
                tex_desc.as_ptr().cast(),
                0x10,
                null.cast(),
                &iid(ID3D12Resource::IID),
                &mut texture,
            ),
            S_OK
        );

        let handle = crate::descriptor::heap(heap).start;
        crate::descriptor::create_dsv(null, texture, null.cast(), handle);

        let clear =
            slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const Rect)>(list, 0x198);
        clear(list, handle, 0, 0.75, 0, 0, null.cast());
        clear(list, handle, 0x4, 0.9, 0, 0, null.cast());

        let native = host_list(list).unwrap();
        assert_eq!(host.log_messages(), None);
        assert!(
            crate::resource::made_copy(texture).is_none(),
            "empty masked flags should return early before realizing host texture or recording a clear"
        );

        // Depth flag combined with a console bit clears to 0.25; subsequent
        // empty masked clears leave the depth value untouched.
        clear(list, handle, 1 | 0x4, 0.25, 0, 0, null.cast());
        assert!(
            crate::resource::made_copy(texture).is_some(),
            "a non-empty masked depth clear should realize the host texture and record the clear"
        );
        clear(list, handle, 0, 0.75, 0, 0, null.cast());
        clear(list, handle, 0x4, 0.9, 0, 0, null.cast());

        let host_tex = crate::resource::host_resource(texture).unwrap();
        ensure_state(native, texture, COPY_SOURCE);
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: valid readback buffer creation.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // SAFETY: open command list and live host resources.
        let closed = unsafe {
            let footprint_format = if host_tex.GetDesc().Format == DXGI_FORMAT_R32_TYPELESS {
                DXGI_FORMAT_R32_FLOAT
            } else {
                DXGI_FORMAT_D32_FLOAT
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(host_tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: footprint_format,
                            Width: 4,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            native.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            native.list.Close()
        };
        let debug_error = host.log_messages();
        assert!(
            closed.is_ok(),
            "Close failed: {closed:?}; debug: {debug_error:?}"
        );
        assert_eq!(debug_error, None);

        host.execute(&[native]);
        assert_eq!(host.log_messages(), None);

        let mut mapped = std::ptr::null_mut();
        // SAFETY: submission finished; readback buffer holds at least 4 floats.
        let values = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE { Begin: 0, End: 16 }),
                    Some(&mut mapped),
                )
                .unwrap();
            let v = mapped.cast::<[f32; 4]>().read();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            v
        };
        assert_eq!(values, [0.25; 4]);

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [list, allocator, heap, texture] {
            assert_eq!(release(object), 0);
        }
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires native D3D12 depth/stencil planes and DXC"]
    fn depth_uav_clear_preserves_untouched_texels_and_publishes_to_dsv() -> anyhow::Result<()> {
        run_depth_uav_clear(2)
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires native D3D12 depth/stencil planes and DXC"]
    fn committed_private_htile_supports_logical_depth_and_stencil() -> anyhow::Result<()> {
        run_depth_uav_clear(1)
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires native Direct D3D12 and DXC"]
    fn opaque_d16_barrier_preserves_depth_and_rejects_the_placed_contract() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R16_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let host = crate::host::host().context("native Direct adapter")?;
        let _ = host.log_messages();
        let null = std::ptr::null();
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        let (mut allocator, mut guest, mut depth) = (null, null, null);
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut guest), S_OK);
        let props = [1u32, 0, 0, 0, 0];
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 16,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R16_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
        };
        let clear = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_D16_UNORM,
            Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 } } };
        let resource_iid = iid(ID3D12Resource::IID);
        assert_eq!(crate::resource::create_committed(null, props.as_ptr().cast(), 0, (&raw const desc).cast(),
            0x10, (&raw const clear).cast(), &resource_iid, &mut depth), S_OK);
        assert!(crate::resource::private_logical_d16(depth));
        let texture = crate::resource::host_copy(depth).context("original opaque D16")?;
        let released = crate::gpu_va::OrdinarySectionFixture::new(2);
        let mut placed = null;
        assert_eq!(crate::resource::create_at_address(null, released.address(0), (&raw const desc).cast(),
            4, (&raw const clear).cast(), &resource_iid, &mut placed), S_OK);
        assert!(crate::resource::mapped_htile(placed));
        assert!(!crate::resource::private_logical_d16(placed));
        let barrier = TitleTextureBarrier { sync_before: 0x20, sync_after: 0x1000,
            access_before: 0x20, access_after: 0x80, layout_before: 4, layout_after: 6,
            resource: depth, subresources: [u32::MAX, 0, 0, 0, 0, 0], flags: 0 };
        assert!(PhysicalDepthScope::full_write_to_shader_read(barrier));
        assert_eq!(PhysicalDepthScope::barrier_kind(TitleTextureBarrier { resource: placed, ..barrier }), None);

        let views: ID3D12DescriptorHeap;
        // SAFETY: the live device, private texture and descriptors remain
        // live through the guest queue's fence.
        unsafe {
            views = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
            })?;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1, ..Default::default()
                } } };
            host.device.CreateShaderResourceView(&texture.texture, Some(&srv), views.GetCPUDescriptorHandleForHeapStart());
        }
        let guest_depth = depth as usize;
        assert!(external(guest, Box::new(move |list| {
            ensure_state(list, guest_depth as This, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
            let host = crate::host::host().expect("test adapter");
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
            let dsv = host.dsv(&texture.texture, Some(&view));
            let left = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 16, bottom: 16 };
            // SAFETY: the original texture is in DEPTH_WRITE and both clears fit it.
            unsafe {
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 16384.0 / 65535.0, 0, Some(&[left]));
            }
            list.changed_something();
            false
        })));
        let group = TitleBarrierGroup { kind: 1, num: 1, ptr: (&raw const barrier).cast() };
        let groups = (&raw const group).cast();
        let PackedGroups::Narrow(items) = pack_barrier_groups(1, groups, false, false) else { panic!("expected a native D16 transition") };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].kind, LOGICAL_DEPTH_SHADER_READ);
        slot::<extern "system" fn(This, u32, *const u8)>(guest, 0x490)(guest, 1, groups);

        let shader = crate::hlsl::dxc_compile_for("opaque D16 SRV", r#"
Texture2D<float> depth : register(t0);
RWStructuredBuffer<uint> samples : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(2, 1, 1)] void main(uint lane : SV_GroupIndex) {
    samples[lane] = uint(round(depth.Load(int3(lane * 31, 15, 0)) * 65535));
}
"#, "main", "cs_6_0")?;
        let output = host.uav_buffer_now(8).context("depth sample output")?;
        let readback = host.read_back_buffer(8).context("depth sample readback")?;
        let destination = readback.clone();
        // SAFETY: the embedded root belongs to the shader compiled above.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root = host.device.CreateRootSignature(0, &shader)?;
            let pso = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        assert!(external(guest, Box::new(move |list| {
            // The guest Barrier is the only depth transition. This dispatch
            // names its SRV directly and cannot silently repair its state.
            // SAFETY: the retained resources, heap and pipeline are live.
            unsafe {
                let transition = crate::host::transition;
                list.list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.list.SetDescriptorHeaps(&[Some(views.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
                list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
                list.list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&destination, 0, &output, 0, 8);
            }
            list.keep(&output);
            list.keep(&destination);
            list.hold(Box::new((views, root, pso)));
            list.changed_something();
            false
        })));
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(guest, 0x48)(guest), S_OK);
        let (mut queue, mut fence) = (null, null);
        assert_eq!(crate::queue::create(null, [0u32; 4].as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), S_OK);
        assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), S_OK);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &guest);
        assert_eq!(slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue, crate::queue::signal_slot(queue))(queue, fence, 1), S_OK);
        assert_eq!(slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> HRESULT>(fence, 0x48)(fence, 1, std::ptr::null_mut()), S_OK);
        // SAFETY: the fence retired the copy of the two depth samples.
        let samples = unsafe {
            let mut mapped = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped))?;
            let values = mapped.cast::<[u32; 2]>().read();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            values
        };
        assert_eq!(samples, [16384, 65535]);
        for object in [guest, allocator, queue, fence, depth, placed] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        ensure!(host.log_messages().is_none(), "D3D12 reported a depth barrier or lifetime error");
        Ok(())
    }

    #[cfg(windows)]
    fn run_depth_uav_clear(mips: u16) -> anyhow::Result<()> {
        use anyhow::Context;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, DXGI_SAMPLE_DESC,
        };
        use windows::core::Interface;

        let host = crate::host::host().context("native depth clear host")?;
        let _ = host.log_messages();
        let null = std::ptr::null();
        let (mut allocator, mut list, mut dsvs, mut uavs, mut texture) = (null, null, null, null, null);
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let iid = |g: windows::core::GUID| guid(g.data1, g.data2, g.data3, g.data4);
        for (kind, heap) in [(3u32, &mut dsvs), (0, &mut uavs)] {
            let desc = [kind, 2, 0, 0, 0, 0, 0, 0];
            assert_eq!(crate::descriptor::create_heap(null, desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), heap), S_OK);
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 8, Height: 2, DepthOrArraySize: 2, MipLevels: mips,
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let props = [1u32, 0, 0, 0, 0];
        assert_eq!(crate::resource::create_committed(null, props.as_ptr().cast(), 0, (&raw const desc).cast(),
            0x10, null.cast(), &iid(ID3D12Resource::IID), &mut texture), S_OK);
        assert_eq!(crate::resource::private_depth(texture), mips == 1);
        if mips == 1 {
            let address = slot::<extern "system" fn(This) -> u64>(texture, 0x58);
            let map = slot::<extern "system" fn(This, u32, *const std::ffi::c_void, *mut *mut u8) -> HRESULT>(texture, 0x40);
            let mut raw = std::ptr::dangling_mut();
            assert_eq!(address(texture), 0);
            assert_eq!(map(texture, 0, null.cast(), &mut raw), E_INVALIDARG);
            assert!(raw.is_null());
            let discard = [0x1000_0000_0000u64, 0x80_8000_0000, 0x6_ffff_ffff,
                texture as u64, u64::from(u32::MAX), 0, 0, 1];
            let group = [0x1_0000_0001u64, discard.as_ptr() as u64];
            let input = group.as_ptr().cast();
            let PackedGroups::Narrow(items) = pack_barrier_groups(1, input, false, false) else {
                panic!("private depth DISCARD needs a native record");
            };
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].kind, 9);
            slot::<extern "system" fn(This, u32, *const u8)>(list, 0x490)(list, 1, input);
        }
        let mips = u32::from(mips);
        let last = mips - 1;
        let subresources = (2 * mips) as usize;
        use std::sync::atomic::Ordering::Relaxed;
        let before = (crate::resource::PLANES[0].load(Relaxed), crate::resource::TWINS[2].load(Relaxed));
        let dsv = crate::descriptor::heap(dsvs).start;
        for slice in 0..2 {
            for mip in 0..mips {
                let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 },
                    },
                    ..Default::default()
                };
                crate::descriptor::create_dsv(null, texture, (&raw const desc).cast(), dsv);
                slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const Rect)>(list, 0x198)(
                    list, dsv, 3, 0.25, 0x39, 0, null.cast());
            }
        }
        let uav = crate::descriptor::heap(uavs).start;
        let left = Rect { left: 0, top: 0, right: 2, bottom: 1 };
        let right = Rect { left: 2, top: 0, right: 4, bottom: 1 };
        for (format, plane, slice, rect) in [(DXGI_FORMAT_R32_FLOAT, 0, 1, left), (DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1, 0, right)] {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: last, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: plane },
                },
            };
            crate::descriptor::create_uav(null, texture, null, (&raw const desc).cast(), uav);
            if plane == 0 {
                clear_uav_float(list, uav, uav, texture, &[0.75; 4], 1, &rect);
            } else {
                clear_uav_uint(list, uav, uav, texture, &[0xa7; 4], 1, &rect);
            }
        }
        let source = crate::resource::host_resource(texture).context("DSV resource")?;
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2 * subresources];
        let mut bytes = 0;
        // SAFETY: footprints has one entry for every subresource of a live two-plane texture.
        unsafe {
            host.device.GetCopyableFootprints(&source.GetDesc(), 0, footprints.len() as u32, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
        }
        let readback = host.read_back_buffer(bytes).context("depth and stencil readback")?;
        let guest_texture = texture as usize;
        let source = source.clone();
        let destination = readback.clone();
        let copy_footprints = footprints.clone();
        assert!(external(list, Box::new(move |native| {
            ensure_state(native, guest_texture as This, COPY_SOURCE);
            native.keep(&source);
            native.keep(&destination);
            for (plane, footprint) in copy_footprints.iter().enumerate() {
                // SAFETY: both resources outlive the copy and the footprints
                // were queried for this exact source and readback buffer.
                unsafe {
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&source), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: plane as u32 },
                    };
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&destination), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                    };
                    native.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                }
            }
            false
        })));
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        let (mut queue, mut fence) = (null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &iid(ID3D12CommandQueue::IID), &mut queue), S_OK);
        assert_eq!(crate::fence::create(null, 0, 0, &iid(ID3D12Fence::IID), &mut fence), S_OK);
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(queue, crate::queue::signal_slot(queue));
        // These guest descriptor heaps can go away before the clears execute.
        for heap in [dsvs, uavs] {
            slot::<extern "system" fn(This) -> u32>(heap, 0x10)(heap);
        }
        for value in 1..=2 {
            slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
            assert_eq!(signal(queue, fence, value), S_OK);
            assert_eq!(slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> HRESULT>(fence, 0x48)(
                fence, value, std::ptr::null_mut()), S_OK);
            assert_eq!(crate::resource::PLANES[0].load(Relaxed) - before.0, 1, "only the changed depth mip/slice needs a draw");
            assert_eq!(crate::resource::TWINS[2].load(Relaxed) - before.1, 1, "only the stencil clear needs a stencil copy");
            let mut mapped = std::ptr::null_mut();
            // SAFETY: both GPU plane copies have retired.
            unsafe {
                readback.Map(0, None, Some(&mut mapped))?;
                for (index, footprint) in footprints.iter().enumerate() {
                    let width = footprint.Footprint.Width as usize;
                    for y in 0..footprint.Footprint.Height as usize {
                        let row = mapped.cast::<u8>().add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize);
                        if index < subresources {
                            let depth = std::slice::from_raw_parts(row.cast::<f32>(), width);
                            let mut expected = [0.25; 8];
                            if index == subresources - 1 && y == 0 { expected[..2].fill(0.75); }
                            assert_eq!(depth, &expected[..width], "depth subresource {index}, row {y}");
                        } else {
                            let stencil = std::slice::from_raw_parts(row, width);
                            let mut expected = [0x39; 8];
                            if index == subresources + last as usize && y == 0 { expected[2..4].fill(0xa7); }
                            assert_eq!(stencil, &expected[..width], "stencil subresource {index}, row {y}");
                        }
                    }
                }
                readback.Unmap(0, None);
            }
        }
        assert_eq!(host.log_messages(), None);
        let (adapter, _) = host.adapter_name().context("native depth clear adapter")?;
        eprintln!("{adapter}, Thin={}: checked {subresources} subresources per plane across two guest submissions", thin::on());
        for object in [list, allocator, texture, fence, queue] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn native_buffer_clear_rejects_rectangles_outside_the_view() {
        use windows::Win32::Foundation::RECT;
        let valid = RECT { left: 1, top: 0, right: 4, bottom: 1 };
        assert_eq!(buffer_clear_ranges(4, &[valid]), Some(vec![(1, 4)]));
        for invalid in [
            RECT { left: -1, ..valid },
            RECT { right: 5, ..valid },
            RECT { right: 1, ..valid },
            RECT { top: -1, ..valid },
            RECT { bottom: 2, ..valid },
        ] {
            assert!(buffer_clear_ranges(4, &[valid, invalid]).is_none());
        }
    }

    #[test]
    fn clear_state_has_the_same_slot_in_both_layouts() {
        assert_eq!(newer_slot(11), 11);
        for table in [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS] {
            assert_eq!(table.0[0x58 / 8], clear_state as *const ());
        }
        #[cfg(windows)]
        for table in [&THIN_FUNCTIONS, &NEWER_THIN_FUNCTIONS] {
            assert_eq!(table.0[0x58 / 8], thin::clear_state as *const ());
        }
    }
}

#[cfg(all(test, windows))]
mod bar_scratch_tests {
    use super::bar_scratch::{self, BarScratch};
    use windows::Win32::Graphics::Direct3D12::*;

    fn buffer_barrier() -> D3D12_BUFFER_BARRIER {
        D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
            AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            pResource: std::mem::ManuallyDrop::new(None),
            Offset: 0,
            Size: u64::MAX,
        }
    }

    /// The vectors are emptied, their capacity is kept, and a barrier's resource
    /// is dropped once: no leak, no second drop.
    #[test]
    fn the_scratch_is_emptied_and_keeps_its_capacity() {
        let mut s = BarScratch::default();
        s.buffers.push(buffer_barrier());
        s.globals.push(D3D12_GLOBAL_BARRIER::default());
        let cap = s.buffers.capacity();
        s.clear();
        assert!(s.buffers.is_empty() && s.globals.is_empty() && s.kept.is_empty());
        assert_eq!(s.buffers.capacity(), cap);
        s.buffers.push(buffer_barrier());
        s.clear();
        assert!(s.buffers.is_empty());
    }

    /// A panic in the caller leaves the scratch empty and reusable: the guard
    /// drops what the vectors hold on the way out.
    #[test]
    fn a_panic_empties_the_scratch_too() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = bar_scratch::take();
            g.buffers.push(buffer_barrier());
            g.globals.push(D3D12_GLOBAL_BARRIER::default());
            panic!("a barrier that failed");
        }));
        let mut g = bar_scratch::take();
        assert!(g.buffers.is_empty() && g.globals.is_empty() && g.uavs.is_empty());
        g.buffers.push(buffer_barrier());
        g.clear();
    }
}

/// Copies into placed twins of another block-format family (#452): D3D12
/// refuses them as the title records them, and [`twin_plan`] and
/// [`twin_record`] take them through a buffer (or retag the title's buffer).
/// Recorded on the card `XORCIST_ADAPTER` names.
#[cfg(all(test, windows))]
mod twin_family_tests {
    use super::{TwinPlan, twin_plan, twin_record};
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    /// The title's texture (BC3_UNORM_SRGB, 1024x1024, 11 levels) and the
    /// twin it copies levels 2.. into (256x256, BC7_UNORM_SRGB; seen with 7
    /// levels, here all 9 down to 1x1).
    const SOURCE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_BC3_UNORM_SRGB;
    const TWIN_FORMAT: DXGI_FORMAT = DXGI_FORMAT_BC7_UNORM_SRGB;
    const FIRST: u32 = 2;
    const LEVELS: u32 = 9;

    fn device() -> Option<ID3D12Device> {
        let (adapter, name, _) = xorcist_shader::emit::host::hardware_adapter()?;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain hardware device creation.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.ok()?;
        eprintln!("twin family copies on {name}");
        device
    }

    fn texture(device: &ID3D12Device, side: u64, levels: u16, format: DXGI_FORMAT) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: side,
            Height: side as u32,
            DepthOrArraySize: 1,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }
            .unwrap();
        out.unwrap()
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
        out.unwrap()
    }

    fn index(resource: &ID3D12Resource, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        }
    }

    fn footprint(resource: &ID3D12Resource, part: D3D12_PLACED_SUBRESOURCE_FOOTPRINT, format: DXGI_FORMAT) -> D3D12_TEXTURE_COPY_LOCATION {
        let mut part = part;
        part.Footprint.Format = format;
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as in `index`.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: part },
        }
    }

    /// `count` levels from `first` of `of` as a buffer lays them out, and the
    /// bytes in all.
    fn parts(device: &ID3D12Device, of: &ID3D12Resource, first: u32, count: u32) -> (Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, u64) {
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut bytes = 0;
        // SAFETY: plain query; `rows` holds `count` layouts.
        unsafe {
            let desc = of.GetDesc();
            device.GetCopyableFootprints(&desc, first, count, 0, Some(rows.as_mut_ptr()), None, None, Some(&mut bytes));
        }
        (rows, bytes)
    }

    /// Records `record` on a list of its own and closes it: what Close says.
    fn close(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: a fresh allocator and list of our own.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            record(&list);
            list.Close()
        }
    }

    /// The bytes of each 4x4 block row of `part` in `bytes` (row padding left out).
    fn block_rows(bytes: &[u8], part: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> Vec<Vec<u8>> {
        let f = part.Footprint;
        let row = (f.Width.div_ceil(4) * 16) as usize;
        (0..f.Height.div_ceil(4) as usize)
            .map(|r| {
                let start = part.Offset as usize + r * f.RowPitch as usize;
                bytes[start..start + row].to_vec()
            })
            .collect()
    }

    /// What D3D12 does with the title's copy as it is: refused across
    /// families, allowed within one (the rule `twin_plan` follows).
    #[test]
    fn a_copy_between_bc_families_fails_close() {
        let Some(device) = device() else { return };
        let source = texture(&device, 1024, 11, SOURCE_FORMAT);
        let copy = |twin: &ID3D12Resource| {
            close(&device, |list| {
                for level in 0..LEVELS {
                    // SAFETY: live textures; whole subresources of the same size.
                    unsafe { list.CopyTextureRegion(&index(twin, level), 0, 0, 0, &index(&source, level + FIRST), None) };
                }
            })
        };
        let across = copy(&texture(&device, 256, LEVELS as u16, TWIN_FORMAT));
        let within = copy(&texture(&device, 256, LEVELS as u16, SOURCE_FORMAT));
        eprintln!("BC3 -> BC7: {across:?}; BC3 -> BC3: {within:?}");
        assert_eq!(across.map_err(|e| e.code().0 as u32), Err(0x8007_0057), "D3D12 refuses a copy between format families");
        assert!(within.is_ok(), "a copy within one family closes");
    }

    /// Pairs D3D12 copies as they are, which `twin_plan` must leave so: a raw
    /// 16-byte footprint into a BC twin (allowed: one texel per 4x4 block; a
    /// retag to the twin's format would read 1 block where 16 are), and
    /// depth with stencil (two planes) beside a colour format of its size.
    #[test]
    fn twin_plan_keeps_the_title_copy_where_d3d12_allows_it() {
        let Some(device) = device() else { return };
        let raw = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 1 << 16);
        let part = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_TYPELESS, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
            ..Default::default()
        };
        for twin in [DXGI_FORMAT_BC3_UNORM, TWIN_FORMAT] {
            let from = footprint(&raw, part, DXGI_FORMAT_R32G32B32A32_TYPELESS);
            assert!(matches!(twin_plan(&device, twin, &from, None), TwinPlan::Direct), "raw footprint into {twin:?}");
        }
        let colour = texture(&device, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
        // SAFETY: a live texture.
        let mut planar = unsafe { colour.GetDesc() };
        for (a, b) in [(DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM), (DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT)] {
            planar.Format = a;
            assert!(matches!(twin_plan(&device, b, &index(&colour, 0), Some(&planar)), TwinPlan::Direct), "{a:?} into {b:?}");
        }
        // And the pair of #452 is not.
        let bc3 = texture(&device, 64, 1, SOURCE_FORMAT);
        // SAFETY: a live texture.
        let desc = unsafe { bc3.GetDesc() };
        assert!(matches!(twin_plan(&device, TWIN_FORMAT, &index(&bc3, 0), Some(&desc)), TwinPlan::Through { .. }));
    }

    /// The twin copies as `copy_texture_region` records them: every level
    /// (down to 1x1), a box placed elsewhere in a level, and one from the
    /// title's buffer. The list closes, runs, and each twin holds the
    /// source's blocks bit for bit.
    #[test]
    fn twin_copies_across_bc_families_close_and_land_bit_for_bit() {
        let Some(device) = device() else { return };
        let source = texture(&device, 1024, 11, SOURCE_FORMAT);
        // SAFETY: a live texture.
        let source_desc = unsafe { source.GetDesc() };
        let twin = texture(&device, 256, LEVELS as u16, TWIN_FORMAT);
        let boxed = texture(&device, 256, 1, TWIN_FORMAT);
        let retagged = texture(&device, 256, 1, TWIN_FORMAT);
        // Its small levels again, each with a box the size of the level (2 of 2x2, 1 of 1x1).
        let small = texture(&device, 256, LEVELS as u16, TWIN_FORMAT);

        // The source's levels 2.. as the upload buffer lays them out (the
        // twin's levels have the same blocks: 16 bytes each in both formats).
        let (rows, bytes) = parts(&device, &source, FIRST, LEVELS);
        let (twin_rows, twin_bytes) = parts(&device, &twin, 0, LEVELS);
        assert_eq!(twin_bytes, bytes);
        let mut pattern = vec![0u8; bytes as usize];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for byte in &mut pattern {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, bytes);
        let (one, one_bytes) = parts(&device, &boxed, 0, 1);
        // (Footprints in a buffer start at multiples of 512 bytes.)
        let (boxed_at, retagged_at) = (bytes.next_multiple_of(512), bytes.next_multiple_of(512) + one_bytes.next_multiple_of(512));
        let small_at = (retagged_at + one_bytes).next_multiple_of(512);
        let (small_rows, small_bytes) = parts(&device, &small, LEVELS - 2, 2);
        let back_bytes = small_at + small_bytes;
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, back_bytes);
        let back_boxed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: boxed_at, ..one[0] };
        let back_retagged = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: retagged_at, ..one[0] };
        // SAFETY: a CPU-visible buffer of our own, `bytes` long.
        unsafe {
            let mut at = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut at)).unwrap();
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), at.cast::<u8>(), pattern.len());
            upload.Unmap(0, None);
        }
        let barrier = |r: &ID3D12Resource, before, after| crate::host::transition(r, before, after);
        let mut kept = Vec::new();
        let mut plans = Vec::new();
        // SAFETY: live resources of our own; the list runs before any is dropped.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            for (level, from) in rows.iter().enumerate() {
                list.CopyTextureRegion(&index(&source, level as u32 + FIRST), 0, 0, 0, &footprint(&upload, *from, SOURCE_FORMAT), None);
            }
            list.ResourceBarrier(&[barrier(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let mut record = |to: D3D12_TEXTURE_COPY_LOCATION, at: [u32; 3], from: D3D12_TEXTURE_COPY_LOCATION, desc, region: Option<&D3D12_BOX>| {
                let plan = twin_plan(&device, TWIN_FORMAT, &from, desc);
                let middle = match plan {
                    TwinPlan::Through { bytes, .. } => Some(buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, bytes)),
                    _ => None,
                };
                plans.push(match plan {
                    TwinPlan::Direct => "direct",
                    TwinPlan::Retag(_) => "retag",
                    TwinPlan::Through { .. } => "through",
                    TwinPlan::Left => "left",
                });
                twin_record(&list, &mut |b| list.ResourceBarrier(b), &to, at, &from, region.map(std::ptr::from_ref), plan, middle.as_ref());
                kept.extend(middle);
            };
            // Every level of the twin from the source's levels 2.. (whole).
            for level in 0..LEVELS {
                record(index(&twin, level), [0, 0, 0], index(&source, level + FIRST), Some(&source_desc), None);
            }
            // A 32x32 box of the source's level 4 (64x64) at 128,64 of a level of 256x256.
            let region = D3D12_BOX { left: 16, top: 16, front: 0, right: 48, bottom: 48, back: 1 };
            record(index(&boxed, 0), [128, 64, 0], index(&source, 4), Some(&source_desc), Some(&region));
            // From the title's buffer (its footprint in the source's format).
            record(index(&retagged, 0), [0, 0, 0], footprint(&upload, rows[0], SOURCE_FORMAT), None, None);
            // The 2x2 and 1x1 levels with boxes of their size (texture to texture, a box need not cover whole blocks there).
            for (level, side) in [(LEVELS - 2, 2), (LEVELS - 1, 1)] {
                let region = D3D12_BOX { left: 0, top: 0, front: 0, right: side, bottom: side, back: 1 };
                record(index(&small, level), [0, 0, 0], index(&source, level + FIRST), Some(&source_desc), Some(&region));
            }
            for t in [&twin, &boxed, &retagged, &small] {
                list.ResourceBarrier(&[barrier(t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            for (level, to) in twin_rows.iter().enumerate() {
                list.CopyTextureRegion(&footprint(&back, *to, TWIN_FORMAT), 0, 0, 0, &index(&twin, level as u32), None);
            }
            list.CopyTextureRegion(&footprint(&back, back_boxed, TWIN_FORMAT), 0, 0, 0, &index(&boxed, 0), None);
            list.CopyTextureRegion(&footprint(&back, back_retagged, TWIN_FORMAT), 0, 0, 0, &index(&retagged, 0), None);
            let small_back: Vec<_> = small_rows.iter().map(|p| D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: p.Offset + small_at, ..*p }).collect();
            for (i, part) in small_back.iter().enumerate() {
                list.CopyTextureRegion(&footprint(&back, *part, TWIN_FORMAT), 0, 0, 0, &index(&small, LEVELS - 2 + i as u32), None);
            }
            eprintln!("plans: {plans:?}");
            list.Close().expect("the twin copies close");
            assert_eq!(plans[LEVELS as usize + 1], "retag");
            assert!(plans.iter().enumerate().all(|(i, p)| i == LEVELS as usize + 1 || *p == "through"), "{plans:?}");
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 30_000), WAIT_OBJECT_0, "the card did not finish");
            let _ = CloseHandle(event);
            assert!(device.GetDeviceRemovedReason().is_ok());
            let mut at = std::ptr::null_mut();
            back.Map(0, None, Some(&mut at)).unwrap();
            let read = std::slice::from_raw_parts(at.cast::<u8>(), back_bytes as usize).to_vec();
            back.Unmap(0, None);
            // Each level of the twin: the source's level 2 + its index.
            for (level, (twin_part, part)) in twin_rows.iter().zip(&rows).enumerate() {
                assert!(block_rows(&read, twin_part) == block_rows(&pattern, part), "twin level {level} differs");
            }
            // The box: the source's level 4 blocks 4..12 by 4..12 at blocks 32.. by 16.. of the level; zeros elsewhere.
            let (src_rows, got) = (block_rows(&pattern, &rows[2]), block_rows(&read, &back_boxed));
            for (r, line) in got.iter().enumerate() {
                for (b, block) in line.chunks(16).enumerate() {
                    let want: &[u8] = if (16..24).contains(&r) && (32..40).contains(&b) {
                        &src_rows[r - 16 + 4][(b - 32 + 4) * 16..][..16]
                    } else {
                        &[0; 16]
                    };
                    assert!(block == want, "boxed block {b},{r} differs");
                }
            }
            // From the title's buffer: the source's level 2.
            assert!(block_rows(&read, &back_retagged) == block_rows(&pattern, &rows[0]), "the retagged copy differs");
            // The small levels with boxes: the source's 2x2 and 1x1 blocks.
            for (i, part) in small_back.iter().enumerate() {
                let want = &rows[LEVELS as usize - 2 + i];
                assert!(block_rows(&read, part) == block_rows(&pattern, want), "small level {i} differs");
            }
        }
        drop(kept);
        eprintln!("the BC7 twins hold the BC3 blocks bit for bit (every level, a box, a buffer source)");
    }
}
