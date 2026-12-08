//! Mode 3 (`VICTORY_TEX_RESIDENCY=3`, off; with `VICTORY_SAMPLED_MARKS=1`):
//! mode 2's ways of knowing use (sampling, a table's read, a list's ask),
//! with a policy that keeps the card at its target. Downtown on an RTX 5070
//! (Series X, native 1440p) mode 2 evicted 76 MB a period of 600 frames
//! with some 1.5 GB evictable, 21,000-23,000 textures waited to grow for
//! ever (the card over its target, which it stayed, eviction being slow), a
//! tiny copy sampled took 77-152 frames on average to be whole, and the
//! frame lost 0.4-0.7 fps. What mode 3 does instead:
//!
//! Eviction. A look ([`scan`]) walks the table and every view heap's slots
//! once and orders what may go into a queue: textures no slot shows and no
//! list asked for (slotless), then those only a slot's making or a table's
//! span asked for (slot-only), then those sampled before but not lately
//! (idle), each the longest unused first; those whose heap neighbours were
//! sampled in the last [`Settings::near_ms`] go last, not never. Nothing
//! sampled, read through a table or asked for by a list in the last
//! [`Settings::idle_ms`] (60 s) goes, nor one whose use is not known. No
//! size floor: small ones go in the same batches. Every [`TICK_MS`] the
//! thread evicts from the queue what the card is over its target (less
//! [`Settings::band`]) plus what the textures made small want to grow,
//! less what is on its way off, each looked at once more (used since the
//! look: kept); the look is taken again when the queue is empty (after
//! [`Three::scan_ms`]) or stale ([`STALE_MS`]).
//!
//! Growth. Textures made small for want of room (`VICTORY_SMALL_WHEN_FULL`)
//! that a shader sampled lately grow first, the latest sampled first, by
//! the room under the target (eviction makes it: what they want counts in
//! its need) and [`Three::grow_frame`] bytes a frame. Those no shader
//! sampled and nothing asked for in the idle time are not waiting for room
//! but unused: they are kept as evicted to their small copy, which comes
//! back as an evicted one does when sampled. Waiting to grow drains to 0.
//!
//! Back. A returning texture's slots are due in the very pass that asks for
//! them (`HostHeap::texture_slots_due_now`), first, whatever its time and
//! the room; what it takes is evicted at once from the queue (its room).
//! The evicted textures' slots are looked for again at every look (a slot
//! the title wrote anew is watched too), a list's ask of a tiny copy counts
//! after [`ASKED_AFTER`] frames. The stages are measured: the marks'
//! readback (copied to consumed), the thread seeing the mark, the whole
//! copy made, its upload recorded, a slot showing it.
//!
//! Marks. The readback and clear of the marks (and the shaders' setting of
//! a mark again after each clear) run at [`Three::marks_full`] frames for
//! [`Three::full_frames`] frames after a large camera move (a quarter of
//! the marked slots new), an eviction or a return, else every
//! [`Three::marks_every`] frames.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::descriptor::{LastUse, WatchSlot};

use super::{
    COUNTS, CENSUS_FRAMES, Candidate, Census, Evicted, MIB, N_TINY_DONE, N_TINY_FRAMES, N_TINY_MOST, NOTS, Not, PART_TWO,
    REPORT_FRAMES, Resource, STATE, Settings, State, WAKE, Why, cutoff_frame, fills, idle, may_evict_why, plan, regrow,
    report_two, set_evicted, settings, table_part, target, textures, why,
};

/// The thread looks this often.
const TICK_MS: u64 = 20;
/// Bytes evicted this recently count as on their way off the card.
const PENDING_MS: u64 = 1_500;
/// The queue is looked for again after this long whatever is left in it.
const STALE_MS: u64 = 5_000;
/// A list asking for a tiny copy this many frames after it was first seen
/// uses it (the texture pass's own asks do not count: `Hosted::asked`).
pub(super) const ASKED_AFTER: u64 = 8;
/// A texture back from eviction is evicted again only after this many
/// times the idle time.
const PROTECT: u64 = 2;
/// A tiny copy sampled and not shown whole after this many frames is given
/// up (counted).
const STUCK_FRAMES: u64 = 3_000;
/// Bytes grown this recently count as on their way onto the card.
const GROWN_MS: u64 = 1_000;
/// The tiers of the queue: slotless, slot-only, idle, kept for neighbours.
const TIERS: usize = 4;

/// Mode 3's own switches, read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Three {
    /// Bytes (whole console layouts) the textures made small grow a frame
    /// at most (`VICTORY_TEX_RESIDENCY_GROW_MB`, 32).
    grow_frame: u64,
    /// The marks' readback every this many frames when quiet
    /// (`VICTORY_TEX_RESIDENCY_MARKS_EVERY`, 8) and at the full rate
    /// (`VICTORY_TEX_RESIDENCY_MARKS_FULL`, 2), for this many frames after a
    /// camera move, an eviction or a return
    /// (`VICTORY_TEX_RESIDENCY_FULL_FRAMES`, 240).
    marks_every: u64,
    marks_full: u64,
    full_frames: u64,
    /// The least time between two looks while the queue is empty
    /// (`VICTORY_TEX_RESIDENCY_SCAN_MS`, 1,000).
    scan_ms: u64,
}

impl Three {
    fn read(num: impl Fn(&str) -> Option<u64>) -> Three {
        Three {
            grow_frame: num("VICTORY_TEX_RESIDENCY_GROW_MB").unwrap_or(32).clamp(1, 1024) * MIB,
            marks_every: num("VICTORY_TEX_RESIDENCY_MARKS_EVERY").unwrap_or(8).clamp(1, 120),
            marks_full: num("VICTORY_TEX_RESIDENCY_MARKS_FULL").unwrap_or(2).clamp(1, 120),
            full_frames: num("VICTORY_TEX_RESIDENCY_FULL_FRAMES").unwrap_or(240).clamp(1, 100_000),
            scan_ms: num("VICTORY_TEX_RESIDENCY_SCAN_MS").unwrap_or(1_000).clamp(100, 60_000),
        }
    }
}

fn three_settings() -> &'static Three {
    static S: std::sync::OnceLock<Three> = std::sync::OnceLock::new();
    S.get_or_init(|| Three::read(|k| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok())))
}

// --- The policy (pure, for the tests) ---------------------------------------

/// The tier of an idle texture in the queue: 0 no slot shows it (slotless),
/// 1 only a slot's making or a table's span asked for it in the window
/// (slot-only), 2 sampled before the window (idle); 3 whatever it was, a
/// neighbour of it in its heap was sampled just now (`near`): it goes last.
pub(super) fn tier(slots: Option<&LastUse>, long: Why, near: bool) -> u8 {
    if near {
        return 3;
    }
    match (slots, long) {
        (None, _) => 0,
        (Some(_), Why::Spanned | Why::MadeSlot) => 1,
        _ => 2,
    }
}

/// The queue's order: by tier, the longest unused first, the larger first
/// among equals.
pub(super) fn order(found: &mut [(Candidate, u8)]) {
    found.sort_by(|(a, ta), (b, tb)| ta.cmp(tb).then(a.last.cmp(&b.last)).then(b.bytes.cmp(&a.bytes)).then(a.at.cmp(&b.at)));
}

/// From the front of `queue`, until their bytes cover `need`.
pub(super) fn take_batch(queue: &mut VecDeque<(Candidate, u8)>, need: u64) -> Vec<(Candidate, u8)> {
    let mut out = Vec::new();
    let mut sum = 0u64;
    while sum < need {
        let Some(c) = queue.pop_front() else { break };
        sum += c.0.bytes;
        out.push(c);
    }
    out
}

/// What becomes of a texture made small for want of room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fate {
    /// Sampled lately (in frame `.0`): it grows, the latest first.
    Grow(u64),
    /// Not sampled and nothing asked for it in the idle time: kept as
    /// evicted to its small copy (back when sampled).
    Adopt,
    /// Its use is not known, or it is new: it grows after those ranked.
    Leave,
}

/// [`Fate`] of a texture made small: whether a slot of it cannot be known,
/// the last frame it was sampled (or asked for by a list), the last frame
/// anything asked for it, and the idle cutoff (`None`: too early to say).
pub(super) fn small_fate(unknown: bool, sampled: u64, used: u64, cutoff: Option<u64>) -> Fate {
    let Some(cutoff) = cutoff else { return Fate::Leave };
    if unknown {
        Fate::Leave
    } else if sampled > cutoff {
        Fate::Grow(sampled)
    } else if used > cutoff {
        Fate::Leave
    } else {
        Fate::Adopt
    }
}

/// The bytes the textures made small may grow now: the room under the
/// target less what grew lately and is not on the card yet, and what is
/// left of the frame's budget.
pub(super) fn grow_room(target: u64, weighed: u64, recent: u64, frame_left: u64) -> u64 {
    target.saturating_sub(weighed.saturating_add(recent)).min(frame_left)
}

/// The frames between two readbacks of the marks: `full` before frame
/// `full_until`, else `every`.
pub(super) fn cadence_for(frame: u64, full_until: u64, full: u64, every: u64) -> u64 {
    if frame < full_until { full } else { every }
}

/// Whether a readback with `marked` slots, `fresh` of them new, says the
/// camera moved (a quarter of what shaders sample changed, 256 at least).
pub(super) fn camera_moved(marked: u64, fresh: u64) -> bool {
    fresh >= 256 && fresh.saturating_mul(4) >= marked
}

// --- The state -----------------------------------------------------------------

/// The queue and what the last look found.
#[derive(Default)]
struct Plan {
    queue: VecDeque<(Candidate, u8)>,
    scanned_ms: u64,
    /// What is left in the queue by tier, (count, bytes).
    left: [(u64, u64); TIERS],
    /// What the textures made small and sampled lately want to grow
    /// (whole less small), and how many.
    demand: u64,
    wanted: u64,
    /// Of the whole copies unused in the window, those eviction cannot
    /// reach and why ([`Not`]), (count, bytes); those whose use is not
    /// known; those used in the window (kept).
    not: [(u64, u64); NOTS],
    unknown: (u64, u64),
    used: (u64, u64),
}

static PLAN: std::sync::LazyLock<Mutex<Plan>> = std::sync::LazyLock::new(Default::default);
/// The textures made small and sampled lately, by the frame of that.
static RANK: Mutex<Option<Arc<HashMap<usize, u64>>>> = Mutex::new(None);
/// Bytes of textures back from eviction since the last look: room for them
/// is made at once.
static DEBT: AtomicU64 = AtomicU64::new(0);
/// The marks at the full rate until this frame.
static FULL_UNTIL: AtomicU64 = AtomicU64::new(0);
/// The frame [`GROWN`] counts in, the bytes grown in it, and the recent
/// growth (ms, bytes).
static GROWN: Mutex<(u64, u64, VecDeque<(u64, u64)>)> = Mutex::new((0, 0, VecDeque::new()));
/// Textures being made whole on use, for the back thread's wait.
static COMING_N: AtomicUsize = AtomicUsize::new(0);

/// Since the start (maxima: since the last report).
static C: [AtomicU64; NC] = [const { AtomicU64::new(0) }; NC];
const GROWN_N: usize = 0;
const GROWN_BYTES: usize = 1;
const ADOPTED: usize = 2;
const READBACKS: usize = 3;
const MARKED: usize = 4;
const FRESH: usize = 5;
const CONSUME_NS: usize = 6;
const CONSUME_MAX: usize = 7;
const LAG_SUM: usize = 8;
const LAG_MAX: usize = 9;
const CAMERA: usize = 10;
const THREAD_NS: usize = 11;
const CADENCE_CALLS: usize = 12;
const CADENCE_FULL: usize = 13;
/// The stages, (sum, most) each, and how many finished, and gave up.
const SEEN_SUM: usize = 14;
const SEEN_MAX: usize = 15;
const MADE_SUM: usize = 16;
const MADE_MAX: usize = 17;
const REC_SUM: usize = 18;
const REC_MAX: usize = 19;
const SHOWN_SUM: usize = 20;
const SHOWN_MAX: usize = 21;
const TOTAL_SUM: usize = 22;
const TOTAL_MAX: usize = 23;
const DONE: usize = 24;
const STUCK: usize = 25;
const RETURNED: usize = 26;
const RETURNED_BYTES: usize = 27;
const EVICT_DROPPED: usize = 28;
const NC: usize = 29;
/// The maxima, reset at each report.
const MAXIMA: [usize; 6] = [CONSUME_MAX, LAG_MAX, SEEN_MAX, MADE_MAX, REC_MAX, SHOWN_MAX];

fn add(i: usize, n: u64) {
    C[i].fetch_add(n, Relaxed);
}

fn stage(sum: usize, max: usize, frames: u64) {
    C[sum].fetch_add(frames, Relaxed);
    C[max].fetch_max(frames, Relaxed);
}

fn full_for(frame: u64) {
    FULL_UNTIL.fetch_max(frame + three_settings().full_frames, Relaxed);
}

// --- The hooks -------------------------------------------------------------------

/// The marks' cadence in frame `frame` (`None`: not mode 3).
pub(crate) fn marks_cadence(frame: u64) -> Option<u64> {
    if !super::three() {
        return None;
    }
    let t = three_settings();
    let until = FULL_UNTIL.load(Relaxed);
    add(CADENCE_CALLS, 1);
    if frame < until {
        add(CADENCE_FULL, 1);
    }
    Some(cadence_for(frame, until, t.marks_full, t.marks_every))
}

/// A readback of the marks copied in frame `copied` was consumed in frame
/// `frame`.
pub(crate) fn marks_read(copied: u64, frame: u64, marked: u64, fresh: u64, nanos: u64) {
    if !super::three() {
        return;
    }
    add(READBACKS, 1);
    add(MARKED, marked);
    add(FRESH, fresh);
    add(CONSUME_NS, nanos);
    C[CONSUME_MAX].fetch_max(nanos, Relaxed);
    stage(LAG_SUM, LAG_MAX, frame.saturating_sub(copied));
    if camera_moved(marked, fresh) {
        add(CAMERA, 1);
        full_for(frame);
    }
}

/// Textures came back from eviction (`regrow`): their bytes are made room
/// for at once, and the marks run at the full rate.
pub(super) fn came_back(bytes: u64, frame: u64) {
    DEBT.fetch_add(bytes, Relaxed);
    add(RETURNED, 1);
    add(RETURNED_BYTES, bytes);
    full_for(frame);
}

/// A texture pass: the textures made small grow by the room under the
/// target and the frame's budget, the latest sampled first.
pub(crate) fn grow_three(memory: Option<[u64; 4]>, frame: u64) {
    if !super::three() || super::super::small_waiting() == 0 {
        return;
    }
    let Some(m @ [budget, used, ..]) = memory else { return };
    let weighed = super::super::queue_use(Some(m), used);
    let now = crate::host::now_ms();
    let most = {
        let mut g = GROWN.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 != frame {
            g.0 = frame;
            g.1 = 0;
        }
        g.2.retain(|&(ms, _)| now < ms + GROWN_MS);
        let recent = g.2.iter().map(|&(_, b)| b).sum();
        grow_room(target(budget), weighed, recent, three_settings().grow_frame.saturating_sub(g.1))
    };
    if most < MIB {
        return;
    }
    let rank = RANK.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (n, bytes) = super::super::grow_small_ranked(rank.as_deref(), most);
    if n > 0 {
        let mut g = GROWN.lock().unwrap_or_else(|e| e.into_inner());
        g.1 += bytes;
        g.2.push_back((now, bytes));
        drop(g);
        add(GROWN_N, n as u64);
        add(GROWN_BYTES, bytes);
        // (What they wanted is wanted no more: eviction stops making room
        // for it before the next look says so.)
        let mut p = PLAN.lock().unwrap_or_else(|e| e.into_inner());
        p.demand = p.demand.saturating_sub(bytes);
    }
}

pub(super) fn announce(s: &Settings) {
    let t = three_settings();
    tracing::info!(
        "texture residency mode 3 (VICTORY_TEX_RESIDENCY=3): the card is kept at or under its budget less {} MB (never above {} MB), to {} MB \
         under it; over it, what no shader sampled, no draw read through its table and no list asked for in {} s ({} frames at least) is \
         evicted whole to a tiny copy of {} KiB at most, whatever its size: slotless first, then slot-only, then idle, the longest unused \
         first, those whose neighbours within {} slots were sampled in {} ms last; looks every {} ms; the textures made small and sampled \
         lately grow by the room under it, {} MB a frame at most, the latest sampled first, those unused are kept as evicted; one sampled \
         again is due in the pass that asks for it; the marks are read back every {} frames for {} frames after a camera move, an eviction \
         or a return, else every {}",
        s.headroom / MIB,
        s.most / MIB,
        s.band / MIB,
        s.idle_ms / 1000,
        s.idle_frames,
        s.tiny >> 10,
        s.near,
        s.near_ms,
        TICK_MS,
        t.grow_frame / MIB,
        t.marks_full,
        t.full_frames,
        t.marks_every,
    );
}

/// Starts the threads: one looks and evicts every [`TICK_MS`]; one brings
/// evicted textures back after every readback of the marks.
pub(super) fn start() {
    let looks = std::thread::Builder::new().name("victory-texres".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(TICK_MS));
            let began = std::time::Instant::now();
            tick();
            add(THREAD_NS, began.elapsed().as_nanos() as u64);
        }
    });
    let backs = std::thread::Builder::new().name("victory-texres-back".into()).spawn(|| {
        loop {
            {
                // (While textures are on their way back: often, to see
                // their stages.)
                let wait = if COMING_N.load(Relaxed) > 0 { TICK_MS } else { super::TICK_MS };
                let (lock, cv) = &WAKE;
                let mut woken = lock.lock().unwrap_or_else(|e| e.into_inner());
                if !*woken {
                    woken = cv
                        .wait_timeout(woken, std::time::Duration::from_millis(wait))
                        .map_or_else(|e| e.into_inner().0, |(g, _)| g);
                }
                *woken = false;
            }
            let began = std::time::Instant::now();
            let frame = crate::frame::current();
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            regrow(&mut st, frame);
            shown(&mut st, frame);
            COMING_N.store(st.coming.len(), Relaxed);
            drop(st);
            add(THREAD_NS, began.elapsed().as_nanos() as u64);
        }
    });
    if let Err(e) = looks.and(backs) {
        tracing::warn!(error = %e, "texture residency: no thread, nothing is evicted");
    }
}

// --- The look and the eviction -------------------------------------------------

fn tick() {
    let Some(host) = crate::host::host() else { return };
    let frame = crate::frame::current();
    let now_ms = crate::host::now_ms();
    if super::defrag_on() {
        super::defrag_tick(host, frame, now_ms);
    }
    let s = *settings();
    let t = *three_settings();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if st.ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 250) {
        st.ring.push_back((frame, now_ms));
    }
    let points = ((s.idle_ms * PROTECT + 60_000) / 250) as usize;
    while st.ring.len() > points.max(480) {
        st.ring.pop_front();
    }
    let cutoff = cutoff_frame(&st.ring, frame, now_ms, s.idle_ms, s.idle_frames);
    let protected = cutoff_frame(&st.ring, frame, now_ms, s.idle_ms * PROTECT, s.idle_frames * PROTECT);
    let short = cutoff_frame(&st.ring, frame, now_ms, 8_000, 240);
    let near = cutoff_frame(&st.ring, frame, now_ms, s.near_ms, 0);
    if let Some(protected) = protected {
        st.back.retain(|_, &mut at| at > protected);
    }
    st.pending.retain(|&(ms, _)| now_ms < ms + PENDING_MS);
    let memory = host.video_memory();
    let weighed = memory.map(|m| super::super::queue_use(Some(m), m[1]));
    if frame >= st.last_report + REPORT_FRAMES {
        let first = st.last_report == 0;
        st.last_report = frame;
        if !first {
            drop(st);
            let hosted = super::count_hosted();
            st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            st.hosted = hosted;
            report(&st, memory, weighed, frame);
            report_two(&st, frame);
        }
    }
    let (Some([budget, ..]), Some(weighed)) = (memory, weighed) else { return };
    let pending: u64 = st.pending.iter().map(|&(_, b)| b).sum();
    let debt = DEBT.swap(0, Relaxed);
    let (demand, queue_empty, scanned_ms) = {
        let p = PLAN.lock().unwrap_or_else(|e| e.into_inner());
        let demand = if super::super::small_waiting() == 0 { 0 } else { p.demand };
        (demand, p.queue.is_empty(), p.scanned_ms)
    };
    // What the textures made small want and what came back count as use:
    // their room is made by eviction.
    let (active, need) = plan(st.active, weighed.saturating_add(demand).saturating_add(debt), target(budget), s.band, pending, s.step);
    st.active = active;
    let scan_due = frame >= st.last_census + CENSUS_FRAMES
        || need > 0 && (queue_empty && now_ms >= scanned_ms + t.scan_ms || now_ms >= scanned_ms + STALE_MS)
        || super::super::small_waiting() > 0 && now_ms >= scanned_ms + STALE_MS;
    if scan_due && let Some(cutoff) = cutoff {
        let skip: HashSet<usize> = st.evicted.keys().chain(st.coming.keys()).copied().collect();
        let back: HashMap<usize, u64> = st.back.clone();
        st.last_census = frame;
        drop(st);
        scan(&Window { frame, now_ms, cutoff, protected: protected.unwrap_or(0), short, near }, &skip, &back, &s);
    } else {
        drop(st);
    }
    if need > 0 {
        evict_batch(need, frame, now_ms, &s);
    }
}

/// The frames a look weighs use by.
struct Window {
    frame: u64,
    now_ms: u64,
    /// Used after this frame: in use.
    cutoff: u64,
    /// Back from eviction after this frame: in use.
    protected: u64,
    /// For the census's 8 s.
    short: Option<u64>,
    /// Neighbours used after this frame: kept last.
    near: Option<u64>,
}

/// A title texture with a host copy, as a look found it.
struct Found {
    at: usize,
    raw: usize,
    bytes: u64,
    /// May it be evicted (its tiny copy's level), or why not.
    may: Result<u32, Not>,
    /// Made small: the level its copy begins at, its whole bytes.
    small: u32,
    whole: u64,
    asked: u64,
    used: u64,
}

/// Walks the table and the slots once: the queue, the textures made small
/// ranked or kept as evicted, the evicted textures' slots again, the
/// census.
fn scan(w: &Window, skip: &HashSet<usize>, back: &HashMap<usize, u64>, s: &Settings) {
    let targets = super::targets();
    let waiting = super::super::small_set();
    let mut found: Vec<Found> = Vec::new();
    let mut evicted_raws: Vec<(usize, usize)> = Vec::new();
    let mut busy = (0u64, 0u64);
    let mut from = 0usize;
    loop {
        let all = textures();
        let (part, next) = table_part(&all, from, PART_TWO);
        for at in part {
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let (raw, bytes, tiled) = {
                let Ok(made) = r.host.made.try_lock() else {
                    busy.0 += 1;
                    continue;
                };
                let Some((host, _)) = made.as_ref() else { continue };
                (windows::core::Interface::as_raw(&host.texture) as usize, host.bytes, host.tiled.is_some())
            };
            if skip.contains(&at) {
                evicted_raws.push((at, raw));
                continue;
            }
            if tiled {
                continue;
            }
            let small = r.host.small.load(Relaxed);
            if small != 0 && !waiting.contains(&at) {
                continue;
            }
            let may = if small != 0 {
                Err(Not::Other)
            } else {
                may_evict_why(at, r, &targets, s).and_then(|(_, r2, base)| if r2 == raw { Ok(base) } else { Err(Not::Busy) })
            };
            found.push(Found {
                at,
                raw,
                bytes,
                may,
                small,
                whole: super::super::quality::whole_bytes(r).unwrap_or(bytes),
                asked: r.host.asked.load(Relaxed),
                used: r.host.used.load(Relaxed) >> 32,
            });
        }
        drop(all);
        // (The texture pass and the slot making take the table too.)
        std::thread::yield_now();
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    let raws: HashSet<usize> = found.iter().map(|f| f.raw).chain(evicted_raws.iter().map(|&(_, raw)| raw)).collect();
    // The marks speak for a slot only with a readback after the cutoff.
    let uses = crate::descriptor::last_use(&raws, w.frame, w.cutoff + 1);
    let mut census = Census { frame: w.frame, ..Census::default() };
    let mut plan = Plan { scanned_ms: w.now_ms, ..Plan::default() };
    plan.not[Not::Busy as usize] = busy;
    let mut candidates: Vec<(Candidate, u8)> = Vec::new();
    let mut rank: HashMap<usize, u64> = HashMap::new();
    let mut adopt: Vec<(usize, u32, usize, Vec<WatchSlot>)> = Vec::new();
    for f in &found {
        let u = uses.get(&f.raw);
        if f.small != 0 {
            let sampled = u.map_or(0, LastUse::sampled).max(f.asked);
            match small_fate(u.is_some_and(|u| u.unknown), sampled, f.used, Some(w.cutoff)) {
                Fate::Grow(at) => {
                    rank.insert(f.at, at);
                    plan.demand += f.whole.saturating_sub(f.bytes);
                    plan.wanted += 1;
                }
                Fate::Adopt => adopt.push((f.at, f.small, f.raw, u.map(|u| u.watch.clone()).unwrap_or_default())),
                Fate::Leave => {}
            }
            continue;
        }
        let long = why(u, f.asked, f.used, w.cutoff);
        census.long[long as usize].0 += 1;
        census.long[long as usize].1 += f.bytes;
        if let Some(short) = w.short {
            let short = why(u, f.asked, f.used, short) as usize;
            census.short[short].0 += 1;
            census.short[short].1 += f.bytes;
        }
        let unused = matches!(long, Why::Spanned | Why::MadeSlot | Why::NoSlot | Why::Idle);
        let base = match f.may {
            Ok(base) => base,
            Err(not) => {
                if unused {
                    plan.not[not as usize].0 += 1;
                    plan.not[not as usize].1 += f.bytes;
                }
                continue;
            }
        };
        if u.is_some_and(|u| u.unknown) {
            plan.unknown.0 += 1;
            plan.unknown.1 += f.bytes;
            continue;
        }
        let back_at = back.get(&f.at).copied();
        let last = u.map_or(0, LastUse::sampled).max(f.asked).max(back_at.unwrap_or(0));
        if !idle(last, back_at.is_some(), w.cutoff, w.protected) {
            plan.used.0 += 1;
            plan.used.1 += f.bytes;
            continue;
        }
        let watch = u.map(|u| u.watch.clone()).unwrap_or_default();
        let near = w.near.is_some_and(|n| crate::descriptor::neighbours_used(&watch, s.near, n, w.frame));
        let tier = tier(u, long, near);
        census.near_kept += u64::from(tier == 3);
        candidates.push((Candidate { at: f.at, last, back: back_at.is_some(), bytes: f.bytes, raw: f.raw, base, watch }, tier));
    }
    order(&mut candidates);
    for (c, tier) in &candidates {
        plan.left[usize::from(*tier)].0 += 1;
        plan.left[usize::from(*tier)].1 += c.bytes;
    }
    plan.queue = candidates.into();
    // The evicted textures' slots as they are now (a slot the title wrote
    // anew with one of them is watched too).
    let refresh: Vec<(usize, usize, Vec<WatchSlot>)> = evicted_raws
        .into_iter()
        .filter_map(|(at, raw)| Some((at, raw, uses.get(&raw).filter(|u| !u.watch.is_empty())?.watch.clone())))
        .collect();
    // Kept as evicted to their small copy: off the list of those waiting.
    let adopt: Vec<_> = adopt.into_iter().filter(|(at, ..)| super::super::small_adopt(*at)).collect();
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.census = census;
        for (at, raw, watch) in refresh {
            if let Some(e) = st.evicted.get_mut(&at) {
                // (A tiny copy made again: the one its slots show now.)
                if raw != e.tiny && raw != e.old {
                    e.tiny = raw;
                    e.tiny_frame = w.frame;
                }
                for slot in watch {
                    if !e.watch.contains(&slot) {
                        e.watch.push(slot);
                    }
                }
            }
        }
        add(ADOPTED, adopt.len() as u64);
        for (at, base, raw, watch) in adopt {
            st.back.remove(&at);
            st.evicted.insert(at, Evicted { base, old: raw, tiny: raw, tiny_frame: w.frame, frame: w.frame, watch });
            set_evicted(at, true);
        }
    }
    *RANK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(rank));
    *PLAN.lock().unwrap_or_else(|e| e.into_inner()) = plan;
}

/// Evicts from the front of the queue until `need` bytes are covered, each
/// looked at once more: one used since the look stays.
fn evict_batch(need: u64, frame: u64, now_ms: u64, s: &Settings) {
    let batch = {
        let mut p = PLAN.lock().unwrap_or_else(|e| e.into_inner());
        let batch = take_batch(&mut p.queue, need);
        for (c, tier) in &batch {
            let left = &mut p.left[usize::from(*tier)];
            left.0 = left.0.saturating_sub(1);
            left.1 = left.1.saturating_sub(c.bytes);
        }
        batch
    };
    if batch.is_empty() {
        return;
    }
    // (Outside the table's lock: the slots' heaps are locked here.)
    let chosen: Vec<Candidate> = batch
        .into_iter()
        .filter(|(c, _)| {
            let used = crate::descriptor::watched_use(&c.watch, &[c.raw], c.last, frame).is_some();
            if used {
                add(EVICT_DROPPED, 1);
            }
            !used
        })
        .map(|(c, _)| c)
        .collect();
    let evicted = super::evict(chosen, frame, s);
    if evicted.is_empty() {
        return;
    }
    full_for(frame);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut bytes = 0;
    for (at, e, b) in evicted {
        bytes += b;
        st.back.remove(&at);
        st.evicted.insert(at, e);
    }
    st.pending.push_back((now_ms, bytes));
}

// --- Back on screen ----------------------------------------------------------------

/// The textures made whole on use: their stages, and those shown whole.
fn shown(st: &mut State, frame: u64) {
    if st.coming.is_empty() {
        return;
    }
    {
        let all = textures();
        st.coming.retain(|&at, c| {
            if !all.contains(&at) {
                return false;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            if let Ok(made) = r.host.made.try_lock()
                && let Some((host, _)) = made.as_ref()
                && host.base < c.base
            {
                let raw = windows::core::Interface::as_raw(&host.texture) as usize;
                if c.made == 0 {
                    c.made = frame.max(1);
                }
                c.whole = raw;
                if c.recorded == 0 && !host.grown.load(Relaxed) {
                    c.recorded = frame.max(1);
                }
            }
            let since = if c.sampled != 0 { c.sampled } else { c.seen };
            if frame > since + STUCK_FRAMES {
                add(STUCK, u64::from(c.sampled != 0));
                return false;
            }
            // (Back before its tiny copy was shown: nothing to measure.)
            c.sampled != 0 || c.recorded == 0
        });
    }
    // Shown: a slot of it shows the whole copy (outside the table's lock).
    let done: Vec<usize> = st
        .coming
        .iter()
        .filter(|(_, c)| c.recorded != 0 && (c.watch.is_empty() || crate::descriptor::watched_shows(&c.watch, c.whole)))
        .map(|(&at, _)| at)
        .collect();
    for at in done {
        let Some(c) = st.coming.remove(&at) else { continue };
        let seen = c.seen.max(c.sampled);
        let made = c.made.max(seen);
        let recorded = c.recorded.max(made);
        stage(SEEN_SUM, SEEN_MAX, seen - c.sampled);
        stage(MADE_SUM, MADE_MAX, made - seen);
        stage(REC_SUM, REC_MAX, recorded - made);
        stage(SHOWN_SUM, SHOWN_MAX, frame.saturating_sub(recorded));
        let total = frame.saturating_sub(c.sampled);
        stage(TOTAL_SUM, TOTAL_MAX, total);
        add(DONE, 1);
        // (And mode 1's counts, for the line the census follows.)
        COUNTS[N_TINY_DONE].fetch_add(1, Relaxed);
        COUNTS[N_TINY_FRAMES].fetch_add(total, Relaxed);
        COUNTS[N_TINY_MOST].fetch_max(total, Relaxed);
    }
}

// --- The line ------------------------------------------------------------------------

/// Every [`REPORT_FRAMES`] frames: what mode 3 must show.
fn report(st: &State, memory: Option<[u64; 4]>, weighed: Option<u64>, frame: u64) {
    use super::{N_BACK_EARLY, N_BYTES, N_EVICTED, N_TINY_USED};
    static LAST: Mutex<([u64; NC], [u64; 11], u64)> = Mutex::new(([0; NC], [0; 11], 0));
    let now: [u64; NC] = std::array::from_fn(|i| if MAXIMA.contains(&i) { C[i].swap(0, Relaxed) } else { C[i].load(Relaxed) });
    let base = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let (before, base_before, frame_before) = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *last, (now, base, frame))
    };
    let d = |i: usize| if MAXIMA.contains(&i) { now[i] } else { now[i].wrapping_sub(before[i]) };
    let b = |i: usize| base[i].wrapping_sub(base_before[i]);
    let frames = frame.saturating_sub(frame_before).max(1);
    let avg = |sum: usize, n: u64| d(sum) as f64 / n.max(1) as f64;
    let done = d(DONE);
    let [budget, used, ..] = memory.unwrap_or_default();
    let target = target(budget);
    let p = PLAN.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |b: u64| b / MIB;
    let left: u64 = p.left.iter().map(|&(_, b)| b).sum();
    let left_n: u64 = p.left.iter().map(|&(n, _)| n).sum();
    let readbacks = d(READBACKS);
    let calls = d(CADENCE_CALLS);
    let still = st.coming.values().filter(|c| c.sampled > 0).count();
    let not = |n: Not| mb(p.not[n as usize].1);
    let s = settings();
    tracing::info!(
        "texture residency mode 3 (VICTORY_TEX_RESIDENCY=3), frames {frame_before} to {frame}: card {} MB used / target {} MB (weighed {} MB, \
         budget {} MB){}; evictable left {} MB ({left_n}): slotless {} MB, slot-only {} MB, idle {} MB, kept for neighbours {} MB; evicted this \
         period {} ({} MB, {} dropped as used since the look), back {} ({} MB); small textures {} (evicted to tiny {}; made small for room and \
         waiting to grow {}, of them sampled lately {} wanting {} MB; grown this period {} ({} MB); kept as evicted instead {}); tiny textures \
         sampled {} and shown whole {done} after {:.1} frames on average, {} at most ({still} still tiny, {} given up); stages, frames on \
         average/at most: marks copied to read {:.1}/{}, read to seen {:.1}/{}, seen to whole copy made {:.1}/{}, made to upload recorded \
         {:.1}/{}, recorded to shown {:.1}/{}; marks: duty {:.0} % ({readbacks} readbacks in {frames} frames, full rate {:.0} % of the time, \
         camera moves {}), {:.0} marked a readback ({:.0} new), CPU {:.1} ms this period ({:.0} us a readback, {} us at most), residency \
         threads {:.1} ms; not evictable though unused: held by a list {} MB ({}), no tiny level {} MB ({}), not placed {} MB, written {} MB, \
         tiled {} MB, busy {}, made small {} MB; use not known {} MB ({}); used in the last {} s (kept) {} MB ({})",
        mb(used),
        mb(target),
        mb(weighed.unwrap_or(0)),
        mb(budget),
        if weighed.is_some_and(|w| w > target) { ", over it" } else { "" },
        mb(left),
        mb(p.left[0].1),
        mb(p.left[1].1),
        mb(p.left[2].1),
        mb(p.left[3].1),
        b(N_EVICTED),
        mb(b(N_BYTES)),
        d(EVICT_DROPPED),
        b(N_TINY_USED) + b(N_BACK_EARLY),
        mb(d(RETURNED_BYTES)),
        st.hosted[2],
        st.evicted.len(),
        super::super::small_waiting(),
        p.wanted,
        mb(p.demand),
        d(GROWN_N),
        mb(d(GROWN_BYTES)),
        d(ADOPTED),
        b(N_TINY_USED),
        avg(TOTAL_SUM, done),
        d(TOTAL_MAX),
        d(STUCK),
        avg(LAG_SUM, readbacks),
        d(LAG_MAX),
        avg(SEEN_SUM, done),
        d(SEEN_MAX),
        avg(MADE_SUM, done),
        d(MADE_MAX),
        avg(REC_SUM, done),
        d(REC_MAX),
        avg(SHOWN_SUM, done),
        d(SHOWN_MAX),
        readbacks as f64 * 100.0 / frames as f64,
        d(CADENCE_FULL) as f64 * 100.0 / calls.max(1) as f64,
        d(CAMERA),
        avg(MARKED, readbacks),
        avg(FRESH, readbacks),
        d(CONSUME_NS) as f64 / 1e6,
        avg(CONSUME_NS, readbacks) / 1e3,
        d(CONSUME_MAX) / 1000,
        d(THREAD_NS) as f64 / 1e6,
        not(Not::Held),
        p.not[Not::Held as usize].0,
        not(Not::NoTiny),
        p.not[Not::NoTiny as usize].0,
        not(Not::Unplaced),
        not(Not::Written),
        not(Not::Tiled),
        p.not[Not::Busy as usize].0,
        not(Not::Other),
        mb(p.unknown.1),
        p.unknown.0,
        s.idle_ms / 1000,
        mb(p.used.1),
        p.used.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(at: usize, last: u64, bytes: u64) -> Candidate {
        Candidate { at, last, back: false, bytes, raw: at + 1, base: 5, watch: Vec::new() }
    }

    #[test]
    fn mode_three_keeps_a_minute_has_no_floor_and_a_large_step() {
        let s = Settings::read(3, |_| None);
        assert_eq!((s.idle_ms, s.idle_frames, s.least, s.step, s.tiny, s.near), (60_000, 120, 0, 4096 * MIB, 64 << 10, 4));
        // Modes 1 and 2 as they were.
        let two = Settings::read(2, |_| None);
        assert_eq!((two.idle_ms, two.idle_frames, two.least, two.step, two.near), (30_000, 450, 128 << 10, 1024 * MIB, 8));
        let one = Settings::read(1, |_| None);
        assert_eq!((one.idle_ms, one.least, one.near), (8_000, 256 << 10, 0));
        let t = Three::read(|_| None);
        assert_eq!((t.grow_frame, t.marks_every, t.marks_full, t.full_frames), (32 * MIB, 8, 2, 240));
    }

    #[test]
    fn slotless_then_slot_only_then_idle_then_neighbours_each_longest_unused_first() {
        let slots = LastUse::default();
        assert_eq!(tier(None, Why::NoSlot, false), 0);
        assert_eq!(tier(None, Why::MadeSlot, false), 0);
        assert_eq!(tier(Some(&slots), Why::MadeSlot, false), 1);
        assert_eq!(tier(Some(&slots), Why::Spanned, false), 1);
        assert_eq!(tier(Some(&slots), Why::Idle, false), 2);
        assert_eq!(tier(Some(&slots), Why::Idle, true), 3);
        assert_eq!(tier(None, Why::NoSlot, true), 3);
        let mut found = vec![
            (c(1, 50, MIB), 2),
            (c(2, 900, MIB), 0),
            (c(3, 10, MIB), 3),
            (c(4, 400, MIB), 1),
            (c(5, 100, MIB), 0),
            (c(6, 100, 4 * MIB), 0),
            (c(7, 5, MIB), 2),
        ];
        order(&mut found);
        let at: Vec<usize> = found.iter().map(|(c, _)| c.at).collect();
        // Slotless (the larger first among equals), slot-only, idle, near.
        assert_eq!(at, [6, 5, 2, 4, 7, 1, 3]);
    }

    #[test]
    fn a_batch_covers_the_need_whatever_the_sizes_and_stops_there() {
        // Textures of 100 KB, the most common size: no floor, all go.
        let mut queue: VecDeque<(Candidate, u8)> = (0..100).map(|i| (c(i, 0, 100 << 10), 1)).collect();
        let batch = take_batch(&mut queue, MIB);
        assert_eq!(batch.len(), 11);
        assert_eq!(queue.len(), 89);
        // More than is left: all of it.
        assert_eq!(take_batch(&mut queue, u64::MAX).len(), 89);
        assert!(take_batch(&mut queue, MIB).is_empty());
        assert!(take_batch(&mut (0..3).map(|i| (c(i, 0, MIB), 0)).collect(), 0).is_empty());
    }

    #[test]
    fn what_the_small_textures_want_is_evicted_for_and_the_card_goes_down_promptly() {
        let (target, band, step) = (10_000 * MIB, 256 * MIB, 4096 * MIB);
        // Run A downtown: weighed 10,698 MB: 954 MB a look, not 76 a period.
        assert_eq!(plan(false, 10_698 * MIB, target, band, 0, step), (true, 954 * MIB));
        // Under the target with 500 MB wanted by the textures made small:
        // room is made for them.
        assert_eq!(plan(false, 9_700 * MIB + 500 * MIB, target, band, 0, step), (true, 456 * MIB));
        // Nothing wanted, under the target: nothing.
        assert_eq!(plan(false, 9_700 * MIB, target, band, 0, step), (false, 0));
    }

    #[test]
    fn small_textures_sampled_lately_grow_unused_ones_are_kept_as_evicted() {
        let cutoff = Some(1_000);
        assert_eq!(small_fate(false, 1_500, 1_500, cutoff), Fate::Grow(1_500));
        // Not sampled, but asked for lately (new, or a slot made): grows
        // after the ranked ones.
        assert_eq!(small_fate(false, 0, 1_200, cutoff), Fate::Leave);
        // Nothing for the idle time: not waiting for room, unused.
        assert_eq!(small_fate(false, 900, 900, cutoff), Fate::Adopt);
        assert_eq!(small_fate(false, 0, 0, cutoff), Fate::Adopt);
        // Use not known, or too early to say: left to grow.
        assert_eq!(small_fate(true, 0, 0, cutoff), Fate::Leave);
        assert_eq!(small_fate(false, 0, 0, None), Fate::Leave);
    }

    #[test]
    fn growth_takes_the_room_under_the_target_and_the_frame_budget() {
        let target = 10_000 * MIB;
        assert_eq!(grow_room(target, 9_744 * MIB, 0, 32 * MIB), 32 * MIB);
        assert_eq!(grow_room(target, 9_990 * MIB, 0, 32 * MIB), 10 * MIB);
        // What grew lately and is not on the card yet counts.
        assert_eq!(grow_room(target, 9_970 * MIB, 20 * MIB, 32 * MIB), 10 * MIB);
        assert_eq!(grow_room(target, 10_100 * MIB, 0, 32 * MIB), 0);
        assert_eq!(grow_room(target, 9_000 * MIB, 0, 0), 0);
    }

    #[test]
    fn marks_run_full_after_a_camera_move_an_eviction_or_a_return_else_one_frame_in_eight() {
        assert_eq!(cadence_for(100, 340, 2, 8), 2);
        assert_eq!(cadence_for(340, 340, 2, 8), 8);
        assert_eq!(cadence_for(5_000, 0, 2, 8), 8);
        // A quarter of the marked slots new, 256 at least: the camera moved.
        assert!(camera_moved(4_000, 1_000));
        assert!(!camera_moved(4_000, 999));
        assert!(!camera_moved(400, 200));
        assert!(camera_moved(256, 256));
    }

    #[test]
    fn only_textures_unused_for_the_idle_time_are_in_the_queue() {
        // (The look's test, as `idle` sees it: a minute at 13 fps is
        // some 800 frames; used after the cutoff, kept.)
        assert!(idle(1_000, false, 1_000, 200));
        assert!(!idle(1_001, false, 1_000, 200));
        assert!(!idle(300, true, 1_000, 200));
    }
}
