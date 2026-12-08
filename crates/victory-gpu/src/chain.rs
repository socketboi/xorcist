//! Diagnostics: one `frame chain:` line per frame, the frame's way from the
//! title's calls to the card and back to what the title is told, with times
//! (`VICTORY_FRAME_CHAIN=0` turns it off; diagnostics builds only).
//!
//! Why it is there. On the 5600X and RTX 3060 (standing, about 56 ms a
//! frame, 2026-11-30) nothing looked saturated by itself in the sampling
//! profile (`crate::sampler`'s `profile-top.txt`): the title's threads waited
//! about 80% of the time, the submitting thread about a third, the card was
//! about 68% busy. A frame was a chain of stages with too little overlap,
//! and every saving on one stage was taken up by another (A/B runs of the
//! same days). The timeline
//! (`crate::timeline`) shows that chain for three frames; this line shows it
//! for every frame of a benchmark run, cheaply enough to leave on:
//!
//! - when the title called its present, and how long it stood at the line's
//!   gate there (`crate::queue::behind`: until the frame before is sent);
//! - when the title began its next frame (the frame-origin wait,
//!   `crate::frame::wait`, after the present);
//! - the title's submit calls of the frame: the first, the last, how many;
//! - our submitting thread: when it began and ended the frame's work, how
//!   long it was busy with it, how long it stood with nothing in the line
//!   ("empty") or with a head that was not free to go ("standing": lists
//!   still being translated, a fence or memory value not reached), and when
//!   the frame's present was sent;
//! - the card: when the relay saw the frame's first and last flights run
//!   (`crate::host`'s landing thread: on time when it was idle, later when
//!   it was landing something else; the card meter has the card's own
//!   clock, a second late);
//! - what the title was told (fence values, bottom-of-pipe writes) behind
//!   the frame's flights: the first and last time, how many, and the longest
//!   any of them came after the relay took its flight for landing.
//!
//! Times are milliseconds since the title's present of the frame before
//! (the frame's start here); a stage after the next present shows as more
//! than the frame's length. The line for frame N is written at the title's
//! present of frame N + 3, when the card and the relay are done with it.
//!
//! Frames are counted by the title's presents. Work is the frame's when it
//! was given (submits) or done (our thread) between the present before and
//! the frame's own; our thread counts its frames by the presents it sends,
//! which come in the title's order, and a flight belongs to the frame our
//! thread was working on when it sent it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Frames kept at once: the one the title records, the ones in the line and
/// on the card, and the one written out.
const SLOTS: usize = 8;
/// The line for frame N is written at the present of N + LAG.
const LAG: u64 = 3;
/// Flights remembered by their host fence value, for the relay.
const FLIGHTS: usize = 512;

/// Unset in a `min` field.
const NONE: u64 = u64::MAX;

#[derive(Default)]
struct Slot {
    frame: AtomicU64,
    /// The title's present of the frame before: the frame's start.
    start: AtomicU64,
    present_call: AtomicU64,
    gate_us: AtomicU64,
    /// The first frame-origin wait ended after the present.
    next_began: AtomicU64,
    submit_first: AtomicU64,
    submit_last: AtomicU64,
    submits: AtomicU64,
    go_first: AtomicU64,
    go_last: AtomicU64,
    go_busy_us: AtomicU64,
    go_jobs: AtomicU64,
    idle_empty_us: AtomicU64,
    idle_standing_us: AtomicU64,
    sent: AtomicU64,
    card_first: AtomicU64,
    card_last: AtomicU64,
    flights: AtomicU64,
    told_first: AtomicU64,
    told_last: AtomicU64,
    told: AtomicU64,
    told_lag_us: AtomicU64,
}

impl Slot {
    fn reset(&self, frame: u64, start: u64) {
        for (field, value) in [
            (&self.present_call, 0),
            (&self.gate_us, 0),
            (&self.next_began, NONE),
            (&self.submit_first, NONE),
            (&self.submit_last, 0),
            (&self.submits, 0),
            (&self.go_first, NONE),
            (&self.go_last, 0),
            (&self.go_busy_us, 0),
            (&self.go_jobs, 0),
            (&self.idle_empty_us, 0),
            (&self.idle_standing_us, 0),
            (&self.sent, 0),
            (&self.card_first, NONE),
            (&self.card_last, 0),
            (&self.flights, 0),
            (&self.told_first, NONE),
            (&self.told_last, 0),
            (&self.told, 0),
            (&self.told_lag_us, 0),
        ] {
            field.store(value, Relaxed);
        }
        self.start.store(start, Relaxed);
        // Last: writers look at it first.
        self.frame.store(frame, Relaxed);
    }
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        frame: AtomicU64::new(0),
        start: AtomicU64::new(0),
        present_call: AtomicU64::new(0),
        gate_us: AtomicU64::new(0),
        next_began: AtomicU64::new(NONE),
        submit_first: AtomicU64::new(NONE),
        submit_last: AtomicU64::new(0),
        submits: AtomicU64::new(0),
        go_first: AtomicU64::new(NONE),
        go_last: AtomicU64::new(0),
        go_busy_us: AtomicU64::new(0),
        go_jobs: AtomicU64::new(0),
        idle_empty_us: AtomicU64::new(0),
        idle_standing_us: AtomicU64::new(0),
        sent: AtomicU64::new(0),
        card_first: AtomicU64::new(NONE),
        card_last: AtomicU64::new(0),
        flights: AtomicU64::new(0),
        told_first: AtomicU64::new(NONE),
        told_last: AtomicU64::new(0),
        told: AtomicU64::new(0),
        told_lag_us: AtomicU64::new(0),
    }
}; SLOTS];

/// The frame our submitting thread is working on: one past the presents it
/// has sent.
static SUBMIT_FRAME: AtomicU64 = AtomicU64::new(1);

/// Flights by host fence value: (fence value, frame).
static FLIGHT_FRAMES: [(AtomicU64, AtomicU64); FLIGHTS] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; FLIGHTS];

/// The frame of the last flight the relay landed: tells ahead of any flight
/// in a landing are behind it.
static LAST_LANDED_FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether the line is written (diagnostics builds; `VICTORY_FRAME_CHAIN=0`
/// turns it off).
#[cfg(windows)]
pub(crate) fn on() -> bool {
    cfg!(feature = "diagnostics") && crate::toggled!("VICTORY_FRAME_CHAIN")
}
#[cfg(not(windows))]
pub(crate) fn on() -> bool {
    false
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Microseconds since the epoch; never 0 (0 is "unset").
fn now() -> u64 {
    epoch().elapsed().as_micros() as u64 + 1
}

/// The slot of `frame`, if it holds that frame.
fn slot(frame: u64) -> Option<&'static Slot> {
    let slot = &TABLE[(frame as usize) % SLOTS];
    (frame != 0 && slot.frame.load(Relaxed) == frame).then_some(slot)
}

/// The title's present of `frame` (its present count) is called.
pub(crate) fn present_called(frame: u64) {
    if !on() {
        return;
    }
    let t = now();
    if let Some(s) = slot(frame) {
        s.present_call.store(t, Relaxed);
    }
    // The next frame begins here.
    TABLE[((frame + 1) as usize) % SLOTS].reset(frame + 1, t);
    if frame > LAG {
        write(frame - LAG);
    }
}

/// The title's present of `frame` stood `us` at the line's gate.
pub(crate) fn present_gate(frame: u64, us: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot(frame) {
        s.gate_us.store(us, Relaxed);
    }
}

/// A frame-origin wait ended: the title begins a frame, after its present
/// of `presented` (the count so far).
pub(crate) fn origin(presented: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot(presented) {
        s.next_began.fetch_min(now(), Relaxed);
    }
}

/// The title submitted to a queue, `presented` presents so far.
pub(crate) fn title_submit(presented: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot(presented + 1) {
        let t = now();
        s.submit_first.fetch_min(t, Relaxed);
        s.submit_last.fetch_max(t, Relaxed);
        s.submits.fetch_add(1, Relaxed);
    }
}

/// The frame our submitting thread is on.
pub(crate) fn submit_frame() -> u64 {
    SUBMIT_FRAME.load(Relaxed)
}

/// Our submitting thread did a job from `began` (a [`stamp`]) to now;
/// `present`: the present of that frame, sent.
pub(crate) fn job(began: u64, present: Option<u64>) {
    if !on() {
        return;
    }
    let t = now();
    let frame = present.unwrap_or_else(submit_frame);
    if let Some(s) = slot(frame) {
        s.go_first.fetch_min(began, Relaxed);
        s.go_last.fetch_max(t, Relaxed);
        s.go_busy_us.fetch_add(t.saturating_sub(began), Relaxed);
        s.go_jobs.fetch_add(1, Relaxed);
        if present.is_some() {
            s.sent.store(t, Relaxed);
        }
    }
    if let Some(frame) = present {
        SUBMIT_FRAME.fetch_max(frame + 1, Relaxed);
    }
}

/// Now, for [`job`]; 0 when the line is off.
pub(crate) fn stamp() -> u64 {
    if on() { now() } else { 0 }
}

/// Our submitting thread stood `us` with nothing in the line (`empty`) or
/// with nothing free to go.
pub(crate) fn submit_idle(empty: bool, us: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot(submit_frame()) {
        let field = if empty { &s.idle_empty_us } else { &s.idle_standing_us };
        field.fetch_add(us, Relaxed);
    }
}

/// A flight that signals `fence` on the host's fence was sent.
pub(crate) fn flight(fence: u64) {
    if !on() {
        return;
    }
    let (at, frame) = &FLIGHT_FRAMES[(fence as usize) % FLIGHTS];
    frame.store(submit_frame(), Relaxed);
    at.store(fence, Relaxed);
}

fn frame_of(fence: u64) -> Option<u64> {
    let (at, frame) = &FLIGHT_FRAMES[(fence as usize) % FLIGHTS];
    (at.load(Relaxed) == fence).then(|| frame.load(Relaxed))
}

/// The relay took the flight that signals `fence` for landing: the card has
/// run it. Its frame, for [`told`].
pub(crate) fn card_done(fence: u64) -> u64 {
    if !on() {
        return 0;
    }
    let Some(frame) = frame_of(fence) else {
        return LAST_LANDED_FRAME.load(Relaxed);
    };
    LAST_LANDED_FRAME.store(frame, Relaxed);
    if let Some(s) = slot(frame) {
        let t = now();
        s.card_first.fetch_min(t, Relaxed);
        s.card_last.fetch_max(t, Relaxed);
        s.flights.fetch_add(1, Relaxed);
    }
    frame
}

/// The frame of the last flight the relay took: what a tell with no flight
/// before it in its landing is behind.
pub(crate) fn landed_frame() -> u64 {
    LAST_LANDED_FRAME.load(Relaxed)
}

/// The title was told (a fence value, a bottom-of-pipe write) behind a
/// flight of `frame`, `lag_us` after the relay took that flight's landing.
pub(crate) fn told(frame: u64, lag_us: u64) {
    if !on() {
        return;
    }
    if let Some(s) = slot(frame) {
        let t = now();
        s.told_first.fetch_min(t, Relaxed);
        s.told_last.fetch_max(t, Relaxed);
        s.told.fetch_add(1, Relaxed);
        s.told_lag_us.fetch_max(lag_us, Relaxed);
    }
}

/// Milliseconds of `at` after `start`, or `-` when unset.
fn ms(at: u64, start: u64) -> String {
    if at == 0 || at == NONE {
        "-".into()
    } else {
        format!("{:+.1}", (at as f64 - start as f64) / 1000.0)
    }
}

/// What the line says of a slot.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Read {
    frame: u64,
    start: u64,
    present_call: u64,
    gate_us: u64,
    next_began: u64,
    submit: (u64, u64, u64),
    go: (u64, u64, u64, u64),
    idle: (u64, u64),
    sent: u64,
    card: (u64, u64, u64),
    told: (u64, u64, u64, u64),
}

fn read(s: &Slot) -> Read {
    let l = |a: &AtomicU64| a.load(Relaxed);
    Read {
        frame: l(&s.frame),
        start: l(&s.start),
        present_call: l(&s.present_call),
        gate_us: l(&s.gate_us),
        next_began: l(&s.next_began),
        submit: (l(&s.submit_first), l(&s.submit_last), l(&s.submits)),
        go: (l(&s.go_first), l(&s.go_last), l(&s.go_busy_us), l(&s.go_jobs)),
        idle: (l(&s.idle_empty_us), l(&s.idle_standing_us)),
        sent: l(&s.sent),
        card: (l(&s.card_first), l(&s.card_last), l(&s.flights)),
        told: (l(&s.told_first), l(&s.told_last), l(&s.told), l(&s.told_lag_us)),
    }
}

/// The line for one frame.
fn line(r: &Read) -> String {
    let s = r.start;
    let length = if r.present_call > s { format!("{:.1} ms", (r.present_call - s) as f64 / 1000.0) } else { "-".into() };
    format!(
        "frame chain: frame {} ({length} from the present before to its own): the title submitted {} times {}..{}, called \
         present {} and stood {:.1} ms at the line's gate, began the next frame {}; our submitting thread {}..{}, busy {:.1} ms \
         in {} jobs, stood {:.1} ms with the line empty and {:.1} ms at a head not free to go, sent the present {}; the card \
         ran {} flights, seen done {}..{}; the title told {} times {}..{}, at most {:.1} ms after the relay took the flight",
        r.frame,
        r.submit.2,
        ms(r.submit.0, s),
        ms(r.submit.1, s),
        ms(r.present_call, s),
        r.gate_us as f64 / 1000.0,
        ms(r.next_began, s),
        ms(r.go.0, s),
        ms(r.go.1, s),
        r.go.2 as f64 / 1000.0,
        r.go.3,
        r.idle.0 as f64 / 1000.0,
        r.idle.1 as f64 / 1000.0,
        ms(r.sent, s),
        r.card.2,
        ms(r.card.0, s),
        ms(r.card.1, s),
        r.told.2,
        ms(r.told.0, s),
        ms(r.told.1, s),
        r.told.3 as f64 / 1000.0,
    )
}

fn write(frame: u64) {
    let Some(s) = slot(frame) else {
        return;
    };
    tracing::info!("{}", line(&read(s)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_line_reads_relative_to_the_present_before() {
        let r = Read {
            frame: 42,
            start: 1_000,
            present_call: 57_000,
            gate_us: 12_500,
            next_began: 70_000,
            submit: (2_000, 50_000, 28),
            go: (3_000, 80_000, 44_000, 29),
            idle: (3_100, 5_000),
            sent: 80_000,
            card: (25_000, 95_000, 17),
            told: (26_000, 97_000, 35, 2_600),
        };
        let text = line(&r);
        assert!(text.starts_with("frame chain: frame 42 (56.0 ms from the present before"), "{text}");
        assert!(text.contains("submitted 28 times +1.0..+49.0"), "{text}");
        assert!(text.contains("stood 12.5 ms at the line's gate, began the next frame +69.0"), "{text}");
        assert!(text.contains("thread +2.0..+79.0, busy 44.0 ms in 29 jobs"), "{text}");
        assert!(text.contains("ran 17 flights, seen done +24.0..+94.0"), "{text}");
        assert!(text.contains("told 35 times +25.0..+96.0, at most 2.6 ms after"), "{text}");
    }

    #[test]
    fn unset_times_read_as_dashes() {
        assert_eq!(ms(0, 5), "-");
        assert_eq!(ms(NONE, 5), "-");
        assert_eq!(ms(1_500, 1_000), "+0.5");
    }

    #[test]
    fn a_slot_answers_only_for_its_own_frame() {
        // Frames far from any the title reaches in a test run.
        let frame = 1_000_003;
        TABLE[(frame as usize) % SLOTS].reset(frame, 10);
        assert!(slot(frame).is_some());
        assert!(slot(frame + SLOTS as u64).is_none());
        assert!(slot(0).is_none());
    }

    #[test]
    fn flights_are_found_by_their_fence_value_until_overwritten() {
        let fence = 7_000_001;
        let (at, frame) = &FLIGHT_FRAMES[(fence as usize) % FLIGHTS];
        frame.store(99, Relaxed);
        at.store(fence, Relaxed);
        assert_eq!(frame_of(fence), Some(99));
        assert_eq!(frame_of(fence + FLIGHTS as u64), None);
    }
}
