//! `VICTORY_SUBMIT_SPLIT=2`: the split of preparing and sending
//! (`VICTORY_SUBMIT_SPLIT=1`, [`super::split_send`]) without the ways it can
//! show one wrong frame; `VICTORY_SPLIT_CHECK=1` looks for them at run time;
//! `VICTORY_LANE_PAIRS=1` counts how many submissions two preparing lanes
//! could take side by side. Mode 1 is not changed by any of this.
//!
//! What mode 1 left to the thread that sends ([`super::Host::send_published`])
//! and what of it could show a wrong frame (each read against the order the
//! single thread had, `VICTORY_SUBMIT_SPLIT` unset):
//!
//! 1. Fills the submission left to be made later are never made. With
//!    `VICTORY_TEAM_FAST=1` the fills of upload memory that wait for flights
//!    are left out of the lists' steps (`beside::has`) and made by
//!    `beside::send`; with `VICTORY_LATE_FILLS=1` the fills taken by the
//!    card's steps (`card_steps::Taken::put_off`) are made by
//!    `card_steps::put_off::send`. Both are called only on the path that
//!    sends in `Host::submit`; a published submission returns before it and
//!    `Handoff` carries neither. The draws then read the upload memory as an
//!    earlier submission left it: their constants are an older frame's.
//!    Mode 2: such a submission is not published; it waits for those
//!    published ([`super::wait_sent`]) and is sent by the line's thread, as
//!    with the split off. Counted as [`Keep::Beside`] / [`Keep::PutOff`].
//! 2. With no memory of the submission's own for its sends (`send::take`
//!    gave none: the changed-words pass not made yet with
//!    `VICTORY_SEND_PASS_AWAY=1`, or no upload memory), the sender's
//!    `card_record` reads the copies' CPU sides itself
//!    (`snapshot_private_ranges`), after the line's thread has prepared the
//!    next submissions, whose refreshes wrote the same CPU sides: the
//!    earlier submission is sent the later one's bytes (a camera's constants
//!    one submission early). Mode 2: such a submission is recorded by the
//!    line's thread at once, behind every published one, and not published
//!    ([`Keep::OwnNone`]). (The CPU-side staging copy, `card_sides().0`, is
//!    read by the card when it runs, in every mode: not the split's.)
//! 3. A copy's "before" hashes (`Shadow::card_make_before`, a `OnceLock`)
//!    made by the next submission's take while the sender records this one:
//!    the sender's reads of whether there are hashes disagree within one
//!    list (no transition to a read state for the sends, a hash pass behind
//!    them; or a compare against hashes only the later take fills, behind
//!    this list on the queue). Mode 2: what the take saw
//!    (`CardTake::befores`) is used for the whole record; a copy whose
//!    hashes came later is hashed whole by the take that made them.
//!    (PR #3881's two cases, by another route.)
//!
//! Ruled out, with what orders them:
//! - Heap records out of order: one thread makes the rounds in their
//!   numbers' order (`descriptor::begin_sync_heaps`), and the sender waits
//!   for its round before its lists go (`SyncedHeaps::drop`).
//! - The slots of the card's steps (`VICTORY_OFF_LINE=1`): a slot belongs
//!   to the list's own table, which is given back only when the flight
//!   lands (`release_tables`), after the sender wrote it and the card ran it.
//! - Present ahead of a submission: the present's copy is submitted with
//!   `publish = false` and waits under the submission lock for every one
//!   published ([`super::wait_sent`]); so does every other submission.
//! - Fence values: given under the submission lock in title order, signalled
//!   by the sender in that order; nothing else signals the host fence on
//!   the drawing queue while one is published (`wait_sent` before each).
//! - A landing before the plan is there: the relay lands a flight only when
//!   the card passed its fence, which the sender signals after it put the
//!   plan on the flight.
//! - Refreshes against the title's next writes: made by the line's thread
//!   while it prepares, in every mode; the split only moves what follows.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_SUBMIT_SPLIT=2`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_SPLIT").is_some_and(|v| v == "2"))
}

/// `VICTORY_SPLIT_CHECK=1`: what is published is checked against what is
/// sent (the bytes of the sends and of the fills, the "before" hashes, the
/// fills left out); mismatches are logged with the address.
pub(crate) fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_CHECK").is_some_and(|v| v == "1"))
}

/// `VICTORY_LANE_PAIRS=1`: the conflict sets of submissions next to each
/// other are counted ([`Touch`]).
pub(crate) fn lane_pairs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_PAIRS").is_some_and(|v| v == "1"))
}

/// Why a submission of mode 2 is sent by the line's thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Keep {
    /// Fills made beside the submission (`VICTORY_TEAM_FAST=1`).
    Beside = 0,
    /// Fills put off to the card's time (`VICTORY_LATE_FILLS=1`).
    PutOff = 1,
    /// No memory of its own for its sends.
    OwnNone = 2,
}

/// Whether a submission that would be published is kept in the line,
/// known before its take (fills left for later):
/// the first reason that holds.
pub(crate) fn keep_before_take(beside: bool, put_off: bool) -> Option<Keep> {
    if put_off {
        Some(Keep::PutOff)
    } else if beside {
        Some(Keep::Beside)
    } else {
        None
    }
}

/// After the take: kept when it has bytes to send and no memory of its own
/// for them ([`Keep::OwnNone`]).
pub(crate) fn keep_after_take(own_none_with_bytes: bool) -> Option<Keep> {
    own_none_with_bytes.then_some(Keep::OwnNone)
}

/// Of two byte strings of the same length: the first offset that differs,
/// and how many differ.
pub(crate) fn differing(was: &[u8], now: &[u8]) -> Option<(usize, usize)> {
    let mut first = None;
    let mut n = 0;
    for (i, (a, b)) in was.iter().zip(now).enumerate() {
        if a != b {
            first.get_or_insert(i);
            n += 1;
        }
    }
    first.map(|f| (f, n))
}

/// `VICTORY_SPLIT_CHECK=1`, case 2: the bytes `now` read from copy `i` of a
/// take at offset `at` (whose copy begins at title address `start`), against
/// what its CPU side held at the take (`sides`: copy index, offset, bytes).
pub(crate) fn side_check(sides: &[(usize, usize, Vec<u8>)], i: usize, start: usize, at: usize, now: &[u8], take: u64) {
    add(stat::CHECKED, 1);
    for (copy, from, was) in sides.iter().filter(|(copy, ..)| *copy == i) {
        let (lo, hi) = (at.max(*from), (at + now.len()).min(from + was.len()));
        if lo >= hi {
            continue;
        }
        if let Some((first, n)) = differing(&was[lo - from..hi - from], &now[lo - at..hi - at]) {
            let _ = copy;
            mismatch(stat::MISMATCH_SIDES, || {
                format!(
                    "{n} bytes sent up (take {take}, no memory of its own) were read after a later write: the copy at {start:#x}, \
                     first at title address {:#x}",
                    start + lo + first
                )
            });
        }
    }
}

/// Counters since the last line ([`maybe_line`]).
pub(crate) mod stat {
    pub(crate) const PUBLISHED: usize = 0;
    pub(crate) const KEPT: usize = 1; // .. +4 (by `Keep`)
    pub(crate) const BEFORES_LATE: usize = 5;
    pub(crate) const PREP_US: usize = 6;
    pub(crate) const SENDER_US: usize = 7;
    pub(crate) const SUBMISSIONS: usize = 8;
    pub(crate) const CHECKED: usize = 9;
    pub(crate) const MISMATCH_SENDS: usize = 10;
    pub(crate) const MISMATCH_SIDES: usize = 11;
    pub(crate) const MISMATCH_FILLS: usize = 12;
    pub(crate) const DROPPED_FILLS: usize = 13;
    pub(crate) const WAITED_SENT_US: usize = 15;
    pub(crate) const PAIRS: usize = 16;
    pub(crate) const DISJOINT: usize = 17;
    pub(crate) const BY_COPIES: usize = 18;
    pub(crate) const BY_TITLE: usize = 19;
    pub(crate) const BY_UNKNOWN: usize = 20;
    pub(crate) const PAIRABLE_US: usize = 21;
    pub(crate) const N: usize = 22;
}

pub(crate) static STATS: [AtomicU64; stat::N] = [const { AtomicU64::new(0) }; stat::N];

pub(crate) fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

/// A mismatch the check found: logged at once (the first 20 of each kind,
/// then every 100th), counted.
pub(crate) fn mismatch(kind: usize, what: impl FnOnce() -> String) {
    static SAID: [AtomicU64; stat::N] = [const { AtomicU64::new(0) }; stat::N];
    add(kind, 1);
    let n = SAID[kind].fetch_add(1, Ordering::Relaxed);
    if n < 20 || n.is_multiple_of(100) {
        tracing::warn!(frame = crate::frame::current(), "split check (VICTORY_SPLIT_CHECK): {}", what());
    }
}

/// Every 600 frames, on the line's thread: what ran where, the ms moved off
/// it, what the check found, and the lane pairs.
pub(crate) fn maybe_line() {
    const EVERY: u64 = 600;
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    if last == 0 {
        LAST.store(frame.max(1), Ordering::Relaxed);
        return;
    }
    if frame < last + EVERY || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let frames = (frame - last) as f64;
    let s: [f64; stat::N] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mode = if on() { 2 } else if super::split_send() { 1 } else { 0 };
    tracing::info!(
        "submission split per frame over {frames:.0} frames (VICTORY_SUBMIT_SPLIT={mode}): {:.1} submissions, {:.1} published, \
         {:.2} kept on the line's thread (fills beside {:.2}, fills put off {:.2}, no own send memory {:.2}); the line's thread prepared {:.1} ms, the sender worked {:.1} ms (moved off the line's thread), {:.1} ms \
         waited for it; {:.2} reads of copies' hashes made after their take (held to the take with mode 2)",
        s[stat::SUBMISSIONS],
        s[stat::PUBLISHED],
        (0..=Keep::OwnNone as usize).map(|k| s[stat::KEPT + k]).sum::<f64>(),
        s[stat::KEPT + Keep::Beside as usize],
        s[stat::KEPT + Keep::PutOff as usize],
        s[stat::KEPT + Keep::OwnNone as usize],
        s[stat::PREP_US] / 1000.0,
        s[stat::SENDER_US] / 1000.0,
        s[stat::WAITED_SENT_US] / 1000.0,
        s[stat::BEFORES_LATE],
    );
    if check() {
        tracing::info!(
            "split check per frame (VICTORY_SPLIT_CHECK=1): {:.1} published submissions checked; mismatches: sends {:.2}, CPU sides \
             read late {:.2}, fills {:.2}; fills never made {:.2}, reads of hashes \
             made after their take {:.2}",
            s[stat::CHECKED],
            s[stat::MISMATCH_SENDS],
            s[stat::MISMATCH_SIDES],
            s[stat::MISMATCH_FILLS],
            s[stat::DROPPED_FILLS],
            s[stat::BEFORES_LATE],
        );
    }
    if lane_pairs() {
        tracing::info!(
            "lane pairs per frame (VICTORY_LANE_PAIRS=1): {:.1} pairs of submissions next to each other, {:.1} disjoint; the others \
             conflict by a shared copy {:.1}, by title memory written {:.1}, by a wait or a step on the card {:.1}; up to {:.1} ms of \
             preparing a second lane could take (the shorter of each disjoint pair, pairs not overlapping)",
            s[stat::PAIRS],
            s[stat::DISJOINT],
            s[stat::BY_COPIES],
            s[stat::BY_TITLE],
            s[stat::BY_UNKNOWN],
            s[stat::PAIRABLE_US] / 1000.0,
        );
    }
}

/// What one submission's preparing reads and writes, for two lanes
/// ([`lane_pairs`]).
///
/// `copies`: the host copies (and texture stagings) it refreshes, or whose
/// ranges its shaders write (by address, sorted, once each): a refresh
/// reads title memory and writes the copy's CPU side and its dirty ranges,
/// which the next take sends; two submissions with one in common conflict,
/// reads or writes alike. `title_reads`: it reads title memory outside its
/// refreshes (fills, host work, planes). `title_writes`: a step writes title
/// memory (the title's buffer copies, placed copies, work that may write
/// it): every other preparing reads title memory, so it conflicts with any
/// that reads any. `unknown`: it waited for flights or settled them, or has
/// steps done on the card (planned against the line of flights, which the
/// other lane changes): it is not told apart, and conflicts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Touch {
    pub(crate) copies: Vec<usize>,
    pub(crate) title_reads: bool,
    pub(crate) title_writes: bool,
    pub(crate) unknown: bool,
}

/// Why two submissions cannot be prepared side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Conflict {
    Unknown,
    TitleMemory,
    Copies,
}

impl Touch {
    pub(crate) fn seal(mut self) -> Self {
        self.copies.sort_unstable();
        self.copies.dedup();
        self
    }

    fn reads_title(&self) -> bool {
        self.title_reads || self.title_writes || !self.copies.is_empty()
    }
}

/// Whether `a` and `b` may be prepared side by side, or why not. Symmetric.
pub(crate) fn conflict(a: &Touch, b: &Touch) -> Option<Conflict> {
    if a.unknown || b.unknown {
        return Some(Conflict::Unknown);
    }
    if (a.title_writes && b.reads_title()) || (b.title_writes && a.reads_title()) {
        return Some(Conflict::TitleMemory);
    }
    // Both sorted: one walk.
    let (mut i, mut j) = (0, 0);
    while i < a.copies.len() && j < b.copies.len() {
        match a.copies[i].cmp(&b.copies[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return Some(Conflict::Copies),
        }
    }
    None
}

/// The previous submission's touch and preparing time, and whether it is
/// taken by a pair already (pairs do not overlap for the ms bound).
static LAST_TOUCH: std::sync::Mutex<Option<(Touch, u64, bool)>> = std::sync::Mutex::new(None);

/// One submission prepared (its touch and its preparing time, microseconds):
/// counted against the one before it.
pub(crate) fn note_pair(touch: Touch, us: u64) {
    let mut last = LAST_TOUCH.lock().unwrap_or_else(|e| e.into_inner());
    let paired = match last.as_ref() {
        Some((before, before_us, before_paired)) => {
            add(stat::PAIRS, 1);
            match conflict(before, &touch) {
                None => {
                    add(stat::DISJOINT, 1);
                    if !before_paired {
                        add(stat::PAIRABLE_US, (*before_us).min(us));
                        true
                    } else {
                        false
                    }
                }
                Some(Conflict::Copies) => {
                    add(stat::BY_COPIES, 1);
                    false
                }
                Some(Conflict::TitleMemory) => {
                    add(stat::BY_TITLE, 1);
                    false
                }
                Some(Conflict::Unknown) => {
                    add(stat::BY_UNKNOWN, 1);
                    false
                }
            }
        }
        None => false,
    };
    *last = Some((touch, us, paired));
}

/// The two-lane order (the design of `VICTORY_TWO_LANES`, not run yet): the
/// title's submissions come in order 1, 2, 3, ...; each is given its fence
/// value and its place in the line of flights when it is taken, in that
/// order, before either lane prepares it. A submission goes to the second
/// lane only if it is disjoint from every one being prepared or prepared
/// and not yet published; else it waits for the first lane. Publishing (and
/// so sending) is in title order whatever lane finishes first: a submission
/// is published only after every earlier one.
///
/// Given the touches in title order, which go to the second lane (true),
/// with at most two in preparing at once.
#[cfg_attr(not(test), allow(dead_code))] // (the design's; checked by the tests)
pub(crate) fn lanes(touches: &[Touch]) -> Vec<bool> {
    let mut out = Vec::with_capacity(touches.len());
    let mut i = 0;
    while i < touches.len() {
        out.push(false);
        if i + 1 < touches.len() && conflict(&touches[i], &touches[i + 1]).is_none() {
            out.push(true);
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

/// Fence values for submissions in title order, whatever order their
/// preparing ends in: `ends` is the order the lanes finished them (indices);
/// the value each is given is its title place, and publishing waits for
/// every earlier one. Returns the order they are published in.
#[cfg_attr(not(test), allow(dead_code))] // (the design's; checked by the tests)
pub(crate) fn publish_order(ends: &[usize]) -> Vec<usize> {
    let mut done = vec![false; ends.len()];
    let mut next = 0;
    let mut out = Vec::with_capacity(ends.len());
    for &e in ends {
        done[e] = true;
        while next < done.len() && done[next] {
            out.push(next);
            next += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(copies: &[usize], reads: bool, writes: bool) -> Touch {
        Touch { copies: copies.to_vec(), title_reads: reads, title_writes: writes, unknown: false }.seal()
    }

    #[test]
    fn disjoint_copies_do_not_conflict() {
        assert_eq!(conflict(&t(&[1, 5, 9], true, false), &t(&[2, 6], true, false)), None);
    }

    #[test]
    fn a_shared_copy_conflicts_reads_or_writes() {
        assert_eq!(conflict(&t(&[9, 1, 5], false, false), &t(&[7, 5], false, false)), Some(Conflict::Copies));
    }

    #[test]
    fn title_writes_conflict_with_any_reader() {
        assert_eq!(conflict(&t(&[], false, true), &t(&[3], false, false)), Some(Conflict::TitleMemory));
        assert_eq!(conflict(&t(&[3], false, false), &t(&[], true, true)), Some(Conflict::TitleMemory));
        // Two that read nothing at all: no conflict.
        assert_eq!(conflict(&t(&[], false, true), &t(&[], false, false)), None);
    }

    #[test]
    fn unknown_always_conflicts() {
        let mut u = t(&[], false, false);
        u.unknown = true;
        assert_eq!(conflict(&u, &t(&[], false, false)), Some(Conflict::Unknown));
        assert_eq!(conflict(&t(&[], false, false), &u), Some(Conflict::Unknown));
    }

    #[test]
    fn conflict_is_symmetric() {
        let all = [t(&[1], false, false), t(&[1, 2], true, false), t(&[], false, true), t(&[3], true, true), t(&[], false, false)];
        for a in &all {
            for b in &all {
                assert_eq!(conflict(a, b), conflict(b, a));
            }
        }
    }

    #[test]
    fn lanes_pair_only_disjoint_neighbours_and_never_three() {
        let touches = [t(&[1], false, false), t(&[2], false, false), t(&[2], false, false), t(&[2], false, false), t(&[4], false, false)];
        // 1|2 pair, 3 alone (shares 2 with 4), 4|5 pair.
        assert_eq!(lanes(&touches), vec![false, true, false, false, true]);
    }

    #[test]
    fn publishing_follows_title_order_whatever_ends_first() {
        assert_eq!(publish_order(&[1, 0, 2]), vec![0, 1, 2]);
        assert_eq!(publish_order(&[0, 2, 1, 3]), vec![0, 1, 2, 3]);
        assert_eq!(publish_order(&[3, 2, 1, 0]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn kept_reasons_in_order() {
        assert_eq!(keep_before_take(false, false), None);
        assert_eq!(keep_before_take(true, false), Some(Keep::Beside));
        assert_eq!(keep_before_take(true, true), Some(Keep::PutOff));
        assert_eq!(keep_after_take(false), None);
        assert_eq!(keep_after_take(true), Some(Keep::OwnNone));
    }

    #[test]
    fn kept_counters_do_not_overlap_the_others() {
        const {
            assert!(stat::KEPT + Keep::OwnNone as usize == 3);
            assert!(4 < stat::BEFORES_LATE);
        }
    }

    #[test]
    fn differing_bytes() {
        assert_eq!(differing(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(differing(&[1, 2, 3, 4], &[1, 9, 3, 8]), Some((1, 2)));
    }

    #[test]
    fn pairs_counted_without_overlap() {
        for s in &STATS {
            s.store(0, Ordering::Relaxed);
        }
        *LAST_TOUCH.lock().unwrap() = None;
        note_pair(t(&[1], false, false), 10);
        note_pair(t(&[2], false, false), 4);
        note_pair(t(&[3], false, false), 7);
        note_pair(t(&[3], false, false), 7);
        assert_eq!(STATS[stat::PAIRS].load(Ordering::Relaxed), 3);
        assert_eq!(STATS[stat::DISJOINT].load(Ordering::Relaxed), 2);
        assert_eq!(STATS[stat::BY_COPIES].load(Ordering::Relaxed), 1);
        // (1,2) taken: 4; (2,3) disjoint but 2 is paired already.
        assert_eq!(STATS[stat::PAIRABLE_US].load(Ordering::Relaxed), 4);
    }
}
