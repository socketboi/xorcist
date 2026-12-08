//! The submitting thread's write-watch asking: what it costs (a counter line
//! every 600 frames, in every build), and the askings made ahead of it on a
//! helper thread for the submissions waiting in the line
//! (`VICTORY_ASK_LINE=1`; off by default).
//!
//! # Asking ahead in the line
//!
//! Every submission asks the kernel once, when it is prepared, which pages
//! of what its lists refresh the title wrote ([`crate::watch::ask_once`]).
//! The line holds some ten submissions on average, and the thread that
//! prepares them is the one the card waits for. With the switch, a helper
//! thread asks for the submissions already waiting, while the one before
//! them is prepared ([`crate::watch::pre_ask`]), and each answer is kept
//! with the line's numbers of the submissions it was asked for. The
//! submission's own asking then asks only what no answer covers.
//!
//! Why an answer made early is as good as one made at the preparing:
//!
//! 1. The pages it found written are in the journal under a number of their
//!    own, drawn when they were noted (as every asking's are): a copy that
//!    took a page before that note took it under a lower number, and takes
//!    it again. Nothing the kernel reset is lost.
//! 2. It is made only after the submission was put in the line, so after
//!    every write of the title's that the submission's lists read (the
//!    title writes what a list reads before it submits it, the rule the
//!    asking at the preparing stands on, [`crate::watch::once`]). Writes the
//!    title makes later are for later submissions: their bits stay set in
//!    the kernel and the next asking finds them, as writes made during a
//!    preparing are today.
//! 3. A submission behind a wait in its queue (a fence or a memory value)
//!    may read what the title writes before it meets the wait, after it was
//!    put in the line: nothing behind a wait, or behind work whose parts are
//!    not known yet, is asked ahead ([`crate::queue`]'s look at the line).
//! 4. Our own writes into title memory between the answer and the
//!    preparing (landings of what shaders wrote, the title's buffer copies
//!    done by our steps, mappings changed) are logged with write epochs
//!    ([`crate::watch::record_write_epoch`], on with this switch): the
//!    pieces they touch are asked again at the preparing, and only those.
//!    Where the log cannot tell (it ran over, or an epoch was taken with no
//!    range: memory freed whole), the answer is not used at all.
//! 5. A preparing that waited for flights or settled them first asks
//!    everything itself (what landed there is written title memory), as
//!    `VICTORY_ASK_FIRST` does.
//!
//! A refresh that came out stale would show as geometry or lights missing
//! for a frame: these five rules are what keeps it from happening, and the
//! unit tests below hold the covering and the re-asking to them.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex};

/// `VICTORY_ASK_LINE=1`: ask ahead for the submissions in the line. Not with
/// `VICTORY_SUBMIT_PIPE` or `VICTORY_ASK_FIRST`, which move the same asking
/// elsewhere.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_ASK_LINE").is_some_and(|v| v == "1");
        let on = asked && !crate::host::watch_pipe::on() && !crate::watch::first() && crate::watch::once();
        if asked {
            tracing::info!(on, "write-watch askings made ahead for the submissions in the line (VICTORY_ASK_LINE=1; not with VICTORY_SUBMIT_PIPE or VICTORY_ASK_FIRST)");
        }
        on
    })
}

thread_local! {
    /// The line's number of the submission this thread prepares, plus one
    /// (0: none, or one of no line's: a submission prepared on a title's
    /// thread never takes an answer).
    static SERVING: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether the submission being prepared asks for itself whatever was
    /// asked ahead (it waited for flights or settled them: rule 5).
    static FRESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The line begins (`Some`) or ends (`None`) the submission numbered so, on
/// this thread.
pub(crate) fn serving(number: Option<u64>) {
    SERVING.with(|s| s.set(number.map_or(0, |n| n + 1)));
}

pub(crate) fn fresh(yes: bool) {
    FRESH.with(|f| f.set(yes));
}

/// Whether the submission being prepared was told to ask fresh (rule 5),
/// while it is one of the line's.
pub(crate) fn fresh_now() -> bool {
    SERVING.with(std::cell::Cell::get) != 0 && FRESH.with(std::cell::Cell::get)
}

/// An answer asked ahead: the line's numbers it was asked for, the pages
/// (64 KiB, merged) it asked, and the write epoch before it asked.
#[derive(Clone, Debug)]
pub(crate) struct Answer {
    pub numbers: Vec<u64>,
    pub pages: Vec<(usize, usize)>,
    pub epoch: u64,
}

/// The answers kept, newest last; at most [`KEPT`].
static ANSWERS: Mutex<std::collections::VecDeque<Answer>> = Mutex::new(std::collections::VecDeque::new());
const KEPT: usize = 64;

/// The numbers already asked for (so the helper asks for each once).
static ASKED_FOR: Mutex<u64> = Mutex::new(0);

/// Of sorted, merged `pieces` (64 KiB pages), those covered by `covered`
/// (sorted, merged) and not touched by `rewritten` (sorted, merged): the
/// pieces left to ask, and the pieces covered.
pub(crate) fn split_covered(
    pieces: &[(usize, usize)],
    covered: &[(usize, usize)],
    rewritten: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let inside = |ranges: &[(usize, usize)], first: usize, last: usize| {
        let i = ranges.partition_point(|&(_, end)| end <= first);
        ranges.get(i).is_some_and(|&(start, end)| start <= first && last <= end)
    };
    let touches = |ranges: &[(usize, usize)], first: usize, last: usize| {
        let i = ranges.partition_point(|&(_, end)| end <= first);
        ranges.get(i).is_some_and(|&(start, _)| start < last)
    };
    let (mut ask, mut held) = (Vec::new(), Vec::new());
    for &(first, last) in pieces {
        if inside(covered, first, last) && !touches(rewritten, first, last) {
            held.push((first, last));
        } else {
            ask.push((first, last));
        }
    }
    (ask, held)
}

/// How many of `pieces` lie inside `covered` (sorted, merged): of the
/// pieces left to ask, those an answer held but our writes since touched.
pub(crate) fn inside_count(pieces: &[(usize, usize)], covered: &[(usize, usize)]) -> usize {
    pieces
        .iter()
        .filter(|&&(first, last)| {
            let i = covered.partition_point(|&(_, end)| end <= first);
            covered.get(i).is_some_and(|&(start, end)| start <= first && last <= end)
        })
        .count()
}

/// `ranges` (bytes) as merged 64 KiB pages.
pub(crate) fn pages_of(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const PAGE: usize = 64 << 10;
    let mut pages: Vec<(usize, usize)> =
        ranges.iter().filter(|r| r.0 < r.1).map(|&(a, b)| (a / PAGE, b.div_ceil(PAGE))).collect();
    pages.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for (a, b) in pages {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// What the answers kept for the submission being prepared cover, and what
/// our writes since touch: `None` if none is there to use (or rule 5).
/// `since` gives the byte ranges written after an epoch, `None` where the
/// log cannot tell (rule 4).
pub(crate) fn covered_now(
    since: impl Fn(u64) -> Option<Vec<(usize, usize)>>,
) -> Option<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
    let serving = SERVING.with(std::cell::Cell::get);
    if serving == 0 || FRESH.with(std::cell::Cell::get) {
        return None;
    }
    let number = serving - 1;
    let answers: Vec<Answer> = {
        let mut kept = ANSWERS.lock().unwrap_or_else(|e| e.into_inner());
        // (Those of submissions already prepared go.)
        kept.retain(|a| a.numbers.iter().any(|&n| n >= number));
        kept.iter().filter(|a| a.numbers.contains(&number)).cloned().collect()
    };
    if answers.is_empty() {
        return None;
    }
    let (mut covered, mut rewritten) = (Vec::new(), Vec::new());
    for answer in answers {
        let Some(written) = since(answer.epoch) else {
            STATS[UNTOLD].fetch_add(1, Relaxed);
            continue;
        };
        covered.extend(answer.pages);
        rewritten.extend(pages_of(&written));
    }
    if covered.is_empty() {
        return None;
    }
    Some((merge(covered), merge(rewritten)))
}

fn merge(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Told by the line when what it holds changed: the helper looks.
static WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

/// The line moved (a submission begins): the helper looks at what waits.
pub(crate) fn line_moved() {
    if !on() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-line".into()).spawn(helper);
    });
    *WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    WAKE.1.notify_one();
}

/// The submissions asked ahead at most, past the one being prepared.
const AHEAD: usize = 6;

fn helper() {
    crate::cores::keep_on_fast_cores("victory-ask-line");
    let mut seen = 0u64;
    loop {
        {
            let mut told = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            while *told == seen {
                told = WAKE.1.wait(told).unwrap_or_else(|e| e.into_inner());
            }
            seen = *told;
        }
        let _ = std::panic::catch_unwind(ask_waiting);
    }
}

/// Asks for the submissions waiting in the line that may be asked for and
/// were not.
fn ask_waiting() {
    let after = *ASKED_FOR.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = crate::queue::waiting_ranges(after, AHEAD);
    let Some(&(last, _)) = waiting.last() else {
        return;
    };
    let numbers: Vec<u64> = waiting.iter().map(|w| w.0).collect();
    let ranges: Vec<(usize, usize)> = waiting.into_iter().flat_map(|w| w.1).collect();
    {
        let mut asked = ASKED_FOR.lock().unwrap_or_else(|e| e.into_inner());
        *asked = (*asked).max(last + 1);
    }
    if ranges.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let Some((pages, epoch)) = crate::watch::pre_ask(&ranges) else {
        return;
    };
    STATS[HELPER_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    STATS[HELPER_ASKINGS].fetch_add(1, Relaxed);
    STATS[HELPER_SUBMISSIONS].fetch_add(numbers.len() as u64, Relaxed);
    let mut kept = ANSWERS.lock().unwrap_or_else(|e| e.into_inner());
    if kept.len() >= KEPT {
        kept.pop_front();
    }
    kept.push_back(Answer { numbers, pages, epoch });
}

/// Counters, taken by [`line`].
pub(crate) static STATS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
/// The submitting thread's askings ([`crate::watch::ask_once_direct`]):
/// calls of it, nanoseconds in all.
pub(crate) const ONCE_CALLS: usize = 0;
pub(crate) const ONCE_NS: usize = 1;
/// Of those: kernel calls, refused, 64 KiB pages walked, 4 KiB pages found
/// written, nanoseconds in the kernel.
pub(crate) const KERNEL_CALLS: usize = 2;
pub(crate) const KERNEL_REFUSED: usize = 3;
pub(crate) const KERNEL_PAGES: usize = 4;
pub(crate) const KERNEL_FOUND: usize = 5;
pub(crate) const KERNEL_NS: usize = 6;
/// Reservation probes (`VirtualQuery` and a look at the write watch), the
/// queries of the walks over an allocation's regions, nanoseconds.
pub(crate) const PROBES: usize = 7;
pub(crate) const PROBE_QUERIES: usize = 8;
pub(crate) const PROBE_NS: usize = 9;
/// Pieces and runs asked.
pub(crate) const PIECES: usize = 10;
pub(crate) const RUNS: usize = 11;
/// Waiting for another thread's asking of the same pages.
pub(crate) const HOLD_NS: usize = 12;
/// The helper's: askings, submissions they were for, nanoseconds; its
/// kernel calls and their nanoseconds.
pub(crate) const HELPER_ASKINGS: usize = 13;
pub(crate) const HELPER_SUBMISSIONS: usize = 14;
pub(crate) const HELPER_NS: usize = 15;
pub(crate) const HELPER_KERNEL_CALLS: usize = 16;
pub(crate) const HELPER_KERNEL_NS: usize = 17;
/// At the preparing: pieces held by an answer, pieces asked again for our
/// writes since, answers the write log could not vouch for.
pub(crate) const HELD: usize = 18;
pub(crate) const REASKED: usize = 19;
pub(crate) const UNTOLD: usize = 20;
/// Preparings that used an answer, and those told to ask fresh (rule 5).
pub(crate) const USED: usize = 21;
pub(crate) const FRESH_ASKS: usize = 22;
/// Refreshes looked at as they are put among the pending ones
/// (`VICTORY_REFRESH_ADD_SIFT`), left out so, nanoseconds of the looks.
pub(crate) const ADD_CHECKED: usize = 23;
pub(crate) const ADD_SKIPPED: usize = 24;
pub(crate) const ADD_NS: usize = 25;

thread_local! {
    /// Whose asking the kernel calls on this thread are counted for: 0
    /// none, 1 the submitting thread's, 2 the helper's.
    static METERED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Counts what this thread asks, for `whose` (1: the submission's, 2: the
/// helper's), until dropped.
pub(crate) struct Metered(u8);

impl Metered {
    pub(crate) fn new(whose: u8) -> Metered {
        Metered(METERED.with(|m| m.replace(whose)))
    }
}

impl Drop for Metered {
    fn drop(&mut self) {
        METERED.with(|m| m.set(self.0));
    }
}

/// A kernel asking on this thread: `pages` walked, `found` written (`None`:
/// refused), `ns`.
pub(crate) fn kernel(pages: u64, found: Option<u64>, ns: u64) {
    match METERED.with(std::cell::Cell::get) {
        1 => {
            STATS[KERNEL_CALLS].fetch_add(1, Relaxed);
            STATS[KERNEL_NS].fetch_add(ns, Relaxed);
            STATS[KERNEL_PAGES].fetch_add(pages, Relaxed);
            match found {
                Some(found) => {
                    STATS[KERNEL_FOUND].fetch_add(found, Relaxed);
                    crate::askcost::sample(pages, found, ns);
                }
                None => {
                    STATS[KERNEL_REFUSED].fetch_add(1, Relaxed);
                }
            }
        }
        2 => {
            STATS[HELPER_KERNEL_CALLS].fetch_add(1, Relaxed);
            STATS[HELPER_KERNEL_NS].fetch_add(ns, Relaxed);
            if let Some(found) = found {
                crate::askcost::sample(pages, found, ns);
            }
        }
        _ => {}
    }
}

/// Whose asking this thread's kernel calls are counted for (0 none, 1 the
/// submitting thread's, 2 the line's helper's, 3 the resetter's of
/// [`crate::askfast`]).
pub(crate) fn metered() -> u8 {
    METERED.with(std::cell::Cell::get)
}

/// Adds `n` to counter `i` if this thread's asking is the submission's.
pub(crate) fn add(i: usize, n: u64) {
    if METERED.with(std::cell::Cell::get) == 1 {
        STATS[i].fetch_add(n, Relaxed);
    }
}

/// A reservation probe on this thread: `queries` region queries, `ns`.
pub(crate) fn probe(queries: u64, ns: u64) {
    if METERED.with(std::cell::Cell::get) == 1 {
        STATS[PROBES].fetch_add(1, Relaxed);
        STATS[PROBE_QUERIES].fetch_add(queries, Relaxed);
        STATS[PROBE_NS].fetch_add(ns, Relaxed);
    }
}

/// Frames since the last line.
static FRAMES: Mutex<f64> = Mutex::new(0.0);

/// Called with each frame-rate line: every 600 frames, the line of the
/// submitting thread's asking.
pub(crate) fn line(frames: f64) {
    {
        let mut since = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *since += frames;
        if *since < 600.0 {
            return;
        }
        let all = *since;
        *since = 0.0;
        drop(since);
        print(all);
    }
}

fn print(frames: f64) {
    let s: [f64; 32] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed) as f64);
    let ms = |ns: f64| ns / 1e6 / frames;
    let per = |n: f64| n / frames;
    let (cost, samples) = crate::askcost::now();
    tracing::info!(
        "the submitting thread's write-watch asking per frame, over {frames:.0} frames: {:.2} ms in {:.1} askings; \
         in the kernel {:.2} ms, {:.1} calls ({:.1} refused), {:.0} pages of 64 KiB walked, {:.0} of 4 KiB found written; \
         reservations probed {:.1} times, {:.0} region queries, {:.2} ms; {:.0} pieces in {:.1} runs; {:.2} ms waiting \
         for other threads' askings of the same pages. Cost fitted from {samples} askings: {:.1} us a call, {:.3} us a \
         page walked, {:.3} us a page found written, {:.3} written a page (join gap {} pages; VICTORY_ASK_JOIN_COST {}; \
         VICTORY_RES_BOUNDED {}). Asked ahead in the line (VICTORY_ASK_LINE {}): {:.1} askings for {:.1} submissions, \
         {:.2} ms on the helper ({:.2} ms in {:.1} kernel calls); at the preparing {:.1} pieces held by them, {:.1} asked \
         again for our writes since, {:.1} answers the write log could not vouch for, {:.1} preparings used one, {:.1} \
         asked fresh after flights. Refreshes looked at as they were put among the pending (VICTORY_REFRESH_ADD_SIFT {}):          {:.0}, {:.0} of them left out, {:.2} ms looking",
        ms(s[ONCE_NS]),
        per(s[ONCE_CALLS]),
        ms(s[KERNEL_NS]),
        per(s[KERNEL_CALLS]),
        per(s[KERNEL_REFUSED]),
        per(s[KERNEL_PAGES]),
        per(s[KERNEL_FOUND]),
        per(s[PROBES]),
        per(s[PROBE_QUERIES]),
        ms(s[PROBE_NS]),
        per(s[PIECES]),
        per(s[RUNS]),
        ms(s[HOLD_NS]),
        cost.call / 1e3,
        cost.page / 1e3,
        cost.found / 1e3,
        cost.density,
        cost.gap(crate::askcost::MOST),
        if crate::askcost::on() { "on" } else { "off" },
        if crate::watch::res_bounded() { "on" } else { "off" },
        if on() { "on" } else { "off" },
        per(s[HELPER_ASKINGS]),
        per(s[HELPER_SUBMISSIONS]),
        ms(s[HELPER_NS]),
        ms(s[HELPER_KERNEL_NS]),
        per(s[HELPER_KERNEL_CALLS]),
        per(s[HELD]),
        per(s[REASKED]),
        per(s[UNTOLD]),
        per(s[USED]),
        per(s[FRESH_ASKS]),
        if crate::host::add_sift_on() { "on" } else { "off" },
        per(s[ADD_CHECKED]),
        per(s[ADD_SKIPPED]),
        ms(s[ADD_NS]),
    );
    tracing::info!("the submitting thread's write-watch asking per frame, over {frames:.0} frames, continued: {}", crate::askfast::line_part(frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_inside_an_answer_and_untouched_is_held() {
        let pieces = [(10, 12), (20, 30), (40, 41)];
        let covered = [(0, 15), (20, 30)];
        let (ask, held) = split_covered(&pieces, &covered, &[]);
        assert_eq!(held, vec![(10, 12), (20, 30)]);
        assert_eq!(ask, vec![(40, 41)]);
    }

    #[test]
    fn a_piece_only_partly_covered_is_asked_whole() {
        let (ask, held) = split_covered(&[(10, 20)], &[(0, 15)], &[]);
        assert_eq!(ask, vec![(10, 20)]);
        assert!(held.is_empty());
        // Covered by two answers that touch: merged first, it is held.
        let covered = merge(vec![(0, 15), (15, 25)]);
        let (ask, held) = split_covered(&[(10, 20)], &covered, &[]);
        assert!(ask.is_empty());
        assert_eq!(held, vec![(10, 20)]);
    }

    #[test]
    fn our_writes_since_the_answer_send_only_the_pieces_they_touch_back_to_the_kernel() {
        let pieces = [(10, 12), (20, 30), (40, 41)];
        let covered = [(0, 50)];
        // A landing at page 25, and one past everything.
        let rewritten = [(25, 26), (60, 61)];
        let (ask, held) = split_covered(&pieces, &covered, &rewritten);
        assert_eq!(ask, vec![(20, 30)]);
        assert_eq!(held, vec![(10, 12), (40, 41)]);
        // A write that only touches a piece's last page.
        let (ask, _) = split_covered(&[(10, 12)], &covered, &[(11, 13)]);
        assert_eq!(ask, vec![(10, 12)]);
        // One that ends where the piece begins does not touch it.
        let (ask, _) = split_covered(&[(10, 12)], &covered, &[(8, 10)]);
        assert!(ask.is_empty());
    }

    #[test]
    fn the_pieces_asked_again_are_counted_apart_from_those_never_covered() {
        let covered = [(0, 50)];
        let (ask, _) = split_covered(&[(10, 12), (20, 30), (60, 61)], &covered, &[(25, 26)]);
        assert_eq!(ask, vec![(20, 30), (60, 61)]);
        assert_eq!(inside_count(&ask, &covered), 1);
    }

    #[test]
    fn byte_ranges_become_the_pages_they_touch() {
        const PAGE: usize = 64 << 10;
        assert_eq!(pages_of(&[(PAGE + 1, PAGE + 2)]), vec![(1, 2)]);
        assert_eq!(pages_of(&[(PAGE - 1, PAGE + 1)]), vec![(0, 2)]);
        assert_eq!(pages_of(&[(3 * PAGE, 4 * PAGE), (4 * PAGE, 5 * PAGE), (9, 9)]), vec![(3, 5)]);
    }

    /// The answers are matched to the submission by the line's number, and
    /// one the log cannot vouch for (rule 4) or a preparing that settled
    /// flights (rule 5) uses none. (One test: the state is global.)
    #[test]
    fn answers_go_to_their_own_submission_and_fail_closed() {
        ANSWERS.lock().unwrap().clear();
        ANSWERS.lock().unwrap().push_back(Answer { numbers: vec![7, 8], pages: vec![(0, 10)], epoch: 5 });
        ANSWERS.lock().unwrap().push_back(Answer { numbers: vec![9], pages: vec![(20, 30)], epoch: 6 });
        let none = |_| Some(Vec::new());
        serving(None);
        assert!(covered_now(none).is_none());
        serving(Some(8));
        let (covered, rewritten) = covered_now(none).unwrap();
        assert_eq!(covered, vec![(0, 10)]);
        assert!(rewritten.is_empty());
        // A landing since epoch 5.
        let landed = |ep: u64| (ep <= 5).then(|| vec![(3 * (64 << 10), 3 * (64 << 10) + 8)]);
        let (_, rewritten) = covered_now(landed).unwrap();
        assert_eq!(rewritten, vec![(3, 4)]);
        // The log ran over: the answer is not used.
        assert!(covered_now(|_| None).is_none());
        // Rule 5.
        fresh(true);
        assert!(covered_now(none).is_none());
        fresh(false);
        // A submission no answer was asked for.
        serving(Some(10));
        assert!(covered_now(none).is_none());
        // Answers of submissions prepared already were let go on the way.
        assert!(ANSWERS.lock().unwrap().is_empty());
        serving(None);
    }
}
