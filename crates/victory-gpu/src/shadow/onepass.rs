//! One pass for what goes up (`VICTORY_SEND_ONEPASS=1`; off by default,
//! `check` to run both passes and compare).
//!
//! Without it the bytes the title's CPU changed move twice before they reach
//! the card: the refresh reads title memory into a copy's CPU side, and
//! [`crate::host`]'s send (`send::take`) reads the CPU side again into the
//! submission's send memory. With it the send memory is had before the
//! refreshes (a window, [`open`]), and each refresh that writes a changed run
//! into a CPU side also writes it, from the same read of title memory, into
//! the window: as bytes ([`Record::Bytes`]) or, for runs of a few words, as
//! pairs of offset and word ([`Record::Pairs`]), as `send` has them. The
//! take then only plans: what the records hold goes as it is, the rest (what
//! other writers put into the CPU sides: merges under flights' writes,
//! placed copies, the relay's merges) is taken out of the CPU sides as
//! before, into the window behind the records ([`plan_copy`]).
//!
//! What a record holds is what the CPU side holds at the take, so what goes
//! up is the same as before: every write to a CPU side while a window is
//! open either is a refresh that leaves a record (which replaces the records
//! it overlaps) or forgets the records it overlaps ([`Slot::forget`], after
//! its bytes are in). A record whose bytes were being written while such a
//! write came is not kept ([`Slot::insert`] looks at the writes noted since
//! it began).

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Runs up to this many bytes go as pairs (as `send` has it).
pub(crate) const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs (as
/// `send::short`).
pub(crate) fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    /// Both passes, compared byte for byte; the one pass's bytes go up.
    Check,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_SEND_ONEPASS").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "what goes up is written into the send memory by the refreshes (VICTORY_SEND_ONEPASS)");
        }
        mode
    })
}

pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    mode() != Mode::Off
}

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Exercises the emitter on the test thread without letting concurrent
/// runtime refreshes write into the test's synthetic send window.
#[cfg(test)]
pub(crate) fn force_on() -> impl Drop {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE.set(self.0);
        }
    }
    Restore(FORCE.replace(true))
}

/// Bytes of a run a refresh gathers before it writes them into the window:
/// they are still in the CPU's caches from the refresh's own write.
const FLUSH: usize = 256 << 10;

/// The window: send memory the refreshes write into, from `DATA`, `CAP`
/// bytes, the first `TOP` given out; `MIRROR` (check) a copy of it in the
/// PC's memory, or 0.
static OPEN: AtomicBool = AtomicBool::new(false);
/// Emitters that may write into the window ([`close`] waits for them).
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// The number of the last window opened.
static GEN: AtomicU64 = AtomicU64::new(0);
static DATA: AtomicUsize = AtomicUsize::new(0);
static CAP: AtomicUsize = AtomicUsize::new(0);
static TOP: AtomicUsize = AtomicUsize::new(0);
static MIRROR: AtomicUsize = AtomicUsize::new(0);

/// Opens a window of `cap` bytes at `data` (and its mirror at `mirror`, or
/// 0): the refreshes from here write into it. Its number.
///
/// # Safety
/// `data` (and `mirror`, if not 0) hold `cap` bytes, and stay until
/// [`close`] returns.
pub(crate) unsafe fn open(data: usize, cap: usize, mirror: usize) -> u64 {
    debug_assert!(!OPEN.load(Ordering::SeqCst));
    let number = GEN.fetch_add(1, Ordering::SeqCst) + 1;
    DATA.store(data, Ordering::SeqCst);
    CAP.store(cap, Ordering::SeqCst);
    TOP.store(0, Ordering::SeqCst);
    MIRROR.store(mirror, Ordering::SeqCst);
    OPEN.store(true, Ordering::SeqCst);
    number
}

pub(crate) fn is_open() -> bool {
    OPEN.load(Ordering::SeqCst)
}

/// A window closed: its number and the bytes given out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Closed {
    pub(crate) number: u64,
    pub(crate) top: usize,
}

/// Closes the window, once no refresh writes into it any more.
pub(crate) fn close() -> Option<Closed> {
    if !OPEN.swap(false, Ordering::SeqCst) {
        return None;
    }
    while ACTIVE.load(Ordering::SeqCst) != 0 {
        std::thread::yield_now();
    }
    Some(Closed {
        number: GEN.load(Ordering::SeqCst),
        top: TOP.load(Ordering::SeqCst),
    })
}

/// `len` bytes of the window at an offset aligned to `align`.
fn alloc(len: usize, align: usize) -> Option<usize> {
    let cap = CAP.load(Ordering::Relaxed);
    TOP.fetch_update(Ordering::AcqRel, Ordering::Acquire, |top| {
        let at = top.checked_next_multiple_of(align)?;
        (at.checked_add(len)? <= cap).then_some(at + len)
    })
    .ok()
    .map(|top| top.next_multiple_of(align))
}

/// `len` more bytes right behind `end`, if nothing was given out since.
fn extend(end: usize, len: usize) -> bool {
    end + len <= CAP.load(Ordering::Relaxed)
        && TOP
            .compare_exchange(end, end + len, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
}

/// What a refresh put into the window, at offsets of the copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Record {
    /// `[off, off + len)` at `mem`.
    Bytes { off: usize, len: usize, mem: usize },
    /// `words` pairs at `mem`, of `runs` (in order, each [`short`]).
    Pairs {
        mem: usize,
        words: u32,
        runs: Vec<(usize, usize)>,
    },
}

impl Record {
    fn overlaps(&self, from: usize, to: usize) -> bool {
        match self {
            Record::Bytes { off, len, .. } => *off < to && from < off + len,
            Record::Pairs { runs, .. } => {
                let first = runs.partition_point(|r| r.1 <= from);
                runs.get(first).is_some_and(|r| r.0 < to)
            }
        }
    }

    fn span(&self) -> (usize, usize) {
        match self {
            Record::Bytes { off, len, .. } => (*off, off + len),
            Record::Pairs { runs, .. } => (
                runs.first().map_or(0, |r| r.0),
                runs.last().map_or(0, |r| r.1),
            ),
        }
    }
}

/// Of a copy in the card's memory: its records in the open window.
#[derive(Default)]
pub(crate) struct Slot {
    /// Counts the writes noted in `inner.forgets`.
    epoch: AtomicU64,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    /// The window the records are of.
    number: u64,
    records: Vec<Record>,
    /// Writes to the CPU side since the window opened: (epoch, from, to).
    forgets: Vec<(u64, usize, usize)>,
}

/// Writes noted at most; past that they are one write over everything.
const MOST_FORGETS: usize = 1024;

impl Inner {
    fn note(&mut self, epoch: u64, from: usize, to: usize) {
        if self.forgets.len() >= MOST_FORGETS {
            self.forgets.clear();
            self.forgets.push((epoch, 0, usize::MAX));
        } else {
            self.forgets.push((epoch, from, to));
        }
    }

    fn of(&mut self, number: u64) {
        if self.number != number {
            self.number = number;
            self.records.clear();
            self.forgets.clear();
        }
    }
}

impl Slot {
    /// The CPU side's bytes at `[from, to)` were written by other than a
    /// refresh that records them: records there are no longer what it holds.
    /// Called after the bytes are in.
    pub(crate) fn forget(&self, from: usize, to: usize) {
        if from >= to || !is_open() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.of(GEN.load(Ordering::SeqCst));
        let epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        inner.note(epoch, from, to);
        inner.records.retain(|r| !r.overlaps(from, to));
    }

    fn begin(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Keeps `records` of window `number`, written since `epoch`, but those a
    /// write since then overlaps. `told`: all the refresh wrote (in order,
    /// apart), recorded or not (the window may have had no room): older
    /// records there go.
    fn insert(&self, number: u64, epoch: u64, records: Vec<Record>, told: &[(usize, usize)]) {
        let (Some(first), Some(last)) = (told.first(), told.last()) else {
            return;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.of(number);
        let now = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let hits = |a: usize, b: usize| {
            let k = told.partition_point(|r| r.1 <= a);
            told.get(k).is_some_and(|r| r.0 < b)
        };
        inner.records.retain(|r| match r {
            Record::Bytes { off, len, .. } => !hits(*off, off + len),
            Record::Pairs { runs, .. } => !runs.iter().any(|&(a, b)| hits(a, b)),
        });
        // A refresh of these bytes still writing keeps no record of them.
        inner.note(now, first.0, last.1);
        for record in records {
            let (from, to) = record.span();
            let crossed = inner.forgets.iter().any(|&(e, a, b)| {
                e > epoch && e < now && a < to && from < b && {
                    // (A pairs record is crossed only where it has words.)
                    record.overlaps(a, b)
                }
            });
            if crossed {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            inner.records.push(record);
        }
    }

    /// The records of window `number`; the slot is empty after.
    pub(crate) fn drain(&self, number: u64) -> Vec<Record> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.number != number {
            inner.records.clear();
            inner.forgets.clear();
            return Vec::new();
        }
        inner.forgets.clear();
        std::mem::take(&mut inner.records)
    }
}

/// Records dropped because a write came while they were written.
pub(crate) static DROPPED: AtomicU64 = AtomicU64::new(0);

/// A refresh's writes into the window, for one copy: it is told each run of
/// the CPU side it wrote ([`Emitter::run`], in order of offset, right after
/// the bytes are in), and keeps its records at [`Emitter::finish`].
pub(crate) struct Emitter<'a> {
    slot: &'a Slot,
    number: u64,
    epoch: u64,
    data: usize,
    mirror: usize,
    /// The copy's CPU side.
    held: *const u8,
    /// The run being gathered: from, to, and whether it is long whatever
    /// its length (it was written out in part).
    run: Option<(usize, usize, bool)>,
    /// Bytes written: offset in the copy, bytes, offset in the window.
    pieces: Vec<(usize, usize, usize)>,
    pairs: Vec<[u32; 2]>,
    pair_runs: Vec<(usize, usize)>,
    /// All runs told, joined.
    told: Vec<(usize, usize)>,
    /// Window bytes given out beforehand for offsets `[.0, .1)`, at `.2`.
    reserved: Option<(usize, usize, usize)>,
}

/// An emitter for the copy whose slot is `slot` and whose CPU side is at
/// `held`, if a window is open.
pub(crate) fn begin(slot: &Slot, held: *const u8) -> Option<Emitter<'_>> {
    if !on() {
        return None;
    }
    ACTIVE.fetch_add(1, Ordering::SeqCst);
    if !OPEN.load(Ordering::SeqCst) {
        ACTIVE.fetch_sub(1, Ordering::SeqCst);
        return None;
    }
    Some(Emitter {
        slot,
        number: GEN.load(Ordering::SeqCst),
        epoch: slot.begin(),
        data: DATA.load(Ordering::SeqCst),
        mirror: MIRROR.load(Ordering::SeqCst),
        held,
        run: None,
        pieces: Vec::new(),
        pairs: Vec::new(),
        pair_runs: Vec::new(),
        told: Vec::new(),
        reserved: None,
    })
}

impl Emitter<'_> {
    /// The runs told will be all of `[from, to)`: one piece of window for it.
    pub(crate) fn reserve(&mut self, from: usize, to: usize) {
        if from < to
            && let Some(mem) = alloc(to - from, 16)
        {
            self.reserved = Some((from, to, mem));
        }
    }

    /// The CPU side's `[off, off + len)` was written: it goes into the window.
    pub(crate) fn run(&mut self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        match self.told.last_mut() {
            Some(last) if last.1 == off => last.1 = off + len,
            _ => self.told.push((off, off + len)),
        }
        match self.run {
            Some((a, b, long)) if b == off => self.run = Some((a, off + len, long)),
            _ => {
                self.close_run();
                self.run = Some((off, off + len, false));
            }
        }
        if let Some((a, b, _)) = self.run
            && b - a >= FLUSH
        {
            self.bytes(a, b);
            self.run = Some((b, b, true));
        }
    }

    fn close_run(&mut self) {
        let Some((a, b, long)) = self.run.take() else {
            return;
        };
        if a == b {
            return;
        }
        if !long && short(a, b - a) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's CPU side, which the refresh just wrote.
                let word = unsafe { (self.held.add(offset) as *const u32).read_unaligned() };
                self.pairs.push([offset as u32, word]);
            }
            self.pair_runs.push((a, b));
        } else {
            self.bytes(a, b);
        }
    }

    /// Writes the CPU side's `[a, b)` into the window.
    fn bytes(&mut self, a: usize, b: usize) {
        let len = b - a;
        let mem = match self.reserved {
            Some((lo, hi, mem)) if lo <= a && b <= hi => mem + (a - lo),
            _ => match self.pieces.last() {
                Some(&(off, n, mem)) if off + n == a && extend(mem + n, len) => mem + n,
                _ => match alloc(len, 16) {
                    Some(mem) => mem,
                    None => return,
                },
            },
        };
        // SAFETY: the window holds `[mem, mem + len)` (given out above); the
        // CPU side holds `[a, b)`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.held.add(a), (self.data + mem) as *mut u8, len);
            if self.mirror != 0 {
                std::ptr::copy_nonoverlapping(
                    self.held.add(a),
                    (self.mirror + mem) as *mut u8,
                    len,
                );
            }
        }
        match self.pieces.last_mut() {
            Some((off, n, at)) if *off + *n == a && *at + *n == mem => *n += len,
            _ => self.pieces.push((a, len, mem)),
        }
    }

    /// Keeps the records.
    pub(crate) fn finish(mut self) {
        self.close_run();
        let mut records: Vec<Record> = self
            .pieces
            .drain(..)
            .map(|(off, len, mem)| Record::Bytes { off, len, mem })
            .collect();
        if !self.pairs.is_empty()
            && let Some(mem) = alloc(self.pairs.len() * 8, 16)
        {
            // SAFETY: the window holds the pairs at `mem` (given out above).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.pairs.as_ptr().cast::<u8>(),
                    (self.data + mem) as *mut u8,
                    self.pairs.len() * 8,
                );
                if self.mirror != 0 {
                    std::ptr::copy_nonoverlapping(
                        self.pairs.as_ptr().cast::<u8>(),
                        (self.mirror + mem) as *mut u8,
                        self.pairs.len() * 8,
                    );
                }
            }
            records.push(Record::Pairs {
                mem,
                words: self.pairs.len() as u32,
                runs: std::mem::take(&mut self.pair_runs),
            });
        }
        if !self.told.is_sorted() {
            self.told.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::with_capacity(self.told.len());
            for &(a, b) in &self.told {
                match joined.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => joined.push((a, b)),
                }
            }
            self.told = joined;
        }
        self.slot
            .insert(self.number, self.epoch, records, &self.told);
    }
}

impl Drop for Emitter<'_> {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One copy's take: its runs (offset, where in the window if a record holds
/// it, else taken from the CPU side, bytes), its pairs to take from the CPU
/// side (ranges of words), the records' pairs (where, how many), and the
/// bytes that go from records and that are taken.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyOut {
    pub(crate) runs: Vec<(usize, Option<usize>, usize)>,
    pub(crate) fresh_pairs: Vec<(usize, usize)>,
    pub(crate) rec_pairs: Vec<(usize, u32)>,
    pub(crate) one_pass: u64,
    pub(crate) fresh: u64,
}

/// Records of pairs a copy may have dispatched (one dispatch each); past
/// that its short runs are taken as before.
const MOST_PAIR_RECORDS: usize = 16;

/// What of a copy's `ranges` (from `card_dirty`: in order, joined) goes up
/// from `records`, and what is taken from the CPU side; each range goes as
/// `send` would send it (a copy, or pairs if [`short`]), in pieces where
/// records cover it in part. A record outside the ranges, or of the other
/// kind than its range, is not used.
pub(crate) fn plan_copy(ranges: &[(usize, usize)], records: Vec<Record>) -> CopyOut {
    let mut out = CopyOut::default();
    let inside = |a: usize, b: usize| -> Option<usize> {
        let i = ranges.partition_point(|r| r.1 <= a);
        (i < ranges.len() && ranges[i].0 <= a && b <= ranges[i].1).then_some(i)
    };
    let is_short = |i: usize| short(ranges[i].0, ranges[i].1 - ranges[i].0);
    // (range, offset, bytes, in the window)
    let mut bytes: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut pairs: Vec<(usize, u32, Vec<(usize, usize)>)> = Vec::new();
    for record in records {
        match record {
            Record::Bytes { off, len, mem } => {
                if len > 0
                    && let Some(i) = inside(off, off + len)
                    && !is_short(i)
                {
                    bytes.push((i, off, len, mem));
                }
            }
            Record::Pairs { mem, words, runs } => {
                if words > 0
                    && runs
                        .iter()
                        .all(|&(a, b)| inside(a, b).is_some_and(is_short))
                {
                    pairs.push((mem, words, runs));
                }
            }
        }
    }
    if pairs.len() > MOST_PAIR_RECORDS {
        pairs.clear();
    }
    let mut covered: Vec<(usize, usize)> = pairs.iter().flat_map(|p| p.2.iter().copied()).collect();
    covered.sort_unstable();
    if covered.windows(2).any(|w| w[0].1 > w[1].0) {
        // (Never: records overlap none.)
        pairs.clear();
        covered.clear();
    }
    out.rec_pairs = pairs.iter().map(|p| (p.0, p.1)).collect();
    bytes.sort_unstable();
    let (mut k, mut c) = (0, 0);
    for (i, &(a, b)) in ranges.iter().enumerate() {
        if a >= b {
            continue;
        }
        if short(a, b - a) {
            let mut at = a;
            while c < covered.len() && covered[c].0 < b {
                let (x, y) = covered[c];
                if x > at {
                    out.fresh_pairs.push((at, x));
                    out.fresh += (x - at) as u64;
                }
                out.one_pass += (y - x) as u64;
                at = at.max(y);
                c += 1;
            }
            if at < b {
                out.fresh_pairs.push((at, b));
                out.fresh += (b - at) as u64;
            }
            continue;
        }
        let lo = k;
        while k < bytes.len() && bytes[k].0 == i {
            k += 1;
        }
        let recs = &bytes[lo..k];
        // At most one copy more for each 64 KiB than one for the range.
        let most = 4 + (b - a) / (64 << 10);
        let apart = recs.windows(2).all(|w| w[0].1 + w[0].2 <= w[1].1);
        if recs.is_empty() || recs.len() > most || !apart {
            out.runs.push((a, None, b - a));
            out.fresh += (b - a) as u64;
            continue;
        }
        let mut at = a;
        for &(_, off, len, mem) in recs {
            if off > at {
                out.runs.push((at, None, off - at));
                out.fresh += (off - at) as u64;
            }
            out.runs.push((off, Some(mem), len));
            out.one_pass += len as u64;
            at = off + len;
        }
        if at < b {
            out.runs.push((at, None, b - at));
            out.fresh += (b - at) as u64;
        }
    }
    out
}

/// Serializes tests that open the window (it is the process's).
#[cfg(test)]
pub(crate) static TEST_WINDOW: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.retain(|r| r.0 < r.1);
        ranges.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (a, b) in ranges {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// What the card's side ends up with: the runs copied, then the pairs
    /// stored (as `send`'s list does them).
    fn apply(card: &mut [u8], cpu: &[u8], window: &[u8], out: &CopyOut) {
        for &(off, src, len) in &out.runs {
            let from = match src {
                Some(mem) => &window[mem..mem + len],
                None => &cpu[off..off + len],
            };
            card[off..off + len].copy_from_slice(from);
        }
        for &(a, b) in &out.fresh_pairs {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        for &(mem, words) in &out.rec_pairs {
            for k in 0..words as usize {
                let at = mem + k * 8;
                let offset = u32::from_le_bytes(window[at..at + 4].try_into().unwrap()) as usize;
                card[offset..offset + 4].copy_from_slice(&window[at + 4..at + 8]);
            }
        }
    }

    /// Which offsets `out` sends (the records' pairs are `rec`'s runs).
    fn sent(out: &CopyOut, rec: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut all: Vec<(usize, usize)> = out.runs.iter().map(|&(a, _, n)| (a, a + n)).collect();
        all.extend(out.fresh_pairs.iter().copied());
        all.extend(rec.iter().copied());
        all
    }

    #[test]
    fn modes_parse() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some(" CHECK ")), Mode::Check);
    }

    /// Random refreshes (changed runs of a few words, runs over page ends,
    /// whole ranges), writes of other writers between them, and a window
    /// too small at times: the card's side after the one pass's take is
    /// what the two passes make, and the same offsets are sent.
    #[test]
    fn one_pass_sends_what_two_passes_send() {
        let _one = TEST_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        // `ONEPASS` is read from the environment: the emitter needs it on.
        let _mode = force_on();
        const LEN: usize = 6 * 65536 + 300;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let (mut used_records, mut used_fresh) = (0u64, 0u64);
        for round in 0..300 {
            let cap = if round % 7 == 3 { 4096 } else { 4 << 20 };
            let mut window = vec![0u8; cap];
            let mut cpu = vec![0u8; LEN];
            for (i, b) in cpu.iter_mut().enumerate() {
                *b = (i * 7 + round) as u8;
            }
            let slot = Slot::default();
            let mut dirty: Vec<(usize, usize)> = Vec::new();
            // SAFETY: the window's bytes stay until it is closed below.
            unsafe { open(window.as_mut_ptr() as usize, cap, 0) };
            for _ in 0..1 + rng(&mut seed) % 12 {
                match rng(&mut seed) % 5 {
                    // A refresh of changed word runs, some over page ends.
                    0 | 1 => {
                        let mut em = begin(&slot, cpu.as_ptr()).expect("open");
                        let mut at = (rng(&mut seed) % (LEN / 2)) & !3;
                        for _ in 0..1 + rng(&mut seed) % 40 {
                            at += (rng(&mut seed) % 600) & !3;
                            let n = match rng(&mut seed) % 4 {
                                0 => 4,
                                1 => 4 * (1 + rng(&mut seed) % 64),
                                2 => 65536 - at % 65536 + 4 * (rng(&mut seed) % 100),
                                _ => 4 * (1 + rng(&mut seed) % 20_000),
                            };
                            if at + n > LEN {
                                break;
                            }
                            for b in &mut cpu[at..at + n] {
                                *b = b.wrapping_add((round + 1) as u8);
                            }
                            // (Split at page ends, as a refresh tells them.)
                            let mut a = at;
                            while a < at + n {
                                let e = ((a / 65536 + 1) * 65536).min(at + n);
                                em.run(a, e - a);
                                dirty.push((a, e));
                                a = e;
                            }
                            at += n;
                        }
                        em.finish();
                    }
                    // A whole range refreshed, with its window given out first.
                    2 => {
                        let a = rng(&mut seed) % LEN;
                        let b = (a + 1 + rng(&mut seed) % 300_000).min(LEN);
                        let mut em = begin(&slot, cpu.as_ptr()).expect("open");
                        em.reserve(a, b);
                        let mut x = a;
                        while x < b {
                            let y = (x + 40_000).min(b);
                            for v in &mut cpu[x..y] {
                                *v ^= 0x5a;
                            }
                            em.run(x, y - x);
                            x = y;
                        }
                        em.finish();
                        dirty.push((a, b));
                    }
                    // Another writer: bytes in, records there forgotten.
                    3 => {
                        let a = rng(&mut seed) % LEN;
                        let b = (a + 1 + rng(&mut seed) % 2000).min(LEN);
                        for v in &mut cpu[a..b] {
                            *v = v.wrapping_mul(3).wrapping_add(1);
                        }
                        slot.forget(a, b);
                        dirty.push((a, b));
                    }
                    // A write that is not sent but is under sent bytes
                    // (a merge of the card's own): forgotten all the same.
                    _ => {
                        let a = rng(&mut seed) % LEN;
                        let b = (a + 1 + rng(&mut seed) % 64).min(LEN);
                        for v in &mut cpu[a..b] {
                            *v = !*v;
                        }
                        slot.forget(a, b);
                    }
                }
            }
            let closed = close().expect("open");
            let ranges = joined(dirty);
            let records = slot.drain(closed.number);
            let out = plan_copy(&ranges, records.clone());
            let rec: Vec<(usize, usize)> = records
                .iter()
                .filter_map(|r| match r {
                    Record::Pairs { mem, runs, .. }
                        if out.rec_pairs.iter().any(|p| p.0 == *mem) =>
                    {
                        Some(runs.clone())
                    }
                    _ => None,
                })
                .flatten()
                .collect();
            // Two passes: the ranges whole from the CPU side.
            let mut want = vec![0u8; LEN];
            for &(a, b) in &ranges {
                want[a..b].copy_from_slice(&cpu[a..b]);
            }
            let mut got = vec![0u8; LEN];
            apply(&mut got, &cpu, &window, &out);
            if let Some(at) = (0..LEN).find(|&i| want[i] != got[i]) {
                panic!(
                    "round {round}: the card's side differs at {at:#x}: ranges {:?} out runs {:?} pairs {:?} rec {:?} records {records:?}",
                    ranges
                        .iter()
                        .filter(|r| r.0 <= at + 600 && at < r.1 + 600)
                        .collect::<Vec<_>>(),
                    out.runs
                        .iter()
                        .filter(|r| r.0 <= at + 600 && at < r.0 + r.2 + 600)
                        .collect::<Vec<_>>(),
                    out.fresh_pairs
                        .iter()
                        .filter(|r| r.0 <= at + 600 && at < r.1 + 600)
                        .collect::<Vec<_>>(),
                    out.rec_pairs,
                );
            }
            assert_eq!(
                joined(sent(&out, &rec)),
                ranges,
                "round {round}: other offsets sent"
            );
            // Each range as `send` sends it: pairs only in short ranges.
            for &(a, b) in out.fresh_pairs.iter() {
                let i = ranges.partition_point(|r| r.1 <= a);
                assert!(short(ranges[i].0, ranges[i].1 - ranges[i].0));
                assert!(a.is_multiple_of(4) && b.is_multiple_of(4));
            }
            for &(a, _, n) in &out.runs {
                let i = ranges.partition_point(|r| r.1 <= a);
                assert!(
                    !short(ranges[i].0, ranges[i].1 - ranges[i].0),
                    "round {round}: a copy in a short range"
                );
                assert!(a + n <= ranges[i].1);
            }
            used_records += out.one_pass;
            used_fresh += out.fresh;
        }
        assert!(
            used_records > used_fresh,
            "the records carry most: {used_records} vs {used_fresh}"
        );
    }

    /// Records the window had no room for, written while another writer
    /// came, or of a window closed: the bytes are taken as before.
    #[test]
    fn records_fall_back() {
        let _one = TEST_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let _mode = force_on();
        let mut window = vec![0u8; 1024];
        let cpu = vec![7u8; 1 << 16];
        let slot = Slot::default();
        // SAFETY: as above.
        unsafe { open(window.as_mut_ptr() as usize, 1024, 0) };
        // No room: nothing kept.
        let mut em = begin(&slot, cpu.as_ptr()).unwrap();
        em.run(0, 4096);
        em.finish();
        // A write while it was written.
        let mut em = begin(&slot, cpu.as_ptr()).unwrap();
        em.run(8192, 64);
        slot.forget(8200, 8204);
        em.finish();
        // Kept: then another writer over part of it.
        let mut em = begin(&slot, cpu.as_ptr()).unwrap();
        em.run(16384, 512);
        em.run(20000, 8);
        em.finish();
        slot.forget(16384 + 100, 16384 + 101);
        let closed = close().unwrap();
        assert!(begin(&slot, cpu.as_ptr()).is_none(), "no window");
        let records = slot.drain(closed.number);
        assert_eq!(records.len(), 1, "{records:?}");
        assert!(matches!(&records[0], Record::Pairs { words: 2, .. }));
        let ranges = [(0, 4096), (8192, 8256), (16384, 16896), (20000, 20008)];
        let out = plan_copy(&ranges, records.clone());
        assert_eq!(out.one_pass, 8);
        assert_eq!(out.fresh, 4096 + 64 + 512);
        // A window later: the old one's records are not used.
        // SAFETY: as above.
        let number = unsafe { open(window.as_mut_ptr() as usize, 1024, 0) };
        close();
        assert!(slot.drain(number).is_empty());
        // A pairs record whose run joined a long range is not used.
        let out = plan_copy(&[(19_000, 20_008)], records);
        assert_eq!(out.one_pass, 0);
        assert_eq!(out.runs, vec![(19_000, None, 1008)]);
    }

    #[test]
    fn plan_cuts_long_ranges_around_records() {
        let records = vec![
            Record::Bytes {
                off: 1000,
                len: 3000,
                mem: 64,
            },
            Record::Bytes {
                off: 4000,
                len: 1000,
                mem: 9000,
            },
            Record::Pairs {
                mem: 20_000,
                words: 2,
                runs: vec![(10_000, 10_004), (10_008, 10_012)],
            },
        ];
        let out = plan_copy(&[(500, 6000), (10_000, 10_016)], records);
        assert_eq!(
            out.runs,
            vec![
                (500, None, 500),
                (1000, Some(64), 3000),
                (4000, Some(9000), 1000),
                (5000, None, 1000)
            ]
        );
        assert_eq!(out.fresh_pairs, vec![(10_004, 10_008), (10_012, 10_016)]);
        assert_eq!(out.rec_pairs, vec![(20_000, 2)]);
        assert_eq!(out.one_pass, 4008);
        assert_eq!(out.fresh, 1508);
    }
}
