//! The bytes shaders read of the windows of title memory outside buffers, a frame
//! (`VICTORY_WINDOW_READS=1`; off by default; on with `VICTORY_PAGE_BUFFERS=4`, which chooses its
//! hot pages by it, `crate::hotpages`).
//!
//! The asks of `VICTORY_CARD_TIMES` (`crate::shadow` `hot_windows_report`) count binds: a draw
//! that names a 4 MiB window counts one whether its shaders read 256 bytes of it or all of it.
//! What the card pays for a window in the PC's memory is bytes over the bus (some 6.4 GB/s for
//! shaders' reads there against some 400 GB/s from the card's own memory), so this counts bytes:
//! every range a list brings up to date for its shaders (`Shadow::refresh`: the views of the
//! tables a draw or dispatch is recorded with, its vertex and index buffers, its root views, the
//! arguments of an indirect one) is marked read, in 256-byte grains, once a frame per window
//! (the union of a frame's ranges; the sum of them, every draw counted, is reported beside it).
//!
//! Two kinds of ranges, kept apart:
//! - exact: the range of a view a draw is recorded with (a table's view, a vertex or index
//!   buffer, a root constant buffer view, indirect arguments);
//! - wide: ranges known only as "from here to the window's end" (root shader resource and
//!   unordered-access views, which give no length: `Shadow::left`), and the buffer views of the
//!   heap that shaders picking views by an index they compute may read (the heap pass, `draw.rs`
//!   `heap_buffer_pass`: every view of the heap, whether a shader picks it or not).
//!
//! Exact is close to what is read (a view is read in part only if its shader reads it in part);
//! wide is an upper bound. Neither sees a shader read twice (the bus carries what the card's
//! caches do not keep), copies on the card out of a window (the title's copy commands), or reads
//! of title buffers' copies (only windows are measured).
//!
//! Every 600 frames, with [`report`]: MB a frame read from windows in the PC's memory and from
//! windows on the card (and from tiles with no memory, which read zeros), the most read windows,
//! and the MB of 64 KiB pages it takes to cover 50, 80 and 95 % of the bytes read in the PC's
//! memory: what the card would have to hold to take most of the bus off the frame.
//!
//! Cost: a grain bitmap a window read (a bit a 256 bytes, 4 KiB for 128 MB of windows), set
//! lock-free while lists are recorded, and once a frame the words set that frame are folded
//! into a count a 64 KiB page.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// The grain a read is marked in.
const GRAIN: u64 = 256;
/// The page bytes are counted by (the card's tile).
pub(crate) const PAGE: u64 = 64 << 10;
/// The bytes one word of the bitmap covers (64 grains).
const WORD_BYTES: u64 = GRAIN * 64;
/// The words of a page.
const WORDS_A_PAGE: usize = (PAGE / WORD_BYTES) as usize;
/// Bytes shaders read a millisecond from the PC's memory over the bus (6.4 GB/s, measured on an
/// RTX 5070 class card).
pub(crate) const BUS_BYTES_A_MS: f64 = 6.4e6;
/// Frames between reports.
const EVERY: u64 = 600;

/// Whether reads are measured: `VICTORY_WINDOW_READS=1`, or `VICTORY_PAGE_BUFFERS=4`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::asked_for!("VICTORY_WINDOW_READS") || crate::pagebuf::mode() == 4)
}

/// What kind of range a read is (the module's note).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// The range of a view a draw is recorded with.
    Exact = 0,
    /// From an address to the window's end, or a view of the heap shaders may pick.
    Wide = 1,
}

/// Where shaders read a window now (`Shadow::read_place`).
pub(crate) enum Place {
    /// In the card's own memory.
    Card,
    /// Over the bus: in the PC's memory, or title memory itself.
    Bus,
    /// Held page by page (`crate::pagebuf`): per 64 KiB tile, 0 no memory (it reads zeros), 1 in
    /// the PC's memory, 2 on the card.
    Paged(Vec<u8>),
}

impl Place {
    /// Of page `page`: 0 the PC's memory, 1 the card, 2 no memory.
    fn of(&self, page: usize) -> usize {
        match self {
            Place::Card => 1,
            Place::Bus => 0,
            Place::Paged(tiles) => match tiles.get(page) {
                Some(2) => 1,
                Some(1) => 0,
                _ => 2,
            },
        }
    }
}

/// A window's reads (`Shadow::window_reads`, made at its first read).
pub(crate) struct Reads {
    /// This frame: a bit a grain read through a range of each [`Kind`].
    marks: [Box<[AtomicU64]>; 2],
    /// The words marked this frame: the lowest, and the highest plus one.
    span: [AtomicU32; 2],
    /// The frame (plus one) it was put on [`TOUCHED`] for.
    frame: AtomicU64,
    /// The last range marked (hashed with the frame and kind): the same again is passed over.
    memo: AtomicU64,
    /// Since the last report: per page, bytes read (a frame's union, summed over the frames).
    pages: Box<[AtomicU64]>,
    /// Since `crate::hotpages` last looked ([`Reads::take_since`]): per page, bytes read.
    since: Box<[AtomicU32]>,
    /// Since the last report: bytes read exact, bytes read in all (each a frame's union), bytes
    /// asked (every range counted) exact, frames it was read in, bytes asked wide.
    sums: [AtomicU64; 5],
    /// Whether it is on [`KNOWN`].
    known: AtomicBool,
}

impl Reads {
    pub(crate) fn new(len: u64) -> Reads {
        let words = len.div_ceil(WORD_BYTES) as usize;
        let pages = len.div_ceil(PAGE) as usize;
        let zeros = || (0..words).map(|_| AtomicU64::new(0)).collect::<Box<[AtomicU64]>>();
        Reads {
            marks: [zeros(), zeros()],
            span: [AtomicU32::new(u32::MAX), AtomicU32::new(0)],
            frame: AtomicU64::new(0),
            memo: AtomicU64::new(0),
            pages: (0..pages).map(|_| AtomicU64::new(0)).collect(),
            since: (0..pages).map(|_| AtomicU32::new(0)).collect(),
            sums: [const { AtomicU64::new(0) }; 5],
            known: AtomicBool::new(false),
        }
    }

    /// Marks offsets `[from, to)` (inside the window, `from < to`) read in frame `frame`. Whether
    /// this is the window's first mark of the frame.
    fn mark(&self, from: u64, to: u64, kind: Kind, frame: u64) -> bool {
        let set = &self.marks[kind as usize];
        let (g0, g1) = (from / GRAIN, (to - 1) / GRAIN);
        let (w0, w1) = ((g0 / 64) as usize, (g1 / 64) as usize);
        for w in w0..=w1.min(set.len().saturating_sub(1)) {
            let lo = if w == w0 { g0 % 64 } else { 0 };
            let hi = if w == w1 { g1 % 64 } else { 63 };
            let mask = if hi - lo == 63 { u64::MAX } else { ((1u64 << (hi - lo + 1)) - 1) << lo };
            // (Read first: the words are shared by every recording thread, and mostly set already.)
            if set[w].load(Ordering::Relaxed) & mask != mask {
                set[w].fetch_or(mask, Ordering::Relaxed);
            }
        }
        if self.span[0].load(Ordering::Relaxed) > w0 as u32 {
            self.span[0].fetch_min(w0 as u32, Ordering::Relaxed);
        }
        if self.span[1].load(Ordering::Relaxed) < w1 as u32 + 1 {
            self.span[1].fetch_max(w1 as u32 + 1, Ordering::Relaxed);
        }
        let f = frame + 1;
        self.frame.load(Ordering::Relaxed) != f && self.frame.swap(f, Ordering::Relaxed) != f
    }

    /// Takes the frame's marks: (page, exact bytes, bytes in all) of each page read, in order.
    fn fold(&self, out: &mut Vec<(u32, u32, u32)>) {
        let words = self.marks[0].len();
        let w0 = self.span[0].swap(u32::MAX, Ordering::Relaxed) as usize;
        let w1 = (self.span[1].swap(0, Ordering::Relaxed) as usize).min(words);
        for w in w0..w1 {
            let exact = self.marks[0][w].swap(0, Ordering::Relaxed);
            let all = self.marks[1][w].swap(0, Ordering::Relaxed) | exact;
            if all == 0 {
                continue;
            }
            let page = (w / WORDS_A_PAGE) as u32;
            let (e, a) = (exact.count_ones() * GRAIN as u32, all.count_ones() * GRAIN as u32);
            match out.last_mut() {
                Some(last) if last.0 == page => {
                    last.1 += e;
                    last.2 += a;
                }
                _ => out.push((page, e, a)),
            }
        }
    }

    /// `crate::hotpages`: the bytes read of page `page` since the last call (taken).
    pub(crate) fn take_since(&self, page: u32) -> u32 {
        self.since.get(page as usize).map_or(0, |s| s.swap(0, Ordering::Relaxed))
    }
}

/// The windows read this frame.
static TOUCHED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());
/// The windows read since the last report.
static KNOWN: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last report: bytes read (a frame's union) 0 exact and 1 in all from the PC's memory,
/// 2 exact and 3 in all from the card, 4 in all from tiles with no memory; bytes asked (every
/// range counted) 5 exact and 6 wide (summed at the report, of the windows read then); 7 frames;
/// 8 bytes read in all from windows' tiles on the card (`VICTORY_PAGE_BUFFERS=4`'s hot pages).
static PERIOD: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// A list brings `[address, address + len)` of `shadow` up to date for its shaders
/// (`Shadow::refresh`): marked read, if `shadow` is a window.
pub(crate) fn read(shadow: &Arc<Shadow>, address: u64, len: u64, kind: Kind) {
    let Some(reads) = shadow.window_reads() else {
        return;
    };
    let (start, size) = shadow.span();
    let from = address.saturating_sub(start).min(size);
    let to = address.saturating_add(len).saturating_sub(start).min(size);
    if from >= to {
        return;
    }
    // (Of the window only: a count all recording threads share would cost more than the rest.)
    reads.sums[if kind == Kind::Exact { 2 } else { 4 }].fetch_add(to - from, Ordering::Relaxed);
    let frame = crate::frame::current();
    // The same range again in the frame (each draw of a run of draws names the same views).
    let key = from.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ to.wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(17)
        ^ frame.wrapping_mul(0x1656_67b1_9e37_79f9).rotate_left(41)
        ^ kind as u64;
    if reads.memo.swap(key, Ordering::Relaxed) == key {
        return;
    }
    if reads.mark(from, to, kind, frame) {
        TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
    }
}

/// Once a frame (the host's present): the frame's marks are counted, by where the pages read lie;
/// every [`EVERY`] frames the report.
pub(crate) fn frame_end(frame: u64) {
    if !on() {
        return;
    }
    let touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    let mut sums = [0u64; 9];
    let mut pages: Vec<(u32, u32, u32)> = Vec::new();
    let mut known: Vec<Weak<Shadow>> = Vec::new();
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let Some(reads) = shadow.window_reads_now() else {
            continue;
        };
        pages.clear();
        reads.fold(&mut pages);
        if pages.is_empty() {
            continue;
        }
        let place = shadow.read_place();
        let paged = matches!(place, Place::Paged(_));
        let (mut exact, mut all) = (0u64, 0u64);
        for &(page, e, a) in &pages {
            let (e, a) = (u64::from(e), u64::from(a));
            if let Some(p) = reads.pages.get(page as usize) {
                p.fetch_add(a, Ordering::Relaxed);
            }
            if let Some(s) = reads.since.get(page as usize) {
                let _ = s.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |s| Some(s.saturating_add(a as u32)));
            }
            match place.of(page as usize) {
                0 => {
                    sums[0] += e;
                    sums[1] += a;
                }
                1 => {
                    sums[2] += e;
                    sums[3] += a;
                    if paged {
                        sums[8] += a;
                    }
                }
                _ => sums[4] += a,
            }
            exact += e;
            all += a;
        }
        reads.sums[0].fetch_add(exact, Ordering::Relaxed);
        reads.sums[1].fetch_add(all, Ordering::Relaxed);
        reads.sums[3].fetch_add(1, Ordering::Relaxed);
        if !reads.known.swap(true, Ordering::Relaxed) {
            known.push(weak);
        }
    }
    if !known.is_empty() {
        KNOWN.lock().unwrap_or_else(|e| e.into_inner()).extend(known);
    }
    sums[7] = 1;
    for (total, add) in PERIOD.iter().zip(sums) {
        if add != 0 {
            total.fetch_add(add, Ordering::Relaxed);
        }
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    if frame != 0 && frame.is_multiple_of(EVERY) && LAST.swap(frame, Ordering::Relaxed) != frame {
        report(frame);
    }
}

/// The MB of the most read pages it takes to cover each share of `shares` of the bytes of
/// `pages` (bytes read of each page), the most read first.
pub(crate) fn cover(pages: &mut [u64], shares: &[f64]) -> Vec<u64> {
    pages.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = pages.iter().sum();
    shares
        .iter()
        .map(|&share| {
            if total == 0 {
                return 0;
            }
            let want = (total as f64 * share).ceil() as u64;
            let mut sum = 0u64;
            let n = pages
                .iter()
                .position(|&b| {
                    sum += b;
                    sum >= want
                })
                .map_or(pages.len(), |at| at + 1);
            n as u64 * PAGE
        })
        .collect()
}

/// One window in the report's table.
struct Row {
    start: u64,
    len: u64,
    place: String,
    all: u64,
    exact: u64,
    asked: u64,
    frames: u64,
    pages: u64,
}

/// The report ([`frame_end`], every [`EVERY`] frames): the period's counts, taken.
fn report(frame: u64) {
    let mut p: [u64; 9] = std::array::from_fn(|i| PERIOD[i].swap(0, Ordering::Relaxed));
    let frames = p[7].max(1) as f64;
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let known = std::mem::take(&mut *KNOWN.lock().unwrap_or_else(|e| e.into_inner()));
    let mut rows: Vec<Row> = Vec::with_capacity(known.len());
    // Bytes read of each page in the PC's memory, of every window.
    let mut pc_pages: Vec<u64> = Vec::new();
    for weak in known {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let Some(reads) = shadow.window_reads_now() else {
            continue;
        };
        reads.known.store(false, Ordering::Relaxed);
        let place = shadow.read_place();
        let mut read_pages = 0u64;
        for (page, bytes) in reads.pages.iter().enumerate() {
            let b = bytes.swap(0, Ordering::Relaxed);
            if b == 0 {
                continue;
            }
            read_pages += 1;
            if place.of(page) == 0 {
                pc_pages.push(b);
            }
        }
        let [exact, all, asked, frames_read, asked_wide] = reads.sums.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
        p[5] += asked;
        p[6] += asked_wide;
        let (start, len) = shadow.span();
        let place = match &place {
            Place::Card => "card".to_string(),
            Place::Bus => "PC".to_string(),
            Place::Paged(tiles) => format!(
                "paged ({} of {} tiles on the card, {} in the PC's memory)",
                tiles.iter().filter(|&&t| t == 2).count(),
                tiles.len(),
                tiles.iter().filter(|&&t| t == 1).count()
            ),
        };
        rows.push(Row { start, len, place, all, exact, asked: asked + asked_wide, frames: frames_read, pages: read_pages });
    }
    let read_pc_pages = pc_pages.len() as u64;
    let covers = cover(&mut pc_pages, &[0.5, 0.8, 0.95]);
    tracing::info!(
        "window reads a frame over {frames:.0} frames to frame {frame} (VICTORY_WINDOW_READS): from windows in the PC's memory {:.1} MB \
         (exact {:.1} MB; wide: root views to the end and the heap's views, an upper bound), from the card {:.1} MB (exact {:.1} MB; \
         of it hot pages {:.1} MB), from tiles with no memory {:.1} MB; asked {:.1} MB exact + {:.1} MB wide (every draw counted); \
         {} windows read, {} pages ({:.0} MB) read in the PC's memory, the most read of them covering 50/80/95 % of those bytes: \
         {:.0}/{:.0}/{:.0} MB; the bus at 6.4 GB/s: {:.1} ms a frame (exact {:.1} ms)",
        mb(p[1]) / frames,
        mb(p[0]) / frames,
        mb(p[3]) / frames,
        mb(p[2]) / frames,
        mb(p[8]) / frames,
        mb(p[4]) / frames,
        mb(p[5]) / frames,
        mb(p[6]) / frames,
        rows.len(),
        read_pc_pages,
        mb(read_pc_pages * PAGE),
        mb(covers[0]),
        mb(covers[1]),
        mb(covers[2]),
        p[1] as f64 / frames / BUS_BYTES_A_MS,
        p[0] as f64 / frames / BUS_BYTES_A_MS,
    );
    rows.sort_unstable_by_key(|row| std::cmp::Reverse(row.all));
    let mut running = 0u64;
    for row in rows.iter().take(20) {
        running += row.all;
        tracing::info!(
            "  window reads: {:#x} {:7.2} MB, {}: {:6.2} MB a frame (exact {:.2}), asked {:.2} MB a frame, read in {} frames, {} pages read; {:.1} MB a frame down the table",
            row.start,
            mb(row.len),
            row.place,
            mb(row.all) / frames,
            mb(row.exact) / frames,
            mb(row.asked) / frames,
            row.frames,
            row.pages,
            mb(running) / frames,
        );
    }
    if crate::pagebuf::four() {
        crate::hotpages::report(frames, p[8], p[1], p[3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frames_reads_are_counted_once_and_by_page() {
        let reads = Reads::new(4 * PAGE);
        assert!(reads.mark(100, 300, Kind::Exact, 7), "the first mark of the frame");
        assert!(!reads.mark(100, 300, Kind::Exact, 7), "not the first");
        // The same bytes through a wide range, and a range across pages 1 and 2.
        reads.mark(0, 512, Kind::Wide, 7);
        reads.mark(PAGE + PAGE / 2, 2 * PAGE + 256, Kind::Exact, 7);
        let mut out = Vec::new();
        reads.fold(&mut out);
        // Page 0: grains 0 and 1 exact (100..300), 0 and 1 wide too: 512 bytes in all.
        assert_eq!(out[0], (0, 512, 512));
        assert_eq!(out[1], (1, (PAGE / 2) as u32, (PAGE / 2) as u32));
        assert_eq!(out[2], (2, 256, 256));
        // Taken: nothing left for the next frame.
        out.clear();
        reads.fold(&mut out);
        assert!(out.is_empty());
        assert!(reads.mark(0, 1, Kind::Exact, 8), "a new frame");
    }

    #[test]
    fn the_cover_counts_the_most_read_pages_first() {
        let mut pages = vec![10, 70, 20];
        // 50 %: the page of 70; 80 %: and the one of 20 (90 of 100); 95 %: all three.
        assert_eq!(cover(&mut pages, &[0.5, 0.8, 0.95, 1.0]), vec![PAGE, 2 * PAGE, 3 * PAGE, 3 * PAGE]);
        assert_eq!(cover(&mut [], &[0.5]), vec![0]);
    }
}
