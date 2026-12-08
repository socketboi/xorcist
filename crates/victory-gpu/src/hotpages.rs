//! Hot pages on the card (`VICTORY_PAGE_BUFFERS=4`; off by default; modes 1 to 3 are as they
//! were): mode 3, and the 64 KiB pages of windows written straight into their tiles in the PC's
//! memory that shaders read most get tiles on the card.
//!
//! In mode 3 a window outside buffers that the card has no room for whole is a reserved buffer
//! whose tiles lie in the PC's memory, written by the CPU straight in (`crate::pagebuf`
//! `Paged::write_direct`): shaders read every byte of it over the bus. Here, every
//! [`every`] frames, the pages read most (bytes a frame, `crate::winreads`, less a share of
//! the bytes the CPU writes into them a frame: a page on the card costs a send of what is
//! written) move to tiles on the card, while the card has room under the line
//! ([`room_tiles`]: the budget less `VICTORY_HOT_PAGES_HEADROOM_MB`, 500, and at most
//! `VICTORY_HOT_PAGES_MB`, 1024), with hysteresis ([`select`]): a page goes to the card when it
//! is read at least `VICTORY_HOT_PAGES_MIN_KB` (16) a frame and stays while it is read half that;
//! a page waiting takes a hot page's place only when it is read twice as much. When the texture
//! queue says it has no room, or the card's use passes the line, the coldest hot pages go back
//! first: textures are never left waiting for these.
//!
//! A hot page keeps its tile in the PC's memory as the CPU's side: the CPU goes on writing title
//! bytes there, and what it writes is sent (copied on the card's queue from that tile to the
//! tile on the card) by the next submission's sends, ahead of the title's list
//! (`Paged::take_hot`, `crate::host` `card_record`). A move either way is a change of the
//! buffer's tile mapping put on the queue ahead of that list (`Paged::map`); a tile on the card
//! that is let go waits for the submissions in the air before it goes back to the pool.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::pagebuf::{HOT, TILE};

/// Whether hot pages are on: [`crate::pagebuf::four`].
pub(crate) fn on() -> bool {
    crate::pagebuf::four()
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
}

/// Frames between looks (`VICTORY_HOT_PAGES_FRAMES`; 30).
fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_FRAMES", 30).max(1))
}

/// The most bytes of hot pages (`VICTORY_HOT_PAGES_MB`; 1024).
fn cap() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_MB", 1024) << 20)
}

/// What the card's use stays under the budget by (`VICTORY_HOT_PAGES_HEADROOM_MB`; 500).
fn headroom() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_HEADROOM_MB", 500) << 20)
}

/// Bytes a frame a page must be read to go to the card (`VICTORY_HOT_PAGES_MIN_KB`; 16).
fn min_read() -> f64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_MIN_KB", 16) << 10) as f64
}

/// What a byte the CPU writes into a page costs against a byte shaders read of it
/// (`VICTORY_HOT_PAGES_WRITE_PERCENT`; 25: a send is a copy on the card's queue, several times
/// the rate of shaders' reads over the bus).
fn write_cost() -> f64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_WRITE_PERCENT", 25)) as f64 / 100.0
}

/// The most pages moved to the card a look (`VICTORY_HOT_PAGES_MOVES`; 512, 32 MiB).
fn most_moves() -> usize {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_MOVES", 512)) as usize
}

/// Pages let go a look while the texture queue has no room (`VICTORY_HOT_PAGES_SHED_MB`; 64).
fn shed() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_HOT_PAGES_SHED_MB", 64) << 20) / TILE
}

/// A hot page stays while its score is this share of [`min_read`].
const KEEP: f64 = 0.5;
/// A page waiting takes a hot page's place when its score is this many times that page's.
const SWAP: f64 = 2.0;

/// Whether a new heap may be made on the card for hot pages (`crate::pagebuf` `take_hot`): as
/// the last look found the card ([`sweep`]). Before any look, yes (only the tests ask then).
static HEAPS: AtomicBool = AtomicBool::new(true);

/// For `crate::pagebuf`'s pool: whether a heap of 64 MiB more may be made on the card for hot pages.
pub(crate) fn heap_room() -> bool {
    HEAPS.load(Ordering::Relaxed)
}

/// A page that may be hot, for [`select`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    /// Bytes read a frame less the write cost (bytes a frame).
    pub(crate) score: f64,
    /// On the card now.
    pub(crate) hot: bool,
}

/// Which pages move: of `pages`, the indices to go to the card and those to go back, with at most
/// `room` hot after, at most `moves` going to the card, a page going there with a score of
/// `min_in` or more, a hot page staying while its score is `keep` × `min_in` or more, and a page
/// waiting taking a hot page's place when its score is `swap` times that page's.
pub(crate) fn select(pages: &[Candidate], room: usize, min_in: f64, keep: f64, swap: f64, moves: usize) -> (Vec<usize>, Vec<usize>) {
    let by_score = |a: &usize, b: &usize| pages[*b].score.total_cmp(&pages[*a].score).then(a.cmp(b));
    let mut hot: Vec<usize> = (0..pages.len()).filter(|&i| pages[i].hot).collect();
    let mut cold: Vec<usize> = (0..pages.len()).filter(|&i| !pages[i].hot && pages[i].score >= min_in).collect();
    hot.sort_unstable_by(by_score);
    cold.sort_unstable_by(by_score);
    let mut out: Vec<usize> = Vec::new();
    // Hot pages read too little go back; past the room, the coldest go.
    hot.retain(|&i| {
        let stays = pages[i].score >= min_in * keep;
        if !stays {
            out.push(i);
        }
        stays
    });
    while hot.len() > room {
        out.extend(hot.pop());
    }
    // The room left to the hottest waiting.
    let mut ins: Vec<usize> = Vec::new();
    let mut next = cold.into_iter().peekable();
    while hot.len() + ins.len() < room && ins.len() < moves {
        let Some(i) = next.next() else {
            break;
        };
        ins.push(i);
    }
    // Then a page waiting takes the place of the coldest hot one it outscores by `swap`.
    while ins.len() < moves {
        let (Some(&i), Some(&coldest)) = (next.peek(), hot.last()) else {
            break;
        };
        if pages[i].score < swap * pages[coldest].score {
            break;
        }
        out.extend(hot.pop());
        ins.push(i);
        next.next();
    }
    (ins, out)
}

/// The pages that may be hot after a look, with `hot` hot now, `spare` free tiles in the pool's
/// heaps on the card, and the card's `memory` ([budget, used, ..]): at most the cap; while the
/// texture queue has no room (`no_room`), [`shed`] fewer than now; past the line (the budget less
/// [`headroom`]), fewer by what is over it; under it, more by what is under it and the spare tiles.
pub(crate) fn room_tiles(hot: u64, spare: u64, memory: Option<[u64; 4]>, no_room: bool, cap: u64, headroom: u64, shed: u64) -> u64 {
    let cap = cap / TILE;
    let room = match memory {
        None => cap,
        Some(_) if no_room => hot.saturating_sub(shed),
        Some([budget, used, ..]) => {
            let line = budget.saturating_sub(headroom);
            if used > line { hot.saturating_sub((used - line).div_ceil(TILE)) } else { hot + spare + (line - used) / TILE }
        }
    };
    room.min(cap)
}

/// Whether the texture queue says it has no room (`crate::resource::room_terms`, as its line in
/// the log weighs it).
fn textures_wait(memory: Option<[u64; 4]>) -> bool {
    match crate::resource::room_terms(memory) {
        Some([_, used, blocks, buffers, targets, _, effective, _]) => used.saturating_sub(blocks) + buffers + targets >= effective,
        None => memory.is_some_and(|[budget, used, ..]| !crate::resource::card_copy_fits(budget, used, 0)),
    }
}

/// What the last look found, for [`report`]: hot pages it wanted, room (tiles), whether textures
/// waited, candidates, pages asked to move in and out.
static LOOK: Mutex<[u64; 6]> = Mutex::new([0; 6]);

/// Once a frame (the host's present): every [`every`] frames, the look.
pub(crate) fn sweep(frame: u64) {
    if !on() || frame == 0 || !frame.is_multiple_of(every()) {
        return;
    }
    let frames = every() as f64;
    let memory = crate::host::host().and_then(|h| h.video_memory());
    let wait = textures_wait(memory);
    let hot_now = HOT[0].load(Ordering::Relaxed);
    let spare = u64::from(crate::pagebuf::card_tiles_spare());
    let room = room_tiles(hot_now, spare, memory, wait, cap(), headroom(), shed());
    HEAPS.store(!wait && memory.is_none_or(|[budget, used, ..]| used + (64 << 20) <= budget.saturating_sub(headroom())), Ordering::Relaxed);
    // Every page of the windows written straight in that has memory: its score.
    let windows: Vec<(Arc<crate::shadow::Shadow>, Arc<crate::pagebuf::Paged>)> = crate::shadow::direct_windows();
    let mut pages: Vec<Candidate> = Vec::new();
    let mut which: Vec<(usize, u32)> = Vec::new();
    let (min_in, cost) = (min_read(), write_cost());
    for (w, (shadow, paged)) in windows.iter().enumerate() {
        let Some(view) = paged.hot_view() else {
            continue;
        };
        let reads = shadow.window_reads_now();
        for (tile, &(has, hot)) in view.iter().enumerate() {
            let tile = tile as u32;
            let read = f64::from(reads.map_or(0, |r| r.take_since(tile))) / frames;
            let wrote = f64::from(paged.take_wrote(tile)) / frames;
            let Some(heat) = paged.heat(tile) else {
                continue;
            };
            // Half the last look's, half this one's.
            let mean = |at: usize, now: f64| {
                let was = f64::from(f32::from_bits(heat[at].load(Ordering::Relaxed)));
                let mean = 0.5 * was + 0.5 * now;
                heat[at].store((mean as f32).to_bits(), Ordering::Relaxed);
                mean
            };
            let (read, wrote) = (mean(0, read), mean(1, wrote));
            let score = read - cost * wrote;
            if has && (hot || score >= min_in) {
                pages.push(Candidate { score, hot });
                which.push((w, tile));
            }
        }
    }
    let (ins, outs) = select(&pages, usize::try_from(room).unwrap_or(usize::MAX), min_in, KEEP, SWAP, most_moves());
    *LOOK.lock().unwrap_or_else(|e| e.into_inner()) = [hot_now, room, u64::from(wait), pages.len() as u64, ins.len() as u64, outs.len() as u64];
    // By window, asked of each, and the window put on the next take's list.
    let mut by: Vec<(usize, Vec<u32>, Vec<u32>)> = Vec::new();
    let mut put = |i: usize, hot: bool| {
        let (w, tile) = which[i];
        let at = match by.iter().position(|b| b.0 == w) {
            Some(at) => at,
            None => {
                by.push((w, Vec::new(), Vec::new()));
                by.len() - 1
            }
        };
        if hot { by[at].1.push(tile) } else { by[at].2.push(tile) }
    };
    for &i in &ins {
        put(i, true);
    }
    for &i in &outs {
        put(i, false);
    }
    for (w, hot, cold) in by {
        let (shadow, paged) = &windows[w];
        paged.want_cold(&cold);
        paged.want_hot(&hot);
        shadow.hot_touch();
    }
}

/// The counts of [`HOT`] at the last [`report`].
static LAST: Mutex<[u64; 8]> = Mutex::new([0; 8]);

/// Every 600 frames, with the window reads' report (`crate::winreads`), over `frames` frames:
/// `hot_read` bytes read of hot pages, `pc_read` of windows in the PC's memory, `card_read` of
/// windows on the card (hot pages among them).
pub(crate) fn report(frames: f64, hot_read: u64, pc_read: u64, card_read: u64) {
    let now: [u64; 8] = std::array::from_fn(|i| HOT[i].load(Ordering::Relaxed));
    let d: [u64; 8] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
        *last = now;
        d
    };
    let look = *LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let sent = (d[3] + d[4]) as f64 / frames;
    let saved = hot_read as f64 / frames / crate::winreads::BUS_BYTES_A_MS;
    tracing::info!(
        "hot pages (VICTORY_PAGE_BUFFERS=4): {:.0} MB of window pages on tiles on the card ({} tiles; at most {} MB, the card's use under its budget less {} MB); \
         a frame: read from the card {:.1} MB (hot pages {:.1} MB), from the PC's memory {:.1} MB; sent for hot pages {:.2} MB \
         ({:.2} MB of CPU writes + {:.2} MB of pages moved whole); moved to the card {} and back {} over {frames:.0} frames ({} found no room); \
         card time saved about {saved:.2} ms a frame (hot reads at 6.4 GB/s; less the sends {:.2} ms); the last look: {} hot, room {} tiles, \
         textures waiting {}, {} candidates, {} in, {} out",
        mb(now[0] * TILE),
        now[0],
        cap() >> 20,
        headroom() >> 20,
        mb(card_read) / frames,
        mb(hot_read) / frames,
        mb(pc_read) / frames,
        sent / f64::from(1u32 << 20),
        mb(d[3]) / frames,
        mb(d[4]) / frames,
        d[1],
        d[2],
        d[5],
        (hot_read as f64 / frames - sent) / crate::winreads::BUS_BYTES_A_MS,
        look[0],
        look[1],
        look[2] != 0,
        look[3],
        look[4],
        look[5],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(score: f64, hot: bool) -> Candidate {
        Candidate { score, hot }
    }

    #[test]
    fn the_hottest_pages_go_to_the_card_while_there_is_room() {
        let pages = [c(10.0, false), c(50.0, false), c(30.0, false), c(5.0, false)];
        // Room for two, at least 8 a frame: 50 and 30.
        let (ins, outs) = select(&pages, 2, 8.0, KEEP, SWAP, 100);
        assert_eq!(ins, vec![1, 2]);
        assert!(outs.is_empty());
        // Room for all: 5 is under the line in.
        let (ins, _) = select(&pages, 10, 8.0, KEEP, SWAP, 100);
        assert_eq!(ins, vec![1, 2, 0]);
        // At most one move a look.
        let (ins, _) = select(&pages, 10, 8.0, KEEP, SWAP, 1);
        assert_eq!(ins, vec![1]);
    }

    #[test]
    fn a_hot_page_stays_until_it_is_read_half_the_line_in() {
        // Hot at 6 (under the 8 to go in, over the 4 to stay): stays, nothing moves.
        let (ins, outs) = select(&[c(6.0, true)], 4, 8.0, KEEP, SWAP, 100);
        assert!(ins.is_empty() && outs.is_empty());
        // At 3: goes back.
        let (ins, outs) = select(&[c(3.0, true)], 4, 8.0, KEEP, SWAP, 100);
        assert!(ins.is_empty());
        assert_eq!(outs, vec![0]);
        // A page waiting at 6 does not go in (under 8), whatever the room.
        let (ins, _) = select(&[c(6.0, false)], 4, 8.0, KEEP, SWAP, 100);
        assert!(ins.is_empty());
    }

    #[test]
    fn a_waiting_page_takes_a_hot_ones_place_only_at_twice_its_score() {
        // Full (room 1): 15 against a hot 10 stays out; 25 takes its place.
        let (ins, outs) = select(&[c(10.0, true), c(15.0, false)], 1, 8.0, KEEP, SWAP, 100);
        assert!(ins.is_empty() && outs.is_empty(), "no swap under twice");
        let (ins, outs) = select(&[c(10.0, true), c(25.0, false)], 1, 8.0, KEEP, SWAP, 100);
        assert_eq!((ins, outs), (vec![1], vec![0]));
    }

    #[test]
    fn past_the_room_the_coldest_hot_pages_go_back() {
        let pages = [c(10.0, true), c(40.0, true), c(20.0, true), c(90.0, false)];
        // Room for one: 40 stays, 10 and 20 go (the coldest first); then 90 outscores 40 twice
        // (90 >= 80) and takes its place.
        let (ins, outs) = select(&pages, 1, 8.0, KEEP, SWAP, 100);
        assert_eq!(outs, vec![0, 2, 1]);
        assert_eq!(ins, vec![3]);
        // Room 0 (the texture queue waits): every hot page goes, none comes.
        let (ins, outs) = select(&pages, 0, 8.0, KEEP, SWAP, 100);
        assert!(ins.is_empty());
        assert_eq!(outs.len(), 3);
    }

    #[test]
    fn the_room_follows_the_card_and_the_texture_queue() {
        const MB: u64 = 1 << 20;
        let (cap, headroom, shed) = (1024 * MB, 500 * MB, 1024);
        let memory = |budget: u64, used: u64| Some([budget * MB, used * MB, 0, 0]);
        // 1,000 MB under the line (10,800 - 500 - 9,300): 16,000 tiles more, capped at 16,384 in all.
        assert_eq!(room_tiles(0, 0, memory(10_800, 9_300), false, cap, headroom, shed), 16_000);
        assert_eq!(room_tiles(1000, 0, memory(10_800, 9_300), false, cap, headroom, shed), 16_384);
        // Spare tiles in the pool's heaps count as room.
        assert_eq!(room_tiles(0, 100, memory(10_800, 10_300), false, cap, headroom, shed), 100);
        // 64 MB over the line: 1,024 tiles fewer than the hot ones now.
        assert_eq!(room_tiles(2000, 0, memory(10_800, 10_364), false, cap, headroom, shed), 976);
        // The texture queue waits: the shed step fewer, wherever the line is.
        assert_eq!(room_tiles(2000, 0, memory(10_800, 5_000), true, cap, headroom, shed), 976);
        assert_eq!(room_tiles(500, 0, memory(10_800, 5_000), true, cap, headroom, shed), 0);
    }
}
