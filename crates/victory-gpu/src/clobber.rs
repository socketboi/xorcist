//! Diagnostics (`VICTORY_CLOBBER_WATCH=1`; off by default, and cheap when
//! on): the moments the layer puts older bytes over what the card wrote, one
//! log line each with the frame, so that a white-out seen in play can be
//! matched with a line of the log.
//!
//! Why: in #1387 and #2259 (RTX 5080 and 5070 Ti, ray tracing off, night
//! driving) the whole picture turns almost white at once and then fades back
//! over 10 to 25 s; in #2259 it starts again as soon as it has faded. Nothing
//! in the log marks the moment. The title meters the scene's light into two
//! small float targets that it reads back on the CPU every frame (`list.rs`,
//! `read_back`), and the shader writes it keeps in big write-combined buffers
//! are left on the card (`shadow.rs`, `wc_no_back`): a value of that kind
//! that is reset, or fed one bad reading, and then adapts back at its own
//! speed looks just like this. Three kinds of event are counted:
//!
//! - **sent over shader writes left on the card**: a refresh sends title
//!   bytes over a range of a copy whose shader writes are not copied back,
//!   where shaders were declared to write within the last
//!   `VICTORY_CLOBBER_FRAMES` frames (16 unset), and title memory differs
//!   from the CPU's side there. On the card the shaders' bytes may be the
//!   newer ones: what goes up is the title's last bytes, older than them;
//! - **made again**: a copy of title memory is made where a copy freed within
//!   those frames held shader writes left on the card (only once that copy
//!   was freed: a new one made while the old waits for a submission to end is
//!   not seen). It starts from title memory, which never had them;
//! - **a read-back jumps**: a read-back of one row of at most 96 bytes (the
//!   light metering's 5x1 and 1x1 float targets) lands a value that is not
//!   finite, all zeros after a landing that was not, or a value 16 times
//!   larger or smaller than the last landing at the same address had.
//!
//! Each line has the copy's title address and size, the range, the frames
//! since, and a hash of the bytes that were there and of those put there, so
//! that the same buffer can be followed through a run. Each kind logs its
//! first 64 events, then every 256th; while anything happens, a line every
//! 5 s has the counts, with what [`crate::shadow`]'s re-takes that send only
//! what changed (`VICTORY_WC_KEEP_LEFT`) did meanwhile.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Whether the watch is on (`VICTORY_CLOBBER_WATCH=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_CLOBBER_WATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(frames = window(), "clobber watch on (VICTORY_CLOBBER_WATCH=1): lines name what puts older bytes over what the card wrote");
        }
        on
    })
}

/// How many frames back a shader write counts as recent
/// (`VICTORY_CLOBBER_FRAMES`, 16 unset).
pub(crate) fn window() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_CLOBBER_FRAMES").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0).unwrap_or(16)
    })
}

/// The frame now (frames begun so far).
pub(crate) fn frame() -> u64 {
    crate::frame::current()
}

/// A 64-bit FNV-1a hash of `bytes`: to tell the same bytes again in a log.
pub(crate) fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Whether the `n`th event of a kind (from 0) gets a line of its own.
fn says(n: u64) -> bool {
    n < 64 || n.is_multiple_of(256)
}

/// Most ranges a copy keeps ([`note_range`]); past that they are joined into
/// the span that holds them all.
const MOST_RANGES: usize = 32;

/// Notes that shaders write offsets `[from, to)` of a copy in `frame`, in
/// `ranges` (offsets and the last frame), joining a range it touches.
pub(crate) fn note_range(ranges: &mut Vec<(usize, usize, u64)>, from: usize, to: usize, frame: u64) {
    if from >= to {
        return;
    }
    let (mut a, mut b) = (from, to);
    ranges.retain(|&(f, t, _)| {
        let touches = f <= b && a <= t;
        if touches {
            a = a.min(f);
            b = b.max(t);
        }
        !touches
    });
    ranges.push((a, b, frame));
    if ranges.len() > MOST_RANGES {
        let lo = ranges.iter().map(|r| r.0).min().unwrap_or(a);
        let hi = ranges.iter().map(|r| r.1).max().unwrap_or(b);
        ranges.clear();
        ranges.push((lo, hi, frame));
    }
}

/// The part of `[from, to)` that a range of `ranges` noted within `window`
/// frames of `now` holds (the span from the first such byte to the last), and
/// the frames since the latest of them.
pub(crate) fn recent(ranges: &[(usize, usize, u64)], from: usize, to: usize, now: u64, window: u64) -> Option<(usize, usize, u64)> {
    let mut found: Option<(usize, usize, u64)> = None;
    for &(f, t, at) in ranges {
        let ago = now.saturating_sub(at);
        let (a, b) = (f.max(from), t.min(to));
        if ago > window || a >= b {
            continue;
        }
        found = Some(match found {
            Some((x, y, z)) => (x.min(a), y.max(b), z.min(ago)),
            None => (a, b, ago),
        });
    }
    found
}

/// The first dword (from `at`, whole words of both) where `before` and
/// `after` differ: its offset from `at`, and both values.
fn first_change(before: &[u8], after: &[u8]) -> Option<(usize, u32, u32)> {
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    before.chunks_exact(4).zip(after.chunks_exact(4)).enumerate().find(|(_, (x, y))| x != y).map(|(i, (x, y))| (4 * i, word(x), word(y)))
}

/// Counts since the last count line, and events since the start, by kind.
struct Counts {
    sent: [AtomicU64; 2],
    made: AtomicU64,
    jumps: AtomicU64,
    keep: [AtomicU64; 3],
    events: [AtomicU64; 3],
    line: Mutex<Option<std::time::Instant>>,
}

static COUNTS: Counts = Counts {
    sent: [const { AtomicU64::new(0) }; 2],
    made: AtomicU64::new(0),
    jumps: AtomicU64::new(0),
    keep: [const { AtomicU64::new(0) }; 3],
    events: [const { AtomicU64::new(0) }; 3],
    line: Mutex::new(None),
};

/// The `n`th event (from 0) of kind `kind`.
fn event(kind: usize) -> u64 {
    COUNTS.events[kind].fetch_add(1, Ordering::Relaxed)
}

/// A refresh is about to put `title` over `held` (the CPU's side) at offsets
/// `[from, to)` of the copy numbered `id` (title memory `start`, `len`
/// bytes), whose shaders wrote there `ago` frames back and leave what they
/// write on the card. Logged if the bytes differ.
#[allow(clippy::too_many_arguments)] // what the line says
pub(crate) fn sent(id: u64, start: u64, len: u64, from: usize, to: usize, ago: u64, held: &[u8], title: &[u8]) {
    let Some((at, was, now)) = first_change(held, title) else {
        return;
    };
    COUNTS.sent[0].fetch_add(1, Ordering::Relaxed);
    COUNTS.sent[1].fetch_add((to - from) as u64, Ordering::Relaxed);
    let n = event(0);
    if says(n) {
        tracing::warn!(
            frame = frame(),
            copy = id,
            title = format_args!("{start:#x}"),
            bytes = len,
            range = format_args!("{from:#x}..{to:#x}"),
            frames_since_shader_write = ago,
            held_hash = format_args!("{:016x}", hash(held)),
            title_hash = format_args!("{:016x}", hash(title)),
            first_changed = format_args!("{:#x}: {was:#010x} ({}) -> {now:#010x} ({})", from + at, f32::from_bits(was), f32::from_bits(now)),
            events = n + 1,
            "clobber watch: a refresh sends title bytes over shader writes left on the card"
        );
    }
    count_line();
}

/// A copy of title memory `[start, start + len)` (numbered `id`) is made
/// where the copy numbered `old` (title memory `old_start`, `old_len` bytes),
/// freed meanwhile, held shader writes left on the card `ago` frames back.
pub(crate) fn made_again(id: u64, start: u64, len: u64, old: u64, old_start: u64, old_len: u64, ago: u64) {
    COUNTS.made.fetch_add(1, Ordering::Relaxed);
    let n = event(1);
    if says(n) {
        tracing::warn!(
            frame = frame(),
            copy = id,
            title = format_args!("{start:#x}"),
            bytes = len,
            freed_copy = old,
            freed_title = format_args!("{old_start:#x}"),
            freed_bytes = old_len,
            frames_since_shader_write = ago,
            events = n + 1,
            "clobber watch: a copy is made again from title memory where the one freed held shader writes left on the card"
        );
    }
    count_line();
}

/// Copies freed that held shader writes left on the card: title memory, the
/// copy's number, and the frame of their last write ([`freed`], [`made`]).
static FREED: Mutex<Vec<(u64, u64, u64, u64)>> = Mutex::new(Vec::new());

/// Most freed copies remembered.
const MOST_FREED: usize = 64;

/// The copy numbered `id` of title memory `[start, start + len)`, whose
/// shaders last left writes on the card in frame `wrote`, is freed.
pub(crate) fn freed(start: u64, len: u64, id: u64, wrote: u64) {
    let mut freed = FREED.lock().unwrap_or_else(|e| e.into_inner());
    remember(&mut freed, (start, len, id, wrote), frame(), window());
}

/// [`freed`] into `list`: entries older than `window` frames go, and the
/// oldest when it is full.
fn remember(list: &mut Vec<(u64, u64, u64, u64)>, entry: (u64, u64, u64, u64), now: u64, window: u64) {
    list.retain(|e| now.saturating_sub(e.3) <= window && !(e.0 == entry.0 && e.1 == entry.1));
    if list.len() >= MOST_FREED {
        list.remove(0);
    }
    list.push(entry);
}

/// A copy numbered `id` of title memory `[start, start + len)` is made.
pub(crate) fn made(start: u64, len: u64, id: u64) {
    let now = frame();
    let hit = {
        let mut freed = FREED.lock().unwrap_or_else(|e| e.into_inner());
        if freed.is_empty() {
            return;
        }
        overlapping(&mut freed, start, len, now, window())
    };
    if let Some((old_start, old_len, old, wrote)) = hit {
        made_again(id, start, len, old, old_start, old_len, now.saturating_sub(wrote));
    }
}

/// The entry of `list` within `window` frames of `now` whose memory overlaps
/// `[start, start + len)`, taken out (one is told once).
fn overlapping(list: &mut Vec<(u64, u64, u64, u64)>, start: u64, len: u64, now: u64, window: u64) -> Option<(u64, u64, u64, u64)> {
    let i = list.iter().position(|e| now.saturating_sub(e.3) <= window && e.0 < start + len && start < e.0 + e.1)?;
    Some(list.remove(i))
}

/// What a read-back of `now` after one of `before` looks like, if it jumps:
/// a value not finite, all zeros after values that were not, or a value 16
/// times larger or smaller than the one before it at the same place (both
/// above 1e-30 in size).
pub(crate) fn jump(before: &[f32], now: &[f32]) -> Option<&'static str> {
    const FACTOR: f32 = 16.0;
    if now.iter().any(|v| !v.is_finite()) {
        return Some("a value that is not finite");
    }
    if before.len() != now.len() || before.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if now.iter().all(|&v| v == 0.0) && before.iter().any(|&v| v != 0.0) {
        return Some("all zeros after values that were not");
    }
    let tiny = 1e-30;
    before
        .iter()
        .zip(now)
        .any(|(&b, &n)| b.abs() > tiny && n.abs() > tiny && (n.abs() / b.abs() >= FACTOR || b.abs() / n.abs() >= FACTOR))
        .then_some("a value 16 times the one before it, or a sixteenth")
}

/// The last values each small read-back landed, by title address.
static READ_BACKS: Mutex<BTreeMap<usize, Vec<f32>>> = Mutex::new(BTreeMap::new());

/// Most addresses kept.
const MOST_READ_BACKS: usize = 256;

/// A read-back landed `values` (one row, as floats) at title address `at`.
pub(crate) fn read_back(at: usize, values: &[f32]) {
    let before = {
        let mut map = READ_BACKS.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MOST_READ_BACKS && !map.contains_key(&at) {
            map.clear();
        }
        map.insert(at, values.to_vec())
    };
    let Some(before) = before else {
        return;
    };
    let Some(what) = jump(&before, values) else {
        return;
    };
    COUNTS.jumps.fetch_add(1, Ordering::Relaxed);
    let n = event(2);
    if says(n) {
        tracing::warn!(
            frame = frame(),
            to = format_args!("{at:#x}"),
            bytes = 4 * values.len(),
            before = ?before,
            now = ?values,
            events = n + 1,
            "clobber watch: a small read-back jumps: {what}"
        );
    }
    count_line();
}

/// A refresh of a copy whose shader writes stay on the card took `looked`
/// bytes that the title did not write since, of which `sent` bytes differed
/// and went up (`crate::shadow`'s `keep_left`). Counted for the count line.
pub(crate) fn kept(looked: u64, sent: u64) {
    COUNTS.keep[0].fetch_add(1, Ordering::Relaxed);
    COUNTS.keep[1].fetch_add(looked, Ordering::Relaxed);
    COUNTS.keep[2].fetch_add(sent, Ordering::Relaxed);
}

/// The count line, at most every 5 s.
fn count_line() {
    const EVERY: std::time::Duration = std::time::Duration::from_secs(5);
    let now = std::time::Instant::now();
    {
        let mut line = COUNTS.line.lock().unwrap_or_else(|e| e.into_inner());
        match *line {
            Some(last) if now.duration_since(last) < EVERY => return,
            None => {
                *line = Some(now);
                return;
            }
            _ => *line = Some(now),
        }
    }
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    tracing::info!(
        "clobber watch (VICTORY_CLOBBER_WATCH), last 5 s: {} refreshes sent title bytes over shader writes left on the card ({} KB), {} copies made again over them, {} small read-backs jumped; re-takes the title wrote nothing for that sent only what changed (VICTORY_WC_KEEP_LEFT): {} runs, {} KB looked at, {} KB sent",
        take(&COUNTS.sent[0]),
        take(&COUNTS.sent[1]) >> 10,
        take(&COUNTS.made),
        take(&COUNTS.jumps),
        take(&COUNTS.keep[0]),
        take(&COUNTS.keep[1]) >> 10,
        take(&COUNTS.keep[2]) >> 10,
    );
}

/// Asks for the count line (once a frame, by the presenting thread): the
/// re-takes are counted without a line of their own.
pub(crate) fn tick() {
    if on() && COUNTS.keep[0].load(Ordering::Relaxed) != 0 {
        count_line();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_join_where_they_touch_and_stay_few() {
        let mut ranges = Vec::new();
        note_range(&mut ranges, 0x100, 0x200, 1);
        note_range(&mut ranges, 0x200, 0x300, 2);
        note_range(&mut ranges, 0x1000, 0x1010, 3);
        ranges.sort_unstable();
        assert_eq!(ranges, [(0x100, 0x300, 2), (0x1000, 0x1010, 3)]);
        // An empty range is nothing.
        note_range(&mut ranges, 0x5000, 0x5000, 4);
        assert_eq!(ranges.len(), 2);
        // Past the most, one span holds them all (two now, and 31 more).
        for i in 0..MOST_RANGES - 1 {
            note_range(&mut ranges, 0x10_0000 + 0x100 * i * 2, 0x10_0000 + 0x100 * i * 2 + 0x10, 9);
        }
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].0, 0x100);
        assert_eq!(ranges[0].2, 9);
        assert!(ranges[0].1 > 0x10_0000);
    }

    #[test]
    fn only_recent_ranges_count_and_only_where_they_overlap() {
        let ranges = [(0x100, 0x200, 20), (0x400, 0x500, 30)];
        // Both recent at frame 31: the span of the parts inside, the latest write.
        assert_eq!(recent(&ranges, 0x180, 0x480, 31, 16), Some((0x180, 0x480, 1)));
        // At frame 40 only the second is recent.
        assert_eq!(recent(&ranges, 0x180, 0x480, 40, 16), Some((0x400, 0x480, 10)));
        // Outside both.
        assert_eq!(recent(&ranges, 0x200, 0x400, 31, 16), None);
        // Too long ago.
        assert_eq!(recent(&ranges, 0x0, 0x1000, 100, 16), None);
    }

    #[test]
    fn the_first_change_is_found_by_dword() {
        let a = [1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];
        let mut b = a;
        assert_eq!(first_change(&a, &b), None);
        b[5] = 9;
        assert_eq!(first_change(&a, &b), Some((4, 2, 0x902)));
    }

    #[test]
    fn a_copy_made_again_is_told_once_while_recent() {
        let mut list = Vec::new();
        remember(&mut list, (0x1000, 0x100, 7, 50), 50, 16);
        // Not overlapping.
        assert_eq!(overlapping(&mut list, 0x2000, 0x10, 52, 16), None);
        // Overlapping, but too late.
        assert_eq!(overlapping(&mut list.clone(), 0x1080, 0x10, 70, 16), None);
        // Overlapping and recent: told, then gone.
        assert_eq!(overlapping(&mut list, 0x1080, 0x1000, 60, 16), Some((0x1000, 0x100, 7, 50)));
        assert!(list.is_empty());
        // Old entries go as new ones come; the same memory is kept once.
        remember(&mut list, (0x1000, 0x100, 7, 1), 1, 16);
        remember(&mut list, (0x3000, 0x100, 8, 30), 30, 16);
        remember(&mut list, (0x3000, 0x100, 9, 31), 31, 16);
        assert_eq!(list, [(0x3000, 0x100, 9, 31)]);
        for i in 0..2 * MOST_FREED as u64 {
            remember(&mut list, (0x10_0000 + 0x1000 * i, 0x10, i, 40), 40, 16);
        }
        assert_eq!(list.len(), MOST_FREED);
    }

    #[test]
    fn read_backs_that_jump_are_told_and_others_are_not() {
        // A slow change, as exposure adapting.
        assert_eq!(jump(&[0.5, 0.25, 1.0, 1.0], &[0.55, 0.2, 1.0, 1.0]), None);
        // Not finite.
        assert!(jump(&[0.5, 0.5], &[f32::NAN, 0.5]).is_some());
        assert!(jump(&[0.5, 0.5], &[f32::INFINITY, 0.5]).is_some());
        // All zeros after a reading.
        assert!(jump(&[0.5, 0.0], &[0.0, 0.0]).is_some());
        assert_eq!(jump(&[0.0, 0.0], &[0.0, 0.0]), None);
        // Sixteen times either way.
        assert!(jump(&[0.5, 1.0], &[8.0, 1.0]).is_some());
        assert!(jump(&[0.5, 1.0], &[0.5, 1.0 / 16.0]).is_some());
        assert_eq!(jump(&[0.5, 1.0], &[7.9, 1.0]), None);
        // A value from or to zero alone is no ratio.
        assert_eq!(jump(&[0.0, 1.0], &[5.0, 1.0]), None);
        // A change of shape is not compared.
        assert_eq!(jump(&[0.5], &[0.5, 9.0]), None);
    }

    #[test]
    fn lines_are_the_first_ones_then_a_few() {
        assert!((0..64).all(says));
        assert!(!says(64) && !says(255) && says(256) && says(512) && !says(513));
    }

    #[test]
    fn hashes_tell_bytes_apart() {
        assert_eq!(hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_ne!(hash(&[1, 2, 3, 4]), hash(&[1, 2, 3, 5]));
    }
}
