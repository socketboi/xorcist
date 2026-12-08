//! Diagnostics: a map of title memory in 64 KiB pages, saying for every
//! page what it was declared as, who wrote and who read it in which frame,
//! and how many bytes of it are held on the card as a copy and as a host
//! texture. It only counts and logs; nothing is decided from it. It is for
//! designing the memory system: how much title memory only the card ever
//! reads, how much the title writes every frame, how much is written once
//! and then only read, and how much is held on the card twice.
//!
//! Title memory lives at console addresses from 0x10000 up to 64 GiB
//! (0x10_0000_0000), which is 1,048,576 pages. The table for them is made
//! once, zeroed, when the map is first used; the system only gives it
//! memory where pages are noted, and the report only looks at the 4 MiB
//! stretches something was noted in. The calls take no lock and allocate
//! nothing: a few atomics a page of the range.
//!
//! Off by default; `VICTORY_PAGE_MAP=1` turns it on. Every call returns at
//! once when it is off. [`report`], called once a frame, logs the summary
//! every 600 frames.
//!
//! The counts are not exact where threads note the same page in the same
//! instant (a frame may be counted twice); that is rare and does not move
//! a page between classes.

// The calls are wired into the crate after this module is written; until
// then nothing calls them.
#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a page was declared as ([`declare`]); a page may be several.
pub(crate) const TEXTURE: u16 = 1 << 0;
pub(crate) const BUFFER: u16 = 1 << 1;
pub(crate) const RENDER_TARGET: u16 = 1 << 2;
pub(crate) const DEPTH: u16 = 1 << 3;
/// Named through an unordered access view.
pub(crate) const UAV: u16 = 1 << 4;
/// The ray-tracing arena.
pub(crate) const RT_ARENA: u16 = 1 << 5;
/// An acceleration structure.
pub(crate) const ACCEL: u16 = 1 << 6;
/// A heap of the title's, or descriptors.
pub(crate) const HEAP: u16 = 1 << 7;
pub(crate) const OTHER: u16 = 1 << 8;

/// The first address covered and the one after the last.
const BASE: u64 = 0x1_0000;
const END: u64 = 0x10_0000_0000;
/// A page is 64 KiB.
const SHIFT: u32 = 16;
const PAGES: usize = (END >> SHIFT) as usize;
/// Pages are marked as used in stretches of 64 (4 MiB).
const STRETCH_SHIFT: u32 = 6;
/// Frames between two reports.
const EVERY: u64 = 600;

/// The four things noted of a page, in the order of `last` and `count`.
const CPU_WRITE: usize = 0;
const GPU_READ: usize = 1;
const GPU_WRITE: usize = 2;
const CPU_READ: usize = 3;

/// One 64 KiB page of title memory. All zero is a page nothing is known of.
#[repr(C)]
struct Page {
    /// The frame (its low 32 bits) of the last CPU write, GPU read, GPU
    /// write that landed in title memory, and CPU read. It means nothing
    /// while the count beside it is zero.
    last: [AtomicU32; 4],
    /// In how many distinct frames each of them happened.
    count: [AtomicU32; 4],
    /// What `count` was at the last report (written by the report only).
    seen: [AtomicU32; 4],
    /// KiB of live card copies that cover the page.
    card: AtomicU32,
    /// KiB of live host textures made from the page.
    texture: AtomicU32,
    declared: AtomicU16,
}

struct Table {
    pages: Box<[Page]>,
    /// By stretch of 64 pages: whether anything was ever noted in it.
    used: Box<[AtomicU8]>,
    /// The frame of the first [`report`] call and of the last report
    /// (`u64::MAX`: none yet).
    start: AtomicU64,
    reported: AtomicU64,
}

/// Whether the map is kept (`VICTORY_PAGE_MAP=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_MAP").is_some_and(|v| v == "1"))
}

fn table() -> Option<&'static Table> {
    if !on() {
        return None;
    }
    static TABLE: OnceLock<Table> = OnceLock::new();
    Some(TABLE.get_or_init(|| {
        tracing::info!(
            pages = PAGES,
            table_mb = (PAGES * std::mem::size_of::<Page>()) >> 20,
            "page map: title memory up to 64 GiB is followed in 64 KiB pages, a summary every 600 frames (VICTORY_PAGE_MAP=1)"
        );
        Table::new()
    }))
}

/// The part of a range that the map covers: its first address and the one
/// after its last, or none when no byte of it is covered.
fn clamp(addr: u64, len: u64) -> Option<(u64, u64)> {
    let lo = addr.max(BASE);
    let hi = addr.saturating_add(len).min(END);
    (lo < hi).then_some((lo, hi))
}

/// The pages of a clamped range, each with the part of the range in it.
fn pieces(lo: u64, hi: u64) -> impl Iterator<Item = (usize, u64, u64)> {
    ((lo >> SHIFT)..=((hi - 1) >> SHIFT)).map(move |i| (i as usize, lo.max(i << SHIFT), hi.min((i + 1) << SHIFT)))
}

/// A page's share, in KiB, of a range's bytes: the KiB boundaries the part
/// in the page reaches. The shares of a range add up to its length in KiB
/// (to within one), a page never gets more than 64, and the same range
/// gives the same shares when it is taken away again.
fn kib(lo: u64, hi: u64) -> u32 {
    ((hi >> 10) - (lo >> 10)) as u32
}

/// Notes that something happened in frame `frame`: the count goes up when
/// it is the first time in that frame.
fn note(last: &AtomicU32, count: &AtomicU32, frame: u32) {
    // The usual case writes nothing, so threads do not take the line from
    // each other.
    if last.load(Relaxed) == frame && count.load(Relaxed) != 0 {
        return;
    }
    if last.swap(frame, Relaxed) != frame || count.load(Relaxed) == 0 {
        count.fetch_add(1, Relaxed);
    }
}

impl Table {
    fn new() -> Table {
        let layout = std::alloc::Layout::array::<Page>(PAGES).expect("the page table's size");
        // SAFETY: the layout is not empty. A `Page` is atomic integers only,
        // for which zeroed bytes are a value (zero), so the zeroed block is
        // `PAGES` pages; the box frees it with the layout it was made with.
        let pages = unsafe {
            let block = std::alloc::alloc_zeroed(layout).cast::<Page>();
            if block.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(block, PAGES))
        };
        Table {
            pages,
            used: (0..PAGES >> STRETCH_SHIFT).map(|_| AtomicU8::new(0)).collect(),
            start: AtomicU64::new(0),
            reported: AtomicU64::new(u64::MAX),
        }
    }

    /// Runs `f` for every page of the range, with the part of the range in it.
    fn each(&self, addr: u64, len: u64, mut f: impl FnMut(&Page, u64, u64)) {
        let Some((lo, hi)) = clamp(addr, len) else { return };
        for (i, a, b) in pieces(lo, hi) {
            let used = &self.used[i >> STRETCH_SHIFT];
            if used.load(Relaxed) == 0 {
                used.store(1, Relaxed);
            }
            f(&self.pages[i], a, b);
        }
    }

    fn declare(&self, addr: u64, len: u64, flags: u16) {
        self.each(addr, len, |page, _, _| {
            page.declared.fetch_or(flags, Relaxed);
        });
    }

    fn undeclare(&self, addr: u64, len: u64) {
        self.each(addr, len, |page, _, _| page.declared.store(0, Relaxed));
    }

    fn touch(&self, what: usize, addr: u64, len: u64, frame: u64) {
        let frame = frame as u32;
        self.each(addr, len, |page, _, _| note(&page.last[what], &page.count[what], frame));
    }

    /// Adds a range's bytes to, or takes them from, the pages' card-copy
    /// (`texture` false) or host-texture figures.
    fn held(&self, texture: bool, addr: u64, len: u64, alive: bool) {
        self.each(addr, len, |page, a, b| {
            let field = if texture { &page.texture } else { &page.card };
            let share = kib(a, b);
            if alive {
                field.fetch_add(share, Relaxed);
            } else {
                // Not below zero, should something be taken that was never added.
                let _ = field.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(share)));
            }
        });
    }

    /// What a page holds now. `mark` also starts its next window.
    fn sample(&self, index: usize, mark: bool) -> PageSample {
        let page = &self.pages[index];
        let count: [u32; 4] = std::array::from_fn(|k| page.count[k].load(Relaxed));
        let window = std::array::from_fn(|k| count[k].wrapping_sub(page.seen[k].load(Relaxed)));
        if mark {
            for k in 0..4 {
                if window[k] != 0 {
                    page.seen[k].store(count[k], Relaxed);
                }
            }
        }
        PageSample {
            declared: page.declared.load(Relaxed),
            last: std::array::from_fn(|k| page.last[k].load(Relaxed)),
            count,
            window,
            card_kib: page.card.load(Relaxed),
            texture_kib: page.texture.load(Relaxed),
        }
    }

    /// Every page of the stretches something was noted in.
    fn summary(&self, window: u32, since: u32) -> Summary {
        let mut summary = Summary::default();
        for (stretch, used) in self.used.iter().enumerate() {
            if used.load(Relaxed) == 0 {
                continue;
            }
            for index in stretch << STRETCH_SHIFT..(stretch + 1) << STRETCH_SHIFT {
                summary.add(&self.sample(index, true), window, since);
            }
        }
        summary
    }
}

/// The title's memory at `addr` is of the kinds in `flags` ([`TEXTURE`]
/// and the others, or-ed). Added to what its pages were declared before.
pub(crate) fn declare(addr: u64, len: u64, flags: u16) {
    if let Some(table) = table() {
        table.declare(addr, len, flags);
    }
}

/// The memory is declared nothing any more: every page the range reaches
/// into loses all its kinds, also those another range gave it.
pub(crate) fn undeclare(addr: u64, len: u64) {
    if let Some(table) = table() {
        table.undeclare(addr, len);
    }
}

/// The title wrote the range in frame `frame`.
pub(crate) fn cpu_wrote(addr: u64, len: u64, frame: u64) {
    if let Some(table) = table() {
        table.touch(CPU_WRITE, addr, len, frame);
    }
}

/// The card read the range (a draw, dispatch or copy used it).
pub(crate) fn gpu_read(addr: u64, len: u64, frame: u64) {
    if let Some(table) = table() {
        table.touch(GPU_READ, addr, len, frame);
    }
}

/// The card wrote the range and the bytes landed back in title memory.
pub(crate) fn gpu_wrote(addr: u64, len: u64, frame: u64) {
    if let Some(table) = table() {
        table.touch(GPU_WRITE, addr, len, frame);
    }
}

/// The title read the range.
pub(crate) fn cpu_read(addr: u64, len: u64, frame: u64) {
    if let Some(table) = table() {
        table.touch(CPU_READ, addr, len, frame);
    }
}

/// A copy of the range in the card's memory was made (`alive`) or freed.
pub(crate) fn card_copy(addr: u64, len: u64, alive: bool) {
    if let Some(table) = table() {
        table.held(false, addr, len, alive);
    }
}

/// A host texture was made from the range (`alive`) or freed.
pub(crate) fn host_texture(addr: u64, len: u64, alive: bool) {
    if let Some(table) = table() {
        table.held(true, addr, len, alive);
    }
}

/// Of title memory `[addr, addr + len)`: the bytes that lie in pages the
/// CPU or the card was ever noted to write, and of those the bytes in pages
/// the card was noted to write. `None` when the map is off.
pub(crate) fn written_bytes(addr: u64, len: u64) -> Option<(u64, u64)> {
    let table = table()?;
    let (lo, hi) = clamp(addr, len)?;
    let (mut any, mut card) = (0, 0);
    for (i, a, b) in pieces(lo, hi) {
        let page = &table.pages[i];
        let gpu = page.count[GPU_WRITE].load(Relaxed) != 0;
        if gpu || page.count[CPU_WRITE].load(Relaxed) != 0 {
            any += b - a;
        }
        if gpu {
            card += b - a;
        }
    }
    Some((any, card))
}

/// Once a frame: every 600 frames the summary goes to the log. The first
/// call only notes where the count of frames starts.
pub(crate) fn report(frame: u64) {
    let Some(table) = table() else { return };
    let last = table.reported.load(Relaxed);
    if last == u64::MAX {
        if table.reported.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok() {
            table.start.store(frame, Relaxed);
        }
        return;
    }
    if frame < last.saturating_add(EVERY) || table.reported.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let frames = |from: u64| u32::try_from(frame.saturating_sub(from)).unwrap_or(u32::MAX);
    let (window, since) = (frames(last), frames(table.start.load(Relaxed)));
    for line in table.summary(window, since).lines(frame, window, since) {
        tracing::info!("{line}");
    }
}

/// Whether a page is cold for `crate::ramtrim` (`VICTORY_RAM_TRIM=soft`):
/// declared as title memory of some kind, and nothing the map notes (title
/// write found by write watching, card read, card write landed, title read)
/// in the last `idle` frames as of `frame`; a page with nothing noted at all
/// only once the map has followed it `idle` frames (`followed`). The title's
/// own CPU reads are not seen by the map, so this is a guess that
/// `crate::ramtrim` checks afterwards by what comes back into memory.
pub(crate) fn idle_page(page: &PageSample, frame: u32, idle: u32, followed: u32) -> bool {
    if page.declared == 0 || idle == 0 {
        return false;
    }
    if !page.touched() {
        return followed >= idle;
    }
    (0..4).all(|k| page.count[k] == 0 || frame.wrapping_sub(page.last[k]) >= idle)
}

/// For `crate::ramtrim`: from page `from` (an index, 0 at the first covered
/// address) on, the runs of title memory whose 64 KiB pages are idle
/// ([`idle_page`]) as of frame `frame`, as (address, bytes), at most `most`
/// pages in all; and the page to go on from next time (0: the end was
/// reached). Only the 4 MiB stretches something was noted in are looked at.
/// Nothing when the map is off.
pub(crate) fn idle_runs(from: usize, frame: u64, idle: u32, most: usize) -> (Vec<(u64, u64)>, usize) {
    let Some(table) = table() else { return (Vec::new(), 0) };
    let start = table.start.load(Relaxed);
    if table.reported.load(Relaxed) == u64::MAX {
        return (Vec::new(), 0);
    }
    let followed = u32::try_from(frame.saturating_sub(start)).unwrap_or(u32::MAX);
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut taken = 0usize;
    let mut stretch = from >> STRETCH_SHIFT;
    while stretch < table.used.len() {
        if table.used[stretch].load(Relaxed) != 0 {
            for index in (stretch << STRETCH_SHIFT).max(from)..(stretch + 1) << STRETCH_SHIFT {
                if !idle_page(&table.sample(index, false), frame as u32, idle, followed) {
                    continue;
                }
                let at = (index as u64) << SHIFT;
                match runs.last_mut() {
                    Some((a, len)) if *a + *len == at => *len += 1 << SHIFT,
                    _ => runs.push((at, 1 << SHIFT)),
                }
                taken += 1;
                if taken >= most {
                    return (runs, index + 1);
                }
            }
        }
        stretch += 1;
    }
    (runs, 0)
}

/// A page's figures at one moment.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct PageSample {
    pub(crate) declared: u16,
    /// Frame of the last CPU write, GPU read, GPU write, CPU read.
    pub(crate) last: [u32; 4],
    /// Distinct frames of each since the start.
    pub(crate) count: [u32; 4],
    /// Distinct frames of each since the last report.
    pub(crate) window: [u32; 4],
    pub(crate) card_kib: u32,
    pub(crate) texture_kib: u32,
}

/// What happened to a page over some frames. A page is in one class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// The card read it and the title did not write it.
    GpuOnly,
    /// The title wrote it and the card read it in more than half of the
    /// frames, the last write and the last read in the same frame or in
    /// neighbouring ones.
    Streamed,
    /// The card read it, and the title wrote it in at most two frames
    /// since the start.
    WrittenOnce,
    /// The card wrote it (landed), the title did not.
    GpuWritten,
    /// Both the card and the title wrote it.
    GpuAndCpuWritten,
    /// The title wrote or read it and the card did neither.
    CpuOnly,
    /// The title wrote it in more than two frames and the card read it,
    /// not every frame.
    Mixed,
    /// Nothing happened to it. Over the whole run these are the pages
    /// declared and never touched.
    Untouched,
}

const CLASSES: [(Class, &str); 8] = [
    (Class::GpuOnly, "gpu-only"),
    (Class::Streamed, "streamed"),
    (Class::WrittenOnce, "written-once"),
    (Class::GpuWritten, "gpu-written"),
    (Class::GpuAndCpuWritten, "gpu+cpu-written"),
    (Class::CpuOnly, "cpu-only"),
    (Class::Mixed, "mixed"),
    (Class::Untouched, "untouched"),
];

/// The declared kinds the summary tells apart, a page being the first it is.
const KINDS: [(u16, &str); 6] = [
    (RENDER_TARGET | DEPTH, "rt"),
    (RT_ARENA | ACCEL, "arena"),
    (TEXTURE, "texture"),
    (BUFFER, "buffer"),
    (u16::MAX, "other"),
    (0, "undeclared"),
];

/// Which row of [`KINDS`] a page declared as `declared` is counted in.
fn kind(declared: u16) -> usize {
    KINDS.iter().position(|(flags, _)| declared & flags != 0).unwrap_or(KINDS.len() - 1)
}

/// The class of a page from in how many distinct frames (of `frames`) the
/// title wrote it, the card read it, the card wrote it and the title read
/// it. `writes` is the title's writes since the start, `last` the frames
/// of the last of each. A page nothing happened to has a class only when
/// it is `known` (declared, or touched before).
fn classify(n: [u32; 4], writes: u32, last: [u32; 4], frames: u32, known: bool) -> Option<Class> {
    let [cpu_wrote, gpu_read, gpu_wrote, cpu_read] = n;
    if cpu_wrote | gpu_read | gpu_wrote | cpu_read == 0 {
        return known.then_some(Class::Untouched);
    }
    let most = |n: u32| u64::from(n) * 2 > u64::from(frames);
    let together = (last[CPU_WRITE].wrapping_sub(last[GPU_READ]) as i32).unsigned_abs() <= 1;
    Some(if gpu_wrote != 0 {
        if cpu_wrote != 0 { Class::GpuAndCpuWritten } else { Class::GpuWritten }
    } else if gpu_read == 0 {
        Class::CpuOnly
    } else if cpu_wrote == 0 {
        Class::GpuOnly
    } else if most(cpu_wrote) && most(gpu_read) && together {
        Class::Streamed
    } else if writes <= 2 {
        Class::WrittenOnce
    } else {
        Class::Mixed
    })
}

impl PageSample {
    /// Whether anything was ever noted of the page.
    pub(crate) fn touched(&self) -> bool {
        self.count != [0; 4]
    }

    /// The class over the last `frames` frames (since the last report).
    pub(crate) fn class_in_window(&self, frames: u32) -> Option<Class> {
        classify(self.window, self.count[CPU_WRITE], self.last, frames, self.declared != 0 || self.touched())
    }

    /// The class over the `frames` frames since the start.
    pub(crate) fn class_since_start(&self, frames: u32) -> Option<Class> {
        classify(self.count, self.count[CPU_WRITE], self.last, frames, self.declared != 0)
    }
}

/// Megabytes of that many pages, and of that many KiB, rounded.
fn pages_mb(pages: u64) -> u64 {
    (pages * 64 + 512) / 1024
}

fn kib_mb(kib: u64) -> u64 {
    (kib + 512) / 1024
}

/// What one report says: pages by declared kind and class, over the window
/// and since the start, and what is held on the card.
#[derive(Default, Debug)]
pub(crate) struct Summary {
    window: [[u64; 8]; 6],
    start: [[u64; 8]; 6],
    touched: u64,
    declared: u64,
    /// Pages with a live card copy and its KiB; the same of host textures;
    /// and of pages with both, the smaller of the two a page.
    card: (u64, u64),
    texture: (u64, u64),
    twice: (u64, u64),
}

impl Summary {
    pub(crate) fn add(&mut self, page: &PageSample, window: u32, since: u32) {
        let column = |class: Class| CLASSES.iter().position(|(c, _)| *c == class).unwrap_or(0);
        let row = kind(page.declared);
        if let Some(class) = page.class_in_window(window) {
            self.window[row][column(class)] += 1;
        }
        if let Some(class) = page.class_since_start(since) {
            self.start[row][column(class)] += 1;
        }
        self.touched += u64::from(page.touched());
        self.declared += u64::from(page.declared != 0);
        let (card, texture) = (u64::from(page.card_kib), u64::from(page.texture_kib));
        if card != 0 {
            self.card = (self.card.0 + 1, self.card.1 + card);
        }
        if texture != 0 {
            self.texture = (self.texture.0 + 1, self.texture.1 + texture);
        }
        if card != 0 && texture != 0 {
            self.twice = (self.twice.0 + 1, self.twice.1 + card.min(texture));
        }
    }

    /// The log lines: a head, a line a declared kind with pages (and one
    /// for all) over the window and since the start, and the card's.
    pub(crate) fn lines(&self, frame: u64, window: u32, since: u32) -> Vec<String> {
        use std::fmt::Write;
        let mut lines = vec![format!(
            "page map at frame {frame}: {} pages ({} MB) touched since start, {} pages ({} MB) declared; pages are 64 KiB, each in one class, by the kind it is declared as",
            self.touched,
            pages_mb(self.touched),
            self.declared,
            pages_mb(self.declared),
        )];
        let spans =
            [(format!("last {window} frames"), &self.window), (format!("since start ({since} frames)"), &self.start)];
        for (span, table) in spans {
            let mut all = [0u64; 8];
            let mut row = |name: &str, cells: &[u64; 8]| {
                let total: u64 = cells.iter().sum();
                let mut line = format!("page map, {span}, {name}: {total} pages ({} MB):", pages_mb(total));
                for ((_, class), pages) in CLASSES.iter().zip(cells) {
                    let _ = write!(line, " {class} {pages} ({} MB),", pages_mb(*pages));
                }
                line.pop();
                lines.push(line);
            };
            for ((_, name), cells) in KINDS.iter().zip(table) {
                if cells.iter().any(|pages| *pages != 0) {
                    row(name, cells);
                    for (sum, pages) in all.iter_mut().zip(cells) {
                        *sum += pages;
                    }
                }
            }
            row("all", &all);
        }
        lines.push(format!(
            "page map, on the card: card copies {} MB on {} pages, host textures {} MB on {} pages, both on {} pages: {} MB held twice (the smaller of the two a page)",
            kib_mb(self.card.1),
            self.card.0,
            kib_mb(self.texture.1),
            self.texture.0,
            self.twice.0,
            kib_mb(self.twice.1),
        ));
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = 1 << SHIFT;

    #[test]
    fn ranges_are_clamped_to_the_covered_addresses() {
        assert_eq!(clamp(0, 0x8000), None);
        assert_eq!(clamp(0x8000, 0x1_0000), Some((BASE, 0x1_8000)));
        assert_eq!(clamp(0x2_0000, 0), None);
        assert_eq!(clamp(END, 0x1000), None);
        assert_eq!(clamp(END - 0x1000, 0x10_0000), Some((END - 0x1000, END)));
        assert_eq!(clamp(u64::MAX - 5, 100), None);
        assert_eq!(clamp(0x3_0000, u64::MAX), Some((0x3_0000, END)));
        // The last covered byte is in the last page.
        assert_eq!(pieces(END - 1, END).collect::<Vec<_>>(), [(PAGES - 1, END - 1, END)]);
    }

    #[test]
    fn a_range_is_shared_out_over_its_pages() {
        // A page and a half from the middle of a page: half, whole, nothing more.
        let (lo, hi) = clamp(4 * P + P / 2, P + P / 2).unwrap();
        let shares: Vec<_> = pieces(lo, hi).map(|(i, a, b)| (i, kib(a, b))).collect();
        assert_eq!(shares, [(4, 32), (5, 64)]);
        // Not on KiB boundaries: the shares still add up to the length.
        let (lo, hi) = clamp(7 * P - 0x200, 3 * P).unwrap();
        let shares: Vec<_> = pieces(lo, hi).map(|(i, a, b)| (i, kib(a, b))).collect();
        assert_eq!(shares.iter().map(|s| s.0).collect::<Vec<_>>(), [6, 7, 8, 9]);
        assert_eq!(shares.iter().map(|s| s.1).sum::<u32>(), 192);
        assert!(shares.iter().all(|s| s.1 <= 64));
        // One page exactly.
        assert_eq!(pieces(2 * P, 3 * P).collect::<Vec<_>>(), [(2, 2 * P, 3 * P)]);
    }

    #[test]
    fn a_frame_counts_once() {
        let (last, count) = (AtomicU32::new(0), AtomicU32::new(0));
        // Frame 0 counts although the page's last frame starts as 0.
        note(&last, &count, 0);
        note(&last, &count, 0);
        assert_eq!(count.load(Relaxed), 1);
        for frame in [1, 1, 1, 2, 5, 5, 2] {
            note(&last, &count, frame);
        }
        assert_eq!((last.load(Relaxed), count.load(Relaxed)), (2, 5));
    }

    #[test]
    fn the_table_follows_its_pages() {
        let table = Table::new();
        table.declare(8 * P, 2 * P, TEXTURE);
        table.declare(9 * P, 1, UAV);
        for frame in 0..10 {
            table.touch(CPU_WRITE, 8 * P + 100, 16, frame);
            table.touch(GPU_READ, 8 * P, 2 * P, frame);
            table.touch(GPU_READ, 8 * P, 2 * P, frame);
        }
        table.held(false, 8 * P, 2 * P, true);
        table.held(true, 8 * P + P / 2, P, true);
        let (first, second) = (table.sample(8, true), table.sample(9, false));
        assert_eq!((first.declared, second.declared), (TEXTURE, TEXTURE | UAV));
        assert_eq!((first.count, first.window, first.last), ([10, 10, 0, 0], [10, 10, 0, 0], [9, 9, 0, 0]));
        assert_eq!(second.count, [0, 10, 0, 0]);
        assert_eq!((first.card_kib, first.texture_kib, second.texture_kib), (64, 32, 32));
        // The next window starts where page 8 was looked at with `mark`.
        table.touch(GPU_READ, 8 * P, 1, 10);
        assert_eq!(table.sample(8, false).window, [0, 1, 0, 0]);
        // Freed, and freed once too often.
        table.held(true, 8 * P + P / 2, P, false);
        table.held(false, 8 * P, 2 * P, false);
        table.held(false, 8 * P, 2 * P, false);
        let first = table.sample(8, false);
        assert_eq!((first.card_kib, first.texture_kib), (0, 0));
        table.undeclare(9 * P + 5, 1);
        assert_eq!((table.sample(8, false).declared, table.sample(9, false).declared), (TEXTURE, 0));
        // Outside the covered addresses nothing is noted and nothing breaks.
        table.touch(CPU_WRITE, 0, 0x1_0000, 1);
        table.touch(CPU_WRITE, END, u64::MAX, 1);
        table.held(false, u64::MAX, u64::MAX, true);
        assert!(!table.sample(0, false).touched());
        // Only the stretch of pages 0 to 63 was used.
        assert_eq!(table.used.iter().filter(|used| used.load(Relaxed) != 0).count(), 1);
        let summary = table.summary(10, 10);
        assert_eq!((summary.touched, summary.declared), (2, 1));
    }

    fn page(declared: u16, count: [u32; 4], window: [u32; 4], last: [u32; 4]) -> PageSample {
        PageSample { declared, last, count, window, ..Default::default() }
    }

    #[test]
    fn idle_pages_for_the_ram_trim() {
        let p = |declared: u16, count: [u32; 4], last: [u32; 4]| PageSample { declared, count, last, ..Default::default() };
        // Undeclared memory is never taken, nor anything with no idle span asked.
        assert!(!super::idle_page(&p(0, [0; 4], [0; 4]), 5000, 600, 5000));
        assert!(!super::idle_page(&p(TEXTURE, [0; 4], [0; 4]), 5000, 0, 5000));
        // Declared and never noted: idle once followed long enough.
        assert!(super::idle_page(&p(TEXTURE, [0; 4], [0; 4]), 5000, 600, 600));
        assert!(!super::idle_page(&p(TEXTURE, [0; 4], [0; 4]), 5000, 600, 599));
        // Noted: every kind's last frame must be `idle` back.
        assert!(super::idle_page(&p(BUFFER, [3, 1, 0, 0], [4000, 4400, 0, 0]), 5000, 600, 5000));
        assert!(!super::idle_page(&p(BUFFER, [3, 1, 0, 0], [4000, 4401, 0, 0]), 5000, 600, 5000));
        // A kind never noted does not count by its zero frame.
        assert!(super::idle_page(&p(BUFFER, [0, 1, 0, 0], [0, 100, 0, 0]), 5000, 600, 5000));
        // The frame counter's low half wraps.
        assert!(!super::idle_page(&p(BUFFER, [1, 0, 0, 0], [u32::MAX - 5, 0, 0, 0]), 10, 600, 5000));
    }

    #[test]
    fn pages_are_classified() {
        // Written once long ago, read every frame: GPU-only in the window,
        // written once over the run.
        let p = page(TEXTURE, [1, 1200, 0, 0], [0, 600, 0, 0], [3, 1199, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::GpuOnly));
        assert_eq!(p.class_since_start(1200), Some(Class::WrittenOnce));
        // Written and read every frame.
        let p = page(BUFFER, [1200, 1200, 0, 0], [600, 600, 0, 0], [1199, 1199, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::Streamed));
        assert_eq!(p.class_since_start(1200), Some(Class::Streamed));
        // The read one frame behind the write is still streamed; ten behind is not.
        let p = page(BUFFER, [900, 900, 0, 0], [400, 400, 0, 0], [1199, 1198, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::Streamed));
        let p = page(BUFFER, [900, 900, 0, 0], [400, 400, 0, 0], [1199, 1189, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::Mixed));
        // Written now and then, read every frame.
        let p = page(BUFFER, [40, 1200, 0, 0], [20, 600, 0, 0], [1199, 1199, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::Mixed));
        // Written in this window for the first time and read since.
        let p = page(0, [2, 300, 0, 0], [2, 300, 0, 0], [900, 1199, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::WrittenOnce));
        // What the card wrote, with and without the title's writes.
        let p = page(RENDER_TARGET, [0, 50, 50, 9], [0, 50, 50, 9], [0, 99, 99, 99]);
        assert_eq!(p.class_in_window(600), Some(Class::GpuWritten));
        let p = page(UAV, [5, 50, 50, 0], [0, 0, 1, 0], [10, 20, 99, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::GpuWritten));
        assert_eq!(p.class_since_start(1200), Some(Class::GpuAndCpuWritten));
        // The title's alone: written, or only read.
        let p = page(0, [7, 0, 0, 0], [7, 0, 0, 0], [99, 0, 0, 0]);
        assert_eq!(p.class_since_start(1200), Some(Class::CpuOnly));
        let p = page(0, [0, 0, 0, 3], [0, 0, 0, 3], [0, 0, 0, 99]);
        assert_eq!(p.class_in_window(600), Some(Class::CpuOnly));
        // Nothing in the window: untouched there when it is known at all.
        let p = page(0, [7, 0, 0, 0], [0; 4], [99, 0, 0, 0]);
        assert_eq!(p.class_in_window(600), Some(Class::Untouched));
        let p = page(HEAP, [0; 4], [0; 4], [0; 4]);
        assert_eq!(p.class_in_window(600), Some(Class::Untouched));
        assert_eq!(p.class_since_start(1200), Some(Class::Untouched));
        let p = page(0, [0; 4], [0; 4], [0; 4]);
        assert_eq!((p.class_in_window(600), p.class_since_start(1200)), (None, None));
    }

    #[test]
    fn kinds_are_told_apart() {
        let names = |declared| KINDS[kind(declared)].1;
        assert_eq!(names(0), "undeclared");
        assert_eq!(names(TEXTURE), "texture");
        assert_eq!(names(TEXTURE | UAV), "texture");
        assert_eq!(names(TEXTURE | RENDER_TARGET), "rt");
        assert_eq!(names(DEPTH), "rt");
        assert_eq!(names(BUFFER | ACCEL), "arena");
        assert_eq!(names(RT_ARENA), "arena");
        assert_eq!(names(BUFFER | HEAP), "buffer");
        assert_eq!(names(HEAP), "other");
        assert_eq!(names(OTHER), "other");
        assert_eq!(names(UAV), "other");
    }

    #[test]
    fn the_summary_counts_and_its_lines_are_short() {
        let mut summary = Summary::default();
        let mut streamed = page(BUFFER, [600, 600, 0, 0], [600, 600, 0, 0], [599, 599, 0, 0]);
        streamed.card_kib = 64;
        let mut texture = page(TEXTURE, [1, 600, 0, 0], [1, 600, 0, 0], [0, 599, 0, 0]);
        (texture.card_kib, texture.texture_kib) = (64, 40);
        let mut other = page(TEXTURE, [1, 0, 0, 0], [1, 0, 0, 0], [0; 4]);
        other.texture_kib = 2048;
        for p in [streamed, texture, other, page(TEXTURE, [0; 4], [0; 4], [0; 4])] {
            summary.add(&p, 600, 600);
        }
        assert_eq!((summary.touched, summary.declared), (3, 4));
        assert_eq!((summary.card, summary.texture, summary.twice), ((2, 128), (2, 2088), (1, 40)));
        // texture row: written-once, cpu-only, untouched; buffer row: streamed.
        assert_eq!(summary.start[2], [0, 0, 1, 0, 0, 1, 0, 1]);
        assert_eq!(summary.window[3], [0, 1, 0, 0, 0, 0, 0, 0]);
        let lines = summary.lines(600, 600, 600);
        // Head, texture + buffer + all for each of the two spans, the card's.
        assert_eq!(lines.len(), 8);
        assert_eq!(
            lines[1],
            "page map, last 600 frames, texture: 3 pages (0 MB): gpu-only 0 (0 MB), streamed 0 (0 MB), written-once 1 (0 MB), gpu-written 0 (0 MB), gpu+cpu-written 0 (0 MB), cpu-only 1 (0 MB), mixed 0 (0 MB), untouched 1 (0 MB)"
        );
        assert_eq!(
            lines[7],
            "page map, on the card: card copies 0 MB on 2 pages, host textures 2 MB on 2 pages, both on 1 pages: 0 MB held twice (the smaller of the two a page)"
        );
        // The longest lines there can be: every page in every cell.
        let full = Summary {
            window: [[PAGES as u64; 8]; 6],
            start: [[PAGES as u64; 8]; 6],
            touched: PAGES as u64,
            declared: PAGES as u64,
            card: (PAGES as u64, 64 * PAGES as u64),
            texture: (PAGES as u64, 64 * PAGES as u64),
            twice: (PAGES as u64, 64 * PAGES as u64),
        };
        let lines = full.lines(u64::from(u32::MAX), 600, u32::MAX);
        assert_eq!(lines.len(), 16);
        assert!(lines.iter().all(|line| line.len() < 400), "{:?}", lines.iter().map(String::len).max());
        assert_eq!(pages_mb(PAGES as u64), 65536);
    }
}
