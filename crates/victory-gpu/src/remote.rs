//! A benchmark tool, not a game feature: built only with the `bench-remote`
//! cargo feature (off by default; `cargo build -p xorcist --features
//! bench-remote`). Without it [`block`] is always `None`, `VICTORY_REMOTE` is
//! not read, no mapping is made and every hook below does nothing, so no
//! outside program can read or write the game's state through it in a
//! normal or release build.
//!
//! The remote block (`VICTORY_REMOTE=<name>`): a page-file mapping of
//! 0x2000 bytes through which a tool outside the process drives a test run
//! nobody sits at: pinned title memory, screenshots, (with
//! `VICTORY_REMOTE_PATCH=1` as well) patches to the title's code, and the
//! tool's tags for the benchmark record, taken at the Present (a fixed point
//! of the frame), and the pads, taken at the next 8 ms pad poll (not tied to
//! the frame).
//!
//! Why: until now such a tool overwrote the layer's heap for input and wrote
//! title memory with `WriteProcessMemory` at whatever moment of a frame its
//! own loop happened to wake. Nothing stops such a write from landing
//! halfway through a poll, or between the title's read and write of a value,
//! so two runs of one script can differ; and the layer's pad state has no
//! fixed place on the heap, so the tool has to find it again whenever a
//! build moves it. (That is the expectation this block is built on, not a
//! measured count of diverging runs.) Here the tool writes a plain record
//! and the layer takes it at two places: the Present (pins and screenshots),
//! so a pinned value lands at the same point of every frame, and the pad
//! poll (pads), which runs on its own clock.
//!
//! The mapping is `CreateFileMappingW` on the page file, named the switch's
//! value verbatim, 0x2000 bytes, zero-filled by the system. A Python tool
//! opens the same one with `mmap.mmap(-1, 0x2000, tagname=name)`; either side
//! may be first (whichever creates it, the other opens it). With the switch
//! unset or empty nothing is created and each hook costs one `OnceLock` read;
//! when the mapping cannot be made, one warning is logged and the run goes on
//! as if the switch were unset.
//!
//! All fields are little-endian. The layer writes only the first part, the
//! tool only the second.
//!
//! Layer writes, tool reads:
//!
//! | Offset | Type | Field |
//! |---|---|---|
//! | 0x000 | u32 | magic 0x314D5256 (the bytes `VRM1`), written last when the block is opened |
//! | 0x004 | u32 | version, 3 (2 had no tags, 1 no patches) |
//! | 0x008 | u32 | the process id |
//! | 0x00C | u32 | pad slots, 4 |
//! | 0x010 | u64 | frames: the title's Presents so far, stored once per Present after that Present's pins were applied |
//! | 0x018 | u64 | frame_micros: Unix time in microseconds of that Present (stored just before frames) |
//! | 0x020 | u64 | polls: pad polls so far |
//! | 0x028 | u64 | window_lo: pins are accepted only when `[address, address + len)` lies inside `[lo, hi)`; 1 << 32 |
//! | 0x030 | u64 | window_hi: 1 << 37 (title memory lives under bit 37: `TITLE_TOP_BITS` in `victory_hle`'s `xmem`) |
//! | 0x038 | u32 | shot_taken: the last shot_request number handed on |
//! | 0x040 | u32 x 4 | pad_seen: per slot, the seq of the pad record given to the title at the last poll |
//! | 0x050 | u64 | drawn: the draws the title has made so far, as of that Present (the difference between two Presents is the draws of the frames between) |
//! | 0x058 | u32 x 8 | patch_status: 0 never tried, 1 in place, 2 refused, 3 failed, 4 the original bytes put back |
//! | 0x078 | u32 | tags_seen: the tags_seq of the last tag record taken (0 until one is) |
//! | 0x07C | 4 bytes | free |
//! | 0x080 | 64 x { u32 status; u32 applied } | pin_status: status 0 never tried, 1 written, 2 refused (outside the window, or len 0 or over 64), 3 the write failed (memory not there or not writable); applied counts successful writes, wrapping |
//!
//! Tool writes, layer reads:
//!
//! | Offset | Type | Field |
//! |---|---|---|
//! | 0x400 | 4 x 40 bytes | pad: { u32 seq; u32 mode; u32 buttons; f32 lt, rt, lx, ly, rx, ry; u32 reserved } |
//! | 0x600 | u32 | shot_request |
//! | 0x604 | u32 | reserved |
//! | 0x608 | u8 x 1016 | shot_path: UTF-8, NUL-terminated, absolute, ending in `.png` (any case) |
//! | 0xA00 | u32 | pins_seq: the seqlock of the whole pin table |
//! | 0xA04 | u32 | reserved |
//! | 0xA40 | 64 x 80 bytes | pin: { u64 address; u32 len (1 to 64); u32 on (0 off; bit 0: written at every Present; bit 1: written at every pad poll); u8 bytes[64] } |
//! | 0x1E40 | u32 | patch_seq: the seqlock of the whole patch table |
//! | 0x1E44 | u32 | heartbeat: raised by the tool at least once a second for as long as it wants its patches kept |
//! | 0x1E80 | 8 x 40 bytes | patch: { u64 address; u32 len (1 to 16); u32 on (0 or 1); u8 bytes[16]; u8 reserved[8] } |
//! | 0x1FC0 | u32 | tags_seq: the seqlock of the tag record |
//! | 0x1FC4 | u32 | segment: the tool's id of the part of its route |
//! | 0x1FC8 | f32 x 6 | x, y, z, heading, speed, spare (the tool's own units; heading in degrees, speed in units a second and spare as the height above ground recommended) |
//! | 0x1FE0 | 32 bytes | reserved, zero |
//!
//! Pads. Mode 0: the real controller passes through; 1: this record is the
//! pad; 2: no pad in the slot; any other mode counts as 0. In the layer's
//! default one-pad mode (`VICTORY_ONE_PAD` unset) every slot is folded into
//! the one pad the title sees, merged with the keys' stand-in pad and the
//! overlay (buttons ORed, the further-pushed axis or trigger kept), so a
//! held key still adds to a scripted pad, and mode 2 cannot take that pad
//! away. While any slot is in mode 1 the captured mouse's look is left out.
//! With `VICTORY_ONE_PAD=0` an all-zero mode-1 record is no device until it
//! first shows input. Buttons are in
//! `gameinput`'s own layout (MENU 1, VIEW 2, A 4, B 8, X 0x10, Y 0x20, up
//! 0x40, down 0x80, left 0x100, right 0x200, shoulders 0x400/0x800, stick
//! clicks 0x1000/0x2000); triggers 0 to 1, sticks -1 to 1, up positive. Each
//! record is a seqlock: the tool makes seq odd, writes the fields, then makes
//! seq even (a new value). The layer uses a record only when its seq is even
//! and unchanged across the read; otherwise it keeps the slot's last good
//! record (at first, mode 0). pad_seen[slot] is the seq of the record used.
//! The poll is `Hub::poll` in `victory_hle`'s `gameinput`, after a
//! `VICTORY_INPUT_REPLAY` tape: it runs on the layer's poll thread every
//! 8 ms (and once on the thread that starts the hub, which may be a title
//! thread and may be the one that opens the block), so a record reaches the
//! title within about 8 ms but not at a fixed point of its frame. A script
//! that changes pads and pins together should not expect them on one frame.
//!
//! Screenshots. The tool writes the path, then raises shot_request. At a
//! Present where shot_request differs from shot_taken the layer reads the
//! path and, when it is valid UTF-8, absolute, ends in `.png` and lies
//! outside the source tree, asks for it with [`crate::screenshot::request`]
//! (the title's own photo call's path, in every build: the next frame
//! presented is saved). Otherwise it logs a warning. Either way shot_taken
//! becomes shot_request, so the tool waits for that and then for the file to
//! appear. The source-tree check is rule #1's runtime half
//! (`victory_core::ensure_outside_repo`), redone here because this crate
//! does not depend on `victory-core` and adding it would change
//! `Cargo.lock`, which is hashed into the translator's fingerprint.
//! shortcut: it looks for the `.victory-root` marker in the path's
//! ancestors after `std::path::absolute` (which folds `..` on Windows); it
//! does not follow links, which `ensure_outside_repo` does.
//!
//! Pins. At each Present the table is copied out under pins_seq (the same
//! odd/even rule; a torn copy or an odd seq reuses the last good copy, at
//! first all off). Every entry with bit 0 of on set is refused (status 2) outside the
//! window or with len 0 or over 64; otherwise its first len bytes are written
//! to address with `WriteProcessMemory` on our own process, which fails
//! cleanly on memory that is not there and behaves as the outside tool's
//! writes did: status 1 and applied + 1 when written, status 3 when not.
//! Entries with on == 0 keep their last status. A pin stays on until the tool
//! turns it off, so it is written again at every Present. With bit 1 of on
//! set the same is done at every pad poll too (the layer's poll thread, every
//! 8 ms, not a point of the title's frame): for a value the title puts back
//! more often than it presents, which one write a frame does not hold.
//! With `VICTORY_REMOTE_PATCH=1` the title's image is a second window for
//! pins: a value the title keeps in its image's data can be held once the
//! store that rewrites it is patched out. A pin there is written like any
//! other and nothing puts the earlier bytes back, so it is for data only.
//!
//! Patches. Some values a test run moves (a camera's place, say) are stored
//! again by the title's own code every frame; a pin cannot win that race,
//! because the title's store lands after it. So a tool may replace a few
//! bytes of the title's code (the storing instruction) for the length of a
//! run and have the title's own bytes back afterwards. This changes code,
//! where pins are meant for data (though `WriteProcessMemory` would write a
//! code page too, as the outside tool's writes could, and nothing puts such
//! a pin's bytes back), so it needs a second switch,
//! `VICTORY_REMOTE_PATCH=1` (read once), besides `VICTORY_REMOTE`. At each
//! Present, after the pins and before the screenshot request, on the
//! title's presenting thread, the table is copied out under patch_seq (the
//! pins' odd/even rule; at first all off). An entry is wanted when its on is
//! 1 and the heartbeat is fresh: its value changed within the last two
//! seconds of the layer's own clock. The first value the layer sees is where
//! it starts counting, not a change, so a table left behind by a tool that
//! has gone (the tool's half outlives a run) is never put in. A wanted entry
//! with nothing in place is refused (status 2) without the switch, before
//! the loader has said where the title's image is ([`set_title_image`]),
//! with len 0 or over 16, when `[address, address + len)` is not inside
//! that image, or when it shares a byte with another entry's patch in place
//! (whose bytes it would keep as the "original", and put back after the
//! title's own); otherwise the range is made `PAGE_EXECUTE_READWRITE`, the
//! original bytes are kept, the new ones copied in, the old protection put
//! back and the instruction cache flushed: status 1, or 3 when a step fails
//! (with what was changed put back). Everything that comes out comes out
//! before anything goes in. An entry that differs from what is in
//! place (address, len or bytes) has the original put back first and is
//! then treated as new; one no longer wanted (on 0, or the heartbeat stale)
//! has the original put back the same way: status 4. So a tool that stops,
//! or turns an entry off, always leaves the title's own code behind it. One
//! info line is logged as a patch goes in and one as it comes out.
//!
//! The risk is the tool's to manage: a title thread executing the bytes
//! while they change can fault or run half an instruction. Patch whole
//! instructions with replacements of the same length (a store becomes NOPs
//! of its length, say), so that each byte belongs to one instruction before
//! and after. The protection is changed one end page at a time and put back
//! last first, so a range across two pages of different protections keeps
//! both. A put-back that fails (the protection could not be changed) leaves
//! the patch in place and is tried again at the next Present, status 3
//! until it works. shortcut: the loader's emulation of console-only
//! instructions (`console_insn`) also rewrites title code, from the
//! exception path on any title thread, under a lock of its own that this
//! module cannot reach; were both to change one page's protection at once,
//! the page could be left writable, or one side's write could fault. Both
//! are rare and short, and a tool has no reason to patch the instructions
//! that emulation rewrites, so the two are not serialised.
//!
//! Tags. A benchmark run (`VICTORY_BENCH_CSV`, `crate::bench`) writes a row
//! for every frame, and the report has to say where on the route each one
//! was; only the tool knows (its segment, the camera's place, heading and
//! speed). So the tool writes one record of tags, under tags_seq by the
//! pads' odd/even rule, and at each Present, after the pins, the layer
//! copies it when the seq is even, unchanged across the copy, and different
//! from the value tags_seq had when the block was opened; tags_seen becomes
//! that seq. Otherwise the last good copy stays (at first none, and the
//! row's tag cells are empty). The last rule is for the tool's half
//! outliving a run: a record left by a tool that has gone would otherwise
//! fill every row of the next run with its last place. A tool that wrote
//! its tags before the block was opened writes them again (a new seq) to
//! have them taken. A record is taken once, at the first Present that sees
//! its seq, and kept with that Present's number, which the row writes as
//! tag_present: a row whose present is far past its tag_present is one
//! the tool did not write for. The last few records are kept, and the row
//! of Present n takes the newest one taken at or before n ([`tags`]): on
//! the asynchronous line the host Present of n comes after the title has
//! gone on and may have taken newer ones.
//!
//! The block logic works on any base pointer ([`Block`]), so the tests run
//! on a buffer of their own. Every access to the shared bytes is atomic or
//! volatile through raw pointers: the other process writes them while we
//! read, so no Rust reference to them is ever formed.
//!
//! A tool may keep the mapping open across two runs (the named section lives
//! while any handle is open). When the block is opened, magic is cleared
//! first, the layer's counters (frames, frame_micros, polls, pad_seen,
//! pin_status, patch_status, tags_seen) are zeroed, the header is written and magic is stored last,
//! so a tool that waits for magic and then for frames or a pin's status sees
//! only this run's values. shortcut: only the layer's half is reset. The
//! tool's half carries over, so its pins and pad records apply from the
//! first Present and poll; shot_taken carries over too, so an old request
//! is not taken twice.

#![cfg_attr(
    not(feature = "bench-remote"),
    allow(dead_code, reason = "the block is opened only with the bench-remote feature; the tests still use its logic")
)]

use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The block's size in bytes.
pub const SIZE: usize = 0x2000;
/// `VRM1`, little-endian.
pub const MAGIC: u32 = 0x314D_5256;
/// 3 since the tag record; 2 had none, 1 no patch table either.
pub const VERSION: u32 = 3;
/// Pad slots in the block.
pub const PADS: usize = 4;
/// Entries in the pin table.
pub const PINS: usize = 64;
/// The longest pin, in bytes.
pub const PIN_BYTES: usize = 64;
/// Where pins are accepted when the block is opened by the switch: title
/// memory, from 4 GiB to bit 37.
pub const WINDOW: (u64, u64) = (1 << 32, 1 << 37);

pub const MAGIC_AT: usize = 0x000;
pub const VERSION_AT: usize = 0x004;
pub const PID_AT: usize = 0x008;
pub const PADS_AT: usize = 0x00C;
pub const FRAMES_AT: usize = 0x010;
pub const FRAME_MICROS_AT: usize = 0x018;
pub const POLLS_AT: usize = 0x020;
pub const WINDOW_LO_AT: usize = 0x028;
pub const WINDOW_HI_AT: usize = 0x030;
pub const SHOT_TAKEN_AT: usize = 0x038;
pub const PAD_SEEN_AT: usize = 0x040;
pub const DRAWN_AT: usize = 0x050;
pub const PIN_STATUS_AT: usize = 0x080;
/// One pin_status entry: status, applied.
pub const PIN_STATUS_LEN: usize = 8;
pub const PAD_AT: usize = 0x400;
/// One pad record.
pub const PAD_LEN: usize = 40;
pub const SHOT_REQUEST_AT: usize = 0x600;
pub const SHOT_PATH_AT: usize = 0x608;
pub const SHOT_PATH_LEN: usize = 1016;
pub const PINS_SEQ_AT: usize = 0xA00;
pub const PIN_AT: usize = 0xA40;
/// One pin: address, len, on, bytes.
pub const PIN_LEN: usize = 80;
/// Entries in the patch table.
pub const PATCHES: usize = 8;
/// The longest patch, in bytes.
pub const PATCH_BYTES: usize = 16;
/// patch_status: one u32 per patch.
pub const PATCH_STATUS_AT: usize = 0x058;
pub const PATCH_SEQ_AT: usize = 0x1E40;
pub const HEARTBEAT_AT: usize = 0x1E44;
pub const PATCH_AT: usize = 0x1E80;
/// One patch: address, len, on, bytes, 8 reserved bytes.
pub const PATCH_LEN: usize = 40;
/// The tool's tags, to the end of the block: the record, then reserved.
pub const TAGS_AT: usize = 0x1FC0;
/// The tags area's length: the last 64 bytes.
pub const TAGS_LEN: usize = 64;
/// The tag record: tags_seq, segment, then six f32 (x, y, z, heading,
/// speed, spare).
pub const TAGS_SEQ_AT: usize = TAGS_AT;
/// The record's length in bytes; the rest of the area is reserved.
pub const TAGS_RECORD_LEN: usize = 32;
/// tags_seen, in the layer's half.
pub const TAGS_SEEN_AT: usize = 0x078;
/// How long the heartbeat may stand still before the patches come out.
pub const HEARTBEAT_STALE: Duration = Duration::from_secs(2);

// The parts do not overlap and all fit.
const _: () = assert!(WINDOW_HI_AT + 8 <= SHOT_TAKEN_AT);
const _: () = assert!(SHOT_TAKEN_AT + 4 <= PAD_SEEN_AT);
const _: () = assert!(PAD_SEEN_AT + 4 * PADS <= DRAWN_AT);
const _: () = assert!(DRAWN_AT + 8 <= PATCH_STATUS_AT);
const _: () = assert!(PATCH_STATUS_AT + 4 * PATCHES <= TAGS_SEEN_AT);
const _: () = assert!(TAGS_SEEN_AT + 4 <= PIN_STATUS_AT);
const _: () = assert!(PIN_STATUS_AT + PIN_STATUS_LEN * PINS <= PAD_AT);
const _: () = assert!(PAD_AT + PAD_LEN * PADS <= SHOT_REQUEST_AT);
const _: () = assert!(SHOT_REQUEST_AT + 8 <= SHOT_PATH_AT);
const _: () = assert!(SHOT_PATH_AT + SHOT_PATH_LEN == PINS_SEQ_AT);
const _: () = assert!(PINS_SEQ_AT + 8 <= PIN_AT);
const _: () = assert!(PIN_AT + PIN_LEN * PINS <= PATCH_SEQ_AT);
const _: () = assert!(PATCH_SEQ_AT + 4 <= HEARTBEAT_AT);
const _: () = assert!(HEARTBEAT_AT + 4 <= PATCH_AT);
const _: () = assert!(PATCH_AT + PATCH_LEN * PATCHES <= TAGS_AT);
const _: () = assert!(TAGS_AT + TAGS_LEN == SIZE);
const _: () = assert!(TAGS_SEQ_AT + TAGS_RECORD_LEN <= TAGS_AT + TAGS_LEN);

/// pin_status values.
pub const PIN_NEVER_TRIED: u32 = 0;
pub const PIN_WRITTEN: u32 = 1;
pub const PIN_REFUSED: u32 = 2;
pub const PIN_FAILED: u32 = 3;

/// Bits of a pin's `on`: written at every Present, at every pad poll.
pub const PIN_AT_PRESENT: u32 = 1;
pub const PIN_AT_POLL: u32 = 2;

/// patch_status values.
pub const PATCH_NEVER_TRIED: u32 = 0;
pub const PATCH_IN_PLACE: u32 = 1;
pub const PATCH_REFUSED: u32 = 2;
pub const PATCH_FAILED: u32 = 3;
pub const PATCH_PUT_BACK: u32 = 4;

/// A pad reading the tool gave: triggers 0 to 1, sticks -1 to 1 (up
/// positive), buttons in `gameinput`'s layout.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reading {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// What a pad slot is at a poll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slot {
    /// The real controller's reading (or its absence) passes through.
    Real,
    /// This reading is the pad.
    Scripted(Reading),
    /// No pad in the slot.
    Empty,
}

/// One pad record as read (mode 0 at first).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadRecord {
    seq: u32,
    mode: u32,
    reading: Reading,
}

impl PadRecord {
    fn slot(&self) -> Slot {
        match self.mode {
            1 => Slot::Scripted(self.reading),
            2 => Slot::Empty,
            _ => Slot::Real,
        }
    }
}

/// One pin as copied out of the table.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pin {
    address: u64,
    len: u32,
    on: u32,
    bytes: [u8; PIN_BYTES],
}

const PIN_OFF: Pin = Pin {
    address: 0,
    len: 0,
    on: 0,
    bytes: [0; PIN_BYTES],
};

/// One patch as copied out of the table.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Patch {
    address: u64,
    len: u32,
    on: u32,
    bytes: [u8; PATCH_BYTES],
}

const PATCH_OFF: Patch = Patch {
    address: 0,
    len: 0,
    on: 0,
    bytes: [0; PATCH_BYTES],
};

/// A patch the layer has in place: where, and the bytes before and after.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placed {
    address: u64,
    len: usize,
    original: [u8; PATCH_BYTES],
    patched: [u8; PATCH_BYTES],
}

impl Placed {
    /// Whether `patch` asks for exactly what is in place.
    fn is(&self, patch: &Patch) -> bool {
        self.address == patch.address
            && self.len == patch.len as usize
            && self.patched[..self.len] == patch.bytes[..self.len]
    }

    /// Whether `[address, address + len)` shares a byte with this patch.
    fn overlaps(&self, address: u64, len: usize) -> bool {
        address < self.address + self.len as u64 && self.address < address + len as u64
    }
}

/// The Present's patch state: the last good table, what is in place, and
/// the heartbeat as last seen with the moment it last changed.
struct Patching {
    table: [Patch; PATCHES],
    placed: [Option<Placed>; PATCHES],
    beat: Option<(u32, Option<Instant>)>,
}

impl Patching {
    /// Takes the heartbeat's value at `now`; true when it changed within
    /// [`HEARTBEAT_STALE`]. The first value seen is where counting starts,
    /// not a change.
    fn fresh(&mut self, beat: u32, now: Instant) -> bool {
        match self.beat {
            Some((last, _)) if last == beat => {}
            Some(_) => self.beat = Some((beat, Some(now))),
            None => self.beat = Some((beat, None)),
        }
        self.beat
            .and_then(|(_, changed)| changed)
            .is_some_and(|changed| now.saturating_duration_since(changed) < HEARTBEAT_STALE)
    }
}

/// A view of the page-file mapping, unmapped and closed when dropped.
pub struct Mapping {
    handle: windows_sys::Win32::Foundation::HANDLE,
    view: *mut u8,
}

impl Mapping {
    /// Creates the mapping named `name` or opens it when it exists, and
    /// maps all of it; the error is `GetLastError`'s.
    pub fn open(name: &OsStr) -> Result<Mapping, u32> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, INVALID_HANDLE_VALUE};
        use crate::memcalls::sys::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
        };
        let wide: Vec<u16> = name.encode_wide().chain(Some(0)).collect();
        // SAFETY: a NUL-terminated name; a section on the page file.
        unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                wide.as_ptr(),
            );
            if handle.is_null() {
                return Err(GetLastError());
            }
            let mapped = MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, SIZE);
            let view = mapped.Value.cast::<u8>();
            if view.is_null() {
                let error = GetLastError();
                CloseHandle(handle);
                return Err(error);
            }
            Ok(Mapping { handle, view })
        }
    }

    /// The view's first byte (page-aligned, `SIZE` bytes).
    pub fn base(&self) -> *mut u8 {
        self.view
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use crate::memcalls::sys::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        // SAFETY: our own view and handle, used no more.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view.cast() });
            CloseHandle(self.handle);
        }
    }
}

// SAFETY: the view is process-wide memory, reached only atomically.
unsafe impl Send for Mapping {}
// SAFETY: as above.
unsafe impl Sync for Mapping {}

/// The block's logic over `SIZE` bytes at `base`, with pins accepted in
/// `window` (`[lo, hi)`).
pub struct Block {
    base: *mut u8,
    window: (u64, u64),
    /// The slots' last good records (the poll thread's).
    pads: Mutex<[PadRecord; PADS]>,
    /// The last good copy of the pin table (the Present's).
    pins: Mutex<Box<[Pin; PINS]>>,
    /// The patches (the Present's).
    patching: Mutex<Patching>,
    /// `VICTORY_REMOTE_PATCH=1`: patches may go in at all.
    patch_allowed: AtomicBool,
    /// The title's image, `[base, end)`, once the loader has said; patches
    /// go only inside it.
    image: Mutex<Option<(u64, u64)>>,
    /// tags_seq as it was when the block was opened ([`Block::announce`]): a
    /// record with this seq is a past run's and is not taken.
    tags_opened: AtomicU32,
    /// The last few tag records taken, each with the title Present it was
    /// first taken at.
    tags: Mutex<TagsTaken>,
    /// Kept alive with the block when it came from the switch.
    _mapping: Option<Mapping>,
}

/// One tag record as taken: tags_seq, segment, then the bits of x, y, z,
/// heading, speed and spare (f32).
pub type Tags = [u32; 8];

/// Tag records kept. The row of title Present n is built at the host
/// Present of n, which on the asynchronous line (`queue::behind`) comes
/// while the title is already a few Presents further on and may have taken
/// newer records; the row looks back for the record of its own Present
/// ([`Block::tags`]). A tool writes at most one record a Present that is
/// taken, and the line is never this many Presents behind.
const TAGS_KEPT: usize = 16;

/// The tag records taken, oldest first, each with the title Present it was
/// first taken at.
#[derive(Default)]
struct TagsTaken {
    records: [(u64, Tags); TAGS_KEPT],
    len: usize,
}

impl TagsTaken {
    /// The newest record, when there is one.
    fn newest(&self) -> Option<&(u64, Tags)> {
        self.len.checked_sub(1).map(|i| &self.records[i])
    }

    /// Keeps `record`, dropping the oldest when full.
    fn push(&mut self, record: (u64, Tags)) {
        if self.len == TAGS_KEPT {
            self.records.rotate_left(1);
            self.records[TAGS_KEPT - 1] = record;
        } else {
            self.records[self.len] = record;
            self.len += 1;
        }
    }

    /// The newest record first taken at or before title Present `present`.
    fn at(&self, present: u64) -> Option<(u64, Tags)> {
        self.records[..self.len].iter().rev().find(|&&(at, _)| at <= present).copied()
    }
}

// SAFETY: the shared bytes are reached only atomically or volatilely; our
// own state is behind mutexes.
unsafe impl Send for Block {}
// SAFETY: as above.
unsafe impl Sync for Block {}

impl Block {
    /// The block at `base`, pins accepted in `window`; patches refused until
    /// [`Block::allow_patches`] and [`Block::set_image`].
    ///
    /// # Safety
    /// `base` is 8-byte aligned and `SIZE` bytes there stay readable and
    /// writable for as long as the block is used.
    pub unsafe fn new(base: *mut u8, window: (u64, u64)) -> Block {
        Block {
            base,
            window,
            pads: Mutex::new([PadRecord::default(); PADS]),
            pins: Mutex::new(Box::new([PIN_OFF; PINS])),
            patching: Mutex::new(Patching {
                table: [PATCH_OFF; PATCHES],
                placed: [None; PATCHES],
                beat: None,
            }),
            patch_allowed: AtomicBool::new(false),
            image: Mutex::new(None),
            tags_opened: AtomicU32::new(0),
            tags: Mutex::new(TagsTaken::default()),
            _mapping: None,
        }
    }

    /// Whether patches may go in at all (`VICTORY_REMOTE_PATCH=1`).
    pub fn allow_patches(&self, allowed: bool) {
        self.patch_allowed.store(allowed, Ordering::Relaxed);
    }

    /// Where the title's image is, `[base, end)`; with `None`, unknown, and
    /// every new patch is refused.
    pub fn set_image(&self, image: Option<(u64, u64)>) {
        *self.image.lock().unwrap_or_else(|e| e.into_inner()) = image;
    }

    fn u32_at(&self, offset: usize) -> &AtomicU32 {
        debug_assert!(offset + 4 <= SIZE && offset.is_multiple_of(4));
        // SAFETY: inside the block (`new`'s contract), aligned; every access
        // to these bytes from this process is atomic.
        unsafe { AtomicU32::from_ptr(self.base.add(offset).cast()) }
    }

    fn u64_at(&self, offset: usize) -> &AtomicU64 {
        debug_assert!(offset + 8 <= SIZE && offset.is_multiple_of(8));
        // SAFETY: as in `u32_at`, 8-aligned.
        unsafe { AtomicU64::from_ptr(self.base.add(offset).cast()) }
    }

    fn byte(&self, offset: usize) -> u8 {
        debug_assert!(offset < SIZE);
        // SAFETY: inside the block; volatile, as the tool may write it now.
        unsafe { self.base.add(offset).read_volatile() }
    }

    /// Writes the layer's header: magic cleared first and stored last, with
    /// the layer's counters zeroed between, so a tool that sees magic sees
    /// this run's header and counters even when the block is reused.
    /// shot_taken is kept.
    pub fn announce(&self) {
        self.u32_at(MAGIC_AT).store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        for at in [FRAMES_AT, FRAME_MICROS_AT, POLLS_AT, DRAWN_AT] {
            self.u64_at(at).store(0, Ordering::Relaxed);
        }
        for slot in 0..PADS {
            self.u32_at(PAD_SEEN_AT + 4 * slot).store(0, Ordering::Relaxed);
        }
        for word in 0..PINS * PIN_STATUS_LEN / 4 {
            self.u32_at(PIN_STATUS_AT + 4 * word).store(0, Ordering::Relaxed);
        }
        for i in 0..PATCHES {
            self.u32_at(PATCH_STATUS_AT + 4 * i).store(0, Ordering::Relaxed);
        }
        self.u32_at(TAGS_SEEN_AT).store(0, Ordering::Relaxed);
        let opened = self.u32_at(TAGS_SEQ_AT).load(Ordering::Acquire);
        self.tags_opened.store(opened, Ordering::Relaxed);
        self.u32_at(VERSION_AT).store(VERSION, Ordering::Relaxed);
        self.u32_at(PID_AT).store(std::process::id(), Ordering::Relaxed);
        self.u32_at(PADS_AT).store(PADS as u32, Ordering::Relaxed);
        self.u64_at(WINDOW_LO_AT).store(self.window.0, Ordering::Relaxed);
        self.u64_at(WINDOW_HI_AT).store(self.window.1, Ordering::Relaxed);
        self.u32_at(MAGIC_AT).store(MAGIC, Ordering::Release);
    }

    /// Pad record `slot`, when its seq is even and unchanged across the read.
    fn read_pad(&self, slot: usize) -> Option<PadRecord> {
        let at = PAD_AT + slot * PAD_LEN;
        let seq = self.u32_at(at).load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let word = |i: usize| self.u32_at(at + 4 * i).load(Ordering::Relaxed);
        let record = PadRecord {
            seq,
            mode: word(1),
            reading: Reading {
                buttons: word(2),
                left_trigger: f32::from_bits(word(3)),
                right_trigger: f32::from_bits(word(4)),
                left_x: f32::from_bits(word(5)),
                left_y: f32::from_bits(word(6)),
                right_x: f32::from_bits(word(7)),
                right_y: f32::from_bits(word(8)),
            },
        };
        fence(Ordering::Acquire);
        (self.u32_at(at).load(Ordering::Relaxed) == seq).then_some(record)
    }

    /// At a pad poll: what each slot is, from its record or its last good
    /// one; pad_seen follows the records used, and polls counts the poll.
    pub fn poll(&self) -> [Slot; PADS] {
        let mut last = self.pads.lock().unwrap_or_else(|e| e.into_inner());
        let slots = std::array::from_fn(|slot| {
            if let Some(record) = self.read_pad(slot) {
                last[slot] = record;
            }
            self.u32_at(PAD_SEEN_AT + 4 * slot).store(last[slot].seq, Ordering::Relaxed);
            last[slot].slot()
        });
        drop(last);
        self.apply_pins_at(PIN_AT_POLL);
        let polls = self.u64_at(POLLS_AT);
        polls.store(polls.load(Ordering::Relaxed).wrapping_add(1), Ordering::Release);
        slots
    }

    /// The pin table, when pins_seq is even and unchanged across the copy.
    fn read_pins(&self) -> Option<Box<[Pin; PINS]>> {
        let seq = self.u32_at(PINS_SEQ_AT).load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let mut pins = Box::new([PIN_OFF; PINS]);
        for (i, pin) in pins.iter_mut().enumerate() {
            let at = PIN_AT + i * PIN_LEN;
            pin.address = self.u64_at(at).load(Ordering::Relaxed);
            pin.len = self.u32_at(at + 8).load(Ordering::Relaxed);
            pin.on = self.u32_at(at + 12).load(Ordering::Relaxed);
            for (j, chunk) in pin.bytes.chunks_exact_mut(8).enumerate() {
                let word = self.u64_at(at + 16 + 8 * j).load(Ordering::Relaxed);
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        }
        fence(Ordering::Acquire);
        (self.u32_at(PINS_SEQ_AT).load(Ordering::Relaxed) == seq).then_some(pins)
    }

    /// At a Present: writes every pin that is on for Presents, and records
    /// how it went.
    pub fn apply_pins(&self) {
        self.apply_pins_at(PIN_AT_PRESENT);
    }

    /// Writes every pin whose `on` has a bit of `when`, and records how it
    /// went.
    pub fn apply_pins_at(&self, when: u32) {
        let mut last = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pins) = self.read_pins() {
            *last = pins;
        }
        // With the patch switch on, the title's image is a second window: a
        // value the title keeps in its image's data, held once the store
        // that rewrites it has been patched out.
        let image = if self.patch_allowed.load(Ordering::Relaxed) {
            *self.image.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            None
        };
        for (i, pin) in last.iter().enumerate().filter(|(_, p)| p.on & when != 0) {
            let status_at = PIN_STATUS_AT + i * PIN_STATUS_LEN;
            let len = pin.len as usize;
            let inside = pin.address.checked_add(u64::from(pin.len)).is_some_and(|end| {
                let within = |(lo, hi): (u64, u64)| pin.address >= lo && end <= hi;
                within(self.window) || image.is_some_and(within)
            });
            let status = if !inside || len == 0 || len > PIN_BYTES {
                PIN_REFUSED
            } else if write_own(pin.address, &pin.bytes[..len]) {
                let applied = self.u32_at(status_at + 4);
                applied.store(applied.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
                PIN_WRITTEN
            } else {
                PIN_FAILED
            };
            self.u32_at(status_at).store(status, Ordering::Release);
        }
    }

    /// The patch table, when patch_seq is even and unchanged across the copy.
    fn read_patches(&self) -> Option<[Patch; PATCHES]> {
        let seq = self.u32_at(PATCH_SEQ_AT).load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let mut patches = [PATCH_OFF; PATCHES];
        for (i, patch) in patches.iter_mut().enumerate() {
            let at = PATCH_AT + i * PATCH_LEN;
            patch.address = self.u64_at(at).load(Ordering::Relaxed);
            patch.len = self.u32_at(at + 8).load(Ordering::Relaxed);
            patch.on = self.u32_at(at + 12).load(Ordering::Relaxed);
            for (j, chunk) in patch.bytes.chunks_exact_mut(8).enumerate() {
                let word = self.u64_at(at + 16 + 8 * j).load(Ordering::Relaxed);
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        }
        fence(Ordering::Acquire);
        (self.u32_at(PATCH_SEQ_AT).load(Ordering::Relaxed) == seq).then_some(patches)
    }

    /// At a Present, the layer's clock reading `now`: puts in every wanted
    /// patch that is not in place, and puts the title's own bytes back
    /// wherever a patch is in place that is no longer wanted as it is.
    pub fn apply_patches(&self, now: Instant) {
        let allowed = self.patch_allowed.load(Ordering::Relaxed);
        let image = *self.image.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.patching.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(table) = self.read_patches() {
            state.table = table;
        }
        let fresh = state.fresh(self.u32_at(HEARTBEAT_AT).load(Ordering::Acquire), now);
        let wanted = |patch: &Patch| fresh && patch.on == 1;
        // What is in place and not wanted as it is comes out first, for
        // every entry, so a new patch is checked against what stays.
        for i in 0..PATCHES {
            let status = self.u32_at(PATCH_STATUS_AT + 4 * i);
            let patch = state.table[i];
            if let Some(placed) = state.placed[i]
                && !(wanted(&patch) && placed.is(&patch))
            {
                if swap_code(placed.address, &placed.original[..placed.len]).is_none() {
                    // Still in place; tried again at the next Present.
                    status.store(PATCH_FAILED, Ordering::Release);
                    continue;
                }
                state.placed[i] = None;
                tracing::info!(
                    entry = i,
                    address = format_args!("{:#x}", placed.address),
                    len = placed.len,
                    "remote patch taken out: the title's own bytes are back"
                );
                status.store(PATCH_PUT_BACK, Ordering::Release);
            }
        }
        for i in 0..PATCHES {
            let status = self.u32_at(PATCH_STATUS_AT + 4 * i);
            let patch = state.table[i];
            if !wanted(&patch) || state.placed[i].is_some() {
                continue;
            }
            let len = patch.len as usize;
            let inside = image.is_some_and(|(lo, hi)| {
                let end = patch.address.checked_add(len as u64);
                end.is_some_and(|end| patch.address >= lo && end <= hi)
            });
            // Over another entry's patch its "original" would be that
            // patch, and putting both back could leave it behind.
            // (Only once inside, where the end cannot wrap.)
            let clashes = inside && (0..PATCHES).any(|j| {
                j != i && state.placed[j].is_some_and(|p| p.overlaps(patch.address, len))
            });
            if !allowed || !inside || len == 0 || len > PATCH_BYTES || clashes {
                status.store(PATCH_REFUSED, Ordering::Release);
                continue;
            }
            let Some(original) = swap_code(patch.address, &patch.bytes[..len]) else {
                status.store(PATCH_FAILED, Ordering::Release);
                continue;
            };
            state.placed[i] = Some(Placed {
                address: patch.address,
                len,
                original,
                patched: patch.bytes,
            });
            tracing::info!(
                entry = i,
                address = format_args!("{:#x}", patch.address),
                len,
                "remote patch put in"
            );
            status.store(PATCH_IN_PLACE, Ordering::Release);
        }
    }

    /// At a Present: the screenshot path to hand on, when a new request
    /// names a good one. shot_taken follows the request either way.
    pub fn shot(&self) -> Option<PathBuf> {
        let request = self.u32_at(SHOT_REQUEST_AT).load(Ordering::Acquire);
        if request == self.u32_at(SHOT_TAKEN_AT).load(Ordering::Relaxed) {
            return None;
        }
        let bytes: Vec<u8> = (0..SHOT_PATH_LEN)
            .map(|i| self.byte(SHOT_PATH_AT + i))
            .take_while(|&b| b != 0)
            .collect();
        let path = shot_path(&bytes);
        let path = match path {
            None => {
                tracing::warn!(
                    request,
                    path = %String::from_utf8_lossy(&bytes),
                    "remote screenshot not taken: the path is not absolute UTF-8 ending in .png"
                );
                None
            }
            Some(path) if inside_source_tree(&path) => {
                tracing::warn!(
                    request,
                    path = %path.display(),
                    "remote screenshot not taken: the path is inside a VIctory source tree"
                );
                None
            }
            path => path,
        };
        self.u32_at(SHOT_TAKEN_AT).store(request, Ordering::Release);
        path
    }

    /// The tag record, when tags_seq is even and unchanged across the copy.
    fn read_tags(&self) -> Option<Tags> {
        let seq = self.u32_at(TAGS_SEQ_AT).load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let mut tags: Tags = [seq; 8];
        for (i, word) in tags.iter_mut().enumerate().skip(1) {
            *word = self.u32_at(TAGS_SEQ_AT + 4 * i).load(Ordering::Relaxed);
        }
        fence(Ordering::Acquire);
        (self.u32_at(TAGS_SEQ_AT).load(Ordering::Relaxed) == seq).then_some(tags)
    }

    /// At title Present `frame`: takes the tag record when it is whole, not
    /// the one left from before the block was opened and not the one taken
    /// last (its seq unchanged), and tags_seen follows; otherwise the last
    /// good one stays, with the Present it was first taken at.
    pub fn take_tags(&self, frame: u64) {
        let Some(tags) = self.read_tags() else {
            return;
        };
        if tags[0] == self.tags_opened.load(Ordering::Relaxed) {
            return;
        }
        let mut taken = self.tags.lock().unwrap_or_else(|e| e.into_inner());
        if taken.newest().is_some_and(|&(_, last)| last[0] == tags[0]) {
            return;
        }
        taken.push((frame, tags));
        drop(taken);
        self.u32_at(TAGS_SEEN_AT).store(tags[0], Ordering::Release);
    }

    /// The tag record of title Present `present`: the newest one first
    /// taken at or before it, and the Present it was first taken at; `None`
    /// before one was (or when every record kept is newer).
    pub fn tags(&self, present: u64) -> Option<(u64, Tags)> {
        self.tags.lock().unwrap_or_else(|e| e.into_inner()).at(present)
    }

    /// At a Present, after the pins: drawn and frame_micros, then frames.
    pub fn presented_at(&self, frame: u64, micros: u64, drawn: u64) {
        self.u64_at(DRAWN_AT).store(drawn, Ordering::Relaxed);
        self.u64_at(FRAME_MICROS_AT).store(micros, Ordering::Relaxed);
        self.u64_at(FRAMES_AT).store(frame, Ordering::Release);
    }
}

/// A screenshot path from the block's bytes: UTF-8, absolute, ending in
/// `.png` (any case); the bytes stop before the NUL, and with none in the
/// field there is no path.
fn shot_path(bytes: &[u8]) -> Option<PathBuf> {
    if bytes.len() >= SHOT_PATH_LEN {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    let png = text.len() >= 4 && text.as_bytes()[text.len() - 4..].eq_ignore_ascii_case(b".png");
    let path = PathBuf::from(text);
    (png && path.is_absolute()).then_some(path)
}

/// True when an ancestor of `path` (made absolute, `..` folded) holds the
/// source tree's `.victory-root` marker: `victory_core`'s `ROOT_MARKER`.
fn inside_source_tree(path: &std::path::Path) -> bool {
    let Ok(path) = std::path::absolute(path) else {
        return true;
    };
    path.ancestors().any(|a| a.join(".victory-root").is_file())
}

/// Writes `bytes` at `address` in our own process the way the outside tool
/// did: `WriteProcessMemory`, which reports memory that is not there or not
/// writable instead of faulting.
fn write_own(address: u64, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the call checks the target itself and fails cleanly; the
    // source is our own slice.
    let ok = unsafe {
        let process = GetCurrentProcess();
        let source = bytes.as_ptr().cast();
        WriteProcessMemory(process, address as _, source, bytes.len(), &mut done) != 0
    };
    ok && done == bytes.len()
}

/// Makes both end pages of `[address, address + len)` writable and
/// executable, one page per call: a range of at most [`PATCH_BYTES`] spans
/// at most two pages, and `VirtualProtect` reports only the first page's
/// old protection (the pattern of the loader's `frame_rate`). The old
/// protections, for [`unprotect`]; `None` when a call fails, with the
/// calls that worked undone.
fn protect(address: u64, len: usize) -> Option<[(u64, u32); 2]> {
    use crate::memcalls::sys::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    let mut olds = [(address, 0), (address + len as u64 - 1, 0)];
    for k in 0..2 {
        let mut old = 0;
        let at = olds[k].0 as *const _;
        // SAFETY: the call checks the page itself and fails on memory that
        // is not committed.
        if unsafe { VirtualProtect(at, 1, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            unprotect(&olds[..k]);
            return None;
        }
        olds[k].1 = old;
    }
    Some(olds)
}

/// Puts back what [`protect`] changed, last first, so a page both ends
/// share gets the protection it had before the first call; false when a
/// call fails.
fn unprotect(olds: &[(u64, u32)]) -> bool {
    use crate::memcalls::sys::VirtualProtect;
    olds.iter().rev().fold(true, |ok, &(at, old)| {
        let mut unused = 0;
        // SAFETY: a page `protect` changed, back to what it had.
        ok & (unsafe { VirtualProtect(at as *const _, 1, old, &mut unused) } != 0)
    })
}

/// Puts `bytes` (1 to [`PATCH_BYTES`]) at `address` in our own process's
/// code and returns the bytes they replaced: the range is made
/// `PAGE_EXECUTE_READWRITE` ([`protect`]), read, written in one copy, given
/// its old protection back and flushed from the instruction cache. `None`
/// when a step fails, with what was changed put back: memory that is not
/// there fails the first `VirtualProtect` before anything is touched, and
/// when the old protection cannot be restored the original bytes are copied
/// back (the range made writable again first). Only when even that cannot
/// be done are the new bytes reported as written, with a warning.
fn swap_code(address: u64, bytes: &[u8]) -> Option<[u8; PATCH_BYTES]> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = bytes.len();
    if len == 0 || len > PATCH_BYTES {
        return None;
    }
    let at = address as *mut u8;
    let olds = protect(address, len)?;
    let mut original = [0; PATCH_BYTES];
    // SAFETY: committed, and readable and writable since `protect`; a
    // title thread may run these bytes meanwhile, which the module docs
    // leave to the tool (same-length whole instructions).
    unsafe {
        std::ptr::copy_nonoverlapping(at, original.as_mut_ptr(), len);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, len);
    }
    let mut done = Some(original);
    if !unprotect(&olds) {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            "remote patch: the old protection could not be put back"
        );
        if protect(address, len).is_some() {
            // SAFETY: writable again since the call above.
            unsafe { std::ptr::copy_nonoverlapping(original.as_ptr(), at, len) };
            unprotect(&olds);
            done = None;
        }
    }
    // SAFETY: our own process, the range just written.
    unsafe { FlushInstructionCache(GetCurrentProcess(), at.cast(), len) };
    done
}

/// The title's image, `[base, end)`, as the loader side gave it.
static TITLE_IMAGE: Mutex<Option<(u64, u64)>> = Mutex::new(None);

/// Called by the loader side once the title's own executable image is
/// mapped, with its `[base, base + SizeOfImage)`: the only memory a remote
/// patch may change. Until then every patch is refused.
pub fn set_title_image(base: u64, end: u64) {
    *TITLE_IMAGE.lock().unwrap_or_else(|e| e.into_inner()) = Some((base, end));
}

fn title_image() -> Option<(u64, u64)> {
    *TITLE_IMAGE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The block `VICTORY_REMOTE` names ([`block`]).
static BLOCK: OnceLock<Option<Block>> = OnceLock::new();

/// Without the `bench-remote` feature: never a block, whatever
/// `VICTORY_REMOTE` says (it is not read).
#[cfg(not(feature = "bench-remote"))]
fn block() -> Option<&'static Block> {
    None
}

/// The block `VICTORY_REMOTE` names, opened on first use; `None` when the
/// switch is unset or empty, or the mapping could not be made.
#[cfg(feature = "bench-remote")]
fn block() -> Option<&'static Block> {
    BLOCK
        .get_or_init(|| {
            let name = std::env::var_os("VICTORY_REMOTE").filter(|v| !v.is_empty())?;
            match Mapping::open(&name) {
                Ok(mapping) => {
                    // SAFETY: a page-aligned view of `SIZE` bytes, kept
                    // (in the block) for the rest of the process.
                    let mut block = unsafe { Block::new(mapping.base(), WINDOW) };
                    block._mapping = Some(mapping);
                    // Read directly, not through `asked_for!`, whose
                    // `VICTORY_AB` could turn code patching on without it.
                    let patches = std::env::var_os("VICTORY_REMOTE_PATCH")
                        .is_some_and(|v| v == "1");
                    block.allow_patches(patches);
                    block.announce();
                    let name = name.to_string_lossy();
                    tracing::info!(name = %name, size = SIZE, patches, "remote block open");
                    Some(block)
                }
                Err(error) => {
                    tracing::warn!(
                        name = %name.to_string_lossy(),
                        error,
                        "remote block not opened: the mapping could not be made; \
                         VICTORY_REMOTE ignored"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// For the pad poll (`gameinput`'s `Hub::poll`: the layer's poll thread
/// every 8 ms, and once on the thread that starts the hub, where the first
/// call may open the block): what each slot is, with the poll counted;
/// `None` without a block.
pub fn poll_pads() -> Option<[Slot; PADS]> {
    block().map(Block::poll)
}

/// The tool's tag record of title Present `present` and the Present it was
/// first taken at, for the benchmark record ([`Block::tags`]); `None`
/// without a block (this never opens it), or before a record was taken.
pub fn tags(present: u64) -> Option<(u64, Tags)> {
    BLOCK.get()?.as_ref()?.tags(present)
}

/// At the title's Present number `frame`, on its presenting thread: the
/// pins, the tags, the patches, then a screenshot request, then drawn,
/// frame_micros and frames. Nothing without a block.
pub fn presented(frame: u64) {
    let Some(block) = block() else {
        return;
    };
    block.apply_pins();
    block.take_tags(frame);
    block.set_image(title_image());
    block.apply_patches(Instant::now());
    if let Some(path) = block.shot() {
        tracing::info!(path = %path.display(), "remote screenshot asked for");
        crate::screenshot::request(path);
    }
    let micros = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64);
    block.presented_at(frame, micros, crate::draw::drawn());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zeroed, 8-aligned block of our own.
    fn buffer() -> Vec<u64> {
        vec![0; SIZE / 8]
    }

    fn base(buffer: &mut [u64]) -> *mut u8 {
        buffer.as_mut_ptr().cast()
    }

    fn put32(base: *mut u8, offset: usize, value: u32) {
        // SAFETY: inside a test buffer.
        unsafe { base.add(offset).cast::<u32>().write_unaligned(value) }
    }

    fn put64(base: *mut u8, offset: usize, value: u64) {
        // SAFETY: inside a test buffer.
        unsafe { base.add(offset).cast::<u64>().write_unaligned(value) }
    }

    fn get32(base: *mut u8, offset: usize) -> u32 {
        // SAFETY: inside a test buffer.
        unsafe { base.add(offset).cast::<u32>().read_unaligned() }
    }

    /// A pad record at the published offsets: seq +0, mode +4, buttons +8,
    /// then lt +12, rt +16, lx +20, ly +24, rx +28, ry +32.
    fn pad(base: *mut u8, slot: usize, seq: u32, mode: u32, buttons: u32, axes: [f32; 6]) {
        let at = PAD_AT + slot * PAD_LEN;
        put32(base, at, seq);
        put32(base, at + 4, mode);
        put32(base, at + 8, buttons);
        for (i, axis) in axes.iter().enumerate() {
            put32(base, at + 12 + 4 * i, axis.to_bits());
        }
    }

    const STILL: [f32; 6] = [0.0; 6];

    fn pin(base: *mut u8, i: usize, address: u64, len: u32, on: u32, bytes: &[u8]) {
        let at = PIN_AT + i * PIN_LEN;
        put64(base, at, address);
        put32(base, at + 8, len);
        put32(base, at + 12, on);
        for (j, &b) in bytes.iter().enumerate() {
            // SAFETY: inside a test buffer.
            unsafe { base.add(at + 16 + j).write(b) }
        }
    }

    fn status(base: *mut u8, i: usize) -> (u32, u32) {
        let at = PIN_STATUS_AT + i * PIN_STATUS_LEN;
        (get32(base, at), get32(base, at + 4))
    }

    fn shot_request(base: *mut u8, request: u32, path: &str) {
        let field = SHOT_PATH_AT;
        for (j, b) in path.bytes().chain(Some(0)).enumerate() {
            // SAFETY: inside a test buffer.
            unsafe { base.add(field + j).write(b) }
        }
        put32(base, SHOT_REQUEST_AT, request);
    }

    #[test]
    fn the_offsets_are_the_published_layout() {
        assert_eq!(SIZE, 0x2000);
        assert_eq!(MAGIC.to_le_bytes(), *b"VRM1");
        assert_eq!(
            [MAGIC_AT, VERSION_AT, PID_AT, PADS_AT, FRAMES_AT, FRAME_MICROS_AT, POLLS_AT],
            [0x000, 0x004, 0x008, 0x00C, 0x010, 0x018, 0x020]
        );
        assert_eq!(
            [WINDOW_LO_AT, WINDOW_HI_AT, SHOT_TAKEN_AT, PAD_SEEN_AT, DRAWN_AT],
            [0x028, 0x030, 0x038, 0x040, 0x050]
        );
        assert_eq!((PIN_STATUS_AT, PIN_STATUS_LEN), (0x080, 8));
        assert_eq!((PAD_AT, PAD_LEN, PADS), (0x400, 40, 4));
        assert_eq!((SHOT_REQUEST_AT, SHOT_PATH_AT, SHOT_PATH_LEN), (0x600, 0x608, 1016));
        assert_eq!((PINS_SEQ_AT, PIN_AT, PIN_LEN, PINS, PIN_BYTES), (0xA00, 0xA40, 80, 64, 64));
        assert_eq!(WINDOW, (1 << 32, 1 << 37));
        assert_eq!(VERSION, 3);
        assert_eq!(PATCH_STATUS_AT, 0x058);
        assert_eq!((PATCH_SEQ_AT, HEARTBEAT_AT, PATCH_AT), (0x1E40, 0x1E44, 0x1E80));
        assert_eq!((PATCH_LEN, PATCHES, PATCH_BYTES), (40, 8, 16));
        assert_eq!((TAGS_AT, TAGS_LEN), (0x1FC0, 64));
        assert_eq!((TAGS_SEQ_AT, TAGS_RECORD_LEN, TAGS_SEEN_AT), (0x1FC0, 32, 0x078));
        assert_eq!(
            [PATCH_NEVER_TRIED, PATCH_IN_PLACE, PATCH_REFUSED, PATCH_FAILED, PATCH_PUT_BACK],
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn the_header_is_written_with_the_window() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.announce();
        assert_eq!(get32(b, MAGIC_AT), MAGIC);
        assert_eq!(get32(b, VERSION_AT), 3);
        assert_eq!(get32(b, PID_AT), std::process::id());
        assert_eq!(get32(b, PADS_AT), 4);
        assert_eq!(block.u64_at(WINDOW_LO_AT).load(Ordering::Relaxed), 1 << 32);
        assert_eq!(block.u64_at(WINDOW_HI_AT).load(Ordering::Relaxed), 1 << 37);
    }

    #[test]
    fn opening_a_reused_block_zeroes_the_layer_counters_but_keeps_shot_taken() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        // What an earlier run left behind.
        put32(b, MAGIC_AT, MAGIC);
        put32(b, PID_AT, 1);
        put64(b, FRAMES_AT, 5000);
        put64(b, FRAME_MICROS_AT, 1_700_000_000_000_000);
        put64(b, POLLS_AT, 9000);
        put32(b, SHOT_TAKEN_AT, 7);
        for slot in 0..PADS {
            put32(b, PAD_SEEN_AT + 4 * slot, 12);
        }
        for i in 0..PINS {
            put32(b, PIN_STATUS_AT + i * PIN_STATUS_LEN, PIN_WRITTEN);
            put32(b, PIN_STATUS_AT + i * PIN_STATUS_LEN + 4, 33);
        }
        for i in 0..PATCHES {
            put32(b, PATCH_STATUS_AT + 4 * i, PATCH_IN_PLACE);
        }
        put32(b, TAGS_SEEN_AT, 40);
        block.announce();
        assert_eq!(get32(b, TAGS_SEEN_AT), 0, "tags_seen is the layer's and starts again");
        for i in 0..PATCHES {
            assert_eq!(get32(b, PATCH_STATUS_AT + 4 * i), PATCH_NEVER_TRIED, "patch {i}");
        }
        assert_eq!(get32(b, MAGIC_AT), MAGIC);
        assert_eq!(get32(b, PID_AT), std::process::id());
        for at in [FRAMES_AT, FRAME_MICROS_AT, POLLS_AT, DRAWN_AT] {
            assert_eq!(block.u64_at(at).load(Ordering::Relaxed), 0, "{at:#x}");
        }
        for slot in 0..PADS {
            assert_eq!(get32(b, PAD_SEEN_AT + 4 * slot), 0);
        }
        for i in 0..PINS {
            assert_eq!(status(b, i), (PIN_NEVER_TRIED, 0), "pin {i}");
        }
        assert_eq!(get32(b, SHOT_TAKEN_AT), 7, "an old request is not taken again");
    }

    /// A tag record at the published offsets: tags_seq +0, segment +4, then
    /// x, y, z, heading, speed, spare from +8.
    fn tag(base: *mut u8, seq: u32, segment: u32, values: [f32; 6]) {
        put32(base, TAGS_SEQ_AT, seq);
        put32(base, TAGS_SEQ_AT + 4, segment);
        for (i, v) in values.iter().enumerate() {
            put32(base, TAGS_SEQ_AT + 8 + 4 * i, v.to_bits());
        }
    }

    fn tag_values(tags: Tags) -> (u32, u32, [f32; 6]) {
        (tags[0], tags[1], std::array::from_fn(|i| f32::from_bits(tags[2 + i])))
    }

    #[test]
    fn an_even_tag_record_is_taken_with_its_present_and_tags_seen_follows() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.announce();
        block.take_tags(1);
        assert_eq!(block.tags(u64::MAX), None, "a zeroed record is not one");
        tag(b, 2, 7, [1.5, -2.0, 3.25, 90.0, 12.5, 1.75]);
        block.take_tags(5);
        let (at, tags) = block.tags(5).expect("taken");
        assert_eq!(at, 5);
        assert_eq!(tag_values(tags), (2, 7, [1.5, -2.0, 3.25, 90.0, 12.5, 1.75]), "every field from its offset");
        assert_eq!(get32(b, TAGS_SEEN_AT), 2);
        // The same record at a later Present keeps the Present it was first
        // taken at: the tool did not write again.
        block.take_tags(6);
        assert_eq!(block.tags(6).map(|t| t.0), Some(5));
        assert_eq!(block.tags(4), None, "nothing was taken by Present 4");
    }

    #[test]
    fn a_row_built_behind_the_title_gets_the_record_of_its_own_present() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.announce();
        // The tool writes a new record before each of Presents 10, 11, 12.
        for (frame, seq) in [(10, 2), (11, 4), (12, 6)] {
            tag(b, seq, seq, [frame as f32; 6]);
            block.take_tags(frame);
        }
        // The asynchronous line builds the row of Present 10 after the
        // title has taken 12's: the row still gets 10's place.
        assert_eq!(block.tags(10).map(|(at, t)| (at, t[1])), Some((10, 2)));
        assert_eq!(block.tags(11).map(|(at, t)| (at, t[1])), Some((11, 4)));
        assert_eq!(block.tags(99).map(|(at, t)| (at, t[1])), Some((12, 6)));
        // Only the last few are kept; a row older than all of them is empty.
        for frame in 13..13 + TAGS_KEPT as u64 {
            tag(b, 2 * frame as u32, 0, [0.0; 6]);
            block.take_tags(frame);
        }
        assert_eq!(block.tags(12), None);
        assert_eq!(block.tags(13).map(|t| t.0), Some(13));
    }

    #[test]
    fn an_odd_or_torn_tag_record_keeps_the_last_good_one() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.announce();
        tag(b, 4, 1, [1.0; 6]);
        block.take_tags(10);
        // Being written: seq odd, fields half done.
        tag(b, 5, 2, [2.0; 6]);
        block.take_tags(11);
        assert_eq!(block.tags(11).map(|(at, t)| (at, tag_values(t))), Some((10, (4, 1, [1.0; 6]))));
        assert_eq!(get32(b, TAGS_SEEN_AT), 4);
        // Even again, a new seq: taken.
        put32(b, TAGS_SEQ_AT, 6);
        block.take_tags(12);
        let (at, tags) = block.tags(12).unwrap();
        assert_eq!((at, tag_values(tags)), (12, (6, 2, [2.0; 6])));
        // A seq changed during the copy: read_tags refuses it.
        assert!(block.read_tags().is_some());
        put32(b, TAGS_SEQ_AT, 7);
        assert!(block.read_tags().is_none());
    }

    #[test]
    fn a_tag_record_left_from_before_the_block_was_opened_is_not_taken() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        // A tool of an earlier run left an even, whole record.
        tag(b, 40, 9, [5.0; 6]);
        put32(b, TAGS_SEEN_AT, 40);
        block.announce();
        assert_eq!(get32(b, TAGS_SEEN_AT), 0);
        for frame in 1..4 {
            block.take_tags(frame);
        }
        assert_eq!(block.tags(u64::MAX), None, "a dead tool's place does not fill the rows");
        assert_eq!(get32(b, TAGS_SEEN_AT), 0);
        // A live tool writes again: a new seq, taken.
        tag(b, 42, 9, [6.0; 6]);
        block.take_tags(4);
        assert_eq!(block.tags(4).map(|(at, t)| (at, t[0])), Some((4, 42)));
        assert_eq!(get32(b, TAGS_SEEN_AT), 42);
    }

    #[test]
    fn pad_modes_choose_real_scripted_or_no_pad() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        assert_eq!(block.poll(), [Slot::Real; PADS], "a zeroed block passes the pads through");
        pad(b, 0, 2, 0, 4, STILL);
        pad(b, 1, 2, 1, 4 | 1, [0.25, 0.75, -0.5, 0.5, -0.125, 0.875]);
        pad(b, 2, 2, 2, 0, STILL);
        pad(b, 3, 2, 7, 4, STILL);
        let slots = block.poll();
        assert_eq!(slots[0], Slot::Real);
        assert_eq!(
            slots[1],
            Slot::Scripted(Reading {
                buttons: 5,
                left_trigger: 0.25,
                right_trigger: 0.75,
                left_x: -0.5,
                left_y: 0.5,
                right_x: -0.125,
                right_y: 0.875,
            }),
            "every field from its published offset"
        );
        assert_eq!(slots[2], Slot::Empty);
        assert_eq!(slots[3], Slot::Real, "an unknown mode counts as 0");
        assert_eq!(block.u64_at(POLLS_AT).load(Ordering::Relaxed), 2);
    }

    #[test]
    fn an_odd_pad_seq_keeps_the_last_good_record_and_pad_seen_follows_it() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        pad(b, 1, 3, 1, 4, STILL);
        assert_eq!(block.poll()[1], Slot::Real, "odd before any good record: mode 0");
        assert_eq!(get32(b, PAD_SEEN_AT + 4), 0);
        pad(b, 1, 4, 1, 4, STILL);
        let scripted = Slot::Scripted(Reading {
            buttons: 4,
            ..Reading::default()
        });
        assert_eq!(block.poll()[1], scripted);
        assert_eq!(get32(b, PAD_SEEN_AT + 4), 4);
        // Being written: seq odd, fields half done.
        pad(b, 1, 5, 2, 0, STILL);
        assert_eq!(block.poll()[1], scripted);
        assert_eq!(get32(b, PAD_SEEN_AT + 4), 4);
        put32(b, PAD_AT + PAD_LEN, 6);
        assert_eq!(block.poll()[1], Slot::Empty);
        assert_eq!(get32(b, PAD_SEEN_AT + 4), 6);
        assert_eq!(get32(b, PAD_SEEN_AT), 0, "other slots keep theirs");
    }

    #[test]
    fn a_pin_is_written_at_presents_at_polls_or_both_as_its_on_bits_say() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let mut target = [0u8; 16];
        let at = target.as_mut_ptr() as u64;
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, (at, at + 16)) };
        pin(b, 0, at, 1, PIN_AT_PRESENT, &[1]);
        pin(b, 1, at + 1, 1, PIN_AT_POLL, &[2]);
        pin(b, 2, at + 2, 1, PIN_AT_PRESENT | PIN_AT_POLL, &[3]);
        block.poll();
        assert_eq!(
            [status(b, 0), status(b, 1), status(b, 2)],
            [(0, 0), (PIN_WRITTEN, 1), (PIN_WRITTEN, 1)]
        );
        block.apply_pins();
        assert_eq!(
            [status(b, 0), status(b, 1), status(b, 2)],
            [(PIN_WRITTEN, 1), (PIN_WRITTEN, 1), (PIN_WRITTEN, 2)]
        );
        // SAFETY: written behind the compiler's back by the calls above.
        let seen = unsafe { std::ptr::read_volatile(&target) };
        assert_eq!(seen[..4], [1, 2, 3, 0]);
    }

    #[test]
    fn a_pin_in_the_image_is_written_only_with_the_patch_switch_on() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let mut target = [0u8; 16];
        let at = target.as_mut_ptr() as u64;
        // SAFETY: our buffer, alive for the test; the pin window is elsewhere.
        let block = unsafe { Block::new(b, (1 << 40, (1 << 40) + 16)) };
        block.set_image(Some((at, at + 16)));
        pin(b, 0, at + 2, 2, PIN_AT_PRESENT, &[5, 6]);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_REFUSED, 0));
        block.allow_patches(true);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_WRITTEN, 1));
        // SAFETY: written behind the compiler's back by the call above.
        let seen = unsafe { std::ptr::read_volatile(&target) };
        assert_eq!(seen[1..5], [0, 5, 6, 0]);
        block.set_image(None);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_REFUSED, 1));
    }

    #[test]
    fn a_pin_inside_the_window_is_written_and_counted() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let mut target = [0u8; 16];
        let at = target.as_mut_ptr() as u64;
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, (at, at + 16)) };
        pin(b, 0, at + 4, 3, 1, &[7, 8, 9]);
        block.apply_pins();
        // SAFETY: written behind the compiler's back by the call above.
        let seen = unsafe { std::ptr::read_volatile(&target) };
        assert_eq!(seen[3..8], [0, 7, 8, 9, 0]);
        assert_eq!(status(b, 0), (PIN_WRITTEN, 1));
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_WRITTEN, 2), "a pin is written at every Present");
        assert_eq!(status(b, 1), (PIN_NEVER_TRIED, 0));
    }

    #[test]
    fn pins_outside_the_window_or_of_bad_length_are_refused() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let mut target = [0u8; 128];
        let at = target.as_mut_ptr() as u64;
        // The whole target: room for 65 bytes, so only the length check can
        // refuse pin 3.
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, (at, at + 128)) };
        pin(b, 0, at + 126, 4, 1, &[1; 4]); // runs past the window's end
        pin(b, 1, at - 1, 1, 1, &[1]); // below it
        pin(b, 2, at, 0, 1, &[]);
        pin(b, 3, at, 65, 1, &[1; 64]);
        pin(b, 4, u64::MAX - 1, 4, 1, &[1; 4]); // wraps
        block.apply_pins();
        for i in 0..5 {
            assert_eq!(status(b, i), (PIN_REFUSED, 0), "pin {i}");
        }
        // SAFETY: as in the test above.
        let seen = unsafe { std::ptr::read_volatile(&target) };
        assert!(seen.iter().all(|&x| x == 0));
    }

    #[test]
    fn a_pin_on_reserved_memory_fails_cleanly() {
        use crate::memcalls::sys::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: a reservation of our own, released below.
        let reserved =
            unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!reserved.is_null());
        let at = reserved as u64;
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, (at, at + 0x10000)) };
        pin(b, 0, at + 0x100, 4, 1, &[1, 2, 3, 4]);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_FAILED, 0));
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(reserved, 0, MEM_RELEASE) };
    }

    #[test]
    fn an_odd_pins_seq_reuses_the_previous_table_and_off_pins_keep_their_status() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let mut target = [0u8; 8];
        let at = target.as_mut_ptr() as u64;
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, (at, at + 8)) };
        put32(b, PINS_SEQ_AT, 2);
        pin(b, 0, at, 1, 1, &[5]);
        pin(b, 1, at + 8, 1, 1, &[5]); // refused
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_WRITTEN, 1));
        assert_eq!(status(b, 1), (PIN_REFUSED, 0));
        // The tool is rewriting the table: the copy from before is used.
        put32(b, PINS_SEQ_AT, 3);
        pin(b, 0, at, 1, 0, &[6]);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_WRITTEN, 2));
        // SAFETY: as in the tests above.
        assert_eq!(unsafe { std::ptr::read_volatile(&target) }[0], 5);
        // Done: both off now, and both keep what they had.
        pin(b, 1, at + 8, 1, 0, &[5]);
        put32(b, PINS_SEQ_AT, 4);
        block.apply_pins();
        assert_eq!(status(b, 0), (PIN_WRITTEN, 2));
        assert_eq!(status(b, 1), (PIN_REFUSED, 0));
    }

    /// A page of "code" of our own, as an image's text is: committed, byte
    /// j holding j, then made `PAGE_EXECUTE_READ`; released when dropped.
    struct CodePage(*mut u8);

    impl CodePage {
        fn new() -> CodePage {
            use crate::memcalls::sys::{
                MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
                VirtualProtect,
            };
            // SAFETY: a fresh page of our own, written before it is made
            // read-only.
            unsafe {
                let page = VirtualAlloc(
                    std::ptr::null(),
                    0x1000,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
                .cast::<u8>();
                assert!(!page.is_null());
                for j in 0..0x1000 {
                    page.add(j).write(j as u8);
                }
                let mut old = 0;
                assert_ne!(VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
                CodePage(page)
            }
        }

        fn at(&self) -> u64 {
            self.0 as u64
        }

        /// The title's image as the tests give it: just this page.
        fn image(&self) -> Option<(u64, u64)> {
            Some((self.at(), self.at() + 0x1000))
        }

        fn bytes(&self, offset: usize, len: usize) -> Vec<u8> {
            // SAFETY: inside our page, readable throughout; written behind
            // the compiler's back, hence volatile.
            (offset..offset + len).map(|j| unsafe { self.0.add(j).read_volatile() }).collect()
        }

        fn protection(&self) -> u32 {
            use crate::memcalls::sys::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: plain data, filled in by the call.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: our own page; the call writes `info` only.
            let size = unsafe { VirtualQuery(self.0.cast(), &mut info, size_of_val(&info)) };
            assert_ne!(size, 0);
            info.Protect
        }
    }

    impl Drop for CodePage {
        fn drop(&mut self) {
            use crate::memcalls::sys::{MEM_RELEASE, VirtualFree};
            // SAFETY: the page `new` made.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    /// The title's own bytes at `offset`, as `CodePage::new` wrote them.
    fn own(offset: usize, len: usize) -> Vec<u8> {
        (offset..offset + len).map(|j| j as u8).collect()
    }

    /// A block over `b` with patches allowed and `page` as the image.
    fn patch_block(b: *mut u8, page: &CodePage) -> Block {
        // SAFETY: the caller's buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.allow_patches(true);
        block.set_image(page.image());
        block
    }

    fn patch(base: *mut u8, i: usize, address: u64, len: u32, on: u32, bytes: &[u8]) {
        let at = PATCH_AT + i * PATCH_LEN;
        put64(base, at, address);
        put32(base, at + 8, len);
        put32(base, at + 12, on);
        for j in 0..PATCH_BYTES {
            // SAFETY: inside a test buffer.
            unsafe { base.add(at + 16 + j).write(bytes.get(j).copied().unwrap_or(0)) }
        }
    }

    fn patch_status(base: *mut u8, i: usize) -> u32 {
        get32(base, PATCH_STATUS_AT + 4 * i)
    }

    fn ms(t0: Instant, millis: u64) -> Instant {
        t0 + Duration::from_millis(millis)
    }

    #[test]
    fn a_wanted_patch_goes_in_and_the_original_comes_back_when_turned_off() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let block = patch_block(b, &page);
        let t0 = Instant::now();
        block.apply_patches(t0); // the heartbeat's first value: where counting starts
        patch(b, 0, page.at() + 0x10, 3, 1, &[0xAA, 0xBB, 0xCC]);
        put32(b, HEARTBEAT_AT, 1);
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0xF, 5), [0x0F, 0xAA, 0xBB, 0xCC, 0x13]);
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE, "kept, not put in again");
        assert_eq!(patch_status(b, 1), PATCH_NEVER_TRIED);
        patch(b, 0, page.at() + 0x10, 3, 0, &[0xAA, 0xBB, 0xCC]);
        block.apply_patches(ms(t0, 300));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK);
        assert_eq!(page.bytes(0xF, 5), own(0xF, 5));
        block.apply_patches(ms(t0, 400));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK, "an off entry keeps its status");
    }

    #[test]
    fn a_stale_heartbeat_puts_the_original_back() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let block = patch_block(b, &page);
        // Left behind by a tool that has gone: a table and a heartbeat that
        // are never seen to change.
        patch(b, 0, page.at() + 0x40, 2, 1, &[0x90, 0x90]);
        put32(b, HEARTBEAT_AT, 7);
        let t0 = Instant::now();
        block.apply_patches(t0);
        block.apply_patches(ms(t0, 500));
        assert_eq!(patch_status(b, 0), PATCH_NEVER_TRIED, "a heartbeat not seen to change");
        assert_eq!(page.bytes(0x40, 2), own(0x40, 2));
        put32(b, HEARTBEAT_AT, 8);
        block.apply_patches(ms(t0, 600));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x40, 2), [0x90, 0x90]);
        block.apply_patches(ms(t0, 2500));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE, "1.9 s without a beat: still fresh");
        block.apply_patches(ms(t0, 2600));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK, "2 s without a beat: stale");
        assert_eq!(page.bytes(0x40, 2), own(0x40, 2));
        put32(b, HEARTBEAT_AT, 9);
        block.apply_patches(ms(t0, 2700));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE, "back in when the tool beats again");
        assert_eq!(page.bytes(0x40, 2), [0x90, 0x90]);
    }

    #[test]
    fn a_patch_is_refused_with_the_switch_off_outside_the_image_len_0_or_17_or_no_image() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let at = page.at();
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.allow_patches(true);
        let t0 = Instant::now();
        block.apply_patches(t0);
        patch(b, 0, at + 0x80, 2, 1, &[0x90, 0x90]);
        put32(b, HEARTBEAT_AT, 1);
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_REFUSED, "before the image is known");
        block.set_image(page.image());
        block.allow_patches(false);
        patch(b, 1, at - 1, 2, 1, &[0x90, 0x90]); // starts below the image
        patch(b, 2, at + 0xFFF, 2, 1, &[0x90, 0x90]); // runs past its end
        patch(b, 3, at + 0x80, 0, 1, &[]);
        patch(b, 4, at + 0x80, 17, 1, &[0x90; 16]);
        patch(b, 5, u64::MAX - 1, 4, 1, &[0x90; 4]); // wraps
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 0), PATCH_REFUSED, "with the switch off");
        assert_eq!(page.bytes(0, 0x1000), own(0, 0x1000));
        block.allow_patches(true);
        block.apply_patches(ms(t0, 300));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        for i in 1..6 {
            assert_eq!(patch_status(b, i), PATCH_REFUSED, "patch {i}");
        }
        assert_eq!(page.bytes(0x7F, 4), [0x7F, 0x90, 0x90, 0x82]);
        assert_eq!(page.bytes(0xFF0, 0x10), own(0xFF0, 0x10));
    }

    #[test]
    fn changing_an_entrys_bytes_restores_the_first_patch_before_applying_the_second() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let block = patch_block(b, &page);
        let t0 = Instant::now();
        block.apply_patches(t0);
        put32(b, HEARTBEAT_AT, 1);
        patch(b, 0, page.at() + 0x20, 4, 1, &[1, 2, 3, 4]);
        block.apply_patches(ms(t0, 100));
        assert_eq!(page.bytes(0x20, 6), [1, 2, 3, 4, 0x24, 0x25]);
        // Moved by two bytes, so the second patch overlaps the first: it
        // keeps the title's own bytes only if the first came out before.
        patch(b, 0, page.at() + 0x22, 4, 1, &[9, 9, 9, 9]);
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x20, 6), [0x20, 0x21, 9, 9, 9, 9]);
        // New bytes at the same place: the same again.
        patch(b, 0, page.at() + 0x22, 4, 1, &[8, 8, 8, 8]);
        block.apply_patches(ms(t0, 300));
        assert_eq!(page.bytes(0x20, 6), [0x20, 0x21, 8, 8, 8, 8]);
        patch(b, 0, page.at() + 0x22, 4, 0, &[]);
        block.apply_patches(ms(t0, 400));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK);
        assert_eq!(page.bytes(0x20, 6), own(0x20, 6), "the title's own bytes, all of them");
    }

    #[test]
    fn a_patch_over_another_entrys_patch_is_refused_and_both_off_leave_the_own_bytes() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let block = patch_block(b, &page);
        let t0 = Instant::now();
        block.apply_patches(t0);
        put32(b, HEARTBEAT_AT, 1);
        patch(b, 0, page.at() + 0x30, 4, 1, &[0x90; 4]);
        patch(b, 1, page.at() + 0x32, 4, 1, &[0xCC; 4]); // shares two bytes
        patch(b, 2, page.at() + 0x30, 4, 1, &[0xCC; 4]); // the same place
        patch(b, 3, page.at() + 0x34, 2, 1, &[0xC3, 0xC3]); // just after: fine
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(patch_status(b, 1), PATCH_REFUSED);
        assert_eq!(patch_status(b, 2), PATCH_REFUSED);
        assert_eq!(patch_status(b, 3), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x30, 6), [0x90, 0x90, 0x90, 0x90, 0xC3, 0xC3]);
        // Entry 0 off: entry 1 may go in at the same Present, over the
        // title's own bytes.
        patch(b, 0, page.at() + 0x30, 4, 0, &[]);
        patch(b, 2, page.at() + 0x30, 4, 0, &[]);
        patch(b, 3, page.at() + 0x34, 2, 0, &[]);
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 1), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x30, 6), [0x30, 0x31, 0xCC, 0xCC, 0xCC, 0xCC]);
        // Everything off, the heartbeat stale: the title's own bytes.
        block.apply_patches(ms(t0, 2200));
        assert_eq!(patch_status(b, 1), PATCH_PUT_BACK);
        assert_eq!(page.bytes(0x30, 6), own(0x30, 6), "the title's own bytes, all of them");
    }

    #[test]
    fn a_patch_across_two_pages_keeps_each_pages_protection() {
        use crate::memcalls::sys::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
            PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        // SAFETY: two fresh pages of our own, released below; the first made
        // code-like, the second left data.
        let pages = unsafe {
            let pages =
                VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!pages.is_null());
            let mut old = 0;
            assert_ne!(VirtualProtect(pages, 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
            pages.cast::<u8>()
        };
        let protection = |at: *mut u8| {
            // SAFETY: plain data, filled in by the call.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: our own page; the call writes `info` only.
            assert_ne!(unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) }, 0);
            info.Protect
        };
        let at = pages as u64 + 0xFFE;
        assert_eq!(swap_code(at, &[1, 2, 3, 4]), Some([0; PATCH_BYTES]));
        // SAFETY: inside our pages.
        assert_eq!(unsafe { pages.add(0xFFF).read_volatile() }, 2);
        assert_eq!(protection(pages), PAGE_EXECUTE_READ);
        // SAFETY: as above.
        assert_eq!(protection(unsafe { pages.add(0x1000) }), PAGE_READWRITE);
        // SAFETY: the pages made above.
        unsafe { VirtualFree(pages.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn a_patch_on_a_page_execute_read_page_works_and_leaves_the_page_execute_read() {
        use crate::memcalls::sys::PAGE_EXECUTE_READ;
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        assert_eq!(page.protection(), PAGE_EXECUTE_READ);
        let block = patch_block(b, &page);
        let t0 = Instant::now();
        block.apply_patches(t0);
        put32(b, HEARTBEAT_AT, 1);
        patch(b, 0, page.at() + 0x100, 16, 1, &[0xCC; 16]);
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x100, 16), [0xCC; 16]);
        assert_eq!(page.protection(), PAGE_EXECUTE_READ);
        patch(b, 0, page.at() + 0x100, 16, 0, &[]);
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK);
        assert_eq!(page.bytes(0x100, 16), own(0x100, 16));
        assert_eq!(page.protection(), PAGE_EXECUTE_READ);
    }

    #[test]
    fn a_patch_on_memory_that_is_not_there_fails_cleanly() {
        use crate::memcalls::sys::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: a reservation of our own, released below.
        let reserved =
            unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!reserved.is_null());
        let at = reserved as u64;
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.allow_patches(true);
        block.set_image(Some((at, at + 0x10000)));
        let t0 = Instant::now();
        block.apply_patches(t0);
        put32(b, HEARTBEAT_AT, 1);
        patch(b, 0, at + 0x100, 2, 1, &[0x90, 0x90]);
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_FAILED);
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(reserved, 0, MEM_RELEASE) };
    }

    #[test]
    fn an_odd_patch_seq_keeps_the_last_table() {
        let mut buf = buffer();
        let b = base(&mut buf);
        let page = CodePage::new();
        let block = patch_block(b, &page);
        let t0 = Instant::now();
        block.apply_patches(t0);
        put32(b, HEARTBEAT_AT, 1);
        put32(b, PATCH_SEQ_AT, 2);
        patch(b, 0, page.at() + 0x200, 1, 1, &[0xC3]);
        block.apply_patches(ms(t0, 100));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        // The tool is rewriting the table: the copy from before is used.
        put32(b, PATCH_SEQ_AT, 3);
        patch(b, 0, page.at() + 0x200, 1, 0, &[]);
        block.apply_patches(ms(t0, 200));
        assert_eq!(patch_status(b, 0), PATCH_IN_PLACE);
        assert_eq!(page.bytes(0x200, 1), [0xC3]);
        put32(b, PATCH_SEQ_AT, 4);
        block.apply_patches(ms(t0, 300));
        assert_eq!(patch_status(b, 0), PATCH_PUT_BACK);
        assert_eq!(page.bytes(0x200, 1), own(0x200, 1));
    }

    #[test]
    fn a_good_shot_path_is_handed_on_once_per_request() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        assert_eq!(block.shot(), None, "no request yet");
        shot_request(b, 1, r"C:\shots\one.PNG");
        assert_eq!(block.shot(), Some(PathBuf::from(r"C:\shots\one.PNG")));
        assert_eq!(get32(b, SHOT_TAKEN_AT), 1);
        assert_eq!(block.shot(), None, "the same request is not taken twice");
        shot_request(b, 2, r"C:\shots\two.png");
        assert_eq!(block.shot(), Some(PathBuf::from(r"C:\shots\two.png")));
    }

    #[test]
    fn a_bad_shot_path_is_not_handed_on_but_shot_taken_follows() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        shot_request(b, 1, r"shots\relative.png");
        assert_eq!(block.shot(), None);
        assert_eq!(get32(b, SHOT_TAKEN_AT), 1);
        shot_request(b, 2, r"C:\shots\picture.bmp");
        assert_eq!(block.shot(), None);
        assert_eq!(get32(b, SHOT_TAKEN_AT), 2);
        // Not UTF-8.
        shot_request(b, 3, "C:\\x.png");
        // SAFETY: inside the buffer.
        unsafe { b.add(SHOT_PATH_AT + 3).write(0xff) };
        assert_eq!(block.shot(), None);
        assert_eq!(get32(b, SHOT_TAKEN_AT), 3);
        // No NUL anywhere in the field: an otherwise good path that fills
        // all of it, ending in ".png" at its last byte.
        let full = format!(r"C:\{}.png", "a".repeat(SHOT_PATH_LEN - 7));
        assert_eq!(full.len(), SHOT_PATH_LEN);
        for (j, byte) in full.bytes().enumerate() {
            // SAFETY: inside the buffer.
            unsafe { b.add(SHOT_PATH_AT + j).write(byte) };
        }
        put32(b, SHOT_REQUEST_AT, 4);
        assert_eq!(block.shot(), None);
        assert_eq!(get32(b, SHOT_TAKEN_AT), 4);
        // Inside the source tree (rule #1): this crate's own folder.
        let inside = format!(r"{}\shots\a.png", env!("CARGO_MANIFEST_DIR"));
        shot_request(b, 5, &inside);
        assert_eq!(block.shot(), None);
        assert_eq!(get32(b, SHOT_TAKEN_AT), 5);
    }

    #[test]
    fn frames_and_their_time_are_stored() {
        let mut buf = buffer();
        let b = base(&mut buf);
        // SAFETY: our buffer, alive for the test.
        let block = unsafe { Block::new(b, WINDOW) };
        block.presented_at(42, 1_700_000_000_000_000, 123_456);
        assert_eq!(block.u64_at(DRAWN_AT).load(Ordering::Relaxed), 123_456);
        assert_eq!(block.u64_at(FRAMES_AT).load(Ordering::Relaxed), 42);
        let micros = block.u64_at(FRAME_MICROS_AT).load(Ordering::Relaxed);
        assert_eq!(micros, 1_700_000_000_000_000);
    }

    #[test]
    fn the_same_name_opened_twice_gives_two_views_of_the_same_bytes() {
        let name = format!("victory-remote-test-{}", std::process::id());
        let first = Mapping::open(OsStr::new(&name)).expect("created");
        let second = Mapping::open(OsStr::new(&name)).expect("opened");
        assert_ne!(first.base(), second.base());
        put32(first.base(), PAD_AT, 0x1234_5678);
        assert_eq!(get32(second.base(), PAD_AT), 0x1234_5678);
        assert_eq!(get32(second.base(), SIZE - 4), 0, "zero-filled by the system");
    }
}
