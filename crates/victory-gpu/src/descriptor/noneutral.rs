//! `VICTORY_NO_NEUTRAL` (off by default; nothing here changes what a slot
//! shows while it is off, only counters are kept): no texture slot shows the
//! neutral stand-in ([`super::host`]'s `neutral_for`, gray 0x80, which lit
//! surfaces turn white: discussion 4669's one-frame white faces and white-cube
//! bushes) where a draw can read it.
//!
//! Where a slot would show the neutral texture until its texture's upload has
//! run, in this order:
//!
//! (a) Upload before the first read: a slot a draw reads through its table
//!     (a list's dynamic slot) whose view could not be made before the
//!     draw's own texture work is made again after it: that work recorded the
//!     texture's upload in the draw's list, ahead of the draw
//!     ([`Way::Upload`]). Slots shaders pick from the heap by an index they
//!     compute have no draw that declares them: nothing can be recorded
//!     ahead of their reads, they go to (b).
//! (b) A tiny copy of the right texture ([`tiny_view`], [`Way::Tiny`]): its
//!     smallest level of at most [`TINY_TEXELS`] texels a side, detiled on
//!     the CPU from title memory into a texture the CPU writes directly
//!     (a custom heap, write-combined, in the PC's memory), whole before the
//!     slot is written, so that every list (also one sent before, which reads
//!     the slot by index) reads the right texture at low detail. Made again
//!     only when its bytes changed ([`CACHE`]).
//! (c) Kept ([`Way::Kept`]): the slot goes on showing the texture it showed
//!     (of its dimension), as `VICTORY_KEEP_SHOWN=2`, where (b) cannot be
//!     made (layout or format not known, an XOR mode, a 1D or 3D view, more
//!     than [`MOST_SLICES`] slices, memory not mapped or all zeros).
//!
//! `=1`: the above where the neutral texture would show; a slot that showed
//! another texture of its dimension keeps it as `VICTORY_KEEP_SHOWN` says.
//! `=2`: also there the tiny copy of the right texture is shown rather than
//! another texture (only another view of the very texture is kept).
//!
//! (z) A zero copy ([`zero_view`], [`Way::Zero`]): where none of these is
//!     possible, a texture of the view's format and dimension holding
//!     zeros, what an empty target or memory not filled yet reads as.
//!
//! None possible: the neutral texture, counted ([`Counters`]). A slot the
//! host lets go of (its memory unmapped for 3 s, another texture's memory,
//! evicted) is not touched: the title does not read those.
//!
//! Only views of a texture the title fills, that a shader samples, are
//! counted as texture slots ([`Class::Texture`]). Views the host cannot make
//! for another reason ([`Class`]: the title's null views, ray-tracing
//! structures without a host structure, multisampled views, targets) are
//! counted apart, and with the switch on never show the neutral texture:
//! a null view (the title's own null view, as the console reads it), or a
//! zero copy (a target not rendered yet).
//!
//! A title slot whose stand-in stands is asked again at every look until
//! its view is made: those looks are counted once, as `again`, and keep
//! what the slot shows (a tiny copy is made again if its bytes changed).
//!
//! Every 600 frames a line says what was done (`textures meanwhile`); its
//! first words are the verdict ([`verdict`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::View;

/// `VICTORY_NO_NEUTRAL`: 0 off (the default), 1 or 2 ([`self`]).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_NO_NEUTRAL").ok().as_deref()))
}

fn parse_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

pub(crate) fn on() -> bool {
    mode() > 0
}

/// What a texture slot shows while its texture is not ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// The texture itself, ready (its host copy holds its bytes, or their
    /// upload runs before anything reads the slot).
    Ready,
    /// (a) Made after the reading draw's list recorded the upload.
    Upload,
    /// (b) The tiny copy of the right texture.
    Tiny,
    /// (c) What the slot showed.
    Kept,
    /// (z) A zero copy of the view's format and dimension.
    Zero,
    /// A null view (reads zeros): the title's null views, and views the
    /// host has no stand-in of their kind for.
    Null,
    /// The neutral texture: nothing else was possible.
    Neutral,
}

impl Way {
    fn code(self) -> u64 {
        self as u64
    }

    fn of_code(code: u64) -> Way {
        [Way::Ready, Way::Upload, Way::Tiny, Way::Kept, Way::Zero, Way::Null, Way::Neutral]
            .get(code as usize)
            .copied()
            .unwrap_or(Way::Neutral)
    }
}

/// What a view the host could not make is ([`class`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// A view of a texture the title fills from its memory, that a shader
    /// samples: the only kind that is counted as a texture slot and can
    /// show the neutral texture.
    Texture,
    /// The title's null view (no resource, or no memory), or a view of no
    /// texture dimension: the console reads zeros.
    Null,
    /// A ray-tracing structure's view while there is no host structure
    /// (hardware ray tracing off): null.
    Structure,
    /// A multisampled view: no stand-in has samples; null.
    Multisampled,
    /// A texture the title renders to or writes (a target, depth or
    /// unordered access texture): nothing of it is in title memory; an
    /// empty target reads zeros.
    Target,
}

pub(crate) const CLASSES: usize = 5;

/// SRV dimensions that are no sampled texture.
const UNKNOWN: u32 = 0;
const BUFFER: u32 = 1;
const TEXTURE2DMS: u32 = 6;
const TEXTURE2DMS_ARRAY: u32 = 7;
const STRUCTURE: u32 = 11;

/// The class of a view from what is known of it: `null`, no resource (or
/// no memory); `dimension`, the view's SRV dimension (none: the resource's
/// own); `fills`, the title fills the texture from its memory.
pub(crate) fn class_of(null: bool, dimension: Option<u32>, fills: bool) -> Class {
    match dimension {
        Some(STRUCTURE) => Class::Structure,
        _ if null => Class::Null,
        Some(UNKNOWN | BUFFER) => Class::Null,
        Some(d) if d > STRUCTURE => Class::Null,
        Some(TEXTURE2DMS | TEXTURE2DMS_ARRAY) => Class::Multisampled,
        _ if !fills => Class::Target,
        _ => Class::Texture,
    }
}

/// [`class_of`] a texture view (`super::host::is_texture_view`).
pub(crate) fn class(view: &View) -> Class {
    match view {
        View::Shader(r, desc) => {
            let null = *r == 0;
            class_of(null, desc.map(|d| d[1]), !null && crate::resource::title_fills(*r as crate::object::This))
        }
        View::Placed(false, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            class_of(address == 0, Some(desc[1]), crate::resource::placed_fills(resource))
        }
        _ => Class::Null,
    }
}

/// Why the host could not make a texture view ([`Counters::unmade`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unmade {
    /// The title's null view, or no texture dimension.
    Null,
    /// A ray-tracing structure's view, no host structure.
    Structure,
    /// A view of placed memory whose resource is not made.
    PlacedNotMade,
    /// No host copy: the host refused it or put it off (memory pressure).
    Refused,
    /// A host copy is there but the view is not one the host allows
    /// (format, depth, flags).
    NotAllowed,
}

const UNMADE: usize = 5;

/// Counts why a texture view was not made.
pub(crate) fn unmade(why: Unmade) {
    COUNTS.unmade[why as usize].fetch_add(1, Relaxed);
}

/// What a slot showed before ([`decide`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Before {
    /// Nothing a shader of this view can read: no texture, null, the
    /// neutral texture, a texture of another dimension, a buffer.
    Nothing,
    /// Another view of the very texture.
    Same,
    /// Another texture of the view's dimension, which `VICTORY_KEEP_SHOWN`
    /// keeps (`kept`) or not.
    Other { kept: bool },
}

/// What is known of a slot that is written with a texture view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// The texture can be shown at once.
    pub(crate) ready: bool,
    /// (a) is possible: a draw reads the slot and its upload is recorded in
    /// the draw's list before it.
    pub(crate) upload: bool,
    /// (b) is possible (asked lazily: [`decide`] asks only when it needs to).
    pub(crate) before: Before,
}

/// The decision ([`self`]): `tiny` makes the tiny copy and tells whether it
/// could; called at most once, and only when (b) is what remains; `zero`
/// the same of the zero copy, only when nothing but it remains.
pub(crate) fn decide(mode: u8, facts: Facts, tiny: impl FnOnce() -> bool, zero: impl FnOnce() -> bool) -> Way {
    if facts.ready {
        return Way::Ready;
    }
    if facts.before == Before::Same {
        // The right texture, at the levels it had: better than (a) or (b).
        return Way::Kept;
    }
    let kept = matches!(facts.before, Before::Other { kept: true });
    if mode == 0 {
        return if kept { Way::Kept } else { Way::Neutral };
    }
    if facts.upload {
        return Way::Upload;
    }
    if kept && mode == 1 {
        return Way::Kept;
    }
    if tiny() {
        return Way::Tiny;
    }
    // (c): what it showed, of its dimension, even where `VICTORY_KEEP_SHOWN`
    // would not keep it (gray reads white; another texture of the same
    // dimension at least reads as a texture).
    if matches!(facts.before, Before::Other { .. }) {
        return Way::Kept;
    }
    if zero() {
        return Way::Zero;
    }
    Way::Neutral
}

/// Where a slot was written ([`Counters`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// A title slot written with a view of a texture not made yet, made by
    /// the texture pass or a draw later (`HostHeap::mirror`, `later`).
    Later,
    /// A title slot made at once whose view the host could not make.
    AtOnce,
    /// A title slot shown after its texture's upload (`VICTORY_SHOW_AFTER`).
    ShowAfter,
    /// A title slot of a texture made while lists sent before may still run
    /// (`VICTORY_SHOW_NEW_LATER`).
    NewLater,
    /// A draw's table copy (a dynamic slot): read by the draw if it declares
    /// the entry.
    Table,
}

const SITES: usize = 5;

/// Counters since the start, by [`Site`] where they have one. The texture
/// ones count [`Class::Texture`] views alone, each slot write once: looks at
/// a title slot whose stand-in stands go to `again`.
pub(crate) struct Counters {
    pub(crate) written: [AtomicU64; SITES],
    pub(crate) ready: [AtomicU64; SITES],
    pub(crate) upload: AtomicU64,
    pub(crate) tiny: [AtomicU64; SITES],
    pub(crate) kept: [AtomicU64; SITES],
    pub(crate) zero: [AtomicU64; SITES],
    /// Texture views shown null: no stand-in of their kind.
    pub(crate) null: AtomicU64,
    pub(crate) neutral: [AtomicU64; SITES],
    /// Neutral in a table slot the draw declares: read by a draw for sure.
    pub(crate) neutral_read: AtomicU64,
    /// Neutral title slots a shader marked since (`VICTORY_SAMPLED_MARKS=1`):
    /// read by a draw (at most; the mark may be of the texture after it).
    pub(crate) neutral_marked: AtomicU64,
    /// ... not marked; the marks could not say (off, or no readback).
    pub(crate) neutral_unmarked: AtomicU64,
    pub(crate) neutral_unknown: AtomicU64,
    /// Looks at a title slot whose stand-in stood: not counted again.
    pub(crate) again: AtomicU64,
    /// Of them, the tiny copy made again (its bytes changed).
    pub(crate) again_tiny: AtomicU64,
    /// Views of the other classes ([`Class`], `[0]` unused): written, and
    /// shown null, a zero copy, the neutral texture.
    pub(crate) other: [AtomicU64; CLASSES],
    pub(crate) other_null: AtomicU64,
    pub(crate) other_zero: AtomicU64,
    pub(crate) other_neutral: AtomicU64,
    /// Why texture views were not made ([`Unmade`]).
    pub(crate) unmade: [AtomicU64; UNMADE],
    /// Tiny copies made, found in [`CACHE`] (of them, without reading: one
    /// checked this frame), of all-zero memory, and why one could not be
    /// made ([`NoTiny`]); zero copies of texture views by that why.
    pub(crate) tiny_made: AtomicU64,
    pub(crate) tiny_cached: AtomicU64,
    pub(crate) tiny_fresh: AtomicU64,
    pub(crate) tiny_zeros: AtomicU64,
    pub(crate) no_tiny: [AtomicU64; NO_TINY],
    pub(crate) zero_why: [AtomicU64; NO_TINY],
    /// Nanoseconds spent on (a) and (b).
    pub(crate) upload_ns: AtomicU64,
    pub(crate) tiny_ns: AtomicU64,
    pub(crate) tiny_most_ns: AtomicU64,
}

pub(crate) static COUNTS: Counters = Counters {
    written: [const { AtomicU64::new(0) }; SITES],
    ready: [const { AtomicU64::new(0) }; SITES],
    upload: AtomicU64::new(0),
    tiny: [const { AtomicU64::new(0) }; SITES],
    kept: [const { AtomicU64::new(0) }; SITES],
    zero: [const { AtomicU64::new(0) }; SITES],
    null: AtomicU64::new(0),
    neutral: [const { AtomicU64::new(0) }; SITES],
    neutral_read: AtomicU64::new(0),
    neutral_marked: AtomicU64::new(0),
    neutral_unmarked: AtomicU64::new(0),
    neutral_unknown: AtomicU64::new(0),
    again: AtomicU64::new(0),
    again_tiny: AtomicU64::new(0),
    other: [const { AtomicU64::new(0) }; CLASSES],
    other_null: AtomicU64::new(0),
    other_zero: AtomicU64::new(0),
    other_neutral: AtomicU64::new(0),
    unmade: [const { AtomicU64::new(0) }; UNMADE],
    tiny_made: AtomicU64::new(0),
    tiny_cached: AtomicU64::new(0),
    tiny_fresh: AtomicU64::new(0),
    tiny_zeros: AtomicU64::new(0),
    no_tiny: [const { AtomicU64::new(0) }; NO_TINY],
    zero_why: [const { AtomicU64::new(0) }; NO_TINY],
    upload_ns: AtomicU64::new(0),
    tiny_ns: AtomicU64::new(0),
    tiny_most_ns: AtomicU64::new(0),
};

/// When counting began (for the rate of tiny copies made).
static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Counts a slot written at `site` with a view of `class` and what it
/// showed (`way`). `index`: a title slot's, watched for the marks when it
/// shows the neutral texture; `read`: a table slot the draw declares.
pub(crate) fn count(site: Site, class: Class, way: Way, index: Option<u32>, read: bool) {
    START.get_or_init(std::time::Instant::now);
    let s = site as usize;
    let c = &COUNTS;
    if class != Class::Texture {
        // (Made, or kept: nothing stood in for it; a target made is no
        // texture slot.)
        if matches!(way, Way::Ready | Way::Upload | Way::Kept) {
            return;
        }
        c.other[class as usize].fetch_add(1, Relaxed);
        match way {
            Way::Null => c.other_null.fetch_add(1, Relaxed),
            Way::Zero => c.other_zero.fetch_add(1, Relaxed),
            Way::Neutral => {
                if read {
                    c.neutral_read.fetch_add(1, Relaxed);
                }
                if let Some(index) = index {
                    watch(index);
                }
                c.other_neutral.fetch_add(1, Relaxed)
            }
            // (Made, or kept: nothing stood in for it.)
            _ => 0,
        };
        return;
    }
    c.written[s].fetch_add(1, Relaxed);
    match way {
        Way::Ready => c.ready[s].fetch_add(1, Relaxed),
        Way::Upload => c.upload.fetch_add(1, Relaxed),
        Way::Tiny => c.tiny[s].fetch_add(1, Relaxed),
        Way::Kept => c.kept[s].fetch_add(1, Relaxed),
        Way::Zero => c.zero[s].fetch_add(1, Relaxed),
        Way::Null => c.null.fetch_add(1, Relaxed),
        Way::Neutral => {
            if read {
                c.neutral_read.fetch_add(1, Relaxed);
            }
            if let Some(index) = index {
                watch(index);
            }
            c.neutral[s].fetch_add(1, Relaxed)
        }
    };
}

/// A title slot's stand-in, as `super::host::HostHeap` notes it to know a
/// look at the slot again (the record `key` it stands for, what the slot
/// holds and how it came to: [`Way`]).
pub(crate) fn stand_word(raw: usize, way: Way) -> u64 {
    // (A resource's address is 8-aligned: the way goes in its low bits.)
    (raw as u64 & !7) | way.code()
}

/// The [`Way`] a [`stand_word`] holds, if it is of `raw`.
pub(crate) fn stand_way(word: u64, raw: usize) -> Option<Way> {
    (word != 0 && word & !7 == raw as u64 & !7).then(|| Way::of_code(word & 7))
}

/// What a look at a title slot whose stand-in `was` stands does: whether to
/// make the stand-in again (a tiny copy whose bytes may have changed, or one
/// of the stand-ins short of the right texture).
pub(crate) fn again(was: Way) -> bool {
    COUNTS.again.fetch_add(1, Relaxed);
    matches!(was, Way::Tiny | Way::Zero | Way::Neutral | Way::Null)
}

/// Title slots given the neutral texture as the host let their texture go
/// (its memory unmapped for 3 s, another texture's memory now, evicted):
/// left as they were, the title reads them no more.
pub(crate) static LET_GO: AtomicU64 = AtomicU64::new(0);

/// What a title slot given the neutral texture showed until then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Showed {
    /// Nothing (a null view): never made, or made null.
    Nothing,
    /// The neutral texture already (the title's write of the slot gave it).
    Neutral,
    /// A texture not made from a record (a tiny copy, another view kept).
    Unmade,
    /// A view of another dimension, or of a buffer.
    OtherDimension,
    /// Another texture of its dimension not kept.
    OtherTexture,
}

static SHOWED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts what a title slot given the neutral texture showed before.
pub(crate) fn showed(what: Showed) {
    SHOWED[what as usize].fetch_add(1, Relaxed);
}

/// Title slots shown the neutral texture lately, and the frame: asked of the
/// marks at the next report.
static WATCHED: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
const MOST_WATCHED: usize = 1 << 16;

fn watch(index: u32) {
    let mut w = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if w.len() < MOST_WATCHED {
        w.push((index, crate::frame::current()));
    } else {
        COUNTS.neutral_unknown.fetch_add(1, Relaxed);
    }
}

/// The watched slots of frames at least `settle` before `now`: whether a
/// shader marked each since it went neutral.
fn ask_marks(now: u64, settle: u64) {
    let asked: Vec<(u32, u64)> = {
        let mut w = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let (old, young): (Vec<_>, Vec<_>) = w.drain(..).partition(|&(_, f)| f + settle <= now);
        *w = young;
        old
    };
    for (index, from) in asked {
        let counter = match crate::sampled::sampled_since(index, from) {
            Some(true) => &COUNTS.neutral_marked,
            Some(false) => &COUNTS.neutral_unmarked,
            None => &COUNTS.neutral_unknown,
        };
        counter.fetch_add(1, Relaxed);
    }
}

/// Every 600 frames (asked often, by the texture pass's flips): the report.
pub(crate) fn tick() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + 600 || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    ask_marks(frame, 60);
    report();
}

fn sum(a: &[AtomicU64]) -> u64 {
    a.iter().map(|n| n.load(Relaxed)).sum()
}

/// The line's first words: `read` slots that showed the neutral texture
/// where a draw read them (declared by its table, or marked by a shader),
/// `unchecked` title slots that showed it where the marks could not say.
pub(crate) fn verdict(read: u64, unchecked: u64) -> String {
    match (read, unchecked) {
        (0, 0) => "CLEAN".to_owned(),
        (0, n) => format!("UNCHECKED: {n} title slots showed the stand-in, the marks could not say if a draw read them (VICTORY_SAMPLED_MARKS=1 tells)"),
        (n, _) => format!("{n} slots showed the stand-in where a draw read them"),
    }
}

fn report() {
    let c = &COUNTS;
    let each = |a: &[AtomicU64; SITES]| a.each_ref().map(|n| n.load(Relaxed));
    let read = c.neutral_read.load(Relaxed) + c.neutral_marked.load(Relaxed);
    // Watched slots not asked yet are not unchecked: asked at the next one.
    let unchecked = c.neutral_unknown.load(Relaxed);
    let minutes = START.get().map_or(0.0, |s| s.elapsed().as_secs_f64() / 60.0).max(1.0 / 60.0);
    let made = c.tiny_made.load(Relaxed);
    tracing::info!(
        "textures meanwhile (VICTORY_NO_NEUTRAL={}), since the start: {}; texture slots (a texture the title fills, sampled) written {} ({:?} by site: later, at once, shown after, new later, table), ready at once {}, (a) made after their upload in the reading draw's list {}, (b) tiny copies of the right texture {} ({:?}; {} made, {} found made, {} of them checked this frame already; {} of all-zero memory), (c) kept what they showed {} ({:?}), (z) zero copies {} ({:?}; the right one unreadable: {:?}), null {}; neutral shown {} ({:?}; of title slots, what they showed: {:?} nothing, the neutral texture already, a texture not of a record, another dimension or a buffer, another texture), neutral shown and read by a draw {} (declared by its table) + {} (marked by a shader since, at most; {} not marked, {} the marks could not say); looks again at a slot whose stand-in stood {} (not counted above; {} tiny copies made again); neutral as their texture was let go {} (not read); not textures to sample, their own: written {:?} (-, the title's null views, ray-tracing structures without a host structure, multisampled, targets), shown null {}, a zero copy {}, neutral {}; why the host made no view: {:?} (null, structure, placed texture not made, host refused or put off, view the host does not allow); no tiny copy: {:?} (not a texture, dimension, layout, XOR, format, slices, too big, unmapped, zeros, not made); cost: tiny copies made {:.0} a minute, (a) {:.1} ms, (b) {:.1} ms, the longest (b) {} us",
        mode(),
        verdict(read, unchecked),
        sum(&c.written),
        each(&c.written),
        sum(&c.ready),
        c.upload.load(Relaxed),
        sum(&c.tiny),
        each(&c.tiny),
        made,
        c.tiny_cached.load(Relaxed),
        c.tiny_fresh.load(Relaxed),
        c.tiny_zeros.load(Relaxed),
        sum(&c.kept),
        each(&c.kept),
        sum(&c.zero),
        each(&c.zero),
        c.zero_why.each_ref().map(|n| n.load(Relaxed)),
        c.null.load(Relaxed),
        sum(&c.neutral),
        each(&c.neutral),
        SHOWED.each_ref().map(|n| n.load(Relaxed)),
        c.neutral_read.load(Relaxed),
        c.neutral_marked.load(Relaxed),
        c.neutral_unmarked.load(Relaxed),
        unchecked,
        c.again.load(Relaxed),
        c.again_tiny.load(Relaxed),
        LET_GO.load(Relaxed),
        c.other.each_ref().map(|n| n.load(Relaxed)),
        c.other_null.load(Relaxed),
        c.other_zero.load(Relaxed),
        c.other_neutral.load(Relaxed),
        c.unmade.each_ref().map(|n| n.load(Relaxed)),
        c.no_tiny.each_ref().map(|n| n.load(Relaxed)),
        made as f64 / minutes,
        c.upload_ns.load(Relaxed) as f64 / 1e6,
        c.tiny_ns.load(Relaxed) as f64 / 1e6,
        c.tiny_most_ns.load(Relaxed) / 1000,
    );
}

/// Why no tiny copy could be made ([`tiny_view`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoTiny {
    NotTexture,
    Dimension,
    Layout,
    Xor,
    Format,
    Slices,
    TooBig,
    Unmapped,
    /// (No longer: all-zero memory is what the texture holds, its tiny
    /// copy is made. Kept for the line's columns.)
    #[allow(dead_code)]
    Zeros,
    NotMade,
}

const NO_TINY: usize = 10;

/// The largest side of a tiny copy, in texels.
pub(crate) const TINY_TEXELS: u32 = 16;
/// The most array slices (cube faces) a tiny copy has.
pub(crate) const MOST_SLICES: u32 = 256;
/// The most title memory read at once for one: a single 2D texture reads
/// only the start of its memory (its smallest levels lie there), an array
/// all of it; else ([`gather`]) the span a slice's level lies in.
const MOST_READ: u64 = 1 << 20;
/// The most title memory [`gather`] reads for one tiny copy.
const MOST_GATHER: u64 = 4 << 20;

/// The level of a `width` x `height` texture of `mips` levels a tiny copy is
/// made of: the largest whose sides are at most [`TINY_TEXELS`], else the
/// last.
#[cfg(test)]
pub(crate) fn tiny_level(width: u32, height: u32, mips: u32) -> u32 {
    tiny_level_of(width, height, 1, mips)
}

/// The tiny level (as `tiny_level`) of a texture `depth` deep (3D; else 1).
pub(crate) fn tiny_level_of(width: u32, height: u32, depth: u32, mips: u32) -> u32 {
    let last = mips.max(1) - 1;
    let fits = |l: u32| [width, height, depth].iter().all(|&s| (s >> l).max(1) <= TINY_TEXELS);
    (0..=last).find(|&l| fits(l)).unwrap_or(last)
}

/// SRV dimensions (the title's view words' second word).
const TEXTURE1D: u32 = 2;
const TEXTURE1D_ARRAY: u32 = 3;
const TEXTURE2D: u32 = 4;
const TEXTURE2D_ARRAY: u32 = 5;
const TEXTURE3D: u32 = 8;
const TEXTURECUBE: u32 = 9;
const TEXTURECUBE_ARRAY: u32 = 10;

/// The array slices of the texture a view of dimension `dimension` reads
/// (`first`, `count` from its words), of a texture of `slices`: the first
/// slice and how many the tiny copy holds, or why none.
pub(crate) fn tiny_slices(dimension: u32, first: u32, count: u32, slices: u32) -> Result<(u32, u32), NoTiny> {
    let (first, count) = match dimension {
        TEXTURE2D => (0, 1),
        TEXTURE2D_ARRAY => (first, count.min(slices.saturating_sub(first))),
        TEXTURECUBE => (0, 6),
        // (`first` a face, `count` cubes.)
        TEXTURECUBE_ARRAY => (first, count.saturating_mul(6).min(slices.saturating_sub(first))),
        _ => return Err(NoTiny::Dimension),
    };
    if count == 0 || first + count > slices {
        return Err(NoTiny::Slices);
    }
    if count > MOST_SLICES || (dimension == TEXTURECUBE_ARRAY && !count.is_multiple_of(6)) {
        return Err(NoTiny::Slices);
    }
    Ok((first, count))
}

/// Level `level` of slices `first..first + count` of a texture in `layout`
/// (3D: its depth slices, `first` 0), element by element through
/// [`victory_formats::texture::Layout::offset`]: any layout it addresses (the
/// XOR modes, arrays too large to read whole, 3D). `read(offset, bytes)`
/// fills `bytes` from the texture's memory at `offset`, false if it cannot
/// (memory not mapped). Linear rows of the level's elements, a slice after
/// the other.
pub(crate) fn gather(
    layout: &victory_formats::texture::Layout,
    level: u32,
    first: u32,
    count: u32,
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
) -> Result<Vec<u8>, NoTiny> {
    let m = *layout.mips.get(level as usize).ok_or(NoTiny::Layout)?;
    let eb = layout.desc.element_bytes as usize;
    let elements = m.width as usize * m.height as usize;
    let plane = elements * eb;
    let mut out = vec![0u8; plane * count as usize];
    let mut offsets = Vec::with_capacity(elements);
    let mut span = Vec::new();
    let mut total = 0u64;
    for s in 0..count {
        offsets.clear();
        for y in 0..m.height {
            for x in 0..m.width {
                let at = layout.offset(level, x, y, first + s).map_err(|e| match e {
                    victory_formats::texture::Error::Unsupported => NoTiny::Xor,
                    _ => NoTiny::Layout,
                })?;
                offsets.push(at);
            }
        }
        let lo = offsets.iter().copied().min().ok_or(NoTiny::Layout)?;
        let hi = offsets.iter().copied().max().ok_or(NoTiny::Layout)? + eb as u64;
        total += hi - lo;
        if hi - lo > MOST_READ || total > MOST_GATHER {
            return Err(NoTiny::TooBig);
        }
        span.clear();
        span.resize((hi - lo) as usize, 0);
        if !read(lo, &mut span) {
            return Err(NoTiny::Unmapped);
        }
        let out = &mut out[s as usize * plane..(s as usize + 1) * plane];
        for (i, &at) in offsets.iter().enumerate() {
            let at = (at - lo) as usize;
            out[i * eb..(i + 1) * eb].copy_from_slice(&span[at..at + eb]);
        }
    }
    Ok(out)
}

/// The texture a texture view is of and the view's words (a view without
/// a description: the resource's own, `crate::resource::own_view_words`).
fn view_words(view: &View) -> Result<(crate::object::This, [u32; 10]), NoTiny> {
    match view {
        View::Shader(r, Some(words)) if *r != 0 => Ok((*r as crate::object::This, *words)),
        View::Shader(r, None) if *r != 0 => {
            let this = *r as crate::object::This;
            Ok((this, crate::resource::own_view_words(this).ok_or(NoTiny::NotTexture)?))
        }
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let this = crate::resource::texture_at(address, resource).ok_or(NoTiny::NotTexture)?;
            Ok((this, desc[..10].try_into().map_err(|_| NoTiny::NotTexture)?))
        }
        _ => Err(NoTiny::NotTexture),
    }
}

/// A tiny copy made, by what it was made of: the title memory and its
/// description, the view's format and slices; the digest of its bytes and
/// the frame they were last read in.
type Key = (u64, [u32; 4], u32, u32, u32);
static CACHE: Mutex<Option<std::collections::HashMap<Key, (ID3D12Resource, u64, u64)>>> = Mutex::new(None);
static CACHE_ORDER: Mutex<std::collections::VecDeque<Key>> = Mutex::new(std::collections::VecDeque::new());
const CACHE_MOST: usize = 512;

/// The tiny copy of the texture `view` shows, its view written at `at`
/// ([`self`] (b)); the resource the slot keeps.
pub(crate) fn tiny_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<ID3D12Resource, NoTiny> {
    let began = std::time::Instant::now();
    let made = make_tiny(view, at);
    let ns = began.elapsed().as_nanos() as u64;
    COUNTS.tiny_ns.fetch_add(ns, Relaxed);
    COUNTS.tiny_most_ns.fetch_max(ns, Relaxed);
    if let Err(why) = made {
        COUNTS.no_tiny[why as usize].fetch_add(1, Relaxed);
    }
    made
}

fn make_tiny(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<ID3D12Resource, NoTiny> {
    use victory_formats::texture::Dimension;
    let (this, words) = view_words(view)?;
    let dimension = words[1];
    let volume = dimension == TEXTURE3D;
    if !volume && !matches!(dimension, TEXTURE2D | TEXTURE2D_ARRAY | TEXTURECUBE | TEXTURECUBE_ARRAY) {
        return Err(NoTiny::Dimension);
    }
    let (layout, memory, _) = crate::resource::title_texture(this).ok_or(NoTiny::Layout)?;
    let want = if volume { Dimension::Tex3d } else { Dimension::Tex2d };
    if layout.desc.samples != 1 || layout.desc.dimension != want {
        return Err(NoTiny::Layout);
    }
    let xor = layout.desc.swizzle.xor();
    if !layout.addressable() {
        return Err(if xor { NoTiny::Xor } else { NoTiny::Layout });
    }
    let format = crate::resource::pc_format(words[0]);
    let element = (u64::from(layout.desc.element_bytes), u64::from(layout.desc.block));
    if format == 0 || format > 99 || crate::resource::element(format) != Some(element) {
        return Err(NoTiny::Format);
    }
    if crate::resource::DEPTH_FORMATS.iter().any(|&(typed, _)| typed == format) {
        return Err(NoTiny::Format);
    }
    let depth = if volume { layout.desc.depth } else { 1 };
    let level = tiny_level_of(layout.desc.width, layout.desc.height, depth, layout.desc.mips);
    let m = *layout.mips.get(level as usize).ok_or(NoTiny::Layout)?;
    // The view's slices: words 4.. after format, dimension, mapping, pad:
    // a 2D array's most detailed mip, mips, first slice, size; a cube
    // array's most detailed mip, mips, first face, cubes. 3D: the level's
    // depth slices.
    let (first, count) = if volume { (0, m.depth) } else { tiny_slices(dimension, words[6], words[7], layout.slices)? };
    let key: Key = (memory as u64, [layout.desc.width, layout.desc.height, layout.desc.mips, layout.slices], format, first, count);
    let width = m.width * layout.desc.block;
    let height = m.height * layout.desc.block;
    let srv = tiny_srv(dimension, format, words[2], count);
    let host = crate::host::host().ok_or(NoTiny::NotMade)?;
    let frame = crate::frame::current();
    // Read already this frame (each draw's table copy asks again): as it was.
    let fresh = {
        let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().and_then(|c| c.get(&key)).filter(|(_, _, f)| *f == frame).map(|(t, _, _)| t.clone())
    };
    if let Some(tiny) = fresh {
        COUNTS.tiny_cached.fetch_add(1, Relaxed);
        COUNTS.tiny_fresh.fetch_add(1, Relaxed);
        // SAFETY: a slot of our heap, a live texture of the view's format
        // and dimension.
        unsafe { host.device.CreateShaderResourceView(&tiny, Some(&srv), at) };
        return Ok(tiny);
    }
    let eb = layout.desc.element_bytes as usize;
    let row = m.width as usize * eb;
    let plane = row * m.height as usize;
    let whole = if layout.slices == 1 { layout.bytes_from(level) } else { layout.size };
    let linear = if !xor && !volume && !layout.thick && whole <= MOST_READ {
        let read = whole as usize;
        if crate::texture::mapped_bytes(memory as *const u8, read) < read as u64 {
            return Err(NoTiny::Unmapped);
        }
        let mut tiled = vec![0u8; read];
        if !crate::host::read_into(memory as *const u8, &mut tiled) {
            return Err(NoTiny::Unmapped);
        }
        let mut linear = vec![0u8; plane * count as usize];
        for s in 0..count {
            let out = &mut linear[s as usize * plane..(s as usize + 1) * plane];
            layout.detile(&tiled, level, first + s, out, row, plane).map_err(|_| NoTiny::Layout)?;
        }
        linear
    } else {
        gather(&layout, level, first, count, |offset, bytes| {
            let at = (memory as *const u8).wrapping_add(offset as usize);
            crate::texture::mapped_bytes(at, bytes.len()) >= bytes.len() as u64 && crate::host::read_into(at, bytes)
        })?
    };
    if linear.iter().all(|&b| b == 0) {
        // Not streamed in yet, or black: zeros are what the texture holds
        // now, and what the console reads.
        COUNTS.tiny_zeros.fetch_add(1, Relaxed);
    }
    let digest = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        linear.hash(&mut h);
        h.finish()
    };
    let cached = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.as_mut().and_then(|c| c.get_mut(&key)).filter(|(_, d, _)| *d == digest).map(|entry| {
            entry.2 = frame;
            entry.0.clone()
        })
    };
    let tiny = match cached {
        Some(t) => {
            COUNTS.tiny_cached.fetch_add(1, Relaxed);
            t
        }
        None => {
            let shape = if volume { Shape::Volume } else { Shape::Flat };
            let t = cpu_texture(&host.device, shape, width, height, count, format, &linear, row, plane).ok_or(NoTiny::NotMade)?;
            COUNTS.tiny_made.fetch_add(1, Relaxed);
            let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
            let cache = cache.get_or_insert_with(Default::default);
            if cache.insert(key, (t.clone(), digest, frame)).is_none() {
                let mut order = CACHE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                order.push_back(key);
                while order.len() > CACHE_MOST {
                    if let Some(old) = order.pop_front() {
                        // (Slots that show it keep it alive.)
                        cache.remove(&old);
                    }
                }
            }
            t
        }
    };
    // SAFETY: a slot of our heap, a live texture of the view's format and
    // dimension.
    unsafe { host.device.CreateShaderResourceView(&tiny, Some(&srv), at) };
    Ok(tiny)
}

/// Zero copies made, by format and view dimension ([`zero_view`]).
static ZEROS: Mutex<Option<std::collections::HashMap<(u32, u32), ID3D12Resource>>> = Mutex::new(None);

/// The shape and slices of the zero copy for a view of `dimension`; `None`:
/// none (no texture dimension, multisampled).
pub(crate) fn zero_shape(dimension: u32) -> Option<(Shape, u32)> {
    Some(match dimension {
        TEXTURE1D | TEXTURE1D_ARRAY => (Shape::Line, 1),
        TEXTURE2D | TEXTURE2D_ARRAY => (Shape::Flat, 1),
        TEXTURECUBE | TEXTURECUBE_ARRAY => (Shape::Flat, 6),
        TEXTURE3D => (Shape::Volume, 1),
        _ => return None,
    })
}

/// (z) A texture of the format and dimension of `view` holding zeros, its
/// view written at `at`: what an empty target, or memory not filled yet,
/// reads as (an array reads slice 0 for every slice: an index past the end
/// is clamped). One a side (a block of a compressed format). `None` where
/// there is none (no texture dimension, a format the host has no texture
/// of).
pub(crate) fn zero_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let words = match view {
        View::Shader(_, Some(words)) => *words,
        View::Shader(r, None) if *r != 0 => crate::resource::own_view_words(*r as crate::object::This)?,
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[..10].try_into().ok()?,
        _ => return None,
    };
    let dimension = words[1];
    let (shape, count) = zero_shape(dimension)?;
    let format = crate::resource::pc_format(words[0]);
    let (bytes, block) = crate::resource::element(format)?;
    if format == 0 || crate::resource::DEPTH_FORMATS.iter().any(|&(typed, _)| typed == format) {
        return None;
    }
    let host = crate::host::host()?;
    let made = {
        let zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
        zeros.as_ref().and_then(|z| z.get(&(format, dimension))).cloned()
    };
    let zero = match made {
        Some(z) => z,
        None => {
            let side = block as u32;
            let height = if shape == Shape::Line { 1 } else { side };
            let row = bytes as usize;
            let linear = vec![0u8; row * count as usize];
            // A view of a typeless family's member: the texture of the family.
            let own = crate::resource::family(format);
            let z = cpu_texture(&host.device, shape, side, height, count, own, &linear, row, row)
                .or_else(|| cpu_texture(&host.device, shape, side, height, count, format, &linear, row, row))?;
            let mut zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
            zeros.get_or_insert_with(Default::default).entry((format, dimension)).or_insert(z).clone()
        }
    };
    let srv = tiny_srv(dimension, format, words[2], count);
    // SAFETY: a slot of our heap, a live texture of the view's dimension
    // and of the view format's family.
    unsafe { host.device.CreateShaderResourceView(&zero, Some(&srv), at) };
    Some(zero)
}

/// The view of a tiny copy of `count` slices for a title view of
/// `dimension`, `format` and component `mapping`.
pub(crate) fn tiny_srv(dimension: u32, format: u32, mapping: u32, count: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let (view_dimension, anonymous) = match dimension {
        TEXTURE1D => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        TEXTURE1D_ARRAY => (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: count, ..Default::default() },
            },
        ),
        TEXTURE2D => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        TEXTURE2D_ARRAY => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: count, ..Default::default() },
            },
        ),
        TEXTURE3D => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        TEXTURECUBE => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() } },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: count / 6, ..Default::default() },
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ViewDimension: view_dimension,
        Shader4ComponentMapping: if mapping == 0 { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING } else { mapping },
        Anonymous: anonymous,
    }
}

/// What a texture the CPU writes is ([`cpu_texture`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// 2D, `count` array slices.
    Flat,
    /// 3D, `count` deep.
    Volume,
    /// 1D, `count` array slices (`height` 1).
    Line,
}

/// A one-level texture of `shape` and `count` slices in memory the CPU
/// writes (a custom heap: write-combined pages in the PC's memory), filled
/// with `linear` (`row` bytes a row of elements, `plane` a slice) before
/// this returns: nothing on the card has to run before a shader reads it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_texture(
    device: &ID3D12Device,
    shape: Shape,
    width: u32,
    height: u32,
    count: u32,
    format: u32,
    linear: &[u8],
    row: usize,
    plane: usize,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let (dimension, height) = match shape {
        Shape::Flat => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, height.max(1)),
        Shape::Volume => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, height.max(1)),
        Shape::Line => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: u64::from(width.max(1)),
        Height: height,
        DepthOrArraySize: u16::try_from(count.max(1)).ok()?,
        MipLevels: 1,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = placed(device, &heap, &desc);
    // SAFETY: plain creation; the texture is ours alone until it is
    // returned, written whole by the CPU under its mapping.
    unsafe {
        if made.is_none() {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
                .ok()?;
        }
        let made = made?;
        let none = D3D12_RANGE { Begin: 0, End: 0 };
        // A 3D texture is one subresource, its depth slices `plane` apart.
        let (subresources, each) = if shape == Shape::Volume { (1, plane * count as usize) } else { (count, plane) };
        for s in 0..subresources {
            let bytes = linear.get(s as usize * each..(s as usize + 1) * each)?;
            made.Map(s, Some(&none), None).ok()?;
            let written = made.WriteToSubresource(s, None, bytes.as_ptr().cast(), row as u32, plane as u32);
            made.Unmap(s, None);
            written.ok()?;
        }
        Some(made)
    }
}

/// Bytes of one heap tiny copies are placed in, one after the other
/// ([`placed`]).
const HEAP_BYTES: u64 = 4 << 20;

/// The heap tiny copies are placed in now, and the bytes of it taken.
static HEAP: Mutex<Option<(ID3D12Heap, u64)>> = Mutex::new(None);

/// A tiny copy placed at 4 KiB in a heap of CPU-written memory (a committed
/// texture takes 64 KiB and some hundred microseconds to make). Memory is
/// never placed twice: a full heap is let go, and goes when the last
/// texture placed in it does (each holds it). `None`: not so (too big for
/// the small alignment, or refused); made committed instead.
fn placed(device: &ID3D12Device, heap: &D3D12_HEAP_PROPERTIES, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let mut desc = *desc;
    desc.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries and creation.
    unsafe {
        let info = device.GetResourceAllocationInfo(0, &[desc]);
        if info.Alignment != desc.Alignment || info.SizeInBytes > 64 << 10 {
            return None;
        }
        let size = info.SizeInBytes.next_multiple_of(desc.Alignment);
        let mut held = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_none_or(|(_, used)| used + size > HEAP_BYTES) {
            let mut made: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: HEAP_BYTES,
                        Properties: *heap,
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
                    },
                    &mut made,
                )
                .ok()?;
            *held = Some((made?, 0));
        }
        let (h, used) = held.as_ref()?;
        let (h, at): (ID3D12Heap, u64) = (h.clone(), *used);
        let mut made: Option<ID3D12Resource> = None;
        device.CreatePlacedResource(&h, at, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made).ok()?;
        if let Some((_, used)) = held.as_mut() {
            *used += size;
        }
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_one_and_two_only() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 2 ")), 2);
        assert_eq!(parse_mode(Some("yes")), 0);
    }

    fn facts(ready: bool, upload: bool, before: Before) -> Facts {
        Facts { ready, upload, before }
    }

    /// Off: as before (kept where `VICTORY_KEEP_SHOWN` keeps, else neutral),
    /// and no tiny copy is asked for.
    #[test]
    fn off_nothing_changes() {
        let never = || -> bool { panic!("no tiny or zero copy while off") };
        assert_eq!(decide(0, facts(true, false, Before::Nothing), never, never), Way::Ready);
        assert_eq!(decide(0, facts(false, false, Before::Nothing), never, never), Way::Neutral);
        assert_eq!(decide(0, facts(false, false, Before::Other { kept: true }), never, never), Way::Kept);
        assert_eq!(decide(0, facts(false, false, Before::Other { kept: false }), never, never), Way::Neutral);
        assert_eq!(decide(0, facts(false, false, Before::Same), never, never), Way::Kept);
    }

    /// On, in the order (a), (b), (c); neutral only where none is possible.
    #[test]
    fn on_upload_then_tiny_then_kept() {
        for mode in [1, 2] {
            let never = || -> bool { panic!("no tiny copy needed") };
            assert_eq!(decide(mode, facts(true, true, Before::Nothing), never, never), Way::Ready);
            assert_eq!(decide(mode, facts(false, true, Before::Nothing), never, never), Way::Upload);
            assert_eq!(decide(mode, facts(false, true, Before::Other { kept: false }), never, never), Way::Upload);
            // Another view of the very texture beats both.
            assert_eq!(decide(mode, facts(false, true, Before::Same), never, never), Way::Kept);
            assert_eq!(decide(mode, facts(false, false, Before::Nothing), || true, never), Way::Tiny);
            assert_eq!(decide(mode, facts(false, false, Before::Nothing), || false, || false), Way::Neutral);
            assert_eq!(decide(mode, facts(false, false, Before::Nothing), || false, || true), Way::Zero);
            assert_eq!(decide(mode, facts(false, false, Before::Other { kept: false }), || true, never), Way::Tiny);
            assert_eq!(decide(mode, facts(false, false, Before::Other { kept: false }), || false, never), Way::Kept);
        }
        // A texture `VICTORY_KEEP_SHOWN` keeps: kept at 1, the right one's
        // tiny copy at 2 (kept if there is none).
        assert_eq!(decide(1, facts(false, false, Before::Other { kept: true }), || panic!(), || panic!()), Way::Kept);
        assert_eq!(decide(2, facts(false, false, Before::Other { kept: true }), || true, || panic!()), Way::Tiny);
        assert_eq!(decide(2, facts(false, false, Before::Other { kept: true }), || false, || panic!()), Way::Kept);
    }

    /// Neutral is the answer only for a slot that showed nothing it could
    /// keep, whose tiny copy cannot be made, and no draw uploads ahead.
    #[test]
    fn neutral_only_when_nothing_else() {
        for mode in [1, 2] {
            for ready in [false, true] {
                for upload in [false, true] {
                    for before in [Before::Nothing, Before::Same, Before::Other { kept: false }, Before::Other { kept: true }] {
                        for tiny in [false, true] {
                            let way = decide(mode, facts(ready, upload, before), || tiny, || false);
                            let neutral = !ready && !upload && before == Before::Nothing && !tiny;
                            assert_eq!(way == Way::Neutral, neutral, "{mode} {ready} {upload} {before:?} {tiny}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_tiny_level_is_at_most_sixteen_a_side() {
        assert_eq!(tiny_level(1024, 1024, 11), 6);
        assert_eq!(tiny_level(1024, 512, 11), 6);
        assert_eq!(tiny_level(16, 16, 5), 0);
        assert_eq!(tiny_level(2048, 64, 12), 7);
        // A chain cut short: its last level.
        assert_eq!(tiny_level(1024, 1024, 3), 2);
        assert_eq!(tiny_level(1, 1, 0), 0);
    }

    #[test]
    fn tiny_slices_by_dimension() {
        assert_eq!(tiny_slices(TEXTURE2D, 3, 7, 1), Ok((0, 1)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 2, 3, 8), Ok((2, 3)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 0, u32::MAX, 4), Ok((0, 4)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 0, 64, 64), Ok((0, 64)));
        assert_eq!(tiny_slices(TEXTURE2D_ARRAY, 0, 300, 300), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(TEXTURECUBE, 0, 0, 6), Ok((0, 6)));
        assert_eq!(tiny_slices(TEXTURECUBE, 0, 0, 1), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(TEXTURECUBE_ARRAY, 6, 2, 18), Ok((6, 12)));
        assert_eq!(tiny_slices(TEXTURECUBE_ARRAY, 0, 4, 24), Ok((0, 24)));
        assert_eq!(tiny_slices(TEXTURECUBE_ARRAY, 0, 2, 9), Err(NoTiny::Slices));
        assert_eq!(tiny_slices(8, 0, 1, 1), Err(NoTiny::Dimension));
    }

    /// A 3D texture's tiny level is at most sixteen deep too.
    #[test]
    fn the_tiny_level_of_a_volume() {
        assert_eq!(tiny_level_of(64, 64, 64, 7), 2);
        assert_eq!(tiny_level_of(16, 16, 128, 8), 3);
        assert_eq!(tiny_level_of(16, 16, 1, 5), 0);
    }

    /// Only a view of a texture the title fills is a texture slot; the
    /// title's null views, structures, multisampled views and targets are
    /// counted apart.
    #[test]
    fn what_a_view_the_host_could_not_make_is() {
        // (null, dimension, fills)
        assert_eq!(class_of(false, Some(TEXTURE2D), true), Class::Texture);
        assert_eq!(class_of(false, Some(TEXTURECUBE_ARRAY), true), Class::Texture);
        assert_eq!(class_of(false, Some(TEXTURE3D), true), Class::Texture);
        assert_eq!(class_of(false, None, true), Class::Texture);
        // The title's null view, of any dimension.
        assert_eq!(class_of(true, Some(TEXTURE2D), false), Class::Null);
        assert_eq!(class_of(true, Some(TEXTURECUBE), false), Class::Null);
        assert_eq!(class_of(true, None, false), Class::Null);
        // A ray-tracing structure's view has no resource either.
        assert_eq!(class_of(true, Some(STRUCTURE), false), Class::Structure);
        assert_eq!(class_of(false, Some(STRUCTURE), false), Class::Structure);
        // No texture dimension.
        assert_eq!(class_of(false, Some(BUFFER), true), Class::Null);
        assert_eq!(class_of(false, Some(UNKNOWN), true), Class::Null);
        assert_eq!(class_of(false, Some(12), true), Class::Null);
        assert_eq!(class_of(false, Some(TEXTURE2DMS), false), Class::Multisampled);
        assert_eq!(class_of(false, Some(TEXTURE2DMS_ARRAY), true), Class::Multisampled);
        // A target, depth or unordered access texture.
        assert_eq!(class_of(false, Some(TEXTURE2D), false), Class::Target);
        assert_eq!(class_of(false, None, false), Class::Target);
    }

    /// Zero copies: one of the view's dimension (a cube's six faces), none
    /// where there is no texture dimension or samples.
    #[test]
    fn zero_copies_by_dimension() {
        assert_eq!(zero_shape(TEXTURE1D), Some((Shape::Line, 1)));
        assert_eq!(zero_shape(TEXTURE1D_ARRAY), Some((Shape::Line, 1)));
        assert_eq!(zero_shape(TEXTURE2D), Some((Shape::Flat, 1)));
        assert_eq!(zero_shape(TEXTURE2D_ARRAY), Some((Shape::Flat, 1)));
        assert_eq!(zero_shape(TEXTURECUBE), Some((Shape::Flat, 6)));
        assert_eq!(zero_shape(TEXTURECUBE_ARRAY), Some((Shape::Flat, 6)));
        assert_eq!(zero_shape(TEXTURE3D), Some((Shape::Volume, 1)));
        for none in [UNKNOWN, BUFFER, TEXTURE2DMS, TEXTURE2DMS_ARRAY, STRUCTURE] {
            assert_eq!(zero_shape(none), None, "{none}");
        }
    }

    /// A slot's stand-in word: what it holds and how, for the next look.
    #[test]
    fn a_stand_in_is_known_again_by_what_the_slot_holds() {
        let raw = 0x1ef8_2839_a000usize;
        for way in [Way::Tiny, Way::Kept, Way::Zero, Way::Null, Way::Neutral] {
            let word = stand_word(raw, way);
            assert_eq!(stand_way(word, raw), Some(way));
            assert_eq!(stand_way(word, raw + 8), None);
        }
        // A null view holds nothing.
        assert_eq!(stand_way(stand_word(0, Way::Null), 0), Some(Way::Null));
        assert_eq!(stand_way(0, 0), None);
        // Made again where the right texture may come in; kept stays.
        assert!(again(Way::Tiny) && again(Way::Zero) && again(Way::Neutral));
        assert!(!again(Way::Kept));
    }

    /// The line's first words.
    #[test]
    fn the_verdict() {
        assert_eq!(verdict(0, 0), "CLEAN");
        assert!(verdict(3, 0).starts_with("3 slots showed the stand-in where a draw read them"));
        assert!(verdict(3, 9).starts_with("3 slots"));
        assert!(verdict(0, 9).starts_with("UNCHECKED: 9 title slots"));
    }

    /// [`gather`] reads what [`victory_formats::texture::Layout::detile`]
    /// does, of layouts detile reads whole: an array, an XOR mode (each
    /// console), a 3D texture.
    #[test]
    fn gather_reads_what_detile_does() {
        use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};
        let cases = [
            (Dimension::Tex2d, 256, 128, 12, 9, 4, Swizzle::SW_64KB_S, None),
            (Dimension::Tex2d, 64, 64, 1, 7, 8, Swizzle::SW_4KB_S, None),
            (Dimension::Tex2d, 256, 256, 1, 9, 4, Swizzle::SW_64KB_D_X, Some(PipeConfig::Pipes8Packers4)),
            (Dimension::Tex2d, 256, 256, 3, 9, 4, Swizzle::SW_64KB_D_X, Some(PipeConfig::Pipes32Packers8)),
            (Dimension::Tex3d, 64, 64, 32, 7, 4, Swizzle::SW_64KB_S, None),
        ];
        for (dimension, width, height, depth, mips, bytes, swizzle, xor) in cases {
            let desc = Desc { dimension, width, height, depth, mips, element_bytes: bytes, block: 1, samples: 1, swizzle };
            let mut layout = Layout::new(&desc).unwrap();
            if let Some(config) = xor {
                layout.configure_xor(config);
            }
            assert!(layout.addressable(), "{desc:?}");
            let tiled: Vec<u8> = (0..layout.size).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
            let volume = dimension == Dimension::Tex3d;
            let level = tiny_level_of(width, height, if volume { depth } else { 1 }, mips);
            let m = layout.mips[level as usize];
            let (first, count) = if volume { (0, m.depth) } else { (depth.min(2) - 1, depth.min(2)) };
            let row = m.width as usize * bytes as usize;
            let plane = row * m.height as usize;
            let mut want = vec![0u8; plane * count as usize];
            if volume {
                layout.detile(&tiled, level, 0, &mut want, row, plane).unwrap();
            } else {
                for s in 0..count {
                    let out = &mut want[s as usize * plane..(s as usize + 1) * plane];
                    layout.detile(&tiled, level, first + s, out, row, plane).unwrap();
                }
            }
            let mut asked = 0;
            let got = gather(&layout, level, first, count, |at, out| {
                asked += out.len();
                out.copy_from_slice(&tiled[at as usize..at as usize + out.len()]);
                true
            })
            .unwrap();
            assert_eq!(got, want, "{desc:?} level {level}");
            // Only the spans its elements lie in.
            assert!(asked as u64 <= MOST_GATHER, "{desc:?}: {asked}");
            // Memory that cannot be read: unmapped.
            assert_eq!(gather(&layout, level, first, count, |_, _| false), Err(NoTiny::Unmapped));
        }
    }

    /// On the card `VICTORY_ADAPTER` names (never the RTX 5070): a texture
    /// in CPU-written memory holds its bytes as soon as it is made, without
    /// anything run on the card, and a copy on the card reads them back.
    /// Also says what one costs to make.
    #[test]
    fn a_cpu_written_texture_reads_back_its_bytes() {
        use crate::host::transition;
        let Some(host) = crate::pagebuf::test_card() else {
            return;
        };
        let device = &host.device;
        // A 4x4 BC1 block and an 8x8 RGBA8 texture of 2 slices.
        let block: Vec<u8> = (0..8u8).map(|b| b.wrapping_mul(37).wrapping_add(1)).collect();
        let rgba: Vec<u8> = (0..8 * 8 * 4 * 2).map(|i| (i * 7 + 3) as u8).collect();
        let began = std::time::Instant::now();
        let n = 200;
        for _ in 0..n {
            let t = cpu_texture(device, Shape::Flat, 4, 4, 1, DXGI_FORMAT_BC1_UNORM.0 as u32, &block, 8, 8);
            assert!(t.is_some(), "a BC1 texture in CPU-written memory");
        }
        eprintln!("a 4x4 BC1 texture in CPU-written memory, made and written: {:.1} us each", began.elapsed().as_secs_f64() * 1e6 / n as f64);
        for (width, count, format, bytes, row, plane) in [
            (4u32, 1u32, DXGI_FORMAT_BC1_UNORM, &block, 8usize, 8usize),
            (8, 2, DXGI_FORMAT_R8G8B8A8_UNORM, &rgba, 32, 256),
        ] {
            let t = cpu_texture(device, Shape::Flat, width, width, count, format.0 as u32, bytes, row, plane).expect("made");
            // The bytes back through a copy on the card.
            let back = host.read_back_buffer(64 * 1024).expect("read-back memory");
            let list = host.new_list().expect("a list");
            let rows = if format == DXGI_FORMAT_BC1_UNORM { width / 4 } else { width };
            // SAFETY: an open list, live resources.
            unsafe {
                list.list.ResourceBarrier(&[transition(&t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                for s in 0..count {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&back),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: u64::from(s) * 4096,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: width, Depth: 1, RowPitch: 256 },
                            },
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&t),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s },
                    };
                    list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.list.ResourceBarrier(&[transition(&t, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                list.list.Close().expect("close");
            }
            host.execute_sync_internal(&list);
            // SAFETY: a plain query.
            unsafe { device.GetDeviceRemovedReason().expect("the device is there") };
            // SAFETY: the read-back buffer's mapping; its list has run.
            unsafe {
                let mut mapped = std::ptr::null_mut();
                back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 64 * 1024 }), Some(&mut mapped)).expect("map");
                let got = std::slice::from_raw_parts(mapped.cast::<u8>(), 64 * 1024);
                for s in 0..count as usize {
                    for r in 0..rows as usize {
                        let want = &bytes[s * plane + r * row..s * plane + (r + 1) * row];
                        let at = s * 4096 + r * 256;
                        assert_eq!(&got[at..at + row], want, "format {} slice {s} row {r}", format.0);
                    }
                }
                back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
        }
    }

    /// On the card `VICTORY_ADAPTER` names: the other shapes a stand-in
    /// takes (a 3D tiny copy, 1D and typeless zero copies) are made, and a
    /// view of each written.
    #[test]
    fn volumes_lines_and_zero_copies_are_made() {
        let Some(host) = crate::pagebuf::test_card() else {
            return;
        };
        let device = &host.device;
        let rgba = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
        let volume: Vec<u8> = (0..4 * 4 * 4 * 4).map(|i| i as u8).collect();
        let t = cpu_texture(device, Shape::Volume, 4, 4, 4, rgba, &volume, 16, 64).expect("a 3D texture");
        // SAFETY: a plain query.
        assert_eq!(unsafe { t.GetDesc() }.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE3D);
        let line = cpu_texture(device, Shape::Line, 1, 1, 1, rgba, &[0; 4], 4, 4).expect("a 1D texture");
        // SAFETY: a plain query.
        assert_eq!(unsafe { line.GetDesc() }.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE1D);
        // A typeless family's texture, as zero copies are made.
        let typeless = crate::resource::family(rgba);
        let z = cpu_texture(device, Shape::Flat, 1, 1, 6, typeless, &[0; 24], 4, 4).expect("a typeless texture of six slices");
        // SAFETY: plain creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 3,
                ..Default::default()
            })
        }
        .expect("a heap");
        // SAFETY: slots of a live heap, live textures of the views' kinds.
        unsafe {
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            device.CreateShaderResourceView(&t, Some(&tiny_srv(TEXTURE3D, rgba, 0, 4)), at);
            let at1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + step };
            device.CreateShaderResourceView(&line, Some(&tiny_srv(TEXTURE1D, rgba, 0, 1)), at1);
            let at2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + 2 * step };
            device.CreateShaderResourceView(&z, Some(&tiny_srv(TEXTURECUBE, rgba, 0, 6)), at2);
            device.GetDeviceRemovedReason().expect("the device is there");
        }
    }
}
