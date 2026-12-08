//! Tiny buffers in the card's memory cut from shared ones
//! (`VICTORY_PACK_SMALL=1`; off by default).
//!
//! A committed buffer takes whole 64 KiB blocks of the card
//! (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`), whatever its width. The
//! "before" hashes of a title buffer's copy on the card (`crate::shadow`'s
//! `Card::before`: 16 bytes per 64 KiB piece of the copy, 48 bytes for a copy
//! of 64 KiB) were each a buffer of their own: some 3,200 of them held about
//! 200 MB of the card for a few hundred KB of hashes (card ledger,
//! "before-twin", RTX 5070, Series X downtown). With the switch such a
//! buffer is a slot of a [`CHUNK`] buffer of a [`CardPack`] instead: a power
//! of two from [`LEAST`] to [`MOST`] bytes at a multiple of its own size.
//!
//! What makes sharing one resource safe here:
//!
//! - **States.** Every slot of a pack is used the one way the pack is for.
//!   The hashes' pack ([`BEFORE`]) is reached by shaders only, through root
//!   unordered-access views by address (`SetComputeRootUnorderedAccessView`
//!   with the slot's GPU address): no barrier of ours ever moves a chunk
//!   between states. A chunk is made in the common state and promoted to
//!   unordered access by its first use in each list, as every buffer is, and
//!   decays back to common at the end of each `ExecuteCommandLists`; two
//!   lists that use two slots of one chunk agree on its state. The only
//!   barriers that name a chunk are unordered-access barriers (the compare's
//!   `scoped_uav_barriers`, which name each resource once): over a chunk they
//!   wait for every slot's writes, more than the one slot needed, never less.
//! - **Bytes.** Slots never overlap ([`Slab`]); a shader reaches only the
//!   hashes of the copy's pieces, `piece * 16` from the slot's address, and a
//!   slot has room for all of them (`card_hash_bytes`). A slot given back
//!   holds its last owner's hashes: the next owner hashes the whole copy into
//!   it first (the copy's first send, `Host::card_take`'s `whole`) before any
//!   compare reads it, as a new buffer's zeros were never read either.
//! - **In flight.** A slot goes back to its pack only through
//!   `crate::host::retire`: once every submission begun when its owner let it
//!   go has finished, plus the host's usual lag (`bury_lag`). Its owner lets
//!   it go when the copy itself goes, which every plan that names the copy
//!   keeps alive until its lists have run (`CardPlan::_synced`, its ranges).
//!   So a slot is cut again no sooner than a buffer of its own would have
//!   been released before. Chunks stay while the process runs: each holds
//!   up to 16,384 slots and a few are all the hashes take.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The smallest slot: a root view's address must be a multiple of 4; 256
/// also keeps every hash (16 bytes) and every slot in its own lines.
pub(crate) const LEAST: u64 = 256;
/// The largest slot: what is wider takes a buffer of its own, as before (it
/// wastes less than half of what it takes then).
pub(crate) const MOST: u64 = 32 << 10;
/// Slot sizes: [`LEAST`] times a power of two up to [`MOST`].
const CLASSES: usize = (MOST / LEAST).trailing_zeros() as usize + 1;
/// The bytes of one chunk slots are cut from.
pub(crate) const CHUNK: u64 = 4 << 20;

/// Whether tiny card buffers are cut from shared ones (`VICTORY_PACK_SMALL=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PACK_SMALL").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                chunk_mb = CHUNK >> 20,
                least = LEAST,
                most = MOST,
                "tiny card buffers (the hashes of title buffers' copies) are slots of shared buffers (VICTORY_PACK_SMALL=1)"
            );
        }
        on
    })
}

/// The class of a slot of `bytes`; `None` for none (0 bytes, or more than
/// [`MOST`]).
pub(crate) fn class_of(bytes: u64) -> Option<usize> {
    if bytes == 0 || bytes > MOST {
        return None;
    }
    Some((bytes.max(LEAST).next_power_of_two() / LEAST).trailing_zeros() as usize)
}

/// The bytes of a slot of class `class`.
pub(crate) const fn class_bytes(class: usize) -> u64 {
    LEAST << class
}

/// Where slots lie in chunks: the bookkeeping alone, no memory. A slot is
/// at a multiple of its own size; a class's slots given back are cut again
/// first, the newest first; else the newest chunk is cut further, else a
/// chunk is wanted ([`Slab::grow`]).
#[derive(Default)]
pub(crate) struct Slab {
    /// Chunks there are.
    chunks: u32,
    /// Where the newest chunk is cut next.
    bump: u64,
    /// Slots given back, by class: (chunk, offset).
    free: [Vec<(u32, u64)>; CLASSES],
}

impl Slab {
    /// A slot of class `class`: (chunk, offset). `None`: a chunk is wanted.
    pub(crate) fn take(&mut self, class: usize) -> Option<(u32, u64)> {
        if let Some(slot) = self.free[class].pop() {
            return Some(slot);
        }
        if self.chunks == 0 {
            return None;
        }
        let size = class_bytes(class);
        let at = self.bump.next_multiple_of(size);
        if at + size > CHUNK {
            return None;
        }
        // The bytes skipped to reach the class's multiple are not lost: they
        // are slots of the smaller classes that fit there, at their own multiples.
        self.free_gap(self.bump, at);
        self.bump = at + size;
        Some((self.chunks - 1, at))
    }

    /// `[from, to)` of the newest chunk, whose ends are multiples of
    /// [`LEAST`], as free slots of the largest classes that fit.
    fn free_gap(&mut self, mut from: u64, to: u64) {
        while from < to {
            let mut class = CLASSES - 1;
            while class > 0 && (!from.is_multiple_of(class_bytes(class)) || from + class_bytes(class) > to) {
                class -= 1;
            }
            self.free[class].push((self.chunks - 1, from));
            from += class_bytes(class);
        }
    }

    /// A new chunk is there: the next slots are cut from it. Its number.
    pub(crate) fn grow(&mut self) -> u32 {
        // What was left of the last one: free slots too.
        if self.chunks > 0 {
            let end = CHUNK;
            self.free_gap(self.bump, end);
        }
        self.chunks += 1;
        self.bump = 0;
        self.chunks - 1
    }

    /// A slot taken before is free again.
    pub(crate) fn give(&mut self, class: usize, slot: (u32, u64)) {
        self.free[class].push(slot);
    }

    #[cfg(test)]
    fn chunks(&self) -> u32 {
        self.chunks
    }
}

/// A pack's figures: slots live, the bytes their owners asked for, the
/// bytes of those slots, chunks and their bytes.
#[derive(Default)]
struct Figures {
    slots: AtomicU64,
    asked: AtomicU64,
    taken: AtomicU64,
    chunks: AtomicU64,
}

/// Buffers in the card's memory that slots of one use are cut from.
#[cfg(windows)]
pub(crate) struct CardPack {
    name: &'static str,
    kind: crate::cardledger::Kind,
    inner: Mutex<Inner>,
    figures: Figures,
}

#[cfg(windows)]
struct Inner {
    slab: Slab,
    /// Each chunk and its GPU address.
    chunks: Vec<(ID3D12Resource, u64)>,
}

/// The hashes of title buffers' copies on the card (`crate::shadow`'s
/// `Card::before`): used only as unordered-access root views.
#[cfg(windows)]
pub(crate) static BEFORE: CardPack = CardPack::new("before-twin", crate::cardledger::Kind::BeforeTwin);

#[cfg(windows)]
impl CardPack {
    const fn new(name: &'static str, kind: crate::cardledger::Kind) -> CardPack {
        CardPack {
            name,
            kind,
            inner: Mutex::new(Inner { slab: Slab { chunks: 0, bump: 0, free: [const { Vec::new() }; CLASSES] }, chunks: Vec::new() }),
            figures: Figures { slots: AtomicU64::new(0), asked: AtomicU64::new(0), taken: AtomicU64::new(0), chunks: AtomicU64::new(0) },
        }
    }

    /// A slot of at least `bytes` (at most [`MOST`]) in the common state,
    /// for unordered access only; `None` if it is wider or no chunk could be
    /// made. A new chunk is made on this thread, with the pack's lock held:
    /// once per 16,384 slots of the smallest class.
    pub(crate) fn take(&'static self, host: &crate::host::Host, bytes: u64) -> Option<Slot> {
        let class = class_of(bytes)?;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (chunk, offset) = match inner.slab.take(class) {
            Some(slot) => slot,
            None => {
                let made = host.uav_buffer_now(CHUNK)?;
                crate::host::name(&made, || format!("{} slots (a chunk of {} MiB)", self.name, CHUNK >> 20));
                crate::cardledger::retag(&made, self.kind);
                // Asked for by no one: its slots say what is asked ([`Slot`]).
                crate::cardledger::asked(&made, 0);
                // SAFETY: a live buffer.
                let gpu = unsafe { made.GetGPUVirtualAddress() };
                inner.chunks.push((made, gpu));
                let n = inner.slab.grow();
                debug_assert_eq!(n as usize, inner.chunks.len() - 1);
                self.figures.chunks.fetch_add(1, Relaxed);
                inner.slab.take(class)?
            }
        };
        let (resource, base) = inner.chunks[chunk as usize].clone();
        drop(inner);
        let taken = class_bytes(class);
        self.figures.slots.fetch_add(1, Relaxed);
        self.figures.asked.fetch_add(bytes, Relaxed);
        self.figures.taken.fetch_add(taken, Relaxed);
        crate::cardledger::asked_by(self.kind, bytes, 0);
        Some(Slot { resource, gpu: base + offset, chunk, offset, class: class as u8, asked: bytes, pack: self })
    }

    /// The pack's line for the card ledger: slots, bytes asked, of slots
    /// and of chunks.
    fn line(&self) -> Option<String> {
        let chunks = self.figures.chunks.load(Relaxed);
        (chunks > 0).then(|| {
            format!(
                "card ledger packed {}: {} slots, {} KB asked in {} KB of slots, in {} chunks of {} MiB ({} MB on the card)",
                self.name,
                self.figures.slots.load(Relaxed),
                self.figures.asked.load(Relaxed).div_ceil(1024),
                self.figures.taken.load(Relaxed).div_ceil(1024),
                chunks,
                CHUNK >> 20,
                (chunks * CHUNK) >> 20
            )
        })
    }
}

/// The packs' lines for the card ledger's report.
#[cfg(windows)]
pub(crate) fn lines() -> Vec<String> {
    [&BEFORE].into_iter().filter_map(|p| p.line()).collect()
}

/// A slot of a [`CardPack`]: the chunk it lies in, and its GPU address. It
/// goes back to its pack behind the submissions running when it is dropped
/// (`crate::host::retire`).
#[cfg(windows)]
pub(crate) struct Slot {
    resource: ID3D12Resource,
    gpu: u64,
    chunk: u32,
    offset: u64,
    class: u8,
    asked: u64,
    pack: &'static CardPack,
}

#[cfg(windows)]
impl Slot {
    /// The chunk: for barriers (unordered access only) and lifetime.
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// The slot's GPU address.
    pub(crate) fn gpu(&self) -> u64 {
        self.gpu
    }

    /// The bytes the slot takes in its chunk.
    pub(crate) fn bytes(&self) -> u64 {
        class_bytes(usize::from(self.class))
    }
}

#[cfg(windows)]
impl Drop for Slot {
    fn drop(&mut self) {
        crate::host::retire(Freed { pack: self.pack, chunk: self.chunk, offset: self.offset, class: self.class, asked: self.asked });
    }
}

/// A slot let go, which goes back to its pack when dropped: by
/// `crate::host::retire`, once nothing running can name it.
#[cfg(windows)]
struct Freed {
    pack: &'static CardPack,
    chunk: u32,
    offset: u64,
    class: u8,
    asked: u64,
}

#[cfg(windows)]
impl Drop for Freed {
    fn drop(&mut self) {
        let pack = self.pack;
        pack.inner.lock().unwrap_or_else(|e| e.into_inner()).slab.give(usize::from(self.class), (self.chunk, self.offset));
        let f = &pack.figures;
        let take = |a: &AtomicU64, n: u64| {
            let _ = a.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(n)));
        };
        take(&f.slots, 1);
        take(&f.asked, self.asked);
        take(&f.taken, class_bytes(usize::from(self.class)));
        crate::cardledger::asked_by(pack.kind, 0, self.asked);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_powers_of_two_from_the_least_to_the_most() {
        assert_eq!(CLASSES, 8);
        assert_eq!(class_of(0), None);
        assert_eq!(class_of(1), Some(0));
        assert_eq!(class_of(48), Some(0));
        assert_eq!(class_of(256), Some(0));
        assert_eq!(class_of(257), Some(1));
        assert_eq!(class_of(MOST), Some(CLASSES - 1));
        assert_eq!(class_of(MOST + 1), None);
        for c in 0..CLASSES {
            assert_eq!(class_of(class_bytes(c)), Some(c));
        }
        // The hashes of copies: 16 bytes a 64 KiB piece, two more.
        let hashes = |size: u64| (size / 65536 + 2) * 16;
        assert_eq!(class_of(hashes(64 << 10)), Some(0));
        assert_eq!(class_of(hashes(1 << 20)), Some(1));
        // A copy of 120 MiB still fits the largest slot; one of 128 MiB does not.
        assert!(class_of(hashes(120 << 20)).is_some());
        assert!(class_of(hashes(128 << 20)).is_none());
    }

    /// Slots of every class, taken and given back at random, never overlap,
    /// lie at multiples of their size inside a chunk, and a chunk is wanted
    /// only when none has room.
    #[test]
    fn slots_never_overlap_and_lie_aligned_in_their_chunks() {
        let mut slab = Slab::default();
        assert_eq!(slab.take(0), None, "no chunk yet");
        let mut live: Vec<(usize, (u32, u64))> = Vec::new();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20_000 {
            let r = next();
            if r % 3 == 0 && !live.is_empty() {
                let i = (next() as usize) % live.len();
                let (c, s) = live.swap_remove(i);
                slab.give(c, s);
                continue;
            }
            // Mostly the smallest, as the hashes of small copies are.
            let class = if r % 8 < 6 { 0 } else { (next() as usize) % CLASSES };
            let slot = match slab.take(class) {
                Some(s) => s,
                None => {
                    slab.grow();
                    slab.take(class).expect("a new chunk has room")
                }
            };
            let size = class_bytes(class);
            assert!(slot.1.is_multiple_of(size) && slot.1 + size <= CHUNK, "{slot:?} of {size}");
            for &(c, o) in &live {
                if o.0 == slot.0 {
                    let other = class_bytes(c);
                    assert!(o.1 + other <= slot.1 || slot.1 + size <= o.1, "{slot:?}+{size} overlaps {o:?}+{other}");
                }
            }
            live.push((class, slot));
        }
        // Far fewer chunks than a buffer each: every live slot fits in what is there.
        let bytes: u64 = live.iter().map(|&(c, _)| class_bytes(c)).sum();
        assert!(u64::from(slab.chunks()) * CHUNK >= bytes);
        assert!(u64::from(slab.chunks()) <= bytes / CHUNK + 4, "{} chunks for {bytes} bytes", slab.chunks());
    }

    /// 3,200 hashes of 48 bytes (the run's before-twins): 200 MB as buffers
    /// of their own, one chunk of 4 MiB as slots.
    #[test]
    fn the_hashes_of_a_downtown_run_fit_one_chunk() {
        let mut slab = Slab::default();
        slab.grow();
        let class = class_of(48).unwrap();
        for _ in 0..3200 {
            assert!(slab.take(class).is_some());
        }
        assert_eq!(slab.chunks(), 1);
    }

    #[test]
    fn a_gap_skipped_for_a_larger_slot_is_cut_into_smaller_ones() {
        let mut slab = Slab::default();
        slab.grow();
        assert_eq!(slab.take(0), Some((0, 0)));
        // The next 1 KiB slot lies at 1 KiB; 256..1024 become two free slots.
        assert_eq!(slab.take(2), Some((0, 1024)));
        let mut small = vec![slab.take(0).unwrap(), slab.take(1).unwrap()];
        small.sort_unstable();
        assert_eq!(small, vec![(0, 256), (0, 512)]);
        assert_eq!(slab.take(0), Some((0, 2048)));
    }
}
