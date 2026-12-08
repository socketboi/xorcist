//! `VICTORY_TEX_PARK=2` (off by default; `=1` is the park without moves,
//! `crate::pool::park_on`): host copies of title textures move between the
//! card and the PC's memory whole, never shrunk, to keep the card's use
//! (DXGI's figure) at or under `VICTORY_TEX_PARK_CARD_MB` (9600).
//!
//! Over it, the copies on the card that are used least are re-made in the
//! PC's memory ("parked"): first those no slot shows, then those whose slots
//! no draw showed and no shader marked since [`IDLE_MS`] (`crate::descriptor`
//! `slot_use`; the marks need `VICTORY_SAMPLED_MARKS=1`), then those whose
//! use is not known; never one used lately. Among each, the ones in the
//! emptiest card block first, so that blocks empty and go
//! (`crate::pool::reclaim`), and the longest unused first.
//!
//! Under it by a band, parked copies used lately (a slot shown or marked, a
//! list asked for the copy) are re-made on the card, the latest used first,
//! while the card has a hole that fits them or may grow a block.
//!
//! A move is as `super::grow_small` grows a texture: the copy is taken out
//! (kept in `super::REPLACED` for the threads about to record its use, then
//! retired behind the running submissions), and its slots are due at the
//! next texture pass, which makes the copy where [`super::Hosted::park`]
//! says and uploads it whole from title memory. The slots hold the old copy
//! and go on showing it until that upload has run: whole before, whole
//! after, never a smaller level, the neutral texture or another texture.
//!
//! What may move: a texture the title fills (never a target, depth or one
//! shaders write), not one the host GPU wrote, not placed where a target
//! is, whose copy no list holds now (`Arc` count 1), not tiled, not an
//! aliased target, cut from a pool block.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{REPLACED, Resource, TARGETS_AT, This, fills, table_part, textures};

/// Not used for this long (and [`IDLE_FRAMES`] frames): idle.
const IDLE_MS: u64 = 5_000;
const IDLE_FRAMES: u64 = 30;
/// Used in the last this long: wanted on the card.
const RECENT_MS: u64 = 1_000;
/// The least time between two looks.
const EVERY_MS: u64 = 1_000;
/// Bytes moved at one look at most, each way.
const MOVE_MOST: u64 = 256 << 20;
/// Promotion stops this far under the target, so that the card does not
/// move the same copies back and forth.
const BAND: u64 = 384 << 20;
/// A copy moved is not moved back for this long.
const PROTECT_MS: u64 = 30_000;
/// Bytes parked this recently count as on their way off the card: the card's
/// use (DXGI's figure) falls only when a block empties, so without this every
/// look parked the same excess again (run p2-park2: 60,106 copies, 5.2 GB,
/// in 600 frames).
const PENDING_MS: u64 = 15_000;
/// Copies smaller than this are not moved for room: a move costs an upload.
const LEAST: u64 = 64 << 10;
/// Textures looked at under one hold of the table's lock.
const PART: usize = 4096;

/// Whether copies move (`VICTORY_TEX_PARK=2`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::pool::park_on() && std::env::var("VICTORY_TEX_PARK").is_ok_and(|v| v.trim() == "2");
        if on {
            tracing::info!(
                "texture park moves (VICTORY_TEX_PARK=2): over the card's target the copies used least go to the PC's memory whole \
                 (no slot first, then idle, then use not known; emptiest block first), under it less {} MB the parked ones used \
                 lately come back whole; {} MB a look at most each way",
                BAND >> 20,
                MOVE_MOST >> 20
            );
        }
        on
    })
}

/// Since the start: copies parked and their bytes, promoted and their
/// bytes, looks, promotions whose new copy was parked again (no card room
/// after all).
pub(crate) static MOVES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const PARKED_N: usize = 0;
pub(crate) const PARKED_BYTES: usize = 1;
pub(crate) const PROMOTED_N: usize = 2;
pub(crate) const PROMOTED_BYTES: usize = 3;
pub(crate) const LOOKS: usize = 4;

#[derive(Default)]
struct State {
    /// (frame, ms), a point a second at most, two minutes of them.
    ring: VecDeque<(u64, u64)>,
    next_ms: u64,
    /// Textures moved lately (either way), and when (ms).
    moved: HashMap<usize, u64>,
    /// (ms, bytes) of the last looks' parking.
    pending: VecDeque<(u64, u64)>,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// Starts the moves' thread, once, when they are on. Cheap otherwise.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-park".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(250));
                tick();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "texture park: no thread, no copy moves");
        }
    });
}

/// What a look does with the card at `used`: bytes to park (over the
/// `target`, less `pending` parked lately and not off the card yet) and
/// bytes it may promote (under the target less [`BAND`], nothing while
/// parked bytes are pending), each at most [`MOVE_MOST`].
fn plan(used: u64, target: u64, pending: u64) -> (u64, u64) {
    let park = used.saturating_sub(target).saturating_sub(pending).min(MOVE_MOST);
    let promote = if pending > 0 { 0 } else { target.saturating_sub(BAND).saturating_sub(used).min(MOVE_MOST) };
    (park, promote)
}

/// How a copy that may move was used: no slot shows it, its slots are idle,
/// their use is not known, or it was used lately. The order parking takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Use {
    NoSlot,
    Idle,
    Unknown,
    Used,
}

/// A copy a look found that may move.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    at: usize,
    raw: usize,
    bytes: u64,
    /// When it was last asked for (tenths of a second).
    used: u64,
    parked: bool,
    /// Of a card copy, the thousandths of its block held (emptiest first).
    block_full: u64,
}

fn tick() {
    let Some(host) = crate::host::host() else { return };
    let frame = crate::frame::current();
    let now_ms = crate::host::now_ms();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if st.ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
        st.ring.push_back((frame, now_ms));
    }
    while st.ring.len() > 120 {
        st.ring.pop_front();
    }
    st.moved.retain(|_, &mut ms| now_ms < ms + PROTECT_MS);
    st.pending.retain(|&(ms, _)| now_ms < ms + PENDING_MS);
    if now_ms < st.next_ms {
        return;
    }
    st.next_ms = now_ms + EVERY_MS;
    let Some([_, used, ..]) = host.video_memory() else { return };
    let pending = st.pending.iter().map(|&(_, b)| b).sum();
    let (park_need, promote_room) = plan(used, crate::pool::park_card_target(), pending);
    if park_need == 0 && promote_room == 0 {
        return;
    }
    let Some(idle_cutoff) = super::frame_at(&st.ring, now_ms.saturating_sub(IDLE_MS)) else { return };
    let recent_cutoff = super::frame_at(&st.ring, now_ms.saturating_sub(RECENT_MS)).unwrap_or(frame.saturating_sub(1));
    let protected: HashSet<usize> = st.moved.keys().copied().collect();
    drop(st);
    MOVES[LOOKS].fetch_add(1, Relaxed);
    let found = look(&protected, park_need > 0, promote_room > 0);
    let raws: HashSet<usize> = found.iter().map(|c| c.raw).collect();
    let cutoff = if park_need > 0 { idle_cutoff } else { recent_cutoff };
    let uses = crate::descriptor::slot_use(&raws, frame, cutoff);
    let use_of = |c: &Candidate| -> Use {
        let asked_lately = !crate::host::long_ago(c.used, IDLE_MS, IDLE_FRAMES);
        match uses.get(&c.raw) {
            _ if asked_lately => Use::Used,
            None => Use::NoSlot,
            Some(s) if s.used => Use::Used,
            Some(s) if s.idle() => Use::Idle,
            Some(_) => Use::Unknown,
        }
    };
    let mut moved = Vec::new();
    let mut parked_bytes = 0;
    if park_need > 0 {
        let chosen = choose_park(found.iter().filter(|c| !c.parked).map(|c| (*c, use_of(c))).collect(), park_need);
        let done = move_copies(&chosen, true);
        parked_bytes = chosen.iter().filter(|c| done.contains(&c.at)).map(|c| c.bytes).sum();
        moved.extend(done);
    } else {
        // Used lately: a slot shown or marked since the recent cutoff, or a
        // list asked for the copy in the last second.
        let wanted = |c: &Candidate| {
            !crate::host::long_ago(c.used, RECENT_MS, 0) || uses.get(&c.raw).is_some_and(|s| s.used)
        };
        let chosen = choose_promote(found.iter().filter(|c| c.parked && wanted(c)).copied().collect(), promote_room);
        moved.extend(move_copies(&chosen, false));
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    for at in moved {
        st.moved.insert(at, now_ms);
    }
    if parked_bytes > 0 {
        st.pending.push_back((now_ms, parked_bytes));
    }
}

/// Of card copies and their use, those to park until their bytes cover
/// `need`: never one used lately; no slot first, then idle, then not
/// known; the emptiest block first, then the longest unused.
fn choose_park(mut found: Vec<(Candidate, Use)>, need: u64) -> Vec<Candidate> {
    found.retain(|(_, u)| *u != Use::Used);
    found.sort_by_key(|(c, u)| (*u, c.block_full, c.used, c.at));
    covering(found.into_iter().map(|(c, _)| c), need)
}

/// Of parked copies used lately, those to bring back within `room` bytes:
/// the latest used first.
fn choose_promote(mut found: Vec<Candidate>, room: u64) -> Vec<Candidate> {
    found.sort_by_key(|c| (std::cmp::Reverse(c.used), c.at));
    let mut sum = 0u64;
    found
        .into_iter()
        .filter(|c| {
            let fits = sum + c.bytes <= room;
            if fits {
                sum += c.bytes;
            }
            fits
        })
        .collect()
}

/// The first of `ordered` whose bytes cover `need`.
fn covering(ordered: impl Iterator<Item = Candidate>, need: u64) -> Vec<Candidate> {
    let mut sum = 0u64;
    ordered
        .take_while(|c| {
            let more = sum < need;
            sum += c.bytes;
            more
        })
        .collect()
}

/// The title addresses of render targets and other textures the host
/// writes (`TARGETS_AT` never nests under `TEXTURES`).
fn targets() -> HashSet<u64> {
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect()
}

/// Whether title texture `r` at `at` and its copy may move: its copy's raw
/// pointer and bytes, and whether it is parked now.
fn may_move(at: usize, r: &Resource, targets: &HashSet<u64>) -> Option<(usize, u64, bool)> {
    if !fills(&r.desc)
        || r.host.small.load(Relaxed) != 0
        // A move not shown yet: its slots still show the old copy.
        || r.host.moved.load(Relaxed)
        || crate::texture::host_wrote(at)
        || targets.contains(&(r.data() as u64))
    {
        return None;
    }
    let made = r.host.made.try_lock().ok()?;
    let (host, _) = made.as_ref()?;
    if std::sync::Arc::strong_count(host) != 1 || host.tiled.is_some() || host.aliased_rt.is_some() || host.bytes < LEAST {
        return None;
    }
    let parked = crate::pool::is_parked(&host.texture)?;
    Some((windows::core::Interface::as_raw(&host.texture) as usize, host.bytes, parked))
}

/// The copies that may move, a part of the table at a time (those of
/// `protected` left out): card copies if `cards`, parked ones if `parked`.
fn look(protected: &HashSet<usize>, cards: bool, parked: bool) -> Vec<Candidate> {
    let targets = targets();
    let fullness = crate::pool::card_block_fullness();
    let mut out = Vec::new();
    let mut from = 0usize;
    loop {
        let all = textures();
        let (part, next) = table_part(&all, from, PART);
        for at in part {
            if protected.contains(&at) {
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            let Some((raw, bytes, is_parked)) = may_move(at, r, &targets) else { continue };
            if (is_parked && !parked) || (!is_parked && !cards) {
                continue;
            }
            let block_full = if is_parked {
                0
            } else {
                r.host
                    .made
                    .try_lock()
                    .ok()
                    .and_then(|m| m.as_ref().and_then(|(h, _)| crate::pool::block_of(&h.texture)))
                    .and_then(|b| fullness.get(&b).copied())
                    .unwrap_or(1000)
            };
            out.push(Candidate { at, raw, bytes, used: r.host.used.load(Relaxed), parked: is_parked, block_full });
        }
        drop(all);
        std::thread::yield_now();
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    out
}

/// Moves `chosen` (to the PC's memory with `park`, else to the card), each
/// looked at again under the table's lock and its own: the textures moved.
fn move_copies(chosen: &[Candidate], park: bool) -> Vec<usize> {
    let mut out = Vec::new();
    if chosen.is_empty() {
        return out;
    }
    let mut bytes = 0u64;
    let targets = targets();
    let all = textures();
    for c in chosen {
        if !all.contains(&c.at) {
            continue;
        }
        // SAFETY: in the table, under its lock.
        let r = unsafe { &*(c.at as *const Resource) };
        if may_move(c.at, r, &targets) != Some((c.raw, c.bytes, c.parked)) {
            continue;
        }
        let Ok(mut made) = r.host.made.try_lock() else { continue };
        // (Looked at again: the same copy, held by no list.)
        let same = made.as_ref().is_some_and(|(host, _)| {
            std::sync::Arc::strong_count(host) == 1 && windows::core::Interface::as_raw(&host.texture) as usize == c.raw
        });
        if !same {
            continue;
        }
        r.host.park.store(park, Relaxed);
        // Its slots show the old copy until the new one's upload has run.
        r.host.moved.store(true, Relaxed);
        // As `grow_small`: under the lock the next use must not find the
        // old staging state; the next copy has the same levels.
        crate::texture::unstage(c.at as This);
        r.host.grown.store(true, Relaxed);
        let old = made.take();
        drop(made);
        if let Some(old) = old {
            if crate::pagemap::on() {
                super::pagemap_host(r, false);
            }
            REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        }
        // Its slots are due at the next pass; they show the old copy until
        // the new one's upload has run.
        super::remade_due(r);
        bytes += c.bytes;
        out.push(c.at);
    }
    drop(all);
    let (n, b) = if park { (PARKED_N, PARKED_BYTES) } else { (PROMOTED_N, PROMOTED_BYTES) };
    MOVES[n].fetch_add(out.len() as u64, Relaxed);
    MOVES[b].fetch_add(bytes, Relaxed);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn c(at: usize, bytes: u64, used: u64, block_full: u64) -> Candidate {
        Candidate { at, raw: at + 1, bytes, used, parked: false, block_full }
    }

    #[test]
    fn a_look_parks_over_the_target_and_promotes_under_it_less_the_band() {
        let target = 9600 * MIB;
        assert_eq!(plan(9700 * MIB, target, 0), (100 * MIB, 0));
        assert_eq!(plan(12_000 * MIB, target, 0), (MOVE_MOST, 0));
        // Between the target less the band and the target: nothing moves.
        assert_eq!(plan(target, target, 0), (0, 0));
        assert_eq!(plan(target - BAND, target, 0), (0, 0));
        assert_eq!(plan(target - BAND - 10 * MIB, target, 0), (0, 10 * MIB));
        assert_eq!(plan(1000 * MIB, target, 0), (0, MOVE_MOST));
    }

    #[test]
    fn bytes_parked_lately_are_not_parked_again() {
        let target = 9600 * MIB;
        // The card's figure has not fallen yet: what is pending covers it.
        assert_eq!(plan(9800 * MIB, target, 200 * MIB), (0, 0));
        assert_eq!(plan(9800 * MIB, target, 150 * MIB), (50 * MIB, 0));
        // Nothing comes back while parked bytes are pending.
        assert_eq!(plan(1000 * MIB, target, MIB), (0, 0));
    }

    #[test]
    fn parking_takes_no_slot_then_idle_then_unknown_never_used() {
        let found = vec![
            (c(1, 4 * MIB, 50, 100), Use::Unknown),
            (c(2, 4 * MIB, 10, 900), Use::Idle),
            (c(3, 4 * MIB, 5, 10), Use::Used),
            (c(4, 4 * MIB, 70, 500), Use::NoSlot),
            (c(5, 4 * MIB, 60, 200), Use::Idle),
        ];
        let order: Vec<usize> = choose_park(found.clone(), u64::MAX).iter().map(|c| c.at).collect();
        // Idle ones: the emptier block (5, 200 thousandths) before 2.
        assert_eq!(order, [4, 5, 2, 1]);
        let some: Vec<usize> = choose_park(found, 6 * MIB).iter().map(|c| c.at).collect();
        assert_eq!(some, [4, 5]);
    }

    #[test]
    fn promotion_brings_back_the_latest_used_within_the_room() {
        let mut found = vec![c(1, 8 * MIB, 10, 0), c(2, 8 * MIB, 90, 0), c(3, 2 * MIB, 50, 0), c(4, 8 * MIB, 70, 0)];
        for f in &mut found {
            f.parked = true;
        }
        let back: Vec<usize> = choose_promote(found.clone(), 12 * MIB).iter().map(|c| c.at).collect();
        // 2 (8 MB) fits, 4 does not after it, 3 (2 MB) still does.
        assert_eq!(back, [2, 3]);
        assert!(choose_promote(found, MIB).is_empty());
    }

    #[test]
    fn uses_order_as_parking_takes_them() {
        assert!(Use::NoSlot < Use::Idle && Use::Idle < Use::Unknown && Use::Unknown < Use::Used);
    }
}
