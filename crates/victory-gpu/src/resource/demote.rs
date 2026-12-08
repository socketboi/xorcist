//! `VICTORY_DEMOTE=1` (off by default): while the card uses more than the
//! budget DXGI gives it, the host copies of title textures that no slot was
//! used through for the longest are made small again, down to the budget
//! less a headroom, so that the textures the queue holds for card room come
//! in. Until now the budget only admitted: nothing ever left the card, and a
//! full card held due textures back (a downtown drive, RTX 5070, Series X:
//! 10,957 MB used of 10,723, 2,358 textures held for card room on average,
//! the oldest due some 554 frames).
//!
//! A texture is demoted as [`super::grow_small`] grows one, the other way:
//! it is marked small from a level that takes a sixteenth of it or less
//! (two levels fewer, [`SHRINK`]; `super::small_base`), its copy is taken
//! out (kept in `super::REPLACED` for the threads about to record its use,
//! then retired behind the running submissions), and its slots are due at
//! the next texture pass, which makes the small copy and uploads it. The
//! slots keep the old copy (they hold its resource) and go on showing it
//! until that upload has run (`grown`: `levels_changed_after`), so a
//! demoted texture never shows the neutral texture or white; its card
//! memory goes once no slot shows it and no running submission reads it.
//!
//! What may be demoted: a texture the title fills and places in its memory
//! (never a render target, depth, or a texture shaders or the host write),
//! and placed where no target is (its copy may hold what shaders wrote),
//! with a host copy of a MiB or more no list holds now (`Arc` count 1), not
//! tiled, not aliased, whose copy no list asked for in [`IDLE_MS`] and
//! [`IDLE_FRAMES`], shown by slots none of which a draw's table showed since
//! then and, of slots shaders pick by index, none a shader marked
//! (`VICTORY_SAMPLED_MARKS=1`; without the marks such a texture is not
//! known idle and is kept). The longest unused first. A texture back from
//! demotion is not demoted again for [`PROTECT_MS`].
//!
//! Back: a demoted texture whose slots a table showed or a shader marked in
//! the last second, or whose small copy a list asked for again, loses the
//! mark and is made whole again at the next pass, its slots showing the
//! small copy until then.
//!
//! The look and the choice run on a thread of their own, once a second at
//! most, with the table of textures held a part at a time.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{REPLACED, Resource, TARGETS_AT, This, fills, footprint, small_base, small_copy_most, table_part, textures};

/// A host copy no list asked for in this long, and this many frames, is idle.
const IDLE_MS: u64 = 5_000;
const IDLE_FRAMES: u64 = 30;
/// The least time between two looks.
const EVERY_MS: u64 = 1_000;
/// After a look that demoted, the next one waits this long: the old copies
/// leave the card only once the small ones are shown.
const SETTLE_MS: u64 = 3_000;
/// Bytes demoted this recently count as on their way off the card.
const PENDING_MS: u64 = 10_000;
/// A texture back from demotion is not demoted again for this long.
const PROTECT_MS: u64 = 60_000;
/// Host copies smaller than this are not worth an upload.
const LEAST: u64 = 1 << 20;
/// A demoted copy takes at most this part of the whole texture.
const SHRINK: u64 = 16;
/// Textures looked at under one hold of the table's lock.
const PART: usize = 4096;

/// Whether demotion is on (`VICTORY_DEMOTE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_DEMOTE");
        if on {
            let (headroom, most) = settings();
            tracing::info!(
                "demotion: over the card's budget, the textures unused longest are made small down to the budget less {} MB, at most {} MB a look (VICTORY_DEMOTE=1){}",
                headroom >> 20,
                most >> 20,
                if victory_shader::emit::sampled_marks_on() {
                    ""
                } else {
                    "; without VICTORY_SAMPLED_MARKS=1 textures shaders pick by index are never known idle and are kept"
                }
            );
        }
        on
    })
}

/// The headroom under the budget (`VICTORY_DEMOTE_HEADROOM_MB`, 512, 64 to
/// 4096) and the most bytes demoted at one look (`VICTORY_DEMOTE_MB`, 256,
/// 16 to 2048).
fn settings() -> (u64, u64) {
    static S: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            num("VICTORY_DEMOTE_HEADROOM_MB").unwrap_or(512).clamp(64, 4096) << 20,
            num("VICTORY_DEMOTE_MB").unwrap_or(256).clamp(16, 2048) << 20,
        )
    })
}

/// What a look does with the card's `used` bytes of `budget`: whether
/// demotion is on from here (`demoting`: it was after the last look) and how
/// many bytes to demote now, less `pending` on their way off already. It
/// starts once the card is over its budget and goes on to the budget less
/// `headroom`, at most `cap` a look: the card does not sit on one line,
/// demoting and growing again every second.
fn plan(demoting: bool, used: u64, budget: u64, headroom: u64, cap: u64, pending: u64) -> (bool, u64) {
    if !demoting && used <= budget {
        return (false, 0);
    }
    match used.saturating_sub(budget.saturating_sub(headroom)) {
        0 => (false, 0),
        over => (true, over.saturating_sub(pending).min(cap)),
    }
}

/// A demoted texture: the level its copy begins at now, the raw pointer of
/// the copy it had (its slots show it until the small one is shown), when it
/// was demoted (`crate::host::moment`), and when its small copy was first
/// seen (0: not yet).
struct Demoted {
    base: u32,
    old: usize,
    small_seen: u64,
}

#[derive(Default)]
struct State {
    demoted: HashMap<usize, Demoted>,
    /// Textures back from demotion, and when.
    back: HashMap<usize, u64>,
    /// (frame, ms) a point at most every second, two minutes of them.
    ring: VecDeque<(u64, u64)>,
    demoting: bool,
    next_ms: u64,
    /// (ms, bytes) of the last looks' demotions.
    pending: VecDeque<(u64, u64)>,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// Since the start: textures demoted and their bytes, grown back on use,
/// looks, textures found idle, and of the others looked at those whose
/// slots' use is not known.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Starts demotion's thread, once, when it is on. Cheap otherwise.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-demote".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                tick();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "demotion: no thread, nothing is demoted");
        }
    });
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
    let recent = super::frame_at(&st.ring, now_ms.saturating_sub(1000)).unwrap_or(frame.saturating_sub(1));
    regrow(&mut st, frame, recent);
    let memory = host.video_memory();
    let (headroom, cap) = settings();
    if let Some([budget, used, ..]) = memory {
        line(&st, used, budget, headroom);
    }
    st.back.retain(|_, &mut at| !crate::host::long_ago(at, PROTECT_MS, 0));
    st.pending.retain(|&(ms, _)| now_ms < ms + PENDING_MS);
    if now_ms < st.next_ms {
        return;
    }
    st.next_ms = now_ms + EVERY_MS;
    let Some([budget, used, ..]) = memory else { return };
    let pending = st.pending.iter().map(|&(_, b)| b).sum();
    let (demoting, need) = plan(st.demoting, used, budget, headroom, cap, pending);
    st.demoting = demoting;
    if need == 0 {
        return;
    }
    let Some(cutoff) = super::frame_at(&st.ring, now_ms.saturating_sub(IDLE_MS)) else { return };
    COUNTS[3].fetch_add(1, Relaxed);
    let protected: HashSet<usize> = st.back.keys().chain(st.demoted.keys()).copied().collect();
    drop(st);
    let found = look(&protected);
    let raws: HashSet<usize> = found.iter().map(|c| c.raw).collect();
    let uses = crate::descriptor::slot_use(&raws, frame, cutoff);
    let (idle, unknown) = found.iter().fold((0, 0), |(i, u), c| match uses.get(&c.raw) {
        Some(s) if s.idle() => (i + 1, u),
        Some(s) if s.unknown => (i, u + 1),
        _ => (i, u),
    });
    COUNTS[4].fetch_add(idle, Relaxed);
    COUNTS[5].fetch_add(unknown, Relaxed);
    let chosen = choose(found, |raw| uses.get(&raw).is_some_and(|s| s.idle()), need);
    let (n, bytes) = demote(chosen);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    for (at, d) in n {
        st.demoted.insert(at, d);
    }
    if bytes > 0 {
        st.pending.push_back((now_ms, bytes));
        st.next_ms = now_ms + SETTLE_MS;
    }
}

/// A texture a look found that may be demoted: its address, last use
/// (tenths of a second), its copy's bytes and raw pointer, and the level
/// its small copy begins at.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    at: usize,
    used: u64,
    bytes: u64,
    raw: usize,
    base: u32,
}

/// The level a demoted copy of a texture described by `desc` begins at,
/// if it is above `now` (the level its copy begins at now).
fn demoted_base(r: &Resource, now: u32) -> Option<u32> {
    let whole = footprint(&r.desc)?.size;
    let base = small_base(&r.desc, (whole / SHRINK).max(small_copy_most()));
    (base > now).then_some(base)
}

/// The title addresses of render targets and other textures the host
/// writes, copied so that their lock is never taken under the table's
/// (`TARGETS_AT` never nests under `TEXTURES`).
fn targets() -> HashSet<u64> {
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect()
}

/// Whether title texture `r` (at `at`) and its copy may be demoted, but for
/// its slots: the copy and the level to begin at. Not a texture placed
/// where a target is (`targets`): its copy may hold what shaders wrote
/// there (`alias_of`), which title memory does not.
fn may_demote(at: usize, r: &Resource, targets: &HashSet<u64>) -> Option<(u64, usize, u32)> {
    if !fills(&r.desc)
        || !r.host.placed.load(Relaxed)
        || r.host.small.load(Relaxed) != 0
        || crate::texture::host_wrote(at)
        || targets.contains(&(r.data() as u64))
    {
        return None;
    }
    let stamp = r.host.used.load(Relaxed);
    if stamp == 0 || !crate::host::long_ago(stamp, IDLE_MS, IDLE_FRAMES) {
        return None;
    }
    let made = r.host.made.try_lock().ok()?;
    let (host, _) = made.as_ref()?;
    if std::sync::Arc::strong_count(host) != 1 || host.tiled.is_some() || host.aliased_rt.is_some() || host.bytes < LEAST {
        return None;
    }
    let base = demoted_base(r, host.base)?;
    Some((host.bytes, windows::core::Interface::as_raw(&host.texture) as usize, base))
}

/// The textures that may be demoted but for their slots, a part of the
/// table at a time; those of `protected` left out.
fn look(protected: &HashSet<usize>) -> Vec<Candidate> {
    let targets = targets();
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
            if let Some((bytes, raw, base)) = may_demote(at, r, &targets) {
                out.push(Candidate { at, used: r.host.used.load(Relaxed) & 0xffff_ffff, bytes, raw, base });
            }
        }
        drop(all);
        match next {
            Some(next) => from = next,
            None => break,
        }
    }
    out
}

/// Of `found`, those whose slots are `idle`, the longest unused first, until
/// their bytes cover `need`.
fn choose(mut found: Vec<Candidate>, idle: impl Fn(usize) -> bool, need: u64) -> Vec<Candidate> {
    found.retain(|c| idle(c.raw));
    found.sort_by_key(|c| (c.used, c.at));
    let mut sum = 0u64;
    found
        .into_iter()
        .take_while(|c| {
            let more = sum < need;
            sum += c.bytes;
            more
        })
        .collect()
}

/// Demotes `chosen`, each looked at again under the table's lock and its
/// own: what was demoted, and its bytes.
fn demote(chosen: Vec<Candidate>) -> (Vec<(usize, Demoted)>, u64) {
    let mut out = Vec::new();
    let mut bytes = 0u64;
    if chosen.is_empty() {
        return (out, 0);
    }
    let targets = targets();
    let all = textures();
    for c in chosen {
        if !all.contains(&c.at) {
            continue;
        }
        // SAFETY: in the table, under its lock.
        let r = unsafe { &*(c.at as *const Resource) };
        if may_demote(c.at, r, &targets) != Some((c.bytes, c.raw, c.base)) {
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
        // As `grow_small`, the other way: under the lock the next use must
        // not find the old staging state; the new copy begins at `base`.
        r.host.small.store(c.base, Relaxed);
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
        // Its slots are due at the next pass: they show the old copy until
        // the small one is uploaded.
        super::remade_due(r);
        bytes += c.bytes;
        out.push((c.at, Demoted { base: c.base, old: c.raw, small_seen: 0 }));
    }
    drop(all);
    COUNTS[0].fetch_add(out.len() as u64, Relaxed);
    COUNTS[1].fetch_add(bytes, Relaxed);
    (out, bytes)
}

/// Demoted textures used again since frame `recent` (a second ago) get their
/// levels back: made whole at the next pass, their slots showing the small
/// copy until then.
fn regrow(st: &mut State, frame: u64, recent: u64) {
    if st.demoted.is_empty() {
        return;
    }
    // The copies their slots may show: the small one, or the old one while
    // the small one is not shown.
    let mut raws: HashMap<usize, usize> = HashMap::new();
    let mut asked = HashSet::new();
    {
        let Ok(all) = super::TEXTURES.try_lock() else { return };
        st.demoted.retain(|&at, d| {
            if !all.contains(&at) {
                return false;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            // Grown by another way, or taken out: no longer ours to grow.
            if r.host.small.load(Relaxed) != d.base {
                return false;
            }
            raws.insert(d.old, at);
            if let Ok(made) = r.host.made.try_lock()
                && let Some((host, _)) = made.as_ref()
            {
                raws.insert(windows::core::Interface::as_raw(&host.texture) as usize, at);
                // A list asked for the small copy after it was made: in use.
                let used = r.host.used.load(Relaxed);
                if d.small_seen == 0 {
                    d.small_seen = crate::host::moment();
                } else if (used >> 32) > (d.small_seen >> 32) + IDLE_FRAMES
                    && (used & 0xffff_ffff) > (d.small_seen & 0xffff_ffff) + 20
                {
                    asked.insert(at);
                }
            }
            true
        });
    }
    let set: HashSet<usize> = raws.keys().copied().collect();
    let uses = crate::descriptor::slot_use(&set, frame, recent);
    for (raw, u) in uses {
        if u.used
            && let Some(&at) = raws.get(&raw)
        {
            asked.insert(at);
        }
    }
    if asked.is_empty() {
        return;
    }
    let mut grew = 0;
    {
        let Ok(all) = super::TEXTURES.try_lock() else { return };
        for at in asked {
            let Some(d) = st.demoted.get(&at) else { continue };
            if !all.contains(&at) {
                continue;
            }
            // SAFETY: in the table, under its lock.
            let r = unsafe { &*(at as *const Resource) };
            let Ok(mut made) = r.host.made.try_lock() else { continue };
            if r.host.small.load(Relaxed) != d.base {
                st.demoted.remove(&at);
                continue;
            }
            r.host.small.store(0, Relaxed);
            if made.as_ref().is_some_and(|(host, _)| host.base > 0) {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    if crate::pagemap::on() {
                        super::pagemap_host(r, false);
                    }
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                super::remade_due(r);
            }
            st.demoted.remove(&at);
            st.back.insert(at, crate::host::moment().max(1));
            grew += 1;
        }
    }
    COUNTS[2].fetch_add(grew, Relaxed);
}

/// Every ten seconds, when demotion did anything since the last line: what.
fn line(st: &State, used: u64, budget: u64, headroom: u64) {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<[u64; 6]> = Mutex::new([0; 6]);
    let now = crate::host::now_ms();
    let last = LAST_MS.load(Relaxed);
    if now < last + 10_000 || LAST_MS.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let totals = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let before = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), totals);
    let d: [u64; 6] = std::array::from_fn(|i| totals[i].wrapping_sub(before[i]));
    if d[0] + d[2] == 0 {
        return;
    }
    let waiting = st.demoted.len();
    tracing::info!(
        "demotion (VICTORY_DEMOTE=1) in 10 s: {} textures made small ({} MB), {} grown back on use; {} looks found {} idle and {} whose slots' use is not known; {waiting} small now; card {} MB of budget {}, down to {}",
        d[0],
        d[1] >> 20,
        d[2],
        d[3],
        d[4],
        d[5],
        used >> 20,
        budget >> 20,
        budget.saturating_sub(headroom) >> 20
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn demotion_starts_over_the_budget_and_goes_down_to_the_headroom() {
        let (budget, headroom, cap) = (10_000 * MIB, 512 * MIB, 256 * MIB);
        // Under the budget, not demoting: nothing.
        assert_eq!(plan(false, 9_900 * MIB, budget, headroom, cap, 0), (false, 0));
        // Over it: the excess over budget less headroom, capped.
        assert_eq!(plan(false, 10_100 * MIB, budget, headroom, cap, 0), (true, cap));
        assert_eq!(plan(false, 10_001 * MIB, budget, headroom, 1024 * MIB, 0), (true, 513 * MIB));
        // Under the budget but still demoting: on to the headroom.
        assert_eq!(plan(true, 9_700 * MIB, budget, headroom, cap, 0), (true, 212 * MIB));
        // What is on its way off counts.
        assert_eq!(plan(true, 9_700 * MIB, budget, headroom, cap, 200 * MIB), (true, 12 * MIB));
        assert_eq!(plan(true, 9_700 * MIB, budget, headroom, cap, 900 * MIB), (true, 0));
        // Down to the line: stops.
        assert_eq!(plan(true, 9_488 * MIB, budget, headroom, cap, 0), (false, 0));
    }

    #[test]
    fn the_longest_unused_idle_textures_go_first_until_the_need_is_covered() {
        let c = |at: usize, used: u64, bytes: u64| Candidate { at, used, bytes, raw: at + 1, base: 2 };
        let found = vec![c(10, 50, 4 * MIB), c(20, 10, 4 * MIB), c(30, 30, 4 * MIB), c(40, 5, 4 * MIB)];
        // 40 is shown by a slot in use: kept whatever its age.
        let idle = |raw: usize| raw != 41;
        let chosen: Vec<usize> = choose(found.clone(), idle, 6 * MIB).iter().map(|c| c.at).collect();
        assert_eq!(chosen, [20, 30]);
        assert!(choose(found.clone(), idle, 0).is_empty());
        let all: Vec<usize> = choose(found, idle, u64::MAX).iter().map(|c| c.at).collect();
        assert_eq!(all, [20, 30, 10]);
    }

    #[test]
    fn slots_are_idle_only_when_their_use_is_known() {
        use crate::descriptor::SlotUse;
        let of = |slots: &[(bool, bool, bool, Option<bool>)]| {
            let mut u = SlotUse::default();
            for &(lately, tabled, indexed, sampled) in slots {
                u.add(lately, tabled, indexed, sampled);
            }
            u
        };
        // No slot: not idle (the sweep's, not demotion's).
        assert!(!SlotUse::default().idle());
        // A table's slot no draw showed lately.
        assert!(of(&[(false, true, false, None)]).idle());
        // Shown lately.
        assert!(!of(&[(true, true, false, None)]).idle());
        // Picked by index: idle only if the marks say no shader read it.
        assert!(of(&[(false, true, false, None), (false, false, true, Some(false))]).idle());
        assert!(!of(&[(false, false, true, Some(true))]).idle());
        let unknown = of(&[(false, false, true, None)]);
        assert!(!unknown.idle() && unknown.unknown && !unknown.used);
        // No title slot: not known.
        assert!(!of(&[(false, false, false, None)]).idle());
    }
}
