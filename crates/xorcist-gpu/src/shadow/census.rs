//! Opt-in, bounded observations of Shadow table ownership. Tables are read
//! separately and the census holds no resources after each table unlocks.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock, TryLockError};
use std::time::Duration;

use super::{Shadow, BUFFERS, EXACT, LOOSE, TAKEN_OVER};

const LIMIT: usize = 8192;
const BACKING_LIMIT: usize = 32768;
const BUFFER: u8 = 1;
const LOOSE_WINDOW: u8 = 2;
const TAKEN: u8 = 4;
const EXACT_COPY: u8 = 8;

#[derive(Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    generation: u64,
}

struct Copy {
    start: u64,
    len: u64,
    owners: u8,
    window: bool,
    card: bool,
    placed: bool,
    complete: bool,
    backing: Vec<Span>,
}

#[derive(Default)]
struct Snapshot {
    copies: BTreeMap<u64, Copy>,
    skipped: u8,
    overflow: u64,
    unvisited: usize,
    backing_spans: usize,
}

impl Snapshot {
    fn add(&mut self, s: &Arc<Shadow>, owner: u8) {
        if let Some(copy) = self.copies.get_mut(&s.id) {
            copy.owners |= owner;
            return;
        }
        if self.copies.len() == LIMIT {
            self.overflow += 1;
            return;
        }
        let fits = s.private_backing.len() <= BACKING_LIMIT.saturating_sub(self.backing_spans);
        let backing = if fits {
            self.backing_spans += s.private_backing.len();
            s.private_backing.iter().map(|b| Span { start: b.start, end: b.end, generation: b.generation }).collect()
        } else {
            self.overflow += 1;
            Vec::new()
        };
        let complete = fits && s.start.checked_add(s.len).is_some_and(|end|
            crate::gpu_va::private_backing_covers(s.start, end, &s.private_backing));
        self.copies.insert(s.id, Copy {
            start: s.start, len: s.len, owners: owner, window: s.window, card: s.card.is_some(),
            placed: s.place.is_some(), complete, backing,
        });
    }
}

fn snapshot() -> Snapshot {
    let mut out = Snapshot::default();
    visit(&BUFFERS, BUFFER, &mut out, |map, out| {
        out.unvisited += map.map.len().saturating_sub(LIMIT);
        map.map.values().take(LIMIT).filter_map(|entry| entry.shadow.as_ref()).for_each(|s| out.add(s, BUFFER));
    });
    visit(&LOOSE, LOOSE_WINDOW, &mut out, |map, out| {
        out.unvisited += map.len().saturating_sub(LIMIT);
        map.values().take(LIMIT).for_each(|s| out.add(s, LOOSE_WINDOW));
    });
    visit(&TAKEN_OVER, TAKEN, &mut out, |map, out| {
        out.unvisited += map.len().saturating_sub(LIMIT);
        map.values().take(LIMIT).for_each(|s| out.add(s, TAKEN));
    });
    visit(&EXACT.map, EXACT_COPY, &mut out, |map, out| {
        out.unvisited += map.len().saturating_sub(LIMIT);
        map.values().take(LIMIT).for_each(|(s, _)| out.add(s, EXACT_COPY));
    });
    out
}

fn visit<T>(lock: &RwLock<T>, owner: u8, out: &mut Snapshot, collect: impl FnOnce(&T, &mut Snapshot)) {
    let guard = match lock.try_read() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(error)) => error.into_inner(),
        Err(TryLockError::WouldBlock) => {
            out.skipped |= owner;
            return;
        }
    };
    collect(&guard, out);
}

fn overlap(mut spans: Vec<(u64, u64, u64)>) -> (u64, u64) {
    spans.sort_unstable();
    let (mut sum, mut union) = (0u64, 0u64);
    let mut last: Option<(u64, u64)> = None;
    for (generation, start, end) in spans {
        sum = sum.saturating_add(end.saturating_sub(start));
        match last {
            Some((g, hi)) if g == generation && start <= hi => {
                union = union.saturating_add(end.saturating_sub(hi));
                last = Some((g, hi.max(end)));
            }
            _ => {
                union = union.saturating_add(end.saturating_sub(start));
                last = Some((generation, end));
            }
        }
    }
    (sum, union)
}

fn report(snapshot: Snapshot) {
    let mut spans = Vec::new();
    let mut bytes = 0u64;
    let (mut windows, mut card, mut placed, mut unknown) = (0u64, 0u64, 0u64, 0u64);
    let (mut buffers, mut loose, mut taken, mut exact) = (0u64, 0u64, 0u64, 0u64);
    for copy in snapshot.copies.values() {
        bytes = bytes.saturating_add(copy.len);
        windows += u64::from(copy.window);
        card += u64::from(copy.card);
        placed += u64::from(copy.placed);
        buffers += u64::from(copy.owners & BUFFER != 0);
        loose += u64::from(copy.owners & LOOSE_WINDOW != 0);
        taken += u64::from(copy.owners & TAKEN != 0);
        exact += u64::from(copy.owners & EXACT_COPY != 0);
        if copy.complete {
            spans.extend(copy.backing.iter().map(|b| (b.generation, b.start, b.end)));
        } else {
            unknown += 1;
        }
    }
    let (known_span_bytes, known_union_bytes) = overlap(spans);
    let mut ranges: Vec<_> = snapshot.copies.values().map(|c| (c.start, c.len)).collect();
    ranges.sort_unstable();
    let exact_range_duplicates = ranges.windows(2).filter(|pair| pair[0] == pair[1]).count();
    tracing::info!(
        frame = crate::frame::current(), copies = snapshot.copies.len(), logical_bytes = bytes,
        buffers, loose, taken, exact, windows, card, placed, unknown_backing_copies = unknown,
        known_span_bytes, known_union_bytes, exact_range_duplicates,
        skipped_tables = snapshot.skipped, unvisited_entries = snapshot.unvisited, overflow = snapshot.overflow,
        "Shadow census: non-atomic table observations; backing generations are creation snapshots, not physical or resident bytes"
    );
}

pub(crate) fn start() {
    if !crate::asked_for!("XORCIST_SHADOW_CENSUS") {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if let Err(error) = std::thread::Builder::new().name("xorcist-shadow-census".into()).spawn(|| loop {
            report(snapshot());
            std::thread::sleep(Duration::from_secs(5));
        }) {
            tracing::warn!(%error, "could not start Shadow census");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{BUFFER, Snapshot, overlap, visit};
    use std::sync::RwLock;

    #[test]
    fn overlap_respects_generation_and_nested_ranges() {
        let spans = vec![(1, 0, 10), (1, 2, 4), (1, 8, 14), (2, 0, 10)];
        assert_eq!(overlap(spans), (28, 24));
        assert_eq!(overlap(Vec::new()), (0, 0));
    }

    #[test]
    fn busy_table_is_reported_without_waiting() {
        let lock = RwLock::new(1);
        let _held = lock.write().unwrap();
        let mut sample = Snapshot::default();
        visit(&lock, BUFFER, &mut sample, |_, _| panic!("busy table visited"));
        assert_eq!(sample.skipped, BUFFER);
    }
}
