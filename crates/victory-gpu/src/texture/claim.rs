//! Slots of the view heap that a run of the pass over textures picked by
//! index is working on (`VICTORY_TEX_PASS_CLAIM=1`; off by default).
//!
//! The pass runs more than once a frame (its own run from the heap pass and
//! the early one at the frame's first draw), on the title's recording
//! threads, and those runs overlap: each takes the slots due from the queue
//! at its start, in the same order, so the second walks the same head of the
//! list as the first while the first's results are not told yet (they are
//! told 64 slots at a time, `draw.rs` `Tells`). It then looks at, digests and
//! may stage again a texture the first one is uploading. In the 2026-11-30
//! downtown run (RTX 5070, native 1440p) both runs took their whole 8 ms
//! (`VICTORY_TEXSPK_PASS_MS`, meant for both together: each read the frame's
//! spent time before the other had added to it) and the pass found 3,400 to
//! 6,400 slots in 5 s whose host copy held the bytes already, at 140-340 ms
//! of digests.
//!
//! With the switch on, a run of the frame (not one before a bake, which must
//! record its own inputs) claims each slot before it works on it, and a slot
//! another run holds is passed over: that run uploads it in this frame, as
//! it does now, and the time goes to slots further down the list. Claims are
//! let go when the run ends, its results told.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the runs of the pass claim the slots they work on.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEX_PASS_CLAIM"))
}

/// Slots claimed, by heap (any stable key: the host heap's address) and
/// slot index, each with the run that holds it.
pub(crate) struct SlotClaims {
    held: Mutex<HashMap<(usize, u32), u64>>,
    runs: AtomicU64,
}

impl SlotClaims {
    pub(crate) fn new() -> Self {
        SlotClaims { held: Mutex::new(HashMap::new()), runs: AtomicU64::new(0) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<(usize, u32), u64>> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether slot `index` of heap `heap` is claimed by anyone now.
    #[cfg(test)]
    fn claimed(&self, heap: usize, index: u32) -> bool {
        self.lock().contains_key(&(heap, index))
    }
}

/// The claims of one run of the pass: let go when it is dropped (the run
/// ended, whichever way it left its loop).
pub(crate) struct RunClaims<'a> {
    claims: &'a SlotClaims,
    heap: usize,
    run: u64,
    mine: Vec<u32>,
    /// Slots passed over as another run held them.
    pub(crate) passed: u64,
}

impl<'a> RunClaims<'a> {
    pub(crate) fn new(claims: &'a SlotClaims, heap: usize) -> Self {
        let run = claims.runs.fetch_add(1, Relaxed) + 1;
        RunClaims { claims, heap, run, mine: Vec::new(), passed: 0 }
    }

    /// Claims slot `index` for this run: true if it is this run's to work
    /// on (claimed now, or by this run before), false if another run holds
    /// it (counted in `passed`).
    pub(crate) fn take(&mut self, index: u32) -> bool {
        let holder = *self.claims.lock().entry((self.heap, index)).or_insert(self.run);
        if holder != self.run {
            self.passed += 1;
            return false;
        }
        if self.mine.last() != Some(&index) {
            // (A slot taken twice in a row by its run is noted once; one
            // noted twice is let go twice, the second time a no-op.)
            self.mine.push(index);
        }
        true
    }

    /// Lets go of every claim of this run (once; dropping does it too).
    pub(crate) fn release(&mut self) {
        if self.mine.is_empty() {
            return;
        }
        let mut held = self.claims.lock();
        for index in self.mine.drain(..) {
            if held.get(&(self.heap, index)) == Some(&self.run) {
                held.remove(&(self.heap, index));
            }
        }
    }
}

impl Drop for RunClaims<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// The claims of every run of the pass.
pub(crate) static CLAIMS: std::sync::LazyLock<SlotClaims> = std::sync::LazyLock::new(SlotClaims::new);

/// Slots passed over since the last 5-second line, as another run held them.
pub(crate) static PASSED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::{RunClaims, SlotClaims};

    #[test]
    fn a_second_run_passes_over_what_the_first_holds_until_it_ends() {
        let claims = SlotClaims::new();
        let mut first = RunClaims::new(&claims, 1);
        let mut second = RunClaims::new(&claims, 1);
        assert!(first.take(7));
        assert!(first.take(9));
        // Taken again by its own run (a slot twice in a run's list).
        assert!(first.take(7));
        assert!(!second.take(7));
        assert!(second.take(8));
        assert!(!second.take(9));
        assert_eq!((first.passed, second.passed), (0, 2));
        drop(first);
        assert!(!claims.claimed(1, 7) && !claims.claimed(1, 9));
        assert!(claims.claimed(1, 8));
        // Free again for the next run.
        let mut third = RunClaims::new(&claims, 1);
        assert!(third.take(7));
        second.release();
        assert!(!claims.claimed(1, 8));
        drop(third);
        assert!(!claims.claimed(1, 7));
    }

    #[test]
    fn claims_are_per_heap() {
        let claims = SlotClaims::new();
        let mut a = RunClaims::new(&claims, 1);
        let mut b = RunClaims::new(&claims, 2);
        assert!(a.take(5));
        assert!(b.take(5));
        assert_eq!((a.passed, b.passed), (0, 0));
    }
}
