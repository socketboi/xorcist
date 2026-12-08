//! What a write-watch asking costs, measured from the askings themselves,
//! and the gap over which two pieces of one submission are asked together
//! (`VICTORY_ASK_JOIN_COST=1`; off by default: the fixed gap of
//! `VICTORY_ASK_ONCE_GAP_KB`, 512 KiB).
//!
//! A `GetWriteWatch(RESET)` call costs a part that does not depend on the
//! range (the call, the address space's lock, the flush of the translation
//! caches when it resets anything), a part per 64 KiB page it walks, and a
//! part per 4 KiB page it finds written and resets. Two pieces `g` pages
//! apart asked as one cost `g` pages' walk more, and the written pages of
//! the gap; asked apart, one call more. So they are joined while
//! `g * (per_page + per_found * found_per_page) < per_call`.
//!
//! The three parts are fitted by least squares to every asking of the
//! submitting thread and of the line's helper ([`Model::sample`]), with old
//! askings weighing less and less (the title's memory changes as it plays:
//! the downtown route asks ten times what an interior does). Until enough
//! askings are in, the fixed gap stands.

/// The fitted cost of one asking, in nanoseconds: `call + page * pages walked
/// (64 KiB) + found * pages found written (4 KiB)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cost {
    pub call: f64,
    pub page: f64,
    pub found: f64,
    /// 4 KiB pages found written per 64 KiB page walked.
    pub density: f64,
}

/// Sums of the normal equations of the fit, each decayed by [`DECAY`] per
/// sample: `t ~ call + page * p + found * f`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Model {
    n: f64,
    p: f64,
    f: f64,
    pp: f64,
    pf: f64,
    ff: f64,
    t: f64,
    tp: f64,
    tf: f64,
    samples: u64,
}

/// The weight an asking keeps per later asking: some 2,000 askings (a few
/// seconds of play) make the fit.
const DECAY: f64 = 1.0 - 1.0 / 2048.0;

/// Askings before the fit is used.
pub(crate) const WARM: u64 = 256;

/// Before the fit (and the bounds it is held to): 40 us a call (the 30-70
/// microseconds the old notes give), 0.1 us a page walked, 1.4 us a page
/// reset.
pub(crate) const DEFAULT: Cost = Cost { call: 40_000.0, page: 100.0, found: 1_400.0, density: 0.0 };

impl Model {
    pub(crate) const fn new() -> Model {
        Model { n: 0.0, p: 0.0, f: 0.0, pp: 0.0, pf: 0.0, ff: 0.0, t: 0.0, tp: 0.0, tf: 0.0, samples: 0 }
    }

    /// One asking: `pages` 64 KiB pages walked, `found` 4 KiB pages found
    /// written, `ns` nanoseconds.
    pub(crate) fn sample(&mut self, pages: u64, found: u64, ns: u64) {
        let (p, f, t) = (pages as f64, found as f64, ns as f64);
        let d = DECAY;
        self.n = self.n * d + 1.0;
        self.p = self.p * d + p;
        self.f = self.f * d + f;
        self.pp = self.pp * d + p * p;
        self.pf = self.pf * d + p * f;
        self.ff = self.ff * d + f * f;
        self.t = self.t * d + t;
        self.tp = self.tp * d + t * p;
        self.tf = self.tf * d + t * f;
        self.samples += 1;
    }

    pub(crate) fn samples(&self) -> u64 {
        self.samples
    }

    /// The fit, held to sane bounds; [`DEFAULT`] before [`WARM`] askings or
    /// when the askings do not tell the parts apart.
    pub(crate) fn cost(&self) -> Cost {
        if self.samples < WARM || self.n <= 0.0 {
            return DEFAULT;
        }
        let density = if self.p > 0.0 { self.f / self.p } else { 0.0 };
        // [n p f; p pp pf; f pf ff] x = [t tp tf]
        let m = [[self.n, self.p, self.f], [self.p, self.pp, self.pf], [self.f, self.pf, self.ff]];
        let r = [self.t, self.tp, self.tf];
        let det = det3(m);
        let fallback = Cost { density, ..DEFAULT };
        if !det.is_finite() || det.abs() < 1e-9 * (self.n * self.pp * self.ff).abs().max(1e-30) {
            // (All askings alike: the mean time as the call's.)
            return Cost { call: (self.t / self.n).clamp(1_000.0, 2_000_000.0), ..fallback };
        }
        let solve = |col: usize| {
            let mut mm = m;
            for (row, value) in mm.iter_mut().zip(r) {
                row[col] = value;
            }
            det3(mm) / det
        };
        let (call, page, found) = (solve(0), solve(1), solve(2));
        if !(call.is_finite() && page.is_finite() && found.is_finite()) {
            return fallback;
        }
        Cost {
            call: call.clamp(1_000.0, 2_000_000.0),
            page: page.clamp(0.0, 50_000.0),
            found: found.clamp(0.0, 50_000.0),
            density,
        }
    }
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

impl Cost {
    /// The widest gap, in 64 KiB pages, whose walk (and the written pages
    /// found in it) costs less than a call more; at most `most`.
    pub(crate) fn gap(&self, most: usize) -> usize {
        let per_page = self.page + self.found * self.density;
        if per_page <= 0.0 {
            return most;
        }
        let gap = (self.call / per_page).floor();
        if gap >= most as f64 { most } else { gap.max(0.0) as usize }
    }
}

/// The askings' cost model shared by every thread that asks for a
/// submission; [`sample`] adds one, [`gap`] reads the join gap.
static MODEL: std::sync::Mutex<Model> = std::sync::Mutex::new(Model::new());

/// The fitted gap, refitted every 64 askings (read lock-free in between).
static GAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Whether the gap comes from the fit (`VICTORY_ASK_JOIN_COST=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ASK_JOIN_COST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("write-watch askings joined over the gap their measured cost gives (VICTORY_ASK_JOIN_COST=1)");
        }
        on
    })
}

/// The longest gap the fit may give: 8 MiB, the old fixed gap.
pub(crate) const MOST: usize = (8 << 20) / (64 << 10);

/// One asking of a submission's: `pages` walked, `found` written, `ns`.
pub(crate) fn sample(pages: u64, found: u64, ns: u64) {
    if !on() {
        return;
    }
    let mut model = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    model.sample(pages, found, ns);
    if model.samples() >= WARM && model.samples().is_multiple_of(64) {
        GAP.store(model.cost().gap(MOST), std::sync::atomic::Ordering::Relaxed);
    }
}

/// The gap to join pieces over: the fit's, or `fixed` before it.
pub(crate) fn gap(fixed: usize) -> usize {
    if !on() {
        return fixed;
    }
    match GAP.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => fixed,
        gap => gap,
    }
}

/// The fit now, for the counter line.
pub(crate) fn now() -> (Cost, u64) {
    let model = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    (model.cost(), model.samples())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_finds_the_three_parts_of_an_askings_cost() {
        let mut model = Model::new();
        // 30 us a call, 0.2 us a page walked, 1.5 us a page reset.
        for i in 0..4000u64 {
            let pages = 1 + (i * 37) % 300;
            let found = (i * 13) % 50;
            let ns = 30_000 + 200 * pages + 1_500 * found;
            model.sample(pages, found, ns);
        }
        let cost = model.cost();
        assert!((cost.call - 30_000.0).abs() < 50.0, "{cost:?}");
        assert!((cost.page - 200.0).abs() < 1.0, "{cost:?}");
        assert!((cost.found - 1_500.0).abs() < 2.0, "{cost:?}");
    }

    #[test]
    fn before_enough_askings_the_defaults_stand() {
        let mut model = Model::new();
        for _ in 0..WARM - 1 {
            model.sample(10, 1, 50_000);
        }
        assert_eq!(model.cost(), DEFAULT);
    }

    #[test]
    fn alike_askings_give_their_mean_as_the_call() {
        let mut model = Model::new();
        for _ in 0..1000 {
            model.sample(4, 0, 60_000);
        }
        let cost = model.cost();
        assert!((cost.call - 60_000.0).abs() < 1.0, "{cost:?}");
    }

    #[test]
    fn the_gap_is_where_the_walk_costs_a_call() {
        // 40 us a call; 0.1 us a page walked and, at 2 written pages in 100
        // walked, 1.4 us * 0.02 = 0.028 us more: 312 pages.
        let cost = Cost { call: 40_000.0, page: 100.0, found: 1_400.0, density: 0.02 };
        assert_eq!(cost.gap(10_000), 312);
        // Held to the most.
        assert_eq!(cost.gap(128), 128);
        // Dear walks: no gap at all.
        let dear = Cost { call: 1_000.0, page: 5_000.0, found: 0.0, density: 0.0 };
        assert_eq!(dear.gap(128), 0);
        // A free walk: the most.
        let free = Cost { call: 1_000.0, page: 0.0, found: 0.0, density: 0.0 };
        assert_eq!(free.gap(128), 128);
    }

    #[test]
    fn a_dear_reset_shortens_the_gap_in_written_memory() {
        let clean = Cost { call: 40_000.0, page: 100.0, found: 1_400.0, density: 0.0 };
        let written = Cost { density: 1.0, ..clean };
        assert!(written.gap(10_000) < clean.gap(10_000) / 10);
    }
}
