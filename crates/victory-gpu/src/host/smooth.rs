//! Whether the frames came evenly: a `smoothness:` line about once a second
//! of the presents we issue and, where DXGI says, of when they reached the
//! screen.
//!
//! Why: the player's complaint (2026-11-30) is that the game "flickers and
//! pauses between frames", while what `scripts\bench.ps1` measured was the
//! average and the percentiles of frame times. A run with a good median and
//! a good p99 can still stop for 300 ms twice a minute: the p99 of 10,000
//! frames hides 20 of them. So every present we issue is stamped (the
//! performance counter, through `Instant`) and the gaps between them are
//! judged against the frames around them: a *hitch* is a gap over twice the
//! running median (the last [`RECENT`] gaps) and over 50 ms, a *pause* any
//! gap over 150 ms (a pause is usually a hitch too; they are counted apart).
//! Variability is the mean of |gap - previous gap|: 33, 33, 33 is smooth at
//! 30 fps, 16, 50, 16, 50 is not, at the same average.
//!
//! Presents are not frames on the screen. After each present the swap
//! chain's `GetFrameStatistics` gives the last present shown, the refresh it
//! was first shown at, and a refresh with the counter's time at it. From two
//! samples: refreshes on which nothing new was ready (*held*: normal when the
//! title renders slower than the screen refreshes), presents that had no
//! refresh of their own (*dropped*: replaced before they were shown; only
//! counted without tearing, where a present shown at once tears instead), and
//! the longest time between two new images on the screen. Through the FSR 3
//! swap chain and Streamline's proxy the statistics are the native swap
//! chain's, so they count generated frames too; where DXGI does not answer
//! (composed windows on some drivers, the first present after a change) the
//! line says `display=none`.
//!
//! Title frames and presented frames: `presents` are our calls of Present,
//! `title_frames` those that showed a title frame not shown before,
//! `repeated` those that showed the same title frame again (the composer's
//! fallbacks, a title that presents twice), and `generated` the swap chain's
//! own presents beyond ours (`GetLastPresentCount`, which through
//! Streamline's proxy includes DLSS Frame Generation's frames; FSR 3
//! interpolation makes its frames on its own thread, so this is a floor).
//!
//! With the present handed elsewhere (`VICTORY_PRESENT_QUEUE=1` or
//! `VICTORY_PRESENT_ASIDE=1`) the stamp is the hand-off, not the call of
//! Present: the gaps are then those the title's frames are given up at, and
//! the DXGI counts trail ours by the presents still on their way. The
//! statistics are read the same way either way; the gaps are what a pause is
//! judged by, and those stay ours.
//!
//! On by default in diagnostics builds (`VICTORY_SMOOTHNESS=0`: off), where
//! the benchmark runs, and in release builds only with `VICTORY_SMOOTHNESS=1`:
//! a stamp, a push and two DXGI queries per present (some 5-20 us, measured
//! by nothing finer than the queries' own documentation: they are a kernel
//! thunk each), and a line a second. A release build players run is not
//! given even that unasked.

use std::collections::VecDeque;
use std::time::Instant;

/// Gaps the running median is taken over (some two seconds at 60 fps).
const RECENT: usize = 120;
/// A gap is a hitch over this many times the running median, and over
/// [`HITCH_MS`].
const HITCH_TIMES: f32 = 2.0;
const HITCH_MS: f32 = 50.0;
/// A gap over this is a pause whatever the median.
const PAUSE_MS: f32 = 150.0;
/// Hitches and pauses named on a line at most (their times, for lining them
/// up with the rest of the log).
const EVENTS: usize = 10;

/// Whether presents are stamped (see the module's notes).
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::toggled!("VICTORY_SMOOTHNESS")
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        crate::asked_for!("VICTORY_SMOOTHNESS")
    }
}

/// What `GetFrameStatistics` said after a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shown {
    /// The number (among the swap chain's presents) of the last one shown.
    pub present: u32,
    /// The refresh it was first shown at.
    pub present_refresh: u32,
    /// A refresh, and the performance counter at it.
    pub sync_refresh: u32,
    pub sync_qpc: i64,
}

/// A second's presents, and what is carried from one second to the next.
pub(super) struct Smoothness {
    /// Ticks of the performance counter a second.
    qpc_hz: f64,
    first: Option<Instant>,
    since: Option<Instant>,
    last: Option<Instant>,
    last_frame: Option<u64>,
    last_gap: Option<f32>,
    recent: VecDeque<f32>,
    last_count: Option<u32>,
    last_shown: Option<Shown>,
    w: Window,
}

#[derive(Default)]
struct Window {
    presents: u32,
    title_frames: u32,
    repeated: u32,
    /// Each gap (ms) and when it ended (s since the first present).
    gaps: Vec<(f32, f64)>,
    delta_sum: f64,
    deltas: u32,
    /// The swap chain's own present count: the first and last this second.
    counts: Option<(u32, u32)>,
    display: bool,
    updates: u32,
    held: u32,
    dropped: u32,
    display_longest: f64,
    /// Counter ticks and refreshes between samples, for the refresh period.
    ticks: i64,
    refreshes: u32,
}

impl Smoothness {
    pub(super) fn new(qpc_hz: i64) -> Self {
        Self {
            qpc_hz: qpc_hz.max(1) as f64,
            first: None,
            since: None,
            last: None,
            last_frame: None,
            last_gap: None,
            recent: VecDeque::with_capacity(RECENT),
            last_count: None,
            last_shown: None,
            w: Window::default(),
        }
    }

    /// A present of title frame `frame` issued `at`; `count` is the swap
    /// chain's `GetLastPresentCount` after it, `shown` its frame statistics,
    /// `tearing` whether it may be shown at once. The `smoothness:` line when
    /// a second is over.
    pub(super) fn present(&mut self, at: Instant, frame: u64, count: Option<u32>, shown: Option<Shown>, tearing: bool) -> Option<String> {
        let first = *self.first.get_or_insert(at);
        let since = *self.since.get_or_insert(at);
        let w = &mut self.w;
        w.presents += 1;
        if self.last_frame == Some(frame) {
            w.repeated += 1;
        } else {
            w.title_frames += 1;
        }
        self.last_frame = Some(frame);
        if let Some(last) = self.last.replace(at) {
            let gap = at.saturating_duration_since(last).as_secs_f32() * 1000.0;
            w.gaps.push((gap, at.saturating_duration_since(first).as_secs_f64()));
            if let Some(before) = self.last_gap.replace(gap) {
                w.delta_sum += f64::from((gap - before).abs());
                w.deltas += 1;
            }
            if self.recent.len() == RECENT {
                self.recent.pop_front();
            }
            self.recent.push_back(gap);
        }
        if let Some(count) = count {
            w.counts = Some(w.counts.map_or((count, count), |(from, _)| (from, count)));
            self.last_count = Some(count);
        }
        if let Some(s) = shown.filter(|s| s.sync_qpc != 0) {
            if let Some(before) = self.last_shown {
                w.display = true;
                let refreshes = s.sync_refresh.wrapping_sub(before.sync_refresh);
                if refreshes > 0 && refreshes < 1 << 20 {
                    w.ticks += s.sync_qpc - before.sync_qpc;
                    w.refreshes += refreshes;
                }
                let presents = s.present.wrapping_sub(before.present);
                let advanced = s.present_refresh.wrapping_sub(before.present_refresh);
                if presents > 0 && presents < 1 << 20 && advanced < 1 << 20 {
                    w.updates += 1;
                    w.held += advanced.saturating_sub(presents);
                    if !tearing {
                        w.dropped += presents.saturating_sub(advanced);
                    }
                    w.display_longest = w.display_longest.max(f64::from(advanced));
                }
            }
            self.last_shown = Some(s);
        }
        if at.saturating_duration_since(since).as_secs_f64() < 1.0 {
            return None;
        }
        self.since = Some(at);
        let w = std::mem::take(&mut self.w);
        let t = at.saturating_duration_since(first).as_secs_f64();
        Some(self.line(t, w))
    }

    fn line(&self, t: f64, w: Window) -> String {
        let median = median(&self.recent);
        let mut hitches = 0;
        let mut pauses = 0;
        let mut longest = 0.0f32;
        let mut events = Vec::new();
        for &(gap, at) in &w.gaps {
            longest = longest.max(gap);
            let pause = gap > PAUSE_MS;
            let hitch = gap > HITCH_MS && gap > HITCH_TIMES * median;
            pauses += u32::from(pause);
            hitches += u32::from(hitch);
            if (pause || hitch) && events.len() < EVENTS {
                events.push(format!("{at:.3}:{gap:.1}:{}", if pause { 'p' } else { 'h' }));
            }
        }
        let variability = if w.deltas > 0 { w.delta_sum / f64::from(w.deltas) } else { 0.0 };
        let generated = w
            .counts
            .map_or_else(|| "-".to_owned(), |(from, to)| (i64::from(to.wrapping_sub(from)) - i64::from(w.presents.saturating_sub(1))).max(0).to_string());
        let display = if w.display && w.refreshes > 0 {
            let period = w.ticks as f64 / self.qpc_hz * 1000.0 / f64::from(w.refreshes);
            format!(
                "display=dxgi updates={} display_longest_ms={:.1} held={} dropped={} refresh_ms={period:.2}",
                w.updates,
                w.display_longest * period,
                w.held,
                w.dropped
            )
        } else {
            "display=none updates=- display_longest_ms=- held=- dropped=- refresh_ms=-".to_owned()
        };
        format!(
            "smoothness: t={t:.3} presents={} title_frames={} repeated={} generated={generated} median_ms={median:.1} \
             longest_ms={longest:.1} hitches={hitches} pauses={pauses} var_ms={variability:.2} {display} events={}",
            w.presents,
            w.title_frames,
            w.repeated,
            if events.is_empty() { "-".to_owned() } else { events.join(",") }
        )
    }
}

fn median(values: &VecDeque<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f32> = values.iter().copied().collect();
    sorted.sort_unstable_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Presents `gaps` ms apart from `start`; the lines that came.
    fn run(s: &mut Smoothness, start: Instant, gaps: &[f32]) -> Vec<String> {
        let mut at = start;
        let mut lines = Vec::new();
        for (i, gap) in gaps.iter().enumerate() {
            at += Duration::from_secs_f32(gap / 1000.0);
            lines.extend(s.present(at, i as u64, None, None, false));
        }
        lines
    }

    fn field<'a>(line: &'a str, name: &str) -> &'a str {
        line.split_whitespace()
            .find_map(|kv| kv.strip_prefix(name).and_then(|v| v.strip_prefix('=')))
            .unwrap_or_else(|| panic!("no {name} in {line}"))
    }

    #[test]
    fn an_even_second_has_no_hitches() {
        let mut s = Smoothness::new(10_000_000);
        let lines = run(&mut s, Instant::now(), &[16.7; 70]);
        assert_eq!(lines.len(), 1);
        assert_eq!(field(&lines[0], "hitches"), "0");
        assert_eq!(field(&lines[0], "pauses"), "0");
        assert_eq!(field(&lines[0], "var_ms"), "0.00");
        assert_eq!(field(&lines[0], "events"), "-");
        assert_eq!(field(&lines[0], "display"), "none");
    }

    #[test]
    fn a_long_gap_is_a_pause_and_a_hitch() {
        let mut s = Smoothness::new(10_000_000);
        let mut gaps = vec![16.7; 40];
        gaps.push(200.0);
        gaps.extend([16.7; 30]);
        let lines = run(&mut s, Instant::now(), &gaps);
        assert_eq!(field(&lines[0], "pauses"), "1");
        assert_eq!(field(&lines[0], "hitches"), "1");
        assert!(field(&lines[0], "events").ends_with(":200.0:p"), "{}", lines[0]);
        assert_eq!(field(&lines[0], "longest_ms"), "200.0");
    }

    #[test]
    fn a_gap_of_twice_a_slow_median_under_50_ms_is_no_hitch() {
        let mut s = Smoothness::new(10_000_000);
        let mut gaps = vec![20.0; 40];
        gaps.push(45.0);
        gaps.extend([20.0; 20]);
        let lines = run(&mut s, Instant::now(), &gaps);
        assert_eq!(field(&lines[0], "hitches"), "0");
    }

    #[test]
    fn uneven_frames_vary() {
        let mut s = Smoothness::new(10_000_000);
        let gaps: Vec<f32> = (0..60).map(|i| if i % 2 == 0 { 10.0 } else { 30.0 }).collect();
        let lines = run(&mut s, Instant::now(), &gaps);
        let var: f64 = field(&lines[0], "var_ms").parse().unwrap();
        assert!((var - 20.0).abs() < 0.1, "{var}");
    }

    #[test]
    fn the_same_title_frame_twice_is_repeated() {
        let mut s = Smoothness::new(10_000_000);
        let start = Instant::now();
        let mut line = None;
        for i in 0..80u64 {
            let at = start + Duration::from_millis(16 * (i + 1));
            line = line.or(s.present(at, i / 2, None, None, false));
        }
        let line = line.unwrap();
        assert_eq!(field(&line, "repeated"), field(&line, "title_frames"));
    }

    #[test]
    fn display_statistics_give_held_dropped_and_the_refresh() {
        // A 60 Hz screen (1,000,000 ticks a second): two presents a refresh
        // for a while (one of each two dropped), then one every three
        // refreshes (two held each time).
        let hz = 1_000_000i64;
        let mut s = Smoothness::new(hz);
        let start = Instant::now();
        let mut line = None;
        let (mut present, mut refresh) = (0u32, 100u32);
        for i in 0..70u32 {
            let at = start + Duration::from_millis(u64::from(16 * (i + 1)));
            if i < 20 {
                present += 2;
                refresh += 1;
            } else {
                present += 1;
                refresh += 3;
            }
            let shown = Shown {
                present,
                present_refresh: refresh,
                sync_refresh: refresh,
                sync_qpc: i64::from(refresh) * hz / 60,
            };
            line = line.or(s.present(at, u64::from(i), Some(present), Some(shown), false));
        }
        let line = line.unwrap();
        assert_eq!(field(&line, "display"), "dxgi");
        // 19 samples of 2 presents in 1 refresh, then those of 1 in 3.
        assert_eq!(field(&line, "dropped"), "19");
        let refresh_ms: f64 = field(&line, "refresh_ms").parse().unwrap();
        assert!((refresh_ms - 16.67).abs() < 0.05, "{refresh_ms}");
        let longest: f64 = field(&line, "display_longest_ms").parse().unwrap();
        assert!((longest - 50.0).abs() < 0.1, "{longest}");
        assert!(field(&line, "held").parse::<u32>().unwrap() >= 2);
        // The swap chain counted two presents for each of ours at first.
        assert!(field(&line, "generated").parse::<u32>().unwrap() >= 19);
    }
}
