//! The run's numbers on the picture, in every build (`VICTORY_PANEL=1`; off
//! by default; F3 or the settings menu shows and hides it while our window
//! has the focus; the time spent recording is counted in diagnostics builds
//! only): a slim box of names and numbers in the upper left corner of what
//! is shown, so that a screenshot carries them, with what it costs itself on
//! the submitting thread. Made again twice a second from the counters of
//! the frame-rate line, memory and textures; a frame itself only copies the
//! box out of a buffer in the card's memory. Copied onto the swap chain's
//! buffer, behind the title's picture: saved frames and the frame recorder
//! see the title's own.
//!
//! Drawn as the settings menu is (`font.rs`): anti-aliased text in the colours
//! of its theme, scaled by the picture's height. The start's notice and the
//! advisor (F2), at the top in the middle, are drawn the same way.

use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3, VK_F7, VK_F8};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{Canvas, Face, Rgb, border, bpp, layout_scale, s, shadow, text_px, theme, ui_scale};
use super::{Host, HostList, transition};

/// How often the numbers change.
const EVERY: Duration = Duration::from_millis(500);

/// The longest line of the PC's parts, in characters (`specs.rs` cuts them to it).
const COLUMNS: u32 = 40;

/// Graphs under the rows (FPS, the game's CPU, its memory, the card's
/// memory), the newest sample on the right: [`HISTORY`] samples across each
/// (two minutes at [`EVERY`]).
const GRAPHS: usize = 4;
const HISTORY: usize = 240;
/// What each graph shows, written in its corner.
const GRAPH_NAMES: [&str; GRAPHS] = ["FPS/60", "CPU", "RAM/PC", "VRAM"];
const GRAPH_COLOURS: [Rgb; GRAPHS] = [theme::CYAN, theme::PINK, theme::AMBER, theme::MINT];

/// The texts are put into one of these in turn: the card reads the others,
/// at most half a second old.
const UPLOADS: usize = 4;

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PANEL"))
}

/// Whether it is shown now.
pub(super) fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

/// F3 was pressed since the last call, with one of our windows in front.
fn pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: a plain query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// The F3 key, gathered on a thread of its own every 10 ms: a frame lasts
/// 50 ms and more, and a short press would fall between two presents and
/// never toggle the panel (the settings menu's keys run on one for the
/// same reason).
fn watch_f3() {
    static WATCH: Once = Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new().name("panel keys".into()).spawn(|| loop {
            std::thread::sleep(Duration::from_millis(10));
            if pressed() {
                shown().fetch_xor(true, Ordering::Relaxed);
            }
        });
    });
}

/// F8 or F7 was pressed since the last call, with one of our windows in
/// front: the flush it asks for (`crate::resource::ask_flush`).
fn flush_pressed() -> Option<u8> {
    static DOWN: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    let mut asked = None;
    let keys = [
        (VK_F8, crate::resource::FLUSH_SOFT),
        (VK_F7, crate::resource::FLUSH_HARD),
    ];
    for (was, (key, kind)) in DOWN.iter().zip(keys) {
        // SAFETY: a plain query.
        let down = unsafe { GetAsyncKeyState(i32::from(key)) } < 0;
        if !was.swap(down, Ordering::Relaxed) && down {
            asked = Some(kind);
        }
    }
    let kind = asked?;
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    (process == std::process::id()).then_some(kind)
}

/// Which box: the stats panel, the start's notice (its longest line in characters, and its
/// lines), or the advisor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Stats,
    Notice(u32, u32),
    Advisor,
}

/// The stats panel's width at 100%, and the most rows it shows (every part on): rows of a
/// name and a number, rows of smaller text, and lines between parts.
const STATS_WIDTH: u32 = 264;
const STATS_MOST: (u32, u32, u32) = (21, 6, 7);

/// The biggest picture of a box of `kind` at `pct` percent, in pixels: its buffers are that
/// big, and what is drawn of it may be less high.
fn box_size(kind: Kind, pct: u32) -> (u32, u32) {
    let lp = layout_scale(pct);
    match kind {
        Kind::Stats => {
            let m = stats_measures(pct);
            let (rows, small, dividers) = STATS_MOST;
            let graphs = m.divider + GRAPHS as u32 * (m.graph + m.graph_gap) - m.graph_gap;
            (m.width, m.top + rows * m.step + small * m.small_step + dividers * m.divider + graphs + m.bottom)
        }
        Kind::Notice(columns, lines) => {
            let (_, top, _, step) = notice_measures(pct);
            (s((columns.max(20) * 9 + 28).min(560), lp), top + lines.max(1) * step + s(6, lp))
        }
        Kind::Advisor => {
            let (_, top, _, step) = advisor_measures(pct);
            (s(610, lp), top + (ADVICE_LINES + FIRST_START.len()) as u32 * step + s(6, lp))
        }
    }
}

/// Which parts the panel shows: F1's STATS PANEL page, read at each text (its
/// rows change these at once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Parts {
    fps: bool,
    game: bool,
    picture: bool,
    gpu: bool,
    memory: bool,
    cpu: bool,
    specs: bool,
    cost: bool,
    graphs: bool,
}

fn parts() -> Parts {
    let on = |var: &str, default: bool| match std::env::var(var).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => default,
    };
    Parts {
        fps: on("VICTORY_PANEL_FPS", true),
        game: on("VICTORY_PANEL_GAME", true),
        picture: on("VICTORY_PANEL_PICTURE", true),
        gpu: on("VICTORY_PANEL_GPU", true),
        memory: on("VICTORY_PANEL_MEMORY", true),
        cpu: on("VICTORY_PANEL_CPU", true),
        specs: on("VICTORY_PANEL_SPECS", true),
        cost: on("VICTORY_PANEL_COST", false),
        graphs: on("VICTORY_PANEL_GRAPHS", true),
    }
}

/// The counters read for it. They grow, and go back to 0 with the frame-rate
/// line (right behind a look of ours).
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING};
        #[cfg(feature = "diagnostics")]
        let recording = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let recording = 0;
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&CARD_CLOCK_US[1]),
            get(&CARD_CLOCK_US[2]),
            get(&PREPARING[3]),
            get(&COPY_BACK[0]),
            get(&COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_all(),
            recording,
            crate::draw::drawn(),
        ])
    }

    /// What came since `before`, per frame.
    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
pub(super) fn process_memory() -> (u64, u64) {
    use crate::memcalls::ps::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical free and in all, and what is left to
/// commit before the system's limit.
pub(super) fn pc_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile)
}

/// CPU time in 100 ns units: this process's (kernel and user), and the
/// whole PC's idle and busy-or-idle (kernel, which holds idle, and user).
fn cpu_times() -> (u64, u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (z(), z(), z(), z());
    // SAFETY: our own process; room for the answers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    let (mut idle, mut sys_kernel, mut sys_user) = (z(), z(), z());
    // SAFETY: room for the answers.
    unsafe { GetSystemTimes(&mut idle, &mut sys_kernel, &mut sys_user) };
    (t(kernel) + t(user), t(idle), t(sys_kernel) + t(sys_user))
}

/// The game's and the PC's CPU use in percent between two [`cpu_times`]
/// `seconds` apart on `cores` logical processors.
fn cpu_percent(before: (u64, u64, u64), now: (u64, u64, u64), seconds: f64, cores: f64) -> (f64, f64) {
    let ours = now.0.saturating_sub(before.0) as f64 / 1e7;
    let game = 100.0 * ours / (seconds * cores).max(1e-9);
    let (idle, all) = (now.1.saturating_sub(before.1) as f64, now.2.saturating_sub(before.2) as f64);
    let pc = if all > 0.0 { 100.0 * (all - idle) / all } else { 0.0 };
    (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
}

/// What the panel says of the PC beside the run's counters.
#[derive(Clone, Copy, Default)]
struct Pc {
    cpu_game: f64,
    cpu_pc: f64,
    free: u64,
    total: u64,
    commit_left: u64,
}

/// A row of the stats panel.
#[derive(Clone, Debug, PartialEq)]
enum StatRow {
    /// A name on the left and its number on the right, in `color`; `small`: in the smaller
    /// text of what matters less.
    Metric { label: String, value: String, color: Rgb, bold: bool, small: bool },
    /// A whole line of small text (the PC's parts).
    Line(String),
    /// A line between two parts.
    Divider,
}

fn metric(label: &str, value: String, color: Rgb) -> StatRow {
    StatRow::Metric { label: label.to_owned(), value, color, bold: false, small: false }
}

/// The frame generation row: the applied mode and, when the backend reports it, the frames
/// shown with the last present count.
fn generated(fps: f64, reading: crate::streamline::FramegenReading) -> StatRow {
    use crate::streamline::FramegenReading;
    let (label, value, color) = match reading {
        FramegenReading::Off => ("FRAME GEN".to_owned(), "OFF".to_owned(), theme::MUTED),
        FramegenReading::Dlss(None) => ("FRAME GEN".to_owned(), "WAITING FOR PRESENT".to_owned(), theme::AMBER),
        FramegenReading::Dlss(Some(per)) => (format!("FRAME GEN {per}X"), format!("SHOWN {:.1} FPS", fps * f64::from(per)), theme::MINT),
        FramegenReading::Fsr => ("FSR 3 FRAME GEN".to_owned(), "TARGET 2X".to_owned(), theme::MINT),
    };
    StatRow::Metric { label, value, color, bold: true, small: false }
}

/// The upscaling row: DLSS's mode and preset, or that the title's own
/// upscaling runs.
fn upscaler(dlss: Option<(&str, Option<char>)>) -> StatRow {
    match dlss {
        Some((mode, Some(preset))) => metric("DLSS", format!("{mode}  PRESET {preset}").to_uppercase(), theme::CYAN),
        Some((mode, None)) => metric("DLSS", mode.to_uppercase(), theme::CYAN),
        None => metric("DLSS", "OFF  THE TITLE UPSCALES".to_owned(), theme::MUTED),
    }
}

/// What a text is made from, beside [`Counters`] per frame (`c`): `ms` a frame's time,
/// `worst` the longest frame's, `cost` what the panel takes of a frame, in microseconds.
struct Numbers {
    ms: f64,
    worst: f64,
    cost: f64,
    c: [f64; COUNTERS],
    pc: Pc,
    /// The game's committed memory, and the card's: the budget, what is used, and shared.
    private: u64,
    budget: u64,
    used: u64,
    shared: u64,
    console: &'static str,
    build: String,
    /// The size the scene is drawn at under DLSS, and the size shown.
    scene: Option<[u32; 2]>,
    output: [u32; 2],
    upscaler: StatRow,
    framegen: StatRow,
    /// Which ray tracing runs, and whether any does.
    rays: (&'static str, bool),
    /// The PC's parts (`specs.rs`).
    specs: Vec<String>,
}

/// The rows: the parts shown, top to bottom, a line between two of them.
fn rows(n: &Numbers, parts: Parts) -> Vec<StatRow> {
    let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let size = |[w, h]: [u32; 2]| format!("{w}X{h}");
    let (ms, c, pc) = (n.ms, &n.c, n.pc);
    let idle = (c[1] / 1e3).min(ms);
    let fps = 1e3 / ms.max(0.001);
    let small = |label: &str, value: String| StatRow::Metric { label: label.to_owned(), value, color: theme::MUTED, bold: false, small: true };
    let mut groups: Vec<Vec<StatRow>> = Vec::new();
    if parts.fps {
        groups.push(vec![
            StatRow::Metric { label: "FPS".to_owned(), value: format!("{fps:.1}"), color: theme::CYAN, bold: true, small: false },
            metric("FRAME", format!("{ms:.1} MS"), theme::TEXT),
            metric("LONGEST", format!("{:.0} MS", n.worst), theme::MUTED),
        ]);
    }
    if parts.game {
        groups.push(vec![metric("CONSOLE", n.console.to_owned(), theme::TEXT), metric("BUILD", n.build.to_uppercase().chars().take(28).collect(), theme::MUTED)]);
    }
    if parts.picture {
        let mut group = Vec::new();
        if let Some(scene) = n.scene {
            group.push(metric("SCENE", size(scene), theme::TEXT));
        }
        group.push(metric("OUTPUT", size(n.output), theme::TEXT));
        group.push(n.upscaler.clone());
        group.push(n.framegen.clone());
        let (rays, on) = n.rays;
        group.push(StatRow::Metric { label: "RAY TRACING".to_owned(), value: rays.to_owned(), color: if on { theme::PINK } else { theme::MUTED }, bold: on, small: false });
        groups.push(group);
    }
    if parts.gpu {
        // Draws skipped show in the warning colour.
        let dropped = if c[8] >= 1.0 { theme::CORAL } else { theme::MINT };
        groups.push(vec![
            metric("GPU BUSY", format!("{:.1} MS", ms - idle), theme::TEXT),
            metric("WAITS FOR GPU", format!("{:.1} MS", c[3] / 1e3), theme::TEXT),
            metric("DRAWS", format!("{:.0}", c[10]), theme::TEXT),
            metric("DROPPED", format!("{:.0}", c[8]), dropped),
        ]);
    }
    if parts.memory {
        // Video memory near its budget shows in the warning colour.
        let vram = if n.budget > 0 && n.used as f64 > n.budget as f64 * 0.85 { theme::CORAL } else { theme::TEXT };
        groups.push(vec![
            metric("GAME RAM", format!("{:.1} GB", gb(n.private)), theme::TEXT),
            metric("VRAM", format!("{:.1}/{:.1} GB", gb(n.used), gb(n.budget)), vram),
            metric("SHARED", format!("{:.1} GB", gb(n.shared)), theme::MUTED),
        ]);
    }
    if parts.cpu {
        // Little free memory shows in the note's colour.
        let free = if pc.free < (3u64 << 30) { theme::AMBER } else { theme::TEXT };
        groups.push(vec![
            metric("CPU GAME", format!("{:.0}%", pc.cpu_game), theme::TEXT),
            metric("CPU PC", format!("{:.0}%", pc.cpu_pc), theme::TEXT),
            metric("FREE RAM", format!("{:.1}/{:.0} GB", gb(pc.free), gb(pc.total)), free),
            small("RAM + PAGE FILE LEFT", format!("{:.1} GB", gb(pc.commit_left))),
            // Shaders the processor is still making: while there are any, stutter and
            // missing objects are the compiling, not the settings.
            {
                let making = crate::pipeline::making();
                if making > 0 {
                    metric("SHADERS", format!("{making} COMPILING"), theme::AMBER)
                } else {
                    metric("SHADERS", "READY".to_owned(), theme::MUTED)
                }
            },
        ]);
    }
    if parts.specs && !n.specs.is_empty() {
        groups.push(n.specs.iter().map(|line| StatRow::Line(line.chars().take(COLUMNS as usize).collect())).collect());
    }
    if parts.cost {
        groups.push(vec![small("THIS PANEL", format!("{:.0} US A FRAME", n.cost))]);
    }
    let mut out = Vec::new();
    for group in groups {
        if !out.is_empty() {
            out.push(StatRow::Divider);
        }
        out.extend(group);
    }
    out
}

/// The numbers now. `c`: [`Counters`] per frame, `output` the picture's size.
#[allow(clippy::too_many_arguments)]
fn numbers(c: [f64; COUNTERS], ms: f64, worst: f64, cost: f64, pc: Pc, output: (u32, u32), host: &Host, parts: Parts) -> Numbers {
    let (_, private) = process_memory();
    let [budget, used, _, shared] = host.video_memory().unwrap_or_default();
    let console = match crate::console::current() {
        crate::console::Console::SeriesS => "SERIES S",
        crate::console::Console::SeriesX => "SERIES X",
    };
    let dlss = crate::streamline::upscaled_lately();
    // Which ray tracing runs: the card's own (DXR, `VICTORY_HW_RT=1`), ours
    // in shaders (`VICTORY_BVH_BUILDER=1`), or none.
    let rays = if crate::hwrt::active() {
        ("HARDWARE (DXR)", true)
    } else if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
        ("SOFTWARE", true)
    } else {
        ("OFF", false)
    };
    Numbers {
        ms,
        worst,
        cost,
        c,
        pc,
        private,
        budget,
        used,
        shared,
        console,
        build: env!("VICTORY_BUILD").to_owned(),
        scene: dlss.map(|(_, scene, ..)| scene),
        output: dlss.map_or([output.0, output.1], |(_, _, out, _)| out),
        upscaler: upscaler(dlss.map(|(mode, _, _, preset)| (mode, preset))),
        framegen: generated(1e3 / ms.max(0.001), crate::streamline::framegen_reading()),
        rays,
        specs: if parts.specs { super::specs::lines(host, COLUMNS as usize) } else { Vec::new() },
    }
}

/// The measures of the stats panel at a scale, in pixels.
#[derive(Clone, Copy)]
struct StatsMeasures {
    width: u32,
    pad: u32,
    /// The first row's top, and the room under the last.
    top: u32,
    bottom: u32,
    /// The rows' text and their step down, and the smaller rows'.
    face: u32,
    step: u32,
    small_face: u32,
    small_step: u32,
    /// A dividing line's room, and how far under the row above it lies.
    divider: u32,
    divider_at: u32,
    graph: u32,
    graph_gap: u32,
}

fn stats_measures(pct: u32) -> StatsMeasures {
    let lp = layout_scale(pct);
    StatsMeasures {
        width: s(STATS_WIDTH, lp),
        pad: s(10, lp),
        top: bar(pct) + s(7, lp),
        bottom: s(7, lp),
        face: text_px(12, pct),
        step: s(15, lp),
        small_face: text_px(10, pct),
        small_step: s(13, lp),
        divider: s(7, lp),
        divider_at: s(2, lp),
        graph: s(14, lp),
        graph_gap: s(4, lp),
    }
}

/// Where the stats panel's rows lie: the top of each row, the top of each graph, and the
/// height of the box that holds them. The drawing and the size of what is copied both come
/// from here.
#[derive(Debug, PartialEq)]
struct StatsPlaces {
    rows: Vec<u32>,
    graphs: Vec<u32>,
    height: u32,
}

fn stats_places(rows: &[StatRow], graphs: bool, pct: u32) -> StatsPlaces {
    let m = stats_measures(pct);
    let mut y = m.top;
    let mut tops = Vec::with_capacity(rows.len());
    for row in rows {
        tops.push(y);
        y += match row {
            StatRow::Metric { small: false, .. } => m.step,
            StatRow::Metric { small: true, .. } | StatRow::Line(_) => m.small_step,
            StatRow::Divider => m.divider,
        };
    }
    let mut graph_tops = Vec::new();
    if graphs {
        // A dividing line, unless the graphs are all there is.
        if !rows.is_empty() {
            y += m.divider;
        }
        for _ in 0..GRAPHS {
            graph_tops.push(y);
            y += m.graph + m.graph_gap;
        }
        y -= m.graph_gap;
    }
    StatsPlaces { rows: tops, graphs: graph_tops, height: y + m.bottom }
}

/// The stats panel's picture and how much of its height is drawn. `graphs`: the samples of
/// each graph, 0 to 1 of its scale, or none for a panel without graphs.
fn render_stats(rows: &[StatRow], graphs: Option<&[Vec<f32>]>, pct: u32) -> Option<(Canvas, u32)> {
    let (w, most) = box_size(Kind::Stats, pct);
    let mut c = Canvas::new(w, most)?;
    let m = stats_measures(pct);
    let places = stats_places(rows, graphs.is_some(), pct);
    let height = places.height.min(most);
    let line = border(pct);
    let shade = shadow(pct);
    let (left, right) = (m.pad as i32, (w - m.pad) as i32);

    c.clear(theme::BG);
    c.stroke_border(line, height, theme::BORDER);
    c.top_gradient_bar(w, bar(pct), theme::PINK, theme::CYAN);

    for (row, &y) in rows.iter().zip(&places.rows) {
        match row {
            StatRow::Metric { label, value, color, bold, small } => {
                let px = if *small { m.small_face } else { m.face };
                let name = if *small { theme::MUTED } else { theme::LABEL };
                c.text(left, y as i32, label, Face::mono(px, false), name, shade);
                // (A number too long for its row, as a long build name, is cut, not drawn over the name.)
                let room = right - left - c.text_width(label, Face::mono(px, false)) - c.text_width(" ", Face::mono(px, false));
                let value = c.fitted(value, Face::mono(px, *bold), room);
                c.text_right(right, y as i32, value, Face::mono(px, *bold), *color, shade);
            }
            StatRow::Line(text) => {
                let face = Face::mono(m.small_face, false);
                let text = c.fitted(text, face, right - left);
                c.text(left, y as i32, text, face, theme::MUTED, shade);
            }
            StatRow::Divider => c.fill_rect(m.pad, y + m.divider_at, w - m.pad, y + m.divider_at + line, theme::DIVIDER),
        }
    }
    if let Some(history) = graphs {
        if let (Some(&first), false) = (places.graphs.first(), rows.is_empty()) {
            let at = first - m.divider + m.divider_at;
            c.fill_rect(m.pad, at, w - m.pad, at + line, theme::DIVIDER);
        }
        let (x0, x1) = (m.pad, w - m.pad);
        let across = x1 - x0;
        for (i, &top) in places.graphs.iter().enumerate() {
            c.fill_rect(x0, top, x1, top + m.graph, theme::GRAPH_BG);
            let samples = history.get(i).map_or(&[][..], Vec::as_slice);
            for dx in 0..across {
                // The newest on the right; the whole history across the graph, whatever its width.
                let back = ((across - 1 - dx) as usize * HISTORY) / across as usize;
                let Some(&value) = samples.len().checked_sub(1 + back).and_then(|k| samples.get(k)) else { continue };
                let high = (value.clamp(0.0, 1.0) * m.graph as f32).round() as u32;
                c.fill_rect(x0 + dx, top + m.graph - high, x0 + dx + 1, top + m.graph, GRAPH_COLOURS[i]);
            }
            // Its name in its corner, on a patch of the graph's background: the bars under it
            // are bright.
            let face = Face::mono(text_px(9, pct), true);
            let patch = c.text_width(GRAPH_NAMES[i], face).max(0) as u32 + 2 * line + 2;
            c.fill_rect(x0, top, (x0 + patch).min(x1), top + (face.px + 2 * line).min(m.graph), theme::GRAPH_BG);
            c.text(x0 as i32 + 2, top as i32, GRAPH_NAMES[i], face, theme::TEXT, 0);
        }
    }
    Some((c, height))
}

/// The coloured bar along the top of a box.
fn bar(pct: u32) -> u32 {
    s(3, layout_scale(pct))
}

/// The measures of the notice and of the advisor: the text's left edge, its first line's top,
/// its size and its step down.
fn notice_measures(pct: u32) -> (u32, u32, u32, u32) {
    let lp = layout_scale(pct);
    (s(14, lp), bar(pct) + s(9, lp), text_px(13, pct), s(18, lp))
}

fn advisor_measures(pct: u32) -> (u32, u32, u32, u32) {
    let lp = layout_scale(pct);
    (s(14, lp), bar(pct) + s(8, lp), text_px(12, pct), s(17, lp))
}

/// The start's notice: its first line as a heading, each line cut at the box's columns.
fn render_notice(lines: &[String], kind: Kind, pct: u32) -> Option<Canvas> {
    let (w, h) = box_size(kind, pct);
    let columns = match kind {
        Kind::Notice(columns, _) => columns as usize,
        _ => NOTICE_COLUMNS as usize,
    };
    let mut c = Canvas::new(w, h)?;
    let (left, top, px, step) = notice_measures(pct);
    c.clear(theme::BG);
    c.stroke_border(border(pct), h, theme::BORDER);
    c.top_gradient_bar(w, bar(pct), theme::PINK, theme::CYAN);
    for (i, line) in lines.iter().enumerate() {
        let text: String = line.chars().take(columns).collect();
        let face = Face::mono(px, i == 0);
        let text = c.fitted(&text, face, (w - 2 * left) as i32);
        let color = if i == 0 { theme::CYAN } else { theme::TEXT };
        c.text(left as i32, (top + i as u32 * step) as i32, text, face, color, shadow(pct));
    }
    Some(c)
}

/// How an advisor's line is drawn: the headline, what limits, what helps, a note, the rest.
fn advice_look(index: usize, line: &str) -> (Rgb, bool) {
    if index == 0 {
        (theme::CYAN, true)
    } else if line.starts_with("LIMIT:") || line.starts_with("ALSO:") {
        (theme::CORAL, true)
    } else if line.starts_with("  TRY:") {
        (theme::MINT, false)
    } else if line.starts_with("NOTE:") {
        (theme::AMBER, false)
    } else {
        (theme::MUTED, false)
    }
}

/// The height of an advisor of `lines` lines at `pct` percent.
fn advisor_height(lines: usize, pct: u32) -> u32 {
    let (_, top, _, step) = advisor_measures(pct);
    (top + lines.max(1) as u32 * step + s(6, layout_scale(pct))).min(box_size(Kind::Advisor, pct).1)
}

/// The advisor's picture and how much of its height is drawn: as high as its lines.
fn render_advisor(lines: &[String], pct: u32) -> Option<(Canvas, u32)> {
    let (w, most) = box_size(Kind::Advisor, pct);
    let mut c = Canvas::new(w, most)?;
    let (left, top, px, step) = advisor_measures(pct);
    let height = advisor_height(lines.len(), pct);
    c.clear(theme::BG);
    c.stroke_border(border(pct), height, theme::BORDER);
    c.top_gradient_bar(w, bar(pct), theme::PINK, theme::CYAN);
    for (i, line) in lines.iter().enumerate() {
        let (color, bold) = advice_look(i, line);
        let face = Face::mono(px, bold);
        let line = c.fitted(line, face, (w - 2 * left) as i32);
        c.text(left as i32, (top + i as u32 * step) as i32, line, face, color, shadow(pct));
    }
    Some((c, height))
}

/// The buffers of a box of that kind, format and scale.
struct Buffers {
    /// Painted as 8-bit RGBA with alpha for [`super::overlay`], not in `format`.
    blend: bool,
    format: DXGI_FORMAT,
    pct: u32,
    /// The size of the biggest picture ([`box_size`]), and the height of the one written last.
    width: u32,
    height: u32,
    drawn: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    /// The upload written last.
    turn: usize,
    /// It is not in the card's buffer yet.
    fresh: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, kind: Kind, format: DXGI_FORMAT, pct: u32) -> Option<Buffers> {
        Self::new_for(host, kind, format, pct, false)
    }

    fn new_for(host: &Host, kind: Kind, format: DXGI_FORMAT, pct: u32, blend: bool) -> Option<Buffers> {
        let (width, height) = box_size(kind, pct);
        let bytes_each = if blend { 4 } else { bpp(format)? };
        let pitch = (width * bytes_each).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        let card = card?;
        crate::cardledger::made(&host.device, &card, crate::cardledger::Kind::OtherLocal);
        Some(Buffers { blend, format, pct, width, height, drawn: height, pitch, uploads, card, turn: 0, fresh: false })
    }

    /// Writes the picture `canvas`, of the buffers' size, of which the first `drawn` rows are
    /// shown.
    fn write(&mut self, canvas: &Canvas, drawn: u32) {
        if (canvas.width, canvas.height) != (self.width, self.height) {
            return;
        }
        let picture = if self.blend { canvas.pack_see(self.pitch as usize, theme::BG) } else { canvas.pack(self.format, self.pitch as usize) };
        let Some(picture) = picture else { return };
        self.drawn = drawn.min(self.height);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read a second or more ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }

    /// Records the copy of the box onto `back` (of `width` x `height`, in the
    /// state to be copied into), its upper left corner at `at`.
    fn copy(&mut self, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, at: (u32, u32), (width, height): (u32, u32)) {
        let (w, h) = (self.width, self.drawn);
        if at.0 >= width || at.1 >= height {
            return;
        }
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut self.fresh) {
                list.CopyResource(&self.card, &self.uploads[self.turn].0);
                crate::barstat::rb(list, &[transition(&self.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.width,
                            Height: self.height,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w.min(width - at.0), bottom: h.min(height - at.1), back: 1 };
            list.CopyTextureRegion(&to, at.0, at.1, 0, &from, Some(&part));
        }
    }
}

/// Where a box in a corner lies: its margin from the picture's edges, as far as it fits.
fn corner(pct: u32, (w, h): (u32, u32), (width, height): (u32, u32)) -> (u32, u32) {
    let margin = s(10, layout_scale(pct));
    (margin.min(width.saturating_sub(w)), margin.min(height.saturating_sub(h)))
}

/// The panel of a presenter.
pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    /// What this took since the last text.
    cost: Duration,
    before: Counters,
    /// The rows of the last text, and whether the graphs are under them.
    rows: Vec<StatRow>,
    graphs: bool,
    /// A text was made: there is something to show.
    made: bool,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    /// The picture the failed buffers were for: a change of it tries again.
    failed_at: Option<(DXGI_FORMAT, u32)>,
    /// The picture's size, as the last draw had it.
    output: (u32, u32),
    /// The graphs' samples, 0 to 1 of their scales ([`GRAPHS`]).
    history: Vec<Vec<f32>>,
    /// [`cpu_times`] at the last text, and when.
    cpu: Option<((u64, u64, u64), Instant)>,
}

impl Panel {
    pub(super) fn new() -> Panel {
        watch_f3();
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            rows: Vec::new(),
            graphs: false,
            made: false,
            changed: false,
            buffers: None,
            failed: false,
            failed_at: None,
            output: (0, 0),
            history: vec![Vec::new(); GRAPHS],
            cpu: None,
        }
    }

    /// The PC's numbers now, and a sample for each graph.
    fn sample(&mut self, fps: f64, host: &Host) -> Pc {
        let now = (cpu_times(), Instant::now());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let (cpu_game, cpu_pc) = match self.cpu.replace(now) {
            Some((before, at)) => cpu_percent(before, now.0, (now.1 - at).as_secs_f64(), cores),
            None => (0.0, 0.0),
        };
        let (free, total, commit_left) = pc_memory();
        let (_, private) = process_memory();
        let [budget, used, ..] = host.video_memory().unwrap_or_default();
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f32 / b as f32 };
        let samples = [(fps / 60.0) as f32, (cpu_game / 100.0) as f32, ratio(private, total), ratio(used, budget)];
        for (graph, sample) in self.history.iter_mut().zip(samples) {
            if graph.len() == HISTORY {
                graph.remove(0);
            }
            graph.push(sample);
        }
        Pc { cpu_game, cpu_pc, free, total, commit_left }
    }

    /// A frame was presented; `line`: the counters go back to 0 right behind
    /// this call. (Not shown it asks for the key's state and no more.)
    pub(super) fn frame(&mut self, line: bool) {
        if let Some(kind) = flush_pressed() {
            crate::resource::ask_flush(kind);
        }
        if !shown().load(Ordering::Relaxed) {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 {
            // Shown from here on, whatever the hidden gap was: a window
            // that keeps it in `since` and `last` prints the gap as a
            // frame time (the panel re-shown within a second printed
            // about a second a frame) and spreads the counters over it.
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
        }
        self.frames += 1;
        self.worst = self.worst.max((now - self.last).as_secs_f64() * 1e3);
        self.last = now;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames);
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let cost = self.cost.as_secs_f64() * 1e6 / frames;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let pc = self.sample(1e3 / ms.max(0.001), host);
        let parts = parts();
        self.rows = rows(&numbers(c, ms, self.worst, cost, pc, self.output, host, parts), parts);
        self.graphs = parts.graphs;
        self.made = true;
        self.changed = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
        self.cost = now.elapsed();
    }

    /// Records the copy of the box onto `back`, a buffer of the swap chain of
    /// that size and format in the state to be copied into.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        // A failed making of the buffers gives up on this picture only: a
        // resize (or a format change) tries again.
        let pct = ui_scale(height);
        if self.failed && self.failed_at == Some((format, pct)) {
            return;
        }
        if !shown().load(Ordering::Relaxed) || !self.made || (self.rows.is_empty() && !self.graphs) {
            return;
        }
        let began = Instant::now();
        self.output = (width, height);
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        // See-through (`VICTORY_PANEL_SEE`): painted with alpha and blended.
        let solid = super::overlay::solid().filter(|_| super::overlay::takes(format));
        let blend = solid.is_some();
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct, b.blend) != (format, pct, blend)) {
            // (What the card may still read stays: a picture's size changes once or twice in a run.)
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new_for(host, Kind::Stats, format, pct, blend);
            self.failed = self.buffers.is_none();
            self.failed_at = self.failed.then_some((format, pct));
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed)
            && let Some((canvas, drawn)) = render_stats(&self.rows, self.graphs.then_some(&self.history[..]), pct)
        {
            buffers.write(&canvas, drawn);
        }
        let size = (buffers.width, buffers.drawn);
        let at = corner(pct, size, (width, height));
        match solid {
            Some(solid) => {
                // SAFETY: an open list and live buffers.
                unsafe {
                    if std::mem::take(&mut buffers.fresh) {
                        list.list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                        crate::barstat::rb(&list.list, &[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
                    }
                }
                if !super::overlay::draw(host, list, back, format, (width, height), &buffers.card, buffers.pitch, at, size, solid) {
                    // No pipeline: solid from the next frame on.
                    // SAFETY: plain variable change, read by this thread.
                    unsafe { std::env::remove_var("VICTORY_PANEL_SEE") };
                    self.changed = true;
                }
            }
            None => buffers.copy(&list.list, back, at, (width, height)),
        }
        self.cost += began.elapsed();
    }
}

/// How long the start's notice stays.
const NOTICE_FOR: Duration = Duration::from_secs(30);
/// The longest notice line, in characters.
const NOTICE_COLUMNS: u32 = 52;

/// What this card does for frame generation, said at the top of the picture
/// for the first [`NOTICE_FOR`] of a run (`crate::streamline::notice`); in
/// every build, nothing without a notice.
pub(super) struct Notice {
    lines: Vec<String>,
    kind: Kind,
    since: Option<Instant>,
    buffers: Option<Buffers>,
    written: bool,
    done: bool,
}

impl Notice {
    pub(super) fn new() -> Notice {
        // The first start of a new xorcist.exe says first that it restarts by itself (menu.rs).
        let warmup = super::menu::warmup_seconds().map(super::menu::warmup_notice).unwrap_or_default();
        // What the start itself has to say comes before both, with an empty line after it.
        let mut start = crate::start_notice::lines();
        if !start.is_empty() {
            start.push(String::new());
        }
        let lines: Vec<String> =
            start.into_iter().chain(warmup).chain(crate::streamline::notice()).map(|l| l.to_ascii_uppercase()).collect();
        let columns = lines.iter().map(|l| l.chars().count() as u32).max().unwrap_or(0).min(NOTICE_COLUMNS);
        let kind = Kind::Notice(columns, lines.len() as u32);
        Notice { done: lines.is_empty(), lines, kind, since: None, buffers: None, written: false }
    }

    /// Records the copy of the notice onto `back` (as [`Panel::draw`]), at
    /// the top in the middle, while it is due.
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.done {
            return;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() > NOTICE_FOR {
            // (Its buffers stay: the card may still read them.)
            std::mem::forget(self.buffers.take());
            self.done = true;
            return;
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let pct = ui_scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct) != (format, pct)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, self.kind, format, pct);
            self.written = false;
            if self.buffers.is_none() {
                self.done = true;
                return;
            }
        }
        let Some(buffers) = &mut self.buffers else { return };
        if !std::mem::replace(&mut self.written, true)
            && let Some(canvas) = render_notice(&self.lines, self.kind, pct)
        {
            buffers.write(&canvas, canvas.height);
        }
        let at = (width.saturating_sub(buffers.width) / 2, s(18, layout_scale(pct)));
        buffers.copy(&list.list, back, at, (width, height));
    }
}

/// Whether the performance explainer is shown (`VICTORY_ADVISOR=1`; the settings menu's
/// "WHAT LIMITS FPS" changes it).
pub(super) fn advisor_shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(crate::switch::on("VICTORY_ADVISOR")))
}

/// The lines [`advice`] may fill; the first start's two ([`FIRST_START`]) come under them.
const ADVICE_LINES: usize = 7;
/// The longest line of the advisor, in characters.
#[cfg(test)]
const ADVICE_COLUMNS: usize = 68;

/// F2 was pressed since the last call, with one of our windows in front: the explainer is
/// shown or hidden.
fn f2_pressed() -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_F2;
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: a plain query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F2)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// How long the explainer is shown on the first start of a build, whether it is asked for.
const FIRST_START_FOR: Duration = Duration::from_secs(60);
/// What it says then, below the advice.
const FIRST_START: [&str; 2] = [
    "SHOWN FOR 1 MINUTE ON THE FIRST START OF A NEW BUILD, TO SAY WHAT",
    "THE GAME IS DOING. KEEP IT ON: F2, OR F1 > WHAT LIMITS FPS (F2)",
];

/// Whether this is the first start of this build here: its mark
/// (`%LOCALAPPDATA%\victory\advisor-shown\<build>`) is written now, so the next start is not.
/// `VICTORY_ADVISOR_FIRST=0`: never shown by itself.
fn first_start_of_build() -> bool {
    if std::env::var_os("VICTORY_ADVISOR_FIRST").is_some_and(|v| v == "0") {
        return false;
    }
    let Some(home) = std::env::var_os("LOCALAPPDATA") else { return false };
    let build: String = env!("VICTORY_BUILD").chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
    let mark = std::path::Path::new(&home).join("victory").join("advisor-shown").join(build);
    if mark.exists() {
        return false;
    }
    let _ = std::fs::create_dir_all(mark.parent().unwrap_or(&mark));
    // (Unwritten, it is shown again at the next start: no harm.)
    let _ = std::fs::write(&mark, "the performance explainer was shown on this build's first start\r\n");
    true
}

/// What a half second of play said, for [`advice`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample {
    fps: f64,
    /// A frame's time, the card's busy part of it and the submitting thread's wait for the card.
    ms: f64,
    gpu_ms: f64,
    wait_ms: f64,
    /// Pipelines being made, and draw or dispatch calls skipped per frame across all causes.
    making: u64,
    dropped: f64,
    /// Video memory in use and the budget, in GB.
    vram: f64,
    budget: f64,
    /// The frame rate cap (0: none), ray tracing, the upscaler's mode, frame generation's factor.
    cap: f64,
    rays: bool,
    dlss: Option<&'static str>,
    framegen: u32,
}

/// The explainer's lines for `s`: a headline, then each cause with what helps.
fn advice(s: &Sample) -> Vec<String> {
    let mut out = vec![format!("{:.0} FPS  ({:.1} MS PER FRAME)", s.fps, s.ms)];
    let mut add = |what: String, help: &str| {
        if out.len() + 2 <= ADVICE_LINES {
            out.push(what);
            out.push(format!("  TRY: {help}"));
        }
    };
    let capped = s.cap > 0.0 && s.fps >= s.cap * 0.95;
    let gpu = s.gpu_ms >= s.ms * 0.85 || s.wait_ms >= s.ms * 0.25;
    let gpu_help = if s.rays {
        "TURN OFF RAY TRACING IN F1, OR PICK A LOWER DLSS MODE"
    } else if matches!(s.dlss, Some("quality" | "dlaa") | None) {
        "SET DLSS TO BALANCED OR PERFORMANCE IN F1"
    } else if s.framegen < 2 {
        "TURN ON FRAME GENERATION IN F1"
    } else {
        "PICK A LOWER DLSS MODE OR A SMALLER RESOLUTION"
    };
    let gpu_line = |lead: &str| format!("{lead}: YOUR GPU IS FULLY BUSY ({:.0} OF EVERY {:.0} MS)", s.gpu_ms, s.ms);
    if s.making > 0 {
        // The processor is making them: what it says of the CPU then is the compiling.
        add(
            format!("LIMIT: {} SHADERS STILL COMPILING (STUTTER, MISSING OBJECTS)", s.making),
            "WAIT, IT CLEARS BY ITSELF. RUN THE PRELOAD BEFORE PLAYING",
        );
        if gpu {
            add(gpu_line("ALSO"), gpu_help);
        }
    } else if capped {
        add(format!("LIMIT: THE FRAME RATE CAP ({:.0} FPS)", s.cap), "RAISE FRAME RATE CAP IN F1");
    } else if gpu {
        add(gpu_line("LIMIT"), gpu_help);
    } else {
        let help = if s.framegen < 2 {
            "TURN ON FRAME GENERATION IN F1. LOWER GRAPHICS WILL NOT HELP"
        } else {
            "CLOSE BACKGROUND APPS. LOWER GRAPHICS WILL NOT HELP"
        };
        let idle = (s.ms - s.gpu_ms).max(0.0);
        add(format!("LIMIT: YOUR CPU (THE GPU WAITS {idle:.0} OF EVERY {:.0} MS)", s.ms), help);
    }
    if s.budget > 0.0 && s.vram >= s.budget * 0.97 {
        add(
            format!("ALSO: VIDEO MEMORY IS FULL ({:.1} OF {:.1} GB)", s.vram, s.budget),
            "A LOWER DLSS MODE, OR CLOSE APPS THAT USE THE GPU",
        );
    }
    if s.making == 0 && s.dropped >= 1.0 {
        add(
            format!("NOTE: {:.0} DRAW OR DISPATCH CALLS SKIPPED PER FRAME", s.dropped),
            "CHECK THE RUN LOG FOR SHADER AND PIPELINE FAILURES",
        );
    }
    out
}

/// The explainer at the top in the middle (`VICTORY_ADVISOR=1`, or F1): what limits the frame
/// rate now (shaders being made, video memory, the card, the processor or the cap) and what
/// helps, made again twice a second from the stats panel's counters.
pub(super) struct Advisor {
    since: Instant,
    frames: u32,
    before: Counters,
    lines: Vec<String>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    /// The first start of this build ([`first_start_of_build`]): shown for [`FIRST_START_FOR`]
    /// from when it is first drawn, whether it is asked for.
    first: bool,
    first_since: Option<Instant>,
}

impl Advisor {
    /// Whether it is shown now: asked for, or the first start's minute.
    fn on(&self) -> bool {
        advisor_shown().load(Ordering::Relaxed) || self.first
    }

    pub(super) fn new() -> Advisor {
        Advisor {
            since: Instant::now(),
            frames: 0,
            before: Counters::default(),
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
            first: first_start_of_build(),
            first_since: None,
        }
    }

    /// A frame was presented.
    pub(super) fn frame(&mut self) {
        if f2_pressed() {
            // On during the first start's minute: kept on. Off: off, that minute too.
            let on = !self.on();
            advisor_shown().store(on, Ordering::Relaxed);
            self.first = false;
            self.changed = true;
        }
        if self.first_since.is_some_and(|at| at.elapsed() >= FIRST_START_FOR) {
            self.first = false;
            self.changed = true;
        }
        if !self.on() {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 {
            (self.since, self.before) = (now, Counters::now());
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY || self.frames < 2 {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames - 1);
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let [budget, used, _, _] = host.video_memory().unwrap_or_default();
        let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let dlss = crate::streamline::upscaled_lately().map(|(mode, ..)| mode);
        let dlss = dlss.and_then(|m| {
            ["quality", "balanced", "performance", "ultraperformance", "dlaa"].into_iter().find(|k| m.eq_ignore_ascii_case(k))
        });
        let cap = std::env::var("VICTORY_MENU_FPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&c| c < 1000.0);
        let sample = Sample {
            fps: 1e3 / ms.max(0.001),
            ms,
            gpu_ms: ms - (c[1] / 1e3).min(ms),
            wait_ms: c[3] / 1e3,
            making: crate::pipeline::making(),
            dropped: c[8],
            vram: gb(used),
            budget: gb(budget),
            cap: cap.unwrap_or(0.0),
            rays: std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
            dlss,
            framegen: crate::streamline::shown_per_frame(),
        };
        self.lines = advice(&sample);
        self.changed = true;
        (self.since, self.frames) = (now, 1);
    }

    /// Records the copy of the box onto `back` (as [`Panel::draw`]), at the top in the middle;
    /// not while the start's notice has that place.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        notice: bool,
    ) {
        if notice || !self.on() || self.lines.is_empty() || self.failed {
            return;
        }
        if self.first && self.first_since.is_none() {
            self.first_since = Some(Instant::now());
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let pct = ui_scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct) != (format, pct)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, Kind::Advisor, format, pct);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            let mut lines = self.lines.clone();
            lines.truncate(ADVICE_LINES);
            if self.first && !advisor_shown().load(Ordering::Relaxed) {
                lines.extend(FIRST_START.map(str::to_owned));
            }
            if let Some((canvas, drawn)) = render_advisor(&lines, pct) {
                buffers.write(&canvas, drawn);
            }
        }
        let at = (width.saturating_sub(buffers.width) / 2, s(10, layout_scale(pct)).min(height.saturating_sub(buffers.drawn)));
        buffers.copy(&list.list, back, at, (width, height));
    }
}

impl Notice {
    /// Whether the start's notice is still due.
    pub(super) fn showing(&self) -> bool {
        !self.done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scales a box is checked at: the override's least, the limits, 100%, and 1080 and
    /// 1440 lines.
    const SCALES: [u32; 6] = [50, 95, 100, 117, 156, 275];

    /// A panel re-shown within a second starts its window over: the hidden
    /// gap is not a frame time (`LONGEST` printed about a second), and the
    /// counters are not spread over it.
    #[test]
    fn a_re_shown_panel_starts_its_window_over() {
        let was = shown().load(Ordering::Relaxed);
        shown().store(true, Ordering::Relaxed);
        let mut p = Panel::new();
        p.frame(false);
        // Hidden again, its window frozen where the hide caught it.
        shown().store(false, Ordering::Relaxed);
        p.frame(false);
        p.last -= Duration::from_millis(800);
        p.since -= Duration::from_millis(800);
        // Re-shown within the second: the window starts over.
        shown().store(true, Ordering::Relaxed);
        p.frame(false);
        assert_eq!(p.worst, 0.0, "the hidden gap became a frame time");
        assert_eq!(p.frames, 1);
        shown().store(was, Ordering::Relaxed);
    }

    /// Every character the rows use is drawn, and as wide as every other: names and numbers
    /// line up, and a line's width is its characters' count.
    #[test]
    fn characters_are_drawn_and_line_up() {
        let used: Vec<u8> = (b'0'..=b'9').chain(b'A'..=b'Z').chain(*b"./-%:()+,").collect();
        let mut c = Canvas::new(64, 64).expect("a canvas");
        for pct in SCALES {
            let face = Face::mono(stats_measures(pct).face, false);
            let wide = c.text_width("0", face);
            assert!(wide > 0);
            for &ch in &used {
                let text = (ch as char).to_string();
                assert_eq!(c.text_width(&text, face), wide, "{text} at {pct}%");
                c.clear(theme::BG);
                c.text(8, 8, &text, face, theme::TEXT, 0);
                assert!((0..64).any(|x| (0..64).any(|y| c.pixel(x, y) != theme::BG)), "{text} is not drawn at {pct}%");
            }
        }
    }

    fn label_and_value(row: &StatRow) -> (&str, &str) {
        match row {
            StatRow::Metric { label, value, .. } => (label, value),
            other => panic!("not a metric: {other:?}"),
        }
    }

    /// The frame generation row says what is shown.
    #[test]
    fn generated_frames_are_told() {
        use crate::streamline::FramegenReading::*;
        let told = |fps: f64, reading| {
            let row = generated(fps, reading);
            let (label, value) = label_and_value(&row);
            format!("{label}: {value}")
        };
        assert_eq!(told(27.5, Off), "FRAME GEN: OFF");
        assert_eq!(told(27.5, Dlss(None)), "FRAME GEN: WAITING FOR PRESENT");
        assert_eq!(told(27.5, Dlss(Some(0))), "FRAME GEN 0X: SHOWN 0.0 FPS");
        assert_eq!(told(27.5, Dlss(Some(1))), "FRAME GEN 1X: SHOWN 27.5 FPS");
        assert_eq!(told(27.5, Dlss(Some(2))), "FRAME GEN 2X: SHOWN 55.0 FPS");
        assert_eq!(told(27.5, Fsr), "FSR 3 FRAME GEN: TARGET 2X");
        rows_fit(&[generated(999.9, Dlss(Some(6))), generated(27.5, Dlss(None)), generated(27.5, Fsr)]);
    }

    /// The upscaling row names DLSS's mode and preset, and fits the box.
    #[test]
    fn the_upscaler_is_told() {
        assert_eq!(label_and_value(&upscaler(Some(("quality", Some('K'))))), ("DLSS", "QUALITY  PRESET K"));
        assert_eq!(label_and_value(&upscaler(Some(("ultra performance", None)))), ("DLSS", "ULTRA PERFORMANCE"));
        assert_eq!(label_and_value(&upscaler(None)), ("DLSS", "OFF  THE TITLE UPSCALES"));
        rows_fit(&[upscaler(Some(("ultra performance", Some('M')))), upscaler(None)]);
    }

    /// Each row's name and number lie beside each other inside the box, with a space
    /// between, at every scale.
    fn rows_fit(rows: &[StatRow]) {
        let mut c = Canvas::new(8, 8).expect("a canvas");
        for pct in SCALES {
            let m = stats_measures(pct);
            let room = (m.width - 2 * m.pad) as i32;
            for row in rows {
                match row {
                    StatRow::Metric { label, value, bold, small, .. } => {
                        let px = if *small { m.small_face } else { m.face };
                        let gap = c.text_width(" ", Face::mono(px, false));
                        let wide = c.text_width(label, Face::mono(px, false)) + gap + c.text_width(value, Face::mono(px, *bold));
                        assert!(wide <= room, "{label} {value}: {wide} of {room} pixels at {pct}%");
                    }
                    StatRow::Line(text) => {
                        let wide = c.text_width(text, Face::mono(m.small_face, false));
                        assert!(wide <= room, "{text}: {wide} of {room} pixels at {pct}%");
                    }
                    StatRow::Divider => {}
                }
            }
        }
    }

    /// The fullest panel: every number as long as it gets.
    fn fullest() -> Numbers {
        let mut c = [0.0; COUNTERS];
        (c[1], c[3], c[8], c[10]) = (1.0e6, 9_999_900.0, 99_999.0, 999_999.0);
        Numbers {
            ms: 9999.9,
            worst: 99_999.0,
            cost: 99_999.0,
            c,
            pc: Pc { cpu_game: 100.0, cpu_pc: 100.0, free: 127 << 30, total: 128 << 30, commit_left: 199 << 30 },
            private: 99 << 30,
            budget: 48 << 30,
            used: 47 << 30,
            shared: 99 << 30,
            console: "SERIES X",
            build: "v2026.11.30.01-123-and-more-than-fits".to_owned(),
            scene: Some([3840, 2160]),
            output: [7680, 4320],
            upscaler: upscaler(Some(("ultra performance", Some('M')))),
            framegen: generated(999.9, crate::streamline::FramegenReading::Dlss(Some(6))),
            rays: ("HARDWARE (DXR)", true),
            specs: vec!["W".repeat(COLUMNS as usize + 5); 4],
        }
    }

    const ALL: Parts = Parts { fps: true, game: true, picture: true, gpu: true, memory: true, cpu: true, specs: true, cost: true, graphs: true };
    const NONE: Parts = Parts { fps: false, game: false, picture: false, gpu: false, memory: false, cpu: false, specs: false, cost: false, graphs: false };

    /// Every part shows its rows, and only while it is on; a line lies between two parts,
    /// never first or last.
    #[test]
    fn the_parts_shown_make_the_rows() {
        let n = fullest();
        let labels = |parts: Parts| -> Vec<String> {
            rows(&n, parts)
                .iter()
                .map(|r| match r {
                    StatRow::Metric { label, .. } => label.clone(),
                    StatRow::Line(text) => format!("LINE {}", text.len()),
                    StatRow::Divider => "-".to_owned(),
                })
                .collect()
        };
        assert!(labels(NONE).is_empty());
        assert_eq!(labels(Parts { fps: true, ..NONE }), ["FPS", "FRAME", "LONGEST"]);
        assert_eq!(labels(Parts { game: true, ..NONE }), ["CONSOLE", "BUILD"]);
        assert_eq!(labels(Parts { picture: true, ..NONE }), ["SCENE", "OUTPUT", "DLSS", "FRAME GEN 6X", "RAY TRACING"]);
        assert_eq!(labels(Parts { gpu: true, ..NONE }), ["GPU BUSY", "WAITS FOR GPU", "DRAWS", "DROPPED"]);
        assert_eq!(labels(Parts { memory: true, ..NONE }), ["GAME RAM", "VRAM", "SHARED"]);
        assert_eq!(labels(Parts { cpu: true, ..NONE }), ["CPU GAME", "CPU PC", "FREE RAM", "RAM + PAGE FILE LEFT", "SHADERS"]);
        assert_eq!(labels(Parts { specs: true, ..NONE }), ["LINE 40"; 4]);
        assert_eq!(labels(Parts { cost: true, ..NONE }), ["THIS PANEL"]);
        assert_eq!(labels(Parts { fps: true, cost: true, ..NONE }), ["FPS", "FRAME", "LONGEST", "-", "THIS PANEL"]);
        let all = labels(ALL);
        assert_eq!(all.iter().filter(|l| *l == "-").count(), 7);
        assert!(all.first().is_some_and(|l| l != "-") && all.last().is_some_and(|l| l != "-"));
        // Without DLSS there is no scene's size, and the size shown is the picture's.
        let plain = rows(&Numbers { scene: None, output: [1920, 1080], ..fullest() }, Parts { picture: true, ..NONE });
        assert_eq!(label_and_value(&plain[0]), ("OUTPUT", "1920X1080"));
        // What is wrong shows in the warning colours.
        let colour = |rows: &[StatRow], name: &str| rows.iter().find_map(|r| matches!(r, StatRow::Metric { label, .. } if label == name).then(|| match r {
            StatRow::Metric { color, .. } => *color,
            _ => unreachable!(),
        }));
        let full = rows(&n, ALL);
        assert_eq!(colour(&full, "DROPPED"), Some(theme::CORAL));
        assert_eq!(colour(&full, "VRAM"), Some(theme::CORAL));
        let calm = rows(&Numbers { c: [0.0; COUNTERS], used: 4 << 30, pc: Pc { free: 1 << 30, ..n.pc }, ..fullest() }, ALL);
        assert_eq!(colour(&calm, "DROPPED"), Some(theme::MINT));
        assert_eq!(colour(&calm, "VRAM"), Some(theme::TEXT));
        assert_eq!(colour(&calm, "FREE RAM"), Some(theme::AMBER));
    }

    /// The fullest panel fits its box at every scale: each row across it, and all of them
    /// with the graphs down it.
    #[test]
    fn the_fullest_panel_fits_its_box() {
        let full = rows(&fullest(), ALL);
        rows_fit(&full);
        for pct in SCALES {
            let (w, most) = box_size(Kind::Stats, pct);
            let places = stats_places(&full, true, pct);
            assert_eq!(places.rows.len(), full.len());
            assert_eq!(places.graphs.len(), GRAPHS);
            assert!(places.rows.windows(2).all(|p| p[0] < p[1]), "rows out of order at {pct}%");
            assert!(places.rows.last() < places.graphs.first());
            assert!(places.height <= most, "{} of {most} pixels at {pct}%", places.height);
            assert_eq!(w, stats_measures(pct).width);
            // Fewer parts make a lower box, and none but the graphs still a box.
            let few = stats_places(&rows(&fullest(), Parts { fps: true, ..NONE }), false, pct);
            assert!(few.height < places.height && few.graphs.is_empty());
            let only = stats_places(&[], true, pct);
            assert_eq!(only.graphs.len(), GRAPHS);
            assert!(only.height < places.height);
        }
    }

    /// The panel's picture: a border round what is drawn of it, the coloured bar on top,
    /// its text inside, and its bytes in every format the swap chain may have.
    #[test]
    fn a_box_is_painted() {
        let full = rows(&fullest(), ALL);
        let history = vec![vec![0.5; HISTORY]; GRAPHS];
        for pct in SCALES {
            let (canvas, drawn) = render_stats(&full, Some(&history), pct).expect("a picture");
            let (w, most) = box_size(Kind::Stats, pct);
            assert_eq!((canvas.width, canvas.height), (w, most));
            assert_eq!(drawn, stats_places(&full, true, pct).height);
            // The bar on top runs from pink to cyan; the border goes round the rest.
            assert_eq!(canvas.pixel(0, 0), theme::PINK);
            assert_eq!(canvas.pixel(w - 1, 0), theme::CYAN);
            assert_eq!(canvas.pixel(0, drawn - 1), theme::BORDER);
            assert_eq!(canvas.pixel(w - 1, drawn / 2), theme::BORDER);
            assert_eq!(canvas.pixel(w / 2, drawn - 1), theme::BORDER);
            // The first row's name is drawn at the left, its number at the right, and the
            // space under the last graph is empty.
            let m = stats_measures(pct);
            let top = stats_places(&full, true, pct).rows[0];
            let lit = |x0: u32, x1: u32| (x0..x1).any(|x| (top..top + m.step).any(|y| canvas.pixel(x, y) != theme::BG));
            assert!(lit(m.pad, w / 3), "no name at {pct}%");
            assert!(lit(w * 2 / 3, w - m.pad), "no number at {pct}%");
            assert!((m.pad..w - m.pad).all(|x| canvas.pixel(x, drawn - 1 - border(pct)) == theme::BG));
            for format in [DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
                let pitch = (w * bpp(format).unwrap()).next_multiple_of(256) as usize;
                assert_eq!(canvas.pack(format, pitch).expect("packed").len(), pitch * most as usize);
            }
            let pitch = (w * 4).next_multiple_of(256) as usize;
            assert_eq!(canvas.pack_see(pitch, theme::BG).expect("packed").len(), pitch * most as usize);
        }
    }

    /// A graph's newest sample is its rightmost column, as high as its value;
    /// a column with no sample yet shows the graph's own background.
    #[test]
    fn graphs_are_bars_of_their_samples() {
        for pct in SCALES {
            let graphs = vec![vec![0.0, 1.0], vec![0.5], Vec::new(), vec![1.0; HISTORY]];
            let (canvas, drawn) = render_stats(&[], Some(&graphs), pct).expect("a picture");
            let places = stats_places(&[], true, pct);
            let m = stats_measures(pct);
            let (left, right) = (m.pad, m.width - m.pad - 1);
            let (first, second, third, fourth) = (places.graphs[0], places.graphs[1], places.graphs[2], places.graphs[3]);
            // First graph, newest sample 1.0: its colour from the top down.
            assert_eq!(canvas.pixel(right, first), GRAPH_COLOURS[0]);
            assert_eq!(canvas.pixel(right, first + m.graph - 1), GRAPH_COLOURS[0]);
            // No sample further left: the graph's background.
            assert_eq!(canvas.pixel(right - (m.width - 2 * m.pad) / 6, first + m.graph - 1), theme::GRAPH_BG);
            // Second graph, 0.5: its background at the top, its colour at the bottom.
            assert_eq!(canvas.pixel(right, second), theme::GRAPH_BG);
            assert_eq!(canvas.pixel(right, second + m.graph - 1), GRAPH_COLOURS[1]);
            // The gap between graphs is the box's background, and the third graph is empty.
            assert_eq!(canvas.pixel(right, first + m.graph), theme::BG);
            assert_eq!(canvas.pixel(right, third + m.graph - 1), theme::GRAPH_BG);
            // A full history reaches the graph's left edge, whatever the scale: right up to
            // the patch its name is written on, in the corner.
            let name = Canvas::new(8, 8).unwrap().text_width(GRAPH_NAMES[3], Face::mono(text_px(9, pct), true)) as u32;
            let patch = name + 2 * border(pct) + 2;
            assert_eq!(canvas.pixel(left, fourth), theme::GRAPH_BG);
            assert_eq!(canvas.pixel(left + patch, fourth), GRAPH_COLOURS[3]);
            assert_eq!(canvas.pixel(left + patch, fourth + m.graph - 1), GRAPH_COLOURS[3]);
            assert_eq!(canvas.pixel(left - 1, fourth + m.graph - 1), theme::BG);
            // The box holds the graphs.
            assert!(fourth + m.graph < drawn);
        }
    }

    /// CPU use in percent: the game's of all processors, the PC's of its
    /// busy time.
    #[test]
    fn cpu_use_is_told_in_percent() {
        // One second on 4 processors; the game used 2 s of CPU; the PC was
        // idle 1 s of 4.
        let (game, pc) = cpu_percent((0, 0, 0), (20_000_000, 10_000_000, 40_000_000), 1.0, 4.0);
        assert!((game - 50.0).abs() < 1e-6);
        assert!((pc - 75.0).abs() < 1e-6);
        assert_eq!(cpu_percent((5, 5, 5), (5, 5, 5), 1.0, 4.0), (0.0, 0.0));
    }

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }

    /// The start's notice holds its lines at every scale: the longest across its box (a
    /// longer one is cut at the box's columns), all of them down it.
    #[test]
    fn the_notice_fits_its_box() {
        let lines: Vec<String> = super::super::menu::warmup_notice(120).into_iter().chain(["W".repeat(80), "SHORT".to_owned()]).collect();
        let columns = lines.iter().map(|l| l.len() as u32).max().unwrap().min(NOTICE_COLUMNS);
        assert_eq!(columns, NOTICE_COLUMNS);
        for kind in [Kind::Notice(columns, lines.len() as u32), Kind::Notice(5, 1)] {
            let Kind::Notice(columns, count) = kind else { unreachable!() };
            for pct in SCALES {
                let (w, h) = box_size(kind, pct);
                let (left, top, px, step) = notice_measures(pct);
                let canvas = render_notice(&lines[..count as usize], kind, pct).expect("a picture");
                assert_eq!((canvas.width, canvas.height), (w, h));
                let mut measure = Canvas::new(8, 8).unwrap();
                let wide = measure.text_width(&"W".repeat(columns as usize), Face::mono(px, true)) as u32;
                assert!(left + wide + left <= w, "{columns} columns: {wide} of {w} pixels at {pct}%");
                assert!(top + count * step <= h - border(pct), "{count} lines at {pct}%");
                // Nothing is drawn over the right border, nor under the last line's room.
                assert!((top..h - border(pct)).all(|y| canvas.pixel(w - 1 - border(pct), y) == theme::BG), "{columns} columns at {pct}%");
            }
        }
    }

    #[test]
    fn the_advisor_names_what_limits_the_frame_rate() {
        let base = Sample {
            fps: 20.0,
            ms: 50.0,
            gpu_ms: 46.0,
            wait_ms: 1.0,
            budget: 10.0,
            vram: 6.0,
            rays: true,
            dlss: Some("quality"),
            ..Sample::default()
        };
        let lines = advice(&base);
        assert!(lines[1].starts_with("LIMIT: YOUR GPU"), "{lines:?}");
        assert!(lines[2].contains("TURN OFF RAY TRACING"), "{lines:?}");
        let cpu = advice(&Sample { gpu_ms: 20.0, ..base });
        assert!(cpu[1].starts_with("LIMIT: YOUR CPU") && cpu[1].contains("WAITS 30"), "{cpu:?}");
        let busy = advice(&Sample { making: 40, dropped: 12.0, vram: 10.0, ..base });
        assert!(busy[1].starts_with("LIMIT: 40 SHADERS") && busy[3].starts_with("ALSO: YOUR GPU") && busy[5].starts_with("ALSO: VIDEO MEMORY"), "{busy:?}");
        assert_eq!(busy.len(), ADVICE_LINES);
        let skipped = advice(&Sample { dropped: 47.0, ..base });
        assert_eq!(skipped[3], "NOTE: 47 DRAW OR DISPATCH CALLS SKIPPED PER FRAME");
        let capped = advice(&Sample { fps: 60.0, ms: 16.7, cap: 60.0, ..base });
        assert!(capped[1].contains("CAP"), "{capped:?}");
        let compiling = advice(&Sample { making: 247, gpu_ms: 39.0, ..base });
        assert!(compiling[1].starts_with("LIMIT: 247 SHADERS") && !compiling.iter().any(|l| l.contains("CPU")), "{compiling:?}");
        let first = FIRST_START.map(str::to_owned);
        // Every line fits the box across at every scale, in the weight it is drawn in.
        let mut measure = Canvas::new(8, 8).expect("a canvas");
        for pct in SCALES {
            let (w, _) = box_size(Kind::Advisor, pct);
            let (left, _, px, _) = advisor_measures(pct);
            for (i, line) in lines.iter().chain(&cpu).chain(&busy).chain(&skipped).chain(&capped).chain(&compiling).chain(&first).enumerate() {
                assert!(line.len() <= ADVICE_COLUMNS, "{line}");
                let (_, bold) = advice_look(i, line);
                let wide = measure.text_width(line, Face::mono(px, bold)) as u32;
                assert!(left + wide + left <= w, "{line}: {wide} of {w} pixels at {pct}%");
            }
            let widest = measure.text_width(&"W".repeat(ADVICE_COLUMNS), Face::mono(px, true)) as u32;
            assert!(left + widest + left <= w, "{ADVICE_COLUMNS} columns at {pct}%");
        }
        // What limits is drawn as a warning, what helps as advice.
        assert_eq!(advice_look(0, &lines[0]), (theme::CYAN, true));
        assert_eq!(advice_look(1, &lines[1]), (theme::CORAL, true));
        assert_eq!(advice_look(2, &lines[2]), (theme::MINT, false));
        assert_eq!(advice_look(3, &skipped[3]), (theme::AMBER, false));
        assert_eq!(advice_look(7, FIRST_START[0]), (theme::MUTED, false));
    }

    /// The advisor's box is as high as its lines, and the fullest (the advice and the
    /// first start's two lines) fits its buffers at every scale.
    #[test]
    fn the_advisor_is_as_high_as_its_lines() {
        let lines: Vec<String> = (0..ADVICE_LINES + FIRST_START.len()).map(|i| format!("LINE {i}")).collect();
        for pct in SCALES {
            let (w, most) = box_size(Kind::Advisor, pct);
            let (_, top, _, step) = advisor_measures(pct);
            assert!(top + lines.len() as u32 * step + border(pct) <= most, "{} lines at {pct}%", lines.len());
            let (full, high) = render_advisor(&lines, pct).expect("a picture");
            let (_, low) = render_advisor(&lines[..3], pct).expect("a picture");
            assert_eq!((full.width, full.height), (w, most));
            assert!(low < high && high <= most);
            assert_eq!((low, high), (advisor_height(3, pct), advisor_height(lines.len(), pct)));
            assert_eq!(full.pixel(w / 2, high - 1), theme::BORDER);
        }
    }

    /// `VICTORY_PANEL_SHOT=<folder>`: the panel's pictures as PPM files there (the fullest
    /// panel, a usual one, the notice, the advisor), at the scale of a picture
    /// `VICTORY_PANEL_SHOT_HEIGHT` lines high (1080 without it).
    #[test]
    #[ignore = "writes pictures; run with VICTORY_PANEL_SHOT"]
    fn panel_pictures() {
        let Some(dir) = std::env::var_os("VICTORY_PANEL_SHOT") else { return };
        let dir = std::path::Path::new(&dir);
        let height = std::env::var("VICTORY_PANEL_SHOT_HEIGHT").ok().and_then(|v| v.parse().ok()).unwrap_or(1080);
        let pct = ui_scale(height);
        let shot = |name: &str, canvas: &Canvas, h: u32| {
            let (w, pitch) = (canvas.width as usize, canvas.width as usize * 4);
            let picture = canvas.pack(DXGI_FORMAT_R8G8B8A8_UNORM, pitch).expect("packed");
            let mut ppm = format!("P6
{w} {h}
255
").into_bytes();
            for y in 0..h as usize {
                for x in 0..w {
                    ppm.extend_from_slice(&picture[y * pitch + x * 4..y * pitch + x * 4 + 3]);
                }
            }
            std::fs::write(dir.join(format!("{name}.ppm")), ppm).unwrap();
        };
        let history: Vec<Vec<f32>> = (0..GRAPHS).map(|g| (0..HISTORY).map(|i| 0.5 + 0.4 * ((i + g * 40) as f32 / 17.0).sin()).collect()).collect();
        let (canvas, drawn) = render_stats(&rows(&fullest(), ALL), Some(&history), pct).expect("a picture");
        shot("panel-fullest", &canvas, drawn);
        let mut c = [0.0; COUNTERS];
        (c[1], c[3], c[10]) = (4000.0, 1200.0, 3120.0);
        let usual = Numbers {
            ms: 36.4,
            worst: 52.0,
            c,
            pc: Pc { cpu_game: 31.0, cpu_pc: 44.0, free: 14 << 30, total: 32 << 30, commit_left: 21 << 30 },
            private: 11 << 30,
            budget: 11 << 30,
            used: 6 << 30,
            shared: 1 << 30,
            build: "v2026.11.30.01-4".to_owned(),
            scene: Some([1707, 960]),
            output: [2560, 1440],
            upscaler: upscaler(Some(("quality", Some('K')))),
            framegen: generated(27.5, crate::streamline::FramegenReading::Dlss(Some(2))),
            rays: ("OFF", false),
            specs: ["CPU AMD RYZEN 7 7800X3D 8-CORE", "CPU 4.85 GHZ  16 THREADS", "RAM 32 GB  6000 MT/S  2 STICKS", "GPU GEFORCE RTX 5070  12 GB"].map(str::to_owned).to_vec(),
            ..fullest()
        };
        let (canvas, drawn) = render_stats(&rows(&usual, Parts { cost: false, ..ALL }), Some(&history), pct).expect("a picture");
        shot("panel-usual", &canvas, drawn);
        let lines: Vec<String> = super::super::menu::warmup_notice(120);
        let kind = Kind::Notice(lines.iter().map(|l| l.len() as u32).max().unwrap().min(NOTICE_COLUMNS), lines.len() as u32);
        let canvas = render_notice(&lines, kind, pct).expect("a picture");
        shot("notice", &canvas, canvas.height);
        let sample = Sample { fps: 20.0, ms: 50.0, gpu_ms: 46.0, wait_ms: 1.0, budget: 10.0, vram: 9.9, rays: true, dlss: Some("quality"), making: 40, dropped: 12.0, ..Sample::default() };
        let mut lines = advice(&sample);
        lines.extend(FIRST_START.map(str::to_owned));
        let (canvas, drawn) = render_advisor(&lines, pct).expect("a picture");
        shot("advisor", &canvas, drawn);
    }

    /// A box in the corner keeps its margin, and stays in a picture smaller than it.
    #[test]
    fn a_corner_box_stays_in_the_picture() {
        assert_eq!(corner(100, (264, 400), (1920, 1080)), (10, 10));
        assert_eq!(corner(275, (726, 1100), (3840, 2160)), (28, 28));
        assert_eq!(corner(100, (264, 400), (268, 300)), (4, 0));
    }
}
