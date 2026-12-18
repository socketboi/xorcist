//! The benchmark record (`XORCIST_BENCH_CSV=<file>`): one CSV row for every
//! title frame the host presents, written by a thread of its own.
//!
//! Why: the periodic log lines are averages over a second or five, and most
//! of their counters are swapped to zero as they are printed, so a 300 ms
//! hitch in a two-minute route is a tenth of one average and nothing says
//! which frame it was. A fly-through benchmark needs the frame itself: how
//! long it took, where the time went (the title, the layer's preparing, the
//! card, the swap chain), what the texture queue and pipeline makers were
//! doing, and where on the route the outside tool had the camera (its tags,
//! `crate::remote`). The earlier file had four columns (frame, elapsed,
//! interval, draws); this one keeps its switch, its refusal to overwrite a
//! file (`File::create_new`), and its place in the frame meter
//! (`host/frame_log.rs` builds the row), and adds the rest.
//!
//! Cost. With the switch unset nothing here runs: [`get`] is one acquire load
//! of a `OnceLock` and a branch, the title Present guard ([`TitlePresent`])
//! is `None`, and the host Present call is not timed. The producers whose
//! stores only the record reads (the submission's wait before preparing,
//! the texture pass's time and census pace, the census's last three places,
//! the cached video memory readings, the room test's last answer, the open
//! idle stretch) ask [`on`] first, one relaxed load and a branch each. What
//! still runs with the switch unset: the swapped counters' `take` (one add
//! a swap, on the present thread once a second), and the card meter (on by
//! default) keeping the title's Present count beside each timestamp pair it
//! queues, one relaxed load under the lock it already takes. With it set the
//! present thread reads about a hundred relaxed atomics per row and hands a
//! plain `Copy` row (under 1 KiB) to `SyncSender::try_send`. Formatting and
//! `WriteFile` happen on the `xorcist-bench` thread. That thread never blocks
//! on the channel: it sleeps ([`SLEEP`]) and drains with `try_recv`, because
//! a receiver parked in `recv_timeout` makes every `try_send` take the
//! waker path, an unpark syscall on the present thread every frame. A full
//! channel (the writer behind by [`ROWS_QUEUED`] rows) drops the row and
//! counts it (`rows_lost`; `host_row` shows the gap). The file is flushed
//! every [`FLUSH_EVERY`] and when the presenter is dropped; the title exits
//! without our destructors, so the last quarter of a second may be lost.
//!
//! The bench is set up once, from the frame meter's constructor on the
//! present thread ([`init`]); every other caller only asks [`get`]. A hook
//! that set it up itself could run `File::create_new` and a thread spawn
//! under one of the texture queue's locks.
//!
//! Deltas. A column marked Δ is the difference between the source's
//! monotonic total now and at the last row. Several sources are counters
//! the periodic lines swap to zero; `crate::host`'s `take` keeps a running
//! total of what each swap took, so `taken + current` only grows (see its
//! notes, and the exception of `PREPARING`, which submitting threads also
//! decrement). The difference is taken with wrapping arithmetic and read as
//! signed: a total that went back (a decrement landed between two rows)
//! writes 0 and keeps the earlier total as the base, so the next row is not
//! a huge number and nothing is counted twice ([`deltas`]). Nothing here can
//! overflow-panic in a debug build.
//!
//! Units: ms columns have three decimals; MB is 10^6 bytes with one decimal;
//! counts are integers; the tags are the tool's f32 as given. An empty cell
//! is "not known on this row": not sampled on this row (process memory every
//! [`PROCESS_EVERY`]th row, system memory every [`SYSTEM_EVERY`]th), no tags
//! yet, a source that is off (the card meter with `XORCIST_CARD_METER=0`),
//! or a column reserved for the record's second phase (`PHASE_TWO`), which
//! is in the header from the start so the header never changes.
//!
//! The columns, in order. Δ: since the previous row. Gauge: the value at the
//! row. The row is built in the host Present of title Present `present`,
//! after the swap chain's `Present` returned.
//!
//! | Column | Unit | Meaning | Source |
//! |---|---|---|---|
//! | present | count | the title's Present number: the join key | `queue.rs` `FRAMES` as counted in that Present, passed to `Host::present_placed` as `frame` |
//! | host_row | count | this file's row number, from 1; `present` jumping while `host_row` does not means title Presents that never reached the host Present | [`Bench`]'s row counter |
//! | pace_frame | count | the frame counter the texture queue and pipeline waits use | `crate::frame::current()` |
//! | unix_us | µs since the Unix epoch | when the row was built; one `SystemTime` read per run plus the monotonic clock since | bench epoch |
//! | elapsed_ms | ms | since the bench was set up | `Instant` in the frame meter |
//! | frame_ms | ms | since the previous row: the interval of host Presents of rendered frames (generated frames are not rows). With `XORCIST_PRESENT_ASIDE=1` or `XORCIST_PRESENT_QUEUE=1`: the interval of hand-offs to the `xorcist-present` thread, not of the swap chain's Presents | the same |
//! | present_call_ms | ms | this row's host Present: from before the frame-generation present hooks to after `fsr::presented`, the swap chain's `Present` (and a retry) between. With `XORCIST_PRESENT_ASIDE=1` or `XORCIST_PRESENT_QUEUE=1` the `Present` runs later on the `xorcist-present` thread, and this times only the hand-off to it | `Host::present_placed` |
//! | present_status | 0/1/2/3 | 0 `S_OK`; 1 refused with tearing allowed, then `S_OK` from the retry; 2 refused (and the retry too, if any); 3 a success code other than `S_OK` (from the first call or the retry), such as `DXGI_STATUS_OCCLUDED`: not refused, and maybe not shown. With `XORCIST_PRESENT_ASIDE=1` or `XORCIST_PRESENT_QUEUE=1` always 0: the thread's `Present` result does not reach the row | the `Present` results |
//! | rows_lost | count, Δ | rows dropped because the writer was behind | [`Bench`] |
//! | tag_present | count | the title Present at which the tag record below was first taken: of the records taken, the newest taken at or before `present` (also on the asynchronous line, where the title may have taken newer ones by the time the row is built). `present` − tag_present is how many Presents the tool has not written for | `crate::remote::tags` |
//! | tag_seg | u32 | the tool's segment id | remote block 0x1FC4 |
//! | tag_x, tag_y, tag_z | f32 | the tool's position, its own units | 0x1FC8, 0x1FCC, 0x1FD0 |
//! | tag_heading | f32 | as the tool gave it (degrees recommended) | 0x1FD4 |
//! | tag_speed | f32 | as the tool gave it (its units a second) | 0x1FD8 |
//! | tag_spare | f32 | as the tool gave it (height above ground recommended) | 0x1FDC |
//! | tag_seq | u32 | the tags_seq of the record taken; unchanged between rows means the tool did not write | 0x1FC0 |
//! | title_presents | count, Δ | title Present calls entered | [`TitlePresent`] |
//! | title_interval_ms | ms, Δ | sum of the intervals between consecutive title Present entries, each booked at the later entry | [`TitlePresent`] |
//! | title_in_present_ms | ms, Δ | time title threads spent inside title Presents, entry to return, booked at return (on the synchronous line the row is built inside Present `present`, so this is the Presents before it) | [`TitlePresent`] |
//! | submit_before_prep_ms | ms, Δ | from a submission's call into the host's submit to where its preparing starts: the submission lock's wait plus the steps before the preparing, among them the idle sweep and the settles and waits for flights made there, whose waits for the card are also in settle_ms and waited_card_ms (do not add them); summed over submitting threads | `host.rs` `SUBMIT_BEFORE_PREP_US` |
//! | prep_ms | ms, Δ | the layer preparing submissions, summed over submitting threads, settle waits excluded | `SUBMISSION_US[0]` |
//! | copies_ms, copies_mb | ms, MB, Δ | title memory copied into host copies while preparing | `PREPARING[0]`, `[1]` |
//! | tex_refresh_ms, tex_refresh_read_mb | ms, MB, Δ | texture refreshes at submission (table-path textures, movie planes); MB is bytes read and hashed, not uploaded. NOT the bindless pass: that is tex_pass_ms | `PREPARING[2]`, `[3]` |
//! | copyback_ms, copyback_mb | ms, MB, Δ | shader-written ranges compared and copied back to title memory; MB is bytes that differed | `COPY_BACK[0]`, `[1]` |
//! | worked_ms | ms, Δ | the submission-lock holder's own work (overlaps prep_ms, which sums all threads) | `host.rs` `worked()` |
//! | waited_card_ms | ms, Δ | wall time layer threads stood on our fence for the card, settle_ms included. NOT the card's time | `SUBMISSION_US[1]` |
//! | card_idle_ms | ms, Δ | the card had nothing of ours queued; booked when the idle stretch ends (the next send), so possibly a row late | `CARD_CLOCK_US[0]` |
//! | card_idle_behind_ms | ms, Δ | the part of card_idle_ms while the submitting thread was working | `CARD_CLOCK_US[1]` |
//! | card_idle_open_ms | ms | an idle stretch still open at the row: how long the card has had nothing of ours so far, as the clock's watcher saw it; 0 when none is open (and without the card clock) | `host.rs` `IDLE_SINCE_US` |
//! | settles | count, Δ | times a submitting thread stood until the card ran what was sent ahead (only with the late line) | `LATE_STATS[1]` |
//! | settle_ms | ms, Δ | their wait for the card: part of waited_card_ms, not beside it | `LATE_STATS[12]` |
//! | card_lists_ms, card_lists | ms, count, Δ | the card's own time (timestamps) in the title's lists and our present copies, booked when read, about one second after they ran; see card_read_upto_present | `cardmeter` `TOTALS[4]`, `[5]` |
//! | card_sync_ms | ms, Δ | the card's time in our lists that bring card copies up to date, booked the same way | `TOTALS[0]` |
//! | card_check_ms | ms, Δ | the card's time in our compare lists, booked the same way | `TOTALS[2]` |
//! | card_read_upto_present | count | every timed list recorded while the title's Present count was below this has been read: a row's card ms are of lists recorded with the count from the previous row's value up to this one (a list recorded at count n is made for Present n + 1) | `cardmeter` `READ_UPTO` |
//! | draws | count, Δ | draws run on the host | `draw::drawn()` |
//! | dispatches | count, Δ | dispatches run on the host | `draw::dispatched()` |
//! | dropped | count, Δ | draws, dispatches and mesh dispatches recorded and not run, for any reason | `draw::dropped_all()` |
//! | drop_not_made, drop_refused, drop_left_out, drop_bind, drop_other | count, Δ | phase 2, empty: dropped by reason | (reserved) |
//! | pipe_queued | count | host pipelines queued and not made yet | `pipeline::making()` |
//! | pipe_made, pipe_made_ms | count, ms, Δ | host pipelines created (counted before create when there is no library, whose time is then not added); the ms are from the library lookup to the pipeline made, the waits for the library's locks and turns and a failed load included: not the driver's compile time alone | `library::MADE`, `MAKE_US` |
//! | pipe_loaded, pipe_loaded_ms | count, ms, Δ | host pipelines loaded from the pipeline library; the ms from the lookup to the load done, the library's lock waits included | `library::LOADED`, `LOAD_US` |
//! | pipe_wait_ms, pipe_waits_without_pipeline | ms, count, Δ | phase 2, empty | (reserved) |
//! | compile_put_off | count, Δ | driver compiles refused for the PC's memory (their draws drop until made later) | `memguard::refused_all()` |
//! | shader_misses, shader_hits | count, Δ | shader translations not found / found in the cache (misses counted only with a cache dir) | `shader_cache::counts()` |
//! | tex_pass_ms, tex_passes | ms, count, Δ | the bindless texture pass (textures picked by index) on title recording threads, from entry to its end; passes that returned early are not timed | `draw.rs` `TEX_PASS` |
//! | tex_census_pace | count | pace_frame of the pass whose census gave the gauges below; one or zero behind pace_frame is normal, more means they are stale. Each gauge is of that pass or a later one, but passes on several threads can interleave their stores, so the gauges of one row may come from two censuses a moment apart (the late counts then need not add up within tex_due) | `draw.rs` `HEAP_TEXTURES_CENSUS_PACE` |
//! | tex_queue | count | slots in the texture queue | `HEAP_TEXTURES_QUEUE[0]` |
//! | tex_due | count | of them due now, re-looks of shown slots included; a slot held for card room is not due before its hold's frame, unless a shader sampled it lately: the pass then takes it early and counts it here | `[1]` |
//! | tex_due_layer_late | count | due, not uploaded since their last write, no look found their memory missing: waiting on the layer | `[6]` |
//! | tex_due_title_late | count | due, not uploaded since their last write, a look found their memory not mapped: waiting on the title | `[7]` |
//! | tex_held_now | count | slots held back for card room and not due: still queued with the write they were held as, their hold's frame not reached (slots written again, gone, or past that frame are not counted, nor those the pass took early for a shader having sampled them lately, which are in tex_due; a census taken without a pass wakes none and counts those here) | `[8]` |
//! | tex_queue_title_mem | count | slots in the whole queue (due or not) looked at, never uploaded, memory not there | `[2]` |
//! | tex_partial | count | slots uploaded in part | `[3]` |
//! | tex_oldest_due_frames | pace frames | since the write of the oldest due slot not uploaded whole | `[4]` |
//! | tex_uploaded, tex_uploaded_mb | count, MB, Δ | bindless texture uploads. With `XORCIST_UPLOAD_AHEAD=1` a slot handed to the copy queue counts at the hand-off, and its upload time is in neither tex_pass_ms nor the card columns | `HEAP_TEXTURES`, `HEAP_TEXTURE_BYTES` |
//! | tex_served_first_look | count, Δ | slots served (recorded in the pass's list) for the first time since their last write, at their first look. With `XORCIST_UPLOAD_AHEAD=1` a slot handed to the copy queue counts at the hand-off, before its copy has run | `descriptor::host::SERVED[0]` |
//! | tex_served_first_look_due_frames | pace frames, Δ | summed over those: frames after they were due (time held for room is not in it: holds move the due frame) | `SERVED[1]` |
//! | tex_served_after_absent | count, Δ | slots served for the first time after looks found their memory not there | `SERVED[3]` |
//! | tex_served_after_absent_write_frames | pace frames, Δ | summed over those: frames since their write | `SERVED[4]` |
//! | tex_held_room, tex_held_room_mb, tex_pass_cut, tex_pass_left | count, MB, Δ | phase 2, empty | (reserved) |
//! | tex_let_go, tex_let_go_mb | count, MB, Δ | host texture copies let go: idle, streamed out, under pressure, and by slot eviction (`XORCIST_SLOT_EVICT`, whose time is not in idle_let_go_ms) | `resource::KINDS[2]`, `[3]` |
//! | tex_remade, tex_remade_mb | count, MB, Δ | of those, made again later | `KINDS[4]`, `[5]` |
//! | tex_made | count, Δ | host texture copies made | `KINDS[6]` |
//! | tex_streamed_out | count, Δ | made slots found unmapped and made null: the title took the memory away | `descriptor::host::STALE[4]` |
//! | lvl_left_empty | count, Δ | uploads that left a held level without tiles (levels on demand only) | `tiles::STATS[9]` |
//! | lvl_requeued | count, Δ | uploads recorded again for such a level, plus slots re-queued for it: mixed units, a count of activity only | `tiles::STATS[10]` |
//! | vram_used_mb | MB | the card's memory this process uses, at the last `video_memory()` call on any thread | `host.rs` `VIDEO_MEMORY[1]` |
//! | vram_age_ms | ms (integer) | how old the vram and shared readings are | `VIDEO_MEMORY_AT` |
//! | vram_budget_mb | MB | the system's budget for the card's memory, before `XORCIST_VRAM_BUDGET_MB` | `VIDEO_MEMORY[0]` |
//! | shared_used_mb, shared_budget_mb | MB | the PC's memory shared with the card: in use, budget | `VIDEO_MEMORY[2]`, `[3]` |
//! | tex_line_mb | MB | the line the texture room test weighs against (after face headroom), for the capped budget; empty under `XORCIST_TEXTURE_BUDGET_MB` | `resource::texture_line` |
//! | tex_weighed_mb | MB | what the room test weighed against that line at its last asking (use less free texture blocks plus room kept); empty when that asking answered without weighing (below the floor, a byte limit) or was more than 0.1 s before the row | `resource::ROOM_WEIGHED` |
//! | room | 0/1 | the room test's answer at its last asking, on any thread: 1 new host texture copies may be made; empty when that asking was more than 0.1 s before the row | `resource::ROOM_ASKED` |
//! | host_tex_copies_mb | MB | host texture copies alive plus tiles given to levels on demand | `KINDS[1]` + `tiles::given_total()` |
//! | title_copies_mb | MB | title memory copied into live host copies | `shadow::live_copies()[1]` |
//! | staging_mb | MB | staging buffers alive | `texture::live_staging_bytes()` |
//! | proc_private_mb, proc_ws_mb | MB | private commit, working set; every 16th row | `K32GetProcessMemoryInfo` |
//! | sys_avail_phys_mb, sys_commit_left_mb, sys_commit_limit_mb | MB | free RAM, commit left under the current limit, the current limit (no pagefile growth); every 32nd row | `GlobalMemoryStatusEx` |
//! | host_pressured | 0/1 | the layer's PC-memory pressure flag | `residency::pressured()` |
//! | upload_refused | 0/1 | uploads held after an allocation failure | `residency::upload_refused()` |
//! | alloc_failed | count, Δ | phase 2, empty | (reserved) |
//! | idle_let_go_runs, idle_let_go_ms | count, ms, Δ | runs of the idle let-go of host texture copies and their time (part of the sweep, not all of it; slot eviction after it not included) | `resource::SWEPT_US[0]`, `[1]` |
//! | events_lost | count, Δ | phase 2, empty | (reserved) |

// The row is built by the host's frame meter, which other platforms lack.
#![cfg_attr(not(windows), allow(dead_code))]

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Rows the channel holds before a row is dropped.
pub(crate) const ROWS_QUEUED: usize = 1024;
/// How long the writer sleeps between drains.
pub(crate) const SLEEP: Duration = Duration::from_millis(50);
/// How often the writer flushes the file.
pub(crate) const FLUSH_EVERY: Duration = Duration::from_millis(250);
/// Process memory is read on every this many rows.
pub(crate) const PROCESS_EVERY: u64 = 16;
/// System memory is read on every this many rows.
pub(crate) const SYSTEM_EVERY: u64 = 32;

/// How a column's value is written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fmt {
    /// An integer as it is.
    Int,
    /// Microseconds, written as ms with three decimals.
    Us,
    /// Nanoseconds, written as ms with three decimals (rounded to the µs).
    Ns,
    /// Bytes, written as MB (10^6 bytes) with one decimal.
    Mb,
    /// The bits of an f32, written as the f32.
    F32,
}

/// Whether a column is the value at the row or the change since the last.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// The value at the row.
    G,
    /// The difference of a monotonic total since the previous row ([`deltas`]).
    D,
}

macro_rules! columns {
    ($($id:ident $name:literal $fmt:ident $kind:ident,)*) => {
        /// A column of the row, by place. (The phase-2 columns, [`PHASE_TWO`],
        /// are in the header and never set yet.)
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[allow(dead_code)]
        #[repr(usize)]
        pub(crate) enum C {
            $($id,)*
        }
        /// Every column: name, format, kind; in the order of the file.
        pub(crate) const COLUMNS: &[(&str, Fmt, Kind)] = &[$(($name, Fmt::$fmt, Kind::$kind),)*];
    };
}

columns! {
    Present "present" Int G,
    HostRow "host_row" Int G,
    PaceFrame "pace_frame" Int G,
    UnixUs "unix_us" Int G,
    ElapsedMs "elapsed_ms" Ns G,
    FrameMs "frame_ms" Ns G,
    PresentCallMs "present_call_ms" Us G,
    PresentStatus "present_status" Int G,
    RowsLost "rows_lost" Int D,
    TagPresent "tag_present" Int G,
    TagSeg "tag_seg" Int G,
    TagX "tag_x" F32 G,
    TagY "tag_y" F32 G,
    TagZ "tag_z" F32 G,
    TagHeading "tag_heading" F32 G,
    TagSpeed "tag_speed" F32 G,
    TagSpare "tag_spare" F32 G,
    TagSeq "tag_seq" Int G,
    TitlePresents "title_presents" Int D,
    TitleIntervalMs "title_interval_ms" Us D,
    TitleInPresentMs "title_in_present_ms" Us D,
    SubmitBeforePrepMs "submit_before_prep_ms" Us D,
    PrepMs "prep_ms" Us D,
    CopiesMs "copies_ms" Us D,
    CopiesMb "copies_mb" Mb D,
    TexRefreshMs "tex_refresh_ms" Us D,
    TexRefreshReadMb "tex_refresh_read_mb" Mb D,
    CopybackMs "copyback_ms" Us D,
    CopybackMb "copyback_mb" Mb D,
    WorkedMs "worked_ms" Us D,
    WaitedCardMs "waited_card_ms" Us D,
    CardIdleMs "card_idle_ms" Us D,
    CardIdleBehindMs "card_idle_behind_ms" Us D,
    CardIdleOpenMs "card_idle_open_ms" Us G,
    Settles "settles" Int D,
    SettleMs "settle_ms" Us D,
    CardListsMs "card_lists_ms" Us D,
    CardLists "card_lists" Int D,
    CardSyncMs "card_sync_ms" Us D,
    CardCheckMs "card_check_ms" Us D,
    CardReadUptoPresent "card_read_upto_present" Int G,
    Draws "draws" Int D,
    Dispatches "dispatches" Int D,
    Dropped "dropped" Int D,
    DropNotMade "drop_not_made" Int D,
    DropRefused "drop_refused" Int D,
    DropLeftOut "drop_left_out" Int D,
    DropBind "drop_bind" Int D,
    DropOther "drop_other" Int D,
    PipeQueued "pipe_queued" Int G,
    PipeMade "pipe_made" Int D,
    PipeMadeMs "pipe_made_ms" Us D,
    PipeLoaded "pipe_loaded" Int D,
    PipeLoadedMs "pipe_loaded_ms" Us D,
    PipeWaitMs "pipe_wait_ms" Us D,
    PipeWaitsWithoutPipeline "pipe_waits_without_pipeline" Int D,
    CompilePutOff "compile_put_off" Int D,
    ShaderMisses "shader_misses" Int D,
    ShaderHits "shader_hits" Int D,
    TexPassMs "tex_pass_ms" Us D,
    TexPasses "tex_passes" Int D,
    TexCensusPace "tex_census_pace" Int G,
    TexQueue "tex_queue" Int G,
    TexDue "tex_due" Int G,
    TexDueLayerLate "tex_due_layer_late" Int G,
    TexDueTitleLate "tex_due_title_late" Int G,
    TexHeldNow "tex_held_now" Int G,
    TexQueueTitleMem "tex_queue_title_mem" Int G,
    TexPartial "tex_partial" Int G,
    TexOldestDueFrames "tex_oldest_due_frames" Int G,
    TexUploaded "tex_uploaded" Int D,
    TexUploadedMb "tex_uploaded_mb" Mb D,
    TexServedFirstLook "tex_served_first_look" Int D,
    TexServedFirstLookDueFrames "tex_served_first_look_due_frames" Int D,
    TexServedAfterAbsent "tex_served_after_absent" Int D,
    TexServedAfterAbsentWriteFrames "tex_served_after_absent_write_frames" Int D,
    TexHeldRoom "tex_held_room" Int D,
    TexHeldRoomMb "tex_held_room_mb" Mb D,
    TexPassCut "tex_pass_cut" Int D,
    TexPassLeft "tex_pass_left" Int D,
    TexLetGo "tex_let_go" Int D,
    TexLetGoMb "tex_let_go_mb" Mb D,
    TexRemade "tex_remade" Int D,
    TexRemadeMb "tex_remade_mb" Mb D,
    TexMade "tex_made" Int D,
    TexStreamedOut "tex_streamed_out" Int D,
    LvlLeftEmpty "lvl_left_empty" Int D,
    LvlRequeued "lvl_requeued" Int D,
    VramUsedMb "vram_used_mb" Mb G,
    VramAgeMs "vram_age_ms" Int G,
    VramBudgetMb "vram_budget_mb" Mb G,
    SharedUsedMb "shared_used_mb" Mb G,
    SharedBudgetMb "shared_budget_mb" Mb G,
    TexLineMb "tex_line_mb" Mb G,
    TexWeighedMb "tex_weighed_mb" Mb G,
    Room "room" Int G,
    HostTexCopiesMb "host_tex_copies_mb" Mb G,
    TitleCopiesMb "title_copies_mb" Mb G,
    StagingMb "staging_mb" Mb G,
    ProcPrivateMb "proc_private_mb" Mb G,
    ProcWsMb "proc_ws_mb" Mb G,
    SysAvailPhysMb "sys_avail_phys_mb" Mb G,
    SysCommitLeftMb "sys_commit_left_mb" Mb G,
    SysCommitLimitMb "sys_commit_limit_mb" Mb G,
    HostPressured "host_pressured" Int G,
    UploadRefused "upload_refused" Int G,
    AllocFailed "alloc_failed" Int D,
    IdleLetGoRuns "idle_let_go_runs" Int D,
    IdleLetGoMs "idle_let_go_ms" Us D,
    EventsLost "events_lost" Int D,
}

/// Columns in the header now and written empty until the record's second
/// phase fills them. (Named for the tests and the table until then.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PHASE_TWO: [C; 13] = [
    C::DropNotMade,
    C::DropRefused,
    C::DropLeftOut,
    C::DropBind,
    C::DropOther,
    C::PipeWaitMs,
    C::PipeWaitsWithoutPipeline,
    C::TexHeldRoom,
    C::TexHeldRoomMb,
    C::TexPassCut,
    C::TexPassLeft,
    C::AllocFailed,
    C::EventsLost,
];

// A row's known cells are one bit each in a u128.
const _: () = assert!(COLUMNS.len() <= 128);

/// The header line, without its line end.
pub(crate) fn header() -> String {
    COLUMNS.iter().map(|&(name, ..)| name).collect::<Vec<_>>().join(",")
}

/// One row: a value and whether it is known, by column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Row {
    values: [u64; COLUMNS.len()],
    known: u128,
}

impl Row {
    /// Every cell empty.
    pub(crate) const EMPTY: Row = Row { values: [0; COLUMNS.len()], known: 0 };

    pub(crate) fn set(&mut self, c: C, value: u64) {
        self.put_at(c as usize, value);
    }

    /// Sets `c`, or empties it with `None`.
    pub(crate) fn set_opt(&mut self, c: C, value: Option<u64>) {
        match value {
            Some(value) => self.set(c, value),
            None => self.clear_at(c as usize),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn get(&self, c: C) -> Option<u64> {
        self.get_at(c as usize)
    }

    fn get_at(&self, i: usize) -> Option<u64> {
        ((self.known >> i) & 1 != 0).then(|| self.values[i])
    }

    fn put_at(&mut self, i: usize, value: u64) {
        self.values[i] = value;
        self.known |= 1 << i;
    }

    fn clear_at(&mut self, i: usize) {
        self.values[i] = 0;
        self.known &= !(1 << i);
    }
}

/// Turns the Δ columns of `cur` (monotonic totals) into the change since
/// `prev`, and moves `prev` on. A total that went back writes 0 and keeps
/// `prev` (a decrement landed between rows; the base stays the larger
/// total, so nothing is counted twice). A total with no earlier one writes
/// empty and becomes the base. Gauges are left as they are.
pub(crate) fn deltas(cur: &mut Row, prev: &mut Row) {
    for (i, &(_, _, kind)) in COLUMNS.iter().enumerate() {
        if kind != Kind::D {
            continue;
        }
        let Some(now) = cur.get_at(i) else {
            continue;
        };
        match prev.get_at(i) {
            Some(before) => {
                let change = now.wrapping_sub(before) as i64;
                if change >= 0 {
                    prev.put_at(i, now);
                    cur.put_at(i, change as u64);
                } else {
                    cur.put_at(i, 0);
                }
            }
            None => {
                prev.put_at(i, now);
                cur.clear_at(i);
            }
        }
    }
}

/// `row` as one CSV line, line end included, appended to `out`.
pub(crate) fn format_row(row: &Row, out: &mut String) {
    use std::fmt::Write as _;
    for (i, &(_, fmt, _)) in COLUMNS.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let Some(v) = row.get_at(i) else {
            continue;
        };
        let ms = |us: u64| (us / 1000, us % 1000);
        let _ = match fmt {
            Fmt::Int => write!(out, "{v}"),
            Fmt::Us => {
                let (whole, part) = ms(v);
                write!(out, "{whole}.{part:03}")
            }
            Fmt::Ns => {
                let (whole, part) = ms(v / 1000 + u64::from(v % 1000 >= 500));
                write!(out, "{whole}.{part:03}")
            }
            Fmt::Mb => {
                let tenths = v / 100_000 + u64::from(v % 100_000 >= 50_000);
                write!(out, "{}.{}", tenths / 10, tenths % 10)
            }
            Fmt::F32 => write!(out, "{}", f32::from_bits(v as u32)),
        };
    }
    out.push('\n');
}

/// What the bench and its writer share.
#[derive(Default)]
struct Shared {
    /// Rows the channel refused (full, or the writer gone).
    lost: AtomicU64,
    /// Flushes asked for, and the last one done.
    asked: AtomicU64,
    done: AtomicU64,
    /// The writer is to finish; the writer has finished.
    stop: AtomicBool,
    gone: AtomicBool,
}

/// An open record: the file's writer thread and the run's clock.
pub(crate) struct Bench {
    /// The run's clock: an `Instant` and the Unix µs it stands for (one
    /// `SystemTime` read).
    epoch: Instant,
    epoch_unix_us: u64,
    rows: SyncSender<Row>,
    /// Rows built so far ([`Bench::next_row`]), kept here so a second
    /// frame meter (the presenter made again) goes on counting.
    built: AtomicU64,
    shared: Arc<Shared>,
    writer: std::thread::Thread,
    joined: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Bench {
    /// Creates `path` (never over an existing file), writes the header and
    /// starts the writer; `now` is the run's clock's start.
    pub(crate) fn start(path: &Path, now: Instant) -> io::Result<Bench> {
        let mut file = BufWriter::with_capacity(1 << 20, File::create_new(path)?);
        file.write_all(header().as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        let (rows, received) = std::sync::mpsc::sync_channel(ROWS_QUEUED);
        let shared = Arc::new(Shared::default());
        let theirs = shared.clone();
        let shown = path.display().to_string();
        let joined = std::thread::Builder::new()
            .name("xorcist-bench".into())
            .spawn(move || write_rows(received, file, &theirs, &shown))?;
        let epoch_unix_us = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as u64);
        Ok(Bench {
            epoch: now,
            epoch_unix_us,
            rows,
            built: AtomicU64::new(0),
            shared,
            writer: joined.thread().clone(),
            joined: Mutex::new(Some(joined)),
        })
    }

    /// The run's clock: µs from its start to `at` (0 before it).
    pub(crate) fn micros(&self, at: Instant) -> u64 {
        at.saturating_duration_since(self.epoch).as_micros() as u64
    }

    /// `at` in Unix µs.
    pub(crate) fn unix_us(&self, at: Instant) -> u64 {
        self.epoch_unix_us.saturating_add(self.micros(at))
    }

    /// The clock's start.
    pub(crate) fn epoch(&self) -> Instant {
        self.epoch
    }

    /// The next row's number, from 1.
    pub(crate) fn next_row(&self) -> u64 {
        self.built.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Rows lost so far: a monotonic total.
    pub(crate) fn lost(&self) -> u64 {
        self.shared.lost.load(Ordering::Relaxed)
    }

    /// Hands `row` to the writer without waiting; counted as lost when the
    /// writer is behind or gone.
    pub(crate) fn send(&self, row: Row) {
        match self.rows.try_send(row) {
            Ok(()) => {}
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.shared.lost.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Asks the writer to write what it holds and flush, and waits for it
    /// up to `wait`; true when it did.
    pub(crate) fn flush(&self, wait: Duration) -> bool {
        let asked = self.shared.asked.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        self.writer.unpark();
        let began = Instant::now();
        loop {
            if self.shared.done.load(Ordering::Acquire) == asked {
                return true;
            }
            if self.shared.gone.load(Ordering::Acquire) || began.elapsed() >= wait {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.writer.unpark();
        let joined = self.joined.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(joined) = joined {
            let _ = joined.join();
        }
    }
}

/// The writer thread: sleeps, drains the channel without blocking on it,
/// formats and writes, and flushes every [`FLUSH_EVERY`] or when asked. On
/// a write error it warns once and ends; the channel's sender then counts
/// every row as lost.
fn write_rows(rows: Receiver<Row>, mut file: BufWriter<File>, shared: &Shared, path: &str) {
    let mut line = String::with_capacity(4096);
    let mut flushed = Instant::now();
    let failed = |error: io::Error| {
        tracing::warn!(path, %error, "stopped writing the frame CSV");
        shared.gone.store(true, Ordering::Release);
    };
    loop {
        let asked = shared.asked.load(Ordering::Acquire);
        let stop = shared.stop.load(Ordering::Acquire);
        let mut ended = false;
        loop {
            match rows.try_recv() {
                Ok(row) => {
                    line.clear();
                    format_row(&row, &mut line);
                    if let Err(error) = file.write_all(line.as_bytes()) {
                        return failed(error);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    ended = true;
                    break;
                }
            }
        }
        let due = asked != shared.done.load(Ordering::Relaxed) || flushed.elapsed() >= FLUSH_EVERY;
        if stop || ended || due {
            if let Err(error) = file.flush() {
                return failed(error);
            }
            flushed = Instant::now();
            shared.done.store(asked, Ordering::Release);
        }
        if stop || ended {
            shared.gone.store(true, Ordering::Release);
            return;
        }
        std::thread::park_timeout(SLEEP);
    }
}

static ON: OnceLock<Option<Bench>> = OnceLock::new();

/// Whether the record is being written: set once its file is made, never
/// cleared.
static RUNNING: AtomicBool = AtomicBool::new(false);

/// Sets the bench up from `XORCIST_BENCH_CSV` (read once), the run's clock
/// starting at `now`. Called only from the frame meter's constructor on the
/// present thread; a second call returns what the first made.
pub(crate) fn init(now: Instant) -> Option<&'static Bench> {
    ON.get_or_init(|| {
        let path = std::env::var_os("XORCIST_BENCH_CSV").filter(|v| !v.is_empty())?;
        let path = Path::new(&path);
        match Bench::start(path, now) {
            Ok(bench) => {
                tracing::info!(
                    path = %path.display(),
                    columns = COLUMNS.len(),
                    "frame CSV: a row for every frame presented"
                );
                RUNNING.store(true, Ordering::Relaxed);
                #[cfg(windows)]
                if crate::asked_for!("XORCIST_BENCH_PROGRESS")
                    && let Err(error) = std::thread::Builder::new().name("xorcist-bench-progress".into()).spawn(|| {
                        loop {
                            std::thread::sleep(Duration::from_secs(1));
                            let frame = crate::frames_begun();
                            let fence_wait_us = crate::host::bench_fence_wait_us();
                            tracing::info!(frame, fence_wait_us, "frame CSV progress");
                        }
                    })
                {
                    tracing::warn!(%error, "cannot start frame CSV progress samples");
                }
                Some(bench)
            }
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "cannot create frame CSV");
                None
            }
        }
    })
    .as_ref()
}

/// The bench, once set up; `None` with the switch unset, before the frame
/// meter is made, or when the file could not be made.
pub(crate) fn get() -> Option<&'static Bench> {
    ON.get().and_then(Option::as_ref)
}

/// Whether the record is being written, for producers whose stores only
/// it reads (see the module's notes on cost): one relaxed load. False
/// before the frame meter is made, so a producer may miss the first moment
/// of a run; nothing is wrong for it, only not stored yet.
#[inline]
pub(crate) fn on() -> bool {
    RUNNING.load(Ordering::Relaxed)
}

/// Title Presents as the rows count them: entries, the intervals between
/// consecutive entries, and the time inside, all monotonic.
pub(crate) struct TitleClock {
    /// The last entry, in µs of the bench clock plus one (0: none yet).
    entered: AtomicU64,
    presents: AtomicU64,
    interval_us: AtomicU64,
    held_us: AtomicU64,
}

impl TitleClock {
    pub(crate) const fn new() -> TitleClock {
        TitleClock {
            entered: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            interval_us: AtomicU64::new(0),
            held_us: AtomicU64::new(0),
        }
    }

    /// A title Present entered at `now_us`.
    pub(crate) fn enter(&self, now_us: u64) {
        let at = now_us.saturating_add(1);
        let last = self.entered.swap(at, Ordering::Relaxed);
        if last != 0 {
            self.interval_us.fetch_add(at.saturating_sub(last), Ordering::Relaxed);
        }
        self.presents.fetch_add(1, Ordering::Relaxed);
    }

    /// A title Present entered at `entered_us` returned at `now_us`.
    pub(crate) fn leave(&self, entered_us: u64, now_us: u64) {
        self.held_us.fetch_add(now_us.saturating_sub(entered_us), Ordering::Relaxed);
    }

    /// Presents entered, µs of intervals, µs inside: monotonic totals.
    pub(crate) fn totals(&self) -> [u64; 3] {
        [&self.presents, &self.interval_us, &self.held_us].map(|a| a.load(Ordering::Relaxed))
    }
}

/// The title's Presents ([`TitlePresent`]).
pub(crate) static TITLE: TitleClock = TitleClock::new();

/// Held for the length of a title Present (`queue.rs`): counts it in
/// [`TITLE`]. `None`, and nothing done, while the bench is off.
pub(crate) struct TitlePresent {
    bench: &'static Bench,
    entered_us: u64,
}

impl TitlePresent {
    pub(crate) fn enter() -> Option<TitlePresent> {
        let bench = get()?;
        let entered_us = bench.micros(Instant::now());
        TITLE.enter(entered_us);
        Some(TitlePresent { bench, entered_us })
    }
}

impl Drop for TitlePresent {
    fn drop(&mut self) {
        TITLE.leave(self.entered_us, self.bench.micros(Instant::now()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_header_is_the_documented_column_list() {
        assert_eq!(
            header(),
            "present,host_row,pace_frame,unix_us,elapsed_ms,frame_ms,present_call_ms,\
             present_status,rows_lost,\
             tag_present,tag_seg,tag_x,tag_y,tag_z,tag_heading,tag_speed,tag_spare,tag_seq,\
             title_presents,title_interval_ms,title_in_present_ms,\
             submit_before_prep_ms,prep_ms,copies_ms,copies_mb,tex_refresh_ms,\
             tex_refresh_read_mb,copyback_ms,copyback_mb,\
             worked_ms,waited_card_ms,card_idle_ms,card_idle_behind_ms,card_idle_open_ms,\
             settles,settle_ms,\
             card_lists_ms,card_lists,card_sync_ms,card_check_ms,card_read_upto_present,\
             draws,dispatches,dropped,drop_not_made,drop_refused,drop_left_out,drop_bind,\
             drop_other,\
             pipe_queued,pipe_made,pipe_made_ms,pipe_loaded,pipe_loaded_ms,pipe_wait_ms,\
             pipe_waits_without_pipeline,\
             compile_put_off,shader_misses,shader_hits,\
             tex_pass_ms,tex_passes,tex_census_pace,tex_queue,tex_due,tex_due_layer_late,\
             tex_due_title_late,tex_held_now,\
             tex_queue_title_mem,tex_partial,tex_oldest_due_frames,tex_uploaded,tex_uploaded_mb,\
             tex_served_first_look,tex_served_first_look_due_frames,tex_served_after_absent,\
             tex_served_after_absent_write_frames,\
             tex_held_room,tex_held_room_mb,tex_pass_cut,tex_pass_left,tex_let_go,tex_let_go_mb,\
             tex_remade,tex_remade_mb,\
             tex_made,tex_streamed_out,lvl_left_empty,lvl_requeued,\
             vram_used_mb,vram_age_ms,vram_budget_mb,shared_used_mb,shared_budget_mb,\
             tex_line_mb,tex_weighed_mb,room,\
             host_tex_copies_mb,title_copies_mb,staging_mb,proc_private_mb,proc_ws_mb,\
             sys_avail_phys_mb,sys_commit_left_mb,sys_commit_limit_mb,host_pressured,\
             upload_refused,alloc_failed,\
             idle_let_go_runs,idle_let_go_ms,events_lost"
        );
        // Every column is in the module's table, by name.
        let docs = include_str!("bench.rs");
        for &(name, ..) in COLUMNS {
            assert!(
                docs.lines().any(|l| l.starts_with("//! | ") && l.contains(name)),
                "{name} is not in the doc table"
            );
        }
        // The enum and the list agree.
        assert_eq!(COLUMNS[C::EventsLost as usize].0, "events_lost");
        assert_eq!(COLUMNS[C::TagSeq as usize].0, "tag_seq");
        assert_eq!(COLUMNS.len(), C::EventsLost as usize + 1);
    }

    #[test]
    fn deltas_follow_totals_and_a_total_that_went_back_writes_zero() {
        let mut prev = Row::EMPTY;
        prev.set(C::Draws, 10);
        prev.set(C::PrepMs, 1_000);
        // Draws grow; prep is a taken total that a decrement pulled back
        // across the row; a gauge is left alone.
        let mut cur = Row::EMPTY;
        cur.set(C::Draws, 14);
        cur.set(C::PrepMs, 900);
        cur.set(C::TexQueue, 77);
        deltas(&mut cur, &mut prev);
        assert_eq!(cur.get(C::Draws), Some(4));
        assert_eq!(cur.get(C::PrepMs), Some(0), "no huge number");
        assert_eq!(cur.get(C::TexQueue), Some(77));
        assert_eq!(prev.get(C::PrepMs), Some(1_000), "the base stays the larger total");
        // The next row counts only what came after the earlier total.
        let mut next = Row::EMPTY;
        next.set(C::Draws, 20);
        next.set(C::PrepMs, 1_250);
        deltas(&mut next, &mut prev);
        assert_eq!(next.get(C::Draws), Some(6));
        assert_eq!(next.get(C::PrepMs), Some(250));
        // A wrapped total (a live counter that went under zero and came back)
        // still gives the small change.
        prev.set(C::CopiesMs, u64::MAX - 4);
        let mut wrapped = Row::EMPTY;
        wrapped.set(C::CopiesMs, 5);
        deltas(&mut wrapped, &mut prev);
        assert_eq!(wrapped.get(C::CopiesMs), Some(10));
        // A source first seen now has no base: empty, and becomes the base.
        let mut fresh = Row::EMPTY;
        fresh.set(C::CardListsMs, 5_000);
        let mut base = Row::EMPTY;
        deltas(&mut fresh, &mut base);
        assert_eq!(fresh.get(C::CardListsMs), None);
        assert_eq!(base.get(C::CardListsMs), Some(5_000));
    }

    #[test]
    fn cells_are_written_in_their_units_and_unknown_ones_empty() {
        let mut row = Row::EMPTY;
        row.set(C::Present, 42);
        row.set(C::ElapsedMs, 12_000_499);
        row.set(C::FrameMs, 1_500);
        row.set(C::PresentCallMs, 2_005);
        row.set(C::CopiesMb, 1_250_000);
        row.set(C::TagX, (-1.5f32).to_bits() as u64);
        let mut line = String::new();
        format_row(&row, &mut line);
        let cells: Vec<&str> = line.trim_end().split(',').collect();
        assert_eq!(cells.len(), COLUMNS.len());
        assert_eq!(cells[C::Present as usize], "42");
        assert_eq!(cells[C::ElapsedMs as usize], "12.000");
        assert_eq!(cells[C::FrameMs as usize], "0.002");
        assert_eq!(cells[C::PresentCallMs as usize], "2.005");
        assert_eq!(cells[C::CopiesMb as usize], "1.3");
        assert_eq!(cells[C::TagX as usize], "-1.5");
        assert_eq!(cells[C::HostRow as usize], "");
        assert!(line.ends_with('\n'));
    }

    #[test]
    fn the_writer_drains_and_flushes_and_never_overwrites_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.csv");
        let start = Instant::now();
        let bench = Bench::start(&path, start).unwrap();
        assert!(Bench::start(&path, start).is_err(), "create_new refuses an existing file");
        for n in 1..=3 {
            let mut row = Row::EMPTY;
            row.set(C::Present, n);
            bench.send(row);
        }
        assert!(bench.flush(Duration::from_secs(10)));
        let csv = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], header());
        assert!(lines[3].starts_with("3,"));
        assert_eq!(bench.lost(), 0);
        assert_eq!(bench.unix_us(start + Duration::from_micros(250)), bench.epoch_unix_us + 250);
        assert_eq!(bench.micros(start.checked_sub(Duration::from_millis(1)).unwrap_or(start)), 0);
        drop(bench);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), csv);
    }

    #[test]
    fn rows_past_a_full_channel_are_counted_lost_without_waiting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.csv");
        let bench = Bench::start(&path, Instant::now()).unwrap();
        // The writer drains every 50 ms; far more rows than the channel
        // holds go in at once, and none of the sends waits for it.
        let began = Instant::now();
        let sent = ROWS_QUEUED as u64 * 4;
        for n in 0..sent {
            let mut row = Row::EMPTY;
            row.set(C::Present, n);
            bench.send(row);
        }
        assert!(began.elapsed() < Duration::from_secs(5));
        assert!(bench.lost() > 0, "the channel filled");
        assert!(bench.flush(Duration::from_secs(10)));
        let written = std::fs::read_to_string(&path).unwrap().lines().count() as u64 - 1;
        assert_eq!(written + bench.lost(), sent, "every row is written or counted");
    }

    #[test]
    fn the_title_clock_sums_intervals_and_time_inside() {
        let clock = TitleClock::new();
        clock.enter(1_000);
        clock.leave(1_000, 1_400);
        clock.enter(17_000);
        clock.leave(17_000, 17_250);
        clock.enter(33_000);
        // Three entries, two intervals between them, two Presents returned.
        assert_eq!(clock.totals(), [3, 32_000, 650]);
        // A clock read wrongly backwards adds nothing and cannot panic.
        clock.leave(40_000, 39_000);
        assert_eq!(clock.totals()[2], 650);
    }

    #[test]
    fn with_the_switch_unset_nothing_is_set_up() {
        // The test process never sets XORCIST_BENCH_CSV and never calls init.
        assert!(get().is_none());
        assert!(!on(), "the producers' stores for the record stay off");
        assert!(TitlePresent::enter().is_none());
        assert_eq!(TITLE.totals(), [0, 0, 0]);
    }
}
