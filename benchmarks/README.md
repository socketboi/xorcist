# Camera benchmark analysis

Use the [capture and offline replay workflow](workload.md) for local performance candidates. Use the camera driver below for capture and final integration comparisons.

Run the analyzer with Python 3.9 or later. It reads a completed capture and writes JSON to standard output.

```powershell
py -3 -B benchmarks/analyze_presents.py $RunDirectory --start-sec 43 --end-sec 72 --presentmon-utc-offset-minutes 360
py -3 -B -m unittest discover -s benchmarks -p 'test_*.py'
```

The example uses a PresentMon clock six hours ahead of UTC. Supply the offset of the capture being analyzed. The run directory contains `result.json` with `world_unix_us`, the launcher token list `arguments.txt`, `stdout.log`, `stderr.log`, the engine's `present.csv`, and the PresentMon `display.csv` captured with `--date_time` and `--track_frame_type`. Keep raw captures and outputs outside the repository.

The measurement interval includes its start and excludes its end. Engine rows use their recorded Unix timestamps. PresentMon rows use the time the frame was shown, which is the Present timestamp plus `MsUntilDisplayed`. Both captures must cover the entire interval. A multi-process capture requires `--pid`. The analyzer uses the swap chain with the most valid shown intervals unless `--swap-chain` is supplied. Ties require explicit selection.

The analyzer checks the launch switches, the runtime log and the PresentMon frame types for the selected process, including secondary swap chains. A contradictory generation switch, enabled runtime marker, or unrecognized frame type in the window rejects the capture. The check covers the selected capture and cannot assess output outside it.

Frame statistics use `1000 / mean(interval_ms)` for FPS and nearest-rank percentiles. The 1% and 0.1% lows use `1000 / mean(slowest ceil(N × fraction) intervals)`. The report shows the number of intervals in each tail. Display counts in complete one-second bins also show how often the run missed the requested target. The target defaults to 30 FPS.

The engine section uses successful host Present statuses `0` and `1` and reports other statuses separately. A gap reported by the engine's `rows_lost` counter rejects the capture. Synchronization timers may overlap and must be read with their definitions in [`bench.rs`](../crates/victory-gpu/src/bench.rs). `prep_ms` sums preparation across submitting threads, `waited_card_ms` measures host fence waits, and `card_idle_ms` measures when the engine had no work queued. For GPU and CPU frame durations use the separately reported PresentMon fields. GPU busy time counts active target work, while GPU time includes tracked idle intervals. Engine MB values use 1,000,000 bytes. Upload and readback columns report the engine counters named in the output, including bindless texture uploads and changed bytes copied back.

Each optional metric carries its sample count, mean, p95 and maximum. Missing samples yield `null`. The PSO library reuse proxy divides loaded entries by the sum of loaded and created entries observed in the selected rows. It is separate from the shader translation cache counts. The available CSV fields do not provide full remap or lock-wait percentiles.

`display.slowest_shown` reports up to five long shown intervals and the surrounding CPU, GPU and engine counters. It includes a nearby engine record only if exactly one successful engine Present timestamp lies within 5 ms of the PresentMon Present timestamp. Treat this wall-clock correlation as a profiling clue. The report retains the original present mode and the signed timestamp difference for each match.

## Fixed-save game A/B

`run_camera_ab.ps1` runs A1, B1, B2, A2 by default on the same binary and changes one numeric switch. Set `-PairCount` for more pairs. It takes the game's executable, the fixed-save slot directory containing `storage/settings/settings.xml`, a cache seed containing `images`, `pipelines` and `shaders`, the VIctory config, Streamline and a PresentMon executable supporting frame types as input. Use a new output directory outside the repository and pass the real Python interpreter via `-Python`.

```powershell
& benchmarks/run_camera_ab.ps1 -Binary $Victory -Game $Game -Seed $SaveSlot -Cache $Cache `
    -Config $Config -Streamline $Streamline -PresentMon $PresentMon -Output $Output `
    -SwitchName VICTORY_SUBMIT_SPLIT -ControlValue 1 -CandidateValue 2 `
    -Python $Python -PresentMonUtcOffsetMinutes 360
```

Each arm stages a fresh copy of the slot and the same cache seed. The manifest records binary, config and seed graphics-settings SHA-256. The script runs the existing Series S, DLSS Performance scenario at a 30 FPS cap with all FG switches disabled. The first engine row with at least 500 draws anchors the 12 s still window. By default the runner replays two menu presses and then moves only the right stick. World detection releases the tape, and the 29 s turning window is measured from the recorded release marker. The input polling delay fits within its lead-in margin. Use `-KeyboardInput` to replay the prior keyboard-based benchmark. The runner requests a screenshot after the hold ends and, on builds with the request-only capture flag, skips automatic screenshots. It writes engine and display JSON for each arm and reports failed or rejected captures. Check the recorded scene and graphics settings when accepting a pair.

For GPU pass attribution use the same path arguments with `-GpuPassProfile` in place of the experiment switch and values. The separate diagnostic run keeps the camera rotating longer and enables card list times and class summaries. Use its `stderr.log` to locate slow GPU work. Its instrumentation affects performance, so use the paired runs to evaluate presented FPS.

## XMem diagnostics

The XMem analyzer reads the engine's existing Chrome timeline JSON and writes JSON to standard output.

```powershell
py -3 -B benchmarks/analyze_xmem.py $TimelineJson
py -3 -B benchmarks/analyze_xmem.py $TimelineJson --start-us 300000 --end-us 450000
```

`--start-us` and `--end-us` use the trace clock in microseconds. The window includes its start and excludes its end. Without boundaries, the analyzer uses the range of timestamped events in the file. The VIctory exporter uses PID 1 and a trace-relative clock. Use `--pid` to select another PID when necessary. These timestamps cannot be used directly as Unix or game-world time.

The report contains observed `XMemMapPhysicalPages` and `CopyPageMappings` spans that fit inside the window. It counts and excludes calls that cross a boundary. A section is assigned to the innermost matching call on its own thread, with a tolerance of 0.2 µs for exporter rounding at the bounds. OS waits are included when the exported stack identifies the mapping lock path. An older trace can lack named lock or replacement spans. An unobserved section is `null`, and each distribution reports how many calls produced that section.

Elapsed times and nearest-rank percentiles are in milliseconds. Each per-call section duration is the union of its observed intervals. For example, an OS wait inside lock acquisition contributes to both categories, and the reported union of all sections counts this time once. Section totals still sum across calls. `complete_call_wall_union_ms` merges time across threads for each operation and differs from the sum of elapsed call durations. The longest observed calls include their own section breakdowns so maxima from separate calls are not mistaken for one breakdown.

These are diagnostic distributions and rates within the selected trace. A trace can cover only a small, selected portion of a session and may have lost events. A recognized companion `.txt` reports whether the trace buffer overflowed. Its absence leaves the loss count unknown. The output cannot establish full-run remap counts, p95 or p99. Keep it separate from the camera FPS result.

An existing `VICTORY_DSTORAGE_LOG` can additionally provide mapping counters. Pass its range separately in Unix milliseconds.

```powershell
py -3 -B benchmarks/analyze_xmem.py $TimelineJson --stream-log $StorageLog --stream-start-unix-ms $StartEpochMs --stream-end-unix-ms $EndEpochMs
```

The analyzer reads the documented `M` records from [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs) and [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs). Those records contain counts and integer milliseconds accumulated between periodic resets. The sums and maximum cover records whose emitted timestamps fall in the requested interval. Boundary records may include activity before the interval, and periods with no emitted record do not establish coverage. The tool does not infer a rate or per-call percentiles from these aggregates and does not align them to timeline timestamps.
