"""Summarise observed gameplay counters and audit an optional backing journal offline."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory


DELTAS = ("draws", "dispatches", "dropped", "rows_lost", "events_lost", "prep_ms", "waited_card_ms",
          "copies_mb", "tex_refresh_ms", "tex_refresh_read_mb", "tex_pass_ms", "tex_uploaded_mb",
          "tex_let_go", "tex_let_go_mb", "tex_remade", "tex_remade_mb", "tex_streamed_out",
          "shader_hits", "shader_misses", "pipe_made", "pipe_loaded")
GAUGES = ("tex_queue", "tex_due_layer_late", "tex_due_title_late", "tex_oldest_due_frames",
          "vram_used_mb", "vram_budget_mb", "shared_used_mb", "shared_budget_mb", "proc_private_mb",
          "staging_mb", "title_copies_mb", "host_tex_copies_mb")
RESIDENT_GAUGES = ("local_current", "local_budget", "nonlocal_current", "nonlocal_budget",
                   "ordinary_backings", "ordinary_bytes", "native_pending", "retirement_waiting",
                   "retirement_releasing", "uav_pending_bytes", "shadow_gpu_span", "paged_card_heaps",
                   "paged_pc_heaps")
RESIDENT_COUNTERS = tuple(f"{action}_{value}" for action in ("make", "enqueue", "replay")
                          for value in ("ok", "failed", "oom"))
WORLD = re.compile(r"xorcist_gpu::host: [\d.]+ fps, [\d.]+ ms/frame .*?, (\d+) draws/frame")
COMMAND = re.compile(r"the card's time by command \(timing run\): ([\d.]+) ms a frame in "
                     r"([\d.]+) commands a frame, the longest ([\d.]+) ms: (.+)$")
PROGRAM = re.compile(r"card program\s+([\d.]+) ms a frame,\s+([\d.]+) bindings\s+"
                     r"([\d.]+) draws/dispatches a frame, \d+ pipelines: (.+)$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FATAL = re.compile(r"host GPU failure:|unhandled exception|DXGI_ERROR_DEVICE_(?:REMOVED|HUNG|RESET)", re.I)


def finite(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("negative or non-finite counter")
    return value


def percentile(ordered, p):
    return ordered[math.ceil(p * len(ordered)) - 1]


def log_samples(log, world_window=None):
    world_us = None
    commands, programs, residency, failures = [], [], [], []
    if not log:
        return world_us, commands, programs, residency, failures
    with log.open(encoding="utf-8-sig", errors="replace") as stream:
        for raw in stream:
            line = ANSI.sub("", raw.rstrip())
            if FATAL.search(line) and len(failures) < 20:
                failures.append(line)
            match = WORLD.search(line) if world_us is None else None
            sample = "residency sample frame=" in line
            cmd, program = COMMAND.search(line), PROGRAM.search(line)
            if not (match or sample or cmd or program):
                continue
            stamp = int(datetime.fromisoformat(line.split(maxsplit=1)[0].replace("Z", "+00:00")).timestamp() * 1e6)
            if match and int(match[1]) >= 500:
                world_us = stamp
            if world_window and (world_us is None or not (
                    world_us + world_window[0] * 1e6 <= stamp < world_us + sum(world_window) * 1e6)):
                continue
            if sample:
                fields = {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)\b", line)}
                residency.append(dict(unix_us=stamp, **fields))
            if cmd:
                commands.append(dict(unix_us=stamp, label=cmd[4], ms_per_frame=float(cmd[1]),
                                     commands_per_frame=float(cmd[2]), longest_ms=float(cmd[3])))
            if program:
                programs.append(dict(unix_us=stamp, label=program[4], ms_per_frame=float(program[1]),
                                     bindings_per_frame=float(program[2]), commands_per_frame=float(program[3])))
    return world_us, commands, programs, residency, failures


def summarize_present(path, window):
    required = {"present", "host_row", "unix_us", "frame_ms", "rows_lost", "present_status"}
    deltas, peaks, samples = defaultdict(float), {}, Counter()
    lengths, status = [], Counter()
    prev, first, last = None, None, None
    skipped_present, missing_rows = 0, 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or []):
            raise ValueError("missing Xorcist present.csv fields")
        for row in reader:
            stamp, host, present = (int(row[key]) for key in ("unix_us", "host_row", "present"))
            if prev is not None and (stamp <= prev[0] or host <= prev[1] or present <= prev[2]):
                raise ValueError("Present rows must be strictly ordered in one run")
            # Keep whole intervals. The boundary row only anchors the first interval.
            if window is None or window[0] <= stamp < window[1]:
                if first is None:
                    first = stamp
                last = stamp
                if prev and (window is None or window[0] <= prev[0]):
                    lengths.append(finite(row["frame_ms"]))
                    status[row["present_status"]] += 1
                    skipped_present += present - prev[2] - 1
                    missing_rows += host - prev[1] - 1
                    for key in DELTAS:
                        if row.get(key) not in (None, ""):
                            deltas[key] += finite(row[key])
                            samples[key] += 1
                    for key in GAUGES:
                        if row.get(key) not in (None, ""):
                            peaks[key] = max(peaks.get(key, 0), finite(row[key]))
                            samples[key] += 1
            prev = stamp, host, present
    if not lengths or not sum(lengths):
        raise ValueError("no complete Present interval in the selected window")
    complete = window is None or first - window[0] <= 1e6 and window[1] - last <= 1e6
    eligible = (complete and not missing_rows and not skipped_present and set(status) == {"0"}
                and deltas.get("rows_lost") == 0 and not deltas.get("events_lost", 0)
                and deltas.get("dropped") == 0)
    ordered = sorted(lengths)
    hits, misses = deltas.get("shader_hits"), deltas.get("shader_misses")
    ratio = hits / (hits + misses) if (samples["shader_hits"] == samples["shader_misses"] == len(lengths)
                                     and hits + misses > 0) else None
    return dict(first_unix_us=first, last_unix_us=last, full_window=complete, eligible=eligible,
                intervals=len(lengths), rendered_fps=1000 * len(lengths) / sum(lengths),
                frame_ms={p: percentile(ordered, q) for p, q in (("p50", .5), ("p95", .95), ("p99", .99))},
                status_counts=status, missing_host_rows=missing_rows, missing_title_presents=skipped_present,
                interval_counter_sums=deltas, sampled_peaks=peaks, samples=samples, shader_lookup_hit_rate=ratio)


def nonnegative_int(value):
    if type(value) is not int or value < 0:
        raise ValueError("byte counters must be non-negative integers")
    return value


def audit_backing(journal):
    if journal.get("coverage") != "complete" or journal.get("clock") != "qpc-us" or journal.get("lost_events") != 0:
        raise ValueError("backing journal requires complete QPC coverage and zero lost events")
    ids, uses, allocations, changes = {}, defaultdict(list), defaultdict(list), []
    preparation = defaultdict(list)
    totals = Counter()
    for row in journal["prepared"]:
        key = row["key"]
        size = nonnegative_int(row["allocated_bytes"])
        if set(key) != {"resource", "backing", "mapping_generation", "content_generation", "layout",
                        "subresource", "offset", "length"} or not all(key[k] for k in (
                            "resource", "backing", "layout", "subresource")):
            raise ValueError("incomplete backing key")
        for k in ("mapping_generation", "content_generation", "offset", "length"):
            nonnegative_int(key[k])
        start, ready, retire = (finite(row[k]) for k in ("begin_us", "ready_us", "retire_us"))
        if row["id"] in ids or not row["allocation"] or not 0 <= start <= ready < retire or not size or not key["length"]:
            raise ValueError("duplicate or invalid prepared allocation")
        ids[row["id"]] = row
        allocations[row["allocation"]].append((start, retire))
        changes.extend(((start, size), (retire, -size)))
        cause = row["cause"]
        if cause not in {"cold", "remap", "write", "eviction", "layout", "carry-in", "unknown"}:
            raise ValueError(f"unknown preparation cause: {cause}")
        preparation[cause].append((ready - start) / 1000)
        for k in ("preparation_read_bytes", "preparation_write_bytes"):
            if row.get(k) is not None:
                totals[k] += nonnegative_int(row[k])
                totals[k + "_samples"] += 1
    for spans in allocations.values():
        spans.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
            raise ValueError("one prepared allocation reused before its prior lease retired")
    outcomes = Counter()
    requests = set()
    for use in journal["uses"]:
        if use["prepared"] not in ids:
            raise ValueError("request refers to an unknown prepared backing")
        row = ids[use["prepared"]]
        request, begin, end = (finite(use[k]) for k in ("request_us", "consume_us", "retire_us"))
        if (use["id"] in requests or use["key"] != row["key"] or request > begin
                or not row["ready_us"] <= begin < end <= row["retire_us"]):
            raise ValueError("duplicate request, stale generation or consumer outside its lease")
        requests.add(use["id"])
        outcome = use["outcome"]
        if outcome == "prepare" and request <= row["begin_us"]:
            uses[row["id"]].append(use["id"])
        elif outcome == "hit" and row["ready_us"] <= request:
            totals["logical_hit_bytes"] += row["key"]["length"]
        elif outcome == "join" and row["begin_us"] <= request < row["ready_us"]:
            totals["logical_join_bytes"] += row["key"]["length"]
        else:
            raise ValueError("cache outcome disagrees with producer readiness")
        outcomes[outcome] += 1
        if use.get("publication_bytes") is not None:
            totals["publication_bytes"] += nonnegative_int(use["publication_bytes"])
            totals["publication_bytes_samples"] += 1
    for name, row in ids.items():
        if len(uses[name]) != (0 if row["cause"] == "carry-in" else 1):
            raise ValueError("expected exactly one originating preparation request")
    peak = live = 0
    for _, delta in sorted(changes):
        live += delta
        peak = max(peak, live)
    return dict(requests=len(requests), preparation={cause: dict(count=len(values),
                p50_wall_ms=percentile(sorted(values), .5), summed_wall_ms=sum(values))
                for cause, values in preparation.items()}, outcomes=outcomes,
                ready_hit_rate=outcomes["hit"] / len(requests) if requests else None,
                peak_prepared_bytes=peak, counters=totals)


def residency_summary(rows):
    peaks = {key: max(row[key] for row in rows if key in row) for key in RESIDENT_GAUGES
             if any(key in row for row in rows)}
    increments = {}
    for key in RESIDENT_COUNTERS:
        values = [row[key] for row in rows if key in row]
        if len(values) >= 2:
            increments[key] = values[-1] - values[0] if values == sorted(values) else None
    budgets = {}
    for domain in ("local", "nonlocal"):
        used, budget = f"{domain}_current", f"{domain}_budget"
        headroom = [row[budget] - row[used] for row in rows if used in row and row.get(budget, 0) > 0]
        if headroom:
            budgets[domain] = dict(min_sampled_headroom_bytes=min(headroom), over_budget_samples=sum(x < 0 for x in headroom))
    return dict(samples=len(rows), sampled_peaks=peaks, sampled_counter_changes=increments, budget_samples=budgets)


def self_test():
    key = dict(resource="tex", backing="pool", mapping_generation=3, content_generation=4,
               layout="64KB_D", subresource="mip0", offset=0, length=65536)
    row = dict(id="prepared", allocation="scratch", key=key, allocated_bytes=65536,
               begin_us=10, ready_us=20, retire_us=60, cause="write", preparation_read_bytes=65536)
    uses = [dict(id=str(i), prepared="prepared", key=key, request_us=t, consume_us=25, retire_us=50,
                 outcome=outcome, publication_bytes=65536)
            for i, (t, outcome) in enumerate(((5, "prepare"), (15, "join"), (22, "hit")))]
    journal = dict(coverage="complete", clock="qpc-us", lost_events=0, prepared=[row], uses=uses)
    report = audit_backing(journal)
    assert report["peak_prepared_bytes"] == 65536 and report["ready_hit_rate"] == 1 / 3
    assert report["counters"]["publication_bytes"] == 3 * 65536
    assert report["preparation"]["write"]["p50_wall_ms"] == .01
    for bad in (dict(uses[-1], key=dict(key, mapping_generation=4)), dict(uses[-1], retire_us=61)):
        try:
            audit_backing(dict(journal, uses=uses[:-1] + [bad]))
        except ValueError:
            continue
        raise AssertionError("stale key or uncovered consumer accepted")
    with TemporaryDirectory() as folder:
        csv_path = Path(folder) / "present.csv"
        csv_path.write_text("present,host_row,unix_us,frame_ms,rows_lost,present_status,dropped,"
                            "shader_hits,shader_misses,tex_remade_mb\n"
                            "1,1,1000000,20,0,0,0,3,1,10\n2,2,1020000,20,0,0,0,3,1,2\n"
                            "3,3,1070000,50,0,0,0,3,1,0\n4,4,1100000,30,0,0,0,3,1,0\n", encoding="utf-8")
        result = summarize_present(csv_path, (1000000, 1100000))
        assert result["eligible"] and result["intervals"] == 2 and result["frame_ms"]["p99"] == 50
        assert result["shader_lookup_hit_rate"] == .75 and result["interval_counter_sums"]["tex_remade_mb"] == 2
        log_path = Path(folder) / "capture.log"
        log_path.write_text("2026-12-15T00:00:00.000000Z INFO xorcist_gpu::host: 10 fps, 100 ms/frame "
                            "(0 preparing), 500 draws/frame\n"
                            "2026-12-15T00:00:05.000000Z INFO xorcist_gpu::copystat: the card's time by command "
                            "(timing run): 0.52 ms a frame in 1.0 commands a frame, the longest 0.52 ms: "
                            "indirect [compute 559d9f0184e15fe3]\n", encoding="utf-8")
        world, commands, _, _, _ = log_samples(log_path, (4, 2))
        assert world and commands[0]["ms_per_frame"] == .52


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--present", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--world-window", nargs=2, type=int, metavar=("WARMUP_S", "DURATION_S"))
    parser.add_argument("--shader", action="append", default=[])
    parser.add_argument("--backing", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS Present windows, command timings, backing lifetime and generation-qualified cache outcomes")
        return
    if not (args.present or args.log or args.backing):
        parser.error("provide Present CSV, log or a normalised backing journal")
    if args.world_window and (not args.log or args.world_window[0] < 0 or args.world_window[1] <= 0):
        parser.error("a world window requires the run log, non-negative warmup and a positive duration")
    world, commands, programs, residency, failures = log_samples(args.log, args.world_window)
    window = None
    if args.world_window:
        if world is None:
            parser.error("no world marker in run log")
        window = tuple(world + s * 1_000_000 for s in (args.world_window[0], sum(args.world_window)))
    if any(not re.fullmatch(r"[0-9a-f]{16}", key) for key in args.shader):
        parser.error("shader keys must be exact 16-digit lowercase guest hashes")
    report = dict(window_unix_us=window, residency=residency_summary(residency), failure_log_matches=failures)
    for label, rows in (("command_windows", commands), ("program_windows", programs)):
        report[label] = [row for row in rows if not args.shader or any(
            re.search(rf"\b{key}\b", row["label"]) for key in args.shader)]
    if args.present:
        report["present"] = summarize_present(args.present, window)
        report["present"]["eligible"] &= window is not None and not failures
    if args.backing:
        report["backing"] = audit_backing(json.loads(args.backing.read_bytes()))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
