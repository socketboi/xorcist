#!/usr/bin/env python3
"""Summarize existing VIctory and PresentMon captures without launching the title."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys


EPOCH = datetime(1970, 1, 1)
US_PER_SECOND = 1_000_000
FG_SWITCHES = ("VICTORY_FRAMEGEN", "VICTORY_FRAMEGEN_X", "VICTORY_FSR_FRAMEGEN")
HOST_METRICS = (
    "submit_before_prep_ms", "prep_ms", "worked_ms", "copies_ms", "copies_mb", "copyback_ms", "copyback_mb",
    "tex_refresh_ms", "tex_pass_ms", "tex_passes", "tex_uploaded_mb", "tex_queue",
    "tex_due_layer_late", "tex_due_title_late", "tex_oldest_due_frames",
    "waited_card_ms", "settle_ms", "card_idle_ms", "card_idle_behind_ms", "card_idle_open_ms",
    "card_lists_ms", "card_sync_ms", "card_check_ms", "draws", "dispatches", "dropped",
    "drop_not_made", "drop_refused", "drop_left_out", "drop_bind", "drop_other",
    "rows_lost", "pipe_made", "pipe_loaded", "pipe_made_ms", "pipe_loaded_ms", "pipe_wait_ms",
    "shader_hits", "shader_misses", "compile_put_off", "vram_used_mb", "vram_budget_mb",
    "vram_age_ms", "shared_used_mb", "proc_private_mb", "proc_ws_mb", "sys_avail_phys_mb",
    "sys_commit_left_mb",
)
DISPLAY_METRICS = (
    "MsCPUBusy", "MsCPUWait", "MsGPUTime", "MsGPUBusy", "MsGPUWait", "MsGPULatency",
    "MsUntilDisplayed",
)
SLOW_HOST_METRICS = (
    "frame_ms", "prep_ms", "worked_ms", "copies_ms", "copies_mb", "card_idle_ms",
    "waited_card_ms", "tex_pass_ms", "tex_due_layer_late", "draws", "dispatches", "dropped",
)
SLOW_MATCH_TOLERANCE_US = 5_000


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} lacks columns: {', '.join(sorted(missing))}")
        return list(reader)


def numeric(value):
    if value is None or value.strip().casefold() in {"", "na", "n/a"}:
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid nonnegative metric: {value!r}")
    return result


def timestamp_us(value, offset_minutes):
    wall, dot, fractional = value.partition(".")
    if dot and (not fractional.isascii() or not fractional.isdecimal()):
        raise ValueError(f"invalid PresentMon timestamp: {value!r}")
    delta = datetime.strptime(wall, "%Y-%m-%d %H:%M:%S") - EPOCH
    whole_seconds = delta.days * 86_400 + delta.seconds - offset_minutes * 60
    return whole_seconds * US_PER_SECOND + int(fractional[:6].ljust(6, "0"))


def validate_run_configuration(directory, reject_pipeline_omissions=False):
    arguments = [token.strip() for token in (directory / "arguments.txt").read_text(encoding="utf-8-sig").splitlines()]
    if "--no-framegen-ready" not in arguments:
        raise ValueError("arguments.txt does not contain --no-framegen-ready")
    if any(token.split("=", 1)[0] in {"--framegen", "--framegen-ready"} for token in arguments):
        raise ValueError("arguments.txt contains an explicit frame generation launch option")
    switches = {name: [] for name in FG_SWITCHES}
    for token in arguments:
        name, separator, value = token.partition("=")
        if separator and name.upper() in switches:
            switches[name.upper()].append(value.strip())
    for name, values in switches.items():
        if not values or any(value != "0" for value in values):
            raise ValueError(f"arguments.txt must explicitly disable {name} without conflicts")
    if reject_pipeline_omissions:
        rt = [token.partition("=")[2].strip() for token in arguments
              if token.partition("=")[0].upper() == "VICTORY_HW_RT"]
        if not rt or any(value != "1" for value in rt):
            raise ValueError("the omission check requires an explicit VICTORY_HW_RT=1 without conflicts")
    stdout = (directory / "stdout.log").read_text(encoding="utf-8-sig")
    if not re.search(r"\bframe generation off\b", stdout, re.IGNORECASE):
        raise ValueError("stdout.log does not confirm frame generation off")
    logs = stdout + "\n" + (directory / "stderr.log").read_text(encoding="utf-8-sig")
    if re.search(r"\b(?:frame generation on|framegen=true|mfg_loaded=true)\b", logs, re.IGNORECASE):
        raise ValueError("runtime log reports frame generation enabled")


def require_coverage(values, start, end, source):
    if not values or min(values) > start or max(values) < end:
        raise ValueError(f"{source} does not cover the full requested window; check the UTC offset")


def percentile(ascending, fraction):
    return ascending[math.ceil(len(ascending) * fraction) - 1]


def frame_stats(intervals, target_fps):
    ordered = sorted(intervals)
    if not ordered or ordered[0] <= 0:
        raise ValueError("no usable positive frame intervals in the requested window")
    tail_1 = math.ceil(len(ordered) / 100)
    tail_01 = math.ceil(len(ordered) / 1000)
    return {
        "count": len(ordered),
        "average_fps": 1000 / fmean(ordered),
        "low_1_percent_fps": 1000 / fmean(ordered[-tail_1:]),
        "low_0_1_percent_fps": 1000 / fmean(ordered[-tail_01:]),
        "low_1_percent_samples": tail_1,
        "low_0_1_percent_samples": tail_01,
        "p50_ms": percentile(ordered, 0.50),
        "p95_ms": percentile(ordered, 0.95),
        "p99_ms": percentile(ordered, 0.99),
        "p99_9_ms": percentile(ordered, 0.999),
        "worst_ms": ordered[-1],
        "intervals_over_target_budget": sum(value > 1000 / target_fps for value in ordered),
    }


def metric_stats(rows, names):
    result = {}
    for name in names:
        values = sorted(value for row in rows if (value := numeric(row.get(name))) is not None)
        result[name] = {
            "samples": len(values),
            "mean": fmean(values),
            "p95": percentile(values, 0.95),
            "max": values[-1],
        } if values else None
    return result


def pso_counts(rows):
    names = ("pipe_loaded", "pipe_made", "pipe_loaded_ms", "pipe_made_ms", "shader_hits", "shader_misses")
    result = {}
    for name in names:
        values = [value for row in rows if (value := numeric(row.get(name))) is not None]
        result[name] = sum(values) if len(values) == len(rows) else None
    loaded, made = result["pipe_loaded"], result["pipe_made"]
    observed = None if loaded is None or made is None else loaded + made
    result["library_reuse_proxy"] = loaded / observed if observed else None
    return result


def host_summary(rows, start, end, target_fps):
    require_coverage([at for at, _ in rows], start, end, "present.csv")
    in_window = [row for at, row in rows if start <= at < end]
    if any(numeric(row["rows_lost"]) != 0 for row in in_window):
        raise ValueError("engine benchmark dropped rows or lacks the loss counter in the requested window")
    accepted = [row for row in in_window if row["present_status"] in {"0", "1"}]
    intervals = [numeric(row["frame_ms"]) for row in accepted]
    if any(value is None for value in intervals):
        raise ValueError("accepted engine frame is missing its interval")
    return {
        "frames": frame_stats(intervals, target_fps),
        "other_statuses": dict(Counter(row["present_status"] for row in in_window if row["present_status"] not in {"0", "1"})),
        "metrics": metric_stats(accepted, HOST_METRICS),
        "pipeline_and_shader_totals": pso_counts(accepted),
    }


def slow_display_frames(in_window, world, offset_minutes, host_rows):
    eligible = [(at, row) for at, row in host_rows if row["present_status"] in {"0", "1"}]
    times = [at for at, _ in eligible]
    slowest = sorted(in_window, key=lambda entry: entry[1], reverse=True)[:5]
    result = []
    for shown_at, interval, row in slowest:
        at = timestamp_us(row["TimeInDateTime"], offset_minutes)
        first = bisect_left(times, at - SLOW_MATCH_TOLERANCE_US)
        stop = bisect_right(times, at + SLOW_MATCH_TOLERANCE_US)
        nearby = None
        if stop - first == 1:
            host_at, host_row = eligible[first]
            nearby = {
                "present": host_row.get("present"),
                "unix_us": host_at,
                "engine_minus_presentmon_ms": (host_at - at) / 1000,
                "metrics": {name: numeric(host_row.get(name)) for name in SLOW_HOST_METRICS},
            }
        result.append({
            "shown_from_world_s": (shown_at - world) / US_PER_SECOND,
            "interval_ms": interval,
            "present_mode": row["PresentMode"],
            "metrics": {name: numeric(row.get(name)) for name in ("MsBetweenPresents", *DISPLAY_METRICS)},
            "nearby_engine_row": nearby,
        })
    return result


def display_summary(directory, world, start, end, offset_minutes, target_fps, pid, swap_chain, host_rows):
    rows = read_csv(directory / "display.csv", (
        "ProcessID", "SwapChainAddress", "TimeInDateTime", "MsUntilDisplayed",
        "MsBetweenDisplayChange", "FrameType", "PresentMode",
    ))
    pids = {row["ProcessID"] for row in rows}
    if pid is None:
        if len(pids) != 1:
            raise ValueError("display.csv must contain one process or an explicit --pid")
        pid = next(iter(pids))

    displayed = []
    for row in rows:
        if row["ProcessID"] != pid:
            continue
        presented_at = timestamp_us(row["TimeInDateTime"], offset_minutes)
        latency = numeric(row["MsUntilDisplayed"])
        shown_at = None if latency is None else presented_at + round(latency * 1000)
        in_window = start <= presented_at < end or (shown_at is not None and start <= shown_at < end)
        if in_window and row["FrameType"] != "Application":
            raise ValueError(f"non-Application FrameType in the requested window: {row['FrameType']!r}")
        if shown_at is not None:
            displayed.append((shown_at, numeric(row["MsBetweenDisplayChange"]), row))

    counts = Counter(row["SwapChainAddress"] for at, interval, row in displayed if start <= at < end and interval)
    if swap_chain is None:
        leaders = counts.most_common(2)
        if not leaders:
            raise ValueError("no shown frames in the requested window; check the UTC offset")
        if len(leaders) > 1 and leaders[0][1] == leaders[1][1]:
            raise ValueError("ambiguous dominant swap chain; supply --swap-chain")
        swap_chain = leaders[0][0]
    selected = [(at, interval, row) for at, interval, row in displayed if row["SwapChainAddress"] == swap_chain]
    require_coverage([at for at, _, _ in selected], start, end, "the selected swap chain")
    shown = sorted((item for item in selected if start <= item[0] < end), key=lambda item: item[0])
    in_window = [(at, interval, row) for at, interval, row in shown if interval]
    contained = [
        interval for at, interval, _ in in_window
        if at - round(interval * 1000) >= start
    ]
    duration_us = end - start
    full_seconds = duration_us // US_PER_SECOND
    bins = [0] * full_seconds
    for at, _, _ in shown:
        index = (at - start) // US_PER_SECOND
        if index < full_seconds:
            bins[index] += 1
    return {
        "pid": pid,
        "swap_chain": swap_chain,
        "frames": frame_stats([interval for _, interval, _ in in_window], target_fps),
        "window": {
            "duration_ms": duration_us / 1000,
            "shown_frames": len(shown),
            "fps": len(shown) * US_PER_SECOND / duration_us,
            "leading_gap_ms": (shown[0][0] - start) / 1000,
            "trailing_gap_ms": (end - shown[-1][0]) / 1000,
            "fully_contained_intervals": frame_stats(contained, target_fps) if contained else None,
            "intervals_started_before_window": len(in_window) - len(contained),
        },
        "frame_types": dict(Counter(row["FrameType"] for _, _, row in in_window)),
        "present_modes": dict(Counter(row["PresentMode"] for _, _, row in in_window)),
        "whole_second_frame_counts": bins,
        "min_whole_second_fps": min(bins, default=None),
        "whole_seconds_below_target": sum(count < target_fps for count in bins),
        "metrics": metric_stats([row for _, _, row in in_window], DISPLAY_METRICS),
        "slowest_shown": slow_display_frames(in_window, world, offset_minutes, host_rows),
    }


def analyze(directory, start_sec, end_sec, offset_minutes, target_fps=30, pid=None, swap_chain=None,
            *, reject_pipeline_omissions=False):
    if not start_sec.is_finite() or not end_sec.is_finite() or not 0 <= start_sec < end_sec:
        raise ValueError("a finite window needs 0 <= start < end")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target FPS must be finite and positive")
    validate_run_configuration(directory, reject_pipeline_omissions)
    manifest = json.loads((directory / "result.json").read_text(encoding="utf-8-sig"))
    world = manifest["world_unix_us"]
    if not isinstance(world, int) or isinstance(world, bool) or world <= 0:
        raise ValueError("result.json world_unix_us must be a positive integer")
    start = world + round(start_sec * US_PER_SECOND)
    end = world + round(end_sec * US_PER_SECOND)
    if start >= end:
        raise ValueError("window must span at least one microsecond")
    rows = read_csv(directory / "present.csv", ("unix_us", "frame_ms", "present_status", "rows_lost"))
    host_rows = sorted(((int(row["unix_us"]), row) for row in rows), key=lambda entry: entry[0])
    engine = host_summary(host_rows, start, end, target_fps)
    if reject_pipeline_omissions:
        omitted = engine["metrics"]["dropped"]
        if omitted is None or omitted["samples"] != engine["frames"]["count"]:
            raise ValueError("the omission check requires a complete dropped-draw/dispatch counter")
        if omitted["max"] > 0:
            raise ValueError(f"the engine recorded dropped draws or dispatches (maximum {omitted['max']:g} per frame)")
    return {
        "schema_version": 1,
        "exe_sha256": manifest.get("exe_hash"),
        "window": {"start_from_world_s": float(start_sec), "end_from_world_s": float(end_sec),
                   "world_unix_us": world, "presentmon_utc_offset_minutes": offset_minutes},
        "target_fps": target_fps,
        "frame_generation": {"launch_flags_off": True, "runtime_log_off": True,
                             "presentmon_application_only_in_window": True},
        "engine": engine,
        "display": display_summary(directory, world, start, end, offset_minutes, target_fps, pid, swap_chain, host_rows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing result.json and the raw capture files")
    parser.add_argument("--start-sec", type=Decimal, required=True, help="first relative second from world time (included)")
    parser.add_argument("--end-sec", type=Decimal, required=True, help="last relative second from world time (excluded)")
    parser.add_argument("--presentmon-utc-offset-minutes", type=int, required=True, help="PresentMon wall time minus UTC")
    parser.add_argument("--target-fps", type=float, default=30)
    parser.add_argument("--pid", help="select a process in a multi-process PresentMon capture")
    parser.add_argument("--swap-chain", help="override the dominant swap chain selection")
    parser.add_argument("--reject-pipeline-omissions", action="store_true",
                        help="require requested hardware RT and reject recorded draw or dispatch omissions")
    args = parser.parse_args(argv)
    try:
        result = analyze(args.run, args.start_sec, args.end_sec, args.presentmon_utc_offset_minutes,
                         args.target_fps, args.pid, args.swap_chain,
                         reject_pipeline_omissions=args.reject_pipeline_omissions)
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation, OverflowError) as error:
        parser.exit(2, f"benchmark rejected: {error}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
