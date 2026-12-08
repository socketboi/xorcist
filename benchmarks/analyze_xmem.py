#!/usr/bin/env python3
"""Analyze observed XMem and mapping-lock intervals from a saved VIctory timeline."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys

from analyze_presents import percentile


OPERATIONS = {
    "the title's XMemMapPhysicalPages": "xmem_map_physical_pages",
    "the title's CopyPageMappings": "copy_page_mappings",
}
SECTIONS = {
    "XMemMapPhysicalPages: acquiring mapping locks": "acquire_mapping_locks",
    "XMemMapPhysicalPages: replacing views": "replace_views",
    "title memory: waiting for another remap": "writer_turn",
    "title memory: waiting for global mapping access": "global_mapping_lock",
    "title memory: waiting for range mapping access": "range_mapping_lock",
}
# The exporter rounds timestamp and duration independently to tenths of a µs.
CONTAINMENT_TOLERANCE_US = 0.2
STREAM_FIELDS = (
    "title_mapping_calls", "title_mapping_pages", "title_mapping_total_ms", "title_mapping_max_ms",
    "title_mapping_lock_wait_ms", "page_mapping_copy_calls", "page_mapping_copy_total_ms",
    "host_unmap_calls", "host_unmap_total_ms", "host_split_calls", "host_split_total_ms",
    "host_map_calls", "host_map_total_ms", "host_commit_calls", "host_commit_total_ms",
    "copied_pages", "copied_pages_consecutive_in_section",
)


@dataclass(frozen=True)
class Span:
    tid: int
    kind: str
    start: float
    end: float

    def overlaps(self, start, end):
        return (self.start < end and start < self.end) or (self.start == self.end and start <= self.start < end)

    def inside(self, start, end):
        return start <= self.start < end and self.end <= end


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid timestamp or duration for {name}: {value!r}")
    return value


def wait_kind(event):
    if event.get("cat") != "wait":
        return None
    details = event.get("args") or {}
    stack = details.get("at", "")
    if isinstance(stack, str) and any(name in stack for name in ("title_memory_remapping", "remapping_and_views")):
        return "mapping_os_wait"
    return None


def read_trace(path, pid):
    with path.open(encoding="utf-8-sig") as source:
        events = json.load(source)["traceEvents"]
    if not isinstance(events, list):
        raise ValueError("traceEvents must be an array")
    starts, ends, frames = [], [], []
    operations, children = [], []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("traceEvents entries must be objects")
        if event.get("pid") != pid or "ts" not in event:
            continue
        name = event.get("name", "")
        at = finite_number(event["ts"], name)
        duration = finite_number(event.get("dur", 0), name)
        end = finite_number(at + duration, name)
        starts.append(at)
        ends.append(end)
        if event.get("ph") == "i" and name == "a frame ends":
            frames.append(at)
        if event.get("ph") != "X":
            continue
        operation = OPERATIONS.get(name) if event.get("cat") == "Span" else None
        if operation is not None:
            operations.append(Span(event["tid"], operation, at, end))
        else:
            section = SECTIONS.get(name) if event.get("cat") == "Span" else wait_kind(event)
            if section is not None:
                children.append(Span(event["tid"], section, at, end))
    if not starts:
        raise ValueError(f"trace has no timestamped events for pid {pid}")
    return (min(starts), max(ends)), frames, operations, children


def union_us(intervals):
    total = 0.0
    previous_end = -math.inf
    for start, end in sorted(intervals):
        total += max(0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def attribute_children(operations, children, start, end):
    """Use the innermost containing operation on the same thread, then clip to it."""
    parents_by_thread = defaultdict(list)
    for index, parent in enumerate(operations):
        parents_by_thread[parent.tid].append((index, parent))
    children_by_thread = defaultdict(list)
    for child in children:
        if child.overlaps(start, end):
            children_by_thread[child.tid].append(child)

    attributed, unattached = defaultdict(lambda: defaultdict(list)), Counter()
    tolerance = CONTAINMENT_TOLERANCE_US
    for tid, thread_children in children_by_thread.items():
        ordered = sorted(parents_by_thread[tid], key=lambda pair: pair[1].start)
        active = []
        next_parent = 0
        for child in sorted(thread_children, key=lambda span: span.start):
            while next_parent < len(ordered) and ordered[next_parent][1].start <= child.start + tolerance:
                active.append(ordered[next_parent])
                next_parent += 1
            active = [pair for pair in active if pair[1].end >= child.start - tolerance]
            containing = [(index, parent) for index, parent in active
                          if child.end <= parent.end + tolerance and max(child.start, parent.start) <= min(child.end, parent.end)]
            if not containing:
                unattached[child.kind] += 1
                continue
            index, parent = min(containing, key=lambda pair: (pair[1].end - pair[1].start, -pair[1].start, pair[0]))
            attributed[index][child.kind].append((max(child.start, parent.start), min(child.end, parent.end)))
    return attributed, unattached


def distribution(durations_us):
    if not durations_us:
        return None
    times = sorted(duration / 1000 for duration in durations_us)
    return {
        "observations": len(times),
        "mean_observed_ms": fmean(times),
        "p50_observed_ms": percentile(times, 0.50),
        "p95_observed_ms": percentile(times, 0.95),
        "p99_observed_ms": percentile(times, 0.99),
        "max_observed_ms": times[-1],
        "sum_observed_ms": sum(times),
    }


def summarize_operations(operations, attributed, start, end):
    result = {}
    for kind in OPERATIONS.values():
        inside = [(index, span) for index, span in enumerate(operations) if span.kind == kind and span.inside(start, end)]
        boundary = sum(span.kind == kind and span.overlaps(start, end) and not span.inside(start, end) for span in operations)
        categories = {key: [] for key in (*SECTIONS.values(), "mapping_os_wait", "any_observed_section")}
        for index, _ in inside:
            observed = attributed.get(index, {})
            for name, intervals in observed.items():
                categories[name].append(union_us(intervals))
            if observed:
                categories["any_observed_section"].append(union_us(interval for parts in observed.values() for interval in parts))
        longest = sorted(inside, key=lambda pair: pair[1].end - pair[1].start, reverse=True)[:3]
        result[kind] = {
            "complete_call_count_observed": len(inside),
            "boundary_call_count_excluded": boundary,
            "complete_calls_per_observed_window_second": len(inside) * 1_000_000 / (end - start),
            "complete_call_elapsed": distribution([span.end - span.start for _, span in inside]),
            "complete_call_wall_union_ms": union_us((span.start, span.end) for _, span in inside) / 1000,
            "nested_section_duration_by_call": {name: distribution(values) for name, values in categories.items()},
            "longest_observed_calls": [
                {"thread_id": span.tid, "start_us": span.start, "elapsed_ms": (span.end - span.start) / 1000,
                 "observed_sections_ms": {name: union_us(intervals) / 1000
                                          for name, intervals in attributed.get(index, {}).items()}}
                for index, span in longest
            ],
        }
    return result


def reported_lost_events(path):
    try:
        summary = path.with_suffix(".txt").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    match = re.search(r"(?m)^\s*(\d+) events were lost: the buffer was full\s*$", summary)
    if match:
        return int(match.group(1))
    return 0 if re.match(r"\d+ frames in ", summary) else None


def analyze_timeline(path, start=None, end=None, pid=1):
    envelope, frames, operations, children = read_trace(path, pid)
    if (start is None) != (end is None):
        raise ValueError("provide both --start-us and --end-us")
    source = "timestamp envelope" if start is None else "explicit trace timestamps"
    start, end = envelope if start is None else (finite_number(start, "start"), finite_number(end, "end"))
    if not envelope[0] <= start < end <= envelope[1]:
        raise ValueError("requested window must have positive duration and fit within the timestamp envelope")
    attributed, unattached = attribute_children(operations, children, start, end)
    return {
        "coverage": "diagnostic samples only",
        "pid": pid,
        "timestamp_envelope_us": {"start": envelope[0], "end": envelope[1]},
        "observed_window_us": {"start": start, "end": end, "source": source},
        "frame_end_markers_observed": sum(start <= at < end for at in frames),
        "lost_events_reported_by_companion_summary": reported_lost_events(path),
        "unattributed_nested_events": dict(unattached),
        "operations": summarize_operations(operations, attributed, start, end),
    }


def analyze_stream_log(path, start, end):
    """Summarize documented M records separately; their buckets are not per-call data."""
    if not 0 <= start < end:
        raise ValueError("stream window needs 0 <= start < end in Unix milliseconds")
    records = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.startswith("M\t"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < len(STREAM_FIELDS) + 2:
                raise ValueError(f"incomplete stream M record at line {line_number}")
            try:
                timestamp = int(fields[1])
                values = [int(value) for value in fields[2:2 + len(STREAM_FIELDS)]]
            except ValueError as error:
                raise ValueError(f"invalid stream M record at line {line_number}") from error
            if timestamp < 0 or any(value < 0 for value in values):
                raise ValueError(f"negative stream M field at line {line_number}")
            if start <= timestamp < end:
                records.append((timestamp, values))
    totals = {}
    for index, name in enumerate(STREAM_FIELDS):
        values = [row[index] for _, row in records]
        totals[name] = (max(values) if name == "title_mapping_max_ms" else sum(values)) if values else None
    return {
        "coverage": "matching periodic aggregates only; no per-call distribution",
        "selected_by_record_timestamp_unix_ms": {"start": start, "end": end},
        "selected_record_count": len(records),
        "first_record_unix_ms": min((timestamp for timestamp, _ in records), default=None),
        "last_record_unix_ms": max((timestamp for timestamp, _ in records), default=None),
        "aggregate": totals,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="saved VIctory Chrome timeline JSON")
    parser.add_argument("--pid", type=int, default=1, help="trace process ID (VIctory exports 1)")
    parser.add_argument("--start-us", type=float, help="start in the trace timestamp domain (included)")
    parser.add_argument("--end-us", type=float, help="end in the trace timestamp domain (excluded)")
    parser.add_argument("--stream-log", type=Path, help="optional existing VICTORY_DSTORAGE_LOG")
    parser.add_argument("--stream-start-unix-ms", type=int, help="start of the separate stream log window (included)")
    parser.add_argument("--stream-end-unix-ms", type=int, help="end of the separate stream log window (excluded)")
    args = parser.parse_args(argv)
    stream_window = (args.stream_start_unix_ms, args.stream_end_unix_ms)
    if sum(value is not None for value in (args.stream_log, *stream_window)) not in (0, 3):
        parser.error("--stream-log requires both stream window arguments and vice versa")
    try:
        result = {"schema_version": 1, "timeline": analyze_timeline(args.trace, args.start_us, args.end_us, args.pid)}
        if args.stream_log is not None:
            result["stream_log"] = analyze_stream_log(args.stream_log, *stream_window)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(2, f"XMem analysis rejected: {error}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
