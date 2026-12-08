#!/usr/bin/env python3
"""Reconstruct observed frame dependencies and summarize paired component replays."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import random
import re
import sqlite3
from statistics import median


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    lane: int
    name: str
    token: int = 0


def ticks(value):
    return round(value * 10)  # Chrome export precision, tenths of a microsecond


def exclusive(spans, start, end, lane):
    # Attribute nested events to the narrowest active span. The partition
    # counts time once even when instrumentation scopes overlap.
    starts = sorted((max(start, s.start), min(end, s.end), s.end - s.start, i, s.name)
                    for i, s in enumerate(spans) if s.start < end and start < s.end)
    points = sorted({start, end, *(t for s in starts for t in s[:2])})
    active = []
    index = 0
    for left, right in zip(points, points[1:]):
        while index < len(starts) and starts[index][0] <= left:
            _, stop, size, ordinal, label = starts[index]
            heapq.heappush(active, (size, stop, ordinal, label))
            index += 1
        while active and active[0][1] <= left:
            heapq.heappop(active)
        yield Span(left, right, lane, active[0][3] if active else "unattributed_cpu")


def graph(path):
    events = json.loads(path.read_text(encoding="utf-8-sig"))["traceEvents"]
    frames, names, sends, gpu, starts, ends = [], {}, {}, {}, {}, {}
    spans, waits = defaultdict(list), defaultdict(list)
    for e in events:
        if e["pid"] != 1:
            continue
        phase, lane, label = e["ph"], e["tid"], e["name"]
        details = e.get("args", {})
        if phase == "M":
            names[lane] = details.get("name", "")
            continue
        start = ticks(e["ts"])
        if label == "a frame ends":
            frames.append((start, lane))
        elif e.get("cat") == "wake" and phase in {"s", "f"}:
            (starts if phase == "s" else ends)[e["id"]] = (start, lane)
        elif phase == "X":
            end = ticks(e["ts"] + e["dur"])
            if lane == 0 and label.startswith("submission "):
                token = int(label.split()[-1])
                gpu[token] = Span(start, end, lane, "gpu_submission", token)
            elif e.get("cat") == "wait":
                waits[lane].append(Span(start, end, lane, details.get("what", "wait"), int(details.get("fence", 0))))
            elif lane != 0:
                token = int(details["a"]) if e.get("cat") == "Sent" else 0
                span = Span(start, end, lane, label, token)
                spans[lane].append(span)
                if token:
                    sends[token] = (span, "compute" if int(details["b"]) & (1 << 63) else "graphics")
    frames = sorted(set(frames))
    if len(frames) < 2:
        raise ValueError("two frame markers are required")
    left, right = frames[0][0], frames[-1][0]
    flows = defaultdict(list)
    edges = []

    def edge(kind, src, dst, **extra):
        if src[0] <= dst[0] and dst[0] >= left and src[0] <= right:
            edges.append({
                "kind": kind, "from": {"us": src[0] / 10, "lane": src[1]},
                "to": {"us": dst[0] / 10, "lane": dst[1]}, **extra,
            })

    for identity in starts.keys() & ends.keys():
        src, dst = starts[identity], ends[identity]
        if src[0] <= dst[0]:
            flows[dst].append(src)
            edge("wake_correlation", src, dst)
    for token, interval in gpu.items():
        if token in sends:
            send, queue = sends[token]
            # GPU can begin before ExecuteCommandLists returns.
            edge("cpu_submit_to_gpu", (send.start, send.lane), (interval.start, 0), fence=token, queue_class=queue)
    for lane, entries in waits.items():
        entries.sort(key=lambda s: s.end)
        for w in entries:
            interval = gpu.get(w.token)
            if interval and interval.end <= w.end:
                edge("gpu_signal_to_wait", (interval.end, 0), (w.end, lane), fence=w.token)
    wait_ends = {lane: [w.end for w in entries] for lane, entries in waits.items()}
    result = []
    for (begin, _), (finish, lane) in zip(frames, frames[1:]):
        if begin >= finish:
            continue
        path_parts = []
        at = finish

        def part(start, end, lane_id, label):
            if max(begin, start) < end:
                path_parts.append(Span(max(begin, start), end, lane_id, label))

        while at > begin:
            n = bisect_right(wait_ends.get(lane, ()), at) - 1
            w = waits[lane][n] if n >= 0 else None
            if w is None or w.end <= begin:
                path_parts.extend(exclusive(spans[lane], begin, at, lane))
                break
            path_parts.extend(exclusive(spans[lane], w.end, at, lane))
            interval = gpu.get(w.token)
            send = sends.get(w.token)
            if interval and send and interval.end <= w.end and send[0].start < interval.start < at:
                part(interval.end, w.end, lane, "fence_return")
                part(interval.start, interval.end, 0, "gpu_submission")
                last_cpu = min(send[0].end, interval.start)
                part(last_cpu, interval.start, 0, "submitted_not_started")
                lane, at = send[0].lane, last_cpu
                continue
            wakers = {src for src in flows[(w.end, lane)] if w.start <= src[0] < at and src[1] != lane}
            if not w.token and len(wakers) == 1:
                wake, producer = wakers.pop()
                part(wake, w.end, lane, "wake_to_running")
                lane, at = producer, wake
            else:
                part(w.start, w.end, lane, "unresolved_wait")
                at = w.start
        times = Counter()
        for s in path_parts:
            times[s.name] += s.end - s.start
        result.append({
            "begin_us": begin / 10, "end_us": finish / 10, "duration_ms": (finish - begin) / 10000,
            "accounted_ms": sum(times.values()) / 10000,
            "by_cause_ms": {label: n / 10000 for label, n in times.most_common()},
            "chain": [{"begin_us": s.start / 10, "end_us": s.end / 10, "lane": s.lane, "cause": s.name}
                      for s in sorted(path_parts, key=lambda s: s.start)],
        })
    summary = path.with_suffix(".txt")
    lost = None
    if summary.is_file():
        match = re.search(r"(\d+) events were lost", summary.read_text(encoding="utf-8-sig"))
        lost = int(match[1]) if match else 0
    return {"schema": 1, "source": str(path), "lost_events": lost, "lane_names": names,
            "frames": result, "dependency_edges": edges}


def resource_graph(path):
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    if not rows or rows[0] != "victory-workload\t1":
        raise ValueError("unsupported resource workload")
    by_resource = defaultdict(set)
    lists, heaps, views = {}, {}, {}
    counts = Counter()
    for row in rows[1:]:
        kind, *data = row.split("\t")
        counts[kind] += 1
        if kind == "access":
            submit, ordinal, access, resource = data
            by_resource[resource].add((int(submit), int(ordinal), access))
        elif kind == "delta":
            submit, resource, *_ = data
            by_resource[resource].add((int(submit), -1, "write"))
        elif kind == "heap":
            heap, slots, runs = map(int, data)
            heaps[heap] = {"slots": slots, "initial_runs": runs}
        elif kind == "view":
            submit, heap, index, view_kind, resource = map(int, data)
            views[(heap, index)] = {"last_observed_submit": submit, "kind": view_kind, "resource": resource}
        elif kind == "list":
            submit, ordinal, queue, command_count = map(int, data)
            lists[(submit, ordinal)] = {"submit": submit, "list": ordinal, "kind": queue,
                                       "commands": command_count, "psos": set(), "descriptor_tables": {}}
        elif kind == "pso":
            submit, ordinal, pso = map(int, data)
            lists[(submit, ordinal)]["psos"].add(pso)
        elif kind == "table":
            submit, ordinal, heap, base = map(int, data)
            lists[(submit, ordinal)]["descriptor_tables"][(heap, base)] = views.get((heap, base))
    dependencies = []
    for resource, accesses in by_resource.items():
        last_write = None
        readers = set()
        for submit, ordinal, access in sorted(accesses):
            work = (submit, ordinal)
            if last_write is not None and last_write != work:
                dependencies.append((resource, *last_write, *work, "RAW" if access == "read" else "WAW"))
            if access == "read":
                readers.add(work)
            else:
                dependencies.extend((resource, *r, *work, "WAR") for r in sorted(readers - {work}))
                readers.clear()
                last_write = work
    recorded_lists = []
    for info in lists.values():
        recorded_lists.append({**info, "psos": sorted(info["psos"]),
                               "descriptor_tables": [{"heap": heap, "base": base, "base_write": write}
                                                     for (heap, base), write in info["descriptor_tables"].items()]})
    return {"schema": 1, "source": str(path), "rows": counts, "potential_hazards": dependencies,
            "descriptor_heaps": heaps, "recorded_lists": recorded_lists,
            "fields": ["resource", "from_submit", "from_list", "to_submit", "to_list", "hazard"]}


def nsight(path, manifest, log_dir):
    run = json.loads(manifest.read_text(encoding="utf-8-sig"))
    process = run["pid"]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        origins = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchall()
        if len(origins) != 1:
            raise ValueError("expected one Nsight clock origin")
        # Windows Nsight export stores PID/TID in the lower two 24-bit fields.
        # Keep the exported queue IDs opaque and local to this session.
        relative = run["input_epoch_unix_us"] * 1000 - origins[0][0]
        start, end = relative + 43_000_000_000, relative + 72_000_000_000
        intervals = defaultdict(list)
        coverage = db.execute(
            "SELECT min(start), max(end) FROM DX12_WORKLOAD WHERE ((globalTid >> 24) & 16777215) = ?",
            (process,)).fetchone()
        if coverage[0] is None or coverage[0] > start or coverage[1] < end:
            raise ValueError("Nsight GPU events do not cover the turn window for the manifest PID")
        for gpu, queue, kind, a, b in db.execute(
                "SELECT gpu,longContextId,commandListType,start,end FROM DX12_WORKLOAD "
                "WHERE end > ? AND start < ? AND ((globalTid >> 24) & 16777215) = ? ORDER BY start",
                (start, end, process)):
            intervals[gpu, queue, kind].append((max(start, a), min(end, b)))
        queues = []
        for (gpu, queue, kind), spans in intervals.items():
            busy = 0
            begin, finish = spans[0]
            for a, b in spans[1:]:
                if a > finish:
                    busy += finish - begin
                    begin, finish = a, b
                else:
                    finish = max(finish, b)
            busy += finish - begin
            queues.append({"gpu": gpu, "queue": queue, "list_type": kind,
                           "batches": len(spans), "busy_union_ms": busy / 1e6})
        calls = db.execute(
            "SELECT s.value, count(*), sum(a.end-a.start) FROM DX12_API a "
            "JOIN StringIds s ON s.id=a.nameId "
            "WHERE a.start >= ? AND a.start < ? AND ((a.globalTid >> 24) & 16777215) = ? "
            "GROUP BY a.nameId ORDER BY count(*) DESC LIMIT 20", (start, end, process)).fetchall()
        logs = {}
        for filename, content in db.execute(
                "SELECT filename.value, content.value FROM ProcessStreams p "
                "JOIN StringIds filename ON filename.id=p.filenameId "
                "JOIN StringIds content ON content.id=p.contentId "
                "WHERE ((p.globalPid >> 24) & 16777215) = ?", (process,)):
            match = re.match(r"(stdout|stderr)(?:_|\.)", Path(filename).name)
            if match:
                logs[match[1]] = content
    if log_dir is not None:
        for name, content in logs.items():
            (log_dir / f"target-{name}.log").write_text(content, encoding="utf-8")
    return {"schema": 1, "source": str(path), "pid": process, "session_utc_ns": origins[0][0],
            "start_ns": start, "end_ns": end, "queues": queues, "target_streams": sorted(logs),
            "runtime_fg_off": "frame generation off" in logs.get("stdout", ""),
            "api_top_by_count": [{"name": name, "calls": n, "thread_sum_ms": ns / 1e6}
                                 for name, n, ns in calls]}


def read_pairs(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0] != "victory-component\t1":
        raise ValueError("unsupported component benchmark")
    groups, counts, mode = defaultdict(dict), {}, None
    for line in lines[1:]:
        kind, name, *data = line.split("\t")
        if kind == "count":
            counts[name] = int(data[0])
        elif kind == "mode":
            mode = name
        elif kind == "pair":
            index, a, b = data
            index, a, b = int(index), float(a), float(b)
            if not math.isfinite(a) or not math.isfinite(b) or min(a, b) <= 0 or index in groups[name]:
                raise ValueError("invalid or duplicate paired sample")
            groups[name][index] = (a, b)
    if mode not in {"AA", "AB"} or not groups:
        raise ValueError("component samples or mode are missing")
    return mode, counts, groups


def pairs(path, minimum, control=None):
    mode, counts, groups = read_pairs(path)
    reference = {}
    if control:
        control_mode, control_counts, reference = read_pairs(control)
        if mode != "AB" or control_mode != "AA" or counts != control_counts or reference.keys() != groups.keys():
            raise ValueError("A/A control must match the A/B workload and components")
    report = {}
    for name, group in groups.items():
        a, b = zip(*(group[i] for i in sorted(group)))
        diffs = [(x - y) / x for x, y in zip(a, b)]
        rng = random.Random(0)
        distribution = sorted(median(rng.choices(diffs, k=len(diffs))) for _ in range(3000))
        low, high = distribution[75], distribution[2924]
        jitter = sorted(abs(x - y) / x for x, y in reference.get(name, {}).values())
        noise = jitter[math.ceil(0.95 * len(jitter)) - 1] if jitter else None
        if len(diffs) < minimum or (jitter and len(jitter) < minimum):
            decision = "insufficient"
        elif noise is None:
            decision = "noise_unmeasured"
        elif low > noise:
            decision = "positive"
        elif high < -noise:
            decision = "negative"
        else:
            decision = "inconclusive"
        report[name] = {"pairs": len(diffs), "control_median_ns": median(a), "candidate_median_ns": median(b),
                        "median_relative_gain": median(diffs), "paired_bootstrap_ci95": [low, high],
                        "control_pairs": len(jitter), "control_noise_p95": noise, "screening": decision}
    return {"schema": 1, "mode": mode, "counts": counts, "components": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("trace", "resources", "pairs", "nsight"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--minimum-pairs", type=int, default=20)
    parser.add_argument("--control", type=Path, help="matching A/A component samples")
    parser.add_argument("--manifest", type=Path, help="game run manifest for Nsight clock and PID")
    parser.add_argument("--log-dir", type=Path, help="write Nsight target stdout/stderr here")
    args = parser.parse_args()
    try:
        if args.minimum_pairs < 2:
            raise ValueError("minimum pairs must exceed one")
        if args.kind == "nsight" and args.manifest is None:
            raise ValueError("Nsight analysis requires --manifest")
        result = {"trace": graph, "resources": resource_graph,
                  "pairs": lambda path: pairs(path, args.minimum_pairs, args.control),
                  "nsight": lambda path: nsight(path, args.manifest, args.log_dir)}[args.kind](args.path)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
        parser.exit(2, f"invalid workload: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
