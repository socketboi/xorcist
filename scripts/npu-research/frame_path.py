"""Attribute a complete, calibrated frame dependency graph without adding overlapping counters."""

import argparse
from collections import defaultdict, deque
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")
    return value


def tick(value):
    if type(value) is not int or value < 0:
        raise ValueError("clock ticks must be non-negative integers")
    return value


def calibrated(trace):
    """Convert bracketed queue clocks to relative QPC microseconds."""
    hz = tick(trace["qpc_hz"])
    origin = tick(trace["origin_qpc"])
    if not hz:
        raise ValueError("QPC frequency must be positive")
    uncertainty = number(trace["uncertainty_us"], "uncertainty_us")
    anchors = {}
    for domain, clock in trace["queue_clocks"].items():
        frequency = tick(clock["hz"])
        samples = [(tick(gpu), tick(qpc)) for gpu, qpc in clock["anchors"]]
        if domain == "qpc" or not frequency or len(samples) < 2:
            raise ValueError(f"{domain}: expected a queue frequency and two or more calibration pairs")
        for (g0, c0), (g1, c1) in zip(samples, samples[1:]):
            residual = abs(Fraction(c1 - c0, hz) - Fraction(g1 - g0, frequency)) * 1_000_000
            if g1 <= g0 or c1 <= c0 or residual > uncertainty:
                raise ValueError(f"{domain}: inconsistent calibration or residual beyond uncertainty")
        anchors[domain] = samples

    def relative(qpc):
        return float(Fraction(qpc - origin, hz) * 1_000_000)

    def convert(domain, value):
        value = tick(value)
        if domain == "qpc":
            return relative(value)
        if domain not in anchors:
            raise ValueError(f"{domain}: no queue clock calibration")
        samples = anchors[domain]
        for (g0, c0), (g1, c1) in zip(samples, samples[1:]):
            if g0 <= value <= g1:
                return relative(c0 + Fraction((value - g0) * (c1 - c0), g1 - g0))
        raise ValueError(f"{domain}: timestamp outside the calibration interval")

    events = [dict(e, start_us=convert(e["clock"], e["start_tick"]),
                   end_us=convert(e["clock"], e["end_tick"]),
                   release_us=relative(tick(e.get("release_qpc", origin)))) for e in trace["events"]]
    return dict(trace, clock="qpc-us", events=events)


def intervals_length(intervals):
    total = end = 0
    for start, finish in sorted(intervals):
        total += max(0, finish - max(start, end))
        end = max(end, finish)
    return total


def observed(events, present_time, uncertainty):
    groups = defaultdict(list)
    for event in events:
        start, end = event["start_us"], min(event["end_us"], present_time)
        if start >= end:
            continue
        groups[f"kind/{event['kind']}"].append((start, end))
        if lane := event.get("lane"):
            groups[f"lane/{lane}"].append((start, end))
    lengths = {group: intervals_length(spans) for group, spans in sorted(groups.items())}
    # Remove the uncertain portion at both ends before claiming overlap.
    inner = {group: [(start + uncertainty, end - uncertainty) for start, end in spans
                     if end - start > 2 * uncertainty] for group, spans in groups.items()}
    inner_length = {group: intervals_length(spans) for group, spans in inner.items()}
    overlaps = []
    for a, b in combinations(lengths, 2):
        if a.split("/", 1)[0] != b.split("/", 1)[0]:
            continue
        shared = lengths[a] + lengths[b] - intervals_length(groups[a] + groups[b])
        if shared > 0:
            lower = max(0, inner_length[a] + inner_length[b] - intervals_length(inner[a] + inner[b]))
            overlaps.append(dict(groups=[a, b], overlap_ms=shared / 1000, lower_bound_ms=lower / 1000))
    return dict(group_ms={group: dict(interval_union_ms=length / 1000,
                                     summed_ms=sum(b - a for a, b in groups[group]) / 1000)
                          for group, length in lengths.items()}, pairwise_overlap=overlaps)


def order_events(events):
    names = {event["id"] for event in events}
    if len(names) != len(events):
        raise ValueError("duplicate event id")
    after = defaultdict(list)
    remaining = {}
    for event in events:
        before = event["depends"]
        if len(set(before)) != len(before) or not set(before) <= names:
            raise ValueError(f"{event['id']}: duplicate or missing dependency")
        for parent in before:
            after[parent].append(event["id"])
        remaining[event["id"]] = len(before)
    ready = deque(name for name, count in remaining.items() if not count)
    ordered = []
    while ready:
        node = ready.popleft()
        ordered.append(node)
        for child in after[node]:
            remaining[child] -= 1
            if not remaining[child]:
                ready.append(child)
    if len(ordered) != len(events):
        raise ValueError("cyclic event graph")
    return ordered


def finish(events, ordered, durations, added):
    end = {}
    latest = {}
    start = {}
    for name in ordered:
        event = events[name]
        # A recorded external release does not move when an internal step is shortened.
        predecessor = max(event["depends"], key=end.__getitem__, default=None)
        ready = 0 if predecessor is None else end[predecessor]
        release = event.get("release_us", 0)
        latest[name] = predecessor if predecessor is not None and ready >= release else None
        start[name] = max(release, ready)
        end[name] = start[name] + durations[name] + added.get(name, 0)
    return start, end, latest


def calculate(trace):
    if trace.get("coverage") != "complete" or trace.get("lost_events", 0) != 0:
        raise ValueError("complete frame coverage on a single calibrated QPC clock is required")
    if trace.get("clock") == "qpc-ticks":
        trace = calibrated(trace)
    if trace.get("clock") != "qpc-us":
        raise ValueError("a calibrated QPC clock is required")
    uncertainty = number(trace["uncertainty_us"], "uncertainty_us")
    present = trace["present"]
    rows = [dict(event, depends=list(event["depends"])) for event in trace["events"]]
    events = {event["id"]: event for event in rows}
    used = set()
    for lane, names in trace.get("serial_lanes", {}).items():
        for name in names:
            if name in used or name not in events or events[name].get("lane") != lane:
                raise ValueError(f"{lane}: invalid serial order for {name}")
            used.add(name)
        for previous, name in zip(names, names[1:]):
            if previous not in events[name]["depends"]:
                events[name]["depends"].append(previous)
    ordered = order_events(rows)
    if present not in events or events[present]["kind"] != "present":
        raise ValueError("present must select the real terminal presentation event")
    durations = {}
    for name, event in events.items():
        start = number(event["start_us"], f"{name} start")
        end = number(event["end_us"], f"{name} end")
        number(event.get("release_us", 0), f"{name} release")
        if end < start:
            raise ValueError(f"{name}: inverted interval")
        durations[name] = end - start

    start, end, latest = finish(events, ordered, durations, {})
    for name, event in events.items():
        if abs(start[name] - event["start_us"]) > uncertainty or abs(end[name] - event["end_us"]) > uncertainty:
            raise ValueError(f"{name}: reconstructed timeline does not match observation")
    path = []
    node = present
    while node is not None:
        path.append(node)
        node = latest[node]
    path.reverse()

    # Reverse propagation retains zero-slack alternatives at merge points.
    # Work independent of this Present is absent from the slack table.
    deadline = {present: end[present]}
    for name in reversed(ordered):
        if name in deadline:
            for parent in events[name]["depends"]:
                deadline[parent] = min(deadline.get(parent, math.inf), deadline[name] - durations[name])
    slack = {name: max(0, deadline[name] - end[name]) for name in ordered if name in deadline}
    critical = defaultdict(float)
    for name in path:
        critical[events[name]["kind"]] += durations[name] / 1000

    wait_intervals = []
    for wait in trace.get("waits", []):
        arrival, signal, resume = (wait[key] for key in ("arrival", "signal", "resume"))
        if any(name not in events for name in (arrival, signal, resume)) or signal not in events[resume]["depends"]:
            raise ValueError("a fence wait must name recorded events and a signal dependency")
        if arrival not in events[resume]["depends"]:
            raise ValueError("a fence wait must include the recorded arrival dependency")
        wait_intervals.append(dict(wait, wait_until_signal_ms=max(0, end[signal] - end[arrival]) / 1000,
                                   ready_to_resume_ms=max(0, start[resume] - max(end[signal], end[arrival])) / 1000))

    report = dict(present_ms=end[present] / 1000, clock_uncertainty_us=uncertainty,
                  critical_path=path, critical_path_kind_ms=dict(critical),
                  critical_release_gap_ms=max(0, end[present] / 1000 - sum(critical.values())),
                  present_ancestors_slack_us=slack, fence_waits=wait_intervals,
                  observed=observed(rows, events[present]["end_us"], uncertainty), candidates={})
    for label, candidate in trace.get("candidates", {}).items():
        replace = candidate["replace_us"]
        extra = candidate.get("contention_us", {})
        if not replace or not (replace.keys() | extra.keys()) <= events.keys() or present in replace:
            raise ValueError(f"{label}: select existing work events and keep Present")
        for name, value in list(replace.items()) + list(extra.items()):
            number(value, f"{label} {name} replacement")
        optimistic = durations | dict.fromkeys(replace, 0)
        ideal = finish(events, ordered, optimistic, {})[1][present]
        simulated = finish(events, ordered, durations | replace, extra)[1][present]
        report["candidates"][label] = dict(
            zero_duration_upper_bound_ms=(end[present] - ideal) / 1000,
            predicted_delta_ms=(end[present] - simulated) / 1000,
            measured=False)
    return report


def self_test():
    def event(name, kind, start, end, deps=(), release=0):
        return dict(id=name, kind=kind, start_us=start, end_us=end, depends=list(deps), release_us=release)

    trace = dict(clock="qpc-us", coverage="complete", uncertainty_us=0, present="present", events=[
        event("cpu", "cpu", 0, 900),
        event("bg", "gpu", 0, 1500),
        event("prepare", "cpu", 900, 2000, ("cpu",)),
        event("draw", "gpu", 2000, 2900, ("bg", "prepare")),
        event("scan", "display", 2550, 2650, release=2550),
        event("present", "present", 2900, 3000, ("draw", "scan")),
    ], candidates={
        "prepare": dict(replace_us={"prepare": 300}, contention_us={"draw": 100}),
        "background": dict(replace_us={"bg": 0}),
        "costly": dict(replace_us={"prepare": 1200}),
    })
    result = calculate(trace)
    assert result["present_ms"] == 3.0
    assert result["critical_path"] == ["cpu", "prepare", "draw", "present"]
    assert result["candidates"]["prepare"]["zero_duration_upper_bound_ms"] == 0.25
    assert result["candidates"]["prepare"]["predicted_delta_ms"] == 0.25
    assert result["candidates"]["background"]["predicted_delta_ms"] == 0
    assert result["candidates"]["costly"]["predicted_delta_ms"] == -0.1
    origin = 2 ** 57  # Absolute QPC ticks must retain their integer precision.
    raw = dict(clock="qpc-ticks", qpc_hz=1_000_000, origin_qpc=origin, queue_clocks={
        "copy": dict(hz=2_000_000, anchors=[[10, origin], [4010, origin + 2000]]),
        "compute": dict(hz=1_000_000, anchors=[[20, origin], [2020, origin + 2000]]),
        "direct": dict(hz=4_000_000, anchors=[[30, origin], [8030, origin + 2000]]),
    }, lost_events=0, coverage="complete", uncertainty_us=0, present="present", events=[],
        serial_lanes={"direct": ["rays", "draw"]},
        waits=[dict(arrival="wait", signal="copy", resume="publish")])

    def add(name, kind, clock, start, end, deps=()):
        raw["events"].append(dict(id=name, kind=kind, lane=clock, clock=clock,
                                  start_tick=start, end_tick=end, depends=list(deps)))

    add("stream", "streaming", "qpc", origin, origin + 200)
    add("resident", "residency", "qpc", origin + 200, origin + 400, ("stream",))
    add("copy", "copy", "copy", 810, 1610, ("resident",))
    add("compute", "compute", "compute", 420, 820, ("resident",))
    add("wait", "sync", "qpc", origin + 200, origin + 200, ("stream",))
    add("publish", "cpu", "qpc", origin + 800, origin + 900, ("wait", "copy", "compute"))
    add("rays", "dxr", "direct", 3630, 4830, ("publish",))
    add("draw", "gpu", "direct", 4830, 5630)
    add("present", "present", "qpc", origin + 1400, origin + 1500, ("draw",))
    report = calculate(raw)
    assert report["present_ms"] == 1.5
    assert report["observed"]["group_ms"]["lane/direct"]["interval_union_ms"] == .5
    assert dict((tuple(x["groups"]), x["overlap_ms"]) for x in report["observed"]["pairwise_overlap"])[
        ("lane/compute", "lane/copy")] == .4
    assert report["present_ancestors_slack_us"]["copy"] == report["present_ancestors_slack_us"]["compute"] == 0
    assert report["fence_waits"][0]["wait_until_signal_ms"] == .6
    noisy = calculate(dict(raw, uncertainty_us=10))
    assert any(x["groups"] == ["lane/compute", "lane/copy"] and x["lower_bound_ms"] == .38
               for x in noisy["observed"]["pairwise_overlap"])
    for bad in (dict(raw, lost_events=1), dict(raw, queue_clocks=raw["queue_clocks"] | {
            "direct": dict(hz=4_000_000, anchors=[[30, origin], [4030, origin + 1000]])})):
        try:
            calculate(bad)
        except ValueError:
            continue
        raise AssertionError("incomplete trace accepted")
    trace["events"][3]["depends"].remove("prepare")
    try:
        calculate(trace)
    except ValueError:
        return
    raise AssertionError("an unexplained scheduling gap was accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("trace", type=Path, nargs="?")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS calibrated queues, waits, overlap, slack, contention and incomplete-trace rejection")
    elif args.trace:
        print(json.dumps(calculate(json.loads(args.trace.read_bytes())), indent=2))
    else:
        parser.error("provide a calibrated trace or --self-test")
