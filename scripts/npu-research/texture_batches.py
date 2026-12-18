"""Model exact texture publication and count byte traffic in saved Xorcist profiles."""

import argparse
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
import re
import statistics


@dataclass(frozen=True)
class Request:
    queue: str
    ready_us: int
    consume_us: int
    retire_us: int
    resource: str
    backing_generation: int
    contents_generation: int
    layout: str
    subresource: str
    first_byte: int
    byte_count: int

    @property
    def key(self):
        return (self.queue, self.resource, self.backing_generation, self.contents_generation,
                self.layout, self.subresource, self.first_byte, self.byte_count)


def plan(requests, budget):
    materialized = {}
    batches = []
    current = None
    naive_bytes = saves = 0
    for r in sorted(requests, key=lambda x: (x.ready_us, x.queue, x.consume_us)):
        if not (0 <= r.ready_us <= r.consume_us < r.retire_us and r.byte_count > 0 and r.first_byte >= 0):
            raise ValueError(f"{r.resource}: invalid byte range or lifetime")
        # A generation-qualified request can keep a previously produced result
        # live, including an in-flight producer, only while the lease survives.
        naive_bytes += r.byte_count
        previous = materialized.get(r.key)
        if previous is not None:
            item, batch = previous
            if r.ready_us < item["until"]:
                item["until"] = max(item["until"], r.retire_us)
                batch["deadline_us"] = min(batch["deadline_us"], r.consume_us)
                saves += 1
                continue
        if (current is None or current["queue"] != r.queue or current["ready_us"] != r.ready_us
                or current["bytes"] + r.byte_count > budget):
            current = dict(queue=r.queue, ready_us=r.ready_us, deadline_us=r.consume_us, bytes=0, items=[])
            batches.append(current)
        current["bytes"] += r.byte_count
        current["deadline_us"] = min(current["deadline_us"], r.consume_us)
        item = dict(key=r.key, begin=r.ready_us, until=r.retire_us, bytes=r.byte_count)
        current["items"].append(item)
        materialized[r.key] = item, current

    # This is the size of distinct planned publications held through their
    # consumers. It does not include unrelated resources or accelerator scratch.
    endpoints = []
    for batch in batches:
        for item in batch["items"]:
            endpoints.extend(((item["begin"], item["bytes"]), (item["until"], -item["bytes"])))
    peak = live = 0
    for _, delta in sorted(endpoints):
        live += delta
        peak = max(peak, live)
    return dict(naive_bytes=naive_bytes, publication_bytes=sum(b["bytes"] for b in batches),
                reused_requests=saves, batches=len(batches), planned_peak_bytes=peak,
                payloads=[dict(batch, items=len(batch["items"])) for batch in batches])


DECODE_LOG = re.compile(
    r"texture detiling per frame: on the PC ([\d.]+) ms for ([\d.]+) MB \(([\d.]+) textures\);"
    r" on the card \(XORCIST_GPU_DETILE=([^)]*)\) ([\d.]+) textures in (\d+) dispatches,"
    r" the PC copying ([\d.]+) MB as laid out in ([\d.]+) ms,.*?MB by swizzle mode: (.*)$")
MODE = re.compile(r"([A-Z0-9_]+) ([\d.]+)")


def describe_windows(path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            match = DECODE_LOG.search(line)
            if not match:
                continue
            cpu, read, count, toggle, gpu_count, calls, staged, stage, modes = match.groups()
            rows.append(dict(cpu_detile_ms=float(cpu), cpu_detile_mb=float(read), cpu_textures=float(count),
                             gpu_mode=toggle, gpu_textures=float(gpu_count), gpu_dispatches=int(calls),
                             host_staging_mb=float(staged), host_staging_ms=float(stage),
                             modes={name: float(volume) for name, volume in MODE.findall(modes)}))
    if not rows:
        raise ValueError(f"{path}: no detile profiling windows")
    values = sorted(row["cpu_detile_ms"] for row in rows)
    max_bytes = max(rows, key=lambda row: row["cpu_detile_mb"])
    return dict(windows=len(rows), gpu_modes=sorted({row["gpu_mode"] for row in rows}),
                cpu_detile_p50_ms=statistics.median(values), cpu_detile_p95_ms=values[math.ceil(0.95 * len(values)) - 1],
                largest_cpu_detile_by_bytes=max_bytes,
                distinct_layouts=sorted({mode for row in rows for mode in row["modes"]}))


def self_test():
    tile = 65536

    def request(resource, generation, ready, retire, backing=1, first=0, plane="mip0"):
        return Request("direct", ready, ready + 1, retire, resource, backing,
                       generation, "64KB_D", plane, first, tile)

    requests = [request("A", 1, 0, 10), request("B", 1, 0, 5), request("A", 1, 2, 20),
                request("A", 2, 3, 10), request("A", 2, 3, 10, backing=2),
                request("A", 2, 3, 10, backing=2, first=tile), request("A", 1, 20, 25)]
    result = plan(requests, 2 * tile)
    assert result["naive_bytes"] == 7 * tile
    assert result["publication_bytes"] == 6 * tile
    assert result["reused_requests"] == 1
    assert result["batches"] == 4
    assert result["planned_peak_bytes"] == 5 * tile
    log = ("texture detiling per frame: on the PC 1.24 ms for 16.0 MB (2.0 textures); on the card "
           "(XORCIST_GPU_DETILE=1) 3.0 textures in 16 dispatches, the PC copying 8.0 MB as laid out in "
           "0.95 ms, 0.0 stagings made for the card, 0.0 refused; MB by swizzle mode: 4KB_S 8.0, 64KB_D 16.0")
    match = DECODE_LOG.search(log)
    assert match and match[6] == "16" and MODE.findall(match[9]) == [("4KB_S", "8.0"), ("64KB_D", "16.0")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--profile", type=Path, action="append")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--capacity-mib", type=int, default=16)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS batching, immutable reuse, remap, byte range and lease expiry")
    elif args.profile:
        print(json.dumps({str(path): describe_windows(path) for path in args.profile}, indent=2))
    elif args.requests and args.capacity_mib > 0:
        rows = json.loads(args.requests.read_bytes())
        keys = {field.name for field in fields(Request)}
        if any(set(row) != keys for row in rows):
            parser.error("request rows must contain exactly the Request fields")
        print(json.dumps(plan([Request(**row) for row in rows], args.capacity_mib * (1 << 20)), indent=2))
    else:
        parser.error("provide profiling logs or a request journal")
