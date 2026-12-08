#!/usr/bin/env python3
"""Use a VIctory capture for offline trace and component replay, without the title."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

from analyze_workload import graph, pairs, resource_graph


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def command(args, stdout, timeout, allow_failure=False):
    start = perf_counter()
    with stdout.open("wb") as out, stdout.with_suffix(stdout.suffix + ".stderr").open("wb") as err:
        result = subprocess.run([str(x) for x in args], stdout=out, stderr=err, timeout=timeout)
    if result.returncode and not allow_failure:
        raise ValueError(f"{stdout.name} failed with {result.returncode}; see its stderr log")
    return result.returncode, perf_counter() - start


def workflow(binary, capture, output, traces, blocks, pair_count, repeats, gpu_probe):
    frame = capture / "frame.bin"
    if not frame.is_file():
        raise ValueError("use the capture-* directory containing frame.bin")
    output.mkdir()
    identity = {"binary_sha256": sha256(binary), "frame_sha256": sha256(frame),
                "binary": str(binary), "capture": str(capture),
                "snapshot_bytes": {p.name: p.stat().st_size for p in capture.glob("*.bin")},
                "traces": [str(path) for path in traces]}
    save(output / "manifest.json", identity)

    def replay(*args):
        return (binary, "replay", capture, *args)

    for i, trace in enumerate(traces, 1):
        save(output / f"trace-{i}.json", graph(trace))
    workload = output / "workload.tsv"
    command(replay("--workload"), workload, 120)
    save(output / "resource-graph.json", resource_graph(workload))
    results = []
    for i in range(blocks):
        paths = {kind: output / f"component-{i + 1}-{kind}.tsv" for kind in ("aa", "ab")}
        for kind in (("aa", "ab") if i % 2 == 0 else ("ab", "aa")):
            flags = ("--component-control",) if kind == "aa" else ()
            command(replay("--component-bench", "--loops", pair_count, "--component-repeats", repeats, *flags),
                    paths[kind], 120)
        results.append(pairs(paths["ab"], 20, paths["aa"]))

    screening = {}
    for name in results[0]["components"]:
        block_results = [block["components"][name]["screening"] for block in results]
        screening[name] = (
            block_results[0] if blocks >= 3 and len(set(block_results)) == 1
            else "inconclusive"
        )
    save(output / "components.json", {"blocks": results, "screening": screening,
                                      "scope": "component only; validate the frame path before integration"})
    if gpu_probe:
        notes = (capture / "notes.txt").read_text(encoding="utf-8-sig").splitlines()
        omissions = [n for n in notes if n.strip() and not re.match(r"^\d+ submissions, \d+ lists,", n)]
        log = output / "gpu-probe.txt"
        try:
            status, seconds = command(replay("--loops", 3, "--image", output / "replay.png"),
                                      log, 240, allow_failure=True)
        except subprocess.TimeoutExpired:
            status, seconds = None, 240
        text = log.read_text(encoding="utf-8-sig", errors="replace")
        same = "picture: the same bytes as presented" in text
        picture_count = re.search(r"pictures of the loops: (\d+) different", text)
        repeatable = picture_count is not None and int(picture_count[1]) == 1
        save(output / "gpu-probe.json", {"exit_code": status, "wall_seconds": seconds,
                                        "pixel_exact_marker": same, "repeatable_picture": repeatable,
                                        "capture_omissions": omissions,
                                        "eligible_for_gpu_comparison": status == 0 and same and repeatable and not omissions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", action="append", type=Path, default=[])
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--gpu-probe", action="store_true", help="attempt native D3D12 replay and check output eligibility")
    args = parser.parse_args()
    try:
        if min(args.blocks, args.pairs, args.repeats) <= 0:
            raise ValueError("pass positive block, pair and repeat counts")
        workflow(args.binary.resolve(strict=True), args.capture.resolve(strict=True),
                 args.output.resolve(), args.trace, args.blocks, args.pairs, args.repeats, args.gpu_probe)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f"workload replay failed: {error}\n")


if __name__ == "__main__":
    main()
