"""Measure a complete D3D12 replay alongside an independent resident XDNA task."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path
import re
from threading import Event
from time import perf_counter_ns

import numpy as np

from accelerators import Npu
from aie_design import BULK_XOR
from psnr import MS, memory_reader, outside_checkout, save, stats
from round2 import legacy, replay_sample, verify_replay


SIZE = 1 << 20


def run_npu(npu, seed, active, stop):
    words = np.arange(SIZE // 4, dtype="<u4") ^ np.uint32(seed)
    (src, dst), (_, output) = npu.slots[0]
    npu.prepare(0, words.tobytes())
    npu.session.sync(src, True)
    npu.session.sync(dst, True)
    # Warm up on the same buffers. Each following dispatch uses those
    # device-visible allocations without importing or transferring a payload.
    npu.session.dispatch([src, dst])
    spans = []
    active.set()
    while not stop.is_set():
        begin = perf_counter_ns()
        npu.session.dispatch([src, dst])
        spans.append((begin, perf_counter_ns()))
    npu.session.sync(dst, False)
    expected = (words ^ np.uint32(BULK_XOR)).tobytes()
    if ctypes.string_at(output, SIZE) != expected:
        raise RuntimeError("resident XDNA output differs from the integer reference")
    return spans


def compare(options, out, npu, snapshot):
    pairs = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(-1, options.iterations):
            pair = {}
            order = (False, True) if i % 2 == 0 else (True, False)
            for busy in order:
                mode = "concurrent" if busy else "control"
                label = f"{i:02d}-{mode}"
                before = snapshot()
                if busy:
                    active, stop = Event(), Event()
                    work = pool.submit(run_npu, npu, 0x7ef92301 + i, active, stop)
                    try:
                        if not active.wait(timeout=10):
                            raise RuntimeError("resident worker did not warm up")
                        sample = replay_sample(options, out, label)
                    finally:
                        stop.set()
                    spans = work.result()
                    start, end = sample["replay_start_ns"], sample["replay_end_ns"]
                    overlap = sum(max(0, min(b, end) - max(a, start)) for a, b in spans)
                    if not overlap:
                        raise RuntimeError("no XRT dispatch overlapped the replay process")
                    sample.update(npu_host_overlap_ms=overlap / MS, npu_dispatch_intervals_ns=spans)
                else:
                    sample = replay_sample(options, out, label)
                pair[mode] = dict(sample, before=before, after=snapshot())
            if i >= 0:
                pairs.append(pair)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stand-approved", action="store_true")
    for arg in ("legacy", "artifact", "out", "xorcist", "capture"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--expected-png", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    if (not args.stand_approved or not 5 <= args.iterations <= 20
            or not re.fullmatch(r"\d+:\d+:\d+", args.command)
            or not re.fullmatch(r"[0-9a-f]{64}", args.expected_png)):
        parser.error("use the approved stand launcher with a known Draw coordinate and image hash")
    out = outside_checkout(args.out)
    out.mkdir(parents=True, exist_ok=False)
    verify_replay(args, out)
    v7, _ = legacy(args.legacy)
    device = v7.pyxrt.device(0)
    name = device.get_info(v7.pyxrt.xrt_info_device.name)
    del device
    if "Phoenix" not in name:
        raise RuntimeError(f"expected Phoenix, got {name}")
    objects = []
    try:
        v7.init_gpu(objects)
        snapshot = memory_reader(v7, objects)
        setup = snapshot()
        npu = Npu(v7, args.artifact, "bulk", SIZE, SIZE, 1, bridge=v7.build_bridge())
        try:
            allocated = snapshot()
            pairs = compare(args, out, npu, snapshot)
        finally:
            npu.close()
    finally:
        for obj in reversed(objects):
            v7.release(obj)
    deltas = {key: stats([p["concurrent"][key] - p["control"][key] for p in pairs])
              for key in ("frame_gpu_ms", "command_gpu_ms", "wall_ms")}
    save(out / "results.json", dict(status="PASS", npu=name, npu_payload_bytes=2 * SIZE, memory_before=setup,
                                    memory_resident=allocated, pairs=pairs, differences_ms=deltas))


if __name__ == "__main__":
    main()
