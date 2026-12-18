"""GPU-produced bulk traffic through XRT or D3D12 alone, with GPU verification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from accelerators import Npu
from aie_design import BULK_XOR
from bulk_gpu import BulkGpu, build
from psnr import MS, memory_reader, outside_checkout, save, stats
from round2 import legacy


class Shared:
    def __init__(self, v7, device, debug, npu):
        self.v7 = v7
        self.objects = []
        self.resources = []
        size = v7.SIZE
        try:
            for i, (_, (src, dst)) in enumerate(npu.slots):
                v7.SIZE = npu.sizes[0]
                upload = v7.import_resource(device, debug, src, f"bulk input {i}", False, self.objects)
                v7.SIZE = npu.sizes[1]
                output = v7.import_resource(device, debug, dst, f"bulk output {i}", True, self.objects)
                self.resources.append((upload, output))
        finally:
            v7.SIZE = size

    def close(self):
        for obj in reversed(self.objects):
            self.v7.release(obj)


def must_match(errors, slot):
    if errors:
        raise RuntimeError(f"GPU found {errors} words that did not match in slot {slot}")


def sample(route, gpu, npu, imported, seeds, pool):
    """Keep the previous output alive until its GPU consumer fence has retired."""
    completed = []
    pending = None

    def submit_npu(slot):
        start = perf_counter_ns()
        _, phases = npu.execute(slot, read=False)
        return start, perf_counter_ns(), phases

    def retire(slot, seed, start, produced, future=None):
        npu_start, npu_end, phases = future.result() if future is not None else (None, None, {})
        verify_start = perf_counter_ns()
        source = imported.resources[slot][1] if future is not None else None
        must_match(gpu.verify(slot, seed, source), slot)
        end = perf_counter_ns()
        completed.append(dict(phases, start_ns=start, produced_ns=produced, npu_start_ns=npu_start,
                              npu_end_ns=npu_end, verify_start_ns=verify_start, end_ns=end))

    begin = perf_counter_ns()
    for i, seed in enumerate(seeds):
        slot = i % 2 if route == "double" else 0
        start = perf_counter_ns()
        gpu.produce(slot, seed, imported.resources[slot][0] if route != "gpu" else None)
        produced = perf_counter_ns()
        if route == "gpu":
            retire(slot, seed, start, produced)
        else:
            current = (slot, seed, start, produced, pool.submit(submit_npu, slot))
            if route == "serial":
                retire(*current)
            else:
                if pending is not None:
                    retire(*pending)
                pending = current
    if pending is not None:
        retire(*pending)
    return dict(wall_ms=(perf_counter_ns() - begin) / MS,
                flight_ms=stats([(job["end_ns"] - job["start_ns"]) / MS for job in completed]),
                jobs=completed)


def retained(gpu, npu, imported, repeats):
    seeds = [0xD431932A, 0x7C198558]
    samples = {}
    for mode in ("recompute", "held"):
        start = perf_counter_ns()
        count = 0
        for take in range(repeats):
            for slot, seed in enumerate(seeds):
                src, dst = imported.resources[slot]
                if take == 0 or mode == "recompute":
                    gpu.produce(slot, seed, src)
                    npu.execute(slot, read=False)
                    count += 1
                must_match(gpu.verify(slot, seed, dst), slot)
        samples[mode] = dict(wall_ms=(perf_counter_ns() - start) / MS, verified=2 * repeats,
                             full_payload_handoffs=count, payload_bytes=count * npu.sizes[0])
    return samples


def run_case(v7, v9, dll, device, info, bridge, artifact, iterations, snapshot):
    contract = json.loads((artifact / "design.json").read_bytes())
    size = int(contract["payload_bytes"])
    if size not in (1 << 20, 4 << 20, 16 << 20) or contract["xor_mask"] != BULK_XOR:
        raise ValueError("the bulk artifact must match the XOR contract and buffer size")
    before = snapshot()
    gpu = BulkGpu(v7, dll, device, size)
    npu = Npu(v7, artifact, "bulk", size, size, 2, bridge=bridge, shared=True)
    imported = Shared(v7, device, info, npu)
    after = snapshot()
    # A deliberately stale generation must fail at every word, including the
    # tail. The sequence then checks the correct seed without rebuilding it.
    seed = 0xAA03B918
    gpu.produce(0, seed, imported.resources[0][0])
    npu.execute(0, read=False)
    if gpu.verify(0, seed + 1, imported.resources[0][1]) != size // 4:
        raise RuntimeError("the negative generation control did not detect every stale word")
    must_match(gpu.verify(0, seed, imported.resources[0][1]), 0)
    result = dict(size=size, bytes_per_sample=32 << 20, xrt_artifact=contract,
                  allocations=dict(gpu_default=2 * size, shared_pinned=4 * size, status=12),
                  before_setup=before, after_setup=after, samples={})
    for route in ("gpu", "serial", "double"):
        result["samples"][route] = []
    jobs = result["bytes_per_sample"] // size
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(-1, iterations):
            seeds = [((i + 2) * 1024 + j) * 1027 + 7 for j in range(jobs)]
            routes = ("gpu", "serial", "double") if i % 2 == 0 else ("double", "serial", "gpu")
            for route in routes:
                record = sample(route, gpu, npu, imported, seeds, pool)
                v9.debug_check(info, f"bulk {route}")
                if i >= 0:
                    record["memory_after"] = snapshot()
                    result["samples"][route].append(record)
    result["summary"] = {}
    for route, samples in result["samples"].items():
        timings = stats([item["wall_ms"] for item in samples])
        timings["active_GiB_s_at_p50"] = result["bytes_per_sample"] / ((1 << 30) * timings["p50"] / 1000)
        result["summary"][route] = timings
    result["reuse"] = retained(gpu, npu, imported, 5)
    v9.debug_check(info, "bulk retained")
    imported.close()
    npu.close()
    gpu.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stand-approved", action="store_true")
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if not args.stand_approved or not 1 <= args.iterations <= 20:
        parser.error("use the approved stand launcher")
    v7, v9 = legacy(args.legacy)
    out = outside_checkout(args.out)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "results.json"
    report = dict(status="RUNNING", cases=[])
    save(path, report)
    try:
        device = v7.pyxrt.device(0)
        name = device.get_info(v7.pyxrt.xrt_info_device.name)
        del device
        if "Phoenix" not in name:
            raise RuntimeError(f"expected Phoenix, got {name}")
        report["npu"] = name
        objects = []
        gpu, debug, _, _ = v7.init_gpu(objects)
        snapshot = memory_reader(v7, objects)
        bridge = v7.build_bridge()
        dll = build(v9, out)
        for artifact in args.artifacts:
            report["cases"].append(run_case(v7, v9, dll, gpu, debug, bridge, artifact, args.iterations, snapshot))
            save(path, report)
        for item in reversed(objects):
            v7.release(item)
        report["status"] = "PASS"
        save(path, report)
        print(path, flush=True)
    except BaseException as error:
        report.update(status="FAIL", error=repr(error))
        save(path, report)
        print(report["error"], file=sys.stderr, flush=True)
        # A failed submit can leave either device owning the shared pages.
        os._exit(2)


if __name__ == "__main__":
    main()
