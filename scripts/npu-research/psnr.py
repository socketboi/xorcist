"""Compare exact RGB squared-error totals for Xorcist replay diagnostics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import threading
from time import perf_counter_ns

import numpy as np


SIDE = 1024  # Fixed row-major INT8 x INT8 -> INT32 shape in V8/V9.
OPERAND_BYTES = SIDE * SIDE
OUTPUT_BYTES = OPERAND_BYTES * 4
MS = 1_000_000


def direct_scores(frames):
    """Same unsigned-byte subtraction, square and integer sum as replay."""
    result = np.zeros((len(frames), len(frames)), dtype=np.int64)
    for i, a in enumerate(frames):
        for j in range(i):
            delta = np.subtract(a, frames[j], dtype=np.int16)
            result[i, j] = result[j, i] = np.square(delta, dtype=np.int32).sum(dtype=np.int64)
    return result


def pack(frames, first, blocks):
    count, channels = frames.shape
    active = blocks * count
    a = np.zeros((SIDE, SIDE), dtype=np.int8)
    for block in range(blocks):
        start = (first + block) * SIDE
        pixels = frames[:, start:min(start + SIDE, channels)]
        # Flip the high bit for x - 128, including 0 -> -128 and 255 -> 127.
        a[block * count:(block + 1) * count, :pixels.shape[1]] = (pixels ^ np.uint8(128)).view(np.int8)
    norms = np.einsum("ij,ij->i", a[:active], a[:active], dtype=np.int32).reshape(blocks, count)
    return a, np.ascontiguousarray(a.T), norms


def reduce_blocks(matrix, norms):
    blocks, count = norms.shape
    indices = np.arange(blocks)[:, None] * count + np.arange(count)
    dots = matrix[indices[:, :, None], indices[:, None, :]]
    errors = norms[:, :, None] + norms[:, None, :] - 2 * dots
    return errors.sum(axis=0, dtype=np.int64)


def packed_scores(frames, execute, per_dispatch=None):
    count, channels = frames.shape
    result = np.zeros((count, count), dtype=np.int64)
    blocks = (channels + SIDE - 1) // SIDE
    capacity = SIDE // count
    for first in range(0, blocks, capacity):
        start = perf_counter_ns()
        a, b, norms = pack(frames, first, min(capacity, blocks - first))
        packed = perf_counter_ns()
        matrix, timing = execute(a, b)
        read = perf_counter_ns()
        result += reduce_blocks(matrix, norms)
        end = perf_counter_ns()
        if per_dispatch is not None:
            per_dispatch.append(dict(timing, pack_ms=(packed - start) / MS,
                                     multiply_and_read_ms=(read - packed) / MS,
                                     reduce_ms=(end - read) / MS))
    return result


def self_test():
    def integer_dot(a, b):
        rows = np.flatnonzero(a.any(axis=1))
        matrix = np.zeros((SIDE, SIDE), dtype=np.int32)
        # Use Python integers independently of the packing/reduction arithmetic.
        lhs, rhs = a[rows].tolist(), b[:, rows].T.tolist()
        for i, row in zip(rows, lhs):
            for j, column in zip(rows, rhs):
                matrix[i, j] = sum(x * y for x, y in zip(row, column))
        return matrix, {}

    frames = np.random.default_rng(42).integers(0, 256, (4, SIDE + 7), dtype=np.uint8)
    frames[0] = 0
    frames[1] = 255
    frames[2] = frames[0]
    reference = [[sum((int(x) - int(y)) ** 2 for x, y in zip(a, b))
                  for b in frames] for a in frames]
    for scores in (direct_scores(frames), packed_scores(frames, integer_dot)):
        np.testing.assert_array_equal(scores, reference)
        assert scores[0, 1] == (SIDE + 7) * 65025
        assert scores[0, 2] == 0
    # Force signed 32-bit and unsigned 32-bit overflow in the full total.
    extremes = np.zeros((2, 66_100), dtype=np.uint8)
    extremes[1] = 255
    expected = 66_100 * 65025
    assert expected > 2**32
    assert direct_scores(extremes)[0, 1] == expected

    def paired_integer_dot(a, b):
        # The reduction only consumes the 2x2 diagonal blocks in this case.
        used = math.ceil(extremes.shape[1] / SIDE)
        a = a[:2 * used].reshape(used, 2, SIDE)
        b = b[:, :2 * used].T.reshape(used, 2, SIDE)
        products = np.einsum("bik,bjk->bij", a, b, dtype=np.int32)
        matrix = np.zeros((SIDE, SIDE), dtype=np.int32)
        for i, block in enumerate(products):
            matrix[2 * i:2 * i + 2, 2 * i:2 * i + 2] = block
        return matrix, {}

    assert packed_scores(extremes, paired_integer_dot)[0, 1] == expected


class ProcessMemory(c.Structure):
    _fields_ = [("cb", c.c_uint32), ("PageFaultCount", c.c_uint32)] + [
        (name, c.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")
    ]


class VideoMemory(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in (
        "budget", "current_usage", "available_for_reservation", "current_reservation")]


def memory_reader(v7, objects):
    process_memory = v7.bind(v7.win, "K32GetProcessMemoryInfo", v7.I, v7.P,
                            c.POINTER(ProcessMemory), v7.U)
    process = v7.bind(v7.win, "GetCurrentProcess", v7.P)()
    adapter = v7.P()
    iid = v7.guid("645967a4-1392-4310-a798-8053ce3e93fd")  # IDXGIAdapter3.
    # init_gpu keeps factory, adapter, device, debug queue, queue and fence in order.
    base = objects[1]
    v7.check(v7.method(base, 0, v7.HR, v7.G, v7.PP)(
        base, c.byref(iid), c.byref(adapter)), "IDXGIAdapter3")
    objects.append(adapter)
    query = v7.method(adapter, 14, v7.HR, v7.U, v7.I, c.POINTER(VideoMemory))

    def snapshot():
        mem = ProcessMemory()
        mem.cb = c.sizeof(mem)
        if not process_memory(process, c.byref(mem), mem.cb):
            raise RuntimeError("GetProcessMemoryInfo failed")
        result = dict(working_set=mem.WorkingSetSize, peak_working_set=mem.PeakWorkingSetSize,
                      private_commit=mem.PrivateUsage, peak_process_commit=mem.PeakPagefileUsage)
        for segment, name in enumerate(("dxgi_local", "dxgi_nonlocal")):
            video = VideoMemory()
            hr = query(adapter, 0, segment, c.byref(video))
            result[name] = ({"hresult": f"{hr & 0xFFFFFFFF:#010x}"} if hr < 0 else
                            {field: getattr(video, field) for field, _ in video._fields_})
        return result

    return snapshot


def span(fn):
    start = perf_counter_ns()
    result = fn()
    return result, start, perf_counter_ns()


def concurrent(pool, scores, graphics):
    gate = threading.Barrier(3, timeout=15)

    def worker(fn):
        gate.wait()
        return span(fn)

    started = perf_counter_ns()
    compute = pool.submit(worker, scores)
    draw = pool.submit(worker, graphics)
    gate.wait()
    return compute.result(), draw.result(), (perf_counter_ns() - started) / MS


def stats(values):
    ordered = sorted(values)
    return dict(n=len(ordered), p50=statistics.median(ordered),
                p95=ordered[math.ceil(0.95 * len(ordered)) - 1])


def run_case(options, case, expected_graphics, snapshot, gpu_multiply, npu_multiply,
             graphics, debug_check, report):
    width, height, count = case
    channels = width * height * 3
    dispatches = math.ceil(math.ceil(channels / SIDE) / (SIDE // count))
    case_report = dict(width=width, height=height, images=count, rgb_bytes=channels * count,
                       draws=options.draws, dispatches=dispatches,
                       operand_bytes_per_dispatch=2 * OPERAND_BYTES,
                       output_bytes_per_dispatch=OUTPUT_BYTES, samples={})
    report["cases"].append(case_report)
    # Alternate which route goes first in every iteration using the same input.
    types = ("cpu", "gpu", "npu")
    labels = ["graphics"] + [name for route in types for name in (route, route + "+graphics")]
    for label in labels:
        case_report["samples"][label] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        # Start both worker threads before the first timed sample.
        concurrent(pool, lambda: None, lambda: None)
        for i in range(-1, options.iterations):
            frames = np.random.default_rng(50691 + i).integers(0, 256, (count, channels), dtype=np.uint8)
            frames[0, :37] = 0
            frames[1, :37] = 255
            expected = direct_scores(frames)
            # One cross-check per frame shape with scalar arithmetic, including a tail.
            if i == -1:
                scalar = sum((x - y) ** 2 for x, y in zip(frames[0].tobytes(), frames[1].tobytes()))
                if expected[0, 1] != scalar:
                    raise RuntimeError("CPU and scalar references disagree")
            order = labels[i % len(labels):] + labels[:i % len(labels)]
            if i % 2:
                order.reverse()
            for label in order:
                per_dispatch = []
                multiply = {"gpu": gpu_multiply, "npu": npu_multiply}.get(label.split("+")[0])

                def compute():
                    if multiply is None:
                        return direct_scores(frames)
                    return packed_scores(frames, multiply, per_dispatch)

                before = snapshot()
                if label == "graphics":
                    draw, start, end = span(graphics)
                    result = None
                    metrics = dict(wall_ms=(end - start) / MS, graphics_wall_ms=(end - start) / MS)
                elif "+" in label:
                    (result, start, end), (draw, draw_start, draw_end), wall = concurrent(
                        pool, compute, graphics)
                    metrics = dict(wall_ms=wall, scores_wall_ms=(end - start) / MS,
                                   graphics_wall_ms=(draw_end - draw_start) / MS,
                                   host_overlap_ms=max(0, min(end, draw_end) - max(start, draw_start)) / MS)
                else:
                    result, start, end = span(compute)
                    draw = None
                    metrics = dict(wall_ms=(end - start) / MS, scores_wall_ms=(end - start) / MS)
                after = snapshot()
                if result is not None:
                    np.testing.assert_array_equal(result, expected, err_msg=label)
                if draw is not None:
                    timings, pixels = draw
                    if pixels != expected_graphics:
                        raise RuntimeError("D3D12 offscreen output differed")
                    metrics["graphics_gpu_ms"] = [t["gpu_ms"] for t in timings]
                    metrics["graphics_end_to_end_draw_ms"] = [
                        t["end_to_end_ms"] for t in timings]
                debug_check(label)
                if i >= 0:
                    case_report["samples"][label].append(dict(metrics, iteration=i,
                        dispatch=per_dispatch, memory_before=before, memory_after=after))
    case_report["summary_ms"] = {}
    for label, samples in case_report["samples"].items():
        summary = {k: stats([s[k] for s in samples]) for k in (
            "wall_ms", "scores_wall_ms", "graphics_wall_ms", "host_overlap_ms") if k in samples[0]}
        for key in ("graphics_gpu_ms", "graphics_end_to_end_draw_ms"):
            if key in samples[0]:
                summary[key] = stats([v for s in samples for v in s[key]])
        case_report["summary_ms"][label] = summary
        print(f"{width}x{height} x {count} {label}: {summary}", flush=True)


def outside_checkout(path):
    path = path.resolve()
    if any((parent / marker).exists()
           for parent in (path, *path.parents) for marker in (".git", ".xorcist-root")):
        raise ValueError(f"Evidence path must be outside Git: {path}")
    return path


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def hardware(options):
    legacy = options.legacy.resolve()
    sys.path.insert(0, str(legacy))
    import xorcist_npu_bench_v7 as v7
    import xorcist_npu_gemm_v8 as v8
    import xorcist_npu_v9 as v9

    if v9.digest(v7.__file__) != v9.EXPECTED_V7:
        raise RuntimeError("V7 does not match the hardware-qualified bridge used by V9")
    device = v7.pyxrt.device(0)
    name = device.get_info(v7.pyxrt.xrt_info_device.name)
    del device
    if "Phoenix" not in name:
        raise RuntimeError(f"Expected Phoenix, got {name}")
    out = outside_checkout(options.out)
    out.mkdir(parents=True, exist_ok=False)
    report_path = out / "results.json"
    example = options.example or v8.DEFAULT_EXAMPLE
    report = dict(status="RUNNING", host=platform.node(), os=platform.platform(), device=name,
                  numpy=np.__version__, python=platform.python_version(), cases=[],
                  sources={Path(p).name: v9.digest(p)
                           for p in (v7.__file__, v8.__file__, v9.__file__, __file__, example)},
                  graphics=dict(width=1280, height=720, rounds=32, d3d12_debug_layer=True))
    save(report_path, report)
    objects = []
    try:
        start = perf_counter_ns()
        xrt_bridge = v7.build_bridge()
        gpu_bridge = v9.build_gpu(out)
        artifact = v8.compile_case(example.resolve(), out / "int8", "int8")
        report["offline_build_and_compile_ms"] = (perf_counter_ns() - start) / MS
        report["artifact_sha256"] = artifact[2]
        start = perf_counter_ns()
        gpu, info, _, _ = v7.init_gpu(objects)
        desc = v7.AdapterDesc()
        adapter = objects[1]
        v7.check(v7.method(adapter, 10, v7.HR, c.POINTER(v7.AdapterDesc))(
            adapter, c.byref(desc)), "Radeon description")
        report["adapter"] = dict(name=desc.Description, vendor=desc.VendorId, device=desc.DeviceId,
                                 luid=[desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart])
        snapshot = memory_reader(v7, objects)
        report["memory_before_workloads"] = snapshot()
        gpu_work = v9.GPUWork(gpu_bridge, gpu, 0, 1280, 720, 32)
        gfx = v9.GPUWork(gpu_bridge, gpu, 2, 1280, 720, 32)
        npu = v9.NPU(artifact, xrt_bridge, (OPERAND_BYTES, OPERAND_BYTES, OUTPUT_BYTES))
        slot = npu.slot()
        report["device_setup_ms"] = (perf_counter_ns() - start) / MS
        report["memory_after_workloads"] = snapshot()
        report["allocated_payload_bytes"] = dict(npu_one_slot=2 * OPERAND_BYTES + OUTPUT_BYTES,
            gpu_gemm_buffers=4 * OPERAND_BYTES + 3 * OUTPUT_BYTES,
            gpu_graphics_texture_and_readback_min=2 * 1280 * 720 * 4)
        save(report_path, report)

        def gpu_multiply(a, b):
            start = perf_counter_ns()
            gpu_work.prepare((a.tobytes(), b.tobytes()))
            prepared = perf_counter_ns()
            timing = gpu_work.run()
            complete = perf_counter_ns()
            raw = gpu_work.read()
            return np.frombuffer(raw, dtype="<i4").reshape(SIDE, SIDE), dict(
                prepare_upload_and_poison_ms=(prepared - start) / MS, run_gpu_ms=timing["gpu_ms"],
                run_host_ms=(complete - prepared) / MS, readback_ms=(perf_counter_ns() - complete) / MS)

        def npu_multiply(a, b):
            start = perf_counter_ns()
            npu.prepare(slot, (a.tobytes(), b.tobytes()))
            prepared = perf_counter_ns()
            timing = npu.run(slot)
            complete = perf_counter_ns()
            raw = npu.read(slot)
            return np.frombuffer(raw, dtype="<i4").reshape(SIDE, SIDE), dict(
                prepare_copy_and_poison_ms=(prepared - start) / MS, submit_wait_ms=timing["dispatch_ms"],
                sync_in_ms=timing["sync_in_ms"], sync_out_ms=timing["sync_out_ms"],
                host_sync_and_dispatch_ms=(complete - prepared) / MS,
                cpu_read_ms=(perf_counter_ns() - complete) / MS)

        def graphics():
            timings = []
            raw = None
            for _ in range(options.draws):
                start = perf_counter_ns()
                timing = gfx.run()
                raw = gfx.read()
                timings.append(dict(timing, end_to_end_ms=(perf_counter_ns() - start) / MS))
            return timings, raw

        expected_graphics = v9.gfx_reference(1280, 720, 32)
        for case in options.case:
            run_case(options, case, expected_graphics, snapshot, gpu_multiply, npu_multiply,
                     graphics, lambda label: v9.debug_check(info, label), report)
            save(report_path, report)
        for work in (gfx, gpu_work, npu):
            work.close()
        for obj in reversed(objects):
            v7.release(obj)
        report["status"] = "PASS"
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = repr(error)
        save(report_path, report)
        # V7/V9 fail closed when a device may still own the submitted buffers.
        print(report["error"], file=sys.stderr, flush=True)
        os._exit(2)
    save(report_path, report)
    print(report_path, flush=True)


def shape(value):
    try:
        width, height, count = map(int, value.lower().split("x"))
        if 1 <= width <= 1920 and 1 <= height <= 1080 and 2 <= count <= 32:
            return width, height, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use WIDTHxHEIGHTxIMAGES, up to 1920x1080 and 2..32 images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--stand-approved", action="store_true")
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--example", type=Path)
    parser.add_argument("--case", type=shape, action="append")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--draws", type=int, default=12)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS exact RGB squared error, signed extrema, padded tail and 64-bit total")
        return
    if not (args.stand_approved and args.legacy and args.out):
        parser.error("hardware mode requires the approved stand launcher")
    if not (5 <= args.iterations <= 60 and 1 <= args.draws <= 120):
        parser.error("iterations must be 5..60 and draws 1..120")
    args.case = args.case or [(96, 64, 2), (320, 180, 8), (1280, 720, 8)]
    hardware(args)


if __name__ == "__main__":
    main()
