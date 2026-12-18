"""Verify and time independent NPU reduction, XG detile and captured GPU work."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
from time import perf_counter_ns

import numpy as np

from accelerators import GpuDetile, Npu, SharedDetile, detile_bridge, digest, r32_fixture
from aie_design import BLOCKS, CHANNELS, DETILE_TILES, FRAMES, PAIRS, WORKERS
from psnr import MS, direct_scores, memory_reader, outside_checkout, save, stats


STRIDE = WORKERS * BLOCKS * CHANNELS
PARTIAL_BYTES = WORKERS * PAIRS * 4
PAIRS_INDEX = np.tril_indices(FRAMES, -1)


def score_inputs(frames):
    for first in range(0, frames.shape[1], STRIDE):
        source = frames[:, first:first + STRIDE]
        batch = np.zeros((FRAMES, STRIDE), dtype=np.uint8)
        batch[:, :source.shape[1]] = source
        yield batch.reshape(FRAMES, -1, CHANNELS).transpose(1, 0, 2).tobytes()


def add_partials(data, sums):
    partials = np.frombuffer(data, dtype="<i4").reshape(WORKERS, PAIRS)
    if np.any((partials < 0) | (partials > BLOCKS * CHANNELS * 65025)):
        raise RuntimeError("compact AIE reduction returned an impossible partial")
    sums += partials.sum(axis=0, dtype=np.int64)


def compact_self_test():
    frames = np.zeros((FRAMES, STRIDE + 5), dtype=np.uint8)
    frames[1] = 255
    frames[2, -3:] = 255
    frames[3, ::2048] = 128
    sums = np.zeros(PAIRS, dtype=np.int64)
    for packet in score_inputs(frames):
        block_bytes = BLOCKS * FRAMES * CHANNELS
        partials = []
        for offset in range(0, len(packet), block_bytes):
            blocks = np.frombuffer(packet[offset:offset + block_bytes], dtype=np.uint8)
            images = blocks.reshape(BLOCKS, FRAMES, CHANNELS).transpose(1, 0, 2).reshape(FRAMES, -1)
            partials.append(direct_scores(images)[PAIRS_INDEX].astype("<i4"))
        add_partials(np.asarray(partials).tobytes(), sums)
    np.testing.assert_array_equal(sums, direct_scores(frames)[PAIRS_INDEX])
    assert sums[0] == (STRIDE + 5) * 65025 and sums[0] > 2**32
    corrupt = np.full((WORKERS, PAIRS), -1, dtype="<i4")
    try:
        add_partials(corrupt.tobytes(), sums)
    except RuntimeError:
        return
    raise AssertionError("an invalid device partial was accepted")


def legacy(directory):
    sys.path.insert(0, str(directory.resolve()))
    import xorcist_npu_bench_v7 as v7
    import xorcist_npu_v9 as v9
    if v9.digest(v7.__file__) != v9.EXPECTED_V7:
        raise RuntimeError("unexpected historical XRT bridge source")
    return v7, v9


def tile_job(tiled, padded, iteration):
    rng = np.random.default_rng(9987 + iteration)
    masks = rng.integers(0, 2**32, (DETILE_TILES, 1, 1), dtype=np.uint32)
    side = padded.shape[0]
    data = (tiled.reshape(1, -1) ^ masks.reshape(-1, 1)).astype("<u4", copy=False).tobytes()
    expected = np.broadcast_to(padded, (DETILE_TILES, *padded.shape)).copy()
    expected[:, :, :side] ^= masks
    return data, expected


def check_tile(raw, expected):
    side = expected.shape[1]
    actual = np.full(expected.shape, 0xA5A5A5A5, dtype="<u4")
    actual[:, :, :side] = np.frombuffer(raw, dtype="<u4").reshape(-1, side, side)
    np.testing.assert_array_equal(actual, expected)


def detile_bench(v9, gpu, npu, fixtures, layout, out, iterations, snapshot, debug):
    results = []
    for side in (32, 128):
        tiled, padded, offsets, _ = r32_fixture(fixtures, side, layout)
        folder = out / f"d3d12-{side}"
        folder.mkdir()
        bridge = detile_bridge(v9, folder, offsets, DETILE_TILES)
        gpu_work = GpuDetile(v9, bridge, gpu, tiled.nbytes * DETILE_TILES)
        case = dict(side=side, tiles=DETILE_TILES, input_bytes=tiled.nbytes * DETILE_TILES,
                    output_bytes=tiled.nbytes * DETILE_TILES, padded_bytes=padded.nbytes * DETILE_TILES,
                    explicit_gpu_buffer_bytes=5 * tiled.nbytes * DETILE_TILES + 256,
                    explicit_npu_buffer_bytes=2 * len(npu.slots) * tiled.nbytes * DETILE_TILES if side == 32 else 0,
                    samples={"gpu": [], "npu": []})
        for iteration in range(-1, iterations):
            data, expected = tile_job(tiled, padded, iteration)
            routes = ["gpu"] if side == 128 else (["gpu", "npu"] if iteration % 2 == 0 else ["npu", "gpu"])
            for route in routes:
                before = snapshot()
                start = perf_counter_ns()
                if route == "gpu":
                    raw, times = gpu_work.execute(data)
                else:
                    npu.prepare(0, data)
                    raw, times = npu.execute(0)
                side_pitch = np.full(expected.shape, 0xA5A5A5A5, dtype="<u4")
                side_pitch[:, :, :side] = np.frombuffer(raw, dtype="<u4").reshape(-1, side, side)
                wall = (perf_counter_ns() - start) / MS
                debug(route)
                np.testing.assert_array_equal(side_pitch, expected)
                if iteration >= 0:
                    case["samples"][route].append(dict(times, wall_ms=wall, before=before, after=snapshot()))
        gpu_work.close()
        case["summary"] = {}
        for route, samples in case["samples"].items():
            if samples:
                summary = stats([x["wall_ms"] for x in samples])
                summary["active_GiB_s_at_p50"] = case["output_bytes"] / ((1 << 30) * summary["p50"] / 1000)
                case["summary"][route] = summary
        results.append(case)
    return results


def rgb_inputs(iteration):
    frames = np.random.default_rng(8561 + iteration).integers(
        0, 256, (FRAMES, 1280 * 720 * 3), dtype=np.uint8)
    frames[0, :111] = 0
    frames[1, :111] = 255
    return frames


def cpu_fixtures(folder):
    folder = outside_checkout(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for i in range(6):
        frames = rgb_inputs(i - 1)
        expected = direct_scores(frames)[PAIRS_INDEX].astype("<u8")
        (folder / f"{i}.rgb").write_bytes(frames.tobytes())
        (folder / f"{i}.scores").write_bytes(expected.tobytes())


def psnr_bench(npu, iterations, snapshot):
    records = []
    for iteration in range(-1, iterations):
        frames = rgb_inputs(iteration)
        expected = direct_scores(frames)[PAIRS_INDEX]
        times = []
        before = snapshot()
        start = perf_counter_ns()
        sums = np.zeros(PAIRS, dtype=np.int64)
        for sample in score_inputs(frames):
            npu.prepare(0, sample)
            raw, timing = npu.execute(0)
            add_partials(raw, sums)
            times.append(timing)
        wall = (perf_counter_ns() - start) / MS
        np.testing.assert_array_equal(sums, expected)
        if iteration >= 0:
            records.append(dict(wall_ms=wall, jobs=times, input_bytes=len(times) * npu.sizes[0],
                                partial_bytes=len(times) * PARTIAL_BYTES, before=before, after=snapshot()))
    return dict(samples=records, wall_ms=stats([r["wall_ms"] for r in records]))


def submit_detile(transport, tiled, padded, stop, active, limit=None, jobs=None):
    """Keep preparation and execution independent, retiring each slot after output verification."""
    ready = queue.Queue(maxsize=len(transport.slots))
    complete = queue.Queue(maxsize=len(transport.slots))
    idle = queue.Queue(maxsize=len(transport.slots))
    for slot in range(len(transport.slots)):
        idle.put(slot)
    traces = []

    def produce():
        iteration = 0
        try:
            while not stop.is_set() and (limit is None or iteration < limit):
                slot = idle.get(timeout=30)
                if stop.is_set():
                    break
                data, check = jobs[iteration] if jobs is not None else tile_job(tiled, padded, iteration)
                start = perf_counter_ns()
                transport.prepare(slot, data)
                ready.put((slot, check, start, perf_counter_ns()), timeout=30)
                iteration += 1
        finally:
            ready.put(None, timeout=30)

    def compute():
        try:
            while (item := ready.get(timeout=30)) is not None:
                slot, check, start, sent = item
                dispatched = perf_counter_ns()
                timings = transport.compute(slot)
                complete.put((slot, check, start, sent, dispatched, perf_counter_ns(), timings), timeout=30)
        finally:
            complete.put(None, timeout=30)

    with ThreadPoolExecutor(max_workers=2) as pool:
        producer = pool.submit(produce)
        worker = pool.submit(compute)
        while (item := complete.get(timeout=30)) is not None:
            slot, expected, start, sent, dispatched, npu_done, timings = item
            read_start = perf_counter_ns()
            raw = transport.consume(slot)
            end = perf_counter_ns()
            check_tile(raw, expected)
            traces.append(dict(timings, prepare_start_ns=start, first_gpu_fence_ns=sent,
                               dispatch_start_ns=dispatched, npu_ready_ns=npu_done,
                               gpu_readback_start_ns=read_start, return_ns=end))
            active.set()
            idle.put(slot)
        producer.result()
        worker.result()
    return traces


def transfer_bench(transport, tiled, padded, iterations):
    results = []
    for iteration in range(3):
        jobs = [tile_job(tiled, padded, i + iteration * iterations) for i in range(iterations)]
        pair = {}
        for parallel in (False, True) if iteration % 2 == 0 else (True, False):
            if parallel:
                traces = submit_detile(transport, tiled, padded, threading.Event(),
                                       threading.Event(), iterations, jobs)
            else:
                traces = []
                for data, expected in jobs:
                    start = perf_counter_ns()
                    transport.prepare(0, data)
                    sent = perf_counter_ns()
                    timings = transport.compute(0)
                    computed = perf_counter_ns()
                    raw = transport.consume(0)
                    end = perf_counter_ns()
                    check_tile(raw, expected)
                    traces.append(dict(timings, prepare_start_ns=start, first_gpu_fence_ns=sent,
                        dispatch_start_ns=sent, npu_ready_ns=computed, gpu_readback_start_ns=computed,
                        return_ns=end))
            wall = (traces[-1]["return_ns"] - traces[0]["prepare_start_ns"]) / MS
            latency = [(t["return_ns"] - t["prepare_start_ns"]) / MS for t in traces]
            pair["double_buffered" if parallel else "serial"] = dict(
                samples=traces, wall_ms=wall, job_latency_ms=stats(latency),
                active_GiB_s=(iterations * transport.size) / ((1 << 30) * wall / 1000))
        results.append(pair)
    return dict(data_bytes=transport.size, explicit_shared_and_staging_bytes=transport.size * 8,
                paired_batches=results)


def pipeline_self_test():
    class Transport:
        size = 64 * 2 * 2 * 4
        slots = [None, None]

        def prepare(self, slot, source):
            assert self.slots[slot] is None
            self.slots[slot] = ("source", source)

        def compute(self, slot):
            state, source = self.slots[slot]
            assert state == "source"
            self.slots[slot] = ("processed", source)
            return {}

        def consume(self, slot):
            state, source = self.slots[slot]
            assert state == "processed"
            self.slots[slot] = None
            return source

    tiled = np.arange(4, dtype="<u4")
    padded = np.full((2, 10), 0xA5A5A5A5, dtype="<u4")
    padded[:, :2] = tiled.reshape(2, 2)
    test = transfer_bench(Transport(), tiled, padded, 5)
    assert len(test["paired_batches"]) == 3
    for pair in test["paired_batches"]:
        for sample in pair.values():
            assert len(sample["samples"]) == 5
            for trace in sample["samples"]:
                assert trace["prepare_start_ns"] <= trace["first_gpu_fence_ns"] <= trace["dispatch_start_ns"]
                assert trace["dispatch_start_ns"] <= trace["npu_ready_ns"] <= trace["gpu_readback_start_ns"] <= trace["return_ns"]


def replay_sample(options, out, label):
    image = out / f"{label}.png"
    args = [str(options.xorcist), "replay", str(options.capture), "--loops", "1",
            "--timing", "detailed", "--top", "128", "--image", str(image)]
    start = perf_counter_ns()
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=options.timeout, encoding="utf-8", errors="replace")
    end = perf_counter_ns()
    (out / f"{label}.log").write_text(result.stdout, encoding="utf-8")
    if result.returncode or "the frame is incomplete" in result.stdout.lower():
        raise RuntimeError(f"captured frame did not replay completely: {label}")
    if digest(image.read_bytes()) != options.expected_png:
        raise RuntimeError(f"captured frame diverged: {label}")
    frame = re.search(r": ([\d.]+) ms on the card \(median of 1\)", result.stdout)
    coord = r"submission (\d+), list (\d+), command (\d+)\s+([^\n]+)"
    matches = re.findall(r"^\s*([\d.]+)\s+" + coord, result.stdout, re.M)
    target = tuple(options.command.split(":"))
    selected = [float(ms) for ms, sub, li, cmd, category in matches
                if (sub, li, cmd) == target and "draw" in category.split("  ")[0]]
    if not frame or len(selected) != 1:
        raise RuntimeError(f"target command absent from replay timestamps: {label}")
    return dict(frame_gpu_ms=float(frame[1]), command_gpu_ms=selected[0],
                wall_ms=(end - start) / MS, replay_start_ns=start, replay_end_ns=end)


def verify_replay(options, out):
    notes = (options.capture / "notes.txt").read_text(encoding="utf-8")
    if re.search(r"tile mapping replay requires|not recorded|unrecorded|missing|unsupported|skipped",
                 notes, re.I):
        raise RuntimeError("saved replay has incomplete resource or command coverage")
    verified = subprocess.run([str(options.xorcist), "replay", str(options.capture), "--verify-queue-trace"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=options.timeout)
    (out / "replay-queue-verification.log").write_bytes(verified.stdout)
    if verified.returncode:
        raise RuntimeError("saved replay has no verified queue dependencies")


def replay_ab(options, out, transport, tiled, padded, snapshot):
    results = []
    for iteration in range(options.iterations):
        pair = {}
        for occupied in (False, True) if iteration % 2 == 0 else (True, False):
            label = f"{iteration:02d}-{'concurrent' if occupied else 'control'}"
            before = snapshot()
            if occupied:
                stop = threading.Event()
                active = threading.Event()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    work = pool.submit(submit_detile, transport, tiled, padded, stop, active)
                    try:
                        if not active.wait(timeout=30):
                            raise RuntimeError("NPU pipeline failed to become active")
                        sample = replay_sample(options, out, label)
                    finally:
                        stop.set()
                    traces = work.result()
                    if traces[-1]["return_ns"] < sample["replay_end_ns"]:
                        raise RuntimeError("NPU worker stopped before replay completed")
                    sample["detile_flights"] = traces
            else:
                sample = replay_sample(options, out, label)
            pair["concurrent" if occupied else "control"] = dict(sample, before=before, after=snapshot())
        results.append(pair)
    return dict(pairs=results, differences_ms={
        metric: stats([p["concurrent"][metric] - p["control"][metric] for p in results])
        for metric in ("frame_gpu_ms", "command_gpu_ms", "wall_ms")})


def hardware(options):
    v7, v9 = legacy(options.legacy)
    out = outside_checkout(options.out)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "results.json"
    report = dict(status="RUNNING", sources={Path(f).name: v9.digest(f)
                  for f in (v7.__file__, v9.__file__, __file__)})
    save(path, report)
    try:
        if options.capture:
            verify_replay(options, out)
        device = v7.pyxrt.device(0)
        name = device.get_info(v7.pyxrt.xrt_info_device.name)
        del device
        if "Phoenix" not in name:
            raise RuntimeError(f"expected Phoenix, got {name}")
        report["npu"] = name
        objects = []
        gpu, info, _, _ = v7.init_gpu(objects)
        snapshot = memory_reader(v7, objects)
        bridge = v7.build_bridge()
        tiled, padded, _, layout = r32_fixture(options.fixtures, 32, options.layout)
        detile = Npu(v7, options.detile_artifacts, "detile", tiled.nbytes * DETILE_TILES,
                     tiled.nbytes * DETILE_TILES, 2, layout, bridge)
        report["detile_layout"] = options.layout
        report["detile"] = detile_bench(v9, gpu, detile, options.fixtures, options.layout, out, options.iterations,
                                       snapshot, lambda label: v9.debug_check(info, label))
        detile.close()
        save(path, report)
        compact = Npu(v7, options.psnr_artifacts, "psnr", FRAMES * STRIDE,
                      PARTIAL_BYTES, 1, bridge=bridge)
        report["psnr"] = psnr_bench(compact, options.iterations, snapshot)
        compact.close()
        save(path, report)
        shared_npu = Npu(v7, options.detile_artifacts, "detile", tiled.nbytes * DETILE_TILES,
                         tiled.nbytes * DETILE_TILES, 2, layout, bridge, shared=True)
        transport = SharedDetile(v7, v9, gpu, info, shared_npu)
        memory_before = snapshot()
        report["transfer"] = transfer_bench(transport, tiled, padded, options.iterations)
        report["transfer"]["memory_before_runs"] = memory_before
        report["transfer"]["memory_after_runs"] = snapshot()
        v9.debug_check(info, "shared detile")
        save(path, report)
        if options.capture:
            report["replay"] = replay_ab(options, out, transport, tiled, padded, snapshot)
        transport.close()
        for obj in reversed(objects):
            v7.release(obj)
        report["status"] = "PASS"
        save(path, report)
    except BaseException as error:
        report.update(status="FAIL", error=repr(error))
        save(path, report)
        print(report["error"], file=sys.stderr, flush=True)
        os._exit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cpu-fixtures", type=Path)
    parser.add_argument("--stand-approved", action="store_true")
    for flag in ("legacy", "fixtures", "detile-artifacts", "psnr-artifacts", "out", "xorcist", "capture"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--expected-png")
    parser.add_argument("--command")
    parser.add_argument("--layout", choices=("series-s-profile", "series-s"), default="series-s-profile")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=180)
    options = parser.parse_args()
    if options.self_test:
        compact_self_test()
        pipeline_self_test()
        print("PASS compact RGB error, tails, wide totals, invalid partials and slot retirement")
        return
    if options.cpu_fixtures:
        cpu_fixtures(options.cpu_fixtures)
        return
    if not options.stand_approved or not all((options.legacy, options.fixtures,
            options.detile_artifacts, options.psnr_artifacts, options.out)):
        parser.error("use the approved stand launcher with fixture and artifact paths")
    replay = (options.xorcist, options.capture, options.expected_png, options.command)
    if any(replay) and (not all(replay) or not re.fullmatch(r"\d+:\d+:\d+", options.command)
                        or not re.fullmatch(r"[a-fA-F0-9]{64}", options.expected_png)):
        parser.error("replay needs binary, capture, known PNG SHA-256 and submission:list:command")
    if not 5 <= options.iterations <= 60 or not 1 <= options.timeout <= 600:
        parser.error("iterations must be 5..60 and timeout 1..600")
    for name in ("xorcist", "capture"):
        value = getattr(options, name)
        if value is not None:
            setattr(options, name, value.resolve(strict=True))
    if options.expected_png:
        options.expected_png = options.expected_png.lower()
    hardware(options)


if __name__ == "__main__":
    main()
